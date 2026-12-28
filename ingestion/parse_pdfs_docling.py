"""Parse public regulatory rulebooks and SGX REIT filings with IBM Docling.

Features:
- Digital PDF pipeline (`do_ocr=False`, `do_table_structure=True`) for fast, exact
  table cell extraction without OCR bottlenecks.
- Smart `pypdf` table-density & financial-section page selector for 200+ page annual
  reports (selecting ~38 table-rich pages while preserving true 1-indexed PDF page
  numbers and original page bounding boxes), plus 100% page coverage on regulatory
  documents, slide decks, and quarterly business updates.
- Strict validation of every exported table row against
  `schemas.contracts.ParsedTableArtifact` (preserving `row_span`, `col_span`,
  `is_header`, `page_number`, `bbox`, `html`, and `markdown`).
- Strict physical train/eval output isolation:
  * `TRAIN_ALLOWED` & `PUBLIC_REGULATORY_RULEBOOK` -> `data/parsed_docling/train/`
  * `EVAL_ONLY` -> `data/parsed_docling/eval_holdout/`
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
from docling.datamodel.settings import settings
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import SectionHeaderItem, TableItem, TextItem, TitleItem
from pypdf import PdfReader, PdfWriter

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from schemas.contracts import (
    BoundingBox,
    DoclingTableCell,
    ParsedTableArtifact,
    SourceDocumentEntry,
    SplitManifest,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("parse_pdfs_docling")

MANIFEST_PATH = REPO_ROOT / "data" / "split_manifest.json"
TRAIN_OUT_DIR = REPO_ROOT / "data" / "parsed_docling" / "train"
EVAL_OUT_DIR = REPO_ROOT / "data" / "parsed_docling" / "eval_holdout"

LARGE_PDF_PAGE_THRESHOLD = 85
DEFAULT_MAX_AR_PAGES = 38

HIGH_VALUE_SECTION_PATTERNS: list[tuple[re.Pattern[str], int]] = [
    (re.compile(r"\bfinancial\s+highlights?\b", re.I), 24),
    (re.compile(r"\bportfolio\s+(summary|overview|statements?|valuation|details)\b", re.I), 22),
    (re.compile(r"\bcapital\s+management\b", re.I), 24),
    (re.compile(r"\bstatements?\s+of\s+financial\s+position\b|\bbalance\s+sheets?\b", re.I), 26),
    (re.compile(r"\bstatements?\s+of\s+total\s+return\b", re.I), 26),
    (re.compile(r"\bdistribution\s+statements?\b", re.I), 26),
    (re.compile(r"\bstatements?\s+of\s+cash\s+flows?\b", re.I), 20),
    (re.compile(r"\baggregate\s+leverage\b|\binterest\s+coverage\b|\bdebt\s+maturity\b", re.I), 20),
    (re.compile(r"\bnet\s+property\s+income\b|\bgross\s+revenue\b", re.I), 16),
    (re.compile(r"\bdistribution\s+per\s+unit\b|\bdpu\b|\bnav\s+per\s+unit\b", re.I), 16),
    (re.compile(r"\btop\s+10\s+tenants?\b|\blease\s+expiry\b|\bcommitted\s+occupancy\b|\bwale\b", re.I), 18),
    (re.compile(r"\bborrowings?\b|\bloans?\s+and\s+borrowings?\b", re.I), 14),
    (re.compile(r"\bproduct\s+highlights\s+sheet\b|\bfees?\s+and\s+charges?\b|\bkey\s+risks?\b", re.I), 26),
    (re.compile(r"\bclass\s+a-[12]\b|\bstep-up\s+interest\b|\bscheduled\s+call\s+date\b|\bredemption\b", re.I), 24),
]

LOW_VALUE_PAGE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bproxy\s+form\b", re.I),
    re.compile(r"\bnotice\s+of\s+annual\s+general\s+meeting\b", re.I),
    re.compile(r"\bcorporate\s+directory\b", re.I),
]

NUMERIC_TOKEN_RE = re.compile(
    r"(?:S\$|\$|%)?\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b|\b\d+\.\d+%?\b|\(\d{1,3}(?:,\d{3})*(?:\.\d+)?\)"
)
TOC_DOTS_RE = re.compile(r"\.{5,}\s*\d+\s*$", re.M)


def score_pdf_page_for_tables(text: str) -> float:
    """Heuristic table & financial statement richness score for large annual reports."""
    if not text or len(text.strip()) < 60:
        return -10.0

    # Penalize table-of-contents pages with dotted page leaders
    toc_matches = len(TOC_DOTS_RE.findall(text))
    if toc_matches >= 4 or "table of contents" in text.lower()[:300]:
        return -5.0

    for pat in LOW_VALUE_PAGE_PATTERNS:
        if pat.search(text[:600]):
            return -5.0

    score = 0.0
    header_window = text[:1200]
    for pat, weight in HIGH_VALUE_SECTION_PATTERNS:
        if pat.search(header_window):
            score += weight
        elif pat.search(text):
            score += weight * 0.5

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    numeric_rich_lines = 0
    total_numeric_tokens = 0
    for ln in lines:
        nums = NUMERIC_TOKEN_RE.findall(ln)
        total_numeric_tokens += len(nums)
        if len(nums) >= 2:
            numeric_rich_lines += 1

    # Reward structured rows of numbers (characteristic of financial/portfolio tables)
    score += min(32.0, numeric_rich_lines * 1.8)
    score += min(15.0, total_numeric_tokens * 0.25)

    if numeric_rich_lines < 2 and total_numeric_tokens < 4:
        score -= 8.0

    return score


def select_pdf_pages(
    reader: PdfReader,
    max_ar_pages: int = DEFAULT_MAX_AR_PAGES,
) -> tuple[list[int], dict[int, str]]:
    """Return sorted 1-indexed true PDF page numbers to parse with Docling, plus pypdf text map."""
    total_pages = len(reader.pages)
    pypdf_texts: dict[int, str] = {}
    for idx, page in enumerate(reader.pages, start=1):
        try:
            pypdf_texts[idx] = page.extract_text() or ""
        except Exception:
            pypdf_texts[idx] = ""

    if total_pages <= LARGE_PDF_PAGE_THRESHOLD:
        return list(range(1, total_pages + 1)), pypdf_texts

    scored: list[tuple[float, int]] = []
    for page_no, text in pypdf_texts.items():
        s = score_pdf_page_for_tables(text)
        scored.append((s, page_no))

    scored.sort(key=lambda item: (-item[0], item[1]))
    chosen = [page_no for score, page_no in scored[:max_ar_pages] if score > 0]
    if len(chosen) < min(15, total_pages):
        chosen = [page_no for _, page_no in scored[: min(max_ar_pages, total_pages)]]

    chosen.sort()
    return chosen, pypdf_texts


def build_docling_converter() -> DocumentConverter:
    """Configure Docling with do_ocr=False and accurate TableFormer extraction."""
    local_artifacts = Path(settings.cache_dir) / "models"
    pipeline_options = PdfPipelineOptions(
        artifacts_path=local_artifacts if local_artifacts.exists() else None,
        do_ocr=False,
        do_table_structure=True,
        do_code_enrichment=False,
        do_formula_enrichment=False,
        do_picture_classification=False,
        do_picture_description=False,
        generate_page_images=False,
        generate_picture_images=False,
        generate_table_images=False,
    )
    pipeline_options.table_structure_options.do_cell_matching = True
    pipeline_options.table_structure_options.mode = TableFormerMode.ACCURATE

    return DocumentConverter(
        allowed_formats=[InputFormat.PDF, InputFormat.HTML],
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
        },
    )


def _extract_headers_from_cells(cells: list[DoclingTableCell]) -> list[str]:
    """Derive clean column headers from Docling table cells."""
    header_cells = [c for c in cells if c.is_header and c.text]
    if not header_cells:
        header_cells = [c for c in cells if c.row_idx == 0 and c.text]

    by_col: dict[int, list[str]] = defaultdict(list)
    for cell in sorted(header_cells, key=lambda c: (c.row_idx, c.col_idx)):
        # restrict column header summary to top header rows (row_idx <= 2) if column headers exist
        if any(c.row_idx == 0 for c in header_cells) and cell.row_idx > 2:
            continue
        if cell.text not in by_col[cell.col_idx]:
            by_col[cell.col_idx].append(cell.text)

    headers: list[str] = []
    for col_idx in sorted(by_col.keys()):
        joined = " / ".join(by_col[col_idx]).strip()
        if joined:
            headers.append(joined)
    return headers


def _output_dir_for_partition(partition: str) -> Path:
    if partition == "EVAL_ONLY":
        return EVAL_OUT_DIR
    if partition in ("TRAIN_ALLOWED", "PUBLIC_REGULATORY_RULEBOOK"):
        return TRAIN_OUT_DIR
    raise ValueError(f"Unknown partition: {partition}")


def parse_pdf_entry(
    converter: DocumentConverter,
    entry: SourceDocumentEntry,
    max_ar_pages: int = DEFAULT_MAX_AR_PAGES,
) -> dict[str, Any]:
    """Parse a PDF document with Docling and write validated table + page JSONLs."""
    pdf_path = REPO_ROOT / entry.local_rel_path
    if not pdf_path.exists():
        raise FileNotFoundError(f"Missing PDF for {entry.doc_id}: {pdf_path}")

    t0 = time.perf_counter()
    reader = PdfReader(str(pdf_path))
    total_pdf_pages = len(reader.pages)
    selected_pages, pypdf_texts = select_pdf_pages(reader, max_ar_pages=max_ar_pages)

    logger.info(
        "Parsing %s (%s): %d/%d pages selected for Docling table extraction...",
        entry.doc_id,
        entry.partition,
        len(selected_pages),
        total_pdf_pages,
    )

    if len(selected_pages) == total_pdf_pages:
        conv_result = converter.convert(pdf_path)
    else:
        writer = PdfWriter()
        for true_page_no in selected_pages:
            writer.add_page(reader.pages[true_page_no - 1])
        buf = io.BytesIO()
        writer.write(buf)
        buf.seek(0)
        stream = DocumentStream(name=pdf_path.name, stream=buf)
        conv_result = converter.convert(stream)

    doc = conv_result.document

    page_headings: dict[int, list[str]] = defaultdict(list)
    page_text_blocks: dict[int, list[str]] = defaultdict(list)
    tables_out: list[ParsedTableArtifact] = []
    table_counter_by_page: dict[int, int] = defaultdict(int)

    for item, _level in doc.iterate_items():
        subset_page_no = 1
        prov_bbox: BoundingBox | None = None
        if getattr(item, "prov", None):
            first_prov = item.prov[0]
            subset_page_no = int(first_prov.page_no)
            if first_prov.bbox is not None:
                origin_val = getattr(
                    first_prov.bbox.coord_origin,
                    "value",
                    str(first_prov.bbox.coord_origin),
                )
                prov_bbox = BoundingBox(
                    l=round(float(first_prov.bbox.l), 3),
                    t=round(float(first_prov.bbox.t), 3),
                    r=round(float(first_prov.bbox.r), 3),
                    b=round(float(first_prov.bbox.b), 3),
                    coord_origin=str(origin_val),
                )

        if 1 <= subset_page_no <= len(selected_pages):
            true_page_no = selected_pages[subset_page_no - 1]
        else:
            true_page_no = subset_page_no

        if isinstance(item, (SectionHeaderItem, TitleItem)):
            heading_text = (item.text or "").strip()
            if heading_text:
                page_headings[true_page_no].append(heading_text)
                page_text_blocks[true_page_no].append(f"## {heading_text}")
        elif isinstance(item, TextItem):
            txt = (item.text or "").strip()
            if txt:
                page_text_blocks[true_page_no].append(txt)
        elif isinstance(item, TableItem):
            cells: list[DoclingTableCell] = []
            for tc in item.data.table_cells:
                cells.append(
                    DoclingTableCell(
                        row_idx=int(tc.start_row_offset_idx),
                        col_idx=int(tc.start_col_offset_idx),
                        row_span=max(1, int(tc.row_span)),
                        col_span=max(1, int(tc.col_span)),
                        text=(tc.text or "").strip(),
                        is_header=bool(tc.column_header or tc.row_header),
                    )
                )

            # Skip degenerate 0-cell or empty 1-cell layout artifacts
            non_empty_cells = [c for c in cells if c.text]
            if len(non_empty_cells) < 2:
                continue

            table_counter_by_page[true_page_no] += 1
            t_seq = table_counter_by_page[true_page_no]
            table_id = f"{entry.doc_id}_p{true_page_no:03d}_t{t_seq:02d}"

            caption_raw = ""
            try:
                caption_raw = (item.caption_text(doc) or "").strip()
            except Exception:
                caption_raw = ""
            if not caption_raw and page_headings.get(true_page_no):
                caption_raw = page_headings[true_page_no][-1]

            html_str = item.export_to_html(doc=doc)
            try:
                md_str = item.export_to_markdown(doc=doc)
            except Exception:
                md_str = ""

            if md_str:
                page_text_blocks[true_page_no].append(md_str)

            artifact = ParsedTableArtifact(
                table_id=table_id,
                doc_id=entry.doc_id,
                partition=entry.partition,
                source_pdf=entry.local_rel_path,
                page_number=true_page_no,
                bbox=prov_bbox,
                caption=caption_raw or None,
                headers=_extract_headers_from_cells(cells),
                cells=cells,
                html=html_str,
                markdown=md_str,
            )
            tables_out.append(artifact)

    out_dir = _output_dir_for_partition(entry.partition)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables_path = out_dir / f"{entry.doc_id}_tables.jsonl"
    pages_path = out_dir / f"{entry.doc_id}_pages.jsonl"

    with tables_path.open("w", encoding="utf-8") as handle:
        for tbl in tables_out:
            # Double-check roundtrip validation against canonical schema
            validated_tbl = ParsedTableArtifact.model_validate(tbl.model_dump())
            handle.write(validated_tbl.model_dump_json() + "\n")

    selected_set = set(selected_pages)
    pages_exported = 0
    with pages_path.open("w", encoding="utf-8") as handle:
        for pno in range(1, total_pdf_pages + 1):
            if pno in selected_set and page_text_blocks.get(pno):
                combined_text = "\n\n".join(page_text_blocks[pno]).strip()
                extractor = "docling"
            else:
                combined_text = (pypdf_texts.get(pno) or "").strip()
                extractor = "pypdf"
            if not combined_text:
                continue
            page_record = {
                "chunk_id": f"{entry.doc_id}_p{pno:03d}",
                "doc_id": entry.doc_id,
                "partition": entry.partition,
                "source_file": entry.local_rel_path,
                "page_number": pno,
                "extractor": extractor,
                "headings": page_headings.get(pno, []),
                "text": combined_text,
            }
            handle.write(json.dumps(page_record, ensure_ascii=False) + "\n")
            pages_exported += 1

    elapsed = time.perf_counter() - t0
    logger.info(
        "[DONE] %s -> %d tables (%s), %d pages (%s) in %.1fs",
        entry.doc_id,
        len(tables_out),
        tables_path.relative_to(REPO_ROOT),
        pages_exported,
        pages_path.relative_to(REPO_ROOT),
        elapsed,
    )
    return {
        "doc_id": entry.doc_id,
        "partition": entry.partition,
        "total_pdf_pages": total_pdf_pages,
        "docling_parsed_pages": len(selected_pages),
        "tables_extracted": len(tables_out),
        "pages_exported": pages_exported,
        "tables_jsonl": str(tables_path.relative_to(REPO_ROOT)),
        "pages_jsonl": str(pages_path.relative_to(REPO_ROOT)),
        "elapsed_sec": round(elapsed, 2),
    }


def parse_html_entry(
    converter: DocumentConverter,
    entry: SourceDocumentEntry,
) -> dict[str, Any]:
    """Parse an HTML regulatory notice with Docling + BeautifulSoup fallback."""
    html_path = REPO_ROOT / entry.local_rel_path
    if not html_path.exists():
        raise FileNotFoundError(f"Missing HTML for {entry.doc_id}: {html_path}")

    t0 = time.perf_counter()
    conv_result = converter.convert(html_path)
    doc = conv_result.document

    headings: list[str] = []
    text_blocks: list[str] = []
    tables_out: list[ParsedTableArtifact] = []
    t_seq = 0

    for item, _level in doc.iterate_items():
        if isinstance(item, (SectionHeaderItem, TitleItem)):
            htxt = (item.text or "").strip()
            if htxt:
                headings.append(htxt)
                text_blocks.append(f"## {htxt}")
        elif isinstance(item, TextItem):
            txt = (item.text or "").strip()
            if txt:
                text_blocks.append(txt)
        elif isinstance(item, TableItem):
            cells: list[DoclingTableCell] = []
            for tc in item.data.table_cells:
                cells.append(
                    DoclingTableCell(
                        row_idx=int(tc.start_row_offset_idx),
                        col_idx=int(tc.start_col_offset_idx),
                        row_span=max(1, int(tc.row_span)),
                        col_span=max(1, int(tc.col_span)),
                        text=(tc.text or "").strip(),
                        is_header=bool(tc.column_header or tc.row_header),
                    )
                )
            if len([c for c in cells if c.text]) < 2:
                continue
            t_seq += 1
            html_str = item.export_to_html(doc=doc)
            try:
                md_str = item.export_to_markdown(doc=doc)
            except Exception:
                md_str = ""
            artifact = ParsedTableArtifact(
                table_id=f"{entry.doc_id}_p001_t{t_seq:02d}",
                doc_id=entry.doc_id,
                partition=entry.partition,
                source_pdf=entry.local_rel_path,
                page_number=1,
                bbox=None,
                caption=headings[-1] if headings else entry.title,
                headers=_extract_headers_from_cells(cells),
                cells=cells,
                html=html_str,
                markdown=md_str,
            )
            tables_out.append(artifact)

    if len("\n".join(text_blocks)) < 200:
        soup = BeautifulSoup(html_path.read_text(encoding="utf-8", errors="ignore"), "lxml")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        cleaned_lines = [
            ln.strip() for ln in soup.get_text("\n").splitlines() if ln.strip()
        ]
        text_blocks = cleaned_lines

    out_dir = _output_dir_for_partition(entry.partition)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables_path = out_dir / f"{entry.doc_id}_tables.jsonl"
    pages_path = out_dir / f"{entry.doc_id}_pages.jsonl"

    with tables_path.open("w", encoding="utf-8") as handle:
        for tbl in tables_out:
            validated_tbl = ParsedTableArtifact.model_validate(tbl.model_dump())
            handle.write(validated_tbl.model_dump_json() + "\n")

    page_record = {
        "chunk_id": f"{entry.doc_id}_p001",
        "doc_id": entry.doc_id,
        "partition": entry.partition,
        "source_file": entry.local_rel_path,
        "page_number": 1,
        "extractor": "docling_html",
        "headings": headings[:30],
        "text": "\n\n".join(text_blocks).strip(),
    }
    pages_path.write_text(
        json.dumps(page_record, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    elapsed = time.perf_counter() - t0
    logger.info(
        "[DONE] %s (HTML) -> %d tables, 1 page summary in %.1fs",
        entry.doc_id,
        len(tables_out),
        elapsed,
    )
    return {
        "doc_id": entry.doc_id,
        "partition": entry.partition,
        "total_pdf_pages": 1,
        "docling_parsed_pages": 1,
        "tables_extracted": len(tables_out),
        "pages_exported": 1,
        "tables_jsonl": str(tables_path.relative_to(REPO_ROOT)),
        "pages_jsonl": str(pages_path.relative_to(REPO_ROOT)),
        "elapsed_sec": round(elapsed, 2),
    }


def release_gpu_memory() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Parse raw PDFs/HTMLs with IBM Docling.")
    parser.add_argument(
        "--max-ar-pages",
        type=int,
        default=DEFAULT_MAX_AR_PAGES,
        help="Max table-rich pages to run through Docling for 200+ page annual reports.",
    )
    parser.add_argument(
        "--doc-id",
        type=str,
        default=None,
        help="Optional single doc_id to parse.",
    )
    parser.add_argument(
        "--only-missing",
        action="store_true",
        help="Skip documents whose *_pages.jsonl and *_tables.jsonl already exist.",
    )
    args = parser.parse_args()

    manifest = SplitManifest.model_validate_json(MANIFEST_PATH.read_text(encoding="utf-8"))
    converter = build_docling_converter()

    results: list[dict[str, Any]] = []
    failures: list[str] = []

    try:
        for entry in manifest.documents:
            if args.doc_id and entry.doc_id != args.doc_id:
                continue
            suffix = Path(entry.local_rel_path).suffix.lower()
            if suffix == ".jsonl":
                continue
            if args.only_missing:
                out_dir = _output_dir_for_partition(entry.partition)
                if (out_dir / f"{entry.doc_id}_pages.jsonl").exists() and (
                    out_dir / f"{entry.doc_id}_tables.jsonl"
                ).exists():
                    logger.info("[SKIP] %s already parsed in %s", entry.doc_id, out_dir)
                    continue
            try:
                if suffix == ".pdf":
                    res = parse_pdf_entry(
                        converter=converter,
                        entry=entry,
                        max_ar_pages=args.max_ar_pages,
                    )
                    results.append(res)
                elif suffix in (".html", ".htm"):
                    res = parse_html_entry(converter=converter, entry=entry)
                    results.append(res)
            except Exception as exc:
                logger.exception("[ERROR] Failed parsing %s: %s", entry.doc_id, exc)
                failures.append(f"{entry.doc_id}: {exc}")
    finally:
        del converter
        release_gpu_memory()

    print("\n=== DOCLING PARSE SUMMARY ===")
    print(json.dumps(results, indent=2, ensure_ascii=False))

    if failures:
        print("\n=== FAILURES ===", file=sys.stderr)
        for f in failures:
            print(f" - {f}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
