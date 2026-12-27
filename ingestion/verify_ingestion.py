"""Deterministic verification suite for data manifest & Docling PDF table ingestion.

Validates:
1. data/split_manifest.json validates against SplitManifest and all 11 sha256
   digests match the physical files on disk.
2. Physical partition isolation (train_pdfs/ & parsed_docling/train/ vs.
   eval_holdout_pdfs/, parsed_docling/eval_holdout/, and external_cache/).
3. Every row of every *_tables.jsonl validates against ParsedTableArtifact,
   with true PDF page numbers bounded within [1, total_pdf_pages], preserved
   row_span/col_span cells, bbox metadata, HTML, and Markdown.
4. Every Hugging Face benchmark evaluation slice contains 100-150 valid JSONL rows.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from pypdf import PdfReader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from schemas.contracts import ParsedTableArtifact, SplitManifest

MANIFEST_PATH = REPO_ROOT / "data" / "split_manifest.json"
TRAIN_PARSED_DIR = REPO_ROOT / "data" / "parsed_docling" / "train"
EVAL_PARSED_DIR = REPO_ROOT / "data" / "parsed_docling" / "eval_holdout"
EXTERNAL_CACHE_DIR = REPO_ROOT / "data" / "external_cache"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_all() -> dict[str, Any]:
    manifest = SplitManifest.model_validate_json(MANIFEST_PATH.read_text(encoding="utf-8"))
    doc_report: list[dict[str, Any]] = []
    hf_report: list[dict[str, Any]] = []

    total_tables = 0
    total_merged_span_cells = 0

    for entry in manifest.documents:
        file_path = REPO_ROOT / entry.local_rel_path
        assert file_path.exists(), f"Missing file on disk for {entry.doc_id}: {file_path}"
        actual_sha = sha256_file(file_path)
        assert entry.sha256 == actual_sha, (
            f"SHA-256 mismatch for {entry.doc_id}: manifest={entry.sha256} vs disk={actual_sha}"
        )

        # Partition isolation assertions
        if entry.doc_id == "bizfinbench_v2_offline_eval":
            assert entry.local_rel_path.startswith("data/external_cache/"), (
                f"CC-BY-NC-4.0 dataset must stay in data/external_cache/: {entry.local_rel_path}"
            )
            assert not (EVAL_PARSED_DIR / file_path.name).exists(), (
                "bizfinbench must not exist in data/parsed_docling/eval_holdout/"
            )
            assert not (TRAIN_PARSED_DIR / file_path.name).exists(), (
                "bizfinbench must not exist in data/parsed_docling/train/"
            )
        elif entry.partition == "EVAL_ONLY":
            assert "train" not in entry.local_rel_path, (
                f"EVAL_ONLY file leaked into train path: {entry.local_rel_path}"
            )
        else:
            assert "eval_holdout" not in entry.local_rel_path, (
                f"Train/rulebook file placed in eval_holdout: {entry.local_rel_path}"
            )

        suffix = file_path.suffix.lower()
        if suffix == ".jsonl":
            rows = [
                json.loads(line)
                for line in file_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            assert 100 <= len(rows) <= 150, (
                f"Expected 100-150 benchmark slice rows for {entry.doc_id}, got {len(rows)}"
            )
            hf_report.append(
                {
                    "doc_id": entry.doc_id,
                    "partition": entry.partition,
                    "path": entry.local_rel_path,
                    "rows": len(rows),
                    "sha256": actual_sha,
                }
            )
            continue

        expected_dir = (
            EVAL_PARSED_DIR if entry.partition == "EVAL_ONLY" else TRAIN_PARSED_DIR
        )
        forbidden_dir = (
            TRAIN_PARSED_DIR if entry.partition == "EVAL_ONLY" else EVAL_PARSED_DIR
        )

        tables_jsonl = expected_dir / f"{entry.doc_id}_tables.jsonl"
        pages_jsonl = expected_dir / f"{entry.doc_id}_pages.jsonl"
        assert tables_jsonl.exists(), f"Missing tables JSONL: {tables_jsonl}"
        assert pages_jsonl.exists(), f"Missing pages JSONL: {pages_jsonl}"
        assert not (forbidden_dir / f"{entry.doc_id}_tables.jsonl").exists(), (
            f"Leakage: {entry.doc_id}_tables.jsonl found in {forbidden_dir}"
        )
        assert not (forbidden_dir / f"{entry.doc_id}_pages.jsonl").exists(), (
            f"Leakage: {entry.doc_id}_pages.jsonl found in {forbidden_dir}"
        )

        max_page = len(PdfReader(str(file_path)).pages) if suffix == ".pdf" else 1

        table_lines = [
            ln for ln in tables_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        page_lines = [
            ln for ln in pages_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        assert len(page_lines) >= 1, f"Empty pages JSONL for {entry.doc_id}"

        merged_cells_this_doc = 0
        bbox_tables_this_doc = 0
        for line_no, raw_line in enumerate(table_lines, start=1):
            artifact = ParsedTableArtifact.model_validate_json(raw_line)
            assert artifact.doc_id == entry.doc_id
            assert artifact.partition == entry.partition
            assert 1 <= artifact.page_number <= max_page, (
                f"{entry.doc_id} line {line_no}: page_number {artifact.page_number} "
                f"out of bounds [1, {max_page}]"
            )
            assert "<table" in artifact.html.lower(), (
                f"{entry.doc_id} line {line_no}: missing <table> HTML"
            )
            assert len(artifact.cells) >= 2, (
                f"{entry.doc_id} line {line_no}: fewer than 2 cells"
            )
            if artifact.bbox is not None:
                bbox_tables_this_doc += 1
            for cell in artifact.cells:
                if cell.row_span > 1 or cell.col_span > 1:
                    merged_cells_this_doc += 1

        total_tables += len(table_lines)
        total_merged_span_cells += merged_cells_this_doc

        doc_report.append(
            {
                "doc_id": entry.doc_id,
                "partition": entry.partition,
                "raw_path": entry.local_rel_path,
                "total_pages": max_page,
                "pages_jsonl_rows": len(page_lines),
                "tables_extracted": len(table_lines),
                "tables_with_bbox": bbox_tables_this_doc,
                "merged_span_cells": merged_cells_this_doc,
                "sha256": actual_sha,
            }
        )

    summary = {
        "manifest_documents_verified": len(manifest.documents),
        "raw_documents_parsed": len(doc_report),
        "hf_benchmarks_verified": len(hf_report),
        "total_validated_tables": total_tables,
        "total_merged_span_cells": total_merged_span_cells,
        "documents": doc_report,
        "hf_benchmarks": hf_report,
    }
    return summary


def main() -> int:
    summary = verify_all()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
