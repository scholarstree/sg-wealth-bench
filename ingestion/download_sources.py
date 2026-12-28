"""Download public regulatory documents, SGX REIT filings, and evaluation slices.

Responsibilities:
1. Download every public PDF/HTML document listed in data/split_manifest.json into
   its exact physical partition path (train_pdfs/ vs eval_holdout_pdfs/) using
   browser-compatible headers, redirect following, and official domain index fallbacks
   if an upstream media path has rotated.
2. Stream deterministic evaluation slices (120 rows each) from Hugging Face:
   - AfterQuery/FinanceQA -> data/parsed_docling/eval_holdout/afterquery_financeqa.jsonl
   - databricks/officeqa -> data/parsed_docling/eval_holdout/databricks_officeqa.jsonl
   - HiThink-Research/BizFinBench.v2 -> data/external_cache/bizfinbench_v2_offline_eval.jsonl
3. Prefetch Docling layout and TableFormer weights so offline PDF table extraction
   runs without network access.
4. Update ONLY the sha256 fields in data/split_manifest.json and validate against
   schemas.contracts.SplitManifest.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup
from datasets import get_dataset_config_names, load_dataset
from huggingface_hub import HfApi, hf_hub_download
from pypdf import PdfReader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from schemas.contracts import SourceDocumentEntry, SplitManifest

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("download_sources")

MANIFEST_PATH = REPO_ROOT / "data" / "split_manifest.json"
DEFAULT_SLICE_ROWS = 120

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;q=0.9,"
        "application/pdf,application/octet-stream;q=0.8,*/*;q=0.7"
    ),
    "Accept-Language": "en-SG,en-US;q=0.9,en;q=0.8",
}

# Official publisher portal index pages on the exact authoritative domains
# used strictly if a direct Sitecore/newsroom PDF filename has rotated.
OFFICIAL_PORTAL_INDEXES: dict[str, dict[str, Any]] = {
    "abs_pb_code_2020": {
        "index_urls": [
            "https://www.abs.org.sg/industry-guidelines/private-banking",
        ],
        "keywords": ["pb-code", "private-banking-code", "code-of-conduct", "private banking code"],
    },
    "mas_fair_dealing_2024": {
        "index_urls": [
            "https://www.mas.gov.sg/regulation/guidelines/guidelines-on-fair-dealing",
            "https://www.mas.gov.sg/publications/monographs-or-information-paper/2024/guidelines-on-fair-dealing",
        ],
        "keywords": ["fair-dealing", "fair dealing", "fsg-g04"],
    },
    "abs_genai_guardrails": {
        "index_urls": [
            "https://www.abs.org.sg/industry-guidelines/ai-and-data-management",
        ],
        "keywords": ["generative-ai", "guardrails", "genai", "handbook"],
    },
    "cict_ar_2025": {
        "index_urls": [
            "https://investor.cict.com.sg/ar2025.html",
            "https://investor.cict.com.sg/ar.html",
        ],
        "keywords": ["ar2025", "annual report 2025", "annual_report_2025", "2025"],
    },
    "cict_1h_2026_slides": {
        "index_urls": [
            "https://investor.cict.com.sg/presentations.html",
            "https://investor.cict.com.sg/financials.html",
            "https://investor.cict.com.sg/newsroom.html",
        ],
        "keywords": ["1h 2026", "1h2026", "first half 2026", "presentation"],
    },
    "cict_3q_2026_update": {
        "index_urls": [
            "https://investor.cict.com.sg/presentations.html",
            "https://investor.cict.com.sg/financials.html",
            "https://investor.cict.com.sg/newsroom.html",
        ],
        "keywords": ["3q 2026", "3q2026", "business update", "third quarter 2026"],
    },
    "plife_reit_ar_2024": {
        "index_urls": [
            "https://plifereit.listedcompany.com/ar.html",
        ],
        "direct_mirrors": [
            "https://plifereit.listedcompany.com/misc/ar/PLife-Annual%20Report%202024.pdf",
            "https://plifereit.listedcompany.com/misc/ar/ar2024.pdf",
            "https://plifereit.listedcompany.com/misc/ar/PLife-Annual%20Report%202025.pdf",
        ],
        "keywords": ["annual report 2024", "ar2024", "annual%20report%202024", "annual report"],
    },
    "mas_notice_626": {
        "direct_mirrors": [
            "https://www.mas.gov.sg/regulation/notices/notice-626",
            "https://www.mas.gov.sg/regulation/guidelines/guidelines-to-mas-notice-626",
        ],
    },
    "mas_faa_n20_bsc": {
        "direct_mirrors": [
            "https://www.mas.gov.sg/regulation/notices/notice-faa-n20",
            "https://www.mas.gov.sg/regulation/guidelines/guidelines-faa-g14",
            "https://www.mas.gov.sg/regulation/guidelines/guidelines-faa-g15-online-distribution-of-life-policies-with-no-advice",
        ],
    },
    "mas_sfa_ai_regs": {
        "direct_mirrors": [
            "https://www.mas.gov.sg/regulation/faqs/faqs-on-the-definition-of-accredited-investor-and-opt-in-process",
        ],
    },
    "sdic_di_act": {
        "direct_mirrors": [
            "https://www.sdic.org.sg/di_guide",
            "https://www.sdic.org.sg/faq",
            "https://www.sdic.org.sg/",
        ],
    },
    "cpf_cpfis_rules": {
        "direct_mirrors": [
            "https://www.cpf.gov.sg/member/growing-your-savings/earning-higher-returns/investing-your-cpf-savings",
            "https://www.cpf.gov.sg/member/faq/growing-your-savings/cpf-investment-scheme",
        ],
    },
    "sgs_ssb_tech_specs": {
        "direct_mirrors": [
            "https://www.mas.gov.sg/bonds-and-bills/singapore-savings-bonds",
            "https://www.mas.gov.sg/bonds/singapore-savings-bonds/investing-in-savings-bonds",
        ],
    },
    "astrea_vii_phs": {
        "direct_mirrors": [
            "https://assets.azalea.com.sg/prd/s3fs-public/2022-05/Astrea%207%20Pte.%20Ltd.%20-%20Product%20Highlights%20Sheet%20dated%2019%20May%202022.pdf",
            "https://assets.azalea.com.sg/prd/s3fs-public/2022-05/Astrea%207%20Pte.%20Ltd.%20-%20Prospectus%20dated%2019%20May%202022.pdf",
        ],
        "index_urls": [
            "https://www.azalea.com.sg/prospectus",
            "https://www.azalea.com.sg/investment-products/astrea-7",
            "https://www.azalea.com.sg/",
        ],
        "keywords": ["astrea 7", "astrea%207", "astrea-7", "product highlights", "prospectus"],
    },
    "astrea_8_phs": {
        "index_urls": [
            "https://www.azalea.com.sg/a8",
            "https://www.azalea.com.sg/a9",
        ],
        "keywords": ["phs", "product", "highlights", "prospectus", "distribution", "report", "astrea"],
    },
    "clar_2025_results": {
        "index_urls": [
            "https://investor.capitaland-ascendasreit.com/presentations.html",
            "https://investor.capitaland-ascendasreit.com/ar.html",
            "https://investor.capitaland-ascendasreit.com/newsroom.html",
        ],
        "keywords": ["presentation", "business updates", "financial results", "2026", "2025"],
    },
    "spdr_sti_etf_phs": {
        "direct_mirrors": [
            "https://www.ssga.com/library-content/products/fund-docs/etfs/apac/sg/en/phs-sg-en-es3.pdf",
            "https://www.ssga.com/library-content/products/factsheets/etfs/apac/factsheet-sg-en-es3.pdf",
        ],
        "index_urls": [
            "https://www.ssga.com/sg/en/individual/etfs/spdr-straits-times-index-etf-es3",
            "https://www.lionglobalinvestors.com/en/fund-centre/etfs/lion-phillip-s-reit-etf.html",
        ],
        "keywords": ["product highlights", "phs", "es3", "factsheet", "s-reit"],
    },
    "keppel_dc_reit_2025": {
        "index_urls": [
            "https://www.keppeldcreit.com/en/investor-relations/presentations/",
            "https://www.keppeldcreit.com/en/investor-relations/financial-results/",
            "https://www.keppeldcreit.com/en/investor-relations/annual-reports/",
        ],
        "keywords": ["operational updates", "presentation", "financial results", "2026", "2025"],
    },
}

HF_BENCHMARK_SPECS: dict[str, dict[str, Any]] = {
    "afterquery_financeqa_eval": {
        "repo_id": "AfterQuery/FinanceQA",
        "max_rows": DEFAULT_SLICE_ROWS,
    },
    "databricks_officeqa_eval": {
        "repo_id": "databricks/officeqa",
        "preferred_files": ["officeqa_pro.csv"],
        "max_rows": DEFAULT_SLICE_ROWS,
    },
    "bizfinbench_v2_offline_eval": {
        "repo_id": "HiThink-Research/BizFinBench.v2",
        "preferred_config": "en",
        "preferred_splits": [
            "financial_quantitative_computation",
            "financial_data_description",
            "event_logic_reasoning",
        ],
        "max_rows": DEFAULT_SLICE_ROWS,
    },
}


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_valid_pdf_bytes(data: bytes) -> bool:
    if len(data) < 1024 or not data.lstrip().startswith(b"%PDF-"):
        return False
    try:
        reader = PdfReader(io.BytesIO(data))
        return len(reader.pages) >= 1
    except Exception:
        return False


def is_valid_existing_file(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        try:
            reader = PdfReader(str(path))
            return len(reader.pages) >= 1
        except Exception:
            return False
    if suffix == ".html":
        text = path.read_text(encoding="utf-8", errors="ignore")
        return len(text) > 500 and ("<html" in text.lower() or "<!doctype" in text.lower())
    if suffix == ".jsonl":
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return len(lines) >= 20
    return True


def discover_pdf_links_from_portal(
    client: httpx.Client,
    index_url: str,
    keywords: list[str],
) -> list[str]:
    """Discover candidate PDF links from an official publisher portal page."""
    candidates: list[tuple[int, str]] = []
    try:
        resp = client.get(index_url, timeout=30.0)
        if resp.status_code != 200:
            return []
        soup = BeautifulSoup(resp.text, "lxml")
        for tag in soup.find_all("a", href=True):
            href = tag["href"].strip()
            if not href:
                continue
            full_url = urljoin(str(resp.url), href)
            parsed = urlparse(full_url)
            haystack = f"{href} {tag.get_text(' ', strip=True)}".lower()
            is_pdf_like = any(
                seg in parsed.path.lower()
                for seg in (
                    ".pdf",
                    "/-/media/",
                    "/content/dam/",
                    "/library-content/",
                    "/sites/default/files/",
                    "/s3fs-public/",
                )
            )
            if not is_pdf_like:
                continue
            kw_score = sum(2 for kw in keywords if kw.lower() in haystack)
            if keywords and kw_score == 0:
                continue
            score = kw_score + (1 if ".pdf" in parsed.path.lower() else 0)
            if score > 0 and "astrea-7" not in full_url.lower():
                candidates.append((score, full_url))
    except Exception as exc:
        logger.warning("Portal scrape warning for %s: %s", index_url, exc)
        return []

    candidates.sort(key=lambda item: item[0], reverse=True)
    seen: set[str] = set()
    ordered: list[str] = []
    for _, url in candidates:
        if url not in seen:
            seen.add(url)
            ordered.append(url)
    return ordered


def download_document(
    client: httpx.Client,
    entry: SourceDocumentEntry,
    force: bool = False,
) -> dict[str, Any]:
    """Download a single PDF or HTML regulatory/issuer document."""
    target_path = REPO_ROOT / entry.local_rel_path
    target_path.parent.mkdir(parents=True, exist_ok=True)
    expect_pdf = target_path.suffix.lower() == ".pdf"

    if not force and is_valid_existing_file(target_path):
        sha = compute_sha256(target_path)
        logger.info(
            "[SKIP] %s already valid at %s (sha256=%s...)",
            entry.doc_id,
            entry.local_rel_path,
            sha[:12],
        )
        return {
            "doc_id": entry.doc_id,
            "status": "cached",
            "resolved_url": entry.url,
            "used_mirror": False,
            "bytes": target_path.stat().st_size,
            "sha256": sha,
        }

    urls_to_try: list[tuple[str, bool]] = [(entry.url, False)]
    portal_cfg = OFFICIAL_PORTAL_INDEXES.get(entry.doc_id, {})
    for direct_mirror in portal_cfg.get("direct_mirrors", []):
        if direct_mirror != entry.url:
            urls_to_try.append((direct_mirror, True))

    tried: set[str] = set()
    last_error = ""

    idx = 0
    discovered_portals = False
    while idx < len(urls_to_try):
        candidate_url, is_mirror = urls_to_try[idx]
        idx += 1
        if candidate_url in tried:
            continue
        tried.add(candidate_url)

        try:
            logger.info("Fetching %s from %s ...", entry.doc_id, candidate_url)
            resp = client.get(candidate_url, timeout=60.0)
            if resp.status_code == 200:
                content = resp.content
                if expect_pdf:
                    if is_valid_pdf_bytes(content):
                        target_path.write_bytes(content)
                        sha = compute_sha256(target_path)
                        if is_mirror:
                            logger.warning(
                                "[MIRROR RESOLVED] %s resolved via official mirror %s",
                                entry.doc_id,
                                candidate_url,
                            )
                        else:
                            logger.info(
                                "[OK] %s downloaded (%d bytes, sha256=%s...)",
                                entry.doc_id,
                                len(content),
                                sha[:12],
                            )
                        return {
                            "doc_id": entry.doc_id,
                            "status": "downloaded",
                            "resolved_url": str(resp.url),
                            "used_mirror": is_mirror,
                            "bytes": len(content),
                            "sha256": sha,
                        }
                    last_error = (
                        f"URL returned HTTP 200 ({resp.headers.get('content-type')}) "
                        "but payload is not a valid PDF"
                    )
                else:
                    text = resp.text
                    if len(text) > 500:
                        target_path.write_text(text, encoding="utf-8")
                        sha = compute_sha256(target_path)
                        logger.info(
                            "[OK] %s HTML downloaded (%d bytes, sha256=%s...)",
                            entry.doc_id,
                            target_path.stat().st_size,
                            sha[:12],
                        )
                        return {
                            "doc_id": entry.doc_id,
                            "status": "downloaded",
                            "resolved_url": str(resp.url),
                            "used_mirror": is_mirror,
                            "bytes": target_path.stat().st_size,
                            "sha256": sha,
                        }
                    last_error = f"HTML payload too short ({len(text)} chars)"
            else:
                last_error = f"HTTP {resp.status_code} from {candidate_url}"
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"

        if not discovered_portals and portal_cfg:
            discovered_portals = True
            for index_url in portal_cfg.get("index_urls", []):
                found = discover_pdf_links_from_portal(
                    client,
                    index_url=index_url,
                    keywords=portal_cfg.get("keywords", []),
                )
                for found_url in found:
                    if found_url not in tried:
                        urls_to_try.append((found_url, True))

    raise RuntimeError(f"Failed to download {entry.doc_id} ({entry.url}): {last_error}")


def _normalize_record(raw: dict[str, Any], idx: int, doc_id: str, repo_id: str, source_split: str) -> dict[str, Any]:
    """Ensure every exported benchmark slice row is clean JSON-serializable UTF-8."""
    cleaned: dict[str, Any] = {
        "slice_row_id": f"{doc_id}_{idx:04d}",
        "benchmark_repo": repo_id,
        "source_split": source_split,
    }
    for key, val in raw.items():
        if isinstance(val, (str, int, float, bool)) or val is None:
            cleaned[key] = val
        elif isinstance(val, (list, dict)):
            try:
                json.dumps(val, ensure_ascii=False)
                cleaned[key] = val
            except TypeError:
                cleaned[key] = str(val)
        else:
            cleaned[key] = str(val)
    return cleaned


def _stream_rows_from_hf_files(
    repo_id: str,
    max_rows: int,
    preferred_files: list[str] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Fallback loader using HfApi file listing for multi-schema CSV/JSONL repos."""
    api = HfApi()
    repo_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    data_files = [
        f
        for f in repo_files
        if f.lower().endswith((".jsonl", ".json", ".csv", ".parquet"))
        and not Path(f).name.startswith(".")
        and "readme" not in f.lower()
    ]
    if preferred_files:
        pref_map = {name.lower(): i for i, name in enumerate(preferred_files)}
        data_files.sort(
            key=lambda f: (
                pref_map.get(Path(f).name.lower(), 999),
                0 if "en" in f.lower() else 1,
                f,
            )
        )
    else:
        # Prefer English / numerical / reasoning JSONL or CSV files deterministically
        data_files.sort(
            key=lambda f: (
                0 if ("_en" in f.lower() or "/en/" in f.lower() or "english" in f.lower()) else 1,
                0 if f.lower().endswith(".jsonl") else (1 if f.lower().endswith(".csv") else 2),
                f,
            )
        )

    if not data_files:
        raise RuntimeError(f"No data files discovered in HF dataset repo {repo_id}")

    collected: list[dict[str, Any]] = []
    used_files: list[str] = []

    if preferred_files:
        pref_names = {p.lower() for p in preferred_files}
        matched = [f for f in data_files if Path(f).name.lower() in pref_names]
        selected_files = matched if matched else data_files[:4]
    else:
        # Distribute deterministically across up to 4 files so multi-task benchmarks have broad coverage
        selected_files = data_files[:4]
    per_file_quota = max(1, (max_rows + len(selected_files) - 1) // len(selected_files))

    for rel_file in selected_files:
        if len(collected) >= max_rows:
            break
        local_file = Path(
            hf_hub_download(repo_id=repo_id, filename=rel_file, repo_type="dataset")
        )
        used_files.append(rel_file)
        taken_this_file = 0
        suffix = local_file.suffix.lower()

        if suffix == ".jsonl":
            with local_file.open("r", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    if isinstance(rec, dict):
                        rec["_source_file"] = rel_file
                        collected.append(rec)
                        taken_this_file += 1
                    if taken_this_file >= per_file_quota or len(collected) >= max_rows:
                        break
        elif suffix == ".json":
            payload = json.loads(local_file.read_text(encoding="utf-8", errors="replace"))
            items = payload if isinstance(payload, list) else payload.get("data", [])
            for rec in items:
                if isinstance(rec, dict):
                    rec["_source_file"] = rel_file
                    collected.append(rec)
                    taken_this_file += 1
                if taken_this_file >= per_file_quota or len(collected) >= max_rows:
                    break
        elif suffix == ".csv":
            with local_file.open("r", encoding="utf-8", errors="replace", newline="") as handle:
                reader = csv.DictReader(handle)
                for rec in reader:
                    rec_dict = dict(rec)
                    rec_dict["_source_file"] = rel_file
                    collected.append(rec_dict)
                    taken_this_file += 1
                    if taken_this_file >= per_file_quota or len(collected) >= max_rows:
                        break
        elif suffix == ".parquet":
            ds = load_dataset("parquet", data_files=str(local_file), split="train", streaming=True)
            for rec in ds:
                rec_dict = dict(rec)
                rec_dict["_source_file"] = rel_file
                collected.append(rec_dict)
                taken_this_file += 1
                if taken_this_file >= per_file_quota or len(collected) >= max_rows:
                    break

    return collected[:max_rows], ",".join(used_files)


def download_hf_slice(
    entry: SourceDocumentEntry,
    force: bool = False,
) -> dict[str, Any]:
    """Stream and save a deterministic evaluation slice from Hugging Face."""
    target_path = REPO_ROOT / entry.local_rel_path
    target_path.parent.mkdir(parents=True, exist_ok=True)
    spec = HF_BENCHMARK_SPECS[entry.doc_id]
    repo_id: str = spec["repo_id"]
    max_rows: int = spec["max_rows"]
    preferred_files: list[str] | None = spec.get("preferred_files")

    if not force and is_valid_existing_file(target_path):
        lines = [ln for ln in target_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        sha = compute_sha256(target_path)
        logger.info(
            "[SKIP] %s already valid (%d rows, sha256=%s...)",
            entry.doc_id,
            len(lines),
            sha[:12],
        )
        return {
            "doc_id": entry.doc_id,
            "status": "cached",
            "repo_id": repo_id,
            "rows": len(lines),
            "sha256": sha,
        }

    raw_rows: list[dict[str, Any]] = []
    source_desc = ""

    if preferred_files:
        raw_rows, source_desc = _stream_rows_from_hf_files(
            repo_id=repo_id,
            max_rows=max_rows,
            preferred_files=preferred_files,
        )
    else:
        try:
            configs = get_dataset_config_names(repo_id)
        except Exception:
            configs = ["default"]

        try:
            preferred_cfg = spec.get("preferred_config")
            if preferred_cfg and preferred_cfg in configs:
                cfg = preferred_cfg
            elif "en" in configs:
                cfg = "en"
            else:
                cfg = configs[0] if configs else None
            ds_dict = (
                load_dataset(repo_id, cfg, streaming=True)
                if cfg and cfg != "default"
                else load_dataset(repo_id, streaming=True)
            )
            split_names = list(ds_dict.keys())
            pref_splits = spec.get("preferred_splits") or (
                "test",
                "validation",
                "eval",
                "dev",
                "train",
            )
            preferred_split = next(
                (s for s in pref_splits if s in split_names),
                split_names[0],
            )
            source_desc = f"{cfg or 'default'}:{preferred_split}"
            for rec in ds_dict[preferred_split]:
                raw_rows.append(dict(rec))
                if len(raw_rows) >= max_rows:
                    break
        except Exception as exc:
            logger.info(
                "Standard streaming load for %s raised %s; falling back to direct HF file loader.",
                repo_id,
                type(exc).__name__,
            )
            raw_rows, source_desc = _stream_rows_from_hf_files(
                repo_id=repo_id,
                max_rows=max_rows,
            )

    if not raw_rows:
        raise RuntimeError(f"Zero rows fetched from Hugging Face dataset {repo_id}")

    normalized_lines: list[str] = []
    for idx, rec in enumerate(raw_rows):
        norm = _normalize_record(
            raw=rec,
            idx=idx,
            doc_id=entry.doc_id,
            repo_id=repo_id,
            source_split=source_desc,
        )
        normalized_lines.append(json.dumps(norm, ensure_ascii=False, sort_keys=True))

    target_path.write_text("\n".join(normalized_lines) + "\n", encoding="utf-8")
    sha = compute_sha256(target_path)
    logger.info(
        "[OK] %s saved %d rows from %s (%s) -> %s (sha256=%s...)",
        entry.doc_id,
        len(normalized_lines),
        repo_id,
        source_desc,
        entry.local_rel_path,
        sha[:12],
    )
    return {
        "doc_id": entry.doc_id,
        "status": "downloaded",
        "repo_id": repo_id,
        "source_split": source_desc,
        "rows": len(normalized_lines),
        "sha256": sha,
    }


def prefetch_docling_models() -> None:
    """Prefetch Docling layout + TableFormer weights for offline sandboxed parsing."""
    from docling.utils.model_downloader import download_models

    logger.info("Ensuring Docling layout and TableFormer models are cached locally...")
    download_models(
        progress=False,
        with_layout=True,
        with_tableformer=True,
        with_form_field_classifier=False,
        with_code_formula=False,
        with_picture_classifier=False,
        with_rapidocr=False,
        with_easyocr=False,
    )
    logger.info("Docling models cached cleanly.")


def update_manifest_sha256(sha_by_doc_id: dict[str, str]) -> SplitManifest:
    """Update ONLY the sha256 fields in data/split_manifest.json and validate."""
    raw_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for doc in raw_manifest.get("documents", []):
        doc_id = doc.get("doc_id")
        if doc_id in sha_by_doc_id:
            doc["sha256"] = sha_by_doc_id[doc_id]

    validated = SplitManifest.model_validate(raw_manifest)
    MANIFEST_PATH.write_text(
        json.dumps(raw_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return validated


def main() -> int:
    parser = argparse.ArgumentParser(description="Download public sources and HF benchmark slices.")
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    parser.add_argument(
        "--skip-docling-models",
        action="store_true",
        help="Skip prefetching Docling model weights.",
    )
    args = parser.parse_args()

    manifest = SplitManifest.model_validate_json(MANIFEST_PATH.read_text(encoding="utf-8"))
    sha_updates: dict[str, str] = {}
    summary: list[dict[str, Any]] = []
    failures: list[str] = []

    with httpx.Client(
        headers=BROWSER_HEADERS,
        follow_redirects=True,
        http2=False,
    ) as client:
        for entry in manifest.documents:
            try:
                if entry.doc_id in HF_BENCHMARK_SPECS:
                    result = download_hf_slice(entry, force=args.force)
                else:
                    result = download_document(client, entry, force=args.force)
                sha_updates[entry.doc_id] = result["sha256"]
                summary.append(result)
            except Exception as exc:
                logger.error("[ERROR] %s: %s", entry.doc_id, exc)
                failures.append(f"{entry.doc_id}: {exc}")

    if sha_updates:
        validated = update_manifest_sha256(sha_updates)
        logger.info(
            "Updated sha256 for %d/%d entries in %s",
            len(sha_updates),
            len(validated.documents),
            MANIFEST_PATH,
        )

    if not args.skip_docling_models:
        try:
            prefetch_docling_models()
        except Exception as exc:
            logger.error("[ERROR] Docling model prefetch failed: %s", exc)
            failures.append(f"docling_models: {exc}")

    print("\n=== DOWNLOAD SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if failures:
        print("\n=== FAILURES ===", file=sys.stderr)
        for item in failures:
            print(f" - {item}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
