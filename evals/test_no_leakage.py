"""Zero-leakage and data isolation enforcement tests for sg-wealth-bench.

Verifies:
1. Canonical contracts in schemas/contracts.py validate cleanly.
2. data/split_manifest.json partitions TRAIN_ALLOWED and EVAL_ONLY cleanly.
3. Zero SHA-256 file hash overlap between data/raw_pdfs/train_pdfs/ and eval_holdout_pdfs/.
4. Zero EVAL_ONLY doc_ids or holdout entity markers appear in SFT/DPO datasets.
5. Zero exact prompt match or >=13-token verbatim span / high 8-gram Jaccard overlap
   between training rows (sft_train_550.jsonl, dpo_pairs_250.jsonl) and eval_vault_300.jsonl.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

from schemas.contracts import (
    DPOPreferenceRow,
    EvalVaultItem,
    PostCallCRMExtraction,
    RouterDecision,
    SFTTrainingRow,
    SplitManifest,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "data" / "split_manifest.json"
TRAIN_PDF_DIR = REPO_ROOT / "data" / "raw_pdfs" / "train_pdfs"
EVAL_PDF_DIR = REPO_ROOT / "data" / "raw_pdfs" / "eval_holdout_pdfs"
SFT_PATH = REPO_ROOT / "data" / "sft_train_550.jsonl"
DPO_PATH = REPO_ROOT / "data" / "dpo_pairs_250.jsonl"
EVAL_VAULT_PATH = REPO_ROOT / "data" / "eval_vault_300.jsonl"

# Markers unique to unseen eval holdout filings that must NEVER appear in SFT/DPO rows
FORBIDDEN_HOLDOUT_MARKERS = (
    "cict_3q_2026_update",
    "20261029_070044_c38u",
    "3q 2026 business update",
    "plife_reit",
    "parkway life reit",
    "20250328_054153_c2pu",
    "astrea_8_phs",
    "spdr_sti_etf_phs",
    "spdr straits times index etf",
    "keppel_dc_reit_2025",
    "keppel dc reit",
    "afterquery_financeqa_eval",
    "databricks_officeqa_eval",
    "bizfinbench",
    "hithink-research",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_tokens(text: str) -> list[str]:
    cleaned = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    return [tok for tok in cleaned.split() if tok]


def _ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                pytest.fail(f"Invalid JSON on {path}:{line_no}: {exc}")
    return rows


def test_canonical_contracts_roundtrip() -> None:
    crm = PostCallCRMExtraction(
        client_risk_profile="Conservative / Capital Preservation",
        discussed_instruments=["CICT"],
        verified_filing_facts=["Aggregate leverage reported at 38.5% (p. 12)."],
        compliance_red_flags=["Promissory capital guarantee statement violates MAS Fair Dealing s.3.3."],
        abstained_claims=["4Q 2027 DPU guidance is not disclosed in the filing."],
        rewritten_compliant_note="Discussed CICT leverage metrics; removed promissory return language.",
    )
    decision = RouterDecision(tier="TIER_1_DIRECT", confidence=0.96, estimated_latency_ms=3.2)
    assert crm.client_risk_profile == "Conservative / Capital Preservation"
    assert decision.tier == "TIER_1_DIRECT"


def test_split_manifest_integrity() -> None:
    assert MANIFEST_PATH.exists(), f"Missing split manifest at {MANIFEST_PATH}"
    manifest = SplitManifest.model_validate_json(MANIFEST_PATH.read_text(encoding="utf-8"))

    doc_ids = [doc.doc_id for doc in manifest.documents]
    assert len(doc_ids) == len(set(doc_ids)), "Duplicate doc_id in split_manifest.json"

    for doc in manifest.documents:
        if doc.partition == "EVAL_ONLY":
            assert doc.doc_id in manifest.forbidden_eval_doc_ids_in_train, (
                f"EVAL_ONLY document {doc.doc_id} must be listed in forbidden_eval_doc_ids_in_train"
            )
            assert "train_pdfs" not in doc.local_rel_path, (
                f"EVAL_ONLY document {doc.doc_id} cannot point to train_pdfs/: {doc.local_rel_path}"
            )
        elif doc.partition == "TRAIN_ALLOWED":
            assert "eval_holdout" not in doc.local_rel_path, (
                f"TRAIN_ALLOWED document {doc.doc_id} cannot point to eval_holdout: {doc.local_rel_path}"
            )


def test_raw_pdf_hash_disjointness() -> None:
    train_files = [p for p in TRAIN_PDF_DIR.glob("*") if p.is_file() and not p.name.startswith(".")]
    eval_files = [p for p in EVAL_PDF_DIR.glob("*") if p.is_file() and not p.name.startswith(".")]

    train_hashes = {_sha256_file(p): p.name for p in train_files}
    eval_hashes = {_sha256_file(p): p.name for p in eval_files}

    overlap = set(train_hashes.keys()) & set(eval_hashes.keys())
    assert not overlap, (
        "CRITICAL DATA LEAKAGE: Identical file SHA-256 found in both train_pdfs and eval_holdout_pdfs: "
        + ", ".join(f"{train_hashes[h]} == {eval_hashes[h]}" for h in overlap)
    )


def test_train_datasets_free_of_eval_holdout_sources() -> None:
    manifest = SplitManifest.model_validate_json(MANIFEST_PATH.read_text(encoding="utf-8"))
    forbidden_ids = set(manifest.forbidden_eval_doc_ids_in_train)

    if SFT_PATH.exists():
        for raw in _load_jsonl(SFT_PATH):
            row = SFTTrainingRow.model_validate(raw)
            leaked_ids = set(row.source_doc_ids) & forbidden_ids
            assert not leaked_ids, f"SFT row {row.row_id} cites forbidden EVAL_ONLY doc_id: {leaked_ids}"
            serialized = json.dumps(raw).lower()
            for marker in FORBIDDEN_HOLDOUT_MARKERS:
                assert marker not in serialized, (
                    f"SFT row {row.row_id} contains forbidden holdout marker '{marker}'"
                )

    if DPO_PATH.exists():
        for raw in _load_jsonl(DPO_PATH):
            row = DPOPreferenceRow.model_validate(raw)
            leaked_ids = set(row.source_doc_ids) & forbidden_ids
            assert not leaked_ids, f"DPO pair {row.pair_id} cites forbidden EVAL_ONLY doc_id: {leaked_ids}"
            serialized = json.dumps(raw).lower()
            for marker in FORBIDDEN_HOLDOUT_MARKERS:
                assert marker not in serialized, (
                    f"DPO pair {row.pair_id} contains forbidden holdout marker '{marker}'"
                )


def test_zero_prompt_and_ngram_overlap_between_train_and_eval() -> None:
    if not EVAL_VAULT_PATH.exists():
        pytest.skip("eval_vault_300.jsonl not yet generated")

    eval_items = [EvalVaultItem.model_validate(r) for r in _load_jsonl(EVAL_VAULT_PATH)]
    eval_norm_prompts: dict[str, str] = {}
    eval_8grams: list[tuple[str, set[tuple[str, ...]]]] = []
    eval_13grams: set[tuple[str, ...]] = set()

    for item in eval_items:
        tokens = _normalize_tokens(item.prompt)
        norm_str = " ".join(tokens)
        eval_norm_prompts[norm_str] = item.item_id
        eval_8grams.append((item.item_id, _ngrams(tokens, 8)))
        eval_13grams |= _ngrams(tokens, 13)

    train_prompts: list[tuple[str, str]] = []
    if SFT_PATH.exists():
        for raw in _load_jsonl(SFT_PATH):
            row = SFTTrainingRow.model_validate(raw)
            user_turns = " ".join(
                m.get("content", "") for m in row.messages if m.get("role") == "user"
            )
            train_prompts.append((f"sft:{row.row_id}", user_turns))

    if DPO_PATH.exists():
        for raw in _load_jsonl(DPO_PATH):
            row = DPOPreferenceRow.model_validate(raw)
            train_prompts.append((f"dpo:{row.pair_id}", row.prompt))

    for train_id, prompt_text in train_prompts:
        t_tokens = _normalize_tokens(prompt_text)
        t_norm = " ".join(t_tokens)
        assert t_norm not in eval_norm_prompts, (
            f"Exact normalized prompt collision between {train_id} and eval {eval_norm_prompts[t_norm]}"
        )

        t_13 = _ngrams(t_tokens, 13)
        shared_13 = t_13 & eval_13grams
        assert not shared_13, (
            f"13-gram verbatim prompt leakage detected in {train_id}: "
            f"{' '.join(next(iter(shared_13)))}"
        )

        t_8 = _ngrams(t_tokens, 8)
        if not t_8:
            continue
        for eval_id, e_8 in eval_8grams:
            if not e_8:
                continue
            jaccard = len(t_8 & e_8) / len(t_8 | e_8)
            assert jaccard <= 0.35, (
                f"High 8-gram Jaccard similarity ({jaccard:.3f}) between {train_id} and eval {eval_id}"
            )
