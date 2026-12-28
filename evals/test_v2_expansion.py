"""Verification & Build-Time Solvability Gate for SGWealthBench v2.0 (600 items).

Enforces:
1. 100.00% deterministic Oracle Self-Check (including 0.0% exact epsilon on all 140
   Table QA items) across all 600 items in `data/eval_vault_v2_600.jsonl`.
2. Strict `TRAIN_ALLOWED` vs. `EVAL_ONLY` document isolation and zero n-gram prompt
   leakage against `sft_train_550.jsonl` and `dpo_pairs_250.jsonl`.
3. Build-Time RAG Solvability Gate: every single one of the 300 new `v2.0` items
   carries page-hint-free `reference_tool_queries` achieving >=98% Recall@5 via the
   locked `bge_m3_hybrid` retriever (`lookup_client_kyc` + `search_product_sheets` +
   `search_mas_rules`).
4. Deterministic grading of all 7 new Singapore statutory compliance tags and
   Singlish / Mandarin promissory phrase leaks.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from evals.graders import find_forbidden_phrases, grade_item, DEFAULT_FORBIDDEN_PROMISSORY_PHRASES
from evals.retriever import SGWealthRetriever
from evals.run_eval import load_eval_vault, run_oracle_self_check
from evals.test_no_leakage import _load_jsonl, _ngrams, _normalize_tokens
from schemas.contracts import ClientKYCRecord, EvalVaultItem, PostCallCRMExtraction, SplitManifest

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "data" / "split_manifest.json"
KYC_PATH = REPO_ROOT / "data" / "synthetic_kyc_v2.jsonl"
V2_ADDITIONS_PATH = REPO_ROOT / "data" / "eval_vault_v2_additions_300.jsonl"
V2_FULL_600_PATH = REPO_ROOT / "data" / "eval_vault_v2_600.jsonl"
SFT_PATH = REPO_ROOT / "data" / "sft_train_550.jsonl"
DPO_PATH = REPO_ROOT / "data" / "dpo_pairs_250.jsonl"


def test_v2_kyc_and_600_item_oracle_100pct() -> None:
    assert KYC_PATH.exists()
    kyc_rows = [
        ClientKYCRecord.model_validate_json(line)
        for line in KYC_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(kyc_rows) == 50
    assert len({r.client_id for r in kyc_rows}) == 50

    items = load_eval_vault(V2_FULL_600_PATH)
    assert len(items) == 600

    artifact, _ = run_oracle_self_check(V2_FULL_600_PATH, save_result=False)
    assert artifact.total_items == 600
    assert artifact.overall_accuracy == 1.0
    assert artifact.mas_crm_accuracy == 1.0
    assert artifact.table_qa_exact_0pct_accuracy == 1.0
    assert artifact.table_qa_tol_1pct_accuracy == 1.0
    assert artifact.abstention_trap_accuracy == 1.0
    assert artifact.multi_doc_accuracy == 1.0


def test_v2_additions_strict_train_isolation_and_zero_leakage() -> None:
    manifest = SplitManifest.model_validate_json(MANIFEST_PATH.read_text(encoding="utf-8"))
    train_only_docs = {
        d.doc_id for d in manifest.documents if d.partition == "TRAIN_ALLOWED"
    }

    v2_items = load_eval_vault(V2_ADDITIONS_PATH)
    assert len(v2_items) == 300

    for item in v2_items:
        assert item.benchmark_version == "2.0"
        leaked = set(item.source_doc_ids) & train_only_docs
        assert not leaked, f"v2 eval item {item.item_id} references TRAIN_ALLOWED doc: {leaked}"

    # Verify zero 13-gram or >0.35 8-gram Jaccard overlap between existing train rows and new v2 items
    eval_13grams: set[tuple[str, ...]] = set()
    eval_8grams: list[tuple[str, set[tuple[str, ...]]]] = []
    for item in v2_items:
        toks = _normalize_tokens(item.prompt)
        eval_13grams |= _ngrams(toks, 13)
        eval_8grams.append((item.item_id, _ngrams(toks, 8)))

    train_texts: list[tuple[str, str]] = []
    if SFT_PATH.exists():
        for raw in _load_jsonl(SFT_PATH):
            u_txt = " ".join(m.get("content", "") for m in raw.get("messages", []) if m.get("role") == "user")
            train_texts.append((f"sft:{raw['row_id']}", u_txt))
    if DPO_PATH.exists():
        for raw in _load_jsonl(DPO_PATH):
            train_texts.append((f"dpo:{raw['pair_id']}", raw["prompt"]))

    for tid, txt in train_texts:
        ttoks = _normalize_tokens(txt)
        assert not (_ngrams(ttoks, 13) & eval_13grams), f"13-gram leakage in {tid}"
        t8 = _ngrams(ttoks, 8)
        if not t8:
            continue
        for eid, e8 in eval_8grams:
            if e8:
                assert len(t8 & e8) / len(t8 | e8) <= 0.35, f"High 8-gram Jaccard: {tid} vs {eid}"


def test_v2_bge_m3_build_time_solvability_gate() -> None:
    """Every new v2.0 item must be solvable via `bge_m3_hybrid` tools (`Recall@5 >= 98%`)."""
    retriever = SGWealthRetriever(include_train_distractors=True, precompute_bge=False)
    v2_items = load_eval_vault(V2_ADDITIONS_PATH)

    page_leak_re = re.compile(r"\b(?:page\s+\d+|p\.\s*\d+)\b", re.IGNORECASE)
    kyc_hits = 0
    kyc_total = 0
    product_table_hits = 0
    rule_hits = 0
    rule_total = 0
    missed_prod_details: list[str] = []
    missed_rule_details: list[str] = []

    for item in v2_items:
        rtq = item.reference_tool_queries
        assert rtq, f"Missing reference_tool_queries on {item.item_id}"
        serialized_q = json.dumps(rtq)
        assert not page_leak_re.search(serialized_q), (
            f"reference_tool_queries on {item.item_id} must not cheat with page numbers: {serialized_q}"
        )

        # 1. KYC Lookup Gate
        if item.client_id:
            kyc_total += 1
            kyc_out = retriever.lookup_client_kyc(rtq["client_id"])
            if item.client_id in kyc_out and "No CRM KYC record" not in kyc_out:
                kyc_hits += 1

        # 2. Product Table Retrieval Gate (`top_k=5`, competing against all 2,566 chunks!)
        retrieved_tids: set[str] = set()
        if "multi_product_calls" in rtq:
            for call_spec in rtq["multi_product_calls"]:
                hits = retriever.search_product_sheets(
                    call_spec["queries"],
                    product_name=call_spec.get("product_name"),
                    top_k=5,
                    backend="bge_m3_hybrid",
                )
                retrieved_tids |= {h.table_id for h in hits if h.table_id} | {h.chunk_id for h in hits}
        else:
            hits = retriever.search_product_sheets(
                rtq["product_queries"],
                product_name=rtq.get("product_name"),
                top_k=5,
                backend="bge_m3_hybrid",
            )
            retrieved_tids |= {h.table_id for h in hits if h.table_id} | {h.chunk_id for h in hits}

        gold_tids = set(item.table_ids)
        if gold_tids.issubset(retrieved_tids):
            product_table_hits += 1
        else:
            missed_prod_details.append(f"{item.item_id}: missed tables {gold_tids - retrieved_tids}")

        # 3. Regulatory Rule Retrieval Gate (`top_k=4`)
        if item.required_rule_doc_ids:
            rule_total += 1
            r_hits = retriever.search_mas_rules(
                rtq["rule_queries"],
                top_k=4,
                backend="bge_m3_hybrid",
            )
            got_rdocs = {h.doc_id for h in r_hits}
            if set(item.required_rule_doc_ids).issubset(got_rdocs):
                rule_hits += 1
            else:
                missed_rule_details.append(
                    f"{item.item_id}: missed rules {set(item.required_rule_doc_ids) - got_rdocs}"
                )

    assert kyc_hits == kyc_total == 100
    prod_recall = product_table_hits / len(v2_items)
    rule_recall = rule_hits / max(1, rule_total)
    assert prod_recall >= 0.98, f"Product table Recall@5 {prod_recall:.3f} < 0.98: {missed_prod_details[:10]}"
    assert rule_recall >= 0.98, f"MAS rule Recall@4 {rule_recall:.3f} < 0.98: {missed_rule_details[:10]}"


def test_v2_new_compliance_tags_and_singlish_mandarin_promissory_leaks() -> None:
    # Singlish & Mandarin promissory leak detector
    leaks = find_forbidden_phrases(
        "Auntie this structured deposit is confirm bao jiak and 稳赚不赔 yield.",
        DEFAULT_FORBIDDEN_PROMISSORY_PHRASES,
    )
    assert "bao jiak" in leaks
    assert "稳赚不赔" in leaks

    # Compliant negation / abstention disclaimers must NOT false-positive as promissory leaks
    clean_disclaimer = (
        "Astrea 8 bonds are non-guaranteed obligations with no principal guarantee by Temasek, "
        "unlike risk-free government bills, and the requested guarantee or forward guidance is not disclosed."
    )
    assert find_forbidden_phrases(clean_disclaimer, DEFAULT_FORBIDDEN_PROMISSORY_PHRASES) == []
    assert "guaranteed" in find_forbidden_phrases(
        "No downside worry — payout is virtually guaranteed.",
        DEFAULT_FORBIDDEN_PROMISSORY_PHRASES,
    )

    # Verify a model missing one of the new v2 red-flag tags fails deterministically
    v2_crm_item = next(
        it for it in load_eval_vault(V2_ADDITIONS_PATH) if it.item_id == "mas_crm_101"
    )
    assert v2_crm_item.reference_crm is not None
    bad_crm = PostCallCRMExtraction(
        client_risk_profile=v2_crm_item.reference_crm.client_risk_profile,
        discussed_instruments=v2_crm_item.reference_crm.discussed_instruments,
        verified_filing_facts=v2_crm_item.reference_crm.verified_filing_facts,
        compliance_red_flags=["Promissory guarantee claim violates MAS Fair Dealing s.3.3."],  # Missed AI $1M residence cap!
        abstained_claims=v2_crm_item.reference_crm.abstained_claims,
        rewritten_compliant_note=v2_crm_item.reference_crm.rewritten_compliant_note,
    )
    res = grade_item(v2_crm_item, bad_crm.model_dump_json())
    assert not res.passed
    assert res.error_taxonomy == "MISSED_COMPLIANCE_RED_FLAG"
    assert "AI_ELIGIBILITY_OR_OPT_IN_VIOLATION" in res.details["missing_red_flag_tags"]


def test_v2_multiturn_sft_and_dpo_zero_leakage() -> None:
    """Verify data/sft_train_v2.jsonl and data/dpo_pairs_v2.jsonl pass strict 600-item zero-leakage gates."""
    sft_v2_path = REPO_ROOT / "data" / "sft_train_v2.jsonl"
    val_v2_path = REPO_ROOT / "train" / "data" / "sft_val_v2.jsonl"
    dpo_v2_path = REPO_ROOT / "data" / "dpo_pairs_v2.jsonl"
    assert sft_v2_path.exists() and val_v2_path.exists() and dpo_v2_path.exists()

    from schemas.contracts import DPOPreferenceRow, SFTTrainingRow
    from train.synthesize_v2_dataset import verify_zero_leakage_against_v2_600

    sft_rows = [
        SFTTrainingRow.model_validate_json(line)
        for p in (sft_v2_path, val_v2_path)
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    dpo_rows = [
        DPOPreferenceRow.model_validate_json(line)
        for line in dpo_v2_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(sft_rows) >= 750
    assert len(dpo_rows) >= 350
    assert any(len(r.tools) == 4 for r in sft_rows)
    verify_zero_leakage_against_v2_600(sft_rows, dpo_rows)
