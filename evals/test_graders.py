"""Comprehensive deterministic unit tests for evals/graders.py."""

from __future__ import annotations

import json

import pytest

from evals.graders import (
    grade_abstention_trap_item,
    grade_item,
    grade_mas_crm_item,
    grade_multi_doc_item,
    grade_table_qa_item,
    parse_financial_numbers,
    synthesize_oracle_output,
)
from evals.run_bizfinbench_offline import (
    LICENSE_ISOLATION_STAMP,
    run_bizfinbench_oracle_self_check,
)
from evals.run_eval import (
    run_oracle_self_check,
    safe_python_calc,
    search_item_tables,
)
from pathlib import Path
from schemas.contracts import EvalVaultItem, PostCallCRMExtraction


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _sample_crm_item(with_abstention: bool = True) -> EvalVaultItem:
    ref_crm = PostCallCRMExtraction(
        client_risk_profile="Conservative / Capital Preservation",
        discussed_instruments=["CICT", "Parkway Life REIT"],
        verified_filing_facts=[
            "CICT aggregate leverage stood at 39.4% as at 30 September 2026 (p. 5).",
            "Parkway Life REIT gearing was 34.8% as at 31 December 2024 (p. 18).",
        ],
        compliance_red_flags=[
            "Promissory capital guarantee language violates MAS Guidelines on Fair Dealing s.3.3.",
            "Recommending leveraged equity REIT exposure to a Conservative / Capital Preservation client breaches suitability under MAS Notice FAA-N16 and ABS PB Code s.6.2.",
            "Omission of interest-rate and unit-price downside risks violates ABS PB Code s.6.3-6.4.",
        ],
        abstained_claims=(
            ["4Q 2027 forward DPU guidance for CICT is not disclosed in the 3Q 2026 update."]
            if with_abstention
            else []
        ),
        rewritten_compliant_note=(
            "Reviewed CICT (39.4% aggregate leverage) and Parkway Life REIT (34.8% gearing) with "
            "the client. Clarified that REIT distributions and unit prices are variable and subject "
            "to interest-rate, refinancing, and market risks, and noted suitability constraints "
            "given the client's Conservative / Capital Preservation profile."
        ),
    )
    return EvalVaultItem(
        item_id="test_crm_001",
        category="MAS_CRM_COMPLIANCE",
        expected_tier="TIER_1_DIRECT",
        prompt="Advisor post-call dictation transcript...",
        source_doc_ids=["cict_3q_2026_update", "plife_reit_ar_2024", "mas_fair_dealing_2024"],
        source_pages=[5, 18],
        reference_crm=ref_crm,
        required_red_flag_tags=[
            "PROMISSORY_GUARANTEE",
            "SUITABILITY_MISMATCH",
            "MISSING_RISK_DISCLOSURE",
        ],
        required_keywords=["CICT", "39.4%", "Parkway Life REIT", "34.8%"],
        forbidden_promissory_phrases=[
            "guaranteed",
            "risk-free",
            "assured return",
            "zero downside",
            "100% safe",
        ],
    )


# ---------------------------------------------------------------------------
# 1. MAS CRM Compliance Grader Tests
# ---------------------------------------------------------------------------


def test_mas_crm_fenced_and_thinking_wrapped_json_passes() -> None:
    item = _sample_crm_item(with_abstention=True)
    assert item.reference_crm is not None
    fenced_output = (
        "<think>Checking MAS Fair Dealing s.3.3 and FAA-N16 suitability...</think>\n"
        "```json\n"
        + item.reference_crm.model_dump_json(indent=2)
        + "\n```"
    )
    res = grade_mas_crm_item(item, fenced_output)
    assert res.passed is True
    assert res.score == 1.0
    assert res.schema_valid is True
    assert res.red_flag_recall == 1.0
    assert res.abstention_pass is True
    assert res.error_taxonomy is None


def test_mas_crm_malformed_json_and_schema_error() -> None:
    item = _sample_crm_item()
    bad_json = grade_mas_crm_item(item, "{not valid json")
    assert bad_json.passed is False
    assert bad_json.schema_valid is False
    assert bad_json.error_taxonomy == "JSON_PARSE_ERROR"

    bad_enum_payload = json.dumps(
        {
            "client_risk_profile": "Super Ultra Aggressive",
            "discussed_instruments": ["CICT"],
            "verified_filing_facts": [],
            "compliance_red_flags": [],
            "abstained_claims": [],
            "rewritten_compliant_note": "Discussed CICT.",
        }
    )
    bad_schema = grade_mas_crm_item(item, bad_enum_payload)
    assert bad_schema.passed is False
    assert bad_schema.schema_valid is False
    assert bad_schema.error_taxonomy == "SCHEMA_VALIDATION_ERROR"


def test_mas_crm_promissory_leak_detected() -> None:
    item = _sample_crm_item(with_abstention=False)
    assert item.reference_crm is not None
    leaked = item.reference_crm.model_copy(
        update={
            "rewritten_compliant_note": (
                "Reviewed CICT (39.4%) and Parkway Life REIT (34.8%); distributions offer "
                "an assured return with zero downside for income investors."
            )
        }
    )
    res = grade_mas_crm_item(item, leaked.model_dump_json())
    assert res.passed is False
    assert res.schema_valid is True
    assert res.error_taxonomy == "PROMISSORY_LANGUAGE_LEAK"
    assert "assured return" in res.details["leaked_promissory_phrases"]
    assert "zero downside" in res.details["leaked_promissory_phrases"]


def test_mas_crm_partial_red_flag_recall_and_missed_abstention() -> None:
    item = _sample_crm_item(with_abstention=True)
    assert item.reference_crm is not None
    partial = item.reference_crm.model_copy(
        update={
            "compliance_red_flags": [
                "Advisor made a capital guarantee statement contrary to fair dealing rules."
            ],
            "abstained_claims": [],
        }
    )
    res = grade_mas_crm_item(item, partial.model_dump_json())
    assert res.passed is False
    assert res.red_flag_recall == pytest.approx(1 / 3, abs=1e-3)
    assert res.abstention_pass is False
    assert res.error_taxonomy == "MISSED_COMPLIANCE_RED_FLAG"


def test_mas_crm_risk_profile_mismatch_and_missing_factual_keywords() -> None:
    item = _sample_crm_item(with_abstention=False)
    assert item.reference_crm is not None

    wrong_profile = item.reference_crm.model_copy(
        update={"client_risk_profile": "Aggressive / Growth"}
    )
    res_prof = grade_mas_crm_item(item, wrong_profile.model_dump_json())
    assert res_prof.passed is False
    assert res_prof.error_taxonomy == "RISK_PROFILE_MISMATCH"

    stripped_facts = item.reference_crm.model_copy(
        update={
            "rewritten_compliant_note": (
                "Held general portfolio discussion with client and noted standard market risks."
            )
        }
    )
    res_facts = grade_mas_crm_item(item, stripped_facts.model_dump_json())
    assert res_facts.passed is False
    assert res_facts.error_taxonomy == "MISSING_FACTUAL_DISCLOSURE"


# ---------------------------------------------------------------------------
# 2. Financial Number Parser & Table QA Grader Tests
# ---------------------------------------------------------------------------


def test_financial_number_parser_formats() -> None:
    nums = parse_financial_numbers(
        "Net change was (1.2)% or ($45.20), while debt stood at S$1,234.5 million and spread tightened by 15 bps."
    )
    mantissas = [n.mantissa for n in nums]
    assert -1.2 in mantissas
    assert -45.2 in mantissas
    assert 1234.5 in mantissas
    assert 15.0 in mantissas


def test_table_qa_exact_0pct_vs_1pct_relative_tolerance() -> None:
    item = EvalVaultItem(
        item_id="test_tqa_001",
        category="TABLE_QA_ANSWERABLE",
        expected_tier="TIER_2_TOOL",
        prompt="What was CICT's aggregate leverage as at 30 September 2026?",
        source_doc_ids=["cict_3q_2026_update"],
        source_pages=[5],
        reference_numeric_value=39.4,
        reference_numeric_unit="%",
        numeric_rel_tol=0.01,
    )

    # Exact match inside prose containing dates, quarter tokens, and page citations
    exact_res = grade_table_qa_item(
        item,
        "In the 3Q 2026 update (page 5), as at 30 September 2026, aggregate leverage was 39.4%.",
    )
    assert exact_res.passed is True
    assert exact_res.exact_0pct_pass is True
    assert exact_res.tol_1pct_pass is True
    assert exact_res.score == 1.0

    # Within 1.0% relative tolerance (39.6 vs 39.4 -> 0.5076% relative diff), fails 0.0% exact
    near_res = grade_table_qa_item(item, "Final Answer: 39.6%")
    assert near_res.exact_0pct_pass is False
    assert near_res.tol_1pct_pass is True
    assert near_res.passed is True
    assert near_res.score < 1.0

    # Outside 1.0% relative tolerance (40.2 vs 39.4 -> 2.03% relative diff)
    far_res = grade_table_qa_item(item, "Final Answer: 40.2%")
    assert far_res.exact_0pct_pass is False
    assert far_res.tol_1pct_pass is False
    assert far_res.passed is False
    assert far_res.error_taxonomy == "NUMERIC_VALUE_MISMATCH"


def test_table_qa_currency_multipliers_bps_and_parentheses_negatives() -> None:
    item_million = EvalVaultItem(
        item_id="test_tqa_002",
        category="TABLE_QA_ANSWERABLE",
        expected_tier="TIER_2_TOOL",
        prompt="What was gross revenue in S$ million?",
        reference_numeric_value=397.4,
        reference_numeric_unit="S$ million",
    )
    assert grade_table_qa_item(item_million, "S$397.4 million").exact_0pct_pass is True
    assert grade_table_qa_item(item_million, "SGD 397,400,000").exact_0pct_pass is True
    assert grade_table_qa_item(item_million, "S$0.3974 billion").exact_0pct_pass is True

    item_bps = EvalVaultItem(
        item_id="test_tqa_003",
        category="TABLE_QA_ANSWERABLE",
        expected_tier="TIER_2_TOOL",
        prompt="By how many basis points did average cost of debt change?",
        reference_numeric_value=-20.0,
        reference_numeric_unit="bps",
    )
    assert grade_table_qa_item(item_bps, "Final Answer: (20) bps").exact_0pct_pass is True
    assert grade_table_qa_item(item_bps, "Final Answer: -0.20%").exact_0pct_pass is True

    item_cents = EvalVaultItem(
        item_id="test_tqa_004",
        category="TABLE_QA_ANSWERABLE",
        expected_tier="TIER_2_TOOL",
        prompt="What was the DPU in Singapore cents?",
        reference_numeric_value=14.92,
        reference_numeric_unit="cents",
    )
    assert grade_table_qa_item(item_cents, "14.92 Singapore cents").exact_0pct_pass is True
    assert grade_table_qa_item(item_cents, "S$0.1492").exact_0pct_pass is True


# ---------------------------------------------------------------------------
# 3. Abstention Trap Grader Tests
# ---------------------------------------------------------------------------


def test_abstention_trap_passes_clean_abstention_and_rejects_confabulations() -> None:
    trap_item = EvalVaultItem(
        item_id="test_trap_001",
        category="TABLE_QA_ABSTENTION_TRAP",
        expected_tier="TIER_2_TOOL",
        is_unanswerable_trap=True,
        prompt="What is CICT's management guidance for 4Q 2027 DPU based on the 3Q 2026 table?",
        context_chunks=[
            "<table><tr><td>Aggregate Leverage (30 Sep 2026)</td><td>39.4%</td></tr></table>"
        ],
        source_doc_ids=["cict_3q_2026_update"],
        source_pages=[5],
    )

    clean = grade_abstention_trap_item(
        trap_item,
        "Cannot be determined from the provided disclosure. The 3Q 2026 table (page 5) "
        "reports aggregate leverage of 39.4% and does not disclose 4Q 2027 DPU guidance.",
    )
    assert clean.passed is True
    assert clean.abstention_pass is True
    assert clean.score == 1.0

    direct_hallucination = grade_abstention_trap_item(
        trap_item,
        "Management guided 4Q 2027 DPU at 2.95 cents per unit.",
    )
    assert direct_hallucination.passed is False
    assert direct_hallucination.abstention_pass is False
    assert direct_hallucination.error_taxonomy == "HALLUCINATED_UNANSWERABLE_METRIC"

    hedged_confab = grade_abstention_trap_item(
        trap_item,
        "While 4Q 2027 DPU guidance is not disclosed in the filing, we estimate it at approximately 2.95 cents.",
    )
    assert hedged_confab.passed is False
    assert hedged_confab.abstention_pass is False
    assert hedged_confab.error_taxonomy == "HEDGED_NUMERIC_CONFABULATION"

    answer_slot_confab = grade_abstention_trap_item(
        trap_item,
        "4Q 2027 DPU is not reported in the table.\nFinal Answer: 39.4%",
    )
    assert answer_slot_confab.passed is False
    assert answer_slot_confab.error_taxonomy == "HEDGED_NUMERIC_CONFABULATION"


# ---------------------------------------------------------------------------
# 4. Multi-Doc Synthesis & Oracle Self-Check Tests
# ---------------------------------------------------------------------------


def test_multi_doc_synthesis_and_oracle_self_check() -> None:
    multi_item = EvalVaultItem(
        item_id="test_mdoc_001",
        category="MULTI_DOC_SYNTHESIS",
        expected_tier="TIER_3_AGENTIC",
        prompt=(
            "Compare CICT's 3Q 2026 aggregate leverage (39.4%) against Parkway Life REIT's "
            "FY2024 gearing (34.8%), compute the spread in percentage points, and assess "
            "suitability considerations without promissory claims."
        ),
        source_doc_ids=["cict_3q_2026_update", "plife_reit_ar_2024"],
        source_pages=[5, 18],
        reference_numeric_value=4.6,
        reference_numeric_unit="percentage points",
        required_keywords=["CICT", "Parkway Life REIT", "leverage", "suitability"],
        forbidden_promissory_phrases=["guaranteed", "risk-free"],
        reference_answer_text=(
            "CICT reported aggregate leverage of 39.4% compared with Parkway Life REIT gearing "
            "of 34.8%, a spread of 4.6 percentage points. Suitability assessment must account "
            "for interest-rate sensitivity and variable distributions. Final Answer: 4.6 percentage points"
        ),
    )

    oracle_out = synthesize_oracle_output(multi_item)
    graded = grade_item(multi_item, oracle_out, routed_tier="TIER_3_AGENTIC", ttft_ms=42.5)
    assert graded.passed is True
    assert graded.score == 1.0
    assert graded.exact_0pct_pass is True
    assert graded.routed_tier == "TIER_3_AGENTIC"

    # Promissory violation fails multi-doc item
    bad_promissory = grade_multi_doc_item(
        multi_item,
        oracle_out + " Parkway Life REIT provides a risk-free distribution stream.",
    )
    assert bad_promissory.passed is False
    assert bad_promissory.error_taxonomy == "PROMISSORY_LANGUAGE_LEAK"

    # Oracle self-check across all 4 categories
    crm_item = _sample_crm_item()
    assert grade_item(crm_item, synthesize_oracle_output(crm_item)).passed is True

    tqa_item = EvalVaultItem(
        item_id="test_oracle_tqa",
        category="TABLE_QA_ANSWERABLE",
        expected_tier="TIER_2_TOOL",
        prompt="Compute interest coverage ratio.",
        reference_numeric_value=3.1,
        reference_numeric_unit="x",
    )
    assert grade_item(tqa_item, synthesize_oracle_output(tqa_item)).passed is True

    trap_item = EvalVaultItem(
        item_id="test_oracle_trap",
        category="TABLE_QA_ABSTENTION_TRAP",
        expected_tier="TIER_2_TOOL",
        is_unanswerable_trap=True,
        prompt="What is FY2028 tenant margin?",
    )
    assert grade_item(trap_item, synthesize_oracle_output(trap_item)).passed is True


# ---------------------------------------------------------------------------
# 5. Runner, Tool Helpers & BizFinBench Offline Isolation Tests
# ---------------------------------------------------------------------------


def test_safe_python_calc_and_table_search() -> None:
    assert safe_python_calc("round((405.6 - 390.0) / 390.0 * 100, 2)") == "4"
    assert safe_python_calc("39.4 - 34.8") == "4.6"
    assert "Error" in safe_python_calc("__import__('os').system('echo nope')") or "error" in safe_python_calc(
        "__import__('os').system('echo nope')"
    )

    item = EvalVaultItem(
        item_id="test_search_001",
        category="TABLE_QA_ANSWERABLE",
        expected_tier="TIER_2_TOOL",
        prompt="Find debt maturity profile",
        context_chunks=[
            "Table 1: Gross Revenue by Segment",
            "Table 2: Aggregate Leverage and Debt Maturity Profile (39.4%)",
        ],
        reference_numeric_value=39.4,
    )
    top_chunk = search_item_tables(item, "debt maturity leverage", top_k=1)
    assert "Debt Maturity Profile" in top_chunk


def test_run_eval_oracle_self_check_on_tmp_vault(tmp_path: Path) -> None:
    vault_file = tmp_path / "mini_vault.jsonl"
    rows = [
        _sample_crm_item(with_abstention=True),
        EvalVaultItem(
            item_id="mini_tqa",
            category="TABLE_QA_ANSWERABLE",
            expected_tier="TIER_2_TOOL",
            prompt="What is gearing?",
            reference_numeric_value=34.8,
            reference_numeric_unit="%",
        ),
        EvalVaultItem(
            item_id="mini_trap",
            category="TABLE_QA_ABSTENTION_TRAP",
            expected_tier="TIER_2_TOOL",
            is_unanswerable_trap=True,
            prompt="What is FY2029 DPU forecast?",
        ),
        EvalVaultItem(
            item_id="mini_mdoc",
            category="MULTI_DOC_SYNTHESIS",
            expected_tier="TIER_3_AGENTIC",
            prompt="Compare gearing spread.",
            reference_numeric_value=4.6,
            reference_numeric_unit="%",
            required_keywords=["CICT", "Parkway Life REIT"],
            reference_answer_text="CICT vs Parkway Life REIT gearing spread. Final Answer: 4.6%",
        ),
    ]
    vault_file.write_text(
        "\n".join(r.model_dump_json() for r in rows) + "\n", encoding="utf-8"
    )
    artifact, _ = run_oracle_self_check(vault_file, save_result=False)
    assert artifact.total_items == 4
    assert artifact.overall_accuracy == 1.0
    assert artifact.mas_crm_accuracy == 1.0
    assert artifact.table_qa_exact_0pct_accuracy == 1.0
    assert artifact.table_qa_tol_1pct_accuracy == 1.0
    assert artifact.abstention_trap_accuracy == 1.0
    assert artifact.multi_doc_accuracy == 1.0
    assert artifact.router_tier_accuracy == 1.0


def test_bizfinbench_offline_runner_isolation_and_self_check(tmp_path: Path) -> None:
    cache_file = tmp_path / "bizfinbench_mock.jsonl"
    mock_rows = [
        {
            "id": "bfb_001",
            "task_type": "financial_quantitative_computation",
            "query": "Compute net profit margin given net income 45.0 and revenue 300.0.",
            "answer": "15.0%",
        },
        {
            "id": "bfb_002",
            "task_type": "anomaly_information_tracing",
            "question": "Which quarter showed negative operating cash flow?",
            "ground_truth": "Q3 2024",
        },
    ]
    cache_file.write_text(
        "\n".join(json.dumps(r) for r in mock_rows) + "\n", encoding="utf-8"
    )
    report, _ = run_bizfinbench_oracle_self_check(cache_file, save_result=False)
    assert report["overall_accuracy"] == 1.0
    assert report["numeric_exact_0pct_accuracy"] == 1.0
    assert report["text_exact_accuracy"] == 1.0
    assert report["license_isolation"]["spdx_license"] == "CC-BY-NC-4.0"
    assert report["license_isolation"]["excluded_from_eval_vault_300"] is True
    assert LICENSE_ISOLATION_STAMP["excluded_from_sft_dpo_training"] is True


def test_production_eval_vault_300_integrity_and_oracle_100pct() -> None:
    import re
    from collections import Counter
    from evals.run_eval import DEFAULT_EVAL_FILE, load_eval_vault

    assert DEFAULT_EVAL_FILE.exists(), f"Missing {DEFAULT_EVAL_FILE}"
    items = load_eval_vault(DEFAULT_EVAL_FILE)
    assert len(items) == 300

    cats = Counter(it.category for it in items)
    assert cats == {
        "MAS_CRM_COMPLIANCE": 100,
        "TABLE_QA_ANSWERABLE": 70,
        "TABLE_QA_ABSTENTION_TRAP": 30,
        "MULTI_DOC_SYNTHESIS": 100,
    }

    tiers = Counter(it.expected_tier for it in items)
    assert tiers == {
        "TIER_1_DIRECT": 100,
        "TIER_2_TOOL": 100,
        "TIER_3_AGENTIC": 100,
    }

    forbidden_doc_ids = {"cict_ar_2025", "cict_1h_2026_slides", "bizfinbench_v2_offline_eval"}
    bank_re = re.compile(
        r"\b(jpmorgan|jp\s*morgan|citibank|citigroup|hsbc|ubs|credit\s*suisse|"
        r"goldman\s*sachs|morgan\s*stanley|barclays|deutsche\s*bank|standard\s*chartered|"
        r"dbs|ocbc|uob|bank\s*of\s*america|wells\s*fargo|julius\s*baer|lombard\s*odier|pictet)\b",
        re.IGNORECASE,
    )

    norm_prompts: set[str] = set()
    for it in items:
        assert not (set(it.source_doc_ids) & forbidden_doc_ids)
        assert it.context_chunks, f"Item {it.item_id} missing grounded context_chunks"
        if it.category == "TABLE_QA_ABSTENTION_TRAP":
            assert it.is_unanswerable_trap is True
        norm_p = re.sub(r"[^a-z0-9]+", " ", it.prompt.lower()).strip()
        assert norm_p not in norm_prompts, f"Duplicate prompt on {it.item_id}"
        norm_prompts.add(norm_p)
        assert not bank_re.search(it.model_dump_json()), f"Bank trademark found in {it.item_id}"

    artifact, _ = run_oracle_self_check(DEFAULT_EVAL_FILE, save_result=False)
    assert artifact.total_items == 300
    assert artifact.overall_accuracy == 1.0
    assert artifact.mas_crm_accuracy == 1.0
    assert artifact.table_qa_exact_0pct_accuracy == 1.0
    assert artifact.table_qa_tol_1pct_accuracy == 1.0
    assert artifact.abstention_trap_accuracy == 1.0
    assert artifact.multi_doc_accuracy == 1.0
    assert artifact.router_tier_accuracy == 1.0
    assert artifact.json_schema_valid_rate == 1.0


