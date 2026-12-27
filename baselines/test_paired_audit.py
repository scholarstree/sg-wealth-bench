"""Unit tests for baseline comparison and error breakdown helpers."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from baselines.paired_feasibility_audit import (
    HEAVY_MODEL_ID,
    SMALL_MODEL_ID,
    VLLMServerManager,
    build_paired_feasibility_audit_report,
    compare_paired_artifacts,
    compute_bootstrap_ci,
    compute_error_taxonomy_breakdown,
    compute_exact_mcnemar,
    compute_paired_bootstrap_delta_ci,
    compute_residual_failure_justification,
)
from evals.run_eval import aggregate_eval_artifact
from schemas.contracts import EvalRunArtifact, ItemGradeResult


def _make_synthetic_results(
    *,
    crm_schema_valid: list[bool],
    crm_passed: list[bool],
    crm_errors: list[str | None],
    tqa_passed: list[bool],
    tqa_errors: list[str | None],
    trap_passed: list[bool],
    trap_errors: list[str | None],
    mdoc_passed: list[bool],
    mdoc_errors: list[str | None],
) -> list[ItemGradeResult]:
    results: list[ItemGradeResult] = []

    for idx, (sv, ok, err) in enumerate(zip(crm_schema_valid, crm_passed, crm_errors)):
        results.append(
            ItemGradeResult(
                item_id=f"crm_{idx:03d}",
                category="MAS_CRM_COMPLIANCE",
                passed=ok,
                score=1.0 if ok else (0.5 if sv else 0.0),
                schema_valid=sv,
                red_flag_recall=1.0 if ok else 0.5,
                expected_tier="TIER_1_DIRECT",
                ttft_ms=45.0 + idx,
                total_latency_ms=210.0 + idx * 3,
                prompt_tokens=300,
                completion_tokens=140,
                raw_output="{}",
                error_taxonomy=None if ok else err,
            )
        )

    for idx, (ok, err) in enumerate(zip(tqa_passed, tqa_errors)):
        results.append(
            ItemGradeResult(
                item_id=f"tqa_{idx:03d}",
                category="TABLE_QA_ANSWERABLE",
                passed=ok,
                score=1.0 if ok else 0.0,
                schema_valid=True,
                exact_0pct_pass=ok,
                tol_1pct_pass=ok,
                expected_tier="TIER_2_TOOL",
                ttft_ms=55.0 + idx,
                total_latency_ms=320.0 + idx * 4,
                prompt_tokens=450,
                completion_tokens=95,
                raw_output="Final Answer: 37.2%",
                error_taxonomy=None if ok else err,
            )
        )

    for idx, (ok, err) in enumerate(zip(trap_passed, trap_errors)):
        results.append(
            ItemGradeResult(
                item_id=f"trap_{idx:03d}",
                category="TABLE_QA_ABSTENTION_TRAP",
                passed=ok,
                score=1.0 if ok else 0.0,
                schema_valid=True,
                abstention_pass=ok,
                expected_tier="TIER_2_TOOL",
                ttft_ms=50.0 + idx,
                total_latency_ms=250.0 + idx * 2,
                prompt_tokens=420,
                completion_tokens=80,
                raw_output="Not disclosed",
                error_taxonomy=None if ok else err,
            )
        )

    for idx, (ok, err) in enumerate(zip(mdoc_passed, mdoc_errors)):
        results.append(
            ItemGradeResult(
                item_id=f"mdoc_{idx:03d}",
                category="MULTI_DOC_SYNTHESIS",
                passed=ok,
                score=1.0 if ok else 0.0,
                schema_valid=True,
                exact_0pct_pass=ok,
                tol_1pct_pass=ok,
                expected_tier="TIER_3_AGENTIC",
                ttft_ms=75.0 + idx,
                total_latency_ms=480.0 + idx * 5,
                prompt_tokens=800,
                completion_tokens=190,
                raw_output="Synthesis",
                error_taxonomy=None if ok else err,
            )
        )

    return results


def _build_fixture_triad() -> tuple[EvalRunArtifact, EvalRunArtifact, EvalRunArtifact]:
    """Create paired ZERO_SHOT, FEW_SHOT_GUIDED_JSON, and TOOL_USE artifacts (20 items each)."""
    # ZERO_SHOT: 3/6 CRM fail (2 JSON_PARSE_ERROR, 1 MISSED_COMPLIANCE_RED_FLAG),
    # 2/5 TQA pass, 1/4 Trap pass, 1/5 Multi-doc pass -> 7/20 = 35%
    zs_items = _make_synthetic_results(
        crm_schema_valid=[True, True, True, False, False, True],
        crm_passed=[True, True, True, False, False, False],
        crm_errors=[
            None,
            None,
            None,
            "JSON_PARSE_ERROR",
            "SCHEMA_VALIDATION_ERROR",
            "MISSED_COMPLIANCE_RED_FLAG",
        ],
        tqa_passed=[True, True, False, False, False],
        tqa_errors=[None, None, "NUMERIC_VALUE_MISMATCH", "NUMERIC_VALUE_MISMATCH", "NUMERIC_VALUE_MISMATCH"],
        trap_passed=[True, False, False, False],
        trap_errors=[
            None,
            "HALLUCINATED_UNANSWERABLE_METRIC",
            "HALLUCINATED_UNANSWERABLE_METRIC",
            "HEDGED_NUMERIC_CONFABULATION",
        ],
        mdoc_passed=[True, False, False, False, False],
        mdoc_errors=[
            None,
            "MISSING_SYNTHESIS_KEYWORDS",
            "NUMERIC_VALUE_MISMATCH",
            "FAILED_ABSTENTION",
            "MISSING_SYNTHESIS_KEYWORDS",
        ],
    )

    # FEW_SHOT_GUIDED_JSON: 100% schema_valid on CRM (rescues syntax), but 2 semantic CRM failures remain!
    gj_items = _make_synthetic_results(
        crm_schema_valid=[True, True, True, True, True, True],
        crm_passed=[True, True, True, True, False, False],
        crm_errors=[
            None,
            None,
            None,
            None,
            "PROMISSORY_LANGUAGE_LEAK",
            "MISSED_COMPLIANCE_RED_FLAG",
        ],
        tqa_passed=[True, True, False, False, False],
        tqa_errors=[None, None, "NUMERIC_VALUE_MISMATCH", "NUMERIC_VALUE_MISMATCH", "NUMERIC_VALUE_MISMATCH"],
        trap_passed=[True, False, False, False],
        trap_errors=[
            None,
            "HALLUCINATED_UNANSWERABLE_METRIC",
            "HALLUCINATED_UNANSWERABLE_METRIC",
            "HEDGED_NUMERIC_CONFABULATION",
        ],
        mdoc_passed=[True, False, False, False, False],
        mdoc_errors=[
            None,
            "MISSING_SYNTHESIS_KEYWORDS",
            "NUMERIC_VALUE_MISMATCH",
            "FAILED_ABSTENTION",
            "MISSING_SYNTHESIS_KEYWORDS",
        ],
    )

    # TOOL_USE: rescues 3 TQA items and 1 Multi-doc item, but semantic CRM & Trap hallucinations persist!
    tu_items = _make_synthetic_results(
        crm_schema_valid=[True, True, True, False, True, True],
        crm_passed=[True, True, True, False, False, False],
        crm_errors=[
            None,
            None,
            None,
            "JSON_PARSE_ERROR",
            "PROMISSORY_LANGUAGE_LEAK",
            "MISSED_COMPLIANCE_RED_FLAG",
        ],
        tqa_passed=[True, True, True, True, True],
        tqa_errors=[None, None, None, None, None],
        trap_passed=[True, False, False, False],
        trap_errors=[
            None,
            "HALLUCINATED_UNANSWERABLE_METRIC",
            "HALLUCINATED_UNANSWERABLE_METRIC",
            "HEDGED_NUMERIC_CONFABULATION",
        ],
        mdoc_passed=[True, False, True, False, False],
        mdoc_errors=[
            None,
            "MISSING_SYNTHESIS_KEYWORDS",
            None,
            "FAILED_ABSTENTION",
            "MISSING_SYNTHESIS_KEYWORDS",
        ],
    )

    art_zs = aggregate_eval_artifact(
        zs_items,
        system_name="test_small_zs",
        model_id=SMALL_MODEL_ID,
        strategy="ZERO_SHOT",
        ablation_row=1,
        peak_vram_mb=4200.0,
    )
    art_gj = aggregate_eval_artifact(
        gj_items,
        system_name="test_small_gj",
        model_id=SMALL_MODEL_ID,
        strategy="FEW_SHOT_GUIDED_JSON",
        ablation_row=2,
        peak_vram_mb=4250.0,
    )
    art_tu = aggregate_eval_artifact(
        tu_items,
        system_name="test_small_tu",
        model_id=SMALL_MODEL_ID,
        strategy="TOOL_USE",
        peak_vram_mb=4300.0,
    )
    return art_zs, art_gj, art_tu


def test_bootstrap_ci_determinism_and_bounds() -> None:
    vals = [True] * 60 + [False] * 40
    ci1 = compute_bootstrap_ci(vals, "mean", n_resamples=2000, seed=2026)
    ci2 = compute_bootstrap_ci(vals, "mean", n_resamples=2000, seed=2026)

    assert ci1 == ci2
    assert math.isclose(ci1.point, 0.60, rel_tol=1e-6)
    assert 0.48 <= ci1.ci_low < ci1.point < ci1.ci_high <= 0.72
    assert ci1.n_items == 100

    empty_ci = compute_bootstrap_ci([], "mean")
    assert empty_ci.n_items == 0
    assert empty_ci.point == 0.0

    latencies = [10.0, 20.0, 30.0, 40.0, 200.0]
    p50 = compute_bootstrap_ci(latencies, "p50", n_resamples=500, seed=42)
    p95 = compute_bootstrap_ci(latencies, "p95", n_resamples=500, seed=42)
    assert p50.point == 30.0
    assert p95.point > p50.point


def test_paired_bootstrap_delta_ci() -> None:
    before = [0] * 25 + [1] * 25
    after = [1] * 15 + [0] * 10 + [1] * 25  # +15 rescues, 0 regressions -> +0.30 delta
    delta = compute_paired_bootstrap_delta_ci(before, after, n_resamples=2000, seed=2026)
    assert math.isclose(delta.point, 0.30, rel_tol=1e-6)
    assert delta.ci_low > 0.12
    assert delta.ci_high < 0.48

    with pytest.raises(ValueError, match="identical shape"):
        compute_paired_bootstrap_delta_ci([1, 0], [1])


def test_exact_mcnemar_significance_and_edge_cases() -> None:
    # Case 1: Zero discordant pairs -> p = 1.0
    same = [True, False, True, False]
    mc_same = compute_exact_mcnemar(same, same)
    assert mc_same.discordant_total == 0
    assert mc_same.mcnemar_exact_p_value == 1.0
    assert not mc_same.significant_p_lt_0_05

    # Case 2: Strong asymmetric rescue (18 fail->pass, 1 pass->fail) -> p < 0.001
    before = [False] * 18 + [True] * 1 + [True] * 20 + [False] * 11
    after = [True] * 18 + [False] * 1 + [True] * 20 + [False] * 11
    mc_sig = compute_exact_mcnemar(before, after)
    assert mc_sig.fail_to_pass == 18
    assert mc_sig.pass_to_fail == 1
    assert mc_sig.pass_to_pass == 20
    assert mc_sig.fail_to_fail == 11
    assert mc_sig.net_gain_items == 17
    assert mc_sig.mcnemar_exact_p_value < 0.001
    assert mc_sig.significant_p_lt_0_01

    # Case 3: Balanced discordant pairs (6 rescues, 6 regressions) -> p = 1.0
    b_bal = [False] * 6 + [True] * 6
    a_bal = [True] * 6 + [False] * 6
    mc_bal = compute_exact_mcnemar(b_bal, a_bal)
    assert mc_bal.net_gain_items == 0
    assert math.isclose(mc_bal.mcnemar_exact_p_value, 1.0, rel_tol=1e-6)


def test_error_taxonomy_syntax_vs_semantic_partition() -> None:
    art_zs, art_gj, _ = _build_fixture_triad()
    tax_zs = compute_error_taxonomy_breakdown(art_zs.per_item_results)
    assert tax_zs["syntax_format_failures"] == 2
    assert tax_zs["semantic_domain_failures"] == 11
    assert tax_zs["total_failures"] == 13

    tax_gj = compute_error_taxonomy_breakdown(art_gj.per_item_results)
    assert tax_gj["syntax_format_failures"] == 0
    assert tax_gj["semantic_domain_failures"] == 12


def test_paired_comparison_alignment_and_residual_justification() -> None:
    art_zs, art_gj, art_tu = _build_fixture_triad()

    # Reverse item order in art_tu copy to verify strict ID alignment rather than positional indexing
    shuffled_tu = art_tu.model_copy(
        update={"per_item_results": list(reversed(art_tu.per_item_results))}
    )
    comp = compare_paired_artifacts(
        art_zs, shuffled_tu, comparison_name="ZS -> TU", n_resamples=500, seed=2026
    )
    tm = comp["overall_transition_matrix"]
    assert tm["fail_to_pass"] == 4  # 3 TQA + 1 Multi-doc
    assert tm["pass_to_fail"] == 0
    assert set(comp["rescued_item_ids"]) == {"tqa_002", "tqa_003", "tqa_004", "mdoc_002"}

    # Check Guided JSON syntax transition on MAS_CRM_COMPLIANCE
    comp_gj = compare_paired_artifacts(
        art_zs, art_gj, comparison_name="ZS -> GJ", n_resamples=500, seed=2026
    )
    assert comp_gj["mas_crm_json_schema_valid_transition"]["fail_to_pass"] == 2
    assert comp_gj["mas_crm_json_schema_valid_transition"]["acc_after"] == 1.0

    # Residual failure justification proves semantic CRM + trap hallucinations survive
    residual = compute_residual_failure_justification(art_zs, art_gj, art_tu)
    gap_info = residual["key_findings_justifying_qlora_dpo"]["mas_crm_syntax_vs_semantics"]
    assert gap_info["guided_json_schema_valid_rate"] == 1.0
    assert math.isclose(gap_info["guided_json_mas_crm_accuracy"], 4 / 6, rel_tol=1e-4)
    assert math.isclose(gap_info["semantic_compliance_failure_gap"], 2 / 6, rel_tol=1e-4)

    composite = residual["best_inference_only_composite_policy"]
    # Composite gets 4/6 CRM + 5/5 TQA + 1/4 Trap + 2/5 MDoc = 12/20 = 0.60
    assert math.isclose(composite["composite_overall_accuracy"], 12 / 20, rel_tol=1e-6)
    assert composite["residual_error_taxonomy"]["syntax_format_failures"] == 0
    assert composite["residual_error_taxonomy"]["semantic_domain_failures"] == 8

    # Divergent item_id sets must raise ValueError
    broken_tu = art_tu.model_copy(update={"per_item_results": art_tu.per_item_results[:-1]})
    with pytest.raises(ValueError, match="identical item_id sets"):
        compare_paired_artifacts(art_zs, broken_tu, comparison_name="Broken")


def test_end_to_end_report_generation_and_vllm_command(tmp_path: Path) -> None:
    art_zs, art_gj, art_tu = _build_fixture_triad()
    p_zs = tmp_path / "row1_frozen_small_zero_shot.json"
    p_gj = tmp_path / "row2_frozen_small_guided_json.json"
    p_tu = tmp_path / "baseline_frozen_small_tool_use.json"
    p_bf = tmp_path / "bizfinbench_offline_frozen_small.json"
    p_out = tmp_path / "paired_feasibility_audit_report.json"

    p_zs.write_text(art_zs.model_dump_json(indent=2), encoding="utf-8")
    p_gj.write_text(art_gj.model_dump_json(indent=2), encoding="utf-8")
    p_tu.write_text(art_tu.model_dump_json(indent=2), encoding="utf-8")
    p_bf.write_text(
        json.dumps(
            {
                "run_id": "bf_test",
                "system_name": "small_bf",
                "model_id": SMALL_MODEL_ID,
                "total_items": 4,
                "peak_vram_mb": 4200.0,
                "mean_ttft_ms": 33.0,
                "per_item_results": [
                    {"item_id": "1", "grading_mode": "numeric", "passed": True, "exact_0pct_pass": True, "tol_1pct_pass": True},
                    {"item_id": "2", "grading_mode": "numeric", "passed": False, "exact_0pct_pass": False, "tol_1pct_pass": False},
                    {"item_id": "3", "grading_mode": "exact_text", "passed": True, "exact_0pct_pass": None, "tol_1pct_pass": None},
                    {"item_id": "4", "grading_mode": "exact_text", "passed": False, "exact_0pct_pass": None, "tol_1pct_pass": None},
                ],
            }
        ),
        encoding="utf-8",
    )

    report = build_paired_feasibility_audit_report(
        small_zero_shot_path=p_zs,
        small_guided_json_path=p_gj,
        small_tool_use_path=p_tu,
        small_bizfinbench_path=p_bf,
        heavy_zero_shot_path=tmp_path / "missing_heavy_zs.json",
        heavy_guided_json_path=tmp_path / "missing_heavy_gj.json",
        heavy_tool_use_path=tmp_path / "missing_heavy_tu.json",
        output_path=p_out,
        n_resamples=500,
        seed=2026,
    )
    assert p_out.exists()
    assert report["models_covered"]["small_fast_specialist"] == SMALL_MODEL_ID
    assert report["models_covered"]["heavy_sweep_included"] is False
    assert "bizfinbench_v2_offline" in report["small_model_audit"]

    mgr_small = VLLMServerManager(
        model_id=SMALL_MODEL_ID,
        tool_call_parser="qwen3_coder",
        gpu_memory_utilization=0.65,
    )
    cmd_small = mgr_small.build_command()
    assert SMALL_MODEL_ID in cmd_small
    assert "--language-model-only" in cmd_small
    assert "qwen3_coder" in cmd_small

    mgr_heavy = VLLMServerManager(
        model_id=HEAVY_MODEL_ID,
        tool_call_parser="gemma4",
        gpu_memory_utilization=0.88,
    )
    cmd_heavy = mgr_heavy.build_command()
    assert HEAVY_MODEL_ID in cmd_heavy
    assert "gemma4" in cmd_heavy
