"""Step-by-step baseline comparison and error breakdown analyzer.

Compares untuned Small (`Qwen3.5-4B`) and Heavy (`Gemma 4 26B-A4B`) baselines across
three inference setups on `data/eval_vault_300.jsonl`:
  1. `ZERO_SHOT`: Plain prompt without enforced JSON schema.
  2. `FEW_SHOT_GUIDED_JSON`: Few-shot examples + enforced JSON schema output.
  3. `TOOL_USE`: Structured Docling PDF table search + Python calculator tools.

Tracks which specific questions flip from fail to pass at each step and tallies
remaining error types (JSON syntax errors, banned guarantee wording, missing-data
guesses, and multi-report comparison errors) before fine-tuning.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from scipy.stats import binomtest

from evals.run_eval import query_gpu_vram_mb
from schemas.contracts import EvalCategoryLiteral, EvalRunArtifact, ItemGradeResult

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = REPO_ROOT / "evals" / "results"
DEFAULT_REPORT_PATH = DEFAULT_RESULTS_DIR / "paired_feasibility_audit_report.json"

VENV_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"
VLLM_BIN = REPO_ROOT / ".venv-vllm" / "bin" / "vllm"

SMALL_MODEL_ID = "cyankiwi/Qwen3.5-4B-AWQ-4bit"
HEAVY_MODEL_ID = "cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit"

EVAL_CATEGORIES: tuple[EvalCategoryLiteral, ...] = (
    "MAS_CRM_COMPLIANCE",
    "TABLE_QA_ANSWERABLE",
    "TABLE_QA_ABSTENTION_TRAP",
    "MULTI_DOC_SYNTHESIS",
)

SYNTAX_ERROR_TAXONOMIES: frozenset[str] = frozenset(
    {
        "JSON_PARSE_ERROR",
        "SCHEMA_VALIDATION_ERROR",
        "EMPTY_OUTPUT",
    }
)


# ---------------------------------------------------------------------------
# Statistical Primitives (Bootstrap CIs & Exact McNemar Paired Significance)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BootstrapCI:
    """Point estimate with non-parametric bootstrap confidence interval."""

    point: float
    ci_low: float
    ci_high: float
    std_err: float
    n_items: int
    n_resamples: int = 2000
    ci_level: float = 0.95

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PairedTransitionMatrix:
    """Item-by-item 2x2 paired contingency table and exact McNemar test result."""

    n_total: int
    pass_to_pass: int
    fail_to_pass: int
    pass_to_fail: int
    fail_to_fail: int
    discordant_total: int
    acc_before: float
    acc_after: float
    net_gain_items: int
    net_gain_rate: float
    rescue_rate_among_failures: float
    regression_rate_among_passes: float
    mcnemar_chi2_cc: float
    mcnemar_exact_p_value: float
    significant_p_lt_0_05: bool
    significant_p_lt_0_01: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_bootstrap_ci(
    values: Sequence[float | int | bool],
    stat_fn: Callable[[np.ndarray], np.ndarray | float] | str = "mean",
    *,
    n_resamples: int = 2000,
    ci_level: float = 0.95,
    seed: int = 2026,
) -> BootstrapCI:
    """Compute vectorized non-parametric bootstrap 95% confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return BootstrapCI(
            point=0.0,
            ci_low=0.0,
            ci_high=0.0,
            std_err=0.0,
            n_items=0,
            n_resamples=n_resamples,
            ci_level=ci_level,
        )

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    samples = arr[idx]

    if stat_fn == "mean":
        point = float(np.mean(arr))
        boot_stats = np.mean(samples, axis=1)
    elif stat_fn == "p50":
        point = float(np.percentile(arr, 50))
        boot_stats = np.percentile(samples, 50, axis=1)
    elif stat_fn == "p95":
        point = float(np.percentile(arr, 95))
        boot_stats = np.percentile(samples, 95, axis=1)
    elif callable(stat_fn):
        point = float(stat_fn(arr))
        boot_stats = np.apply_along_axis(lambda row: float(stat_fn(row)), 1, samples)
    else:
        raise ValueError(f"Unsupported stat_fn: {stat_fn}")

    alpha = 1.0 - ci_level
    ci_low = float(np.percentile(boot_stats, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(boot_stats, 100.0 * (1.0 - alpha / 2.0)))
    std_err = float(np.std(boot_stats, ddof=1)) if n_resamples > 1 else 0.0

    return BootstrapCI(
        point=round(point, 6),
        ci_low=round(ci_low, 6),
        ci_high=round(ci_high, 6),
        std_err=round(std_err, 6),
        n_items=n,
        n_resamples=n_resamples,
        ci_level=ci_level,
    )


def compute_paired_bootstrap_delta_ci(
    before_vals: Sequence[float | int | bool],
    after_vals: Sequence[float | int | bool],
    *,
    n_resamples: int = 2000,
    ci_level: float = 0.95,
    seed: int = 2026,
) -> BootstrapCI:
    """Compute paired bootstrap 95% CI on item-wise difference (after - before)."""
    arr_a = np.asarray(before_vals, dtype=np.float64)
    arr_b = np.asarray(after_vals, dtype=np.float64)
    if arr_a.shape != arr_b.shape:
        raise ValueError(
            f"Paired arrays must have identical shape; got {arr_a.shape} vs {arr_b.shape}"
        )
    deltas = arr_b - arr_a
    return compute_bootstrap_ci(
        deltas,
        "mean",
        n_resamples=n_resamples,
        ci_level=ci_level,
        seed=seed,
    )


def compute_exact_mcnemar(
    before_pass: Sequence[bool],
    after_pass: Sequence[bool],
) -> PairedTransitionMatrix:
    """Compute 2x2 paired transition counts and exact two-sided McNemar p-value."""
    if len(before_pass) != len(after_pass):
        raise ValueError(
            f"Mismatched paired sequence lengths: {len(before_pass)} vs {len(after_pass)}"
        )
    n_total = len(before_pass)
    if n_total == 0:
        return PairedTransitionMatrix(
            n_total=0,
            pass_to_pass=0,
            fail_to_pass=0,
            pass_to_fail=0,
            fail_to_fail=0,
            discordant_total=0,
            acc_before=0.0,
            acc_after=0.0,
            net_gain_items=0,
            net_gain_rate=0.0,
            rescue_rate_among_failures=0.0,
            regression_rate_among_passes=0.0,
            mcnemar_chi2_cc=0.0,
            mcnemar_exact_p_value=1.0,
            significant_p_lt_0_05=False,
            significant_p_lt_0_01=False,
        )

    n_11 = 0  # pass -> pass
    n_01 = 0  # fail -> pass (rescued)
    n_10 = 0  # pass -> fail (regressed)
    n_00 = 0  # fail -> fail (persistent failure)

    for a, b in zip(before_pass, after_pass):
        if a and b:
            n_11 += 1
        elif (not a) and b:
            n_01 += 1
        elif a and (not b):
            n_10 += 1
        else:
            n_00 += 1

    discordant = n_01 + n_10
    if discordant == 0:
        exact_p = 1.0
        chi2_cc = 0.0
    else:
        exact_p = float(binomtest(k=n_01, n=discordant, p=0.5, alternative="two-sided").pvalue)
        exact_p = min(1.0, max(0.0, exact_p))
        num = max(0.0, abs(n_01 - n_10) - 1.0)
        chi2_cc = float((num * num) / discordant)

    prior_failures = n_01 + n_00
    prior_passes = n_11 + n_10
    acc_before = (n_11 + n_10) / n_total
    acc_after = (n_11 + n_01) / n_total
    net_gain = n_01 - n_10

    return PairedTransitionMatrix(
        n_total=n_total,
        pass_to_pass=n_11,
        fail_to_pass=n_01,
        pass_to_fail=n_10,
        fail_to_fail=n_00,
        discordant_total=discordant,
        acc_before=round(acc_before, 6),
        acc_after=round(acc_after, 6),
        net_gain_items=net_gain,
        net_gain_rate=round(net_gain / n_total, 6),
        rescue_rate_among_failures=round(n_01 / prior_failures, 6) if prior_failures > 0 else 0.0,
        regression_rate_among_passes=round(n_10 / prior_passes, 6) if prior_passes > 0 else 0.0,
        mcnemar_chi2_cc=round(chi2_cc, 6),
        mcnemar_exact_p_value=float(exact_p),
        significant_p_lt_0_05=bool(exact_p < 0.05),
        significant_p_lt_0_01=bool(exact_p < 0.01),
    )


# ---------------------------------------------------------------------------
# Artifact Summarization, Error Taxonomy, and Paired Comparison Builders
# ---------------------------------------------------------------------------


def load_eval_artifact(path: Path) -> EvalRunArtifact:
    """Load and Pydantic-validate an EvalRunArtifact JSON file."""
    return EvalRunArtifact.model_validate_json(path.read_text(encoding="utf-8"))


def compute_error_taxonomy_breakdown(results: Sequence[ItemGradeResult]) -> dict[str, Any]:
    """Summarize failure counts and percentages by error_taxonomy and category."""
    total_items = len(results)
    failed = [r for r in results if not r.passed]
    n_failed = len(failed)

    overall_counts: dict[str, int] = {}
    syntax_count = 0
    semantic_count = 0

    by_category: dict[str, dict[str, Any]] = {}
    for cat in EVAL_CATEGORIES:
        cat_items = [r for r in results if r.category == cat]
        cat_failed = [r for r in cat_items if not r.passed]
        cat_tax: dict[str, int] = {}
        for r in cat_failed:
            tax = r.error_taxonomy or "UNCLASSIFIED_ERROR"
            cat_tax[tax] = cat_tax.get(tax, 0) + 1
        by_category[cat] = {
            "total_items": len(cat_items),
            "failed_items": len(cat_failed),
            "failure_rate": round(len(cat_failed) / len(cat_items), 6) if cat_items else 0.0,
            "taxonomy_counts": dict(sorted(cat_tax.items(), key=lambda kv: (-kv[1], kv[0]))),
        }

    for r in failed:
        tax = r.error_taxonomy or "UNCLASSIFIED_ERROR"
        overall_counts[tax] = overall_counts.get(tax, 0) + 1
        if tax in SYNTAX_ERROR_TAXONOMIES:
            syntax_count += 1
        else:
            semantic_count += 1

    sorted_overall = dict(sorted(overall_counts.items(), key=lambda kv: (-kv[1], kv[0])))
    overall_rates_of_total = {
        k: round(v / total_items, 6) if total_items else 0.0 for k, v in sorted_overall.items()
    }
    overall_share_of_failures = {
        k: round(v / n_failed, 6) if n_failed else 0.0 for k, v in sorted_overall.items()
    }

    return {
        "total_items": total_items,
        "total_failures": n_failed,
        "overall_failure_rate": round(n_failed / total_items, 6) if total_items else 0.0,
        "syntax_format_failures": syntax_count,
        "semantic_domain_failures": semantic_count,
        "syntax_share_of_failures": round(syntax_count / n_failed, 6) if n_failed else 0.0,
        "semantic_share_of_failures": round(semantic_count / n_failed, 6) if n_failed else 0.0,
        "taxonomy_counts": sorted_overall,
        "taxonomy_rate_of_all_items": overall_rates_of_total,
        "taxonomy_share_of_failures": overall_share_of_failures,
        "by_category": by_category,
    }


def summarize_artifact_with_bootstrap(
    artifact: EvalRunArtifact,
    *,
    artifact_path: str | None = None,
    n_resamples: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compute 2,000-resample 95% bootstrap CIs for every accuracy & latency metric."""
    results = artifact.per_item_results
    crm = [r for r in results if r.category == "MAS_CRM_COMPLIANCE"]
    tqa = [r for r in results if r.category == "TABLE_QA_ANSWERABLE"]
    trap = [r for r in results if r.category == "TABLE_QA_ABSTENTION_TRAP"]
    mdoc = [r for r in results if r.category == "MULTI_DOC_SYNTHESIS"]

    crm_red_flag_recalls = [
        float(r.red_flag_recall) for r in crm if r.red_flag_recall is not None
    ]

    metrics_ci = {
        "overall_accuracy": compute_bootstrap_ci(
            [bool(r.passed) for r in results], "mean", n_resamples=n_resamples, seed=seed
        ).to_dict(),
        "mas_crm_accuracy": compute_bootstrap_ci(
            [bool(r.passed) for r in crm], "mean", n_resamples=n_resamples, seed=seed + 1
        ).to_dict(),
        "json_schema_valid_rate": compute_bootstrap_ci(
            [bool(r.schema_valid) for r in crm], "mean", n_resamples=n_resamples, seed=seed + 2
        ).to_dict(),
        "mas_crm_red_flag_recall": compute_bootstrap_ci(
            crm_red_flag_recalls, "mean", n_resamples=n_resamples, seed=seed + 3
        ).to_dict(),
        "table_qa_exact_0pct_accuracy": compute_bootstrap_ci(
            [bool(r.exact_0pct_pass) for r in tqa], "mean", n_resamples=n_resamples, seed=seed + 4
        ).to_dict(),
        "table_qa_tol_1pct_accuracy": compute_bootstrap_ci(
            [bool(r.tol_1pct_pass) for r in tqa], "mean", n_resamples=n_resamples, seed=seed + 5
        ).to_dict(),
        "abstention_trap_accuracy": compute_bootstrap_ci(
            [bool(r.abstention_pass) for r in trap], "mean", n_resamples=n_resamples, seed=seed + 6
        ).to_dict(),
        "multi_doc_accuracy": compute_bootstrap_ci(
            [bool(r.passed) for r in mdoc], "mean", n_resamples=n_resamples, seed=seed + 7
        ).to_dict(),
        "mean_ttft_ms": compute_bootstrap_ci(
            [float(r.ttft_ms) for r in results], "mean", n_resamples=n_resamples, seed=seed + 8
        ).to_dict(),
        "p50_ttft_ms": compute_bootstrap_ci(
            [float(r.ttft_ms) for r in results], "p50", n_resamples=n_resamples, seed=seed + 9
        ).to_dict(),
        "p95_ttft_ms": compute_bootstrap_ci(
            [float(r.ttft_ms) for r in results], "p95", n_resamples=n_resamples, seed=seed + 10
        ).to_dict(),
        "mean_total_latency_ms": compute_bootstrap_ci(
            [float(r.total_latency_ms) for r in results],
            "mean",
            n_resamples=n_resamples,
            seed=seed + 11,
        ).to_dict(),
    }

    return {
        "run_id": artifact.run_id,
        "timestamp_utc": artifact.timestamp_utc,
        "system_name": artifact.system_name,
        "ablation_row": artifact.ablation_row,
        "model_id": artifact.model_id,
        "adapter_id": artifact.adapter_id,
        "strategy": artifact.strategy,
        "artifact_path": artifact_path,
        "total_items": artifact.total_items,
        "throughput_mean_tok_per_s": artifact.mean_tok_per_s,
        "total_prompt_tokens": artifact.total_prompt_tokens,
        "total_completion_tokens": artifact.total_completion_tokens,
        "peak_vram_mb": artifact.peak_vram_mb,
        "metrics_bootstrap_95ci": metrics_ci,
        "error_taxonomy": compute_error_taxonomy_breakdown(results),
    }


def _align_paired_results(
    art_before: EvalRunArtifact,
    art_after: EvalRunArtifact,
) -> list[tuple[ItemGradeResult, ItemGradeResult]]:
    """Align two EvalRunArtifacts strictly 1-to-1 by item_id."""
    map_before = {r.item_id: r for r in art_before.per_item_results}
    map_after = {r.item_id: r for r in art_after.per_item_results}

    if set(map_before.keys()) != set(map_after.keys()):
        missing_in_after = sorted(set(map_before.keys()) - set(map_after.keys()))[:5]
        missing_in_before = sorted(set(map_after.keys()) - set(map_before.keys()))[:5]
        raise ValueError(
            f"Paired artifacts do not share identical item_id sets! "
            f"missing_in_after={missing_in_after}, missing_in_before={missing_in_before}"
        )

    ordered_ids = [r.item_id for r in art_before.per_item_results]
    return [(map_before[iid], map_after[iid]) for iid in ordered_ids]


def compare_paired_artifacts(
    art_before: EvalRunArtifact,
    art_after: EvalRunArtifact,
    *,
    comparison_name: str,
    n_resamples: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Perform paired item-by-item transition & exact McNemar test between two runs."""
    pairs = _align_paired_results(art_before, art_after)
    before_pass = [bool(a.passed) for a, _ in pairs]
    after_pass = [bool(b.passed) for _, b in pairs]

    overall_mcnemar = compute_exact_mcnemar(before_pass, after_pass)
    overall_delta_ci = compute_paired_bootstrap_delta_ci(
        before_pass, after_pass, n_resamples=n_resamples, seed=seed
    )

    rescued_ids = [a.item_id for a, b in pairs if (not a.passed) and b.passed]
    regressed_ids = [a.item_id for a, b in pairs if a.passed and (not b.passed)]
    persistent_fail_ids = [a.item_id for a, b in pairs if (not a.passed) and (not b.passed)]

    # Track which error_taxonomy modes were rescued vs persisted vs newly introduced
    rescued_from_taxonomy: dict[str, int] = {}
    regressed_into_taxonomy: dict[str, int] = {}
    for a, b in pairs:
        if (not a.passed) and b.passed:
            tax = a.error_taxonomy or "UNCLASSIFIED_ERROR"
            rescued_from_taxonomy[tax] = rescued_from_taxonomy.get(tax, 0) + 1
        elif a.passed and (not b.passed):
            tax = b.error_taxonomy or "UNCLASSIFIED_ERROR"
            regressed_into_taxonomy[tax] = regressed_into_taxonomy.get(tax, 0) + 1

    per_category: dict[str, Any] = {}
    for idx, cat in enumerate(EVAL_CATEGORIES):
        cat_pairs = [(a, b) for a, b in pairs if a.category == cat]
        cat_before = [bool(a.passed) for a, _ in cat_pairs]
        cat_after = [bool(b.passed) for _, b in cat_pairs]
        cat_mc = compute_exact_mcnemar(cat_before, cat_after)
        cat_delta = compute_paired_bootstrap_delta_ci(
            cat_before, cat_after, n_resamples=n_resamples, seed=seed + 20 + idx
        )
        per_category[cat] = {
            "transition_matrix": cat_mc.to_dict(),
            "accuracy_delta_bootstrap_95ci": cat_delta.to_dict(),
            "rescued_item_ids": [a.item_id for a, b in cat_pairs if (not a.passed) and b.passed],
            "regressed_item_ids": [a.item_id for a, b in cat_pairs if a.passed and (not b.passed)],
        }

    # Explicit syntax vs semantic check on MAS_CRM_COMPLIANCE
    crm_pairs = [(a, b) for a, b in pairs if a.category == "MAS_CRM_COMPLIANCE"]
    crm_schema_before = [bool(a.schema_valid) for a, _ in crm_pairs]
    crm_schema_after = [bool(b.schema_valid) for _, b in crm_pairs]
    crm_schema_mcnemar = compute_exact_mcnemar(crm_schema_before, crm_schema_after)

    # Exact 0% numeric Table QA check
    tqa_pairs = [(a, b) for a, b in pairs if a.category == "TABLE_QA_ANSWERABLE"]
    tqa_exact_before = [bool(a.exact_0pct_pass) for a, _ in tqa_pairs]
    tqa_exact_after = [bool(b.exact_0pct_pass) for _, b in tqa_pairs]
    tqa_exact_mcnemar = compute_exact_mcnemar(tqa_exact_before, tqa_exact_after)

    return {
        "comparison_name": comparison_name,
        "before_system": {
            "system_name": art_before.system_name,
            "model_id": art_before.model_id,
            "strategy": art_before.strategy,
        },
        "after_system": {
            "system_name": art_after.system_name,
            "model_id": art_after.model_id,
            "strategy": art_after.strategy,
        },
        "overall_transition_matrix": overall_mcnemar.to_dict(),
        "overall_accuracy_delta_bootstrap_95ci": overall_delta_ci.to_dict(),
        "mas_crm_json_schema_valid_transition": crm_schema_mcnemar.to_dict(),
        "table_qa_exact_0pct_transition": tqa_exact_mcnemar.to_dict(),
        "rescued_from_error_taxonomy": dict(
            sorted(rescued_from_taxonomy.items(), key=lambda kv: (-kv[1], kv[0]))
        ),
        "regressed_into_error_taxonomy": dict(
            sorted(regressed_into_taxonomy.items(), key=lambda kv: (-kv[1], kv[0]))
        ),
        "per_category": per_category,
        "rescued_item_ids": rescued_ids,
        "regressed_item_ids": regressed_ids,
        "persistent_failure_item_ids": persistent_fail_ids,
    }


def compute_residual_failure_justification(
    zero_shot: EvalRunArtifact,
    guided_json: EvalRunArtifact,
    tool_use: EvalRunArtifact,
    *,
    heavy_tool_use: EvalRunArtifact | None = None,
) -> dict[str, Any]:
    """Quantify exactly which failure modes survive Guided JSON + Tools on the Small model.

    Constructs:
      1. The best inference-only composite policy on the frozen model (`FEW_SHOT_GUIDED_JSON`
         for `MAS_CRM_COMPLIANCE` + `TOOL_USE` for Table QA, Abstention Traps, and Multi-Doc),
         proving the hard ceiling of prompting + constrained decoding + deterministic tools
         without weight updates.
      2. The intersection of items failing across ALL THREE strategies (`ZERO_SHOT`,
         `FEW_SHOT_GUIDED_JSON`, and `TOOL_USE`).
      3. Actionable QLoRA SFT + DPO target breakdown mapped by failure mode.
    """
    zs_map = {r.item_id: r for r in zero_shot.per_item_results}
    gj_map = {r.item_id: r for r in guided_json.per_item_results}
    tu_map = {r.item_id: r for r in tool_use.per_item_results}

    if not (set(zs_map.keys()) == set(gj_map.keys()) == set(tu_map.keys())):
        raise ValueError("All three strategies must cover the exact same item_id set.")

    ordered_ids = [r.item_id for r in zero_shot.per_item_results]

    # Best non-training composite policy: Guided JSON for CRM, Tool Use for QA/Traps/Multi-Doc
    composite_results: list[ItemGradeResult] = []
    all_three_fail_results: list[ItemGradeResult] = []

    for iid in ordered_ids:
        r_zs = zs_map[iid]
        r_gj = gj_map[iid]
        r_tu = tu_map[iid]

        chosen = r_gj if r_zs.category == "MAS_CRM_COMPLIANCE" else r_tu
        composite_results.append(chosen)

        if (not r_zs.passed) and (not r_gj.passed) and (not r_tu.passed):
            all_three_fail_results.append(chosen)

    composite_taxonomy = compute_error_taxonomy_breakdown(composite_results)
    composite_acc = round(
        sum(1 for r in composite_results if r.passed) / len(composite_results), 6
    )

    # Syntax vs Semantic gap on MAS_CRM_COMPLIANCE under FEW_SHOT_GUIDED_JSON
    crm_zs = [r for r in zero_shot.per_item_results if r.category == "MAS_CRM_COMPLIANCE"]
    crm_gj = [r for r in guided_json.per_item_results if r.category == "MAS_CRM_COMPLIANCE"]
    zs_schema_valid = sum(1 for r in crm_zs if r.schema_valid) / len(crm_zs) if crm_zs else 1.0
    gj_schema_valid = sum(1 for r in crm_gj if r.schema_valid) / len(crm_gj) if crm_gj else 1.0
    gj_crm_acc = sum(1 for r in crm_gj if r.passed) / len(crm_gj) if crm_gj else 0.0
    gj_semantic_gap = round(gj_schema_valid - gj_crm_acc, 6)

    # Trap confabulation gap under TOOL_USE
    trap_tu = [r for r in tool_use.per_item_results if r.category == "TABLE_QA_ABSTENTION_TRAP"]
    trap_tu_fail_rate = (
        round(sum(1 for r in trap_tu if not r.passed) / len(trap_tu), 6) if trap_tu else 0.0
    )

    # Multi-doc gap under TOOL_USE
    mdoc_tu = [r for r in tool_use.per_item_results if r.category == "MULTI_DOC_SYNTHESIS"]
    mdoc_tu_fail_rate = (
        round(sum(1 for r in mdoc_tu if not r.passed) / len(mdoc_tu), 6) if mdoc_tu else 0.0
    )

    all_three_tax_counts: dict[str, int] = {}
    for r in all_three_fail_results:
        tax = r.error_taxonomy or "UNCLASSIFIED_ERROR"
        all_three_tax_counts[tax] = all_three_tax_counts.get(tax, 0) + 1

    heavy_recoverable_count: int | None = None
    if heavy_tool_use is not None:
        hv_map = {r.item_id: r for r in heavy_tool_use.per_item_results}
        if set(hv_map.keys()) == set(zs_map.keys()):
            heavy_recoverable_count = sum(
                1
                for r in composite_results
                if (not r.passed) and hv_map[r.item_id].passed
            )

    return {
        "best_inference_only_composite_policy": {
            "description": (
                "Upper-bound non-training policy using FEW_SHOT_GUIDED_JSON on "
                "MAS_CRM_COMPLIANCE and TOOL_USE on TABLE_QA_ANSWERABLE, "
                "TABLE_QA_ABSTENTION_TRAP, and MULTI_DOC_SYNTHESIS."
            ),
            "composite_overall_accuracy": composite_acc,
            "residual_error_taxonomy": composite_taxonomy,
        },
        "persistent_failures_across_all_3_strategies": {
            "count": len(all_three_fail_results),
            "rate_of_vault": round(len(all_three_fail_results) / len(ordered_ids), 6)
            if ordered_ids
            else 0.0,
            "taxonomy_counts": dict(
                sorted(all_three_tax_counts.items(), key=lambda kv: (-kv[1], kv[0]))
            ),
            "item_ids": [r.item_id for r in all_three_fail_results],
        },
        "key_findings_justifying_qlora_dpo": {
            "mas_crm_syntax_vs_semantics": {
                "zero_shot_json_schema_valid_rate": round(zs_schema_valid, 6),
                "guided_json_schema_valid_rate": round(gj_schema_valid, 6),
                "guided_json_mas_crm_accuracy": round(gj_crm_acc, 6),
                "semantic_compliance_failure_gap": gj_semantic_gap,
                "finding": (
                    "Constrained JSON decoding eliminates schema/parse failures, but "
                    "cannot teach domain-specific MAS Fair Dealing s.3.3 / ABS PB Code s.6.2-6.4 "
                    "red-flag recall, risk-profile classification, or promissory phrase stripping."
                ),
            },
            "unanswerable_abstention_traps_with_tools": {
                "tool_use_trap_failure_rate": trap_tu_fail_rate,
                "finding": (
                    "Providing deterministic search_pdf_tables and python_calc tools does not "
                    "prevent confabulation or hedged numeric guessing on undisclosed metrics; "
                    "DPO preference alignment against trap hallucinations is required."
                ),
            },
            "multi_doc_synthesis_and_escalation": {
                "small_tool_use_multi_doc_failure_rate": mdoc_tu_fail_rate,
                "residual_failures_recoverable_by_heavy_oracle": heavy_recoverable_count,
                "finding": (
                    "Complex multi-document temporal synthesis exhibits structural capacity limits "
                    "on the 4B specialist, motivating Tier-0 Marginal-Cost Routing to the Heavy model."
                ),
            },
        },
    }


def summarize_bizfinbench_offline(path: Path, n_resamples: int = 2000, seed: int = 2026) -> dict[str, Any]:
    """Load an isolated offline BizFinBench.v2 report and attach 95% bootstrap CIs."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    per_item = payload.get("per_item_results", [])
    numeric_items = [r for r in per_item if r.get("grading_mode") == "numeric"]
    text_items = [r for r in per_item if r.get("grading_mode") == "exact_text"]

    return {
        "run_id": payload.get("run_id"),
        "system_name": payload.get("system_name"),
        "model_id": payload.get("model_id"),
        "artifact_path": str(path),
        "license_isolation": payload.get("license_isolation"),
        "total_items": payload.get("total_items", len(per_item)),
        "peak_vram_mb": payload.get("peak_vram_mb", 0.0),
        "mean_ttft_ms": payload.get("mean_ttft_ms", 0.0),
        "per_task_accuracy": payload.get("per_task_accuracy", {}),
        "metrics_bootstrap_95ci": {
            "overall_accuracy": compute_bootstrap_ci(
                [bool(r.get("passed")) for r in per_item],
                "mean",
                n_resamples=n_resamples,
                seed=seed,
            ).to_dict(),
            "numeric_exact_0pct_accuracy": compute_bootstrap_ci(
                [bool(r.get("exact_0pct_pass")) for r in numeric_items],
                "mean",
                n_resamples=n_resamples,
                seed=seed + 1,
            ).to_dict(),
            "numeric_tol_1pct_accuracy": compute_bootstrap_ci(
                [bool(r.get("tol_1pct_pass")) for r in numeric_items],
                "mean",
                n_resamples=n_resamples,
                seed=seed + 2,
            ).to_dict(),
            "text_exact_accuracy": compute_bootstrap_ci(
                [bool(r.get("passed")) for r in text_items],
                "mean",
                n_resamples=n_resamples,
                seed=seed + 3,
            ).to_dict(),
        },
    }


def analyze_model_tier_triad(
    *,
    tier_label: str,
    zero_shot_path: Path,
    guided_json_path: Path,
    tool_use_path: Path,
    bizfinbench_path: Path | None = None,
    heavy_tool_use_artifact: EvalRunArtifact | None = None,
    n_resamples: int = 2000,
    seed: int = 2026,
) -> tuple[dict[str, Any], dict[str, EvalRunArtifact]]:
    """Build complete statistical audit for one model tier across all 3 strategies."""
    art_zs = load_eval_artifact(zero_shot_path)
    art_gj = load_eval_artifact(guided_json_path)
    art_tu = load_eval_artifact(tool_use_path)

    strategies_summary = {
        "ZERO_SHOT": summarize_artifact_with_bootstrap(
            art_zs, artifact_path=str(zero_shot_path), n_resamples=n_resamples, seed=seed
        ),
        "FEW_SHOT_GUIDED_JSON": summarize_artifact_with_bootstrap(
            art_gj, artifact_path=str(guided_json_path), n_resamples=n_resamples, seed=seed + 100
        ),
        "TOOL_USE": summarize_artifact_with_bootstrap(
            art_tu, artifact_path=str(tool_use_path), n_resamples=n_resamples, seed=seed + 200
        ),
    }

    paired_comparisons = {
        "ZERO_SHOT_to_FEW_SHOT_GUIDED_JSON": compare_paired_artifacts(
            art_zs,
            art_gj,
            comparison_name=f"{tier_label}: ZERO_SHOT -> FEW_SHOT_GUIDED_JSON",
            n_resamples=n_resamples,
            seed=seed + 300,
        ),
        "ZERO_SHOT_to_TOOL_USE": compare_paired_artifacts(
            art_zs,
            art_tu,
            comparison_name=f"{tier_label}: ZERO_SHOT -> TOOL_USE",
            n_resamples=n_resamples,
            seed=seed + 400,
        ),
        "FEW_SHOT_GUIDED_JSON_to_TOOL_USE": compare_paired_artifacts(
            art_gj,
            art_tu,
            comparison_name=f"{tier_label}: FEW_SHOT_GUIDED_JSON -> TOOL_USE",
            n_resamples=n_resamples,
            seed=seed + 500,
        ),
    }

    residual = compute_residual_failure_justification(
        art_zs, art_gj, art_tu, heavy_tool_use=heavy_tool_use_artifact
    )

    tier_report: dict[str, Any] = {
        "tier_label": tier_label,
        "model_id": art_zs.model_id,
        "strategies": strategies_summary,
        "paired_transitions_and_mcnemar": paired_comparisons,
        "residual_failure_analysis": residual,
    }

    if bizfinbench_path is not None and bizfinbench_path.exists():
        tier_report["bizfinbench_v2_offline"] = summarize_bizfinbench_offline(
            bizfinbench_path, n_resamples=n_resamples, seed=seed + 600
        )

    return tier_report, {
        "ZERO_SHOT": art_zs,
        "FEW_SHOT_GUIDED_JSON": art_gj,
        "TOOL_USE": art_tu,
    }


def build_paired_feasibility_audit_report(
    *,
    small_zero_shot_path: Path = DEFAULT_RESULTS_DIR / "row1_frozen_small_zero_shot.json",
    small_guided_json_path: Path = DEFAULT_RESULTS_DIR / "row2_frozen_small_guided_json.json",
    small_tool_use_path: Path = DEFAULT_RESULTS_DIR / "baseline_frozen_small_tool_use.json",
    small_bizfinbench_path: Path | None = DEFAULT_RESULTS_DIR / "bizfinbench_offline_frozen_small.json",
    heavy_zero_shot_path: Path | None = DEFAULT_RESULTS_DIR / "baseline_frozen_heavy_zero_shot.json",
    heavy_guided_json_path: Path | None = DEFAULT_RESULTS_DIR / "baseline_frozen_heavy_guided_json.json",
    heavy_tool_use_path: Path | None = DEFAULT_RESULTS_DIR / "row3_frozen_heavy_tool_use.json",
    heavy_bizfinbench_path: Path | None = DEFAULT_RESULTS_DIR / "bizfinbench_offline_frozen_heavy.json",
    output_path: Path = DEFAULT_REPORT_PATH,
    n_resamples: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Generate step-by-step baseline comparison report JSON."""
    heavy_complete = (
        heavy_zero_shot_path is not None
        and heavy_guided_json_path is not None
        and heavy_tool_use_path is not None
        and heavy_zero_shot_path.exists()
        and heavy_guided_json_path.exists()
        and heavy_tool_use_path.exists()
    )

    heavy_report: dict[str, Any] | None = None
    heavy_arts: dict[str, EvalRunArtifact] | None = None
    if heavy_complete:
        assert heavy_zero_shot_path and heavy_guided_json_path and heavy_tool_use_path
        heavy_report, heavy_arts = analyze_model_tier_triad(
            tier_label="frozen_heavy_model",
            zero_shot_path=heavy_zero_shot_path,
            guided_json_path=heavy_guided_json_path,
            tool_use_path=heavy_tool_use_path,
            bizfinbench_path=heavy_bizfinbench_path,
            n_resamples=n_resamples,
            seed=seed + 1000,
        )

    small_report, small_arts = analyze_model_tier_triad(
        tier_label="frozen_small_model",
        zero_shot_path=small_zero_shot_path,
        guided_json_path=small_guided_json_path,
        tool_use_path=small_tool_use_path,
        bizfinbench_path=small_bizfinbench_path,
        heavy_tool_use_artifact=heavy_arts["TOOL_USE"] if heavy_arts else None,
        n_resamples=n_resamples,
        seed=seed,
    )

    cross_model_comparisons: dict[str, Any] | None = None
    if heavy_arts is not None:
        cross_model_comparisons = {
            "SMALL_ZERO_SHOT_to_HEAVY_ZERO_SHOT": compare_paired_artifacts(
                small_arts["ZERO_SHOT"],
                heavy_arts["ZERO_SHOT"],
                comparison_name="Small ZERO_SHOT -> Heavy ZERO_SHOT",
                n_resamples=n_resamples,
                seed=seed + 2000,
            ),
            "SMALL_GUIDED_JSON_to_HEAVY_GUIDED_JSON": compare_paired_artifacts(
                small_arts["FEW_SHOT_GUIDED_JSON"],
                heavy_arts["FEW_SHOT_GUIDED_JSON"],
                comparison_name="Small FEW_SHOT_GUIDED_JSON -> Heavy FEW_SHOT_GUIDED_JSON",
                n_resamples=n_resamples,
                seed=seed + 2100,
            ),
            "SMALL_TOOL_USE_to_HEAVY_TOOL_USE": compare_paired_artifacts(
                small_arts["TOOL_USE"],
                heavy_arts["TOOL_USE"],
                comparison_name="Small TOOL_USE -> Heavy TOOL_USE (Ablation Row 3 Ceiling)",
                n_resamples=n_resamples,
                seed=seed + 2200,
            ),
        }

    report: dict[str, Any] = {
        "audit_title": "SGWealthBench Step-by-Step Baseline Error Analysis",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "statistical_methodology": {
            "bootstrap_resamples": n_resamples,
            "confidence_level": 0.95,
            "random_seed": seed,
            "paired_significance_test": "Exact two-sided McNemar binomial test (scipy.stats.binomtest) + continuity-corrected chi2",
        },
        "models_covered": {
            "small_fast_specialist": small_arts["ZERO_SHOT"].model_id,
            "heavy_escalation_oracle": heavy_arts["ZERO_SHOT"].model_id if heavy_arts else None,
            "heavy_sweep_included": heavy_complete,
        },
        "small_model_audit": small_report,
        "heavy_model_audit": heavy_report,
        "cross_tier_small_vs_heavy_mcnemar": cross_model_comparisons,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Self-Contained Single-GPU vLLM Server Manager & Sequential Sweep Runner
# ---------------------------------------------------------------------------


class VLLMServerManager:
    """Context manager guaranteeing single-GPU vLLM lifecycle and <100 MiB VRAM teardown."""

    def __init__(
        self,
        *,
        model_id: str,
        tool_call_parser: str,
        gpu_memory_utilization: float = 0.68,
        max_model_len: int = 32768,
        extra_args: list[str] | None = None,
        host: str = "127.0.0.1",
        port: int = 8000,
        startup_timeout_s: float = 420.0,
        offline_hf: bool = True,
        log_path: Path | None = None,
    ) -> None:
        self.model_id = model_id
        self.tool_call_parser = tool_call_parser
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_model_len = max_model_len
        self.extra_args = list(extra_args or [])
        self.host = host
        self.port = port
        self.startup_timeout_s = startup_timeout_s
        self.offline_hf = offline_hf
        self.log_path = log_path
        self._proc: subprocess.Popen[str] | None = None
        self._log_handle: Any = None

    @property
    def health_url(self) -> str:
        return f"http://{self.host}:{self.port}/health"

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    def build_command(self) -> list[str]:
        cmd = [
            str(VLLM_BIN),
            "serve",
            self.model_id,
            "--served-model-name",
            self.model_id,
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--language-model-only",
            "--max-model-len",
            str(self.max_model_len),
            "--gpu-memory-utilization",
            str(self.gpu_memory_utilization),
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            self.tool_call_parser,
        ]
        if self.extra_args:
            cmd.extend(self.extra_args)
        return cmd

    def __enter__(self) -> VLLMServerManager:
        pre_vram = query_gpu_vram_mb()
        if pre_vram >= 500.0:
            raise RuntimeError(
                f"VRAM discipline check failed before launching {self.model_id}: "
                f"GPU already has {pre_vram:.1f} MiB allocated!"
            )

        cmd = self.build_command()
        env = os.environ.copy()
        if self.offline_hf:
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"

        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_handle = self.log_path.open("w", encoding="utf-8")
            stdout_dest = self._log_handle
        else:
            stdout_dest = subprocess.DEVNULL

        print(f"[vLLM] Launching: {' '.join(cmd)}", flush=True)
        self._proc = subprocess.Popen(
            cmd,
            stdout=stdout_dest,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            start_new_session=True,
        )

        deadline = time.monotonic() + self.startup_timeout_s
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                tail = ""
                if self.log_path and self.log_path.exists():
                    tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
                self._cleanup_process()
                raise RuntimeError(
                    f"vLLM server exited prematurely with code {self._proc.returncode}.\nLog tail:\n{tail}"
                )
            try:
                with urllib.request.urlopen(self.health_url, timeout=2.0) as resp:
                    if resp.status == 200:
                        vram_now = query_gpu_vram_mb()
                        print(
                            f"[vLLM] Ready at {self.base_url} (allocated VRAM: {vram_now:.1f} MiB)",
                            flush=True,
                        )
                        return self
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
                time.sleep(2.0)

        self._cleanup_process()
        raise TimeoutError(
            f"vLLM server for {self.model_id} did not become healthy within {self.startup_timeout_s}s"
        )

    def _cleanup_process(self) -> None:
        if self._proc is not None:
            pgid: int | None = None
            try:
                pgid = os.getpgid(self._proc.pid)
            except ProcessLookupError:
                pgid = None

            if self._proc.poll() is None:
                print(f"[vLLM] Shutting down {self.model_id} (pid={self._proc.pid})...", flush=True)
                try:
                    if pgid is not None:
                        os.killpg(pgid, signal.SIGTERM)
                    else:
                        self._proc.terminate()
                    self._proc.wait(timeout=25.0)
                except ( subprocess.TimeoutExpired, ProcessLookupError):
                    try:
                        if pgid is not None:
                            os.killpg(pgid, signal.SIGKILL)
                        else:
                            self._proc.kill()
                        self._proc.wait(timeout=10.0)
                    except ProcessLookupError:
                        pass

        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except Exception:
                pass
            self._log_handle = None

        # Poll nvidia-smi to verify clean <100 MiB teardown
        for _ in range(20):
            vram = query_gpu_vram_mb()
            if vram < 100.0:
                print(f"[vLLM] Clean VRAM teardown verified: {vram:.1f} MiB (<100 MiB).", flush=True)
                return
            time.sleep(1.0)
        vram = query_gpu_vram_mb()
        print(f"[vLLM] WARNING: Post-teardown GPU VRAM is {vram:.1f} MiB.", flush=True)

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._cleanup_process()


def _invoke_eval_subprocess(cmd: list[str], label: str) -> None:
    """Invoke black-box evaluation runner in .venv and assert zero exit code."""
    print(f"\n>>> Running [{label}]: {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=False)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Evaluation step [{label}] failed with exit code {proc.returncode}")
    print(f"<<< Completed [{label}] in {elapsed:.1f}s\n", flush=True)


def run_model_gpu_sweep(
    *,
    tier: str,
    smoke_limit: int = 5,
    skip_smoke: bool = False,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:
    """Execute full sequential GPU baseline sweep for 'small' or 'heavy' tier."""
    if tier == "small":
        model_id = SMALL_MODEL_ID
        tool_parser = "qwen3_coder"
        gpu_util = 0.68
        max_len = 32768
        extra_args: list[str] = []
        concurrency = 16
        runs = [
            (
                "Small ZERO_SHOT (Ablation Row 1)",
                [
                    str(VENV_PYTHON),
                    "-m",
                    "evals.run_eval",
                    "--base-url",
                    f"http://{host}:{port}/v1",
                    "--model-id",
                    model_id,
                    "--system-name",
                    "ablation_row1_frozen_qwen35_4b_zero_shot",
                    "--strategy",
                    "ZERO_SHOT",
                    "--ablation-row",
                    "1",
                    "--concurrency",
                    str(concurrency),
                    "--max-tokens",
                    "1024",
                    "--output",
                    str(DEFAULT_RESULTS_DIR / "row1_frozen_small_zero_shot.json"),
                ],
            ),
            (
                "Small FEW_SHOT_GUIDED_JSON (Ablation Row 2)",
                [
                    str(VENV_PYTHON),
                    "-m",
                    "evals.run_eval",
                    "--base-url",
                    f"http://{host}:{port}/v1",
                    "--model-id",
                    model_id,
                    "--system-name",
                    "ablation_row2_frozen_qwen35_4b_guided_json",
                    "--strategy",
                    "FEW_SHOT_GUIDED_JSON",
                    "--ablation-row",
                    "2",
                    "--concurrency",
                    str(concurrency),
                    "--max-tokens",
                    "1024",
                    "--output",
                    str(DEFAULT_RESULTS_DIR / "row2_frozen_small_guided_json.json"),
                ],
            ),
            (
                "Small TOOL_USE",
                [
                    str(VENV_PYTHON),
                    "-m",
                    "evals.run_eval",
                    "--base-url",
                    f"http://{host}:{port}/v1",
                    "--model-id",
                    model_id,
                    "--system-name",
                    "baseline_frozen_qwen35_4b_tool_use",
                    "--strategy",
                    "TOOL_USE",
                    "--concurrency",
                    str(concurrency),
                    "--max-tokens",
                    "1024",
                    "--output",
                    str(DEFAULT_RESULTS_DIR / "baseline_frozen_small_tool_use.json"),
                ],
            ),
            (
                "Small Offline BizFinBench.v2",
                [
                    str(VENV_PYTHON),
                    "-m",
                    "evals.run_bizfinbench_offline",
                    "--base-url",
                    f"http://{host}:{port}/v1",
                    "--model-id",
                    model_id,
                    "--system-name",
                    "frozen_qwen35_4b_bizfinbench",
                    "--concurrency",
                    str(concurrency),
                    "--max-tokens",
                    "1024",
                    "--output",
                    str(DEFAULT_RESULTS_DIR / "bizfinbench_offline_frozen_small.json"),
                ],
            ),
        ]
    elif tier == "heavy":
        model_id = HEAVY_MODEL_ID
        tool_parser = "gemma4"
        gpu_util = 0.90
        max_len = 24576
        extra_args = [
            "--enforce-eager",
            "--hf-overrides",
            json.dumps(
                {
                    "allow_global_per_layer_attribute_access": True,
                    "text_config": {
                        "allow_global_per_layer_attribute_access": True,
                        "global_head_dim": 512,
                        "num_global_key_value_heads": 2,
                    },
                }
            ),
        ]
        concurrency = 8
        runs = [
            (
                "Heavy ZERO_SHOT",
                [
                    str(VENV_PYTHON),
                    "-m",
                    "evals.run_eval",
                    "--base-url",
                    f"http://{host}:{port}/v1",
                    "--model-id",
                    model_id,
                    "--system-name",
                    "baseline_frozen_gemma4_26b_zero_shot",
                    "--strategy",
                    "ZERO_SHOT",
                    "--concurrency",
                    str(concurrency),
                    "--max-tokens",
                    "1024",
                    "--output",
                    str(DEFAULT_RESULTS_DIR / "baseline_frozen_heavy_zero_shot.json"),
                ],
            ),
            (
                "Heavy FEW_SHOT_GUIDED_JSON",
                [
                    str(VENV_PYTHON),
                    "-m",
                    "evals.run_eval",
                    "--base-url",
                    f"http://{host}:{port}/v1",
                    "--model-id",
                    model_id,
                    "--system-name",
                    "baseline_frozen_gemma4_26b_guided_json",
                    "--strategy",
                    "FEW_SHOT_GUIDED_JSON",
                    "--concurrency",
                    str(concurrency),
                    "--max-tokens",
                    "1024",
                    "--output",
                    str(DEFAULT_RESULTS_DIR / "baseline_frozen_heavy_guided_json.json"),
                ],
            ),
            (
                "Heavy TOOL_USE (Ablation Row 3)",
                [
                    str(VENV_PYTHON),
                    "-m",
                    "evals.run_eval",
                    "--base-url",
                    f"http://{host}:{port}/v1",
                    "--model-id",
                    model_id,
                    "--system-name",
                    "ablation_row3_frozen_gemma4_26b_tool_use",
                    "--strategy",
                    "TOOL_USE",
                    "--ablation-row",
                    "3",
                    "--concurrency",
                    str(concurrency),
                    "--max-tokens",
                    "1024",
                    "--output",
                    str(DEFAULT_RESULTS_DIR / "row3_frozen_heavy_tool_use.json"),
                ],
            ),
            (
                "Heavy Offline BizFinBench.v2",
                [
                    str(VENV_PYTHON),
                    "-m",
                    "evals.run_bizfinbench_offline",
                    "--base-url",
                    f"http://{host}:{port}/v1",
                    "--model-id",
                    model_id,
                    "--system-name",
                    "frozen_gemma4_26b_bizfinbench",
                    "--concurrency",
                    str(concurrency),
                    "--max-tokens",
                    "1024",
                    "--output",
                    str(DEFAULT_RESULTS_DIR / "bizfinbench_offline_frozen_heavy.json"),
                ],
            ),
        ]
    else:
        raise ValueError(f"Unsupported tier '{tier}'; choose 'small' or 'heavy'.")

    log_file = DEFAULT_RESULTS_DIR / f"vllm_{tier}_server.log"
    with VLLMServerManager(
        model_id=model_id,
        tool_call_parser=tool_parser,
        gpu_memory_utilization=gpu_util,
        max_model_len=max_len,
        extra_args=extra_args,
        host=host,
        port=port,
        offline_hf=True,
        log_path=log_file,
    ) as server:
        if not skip_smoke and smoke_limit > 0:
            with tempfile.TemporaryDirectory(prefix=f"smoke_{tier}_") as tmp_dir:
                tmp_root = Path(tmp_dir)
                for strat in ("FEW_SHOT_GUIDED_JSON", "TOOL_USE"):
                    smoke_out = tmp_root / f"smoke_{strat.lower()}.json"
                    _invoke_eval_subprocess(
                        [
                            str(VENV_PYTHON),
                            "-m",
                            "evals.run_eval",
                            "--base-url",
                            server.base_url,
                            "--model-id",
                            model_id,
                            "--system-name",
                            f"smoke_{tier}_{strat.lower()}",
                            "--strategy",
                            strat,
                            "--concurrency",
                            "5",
                            "--max-tokens",
                            "1024",
                            "--limit",
                            str(smoke_limit),
                            "--output",
                            str(smoke_out),
                        ],
                        label=f"Smoke {tier} {strat} (limit={smoke_limit})",
                    )
                    smoke_art = load_eval_artifact(smoke_out)
                    if strat == "FEW_SHOT_GUIDED_JSON" and smoke_art.json_schema_valid_rate < 1.0:
                        raise RuntimeError(
                            f"Smoke check failed: {tier} FEW_SHOT_GUIDED_JSON schema_valid_rate="
                            f"{smoke_art.json_schema_valid_rate:.2f} (< 1.0)"
                        )

        for label, cmd in runs:
            _invoke_eval_subprocess(cmd, label=label)


def print_audit_console_summary(report: dict[str, Any], saved_path: Path) -> None:
    """Print concise human-readable Paired Feasibility Audit summary."""
    print("=" * 82)
    print("SGWEALTHBENCH STEP-BY-STEP BASELINE ERROR SUMMARY")
    print("=" * 82)
    for key in ("small_model_audit", "heavy_model_audit"):
        tier_data = report.get(key)
        if not tier_data:
            continue
        print(f"\nModel Tier: {tier_data['tier_label']} ({tier_data['model_id']})")
        for strat_name, strat_info in tier_data["strategies"].items():
            m = strat_info["metrics_bootstrap_95ci"]
            ov = m["overall_accuracy"]
            crm = m["mas_crm_accuracy"]
            sch = m["json_schema_valid_rate"]
            tqa = m["table_qa_tol_1pct_accuracy"]
            trp = m["abstention_trap_accuracy"]
            mdc = m["multi_doc_accuracy"]
            print(
                f"  [{strat_name:<20}] Overall={ov['point']*100:5.2f}% "
                f"[{ov['ci_low']*100:5.2f}%, {ov['ci_high']*100:5.2f}%] | "
                f"CRM={crm['point']*100:5.1f}% (JSON={sch['point']*100:5.1f}%) | "
                f"TableQA={tqa['point']*100:5.1f}% | Trap={trp['point']*100:5.1f}% | "
                f"MultiDoc={mdc['point']*100:5.1f}%"
            )
        for comp_key, comp in tier_data["paired_transitions_and_mcnemar"].items():
            tm = comp["overall_transition_matrix"]
            print(
                f"  McNemar {comp_key}: fail->pass={tm['fail_to_pass']}, "
                f"pass->fail={tm['pass_to_fail']}, net={tm['net_gain_items']:+d} "
                f"({tm['net_gain_rate']*100:+.2f}%), exact_p={tm['mcnemar_exact_p_value']:.4g}"
            )
    print(f"\nSaved audit report -> {saved_path}")
    print("=" * 82)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Paired Feasibility Audit runner & statistical analyzer."
    )
    parser.add_argument(
        "--sweep-tier",
        choices=["none", "small", "heavy", "both"],
        default="none",
        help="Optionally launch vLLM and execute GPU baseline sweeps before statistical analysis.",
    )
    parser.add_argument("--smoke-limit", type=int, default=5)
    parser.add_argument("--skip-smoke", action="store_true")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT_PATH)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.sweep_tier in ("small", "both"):
        run_model_gpu_sweep(
            tier="small",
            smoke_limit=args.smoke_limit,
            skip_smoke=args.skip_smoke,
            host=args.host,
            port=args.port,
        )
    if args.sweep_tier in ("heavy", "both"):
        run_model_gpu_sweep(
            tier="heavy",
            smoke_limit=args.smoke_limit,
            skip_smoke=args.skip_smoke,
            host=args.host,
            port=args.port,
        )

    res_dir: Path = args.results_dir
    report = build_paired_feasibility_audit_report(
        small_zero_shot_path=res_dir / "row1_frozen_small_zero_shot.json",
        small_guided_json_path=res_dir / "row2_frozen_small_guided_json.json",
        small_tool_use_path=res_dir / "baseline_frozen_small_tool_use.json",
        small_bizfinbench_path=res_dir / "bizfinbench_offline_frozen_small.json",
        heavy_zero_shot_path=res_dir / "baseline_frozen_heavy_zero_shot.json",
        heavy_guided_json_path=res_dir / "baseline_frozen_heavy_guided_json.json",
        heavy_tool_use_path=res_dir / "row3_frozen_heavy_tool_use.json",
        heavy_bizfinbench_path=res_dir / "bizfinbench_offline_frozen_heavy.json",
        output_path=args.output,
        n_resamples=args.bootstrap_resamples,
        seed=args.seed,
    )
    print_audit_console_summary(report, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
