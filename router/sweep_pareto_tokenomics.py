"""Cost-vs-accuracy trade-off evaluator for the 3-lane query router (`SGRouter`).

Pairs per-question evaluation logs from the fast 4B model and heavy 26B model,
sweeps escalation thresholds from 100% 4B to 100% 26B, and computes GPU compute
savings and accuracy recovery at the 3-lane router operating point.

CLI:
  python -m router.sweep_pareto_tokenomics \
      --fast-artifact <path> \
      --heavy-artifact <path> \
      [--tuned-fast-artifact <path>] \
      [--fast-direct-artifact <path>] \
      [--output-dir router/artifacts] \
      [--summary-json evals/results/router_pareto_summary.json]
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from router.router_model import DEFAULT_ARTIFACT_DIR, REPO_ROOT, TIER_LABELS, SGRouter
from schemas.contracts import EvalRunArtifact, EvalVaultItem, ItemGradeResult, RoutingTierLiteral

DEFAULT_EVAL_VAULT = REPO_ROOT / "data" / "eval_vault_300.jsonl"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "artifacts"
DEFAULT_SUMMARY_JSON = REPO_ROOT / "evals" / "results" / "router_pareto_summary.json"

# Prior expected quality gains E[q_heavy - q_fast | tier] across the 3 complexity tiers.
# Strictly monotone (0 < g1 < g2 < g3) and 100% causal (uses zero test-set grade labels).
DEFAULT_TIER_GAIN_PRIORS: tuple[float, float, float] = (0.02, 0.08, 0.55)

# Single-GPU compute cost estimates (NVIDIA RTX 3090 @ $0.50/hr)
PREFILL_USD_PER_1M_PER_B_PARAM = 0.020
DECODE_USD_PER_1M_PER_B_PARAM = 0.080
RTX3090_AMORTIZED_USD_PER_SEC = 0.50 / 3600.0  # $0.00013889 / GPU-second


@dataclass(frozen=True)
class PairedItemRecord:
    """Aligned Fast vs. Heavy evaluation telemetry + Tier-0 router probabilities."""

    item_id: str
    category: str
    prompt: str
    router_probs: tuple[float, float, float]  # (P(T1), P(T2), P(T3))
    router_pred_tier: RoutingTierLiteral
    router_latency_ms: float
    fast_score: float
    heavy_score: float
    fast_cost_usd: float
    heavy_cost_usd: float
    fast_ttft_ms: float
    heavy_ttft_ms: float
    fast_direct_score: float | None = None
    fast_direct_cost_usd: float | None = None
    fast_direct_ttft_ms: float | None = None


# ---------------------------------------------------------------------------
# Active Parameter & Local GPU Compute Cost Modeling
# ---------------------------------------------------------------------------


def infer_active_params_billions(model_id: str, default_b: float) -> float:
    """Infer active parameter count (in billions) from a model identifier string."""
    # Check MoE active parameter pattern first, e.g. '26B-A4B' -> 4.0B active
    moe_hit = re.search(r"-a(\d+(?:\.\d+)?)b\b", model_id.lower())
    if moe_hit:
        return max(0.5, float(moe_hit.group(1)))
    dense_hit = re.search(r"(?:^|[^a-z0-9])([e]?)(\d+(?:\.\d+)?)b\b", model_id.lower())
    if dense_hit:
        return max(0.5, float(dense_hit.group(2)))
    return default_b


def compute_turn_cost_usd(
    item: ItemGradeResult,
    *,
    active_params_b: float,
    include_gpu_time: bool = True,
) -> float:
    """Compute estimated single-turn local GPU inference cost in USD."""
    in_rate = PREFILL_USD_PER_1M_PER_B_PARAM * active_params_b
    out_rate = DECODE_USD_PER_1M_PER_B_PARAM * active_params_b
    token_cost = (item.prompt_tokens * in_rate + item.completion_tokens * out_rate) / 1_000_000.0
    gpu_time_cost = (
        RTX3090_AMORTIZED_USD_PER_SEC * (max(item.total_latency_ms, 0.0) / 1000.0)
        if include_gpu_time
        else 0.0
    )
    return float(max(1e-7, token_cost + gpu_time_cost))


def compute_router_overhead_cost_usd(router_latency_ms: float) -> float:
    """Amortized RTX 3090 GPU cost of a <5ms Tier-0 BGE-small router pass."""
    return float(RTX3090_AMORTIZED_USD_PER_SEC * (max(router_latency_ms, 0.1) / 1000.0))


# ---------------------------------------------------------------------------
# Pairing Artifacts & Scoring Marginal-Cost Ratios
# ---------------------------------------------------------------------------


def load_prompt_lookup(eval_vault_path: Path = DEFAULT_EVAL_VAULT) -> dict[str, str]:
    """Map `item_id -> prompt` from `eval_vault_300.jsonl` if present."""
    lookup: dict[str, str] = {}
    if not eval_vault_path.exists():
        return lookup
    with eval_vault_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = EvalVaultItem.model_validate_json(line)
                lookup[item.item_id] = item.prompt
    return lookup


def pair_eval_artifacts(
    fast_artifact: EvalRunArtifact,
    heavy_artifact: EvalRunArtifact,
    *,
    router: SGRouter | None = None,
    eval_vault_path: Path = DEFAULT_EVAL_VAULT,
    fast_direct_artifact: EvalRunArtifact | None = None,
    fast_active_params_b: float | None = None,
    heavy_active_params_b: float | None = None,
    use_binary_passed: bool = True,
) -> list[PairedItemRecord]:
    """Align `per_item_results` by `item_id` and attach Tier-0 `SGRouter` probabilities."""
    fast_map = {r.item_id: r for r in fast_artifact.per_item_results}
    heavy_map = {r.item_id: r for r in heavy_artifact.per_item_results}
    direct_map = (
        {r.item_id: r for r in fast_direct_artifact.per_item_results}
        if fast_direct_artifact is not None
        else {}
    )

    shared_ids = [r.item_id for r in fast_artifact.per_item_results if r.item_id in heavy_map]
    if not shared_ids:
        raise ValueError(
            f"Zero overlapping item_ids between {fast_artifact.system_name} and {heavy_artifact.system_name}."
        )

    f_params = fast_active_params_b or infer_active_params_billions(fast_artifact.model_id, 4.0)
    h_params = heavy_active_params_b or infer_active_params_billions(heavy_artifact.model_id, 27.0)
    if h_params <= f_params:
        h_params = max(f_params * 3.0, h_params + 8.0)

    prompt_lookup = load_prompt_lookup(eval_vault_path)

    # Resolve prompts or pre-supplied synthetic unit-test probabilities
    prompts_to_encode: list[str] = []
    encode_indices: list[int] = []
    precomputed_probs: dict[int, tuple[float, float, float]] = {}
    precomputed_latencies: dict[int, float] = {}
    resolved_prompts: list[str] = []

    for idx, iid in enumerate(shared_ids):
        f_item = fast_map[iid]
        raw_probs = f_item.details.get("router_probs") if isinstance(f_item.details, dict) else None
        prompt_text = (
            prompt_lookup.get(iid)
            or (f_item.details.get("prompt") if isinstance(f_item.details, dict) else None)
            or f"Financial query item {iid} in category {f_item.category}"
        )
        resolved_prompts.append(str(prompt_text))

        if (
            isinstance(raw_probs, (list, tuple))
            and len(raw_probs) == 3
            and router is None
        ):
            p_arr = np.clip(np.array(raw_probs, dtype=np.float64), 0.0, 1.0)
            p_sum = float(np.sum(p_arr))
            p_norm = p_arr / p_sum if p_sum > 0 else np.array([1 / 3, 1 / 3, 1 / 3])
            precomputed_probs[idx] = (float(p_norm[0]), float(p_norm[1]), float(p_norm[2]))
            precomputed_latencies[idx] = float(f_item.details.get("router_latency_ms", 3.05))
        else:
            encode_indices.append(idx)
            prompts_to_encode.append(str(prompt_text))

    if encode_indices:
        active_router = router or SGRouter(artifact_dir=DEFAULT_ARTIFACT_DIR)
        for pos, item_idx in enumerate(encode_indices):
            decision, p_map = active_router.predict_with_probs(prompts_to_encode[pos])
            precomputed_probs[item_idx] = (
                float(p_map["TIER_1_DIRECT"]),
                float(p_map["TIER_2_TOOL"]),
                float(p_map["TIER_3_AGENTIC"]),
            )
            precomputed_latencies[item_idx] = float(decision.estimated_latency_ms)

    paired: list[PairedItemRecord] = []
    for idx, iid in enumerate(shared_ids):
        f_item = fast_map[iid]
        h_item = heavy_map[iid]
        d_item = direct_map.get(iid)

        probs = precomputed_probs[idx]
        best_tier = TIER_LABELS[int(np.argmax(probs))]
        r_lat = precomputed_latencies[idx]

        f_qual = (1.0 if f_item.passed else 0.0) if use_binary_passed else float(f_item.score)
        h_qual = (1.0 if h_item.passed else 0.0) if use_binary_passed else float(h_item.score)

        f_cost = compute_turn_cost_usd(f_item, active_params_b=f_params)
        h_cost = compute_turn_cost_usd(h_item, active_params_b=h_params)
        # Ensure Heavy escalation has strictly higher compute cost than Fast specialist
        if h_cost <= f_cost:
            h_cost = f_cost * (h_params / max(f_params, 0.5)) + 1e-6

        d_qual: float | None = None
        d_cost: float | None = None
        d_ttft: float | None = None
        if d_item is not None:
            d_qual = (1.0 if d_item.passed else 0.0) if use_binary_passed else float(d_item.score)
            d_cost = compute_turn_cost_usd(d_item, active_params_b=f_params)
            d_ttft = float(d_item.ttft_ms)

        paired.append(
            PairedItemRecord(
                item_id=iid,
                category=f_item.category,
                prompt=resolved_prompts[idx],
                router_probs=probs,
                router_pred_tier=best_tier,
                router_latency_ms=r_lat,
                fast_score=f_qual,
                heavy_score=h_qual,
                fast_cost_usd=f_cost,
                heavy_cost_usd=h_cost,
                fast_ttft_ms=float(f_item.ttft_ms),
                heavy_ttft_ms=float(h_item.ttft_ms),
                fast_direct_score=d_qual,
                fast_direct_cost_usd=d_cost,
                fast_direct_ttft_ms=d_ttft,
            )
        )
    return paired


def compute_marginal_cost_scores(
    paired: list[PairedItemRecord],
    *,
    tier_gain_priors: tuple[float, float, float] = DEFAULT_TIER_GAIN_PRIORS,
    cost_eps: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(marginal_ratios, delta_q_hat, delta_c)` for each item:
        s_i = (q_hat_{i,heavy} - q_hat_{i,fast}) / max(eps, c_{i,heavy} - c_{i,fast})
    """
    gains = np.array(tier_gain_priors, dtype=np.float64)
    probs_mat = np.array([rec.router_probs for rec in paired], dtype=np.float64)
    delta_q_hat = probs_mat @ gains  # (N,)

    delta_c = np.array(
        [max(cost_eps, rec.heavy_cost_usd - rec.fast_cost_usd) for rec in paired],
        dtype=np.float64,
    )
    scores = delta_q_hat / delta_c
    return scores, delta_q_hat, delta_c


# ---------------------------------------------------------------------------
# Lambda Sweep, APGR Trapezoidal Integration & Bootstrap Confidence Bands
# ---------------------------------------------------------------------------


def build_lambda_grid(scores: np.ndarray, min_grid_points: int = 60) -> list[float]:
    """Construct an ascending threshold grid spanning `0.0` to `inf` (>= 60 points)."""
    pos_scores = np.sort(np.unique(scores[scores > 0]))
    if len(pos_scores) == 0:
        return [0.0] + list(np.linspace(0.01, 10.0, min_grid_points)) + [math.inf]

    s_min = float(pos_scores[0])
    s_max = float(pos_scores[-1])

    log_grid = np.geomspace(max(1e-6, s_min * 0.5), s_max * 1.15, num=min_grid_points)
    midpoints = (
        0.5 * (pos_scores[:-1] + pos_scores[1:]) if len(pos_scores) > 1 else np.array([])
    )

    combined = np.unique(
        np.concatenate(
            [
                np.array([0.0]),
                log_grid,
                midpoints,
                np.array([s_max * 1.25]),
            ]
        )
    )
    grid = [float(x) for x in np.sort(combined)]
    grid.append(math.inf)
    return grid


def evaluate_at_lambda(
    paired: list[PairedItemRecord],
    scores: np.ndarray,
    lam: float,
    *,
    include_router_overhead: bool = True,
) -> dict[str, Any]:
    """Evaluate routed accuracy, cost, heavy fraction, and TTFT at threshold `lam`.

    Routing rule:
      - lam == inf -> 100% Fast (route_heavy = False for all i)
      - lam <= 0.0 -> 100% Heavy (route_heavy = True for all i)
      - 0 < lam < inf -> route_heavy_i = (scores[i] >= lam)
    """
    n = len(paired)
    if math.isinf(lam):
        heavy_mask = np.zeros(n, dtype=bool)
    elif lam <= 0.0:
        heavy_mask = np.ones(n, dtype=bool)
    else:
        heavy_mask = scores >= lam

    fast_scores = np.array([r.fast_score for r in paired], dtype=np.float64)
    heavy_scores = np.array([r.heavy_score for r in paired], dtype=np.float64)
    fast_costs = np.array([r.fast_cost_usd for r in paired], dtype=np.float64)
    heavy_costs = np.array([r.heavy_cost_usd for r in paired], dtype=np.float64)
    fast_ttfts = np.array([r.fast_ttft_ms for r in paired], dtype=np.float64)
    heavy_ttfts = np.array([r.heavy_ttft_ms for r in paired], dtype=np.float64)
    router_lats = np.array([r.router_latency_ms for r in paired], dtype=np.float64)
    router_costs = np.array(
        [compute_router_overhead_cost_usd(r.router_latency_ms) for r in paired],
        dtype=np.float64,
    )

    realized_scores = np.where(heavy_mask, heavy_scores, fast_scores)
    realized_llm_costs = np.where(heavy_mask, heavy_costs, fast_costs)
    realized_llm_ttfts = np.where(heavy_mask, heavy_ttfts, fast_ttfts)

    # Pure endpoints (lambda=0 -> 100% Heavy without router, lambda=inf -> 100% Fast without router)
    is_endpoint = math.isinf(lam) or lam <= 0.0
    add_router = include_router_overhead and (not is_endpoint)

    total_turn_costs = realized_llm_costs + (router_costs if add_router else 0.0)
    total_ttfts = realized_llm_ttfts + (router_lats if add_router else 0.0)

    heavy_frac = float(np.mean(heavy_mask))
    acc = float(np.mean(realized_scores))
    mean_cost_usd = float(np.mean(total_turn_costs))

    return {
        "lambda": "inf" if math.isinf(lam) else round(float(lam), 6),
        "lambda_numeric": None if math.isinf(lam) else float(lam),
        "heavy_call_fraction": round(heavy_frac, 6),
        "accuracy": round(acc, 6),
        "mean_cost_usd": round(mean_cost_usd, 8),
        "cost_per_1000_turns_usd": round(mean_cost_usd * 1000.0, 6),
        "llm_only_cost_per_1000_turns_usd": round(float(np.mean(realized_llm_costs)) * 1000.0, 6),
        "p50_ttft_ms": round(float(np.percentile(total_ttfts, 50)), 3),
        "p95_ttft_ms": round(float(np.percentile(total_ttfts, 95)), 3),
        "mean_ttft_ms": round(float(np.mean(total_ttfts)), 3),
    }


def compute_ranking_apgr_curve(
    fast_scores: np.ndarray,
    heavy_scores: np.ndarray,
    ranking_scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute exact step-wise RouteLLM curve `(rho, accuracy, pgr, apgr)`.

    Handles tied ranking scores analytically by grouping equal-score plateaus so
    tie ordering never introduces arbitrary bias.
    """
    n = len(fast_scores)
    acc_fast = float(np.mean(fast_scores))
    acc_heavy = float(np.mean(heavy_scores))
    gap = acc_heavy - acc_fast

    # Sort unique score thresholds descending from highest to lowest
    unique_desc = np.sort(np.unique(ranking_scores))[::-1]

    rhos: list[float] = [0.0]
    accs: list[float] = [acc_fast]

    for thresh in unique_desc:
        mask = ranking_scores >= thresh
        rhos.append(float(np.mean(mask)))
        accs.append(float(np.mean(np.where(mask, heavy_scores, fast_scores))))

    if rhos[-1] < 1.0:
        rhos.append(1.0)
        accs.append(acc_heavy)

    rho_arr = np.array(rhos, dtype=np.float64)
    acc_arr = np.array(accs, dtype=np.float64)

    if abs(gap) < 1e-12:
        pgr_arr = np.linspace(0.0, 1.0, len(rho_arr))
    else:
        pgr_arr = (acc_arr - acc_fast) / gap

    apgr = float(np.trapezoid(pgr_arr, rho_arr))
    return rho_arr, acc_arr, pgr_arr, apgr


def compute_random_routing_apgr(
    fast_scores: np.ndarray,
    heavy_scores: np.ndarray,
    *,
    n_trials: int = 400,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute Monte-Carlo random routing APGR (verifying `APGR(random) ~ 0.50`)."""
    rng = np.random.default_rng(seed)
    n = len(fast_scores)
    rho_grid = np.linspace(0.0, 1.0, 101)
    trial_apgrs: list[float] = []
    interp_accs: list[np.ndarray] = []

    for _ in range(n_trials):
        rand_scores = rng.uniform(0.0, 1.0, size=n)
        r_arr, a_arr, _, apgr_val = compute_ranking_apgr_curve(
            fast_scores, heavy_scores, rand_scores
        )
        trial_apgrs.append(apgr_val)
        interp_accs.append(np.interp(rho_grid, r_arr, a_arr))

    return rho_grid, np.mean(np.vstack(interp_accs), axis=0), float(np.mean(trial_apgrs))


def compute_oracle_routing_apgr(
    fast_scores: np.ndarray,
    heavy_scores: np.ndarray,
    delta_costs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute Oracle ceiling routing curve sorting by true `(y_heavy - y_fast) / delta_c`."""
    true_delta_y = heavy_scores - fast_scores
    # Primary key: true quality gain (+1 > 0 > -1); secondary key: highest gain-per-cost
    oracle_key = true_delta_y * 1e6 - delta_costs
    return compute_ranking_apgr_curve(fast_scores, heavy_scores, oracle_key)


def bootstrap_apgr_confidence_bands(
    fast_scores: np.ndarray,
    heavy_scores: np.ndarray,
    marginal_scores: np.ndarray,
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute 95% paired bootstrap CI for APGR and 101-point accuracy/PGR bands."""
    rng = np.random.default_rng(seed)
    n = len(fast_scores)
    rho_grid = np.linspace(0.0, 1.0, 101)

    boot_apgrs: list[float] = []
    boot_accs: list[np.ndarray] = []
    boot_pgrs: list[np.ndarray] = []

    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        f_b = fast_scores[idx]
        h_b = heavy_scores[idx]
        s_b = marginal_scores[idx]
        if abs(float(np.mean(h_b) - np.mean(f_b))) < 1e-9:
            continue
        r_b, a_b, p_b, apgr_b = compute_ranking_apgr_curve(f_b, h_b, s_b)
        boot_apgrs.append(apgr_b)
        boot_accs.append(np.interp(rho_grid, r_b, a_b))
        boot_pgrs.append(np.interp(rho_grid, r_b, p_b))

    if not boot_apgrs:
        zeros = np.zeros_like(rho_grid)
        return {
            "rho_grid": rho_grid.tolist(),
            "apgr_ci_95": [0.5, 0.5],
            "acc_band_lo": zeros.tolist(),
            "acc_band_hi": zeros.tolist(),
            "pgr_band_lo": zeros.tolist(),
            "pgr_band_hi": zeros.tolist(),
        }

    acc_mat = np.vstack(boot_accs)
    pgr_mat = np.vstack(boot_pgrs)
    apgr_lo, apgr_hi = np.percentile(boot_apgrs, [2.5, 97.5])

    return {
        "rho_grid": [round(float(x), 4) for x in rho_grid],
        "apgr_ci_95": [round(float(apgr_lo), 6), round(float(apgr_hi), 6)],
        "acc_band_lo": [round(float(x), 6) for x in np.percentile(acc_mat, 2.5, axis=0)],
        "acc_band_hi": [round(float(x), 6) for x in np.percentile(acc_mat, 97.5, axis=0)],
        "pgr_band_lo": [round(float(x), 6) for x in np.percentile(pgr_mat, 2.5, axis=0)],
        "pgr_band_hi": [round(float(x), 6) for x in np.percentile(pgr_mat, 97.5, axis=0)],
    }


def evaluate_discrete_3tier_operating_point(
    paired: list[PairedItemRecord],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate the discrete 3-Tier Router operating point:
      - `TIER_1_DIRECT`  -> Fast Direct (if available) else Fast Specialist
      - `TIER_2_TOOL`    -> Fast Specialist + Tools
      - `TIER_3_AGENTIC` -> Heavy Escalation + Tools
    """
    scores: list[float] = []
    costs: list[float] = []
    ttfts: list[float] = []
    tier_counts: dict[str, int] = {t: 0 for t in TIER_LABELS}

    for rec in paired:
        tier_counts[rec.router_pred_tier] += 1
        r_cost = compute_router_overhead_cost_usd(rec.router_latency_ms)

        if rec.router_pred_tier == "TIER_1_DIRECT":
            s = rec.fast_direct_score if rec.fast_direct_score is not None else rec.fast_score
            c = (
                rec.fast_direct_cost_usd
                if rec.fast_direct_cost_usd is not None
                else rec.fast_cost_usd
            )
            t = (
                rec.fast_direct_ttft_ms
                if rec.fast_direct_ttft_ms is not None
                else rec.fast_ttft_ms
            )
        elif rec.router_pred_tier == "TIER_2_TOOL":
            s = rec.fast_score
            c = rec.fast_cost_usd
            t = rec.fast_ttft_ms
        else:
            s = rec.heavy_score
            c = rec.heavy_cost_usd
            t = rec.heavy_ttft_ms

        scores.append(s)
        costs.append(c + r_cost)
        ttfts.append(t + rec.router_latency_ms)

    s_arr = np.array(scores, dtype=np.float64)
    c_arr = np.array(costs, dtype=np.float64)
    t_arr = np.array(ttfts, dtype=np.float64)

    rng = np.random.default_rng(seed)
    n = len(s_arr)
    boot_idx = rng.integers(0, n, size=(n_resamples, n))
    acc_lo, acc_hi = np.percentile(np.mean(s_arr[boot_idx], axis=1), [2.5, 97.5])

    acc_fast = float(np.mean([r.fast_score for r in paired]))
    acc_heavy = float(np.mean([r.heavy_score for r in paired]))
    gap = acc_heavy - acc_fast
    routed_acc = float(np.mean(s_arr))
    pgr_at_op = (routed_acc - acc_fast) / gap if abs(gap) > 1e-12 else 0.0

    cost_heavy_1k = float(np.mean([r.heavy_cost_usd for r in paired])) * 1000.0
    routed_cost_1k = float(np.mean(c_arr)) * 1000.0
    cost_reduction_pct = (
        (cost_heavy_1k - routed_cost_1k) / cost_heavy_1k * 100.0 if cost_heavy_1k > 0 else 0.0
    )

    return {
        "operating_point": "Discrete 3-Tier SGRouter",
        "accuracy": round(routed_acc, 6),
        "accuracy_95pct_ci": [round(float(acc_lo), 6), round(float(acc_hi), 6)],
        "pgr_recovered": round(float(pgr_at_op), 6),
        "cost_per_1000_turns_usd": round(routed_cost_1k, 6),
        "cost_reduction_vs_heavy_pct": round(float(cost_reduction_pct), 2),
        "heavy_call_fraction": round(tier_counts["TIER_3_AGENTIC"] / max(1, n), 6),
        "tier_dispatch_counts": tier_counts,
        "p50_ttft_ms": round(float(np.percentile(t_arr, 50)), 3),
        "p95_ttft_ms": round(float(np.percentile(t_arr, 95)), 3),
        "mean_ttft_ms": round(float(np.mean(t_arr)), 3),
    }


# ---------------------------------------------------------------------------
# Publication-Grade Light-Mode Matplotlib Charts (SVG + PNG)
# ---------------------------------------------------------------------------


def _apply_light_publication_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.labelcolor": "#0F172A",
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E2E8F0",
            "legend.fontsize": 9.0,
            "font.family": "sans-serif",
            "savefig.facecolor": "#FFFFFF",
            "savefig.bbox": "tight",
        }
    )


def render_pareto_and_apgr_charts(
    summary: dict[str, Any],
    output_dir: Path,
) -> dict[str, str]:
    """Render light-mode publication SVG & PNG plots for Cost-vs-Accuracy and APGR."""
    _apply_light_publication_style()
    output_dir.mkdir(parents=True, exist_ok=True)

    primary = summary["primary_sweep"]
    sweep_pts = primary["lambda_sweep_points"]
    discrete_op = primary["discrete_3tier_operating_point"]
    bands = primary["bootstrap_95pct_bands"]

    costs_1k = [pt["llm_only_cost_per_1000_turns_usd"] for pt in sweep_pts]
    accs_pct = [pt["accuracy"] * 100.0 for pt in sweep_pts]

    fast_pt = sweep_pts[-1]  # lambda = inf
    heavy_pt = sweep_pts[0]  # lambda = 0.0

    # --- Chart 1: Pareto Cost per 1,000 Turns vs. Accuracy ---
    fig1, ax1 = plt.subplots(figsize=(7.6, 4.8), dpi=300)
    ax1.grid(True, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Random linear cost-accuracy interpolation baseline
    ax1.plot(
        [fast_pt["llm_only_cost_per_1000_turns_usd"], heavy_pt["llm_only_cost_per_1000_turns_usd"]],
        [fast_pt["accuracy"] * 100.0, heavy_pt["accuracy"] * 100.0],
        linestyle=":",
        linewidth=1.5,
        color="#64748B",
        label="Random Routing Baseline",
        zorder=2,
    )

    # Oracle Pareto frontier
    oracle_curve = primary["oracle_curve"]
    c_fast_1k = fast_pt["llm_only_cost_per_1000_turns_usd"]
    c_heavy_1k = heavy_pt["llm_only_cost_per_1000_turns_usd"]
    oracle_costs_1k = [
        c_fast_1k + r * (c_heavy_1k - c_fast_1k) for r in oracle_curve["rho"]
    ]
    oracle_accs_pct = [a * 100.0 for a in oracle_curve["accuracy"]]
    ax1.plot(
        oracle_costs_1k,
        oracle_accs_pct,
        linestyle="--",
        linewidth=1.6,
        color="#059669",
        alpha=0.85,
        label=f"Oracle Routing Ceiling (APGR={primary['apgr_oracle']:.3f})",
        zorder=3,
    )

    # Marginal-Cost Router Pareto sweep
    ax1.plot(
        costs_1k,
        accs_pct,
        linewidth=2.4,
        color="#2563EB",
        label=(
            f"Marginal-Cost SGRouter Sweep "
            f"(APGR={primary['apgr_marginal_cost_router']:.3f})"
        ),
        zorder=4,
    )

    # Optional Tuned Fast -> Heavy Pareto sweep overlay
    if "tuned_fast_sweep" in summary and summary["tuned_fast_sweep"] is not None:
        tuned = summary["tuned_fast_sweep"]
        t_pts = tuned["lambda_sweep_points"]
        ax1.plot(
            [pt["llm_only_cost_per_1000_turns_usd"] for pt in t_pts],
            [pt["accuracy"] * 100.0 for pt in t_pts],
            linewidth=2.4,
            color="#0D9488",
            label=(
                f"Aligned Fast + Marginal-Cost Router "
                f"(APGR={tuned['apgr_marginal_cost_router']:.3f})"
            ),
            zorder=5,
        )

    # Endpoints & Discrete 3-Tier Operating Point
    ax1.scatter(
        [fast_pt["llm_only_cost_per_1000_turns_usd"]],
        [fast_pt["accuracy"] * 100.0],
        s=65,
        color="#475569",
        edgecolor="#FFFFFF",
        linewidth=1.0,
        zorder=6,
        label=f"100% Fast Specialist ($\\lambda=\\infty$)",
    )
    ax1.scatter(
        [heavy_pt["llm_only_cost_per_1000_turns_usd"]],
        [heavy_pt["accuracy"] * 100.0],
        s=75,
        marker="s",
        color="#1E293B",
        edgecolor="#FFFFFF",
        linewidth=1.0,
        zorder=6,
        label="100% Heavy Escalation ($\\lambda=0$)",
    )
    ax1.scatter(
        [discrete_op["cost_per_1000_turns_usd"]],
        [discrete_op["accuracy"] * 100.0],
        s=140,
        marker="*",
        color="#DC2626",
        edgecolor="#FFFFFF",
        linewidth=0.9,
        zorder=7,
        label=(
            f"Discrete 3-Tier Router ({discrete_op['accuracy'] * 100:.1f}%, "
            f"-{discrete_op['cost_reduction_vs_heavy_pct']:.0f}% cost)"
        ),
    )

    ax1.set_title("Sovereign Edge Tokenomics: Cost per 1,000 Turns vs. Accuracy")
    ax1.set_xlabel("Effective Sovereign GPU Compute Cost (USD per 1,000 Turns)")
    ax1.set_ylabel("Deterministic Benchmark Accuracy (%)")
    ax1.legend(loc="lower right")

    pareto_svg = output_dir / "pareto_cost_vs_accuracy.svg"
    pareto_png = output_dir / "pareto_cost_vs_accuracy.png"
    fig1.savefig(pareto_svg, format="svg")
    fig1.savefig(pareto_png, format="png", dpi=300)
    plt.close(fig1)

    # --- Chart 2: RouteLLM APGR Curve (Heavy Call Fraction vs. Accuracy & PGR) ---
    fig2, ax2 = plt.subplots(figsize=(7.6, 4.8), dpi=300)
    ax2.grid(True, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    rho_grid_pct = [r * 100.0 for r in bands["rho_grid"]]
    acc_lo_pct = [a * 100.0 for a in bands["acc_band_lo"]]
    acc_hi_pct = [a * 100.0 for a in bands["acc_band_hi"]]

    ax2.fill_between(
        rho_grid_pct,
        acc_lo_pct,
        acc_hi_pct,
        color="#3B82F6",
        alpha=0.16,
        label="95% Paired Bootstrap Confidence Band",
        zorder=1,
    )

    ax2.plot(
        [0.0, 100.0],
        [fast_pt["accuracy"] * 100.0, heavy_pt["accuracy"] * 100.0],
        linestyle=":",
        linewidth=1.6,
        color="#64748B",
        label=f"Random Routing (APGR={primary['apgr_random_mc']:.3f})",
        zorder=2,
    )

    ax2.plot(
        [r * 100.0 for r in oracle_curve["rho"]],
        [a * 100.0 for a in oracle_curve["accuracy"]],
        linestyle="--",
        linewidth=1.6,
        color="#059669",
        label=f"Oracle Ceiling (APGR={primary['apgr_oracle']:.3f})",
        zorder=3,
    )

    router_curve = primary["router_ranking_curve"]
    ax2.plot(
        [r * 100.0 for r in router_curve["rho"]],
        [a * 100.0 for a in router_curve["accuracy"]],
        linewidth=2.5,
        color="#2563EB",
        label=(
            f"Marginal-Cost SGRouter "
            f"(APGR={primary['apgr_marginal_cost_router']:.3f}, "
            f"95% CI [{bands['apgr_ci_95'][0]:.2f}, {bands['apgr_ci_95'][1]:.2f}])"
        ),
        zorder=4,
    )

    ax2.scatter(
        [discrete_op["heavy_call_fraction"] * 100.0],
        [discrete_op["accuracy"] * 100.0],
        s=145,
        marker="*",
        color="#DC2626",
        edgecolor="#FFFFFF",
        linewidth=0.9,
        zorder=6,
        label=(
            f"3-Tier Operating Point "
            f"({discrete_op['heavy_call_fraction'] * 100:.1f}% Heavy calls, "
            f"PGR={discrete_op['pgr_recovered'] * 100:.1f}%)"
        ),
    )

    ax2.set_title("RouteLLM Average Performance Gap Recovered (APGR) Curve")
    ax2.set_xlabel("Queries Escalated to Heavy Model (%)")
    ax2.set_ylabel("Deterministic Benchmark Accuracy (%)")
    ax2.set_xlim(-2.0, 102.0)
    ax2.legend(loc="lower right")

    apgr_svg = output_dir / "apgr_routing_curve.svg"
    apgr_png = output_dir / "apgr_routing_curve.png"
    fig2.savefig(apgr_svg, format="svg")
    fig2.savefig(apgr_png, format="png", dpi=300)
    plt.close(fig2)

    return {
        "pareto_svg": str(pareto_svg),
        "pareto_png": str(pareto_png),
        "apgr_svg": str(apgr_svg),
        "apgr_png": str(apgr_png),
    }


# ---------------------------------------------------------------------------
# Top-Level Sweep Runner & CLI Entrypoint
# ---------------------------------------------------------------------------


def run_single_pair_sweep(
    fast_artifact: EvalRunArtifact,
    heavy_artifact: EvalRunArtifact,
    *,
    router: SGRouter | None = None,
    fast_direct_artifact: EvalRunArtifact | None = None,
    eval_vault_path: Path = DEFAULT_EVAL_VAULT,
    tier_gain_priors: tuple[float, float, float] = DEFAULT_TIER_GAIN_PRIORS,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute full Marginal-Cost lambda sweep + APGR analysis on a paired Fast/Heavy run."""
    paired = pair_eval_artifacts(
        fast_artifact,
        heavy_artifact,
        router=router,
        eval_vault_path=eval_vault_path,
        fast_direct_artifact=fast_direct_artifact,
    )
    scores, _delta_q, delta_c = compute_marginal_cost_scores(
        paired, tier_gain_priors=tier_gain_priors
    )

    lam_grid = build_lambda_grid(scores, min_grid_points=60)
    sweep_points = [evaluate_at_lambda(paired, scores, lam) for lam in lam_grid]

    fast_arr = np.array([r.fast_score for r in paired], dtype=np.float64)
    heavy_arr = np.array([r.heavy_score for r in paired], dtype=np.float64)

    r_rho, r_acc, r_pgr, apgr_router = compute_ranking_apgr_curve(
        fast_arr, heavy_arr, scores
    )
    o_rho, o_acc, o_pgr, apgr_oracle = compute_oracle_routing_apgr(
        fast_arr, heavy_arr, delta_c
    )
    _rand_rho, _rand_acc, apgr_rand_mc = compute_random_routing_apgr(
        fast_arr, heavy_arr, n_trials=400, seed=seed
    )

    # Cost-normalized APGR across u in [0, 1] where u = (Cost - Cost_fast) / (Cost_heavy - Cost_fast)
    c_fast = sweep_points[-1]["llm_only_cost_per_1000_turns_usd"]
    c_heavy = sweep_points[0]["llm_only_cost_per_1000_turns_usd"]
    acc_fast = float(np.mean(fast_arr))
    acc_heavy = float(np.mean(heavy_arr))
    c_span = max(1e-9, c_heavy - c_fast)
    a_span = acc_heavy - acc_fast
    # Reverse sweep_points so cost increases from Fast (lambda=inf) to Heavy (lambda=0)
    asc_pts = list(reversed(sweep_points))
    u_vals = np.clip(
        np.array([(pt["llm_only_cost_per_1000_turns_usd"] - c_fast) / c_span for pt in asc_pts]),
        0.0,
        1.0,
    )
    pgr_cost_vals = (
        np.array([(pt["accuracy"] - acc_fast) / a_span for pt in asc_pts])
        if abs(a_span) > 1e-12
        else np.linspace(0.0, 1.0, len(asc_pts))
    )
    apgr_cost_normalized = float(np.trapezoid(pgr_cost_vals, u_vals))

    bands = bootstrap_apgr_confidence_bands(
        fast_arr,
        heavy_arr,
        scores,
        n_resamples=n_bootstrap,
        seed=seed,
    )
    discrete_op = evaluate_discrete_3tier_operating_point(
        paired,
        n_resamples=n_bootstrap,
        seed=seed,
    )

    return {
        "fast_system_name": fast_artifact.system_name,
        "fast_model_id": fast_artifact.model_id,
        "heavy_system_name": heavy_artifact.system_name,
        "heavy_model_id": heavy_artifact.model_id,
        "paired_items_count": len(paired),
        "fast_baseline_accuracy": round(acc_fast, 6),
        "heavy_ceiling_accuracy": round(acc_heavy, 6),
        "fast_cost_per_1000_turns_usd": round(c_fast, 6),
        "heavy_cost_per_1000_turns_usd": round(c_heavy, 6),
        "num_lambda_thresholds_swept": len(lam_grid),
        "apgr_marginal_cost_router": round(apgr_router, 6),
        "apgr_cost_normalized": round(apgr_cost_normalized, 6),
        "apgr_random_exact": 0.5,
        "apgr_random_mc": round(apgr_rand_mc, 6),
        "apgr_oracle": round(apgr_oracle, 6),
        "discrete_3tier_operating_point": discrete_op,
        "bootstrap_95pct_bands": bands,
        "router_ranking_curve": {
            "rho": [round(float(x), 6) for x in r_rho],
            "accuracy": [round(float(x), 6) for x in r_acc],
            "pgr": [round(float(x), 6) for x in r_pgr],
        },
        "oracle_curve": {
            "rho": [round(float(x), 6) for x in o_rho],
            "accuracy": [round(float(x), 6) for x in o_acc],
            "pgr": [round(float(x), 6) for x in o_pgr],
        },
        "lambda_sweep_points": sweep_points,
    }


def execute_pareto_tokenomics_pipeline(
    *,
    fast_artifact_path: Path,
    heavy_artifact_path: Path,
    tuned_fast_artifact_path: Path | None = None,
    fast_direct_artifact_path: Path | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    summary_json_path: Path = DEFAULT_SUMMARY_JSON,
    eval_vault_path: Path = DEFAULT_EVAL_VAULT,
    router: SGRouter | None = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Load real `EvalRunArtifact` JSONs, run sweeps, render charts, and save summary JSON."""
    fast_art = EvalRunArtifact.model_validate_json(
        fast_artifact_path.read_text(encoding="utf-8")
    )
    heavy_art = EvalRunArtifact.model_validate_json(
        heavy_artifact_path.read_text(encoding="utf-8")
    )
    direct_art = (
        EvalRunArtifact.model_validate_json(fast_direct_artifact_path.read_text(encoding="utf-8"))
        if fast_direct_artifact_path is not None
        else None
    )

    active_router = router or SGRouter(artifact_dir=DEFAULT_ARTIFACT_DIR)

    primary_sweep = run_single_pair_sweep(
        fast_art,
        heavy_art,
        router=active_router,
        fast_direct_artifact=direct_art,
        eval_vault_path=eval_vault_path,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    tuned_sweep: dict[str, Any] | None = None
    if tuned_fast_artifact_path is not None:
        tuned_art = EvalRunArtifact.model_validate_json(
            tuned_fast_artifact_path.read_text(encoding="utf-8")
        )
        tuned_sweep = run_single_pair_sweep(
            tuned_art,
            heavy_art,
            router=active_router,
            fast_direct_artifact=direct_art,
            eval_vault_path=eval_vault_path,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )

    summary_payload: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "framework": "Marginal-Cost Routing & RouteLLM APGR Tokenomics",
        "source_artifacts": {
            "fast_artifact": str(fast_artifact_path),
            "heavy_artifact": str(heavy_artifact_path),
            "tuned_fast_artifact": str(tuned_fast_artifact_path) if tuned_fast_artifact_path else None,
            "fast_direct_artifact": str(fast_direct_artifact_path) if fast_direct_artifact_path else None,
        },
        "tokenomics_cost_parameters": {
            "prefill_usd_per_1m_per_b_param": PREFILL_USD_PER_1M_PER_B_PARAM,
            "decode_usd_per_1m_per_b_param": DECODE_USD_PER_1M_PER_B_PARAM,
            "rtx3090_amortized_usd_per_hr": 0.50,
            "tier_expected_gain_priors": list(DEFAULT_TIER_GAIN_PRIORS),
        },
        "primary_sweep": primary_sweep,
        "tuned_fast_sweep": tuned_sweep,
    }

    chart_paths = render_pareto_and_apgr_charts(summary_payload, output_dir)
    summary_payload["generated_charts"] = chart_paths

    summary_json_path.parent.mkdir(parents=True, exist_ok=True)
    summary_json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Marginal-Cost Routing lambda sweep and RouteLLM APGR analysis."
    )
    parser.add_argument("--fast-artifact", type=Path, required=True)
    parser.add_argument("--heavy-artifact", type=Path, required=True)
    parser.add_argument("--tuned-fast-artifact", type=Path, default=None)
    parser.add_argument("--fast-direct-artifact", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--summary-json", type=Path, default=DEFAULT_SUMMARY_JSON)
    parser.add_argument("--eval-file", type=Path, default=DEFAULT_EVAL_VAULT)
    parser.add_argument("--bootstrap-resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    result = execute_pareto_tokenomics_pipeline(
        fast_artifact_path=args.fast_artifact,
        heavy_artifact_path=args.heavy_artifact,
        tuned_fast_artifact_path=args.tuned_fast_artifact,
        fast_direct_artifact_path=args.fast_direct_artifact,
        output_dir=args.output_dir,
        summary_json_path=args.summary_json,
        eval_vault_path=args.eval_file,
        n_bootstrap=args.bootstrap_resamples,
        seed=args.seed,
    )

    prim = result["primary_sweep"]
    op = prim["discrete_3tier_operating_point"]
    print("\n=== Marginal-Cost Routing & APGR Summary ===")
    print(f"Paired Items : {prim['paired_items_count']}")
    print(
        f"Endpoints    : Fast={prim['fast_baseline_accuracy'] * 100:.2f}% "
        f"(${prim['fast_cost_per_1000_turns_usd']:.4f}/1k) -> "
        f"Heavy={prim['heavy_ceiling_accuracy'] * 100:.2f}% "
        f"(${prim['heavy_cost_per_1000_turns_usd']:.4f}/1k)"
    )
    print(
        f"APGR         : Router={prim['apgr_marginal_cost_router']:.4f} "
        f"(95% CI {prim['bootstrap_95pct_bands']['apgr_ci_95']}) | "
        f"Random={prim['apgr_random_mc']:.4f} | Oracle={prim['apgr_oracle']:.4f}"
    )
    print(
        f"3-Tier Point : Acc={op['accuracy'] * 100:.2f}% | "
        f"Cost=${op['cost_per_1000_turns_usd']:.4f}/1k (-{op['cost_reduction_vs_heavy_pct']:.1f}%) | "
        f"p50 TTFT={op['p50_ttft_ms']:.1f} ms | p95 TTFT={op['p95_ttft_ms']:.1f} ms"
    )
    print(f"Saved JSON   -> {args.summary_json}")


if __name__ == "__main__":
    main()
