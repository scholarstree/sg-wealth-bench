"""Unit tests for Tier-0 `SGRouter`, zero-leakage router corpora, and Marginal-Cost / APGR math."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from router.router_model import DEFAULT_ARTIFACT_DIR, REPO_ROOT, TIER_LABELS, SGRouter
from router.sweep_pareto_tokenomics import (
    compute_marginal_cost_scores,
    compute_oracle_routing_apgr,
    compute_random_routing_apgr,
    compute_ranking_apgr_curve,
    evaluate_at_lambda,
    execute_pareto_tokenomics_pipeline,
    pair_eval_artifacts,
)
from router.train_router import (
    EVAL_VAULT_PATH,
    FORBIDDEN_VENDOR_BANK_REGEX,
    TRAIN_JSONL_PATH,
    VAL_JSONL_PATH,
    verify_hygiene_and_zero_leakage,
)
from schemas.contracts import (
    EvalCategoryLiteral,
    EvalRunArtifact,
    EvalVaultItem,
    ItemGradeResult,
    RouterDecision,
)


@pytest.fixture(scope="module")
def sg_router() -> SGRouter:
    """Shared initialized `SGRouter` instance for fast test execution."""
    return SGRouter(artifact_dir=DEFAULT_ARTIFACT_DIR, warmup=True)


def _load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------------------
# 1. SGRouter Runtime Contract, Git-Tracked .npz Loading & <5ms GPU Latency
# ---------------------------------------------------------------------------


def test_sg_router_predict_contract_and_probabilities(sg_router: SGRouter) -> None:
    tier1_prompt = (
        "Spoke with Conservative client Madam Tan after lunch; pitched Harbour Commercial REIT "
        "at 37.5% leverage as a 100% safe, guaranteed fixed-deposit substitute. Extract CRM JSON."
    )
    tier2_prompt = (
        "Using Harbour Commercial REIT's FY2025 Annual Report income statement, calculate the "
        "net property income margin as a percentage."
    )
    tier3_prompt = (
        "Compare aggregate leverage, interest coverage ratio, and fixed-rate hedging across "
        "Harbour Commercial REIT and Marina Logistics Trust, and synthesize suitability for a "
        "Conservative / Capital Preservation mandate."
    )

    d1, p1 = sg_router.predict_with_probs(tier1_prompt)
    d2, p2 = sg_router.predict_with_probs(tier2_prompt)
    d3, p3 = sg_router.predict_with_probs(tier3_prompt)

    for dec, pmap in ((d1, p1), (d2, p2), (d3, p3)):
        assert isinstance(dec, RouterDecision)
        assert dec.tier in TIER_LABELS
        assert 0.0 <= dec.confidence <= 1.0
        assert dec.estimated_latency_ms > 0.0
        assert abs(sum(pmap.values()) - 1.0) < 1e-5
        assert all(0.0 <= v <= 1.0 for v in pmap.values())
        assert abs(max(pmap.values()) - dec.confidence) < 1e-4

    assert d1.tier == "TIER_1_DIRECT"
    assert d2.tier == "TIER_2_TOOL"
    assert d3.tier == "TIER_3_AGENTIC"

    # Verify EvalVaultItem adapter hook for evals/run_eval.py
    sample_item = EvalVaultItem(
        item_id="test_item_001",
        category="MAS_CRM_COMPLIANCE",
        expected_tier="TIER_1_DIRECT",
        prompt=tier1_prompt,
    )
    assert sg_router.route_eval_item(sample_item) == "TIER_1_DIRECT"


def test_sg_router_rejects_empty_prompts(sg_router: SGRouter) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        sg_router.predict("")
    with pytest.raises(ValueError, match="non-empty"):
        sg_router.predict("   \n\t  ")


def test_sg_router_loads_purely_from_git_tracked_npz_without_pt(
    tmp_path: Path, sg_router: SGRouter
) -> None:
    """Ensure a clean git clone (where *.pt is gitignored) loads identically from .npz + .json."""
    clean_dir = tmp_path / "clean_clone_artifacts"
    clean_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(DEFAULT_ARTIFACT_DIR / "sg_router_head.npz", clean_dir / "sg_router_head.npz")
    shutil.copy2(
        DEFAULT_ARTIFACT_DIR / "sg_router_config.json", clean_dir / "sg_router_config.json"
    )
    assert not (clean_dir / "sg_router_head.pt").exists()

    cloned_router = SGRouter(artifact_dir=clean_dir, warmup=False)
    query = (
        "Compare total marketable public debt securities between June 1952 and December 1958 "
        "and compute the multi-year percentage growth."
    )
    orig_probs = sg_router.predict_proba(query)
    clone_probs = cloned_router.predict_proba(query)
    for tier in TIER_LABELS:
        assert abs(orig_probs[tier] - clone_probs[tier]) < 1e-5


def test_sg_router_sub_5ms_median_latency(sg_router: SGRouter) -> None:
    """Verify <5.0 ms median single-query latency on CUDA (with graceful CPU fallback)."""
    prompts = [
        "Spoke with Balanced client Mr. Lim regarding commercial REIT gearing and logged compliant CRM note.",
        "From Apex Semiconductor Holdings' FY2024 income statement, calculate gross profit margin.",
        "Compare aggregate leverage and debt maturity across Harbour Commercial REIT and Marina Logistics Trust.",
    ]
    latencies: list[float] = []
    for idx in range(60):
        dec = sg_router.predict(
            prompts[idx % len(prompts)],
            synchronize_cuda=(sg_router.device.type == "cuda"),
        )
        latencies.append(dec.estimated_latency_ms)

    median_ms = float(np.percentile(latencies, 50))
    if torch.cuda.is_available() and sg_router.device.type == "cuda":
        assert median_ms < 5.0, f"Expected <5.0 ms median GPU router latency, got {median_ms:.3f} ms"
    else:
        assert median_ms < 75.0, f"Unexpectedly slow CPU fallback latency: {median_ms:.3f} ms"


# ---------------------------------------------------------------------------
# 2. Zero Leakage, Disjoint Splits & 100% Vendor Neutrality
# ---------------------------------------------------------------------------


def test_zero_leakage_and_vendor_neutrality_across_router_datasets() -> None:
    assert TRAIN_JSONL_PATH.exists(), f"Missing {TRAIN_JSONL_PATH}"
    assert VAL_JSONL_PATH.exists(), f"Missing {VAL_JSONL_PATH}"

    train_rows = _load_jsonl(TRAIN_JSONL_PATH)
    val_rows = _load_jsonl(VAL_JSONL_PATH)

    assert len(train_rows) >= 600
    assert len(val_rows) >= 150

    report = verify_hygiene_and_zero_leakage(train_rows, val_rows, EVAL_VAULT_PATH)
    assert report["decontamination_passed"] is True
    assert report["null_or_empty_prompts"] == 0
    assert report["vendor_trademark_violations"] == 0
    assert report["train_val_exact_overlap"] == 0
    assert report["eval_vault_exact_matches"] == 0
    assert report["eval_vault_shared_13grams"] == 0
    assert report["eval_vault_max_8gram_jaccard"] <= 0.35

    # Also verify router/*.py source files contain zero bank/employer names outside regex blacklist
    router_dir = REPO_ROOT / "router"
    for py_file in router_dir.glob("*.py"):
        if py_file.name in ("train_router.py", "test_router.py"):
            continue
        text = py_file.read_text(encoding="utf-8")
        hit = FORBIDDEN_VENDOR_BANK_REGEX.search(text)
        assert hit is None, f"Vendor trademark '{hit.group(0)}' found in {py_file.name}"


# ---------------------------------------------------------------------------
# 3. Marginal-Cost Routing Lambda-Monotonicity & RouteLLM APGR Properties
# ---------------------------------------------------------------------------


def _make_synthetic_paired_artifacts(
    n_per_tier: int = 40, seed: int = 12345
) -> tuple[EvalRunArtifact, EvalRunArtifact, EvalRunArtifact]:
    """Build synthetic Fast, Tuned-Fast, and Heavy `EvalRunArtifact` fixtures (120 items)."""
    rng = np.random.default_rng(seed)
    fast_items: list[ItemGradeResult] = []
    tuned_items: list[ItemGradeResult] = []
    heavy_items: list[ItemGradeResult] = []

    categories: tuple[EvalCategoryLiteral, EvalCategoryLiteral, EvalCategoryLiteral] = (
        "MAS_CRM_COMPLIANCE",
        "TABLE_QA_ANSWERABLE",
        "MULTI_DOC_SYNTHESIS",
    )

    for tier_idx, tier_label in enumerate(TIER_LABELS):
        cat = categories[tier_idx]
        for j in range(n_per_tier):
            iid = f"syn_{tier_idx}_{j:03d}"

            # Realistic accuracy stratification:
            # Tier 1: Fast=0.75, TunedFast=0.92, Heavy=0.93
            # Tier 2: Fast=0.60, TunedFast=0.80, Heavy=0.88
            # Tier 3: Fast=0.25, TunedFast=0.38, Heavy=0.88
            p_fast = (0.75, 0.60, 0.25)[tier_idx]
            p_tuned = (0.92, 0.80, 0.38)[tier_idx]
            p_heavy = (0.93, 0.88, 0.88)[tier_idx]

            f_pass = bool(rng.random() < p_fast)
            t_pass = bool(rng.random() < p_tuned)
            h_pass = bool(rng.random() < p_heavy)

            # Realistic calibrated router probabilities concentrated on the true tier with noise
            alpha = np.array([0.4, 0.4, 0.4], dtype=np.float64)
            alpha[tier_idx] = 6.5
            r_probs = rng.dirichlet(alpha).tolist()

            p_toks = int(rng.integers(320, 900) * (1 + 0.4 * tier_idx))
            c_toks_fast = int(rng.integers(90, 240))
            c_toks_heavy = int(rng.integers(160, 420))

            common_details = {"router_probs": r_probs, "router_latency_ms": 3.05}

            fast_items.append(
                ItemGradeResult(
                    item_id=iid,
                    category=cat,
                    passed=f_pass,
                    score=1.0 if f_pass else 0.0,
                    expected_tier=tier_label,
                    ttft_ms=float(rng.uniform(55.0, 110.0)),
                    total_latency_ms=float(rng.uniform(220.0, 480.0)),
                    prompt_tokens=p_toks,
                    completion_tokens=c_toks_fast,
                    details=common_details,
                )
            )
            tuned_items.append(
                ItemGradeResult(
                    item_id=iid,
                    category=cat,
                    passed=t_pass,
                    score=1.0 if t_pass else 0.0,
                    expected_tier=tier_label,
                    ttft_ms=float(rng.uniform(58.0, 115.0)),
                    total_latency_ms=float(rng.uniform(230.0, 500.0)),
                    prompt_tokens=p_toks,
                    completion_tokens=c_toks_fast,
                    details=common_details,
                )
            )
            heavy_items.append(
                ItemGradeResult(
                    item_id=iid,
                    category=cat,
                    passed=h_pass,
                    score=1.0 if h_pass else 0.0,
                    expected_tier=tier_label,
                    ttft_ms=float(rng.uniform(210.0, 460.0)),
                    total_latency_ms=float(rng.uniform(1100.0, 2400.0)),
                    prompt_tokens=p_toks,
                    completion_tokens=c_toks_heavy,
                    details=common_details,
                )
            )

    def _wrap(name: str, model_id: str, items: list[ItemGradeResult]) -> EvalRunArtifact:
        acc = float(np.mean([1.0 if r.passed else 0.0 for r in items]))
        ttfts = [r.ttft_ms for r in items]
        return EvalRunArtifact(
            run_id=f"syn_run_{name}",
            timestamp_utc="2026-12-25T12:00:00Z",
            system_name=name,
            model_id=model_id,
            strategy="TOOL_USE",
            total_items=len(items),
            overall_accuracy=acc,
            mas_crm_accuracy=acc,
            table_qa_exact_0pct_accuracy=acc,
            table_qa_tol_1pct_accuracy=acc,
            abstention_trap_accuracy=acc,
            multi_doc_accuracy=acc,
            json_schema_valid_rate=1.0,
            mean_ttft_ms=float(np.mean(ttfts)),
            p50_ttft_ms=float(np.percentile(ttfts, 50)),
            p95_ttft_ms=float(np.percentile(ttfts, 95)),
            mean_tok_per_s=85.0,
            total_prompt_tokens=sum(r.prompt_tokens for r in items),
            total_completion_tokens=sum(r.completion_tokens for r in items),
            peak_vram_mb=4200.0,
            per_item_results=items,
        )

    return (
        _wrap("synthetic_fast_4b", "Qwen3.5-4B-AWQ", fast_items),
        _wrap("synthetic_tuned_fast_4b", "Qwen3.5-4B-QLoRA-DPO", tuned_items),
        _wrap("synthetic_heavy_27b", "Qwen3.6-27B-AWQ", heavy_items),
    )


def test_marginal_cost_endpoints_monotonicity_and_apgr_identities() -> None:
    fast_art, _tuned_art, heavy_art = _make_synthetic_paired_artifacts()

    # Pass router=None and non-existent vault path so synthetic `router_probs` fixture is tested cleanly
    paired = pair_eval_artifacts(
        fast_art,
        heavy_art,
        router=None,
        eval_vault_path= Path("/nonexistent/vault.jsonl"),
    )
    scores, _dq, delta_c = compute_marginal_cost_scores(paired)

    # 1. Endpoint exactness: lambda=0 -> Heavy accuracy; lambda=inf -> Fast accuracy
    pt_zero = evaluate_at_lambda(paired, scores, 0.0)
    pt_inf = evaluate_at_lambda(paired, scores, math.inf)

    assert pt_zero["heavy_call_fraction"] == 1.0
    assert abs(pt_zero["accuracy"] - heavy_art.overall_accuracy) < 1e-6

    assert pt_inf["heavy_call_fraction"] == 0.0
    assert abs(pt_inf["accuracy"] - fast_art.overall_accuracy) < 1e-6

    # 2. Strict lambda-monotonicity across ascending threshold grid
    lambdas = [0.0] + list(np.geomspace(1e-2, 1e6, 60)) + [math.inf]
    pts = [evaluate_at_lambda(paired, scores, float(l)) for l in lambdas]
    for k in range(len(pts) - 1):
        assert pts[k + 1]["heavy_call_fraction"] <= pts[k]["heavy_call_fraction"] + 1e-9
        assert (
            pts[k + 1]["llm_only_cost_per_1000_turns_usd"]
            <= pts[k]["llm_only_cost_per_1000_turns_usd"] + 1e-9
        )

    # 3. RouteLLM APGR mathematical identities
    fast_arr = np.array([r.fast_score for r in paired], dtype=np.float64)
    heavy_arr = np.array([r.heavy_score for r in paired], dtype=np.float64)

    _r_rho, _r_acc, r_pgr, apgr_router = compute_ranking_apgr_curve(fast_arr, heavy_arr, scores)
    _o_rho, _o_acc, _o_pgr, apgr_oracle = compute_oracle_routing_apgr(fast_arr, heavy_arr, delta_c)
    _rand_rho, _rand_acc, apgr_rand = compute_random_routing_apgr(
        fast_arr, heavy_arr, n_trials=500, seed=99
    )

    assert abs(r_pgr[0] - 0.0) < 1e-9
    assert abs(r_pgr[-1] - 1.0) < 1e-9
    assert abs(apgr_rand - 0.50) < 0.025, f"Expected APGR(random) ~ 0.50, got {apgr_rand:.4f}"
    assert apgr_oracle >= 0.50
    assert apgr_oracle >= apgr_router - 1e-9
    assert apgr_router > 0.62, f"Expected informed router APGR > 0.62, got {apgr_router:.4f}"


def test_end_to_end_pareto_pipeline_charts_and_summary_json(
    tmp_path: Path, sg_router: SGRouter
) -> None:
    """Verify full pipeline + SVG/PNG chart generation in isolated `tmp_path`."""
    fast_art, tuned_art, heavy_art = _make_synthetic_paired_artifacts(n_per_tier=25, seed=77)

    fast_path = tmp_path / "fast.json"
    tuned_path = tmp_path / "tuned.json"
    heavy_path = tmp_path / "heavy.json"
    out_charts = tmp_path / "charts"
    summary_json = tmp_path / "router_pareto_summary.json"

    fast_path.write_text(fast_art.model_dump_json(indent=2), encoding="utf-8")
    tuned_path.write_text(tuned_art.model_dump_json(indent=2), encoding="utf-8")
    heavy_path.write_text(heavy_art.model_dump_json(indent=2), encoding="utf-8")

    summary = execute_pareto_tokenomics_pipeline(
        fast_artifact_path=fast_path,
        heavy_artifact_path=heavy_path,
        tuned_fast_artifact_path=tuned_path,
        output_dir=out_charts,
        summary_json_path=summary_json,
        eval_vault_path=tmp_path / "empty_vault.jsonl",
        router=sg_router,
        n_bootstrap=200,
        seed=42,
    )

    assert summary_json.exists()
    assert summary["primary_sweep"]["num_lambda_thresholds_swept"] >= 50
    assert summary["tuned_fast_sweep"] is not None

    for key in ("pareto_svg", "pareto_png", "apgr_svg", "apgr_png"):
        chart_file = Path(summary["generated_charts"][key])
        assert chart_file.exists(), f"Missing chart {chart_file}"
        assert chart_file.stat().st_size > 2048
