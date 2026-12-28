"""Compile Master 600-Item SGWealthBench v2.0 Statistical Comparison for Runpod Parallel v3 Models.

Compares:
  - `Untuned Qwen3.5-4B`
  - `Qwen3.5-4B-SGWealth v2` (74.67% prior local best 4B)
  - `Qwen3.5-4B-SGWealth v3 Track A (Zero-Teacher Self-Play RLVR)` (Runpod H100)
  - `Qwen3.5-4B-SGWealth v3 Track B (Apache-2.0 Qwen4-Distill + RLVR)` (Runpod H100)
  - `qwen/qwen4-35b-a3b` (OpenRouter, untruncated 2560tok: 80.33%)
  - `Gemma 4 26B-A4B` (Independent Rival 26B Target: 87.50%)
  - `3-Tier Routed v3 System` (`SGRouter v2` + Best `4B v3` + `Gemma 4 26B`)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evals.run_eval import load_eval_vault
from evals.run_v2_baseline_sweep import (
    EVAL_V2_PATH,
    RESULTS_DIR,
    _slice_metrics,
    mcnemar_test,
)
from schemas.contracts import EvalRunArtifact
from train.run_v2_train_and_eval import build_routed_3tier_v2_artifact


def main() -> None:
    vault_items = load_eval_vault(EVAL_V2_PATH)
    all_ids = {it.item_id for it in vault_items}
    v1_ids = {it.item_id for it in vault_items if it.benchmark_version == "1.0"}
    v2_ids = {it.item_id for it in vault_items if it.benchmark_version == "2.0"}

    def _load(fname: str) -> EvalRunArtifact:
        return EvalRunArtifact.model_validate_json((RESULTS_DIR / fname).read_text(encoding="utf-8"))

    untuned_tool = _load("v2_600_qwen35_4b_untuned_tool_use.json")
    v2_tool = _load("v2_600_qwen35_4b_sgwealth_v2_tool_use.json")
    qwen4_tool = _load("v2_600_openrouter_qwen_qwen4_35b_a3b_tool_use_2560tok.json")
    gemma_tool = _load("v2_600_gemma4_26b_a4b_tool_use.json")

    trackA_tool = _load("v3_600_runpod_trackA_selfplay_tool_use.json")
    trackA_guided = _load("v3_600_runpod_trackA_selfplay_guided_json.json")
    trackB_tool = _load("v3_600_runpod_trackB_qwen4distill_tool_use.json")
    trackB_guided = _load("v3_600_runpod_trackB_qwen4distill_guided_json.json")

    best_v3_tool = trackB_tool if trackB_tool.overall_accuracy >= trackA_tool.overall_accuracy else trackA_tool
    best_v3_guided = trackB_guided if trackB_tool.overall_accuracy >= trackA_tool.overall_accuracy else trackA_guided

    routed_v3 = build_routed_3tier_v2_artifact(
        vault_items=vault_items,
        v2_guided=best_v3_guided,
        v2_tool=best_v3_tool,
        heavy_tool=gemma_tool,
    )
    (RESULTS_DIR / "v3_600_routed_3tier_v3_system.json").write_text(
        routed_v3.model_dump_json(indent=2), encoding="utf-8"
    )

    systems = {
        "qwen35_4b_untuned_tool_use": untuned_tool,
        "qwen35_4b_sgwealth_v2_tool_use": v2_tool,
        "qwen35_4b_sgwealth_v3_trackA_selfplay_tool_use": trackA_tool,
        "qwen35_4b_sgwealth_v3_trackA_selfplay_guided_json": trackA_guided,
        "qwen35_4b_sgwealth_v3_trackB_qwen4distill_tool_use": trackB_tool,
        "qwen35_4b_sgwealth_v3_trackB_qwen4distill_guided_json": trackB_guided,
        "openrouter_qwen4_35b_a3b_2560tok_tool_use": qwen4_tool,
        "gemma4_26b_a4b_tool_use": gemma_tool,
        "routed_3tier_v3_system": routed_v3,
    }

    summary: dict[str, Any] = {}
    for k, art in systems.items():
        summary[k] = {
            "model_id": art.model_id,
            "adapter_id": art.adapter_id,
            "strategy": art.strategy,
            "full_600": _slice_metrics(art, all_ids),
            "v1_300_slice": _slice_metrics(art, v1_ids),
            "v2_300_new_slice": _slice_metrics(art, v2_ids),
        }

    def _flags(art: EvalRunArtifact) -> list[bool]:
        by_id = {r.item_id: r.passed for r in art.per_item_results}
        return [by_id[it.item_id] for it in vault_items]

    paired = {
        "v2_4b_vs_v3_trackA_selfplay": mcnemar_test(_flags(v2_tool), _flags(trackA_tool)),
        "v2_4b_vs_v3_trackB_qwen4distill": mcnemar_test(_flags(v2_tool), _flags(trackB_tool)),
        "v3_trackA_selfplay_vs_v3_trackB_qwen4distill": mcnemar_test(_flags(trackA_tool), _flags(trackB_tool)),
        "qwen4_35b_a3b_vs_v3_trackA_selfplay": mcnemar_test(_flags(qwen4_tool), _flags(trackA_tool)),
        "qwen4_35b_a3b_vs_v3_trackB_qwen4distill": mcnemar_test(_flags(qwen4_tool), _flags(trackB_tool)),
        "gemma4_26b_vs_v3_trackA_selfplay": mcnemar_test(_flags(gemma_tool), _flags(trackA_tool)),
        "gemma4_26b_vs_v3_trackB_qwen4distill": mcnemar_test(_flags(gemma_tool), _flags(trackB_tool)),
        "gemma4_26b_vs_routed_3tier_v3": mcnemar_test(_flags(gemma_tool), _flags(routed_v3)),
    }

    report = {
        "benchmark": "SGWealthBench v2.0 (600 Items) — Qwen3.5-4B-SGWealth v3 Parallel Runpod H100 Ablation",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "systems": summary,
        "paired_mcnemar_tests": paired,
    }
    out = RESULTS_DIR / "v3_600_runpod_parallel_comparison.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Saved Master v3 Report] {out}", flush=True)
    for k, s in summary.items():
        f6 = s["full_600"]
        print(
            f"  {k:<52s} | Full600={f6['overall_accuracy']*100:5.2f}% "
            f"| CRM={f6['mas_crm_accuracy']*100:5.1f}% "
            f"| TQA={f6['table_qa_exact_0pct']*100:5.1f}% "
            f"| Trap={f6['abstention_trap_accuracy']*100:5.1f}% "
            f"| MultiDoc={f6['multi_doc_accuracy']*100:5.1f}%"
        )


if __name__ == "__main__":
    main()
