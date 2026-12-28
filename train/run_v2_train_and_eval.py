"""End-to-End Multi-Turn QLoRA SFT + DPO Training & 600-Item v2 Evaluation Pipeline.

Orchestrates:
  1. Polite GPU Queue + `/tmp/rtx3090_gpu_owner.lock` acquisition (`VRAM <= 500 MiB`).
  2. Stage 1 Multi-Turn 4-Tool QLoRA SFT (`data/sft_train_v2.jsonl` -> `adapters/qwen35_4b_qlora_sft_v2`)
     in an isolated subprocess (`max_length=6656`, `batch_size=1`, `grad_accum=8`, `epochs=2.0`).
  3. Stage 2 Multi-Turn 4-Tool QLoRA DPO (`data/dpo_pairs_v2.jsonl` -> `adapters/qwen35_4b_qlora_dpo_v2`)
     in an isolated subprocess (`max_length=6656`, `batch_size=1`, `grad_accum=8`, `epochs=1.0`).
  4. Post-Training 600-Item `vLLM` Evaluation of `Qwen3.5-4B-SGWealth (v2)` in both
     `FEW_SHOT_GUIDED_JSON` and 4-Tool `TOOL_USE` (`BAAI/bge-m3` Hybrid RAG + CRM KYC + `python_calc`).
  5. Full 3-Tier Routed System (`SGRouter v2` dispatching `TIER_1_DIRECT` -> `SGWealth v2 Guided`,
     `TIER_2_TOOL` -> `SGWealth v2 Tool-Use`, `TIER_3_AGENTIC` -> `Gemma 4 26B-A4B Tool-Use`).
  6. Master Pre-vs-Post-Training Statistical Comparison (`evals/results/v2_600_post_training_comparison.json`)
     and unconditional `/tmp/rtx3090_gpu_owner.lock` release.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evals.run_eval import (
    aggregate_eval_artifact,
    load_eval_vault,
    query_gpu_vram_mb,
)
from evals.run_v2_baseline_sweep import (
    EVAL_V2_PATH,
    GPU_LOCK_PATH,
    RESULTS_DIR,
    ManagedVLLMServer,
    _run_or_load,
    _slice_metrics,
    mcnemar_test,
    prewarm_retriever_and_offload_to_cpu,
    resolve_cached_snapshot,
    wait_for_gpu_clear,
)
from router.router_model import SGRouter
from schemas.contracts import EvalRunArtifact, ItemGradeResult

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_BIN = REPO_ROOT / ".venv" / "bin" / "python"
SFT_V2_DATA = REPO_ROOT / "data" / "sft_train_v2.jsonl"
SFT_V2_VAL = REPO_ROOT / "train" / "data" / "sft_val_v2.jsonl"
DPO_V2_DATA = REPO_ROOT / "data" / "dpo_pairs_v2.jsonl"
SFT_V2_ADAPTER = REPO_ROOT / "adapters" / "qwen35_4b_qlora_sft_v2"
DPO_V2_ADAPTER = REPO_ROOT / "adapters" / "qwen35_4b_qlora_dpo_v2"


def _run_subprocess_checked(cmd: list[str], label: str) -> None:
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    print(f"\n[{label}] Launching: {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=False)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"[{label}] exited with non-zero code {proc.returncode} after {elapsed:.1f}s")
    print(f"[{label}] Completed cleanly in {elapsed:.1f}s (VRAM={query_gpu_vram_mb():.0f} MiB)", flush=True)


def build_routed_3tier_v2_artifact(
    *,
    vault_items: list[Any],
    v2_guided: EvalRunArtifact,
    v2_tool: EvalRunArtifact,
    heavy_tool: EvalRunArtifact,
) -> EvalRunArtifact:
    router = SGRouter(device="cpu")
    guided_by_id = {r.item_id: r for r in v2_guided.per_item_results}
    tool_by_id = {r.item_id: r for r in v2_tool.per_item_results}
    heavy_by_id = {r.item_id: r for r in heavy_tool.per_item_results}

    routed_results: list[ItemGradeResult] = []
    for it in vault_items:
        dec = router.predict(it.prompt)
        if dec.tier == "TIER_1_DIRECT":
            src = guided_by_id[it.item_id]
        elif dec.tier == "TIER_2_TOOL":
            src = tool_by_id[it.item_id]
        else:
            src = heavy_by_id[it.item_id]

        updated = src.model_copy(
            update={
                "routed_tier": dec.tier,
                "expected_tier": it.expected_tier,
                "ttft_ms": round(src.ttft_ms + dec.estimated_latency_ms, 3),
                "total_latency_ms": round(src.total_latency_ms + dec.estimated_latency_ms, 3),
            }
        )
        routed_results.append(updated)

    art = aggregate_eval_artifact(
        routed_results,
        system_name="v2_600_routed_3tier_v2_system",
        model_id="SGRouter_v2 + Qwen3.5-4B-SGWealth_v2 + Gemma-4-26B-A4B",
        adapter_id="qwen35_4b_qlora_dpo_v2",
        strategy="ROUTED_3TIER",
        eval_file="data/eval_vault_v2_600.jsonl",
        peak_vram_mb=max(v2_tool.peak_vram_mb, heavy_tool.peak_vram_mb),
    )
    out_path = RESULTS_DIR / "v2_600_routed_3tier_v2_system.json"
    out_path.write_text(art.model_dump_json(indent=2), encoding="utf-8")
    return art


def main() -> None:
    assert SFT_V2_DATA.exists() and SFT_V2_VAL.exists() and DPO_V2_DATA.exists(), (
        "Missing v2 training JSONLs; run `python -m train.synthesize_v2_dataset` first."
    )

    wait_for_gpu_clear(max_used_mb=500.0, poll_s=12.0)
    lock_payload = {
        "owner": "sgwealthbench-v2-training",
        "conversation_id": "71b8835b-22c9-4509-ba78-6c1451bb8a27",
        "pid": os.getpid(),
        "acquired_utc": datetime.now(timezone.utc).isoformat(),
        "note": "Running Qwen3.5-4B-SGWealth v2 Multi-Turn QLoRA SFT + DPO + 600-item vLLM eval.",
    }
    GPU_LOCK_PATH.write_text(json.dumps(lock_payload, indent=2), encoding="utf-8")
    print(f"[GPU Lock] Acquired {GPU_LOCK_PATH}", flush=True)

    try:
        # 1. Stage 1 Multi-Turn QLoRA SFT
        sft_metrics_file = SFT_V2_ADAPTER / "training_metrics.json"
        if not sft_metrics_file.exists():
            wait_for_gpu_clear(max_used_mb=500.0, poll_s=10.0)
            _run_subprocess_checked(
                [
                    str(PYTHON_BIN),
                    "-m",
                    "train.train_qlora_sft",
                    "--train-file",
                    str(SFT_V2_DATA),
                    "--val-file",
                    str(SFT_V2_VAL),
                    "--output-dir",
                    str(SFT_V2_ADAPTER),
                    "--epochs",
                    "2.0",
                    "--lr",
                    "2e-4",
                    "--batch-size",
                    "1",
                    "--grad-accum",
                    "8",
                    "--max-length",
                    "6656",
                ],
                label="Stage-1 Multi-Turn QLoRA SFT v2",
            )
        else:
            print(f"[Resume] Found existing Stage-1 SFT v2 adapter at {SFT_V2_ADAPTER}", flush=True)

        # 2. Stage 2 Multi-Turn QLoRA DPO
        dpo_metrics_file = DPO_V2_ADAPTER / "training_metrics.json"
        if not dpo_metrics_file.exists():
            wait_for_gpu_clear(max_used_mb=500.0, poll_s=10.0)
            _run_subprocess_checked(
                [
                    str(PYTHON_BIN),
                    "-m",
                    "train.train_dpo",
                    "--sft-adapter-dir",
                    str(SFT_V2_ADAPTER),
                    "--dpo-file",
                    str(DPO_V2_DATA),
                    "--output-dir",
                    str(DPO_V2_ADAPTER),
                    "--epochs",
                    "1.0",
                    "--beta",
                    "0.1",
                    "--lr",
                    "5e-6",
                    "--batch-size",
                    "1",
                    "--grad-accum",
                    "8",
                    "--max-length",
                    "6656",
                ],
                label="Stage-2 Multi-Turn QLoRA DPO v2",
            )
        else:
            print(f"[Resume] Found existing Stage-2 DPO v2 adapter at {DPO_V2_ADAPTER}", flush=True)

        # Save consolidated v2 training telemetry
        combined_train_metrics = {
            "model_id": "Qwen3.5-4B-SGWealth-v2-LoRA",
            "base_model": "Qwen/Qwen3.5-4B",
            "benchmark_target": "SGWealthBench v2.0 (600 items, Multi-Turn 4-Tool Hybrid BGE-M3 RAG & KYC)",
            "stage_1_qlora_sft_v2": json.loads(sft_metrics_file.read_text(encoding="utf-8")),
            "stage_2_qlora_dpo_v2": json.loads(dpo_metrics_file.read_text(encoding="utf-8")),
        }
        (RESULTS_DIR / "training_metrics_qlora_sft_dpo_v2.json").write_text(
            json.dumps(combined_train_metrics, indent=2),
            encoding="utf-8",
        )

        # 3. Post-Training 600-Item vLLM Evaluation (GUIDED_JSON + 4-Tool TOOL_USE)
        prewarm_retriever_and_offload_to_cpu()
        qwen4b_snap = resolve_cached_snapshot("Qwen/Qwen3.5-4B")
        with ManagedVLLMServer(
            serve_target=str(qwen4b_snap),
            served_model_name="Qwen/Qwen3.5-4B",
            gpu_mem_util=0.80,
            max_model_len=24576,
            tool_parser="qwen3_coder",
            language_model_only=True,
            lora_module=f"qwen35_4b_sgwealth_v2={DPO_V2_ADAPTER}",
        ) as base_url:
            v2_guided = _run_or_load(
                out_name="v2_600_qwen35_4b_sgwealth_v2_guided_json.json",
                base_url=base_url,
                model_id="Qwen/Qwen3.5-4B",
                adapter_id="qwen35_4b_sgwealth_v2",
                system_name="v2_600_qwen35_4b_sgwealth_v2_guided_json",
                strategy="FEW_SHOT_GUIDED_JSON",
                concurrency=16,
            )
            v2_tool = _run_or_load(
                out_name="v2_600_qwen35_4b_sgwealth_v2_tool_use.json",
                base_url=base_url,
                model_id="Qwen/Qwen3.5-4B",
                adapter_id="qwen35_4b_sgwealth_v2",
                system_name="v2_600_qwen35_4b_sgwealth_v2_tool_use",
                strategy="TOOL_USE",
                concurrency=14,
            )

    finally:
        GPU_LOCK_PATH.unlink(missing_ok=True)
        print(
            f"[GPU Lock] Released {GPU_LOCK_PATH} (GPU VRAM={query_gpu_vram_mb():.0f} MiB)",
            flush=True,
        )

    # 4. Compute 3-Tier Routed v2 System & Master Pre-vs-Post Comparison Report
    vault_items = load_eval_vault(EVAL_V2_PATH)
    all_ids = {it.item_id for it in vault_items}
    v1_ids = {it.item_id for it in vault_items if it.benchmark_version == "1.0"}
    v2_ids = {it.item_id for it in vault_items if it.benchmark_version == "2.0"}

    untuned_guided = EvalRunArtifact.model_validate_json(
        (RESULTS_DIR / "v2_600_qwen35_4b_untuned_guided_json.json").read_text(encoding="utf-8")
    )
    untuned_tool = EvalRunArtifact.model_validate_json(
        (RESULTS_DIR / "v2_600_qwen35_4b_untuned_tool_use.json").read_text(encoding="utf-8")
    )
    sgw_v1_guided = EvalRunArtifact.model_validate_json(
        (RESULTS_DIR / "v2_600_qwen35_4b_sgwealth_v1_guided_json.json").read_text(encoding="utf-8")
    )
    sgw_v1_tool = EvalRunArtifact.model_validate_json(
        (RESULTS_DIR / "v2_600_qwen35_4b_sgwealth_v1_tool_use.json").read_text(encoding="utf-8")
    )
    gemma_guided = EvalRunArtifact.model_validate_json(
        (RESULTS_DIR / "v2_600_gemma4_26b_a4b_guided_json.json").read_text(encoding="utf-8")
    )
    gemma_tool = EvalRunArtifact.model_validate_json(
        (RESULTS_DIR / "v2_600_gemma4_26b_a4b_tool_use.json").read_text(encoding="utf-8")
    )

    routed_v2 = build_routed_3tier_v2_artifact(
        vault_items=vault_items,
        v2_guided=v2_guided,
        v2_tool=v2_tool,
        heavy_tool=gemma_tool,
    )

    all_systems = {
        "qwen35_4b_untuned_guided_json": untuned_guided,
        "qwen35_4b_untuned_tool_use": untuned_tool,
        "qwen35_4b_sgwealth_v1_guided_json": sgw_v1_guided,
        "qwen35_4b_sgwealth_v1_tool_use": sgw_v1_tool,
        "qwen35_4b_sgwealth_v2_guided_json": v2_guided,
        "qwen35_4b_sgwealth_v2_tool_use": v2_tool,
        "gemma4_26b_a4b_guided_json": gemma_guided,
        "gemma4_26b_a4b_tool_use": gemma_tool,
        "routed_3tier_v2_system": routed_v2,
    }

    systems_summary: dict[str, Any] = {}
    for key, art in all_systems.items():
        systems_summary[key] = {
            "model_id": art.model_id,
            "adapter_id": art.adapter_id,
            "strategy": art.strategy,
            "router_tier_accuracy": art.router_tier_accuracy,
            "mean_ttft_ms": art.mean_ttft_ms,
            "mean_tok_per_s": art.mean_tok_per_s,
            "peak_vram_mb": art.peak_vram_mb,
            "full_600": _slice_metrics(art, all_ids),
            "v1_300_slice": _slice_metrics(art, v1_ids),
            "v2_300_new_slice": _slice_metrics(art, v2_ids),
        }

    def _flags(art: EvalRunArtifact, subset: set[str]) -> list[bool]:
        by_id = {r.item_id: r.passed for r in art.per_item_results}
        return [by_id[it.item_id] for it in vault_items if it.item_id in subset]

    mcnemar_comparisons = {
        "full_600_untuned4b_tool_vs_sgwealth_v2_tool": mcnemar_test(
            _flags(untuned_tool, all_ids), _flags(v2_tool, all_ids)
        ),
        "full_600_sgwealth_v1_tool_vs_sgwealth_v2_tool": mcnemar_test(
            _flags(sgw_v1_tool, all_ids), _flags(v2_tool, all_ids)
        ),
        "v2_300_untuned4b_tool_vs_sgwealth_v2_tool": mcnemar_test(
            _flags(untuned_tool, v2_ids), _flags(v2_tool, v2_ids)
        ),
        "v2_300_sgwealth_v1_tool_vs_sgwealth_v2_tool": mcnemar_test(
            _flags(sgw_v1_tool, v2_ids), _flags(v2_tool, v2_ids)
        ),
        "full_600_sgwealth_v2_tool_vs_routed_3tier_v2": mcnemar_test(
            _flags(v2_tool, all_ids), _flags(routed_v2, all_ids)
        ),
        "full_600_gemma26b_tool_vs_routed_3tier_v2": mcnemar_test(
            _flags(gemma_tool, all_ids), _flags(routed_v2, all_ids)
        ),
    }

    report = {
        "benchmark": "SGWealthBench v2.0 (600 Items) — Pre vs Post Multi-Turn 4-Tool Alignment Report",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "eval_file": "data/eval_vault_v2_600.jsonl",
        "systems": systems_summary,
        "paired_mcnemar_tests": mcnemar_comparisons,
    }
    out_comp = RESULTS_DIR / "v2_600_post_training_comparison.json"
    out_comp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== SAVED MASTER POST-TRAINING REPORT -> {out_comp} ===", flush=True)
    for key, s in systems_summary.items():
        f6 = s["full_600"]
        s1 = s["v1_300_slice"]
        s2 = s["v2_300_new_slice"]
        gc = (
            f"{f6['gold_chunk_retrieval_rate']*100:5.1f}%"
            if f6["gold_chunk_retrieval_rate"] is not None
            else "  N/A "
        )
        print(
            f"  {key:<38s} | Full600={f6['overall_accuracy']*100:5.2f}% "
            f"| v1={s1['overall_accuracy']*100:5.2f}% | v2={s2['overall_accuracy']*100:5.2f}% "
            f"| CRM={f6['mas_crm_accuracy']*100:5.1f}% | TQA={f6['table_qa_exact_0pct']*100:5.1f}% "
            f"| Trap={f6['abstention_trap_accuracy']*100:5.1f}% | MDoc={f6['multi_doc_accuracy']*100:5.1f}% "
            f"| GoldChunk={gc}"
        )


if __name__ == "__main__":
    main()
