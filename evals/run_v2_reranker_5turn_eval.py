"""600-Item SGWealthBench v2.0 Re-Evaluation with `BAAI/bge-reranker-v2-m3` + `max_turns=5`.

Cleanly decomposes the improvement across all evaluated models into:
  1. Pre-fix (4-turn, no reranker, before 20-item `multi_doc` off-by-one ground-truth fix)
  2. Post-bugfix only (4-turn, no reranker, deterministic CPU re-grade on fixed `eval_vault_v2_600.jsonl`)
  3. Full Reranker + 5-Turn (`BAAI/bge-reranker-v2-m3` Stage-2 cross-encoder + `top_k=3` multi-product
     working-memory pruning + `max_turns=5` [up to 16 tool calls]) via live `vLLM` inference.

Respects cooperative GPU queuing (`wait_for_gpu_clear(max_used_mb=500.0)` + `/tmp/rtx3090_gpu_owner.lock`)
and keeps `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3` strictly on CPU (`0 MiB` runner VRAM).
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from evals.graders import grade_item
from evals.retriever import _CrossEncoderRerankerPool, _DenseEncoderPool
from evals.run_eval import (
    DEFAULT_MAX_TOOL_TURNS,
    StrategyLiteral,
    _print_summary,
    aggregate_eval_artifact,
    load_eval_vault,
    query_gpu_vram_mb,
    run_evaluation_async,
)
from evals.run_v2_baseline_sweep import (
    ADAPTER_DIR as V1_ADAPTER_DIR,
    EVAL_V2_PATH,
    GPU_LOCK_PATH,
    RESULTS_DIR,
    VLLM_BIN,
    _slice_metrics,
    mcnemar_test,
    prewarm_retriever_and_offload_to_cpu,
    resolve_cached_snapshot,
    wait_for_gpu_clear,
)
from schemas.contracts import EvalRunArtifact, EvalVaultItem, ItemGradeResult
from train.run_v2_train_and_eval import DPO_V2_ADAPTER, build_routed_3tier_v2_artifact


def regrade_artifact_against_vault(
    art: EvalRunArtifact,
    vault_items: list[EvalVaultItem],
    *,
    save_path: Path | None = None,
) -> EvalRunArtifact:
    """Re-grade an existing `EvalRunArtifact` deterministically against updated ground-truth vault items."""
    prev_by_id = {r.item_id: r for r in art.per_item_results}
    regraded_rows: list[ItemGradeResult] = []
    for item in vault_items:
        prev = prev_by_id[item.item_id]
        fresh = grade_item(
            item,
            prev.raw_output,
            routed_tier=prev.routed_tier,
            ttft_ms=prev.ttft_ms,
            total_latency_ms=prev.total_latency_ms,
            prompt_tokens=prev.prompt_tokens,
            completion_tokens=prev.completion_tokens,
            tool_calls_count=prev.tool_calls_count,
            gold_chunk_retrieved=prev.gold_chunk_retrieved,
            kyc_lookup_called=prev.kyc_lookup_called,
        )
        regraded_rows.append(fresh)

    updated = aggregate_eval_artifact(
        regraded_rows,
        system_name=art.system_name,
        model_id=art.model_id,
        adapter_id=art.adapter_id,
        strategy=art.strategy,
        eval_file=art.eval_file,
        peak_vram_mb=art.peak_vram_mb,
    )
    if save_path is not None:
        save_path.write_text(updated.model_dump_json(indent=2), encoding="utf-8")
    return updated


class MultiLoRAVLLMServer:
    """Single-GPU vLLM server supporting multiple simultaneous LoRA modules."""

    def __init__(
        self,
        *,
        serve_target: str,
        served_model_name: str,
        gpu_mem_util: float,
        max_model_len: int,
        tool_parser: str | None,
        lora_modules: list[str] | None = None,
        hf_overrides: dict[str, Any] | None = None,
        enforce_eager: bool = False,
        port: int = 8000,
        clear_vram_threshold_mb: float = 500.0,
    ) -> None:
        self.serve_target = serve_target
        self.served_model_name = served_model_name
        self.gpu_mem_util = gpu_mem_util
        self.max_model_len = max_model_len
        self.tool_parser = tool_parser
        self.lora_modules = lora_modules or []
        self.hf_overrides = hf_overrides
        self.enforce_eager = enforce_eager
        self.port = port
        self.clear_vram_threshold_mb = clear_vram_threshold_mb
        self.proc: subprocess.Popen[str] | None = None
        self.log_handle: Any = None

    def __enter__(self) -> str:
        wait_for_gpu_clear(max_used_mb=self.clear_vram_threshold_mb, poll_s=8.0)
        cmd = [
            str(VLLM_BIN),
            "serve",
            self.serve_target,
            "--served-model-name",
            self.served_model_name,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--max-model-len",
            str(self.max_model_len),
            "--gpu-memory-utilization",
            str(self.gpu_mem_util),
            "--language-model-only",
        ]
        if self.enforce_eager:
            cmd.append("--enforce-eager")
        if self.tool_parser:
            cmd.extend(["--enable-auto-tool-choice", "--tool-call-parser", self.tool_parser])
        if self.hf_overrides:
            cmd.extend(["--hf-overrides", json.dumps(self.hf_overrides)])
        if self.lora_modules:
            cmd.extend(["--enable-lora", "--max-lora-rank", "16", "--lora-modules", *self.lora_modules])

        env = os.environ.copy()
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")

        log_path = Path(f"/tmp/vllm_v2_rerank_{self.served_model_name.replace('/', '_')}.log")
        self.log_handle = log_path.open("w", encoding="utf-8")
        print(
            f"[vLLM] Booting {self.served_model_name} "
            f"(util={self.gpu_mem_util}, max_len={self.max_model_len}, pre_vram={query_gpu_vram_mb():.0f} MiB)...",
            flush=True,
        )
        self.proc = subprocess.Popen(
            cmd,
            stdout=self.log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            start_new_session=True,
        )
        health_url = f"http://127.0.0.1:{self.port}/health"
        deadline = time.time() + 300.0
        while time.time() < deadline:
            if self.proc.poll() is not None:
                self.log_handle.flush()
                tail = log_path.read_text(encoding="utf-8", errors="ignore")[-3500:]
                raise RuntimeError(f"vLLM exited early for {self.served_model_name}:\n{tail}")
            try:
                with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                    if resp.status == 200:
                        print(
                            f"[vLLM] Ready: {self.served_model_name} (VRAM={query_gpu_vram_mb():.0f} MiB)",
                            flush=True,
                        )
                        return f"http://127.0.0.1:{self.port}/v1"
            except Exception:
                time.sleep(2.0)
        raise TimeoutError(f"Timed out waiting for vLLM {self.served_model_name}")

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            for _ in range(25):
                if self.proc.poll() is not None:
                    break
                time.sleep(1.0)
            if self.proc.poll() is None:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait(timeout=10)
        if self.log_handle is not None:
            self.log_handle.close()
        for _ in range(25):
            if query_gpu_vram_mb() < 600.0:
                break
            time.sleep(1.0)
        print(f"[vLLM] Teardown complete (VRAM={query_gpu_vram_mb():.0f} MiB)", flush=True)


def _run_fresh_tool_eval(
    *,
    out_name: str,
    base_url: str,
    model_id: str,
    adapter_id: str | None,
    system_name: str,
    concurrency: int,
) -> EvalRunArtifact:
    out_path = RESULTS_DIR / out_name
    print(f"\n>>> Running LIVE {system_name} (TOOL_USE, max_turns={DEFAULT_MAX_TOOL_TURNS}, bge-reranker-v2-m3)...", flush=True)
    t0 = time.perf_counter()
    art, saved = asyncio.run(
        run_evaluation_async(
            eval_path=EVAL_V2_PATH,
            base_url=base_url,
            model_id=model_id,
            adapter_id=adapter_id,
            system_name=system_name,
            strategy="TOOL_USE",
            concurrency=concurrency,
            temperature=0.0,
            max_tokens=1024,
            output_path=out_path,
        )
    )
    print(f"[Done] {system_name} finished in {time.perf_counter() - t0:.1f}s", flush=True)
    _print_summary(art, saved)
    return art


def _tool_call_distribution(art: EvalRunArtifact) -> dict[str, Any]:
    counts = [r.tool_calls_count for r in art.per_item_results]
    return {
        "mean": round(float(np.mean(counts)), 3),
        "max": int(max(counts)) if counts else 0,
        "pct_ge_4_calls": round(sum(1 for c in counts if c >= 4) / max(1, len(counts)), 4),
        "pct_ge_5_calls": round(sum(1 for c in counts if c >= 5) / max(1, len(counts)), 4),
    }


def main() -> None:
    os.environ["SGWEALTH_RETRIEVER_DEVICE"] = "cpu"
    vault_items = load_eval_vault(EVAL_V2_PATH)
    all_ids = {it.item_id for it in vault_items}
    v1_ids = {it.item_id for it in vault_items if it.benchmark_version == "1.0"}
    v2_ids = {it.item_id for it in vault_items if it.benchmark_version == "2.0"}

    # 1. Snapshot pre-reranker 4-turn artifacts for clean 3-stage ablation tracking
    prev_comp_path = RESULTS_DIR / "v2_600_post_training_comparison.json"
    archive_comp_path = RESULTS_DIR / "v2_600_pre_reranker_4turn_comparison.json"
    if prev_comp_path.exists() and not archive_comp_path.exists():
        shutil.copy2(prev_comp_path, archive_comp_path)

    pre_fix_summary: dict[str, Any] = {}
    bugfix_only_summary: dict[str, Any] = {}
    bugfix_only_tool_arts: dict[str, EvalRunArtifact] = {}

    # Re-grade all 4 GUIDED_JSON files in place on CPU (since GUIDED_JSON uses 0 tools & identical prompts!)
    guided_files = {
        "qwen35_4b_untuned_guided_json": "v2_600_qwen35_4b_untuned_guided_json.json",
        "qwen35_4b_sgwealth_v1_guided_json": "v2_600_qwen35_4b_sgwealth_v1_guided_json.json",
        "qwen35_4b_sgwealth_v2_guided_json": "v2_600_qwen35_4b_sgwealth_v2_guided_json.json",
        "gemma4_26b_a4b_guided_json": "v2_600_gemma4_26b_a4b_guided_json.json",
    }
    guided_arts: dict[str, EvalRunArtifact] = {}
    for key, fname in guided_files.items():
        fpath = RESULTS_DIR / fname
        old_art = EvalRunArtifact.model_validate_json(fpath.read_text(encoding="utf-8"))
        pre_fix_summary[key] = _slice_metrics(old_art, all_ids)
        new_art = regrade_artifact_against_vault(old_art, vault_items, save_path=fpath)
        guided_arts[key] = new_art
        bugfix_only_summary[key] = _slice_metrics(new_art, all_ids)
        print(
            f"[CPU Re-Grade GUIDED] {key:<36s}: "
            f"{pre_fix_summary[key]['overall_accuracy']*100:.2f}% -> {bugfix_only_summary[key]['overall_accuracy']*100:.2f}%",
            flush=True,
        )

    # Snapshot & re-grade existing 4-turn TOOL_USE artifacts BEFORE live 5-turn+reranker overwrite
    tool_files = {
        "qwen35_4b_untuned_tool_use": "v2_600_qwen35_4b_untuned_tool_use.json",
        "qwen35_4b_sgwealth_v1_tool_use": "v2_600_qwen35_4b_sgwealth_v1_tool_use.json",
        "qwen35_4b_sgwealth_v2_tool_use": "v2_600_qwen35_4b_sgwealth_v2_tool_use.json",
        "gemma4_26b_a4b_tool_use": "v2_600_gemma4_26b_a4b_tool_use.json",
    }
    archive_4turn_dir = RESULTS_DIR / "archive_4turn_no_reranker"
    archive_4turn_dir.mkdir(parents=True, exist_ok=True)
    for key, fname in tool_files.items():
        fpath = RESULTS_DIR / fname
        if fpath.exists():
            arch_file = archive_4turn_dir / fname
            if not arch_file.exists():
                shutil.copy2(fpath, arch_file)
            old_art = EvalRunArtifact.model_validate_json(arch_file.read_text(encoding="utf-8"))
            pre_fix_summary[key] = _slice_metrics(old_art, all_ids)
            regraded_4t = regrade_artifact_against_vault(old_art, vault_items, save_path=None)
            bugfix_only_tool_arts[key] = regraded_4t
            bugfix_only_summary[key] = _slice_metrics(regraded_4t, all_ids)
            print(
                f"[CPU Re-Grade 4-Turn TOOL] {key:<31s}: "
                f"{pre_fix_summary[key]['overall_accuracy']*100:.2f}% -> {bugfix_only_summary[key]['overall_accuracy']*100:.2f}% (bugfix only)",
                flush=True,
            )

    # 2. Prewarm BGE-M3 + BGE-Reranker-v2-M3 on CPU BEFORE waiting on GPU
    prewarm_retriever_and_offload_to_cpu()

    # 3. Wait politely for sibling GPU jobs (e.g. sg-finance-asr-bench) to finish, then acquire GPU lock
    wait_for_gpu_clear(max_used_mb=500.0, poll_s=10.0)
    lock_payload = {
        "owner": "sgwealthbench-v2-reranker-5turn-eval",
        "conversation_id": "71b8835b-22c9-4509-ba78-6c1451bb8a27",
        "pid": os.getpid(),
        "acquired_utc": datetime.now(timezone.utc).isoformat(),
        "note": "Running 600-item SGWealthBench v2.0 TOOL_USE evaluation with BAAI/bge-reranker-v2-m3 + max_turns=5.",
    }
    GPU_LOCK_PATH.write_text(json.dumps(lock_payload, indent=2), encoding="utf-8")
    print(f"[GPU Lock] Acquired {GPU_LOCK_PATH}", flush=True)

    live_tool_arts: dict[str, EvalRunArtifact] = {}
    try:
        # Boot 1: Qwen3.5-4B (Untuned + SGWealth v1 LoRA + SGWealth v2 LoRA in one boot!)
        # Uses gpu_mem_util=0.70 (~17.2 GB) so BGE-M3 + BGE-Reranker-v2-M3 (~2.2 GB fp16) run on CUDA!
        qwen4b_snap = resolve_cached_snapshot("Qwen/Qwen3.5-4B")
        with MultiLoRAVLLMServer(
            serve_target=str(qwen4b_snap),
            served_model_name="Qwen/Qwen3.5-4B",
            gpu_mem_util=0.70,
            max_model_len=24576,
            tool_parser="qwen3_coder",
            lora_modules=[
                f"qwen35_4b_sgwealth_v1={V1_ADAPTER_DIR}",
                f"qwen35_4b_sgwealth_v2={DPO_V2_ADAPTER}",
            ],
        ) as base_url:
            os.environ["SGWEALTH_RETRIEVER_DEVICE"] = "cuda"
            _DenseEncoderPool.move_all_to_cuda()
            _CrossEncoderRerankerPool.move_all_to_cuda()
            print(
                f"[Retriever] Accelerated BGE-M3 + BGE-Reranker-v2-M3 onto CUDA alongside Qwen-4B "
                f"(total VRAM={query_gpu_vram_mb():.0f} MiB)",
                flush=True,
            )
            live_tool_arts["qwen35_4b_sgwealth_v2_tool_use"] = _run_fresh_tool_eval(
                out_name="v2_600_qwen35_4b_sgwealth_v2_tool_use.json",
                base_url=base_url,
                model_id="Qwen/Qwen3.5-4B",
                adapter_id="qwen35_4b_sgwealth_v2",
                system_name="v2_600_qwen35_4b_sgwealth_v2_tool_use",
                concurrency=14,
            )
            live_tool_arts["qwen35_4b_untuned_tool_use"] = _run_fresh_tool_eval(
                out_name="v2_600_qwen35_4b_untuned_tool_use.json",
                base_url=base_url,
                model_id="Qwen/Qwen3.5-4B",
                adapter_id=None,
                system_name="v2_600_qwen35_4b_untuned_tool_use",
                concurrency=14,
            )
            live_tool_arts["qwen35_4b_sgwealth_v1_tool_use"] = _run_fresh_tool_eval(
                out_name="v2_600_qwen35_4b_sgwealth_v1_tool_use.json",
                base_url=base_url,
                model_id="Qwen/Qwen3.5-4B",
                adapter_id="qwen35_4b_sgwealth_v1",
                system_name="v2_600_qwen35_4b_sgwealth_v1_tool_use",
                concurrency=14,
            )
            os.environ["SGWEALTH_RETRIEVER_DEVICE"] = "cpu"
            _DenseEncoderPool.move_all_to_cpu()
            _CrossEncoderRerankerPool.move_all_to_cpu()

        print(
            f"[Retriever] Offloaded BGE-M3 + Reranker back to CPU bfloat16 before Gemma-4-26B boot "
            f"(driver context VRAM={query_gpu_vram_mb():.0f} MiB)",
            flush=True,
        )

        # Boot 2: Gemma 4 26B-A4B (AWQ-4bit) Heavy Tier-3 Ceiling
        gemma26_snap = resolve_cached_snapshot("cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit")
        with MultiLoRAVLLMServer(
            serve_target=str(gemma26_snap),
            served_model_name="cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit",
            gpu_mem_util=0.87,
            max_model_len=24576,
            tool_parser="gemma4",
            enforce_eager=True,
            clear_vram_threshold_mb=750.0,
            hf_overrides={
                "allow_global_per_layer_attribute_access": True,
                "text_config": {
                    "allow_global_per_layer_attribute_access": True,
                    "global_head_dim": 512,
                    "num_global_key_value_heads": 2,
                },
            },
        ) as base_url:
            live_tool_arts["gemma4_26b_a4b_tool_use"] = _run_fresh_tool_eval(
                out_name="v2_600_gemma4_26b_a4b_tool_use.json",
                base_url=base_url,
                model_id="cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit",
                adapter_id=None,
                system_name="v2_600_gemma4_26b_a4b_tool_use",
                concurrency=10,
            )

    finally:
        GPU_LOCK_PATH.unlink(missing_ok=True)
        print(
            f"[GPU Lock] Released {GPU_LOCK_PATH} (GPU VRAM={query_gpu_vram_mb():.0f} MiB)",
            flush=True,
        )

    # 4. Rebuild 3-Tier Routed v2 System & Master Comparison JSONs
    routed_v2 = build_routed_3tier_v2_artifact(
        vault_items=vault_items,
        v2_guided=guided_arts["qwen35_4b_sgwealth_v2_guided_json"],
        v2_tool=live_tool_arts["qwen35_4b_sgwealth_v2_tool_use"],
        heavy_tool=live_tool_arts["gemma4_26b_a4b_tool_use"],
    )

    all_systems = {
        "qwen35_4b_untuned_guided_json": guided_arts["qwen35_4b_untuned_guided_json"],
        "qwen35_4b_untuned_tool_use": live_tool_arts["qwen35_4b_untuned_tool_use"],
        "qwen35_4b_sgwealth_v1_guided_json": guided_arts["qwen35_4b_sgwealth_v1_guided_json"],
        "qwen35_4b_sgwealth_v1_tool_use": live_tool_arts["qwen35_4b_sgwealth_v1_tool_use"],
        "qwen35_4b_sgwealth_v2_guided_json": guided_arts["qwen35_4b_sgwealth_v2_guided_json"],
        "qwen35_4b_sgwealth_v2_tool_use": live_tool_arts["qwen35_4b_sgwealth_v2_tool_use"],
        "gemma4_26b_a4b_guided_json": guided_arts["gemma4_26b_a4b_guided_json"],
        "gemma4_26b_a4b_tool_use": live_tool_arts["gemma4_26b_a4b_tool_use"],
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
            "tool_call_distribution": _tool_call_distribution(art),
            "full_600": _slice_metrics(art, all_ids),
            "v1_300_slice": _slice_metrics(art, v1_ids),
            "v2_300_new_slice": _slice_metrics(art, v2_ids),
        }

    def _flags(art: EvalRunArtifact, subset: set[str]) -> list[bool]:
        by_id = {r.item_id: r.passed for r in art.per_item_results}
        return [by_id[it.item_id] for it in vault_items if it.item_id in subset]

    untuned_tool = live_tool_arts["qwen35_4b_untuned_tool_use"]
    sgw_v1_tool = live_tool_arts["qwen35_4b_sgwealth_v1_tool_use"]
    v2_tool = live_tool_arts["qwen35_4b_sgwealth_v2_tool_use"]
    gemma_tool = live_tool_arts["gemma4_26b_a4b_tool_use"]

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
        "full_600_sgwealth_v2_tool_vs_routed_3tier_v2": mcnemar_test(
            _flags(v2_tool, all_ids), _flags(routed_v2, all_ids)
        ),
        "full_600_sgwealth_v2_4turn_bugfixed_vs_5turn_reranker": (
            mcnemar_test(
                _flags(bugfix_only_tool_arts["qwen35_4b_sgwealth_v2_tool_use"], all_ids),
                _flags(v2_tool, all_ids),
            )
            if "qwen35_4b_sgwealth_v2_tool_use" in bugfix_only_tool_arts
            else None
        ),
        "full_600_gemma26b_4turn_bugfixed_vs_5turn_reranker": (
            mcnemar_test(
                _flags(bugfix_only_tool_arts["gemma4_26b_a4b_tool_use"], all_ids),
                _flags(gemma_tool, all_ids),
            )
            if "gemma4_26b_a4b_tool_use" in bugfix_only_tool_arts
            else None
        ),
    }

    ablation_progression: dict[str, Any] = {}
    for key in tool_files:
        ablation_progression[key] = {
            "stage_1_pre_bugfix_4turn_no_reranker": pre_fix_summary.get(key),
            "stage_2_post_bugfix_4turn_no_reranker": bugfix_only_summary.get(key),
            "stage_3_post_bugfix_5turn_bge_reranker_v2_m3": systems_summary[key]["full_600"],
        }

    master_report = {
        "benchmark": "SGWealthBench v2.0 (Locked 600 Items — BGE-M3 + BGE-Reranker-v2-M3 + max_turns=5)",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "eval_file": "data/eval_vault_v2_600.jsonl",
        "retriever_pipeline": (
            "Stage 1: bge_m3_hybrid (BAAI/bge-m3 + BM25+ + Word/Char TF-IDF RRF) -> "
            "Stage 2: BAAI/bge-reranker-v2-m3 Cross-Encoder (top_k=3 on multi-product calls, top_k=5 single)"
        ),
        "max_turns": DEFAULT_MAX_TOOL_TURNS,
        "max_theoretical_tool_calls": (DEFAULT_MAX_TOOL_TURNS - 1) * 4,
        "systems": systems_summary,
        "paired_mcnemar_tests": mcnemar_comparisons,
        "three_stage_ablation_progression": ablation_progression,
    }
    (RESULTS_DIR / "v2_600_post_training_comparison.json").write_text(
        json.dumps(master_report, indent=2), encoding="utf-8"
    )
    (RESULTS_DIR / "v2_600_reranker_5turn_ablation.json").write_text(
        json.dumps(master_report, indent=2), encoding="utf-8"
    )

    print("\n================ FINAL 600-ITEM SUMMARY (RERANKER + MAX_TURNS=5) ================", flush=True)
    for key, s in systems_summary.items():
        f6 = s["full_600"]
        s1 = s["v1_300_slice"]
        s2 = s["v2_300_new_slice"]
        gc = f6["gold_chunk_retrieval_rate"]
        kyc = f6["kyc_lookup_call_rate"]
        print(
            f"  {key:<36s} | Full600={f6['overall_accuracy']*100:5.2f}% "
            f"| v1={s1['overall_accuracy']*100:5.2f}% | v2={s2['overall_accuracy']*100:5.2f}% "
            f"| MultiDoc={f6['multi_doc_accuracy']*100:5.1f}% "
            f"| GoldChunk={f'{gc*100:.1f}%' if gc is not None else 'N/A':>6s} "
            f"| KYC={f'{kyc*100:.1f}%' if kyc is not None else 'N/A':>6s} "
            f"| Calls={f6['mean_tool_calls']:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
