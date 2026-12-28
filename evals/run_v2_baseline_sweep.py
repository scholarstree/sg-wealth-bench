"""SGWealthBench v2.0 (600-item) Pre-Training GPU Baseline Evaluation Sweep.

Evaluates 3 local open-weight models across 2 strategies (`FEW_SHOT_GUIDED_JSON`
oracle-context upper-bound vs. `TOOL_USE` 4-tool Hybrid `BAAI/bge-m3` RAG + CRM KYC)
on `data/eval_vault_v2_600.jsonl` (`300` v1.0 items + `300` new v2.0 items):

  1. Untuned `Qwen/Qwen3.5-4B` (Frozen Base 4B)
  2. `Qwen3.5-4B-SGWealth (v1.0)` (`Qwen/Qwen3.5-4B` + `./adapters/qwen35_4b_qlora_dpo`)
  3. `Gemma 4 26B-A4B` (`cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit`, Local Tier-3 Ceiling)

GPU Coexistence Hygiene:
  - Places `/tmp/rtx3090_gpu_owner.lock` while active and removes it unconditionally on exit.
  - Precomputes `BAAI/bge-m3` corpus vectors (`2,566` product + `296` rule chunks) on CUDA
    before `vLLM` boots, then moves the query encoder to CPU (`0 MiB` runner VRAM) so `vLLM`
    has exclusive ownership of the RTX 3090 (24 GB).
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest

from evals.retriever import _CrossEncoderRerankerPool, _DenseEncoderPool
from evals.run_eval import (
    StrategyLiteral,
    _get_v2_retriever,
    _print_summary,
    load_eval_vault,
    query_gpu_vram_mb,
    run_evaluation_async,
)
from schemas.contracts import EvalRunArtifact

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_V2_PATH = REPO_ROOT / "data" / "eval_vault_v2_600.jsonl"
RESULTS_DIR = REPO_ROOT / "evals" / "results"
ADAPTER_DIR = REPO_ROOT / "adapters" / "qwen35_4b_qlora_dpo"
VLLM_BIN = REPO_ROOT / ".venv-vllm" / "bin" / "vllm"
HF_HUB_CACHE = Path.home() / ".cache" / "huggingface" / "hub"
GPU_LOCK_PATH = Path("/tmp/rtx3090_gpu_owner.lock")


def resolve_cached_snapshot(model_id: str) -> Path:
    slug = "models--" + model_id.replace("/", "--")
    snaps = sorted((HF_HUB_CACHE / slug / "snapshots").glob("*"))
    if not snaps:
        raise FileNotFoundError(f"Cached snapshot not found for {model_id}")
    return snaps[-1]


def bootstrap_ci(flags: list[bool], seed: int = 42) -> list[float]:
    if not flags:
        return [0.0, 0.0]
    arr = np.asarray(flags, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(2000, len(arr)))
    means = arr[idx].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 6), round(float(np.percentile(means, 97.5)), 6)]


def mcnemar_test(a_flags: list[bool], b_flags: list[bool]) -> dict[str, Any]:
    b01 = sum(1 for a, b in zip(a_flags, b_flags) if (not a) and b)
    b10 = sum(1 for a, b in zip(a_flags, b_flags) if a and (not b))
    n_disc = b01 + b10
    pval = float(binomtest(min(b01, b10), n=n_disc, p=0.5).pvalue) if n_disc > 0 else 1.0
    return {
        "a_fail_b_pass": b01,
        "a_pass_b_fail": b10,
        "net_gain_b_items": b01 - b10,
        "net_gain_b_pct": round((b01 - b10) / max(1, len(a_flags)), 6),
        "exact_p_value": pval,
    }


class ManagedVLLMServer:
    """Single-GPU vLLM server context manager with guaranteed process-group teardown."""

    def __init__(
        self,
        *,
        serve_target: str,
        served_model_name: str,
        gpu_mem_util: float,
        max_model_len: int,
        tool_parser: str | None,
        language_model_only: bool = True,
        hf_overrides: dict[str, Any] | None = None,
        lora_module: str | None = None,
        enforce_eager: bool = False,
        port: int = 8000,
    ) -> None:
        self.serve_target = serve_target
        self.served_model_name = served_model_name
        self.gpu_mem_util = gpu_mem_util
        self.max_model_len = max_model_len
        self.tool_parser = tool_parser
        self.language_model_only = language_model_only
        self.hf_overrides = hf_overrides
        self.lora_module = lora_module
        self.enforce_eager = enforce_eager
        self.port = port
        self.proc: subprocess.Popen[str] | None = None
        self.log_handle: Any = None

    def __enter__(self) -> str:
        wait_for_gpu_clear(max_used_mb=500.0, poll_s=8.0)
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
        ]
        if self.language_model_only:
            cmd.append("--language-model-only")
        if self.enforce_eager:
            cmd.append("--enforce-eager")
        if self.tool_parser:
            cmd.extend(["--enable-auto-tool-choice", "--tool-call-parser", self.tool_parser])
        if self.hf_overrides:
            cmd.extend(["--hf-overrides", json.dumps(self.hf_overrides)])
        if self.lora_module:
            cmd.extend(["--enable-lora", "--max-lora-rank", "16", "--lora-modules", self.lora_module])

        env = os.environ.copy()
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")

        log_path = Path(f"/tmp/vllm_v2_{self.served_model_name.replace('/', '_')}.log")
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
            if query_gpu_vram_mb() < 200.0:
                break
            time.sleep(1.0)
        print(f"[vLLM] Teardown complete (VRAM={query_gpu_vram_mb():.0f} MiB)", flush=True)


def wait_for_gpu_clear(max_used_mb: float = 500.0, poll_s: float = 10.0) -> None:
    """Politely wait if another local GPU job (e.g. ASR baseline) is currently active."""
    logged_wait = False
    while True:
        used = query_gpu_vram_mb()
        if used <= max_used_mb:
            if logged_wait:
                print(f"[GPU Queue] RTX 3090 is now clear ({used:.0f} MiB used). Proceeding!", flush=True)
            return
        if not logged_wait:
            print(
                f"[GPU Queue] Detected another active GPU process using {used:.0f} MiB "
                f"(>{max_used_mb:.0f} MiB). Waiting politely for it to finish before booting vLLM...",
                flush=True,
            )
            logged_wait = True
        time.sleep(poll_s)


def prewarm_retriever_and_offload_to_cpu() -> None:
    """Precompute `bge_m3` dense matrices (from .npy cache if present) and keep query encoder + reranker on CPU."""
    t0 = time.perf_counter()
    ret = _get_v2_retriever()
    # If .npy caches already exist on disk, force CPU immediately so we open zero CUDA context (0 MiB VRAM!)
    has_caches = len(list((REPO_ROOT / "data" / "parsed_docling").glob(".dense_cache_bge_m3_*.npy"))) >= 2
    if has_caches:
        os.environ["SGWEALTH_RETRIEVER_DEVICE"] = "cpu"
    ret.product_index._ensure_dense_matrix("bge_m3")
    ret.rules_index._ensure_dense_matrix("bge_m3")
    os.environ["SGWEALTH_RETRIEVER_DEVICE"] = "cpu"
    _DenseEncoderPool.move_all_to_cpu()
    _CrossEncoderRerankerPool.move_all_to_cpu()
    # Warm 1 CPU query on product + rules so both BGE-M3 encoder and BGE-Reranker-v2-M3 are hot on CPU
    ret.search_product_sheets(["Astrea 8 Class A-1 4.35%"], product_name="Astrea 8", top_k=2)
    ret.search_mas_rules(["Accredited Investor S$1M primary residence cap"], top_k=2)
    _DenseEncoderPool.move_all_to_cpu()
    _CrossEncoderRerankerPool.move_all_to_cpu()
    print(
        f"[Retriever] Prewarmed 2,566 product + 296 rule bge-m3 vectors + bge-reranker-v2-m3 "
        f"on CPU in {time.perf_counter() - t0:.2f}s (GPU VRAM now {query_gpu_vram_mb():.0f} MiB)",
        flush=True,
    )


def _run_or_load(
    *,
    out_name: str,
    base_url: str,
    model_id: str,
    adapter_id: str | None,
    system_name: str,
    strategy: StrategyLiteral,
    concurrency: int,
    max_tokens: int = 1024,
) -> EvalRunArtifact:
    out_path = RESULTS_DIR / out_name
    if out_path.exists():
        print(f"[Resume] Found existing {out_path.name}, loading...", flush=True)
        return EvalRunArtifact.model_validate_json(out_path.read_text(encoding="utf-8"))

    print(f"\n>>> Running {system_name} ({strategy}) on 600 items...", flush=True)
    t0 = time.perf_counter()
    art, saved = asyncio.run(
        run_evaluation_async(
            eval_path=EVAL_V2_PATH,
            base_url=base_url,
            model_id=model_id,
            adapter_id=adapter_id,
            system_name=system_name,
            strategy=strategy,
            concurrency=concurrency,
            temperature=0.0,
            max_tokens=max_tokens,
            output_path=out_path,
        )
    )
    print(f"[Done] {system_name} finished in {time.perf_counter() - t0:.1f}s", flush=True)
    _print_summary(art, saved)
    return art


def _slice_metrics(
    art: EvalRunArtifact, id_set: set[str]
) -> dict[str, Any]:
    rows = [r for r in art.per_item_results if r.item_id in id_set]
    if not rows:
        return {}
    crm = [r for r in rows if r.category == "MAS_CRM_COMPLIANCE"]
    tqa = [r for r in rows if r.category == "TABLE_QA_ANSWERABLE"]
    trap = [r for r in rows if r.category == "TABLE_QA_ABSTENTION_TRAP"]
    mdoc = [r for r in rows if r.category == "MULTI_DOC_SYNTHESIS"]

    ret_rows = [r for r in rows if r.gold_chunk_retrieved is not None]
    kyc_rows = [r for r in rows if r.kyc_lookup_called is not None]
    failed_ret_rows = [r for r in ret_rows if not r.passed]
    rag_miss_among_failures = (
        round(sum(1 for r in failed_ret_rows if not r.gold_chunk_retrieved) / len(failed_ret_rows), 6)
        if failed_ret_rows
        else 0.0
    )
    reasoning_fail_despite_gold_chunk = (
        round(sum(1 for r in failed_ret_rows if r.gold_chunk_retrieved) / len(failed_ret_rows), 6)
        if failed_ret_rows
        else 0.0
    )

    flags = [r.passed for r in rows]
    return {
        "n_items": len(rows),
        "overall_accuracy": round(sum(flags) / len(rows), 6),
        "ci95": bootstrap_ci(flags),
        "mas_crm_accuracy": round(sum(r.passed for r in crm) / max(1, len(crm)), 6),
        "json_valid_rate": round(sum(r.schema_valid for r in crm) / max(1, len(crm)), 6),
        "table_qa_exact_0pct": round(sum(bool(r.exact_0pct_pass) for r in tqa) / max(1, len(tqa)), 6),
        "table_qa_tol_1pct": round(sum(bool(r.tol_1pct_pass) for r in tqa) / max(1, len(tqa)), 6),
        "abstention_trap_accuracy": round(sum(bool(r.abstention_pass) for r in trap) / max(1, len(trap)), 6),
        "multi_doc_accuracy": round(sum(r.passed for r in mdoc) / max(1, len(mdoc)), 6),
        "mean_tool_calls": round(float(np.mean([r.tool_calls_count for r in rows])), 3),
        "gold_chunk_retrieval_rate": (
            round(sum(bool(r.gold_chunk_retrieved) for r in ret_rows) / len(ret_rows), 6)
            if ret_rows
            else None
        ),
        "kyc_lookup_call_rate": (
            round(sum(bool(r.kyc_lookup_called) for r in kyc_rows) / len(kyc_rows), 6)
            if kyc_rows
            else None
        ),
        "failure_attribution": {
            "total_tool_tracked_failures": len(failed_ret_rows),
            "rag_or_tool_miss_share": rag_miss_among_failures,
            "post_retrieval_reasoning_error_share": reasoning_fail_despite_gold_chunk,
        },
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    vault_items = load_eval_vault(EVAL_V2_PATH)
    all_ids = {it.item_id for it in vault_items}
    v1_ids = {it.item_id for it in vault_items if it.benchmark_version == "1.0"}
    v2_ids = {it.item_id for it in vault_items if it.benchmark_version == "2.0"}

    lock_payload = {
        "owner": "sgwealthbench-v2",
        "conversation_id": "71b8835b-22c9-4509-ba78-6c1451bb8a27",
        "pid": os.getpid(),
        "acquired_utc": datetime.now(timezone.utc).isoformat(),
        "note": "Running 600-item SGWealthBench v2.0 vLLM evaluation sweep on RTX 3090.",
    }
    GPU_LOCK_PATH.write_text(json.dumps(lock_payload, indent=2), encoding="utf-8")
    print(f"[GPU Lock] Acquired {GPU_LOCK_PATH}", flush=True)

    artifacts: dict[str, EvalRunArtifact] = {}
    try:
        wait_for_gpu_clear(max_used_mb=500.0, poll_s=8.0)
        prewarm_retriever_and_offload_to_cpu()

        # ------------------------------------------------------------------
        # Boot 1: Qwen/Qwen3.5-4B Base + Qwen3.5-4B-SGWealth (v1 LoRA)
        # ------------------------------------------------------------------
        qwen_runs_needed = any(
            not (RESULTS_DIR / fname).exists()
            for fname in (
                "v2_600_qwen35_4b_untuned_guided_json.json",
                "v2_600_qwen35_4b_untuned_tool_use.json",
                "v2_600_qwen35_4b_sgwealth_v1_guided_json.json",
                "v2_600_qwen35_4b_sgwealth_v1_tool_use.json",
            )
        )
        if qwen_runs_needed:
            qwen4b_snap = resolve_cached_snapshot("Qwen/Qwen3.5-4B")
            with ManagedVLLMServer(
                serve_target=str(qwen4b_snap),
                served_model_name="Qwen/Qwen3.5-4B",
                gpu_mem_util=0.80,
                max_model_len=24576,
                tool_parser="qwen3_coder",
                language_model_only=True,
                lora_module=f"qwen35_4b_sgwealth_v1={ADAPTER_DIR}",
            ) as base_url:
                artifacts["qwen35_4b_untuned_guided_json"] = _run_or_load(
                    out_name="v2_600_qwen35_4b_untuned_guided_json.json",
                    base_url=base_url,
                    model_id="Qwen/Qwen3.5-4B",
                    adapter_id=None,
                    system_name="v2_600_qwen35_4b_untuned_guided_json",
                    strategy="FEW_SHOT_GUIDED_JSON",
                    concurrency=16,
                )
                artifacts["qwen35_4b_untuned_tool_use"] = _run_or_load(
                    out_name="v2_600_qwen35_4b_untuned_tool_use.json",
                    base_url=base_url,
                    model_id="Qwen/Qwen3.5-4B",
                    adapter_id=None,
                    system_name="v2_600_qwen35_4b_untuned_tool_use",
                    strategy="TOOL_USE",
                    concurrency=14,
                )
                artifacts["qwen35_4b_sgwealth_v1_guided_json"] = _run_or_load(
                    out_name="v2_600_qwen35_4b_sgwealth_v1_guided_json.json",
                    base_url=base_url,
                    model_id="Qwen/Qwen3.5-4B",
                    adapter_id="qwen35_4b_sgwealth_v1",
                    system_name="v2_600_qwen35_4b_sgwealth_v1_guided_json",
                    strategy="FEW_SHOT_GUIDED_JSON",
                    concurrency=16,
                )
                artifacts["qwen35_4b_sgwealth_v1_tool_use"] = _run_or_load(
                    out_name="v2_600_qwen35_4b_sgwealth_v1_tool_use.json",
                    base_url=base_url,
                    model_id="Qwen/Qwen3.5-4B",
                    adapter_id="qwen35_4b_sgwealth_v1",
                    system_name="v2_600_qwen35_4b_sgwealth_v1_tool_use",
                    strategy="TOOL_USE",
                    concurrency=14,
                )
        else:
            for key, fname in (
                ("qwen35_4b_untuned_guided_json", "v2_600_qwen35_4b_untuned_guided_json.json"),
                ("qwen35_4b_untuned_tool_use", "v2_600_qwen35_4b_untuned_tool_use.json"),
                ("qwen35_4b_sgwealth_v1_guided_json", "v2_600_qwen35_4b_sgwealth_v1_guided_json.json"),
                ("qwen35_4b_sgwealth_v1_tool_use", "v2_600_qwen35_4b_sgwealth_v1_tool_use.json"),
            ):
                artifacts[key] = EvalRunArtifact.model_validate_json(
                    (RESULTS_DIR / fname).read_text(encoding="utf-8")
                )

        # ------------------------------------------------------------------
        # Boot 2: Heavy Tier-3 Local Ceiling Gemma 4 26B-A4B (AWQ-4bit)
        # ------------------------------------------------------------------
        gemma_runs_needed = any(
            not (RESULTS_DIR / fname).exists()
            for fname in (
                "v2_600_gemma4_26b_a4b_guided_json.json",
                "v2_600_gemma4_26b_a4b_tool_use.json",
            )
        )
        if gemma_runs_needed:
            gemma26_snap = resolve_cached_snapshot("cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit")
            with ManagedVLLMServer(
                serve_target=str(gemma26_snap),
                served_model_name="cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit",
                gpu_mem_util=0.90,
                max_model_len=24576,
                tool_parser="gemma4",
                language_model_only=True,
                enforce_eager=True,
                hf_overrides={
                    "allow_global_per_layer_attribute_access": True,
                    "text_config": {
                        "allow_global_per_layer_attribute_access": True,
                        "global_head_dim": 512,
                        "num_global_key_value_heads": 2,
                    },
                },
            ) as base_url:
                artifacts["gemma4_26b_a4b_guided_json"] = _run_or_load(
                    out_name="v2_600_gemma4_26b_a4b_guided_json.json",
                    base_url=base_url,
                    model_id="cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit",
                    adapter_id=None,
                    system_name="v2_600_gemma4_26b_a4b_guided_json",
                    strategy="FEW_SHOT_GUIDED_JSON",
                    concurrency=12,
                )
                artifacts["gemma4_26b_a4b_tool_use"] = _run_or_load(
                    out_name="v2_600_gemma4_26b_a4b_tool_use.json",
                    base_url=base_url,
                    model_id="cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit",
                    adapter_id=None,
                    system_name="v2_600_gemma4_26b_a4b_tool_use",
                    strategy="TOOL_USE",
                    concurrency=10,
                )
        else:
            for key, fname in (
                ("gemma4_26b_a4b_guided_json", "v2_600_gemma4_26b_a4b_guided_json.json"),
                ("gemma4_26b_a4b_tool_use", "v2_600_gemma4_26b_a4b_tool_use.json"),
            ):
                artifacts[key] = EvalRunArtifact.model_validate_json(
                    (RESULTS_DIR / fname).read_text(encoding="utf-8")
                )

    finally:
        GPU_LOCK_PATH.unlink(missing_ok=True)
        print(
            f"[GPU Lock] Released {GPU_LOCK_PATH} (GPU VRAM={query_gpu_vram_mb():.0f} MiB)",
            flush=True,
        )

    # Compile comprehensive paired comparison & v1-vs-v2 diagnostic summary
    systems_summary: dict[str, Any] = {}
    for key, art in artifacts.items():
        systems_summary[key] = {
            "model_id": art.model_id,
            "adapter_id": art.adapter_id,
            "strategy": art.strategy,
            "mean_ttft_ms": art.mean_ttft_ms,
            "mean_tok_per_s": art.mean_tok_per_s,
            "peak_vram_mb": art.peak_vram_mb,
            "full_600": _slice_metrics(art, all_ids),
            "v1_300_slice": _slice_metrics(art, v1_ids),
            "v2_300_new_slice": _slice_metrics(art, v2_ids),
        }

    def _flags_for(key: str, subset: set[str]) -> list[bool]:
        by_id = {r.item_id: r.passed for r in artifacts[key].per_item_results}
        return [by_id[it.item_id] for it in vault_items if it.item_id in subset]

    paired_tests = {
        "full_600_untuned4b_tool_vs_gemma26b_tool": mcnemar_test(
            _flags_for("qwen35_4b_untuned_tool_use", all_ids),
            _flags_for("gemma4_26b_a4b_tool_use", all_ids),
        ),
        "full_600_untuned4b_guided_vs_sgwealth_v1_guided": mcnemar_test(
            _flags_for("qwen35_4b_untuned_guided_json", all_ids),
            _flags_for("qwen35_4b_sgwealth_v1_guided_json", all_ids),
        ),
        "v2_300_sgwealth_v1_guided_vs_sgwealth_v1_tool_drop": mcnemar_test(
            _flags_for("qwen35_4b_sgwealth_v1_tool_use", v2_ids),
            _flags_for("qwen35_4b_sgwealth_v1_guided_json", v2_ids),
        ),
    }

    report = {
        "benchmark": "SGWealthBench v2.0 (Locked 600 Items + Offline BGE-M3 Hybrid RAG & KYC Harness)",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "eval_file": "data/eval_vault_v2_600.jsonl",
        "retriever_backend": "bge_m3_hybrid (BAAI/bge-m3 + BM25+ + Word/Char TF-IDF RRF)",
        "systems": systems_summary,
        "paired_mcnemar_tests": paired_tests,
    }
    comp_path = RESULTS_DIR / "v2_600_baseline_comparison.json"
    comp_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Saved Master Comparison] {comp_path}", flush=True)
    for key, s in systems_summary.items():
        f6 = s["full_600"]
        s1 = s["v1_300_slice"]
        s2 = s["v2_300_new_slice"]
        print(
            f"  {key:<38s} | Full600={f6['overall_accuracy']*100:5.2f}% "
            f"| v1={s1['overall_accuracy']*100:5.2f}% | v2_new={s2['overall_accuracy']*100:5.2f}% "
            f"| GoldChunk={str(round(f6['gold_chunk_retrieval_rate']*100, 1)) + '%' if f6['gold_chunk_retrieval_rate'] is not None else 'N/A':>6s} "
            f"| KYC={str(round(f6['kyc_lookup_call_rate']*100, 1)) + '%' if f6['kyc_lookup_call_rate'] is not None else 'N/A':>6s}"
        )


if __name__ == "__main__":
    main()
