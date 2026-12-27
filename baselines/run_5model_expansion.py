"""Automated 5-model expansion benchmark with NVMe cache garbage collection.

Sequentially downloads, evaluates on RTX 3090 via vLLM 0.21.0+cu129, logs
deterministic JSON artifacts into evals/results/, and garbage-collects each
external baseline model's blobs from ~/.cache/huggingface/hub so NVMe disk free
space remains ~40-57 GB throughout:

  1. DianJin/DianJin-R1-7B (MIT, Alibaba Tongyi Financial R1 7B)
  2. TheFinAI/plutus-8B-instruct (Llama-3.1, Linux Foundation / Columbia FinLLM 8B)
  3. google/gemma-4-E4B-it (Apache-2.0, Google Gemma 4 E4B rival small model)
  4. cyankiwi/Qwen3.5-9B-AWQ-4bit (Apache-2.0, 2x-larger current-gen 9B)
  5. deepseek-ai/DeepSeek-R1-Distill-Qwen-7B (MIT, DeepSeek-R1 7B distill)

Compiles unified comparison across all external models into
evals/results/expanded_open_models_comparison.json.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import snapshot_download
from scipy.stats import binomtest

from evals.run_bizfinbench_offline import run_bizfinbench_online_async
from evals.run_eval import query_gpu_vram_mb, run_evaluation_async
from schemas.contracts import EvalRunArtifact

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "evals" / "results"
VLLM_BIN = REPO_ROOT / ".venv-vllm" / "bin" / "vllm"
HF_ROOT = Path.home() / ".cache" / "huggingface"
HF_HUB_CACHE = HF_ROOT / "hub"

# Core project runtime models that MUST NEVER be evicted from HF cache
PROTECTED_MODEL_DIRS = {
    "models--cyankiwi--Qwen3.5-4B-AWQ-4bit",
    "models--Qwen--Qwen3.5-4B",
    "models--cyankiwi--gemma-4-26B-A4B-it-AWQ-4bit",
    "models--BAAI--bge-small-en-v1.5",
}


def gc_orphan_hf_blobs() -> float:
    """Delete only unreferenced blobs in ~/.cache/huggingface/hub/blobs + xet staging."""
    xet_dir = HF_ROOT / "xet"
    if xet_dir.exists():
        shutil.rmtree(xet_dir, ignore_errors=True)

    blobs_dir = HF_HUB_CACHE / "blobs"
    if not blobs_dir.exists():
        return 0.0

    referenced = {
        p.resolve()
        for p in HF_HUB_CACHE.rglob("*")
        if p.is_symlink() and p.exists()
    }
    freed_bytes = 0
    removed_count = 0
    for blob in list(blobs_dir.rglob("*")):
        if blob.is_file() and blob.resolve() not in referenced:
            freed_bytes += blob.stat().st_size
            blob.unlink(missing_ok=True)
            removed_count += 1
    freed_gb = freed_bytes / 1e9
    print(f"[Cache GC] Removed {removed_count} orphan blobs, freed {freed_gb:.2f} GB")
    return freed_gb


def evict_external_model(model_id: str) -> None:
    """Remove an external baseline model snapshot directory and GC its orphan blobs."""
    dir_name = "models--" + model_id.replace("/", "--")
    if dir_name in PROTECTED_MODEL_DIRS:
        return
    target = HF_HUB_CACHE / dir_name
    if target.exists():
        shutil.rmtree(target, ignore_errors=True)
        print(f"[Cache GC] Evicted snapshot dir {dir_name}")
    gc_orphan_hf_blobs()


def resolve_cached_snapshot(model_id: str) -> Path:
    slug = "models--" + model_id.replace("/", "--")
    snaps = sorted((HF_HUB_CACHE / slug / "snapshots").glob("*"))
    if not snaps:
        raise FileNotFoundError(f"Cached snapshot not found for {model_id}")
    return snaps[-1]


def bootstrap_accuracy_ci(flags: list[bool], n_resamples: int = 2000, seed: int = 42) -> dict[str, float]:
    arr = np.asarray(flags, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = arr[idx].mean(axis=1)
    return {
        "mean": float(arr.mean()),
        "ci_low": round(float(np.percentile(means, 2.5)), 6),
        "ci_high": round(float(np.percentile(means, 97.5)), 6),
    }


def mcnemar_exact_test(a_flags: list[bool], b_flags: list[bool]) -> dict[str, Any]:
    b01 = sum(1 for a, b in zip(a_flags, b_flags) if (not a) and b)
    b10 = sum(1 for a, b in zip(a_flags, b_flags) if a and (not b))
    n_disc = b01 + b10
    pval = float(binomtest(min(b01, b10), n=n_disc, p=0.5).pvalue) if n_disc > 0 else 1.0
    return {
        "external_fail_tuned4b_pass": b01,
        "external_pass_tuned4b_fail": b10,
        "net_gain_items_for_tuned4b": b01 - b10,
        "net_gain_pct_for_tuned4b": round((b01 - b10) / max(1, len(a_flags)), 6),
        "exact_p_value": pval,
    }


class ManagedVLLMServer:
    """Single-GPU vLLM server context manager with guaranteed process-group teardown."""

    def __init__(
        self,
        *,
        model_id: str,
        snapshot_dir: Path,
        gpu_mem_util: float,
        max_model_len: int,
        tool_parser: str | None,
        language_model_only: bool = False,
        hf_overrides: dict[str, Any] | None = None,
        port: int = 8000,
    ) -> None:
        self.model_id = model_id
        self.snapshot_dir = snapshot_dir
        self.gpu_mem_util = gpu_mem_util
        self.max_model_len = max_model_len
        self.tool_parser = tool_parser
        self.language_model_only = language_model_only
        self.hf_overrides = hf_overrides
        self.port = port
        self.proc: subprocess.Popen[str] | None = None
        self.log_handle: Any = None

    def __enter__(self) -> str:
        cmd = [
            str(VLLM_BIN),
            "serve",
            str(self.snapshot_dir),
            "--served-model-name",
            self.model_id,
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
        if self.tool_parser:
            cmd.extend(["--enable-auto-tool-choice", "--tool-call-parser", self.tool_parser])
        if self.hf_overrides:
            cmd.extend(["--hf-overrides", json.dumps(self.hf_overrides)])

        env = os.environ.copy()
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        log_path = Path(f"/tmp/vllm_{self.model_id.replace('/', '_')}.log")
        self.log_handle = log_path.open("w", encoding="utf-8")
        print(f"[vLLM] Booting {self.model_id} (parser={self.tool_parser}, util={self.gpu_mem_util})...")
        self.proc = subprocess.Popen(
            cmd,
            stdout=self.log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            start_new_session=True,
        )
        health_url = f"http://127.0.0.1:{self.port}/health"
        deadline = time.time() + 270.0
        while time.time() < deadline:
            if self.proc.poll() is not None:
                self.log_handle.flush()
                tail = log_path.read_text(encoding="utf-8", errors="ignore")[-3500:]
                raise RuntimeError(f"vLLM exited early for {self.model_id}:\n{tail}")
            try:
                with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                    if resp.status == 200:
                        print(f"[vLLM] {self.model_id} healthy (VRAM={query_gpu_vram_mb():.0f} MiB)")
                        return f"http://127.0.0.1:{self.port}/v1"
            except Exception:
                time.sleep(2.0)
        raise TimeoutError(f"Timed out waiting for vLLM {self.model_id}.")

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
        for _ in range(20):
            if query_gpu_vram_mb() < 150.0:
                break
            time.sleep(1.0)
        print(f"[vLLM] Teardown complete for {self.model_id} (VRAM={query_gpu_vram_mb():.0f} MiB)")


EXPANSION_SPECS: list[dict[str, Any]] = [
    {
        "model_id": "DianJin/DianJin-R1-7B",
        "slug": "dianjin_r1_7b",
        "category": "Published Finance Fine-Tune (Tongyi R1 7B)",
        "license": "MIT",
        "gpu_mem_util": 0.88,
        "concurrency": 6,
        "max_model_len": 32768,
        "max_tokens": 2048,
        "tool_parser": "hermes",
        "language_model_only": False,
        "hf_overrides": None,
    },
    {
        "model_id": "TheFinAI/plutus-8B-instruct",
        "slug": "thefinai_plutus_8b",
        "category": "Published Finance Fine-Tune (Open-FinLLM Llama-3.1 8B)",
        "license": "Llama-3.1",
        "gpu_mem_util": 0.92,
        "concurrency": 10,
        "max_model_len": 24576,
        "max_tokens": 1024,
        "tool_parser": "llama3_json",
        "language_model_only": False,
        "hf_overrides": None,
    },
    {
        "model_id": "google/gemma-4-E4B-it",
        "slug": "gemma4_e4b_it",
        "category": "Recent Popular 4B General Model (Google Gemma 4 E4B)",
        "license": "Apache-2.0",
        "gpu_mem_util": 0.90,
        "concurrency": 10,
        "max_model_len": 24576,
        "max_tokens": 1024,
        "tool_parser": "gemma4",
        "language_model_only": True,
        "hf_overrides": {
            "allow_global_per_layer_attribute_access": True,
            "text_config": {
                "allow_global_per_layer_attribute_access": True,
                "global_head_dim": 512,
            },
        },
    },
    {
        "model_id": "cyankiwi/Qwen3.5-9B-AWQ-4bit",
        "slug": "qwen35_9b_awq",
        "category": "Recent Popular 9B General Model (2x-Larger Qwen 3.5 9B)",
        "license": "Apache-2.0",
        "gpu_mem_util": 0.88,
        "concurrency": 12,
        "max_model_len": 32768,
        "max_tokens": 1024,
        "tool_parser": "qwen3_coder",
        "language_model_only": True,
        "hf_overrides": None,
    },
    {
        "model_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "slug": "deepseek_r1_distill_7b",
        "category": "Recent Popular Reasoning Model (DeepSeek-R1 Distill 7B)",
        "license": "MIT",
        "gpu_mem_util": 0.91,
        "concurrency": 8,
        "max_model_len": 28672,
        "max_tokens": 2048,
        "tool_parser": None,  # R1-Distill chat template omits tool-call macros
        "language_model_only": False,
        "hf_overrides": None,
    },
]


async def run_one_expansion_model(spec: dict[str, Any]) -> None:
    slug = spec["slug"]
    model_id = spec["model_id"]
    has_tools = spec["tool_parser"] is not None

    zs_path = RESULTS_DIR / f"ext_{slug}_zero_shot.json"
    gj_path = RESULTS_DIR / f"ext_{slug}_guided_json.json"
    gt_path = RESULTS_DIR / f"ext_{slug}_guided_and_tools.json"
    bz_path = RESULTS_DIR / f"bizfinbench_offline_ext_{slug}.json"

    required_paths = [zs_path, gj_path, bz_path] + ([gt_path] if has_tools else [])
    if all(p.exists() for p in required_paths):
        print(f"[Skip] All artifacts already exist for {model_id}")
        return

    gc_orphan_hf_blobs()
    print(f"[Download] Pulling {model_id}...")
    snap_str = snapshot_download(model_id)
    snap_dir = Path(snap_str)

    try:
        with ManagedVLLMServer(
            model_id=model_id,
            snapshot_dir=snap_dir,
            gpu_mem_util=spec["gpu_mem_util"],
            max_model_len=spec["max_model_len"],
            tool_parser=spec["tool_parser"],
            language_model_only=spec["language_model_only"],
            hf_overrides=spec["hf_overrides"],
        ) as base_url:
            strategies: list[tuple[str, Path]] = [
                ("ZERO_SHOT", zs_path),
                ("FEW_SHOT_GUIDED_JSON", gj_path),
            ]
            if has_tools:
                strategies.append(("TOOL_USE", gt_path))

            for strat, out_p in strategies:
                if out_p.exists():
                    art = EvalRunArtifact.model_validate_json(out_p.read_text(encoding="utf-8"))
                    print(f"  [{slug} | {strat}] (cached) overall={art.overall_accuracy*100:.2f}%")
                    continue
                art, _ = await run_evaluation_async(
                    base_url=base_url,
                    model_id=model_id,
                    system_name=f"ext_{slug}_{strat.lower()}",
                    strategy=strat,  # type: ignore[arg-type]
                    concurrency=spec["concurrency"],
                    temperature=0.0,
                    max_tokens=spec["max_tokens"],
                    output_path=out_p,
                )
                print(
                    f"  [{slug} | {strat}] overall={art.overall_accuracy*100:.2f}% | "
                    f"CRM={art.mas_crm_accuracy*100:.2f}% | TQA1={art.table_qa_tol_1pct_accuracy*100:.2f}% | "
                    f"Traps={art.abstention_trap_accuracy*100:.2f}% | MultiDoc={art.multi_doc_accuracy*100:.2f}%"
                )

            if not bz_path.exists():
                biz_rep, _ = await run_bizfinbench_online_async(
                    base_url=base_url,
                    model_id=model_id,
                    system_name=f"ext_{slug}_bizfinbench",
                    concurrency=spec["concurrency"],
                    temperature=0.0,
                    max_tokens=spec["max_tokens"],
                    output_path=bz_path,
                )
                print(f"  [{slug} | BizFinBench.v2] overall={biz_rep['overall_accuracy']*100:.2f}%")
    finally:
        # Evict finished external model snapshot + orphan blobs so NVMe keeps ~55 GB free
        if all(p.exists() for p in required_paths):
            evict_external_model(model_id)


def compile_master_external_report() -> Path:
    tuned_guided = EvalRunArtifact.model_validate_json(
        (RESULTS_DIR / "tuned_small_guided_json.json").read_text(encoding="utf-8")
    )
    tuned_map = {r.item_id: r.passed for r in tuned_guided.per_item_results}

    all_registry = [
        ("SUFE-AIFLM-Lab/Fin-R1", "legacy_sufe_fin_r1_7b", "Published Finance Fine-Tune (SUFE R1 7B)", "External Research"),
    ] + [
        (s["model_id"], f"ext_{s['slug']}", s["category"], s["license"])
        for s in EXPANSION_SPECS
    ]

    entries: list[dict[str, Any]] = []
    for model_id, prefix, cat, lic in all_registry:
        zs_p = RESULTS_DIR / f"{prefix}_zero_shot.json"
        gj_p = RESULTS_DIR / f"{prefix}_guided_json.json"
        gt_p = RESULTS_DIR / f"{prefix}_guided_and_tools.json"
        slug_only = prefix.replace("legacy_", "").replace("ext_", "")
        bz_p = (
            RESULTS_DIR / f"bizfinbench_offline_{prefix}.json"
            if (RESULTS_DIR / f"bizfinbench_offline_{prefix}.json").exists()
            else RESULTS_DIR / f"bizfinbench_offline_ext_{slug_only}.json"
        )
        if not (zs_p.exists() and gj_p.exists() and bz_p.exists()):
            continue

        zs = EvalRunArtifact.model_validate_json(zs_p.read_text(encoding="utf-8"))
        gj = EvalRunArtifact.model_validate_json(gj_p.read_text(encoding="utf-8"))
        gt = EvalRunArtifact.model_validate_json(gt_p.read_text(encoding="utf-8")) if gt_p.exists() else None
        biz = json.loads(bz_p.read_text(encoding="utf-8"))

        # Pick best overall artifact between Guided JSON and Guided+Tools for fair ceiling comparison
        best = gt if (gt is not None and gt.overall_accuracy >= gj.overall_accuracy) else gj
        best_strategy = "GUIDED_PLUS_TOOLS" if best is gt else "FEW_SHOT_GUIDED_JSON"
        ci = bootstrap_accuracy_ci([r.passed for r in best.per_item_results])
        mcnemar = mcnemar_exact_test(
            [r.passed for r in best.per_item_results],
            [tuned_map[r.item_id] for r in best.per_item_results],
        )

        entries.append(
            {
                "model_id": model_id,
                "category": cat,
                "license": lic,
                "best_strategy": best_strategy,
                "zero_shot_overall": zs.overall_accuracy,
                "guided_json_overall": gj.overall_accuracy,
                "guided_plus_tools_overall": gt.overall_accuracy if gt is not None else None,
                "best_overall": best.overall_accuracy,
                "best_ci95": [ci["ci_low"], ci["ci_high"]],
                "mas_crm_accuracy": best.mas_crm_accuracy,
                "json_schema_valid_rate": best.json_schema_valid_rate,
                "table_qa_exact_0pct": best.table_qa_exact_0pct_accuracy,
                "table_qa_tol_1pct": best.table_qa_tol_1pct_accuracy,
                "abstention_trap_accuracy": best.abstention_trap_accuracy,
                "multi_doc_accuracy": best.multi_doc_accuracy,
                "p50_ttft_ms": best.p50_ttft_ms,
                "mean_tok_per_s": best.mean_tok_per_s,
                "peak_vram_mb": best.peak_vram_mb,
                "bizfinbench_v2_overall": biz["overall_accuracy"],
                "bizfinbench_v2_numeric_1pct": biz["numeric_tol_1pct_accuracy"],
                "mcnemar_vs_our_tuned_qwen35_4b": mcnemar,
            }
        )

    out_path = RESULTS_DIR / "expanded_open_models_comparison.json"
    out_path.write_text(
        json.dumps(
            {
                "benchmark": "sg-wealth-bench",
                "total_external_models_evaluated": len(entries),
                "our_tuned_qwen35_4b_guided_overall": tuned_guided.overall_accuracy,
                "models": entries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved master external comparison ({len(entries)} models) -> {out_path}")
    return out_path


async def main_async(selected_slugs: set[str] | None = None) -> int:
    gc_orphan_hf_blobs()
    specs = [s for s in EXPANSION_SPECS if not selected_slugs or s["slug"] in selected_slugs]
    for sp in specs:
        await run_one_expansion_model(sp)
    compile_master_external_report()
    return 0


if __name__ == "__main__":
    slugs = {x.strip() for x in sys.argv[1].split(",") if x.strip()} if len(sys.argv) > 1 else None
    raise SystemExit(asyncio.run(main_async(slugs)))
