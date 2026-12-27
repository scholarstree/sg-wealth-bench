"""Black-box post-training vLLM multi-LoRA evaluation harness.

Launches vLLM serving Qwen/Qwen3.5-4B with the aligned QLoRA+DPO adapter
(qwen35_4b_aligned -> adapters/qwen35_4b_qlora_dpo), verifies clean LoRA attachment,
runs the three mandated post-training evaluations via black-box CLI execution:
  1. tuned_small_guided_json.json (FEW_SHOT_GUIDED_JSON)
  2. row4_tuned_small_guided_and_tools.json (TOOL_USE, Ablation Row 4)
  3. bizfinbench_offline_tuned_small.json (Offline BizFinBench.v2)
and guarantees complete vLLM process-group teardown in a finally: block.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
VLLM_BIN = REPO_ROOT / ".venv-vllm" / "bin" / "vllm"
PYTHON_BIN = REPO_ROOT / ".venv" / "bin" / "python"
ADAPTER_DIR = REPO_ROOT / "adapters" / "qwen35_4b_qlora_dpo"
RESULTS_DIR = REPO_ROOT / "evals" / "results"

PORT = 8000
BASE_URL = f"http://127.0.0.1:{PORT}/v1"
BASE_MODEL = "Qwen/Qwen3.5-4B"
LORA_NAME = "qwen35_4b_aligned"


def _get_gpu_vram_mib() -> float:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return float(out.splitlines()[0].strip())


def _wait_for_vllm(proc: subprocess.Popen, timeout_sec: int = 300) -> list[str]:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{BASE_URL}/models", timeout=3) as resp:
                if resp.status == 200:
                    payload = json.loads(resp.read().decode("utf-8"))
                    models = [m["id"] for m in payload.get("data", [])]
                    if LORA_NAME in models:
                        return models
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"Timed out after {timeout_sec}s waiting for vLLM at {BASE_URL}/models")


def _smoke_test_lora() -> None:
    req_body = json.dumps(
        {
            "model": LORA_NAME,
            "messages": [
                {"role": "system", "content": "Answer concisely."},
                {"role": "user", "content": "Convert 1.25 percentage points into basis points (1% = 100 bps)."},
            ],
            "temperature": 0.0,
            "max_tokens": 64,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        data=req_body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        reply = body["choices"][0]["message"]["content"]
        print(f"[vLLM Smoke Check] LoRA '{LORA_NAME}' responded cleanly: {reply!r}")


def _run_cli(cmd: list[str], label: str) -> None:
    print(f"\n[Eval Runner] === Starting {label} ===")
    print("[Eval Runner] CMD:", " ".join(cmd))
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
    print(f"[Eval Runner] === Completed {label} in {time.perf_counter() - t0:.1f}s ===")


def _print_top_level_summary(path: Path) -> None:
    """Print ONLY aggregate summary scalars (strictly excluding per_item_results)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    summary = {k: v for k, v in data.items() if k != "per_item_results" and not isinstance(v, list)}
    print(f"\n[Aggregate Summary] {path.name}:")
    print(json.dumps(summary, indent=2))


def main() -> None:
    assert ADAPTER_DIR.exists(), f"Missing trained DPO adapter at {ADAPTER_DIR}"
    pre_vram = _get_gpu_vram_mib()
    print(f"[Eval Runner] Pre-launch GPU VRAM: {pre_vram:.1f} MiB")
    assert pre_vram < 500, f"Expected clean GPU (<500 MiB) before launching vLLM, saw {pre_vram} MiB"

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    vllm_log_path = ADAPTER_DIR / "vllm_eval_server.log"

    vllm_cmd = [
        str(VLLM_BIN),
        "serve",
        BASE_MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "--language-model-only",
        "--enable-lora",
        "--max-lora-rank",
        "16",
        "--lora-modules",
        f"{LORA_NAME}={ADAPTER_DIR}",
        "--max-model-len",
        "32768",
        "--gpu-memory-utilization",
        "0.72",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen3_coder",
    ]

    env = os.environ.copy()
    env.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")

    print("[Eval Runner] Launching vLLM:", " ".join(vllm_cmd))
    log_fh = vllm_log_path.open("w", encoding="utf-8")
    vllm_proc = subprocess.Popen(
        vllm_cmd,
        cwd=str(REPO_ROOT),
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        env=env,
        preexec_fn=os.setsid,
    )

    try:
        served_models = _wait_for_vllm(vllm_proc, timeout_sec=360)
        print(f"[Eval Runner] vLLM ready! Served models: {served_models} | GPU VRAM: {_get_gpu_vram_mib():.1f} MiB")
        _smoke_test_lora()

        out_guided = RESULTS_DIR / "tuned_small_guided_json.json"
        out_row4 = RESULTS_DIR / "row4_tuned_small_guided_and_tools.json"
        out_bizfin = RESULTS_DIR / "bizfinbench_offline_tuned_small.json"

        # 1. FEW_SHOT_GUIDED_JSON
        _run_cli(
            [
                str(PYTHON_BIN),
                "-m",
                "evals.run_eval",
                "--base-url",
                BASE_URL,
                "--model-id",
                BASE_MODEL,
                "--adapter-id",
                LORA_NAME,
                "--concurrency",
                "12",
                "--strategy",
                "FEW_SHOT_GUIDED_JSON",
                "--system-name",
                "tuned_qwen35_4b_qlora_dpo_guided_json",
                "--output",
                str(out_guided),
            ],
            label="FEW_SHOT_GUIDED_JSON (Tuned Qwen3.5-4B QLoRA+DPO)",
        )
        _print_top_level_summary(out_guided)

        # 2. Ablation Row 4: TOOL_USE
        _run_cli(
            [
                str(PYTHON_BIN),
                "-m",
                "evals.run_eval",
                "--base-url",
                BASE_URL,
                "--model-id",
                BASE_MODEL,
                "--adapter-id",
                LORA_NAME,
                "--concurrency",
                "12",
                "--strategy",
                "TOOL_USE",
                "--ablation-row",
                "4",
                "--system-name",
                "ablation_row4_tuned_qwen35_4b_qlora_dpo_tools",
                "--output",
                str(out_row4),
            ],
            label="Ablation Row 4 TOOL_USE (Tuned Qwen3.5-4B QLoRA+DPO + Tools)",
        )
        _print_top_level_summary(out_row4)

        # 3. Offline BizFinBench.v2
        _run_cli(
            [
                str(PYTHON_BIN),
                "-m",
                "evals.run_bizfinbench_offline",
                "--base-url",
                BASE_URL,
                "--model-id",
                LORA_NAME,
                "--system-name",
                "tuned_qwen35_4b_qlora_dpo_bizfinbench",
                "--concurrency",
                "12",
                "--output",
                str(out_bizfin),
            ],
            label="Offline BizFinBench.v2 (Tuned Qwen3.5-4B QLoRA+DPO)",
        )
        _print_top_level_summary(out_bizfin)

    finally:
        print("\n[Eval Runner] Shutting down vLLM server cleanly...")
        if vllm_proc.poll() is None:
            try:
                os.killpg(os.getpgid(vllm_proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            for _ in range(30):
                if vllm_proc.poll() is not None:
                    break
                time.sleep(1.0)
            if vllm_proc.poll() is None:
                try:
                    os.killpg(os.getpgid(vllm_proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                vllm_proc.wait(timeout=10)
        log_fh.close()
        time.sleep(3.0)
        post_vram = _get_gpu_vram_mib()
        print(f"[Eval Runner] Post-shutdown GPU VRAM: {post_vram:.1f} MiB")


if __name__ == "__main__":
    main()
