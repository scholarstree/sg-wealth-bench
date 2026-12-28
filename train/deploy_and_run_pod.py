"""Deploy, Train, Evaluate (600-item SGWealthBench v2.0), and Pull Artifacts from One Runpod H100 Pod.

Steps executed remotely over direct SSH on the target Runpod H100 Pod:
  1. Upload `/tmp/fins_v3_core.tar.gz` + track-specific `sft_v3_track{A|B}_*.jsonl` to `/workspace/fins`.
  2. Bootstrap `/workspace/fins/.venv` (reusing preinstalled PyTorch 2.8 + CUDA 12.8 via `--system-site-packages`
     + `transformers>=5.18.0`, `trl>=1.20.0`, `peft>=0.22.0`, `datasets`, `accelerate`, `bitsandbytes`,
     `pydantic`, `scipy`, `psutil`, `openai`, `hf_transfer`) and `/workspace/fins/.venv-vllm` (`vllm==0.21.0`).
  3. Pre-download `Qwen/Qwen3.5-4B`, `BAAI/bge-m3`, and `BAAI/bge-reranker-v2-m3` into `/workspace/hf_cache`.
  4. Run `python -m train.runpod_worker_v3 --track {A|B}` (Stage-1 BF16 r=32 SFT -> Stage-2 Online vLLM G=5
     Rollout + Verifiable-Reward On-Policy DPO -> Stage-3 600-Item vLLM TOOL_USE + GUIDED_JSON Evaluation).
  5. Pull the trained PEFT adapter (`adapters/qwen35_4b_v3_*`) and 600-item JSON results (`evals/results/v3_*`)
     back to the local repository root and verify integrity locally so the caller can immediately `delete-pod`.
"""

from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

from schemas.contracts import EvalRunArtifact

REPO_ROOT = Path(__file__).resolve().parent.parent
SSH_KEY = Path.home() / ".ssh" / "id_ed25519"


def _ssh_cmd(host: str, port: int, remote_script: str) -> None:
    cmd = [
        "ssh",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "ServerAliveInterval=20",
        "-o",
        "ServerAliveCountMax=15",
        "-i",
        str(SSH_KEY),
        "-p",
        str(port),
        f"root@{host}",
        remote_script,
    ]
    subprocess.run(cmd, check=True)


def _scp_to(host: str, port: int, local_path: Path, remote_path: str) -> None:
    cmd = [
        "scp",
        "-o",
        "StrictHostKeyChecking=no",
        "-i",
        str(SSH_KEY),
        "-P",
        str(port),
        str(local_path),
        f"root@{host}:{remote_path}",
    ]
    subprocess.run(cmd, check=True)


def _scp_from_recursive(host: str, port: int, remote_path: str, local_dest: Path) -> None:
    local_dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "scp",
        "-r",
        "-o",
        "StrictHostKeyChecking=no",
        "-i",
        str(SSH_KEY),
        "-P",
        str(port),
        f"root@{host}:{remote_path}",
        str(local_dest),
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", choices=["A", "B"], required=True)
    parser.add_argument("--pod-id", required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--bundle", type=Path, default=Path("/tmp/fins_v3_core.tar.gz"))
    parser.add_argument("--skip-upload", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    track = args.track
    slug = "trackA_selfplay" if track == "A" else "trackB_qwen4distill"
    sft_rel = (
        "train/data/sft_v3_trackA_seed.jsonl"
        if track == "A"
        else "train/data/sft_v3_trackB_qwen4.jsonl"
    )
    local_sft = REPO_ROOT / sft_rel

    # Wait politely if Track B OpenRouter harvester is finishing its final items
    while not local_sft.exists():
        print(f"[Pod {track} | {args.pod_id}] Waiting for {local_sft.name} to finish harvesting...", flush=True)
        time.sleep(5.0)

    if not args.skip_upload:
        print(f"[Pod {track} | {args.pod_id}] 1/5 Ensuring core bundle + {local_sft.name}...", flush=True)
        _ssh_cmd(args.host, args.port, "mkdir -p /workspace/fins /workspace/hf_cache")
        _scp_to(args.host, args.port, args.bundle, "/workspace/fins_v3_core.tar.gz")
        _ssh_cmd(args.host, args.port, "cd /workspace/fins && tar -xzf /workspace/fins_v3_core.tar.gz")
        _scp_to(args.host, args.port, local_sft, f"/workspace/fins/{sft_rel}")

    print(f"[Pod {track} | {args.pod_id}] 2/5 Bootstrapping uv environments (.venv + .venv-vllm) & HF models...", flush=True)
    bootstrap_sh = r"""
set -euo pipefail
export HF_HOME=/workspace/hf_cache
if ! command -v uv >/dev/null 2>&1; then
  pip install -q uv
fi
cd /workspace/fins
if [ ! -x /workspace/fins/.venv/bin/python ]; then
  uv venv --python /usr/bin/python3 /workspace/fins/.venv
  uv pip install --python /workspace/fins/.venv/bin/python \
    "transformers>=5.18.0" "trl>=1.20.0" "peft>=0.22.0" \
    torch torchvision accelerate datasets bitsandbytes pydantic scipy psutil openai pytest huggingface_hub
else
  uv pip install --python /workspace/fins/.venv/bin/python -q pytest torchvision
fi
if [ ! -x /workspace/fins/.venv-vllm/bin/vllm ]; then
  uv venv --python /usr/bin/python3 /workspace/fins/.venv-vllm
  uv pip install --python /workspace/fins/.venv-vllm/bin/python "vllm==0.21.0" "transformers>=5.18.0" hf_transfer
fi
/workspace/fins/.venv/bin/python -c '
from huggingface_hub import snapshot_download
for mid in ["Qwen/Qwen3.5-4B", "BAAI/bge-m3", "BAAI/bge-reranker-v2-m3"]:
    p = snapshot_download(mid)
    print("Cached:", mid, "->", p, flush=True)
'
"""
    _ssh_cmd(args.host, args.port, bootstrap_sh)

    print(f"[Pod {track} | {args.pod_id}] 3/5 Running Stage-1 BF16 SFT -> Stage-2 Online RLVR -> Stage-3 600-Item Eval...", flush=True)
    train_eval_sh = f"""
set -euo pipefail
export HF_HOME=/workspace/hf_cache
export PYTHONUNBUFFERED=1
cd /workspace/fins
/workspace/fins/.venv/bin/python -m train.runpod_worker_v3 \
  --track {track} \
  --python-bin /workspace/fins/.venv/bin/python \
  --vllm-bin /workspace/fins/.venv-vllm/bin/vllm
"""
    _ssh_cmd(args.host, args.port, train_eval_sh)

    print(f"[Pod {track} | {args.pod_id}] 4/5 Pulling trained adapter & 600-item evaluation JSONs...", flush=True)
    local_adapter_dir = REPO_ROOT / "adapters" / f"qwen35_4b_v3_{slug}"
    if local_adapter_dir.exists():
        import shutil
        shutil.rmtree(local_adapter_dir)
    _scp_from_recursive(
        args.host,
        args.port,
        f"/workspace/fins/adapters/qwen35_4b_v3_{slug}",
        REPO_ROOT / "adapters",
    )

    results_dir = REPO_ROOT / "evals" / "results"
    for fname in (
        f"v3_600_runpod_{slug}_tool_use.json",
        f"v3_600_runpod_{slug}_guided_json.json",
        f"v3_runpod_{slug}_done.json",
    ):
        _scp_from_recursive(
            args.host,
            args.port,
            f"/workspace/fins/evals/results/{fname}",
            results_dir / fname,
        )

    # Also pull the on-policy RLVR DPO dataset generated on the Pod for full reproducibility
    _scp_from_recursive(
        args.host,
        args.port,
        f"/workspace/fins/train/data/dpo_v3_{slug}_onpolicy.jsonl",
        REPO_ROOT / "train" / "data" / f"dpo_v3_{slug}_onpolicy.jsonl",
    )

    print(f"[Pod {track} | {args.pod_id}] 5/5 Verifying pulled adapter weights and 600-item eval artifacts...", flush=True)
    st_file = local_adapter_dir / "adapter_model.safetensors"
    assert st_file.exists() and st_file.stat().st_size > 20_000_000, f"Invalid adapter safetensors: {st_file}"
    tool_art = EvalRunArtifact.model_validate_json(
        (results_dir / f"v3_600_runpod_{slug}_tool_use.json").read_text(encoding="utf-8")
    )
    guided_art = EvalRunArtifact.model_validate_json(
        (results_dir / f"v3_600_runpod_{slug}_guided_json.json").read_text(encoding="utf-8")
    )
    assert tool_art.total_items == 600 and guided_art.total_items == 600

    print(
        f"\n[SUCCESS | Track {track} | Pod {args.pod_id}] Completed in {(time.perf_counter() - t0)/60.0:.1f} min!\n"
        f"  - Adapter saved locally : {local_adapter_dir} ({st_file.stat().st_size / 1e6:.1f} MB)\n"
        f"  - 600-Item TOOL_USE     : {tool_art.overall_accuracy * 100:.2f}%\n"
        f"  - 600-Item GUIDED_JSON  : {guided_art.overall_accuracy * 100:.2f}%\n"
        f"  - POD {args.pod_id} IS VERIFIED READY FOR IMMEDIATE TERMINATION!",
        flush=True,
    )


if __name__ == "__main__":
    main()
