"""Merge Qwen3.5-4B LoRA adapter into a standalone BF16 checkpoint safely.

Preserves all processor, vision, and chat_template metadata from Qwen/Qwen3.5-4B
so vLLM, Transformers, llm-compressor (AWQ), and llama.cpp (GGUF) load cleanly.
"""

from __future__ import annotations

import argparse
import gc
import shutil
import time
from pathlib import Path

import psutil
import torch
from peft import PeftModel
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ADAPTER_DIR = REPO_ROOT / "adapters" / "qwen35_4b_qlora_dpo"


def resolve_cached_snapshot(model_id: str) -> Path:
    slug = "models--" + model_id.replace("/", "--")
    snaps = sorted((Path.home() / ".cache/huggingface/hub" / slug / "snapshots").glob("*"))
    if snaps:
        return snaps[-1]
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=model_id))


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge LoRA adapter into standalone BF16 Qwen3.5-4B")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    base_snap = resolve_cached_snapshot(args.base_model)
    print(f"[Merge] Base snapshot: {base_snap}")
    print(f"[Merge] Adapter dir:   {args.adapter_dir}")
    print(f"[Merge] Host RAM free: {psutil.virtual_memory().available / (1024**3):.2f} GiB")

    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Load on CPU in BF16 (~8.6 GB RAM out of 41 GiB free) to keep GPU free and deterministic
    base_model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(base_snap),
        dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    peft_model = PeftModel.from_pretrained(base_model, str(args.adapter_dir))
    merged = peft_model.merge_and_unload(progressbar=True)

    print(f"[Merge] Saving standalone BF16 safetensors to {args.output_dir} ...")
    merged.save_pretrained(str(args.output_dir), safe_serialization=True, max_shard_size="5GB")

    tokenizer = AutoTokenizer.from_pretrained(str(base_snap))
    tokenizer.save_pretrained(str(args.output_dir))

    # Copy ancillary multimodal / chat template config files from base snapshot
    for fname in [
        "chat_template.jinja",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "LICENSE",
    ]:
        src = base_snap / fname
        if src.exists() and not (args.output_dir / fname).exists():
            shutil.copy2(src, args.output_dir / fname)

    del merged, peft_model, base_model
    gc.collect()
    total_gb = sum(f.stat().st_size for f in args.output_dir.iterdir() if f.is_file()) / (1024**3)
    print(
        f"[Merge] Done in {time.perf_counter() - t0:.1f}s | Size: {total_gb:.2f} GiB | "
        f"Files: {sorted(p.name for p in args.output_dir.iterdir())}"
    )


if __name__ == "__main__":
    main()
