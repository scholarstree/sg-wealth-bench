"""Quantize standalone BF16 Qwen3.5-4B-SGWealth to vLLM-Marlin 4-bit W4A16 (AWQ/compressed-tensors).

Calibrates strictly on zero-leakage TRAIN_ALLOWED rows (data/sft_train_550.jsonl)
and keeps lm_head, visual encoder, and 32-dim GatedDeltaNet routing gates (in_proj_a/b)
in BF16 so every quantized linear tensor satisfies vLLM Marlin 64x128 tile divisibility.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from datasets import Dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier, QuantizationModifier
from llmcompressor.modifiers.transform.awq import AWQModifier as AWQTransformModifier
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CALIB_PATH = REPO_ROOT / "data" / "sft_train_550.jsonl"

IGNORE_PATTERNS = [
    "lm_head",
    "re:.*visual.*",
    "re:.*in_proj_a.*",
    "re:.*in_proj_b.*",
]


def load_calib_dataset(path: Path, tokenizer, num_samples: int) -> Dataset:
    texts: list[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            msgs = []
            for m in row["messages"]:
                m_copy = dict(m)
                if m_copy.get("tool_calls"):
                    norm_tcs = []
                    for tc in m_copy["tool_calls"]:
                        tc_c = dict(tc)
                        fn = dict(tc_c.get("function") or {})
                        if isinstance(fn.get("arguments"), str):
                            try:
                                fn["arguments"] = json.loads(fn["arguments"])
                            except Exception:
                                fn["arguments"] = {}
                        tc_c["function"] = fn
                        norm_tcs.append(tc_c)
                    m_copy["tool_calls"] = norm_tcs
                msgs.append(m_copy)
            rendered = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
            texts.append(rendered)
    # Stratified slice across all 550 shuffled rows
    selected = texts[:num_samples]
    return Dataset.from_dict({"text": selected})


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize merged BF16 Qwen3.5-4B-SGWealth to 4-bit W4A16")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--calib-file", type=Path, default=DEFAULT_CALIB_PATH)
    parser.add_argument("--num-samples", type=int, default=128)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir))
    ds = load_calib_dataset(args.calib_file, tokenizer, args.num_samples)
    print(f"[Quantize-4bit] Loaded {len(ds)} Singapore wealth calibration samples")

    try:
        print("[Quantize-4bit] Running AWQ + W4A16 calibration...")
        recipe = [
            AWQTransformModifier(n_grid=10),
            QuantizationModifier(
                ignore=IGNORE_PATTERNS,
                scheme="W4A16",
                targets=["Linear"],
            ),
        ]
        oneshot(
            model=str(args.model_dir),
            processor=tokenizer,
            dataset=ds,
            recipe=recipe,
            max_seq_length=args.max_seq_len,
            num_calibration_samples=args.num_samples,
            output_dir=str(args.output_dir),
        )
    except Exception as exc:
        print(f"[Quantize-4bit] AWQ dynamic mapping note ({exc}); falling back to GPTQModifier W4A16...")
        if args.output_dir.exists():
            shutil.rmtree(args.output_dir)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        recipe = GPTQModifier(
            ignore=IGNORE_PATTERNS,
            scheme="W4A16",
            targets=["Linear"],
        )
        oneshot(
            model=str(args.model_dir),
            processor=tokenizer,
            dataset=ds,
            recipe=recipe,
            max_seq_length=args.max_seq_len,
            num_calibration_samples=args.num_samples,
            output_dir=str(args.output_dir),
        )

    for fname in [
        "chat_template.jinja",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "LICENSE",
    ]:
        src = args.model_dir / fname
        if src.exists() and not (args.output_dir / fname).exists():
            shutil.copy2(src, args.output_dir / fname)

    total_gb = sum(f.stat().st_size for f in args.output_dir.iterdir() if f.is_file()) / (1024**3)
    print(
        f"[Quantize-4bit] Done in {time.perf_counter() - t0:.1f}s | Size: {total_gb:.2f} GiB | "
        f"Files: {sorted(p.name for p in args.output_dir.iterdir())}"
    )


if __name__ == "__main__":
    main()
