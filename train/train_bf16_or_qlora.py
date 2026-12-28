"""Native BF16 (for 48GB-80GB Runpod GPUs) or 4-bit QLoRA SFT & On-Policy DPO Trainer for Qwen3.5-4B v3.

Automatically uses unquantized `torch.bfloat16` base weights when GPU VRAM >= 42 GB
(eliminating 4-bit NF4 dequantization overhead and running ~3x faster on L40S / A100 / H100),
while keeping LoRA target_modules strictly restricted to `SUPPORTED_TEXT_LORA_MODULES` so the
resulting PEFT adapter loads directly in `vllm serve --language-model-only --enable-lora`
on both Runpod AND a local 24 GB RTX 3090.
"""

from __future__ import annotations

import importlib.util

_ORIG_FIND_SPEC = importlib.util.find_spec


def _safe_find_spec(name: str, *args, **kwargs):
    if name == "torchao" or name.startswith("torchao."):
        return None
    return _ORIG_FIND_SPEC(name, *args, **kwargs)


importlib.util.find_spec = _safe_find_spec

import argparse
import gc
import json
import math
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict
from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration
from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

from train.train_dpo import _load_dpo_dataset
from train.train_qlora_sft import SUPPORTED_TEXT_LORA_MODULES, _load_sft_dataset


def _load_base_qwen35_4b(model_id: str, force_qlora: bool = False):
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    use_bf16_base = (vram_gb >= 42.0) and (not force_qlora)
    print(
        f"[Base Loader] GPU={torch.cuda.get_device_name(0)} ({vram_gb:.1f} GiB) -> "
        f"mode={'NATIVE_BF16' if use_bf16_base else 'QLORA_4BIT_NF4'}",
        flush=True,
    )
    q_cfg = (
        None
        if use_bf16_base
        else BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    )
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_id,
        quantization_config=q_cfg,
        dtype=torch.bfloat16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    for p in model.parameters():
        p.requires_grad = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return model, use_bf16_base


def run_sft(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = _load_sft_dataset(args.train_file, tokenizer)
    val_ds = _load_sft_dataset(args.val_file, tokenizer)
    print(f"[v3 SFT] Unrolled assistant turns: train={len(train_ds)}, val={len(val_ds)}", flush=True)

    model, use_bf16 = _load_base_qwen35_4b(args.model_id, force_qlora=args.force_qlora)
    peft_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=SUPPORTED_TEXT_LORA_MODULES,
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

    for k in get_peft_model_state_dict(model).keys():
        assert not any(bad in k for bad in ("visual", "embed_tokens", "lm_head")), k

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    bs = args.batch_size if args.batch_size > 0 else (4 if vram_gb >= 75.0 else (2 if use_bf16 else 1))
    ga = args.grad_accum if args.grad_accum > 0 else (2 if vram_gb >= 75.0 else (4 if use_bf16 else 8))
    steps_per_ep = math.ceil(len(train_ds) / (bs * ga))
    tot_steps = int(math.ceil(steps_per_ep * args.epochs))
    warmup = max(2, int(round(0.05 * tot_steps)))

    tmp_dir = args.output_dir / "_tmp_sft"
    cfg = SFTConfig(
        output_dir=str(tmp_dir),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup,
        bf16=True,
        fp16=False,
        per_device_train_batch_size=bs,
        per_device_eval_batch_size=bs,
        gradient_accumulation_steps=ga,
        max_length=args.max_length,
        completion_only_loss=True,
        packing=False,
        dataset_num_proc=1,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch_fused" if use_bf16 else "paged_adamw_8bit",
        weight_decay=0.01,
        max_grad_norm=1.0,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="no",
        report_to="none",
        seed=42,
    )
    trainer = SFTTrainer(
        model=model,
        args=cfg,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
    )
    res = trainer.train()
    fin_eval = trainer.evaluate()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    shutil.rmtree(tmp_dir, ignore_errors=True)

    metrics = {
        "stage": "v3_sft",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "native_bf16_base": use_bf16,
        "gpu_name": torch.cuda.get_device_name(0),
        "train_rows": len(train_ds),
        "epochs": args.epochs,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "train_loss": round(float(res.training_loss), 5),
        "final_val_loss": round(float(fin_eval.get("eval_loss", 0.0)), 5),
        "duration_sec": round(time.perf_counter() - t0, 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
    }
    (args.output_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[v3 SFT Done] {json.dumps(metrics)}", flush=True)
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()


def run_dpo(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dpo_ds = _load_dpo_dataset(args.dpo_file, tokenizer)
    print(f"[v3 RLVR/DPO] Loaded {len(dpo_ds)} on-policy + retention preference pairs", flush=True)

    base_model, use_bf16 = _load_base_qwen35_4b(args.model_id, force_qlora=args.force_qlora)
    model = PeftModel.from_pretrained(base_model, str(args.sft_adapter_dir), is_trainable=True)
    model.print_trainable_parameters()

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    bs = 2 if vram_gb >= 75.0 else 1
    ga = 4 if vram_gb >= 75.0 else 8
    tot_steps = max(1, int(math.ceil(math.ceil(len(dpo_ds) / (bs * ga)) * args.epochs)))
    warmup = max(2, int(round(0.05 * tot_steps)))

    tmp_dir = args.output_dir / "_tmp_dpo"
    cfg = DPOConfig(
        output_dir=str(tmp_dir),
        num_train_epochs=args.epochs,
        beta=args.beta,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup,
        bf16=True,
        fp16=False,
        per_device_train_batch_size=bs,
        gradient_accumulation_steps=ga,
        max_length=args.max_length,
        dataset_num_proc=1,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch_fused" if use_bf16 else "paged_adamw_8bit",
        max_grad_norm=1.0,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        seed=42,
    )
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=cfg,
        train_dataset=dpo_ds,
        processing_class=tokenizer,
    )
    res = trainer.train()

    model.set_adapter("default")
    if "ref" in model.peft_config:
        model.delete_adapter("ref")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    shutil.rmtree(tmp_dir, ignore_errors=True)

    metrics = {
        "stage": "v3_onpolicy_rlvr_dpo",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "native_bf16_base": use_bf16,
        "gpu_name": torch.cuda.get_device_name(0),
        "dpo_pairs": len(dpo_ds),
        "epochs": args.epochs,
        "beta": args.beta,
        "train_loss": round(float(res.training_loss), 5),
        "duration_sec": round(time.perf_counter() - t0, 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
    }
    (args.output_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[v3 RLVR/DPO Done] {json.dumps(metrics)}", flush=True)
    del trainer, model, base_model
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)

    p_sft = sub.add_parser("sft")
    p_sft.add_argument("--model-id", default="Qwen/Qwen3.5-4B")
    p_sft.add_argument("--train-file", type=Path, required=True)
    p_sft.add_argument("--val-file", type=Path, required=True)
    p_sft.add_argument("--output-dir", type=Path, required=True)
    p_sft.add_argument("--epochs", type=float, default=1.2)
    p_sft.add_argument("--lr", type=float, default=1.5e-4)
    p_sft.add_argument("--batch-size", type=int, default=0)
    p_sft.add_argument("--grad-accum", type=int, default=0)
    p_sft.add_argument("--max-length", type=int, default=6656)
    p_sft.add_argument("--lora-r", type=int, default=32)
    p_sft.add_argument("--lora-alpha", type=int, default=64)
    p_sft.add_argument("--force-qlora", action="store_true")

    p_dpo = sub.add_parser("dpo")
    p_dpo.add_argument("--model-id", default="Qwen/Qwen3.5-4B")
    p_dpo.add_argument("--sft-adapter-dir", type=Path, required=True)
    p_dpo.add_argument("--dpo-file", type=Path, required=True)
    p_dpo.add_argument("--output-dir", type=Path, required=True)
    p_dpo.add_argument("--epochs", type=float, default=1.0)
    p_dpo.add_argument("--beta", type=float, default=0.12)
    p_dpo.add_argument("--lr", type=float, default=6e-6)
    p_dpo.add_argument("--max-length", type=int, default=6656)
    p_dpo.add_argument("--force-qlora", action="store_true")

    args = parser.parse_args()
    if args.mode == "sft":
        run_sft(args)
    else:
        run_dpo(args)


if __name__ == "__main__":
    main()
