"""Stage 1 System-RAM-Safe 4-bit NF4 QLoRA SFT for Qwen/Qwen3.5-4B.

Safety & vLLM multi-LoRA guarantees:
  1. Single-process data pipeline: dataset_num_proc=1, dataloader_num_workers=0,
     dataloader_pin_memory=False, low_cpu_mem_usage=True.
  2. Strict non-thinking chat formatting: apply_chat_template(..., enable_thinking=False).
  3. LoRA target_modules restricted strictly to text linear projections
     (q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj) — zero visual tower,
     embed_tokens, or lm_head adapters so `vllm serve --language-model-only --enable-lora`
     attaches cleanly with zero quantization drift.
  4. Saves lightweight PEFT adapter + training_metrics.json to adapters/qwen35_4b_qlora_sft
     without ever calling merge_and_unload() in CPU RAM.
"""

from __future__ import annotations

import importlib.util

# Guard against incompatible torchao vs torch 2.6 import inside transformers quantizer auto-registry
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
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration
from trl import SFTConfig, SFTTrainer

from schemas.contracts import SFTTrainingRow

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN_PATH = REPO_ROOT / "data" / "sft_train_550.jsonl"
DEFAULT_VAL_PATH = REPO_ROOT / "train" / "data" / "sft_val_50.jsonl"
DEFAULT_OUT_DIR = REPO_ROOT / "adapters" / "qwen35_4b_qlora_sft"

SUPPORTED_TEXT_LORA_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def _get_peak_rss_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                kb = float(line.split()[1])
                return round(kb / 1024.0, 2)
    except Exception:
        pass
    return round(psutil.Process().memory_info().rss / (1024.0 * 1024.0), 2)


def _get_system_used_ram_gib() -> float:
    vm = psutil.virtual_memory()
    return round((vm.total - vm.available) / (1024.0 ** 3), 2)


def _normalize_tool_call_args_in_messages(messages: list[dict]) -> list[dict]:
    """Ensure `tool_calls[*].function.arguments` is a dict mapping for Qwen3.5 Jinja `| items`."""
    normed: list[dict] = []
    for m in messages:
        tcs = m.get("tool_calls")
        if not tcs:
            normed.append(m)
            continue
        m_copy = dict(m)
        new_tcs = []
        for tc in tcs:
            tc_copy = dict(tc)
            fn = dict(tc_copy.get("function") or {})
            raw_args = fn.get("arguments")
            if isinstance(raw_args, str):
                try:
                    parsed = json.loads(raw_args)
                    fn["arguments"] = parsed if isinstance(parsed, dict) else {}
                except Exception:
                    fn["arguments"] = {}
            elif not isinstance(raw_args, dict):
                fn["arguments"] = {}
            tc_copy["function"] = fn
            new_tcs.append(tc_copy)
        m_copy["tool_calls"] = new_tcs
        normed.append(m_copy)
    return normed


def _load_sft_dataset(path: Path, tokenizer) -> Dataset:
    records: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = SFTTrainingRow.model_validate_json(line)
            assert len(row.messages) >= 2 and row.messages[-1]["role"] == "assistant"
            clean_msgs = _normalize_tool_call_args_in_messages(row.messages)
            active_tools = row.tools if row.tools else None
            for idx, msg in enumerate(clean_msgs):
                if msg.get("role") != "assistant":
                    continue
                prompt_str = tokenizer.apply_chat_template(
                    clean_msgs[:idx],
                    tools=active_tools,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                full_str = tokenizer.apply_chat_template(
                    clean_msgs[: idx + 1],
                    tools=active_tools,
                    tokenize=False,
                    add_generation_prompt=False,
                    enable_thinking=False,
                )
                assert full_str.startswith(prompt_str), (
                    f"Chat template prefix mismatch on {row.row_id} turn {idx}"
                )
                completion_str = full_str[len(prompt_str) :].rstrip("\n")
                if tokenizer.eos_token and not completion_str.endswith(tokenizer.eos_token):
                    completion_str = completion_str + tokenizer.eos_token
                records.append({"prompt": prompt_str, "completion": completion_str})
    return Dataset.from_list(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 QLoRA SFT for Qwen/Qwen3.5-4B")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--val-file", type=Path, default=DEFAULT_VAL_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=2560)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--max-steps", type=int, default=-1, help="Set >0 for micro-check")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required for QLoRA SFT"
    torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()

    print(
        f"[SFT] Starting QLoRA SFT | model={args.model_id} | host_used_ram={_get_system_used_ram_gib()} GiB"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = _load_sft_dataset(args.train_file, tokenizer)
    val_ds = _load_sft_dataset(args.val_file, tokenizer)
    print(f"[SFT] Loaded datasets: train={len(train_ds)} rows, val={len(val_ds)} rows")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        dtype=torch.bfloat16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False

    # Freeze base parameters WITHOUT upcasting huge BF16 embed_tokens/lm_head to FP32 (saves >6 GB VRAM!)
    for param in model.parameters():
        param.requires_grad = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=SUPPORTED_TEXT_LORA_MODULES,
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # Verify zero visual / embedding / lm_head keys in PEFT state dict
    adapter_keys = list(get_peft_model_state_dict(model).keys())
    assert adapter_keys, "No LoRA parameters were attached!"
    forbidden_substrings = ("visual", "embed_tokens", "lm_head")
    for k in adapter_keys:
        for bad in forbidden_substrings:
            assert bad not in k, f"vLLM-incompatible LoRA module detected: {k}"

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())

    steps_per_epoch = math.ceil(len(train_ds) / (args.batch_size * args.grad_accum))
    est_total_steps = args.max_steps if args.max_steps > 0 else int(math.ceil(steps_per_epoch * args.epochs))
    warmup_steps = max(1, int(round(0.05 * est_total_steps)))

    ckpt_tmp_dir = args.output_dir / "_trainer_tmp"
    sft_args = SFTConfig(
        output_dir=str(ckpt_tmp_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        bf16=True,
        fp16=False,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_length=args.max_length,
        completion_only_loss=True,
        packing=False,
        dataset_num_proc=1,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        weight_decay=0.01,
        max_grad_norm=1.0,
        logging_steps=1 if args.max_steps > 0 else 5,
        eval_strategy="no" if args.max_steps > 0 else "epoch",
        save_strategy="no",
        report_to="none",
        seed=42,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
    )

    initial_val_loss = None
    if args.max_steps <= 0:
        init_eval = trainer.evaluate()
        initial_val_loss = round(float(init_eval["eval_loss"]), 4)
        print(f"[SFT] Pre-training val_loss={initial_val_loss}")

    train_result = trainer.train()
    final_eval = trainer.evaluate()
    final_val_loss = round(float(final_eval["eval_loss"]), 4)

    step_losses = [
        float(entry["loss"])
        for entry in trainer.state.log_history
        if "loss" in entry
    ]
    initial_train_loss = round(step_losses[0], 4) if step_losses else round(float(train_result.training_loss), 4)
    final_train_loss = round(step_losses[-1], 4) if step_losses else round(float(train_result.training_loss), 4)
    mean_train_loss = round(float(train_result.training_loss), 4)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    duration_sec = round(time.perf_counter() - t_start, 2)
    peak_vram_allocated_mb = round(torch.cuda.max_memory_allocated(0) / (1024.0 * 1024.0), 2)
    peak_vram_reserved_mb = round(torch.cuda.max_memory_reserved(0) / (1024.0 * 1024.0), 2)
    peak_process_rss_mb = _get_peak_rss_mb()
    system_used_ram_gib = _get_system_used_ram_gib()

    metrics = {
        "stage": "qlora_sft",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": args.model_id,
        "adapter_dir": str(args.output_dir),
        "train_rows": len(train_ds),
        "val_rows": len(val_ds),
        "epochs": args.epochs if args.max_steps <= 0 else None,
        "total_steps": trainer.state.global_step,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "warmup_steps": warmup_steps,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "max_length": args.max_length,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "lora_target_modules": SUPPORTED_TEXT_LORA_MODULES,
        "trainable_params": trainable_params,
        "all_params": all_params,
        "initial_train_loss": initial_train_loss,
        "final_train_loss": final_train_loss,
        "mean_train_loss": mean_train_loss,
        "initial_val_loss": initial_val_loss,
        "final_val_loss": final_val_loss,
        "training_duration_sec": duration_sec,
        "peak_gpu_vram_mb": peak_vram_allocated_mb,
        "peak_gpu_vram_reserved_mb": peak_vram_reserved_mb,
        "peak_host_ram_mb": peak_process_rss_mb,
        "system_used_ram_gib": system_used_ram_gib,
        "log_history": trainer.state.log_history,
    }

    metrics_path = args.output_dir / "training_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[SFT] Saved adapter & metrics -> {metrics_path}")
    print(
        f"[SFT] Summary: init_loss={initial_train_loss} -> final_loss={final_train_loss} | "
        f"val_loss={initial_val_loss} -> {final_val_loss} | duration={duration_sec}s | "
        f"peak_vram={peak_vram_allocated_mb} MiB | peak_rss={peak_process_rss_mb} MiB | sys_ram={system_used_ram_gib} GiB"
    )

    # Explicit cleanup before exit
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
