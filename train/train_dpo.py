"""Stage 2 System-RAM-Safe 4-bit NF4 DPO Alignment for Qwen/Qwen3.5-4B.

Runs as a SEPARATE Python process after train_qlora_sft.py exits so 100% of host RAM
and GPU VRAM from Stage 1 are reclaimed by the OS first.

Key memory & vLLM guarantees:
  1. Loads Qwen/Qwen3.5-4B once in 4-bit NF4 (low_cpu_mem_usage=True), attaches the
     Stage 1 LoRA adapter (adapters/qwen35_4b_qlora_sft, is_trainable=True), and passes
     ref_model=None to TRL DPOTrainer (zero duplicate base model in RAM or VRAM!).
  2. Formats prompts strictly with enable_thinking=False matching vLLM inference.
  3. Single-process data pipeline: dataset_num_proc=1, dataloader_num_workers=0,
     dataloader_pin_memory=False.
  4. Removes TRL's internal 'ref' adapter copy prior to save_pretrained() so
     adapters/qwen35_4b_qlora_dpo contains a single clean vLLM-compatible LoRA adapter.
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
from peft import PeftModel, get_peft_model_state_dict
from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration
from trl import DPOConfig, DPOTrainer

from schemas.contracts import DPOPreferenceRow
from train.synthesize_dataset import MAS_CRM_SYSTEM_PROMPT, QA_SYSTEM_PROMPT
from train.train_qlora_sft import _normalize_tool_call_args_in_messages

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DPO_PATH = REPO_ROOT / "data" / "dpo_pairs_250.jsonl"
DEFAULT_SFT_ADAPTER_DIR = REPO_ROOT / "adapters" / "qwen35_4b_qlora_sft"
DEFAULT_OUT_DIR = REPO_ROOT / "adapters" / "qwen35_4b_qlora_dpo"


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


def _load_dpo_dataset(path: Path, tokenizer) -> Dataset:
    records: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            pair = DPOPreferenceRow.model_validate_json(line)
            if pair.messages_prefix:
                active_tools = pair.tools if pair.tools else None
                clean_prefix = _normalize_tool_call_args_in_messages(pair.messages_prefix)
                prompt_str = tokenizer.apply_chat_template(
                    clean_prefix,
                    tools=active_tools,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            else:
                sys_prompt = (
                    MAS_CRM_SYSTEM_PROMPT
                    if pair.task_type == "MAS_CRM_TONE_AND_RED_FLAGS"
                    else QA_SYSTEM_PROMPT
                )
                prompt_str = tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": pair.prompt},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            chosen_str = pair.chosen
            rejected_str = pair.rejected
            if tokenizer.eos_token:
                if not chosen_str.endswith(tokenizer.eos_token):
                    chosen_str = chosen_str + tokenizer.eos_token
                if not rejected_str.endswith(tokenizer.eos_token):
                    rejected_str = rejected_str + tokenizer.eos_token
            records.append(
                {
                    "prompt": prompt_str,
                    "chosen": chosen_str,
                    "rejected": rejected_str,
                }
            )
    return Dataset.from_list(records)


def _mean_metric(log_history: list[dict], key: str) -> float | None:
    vals = [float(entry[key]) for entry in log_history if key in entry]
    if not vals:
        return None
    return round(sum(vals) / len(vals), 4)


def _last_metric(log_history: list[dict], key: str) -> float | None:
    vals = [float(entry[key]) for entry in log_history if key in entry]
    if not vals:
        return None
    return round(vals[-1], 4)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 QLoRA DPO for Qwen/Qwen3.5-4B")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--sft-adapter-dir", type=Path, default=DEFAULT_SFT_ADAPTER_DIR)
    parser.add_argument("--dpo-file", type=Path, default=DEFAULT_DPO_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-steps", type=int, default=-1, help="Set >0 for micro-check")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required for QLoRA DPO"
    assert args.sft_adapter_dir.exists(), f"Missing Stage 1 SFT adapter at {args.sft_adapter_dir}"
    torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()

    print(
        f"[DPO] Starting QLoRA DPO | model={args.model_id} | sft_adapter={args.sft_adapter_dir} | "
        f"host_used_ram={_get_system_used_ram_gib()} GiB"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dpo_ds = _load_dpo_dataset(args.dpo_file, tokenizer)
    print(f"[DPO] Loaded DPO preference dataset: {len(dpo_ds)} pairs")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    base_model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        dtype=torch.bfloat16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    base_model.config.use_cache = False
    if hasattr(base_model.config, "text_config"):
        base_model.config.text_config.use_cache = False

    for param in base_model.parameters():
        param.requires_grad = False
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()

    model = PeftModel.from_pretrained(
        base_model,
        str(args.sft_adapter_dir),
        is_trainable=True,
    )
    model.print_trainable_parameters()

    steps_per_epoch = math.ceil(len(dpo_ds) / (args.batch_size * args.grad_accum))
    est_total_steps = args.max_steps if args.max_steps > 0 else int(math.ceil(steps_per_epoch * args.epochs))
    warmup_steps = max(1, int(round(0.05 * est_total_steps)))

    ckpt_tmp_dir = args.output_dir / "_trainer_tmp"
    dpo_args = DPOConfig(
        output_dir=str(ckpt_tmp_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        beta=args.beta,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        bf16=True,
        fp16=False,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_length=args.max_length,
        dataset_num_proc=1,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        max_grad_norm=1.0,
        logging_steps=1 if args.max_steps > 0 else 4,
        save_strategy="no",
        report_to="none",
        seed=42,
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_args,
        train_dataset=dpo_ds,
        processing_class=tokenizer,
    )

    train_result = trainer.train()

    # Remove TRL's temporary frozen 'ref' adapter before saving so output_dir is a pure single-LoRA folder
    model.set_adapter("default")
    if "ref" in model.peft_config:
        model.delete_adapter("ref")

    # Verify vLLM LoRA layer compatibility before saving
    adapter_keys = list(get_peft_model_state_dict(model, adapter_name="default").keys())
    assert adapter_keys, "Empty DPO LoRA state dict!"
    for k in adapter_keys:
        for bad in ("visual", "embed_tokens", "lm_head"):
            assert bad not in k, f"vLLM-incompatible LoRA module detected: {k}"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    # Remove any accidental nested ref directory if created
    ref_subdir = args.output_dir / "ref"
    if ref_subdir.exists() and ref_subdir.is_dir():
        for child in ref_subdir.iterdir():
            child.unlink()
        ref_subdir.rmdir()

    log_hist = trainer.state.log_history
    step_losses = [float(e["loss"]) for e in log_hist if "loss" in e]
    initial_dpo_loss = round(step_losses[0], 4) if step_losses else round(float(train_result.training_loss), 4)
    final_dpo_loss = round(step_losses[-1], 4) if step_losses else round(float(train_result.training_loss), 4)
    mean_dpo_loss = round(float(train_result.training_loss), 4)

    duration_sec = round(time.perf_counter() - t_start, 2)
    peak_vram_allocated_mb = round(torch.cuda.max_memory_allocated(0) / (1024.0 * 1024.0), 2)
    peak_vram_reserved_mb = round(torch.cuda.max_memory_reserved(0) / (1024.0 * 1024.0), 2)
    peak_process_rss_mb = _get_peak_rss_mb()
    system_used_ram_gib = _get_system_used_ram_gib()

    metrics = {
        "stage": "qlora_dpo",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": args.model_id,
        "init_sft_adapter_dir": str(args.sft_adapter_dir),
        "adapter_dir": str(args.output_dir),
        "dpo_pairs": len(dpo_ds),
        "epochs": args.epochs if args.max_steps <= 0 else None,
        "total_steps": trainer.state.global_step,
        "beta": args.beta,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "warmup_steps": warmup_steps,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "max_length": args.max_length,
        "ref_model": None,
        "initial_dpo_loss": initial_dpo_loss,
        "final_dpo_loss": final_dpo_loss,
        "mean_dpo_loss": mean_dpo_loss,
        "mean_rewards_chosen": _mean_metric(log_hist, "rewards/chosen"),
        "mean_rewards_rejected": _mean_metric(log_hist, "rewards/rejected"),
        "mean_rewards_accuracies": _mean_metric(log_hist, "rewards/accuracies"),
        "mean_rewards_margins": _mean_metric(log_hist, "rewards/margins"),
        "final_rewards_chosen": _last_metric(log_hist, "rewards/chosen"),
        "final_rewards_rejected": _last_metric(log_hist, "rewards/rejected"),
        "final_rewards_accuracies": _last_metric(log_hist, "rewards/accuracies"),
        "final_rewards_margins": _last_metric(log_hist, "rewards/margins"),
        "training_duration_sec": duration_sec,
        "peak_gpu_vram_mb": peak_vram_allocated_mb,
        "peak_gpu_vram_reserved_mb": peak_vram_reserved_mb,
        "peak_host_ram_mb": peak_process_rss_mb,
        "system_used_ram_gib": system_used_ram_gib,
        "log_history": log_hist,
    }

    metrics_path = args.output_dir / "training_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[DPO] Saved aligned DPO adapter & metrics -> {metrics_path}")
    print(
        f"[DPO] Summary: init_loss={initial_dpo_loss} -> final_loss={final_dpo_loss} | "
        f"reward_acc(mean/final)={metrics['mean_rewards_accuracies']}/{metrics['final_rewards_accuracies']} | "
        f"margin(mean/final)={metrics['mean_rewards_margins']}/{metrics['final_rewards_margins']} | "
        f"duration={duration_sec}s | peak_vram={peak_vram_allocated_mb} MiB | "
        f"peak_rss={peak_process_rss_mb} MiB | sys_ram={system_used_ram_gib} GiB"
    )

    del trainer, model, base_model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
