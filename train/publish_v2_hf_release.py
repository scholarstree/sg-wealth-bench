"""Publish SGWealthBench v2.0 Dataset & Qwen3.5-4B-SGWealth-v2 Model Suite to Hugging Face.

Stages:
  --stage core : Uploads BF16, Track B LoRA, Track A No-Teacher LoRA, GGUF (Q8_0 & Q4_K_M),
                 and datasets/mundasuto/SGWealthBench v2.0.
  --stage awq  : Uploads 4-bit AWQ (W4A16 Marlin) checkpoint once quantization finishes.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

REPO_ROOT = Path(__file__).resolve().parent.parent
STAGING_ROOT = Path(os.environ.get("SGWEALTH_STAGING_DIR", "/tmp/sgwealth_v2_release_staging"))

MODEL_HERO_IMG = REPO_ROOT / "docs" / "figures" / "sgwealthbench_model_hero.png"
DATASET_HERO_IMG = REPO_ROOT / "docs" / "figures" / "sgwealthbench_dataset_hero.png"
APACHE_LICENSE = REPO_ROOT / "LICENSE"


def _build_lora_readme(*, is_no_teacher: bool) -> str:
    if not is_no_teacher:
        title = "Qwen3.5-4B-SGWealth-v2-LoRA (`163 MiB` `r=32` SFT + DPO Adapter)"
        subtitle = (
            "Native `BF16` `LoRA` (`r=32, alpha=64`) adapter for [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) "
            "trained via 2-stage multi-turn SFT (`2,493` unrolled assistant steps, including graded `35B` examples) + Stage-2 Live Practice DPO "
            "(`1,800` graded tool runs, `312` preference pairs) — scoring **`82.17%`** in 5-Turn Tool Mode and **`87.00%`** in Guided JSON Mode "
            "across [`SGWealthBench v2.0`](https://huggingface.co/datasets/mundasuto/SGWealthBench) (`600` questions), "
            "outperforming `Qwen 4 35B-A3B` (`35B` total / `3B` active MoE: `80.33%` / `86.17%`)."
        )
        repo_slug = "mundasuto/Qwen3.5-4B-SGWealth-v2-LoRA"
        lora_alias = "sgwealth_v2"
    else:
        title = "Qwen3.5-4B-SGWealth-v2-NoTeacher-LoRA (`163 MiB` No-Teacher SFT + DPO Adapter)"
        subtitle = (
            "`100%` Teacher-Free `SFT + DPO` `LoRA` (`r=32, alpha=64`) adapter for [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) "
            "trained strictly without external teacher outputs (`2,421` unrolled SFT steps + `160`-pair DPO pass) — "
            "lifting untuned `Qwen3.5-4B` from `60.67%` to **`78.67%`** (`+18.0` points, **`86.67%`** on the `v2` 300-item slice, **`95.0%`** trap abstention) "
            "on [`SGWealthBench v2.0`](https://huggingface.co/datasets/mundasuto/SGWealthBench)."
        )
        repo_slug = "mundasuto/Qwen3.5-4B-SGWealth-v2-NoTeacher-LoRA"
        lora_alias = "sgwealth_v2_noteacher"

    return f"""---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
base_model_relation: adapter
library_name: peft
pipeline_tag: text-generation
language:
  - en
  - zh
datasets:
  - mundasuto/SGWealthBench
tags:
  - finance
  - singapore
  - private-wealth
  - regulatory-compliance
  - hallucination-abstention
  - lora
  - dpo
  - tool-use
  - rag
  - qwen3.5
  - vllm
---

<div align="center">

# 🧩 {title}

**{subtitle}**

<p align="center" style="line-height: 1.8;">
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2"><img alt="Main Model BF16" src="https://img.shields.io/badge/%F0%9F%A4%97%20Full%20BF16-Qwen3.5--4B--SGWealth--v2-1A73E8?style=flat-square"></a>
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-AWQ-4bit"><img alt="4-Bit AWQ" src="https://img.shields.io/badge/%E2%9A%A1%204--Bit%20GPU-AWQ-00A896?style=flat-square"></a>
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-GGUF"><img alt="GGUF Ollama" src="https://img.shields.io/badge/%F0%9F%92%BB%20Ollama%20%2F%20Mac-GGUF-0F172A?style=flat-square"></a>
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-LoRA"><img alt="LoRA Adapter" src="https://img.shields.io/badge/%F0%9F%A7%A9%20Adapter-LoRA%20(163%20MB)-6366F1?style=flat-square"></a>
  <a href="https://huggingface.co/datasets/mundasuto/SGWealthBench"><img alt="SGWealthBench" src="https://img.shields.io/badge/%F0%9F%8F%A6%20Benchmark-SGWealthBench%20v2.0-059669?style=flat-square"></a>
</p>

<img src="assets/sgwealthbench_v2_model_hero.png" alt="Qwen3.5-4B-SGWealth-v2 Overview" width="100%">

</div>

## 🚀 Quickstart (`vLLM` Multi-LoRA & `PEFT`)

```bash
vllm serve Qwen/Qwen3.5-4B \\
  --language-model-only \\
  --enable-lora \\
  --max-lora-rank 32 \\
  --lora-modules {lora_alias}={repo_slug} \\
  --enable-auto-tool-choice \\
  --tool-call-parser qwen3_coder \\
  --default-chat-template-kwargs '{{"enable_thinking": false}}'
```

```python
import torch
from peft import PeftModel
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

base = Qwen3_5ForConditionalGeneration.from_pretrained("Qwen/Qwen3.5-4B", dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, "{repo_slug}")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
```

## 📊 `SGWealthBench v2.0` (`600` Questions) Comparison

| Model / Track | Size | Full `600` (`5-Turn Tools`) | New `v2` (`300`) | 🛡️ MAS CRM | 🔢 Exact Table | 🚫 Trap Safety | 🔎 Gold Chunk Hit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen3.5-4B` *(Untuned)* | `4B` | `60.67%` | `55.67%` | `33.5%` | `89.3%` | `41.7%` | `67.8%` |
| [`Qwen3.5-4B-SGWealth-v2-NoTeacher-LoRA`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-NoTeacher-LoRA) *(Track A · SFT + DPO, no teacher model)* | `4B` | **78.67%** | **86.67%** | `72.5%` | `90.0%` | **95.0%** | `93.8%` |
| [`Qwen3.5-4B-SGWealth-v2-LoRA`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-LoRA) *(Track B · SFT + DPO, graded 35B examples)* | `4B` | **82.17%** | **86.67%** | **84.5%** | `92.1%` | `93.3%` | **96.0%** |
| `Qwen 4 35B-A3B` *(35B total / 3B active MoE · OpenRouter)* | `35B` | `80.33%` | `80.67%` | `79.5%` | `89.3%` | `56.7%` | `89.2%` |

## 📜 License
Apache-2.0. Independent open research release; not affiliated with MAS, ABS, SDIC, CPF Board, SGX, or any financial institution.
"""


def _build_gguf_readme() -> str:
    return """---
license: apache-2.0
base_model: mundasuto/Qwen3.5-4B-SGWealth-v2
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
language:
  - en
  - zh
datasets:
  - mundasuto/SGWealthBench
tags:
  - finance
  - singapore
  - private-wealth
  - regulatory-compliance
  - hallucination-abstention
  - gguf
  - llama.cpp
  - ollama
  - lmstudio
  - qwen3.5
---

<div align="center">

# 💻 Qwen3.5-4B-SGWealth-v2-GGUF (`Ollama` · `LM Studio` · `llama.cpp`)

**Official `GGUF` (`Q4_K_M` `2.51 GiB` & `Q8_0` `4.17 GiB`) quantizations of [`mundasuto/Qwen3.5-4B-SGWealth-v2`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2) — run Singapore private-wealth compliance, KYC checks, and financial table reasoning locally on a MacBook, laptop CPU, or consumer GPU.**

<p align="center" style="line-height: 1.8;">
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2"><img alt="Main Model BF16" src="https://img.shields.io/badge/%F0%9F%A4%97%20Full%20BF16-Qwen3.5--4B--SGWealth--v2-1A73E8?style=flat-square"></a>
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-AWQ-4bit"><img alt="4-Bit AWQ" src="https://img.shields.io/badge/%E2%9A%A1%204--Bit%20GPU-AWQ-00A896?style=flat-square"></a>
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-GGUF"><img alt="GGUF Ollama" src="https://img.shields.io/badge/%F0%9F%92%BB%20Ollama%20%2F%20Mac-GGUF-0F172A?style=flat-square"></a>
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-LoRA"><img alt="LoRA Adapter" src="https://img.shields.io/badge/%F0%9F%A7%A9%20Adapter-LoRA%20(163%20MB)-6366F1?style=flat-square"></a>
  <a href="https://huggingface.co/datasets/mundasuto/SGWealthBench"><img alt="SGWealthBench" src="https://img.shields.io/badge/%F0%9F%8F%A6%20Benchmark-SGWealthBench%20v2.0-059669?style=flat-square"></a>
</p>

<img src="assets/sgwealthbench_v2_model_hero.png" alt="Qwen3.5-4B-SGWealth-v2 Overview" width="100%">

</div>

## 🚀 Quickstart (`Ollama` & `llama.cpp`)

### 🦙 Run with `Ollama` (`enable_thinking=False`)
```bash
# Compact Q4_K_M (2.51 GiB — laptops & MacBooks)
ollama run hf.co/mundasuto/Qwen3.5-4B-SGWealth-v2-GGUF:Q4_K_M --think=false

# High-precision Q8_0 (4.17 GiB — near-BF16 fidelity)
ollama run hf.co/mundasuto/Qwen3.5-4B-SGWealth-v2-GGUF:Q8_0 --think=false
```

### ⚙️ Run with `llama.cpp` (`llama-server` OpenAI API)
```bash
llama-server \\
  -hf mundasuto/Qwen3.5-4B-SGWealth-v2-GGUF:Q8_0 \\
  -c 24576 -ngl 99 --port 8080 \\
  --chat-template-kwargs '{"enable_thinking": false}'
```

## 📦 Included Files
- `Qwen3.5-4B-SGWealth-v2-Q8_0.gguf` (`4.17 GiB`, 8-bit)
- `Qwen3.5-4B-SGWealth-v2-Q4_K_M.gguf` (`2.51 GiB`, 4-bit K-quant)

## 📜 License
Apache-2.0. Independent open research release; not affiliated with MAS, ABS, SDIC, CPF Board, SGX, or any financial institution.
"""


def _build_awq_readme() -> str:
    return """---
license: apache-2.0
base_model: mundasuto/Qwen3.5-4B-SGWealth-v2
base_model_relation: quantized
library_name: vllm
pipeline_tag: text-generation
language:
  - en
  - zh
datasets:
  - mundasuto/SGWealthBench
tags:
  - finance
  - singapore
  - private-wealth
  - regulatory-compliance
  - hallucination-abstention
  - awq
  - compressed-tensors
  - 4-bit
  - tool-use
  - qwen3.5
  - vllm
---

<div align="center">

# ⚡ Qwen3.5-4B-SGWealth-v2-AWQ-4bit

**4-bit `W4A16` (`compressed-tensors` Marlin) GPU quantization of [`mundasuto/Qwen3.5-4B-SGWealth-v2`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2) — calibrated on Singapore multi-turn compliance, KYC & financial table conversations for fast `~3.55 GiB` weight serving in `vLLM`.**

<p align="center" style="line-height: 1.8;">
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2"><img alt="Main Model BF16" src="https://img.shields.io/badge/%F0%9F%A4%97%20Full%20BF16-Qwen3.5--4B--SGWealth--v2-1A73E8?style=flat-square"></a>
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-AWQ-4bit"><img alt="4-Bit AWQ" src="https://img.shields.io/badge/%E2%9A%A1%204--Bit%20GPU-AWQ-00A896?style=flat-square"></a>
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-GGUF"><img alt="GGUF Ollama" src="https://img.shields.io/badge/%F0%9F%92%BB%20Ollama%20%2F%20Mac-GGUF-0F172A?style=flat-square"></a>
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-LoRA"><img alt="LoRA Adapter" src="https://img.shields.io/badge/%F0%9F%A7%A9%20Adapter-LoRA%20(163%20MB)-6366F1?style=flat-square"></a>
  <a href="https://huggingface.co/datasets/mundasuto/SGWealthBench"><img alt="SGWealthBench" src="https://img.shields.io/badge/%F0%9F%8F%A6%20Benchmark-SGWealthBench%20v2.0-059669?style=flat-square"></a>
</p>

<img src="assets/sgwealthbench_v2_model_hero.png" alt="Qwen3.5-4B-SGWealth-v2 Overview" width="100%">

</div>

## 🚀 Quickstart (`vLLM >= 0.21.0`)

```bash
vllm serve mundasuto/Qwen3.5-4B-SGWealth-v2-AWQ-4bit \\
  --language-model-only \\
  --enable-auto-tool-choice \\
  --tool-call-parser qwen3_coder \\
  --default-chat-template-kwargs '{"enable_thinking": false}'
```

*(Preserves `lm_head`, vision layers, and 32-dim `GatedDeltaNet` routing gates `in_proj_a/b` in `BF16` so every quantized linear tensor aligns cleanly with `vLLM` Marlin `64×128` tiles.)*

## 📜 License
Apache-2.0. Independent open research release; not affiliated with MAS, ABS, SDIC, CPF Board, SGX, or any financial institution.
"""


def _upload_model_folder(api: HfApi, repo_id: str, folder: Path, readme_text: str) -> None:
    print(f"[HF Upload] Preparing {repo_id} from {folder} ...", flush=True)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
    (folder / "README.md").write_text(readme_text, encoding="utf-8")
    shutil.copy2(APACHE_LICENSE, folder / "LICENSE")
    assets_dir = folder / "assets"
    assets_dir.mkdir(exist_ok=True)
    shutil.copy2(MODEL_HERO_IMG, assets_dir / "sgwealthbench_model_hero.png")

    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(folder),
        commit_message="Release Qwen3.5-4B-SGWealth v2.0",
    )
    print(f"[HF Upload] Completed {repo_id} ({len(api.list_repo_files(repo_id))} files)", flush=True)


def run_core(api: HfApi) -> None:
    # 1. Track B LoRA (copy to clean staging dir so local adapters/ stays untouched)
    lora_b_stage = STAGING_ROOT / "Qwen3.5-4B-SGWealth-v2-LoRA"
    if lora_b_stage.exists():
        shutil.rmtree(lora_b_stage)
    shutil.copytree(REPO_ROOT / "adapters" / "qwen35_4b_v3_trackB_qwen4distill", lora_b_stage)
    _upload_model_folder(
        api,
        "mundasuto/Qwen3.5-4B-SGWealth-v2-LoRA",
        lora_b_stage,
        _build_lora_readme(is_no_teacher=False),
    )

    # 2. Track A No-Teacher SFT + DPO LoRA
    lora_a_stage = STAGING_ROOT / "Qwen3.5-4B-SGWealth-v2-NoTeacher-LoRA"
    if lora_a_stage.exists():
        shutil.rmtree(lora_a_stage)
    shutil.copytree(REPO_ROOT / "adapters" / "qwen35_4b_v3_trackA_selfplay", lora_a_stage)
    _upload_model_folder(
        api,
        "mundasuto/Qwen3.5-4B-SGWealth-v2-NoTeacher-LoRA",
        lora_a_stage,
        _build_lora_readme(is_no_teacher=True),
    )

    # 3. Standalone BF16
    bf16_dir = STAGING_ROOT / "Qwen3.5-4B-SGWealth-v2-BF16"
    main_card = (REPO_ROOT / "docs" / "HF_MODEL_CARD.md").read_text(encoding="utf-8")
    _upload_model_folder(api, "mundasuto/Qwen3.5-4B-SGWealth-v2", bf16_dir, main_card)

    # 4. GGUF (Q8_0 & Q4_K_M)
    gguf_dir = STAGING_ROOT / "Qwen3.5-4B-SGWealth-v2-GGUF"
    _upload_model_folder(api, "mundasuto/Qwen3.5-4B-SGWealth-v2-GGUF", gguf_dir, _build_gguf_readme())

    # 5. Update datasets/mundasuto/SGWealthBench to v2.0 (preserving all v1 files)
    ds_repo = "mundasuto/SGWealthBench"
    print(f"[HF Dataset] Uploading SGWealthBench v2.0 to {ds_repo} ...", flush=True)
    ops = [
        CommitOperationAdd("README.md", str(REPO_ROOT / "docs" / "HF_DATASET_CARD.md")),
        CommitOperationAdd("LICENSE", str(REPO_ROOT / "DATA_LICENSE.md")),
        CommitOperationAdd("assets/sgwealthbench_dataset_hero.png", str(DATASET_HERO_IMG)),
        CommitOperationAdd("data/eval_vault_v2_600.jsonl", str(REPO_ROOT / "data" / "eval_vault_v2_600.jsonl")),
        CommitOperationAdd("data/synthetic_kyc_v2.jsonl", str(REPO_ROOT / "data" / "synthetic_kyc_v2.jsonl")),
        CommitOperationAdd("data/sft_v2_trackB_1410.jsonl", str(REPO_ROOT / "train" / "data" / "sft_v3_trackB_qwen4.jsonl")),
        CommitOperationAdd("data/sft_val_v2_50.jsonl", str(REPO_ROOT / "train" / "data" / "sft_val_v2.jsonl")),
        CommitOperationAdd("data/sft_v2_trackA_selfplay_1410.jsonl", str(REPO_ROOT / "train" / "data" / "sft_v3_trackA_seed.jsonl")),
        CommitOperationAdd("data/dpo_v2_onpolicy_312.jsonl", str(REPO_ROOT / "train" / "data" / "dpo_v3_trackB_qwen4distill_onpolicy.jsonl")),
        CommitOperationAdd("data/split_manifest.json", str(REPO_ROOT / "data" / "split_manifest.json")),
        CommitOperationAdd("docs/CORPUS_AND_DATA_SOURCES.md", str(REPO_ROOT / "docs" / "CORPUS_AND_DATA_SOURCES.md")),
        CommitOperationAdd("evals/__init__.py", str(REPO_ROOT / "evals" / "__init__.py")),
        CommitOperationAdd("evals/graders.py", str(REPO_ROOT / "evals" / "graders.py")),
        CommitOperationAdd("evals/retriever.py", str(REPO_ROOT / "evals" / "retriever.py")),
        CommitOperationAdd("evals/run_eval.py", str(REPO_ROOT / "evals" / "run_eval.py")),
        CommitOperationAdd("schemas/__init__.py", str(REPO_ROOT / "schemas" / "__init__.py")),
        CommitOperationAdd("schemas/contracts.py", str(REPO_ROOT / "schemas" / "contracts.py")),
    ]
    api.create_commit(
        repo_id=ds_repo,
        repo_type="dataset",
        operations=ops,
        commit_message="Release SGWealthBench v2.0 (600-question multi-turn RAG & KYC benchmark + v2 alignment splits)",
    )
    try:
        api.create_tag(
            repo_id=ds_repo,
            repo_type="dataset",
            tag="v2.0.0",
            tag_message="SGWealthBench v2.0.0 (600-item multi-turn RAG & KYC release)",
        )
    except Exception as exc:
        print(f"[HF Dataset Tag Note] {exc}", flush=True)
    print(f"[HF Dataset] Completed {ds_repo} ({len(api.list_repo_files(ds_repo, repo_type='dataset'))} files)", flush=True)


def run_awq(api: HfApi) -> None:
    awq_dir = STAGING_ROOT / "Qwen3.5-4B-SGWealth-v2-AWQ-4bit"
    assert (awq_dir / "config.json").exists(), f"Missing AWQ config.json in {awq_dir}"
    _upload_model_folder(api, "mundasuto/Qwen3.5-4B-SGWealth-v2-AWQ-4bit", awq_dir, _build_awq_readme())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["core", "awq"], required=True)
    args = parser.parse_args()

    api = HfApi()
    if args.stage == "core":
        run_core(api)
    else:
        run_awq(api)


if __name__ == "__main__":
    main()
