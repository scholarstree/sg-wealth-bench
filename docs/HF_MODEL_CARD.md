---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
base_model_relation: finetune
library_name: transformers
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
  - tool-use
  - rag
  - qwen3.5
  - vllm
  - safetensors
---

<div align="center">

# 🤗 Qwen3.5-4B-SGWealth-v2

**A 4B multi-turn Singapore wealth-compliance & financial RAG agent fine-tuned from [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) via Native `BF16` `LoRA (r=32)` SFT + Stage-2 Live Practice DPO (`1,800` graded tool runs, `312` pairs) — scoring `82.17%` in 5-Turn Agentic Tool Mode and `87.00%` in Guided JSON Mode across [`SGWealthBench v2.0`](https://huggingface.co/datasets/mundasuto/SGWealthBench) (`600` questions), outperforming `Qwen 4 35B-A3B` (`35B` total / `3B` active MoE: `80.33%` / `86.17%`).**

<p align="center" style="line-height: 1.8;">
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2"><img alt="Main Model BF16" src="https://img.shields.io/badge/%F0%9F%A4%97%20Full%20BF16-Qwen3.5--4B--SGWealth--v2-1A73E8?style=flat-square"></a>
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-AWQ-4bit"><img alt="4-Bit AWQ" src="https://img.shields.io/badge/%E2%9A%A1%204--Bit%20GPU-AWQ-00A896?style=flat-square"></a>
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-GGUF"><img alt="GGUF Ollama" src="https://img.shields.io/badge/%F0%9F%92%BB%20Ollama%20%2F%20Mac-GGUF-0F172A?style=flat-square"></a>
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-LoRA"><img alt="LoRA Adapter" src="https://img.shields.io/badge/%F0%9F%A7%A9%20Adapter-LoRA%20(163%20MB)-6366F1?style=flat-square"></a>
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-NoTeacher-LoRA"><img alt="NoTeacher LoRA" src="https://img.shields.io/badge/%F0%9F%94%AC%20No--Teacher-SFT%20%2B%20DPO%20LoRA-475569?style=flat-square"></a>
  <a href="https://huggingface.co/datasets/mundasuto/SGWealthBench"><img alt="SGWealthBench" src="https://img.shields.io/badge/%F0%9F%8F%A6%20Benchmark-SGWealthBench%20v2.0-059669?style=flat-square"></a>
</p>

<p align="center" style="line-height: 1.8;">
  <img alt="Base Model" src="https://img.shields.io/badge/%F0%9F%A7%A0%20Base-Qwen%2FQwen3.5--4B-EEF4FF?style=flat-square&labelColor=1E293B&color=1A73E8">
  <img alt="Tool Score" src="https://img.shields.io/badge/%F0%9F%9B%A0%EF%B8%8F%205--Turn%20Tools-82.17%25%20(Beats%20Qwen4--35B)-00A896?style=flat-square&labelColor=1E293B">
  <img alt="Trap Safety" src="https://img.shields.io/badge/%F0%9F%9A%AB%20Trap%20Abstention-93.3%25%20(100%25%20on%20v2)-059669?style=flat-square&labelColor=1E293B">
  <img alt="License" src="https://img.shields.io/badge/%F0%9F%93%9C%20License-Apache--2.0-64748B?style=flat-square">
</p>

<img src="assets/sgwealthbench_v2_model_hero.png" alt="Qwen3.5-4B-SGWealth-v2 Overview" width="100%">

</div>

> [!NOTE]
> **Standalone Merged `BF16` Checkpoint (`8.47 GiB`):** Ready for one-line deployment in `vLLM` (including native `--enable-auto-tool-choice --tool-call-parser qwen3_coder`), `SGLang`, or `Hugging Face Transformers`. Trained for **fast non-thinking mode (`enable_thinking=False`)** — always pass `enable_thinking=False` (or `--think=false` in Ollama). Looking for the `v1.0` single-turn release? See [`mundasuto/Qwen3.5-4B-SGWealth`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth).

---

## 📦 Complete `v2.0` Model Family

| Format | Repository | Size | Best For |
| :--- | :--- | :---: | :--- |
| 🤗 **Standalone `BF16`** | [`mundasuto/Qwen3.5-4B-SGWealth-v2`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2) | `8.47 GiB` | Production `vLLM` (`qwen3_coder` tools) & `Transformers` |
| 🧩 **`LoRA` Adapter (`r=32`)** | [`mundasuto/Qwen3.5-4B-SGWealth-v2-LoRA`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-LoRA) | `163 MiB` | Multi-LoRA `vLLM` (`--max-lora-rank 32`) & `PEFT` |
| ⚡ **`4-Bit AWQ` (`W4A16`)** | [`mundasuto/Qwen3.5-4B-SGWealth-v2-AWQ-4bit`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-AWQ-4bit) | `3.55 GiB` | Low-VRAM 4-bit GPU serving (`vLLM` Marlin) |
| 💻 **`GGUF` (`Q8_0` & `Q4_K_M`)** | [`mundasuto/Qwen3.5-4B-SGWealth-v2-GGUF`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-GGUF) | `4.2 GiB` / `2.5 GiB` | `Ollama`, `LM Studio`, `llama.cpp` (MacBook / CPU / GPU) |
| 🔬 **No-Teacher `SFT + DPO` `LoRA`** | [`mundasuto/Qwen3.5-4B-SGWealth-v2-NoTeacher-LoRA`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-NoTeacher-LoRA) | `163 MiB` | `100%` teacher-free `SFT + DPO` baseline (`78.67%` `TOOL_USE`) |

---

## 📊 `SGWealthBench v2.0` (`600` Questions) Benchmark Results

Evaluated across all `600` questions of [`SGWealthBench v2.0`](https://huggingface.co/datasets/mundasuto/SGWealthBench) (`enable_thinking=False`, `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3`, `max_turns=5`):

| System / Model | Size | Mode | Full `600` Score | New `v2` (`300`) | 🛡️ MAS CRM (`200`) | 🔢 Exact Table (`140`) | 🚫 Trap Safety (`60`) | 📑 Multi-Doc (`200`) | 🔎 Gold Chunk Hit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen3.5-4B` *(Untuned Base)* | `4B` | `5-Turn Tools` | `60.67%` (`364/600`) | `55.67%` | `33.5%` | `89.3%` | `41.7%` | `69.5%` | `67.8%` |
| `Qwen3.5-4B-SGWealth v1` *(1-turn `v1.0`)* | `4B` | `5-Turn Tools` | `48.00%` (`288/600`) | `20.33%` | `33.0%` | `75.0%` | `75.0%` | `36.0%` | `51.8%` |
| [**`Qwen3.5-4B-SGWealth-v2-NoTeacher-LoRA`**](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-NoTeacher-LoRA) *(Track A · SFT + DPO, no teacher model)* | **`4B`** | `5-Turn Tools` | **78.67%** (`472/600`) | **86.67%** | `72.5%` | `90.0%` | **95.0%** | `71.0%` | `93.8%` |
| [**`Qwen3.5-4B-SGWealth-v2`**](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2) *(Track B · SFT + DPO, graded 35B examples)* | **`4B`** | `5-Turn Tools` | **82.17%** (`493/600`) | **86.67%** | **84.5%** | `92.1%` | `93.3%` | `69.5%` | **96.0%** |
| `Qwen 4 35B-A3B` *(35B total / 3B active MoE · OpenRouter)* | `35B` | `5-Turn Tools` | `80.33%` (`482/600`) | `80.67%` | `79.5%` | `89.3%` | `56.7%` | `77.5%` | `89.2%` |
| `Google Gemma 4 26B-A4B` *(26B total / 4B active MoE · 4-bit AWQ)* | `26B` | `5-Turn Tools` | **87.50%** (`525/600`) | `88.00%` | `86.0%` | `92.1%` | `66.7%` | **88.0%** | `85.4%` |
| **3-Lane Smart-Routed System** *(`3 ms` Router + `4B v2` + `26B`)* | `4B+26B` | `Routed` | **86.67%** (`520/600`) | **91.33%** | `84.0%` | `90.7%` | `91.7%` | `84.5%` | `93.4%` |
| [**`Qwen3.5-4B-SGWealth-v2`**](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2) *(Pre-Retrieved RAG)* | **`4B`** | `Guided JSON` | **87.00%** (`522/600`) | **93.67%** | **86.5%** | `88.6%` | **95.0%** | `78.0%` | — |

---

## 🚀 Quickstart (`vLLM` Tool-Calling & `Transformers`)

### ⚡ `vLLM` Server with Native Multi-Turn Tool Calling (`vllm >= 0.21.0`)
```bash
vllm serve mundasuto/Qwen3.5-4B-SGWealth-v2 \
  --language-model-only \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --default-chat-template-kwargs '{"enable_thinking": false}'
```

### 🐍 Python (`Transformers >= 5.0`)
```python
import torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

model_id = "mundasuto/Qwen3.5-4B-SGWealth-v2"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = Qwen3_5ForConditionalGeneration.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")

messages = [{"role": "user", "content": "Under MAS SFA s.4A, how much of a client's primary residence equity can count toward the S$2M Accredited Investor threshold, and is meeting the wealth threshold enough without a signed opt-in?"}]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
inputs = tokenizer([prompt], return_tensors="pt").to(model.device)
out_ids = model.generate(**inputs, max_new_tokens=256, eos_token_id=[248046, 248044])
print(tokenizer.decode(out_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

---

## 🧪 Training Summary (`H100` Native `BF16` Two-Stage Pipeline)
- **Stage 1 (`Native BF16 LoRA SFT`, `r=32, alpha=64`):** `1,410` conversations unrolled into `2,493` assistant decision steps with `completion_only_loss=True` (including `232` Python-verifier-filtered trajectories from Apache-2.0 `Qwen4-35B-A3B`; `Google Gemma 4 26B` kept `100%` untouched; zero overlap with `EVAL_ONLY` documents or `SG-WM-4001..4050` test KYC profiles).
- **Stage 2 (`Live Tool-Practice DPO`):** `1,800` live multi-turn `vLLM` runs (`360` zero-leakage training tasks × `5` attempts) scored by `evals/graders.py`, extracting `152` diverging practice preference pairs + `160` trap-refusal retention pairs (`312` pairs total, `beta=0.12`, `lr=6e-6`).

---

## 📜 License & Disclaimer
- ✅ **Apache-2.0** (matching base model `Qwen/Qwen3.5-4B` and `Qwen4-35B-A3B`).
- ℹ️ *Independent open research release; not affiliated with or endorsed by MAS, ABS, SDIC, CPF Board, SGX, or any financial institution.*
