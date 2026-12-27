---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
base_model_relation: finetune
library_name: transformers
pipeline_tag: text-generation
language:
  - en
datasets:
  - mundasuto/SGWealthBench
tags:
  - finance
  - singapore
  - private-wealth
  - regulatory-compliance
  - hallucination-abstention
  - reit
  - qwen3.5
  - vllm
  - safetensors
---

<div align="center">

# 🤗 Qwen3.5-4B-SGWealth

**A 4B financial & regulatory AI model fine-tuned from [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) on 800 Singapore banking compliance & SGX REIT table examples ([`SGWealthBench`](https://huggingface.co/datasets/mundasuto/SGWealthBench)) — ranking #1 among all open models under `26B` across 8 modern financial benchmarks (`1,403` questions).**

<p align="center" style="line-height: 1.8;">
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth"><img alt="Main Model BF16" src="https://img.shields.io/badge/%F0%9F%A4%97%20Full%20BF16-Qwen3.5--4B--SGWealth-1A73E8?style=flat-square"></a>
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-AWQ-4bit"><img alt="4-Bit AWQ" src="https://img.shields.io/badge/%E2%9A%A1%204--Bit%20GPU-AWQ-00A896?style=flat-square"></a>
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-GGUF"><img alt="GGUF Ollama" src="https://img.shields.io/badge/%F0%9F%92%BB%20Ollama%20%2F%20Mac-GGUF-0F172A?style=flat-square"></a>
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-LoRA"><img alt="LoRA Adapter" src="https://img.shields.io/badge/%F0%9F%A7%A9%20Adapter-LoRA%20(41%20MB)-6366F1?style=flat-square"></a>
  <a href="https://huggingface.co/datasets/mundasuto/SGWealthBench"><img alt="SGWealthBench" src="https://img.shields.io/badge/%F0%9F%8F%A6%20Benchmark-SGWealthBench-059669?style=flat-square"></a>
  <a href="https://github.com/scholarstree/sg-wealth-bench"><img alt="GitHub Code" src="https://img.shields.io/badge/GitHub-sg--wealth--bench-181717?style=flat-square&logo=github"></a>
</p>

<p align="center" style="line-height: 1.8;">
  <img alt="Base Model" src="https://img.shields.io/badge/%F0%9F%A7%A0%20Base-Qwen%2FQwen3.5--4B-EEF4FF?style=flat-square&labelColor=1E293B&color=1A73E8">
  <img alt="Rank" src="https://img.shields.io/badge/%F0%9F%8F%86%208--Benchmark%20Rank-%231%20Under%2026B-00A896?style=flat-square&labelColor=1E293B">
  <img alt="Trap Safety" src="https://img.shields.io/badge/%F0%9F%9A%AB%20Trap%20Abstention-96.7%25--100%25-059669?style=flat-square&labelColor=1E293B">
  <img alt="License" src="https://img.shields.io/badge/%F0%9F%93%9C%20License-Apache--2.0-64748B?style=flat-square">
</p>

<img src="figures/sgwealthbench_model_hero.png" alt="Qwen3.5-4B-SGWealth Overview" width="100%">

</div>

> [!NOTE]
> **Standalone Merged `BF16` Checkpoint (`8.47 GiB`):** Ready for one-line deployment in `vLLM`, `SGLang`, or `Hugging Face Transformers` with zero LoRA adapter flags required.

> **Architecture Prerequisite (`qwen3_5`):** Requires `transformers >= 5.0.0`, `vllm >= 0.21.0`, or a `qwen35`-capable `Ollama` / `llama.cpp` release. Trained specifically for **fast non-thinking mode (`enable_thinking=False`)** — always pass `enable_thinking=False` (or `--think=false` in Ollama) as shown below.

---

## 🚀 Quickstart (`vLLM` & `Transformers`)

### ⚡ One-Line `vLLM` Server (Non-Thinking Low-Latency Mode)
```bash
vllm serve mundasuto/Qwen3.5-4B-SGWealth \
  --language-model-only \
  --default-chat-template-kwargs '{"enable_thinking": false}'
```

### 🐍 Python (`Transformers >= 5.0`)
```python
import torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

model_id = "mundasuto/Qwen3.5-4B-SGWealth"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = Qwen3_5ForConditionalGeneration.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")

messages = [{"role": "user", "content": "Summarize key MAS Fair Dealing s.3.3 rules when discussing REIT yields with a conservative retiree."}]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
inputs = tokenizer([prompt], return_tensors="pt").to(model.device)
out_ids = model.generate(**inputs, max_new_tokens=256, eos_token_id=[248046, 248044])
print(tokenizer.decode(out_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

---

## 📊 Verified Format & Quantization Comparison (`SGWealthBench`, `N = 300`)

Every published format was empirically evaluated end-to-end across all `300` questions of [`SGWealthBench`](https://huggingface.co/datasets/mundasuto/SGWealthBench) in fast non-thinking mode (`enable_thinking=False`, `FEW_SHOT_GUIDED_JSON`):

| Format | Repo / File | Weight Size | Overall (`300`) | 🛡️ Banking Rules (`100`) | 🔢 Table Math (`70`) | 🚫 Traps (`30`) | 📑 Multi-Report (`100`) | Best For |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 🤗 **Standalone `BF16`** | [`Qwen3.5-4B-SGWealth`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth) | `8.47 GiB` | **77.7%** | **66.0%** *(67.0% w/ tools)* | **100.0%** | 96.7% | **68.0%** | Production `vLLM` / `Transformers` |
| 🧩 **`LoRA` Adapter** | [`Qwen3.5-4B-SGWealth-LoRA`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-LoRA) | **`40.5 MiB`** | **77.7%** | **66.0%** *(67.0% w/ tools)* | **100.0%** | 96.7% | **68.0%** | Multi-LoRA `vLLM` & `PEFT` |
| 💻 **`GGUF` (`Q8_0`)** | [`Qwen3.5-4B-SGWealth-GGUF`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-GGUF) | `4.17 GiB` | **77.0%** | **66.0%** | **100.0%** | **100.0%** | 65.0% | High-precision `Ollama` / `LM Studio` |
| ⚡ **`4-bit AWQ`** | [`Qwen3.5-4B-SGWealth-AWQ-4bit`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-AWQ-4bit) | `3.55 GiB` | **76.0%** | 65.0% | **100.0%** | 96.7% | 64.0% | Fast 4-bit GPU serving (`vLLM`) |
| 💻 **`GGUF` (`Q4_K_M`)** | [`Qwen3.5-4B-SGWealth-GGUF`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-GGUF) | **`2.55 GiB`** | **73.3%** | 57.0% | 97.1% | **100.0%** | 65.0% | Fast MacBook / Laptop / CPU (`87 tok/s`) |
| *Untuned `4B` Base* | `Qwen3.5-4B` *(AWQ-4bit, 4-Turn Tools)* | *`~2.7 GiB`* | *67.0%* | *40.0%* | *98.6%* | *90.0%* | *65.0%* | *Pre-alignment starting baseline* |

---

## 💡 What Makes This Model Different? 

- 🛡️ **Follows Singapore Banking Rules (`40.0%` $\rightarrow$ `66.0%–67.0%` on unseen reports):**  
  Catches banned sales promises (*"guaranteed return"*, *"100% safe"*), missing fee/commission warnings, margin-loan forced-selloff risks, and unsuitable product pitches under [**MAS Fair Dealing**](https://www.mas.gov.sg/-/media/mas-media-library/fair-dealing-guidelines-30-may-2024.pdf), [**MAS Notice FAA-N16**](https://www.mas.gov.sg/regulation/notices/notice-faa-n16), and [**ABS Private Banking Code**](https://www.abs.org.sg/docs/library/pb-code-of-conduct-14-feb-2020.pdf)—rewriting clean CRM call notes.
- 🚫 **Refuses to Make Up Missing Numbers (`96.7%–100.0%` trap safety):**  
  When an SGX REIT PDF table marks a figure as `N.A.` or doesn't disclose future 2027–2030 forecasts, math-heavy 7B finance models and 30B general models invent fake numbers `47%–73%` of the time. Two-stage fine-tuning (`550` SFT rows + `250` DPO *"honest refusal vs. bad guess"* pairs = `800` training examples) teaches this `4B` model to say *"not disclosed"* instead of guessing.
- 🌍 **#1 Open Model Under `26B` Across 8 Financial Benchmarks (`1,403` Questions):**  
  Outperforms every `4B–14B` AND every `30B` open-weight model evaluated across Google (`Gemma 4 E4B` `58.6%`), Mistral (`Ministral 3 14B` `52.8%`, `8B` `48.3%`), Meta (`Muse Glimmer 1.5 30B` `43.1%`), NVIDIA (`Nemotron 3.5 Lightning 30B` `48.2%`), Z.ai (`GLM 4.7 Flash 30B` `57.9%`), SUFE (`Fin-R1 7B` `61.3%`), and Alibaba (`Qwen 3.5 9B` `63.5%`, `Qwen 3.6 35B` `62.7%`, `DianJin-R1 7B` `56.4%`)—and beats December 2026's **`Qwen 4 35B-A3B` by `+19.0` points on `SGWealthBench` (`77.7%` vs. `58.7%`)**!

---

## 🏆 8-Benchmark Generalization Leaderboard (`1,403` Questions · 14 Standalone Models ≤ `35B`)

> **Evaluation Protocol:** Fast non-thinking mode (`enable_thinking=False`) for all hybrid models; native `<think>` enabled for dedicated `R1`-distilled models (`SUFE Fin-R1`, `DianJin-R1`). Evaluated across `SGWealthBench` (`300`), `Writer/FailSafeQA` (`220`), `Linq FinDER` (`200`), `PatronusAI FinanceBench` (`150`), `AfterQuery/FinanceQA` (`148`), `FinAgent` (`133`), `Databricks OfficeQA-Pro` (`132`), and `HiThink BizFinBench.v2` (`120`).

| Rank | Standalone Model (`4B–35B`) | Size | `SGWealthBench` (`300`) | 🛡️ MAS Rules | 🔢 Table Math | 🚫 Traps | **All-8 Benchmarks Avg (`1,403` Qs)** |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 | `Google Gemma 4 26B-A4B` | `26B` | **84.3%** | 80.0% | **100.0%** | 83.3% | **68.0%** |
| 🥈 | `Qwen 4 35B-A3B` *(Dec 2026)* | `35B` | 58.7% | 15.0% | 97.1% | 83.3% | **67.0%** |
| 🥉 | [**`Qwen3.5-4B-SGWealth`**](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth) *(Ours)* | **`4B`** | **77.7%** | 66.0% | **100.0%** | **96.7%** | **65.8% (#1 `<26B`)** |
| 4 | `Qwen/Qwen3.5-4B` *(Untuned Base · AWQ)* | `4B` | 67.0% | 40.0% | 98.6% | 90.0% | 65.7% |
| 5 | `Qwen 3.5 9B` *(AWQ-4bit)* | `9B` | 71.3% | 52.0% | **100.0%** | 83.3% | 63.5% |
| 6 | `Qwen 3.6 35B-A3B` | `35B` | 66.3% | 60.0% | **100.0%** | 80.0% | 62.7% |
| 7 | `SUFE Fin-R1 7B` *(`60k` Fin Rows)* | `7B` | 64.3% | 54.0% | 91.4% | 26.7% | 61.3% |
| 8 | `Google Gemma 4 E4B` | `4B` | 74.0% | 59.0% | 97.1% | 90.0% | 58.6% |
| 9 | `Z.ai GLM 4.7 Flash` | `30B` | 73.7% | 76.0% | 95.7% | 53.3% | 57.9% |
| 10 | `Alibaba DianJin-R1 7B` *(`38k` Fin Rows)* | `7B` | 67.7% | 62.0% | 91.4% | 80.0% | 56.4% |
| 11 | `Mistral Ministral 3 14B` | `14B` | 67.0% | 55.0% | **100.0%** | 90.0% | 52.8% |
| 12 | `Mistral Ministral 3 8B` | `8B` | 51.0% | 30.0% | **100.0%** | 90.0% | 48.3% |
| 13 | `NVIDIA Nemotron 3.5 Lightning` | `30B-A3B` | 60.3% | 45.0% | 98.6% | 83.3% | 48.2% |
| 14 | `Meta Muse Glimmer 1.5` *(Dec 2026)* | `30B` | 55.0% | 14.0% | 88.6% | 86.7% | 43.1% |

---

## 📜 License & Disclaimer
- ✅ **Apache-2.0** (commercial-friendly, matching base checkpoint `Qwen/Qwen3.5-4B`).
- ℹ️ *Independent open research release; not affiliated with or endorsed by MAS, ABS, SGX, or any financial institution.*

---

## 📖 Citation

```bibtex
@misc{sgwealthbench2026,
  title  = {SGWealthBench: An Open Singapore Banking Compliance and Financial PDF Benchmark},
  author = {SGWealthBench Contributors},
  year   = {2026},
  url    = {https://huggingface.co/datasets/mundasuto/SGWealthBench}
}
```

