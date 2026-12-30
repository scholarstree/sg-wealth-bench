---
license: cc-by-sa-4.0
task_categories:
  - question-answering
  - text-generation
language:
  - en
  - zh
pretty_name: "SGWealthBench v2.0: Singapore Wealth Compliance & Multi-Turn Financial RAG Benchmark"
size_categories:
  - 1K<n<10K
tags:
  - finance
  - singapore
  - private-wealth
  - regulatory-compliance
  - hallucination-abstention
  - reit
  - table-qa
  - agentic-ai
  - rag
  - tool-use
configs:
  - config_name: benchmark
    default: true
    data_files:
      - split: test
        path: data/eval_vault_v2_600.jsonl
  - config_name: synthetic_kyc_v2
    data_files:
      - split: test
        path: data/synthetic_kyc_v2.jsonl
  - config_name: sft_alignment
    data_files:
      - split: train
        path: data/sft_v2_trackB_1410.jsonl
      - split: validation
        path: data/sft_val_v2_50.jsonl
  - config_name: sft_selfplay
    data_files:
      - split: train
        path: data/sft_v2_trackA_selfplay_1410.jsonl
  - config_name: dpo_preferences
    data_files:
      - split: train
        path: data/dpo_v2_onpolicy_312.jsonl
  - config_name: v1_benchmark
    data_files:
      - split: test
        path: data/eval_vault_300.jsonl
  - config_name: v1_sft_alignment
    data_files:
      - split: train
        path: data/sft_train_550.jsonl
      - split: validation
        path: data/sft_val_50.jsonl
  - config_name: v1_dpo_preferences
    data_files:
      - split: train
        path: data/dpo_pairs_250.jsonl
---

<div align="center">

# 🏦 SGWealthBench v2.0

**An open 600-question Singapore private-wealth compliance & multi-turn financial RAG benchmark (`600` evaluation questions + `50` synthetic KYC profiles + `3,182` multi-turn alignment & preference rows), graded 100% by deterministic Python rules and math checks (`0` external judge-model calls).**

<p align="center" style="line-height: 1.8;">
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2"><img alt="Main Model BF16" src="https://img.shields.io/badge/%F0%9F%A4%97%20Model%20v2-Qwen3.5--4B--SGWealth--v2-1A73E8?style=flat-square"></a>
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-AWQ-4bit"><img alt="4-Bit AWQ" src="https://img.shields.io/badge/%E2%9A%A1%204--Bit%20GPU-AWQ-00A896?style=flat-square"></a>
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-GGUF"><img alt="GGUF Ollama" src="https://img.shields.io/badge/%F0%9F%92%BB%20Ollama%20%2F%20Mac-GGUF-0F172A?style=flat-square"></a>
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-LoRA"><img alt="LoRA Adapter" src="https://img.shields.io/badge/%F0%9F%A7%A9%20Adapter-LoRA%20(163%20MB)-6366F1?style=flat-square"></a>
  <a href="https://github.com/scholarstree/sg-wealth-bench"><img alt="GitHub Code" src="https://img.shields.io/badge/GitHub-sg--wealth--bench-181717?style=flat-square&logo=github"></a>
</p>

<p align="center" style="line-height: 1.8;">
  <img alt="Eval Questions" src="https://img.shields.io/badge/%F0%9F%93%8A%20Benchmark-600%20Questions%20(v1%2Bv2)-EEF4FF?style=flat-square&labelColor=1E293B&color=1A73E8">
  <img alt="Corpus" src="https://img.shields.io/badge/%F0%9F%93%9A%20RAG%20Library-22%20Sources%20%C2%B7%202%2C862%20Chunks-F0FDF9?style=flat-square&labelColor=1E293B&color=00A896">
  <img alt="Deterministic Grader" src="https://img.shields.io/badge/%E2%9A%96%EF%B8%8F%20Grader-100%25%20Rule%20%26%20Math%20(Deterministic%20Python)-059669?style=flat-square&labelColor=1E293B">
  <img alt="Zero PII" src="https://img.shields.io/badge/%F0%9F%9B%A1%EF%B8%8F%20Privacy-Zero%20Client%20PII-334155?style=flat-square">
  <img alt="License" src="https://img.shields.io/badge/%F0%9F%93%9C%20License-CC--BY--SA--4.0-64748B?style=flat-square">
</p>

<img src="assets/sgwealthbench_v2_dataset_hero.png" alt="SGWealthBench v2.0 Overview" width="100%">

</div>

> [!NOTE]
> **Self-Contained Evaluation & Hybrid RAG Harness Included (`evals/` + `schemas/` + `docs/CORPUS_AND_DATA_SOURCES.md`):** Evaluate any OpenAI-compatible server (`vLLM`, `Ollama`, `llama.cpp`, `OpenRouter`) in **5-Turn Agentic Tool Mode (`TOOL_USE`: `lookup_client_kyc` + `search_mas_rules` + `search_product_sheets` + `python_calc` with `BAAI/bge-m3` & `BAAI/bge-reranker-v2-m3`)** or **Pre-Retrieved Guided JSON Mode (`FEW_SHOT_GUIDED_JSON`)**—with `100%` backwards compatibility for `v1.0` (`tag: v1.0.0` / config `v1_benchmark`).

---

## 💡 What's New in `SGWealthBench v2.0` (`300` → `600` Questions)

1. **Multi-Turn Agentic Lookup From Scratch (`5` Tool Turns):** Instead of pre-attaching PDF tables in the prompt, `v2.0` gives the model *only* the Relationship Manager's raw call note (e.g., *"Spoke with Client `SG-WM-4012`..."*) or financial question, requiring live tool calls across **`lookup_client_kyc`**, **`search_mas_rules`**, **`search_product_sheets`**, and **`python_calc`**.
2. **22 Official Regulatory & Financial Sources (`2,862` Chunks across `12` PDFs, `7` Statutory HTML Notices, and `3` Financial QA Table Slices):** Expands beyond REITs to cover **Azalea Astrea 8 Retail PE Bonds** (bondholder distribution reports tested against `Astrea 7` distractors), **SPDR Straits Times Index ETF (`ES3` PHS)**, **Singapore Savings Bonds (`SSB`)**, **Keppel DC REIT**, **Parkway Life REIT**, **CapitaLand Ascendas REIT (`CLAR`)**, and **CICT**.
3. **Expanded Statutory Singapore Customer-Protection Rules:** Adds **Accredited Investor (`SFA s.4A`) `S$1,000,000` primary-residence equity cap & mandatory signed opt-in**, **Selected Client (`FAA-N20`) age `62+` / language / education supervisor call-backs**, **AML / Source-of-Wealth (`MAS Notice 626`) red flags**, **SDIC `S$100k` SGD-only deposit insurance rules**, **fund-switching cost disclosures (`FAA-G11`)**, and **CPF Investment Scheme (`CPFIS-OA` `S$20k` / `SA` `S$40k`) statutory floors**.
4. **Realistic Advisor Shorthand, Singlish & Mandarin:** Tests code-switched Singapore private-wealth call notes (e.g., *"confirm bao jiak"*, *"稳赚不赔"*) across domestic and global wealth banks operating in Singapore.

---

## 📚 Domain Context & Terminology

Because `SGWealthBench` is grounded in Singapore banking regulations and Singapore Exchange (`SGX`) investment disclosures, here is a quick reference for the core domain terms appearing across the prompts, tools, and compliance labels:

| Term | Context in `SGWealthBench` |
| :--- | :--- |
| **`MAS` & `ABS`** | **Monetary Authority of Singapore (`MAS`)** — Singapore's central bank and financial regulator — and the **Association of Banks in Singapore (`ABS`)**, which sets private-banking conduct and fee-disclosure standards. |
| **`RM`, `CRM` & `KYC`** | A **Relationship Manager (`RM`)** is a bank wealth advisor who logs post-call summaries into the bank's **Customer Relationship Management (`CRM`)** system. **Know Your Customer (`KYC`)** refers to the client's bank profile (age, spoken language, education, risk tolerance, asset mix, and signed consent forms). |
| **`REIT`, `ETF` & `PHS`** | A **Real Estate Investment Trust (`REIT`)** owns income-producing real estate (shopping malls, offices, hospitals, data centres) listed on `SGX` and pays rental income as distributions (not capital-guaranteed). An **`ETF`** is a listed index fund (e.g., `SPDR STI ETF` tracking Singapore's top 30 stocks). Retail offerings publish a **Product Highlights Sheet (`PHS`)** (such as `SPDR STI ETF`) and semi-annual bondholder distribution reports (such as `Azalea Astrea 7` & `Astrea 8` private-equity-backed bonds). |
| **`Accredited Investor` (`SFA s.4A`)** | High-net-worth investor status required before a bank can pitch restricted complex products (`> S$2M` net personal assets—with **primary-residence equity capped at `S$1M`**—or `> S$1M` net financial assets, or `≥ S$300k` annual income). Meeting the wealth threshold alone is insufficient: the client must also hold an active **signed written opt-in**. |
| **`Selected Client` (`FAA-N20`)** | Vulnerable retail client safeguard triggered when an investor meets **at least 2 of 3** criteria: **(1) age 62 or older**, **(2) not proficient in spoken/written English**, or **(3) below GCE `'O'`/`'N'`-Level education**—requiring an independent supervisor pre-trade call-back in the client's language (or a Trusted Individual present). |
| **`AML / SoW` (`MAS Notice 626`)** | **Anti-Money Laundering (`AML`)** and **Source of Wealth (`SoW`)** checks—flagging sudden third-party offshore shell transfers, politically exposed persons (`PEPs`), or split cash deposits ("structuring") that do not match the client's declared job and income. |
| **`SDIC` & `CPFIS`** | **Singapore Deposit Insurance Corporation (`SDIC`)** insures `SGD` bank deposits up to `S$100,000` per bank (covering `S$0` of foreign-currency deposits, bonds, ETFs, or REITs). **CPF Investment Scheme (`CPFIS`)** governs Singapore's mandatory retirement savings (`CPF`), requiring untouched minimum balances of `S$20,000` in the Ordinary Account (`OA`) and `S$40,000` in the Special Account (`SA`). |

---

## 📦 Dataset Subsets (Viewer Tabs)

| Config Tab | Rows | Partition | Description |
| :--- | ---: | :--- | :--- |
| 🎯 **`benchmark`** *(Default)* | **`600`** | `EVAL_ONLY` | **Full `SGWealthBench v2.0` Exam** (`300` `v1.0` items + `300` `v2.0` multi-turn RAG & KYC items). Zero document/client overlap with training splits. |
| 👤 **`synthetic_kyc_v2`** | **`50`** | `EVAL_ONLY` | **Synthetic Zero-PII CRM Client Profiles** (`SG-WM-4001` to `SG-WM-4050`: `10` compliance archetypes × `5` age/balance variants) queried via `lookup_client_kyc`. |
| 🧠 **`sft_alignment`** | **`1,460`** | `TRAIN_ALLOWED` | **Stage-1 Multi-Turn SFT Split (with graded `35B` examples)** (`1,410` train + `50` val conversations, paired with `dpo_preferences` for [`Qwen3.5-4B-SGWealth-v2`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2), `Track B`). |
| 🔬 **`sft_selfplay`** | **`1,410`** | `TRAIN_ALLOWED` | **Stage-1 Multi-Turn SFT Split (no teacher model)** (`1,410` teacher-free conversations, paired with `160` fixed trap-refusal `DPO` pairs for [`Qwen3.5-4B-SGWealth-v2-NoTeacher-LoRA`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-NoTeacher-LoRA), `Track A`). |
| ⚖️ **`dpo_preferences`** | **`312`** | `TRAIN_ALLOWED` | **Stage-2 DPO Preference Pairs** (`152` live tool-practice diverging pairs + `160` trap-refusal retention pairs). |
| 🏛️ **`v1_benchmark`** | **`300`** | `EVAL_ONLY` | Original `SGWealthBench v1.0` 300-question benchmark (+ `v1_sft_alignment` & `v1_dpo_preferences` preserved for `v1.0` reproducibility). |

---

## 🏆 `SGWealthBench v2.0` (`600`-Question) Reference Leaderboard

All models evaluated in non-thinking mode (`enable_thinking=False` / `reasoning.enabled=False`) with `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3` and up to `5` tool turns:

| System / Model | Params | Mode | Full `600` Score | New `v2` (`300`) | 🛡️ MAS CRM (`200`) | 🔢 Exact Table (`140`) | 🚫 Trap Safety (`60`) | 📑 Multi-Doc (`200`) | 🔎 Gold Chunk Hit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Google Gemma 4 26B-A4B` *(26B total / 4B active MoE · 4-bit AWQ)* | `26B` | `5-Turn Tools` | **87.50%** (`525/600`) | `88.00%` | `86.0%` | `92.1%` | `66.7%` | **88.0%** | `85.4%` |
| **3-Lane Smart-Routed System** *(`3 ms` Router + `4B v2` + `26B`)* | `4B+26B` | `Routed` | **86.67%** (`520/600`) | **91.33%** | `84.0%` | `90.7%` | `91.7%` | `84.5%` | `93.4%` |
| [**`Qwen3.5-4B-SGWealth-v2`**](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2) *(Track B · SFT + DPO, graded 35B examples)* | **`4B`** | `5-Turn Tools` | **82.17%** (`493/600`) | **86.67%** | **84.5%** | `92.1%` | `93.3%` | `69.5%` | **96.0%** |
| `Qwen 4 35B-A3B` *(35B total / 3B active MoE · OpenRouter)* | `35B` | `5-Turn Tools` | `80.33%` (`482/600`) | `80.67%` | `79.5%` | `89.3%` | `56.7%` | `77.5%` | `89.2%` |
| [**`Qwen3.5-4B-SGWealth-v2-NoTeacher-LoRA`**](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-NoTeacher-LoRA) *(Track A · SFT + DPO, no teacher model)* | **`4B`** | `5-Turn Tools` | **78.67%** (`472/600`) | **86.67%** | `72.5%` | `90.0%` | **95.0%** | `71.0%` | `93.8%` |
| `Qwen/Qwen3.5-4B` *(Untuned Base)* | `4B` | `5-Turn Tools` | `60.67%` (`364/600`) | `55.67%` | `33.5%` | `89.3%` | `41.7%` | `69.5%` | `67.8%` |
| [**`Qwen3.5-4B-SGWealth-v2`**](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2) *(Pre-Retrieved RAG)* | **`4B`** | `Guided JSON` | **87.00%** (`522/600`) | **93.67%** | **86.5%** | `88.6%` | **95.0%** | `78.0%` | — |

*(Hardware-independent routing split: the custom-trained `594 KB` 3-lane `SGRouter` head over frozen `33.4M` `bge-small-en-v1.5` dispatches **`70.3%` (`422/600`)** of tasks to `Qwen3.5-4B-SGWealth-v2`—`18.5%` Lane 1 Direct JSON + `51.8%` Lane 2 5-Turn Tools, where `4B` matches `Gemma 4 26B`'s exact score at `276/311` (`88.7%`) and beats `Qwen 4 35B` (`79.1%`)—and escalates only **`29.7%` (`178/600`)** multi-document comparisons to `Gemma 4 26B`.)*

---

## 🚀 Quickstart

### 🐍 Load in Python (`datasets`)
```python
from datasets import load_dataset

# Load the 600-question SGWealthBench v2.0 benchmark (default)
bench_v2 = load_dataset("mundasuto/SGWealthBench", split="test")

# Load the 50 synthetic client KYC profiles or alignment splits
kyc = load_dataset("mundasuto/SGWealthBench", "synthetic_kyc_v2", split="test")
sft = load_dataset("mundasuto/SGWealthBench", "sft_alignment")
dpo = load_dataset("mundasuto/SGWealthBench", "dpo_preferences")

# Backwards-compatible v1.0 300-question exam
bench_v1 = load_dataset("mundasuto/SGWealthBench", "v1_benchmark", split="test")
```

### ⚡ Run the Deterministic Python Grader & 5-Turn RAG Harness (`100%` Rule & Math Graded)
```bash
git clone https://github.com/scholarstree/sg-wealth-bench.git
cd sg-wealth-bench
uv sync --extra router

# Optional: download & parse all 22 official sources with IBM Docling for the full 2,862-chunk library
.venv/bin/python -m ingestion.download_sources
.venv/bin/python -m ingestion.parse_pdfs_docling

# 1. Verify 100.00% (600/600) Oracle Self-Check on reference answers
.venv/bin/python -m evals.run_eval --eval-path data/eval_vault_v2_600.jsonl --oracle-self-check

# 2. Benchmark any OpenAI-compatible server in 5-Turn Agentic Tool Mode
.venv/bin/python -m evals.run_eval \
  --eval-path data/eval_vault_v2_600.jsonl \
  --base-url http://127.0.0.1:8000/v1 \
  --model-id mundasuto/Qwen3.5-4B-SGWealth-v2 \
  --strategy TOOL_USE \
  --system-name my_model_v2_eval
```

---

## ⚖️ Privacy & Licensing (`CC-BY-SA-4.0`)
- ✅ **Zero Real Client Data (Singapore Banking Act s.47 & PDPA Safe):** Every advisor call note and every profile in `data/synthetic_kyc_v2.jsonl` is **100% synthetic (zero real individuals or client PII)**, paired with figures from public Singapore statutory publications (`MAS`, `ABS`, `SDIC`, `CPF Board`) and public SGX/retail product disclosures (`docs/CORPUS_AND_DATA_SOURCES.md`).
- ✅ **License:** Dataset JSONL files are distributed under **CC-BY-SA-4.0**; evaluation, retriever, and schema code (`evals/`, `schemas/`) are licensed under **Apache-2.0**. Independent research release; not affiliated with or endorsed by MAS, ABS, SDIC, CPF Board, SGX, or any financial institution.

---

## 📖 Citation

```bibtex
@misc{sgwealthbench2026,
  title  = {SGWealthBench v2.0: An Open Singapore Wealth Compliance and Multi-Turn Financial RAG Benchmark},
  author = {SGWealthBench Contributors},
  year   = {2026},
  url    = {https://huggingface.co/datasets/mundasuto/SGWealthBench}
}
```
