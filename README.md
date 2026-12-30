<div align="center">

# 🏦 SGWealthBench v2.0

**An open 600-question Singapore private-wealth compliance & multi-turn financial RAG benchmark (`600` test questions + `50` synthetic KYC profiles + `3,182` alignment rows), a fine-tuned `4B` agent that beats `Qwen 4 35B-A3B`, and a `3 ms` 3-lane local router—with zero client data sent to the cloud.**

<p align="center" style="line-height: 1.85;">
  <a href="https://huggingface.co/datasets/mundasuto/SGWealthBench"><img alt="HF Dataset" src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset%20v2.0-SGWealthBench%20(600%20Qs)-059669?style=flat-square"></a>
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2"><img alt="Main Model BF16" src="https://img.shields.io/badge/%F0%9F%A4%97%20Model%20v2%20(BF16)-Qwen3.5--4B--SGWealth--v2-1A73E8?style=flat-square"></a>
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-AWQ-4bit"><img alt="4-Bit AWQ" src="https://img.shields.io/badge/%E2%9A%A1%204--Bit%20GPU-AWQ-00A896?style=flat-square"></a>
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-GGUF"><img alt="GGUF Ollama" src="https://img.shields.io/badge/%F0%9F%92%BB%20Ollama%20%2F%20Mac-GGUF-0F172A?style=flat-square"></a>
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-LoRA"><img alt="LoRA Adapter" src="https://img.shields.io/badge/%F0%9F%A7%A9%20Adapter-LoRA%20(163%20MB)-6366F1?style=flat-square"></a>
  <a href="TECHNICAL_REPORT.md"><img alt="Technical Report" src="https://img.shields.io/badge/%F0%9F%93%96%20Technical%20Report-How%20We%20Built%20v2.0-334155?style=flat-square"></a>
</p>

<p align="center" style="line-height: 1.85;">
  <img alt="4B Beats 35B" src="https://img.shields.io/badge/%F0%9F%8F%86%204B%20v2%20Agent-82.17%25%20Tools%20%C2%B7%2087.00%25%20Guided%20(Beats%20Qwen4--35B)-00A896?style=flat-square&labelColor=1E293B">
  <img alt="3-Lane Router" src="https://img.shields.io/badge/%E2%9A%A1%203--Lane%20System-86.67%25%20Full%20600%20%C2%B7%2091.33%25%20v2%20Slice-1A73E8?style=flat-square&labelColor=1E293B">
  <img alt="Deterministic Grader" src="https://img.shields.io/badge/%E2%9A%96%EF%B8%8F%20Grader-100%25%20Rule%20%26%20Math%20(Deterministic%20Python)-059669?style=flat-square&labelColor=1E293B">
  <a href="LICENSE"><img alt="Code License" src="https://img.shields.io/badge/%F0%9F%93%9C%20Code%20%26%20Models-Apache--2.0-64748B?style=flat-square"></a>
  <a href="DATA_LICENSE.md"><img alt="Data License" src="https://img.shields.io/badge/%F0%9F%93%9A%20Dataset-CC--BY--SA--4.0-64748B?style=flat-square"></a>
</p>

<p align="center">
  <a href="#-key-highlights-in-v20">🔥 v2.0 Highlights</a> ·
  <a href="#-download-models--dataset-hugging-face">📦 Models &amp; Dataset</a> ·
  <a href="#️-how-the-5-turn-rag--3-lane-router-works">🏗️ Architecture &amp; RAG</a> ·
  <a href="#-sgwealthbench-v20-600-question-leaderboard">🏆 v2.0 Leaderboard (`600` Qs)</a> ·
  <a href="#-8-benchmark-generalization-suite-1403-questions">🌍 8-Benchmark Suite</a> ·
  <a href="#-quickstart">🚀 Quickstart</a> ·
  <a href="TECHNICAL_REPORT.md">📖 Technical Report</a>
</p>

<img src="docs/figures/sgwealthbench_hero_infographic.png" alt="SGWealthBench Overview Infographic" width="100%">

</div>

---

## 🔥 Key Highlights in `v2.0`

- 🧠 **A `4B` Agent That Outperforms `Qwen 4 35B-A3B` (`82.17%` vs. `80.33%`):** Trained via Native `BF16` `LoRA (r=32)` SFT + **Stage-2 Live Practice DPO (`1,800` graded multi-turn tool runs, `312` pairs)**, [**`Qwen3.5-4B-SGWealth-v2`**](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2) jumps **`+21.5` points** over untuned `Qwen3.5-4B` (`60.67%` → `82.17%`), edges past **`Qwen 4 35B-A3B` (`35B` total / `3B` active MoE: `80.33%`)** in 5-Turn Agentic Tool Mode, and surpasses **both** `Qwen 4 35B-A3B` (`86.17%`) and `Google Gemma 4 26B-A4B` (`86.67%`) in Pre-Retrieved Guided JSON Mode (**`87.00%`**)!
- 🔬 **Controlled No-Teacher vs. Graded-Teacher `SFT + DPO` `H100` Study:** We also release [**`Qwen3.5-4B-SGWealth-v2-NoTeacher-LoRA`**](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-NoTeacher-LoRA) (`Track A · SFT + DPO, no teacher model`), trained with **zero external teacher outputs**, reaching **`78.67%`** overall (**`86.67%`** on the `v2` 300-item slice and **`95.0%`** trap abstention), while `Google Gemma 4 26B-A4B` was kept **100% untouched** across all training.
- 📚 **True Multi-Turn Agentic Lookup (`600` Questions · `22` Official Sources · `2,862` Chunks):** Models receive *only* raw Relationship Manager call notes (including **Singlish**, **Mandarin**, and private-bank shorthand) or financial queries and must autonomously chain `lookup_client_kyc`, `search_mas_rules`, `search_product_sheets`, and `python_calc` across up to **5 turns** using `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3`.
- ⚡ **`3 ms` 3-Lane Smart-Routed System (`86.67%` Full `600` · `91.33%` `v2` Slice):** Routing routine compliance, table math, and missing-data checks to `Qwen3.5-4B-SGWealth-v2` and escalating heavy multi-document comparisons to `Gemma 4 26B` matches standalone `26B` across all 600 items (`86.67%` vs. `87.50%`) and **beats standalone `Gemma 4 26B` on the `v2` 300-item agentic benchmark (`91.33%` vs. `88.00%`)**.

---

## 💡 What Problem Does `SGWealthBench` Solve?

Right after a private-banking Relationship Manager (RM) finishes a client call in Singapore, two high-risk tasks happen under **Singapore Banking Act Section 47** and **MAS Notice 658** outsourcing controls (no unredacted client notes sent to public third-party LLM APIs; weights must be self-hosted on-prem or inside isolated private-cloud VPCs):

1. 🛡️ **Logging a compliant post-call summary & verifying client KYC eligibility:**  
   Checking whether a customer meets the **`S$2M` Accredited Investor threshold (with the `S$1M` primary-residence equity cap) AND holds a signed written opt-in** (`SFA s.4A`), applying **Age `62+` Selected Client supervisor call-backs** (`FAA-N20`), flagging **AML / Source-of-Wealth red flags** (`MAS Notice 626`), catching **`SDIC S$100k` SGD-only deposit myths** and **`CPF-OA/SA` statutory floors**, and stripping promissory guarantees (*"guaranteed"*, *"confirm bao jiak"*, *"稳赚不赔"*) from permanent CRM records.
2. 🔢 **Extracting & computing exact numbers across 22 Singapore filings without guessing:**  
   Searching across **Azalea Astrea 8 Retail PE Bonds** (against `Astrea 7` look-alike distractors), **SPDR STI ETF (`ES3`)**, **Singapore Savings Bonds**, **Keppel DC REIT**, **Parkway Life REIT**, **CLAR**, and **CICT**—and cleanly refusing when a table cell is `N.A.` or undisclosed (`93.3%` trap safety on our `4B v2` model vs. `56.7%–66.7%` on `26B–35B` general models).

See [`docs/CORPUS_AND_DATA_SOURCES.md`](docs/CORPUS_AND_DATA_SOURCES.md) for a document-by-document guide to all 22 regulatory rulebooks, product disclosures, and SHA-256 train/eval partitions, and [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md) for the complete architecture and training walkthrough.

<details>
<summary><b>📚 Quick Domain Reference (MAS, AML, REIT, Accredited Investor, Selected Client, SDIC, CPFIS)</b></summary>

<br>

| Term | Context in `SGWealthBench` |
| :--- | :--- |
| **`MAS` & `ABS`** | **Monetary Authority of Singapore (`MAS`)** — Singapore's central bank and financial regulator — and the **Association of Banks in Singapore (`ABS`)**, which sets private-banking conduct and fee-disclosure standards. |
| **`RM`, `CRM` & `KYC`** | A **Relationship Manager (`RM`)** is a bank wealth advisor who logs post-call summaries into the bank's **`CRM`** record system. **Know Your Customer (`KYC`)** is the client profile (age, spoken language, education, risk tolerance, asset mix, and signed consent forms). |
| **`REIT`, `ETF` & `PHS`** | A **Real Estate Investment Trust (`REIT`)** owns income-producing real estate (malls, offices, hospitals, data centres) listed on `SGX`. An **`ETF`** is a listed index fund (e.g., `SPDR STI ETF`). A **Product Highlights Sheet (`PHS`)** is Singapore's mandatory short-form risk and fee brochure for retail products (such as `Azalea Astrea 8` private-equity bonds). |
| **`Accredited Investor` (`SFA s.4A`)** | High-net-worth status required for restricted products (`> S$2M` net personal assets—with **primary-residence equity capped at `S$1M`**—or `> S$1M` net financial assets, or `≥ S$300k` annual income), valid **only** with an active **signed written opt-in**. |
| **`Selected Client` (`FAA-N20`)** | Vulnerable investor safeguard triggered when a client meets **≥ 2 of 3** criteria (**age 62+**, not proficient in English, or below GCE `'O'`/`'N'`-Level education), requiring a supervisor pre-trade call-back in the client's language. |
| **`AML / SoW` (`MAS Notice 626`)** | **Anti-Money Laundering (`AML`)** and **Source of Wealth (`SoW`)** checks—flagging unexplained offshore shell transfers, `PEPs`, or split cash deposits inconsistent with declared income. |
| **`SDIC` & `CPFIS`** | **`SDIC`** insures `SGD` bank deposits up to `S$100,000` (`S$0` for FX deposits, bonds, ETFs, or REITs). **`CPFIS`** governs Singapore retirement savings (`CPF`), requiring untouched `S$20,000` (`OA`) and `S$40,000` (`SA`) minimum balances. |

</details>

---

## 📦 Download Models & Dataset (Hugging Face)

### `v2.0` Release Suite (`600`-Question Multi-Turn Agentic Benchmark)

| Asset / Format | Hugging Face Repository | Size | `v2.0` (`600` Tools) | `v2.0` (`600` Guided) | New `v2` (`300` Tools) | 🚫 Trap Safety | Best For |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 🏦 **Dataset + Harness (`v2.0`)** | [`datasets/mundasuto/SGWealthBench`](https://huggingface.co/datasets/mundasuto/SGWealthBench) | `4,432` rows | *`600` Qs* | *`600` Qs* | *`300` Qs* | *`60` Traps* | `v2.0` + `v1.0` eval, KYC & SFT/DPO splits |
| 🤗 **Standalone `BF16` (`v2`)** | [`mundasuto/Qwen3.5-4B-SGWealth-v2`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2) | `8.47 GiB` | **82.17%** | **87.00%** | **86.67%** | **93.3%** *(100% v2)* | Production `vLLM` (`qwen3_coder` tools) & `Transformers` |
| 🧩 **`LoRA` Adapter (`r=32`)** | [`mundasuto/Qwen3.5-4B-SGWealth-v2-LoRA`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-LoRA) | `163 MiB` | **82.17%** | **87.00%** | **86.67%** | **93.3%** *(100% v2)* | Multi-LoRA `vLLM` (`--max-lora-rank 32`) & `PEFT` |
| ⚡ **`4-Bit AWQ` (`W4A16`)** | [`mundasuto/Qwen3.5-4B-SGWealth-v2-AWQ-4bit`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-AWQ-4bit) | `3.55 GiB` | *4-bit Marlin* | *4-bit Marlin* | *Calibrated on v2* | *High-retention* | Low-VRAM 4-bit GPU serving (`vLLM`) |
| 💻 **`GGUF` (`Q8_0` & `Q4_K_M`)** | [`mundasuto/Qwen3.5-4B-SGWealth-v2-GGUF`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-GGUF) | `4.2` / `2.5 GiB` | *Ollama / CPU* | *Ollama / CPU* | *Local Mac / PC* | *High-retention* | `Ollama`, `LM Studio`, `llama.cpp` |
| 🔬 **No-Teacher `SFT + DPO` `LoRA`** | [`mundasuto/Qwen3.5-4B-SGWealth-v2-NoTeacher-LoRA`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-NoTeacher-LoRA) | `163 MiB` | **78.67%** | **79.50%** | **86.67%** | **95.0%** *(100% v2)* | `100%` teacher-free baseline checkpoint |

*(All `v1.0` repositories—[`mundasuto/Qwen3.5-4B-SGWealth`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth), `-LoRA`, `-AWQ-4bit`, `-GGUF`, and git tag `v1.0.0`—remain permanently available and untouched for `v1.0` reproducibility.)*

---

## 🏗️ How the 5-Turn RAG & 3-Lane Router Works

```mermaid
flowchart LR
    User["💬 Raw RM Call Note\nor Financial Question"] --> Router["⚡ 3 ms Smart Router (SGRouter v2)\nFrozen bge-small (768-d) + 13 Pattern Counters\n-> Trained 2-Layer Neural Head (594 KB · 0.1 GB VRAM)"]

    Router -->|"Lane 1 (18.5%): Single-Turn Note"| L1["🧠 Qwen3.5-4B-SGWealth-v2\nDirect Schema-Locked CRM JSON"]
    Router -->|"Lane 2 (51.8%): Multi-Turn KYC CRM,\nTable Math & Trap Checks"| L2["🧠 Qwen3.5-4B-SGWealth-v2\n5-Turn Agent Loop + 4 Tools"]
    Router -->|"Lane 3 (29.7%): Hard Cross-Filing\nMulti-Doc Comparisons"| L3["🏛️ Gemma 4 26B-A4B\n5-Turn Agent Loop + 4 Tools"]

    subgraph Tools["🧰 Offline 2-Stage Hybrid RAG & Tools (BAAI/bge-m3 + bge-reranker-v2-m3)"]
        T1["👤 lookup_client_kyc(client_id)"]
        T2["⚖️ search_mas_rules(queries) — 296 Rule Chunks"]
        T3["📊 search_product_sheets(queries) — 2,566 Chunks"]
        T4["🧮 python_calc(expression) — AST Sandboxed"]
    end

    L2 <--> Tools
    L3 <--> Tools

    L1 --> Out["✅ Verified Output\n100% Valid CRM JSON or\nCited Calculation / Refusal"]
    L2 --> Out
    L3 --> Out
```

### ⚡ Inside the `3 ms` Custom-Trained Router (`70.3%` Handled by `4B` · `29.7%` Escalated to `26B`)

Rather than prompting an LLM to route queries, [`router/router_model.py`](router/router_model.py) pairs a **frozen** `33.4M`-parameter `BAAI/bge-small-en-v1.5` encoder (`768` features) with **`13` sub-millisecond structural pattern counters** (`Client ID` presence, call-note dictation cues, single-table math terms, multi-report comparison cues) and feeds all `781` features into a **custom-trained `594 KB` 2-layer neural network (`781 → 192 → 64 → 3`)** trained on `900` zero-leakage synthetic prompts using fictional company names ([`router/train_router.py`](router/train_router.py), `86.7%` tier accuracy, `~3 ms` GPU / `~11 ms` CPU, `0.1 GB` VRAM):

| Router Lane | Assigned Local Model | Share of `600` Tasks | Lane Score | Same Tasks on `Gemma 4 26B` | Same Tasks on `Qwen 4 35B` | Why Routing Wins |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Lane 1 (`TIER_1_DIRECT`)** | **`Qwen3.5-4B-SGWealth-v2`** *(1-Turn JSON)* | `111 / 600` (**`18.5%`**) | `77.5%` *(`90.9%` on `v2`)* | `82.0%` | `83.8%` | Zero tool-loop overhead when call context is already self-contained. |
| **Lane 2 (`TIER_2_TOOL`)** | **`Qwen3.5-4B-SGWealth-v2`** *(5-Turn Tools)* | `311 / 600` (**`51.8%`**) | **`88.7%`** (`276/311`) | **`88.7%`** (`276/311`) | `79.1%` (`246/311`) | **Matches `26B`'s exact score** (`93.3%` on `v2`) and beats `35B` by `+9.6` pts on KYC CRM, single-table math & missing-data traps. |
| **Lane 3 (`TIER_3_AGENTIC`)** | **`Gemma 4 26B-A4B`** *(5-Turn Tools)* | `178 / 600` (**`29.7%`**) | **`88.8%`** (`158/178`) | **`88.8%`** (`158/178`) | `80.3%` (`143/178`) | Escalates only multi-report comparisons needing larger working memory. |
| **Combined 3-Lane System** | **`70.3%` on `4B` (`422`) + `29.7%` on `26B` (`178`)** | **`600 / 600` (`100%`)** | **`86.67%`** (**`91.33%` `v2`**) | `87.50%` (`88.00%` `v2`) | `80.33%` (`80.67%` `v2`) | **Keeps `70.3%` of traffic on `4B` and beats standalone `26B` on `v2` (`+3.33` pts) with `100%` local execution.** |

---

## 🏆 `SGWealthBench v2.0` (`600`-Question) Leaderboard

All models evaluated in non-thinking mode (`enable_thinking=False` / `reasoning.enabled=False`) using `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3` (`1.18×` structured IBM `Docling` table priority), `max_turns = 5`, and `100%` deterministic Python grading (`evals/results/v3_600_runpod_parallel_comparison.json`):

| System / Model | Params | Mode | Full `600` Accuracy | `v1` (`300`) | New `v2` (`300`) | 🛡️ MAS CRM (`200`) | 🔢 Exact Table (`140`) | 🚫 Trap Safety (`60`) | 📑 Multi-Doc (`200`) | 🔎 Gold Chunk Hit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Google Gemma 4 26B-A4B` *(26B total / 4B active MoE · 4-bit AWQ)* | `26B` | `5-Turn Tools` | **87.50%** (`525/600`) | **87.00%** | `88.00%` | `86.0%` | `92.1%` | `66.7%` | **88.0%** | `85.4%` |
| **Our 3-Lane Smart-Routed System** *(`4B v2` + `26B`)* | `4B+26B` | `3 ms Router` | **86.67%** (`520/600`) | `82.00%` | **91.33%** | `84.0%` | `90.7%` | `91.7%` | `84.5%` | `93.4%` |
| [**`Qwen3.5-4B-SGWealth-v2`**](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2) *(Track B · SFT + DPO, graded 35B examples)* | **`4B`** | `5-Turn Tools` | **82.17%** (`493/600`) | `77.67%` | **86.67%** | **84.5%** | `92.1%` | `93.3%` | `69.5%` | **96.0%** |
| `Qwen 4 35B-A3B` *(35B total / 3B active MoE · OpenRouter)* | `35B` | `5-Turn Tools` | `80.33%` (`482/600`) | `80.00%` | `80.67%` | `79.5%` | `89.3%` | `56.7%` | `77.5%` | `89.2%` |
| [**`Qwen3.5-4B-SGWealth-v2-NoTeacher-LoRA`**](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2-NoTeacher-LoRA) *(Track A · SFT + DPO, no teacher model)* | **`4B`** | `5-Turn Tools` | **78.67%** (`472/600`) | `70.67%` | **86.67%** | `72.5%` | `90.0%` | **95.0%** | `71.0%` | `93.8%` |
| `Qwen3.5-4B-SGWealth` *(Local `4-bit` `r=16` prototype)* | `4B` | `5-Turn Tools` | `74.67%` (`448/600`) | `72.00%` | `77.33%` | `69.5%` | **92.9%** | `88.3%` | `62.5%` | `91.6%` |
| `Qwen/Qwen3.5-4B` *(Untuned Base)* | `4B` | `5-Turn Tools` | `60.67%` (`364/600`) | `65.67%` | `55.67%` | `33.5%` | `89.3%` | `41.7%` | `69.5%` | `67.8%` |
| `Qwen3.5-4B-SGWealth v1` *(Single-turn `v1.0`)* | `4B` | `5-Turn Tools` | `48.00%` (`288/600`) | `75.67%` | `20.33%` | `33.0%` | `75.0%` | `75.0%` | `36.0%` | `51.8%` |
| [**`Qwen3.5-4B-SGWealth-v2`**](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2) *(Pre-Retrieved RAG)* | **`4B`** | `Guided JSON` | **87.00%** (`522/600`) | `80.33%` | **93.67%** | **86.5%** | `88.6%` | **95.0%** | `78.0%` | — |

---

## 🌍 8-Benchmark Generalization Suite (`1,403` Questions · `v1.0` Cross-Domain Study)

Our `v1.0` 15-system × 8-benchmark evaluation (`SGWealthBench v1`, `BizFinBench.v2`, `FailSafeQA`, `FinAgent`, `FinanceQA`, `OfficeQA-Pro`, `FinanceBench`, and `FinDER`) confirmed zero cross-domain degradation when specializing `Qwen3.5-4B` on Singapore banking disclosures (see [`docs/TECHNICAL_REPORT_V1.md`](docs/TECHNICAL_REPORT_V1.md) for the full 15-model matrix):

<img src="docs/figures/multi_benchmark_sota8_matrix.png" alt="15-System x 8-Benchmark Evaluation Matrix" width="100%">

---

## 🚀 Quickstart

### 1️⃣ Serve `Qwen3.5-4B-SGWealth-v2` in 1 Line (`vLLM` or `Ollama`)

```bash
# Laptop / MacBook / CPU via Ollama (2.51 GiB Q4_K_M or 4.17 GiB Q8_0)
ollama run hf.co/mundasuto/Qwen3.5-4B-SGWealth-v2-GGUF:Q8_0 --think=false

# Production GPU Server via vLLM (Standalone BF16 or 4-bit AWQ, with native tool calling)
vllm serve mundasuto/Qwen3.5-4B-SGWealth-v2 \
  --language-model-only \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --default-chat-template-kwargs '{"enable_thinking": false}'
```

### 2️⃣ Install & Benchmark Any Model on `SGWealthBench v2.0` (`100%` Deterministic Python Grader)

```bash
git clone https://github.com/scholarstree/sg-wealth-bench.git
cd sg-wealth-bench
uv sync --extra router

# Optional: download & parse all 22 official PDFs/rulebooks with IBM Docling for the full 2,862-chunk library
.venv/bin/python -m ingestion.download_sources
.venv/bin/python -m ingestion.parse_pdfs_docling

# 1. Run the 47-test zero-leakage, hybrid RAG, reranker, grader & router test suite
.venv/bin/pytest -v evals/ router/ baselines/

# 2. Verify 100.00% (600/600) gold-answer self-check on SGWealthBench v2.0
.venv/bin/python -m evals.run_eval --eval-path data/eval_vault_v2_600.jsonl --oracle-self-check

# 3a. Benchmark any OpenAI-compatible server on v2.0 (600 items, 5-Turn Agentic Tool Mode)
.venv/bin/python -m evals.run_eval \
  --eval-path data/eval_vault_v2_600.jsonl \
  --base-url http://127.0.0.1:8000/v1 \
  --model-id mundasuto/Qwen3.5-4B-SGWealth-v2 \
  --strategy TOOL_USE \
  --system-name my_model_v2_agentic

# 3b. Or benchmark on the original v1.0 300-item exam (backwards compatible)
.venv/bin/python -m evals.run_eval --eval-path data/eval_vault_300.jsonl --strategy FEW_SHOT_GUIDED_JSON ...
```

### 3️⃣ Run the `3 ms` 3-Lane Query Router Directly in Python

```python
from router.router_model import SGRouter

router = SGRouter()  # Loads frozen bge-small-en-v1.5 + trained 594 KB 2-layer neural head (router/artifacts/)

print(router.predict("Calculate the aggregate leverage ratio and interest coverage ratio disclosed in Keppel DC REIT FY2025 results table."))
# -> RouterDecision(tier='TIER_2_TOOL', confidence=0.990062, estimated_latency_ms=2.931)

print(router.predict("Compare Keppel DC REIT FY2025 aggregate leverage and average cost of debt against Parkway Life REIT FY2024 Annual Report across both filings."))
# -> RouterDecision(tier='TIER_3_AGENTIC', confidence=0.958299, estimated_latency_ms=3.103)
```

---

## ⚠️ Limitations

- **Typed post-call notes, not phone recordings:** The benchmark checks the written summary an advisor types after a call. If an advisor makes a promise out loud on the phone and leaves it out of their written note, a text-only check cannot catch it.
- **Digital text and tables only (no chart images or scanned pages):** The PDF parser reads selectable digital text and tables. It does not read numbers drawn inside chart pictures or scanned paper forms.
- **Synthetic advisor notes and customer profiles:** Real bank client notes cannot be shared publicly under Singapore banking privacy laws, so the `200` call notes and `50` customer profiles are synthetic test cases paired with real public rulebooks and product filings.
- **`4B` ceiling on multi-report comparisons (`69.5%` vs. `26B`'s `88.0%`):** Comparing 3 to 5 tables across separate annual reports in one answer remains difficult for a `4B` model on its own, which is why the optional `3 ms` router hands multi-report questions to `Gemma 4 26B`.
- **Late-2026 rulebook snapshot and 8 product groups:** The document library reflects 9 public Singapore rulebooks and 13 product disclosures as of late 2026 (government and retail bonds, T-bills, deposits, retirement schemes, unit trusts, and property trusts), and does not cover custom private-bank contracts.

---

## 🗂️ Project Map & Licensing

- [`data/eval_vault_v2_600.jsonl`](data/eval_vault_v2_600.jsonl) & [`data/synthetic_kyc_v2.jsonl`](data/synthetic_kyc_v2.jsonl) — Locked 600-question `SGWealthBench v2.0` exam & 50 zero-PII synthetic client profiles (+ [`data/eval_vault_300.jsonl`](data/eval_vault_300.jsonl) `v1.0` subset).
- [`docs/CORPUS_AND_DATA_SOURCES.md`](docs/CORPUS_AND_DATA_SOURCES.md) — Guide to all 22 regulatory rulebooks, product sheets, SHA-256 hashes, and holdout splits.
- [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md) — Full `v2.0` architecture, RAG/reranker, and parallel `H100` training report (+ [`docs/TECHNICAL_REPORT_V1.md`](docs/TECHNICAL_REPORT_V1.md)).
- [`evals/`](evals/) — Deterministic Python rule & math graders (`graders.py`), 2-stage `bge-m3` + `bge-reranker-v2-m3` offline retriever (`retriever.py`), 5-turn evaluation harness (`run_eval.py`), zero-leakage tests (`test_no_leakage.py`, `test_v2_expansion.py`), and JSON results (`evals/results/`).
- [`train/`](train/) — Verifiable `v3` environment builder (`build_v3_env.py`), `Qwen4` trajectory harvester (`harvest_trackB_qwen4.py`), Native `BF16` / `QLoRA` `SFT` & `DPO` trainers (`train_bf16_or_qlora.py`, `runpod_worker_v3.py`), `BF16` / `AWQ` exporters, and HF publisher (`publish_v2_hf_release.py`).
- [`router/`](router/) — `3 ms` 3-lane traffic-cop classifier (`router_model.py`).
- **Licenses:** Source code, graders, retriever, router, and all [`Qwen3.5-4B-SGWealth-v2`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-v2) weights are under [**Apache-2.0**](LICENSE); benchmark dataset files are under **`CC-BY-SA-4.0`** (see [**`DATA_LICENSE.md`**](DATA_LICENSE.md)). Independent open research release; not affiliated with MAS, ABS, SDIC, CPF Board, SGX, or any bank.

---

## 📖 Citation

```bibtex
@misc{sgwealthbench2026,
  title  = {SGWealthBench v2.0: An Open Singapore Wealth Compliance and Multi-Turn Financial RAG Benchmark},
  author = {SGWealthBench Contributors},
  year   = {2026},
  url    = {https://github.com/scholarstree/sg-wealth-bench}
}
```
