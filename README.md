<div align="center">

# 🏦 SGWealthBench

**An open Singapore banking benchmark (`300` test questions + `850` alignment rows), a fine-tuned `4B` model, and a 3-lane local PDF Advisor Co-Pilot that runs on one `24 GB` GPU—with zero client data sent to the cloud.**

<p align="center" style="line-height: 1.85;">
  <a href="https://huggingface.co/datasets/mundasuto/SGWealthBench"><img alt="HF Dataset" src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-SGWealthBench-059669?style=flat-square"></a>
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth"><img alt="Main Model BF16" src="https://img.shields.io/badge/%F0%9F%A4%97%20Model%20(BF16)-Qwen3.5--4B--SGWealth-1A73E8?style=flat-square"></a>
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-AWQ-4bit"><img alt="4-Bit AWQ" src="https://img.shields.io/badge/%E2%9A%A1%204--Bit%20GPU-AWQ-00A896?style=flat-square"></a>
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-GGUF"><img alt="GGUF Ollama" src="https://img.shields.io/badge/%F0%9F%92%BB%20Ollama%20%2F%20Mac-GGUF-0F172A?style=flat-square"></a>
  <a href="https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-LoRA"><img alt="LoRA Adapter" src="https://img.shields.io/badge/%F0%9F%A7%A9%20Adapter-LoRA%20(41%20MB)-6366F1?style=flat-square"></a>
  <a href="TECHNICAL_REPORT.md"><img alt="Technical Walkthrough" src="https://img.shields.io/badge/%F0%9F%93%96%20Walkthrough-How%20We%20Built%20It-334155?style=flat-square"></a>
</p>

<p align="center" style="line-height: 1.85;">
  <img alt="8 Benchmarks" src="https://img.shields.io/badge/%F0%9F%8F%86%208%20Benchmarks-1%2C403%20Questions%20(%231%20Overall)-00A896?style=flat-square&labelColor=1E293B">
  <img alt="3-Lane Router" src="https://img.shields.io/badge/%E2%9A%A1%203--Lane%20Router-3%20ms%20(--31%25%20GPU%20Cost)-1A73E8?style=flat-square&labelColor=1E293B">
  <img alt="Deterministic Grader" src="https://img.shields.io/badge/%E2%9A%96%EF%B8%8F%20Grader-100%25%20Rule%20%26%20Math%20(Deterministic%20Python)-059669?style=flat-square&labelColor=1E293B">
  <a href="LICENSE"><img alt="Code License" src="https://img.shields.io/badge/%F0%9F%93%9C%20Code%20%26%20Models-Apache--2.0-64748B?style=flat-square"></a>
  <a href="DATA_LICENSE.md"><img alt="Data License" src="https://img.shields.io/badge/%F0%9F%93%9A%20Dataset-CC--BY--SA--4.0-64748B?style=flat-square"></a>
</p>

<p align="center">
  <a href="#-key-highlights">🔥 Highlights</a> ·
  <a href="#-download-models--dataset-hugging-face">📦 Models &amp; Dataset</a> ·
  <a href="#️-how-the-3-lane-local-co-pilot-works">🏗️ How It Works</a> ·
  <a href="#-results-across-8-financial-benchmarks-1403-questions">🏆 8-Benchmark Leaderboard</a> ·
  <a href="#-quickstart">🚀 Quickstart</a> ·
  <a href="#-current-limitations-v10--whats-planned-for-v20">🚧 Limitations &amp; v2.0</a> ·
  <a href="TECHNICAL_REPORT.md">📖 How We Built It</a>
</p>

<img src="docs/figures/sgwealthbench_hero_infographic.png" alt="SGWealthBench Overview Infographic" width="100%">

</div>

---

## 🔥 Key Highlights

- 🥇 **#1 Overall Across 8 Financial Benchmarks (`1,403` Questions · `15` Systems ≤ `35B`):** Our local single-GPU **3-Lane Smart-Routed System (`68.1%`)** outperforms standalone `Google Gemma 4 26B` (`68.0%`), December 2026's **`Qwen 4 35B-A3B` (`67.0%`)**, `Qwen 3.5 9B` (`63.5%`), `SUFE Fin-R1 7B` (`61.3%`), `Mistral Ministral 3 14B` (`52.8%`), `NVIDIA Nemotron 3.5 30B` (`48.2%`), and `Meta Muse Glimmer 1.5 30B` (`43.1%`).
- 🧠 **#1 Open Model Under `26B` ([`Qwen3.5-4B-SGWealth`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth)):** Fine-tuning `Qwen/Qwen3.5-4B` on just **`800` Singapore banking & SGX REIT examples** (`550` SFT + `250` DPO preference pairs) beats **`9×`-larger `Qwen 4 35B-A3B` by `+19.0` points on `SGWealthBench` (`77.7%` vs. `58.7%`)** and catches **`96.7%–100.0%` of missing-number traps**.
- 💻 **Ready for Every Setup (`BF16`, `4-Bit AWQ`, `GGUF` for `Ollama`/Mac, & `41 MB` `LoRA`):** Every format was tested on all `300` `SGWealthBench` questions—even the **`2.55 GiB` `GGUF Q4_K_M` laptop file hits `73.3%` at `87.2 tok/s` (`100%` trap safety)**!
- ⚡ **`3 ms` 3-Lane Local Router (`-31%` GPU Cost on One `24 GB` GPU):** Keeps **~80% of requests** (compliance notes + single-PDF table math) on our fast fine-tuned `4B` model and escalates only the hardest ~20% multi-report comparisons to `Gemma 4 26B`.

---

## 💡 What Problem Does This Solve? (Overview)

Right after a private-banking Relationship Manager (RM) finishes a client call in Singapore, two slow, high-risk tasks happen:

1. 🛡️ **Writing a compliant call summary into the bank's CRM:**  
   If an advisor casually said *"this REIT payout is basically risk-free"*, skipped mentioning a `1.25%` fee or margin-call liquidation risk, or pitched an equity REIT to a conservative retiree, copying those words into bank records breaks [**MAS Fair Dealing**](https://www.mas.gov.sg/-/media/mas-media-library/fair-dealing-guidelines-30-may-2024.pdf), [**MAS Notice FAA-N16**](https://www.mas.gov.sg/regulation/notices/notice-faa-n16), and [**ABS Private Banking Code**](https://www.abs.org.sg/docs/library/pb-code-of-conduct-14-feb-2020.pdf) rules. Off-the-shelf `4B–35B` models fail **`60%–86%`** of these notes!
2. 🔢 **Checking exact figures across 100-page financial PDFs without guessing:**  
   Standard PDF readers scramble multi-column financial tables—and popular finance models frequently **invent believable fake numbers (`47%–73%` of the time)** when an SGX REIT table marks a cell as `N.A.` or doesn't disclose future forecasts.

Because of banking secrecy and data residency rules, **you cannot send private client notes to a public cloud API**—and most teams don't want every advisor desk requiring an expensive multi-GPU server rack. **`SGWealthBench`** gives the community both a **100% rule- and math-graded 300-question open exam** (zero external judge-model calls, zero overlap between training and test PDFs) and a **complete single-GPU local reference system**.

---

## 📦 Download Models & Dataset (Hugging Face)

All 5 Hugging Face repositories are live, cross-linked, and empirically benchmarked across all `300` [`SGWealthBench`](https://huggingface.co/datasets/mundasuto/SGWealthBench) questions (`enable_thinking=False`):

| Asset / Format | Hugging Face Link | Size | `SGWealth` (`300`) | 🛡️ MAS Rules | 🔢 Table Math | 🚫 Traps | Speed | Best For |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 🏦 **Dataset + Grader** | [`datasets/mundasuto/SGWealthBench`](https://huggingface.co/datasets/mundasuto/SGWealthBench) | `1,150` rows | *Exam (`300`)* | *`100` Qs* | *`70` Qs* | *`30` Qs* | — | Benchmarking & SFT/DPO training |
| 🤗 **Standalone `BF16`** | [`mundasuto/Qwen3.5-4B-SGWealth`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth) | `8.47 GiB` | **77.7%** | **66.0%** *(67% tools)* | **100.0%** | 96.7% | `28.8 tok/s` | Production `vLLM` / `Transformers` |
| 🧩 **`LoRA` Adapter** | [`mundasuto/Qwen3.5-4B-SGWealth-LoRA`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-LoRA) | **`40.5 MiB`** | **77.7%** | **66.0%** *(67% tools)* | **100.0%** | 96.7% | `31.1 tok/s` | Multi-LoRA `vLLM` & `PEFT` |
| 💻 **`GGUF` (`Q8_0`)** | [`mundasuto/Qwen3.5-4B-SGWealth-GGUF`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-GGUF) | `4.17 GiB` | **77.0%** | **66.0%** | **100.0%** | **100.0%** | `64.5 tok/s` | High-precision `Ollama` / `LM Studio` |
| ⚡ **`4-Bit AWQ`** | [`mundasuto/Qwen3.5-4B-SGWealth-AWQ-4bit`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-AWQ-4bit) | `3.55 GiB` | **76.0%** | 65.0% | **100.0%** | 96.7% | `36.2 tok/s` | Fast 4-bit GPU serving (`vLLM`) |
| 💻 **`GGUF` (`Q4_K_M`)** | [`mundasuto/Qwen3.5-4B-SGWealth-GGUF`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-GGUF) | **`2.55 GiB`** | **73.3%** | 57.0% | 97.1% | **100.0%** | **`87.2 tok/s`** | MacBook / Laptop / CPU |

---

## 🏗️ How the 3-Lane Local Co-Pilot Works

Instead of sending every single question to a slow, memory-heavy `26B` model, a tiny **3-millisecond "traffic-cop" classifier** sorts each request into one of **3 lanes**:

```mermaid
flowchart LR
    Input["💬 Advisor Call Note\nor PDF Question"] --> Router["⚡ 3 ms Traffic-Cop Router\n(bge-small · 0.1 GB VRAM)"]

    Router -->|"Lane 1: Post-Call Note\n(Fast · No Tools)"| L1["🧠 Qwen3.5-4B-SGWealth\nFlags MAS/ABS Violations &\nRewrites Clean CRM JSON"]
    Router -->|"Lane 2: Single-PDF Math\n& Missing-Data Check"| L2["🧠 Qwen3.5-4B-SGWealth\n+ Docling PDF Table Boxes\n+ Python Calculator"]
    Router -->|"Lane 3: Hard ~20% Multi-Report\nCross-Filing Comparison"| L3["🏛️ Gemma 4 26B-A4B\n+ Docling PDF Table Boxes\n+ Python Calculator"]

    L1 --> Review["✅ Human Advisor Review\n(Cited PDF Table + Clean CRM JSON)"]
    L2 --> Review
    L3 --> Review
```

### 🧪 Why We Tested *Before* Fine-Tuning (Our 4-Step Method)

A common mistake in AI projects is jumping straight into fine-tuning without checking what simple prompting and tools already fix. We tested step-by-step first so we only trained what actually broke:

```mermaid
flowchart LR
    S1["1️⃣ Lock the Exam First\n300 questions on unseen\nlate-2026 PDFs & new companies"] --> S2["2️⃣ Force JSON + Calculator\nFixed broken JSON 100%,\nbut 60% of MAS rules still failed!"]
    S2 --> S3["3️⃣ Train on 800 SG Examples\nTaught banking tone & refusing to guess:\nCompliance +27 pts · Traps 96.7%"]
    S3 --> S4["4️⃣ Test Across 8 Benchmarks\n1,403 questions vs. 13 modern\nmodels up to 35B (Qwen 4, Meta, Mistral)"]
```

- 🛠️ **What tools alone fixed (zero training needed):** Forcing a JSON template fixed broken JSON `100%`, and pairing IBM `Docling` table coordinates with a Python calculator solved arithmetic.
- ❌ **What still broke without training (`60%` failure rate on compliance notes):** Even with valid JSON, the untuned `4B` model echoed banned sales words (writing *"returns are not **guaranteed**"* inside the permanent bank note), missed hidden fees, or admitted a figure wasn't in the PDF and **guessed a number anyway**.
- 🎯 **What `800` targeted Singapore examples fixed:** Training `550` clean examples (`QLoRA SFT`) + `250` *"honest refusal vs. bad guess"* pairs (`DPO`) lifted MAS compliance by **`+27` points** and caught **`29/30` (`96.7%`)** missing-data traps (`30/30` in `GGUF`).
- 🔄 **Fast Single-Prompt Mode + 4-Turn Tool Mode:** Our `800` training rows are crisp single-turn examples to keep replies sub-second, while `SGWealthBench` tests models in **both Single-Prompt Guided JSON mode (`FEW_SHOT_GUIDED_JSON`) and 4-Turn Tool mode (`TOOL_USE` with `search_pdf_tables` + `python_calc`)**.

---

## 🏆 Results Across 8 Financial Benchmarks (`1,403` Questions)

To verify our Singapore training didn't hurt broad global finance skills, we evaluated **15 systems (`≤ 35B`) across 8 modern 2025–2026 benchmarks (`21,045` total evaluations)**:

<img src="docs/figures/multi_benchmark_sota8_matrix.png" alt="15-System x 8-Benchmark Evaluation Matrix" width="100%">

> **Row Guide & Protocol:**  
> - **Our 3-Lane Smart-Routed System *(Full Local Product)*:** `3 ms` Router + [`Qwen3.5-4B-SGWealth`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth) (~80% of turns) + `Gemma 4 26B` (~20% hardest multi-report turns).  
> - **Protocol:** Fast non-thinking mode (`enable_thinking=False`) for all hybrid models to match real-time banking CRM latency budgets; native `<think>` chains enabled for dedicated `R1`-distilled models (`SUFE Fin-R1`, `DianJin-R1`).

| Rank | System / Model (`≤ 35B`) | `SGWealth` (`300`) | `BizFinBench` (`120`) | `FailSafeQA` (`220`) | `FinAgent` (`133`) | `FinanceQA` (`148`) | `OfficeQA-Pro` (`132`) | `FinanceBench` (`150`) | `FinDER` (`200`) | **All-8 Avg (`1,403`)** |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 | **Our 3-Lane Smart-Routed System** *(Local `24 GB`)* | **78.3%** | **79.2%** | 96.8% | 82.0% | 29.1% | **17.4%** | 84.0% | 78.0% | **68.1% (#1 Overall)** |
| 🥈 | `Google Gemma 4 26B-A4B` *(Heavy `26B` Alone)* | **84.3%** | **83.3%** | 98.2% | 81.2% | 12.8% | **17.4%** | **91.3%** | 75.5% | **68.0%** |
| 🥉 | `Qwen 4 35B-A3B` *(Dec 2026 · `9×` Larger Cloud)* | 58.7% | 75.0% | 99.1% | 83.5% | **41.9%** | 15.2% | 86.7% | 76.0% | 67.0% |
| 4 | [**`Qwen3.5-4B-SGWealth`**](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth) *(Ours · `800` SG Rows)* | **77.7%** | 66.7% | 96.4% | 82.0% | 29.1% | 14.4% | 82.0% | 78.0% | **65.8% (#1 `<26B`)** |
| 5 | `Qwen/Qwen3.5-4B` *(Untuned Base · AWQ)* | 67.0% | 71.7% | **99.5%** | 82.0% | 21.6% | 12.1% | 89.3% | **82.0%** | 65.7% |
| 6 | `Qwen 3.5 9B` *(`2×` Larger Local)* | 71.3% | 65.8% | 96.4% | 76.7% | 32.4% | 14.4% | 78.7% | 72.0% | 63.5% |
| 7 | `Qwen 3.6 35B-A3B` *(`9×` Larger Cloud)* | 66.3% | 60.8% | 96.4% | 80.5% | 37.2% | 12.9% | 83.3% | 64.0% | 62.7% |
| 8 | `SUFE Fin-R1 7B` *(`60,091` Finance Rows)* | 64.3% | 51.7% | 99.1% | **84.2%** | 37.2% | 12.1% | 70.0% | 72.0% | 61.3% |
| 9 | `Google Gemma 4 E4B` *(Untuned Google `4B`)* | 74.0% | 69.2% | 97.3% | 75.2% | 11.5% | 12.1% | 74.7% | 55.0% | 58.6% |
| 10 | `Z.ai GLM 4.7 Flash` *(`30B` Open-Weight)* | 73.7% | 56.7% | 96.4% | 67.7% | 11.5% | 8.3% | 80.7% | 68.0% | 57.9% |
| 11 | `Alibaba DianJin-R1 7B` *(`38,000+` Finance Rows)* | 67.7% | 46.7% | 95.5% | 58.6% | 29.7% | 6.8% | 82.0% | 64.0% | 56.4% |
| 12 | `Mistral Ministral 3 14B` *(`14B` Open-Weight)* | 67.0% | 17.5% | 97.3% | 66.9% | 14.9% | 9.8% | 89.3% | 60.0% | 52.8% |
| 13 | `Mistral Ministral 3 8B` *(`8B` Open-Weight)* | 51.0% | 24.2% | 99.1% | 63.2% | 14.9% | 6.8% | 76.7% | 50.5% | 48.3% |
| 14 | `NVIDIA Nemotron 3.5 Lightning` *(`30B-A3B` MoE)* | 60.3% | 26.7% | 93.2% | 71.4% | 22.3% | 6.8% | 64.0% | 41.0% | 48.2% |
| 15 | `Meta Muse Glimmer 1.5` *(`30B` · Dec 2026)* | 55.0% | 35.0% | 94.5% | 57.1% | 9.5% | 3.8% | 48.0% | 42.0% | 43.1% |

---

## 🚀 Quickstart

### 1️⃣ Run Our Fine-Tuned Model in 1 Line (`Ollama` or `vLLM`)

```bash
# Laptop / MacBook / CPU via Ollama (2.55 GiB Q4_K_M or 4.17 GiB Q8_0)
ollama run hf.co/mundasuto/Qwen3.5-4B-SGWealth-GGUF:Q8_0 --think=false

# Production GPU Server via vLLM (Standalone BF16 or 4-bit AWQ)
vllm serve mundasuto/Qwen3.5-4B-SGWealth \
  --language-model-only \
  --default-chat-template-kwargs '{"enable_thinking": false}'
```

### 2️⃣ Install & Benchmark Any Model on `SGWealthBench` (`100%` Deterministic Python Grader)

```bash
# Clone & install Python environment (via uv)
git clone https://github.com/scholarstree/sg-wealth-bench.git
cd sg-wealth-bench
uv sync --extra router

# 1. Run the 35-test zero-leakage, grader & router test suite
.venv/bin/pytest -v evals/ router/ baselines/

# 2. Verify 100.00% gold-answer self-check on all 300 SGWealthBench questions
.venv/bin/python -m evals.run_eval --oracle-self-check

# 3a. Benchmark any OpenAI-compatible server in 4-Turn Tool Mode (table search + calculator)
.venv/bin/python -m evals.run_eval \
  --base-url http://127.0.0.1:8000/v1 \
  --model-id mundasuto/Qwen3.5-4B-SGWealth \
  --strategy TOOL_USE \
  --system-name my_model_agentic_eval

# 3b. Or benchmark in Single-Turn Guided JSON Mode (pre-injected PDF tables, no tools)
.venv/bin/python -m evals.run_eval \
  --base-url http://127.0.0.1:8000/v1 \
  --model-id mundasuto/Qwen3.5-4B-SGWealth \
  --strategy FEW_SHOT_GUIDED_JSON \
  --system-name my_model_guided_eval
```

---

## 🚧 Current Limitations (`v1.0`) & What's Planned for `v2.0`

`v1.0` is a focused starting point. Here is what the current test simplifies—and what we are building next for `v2.0` (still graded `100%` by Python code and math checks, without paying another AI to grade):

| What `v1.0` Simplifies Today | What We Plan for `v2.0` |
| :--- | :--- |
| **1. The right PDF tables are already pasted into the prompt** (`evals/run_eval.py` hands the AI the matching 1–3 pages instead of making it search a full folder of documents). | **Full lookup from scratch:** Give the AI *only* the advisor's raw note (e.g., *"Spoke with Mr. Lim, Client #4021..."*) so it must look up the customer's bank profile, find the right product brochure, and check the matching rule on its own. |
| **2. Only tests two real-estate trusts** (`CICT` and `Parkway Life REIT`). | **Everyday savings & investments:** Add standard 4–8 page Singapore product brochures for **everyday investment funds, index funds, government savings bonds, and company bonds**. |
| **3. Only checks core sales-promise rules** (catching *"guaranteed"* claims, hidden fee/loan warnings, and risky pitches to cautious retirees). | **Deeper customer-protection checks:** Verify whether a customer meets wealth minimums (and signed consent) for high-risk products, check extra safeguards for older (`62+`) clients, flag suspicious money transfers, and catch false claims about Singapore's `S$100k` bank-deposit protection or retirement-savings limits. |
| **4. Neat English call notes only** (every advisor note in `v1.0` is clean standard English). | **Realistic messy notes:** Test fast advisor shorthand, **Singlish**, and mixed **English / Mandarin** call notes. |
| **5. Single-step training & cautious `3 ms` router** (our `4B` model was only trained on 1-step answers, and the router misses `40/100` multi-report questions when obvious words like *"compare"* aren't used). | **Multi-step tool training & smarter routing:** Train the `4B` model on step-by-step tool lookups and teach the `3 ms` router to spot indirect comparison questions. |

---

## 🗂️ Project Map & Licensing

- [`data/eval_vault_300.jsonl`](data/eval_vault_300.jsonl) — Locked 300-question `SGWealthBench` exam (`0` overlap with `sft_train_550.jsonl` & `dpo_pairs_250.jsonl`).
- [`evals/`](evals/) — Pure-Python rule & math graders (`graders.py`, `sota6_graders.py`), runners (`run_eval.py`), zero-leakage proofs (`test_no_leakage.py`), chart renderers (`render_modern_infographics.py`, `generate_report_figures.py`), and verified JSON logs (`evals/results/`).
- [`ingestion/`](ingestion/) — Official MAS/ABS/SGX downloader (`download_sources.py`) and IBM `Docling` PDF table parser (`parse_pdfs_docling.py`).
- [`train/`](train/) — Zero-leakage training builder (`synthesize_dataset.py`), RAM-safe `QLoRA SFT` + `DPO` trainers (`train_qlora_sft.py`, `train_dpo.py`), and `BF16` / `AWQ` exporters.
- [`router/`](router/) — `3 ms` 3-lane traffic-cop router (`router_model.py`) and cost-vs-accuracy trade-off sweep (`sweep_pareto_tokenomics.py`).
- **Licenses:** Source code, graders, router, and all [`Qwen3.5-4B-SGWealth`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth) weights are licensed under [**Apache-2.0**](LICENSE); benchmark dataset files are under **`CC-BY-SA-4.0`** (see [**`DATA_LICENSE.md`**](DATA_LICENSE.md) for public MAS/ABS/SGX sources and Singapore Banking Act s.47 privacy compliance). Independent open research release; not affiliated with MAS, ABS, SGX, or any bank.

---

## 📖 Citation

```bibtex
@misc{sgwealthbench2026,
  title  = {SGWealthBench: An Open Singapore Banking Compliance and Financial PDF Benchmark},
  author = {SGWealthBench Contributors},
  year   = {2026},
  url    = {https://github.com/scholarstree/sg-wealth-bench}
}
```
