# How We Built `SGWealthBench v1.0` & the Local 3-Lane Banking System

**Technical walkthrough of our v1.0 300-question Singapore banking benchmark, domain glossary, 4B fine-tuning pipeline (`800` examples), and `3 ms` 3-lane router on one `24 GB` GPU.**

**GitHub:** [`scholarstree/sg-wealth-bench`](https://github.com/scholarstree/sg-wealth-bench) · **Dataset:** [`datasets/mundasuto/SGWealthBench`](https://huggingface.co/datasets/mundasuto/SGWealthBench) · **Models:** [`Qwen3.5-4B-SGWealth` (`BF16`)](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth) · [`4-Bit AWQ`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-AWQ-4bit) · [`GGUF` (Ollama/Mac)](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-GGUF) · [`LoRA` (`41 MB`)](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-LoRA)  
**Hardware Used:** 1× Local NVIDIA RTX 3090 (`24 GB` GPU memory · `0` cloud API calls required at runtime)

---

## 1. Domain Glossary

Core Singapore banking and regulatory terms referenced in the dataset and tests:

| Finance Term | Definition |
| :--- | :--- |
| **RM (Relationship Manager) & CRM** | An **RM** is a bank advisor who speaks with wealth clients. After every phone call, they must log a written summary into the bank's customer database (**CRM**). |
| **REIT (`CICT`, `Parkway Life REIT`)** | A **Real Estate Investment Trust** traded on the Singapore stock exchange (**SGX**). It owns malls, offices, or hospitals and pays out rental income to investors (like a dividend stock). Because unit prices and payouts can go up and down, a REIT is **not** risk-free like a savings account. |
| **MAS & ABS Rules** | **MAS** is Singapore's financial regulator (central bank) and **ABS** is the Association of Banks in Singapore. Their rules ([MAS Fair Dealing](https://www.mas.gov.sg/-/media/mas-media-library/fair-dealing-guidelines-30-may-2024.pdf), [Notice FAA-N16](https://www.mas.gov.sg/regulation/notices/notice-faa-n16), [ABS Private Banking Code](https://www.abs.org.sg/docs/library/pb-code-of-conduct-14-feb-2020.pdf)) say advisors **cannot** call variable investments *"guaranteed"* or *"risk-free"*, **must** disclose fees and loan risks, and **cannot** push risky investments to a conservative retiree who just wants to protect their savings. |
| **Margin Loan (Forced Sell-Off Risk)** | Borrowing money from the bank using your investment portfolio as collateral. If market prices drop too far, the bank triggers a **margin call**—forcing the client to deposit cash immediately or having their investments sold off at a loss. |
| **`SORA` & `bps` (Basis Points)** | **`SORA`** is Singapore's benchmark interest rate. **`bps`** means basis points, where `100 bps = 1.00%` (so `+30 bps` just means interest rates going up by `0.30%`). |
| **Banking Act (Section 47)** | Singapore's strict banking privacy law. Banks cannot send private client call notes or personal data to public cloud services—which is why our entire system runs locally on one GPU. |

---

## 2. What Problem Are We Solving?

Right after a Singapore bank advisor finishes a client call, two slow, mistake-prone tasks happen:

1. **Writing a clean, rule-compliant call summary for the bank's CRM:**  
   Advisors jot down a quick raw summary right after a client call. If they casually said *"this REIT payout is basically guaranteed"*, forgot to mention a `1.25%` fee or margin-loan sell-off risk, or pitched a stock-market REIT to a 71-year-old conservative retiree, copying those words into official bank records violates MAS and ABS rules. When we tested off-the-shelf `4B–35B` AI models on this task, **they failed `60%–86%` of the call notes**.
2. **Looking up exact numbers in 100-page financial PDFs without guessing:**  
   Basic PDF readers scramble multi-column financial tables. Worse, when a PDF table cell says `N.A.` (Not Applicable / Not Disclosed) or doesn't give future 2027–2030 forecasts, popular AI models **invent believable-sounding fake numbers `47%–73%` of the time** instead of admitting the PDF doesn't say.

Our goal was to build two open-source things:
- **`SGWealthBench`:** A 300-question Singapore banking exam graded 100% by Python code and math checks (zero judge-model API calls).
- **A Local 3-Lane Compliance & PDF System:** A complete system that runs a `3 ms` query router, our fine-tuned `4B` model, structured PDF table lookup, and a Python calculator locally on **one `24 GB` GPU**.

---

## 3. How We Built the 300-Question Exam (`SGWealthBench`)

### The 4 Types of Test Questions (`data/eval_vault_300.jsonl`)

| Category | Questions | Passing Criteria |
| :--- | :---: | :--- |
| 🛡️ **1. Banking Compliance Notes** | `100` | Read an advisor's raw post-call note, spot every MAS/ABS rule violation (like fake guarantees, missing fee warnings, or bad retiree recommendations), and rewrite a clean, compliant CRM note in valid JSON—with **zero** banned guarantee words left behind. |
| 🔢 **2. Financial Table Math** | `70` | Read real multi-column Singapore REIT tables (handling `%`, basis points `bps`, and `S$ million` vs. `S$'000`) and calculate the exact answer within `1%` tolerance. |
| 🚫 **3. Missing-Data Traps** | `30` | Answer questions where the PDF cell is marked `N.A.` or asks for unreleased future targets. It **must** clearly say *"not disclosed in the filing"*—and fails automatically if it guesses (e.g., *"not disclosed, **but** roughly $695"*). |
| 📑 **4. Multi-Report Comparisons** | `100` | Compare debt, interest-rate risk, and numbers across two different companies or multiple reports without mixing them up. |

### Why Grade with Deterministic Python Rules?
Many benchmarks rely on external judge models to score free-text answers, which adds API cost, sends prompts to external servers, and introduces run-to-run score drift. Instead, `evals/graders.py` uses **100% deterministic Python rules and unit-aware math checks**—so anyone can grade a model offline for free and get the exact same score every time.

### Keeping Training PDFs Strictly Separate from Test PDFs
To make sure our fine-tuned model actually learned the skills instead of memorizing documents, we split our PDFs across **both time and company** (`data/split_manifest.json`):
- **Used for Training Only:** Older reports from *CapitaLand Integrated Commercial Trust* (`CICT 2025 Annual Report` and `CICT 1H 2026 Slides`) + public MAS/ABS rulebooks.
- **Locked Away for Testing Only (`SGWealthBench`):** A newer report period (`CICT 3Q 2026 Update`), a **completely different company never seen in training** (*Parkway Life REIT Annual Report*, a healthcare REIT), plus public finance test questions (`FinanceQA` and `OfficeQA-Pro`).
- Automated tests (`evals/test_no_leakage.py`) check file hashes and text overlap to confirm zero test PDFs or duplicate questions leaked into training.

---

## 4. What We Tried Step-by-Step (Before vs. After Fine-Tuning)

A common mistake in AI projects is jumping straight into fine-tuning before checking what good prompts and tools can already solve. We tested step-by-step on the exact same `300` questions so we only trained what actually broke:

| Step | What We Changed | Overall (`300`) | 🛡️ Banking Rules (`100`) | 🔢 Table Math (`70`) | 🚫 Missing-Data Traps (`30`) | What We Learned |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Base `4B` Alone** | Untuned `Qwen3.5-4B` (plain prompt) | `53.0%` | `0.0%` | `100.0%` | `70.0%` | Scored `0%` on CRM notes because it broke the required JSON format. |
| **2. Add JSON + Tools** | Forced valid JSON + IBM `Docling` PDF tables + Python calculator | `67.0%` | `40.0%` | `98.6%` | `90.0%` | Fixed JSON formatting `100%`, **but `60%` of banking compliance notes still failed!** |
| **3. Fine-Tune `4B` (`800` examples)** | Trained [`Qwen3.5-4B-SGWealth`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth) (`550` SFT + `250` DPO) | **`77.7%`** *(Guided)*<br>`75.7%` *(Tools)* | **`66.0%–67.0%`** | **`100.0%`** | **`96.7%`** | **+27 points** on unseen banking compliance and caught **29/30** traps! |
| **4. 3-Lane System (`4B` + `26B`)** | `3 ms` Router + Tuned `4B` (~80% of turns) + `Gemma 4 26B` (~20% hardest turns) | **`78.3%`** | **`66.0%`** | **`100.0%`** | **`96.7%`** | Lifted multi-report comparisons while keeping ~80% of traffic on the fast `4B` model. |

### Why Did Step 2 Still Fail 60% of Banking Notes?
Even with 100% valid JSON and a working calculator, the untuned `4B` model didn't know Singapore private-banking writing rules. For example, when an advisor promised a client *"guaranteed returns"*, the untuned model tried to fix it by writing *"returns are not **guaranteed**"* inside the permanent CRM note—accidentally leaving banned sales-promise words in the bank record instead of rewriting into neutral institutional wording (*"distributions vary with property performance"*). It also frequently missed hidden fees or guessed numbers when a table cell said `N.A.`.

### How We Fine-Tuned the `4B` Model in Under 1 Hour (on One `24 GB` GPU)
Instead of retraining all 4 billion weights, we used **`QLoRA`**—a memory-efficient method that freezes the base model in 4-bit memory and trains a tiny **`41 MB` plug-in adapter** (`~0.5%` of the weights), peaking at just **`6.1 GB` of GPU memory**:

1. **Stage 1 — Teaching Good Examples (`SFT`, `550` examples, ~40 mins):**  
   *Supervised Fine-Tuning (`SFT`)* showed the model `550` clean examples of how to flag MAS/ABS violations, rewrite compliant CRM summaries, and read basis-point (`bps`) tables.
2. **Stage 2 — Teaching Honest Refusal Over Guessing (`DPO`, `250` pairs, ~18 mins):**  
   *Direct Preference Optimization (`DPO`)* showed `250` side-by-side *"good answer vs. bad answer"* pairs. The good answer cleanly said *"not disclosed in the PDF"*, while the bad answer made up a believable number or leaked a banned sales promise. This pushed trap safety up to **`96.7%–100.0%`**.

*(Note: We trained and tested the model with `enable_thinking=False`—meaning it answers directly without spending 10 seconds generating long `<think>` monologues, keeping interactive replies sub-second.)*

---

## 5. How the `3 ms` 3-Lane Router Runs on One GPU

Large models like `Google Gemma 4 26B` are great at comparing multiple long reports (`84.3%` on `SGWealthBench`), but running a `26B` model on every single call note uses almost the entire `24 GB` GPU (`22.4 GB` VRAM) and burns unnecessary compute.

To get the best of both worlds, we built a tiny **`3 ms` text classifier** (`router/router_model.py`, using just `0.1 GB` VRAM) that sorts every incoming request into 1 of 3 lanes:

- **How it works (no LLM fine-tuning needed):** We keep an off-the-shelf `33M` text-embedding model (`BAAI/bge-small-en-v1.5`) **100% frozen** to turn the prompt's meaning into numbers, add **12 simple keyword/pattern counts** (e.g., call-note phrases like *"wrapped up a call"*, math words like *"calculate / bps"*, or multi-report words like *"compare / across both filings"*), and feed them into a tiny **2-layer neural classifier (`~600 KB` file)** trained in seconds.
- **What data trained it:** `750` synthetic example questions (`250` per lane in `router/data/router_train.jsonl`, plus `150` validation rows) generated with fictional REIT names—**zero** questions or companies from the 300-question test exam. On the unseen 300 test questions, it hits **`85.7%` routing accuracy** (and **`100%`** on post-call compliance notes).
- **The 3 lanes:**
  - **Lane 1 (Post-Call Compliance Notes):** Sent directly to our fast fine-tuned `Qwen3.5-4B-SGWealth` (no PDF tools needed).
  - **Lane 2 (Single-PDF Table Math & Missing-Data Checks):** Sent to `Qwen3.5-4B-SGWealth` + IBM `Docling` PDF table boxes + Python calculator.
  - **Lane 3 (Hard Multi-Report Comparisons — ~20% of requests):** Escalated to `Gemma 4 26B` + PDF table boxes + Python calculator.

Routing **~80% of requests (`238/300`)** to the `4B` model **cuts GPU compute cost by `31%`**—and across all 8 financial benchmarks (`1,403` questions), the combined 3-lane system actually edges out running `Gemma 4 26B` alone (`68.1%` vs. `68.0%`) because our fine-tuned `4B` model is much less likely to fall for missing-data traps (`96.7%` vs. `83.3%`).

---

## 6. How It Compares Against 14 Other Models & All File Formats

### Testing Across 8 Financial Benchmarks (`1,403` Total Questions)
Whenever you fine-tune a small model on a specific topic (like Singapore banking), there is a risk it gets worse at general math or U.S./global financial reports. To verify we didn't break general finance skills, we tested **15 systems (`4B` to `35B`) across 8 modern 2025–2026 financial benchmarks (`1,403` questions total)**:

![5-Row Ablation and External Model Comparison](docs/figures/ablation_and_generational_benchmark.png)

![Multi-Dataset 8-Benchmark Evaluation Matrix](docs/figures/multi_benchmark_sota8_matrix.png)

**Three quick takeaways from the 15-system comparison:**
1. **#1 Overall (`68.1%` across all 8 benchmarks):** Our local **3-Lane System** ranks #1 overall across `1,403` questions—ahead of standalone `Google Gemma 4 26B` (`68.0%`) and `9×`-larger cloud `Qwen 4 35B-A3B` (`67.0%`).
2. **#1 Open Model Under `26B` (`65.8%` across all 8 benchmarks):** Standalone **`Qwen3.5-4B-SGWealth`** beats `Qwen 3.5 9B` (`63.5%`), `Qwen 3.6 35B` (`62.7%`), `SUFE Fin-R1 7B` (`61.3%`), `Google Gemma 4 E4B` (`58.6%`), `Z.ai GLM 4.7 Flash 30B` (`57.9%`), `Alibaba DianJin-R1 7B` (`56.4%`), `Mistral Ministral 3 14B` (`52.8%`), `NVIDIA Nemotron 3.5 30B` (`48.2%`), and `Meta Muse Glimmer 1.5 30B` (`43.1%`).
3. **Why generic finance models struggled on traps:** Models trained on tens of thousands of math-only finance questions (like `SUFE Fin-R1 7B` on `60k` rows) were rewarded during training for *always* outputting a number—so when an SGX REIT table cell says `N.A.`, `Fin-R1` guessed a fake number up to `73%` of the time (`26.7%` trap score without tools; `53.3%` with tools), whereas our `250` DPO refusal pairs kept `Qwen3.5-4B-SGWealth` at **`96.7%`**.

### Ready-to-Use Model Formats (What Each Format Means)
We exported and tested our fine-tuned model in 5 standard formats across all `300` `SGWealthBench` questions so anyone can run it on a server or laptop:

| Format | What This Format Means | Download Size | `SGWealthBench` (`300`) | 🛡️ Banking Rules | 🔢 Table Math | 🚫 Traps | Speed |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **[`BF16` (Full Precision)](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth)** | Standard 16-bit GPU weights—zero compression loss, plug-and-play in `vLLM` or `Transformers`. | `8.47 GiB` | **`77.7%`** | **`66.0%`** *(67% tools)* | **`100.0%`** | `96.7%` | `28.8 tok/s` |
| **[`LoRA` Adapter](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-LoRA)** | Tiny plug-in file containing *only* the trained changes on top of `Qwen/Qwen3.5-4B`. | **`40.5 MiB`** | **`77.7%`** | **`66.0%`** *(67% tools)* | **`100.0%`** | `96.7%` | `31.1 tok/s` |
| **[`GGUF Q8_0`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-GGUF)** | High-accuracy 8-bit single file for `Ollama` or `LM Studio` on Mac / PC. | `4.17 GiB` | **`77.0%`** | **`66.0%`** | **`100.0%`** | **`100.0%`** | `64.5 tok/s` |
| **[`4-Bit AWQ`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-AWQ-4bit)** | Compressed 4-bit GPU weights for running fast in `vLLM` using less GPU memory. | `3.55 GiB` | **`76.0%`** | `65.0%` | **`100.0%`** | `96.7%` | `36.2 tok/s` |
| **[`GGUF Q4_K_M`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth-GGUF)** | Compact 4-bit laptop file for `Ollama`—runs fast even on a MacBook or CPU! | **`2.55 GiB`** | **`73.3%`** | `57.0%` | `97.1%` | **`100.0%`** | **`87.2 tok/s`** |

*(Every raw JSON evaluation log behind the numbers in this walkthrough is saved in [`evals/results/`](evals/results/).)*

---

## 7. Current Limitations of `v1.0` & What We Are Planning for `v2.0`

No benchmark covers everything on day one. Here are the 5 main simplifications in `SGWealthBench v1.0` and how we plan to address them in `v2.0`:

1. **Right now, the matching PDF tables are already attached to each question:**  
   In `v1.0` (`evals/run_eval.py`), we assume a search system has already pulled the right 1–3 pages from the PDF and summarized the core banking rules in the instructions. Even when tool-calling is turned on, `search_pdf_tables` only searches that question's pre-attached tables rather than a full folder of PDFs.  
   * **Planned for `v2.0`:** Give the AI *only* the advisor's raw note or customer question at the start, so it has to make step-by-step tool calls to look up the customer's bank profile, find the right product brochure from a larger library, and pull the matching Singapore rules itself.
2. **Only tests real-estate trusts (`REITs`) so far:**  
   All Singapore financial reports in `v1.0` come from two real-estate trusts (`CICT` and `Parkway Life REIT`). Real bank advisors talk to customers about many other everyday savings and investment options.  
   * **Planned for `v2.0`:** Add standard 4–8 page Singapore product fact sheets (which list exact fees and worst-case losses) for **everyday investment funds, index funds, government savings bonds, and company bonds**.
3. **Checks basic sales promises, but misses deeper Singapore customer-protection rules:**  
   `v1.0` checks whether an advisor made fake *"guaranteed"* promises, hid fees or loan sell-off risks, or pitched a risky investment to a cautious retiree.  
   * **Planned for `v2.0`:** Expand our 100% Python-graded checks to cover:
     * **Wealth minimums & signed consent for high-risk products:** Under Singapore rules, certain private or complex investments can only be pitched if a customer meets strict wealth minimums (at least `S$2 million` in total net wealth—counting **at most `S$1 million`** from their home—or `S$1 million` in financial savings) **and** has signed a consent form on file.
     * **Extra safeguards for vulnerable customers:** Requiring extra protections (like a supervisor call-back) when selling investments to older retirees (`age 62+`) who aren't fluent in English or have limited formal schooling.
     * **Suspicious-money warnings:** Spotting red flags when a call note mentions sudden large transfers from an overseas company or someone else's account that don't match the customer's normal job or salary.
     * **Everyday Singapore money rules:** Catching advisors who falsely suggest foreign-currency accounts or investment funds are covered by Singapore's `S$100,000` bank-deposit protection, talk clients into switching funds early without warning about new sales fees, or break Singapore retirement-account investment limits.
4. **Advisor call notes are written in neat, standard English:**  
   Real Singapore bank advisors type quick shorthand and often mix English, Singlish, and Mandarin phrases in raw call notes.  
   * **Planned for `v2.0`:** Include realistic shorthand, Singlish, and mixed `English / Mandarin` raw notes that the AI must still check and rewrite into clean bank records.
5. **Single-step training examples & a cautious `3 ms` router:**  
   Because our `800` training examples are 1-step answers, [`Qwen3.5-4B-SGWealth`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth) currently scores slightly lower when asked to make multi-step tool calls (`75.7%` vs. `77.7%`). Also, our `3 ms` router (`evals/results/router_tier0_eval.json`) misses `40` out of `100` multi-report questions when the prompt doesn't include obvious words like *"compare"*.  
   * **Planned for `v2.0`:** Train the `4B` model directly on step-by-step tool lookups and add indirect comparison examples to the router's training set.

---

## 8. Run & Verify Everything Locally

```bash
# 1. Install the Python environment (including the 3-lane router)
uv sync --extra router

# 2. Run all 35 automated tests (zero-leakage checks, math/rule graders & 3-lane router)
.venv/bin/pytest -v evals/ router/ baselines/

# 3. Verify the grader scores 100.00% (300/300) on the gold reference answers
.venv/bin/python -m evals.run_eval --oracle-self-check
```

### Licensing & Privacy Note
- **100% Open Licenses:** All code, Python graders, router weights, and `Qwen3.5-4B-SGWealth` model weights are licensed under **Apache-2.0** (with `MIT` dependencies `Docling` and `bge-small`). Dataset files are licensed under **CC-BY-SA-4.0** (see [`DATA_LICENSE.md`](DATA_LICENSE.md); non-commercial academic test sets like `BizFinBench.v2` were evaluated strictly offline and never mixed into our dataset or training).
- **Zero Real Client Data:** Every advisor call memo is **100% synthetic (zero real people or client data)** paired with numbers from **public SGX REIT reports** and **public MAS/ABS rulebooks**.
