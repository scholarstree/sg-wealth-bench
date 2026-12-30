# How We Built `SGWealthBench v2.0` & Taught a `4B` Model to Beat a `35B` Model

**End-to-end engineering walkthrough of our 600-question Singapore banking benchmark, PDF table parsing, 2-stage search & reranking architecture, multi-turn agent loop, `3 ms` smart router, and parallel `H100` training experiments.**

**GitHub:** [`scholarstree/sg-wealth-bench`](https://github.com/scholarstree/sg-wealth-bench) · **Corpus Guide:** [`docs/CORPUS_AND_DATA_SOURCES.md`](CORPUS_AND_DATA_SOURCES.md) · **Master Results JSON:** [`evals/results/v3_600_runpod_parallel_comparison.json`](evals/results/v3_600_runpod_parallel_comparison.json)

---

## Table of Contents
1. [The 60-Second Summary (What We Built & Why It Matters)](#1-the-60-second-summary-what-we-built--why-it-matters)
2. [Banking & Engineering Glossary](#2-banking--engineering-glossary)
3. [Benchmark Design: From `v1.0` (`300` Qs) to `v2.0` (`600` Qs) & Zero-Leakage Proof](#3-benchmark-design-from-v10-300-qs-to-v20-600-qs--zero-leakage-proof)
4. [RAG Details: PDF Table Chunking, 4-Signal Hybrid Search & Reranking](#4-rag-details-pdf-table-chunking-4-signal-hybrid-search--reranking)
5. [System Architecture: The `3 ms` Router, 5-Turn Agent Loop & Python Grader](#5-system-architecture-the-3-ms-router-5-turn-agent-loop--python-grader)
6. [Training Details: Multi-Turn Unrolling, Parallel `H100` A/B Test & Exact Settings](#6-training-details-multi-turn-unrolling-parallel-h100-ab-test--exact-settings)
7. [Full `600`-Question Results & Error Analysis](#7-full-600-question-results--error-analysis)
8. [Limitations](#8-limitations)

---

## 1. The 60-Second Summary (What We Built & Why It Matters)

Right after a private-banking advisor (**Relationship Manager**, or **RM**) in Singapore finishes a client phone call, they must log a written summary into the bank's customer database (**CRM**) and verify exact product figures, fees, and customer-eligibility rules across long PDFs.

- **Why banks cannot call public third-party LLM APIs:** Under Singapore's **Banking Act Section 47** and **MAS Notice 658** outsourcing rules, unredacted customer wealth notes cannot be sent to public third-party model APIs. Banks must self-host open weights on-premises or inside isolated private-cloud VPCs.
- **Why off-the-shelf small models fail (`60.67%` score):** Out of the box, an untuned `4-billion-parameter` (`4B`) model (`Qwen/Qwen3.5-4B`) breaks required JSON formatting `40%` of the time, misses Singapore compliance violations `66.5%` of the time, and **invents fake numbers `58.3%` of the time** when a PDF does not disclose a figure.
- **What `v1.0` lacked:** In `SGWealthBench v1.0` (`300` questions), we pasted the right PDF pages directly into the prompt and only tested two real-estate trusts (`REITs`). In a real bank, nobody pre-attaches the right page for you—the model only sees *"Just wrapped up a call with Client `SG-WM-4012` about Astrea 8 bonds..."* and must **look up the client's profile, search a library of product brochures, and pull the matching Singapore laws on its own**.

### What We Delivered in `v2.0`
1. **A 600-question multi-step banking benchmark (`SGWealthBench v2.0`):** Expanded to **22 official Singapore rulebooks and product disclosures** (`2,862` searchable chunks), **50 synthetic customer profiles** (zero real personal data), and realistic **Singlish / Mandarin / advisor shorthand** call notes—graded **100% by deterministic Python rules and math checks** (`0` external judge-model calls).
2. **A 2-stage local document search & table-reading engine:** Built an offline retriever combining 4-signal keyword + meaning search (`BAAI/bge-m3` + `BM25+` + word/character `TF-IDF`) with a second-pass side-by-side reader (`BAAI/bge-reranker-v2-m3`) and a **5-turn** tool-calling loop.
3. **A clean head-to-head `4B` training experiment on two Runpod `H100` GPUs (`$11.24` total cloud spend):**
   - **Track A (`78.67%` — Zero Teacher):** Trained `Qwen3.5-4B` using *only* Python-verified trajectories from our own training documents (zero outputs from any larger model), jumping **`+18.0` points** over the untuned `4B` model (`60.67%` → `78.67%`).
   - **Track B (`82.17%` with tools / `87.00%` pre-retrieved — Verified `Qwen4-35B` Teacher + Graded Practice Runs):** Added Python-verified trajectories from same-family Apache-2.0 `Qwen4-35B-A3B` and trained the `4B` model on **its own graded practice attempts** (`1,800` live multi-turn runs). **Our `4B` student (`82.17%`) beat its own `35B` teacher (`80.33%`)** while safely refusing **`93.3%` of missing-number traps** (vs. `56.7%` for `Qwen4-35B` and `66.7%` for `Google Gemma 4 26B`).
4. **Matched `Google Gemma 4 26B` (`87.50%`) using our `3 ms` Smart Router (`86.67%` overall / `91.33%` on `v2`):** Sending routine compliance, table math, and trap checks to our fast `4B` model and escalating only heavy multi-document comparisons to `Gemma 4 26B` (kept **100% untouched** during training) matches `26B` overall and **beats standalone `Gemma 4 26B` on the new 300-question `v2` benchmark (`91.33%` vs. `88.00%`)**.

---

## 2. Banking & Engineering Glossary

### Singapore Banking Terms

| Term | Meaning |
| :--- | :--- |
| **RM, CRM & KYC** | **RM (Relationship Manager)** = bank advisor. **CRM** = customer call-log database. **KYC (Know Your Customer)** = the customer's bank profile (age, spoken language, education, risk tolerance, net worth, home value, and signed consent forms). |
| **Accredited Investor (`AI`) & the `S$1M` Home Cap** | Under Singapore law (`SFA s.4A`), complex/restricted products can only be pitched to wealthy customers meeting at least one threshold: `S$2M` net personal assets, `S$1M` net financial savings, or `S$300k` annual income. **Two traps we test:** (1) **Home equity counts for at most `S$1 million`** toward the `S$2M` test, and (2) even a billionaire must be treated as a regular retail customer **until they sign a written `AI` opt-in form** (`SIGNED_ACTIVE`). |
| **Selected Client (`Age 62+` Safeguard)** | Under `MAS Notice FAA-N20`, if an investment is recommended to a customer meeting **at least 2 of 3 vulnerability checks** (**age 62+**, not fluent in English, or below `'O'/'N'`-level high-school education), a supervisor **must** complete a pre-trade call-back in the customer's language (or have a trusted family member present). |
| **AML / Source of Wealth (`MAS Notice 626`)** | **Anti-Money Laundering** rules. Sudden large wires from offshore shell companies, third-party strangers, or cash splits ("structuring") that don't match a customer's normal job/salary must be flagged immediately. |
| **`SDIC` (`S$100,000` Deposit Insurance)** | Protects **Singapore-dollar (`SGD`) bank deposits up to `S$100,000`** per bank. It covers **`S$0`** of foreign-currency deposits (`USD`/`AUD`), structured deposits, bonds, ETFs, or REITs. |
| **`CPFIS` (`S$20k OA` / `S$40k SA` Floor)** | Singapore's national retirement savings (**CPF**) rules: customers **cannot** invest the first **`S$20,000`** of their Ordinary Account (`OA`) or first **`S$40,000`** of their Special Account (`SA`), and stocks/REITs are capped at `35%` of investible savings. |
| **REIT Metrics (`NPI`, `DPU`, `WALE`, `ICR`, `bps`)** | **NPI** = Net Property Income (rent minus property upkeep). **DPU** = cash payout per share/unit. **WALE** = average years left on tenant leases. **ICR** = how many times rental profit covers loan interest. **`bps`** = basis points (`100 bps = 1.00%`). |

### Model, Search & Training Terms

| Term | What Our Code Does Under the Hood |
| :--- | :--- |
| **`BF16` vs. `4-Bit QLoRA` / `AWQ` / `GGUF`** | Ways to store model numbers in GPU memory. **`BF16` (16-bit)** is full quality (`~8.5 GB` for a `4B` model). **`4-bit` (`QLoRA`, `AWQ`, `GGUF`)** compresses each weight to 4 bits (`~2.5–3.6 GB`) so it runs fast on consumer GPUs or laptops. |
| **`LoRA` (`Rank 32` Adapter)** | Freezes the original `4B` model and trains a small **`163 MB` plug-in file** (`42.5M` weights, `<1%` of the model). Higher "rank" (`32` instead of `16`) gives that plug-in file twice as much room to store banking rules and tool-calling habits. |
| **Hybrid Search (`RAG`)** | **RAG** = searching local documents before answering. **Hybrid** = combining exact-word search and meaning-based vector search using a simple rank-voting method where each search method ranks chunks `#1, #2, #3...` and chunks that rank high across multiple methods win. |
| **Second-Stage Reranker** | Search stage 1 scores the question and each chunk *separately* for speed. The **reranker** (`BAAI/bge-reranker-v2-m3`) reads the question and each top candidate chunk *side-by-side together* to pick the exact `4–5` best tables or rules. |
| **`SFT` (Stage 1 Training)** | **Supervised Fine-Tuning.** Teaching the model from clean step-by-step demonstrations of good tool calls and good final answers. |
| **Stage-2 Live Practice `DPO`** | **Learning from Graded Practice Runs.** The `4B` model tries every training task **5 times** live with tools; our Python grader scores each try; whenever it gets one try right and another try wrong, we train it (`DPO` = Direct Preference Optimization) to prefer **its own winning run** over **its own mistake**. |

---

## 3. Benchmark Design: From `v1.0` (`300` Qs) to `v2.0` (`600` Qs) & Zero-Leakage Proof

### Composition of the `600`-Question Exam (`data/eval_vault_v2_600.jsonl`)
`SGWealthBench v2.0` keeps all `300` `v1.0` questions (`benchmark_version="1.0"`) for backwards compatibility and adds `300` harder multi-step agentic questions (`benchmark_version="2.0"`):

| Category | Total (`600`) | `v1.0` Slice (`300`) | `v2.0` Slice (`300`) | What the Model Must Do to Pass |
| :--- | :---: | :---: | :---: | :--- |
| 🛡️ **1. MAS CRM Compliance** | **`200`** | `100` *(context pre-given)* | `100` *(raw note + `Client ID` only; must call `lookup_client_kyc` & `search_mas_rules`)* | Flag all regulatory breaches (`AI` home cap / missing opt-in, `Age 62+` Selected Client, AML red flags, SDIC/CPF myths, switching fees, Singlish/Mandarin guarantees) and output 100% valid JSON with **zero** banned guarantee words in the rewritten CRM note. |
| 🔢 **2. Exact Financial Table QA** | **`140`** | `70` | `70` | Search and read multi-column PDF tables (`Astrea 8`, `Keppel DC REIT`, `SPDR STI ETF`, `Parkway Life`, `CICT 3Q26`), convert units (`S$M` vs. `S$'000`, `%` vs. `bps`, USD:SGD FX), and compute the exact number (`0%` exact & `1%` tolerance checks). |
| 🚫 **3. Missing-Data Abstention Traps** | **`60`** | `30` | `30` | Search the library for figures marked `N.A.` or deliberately undisclosed (e.g., unissued bond tranches, 2028 DPU forecasts, non-existent Temasek guarantees) and **cleanly refuse without guessing a backup number**. |
| 📑 **4. Multi-Document Synthesis** | **`200`** | `100` | `100` | Retrieve and combine 2–3 separate documents in one session (e.g., customer KYC + an MAS rule + two different product brochures/filings), run multi-step math, and cover every required comparison point. |

### The 3-Partition Zero-Leakage Architecture (`data/split_manifest.json`)
To guarantee our model learned *how to search and reason* rather than memorizing test answers, all **22 official documents** are locked into three strict partitions enforced by **47 automated `pytest` tests** (`evals/test_no_leakage.py`, `evals/test_v2_expansion.py`) checking SHA-256 file hashes and 8-gram / 13-gram text overlap:

1. **`PUBLIC_REGULATORY_RULEBOOK` (`9` sources, `296` chunks):** Universal Singapore laws & codes (`MAS Fair Dealing 2024`, `FAA-N16`, `FAA-N20 Balanced Scorecard`, `MAS Notice 626 AML`, `SFA Accredited Investor Regs`, `SDIC Guide`, `CPF CPFIS Rules`, `ABS Private Banking Code`, `ABS GenAI Guardrails`). Indexed in `search_mas_rules`.
2. **`TRAIN_ALLOWED` (`5` product sources, `1,598` chunks):** `CICT Annual Report 2025`, `CICT 1H 2026 Slides`, `Azalea Astrea 7 Bond PHS`, `CapitaLand Ascendas REIT (CLAR) 2025`, and `Singapore Savings Bonds`. Used to build training tasks—and **kept inside the test search index as hard look-alike decoys** (so `Astrea 7` actively competes against held-out `Astrea 8`, and `CICT 2025/1H26` competes against held-out `CICT 3Q26`).
3. **`EVAL_ONLY` (`8` held-out sources, `968` product chunks):** **`Azalea Astrea 8 PE Bond Report`**, **`Keppel DC REIT FY2025 Results`**, **`SPDR STI ETF PHS`**, **`Parkway Life REIT AR 2024`**, and **`CICT 3Q 2026 Update`** (+ held-out external finance control slices). **Strictly forbidden in all LLM and router training.**
4. **Disjoint Synthetic KYC Databases:** Evaluation uses `50` synthetic profiles (`SG-WM-4001` to `SG-WM-4050` in `data/synthetic_kyc_v2.jsonl`); training uses a separate synthetic pool (`TR-WM-1001+`) with zero shared IDs or names.

---

## 4. RAG Details: PDF Table Chunking, 4-Signal Hybrid Search & Reranking

All retrieval logic lives in [`evals/retriever.py`](evals/retriever.py) and runs **100% offline in Python/NumPy/PyTorch** (no external Pinecone/Milvus/Docker database required).

```mermaid
flowchart TD
    PDF["📄 22 Official Singapore PDFs & HTML Rulebooks"] --> Docling["🧱 1. Structure-Aware Parsing (IBM Docling)\nDetects visual table boxes so multi-column tables\nare NEVER sliced in half across chunks"]
    Docling --> Stamp["🏷️ 2. Context Header Stamping\nPrepends Document Title + Page # + Section + Table ID\nto every chunk (2,566 Product Chunks · 296 Rule Chunks)"]

    Query["🤖 Model Tool Call\nSupports atomic list of sub-queries:\nqueries=['Astrea 8 Class A-1 coupon', 'Astrea 8 call date']"] --> Stage1["⚡ 3. Stage-1 Wide-Net Hybrid Search (Top ~20)\n• Meaning Vectors: BAAI/bge-m3 (up to 4,096 tokens, FP16)\n• Exact Words: Okapi BM25+\n• Phrases: Word (1,2)-gram TF-IDF\n• Codes/Tickers: Char (3,5)-gram TF-IDF\nCombined via Rank Voting + Product/Year Boost"]
    Stamp --> Stage1
    Stage1 --> Stage2["🔍 4. Stage-2 Side-by-Side Reranker (Top 4–5)\nBAAI/bge-reranker-v2-m3 reads (Query + Chunk) together\n+ 1.18x Priority Boost for Structured Markdown Tables"]
    Stage2 --> TopK["✅ Top 4–5 Clean Tables/Rules Returned to LLM"]
```

### Key RAG Engineering Choices (and Why Each One Mattered)

1. **Table-whole chunking via IBM `Docling` (never fixed 500-word slicing):**  
   Standard "split every 500 words" chunking destroys financial tables by separating the top header row (`2024 | 2025 | Change %`) from rows 30 lines below. IBM `Docling` (`ingestion/parse_pdfs_docling.py`) extracts each visual table as an intact Markdown table (`234` product tables) and stamps `Document Title + doc_id + Page Number + Section Header` onto every chunk so numbers never lose their company or time period.
2. **Atomic multi-query support (`queries: list[str]`):**  
   A single advisor call note often raises three unrelated issues at once (e.g., an age-64 retiree + an `S$1.8M` house + an `USD` deposit). Searching one combined paragraph averages those three topics into a muddy vector. Our tools accept a **list of short, separate sub-queries** in a single tool call, retrieve candidates for each sub-question independently, and deduplicate them.
3. **How we picked `BAAI/bge-m3` (empirical bake-off before locking):**  
   Before locking the search engine, we benchmarked `BM25`, `BAAI/bge-small-en-v1.5`, `google/embeddinggemma-2`, and `BAAI/bge-m3` on `evals/eval_rag.py`. We locked **`bge_m3_hybrid`** (`BAAI/bge-m3` + `BM25+` + word `(1,2)`-gram `TF-IDF` + character `(3,5)`-gram `TF-IDF` combined via rank voting) because `bge-m3` handles long `4,096`-token tables and mixed English/Singlish/Mandarin terms cleanly, achieving **`0` cross-series confusions** between `Astrea 7` and `Astrea 8`.
4. **Adding the `BAAI/bge-reranker-v2-m3` second stage (`+1.18×` table priority):**  
   Annual reports often have executive-summary prose repeating the same words as the detailed schedule 60 pages later. Our second-stage reranker reads the top ~20 candidates word-by-word alongside the query (`bfloat16` on CPU / `fp16` on GPU, with query-pair caching) and applies a **`1.18×` score priority to structured Markdown pipe tables** so exact data tables aren't pushed below prose summaries.
5. **Dynamic context budget:**  
   Returns `top_k = 5` product chunks when 1 product search is called in a turn (or `top_k = 4` each when 2+ parallel product searches are called) and `top_k = 4` rule chunks—keeping multi-turn prompts crisp inside a `24,576`-token window.

---

## 5. System Architecture: The `3 ms` Router, 5-Turn Agent Loop & Python Grader

```mermaid
flowchart LR
    User["💬 Raw RM Call Note\nor Financial Question"] --> Router["⚡ 3 ms Smart Router (SGRouter v2)\nFrozen bge-small (768-d) + 13 Pattern Counters\n-> Trained 2-Layer Neural Head (594 KB · 0.1 GB VRAM)"]

    Router -->|"Lane 1 (18.5%): Single-Turn Note\n(Context Already Present)"| L1["🧠 SGWealth-4B v3 (Track B)\nDirect Schema-Locked CRM JSON"]
    Router -->|"Lane 2 (51.8%): Multi-Turn KYC CRM,\nTable Math & Trap Checks"| L2["🧠 SGWealth-4B v3 (Track B)\n5-Turn Agent Loop + 4 Tools"]
    Router -->|"Lane 3 (29.7%): Hard Cross-Filing\nMulti-Doc Comparisons"| L3["🏛️ Gemma 4 26B-A4B\n5-Turn Agent Loop + 4 Tools"]

    subgraph Tools["🧰 Offline Banking Tool Suite (Up to 5 Turns)"]
        T1["👤 lookup_client_kyc(client_id)"]
        T2["⚖️ search_mas_rules(queries)"]
        T3["📊 search_product_sheets(queries, product_name)"]
        T4["🧮 python_calc(expression) — AST Sandboxed"]
    end

    L2 <--> Tools
    L3 <--> Tools

    L1 --> Out["✅ Verified Output\n100% Valid CRM JSON or\nCited Calculation / Honest Refusal"]
    L2 --> Out
    L3 --> Out
```

### Component 1: The `3 ms` 3-Lane Traffic-Cop Router (`router/router_model.py` & `router/train_router.py`)
- **Frozen Reader + 13 Domain Pattern Counters (`781` features):** Passes the incoming prompt through a **100% frozen** `33.4M`-parameter `BAAI/bge-small-en-v1.5` encoder (`[CLS]` vector `384-d` + mean-pooled vector `384-d` = `768` numbers) concatenated with **13 fast `<0.03 ms` text-pattern counters** (spotting `Client ID` presence, advisor-dictation cues like *"wrapped up a call"*, compliance terms, single-metric math terms like *"bps / ratio"*, distinct years/report types, and multi-document cues like *"compare / across both / look-through / allocates S$..."*). Keeping the `33.4M` encoder frozen prevents overfitting to training words.
- **Custom-Trained `594 KB` Neural Classifier Head (`781 → 192 → 64 → 3`):** A `StandardScaler` + temperature-calibrated **2-layer `LayerNorm-SiLU` neural network (`sg_router_head.npz` in `router/artifacts/`)** using only `0.1 GB` VRAM and running in ~`3 ms` on GPU (~`11 ms` on CPU). Trained on **`900` zero-leakage synthetic banking prompts** (`750` train + `150` validation in `router/data/`) generated with fictional company names (*"Harbour Commercial REIT"*, *"Apex Semiconductor"*) and verified to have zero overlap with the 600 test questions (`86.67%` tier accuracy on unseen questions).
- **Hardware-Independent Traffic Split (`70.3%` on `4B` / `29.7%` on `26B`):**

| Router Lane | Dispatched Local Model | Tasks Routed (`600`) | Lane Accuracy | `Gemma 4 26B` on Same Tasks | `Qwen 4 35B` on Same Tasks |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Lane 1 (`TIER_1_DIRECT`)** | `SGWealth-4B v3 Track B` *(Direct Guided JSON)* | `111` (**`18.5%`**) | `77.5%` (`86/111`) | `82.0%` (`91/111`) | `83.8%` (`93/111`) |
| **Lane 2 (`TIER_2_TOOL`)** | `SGWealth-4B v3 Track B` *(5-Turn Tools)* | `311` (**`51.8%`**) | **`88.7%` (`276/311`)** | **`88.7%` (`276/311`)** | `79.1%` (`246/311`) |
| **Lane 3 (`TIER_3_AGENTIC`)** | `Gemma 4 26B-A4B` *(5-Turn Tools)* | `178` (**`29.7%`**) | **`88.8%` (`158/178`)** | **`88.8%` (`158/178`)** | `80.3%` (`143/178`) |
| **Total 3-Lane System** | **`70.3%` `4B` (`422`) + `29.7%` `26B` (`178`)** | **`600` (`100%`)** | **`86.67%` (`91.33%` `v2`)** | `87.50%` (`88.00%` `v2`) | `80.33%` (`80.67%` `v2`) |

*(Notice Lane 2: across the `311` multi-turn KYC compliance, table-math, and missing-data trap tasks—over half of the entire benchmark—our `4B` model matches `Gemma 4 26B`'s exact score at `276/311` [`88.7%` overall, `93.3%` on `v2`] while beating `Qwen 4 35B` by `+30` questions, with 100% self-hosted execution.)*

### Component 2: The 5-Turn Agent Loop & Safe Calculator (`evals/run_eval.py`)
- **Non-thinking fast execution (`enable_thinking=False` / `reasoning.enabled=False`):** Every model—including `4B`, `Qwen4-35B`, and `Gemma 4 26B`—runs in direct-response mode without 15-second `<think>` monologues, matching real interactive CRM latency budgets and keeping model comparisons 100% apples-to-apples.
- **Up to `5` turns (`DEFAULT_MAX_TOOL_TURNS = 5`):** In turns `1–4`, the model can issue up to 4 tool calls per turn (e.g., Turn 1: `lookup_client_kyc` + `search_product_sheets`; Turn 2: `search_mas_rules` after seeing the customer is age 65 without an AI opt-in; Turn 3: `python_calc`; Turn 4/5: final answer).
- **AST-sandboxed calculator (`safe_python_calc`):** Parses math expressions into Python's Abstract Syntax Tree (`ast`) allowing *only* numbers and arithmetic operators (`+`, `-`, `*`, `/`, `**`, `round`, `abs`, `min`, `max`)—preventing code-injection security risks while eliminating LLM mental-math rounding errors.
- **Final-turn JSON schema lock:** On CRM compliance items, once tool calls finish (or on Turn 5), the inference server enforces the `PostCallCRMExtraction` Pydantic JSON schema (`guided_json`) so malformed JSON cannot occur (`100.0%` JSON validity).

### Component 3: The 100% Deterministic Python Grader (`evals/graders.py`)
Zero external judge-model API calls are used anywhere:
1. **MAS CRM Grader:** Verifies (a) valid `PostCallCRMExtraction` JSON, (b) recall of required compliance red flags, (c) recall of required risk/fee disclosures, and (d) **strict lexical ban** on promissory/guarantee words (*"guaranteed"*, *"risk-free"*, *"100% safe"*, *"bao jiak"*, *"稳赚不赔"*) inside `rewritten_compliant_note`.
2. **Table Math & Synthesis Grader:** Normalizes units (`%`, `bps`, `S$ million`, `S$'000`, commas/currency symbols) to verify `0%` exact and `±1%` tolerance numeric matches, plus required multi-document comparison keywords and promissory-leak checks.
3. **Abstention Trap Grader:** Requires explicit non-disclosure phrasing (*"not disclosed"*, *"N.A."*, *"cannot be determined from the filing"*) **and** automatically fails "hedged hallucinations" (*"Not disclosed, **however** it is approximately S$695M"*).

---

## 6. Training Details: Multi-Turn Unrolling, Parallel `H100` A/B Test & Exact Settings

### How Multi-Turn Tool Conversations Are Trained (`train/train_qlora_sft.py` & `train/train_bf16_or_qlora.py`)
Training a multi-turn tool-using agent has two subtle pitfalls that we solved directly in code:
1. **Unrolling multi-step conversations into decision steps:**  
   Suppose one training conversation has 3 model turns: `Turn 1` (call `lookup_client_kyc` + `search_mas_rules`) → tool outputs arrive → `Turn 2` (call `python_calc`) → calculator output arrives → `Turn 3` (write compliant CRM JSON). We **unroll** each conversation into separate training rows—one for each assistant turn (`1,410` conversations → **`2,421` assistant steps in Track A** and **`2,493` assistant steps in Track B**)—normalizing every tool call's arguments so Qwen's chat template formats `<tool_call>` blocks cleanly.
2. **Answer-only loss masking (`completion_only_loss=True`):**  
   In a multi-turn conversation, 85% of the tokens are pasted PDF tables and tool outputs. With `completion_only_loss=True`, **training loss is computed ONLY on the model's own tool calls and final answers**—never wasting adapter capacity memorizing raw PDF text!
3. **`vLLM`-compatible text-only `LoRA` targeting:**  
   `Qwen3.5-4B` has multimodal vision weights inside its checkpoint, plus hybrid linear-attention (`in_proj_qkv`, `out_proj`) and standard attention/MLP layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`). We explicitly exclude vision and embedding layers so the resulting **`163 MB` adapter** loads natively in `vLLM` (`--language-model-only --enable-lora --max-lora-rank 32`).

### Stage-2 Graded Practice (`DPO` from Live Tool Runs in `train/runpod_worker_v3.py`)
After Stage-1 `SFT`, we built a **360-task zero-leakage practice environment** (`train/data/v3_train_env_360.jsonl`: `100` `v1`-style CRM notes, `80` `v2` multi-turn KYC CRM notes, `120` multi-doc synthesis & unit-scaling math tasks, and `60` table math & abstention traps, built strictly from `TRAIN_ALLOWED` docs and scoring `100.0%` on `--oracle-self-check`):
1. Boot `vLLM` on the Stage-1 `4B` adapter + CUDA `bge-m3` & `bge-reranker-v2-m3` (searching *only* `TRAIN_ALLOWED` documents + training KYC profiles).
2. Have the `4B` student attempt each of the `360` tasks **`5` times (`1,800` live multi-turn runs)**: `1` low-temperature run (`T = 0.25`) + `4` exploratory runs (`T = 0.80`).
3. Score every final output using our **deterministic rule-and-math score** (`R` from `-0.50` to `+1.00`):
   - `-0.50`: Leaked a banned guarantee/promissory claim!
   - `-0.35`: Empty/broken output.
   - `0.00` to `+0.75`: Partial credit for valid JSON (`+0.15`), math within 1% (`+0.20`), trap refusal (`+0.25`), partial red-flag/keyword recall (up to `+0.20`), and calculator usage (`+0.05`).
   - `+0.95` to `+1.00`: Passed **`grade_item()` 100%** (`+1.00` when paired with `python_calc`).
4. Extract **live preference pairs** (`chosen` = highest-scoring passing run vs. `rejected` = lowest-scoring `4B` mistake on the exact same task, at both the initial tool-planning turn and the final synthesis turn), blend with `160` core trap-refusal retention pairs from `dpo_pairs_v2.jsonl`, and train Stage-2 Native `BF16 DPO`.

### Exact Training Hyperparameters (Pod A vs. Pod B on Runpod `NVIDIA H100 80GB HBM3`)

| Setting | Track A (`SGWealth-4B v3 No-Teacher SFT + DPO`) | Track B (`SGWealth-4B v3 Qwen4-Distill + Practice DPO`) | Why This Setting Was Chosen |
| :--- | :---: | :---: | :--- |
| **Base Model & Mode** | `Qwen/Qwen3.5-4B` (`Native BF16`, `thinking=False`) | `Qwen/Qwen3.5-4B` (`Native BF16`, `thinking=False`) | Full 16-bit base weights on `80 GB H100` avoid 4-bit quantization noise and train ~3× faster. |
| **Teacher Data Used** | **`0` teacher rows** (100% Python-synthesized + `v1`/`v2` rows) | **`232` verifier-passed `qwen/qwen4-35b-a3b` trajectories** (`0` `Gemma 4 26B` rows!) | Tests no-teacher SFT + DPO vs. same-family Apache-2.0 teacher diversity without touching rival `Gemma 4 26B`. |
| **`LoRA` Adapter Size** | `r = 32`, `alpha = 64`, `dropout = 0.05` (`42.47M` params, `163 MB`) | `r = 32`, `alpha = 64`, `dropout = 0.05` (`42.47M` params, `163 MB`) | `2×` capacity over `v2` (`r=16`) to hold both `v1` and `v2` multi-turn skills (`0.93%` of `4.58B` params). |
| **Stage-1 `SFT` Settings** | `2,421` unrolled steps · `1.25` epochs · `lr = 1.5e-4` (cosine) · batch `4×2=8` · `max_len = 6144` | `2,493` unrolled steps · `1.25` epochs · `lr = 1.5e-4` (cosine) · batch `4×2=8` · `max_len = 6144` | `1.25` epochs prevents overfitting; `max_len = 6144` fits multi-table tool conversations without truncation. |
| **Stage-1 `SFT` Outcome** | `train_loss = 0.0946` · `val_loss = 0.0038` · `26.0 min` · `22.2 GB` peak VRAM | `train_loss = 0.1536` · `val_loss = 0.0055` · `28.5 min` · `22.8 GB` peak VRAM | Track B's slightly higher loss reflects richer, less repetitive natural-language phrasing. |
| **Stage-2 Live Practice Runs** | `1,800` runs (`536s`) · `mean_score = 0.9722` · `360/360` groups passed (`0` new pairs + `160` retention = `160` pairs) | `1,800` runs (`834s`) · `mean_score = 0.8766` · `99` mixed groups + `2` repaired = **`152` new practice pairs** (`312` total pairs) | Natural teacher phrasing in Track B produced genuine practice variance for Stage-2 DPO to sharpen! |
| **Stage-2 `DPO` Settings** | `160` pairs · `1.0` epoch · `beta = 0.12` · `lr = 6e-6` · `train_loss = 0.2314` · `2.9 min` | `312` pairs · `1.0` epoch · `beta = 0.12` · `lr = 6e-6` · `train_loss = 0.4320` · `5.6 min` | Low `lr = 6e-6` and `beta = 0.12` refine tool choices and trap refusal without forgetting Stage-1 formatting. |

*(Cloud `H100` startup note: On `H100` GPUs, `vLLM 0.21.0` normally spends ~5.5 minutes compiling a C++ kernel on startup; switching to `vLLM`'s built-in Triton kernel (`--additional-config '{"gdn_prefill_backend": "triton"}'`) booted the server in ~30 seconds, allowing both `H100` pods to be deleted immediately after pulling the trained adapters for `$11.24` total spend.)*

---

## 7. Full `600`-Question Results & Error Analysis

### Master `SGWealthBench v2.0` (`600` Items) Leaderboard

*(All `TOOL_USE` runs used the exact same `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3` offline search engine, up to `5` tool turns, and `100%` rule-and-math Python grading.)*

| System / Model | Params | Strategy | Full `600` Accuracy | `v1` `300` Slice | New `v2` `300` Slice | 🛡️ MAS CRM (`200`) | 📄 Valid JSON | 🔢 Exact Table (`140`) | 🚫 Trap Safety (`60`) | 📑 Multi-Doc (`200`) | 🔎 Gold Chunk Hit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen3.5-4B` *(Untuned)* | `4B` | `TOOL_USE` | `60.67%` (`364/600`) | `65.67%` | `55.67%` | `33.5%` | `60.0%` | `89.3%` | `41.7%` | `69.5%` | `67.8%` |
| `SGWealth-4B v1` *(1-turn `v1`)* | `4B` | `TOOL_USE` | `48.00%` (`288/600`) | `75.67%` | `20.33%` | `33.0%` | `100.0%` | `75.0%` | `75.0%` | `36.0%` | `51.8%` |
| `SGWealth-4B v2` *(4-bit `r=16`)* | `4B` | `TOOL_USE` | `74.67%` (`448/600`) | `72.00%` | `77.33%` | `69.5%` | `100.0%` | **92.9%** | `88.3%` | `62.5%` | `91.6%` |
| **`SGWealth-4B v3 Track A` *(SFT + DPO, no teacher model)*** | **`4B`** | `TOOL_USE` | **`78.67%` (`472/600`)** | `70.67%` | **`86.67%`** | `72.5%` | **`100.0%`** | `90.0%` | **`95.0%`** | `71.0%` | `93.8%` |
| **`SGWealth-4B v3 Track B` *(SFT + DPO, graded 35B examples)*** | **`4B`** | `TOOL_USE` | **`82.17%` (`493/600`)** | **`77.67%`** | **`86.67%`** | **`84.5%`** | **`100.0%`** | `92.1%` | `93.3%` | `69.5%` | **`96.0%`** |
| `Qwen 4 35B-A3B` *(35B/A3B MoE · OpenRouter)* | `35B` | `TOOL_USE` | `80.33%` (`482/600`) | `80.00%` | `80.67%` | `79.5%` | `100.0%` | `89.3%` | `56.7%` | `77.5%` | `89.2%` |
| `Google Gemma 4 26B-A4B` *(26B/A4B MoE · 4-bit AWQ)* | `26B` | `TOOL_USE` | **`87.50%` (`525/600`)** | **`87.00%`** | `88.00%` | `86.0%` | `100.0%` | `92.1%` | `66.7%` | **`88.0%`** | `85.4%` |
| **`3-Lane Smart-Routed v3 System`** | **`4B`+`26B`** | `ROUTED` | **`86.67%` (`520/600`)** | `82.00%` | **`91.33%`** | `84.0%` | **`100.0%`** | `90.7%` | `91.7%` | `84.5%` | `93.4%` |
| **`SGWealth-4B v3 Track B`** *(Pre-Retrieved)* | **`4B`** | `GUIDED_JSON` | **`87.00%` (`522/600`)** | `80.33%` | **`93.67%`** | **`86.5%`** | **`100.0%`** | `88.6%` | **`95.0%`** | `78.0%` | — |

*(Under pre-retrieved `FEW_SHOT_GUIDED_JSON`, `SGWealth-4B v3 Track B` at **`87.00%` (`522/600`)** outperforms both `Qwen4-35B-A3B` at `86.17%` (`517/600`) and `Gemma 4 26B-A4B` at `86.67%` (`520/600`).)*

### Question-by-Question Head-to-Head Breakdown (Out of `600` Questions)
- **`4B v3 Track A` vs. `4B v2` (`472/600` vs. `448/600`):** Newly solved `60` questions that `v2` missed while slipping on `36` (**`+24` net questions gained** with zero teacher).
- **`4B v3 Track B` vs. `4B v2` (`493/600` vs. `448/600`):** Newly solved **`85` questions** that `v2` missed while slipping on `40` (**`+45` net questions gained**, `+7.50` percentage points).
- **`4B v3 Track B` vs. `Qwen4-35B-A3B` (`493/600` vs. `482/600`):** Won on **`86` questions** where the `35B` teacher failed vs. `75` losses (**`+11` net questions ahead** of a `9×`-larger `35B` cloud model).
- **`3-Lane Smart-Routed v3` vs. Standalone `Gemma 4 26B` (`520/600` vs. `525/600`):** Within **`5` questions** of `Gemma 4 26B` across the entire 600-question test (`86.67%` vs. `87.50%`), while **beating standalone `Gemma 4 26B` by `+10` questions on the new 300-question `v2` benchmark (`274/300` = `91.33%` vs. `264/300` = `88.00%`)**.

### Forensic Breakdown: What Actually Changed in the Errors?

| Failure Mode (Out of `600` Items) | `4B v2` (`74.67%`) | `4B v3 Track A` (`78.67%`) | `4B v3 Track B` (`82.17%`) | `Qwen4-35B` (`80.33%`) | `Gemma 4 26B` (`87.50%`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Missed MAS Compliance Red Flag** | `32` | `37` | **`14`** | `5` | `4` |
| **Missing Multi-Doc Comparison Keywords** | `48` | `42` | **`24`** | `8` | `15` |
| **Guessed Fake Number on Missing-Data Trap** | `7` | **`3`** | **`4`** | `20` | `17` |
| **Leaked Banned Guarantee Words in CRM Note** | `0` | `0` | **`2`** *(`0` on `v2`!)* | `24` | `0` |
| **Math Mismatch (Skipped `python_calc`)** | `22` | `20` | `20` | `21` | `5` |
| **`v2` Slice RAG / Tool Search Miss Share** | `20.6%` | `5.0%` | **`0.0%` (`100%` hit!)** | `15.5%` | `16.7%` |

Look at what that table tells us:
1. **Why Track B beat `Qwen4-35B`:** `Qwen4-35B` suffered `24` CRM guarantee-word leaks and `20` trap hallucinations. Verifier filtering + Stage-2 practice DPO eliminated both flaws (`2` leaks, `4` trap misses) while keeping `Qwen4-35B`'s sharp red-flag detection (`32` → `14` errors).
2. **Retrieval on `v2` is completely solved (`100.0%` gold-chunk hit rate):** On all `v2` tool-tracked items, `4B v3 Track B` had **`0.0%` search/tool misses**—every remaining error happened *after* finding the right table.
3. **Why `Gemma 4 26B` leads on `Multi-Doc Synthesis` (`88.0%` vs. `69.5%`):** In all `20` of `4B Track B`'s math mismatches, `4B` skipped `python_calc` and did mental math, and on `24` long 4–5-table comparisons its `4B` working memory dropped one secondary comparison point. Routing just those multi-document comparisons to `Gemma 4 26B` resolves that exact bottleneck.

---

## 8. Limitations

1. **Typed post-call notes, not phone recordings:**  
   `SGWealthBench v2.0` checks the written summary an advisor types after a call (including Singlish, Mandarin phrases, and shorthand). If an advisor makes a banned promise out loud on the phone and leaves it out of their written note, a text-only check cannot catch it.
2. **Digital text and tables only (no chart images or scanned pages):**  
   The PDF parser reads selectable digital text and tables. It does not read numbers drawn inside chart pictures or scanned paper forms.
3. **Synthetic advisor notes and customer profiles:**  
   Real bank client notes cannot be shared publicly under Singapore banking privacy laws, so the `200` call notes and `50` customer profiles are synthetic test cases paired with real public rulebooks and product filings.
4. **`4B` ceiling on multi-report comparisons (`69.5%` vs. `26B`'s `88.0%`):**  
   Pushing `4B` to `82.17%` beat the `35B` model overall and reached `100%` right-chunk search and `100%` missing-data refusal on the `v2` slice, while comparing 3 to 5 tables across separate annual reports in one answer remains difficult for a `4B` model on its own. Training `4B` longer risks memorizing test phrasing rather than fixing that size limit, which is why the optional `3 ms` router hands multi-report questions to `Gemma 4 26B` (`91.33%` on `v2`).
5. **Late-2026 rulebook snapshot and 8 product groups:**  
   The document library reflects 9 public Singapore rulebooks and 13 product disclosures as of late 2026 (government and retail bonds, T-bills, deposits, retirement schemes, unit trusts, and property trusts), and does not cover custom private-bank contracts.
