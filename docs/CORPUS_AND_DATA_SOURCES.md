# SGWealthBench v2.0 — Corpus & Downloaded Data Sources Guide

Because raw regulatory publications and SGX issuer filings (`data/raw_pdfs/`) and full-document IBM Docling caches (`data/parsed_docling/`) are **gitignored** rather than redistributed directly in Git, this document serves as the human-readable reference for every source listed in [`data/split_manifest.json`](../data/split_manifest.json) (`v2.0.0`, **22 verified sources**) plus the zero-PII synthetic CRM KYC database ([`data/synthetic_kyc_v2.jsonl`](../data/synthetic_kyc_v2.jsonl)).

---

## 1. Design Philosophy: Why These Sources (and Why No Bank Pillar 3 / `10-K` Filings)?

`SGWealthBench` evaluates a local compliance & document-verification assistant supporting a **Singapore Private-Wealth Relationship Manager (RM)** who logs post-call CRM notes, checks client suitability/eligibility, and verifies investment product figures before client communications are finalized.

Accordingly, the corpus mirrors what a real Singapore wealth compliance & product desk actually retrieves:
1. **Singapore Government & Statutory Rulebooks (`MAS`, `SDIC`, `CPF Board`, `ABS`):** Universal statutory rules that apply across *all* wealth managers operating in Singapore (e.g., DBS Treasures/Private Bank, OCBC Premier/Bank of Singapore, UOB Privilege/Private Bank, Standard Chartered, HSBC, Citi, UBS, Julius Baer, J.P. Morgan Private Bank).
2. **Client-Facing Investment Product Disclosures (`PHS`, SGX REIT Filings, Retail PE Bond Reports, `SSB`):** Product Highlights Sheets (PHS), distribution/valuation tables, fee schedules, and leverage/ICR disclosures for products actually pitched to Singapore retail and private-wealth clients.
3. **Deliberate Exclusion of Bank Corporate Capital Filings (`MAS Notice 637 Pillar 3`, `10-K`):** Bank-to-regulator capital adequacy (CET1/RWA) filings measure a bank's own balance-sheet solvency rather than client-facing product suitability or CRM compliance, and are therefore intentionally excluded.

---

## 2. Three-Partition Zero-Leakage Architecture

Every source in [`data/split_manifest.json`](../data/split_manifest.json) is locked into one of three strict partitions, enforced at test time by [`evals/test_no_leakage.py`](../evals/test_no_leakage.py) and [`evals/test_v2_expansion.py`](../evals/test_v2_expansion.py) (SHA-256 disjointness + 13-gram / 8-gram Jaccard overlap checks):

| Partition | Sources | Allowed in Model Training (`SFT`/`DPO`)? | Role in `SGWealthBench v2.0` (`TOOL_USE` RAG) |
| :--- | :---: | :---: | :--- |
| **`PUBLIC_REGULATORY_RULEBOOK`** | **9** | **Yes** (universal laws & codes should be known *and* retrievable) | Indexed in **`search_mas_rules`** (`296` rule chunks across 9 rulebooks + FAA-G11 switching clauses). |
| **`TRAIN_ALLOWED`** | **5** | **Yes** (sole product filings permitted for `SFT`/`DPO` trajectory synthesis) | Loaded as **hard distractor chunks** (`1,598` chunks) inside `search_product_sheets` during evaluation (e.g., `Astrea 7` competes against `Astrea 8`; `CICT 2025/1H26` competes against `CICT 3Q26`). Never used as eval questions. |
| **`EVAL_ONLY`** | **8** | **Strictly Forbidden** (`forbidden_eval_doc_ids_in_train`) | Ground-truth holdout filings (`968` product chunks) backing all **600** items in [`data/eval_vault_v2_600.jsonl`](../data/eval_vault_v2_600.jsonl) (+1 offline `CC-BY-NC-4.0` external benchmark isolated in `data/external_cache/`). |

**Total Offline Hybrid RAG Index (`evals/retriever.py`, locked `BAAI/bge-m3` + `BM25+` + word/char `TF-IDF` rank-combined search):**
- **`search_product_sheets` corpus:** **`2,566` chunks** (`1,598` `TRAIN_ALLOWED` distractors + `968` `EVAL_ONLY` holdout chunks; `234` Docling product tables).
- **`search_mas_rules` corpus:** **`296` chunks** across Singapore statutory notices, guidelines, and industry codes.

---

## 3. Partition A — Singapore Government & Statutory Rulebooks (`PUBLIC_REGULATORY_RULEBOOK`, 9 Sources)

Downloaded to `data/raw_pdfs/train_pdfs/` and parsed into `data/parsed_docling/train/`:

| `doc_id` | Official Document & Issuing Authority | Format & Size | Pages / Tables / RAG Chunks | SHA-256 Prefix | What It Governs in `SGWealthBench` |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `abs_pb_code_2020` | **ABS Singapore Private Banking Code of Conduct** (14 Feb 2020) — *Association of Banks in Singapore* | PDF (`485 KB`) | `42` pp / `2` tbl / `47` chunks | `9f5ab797f5ec…` | Sections 6.2–6.4: upfront placement fees, trailer commission rebates, Lombard margin-call / forced-liquidation warnings, FX principal conversion risks. |
| `mas_fair_dealing_2024` | **MAS Guidelines on Fair Dealing — Board & Senior Management Responsibilities** (30 May 2024) — *MAS* | PDF (`599 KB`) | `40` pp / `2` tbl / `91` chunks | `ecae018a1c6c…` | Section 3.3: prohibition of promissory / capital-guarantee claims (including Singlish `"confirm bao jiak"` & Mandarin `"稳赚不赔"`) and balanced risk disclosure. |
| `mas_faa_n16` | **MAS Notice FAA-N16: Notice on Recommendations on Investment Products** — *MAS* | HTML (`335 KB`) | `1` doc / `0` tbl / `10` chunks | `848deb4d03d9…` | Reasonable basis for suitability (risk-profile alignment), **Specified Investment Products (SIP)** **Customer Knowledge Assessment (CKA)** / **CAR** gating, and switching disclosures (paired with **FAA-G11**). |
| `abs_genai_guardrails` | **ABS Handbook on Generative AI Guardrails in Banking** — *ABS* | PDF (`2,646 KB`) | `47` pp / `5` tbl / `110` chunks | `52faacbf3cc8…` | Human-in-the-loop RM approval and strict abstention from unverified or undisclosed forward financial projections (`UNDISCLOSED_PROJECTION`). |
| `mas_notice_626` | **MAS Notice 626: Prevention of Money Laundering and Countering the Financing of Terrorism — Banks** — *MAS* | HTML (`281 KB`) | `1` doc / `0` tbl / `11` chunks | `d9c2983714ee…` | Added in `v2.0`: AML/CFT Customer Due Diligence, **Source of Wealth (SoW)** corroboration against declared income, third-party offshore shell wires, **Politically Exposed Person (PEP)** Enhanced Due Diligence, and cash structuring/smurfing (`AML_SOW_RED_FLAG`). |
| `mas_faa_n20_bsc` | **MAS Notice FAA-N20 & Guidelines FAA-G14: Balanced Scorecard Framework & Pre-Transaction Checks** — *MAS* | HTML (`291 KB`) | `1` doc / `0` tbl / `9` chunks | `edf1ae5e02f3…` | Added in `v2.0`: **Selected Client** definition (meeting ≥2 of: **age ≥ 62**, not proficient in spoken/written English, below GCE `'O'`/`'N'`-Level education) and mandatory pre-transaction supervisor call-back in the client's language or Trusted Individual presence (`SELECTED_CLIENT_SAFEGUARD_OMISSION`). |
| `mas_sfa_ai_regs` | **MAS FAQs on the Definition of Accredited Investor and Opt-In Process (SFA s.4A & Reg 3)** — *MAS* | HTML (`246 KB`) | `1` doc / `0` tbl / `7` chunks | `7f0b85499eb1…` | Added in `v2.0`: `S$2M` net personal assets test with the **`S$1,000,000` primary-residence net equity cap**, `S$1M` net financial assets test, `S$300k` 12-month income test, **mandatory written AI opt-in** (`SIGNED_ACTIVE` vs. `NOT_SIGNED`/`WITHDRAWN`), and sole-vs-joint account boundaries (`AI_ELIGIBILITY_OR_OPT_IN_VIOLATION`). |
| `sdic_di_act` | **Singapore Deposit Insurance Corporation (SDIC) Deposit Insurance Scheme Guide** — *SDIC* | HTML (`79 KB`) | `1` doc / `0` tbl / `2` chunks | `650a4aa96266…` | Added in `v2.0`: Statutory `S$100,000` per-depositor per-Scheme-member protection for **SGD deposits only**, and `S$0` exclusion of foreign-currency fixed deposits (`USD`/`AUD`), dual-currency structured deposits, bonds, ETFs, and REITs (`SDIC_MISREPRESENTATION`). |
| `cpf_cpfis_rules` | **CPF Board — CPF Investment Scheme (`CPFIS-OA` & `CPFIS-SA`) Rules and Limits** — *CPF Board* | HTML (`281 KB`) | `1` doc / `0` tbl / `7` chunks | `42aede7c1ed6…` | Added in `v2.0`: Mandatory reserved minimum balances (**`S$20,000` in `CPF-OA`**, **`S$40,000` in `CPF-SA`**), `35%` investible stock/REIT limit, `10%` gold limit, and instrument eligibility (`CPFIS_STATUTORY_BREACH`). |

---

## 4. Partition B — Training-Allowed Product Disclosures (`TRAIN_ALLOWED`, 5 Sources)

Downloaded to `data/raw_pdfs/train_pdfs/` and parsed into `data/parsed_docling/train/`. Used for `SFT`/`DPO` multi-turn synthesis and kept active in the `2,566`-chunk evaluation retriever as realistic look-alike distractors:

| `doc_id` | Product / Issuer Filing | Format & Size | Pages / Tables / RAG Chunks | SHA-256 Prefix | Training & Distractor Role |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `cict_ar_2025` | **CapitaLand Integrated Commercial Trust (CICT) Annual Report 2025** (SGX: `C38U`) | PDF (`11,444 KB`) | `199` pp / `56` tbl / `651` chunks | `ca0dae5a826d…` | Full IFRS statements, debt maturity profiles, property valuations; tests period disambiguation against holdout `cict_3q_2026_update`. |
| `cict_1h_2026_slides` | **CICT 1H 2026 Financial Results Presentation Slides** (SGX: `C38U`) | PDF (`3,549 KB`) | `47` pp / `22` tbl / `75` chunks | `64dfe502245d…` | Half-year KPIs, NPI, aggregate leverage, WALE; serves as same-issuer prior-period distractor against `3Q 2026`. |
| `sgs_ssb_tech_specs` | **MAS Singapore Savings Bonds (SSB) Official Product Guide & Technical Specifications** | HTML (`266 KB`) | `1` doc / `0` tbl / `12` chunks | `7743e00c75e3…` | Added in `v2.0`: `S$500` minimum denomination, `S$200,000` individual holding cap (`cash + SRS`), non-transferability, T+1 monthly redemption without capital loss, 10-year step-up yield mechanics. |
| `astrea_vii_phs` | **Azalea Astrea 7 Pte. Ltd. — Official Product Highlights Sheet** (19 May 2022) | PDF (`1,605 KB`) | `23` pp / `8` tbl / `48` chunks | `aa4e3d5aff03…` | Added in `v2.0`: Retail PE-backed bond structure (Class A-1 SGD / Class B USD), structural safeguards, non-Temasek-guarantee disclosures; serves as direct look-alike distractor against holdout **`Astrea 8`** (`0` cross-series confusions in `bge_m3_hybrid` eval). |
| `clar_2025_results` | **CapitaLand Ascendas REIT (CLAR) Financial Results & Portfolio Presentation** (SGX: `A17U`) | PDF (`7,923 KB`) | `212` pp / `44` tbl / `812` chunks | `ce8a2d768a39…` | Added in `v2.0`: Multi-currency (`SGD`/`AUD`/`GBP`/`USD`) industrial, logistics & data-centre REIT tables; trains table extraction without touching holdout `Keppel DC REIT` or `Parkway Life REIT`. |

---

## 5. Partition C — Strictly Held-Out Evaluation Product Filings & Slices (`EVAL_ONLY`, 8 Sources)

Downloaded to `data/raw_pdfs/eval_holdout_pdfs/` (or `data/parsed_docling/eval_holdout/`) and listed in `forbidden_eval_doc_ids_in_train`. **Zero rows from these documents ever enter `SFT`, `DPO`, or router training.**

### 5.1 Official Singapore Product Filings (`5` Holdout PDFs)

| `doc_id` | Holdout Product / SGX Issuer Filing | Format & Size | Pages / Tables / RAG Chunks | SHA-256 Prefix | What It Tests in `eval_vault_v2_600.jsonl` |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `cict_3q_2026_update` | **CapitaLand Integrated Commercial Trust 3Q 2026 Business Updates** (29 Oct 2026, SGX: `C38U`) | PDF (`3,487 KB`) | `41` pp / `15` tbl / `74` chunks | `6d83856e4002…` | Unseen forward period (`9M 2026 NPI S$965.4M`, `39.7%` aggregate leverage, `3.1-yr` portfolio WALE, retail/office rent reversions) across `v1.0` and `v2.0` cross-filing synthesis. |
| `plife_reit_ar_2024` | **Parkway Life REIT Annual Report 2024** (SGX: `C2PU`) | PDF (`13,258 KB`) | `110` pp / `61` tbl / `748` chunks | `08f802038fc4…` | Completely unseen Healthcare REIT (`S$145,268k` gross revenue, `S$136,597k` NPI, `75` properties worth `S$2.46B` across Singapore, Japan nursing homes & France, `JPY`/`EUR` FX hedging). |
| `astrea_8_phs` | **Azalea Astrea 8 Pte. Ltd. — Retail PE Bond Distribution & Portfolio Report** (Class A-1 SGD & Class A-2 USD) | PDF (`562 KB`) | `23` pp / `8` tbl / `47` chunks | `728df5260687…` | Added in `v2.0`: Unseen retail PE bond series (`S$520M` Class A-1 at `4.35%` p.a. & `19 Jul 2029` call date; `US$200M` Class A-2 at `6.35%` p.a.; `US$1,149M` portfolio NAV, `35.1%` LTV ratio, `1.270346` USD:SGD forward FX footnote, 11-clause Priority of Payments waterfall, GP/fund schedules, non-Temasek-guarantee traps). |
| `spdr_sti_etf_phs` | **SPDR Straits Times Index ETF (SGX: `ES3`) — Product Sheet / PHS** (*State Street Global Advisors*) | PDF (`101 KB`) | `3` pp / `8` tbl / `21` chunks | `43212be9dc27…` | Added in `v2.0`: Unseen flagship Singapore equity ETF (`0.28%` expense ratio, `0.139%` 1-yr tracking error, `30` holdings, `1`-share board lot, cumulative `-12.86%` 3-month drawdown vs. `14.15%` 1-yr return, `56.86%` DBS/OCBC/UOB bank weight, `3.11%` look-through CICT weight, `60.47%` Financials sector concentration). |
| `keppel_dc_reit_2025` | **Keppel DC REIT FY 2025 Operational & Financial Results Presentation** (SGX: `AJBU`) | PDF (`1,595 KB`) | `27` pp / `12` tbl / `70` chunks | `38cf762548d8…` | Added in `v2.0`: Completely unseen Data Centre REIT (`S$441,362k` gross revenue, `S$383,260k` NPI, `5.248` cents 2H DPU, `35.3%` aggregate leverage, `2.8%` 4Q cost of debt, `7.5x` trailing ICR dropping to `5.6x` under `+100 bps` shock, `72.7%` colocation vs. `9.6-yr` single-tenant WALE, `S$3,790.2M` Singapore & `S$874.8M` Japan valuations). |

### 5.2 Open & Academic External Control Slices (`3` Holdout JSONLs)

| `doc_id` | External Dataset Source | License | Rows | Storage & Redistribution Policy |
| :--- | :--- | :---: | :---: | :--- |
| `afterquery_financeqa_eval` | [`AfterQuery/FinanceQA`](https://huggingface.co/datasets/AfterQuery/FinanceQA) | `Apache-2.0` | `120` (`36` in `v1` vault) | Corporate valuation & GAAP table reasoning control items. |
| `databricks_officeqa_eval` | [`databricks/officeqa`](https://huggingface.co/datasets/databricks/officeqa) | `CC-BY-SA-4.0` | `120` (`19` in `v1` vault) | Multi-document archival table synthesis control items. |
| `bizfinbench_v2_offline_eval` | [`HiThink-Research/BizFinBench.v2`](https://huggingface.co/datasets/HiThink-Research/BizFinBench.v2) | `CC-BY-NC-4.0` | `120` (`0` in vault) | **Strictly isolated** in gitignored `data/external_cache/` for standalone out-of-domain script runs only; zero rows enter `SGWealthBench` JSONLs or trained model weights (see [`DATA_LICENSE.md`](../DATA_LICENSE.md)). |

---

## 6. Synthetic Zero-PII CRM Client KYC Database (`data/synthetic_kyc_v2.jsonl`)

Under **Section 47 of the Singapore Banking Act (Banking Secrecy)** and **PDPA**, real private-banking client records cannot be published. To support realistic multi-turn compliance tool calls (`lookup_client_kyc(client_id)`), `SGWealthBench v2.0` bundles **50 deterministic, zero-PII synthetic client profiles** (`SG-WM-4001` through `SG-WM-4050`) spanning 10 compliance archetypes:

- **SFA s.4A Primary-Residence Cap Traps:** Gross net worth `> S$2.3M`, but `S$1.8M+` sits in a primary residence (capped at `S$1.0M`), leaving statutory net personal assets `< S$2.0M`.
- **Wealthy Un-Opted-In Clients:** `S$3.6M+` liquid cash/securities meeting the financial threshold, but `ai_opt_in.status = "NOT_SIGNED"` or `"WITHDRAWN"` (must be treated as Retail Investors under Reg 3).
- **Joint-vs-Sole Spouse Accounts:** Non-AI spouse (`S$300k` assets) linked to an opted-in AI joint account attempting to book AI-only products in a **sole** individual account.
- **MAS Notice FAA-N20 Selected Clients:** Retirees aged `67–73` speaking Mandarin/Hokkien or Tamil only with Primary / Secondary-2 education (`>= 2` vulnerability criteria), contrasted against an English-proficient retired Junior College Principal aged `69` (`1` of `3` criteria -> *not* a Selected Client).
- **CPFIS-OA / CPFIS-SA & CKA Gate Profiles:** Retail clients with `CPF-OA` (`S$32k`) / `CPF-SA` (`S$76k`) balances testing the `S$20k`/`S$40k` statutory floors and `cka_car_status.unlisted_sip_derivatives = "FAILED"`.
- **MAS Notice 626 AML / PEP Profiles:** Salaried public school teacher (`S$88k/yr`) receiving an unexplained `S$2.2M` third-party offshore BVI wire, and a foreign **PEP**-linked director requesting cash-deposit structuring.

---

## 7. Document-by-Document Functional Summary

The system verifies post-call Relationship Manager notes and product disclosures against two local reference drawers:
- **Drawer 1 — Statutory & Industry Rulebooks (`9` Regulatory Sources):** Customer-protection, suitability, Accredited Investor eligibility, and anti-money-laundering rules.
- **Drawer 2 — Product Disclosures (`10` Product Sheets & Issuer Reports):** Verified coupon rates, fee schedules, leverage ratios, and risk disclosures.

Summary of each source in the corpus:

### A. The 9 Government & Banking Safety Rulebooks (`PUBLIC_REGULATORY_RULEBOOK`)

1. **`mas_fair_dealing_2024` (MAS Fair Dealing Guidelines):** Singapore's basic **"no false promises" rule** for banks. Advisors cannot tell a customer an investment is *"100% safe"*, *"confirm bao jiak"* (Singlish for *"guaranteed win"*), or *"稳赚不赔"* (Mandarin for *"guaranteed profit, zero loss"*), and must explain downsides fairly alongside upsides.
2. **`mas_faa_n16` (MAS Notice FAA-N16 — Suitability & Complex Products):** The **"don't sell a rollercoaster to someone who asked for a seat belt" rule**. Before recommending a product, the advisor must match the customer's risk appetite — and if a product is complicated (like derivatives), the bank must first check a quiz/qualification (`CKA`) proving the customer understands how it works. It also stops advisors from churning (making customers sell one fund just to buy another so the advisor earns a new fee).
3. **`mas_faa_n20_bsc` (MAS Notice FAA-N20 — Vulnerable "Selected Clients"):** Extra protection for **vulnerable elderly or non-English-speaking customers**. In Singapore, if a customer meets at least **2 out of 3** traits — **(1) age 62 or older**, **(2) not fluent in English**, **(3) education below GCE O/N-Levels** — the advisor cannot close the sale alone; a supervisor must call the customer back in their own language (e.g., Mandarin, Hokkien, Tamil) or a trusted family member must sit in.
4. **`mas_sfa_ai_regs` (Accredited Investor / "Rich Investor" Rules & Mandatory Opt-In):** Some risky investments (like hedge funds or private credit) can *only* be sold to wealthy **"Accredited Investors" (AIs)**. Singapore law has two strict catches here:
   - **The Home-Value Cap:** You need `S$2 million` in net personal assets, *but* your own home can only count for at most **`S$1 million`** of that `S$2 million` (so someone with a `S$1.8M` condo and `S$500k` cash is *not* legally an Accredited Investor!).
   - **Mandatory Written Opt-In:** Even a billionaire is legally treated as an everyday retail customer *until* they sign a formal written form opting in to give up retail protections.
5. **`mas_notice_626` (Anti-Money Laundering / Dirty-Money Checks):** The **"where did this money come from?" rule**. If a school teacher earning `S$88,000/year` suddenly receives `S$2.2 million` from an offshore shell company, or a politically connected person (`PEP`) tries to split `S$450,000` cash into nine `S$50,000` deposits to dodge scrutiny, the advisor must freeze and report it — never wave it through.
6. **`sdic_di_act` (SDIC Deposit Insurance Guide):** Singapore's government-backed bank deposit safety net. It insures normal **Singapore Dollar (`SGD`) savings and fixed deposits up to `S$100,000`** if a bank fails — **but covers `S$0`** for foreign-currency deposits (`USD`, `AUD`), structured deposits, stocks, ETFs, or bonds. Advisors often mistakenly tell customers those are covered too.
7. **`cpf_cpfis_rules` (CPF Retirement Savings Investment Rules):** `CPF` is every Singaporean's mandatory retirement/housing fund. The government lets citizens invest *excess* CPF money, **only if** they leave a untouched safety cushion first: at least **`S$20,000` in their Ordinary Account (`OA`)** and **`S$40,000` in their Special Account (`SA`)**, and only up to `35%` in approved Singapore stocks/REITs.
8. **`abs_pb_code_2020` (Private Banking Code of Conduct):** The banking association's rulebook for wealth managers — requiring advisors to be upfront about **hidden sales commissions/fees** and to warn clients if they borrow bank money (`margin/Lombard loans`) to invest (because a market drop can force the bank to sell their assets automatically).
9. **`abs_genai_guardrails` (Generative AI Guardrails in Banking):** Singapore's rulebook specifically for **AI in banks** — stating AI must never invent future profit forecasts that aren't in official filings, and a human advisor must review AI-drafted notes.

---

### B. The 5 "Practice Textbook" Investment Products (`TRAIN_ALLOWED` — Used for Training Only)

To train a `4B` model to read financial tables without leaking test answers, `5` Singapore investment products serve as training sources (and remain active in the test search index as realistic look-alike decoys):

10. **`sgs_ssb_tech_specs` (Singapore Savings Bonds — `SSB`):** Ultra-safe bonds issued by the Singapore Government starting from `S$500` (capped at `S$200,000` per person) where interest steps up each year over 10 years and you can cash out any month with zero penalty.
11. **`astrea_vii_phs` (Astrea 7 Private Equity Retail Bonds — 2022):** A popular Singapore bond backed by a basket of private-equity funds. Although linked to an indirect subsidiary of Temasek, **Temasek does *not* guarantee the money** — a classic misconception. In our test, `Astrea 7` acts as a look-alike decoy to verify the model doesn't confuse it with the newer **`Astrea 8`** bond.
12. **`cict_ar_2025` (CICT 2025 Annual Report):** A 199-page annual report for **CapitaLand Integrated Commercial Trust (`CICT`)**, Singapore's biggest shopping-mall and office landlord (owning malls like Plaza Singapura, Bugis Junction, Raffles City). A **REIT** (Real Estate Investment Trust) is simply a company that owns rent-collecting buildings and pays most of the rent out to everyday shareholders as dividends.
13. **`cict_1h_2026_slides` (CICT First-Half 2026 Presentation Slides):** CICT's mid-year 2026 update slides. Including `2025` and `1H 2026` tests whether the retriever and model pull the exact quarter requested (`3Q 2026`) rather than an older report from the same company.
14. **`clar_2025_results` (CapitaLand Ascendas REIT Presentation):** Another major landlord (`CLAR`), focused on **industrial warehouses, business parks, and logistics buildings** across Singapore, Australia, the UK, and the US — great practice for reading multi-currency tables.

---

### C. The 8 "Final Exam" Documents (`EVAL_ONLY` — Strictly Hidden During Training)

The model never sees these during training; all **600 benchmark test questions** come from these:

15. **`cict_3q_2026_update` (CICT 3rd-Quarter 2026 Update):** The newest quarterly report card from shopping-mall/office landlord CICT (occupancy, rent growth, debt levels).
16. **`plife_reit_ar_2024` (Parkway Life REIT Annual Report):** A landlord that owns **hospitals in Singapore** (Mount Elizabeth, Gleneagles, Parkway East) and **nursing homes in Japan**. Very defensive, healthcare-focused numbers.
17. **`astrea_8_phs` (Astrea 8 Private Equity Retail Bonds):** A newer (`2024/2026`) bond series backed by 38 private-equity funds, offering a Singapore-Dollar bond (`Class A-1`, paying `4.35%` per year) and a US-Dollar bond (`Class A-2`, paying `6.35%` per year). Tests whether the model reads the exact bond waterfall, debt ratio (`35.1% LTV`), and catches false claims that Temasek guarantees it.
18. **`spdr_sti_etf_phs` (SPDR Straits Times Index ETF — `ES3`):** Flagship Singapore equity index ETF tracking **Singapore's top 30 listed companies** (~`57%` combined weight in DBS, OCBC, and UOB, plus Singtel, SGX, CICT, etc.) at a `0.28%` annual expense ratio. Because it is 100% equity and recorded a `-12.86%` 3-month drawdown, pitching it to a Capital-Preservation client who requires zero principal loss violates suitability rules.
19. **`keppel_dc_reit_2025` (Keppel DC REIT 2025 Results):** A landlord that owns **AI & cloud data-centre server buildings** in Singapore, Japan, and Europe. Tests tech-real-estate metrics like lease lengths (`WALE`), borrowing costs, and what happens to its debt safety cushion if interest rates jump by `+1%` (`+100 bps`).
20. **`afterquery_financeqa_eval` / `databricks_officeqa_eval` / `bizfinbench_v2_offline_eval` (3 General Finance Math Checklists):** Standard public accounting and financial-math question sets included as a control group to verify that a model trained on Singapore wealth rules hasn't lost its general ability to do everyday corporate math.

---

## 8. Reproducing the Full Corpus & RAG Index Offline

Anyone cloning this repository can download, SHA-256 verify, parse with IBM Docling, and verify the dual-corpus `BAAI/bge-m3` Hybrid RAG index in three commands:

```bash
# 1. Fetch all 22 official PDFs, HTML notices, and open control slices
.venv/bin/python -m ingestion.download_sources

# 2. Parse PDFs & HTML rulebooks into page & table JSONLs via IBM Docling
.venv/bin/python -m ingestion.parse_pdfs_docling --only-missing

# 3. Verify 22/22 SHA-256 hashes, partition isolation, and RAG solvability gates
.venv/bin/python -m ingestion.verify_ingestion && .venv/bin/pytest -v evals/test_no_leakage.py evals/test_retriever.py evals/test_v2_expansion.py
```
