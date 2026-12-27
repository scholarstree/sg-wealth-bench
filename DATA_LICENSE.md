# Data Sources, Client Privacy & Dataset Licensing

## 1. Software, Graders, Router & Model Weights (`Apache-2.0`)
All source code, rule- and math-based Python graders (`evals/`), `3 ms` query router weights (`router/`), and fine-tuned [`Qwen3.5-4B-SGWealth`](https://huggingface.co/mundasuto/Qwen3.5-4B-SGWealth) weights (`BF16`, `AWQ-4bit`, `GGUF`, and `LoRA`) are licensed under the **Apache License 2.0** ([`LICENSE`](LICENSE)).

- **Bundled Chart Typography (`OFL-1.1`):** `docs/figures/fonts/InterVariable.woff2` (used by `evals/render_modern_infographics.py` for offline deterministic figure rendering) is copyright The Inter Project Authors under the **SIL Open Font License 1.1** ([`docs/figures/fonts/OFL.txt`](docs/figures/fonts/OFL.txt)).

## 2. Provenance & Licensing of `SGWealthBench` (`data/eval_vault_300.jsonl`, `CC-BY-SA-4.0`)

The benchmark and alignment splits (`data/eval_vault_300.jsonl`, `data/sft_train_550.jsonl`, `data/sft_val_50.jsonl`, `data/dpo_pairs_250.jsonl` — also hosted at [`datasets/mundasuto/SGWealthBench`](https://huggingface.co/datasets/mundasuto/SGWealthBench)) are distributed under **Creative Commons Attribution-ShareAlike 4.0 International (`CC-BY-SA-4.0`)**:

1. **Pure Singapore Private-Wealth & SGX REIT Benchmark Core (`245` items in `eval_vault_300.jsonl`):**
   - **Regulatory Grounding:** Anchored in public Singapore regulatory publications from the Monetary Authority of Singapore (**MAS Guidelines on Fair Dealing**, May 2024, Section 3.3; **MAS Notice FAA-N16**) and the Association of Banks in Singapore (**ABS Private Banking Code of Conduct**, Feb 2020, Sections 6.2–6.4; **ABS Handbook on Generative AI Guardrails in Banking**). Independent, vendor-neutral research benchmark; not affiliated with or endorsed by MAS, ABS, SGX, or any financial institution.
   - **Public SGX Issuer Filings (`EVAL_ONLY` Holdout):** Short factual table excerpts extracted via IBM `Docling` (`MIT`) from public SGX disclosures (*CapitaLand Integrated Commercial Trust 3Q 2026 Business Update* and *Parkway Life REIT Annual Report*) with page and bounding-box citations for research & evaluation. Full raw PDFs (`data/raw_pdfs/`) and full-document parsed page caches (`data/parsed_docling/`) are **gitignored** and not redistributed in this repository; users can fetch them directly from official public URLs via `python -m ingestion.download_sources`.
   - **Client Privacy on Post-Call RM Notes (`100` items):** Under **Section 47 of the Singapore Banking Act (Banking Secrecy)** and PDPA, authentic private-banking client call notes and CRM transcripts cannot legally be published. Accordingly, the `100` `MAS_CRM_COMPLIANCE` post-call Relationship Manager notes are **100% synthetic, zero-PII advisor notes** paired 1-to-1 with verifiable public SGX REIT filing tables and official MAS/ABS compliance clauses.
2. **Open Corporate & Macro Control Items (`55` items in `eval_vault_300.jsonl`):**
   - **`36` Corporate Valuation Items** adapted from [`AfterQuery/FinanceQA`](https://huggingface.co/datasets/AfterQuery/FinanceQA) (**`Apache-2.0`**).
   - **`19` Multi-Issue Archival Table Items** adapted from [`databricks/officeqa`](https://huggingface.co/datasets/databricks/officeqa) (`OfficeQA Pro`, **`CC-BY-SA-4.0`**). Users requiring a strictly `Apache-2.0`-only evaluation slice may filter `source_doc_ids` excluding `databricks_officeqa_eval` (`281` items) or filter to the `245` pure-Singapore items.

## 3. Strict Isolation of Non-Commercial External Benchmarks
External academic benchmarks carrying Non-Commercial licenses (`HiThink-Research/BizFinBench.v2`, `PatronusAI/financebench`, and `Linq-AI-Research/FinDER` under `CC-BY-NC-4.0`) are **strictly excluded** from `data/eval_vault_300.jsonl`, `data/sft_train_550.jsonl`, `data/dpo_pairs_250.jsonl`, and all trained model weights. Raw benchmark rows reside solely in gitignored `data/external_cache/`, and committed evaluation summaries in `evals/results/bizfinbench_offline_*.json` and `evals/results/sota6_*.json` record **strictly aggregate accuracy metrics and pass/fail item IDs** (zero redistributed `CC-BY-NC-4.0` prompts, reference answers, or verbatim outputs).
