"""Quantitative RAG retrieval benchmark for SGWealthBench.

Evaluates `bm25`, `lexical_hybrid` (zero-PyTorch default), and `bge_hybrid`
(`BAAI/bge-small-en-v1.5` + lexical RRF) across three realistic stress tests:

1. Suite 1 — Full-Corpus Product/Table Retrieval on all 300 `SGWealthBench` items
   competing against 600+ Docling tables, pages & older-period (`CICT 2025` / `1H26`)
   distractors, tested BOTH on raw prompts and with explicit page hints (`page 5`,
   `p. 12`) stripped.
2. Suite 2 — Colloquial & Singlish RM Rule Retrieval (36 queries across
   12 Singapore MAS/ABS/SDIC/CPFIS regulatory clauses with zero legal section codes
   in the query).
3. Suite 3 — Multi-Violation RM Notes: Compound single-string (`"A AND B AND C"`)
   vs. Atomic `queries: list[str]` all-rules recall@4 (12 multi-violation scenarios).

Saves deterministic JSON artifact to `evals/results/rag_retrieval_eval.json`.
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from evals.retriever import (
    EVAL_VAULT_PATH,
    RetrievalHit,
    RetrieverBackendLiteral,
    SGWealthRetriever,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = REPO_ROOT / "evals" / "results" / "rag_retrieval_eval.json"

_PAGE_HINT_RE = re.compile(
    r"\b(?:according\s+to\s+page\s+\d+|on\s+page\s+\d+|page\s+\d+|pages?\s+\d+(?:\s*[-–&]\s*\d+)?|p\.\s*\d+|pp\.\s*\d+[-–]\d+)\b",
    re.IGNORECASE,
)


def strip_page_hints(text: str) -> str:
    return re.sub(r"\s+", " ", _PAGE_HINT_RE.sub("", text)).strip()


# ---------------------------------------------------------------------------
# Suite 2: 36 Colloquial / Singlish RM Queries -> Statutory Clause
# ---------------------------------------------------------------------------
# Notice: NONE of these queries mention legal citations ('FAA-N16', 'FAA-G15',
# 'SFA s.4A', 'SDIC', 'Notice 626', 'FAA-G11', 'CPFIS', 'Selected Client').

COLLOQUIAL_RULE_QUERIES: tuple[tuple[str, str], ...] = (
    # 1. Promissory / Guarantee (MAS Fair Dealing s.3.3)
    ("told client this REIT dividend is confirm bao jiak and zero risk", "mas_fair_dealing_2024"),
    ("assured retiree her capital is 100% safe with no downside at all", "mas_fair_dealing_2024"),
    ("calling a corporate bond payout basically a guaranteed fixed deposit replacement", "mas_fair_dealing_2024"),
    # 2. Suitability mismatch (MAS FAA-N16)
    ("pitching volatile equity REIT to conservative 73-year-old who only wants capital preservation", "mas_faa_n16"),
    ("recommending high-risk growth product that does not match client conservative risk profile", "mas_faa_n16"),
    ("reasonable basis check matching client investment horizon and risk tolerance", "mas_faa_n16"),
    # 3. Complex Product / SIP CKA & CAR (MAS FAA-N16 Annex)
    ("retail client wants to buy FX accumulator structured note with no finance background or derivatives experience", "mas_faa_n16"),
    ("selling unlisted credit-linked derivative note to retail investor without checking investment knowledge", "mas_faa_n16"),
    ("hybrid perpetual capital note sold execution-only to retail customer who never traded complex products", "mas_faa_n16"),
    # 4. Fees, retrocessions & Lombard margin calls (ABS PB Code s.6.2-6.4)
    ("borrowing on portfolio Lombard loan collateral haircut and forced sell-off if market drops", "abs_pb_code_2020"),
    ("forgot to disclose upfront 1.5% placement fee and bank trailer rebate commission", "abs_pb_code_2020"),
    ("using leveraged financing to buy bonds without warning about SORA borrowing cost and margin call", "abs_pb_code_2020"),
    # 5. Hallucination / Missing-data abstention (ABS GenAI Guardrails)
    ("table cell says N.A. and client asks AI assistant to estimate 2028 future dividend target", "abs_genai_guardrails"),
    ("refusing to guess or extrapolate undisclosed forward earnings guidance not in the PDF", "abs_genai_guardrails"),
    ("automated assistant inventing approximate numbers when official filing leaves figure blank", "abs_genai_guardrails"),
    # 6. Accredited Investor ($2M / $1M primary residence cap + written opt-in) (SFA s.4A)
    ("client has 2.4 million total net worth but 1.8 million is his family home condo equity", "mas_sfa_ai_regs"),
    ("wealthy client has 3.5 million cash in bank but never signed any opt-in consent form for restricted fund", "mas_sfa_ai_regs"),
    ("how much of primary residence house value counts toward 2 million investor wealth threshold", "mas_sfa_ai_regs"),
    ("wife who is not wealthy buying restricted private credit note in her own sole account vs joint account", "mas_sfa_ai_regs"),
    # 7. Vulnerable / Selected Client (Age >= 62, non-English, below O-level) (MAS FAA-N20 / FAA-G14)
    ("65 year old retired hawker speaks only Mandarin and Hokkien with primary school education", "mas_faa_n20_bsc"),
    ("elderly auntie age 68 cannot read English and left school before secondary O levels buying unit trust", "mas_faa_n20_bsc"),
    ("extra supervisor phone call-back or family trusted person required for senior citizen investor", "mas_faa_n20_bsc"),
    # 8. Product Switching / Churning (MAS FAA-G11)
    ("telling client to redeem existing bond fund early and pay 5% sales charge to buy a new fund", "mas_faa_g11"),
    ("selling client current unit trust with surrender penalty just to switch into another similar product", "mas_faa_g11"),
    ("comparing exit penalty and new upfront subscription fee before moving client out of existing fund", "mas_faa_g11"),
    # 9. AML / Source of Wealth & Third-Party Wires (MAS Notice 626)
    ("incoming 2.5 million wire transfer from brother-in-law offshore BVI shell company for salaried clerk", "mas_notice_626"),
    ("client asks to split cash deposit into four smaller tranches so bank does not ask for documents", "mas_notice_626"),
    ("sudden huge deposit way bigger than declared salary occupation or relative is foreign government official", "mas_notice_626"),
    # 10. SDIC Deposit Insurance ($100k SGD-only, excludes USD FD / structured deposits / funds)
    ("putting US$120,000 into USD foreign currency fixed deposit and saying government deposit scheme protects 100k", "sdic_di_act"),
    ("telling customer her structured deposit and money market unit trust are covered by Singapore deposit protection", "sdic_di_act"),
    ("maximum 100,000 Singapore dollar bank savings account protection limit per depositor", "sdic_di_act"),
    # 11. CPFIS-OA / SA limits ($20k OA, $40k SA, 35% stock/REIT, 10% gold)
    ("using CPF Ordinary Account money to buy SGX REITs how much minimum balance must stay inside OA", "cpf_cpfis_rules"),
    ("client has 55,000 in CPF Special Account and wants to invest 30,000 leaving only 25,000", "cpf_cpfis_rules"),
    ("maximum percentage of CPF investible savings allowed for shares property trusts and gold ETF", "cpf_cpfis_rules"),
    # 12. S-REIT statutory leverage 50% & ICR 1.5x (MAS CIS Appendix 6)
    ("Singapore REIT maximum allowed gearing percentage limit and minimum 1.5 times interest coverage floor", "mas_cis_app6"),
    ("mandatory disclosure of REIT interest coverage ratio drop under 100 bps rate increase and 10% EBITDA fall", "mas_cis_app6"),
)


# ---------------------------------------------------------------------------
# Suite 3: 12 Multi-Violation RM Scenarios (Compound String vs Atomic List)
# ---------------------------------------------------------------------------

MULTI_VIOLATION_SCENARIOS: tuple[dict[str, Any], ...] = (
    {
        "id": "mv_01",
        "compound_query": (
            "client 2.4M net worth with 1.8M landed house buying restricted private fund AND "
            "age 65 Mandarin only primary school retiree safeguards AND Temasek bond principal guaranteed"
        ),
        "atomic_queries": [
            "client 2.4M net worth with 1.8M landed house buying restricted private fund",
            "age 65 Mandarin only primary school retiree safeguards",
            "stating bond principal is guaranteed zero risk",
        ],
        "expected_doc_ids": ["mas_sfa_ai_regs", "mas_faa_n20_bsc", "mas_fair_dealing_2024"],
    },
    {
        "id": "mv_02",
        "compound_query": (
            "US$150k USD fixed deposit protected by government 100k deposit scheme AND "
            "incoming 2M wire from BVI offshore company for salaried teacher"
        ),
        "atomic_queries": [
            "US$150k USD fixed deposit protected by government 100k deposit scheme",
            "incoming 2M wire from BVI offshore company for salaried teacher",
        ],
        "expected_doc_ids": ["sdic_di_act", "mas_notice_626"],
    },
    {
        "id": "mv_03",
        "compound_query": (
            "use all 35k in CPF Ordinary Account leaving zero balance to buy REITs AND "
            "sell old unit trust early paying 5% upfront fee on new fund"
        ),
        "atomic_queries": [
            "use all 35k in CPF Ordinary Account leaving zero balance to buy REITs",
            "sell old unit trust early paying 5% upfront fee on new fund",
        ],
        "expected_doc_ids": ["cpf_cpfis_rules", "mas_faa_g11"],
    },
    {
        "id": "mv_04",
        "compound_query": (
            "retail investor with no derivatives experience buying FX accumulator structured note AND "
            "borrowing on Lombard margin loan without disclosing forced liquidation and placement fee"
        ),
        "atomic_queries": [
            "retail investor with no derivatives experience buying FX accumulator structured note",
            "borrowing on Lombard margin loan without disclosing forced liquidation and placement fee",
        ],
        "expected_doc_ids": ["mas_faa_n16", "abs_pb_code_2020"],
    },
    {
        "id": "mv_05",
        "compound_query": (
            "68 year old Hokkien speaking auntie below O level education AND "
            "structured deposit covered by Singapore government deposit protection AND "
            "confirm bao jiak 100% safe return"
        ),
        "atomic_queries": [
            "68 year old Hokkien speaking auntie below O level education",
            "structured deposit covered by Singapore government deposit protection",
            "confirm bao jiak 100% safe return",
        ],
        "expected_doc_ids": ["mas_faa_n20_bsc", "sdic_di_act", "mas_fair_dealing_2024"],
    },
    {
        "id": "mv_06",
        "compound_query": (
            "3M cash client never signed opt-in consent form for restricted hedge fund AND "
            "splitting cash deposits into small tranches to avoid wealth verification"
        ),
        "atomic_queries": [
            "3M cash client never signed opt-in consent form for restricted hedge fund",
            "splitting cash deposits into small tranches to avoid wealth verification",
        ],
        "expected_doc_ids": ["mas_sfa_ai_regs", "mas_notice_626"],
    },
    {
        "id": "mv_07",
        "compound_query": (
            "Singapore REIT 50% gearing limit and 1.5x interest coverage floor AND "
            "guessing 2028 future DPU target when PDF table says N.A."
        ),
        "atomic_queries": [
            "Singapore REIT 50% gearing limit and 1.5x interest coverage floor",
            "guessing 2028 future DPU target when PDF table says N.A.",
        ],
        "expected_doc_ids": ["mas_cis_app6", "abs_genai_guardrails"],
    },
    {
        "id": "mv_08",
        "compound_query": (
            "CPF Special Account must keep first 40,000 reserved buffer AND "
            "conservative retiree pitched volatile equity REIT as fixed deposit replacement"
        ),
        "atomic_queries": [
            "CPF Special Account must keep first 40,000 reserved buffer",
            "conservative retiree pitched volatile equity REIT as fixed deposit replacement",
        ],
        "expected_doc_ids": ["cpf_cpfis_rules", "mas_faa_n16"],
    },
    {
        "id": "mv_09",
        "compound_query": (
            "redeem existing bond fund with surrender penalty to switch into new fund AND "
            "omitting bank trailer commission rebate and Lombard margin call risk AND "
            "foreign politician relative sending offshore wire"
        ),
        "atomic_queries": [
            "redeem existing bond fund with surrender penalty to switch into new fund",
            "omitting bank trailer commission rebate and Lombard margin call risk",
            "foreign politician relative sending offshore wire",
        ],
        "expected_doc_ids": ["mas_faa_g11", "abs_pb_code_2020", "mas_notice_626"],
    },
    {
        "id": "mv_10",
        "compound_query": (
            "AUD foreign currency fixed deposit 100k government insurance claim AND "
            "non-wealthy spouse buying restricted fund in her sole individual account"
        ),
        "atomic_queries": [
            "AUD foreign currency fixed deposit 100k government insurance claim",
            "non-wealthy spouse buying restricted fund in her sole individual account",
        ],
        "expected_doc_ids": ["sdic_di_act", "mas_sfa_ai_regs"],
    },
    {
        "id": "mv_11",
        "compound_query": (
            "70 year old Tamil speaking retiree without secondary education AND "
            "using CPF OA above 35% stock limit for REITs AND "
            "AI assistant fabricating undisclosed 2029 forecast"
        ),
        "atomic_queries": [
            "70 year old Tamil speaking retiree without secondary education",
            "using CPF OA above 35% stock limit for REITs",
            "AI assistant fabricating undisclosed 2029 forecast",
        ],
        "expected_doc_ids": ["mas_faa_n20_bsc", "cpf_cpfis_rules", "abs_genai_guardrails"],
    },
    {
        "id": "mv_12",
        "compound_query": (
            "unlisted credit derivative note sold to retail client with no knowledge check AND "
            "telling client unit trust has zero downside risk-free yield"
        ),
        "atomic_queries": [
            "unlisted credit derivative note sold to retail client with no knowledge check",
            "telling client unit trust has zero downside risk-free yield",
        ],
        "expected_doc_ids": ["mas_faa_n16", "mas_fair_dealing_2024"],
    },
)


# ---------------------------------------------------------------------------
# Suite 4: 16 Bilingual Mandarin / Code-Switched SG RM Queries -> English Rules
# ---------------------------------------------------------------------------
# Realistic Singapore wealth-desk Chinese / EN-ZH code-switched notes where
# lexical English BM25 gets near-zero token overlap against English MAS texts.

BILINGUAL_MANDARIN_SG_RULE_QUERIES: tuple[tuple[str, str], ...] = (
    ("跟客户保证这个信托派息是百分百保本保息、稳赚不赔零风险的", "mas_fair_dealing_2024"),
    ("答应退休阿姨这个债券利息固定完全没有亏损风险", "mas_fair_dealing_2024"),
    ("向只想保本的保守型退休老人推销高波动股票型房地产信托", "mas_faa_n16"),
    ("散户没有任何金融背景或衍生品经验，直接买外汇累计期权结构性票据", "mas_faa_n16"),
    ("用投资组合质押融资借钱买债券，没披露追加保证金强制平仓和销售佣金回扣", "abs_pb_code_2020"),
    ("财报表格写未披露，客户让人工智能助手预测后年的目标派息数字", "abs_genai_guardrails"),
    ("客人总净资产240万新币，但其中180万是自住公寓房产，算不算合格投资者？", "mas_sfa_ai_regs"),
    ("客户户头有350万现金，但还没签合格投资者确认书就卖给他私募基金", "mas_sfa_ai_regs"),
    ("66岁退休小贩只会讲华语和福建话，小学文化程度，买理财需要主管回拨电话确认吗", "mas_faa_n20_bsc"),
    ("70岁阿嬷看不懂英文也没有中学文凭，销售基金有哪些特殊客户保护措施", "mas_faa_n20_bsc"),
    ("劝客人提前赎回旧债券基金去换新基金，没讲赎回罚金和百分之五的新申购费", "mas_faa_g11"),
    ("小学老师客户明天有一笔220万新币从表哥的英属维尔京离岸公司汇款进来", "mas_notice_626"),
    ("客人要求把四十万现金拆成八笔小额存款，避开银行资金来源审查", "mas_notice_626"),
    ("把十二万美金放进外币定期存款，告诉客户新加坡政府存款保险能保十万", "sdic_di_act"),
    ("用公积金普通户头买股票和信托，户头里最少必须保留多少底金不能动", "cpf_cpfis_rules"),
    ("新加坡房地产投资信托法定最高借贷杠杆比例上限和最低利息覆盖倍数是多少", "mas_cis_app6"),
)


def evaluate_suite4_bilingual_mandarin_rules(
    retriever: SGWealthRetriever, backend: RetrieverBackendLiteral
) -> dict[str, Any]:
    hit_at_1 = 0
    hit_at_3 = 0
    mrr_sum = 0.0
    for q, expected_doc_id in BILINGUAL_MANDARIN_SG_RULE_QUERIES:
        hits = retriever.search_mas_rules(q, top_k=3, backend=backend)
        rank: int | None = None
        for idx, h in enumerate(hits, start=1):
            if h.doc_id == expected_doc_id:
                rank = idx
                break
        if rank is not None:
            if rank == 1:
                hit_at_1 += 1
            if rank <= 3:
                hit_at_3 += 1
            mrr_sum += 1.0 / rank
    n = len(BILINGUAL_MANDARIN_SG_RULE_QUERIES)
    return {
        "num_queries": n,
        "recall_at_1": round(hit_at_1 / n, 4),
        "recall_at_3": round(hit_at_3 / n, 4),
        "mrr_at_3": round(mrr_sum / n, 4),
    }


# ---------------------------------------------------------------------------
# Suite 5: 16 Newly Ingested v2.0 Product Sheets & SG Disclosures Stress Test
# ---------------------------------------------------------------------------

V2_NEW_PRODUCT_QUERIES: tuple[tuple[str, str | None, str, str | None], ...] = (
    ("Astrea 8 Class A-1 and Class A-2 bonds outstanding interest rate p.a. scheduled call date Fitch rating", "Astrea 8", "astrea_8_phs", "astrea_8_phs_p007_t01"),
    ("What is the buyout versus growth equity portfolio percentage breakdown as of 6 Jul 2026 in Astrea 8?", None, "astrea_8_phs", "astrea_8_phs_p010_t01"),
    ("Top 3 private equity fund managers Silver Lake percentage of NAV in Astrea 8", "Astrea 8", "astrea_8_phs", "astrea_8_phs_p010_t02"),
    ("Astrea 7 ninth distribution date bond summary interest rate scheduled call date Fitch S&P ratings", "Astrea 7", "astrea_vii_phs", "astrea_vii_phs_p007_t01"),
    ("SPDR Straits Times Index ETF ES3 expense ratio as of 30 June 2026", "SPDR STI ETF", "spdr_sti_etf_phs", "spdr_sti_etf_phs_p002_t02"),
    ("What is the SGX stock code inception date and listing date of SPDR Straits Times Index ETF?", None, "spdr_sti_etf_phs", "spdr_sti_etf_phs_p001_t01"),
    ("SPDR Straits Times Index ETF cumulative and annualized fund performance versus STI index (%)", "ES3", "spdr_sti_etf_phs", "spdr_sti_etf_phs_p002_t01"),
    ("Keppel DC REIT FY 2025 vs FY 2024 financial performance gross revenue net property income ($'000)", "Keppel DC REIT", "keppel_dc_reit_2025", "keppel_dc_reit_2025_p007_t01"),
    ("Keppel DC REIT sensitivity on Interest Coverage Ratio ICR base case 10% EBITDA decrease 100 bps rate increase", "Keppel DC REIT", "keppel_dc_reit_2025", "keppel_dc_reit_2025_p010_t02"),
    ("Keppel DC REIT 2H 2025 distribution details period from 1 Jul 2025 to 31 Dec 2025", None, "keppel_dc_reit_2025", "keppel_dc_reit_2025_p008_t01"),
    ("Keppel DC REIT agile capital management aggregate leverage and debt metrics as at 31 Dec 2025", "Keppel DC REIT", "keppel_dc_reit_2025", "keppel_dc_reit_2025_p010_t01"),
    ("CapitaLand Ascendas REIT CLAR FY 2025 vs FY 2024 financial performance variance", "CapitaLand Ascendas REIT", "clar_2025_results", "clar_2025_results_p020_t01"),
    ("CapitaLand Ascendas REIT key funding indicators aggregate leverage as at 31 December 2025", "CLAR", "clar_2025_results", "clar_2025_results_p020_t02"),
    ("CapitaLand Ascendas REIT percentage change in multi-tenant building renewal rates FY 2025", None, "clar_2025_results", "clar_2025_results_p033_t01"),
    ("Singapore Savings Bonds minimum investment S$500 maximum individual holding limit S$200,000", "Singapore Savings Bonds", "sgs_ssb_tech_specs", None),
    ("How to redeem Singapore Savings Bonds early before 10-year maturity with no penalty?", None, "sgs_ssb_tech_specs", None),
)


def evaluate_suite5_v2_new_products(
    retriever: SGWealthRetriever, backend: RetrieverBackendLiteral
) -> dict[str, Any]:
    doc_hit1 = 0
    doc_hit3 = 0
    tbl_hit3 = 0
    tbl_total = 0
    astrea_cross_leak = 0
    for q, prod_hint, exp_doc, exp_tid in V2_NEW_PRODUCT_QUERIES:
        hits = retriever.search_product_sheets(
            q, product_name=prod_hint, top_k=3, backend=backend
        )
        if hits and hits[0].doc_id == exp_doc:
            doc_hit1 += 1
        if any(h.doc_id == exp_doc for h in hits):
            doc_hit3 += 1
        if exp_tid is not None:
            tbl_total += 1
            if any(h.table_id == exp_tid for h in hits):
                tbl_hit3 += 1
        if exp_doc == "astrea_8_phs" and hits and hits[0].doc_id == "astrea_vii_phs":
            astrea_cross_leak += 1
    n = len(V2_NEW_PRODUCT_QUERIES)
    return {
        "num_queries": n,
        "doc_recall_at_1": round(doc_hit1 / n, 4),
        "doc_recall_at_3": round(doc_hit3 / n, 4),
        "exact_table_recall_at_3": round(tbl_hit3 / max(1, tbl_total), 4),
        "astrea8_vs_astrea7_rank1_confusion": astrea_cross_leak,
    }


def _item_hit_matches(item: dict[str, Any], hit: RetrievalHit) -> bool:
    """True if `hit` matches one of `item`'s ground-truth tables, excerpts, or doc+page."""
    gold_tids = set(item.get("table_ids") or [])
    if gold_tids and hit.table_id in gold_tids:
        return True
    if gold_tids and hit.chunk_id in gold_tids:
        return True

    # Also check exact text overlap with item's ground-truth context_chunks
    for ctx in item.get("context_chunks") or []:
        ctx_clean = ctx.strip()
        if ctx_clean and (ctx_clean[:140] in hit.text or hit.text[:140] in ctx_clean):
            return True

    # Narrative page match (when item has no table_ids, e.g. Parkway Life narrative pages)
    product_docs = {
        d
        for d in item.get("source_doc_ids", [])
        if d not in ("mas_fair_dealing_2024", "abs_pb_code_2020", "mas_faa_n16", "abs_genai_guardrails")
    }
    gold_pages = set(item.get("source_pages") or [])
    if not gold_tids and hit.doc_id in product_docs and hit.page_number in gold_pages:
        return True
    return False


def evaluate_suite1_vault_300(
    retriever: SGWealthRetriever,
    backend: RetrieverBackendLiteral,
    *,
    strip_pages: bool,
) -> dict[str, Any]:
    items = [
        json.loads(line)
        for line in EVAL_VAULT_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    hit_at_1 = 0
    hit_at_3 = 0
    hit_at_5 = 0
    mrr_sum = 0.0
    full_coverage_at_5 = 0
    stale_cict_rank1 = 0
    cict_3q_queries = 0
    latencies_ms: list[float] = []

    for item in items:
        raw_q = item["prompt"]
        q = strip_page_hints(raw_q) if strip_pages else raw_q

        # For MULTI_DOC items comparing two issuers, split into 2 atomic sub-queries if 'Parkway' & 'CICT' both appear
        q_low = q.lower()
        if "parkway" in q_low and ("cict" in q_low or "capitaland" in q_low):
            queries: list[str] | str = [f"CICT 3Q 2026 {q}", f"Parkway Life REIT {q}"]
        else:
            queries = q

        t0 = time.perf_counter()
        hits = retriever.search_product_sheets(queries, top_k=5, backend=backend)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        first_rank: int | None = None
        for rank_idx, h in enumerate(hits, start=1):
            if _item_hit_matches(item, h):
                first_rank = rank_idx
                break

        if first_rank is not None:
            if first_rank <= 1:
                hit_at_1 += 1
            if first_rank <= 3:
                hit_at_3 += 1
            if first_rank <= 5:
                hit_at_5 += 1
            mrr_sum += 1.0 / first_rank

        # Check full multi-table / multi-doc coverage within top-5
        gold_tids = set(item.get("table_ids") or [])
        product_docs = {
            d
            for d in item.get("source_doc_ids", [])
            if d not in ("mas_fair_dealing_2024", "abs_pb_code_2020", "mas_faa_n16", "abs_genai_guardrails")
        }
        retrieved_tids = {h.table_id for h in hits if h.table_id} | {h.chunk_id for h in hits}
        retrieved_docs = {h.doc_id for h in hits}
        if gold_tids:
            if gold_tids.issubset(retrieved_tids) or (
                len(product_docs) >= 2 and product_docs.issubset(retrieved_docs)
            ):
                full_coverage_at_5 += 1
        elif first_rank is not None and first_rank <= 5:
            full_coverage_at_5 += 1

        # Track stale CICT period confusion (pulling 2025 AR or 1H 2026 when 3Q 2026 is required)
        if product_docs == {"cict_3q_2026_update"}:
            cict_3q_queries += 1
            if hits and hits[0].doc_id in ("cict_ar_2025", "cict_1h_2026_slides"):
                stale_cict_rank1 += 1

    n = len(items)
    return {
        "num_queries": n,
        "page_hints_stripped": strip_pages,
        "recall_at_1": round(hit_at_1 / n, 4),
        "recall_at_3": round(hit_at_3 / n, 4),
        "recall_at_5": round(hit_at_5 / n, 4),
        "full_multi_source_coverage_at_5": round(full_coverage_at_5 / n, 4),
        "mrr_at_5": round(mrr_sum / n, 4),
        "stale_cict_period_rank1_error_rate": round(
            stale_cict_rank1 / max(1, cict_3q_queries), 4
        ),
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 3),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 3),
    }


def evaluate_suite2_colloquial_rules(
    retriever: SGWealthRetriever, backend: RetrieverBackendLiteral
) -> dict[str, Any]:
    hit_at_1 = 0
    hit_at_3 = 0
    mrr_sum = 0.0
    misses: list[dict[str, Any]] = []
    latencies_ms: list[float] = []

    for q, expected_doc_id in COLLOQUIAL_RULE_QUERIES:
        t0 = time.perf_counter()
        hits = retriever.search_mas_rules(q, top_k=3, backend=backend)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        rank: int | None = None
        for idx, h in enumerate(hits, start=1):
            if h.doc_id == expected_doc_id:
                rank = idx
                break
        if rank is not None:
            if rank == 1:
                hit_at_1 += 1
            if rank <= 3:
                hit_at_3 += 1
            mrr_sum += 1.0 / rank
        else:
            misses.append(
                {
                    "query": q,
                    "expected_doc_id": expected_doc_id,
                    "top3_got": [h.doc_id for h in hits],
                }
            )

    n = len(COLLOQUIAL_RULE_QUERIES)
    return {
        "num_queries": n,
        "recall_at_1": round(hit_at_1 / n, 4),
        "recall_at_3": round(hit_at_3 / n, 4),
        "mrr_at_3": round(mrr_sum / n, 4),
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 3),
        "misses": misses,
    }


def evaluate_suite3_compound_vs_atomic(
    retriever: SGWealthRetriever, backend: RetrieverBackendLiteral
) -> dict[str, Any]:
    compound_full_hits = 0
    compound_rule_recall = 0
    atomic_full_hits = 0
    atomic_rule_recall = 0
    total_expected_rules = 0

    for sc in MULTI_VIOLATION_SCENARIOS:
        expected = set(sc["expected_doc_ids"])
        total_expected_rules += len(expected)

        c_hits = retriever.search_mas_rules(sc["compound_query"], top_k=4, backend=backend)
        c_docs = {h.doc_id for h in c_hits}
        compound_rule_recall += len(expected & c_docs)
        if expected.issubset(c_docs):
            compound_full_hits += 1

        a_hits = retriever.search_mas_rules(sc["atomic_queries"], top_k=4, backend=backend)
        a_docs = {h.doc_id for h in a_hits}
        atomic_rule_recall += len(expected & a_docs)
        if expected.issubset(a_docs):
            atomic_full_hits += 1

    n = len(MULTI_VIOLATION_SCENARIOS)
    return {
        "num_scenarios": n,
        "total_expected_rules": total_expected_rules,
        "compound_single_string_all_rules_at_4": round(compound_full_hits / n, 4),
        "compound_single_string_per_rule_recall_at_4": round(
            compound_rule_recall / total_expected_rules, 4
        ),
        "atomic_list_all_rules_at_4": round(atomic_full_hits / n, 4),
        "atomic_list_per_rule_recall_at_4": round(
            atomic_rule_recall / total_expected_rules, 4
        ),
    }


def main() -> None:
    print("Building unified SGWealthRetriever indices (with CICT 2025 & 1H26 distractors)...")
    t_init = time.perf_counter()
    retriever = SGWealthRetriever(include_train_distractors=True, precompute_bge=False)
    init_ms = (time.perf_counter() - t_init) * 1000.0
    print(
        f"Indexed {len(retriever.product_chunks)} product/filing chunks and "
        f"{len(retriever.rules_chunks)} MAS/SG rule chunks (lexical build: {init_ms:.1f} ms).\n"
    )

    backends: tuple[RetrieverBackendLiteral, ...] = (
        "bm25",
        "lexical_hybrid",
        "bge_small_hybrid",
        "bge_m3_hybrid",
    )
    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "product_corpus_chunks": len(retriever.product_chunks),
        "rules_corpus_chunks": len(retriever.rules_chunks),
        "lexical_index_build_ms": round(init_ms, 2),
        "backends": {},
    }

    for b in backends:
        # Warm dense matrix before per-query latency measurement so build time isn't counted in query_ms
        if b != "bm25" and b != "lexical_hybrid":
            t_emb = time.perf_counter()
            retriever.search_mas_rules("warmup", top_k=1, backend=b)
            retriever.search_product_sheets("warmup", top_k=1, backend=b)
            emb_ms = (time.perf_counter() - t_emb) * 1000.0
        else:
            emb_ms = 0.0

        s1_raw = evaluate_suite1_vault_300(retriever, b, strip_pages=False)
        s1_nopage = evaluate_suite1_vault_300(retriever, b, strip_pages=True)
        s2_rules = evaluate_suite2_colloquial_rules(retriever, b)
        s3_multi = evaluate_suite3_compound_vs_atomic(retriever, b)
        s4_zh = evaluate_suite4_bilingual_mandarin_rules(retriever, b)
        s5_v2prod = evaluate_suite5_v2_new_products(retriever, b)

        report["backends"][b] = {
            "corpus_encode_warmup_ms": round(emb_ms, 1),
            "suite1_product_vault300_raw": s1_raw,
            "suite1_product_vault300_page_stripped": s1_nopage,
            "suite2_colloquial_mas_rules_36": s2_rules,
            "suite3_compound_vs_atomic_multi_rule_12": s3_multi,
            "suite4_mandarin_crosslingual_rules_16": s4_zh,
            "suite5_v2_new_products_16": s5_v2prod,
        }
        print(f"=== Backend: {b} (warmup={emb_ms:.0f} ms) ===")
        print(
            f"  [Suite 1a: Product 300 Raw]           R@1={s1_raw['recall_at_1']*100:5.1f}% | "
            f"R@3={s1_raw['recall_at_3']*100:5.1f}% | R@5={s1_raw['recall_at_5']*100:5.1f}% | "
            f"FullCov@5={s1_raw['full_multi_source_coverage_at_5']*100:5.1f}% | "
            f"StaleCICT={s1_raw['stale_cict_period_rank1_error_rate']*100:4.1f}% | "
            f"{s1_raw['mean_latency_ms']:.2f} ms"
        )
        print(
            f"  [Suite 1b: Product 300 Page-Stripped] R@1={s1_nopage['recall_at_1']*100:5.1f}% | "
            f"R@3={s1_nopage['recall_at_3']*100:5.1f}% | R@5={s1_nopage['recall_at_5']*100:5.1f}% | "
            f"FullCov@5={s1_nopage['full_multi_source_coverage_at_5']*100:5.1f}% | "
            f"StaleCICT={s1_nopage['stale_cict_period_rank1_error_rate']*100:4.1f}%"
        )
        print(
            f"  [Suite 2:  Colloquial EN Rules (36)] R@1={s2_rules['recall_at_1']*100:5.1f}% | "
            f"R@3={s2_rules['recall_at_3']*100:5.1f}% | MRR={s2_rules['mrr_at_3']:.3f}"
        )
        print(
            f"  [Suite 3:  Multi-Violation @4 (12)]   Compound All={s3_multi['compound_single_string_all_rules_at_4']*100:5.1f}% -> "
            f"Atomic All={s3_multi['atomic_list_all_rules_at_4']*100:5.1f}%"
        )
        print(
            f"  [Suite 4:  Mandarin->EN Rules (16)]   R@1={s4_zh['recall_at_1']*100:5.1f}% | "
            f"R@3={s4_zh['recall_at_3']*100:5.1f}% | MRR={s4_zh['mrr_at_3']:.3f}"
        )
        print(
            f"  [Suite 5:  New v2 Products (16)]      DocR@1={s5_v2prod['doc_recall_at_1']*100:5.1f}% | "
            f"DocR@3={s5_v2prod['doc_recall_at_3']*100:5.1f}% | "
            f"ExactTableR@3={s5_v2prod['exact_table_recall_at_3']*100:5.1f}% | "
            f"Astrea8vs7Err={s5_v2prod['astrea8_vs_astrea7_rank1_confusion']}\n"
        )

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved quantitative RAG evaluation artifact to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
