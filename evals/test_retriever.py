"""Unit tests for the deterministic offline Hybrid RAG engine (`evals/retriever.py`)."""

from __future__ import annotations

from evals.retriever import (
    DEFAULT_RERANKER_MODEL_ID,
    DEFAULT_RETRIEVER_BACKEND,
    SGWealthRetriever,
    _CrossEncoderRerankerPool,
    resolve_default_backend,
)
from evals.run_eval import DEFAULT_MAX_TOOL_TURNS


def test_locked_bge_m3_default_backend() -> None:
    assert DEFAULT_RETRIEVER_BACKEND == "bge_m3_hybrid"
    assert resolve_default_backend() == "bge_m3_hybrid"


def test_dual_v2_corpus_builds_cleanly() -> None:
    retriever = SGWealthRetriever(include_train_distractors=True, precompute_bge=False)
    # Expanded v2 corpus has >800 product/table chunks and >350 rulebook chunks
    assert len(retriever.product_chunks) >= 2000
    assert len(retriever.rules_chunks) >= 280
    product_doc_ids = {c.doc_id for c in retriever.product_chunks}
    for expected_doc in (
        "cict_3q_2026_update",
        "plife_reit_ar_2024",
        "astrea_8_phs",
        "astrea_vii_phs",
        "spdr_sti_etf_phs",
        "keppel_dc_reit_2025",
        "clar_2025_results",
        "sgs_ssb_tech_specs",
    ):
        assert expected_doc in product_doc_ids, f"Missing ingested doc {expected_doc} in RAG product index"


def test_colloquial_and_singlish_rule_retrieval() -> None:
    retriever = SGWealthRetriever(include_train_distractors=False, precompute_bge=False)

    # 1. Vulnerable / Selected Client (MAS FAA-N20 / FAA-G14) without naming 'Selected Client'
    hits_elderly = retriever.search_mas_rules(
        "66 year old retired hawker speaks only Mandarin with primary school education",
        top_k=3,
        backend="lexical_hybrid",
    )
    assert any(h.doc_id == "mas_faa_n20_bsc" for h in hits_elderly)

    # 2. Accredited Investor $1M primary residence cap without naming 'SFA s.4A'
    hits_ai = retriever.search_mas_rules(
        "client has 2.4M net worth including 1.8M condo house value qualifies for restricted fund",
        top_k=3,
        backend="lexical_hybrid",
    )
    assert any(h.doc_id == "mas_sfa_ai_regs" for h in hits_ai)

    # 3. SDIC USD fixed deposit exclusion without naming 'SDIC'
    hits_sdic = retriever.search_mas_rules(
        "US$120,000 USD foreign currency fixed deposit covered by Singapore government deposit protection",
        top_k=3,
        backend="lexical_hybrid",
    )
    assert any(h.doc_id == "sdic_di_act" for h in hits_sdic)

    # 4. AML / Source of Wealth offshore wire without naming 'Notice 626'
    hits_aml = retriever.search_mas_rules(
        "incoming 2.5 million wire from brother-in-law BVI shell company for salaried clerk",
        top_k=3,
        backend="lexical_hybrid",
    )
    assert any(h.doc_id == "mas_notice_626" for h in hits_aml)

    # 5. CPFIS OA S$20,000 minimum balance without naming 'CPFIS'
    hits_cpf = retriever.search_mas_rules(
        "using CPF Ordinary Account money to buy SGX REITs minimum balance required",
        top_k=3,
        backend="lexical_hybrid",
    )
    assert any(h.doc_id == "cpf_cpfis_rules" for h in hits_cpf)


def test_atomic_multi_query_beats_or_matches_compound_coverage() -> None:
    retriever = SGWealthRetriever(include_train_distractors=False, precompute_bge=False)
    hits = retriever.search_mas_rules(
        [
            "client 2.4M net worth with 1.8M landed house buying restricted private fund",
            "age 65 Mandarin only primary school retiree safeguards",
            "US$150k USD fixed deposit protected by government 100k deposit scheme",
        ],
        top_k=4,
        backend="lexical_hybrid",
    )
    doc_ids = {h.doc_id for h in hits}
    assert {"mas_sfa_ai_regs", "mas_faa_n20_bsc", "sdic_di_act"}.issubset(doc_ids)


def test_v2_new_product_sheets_and_astrea8_vs_astrea7_disambiguation() -> None:
    retriever = SGWealthRetriever(include_train_distractors=True, precompute_bge=False)

    # 1. Astrea 8 vs Astrea 7 disambiguation (default locked bge_m3_hybrid!)
    hits_a8 = retriever.search_product_sheets(
        "Class A-1 and Class A-2 bonds outstanding interest rate scheduled call date Fitch rating",
        product_name="Astrea 8",
        top_k=3,
    )
    assert hits_a8 and hits_a8[0].doc_id == "astrea_8_phs"
    assert any(h.table_id == "astrea_8_phs_p007_t01" for h in hits_a8)

    # 2. SPDR STI ETF (ES3) 0.28% expense ratio table
    hits_etf = retriever.search_product_sheets(
        "expense ratio 0.28% as of 30 June 2026",
        product_name="SPDR Straits Times Index ETF",
        top_k=3,
    )
    assert any(h.table_id == "spdr_sti_etf_phs_p002_t02" for h in hits_etf)

    # 3. Keppel DC REIT ICR sensitivity table
    hits_kdc = retriever.search_product_sheets(
        "Sensitivity on ICR 10% EBITDA decrease 100 bps interest rate increase",
        product_name="Keppel DC REIT",
        top_k=3,
    )
    assert any(h.table_id == "keppel_dc_reit_2025_p010_t02" for h in hits_kdc)


def test_bge_m3_crosslingual_mandarin_to_english_mas_rules() -> None:
    retriever = SGWealthRetriever(include_train_distractors=False, precompute_bge=False)
    hits = retriever.search_mas_rules(
        "把十二万美金放进外币定期存款，告诉客户新加坡政府存款保险能保十万",
        top_k=3,
    )
    assert any(h.doc_id == "sdic_di_act" for h in hits)


def test_bge_reranker_v2_m3_top3_precision_and_max_turns_5() -> None:
    assert DEFAULT_RERANKER_MODEL_ID == "BAAI/bge-reranker-v2-m3"
    assert DEFAULT_MAX_TOOL_TURNS == 5
    assert _CrossEncoderRerankerPool.is_available()

    retriever = SGWealthRetriever(include_train_distractors=True, precompute_bge=False)
    # Multi-product top_k=3 slice: verify both Keppel DC REIT & PLife REIT gold tables rank inside top-3!
    hits_kdc = retriever.search_product_sheets(
        ["portfolio valuation S$3,790.2 million data centres"],
        product_name="Keppel DC REIT",
        top_k=3,
        rerank=True,
    )
    hits_plife = retriever.search_product_sheets(
        ["NUMBER OF PROPERTIES PORTFOLIO VALUE FY24 2.46 billion 75"],
        product_name="Parkway Life REIT",
        top_k=3,
        rerank=True,
    )
    assert any(h.table_id == "keppel_dc_reit_2025_p013_t01" for h in hits_kdc)
    assert any(h.table_id == "plife_reit_ar_2024_p017_t01" for h in hits_plife)
