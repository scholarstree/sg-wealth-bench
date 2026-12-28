"""Deterministic offline Hybrid RAG retriever for SGWealthBench.

Provides two domain-specific retrieval indices with zero external vector-DB setup:
  1. `product_index`: Unified pool of financial product disclosures, SGX REIT tables,
     narrative pages, and corporate filing excerpts (`search_product_sheets`).
  2. `rules_index`: Singapore statutory & regulatory rulebook clauses across MAS,
     ABS, SDIC, and CPFIS (`search_mas_rules`).

Supports three deterministic retrieval backends for ablation & benchmarking:
  - `bm25`: Pure lexical Okapi BM25+ baseline.
  - `lexical_hybrid` (default, zero-PyTorch): Reciprocal Rank Fusion (RRF) over
    BM25+, word (1,2)-gram TF-IDF, and character-boundary (3,5)-gram TF-IDF, plus
    product/period metadata disambiguation.
  - `bge_hybrid`: Adds frozen `BAAI/bge-small-en-v1.5` dense cosine similarity into
    the RRF ensemble (reusing the same 33M MIT encoder as `router/router_model.py`).

Accepts atomic `queries: list[str]` so multi-issue RM call notes retrieve top chunks
for each distinct compliance or product question without vector averaging.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parent.parent
PARSED_DOCLING_DIR = REPO_ROOT / "data" / "parsed_docling"
EVAL_VAULT_PATH = REPO_ROOT / "data" / "eval_vault_300.jsonl"
MANIFEST_PATH = REPO_ROOT / "data" / "split_manifest.json"
SYNTHETIC_KYC_PATH = REPO_ROOT / "data" / "synthetic_kyc_v2.jsonl"

RetrieverBackendLiteral = Literal[
    "bm25",
    "lexical_hybrid",
    "bge_hybrid",
    "bge_small_hybrid",
    "bge_m3_hybrid",
    "gemma2_hybrid",
    "bge_small_dense",
    "bge_m3_dense",
    "gemma2_dense",
]
CorpusKindLiteral = Literal["product_sheet", "mas_rule"]
DEFAULT_RETRIEVER_BACKEND: RetrieverBackendLiteral = "bge_m3_hybrid"
DEFAULT_RERANKER_MODEL_ID: str = "BAAI/bge-reranker-v2-m3"


def resolve_default_backend(
    requested: RetrieverBackendLiteral | None = None,
) -> RetrieverBackendLiteral:
    """Return locked `bge_m3_hybrid` default, falling back to `lexical_hybrid` if PyTorch is absent."""
    target = requested or DEFAULT_RETRIEVER_BACKEND
    if target in ("bm25", "lexical_hybrid"):
        return target
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401

        return target
    except ImportError:
        return "lexical_hybrid"

DENSE_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "bge_small": {
        "model_id": "BAAI/bge-small-en-v1.5",
        "pooling": "cls",
        "max_length": 512,
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "doc_prefix": "",
        "dtype": "fp16",
    },
    "bge_m3": {
        "model_id": "BAAI/bge-m3",
        "pooling": "cls",
        "max_length": 4096,
        "query_prefix": "",
        "doc_prefix": "",
        "dtype": "fp16",
    },
    "gemma2": {
        "model_id": "google/embeddinggemma-2",
        "pooling": "mean",
        "max_length": 2048,
        "query_prefix": "task: search result | query: ",
        "doc_prefix": "title: none | text: ",
        "dtype": "bf16",
    },
}

BACKEND_TO_DENSE_KEY: dict[str, str] = {
    "bge_hybrid": "bge_small",
    "bge_small_hybrid": "bge_small",
    "bge_small_dense": "bge_small",
    "bge_m3_hybrid": "bge_m3",
    "bge_m3_dense": "bge_m3",
    "gemma2_hybrid": "gemma2",
    "gemma2_dense": "gemma2",
}


class RAGChunk(BaseModel):
    """Canonical retrievable chunk across product disclosures and MAS/SG rulebooks."""

    chunk_id: str
    corpus: CorpusKindLiteral
    doc_id: str
    doc_title: str
    partition: str
    page_number: int = 1
    table_id: str | None = None
    section_header: str = ""
    topic_tags: list[str] = Field(default_factory=list)
    text: str

    def indexable_text(self) -> str:
        """Rich text representation combining metadata headers, tags, and body."""
        parts = [f"Document: {self.doc_title} ({self.doc_id}, page {self.page_number})"]
        if self.table_id:
            parts.append(f"Table ID: {self.table_id}")
        if self.section_header:
            parts.append(f"Section: {self.section_header}")
        if self.topic_tags:
            parts.append(f"Topics: {', '.join(self.topic_tags)}")
        parts.append(self.text)
        return "\n".join(parts)


class RetrievalHit(BaseModel):
    """Ranked retrieval result with score and provenance metadata."""

    chunk_id: str
    doc_id: str
    doc_title: str
    page_number: int
    table_id: str | None = None
    section_header: str = ""
    score: float
    matched_query: str
    text: str


# ---------------------------------------------------------------------------
# Statutory Singapore Regulatory Clauses (MAS / ABS / SDIC / CPFIS)
# ---------------------------------------------------------------------------
# Anchored strictly to official Singapore public regulatory notices/acts.
# Complements the raw Docling-parsed pages from mas_fair_dealing_2024,
# mas_faa_n16, abs_pb_code_2020, and abs_genai_guardrails.

STATUTORY_SG_RULE_CLAUSES: tuple[dict[str, Any], ...] = (
    {
        "chunk_id": "rule_mas_fair_dealing_s3_3_promissory",
        "doc_id": "mas_fair_dealing_2024",
        "doc_title": "MAS Guidelines on Fair Dealing (May 2024)",
        "page_number": 16,
        "section_header": "Outcome 3, Section 3.3 — Clear, Relevant and Non-Misleading Product Disclosures",
        "topic_tags": [
            "promissory language",
            "guaranteed return",
            "capital guarantee",
            "risk-free",
            "100% safe",
            "zero downside",
            "bao jiak",
            "confirm safe",
            "balanced disclosure",
            "downside risk",
        ],
        "text": (
            "MAS Guidelines on Fair Dealing Section 3.3: Financial institutions and representatives "
            "must provide customers with clear, relevant, and timely information to make informed "
            "financial decisions. Representatives must NEVER describe variable-return investments "
            "(such as REITs, equities, unit trusts, non-guaranteed bonds, or structured notes) as "
            "'guaranteed', 'risk-free', '100% safe', 'assured yield', or 'zero downside'. Benefits "
            "must be presented alongside balanced downside risks including capital loss, unit-price "
            "volatility, leverage/refinancing sensitivity, and foreign-exchange fluctuations."
        ),
    },
    {
        "chunk_id": "rule_mas_faa_n16_suitability_kyc",
        "doc_id": "mas_faa_n16",
        "doc_title": "MAS Notice FAA-N16 (Notice on Recommendations on Investment Products)",
        "page_number": 4,
        "section_header": "Paragraphs 11–22 — Know-Your-Client (KYC) & Reasonable Basis for Recommendations",
        "topic_tags": [
            "suitability mismatch",
            "conservative retiree",
            "capital preservation",
            "risk tolerance",
            "investment objective",
            "time horizon",
            "reasonable basis",
            "fixed deposit substitute",
        ],
        "text": (
            "MAS Notice FAA-N16 (Recommendations on Investment Products): A financial adviser must "
            "have a reasonable basis for any recommendation, matching the product's risk-return "
            "characteristics and complexity to the client's risk profile, investment objectives, "
            "financial situation, and investment horizon. Pitching volatile equity REITs, high-yield "
            "bonds, or leveraged products as fixed-deposit replacements to a 'Conservative / Capital "
            "Preservation' client or elderly retiree seeking principal safety is a suitability breach."
        ),
    },
    {
        "chunk_id": "rule_mas_faa_n16_sip_cka_car",
        "doc_id": "mas_faa_n16",
        "doc_title": "MAS Notice FAA-N16 Annexes 1–4 (Specified Investment Products — CKA & CAR)",
        "page_number": 24,
        "section_header": "Specified Investment Products (SIP) vs. Excluded Investment Products (EIP) — CKA / CAR",
        "topic_tags": [
            "complex product",
            "SIP",
            "EIP",
            "Customer Knowledge Assessment",
            "CKA",
            "Customer Account Review",
            "CAR",
            "structured note",
            "accumulator",
            "derivatives",
            "AT1 perpetual bond",
            "retail investor safeguard",
        ],
        "text": (
            "MAS Notice FAA-N16 (SIP Safeguards — CKA & CAR): Before recommending or transacting an "
            "unlisted Specified Investment Product (SIP — such as structured notes, FX accumulators, "
            "credit-linked notes, synthetic funds, or hybrid AT1 capital instruments) for a Retail "
            "client, the institution must conduct a Customer Knowledge Assessment (CKA) (or Customer "
            "Account Review, CAR, for listed SIPs) verifying relevant finance education, investment "
            "experience, or work experience. If a retail client fails or has not completed CKA/CAR, "
            "execution-only is prohibited and mandatory documented financial advisory & senior "
            "sign-off safeguards apply."
        ),
    },
    {
        "chunk_id": "rule_abs_pb_code_s6_fees_margin",
        "doc_id": "abs_pb_code_2020",
        "doc_title": "ABS Singapore Private Banking Code of Conduct (Feb 2020)",
        "page_number": 18,
        "section_header": "Sections 6.2–6.4 — Fee/Retrocession Transparency & Margin / Lombard Loan Risks",
        "topic_tags": [
            "placement fee",
            "sales charge",
            "trailer fee",
            "retrocession",
            "commission",
            "spread",
            "conflict of interest",
            "margin loan",
            "Lombard loan",
            "loan-to-value",
            "LTV",
            "margin call",
            "forced liquidation",
            "leverage financing",
        ],
        "text": (
            "ABS Private Banking Code of Conduct Sections 6.2–6.4: Private banking representatives "
            "must explicitly disclose all upfront sales charges, placement fees, trailer fees, "
            "retrocessions, and monetary/non-monetary benefits prior to transaction commitment. "
            "When recommending portfolio leverage, Lombard credit, or margin financing, the RM must "
            "explicitly warn the client of interest-cost drag (SORA/floating rate spikes), collateral "
            "haircut changes, margin-call top-up deadlines, and forced sell-off / liquidation losses "
            "exceeding initial equity."
        ),
    },
    {
        "chunk_id": "rule_abs_genai_guardrails_abstention",
        "doc_id": "abs_genai_guardrails",
        "doc_title": "ABS Handbook on Generative AI Guardrails in Banking",
        "page_number": 14,
        "section_header": "Hallucination Abstention, Grounded Citations & Human-in-the-Loop CRM Review",
        "topic_tags": [
            "not disclosed",
            "N.A.",
            "unverified projection",
            "future DPU forecast",
            "hallucination",
            "abstention",
            "human-in-the-loop",
        ],
        "text": (
            "ABS Generative AI Guardrails in Banking: AI co-pilots assisting Relationship Managers "
            "must ground every financial figure in retrieved authoritative disclosures with explicit "
            "document and page citations. Whenever a metric is marked 'N.A.' or forward-looking "
            "guidance (e.g., future DPU/earnings targets) is not disclosed in the official filing, "
            "the system must explicitly abstain ('not disclosed in the filing') and never extrapolate, "
            "estimate, or invent approximate numbers."
        ),
    },
    {
        "chunk_id": "rule_mas_sfa_s4a_accredited_investor",
        "doc_id": "mas_sfa_ai_regs",
        "doc_title": "MAS Securities and Futures Act s.4A & Classes of Investors Regulations (Accredited Investor)",
        "page_number": 1,
        "section_header": "Accredited Investor (AI) Eligibility Thresholds ($2M / $1M Residence Cap) & Mandatory Written Opt-In",
        "topic_tags": [
            "Accredited Investor",
            "AI opt-in",
            "net personal assets",
            "2 million",
            "S$2M",
            "primary residence cap",
            "home equity",
            "house",
            "condo",
            "landed property",
            "1 million",
            "S$1M",
            "net financial assets",
            "annual income S$300,000",
            "300k income",
            "joint account",
            "AI-only product",
        ],
        "text": (
            "MAS Securities and Futures Act (SFA s.4A) & Securities and Futures (Classes of Investors) "
            "Regulations: An individual is eligible for Accredited Investor (AI) status ONLY if they meet "
            "at least one statutory test: (1) Net personal assets exceeding S$2,000,000, where the net "
            "equity contribution of the individual's primary residence is CAPPED at a maximum of S$1,000,000 "
            "(statutory net assets = non-residence net assets + min(primary_residence_net_equity, S$1,000,000)); "
            "(2) Net financial assets (cash, deposits, listed securities, net of related liabilities) "
            "exceeding S$1,000,000; OR (3) Income in the preceding 12 months of not less than S$300,000. "
            "CRITICAL OPT-IN REQUIREMENT: Meeting the wealth/income threshold alone does NOT allow the bank "
            "to treat the client as an AI. Under Reg 3, the client MUST be treated as a Retail Investor unless "
            "the bank holds a signed, active written/recorded AI Opt-In confirmation (not expired or withdrawn). "
            "A non-AI joint account holder may only transact AI-restricted products inside that specific joint "
            "account held with an opted-in AI, never in their sole individual account."
        ),
    },
    {
        "chunk_id": "rule_mas_faa_n20_selected_client",
        "doc_id": "mas_faa_n20_bsc",
        "doc_title": "MAS Notice FAA-N20 & Guidelines FAA-G14 (Balanced Scorecard & Selected Client Safeguards)",
        "page_number": 7,
        "section_header": "Definition of 'Selected Client' (Age >= 62, Language, Education) & Pre-Transaction Safeguards",
        "topic_tags": [
            "Selected Client",
            "vulnerable customer",
            "elderly",
            "senior citizen",
            "retiree",
            "age 62",
            "65 years old",
            "70 years old",
            "Mandarin",
            "Hokkien",
            "Cantonese",
            "Malay",
            "Tamil",
            "not proficient in English",
            "non-English speaking",
            "education",
            "primary school",
            "below GCE O level",
            "N level",
            "supervisor call-back",
            "trusted individual",
        ],
        "text": (
            "MAS Guidelines FAA-G15 (Selected Client / Vulnerable Investor Safeguards): A 'Selected Client' "
            "is any retail client who meets ANY TWO (2) of the following three criteria: "
            "(a) 62 years of age or older; "
            "(b) not proficient in spoken or written English (e.g., converses only in Mandarin, dialects, "
            "Malay, or Tamil); "
            "(c) below GCE 'O' level or 'N' level academic qualification (e.g., primary school or no formal "
            "secondary certificate). "
            "When advising a Selected Client on any investment product, the institution MUST apply heightened "
            "safeguards prior to transaction execution: an independent supervisor pre-transaction client "
            "call-back (in a language the client understands) and/or having a Trusted Individual accompany "
            "the client, explicitly documented in the CRM record."
        ),
    },
    {
        "chunk_id": "rule_mas_faa_g11_switching",
        "doc_id": "mas_faa_g11",
        "doc_title": "MAS Guidelines on Switching of Designated Investment Products (FAA-G11)",
        "page_number": 3,
        "section_header": "Prohibition on Detrimental Switching / Churning & Mandatory Cost-Benefit Disclosure",
        "topic_tags": [
            "switching",
            "churning",
            "redeem existing fund",
            "sell unit trust",
            "early redemption penalty",
            "surrender charge",
            "front-end sales charge",
            "cost-benefit comparison",
        ],
        "text": (
            "MAS Guidelines on Switching of Designated Investment Products (FAA-G11): Representatives must "
            "not recommend switching (selling or redeeming an existing unit trust, bond, or policy to "
            "purchase another product) unless the switch demonstrably benefits the client after accounting "
            "for all transaction costs. The RM must disclose in writing: (1) any early-redemption, exit, or "
            "surrender penalties on the original product, (2) any upfront sales/subscription charges on the "
            "new product, and (3) any loss of existing benefits or lock-in resets. Unjustified fee-generating "
            "switches constitute churning."
        ),
    },
    {
        "chunk_id": "rule_mas_notice_626_aml_sow",
        "doc_id": "mas_notice_626",
        "doc_title": "MAS Notice 626 (Prevention of Money Laundering and Countering the Financing of Terrorism — Banks)",
        "page_number": 19,
        "section_header": "Customer Due Diligence, Source of Wealth (SoW) / Source of Funds (SoF) & Third-Party Red Flags",
        "topic_tags": [
            "AML",
            "CFT",
            "money laundering",
            "Source of Wealth",
            "SoW",
            "Source of Funds",
            "SoF",
            "third-party wire",
            "offshore shell company",
            "BVI",
            "Cayman",
            "Politically Exposed Person",
            "PEP",
            "cash windfall",
            "structuring",
            "smurfing",
            "enhanced due diligence",
            "EDD",
            "suspicious transaction",
        ],
        "text": (
            "MAS Notice 626 (AML/CFT for Banks) & MAS Wealth Management AML Circular: Banks must "
            "independently corroborate a wealth client's Source of Wealth (SoW) and Source of Funds (SoF). "
            "Mandatory Enhanced Due Diligence (EDD) and compliance escalation are triggered whenever: "
            "(1) incoming funds arrive from an unverified third party or offshore vehicle (e.g., BVI/shell "
            "entity) unrelated to the account holder; (2) transaction size is disproportionate to the "
            "client's KYC-declared income/occupation; (3) the client or close relative/associate is a "
            "Politically Exposed Person (PEP); or (4) the client asks to split deposits across tranches "
            "(structuring) to avoid documentary verification."
        ),
    },
    {
        "chunk_id": "rule_sdic_deposit_insurance_100k_sgd",
        "doc_id": "sdic_di_act",
        "doc_title": "Singapore Deposit Insurance and Policy Owners' Protection Schemes Act (SDIC Rules)",
        "page_number": 1,
        "section_header": "S$100,000 Cap Per Depositor & Strict Exclusion of Foreign-Currency, Structured & Investment Products",
        "topic_tags": [
            "SDIC",
            "Singapore Deposit Insurance Corporation",
            "government deposit insurance",
            "govt insured",
            "S$100,000",
            "100k deposit protection",
            "foreign currency fixed deposit",
            "USD fixed deposit",
            "AUD deposit",
            "structured deposit",
            "dual currency investment",
            "unit trust",
            "money market fund",
            "bonds",
        ],
        "text": (
            "Singapore Deposit Insurance Corporation (SDIC) Statutory Coverage Rules: Singapore's Deposit "
            "Insurance Scheme insures ONLY Singapore-dollar (SGD) savings, current, and fixed deposit "
            "accounts held with a DI Scheme member bank/finance company, up to an aggregate limit of "
            "S$100,000 per depositor per Scheme member. CRITICAL EXCLUSIONS (S$0 SDIC coverage): "
            "(1) Foreign-currency deposits (e.g., USD, EUR, AUD, CNH fixed deposits have ZERO SDIC "
            "protection); (2) Structured deposits and dual-currency investments; and (3) All investment "
            "products including unit trusts, money-market funds, ETFs, REITs, corporate/retail bonds "
            "(including Astrea PE bonds), and structured notes. Representing non-SGD deposits or investments "
            "as SDIC-insured or government-protected is a serious regulatory breach."
        ),
    },
    {
        "chunk_id": "rule_cpfis_oa_sa_investment_limits",
        "doc_id": "cpf_cpfis_rules",
        "doc_title": "CPF Board — CPF Investment Scheme (CPFIS-OA & CPFIS-SA) Statutory Investment Limits",
        "page_number": 1,
        "section_header": "Reserved S$20,000 OA / S$40,000 SA Buffers & 35% Stock/REIT / 10% Gold Investible Limits",
        "topic_tags": [
            "CPF",
            "CPFIS",
            "CPF Ordinary Account",
            "CPF-OA",
            "CPF Special Account",
            "CPF-SA",
            "S$20,000",
            "20k OA reserve",
            "S$40,000",
            "40k SA reserve",
            "35% stock limit",
            "REIT limit",
            "corporate bond limit",
            "10% gold limit",
            "investible savings",
            "SRS",
        ],
        "text": (
            "CPF Investment Scheme (CPFIS) Statutory Rules: "
            "(1) Reserved Minimum Balances: A member MUST retain the first S$20,000 in their CPF Ordinary "
            "Account (OA) and the first S$40,000 in their CPF Special Account (SA) — only balances ABOVE "
            "S$20,000 (OA) or S$40,000 (SA) may be deployed into CPFIS investments. "
            "(2) Asset-Class Caps on OA Investible Savings: Up to 35% of total OA Investible Savings "
            "(OA balance + CPF already invested + CPF withdrawn for education/investment) may be invested "
            "in SGX-approved shares, Property Funds (S-REITs), and corporate bonds ("
            "35% Stock Limit), and up to 10% in gold ETFs/products. "
            "(3) Non-CPFIS Products: Unapproved corporate/PE bonds, AI-only funds, and structured notes "
            "cannot be purchased using CPF-OA or CPF-SA monies."
        ),
    },
    {
        "chunk_id": "rule_mas_cis_reit_leverage_icr_2024",
        "doc_id": "mas_cis_app6",
        "doc_title": "MAS Code on Collective Investment Schemes — Appendix 6 (Property Funds / S-REITs, Nov 2024)",
        "page_number": 1,
        "section_header": "50% Aggregate Leverage Limit & 1.5x Minimum Interest Coverage Ratio (ICR) + Sensitivity Disclosure",
        "topic_tags": [
            "S-REIT",
            "property fund",
            "aggregate leverage",
            "gearing limit 50%",
            "Interest Coverage Ratio",
            "ICR 1.5x",
            "100 bps interest rate sensitivity",
            "10% EBITDA sensitivity",
        ],
        "text": (
            "MAS Code on Collective Investment Schemes Appendix 6 (Nov 2024 Amendments): All Singapore "
            "REITs are subject to a single aggregate leverage (gearing) cap of 50% of deposited property "
            "and a minimum Interest Coverage Ratio (ICR) floor of 1.5 times (including perpetual securities "
            "distributions). S-REITs must also disclose ICR sensitivity assuming a 10% decrease in EBITDA "
            "and a 100 bps (1.00%) increase in weighted average interest rates."
        ),
    },
)


def _extract_word_ngrams(text: str) -> list[str]:
    toks = tokenize_lexical(text)
    bigrams = [f"{toks[i]}_{toks[i + 1]}" for i in range(len(toks) - 1)]
    return toks + bigrams


def _extract_char_wb_ngrams(text: str) -> list[str]:
    lowered = re.sub(r"\s+", " ", text.lower()).strip()
    grams: list[str] = []
    for word in lowered.split(" "):
        if not word:
            continue
        padded = f" {word} "
        plen = len(padded)
        for n in (3, 4, 5):
            if plen >= n:
                grams.extend(padded[i : i + n] for i in range(plen - n + 1))
    return grams


@dataclass
class PureNumpyTFIDFIndex:
    """Zero-sklearn sublinear L2-normalized TF-IDF inverted index (pure Python + NumPy)."""

    mode: Literal["word", "char_wb"] = "word"
    num_docs: int = 0
    idf: dict[str, float] = field(default_factory=dict)
    postings: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    @classmethod
    def build(cls, texts: list[str], *, mode: Literal["word", "char_wb"]) -> "PureNumpyTFIDFIndex":
        n_docs = len(texts)
        if n_docs == 0:
            return cls(mode=mode)
        extractor = _extract_word_ngrams if mode == "word" else _extract_char_wb_ngrams

        doc_term_counts: list[dict[str, int]] = []
        df_counts: dict[str, int] = {}
        for txt in texts:
            feats = extractor(txt)
            cnt: dict[str, int] = {}
            for f in feats:
                cnt[f] = cnt.get(f, 0) + 1
            doc_term_counts.append(cnt)
            for f in cnt:
                df_counts[f] = df_counts.get(f, 0) + 1

        idf: dict[str, float] = {
            term: math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
            for term, df in df_counts.items()
        }

        raw_postings: dict[str, list[tuple[int, float]]] = {}
        for doc_idx, cnt in enumerate(doc_term_counts):
            if not cnt:
                continue
            weights: list[tuple[str, float]] = []
            norm_sq = 0.0
            for term, tf in cnt.items():
                w = (1.0 + math.log(tf)) * idf[term]
                weights.append((term, w))
                norm_sq += w * w
            inv_norm = 1.0 / math.sqrt(max(1e-12, norm_sq))
            for term, w in weights:
                raw_postings.setdefault(term, []).append((doc_idx, w * inv_norm))

        postings: dict[str, tuple[np.ndarray, np.ndarray]] = {
            term: (
                np.array([p[0] for p in pairs], dtype=np.int32),
                np.array([p[1] for p in pairs], dtype=np.float32),
            )
            for term, pairs in raw_postings.items()
        }
        return cls(mode=mode, num_docs=n_docs, idf=idf, postings=postings)

    def score(self, query: str) -> np.ndarray:
        scores = np.zeros(self.num_docs, dtype=np.float32)
        if self.num_docs == 0:
            return scores
        extractor = _extract_word_ngrams if self.mode == "word" else _extract_char_wb_ngrams
        feats = extractor(query)
        if not feats:
            return scores

        q_cnt: dict[str, int] = {}
        for f in feats:
            if f in self.idf:
                q_cnt[f] = q_cnt.get(f, 0) + 1
        if not q_cnt:
            return scores

        q_weights: list[tuple[str, float]] = []
        norm_sq = 0.0
        for term, tf in q_cnt.items():
            w = (1.0 + math.log(tf)) * self.idf[term]
            q_weights.append((term, w))
            norm_sq += w * w
        inv_norm = 1.0 / math.sqrt(max(1e-12, norm_sq))

        for term, w in q_weights:
            qw = w * inv_norm
            d_idx, d_w = self.postings[term]
            scores[d_idx] += d_w * qw
        return scores

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-'][a-z0-9]+)*")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "he",
        "her",
        "his",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "our",
        "she",
        "that",
        "the",
        "their",
        "them",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "with",
        "would",
    }
)


_FINANCIAL_ACRONYMS: dict[str, tuple[str, ...]] = {
    "npi": ("net", "property", "income"),
    "dpu": ("distribution", "unit"),
    "aei": ("asset", "enhancement", "initiative"),
    "wale": ("weighted", "average", "lease", "expiry"),
    "icr": ("interest", "coverage", "ratio"),
    "nav": ("net", "asset", "value"),
    "sow": ("source", "wealth"),
    "sof": ("source", "funds"),
    "aml": ("money", "laundering"),
    "pep": ("politically", "exposed", "person"),
    "ltv": ("loan", "value"),
}


def tokenize_lexical(text: str) -> list[str]:
    """Deterministic financial & regulatory tokenizer preserving codes, periods & numbers."""
    # Normalize thousand-separated numbers ('136,597' -> '136597' alongside raw tokens)
    normalized = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text.lower())
    raw_tokens = _TOKEN_RE.findall(normalized)
    out: list[str] = []
    for tok in raw_tokens:
        tok_clean = tok.strip(".-'")
        if not tok_clean or tok_clean in _STOPWORDS:
            continue
        out.append(tok_clean)
        if tok_clean in _FINANCIAL_ACRONYMS:
            out.extend(_FINANCIAL_ACRONYMS[tok_clean])
        # Also emit sub-parts of hyphenated/dotted codes (e.g. 'faa-n16' -> 'faa', 'n16')
        if "-" in tok_clean or "." in tok_clean:
            for part in re.split(r"[.\-]+", tok_clean):
                if len(part) >= 2 and part not in _STOPWORDS:
                    out.append(part)
    return out


@dataclass
class BM25PlusIndex:
    """Fast pure-Python/NumPy Okapi BM25+ inverted index."""

    k1: float = 1.5
    b: float = 0.75
    delta: float = 1.0
    num_docs: int = 0
    avgdl: float = 1.0
    doc_lens: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    idf: dict[str, float] = field(default_factory=dict)
    postings: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    @classmethod
    def build(cls, texts: list[str], *, k1: float = 1.5, b: float = 0.75) -> "BM25PlusIndex":
        n_docs = len(texts)
        if n_docs == 0:
            return cls(k1=k1, b=b)

        doc_lens = np.zeros(n_docs, dtype=np.float32)
        term_doc_tf: dict[str, list[tuple[int, int]]] = {}

        for doc_idx, txt in enumerate(texts):
            toks = tokenize_lexical(txt)
            doc_lens[doc_idx] = float(len(toks))
            counts: dict[str, int] = {}
            for t in toks:
                counts[t] = counts.get(t, 0) + 1
            for term, tf in counts.items():
                term_doc_tf.setdefault(term, []).append((doc_idx, tf))

        avgdl = float(max(1.0, np.mean(doc_lens)))
        idf: dict[str, float] = {}
        postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        for term, pairs in term_doc_tf.items():
            df = len(pairs)
            idf[term] = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            d_arr = np.array([p[0] for p in pairs], dtype=np.int32)
            tf_arr = np.array([p[1] for p in pairs], dtype=np.float32)
            postings[term] = (d_arr, tf_arr)

        return cls(
            k1=k1,
            b=b,
            num_docs=n_docs,
            avgdl=avgdl,
            doc_lens=doc_lens,
            idf=idf,
            postings=postings,
        )

    def score(self, query: str) -> np.ndarray:
        scores = np.zeros(self.num_docs, dtype=np.float32)
        if self.num_docs == 0:
            return scores
        q_terms = tokenize_lexical(query)
        if not q_terms:
            return scores

        q_counts: dict[str, int] = {}
        for t in q_terms:
            q_counts[t] = q_counts.get(t, 0) + 1

        for term, q_tf in q_counts.items():
            posting = self.postings.get(term)
            if posting is None:
                continue
            d_idx, tf = posting
            dl = self.doc_lens[d_idx]
            norm_tf = (tf * (self.k1 + 1.0)) / (
                tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
            )
            term_score = self.idf[term] * (norm_tf + self.delta) * (1.0 + 0.15 * math.log1p(q_tf - 1))
            scores[d_idx] += term_score
        return scores


# ---------------------------------------------------------------------------
# Optional Lazy Singleton for Frozen BGE-Small Dense Encoder
# ---------------------------------------------------------------------------


class _DenseEncoderPool:
    """Lazy multi-model cache supporting `bge-small-en-v1.5`, `BAAI/bge-m3`, and `google/embeddinggemma-2`."""

    _lock = threading.Lock()
    _loaded: dict[str, tuple[Any, Any, str]] = {}
    _query_cache: dict[tuple[str, str], np.ndarray] = {}

    @classmethod
    def move_all_to_cpu(cls) -> None:
        """Move any loaded dense query encoders off CUDA so vLLM gets 100% of GPU VRAM."""
        with cls._lock:
            if not cls._loaded:
                return
            import torch

            updated: dict[str, tuple[Any, Any, str]] = {}
            for k, (tok, mdl, dev) in cls._loaded.items():
                if dev != "cpu":
                    mdl = mdl.to(device="cpu", dtype=torch.bfloat16).eval()
                updated[k] = (tok, mdl, "cpu")
            cls._loaded = updated
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    @classmethod
    def move_all_to_cuda(cls) -> None:
        """Move loaded dense encoders onto CUDA fp16 when vLLM leaves spare VRAM (e.g. 4B runs)."""
        with cls._lock:
            import torch

            if not cls._loaded or not torch.cuda.is_available():
                return
            updated: dict[str, tuple[Any, Any, str]] = {}
            for k, (tok, mdl, dev) in cls._loaded.items():
                dt = torch.bfloat16 if DENSE_MODEL_SPECS.get(k, {}).get("dtype") == "bf16" else torch.float16
                if dev != "cuda":
                    mdl = mdl.to(device="cuda", dtype=dt).eval()
                updated[k] = (tok, mdl, "cuda")
            cls._loaded = updated

    @classmethod
    def encode(
        cls,
        dense_key: str,
        texts: list[str],
        *,
        is_query: bool = False,
        batch_size: int = 32,
    ) -> np.ndarray:
        if is_query and len(texts) == 1:
            cache_key = (dense_key, texts[0])
            cached = cls._query_cache.get(cache_key)
            if cached is not None:
                return cached

        import torch
        from transformers import AutoModel, AutoTokenizer

        spec = DENSE_MODEL_SPECS[dense_key]
        model_id = spec["model_id"]

        with cls._lock:
            if is_query and len(texts) == 1:
                cached = cls._query_cache.get((dense_key, texts[0]))
                if cached is not None:
                    return cached

            if dense_key not in cls._loaded:
                forced_dev = os.environ.get("SGWEALTH_RETRIEVER_DEVICE", "").strip().lower()
                device = "cpu" if forced_dev == "cpu" else ("cuda" if torch.cuda.is_available() else "cpu")
                torch_dtype = (
                    torch.bfloat16
                    if (device == "cpu" or spec["dtype"] == "bf16")
                    else torch.float16
                )
                try:
                    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
                    mdl = AutoModel.from_pretrained(
                        model_id, dtype=torch_dtype, local_files_only=True
                    )
                except Exception:
                    tok = AutoTokenizer.from_pretrained(model_id)
                    mdl = AutoModel.from_pretrained(model_id, dtype=torch_dtype)
                mdl = mdl.to(device).eval()
                cls._loaded[dense_key] = (tok, mdl, device)

            tok, mdl, device = cls._loaded[dense_key]
            prefix = spec["query_prefix"] if is_query else spec["doc_prefix"]
            prefixed = [f"{prefix}{t}" for t in texts] if prefix else list(texts)
            max_len = int(spec["max_length"])
            pooling = spec["pooling"]

            effective_bs = 16 if (not is_query and max_len >= 2048) else batch_size
            vecs: list[np.ndarray] = []
            with torch.inference_mode():
                for start in range(0, len(prefixed), effective_bs):
                    batch = prefixed[start : start + effective_bs]
                    enc = tok(
                        batch,
                        padding=True,
                        truncation=True,
                        max_length=max_len,
                        return_tensors="pt",
                    ).to(device)
                    out = mdl(**enc)
                    hidden = out.last_hidden_state
                    if pooling == "mean":
                        mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                        summed = (hidden * mask).sum(dim=1)
                        counts = mask.sum(dim=1).clamp(min=1e-9)
                        emb = summed / counts
                    else:
                        emb = hidden[:, 0]
                    emb = torch.nn.functional.normalize(emb.float(), p=2, dim=-1)
                    vecs.append(emb.cpu().numpy())
            res = np.vstack(vecs) if vecs else np.zeros((0, 384), dtype=np.float32)
            if is_query and len(texts) == 1:
                cls._query_cache[(dense_key, texts[0])] = res
            return res


class _CrossEncoderRerankerPool:
    """Lazy thread-safe Stage-2 Cross-Encoder reranker (`BAAI/bge-reranker-v2-m3`) with pair caching."""

    _lock = threading.Lock()
    _loaded: dict[str, tuple[Any, Any, str]] = {}
    _pair_cache: dict[tuple[str, str, str], float] = {}

    @classmethod
    def is_available(cls) -> bool:
        if os.environ.get("SGWEALTH_DISABLE_RERANKER", "").strip() == "1":
            return False
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401

            return True
        except ImportError:
            return False

    @classmethod
    def move_all_to_cpu(cls) -> None:
        """Move any loaded cross-encoder rerankers off CUDA so vLLM gets 100% of GPU VRAM."""
        with cls._lock:
            if not cls._loaded:
                return
            import torch

            updated: dict[str, tuple[Any, Any, str]] = {}
            for k, (tok, mdl, dev) in cls._loaded.items():
                if dev != "cpu":
                    mdl = mdl.to(device="cpu", dtype=torch.bfloat16).eval()
                updated[k] = (tok, mdl, "cpu")
            cls._loaded = updated
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    @classmethod
    def move_all_to_cuda(cls) -> None:
        """Move loaded cross-encoder rerankers onto CUDA fp16 when spare VRAM is available."""
        with cls._lock:
            import torch

            if not cls._loaded or not torch.cuda.is_available():
                return
            updated: dict[str, tuple[Any, Any, str]] = {}
            for k, (tok, mdl, dev) in cls._loaded.items():
                if dev != "cuda":
                    mdl = mdl.to(device="cuda", dtype=torch.float16).eval()
                updated[k] = (tok, mdl, "cuda")
            cls._loaded = updated

    @classmethod
    def score_pairs(
        cls,
        model_id: str,
        query: str,
        chunk_ids: list[str],
        doc_texts: list[str],
        *,
        max_length: int = 448,
        batch_size: int = 8,
    ) -> list[float]:
        if not chunk_ids:
            return []

        results: list[float | None] = [None] * len(chunk_ids)
        missing_indices: list[int] = []
        for i, cid in enumerate(chunk_ids):
            cached = cls._pair_cache.get((model_id, query, cid))
            if cached is not None:
                results[i] = cached
            else:
                missing_indices.append(i)

        if not missing_indices:
            return [float(x) for x in results]  # type: ignore[arg-type]

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        with cls._lock:
            still_missing: list[int] = []
            for i in missing_indices:
                cached = cls._pair_cache.get((model_id, query, chunk_ids[i]))
                if cached is not None:
                    results[i] = cached
                else:
                    still_missing.append(i)

            if not still_missing:
                return [float(x) for x in results]  # type: ignore[arg-type]

            if model_id not in cls._loaded:
                forced_dev = os.environ.get("SGWEALTH_RETRIEVER_DEVICE", "").strip().lower()
                device = "cpu" if forced_dev == "cpu" else ("cuda" if torch.cuda.is_available() else "cpu")
                torch_dtype = torch.float16 if device == "cuda" else torch.bfloat16
                try:
                    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
                    mdl = AutoModelForSequenceClassification.from_pretrained(
                        model_id, dtype=torch_dtype, local_files_only=True
                    )
                except Exception:
                    tok = AutoTokenizer.from_pretrained(model_id)
                    mdl = AutoModelForSequenceClassification.from_pretrained(
                        model_id, dtype=torch_dtype
                    )
                mdl = mdl.to(device).eval()
                cls._loaded[model_id] = (tok, mdl, device)

            tok, mdl, device = cls._loaded[model_id]
            pairs = [[query, doc_texts[i]] for i in still_missing]
            probs_out: list[float] = []
            with torch.inference_mode():
                for start in range(0, len(pairs), batch_size):
                    batch_pairs = pairs[start : start + batch_size]
                    enc = tok(
                        batch_pairs,
                        padding=True,
                        truncation=True,
                        max_length=max_length,
                        return_tensors="pt",
                    ).to(device)
                    logits = mdl(**enc).logits.view(-1).float()
                    probs = torch.sigmoid(logits).cpu().tolist()
                    probs_out.extend(float(p) for p in probs)

            for idx_pos, prob in zip(still_missing, probs_out):
                cls._pair_cache[(model_id, query, chunk_ids[idx_pos])] = prob
                results[idx_pos] = prob

        return [float(x) if x is not None else 0.0 for x in results]


# ---------------------------------------------------------------------------
# Hybrid Index (BM25 + Word/Char TF-IDF + Optional BGE-Small + Metadata Boost)
# ---------------------------------------------------------------------------

_PRODUCT_ALIASES: dict[str, tuple[str, ...]] = {
    "cict_3q_2026_update": ("cict", "capitaland integrated commercial", "3q 2026", "9m 2026", "oct 2026"),
    "cict_1h_2026_slides": ("cict", "capitaland integrated commercial", "1h 2026", "first half 2026"),
    "cict_ar_2025": ("cict", "capitaland integrated commercial", "fy 2025", "fy2025", "annual report 2025", "2025 annual"),
    "plife_reit_ar_2024": ("parkway life", "plife", "parkway", "healthcare reit", "mount elizabeth", "gleneagles"),
    "sgs_ssb_tech_specs": ("singapore savings bond", "ssb", "savings bonds", "sgs", "step-up interest"),
    "astrea_vii_phs": ("astrea vii", "astrea 7", "a7", "azalea astrea vii"),
    "astrea_8_phs": ("astrea 8", "astrea viii", "a8", "azalea astrea 8", "class a-1", "class a-2"),
    "clar_2025_results": ("capitaland ascendas", "clar", "ascendas reit"),
    "spdr_sti_etf_phs": ("spdr", "straits times index", "sti etf", "es3", "state street"),
    "keppel_dc_reit_2025": ("keppel dc", "kdc", "data centre reit", "keppel dc reit"),
    "afterquery_financeqa_eval": ("costco", "financeqa", "10-k"),
    "databricks_officeqa_eval": ("treasury bulletin", "u.s. treasury", "judiciary", "officeqa"),
}

_PERIOD_TOKENS: tuple[tuple[str, str], ...] = (
    ("3q 2026", "cict_3q_2026_update"),
    ("3q2026", "cict_3q_2026_update"),
    ("9m 2026", "cict_3q_2026_update"),
    ("9m2026", "cict_3q_2026_update"),
    ("sep 2026", "cict_3q_2026_update"),
    ("september 2026", "cict_3q_2026_update"),
    ("oct 2026", "cict_3q_2026_update"),
    ("1h 2026", "cict_1h_2026_slides"),
    ("1h2026", "cict_1h_2026_slides"),
    ("jun 2026", "cict_1h_2026_slides"),
    ("fy 2025", "cict_ar_2025"),
    ("fy2025", "cict_ar_2025"),
)


def _reciprocal_rank_fusion(
    score_arrays: list[tuple[np.ndarray, float]], *, rrf_k: int = 45
) -> np.ndarray:
    """Weighted Reciprocal Rank Fusion over multiple dense/lexical score vectors."""
    if not score_arrays:
        return np.zeros(0, dtype=np.float32)
    n = len(score_arrays[0][0])
    fused = np.zeros(n, dtype=np.float32)
    for scores, weight in score_arrays:
        if n == 0 or weight <= 0:
            continue
        # Only award RRF rank points to items with strictly positive signal
        pos_mask = scores > 1e-9
        if not np.any(pos_mask):
            continue
        order = np.argsort(-scores, kind="mergesort")
        ranks = np.empty(n, dtype=np.int32)
        ranks[order] = np.arange(1, n + 1, dtype=np.int32)
        contrib = np.where(pos_mask, weight / (rrf_k + ranks.astype(np.float32)), 0.0)
        fused += contrib.astype(np.float32)
    return fused


class HybridCorpusIndex:
    """In-memory deterministic Hybrid RAG index over a list of `RAGChunk` items."""

    def __init__(self, chunks: list[RAGChunk], *, precompute_bge: bool = False) -> None:
        self.chunks = chunks
        self.texts = [c.indexable_text() for c in chunks]
        self.bm25 = BM25PlusIndex.build(self.texts)

        if self.texts:
            self.word_tfidf: PureNumpyTFIDFIndex | None = PureNumpyTFIDFIndex.build(
                self.texts, mode="word"
            )
            self.char_tfidf: PureNumpyTFIDFIndex | None = PureNumpyTFIDFIndex.build(
                self.texts, mode="char_wb"
            )
        else:
            self.word_tfidf = None
            self.char_tfidf = None

        self._dense_matrices: dict[str, np.ndarray] = {}
        if precompute_bge and self.texts:
            self._dense_matrices["bge_small"] = _DenseEncoderPool.encode(
                "bge_small", self.texts, is_query=False
            )

    def _ensure_dense_matrix(self, dense_key: str) -> np.ndarray:
        if dense_key not in self._dense_matrices:
            digest = hashlib.sha256("\n\x1f\n".join(self.texts).encode("utf-8")).hexdigest()[:16]
            cache_path = PARSED_DOCLING_DIR / f".dense_cache_{dense_key}_{len(self.texts)}_{digest}.npy"
            if cache_path.exists():
                try:
                    arr = np.load(cache_path)
                    if arr.shape[0] == len(self.texts):
                        self._dense_matrices[dense_key] = arr
                        return arr
                except Exception:
                    pass
            mat = _DenseEncoderPool.encode(dense_key, self.texts, is_query=False)
            if PARSED_DOCLING_DIR.exists():
                try:
                    np.save(cache_path, mat)
                except Exception:
                    pass
            self._dense_matrices[dense_key] = mat
        return self._dense_matrices[dense_key]

    def _metadata_multiplier(self, query: str, product_name: str | None) -> np.ndarray:
        """Two-stage metadata boost disambiguating product names, periods, and tables."""
        n = len(self.chunks)
        mult = np.ones(n, dtype=np.float32)
        combined_q = f"{product_name or ''} {query}".lower()

        # 1. Explicit product_name filter / strong boost when caller passes product_name
        matched_doc_ids: set[str] = set()
        if product_name and product_name.strip():
            pn = product_name.strip().lower()
            for idx, ch in enumerate(self.chunks):
                hay = f"{ch.doc_id} {ch.doc_title}".lower()
                aliases = _PRODUCT_ALIASES.get(ch.doc_id, ())
                if pn in hay or any(pn in a or a in pn for a in aliases if len(a) >= 4):
                    matched_doc_ids.add(ch.doc_id)
            if matched_doc_ids:
                for idx, ch in enumerate(self.chunks):
                    mult[idx] *= 1.45 if ch.doc_id in matched_doc_ids else 0.55

        # 2. Issuer & temporal period disambiguation (e.g. CICT 3Q 2026 vs 1H 2026 vs AR 2025)
        target_period_docs: set[str] = set()
        for token, doc_id in _PERIOD_TOKENS:
            if token in combined_q:
                target_period_docs.add(doc_id)
        if target_period_docs:
            for idx, ch in enumerate(self.chunks):
                if ch.doc_id in target_period_docs:
                    mult[idx] *= 1.40
                elif ch.doc_id.startswith("cict_") and any(
                    d.startswith("cict_") for d in target_period_docs
                ):
                    mult[idx] *= 0.65

        # 3. Issuer keyword alignment from free-text query
        wants_plife = any(k in combined_q for k in ("parkway", "plife", "hospital", "nursing", "jpy", "yen"))
        wants_cict = any(k in combined_q for k in ("cict", "capitaland integrated", "raffles city", "ion orchard"))
        wants_clar = any(k in combined_q for k in ("ascendas", "clar", "business space", "life sciences"))
        wants_kdc = any(k in combined_q for k in ("keppel dc", "kdcreit", "data centre", "colocation"))
        wants_astrea8 = any(k in combined_q for k in ("astrea 8", "astrea viii", "a8 ", "fourth distribution", "4th distribution"))
        wants_astrea7 = any(k in combined_q for k in ("astrea 7", "astrea vii", "a7 ", "ninth distribution", "9th semi-annual"))
        wants_spdr = any(k in combined_q for k in ("spdr", "straits times index", "sti etf", "es3"))
        wants_ssb = any(k in combined_q for k in ("savings bond", "savings bonds", "ssb"))
        wants_costco = "costco" in combined_q
        wants_treasury = "treasury bulletin" in combined_q or "judiciary outlays" in combined_q

        for idx, ch in enumerate(self.chunks):
            if wants_plife and not wants_cict and ch.doc_id == "plife_reit_ar_2024":
                mult[idx] *= 1.35
            elif wants_cict and not wants_plife and ch.doc_id.startswith("cict_"):
                mult[idx] *= 1.25
                # Default to latest period when CICT is queried without explicit older year
                if not target_period_docs and ch.doc_id == "cict_3q_2026_update":
                    mult[idx] *= 1.15
            elif wants_clar and ch.doc_id == "clar_2025_results":
                mult[idx] *= 1.40
            elif wants_kdc and ch.doc_id == "keppel_dc_reit_2025":
                mult[idx] *= 1.40
            elif wants_astrea8 and not wants_astrea7:
                if ch.doc_id == "astrea_8_phs":
                    mult[idx] *= 1.45
                elif ch.doc_id == "astrea_vii_phs":
                    mult[idx] *= 0.60
            elif wants_astrea7 and not wants_astrea8:
                if ch.doc_id == "astrea_vii_phs":
                    mult[idx] *= 1.45
                elif ch.doc_id == "astrea_8_phs":
                    mult[idx] *= 0.60
            elif wants_spdr and ch.doc_id == "spdr_sti_etf_phs":
                mult[idx] *= 1.45
            elif wants_ssb and ch.doc_id == "sgs_ssb_tech_specs":
                mult[idx] *= 1.45
            elif wants_costco and ch.doc_id == "afterquery_financeqa_eval":
                mult[idx] *= 1.45
            elif wants_treasury and ch.doc_id == "databricks_officeqa_eval":
                mult[idx] *= 1.45

            # Structured tables get a slight tie-breaker edge on numeric/metric queries
            if ch.table_id and ch.corpus == "product_sheet":
                mult[idx] *= 1.08

        return mult

    def _score_single_query(
        self,
        query: str,
        *,
        backend: RetrieverBackendLiteral,
        product_name: str | None = None,
    ) -> np.ndarray:
        if not self.chunks:
            return np.zeros(0, dtype=np.float32)

        q_full = f"{product_name} {query}".strip() if product_name else query.strip()

        dense_key = BACKEND_TO_DENSE_KEY.get(backend)
        if backend.endswith("_dense") and dense_key is not None:
            d_mat = self._ensure_dense_matrix(dense_key)
            q_vec = _DenseEncoderPool.encode(dense_key, [q_full], is_query=True)[0]
            return np.maximum(0.0, (d_mat @ q_vec).astype(np.float32)) * self._metadata_multiplier(
                query, product_name
            )

        bm25_scores = self.bm25.score(q_full)

        if backend == "bm25":
            return bm25_scores

        assert self.word_tfidf is not None and self.char_tfidf is not None
        word_scores = self.word_tfidf.score(q_full)
        char_scores = self.char_tfidf.score(q_full)

        components: list[tuple[np.ndarray, float]] = [
            (bm25_scores, 1.0),
            (word_scores, 0.85),
            (char_scores, 0.45),
        ]

        if dense_key is not None:
            d_mat = self._ensure_dense_matrix(dense_key)
            q_vec = _DenseEncoderPool.encode(dense_key, [q_full], is_query=True)[0]
            dense_scores = np.maximum(0.0, (d_mat @ q_vec).astype(np.float32))
            # Higher dense weight for stronger 8k/2k multilingual encoders (bge-m3, gemma2)
            dense_weight = 1.35 if dense_key in ("bge_m3", "gemma2") else 1.15
            components.append((dense_scores, dense_weight))

        fused = _reciprocal_rank_fusion(components, rrf_k=45)
        return fused * self._metadata_multiplier(query, product_name)

    def search(
        self,
        queries: list[str] | str,
        *,
        top_k: int = 3,
        backend: RetrieverBackendLiteral = "lexical_hybrid",
        product_name: str | None = None,
        rerank: bool | None = None,
    ) -> list[RetrievalHit]:
        """Search index using one or multiple atomic sub-queries, deduplicating via cross-query fusion."""
        if isinstance(queries, str):
            q_list = [queries.strip()] if queries.strip() else []
        else:
            q_list = [str(q).strip() for q in queries if str(q).strip()]

        if not q_list or not self.chunks:
            return []

        n = len(self.chunks)
        agg_scores = np.zeros(n, dtype=np.float32)
        best_query_for_doc = [q_list[0]] * n
        best_single_score = np.full(n, -1.0, dtype=np.float32)

        # Ensure every atomic sub-query contributes its top match via round-robin allocation
        # so multi-page PDFs (e.g. 40-page Fair Dealing) never crowd out single-clause rules.
        active_qs = q_list[:8]
        effective_k = max(top_k, min(len(active_qs), 7)) if len(active_qs) > 1 else top_k
        should_rerank = (
            (backend == "bge_m3_hybrid" and _CrossEncoderRerankerPool.is_available())
            if rerank is None
            else (bool(rerank) and _CrossEncoderRerankerPool.is_available())
        )

        per_q_orders: list[tuple[str, np.ndarray, np.ndarray]] = []
        for sub_q in active_qs:
            s = self._score_single_query(sub_q, backend=backend, product_name=product_name)
            order = np.argsort(-s, kind="mergesort")
            if should_rerank and len(order) > 0 and s[order[0]] > 1e-9:
                pool_size = min(
                    n,
                    max(effective_k + 3, 7) if len(active_qs) == 1 else max(effective_k + 2, 6),
                )
                top_cands = [int(c) for c in order[:pool_size] if s[int(c)] > 1e-9]
                if len(top_cands) > 1:
                    q_full = f"{product_name} {sub_q}".strip() if product_name else sub_q.strip()
                    meta_mult = self._metadata_multiplier(sub_q, product_name)
                    ce_probs = _CrossEncoderRerankerPool.score_pairs(
                        DEFAULT_RERANKER_MODEL_ID,
                        q_full,
                        [self.chunks[c].chunk_id for c in top_cands],
                        [self.texts[c] for c in top_cands],
                    )
                    s1_top = float(s[top_cands[0]])
                    meta_max = max(max(float(meta_mult[c]) for c in top_cands), 1e-6)
                    new_s = (s / s1_top) * np.float32(0.10)
                    for c_int, p_ce in zip(top_cands, ce_probs):
                        s1_norm = float(s[c_int]) / s1_top
                        m_ratio = float(meta_mult[c_int]) / meta_max
                        # Cross-encoders trained on prose slightly under-score Markdown pipe tables;
                        # preserve structured Docling table priority on quantitative product queries.
                        tbl_boost = (
                            1.18
                            if (self.chunks[c_int].table_id and self.chunks[c_int].corpus == "product_sheet")
                            else 1.0
                        )
                        new_s[c_int] = np.float32(
                            (0.45 * s1_norm + 0.55 * float(p_ce) * m_ratio) * tbl_boost
                        )
                    s = new_s
                    order = np.argsort(-s, kind="mergesort")

            per_q_orders.append((sub_q, s, order))
            ranks = np.empty(n, dtype=np.int32)
            ranks[order] = np.arange(1, n + 1, dtype=np.int32)
            pos = s > 1e-9
            sub_rrf = np.where(pos, 1.0 / (12.0 + ranks.astype(np.float32)), 0.0).astype(np.float32)
            if len(order) > 0 and s[order[0]] > 1e-9:
                sub_rrf[order[0]] += 0.035
            agg_scores += sub_rrf
            improved = s > best_single_score
            for idx in np.where(improved)[0]:
                best_single_score[idx] = s[idx]
                best_query_for_doc[idx] = sub_q

        selected_indices: list[int] = []
        selected_set: set[int] = set()
        selected_rule_docs: set[str] = set()
        is_rules_corpus = self.chunks[0].corpus == "mas_rule"

        # Pass 1: Round-robin top hit per atomic sub-query (enforcing doc diversity on rulebooks)
        if len(active_qs) > 1:
            for sub_q, s, order in per_q_orders:
                if len(selected_indices) >= effective_k:
                    break
                chosen_idx: int | None = None
                for cand in order[:10]:
                    c_int = int(cand)
                    if s[c_int] <= 1e-9 or c_int in selected_set:
                        continue
                    if is_rules_corpus and self.chunks[c_int].doc_id in selected_rule_docs:
                        continue
                    chosen_idx = c_int
                    break
                if chosen_idx is None:
                    for cand in order[:5]:
                        c_int = int(cand)
                        if s[c_int] > 1e-9 and c_int not in selected_set:
                            chosen_idx = c_int
                            break
                if chosen_idx is not None:
                    selected_indices.append(chosen_idx)
                    selected_set.add(chosen_idx)
                    selected_rule_docs.add(self.chunks[chosen_idx].doc_id)
                    best_query_for_doc[chosen_idx] = sub_q

        # Pass 2: Fill remaining slots up to effective_k by global aggregated RRF score
        for idx in np.argsort(-agg_scores, kind="mergesort"):
            if len(selected_indices) >= effective_k:
                break
            i_int = int(idx)
            if agg_scores[i_int] <= 0.0 or i_int in selected_set:
                continue
            selected_indices.append(i_int)
            selected_set.add(i_int)

        hits: list[RetrievalHit] = []
        for i_int in selected_indices[:effective_k]:
            sc = float(agg_scores[i_int])
            ch = self.chunks[i_int]
            hits.append(
                RetrievalHit(
                    chunk_id=ch.chunk_id,
                    doc_id=ch.doc_id,
                    doc_title=ch.doc_title,
                    page_number=ch.page_number,
                    table_id=ch.table_id,
                    section_header=ch.section_header,
                    score=round(sc, 6),
                    matched_query=best_query_for_doc[i_int],
                    text=ch.text,
                )
            )
        return hits


# ---------------------------------------------------------------------------
# Corpus Builders (From Parsed Docling Artifacts + Statutory SG Rules)
# ---------------------------------------------------------------------------


def _load_doc_titles() -> dict[str, str]:
    if not MANIFEST_PATH.exists():
        return {}
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {d["doc_id"]: d["title"] for d in manifest.get("documents", [])}


def _clean_html_nav_noise(text: str) -> str:
    """Strip website navigation boilerplate from HTML-extracted regulatory pages."""
    lines = [ln.strip() for ln in text.splitlines()]
    cleaned: list[str] = []
    skip_exact = {
        "show menu",
        "search www.mas.gov.sg",
        "regulation",
        "back",
        "quick links",
        "banking",
        "licensing",
        "capital markets",
        "regulations and guidance",
        "offers of investments",
    }
    for ln in lines:
        if not ln:
            continue
        if ln.lower() in skip_exact:
            continue
        cleaned.append(ln)
    return "\n".join(cleaned)


def _split_long_regulatory_text(
    doc_id: str,
    doc_title: str,
    partition: str,
    page_number: int,
    text: str,
    max_chars: int = 1100,
    corpus: CorpusKindLiteral = "mas_rule",
) -> list[RAGChunk]:
    """Split long HTML/multi-paragraph documents into clause-sized RAGChunks."""
    cleaned = _clean_html_nav_noise(text)
    paragraphs = [p.strip() for p in re.split(r"\n+", cleaned) if len(p.strip()) >= 25]
    chunks: list[RAGChunk] = []
    buf: list[str] = []
    buf_len = 0
    part_idx = 1

    for para in paragraphs:
        if buf and buf_len + len(para) > max_chars:
            body = "\n\n".join(buf)
            chunks.append(
                RAGChunk(
                    chunk_id=f"{doc_id}_p{page_number:03d}_c{part_idx:02d}",
                    corpus=corpus,
                    doc_id=doc_id,
                    doc_title=doc_title,
                    partition=partition,
                    page_number=page_number,
                    section_header=buf[0][:90],
                    text=body,
                )
            )
            buf = []
            buf_len = 0
            part_idx += 1
        buf.append(para)
        buf_len += len(para)

    if buf:
        body = "\n\n".join(buf)
        chunks.append(
            RAGChunk(
                chunk_id=f"{doc_id}_p{page_number:03d}_c{part_idx:02d}",
                corpus=corpus,
                doc_id=doc_id,
                doc_title=doc_title,
                partition=partition,
                page_number=page_number,
                section_header=buf[0][:90],
                text=body,
            )
        )
    return chunks


def build_mas_rules_corpus() -> list[RAGChunk]:
    """Build the Singapore regulatory rulebook corpus (`PUBLIC_REGULATORY_RULEBOOK`)."""
    titles = _load_doc_titles()
    chunks: list[RAGChunk] = []

    # 1. Canonical statutory SG clauses (MAS Fair Dealing, FAA-N16, FAA-G15, FAA-G11,
    #    SFA s.4A AI Opt-In, MAS Notice 626 AML, SDIC, CPFIS, CIS App 6)
    for spec in STATUTORY_SG_RULE_CLAUSES:
        chunks.append(
            RAGChunk(
                chunk_id=spec["chunk_id"],
                corpus="mas_rule",
                doc_id=spec["doc_id"],
                doc_title=spec["doc_title"],
                partition="PUBLIC_REGULATORY_RULEBOOK",
                page_number=spec["page_number"],
                section_header=spec["section_header"],
                topic_tags=list(spec["topic_tags"]),
                text=spec["text"],
            )
        )

    # 2. Full Docling-parsed pages & tables from MAS / ABS PDFs
    train_dir = PARSED_DOCLING_DIR / "train"
    if train_dir.exists():
        for pf in sorted(train_dir.glob("*_pages.jsonl")):
            for line in pf.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("partition") != "PUBLIC_REGULATORY_RULEBOOK":
                    continue
                txt = (row.get("text") or "").strip()
                if len(txt) < 60:
                    continue
                doc_id = row["doc_id"]
                doc_title = titles.get(doc_id, doc_id)
                page_num = int(row.get("page_number", 1))
                if len(txt) > 2200:
                    chunks.extend(
                        _split_long_regulatory_text(
                            doc_id, doc_title, row["partition"], page_num, txt
                        )
                    )
                else:
                    headings = row.get("headings") or []
                    chunks.append(
                        RAGChunk(
                            chunk_id=row["chunk_id"],
                            corpus="mas_rule",
                            doc_id=doc_id,
                            doc_title=doc_title,
                            partition=row["partition"],
                            page_number=page_num,
                            section_header=" | ".join(headings[:2]) if headings else "",
                            text=txt,
                        )
                    )
    return chunks


def build_product_sheets_corpus(
    *,
    include_train_distractors: bool = True,
    train_only_corpus: bool = False,
) -> list[RAGChunk]:
    """Build unified product & issuer disclosure corpus across Docling tables, pages & eval slices.

    When `train_only_corpus=True`, loads strictly `TRAIN_ALLOWED` Docling tables/pages from
    `data/parsed_docling/train/` and never opens `eval_holdout` or any eval vault JSONL.
    """
    titles = _load_doc_titles()
    chunks: list[RAGChunk] = []
    seen_table_ids: set[str] = set()
    seen_text_hashes: set[str] = set()

    if train_only_corpus:
        subdirs = ["train"]
    else:
        subdirs = ["eval_holdout"]
        if include_train_distractors:
            subdirs.append("train")

    # 1. Structured Docling tables
    for sub in subdirs:
        folder = PARSED_DOCLING_DIR / sub
        if not folder.exists():
            continue
        for tf in sorted(folder.glob("*_tables.jsonl")):
            for line in tf.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("partition") == "PUBLIC_REGULATORY_RULEBOOK":
                    continue
                tid = row["table_id"]
                if tid in seen_table_ids:
                    continue
                md = (row.get("markdown") or row.get("html") or "").strip()
                if len(md) < 30:
                    continue
                seen_table_ids.add(tid)
                doc_id = row["doc_id"]
                doc_title = titles.get(doc_id, doc_id)
                page_num = int(row.get("page_number", 1))
                caption = (row.get("caption") or "").strip()
                headers = [h for h in (row.get("headers") or []) if h]
                formatted = f"Table ID: {tid} (Doc: {doc_id}, Page {page_num})\n"
                if caption:
                    formatted += f"Caption: {caption}\n"
                formatted += md
                seen_text_hashes.add(hashlib.sha1(md.encode("utf-8")).hexdigest())
                chunks.append(
                    RAGChunk(
                        chunk_id=tid,
                        corpus="product_sheet",
                        doc_id=doc_id,
                        doc_title=doc_title,
                        partition=row.get("partition", "EVAL_ONLY"),
                        page_number=page_num,
                        table_id=tid,
                        section_header=caption or " | ".join(headers[:3]),
                        text=formatted,
                    )
                )

    # 2. Grounded vault disclosure excerpts (Costco 10-K statements, US Treasury Bulletins,
    #    Parkway Life synthesized multi-page summaries) + fallback v2 excerpts if raw Docling cache absent
    vault_paths = [EVAL_VAULT_PATH]
    v2_vault_path = REPO_ROOT / "data" / "eval_vault_v2_600.jsonl"
    if not (PARSED_DOCLING_DIR / "eval_holdout").exists() and v2_vault_path.exists():
        vault_paths.append(v2_vault_path)
    if not train_only_corpus:
        vault_lines: list[str] = []
        for vp in vault_paths:
            if vp.exists():
                vault_lines.extend(vp.read_text(encoding="utf-8").splitlines())
        for line in vault_lines:
            if not line.strip():
                continue
            item = json.loads(line)
            product_docs = [
                d
                for d in item.get("source_doc_ids", [])
                if d not in ("mas_fair_dealing_2024", "abs_pb_code_2020", "mas_faa_n16", "abs_genai_guardrails")
            ]
            primary_doc = product_docs[0] if product_docs else "sgwealth_disclosure"
            for idx, ctx in enumerate(item.get("context_chunks", [])):
                ctx_str = ctx.strip()
                # Skip if already loaded from raw Docling tables
                m_tid = re.match(r"Table ID:\s*([A-Za-z0-9_]+)", ctx_str)
                if m_tid and m_tid.group(1) in seen_table_ids:
                    continue
                h = hashlib.sha1(ctx_str.encode("utf-8")).hexdigest()[:12]
                if h in seen_text_hashes:
                    continue
                seen_text_hashes.add(h)
                inferred_tid: str | None = None
                tids = item.get("table_ids") or []
                if len(tids) == 1 and tids[0] not in seen_table_ids:
                    inferred_tid = tids[0]
                elif "CONSOLIDATED STATEMENTS OF CASH FLOWS" in ctx_str:
                    inferred_tid = "costco_fy24_cashflow_stmt"
                elif "COSTCO WHOLESALE CORPORATION" in ctx_str:
                    inferred_tid = "costco_fy24_income_stmt"
                elif "CONSOLIDATED BALANCE SHEETS" in ctx_str:
                    inferred_tid = "costco_fy24_balance_sheet"
                elif "CONSOLIDATED STATEMENTS OF EQUITY" in ctx_str:
                    inferred_tid = "costco_fy24_equity_stmt"
                elif ctx_str.startswith("% 8 % 10 %"):
                    inferred_tid = "costco_fy24_mda_sales"

                pages = item.get("source_pages") or [1]
                chunks.append(
                    RAGChunk(
                        chunk_id=inferred_tid or f"{primary_doc}_excerpt_{h}",
                        corpus="product_sheet",
                        doc_id=primary_doc,
                        doc_title=titles.get(primary_doc, primary_doc),
                        partition="EVAL_ONLY",
                        page_number=int(pages[min(idx, len(pages) - 1)]),
                        table_id=inferred_tid,
                        section_header=ctx_str.splitlines()[0][:95],
                        text=ctx_str,
                    )
                )

    # 3. Full Docling narrative pages + FinanceQA distractor filings for realistic corpus scale
    for sub in subdirs:
        folder = PARSED_DOCLING_DIR / sub
        if not folder.exists():
            continue
        for pf in sorted(folder.glob("*_pages.jsonl")):
            for line in pf.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("partition") == "PUBLIC_REGULATORY_RULEBOOK":
                    continue
                txt = (row.get("text") or "").strip()
                if len(txt) < 80:
                    continue
                h = hashlib.sha1(txt.encode("utf-8")).hexdigest()[:12]
                if h in seen_text_hashes:
                    continue
                seen_text_hashes.add(h)
                doc_id = row["doc_id"]
                doc_title = titles.get(doc_id, doc_id)
                page_num = int(row.get("page_number", 1))
                part = row.get("partition", "EVAL_ONLY")
                if len(txt) > 2500:
                    chunks.extend(
                        _split_long_regulatory_text(
                            doc_id,
                            doc_title,
                            part,
                            page_num,
                            txt,
                            corpus="product_sheet",
                        )
                    )
                else:
                    headings = row.get("headings") or []
                    chunks.append(
                        RAGChunk(
                            chunk_id=row["chunk_id"],
                            corpus="product_sheet",
                            doc_id=doc_id,
                            doc_title=doc_title,
                            partition=part,
                            page_number=page_num,
                            section_header=" | ".join(headings[:2]) if headings else "",
                            text=txt,
                        )
                    )

    finqa_path = PARSED_DOCLING_DIR / "eval_holdout" / "afterquery_financeqa.jsonl"
    if (not train_only_corpus) and finqa_path.exists():
        for line in finqa_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            ctx = (row.get("context") or "").strip()
            if len(ctx) < 80:
                continue
            h = hashlib.sha1(ctx.encode("utf-8")).hexdigest()[:12]
            if h in seen_text_hashes:
                continue
            seen_text_hashes.add(h)
            comp = row.get("company") or "Corporate Filing"
            chunks.append(
                RAGChunk(
                    chunk_id=f"finqa_{row.get('slice_row_id', h)}",
                    corpus="product_sheet",
                    doc_id="afterquery_financeqa_eval",
                    doc_title=f"{comp} Financial Filing ({row.get('file_name', '10-K')})",
                    partition="EVAL_ONLY",
                    page_number=1,
                    section_header=f"{comp} — {row.get('question_type', 'Financial Statement')}",
                    text=ctx,
                )
            )

    return chunks


# ---------------------------------------------------------------------------
# High-Level Dual-Corpus SGWealthRetriever (Tool Call Interface)
# ---------------------------------------------------------------------------


class SGWealthRetriever:
    """Unified RAG engine powering `search_product_sheets` and `search_mas_rules`."""

    def __init__(
        self,
        *,
        include_train_distractors: bool = True,
        train_only_corpus: bool = False,
        precompute_bge: bool = False,
        kyc_path: Path | None = None,
    ) -> None:
        self.train_only_corpus = train_only_corpus
        self.product_chunks = build_product_sheets_corpus(
            include_train_distractors=include_train_distractors,
            train_only_corpus=train_only_corpus,
        )
        if train_only_corpus:
            assert all(c.partition != "EVAL_ONLY" for c in self.product_chunks), (
                "CRITICAL: EVAL_ONLY chunk leaked into train_only_corpus!"
            )
        self.rules_chunks = build_mas_rules_corpus()
        self.product_index = HybridCorpusIndex(
            self.product_chunks, precompute_bge=precompute_bge
        )
        self.rules_index = HybridCorpusIndex(
            self.rules_chunks, precompute_bge=precompute_bge
        )
        self.kyc_records: dict[str, dict[str, Any]] = {}
        active_kyc_path = kyc_path if kyc_path is not None else (None if train_only_corpus else SYNTHETIC_KYC_PATH)
        if active_kyc_path is not None and active_kyc_path.exists():
            for line in active_kyc_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.kyc_records[rec["client_id"].upper()] = rec

    def lookup_client_kyc(self, client_id: str) -> str:
        """Deterministic CRM KYC database lookup by client_id."""
        key = (client_id or "").strip().upper()
        rec = self.kyc_records.get(key)
        if rec is None:
            return f"No CRM KYC record found for client_id='{client_id}'."
        return json.dumps(rec, indent=2, ensure_ascii=False)

    def search_product_sheets(
        self,
        queries: list[str] | str,
        *,
        product_name: str | None = None,
        top_k: int = 5,
        backend: RetrieverBackendLiteral | None = None,
        rerank: bool | None = None,
    ) -> list[RetrievalHit]:
        active_backend = resolve_default_backend(backend)
        return self.product_index.search(
            queries,
            top_k=top_k,
            backend=active_backend,
            product_name=product_name,
            rerank=rerank,
        )

    def search_mas_rules(
        self,
        queries: list[str] | str,
        *,
        top_k: int = 3,
        backend: RetrieverBackendLiteral | None = None,
        rerank: bool | None = None,
    ) -> list[RetrievalHit]:
        active_backend = resolve_default_backend(backend)
        return self.rules_index.search(
            queries, top_k=top_k, backend=active_backend, rerank=rerank
        )

    def format_hits_for_llm(self, hits: list[RetrievalHit]) -> str:
        if not hits:
            return "No matching disclosures or rules found."
        blocks: list[str] = []
        for idx, h in enumerate(hits, start=1):
            header = f"[Result {idx} | {h.doc_title} (doc_id={h.doc_id}, p. {h.page_number})"
            if h.table_id:
                header += f" | table_id={h.table_id}"
            header += "]"
            blocks.append(f"{header}\n{h.text}")
        return "\n\n---\n\n".join(blocks)
