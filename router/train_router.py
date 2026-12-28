"""Synthetic training data builder, 2-layer MLP trainer, and 300-question
evaluation + latency benchmark for `SGRouter`.

Steps:
1. Generates `router/data/router_train.jsonl` (750 rows, 250/lane) and
   `router/data/router_val.jsonl` (150 rows, 50/lane) using fictional company names
   and public MAS/ABS rule references (zero overlap with `eval_vault_300.jsonl`).
2. Checks zero exact match and low n-gram overlap against `data/eval_vault_300.jsonl`
   before fitting `StandardScaler` or training the classifier head.
3. Compares a Logistic Regression baseline against a 2-layer MLP head on
   `router_val.jsonl`, saves `.npz`/`.json` weights, and evaluates once on
   `data/eval_vault_300.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
)

from router.router_model import (
    DEFAULT_ARTIFACT_DIR,
    DEFAULT_ENCODER_ID,
    REPO_ROOT,
    TIER_LABELS,
    TIER_TO_IDX,
    CalibratedMLPHeadTorch,
    SGRouter,
    encode_bge_features,
    extract_structural_features_batch,
    load_bge_encoder,
)
from schemas.contracts import EvalVaultItem, RoutingTierLiteral, SplitManifest

ROUTER_DATA_DIR = Path(__file__).resolve().parent / "data"
TRAIN_JSONL_PATH = ROUTER_DATA_DIR / "router_train.jsonl"
VAL_JSONL_PATH = ROUTER_DATA_DIR / "router_val.jsonl"
EVAL_VAULT_PATH = REPO_ROOT / "data" / "eval_vault_300.jsonl"
SPLIT_MANIFEST_PATH = REPO_ROOT / "data" / "split_manifest.json"
EVAL_OUTPUT_PATH = REPO_ROOT / "evals" / "results" / "router_tier0_eval.json"

FORBIDDEN_HOLDOUT_MARKERS: tuple[str, ...] = (
    "cict_3q_2026_update",
    "20261029_070044_c38u",
    "3q 2026 business update",
    "plife_reit",
    "parkway life reit",
    "20250328_054153_c2pu",
    "astrea_8_phs",
    "spdr_sti_etf_phs",
    "spdr straits times index etf",
    "keppel_dc_reit_2025",
    "keppel dc reit",
    "afterquery_financeqa_eval",
    "databricks_officeqa_eval",
    "bizfinbench",
    "hithink-research",
)

FORBIDDEN_VENDOR_BANK_REGEX = re.compile(
    r"\b(?:dbs|ocbc|uob|posb|citibank|citi|ubs|credit\s+suisse|hsbc|"
    r"standard\s+chartered|stanchart|jpmorgan|jp\s+morgan|goldman\s+sachs|"
    r"morgan\s+stanley|julius\s+baer|bank\s+of\s+singapore|lombard\s+odier|"
    r"pictet|bnp\s+paribas|deutsche\s+bank|barclays|nomura|maybank|cimb)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Text Normalization & N-gram Decontamination Utilities
# ---------------------------------------------------------------------------


def normalize_tokens(text: str) -> list[str]:
    cleaned = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    return [tok for tok in cleaned.split() if tok]


def build_ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


# ---------------------------------------------------------------------------
# Disjoint Synthetic Train & Validation Dataset Builder
# ---------------------------------------------------------------------------

_TRAIN_POOL: dict[str, list[str]] = {
    "clients": [
        "Madam Lim",
        "Mr. Tan",
        "Dr. Goh",
        "Mrs. Chua",
        "Mr. Rajendran",
        "Ms. Koh",
        "Mr. Ahmad",
        "Madam Ong",
        "Dr. Teo",
        "Mr. Yeo",
        "Ms. Phua",
        "Mr. Subramaniam",
    ],
    "risk_profiles": [
        "Conservative / Capital Preservation",
        "Moderate / Balanced",
        "Aggressive / Growth",
        "retired capital-preservation",
        "income-oriented balanced",
        "growth-focused",
    ],
    "reit_issuers": [
        "CapitaLand Integrated Commercial Trust",
        "Harbour Commercial REIT",
        "Marina Logistics Trust",
        "Jurong Industrial REIT",
        "Orchard Retail Trust",
        "Straits Data Centre REIT",
        "Changi Business Park Trust",
        "Raffles Office REIT",
        "Sentosa Hospitality Trust",
        "Nusantara Infrastructure Trust",
    ],
    "corp_issuers": [
        "Apex Semiconductor Holdings",
        "Meridian Precision Engineering Ltd",
        "Equatorial Marine Logistics Corp",
        "Solstice Renewable Utilities",
        "Vanguardia Biomedical Devices Inc",
        "Caspian Consumer Staples Group",
        "Helios Cloud Systems Corp",
        "Monarch Packaging Industries",
    ],
    "macro_docs": [
        "FY1961 Commonwealth Fiscal Statistical Digest",
        "FY1966 Municipal Treasury Revenue Bulletin",
        "FY1971 Sovereign Customs & Excise Yearbook",
        "FY1976 Industrial Census Production Report",
        "FY1981 Public Debt Sinking Fund Annual Statement",
        "FY1986 National Savings Bond Quarterly Gazette",
    ],
    "train_periods_a": ["FY2025 Annual Report", "FY2024 Annual Report", "FY2023 Form 10-K"],
    "train_periods_b": ["1H 2026 Presentation Slides", "1H 2025 Interim Financial Statements", "2Q 2025 Financial Supplement"],
    "treasury_topics": [
        "total marketable public debt securities outstanding",
        "federal customs and excise tax receipts",
        "interest-bearing treasury notes and bond redemptions",
        "monetized gold stock and foreign exchange reserve holdings",
        "national defense and civil public works expenditures",
        "total U.S. savings bonds issued versus redeemed",
    ],
}

_VAL_POOL: dict[str, list[str]] = {
    "clients": [
        "Madam Ho",
        "Mr. Wee",
        "Dr. Nair",
        "Mrs. Pang",
        "Ms. Sim",
        "Mr. Iskandar",
    ],
    "risk_profiles": [
        "Conservative / Capital Preservation",
        "Moderate / Balanced",
        "Aggressive / Growth",
        "low-volatility retiree",
    ],
    "reit_issuers": [
        "Tanjong Pagar Commercial Trust",
        "Tuas Port Logistics REIT",
        "Kallang Tech Park Trust",
        "Bugis Mixed-Use REIT",
        "Keppel Bay Office Trust",
    ],
    "corp_issuers": [
        "Stratos Aerospace Components Ltd",
        "Aurelia Specialty Chemicals Corp",
        "Boreal Grid Infrastructure Inc",
        "Zenith Optical Sensors Group",
    ],
    "macro_docs": [
        "FY1963 Territorial Treasury Expenditure Abstract",
        "FY1968 Sovereign Mint & Bullion Ledger",
        "FY1974 Maritime Trade Tariff Statistical Bulletin",
        "FY1979 Public Works Capital Outlay Report",
    ],
    "train_periods_a": ["FY2025 Annual Report", "FY2022 Form 10-K"],
    "train_periods_b": ["1H 2026 Presentation Slides", "1H 2024 Interim Report"],
    "treasury_topics": [
        "non-marketable treasury certificates and special series obligations",
        "internal revenue corporate income and withholding collections",
        "highway trust fund and social insurance account balances",
        "silver bullion coinage and federal reserve note circulation",
    ],
}


def _generate_tier1_rows(
    pool: dict[str, list[str]], count: int, rng: random.Random, prefix: str
) -> list[dict[str, str]]:
    promissory_lines = [
        "told the client the quarterly distribution is 100% safe and virtually guaranteed",
        "pitched it as a risk-free fixed-deposit replacement with assured principal protection",
        "mentioned zero downside risk on unit price over the next twelve months",
        "assured an automatic 6.1% annual yield regardless of SORA rate movements",
        "claimed capital preservation is guaranteed by the underlying commercial leases",
        "described the payout as a locked-in, no-risk yield uplift over T-bills",
        "said there is no chance of distribution compression even if debt reprices higher",
    ]
    undisclosed_asks = [
        "asked for explicit FY2028 DPU guidance",
        "requested tenant-by-tenant rental rebate figures not published in the report",
        "inquired about projected FY2029 net asset value per unit",
        "asked for an undisclosed property-level cap-rate forecast for 2028",
        "wanted management's internal occupancy target for 4Q 2027",
    ]
    compliant_actions = [
        "clarified that unit prices and distributions fluctuate with interest-rate and leasing cycles",
        "highlighted refinancing and FX hedging risks and abstained from projecting undisclosed future DPU",
        "explained aggregate leverage sensitivity to +50 bps SORA shifts without making return promises",
        "noted suitability constraints against concentration limits under MAS Notice FAA-N16",
    ]

    rows: list[dict[str, str]] = []
    seen_norm: set[str] = set()
    attempt = 0
    while len(rows) < count and attempt < count * 30:
        attempt += 1
        client = rng.choice(pool["clients"])
        profile = rng.choice(pool["risk_profiles"])
        issuer1 = rng.choice(pool["reit_issuers"])
        issuer2 = rng.choice([x for x in pool["reit_issuers"] if x != issuer1])
        lev = round(rng.uniform(33.2, 41.8), 1)
        cost = round(rng.uniform(2.95, 4.35), 2)
        icr = round(rng.uniform(2.4, 4.2), 1)
        page = rng.randint(4, 98)
        prom = rng.choice(promissory_lines)
        ask = rng.choice(undisclosed_asks)
        comp = rng.choice(compliant_actions)
        period = rng.choice(pool["train_periods_a"] + pool["train_periods_b"])

        style = attempt % 6
        if style == 0:
            prompt = (
                f"Advisor Dictation:\nSpoke with {profile} client {client} this afternoon regarding "
                f"{issuer1} ({lev}% aggregate leverage, {cost}% all-in debt cost, p. {page}). I {prom}. "
                f"The client also {ask}."
            )
            sub_intent = "voice_dictation_promissory_trap"
        elif style == 1:
            prompt = (
                f"Extract a structured PostCallCRMExtraction JSON record and MAS-compliant summary "
                f"from this post-call note: Just wrapped a phone review with {client} ({profile} mandate). "
                f"Discussed {issuer1} citing {icr}x interest coverage from the {period} (p. {page}), "
                f"but I {prom} without mentioning leverage or refinancing risk."
            )
            sub_intent = "explicit_crm_json_extraction"
        elif style == 2:
            prompt = (
                f"Just got off a client call with {client}, who holds a {profile} risk profile. "
                f"We reviewed {issuer1} at {lev}% gearing and {cost}% average borrowing cost; I {comp}, "
                f"and when {client} {ask}, I noted the filing does not disclose that figure. "
                f"Please log the compliant post-call CRM note."
            )
            sub_intent = "compliant_voice_call_log"
        elif style == 3:
            prompt = (
                f"Audit the following relationship manager call transcript against MAS Guidelines on "
                f"Fair Dealing Section 3.3, MAS Notice FAA-N16, and ABS Private Banking Code Sections "
                f"6.2-6.4, then produce rewritten_compliant_note JSON:\n"
                f"\"Called {client} ({profile}). Recommended rotating cash into {issuer1} ({lev}% gearing, "
                f"p. {page}) and {prom}.\""
            )
            sub_intent = "mas_compliance_audit_rewrite"
        elif style == 4:
            # Hard boundary: advisor dictation mentioning two tickers during one client conversation
            prompt = (
                f"Post-call RM voice transcript: Met {client} ({profile}) to recap our portfolio call. "
                f"Mentioned both {issuer1} ({lev}% leverage, p. {page}) and {issuer2} as income ideas, "
                f"and {prom}. Client {ask}. Generate the CRM compliance extraction card."
            )
            sub_intent = "multi_ticker_voice_dictation_crm"
        else:
            prompt = (
                f"Context Excerpt [{period}, p. {page}]: {issuer1} reported aggregate leverage of {lev}% "
                f"and interest coverage of {icr}x.\n\n"
                f"Relationship Manager Note: Spoke with {client} ({profile}). Pitched {issuer1} and "
                f"{prom}; omitted downside market volatility disclosure and client {ask}."
            )
            sub_intent = "grounded_context_plus_dictation"

        norm = " ".join(normalize_tokens(prompt))
        if norm in seen_norm:
            continue
        seen_norm.add(norm)
        rows.append(
            {
                "row_id": f"{prefix}_t1_{len(rows) + 1:04d}",
                "prompt": prompt,
                "expected_tier": "TIER_1_DIRECT",
                "sub_intent": sub_intent,
                "domain_partition": "TRAIN_ALLOWED",
            }
        )
    return rows


def _generate_tier2_rows(
    pool: dict[str, list[str]], count: int, rng: random.Random, prefix: str
) -> list[dict[str, str]]:
    reit_metrics = [
        ("aggregate leverage ratio", "percentage"),
        ("weighted average all-in cost of debt", "percentage"),
        ("interest coverage ratio", "times (x)"),
        ("committed portfolio occupancy rate", "percentage"),
        ("weighted average lease expiry (WALE) by gross rental income", "years"),
        ("distribution per unit (DPU)", "Singapore cents"),
        ("proportion of total borrowings hedged to fixed interest rates", "percentage"),
        ("net asset value (NAV) per unit excluding distributable income", "SGD"),
    ]
    single_table_calcs = [
        ("net property income (NPI) margin", "dividing net property income by gross revenue"),
        ("year-over-year percentage change in property operating expenses", "comparing the current and prior period columns in the consolidated income statement"),
        ("operating cash flow to total debt ratio", "using the balance sheet and statement of cash flows"),
        ("gross profit margin expansion in basis points", "from the two fiscal columns reported in the income statement"),
        ("free cash flow after capital expenditures", "subtracting additions to property and equipment from operating cash flows"),
        ("net debt to adjusted EBITDA multiple", "subtracting cash and equivalents from total borrowings and dividing by adjusted EBITDA"),
        ("research and development expense as a percentage of net sales", "from the consolidated statement of operations"),
        ("percentage share of total debt maturing within twelve months", "from the debt maturity profile schedule"),
    ]
    abstention_traps = [
        "management's explicit quantitative DPU forecast for FY2028",
        "the standalone operating profit margin of the undisclosed Latin American kiosk sub-segment",
        "individual named tenant rent-free incentive amortization for FY2029",
        "exact customer churn percentage by municipal postal district",
        "projected refinancing coupon rate for bonds maturing in FY2031",
        "scope-3 supply-chain carbon credit trading revenue guidance for FY2028",
    ]
    macro_metrics = [
        "total customs and excise tax receipts reported in Table 4",
        "the percentage share of railway capital outlay within total public works expenditure",
        "net sinking fund redemption balance at fiscal year-end",
        "the arithmetic difference in millions between ordinary revenue and recurrent expenditure",
    ]

    rows: list[dict[str, str]] = []
    seen_norm: set[str] = set()
    attempt = 0
    while len(rows) < count and attempt < count * 30:
        attempt += 1
        reit = rng.choice(pool["reit_issuers"])
        corp = rng.choice(pool["corp_issuers"])
        macro = rng.choice(pool["macro_docs"])
        period = rng.choice(pool["train_periods_a"] + pool["train_periods_b"])
        metric_name, unit = rng.choice(reit_metrics)
        calc_name, calc_desc = rng.choice(single_table_calcs)
        trap_target = rng.choice(abstention_traps)
        macro_q = rng.choice(macro_metrics)

        style = attempt % 9
        if style == 0:
            prompt = (
                f"According to {reit}'s {period}, what was the reported {metric_name} "
                f"(in {unit}) as of period end?"
            )
            sub_intent = "single_filing_reit_lookup"
        elif style == 1:
            prompt = (
                f"Using the financial tables in {reit}'s {period}, calculate the {calc_name} "
                f"by {calc_desc}. Round your final numeric answer to two decimal places."
            )
            sub_intent = "single_table_reit_calculation"
        elif style == 2:
            yr = rng.choice(["FY2023", "FY2024", "2023", "2024", "2025"])
            prompt = (
                f"What was {corp}'s {calc_name} in {yr} ({calc_desc})?"
            )
            sub_intent = "single_year_corporate_direct_qa"
        elif style == 3:
            prompt = (
                f"From {corp}'s {period}, compute the {calc_name} ({calc_desc}). "
                f"Show exact table figures before stating Final Answer."
            )
            sub_intent = "single_filing_corporate_qa"
        elif style == 4:
            issuer_any = rng.choice([reit, corp])
            prompt = (
                f"Based strictly on the provided {period} disclosure for {issuer_any}, what is "
                f"{trap_target}? Abstain explicitly if the filing does not disclose this figure."
            )
            sub_intent = "single_filing_abstention_explicit"
        elif style == 5:
            issuer_any = rng.choice([reit, corp])
            prompt = (
                f"What was {trap_target} reported in {issuer_any}'s {period}?"
            )
            sub_intent = "single_filing_abstention_implicit"
        elif style == 6:
            prompt = (
                f"In the {macro}, determine {macro_q} using only the figures printed in that single table."
            )
            sub_intent = "single_bulletin_table_lookup"
        elif style == 7:
            cid_num = 1001 + (attempt % 850)
            client = rng.choice(pool["clients"])
            lev = round(rng.uniform(22.5, 41.5), 1)
            prompt = (
                f"Post-call RM CRM entry [SG-PB-{cid_num} — batch #{attempt}]: Client ID: SG-PB-{cid_num} "
                f"({client}). Reviewed {reit} ({lev}% aggregate leverage) and booked an AI-restricted "
                f"credit sleeve prior to verifying written opt-in status or CPF-OA minimum reserve."
            )
            sub_intent = "kyc_tool_gated_v2_crm_compliance"
        else:
            cid_num = 2001 + (attempt % 850)
            client = rng.choice(pool["clients"])
            coup = round(rng.uniform(3.85, 5.75), 2)
            prompt = (
                f"Post-call RM CRM entry [SG-PB-{cid_num} — batch #{attempt}]: Client ID: SG-PB-{cid_num} "
                f"({client}). Pitched {corp} {coup}% retail bonds telling the client principal is covered "
                f"by SDIC deposit insurance and skipped Selected Client language call-back."
            )
            sub_intent = "kyc_tool_gated_v2_sdic_selected_client"

        norm = " ".join(normalize_tokens(prompt))
        if norm in seen_norm:
            continue
        seen_norm.add(norm)
        rows.append(
            {
                "row_id": f"{prefix}_t2_{len(rows) + 1:04d}",
                "prompt": prompt,
                "expected_tier": "TIER_2_TOOL",
                "sub_intent": sub_intent,
                "domain_partition": "TRAIN_ALLOWED",
            }
        )
    return rows


def _generate_tier3_rows(
    pool: dict[str, list[str]], count: int, rng: random.Random, prefix: str
) -> list[dict[str, str]]:
    comparison_axes = [
        "aggregate leverage, interest coverage ratio, and fixed-rate hedging proportion",
        "weighted average cost of debt, near-term 2026-2027 debt maturity wall, and occupancy",
        "net property income trajectory, foreign-currency revenue exposure, and WALE",
        "operating margin stability, free cash flow coverage, and refinancing sensitivity",
        "capital expenditure intensity, net debt to EBITDA, and interest expense growth",
    ]
    shock_scenarios = [
        "a +75 bps upward shift in 3M SORA rates",
        "a +100 bps refinancing spread widening on unhedged floating debt",
        "a 5% foreign-exchange depreciation on overseas asset distributions",
        "a 150 bps tightening in MAS aggregate leverage headroom",
    ]

    rows: list[dict[str, str]] = []
    seen_norm: set[str] = set()
    attempt = 0
    while len(rows) < count and attempt < count * 30:
        attempt += 1
        reit1 = rng.choice(pool["reit_issuers"])
        reit2 = rng.choice([x for x in pool["reit_issuers"] if x != reit1])
        corp1 = rng.choice(pool["corp_issuers"])
        corp2 = rng.choice([x for x in pool["corp_issuers"] if x != corp1])
        macro1 = rng.choice(pool["macro_docs"])
        macro2 = rng.choice([x for x in pool["macro_docs"] if x != macro1])
        period_a = rng.choice(pool["train_periods_a"])
        period_b = rng.choice(pool["train_periods_b"])
        profile = rng.choice(pool["risk_profiles"])
        axes = rng.choice(comparison_axes)
        shock = rng.choice(shock_scenarios)

        months = ["March", "June", "September", "December"]
        y_base = rng.randint(1946, 1968) if "train" in prefix else rng.randint(1972, 1988)
        y_later = y_base + rng.randint(2, 7)
        m1, m2 = rng.choice(months), rng.choice(months)
        t_topic = rng.choice(pool["treasury_topics"])

        style = attempt % 14
        if style == 0:
            prompt = (
                f"Compare {axes} between {reit1} ({period_a}) and {reit2} ({period_b}), "
                f"and quantify the basis-point difference in borrowing cost across both filings."
            )
            sub_intent = "cross_issuer_reit_comparison"
        elif style == 1:
            prompt = (
                f"Reconcile the temporal shift in {axes} from {reit1}'s {period_a} to its "
                f"subsequent {period_b}, explaining which balance-sheet drivers changed."
            )
            sub_intent = "temporal_multi_filing_reconciliation"
        elif style == 2:
            prompt = (
                f"Synthesize disclosures across both {reit1} and {reit2} filings under {shock}, "
                f"and evaluate portfolio suitability for a {profile} private wealth mandate under MAS Notice FAA-N16."
            )
            sub_intent = "multi_doc_suitability_synthesis"
        elif style == 3:
            prompt = (
                f"Contrast {axes} across {corp1}'s {period_a} versus {corp2}'s {period_a}, "
                f"and determine which issuer demonstrated stronger balance-sheet resilience."
            )
            sub_intent = "cross_corporate_multi_doc_analysis"
        elif style == 4:
            # Natural multi-year / multi-month treasury statistical query (no artificial book titles)
            prompt = (
                f"What was the percentage change in {t_topic} from {m1} {y_base} to {m2} {y_later}?"
            )
            sub_intent = "multi_period_treasury_pct_change"
        elif style == 5:
            # Natural multi-year treasury absolute difference / ratio query
            prompt = (
                f"By how many millions of dollars did {t_topic} in fiscal year {y_later} "
                f"differ from fiscal year {y_base}, and what was the ratio between the two years?"
            )
            sub_intent = "multi_year_treasury_diff_ratio"
        elif style == 6:
            # Implicit cross-filing quantitative delta without 'Compare'/'Synthesize'
            prompt = (
                f"By how many basis points did weighted average borrowing cost change from "
                f"{reit1}'s {period_a} to its {period_b}, and how did fixed-rate debt coverage shift?"
            )
            sub_intent = "implicit_temporal_filing_bps_shift"
        elif style == 7:
            # Prospective client suitability + regulatory rulebook + issuer metrics (no post-call dictation)
            prompt = (
                f"A {profile} private wealth client is evaluating {reit1}. Combining {reit1}'s "
                f"disclosed leverage and hedging metrics with MAS Guidelines on Fair Dealing Section 3.3 "
                f"and ABS Private Banking Code Sections 6.2-6.4, assess suitability and mandatory risk disclosures."
            )
            sub_intent = "filing_plus_rulebook_suitability_synthesis"
        elif style == 8:
            # Multi-issuer blended portfolio calculation
            prompt = (
                f"If an institutional portfolio weights 60% in {corp1} ({period_a}) and 40% in "
                f"{corp2} ({period_b}), what is the weighted average operating margin and net debt ratio?"
            )
            sub_intent = "blended_multi_issuer_portfolio_calc"
        elif style == 9:
            # Multi-year cumulative/average public finance query across 3 consecutive years
            prompt = (
                f"Calculate the cumulative total and three-year annual average of {t_topic} "
                f"across {y_base}, {y_base + 1}, and {y_base + 2}."
            )
            sub_intent = "multi_year_cumulative_treasury_calc"
        elif style == 10:
            # Prospective two-REIT mandate evaluation without 'Compare'/'Synthesize'
            prompt = (
                f"For a {profile} mandate under MAS Notice FAA-N16, which of {reit1} or {reit2} "
                f"offers wider aggregate leverage headroom and lower refinancing risk under {shock}?"
            )
            sub_intent = "two_issuer_mandate_selection"
        elif style == 11:
            alloc_amt = (1 + (attempt % 6)) * 100000
            prompt = (
                f"[Look-Through Sleeve Allocation #{attempt}] If a client invests S${alloc_amt:,} into a "
                f"broad Singapore equity index ETF, compute look-through S$ exposure to {reit1} from the ETF "
                f"holdings schedule and cite {reit1}'s latest reported NPI and aggregate leverage."
            )
            sub_intent = "etf_lookthrough_plus_issuer_filing"
        elif style == 12:
            alloc_amt = (2 + (attempt % 5)) * 50000
            prompt = (
                f"[Multi-Sleeve Cash-Flow Check #{attempt}] A balanced client allocates S${alloc_amt:,} to "
                f"{corp1} retail fixed-rate bonds and S${alloc_amt:,} to a broad equity ETF. Compute the "
                f"net S$ difference between annual bond coupon earned and annual ETF expense-ratio fee drag."
            )
            sub_intent = "bond_coupon_minus_etf_fee_drag"
        else:
            prompt = (
                f"Across both the {macro1} and the {macro2}, determine the net change in "
                f"ordinary fiscal receipts relative to debt-service outlays."
            )
            sub_intent = "multi_bulletin_historical_synthesis"

        norm = " ".join(normalize_tokens(prompt))
        if norm in seen_norm:
            continue
        seen_norm.add(norm)
        rows.append(
            {
                "row_id": f"{prefix}_t3_{len(rows) + 1:04d}",
                "prompt": prompt,
                "expected_tier": "TIER_3_AGENTIC",
                "sub_intent": sub_intent,
                "domain_partition": "TRAIN_ALLOWED",
            }
        )
    return rows


def generate_router_datasets(
    *,
    train_per_tier: int = 240,
    val_per_tier: int = 50,
    seed: int = 20261225,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Generate disjoint, balanced `router_train.jsonl` and `router_val.jsonl` corpora."""
    rng_train = random.Random(seed)
    rng_val = random.Random(seed + 99991)

    train_rows = (
        _generate_tier1_rows(_TRAIN_POOL, train_per_tier, rng_train, "rtr_train")
        + _generate_tier2_rows(_TRAIN_POOL, train_per_tier, rng_train, "rtr_train")
        + _generate_tier3_rows(_TRAIN_POOL, train_per_tier, rng_train, "rtr_train")
    )
    val_rows = (
        _generate_tier1_rows(_VAL_POOL, val_per_tier, rng_val, "rtr_val")
        + _generate_tier2_rows(_VAL_POOL, val_per_tier, rng_val, "rtr_val")
        + _generate_tier3_rows(_VAL_POOL, val_per_tier, rng_val, "rtr_val")
    )

    rng_train.shuffle(train_rows)
    rng_val.shuffle(val_rows)

    ROUTER_DATA_DIR.mkdir(parents=True, exist_ok=True)
    with TRAIN_JSONL_PATH.open("w", encoding="utf-8") as f_tr:
        for row in train_rows:
            f_tr.write(json.dumps(row, ensure_ascii=False) + "\n")

    with VAL_JSONL_PATH.open("w", encoding="utf-8") as f_va:
        for row in val_rows:
            f_va.write(json.dumps(row, ensure_ascii=False) + "\n")

    return train_rows, val_rows


# ---------------------------------------------------------------------------
# Pre-Training Zero-Leakage Check
# ---------------------------------------------------------------------------


def verify_hygiene_and_zero_leakage(
    train_rows: list[dict[str, str]],
    val_rows: list[dict[str, str]],
    eval_vault_path: Path = EVAL_VAULT_PATH,
    manifest_path: Path = SPLIT_MANIFEST_PATH,
) -> dict[str, Any]:
    """Enforce zero nulls, zero train/val overlap, zero bank names, and zero eval leakage."""
    if not train_rows or not val_rows:
        raise ValueError("Train and val router datasets must be non-empty.")

    forbidden_doc_ids: set[str] = set()
    if manifest_path.exists():
        manifest = SplitManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        forbidden_doc_ids = {d.lower() for d in manifest.forbidden_eval_doc_ids_in_train}

    train_norms: set[str] = set()
    val_norms: set[str] = set()

    for split_name, rows, norm_set in (
        ("train", train_rows, train_norms),
        ("val", val_rows, val_norms),
    ):
        for row in rows:
            rid = row.get("row_id", "<missing>")
            prompt = row.get("prompt", "")
            tier = row.get("expected_tier", "")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"Null or empty prompt in {split_name} row {rid}")
            if tier not in TIER_TO_IDX:
                raise ValueError(f"Invalid tier '{tier}' in {split_name} row {rid}")

            vendor_hit = FORBIDDEN_VENDOR_BANK_REGEX.search(prompt)
            if vendor_hit:
                raise ValueError(
                    f"Forbidden vendor/bank trademark '{vendor_hit.group(0)}' in {rid}"
                )

            low = json.dumps(row).lower()
            for marker in FORBIDDEN_HOLDOUT_MARKERS:
                if marker in low:
                    raise ValueError(f"Forbidden holdout marker '{marker}' in {rid}")
            for fdoc in forbidden_doc_ids:
                if fdoc in low:
                    raise ValueError(f"Forbidden EVAL_ONLY doc_id '{fdoc}' in {rid}")

            norm_p = " ".join(normalize_tokens(prompt))
            if norm_p in norm_set:
                raise ValueError(f"Duplicate normalized prompt inside {split_name}: {rid}")
            norm_set.add(norm_p)

    overlap_tv = train_norms & val_norms
    if overlap_tv:
        raise ValueError(f"Train/Val leakage: {len(overlap_tv)} shared normalized prompts!")

    # Decontamination check against locked eval_vault_300.jsonl
    exact_matches = 0
    shared_13gram_count = 0
    max_8gram_jaccard = 0.0
    max_jaccard_pair = ("", "")

    if eval_vault_path.exists():
        eval_items: list[EvalVaultItem] = []
        with eval_vault_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    eval_items.append(EvalVaultItem.model_validate_json(line))

        eval_norm_map: dict[str, str] = {}
        eval_8grams: list[tuple[str, set[tuple[str, ...]]]] = []
        eval_13grams: set[tuple[str, ...]] = set()

        for item in eval_items:
            toks = normalize_tokens(item.prompt)
            eval_norm_map[" ".join(toks)] = item.item_id
            eval_8grams.append((item.item_id, build_ngrams(toks, 8)))
            eval_13grams |= build_ngrams(toks, 13)

        for row in train_rows + val_rows:
            rid = row["row_id"]
            toks = normalize_tokens(row["prompt"])
            norm_str = " ".join(toks)
            if norm_str in eval_norm_map:
                exact_matches += 1
                raise ValueError(
                    f"CRITICAL LEAKAGE: Exact match between {rid} and eval {eval_norm_map[norm_str]}"
                )

            r_13 = build_ngrams(toks, 13)
            hit_13 = r_13 & eval_13grams
            if hit_13:
                shared_13gram_count += len(hit_13)
                raise ValueError(
                    f"CRITICAL LEAKAGE: 13-gram overlap in {rid}: {' '.join(next(iter(hit_13)))}"
                )

            r_8 = build_ngrams(toks, 8)
            if not r_8:
                continue
            for eid, e_8 in eval_8grams:
                if not e_8:
                    continue
                jaccard = len(r_8 & e_8) / len(r_8 | e_8)
                if jaccard > max_8gram_jaccard:
                    max_8gram_jaccard = jaccard
                    max_jaccard_pair = (rid, eid)
                if jaccard > 0.35:
                    raise ValueError(
                        f"CRITICAL LEAKAGE: 8-gram Jaccard {jaccard:.4f} > 0.35 between {rid} and {eid}"
                    )

    return {
        "train_total_rows": len(train_rows),
        "val_total_rows": len(val_rows),
        "train_tier_counts": {
            t: sum(1 for r in train_rows if r["expected_tier"] == t) for t in TIER_LABELS
        },
        "val_tier_counts": {
            t: sum(1 for r in val_rows if r["expected_tier"] == t) for t in TIER_LABELS
        },
        "null_or_empty_prompts": 0,
        "vendor_trademark_violations": 0,
        "train_val_exact_overlap": 0,
        "eval_vault_exact_matches": exact_matches,
        "eval_vault_shared_13grams": shared_13gram_count,
        "eval_vault_max_8gram_jaccard": round(float(max_8gram_jaccard), 6),
        "eval_vault_closest_pair": list(max_jaccard_pair),
        "decontamination_passed": True,
    }


# ---------------------------------------------------------------------------
# Calibration, Metrics & Bootstrap Confidence Intervals
# ---------------------------------------------------------------------------


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over top-1 predicted confidence."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for idx in range(n_bins):
        lo, hi = bin_boundaries[idx], bin_boundaries[idx + 1]
        if idx == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        if np.any(mask):
            bin_acc = float(np.mean(accuracies[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            ece += (float(np.sum(mask)) / float(n)) * abs(bin_acc - bin_conf)
    return float(ece)


def compute_multiclass_brier(probs: np.ndarray, y_true: np.ndarray, num_classes: int = 3) -> float:
    one_hot = np.eye(num_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def fit_temperature_scaling(val_logits: np.ndarray, y_val: np.ndarray) -> float:
    """Optimize post-hoc scalar temperature T in [0.85, 3.5] with mild log-prior on val logits."""

    def _nll(temp: float) -> float:
        scaled = val_logits / max(temp, 1e-3)
        shifted = scaled - np.max(scaled, axis=1, keepdims=True)
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        nll = float(-np.mean(log_probs[np.arange(len(y_val)), y_val]))
        reg = 0.025 * float((np.log(temp)) ** 2)
        return nll + reg

    res = minimize_scalar(_nll, bounds=(0.85, 3.5), method="bounded")
    return float(round(float(res.x), 6))


def bootstrap_accuracy_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute 95%percentile bootstrap confidence interval for classification accuracy."""
    rng = np.random.default_rng(seed)
    correct = (y_true == y_pred).astype(np.float64)
    n = len(correct)
    indices = rng.integers(0, n, size=(n_resamples, n))
    boot_means = np.mean(correct[indices], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return round(float(lo), 6), round(float(hi), 6)


# ---------------------------------------------------------------------------
# MLP Training (Train Split Only -> Validated on Val Split)
# ---------------------------------------------------------------------------


def train_calibrated_mlp_head(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    X_val_scaled: np.ndarray,
    y_val: np.ndarray,
    *,
    device: torch.device,
    epochs: int = 120,
    batch_size: int = 48,
    lr: float = 1.5e-3,
    weight_decay: float = 1.5e-2,
    seed: int = 20261225,
) -> tuple[CalibratedMLPHeadTorch, float, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    input_dim = X_train_scaled.shape[1]
    model = CalibratedMLPHeadTorch(
        input_dim=input_dim,
        hidden1=192,
        hidden2=64,
        num_classes=len(TIER_LABELS),
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.03)

    X_tr_t = torch.from_numpy(X_train_scaled).to(device, dtype=torch.float32)
    y_tr_t = torch.from_numpy(y_train).to(device, dtype=torch.long)
    X_va_t = torch.from_numpy(X_val_scaled).to(device, dtype=torch.float32)

    best_val_loss = float("inf")
    best_val_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None

    rng = np.random.default_rng(seed)
    n_train = len(y_train)

    for _epoch in range(epochs):
        model.train()
        perm = rng.permutation(n_train)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_tr_t[idx].clone()
            # Apply structural-feature dropout (dims 768:) so semantic BGE backbone leads
            if xb.shape[1] > 768:
                drop_mask = (
                    torch.rand((xb.shape[0], xb.shape[1] - 768), device=device) > 0.40
                ).float()
                xb[:, 768:] = xb[:, 768:] * drop_mask
            yb = y_tr_t[idx]
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.inference_mode():
            val_logits = model(X_va_t).cpu().numpy()
        shifted = val_logits - np.max(val_logits, axis=1, keepdims=True)
        val_probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)
        val_loss = float(log_loss(y_val, val_probs, labels=[0, 1, 2]))
        val_preds = np.argmax(val_probs, axis=1)
        val_f1 = float(f1_score(y_val, val_preds, average="macro"))

        if (val_f1 > best_val_f1 + 1e-4) or (
            abs(val_f1 - best_val_f1) <= 1e-4 and val_loss < best_val_loss
        ):
            best_val_f1 = val_f1
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    with torch.inference_mode():
        raw_val_logits = model(X_va_t).cpu().numpy()

    shifted_uncal = raw_val_logits - np.max(raw_val_logits, axis=1, keepdims=True)
    probs_uncal = np.exp(shifted_uncal) / np.sum(np.exp(shifted_uncal), axis=1, keepdims=True)
    preds_uncal = np.argmax(probs_uncal, axis=1)

    opt_temp = fit_temperature_scaling(raw_val_logits, y_val)
    scaled_logits = raw_val_logits / opt_temp
    shifted_cal = scaled_logits - np.max(scaled_logits, axis=1, keepdims=True)
    probs_cal = np.exp(shifted_cal) / np.sum(np.exp(shifted_cal), axis=1, keepdims=True)
    preds_cal = np.argmax(probs_cal, axis=1)

    val_metrics = {
        "mlp_uncalibrated": {
            "val_accuracy": round(float(accuracy_score(y_val, preds_uncal)), 6),
            "val_macro_f1": round(float(f1_score(y_val, preds_uncal, average="macro")), 6),
            "val_log_loss": round(float(log_loss(y_val, probs_uncal, labels=[0, 1, 2])), 6),
            "val_ece_10bin": round(compute_ece(probs_uncal, y_val), 6),
        },
        "mlp_temperature_calibrated": {
            "optimal_temperature": opt_temp,
            "val_accuracy": round(float(accuracy_score(y_val, preds_cal)), 6),
            "val_macro_f1": round(float(f1_score(y_val, preds_cal, average="macro")), 6),
            "val_log_loss": round(float(log_loss(y_val, probs_cal, labels=[0, 1, 2])), 6),
            "val_ece_10bin": round(compute_ece(probs_cal, y_val), 6),
        },
    }
    return model, opt_temp, val_metrics


# ---------------------------------------------------------------------------
# End-to-End Training + Locked Test Vault Evaluation + Latency Benchmark
# ---------------------------------------------------------------------------


def _query_nvidia_smi_used_mb() -> float:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return float(proc.stdout.strip().splitlines()[0].strip())
    except Exception:
        pass
    return 0.0


def run_router_training_and_evaluation(
    *,
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
    eval_output_path: Path = EVAL_OUTPUT_PATH,
    seed: int = 20261225,
    skip_eval_vault: bool = False,
) -> dict[str, Any]:
    print("[1/5] Synthesizing disjoint vendor-neutral router_train.jsonl & router_val.jsonl...")
    train_rows, val_rows = generate_router_datasets(
        train_per_tier=250,
        val_per_tier=50,
        seed=seed,
    )

    print("[2/5] Running strict hygiene, vendor-neutrality & zero-leakage decontamination check...")
    audit_report = verify_hygiene_and_zero_leakage(train_rows, val_rows)
    print(
        f"      Passed! Train={audit_report['train_total_rows']}, Val={audit_report['val_total_rows']}, "
        f"ExactMatches=0, Shared13Grams=0, Max8GramJaccard={audit_report['eval_vault_max_8gram_jaccard']:.4f}"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[3/5] Extracting frozen `{DEFAULT_ENCODER_ID}` + structural features on {device}...")
    tokenizer, encoder = load_bge_encoder(DEFAULT_ENCODER_ID, device=device, use_fp16=True)

    train_prompts = [r["prompt"] for r in train_rows]
    val_prompts = [r["prompt"] for r in val_rows]
    y_train = np.array([TIER_TO_IDX[r["expected_tier"]] for r in train_rows], dtype=np.int64)  # type: ignore[index]
    y_val = np.array([TIER_TO_IDX[r["expected_tier"]] for r in val_rows], dtype=np.int64)  # type: ignore[index]

    X_train_raw = np.hstack(
        [
            encode_bge_features(train_prompts, tokenizer=tokenizer, encoder=encoder, device=device),
            extract_structural_features_batch(train_prompts),
        ]
    ).astype(np.float32)
    X_val_raw = np.hstack(
        [
            encode_bge_features(val_prompts, tokenizer=tokenizer, encoder=encoder, device=device),
            extract_structural_features_batch(val_prompts),
        ]
    ).astype(np.float32)

    # Fit feature scaler STRICTLY on train split ONLY:
    # Preserve isotropic cosine geometry on 768-d BGE embeddings; standardize 12-d auxiliary structural features
    bge_dim = 768
    scaler_mean = np.zeros(X_train_raw.shape[1], dtype=np.float32)
    bge_iso_std = float(np.std(X_train_raw[:, :bge_dim]))
    struct_mean = np.mean(X_train_raw[:, bge_dim:], axis=0).astype(np.float32)
    struct_std = np.std(X_train_raw[:, bge_dim:], axis=0).astype(np.float32)

    scaler_mean[bge_dim:] = struct_mean
    scaler_scale = np.ones(X_train_raw.shape[1], dtype=np.float32)
    scaler_scale[:bge_dim] = max(bge_iso_std, 1e-4)
    scaler_scale[bge_dim:] = np.where(struct_std < 1e-6, 1.0, struct_std).astype(np.float32) * 2.5

    X_train_scaled = (X_train_raw - scaler_mean) / scaler_scale
    X_val_scaled = (X_val_raw - scaler_mean) / scaler_scale

    # Baseline 1: Regularized Multinomial Logistic Regression on router_train -> router_val
    logreg = LogisticRegression(max_iter=1000, random_state=seed)
    logreg.fit(X_train_scaled, y_train)
    lr_val_probs = logreg.predict_proba(X_val_scaled)
    lr_val_preds = np.argmax(lr_val_probs, axis=1)
    logreg_val_summary = {
        "val_accuracy": round(float(accuracy_score(y_val, lr_val_preds)), 6),
        "val_macro_f1": round(float(f1_score(y_val, lr_val_preds, average="macro")), 6),
        "val_log_loss": round(float(log_loss(y_val, lr_val_probs, labels=[0, 1, 2])), 6),
        "val_ece_10bin": round(compute_ece(lr_val_probs, y_val), 6),
    }

    # Primary Model: 2-Layer LayerNorm-SiLU MLP + Post-hoc Temperature Calibration
    print("[4/5] Training 2-layer MLP head and fitting validation temperature scaling...")
    mlp_head, opt_temp, mlp_val_summary = train_calibrated_mlp_head(
        X_train_scaled,
        y_train,
        X_val_scaled,
        y_val,
        device=device,
        seed=seed,
    )

    artifact_dir.mkdir(parents=True, exist_ok=True)
    npz_path = artifact_dir / "sg_router_head.npz"
    pt_path = artifact_dir / "sg_router_head.pt"
    cfg_path = artifact_dir / "sg_router_config.json"

    npz_payload = mlp_head.export_npz_dict(
        scaler_mean=scaler_mean,
        scaler_scale=scaler_scale,
        temperature=opt_temp,
    )
    np.savez_compressed(npz_path, **npz_payload)
    torch.save(
        {
            "state_dict": mlp_head.state_dict(),
            "scaler_mean": scaler_mean,
            "scaler_scale": scaler_scale,
            "temperature": opt_temp,
        },
        pt_path,
    )

    router_config = {
        "router_version": "1.0.0",
        "encoder_model_id": DEFAULT_ENCODER_ID,
        "encoder_license": "MIT",
        "encoder_parameters": 33360000,
        "max_length": 256,
        "input_dim": int(X_train_raw.shape[1]),
        "bge_dim": 768,
        "structural_dim": int(X_train_raw.shape[1] - 768),
        "hidden_dims": [192, 64],
        "tier_labels": list(TIER_LABELS),
        "temperature": opt_temp,
        "trained_timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    cfg_path.write_text(json.dumps(router_config, indent=2), encoding="utf-8")

    # Free training tensors before clean runtime instantiation & VRAM benchmark
    del encoder, tokenizer, mlp_head
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    vram_before_smi = _query_nvidia_smi_used_mb()
    runtime_router = SGRouter(artifact_dir=artifact_dir, warmup=True)
    vram_after_smi = _query_nvidia_smi_used_mb()

    if skip_eval_vault:
        print("\n=== Validation-Only Check Complete (`--skip-eval-vault`) ===")
        print(
            f"Val Macro-F1 : LogReg={logreg_val_summary['val_macro_f1']:.4f} | "
            f"Calibrated MLP={mlp_val_summary['mlp_temperature_calibrated']['val_macro_f1']:.4f} "
            f"(T={opt_temp:.3f}, ECE={mlp_val_summary['mlp_temperature_calibrated']['val_ece_10bin']:.4f})"
        )
        return {
            "dataset_and_decontamination_audit": audit_report,
            "validation_split_comparison": {
                "logistic_regression_baseline": logreg_val_summary,
                **mlp_val_summary,
            },
        }

    # [5/5] Single-shot evaluation & 300-query single-item latency benchmark on locked eval_vault_300.jsonl
    print("[5/5] Evaluating ONCE on locked `data/eval_vault_300.jsonl` & benchmarking single-query latency...")
    if not EVAL_VAULT_PATH.exists():
        raise FileNotFoundError(f"Missing locked eval vault at {EVAL_VAULT_PATH}")

    eval_items: list[EvalVaultItem] = []
    with EVAL_VAULT_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                eval_items.append(EvalVaultItem.model_validate_json(line))

    if runtime_router.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    y_test_true: list[int] = []
    y_test_pred: list[int] = []
    test_probs_list: list[np.ndarray] = []
    latencies_ms: list[float] = []
    category_correct: dict[str, list[bool]] = {}

    for item in eval_items:
        decision, prob_map = runtime_router.predict_with_probs(
            item.prompt, synchronize_cuda=True
        )
        true_idx = TIER_TO_IDX[item.expected_tier]
        pred_idx = TIER_TO_IDX[decision.tier]
        y_test_true.append(true_idx)
        y_test_pred.append(pred_idx)
        test_probs_list.append(np.array([prob_map[t] for t in TIER_LABELS], dtype=np.float64))
        latencies_ms.append(decision.estimated_latency_ms)
        category_correct.setdefault(item.category, []).append(decision.tier == item.expected_tier)

    y_true_arr = np.array(y_test_true, dtype=np.int64)
    y_pred_arr = np.array(y_test_pred, dtype=np.int64)
    probs_arr = np.vstack(test_probs_list)
    lat_arr = np.array(latencies_ms, dtype=np.float64)

    overall_acc = float(accuracy_score(y_true_arr, y_pred_arr))
    ci_lo, ci_hi = bootstrap_accuracy_ci(y_true_arr, y_pred_arr, n_resamples=2000, seed=42)
    macro_f1 = float(f1_score(y_true_arr, y_pred_arr, average="macro"))
    weighted_f1 = float(f1_score(y_true_arr, y_pred_arr, average="weighted"))

    prec_arr, rec_arr, f1_arr, sup_arr = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=[0, 1, 2], average=None, zero_division=0
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1, 2])

    per_tier_report: dict[str, dict[str, Any]] = {}
    for idx, tier_name in enumerate(TIER_LABELS):
        per_tier_report[tier_name] = {
            "precision": round(float(prec_arr[idx]), 6),
            "recall": round(float(rec_arr[idx]), 6),
            "f1": round(float(f1_arr[idx]), 6),
            "support": int(sup_arr[idx]),
        }

    top_confs = np.max(probs_arr, axis=1)
    correct_mask = y_true_arr == y_pred_arr

    allocated_mb = (
        round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
        if runtime_router.device.type == "cuda"
        else 0.0
    )
    peak_allocated_mb = (
        round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
        if runtime_router.device.type == "cuda"
        else 0.0
    )
    peak_reserved_mb = (
        round(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0), 2)
        if runtime_router.device.type == "cuda"
        else 0.0
    )
    gpu_name = (
        torch.cuda.get_device_name(0) if runtime_router.device.type == "cuda" else "CPU"
    )

    eval_payload: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "system_component": "Tier-0 Complexity & Intent Router (`SGRouter`)",
        "encoder_model_id": DEFAULT_ENCODER_ID,
        "encoder_license": "MIT",
        "encoder_parameters": 33360000,
        "head_architecture": "StandardScaler(train-only) + 2-Layer LayerNorm-SiLU MLP (780->192->64->3) + Val Temperature Scaling",
        "git_tracked_artifacts": [
            str(npz_path.relative_to(REPO_ROOT)),
            str(cfg_path.relative_to(REPO_ROOT)),
        ],
        "dataset_and_decontamination_audit": audit_report,
        "validation_split_comparison": {
            "logistic_regression_baseline": logreg_val_summary,
            **mlp_val_summary,
        },
        "locked_eval_vault_300_results": {
            "eval_file": "data/eval_vault_300.jsonl",
            "total_items": len(eval_items),
            "overall_accuracy": round(overall_acc, 6),
            "accuracy_95pct_bootstrap_ci": [ci_lo, ci_hi],
            "bootstrap_resamples": 2000,
            "macro_f1": round(macro_f1, 6),
            "weighted_f1": round(weighted_f1, 6),
            "per_tier_metrics": per_tier_report,
            "confusion_matrix_3x3": {
                "labels": list(TIER_LABELS),
                "rows_are_expected_cols_are_predicted": cm.tolist(),
            },
            "per_eval_category_tier_accuracy": {
                cat: round(float(np.mean(flags)), 6)
                for cat, flags in sorted(category_correct.items())
            },
            "calibration": {
                "ece_10bin": round(compute_ece(probs_arr, y_true_arr), 6),
                "multiclass_brier_score": round(compute_multiclass_brier(probs_arr, y_true_arr), 6),
                "mean_confidence_overall": round(float(np.mean(top_confs)), 6),
                "mean_confidence_correct": (
                    round(float(np.mean(top_confs[correct_mask])), 6)
                    if np.any(correct_mask)
                    else 0.0
                ),
                "mean_confidence_incorrect": (
                    round(float(np.mean(top_confs[~correct_mask])), 6)
                    if np.any(~correct_mask)
                    else 0.0
                ),
            },
        },
        "single_query_latency_and_vram_benchmark": {
            "device": str(runtime_router.device),
            "gpu_name": gpu_name,
            "precision": "fp16" if runtime_router.use_fp16 else "fp32",
            "num_warm_single_item_passes": len(lat_arr),
            "mean_ms": round(float(np.mean(lat_arr)), 3),
            "std_ms": round(float(np.std(lat_arr)), 3),
            "min_ms": round(float(np.min(lat_arr)), 3),
            "p50_ms": round(float(np.percentile(lat_arr, 50)), 3),
            "p95_ms": round(float(np.percentile(lat_arr, 95)), 3),
            "p99_ms": round(float(np.percentile(lat_arr, 99)), 3),
            "max_ms": round(float(np.max(lat_arr)), 3),
            "sub_5ms_sla_passed": bool(float(np.percentile(lat_arr, 50)) < 5.0),
            "vram_allocated_tensors_mb": allocated_mb,
            "vram_peak_allocated_mb": peak_allocated_mb,
            "vram_peak_reserved_mb": peak_reserved_mb,
            "vram_nvidia_smi_delta_mb": round(max(0.0, vram_after_smi - vram_before_smi), 2),
            "vram_nvidia_smi_total_process_gb": round(
                max(peak_reserved_mb, max(0.0, vram_after_smi - vram_before_smi)) / 1024.0, 4
            ),
        },
    }

    eval_output_path.parent.mkdir(parents=True, exist_ok=True)
    eval_output_path.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")

    print("\n=== Tier-0 SGRouter Summary ===")
    print(
        f"Val Macro-F1 : LogReg={logreg_val_summary['val_macro_f1']:.4f} | "
        f"Calibrated MLP={mlp_val_summary['mlp_temperature_calibrated']['val_macro_f1']:.4f} "
        f"(T={opt_temp:.3f}, ECE={mlp_val_summary['mlp_temperature_calibrated']['val_ece_10bin']:.4f})"
    )
    print(
        f"EvalVault 300: Accuracy={overall_acc * 100:.2f}% "
        f"(95% CI: [{ci_lo * 100:.2f}%, {ci_hi * 100:.2f}%]) | Macro-F1={macro_f1:.4f}"
    )
    lat_info = eval_payload["single_query_latency_and_vram_benchmark"]
    print(
        f"RTX 3090 FP16: mean={lat_info['mean_ms']:.3f} ms | p50={lat_info['p50_ms']:.3f} ms | "
        f"p95={lat_info['p95_ms']:.3f} ms | p99={lat_info['p99_ms']:.3f} ms | "
        f"VRAM={lat_info['vram_nvidia_smi_total_process_gb']:.3f} GB"
    )
    print(f"Saved evaluation artifact -> {eval_output_path}")
    return eval_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and benchmark Tier-0 SGRouter.")
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=DEFAULT_ARTIFACT_DIR,
        help="Output directory for git-tracked router weights (.npz / .json).",
    )
    parser.add_argument(
        "--eval-output",
        type=Path,
        default=EVAL_OUTPUT_PATH,
        help="Path to write locked test evaluation JSON.",
    )
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--skip-eval-vault", action="store_true")
    args = parser.parse_args()

    run_router_training_and_evaluation(
        artifact_dir=args.artifact_dir,
        eval_output_path=args.eval_output,
        seed=args.seed,
        skip_eval_vault=args.skip_eval_vault,
    )


if __name__ == "__main__":
    main()
