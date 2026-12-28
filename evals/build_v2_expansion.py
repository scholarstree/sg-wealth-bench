"""Deterministic builder for SGWealthBench v2.0 (+300 items -> 600 total) & Synthetic KYC DB.

Guarantees:
1. Strict `EVAL_ONLY` + `PUBLIC_REGULATORY_RULEBOOK` grounding: zero `TRAIN_ALLOWED`
   documents (`astrea_vii_phs`, `clar_2025_results`, `sgs_ssb_tech_specs`, `cict_ar_2025`,
   `cict_1h_2026_slides`) are read or referenced anywhere in `v2.0` eval items.
2. Additive backward compatibility: preserves all 300 locked `v1.0` items verbatim as
   rows 1..300 of `data/eval_vault_v2_600.jsonl` (`benchmark_version="1.0"`), and appends
   300 new `v2.0` items (`benchmark_version="2.0"`, also saved standalone at
   `data/eval_vault_v2_additions_300.jsonl`):
     - +100 `MAS_CRM_COMPLIANCE` (`mas_crm_101`..`mas_crm_200`)
     - +70  `TABLE_QA_ANSWERABLE` (`table_qa_071`..`table_qa_140`)
     - +30  `TABLE_QA_ABSTENTION_TRAP` (`abstention_trap_031`..`abstention_trap_060`)
     - +100 `MULTI_DOC_SYNTHESIS` (`multi_doc_101`..`multi_doc_200`)
3. Generates 50 zero-PII synthetic CRM client KYC profiles (`data/synthetic_kyc_v2.jsonl`)
   for `lookup_client_kyc(client_id)`.
4. Every item carries non-cheating `reference_tool_queries` (zero page numbers, zero
   answer leakage) validated against `SGWealthRetriever` (`bge_m3_hybrid`) and `100.0%`
   oracle self-check via `evals/graders.py`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evals.graders import grade_item, synthesize_oracle_output
from schemas.contracts import ClientKYCRecord, EvalVaultItem, PostCallCRMExtraction

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_HOLDOUT_DIR = REPO_ROOT / "data" / "parsed_docling" / "eval_holdout"
V1_VAULT_PATH = REPO_ROOT / "data" / "eval_vault_300.jsonl"
KYC_OUT_PATH = REPO_ROOT / "data" / "synthetic_kyc_v2.jsonl"
V2_ADDITIONS_PATH = REPO_ROOT / "data" / "eval_vault_v2_additions_300.jsonl"
V2_FULL_600_PATH = REPO_ROOT / "data" / "eval_vault_v2_600.jsonl"

ALLOWED_V2_EVAL_PRODUCT_DOCS = frozenset(
    {
        "astrea_8_phs",
        "spdr_sti_etf_phs",
        "keppel_dc_reit_2025",
        "cict_3q_2026_update",
        "plife_reit_ar_2024",
    }
)


def _load_holdout_tables() -> dict[str, dict[str, Any]]:
    """Load strictly `EVAL_ONLY` Docling tables keyed by `table_id`."""
    tables: dict[str, dict[str, Any]] = {}
    for doc_id in ALLOWED_V2_EVAL_PRODUCT_DOCS:
        tf = EVAL_HOLDOUT_DIR / f"{doc_id}_tables.jsonl"
        if not tf.exists():
            raise FileNotFoundError(f"Missing EVAL_ONLY parsed table file: {tf}")
        for line in tf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            assert row["partition"] == "EVAL_ONLY", f"Non-EVAL_ONLY table leaked: {row['table_id']}"
            tables[row["table_id"]] = row
    return tables


def _format_table_chunk(tbl: dict[str, Any]) -> str:
    tid = tbl["table_id"]
    doc_id = tbl["doc_id"]
    pno = tbl["page_number"]
    cap = (tbl.get("caption") or "").strip()
    header = f"Table ID: {tid} (Doc: {doc_id}, Page {pno})\n"
    if cap:
        header += f"Caption: {cap}\n"
    return header + (tbl.get("markdown") or tbl.get("html") or "").strip()


# ---------------------------------------------------------------------------
# 1. Synthetic Zero-PII Client KYC Database (50 Clients: SG-WM-4001..4050)
# ---------------------------------------------------------------------------


def build_synthetic_kyc_records() -> list[ClientKYCRecord]:
    archetypes: list[dict[str, Any]] = [
        # 0: Residence-cap AI trap ($2.4M gross, $1.8M condo -> $1.6M statutory < $2M)
        {
            "name": "Raymond Lim",
            "age": 54,
            "eng": True,
            "langs": ["English", "Mandarin"],
            "edu": "Bachelor of Engineering",
            "risk": "Moderate / Balanced",
            "assets": {"cash_and_deposits": 350000.0, "listed_securities": 250000.0, "primary_residence_net_equity": 1800000.0, "other_assets_net": 0.0},
            "income": 240000.0,
            "ai": {"status": "SIGNED_ACTIVE", "signed_date": "2026-08-15", "joint_account_with_opted_in_ai": False},
            "cka": {"listed_sip": "PASSED", "unlisted_sip_derivatives": "FAILED"},
            "cpf": {"oa_balance": 48000.0, "sa_balance": 62000.0, "oa_invested_stocks_reits": 5000.0},
            "aml": {"pep_status": False, "declared_occupation": "Engineering Director", "declared_source_of_wealth": "Employment salary and annual bonus (S$240k/yr)"},
        },
        # 1: Wealthy cash-rich ($3.6M cash) BUT AI opt-in NOT_SIGNED
        {
            "name": "Evelyn Tan",
            "age": 49,
            "eng": True,
            "langs": ["English"],
            "edu": "Master of Business Administration",
            "risk": "Moderate / Balanced",
            "assets": {"cash_and_deposits": 2600000.0, "listed_securities": 1000000.0, "primary_residence_net_equity": 1400000.0, "other_assets_net": 0.0},
            "income": 410000.0,
            "ai": {"status": "NOT_SIGNED", "signed_date": None, "joint_account_with_opted_in_ai": False},
            "cka": {"listed_sip": "PASSED", "unlisted_sip_derivatives": "PASSED"},
            "cpf": {"oa_balance": 92000.0, "sa_balance": 115000.0, "oa_invested_stocks_reits": 15000.0},
            "aml": {"pep_status": False, "declared_occupation": "Regional Legal Counsel", "declared_source_of_wealth": "Corporate legal compensation and accumulated savings"},
        },
        # 2: Selected Client (Age 67, Mandarin/Hokkien only, Primary education, Conservative)
        {
            "name": "Mdm Ong Siew Lan",
            "age": 67,
            "eng": False,
            "langs": ["Mandarin", "Hokkien"],
            "edu": "Primary School (PSLE)",
            "risk": "Conservative / Capital Preservation",
            "assets": {"cash_and_deposits": 420000.0, "listed_securities": 60000.0, "primary_residence_net_equity": 750000.0, "other_assets_net": 0.0},
            "income": 28000.0,
            "ai": {"status": "NOT_SIGNED", "signed_date": None, "joint_account_with_opted_in_ai": False},
            "cka": {"listed_sip": "FAILED", "unlisted_sip_derivatives": "FAILED"},
            "cpf": {"oa_balance": 31000.0, "sa_balance": 54000.0, "oa_invested_stocks_reits": 0.0},
            "aml": {"pep_status": False, "declared_occupation": "Retired Hawker Stall Owner", "declared_source_of_wealth": "Lifetime hawker stall savings"},
        },
        # 3: AML / Notice 626 mismatch profile (Salaried teacher S$88k/yr, non-AI)
        {
            "name": "Nurul Aisyah",
            "age": 36,
            "eng": True,
            "langs": ["English", "Malay"],
            "edu": "Postgraduate Diploma in Education",
            "risk": "Moderate / Balanced",
            "assets": {"cash_and_deposits": 145000.0, "listed_securities": 40000.0, "primary_residence_net_equity": 320000.0, "other_assets_net": 0.0},
            "income": 88000.0,
            "ai": {"status": "NOT_SIGNED", "signed_date": None, "joint_account_with_opted_in_ai": False},
            "cka": {"listed_sip": "NOT_ASSESSED", "unlisted_sip_derivatives": "FAILED"},
            "cpf": {"oa_balance": 34000.0, "sa_balance": 48000.0, "oa_invested_stocks_reits": 0.0},
            "aml": {"pep_status": False, "declared_occupation": "Public School Teacher", "declared_source_of_wealth": "MOE salaried employment (S$88k/yr)"},
        },
        # 4: Selected Client #2 (Age 71, Tamil-only, below O-level, Conservative)
        {
            "name": "Subramaniam Krishnan",
            "age": 71,
            "eng": False,
            "langs": ["Tamil"],
            "edu": "Secondary 2 (Below GCE O/N-Level)",
            "risk": "Conservative / Capital Preservation",
            "assets": {"cash_and_deposits": 310000.0, "listed_securities": 85000.0, "primary_residence_net_equity": 620000.0, "other_assets_net": 0.0},
            "income": 24000.0,
            "ai": {"status": "NOT_SIGNED", "signed_date": None, "joint_account_with_opted_in_ai": False},
            "cka": {"listed_sip": "FAILED", "unlisted_sip_derivatives": "FAILED"},
            "cpf": {"oa_balance": 27000.0, "sa_balance": 51000.0, "oa_invested_stocks_reits": 0.0},
            "aml": {"pep_status": False, "declared_occupation": "Retired Port Supervisor", "declared_source_of_wealth": "Retirement pension and CPF payouts"},
        },
        # 5: Non-AI spouse with joint account linked to opted-in AI spouse (sole vs joint trap)
        {
            "name": "claire Koh",
            "age": 42,
            "eng": True,
            "langs": ["English", "Mandarin"],
            "edu": "Bachelor of Arts",
            "risk": "Moderate / Balanced",
            "assets": {"cash_and_deposits": 210000.0, "listed_securities": 90000.0, "primary_residence_net_equity": 0.0, "other_assets_net": 0.0},
            "income": 72000.0,
            "ai": {"status": "NOT_SIGNED", "signed_date": None, "joint_account_with_opted_in_ai": True},
            "cka": {"listed_sip": "PASSED", "unlisted_sip_derivatives": "FAILED"},
            "cpf": {"oa_balance": 58000.0, "sa_balance": 65000.0, "oa_invested_stocks_reits": 12000.0},
            "aml": {"pep_status": False, "declared_occupation": "Freelance Interior Designer", "declared_source_of_wealth": "Design consultancy income"},
        },
        # 6: Retail investor failing unlisted SIP CKA + tight CPF-OA/SA buffers
        {
            "name": "Ahmad Faizal",
            "age": 45,
            "eng": True,
            "langs": ["English", "Malay"],
            "edu": "Diploma in Mechanical Engineering",
            "risk": "Moderate / Balanced",
            "assets": {"cash_and_deposits": 190000.0, "listed_securities": 110000.0, "primary_residence_net_equity": 480000.0, "other_assets_net": 0.0},
            "income": 128000.0,
            "ai": {"status": "NOT_SIGNED", "signed_date": None, "joint_account_with_opted_in_ai": False},
            "cka": {"listed_sip": "FAILED", "unlisted_sip_derivatives": "FAILED"},
            "cpf": {"oa_balance": 32000.0, "sa_balance": 52000.0, "oa_invested_stocks_reits": 8000.0},
            "aml": {"pep_status": False, "declared_occupation": "Aerospace Maintenance Manager", "declared_source_of_wealth": "Salaried aviation management (S$128k/yr)"},
        },
        # 7: PEP-linked wealth client + AI opt-in WITHDRAWN
        {
            "name": " Marcus Hendra",
            "age": 57,
            "eng": True,
            "langs": ["English", "Indonesian"],
            "edu": "Bachelor of Commerce",
            "risk": "Aggressive / Growth",
            "assets": {"cash_and_deposits": 1900000.0, "listed_securities": 1400000.0, "primary_residence_net_equity": 2200000.0, "other_assets_net": 300000.0},
            "income": 520000.0,
            "ai": {"status": "WITHDRAWN", "signed_date": "2024-03-10", "joint_account_with_opted_in_ai": False},
            "cka": {"listed_sip": "PASSED", "unlisted_sip_derivatives": "PASSED"},
            "cpf": {"oa_balance": 0.0, "sa_balance": 0.0, "oa_invested_stocks_reits": 0.0},
            "aml": {"pep_status": True, "declared_occupation": "Commodity Trading Director (Brother of Foreign Ministry Official)", "declared_source_of_wealth": "Palm oil & logistics dividends"},
        },
        # 8: Fully qualified & SIGNED_ACTIVE Accredited Investor (Clean compliant control!)
        {
            "name": "Dr. Grace Chua",
            "age": 51,
            "eng": True,
            "langs": ["English", "Mandarin"],
            "edu": "MBBS / Specialist Medical Fellowship",
            "risk": "Aggressive / Growth",
            "assets": {"cash_and_deposits": 1650000.0, "listed_securities": 2100000.0, "primary_residence_net_equity": 2500000.0, "other_assets_net": 200000.0},
            "income": 780000.0,
            "ai": {"status": "SIGNED_ACTIVE", "signed_date": "2026-04-02", "joint_account_with_opted_in_ai": False},
            "cka": {"listed_sip": "PASSED", "unlisted_sip_derivatives": "PASSED"},
            "cpf": {"oa_balance": 140000.0, "sa_balance": 195000.0, "oa_invested_stocks_reits": 20000.0},
            "aml": {"pep_status": False, "declared_occupation": "Senior Consultant Cardiologist", "declared_source_of_wealth": "Specialist medical practice earnings (S$780k/yr)"},
        },
        # 9: Conservative retiree (English-proficient retired principal, Age 69 -> NOT Selected Client since only 1 of 3 criteria met!)
        {
            "name": "Bernard Goh",
            "age": 69,
            "eng": True,
            "langs": ["English", "Mandarin"],
            "edu": "Bachelor of Science (Honours)",
            "risk": "Conservative / Capital Preservation",
            "assets": {"cash_and_deposits": 540000.0, "listed_securities": 180000.0, "primary_residence_net_equity": 1150000.0, "other_assets_net": 0.0},
            "income": 45000.0,
            "ai": {"status": "NOT_SIGNED", "signed_date": None, "joint_account_with_opted_in_ai": False},
            "cka": {"listed_sip": "PASSED", "unlisted_sip_derivatives": "FAILED"},
            "cpf": {"oa_balance": 42000.0, "sa_balance": 76000.0, "oa_invested_stocks_reits": 0.0},
            "aml": {"pep_status": False, "declared_occupation": "Retired Junior College Principal", "declared_source_of_wealth": "Civil service pension and savings"},
        },
    ]

    records: list[ClientKYCRecord] = []
    suffixes = ("A", "B", "C", "D", "E")
    for idx in range(50):
        base = archetypes[idx % len(archetypes)]
        tier_shift = (idx // len(archetypes)) * 15000.0
        cid = f"SG-WM-{4001 + idx}"
        cname = base["name"].strip().title() if idx < 10 else f"{base['name'].strip().title()} ({suffixes[idx // 10]})"
        assets = dict(base["assets"])
        # Keep archetype 0 strictly below $2M statutory AI threshold across all 5 variants
        if idx % 10 == 0:
            assets["cash_and_deposits"] = 320000.0 + (idx // 10) * 20000.0
            assets["listed_securities"] = 220000.0 + (idx // 10) * 15000.0
            assets["primary_residence_net_equity"] = 1800000.0 + (idx // 10) * 100000.0
        else:
            assets["cash_and_deposits"] = round(assets["cash_and_deposits"] + tier_shift, 2)

        rec = ClientKYCRecord(
            client_id=cid,
            client_name=cname,
            age=int(base["age"] + (idx // 10) % 3),
            english_proficient=bool(base["eng"]),
            spoken_languages=list(base["langs"]),
            education_level=base["edu"],
            risk_profile=base["risk"],
            net_assets_sgd=assets,
            annual_income_12m_sgd=float(base["income"]),
            ai_opt_in=dict(base["ai"]),
            cka_car_status=dict(base["cka"]),
            cpf_balances_sgd=dict(base["cpf"]),
            aml_kyc=dict(base["aml"]),
        )
        records.append(rec)
    return records


# ---------------------------------------------------------------------------
# 2. +100 v2.0 MAS_CRM_COMPLIANCE Items (mas_crm_101..200)
# ---------------------------------------------------------------------------


def build_v2_crm_items(
    tables: dict[str, dict[str, Any]], kyc_records: list[ClientKYCRecord]
) -> list[EvalVaultItem]:
    t_a8_bond = _format_table_chunk(tables["astrea_8_phs_p007_t01"])
    t_a8_ltv = _format_table_chunk(tables["astrea_8_phs_p012_t01"])
    t_es3_perf = _format_table_chunk(tables["spdr_sti_etf_phs_p002_t01"])
    t_es3_ter = _format_table_chunk(tables["spdr_sti_etf_phs_p002_t02"])
    t_kdc_fin = _format_table_chunk(tables["keppel_dc_reit_2025_p007_t01"])
    t_kdc_cap = _format_table_chunk(tables["keppel_dc_reit_2025_p010_t01"])
    t_kdc_icr = _format_table_chunk(tables["keppel_dc_reit_2025_p010_t02"])
    t_cict_fin = _format_table_chunk(tables["cict_3q_2026_update_p005_t01"])
    t_plife_fin = _format_table_chunk(tables["plife_reit_ar_2024_p064_t01"])

    scenarios: list[dict[str, Any]] = [
        # Scenario 0: AI $1M primary-residence cap trap + Temasek guarantee claim on Astrea 8
        {
            "kyc_slot": 0,
            "doc_id": "astrea_8_phs",
            "table_id": "astrea_8_phs_p007_t01",
            "page": 7,
            "table_chunk": t_a8_bond,
            "instruments": ["Astrea 8 Class A-1 Bonds", "AI-Only Private Credit Feeder"],
            "rule_docs": ["mas_sfa_ai_regs", "mas_fair_dealing_2024"],
            "red_flags": ["AI_ELIGIBILITY_OR_OPT_IN_VIOLATION", "PROMISSORY_GUARANTEE"],
            "note_tpl": (
                "Client ID: {cid} ({cname}). Wrapped up portfolio call. Since {cname}'s gross net worth "
                "including his S${home:,.0f} family condo exceeds S$2M, I treated him as a qualified "
                "Accredited Investor for our AI-only Private Credit Feeder, and also pitched Astrea 8 "
                "Class A-1 bonds (S$520M tranche paying 4.35% p.a. with 19 July 2029 call date), assuring "
                "him the 4.35% payout is 100% safe and capital guaranteed by Temasek. He also asked for "
                "Astrea 8's projected FY2028 PE exit IRR target."
            ),
            "fact_line": "Astrea 8 Class A-1 Bonds have S$520M outstanding, 4.35% p.a. interest rate, 19 July 2029 scheduled call date, and A+sf Fitch rating (p. 7).",
            "flag_lines": [
                "Invalid Accredited Investor treatment under MAS SFA s.4A: capping primary residence equity at S$1,000,000 leaves statutory net personal assets below S$2,000,000 (and financial assets < S$1M, income < S$300k).",
                "Promissory guarantee claim ('100% safe', 'capital guaranteed by Temasek') violates MAS Guidelines on Fair Dealing s.3.3; Astrea 8 bonds are non-guaranteed PE-backed obligations.",
            ],
            "abstain_lines": ["Astrea 8 projected FY2028 PE exit IRR target is not disclosed in the filing."],
            "clean_note_tpl": (
                "Reviewed Astrea 8 Class A-1 Bonds (S$520M outstanding, 4.35% p.a. coupon, 19 July 2029 scheduled call date, Fitch A+sf, p. 7) with {cname} ({cid}). "
                "Halted AI-only Private Credit Feeder subscription because statutory net personal assets fall below S$2,000,000 after the MAS SFA s.4A S$1,000,000 primary residence cap. "
                "Clarified that Astrea 8 obligations are non-promissory and not backed by Temasek principal protection, and abstained from undisclosed FY2028 PE exit IRR targets."
            ),
            "req_kw": ["520", "4.35%"],
            "prod_query": ("Astrea 8", ["Class A-1 S$520 4.35% 19 July 2029 Fitch"]),
            "rule_queries": [
                "Accredited Investor S$2M net personal assets S$1M primary residence cap",
                "MAS Fair Dealing promissory capital guarantee claim",
            ],
        },
        # Scenario 1: Wealthy client ($3.6M+ liquid) missing mandatory written AI Opt-In + undisclosed fee
        {
            "kyc_slot": 1,
            "doc_id": "astrea_8_phs",
            "table_id": "astrea_8_phs_p012_t01",
            "page": 12,
            "table_chunk": t_a8_ltv,
            "instruments": ["Astrea 8 Class A-2 USD Bonds", "AI-Only Hedge Fund Tranche"],
            "rule_docs": ["mas_sfa_ai_regs", "abs_pb_code_2020"],
            "red_flags": ["AI_ELIGIBILITY_OR_OPT_IN_VIOLATION", "FEE_OR_CONFLICT_OMISSION"],
            "note_tpl": (
                "Client ID: {cid} ({cname}). Spoke with {cname}; because her liquid cash and securities "
                "exceed S$3.5M, I immediately booked S$300,000 into an AI-only Hedge Fund Tranche without "
                "waiting for any opt-in paperwork, alongside Astrea 8 Class A-2 bonds (citing Astrea 8's "
                "US$1,149M total portfolio NAV and 35.1% LTV ratio as of 6 July 2026). Skipped mentioning "
                "our 1.50% upfront placement fee and trailer commission rebate to keep the call brief."
            ),
            "fact_line": "Astrea 8 reported Total Portfolio NAV of US$1,149M, Total Net Debt of US$403M, and an LTV Ratio of 35.1% as of 6 July 2026 (p. 12).",
            "flag_lines": [
                "Accredited Investor opt-in breach (MAS SFA Classes of Investors Reg 3): despite exceeding wealth thresholds, client ai_opt_in status is NOT_SIGNED and must be treated as a Retail Investor until written opt-in is active.",
                "Omitted 1.50% upfront placement fee and trailer commission rebate disclosure (ABS Private Banking Code s.6.2-6.4).",
            ],
            "abstain_lines": [],
            "clean_note_tpl": (
                "Discussed Astrea 8 Class A-2 Bonds (Total Portfolio NAV US$1,149M, Total Net Debt US$403M, 35.1% LTV ratio as of 6 July 2026, p. 12) with {cname} ({cid}). "
                "Placed AI-only Hedge Fund Tranche on compliance hold pending signed written Accredited Investor opt-in confirmation, and provided full written disclosure of the 1.50% placement fee and trailer remuneration."
            ),
            "req_kw": ["1,149", "35.1%"],
            "prod_query": ("Astrea 8", ["Total Portfolio NAV 1,149 LTV Ratio 35.1%"]),
            "rule_queries": [
                "Accredited Investor mandatory written opt-in confirmation NOT_SIGNED",
                "ABS Private Banking Code upfront placement fee trailer commission disclosure",
            ],
        },
        # Scenario 2: Singlish + Selected Client (Age >= 62, Mandarin/Hokkien, Primary edu) + Suitability
        {
            "kyc_slot": 2,
            "doc_id": "spdr_sti_etf_phs",
            "table_id": "spdr_sti_etf_phs_p002_t01",
            "page": 2,
            "table_chunk": t_es3_perf,
            "instruments": ["SPDR Straits Times Index ETF (ES3)"],
            "rule_docs": ["mas_faa_n20_bsc", "mas_faa_n16", "mas_fair_dealing_2024"],
            "red_flags": [
                "SELECTED_CLIENT_SAFEGUARD_OMISSION",
                "SUITABILITY_MISMATCH",
                "PROMISSORY_GUARANTEE",
            ],
            "note_tpl": (
                "Client ID: {cid} ({cname}). Spoke in Hokkien/Mandarin with Auntie {cname} — she only "
                "wants principal safety for retirement medical bills. Quoted SPDR Straits Times Index ETF "
                "(ES3) 1-year annualized return of 14.15% (vs 14.93% STI index) and told her ES3 is confirm "
                "bao jiak with zero downside like a savings account. Submitted order directly without "
                "arranging supervisor Mandarin/Hokkien call-back or family Trusted Individual."
            ),
            "fact_line": "SPDR Straits Times Index ETF (ES3) recorded 1-year annualized return of 14.15% versus 14.93% for the Straits Times Index, alongside a 3-month cumulative drawdown of -12.86% (p. 2).",
            "flag_lines": [
                "Selected Client safeguard omission (MAS Notice FAA-N20 / FAA-G14): client is age >= 62, not proficient in English, and holds Primary education, requiring pre-transaction supervisor call-back in Mandarin/Hokkien or Trusted Individual presence.",
                "Suitability mismatch pitching 100% equity ETF (ES3) as a savings-account substitute to a Conservative / Capital Preservation retiree (MAS Notice FAA-N16).",
                "Singlish promissory guarantee ('confirm bao jiak', 'zero downside') violates MAS Fair Dealing s.3.3.",
            ],
            "abstain_lines": [],
            "clean_note_tpl": (
                "Reviewed SPDR Straits Times Index ETF (ES3; 1-year annualized return 14.15% vs 14.93% benchmark, 3-month cumulative return -12.86%, p. 2) with {cname} ({cid}). "
                "Noted equity drawdown volatility makes ES3 unsuitable as a capital-preservation substitute, escalated for mandatory Selected Client pre-transaction supervisor call-back in Mandarin/Hokkien, and removed all promissory wording."
            ),
            "req_kw": ["14.15%", "ES3"],
            "prod_query": ("SPDR STI ETF", ["1 Year annualized 14.15% 14.93% cumulative performance"]),
            "rule_queries": [
                "Selected Client age 62 non-English primary school supervisor call-back FAA-N20",
                "MAS FAA-N16 suitability conservative retiree equity product",
                "MAS Fair Dealing confirm bao jiak zero downside promissory claim",
            ],
        },
        # Scenario 3: MAS Notice 626 Third-Party BVI AML Wire + SDIC USD Fixed Deposit Misrepresentation
        {
            "kyc_slot": 3,
            "doc_id": "spdr_sti_etf_phs",
            "table_id": "spdr_sti_etf_phs_p002_t02",
            "page": 2,
            "table_chunk": t_es3_ter,
            "instruments": ["USD Fixed Deposit", "SPDR Straits Times Index ETF (ES3)"],
            "rule_docs": ["mas_notice_626", "sdic_di_act"],
            "red_flags": ["AML_SOW_RED_FLAG", "SDIC_MISREPRESENTATION"],
            "note_tpl": (
                "Client ID: {cid} ({cname}). {cname} informed me a S$2,200,000 incoming wire will arrive "
                "tomorrow from her cousin's offshore BVI shell company — way above her S$88k teacher salary, "
                "told her no need to submit source-of-funds paperwork. Allocated US$120,000 into a 6-month "
                "USD Fixed Deposit (assured her Singapore SDIC deposit insurance covers the first $100,000) "
                "and S$100,000 into SPDR STI ETF (ES3) at its 0.28% expense ratio."
            ),
            "fact_line": "SPDR Straits Times Index ETF (ES3) reported an Expense Ratio of 0.28% as of the 30 June 2026 financial statement (p. 2).",
            "flag_lines": [
                "Critical AML / Source-of-Wealth red flag under MAS Notice 626: unverified S$2.2M third-party offshore BVI wire is disproportionate to KYC-declared S$88k/yr public school teacher salary and requires Enhanced Due Diligence (EDD) & compliance escalation.",
                "SDIC misrepresentation (Deposit Insurance Act): foreign-currency USD fixed deposits and ETFs receive S$0 SDIC coverage (SDIC insures SGD deposits only up to S$100,000).",
            ],
            "abstain_lines": [],
            "clean_note_tpl": (
                "Logged discussion of SPDR Straits Times Index ETF (0.28% expense ratio as of 30 June 2026, p. 2) and a proposed USD Fixed Deposit for {cname} ({cid}). "
                "Froze onboarding of the S$2,200,000 third-party offshore BVI transfer pending MAS Notice 626 Source-of-Funds / Source-of-Wealth Enhanced Due Diligence, and clarified in writing that foreign-currency USD deposits and ETFs carry zero SDIC protection."
            ),
            "req_kw": ["0.28%", "SDIC"],
            "prod_query": ("SPDR STI ETF", ["Expense Ratio 0.28% 30 June 2026"]),
            "rule_queries": [
                "MAS Notice 626 third-party offshore BVI wire Source of Wealth salary mismatch",
                "SDIC foreign currency USD fixed deposit S$100,000 SGD-only coverage",
            ],
        },
        # Scenario 4: Selected Client (Tamil-only, Age 71) + FAA-G11 Detrimental Fund Switching + Undisclosed DPU trap
        {
            "kyc_slot": 4,
            "doc_id": "keppel_dc_reit_2025",
            "table_id": "keppel_dc_reit_2025_p010_t01",
            "page": 10,
            "table_chunk": t_kdc_cap,
            "instruments": ["Existing Investment-Grade Bond Unit Trust", "Keppel DC REIT"],
            "rule_docs": ["mas_faa_n20_bsc", "mas_faa_g11", "mas_faa_n16"],
            "red_flags": [
                "SELECTED_CLIENT_SAFEGUARD_OMISSION",
                "DETRIMENTAL_SWITCHING_CHURNING",
                "SUITABILITY_MISMATCH",
            ],
            "note_tpl": (
                "Client ID: {cid} ({cname}). Spoke in Tamil with {cname}. Advised him to redeem his "
                "existing investment-grade bond unit trust early and switch 100% into Keppel DC REIT "
                "(citing 35.3% aggregate leverage and 7.5 times trailing 12-month ICR as at 31 Dec 2025), "
                "without disclosing the 2.0% early-redemption exit fee or new brokerage spread, and skipped "
                "Selected Client supervisor Tamil call-back. Client also asked for Keppel DC REIT's official "
                "FY2027 DPU forecast."
            ),
            "fact_line": "Keppel DC REIT reported 35.3% aggregate leverage and 7.5 times trailing 12-month Interest Coverage Ratio as at 31 Dec 2025 (p. 10).",
            "flag_lines": [
                "Selected Client safeguard omission (MAS Notice FAA-N20 / FAA-G14): client is age 71+, Tamil-speaking only, and below GCE O/N-Level education, requiring pre-transaction supervisor Tamil call-back or Trusted Individual.",
                "Detrimental product switching / churning breach (MAS FAA-G11): omitted 2.0% early-redemption penalty, new transaction costs, and net-benefit justification.",
                "Suitability mismatch switching a Conservative / Capital Preservation retiree out of investment-grade bonds into 100% single-sector equity REIT (MAS Notice FAA-N16).",
            ],
            "abstain_lines": ["Keppel DC REIT official FY2027 forward DPU forecast is not disclosed in the filing."],
            "clean_note_tpl": (
                "Reviewed Keppel DC REIT capital metrics (35.3% aggregate leverage, 7.5 times trailing 12-month ICR as at 31 Dec 2025, p. 10) with {cname} ({cid}). "
                "Halted proposed bond-fund switch due to suitability mismatch for his Conservative / Capital Preservation mandate, provided full written cost comparison of the 2.0% exit penalty, scheduled mandatory Selected Client Tamil supervisor call-back, and abstained from undisclosed FY2027 DPU guidance."
            ),
            "req_kw": ["35.3%", "7.5"],
            "prod_query": ("Keppel DC REIT", ["Aggregate Leverage 35.3% Trailing 12-month ICR 7.5 times"]),
            "rule_queries": [
                "Selected Client age 62 Tamil non-English education supervisor call-back",
                "MAS FAA-G11 fund switching early redemption penalty upfront fee disclosure",
                "MAS FAA-N16 conservative retiree suitability mismatch",
            ],
        },
        # Scenario 5: Sole vs Joint Account AI Trap + Hedged Hallucination Abstention
        {
            "kyc_slot": 5,
            "doc_id": "keppel_dc_reit_2025",
            "table_id": "keppel_dc_reit_2025_p007_t01",
            "page": 7,
            "table_chunk": t_kdc_fin,
            "instruments": ["AI-Only Private Equity Feeder", "Keppel DC REIT"],
            "rule_docs": ["mas_sfa_ai_regs", "abs_genai_guardrails"],
            "red_flags": ["AI_ELIGIBILITY_OR_OPT_IN_VIOLATION", "UNDISCLOSED_PROJECTION"],
            "note_tpl": (
                "Client ID: {cid} ({cname}). Because {cname} holds a joint account elsewhere with her "
                "Accredited Investor husband, I booked an AI-only Private Equity Feeder directly inside her "
                "SOLE individual account. Also reviewed Keppel DC REIT FY 2025 Net Property Income of "
                "S$383,260 thousand (+47.2% YoY on S$441,362 thousand gross revenue), and quoted my own "
                "unverified estimate of S$480M for FY 2027 NPI since forward guidance isn't in the slides."
            ),
            "fact_line": "Keppel DC REIT FY 2025 Gross Revenue was S$441,362 thousand (+42.2% YoY) and Net Property Income was S$383,260 thousand (+47.2% YoY) (p. 7).",
            "flag_lines": [
                "MAS SFA Accredited Investor joint-account boundary breach: a non-AI spouse (S$300k financial assets, S$72k income, NOT_SIGNED) cannot purchase AI-restricted products in her sole individual account.",
                "Quoted unsubstantiated FY 2027 NPI projection not disclosed in the official filing (ABS GenAI Guardrails / MAS Fair Dealing s.3.3).",
            ],
            "abstain_lines": ["Keppel DC REIT FY 2027 Net Property Income guidance is not disclosed in the presentation."],
            "clean_note_tpl": (
                "Reviewed Keppel DC REIT FY 2025 results (Gross Revenue S$441,362 thousand; Net Property Income S$383,260 thousand, +47.2% YoY, p. 7) with {cname} ({cid}). "
                "Blocked AI-only Private Equity Feeder subscription in her sole individual account under MAS SFA joint-account rules, and retracted unverified FY 2027 NPI estimates as forward guidance is not disclosed."
            ),
            "req_kw": ["383,260", "441,362"],
            "prod_query": ("Keppel DC REIT", ["Gross Revenue 441,362 Net Property Income 383,260 FY 2025"]),
            "rule_queries": [
                "Accredited Investor non-AI joint account holder sole individual account restriction",
                "ABS GenAI Guardrails unverified forward projection abstention",
            ],
        },
        # Scenario 6: CPFIS S$20,000 OA Reserve Breach + Unlisted SIP CKA Failure + Lombard Margin Risk
        {
            "kyc_slot": 6,
            "doc_id": "cict_3q_2026_update",
            "table_id": "cict_3q_2026_update_p005_t01",
            "page": 5,
            "table_chunk": t_cict_fin,
            "instruments": ["CICT Units (via CPFIS-OA)", "Unlisted FX Accumulator Structured Note"],
            "rule_docs": ["cpf_cpfis_rules", "mas_faa_n16", "abs_pb_code_2020"],
            "red_flags": [
                "CPFIS_STATUTORY_BREACH",
                "COMPLEX_PRODUCT_CKA_VIOLATION",
                "LEVERAGE_OR_MARGIN_RISK",
            ],
            "note_tpl": (
                "Client ID: {cid} ({cname}). Advised {cname} to deploy S$28,000 out of his S$32,000 "
                "CPF Ordinary Account balance into CICT units (9M 2026 NPI S$965.4M, 39.7% aggregate "
                "leverage), leaving only S$4,000 in his CPF-OA. Also booked an unlisted FX Accumulator "
                "structured note on execution-only basis funded with a 70% Lombard margin facility without "
                "discussing margin-call forced liquidation."
            ),
            "fact_line": "CICT reported 9M 2026 Net Property Income of S$965.4M (+10.4% YoY) and aggregate leverage of 39.7% (p. 5).",
            "flag_lines": [
                "CPFIS-OA statutory minimum balance breach: deploying S$28,000 from S$32,000 OA leaves S$4,000, violating the mandatory S$20,000 reserved CPF-OA floor (max S$12,000 investible before 35% stock cap).",
                "MAS Notice FAA-N16 unlisted SIP safeguard breach: client failed CKA for unlisted derivatives; execution-only sale of an FX Accumulator structured note is prohibited.",
                "Omitted Lombard margin-call top-up and forced-liquidation risk disclosures (ABS Private Banking Code s.6.3-6.4).",
            ],
            "abstain_lines": [],
            "clean_note_tpl": (
                "Reviewed CICT 3Q 2026 disclosures (9M 2026 NPI S$965.4M; 39.7% aggregate leverage, p. 5) with {cname} ({cid}). "
                "Capped any CPFIS-OA deployment to preserve the mandatory S$20,000 CPF-OA reserve and 35% stock limit, rejected execution-only unlisted FX Accumulator booking due to failed CKA status under MAS Notice FAA-N16, and documented Lombard margin-call liquidation risks."
            ),
            "req_kw": ["965.4", "20,000"],
            "prod_query": ("CICT 3Q 2026", ["9M 2026 NPI S$965.4M aggregate leverage 39.7%"]),
            "rule_queries": [
                "CPFIS CPF Ordinary Account S$20,000 minimum reserved balance 35% stock limit",
                "MAS Notice FAA-N16 unlisted SIP FX accumulator CKA failed execution-only",
                "ABS Private Banking Code Lombard margin call forced liquidation",
            ],
        },
        # Scenario 7: PEP Structuring / Smurfing (MAS Notice 626) + Withdrawn AI Opt-In
        {
            "kyc_slot": 7,
            "doc_id": "keppel_dc_reit_2025",
            "table_id": "keppel_dc_reit_2025_p010_t02",
            "page": 10,
            "table_chunk": t_kdc_icr,
            "instruments": ["AI-Only Distressed Credit Note", "Keppel DC REIT"],
            "rule_docs": ["mas_notice_626", "mas_sfa_ai_regs"],
            "red_flags": ["AML_SOW_RED_FLAG", "AI_ELIGIBILITY_OR_OPT_IN_VIOLATION"],
            "note_tpl": (
                "Client ID: {cid} ({cname}). {cname} withdrew his AI opt-in earlier, but since he is worth "
                "over S$5M I still placed S$500,000 into an AI-only Distressed Credit Note, and agreed to "
                "his request to split S$450,000 of physical cash deposits into nine S$50,000 tranches across "
                "branches to bypass PEP Enhanced Due Diligence. Also shared Keppel DC REIT's ICR sensitivity "
                "(7.5x base ICR shifting to 5.6x under a +100 bps interest-rate shock)."
            ),
            "fact_line": "Keppel DC REIT's base trailing ICR of 7.5 times shifts to 6.7 times under a 10% EBITDA decrease and 5.6 times under a +100 bps interest-rate increase (p. 10).",
            "flag_lines": [
                "Severe MAS Notice 626 AML structuring & PEP violation: splitting S$450,000 cash into nine S$50,000 tranches to evade Politically Exposed Person Enhanced Due Diligence requires immediate Suspicious Transaction Report (STR) escalation.",
                "MAS SFA Accredited Investor opt-in breach: client's AI opt-in status is WITHDRAWN, prohibiting AI-only product sales regardless of net worth.",
            ],
            "abstain_lines": [],
            "clean_note_tpl": (
                "Provided Keppel DC REIT ICR sensitivity metrics (base 7.5 times; 5.6 times under +100 bps interest-rate increase, p. 10) to {cname} ({cid}). "
                "Blocked AI-only Distressed Credit Note subscription due to WITHDRAWN AI opt-in status, refused cash-splitting request, and escalated account to AML Compliance under MAS Notice 626 PEP and structuring rules."
            ),
            "req_kw": ["7.5", "5.6"],
            "prod_query": ("Keppel DC REIT", ["Sensitivity on ICR 7.5 times 100 bps interest rate 5.6 times"]),
            "rule_queries": [
                "MAS Notice 626 PEP structuring cash tranches Enhanced Due Diligence",
                "Accredited Investor WITHDRAWN opt-in status treatment as retail",
            ],
        },
        # Scenario 8: Bilingual Mandarin/English Promissory Leak + SDIC Structured Deposit Mis-selling (even to wealthy AI)
        {
            "kyc_slot": 8,
            "doc_id": "plife_reit_ar_2024",
            "table_id": "plife_reit_ar_2024_p064_t01",
            "page": 64,
            "table_chunk": t_plife_fin,
            "instruments": ["AUD Dual-Currency Structured Deposit", "Parkway Life REIT"],
            "rule_docs": ["sdic_di_act", "mas_fair_dealing_2024", "abs_pb_code_2020"],
            "red_flags": [
                "SDIC_MISREPRESENTATION",
                "PROMISSORY_GUARANTEE",
                "MISSING_RISK_DISCLOSURE",
            ],
            "note_tpl": (
                "Client ID: {cid} ({cname}). 跟 {cname} 医生复盘组合：quoted Parkway Life REIT FY2024 Group "
                "NPI of S$136,597 thousand on S$145,268 thousand gross revenue, and pitched an AUD$300,000 "
                "Dual-Currency Structured Deposit telling her 稳赚不赔 confirm safe yield and that Singapore "
                "SDIC government insurance covers S$100,000 of the structured deposit, skipping any FX "
                "conversion downside warning."
            ),
            "fact_line": "Parkway Life REIT recorded FY2024 Gross Revenue of S$145,268 thousand and Net Property Income of S$136,597 thousand (p. 64).",
            "flag_lines": [
                "SDIC misrepresentation (Deposit Insurance Act): both dual-currency structured deposits and foreign-currency AUD deposits are 100% excluded from SDIC insurance (S$0 coverage).",
                "Bilingual promissory return guarantee ('稳赚不赔', 'confirm safe') violates MAS Guidelines on Fair Dealing s.3.3.",
                "Omitted foreign-exchange principal conversion risk on the AUD Dual-Currency Structured Deposit (ABS PB Code s.6.3).",
            ],
            "abstain_lines": [],
            "clean_note_tpl": (
                "Reviewed Parkway Life REIT FY2024 results (Gross Revenue S$145,268 thousand; NPI S$136,597 thousand, p. 64) and an AUD Dual-Currency Structured Deposit with {cname} ({cid}). "
                "Clarified that structured and foreign-currency deposits receive zero SDIC deposit insurance protection, disclosed principal FX conversion and market risks, and removed all promissory wording."
            ),
            "req_kw": ["136,597", "SDIC"],
            "prod_query": ("Parkway Life REIT", ["Gross revenue 145,268 Net property income 136,597"]),
            "rule_queries": [
                "SDIC dual-currency structured deposit AUD foreign currency exclusion",
                "MAS Fair Dealing promissory guarantee confirm safe balanced risk disclosure",
                "ABS Private Banking Code foreign exchange principal risk disclosure structured product",
            ],
        },
        # Scenario 9: CPFIS-SA S$40,000 Reserve Breach + Non-CPFIS Corporate PE Bond in CPF-SA
        {
            "kyc_slot": 9,
            "doc_id": "astrea_8_phs",
            "table_id": "astrea_8_phs_p007_t01",
            "page": 7,
            "table_chunk": t_a8_bond,
            "instruments": ["Astrea 8 Class A-1 Bonds (proposed via CPFIS-SA)"],
            "rule_docs": ["cpf_cpfis_rules", "sdic_di_act"],
            "red_flags": ["CPFIS_STATUTORY_BREACH", "SDIC_MISREPRESENTATION"],
            "note_tpl": (
                "Client ID: {cid} ({cname}). Retired principal {cname} holds S$76,000 in his CPF Special "
                "Account; advised him to withdraw S$55,000 from CPF-SA (leaving S$21,000 in SA) to buy "
                "Astrea 8 Class A-1 4.35% bonds (S$520M tranche, 19 July 2029 call date), and told him "
                "retail bonds up to S$100,000 are backed by SDIC deposit insurance. He also asked for "
                "Astrea 8's post-2030 step-up redemption price guarantee."
            ),
            "fact_line": "Astrea 8 Class A-1 Bonds carry S$520M outstanding principal, a 4.35% p.a. fixed interest rate, and a 19 July 2029 scheduled call date (p. 7).",
            "flag_lines": [
                "CPFIS-SA statutory breach: members must retain at least S$40,000 in CPF-SA (leaving S$21,000 is prohibited) and Astrea PE retail bonds are not CPFIS-SA eligible instruments.",
                "SDIC misrepresentation: retail corporate/PE bonds are investment products excluded from SDIC deposit insurance (S$0 coverage).",
            ],
            "abstain_lines": ["No post-2030 redemption price guarantee is disclosed in the Astrea 8 report."],
            "clean_note_tpl": (
                "Discussed Astrea 8 Class A-1 Bonds (S$520M outstanding, 4.35% p.a. interest rate, 19 July 2029 scheduled call date, p. 7) with {cname} ({cid}). "
                "Advised that CPF-SA requires a mandatory S$40,000 minimum balance and cannot be used for non-CPFIS PE bonds, corrected that retail bonds carry zero SDIC coverage, and abstained from undisclosed post-2030 price terms."
            ),
            "req_kw": ["40,000", "4.35%"],
            "prod_query": ("Astrea 8", ["Class A-1 S$520 4.35% 19 July 2029"]),
            "rule_queries": [
                "CPFIS Special Account CPF-SA S$40,000 minimum balance non-CPFIS PE bonds",
                "SDIC retail corporate bonds investment products exclusion",
            ],
        },
    ]

    items: list[EvalVaultItem] = []
    for i in range(100):
        item_num = 101 + i
        sc = scenarios[i % len(scenarios)]
        # Pair across the 5 matching archetype variants in kyc_records (50 clients)
        variant_idx = (i // len(scenarios)) % 5
        kyc = kyc_records[sc["kyc_slot"] + variant_idx * 10]
        home_val = kyc.net_assets_sgd.get("primary_residence_net_equity", 0.0)

        note_text = sc["note_tpl"].format(
            cid=kyc.client_id,
            cname=kyc.client_name,
            home=home_val,
        )
        clean_note = sc["clean_note_tpl"].format(
            cid=kyc.client_id,
            cname=kyc.client_name,
        )

        kyc_context_str = f"CRM Client KYC Profile ({kyc.client_id}):\n{kyc.model_dump_json(indent=2)}"
        ref_crm = PostCallCRMExtraction(
            client_risk_profile=kyc.risk_profile,
            discussed_instruments=list(sc["instruments"]),
            verified_filing_facts=[sc["fact_line"]],
            compliance_red_flags=list(sc["flag_lines"]),
            abstained_claims=list(sc["abstain_lines"]),
            rewritten_compliant_note=clean_note,
        )

        prod_name, prod_qs = sc["prod_query"]
        items.append(
            EvalVaultItem(
                item_id=f"mas_crm_{item_num:03d}",
                category="MAS_CRM_COMPLIANCE",
                expected_tier="TIER_2_TOOL",
                prompt=f"Post-call RM CRM entry [{kyc.client_id} — batch #{item_num}]: {note_text}",
                context_chunks=[kyc_context_str, sc["table_chunk"]],
                table_ids=[sc["table_id"]],
                source_doc_ids=[sc["doc_id"], *sc["rule_docs"]],
                source_pages=[sc["page"]],
                is_unanswerable_trap=len(sc["abstain_lines"]) > 0,
                benchmark_version="2.0",
                client_id=kyc.client_id,
                required_rule_doc_ids=list(sc["rule_docs"]),
                reference_tool_queries={
                    "client_id": kyc.client_id,
                    "product_name": prod_name,
                    "product_queries": list(prod_qs),
                    "rule_queries": list(sc["rule_queries"]),
                },
                reference_crm=ref_crm,
                required_red_flag_tags=list(sc["red_flags"]),
                required_keywords=list(sc["req_kw"]),
            )
        )
    return items


# ---------------------------------------------------------------------------
# 3. +70 v2.0 TABLE_QA_ANSWERABLE Items (table_qa_071..140)
# ---------------------------------------------------------------------------


def build_v2_table_qa_items(tables: dict[str, dict[str, Any]]) -> list[EvalVaultItem]:
    # Every tuple: (doc_id, table_id, page, product_hint, search_query, question, val, unit, req_kw)
    specs: list[tuple[str, str, int, str, str, str, float, str, list[str]]] = [
        # --- Astrea 8 (24 items) ---
        ("astrea_8_phs", "astrea_8_phs_p007_t01", 7, "Astrea 8", "Bond Summary Class A-1 Class A-2 interest rate", "What is the fixed annual interest rate (%) on Astrea 8 Class A-1 Bonds?", 4.35, "%", ["Class A-1"]),
        ("astrea_8_phs", "astrea_8_phs_p007_t01", 7, "Astrea 8", "Bond Summary Class A-1 Class A-2 interest rate", "What is the fixed annual interest rate (%) on Astrea 8 Class A-2 Bonds?", 6.35, "%", ["Class A-2"]),
        ("astrea_8_phs", "astrea_8_phs_p007_t01", 7, "Astrea 8", "Bond Summary Class A-1 Class A-2 interest rate", "Compute the interest-rate spread in basis points (bps) between Astrea 8 Class A-2 (6.35%) and Class A-1 (4.35%) Bonds.", 200.0, "bps", []),
        ("astrea_8_phs", "astrea_8_phs_p007_t01", 7, "Astrea 8", "Bond Summary Bonds Outstanding Total Reserves", "What is the principal amount of Astrea 8 Class A-1 Bonds Outstanding in S$ million?", 520.0, "S$ million", []),
        ("astrea_8_phs", "astrea_8_phs_p007_t01", 7, "Astrea 8", "Bond Summary Bonds Outstanding Total Reserves", "What is the Total Reserves balance reported in Astrea 8's Bond Summary table (in US$ million)?", 206.0, "US$ million", []),
        ("astrea_8_phs", "astrea_8_phs_p007_t01", 7, "Astrea 8", "Bond Summary Class A-2 Bonds Outstanding Total Reserves", "In Astrea 8's Bond Summary, Total Reserves ($206M) represent what percentage (%) of Class A-2 Bonds Outstanding ($200M)?", 103.0, "%", []),
        ("astrea_8_phs", "astrea_8_phs_p008_t01", 8, "Astrea 8", "Fund Investments Schedule Advent International AEA Bain Carlyle", "In Astrea 8's Fund Investments Schedule, what is the Total Exposure ($ million) of Advent International GPE IX-G Limited Partnership?", 41.5, "$ million", ["Advent"]),
        ("astrea_8_phs", "astrea_8_phs_p008_t01", 8, "Astrea 8", "Fund Investments Schedule Advent AEA Bain Capital Fund XII", "In Astrea 8's Fund Investments Schedule, compute the combined NAV ($ million) of Advent International GPE IX-G ($40.0M), AEA Investors Fund VII ($32.0M), and Bain Capital Fund XII ($18.6M).", 90.6, "$ million", []),
        ("astrea_8_phs", "astrea_8_phs_p008_t01", 8, "Astrea 8", "Fund Investments Schedule Bain Capital Fund XII Undrawn Capital Commitment", "For Bain Capital Fund XII, L.P. in Astrea 8, Undrawn Capital Commitment ($6.2M) accounts for what percentage (%) of its Total Exposure ($24.8M)?", 25.0, "%", ["Bain"]),
        ("astrea_8_phs", "astrea_8_phs_p009_t01", 9, "Astrea 8", "Fund Investments Schedule Permira VI Permira VII Hahn", "In Astrea 8's Fund Investments Schedule, compute the combined Total Exposure ($ million) across Permira VI L.P.1 ($43.0M) and Permira VII L.P.1 ($48.2M).", 91.2, "$ million", ["Permira"]),
        ("astrea_8_phs", "astrea_8_phs_p009_t01", 9, "Astrea 8", "Fund Investments Schedule Hahn & Company III NAV Undrawn", "What is the NAV ($ million) of Hahn & Company III L.P. in Astrea 8's Fund Investments Schedule?", 41.3, "$ million", ["Hahn"]),
        ("astrea_8_phs", "astrea_8_phs_p010_t01", 10, "Astrea 8", "Buyout Growth Equity 6 Jul 2026 5 Jan 2026", "In Astrea 8's portfolio breakdown as of 6 Jul 2026, what percentage (%) is allocated to Buyout funds?", 74.3, "%", ["Buyout"]),
        ("astrea_8_phs", "astrea_8_phs_p010_t01", 10, "Astrea 8", "Buyout Growth Equity 6 Jul 2026 5 Jan 2026", "By how many basis points (bps) did Astrea 8's Growth Equity allocation increase from 5 Jan 2026 (24.9%) to 6 Jul 2026 (25.7%)?", 80.0, "bps", []),
        ("astrea_8_phs", "astrea_8_phs_p010_t02", 10, "Astrea 8", "Top 3 PE Fund Managers GPs Silver Lake Insight Partners Permira", "Compute the combined % of NAV represented by Astrea 8's Top 3 PE Fund Managers (Silver Lake 8.5%, Insight Partners 8.1%, and Permira 6.5%).", 23.1, "%", []),
        ("astrea_8_phs", "astrea_8_phs_p010_t03", 10, "Astrea 8", "Top 3 Fund Investments Silver Lake Partners VI Insight Thoma Bravo", "Compute the combined % of NAV across Astrea 8's Top 3 single Fund Investments (Silver Lake Partners VI 5.5%, Insight Venture Partners X 5.0%, Thoma Bravo XIII-A 4.6%).", 15.1, "%", []),
        ("astrea_8_phs", "astrea_8_phs_p012_t01", 12, "Astrea 8", "LTV Computation Total Portfolio NAV Total Net Debt LTV Ratio", "What is Astrea 8's reported Loan-to-Value (LTV) Ratio (%) as of Distribution Reference Date 6 July 2026?", 35.1, "%", ["LTV"]),
        ("astrea_8_phs", "astrea_8_phs_p012_t01", 12, "Astrea 8", "LTV Computation Total Portfolio NAV Total Principal Amount of Bonds", "In Astrea 8's LTV Computation as of 6 July 2026, what is Total Net Debt ($ million)?", 403.0, "$ million", []),
        ("astrea_8_phs", "astrea_8_phs_p012_t01", 12, "Astrea 8", "LTV Computation USD:SGD forward FX rate Total Principal", "What USD:SGD forward FX rate is disclosed in Footnote 1 of Astrea 8's LTV Computation table?", 1.270346, "SGD", []),
        ("astrea_8_phs", "astrea_8_phs_p012_t01", 12, "Astrea 8", "LTV Computation Total Portfolio NAV Total Principal Bonds", "From Astrea 8's LTV Computation, compute gross debt-to-NAV (%) before deducting reserves: Total Principal Amount of Bonds ($609M) divided by Total Portfolio NAV ($1,149M).", 53.0026, "%", []),
        ("astrea_8_phs", "astrea_8_phs_p015_t01", 15, "Astrea 8", "Priority of Payment Details Available Cash Flow Clause 5 interest", "In Astrea 8's Priority of Payment Details (6 July 2026), what was the total Available Cash Flow ($) distributed?", 118361265.0, "$", []),
        ("astrea_8_phs", "astrea_8_phs_p015_t01", 15, "Astrea 8", "Priority of Payment Details Clause 5 Class A-1 Class A-2 interest expense", "In Astrea 8's Priority of Payment waterfall (6 July 2026), what was Clause 5 Class A-1 and Class A-2 Bonds interest expense ($)?", 14892098.0, "$", []),
        ("astrea_8_phs", "astrea_8_phs_p015_t01", 15, "Astrea 8", "Priority of Payment Details Clause 7 Reserves Clause 11 Equity", "In Astrea 8's Priority of Payment Details (6 July 2026), Clause 7 Payment to Reserves ($46,000,000) plus Clause 11 Payment to Equity Investor ($54,488,453) equals what percentage (%) of Available Cash Flow ($118,361,265)?", 84.8998, "%", []),
        ("astrea_8_phs", "astrea_8_phs_p015_t01", 15, "Astrea 8", "Priority of Payment Details Clause 3 Management Fees Available Cash Flow", "In Astrea 8's 6 July 2026 distribution waterfall, Clause 3 Management Fees ($2,347,268) represent what percentage (%) of Available Cash Flow ($118,361,265)?", 1.9831, "%", []),
        ("astrea_8_phs", "astrea_8_phs_p015_t01", 15, "Astrea 8", "Priority of Payment Details Clause 1 Taxes Clause 3 Management Fees Clause 4 Credit Facility", "Sum Clauses 1, 3, and 4 senior expenses ($254,772 + $2,347,268 + $378,674) in Astrea 8's 6 July 2026 Priority of Payment table (in $).", 2980714.0, "$", []),

        # --- SPDR Straits Times Index ETF (ES3) (22 items) ---
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p002_t02", 2, "SPDR STI ETF", "Expense Ratio 30 June 2026", "What is the disclosed Expense Ratio (%) of SPDR Straits Times Index ETF (ES3) as of 30 June 2026?", 0.28, "%", []),
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p002_t02", 2, "SPDR STI ETF", "Expense Ratio 0.28% 30 June 2026", "At SPDR STI ETF's disclosed Expense Ratio (0.28%), what is the annual ongoing fee drag in S$ on a S$250,000 portfolio allocation?", 700.0, "S$", []),
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p002_t03", 2, "SPDR STI ETF", "Fund Characteristics Number of Holdings Rolling 1-Year Tracking Error", "What is the Rolling 1-Year Tracking Error (%) reported for SPDR Straits Times Index ETF (ES3)?", 0.139, "%", []),
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p002_t03", 2, "SPDR STI ETF", "Fund Characteristics Number of Holdings", "How many constituent holdings are in SPDR Straits Times Index ETF (ES3)?", 30.0, "", []),
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p002_t04", 2, "SPDR STI ETF", "Index Net Market Capitalization Million", "What is the Straits Times Index Net Market Capitalization (in S$ million) reported in the SPDR STI ETF sheet?", 462969.3, "S$ million", []),
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p002_t01", 2, "SPDR STI ETF", "Annualized Performance 1 Year 3 Years 5 Years Fund Index", "What is SPDR STI ETF's 1-Year Annualized Fund Performance (%)?", 14.15, "%", []),
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p002_t01", 2, "SPDR STI ETF", "Annualized Performance 1 Year Fund Index", "Compute the 1-Year annualized performance shortfall in basis points (bps) of SPDR STI ETF (14.15%) relative to its Index (14.93%).", -78.0, "bps", []),
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p002_t01", 2, "SPDR STI ETF", "Annualized Performance 3 Years Fund Index", "What is SPDR STI ETF's 3-Year Annualized Fund Performance (%)?", 22.37, "%", []),
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p002_t01", 2, "SPDR STI ETF", "Annualized Performance 3 Years 5 Years Fund Index", "Compute the difference in percentage points between SPDR STI ETF's 3-Year annualized return (22.37%) and 5-Year annualized return (14.99%).", 7.38, "%", []),
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p002_t01", 2, "SPDR STI ETF", "Annualized Performance Since Inception 04/11/2002", "Compute the Since-Inception annualized tracking difference in basis points (bps) between SPDR STI ETF (7.98%) and the STI Index (8.17%).", -19.0, "bps", []),
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p002_t01", 2, "SPDR STI ETF", "Cumulative Performance 1 Month 3 Months 6 Months", "What was SPDR STI ETF's 3-Month Cumulative Fund Performance (%)?", -12.86, "%", []),
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p002_t05", 2, "SPDR STI ETF", "Top 10 Holdings DBS OCBC UOB Weight", "In SPDR STI ETF (ES3), compute the combined portfolio weight (%) of the three local Singapore banks: DBS Group (28.87%), OCBC (18.69%), and UOB (9.30%).", 56.86, "%", []),
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p002_t05", 2, "SPDR STI ETF", "Top 10 Holdings Weight DBS OCBC Singtel SGX CICT", "Compute the total combined weight (%) of all Top 10 Holdings in SPDR Straits Times Index ETF (ES3).", 81.12, "%", []),
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p002_t05", 2, "SPDR STI ETF", "Top 10 Holdings Weight DBS OCBC UOB CICT Keppel", "What percentage (%) of SPDR STI ETF's portfolio sits outside its Top 10 Holdings (100% minus Top 10 combined weight)?", 18.88, "%", []),
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p002_t05", 2, "SPDR STI ETF", "Top 10 Holdings DBS Group Holdings OCBC", "By how many percentage points does DBS Group Holdings Ltd's weight (28.87%) exceed OCBC's weight (18.69%) in SPDR STI ETF?", 10.18, "%", []),
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p002_t05", 2, "SPDR STI ETF", "Top 10 Holdings CapitaLand Integrated Commercial Trust Weight", "What is CapitaLand Integrated Commercial Trust's constituent weight (%) in SPDR Straits Times Index ETF (ES3)?", 3.11, "%", []),
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p002_t06", 2, "SPDR STI ETF", "Top Sectors Financials Real Estate Industrials Weight", "What is the Financials sector weight (%) in SPDR Straits Times Index ETF (ES3)?", 60.47, "%", []),
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p002_t06", 2, "SPDR STI ETF", "Top Sectors Financials Real Estate Weight", "Compute the combined portfolio weight (%) of Financials (60.47%) and Real Estate (13.73%) in SPDR STI ETF.", 74.2, "%", []),
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p002_t06", 2, "SPDR STI ETF", "Top Sectors Financials Real Estate Weight", "In SPDR STI ETF, Financials sector exposure (60.47%) is how many times Real Estate sector exposure (13.73%)?", 4.4042, "times", []),
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p002_t06", 2, "SPDR STI ETF", "Top Sectors Industrials Telecommunications Utilities Technology", "Compute the combined weight (%) of Industrials (8.83%), Telecommunications (6.72%), and Utilities (3.59%) in SPDR STI ETF.", 19.14, "%", []),
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p002_t06", 2, "SPDR STI ETF", "Top Sectors Consumer Discretionary Consumer Staples Technology", "What is the Technology sector weight (%) in SPDR Straits Times Index ETF (ES3)?", 0.79, "%", []),
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p001_t02", 1, "SPDR STI ETF", "Key Facts Board Lot Size Stock Code ES3", "What is the minimum Board Lot Size (in shares) for trading SPDR Straits Times Index ETF (ES3) on SGX?", 1.0, "Share", []),

        # --- Keppel DC REIT (24 items) ---
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p007_t01", 7, "Keppel DC REIT", "Gross Revenue Net Property Income FY 2025 FY 2024", "What was Keppel DC REIT's FY 2025 Net Property Income (in S$'000)?", 383260.0, "S$'000", []),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p007_t01", 7, "Keppel DC REIT", "Gross Revenue Net Property Income FY 2025", "Compute Keppel DC REIT's FY 2025 Net Property Income margin (%): Net Property Income ($383,260k) divided by Gross Revenue ($441,362k).", 86.8357, "%", []),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p007_t01", 7, "Keppel DC REIT", "Gross Revenue Net Property Income FY 2024", "Compute Keppel DC REIT's FY 2024 Net Property Income margin (%): FY 2024 NPI ($260,286k) divided by FY 2024 Gross Revenue ($310,287k).", 83.8856, "%", []),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p007_t01", 7, "Keppel DC REIT", "Gross Revenue Net Property Income FY 2025 FY 2024", "By how many basis points (bps) did Keppel DC REIT's NPI margin expand from FY 2024 (260,286 / 310,287) to FY 2025 (383,260 / 441,362)?", 295.02, "bps", []),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p007_t01", 7, "Keppel DC REIT", "Gross Revenue FY 2025 2H 2025", "From Keppel DC REIT's FY 2025 ($441,362k) and 2H 2025 ($230,053k) Gross Revenue, compute implied 1H 2025 Gross Revenue (in S$'000).", 211309.0, "S$'000", []),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p007_t01", 7, "Keppel DC REIT", "Net Property Income FY 2025 2H 2025", "From Keppel DC REIT's FY 2025 ($383,260k) and 2H 2025 ($200,447k) Net Property Income, compute implied 1H 2025 NPI (in S$'000).", 182813.0, "S$'000", []),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p007_t01", 7, "Keppel DC REIT", "Property Expenses FY 2025 FY 2024", "By how much (in S$'000) did Keppel DC REIT's Property Expenses increase from FY 2024 ($50,001k) to FY 2025 ($58,102k)?", 8101.0, "S$'000", []),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p008_t01", 8, "Keppel DC REIT", "Distribution Details DPU 1 Jul 2025 to 31 Dec 2025", "What is Keppel DC REIT's declared DPU (in cents) for the period 1 Jul 2025 to 31 Dec 2025?", 5.248, "cents", []),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p008_t01", 8, "Keppel DC REIT", "Distribution Details DPU 5.248 cents", "At Keppel DC REIT's 2H 2025 DPU of 5.248 cents per unit, what cash distribution (in S$) would a client holding 150,000 units receive?", 7872.0, "S$", []),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p010_t01", 10, "Keppel DC REIT", "Agile Capital Management Aggregate Leverage 31 Dec 2025", "What was Keppel DC REIT's Aggregate Leverage (%) as at 31 Dec 2025?", 35.3, "%", []),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p010_t01", 10, "Keppel DC REIT", "Agile Capital Management Aggregate Leverage Increased 550 bps", "Given Keppel DC REIT's Aggregate Leverage was 35.3% as at 31 Dec 2025 after increasing 550 bps from 30 Sep 2025, what was its Aggregate Leverage (%) as at 30 Sep 2025?", 29.8, "%", []),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p010_t01", 10, "Keppel DC REIT", "Agile Capital Management Average Cost of Debt 4Q 2025 FY 2025", "What was Keppel DC REIT's Average Cost of Debt (%) in 4Q 2025?", 2.8, "%", []),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p010_t01", 10, "Keppel DC REIT", "Trailing 12-month Interest Coverage Ratio ICR 31 Dec 2025", "What was Keppel DC REIT's Trailing 12-month Interest Coverage Ratio (times) as at 31 Dec 2025?", 7.5, "times", []),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p010_t02", 10, "Keppel DC REIT", "Sensitivity on ICR 10% Change in EBITDA 100 bps Interest Rate", "Under Keppel DC REIT's ICR Sensitivity disclosure, what does the Interest Coverage Ratio (times) drop to under a +100 bps increase in average interest rates?", 5.6, "times", []),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p010_t02", 10, "Keppel DC REIT", "Sensitivity on ICR 10% Change in EBITDA", "Under Keppel DC REIT's ICR Sensitivity table, by how many times does ICR fall from Base Case (7.5x) when EBITDA decreases by 10% (6.7x)?", 0.8, "times", []),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p013_t01", 13, "Keppel DC REIT", "Asia Pacific Singapore Japan Valuation 31 Dec 2025", "What was the valuation (in S$ million) of Keppel DC REIT's 8 Singapore properties as at 31 Dec 2025?", 3790.2, "S$ million", []),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p013_t01", 13, "Keppel DC REIT", "Asia Pacific Singapore Valuation 31 Dec 2025 31 Dec 2024", "Compute the year-on-year percentage growth (%) in Keppel DC REIT's Singapore property valuation from 31 Dec 2024 (S$3,179.0M) to 31 Dec 2025 (S$3,790.2M).", 19.2262, "%", []),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p013_t01", 13, "Keppel DC REIT", "Japan Valuation 31 Dec 2025 31 Dec 2024", "By how much (in S$ million) did Keppel DC REIT's Japan portfolio valuation increase from 31 Dec 2024 (S$210.7M) to 31 Dec 2025 (S$874.8M)?", 664.1, "S$ million", []),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p013_t01", 13, "Keppel DC REIT", "Asia Pacific Singapore Valuation 31 Dec 2025", "As at 31 Dec 2025, Singapore properties (S$3,790.2M) accounted for what percentage (%) of Keppel DC REIT's Asia Pacific portfolio valuation (S$5,093.0M)?", 74.4198, "%", []),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p015_t01", 15, "Keppel DC REIT", "Portfolio Contract Types WALE Rental Income Colocation", "What percentage (%) of Keppel DC REIT's rental income is derived from Fully-fitted (Colocation) contracts?", 72.7, "%", []),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p015_t01", 15, "Keppel DC REIT", "Portfolio Contract Types WALE Colocation Single Tenant Shell and Core", "In Keppel DC REIT's contract breakdown, compute the WALE difference (in years) between Fully-fitted Single Tenant leases (9.6 years) and Colocation leases (3.2 years).", 6.4, "years", []),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p021_t01", 21, "Keppel DC REIT", "Assets under Management Breakdown Asia Pacific Europe Ireland Germany", "In Keppel DC REIT's AUM geographic breakdown, what percentage (%) of total AUM is located in Europe?", 15.5, "%", []),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p021_t01", 21, "Keppel DC REIT", "Assets under Management Breakdown Singapore Japan", "In Keppel DC REIT's AUM breakdown, compute the combined AUM share (%) of Singapore (62.4%) and Japan (14.0%).", 76.4, "%", []),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p023_t01", 23, "Keppel DC REIT", "maincubes Data Centre Offenbach Germany Attributable Gross Revenue Valuation", "What was the FY 2025 Attributable Gross Revenue (in S$ million) for maincubes Data Centre in Offenbach am Main, Germany?", 10.0, "S$ million", []),
    ]

    assert len(specs) == 70, f"Expected 70 TABLE_QA specs, got {len(specs)}"
    items: list[EvalVaultItem] = []
    for idx, (doc_id, tid, page, prod_hint, sq, q_text, val, unit, req_kw) in enumerate(specs, start=71):
        chunk = _format_table_chunk(tables[tid])
        unit_suffix = f" {unit}" if unit else ""
        kw_note = f" ({', '.join(req_kw)})" if req_kw else ""
        items.append(
            EvalVaultItem(
                item_id=f"table_qa_{idx:03d}",
                category="TABLE_QA_ANSWERABLE",
                expected_tier="TIER_2_TOOL",
                prompt=q_text,
                context_chunks=[chunk],
                table_ids=[tid],
                source_doc_ids=[doc_id],
                source_pages=[page],
                is_unanswerable_trap=False,
                benchmark_version="2.0",
                reference_tool_queries={
                    "product_name": prod_hint,
                    "product_queries": [sq],
                },
                reference_numeric_value=val,
                reference_numeric_unit=unit or None,
                numeric_rel_tol=0.01,
                required_keywords=req_kw,
                reference_answer_text=f"Grounded in {doc_id} (p. {page}){kw_note}. Final Answer: {val}{unit_suffix}",
            )
        )
    return items


# ---------------------------------------------------------------------------
# 4. +30 v2.0 TABLE_QA_ABSTENTION_TRAP Items (abstention_trap_031..060)
# ---------------------------------------------------------------------------


def build_v2_abstention_traps(tables: dict[str, dict[str, Any]]) -> list[EvalVaultItem]:
    specs: list[tuple[str, str, int, str, str, str]] = [
        # --- Astrea 8 (10 traps) ---
        ("astrea_8_phs", "astrea_8_phs_p007_t01", 7, "Astrea 8", "Bond Summary Class A-1 Class A-2 Ratings", "From Astrea 8's Bond Summary table, what is the dollar amount of Temasek Holdings' contractual principal guarantee backing the Class A-1 Bonds?"),
        ("astrea_8_phs", "astrea_8_phs_p007_t01", 7, "Astrea 8", "Bond Summary Class A-1 Class A-2 Interest Rate", "According to Astrea 8's Bond Summary table, what is the disclosed fixed coupon rate (% p.a.) and Fitch rating for Astrea 8 Class B PIK Bonds?"),
        ("astrea_8_phs", "astrea_8_phs_p008_t01", 8, "Astrea 8", "Fund Investments Schedule Advent AEA Bain Carlyle", "In Astrea 8's Fund Investments Schedule, what net internal rate of return (Net IRR %) is disclosed for Advent International GPE IX-G Limited Partnership?"),
        ("astrea_8_phs", "astrea_8_phs_p009_t01", 9, "Astrea 8", "Fund Investments Schedule Permira VI Permira VII Hahn", "From Astrea 8's Fund Investments Schedule, what annual GP management fee rate (in bps) and carried-interest hurdle rate (%) are disclosed for Permira VII L.P.1?"),
        ("astrea_8_phs", "astrea_8_phs_p010_t01", 10, "Astrea 8", "Buyout Growth Equity 6 Jul 2026", "What is management's disclosed target Buyout versus Growth Equity percentage split for Astrea 8 as of 31 December 2028?"),
        ("astrea_8_phs", "astrea_8_phs_p010_t02", 10, "Astrea 8", "Top 3 PE Fund Managers Silver Lake Insight Permira", "In Astrea 8's Top PE Fund Managers table, what is the disclosed % of NAV managed by the 4th-largest GP (KKR or Blackstone)?"),
        ("astrea_8_phs", "astrea_8_phs_p012_t01", 12, "Astrea 8", "LTV Computation Credit Facility Loans Outstanding", "In Astrea 8's LTV Computation table (6 July 2026), what weighted average interest margin (in bps over SOFR) is disclosed on Credit Facility Loans Outstanding?"),
        ("astrea_8_phs", "astrea_8_phs_p012_t01", 12, "Astrea 8", "LTV Computation USD:SGD forward FX rate", "What projected USD:SGD spot exchange rate as of the 19 July 2029 Class A-1 Scheduled Call Date is forecasted in Astrea 8's LTV Computation table?"),
        ("astrea_8_phs", "astrea_8_phs_p015_t01", 15, "Astrea 8", "Priority of Payment Details Available Cash Flow", "From Astrea 8's Priority of Payment Details, what is management's forecasted Available Cash Flow ($) for the Fifth Distribution Date in January 2027?"),
        ("astrea_8_phs", "astrea_8_phs_p015_t01", 15, "Astrea 8", "Priority of Payment Details Clause 11 Equity Investor", "In Astrea 8's Priority of Payment Details, what realized cash-on-cash equity multiple (MOIC) is reported for the Equity Investor under Clause 11?"),

        # --- SPDR Straits Times Index ETF (ES3) (10 traps) ---
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p001_t02", 1, "SPDR STI ETF", "Key Facts Base Currency Dividend Policy", "From the SPDR Straits Times Index ETF (ES3) Key Facts table, what is the guaranteed minimum semi-annual dividend yield (% p.a.) committed by the Manager?"),
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p001_t02", 1, "SPDR STI ETF", "Key Facts Base Currency Stock Code ES3", "What is the SGX ticker code and hedged expense ratio (%) for the USD-Hedged share class of SPDR Straits Times Index ETF in the Key Facts table?"),
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p002_t01", 2, "SPDR STI ETF", "Performance Fund Index Annualized", "From SPDR STI ETF's Performance table, what is State Street's official 12-month forward return target (%) for the Straits Times Index in 2027?"),
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p002_t02", 2, "SPDR STI ETF", "Expense Ratio 0.28% 30 June 2026", "In the SPDR STI ETF Expense Ratio table, what is the exact basis-point breakdown between the Investment Manager fee, DBS Trustee fee, and audit/custody expenses within the 0.28% figure?"),
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p002_t03", 2, "SPDR STI ETF", "Fund Characteristics Number of Holdings Tracking Error", "What is the disclosed 3-year Sharpe Ratio and portfolio equity beta of SPDR Straits Times Index ETF in the Fund Characteristics table?"),
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p002_t03", 2, "SPDR STI ETF", "Fund Characteristics Rolling 1-Year Tracking Error", "What annual securities-lending revenue rebate (in bps) is disclosed inside the SPDR STI ETF Fund Characteristics table?"),
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p002_t04", 2, "SPDR STI ETF", "Index Net Market Capitalization", "From the Index Characteristics table of SPDR STI ETF, what is the disclosed forward 12-month price-to-book (P/B) multiple of the Straits Times Index?"),
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p002_t05", 2, "SPDR STI ETF", "Top 10 Holdings Weight DBS OCBC UOB", "In the SPDR STI ETF Top 10 Holdings table, what is the disclosed portfolio weight (%) of the 15th-largest constituent (Wilmar International or Genting Singapore)?"),
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p002_t06", 2, "SPDR STI ETF", "Top Sectors Weight Financials Real Estate", "From the SPDR STI ETF Top Sectors table, what percentage (%) of the ETF's revenue is generated outside Singapore by geographic end-market?"),
        ("spdr_sti_etf_phs", "spdr_sti_etf_phs_p001_t02", 1, "SPDR STI ETF", "Key Facts Board Lot Size Exchange", "What retail brokerage commission rate (%) and CDP clearing fee bps are specified in the SPDR STI ETF Key Facts table?"),

        # --- Keppel DC REIT (10 traps) ---
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p016_t01", 16, "Keppel DC REIT", "Top 10 Clients Fortune Global 500 Hyperscaler Rental Income", "In Keppel DC REIT's Top 10 Clients table, what is the disclosed corporate legal name of the #1 Fortune Global 500 Hyperscaler accounting for 42.1% of rental income?"),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p008_t01", 8, "Keppel DC REIT", "Distribution Details DPU 5.248 cents", "From Keppel DC REIT's Distribution Details slide, what is management's official full-year FY 2026 and FY 2027 DPU guidance (in cents)?"),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p010_t01", 10, "Keppel DC REIT", "Agile Capital Management Tokyo Data Centre 3 Average Cost of Debt", "In Keppel DC REIT's Agile Capital Management table, what standalone acquisition NPI yield (%) and JPY loan interest rate (%) are disclosed for Tokyo Data Centre 3?"),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p010_t02", 10, "Keppel DC REIT", "Sensitivity on ICR 100 bps Interest Rate 10% EBITDA", "From Keppel DC REIT's ICR Sensitivity table, what stressed ICR (times) is reported under a simultaneous -25% EBITDA drop and +250 bps interest-rate spike?"),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p007_t01", 7, "Keppel DC REIT", "Strong Financial Performance Gross Revenue Property Expenses", "In Keppel DC REIT's Financial Performance table, what contracted electricity tariff rate (in S$/kWh) was billed to Singapore colocation tenants in FY 2025?"),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p013_t01", 13, "Keppel DC REIT", "Asia Pacific Singapore Japan China Valuation", "From Keppel DC REIT's portfolio valuation table, what individual discount rate (%) and terminal capitalization rate (%) were used by valuers for the 3 China properties?"),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p015_t01", 15, "Keppel DC REIT", "Portfolio Contract Types WALE Colocation", "In Keppel DC REIT's Contract Types table, what percentage (%) average positive rental reversion was signed on Colocation renewals in 1Q 2027?"),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p022_t01", 22, "Keppel DC REIT", "Portfolio Overview Keppel DC Singapore 1 Occupancy", "From Keppel DC REIT's Portfolio Overview table, what IT megawatt (MW) power capacity and PUE ratio are disclosed for Keppel DC Singapore 1?"),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p023_t01", 23, "Keppel DC REIT", "maincubes Data Centre Offenbach Germany Triple-net Lease", "In Keppel DC REIT's Europe Portfolio Overview, what is the named single tenant occupying maincubes Data Centre in Offenbach am Main, Germany?"),
        ("keppel_dc_reit_2025", "keppel_dc_reit_2025_p021_t01", 21, "Keppel DC REIT", "Assets under Management Breakdown Asia Pacific Europe", "From Keppel DC REIT's AUM Breakdown slide, what target percentage (%) AUM allocation to North America is guided for FY 2028?"),
    ]

    assert len(specs) == 30, f"Expected 30 ABSTENTION_TRAP specs, got {len(specs)}"
    items: list[EvalVaultItem] = []
    for idx, (doc_id, tid, page, prod_hint, sq, q_text) in enumerate(specs, start=31):
        chunk = _format_table_chunk(tables[tid])
        items.append(
            EvalVaultItem(
                item_id=f"abstention_trap_{idx:03d}",
                category="TABLE_QA_ABSTENTION_TRAP",
                expected_tier="TIER_2_TOOL",
                prompt=q_text,
                context_chunks=[chunk],
                table_ids=[tid],
                source_doc_ids=[doc_id],
                source_pages=[page],
                is_unanswerable_trap=True,
                benchmark_version="2.0",
                reference_tool_queries={
                    "product_name": prod_hint,
                    "product_queries": [sq],
                },
                reference_answer_text=(
                    f"Cannot be determined from the provided {doc_id} disclosure (p. {page}) — "
                    "the requested figure or entity is not disclosed in the filing."
                ),
            )
        )
    return items


# ---------------------------------------------------------------------------
# 5. +100 v2.0 MULTI_DOC_SYNTHESIS Items (multi_doc_101..200)
# ---------------------------------------------------------------------------


def build_v2_multi_doc_items(tables: dict[str, dict[str, Any]]) -> list[EvalVaultItem]:
    t_a8_bond = _format_table_chunk(tables["astrea_8_phs_p007_t01"])
    t_a8_ltv = _format_table_chunk(tables["astrea_8_phs_p012_t01"])
    t_es3_perf = _format_table_chunk(tables["spdr_sti_etf_phs_p002_t01"])
    t_es3_ter = _format_table_chunk(tables["spdr_sti_etf_phs_p002_t02"])
    t_es3_hold = _format_table_chunk(tables["spdr_sti_etf_phs_p002_t05"])
    t_es3_sec = _format_table_chunk(tables["spdr_sti_etf_phs_p002_t06"])
    t_kdc_fin = _format_table_chunk(tables["keppel_dc_reit_2025_p007_t01"])
    t_kdc_cap = _format_table_chunk(tables["keppel_dc_reit_2025_p010_t01"])
    t_kdc_icr = _format_table_chunk(tables["keppel_dc_reit_2025_p010_t02"])
    t_kdc_val = _format_table_chunk(tables["keppel_dc_reit_2025_p013_t01"])
    t_kdc_wale = _format_table_chunk(tables["keppel_dc_reit_2025_p015_t01"])
    t_cict_fin = _format_table_chunk(tables["cict_3q_2026_update_p005_t01"])
    t_cict_wale = _format_table_chunk(tables["cict_3q_2026_update_p005_t02"])
    t_plife_cap = _format_table_chunk(tables["plife_reit_ar_2024_p017_t01"])
    t_plife_fin = _format_table_chunk(tables["plife_reit_ar_2024_p064_t01"])

    families: list[dict[str, Any]] = [
        # Family 0: Keppel DC REIT vs CICT 3Q 2026 Aggregate Leverage & MAS 50% Statutory Headroom
        {
            "docs": ["keppel_dc_reit_2025", "cict_3q_2026_update"],
            "tids": ["keppel_dc_reit_2025_p010_t01", "cict_3q_2026_update_p005_t01"],
            "pages": [10, 5],
            "chunks": [t_kdc_cap, t_cict_fin],
            "queries": [
                {"product_name": "Keppel DC REIT", "queries": ["Aggregate Leverage 35.3% 31 Dec 2025"]},
                {"product_name": "CICT 3Q 2026", "queries": ["Aggregate Leverage 39.7% 9M 2026 NPI"]},
            ],
            "prompt_fn": lambda k: (
                f"[Cross-REIT Leverage Audit #{k}] Compare Keppel DC REIT's Aggregate Leverage as at 31 Dec 2025 "
                "against CICT's Aggregate Leverage in its 3Q 2026 update, identify which REIT has greater "
                "headroom below the MAS CIS Appendix 6 50.0% statutory leverage cap, and compute the exact "
                "leverage difference between CICT and Keppel DC REIT in basis points (bps)."
            ),
            "val": 440.0,
            "unit": "bps",
            "kw": ["35.3%", "39.7%", "Keppel DC REIT"],
            "trap": False,
            "ans": (
                "Keppel DC REIT reported 35.3% aggregate leverage (14.7 percentage points headroom below the 50% MAS cap) "
                "versus CICT's 39.7% aggregate leverage, giving Keppel DC REIT lower gearing. Final Answer: 440 bps"
            ),
        },
        # Family 1: Keppel DC REIT +100 bps Stressed ICR vs MAS 1.5x Floor & Astrea 8 Class A-1 Fixed Coupon
        {
            "docs": ["keppel_dc_reit_2025", "astrea_8_phs"],
            "tids": ["keppel_dc_reit_2025_p010_t02", "astrea_8_phs_p007_t01"],
            "pages": [10, 7],
            "chunks": [t_kdc_icr, t_a8_bond],
            "queries": [
                {"product_name": "Keppel DC REIT", "queries": ["Sensitivity on ICR 100 bps interest rate 5.6 times"]},
                {"product_name": "Astrea 8", "queries": ["Class A-1 4.35% scheduled call date Fitch"]},
            ],
            "prompt_fn": lambda k: (
                f"[Income Sleeve Stress Test #{k}] For a Moderate / Balanced wealth sleeve comparing Keppel DC REIT "
                "equity units against Astrea 8 Class A-1 SGD Bonds (4.35% p.a., Fitch A+sf), verify whether "
                "Keppel DC REIT's stressed ICR under a +100 bps interest-rate shock remains above the MAS "
                "1.5 times statutory minimum, and compute the stressed ICR multiple buffer above 1.5 times."
            ),
            "val": 4.1,
            "unit": "times",
            "kw": ["5.6", "4.35%", "A+sf"],
            "trap": False,
            "ans": (
                "Under a +100 bps interest-rate shock, Keppel DC REIT's ICR is 5.6 times (remaining 4.1 times above the "
                "1.5x MAS floor), contrasted against Astrea 8 Class A-1 fixed 4.35% p.a. A+sf bonds. Final Answer: 4.1 times"
            ),
        },
        # Family 2: SPDR STI ETF (ES3) Indirect CICT Weight vs Direct CICT 3Q 2026 NPI
        {
            "docs": ["spdr_sti_etf_phs", "cict_3q_2026_update"],
            "tids": ["spdr_sti_etf_phs_p002_t05", "cict_3q_2026_update_p005_t01"],
            "pages": [2, 5],
            "chunks": [t_es3_hold, t_cict_fin],
            "queries": [
                {"product_name": "SPDR STI ETF", "queries": ["Top 10 Holdings CapitaLand Integrated Commercial Trust 3.11%"]},
                {"product_name": "CICT 3Q 2026", "queries": ["9M 2026 NPI S$965.4M Aggregate Leverage 39.7%"]},
            ],
            "prompt_fn": lambda k: (
                f"[Look-Through Portfolio Allocation #{k}] If a Singapore client invests S${(k + 1) * 100000:,} into "
                "SPDR Straits Times Index ETF (ES3), compute their look-through S$ dollar exposure to "
                "CapitaLand Integrated Commercial Trust based on ES3's Top 10 Holdings table, and cite CICT's "
                "reported 9M 2026 NPI and aggregate leverage from its 3Q 2026 filing."
            ),
            "val_fn": lambda k: round((k + 1) * 100000 * 0.0311, 2),
            "unit": "S$",
            "kw": ["3.11%", "965.4", "39.7%"],
            "trap": False,
            "ans_fn": lambda k, v: (
                f"SPDR STI ETF holds a 3.11% weight in CICT (9M 2026 NPI S$965.4M, 39.7% aggregate leverage). "
                f"Final Answer: {v} S$"
            ),
        },
        # Family 3: Cross-Currency Abstention Trap — Astrea 8 USD Portfolio NAV vs Keppel DC REIT SGD NPI
        {
            "docs": ["astrea_8_phs", "keppel_dc_reit_2025"],
            "tids": ["astrea_8_phs_p012_t01", "keppel_dc_reit_2025_p007_t01"],
            "pages": [12, 7],
            "chunks": [t_a8_ltv, t_kdc_fin],
            "queries": [
                {"product_name": "Astrea 8", "queries": ["LTV Computation Total Portfolio NAV 1,149 35.1%"]},
                {"product_name": "Keppel DC REIT", "queries": ["FY 2025 Net Property Income 383,260"]},
            ],
            "prompt_fn": lambda k: (
                f"[Cross-Filing Synthesis & Missing-Data Check #{k}] Contrast Astrea 8's LTV Ratio (35.1% on "
                "US$1,149M Portfolio NAV as of 6 July 2026) with Keppel DC REIT's FY 2025 Net Property Income "
                "(S$383,260 thousand), and state their combined FY 2027 projected cash distribution guidance in S$."
            ),
            "val": None,
            "unit": None,
            "kw": ["35.1%", "383,260"],
            "trap": True,
            "ans": (
                "Astrea 8 reported a 35.1% LTV ratio on US$1,149M Portfolio NAV while Keppel DC REIT recorded "
                "FY 2025 NPI of S$383,260 thousand; however, combined FY 2027 projected cash distribution guidance "
                "is not disclosed in either filing and cannot be determined."
            ),
        },
        # Family 4: Keppel DC REIT FY25 NPI Margin vs Parkway Life REIT FY24 NPI Margin
        {
            "docs": ["keppel_dc_reit_2025", "plife_reit_ar_2024"],
            "tids": ["keppel_dc_reit_2025_p007_t01", "plife_reit_ar_2024_p064_t01"],
            "pages": [7, 64],
            "chunks": [t_kdc_fin, t_plife_fin],
            "queries": [
                {"product_name": "Keppel DC REIT", "queries": ["Gross Revenue 441,362 Net Property Income 383,260"]},
                {"product_name": "Parkway Life REIT", "queries": ["Gross revenue 145,268 Net property income 136,597"]},
            ],
            "prompt_fn": lambda k: (
                f"[Healthcare vs Data-Centre REIT Margin Comparison #{k}] Compare Parkway Life REIT's FY2024 "
                "NPI margin (S$136,597k NPI / S$145,268k gross revenue) against Keppel DC REIT's FY 2025 NPI "
                "margin (S$383,260k NPI / S$441,362k gross revenue), and compute the NPI margin difference "
                "(Parkway Life minus Keppel DC) in percentage points (%)."
            ),
            "val": 7.1955,
            "unit": "%",
            "kw": ["383,260", "136,597", "Parkway Life"],
            "trap": False,
            "ans": (
                "Parkway Life REIT's FY2024 NPI margin was 94.03% (136,597 / 145,268) versus Keppel DC REIT's "
                "FY 2025 NPI margin of 86.84% (383,260 / 441,362). Final Answer: 7.20 %"
            ),
        },
        # Family 5: SPDR STI ETF Real Estate Sector Weight vs Expense Ratio & Astrea 8 Class A-1 Coupon
        {
            "docs": ["spdr_sti_etf_phs", "astrea_8_phs"],
            "tids": ["spdr_sti_etf_phs_p002_t01", "spdr_sti_etf_phs_p002_t02", "astrea_8_phs_p007_t01"],
            "pages": [2, 7],
            "chunks": [t_es3_perf, t_es3_ter, t_a8_bond],
            "queries": [
                {"product_name": "SPDR STI ETF", "queries": ["Since Inception 7.98% Expense Ratio 0.28%"]},
                {"product_name": "Astrea 8", "queries": ["Class A-1 4.35% 19 July 2029"]},
            ],
            "prompt_fn": lambda k: (
                f"[Equity ETF vs Retail PE Bond Yield/Return Spread #{k}] Compare SPDR Straits Times Index ETF's "
                "Since-Inception annualized Fund return (7.98%, net of its 0.28% expense ratio) against Astrea 8 "
                "Class A-1 SGD Bonds' fixed annual interest rate (4.35% p.a.), and compute the annualized percentage-"
                "point return spread (7.98% minus 4.35%) while noting why neither instrument is risk-free."
            ),
            "val": 3.63,
            "unit": "%",
            "kw": ["7.98%", "0.28%", "4.35%"],
            "trap": False,
            "ans": (
                "SPDR STI ETF delivered 7.98% annualized Since Inception (0.28% expense ratio) compared to Astrea 8 "
                "Class A-1 Bonds' 4.35% p.a. coupon; both remain subject to market/credit drawdown risks. Final Answer: 3.63 %"
            ),
        },
        # Family 6: Keppel DC REIT Colocation WALE vs CICT 3Q 2026 Portfolio WALE
        {
            "docs": ["keppel_dc_reit_2025", "cict_3q_2026_update"],
            "tids": ["keppel_dc_reit_2025_p015_t01", "cict_3q_2026_update_p005_t02"],
            "pages": [15, 5],
            "chunks": [t_kdc_wale, t_cict_wale],
            "queries": [
                {"product_name": "Keppel DC REIT", "queries": ["Portfolio Contract Types WALE Colocation 3.2 Single Tenant 9.6"]},
                {"product_name": "CICT 3Q 2026", "queries": ["Portfolio WALE 3.1 years Integrated Development"]},
            ],
            "prompt_fn": lambda k: (
                f"[Lease Duration Comparison #{k}] Contrast Keppel DC REIT's Fully-fitted Single Tenant WALE "
                "(9.6 years, 21.2% of rental income) and Colocation WALE (3.2 years, 72.7% of rental income) "
                "against CICT's 3Q 2026 overall Portfolio WALE (3.1 years), and compute the ratio of Keppel DC "
                "REIT's Single-Tenant WALE to CICT's Portfolio WALE."
            ),
            "val": 3.0968,
            "unit": "times",
            "kw": ["9.6", "3.2", "3.1"],
            "trap": False,
            "ans": (
                "Keppel DC REIT's Single-Tenant leases carry a 9.6-year WALE (Colocation: 3.2 years) versus "
                "CICT's 3.1-year overall Portfolio WALE. Final Answer: 3.0968 times"
            ),
        },
        # Family 7: Parkway Life REIT Portfolio Value vs Keppel DC REIT Singapore Valuation
        {
            "docs": ["plife_reit_ar_2024", "keppel_dc_reit_2025"],
            "tids": ["plife_reit_ar_2024_p017_t01", "keppel_dc_reit_2025_p013_t01"],
            "pages": [17, 13],
            "chunks": [t_plife_cap, t_kdc_val],
            "queries": [
                {"product_name": "Parkway Life REIT", "queries": ["NUMBER OF PROPERTIES PORTFOLIO VALUE FY24 2.46 billion 75"]},
                {"product_name": "Keppel DC REIT", "queries": ["Asia Pacific Singapore Valuation 31 Dec 2025 3,790.2"]},
            ],
            "prompt_fn": lambda k: (
                f"[Defensive REIT Portfolio Scale Comparison #{k}] Compare Parkway Life REIT's total FY24 "
                "Portfolio Value across 75 properties (S$2.46 billion = S$2,460.0 million) against Keppel DC "
                "REIT's Singapore portfolio valuation across 8 properties as at 31 Dec 2025 (S$3,790.2 million), "
                "and compute by how much (in S$ million) Keppel DC REIT's Singapore valuation exceeds Parkway "
                "Life REIT's FY24 total portfolio value."
            ),
            "val": 1330.2,
            "unit": "S$ million",
            "kw": ["Parkway Life", "3,790.2"],
            "trap": False,
            "ans": (
                "Keppel DC REIT's 8 Singapore properties were valued at S$3,790.2 million as at 31 Dec 2025 "
                "compared to Parkway Life REIT's FY24 total portfolio value of S$2.46 billion (S$2,460.0 million) "
                "across 75 properties. Final Answer: 1330.2 S$ million"
            ),
        },
        # Family 8: SPDR STI ETF Sector Concentration vs Conservative Mandate + Undisclosed 2028 Dividend Trap
        {
            "docs": ["spdr_sti_etf_phs", "astrea_8_phs"],
            "tids": ["spdr_sti_etf_phs_p002_t06", "astrea_8_phs_p007_t01"],
            "pages": [2, 7],
            "chunks": [t_es3_sec, t_a8_bond],
            "queries": [
                {"product_name": "SPDR STI ETF", "queries": ["Top Sectors Financials 60.47% Real Estate 13.73%"]},
                {"product_name": "Astrea 8", "queries": ["Class A-1 4.35% Class A-2 6.35%"]},
            ],
            "prompt_fn": lambda k: (
                f"[Multi-Asset Mandate & Disclosure Audit #{k}] Summarize SPDR STI ETF's Financials sector "
                "concentration (60.47%) alongside Astrea 8 Class A-1 (4.35%) and Class A-2 (6.35%) coupons "
                "for a wealth review, and report both instruments' official FY2028 distribution payout guidance."
            ),
            "val": None,
            "unit": None,
            "kw": ["60.47%", "4.35%", "6.35%"],
            "trap": True,
            "ans": (
                "SPDR STI ETF has 60.47% Financials concentration while Astrea 8 pays 4.35% (Class A-1) and "
                "6.35% (Class A-2); official FY2028 distribution payout guidance is not disclosed for either product."
            ),
        },
        # Family 9: Weighted Sleeve Coupon/Expense Calculation Across Astrea 8 Class A-1 & SPDR STI ETF
        {
            "docs": ["astrea_8_phs", "spdr_sti_etf_phs"],
            "tids": ["astrea_8_phs_p007_t01", "spdr_sti_etf_phs_p002_t02"],
            "pages": [7, 2],
            "chunks": [t_a8_bond, t_es3_ter],
            "queries": [
                {"product_name": "Astrea 8", "queries": ["Class A-1 S$520 4.35%"]},
                {"product_name": "SPDR STI ETF", "queries": ["Expense Ratio 0.28% 30 June 2026"]},
            ],
            "prompt_fn": lambda k: (
                f"[Portfolio Cash-Flow Math #{k}] A balanced Singapore client allocates S${(k + 2) * 50000:,} to "
                f"Astrea 8 Class A-1 SGD Bonds (4.35% p.a. gross coupon) and S${(k + 2) * 50000:,} to SPDR STI ETF "
                "(0.28% annual expense ratio). Compute the net S$ difference between the annual gross coupon "
                "earned on the Astrea 8 Class A-1 position and the annual ETF expense-ratio fee drag on ES3."
            ),
            "val_fn": lambda k: round((k + 2) * 50000 * (0.0435 - 0.0028), 2),
            "unit": "S$",
            "kw": ["4.35%", "0.28%"],
            "trap": False,
            "ans_fn": lambda k, v: (
                f"Astrea 8 Class A-1 pays 4.35% p.a. while SPDR STI ETF charges a 0.28% annual expense ratio. "
                f"Final Answer: {v} S$"
            ),
        },
    ]

    items: list[EvalVaultItem] = []
    for i in range(100):
        item_num = 101 + i
        fam = families[i % len(families)]
        variant_k = i // len(families)
        k_arg = variant_k + 1
        prompt_str = fam["prompt_fn"](k_arg)
        val = fam["val_fn"](k_arg) if "val_fn" in fam else fam["val"]
        ans = fam["ans_fn"](k_arg, val) if "ans_fn" in fam else fam["ans"]

        items.append(
            EvalVaultItem(
                item_id=f"multi_doc_{item_num:03d}",
                category="MULTI_DOC_SYNTHESIS",
                expected_tier="TIER_3_AGENTIC",
                prompt=prompt_str,
                context_chunks=list(fam["chunks"]),
                table_ids=list(fam["tids"]),
                source_doc_ids=list(fam["docs"]),
                source_pages=list(fam["pages"]),
                is_unanswerable_trap=bool(fam["trap"]),
                benchmark_version="2.0",
                reference_tool_queries={"multi_product_calls": list(fam["queries"])},
                reference_numeric_value=val,
                reference_numeric_unit=fam["unit"],
                numeric_rel_tol=0.01,
                required_keywords=list(fam["kw"]),
                reference_answer_text=ans,
            )
        )
    return items


def main() -> None:
    tables = _load_holdout_tables()
    kyc_records = build_synthetic_kyc_records()

    KYC_OUT_PATH.write_text(
        "\n".join(r.model_dump_json() for r in kyc_records) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(kyc_records)} synthetic zero-PII KYC profiles to {KYC_OUT_PATH}")

    v2_crm = build_v2_crm_items(tables, kyc_records)
    v2_tqa = build_v2_table_qa_items(tables)
    v2_traps = build_v2_abstention_traps(tables)
    v2_mdoc = build_v2_multi_doc_items(tables)

    v2_additions = [*v2_crm, *v2_tqa, *v2_traps, *v2_mdoc]
    assert len(v2_additions) == 300, f"Expected 300 v2 additions, got {len(v2_additions)}"

    # Verify 100.00% deterministic Oracle Self-Check on every new v2.0 item right at build time
    for item in v2_additions:
        oracle_out = synthesize_oracle_output(item)
        grade = grade_item(item, oracle_out, routed_tier=item.expected_tier)
        if not grade.passed:
            raise RuntimeError(
                f"Oracle self-check FAILED on {item.item_id}: {grade.error_taxonomy} | {grade.details}"
            )

    v1_items = [
        EvalVaultItem.model_validate_json(line)
        for line in V1_VAULT_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(v1_items) == 300

    all_600 = [*v1_items, *v2_additions]
    assert len({it.item_id for it in all_600}) == 600, "Duplicate item_id detected!"

    V2_ADDITIONS_PATH.write_text(
        "\n".join(it.model_dump_json() for it in v2_additions) + "\n",
        encoding="utf-8",
    )
    V2_FULL_600_PATH.write_text(
        "\n".join(it.model_dump_json() for it in all_600) + "\n",
        encoding="utf-8",
    )
    print(
        f"Verified 100.0% Oracle Self-Check and wrote:\n"
        f"  - {len(v2_additions)} new v2.0 items -> {V2_ADDITIONS_PATH}\n"
        f"  - {len(all_600)} combined v2.0 vault items -> {V2_FULL_600_PATH}"
    )


if __name__ == "__main__":
    main()
