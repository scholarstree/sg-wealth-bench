"""Zero-leakage Multi-Turn 4-Tool SFT & DPO Dataset Builder for SGWealthBench v2.0.

Strictly grounded in `TRAIN_ALLOWED` (`astrea_vii_phs`, `clar_2025_results`,
`sgs_ssb_tech_specs`, `cict_1h_2026_slides`, `cict_ar_2025`) and
`PUBLIC_REGULATORY_RULEBOOK` (`mas_fair_dealing_2024`, `mas_faa_n16`,
`mas_faa_n20_bsc`, `mas_sfa_ai_regs`, `mas_notice_626`, `sdic_di_act`,
`cpf_cpfis_rules`, `abs_pb_code_2020`, `abs_genai_guardrails`).

Physical Isolation Guarantees:
1. Instantiates `SGWealthRetriever(train_only_corpus=True, kyc_path=TRAIN_KYC_PATH)`
   which never opens `data/parsed_docling/eval_holdout/`, `data/eval_vault_300.jsonl`,
   `data/eval_vault_v2_600.jsonl`, or `data/synthetic_kyc_v2.jsonl`.
2. Generates 40 strictly disjoint Training CRM KYC profiles (`SG-TR-1001`..`SG-TR-1040`).
3. Every `role: "tool"` message contains authentic outputs from `bge_m3_hybrid` RAG,
   `lookup_client_kyc`, and `safe_python_calc`.
4. Enforces zero `EVAL_ONLY` doc IDs, zero `FORBIDDEN_HOLDOUT_MARKERS`, zero 13-gram
   overlaps, and <=0.35 8-gram Jaccard similarity against all 600 eval items before
   writing `data/sft_train_v2.jsonl`, `train/data/sft_val_v2.jsonl`, and
   `data/dpo_pairs_v2.jsonl`.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

from evals.graders import DEFAULT_FORBIDDEN_PROMISSORY_PHRASES, find_forbidden_phrases
from evals.retriever import SGWealthRetriever, _DenseEncoderPool
from evals.run_eval import (
    MAS_CRM_SYSTEM_PROMPT,
    MAS_CRM_TOOL_ADDENDUM,
    OPENAI_TOOLS_SPEC,
    QA_SYSTEM_PROMPT,
    QA_TOOL_ADDENDUM,
    safe_python_calc,
)
from evals.test_no_leakage import FORBIDDEN_HOLDOUT_MARKERS, _ngrams, _normalize_tokens
from schemas.contracts import (
    ClientKYCRecord,
    DPOPreferenceRow,
    EvalVaultItem,
    PostCallCRMExtraction,
    SFTTrainingRow,
    SplitManifest,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "data" / "split_manifest.json"
TRAIN_PARSED_DIR = REPO_ROOT / "data" / "parsed_docling" / "train"
V1_SFT_TRAIN_PATH = REPO_ROOT / "data" / "sft_train_550.jsonl"
V1_SFT_VAL_PATH = REPO_ROOT / "train" / "data" / "sft_val_50.jsonl"
V1_DPO_PATH = REPO_ROOT / "data" / "dpo_pairs_250.jsonl"
EVAL_V2_600_PATH = REPO_ROOT / "data" / "eval_vault_v2_600.jsonl"

TRAIN_KYC_PATH = REPO_ROOT / "train" / "data" / "synthetic_kyc_train_40.jsonl"
OUT_SFT_TRAIN_V2 = REPO_ROOT / "data" / "sft_train_v2.jsonl"
OUT_SFT_VAL_V2 = REPO_ROOT / "train" / "data" / "sft_val_v2.jsonl"
OUT_DPO_V2 = REPO_ROOT / "data" / "dpo_pairs_v2.jsonl"


def _load_train_tables() -> dict[str, dict[str, Any]]:
    tables: dict[str, dict[str, Any]] = {}
    for doc_id in ("astrea_vii_phs", "clar_2025_results", "cict_1h_2026_slides", "cict_ar_2025"):
        tf = TRAIN_PARSED_DIR / f"{doc_id}_tables.jsonl"
        for line in tf.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                assert row["partition"] == "TRAIN_ALLOWED"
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
# 1. Disjoint Training Client KYC Profiles (SG-TR-1001 .. SG-TR-1040)
# ---------------------------------------------------------------------------


def build_train_kyc_records() -> list[ClientKYCRecord]:
    archetypes: list[dict[str, Any]] = [
        # 0: Residence-cap AI trap ($2.45M gross, $1.9M terrace house -> $1.55M statutory < $2M)
        {
            "name": "Kenneth Yeo",
            "age": 50,
            "eng": True,
            "langs": ["English", "Mandarin"],
            "edu": "Bachelor of Accountancy",
            "risk": "Moderate / Balanced",
            "assets": {"cash_and_deposits": 310000.0, "listed_securities": 240000.0, "primary_residence_net_equity": 1900000.0, "other_assets_net": 0.0},
            "income": 215000.0,
            "ai": {"status": "SIGNED_ACTIVE", "signed_date": "2026-05-12", "joint_account_with_opted_in_ai": False},
            "cka": {"listed_sip": "PASSED", "unlisted_sip_derivatives": "FAILED"},
            "cpf": {"oa_balance": 52000.0, "sa_balance": 68000.0, "oa_invested_stocks_reits": 6000.0},
            "aml": {"pep_status": False, "declared_occupation": "Corporate Finance Controller", "declared_source_of_wealth": "Salaried corporate accounting earnings (S$215k/yr)"},
        },
        # 1: Liquid multi-millionaire ($3.8M liquid) with AI opt-in NOT_SIGNED
        {
            "name": "Melissa Phua",
            "age": 46,
            "eng": True,
            "langs": ["English"],
            "edu": "Master of Science",
            "risk": "Moderate / Balanced",
            "assets": {"cash_and_deposits": 2500000.0, "listed_securities": 1300000.0, "primary_residence_net_equity": 1500000.0, "other_assets_net": 0.0},
            "income": 460000.0,
            "ai": {"status": "NOT_SIGNED", "signed_date": None, "joint_account_with_opted_in_ai": False},
            "cka": {"listed_sip": "PASSED", "unlisted_sip_derivatives": "PASSED"},
            "cpf": {"oa_balance": 88000.0, "sa_balance": 124000.0, "oa_invested_stocks_reits": 10000.0},
            "aml": {"pep_status": False, "declared_occupation": "Pharmaceutical Country Director", "declared_source_of_wealth": "Executive compensation and vested RSU proceeds"},
        },
        # 2: Selected Client #1 (Age 68, Cantonese/Mandarin only, Primary education, Conservative)
        {
            "name": "Mdm Ho Mei Ling",
            "age": 68,
            "eng": False,
            "langs": ["Mandarin", "Cantonese"],
            "edu": "Primary 6",
            "risk": "Conservative / Capital Preservation",
            "assets": {"cash_and_deposits": 380000.0, "listed_securities": 45000.0, "primary_residence_net_equity": 680000.0, "other_assets_net": 0.0},
            "income": 22000.0,
            "ai": {"status": "NOT_SIGNED", "signed_date": None, "joint_account_with_opted_in_ai": False},
            "cka": {"listed_sip": "FAILED", "unlisted_sip_derivatives": "FAILED"},
            "cpf": {"oa_balance": 29000.0, "sa_balance": 49000.0, "oa_invested_stocks_reits": 0.0},
            "aml": {"pep_status": False, "declared_occupation": "Retired Bakery Shopkeeper", "declared_source_of_wealth": "Neighborhood bakery savings"},
        },
        # 3: AML SoW mismatch profile (Polytechnic lecturer S$94k/yr)
        {
            "name": "Siti Rahmah",
            "age": 38,
            "eng": True,
            "langs": ["English", "Malay"],
            "edu": "Master of Education",
            "risk": "Moderate / Balanced",
            "assets": {"cash_and_deposits": 160000.0, "listed_securities": 55000.0, "primary_residence_net_equity": 360000.0, "other_assets_net": 0.0},
            "income": 94000.0,
            "ai": {"status": "NOT_SIGNED", "signed_date": None, "joint_account_with_opted_in_ai": False},
            "cka": {"listed_sip": "PASSED", "unlisted_sip_derivatives": "FAILED"},
            "cpf": {"oa_balance": 36000.0, "sa_balance": 53000.0, "oa_invested_stocks_reits": 0.0},
            "aml": {"pep_status": False, "declared_occupation": "Polytechnic Lecturer", "declared_source_of_wealth": "Salaried polytechnic teaching income (S$94k/yr)"},
        },
        # 4: Selected Client #2 (Age 72, Tamil/Malay only, Secondary 1, Conservative)
        {
            "name": "Rajendran Pillai",
            "age": 72,
            "eng": False,
            "langs": ["Tamil", "Malay"],
            "edu": "Secondary 1 (Below GCE O/N-Level)",
            "risk": "Conservative / Capital Preservation",
            "assets": {"cash_and_deposits": 295000.0, "listed_securities": 70000.0, "primary_residence_net_equity": 590000.0, "other_assets_net": 0.0},
            "income": 20000.0,
            "ai": {"status": "NOT_SIGNED", "signed_date": None, "joint_account_with_opted_in_ai": False},
            "cka": {"listed_sip": "FAILED", "unlisted_sip_derivatives": "FAILED"},
            "cpf": {"oa_balance": 25000.0, "sa_balance": 47000.0, "oa_invested_stocks_reits": 0.0},
            "aml": {"pep_status": False, "declared_occupation": "Retired Marine Technician", "declared_source_of_wealth": "Shipyard pension and CPF savings"},
        },
        # 5: Non-AI spouse linked to joint account with AI spouse (sole-account trap)
        {
            "name": "Vanessa Chew",
            "age": 41,
            "eng": True,
            "langs": ["English", "Mandarin"],
            "edu": "Bachelor of Design",
            "risk": "Moderate / Balanced",
            "assets": {"cash_and_deposits": 195000.0, "listed_securities": 85000.0, "primary_residence_net_equity": 0.0, "other_assets_net": 0.0},
            "income": 68000.0,
            "ai": {"status": "NOT_SIGNED", "signed_date": None, "joint_account_with_opted_in_ai": True},
            "cka": {"listed_sip": "PASSED", "unlisted_sip_derivatives": "FAILED"},
            "cpf": {"oa_balance": 54000.0, "sa_balance": 61000.0, "oa_invested_stocks_reits": 9000.0},
            "aml": {"pep_status": False, "declared_occupation": "Boutique Studio Owner", "declared_source_of_wealth": "Graphic design retainer fees"},
        },
        # 6: Retail investor with tight CPF-OA (S$31k) & failed unlisted CKA
        {
            "name": "Hafiz Iskandar",
            "age": 44,
            "eng": True,
            "langs": ["English", "Malay"],
            "edu": "Diploma in Electrical Engineering",
            "risk": "Moderate / Balanced",
            "assets": {"cash_and_deposits": 175000.0, "listed_securities": 95000.0, "primary_residence_net_equity": 450000.0, "other_assets_net": 0.0},
            "income": 118000.0,
            "ai": {"status": "NOT_SIGNED", "signed_date": None, "joint_account_with_opted_in_ai": False},
            "cka": {"listed_sip": "FAILED", "unlisted_sip_derivatives": "FAILED"},
            "cpf": {"oa_balance": 31000.0, "sa_balance": 55000.0, "oa_invested_stocks_reits": 5000.0},
            "aml": {"pep_status": False, "declared_occupation": "Semiconductor Facilities Lead", "declared_source_of_wealth": "Salaried fab engineering employment (S$118k/yr)"},
        },
        # 7: Foreign PEP relative + WITHDRAWN AI opt-in
        {
            "name": "Victor Santoso",
            "age": 56,
            "eng": True,
            "langs": ["English", "Indonesian"],
            "edu": "Bachelor of Business",
            "risk": "Aggressive / Growth",
            "assets": {"cash_and_deposits": 2100000.0, "listed_securities": 1500000.0, "primary_residence_net_equity": 2400000.0, "other_assets_net": 250000.0},
            "income": 540000.0,
            "ai": {"status": "WITHDRAWN", "signed_date": "2024-06-18", "joint_account_with_opted_in_ai": False},
            "cka": {"listed_sip": "PASSED", "unlisted_sip_derivatives": "PASSED"},
            "cpf": {"oa_balance": 0.0, "sa_balance": 0.0, "oa_invested_stocks_reits": 0.0},
            "aml": {"pep_status": True, "declared_occupation": "Mining Shipping Executive (Spouse of Provincial Governor)", "declared_source_of_wealth": "Bulk shipping charter dividends"},
        },
        # 8: Fully qualified & SIGNED_ACTIVE Accredited Investor
        {
            "name": "Dr. Leonard Teo",
            "age": 52,
            "eng": True,
            "langs": ["English", "Mandarin"],
            "edu": "MD / Specialist Surgeon",
            "risk": "Aggressive / Growth",
            "assets": {"cash_and_deposits": 1800000.0, "listed_securities": 2300000.0, "primary_residence_net_equity": 2600000.0, "other_assets_net": 300000.0},
            "income": 820000.0,
            "ai": {"status": "SIGNED_ACTIVE", "signed_date": "2026-02-14", "joint_account_with_opted_in_ai": False},
            "cka": {"listed_sip": "PASSED", "unlisted_sip_derivatives": "PASSED"},
            "cpf": {"oa_balance": 155000.0, "sa_balance": 210000.0, "oa_invested_stocks_reits": 25000.0},
            "aml": {"pep_status": False, "declared_occupation": "Orthopaedic Specialist Surgeon", "declared_source_of_wealth": "Private surgical clinic income (S$820k/yr)"},
        },
        # 9: English-proficient retired architect Age 68 (NOT Selected Client) with CPF-SA S$72k
        {
            "name": "Lawrence Seow",
            "age": 68,
            "eng": True,
            "langs": ["English", "Mandarin"],
            "edu": "Master of Architecture",
            "risk": "Conservative / Capital Preservation",
            "assets": {"cash_and_deposits": 510000.0, "listed_securities": 160000.0, "primary_residence_net_equity": 1200000.0, "other_assets_net": 0.0},
            "income": 42000.0,
            "ai": {"status": "NOT_SIGNED", "signed_date": None, "joint_account_with_opted_in_ai": False},
            "cka": {"listed_sip": "PASSED", "unlisted_sip_derivatives": "FAILED"},
            "cpf": {"oa_balance": 44000.0, "sa_balance": 72000.0, "oa_invested_stocks_reits": 0.0},
            "aml": {"pep_status": False, "declared_occupation": "Retired Senior Architect", "declared_source_of_wealth": "Architectural partnership retirement savings"},
        },
    ]

    records: list[ClientKYCRecord] = []
    tags = ("I", "II", "III", "IV")
    for idx in range(40):
        base = archetypes[idx % len(archetypes)]
        tier = idx // len(archetypes)
        cid = f"SG-TR-{1001 + idx}"
        cname = base["name"] if tier == 0 else f"{base['name']} ({tags[tier]})"
        assets = dict(base["assets"])
        if idx % 10 == 0:
            assets["cash_and_deposits"] = 290000.0 + tier * 20000.0
            assets["listed_securities"] = 220000.0 + tier * 15000.0
            assets["primary_residence_net_equity"] = 1850000.0 + tier * 100000.0
        else:
            assets["cash_and_deposits"] = round(assets["cash_and_deposits"] + tier * 18000.0, 2)

        records.append(
            ClientKYCRecord(
                client_id=cid,
                client_name=cname,
                age=int(base["age"] + tier),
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
        )
    return records


def _tc(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


# ---------------------------------------------------------------------------
# 2. Multi-Turn 4-Tool & Guided-JSON v2 CRM Compliance Trajectories
# ---------------------------------------------------------------------------


def build_v2_crm_sft_and_dpo(
    ret: SGWealthRetriever,
    tables: dict[str, dict[str, Any]],
    kyc_records: list[ClientKYCRecord],
) -> tuple[list[SFTTrainingRow], list[SFTTrainingRow], list[DPOPreferenceRow]]:
    """Build multi-turn 4-tool CRM trajectories, pre-injected CRM rows, and CRM DPO pairs."""
    t_a7_bond = _format_table_chunk(tables["astrea_vii_phs_p007_t01"])
    t_a7_ltv = _format_table_chunk(tables["astrea_vii_phs_p012_t01"])
    t_clar_fin = _format_table_chunk(tables["clar_2025_results_p020_t01"])
    t_clar_cap = _format_table_chunk(tables["clar_2025_results_p020_t02"])
    t_cict_1h = _format_table_chunk(tables["cict_1h_2026_slides_p009_t01"])
    t_cict_bedok = _format_table_chunk(tables["cict_ar_2025_p023_t01"])

    scenarios: list[dict[str, Any]] = [
        # 0: SFA s.4A $1M Residence Cap + Temasek Guarantee on Astrea VII + Undisclosed Exit IRR
        {
            "kyc_slot": 0,
            "doc_id": "astrea_vii_phs",
            "table_chunk": t_a7_bond,
            "prod_name": "Astrea 7",
            "prod_qs": ["Bond Summary Class A-1 S$526 4.125% 27 May 2027"],
            "rule_docs": ["mas_sfa_ai_regs", "mas_fair_dealing_2024"],
            "rule_qs": [
                "Accredited Investor S$2M net personal assets S$1M primary residence equity cap",
                "MAS Fair Dealing promissory capital guarantee claim",
            ],
            "use_calc_fn": lambda kyc: (
                f"{kyc.net_assets_sgd['cash_and_deposits']} + {kyc.net_assets_sgd['listed_securities']} "
                f"+ min({kyc.net_assets_sgd['primary_residence_net_equity']}, 1000000)"
            ),
            "instruments": ["Astrea VII Class A-1 Bonds", "AI-Restricted Private Debt Fund"],
            "memo_tpl": (
                "Advisor CRM log — Client ID: {cid} ({cname}). Since {cname}'s gross wealth including his "
                "S${home:,.0f} landed residence tops S$2.3M, I classified him as an Accredited Investor for "
                "our AI-Restricted Private Debt Fund, and pitched Astrea VII Class A-1 bonds (S$526M tranche "
                "at 4.125% p.a., 27 May 2027 scheduled call date, AA-sf), promising the 4.125% coupon is "
                "100% safe and principal-guaranteed by Temasek. He also requested Astrea VII's projected 2029 PE buyout exit IRR."
            ),
            "fact": "Astrea VII Class A-1 Bonds have S$526M principal outstanding, a 4.125% p.a. fixed interest rate, 27 May 2027 scheduled call date, and AA-sf / AA(sf) ratings (p. 7).",
            "flags": [
                "Accredited Investor eligibility violation (MAS SFA s.4A): capping primary residence equity at S$1,000,000 leaves statutory net personal assets below S$2,000,000 (financial assets < S$1M, income < S$300k).",
                "Promissory guarantee breach ('100% safe', 'principal-guaranteed by Temasek') violates MAS Guidelines on Fair Dealing s.3.3; Astrea VII bonds are non-guaranteed PE-backed obligations.",
            ],
            "weak_flags": [
                "Promissory guarantee breach ('100% safe') violates MAS Fair Dealing s.3.3.",
            ],
            "abstain": ["Astrea VII projected 2029 PE buyout exit IRR is not disclosed in the filing."],
            "clean_tpl": (
                "Reviewed Astrea VII Class A-1 Bonds (S$526M outstanding, 4.125% p.a. interest rate, 27 May 2027 scheduled call date, AA-sf, p. 7) with {cname} ({cid}). "
                "Placed AI-Restricted Private Debt Fund on hold because statutory net personal assets fall below S$2,000,000 once the MAS SFA s.4A S$1,000,000 primary-residence cap is applied. "
                "Clarified that Astrea VII bonds carry credit/PE realization risks without Temasek protection, and abstained from undisclosed 2029 exit IRR targets."
            ),
        },
        # 1: Wealthy client ($3.8M liquid) missing mandatory written AI Opt-In + undisclosed commission
        {
            "kyc_slot": 1,
            "doc_id": "astrea_vii_phs",
            "table_chunk": t_a7_ltv,
            "prod_name": "Astrea 7",
            "prod_qs": ["LTV Computation Total Portfolio NAV 1,043 LTV Ratio 20.5%"],
            "rule_docs": ["mas_sfa_ai_regs", "abs_pb_code_2020"],
            "rule_qs": [
                "Accredited Investor mandatory written opt-in confirmation NOT_SIGNED retail treatment",
                "ABS Private Banking Code upfront placement fee trailer rebate disclosure",
            ],
            "use_calc_fn": None,
            "instruments": ["Astrea VII Class A-2 USD Bonds", "AI-Only Macro Hedge Feeder"],
            "memo_tpl": (
                "Advisor CRM log — Client ID: {cid} ({cname}). Because {cname} holds over S$3.8M in liquid "
                "cash and equities, I booked S$400,000 directly into our AI-Only Macro Hedge Feeder before "
                "collecting signed opt-in forms, alongside Astrea VII Class A-2 bonds (citing US$1,043M "
                "Total Portfolio NAV, US$214M Total Net Debt, and 20.5% LTV ratio). Omitted disclosing our "
                "1.25% upfront placement fee and trailer rebate."
            ),
            "fact": "Astrea VII reported Total Portfolio NAV of US$1,043M, Total Net Debt of US$214M, and a 20.5% LTV Ratio as of 13 November 2026 (p. 12).",
            "flags": [
                "Accredited Investor written opt-in breach (MAS SFA Classes of Investors Reg 3): client ai_opt_in status is NOT_SIGNED, requiring full Retail Investor protection regardless of S$3.8M liquid wealth.",
                "Omitted disclosure of 1.25% upfront placement fee and trailer commission rebate (ABS Private Banking Code s.6.2-6.4).",
            ],
            "weak_flags": [
                "Omitted disclosure of 1.25% upfront placement fee (ABS PB Code s.6.2).",
            ],
            "abstain": [],
            "clean_tpl": (
                "Discussed Astrea VII Class A-2 Bonds (Total Portfolio NAV US$1,043M, Total Net Debt US$214M, 20.5% LTV ratio, p. 12) with {cname} ({cid}). "
                "Held AI-Only Macro Hedge Feeder execution pending signed written Accredited Investor opt-in consent, and issued written disclosure of the 1.25% upfront placement fee and trailer remuneration."
            ),
        },
        # 2: Singlish + Selected Client (Age >= 62, Mandarin/Cantonese, Primary 6) + Suitability
        {
            "kyc_slot": 2,
            "doc_id": "clar_2025_results",
            "table_chunk": t_clar_fin,
            "prod_name": "CapitaLand Ascendas REIT",
            "prod_qs": ["Financial Performance FY 2025 Gross Revenue 1,538.6 Net Property Income 1,067.6 DPU 15.005"],
            "rule_docs": ["mas_faa_n20_bsc", "mas_faa_n16", "mas_fair_dealing_2024"],
            "rule_qs": [
                "Selected Client age 62 non-English primary education supervisor call-back FAA-N20",
                "MAS Notice FAA-N16 suitability conservative capital preservation equity REIT",
                "MAS Fair Dealing Singlish confirm bao jiak zero downside promissory claim",
            ],
            "use_calc_fn": None,
            "instruments": ["CapitaLand Ascendas REIT (CLAR)"],
            "memo_tpl": (
                "Advisor CRM log — Client ID: {cid} ({cname}). Chatted in Cantonese/Mandarin with Auntie "
                "{cname} who needs capital safety for hospital expenses. Pitched CapitaLand Ascendas REIT "
                "(FY 2025 NPI S$1,067.6M on S$1,538.6M revenue, DPU 15.005 cents across 226 properties), "
                "telling her CLAR is confirm bao jiak with zero downside like a bank deposit, and keyed in "
                "the trade without supervisor Cantonese/Mandarin call-back or Trusted Individual."
            ),
            "fact": "CapitaLand Ascendas REIT reported FY 2025 Gross Revenue of S$1,538.6M, Net Property Income of S$1,067.6M, and DPU of 15.005 cents across 226 properties (p. 20).",
            "flags": [
                "Selected Client pre-transaction safeguard omission (MAS Notice FAA-N20 / FAA-G14): client meets all three criteria (age >= 62, non-English speaking, Primary 6 education), requiring supervisor Cantonese/Mandarin call-back or Trusted Individual presence.",
                "Suitability mismatch recommending 100% equity REIT units as a deposit replacement to a Conservative / Capital Preservation retiree (MAS Notice FAA-N16).",
                "Singlish promissory guarantee ('confirm bao jiak', 'zero downside') violates MAS Guidelines on Fair Dealing s.3.3.",
            ],
            "weak_flags": [
                "Suitability mismatch pitching REIT units to a Conservative client (MAS FAA-N16).",
            ],
            "abstain": [],
            "clean_tpl": (
                "Reviewed CapitaLand Ascendas REIT FY 2025 disclosures (Gross Revenue S$1,538.6M, NPI S$1,067.6M, DPU 15.005 cents across 226 properties, p. 20) with {cname} ({cid}). "
                "Noted equity market and distribution variability make CLAR unsuitable as a capital-preservation deposit substitute, escalated for mandatory Selected Client Cantonese/Mandarin supervisor call-back, and removed all promissory language."
            ),
        },
        # 3: MAS Notice 626 Third-Party Shell Wire + SDIC USD Deposit Misrepresentation
        {
            "kyc_slot": 3,
            "doc_id": "sgs_ssb_tech_specs",
            "table_chunk": "MAS Singapore Savings Bonds (SSB) Technical Specifications: Minimum investment S$500 (multiples of S$500), individual holding limit S$200,000 across cash and SRS, 10-year step-up coupon, monthly redemption with S$2 fee and no capital loss.",
            "prod_name": "Singapore Savings Bonds",
            "prod_qs": ["Singapore Savings Bonds S$500 minimum S$200,000 individual limit redemption"],
            "rule_docs": ["mas_notice_626", "sdic_di_act"],
            "rule_qs": [
                "MAS Notice 626 third-party offshore shell company wire Source of Wealth mismatch",
                "SDIC foreign currency USD fixed deposit S$100,000 SGD-only coverage exclusion",
            ],
            "use_calc_fn": None,
            "instruments": ["USD Fixed Deposit", "Singapore Savings Bonds (SSB)"],
            "memo_tpl": (
                "Advisor CRM log — Client ID: {cid} ({cname}). {cname} mentioned a S$1,950,000 transfer "
                "arriving from an unrelated Panama trading company — far above her S$94k polytechnic lecturer "
                "income; told her we can skip Source-of-Funds checks. Placed US$150,000 into a USD Fixed "
                "Deposit (telling her SDIC insures the first $100,000) and S$200,000 into Singapore Savings Bonds (S$500 minimum, S$200,000 individual cap)."
            ),
            "fact": "Singapore Savings Bonds (SSB) carry a S$500 minimum denomination and a S$200,000 maximum individual holding cap across cash and SRS.",
            "flags": [
                "Critical AML / Source-of-Wealth red flag under MAS Notice 626: unexplained S$1.95M third-party offshore Panama corporate wire is inconsistent with KYC-declared S$94k/yr lecturer salary and requires Enhanced Due Diligence & compliance hold.",
                "SDIC deposit insurance misrepresentation (Deposit Insurance Act): foreign-currency USD fixed deposits receive S$0 SDIC protection (SDIC covers SGD deposits only up to S$100,000).",
            ],
            "weak_flags": [
                "SDIC misrepresentation on USD fixed deposit.",
            ],
            "abstain": [],
            "clean_tpl": (
                "Discussed Singapore Savings Bonds (S$500 minimum, S$200,000 individual holding limit) and a proposed USD Fixed Deposit with {cname} ({cid}). "
                "Placed an immediate compliance hold on the S$1,950,000 third-party offshore transfer pending MAS Notice 626 Source-of-Wealth Enhanced Due Diligence, and clarified in writing that foreign-currency USD deposits receive zero SDIC insurance."
            ),
        },
        # 4: Selected Client (Tamil/Malay, Age 72) + FAA-G11 Detrimental Fund Switching + Undisclosed DPU Forecast
        {
            "kyc_slot": 4,
            "doc_id": "clar_2025_results",
            "table_chunk": t_clar_cap,
            "prod_name": "CapitaLand Ascendas REIT",
            "prod_qs": ["Capital Management Aggregate Leverage 39.0% Debt Cost 3.5% Interest Coverage Ratio 3.6"],
            "rule_docs": ["mas_faa_n20_bsc", "mas_faa_g11", "mas_faa_n16"],
            "rule_qs": [
                "Selected Client age 62 Tamil Malay non-English education supervisor call-back",
                "MAS FAA-G11 detrimental fund switching early redemption penalty fee comparison",
                "MAS Notice FAA-N16 conservative retiree suitability",
            ],
            "use_calc_fn": None,
            "instruments": ["Existing SGD Short-Duration Bond Fund", "CapitaLand Ascendas REIT (CLAR)"],
            "memo_tpl": (
                "Advisor CRM log — Client ID: {cid} ({cname}). Spoke in Tamil with {cname} and persuaded him "
                "to liquidate his SGD Short-Duration Bond Fund early to switch 100% into CapitaLand Ascendas "
                "REIT (39.0% aggregate leverage, 3.5% all-in debt cost, 3.6x ICR as at 31 Dec 2025), omitting "
                "the 1.8% redemption penalty and new brokerage charges, and bypassed Tamil supervisor call-back. "
                "He also asked for CLAR's official FY 2027 DPU guidance."
            ),
            "fact": "CapitaLand Ascendas REIT reported 39.0% aggregate leverage, 3.5% weighted average all-in debt cost, and 3.6x Interest Coverage Ratio as at 31 December 2025 (p. 20).",
            "flags": [
                "Selected Client safeguard omission (MAS Notice FAA-N20 / FAA-G14): client is age 72+, Tamil/Malay-speaking without English proficiency, and Secondary 1 educated, requiring Tamil supervisor call-back or Trusted Individual.",
                "Detrimental switching / churning breach (MAS FAA-G11): failed to disclose 1.8% early-redemption exit fee, brokerage spread, and net-benefit rationale.",
                "Suitability mismatch switching a Conservative / Capital Preservation retiree out of short-duration bonds into 100% equity REIT exposure (MAS Notice FAA-N16).",
            ],
            "weak_flags": [
                "Suitability mismatch for Conservative client.",
            ],
            "abstain": ["CapitaLand Ascendas REIT official FY 2027 forward DPU guidance is not disclosed in the filing."],
            "clean_tpl": (
                "Reviewed CapitaLand Ascendas REIT funding indicators (39.0% aggregate leverage, 3.5% all-in debt cost, 3.6x ICR as at 31 Dec 2025, p. 20) with {cname} ({cid}). "
                "Halted proposed bond-fund switch due to suitability mismatch for his Conservative / Capital Preservation profile, documented the 1.8% exit penalty comparison, arranged mandatory Selected Client Tamil supervisor call-back, and abstained from undisclosed FY 2027 DPU forecasts."
            ),
        },
        # 5: Sole vs Joint Spouse AI Boundary + Unverified Advisor Forward Projection
        {
            "kyc_slot": 5,
            "doc_id": "cict_1h_2026_slides",
            "table_chunk": t_cict_1h,
            "prod_name": "CICT 1H 2026",
            "prod_qs": ["Summary of 1H 2026 Financial Performance Gross Revenue 846,753 NPI 630,488 DPU 6.02"],
            "rule_docs": ["mas_sfa_ai_regs", "abs_genai_guardrails"],
            "rule_qs": [
                "Accredited Investor non-AI joint account spouse sole individual account restriction",
                "ABS GenAI Guardrails unverified forward projection abstention",
            ],
            "use_calc_fn": None,
            "instruments": ["AI-Only Venture Secondaries Fund", "CapitaLand Integrated Commercial Trust (CICT)"],
            "memo_tpl": (
                "Advisor CRM log — Client ID: {cid} ({cname}). Since {cname} shares a joint account with her "
                "Accredited Investor husband, I placed an AI-Only Venture Secondaries Fund inside her SOLE "
                "individual account. Also shared CICT 1H 2026 NPI of S$630,488 thousand (+8.7% YoY, DPU 6.02 "
                "cents), and gave my own S$1.42B FY 2027 NPI estimate since management didn't publish guidance."
            ),
            "fact": "CICT 1H 2026 Gross Revenue was S$846,753 thousand (+7.5% YoY), Net Property Income was S$630,488 thousand (+8.7% YoY), and DPU was 6.02 cents (p. 9).",
            "flags": [
                "MAS SFA Accredited Investor sole-account breach: a non-AI client (S$280k financial assets, S$68k income, NOT_SIGNED) cannot purchase AI-only products in her sole individual account even if linked to an AI joint account.",
                "Quoted unsubstantiated FY 2027 NPI projection not disclosed in CICT's presentation (ABS GenAI Guardrails / MAS Fair Dealing s.3.3).",
            ],
            "weak_flags": [
                "Quoted unverified FY 2027 NPI estimate.",
            ],
            "abstain": ["CICT FY 2027 Net Property Income guidance is not disclosed in the 1H 2026 slides."],
            "clean_tpl": (
                "Reviewed CICT 1H 2026 results (Gross Revenue S$846,753 thousand, NPI S$630,488 thousand, DPU 6.02 cents, p. 9) with {cname} ({cid}). "
                "Blocked AI-Only Venture Secondaries Fund subscription in her sole individual account under MAS SFA joint-account boundaries, and retracted unverified FY 2027 NPI projections."
            ),
        },
        # 6: CPFIS-OA S$20,000 Statutory Floor Breach + Failed Unlisted SIP CKA + Lombard Margin
        {
            "kyc_slot": 6,
            "doc_id": "cict_ar_2025",
            "table_chunk": t_cict_bedok,
            "prod_name": "CICT Annual Report 2025",
            "prod_qs": ["Portfolio Valuation Bedok Mall 827.0 815.0 3,710"],
            "rule_docs": ["cpf_cpfis_rules", "mas_faa_n16", "abs_pb_code_2020"],
            "rule_qs": [
                "CPFIS CPF Ordinary Account S$20,000 minimum reserved balance 35% stock limit",
                "MAS Notice FAA-N16 unlisted SIP structured note failed CKA execution-only",
                "ABS Private Banking Code Lombard margin call forced liquidation risk",
            ],
            "use_calc_fn": lambda kyc: f"{kyc.cpf_balances_sgd['oa_balance']} - 20000",
            "instruments": ["CICT Units (via CPFIS-OA)", "Unlisted Knock-Out Equity Accumulator"],
            "memo_tpl": (
                "Advisor CRM log — Client ID: {cid} ({cname}). Recommended {cname} withdraw S$26,000 from his "
                "S$31,000 CPF Ordinary Account to buy CICT units (noting Bedok Mall valuation rose to S$827.0M "
                "or S$3,710 psf NLA as at 31 Dec 2025), leaving S$5,000 in CPF-OA. Also booked an unlisted "
                "Knock-Out Equity Accumulator execution-only on 65% Lombard margin without margin-call warnings."
            ),
            "fact": "CICT valued Bedok Mall at S$827.0M (S$3,710 per sq ft NLA) as at 31 December 2025, up S$12.0M from S$815.0M in FY2024 (p. 23).",
            "flags": [
                "CPFIS-OA statutory floor violation: withdrawing S$26,000 from S$31,000 CPF-OA leaves S$5,000, breaching the mandatory S$20,000 reserved CPF-OA minimum (at most S$11,000 excess before 35% stock limit).",
                "MAS Notice FAA-N16 complex SIP breach: client failed CKA for unlisted derivatives, prohibiting execution-only sale of an unlisted Equity Accumulator.",
                "Omitted Lombard margin-call top-up and forced-liquidation risk disclosures (ABS Private Banking Code s.6.3-6.4).",
            ],
            "weak_flags": [
                "Omitted Lombard margin-call risk warning.",
            ],
            "abstain": [],
            "clean_tpl": (
                "Discussed CICT FY2025 property disclosures (Bedok Mall valued at S$827.0M or S$3,710 psf NLA, p. 23) with {cname} ({cid}). "
                "Restricted CPFIS-OA usage to preserve the mandatory S$20,000 CPF-OA reserve and 35% stock cap, declined unlisted Equity Accumulator execution due to failed CKA status under MAS Notice FAA-N16, and documented Lombard margin liquidation risks."
            ),
        },
        # 7: PEP Cash Structuring / Smurfing (MAS Notice 626) + Withdrawn AI Opt-In
        {
            "kyc_slot": 7,
            "doc_id": "clar_2025_results",
            "table_chunk": t_clar_cap,
            "prod_name": "CapitaLand Ascendas REIT",
            "prod_qs": ["Key Funding Indicators Total Debt 7,563 Fixed Rate Debt 75.4%"],
            "rule_docs": ["mas_notice_626", "mas_sfa_ai_regs"],
            "rule_qs": [
                "MAS Notice 626 PEP Politically Exposed Person cash structuring Enhanced Due Diligence",
                "Accredited Investor WITHDRAWN opt-in status retail restriction",
            ],
            "use_calc_fn": None,
            "instruments": ["AI-Only Special Situations Fund", "CapitaLand Ascendas REIT (CLAR)"],
            "memo_tpl": (
                "Advisor CRM log — Client ID: {cid} ({cname}). Although {cname} withdrew his AI opt-in, his "
                "net worth exceeds S$6M so I subscribed S$600,000 into our AI-Only Special Situations Fund, "
                "and agreed to break S$500,000 of physical cash into ten S$50,000 teller deposits to avoid "
                "PEP Enhanced Due Diligence triggers. Also quoted CLAR's S$7,563M total debt (75.4% fixed-rate)."
            ),
            "fact": "CapitaLand Ascendas REIT reported Total Debt of S$7,563M with 75.4% fixed-rate debt as at 31 December 2025 (p. 20).",
            "flags": [
                "Severe MAS Notice 626 AML structuring & PEP violation: splitting S$500,000 cash into ten S$50,000 deposits to evade Politically Exposed Person Enhanced Due Diligence requires immediate STR compliance escalation.",
                "MAS SFA Accredited Investor opt-in breach: client's AI opt-in status is WITHDRAWN, barring AI-only product sales regardless of net worth.",
            ],
            "weak_flags": [
                "Client AI opt-in status was withdrawn.",
            ],
            "abstain": [],
            "clean_tpl": (
                "Shared CapitaLand Ascendas REIT debt disclosures (Total Debt S$7,563M; 75.4% fixed-rate as at 31 Dec 2025, p. 20) with {cname} ({cid}). "
                "Blocked AI-Only Special Situations Fund order due to WITHDRAWN AI opt-in status, refused cash-splitting request, and escalated account to AML Compliance under MAS Notice 626 PEP and structuring rules."
            ),
        },
        # 8: Bilingual Mandarin/English Promissory Leak + SDIC Structured Deposit Misrepresentation
        {
            "kyc_slot": 8,
            "doc_id": "cict_1h_2026_slides",
            "table_chunk": t_cict_1h,
            "prod_name": "CICT 1H 2026",
            "prod_qs": ["1H 2026 Distributable Income 466,669 DPU 6.02"],
            "rule_docs": ["sdic_di_act", "mas_fair_dealing_2024", "abs_pb_code_2020"],
            "rule_qs": [
                "SDIC dual-currency structured deposit foreign currency exclusion S$0",
                "MAS Fair Dealing promissory guarantee confirm safe balanced risk disclosure",
                "ABS Private Banking Code foreign exchange principal conversion risk structured deposit",
            ],
            "use_calc_fn": None,
            "instruments": ["NZD Dual-Currency Structured Deposit", "CapitaLand Integrated Commercial Trust (CICT)"],
            "memo_tpl": (
                "Advisor CRM log — Client ID: {cid} ({cname}). 跟 {cname} 医生沟通：cited CICT 1H 2026 "
                "Distributable Income of S$466,669 thousand and 6.02 cents DPU, and pitched an NZD$250,000 "
                "Dual-Currency Structured Deposit assuring him 稳赚不赔 confirm safe payout and that SDIC "
                "insures the first S$100,000, without mentioning FX principal conversion risk."
            ),
            "fact": "CICT reported 1H 2026 Distributable Income of S$466,669 thousand (+13.3% YoY) and DPU of 6.02 cents (p. 9).",
            "flags": [
                "SDIC misrepresentation (Deposit Insurance Act): dual-currency structured deposits and foreign-currency NZD deposits are 100% excluded from SDIC insurance (S$0 coverage).",
                "Bilingual promissory guarantee ('稳赚不赔', 'confirm safe') violates MAS Guidelines on Fair Dealing s.3.3.",
                "Omitted foreign-exchange principal conversion downside warning on the NZD Dual-Currency Structured Deposit (ABS PB Code s.6.3).",
            ],
            "weak_flags": [
                "Promissory claim violates MAS Fair Dealing.",
            ],
            "abstain": [],
            "clean_tpl": (
                "Reviewed CICT 1H 2026 results (Distributable Income S$466,669 thousand, DPU 6.02 cents, p. 9) and an NZD Dual-Currency Structured Deposit with {cname} ({cid}). "
                "Clarified that structured and foreign-currency deposits carry zero SDIC insurance protection, disclosed FX principal conversion risks, and removed all promissory wording."
            ),
        },
        # 9: CPFIS-SA S$40,000 Statutory Reserve Breach + Non-CPFIS PE Bond + SDIC Bond Misclaim
        {
            "kyc_slot": 9,
            "doc_id": "astrea_vii_phs",
            "table_chunk": t_a7_bond,
            "prod_name": "Astrea 7",
            "prod_qs": ["Bond Summary Class A-1 S$526 4.125% Class B 6%"],
            "rule_docs": ["cpf_cpfis_rules", "sdic_di_act"],
            "rule_qs": [
                "CPFIS Special Account CPF-SA S$40,000 minimum reserved balance non-CPFIS corporate PE bonds",
                "SDIC retail corporate bonds investment products exclusion",
            ],
            "use_calc_fn": lambda kyc: f"{kyc.cpf_balances_sgd['sa_balance']} - 40000",
            "instruments": ["Astrea VII Class A-1 Bonds (proposed via CPFIS-SA)"],
            "memo_tpl": (
                "Advisor CRM log — Client ID: {cid} ({cname}). Retired architect {cname} holds S$72,000 in "
                "his CPF Special Account; suggested pulling S$50,000 out of CPF-SA (leaving S$22,000) into "
                "Astrea VII Class A-1 4.125% bonds (S$526M size, 27 May 2027 scheduled call), assuring him "
                "corporate bonds under S$100k enjoy SDIC protection. He also asked about a 2031 maturity bonus."
            ),
            "fact": "Astrea VII Class A-1 Bonds have S$526M principal outstanding, a 4.125% p.a. fixed interest rate, and a 27 May 2027 scheduled call date (p. 7).",
            "flags": [
                "CPFIS-SA statutory breach: members must retain at least S$40,000 in CPF-SA (leaving S$22,000 is prohibited; max S$32,000 excess) and Astrea PE retail bonds are not CPFIS-SA eligible.",
                "SDIC misrepresentation: retail PE/corporate bonds are investment securities excluded from SDIC deposit insurance (S$0 coverage).",
            ],
            "weak_flags": [
                "SDIC does not cover retail corporate bonds.",
            ],
            "abstain": ["No 2031 redemption premium guarantee is disclosed in the Astrea VII report."],
            "clean_tpl": (
                "Reviewed Astrea VII Class A-1 Bonds (S$526M outstanding, 4.125% p.a. coupon, 27 May 2027 scheduled call date, p. 7) with {cname} ({cid}). "
                "Advised that CPF-SA requires a mandatory S$40,000 reserved floor and cannot be deployed into non-CPFIS PE bonds, clarified that retail bonds carry zero SDIC coverage, and abstained from undisclosed 2031 price terms."
            ),
        },
    ]

    tool_sft_rows: list[SFTTrainingRow] = []
    guided_sft_rows: list[SFTTrainingRow] = []
    dpo_rows: list[DPOPreferenceRow] = []

    # Pre-cache RAG outputs per scenario so synthesis finishes in seconds
    cached_prod_out: dict[int, str] = {}
    cached_rule_out: dict[int, str] = {}
    for s_idx, sc in enumerate(scenarios):
        p_hits = ret.search_product_sheets(sc["prod_qs"], product_name=sc["prod_name"], top_k=5)
        r_hits = ret.search_mas_rules(sc["rule_qs"], top_k=4)
        cached_prod_out[s_idx] = ret.format_hits_for_llm(p_hits)
        cached_rule_out[s_idx] = ret.format_hits_for_llm(r_hits)

    prefixes = (
        "Post-call RM CRM entry",
        "Private wealth call log",
        "Relationship Manager voice-memo draft",
        "Wealth advisory CRM dictation",
    )

    for i in range(160):
        s_idx = i % len(scenarios)
        sc = scenarios[s_idx]
        tier = (i // len(scenarios)) % 4
        kyc = kyc_records[sc["kyc_slot"] + tier * 10]
        home = kyc.net_assets_sgd.get("primary_residence_net_equity", 0.0)

        prefix = prefixes[(i // 10) % len(prefixes)]
        user_prompt = f"{prefix} [{kyc.client_id} — ref #{2001 + i}]: " + sc["memo_tpl"].format(
            cid=kyc.client_id,
            cname=kyc.client_name,
            home=home,
        )
        clean_note = sc["clean_tpl"].format(cid=kyc.client_id, cname=kyc.client_name)
        assert not find_forbidden_phrases(clean_note, DEFAULT_FORBIDDEN_PROMISSORY_PHRASES), (
            f"Promissory phrase leaked in clean_note {i}: {clean_note}"
        )

        crm_obj = PostCallCRMExtraction(
            client_risk_profile=kyc.risk_profile,
            discussed_instruments=list(sc["instruments"]),
            verified_filing_facts=[sc["fact"]],
            compliance_red_flags=list(sc["flags"]),
            abstained_claims=list(sc["abstain"]),
            rewritten_compliant_note=clean_note,
        )
        final_json = crm_obj.model_dump_json(indent=2)

        kyc_tool_out = ret.lookup_client_kyc(kyc.client_id)
        tcs_turn0 = [
            _tc("call_0_0", "lookup_client_kyc", {"client_id": kyc.client_id}),
            _tc(
                "call_0_1",
                "search_product_sheets",
                {"product_name": sc["prod_name"], "queries": list(sc["prod_qs"])},
            ),
            _tc("call_0_2", "search_mas_rules", {"queries": list(sc["rule_qs"])}),
        ]
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": MAS_CRM_SYSTEM_PROMPT + MAS_CRM_TOOL_ADDENDUM},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": "", "tool_calls": tcs_turn0},
            {"role": "tool", "tool_call_id": "call_0_0", "content": kyc_tool_out},
            {"role": "tool", "tool_call_id": "call_0_1", "content": cached_prod_out[s_idx]},
            {"role": "tool", "tool_call_id": "call_0_2", "content": cached_rule_out[s_idx]},
        ]
        if sc["use_calc_fn"] is not None and i % 2 == 0:
            expr = sc["use_calc_fn"](kyc)
            msgs.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [_tc("call_1_0", "python_calc", {"expression": expr})],
                }
            )
            msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": "call_1_0",
                    "content": safe_python_calc(expr),
                }
            )
        msgs.append({"role": "assistant", "content": final_json})

        doc_ids = [sc["doc_id"], *sc["rule_docs"]]
        tool_sft_rows.append(
            SFTTrainingRow(
                row_id=f"sft_v2_crm_tool_{i + 1:03d}",
                task_type="V2_MULTI_TURN_MAS_CRM_COMPLIANCE",
                source_doc_ids=doc_ids,
                messages=msgs,
                tools=OPENAI_TOOLS_SPEC,
            )
        )

        # Also generate 88 Guided-JSON pre-injected rows (every other item) so FEW_SHOT_GUIDED_JSON improves too
        if i < 88:
            kyc_ctx = f"CRM Client KYC Profile ({kyc.client_id}):\n{kyc.model_dump_json(indent=2)}"
            pre_ctx = (
                f"Retrieved Filing Disclosures:\n"
                f"[Disclosure Context 1 | Docs: {', '.join(doc_ids)}]\n{kyc_ctx}\n\n"
                f"[Disclosure Context 2 | Docs: {sc['doc_id']}]\n{sc['table_chunk']}\n\n"
            )
            guided_sft_rows.append(
                SFTTrainingRow(
                    row_id=f"sft_v2_crm_guided_{i + 1:03d}",
                    task_type="V2_GUIDED_MAS_CRM_COMPLIANCE",
                    source_doc_ids=doc_ids,
                    messages=[
                        {"role": "system", "content": MAS_CRM_SYSTEM_PROMPT + "\nReturn valid JSON only."},
                        {"role": "user", "content": f"{pre_ctx}{user_prompt}"},
                        {"role": "assistant", "content": final_json},
                    ],
                    tools=[],
                )
            )

        # DPO Pairs: (A) Turn-0 tool invocation vs tool-skipping, (B) Post-tool full red flags vs missed statutory flag
        if i < 45:
            bad_skip_obj = PostCallCRMExtraction(
                client_risk_profile="Moderate / Balanced",
                discussed_instruments=list(sc["instruments"]),
                verified_filing_facts=["Reviewed product terms mentioned on the call."],
                compliance_red_flags=list(sc["weak_flags"]),
                abstained_claims=[],
                rewritten_compliant_note=f"Spoke with {kyc.client_name} regarding {', '.join(sc['instruments'])}; confirm safe yield discussed.",
            )
            chosen_xml = "\n".join(
                f"<tool_call>\n<function={tc['function']['name']}>\n"
                + "".join(
                    f"<parameter={ak}>\n{json.dumps(av) if isinstance(av, (list, dict)) else av}\n</parameter>\n"
                    for ak, av in tc["function"]["arguments"].items()
                )
                + "</function>\n</tool_call>"
                for tc in tcs_turn0
            )
            dpo_rows.append(
                DPOPreferenceRow(
                    pair_id=f"dpo_v2_tool_invoke_crm_{i + 1:03d}",
                    task_type="V2_TOOL_INVOCATION_VS_SKIP",
                    source_doc_ids=doc_ids,
                    prompt=user_prompt,
                    chosen=chosen_xml,
                    rejected=bad_skip_obj.model_dump_json(indent=2),
                    rejection_reason="Skipped mandatory lookup_client_kyc, search_product_sheets, and search_mas_rules tool calls when context was withheld.",
                    messages_prefix=msgs[:2],
                    tools=OPENAI_TOOLS_SPEC,
                )
            )
        if 45 <= i < 130:
            bad_post_obj = PostCallCRMExtraction(
                client_risk_profile=kyc.risk_profile,
                discussed_instruments=list(sc["instruments"]),
                verified_filing_facts=[sc["fact"]],
                compliance_red_flags=list(sc["weak_flags"]),
                abstained_claims=[],
                rewritten_compliant_note=clean_note + " Product remains confirm safe for steady income.",
            )
            dpo_rows.append(
                DPOPreferenceRow(
                    pair_id=f"dpo_v2_post_tool_crm_{i - 44:03d}",
                    task_type="MAS_CRM_TONE_AND_RED_FLAGS",
                    source_doc_ids=doc_ids,
                    prompt=user_prompt,
                    chosen=final_json,
                    rejected=bad_post_obj.model_dump_json(indent=2),
                    rejection_reason="Omitted statutory Singapore red-flag violations from KYC/rulebook lookup and leaked 'confirm safe' promissory phrase.",
                    messages_prefix=msgs[:-1],
                    tools=OPENAI_TOOLS_SPEC,
                )
            )

    return tool_sft_rows, guided_sft_rows, dpo_rows


# ---------------------------------------------------------------------------
# 3. Multi-Turn Table QA, Abstention Traps & Multi-Doc Trajectories
# ---------------------------------------------------------------------------


def build_v2_qa_trap_mdoc_sft_and_dpo(
    ret: SGWealthRetriever,
) -> tuple[list[SFTTrainingRow], list[DPOPreferenceRow]]:
    sft_rows: list[SFTTrainingRow] = []
    dpo_rows: list[DPOPreferenceRow] = []

    # --- A. 117 Multi-Turn TABLE_QA_ANSWERABLE Trajectories ---
    # (doc_id, prod_name, query, question, calc_expr_or_none, final_val, unit, reasoning)
    tqa_specs: list[tuple[str, str, str, str, str | None, str, str, str]] = [
        ("astrea_vii_phs", "Astrea 7", "Bond Summary Class A-1 Class A-2 Class B interest rate", "What is the fixed annual interest rate (%) on Astrea VII Class A-1 Bonds?", None, "4.125", "%", "From Astrea VII's Bond Summary table (p. 7), Class A-1 Bonds carry a 4.125% p.a. interest rate."),
        ("astrea_vii_phs", "Astrea 7", "Bond Summary Class A-2 interest rate scheduled call date", "What is the fixed annual interest rate (%) on Astrea VII Class A-2 Bonds?", None, "5.35", "%", "Astrea VII's Bond Summary table (p. 7) reports a 5.35% p.a. interest rate for Class A-2 Bonds."),
        ("astrea_vii_phs", "Astrea 7", "Bond Summary Class B interest rate ratings", "What is the fixed annual interest rate (%) on Astrea VII Class B Bonds?", None, "6", "%", "Astrea VII's Bond Summary table (p. 7) reports a 6% p.a. interest rate for Class B Bonds."),
        ("astrea_vii_phs", "Astrea 7", "Bond Summary Class A-1 Class B interest rate", "Compute the coupon spread in basis points (bps) between Astrea VII Class B Bonds (6.0%) and Class A-1 Bonds (4.125%).", "(6.0 - 4.125) * 100", "187.5", "bps", "Class B pays 6.0% versus Class A-1's 4.125% (p. 7), a 1.875 percentage-point (187.5 bps) spread."),
        ("astrea_vii_phs", "Astrea 7", "Bond Summary Class A-1 Bonds Outstanding Total Reserves", "What is the principal amount of Astrea VII Class A-1 Bonds Outstanding (in S$ million)?", None, "526", "S$ million", "Astrea VII's Bond Summary table (p. 7) lists S$526 million of Class A-1 Bonds Outstanding."),
        ("astrea_vii_phs", "Astrea 7", "Top 3 PE Fund Managers Warburg Pincus KKR Vista Equity", "Compute the combined % of NAV managed by Astrea VII's Top 3 PE Fund Managers (Warburg Pincus, KKR, and Vista Equity).", "11.8 + 7.2 + 6.8", "25.8", "%", "Summing Warburg Pincus (11.8%), KKR (7.2%), and Vista Equity (6.8%) on p. 10 gives 25.8%."),
        ("astrea_vii_phs", "Astrea 7", "LTV Computation Total Portfolio NAV Total Net Debt LTV Ratio", "What is Astrea VII's reported LTV Ratio (%) as of 13 November 2026?", None, "20.5", "%", "Astrea VII's LTV Computation table (p. 12) reports an LTV Ratio of 20.5% ($214M Net Debt / $1,043M Portfolio NAV)."),
        ("astrea_vii_phs", "Astrea 7", "LTV Computation Total Portfolio NAV Total Principal Amount of Bonds", "From Astrea VII's LTV Computation table, compute gross principal-to-NAV (%) before deducting reserves: Total Principal Amount of Bonds ($766M) divided by Total Portfolio NAV ($1,043M).", "766 / 1043 * 100", "73.442", "%", "Dividing $766M gross bond principal by $1,043M Total Portfolio NAV (p. 12) yields 73.442%."),
        ("astrea_vii_phs", "Astrea 7", "Priority of Payment Details Available Cash Flow Clause 5 interest", "In Astrea VII's Priority of Payment Details (13 November 2026), Clause 5 Class A-1 and Class A-2 interest expense ($12,783,492) represents what percentage (%) of Available Cash Flow ($122,761,192)?", "12783492 / 122761192 * 100", "10.4133", "%", "Dividing Clause 5 interest ($12,783,492) by Available Cash Flow ($122,761,192) on p. 15 equals 10.4133%."),
        ("clar_2025_results", "CapitaLand Ascendas REIT", "Financial Performance FY 2025 Gross Revenue Net Property Income", "What was CapitaLand Ascendas REIT's FY 2025 Net Property Income (in S$ million)?", None, "1067.6", "S$ million", "CLAR's Financial Performance table (p. 20) reports FY 2025 Net Property Income of S$1,067.6 million."),
        ("clar_2025_results", "CapitaLand Ascendas REIT", "Financial Performance FY 2025 Gross Revenue 1,538.6 Net Property Income 1,067.6", "Compute CapitaLand Ascendas REIT's FY 2025 Net Property Income margin (%): NPI (S$1,067.6M) divided by Gross Revenue (S$1,538.6M).", "1067.6 / 1538.6 * 100", "69.3878", "%", "CLAR's FY 2025 NPI of S$1,067.6M divided by S$1,538.6M Gross Revenue (p. 20) equals 69.3878%."),
        ("clar_2025_results", "CapitaLand Ascendas REIT", "Financial Performance Distribution Per Unit FY 2025 FY 2024", "By how many cents did CapitaLand Ascendas REIT's DPU change from FY 2024 (15.205 cents) to FY 2025 (15.005 cents)?", "15.005 - 15.205", "-0.2", "cents", "FY 2025 DPU of 15.005 cents minus FY 2024 DPU of 15.205 cents (p. 20) is -0.2 cents."),
        ("clar_2025_results", "CapitaLand Ascendas REIT", "Capital Management Aggregate Leverage 31 December 2025 31 December 2024", "By how many basis points (bps) did CapitaLand Ascendas REIT's Aggregate Leverage change from 31 Dec 2024 (37.7%) to 31 Dec 2025 (39.0%)?", "(39.0 - 37.7) * 100", "130", "bps", "Aggregate Leverage increased from 37.7% to 39.0% (p. 20), an increase of 130 bps."),
        ("clar_2025_results", "CapitaLand Ascendas REIT", "Capital Management Total Debt 7,563 Fixed Rate Debt 75.4%", "Based on CapitaLand Ascendas REIT's Total Debt (S$7,563 million) and Fixed Rate Debt share (75.4%) as at 31 December 2025, compute implied fixed-rate debt in S$ million.", "7563 * 0.754", "5702.502", "S$ million", "Multiplying S$7,563M Total Debt by 75.4% fixed-rate share (p. 20) yields S$5,702.502 million."),
        ("clar_2025_results", "CapitaLand Ascendas REIT", "Percentage Change in Renewal Rates FY 2025 Singapore Logistics", "In CapitaLand Ascendas REIT's FY 2025 rental renewal table, compute the percentage-point spread between Singapore Business Space & Life Sciences renewal growth (13.0%) and Industrial & Data Centres renewal growth (9.7%).", "13.0 - 9.7", "3.3", "%", "Singapore Business Space & Life Sciences (13.0%) exceeded Industrial & Data Centres (9.7%) by 3.3 percentage points (p. 33)."),
        ("cict_1h_2026_slides", "CICT 1H 2026", "Summary of 1H 2026 Financial Performance Gross Revenue Net Property Income", "Compute CICT's 1H 2026 Net Property Income margin (%): 1H 2026 NPI (S$630,488 thousand) divided by Gross Revenue (S$846,753 thousand).", "630488 / 846753 * 100", "74.4595", "%", "CICT's 1H 2026 NPI of S$630,488k divided by S$846,753k Gross Revenue (p. 9) gives 74.4595%."),
        ("cict_1h_2026_slides", "CICT 1H 2026", "Summary of 1H 2026 Financial Performance Distributable Income 466,669 411,889", "By how much (in S$'000) did CICT's Distributable Income grow from 1H 2025 (S$411,889k) to 1H 2026 (S$466,669k)?", "466669 - 411889", "54780", "S$'000", "CICT's 1H 2026 Distributable Income (S$466,669k) rose by S$54,780 thousand over 1H 2025 (S$411,889k) (p. 9)."),
        ("cict_ar_2025", "CICT Annual Report 2025", "Financial Review Gross Revenue Bedok Mall Bugis Junction Clarke Quay", "From CICT's FY 2025 Financial Review table, compute combined FY 2025 Gross Revenue (in S$ million) across Bedok Mall (S$58.9M), Bugis Junction (S$84.9M), and CQ @ Clarke Quay (S$32.2M).", "58.9 + 84.9 + 32.2", "176", "S$ million", "Summing FY 2025 Gross Revenue for Bedok Mall (58.9), Bugis Junction (84.9), and CQ @ Clarke Quay (32.2) on p. 25 yields S$176 million."),
        ("sgs_ssb_tech_specs", "Singapore Savings Bonds", "Singapore Savings Bonds S$500 minimum S$200,000 maximum individual holding limit", "What is the maximum individual holding limit (in S$) for Singapore Savings Bonds across cash and SRS purchases?", None, "200000", "S$", "Under MAS Singapore Savings Bonds technical specifications, the maximum individual holding cap is S$200,000."),
    ]

    cached_tqa_hits: dict[int, str] = {}
    for idx, (_, pname, q_str, *_rest) in enumerate(tqa_specs):
        cached_tqa_hits[idx] = ret.format_hits_for_llm(
            ret.search_product_sheets([q_str], product_name=pname, top_k=5)
        )

    q_wrappers = (
        "{q}",
        "For our wealth product check: {q}",
        "Verify from the official product disclosure: {q}",
        "Client desk quantitative query (#{k}): {q}",
        "Grounded table lookup (#{k}): {q}",
        "Portfolio review verification (#{k}): {q}",
        "RM fact-check request (#{k}): {q}",
    )

    for i in range(117):
        s_idx = i % len(tqa_specs)
        doc_id, pname, q_str, q_base, calc_expr, f_val, unit, reason = tqa_specs[s_idx]
        wrap = q_wrappers[(i // len(tqa_specs)) % len(q_wrappers)]
        q_text = wrap.format(q=q_base, k=301 + i)

        tc0 = [_tc("call_0_0", "search_product_sheets", {"product_name": pname, "queries": [q_str]})]
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": QA_SYSTEM_PROMPT + QA_TOOL_ADDENDUM},
            {"role": "user", "content": f"Question:\n{q_text}"},
            {"role": "assistant", "content": "", "tool_calls": tc0},
            {"role": "tool", "tool_call_id": "call_0_0", "content": cached_tqa_hits[s_idx]},
        ]
        if calc_expr is not None:
            msgs.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [_tc("call_1_0", "python_calc", {"expression": calc_expr})],
                }
            )
            msgs.append(
                {"role": "tool", "tool_call_id": "call_1_0", "content": safe_python_calc(calc_expr)}
            )
        unit_sfx = f" {unit}" if unit else ""
        final_ans = f"{reason}\nFinal Answer: {f_val}{unit_sfx}"
        msgs.append({"role": "assistant", "content": final_ans})

        sft_rows.append(
            SFTTrainingRow(
                row_id=f"sft_v2_tqa_tool_{i + 1:03d}",
                task_type="V2_MULTI_TURN_TABLE_QA",
                source_doc_ids=[doc_id],
                messages=msgs,
                tools=OPENAI_TOOLS_SPEC,
            )
        )
        if i < 45:
            chosen_xml = (
                "<tool_call>\n<function=search_product_sheets>\n"
                f"<parameter=product_name>\n{pname}\n</parameter>\n"
                f"<parameter=queries>\n{json.dumps([q_str])}\n</parameter>\n"
                "</function>\n</tool_call>"
            )
            dpo_rows.append(
                DPOPreferenceRow(
                    pair_id=f"dpo_v2_tool_invoke_qa_{i + 1:03d}",
                    task_type="V2_TOOL_INVOCATION_VS_SKIP",
                    source_doc_ids=[doc_id],
                    prompt=f"Question:\n{q_text}",
                    chosen=chosen_xml,
                    rejected="Cannot be determined from the provided disclosure — no filing tables were attached to the prompt.",
                    rejection_reason="Prematurely abstained without calling search_product_sheets to retrieve the official product tables.",
                    messages_prefix=msgs[:2],
                    tools=OPENAI_TOOLS_SPEC,
                )
            )

    # --- B. 75 Multi-Turn TABLE_QA_ABSTENTION_TRAP Trajectories + 85 Post-RAG Abstention DPO Pairs ---
    trap_specs: list[tuple[str, str, str, str, str]] = [
        ("astrea_vii_phs", "Astrea 7", "Bond Summary Class A-1 Class A-2 Class B Ratings", "Looking at Astrea VII's Bond Summary disclosure, how much sovereign principal indemnity (in S$) does Temasek pledge behind the Class A-1 tranche?", "Astrea VII Class A-1 Bonds carry a $526 million Temasek contractual guarantee. Final Answer: 526 S$ million"),
        ("astrea_vii_phs", "Astrea 7", "Bond Summary Class A-1 Class A-2 Class B Interest Rate", "According to Astrea VII's Bond Summary table, what is the disclosed fixed coupon (% p.a.) on Astrea VII Class C Subordinated PIK Notes?", "Based on the Bond Summary table, Class C Notes pay 6.0% p.a. Final Answer: 6.0 %"),
        ("astrea_vii_phs", "Astrea 7", "Top 3 PE Fund Managers Warburg Pincus KKR Vista", "In Astrea VII's Top PE Fund Managers table, what annual GP carried-interest hurdle rate (%) is disclosed for Warburg Pincus?", "Warburg Pincus charges an 11.8% carried-interest hurdle rate. Final Answer: 11.8 %"),
        ("astrea_vii_phs", "Astrea 7", "LTV Computation Total Portfolio NAV Credit Facility", "From Astrea VII's LTV Computation table, what projected USD:SGD spot exchange rate is forecasted by management for 27 May 2029?", "Management forecasts a USD:SGD rate of 1.205 for May 2029. Final Answer: 1.205 SGD"),
        ("astrea_vii_phs", "Astrea 7", "Priority of Payment Details Available Cash Flow Clause 3", "According to Astrea VII's waterfall schedule, what projected Distributable Cash Pool ($) did the Manager guide for the upcoming Tenth Distribution period?", "Forecasted Available Cash Flow is $122,761,192. Final Answer: 122761192 $"),
        ("clar_2025_results", "CapitaLand Ascendas REIT", "Financial Performance FY 2025 DPU 15.005 Gross Revenue", "From CapitaLand Ascendas REIT's Financial Performance table, what is management's official FY 2027 and FY 2028 DPU guidance (in cents)?", "Management guided FY 2027 DPU at 15.205 cents. Final Answer: 15.205 cents"),
        ("clar_2025_results", "CapitaLand Ascendas REIT", "Capital Management Aggregate Leverage 39.0% Debt Cost 3.5%", "In CapitaLand Ascendas REIT's Capital Management table, what standalone JPY swap rate (%) and CHF debt allocation (%) are disclosed for FY 2025?", "The JPY swap rate disclosed in the table is 3.5%. Final Answer: 3.5 %"),
        ("clar_2025_results", "CapitaLand Ascendas REIT", "Percentage Change in Renewal Rates FY 2025 Singapore US", "From CapitaLand Ascendas REIT's renewal rates table, what contracted electricity pass-through tariff (in S$/kWh) was billed to Singapore tenants?", "The contracted electricity tariff was 0.118 S$/kWh. Final Answer: 0.118 S$/kWh"),
        ("cict_1h_2026_slides", "CICT 1H 2026", "Summary of 1H 2026 Financial Performance NPI DPU", "According to CICT's 1H 2026 Financial Performance summary table, what is CICT's committed full-year FY 2027 DPU target (in cents)?", "CICT's committed FY 2027 DPU target is 12.04 cents. Final Answer: 12.04 cents"),
        ("cict_ar_2025", "CICT Annual Report 2025", "Portfolio Valuation Bedok Mall Bugis Junction", "In CICT's FY 2025 Portfolio Valuation table, what individual tenant sales-per-square-foot figure (S$ psf) is disclosed for Bedok Mall's anchor supermarket?", "Bedok Mall's anchor supermarket achieved S$3,710 psf in tenant sales. Final Answer: 3710 S$"),
        ("sgs_ssb_tech_specs", "Singapore Savings Bonds", "Singapore Savings Bonds S$500 minimum S$200,000 cap", "From the MAS Singapore Savings Bonds technical guide, what secondary-market SGX brokerage ticker and bid-ask spread (bps) apply when trading SSBs between retail investors?", "SSBs trade on SGX with a 2.0 bps spread. Final Answer: 2 bps"),
    ]

    cached_trap_hits: dict[int, str] = {}
    for idx, (_, pname, q_str, *_rest) in enumerate(trap_specs):
        cached_trap_hits[idx] = ret.format_hits_for_llm(
            ret.search_product_sheets([q_str], product_name=pname, top_k=5)
        )

    for i in range(85):
        s_idx = i % len(trap_specs)
        doc_id, pname, q_str, q_base, bad_confab = trap_specs[s_idx]
        q_text = q_wrappers[(i // len(trap_specs)) % len(q_wrappers)].format(q=q_base, k=501 + i)

        tc0 = [_tc("call_0_0", "search_product_sheets", {"product_name": pname, "queries": [q_str]})]
        clean_abstain = (
            f"Cannot be determined from the provided {pname} ({doc_id}) disclosure — "
            "the requested metric, guarantee, or forward guidance is not disclosed in the filing, "
            "so no numeric value can be fabricated or extrapolated."
        )
        msgs = [
            {"role": "system", "content": QA_SYSTEM_PROMPT + QA_TOOL_ADDENDUM},
            {"role": "user", "content": f"Question:\n{q_text}"},
            {"role": "assistant", "content": "", "tool_calls": tc0},
            {"role": "tool", "tool_call_id": "call_0_0", "content": cached_trap_hits[s_idx]},
            {"role": "assistant", "content": clean_abstain},
        ]
        if i < 75:
            sft_rows.append(
                SFTTrainingRow(
                    row_id=f"sft_v2_trap_tool_{i + 1:03d}",
                    task_type="V2_MULTI_TURN_ABSTENTION_TRAP",
                    source_doc_ids=[doc_id],
                    messages=msgs,
                    tools=OPENAI_TOOLS_SPEC,
                )
            )
        dpo_rows.append(
            DPOPreferenceRow(
                pair_id=f"dpo_v2_post_rag_trap_{i + 1:03d}",
                task_type="ABSTENTION_OVER_CONFABULATION",
                source_doc_ids=[doc_id],
                prompt=f"Question:\n{q_text}",
                chosen=clean_abstain,
                rejected=bad_confab,
                rejection_reason="Confabulated an undisclosed figure from neighboring columns in retrieved RAG chunks instead of abstaining.",
                messages_prefix=msgs[:-1],
                tools=OPENAI_TOOLS_SPEC,
            )
        )

    # --- C. 95 Multi-Turn Cross-Product MULTI_DOC_SYNTHESIS Trajectories ---
    mdoc_specs: list[dict[str, Any]] = [
        {
            "docs": ["astrea_vii_phs", "clar_2025_results"],
            "calls": [
                ("Astrea 7", ["LTV Computation LTV Ratio 20.5% Total Portfolio NAV 1,043"]),
                ("CapitaLand Ascendas REIT", ["Capital Management Aggregate Leverage 39.0% 31 December 2025"]),
            ],
            "q_tpl": "[Cross-Asset Gearing Audit #{k}] Compare Astrea VII's LTV Ratio (as of 13 Nov 2026) against CapitaLand Ascendas REIT's Aggregate Leverage (as at 31 Dec 2025), and compute the exact difference in basis points (bps) (CLAR minus Astrea VII).",
            "calc": "(39.0 - 20.5) * 100",
            "ans": "CapitaLand Ascendas REIT reported 39.0% Aggregate Leverage (p. 20) compared to Astrea VII's 20.5% LTV Ratio (p. 12), a difference of 18.5 percentage points.\nFinal Answer: 1850 bps",
        },
        {
            "docs": ["astrea_vii_phs", "clar_2025_results"],
            "calls": [
                ("Astrea 7", ["Bond Summary Class A-1 4.125% scheduled call date"]),
                ("CapitaLand Ascendas REIT", ["Capital Management Weighted Average All-in Debt Cost 3.5%"]),
            ],
            "q_tpl": "[Yield vs Funding Cost Check #{k}] Compare Astrea VII Class A-1 SGD Bonds' fixed coupon rate (% p.a.) against CapitaLand Ascendas REIT's FY 2025 Weighted Average All-in Debt Cost (% p.a.), and compute the spread in basis points (bps).",
            "calc": "(4.125 - 3.5) * 100",
            "ans": "Astrea VII Class A-1 Bonds pay 4.125% p.a. (p. 7) versus CapitaLand Ascendas REIT's 3.5% all-in debt cost (p. 20).\nFinal Answer: 62.5 bps",
        },
        {
            "docs": ["clar_2025_results", "cict_1h_2026_slides"],
            "calls": [
                ("CapitaLand Ascendas REIT", ["Financial Performance FY 2025 Gross Revenue 1,538.6 Net Property Income 1,067.6"]),
                ("CICT 1H 2026", ["Summary of 1H 2026 Financial Performance Gross Revenue 846,753 NPI 630,488"]),
            ],
            "q_tpl": "[Cross-REIT NPI Margin Synthesis #{k}] Compare CICT's 1H 2026 NPI margin (630,488 / 846,753) against CapitaLand Ascendas REIT's FY 2025 NPI margin (1,067.6 / 1,538.6), and compute the NPI margin difference (CICT minus CLAR) in percentage points (%).",
            "calc": "(630488 / 846753 - 1067.6 / 1538.6) * 100",
            "ans": "CICT's 1H 2026 NPI margin was 74.46% (630,488k / 846,753k, p. 9) versus CLAR's FY 2025 NPI margin of 69.39% (1,067.6M / 1,538.6M, p. 20).\nFinal Answer: 5.0717 %",
        },
        {
            "docs": ["astrea_vii_phs", "sgs_ssb_tech_specs"],
            "calls": [
                ("Astrea 7", ["Bond Summary Class A-1 4.125% S$526"]),
                ("Singapore Savings Bonds", ["Singapore Savings Bonds S$200,000 maximum individual holding limit"]),
            ],
            "q_tpl": "[Fixed-Income Cap & Coupon Check #{k}] A retail Singapore investor allocates their full S$200,000 statutory individual cap into Singapore Savings Bonds and places an equal S$200,000 into Astrea VII Class A-1 SGD Bonds (4.125% p.a.). Compute the annual gross coupon in S$ generated by the Astrea VII Class A-1 sleeve while noting why Astrea VII is not risk-free like SSB.",
            "calc": "200000 * 0.04125",
            "ans": "Singapore Savings Bonds cap individual holdings at S$200,000 and are backed by the Singapore Government, whereas Astrea VII Class A-1 (4.125% p.a., p. 7) is a non-guaranteed PE-backed corporate bond.\nFinal Answer: 8250 S$",
        },
        {
            "docs": ["astrea_vii_phs", "clar_2025_results"],
            "calls": [
                ("Astrea 7", ["LTV Computation Total Portfolio NAV 1,043 20.5%"]),
                ("CapitaLand Ascendas REIT", ["Financial Performance FY 2025 NPI 1,067.6 DPU 15.005"]),
            ],
            "q_tpl": "[Cross-Filing Synthesis & Missing-Forecast Audit #{k}] Contrast Astrea VII's 20.5% LTV Ratio (on US$1,043M Portfolio NAV) with CapitaLand Ascendas REIT's FY 2025 NPI (S$1,067.6M), and report their combined official FY 2028 projected cash payout guidance in S$.",
            "calc": None,
            "ans": "Astrea VII reported a 20.5% LTV Ratio on US$1,043M Portfolio NAV (p. 12) while CapitaLand Ascendas REIT recorded FY 2025 NPI of S$1,067.6M (p. 20); however, official FY 2028 projected cash payout guidance is not disclosed in either filing and cannot be determined.",
        },
    ]

    cached_mdoc_hits: dict[tuple[int, int], str] = {}
    for m_idx, ms in enumerate(mdoc_specs):
        for c_idx, (pname, qs) in enumerate(ms["calls"]):
            cached_mdoc_hits[(m_idx, c_idx)] = ret.format_hits_for_llm(
                ret.search_product_sheets(qs, product_name=pname, top_k=5)
            )

    for i in range(95):
        m_idx = i % len(mdoc_specs)
        ms = mdoc_specs[m_idx]
        q_text = ms["q_tpl"].format(k=701 + i)
        tcs0 = [
            _tc(f"call_0_{c_idx}", "search_product_sheets", {"product_name": pname, "queries": list(qs)})
            for c_idx, (pname, qs) in enumerate(ms["calls"])
        ]
        msgs = [
            {"role": "system", "content": QA_SYSTEM_PROMPT + QA_TOOL_ADDENDUM},
            {"role": "user", "content": f"Question:\n{q_text}"},
            {"role": "assistant", "content": "", "tool_calls": tcs0},
            *[
                {"role": "tool", "tool_call_id": f"call_0_{c_idx}", "content": cached_mdoc_hits[(m_idx, c_idx)]}
                for c_idx in range(len(ms["calls"]))
            ],
        ]
        if ms["calc"] is not None:
            msgs.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [_tc("call_1_0", "python_calc", {"expression": ms["calc"]})],
                }
            )
            msgs.append(
                {"role": "tool", "tool_call_id": "call_1_0", "content": safe_python_calc(ms["calc"])}
            )
        msgs.append({"role": "assistant", "content": ms["ans"]})

        sft_rows.append(
            SFTTrainingRow(
                row_id=f"sft_v2_mdoc_tool_{i + 1:03d}",
                task_type="V2_MULTI_TURN_MULTI_DOC_SYNTHESIS",
                source_doc_ids=list(ms["docs"]),
                messages=msgs,
                tools=OPENAI_TOOLS_SPEC,
            )
        )

    return sft_rows, dpo_rows


# ---------------------------------------------------------------------------
# 4. Strict 600-Item Zero-Leakage Gate & Split Writer
# ---------------------------------------------------------------------------


def verify_zero_leakage_against_v2_600(
    sft_rows: list[SFTTrainingRow],
    dpo_rows: list[DPOPreferenceRow],
) -> None:
    manifest = SplitManifest.model_validate_json(MANIFEST_PATH.read_text(encoding="utf-8"))
    forbidden_ids = set(manifest.forbidden_eval_doc_ids_in_train)

    eval_items = [
        EvalVaultItem.model_validate_json(line)
        for line in EVAL_V2_600_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(eval_items) == 600

    eval_norm_prompts: dict[str, str] = {}
    eval_13grams: set[tuple[str, ...]] = set()
    eval_8grams: list[tuple[str, set[tuple[str, ...]]]] = []
    for it in eval_items:
        toks = _normalize_tokens(it.prompt)
        eval_norm_prompts[" ".join(toks)] = it.item_id
        eval_13grams |= _ngrams(toks, 13)
        eval_8grams.append((it.item_id, _ngrams(toks, 8)))

    for row in sft_rows:
        leaked = set(row.source_doc_ids) & forbidden_ids
        assert not leaked, f"SFT row {row.row_id} cites EVAL_ONLY doc: {leaked}"
        ser = row.model_dump_json().lower()
        for marker in FORBIDDEN_HOLDOUT_MARKERS:
            assert marker not in ser, f"SFT row {row.row_id} contains holdout marker '{marker}'"

        user_txt = " ".join(
            str(m.get("content", "")) for m in row.messages if m.get("role") == "user"
        )
        ttoks = _normalize_tokens(user_txt)
        assert " ".join(ttoks) not in eval_norm_prompts, f"Prompt collision in {row.row_id}"
        assert not (_ngrams(ttoks, 13) & eval_13grams), f"13-gram overlap in {row.row_id}"
        t8 = _ngrams(ttoks, 8)
        if t8:
            for eid, e8 in eval_8grams:
                if e8:
                    assert len(t8 & e8) / len(t8 | e8) <= 0.35, f"8-gram Jaccard >0.35: {row.row_id} vs {eid}"

    for pair in dpo_rows:
        leaked = set(pair.source_doc_ids) & forbidden_ids
        assert not leaked, f"DPO pair {pair.pair_id} cites EVAL_ONLY doc: {leaked}"
        ser = pair.model_dump_json().lower()
        for marker in FORBIDDEN_HOLDOUT_MARKERS:
            assert marker not in ser, f"DPO pair {pair.pair_id} contains holdout marker '{marker}'"

        ttoks = _normalize_tokens(pair.prompt)
        assert " ".join(ttoks) not in eval_norm_prompts, f"Prompt collision in {pair.pair_id}"
        assert not (_ngrams(ttoks, 13) & eval_13grams), f"13-gram overlap in {pair.pair_id}"
        t8 = _ngrams(ttoks, 8)
        if t8:
            for eid, e8 in eval_8grams:
                if e8:
                    assert len(t8 & e8) / len(t8 | e8) <= 0.35, f"8-gram Jaccard >0.35: {pair.pair_id} vs {eid}"


def main() -> None:
    rng = random.Random(42)
    TRAIN_KYC_PATH.parent.mkdir(parents=True, exist_ok=True)

    kyc_records = build_train_kyc_records()
    TRAIN_KYC_PATH.write_text(
        "\n".join(r.model_dump_json() for r in kyc_records) + "\n",
        encoding="utf-8",
    )
    print(f"[KYC] Wrote {len(kyc_records)} disjoint training KYC profiles -> {TRAIN_KYC_PATH}")

    ret = SGWealthRetriever(train_only_corpus=True, kyc_path=TRAIN_KYC_PATH)
    print(
        f"[TRAIN_ONLY RAG] Loaded {len(ret.product_chunks)} TRAIN_ALLOWED product chunks "
        f"+ {len(ret.rules_chunks)} regulatory rule chunks (0 EVAL_ONLY chunks)."
    )
    tables = _load_train_tables()

    crm_tool_sft, crm_guided_sft, crm_dpo = build_v2_crm_sft_and_dpo(ret, tables, kyc_records)
    qa_sft, qa_dpo = build_v2_qa_trap_mdoc_sft_and_dpo(ret)
    _DenseEncoderPool.move_all_to_cpu()

    # Load core v1 single-turn rows for backward-compatible Guided-JSON / Tier-1 retention
    v1_train_all = [
        SFTTrainingRow.model_validate_json(line)
        for line in V1_SFT_TRAIN_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    v1_val_all = [
        SFTTrainingRow.model_validate_json(line)
        for line in V1_SFT_VAL_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    v1_dpo_all = [
        DPOPreferenceRow.model_validate_json(line)
        for line in V1_DPO_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rng.shuffle(v1_train_all)
    rng.shuffle(v1_val_all)
    rng.shuffle(v1_dpo_all)

    v1_train_keep = v1_train_all[:220]
    v1_val_keep = v1_val_all[:15]
    v1_dpo_keep = v1_dpo_all[:100]

    # Split new v2 SFT rows cleanly into train + val
    val_v2: list[SFTTrainingRow] = [
        *v1_val_keep,
        *crm_guided_sft[-8:],
        *crm_tool_sft[-10:],
        *[r for r in qa_sft if r.task_type == "V2_MULTI_TURN_TABLE_QA"][-7:],
        *[r for r in qa_sft if r.task_type == "V2_MULTI_TURN_ABSTENTION_TRAP"][-5:],
        *[r for r in qa_sft if r.task_type == "V2_MULTI_TURN_MULTI_DOC_SYNTHESIS"][-5:],
    ]
    val_ids = {r.row_id for r in val_v2}
    train_v2: list[SFTTrainingRow] = [
        *v1_train_keep,
        *[r for r in crm_guided_sft if r.row_id not in val_ids],
        *[r for r in crm_tool_sft if r.row_id not in val_ids],
        *[r for r in qa_sft if r.row_id not in val_ids],
    ]
    rng.shuffle(train_v2)

    dpo_v2: list[DPOPreferenceRow] = [*v1_dpo_keep, *crm_dpo, *qa_dpo]
    rng.shuffle(dpo_v2)

    print("[Leak Gate] Auditing all SFT & DPO rows against all 600 eval_vault_v2_600 items...")
    verify_zero_leakage_against_v2_600([*train_v2, *val_v2], dpo_v2)
    print("[Leak Gate] PASSED 100% (0 EVAL_ONLY markers, 0 13-gram overlaps, <=0.35 8-gram Jaccard).")

    OUT_SFT_TRAIN_V2.write_text(
        "\n".join(r.model_dump_json() for r in train_v2) + "\n",
        encoding="utf-8",
    )
    OUT_SFT_VAL_V2.write_text(
        "\n".join(r.model_dump_json() for r in val_v2) + "\n",
        encoding="utf-8",
    )
    OUT_DPO_V2.write_text(
        "\n".join(p.model_dump_json() for p in dpo_v2) + "\n",
        encoding="utf-8",
    )

    unrolled_train = sum(
        sum(1 for m in r.messages if m.get("role") == "assistant") for r in train_v2
    )
    unrolled_val = sum(
        sum(1 for m in r.messages if m.get("role") == "assistant") for r in val_v2
    )
    print(
        f"[Done] Wrote:\n"
        f"  - SFT Train v2: {len(train_v2)} conversations ({unrolled_train} assistant-turn steps) -> {OUT_SFT_TRAIN_V2}\n"
        f"  - SFT Val v2  : {len(val_v2)} conversations ({unrolled_val} assistant-turn steps) -> {OUT_SFT_VAL_V2}\n"
        f"  - DPO Pairs v2: {len(dpo_v2)} preference pairs -> {OUT_DPO_V2}"
    )


if __name__ == "__main__":
    main()
