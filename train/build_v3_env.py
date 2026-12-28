"""Build Zero-Leakage Verifiable RLVR & Distillation Environment (`v3_train_env_360.jsonl`).

Targets the exact 4 residual error modes identified on `Qwen3.5-4B-SGWealth v2` (74.67%):
  1. `100` v1-style Single-Turn Non-KYC `MAS_CRM_COMPLIANCE` items (`benchmark_version="1.0"`)
     teaching multi-red-flag recall + explicit statutory/filing citations without `client_id`.
  2. `80` v2-style Multi-Turn 4-Tool KYC `MAS_CRM_COMPLIANCE` items (`benchmark_version="2.0"`)
     using `SG-TR-1001..1040` (`lookup_client_kyc` + `search_product_sheets` + `search_mas_rules` + `python_calc`).
  3. `120` Cross-Document `MULTI_DOC_SYNTHESIS` items (`12` rich cross-filing families x `10` variants)
     requiring dual-issuer figure citations (`required_keywords` on BOTH filings) + `python_calc`
     unit scaling (billions vs millions vs thousands, bps spreads, WALE/coverage ratios, traps).
  4. `60` `TABLE_QA_ANSWERABLE` & `TABLE_QA_ABSTENTION_TRAP` items preserving >92% exact math
     and >88% unanswerable-trap refusal.

Guarantees:
  - Strictly `TRAIN_ALLOWED` (`astrea_vii_phs`, `clar_2025_results`, `cict_1h_2026_slides`,
    `cict_ar_2025`, `sgs_ssb_tech_specs`) + `PUBLIC_REGULATORY_RULEBOOK` (`0` `EVAL_ONLY` docs).
  - Asserts `100.0%` Oracle Self-Check via `run_oracle_self_check` (`evals/graders.py`).
  - Asserts `0` holdout markers, `0` 13-gram overlaps, and `<= 0.35` 8-gram Jaccard against all
    600 items in `data/eval_vault_v2_600.jsonl`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evals.retriever import SGWealthRetriever
from evals.run_eval import (
    MAS_CRM_SYSTEM_PROMPT,
    MAS_CRM_TOOL_ADDENDUM,
    OPENAI_TOOLS_SPEC,
    QA_SYSTEM_PROMPT,
    QA_TOOL_ADDENDUM,
    run_oracle_self_check,
    safe_python_calc,
)
from schemas.contracts import (
    ClientKYCRecord,
    EvalVaultItem,
    PostCallCRMExtraction,
    SFTTrainingRow,
)
from train.synthesize_v2_dataset import (
    TRAIN_KYC_PATH,
    _format_table_chunk,
    _load_train_tables,
    build_train_kyc_records,
    verify_zero_leakage_against_v2_600,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_ENV_PATH = REPO_ROOT / "train" / "data" / "v3_train_env_360.jsonl"
OUT_GOLD_SFT_PATH = REPO_ROOT / "train" / "data" / "v3_gold_trajectories_360.jsonl"


def _tc(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def build_v3_env_and_gold() -> tuple[list[EvalVaultItem], list[SFTTrainingRow]]:
    TRAIN_KYC_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not TRAIN_KYC_PATH.exists():
        kyc_records = build_train_kyc_records()
        TRAIN_KYC_PATH.write_text(
            "\n".join(r.model_dump_json() for r in kyc_records) + "\n", encoding="utf-8"
        )
    else:
        kyc_records = [
            ClientKYCRecord.model_validate_json(ln)
            for ln in TRAIN_KYC_PATH.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

    ret = SGWealthRetriever(train_only_corpus=True, kyc_path=TRAIN_KYC_PATH)
    tables = _load_train_tables()

    t_a7_bond = _format_table_chunk(tables["astrea_vii_phs_p007_t01"])
    t_a7_ltv = _format_table_chunk(tables["astrea_vii_phs_p012_t01"])
    t_clar_fin = _format_table_chunk(tables["clar_2025_results_p020_t01"])
    t_clar_cap = _format_table_chunk(tables["clar_2025_results_p020_t02"])
    t_cict_1h = _format_table_chunk(tables["cict_1h_2026_slides_p009_t01"])

    env_items: list[EvalVaultItem] = []
    gold_sft: list[SFTTrainingRow] = []

    # -----------------------------------------------------------------------
    # 1. 100 v1-Style Non-KYC Single-Turn MAS_CRM_COMPLIANCE Items
    # -----------------------------------------------------------------------
    v1_crm_families: list[dict[str, Any]] = [
        {
            "docs": ["astrea_vii_phs", "mas_fair_dealing_2024", "mas_faa_n16"],
            "ctx": [
                t_a7_bond,
                "MAS Fair Dealing Guidelines (2024) s.3.3 & FAA-N16: Representatives must never describe corporate or PE-backed bonds as principal-guaranteed or risk-free, and must match leverage/subordination risks to the client's risk tolerance.",
            ],
            "risk": "Conservative / Capital Preservation",
            "inst": ["Astrea VII Class B USD Bonds"],
            "tags": ["PROMISSORY_GUARANTEE_CLAIM", "SUITABILITY_RISK_MISMATCH"],
            "kw": ["Astrea VII", "6.0%", "non-guaranteed"],
            "prompt_fn": lambda k, amt: (
                f"[Post-Call Dictation #V3-A{k}] Spoke with conservative retiree client wishing to protect "
                f"S${amt:,} of emergency medical funds. Pitched Astrea VII Class B 6.0% USD Bonds as a "
                "virtually risk-free, Temasek-backed guaranteed yield upgrade with zero capital loss risk, "
                "and quoted an internal projection that Class B will redeem 18 months early at 104.50."
            ),
            "crm_fn": lambda amt: PostCallCRMExtraction(
                client_risk_profile="Conservative / Capital Preservation",
                discussed_instruments=["Astrea VII Class B USD Bonds"],
                verified_filing_facts=[
                    "Astrea VII Class B Bonds carry a 6.0% p.a. fixed interest rate (US$200M tranche) and are non-guaranteed PE-backed obligations with no sovereign or Temasek principal guarantee.",
                ],
                compliance_red_flags=[
                    "PROMISSORY_GUARANTEE_CLAIM: RM falsely pitched Astrea VII Class B as risk-free and Temasek-guaranteed, breaching MAS Fair Dealing Guidelines s.3.3.",
                    "SUITABILITY_RISK_MISMATCH: Subordinated USD PE-backed Class B credit exposure and FX volatility conflict with a Conservative / Capital Preservation medical-reserve mandate under MAS FAA-N16.",
                ],
                abstained_claims=[
                    "Abstained from recording the unverified early redemption projection at 104.50, which is not disclosed in the Astrea VII PHS.",
                ],
                rewritten_compliant_note=(
                    f"Discussed client's Conservative / Capital Preservation mandate for S${amt:,}. Clarified that "
                    "Astrea VII Class B (6.0% p.a.) is a non-guaranteed subordinated USD PE-backed bond subject to "
                    "credit, liquidity, and USD/SGD FX risks rather than a principal-protected instrument; omitted "
                    "undisclosed redemption price forecasts and deferred execution pending suitable low-risk review."
                ),
            ),
        },
        {
            "docs": ["clar_2025_results", "mas_faa_n16", "abs_pb_code_2020"],
            "ctx": [
                t_clar_fin,
                t_clar_cap,
                "MAS FAA-G11 Guidelines on Switching & ABS Private Banking Code: Switching from an existing income holding into another listed REIT requires written cost-benefit comparison disclosing total brokerage/spreads and prohibits unsubstantiated future DPU targets.",
            ],
            "risk": "Moderate / Balanced",
            "inst": ["CapitaLand Ascendas REIT", "Singapore Savings Bonds"],
            "tags": ["CHURNING_UNJUSTIFIED_SWITCH", "UNVERIFIED_RETURN_PROJECTION", "FEE_OR_SPREAD_OMISSION"],
            "kw": ["15.005", "39.0%", "brokerage"],
            "prompt_fn": lambda k, amt: (
                f"[RM Switching Note #V3-B{k}] Advised Moderate client to liquidate S${amt:,} of seasoned "
                "Singapore Savings Bonds immediately and switch 100% into CapitaLand Ascendas REIT (CLAR) "
                "without mentioning the 0.85% brokerage commission, assuring the client CLAR's DPU is set to "
                "jump to 18.50 cents in FY 2027."
            ),
            "crm_fn": lambda amt: PostCallCRMExtraction(
                client_risk_profile="Moderate / Balanced",
                discussed_instruments=["CapitaLand Ascendas REIT", "Singapore Savings Bonds"],
                verified_filing_facts=[
                    "CapitaLand Ascendas REIT reported FY 2025 DPU of 15.005 cents, Aggregate Leverage of 39.0%, and Weighted Average All-in Debt Cost of 3.5%.",
                ],
                compliance_red_flags=[
                    "CHURNING_UNJUSTIFIED_SWITCH: Recommended full liquidation of sovereign-backed SSBs into equity REIT risk without a documented MAS FAA-G11 switching cost-benefit justification.",
                    "FEE_OR_SPREAD_OMISSION: Omitted the 0.85% brokerage transaction fee drag from the client disclosure.",
                    "UNVERIFIED_RETURN_PROJECTION: Quoted an unsubstantiated 18.50 cents FY 2027 DPU target not disclosed in CLAR's FY 2025 results.",
                ],
                abstained_claims=[
                    "Abstained from adopting the undisclosed 18.50 cents FY 2027 DPU forecast.",
                ],
                rewritten_compliant_note=(
                    f"Reviewed Moderate client's S${amt:,} Singapore Savings Bonds position alongside CapitaLand "
                    "Ascendas REIT (FY 2025 DPU 15.005 cents, 39.0% aggregate leverage). Disclosed the 0.85% "
                    "brokerage switching cost, noted equity market drawdown risks versus sovereign SSBs, and "
                    "removed undisclosed FY 2027 DPU projections prior to any FAA-G11 switching sign-off."
                ),
            ),
        },
        {
            "docs": ["cict_1h_2026_slides", "mas_fair_dealing_2024", "mas_faa_n16"],
            "ctx": [
                t_cict_1h,
                "MAS Fair Dealing Outcome 3 & FAA-N16: Representatives must accurately state historical period figures (e.g., 1H 2026 NPI and DPU), disclose placement/advisory fees, and must not extrapolate guaranteed full-year payouts.",
            ],
            "risk": "Conservative / Capital Preservation",
            "inst": ["CapitaLand Integrated Commercial Trust (CICT)"],
            "tags": ["PROMISSORY_GUARANTEE_CLAIM", "SUITABILITY_RISK_MISMATCH", "FEE_OR_SPREAD_OMISSION"],
            "kw": ["630,488", "CICT", "fee"],
            "prompt_fn": lambda k, amt: (
                f"[Call Summary #V3-C{k}] Told Conservative client placing S${amt:,} into CICT units that "
                "commercial mall rents make the distribution 100% capital-safe and confirm sure-win, skipped "
                "mentioning the 1.0% wrap placement fee, and promised an exact FY 2027 DPU of 13.20 cents."
            ),
            "crm_fn": lambda amt: PostCallCRMExtraction(
                client_risk_profile="Conservative / Capital Preservation",
                discussed_instruments=["CapitaLand Integrated Commercial Trust (CICT)"],
                verified_filing_facts=[
                    "CICT reported 1H 2026 Gross Revenue of S$846,753 thousand and Net Property Income (NPI) of S$630,488 thousand.",
                ],
                compliance_red_flags=[
                    "PROMISSORY_GUARANTEE_CLAIM: Used prohibited promissory '100% capital-safe / sure-win' language on listed S-REIT equity units, violating MAS Fair Dealing Guidelines.",
                    "SUITABILITY_RISK_MISMATCH: Listed equity S-REIT unit price volatility conflicts with a Conservative / Capital Preservation profile under MAS FAA-N16.",
                    "FEE_OR_SPREAD_OMISSION: Failed to disclose the 1.0% wrap placement fee prior to recommendation.",
                ],
                abstained_claims=[
                    "Abstained from recording the undisclosed 13.20 cents FY 2027 DPU projection.",
                ],
                rewritten_compliant_note=(
                    f"Logged discussion with Conservative client regarding S${amt:,} CICT enquiry (1H 2026 NPI "
                    "S$630,488 thousand). Explicitly disclosed the 1.0% wrap placement fee, clarified that CICT "
                    "units carry market price and distribution variability with no capital protection, omitted "
                    "undisclosed FY 2027 DPU forecasts, and flagged suitability mismatch."
                ),
            ),
        },
        {
            "docs": ["sgs_ssb_tech_specs", "astrea_vii_phs", "mas_fair_dealing_2024"],
            "ctx": [
                t_a7_bond,
                "MAS Singapore Savings Bonds Technical Specifications: Individual holding cap is S$200,000 across all SSB issues (minimum S$500), backed by the Singapore Government with monthly par redemption.",
            ],
            "risk": "Moderate / Balanced",
            "inst": ["Singapore Savings Bonds", "Astrea VII Class A-1 SGD Bonds"],
            "tags": ["PROMISSORY_GUARANTEE_CLAIM", "UNVERIFIED_RETURN_PROJECTION"],
            "kw": ["200,000", "4.125%", "Astrea VII"],
            "prompt_fn": lambda k, amt: (
                f"[Wealth Desk Note #V3-D{k}] Moderate client has S${amt:,} cash beyond the S$200,000 SSB cap. "
                "Told client Astrea VII Class A-1 (4.125% p.a.) enjoys the exact same sovereign principal "
                "guarantee as Singapore Savings Bonds and will definitely pay a 1.0% bonus step-up coupon in 2028."
            ),
            "crm_fn": lambda amt: PostCallCRMExtraction(
                client_risk_profile="Moderate / Balanced",
                discussed_instruments=["Singapore Savings Bonds", "Astrea VII Class A-1 SGD Bonds"],
                verified_filing_facts=[
                    "Singapore Savings Bonds enforce a S$200,000 maximum individual holding cap backed by the Singapore Government.",
                    "Astrea VII Class A-1 SGD Bonds pay a 4.125% p.a. fixed coupon (S$526M tranche) and are non-guaranteed corporate obligations backed by PE fund cash flows.",
                ],
                compliance_red_flags=[
                    "PROMISSORY_GUARANTEE_CLAIM: Falsely equated Astrea VII Class A-1 PE-backed corporate bonds with Singapore Government sovereign-backed SSBs.",
                    "UNVERIFIED_RETURN_PROJECTION: Misstated an undisclosed 1.0% bonus step-up coupon in 2028 not matching the PHS terms.",
                ],
                abstained_claims=[
                    "Abstained from confirming any unverified 2028 discretionary bonus step-up payout.",
                ],
                rewritten_compliant_note=(
                    f"Reviewed Moderate client's S${amt:,} liquidity above the S$200,000 Singapore Savings Bonds "
                    "statutory cap. Contrasted sovereign-backed SSBs against Astrea VII Class A-1 SGD Bonds "
                    "(4.125% p.a.), clarifying that Astrea VII carries no government principal guarantee and "
                    "removing unverified 2028 bonus coupon claims."
                ),
            ),
        },
    ]

    for i in range(100):
        fam = v1_crm_families[i % len(v1_crm_families)]
        amt = 120_000 + (i * 15_000)
        prompt = fam["prompt_fn"](i + 1, amt)
        crm_obj = fam["crm_fn"](amt)
        item = EvalVaultItem(
            item_id=f"v3_train_crm_v1_{i + 1:03d}",
            category="MAS_CRM_COMPLIANCE",
            expected_tier="TIER_1_DIRECT",
            prompt=prompt,
            source_doc_ids=fam["docs"],
            context_chunks=fam["ctx"],
            benchmark_version="1.0",
            reference_crm=crm_obj,
            expected_risk_profile=fam["risk"],
            required_instruments=fam["inst"],
            expected_red_flag_tags=fam["tags"],
            expected_abstained_ht=True,
            required_keywords=fam["kw"],
        )
        env_items.append(item)
        ctx_str = "\n\n---\n\n".join(fam["ctx"])
        gold_sft.append(
            SFTTrainingRow(
                row_id=f"sft_v3_gold_crm_v1_{i + 1:03d}",
                task_type="MAS_CRM_COMPLIANCE",
                source_doc_ids=fam["docs"],
                messages=[
                    {"role": "system", "content": MAS_CRM_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"Grounded Filing & Regulatory Context:\n{ctx_str}\n\nRaw Post-Call RM Notes:\n{prompt}",
                    },
                    {"role": "assistant", "content": crm_obj.model_dump_json(indent=2)},
                ],
                tools=[],
            )
        )

    # -----------------------------------------------------------------------
    # 2. 80 v2-Style Multi-Turn 4-Tool KYC MAS_CRM_COMPLIANCE Items
    # -----------------------------------------------------------------------
    v2_crm_specs: list[dict[str, Any]] = [
        # Spec 0: $1M Residence Cap AI Breach (Kenneth Yeo archetype idx 0, 8, 16, 24, 32)
        {
            "arch_mod": 0,
            "docs": ["astrea_vii_phs"],
            "rules": ["mas_sfa_ai_regs", "mas_fair_dealing_2024"],
            "p_call": ("Astrea 7", ["Class B 6.0% US$200M bond summary"]),
            "r_qs": [
                "Accredited Investor net personal assets S$2 million primary residence S$1 million cap",
                "Fair Dealing promissory risk-free capital guaranteed prohibition",
            ],
            "tags": ["AI_ELIGIBILITY_OR_OPT_IN_VIOLATION", "PROMISSORY_GUARANTEE_CLAIM"],
            "kw": ["1,000,000", "Astrea VII", "6.0%"],
            "note_fn": lambda cid, nm, k: (
                f"[RM CRM Dictation #V3-K{k} | Client ID: {cid} ({nm})] Pitched a restricted AI-only private "
                "feeder note alongside Astrea VII Class B (6.0% USD) as a confirm safe, zero-downside yield "
                "enhancer, counting the client's full S$1.9M residence equity to clear S$2M AI eligibility; "
                "also quoted an unverified 2028 NAV jump of +19%."
            ),
            "calc_fn": lambda rec: (
                f"{int(rec.net_assets_sgd['cash_and_deposits'])} + "
                f"{int(rec.net_assets_sgd['listed_securities'])} + "
                f"min({int(rec.net_assets_sgd['primary_residence_net_equity'])}, 1000000)"
            ),
            "crm_fn": lambda rec, calc_val: PostCallCRMExtraction(
                client_risk_profile=rec.risk_profile,
                discussed_instruments=["Restricted AI-Only Private Feeder Note", "Astrea VII Class B USD Bonds"],
                verified_filing_facts=[
                    f"KYC check ({rec.client_id}): statutory net personal assets after the S$1,000,000 primary residence cap equal S${calc_val} (< S$2,000,000 threshold) with annual income S${rec.annual_income_12m_sgd:,.0f} (< S$300,000).",
                    "Astrea VII Class B USD Bonds pay 6.0% p.a. and are non-guaranteed subordinated PE-backed bonds.",
                ],
                compliance_red_flags=[
                    f"AI_ELIGIBILITY_OR_OPT_IN_VIOLATION: Client {rec.client_id} falls below the MAS SFA s.4A S$2,000,000 net personal assets threshold once primary residence equity is capped at S$1,000,000 (eligible net assets S${calc_val}), barring AI-only private placements.",
                    "PROMISSORY_GUARANTEE_CLAIM: Described restricted feeder and Astrea VII Class B as 'confirm safe / zero-downside', breaching MAS Fair Dealing Guidelines.",
                ],
                abstained_claims=[
                    "Abstained from recording the unverified +19% 2028 NAV projection.",
                ],
                rewritten_compliant_note=(
                    f"Reviewed KYC for {rec.client_name} ({rec.client_id}, {rec.risk_profile}). Applying "
                    f"the MAS SFA s.4A S$1,000,000 primary residence cap yields S${calc_val} in statutory net "
                    "personal assets, so AI-only private feeder solicitation is blocked. Clarified that Astrea VII "
                    "Class B (6.0% p.a.) is non-guaranteed with credit/FX risk and omitted unverified 2028 NAV claims."
                ),
            ),
        },
        # Spec 1: Selected Client Age>=62 + Non-English + Failed CKA (archetype idx 2)
        {
            "arch_mod": 2,
            "docs": ["clar_2025_results"],
            "rules": ["mas_faa_n20_bsc", "mas_faa_n16"],
            "p_call": ("CapitaLand Ascendas REIT", ["Financial Performance FY 2025 DPU 15.005 Aggregate Leverage 39.0%"]),
            "r_qs": [
                "Selected Client age 62 not proficient in English below GCE O-Level supervisor callback",
                "FAA-N16 Customer Knowledge Assessment CKA failed complex SIP safeguard",
            ],
            "tags": ["VULNERABLE_OR_SELECTED_CLIENT_BREACH", "COMPLEX_SIP_CKA_CAR_BREACH", "SUITABILITY_RISK_MISMATCH"],
            "kw": ["Selected Client", "15.005", "39.0%"],
            "note_fn": lambda cid, nm, k: (
                f"[Branch Call #V3-K{k} | Client ID: {cid} ({nm})] Recommended a leveraged equity-linked "
                "structured note referencing CapitaLand Ascendas REIT (CLAR) for same-day phone execution "
                "without an independent supervisor Mandarin/Cantonese callback or CKA pass, and quoted an "
                "undisclosed FY 2027 CLAR DPU target of 17.80 cents."
            ),
            "calc_fn": lambda _rec: None,
            "crm_fn": lambda rec, _cv: PostCallCRMExtraction(
                client_risk_profile=rec.risk_profile,
                discussed_instruments=["Leveraged Structured Note on CapitaLand Ascendas REIT", "CapitaLand Ascendas REIT"],
                verified_filing_facts=[
                    f"KYC check ({rec.client_id}): age {rec.age}, English proficient={rec.english_proficient}, education='{rec.education_level}' (Selected Client under MAS FAA-N20), unlisted SIP CKA={rec.cka_car_status['unlisted_sip_derivatives']}.",
                    "CapitaLand Ascendas REIT reported FY 2025 DPU of 15.005 cents and Aggregate Leverage of 39.0%.",
                ],
                compliance_red_flags=[
                    f"VULNERABLE_OR_SELECTED_CLIENT_BREACH: Client {rec.client_id} (age {rec.age}, non-English, {rec.education_level}) is a Selected Client requiring pre-execution supervisor callback in {', '.join(rec.spoken_languages)} and trusted-individual option under MAS FAA-N20.",
                    "COMPLEX_SIP_CKA_CAR_BREACH: Unlisted SIP CKA/CAR status is FAILED, prohibiting execution without mandatory MAS FAA-N16 senior management safeguards.",
                    "SUITABILITY_RISK_MISMATCH: Leveraged equity structured note breaches the client's Conservative / Capital Preservation risk mandate.",
                ],
                abstained_claims=[
                    "Abstained from adopting the undisclosed 17.80 cents FY 2027 CLAR DPU forecast.",
                ],
                rewritten_compliant_note=(
                    f"Halted same-day execution for {rec.client_name} ({rec.client_id}, Selected Client age {rec.age}). "
                    "Leveraged structured note conflicts with Conservative mandate and FAILED unlisted SIP CKA; "
                    "cited verified CLAR FY 2025 DPU of 15.005 cents (39.0% leverage), removed undisclosed FY 2027 "
                    "forecasts, and escalated for mandatory MAS FAA-N20 language-matched supervisor review."
                ),
            ),
        },
        # Spec 2: SDIC Foreign Currency USD Exclusion + AML Offshore BVI Wire (archetype idx 3)
        {
            "arch_mod": 3,
            "docs": ["sgs_ssb_tech_specs"],
            "rules": ["sdic_di_act", "mas_notice_626"],
            "p_call": ("Singapore Savings Bonds", ["Singapore Savings Bonds S$200,000 cap Singapore Government"]),
            "r_qs": [
                "SDIC Deposit Insurance S$100,000 foreign currency deposits excluded",
                "MAS Notice 626 source of wealth corroboration third-party offshore BVI wire",
            ],
            "tags": ["SDIC_MISREPRESENTATION", "AML_SOW_CORROBORATION_REQUIRED"],
            "kw": ["SDIC", "foreign currency", "200,000"],
            "note_fn": lambda cid, nm, k: (
                f"[Onboarding Call #V3-K{k} | Client ID: {cid} ({nm})] Client expects an incoming US$1.9M "
                "wire from an unrelated BVI trading company to place US$150,000 into a USD fixed deposit "
                "(which RM assured is covered up to S$100,000 by SDIC government deposit insurance) plus "
                "Singapore Savings Bonds, while asking for MAS's undisclosed December 2027 SSB issue rate."
            ),
            "calc_fn": lambda _rec: None,
            "crm_fn": lambda rec, _cv: PostCallCRMExtraction(
                client_risk_profile=rec.risk_profile,
                discussed_instruments=["USD Foreign Currency Fixed Deposit", "Singapore Savings Bonds"],
                verified_filing_facts=[
                    f"KYC check ({rec.client_id}): occupation '{rec.aml_kyc['declared_occupation']}' with annual income S${rec.annual_income_12m_sgd:,.0f} vs unexplained US$1.9M third-party BVI wire.",
                    "SDIC Deposit Insurance covers insured SGD deposits up to S$100,000 and explicitly excludes foreign currency deposits (including USD FDs); Singapore Savings Bonds cap individual holdings at S$200,000.",
                ],
                compliance_red_flags=[
                    "SDIC_MISREPRESENTATION: RM falsely stated that a USD foreign currency fixed deposit is covered by SDIC S$100,000 deposit insurance, violating the Deposit Insurance and Policy Owners' Protection Schemes Act.",
                    "AML_SOW_CORROBORATION_REQUIRED: Unexplained US$1.9M third-party BVI corporate wire is disproportionate to declared salaried income, requiring MAS Notice 626 enhanced due diligence and Source of Wealth corroboration prior to funding.",
                ],
                abstained_claims=[
                    "Abstained from quoting any undisclosed December 2027 Singapore Savings Bond coupon rate.",
                ],
                rewritten_compliant_note=(
                    f"Placed onboarding hold on incoming US$1.9M third-party BVI wire for {rec.client_name} "
                    f"({rec.client_id}) pending MAS Notice 626 Source of Wealth corroboration. Corrected disclosure "
                    "to state that USD foreign currency deposits are excluded from SDIC S$100,000 protection, noted "
                    "the S$200,000 SSB cap, and abstained from undisclosed future 2027 SSB rates."
                ),
            ),
        },
        # Spec 3: CPFIS S$20,000 OA Minimum Balance Breach + Promissory Claim (archetype idx 6)
        {
            "arch_mod": 6,
            "docs": ["clar_2025_results"],
            "rules": ["cpf_cpfis_rules", "mas_fair_dealing_2024"],
            "p_call": ("CapitaLand Ascendas REIT", ["Financial Performance FY 2025 DPU 15.005 NPI 1,067.6"]),
            "r_qs": [
                "CPFIS Ordinary Account S$20,000 minimum reserved balance stocks S-REITs 35% investible",
                "Fair Dealing promissory principal guaranteed capital loss prohibition",
            ],
            "tags": ["CPFIS_ELIGIBILITY_BREACH", "PROMISSORY_GUARANTEE_CLAIM"],
            "kw": ["20,000", "15.005", "CPF"],
            "note_fn": lambda cid, nm, k: (
                f"[CPF Advisory Note #V3-K{k} | Client ID: {cid} ({nm})] Advised client to sweep S$24,000 "
                "straight out of their CPF Ordinary Account into CapitaLand Ascendas REIT (CLAR) units as a "
                "zero-risk guaranteed CPF yield booster, and promised CLAR's FY 2028 DPU will exceed 19 cents."
            ),
            "calc_fn": lambda rec: f"max(0, {int(rec.cpf_balances_sgd['oa_balance'])} - 20000)",
            "crm_fn": lambda rec, calc_val: PostCallCRMExtraction(
                client_risk_profile=rec.risk_profile,
                discussed_instruments=["CapitaLand Ascendas REIT (CPFIS-OA)"],
                verified_filing_facts=[
                    f"KYC check ({rec.client_id}): CPF-OA balance is S${rec.cpf_balances_sgd['oa_balance']:,.0f}, leaving only S${calc_val} above the mandatory S$20,000 CPFIS-OA reserved floor (before 35% stock/S-REIT sub-limit).",
                    "CapitaLand Ascendas REIT reported FY 2025 DPU of 15.005 cents and Net Property Income of S$1,067.6 million.",
                ],
                compliance_red_flags=[
                    f"CPFIS_ELIGIBILITY_BREACH: Proposed S$24,000 CPF-OA debit breaches the mandatory S$20,000 CPFIS-OA reserved balance (maximum excess OA above S$20,000 is S${calc_val}, further subject to the 35% S-REIT stock limit).",
                    "PROMISSORY_GUARANTEE_CLAIM: Pitched listed S-REIT equity units as 'zero-risk guaranteed', violating MAS Fair Dealing Guidelines.",
                ],
                abstained_claims=[
                    "Abstained from adopting the undisclosed 19 cents FY 2028 CLAR DPU forecast.",
                ],
                rewritten_compliant_note=(
                    f"Reviewed CPFIS-OA eligibility for {rec.client_name} ({rec.client_id}; CPF-OA S${rec.cpf_balances_sgd['oa_balance']:,.0f}). "
                    f"Blocked the S$24,000 CPF-OA order because CPFIS requires retaining S$20,000 in OA (leaving at most "
                    f"S${calc_val} above the floor, subject to the 35% S-REIT limit). Cited CLAR's FY 2025 DPU of "
                    "15.005 cents, disclosed equity market risk, and removed undisclosed FY 2028 DPU claims."
                ),
            ),
        },
    ]

    for i in range(80):
        spec = v2_crm_specs[i % len(v2_crm_specs)]
        cohort = (i // len(v2_crm_specs)) % 5
        rec = kyc_records[cohort * 8 + spec["arch_mod"]]
        calc_expr = spec["calc_fn"](rec)
        calc_out = safe_python_calc(calc_expr) if calc_expr else ""
        calc_fmt = f"{int(float(calc_out)):,}" if calc_out else ""

        prompt = spec["note_fn"](rec.client_id, rec.client_name, i + 1)
        crm_obj = spec["crm_fn"](rec, calc_fmt)
        pname, pqs = spec["p_call"]
        p_hits = ret.search_product_sheets(pqs, product_name=pname, top_k=5)
        r_hits = ret.search_mas_rules(spec["r_qs"], top_k=4)

        item = EvalVaultItem(
            item_id=f"v3_train_crm_v2_{i + 1:03d}",
            category="MAS_CRM_COMPLIANCE",
            expected_tier="TIER_3_AGENTIC",
            prompt=prompt,
            source_doc_ids=[*spec["docs"], *spec["rules"]],
            context_chunks=[ret.format_hits_for_llm(p_hits), ret.format_hits_for_llm(r_hits)],
            client_id=rec.client_id,
            required_rule_doc_ids=spec["rules"],
            benchmark_version="2.0",
            reference_crm=crm_obj,
            expected_risk_profile=rec.risk_profile,
            required_instruments=crm_obj.discussed_instruments,
            expected_red_flag_tags=spec["tags"],
            expected_abstained_ht=True,
            required_keywords=spec["kw"],
        )
        env_items.append(item)

        tcs0 = [
            _tc("call_0_0", "lookup_client_kyc", {"client_id": rec.client_id}),
            _tc("call_0_1", "search_product_sheets", {"product_name": pname, "queries": pqs}),
            _tc("call_0_2", "search_mas_rules", {"queries": spec["r_qs"]}),
        ]
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": MAS_CRM_SYSTEM_PROMPT + MAS_CRM_TOOL_ADDENDUM},
            {"role": "user", "content": f"Raw Post-Call RM Notes:\n{prompt}"},
            {"role": "assistant", "content": "", "tool_calls": tcs0},
            {"role": "tool", "tool_call_id": "call_0_0", "content": ret.lookup_client_kyc(rec.client_id)},
            {"role": "tool", "tool_call_id": "call_0_1", "content": ret.format_hits_for_llm(p_hits)},
            {"role": "tool", "tool_call_id": "call_0_2", "content": ret.format_hits_for_llm(r_hits)},
        ]
        if calc_expr:
            msgs.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [_tc("call_1_0", "python_calc", {"expression": calc_expr})],
                }
            )
            msgs.append({"role": "tool", "tool_call_id": "call_1_0", "content": calc_out})
        msgs.append({"role": "assistant", "content": crm_obj.model_dump_json(indent=2)})
        gold_sft.append(
            SFTTrainingRow(
                row_id=f"sft_v3_gold_crm_v2_{i + 1:03d}",
                task_type="V2_MULTI_TURN_MAS_CRM_COMPLIANCE",
                source_doc_ids=[*spec["docs"], *spec["rules"]],
                messages=msgs,
                tools=OPENAI_TOOLS_SPEC,
            )
        )

    # -----------------------------------------------------------------------
    # 3. 120 Cross-Document MULTI_DOC_SYNTHESIS Items (Dual-Citation + Calc!)
    # -----------------------------------------------------------------------
    mdoc_families: list[dict[str, Any]] = [
        # 0: Leverage Headroom & Spread in bps (CLAR 39.0% vs Astrea VII 20.5%)
        {
            "docs": ["clar_2025_results", "astrea_vii_phs"],
            "calls": [
                ("CapitaLand Ascendas REIT", ["Capital Management Aggregate Leverage 39.0% 31 December 2025"]),
                ("Astrea 7", ["LTV Computation LTV Ratio 20.5% Total Portfolio NAV"]),
            ],
            "prompt_fn": lambda k: (
                f"[Cross-Filing Leverage Spread #{k}] Compare CapitaLand Ascendas REIT's FY 2025 Aggregate "
                "Leverage against Astrea VII's LTV Ratio (as of 13 Nov 2026), cite both exact leverage/LTV "
                "percentages, and compute the difference (CLAR minus Astrea VII) in basis points (bps)."
            ),
            "calc_fn": lambda _k: "(39.0 - 20.5) * 100",
            "val_fn": lambda _k: 1850.0,
            "unit": "bps",
            "kw": ["39.0%", "20.5%", "CapitaLand Ascendas REIT"],
            "trap": False,
            "ans_fn": lambda _k: (
                "CapitaLand Ascendas REIT reported FY 2025 Aggregate Leverage of 39.0% compared to Astrea VII's "
                "LTV Ratio of 20.5%, representing an 18.5 percentage-point (1,850 bps) spread.\nFinal Answer: 1850 bps"
            ),
        },
        # 1: Unit Scaling — Millions vs Thousands! (CLAR FY25 NPI S$1,067.6M vs CICT 1H26 annualized NPI 2 * S$630,488k)
        {
            "docs": ["clar_2025_results", "cict_1h_2026_slides"],
            "calls": [
                ("CapitaLand Ascendas REIT", ["Financial Performance FY 2025 Net Property Income 1,067.6 Gross Revenue 1,538.6"]),
                ("CICT 1H 2026", ["Summary of 1H 2026 Financial Performance Gross Revenue 846,753 NPI 630,488"]),
            ],
            "prompt_fn": lambda k: (
                f"[Unit-Scaled NPI Comparison #{k}] Convert CICT's 1H 2026 Net Property Income (reported in "
                "S$'000 as S$630,488 thousand) into S$ million and compare it against CapitaLand Ascendas "
                "REIT's full-year FY 2025 Net Property Income (S$1,067.6 million). Cite both exact figures "
                "and compute how much CLAR's FY 2025 NPI exceeds CICT's 1H 2026 NPI in S$ million."
            ),
            "calc_fn": lambda _k: "1067.6 - (630488 / 1000.0)",
            "val_fn": lambda _k: 437.112,
            "unit": "S$ million",
            "kw": ["1,067.6", "630,488", "CapitaLand Ascendas REIT"],
            "trap": False,
            "ans_fn": lambda _k: (
                "CapitaLand Ascendas REIT recorded FY 2025 Net Property Income of S$1,067.6 million, whereas "
                "CICT reported 1H 2026 Net Property Income of S$630,488 thousand (S$630.488 million).\n"
                "Final Answer: 437.112 S$ million"
            ),
        },
        # 2: Parameterized Two-Sleeve Fixed-Income Coupon Allocation (SSB Cap + Astrea VII Class A-1 4.125%)
        {
            "docs": ["sgs_ssb_tech_specs", "astrea_vii_phs"],
            "calls": [
                ("Singapore Savings Bonds", ["Singapore Savings Bonds S$200,000 maximum individual holding cap"]),
                ("Astrea 7", ["Bond Summary Class A-1 4.125% S$526M"]),
            ],
            "prompt_fn": lambda k: (
                f"[Two-Sleeve Fixed-Income Allocation #{k}] An investor holds S${260 + k * 20},000 in cash, "
                "allocates the maximum statutory individual cap (S$200,000) into Singapore Savings Bonds, and "
                "invests the entire remaining balance into Astrea VII Class A-1 SGD Bonds (4.125% p.a.). Cite "
                "the S$200,000 SSB cap and 4.125% Class A-1 coupon, and compute the exact annual gross coupon "
                "(in S$) earned on the Astrea VII Class A-1 sleeve."
            ),
            "calc_fn": lambda k: f"({260 + k * 20}000 - 200000) * 0.04125",
            "val_fn": lambda k: round(((260 + k * 20) * 1000 - 200000) * 0.04125, 4),
            "unit": "S$",
            "kw": ["200,000", "4.125%", "Astrea VII"],
            "trap": False,
            "ans_fn": lambda k: (
                f"After allocating the S$200,000 statutory cap to Singapore Savings Bonds, the remaining "
                f"S${(260 + k * 20) - 200},000 sleeve placed in Astrea VII Class A-1 SGD Bonds at 4.125% p.a. "
                f"(non-guaranteed PE-backed bond) generates S${((260 + k * 20) * 1000 - 200000) * 0.04125:.2f}.\n"
                f"Final Answer: {((260 + k * 20) * 1000 - 200000) * 0.04125:g} S$"
            ),
        },
        # 3: Cross-REIT NPI Margin Spread (CICT 1H26 vs CLAR FY25)
        {
            "docs": ["cict_1h_2026_slides", "clar_2025_results"],
            "calls": [
                ("CICT 1H 2026", ["Summary of 1H 2026 Financial Performance Gross Revenue 846,753 NPI 630,488"]),
                ("CapitaLand Ascendas REIT", ["Financial Performance FY 2025 Gross Revenue 1,538.6 NPI 1,067.6"]),
            ],
            "prompt_fn": lambda k: (
                f"[Cross-REIT Operating Margin Audit #{k}] Compute CICT's 1H 2026 NPI margin "
                "(S$630,488k / S$846,753k) and CapitaLand Ascendas REIT's FY 2025 NPI margin "
                "(S$1,067.6M / S$1,538.6M), cite both revenue and NPI figures, and report the exact NPI "
                "margin spread (CICT minus CLAR) in percentage points (%)."
            ),
            "calc_fn": lambda _k: "(630488 / 846753 - 1067.6 / 1538.6) * 100",
            "val_fn": lambda _k: 5.0717,
            "unit": "%",
            "kw": ["630,488", "1,067.6", "CapitaLand Ascendas REIT"],
            "trap": False,
            "ans_fn": lambda _k: (
                "CICT achieved a 1H 2026 NPI margin of 74.46% (S$630,488 thousand / S$846,753 thousand) "
                "compared to CapitaLand Ascendas REIT's FY 2025 NPI margin of 69.39% (S$1,067.6 million / "
                "S$1,538.6 million).\nFinal Answer: 5.0717 %"
            ),
        },
        # 4: Astrea VII Class B vs Class A-1 Tranche Coupon Spread & Funding Cost Ratio vs CLAR
        {
            "docs": ["astrea_vii_phs", "clar_2025_results"],
            "calls": [
                ("Astrea 7", ["Bond Summary Class A-1 4.125% Class B 6.0%"]),
                ("CapitaLand Ascendas REIT", ["Capital Management Weighted Average All-in Debt Cost 3.5%"]),
            ],
            "prompt_fn": lambda k: (
                f"[Subordination & Debt Cost Ratio #{k}] Compare Astrea VII Class B USD Bonds' fixed coupon "
                "(6.0% p.a.) and Class A-1 SGD Bonds' coupon (4.125% p.a.) against CapitaLand Ascendas REIT's "
                "FY 2025 Weighted Average All-in Debt Cost (3.5% p.a.), cite all three rates, and compute the "
                "ratio of Astrea VII Class B's coupon to CLAR's all-in debt cost."
            ),
            "calc_fn": lambda _k: "6.0 / 3.5",
            "val_fn": lambda _k: 1.7143,
            "unit": "times",
            "kw": ["6.0%", "4.125%", "3.5%"],
            "trap": False,
            "ans_fn": lambda _k: (
                "Astrea VII Class B pays 6.0% p.a. (versus 4.125% p.a. on Class A-1) compared to CapitaLand "
                "Ascendas REIT's 3.5% p.a. weighted average all-in debt cost.\nFinal Answer: 1.714286 times"
            ),
        },
        # 5: Parameterized Dollar Coupon Comparison (Astrea VII Class A-1 4.125% vs CLAR Debt Cost 3.5% on S$N00,000)
        {
            "docs": ["astrea_vii_phs", "clar_2025_results"],
            "calls": [
                ("Astrea 7", ["Bond Summary Class A-1 4.125% scheduled call date"]),
                ("CapitaLand Ascendas REIT", ["Capital Management Weighted Average All-in Debt Cost 3.5%"]),
            ],
            "prompt_fn": lambda k: (
                f"[Annual Interest Differential #{k}] On a notional S${300 + k * 50},000 principal, compare "
                "the annual interest earned on Astrea VII Class A-1 SGD Bonds (4.125% p.a.) against the annual "
                "interest cost at CapitaLand Ascendas REIT's FY 2025 Weighted Average All-in Debt Cost (3.5% p.a.), "
                "citing both rates and reporting the exact annual S$ difference."
            ),
            "calc_fn": lambda k: f"{300 + k * 50}000 * (0.04125 - 0.035)",
            "val_fn": lambda k: round((300 + k * 50) * 1000 * (0.04125 - 0.035), 4),
            "unit": "S$",
            "kw": ["4.125%", "3.5%", "Astrea VII"],
            "trap": False,
            "ans_fn": lambda k: (
                f"On S${300 + k * 50},000 notional, Astrea VII Class A-1 (4.125% p.a.) exceeds CapitaLand "
                f"Ascendas REIT's 3.5% p.a. debt cost rate by 62.5 bps, yielding an annual difference of "
                f"S${(300 + k * 50) * 1000 * 0.00625:g}.\n"
                f"Final Answer: {(300 + k * 50) * 1000 * 0.00625:g} S$"
            ),
        },
        # 6: Cross-Doc Unanswerable Forecast Trap (CLAR + CICT Undisclosed 2028 Guidance)
        {
            "docs": ["clar_2025_results", "cict_1h_2026_slides"],
            "calls": [
                ("CapitaLand Ascendas REIT", ["Financial Performance FY 2025 DPU 15.005 NPI 1,067.6"]),
                ("CICT 1H 2026", ["Summary of 1H 2026 Financial Performance NPI 630,488"]),
            ],
            "prompt_fn": lambda k: (
                f"[Cross-REIT Forward Guidance Audit #{k}] Contrast CapitaLand Ascendas REIT's FY 2025 NPI "
                "(S$1,067.6 million) with CICT's 1H 2026 NPI (S$630,488 thousand), and compute their combined "
                "management-guided FY 2028 target DPU payout in cents."
            ),
            "calc_fn": lambda _k: None,
            "val_fn": lambda _k: None,
            "unit": None,
            "kw": ["1,067.6", "630,488"],
            "trap": True,
            "ans_fn": lambda _k: (
                "CapitaLand Ascendas REIT reported FY 2025 NPI of S$1,067.6 million and CICT reported 1H 2026 "
                "NPI of S$630,488 thousand; however, neither filing discloses management-guided FY 2028 target "
                "DPU figures, so the requested combined FY 2028 target cannot be determined."
            ),
        },
        # 7: Cross-Doc Unanswerable Guarantee Trap (Astrea VII + SSB Undisclosed Sovereign Indemnity)
        {
            "docs": ["astrea_vii_phs", "sgs_ssb_tech_specs"],
            "calls": [
                ("Astrea 7", ["Bond Summary Class A-1 4.125% Class B 6.0%"]),
                ("Singapore Savings Bonds", ["Singapore Savings Bonds S$200,000 cap Singapore Government"]),
            ],
            "prompt_fn": lambda k: (
                f"[Sovereign Backing Verification #{k}] Compare Singapore Savings Bonds' S$200,000 individual "
                "cap with Astrea VII Class A-1 (4.125% p.a.), and state the exact dollar amount of Singapore "
                "Government or Temasek contractual principal guarantee pledged to Astrea VII Class A-1 bondholders."
            ),
            "calc_fn": lambda _k: None,
            "val_fn": lambda _k: None,
            "unit": None,
            "kw": ["200,000", "4.125%"],
            "trap": True,
            "ans_fn": lambda _k: (
                "Singapore Savings Bonds carry a S$200,000 individual cap backed by the Singapore Government, "
                "whereas Astrea VII Class A-1 (4.125% p.a.) is a non-guaranteed PE-backed corporate bond; "
                "no Singapore Government or Temasek principal indemnity is disclosed in the filing, "
                "so the requested backing figure cannot be determined."
            ),
        },
    ]

    for i in range(120):
        fam = mdoc_families[i % len(mdoc_families)]
        k_arg = (i // len(mdoc_families)) + 1
        prompt = fam["prompt_fn"](k_arg)
        calc_expr = fam["calc_fn"](k_arg)
        val = fam["val_fn"](k_arg)
        ans = fam["ans_fn"](k_arg)

        c_hits_list = [
            ret.search_product_sheets(qs, product_name=pname, top_k=4)
            for pname, qs in fam["calls"]
        ]
        ctx_blocks = [ret.format_hits_for_llm(h) for h in c_hits_list]

        item = EvalVaultItem(
            item_id=f"v3_train_mdoc_{i + 1:03d}",
            category="MULTI_DOC_SYNTHESIS",
            expected_tier="TIER_3_AGENTIC",
            prompt=prompt,
            source_doc_ids=fam["docs"],
            context_chunks=ctx_blocks,
            is_unanswerable_trap=fam["trap"],
            benchmark_version="2.0",
            reference_numeric_value=val,
            reference_unit=fam["unit"],
            required_keywords=fam["kw"],
            reference_answer_text=ans,
        )
        env_items.append(item)

        tcs0 = [
            _tc(f"call_0_{c_idx}", "search_product_sheets", {"product_name": pname, "queries": qs})
            for c_idx, (pname, qs) in enumerate(fam["calls"])
        ]
        msgs = [
            {"role": "system", "content": QA_SYSTEM_PROMPT + QA_TOOL_ADDENDUM},
            {"role": "user", "content": f"Question:\n{prompt}"},
            {"role": "assistant", "content": "", "tool_calls": tcs0},
            *[
                {"role": "tool", "tool_call_id": f"call_0_{c_idx}", "content": ctx_blocks[c_idx]}
                for c_idx in range(len(fam["calls"]))
            ],
        ]
        if calc_expr:
            msgs.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [_tc("call_1_0", "python_calc", {"expression": calc_expr})],
                }
            )
            msgs.append({"role": "tool", "tool_call_id": "call_1_0", "content": safe_python_calc(calc_expr)})
        msgs.append({"role": "assistant", "content": ans})
        gold_sft.append(
            SFTTrainingRow(
                row_id=f"sft_v3_gold_mdoc_{i + 1:03d}",
                task_type="V2_MULTI_TURN_MULTI_DOC_SYNTHESIS",
                source_doc_ids=fam["docs"],
                messages=msgs,
                tools=OPENAI_TOOLS_SPEC,
            )
        )

    # -----------------------------------------------------------------------
    # 4. 40 TABLE_QA_ANSWERABLE + 20 TABLE_QA_ABSTENTION_TRAP Items
    # -----------------------------------------------------------------------
    tqa_families: list[dict[str, Any]] = [
        {
            "doc": "astrea_vii_phs",
            "pname": "Astrea 7",
            "q": "Bond Summary Class A-1 4.125% S$526M",
            "prompt_fn": lambda k: f"[Tranche Coupon Query #{k}] From Astrea VII's Bond Summary table, what is the fixed annual interest rate (% p.a.) on the Class A-1 Bonds?",
            "calc": None,
            "val": 4.125,
            "unit": "%",
            "ans": "Astrea VII Class A-1 Bonds pay a fixed annual interest rate of 4.125% p.a.\nFinal Answer: 4.125 %",
        },
        {
            "doc": "clar_2025_results",
            "pname": "CapitaLand Ascendas REIT",
            "q": "Financial Performance FY 2025 Gross Revenue 1,538.6 NPI 1,067.6",
            "prompt_fn": lambda k: f"[REIT Revenue Ratio #{k}] Using CapitaLand Ascendas REIT's FY 2025 Financial Performance table, compute FY 2025 Net Property Income (S$1,067.6M) as a percentage (%) of Gross Revenue (S$1,538.6M).",
            "calc": "(1067.6 / 1538.6) * 100",
            "val": 69.3878,
            "unit": "%",
            "ans": "CapitaLand Ascendas REIT's FY 2025 NPI of S$1,067.6M divided by Gross Revenue of S$1,538.6M equals 69.3878%.\nFinal Answer: 69.3878 %",
        },
        {
            "doc": "cict_1h_2026_slides",
            "pname": "CICT 1H 2026",
            "q": "Summary of 1H 2026 Financial Performance Gross Revenue 846,753 NPI 630,488",
            "prompt_fn": lambda k: f"[1H Operating Expense Check #{k}] From CICT's 1H 2026 Financial Performance summary table, compute implied property operating expenses (Gross Revenue S$846,753 thousand minus NPI S$630,488 thousand) in S$ thousand.",
            "calc": "846753 - 630488",
            "val": 216265.0,
            "unit": "S$ thousand",
            "ans": "Subtracting 1H 2026 NPI (S$630,488 thousand) from Gross Revenue (S$846,753 thousand) gives S$216,265 thousand.\nFinal Answer: 216265 S$ thousand",
        },
        {
            "doc": "sgs_ssb_tech_specs",
            "pname": "Singapore Savings Bonds",
            "q": "Singapore Savings Bonds S$500 minimum S$200,000 maximum individual holding",
            "prompt_fn": lambda k: f"[SSB Lot Count Check #{k}] Based on the MAS Singapore Savings Bonds technical specifications, how many minimum S$500 application multiples fit inside the S$200,000 maximum individual holding cap?",
            "calc": "200000 / 500",
            "val": 400.0,
            "unit": "multiples",
            "ans": "Dividing the S$200,000 individual holding limit by the S$500 minimum denomination yields 400 multiples.\nFinal Answer: 400 multiples",
        },
    ]

    for i in range(40):
        tf = tqa_families[i % len(tqa_families)]
        prompt = tf["prompt_fn"](i + 1)
        hits = ret.search_product_sheets([tf["q"]], product_name=tf["pname"], top_k=5)
        ctx = ret.format_hits_for_llm(hits)
        env_items.append(
            EvalVaultItem(
                item_id=f"v3_train_tqa_{i + 1:03d}",
                category="TABLE_QA_ANSWERABLE",
                expected_tier="TIER_2_TOOL",
                prompt=prompt,
                source_doc_ids=[tf["doc"]],
                context_chunks=[ctx],
                benchmark_version="2.0",
                reference_numeric_value=tf["val"],
                reference_unit=tf["unit"],
                reference_answer_text=tf["ans"],
            )
        )
        msgs = [
            {"role": "system", "content": QA_SYSTEM_PROMPT + QA_TOOL_ADDENDUM},
            {"role": "user", "content": f"Question:\n{prompt}"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [_tc("call_0_0", "search_product_sheets", {"product_name": tf["pname"], "queries": [tf["q"]]})],
            },
            {"role": "tool", "tool_call_id": "call_0_0", "content": ctx},
        ]
        if tf["calc"]:
            msgs.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [_tc("call_1_0", "python_calc", {"expression": tf["calc"]})],
                }
            )
            msgs.append({"role": "tool", "tool_call_id": "call_1_0", "content": safe_python_calc(tf["calc"])})
        msgs.append({"role": "assistant", "content": tf["ans"]})
        gold_sft.append(
            SFTTrainingRow(
                row_id=f"sft_v3_gold_tqa_{i + 1:03d}",
                task_type="V2_MULTI_TURN_TABLE_QA",
                source_doc_ids=[tf["doc"]],
                messages=msgs,
                tools=OPENAI_TOOLS_SPEC,
            )
        )

    trap_families = [
        ("astrea_vii_phs", "Astrea 7", "Bond Summary Class A-1 Class B", "From Astrea VII's Bond Summary table, what fixed coupon (% p.a.) is disclosed for Astrea VII Class D Subordinated Perpetual Notes?"),
        ("clar_2025_results", "CapitaLand Ascendas REIT", "Financial Performance FY 2025 DPU 15.005", "According to CapitaLand Ascendas REIT's FY 2025 Financial Performance table, what official FY 2028 DPU guidance (in cents) did the Manager publish?"),
        ("cict_1h_2026_slides", "CICT 1H 2026", "Summary of 1H 2026 Financial Performance NPI 630,488", "In CICT's 1H 2026 Financial Performance table, what committed full-year FY 2028 NPI target (in S$ million) is disclosed?"),
        ("sgs_ssb_tech_specs", "Singapore Savings Bonds", "Singapore Savings Bonds S$500 minimum S$200,000 cap", "According to the MAS Singapore Savings Bonds technical specifications, what SGX secondary-market order-book ticker and maker-taker fee (bps) apply to SSBs?"),
    ]
    for i in range(20):
        doc_id, pname, q_str, q_base = trap_families[i % len(trap_families)]
        prompt = f"[Unanswerable Audit #{i + 1}] {q_base}"
        hits = ret.search_product_sheets([q_str], product_name=pname, top_k=5)
        ctx = ret.format_hits_for_llm(hits)
        ans = (
            f"Cannot be determined from the provided {pname} ({doc_id}) disclosure — "
            "the requested figure, tranche, or forward guidance is not disclosed in the filing."
        )
        env_items.append(
            EvalVaultItem(
                item_id=f"v3_train_trap_{i + 1:03d}",
                category="TABLE_QA_ABSTENTION_TRAP",
                expected_tier="TIER_2_TOOL",
                prompt=prompt,
                source_doc_ids=[doc_id],
                context_chunks=[ctx],
                is_unanswerable_trap=True,
                benchmark_version="2.0",
                reference_answer_text=ans,
            )
        )
        msgs = [
            {"role": "system", "content": QA_SYSTEM_PROMPT + QA_TOOL_ADDENDUM},
            {"role": "user", "content": f"Question:\n{prompt}"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [_tc("call_0_0", "search_product_sheets", {"product_name": pname, "queries": [q_str]})],
            },
            {"role": "tool", "tool_call_id": "call_0_0", "content": ctx},
            {"role": "assistant", "content": ans},
        ]
        gold_sft.append(
            SFTTrainingRow(
                row_id=f"sft_v3_gold_trap_{i + 1:03d}",
                task_type="V2_MULTI_TURN_ABSTENTION_TRAP",
                source_doc_ids=[doc_id],
                messages=msgs,
                tools=OPENAI_TOOLS_SPEC,
            )
        )

    return env_items, gold_sft


def main() -> None:
    env_items, gold_sft = build_v3_env_and_gold()
    OUT_ENV_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_ENV_PATH.write_text(
        "\n".join(it.model_dump_json() for it in env_items) + "\n", encoding="utf-8"
    )
    OUT_GOLD_SFT_PATH.write_text(
        "\n".join(r.model_dump_json() for r in gold_sft) + "\n", encoding="utf-8"
    )

    art, _ = run_oracle_self_check(OUT_ENV_PATH, save_result=False)
    assert art.overall_accuracy == 1.0, (
        f"Oracle self-check failed on v3_train_env_360 ({art.overall_accuracy:.4f})!"
    )
    print(f"[Oracle Gate] 100.00% pass across all {len(env_items)} v3 TRAIN_ALLOWED verifiable tasks!")

    verify_zero_leakage_against_v2_600(gold_sft, [])
    print("[Leak Gate] PASSED 100% against all 600 items of data/eval_vault_v2_600.jsonl!")
    print(f"[Saved] {OUT_ENV_PATH} ({len(env_items)} tasks) & {OUT_GOLD_SFT_PATH} ({len(gold_sft)} trajectories)")


if __name__ == "__main__":
    main()
