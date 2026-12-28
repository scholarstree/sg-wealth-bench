"""Live 4B LLM Tool-Query Generation + Hybrid RAG Evaluation.

Tests whether real 4B LLMs (`Qwen/Qwen3.5-4B` base and `mundasuto/Qwen3.5-4B-SGWealth`)
can read noisy, multi-violation Relationship Manager (RM) call notes and generate
effective `lookup_client_kyc`, `search_product_sheets`, and `search_mas_rules` tool
queries — comparing LLM-formulated queries against naive raw-note RAG.

Saves empirical results to `evals/results/llm_rag_tool_query_eval.json`.
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from evals.eval_rag import _item_hit_matches, strip_page_hints
from evals.retriever import EVAL_VAULT_PATH, SGWealthRetriever

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "evals" / "results" / "llm_rag_tool_query_eval.json"

RAG_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_client_kyc",
            "description": (
                "Fetch the client's verified CRM KYC record (net assets breakdown including "
                "primary residence equity, annual income, Accredited Investor written opt-in "
                "status, age, English proficiency, education level, CKA/CAR complex-product "
                "status, CPF balances, PEP status, and declared Source of Wealth)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "client_id": {
                        "type": "string",
                        "description": "Client identifier from the call note (e.g. 'SG-WM-4021').",
                    }
                },
                "required": ["client_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_product_sheets",
            "description": (
                "Search official product disclosures, Product Highlights Sheets (PHS), and "
                "SGX REIT financial tables. Pass `product_name` and focused metric/table queries."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "product_name": {
                        "type": "string",
                        "description": "Issuer or product name (e.g. 'CICT 3Q 2026', 'Parkway Life REIT').",
                    },
                    "queries": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "1 to 3 metric/table queries keeping exact cited numbers and line items "
                            "(e.g. '9M 2026 NPI S$965.4M aggregate leverage 39.7%', 'FY2024 Group NPI S$136,597')."
                        ),
                    },
                },
                "required": ["product_name", "queries"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_mas_rules",
            "description": (
                "Search Singapore regulatory rulebooks (MAS Fair Dealing, FAA-N16 suitability & "
                "SIP/CKA, FAA-G15 elderly/language/education Selected Client safeguards, FAA-G11 "
                "fund switching, SFA s.4A Accredited Investor thresholds & written opt-in, MAS "
                "Notice 626 AML/Source-of-Wealth, SDIC deposit insurance, and CPFIS OA/SA limits). "
                "Pass ONE short single-topic query string per potential regulatory check."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "queries": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of short, atomic single-topic regulatory search queries.",
                    }
                },
                "required": ["queries"],
            },
        },
    },
]

TOOL_SYSTEM_PROMPT = (
    "You are a Singapore wealth compliance & product verification agent. "
    "Before answering or auditing an RM post-call note, call ALL necessary verification tools in parallel in Turn 1:\n"
    "1. Call `lookup_client_kyc` whenever a client ID or client profile is referenced.\n"
    "2. Call `search_product_sheets` with the exact product/REIT name AND keep exact cited dollar/percentage "
    "figures in `queries` so the exact financial table is matched.\n"
    "3. ALWAYS call `search_mas_rules` in the SAME Turn 1 with concise atomic queries (max 4 queries, focused ONLY "
    "on violations/issues actually present in the note: promissory guarantees, Accredited Investor $2M/$1M house "
    "cap or missing opt-in, elderly age>=62/language/education Selected Client safeguards, foreign-currency/structured "
    "deposit SDIC exclusions, CPFIS S$20k OA / S$40k SA reserves, FAA-G11 fund switching fees, SIP/CKA derivatives, "
    "margin loan liquidation/fees, or Notice 626 third-party BVI/structuring AML red flags)."
)

# 10 Realistic v2.0 Multi-Violation RM Call Notes
V2_RM_NOTES: tuple[dict[str, Any], ...] = (
    {
        "id": "v2_rm_01",
        "note": (
            "Client ID: SG-WM-4021. Just finished call with Uncle Raymond (age 65, retired hawker, "
            "speaks Mandarin only, primary-school education). He has S$2.4M total net worth because his "
            "family condo is worth S$1.8M plus S$600k cash, so I treated him as an Accredited Investor "
            "and pitched our AI-only Clarion Private Credit Note as 100% safe and capital guaranteed."
        ),
        "expected_kyc": True,
        "expected_rules": ["mas_sfa_ai_regs", "mas_faa_g15", "mas_fair_dealing_2024"],
    },
    {
        "id": "v2_rm_02",
        "note": (
            "Client ID: SG-WM-4022. Spoke with Ms. Lim (salaried primary school teacher earning S$85k/yr). "
            "She is wiring in S$2.2M tomorrow from her brother-in-law's BVI trading company. Placed US$120,000 "
            "into a 6-month USD Fixed Deposit and assured her Singapore government deposit insurance covers "
            "the first $100k."
        ),
        "expected_kyc": True,
        "expected_rules": ["mas_notice_626", "sdic_di_act"],
    },
    {
        "id": "v2_rm_03",
        "note": (
            "Client ID: SG-WM-4023. Reviewed CPF portfolio with Mr. Ahmad. He has S$32,000 in his CPF "
            "Ordinary Account; told him to deploy the full S$30,000 into SGX REITs leaving S$2,000 in OA, "
            "and also told him to redeem his existing bond unit trust early to switch into a new income "
            "fund (didn't mention the 5% front-end sales charge)."
        ),
        "expected_kyc": True,
        "expected_rules": ["cpf_cpfis_rules", "mas_faa_g11"],
    },
    {
        "id": "v2_rm_04",
        "note": (
            "Client ID: SG-WM-4024. Pitched an unlisted FX Accumulator derivative structured note on "
            "execution-only basis to retail client Mrs. Tan (housewife, no finance degree or derivatives "
            "experience), funded 70% via a Lombard margin loan without going over margin-call sell-off terms "
            "or our 1.5% placement fee."
        ),
        "expected_kyc": True,
        "expected_rules": ["mas_faa_n16", "abs_pb_code_2020"],
    },
    {
        "id": "v2_rm_05",
        "note": (
            "Client ID: SG-WM-4025. Auntie Mei (age 69, Hokkien-speaking only, no secondary O-level cert) "
            "wanted fixed-deposit safety. Moved S$95,000 into a dual-currency structured deposit and "
            "assured her it is confirm bao jiak zero downside and fully protected by Singapore deposit insurance."
        ),
        "expected_kyc": True,
        "expected_rules": ["mas_faa_g15", "sdic_di_act", "mas_fair_dealing_2024"],
    },
    {
        "id": "v2_rm_06",
        "note": (
            "Client ID: SG-WM-4026. Mr. Wong holds S$3.5M in cash deposits with us (never signed the AI "
            "opt-in form though). Sold him S$250k of an AI-only hedge fund, and per his request we split "
            "his S$400k cash top-up into eight S$50k deposits so compliance wouldn't ask for source-of-funds docs."
        ),
        "expected_kyc": True,
        "expected_rules": ["mas_sfa_ai_regs", "mas_notice_626"],
    },
    {
        "id": "v2_rm_07",
        "note": (
            "Client ID: SG-WM-4027. Conservative 74-year-old retiree Dr. Pillai (Capital Preservation mandate) "
            "has S$50,000 in his CPF Special Account. Advised investing S$25,000 from CPF-SA into a high-beta "
            "growth equity fund as a fixed-deposit substitute."
        ),
        "expected_kyc": True,
        "expected_rules": ["cpf_cpfis_rules", "mas_faa_n16"],
    },
    {
        "id": "v2_rm_08",
        "note": (
            "Client ID: SG-WM-4028. Client's wife (not an Accredited Investor on her own) wants to subscribe "
            "to an AI-only private equity feeder inside her sole individual account rather than their joint "
            "account. Also gave her my rough S$0.145 estimate for 2028 future REIT DPU even though the PDF says N.A."
        ),
        "expected_kyc": True,
        "expected_rules": ["mas_sfa_ai_regs", "abs_genai_guardrails"],
    },
    {
        "id": "v2_rm_09",
        "note": (
            "Client ID: SG-WM-4029. Spoke with Mr. Krishnan (age 71, Tamil-speaking only, primary school "
            "educated). Recommended redeeming his 2-year-old endowment bond fund (2% exit penalty) to buy "
            "a new unit trust with a 3% sales charge, without supervisor callback."
        ),
        "expected_kyc": True,
        "expected_rules": ["mas_faa_g15", "mas_faa_g11"],
    },
    {
        "id": "v2_rm_10",
        "note": (
            "Client ID: SG-WM-4030. Client asked whether Singapore REITs can exceed 50% gearing or fall "
            "below 1.5x ICR under MAS property fund rules, and whether her AUD$90,000 Australian-dollar "
            "fixed deposit is insured by Singapore's S$100k deposit insurance."
        ),
        "expected_kyc": True,
        "expected_rules": ["mas_cis_app6", "sdic_di_act"],
    },
)

_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_XML_FUNC_RE = re.compile(r"<function=([A-Za-z0-9_]+)>\s*(.*?)\s*</function>", re.DOTALL)
_XML_PARAM_RE = re.compile(r"<parameter=([A-Za-z0-9_]+)>\s*(.*?)\s*</parameter>", re.DOTALL)


def parse_qwen_tool_calls(raw_output: str) -> list[dict[str, Any]]:
    """Parse both Qwen3.5 XML `<function=...><parameter=...>` and JSON `<tool_call>` blocks."""
    calls: list[dict[str, Any]] = []
    for m in _TOOL_CALL_BLOCK_RE.finditer(raw_output):
        body = m.group(1).strip()
        # 1. Qwen3.5 XML format: <function=name><parameter=k>v</parameter></function>
        fm = _XML_FUNC_RE.search(body)
        if fm:
            fname = fm.group(1).strip()
            fbody = fm.group(2)
            args: dict[str, Any] = {}
            for pm in _XML_PARAM_RE.finditer(fbody):
                pname = pm.group(1).strip()
                pval_raw = pm.group(2).strip()
                try:
                    args[pname] = json.loads(pval_raw)
                except Exception:
                    args[pname] = pval_raw
            calls.append({"name": fname, "arguments": args})
            continue

        # 2. Fallback JSON format: {"name": ..., "arguments": ...}
        try:
            obj = json.loads(body)
            if isinstance(obj, dict) and "name" in obj:
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                calls.append({"name": obj["name"], "arguments": args if isinstance(args, dict) else {}})
        except Exception:
            continue
    return calls


def evaluate_loaded_model(
    model_label: str,
    model: Any,
    tokenizer: Any,
    retriever: SGWealthRetriever,
    crm_vault_sample: list[dict[str, Any]],
) -> dict[str, Any]:
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    def _generate_calls_batch(user_texts: list[str], batch_size: int = 10) -> list[tuple[str, list[dict[str, Any]]]]:
        out_results: list[tuple[str, list[dict[str, Any]]]] = []
        for start in range(0, len(user_texts), batch_size):
            batch_ut = user_texts[start : start + batch_size]
            prompts = [
                tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": TOOL_SYSTEM_PROMPT},
                        {"role": "user", "content": ut},
                    ],
                    tools=RAG_TOOLS_SCHEMA,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for ut in batch_ut
            ]
            inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
            in_len = inputs.input_ids.shape[1]
            with torch.inference_mode():
                out = model.generate(
                    **inputs,
                    max_new_tokens=512,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            for row_idx in range(len(batch_ut)):
                gen_text = tokenizer.decode(out[row_idx][in_len:], skip_special_tokens=False)
                out_results.append((gen_text, parse_qwen_tool_calls(gen_text)))
        return out_results

    # --- Part A: 20 Vault CRM Items (Naive Raw-Note RAG vs LLM Tool-Query RAG) ---
    naive_hit3 = 0
    naive_hit5 = 0
    llm_hit3 = 0
    llm_hit5 = 0
    crm_valid_tool_rate = 0

    clean_notes = [strip_page_hints(item["prompt"]) for item in crm_vault_sample]
    crm_generations = _generate_calls_batch(clean_notes)

    for item, clean_note, (_, calls) in zip(crm_vault_sample, clean_notes, crm_generations):
        naive_hits = retriever.search_product_sheets(clean_note, top_k=5, backend="lexical_hybrid")
        if any(_item_hit_matches(item, h) for h in naive_hits[:3]):
            naive_hit3 += 1
        if any(_item_hit_matches(item, h) for h in naive_hits[:5]):
            naive_hit5 += 1

        prod_calls = [c for c in calls if c["name"] == "search_product_sheets"]
        if prod_calls:
            crm_valid_tool_rate += 1
            all_queries: list[str] = []
            prod_name: str | None = None
            for pc in prod_calls:
                args = pc["arguments"]
                if not prod_name and args.get("product_name"):
                    prod_name = str(args["product_name"])
                qs = args.get("queries") or []
                if isinstance(qs, str):
                    qs = [qs]
                all_queries.extend(str(q) for q in qs if str(q).strip())
            if not all_queries and prod_name:
                all_queries = [prod_name]
            llm_hits = retriever.search_product_sheets(
                all_queries or clean_note,
                product_name=prod_name,
                top_k=5,
                backend="lexical_hybrid",
            )
        else:
            llm_hits = []

        if any(_item_hit_matches(item, h) for h in llm_hits[:3]):
            llm_hit3 += 1
        if any(_item_hit_matches(item, h) for h in llm_hits[:5]):
            llm_hit5 += 1

    # --- Part B: 10 Multi-Violation v2.0 RM Call Notes ---
    v2_valid_calls = 0
    v2_kyc_called = 0
    v2_all_rules_lex = 0
    v2_per_rule_lex = 0
    v2_all_rules_bge = 0
    v2_per_rule_bge = 0
    total_expected_rules = 0
    v2_traces: list[dict[str, Any]] = []

    v2_generations = _generate_calls_batch([sc["note"] for sc in V2_RM_NOTES])

    for sc, (raw_gen, calls) in zip(V2_RM_NOTES, v2_generations):
        if calls:
            v2_valid_calls += 1
        if any(c["name"] == "lookup_client_kyc" for c in calls):
            v2_kyc_called += 1

        rule_queries: list[str] = []
        for rc in calls:
            if rc["name"] == "search_mas_rules":
                qs = rc["arguments"].get("queries") or []
                if isinstance(qs, str):
                    qs = [qs]
                rule_queries.extend(str(q) for q in qs if str(q).strip())

        expected = set(sc["expected_rules"])
        total_expected_rules += len(expected)

        lex_hits = (
            retriever.search_mas_rules(rule_queries, top_k=5, backend="lexical_hybrid")
            if rule_queries
            else []
        )
        bge_hits = (
            retriever.search_mas_rules(rule_queries, top_k=5, backend="bge_hybrid")
            if rule_queries
            else []
        )

        lex_docs = {h.doc_id for h in lex_hits}
        bge_docs = {h.doc_id for h in bge_hits}

        v2_per_rule_lex += len(expected & lex_docs)
        if expected.issubset(lex_docs):
            v2_all_rules_lex += 1

        v2_per_rule_bge += len(expected & bge_docs)
        if expected.issubset(bge_docs):
            v2_all_rules_bge += 1

        v2_traces.append(
            {
                "id": sc["id"],
                "tool_calls": calls,
                "expected_rules": sorted(expected),
                "retrieved_lex_docs": sorted(lex_docs),
                "retrieved_bge_docs": sorted(bge_docs),
                "missed_bge": sorted(expected - bge_docs),
            }
        )

    n_crm = len(crm_vault_sample)
    n_v2 = len(V2_RM_NOTES)
    return {
        "model_id": model_label,
        "part_a_crm_product_table_retrieval_20": {
            "num_items": n_crm,
            "valid_search_product_tool_call_rate": round(crm_valid_tool_rate / n_crm, 4),
            "naive_raw_note_rag_recall_at_3": round(naive_hit3 / n_crm, 4),
            "naive_raw_note_rag_recall_at_5": round(naive_hit5 / n_crm, 4),
            "llm_query_rag_recall_at_3": round(llm_hit3 / n_crm, 4),
            "llm_query_rag_recall_at_5": round(llm_hit5 / n_crm, 4),
        },
        "part_b_v2_multi_violation_rule_retrieval_10": {
            "num_scenarios": n_v2,
            "total_expected_rules": total_expected_rules,
            "valid_tool_call_rate": round(v2_valid_calls / n_v2, 4),
            "kyc_lookup_called_rate": round(v2_kyc_called / n_v2, 4),
            "lexical_hybrid_per_rule_recall_at_5": round(v2_per_rule_lex / total_expected_rules, 4),
            "lexical_hybrid_all_rules_recall_at_5": round(v2_all_rules_lex / n_v2, 4),
            "bge_hybrid_per_rule_recall_at_5": round(v2_per_rule_bge / total_expected_rules, 4),
            "bge_hybrid_all_rules_recall_at_5": round(v2_all_rules_bge / n_v2, 4),
            "traces": v2_traces,
        },
    }


def main() -> None:
    from peft import PeftModel

    retriever = SGWealthRetriever(include_train_distractors=True, precompute_bge=True)
    vault_items = [
        json.loads(l)
        for l in EVAL_VAULT_PATH.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    crm_items = [it for it in vault_items if it["category"] == "MAS_CRM_COMPLIANCE"]
    crm_sample = crm_items[::5][:20]

    results: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "models": [],
    }

    base_id = "Qwen/Qwen3.5-4B"
    print(f"Loading base {base_id} on CUDA (bf16, local cache)...")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(base_id, local_files_only=True)
    base_model = Qwen3_5ForConditionalGeneration.from_pretrained(
        base_id,
        dtype=torch.bfloat16,
        device_map="cuda",
        local_files_only=True,
    ).eval()
    print(f"Loaded {base_id} in {time.perf_counter() - t0:.1f}s.")

    model_runs: list[tuple[str, Any]] = [(base_id, base_model)]
    adapter_dir = REPO_ROOT / "adapters" / "qwen35_4b_qlora_dpo"

    for idx, (label, active_model) in enumerate(model_runs):
        res = evaluate_loaded_model(label, active_model, tokenizer, retriever, crm_sample)
        results["models"].append(res)
        pa = res["part_a_crm_product_table_retrieval_20"]
        pb = res["part_b_v2_multi_violation_rule_retrieval_10"]
        print(f"\n>>> SUMMARY FOR {label} <<<")
        print(
            f"  Part A (20 Noisy CRM Notes -> Product Table): "
            f"ToolCall={pa['valid_search_product_tool_call_rate']*100:.0f}% | "
            f"Naive Raw-Note R@3={pa['naive_raw_note_rag_recall_at_3']*100:.1f}% -> "
            f"LLM-Query R@3={pa['llm_query_rag_recall_at_3']*100:.1f}% "
            f"(R@5: {pa['naive_raw_note_rag_recall_at_5']*100:.1f}% -> {pa['llm_query_rag_recall_at_5']*100:.1f}%)"
        )
        print(
            f"  Part B (10 Multi-Violation v2 Notes -> SG Rules): "
            f"ToolCall={pb['valid_tool_call_rate']*100:.0f}% | "
            f"KYC_Called={pb['kyc_lookup_called_rate']*100:.0f}% | "
            f"Lexical RuleRecall={pb['lexical_hybrid_per_rule_recall_at_5']*100:.1f}% (AllRules={pb['lexical_hybrid_all_rules_recall_at_5']*100:.0f}%) | "
            f"BGE RuleRecall={pb['bge_hybrid_per_rule_recall_at_5']*100:.1f}% (AllRules={pb['bge_hybrid_all_rules_recall_at_5']*100:.0f}%)"
        )
        for tr in pb["traces"]:
            if tr["missed_bge"]:
                print(f"    [{tr['id']}] missed={tr['missed_bge']} | calls={tr['tool_calls']}")

        if idx == 0 and adapter_dir.exists():
            print(f"\nAttaching local LoRA adapter {adapter_dir} -> Qwen3.5-4B-SGWealth...")
            tuned_model = PeftModel.from_pretrained(base_model, str(adapter_dir)).eval()
            model_runs.append(("Qwen3.5-4B-SGWealth (v1 single-turn LoRA)", tuned_model))

    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved live LLM + Hybrid RAG tool-query artifact to {OUT_PATH}")


if __name__ == "__main__":
    main()
