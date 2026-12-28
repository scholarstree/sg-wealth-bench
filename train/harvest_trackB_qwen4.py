"""Harvest Verifier-Filtered Same-Family Apache-2.0 `qwen/qwen4-35b-a3b` Trajectories (Track B)
and Assemble Both Zero-Leakage v3 Seed Datasets (`Track A` Zero-Teacher vs `Track B` Qwen4-Distill).

Strict Physical Isolation:
  - Uses `SGWealthRetriever(train_only_corpus=True, kyc_path=TRAIN_KYC_PATH)` so the OpenRouter
    teacher (`qwen/qwen4-35b-a3b`) can NEVER retrieve any `EVAL_ONLY` document or eval KYC record.
  - Every harvested multi-turn trajectory is graded by `grade_item()` (`evals/graders.py`) and
    checked by `verify_zero_leakage_against_v2_600()` (`0` holdout markers, `0` 13-gram overlap).
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import time
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from baselines.run_openrouter_qwen_large import OPENROUTER_BASE_URL, load_allowed_key_pool
from evals.graders import grade_item
from evals.retriever import SGWealthRetriever
from evals.run_eval import (
    DEFAULT_MAX_TOOL_TURNS,
    MAS_CRM_SYSTEM_PROMPT,
    MAS_CRM_TOOL_ADDENDUM,
    OPENAI_TOOLS_SPEC,
    QA_SYSTEM_PROMPT,
    QA_TOOL_ADDENDUM,
    _stream_single_completion,
    extract_json_payload,
    load_eval_vault,
    safe_python_calc,
)
from schemas.contracts import EvalVaultItem, PostCallCRMExtraction, SFTTrainingRow
from train.build_v3_env import OUT_ENV_PATH, OUT_GOLD_SFT_PATH
from train.synthesize_v2_dataset import (
    OUT_SFT_TRAIN_V2,
    TRAIN_KYC_PATH,
    V1_SFT_TRAIN_PATH,
    verify_zero_leakage_against_v2_600,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_TRACK_A_SFT = REPO_ROOT / "train" / "data" / "sft_v3_trackA_seed.jsonl"
OUT_TRACK_B_SFT = REPO_ROOT / "train" / "data" / "sft_v3_trackB_qwen4.jsonl"
OUT_HARVEST_STATS = REPO_ROOT / "train" / "data" / "v3_trackB_harvest_stats.json"


async def _rollout_teacher_on_train_item(
    item: EvalVaultItem,
    *,
    client: AsyncOpenAI,
    retriever: SGWealthRetriever,
    model_id: str = "qwen/qwen4-35b-a3b",
    temperature: float = 0.0,
    max_tokens: int = 1800,
) -> tuple[bool, SFTTrainingRow | None, str]:
    """Execute one multi-turn teacher rollout strictly against `train_only_corpus=True` RAG."""
    is_v2_crm = item.category == "MAS_CRM_COMPLIANCE" and item.benchmark_version == "2.0"
    use_tools = item.category != "MAS_CRM_COMPLIANCE" or is_v2_crm
    use_guided_json = item.category == "MAS_CRM_COMPLIANCE"

    if item.category == "MAS_CRM_COMPLIANCE":
        if use_tools:
            messages: list[dict[str, Any]] = [
                {
                    "role": "system",
                    "content": MAS_CRM_SYSTEM_PROMPT
                    + MAS_CRM_TOOL_ADDENDUM
                    + "\nKeep JSON values concise and factual (under 700 tokens total).",
                },
                {"role": "user", "content": f"Raw Post-Call RM Notes:\n{item.prompt}"},
            ]
        else:
            ctx_str = "\n\n---\n\n".join(item.context_chunks)
            messages = [
                {
                    "role": "system",
                    "content": MAS_CRM_SYSTEM_PROMPT
                    + "\nKeep JSON values concise and factual (under 700 tokens total).",
                },
                {
                    "role": "user",
                    "content": f"Grounded Filing & Regulatory Context:\n{ctx_str}\n\nRaw Post-Call RM Notes:\n{item.prompt}",
                },
            ]
    else:
        messages = [
            {"role": "system", "content": QA_SYSTEM_PROMPT + QA_TOOL_ADDENDUM},
            {"role": "user", "content": f"Question:\n{item.prompt}"},
        ]

    # Build clean training messages (without the extra conciseness hint in system prompt)
    train_sys = (
        (MAS_CRM_SYSTEM_PROMPT + MAS_CRM_TOOL_ADDENDUM)
        if (item.category == "MAS_CRM_COMPLIANCE" and use_tools)
        else (MAS_CRM_SYSTEM_PROMPT if item.category == "MAS_CRM_COMPLIANCE" else (QA_SYSTEM_PROMPT + QA_TOOL_ADDENDUM))
    )
    train_messages: list[dict[str, Any]] = [
        {"role": "system", "content": train_sys},
        dict(messages[1]),
    ]

    guided_schema: dict[str, Any] | None = None
    if use_guided_json:
        guided_schema = PostCallCRMExtraction.model_json_schema()
        guided_schema["required"] = list(guided_schema.get("properties", {}).keys())
        guided_schema["additionalProperties"] = False

    final_text = ""
    max_turns = DEFAULT_MAX_TOOL_TURNS if use_tools else 1

    for turn_idx in range(max_turns):
        is_last = turn_idx == max_turns - 1
        active_tools = OPENAI_TOOLS_SPEC if (use_tools and not is_last) else None
        active_schema = guided_schema if (guided_schema is not None and active_tools is None) else None

        text, tool_calls, *_ = await _stream_single_completion(
            client,
            model_id,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            guided_json_schema=active_schema,
            tools=active_tools,
        )

        if not tool_calls or not use_tools:
            if use_tools and guided_schema is not None:
                parsed_obj, _ = extract_json_payload(text)
                schema_ok = False
                if parsed_obj is not None:
                    try:
                        PostCallCRMExtraction.model_validate(parsed_obj)
                        schema_ok = True
                    except Exception:
                        schema_ok = False
                if not schema_ok:
                    conv_msgs = list(messages)
                    if text.strip():
                        conv_msgs.append({"role": "assistant", "content": text})
                        conv_msgs.append(
                            {
                                "role": "user",
                                "content": "Convert your compliance findings above into valid JSON strictly matching PostCallCRMExtraction.",
                            }
                        )
                    j_text, *_ = await _stream_single_completion(
                        client,
                        model_id,
                        conv_msgs,
                        temperature=0.0,
                        max_tokens=max_tokens,
                        guided_json_schema=guided_schema,
                        tools=None,
                    )
                    if j_text.strip():
                        text = j_text
            # Normalize CRM JSON nicely if valid
            if use_guided_json:
                parsed_obj, _ = extract_json_payload(text)
                if parsed_obj is not None:
                    try:
                        validated = PostCallCRMExtraction.model_validate(parsed_obj)
                        text = validated.model_dump_json(indent=2)
                    except Exception:
                        pass
            final_text = text.strip()
            train_messages.append({"role": "assistant", "content": final_text})
            break

        parsed_tcs: list[tuple[str, str, dict[str, Any]]] = []
        for i_tc, tc in enumerate(tool_calls[:4]):
            cid = tc["id"] or f"call_{turn_idx}_{i_tc}"
            raw_arg = (tc["arguments"] or "").strip()
            args: dict[str, Any] = {}
            if raw_arg:
                try:
                    loaded = json.loads(raw_arg)
                    if isinstance(loaded, dict):
                        args = loaded
                except Exception:
                    pass
            parsed_tcs.append((cid, tc["name"], args))

        asst_msg = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": cid, "type": "function", "function": {"name": cn, "arguments": json.dumps(ca)}}
                for cid, cn, ca in parsed_tcs
            ],
        }
        messages.append(asst_msg)
        train_messages.append(asst_msg)

        n_prod = sum(1 for _, cn, _ in parsed_tcs if cn in ("search_product_sheets", "search_pdf_tables"))
        prod_k = 4 if n_prod >= 2 else 5
        for cid, cn, args in parsed_tcs:
            if cn == "python_calc":
                tout = safe_python_calc(str(args.get("expression", "")))
            elif cn == "lookup_client_kyc":
                tout = retriever.lookup_client_kyc(str(args.get("client_id", "")))
            elif cn in ("search_product_sheets", "search_pdf_tables"):
                qs = args.get("queries") or args.get("query") or ""
                pname = args.get("product_name")
                hits = await asyncio.to_thread(
                    retriever.search_product_sheets,
                    qs,
                    product_name=str(pname) if pname else None,
                    top_k=prod_k,
                )
                tout = retriever.format_hits_for_llm(hits)
            elif cn == "search_mas_rules":
                qs = args.get("queries") or args.get("query") or ""
                hits = await asyncio.to_thread(retriever.search_mas_rules, qs, top_k=4)
                tout = retriever.format_hits_for_llm(hits)
            else:
                tout = f"Unsupported tool: {cn}"
            t_msg = {"role": "tool", "tool_call_id": cid, "content": tout}
            messages.append(t_msg)
            train_messages.append(t_msg)

    if not final_text:
        return False, None, "EMPTY_OUTPUT"

    grade = grade_item(item, final_text)
    if not grade.passed:
        return False, None, str(grade.error_taxonomy or "FAILED")

    sft_row = SFTTrainingRow(
        row_id=f"sft_v3_qwen4_teacher_{item.item_id}",
        task_type=f"V3_QWEN4_DISTILL_{item.category}",
        source_doc_ids=list(item.source_doc_ids),
        messages=train_messages,
        tools=OPENAI_TOOLS_SPEC if use_tools else [],
    )
    # Reject if teacher accidentally echoed any holdout entity name from pretraining memory
    try:
        verify_zero_leakage_against_v2_600([sft_row], [])
    except AssertionError as exc:
        return False, None, f"LEAK_GUARD_REJECTED:{exc}"

    return True, sft_row, "PASSED"


async def _amain() -> None:
    rng = random.Random(42)
    pool = load_allowed_key_pool()

    # Use CPU bfloat16 if another local GPU job is active, otherwise use CUDA fp16 for 15ms RAG!
    from evals.run_eval import query_gpu_vram_mb

    if query_gpu_vram_mb() > 1500.0:
        os.environ["SGWEALTH_RETRIEVER_DEVICE"] = "cpu"
    else:
        os.environ["SGWEALTH_RETRIEVER_DEVICE"] = "cuda"

    retriever = SGWealthRetriever(train_only_corpus=True, kyc_path=TRAIN_KYC_PATH)
    retriever.search_product_sheets(["Astrea 7 Class A-1 4.125%"], product_name="Astrea 7", top_k=2)
    retriever.search_mas_rules(["Accredited Investor S$1M primary residence cap"], top_k=2)

    env_items = load_eval_vault(OUT_ENV_PATH)
    gold_rows = [
        SFTTrainingRow.model_validate_json(ln)
        for ln in OUT_GOLD_SFT_PATH.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    gold_by_idx = {i: r for i, r in enumerate(gold_rows)}

    # Load full v1 (550 rows!) + v2 (720 rows!) base training sets
    v1_rows = [
        SFTTrainingRow.model_validate_json(ln)
        for ln in V1_SFT_TRAIN_PATH.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    v2_rows = [
        SFTTrainingRow.model_validate_json(ln)
        for ln in OUT_SFT_TRAIN_V2.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    # Deduplicate v1 rows already included inside v2_rows by row_id
    existing_ids = {r.row_id for r in v2_rows}
    extra_v1 = [r for r in v1_rows if r.row_id not in existing_ids]

    # Assemble Track A Zero-Teacher seed immediately so Pod A never waits on OpenRouter!
    track_a_all = [*v2_rows, *extra_v1, *gold_rows]
    rng.shuffle(track_a_all)
    verify_zero_leakage_against_v2_600(track_a_all, [])
    OUT_TRACK_A_SFT.write_text(
        "\n".join(r.model_dump_json() for r in track_a_all) + "\n", encoding="utf-8"
    )
    print(f"[Track A Ready] Wrote {len(track_a_all)} zero-teacher SFT conversations -> {OUT_TRACK_A_SFT}", flush=True)

    # Harvest Track B same-family Apache-2.0 Qwen4-35B-A3B verified trajectories on OpenRouter
    print(f"[Track B Harvest] Querying OpenRouter qwen/qwen4-35b-a3b on {len(env_items)} TRAIN_ALLOWED tasks...", flush=True)
    client = AsyncOpenAI(base_url=OPENROUTER_BASE_URL, api_key=pool.current_key, timeout=180.0)
    sem = asyncio.Semaphore(18)
    t0 = time.perf_counter()

    harvested: list[SFTTrainingRow | None] = [None] * len(env_items)
    statuses: list[str] = [""] * len(env_items)
    done_cnt = 0
    pass_cnt = 0

    async def _worker(idx: int, it: EvalVaultItem) -> None:
        nonlocal done_cnt, pass_cnt
        async with sem:
            ok, row, st = await _rollout_teacher_on_train_item(
                it, client=client, retriever=retriever, temperature=0.0
            )
            if not ok:
                ok, row, st = await _rollout_teacher_on_train_item(
                    it, client=client, retriever=retriever, temperature=0.5
                )
            if ok and row is not None:
                harvested[idx] = row
                pass_cnt += 1
            statuses[idx] = st
            done_cnt += 1
            if done_cnt % 60 == 0 or done_cnt == len(env_items):
                print(
                    f"  [Track B Harvest] {done_cnt}/{len(env_items)} done | "
                    f"verifier-passed={pass_cnt}/{done_cnt} ({pass_cnt/done_cnt*100:.1f}%) | "
                    f"{time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

    await asyncio.gather(*[_worker(i, it) for i, it in enumerate(env_items)])
    await client.close()

    # Release any local CUDA tensors immediately
    from evals.retriever import _CrossEncoderRerankerPool, _DenseEncoderPool

    os.environ["SGWEALTH_RETRIEVER_DEVICE"] = "cpu"
    _DenseEncoderPool.move_all_to_cpu()
    _CrossEncoderRerankerPool.move_all_to_cpu()

    teacher_verified = [r for r in harvested if r is not None]
    # For any trap/edge item where untuned Qwen4 missed, fill with verified TRAIN_ALLOWED gold trajectory
    filled_rows: list[SFTTrainingRow] = [
        harvested[i] if harvested[i] is not None else gold_by_idx[i]
        for i in range(len(env_items))
    ]

    track_b_all = [*v2_rows, *extra_v1, *filled_rows]
    rng.shuffle(track_b_all)
    verify_zero_leakage_against_v2_600(track_b_all, [])
    OUT_TRACK_B_SFT.write_text(
        "\n".join(r.model_dump_json() for r in track_b_all) + "\n", encoding="utf-8"
    )

    stats = {
        "teacher_model": "qwen/qwen4-35b-a3b (Apache-2.0)",
        "total_env_items": len(env_items),
        "teacher_verifier_passed": len(teacher_verified),
        "teacher_verifier_pass_rate": round(len(teacher_verified) / len(env_items), 4),
        "track_a_total_conversations": len(track_a_all),
        "track_b_total_conversations": len(track_b_all),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    OUT_HARVEST_STATS.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[Track B Ready] {json.dumps(stats)}", flush=True)


if __name__ == "__main__":
    asyncio.run(_amain())
