"""Re-evaluate only max_tokens=1024 truncated items on OpenRouter `qwen/qwen4-35b-a3b` with `max_tokens=2560`.

Preserves the strict `max_tokens=1024` artifacts (`v2_600_openrouter_qwen_qwen4_35b_a3b_*.json`)
while writing untruncated `v2_600_openrouter_qwen_qwen4_35b_a3b_*_2560tok.json` so we can see both:
  1. Strict 1,024-token budget accuracy (apples-to-apples token cap with local models), and
  2. True untruncated `Qwen4-35B-A3B` capability when its verbose CRM JSONs aren't cut off at token 1,024.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from baselines.run_openrouter_qwen_large import OPENROUTER_BASE_URL, load_allowed_key_pool
from evals.run_eval import (
    StrategyLiteral,
    _print_summary,
    aggregate_eval_artifact,
    evaluate_single_item_online,
    load_eval_vault,
)
from evals.run_v2_baseline_sweep import (
    EVAL_V2_PATH,
    RESULTS_DIR,
    _slice_metrics,
    mcnemar_test,
    prewarm_retriever_and_offload_to_cpu,
)
from schemas.contracts import EvalRunArtifact, EvalVaultItem, ItemGradeResult


async def _patch_one_artifact(
    *,
    src_art: EvalRunArtifact,
    vault_items: list[EvalVaultItem],
    api_key: str,
    strategy: StrategyLiteral,
    out_name: str,
    max_tokens: int = 2560,
    concurrency: int = 14,
) -> EvalRunArtifact:
    by_id: dict[str, ItemGradeResult] = {r.item_id: r for r in src_art.per_item_results}
    to_rerun: list[EvalVaultItem] = []
    for it in vault_items:
        r = by_id[it.item_id]
        is_trunc_crm = (r.category == "MAS_CRM_COMPLIANCE" and not r.schema_valid)
        is_trunc_other = (not r.passed and len(r.raw_output) >= 2600)
        if is_trunc_crm or is_trunc_other:
            to_rerun.append(it)

    print(
        f"[Patch 2560tok] Re-running {len(to_rerun)}/600 truncated items for {src_art.system_name} ({strategy})...",
        flush=True,
    )
    sem = asyncio.Semaphore(concurrency)
    client = AsyncOpenAI(base_url=OPENROUTER_BASE_URL, api_key=api_key, timeout=180.0)
    t0 = time.perf_counter()

    async def _worker(item: EvalVaultItem) -> None:
        async with sem:
            fresh = await evaluate_single_item_online(
                item,
                strategy=strategy,
                fast_client=client,
                fast_model_id=src_art.model_id,
                temperature=0.0,
                max_tokens=max_tokens,
            )
            by_id[item.item_id] = fresh

    await asyncio.gather(*[_worker(it) for it in to_rerun])
    await client.close()

    merged_rows = [by_id[it.item_id] for it in vault_items]
    patched = aggregate_eval_artifact(
        merged_rows,
        system_name=out_name.replace(".json", ""),
        model_id=src_art.model_id,
        adapter_id=None,
        strategy=strategy,
        eval_file=src_art.eval_file,
        peak_vram_mb=src_art.peak_vram_mb,
    )
    out_path = RESULTS_DIR / out_name
    out_path.write_text(patched.model_dump_json(indent=2), encoding="utf-8")
    print(f"[Done] Patched {len(to_rerun)} items in {time.perf_counter() - t0:.1f}s", flush=True)
    _print_summary(patched, out_path)
    return patched


async def _amain() -> None:
    pool = load_allowed_key_pool()
    os.environ["SGWEALTH_RETRIEVER_DEVICE"] = "cpu"
    prewarm_retriever_and_offload_to_cpu()

    vault_items = load_eval_vault(EVAL_V2_PATH)
    all_ids = {it.item_id for it in vault_items}
    v1_ids = {it.item_id for it in vault_items if it.benchmark_version == "1.0"}
    v2_ids = {it.item_id for it in vault_items if it.benchmark_version == "2.0"}

    tool_1024 = EvalRunArtifact.model_validate_json(
        (RESULTS_DIR / "v2_600_openrouter_qwen_qwen4_35b_a3b_tool_use.json").read_text(encoding="utf-8")
    )
    guided_1024 = EvalRunArtifact.model_validate_json(
        (RESULTS_DIR / "v2_600_openrouter_qwen_qwen4_35b_a3b_guided_json.json").read_text(encoding="utf-8")
    )

    tool_2560 = await _patch_one_artifact(
        src_art=tool_1024,
        vault_items=vault_items,
        api_key=pool.current_key,
        strategy="TOOL_USE",
        out_name="v2_600_openrouter_qwen_qwen4_35b_a3b_tool_use_2560tok.json",
    )
    guided_2560 = await _patch_one_artifact(
        src_art=guided_1024,
        vault_items=vault_items,
        api_key=pool.current_key,
        strategy="FEW_SHOT_GUIDED_JSON",
        out_name="v2_600_openrouter_qwen_qwen4_35b_a3b_guided_json_2560tok.json",
    )

    gemma_tool = EvalRunArtifact.model_validate_json(
        (RESULTS_DIR / "v2_600_gemma4_26b_a4b_tool_use.json").read_text(encoding="utf-8")
    )
    sgw_v2_tool = EvalRunArtifact.model_validate_json(
        (RESULTS_DIR / "v2_600_qwen35_4b_sgwealth_v2_tool_use.json").read_text(encoding="utf-8")
    )

    def _flags(art: EvalRunArtifact, subset: set[str]) -> list[bool]:
        by_id = {r.item_id: r.passed for r in art.per_item_results}
        return [by_id[it.item_id] for it in vault_items if it.item_id in subset]

    comp_path = RESULTS_DIR / "v2_600_openrouter_qwen4_comparison.json"
    comp = json.loads(comp_path.read_text(encoding="utf-8"))
    comp["openrouter_systems"]["qwen_qwen4_35b_a3b_tool_use_2560tok"] = {
        "model_id": "qwen/qwen4-35b-a3b (max_tokens=2560)",
        "strategy": "TOOL_USE",
        "full_600": _slice_metrics(tool_2560, all_ids),
        "v1_300_slice": _slice_metrics(tool_2560, v1_ids),
        "v2_300_new_slice": _slice_metrics(tool_2560, v2_ids),
    }
    comp["openrouter_systems"]["qwen_qwen4_35b_a3b_guided_json_2560tok"] = {
        "model_id": "qwen/qwen4-35b-a3b (max_tokens=2560)",
        "strategy": "FEW_SHOT_GUIDED_JSON",
        "full_600": _slice_metrics(guided_2560, all_ids),
        "v1_300_slice": _slice_metrics(guided_2560, v1_ids),
        "v2_300_new_slice": _slice_metrics(guided_2560, v2_ids),
    }
    comp["paired_mcnemar_tests"]["full_600_gemma4_26b_tool_vs_qwen4_35b_a3b_2560tok_tool"] = mcnemar_test(
        _flags(gemma_tool, all_ids), _flags(tool_2560, all_ids)
    )
    comp["paired_mcnemar_tests"]["full_600_sgwealth_4b_v2_tool_vs_qwen4_35b_a3b_2560tok_tool"] = mcnemar_test(
        _flags(sgw_v2_tool, all_ids), _flags(tool_2560, all_ids)
    )
    comp["updated_utc"] = datetime.now(timezone.utc).isoformat()
    comp_path.write_text(json.dumps(comp, indent=2), encoding="utf-8")
    print(f"[Updated] {comp_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(_amain())
