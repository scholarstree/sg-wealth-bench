"""OpenRouter 600-Item SGWealthBench v2.0 Benchmark for `qwen/qwen4-35b-a3b` (and optional `qwen/qwen4-max`).

Evaluates Qwen4 via OpenRouter (`https://openrouter.ai/api/v1`) using the exact same
600-item `data/eval_vault_v2_600.jsonl` 4-tool harness (`BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3`
+ `max_turns=5` + `PostCallCRMExtraction` guided schema) as `Gemma 4 26B-A4B` and `SGWealth 4B v2`:
  - Reads `OPENROUTER_API_KEY` (or `OPENROUTER_API_KEY_2`) from environment or gitignored `.env`
    (never logs or prints raw API keys).
  - Runs local `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3` for RAG tool execution while OpenRouter
    serves `qwen/qwen4-35b-a3b` (`$0.06/M` in, `$0.36/M` out -> ~`$0.34` per 600-item run).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from baselines.run_openrouter_qwen_large import OPENROUTER_BASE_URL, load_allowed_key_pool
from evals.run_eval import (
    DEFAULT_MAX_TOOL_TURNS,
    StrategyLiteral,
    _print_summary,
    load_eval_vault,
    run_evaluation_async,
)
from evals.run_v2_baseline_sweep import (
    EVAL_V2_PATH,
    RESULTS_DIR,
    _slice_metrics,
    mcnemar_test,
    prewarm_retriever_and_offload_to_cpu,
)
from schemas.contracts import EvalRunArtifact


def _slugify(model_id: str) -> str:
    return model_id.lower().replace("/", "_").replace("-", "_").replace(".", "_").replace(":", "_")


def _run_or_load_openrouter(
    *,
    out_name: str,
    api_key: str,
    model_id: str,
    system_name: str,
    strategy: StrategyLiteral,
    concurrency: int,
) -> EvalRunArtifact:
    out_path = RESULTS_DIR / out_name
    if out_path.exists():
        print(f"[Resume] Found existing {out_path.name}, loading...", flush=True)
        return EvalRunArtifact.model_validate_json(out_path.read_text(encoding="utf-8"))

    print(
        f"\n>>> Running OpenRouter {model_id} ({strategy}, max_turns={DEFAULT_MAX_TOOL_TURNS}, concurrency={concurrency})...",
        flush=True,
    )
    t0 = time.perf_counter()
    art, saved = asyncio.run(
        run_evaluation_async(
            eval_path=EVAL_V2_PATH,
            base_url=OPENROUTER_BASE_URL,
            api_key=api_key,
            model_id=model_id,
            adapter_id=None,
            system_name=system_name,
            strategy=strategy,
            concurrency=concurrency,
            temperature=0.0,
            max_tokens=1024,
            output_path=out_path,
        )
    )
    print(f"[Done] {system_name} finished in {time.perf_counter() - t0:.1f}s", flush=True)
    _print_summary(art, saved)
    return art


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Qwen4 on SGWealthBench v2.0 (600 items) via OpenRouter")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["qwen/qwen4-35b-a3b"],
        help="OpenRouter model IDs to benchmark (e.g. qwen/qwen4-35b-a3b qwen/qwen4-max)",
    )
    parser.add_argument("--concurrency", type=int, default=16, help="Concurrent OpenRouter requests")
    parser.add_argument(
        "--include-guided-json",
        action="store_true",
        help="Also run FEW_SHOT_GUIDED_JSON oracle-context upper bound in addition to 4-tool TOOL_USE",
    )
    args = parser.parse_args()

    pool = load_allowed_key_pool()
    api_key = pool.current_key

    # Prewarm local BGE-M3 + BGE-Reranker-v2-M3 (uses GPU fp16 if GPU is idle, else CPU bfloat16!)
    os.environ["SGWEALTH_RETRIEVER_DEVICE"] = "cpu"
    prewarm_retriever_and_offload_to_cpu()

    vault_items = load_eval_vault(EVAL_V2_PATH)
    all_ids = {it.item_id for it in vault_items}
    v1_ids = {it.item_id for it in vault_items if it.benchmark_version == "1.0"}
    v2_ids = {it.item_id for it in vault_items if it.benchmark_version == "2.0"}

    gemma_tool = EvalRunArtifact.model_validate_json(
        (RESULTS_DIR / "v2_600_gemma4_26b_a4b_tool_use.json").read_text(encoding="utf-8")
    )
    sgw_v2_tool = EvalRunArtifact.model_validate_json(
        (RESULTS_DIR / "v2_600_qwen35_4b_sgwealth_v2_tool_use.json").read_text(encoding="utf-8")
    )

    def _flags(art: EvalRunArtifact, subset: set[str]) -> list[bool]:
        by_id = {r.item_id: r.passed for r in art.per_item_results}
        return [by_id[it.item_id] for it in vault_items if it.item_id in subset]

    comparison_models: dict[str, Any] = {}
    paired_tests: dict[str, Any] = {}

    for model_id in args.models:
        slug = _slugify(model_id)
        tool_art = _run_or_load_openrouter(
            out_name=f"v2_600_openrouter_{slug}_tool_use.json",
            api_key=api_key,
            model_id=model_id,
            system_name=f"v2_600_openrouter_{slug}_tool_use",
            strategy="TOOL_USE",
            concurrency=args.concurrency,
        )
        comparison_models[f"{slug}_tool_use"] = {
            "model_id": model_id,
            "strategy": "TOOL_USE",
            "full_600": _slice_metrics(tool_art, all_ids),
            "v1_300_slice": _slice_metrics(tool_art, v1_ids),
            "v2_300_new_slice": _slice_metrics(tool_art, v2_ids),
        }
        paired_tests[f"full_600_gemma4_26b_tool_vs_{slug}_tool"] = mcnemar_test(
            _flags(gemma_tool, all_ids), _flags(tool_art, all_ids)
        )
        paired_tests[f"full_600_sgwealth_4b_v2_tool_vs_{slug}_tool"] = mcnemar_test(
            _flags(sgw_v2_tool, all_ids), _flags(tool_art, all_ids)
        )

        if args.include_guided_json:
            guided_art = _run_or_load_openrouter(
                out_name=f"v2_600_openrouter_{slug}_guided_json.json",
                api_key=api_key,
                model_id=model_id,
                system_name=f"v2_600_openrouter_{slug}_guided_json",
                strategy="FEW_SHOT_GUIDED_JSON",
                concurrency=args.concurrency,
            )
            comparison_models[f"{slug}_guided_json"] = {
                "model_id": model_id,
                "strategy": "FEW_SHOT_GUIDED_JSON",
                "full_600": _slice_metrics(guided_art, all_ids),
                "v1_300_slice": _slice_metrics(guided_art, v1_ids),
                "v2_300_new_slice": _slice_metrics(guided_art, v2_ids),
            }

    report = {
        "benchmark": "SGWealthBench v2.0 (600 Items) — OpenRouter Qwen4 vs Local Gemma-4-26B & SGWealth-4B-v2",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "provider": "OpenRouter (https://openrouter.ai/api/v1)",
        "max_turns": DEFAULT_MAX_TOOL_TURNS,
        "retriever_pipeline": "Local BAAI/bge-m3 + BAAI/bge-reranker-v2-m3",
        "openrouter_systems": comparison_models,
        "reference_local_systems": {
            "gemma4_26b_a4b_tool_use_full_600": _slice_metrics(gemma_tool, all_ids),
            "qwen35_4b_sgwealth_v2_tool_use_full_600": _slice_metrics(sgw_v2_tool, all_ids),
        },
        "paired_mcnemar_tests": paired_tests,
    }
    out_comp = RESULTS_DIR / "v2_600_openrouter_qwen4_comparison.json"
    out_comp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Saved OpenRouter Qwen4 Comparison] {out_comp}", flush=True)


if __name__ == "__main__":
    main()
