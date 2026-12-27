"""Isolated offline research evaluation runner for HiThink-Research/BizFinBench.v2.

LICENSE ISOLATION NOTICE:
`HiThink-Research/BizFinBench.v2` is licensed under `CC-BY-NC-4.0` (Non-Commercial).
To preserve 100% Apache-2.0 / MIT enterprise license hygiene across all runtime
components, weights, and `data/eval_vault_300.jsonl`, BizFinBench.v2 is strictly
isolated to `data/external_cache/bizfinbench_v2_offline_eval.jsonl` and evaluated
exclusively through this standalone offline research script.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from openai import AsyncOpenAI

from evals.graders import (
    evaluate_numeric_accuracy,
    keyword_present,
    normalize_ws,
    parse_financial_numbers,
    strip_thinking_tags,
)
from evals.run_eval import PeakVRAMTracker, query_gpu_vram_mb

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BIZFINBENCH_CACHE = (
    REPO_ROOT / "data" / "external_cache" / "bizfinbench_v2_offline_eval.jsonl"
)
DEFAULT_RESULTS_DIR = REPO_ROOT / "evals" / "results"

LICENSE_ISOLATION_STAMP: dict[str, Any] = {
    "dataset": "HiThink-Research/BizFinBench.v2",
    "spdx_license": "CC-BY-NC-4.0",
    "isolation_policy": "STRICT_OFFLINE_RESEARCH_EVAL_ONLY",
    "excluded_from_eval_vault_300": True,
    "excluded_from_sft_dpo_training": True,
    "excluded_from_runtime_weights": True,
    "source_cache_path": "data/external_cache/bizfinbench_v2_offline_eval.jsonl",
}


@dataclass(frozen=True)
class NormalizedBizFinRow:
    """Normalized representation of a cached BizFinBench.v2 row."""

    item_id: str
    task_type: str
    prompt: str
    context: str
    reference_text: str
    reference_numeric: float | None
    reference_unit: str | None


def _try_parse_pure_numeric_reference(ref_text: str) -> tuple[float | None, str | None]:
    """Detect whether reference_text is a single concrete numeric target."""
    stripped = normalize_ws(ref_text)
    if not stripped or len(stripped) > 48:
        return None, None
    # Reject multi-item lists or prose labels with letters other than standard financial units
    alpha_tokens = re.findall(r"[a-zA-Z]+", stripped.lower())
    allowed_units = {
        "s",
        "us",
        "sgd",
        "usd",
        "rmb",
        "cny",
        "hkd",
        "eur",
        "percent",
        "pct",
        "bps",
        "basis",
        "points",
        "cents",
        "cent",
        "thousand",
        "million",
        "billion",
        "trillion",
        "mn",
        "bn",
        "tn",
        "k",
        "m",
        "b",
        "x",
    }
    if any(tok not in allowed_units for tok in alpha_tokens):
        return None, None

    nums = parse_financial_numbers(stripped, keep_years=True)
    if len(nums) != 1:
        return None, None

    num = nums[0]
    unit: str | None = None
    if num.is_percent:
        unit = "%"
    elif num.is_bps:
        unit = "bps"
    elif num.is_cents:
        unit = "cents"
    return num.scaled_value if num.multiplier > 1.0 else num.mantissa, unit


def _extract_content_text(content: Any) -> str:
    """Flatten OpenAI string or multimodal list-of-text-blocks content."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("text") is not None:
                parts.append(str(block["text"]))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(p.strip() for p in parts if p.strip()).strip()
    return ""


def normalize_bizfinbench_row(raw: dict[str, Any], index: int) -> NormalizedBizFinRow:
    """Normalize either native HF BizFinBench.v2 schema or cached JSONL schema."""
    item_id = str(
        raw.get("item_id")
        or raw.get("slice_row_id")
        or raw.get("id")
        or raw.get("question_id")
        or raw.get("uid")
        or f"bizfinbench_{index:04d}"
    )
    task_type = str(
        raw.get("task_type")
        or raw.get("source_split")
        or raw.get("task")
        or raw.get("subtask")
        or raw.get("category")
        or "financial_reasoning"
    )

    prompt = ""
    for key in ("prompt", "query", "question", "input", "instruction"):
        val = raw.get(key)
        if isinstance(val, str) and val.strip():
            prompt = val.strip()
            break
    if not prompt and isinstance(raw.get("messages"), list):
        user_parts = [
            _extract_content_text(m.get("content"))
            for m in raw["messages"]
            if isinstance(m, dict) and m.get("role") in ("user", "system")
        ]
        prompt = "\n\n".join(p for p in user_parts if p).strip()
    if not prompt:
        raise ValueError(f"BizFinBench row {item_id} has no recognizable prompt/query field")

    ctx = ""
    if isinstance(raw.get("context_chunks"), list):
        ctx = "\n\n".join(str(c) for c in raw["context_chunks"] if str(c).strip())
    else:
        for key in ("context", "passage", "document", "table"):
            val = raw.get(key)
            if isinstance(val, str) and val.strip():
                ctx = val.strip()
                break

    ref_text = ""
    for key in (
        "reference_answer_text",
        "answer",
        "ground_truth",
        "reference",
        "target",
        "label",
        "output",
    ):
        val = raw.get(key)
        if val is not None and str(val).strip() != "":
            if isinstance(val, (list, dict)):
                ref_text = json.dumps(val, ensure_ascii=False)
            else:
                ref_text = str(val).strip()
            break

    if not ref_text and isinstance(raw.get("choices"), list) and raw["choices"]:
        first_choice = raw["choices"][0]
        if isinstance(first_choice, dict):
            msg = first_choice.get("message")
            if isinstance(msg, dict):
                ref_text = _extract_content_text(msg.get("content"))
            elif first_choice.get("text") is not None:
                ref_text = str(first_choice["text"]).strip()

    ref_num: float | None = None
    ref_unit: str | None = raw.get("reference_numeric_unit")
    if raw.get("reference_numeric_value") is not None:
        ref_num = float(raw["reference_numeric_value"])
        if not ref_text:
            ref_text = f"{ref_num}{(' ' + ref_unit) if ref_unit else ''}"
    elif ref_text:
        parsed_num, inferred_unit = _try_parse_pure_numeric_reference(ref_text)
        ref_num = parsed_num
        ref_unit = ref_unit or inferred_unit

    if not ref_text and ref_num is None:
        raise ValueError(f"BizFinBench row {item_id} has no recognizable reference answer field")

    return NormalizedBizFinRow(
        item_id=item_id,
        task_type=task_type,
        prompt=prompt,
        context=ctx,
        reference_text=ref_text,
        reference_numeric=ref_num,
        reference_unit=ref_unit,
    )


def load_bizfinbench_cache(cache_path: Path = DEFAULT_BIZFINBENCH_CACHE) -> list[NormalizedBizFinRow]:
    """Load and validate all rows from the isolated BizFinBench.v2 offline JSONL cache."""
    if not cache_path.exists():
        raise FileNotFoundError(
            f"BizFinBench.v2 offline cache not found at {cache_path}. "
            "Ensure `python -m ingestion.download_sources` has populated data/external_cache/bizfinbench_v2_offline_eval.jsonl."
        )

    rows: list[NormalizedBizFinRow] = []
    with cache_path.open("r", encoding="utf-8") as handle:
        for idx, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            payload = json.loads(stripped)
            rows.append(normalize_bizfinbench_row(payload, idx))

    if not rows:
        raise ValueError(f"BizFinBench.v2 cache at {cache_path} contains 0 rows")
    return rows


def grade_bizfinbench_row(row: NormalizedBizFinRow, raw_output: str) -> dict[str, Any]:
    """Deterministically grade a BizFinBench.v2 prediction without LLM-as-judge."""
    cleaned = strip_thinking_tags(raw_output)
    if not cleaned:
        return {
            "item_id": row.item_id,
            "task_type": row.task_type,
            "passed": False,
            "exact_0pct_pass": False if row.reference_numeric is not None else None,
            "tol_1pct_pass": False if row.reference_numeric is not None else None,
            "grading_mode": "numeric" if row.reference_numeric is not None else "exact_text",
            "error_taxonomy": "EMPTY_OUTPUT",
        }

    if row.reference_numeric is not None:
        exact_0pct, tol_1pct, matched_val, err = evaluate_numeric_accuracy(
            cleaned_text=cleaned,
            reference_value=row.reference_numeric,
            reference_unit=row.reference_unit,
            rel_tol=0.01,
        )
        return {
            "item_id": row.item_id,
            "task_type": row.task_type,
            "passed": bool(tol_1pct),
            "exact_0pct_pass": exact_0pct,
            "tol_1pct_pass": tol_1pct,
            "predicted_numeric": matched_val,
            "grading_mode": "numeric",
            "error_taxonomy": None if tol_1pct else (err or "NUMERIC_VALUE_MISMATCH"),
        }

    # Symbolic / classification / textual reference matching
    ref_clean = normalize_ws(row.reference_text).strip(" \"'`.,;:")
    pred_tail = cleaned
    final_match = re.findall(
        r"(?:final\s+answer|answer|result)\s*[:=]\s*([^\n]+)",
        cleaned,
        flags=re.IGNORECASE,
    )
    if final_match:
        pred_tail = final_match[-1].strip(" \"'`.,;:")

    matched = keyword_present(pred_tail, ref_clean) or keyword_present(cleaned, ref_clean)
    return {
        "item_id": row.item_id,
        "task_type": row.task_type,
        "passed": matched,
        "exact_0pct_pass": None,
        "tol_1pct_pass": None,
        "grading_mode": "exact_text",
        "error_taxonomy": None if matched else "TEXT_ANSWER_MISMATCH",
    }


def synthesize_bizfinbench_oracle(row: NormalizedBizFinRow) -> str:
    """Synthesize deterministic gold output from NormalizedBizFinRow reference."""
    if row.reference_numeric is not None:
        unit_suffix = f" {row.reference_unit}" if row.reference_unit else ""
        return f"Final Answer: {row.reference_numeric}{unit_suffix}"
    return f"Final Answer: {row.reference_text}"


def _build_offline_report(
    per_item: list[dict[str, Any]],
    *,
    system_name: str,
    model_id: str,
    cache_path: Path,
    peak_vram_mb: float = 0.0,
) -> dict[str, Any]:
    now_utc = datetime.now(timezone.utc)
    numeric_items = [r for r in per_item if r["grading_mode"] == "numeric"]
    text_items = [r for r in per_item if r["grading_mode"] == "exact_text"]
    ttfts = [float(r.get("ttft_ms", 0.0)) for r in per_item]

    def _rate(vals: list[bool]) -> float:
        return round(sum(1 for v in vals if v) / len(vals), 6) if vals else 0.0

    by_task: dict[str, list[bool]] = {}
    for r in per_item:
        by_task.setdefault(r["task_type"], []).append(bool(r["passed"]))

    try:
        rel_cache = str(cache_path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        rel_cache = cache_path.name

    return {
        "run_id": f"bizfinbench_offline_{now_utc.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}",
        "timestamp_utc": now_utc.isoformat(),
        "system_name": system_name,
        "model_id": model_id,
        "license_isolation": {
            **LICENSE_ISOLATION_STAMP,
            "evaluated_cache_file": rel_cache,
        },
        "total_items": len(per_item),
        "numeric_items": len(numeric_items),
        "text_items": len(text_items),
        "overall_accuracy": _rate([bool(r["passed"]) for r in per_item]),
        "numeric_exact_0pct_accuracy": _rate([bool(r["exact_0pct_pass"]) for r in numeric_items]),
        "numeric_tol_1pct_accuracy": _rate([bool(r["tol_1pct_pass"]) for r in numeric_items]),
        "text_exact_accuracy": _rate([bool(r["passed"]) for r in text_items]),
        "per_task_accuracy": {t: _rate(v) for t, v in sorted(by_task.items())},
        "mean_ttft_ms": round(float(np.mean(ttfts)), 3) if ttfts else 0.0,
        "peak_vram_mb": round(peak_vram_mb, 2),
        "per_item_results": per_item,
    }


def save_bizfinbench_report(
    report: dict[str, Any],
    output_path: Path | None = None,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    safe_sys = re.sub(r"[^a-zA-Z0-9_.-]+", "_", report["system_name"]).strip("_")
    ts_slug = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    dest = output_path or (results_dir / f"bizfinbench_offline_{ts_slug}_{safe_sys}.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return dest


def run_bizfinbench_oracle_self_check(
    cache_path: Path = DEFAULT_BIZFINBENCH_CACHE,
    save_result: bool = True,
) -> tuple[dict[str, Any], Path | None]:
    """Validate offline BizFinBench.v2 cache schema and prove 100.0% oracle pass rate."""
    rows = load_bizfinbench_cache(cache_path)
    per_item: list[dict[str, Any]] = []
    for row in rows:
        t0 = time.perf_counter()
        gold = synthesize_bizfinbench_oracle(row)
        graded = grade_bizfinbench_row(row, gold)
        graded["ttft_ms"] = round((time.perf_counter() - t0) * 1000.0, 4)
        per_item.append(graded)

    report = _build_offline_report(
        per_item,
        system_name="oracle_self_check",
        model_id="ORACLE_REFERENCE_GOLD",
        cache_path=cache_path,
        peak_vram_mb=query_gpu_vram_mb(),
    )
    saved_path = save_bizfinbench_report(report) if save_result else None
    return report, saved_path


async def run_bizfinbench_online_async(
    *,
    cache_path: Path = DEFAULT_BIZFINBENCH_CACHE,
    base_url: str = "http://127.0.0.1:8000/v1",
    api_key: str = "EMPTY",
    model_id: str,
    system_name: str = "vllm_offline",
    concurrency: int = 8,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    limit: int | None = None,
    output_path: Path | None = None,
) -> tuple[dict[str, Any], Path]:
    """Evaluate an OpenAI-compatible vLLM endpoint on isolated BizFinBench.v2 cache."""
    rows = load_bizfinbench_cache(cache_path)
    if limit is not None and limit > 0:
        rows = rows[:limit]

    client = AsyncOpenAI(base_url=base_url, api_key=api_key)
    sem = asyncio.Semaphore(max(1, concurrency))
    vram_tracker = PeakVRAMTracker(interval_s=0.5)
    vram_tracker.start()

    system_msg = (
        "You are a quantitative financial reasoning assistant. Solve the problem accurately "
        "using the provided data and finish with 'Final Answer: <answer>'."
    )

    async def _eval_row(row: NormalizedBizFinRow) -> dict[str, Any]:
        async with sem:
            user_content = f"Context:\n{row.context}\n\nQuestion:\n{row.prompt}" if row.context else row.prompt
            t_start = time.perf_counter()
            ttft_ms: float | None = None
            chunks: list[str] = []
            try:
                stream = await client.chat.completions.create(
                    model=model_id,
                    messages=[
                        {"role": "system", "content": system_msg},
                        {"role": "user", "content": user_content},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=True,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
            except Exception:
                t_start = time.perf_counter()
                stream = await client.chat.completions.create(
                    model=model_id,
                    messages=[
                        {"role": "system", "content": system_msg},
                        {"role": "user", "content": user_content},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=True,
                )
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t_start) * 1000.0
                    chunks.append(chunk.choices[0].delta.content)
            total_ms = (time.perf_counter() - t_start) * 1000.0
            full_text = "".join(chunks)
            graded = grade_bizfinbench_row(row, full_text)
            graded["ttft_ms"] = round(ttft_ms or total_ms, 3)
            graded["total_latency_ms"] = round(total_ms, 3)
            return graded

    try:
        results = await asyncio.gather(*[_eval_row(r) for r in rows])
    finally:
        peak_vram_mb = await vram_tracker.stop()
        await client.close()

    report = _build_offline_report(
        list(results),
        system_name=system_name,
        model_id=model_id,
        cache_path=cache_path,
        peak_vram_mb=peak_vram_mb,
    )
    saved = save_bizfinbench_report(report, output_path=output_path)
    return report, saved


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Isolated offline research evaluator for BizFinBench.v2 (CC-BY-NC-4.0)."
    )
    parser.add_argument("--cache-file", type=Path, default=DEFAULT_BIZFINBENCH_CACHE)
    parser.add_argument(
        "--oracle-self-check",
        action="store_true",
        help="Validate cache schema and assert 100.0%% deterministic oracle accuracy.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate license stamp and cache schema without writing results file.",
    )
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key", type=str, default="EMPTY")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--system-name", type=str, default="vllm_offline")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.oracle_self_check or args.dry_run:
        report, saved = run_bizfinbench_oracle_self_check(
            cache_path=args.cache_file,
            save_result=not args.dry_run,
        )
        print("=" * 74)
        print("BIZFINBENCH.V2 ISOLATED OFFLINE RESEARCH EVAL (CC-BY-NC-4.0)")
        print("=" * 74)
        print(f"License Isolation Policy : {report['license_isolation']['isolation_policy']}")
        print(f"Evaluated Cache          : {report['license_isolation']['evaluated_cache_file']}")
        print(f"Total Items              : {report['total_items']} (numeric={report['numeric_items']}, text={report['text_items']})")
        print(f"Oracle Overall Accuracy  : {report['overall_accuracy'] * 100:.2f}%")
        if saved is not None:
            print(f"Saved Offline Report     : {saved}")
        print("=" * 74)
        if report["overall_accuracy"] < 1.0:
            print("ERROR: BizFinBench offline oracle self-check scored < 100.0%!", file=sys.stderr)
            return 1
        return 0

    report, saved = asyncio.run(
        run_bizfinbench_online_async(
            cache_path=args.cache_file,
            base_url=args.base_url,
            api_key=args.api_key,
            model_id=args.model_id,
            system_name=args.system_name,
            concurrency=args.concurrency,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            limit=args.limit,
            output_path=args.output,
        )
    )
    print(
        f"BizFinBench.v2 offline run complete: accuracy={report['overall_accuracy'] * 100:.2f}% -> {saved}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
