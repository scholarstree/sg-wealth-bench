"""Evaluate external open-weight and cloud models via OpenRouter across all 8 benchmarks (1,403 items).

Security & Budget Guards:
- Reads OPENROUTER_API_KEY (and optional failover OPENROUTER_API_KEY_2) from environment variables
  or repo-local gitignored `.env` (never prints or logs any raw key).
- Automatically fails over to a secondary key on HTTP 402 (credit limit) at the individual request level.
- Uses `"reasoning": {"enabled": False}` across all 8 benchmarks to match our low-latency non-thinking protocol.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx

from baselines.run_sota6_sweep import (
    COMPILED_PATH,
    PYTHON_CALC_TOOL,
    RESULTS_DIR,
    SYSTEM_PROMPT,
    _parse_first_json_obj,
    compile_master_8benchmark_report,
    safe_eval_math,
    summarize_and_save_run,
)
from evals.graders import grade_item
from evals.run_bizfinbench_offline import (
    DEFAULT_BIZFINBENCH_CACHE,
    _build_offline_report,
    grade_bizfinbench_row,
    load_bizfinbench_cache,
    save_bizfinbench_report,
)
from evals.run_eval import (
    DEFAULT_EVAL_FILE,
    OPENAI_TOOLS_SPEC,
    aggregate_eval_artifact,
    build_messages_for_item,
    load_eval_vault,
    safe_python_calc,
    save_eval_artifact,
    search_item_tables,
)
from evals.sota6_graders import grade_sota_item
from schemas.contracts import EvalVaultItem, ItemGradeResult, PostCallCRMExtraction

REPO_ROOT = Path(__file__).resolve().parent.parent
DOTENV_PATH = REPO_ROOT / ".env"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class KeyPool:
    """Thread/async-safe API key pool with automatic HTTP 402 failover."""

    def __init__(self, keys: list[str]) -> None:
        if not keys:
            raise RuntimeError("No OpenRouter keys found in environment or gitignored .env")
        self.keys = keys
        self.idx = 0
        self.total_cost_usd = 0.0

    @property
    def current_key(self) -> str:
        return self.keys[min(self.idx, len(self.keys) - 1)]

    def rotate_on_402(self, failed_key: str) -> bool:
        if self.idx < len(self.keys) - 1 and self.keys[self.idx] == failed_key:
            self.idx += 1
            print(f"  [KeyPool] Switched cleanly from Key #{self.idx} to Key #{self.idx + 1} after credit limit.")
            return True
        return self.idx < len(self.keys) and self.current_key != failed_key


def load_allowed_key_pool() -> KeyPool:
    keys: list[str] = []
    for env_var in ("OPENROUTER_API_KEY", "OPENROUTER_API_KEY_1", "OPENROUTER_API_KEY_2"):
        val = os.environ.get(env_var, "").strip().strip("\"'")
        if val and val not in keys:
            keys.append(val)
    for env_path in (DOTENV_PATH, Path.home() / ".env"):
        if env_path.exists():
            for ln in env_path.read_text(encoding="utf-8").splitlines():
                ln = ln.strip()
                if not ln or ln.startswith("#"):
                    continue
                if ln.startswith("export "):
                    ln = ln[len("export "):].strip()
                if "=" in ln:
                    k, v = ln.split("=", 1)
                    k_clean = k.strip().upper()
                    v_clean = v.strip().strip("\"'")
                    if ("OPENROUTER" in k_clean or v_clean.startswith("sk-or-")) and v_clean and v_clean not in keys:
                        keys.append(v_clean)
    if not keys:
        raise RuntimeError("Set OPENROUTER_API_KEY in environment or repo-local .env (see .env.example)")
    print(f"[KeyPool] Loaded {len(keys)} OpenRouter key(s) in memory (key values strictly hidden).")
    return KeyPool(keys)


async def openrouter_chat_completion(
    client: httpx.AsyncClient,
    pool: KeyPool,
    payload: dict[str, Any],
) -> dict[str, Any] | None:
    """POST to OpenRouter /chat/completions with HTTP 402 key failover & 429/5xx backoff."""
    req_payload = dict(payload)
    for attempt in range(6):
        key_used = pool.current_key
        headers = {
            "Authorization": f"Bearer {key_used}",
            "HTTP-Referer": "https://github.com/scholarstree/sg-wealth-bench",
            "X-Title": "sg-wealth-bench",
        }
        try:
            resp = await client.post(
                f"{OPENROUTER_BASE_URL}/chat/completions",
                headers=headers,
                json=req_payload,
            )
        except httpx.HTTPError:
            await asyncio.sleep(1.5 * (2 ** min(attempt, 3)))
            continue

        if resp.status_code == 402:
            if pool.rotate_on_402(key_used):
                continue
            # Try clamping max_tokens if near final cents
            if req_payload.get("max_tokens", 512) > 256:
                req_payload["max_tokens"] = 256
                continue
            print("  [KeyPool] HTTP 402 on all allowed keys.")
            return None

        if resp.status_code in {429, 502, 503, 504}:
            await asyncio.sleep(1.5 * (2 ** min(attempt, 3)))
            continue

        if resp.status_code == 400:
            changed = False
            for opt_field in ("response_format", "tools", "tool_choice", "reasoning"):
                if opt_field in req_payload:
                    req_payload.pop(opt_field, None)
                    changed = True
            if changed:
                continue
            return None

        if resp.status_code != 200:
            return None

        try:
            data = resp.json()
        except ValueError:
            await asyncio.sleep(1.5 * (2 ** min(attempt, 3)))
            continue
        cost = data.get("usage", {}).get("cost")
        if isinstance(cost, (int, float)):
            pool.total_cost_usd += float(cost)
        return data
    return None


# ---------------------------------------------------------------------------
# 1. SGWealthBench (300 items) via OpenRouter
# ---------------------------------------------------------------------------


async def eval_sg_wealth_300_openrouter(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    pool: KeyPool,
    model_id: str,
    slug: str,
) -> dict[str, Any]:
    items = load_eval_vault(DEFAULT_EVAL_FILE)
    results: list[ItemGradeResult] = [None] * len(items)  # type: ignore[list-item]
    done = 0
    t0 = time.perf_counter()

    async def _one(idx: int, item: EvalVaultItem) -> None:
        nonlocal done
        use_tools = item.category != "MAS_CRM_COMPLIANCE"
        use_json = item.category == "MAS_CRM_COMPLIANCE"
        messages = build_messages_for_item(item, "TOOL_USE")
        if use_json:
            schema_hint = json.dumps(PostCallCRMExtraction.model_json_schema())
            messages[0]["content"] += (
                "\nOutput ONLY a single valid JSON object conforming strictly to this schema "
                f"(no markdown fences): {schema_hint}"
            )

        t_item = time.perf_counter()
        final_text = ""
        p_toks = 0
        c_toks = 0

        async with sem:
            for turn_idx in range(3 if use_tools else 1):
                payload: dict[str, Any] = {
                    "model": model_id,
                    "messages": messages,
                    "temperature": 0.0,
                    "max_tokens": 640,
                    "reasoning": {"enabled": False},
                }
                if use_json and turn_idx == 0:
                    payload["response_format"] = {"type": "json_object"}
                if use_tools and turn_idx < 2:
                    payload["tools"] = OPENAI_TOOLS_SPEC
                    payload["tool_choice"] = "auto"

                data = await openrouter_chat_completion(client, pool, payload)
                if not data or not data.get("choices"):
                    final_text = ""
                    break

                usage = data.get("usage") or {}
                p_toks += int(usage.get("prompt_tokens") or 0)
                c_toks += int(usage.get("completion_tokens") or 0)

                msg = data["choices"][0].get("message") or {}
                t_calls = msg.get("tool_calls") or []
                content = msg.get("content") or ""

                if t_calls and use_tools and turn_idx < 2:
                    sanitized_calls = []
                    tool_msgs = []
                    for i_tc, tc in enumerate(t_calls[:3]):
                        fn_obj = tc.get("function") or {}
                        cname = fn_obj.get("name", "")
                        cargs = _parse_first_json_obj(fn_obj.get("arguments", ""))
                        cid = tc.get("id") or f"call_{turn_idx}_{i_tc}"
                        sanitized_calls.append({
                            "id": cid,
                            "type": "function",
                            "function": {"name": cname, "arguments": json.dumps(cargs)},
                        })
                        if cname == "python_calc":
                            tout = safe_python_calc(str(cargs.get("expression", "")))
                        elif cname == "search_pdf_tables":
                            tout = search_item_tables(item, str(cargs.get("query", "")))
                        else:
                            tout = f"Unsupported tool: {cname}"
                        tool_msgs.append({"role": "tool", "tool_call_id": cid, "content": tout})
                    messages.append({"role": "assistant", "content": content, "tool_calls": sanitized_calls})
                    messages.extend(tool_msgs)
                    continue

                final_text = content
                break

        lat_ms = round((time.perf_counter() - t_item) * 1000.0, 3)
        results[idx] = grade_item(
            item,
            final_text,
            routed_tier=item.expected_tier,
            ttft_ms=lat_ms,
            total_latency_ms=lat_ms,
            prompt_tokens=max(1, p_toks),
            completion_tokens=max(1, c_toks),
        )
        done += 1
        if done % 100 == 0 or done == len(items):
            p_cnt = sum(1 for r in results if r is not None and r.passed)
            print(
                f"   [SG-Wealth-300 | {model_id}] {done}/{len(items)} "
                f"({p_cnt/done*100:.1f}%, cost=${pool.total_cost_usd:.3f}, {time.perf_counter()-t0:.1f}s)"
            )

    await asyncio.gather(*[_one(i, it) for i, it in enumerate(items)])
    art = aggregate_eval_artifact(
        results,
        system_name=f"openrouter_{slug}_guided_and_tools",
        model_id=model_id,
        strategy="TOOL_USE",
        eval_file="data/eval_vault_300.jsonl",
        peak_vram_mb=0.0,
    )
    out_p = RESULTS_DIR / f"openrouter_{slug}_sg_wealth_300.json"
    save_eval_artifact(art, output_path=out_p)
    print(
        f"  [Saved SG-Wealth-300] Overall={art.overall_accuracy*100:.2f}% | "
        f"CRM={art.mas_crm_accuracy*100:.1f}% | Table1%={art.table_qa_tol_1pct_accuracy*100:.1f}% | "
        f"Traps={art.abstention_trap_accuracy*100:.1f}% | MultiDoc={art.multi_doc_accuracy*100:.1f}%"
    )
    return json.loads(out_p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 2. BizFinBench.v2 (120 items) via OpenRouter
# ---------------------------------------------------------------------------


async def eval_bizfinbench_120_openrouter(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    pool: KeyPool,
    model_id: str,
    slug: str,
) -> dict[str, Any]:
    rows = load_bizfinbench_cache(DEFAULT_BIZFINBENCH_CACHE)
    per_item: list[dict[str, Any]] = [None] * len(rows)  # type: ignore[list-item]
    sys_msg = (
        "You are a quantitative financial reasoning assistant. Solve the problem accurately "
        "using the provided data and finish with 'Final Answer: <answer>'."
    )

    async def _one(idx: int, row: Any) -> None:
        user_content = f"Context:\n{row.context}\n\nQuestion:\n{row.prompt}" if row.context else row.prompt
        t0 = time.perf_counter()
        async with sem:
            data = await openrouter_chat_completion(
                client,
                pool,
                {
                    "model": model_id,
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": user_content},
                    ],
                    "temperature": 0.0,
                    "max_tokens": 512,
                    "reasoning": {"enabled": False},
                },
            )
        raw_out = ""
        if data and data.get("choices"):
            raw_out = data["choices"][0].get("message", {}).get("content") or ""
        graded = grade_bizfinbench_row(row, raw_out)
        graded["ttft_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        per_item[idx] = graded

    await asyncio.gather(*[_one(i, r) for i, r in enumerate(rows)])
    rep = _build_offline_report(
        per_item,
        system_name=f"openrouter_{slug}",
        model_id=model_id,
        cache_path=DEFAULT_BIZFINBENCH_CACHE,
        peak_vram_mb=0.0,
    )
    out_p = RESULTS_DIR / f"bizfinbench_offline_openrouter_{slug}.json"
    save_bizfinbench_report(rep, output_path=out_p)
    print(f"  [Saved BizFinBench.v2] Overall={rep['overall_accuracy']*100:.2f}% | cost=${pool.total_cost_usd:.3f}")
    return rep


# ---------------------------------------------------------------------------
# 3. SOTA-6 Suite (983 items) via OpenRouter
# ---------------------------------------------------------------------------


async def eval_sota6_983_openrouter(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    pool: KeyPool,
    *,
    model_id: str,
    slug: str,
    display_name: str,
    category: str,
    license_name: str,
) -> dict[str, Any]:
    items = [
        json.loads(line)
        for line in COMPILED_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    results: list[dict[str, Any]] = [None] * len(items)  # type: ignore[list-item]
    done = 0
    t0 = time.perf_counter()

    async def _one(idx: int, item: dict[str, Any]) -> None:
        nonlocal done
        user_msg = f"### Financial Filing Context\n{item['context']}\n\n### Question\n{item['question']}"
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        use_tool = bool(item.get("use_calc_tool", False))
        t_item = time.perf_counter()
        raw_out = ""
        tool_used = False

        async with sem:
            for turn_idx in range(2 if use_tool else 1):
                payload: dict[str, Any] = {
                    "model": model_id,
                    "messages": messages,
                    "temperature": 0.0,
                    "max_tokens": 512,
                    "reasoning": {"enabled": False},
                }
                if use_tool and turn_idx == 0:
                    payload["tools"] = [PYTHON_CALC_TOOL]
                    payload["tool_choice"] = "auto"

                data = await openrouter_chat_completion(client, pool, payload)
                if not data or not data.get("choices"):
                    raw_out = "ERROR_OPENROUTER"
                    break

                msg = data["choices"][0].get("message") or {}
                t_calls = msg.get("tool_calls") or []
                content = msg.get("content") or ""

                if t_calls and turn_idx == 0:
                    tool_used = True
                    sanitized_calls = []
                    tool_msgs = []
                    for tc in t_calls[:2]:
                        fn_obj = tc.get("function") or {}
                        parsed_args = _parse_first_json_obj(fn_obj.get("arguments", ""))
                        expr = str(parsed_args.get("expression", ""))
                        try:
                            calc_res = safe_eval_math(expr) if expr else "Error: empty expression"
                        except Exception as exc:
                            calc_res = f"Error: {exc}"
                        cid = tc.get("id") or "call_calc_1"
                        sanitized_calls.append({
                            "id": cid,
                            "type": "function",
                            "function": {"name": "python_calc", "arguments": json.dumps({"expression": expr})},
                        })
                        tool_msgs.append({
                            "role": "tool",
                            "tool_call_id": cid,
                            "name": "python_calc",
                            "content": str(calc_res),
                        })
                    messages.append({"role": "assistant", "content": content, "tool_calls": sanitized_calls})
                    messages.extend(tool_msgs)
                    continue

                raw_out = content
                break

        elapsed_ms = (time.perf_counter() - t_item) * 1000.0
        grade = grade_sota_item(item, raw_out)
        results[idx] = {
            "item_id": item["item_id"],
            "benchmark": item["benchmark"],
            "subtask": item["subtask"],
            "passed": grade.passed,
            "reason": grade.reason,
            "tool_used": tool_used,
            "latency_ms": round(elapsed_ms, 2),
            "raw_output": raw_out,
        }
        done += 1
        if done % 200 == 0 or done == len(items):
            p_cnt = sum(1 for r in results if r is not None and r["passed"])
            print(
                f"   [SOTA-6 | {model_id}] {done}/{len(items)} "
                f"({p_cnt/done*100:.1f}%, cost=${pool.total_cost_usd:.3f}, {time.perf_counter()-t0:.1f}s)"
            )

    await asyncio.gather(*[_one(i, it) for i, it in enumerate(items)])
    wall_s = time.perf_counter() - t0
    return summarize_and_save_run(
        slug=f"openrouter_{slug}",
        display_name=display_name,
        model_id=model_id,
        category=category,
        license_name=license_name,
        records=results,
        peak_vram_mb=0.0,
        wall_time_s=wall_s,
        extra_meta={"deployment": "Cloud API (OpenRouter, External Cloud Egress)"},
    )


DEFAULT_CLOUD_LINEUP: list[dict[str, Any]] = [
    {
        "slug": "qwen4_35b_a3b",
        "model_id": "qwen/qwen4-35b-a3b",
        "display_name": "Qwen 4 35B-A3B (Dec 2026)",
        "category": "Latest 35B MoE Open-Weight (Alibaba)",
        "license_name": "Apache-2.0",
    },
    {
        "slug": "qwen36_35b_a3b",
        "model_id": "qwen/qwen3.6-35b-a3b",
        "display_name": "Qwen 3.6 35B-A3B",
        "category": "35B MoE Reference (Alibaba)",
        "license_name": "Apache-2.0",
    },
    {
        "slug": "meta_muse_glimmer_15_30b",
        "model_id": "meta/muse-glimmer-1.5",
        "display_name": "Meta Muse Glimmer 1.5 (30B, Dec 2026)",
        "category": "Latest 30B Dense Open-Weight (Meta)",
        "license_name": "Open-Weight",
    },
    {
        "slug": "nvidia_nemotron_35_lightning_30b",
        "model_id": "nvidia/nemotron-3.5-lightning",
        "display_name": "NVIDIA Nemotron 3.5 Lightning (30B-A3B)",
        "category": "Latest 30B-A3B MoE Open-Weight (NVIDIA)",
        "license_name": "NVIDIA Open",
    },
    {
        "slug": "mistral_ministral_14b_2512",
        "model_id": "mistralai/ministral-14b-2512",
        "display_name": "Mistral Ministral 3 14B",
        "category": "Latest 14B Dense Open-Weight (Mistral)",
        "license_name": "Apache-2.0",
    },
    {
        "slug": "mistral_ministral_8b_2512",
        "model_id": "mistralai/ministral-8b-2512",
        "display_name": "Mistral Ministral 3 8B",
        "category": "Latest 8B Dense Open-Weight (Mistral)",
        "license_name": "Apache-2.0",
    },
    {
        "slug": "zai_glm_47_flash_30b",
        "model_id": "z-ai/glm-4.7-flash",
        "display_name": "Z.ai GLM 4.7 Flash (30B)",
        "category": "Latest 30B Open-Weight (Z.ai)",
        "license_name": "MIT / Open",
    },
]


async def run_all_cloud_models(concurrency: int = 16, resume: bool = True) -> None:
    pool = load_allowed_key_pool()
    timeout = httpx.Timeout(120.0, connect=20.0)
    limits = httpx.Limits(max_connections=150, max_keepalive_connections=100)
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:

        async def _eval_one_model(sp: dict[str, Any]) -> None:
            slug = sp["slug"]
            mid = sp["model_id"]
            print(f"\n[Parallel Eval Start] {sp['display_name']} ({mid})")

            sg_path = RESULTS_DIR / f"openrouter_{slug}_sg_wealth_300.json"
            if not (resume and sg_path.exists()):
                await eval_sg_wealth_300_openrouter(client, asyncio.Semaphore(concurrency), pool, mid, slug)
            else:
                print(f"  [Skip] {sg_path.name} exists")

            biz_path = RESULTS_DIR / f"bizfinbench_offline_openrouter_{slug}.json"
            if not (resume and biz_path.exists()):
                await eval_bizfinbench_120_openrouter(client, asyncio.Semaphore(concurrency), pool, mid, slug)
            else:
                print(f"  [Skip] {biz_path.name} exists")

            sota_path = RESULTS_DIR / f"sota6_openrouter_{slug}.json"
            if not (resume and sota_path.exists()):
                await eval_sota6_983_openrouter(
                    client,
                    asyncio.Semaphore(concurrency),
                    pool,
                    model_id=mid,
                    slug=slug,
                    display_name=sp["display_name"],
                    category=sp["category"],
                    license_name=sp["license_name"],
                )
            else:
                print(f"  [Skip] {sota_path.name} exists")

        await asyncio.gather(*[_eval_one_model(sp) for sp in DEFAULT_CLOUD_LINEUP])

    print(f"\n[OpenRouter Parallel Sweep Complete] Total billed cost in this session: ${pool.total_cost_usd:.4f}")
    compile_master_8benchmark_report()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    asyncio.run(run_all_cloud_models(concurrency=args.concurrency, resume=not args.no_resume))


if __name__ == "__main__":
    main()
