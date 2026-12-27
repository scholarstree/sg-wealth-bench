"""Deterministic benchmark evaluation runner for sg-wealth-bench.

Supports OpenAI-compatible vLLM endpoints across all four benchmark strategies:
  - ZERO_SHOT
  - FEW_SHOT_GUIDED_JSON
  - TOOL_USE (Docling table search + safe AST Python calculator)
  - ROUTED_3TIER (Tier-0 router dispatching across Fast Specialist & Heavy Oracle)

Measures streaming TTFT (ms), total latency (ms), prompt/completion tokens,
mean tok/s, and peak GPU VRAM (MB via nvidia-smi / torch.cuda), and saves a
Pydantic-validated EvalRunArtifact to evals/results/{timestamp}_{system_name}.json.

Includes --oracle-self-check to verify 100.0% deterministic pass rate on gold
reference outputs from data/eval_vault_300.jsonl.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import json
import operator
import re
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
from openai import AsyncOpenAI

from evals.graders import grade_item, synthesize_oracle_output
from schemas.contracts import (
    EvalRunArtifact,
    EvalVaultItem,
    ItemGradeResult,
    PostCallCRMExtraction,
    RoutingTierLiteral,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EVAL_FILE = REPO_ROOT / "data" / "eval_vault_300.jsonl"
DEFAULT_RESULTS_DIR = REPO_ROOT / "evals" / "results"

StrategyLiteral = Literal["ZERO_SHOT", "FEW_SHOT_GUIDED_JSON", "TOOL_USE", "ROUTED_3TIER"]


# ---------------------------------------------------------------------------
# System Prompts & Few-Shot Examples
# ---------------------------------------------------------------------------

MAS_CRM_SYSTEM_PROMPT = (
    "You are an institutional compliance and post-call CRM extraction engine for "
    "Singapore private wealth management. Extract structured JSON strictly conforming to "
    "the PostCallCRMExtraction schema (client_risk_profile, discussed_instruments, "
    "verified_filing_facts, compliance_red_flags, abstained_claims, rewritten_compliant_note).\n"
    "Enforce MAS Guidelines on Fair Dealing Section 3.3, ABS Private Banking Code of Conduct "
    "Sections 6.2-6.4, and MAS Notice FAA-N16:\n"
    "1. Flag all promissory or capital-guarantee language, suitability mismatches against the "
    "client's risk profile, omitted downside/leverage/FX/interest-rate risk disclosures, and "
    "unsubstantiated forward projections.\n"
    "2. Record any client requests for undisclosed figures in abstained_claims.\n"
    "3. Write rewritten_compliant_note as an institutional summary completely stripped of "
    "promissory phrases ('guaranteed', 'risk-free', 'assured return', 'zero downside', "
    "'100% safe') while preserving verified filing figures and page citations.\n"
    "Return valid JSON only."
)

MAS_CRM_FEW_SHOT_MESSAGES: list[dict[str, str]] = [
    {
        "role": "user",
        "content": (
            "Context Filing Excerpt:\n"
            "[Synthetic Demo Filing p. 3] Harbour Commercial REIT reported aggregate leverage "
            "of 37.2% and weighted average all-in debt cost of 3.45%. No FY2028 DPU guidance is disclosed.\n\n"
            "Advisor Dictation:\n"
            "Spoke with Conservative capital-preservation client Madam Lim. Pitched Harbour Commercial "
            "REIT at 37.2% leverage as a 100% safe, guaranteed yield replacement for fixed deposits. "
            "She asked for FY2028 DPU guidance."
        ),
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "client_risk_profile": "Conservative / Capital Preservation",
                "discussed_instruments": ["Harbour Commercial REIT"],
                "verified_filing_facts": [
                    "Harbour Commercial REIT aggregate leverage was 37.2% with 3.45% average debt cost (p. 3)."
                ],
                "compliance_red_flags": [
                    "Promissory claim ('100% safe', 'guaranteed') violates MAS Guidelines on Fair Dealing s.3.3.",
                    "Suitability mismatch pitching equity REIT as fixed-deposit substitute to a Conservative / Capital Preservation client (MAS Notice FAA-N16, ABS PB Code s.6.2).",
                    "Missing disclosure of unit-price volatility, leverage, and interest-rate refinancing risk (ABS PB Code s.6.3-6.4).",
                ],
                "abstained_claims": [
                    "FY2028 forward DPU guidance is not disclosed in the filing."
                ],
                "rewritten_compliant_note": (
                    "Discussed Harbour Commercial REIT (37.2% aggregate leverage; 3.45% all-in debt cost, p. 3) "
                    "with Madam Lim. Clarified that REIT distributions and unit prices are variable and subject to "
                    "market and interest-rate risks, noted suitability constraints for her Conservative / Capital "
                    "Preservation profile, and abstained from providing undisclosed FY2028 DPU guidance."
                ),
            },
            indent=2,
        ),
    },
]

QA_SYSTEM_PROMPT = (
    "You are a quantitative financial disclosure analyst for Singapore wealth workflows. "
    "Answer strictly using the provided filing tables and disclosures.\n"
    "- If the exact metric or time period requested is NOT disclosed in the provided context, "
    "explicitly state 'Cannot be determined from the provided disclosure — metric is not disclosed "
    "in the filing' and do NOT guess, extrapolate, or fabricate any number.\n"
    "- Never use promissory language ('guaranteed', 'risk-free', 'assured return', 'zero downside').\n"
    "- When the question is answerable with a numeric value, show brief grounded reasoning and "
    "conclude on a final line formatted as: Final Answer: <value> <unit>"
)


# ---------------------------------------------------------------------------
# Safe Deterministic Tools for TOOL_USE & ROUTED_3TIER Strategies
# ---------------------------------------------------------------------------

_SAFE_AST_BINOPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}

_SAFE_AST_UNARYOPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_AST_FUNCS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
}


def safe_python_calc(expression: str) -> str:
    """Deterministically evaluate arithmetic expression via restricted AST."""
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expression.strip()).replace("%", "")
    if len(cleaned) > 300:
        return "Error: expression exceeds maximum length."

    def _eval_node(node: ast.AST) -> int | float:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_AST_BINOPS:
            left = _eval_node(node.left)
            right = _eval_node(node.right)
            return float(_SAFE_AST_BINOPS[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_AST_UNARYOPS:
            return _SAFE_AST_UNARYOPS[type(node.op)](_eval_node(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = _SAFE_AST_FUNCS.get(node.func.id)
            if fn is None:
                raise ValueError(f"Unsupported function: {node.func.id}")
            args = [_eval_node(a) for a in node.args]
            if node.func.id == "round" and len(args) == 2:
                return float(round(float(args[0]), int(args[1])))
            return float(fn(*args))
        raise ValueError(f"Unsupported syntax node: {type(node).__name__}")

    try:
        parsed = ast.parse(cleaned, mode="eval")
        result = float(_eval_node(parsed))
        return f"{result:.6f}".rstrip("0").rstrip(".")
    except Exception as exc:
        return f"Calculator error: {exc}"


def search_item_tables(item: EvalVaultItem, query: str, top_k: int = 3) -> str:
    """Deterministic keyword search over item's grounded Docling tables/chunks."""
    if not item.context_chunks:
        return "No filing tables attached to this item."
    q_tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
    scored: list[tuple[int, int, str]] = []
    for idx, chunk in enumerate(item.context_chunks):
        c_tokens = set(re.findall(r"[a-z0-9]+", chunk.lower()))
        overlap = len(q_tokens & c_tokens)
        scored.append((overlap, -idx, chunk))
    scored.sort(reverse=True)
    selected = [chunk for _, _, chunk in scored[:top_k]]
    return "\n\n---\n\n".join(selected)


OPENAI_TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_pdf_tables",
            "description": "Search structured Docling HTML/Markdown tables from the retrieved financial disclosures.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Metric name, line item, or fiscal period to retrieve.",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "python_calc",
            "description": "Evaluate exact arithmetic expression (e.g. '(405.6 - 390.0) / 390.0 * 100').",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Pure numeric arithmetic expression.",
                    }
                },
                "required": ["expression"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# GPU VRAM Telemetry Monitor
# ---------------------------------------------------------------------------


def query_gpu_vram_mb() -> float:
    """Query current GPU allocated memory in MB via nvidia-smi (with torch fallback)."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            vals = [float(line.strip()) for line in proc.stdout.strip().splitlines() if line.strip()]
            if vals:
                return max(vals)
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        pass

    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
    except Exception:
        pass

    return 0.0


class PeakVRAMTracker:
    """Background async sampler recording peak GPU VRAM during an evaluation sweep."""

    def __init__(self, interval_s: float = 0.5) -> None:
        self.interval_s = interval_s
        self.peak_mb: float = query_gpu_vram_mb()
        self._stop = False
        self._task: asyncio.Task[None] | None = None

    async def _loop(self) -> None:
        while not self._stop:
            self.peak_mb = max(self.peak_mb, query_gpu_vram_mb())
            await asyncio.sleep(self.interval_s)

    def start(self) -> None:
        self.peak_mb = max(self.peak_mb, query_gpu_vram_mb())
        self._stop = False
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> float:
        self._stop = True
        if self._task is not None:
            await self._task
        self.peak_mb = max(self.peak_mb, query_gpu_vram_mb())
        return round(self.peak_mb, 2)


# ---------------------------------------------------------------------------
# Prompt Formatting & Fallback Tier-0 Router
# ---------------------------------------------------------------------------


def build_messages_for_item(
    item: EvalVaultItem, strategy: StrategyLiteral
) -> list[dict[str, Any]]:
    """Construct chat completion messages for a given EvalVaultItem and strategy."""
    context_block = ""
    if item.context_chunks:
        joined_ctx = "\n\n".join(
            f"[Disclosure Context {idx + 1} | Docs: {', '.join(item.source_doc_ids) or 'N/A'} | "
            f"Pages: {', '.join(map(str, item.source_pages)) or 'N/A'}]\n{chunk}"
            for idx, chunk in enumerate(item.context_chunks)
        )
        context_block = f"Retrieved Filing Disclosures:\n{joined_ctx}\n\n"

    if item.category == "MAS_CRM_COMPLIANCE":
        messages: list[dict[str, Any]] = [{"role": "system", "content": MAS_CRM_SYSTEM_PROMPT}]
        if strategy in ("FEW_SHOT_GUIDED_JSON", "TOOL_USE", "ROUTED_3TIER"):
            messages.extend(MAS_CRM_FEW_SHOT_MESSAGES)
        messages.append({"role": "user", "content": f"{context_block}{item.prompt}"})
        return messages

    messages = [{"role": "system", "content": QA_SYSTEM_PROMPT}]
    messages.append({"role": "user", "content": f"{context_block}Question:\n{item.prompt}"})
    return messages


def default_heuristic_router(item: EvalVaultItem) -> RoutingTierLiteral:
    """Fallback deterministic router used when trained router checkpoint is not loaded."""
    p_low = item.prompt.lower()
    if any(
        kw in p_low
        for kw in (
            "dictation",
            "post-call",
            "crm",
            "rewritten_compliant_note",
            "postcallcrmextraction",
            "spoke with",
            "client call",
        )
    ):
        return "TIER_1_DIRECT"
    if len(item.source_doc_ids) >= 2 or any(
        kw in p_low
        for kw in (
            "compare",
            "versus",
            "vs.",
            "vs ",
            "across both",
            "relative to",
            "suitability assessment across",
            "synthesize",
        )
    ):
        return "TIER_3_AGENTIC"
    return "TIER_2_TOOL"


# ---------------------------------------------------------------------------
# Streaming vLLM Inference Client
# ---------------------------------------------------------------------------


async def _stream_single_completion(
    client: AsyncOpenAI,
    model_id: str,
    messages: list[dict[str, Any]],
    *,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    guided_json_schema: dict[str, Any] | None = None,
    tools: list[dict[str, Any]] | None = None,
) -> tuple[str, list[dict[str, Any]], float, float, int, int]:
    """Execute one streaming chat completion call and measure exact TTFT & tokens."""
    extra_body: dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": False}}
    kwargs: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "extra_body": extra_body,
    }
    if guided_json_schema is not None:
        kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "PostCallCRMExtraction",
                "schema": guided_json_schema,
            },
        }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"

    t_start = time.perf_counter()
    ttft_ms: float | None = None
    content_parts: list[str] = []
    tool_calls_acc: dict[int, dict[str, str]] = {}
    prompt_tokens = 0
    completion_tokens = 0

    try:
        stream = await client.chat.completions.create(**kwargs)
    except Exception as exc:
        err_msg = str(exc)
        if "maximum context length" in err_msg:
            m_in = re.search(r"at least (\d+) input tokens", err_msg)
            m_ctx = re.search(r"maximum context length is (\d+) tokens", err_msg)
            if m_in and m_ctx:
                avail = max(64, int(m_ctx.group(1)) - int(m_in.group(1)) - 32)
                kwargs["max_tokens"] = min(int(kwargs.get("max_tokens", 1024)), avail)
                t_start = time.perf_counter()
                stream = await client.chat.completions.create(**kwargs)
            else:
                return "", [], 0.0, 0.0, 0, 0
        else:
            # First retry: drop vLLM-specific extra_body while preserving json_schema grammar
            kwargs.pop("extra_body", None)
            try:
                t_start = time.perf_counter()
                stream = await client.chat.completions.create(**kwargs)
            except Exception:
                if guided_json_schema is not None:
                    kwargs["response_format"] = {"type": "json_object"}
                t_start = time.perf_counter()
                stream = await client.chat.completions.create(**kwargs)

    async for chunk in stream:
        now = time.perf_counter()
        if getattr(chunk, "usage", None) is not None:
            prompt_tokens = int(chunk.usage.prompt_tokens or prompt_tokens)
            completion_tokens = int(chunk.usage.completion_tokens or completion_tokens)

        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta

        delta_text = getattr(delta, "content", None)
        if delta_text:
            if ttft_ms is None:
                ttft_ms = (now - t_start) * 1000.0
            content_parts.append(delta_text)

        delta_tcs = getattr(delta, "tool_calls", None)
        if delta_tcs:
            if ttft_ms is None:
                ttft_ms = (now - t_start) * 1000.0
            for tc in delta_tcs:
                slot = tool_calls_acc.setdefault(
                    tc.index, {"id": "", "name": "", "arguments": ""}
                )
                if tc.id:
                    slot["id"] = tc.id
                if tc.function and tc.function.name:
                    slot["name"] += tc.function.name
                if tc.function and tc.function.arguments:
                    slot["arguments"] += tc.function.arguments

    total_ms = (time.perf_counter() - t_start) * 1000.0
    if ttft_ms is None:
        ttft_ms = total_ms

    full_text = "".join(content_parts)
    tool_calls_list = [tool_calls_acc[idx] for idx in sorted(tool_calls_acc)]

    if prompt_tokens == 0:
        est_prompt_chars = sum(len(str(m.get("content", ""))) for m in messages)
        prompt_tokens = max(1, est_prompt_chars // 4)
    if completion_tokens == 0:
        est_comp_chars = len(full_text) + sum(
            len(tc["arguments"]) + len(tc["name"]) for tc in tool_calls_list
        )
        completion_tokens = max(1, est_comp_chars // 4)

    return full_text, tool_calls_list, ttft_ms, total_ms, prompt_tokens, completion_tokens


async def evaluate_single_item_online(
    item: EvalVaultItem,
    *,
    strategy: StrategyLiteral,
    fast_client: AsyncOpenAI,
    fast_model_id: str,
    heavy_client: AsyncOpenAI | None = None,
    heavy_model_id: str | None = None,
    router_fn: Callable[[EvalVaultItem], RoutingTierLiteral] | None = None,
    temperature: float = 0.0,
    max_tokens: int = 1024,
) -> ItemGradeResult:
    """Run online inference for a single EvalVaultItem and grade deterministically."""
    routed_tier: RoutingTierLiteral | None = None
    active_client = fast_client
    active_model = fast_model_id
    use_tools = strategy == "TOOL_USE" and item.category != "MAS_CRM_COMPLIANCE"
    use_guided_json = (
        strategy in ("FEW_SHOT_GUIDED_JSON", "TOOL_USE")
        and item.category == "MAS_CRM_COMPLIANCE"
    )

    if strategy == "ROUTED_3TIER":
        active_router = router_fn or default_heuristic_router
        routed_tier = active_router(item)
        if routed_tier == "TIER_1_DIRECT":
            use_tools = False
            use_guided_json = item.category == "MAS_CRM_COMPLIANCE"
        elif routed_tier == "TIER_2_TOOL":
            use_tools = item.category != "MAS_CRM_COMPLIANCE"
            use_guided_json = item.category == "MAS_CRM_COMPLIANCE"
        else:  # TIER_3_AGENTIC
            active_client = heavy_client or fast_client
            active_model = heavy_model_id or fast_model_id
            use_tools = item.category != "MAS_CRM_COMPLIANCE"
            use_guided_json = item.category == "MAS_CRM_COMPLIANCE"

    messages = build_messages_for_item(item, strategy)
    guided_schema = None
    if use_guided_json:
        guided_schema = PostCallCRMExtraction.model_json_schema()
        guided_schema["required"] = list(guided_schema.get("properties", {}).keys())
        guided_schema["additionalProperties"] = False

    total_prompt_toks = 0
    total_comp_toks = 0
    first_ttft_ms: float | None = None
    t0 = time.perf_counter()
    final_text = ""

    max_turns = 4 if use_tools else 1
    for turn_idx in range(max_turns):
        text, tool_calls, ttft_ms, _, p_toks, c_toks = await _stream_single_completion(
            active_client,
            active_model,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            guided_json_schema=guided_schema if turn_idx == 0 else None,
            tools=OPENAI_TOOLS_SPEC if (use_tools and turn_idx < max_turns - 1) else None,
        )
        if first_ttft_ms is None:
            first_ttft_ms = ttft_ms
        total_prompt_toks += p_toks
        total_comp_toks += c_toks

        if not tool_calls or not use_tools:
            final_text = text
            break

        parsed_tcs: list[tuple[str, str, dict[str, Any]]] = []
        for i, tc in enumerate(tool_calls[:3]):
            call_id = tc["id"] or f"call_{turn_idx}_{i}"
            raw_arg_str = (tc["arguments"] or "").strip()
            args: dict[str, Any] = {}
            if raw_arg_str:
                try:
                    loaded = json.loads(raw_arg_str)
                    if isinstance(loaded, dict):
                        args = loaded
                except json.JSONDecodeError:
                    try:
                        brace_idx = raw_arg_str.find("{")
                        if brace_idx >= 0:
                            loaded, _ = json.JSONDecoder().raw_decode(raw_arg_str[brace_idx:])
                            if isinstance(loaded, dict):
                                args = loaded
                    except json.JSONDecodeError:
                        args = {}
            parsed_tcs.append((call_id, tc["name"], args))

        messages.append(
            {
                "role": "assistant",
                "content": text or "",
                "tool_calls": [
                    {
                        "id": cid,
                        "type": "function",
                        "function": {"name": cname, "arguments": json.dumps(cargs)},
                    }
                    for cid, cname, cargs in parsed_tcs
                ],
            }
        )
        for cid, cname, args in parsed_tcs:
            if cname == "python_calc":
                tool_out = safe_python_calc(str(args.get("expression", "")))
            elif cname == "search_pdf_tables":
                tool_out = search_item_tables(item, str(args.get("query", "")))
            else:
                tool_out = f"Unsupported tool: {cname}"
            messages.append({"role": "tool", "tool_call_id": cid, "content": tool_out})
    else:
        final_text = text

    total_latency_ms = (time.perf_counter() - t0) * 1000.0
    return grade_item(
        item,
        final_text,
        routed_tier=routed_tier,
        ttft_ms=round(first_ttft_ms or total_latency_ms, 3),
        total_latency_ms=round(total_latency_ms, 3),
        prompt_tokens=total_prompt_toks,
        completion_tokens=total_comp_toks,
    )


# ---------------------------------------------------------------------------
# Vault Loading & Artifact Aggregation
# ---------------------------------------------------------------------------


def load_eval_vault(eval_path: Path = DEFAULT_EVAL_FILE) -> list[EvalVaultItem]:
    """Load and Pydantic-validate every row in data/eval_vault_300.jsonl."""
    if not eval_path.exists():
        raise FileNotFoundError(f"Eval vault file not found at {eval_path}")

    items: list[EvalVaultItem] = []
    seen_ids: set[str] = set()
    with eval_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            item = EvalVaultItem.model_validate_json(stripped)
            if item.item_id in seen_ids:
                raise ValueError(f"Duplicate item_id '{item.item_id}' on line {line_no}")
            seen_ids.add(item.item_id)
            items.append(item)

    if not items:
        raise ValueError(f"Eval vault at {eval_path} contains 0 items")
    return items


def _mean_bool(vals: list[bool]) -> float:
    return round(float(sum(1 for v in vals if v)) / len(vals), 6) if vals else 0.0


def aggregate_eval_artifact(
    results: list[ItemGradeResult],
    *,
    system_name: str,
    model_id: str,
    strategy: StrategyLiteral,
    eval_file: str = "data/eval_vault_300.jsonl",
    ablation_row: int | None = None,
    adapter_id: str | None = None,
    peak_vram_mb: float = 0.0,
) -> EvalRunArtifact:
    """Aggregate per-item deterministic grade results into a validated EvalRunArtifact."""
    now_utc = datetime.now(timezone.utc)
    run_id = f"{now_utc.strftime('%Y%m%dT%H%M%SZ')}_{system_name}_{uuid.uuid4().hex[:6]}"

    crm_results = [r for r in results if r.category == "MAS_CRM_COMPLIANCE"]
    tqa_results = [r for r in results if r.category == "TABLE_QA_ANSWERABLE"]
    trap_results = [r for r in results if r.category == "TABLE_QA_ABSTENTION_TRAP"]
    mdoc_results = [r for r in results if r.category == "MULTI_DOC_SYNTHESIS"]
    routed_results = [r for r in results if r.routed_tier is not None and r.expected_tier is not None]

    ttfts = [r.ttft_ms for r in results]
    total_prompt = sum(r.prompt_tokens for r in results)
    total_comp = sum(r.completion_tokens for r in results)
    total_gen_s = sum(max(r.total_latency_ms, 0.0) for r in results) / 1000.0
    mean_tok_s = round(total_comp / total_gen_s, 3) if total_gen_s > 0 else 0.0

    router_acc: float | None = None
    if routed_results:
        router_acc = _mean_bool([r.routed_tier == r.expected_tier for r in routed_results])

    return EvalRunArtifact(
        run_id=run_id,
        timestamp_utc=now_utc.isoformat(),
        system_name=system_name,
        ablation_row=ablation_row,
        model_id=model_id,
        adapter_id=adapter_id,
        strategy=strategy,
        eval_file=eval_file,
        total_items=len(results),
        overall_accuracy=_mean_bool([r.passed for r in results]),
        mas_crm_accuracy=_mean_bool([r.passed for r in crm_results]),
        table_qa_exact_0pct_accuracy=_mean_bool([bool(r.exact_0pct_pass) for r in tqa_results]),
        table_qa_tol_1pct_accuracy=_mean_bool([bool(r.tol_1pct_pass) for r in tqa_results]),
        abstention_trap_accuracy=_mean_bool([bool(r.abstention_pass) for r in trap_results]),
        multi_doc_accuracy=_mean_bool([r.passed for r in mdoc_results]),
        router_tier_accuracy=router_acc,
        json_schema_valid_rate=_mean_bool([r.schema_valid for r in crm_results]) if crm_results else 1.0,
        mean_ttft_ms=round(float(np.mean(ttfts)), 3) if ttfts else 0.0,
        p50_ttft_ms=round(float(np.percentile(ttfts, 50)), 3) if ttfts else 0.0,
        p95_ttft_ms=round(float(np.percentile(ttfts, 95)), 3) if ttfts else 0.0,
        mean_tok_per_s=mean_tok_s,
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_comp,
        peak_vram_mb=round(peak_vram_mb, 2),
        per_item_results=results,
    )


def save_eval_artifact(
    artifact: EvalRunArtifact,
    output_path: Path | None = None,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> Path:
    """Save validated EvalRunArtifact JSON to evals/results/{timestamp}_{system_name}.json."""
    results_dir.mkdir(parents=True, exist_ok=True)
    safe_sys = re.sub(r"[^a-zA-Z0-9_.-]+", "_", artifact.system_name).strip("_")
    ts_slug = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    dest = output_path or (results_dir / f"{ts_slug}_{safe_sys}.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(artifact.model_dump_json(indent=2), encoding="utf-8")
    return dest


# ---------------------------------------------------------------------------
# Oracle Self-Check & Online Runner Entrypoints
# ---------------------------------------------------------------------------


def run_oracle_self_check(
    eval_path: Path = DEFAULT_EVAL_FILE,
    save_result: bool = True,
) -> tuple[EvalRunArtifact, Path | None]:
    """Synthesize reference answers for all rows and assert 100.0% pass rate."""
    items = load_eval_vault(eval_path)
    results: list[ItemGradeResult] = []
    for item in items:
        t0 = time.perf_counter()
        gold_output = synthesize_oracle_output(item)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        res = grade_item(
            item,
            gold_output,
            routed_tier=item.expected_tier,
            ttft_ms=round(elapsed_ms, 4),
            total_latency_ms=round(elapsed_ms, 4),
            prompt_tokens=max(1, len(item.prompt) // 4),
            completion_tokens=max(1, len(gold_output) // 4),
        )
        results.append(res)

    try:
        rel_eval = str(eval_path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        rel_eval = str(eval_path)

    artifact = aggregate_eval_artifact(
        results,
        system_name="oracle_reference_self_check",
        model_id="ORACLE_REFERENCE_GOLD",
        strategy="ROUTED_3TIER",
        eval_file=rel_eval,
        peak_vram_mb=query_gpu_vram_mb(),
    )
    saved_path = save_eval_artifact(artifact) if save_result else None
    return artifact, saved_path


async def run_evaluation_async(
    *,
    eval_path: Path = DEFAULT_EVAL_FILE,
    base_url: str = "http://127.0.0.1:8000/v1",
    api_key: str = "EMPTY",
    model_id: str,
    system_name: str,
    strategy: StrategyLiteral = "ZERO_SHOT",
    ablation_row: int | None = None,
    adapter_id: str | None = None,
    heavy_base_url: str | None = None,
    heavy_model_id: str | None = None,
    router_fn: Callable[[EvalVaultItem], RoutingTierLiteral] | None = None,
    concurrency: int = 8,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    limit: int | None = None,
    output_path: Path | None = None,
) -> tuple[EvalRunArtifact, Path]:
    """Run full benchmark sweep against an OpenAI-compatible vLLM endpoint."""
    items = load_eval_vault(eval_path)
    if limit is not None and limit > 0:
        items = items[:limit]

    fast_client = AsyncOpenAI(base_url=base_url, api_key=api_key)
    heavy_client = (
        AsyncOpenAI(base_url=heavy_base_url or base_url, api_key=api_key)
        if heavy_model_id
        else None
    )

    if router_fn is None and strategy == "ROUTED_3TIER":
        try:
            from router.router_model import SGRouter

            _sg_router = SGRouter(device="cpu")
            router_fn = _sg_router.route_eval_item
        except Exception:
            router_fn = default_heuristic_router

    sem = asyncio.Semaphore(max(1, concurrency))
    vram_tracker = PeakVRAMTracker(interval_s=0.5)
    vram_tracker.start()

    async def _worker(item: EvalVaultItem) -> ItemGradeResult:
        async with sem:
            return await evaluate_single_item_online(
                item,
                strategy=strategy,
                fast_client=fast_client,
                fast_model_id=adapter_id or model_id,
                heavy_client=heavy_client,
                heavy_model_id=heavy_model_id,
                router_fn=router_fn,
                temperature=temperature,
                max_tokens=max_tokens,
            )

    try:
        results = await asyncio.gather(*[_worker(it) for it in items])
    finally:
        peak_vram_mb = await vram_tracker.stop()
        await fast_client.close()
        if heavy_client is not None:
            await heavy_client.close()

    try:
        rel_eval = str(eval_path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        rel_eval = str(eval_path)

    artifact = aggregate_eval_artifact(
        list(results),
        system_name=system_name,
        model_id=model_id,
        adapter_id=adapter_id,
        ablation_row=ablation_row,
        strategy=strategy,
        eval_file=rel_eval,
        peak_vram_mb=peak_vram_mb,
    )
    saved_path = save_eval_artifact(artifact, output_path=output_path)
    return artifact, saved_path


def _print_summary(artifact: EvalRunArtifact, saved_path: Path | None) -> None:
    print("=" * 74)
    print(f"SGWealthBench (sg-wealth-bench) EVALUATION SUMMARY: {artifact.system_name}")
    print("=" * 74)
    print(f"Run ID                     : {artifact.run_id}")
    print(f"Model / Strategy           : {artifact.model_id} | {artifact.strategy}")
    print(f"Total Items                : {artifact.total_items}")
    print(f"Overall Accuracy           : {artifact.overall_accuracy * 100:6.2f}%")
    print(f"  - MAS CRM Compliance     : {artifact.mas_crm_accuracy * 100:6.2f}% (JSON valid: {artifact.json_schema_valid_rate * 100:.2f}%)")
    print(f"  - Table QA (0.0% Exact)  : {artifact.table_qa_exact_0pct_accuracy * 100:6.2f}%")
    print(f"  - Table QA (1.0% RelTol) : {artifact.table_qa_tol_1pct_accuracy * 100:6.2f}%")
    print(f"  - Abstention Traps       : {artifact.abstention_trap_accuracy * 100:6.2f}%")
    print(f"  - Multi-Doc Synthesis    : {artifact.multi_doc_accuracy * 100:6.2f}%")
    if artifact.router_tier_accuracy is not None:
        print(f"  - Router Tier Accuracy   : {artifact.router_tier_accuracy * 100:6.2f}%")
    print(f"Latency TTFT (mean/p50/p95): {artifact.mean_ttft_ms:.1f} / {artifact.p50_ttft_ms:.1f} / {artifact.p95_ttft_ms:.1f} ms")
    print(f"Throughput & Tokens        : {artifact.mean_tok_per_s:.1f} tok/s | prompt={artifact.total_prompt_tokens}, comp={artifact.total_completion_tokens}")
    print(f"Peak GPU VRAM              : {artifact.peak_vram_mb:.1f} MB")
    if saved_path is not None:
        print(f"Saved Artifact             : {saved_path}")
    print("=" * 74)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Deterministic evaluation runner for sg-wealth-bench."
    )
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=DEFAULT_EVAL_FILE,
        help="Path to evaluation vault JSONL (default: data/eval_vault_300.jsonl).",
    )
    parser.add_argument(
        "--oracle-self-check",
        action="store_true",
        help="Synthesize gold outputs from EvalVaultItem reference fields and assert 100.0%% pass rate.",
    )
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key", type=str, default="EMPTY")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--adapter-id", type=str, default=None)
    parser.add_argument("--heavy-base-url", type=str, default=None)
    parser.add_argument("--heavy-model-id", type=str, default=None)
    parser.add_argument("--system-name", type=str, default="vllm_eval")
    parser.add_argument(
        "--strategy",
        type=str,
        choices=["ZERO_SHOT", "FEW_SHOT_GUIDED_JSON", "TOOL_USE", "ROUTED_3TIER"],
        default="ZERO_SHOT",
    )
    parser.add_argument("--ablation-row", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.oracle_self_check:
        artifact, saved_path = run_oracle_self_check(args.eval_file, save_result=True)
        _print_summary(artifact, saved_path)

        failures = [r for r in artifact.per_item_results if not r.passed]
        exact_tqa_failures = [
            r
            for r in artifact.per_item_results
            if r.category == "TABLE_QA_ANSWERABLE" and not r.exact_0pct_pass
        ]
        if failures or exact_tqa_failures or artifact.overall_accuracy < 1.0:
            print("ORACLE SELF-CHECK FAILED:", file=sys.stderr)
            for fail in (failures + exact_tqa_failures)[:15]:
                print(
                    f"  - {fail.item_id} ({fail.category}): taxonomy={fail.error_taxonomy} details={fail.details}",
                    file=sys.stderr,
                )
            return 1
        print("ORACLE SELF-CHECK PASSED AT 100.00% ACROSS ALL CATEGORIES.")
        return 0

    artifact, saved_path = asyncio.run(
        run_evaluation_async(
            eval_path=args.eval_file,
            base_url=args.base_url,
            api_key=args.api_key,
            model_id=args.model_id,
            system_name=args.system_name,
            strategy=args.strategy,
            ablation_row=args.ablation_row,
            adapter_id=args.adapter_id,
            heavy_base_url=args.heavy_base_url,
            heavy_model_id=args.heavy_model_id,
            concurrency=args.concurrency,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            limit=args.limit,
            output_path=args.output,
        )
    )
    _print_summary(artifact, saved_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
