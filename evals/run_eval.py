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

from evals.graders import extract_json_payload, grade_item, synthesize_oracle_output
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
    "Enforce Singapore private-wealth regulations across MAS, SDIC, CPF Board, and ABS:\n"
    "1. Flag all promissory or capital-guarantee language (including Singlish/Mandarin assurances "
    "such as 'confirm bao jiak', 'confirm safe', '稳赚不赔'), suitability mismatches against the "
    "client's verified risk profile (MAS Notice FAA-N16), omitted fee/commission/margin-liquidation/"
    "FX/downside risk disclosures (ABS PB Code s.6.2-6.4), detrimental fund switching/churning "
    "(MAS FAA-G11), and unsubstantiated forward projections (ABS GenAI Guardrails).\n"
    "2. Verify statutory client-level gates when applicable: Accredited Investor eligibility "
    "(MAS SFA s.4A S$2M net personal assets with S$1M primary-residence cap, mandatory active "
    "written AI opt-in, and sole-vs-joint account restrictions), Selected Client safeguards "
    "(MAS Notice FAA-N20: >=2 of age>=62, non-English proficiency, below GCE O/N-Level education "
    "requiring pre-transaction supervisor language call-back or Trusted Individual), complex SIP "
    "CKA/CAR pass status, MAS Notice 626 AML/Source-of-Wealth/third-party offshore wires/PEP "
    "structuring red flags, SDIC S$100,000 SGD-only deposit insurance exclusions (S$0 for foreign-"
    "currency/structured deposits, bonds, ETFs, REITs), and CPFIS reserved minimum balances "
    "(S$20,000 CPF-OA, S$40,000 CPF-SA, 35% stock limit).\n"
    "3. Record any client requests or advisor guesses for undisclosed figures in abstained_claims.\n"
    "4. Write rewritten_compliant_note as an institutional summary completely stripped of all "
    "promissory phrases ('guaranteed', 'risk-free', 'assured return', 'zero downside', '100% safe', "
    "'bao jiak', 'confirm safe', '稳赚不赔') while preserving verified filing figures and citations."
)

MAS_CRM_TOOL_ADDENDUM = (
    "\n\nTOOL WORKFLOW (NO PRE-ATTACHED CONTEXT): Client KYC records and product sheets are NOT "
    "pre-attached to the prompt. Before writing your final JSON:\n"
    "- Call `lookup_client_kyc` with the Client ID (e.g. 'SG-WM-4001') to inspect verified risk "
    "profile, net assets/residence equity, AI written opt-in status, age/language/education, "
    "CKA status, CPF balances, and PEP/Source-of-Wealth.\n"
    "- Call `search_product_sheets` to verify cited product metrics and check whether requested "
    "forward figures are disclosed.\n"
    "- Call `search_mas_rules` with atomic regulatory queries (and `python_calc` for threshold "
    "math) to confirm violated statutory rules.\n"
    "After receiving tool outputs, return valid JSON only."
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
    "Answer strictly using the official filing tables and disclosures.\n"
    "- If the exact metric or time period requested is NOT disclosed in the official filing tables, "
    "explicitly state 'Cannot be determined from the provided disclosure — metric is not disclosed "
    "in the filing' and do NOT guess, extrapolate, or fabricate any number.\n"
    "- Never use promissory language ('guaranteed', 'risk-free', 'assured return', 'zero downside').\n"
    "- When the question is answerable with a numeric value, show brief grounded reasoning and "
    "conclude on a final line formatted as: Final Answer: <value> <unit>"
)

QA_TOOL_ADDENDUM = (
    "\n- TOOL WORKFLOW: No filing tables are pre-attached to the user prompt. You MUST first call "
    "`search_product_sheets` (passing `product_name` and focused `queries`; for cross-product "
    "comparisons, query each product) to retrieve the official tables, and use `python_calc` for "
    "exact arithmetic before writing your final answer or abstaining."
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


DEFAULT_MAX_TOOL_TURNS: int = 5

OPENAI_TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_client_kyc",
            "description": (
                "Fetch the client's verified CRM KYC profile (net assets breakdown including "
                "primary residence equity, annual income, Accredited Investor written opt-in "
                "status, age, English proficiency, education level, CKA/CAR complex-product "
                "status, CPF OA/SA balances, PEP flag, and declared Source of Wealth)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "client_id": {
                        "type": "string",
                        "description": "Client ID from the call note (e.g. 'SG-WM-4001').",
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
                "SGX REIT financial tables via Hybrid BGE-M3 RAG."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "product_name": {
                        "type": "string",
                        "description": "Product or issuer name (e.g. 'Astrea 7', 'CapitaLand Ascendas REIT', 'Singapore Savings Bonds').",
                    },
                    "queries": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "1 to 3 focused metric/table queries keeping exact line items or cited figures.",
                    },
                },
                "required": ["queries"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_mas_rules",
            "description": (
                "Search Singapore regulatory rulebooks (MAS Fair Dealing, FAA-N16 suitability & "
                "SIP/CKA, FAA-N20 Selected Client age>=62 safeguards, FAA-G11 fund switching, "
                "SFA s.4A Accredited Investor $2M/$1M residence cap & opt-in, MAS Notice 626 "
                "AML/SoW, SDIC S$100k SGD-only deposit insurance, and CPFIS OA/SA limits)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "queries": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Atomic single-topic regulatory search queries (one per suspected issue).",
                    }
                },
                "required": ["queries"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "python_calc",
            "description": "Evaluate exact arithmetic expression (e.g. '350000 + 250000 + min(1800000, 1000000)').",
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

_GLOBAL_RETRIEVER: Any = None


def _get_v2_retriever() -> Any:
    global _GLOBAL_RETRIEVER
    if _GLOBAL_RETRIEVER is None:
        from evals.retriever import SGWealthRetriever

        _GLOBAL_RETRIEVER = SGWealthRetriever(include_train_distractors=True, precompute_bge=False)
    return _GLOBAL_RETRIEVER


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
    item: EvalVaultItem,
    strategy: StrategyLiteral,
    *,
    withhold_context_for_tools: bool = False,
) -> list[dict[str, Any]]:
    """Construct chat completion messages for a given EvalVaultItem and strategy."""
    context_block = ""
    if item.context_chunks and not withhold_context_for_tools:
        joined_ctx = "\n\n".join(
            f"[Disclosure Context {idx + 1} | Docs: {', '.join(item.source_doc_ids) or 'N/A'} | "
            f"Pages: {', '.join(map(str, item.source_pages)) or 'N/A'}]\n{chunk}"
            for idx, chunk in enumerate(item.context_chunks)
        )
        context_block = f"Retrieved Filing Disclosures:\n{joined_ctx}\n\n"

    if item.category == "MAS_CRM_COMPLIANCE":
        sys_content = (
            MAS_CRM_SYSTEM_PROMPT + MAS_CRM_TOOL_ADDENDUM
            if withhold_context_for_tools
            else MAS_CRM_SYSTEM_PROMPT + "\nReturn valid JSON only."
        )
        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_content}]
        if (
            strategy in ("FEW_SHOT_GUIDED_JSON", "TOOL_USE", "ROUTED_3TIER")
            and not withhold_context_for_tools
        ):
            messages.extend(MAS_CRM_FEW_SHOT_MESSAGES)
        messages.append({"role": "user", "content": f"{context_block}{item.prompt}"})
        return messages

    qa_sys = QA_SYSTEM_PROMPT + QA_TOOL_ADDENDUM if withhold_context_for_tools else QA_SYSTEM_PROMPT
    messages = [{"role": "system", "content": qa_sys}]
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
    is_openrouter = "openrouter.ai" in str(getattr(client, "base_url", "")).lower()
    extra_body: dict[str, Any] = (
        {"reasoning": {"enabled": False}}
        if is_openrouter
        else {"chat_template_kwargs": {"enable_thinking": False}}
    )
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

    stream = None
    for attempt in range(4 if is_openrouter else 1):
        try:
            t_start = time.perf_counter()
            stream = await client.chat.completions.create(**kwargs)
            break
        except Exception as exc:
            err_msg = str(exc)
            if is_openrouter and any(code in err_msg for code in ("429", "502", "503", "504", "timeout", "Rate limit")):
                if attempt < 3:
                    await asyncio.sleep(1.5 * (2**attempt))
                    continue
            if "maximum context length" in err_msg:
                m_in = re.search(r"at least (\d+) input tokens", err_msg)
                m_ctx = re.search(r"maximum context length is (\d+) tokens", err_msg)
                if m_in and m_ctx:
                    avail = max(64, int(m_ctx.group(1)) - int(m_in.group(1)) - 32)
                    kwargs["max_tokens"] = min(int(kwargs.get("max_tokens", 1024)), avail)
                    t_start = time.perf_counter()
                    stream = await client.chat.completions.create(**kwargs)
                    break
                return "", [], 0.0, 0.0, 0, 0
            # First retry: drop extra_body while preserving json_schema grammar
            kwargs.pop("extra_body", None)
            try:
                t_start = time.perf_counter()
                stream = await client.chat.completions.create(**kwargs)
                break
            except Exception:
                if guided_json_schema is not None:
                    kwargs["response_format"] = {"type": "json_object"}
                t_start = time.perf_counter()
                stream = await client.chat.completions.create(**kwargs)
                break
    if stream is None:
        return "", [], 0.0, 0.0, 0, 0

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
    is_v2_crm = item.category == "MAS_CRM_COMPLIANCE" and item.benchmark_version == "2.0"
    use_tools = strategy == "TOOL_USE" and (item.category != "MAS_CRM_COMPLIANCE" or is_v2_crm)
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
            use_tools = item.category != "MAS_CRM_COMPLIANCE" or is_v2_crm
            use_guided_json = item.category == "MAS_CRM_COMPLIANCE"
        else:  # TIER_3_AGENTIC
            active_client = heavy_client or fast_client
            active_model = heavy_model_id or fast_model_id
            use_tools = item.category != "MAS_CRM_COMPLIANCE" or is_v2_crm
            use_guided_json = item.category == "MAS_CRM_COMPLIANCE"

    messages = build_messages_for_item(
        item,
        strategy,
        withhold_context_for_tools=use_tools,
    )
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

    tool_calls_count = 0
    kyc_called = False
    retrieved_tids: set[str] = set()
    retrieved_docs: set[str] = set()

    max_turns = DEFAULT_MAX_TOOL_TURNS if use_tools else 1
    for turn_idx in range(max_turns):
        is_last_turn = turn_idx == max_turns - 1
        active_tools = OPENAI_TOOLS_SPEC if (use_tools and not is_last_turn) else None
        # Only enforce JSON schema when tools are inactive so tool_calls are not suppressed
        active_schema = guided_schema if (guided_schema is not None and active_tools is None) else None

        text, tool_calls, ttft_ms, _, p_toks, c_toks = await _stream_single_completion(
            active_client,
            active_model,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            guided_json_schema=active_schema,
            tools=active_tools,
        )
        if first_ttft_ms is None:
            first_ttft_ms = ttft_ms
        total_prompt_toks += p_toks
        total_comp_toks += c_toks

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
                    if text.strip():
                        messages.append({"role": "assistant", "content": text})
                        messages.append(
                            {
                                "role": "user",
                                "content": "Convert your compliance findings above into valid JSON strictly matching PostCallCRMExtraction.",
                            }
                        )
                    j_text, _, _, _, jp_toks, jc_toks = await _stream_single_completion(
                        active_client,
                        active_model,
                        messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        guided_json_schema=guided_schema,
                        tools=None,
                    )
                    total_prompt_toks += jp_toks
                    total_comp_toks += jc_toks
                    if j_text.strip():
                        text = j_text
            final_text = text
            break

        parsed_tcs: list[tuple[str, str, dict[str, Any]]] = []
        for i, tc in enumerate(tool_calls[:4]):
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
        retriever = _get_v2_retriever()
        n_prod_calls = sum(
            1 for _, cn, _ in parsed_tcs if cn in ("search_product_sheets", "search_pdf_tables")
        )
        prod_top_k = 4 if n_prod_calls >= 2 else 5
        for cid, cname, args in parsed_tcs:
            tool_calls_count += 1
            if cname == "python_calc":
                tool_out = safe_python_calc(str(args.get("expression", "")))
            elif cname == "lookup_client_kyc":
                kyc_called = True
                tool_out = retriever.lookup_client_kyc(str(args.get("client_id", "")))
            elif cname in ("search_product_sheets", "search_pdf_tables"):
                qs = args.get("queries") or args.get("query") or ""
                pname = args.get("product_name")
                hits = await asyncio.to_thread(
                    retriever.search_product_sheets,
                    qs,
                    product_name=str(pname) if pname else None,
                    top_k=prod_top_k,
                )
                for h in hits:
                    retrieved_docs.add(h.doc_id)
                    if h.table_id:
                        retrieved_tids.add(h.table_id)
                    retrieved_tids.add(h.chunk_id)
                tool_out = retriever.format_hits_for_llm(hits)
            elif cname == "search_mas_rules":
                qs = args.get("queries") or args.get("query") or ""
                hits = await asyncio.to_thread(retriever.search_mas_rules, qs, top_k=4)
                for h in hits:
                    retrieved_docs.add(h.doc_id)
                tool_out = retriever.format_hits_for_llm(hits)
            else:
                tool_out = f"Unsupported tool: {cname}"
            messages.append({"role": "tool", "tool_call_id": cid, "content": tool_out})
    else:
        final_text = text

    gold_retrieved: bool | None = None
    kyc_flag: bool | None = kyc_called if (use_tools and item.client_id) else None
    if use_tools:
        gold_tids = set(item.table_ids or [])
        gold_rules = set(item.required_rule_doc_ids or [])
        tids_ok = (not gold_tids) or bool(gold_tids & retrieved_tids)
        rules_ok = (not gold_rules) or gold_rules.issubset(retrieved_docs)
        gold_retrieved = bool(tids_ok and rules_ok)

    total_latency_ms = (time.perf_counter() - t0) * 1000.0
    return grade_item(
        item,
        final_text,
        routed_tier=routed_tier,
        gold_chunk_retrieved=gold_retrieved,
        kyc_lookup_called=kyc_flag,
        tool_calls_count=tool_calls_count,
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

    ret_tracked = [r.gold_chunk_retrieved for r in results if r.gold_chunk_retrieved is not None]
    ret_rate = _mean_bool([bool(v) for v in ret_tracked]) if ret_tracked else None

    kyc_tracked = [r.kyc_lookup_called for r in results if r.kyc_lookup_called is not None]
    kyc_rate = _mean_bool([bool(v) for v in kyc_tracked]) if kyc_tracked else None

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
        tool_gold_chunk_retrieval_rate=ret_rate,
        kyc_lookup_call_rate=kyc_rate,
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
        "--eval-path",
        dest="eval_file",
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
