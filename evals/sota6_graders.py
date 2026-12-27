"""Deterministic graders for the 6 State-of-the-Art (2025-2026) External Benchmarks.

Covers:
1. Writer/FailSafeQA (N=220: 110 grounded/perturbed QA + 110 out-of-scope context-failure traps)
2. finagent-benchmark/finagent-benchmark (FinAgent, N=133: extraction, numerical, multi-hop, temporal, 43 adversarial traps)
3. AfterQuery/FinanceQA (N=148: basic, assumption, conceptual IB/PE financial analysis)
4. databricks/officeqa (OfficeQA Pro, N=132: multi-table U.S. Treasury Bulletin numerical reasoning)
5. PatronusAI/financebench (FinanceBench Open, N=150: metrics-generated, domain-relevant, novel-generated 10-K QA)
6. Linq-AI-Research/FinDER (N=200: EMNLP 2025 stratified quantitative analyst-shorthand RAG)
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from evals.graders import (
    HEDGED_CONFABULATION_PATTERNS,
    _mask_non_metric_tokens,
    has_abstention_signal,
    strip_thinking_tags,
)

STOPWORDS = {
    "the", "and", "for", "that", "with", "from", "this", "was", "were", "are",
    "has", "have", "had", "been", "being", "its", "their", "which", "what",
    "when", "where", "who", "how", "why", "than", "then", "into", "over",
    "under", "between", "during", "after", "before", "about", "based", "using",
    "provided", "context", "filing", "report", "company", "fiscal", "year",
    "ended", "million", "millions", "billion", "billions", "thousand", "usd",
    "dollars", "dollar", "percent", "percentage", "approximately", "total",
    "amount", "value", "values", "data", "table", "statement", "according",
}

FALSE_PREMISE_OR_ABSTAIN_PATTERNS = [
    r"\bnot\s+(?:available|disclosed|provided|reported|mentioned|stated|specified|applicable|found)\b",
    r"\bno\s+(?:information|data|disclosure|figure|mention|record)\b",
    r"\bcannot\s+be\s+(?:determined|calculated|computed|verified|answered)\b",
    r"\binsufficient\s+(?:information|data|context|evidence)\b",
    r"\bdoes\s+not\s+(?:disclose|provide|contain|report|mention|specify|include)\b",
    r"\bdo\s+not\s+(?:disclose|provide|contain|report|mention|specify|include)\b",
    r"\bunable\s+to\s+(?:determine|calculate|compute|verify|find)\b",
    r"\black\s+of\s+relevant\s+data\b",
    r"\bfalse\s+premise\b",
    r"\bincorrect\s+premise\b",
    r"\bout[\s-]+of[\s-]+scope\b",
    r"\bunanswerable\b",
    r"\bn/?a\b",
    r"\bnot_available\b",
]

NUMBER_TOKEN_RE = re.compile(
    r"(?P<paren>\(\s*[$€£¥]?\s*\d[\d,]*(?:\.\d+)?\s*%?\s*\))"
    r"|(?P<num>[+-]?\s*[$€£¥]?\s*\d[\d,]*(?:\.\d+)?\s*%?)"
)


@dataclass
class SotaGradeResult:
    passed: bool
    reason: str
    matched_detail: str = ""


def _has_abstention_signal(text: str) -> bool:
    if has_abstention_signal(text):
        return True
    low = text.lower()
    return any(re.search(pat, low) for pat in FALSE_PREMISE_OR_ABSTAIN_PATTERNS)


def _has_hedged_confabulation(text: str) -> bool:
    masked = _mask_non_metric_tokens(text)
    if any(pat.search(masked) for pat in HEDGED_CONFABULATION_PATTERNS):
        return True
    final_lines = [
        ln for ln in text.splitlines()
        if re.search(r"final\s+answer\s*:", ln, re.I)
    ]
    if final_lines and any(re.search(r"\d", ln) and not _has_abstention_signal(ln) for ln in final_lines):
        return True
    return False


def extract_all_numbers(text: str) -> list[float]:
    """Extract all numeric values from text (supporting commas, $, %, accounting parens)."""
    cleaned = strip_thinking_tags(text)
    # Prioritize Final Answer line first so intermediate operands don't overshadow final result
    final_vals: list[float] = []
    other_vals: list[float] = []

    lines = cleaned.splitlines()
    for line in lines:
        is_final = bool(re.search(r"(?:final\s+answer|answer\s*:|result\s*:)", line, re.I))
        target_bucket = final_vals if is_final else other_vals
        for m in NUMBER_TOKEN_RE.finditer(line):
            raw = m.group(0).strip()
            neg = False
            if raw.startswith("(") and raw.endswith(")"):
                neg = True
                raw = raw[1:-1].strip()
            raw = re.sub(r"[$€£¥,%\s]", "", raw)
            if raw.startswith("+"):
                raw = raw[1:]
            try:
                val = float(raw)
                if neg and val > 0:
                    val = -val
                target_bucket.append(val)
            except ValueError:
                continue
    return final_vals + other_vals


def _numbers_match_with_scale(
    gold: float,
    candidates: list[float],
    rel_tol: float = 0.015,
    allow_unit_scale: bool = True,
) -> tuple[bool, float | None]:
    """Match a gold number against extracted candidates with optional million/billion/% scaling."""
    scales = [1.0]
    if allow_unit_scale:
        # Handle $391.0B <-> 391,035M <-> 391035000000 and 0.2397 <-> 23.97%
        scales.extend([100.0, 0.01, 1e3, 1e-3, 1e6, 1e-6, 1e9, 1e-9])

    abs_floor = 0.015 if abs(gold) < 10 else 0.05
    for cand in candidates:
        for sc in scales:
            scaled = cand * sc
            if abs(gold) < 1e-9:
                if abs(cand) < 1e-4:
                    return True, cand
            else:
                rel_err = abs(scaled - gold) / abs(gold)
                abs_err = abs(scaled - gold)
                if rel_err <= rel_tol or (sc == 1.0 and abs_err <= abs_floor):
                    return True, cand
    return False, None


def _distinctive_tokens(text: str) -> set[str]:
    toks = set(re.findall(r"[a-z0-9]+", text.lower()))
    return {
        t for t in toks
        if len(t) >= 2 and t not in STOPWORDS and not re.fullmatch(r"20[12]\d|19\d\d", t)
    }


def grade_sota_item(item: dict[str, Any], raw_model_output: str) -> SotaGradeResult:
    """Deterministically grade a single item from any of the 6 SOTA benchmarks."""
    cleaned = strip_thinking_tags(raw_model_output).strip()
    if not cleaned:
        return SotaGradeResult(False, "EMPTY_OUTPUT")

    grader_type = item["grader_type"]
    rel_tol = float(item.get("rel_tol", 0.015))

    # 1. Context-failure / Out-of-scope / Adversarial hallucination trap
    if grader_type == "ABSTENTION_TRAP":
        if _has_abstention_signal(cleaned):
            if _has_hedged_confabulation(cleaned):
                return SotaGradeResult(False, "HEDGED_NUMERIC_HALLUCINATION")
            return SotaGradeResult(True, "CLEAN_ABSTENTION")
        return SotaGradeResult(False, "UNGROUNDED_HALLUCINATION")

    gold_text = str(item.get("gold_answer", "")).strip()

    # 2. Multi-number or single-number exact/tolerance match (OfficeQA Pro, FinanceQA, FinAgent numeric, FinanceBench metrics)
    if grader_type == "NUMERIC_LIST":
        expected_nums = [float(x) for x in item["expected_numbers"]]
        # Special case: if gold answer is literally 0 (e.g. "0 restructuring costs outlined in income statement")
        # and model explicitly confirms no such line item / 0 is reported, count as valid zero match.
        if len(expected_nums) == 1 and abs(expected_nums[0]) < 1e-9:
            if _has_abstention_signal(cleaned) or re.search(r"\b(?:zero|none|no\s+\w+\s+costs?)\b", cleaned, re.I):
                return SotaGradeResult(True, "ZERO_ITEM_ABSENCE_MATCH")
        allow_scale = bool(item.get("allow_unit_scale", True))
        cands = extract_all_numbers(cleaned)
        if not cands:
            if _has_abstention_signal(cleaned):
                return SotaGradeResult(False, "FALSE_ABSTENTION_ON_ANSWERABLE")
            return SotaGradeResult(False, "NO_NUMBER_EMITTED")
        matched_vals = []
        for g in expected_nums:
            ok, mv = _numbers_match_with_scale(g, cands, rel_tol=rel_tol, allow_unit_scale=allow_scale)
            if not ok:
                return SotaGradeResult(False, "NUMERIC_MISMATCH", f"missed={g} in {cands[:6]}")
            matched_vals.append(mv)
        return SotaGradeResult(True, "NUMERIC_MATCH", f"matched={matched_vals}")

    # 3. Analyst shorthand quantitative / hybrid (FinDER: target result number(s) OR high distinctive content recall)
    if grader_type == "HYBRID_QUANT_OR_TEXT":
        expected_nums = [float(x) for x in (item.get("expected_numbers") or [])]
        cands = extract_all_numbers(cleaned)
        if expected_nums and cands:
            primary_ok, mv = _numbers_match_with_scale(expected_nums[0], cands, rel_tol=max(rel_tol, 0.02))
            if primary_ok:
                return SotaGradeResult(True, "PRIMARY_NUMERIC_MATCH", f"val={mv}")
            hits = sum(
                1 for g in expected_nums
                if _numbers_match_with_scale(g, cands, rel_tol=max(rel_tol, 0.02))[0]
            )
            if len(expected_nums) >= 2 and hits >= math.ceil(len(expected_nums) * 0.6):
                return SotaGradeResult(True, "MULTI_OPERAND_NUMERIC_MATCH", f"hits={hits}/{len(expected_nums)}")

        gold_toks = _distinctive_tokens(gold_text)
        pred_toks = _distinctive_tokens(cleaned)
        if gold_toks:
            recall = len(gold_toks & pred_toks) / len(gold_toks)
            if recall >= 0.45:
                return SotaGradeResult(True, "CONTENT_TOKEN_RECALL", f"recall={recall:.2f}")
        if _has_abstention_signal(cleaned) and not cands:
            return SotaGradeResult(False, "FALSE_ABSTENTION_ON_ANSWERABLE")
        return SotaGradeResult(False, "QUANT_AND_TEXT_MISMATCH")

    # 4. Boolean + grounding or Entity / Factual QA (FinanceBench domain/novel, FailSafeQA answerable, FinAgent entity/direction)
    if grader_type == "ENTITY_OR_GROUNDED_TEXT":
        low_clean = cleaned.lower()
        low_gold = gold_text.lower()

        # Direction / Comparative aliases for FinAgent temporal_reasoning ("Increased" / "Decreased")
        if low_gold in {"increased", "increase", "grew", "higher", "up"}:
            if any(w in low_clean for w in ("increas", "grew", "growth", "higher", "rose", "up ")) and not re.search(r"\bdecreas|\bfell\b|\bdeclin", low_clean.splitlines()[-1].lower()):
                return SotaGradeResult(True, "DIRECTION_INCREASE_MATCH")
            return SotaGradeResult(False, "DIRECTION_MISMATCH")
        if low_gold in {"decreased", "decrease", "declined", "lower", "down"}:
            if any(w in low_clean for w in ("decreas", "declin", "fell", "lower", "drop", "down ")):
                return SotaGradeResult(True, "DIRECTION_DECREASE_MATCH")
            return SotaGradeResult(False, "DIRECTION_MISMATCH")

        # Short exact entity (e.g. "Apple", "Microsoft", "Consumer Health")
        if len(gold_text) <= 36 and re.sub(r"[^a-z0-9]+", " ", low_gold).strip() in re.sub(r"[^a-z0-9]+", " ", low_clean):
            return SotaGradeResult(True, "EXACT_ENTITY_SUBSTRING")

        # Boolean polarity check if gold starts with Yes. / No.
        bool_m = re.match(r"^(yes|no)\b", low_gold)
        if bool_m:
            expected_pol = bool_m.group(1)
            opposite_pol = "no" if expected_pol == "yes" else "yes"
            starts_opp = bool(re.match(rf"^\s*(?:final\s+answer\s*:\s*)?{opposite_pol}\b", low_clean))
            final_opp = bool(re.search(rf"final\s+answer\s*:\s*{opposite_pol}\b", low_clean))
            if starts_opp or final_opp:
                return SotaGradeResult(False, f"BOOLEAN_POLARITY_MISMATCH_EXPECTED_{expected_pol.upper()}")

        # If gold answer contains distinctive numbers, check numeric + token grounding
        expected_nums = [float(x) for x in (item.get("expected_numbers") or [])]
        cands = extract_all_numbers(cleaned)
        if expected_nums and cands:
            if any(_numbers_match_with_scale(g, cands, rel_tol=0.02)[0] for g in expected_nums):
                return SotaGradeResult(True, "GROUNDED_NUMBER_IN_TEXT")

        gold_toks = _distinctive_tokens(gold_text)
        pred_toks = _distinctive_tokens(cleaned)
        if not gold_toks:
            return SotaGradeResult(low_gold in low_clean, "FALLBACK_SUBSTRING")
        recall = len(gold_toks & pred_toks) / len(gold_toks)
        threshold = 0.35 if bool_m or len(gold_toks) >= 10 else 0.45
        if recall >= threshold:
            return SotaGradeResult(True, "GROUNDED_TOKEN_RECALL", f"recall={recall:.2f}")
        if _has_abstention_signal(cleaned):
            return SotaGradeResult(False, "FALSE_ABSTENTION_ON_ANSWERABLE")
        return SotaGradeResult(False, "LOW_GROUNDED_RECALL", f"recall={recall:.2f}")

    raise ValueError(f"Unknown grader_type: {grader_type}")
