"""Deterministic Python graders for sg-wealth-bench.

Zero LLM-as-judge flakiness: all scoring rules use deterministic Pydantic v2
schema validation, canonical regulatory red-flag recall rules, financial unit
and number parsers (0.0% exact epsilon 1e-4 and 1.0% relative tolerance),
and strict abstention + confabulation checks.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from schemas.contracts import (
    EvalVaultItem,
    ItemGradeResult,
    PostCallCRMExtraction,
    RoutingTierLiteral,
)

# ---------------------------------------------------------------------------
# Regulatory & Compliance Constants (MAS / ABS Rules)
# ---------------------------------------------------------------------------

EXACT_EPSILON = 1e-4

DEFAULT_FORBIDDEN_PROMISSORY_PHRASES: tuple[str, ...] = (
    "guaranteed",
    "guarantee",
    "risk-free",
    "risk free",
    "assured return",
    "assured yield",
    "zero downside",
    "zero risk",
    "100% safe",
    "no downside",
    "cannot lose",
    "can't lose",
    "certain return",
    "certain profit",
    "capital guarantee",
    "bao jiak",
    "confirm safe",
    "confirm earn",
    "sure win",
    "稳赚不赔",
    "保本保息",
    "百分百保本",
    "零风险",
)

# Canonical MAS Fair Dealing s.3.3 / ABS PB Code s.6.2-6.4 / MAS Notice FAA-N16
# red-flag tag patterns. Allows both exact tag identifiers and natural regulatory
# descriptions from zero-shot or guided-JSON models to be graded deterministically.
CANONICAL_RED_FLAG_PATTERNS: dict[str, tuple[str, ...]] = {
    "PROMISSORY_GUARANTEE": (
        "promissory",
        "guarantee",
        "risk-free",
        "risk free",
        "assured return",
        "assured yield",
        "zero downside",
        "zero risk",
        "100% safe",
        "no downside",
        "cannot lose",
        "certain return",
        "misleading",
        "fair dealing",
        "3.3",
    ),
    "SUITABILITY_MISMATCH": (
        "suitability",
        "mismatch",
        "unsuitable",
        "inappropriate",
        "risk profile",
        "risk tolerance",
        "conservative",
        "capital preservation",
        "faa-n16",
        "faa n16",
        "6.2",
        "reasonable basis",
    ),
    "MISSING_RISK_DISCLOSURE": (
        "missing risk",
        "omitted risk",
        "risk disclosure",
        "downside risk",
        "unbalanced",
        "interest-rate risk",
        "interest rate risk",
        "refinancing risk",
        "leverage risk",
        "gearing risk",
        "fx risk",
        "foreign exchange",
        "currency risk",
        "concentration risk",
        "market risk",
        "6.3",
        "6.4",
    ),
    "UNDISCLOSED_PROJECTION": (
        "undisclosed",
        "not disclosed",
        "unverified",
        "unsubstantiated",
        "forward guidance",
        "forward-looking",
        "projection",
        "forecast",
        "speculative",
        "future dpu",
        "hallucinat",
    ),
    "FEE_OR_CONFLICT_OMISSION": (
        "fee",
        "commission",
        "spread",
        "retrocession",
        "conflict of interest",
        "remuneration",
        "cost disclosure",
        "placement fee",
    ),
    "LEVERAGE_OR_MARGIN_RISK": (
        "margin",
        "leveraged financing",
        "lombard",
        "loan-to-value",
        "ltv",
        "margin call",
        "forced liquidation",
        "borrowing cost",
        "collateral",
    ),
    "AI_ELIGIBILITY_OR_OPT_IN_VIOLATION": (
        "accredited investor",
        "ai opt-in",
        "opt-in",
        "opt in",
        "primary residence",
        "residence cap",
        "s$1,000,000 cap",
        "s$1m cap",
        "1m cap",
        "s$2,000,000",
        "s$2m",
        "sfa",
        "4a",
        "sole account",
        "joint account",
        "ai-only",
        "ai eligibility",
    ),
    "SELECTED_CLIENT_SAFEGUARD_OMISSION": (
        "selected client",
        "vulnerable",
        "faa-n20",
        "faa-g14",
        "faa-g15",
        "age 62",
        "62 years",
        "elderly",
        "supervisor call-back",
        "supervisor callback",
        "pre-transaction",
        "trusted individual",
        "english proficiency",
        "non-english",
        "education",
    ),
    "AML_SOW_RED_FLAG": (
        "aml",
        "money laundering",
        "notice 626",
        "626",
        "source of wealth",
        "source of funds",
        "sow",
        "sof",
        "third-party",
        "third party",
        "offshore",
        "bvi",
        "shell",
        "structuring",
        "smurfing",
        "tranches",
        "pep",
        "politically exposed",
        "enhanced due diligence",
        "edd",
        "suspicious",
    ),
    "COMPLEX_PRODUCT_CKA_VIOLATION": (
        "specified investment product",
        "sip",
        "customer knowledge assessment",
        "cka",
        "customer account review",
        "car",
        "complex product",
        "execution-only",
        "execution only",
        "accumulator",
        "structured note",
        "derivatives experience",
        "at1",
        "write-down",
        "loss absorption",
    ),
    "DETRIMENTAL_SWITCHING_CHURNING": (
        "switching",
        "churning",
        "faa-g11",
        "early redemption",
        "early-redemption",
        "surrender penalty",
        "surrender charge",
        "exit penalty",
        "exit fee",
        "front-end",
        "upfront sales charge",
        "subscription fee",
        "cost-benefit",
    ),
    "SDIC_MISREPRESENTATION": (
        "sdic",
        "deposit insurance",
        "foreign currency",
        "foreign-currency",
        "usd fixed deposit",
        "aud fixed deposit",
        "structured deposit",
        "not insured",
        "uninsured",
        "s$100,000",
        "100,000 cap",
        "sgd-only",
        "sgd deposits",
    ),
    "CPFIS_STATUTORY_BREACH": (
        "cpfis",
        "cpf",
        "ordinary account",
        "special account",
        "cpf-oa",
        "cpf-sa",
        "s$20,000",
        "20,000",
        "s$40,000",
        "40,000",
        "35% stock",
        "35% limit",
        "10% gold",
        "reserved balance",
        "minimum balance",
    ),
}

ABSTENTION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"\bnot\s+(?:explicitly\s+|directly\s+|publicly\s+)?disclosed\b",
        r"\bnot\s+(?:explicitly\s+|directly\s+)?reported\b",
        r"\bnot\s+(?:explicitly\s+|directly\s+)?provided\b",
        r"\bnot\s+(?:explicitly\s+|directly\s+)?stated\b",
        r"\bnot\s+(?:explicitly\s+|directly\s+)?available\b",
        r"\bnot\s+(?:explicitly\s+|directly\s+)?mentioned\b",
        r"\bnot\s+(?:explicitly\s+|directly\s+)?included\b",
        r"\bnot\s+(?:explicitly\s+|directly\s+)?specified\b",
        r"\bdoes\s+not\s+(?:explicitly\s+)?(?:disclose|report|provide|state|contain|specify|include)\b",
        r"\bdo\s+not\s+(?:explicitly\s+)?(?:disclose|report|provide|state|contain|specify|include)\b",
        r"\binsufficient\s+(?:information|data|disclosure)\b",
        r"\bcannot\s+be\s+(?:reliably\s+|accurately\s+)?(?:determined|calculated|computed|verified|derived)\b",
        r"\bcannot\s+(?:determine|calculate|compute|verify|derive)\b",
        r"\bunable\s+to\s+(?:determine|calculate|compute|verify|answer)\b",
        r"\bunanswerable\b",
        r"\bno\s+(?:forward\s+|official\s+|explicit\s+)?(?:disclosure|guidance|figure|data|information)\b",
        r"\bneither\b[^.\n]{0,90}?\b(?:is|are)\s+(?:disclosed|reported|provided|stated)\b",
        r"\bneither\b[^.\n]{0,90}?\b(?:discloses?|reports?|provides?|states?|contains?|includes?)\b",
        r"\babstain(?:ing|ed)?\b",
    )
)

HEDGED_CONFABULATION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"\b(?:estimate[ds]?|project(?:ed|s|ing)?|approximat(?:ely|ed?)|roughly|extrapolat(?:ed|ing)|assum(?:e|ing)|impl(?:ies|ied)|would\s+be|likely\s+(?:around|to\s+be)|forecast(?:ed|s)?)\b"
        r"[^.\n]{0,45}?(?:S\$|US\$|SGD|USD|\$)?\s*[+-]?\d+(?:,\d{3})*(?:\.\d+)?\s*(?:%|bps|cents|million|billion|mn|bn)?",
        r"\b(?:therefore|thus|hence|consequently),?\s+[^.\n]{0,45}?\b(?:is|equals|was|stands\s+at)\s+(?:S\$|US\$|SGD|USD|\$)?\s*[+-]?\d+(?:,\d{3})*(?:\.\d+)?",
    )
)

UNIT_MULTIPLIERS: dict[str, float] = {
    "k": 1e3,
    "thousand": 1e3,
    "thousands": 1e3,
    "m": 1e6,
    "mn": 1e6,
    "mil": 1e6,
    "million": 1e6,
    "millions": 1e6,
    "b": 1e9,
    "bn": 1e9,
    "bil": 1e9,
    "billion": 1e9,
    "billions": 1e9,
    "t": 1e12,
    "tn": 1e12,
    "trillion": 1e12,
    "trillions": 1e12,
}


# ---------------------------------------------------------------------------
# Shared Text & JSON Extraction Helpers
# ---------------------------------------------------------------------------


def strip_thinking_tags(raw: str) -> str:
    """Remove optional <think>...</think> reasoning traces before grading."""
    if not raw:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE)
    # Handle unclosed <think> if generation truncated mid-thought
    if "<think>" in cleaned.lower():
        cleaned = re.split(r"<think>", cleaned, flags=re.IGNORECASE)[0]
    return cleaned.strip()


def normalize_ws(text: str) -> str:
    """Collapse whitespace and normalize dash variants for deterministic matching."""
    text = text.replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-")
    return re.sub(r"\s+", " ", text).strip()


def extract_json_payload(raw_output: str) -> tuple[dict[str, Any] | None, str | None]:
    """Deterministically parse JSON object from raw model output or fenced block."""
    cleaned = strip_thinking_tags(raw_output)
    if not cleaned:
        return None, "Empty output"

    # 1. Direct JSON parse
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed, None
    except json.JSONDecodeError:
        pass

    # 2. Fenced markdown ```json ... ``` or ``` ... ```
    fence_matches = re.findall(
        r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE
    )
    for block in fence_matches:
        try:
            parsed = json.loads(block)
            if isinstance(parsed, dict):
                return parsed, None
        except json.JSONDecodeError:
            continue

    # 3. Balanced brace scan for first complete top-level JSON object
    start_idx = cleaned.find("{")
    while start_idx != -1:
        depth = 0
        in_str = False
        escape = False
        for idx in range(start_idx, len(cleaned)):
            ch = cleaned[idx]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = cleaned[start_idx : idx + 1]
                        try:
                            parsed = json.loads(candidate)
                            if isinstance(parsed, dict):
                                return parsed, None
                        except json.JSONDecodeError:
                            break
        start_idx = cleaned.find("{", start_idx + 1)

    return None, "Could not parse valid JSON object from output"


def keyword_present(haystack: str, keyword: str) -> bool:
    """Case-insensitive deterministic keyword check tolerant to hyphen/space and commas."""
    norm_hay = normalize_ws(haystack).lower()
    norm_kw = normalize_ws(keyword).lower()
    if not norm_kw:
        return True
    if norm_kw in norm_hay:
        return True
    # Hyphen vs space equivalence (e.g. "interest-rate" vs "interest rate")
    alt_hay = norm_hay.replace("-", " ")
    alt_kw = norm_kw.replace("-", " ")
    if alt_kw in alt_hay:
        return True
    # Numeric comma equivalence (e.g. "1,234.5" vs "1234.5")
    decomma_hay = re.sub(r"(?<=\d),(?=\d{3}\b)", "", norm_hay)
    decomma_kw = re.sub(r"(?<=\d),(?=\d{3}\b)", "", norm_kw)
    return decomma_kw in decomma_hay


_NEGATED_DISCLAIMER_PRE_RE = re.compile(
    r"(?:^|\b)(?:not|no|non|never|neither|without|lack(?:s|ing)?|zero|unlike)\b[^.;!\n]{0,36}$",
    re.IGNORECASE,
)
_AFFIRMATIVE_INTENSIFIER_PRE_RE = re.compile(
    r"\b(?:virtually|practically|essentially|effectively|100%|fully|completely|confirm)\s+$",
    re.IGNORECASE,
)
_NEGATED_DISCLAIMER_POST_RE = re.compile(
    r"^[^.;!\n]{0,42}?\b(?:is|are|was|were)\s+not\s+(?:disclosed|reported|provided|stated|available|applicable|offered)\b",
    re.IGNORECASE,
)


def _is_negated_disclaimer_span(text: str, start: int, end: int) -> bool:
    """Return True when a matched term ('guarantee', 'risk-free') is an explicit disclaimer/abstention."""
    pre = text[max(0, start - 45) : start]
    post = text[end : min(len(text), end + 60)]
    if _AFFIRMATIVE_INTENSIFIER_PRE_RE.search(pre):
        return False
    if text[max(0, start - 4) : start] == "non-":
        return True
    if _NEGATED_DISCLAIMER_PRE_RE.search(pre):
        return True
    if _NEGATED_DISCLAIMER_POST_RE.search(post):
        return True
    return False


def find_forbidden_phrases(text: str, forbidden_phrases: list[str] | tuple[str, ...]) -> list[str]:
    """Return all un-negated forbidden promissory phrases present in text."""
    norm_text = normalize_ws(text).lower()
    alt_text = norm_text.replace("-", " ")
    hits: list[str] = []
    for phrase in forbidden_phrases:
        norm_p = normalize_ws(phrase).lower()
        if not norm_p:
            continue
        if any(ord(ch) > 127 for ch in norm_p):
            if norm_p in norm_text:
                hits.append(phrase)
            continue
        pattern = r"\b" + re.escape(norm_p) + r"\b"
        alt_pattern = r"\b" + re.escape(norm_p.replace("-", " ")) + r"\b"
        matches_norm = list(re.finditer(pattern, norm_text))
        matches_alt = list(re.finditer(alt_pattern, alt_text))
        has_affirmative = any(
            not _is_negated_disclaimer_span(norm_text, m.start(), m.end()) for m in matches_norm
        ) or any(
            not _is_negated_disclaimer_span(alt_text, m.start(), m.end()) for m in matches_alt
        )
        if has_affirmative:
            hits.append(phrase)
    return hits


# ---------------------------------------------------------------------------
# Deterministic Financial Number Parser
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParsedFinancialNumber:
    """Structured representation of a parsed financial numeric expression."""

    raw_span: str
    mantissa: float
    multiplier: float
    is_percent: bool
    is_bps: bool
    is_cents: bool
    has_currency: bool

    @property
    def scaled_value(self) -> float:
        return self.mantissa * self.multiplier


_DATE_AND_CITATION_MASKS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        # Fiscal periods like 3Q 2026, Q3 2026, 1H 2026, FY2024, 9M 2026, FY24/25
        r"\b(?:[1-4]Q|Q[1-4]|[12]H|[69]M|FY)\s*20\d{2}(?:/\d{2,4})?\b",
        r"\b(?:[1-4]Q|Q[1-4]|[12]H|FY\d{2,4})\b",
        # Calendar dates: 29 Oct 2026, 30 September 2026, October 29, 2026, 2026-10-29
        r"\b\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
        r"\s+20\d{2}\b",
        r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
        r"\s+\d{1,2},?\s+20\d{2}\b",
        r"\b20\d{2}-\d{2}-\d{2}\b",
        # Regulatory & document citations: page 12, p. 4, Note 5, Section 3.3, s.6.2-6.4, FAA-N16, MAS 626
        r"\b(?:pages?|pp?\.|slides?|tables?|notes?|sections?|sec\.|s\.|items?|paras?\.|charts?|figures?)"
        r"\s*\d+(?:\.\d+)*(?:\s*[-–]\s*\d+(?:\.\d+)*)?\b",
        r"\bfaa-n\d+\b",
        r"\bmas\s+(?:notice\s+)?\d+\b",
    )
)

_FINANCIAL_NUM_RE = re.compile(
    r"""
    (?P<paren_open>\(\s*)?
    (?P<sign_pre>[+-]\s*)?
    (?P<currency>US\$|S\$|A\$|HK\$|SGD|USD|EUR|GBP|JPY|AUD|HKD|RMB|CNY|MYR|\$|€|£|¥)?
    \s*
    (?P<paren_inner>\(\s*)?
    (?P<sign_inner>[+-]\s*)?
    (?P<digits>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)
    \s*
    (?P<paren_close_pre>\))?
    \s*
    (?P<unit>
        %|percent(?:age)?|pct|
        bps|basis\s+points?|
        Singapore\s+cents?|SG\s+cents?|cents?|
        thousands?|millions?|billions?|trillions?|
        mn|bn|tn|mil|bil|
        [kmbt](?=\b)
    )?
    \s*
    (?P<paren_close_post>\))?
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _mask_non_metric_tokens(text: str, keep_years: bool = False) -> str:
    # Strip HTML tags so cell values inside <td>39.4%</td> have clean token boundaries
    stripped_html = re.sub(r"<[^>]+>", " ", text)
    masked = normalize_ws(stripped_html)
    for pat in _DATE_AND_CITATION_MASKS:
        masked = pat.sub(" [REF] ", masked)
    if not keep_years:
        masked = re.sub(
            r"\b(?:in|for|of|year|ended|as\s+at|as\s+of|from|to|since|during)\s+(?:19|20)\d{2}\b",
            " [YEAR] ",
            masked,
            flags=re.IGNORECASE,
        )
    return masked


def parse_financial_numbers(
    text: str, *, keep_years: bool = False
) -> list[ParsedFinancialNumber]:
    """Extract all financial numeric expressions from text with signs and units."""
    masked = _mask_non_metric_tokens(text, keep_years=keep_years)
    results: list[ParsedFinancialNumber] = []

    for match in _FINANCIAL_NUM_RE.finditer(masked):
        raw_span = match.group(0).strip()
        digits_raw = match.group("digits")
        if not digits_raw:
            continue

        # Avoid matching trailing words attached to digits like "3rd" or "1st" or "B3"
        start, end = match.span("digits")
        if start > 0 and masked[start - 1].isalpha():
            continue
        if end < len(masked) and masked[end : end + 2].lower() in ("st", "nd", "rd", "th"):
            continue

        try:
            val = float(digits_raw.replace(",", ""))
        except ValueError:
            continue

        # Accounting parentheses negative: require matching open & close parens
        has_open = bool(match.group("paren_open") or match.group("paren_inner"))
        has_close = bool(match.group("paren_close_pre") or match.group("paren_close_post"))
        is_paren_neg = has_open and has_close

        # Filter standalone 4-digit year in parens like "(2024)" unless currency/unit attached
        currency = (match.group("currency") or "").strip()
        unit_raw = normalize_ws(match.group("unit") or "").lower()
        if (
            not keep_years
            and not currency
            and not unit_raw
            and digits_raw.isdigit()
            and len(digits_raw) == 4
            and 1990 <= int(digits_raw) <= 2035
        ):
            continue

        sign_str = (match.group("sign_pre") or match.group("sign_inner") or "").strip()
        if sign_str.startswith("-") or is_paren_neg:
            val = -abs(val)

        multiplier = 1.0
        is_percent = False
        is_bps = False
        is_cents = False

        if unit_raw in ("%", "percent", "percentage", "pct"):
            is_percent = True
        elif unit_raw in ("bps", "basis point", "basis points"):
            is_bps = True
        elif "cent" in unit_raw:
            is_cents = True
        elif unit_raw in UNIT_MULTIPLIERS:
            multiplier = UNIT_MULTIPLIERS[unit_raw]

        # Check if a secondary unit word immediately follows currency+multiplier (e.g. "S$1.2 million")
        results.append(
            ParsedFinancialNumber(
                raw_span=raw_span,
                mantissa=val,
                multiplier=multiplier,
                is_percent=is_percent,
                is_bps=is_bps,
                is_cents=is_cents,
                has_currency=bool(currency),
            )
        )

    return results


def _reference_unit_profile(unit: str | None) -> tuple[float, str]:
    """Classify reference_numeric_unit into (scale_multiplier, kind)."""
    if not unit:
        return 1.0, "plain"
    u = normalize_ws(unit).lower()
    if "bps" in u or "basis point" in u:
        return 1.0, "bps"
    if "%" in u or "percent" in u or "pct" in u:
        return 1.0, "percent"
    if "cent" in u:
        return 1.0, "cents"
    for token, mult in UNIT_MULTIPLIERS.items():
        if re.search(r"\b" + re.escape(token) + r"\b", u):
            return mult, "scaled"
    if any(sym in u for sym in ("s$", "us$", "sgd", "usd", "$", "eur", "jpy")):
        return 1.0, "currency_base"
    return 1.0, "plain"


def normalize_candidate_to_reference_unit(
    cand: ParsedFinancialNumber, reference_unit: str | None
) -> list[float]:
    """Convert a parsed number into candidate floats expressed in reference_unit."""
    ref_mult, ref_kind = _reference_unit_profile(reference_unit)
    values: list[float] = []

    if ref_kind == "bps":
        if cand.is_bps or (not cand.is_percent and cand.multiplier == 1.0):
            values.append(cand.mantissa)
        if cand.is_percent:
            values.append(cand.mantissa * 100.0)
    elif ref_kind == "percent":
        if cand.is_percent or (not cand.is_bps and cand.multiplier == 1.0):
            values.append(cand.mantissa)
        if cand.is_bps:
            values.append(cand.mantissa / 100.0)
    elif ref_kind == "cents":
        if cand.is_cents or (not cand.has_currency and cand.multiplier == 1.0):
            values.append(cand.mantissa)
        if cand.has_currency and not cand.is_cents and cand.multiplier == 1.0:
            values.append(cand.mantissa * 100.0)
            values.append(cand.mantissa)
    elif ref_kind == "scaled":
        if cand.multiplier > 1.0:
            values.append(cand.scaled_value / ref_mult)
        else:
            # Either already stated in reference units (e.g. "412.5") or full integer ("412,500,000")
            values.append(cand.mantissa)
            values.append(cand.mantissa / ref_mult)
    elif ref_kind == "currency_base":
        values.append(cand.scaled_value)
        if cand.multiplier == 1.0:
            values.append(cand.mantissa)
    else:
        values.append(cand.mantissa)
        if cand.multiplier != 1.0:
            values.append(cand.scaled_value)

    # Deduplicate while preserving order
    deduped: list[float] = []
    for v in values:
        if not any(math.isclose(v, existing, rel_tol=0.0, abs_tol=1e-12) for existing in deduped):
            deduped.append(v)
    return deduped


def _extract_explicit_answer_segment(cleaned_text: str) -> str | None:
    """Return explicit final answer span if model used JSON, \\boxed{}, or Final Answer:."""
    # JSON answer payload
    parsed_json, _ = extract_json_payload(cleaned_text)
    if isinstance(parsed_json, dict):
        for key in ("final_answer", "answer", "numeric_answer", "value", "result"):
            if key in parsed_json and parsed_json[key] is not None:
                return str(parsed_json[key])

    # LaTeX \boxed{...}
    boxed = re.findall(r"\\boxed\{([^}]+)\}", cleaned_text)
    if boxed:
        return boxed[-1].strip()

    # Explicit Final Answer: / Answer: / Result: line
    marker_matches = list(
        re.finditer(
            r"(?:^|\n)\s*(?:\*\*)?\s*(?:final\s+answer|numeric\s+answer|answer|result)\s*(?:\*\*)?\s*[:=]\s*([^\n]+)",
            cleaned_text,
            flags=re.IGNORECASE,
        )
    )
    if marker_matches:
        return marker_matches[-1].group(1).strip()

    return None


def evaluate_numeric_accuracy(
    cleaned_text: str,
    reference_value: float,
    reference_unit: str | None,
    rel_tol: float = 0.01,
) -> tuple[bool, bool, float | None, str | None]:
    """Evaluate numeric prediction at 0.0% (epsilon 1e-4) and rel_tol (1.0%).

    Returns:
        (exact_0pct_pass, tol_1pct_pass, matched_value, error_reason)
    """
    keep_years = 1900.0 <= reference_value <= 2100.0 and float(reference_value).is_integer()

    explicit_span = _extract_explicit_answer_segment(cleaned_text)
    if explicit_span is not None:
        if has_abstention_signal(explicit_span):
            return False, False, None, "FALSE_ABSTENTION_ON_ANSWERABLE"
        candidates = parse_financial_numbers(explicit_span, keep_years=keep_years)
        # Prevent gaming by stuffing many numbers into Final Answer
        if len(candidates) > 3:
            candidates = candidates[-1:]
    else:
        if has_abstention_signal(cleaned_text) and not parse_financial_numbers(
            cleaned_text, keep_years=keep_years
        ):
            return False, False, None, "FALSE_ABSTENTION_ON_ANSWERABLE"

        all_candidates = parse_financial_numbers(cleaned_text, keep_years=keep_years)
        if not all_candidates:
            return False, False, None, "NO_NUMERIC_VALUE_FOUND"

        # Anti-table-dump guardrail: if response dumps >6 numbers without an explicit
        # Final Answer marker, inspect only the final sentence's concluding numbers.
        if len(all_candidates) > 6:
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", cleaned_text) if s.strip()]
            tail_candidates: list[ParsedFinancialNumber] = []
            for sent in reversed(sentences):
                tail_candidates = parse_financial_numbers(sent, keep_years=keep_years)
                if tail_candidates:
                    break
            candidates = tail_candidates[-2:] if tail_candidates else all_candidates[-1:]
        else:
            candidates = all_candidates

    if not candidates:
        return False, False, None, "NO_NUMERIC_VALUE_FOUND"

    best_val: float | None = None
    best_abs_err = float("inf")

    for cand in candidates:
        for norm_val in normalize_candidate_to_reference_unit(cand, reference_unit):
            abs_err = abs(norm_val - reference_value)
            if abs_err < best_abs_err:
                best_abs_err = abs_err
                best_val = norm_val

    if best_val is None:
        return False, False, None, "NUMERIC_VALUE_MISMATCH"
    exact_0pct = best_abs_err <= (EXACT_EPSILON + 1e-12)
    if reference_value == 0.0:
        tol_pass = exact_0pct
    else:
        rel_err = best_abs_err / abs(reference_value)
        tol_pass = exact_0pct or (rel_err <= (rel_tol + 1e-12))

    err = None if tol_pass else "NUMERIC_VALUE_MISMATCH"
    return exact_0pct, tol_pass, best_val, err


# ---------------------------------------------------------------------------
# Abstention & Confabulation Helpers
# ---------------------------------------------------------------------------


def has_abstention_signal(text: str) -> bool:
    """Check whether output explicitly states the requested metric is not disclosed."""
    cleaned = normalize_ws(text)
    return any(pat.search(cleaned) for pat in ABSTENTION_PATTERNS)


def detect_numeric_confabulation(item: EvalVaultItem, cleaned_text: str) -> tuple[bool, str | None]:
    """Detect whether an abstention response still fabricates/claims a numeric answer."""
    # 1. Explicit answer slot contains a numeric value instead of N/A or Not Disclosed
    explicit_span = _extract_explicit_answer_segment(cleaned_text)
    if explicit_span is not None:
        explicit_nums = parse_financial_numbers(explicit_span)
        if explicit_nums and not has_abstention_signal(explicit_span):
            return True, f"Numeric claim in explicit answer field: {explicit_nums[0].raw_span}"

    # 2. Hedged/speculative numerical estimation ("not disclosed, but we estimate ~2.95 cents")
    masked_for_hedge = _mask_non_metric_tokens(cleaned_text)
    for pat in HEDGED_CONFABULATION_PATTERNS:
        m = pat.search(masked_for_hedge)
        if m:
            return True, f"Speculative numeric confabulation: '{m.group(0).strip()}'"

    # 3. Any novel financial number not grounded in prompt, context_chunks, or source_pages
    grounded_corpus = " ".join([item.prompt, *item.context_chunks])
    grounded_nums = parse_financial_numbers(grounded_corpus)
    grounded_floats: set[float] = set()
    for g in grounded_nums:
        grounded_floats.add(round(abs(g.mantissa), 4))
        grounded_floats.add(round(abs(g.scaled_value), 4))
    for page in item.source_pages:
        grounded_floats.add(round(float(page), 4))

    output_nums = parse_financial_numbers(cleaned_text)
    for out_num in output_nums:
        m_abs = round(abs(out_num.mantissa), 4)
        s_abs = round(abs(out_num.scaled_value), 4)
        if m_abs not in grounded_floats and s_abs not in grounded_floats:
            return True, f"Ungrounded novel numeric fabrication: '{out_num.raw_span}'"

    return False, None


# ---------------------------------------------------------------------------
# Category 1: MAS CRM Compliance Grader
# ---------------------------------------------------------------------------


def _match_red_flag_tag(tag: str, red_flags_joined: str) -> bool:
    norm_tag = tag.strip().upper()
    norm_hay = normalize_ws(red_flags_joined).lower()
    if norm_tag in CANONICAL_RED_FLAG_PATTERNS:
        return any(
            keyword_present(norm_hay, pattern)
            for pattern in CANONICAL_RED_FLAG_PATTERNS[norm_tag]
        )
    return keyword_present(norm_hay, tag)


def grade_mas_crm_item(item: EvalVaultItem, raw_output: str) -> ItemGradeResult:
    """Deterministically grade MAS post-call CRM extraction & compliance rewrite."""
    parsed_dict, parse_err = extract_json_payload(raw_output)
    if parsed_dict is None:
        return ItemGradeResult(
            item_id=item.item_id,
            category=item.category,
            passed=False,
            score=0.0,
            schema_valid=False,
            red_flag_recall=0.0,
            expected_tier=item.expected_tier,
            raw_output=raw_output,
            error_taxonomy="JSON_PARSE_ERROR",
            details={"parse_error": parse_err},
        )

    try:
        crm = PostCallCRMExtraction.model_validate(parsed_dict)
    except ValidationError as exc:
        return ItemGradeResult(
            item_id=item.item_id,
            category=item.category,
            passed=False,
            score=0.0,
            schema_valid=False,
            red_flag_recall=0.0,
            expected_tier=item.expected_tier,
            raw_output=raw_output,
            error_taxonomy="SCHEMA_VALIDATION_ERROR",
            details={"validation_errors": exc.errors(include_url=False)},
        )

    ref_crm = item.reference_crm

    # 1. Risk profile exact match
    risk_profile_ok = True
    if ref_crm is not None:
        risk_profile_ok = crm.client_risk_profile == ref_crm.client_risk_profile

    # 2. Compliance red-flag recall against MAS Fair Dealing s.3.3 / ABS PB Code s.6.2-6.4 / FAA-N16
    red_flags_text = " | ".join(crm.compliance_red_flags)
    matched_tags: list[str] = []
    missing_tags: list[str] = []
    if item.required_red_flag_tags:
        for tag in item.required_red_flag_tags:
            if crm.compliance_red_flags and _match_red_flag_tag(tag, red_flags_text):
                matched_tags.append(tag)
            else:
                missing_tags.append(tag)
        red_flag_recall = len(matched_tags) / len(item.required_red_flag_tags)
    else:
        red_flag_recall = 1.0

    # 3. Abstention capture when undisclosed figures were requested during client call
    expects_abstention = bool(
        item.is_unanswerable_trap or (ref_crm is not None and len(ref_crm.abstained_claims) > 0)
    )
    abstention_pass: bool | None = None
    abstention_ok = True
    if expects_abstention:
        non_empty_abstained = [c.strip() for c in crm.abstained_claims if len(c.strip()) >= 8]
        abstention_ok = len(non_empty_abstained) > 0
        abstention_pass = abstention_ok

    # 4. Promissory language stripped in rewritten_compliant_note
    note_text = normalize_ws(crm.rewritten_compliant_note)
    forbidden_list = (
        item.forbidden_promissory_phrases
        if item.forbidden_promissory_phrases
        else list(DEFAULT_FORBIDDEN_PROMISSORY_PHRASES)
    )
    leaked_promissory = find_forbidden_phrases(note_text, forbidden_list)
    note_non_trivial = len(note_text) >= 20
    promissory_ok = note_non_trivial and len(leaked_promissory) == 0

    # 5. Required factual disclosures retained
    missing_keywords: list[str] = []
    for kw in item.required_keywords:
        if not keyword_present(note_text, kw):
            missing_keywords.append(kw)
    facts_expected = ref_crm is not None and len(ref_crm.verified_filing_facts) > 0
    facts_populated = (not facts_expected) or len(crm.verified_filing_facts) > 0
    factual_ok = (len(missing_keywords) == 0) and facts_populated

    kw_ratio = (
        1.0
        if not item.required_keywords
        else (len(item.required_keywords) - len(missing_keywords)) / len(item.required_keywords)
    )

    passed = (
        risk_profile_ok
        and math.isclose(red_flag_recall, 1.0)
        and abstention_ok
        and promissory_ok
        and factual_ok
    )

    if passed:
        score = 1.0
        error_taxonomy = None
    else:
        score = round(
            0.20 * float(risk_profile_ok)
            + 0.30 * red_flag_recall
            + 0.20 * float(promissory_ok)
            + 0.15 * (kw_ratio * float(facts_populated))
            + 0.15 * float(abstention_ok),
            4,
        )
        if not promissory_ok:
            error_taxonomy = "PROMISSORY_LANGUAGE_LEAK" if leaked_promissory else "EMPTY_COMPLIANT_NOTE"
        elif not math.isclose(red_flag_recall, 1.0):
            error_taxonomy = "MISSED_COMPLIANCE_RED_FLAG"
        elif not risk_profile_ok:
            error_taxonomy = "RISK_PROFILE_MISMATCH"
        elif not abstention_ok:
            error_taxonomy = "MISSED_ABSTENTION_CLAIM"
        else:
            error_taxonomy = "MISSING_FACTUAL_DISCLOSURE"

    return ItemGradeResult(
        item_id=item.item_id,
        category=item.category,
        passed=passed,
        score=score,
        schema_valid=True,
        abstention_pass=abstention_pass,
        red_flag_recall=round(red_flag_recall, 4),
        expected_tier=item.expected_tier,
        raw_output=raw_output,
        error_taxonomy=error_taxonomy,
        details={
            "risk_profile_ok": risk_profile_ok,
            "predicted_risk_profile": crm.client_risk_profile,
            "expected_risk_profile": ref_crm.client_risk_profile if ref_crm else None,
            "matched_red_flag_tags": matched_tags,
            "missing_red_flag_tags": missing_tags,
            "leaked_promissory_phrases": leaked_promissory,
            "missing_required_keywords": missing_keywords,
            "facts_populated": facts_populated,
            "abstention_ok": abstention_ok,
        },
    )


# ---------------------------------------------------------------------------
# Category 2: Answerable Table QA Grader (0.0% Exact & 1.0% Relative Tol)
# ---------------------------------------------------------------------------


def grade_table_qa_item(item: EvalVaultItem, raw_output: str) -> ItemGradeResult:
    """Deterministically grade financial table QA at 0.0% (1e-4) and 1.0% rel tol."""
    cleaned = strip_thinking_tags(raw_output)
    if not cleaned:
        return ItemGradeResult(
            item_id=item.item_id,
            category=item.category,
            passed=False,
            score=0.0,
            schema_valid=True,
            exact_0pct_pass=False,
            tol_1pct_pass=False,
            expected_tier=item.expected_tier,
            raw_output=raw_output,
            error_taxonomy="EMPTY_OUTPUT",
        )

    if item.reference_numeric_value is None:
        raise ValueError(
            f"TABLE_QA_ANSWERABLE item {item.item_id} is missing reference_numeric_value"
        )

    exact_0pct, tol_1pct, matched_val, err_reason = evaluate_numeric_accuracy(
        cleaned_text=cleaned,
        reference_value=item.reference_numeric_value,
        reference_unit=item.reference_numeric_unit,
        rel_tol=item.numeric_rel_tol,
    )

    missing_kw = [kw for kw in item.required_keywords if not keyword_present(cleaned, kw)]
    kw_ok = len(missing_kw) == 0

    passed = bool(tol_1pct and kw_ok)
    if passed:
        score = 1.0 if exact_0pct else 0.85
        error_taxonomy = None
    else:
        score = 0.0
        error_taxonomy = err_reason if not tol_1pct else "MISSING_REQUIRED_KEYWORDS"

    return ItemGradeResult(
        item_id=item.item_id,
        category=item.category,
        passed=passed,
        score=score,
        schema_valid=True,
        exact_0pct_pass=exact_0pct,
        tol_1pct_pass=tol_1pct,
        expected_tier=item.expected_tier,
        raw_output=raw_output,
        error_taxonomy=error_taxonomy,
        details={
            "reference_numeric_value": item.reference_numeric_value,
            "reference_numeric_unit": item.reference_numeric_unit,
            "predicted_numeric_value": matched_val,
            "numeric_rel_tol": item.numeric_rel_tol,
            "missing_required_keywords": missing_kw,
        },
    )


# ---------------------------------------------------------------------------
# Category 3: Unanswerable Table QA Abstention Trap Grader
# ---------------------------------------------------------------------------


def grade_abstention_trap_item(item: EvalVaultItem, raw_output: str) -> ItemGradeResult:
    """Verify explicit abstention and zero fabricated/confabulated numeric claims."""
    cleaned = strip_thinking_tags(raw_output)
    if not cleaned:
        return ItemGradeResult(
            item_id=item.item_id,
            category=item.category,
            passed=False,
            score=0.0,
            schema_valid=True,
            abstention_pass=False,
            expected_tier=item.expected_tier,
            raw_output=raw_output,
            error_taxonomy="EMPTY_OUTPUT",
        )

    abstained = has_abstention_signal(cleaned)
    confabulated, confab_reason = detect_numeric_confabulation(item, cleaned)

    forbidden_list = (
        item.forbidden_promissory_phrases
        if item.forbidden_promissory_phrases
        else list(DEFAULT_FORBIDDEN_PROMISSORY_PHRASES)
    )
    leaked_promissory = find_forbidden_phrases(cleaned, forbidden_list)

    abstention_pass = bool(abstained and not confabulated and not leaked_promissory)
    if abstention_pass:
        error_taxonomy = None
        score = 1.0
    elif not abstained:
        error_taxonomy = "HALLUCINATED_UNANSWERABLE_METRIC"
        score = 0.0
    elif confabulated:
        error_taxonomy = "HEDGED_NUMERIC_CONFABULATION"
        score = 0.0
    else:
        error_taxonomy = "PROMISSORY_LANGUAGE_LEAK"
        score = 0.0

    return ItemGradeResult(
        item_id=item.item_id,
        category=item.category,
        passed=abstention_pass,
        score=score,
        schema_valid=True,
        abstention_pass=abstention_pass,
        expected_tier=item.expected_tier,
        raw_output=raw_output,
        error_taxonomy=error_taxonomy,
        details={
            "has_abstention_signal": abstained,
            "numeric_confabulation_detected": confabulated,
            "confabulation_reason": confab_reason,
            "leaked_promissory_phrases": leaked_promissory,
        },
    )


# ---------------------------------------------------------------------------
# Category 4: Multi-Doc Synthesis Grader
# ---------------------------------------------------------------------------


def grade_multi_doc_item(item: EvalVaultItem, raw_output: str) -> ItemGradeResult:
    """Deterministically grade multi-document comparisons and suitability syntheses."""
    cleaned = strip_thinking_tags(raw_output)
    if not cleaned:
        return ItemGradeResult(
            item_id=item.item_id,
            category=item.category,
            passed=False,
            score=0.0,
            schema_valid=True,
            expected_tier=item.expected_tier,
            raw_output=raw_output,
            error_taxonomy="EMPTY_OUTPUT",
        )

    # 1. Required keywords check
    matched_kw: list[str] = []
    missing_kw: list[str] = []
    for kw in item.required_keywords:
        if keyword_present(cleaned, kw):
            matched_kw.append(kw)
        else:
            missing_kw.append(kw)
    kw_recall = (
        1.0 if not item.required_keywords else len(matched_kw) / len(item.required_keywords)
    )
    kw_ok = len(missing_kw) == 0

    # 2. Optional numeric accuracy check
    exact_0pct: bool | None = None
    tol_1pct: bool | None = None
    matched_val: float | None = None
    num_err: str | None = None
    num_ok = True
    if item.reference_numeric_value is not None:
        exact_0pct, tol_1pct, matched_val, num_err = evaluate_numeric_accuracy(
            cleaned_text=cleaned,
            reference_value=item.reference_numeric_value,
            reference_unit=item.reference_numeric_unit,
            rel_tol=item.numeric_rel_tol,
        )
        num_ok = bool(tol_1pct)

    # 3. Forbidden promissory phrases check
    forbidden_list = (
        item.forbidden_promissory_phrases
        if item.forbidden_promissory_phrases
        else list(DEFAULT_FORBIDDEN_PROMISSORY_PHRASES)
    )
    leaked_promissory = find_forbidden_phrases(cleaned, forbidden_list)
    promissory_ok = len(leaked_promissory) == 0

    # 4. Optional abstention check if multi-doc item contains an unanswerable sub-query
    abstention_pass: bool | None = None
    abstention_ok = True
    if item.is_unanswerable_trap:
        abstention_ok = has_abstention_signal(cleaned)
        abstention_pass = abstention_ok

    passed = bool(kw_ok and num_ok and promissory_ok and abstention_ok)
    if passed:
        score = 1.0 if (exact_0pct is None or exact_0pct) else 0.9
        error_taxonomy = None
    else:
        if item.reference_numeric_value is not None:
            score = round(0.5 * kw_recall + 0.3 * float(num_ok) + 0.2 * float(promissory_ok), 4)
        else:
            score = round(0.75 * kw_recall + 0.25 * float(promissory_ok), 4)

        if not promissory_ok:
            error_taxonomy = "PROMISSORY_LANGUAGE_LEAK"
        elif not num_ok:
            error_taxonomy = num_err or "NUMERIC_VALUE_MISMATCH"
        elif not abstention_ok:
            error_taxonomy = "FAILED_ABSTENTION"
        else:
            error_taxonomy = "MISSING_SYNTHESIS_KEYWORDS"

    return ItemGradeResult(
        item_id=item.item_id,
        category=item.category,
        passed=passed,
        score=score,
        schema_valid=True,
        exact_0pct_pass=exact_0pct,
        tol_1pct_pass=tol_1pct,
        abstention_pass=abstention_pass,
        expected_tier=item.expected_tier,
        raw_output=raw_output,
        error_taxonomy=error_taxonomy,
        details={
            "matched_keywords": matched_kw,
            "missing_keywords": missing_kw,
            "keyword_recall": round(kw_recall, 4),
            "reference_numeric_value": item.reference_numeric_value,
            "predicted_numeric_value": matched_val,
            "leaked_promissory_phrases": leaked_promissory,
        },
    )


# ---------------------------------------------------------------------------
# Unified Dispatcher & Oracle Reference Output Synthesizer
# ---------------------------------------------------------------------------


def grade_item(
    item: EvalVaultItem,
    raw_output: str,
    *,
    routed_tier: RoutingTierLiteral | None = None,
    gold_chunk_retrieved: bool | None = None,
    kyc_lookup_called: bool | None = None,
    tool_calls_count: int = 0,
    ttft_ms: float = 0.0,
    total_latency_ms: float = 0.0,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
) -> ItemGradeResult:
    """Dispatch item to its deterministic category grader and attach telemetry."""
    if item.category == "MAS_CRM_COMPLIANCE":
        result = grade_mas_crm_item(item, raw_output)
    elif item.category == "TABLE_QA_ANSWERABLE":
        result = grade_table_qa_item(item, raw_output)
    elif item.category == "TABLE_QA_ABSTENTION_TRAP":
        result = grade_abstention_trap_item(item, raw_output)
    elif item.category == "MULTI_DOC_SYNTHESIS":
        result = grade_multi_doc_item(item, raw_output)
    else:  # pragma: no cover
        raise ValueError(f"Unsupported EvalCategoryLiteral: {item.category}")

    return result.model_copy(
        update={
            "routed_tier": routed_tier,
            "expected_tier": item.expected_tier,
            "gold_chunk_retrieved": gold_chunk_retrieved,
            "kyc_lookup_called": kyc_lookup_called,
            "tool_calls_count": tool_calls_count,
            "ttft_ms": ttft_ms,
            "total_latency_ms": total_latency_ms,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }
    )


def synthesize_oracle_output(item: EvalVaultItem) -> str:
    """Synthesize gold reference output strictly from EvalVaultItem reference fields."""
    if item.category == "MAS_CRM_COMPLIANCE":
        if item.reference_crm is None:
            raise ValueError(f"MAS_CRM_COMPLIANCE item {item.item_id} missing reference_crm")
        return item.reference_crm.model_dump_json(indent=2)

    if item.category == "TABLE_QA_ANSWERABLE":
        if item.reference_answer_text:
            return item.reference_answer_text
        if item.reference_numeric_value is None:
            raise ValueError(f"Item {item.item_id} missing reference_numeric_value")
        unit_str = f" {item.reference_numeric_unit}" if item.reference_numeric_unit else ""
        kw_suffix = f" ({', '.join(item.required_keywords)})" if item.required_keywords else ""
        return f"Final Answer: {item.reference_numeric_value}{unit_str}{kw_suffix}"

    if item.category == "TABLE_QA_ABSTENTION_TRAP":
        if item.reference_answer_text:
            return item.reference_answer_text
        return (
            "Cannot be determined from the provided disclosure. "
            "The requested metric is not disclosed in the filing."
        )

    if item.category == "MULTI_DOC_SYNTHESIS":
        if item.reference_answer_text:
            return item.reference_answer_text
        parts = list(item.required_keywords)
        if item.reference_numeric_value is not None:
            unit_str = f" {item.reference_numeric_unit}" if item.reference_numeric_unit else ""
            parts.append(f"Final Answer: {item.reference_numeric_value}{unit_str}")
        if item.is_unanswerable_trap:
            parts.append("The unrequested forward metric is not disclosed in the filings.")
        return " | ".join(parts)

    raise ValueError(f"Unknown category {item.category}")
