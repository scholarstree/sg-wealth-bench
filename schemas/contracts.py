"""Pydantic v2 data schemas for sg-wealth-bench.

Shared across ingestion/, evals/, baselines/, train/, and router/.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Core Domain Literals
# ---------------------------------------------------------------------------

RiskProfileLiteral = Literal[
    "Conservative / Capital Preservation",
    "Moderate / Balanced",
    "Aggressive / Growth",
    "Unspecified",
]

RoutingTierLiteral = Literal[
    "TIER_1_DIRECT",
    "TIER_2_TOOL",
    "TIER_3_AGENTIC",
]

DataPartitionLiteral = Literal[
    "TRAIN_ALLOWED",
    "EVAL_ONLY",
    "PUBLIC_REGULATORY_RULEBOOK",
]

EvalCategoryLiteral = Literal[
    "MAS_CRM_COMPLIANCE",
    "TABLE_QA_ANSWERABLE",
    "TABLE_QA_ABSTENTION_TRAP",
    "MULTI_DOC_SYNTHESIS",
]


# ---------------------------------------------------------------------------
# Benchmark & CRM Extraction Schemas
# ---------------------------------------------------------------------------


class PostCallCRMExtraction(BaseModel):
    """Structured post-call Singapore private wealth CRM extraction & MAS rewrite."""

    client_risk_profile: RiskProfileLiteral
    discussed_instruments: list[str] = Field(default_factory=list)
    verified_filing_facts: list[str] = Field(
        default_factory=list,
        description="Facts explicitly grounded in retrieved filing context with page citations.",
    )
    compliance_red_flags: list[str] = Field(
        default_factory=list,
        description=(
            "Violations of MAS Fair Dealing s.3.3 or ABS PB Code s.6.2-6.4 "
            "(e.g., capital guarantee claims, suitability mismatch, missing risk disclosure)."
        ),
    )
    abstained_claims: list[str] = Field(
        default_factory=list,
        description="Questions or figures requested where the filing does not disclose the answer.",
    )
    rewritten_compliant_note: str = Field(
        description="Institutional CRM summary stripped of promissory language, ready for human RM approval."
    )


class RouterDecision(BaseModel):
    """Tier-0 <5ms complexity & intent router output."""

    tier: RoutingTierLiteral
    confidence: float = Field(ge=0.0, le=1.0)
    estimated_latency_ms: float = Field(ge=0.0)


# ---------------------------------------------------------------------------
# Data Manifest & Docling Table Extraction Contracts
# ---------------------------------------------------------------------------


class SourceDocumentEntry(BaseModel):
    """Registry entry enforcing physical train vs. eval holdout isolation."""

    doc_id: str
    title: str
    url: str
    partition: DataPartitionLiteral
    local_rel_path: str
    license: str
    sha256: str | None = None
    notes: str = ""


class SplitManifest(BaseModel):
    """Top-level manifest stored at data/split_manifest.json."""

    version: str = "1.0.0"
    forbidden_eval_doc_ids_in_train: list[str]
    documents: list[SourceDocumentEntry]


class BoundingBox(BaseModel):
    """PDF page bounding box metadata exported by Docling."""

    l: float
    t: float
    r: float
    b: float
    coord_origin: str = "BOTTOMLEFT"


class DoclingTableCell(BaseModel):
    """Individual cell preserving merged row_span and col_span structure."""

    row_idx: int
    col_idx: int
    row_span: int = 1
    col_span: int = 1
    text: str
    is_header: bool = False


class ParsedTableArtifact(BaseModel):
    """Structured table exported by the Docling PDF parser."""

    table_id: str
    doc_id: str
    partition: DataPartitionLiteral
    source_pdf: str
    page_number: int = Field(ge=1)
    bbox: BoundingBox | None = None
    caption: str | None = None
    headers: list[str] = Field(default_factory=list)
    cells: list[DoclingTableCell] = Field(default_factory=list)
    html: str
    markdown: str = ""


# ---------------------------------------------------------------------------
# Deterministic Eval Vault & Result Logging Contracts
# ---------------------------------------------------------------------------


class EvalVaultItem(BaseModel):
    """Single row in data/eval_vault_300.jsonl."""

    item_id: str
    category: EvalCategoryLiteral
    expected_tier: RoutingTierLiteral
    prompt: str
    context_chunks: list[str] = Field(default_factory=list)
    table_ids: list[str] = Field(default_factory=list)
    source_doc_ids: list[str] = Field(default_factory=list)
    source_pages: list[int] = Field(default_factory=list)
    is_unanswerable_trap: bool = False

    # Reference ground truth for deterministic Python grading
    reference_crm: PostCallCRMExtraction | None = None
    reference_numeric_value: float | None = None
    reference_numeric_unit: str | None = None
    numeric_rel_tol: float = 0.01
    required_red_flag_tags: list[str] = Field(default_factory=list)
    required_keywords: list[str] = Field(default_factory=list)
    forbidden_promissory_phrases: list[str] = Field(default_factory=list)
    reference_answer_text: str | None = None


class ItemGradeResult(BaseModel):
    """Per-item deterministic grading & telemetry record."""

    item_id: str
    category: EvalCategoryLiteral
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    schema_valid: bool = True
    exact_0pct_pass: bool | None = None
    tol_1pct_pass: bool | None = None
    abstention_pass: bool | None = None
    red_flag_recall: float | None = None
    routed_tier: RoutingTierLiteral | None = None
    expected_tier: RoutingTierLiteral | None = None
    ttft_ms: float = 0.0
    total_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw_output: str = ""
    error_taxonomy: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class EvalRunArtifact(BaseModel):
    """Timestamped benchmark artifact saved in evals/results/*.json."""

    run_id: str
    timestamp_utc: str
    system_name: str
    ablation_row: int | None = None
    model_id: str
    adapter_id: str | None = None
    strategy: Literal["ZERO_SHOT", "FEW_SHOT_GUIDED_JSON", "TOOL_USE", "ROUTED_3TIER"]
    eval_file: str = "data/eval_vault_300.jsonl"
    total_items: int
    overall_accuracy: float
    mas_crm_accuracy: float
    table_qa_exact_0pct_accuracy: float
    table_qa_tol_1pct_accuracy: float
    abstention_trap_accuracy: float
    multi_doc_accuracy: float
    router_tier_accuracy: float | None = None
    json_schema_valid_rate: float
    mean_ttft_ms: float
    p50_ttft_ms: float
    p95_ttft_ms: float
    mean_tok_per_s: float
    total_prompt_tokens: int
    total_completion_tokens: int
    peak_vram_mb: float
    per_item_results: list[ItemGradeResult] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Training Dataset Row Contracts (sft_train_550.jsonl & dpo_pairs_250.jsonl)
# ---------------------------------------------------------------------------


class SFTTrainingRow(BaseModel):
    """Row schema for data/sft_train_550.jsonl (strictly TRAIN_ALLOWED sources)."""

    row_id: str
    task_type: str
    source_doc_ids: list[str]
    messages: list[dict[str, str]]


class DPOPreferenceRow(BaseModel):
    """Row schema for data/dpo_pairs_250.jsonl (TRAIN_ALLOWED sources only)."""

    pair_id: str
    task_type: str
    source_doc_ids: list[str]
    prompt: str
    chosen: str
    rejected: str
    rejection_reason: str
