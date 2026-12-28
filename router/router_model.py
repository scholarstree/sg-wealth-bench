"""Fast (<5 ms) 3-lane query router for sg-wealth-bench.

Architecture:
  - Frozen `BAAI/bge-small-en-v1.5` encoder (MIT License, 33.4M params, FP16 on CUDA)
    producing concatenated L2-normalized `[CLS]` (384-d) and mean-pooled (384-d) vectors.
  - 12 lightweight regex features capturing post-call note phrasing, MAS/ABS compliance
    cues, single-table math structure, and multi-report comparison phrasing.
  - `StandardScaler` + 2-layer MLP classifier head saved in `router/artifacts/`.

Exposes `SGRouter.predict(prompt: str) -> RouterDecision` for `evals/run_eval.py`,
`baselines/`, and `train/`.
"""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from schemas.contracts import EvalVaultItem, RouterDecision, RoutingTierLiteral

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
DEFAULT_ENCODER_ID = "BAAI/bge-small-en-v1.5"

TIER_LABELS: tuple[RoutingTierLiteral, RoutingTierLiteral, RoutingTierLiteral] = (
    "TIER_1_DIRECT",
    "TIER_2_TOOL",
    "TIER_3_AGENTIC",
)
TIER_TO_IDX: dict[RoutingTierLiteral, int] = {t: i for i, t in enumerate(TIER_LABELS)}

# ---------------------------------------------------------------------------
# Lightweight Deterministic Structural Feature Extractor (<0.03 ms per prompt)
# ---------------------------------------------------------------------------

_DICTATION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bspoke\s+with\b",
        r"\bjust\s+(?:finished|wrapped|had|got\s+off)\s+(?:a\s+)?call\b",
        r"\badvisor\s+dictation\b",
        r"\bpost[-\s]?call\b",
        r"\bcrm\b",
        r"\brewritten_compliant_note\b",
        r"\bpostcallcrmextraction\b",
        r"\brelationship\s+manager\b",
        r"\brm\s+(?:note|call|summary|dictation)\b",
        r"\bpitched\b",
        r"\btold\s+(?:him|her|the\s+client|mr\.?|mrs\.?|ms\.?|mdm\.?|madam|dr\.?)\b",
        r"\bclient\s+(?:call|meeting|conversation|voice\s+note|asked\s+during)\b",
        r"\blog\s+(?:this|the)\s+(?:call|note|meeting)\b",
        r"\bvoice\s+(?:note|dictation|transcript)\b",
    )
)

_COMPLIANCE_AUDIT_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bfair\s+dealing\b",
        r"\bfaa[-\s]?n16\b",
        r"\bpb\s+code\b",
        r"\bprivate\s+banking\s+code\b",
        r"\bpromissory\b",
        r"\bguaranteed?\b",
        r"\brisk[-\s]?free\b",
        r"\bzero\s+downside\b",
        r"\b100%\s+safe\b",
        r"\bassured\s+(?:return|yield|principal)\b",
        r"\bcompliance\s+red\s+flags?\b",
        r"\bstrip(?:ped|ping)?\s+(?:of\s+)?promissory\b",
        r"\bcompliant\s+(?:crm\s+)?(?:note|summary|rewrite)\b",
    )
)

_SINGLE_METRIC_CALC_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bwhat\s+(?:was|is|were)\s+the\b",
        r"\bcalculate\b",
        r"\bcompute\b",
        r"\bpercentage\s+(?:change|share|of|increase|decrease)\b",
        r"\bbasis\s+points?\b",
        r"\bbps\b",
        r"\bratio\b",
        r"\bmargin\b",
        r"\btable\b",
        r"\bbalance\s+sheet\b",
        r"\bincome\s+statement\b",
        r"\bcash\s+flow\b",
        r"\bdisclosed\b",
        r"\bguidance\b",
        r"\bhow\s+much\b",
        r"\baggregate\s+leverage\b",
        r"\binterest\s+coverage\b",
        r"\bnet\s+property\s+income\b",
        r"\bdpu\b",
        r"\bebitda\b",
    )
)

_MULTI_DOC_COMPARISON_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bcompare\b",
        r"\bcomparison\b",
        r"\bversus\b",
        r"\bvs\.?\s",
        r"\bcontrast\b",
        r"\bacross\s+(?:both|all|the\s+two|multiple|two|three|separate|different)\b",
        r"\bbetween\s+(?:the\s+)?(?:fy\s*)?(?:19|20)\d{2}\b.*\band\s+(?:the\s+)?(?:fy\s*)?(?:19|20)\d{2}\b",
        r"\bfrom\s+(?:the\s+)?(?:fy\s*)?(?:19|20)\d{2}\b.*\bto\s+(?:the\s+)?(?:fy\s*)?(?:19|20)\d{2}\b",
        r"\bsynthesize\b",
        r"\bsynthesis\b",
        r"\breconcile\b",
        r"\brelative\s+to\b",
        r"\bboth\s+(?:the\s+)?(?:filings|reports|disclosures|issuers|trusts|reits|documents|bulletins|issues|tables|years)\b",
        r"\btwo\s+(?:separate\s+)?(?:filings|reports|disclosures|issuers|trusts|reits|documents|bulletins|issues)\b",
        r"\bmulti[-\s]?(?:doc(?:ument)?|year|period|filing|table|hop)\b",
        r"\bcross[-\s]?(?:issuer|filing|document|period|report|year)\b",
        r"\bfrom\s+.*\s+report\s+to\s+.*\s+(?:update|report|slides|filing)\b",
        r"\bshift(?:ing)?\s+allocation\s+(?:from|between)\b",
        r"\bwhich\s+(?:of\s+the\s+two|issuer|trust|reit|company|report)\b",
        r"\boutperformed\b",
        r"\bcombined\s+(?:across|total\s+across)\b",
        r"\blook[-\s]?through\b",
        r"\bcontrasted?\b",
        r"\bboth\s+instruments?\b",
        r"\balongside\b",
        r"\ballocates?\s+s?\$[\d,]+\s+to\b",
    )
)

_SUITABILITY_MANDATE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bsuitability\s+(?:assessment|synthesis|evaluation|analysis|memo|review)\b",
        r"\bevaluate\s+(?:whether|suitability|portfolio)\b",
        r"\bassess\s+(?:whether|suitability|portfolio)\b",
        r"\bmandate\b",
        r"\bportfolio\s+(?:allocation|rebalancing|tilt|recommendation|construction)\b",
        r"\brisk\s+(?:appetite|tolerance|budget)\b",
    )
)

_PERIOD_REGEX = re.compile(
    r"\b(?:(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+(?:19|20)\d{2}|"
    r"fy\s*(?:19|20)\d{2}|[1-4]q\s*(?:19|20)\d{2}|q[1-4]\s*(?:19|20)\d{2}|"
    r"[12]h\s*(?:19|20)\d{2}|h[12]\s*(?:19|20)\d{2}|(?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_REPORT_KIND_REGEX = re.compile(
    r"\b(?:annual\s+report|business\s+update|presentation\s+slides|interim\s+report|"
    r"10-k|10-q|quarterly\s+update|treasury\s+bulletin|financial\s+statements|bulletin)\b",
    re.IGNORECASE,
)
_JSON_SCHEMA_REGEX = re.compile(
    r"\b(?:json|schema|crm\s+card|structured\s+extraction|postcallcrmextraction|rewritten_compliant_note)\b",
    re.IGNORECASE,
)
_KYC_CLIENT_ID_REGEX = re.compile(
    r"\bclient\s*id\s*[:=-]\s*[a-z]{2,5}[-_][a-z]{2,5}[-_]\d+\b",
    re.IGNORECASE,
)
_NUMBER_REGEX = re.compile(r"\b\d+(?:\.\d+)?%?\b")

NUM_STRUCTURAL_FEATURES = 13


def extract_structural_features(prompt: str) -> np.ndarray:
    """Compute 12 fast domain-invariant structural features for a single prompt."""
    text = prompt.strip()
    char_len = len(text)
    words = text.split()
    word_count = max(1, len(words))

    dictation_hits = sum(1 for pat in _DICTATION_PATTERNS if pat.search(text))
    compliance_hits = sum(1 for pat in _COMPLIANCE_AUDIT_PATTERNS if pat.search(text))
    single_calc_hits = sum(1 for pat in _SINGLE_METRIC_CALC_PATTERNS if pat.search(text))
    multi_doc_hits = sum(1 for pat in _MULTI_DOC_COMPARISON_PATTERNS if pat.search(text))
    suitability_hits = sum(1 for pat in _SUITABILITY_MANDATE_PATTERNS if pat.search(text))

    distinct_periods = len({m.lower().replace(" ", "") for m in _PERIOD_REGEX.findall(text)})
    distinct_report_kinds = len({m.lower() for m in _REPORT_KIND_REGEX.findall(text)})
    json_flag = 1.0 if _JSON_SCHEMA_REGEX.search(text) else 0.0
    kyc_lookup_flag = 1.0 if _KYC_CLIENT_ID_REGEX.search(text) else 0.0
    qmark_count = float(min(text.count("?"), 5))
    num_tokens = len(_NUMBER_REGEX.findall(text))

    # Interaction distinguishing analytical multi-doc suitability synthesis (Tier 3)
    # from conversational post-call RM voice dictation (Tier 1)
    multi_suitability_interaction = float(multi_doc_hits * (1 + suitability_hits)) / (
        1.0 + float(dictation_hits)
    )

    return np.array(
        [
            math.log1p(char_len),
            math.log1p(word_count),
            qmark_count,
            float(dictation_hits),
            float(compliance_hits),
            float(single_calc_hits),
            float(multi_doc_hits),
            float(distinct_periods),
            float(distinct_report_kinds),
            json_flag,
            multi_suitability_interaction,
            float(num_tokens) / float(word_count),
            kyc_lookup_flag,
        ],
        dtype=np.float32,
    )


def extract_structural_features_batch(prompts: list[str]) -> np.ndarray:
    """Compute `(N, 12)` structural feature matrix for a list of prompts."""
    if not prompts:
        return np.zeros((0, NUM_STRUCTURAL_FEATURES), dtype=np.float32)
    return np.vstack([extract_structural_features(p) for p in prompts]).astype(np.float32)


# ---------------------------------------------------------------------------
# Calibrated MLP Head (Pure PyTorch / NumPy dual execution from .npz weights)
# ---------------------------------------------------------------------------


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _layernorm_np(
    x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5
) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * weight + bias


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


class CalibratedMLPHeadTorch(torch.nn.Module):
    """2-layer LayerNorm-SiLU MLP head loaded directly from git-tracked `.npz` arrays."""

    def __init__(self, input_dim: int, hidden1: int = 192, hidden2: int = 64, num_classes: int = 3) -> None:
        super().__init__()
        self.fc1 = torch.nn.Linear(input_dim, hidden1)
        self.ln1 = torch.nn.LayerNorm(hidden1)
        self.act1 = torch.nn.SiLU()
        self.drop1 = torch.nn.Dropout(0.25)
        self.fc2 = torch.nn.Linear(hidden1, hidden2)
        self.ln2 = torch.nn.LayerNorm(hidden2)
        self.act2 = torch.nn.SiLU()
        self.drop2 = torch.nn.Dropout(0.15)
        self.fc_out = torch.nn.Linear(hidden2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop1(self.act1(self.ln1(self.fc1(x))))
        h = self.drop2(self.act2(self.ln2(self.fc2(h))))
        return self.fc_out(h)

    def export_npz_dict(
        self,
        *,
        scaler_mean: np.ndarray,
        scaler_scale: np.ndarray,
        temperature: float,
    ) -> dict[str, np.ndarray]:
        """Serialize all parameters + scaler + temperature to float32 numpy arrays."""
        sd = self.state_dict()
        return {
            "fc1_weight": sd["fc1.weight"].detach().cpu().float().numpy(),
            "fc1_bias": sd["fc1.bias"].detach().cpu().float().numpy(),
            "ln1_weight": sd["ln1.weight"].detach().cpu().float().numpy(),
            "ln1_bias": sd["ln1.bias"].detach().cpu().float().numpy(),
            "fc2_weight": sd["fc2.weight"].detach().cpu().float().numpy(),
            "fc2_bias": sd["fc2.bias"].detach().cpu().float().numpy(),
            "ln2_weight": sd["ln2.weight"].detach().cpu().float().numpy(),
            "ln2_bias": sd["ln2.bias"].detach().cpu().float().numpy(),
            "fc_out_weight": sd["fc_out.weight"].detach().cpu().float().numpy(),
            "fc_out_bias": sd["fc_out.bias"].detach().cpu().float().numpy(),
            "scaler_mean": scaler_mean.astype(np.float32),
            "scaler_scale": scaler_scale.astype(np.float32),
            "temperature": np.array([temperature], dtype=np.float32),
        }

    @classmethod
    def from_npz(cls, weights: dict[str, np.ndarray]) -> "CalibratedMLPHeadTorch":
        fc1_w = weights["fc1_weight"]
        fc2_w = weights["fc2_weight"]
        out_w = weights["fc_out_weight"]
        model = cls(
            input_dim=int(fc1_w.shape[1]),
            hidden1=int(fc1_w.shape[0]),
            hidden2=int(fc2_w.shape[0]),
            num_classes=int(out_w.shape[0]),
        )
        state = {
            "fc1.weight": torch.from_numpy(weights["fc1_weight"]),
            "fc1.bias": torch.from_numpy(weights["fc1_bias"]),
            "ln1.weight": torch.from_numpy(weights["ln1_weight"]),
            "ln1.bias": torch.from_numpy(weights["ln1_bias"]),
            "fc2.weight": torch.from_numpy(weights["fc2_weight"]),
            "fc2.bias": torch.from_numpy(weights["fc2_bias"]),
            "ln2.weight": torch.from_numpy(weights["ln2_weight"]),
            "ln2.bias": torch.from_numpy(weights["ln2_bias"]),
            "fc_out.weight": torch.from_numpy(weights["fc_out_weight"]),
            "fc_out.bias": torch.from_numpy(weights["fc_out_bias"]),
        }
        model.load_state_dict(state, strict=True)
        model.eval()
        return model


# ---------------------------------------------------------------------------
# Public Runtime Tier-0 Router (`SGRouter`)
# ---------------------------------------------------------------------------


def load_bge_encoder(
    model_name: str = DEFAULT_ENCODER_ID,
    *,
    device: torch.device,
    use_fp16: bool = True,
) -> tuple[Any, Any]:
    """Load `BAAI/bge-small-en-v1.5` tokenizer & encoder, preferring local HF cache."""
    dtype = torch.float16 if (use_fp16 and device.type == "cuda") else torch.float32
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        encoder = AutoModel.from_pretrained(
            model_name,
            local_files_only=True,
            dtype=dtype,
        )
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=False)
        encoder = AutoModel.from_pretrained(
            model_name,
            local_files_only=False,
            dtype=dtype,
        )
    encoder.to(device)
    encoder.eval()
    return tokenizer, encoder


@torch.inference_mode()
def encode_bge_features(
    prompts: list[str],
    *,
    tokenizer: Any,
    encoder: Any,
    device: torch.device,
    max_length: int = 256,
    batch_size: int = 64,
) -> np.ndarray:
    """Encode prompts into `(N, 768)` `[CLS_norm || MeanPool_norm]` float32 embeddings."""
    all_vecs: list[np.ndarray] = []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        encoded = tokenizer(
            chunk,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(device, non_blocking=True) for k, v in encoded.items()}
        outputs = encoder(**encoded)
        hidden = outputs.last_hidden_state.float()  # (B, L, H)

        cls_vec = torch.nn.functional.normalize(hidden[:, 0, :], p=2, dim=-1)

        mask = encoded["attention_mask"].unsqueeze(-1).float()  # (B, L, 1)
        denom = torch.clamp(mask.sum(dim=1), min=1e-6)
        mean_raw = (hidden * mask).sum(dim=1) / denom
        mean_vec = torch.nn.functional.normalize(mean_raw, p=2, dim=-1)

        combined = torch.cat([cls_vec, mean_vec], dim=-1)  # (B, 2*H = 768)
        all_vecs.append(combined.cpu().numpy().astype(np.float32))

    return np.vstack(all_vecs) if all_vecs else np.zeros((0, 768), dtype=np.float32)


class SGRouter:
    """Fast (<5 ms) 3-lane query router returning a `RouterDecision`.

    Used by:
      - `evals.run_eval.run_evaluation_async(router_fn=router.route_eval_item)`
      - `router.sweep_pareto_tokenomics` via `predict_batch_proba()`
    """

    def __init__(
        self,
        artifact_dir: Path | str = DEFAULT_ARTIFACT_DIR,
        *,
        model_name: str | None = None,
        device: str | None = None,
        use_fp16: bool = True,
        max_length: int | None = None,
        warmup: bool = True,
    ) -> None:
        self.artifact_dir = Path(artifact_dir)
        config_path = self.artifact_dir / "sg_router_config.json"
        npz_path = self.artifact_dir / "sg_router_head.npz"

        if not config_path.exists() or not npz_path.exists():
            raise FileNotFoundError(
                f"Trained router artifacts missing in {self.artifact_dir}. "
                "Run `python -m router.train_router` first."
            )

        self.config: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
        self.model_name: str = model_name or str(self.config.get("encoder_model_id", DEFAULT_ENCODER_ID))
        self.max_length: int = max_length or int(self.config.get("max_length", 256))

        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(resolved_device)
        self.use_fp16 = bool(use_fp16 and self.device.type == "cuda")

        self.tokenizer, self.encoder = load_bge_encoder(
            self.model_name,
            device=self.device,
            use_fp16=self.use_fp16,
        )

        with np.load(npz_path) as archive:
            weights_dict = {k: archive[k] for k in archive.files}

        self._npz_weights = weights_dict
        self.temperature = float(weights_dict["temperature"][0])
        self.head = CalibratedMLPHeadTorch.from_npz(weights_dict).to(self.device).eval()

        self._scaler_mean_t = torch.from_numpy(weights_dict["scaler_mean"]).to(
            self.device, dtype=torch.float32
        )
        self._scaler_scale_t = torch.from_numpy(weights_dict["scaler_scale"]).to(
            self.device, dtype=torch.float32
        )

        if warmup:
            self._run_warmup()

    def _run_warmup(self) -> None:
        sample = (
            "Spoke with Moderate client regarding commercial REIT leverage of 38.1% "
            "and prepared a compliant post-call CRM summary."
        )
        for _ in range(3):
            _ = self.predict(sample)

    @staticmethod
    def _validate_prompt(prompt: str) -> str:
        if not isinstance(prompt, str):
            raise ValueError(f"Prompt must be a str, got {type(prompt).__name__}")
        cleaned = prompt.strip()
        if not cleaned:
            raise ValueError("Prompt must be a non-empty string.")
        return cleaned

    @torch.inference_mode()
    def _forward_single(
        self, prompt: str, *, synchronize_cuda: bool = False
    ) -> tuple[np.ndarray, float]:
        cleaned = self._validate_prompt(prompt)
        if synchronize_cuda and self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        struct_np = extract_structural_features(cleaned)
        encoded = self.tokenizer(
            cleaned,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device, non_blocking=True) for k, v in encoded.items()}
        hidden = self.encoder(**encoded).last_hidden_state.float()  # (1, L, 384)

        cls_vec = torch.nn.functional.normalize(hidden[:, 0, :], p=2, dim=-1)
        mask = encoded["attention_mask"].unsqueeze(-1).float()
        mean_raw = (hidden * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1e-6)
        mean_vec = torch.nn.functional.normalize(mean_raw, p=2, dim=-1)

        struct_t = torch.from_numpy(struct_np).unsqueeze(0).to(self.device, dtype=torch.float32)
        feat = torch.cat([cls_vec, mean_vec, struct_t], dim=-1)
        feat_norm = (feat - self._scaler_mean_t) / self._scaler_scale_t

        logits = self.head(feat_norm) / max(self.temperature, 1e-4)
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy().astype(np.float64)

        if synchronize_cuda and self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return probs, elapsed_ms

    def predict_with_probs(
        self, prompt: str, *, synchronize_cuda: bool = False
    ) -> tuple[RouterDecision, dict[RoutingTierLiteral, float]]:
        """Run single-item routing and return `(RouterDecision, tier_probabilities)`."""
        probs, elapsed_ms = self._forward_single(prompt, synchronize_cuda=synchronize_cuda)
        best_idx = int(np.argmax(probs))
        best_tier: RoutingTierLiteral = TIER_LABELS[best_idx]
        confidence = float(np.clip(probs[best_idx], 0.0, 1.0))
        decision = RouterDecision(
            tier=best_tier,
            confidence=round(confidence, 6),
            estimated_latency_ms=round(elapsed_ms, 3),
        )
        prob_map: dict[RoutingTierLiteral, float] = {
            TIER_LABELS[i]: float(probs[i]) for i in range(len(TIER_LABELS))
        }
        return decision, prob_map

    def predict(self, prompt: str, *, synchronize_cuda: bool = False) -> RouterDecision:
        """Predict validated `RouterDecision` (`tier`, `confidence`, `estimated_latency_ms`)."""
        decision, _ = self.predict_with_probs(prompt, synchronize_cuda=synchronize_cuda)
        return decision

    def predict_proba(self, prompt: str) -> dict[RoutingTierLiteral, float]:
        """Return calibrated class probabilities `{tier: probability}` for a single prompt."""
        _, prob_map = self.predict_with_probs(prompt, synchronize_cuda=False)
        return prob_map

    @torch.inference_mode()
    def predict_batch_proba(self, prompts: list[str], batch_size: int = 64) -> np.ndarray:
        """Return `(N, 3)` calibrated class probabilities ordered by `TIER_LABELS`."""
        if not prompts:
            return np.zeros((0, len(TIER_LABELS)), dtype=np.float64)
        cleaned = [self._validate_prompt(p) for p in prompts]
        bge_feats = encode_bge_features(
            cleaned,
            tokenizer=self.tokenizer,
            encoder=self.encoder,
            device=self.device,
            max_length=self.max_length,
            batch_size=batch_size,
        )
        struct_feats = extract_structural_features_batch(cleaned)
        full_feats = np.hstack([bge_feats, struct_feats]).astype(np.float32)

        feat_t = torch.from_numpy(full_feats).to(self.device, dtype=torch.float32)
        feat_norm = (feat_t - self._scaler_mean_t) / self._scaler_scale_t
        logits = self.head(feat_norm) / max(self.temperature, 1e-4)
        probs = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
        return probs

    def route_eval_item(self, item: EvalVaultItem) -> RoutingTierLiteral:
        """Adapter matching `router_fn: Callable[[EvalVaultItem], RoutingTierLiteral]` in `evals/run_eval.py`."""
        return self.predict(item.prompt).tier
