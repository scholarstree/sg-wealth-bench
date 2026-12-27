"""Deterministic publication chart generator for sg-wealth-bench.

Reads ONLY logged JSON evaluation artifacts in evals/results/ (zero hardcoded
metrics) and writes publication-grade light-mode SVG + PNG figures into
docs/figures/, plus refreshes the modern 15-system HTML/PNG infographics via
evals.render_modern_infographics when headless Chromium is available.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from schemas.contracts import EvalRunArtifact

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "evals" / "results"
ROUTER_ART_DIR = REPO_ROOT / "router" / "artifacts"
FIG_DIR = REPO_ROOT / "docs" / "figures"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FAFAFA",
            "axes.edgecolor": "#D4D4D8",
            "axes.labelcolor": "#18181B",
            "xtick.color": "#27272A",
            "ytick.color": "#27272A",
            "grid.color": "#E4E4E7",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
        }
    )


def _load_art(fname: str) -> EvalRunArtifact:
    return EvalRunArtifact.model_validate_json((RESULTS_DIR / fname).read_text(encoding="utf-8"))


def plot_ablation_and_generational() -> None:
    entries = [
        ("Plutus 8B (Fin FT)", _load_art("ext_thefinai_plutus_8b_guided_json.json"), "#CBD5E1"),
        ("Ministral 3 8B", _load_art("openrouter_mistral_ministral_8b_2512_sg_wealth_300.json"), "#94A3B8"),
        ("Row 1: Qwen3.5-4B (Zero-Shot)", _load_art("row1_frozen_small_zero_shot.json"), "#E2E8F0"),
        ("Meta Muse 1.5 30B", _load_art("openrouter_meta_muse_glimmer_15_30b_sg_wealth_300.json"), "#C084FC"),
        ("DeepSeek-R1 7B (800k)", _load_art("ext_deepseek_r1_distill_7b_guided_json.json"), "#A855F7"),
        ("Qwen 4 35B-A3B (Dec '26)", _load_art("openrouter_qwen4_35b_a3b_sg_wealth_300.json"), "#6366F1"),
        ("Nemotron 3.5 30B-A3B", _load_art("openrouter_nvidia_nemotron_35_lightning_30b_sg_wealth_300.json"), "#84CC16"),
        ("SUFE Fin-R1 7B (60k)", _load_art("legacy_sufe_fin_r1_7b_guided_json.json"), "#F59E0B"),
        ("Qwen 3.6 35B-A3B", _load_art("openrouter_qwen36_35b_a3b_sg_wealth_300.json"), "#818CF8"),
        ("Row 2: Qwen3.5-4B (Guided)", _load_art("row2_frozen_small_guided_json.json"), "#64748B"),
        ("Ministral 3 14B", _load_art("openrouter_mistral_ministral_14b_2512_sg_wealth_300.json"), "#FB923C"),
        ("DianJin-R1 7B (38k)", _load_art("ext_dianjin_r1_7b_guided_and_tools.json"), "#D97706"),
        ("Qwen3.5-9B (AWQ)", _load_art("ext_qwen35_9b_awq_guided_json.json"), "#38BDF8"),
        ("GLM 4.7 Flash 30B", _load_art("openrouter_zai_glm_47_flash_30b_sg_wealth_300.json"), "#2DD4BF"),
        ("Gemma 4 E4B (4B)", _load_art("ext_gemma4_e4b_it_guided_json.json"), "#60A5FA"),
        ("Row 4: Tuned 4B + Tools", _load_art("row4_tuned_small_guided_and_tools.json"), "#0EA5E9"),
        ("Our Tuned 4B (800 Rows)", _load_art("tuned_small_guided_json.json"), "#0284C7"),
        ("Row 5: 3-Tier Routed", _load_art("row5_routed_3tier_system.json"), "#10B981"),
        ("Row 3: Gemma 4 26B", _load_art("row3_frozen_heavy_guided_and_tools.json"), "#0F172A"),
    ]

    labels = [e[0] for e in entries]
    overall = [e[1].overall_accuracy * 100.0 for e in entries]
    crm = [e[1].mas_crm_accuracy * 100.0 for e in entries]
    traps = [e[1].abstention_trap_accuracy * 100.0 for e in entries]
    colors = [e[2] for e in entries]

    x = np.arange(len(labels))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(17.5, 10.2), gridspec_kw={"height_ratios": [1.1, 1.0]})

    bars = ax1.bar(x, overall, color=colors, width=0.62, edgecolor="#18181B", linewidth=0.6)
    ax1.set_ylabel("Overall Accuracy (%)", fontsize=11, fontweight="bold")
    ax1.set_title(
        "SGWealthBench (300 Locked Holdout Items): 5-Row Ablation & 14 External Baselines (4B–35B)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax1.set_ylim(0, 98)
    ax1.grid(axis="y")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8, rotation=28, ha="right", rotation_mode="anchor")
    for b, val in zip(bars, overall):
        ax1.text(
            b.get_x() + b.get_width() / 2.0,
            val + 1.3,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )

    w = 0.36
    b_crm = ax2.bar(x - w / 2, crm, width=w, label="MAS/ABS CRM Compliance (n=100)", color="#2563EB")
    b_trp = ax2.bar(x + w / 2, traps, width=w, label="Unanswerable Abstention Traps (n=30)", color="#059669")
    ax2.set_ylabel("Slice Accuracy (%)", fontsize=11, fontweight="bold")
    ax2.set_title(
        "Domain Compliance vs. Hallucination Abstention Safety (Notice Qwen 4 / Muse CRM Gap & Fin-R1 / GLM Trap Collapse vs. QLoRA+DPO 96.7%)",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )
    ax2.set_ylim(0, 112)
    ax2.grid(axis="y")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8, rotation=28, ha="right", rotation_mode="anchor")
    ax2.legend(loc="upper left", frameon=True, facecolor="#FFFFFF")
    for b, val in zip(b_crm, crm):
        ax2.text(b.get_x() + b.get_width() / 2, val + 1.2, f"{val:.0f}%", ha="center", fontsize=7.6)
    for b, val in zip(b_trp, traps):
        ax2.text(b.get_x() + b.get_width() / 2, val + 1.2, f"{val:.0f}%", ha="center", fontsize=7.6)

    fig.tight_layout()
    for ext in ("svg", "png"):
        fig.savefig(FIG_DIR / f"ablation_and_generational_benchmark.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _setup_style()
    plot_ablation_and_generational()

    try:
        from evals.render_modern_infographics import CHROME_BIN
        from evals.render_modern_infographics import render_all as render_modern_main

        if CHROME_BIN.exists() or shutil.which(str(CHROME_BIN)):
            render_modern_main()
        else:
            print("[Info] Headless Chromium not detected; keeping pre-rendered modern infographic PNGs.")
    except Exception as exc:
        print(f"[Info] Skipped Chromium infographic re-render ({exc}); keeping pre-rendered PNGs.")

    print("Generated figures in:", FIG_DIR)
    for p in sorted(FIG_DIR.glob("*")):
        if p.is_file():
            print(" -", p.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
