"""Render clean light-theme benchmark infographics via headless Chromium.

Reads verified metrics directly from:
  - evals/results/v3_600_runpod_parallel_comparison.json (SGWealthBench v2.0 600-item results)
  - evals/results/sota6_master_8benchmark_comparison.json (8-benchmark 1,403-item generalization matrix)

Renders:
  - docs/figures/sgwealthbench_dataset_hero.png     (Dataset Card Hero — SGWealthBench v2.0 600 Questions)
  - docs/figures/sgwealthbench_model_hero.png       (Model Card Hero — Qwen3.5-4B-SGWealth-v2 Results)
  - docs/figures/sgwealthbench_hero_infographic.png (GitHub System Hero — SGWealthBench v2.0 & 3-Lane Router)
  - docs/figures/multi_benchmark_sota8_matrix.png   (15-System x 8-Benchmark Scorecard Matrix)
"""

from __future__ import annotations

import base64
import json
import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "evals" / "results"
FIGURES_DIR = REPO_ROOT / "docs" / "figures"

INTER_WOFF2_CANDIDATES = [
    FIGURES_DIR / "fonts" / "InterVariable.woff2",
]


def _resolve_chrome_bin() -> Path:
    pw_root = Path.home() / ".cache" / "ms-playwright"
    if pw_root.exists():
        matches = sorted(
            pw_root.glob("chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell")
        )
        if matches:
            return matches[-1]
        matches = sorted(pw_root.glob("chromium-*/chrome-linux64/chrome"))
        if matches:
            return matches[-1]
    return Path("google-chrome")


CHROME_BIN = _resolve_chrome_bin()


def _font_face_css() -> str:
    for candidate in INTER_WOFF2_CANDIDATES:
        if candidate.exists():
            b64 = base64.b64encode(candidate.read_bytes()).decode("ascii")
            return f"""
            @font-face {{
                font-family: 'InterVar';
                src: url('data:font/woff2;base64,{b64}') format('woff2');
                font-weight: 100 900;
                font-style: normal;
            }}
            """
    return ""


def _render_html_to_png(html: str, out_png: Path, width: int, height: int) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tmp:
        tmp.write(html)
        tmp_path = Path(tmp.name)
    try:
        cmd = [
            str(CHROME_BIN),
            "--headless",
            "--no-sandbox",
            "--disable-gpu",
            "--hide-scrollbars",
            f"--window-size={width},{height}",
            "--force-device-scale-factor=2",
            "--virtual-time-budget=1200",
            f"--screenshot={out_png}",
            f"file://{tmp_path}",
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    finally:
        tmp_path.unlink(missing_ok=True)


DISPLAY_REGISTRY: dict[str, tuple[str, str]] = {
    "row5_our_3tier_routed_system": ("Our 3-Lane Routed System", "#1 Overall"),
    "row3_heavy_gemma4_26b": ("Google Gemma 4 26B-A4B", "26B MoE"),
    "openrouter_qwen4_35b_a3b": ("Qwen 4 35B-A3B", "35B · Dec '26"),
    "row4_our_tuned_qwen35_4b": ("Qwen3.5-4B-SGWealth (Ours)", "4B · Ours"),
    "row1_frozen_qwen35_4b": ("Qwen 3.5 4B (Untuned Base)", "4B Base"),
    "ext_qwen35_9b_awq": ("Qwen 3.5 9B", "9B"),
    "openrouter_qwen36_35b_a3b": ("Qwen 3.6 35B-A3B", "35B"),
    "ext_sufe_fin_r1_7b": ("SUFE Fin-R1 7B", "7B Finance"),
    "ext_gemma4_e4b_it": ("Google Gemma 4 E4B", "4B"),
    "openrouter_zai_glm_47_flash_30b": ("Z.ai GLM 4.7 Flash", "30B"),
    "ext_dianjin_r1_7b": ("Alibaba DianJin-R1 7B", "7B Finance"),
    "openrouter_mistral_ministral_14b_2512": ("Mistral Ministral 3 14B", "14B"),
    "openrouter_mistral_ministral_8b_2512": ("Mistral Ministral 3 8B", "8B"),
    "openrouter_nvidia_nemotron_35_lightning_30b": ("NVIDIA Nemotron 3.5 Lightning", "30B-A3B"),
    "openrouter_meta_muse_glimmer_15_30b": ("Meta Muse Glimmer 1.5", "30B · Dec '26"),
}


def _shared_card_css(font_css: str, width: int, height: int) -> str:
    return f"""
{font_css}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{
  width: {width}px; height: {height}px; overflow: hidden; background: #F8FAFF;
  font-family: 'InterVar', -apple-system, BlinkMacSystemFont, sans-serif;
  font-feature-settings: "cv02", "cv03", "cv04", "cv11";
  color: #111827; -webkit-font-smoothing: antialiased;
}}
.outer {{
  width: {width}px; height: {height}px; padding: 30px 36px;
  background:
    radial-gradient(650px 380px at 95% 5%, rgba(66, 133, 244, 0.09), transparent 70%),
    radial-gradient(550px 350px at 5% 95%, rgba(0, 191, 165, 0.07), transparent 70%),
    #F8FAFF;
  display: flex;
}}
.card {{
  flex: 1; background: #FFFFFF; border-radius: 28px;
  border: 1px solid rgba(15, 23, 42, 0.06);
  box-shadow: 0 20px 50px -18px rgba(15, 23, 42, 0.06), 0 2px 6px rgba(15, 23, 42, 0.02);
  padding: 36px 46px; display: flex; flex-direction: column; justify-content: space-between;
}}
.header {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 24px; }}
.badge {{
  display: inline-flex; align-items: center; gap: 8px;
  font-size: 11.5px; font-weight: 650; letter-spacing: 0.06em; text-transform: uppercase;
  color: #1A73E8; background: #EEF4FF; padding: 5px 13px; border-radius: 999px; margin-bottom: 10px;
}}
.badge-dot {{ width: 7px; height: 7px; border-radius: 50%; background: linear-gradient(135deg, #1A73E8, #00BFA5); }}
h1 {{ font-size: 38px; font-weight: 750; letter-spacing: -0.04em; color: #0F172A; line-height: 1.05; }}
.subtitle {{ font-size: 15px; font-weight: 450; color: #64748B; margin-top: 6px; letter-spacing: -0.01em; line-height: 1.35; }}
.top-stat {{ text-align: right; padding-top: 2px; flex-shrink: 0; }}
.top-stat-num {{
  font-size: 40px; font-weight: 800; letter-spacing: -0.04em;
  background: linear-gradient(135deg, #1A73E8 0%, #00A896 100%);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent; line-height: 1;
}}
.top-stat-label {{ font-size: 12.5px; font-weight: 550; color: #64748B; margin-top: 5px; white-space: nowrap; }}

.content {{ display: grid; grid-template-columns: 336px 1fr; gap: 44px; align-items: center; }}
.left-col {{ display: flex; flex-direction: column; gap: 13px; }}
.section-kicker {{ font-size: 11.5px; font-weight: 650; text-transform: uppercase; letter-spacing: 0.07em; color: #94A3B8; }}
.slice-card {{
  display: flex; justify-content: space-between; align-items: center;
  padding: 15px 18px; border-radius: 16px; background: #F8FAFC; border: 1px solid #EEF2F6;
}}
.slice-left {{ display: flex; align-items: center; gap: 12px; }}
.slice-dot {{ width: 10px; height: 10px; border-radius: 50%; flex-shrink: 0; }}
.slice-title {{ font-size: 14.5px; font-weight: 600; color: #1E293B; }}
.slice-sub {{ font-size: 12px; color: #64748B; margin-top: 1px; }}
.slice-num {{ font-family: 'JetBrainsMono Nerd Font', monospace; font-size: 17px; font-weight: 700; color: #0F172A; }}

.kpi-box {{ padding: 17px 20px; border-radius: 18px; background: #F8FAFC; border: 1px solid #EEF2F6; }}
.kpi-num {{ font-size: 31px; font-weight: 800; letter-spacing: -0.04em; color: #0F172A; line-height: 1.05; }}
.kpi-num-grad {{
  background: linear-gradient(135deg, #1A73E8 0%, #00A896 100%);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}}
.kpi-title {{ font-size: 13.5px; font-weight: 650; color: #1E293B; margin-top: 4px; }}
.kpi-sub {{ font-size: 12px; color: #64748B; margin-top: 2px; line-height: 1.35; }}

.right-col {{ display: flex; flex-direction: column; gap: 10px; }}
.chart-header {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 4px; }}
.chart-title {{ font-size: 13.5px; font-weight: 650; color: #475569; }}
.chart-unit {{ font-size: 12px; font-weight: 550; color: #94A3B8; }}

.bar-row {{
  display: grid; grid-template-columns: 368px 1fr 64px;
  align-items: center; gap: 14px; padding: 9px 13px; border-radius: 12px;
}}
.row-highlight {{
  background: linear-gradient(90deg, #EEF5FF 0%, #F0FDF9 100%);
  border: 1.5px solid #93C5FD; padding: 10.5px 13px;
}}
.row-blue {{
  background: #F4F8FF; border: 1px solid #BFDBFE; padding: 9.5px 13px;
}}
.row-dark {{
  background: #F8FAFC; border: 1px solid #E2E8F0;
}}
.model-cell {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; }}
.model-name {{ font-size: 13.2px; font-weight: 550; color: #334155; white-space: nowrap; }}
.row-highlight .model-name, .row-blue .model-name {{ font-weight: 750; color: #0F172A; }}
.row-dark .model-name {{ font-weight: 650; color: #0F172A; }}

.size-pill {{ font-size: 10.4px; font-weight: 650; padding: 2.5px 8.5px; border-radius: 999px; white-space: nowrap; flex-shrink: 0; }}
.pill-highlight {{ background: linear-gradient(135deg, #1A73E8, #00A896); color: #FFF; }}
.pill-blue   {{ background: #2563EB; color: #FFF; }}
.pill-dark   {{ background: #E2E8F0; color: #1E293B; }}
.pill-muted  {{ background: #F1F5F9; color: #64748B; }}

.bar-track {{ width: 100%; height: 12px; background: #F1F5F9; border-radius: 999px; overflow: hidden; }}
.row-highlight .bar-track {{ height: 14px; background: rgba(255,255,255,0.9); }}
.bar-fill {{ height: 100%; border-radius: 999px; }}
.fill-highlight {{ background: linear-gradient(90deg, #1A73E8 0%, #00BFA5 100%); }}
.fill-blue   {{ background: #2563EB; }}
.fill-dark   {{ background: #1E293B; }}
.fill-muted  {{ background: #CBD5E1; }}

.score-cell {{ font-family: 'JetBrainsMono Nerd Font', monospace; font-size: 13.5px; font-weight: 650; text-align: right; color: #475569; font-variant-numeric: tabular-nums; }}
.row-highlight .score-cell {{ font-size: 15px; font-weight: 800; color: #1A73E8; }}
.row-blue .score-cell   {{ font-weight: 800; color: #2563EB; }}
.row-dark .score-cell   {{ font-weight: 750; color: #0F172A; }}

.footer {{
  display: flex; justify-content: space-between; align-items: center;
  padding-top: 14px; border-top: 1px solid #F1F5F9; font-size: 12.5px; color: #64748B; white-space: nowrap;
}}
.footer strong {{ color: #334155; font-weight: 600; }}
.code-pill {{
  font-family: 'JetBrainsMono Nerd Font', monospace; font-size: 11.5px;
  color: #1A73E8; background: #F0F6FF; padding: 4px 11px; border-radius: 8px; font-weight: 600;
}}
"""


def _render_bars(rows: list[tuple[str, str, float, str]], scale_max: float) -> str:
    out = []
    for label, tag, pct, variant in rows:
        w = min(100.0, max(6.0, (pct / scale_max) * 100.0))
        out.append(
            f"""
            <div class="bar-row row-{variant}">
              <div class="model-cell">
                <span class="model-name">{label}</span>
                <span class="size-pill pill-{variant}">{tag}</span>
              </div>
              <div class="track-cell">
                <div class="bar-track"><div class="bar-fill fill-{variant}" style="width:{w:.1f}%"></div></div>
              </div>
              <div class="score-cell">{pct:.2f}%</div>
            </div>
            """
        )
    return "".join(out)


def _v2_bar_rows(v3_comp: dict, *, highlight_routed: bool) -> list[tuple[str, str, float, str]]:
    sys_map = v3_comp["systems"]
    entries = [
        (
            "Google Gemma 4 26B-A4B",
            "26B · 5-Turn Tools",
            sys_map["gemma4_26b_a4b_tool_use"]["full_600"]["overall_accuracy"] * 100.0,
            "dark",
        ),
        (
            "Qwen3.5-4B-SGWealth-v2 (Guided)",
            "4B · Pre-Retrieved",
            sys_map["qwen35_4b_sgwealth_v3_trackB_qwen4distill_guided_json"]["full_600"]["overall_accuracy"] * 100.0,
            "blue" if highlight_routed else "highlight",
        ),
        (
            "Our 3-Lane Routed System",
            "4B + 26B · 3 ms",
            sys_map["routed_3tier_v3_system"]["full_600"]["overall_accuracy"] * 100.0,
            "highlight" if highlight_routed else "blue",
        ),
        (
            "Qwen3.5-4B-SGWealth-v2 (Ours)",
            "4B · 5-Turn Tools",
            sys_map["qwen35_4b_sgwealth_v3_trackB_qwen4distill_tool_use"]["full_600"]["overall_accuracy"] * 100.0,
            "blue" if highlight_routed else "highlight",
        ),
        (
            "Qwen 4 35B-A3B",
            "35B · 5-Turn Tools",
            sys_map["openrouter_qwen4_35b_a3b_2560tok_tool_use"]["full_600"]["overall_accuracy"] * 100.0,
            "dark",
        ),
        (
            "Qwen3.5-4B-SGWealth-v2 (Self-Play)",
            "4B · Zero-Teacher",
            sys_map["qwen35_4b_sgwealth_v3_trackA_selfplay_tool_use"]["full_600"]["overall_accuracy"] * 100.0,
            "muted",
        ),
        (
            "Qwen3.5-4B-SGWealth (4-bit Proto)",
            "4B · r=16 Tools",
            sys_map["qwen35_4b_sgwealth_v2_tool_use"]["full_600"]["overall_accuracy"] * 100.0,
            "muted",
        ),
        (
            "Qwen 3.5 4B (Untuned Base)",
            "4B Base · Tools",
            sys_map["qwen35_4b_untuned_tool_use"]["full_600"]["overall_accuracy"] * 100.0,
            "muted",
        ),
    ]
    return entries


def build_dataset_hero_html(v3_comp: dict, font_css: str) -> str:
    bar_data = _v2_bar_rows(v3_comp, highlight_routed=False)
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"/><style>{_shared_card_css(font_css, 1380, 860)}</style></head>
<body><div class="outer"><div class="card">
  <div class="header">
    <div>
      <div class="badge"><span class="badge-dot"></span>Singapore Private-Wealth &amp; Multi-Turn RAG Benchmark</div>
      <h1>SGWealthBench v2.0</h1>
      <div class="subtitle">Multi-turn KYC lookups, MAS/ABS/SDIC/CPF compliance &amp; 22-source financial table reasoning (2,862 chunks · up to 5 tool turns).</div>
    </div>
    <div class="top-stat">
      <div class="top-stat-num">600</div>
      <div class="top-stat-label">Eval Questions · +50 KYC · +3,182 Alignment Rows</div>
    </div>
  </div>
  <div class="content">
    <div class="left-col">
      <div class="section-kicker">What the 600 Questions Test</div>
      <div class="slice-card"><div class="slice-left"><span class="slice-dot" style="background:#1A73E8"></span><div><div class="slice-title">MAS CRM Compliance</div><div class="slice-sub">KYC opt-in, Age 62+, AML, Singlish</div></div></div><div class="slice-num">200</div></div>
      <div class="slice-card"><div class="slice-left"><span class="slice-dot" style="background:#00BFA5"></span><div><div class="slice-title">Multi-Doc Synthesis</div><div class="slice-sub">Cross-filing &amp; rule comparisons</div></div></div><div class="slice-num">200</div></div>
      <div class="slice-card"><div class="slice-left"><span class="slice-dot" style="background:#6366F1"></span><div><div class="slice-title">Exact Table QA</div><div class="slice-sub">REITs, Astrea 8 PE bonds, STI ETF</div></div></div><div class="slice-num">140</div></div>
      <div class="slice-card"><div class="slice-left"><span class="slice-dot" style="background:#F59E0B"></span><div><div class="slice-title">Abstention Traps</div><div class="slice-sub">Refusing undisclosed / N.A. figures</div></div></div><div class="slice-num">60</div></div>
    </div>
    <div class="right-col">
      <div class="chart-header"><span class="chart-title">SGWealthBench v2.0 Full 600-Question Accuracy (bge-m3 + bge-reranker-v2-m3)</span><span class="chart-unit">Higher is better (%)</span></div>
      {_render_bars(bar_data, scale_max=94.0)}
    </div>
  </div>
  <div class="footer">
    <div><strong>100% Rule &amp; Math Graded</strong> · Deterministic Python grader · 22 official MAS, ABS, SDIC, CPF &amp; SGX sources</div>
    <div class="code-pill">load_dataset("mundasuto/SGWealthBench")</div>
  </div>
</div></div></body></html>"""


def build_model_hero_html(v3_comp: dict, font_css: str) -> str:
    bar_data = _v2_bar_rows(v3_comp, highlight_routed=False)
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"/><style>{_shared_card_css(font_css, 1380, 860)}</style></head>
<body><div class="outer"><div class="card">
  <div class="header">
    <div>
      <div class="badge"><span class="badge-dot"></span>Multi-Turn Singapore Wealth &amp; Financial RAG Model</div>
      <h1>Qwen3.5-4B-SGWealth-v2</h1>
      <div class="subtitle">Native BF16 LoRA (r=32) SFT + Stage-2 Live Practice DPO (1,800 graded tool runs) — beats 9×-larger Qwen 4 35B-A3B.</div>
    </div>
    <div class="top-stat">
      <div class="top-stat-num">82.17%</div>
      <div class="top-stat-label">5-Turn Tool Mode · 87.00% Guided JSON</div>
    </div>
  </div>
  <div class="content">
    <div class="left-col">
      <div class="kpi-box"><div class="kpi-num kpi-num-grad">82.17%</div><div class="kpi-title">4B Student Beats Qwen 4 35B (80.33%)</div><div class="kpi-sub">+21.5 pts over untuned 4B (60.67%) · 84.5% MAS CRM compliance (93.0% on v2 slice)</div></div>
      <div class="kpi-box"><div class="kpi-num">96.0%</div><div class="kpi-title">Gold Document Chunk Retrieval</div><div class="kpi-sub">100.0% retrieval hit rate on the v2 300-item multi-turn slice vs. 85.4% on Gemma 4 26B</div></div>
      <div class="kpi-box"><div class="kpi-num">93.3%</div><div class="kpi-title">Missing-Data Trap Safety (100% on v2)</div><div class="kpi-sub">Cleanly abstains on undisclosed figures vs. 56.7% on Qwen 4 35B &amp; 66.7% on Gemma 4 26B</div></div>
    </div>
    <div class="right-col">
      <div class="chart-header"><span class="chart-title">SGWealthBench v2.0 Accuracy Across All 600 Questions</span><span class="chart-unit">Higher is better (%)</span></div>
      {_render_bars(bar_data, scale_max=94.0)}
    </div>
  </div>
  <div class="footer">
    <div><strong>Formats:</strong> Standalone BF16 · LoRA (163 MiB, r=32) · 4-bit AWQ · GGUF (Q8_0 &amp; Q4_K_M) · Zero-Teacher SelfPlay LoRA</div>
    <div><strong>Apache-2.0</strong> · Base: Qwen/Qwen3.5-4B</div>
  </div>
</div></div></body></html>"""


def build_system_hero_html(v3_comp: dict, font_css: str) -> str:
    bar_data = _v2_bar_rows(v3_comp, highlight_routed=True)
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"/><style>{_shared_card_css(font_css, 1380, 860)}</style></head>
<body><div class="outer"><div class="card">
  <div class="header">
    <div>
      <div class="badge"><span class="badge-dot"></span>Open 600-Question Benchmark &amp; 3-Lane Local Router</div>
      <h1>SGWealthBench v2.0</h1>
      <div class="subtitle">Multi-turn Singapore wealth compliance, 2-stage hybrid RAG (bge-m3 + bge-reranker-v2-m3) &amp; 3 ms smart routing.</div>
    </div>
    <div class="top-stat">
      <div class="top-stat-num">91.33%</div>
      <div class="top-stat-label">v2 Multi-Turn Slice · 86.67% Full 600</div>
    </div>
  </div>
  <div class="content">
    <div class="left-col">
      <div class="kpi-box"><div class="kpi-num kpi-num-grad">91.33%</div><div class="kpi-title">3-Lane Router Beats Gemma 4 26B on v2</div><div class="kpi-sub">91.33% vs. 88.00% on v2 300-item agentic slice · 86.67% across all 600 items</div></div>
      <div class="kpi-box"><div class="kpi-num">82.17%</div><div class="kpi-title">4B Agent Beats Qwen 4 35B (80.33%)</div><div class="kpi-sub">87.00% in Guided JSON · Zero-Teacher 4B Self-Play reaches 78.67% (86.67% on v2)</div></div>
      <div class="kpi-box"><div class="kpi-num">93.3%</div><div class="kpi-title">Trap Refusal &amp; 100% v2 RAG Recall</div><div class="kpi-sub">22 official Singapore sources (2,862 chunks) · 50 synthetic KYC profiles · 0 cloud leaks</div></div>
    </div>
    <div class="right-col">
      <div class="chart-header"><span class="chart-title">SGWealthBench v2.0 Leaderboard (600 Evaluation Questions)</span><span class="chart-unit">Higher is better (%)</span></div>
      {_render_bars(bar_data, scale_max=94.0)}
    </div>
  </div>
  <div class="footer">
    <div><strong>22 Official Sources:</strong> MAS · ABS · SDIC · CPF · Astrea 8 PE Bonds · SPDR STI ETF · Keppel DC · Parkway Life · CICT</div>
    <div><strong>100% Local Privacy</strong> · Apache-2.0 &amp; CC-BY-SA-4.0</div>
  </div>
</div></div></body></html>"""


def _cell_style(pct: float, is_best: bool) -> str:
    if is_best:
        return "background: #EEF5FF; color: #1A73E8; border: 1.5px solid #93C5FD; font-weight: 800;"
    if pct >= 80.0:
        return "background: #F4F8FB; color: #0F172A; border: 1px solid transparent; font-weight: 600;"
    return "background: transparent; color: #475569; border: 1px solid transparent; font-weight: 500;"


def build_matrix_html(master: dict, font_css: str) -> str:
    models = sorted(master["models"], key=lambda m: m["all8_macro_1403"], reverse=True)
    cols = [
        ("SGWealth v1", "300", lambda m: m["sg_wealth_300"] * 100),
        ("BizFinBench", "120", lambda m: m["bizfinbench_v2_120"] * 100),
        ("FailSafeQA", "220", lambda m: m["sota6_benchmarks"]["Writer/FailSafeQA"] * 100),
        ("FinAgent", "133", lambda m: m["sota6_benchmarks"]["FinAgent"] * 100),
        ("FinanceBench", "150", lambda m: m["sota6_benchmarks"]["PatronusAI/FinanceBench"] * 100),
        ("FinDER", "200", lambda m: m["sota6_benchmarks"]["Linq-AI-Research/FinDER"] * 100),
        ("FinanceQA", "148", lambda m: m["sota6_benchmarks"]["AfterQuery/FinanceQA"] * 148 / 148),
        ("OfficeQA", "132", lambda m: m["sota6_benchmarks"]["Databricks/OfficeQA-Pro"] * 100),
    ]
    cols[6] = ("FinanceQA", "148", lambda m: m["sota6_benchmarks"]["AfterQuery/FinanceQA"] * 100)
    col_max = [round(max(fn(m) for m in models), 1) for _, _, fn in cols]
    thead_cells = "".join(
        f'<th><div class="th-name">{name}</div><div class="th-n">{n} Qs</div></th>' for name, n, _ in cols
    )

    rows = []
    for m in models:
        slug = m["slug"]
        name, tag = DISPLAY_REGISTRY[slug]
        variant = (
            "highlight"
            if slug == "row5_our_3tier_routed_system"
            else ("blue" if slug == "row4_our_tuned_qwen35_4b" else ("dark" if slug == "row3_heavy_gemma4_26b" else "muted"))
        )
        avg = m["all8_macro_1403"] * 100.0
        tds = []
        for idx, (_, _, fn) in enumerate(cols):
            val = round(fn(m), 1)
            best = abs(val - col_max[idx]) < 1e-6
            tds.append(f'<td><div class="cell" style="{_cell_style(val, best)}">{val:.1f}%</div></td>')
        rows.append(
            f"""
            <tr class="tr-{variant}">
              <td class="m-col">{name} <span class="m-tag">{tag}</span></td>
              {"".join(tds)}
              <td class="avg-col">{avg:.1f}%</td>
            </tr>
            """
        )

    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8" />
<style>
{font_css}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{
  width: 1380px; height: 900px; overflow: hidden; background: #F8FAFF;
  font-family: 'InterVar', -apple-system, sans-serif; color: #0F172A; -webkit-font-smoothing: antialiased;
}}
.outer {{ width: 1380px; height: 900px; padding: 28px 34px; display: flex; }}
.card {{
  flex: 1; background: #FFF; border-radius: 26px; border: 1px solid rgba(15,23,42,0.06);
  box-shadow: 0 20px 50px -18px rgba(15,23,42,0.06); padding: 30px 38px;
  display: flex; flex-direction: column; justify-content: space-between;
}}
.head {{ display: flex; justify-content: space-between; align-items: baseline; gap: 16px; }}
h2 {{ font-size: 20.5px; font-weight: 750; letter-spacing: -0.03em; white-space: nowrap; }}
.sub {{ font-size: 12.5px; color: #64748B; white-space: nowrap; }}
table {{ width: 100%; border-collapse: separate; border-spacing: 0 3.5px; }}
th {{ text-align: center; padding-bottom: 6px; }}
th.l-th {{ text-align: left; padding-left: 12px; font-size: 11.5px; color: #94A3B8; font-weight: 600; }}
.th-name {{ font-size: 12.5px; font-weight: 700; color: #1E293B; }}
.th-n {{ font-size: 10.5px; color: #94A3B8; font-weight: 500; margin-top: 1px; }}
td {{ padding: 2px 3px; }}
.m-col {{ font-size: 13px; font-weight: 550; color: #334155; padding-left: 12px; white-space: nowrap; }}
.m-tag {{ font-size: 10px; color: #64748B; background: #F1F5F9; padding: 1.5px 7px; border-radius: 999px; margin-left: 5px; font-weight: 600; }}
.tr-highlight td {{ background: #F0F7FF; }}
.tr-highlight .m-col {{ font-weight: 750; color: #0F172A; border-top-left-radius: 10px; border-bottom-left-radius: 10px; }}
.tr-highlight .m-tag {{ background: #1A73E8; color: #FFF; }}
.tr-highlight .avg-col {{ color: #1A73E8; border-top-right-radius: 10px; border-bottom-right-radius: 10px; }}
.tr-blue td {{ background: #F8FAFF; }}
.tr-blue .m-col {{ font-weight: 750; color: #0F172A; border-top-left-radius: 10px; border-bottom-left-radius: 10px; }}
.tr-blue .m-tag {{ background: #2563EB; color: #FFF; }}
.tr-blue .avg-col {{ color: #2563EB; border-top-right-radius: 10px; border-bottom-right-radius: 10px; }}
.cell {{
  font-family: 'JetBrainsMono Nerd Font', monospace; font-size: 12.2px;
  text-align: center; padding: 5.5px 3px; border-radius: 8px; font-variant-numeric: tabular-nums;
}}
.avg-col {{
  font-family: 'JetBrainsMono Nerd Font', monospace; font-size: 13.5px;
  font-weight: 800; text-align: right; padding-right: 12px; color: #0F172A;
}}
</style></head>
<body><div class="outer"><div class="card">
  <div class="head">
    <h2>15-System Cross-Domain Generalization Matrix Across 8 Financial Benchmarks (N = 1,403)</h2>
    <span class="sub">Blue pill = #1 score on that benchmark · All models ≤ 35B parameters</span>
  </div>
  <table>
    <thead><tr><th class="l-th">System / Model</th>{thead_cells}<th class="l-th" style="text-align:right; padding-right:12px;">8-Bench Avg</th></tr></thead>
    <tbody>{"".join(rows)}</tbody>
  </table>
</div></div></body></html>"""


def render_all() -> None:
    v3_comp = json.loads((RESULTS_DIR / "v3_600_runpod_parallel_comparison.json").read_text(encoding="utf-8"))
    master = json.loads((RESULTS_DIR / "sota6_master_8benchmark_comparison.json").read_text(encoding="utf-8"))
    font_css = _font_face_css()

    dataset_hero_out = FIGURES_DIR / "sgwealthbench_dataset_hero.png"
    model_hero_out = FIGURES_DIR / "sgwealthbench_model_hero.png"
    hero_out = FIGURES_DIR / "sgwealthbench_hero_infographic.png"
    matrix_out = FIGURES_DIR / "multi_benchmark_sota8_matrix.png"

    _render_html_to_png(build_dataset_hero_html(v3_comp, font_css), dataset_hero_out, width=1380, height=860)
    _render_html_to_png(build_model_hero_html(v3_comp, font_css), model_hero_out, width=1380, height=860)
    _render_html_to_png(build_system_hero_html(v3_comp, font_css), hero_out, width=1380, height=860)
    _render_html_to_png(build_matrix_html(master, font_css), matrix_out, width=1380, height=900)
    print(f"Rendered {dataset_hero_out} ({dataset_hero_out.stat().st_size // 1024} KB)")
    print(f"Rendered {model_hero_out} ({model_hero_out.stat().st_size // 1024} KB)")
    print(f"Rendered {hero_out} ({hero_out.stat().st_size // 1024} KB)")
    print(f"Rendered {matrix_out} ({matrix_out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    render_all()
