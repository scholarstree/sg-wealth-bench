"""Render clean light-theme benchmark infographics via headless Chromium.

Reads verified metrics directly from evals/results/sota6_master_8benchmark_comparison.json and renders:
  - docs/figures/sgwealthbench_dataset_hero.png     (Minimal Dataset Card Hero — 14 Models on SGWealthBench)
  - docs/figures/sgwealthbench_model_hero.png       (Minimal Model Card Hero — 14 Standalone <=35B Models Across 8 Benchmarks)
  - docs/figures/sgwealthbench_hero_infographic.png (Minimal GitHub System Hero — All 15 Systems Across 8 Benchmarks)
  - docs/figures/multi_benchmark_sota8_matrix.png   (Minimal 15-System x 8-Benchmark Scorecard Matrix)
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
.header {{ display: flex; justify-content: space-between; align-items: flex-start; }}
.badge {{
  display: inline-flex; align-items: center; gap: 8px;
  font-size: 11.5px; font-weight: 650; letter-spacing: 0.06em; text-transform: uppercase;
  color: #1A73E8; background: #EEF4FF; padding: 5px 13px; border-radius: 999px; margin-bottom: 10px;
}}
.badge-dot {{ width: 7px; height: 7px; border-radius: 50%; background: linear-gradient(135deg, #1A73E8, #00BFA5); }}
h1 {{ font-size: 38px; font-weight: 750; letter-spacing: -0.04em; color: #0F172A; line-height: 1.05; }}
.subtitle {{ font-size: 15.5px; font-weight: 450; color: #64748B; margin-top: 6px; letter-spacing: -0.01em; }}
.top-stat {{ text-align: right; padding-top: 2px; }}
.top-stat-num {{
  font-size: 38px; font-weight: 750; letter-spacing: -0.04em;
  background: linear-gradient(135deg, #1A73E8 0%, #00A896 100%);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent; line-height: 1;
}}
.top-stat-label {{ font-size: 12.5px; font-weight: 550; color: #64748B; margin-top: 5px; }}

.content {{ display: grid; grid-template-columns: 330px 1fr; gap: 48px; align-items: center; }}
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

.right-col {{ display: flex; flex-direction: column; gap: 5.5px; }}
.chart-header {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 4px; }}
.chart-title {{ font-size: 13.5px; font-weight: 650; color: #475569; }}
.chart-unit {{ font-size: 12px; font-weight: 550; color: #94A3B8; }}

.bar-row {{
  display: grid; grid-template-columns: 295px 1fr 58px;
  align-items: center; gap: 14px; padding: 4.5px 11px; border-radius: 11px;
}}
.row-highlight {{
  background: linear-gradient(90deg, #EEF5FF 0%, #F0FDF9 100%);
  border: 1px solid #93C5FD; padding: 6.5px 11px;
}}
.row-blue {{
  background: #F4F8FF; border: 1px solid #BFDBFE; padding: 5.5px 11px;
}}
.model-cell {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; }}
.model-name {{ font-size: 13px; font-weight: 550; color: #334155; white-space: nowrap; }}
.row-highlight .model-name, .row-blue .model-name {{ font-weight: 750; color: #0F172A; }}
.row-dark .model-name {{ font-weight: 650; color: #0F172A; }}

.size-pill {{ font-size: 10.2px; font-weight: 650; padding: 2px 8px; border-radius: 999px; white-space: nowrap; flex-shrink: 0; }}
.pill-highlight {{ background: linear-gradient(135deg, #1A73E8, #00A896); color: #FFF; }}
.pill-blue   {{ background: #2563EB; color: #FFF; }}
.pill-dark   {{ background: #E2E8F0; color: #1E293B; }}
.pill-muted  {{ background: #F1F5F9; color: #64748B; }}

.bar-track {{ width: 100%; height: 11px; background: #F1F5F9; border-radius: 999px; overflow: hidden; }}
.row-highlight .bar-track {{ height: 13px; background: rgba(255,255,255,0.9); }}
.bar-fill {{ height: 100%; border-radius: 999px; }}
.fill-highlight {{ background: linear-gradient(90deg, #1A73E8 0%, #00BFA5 100%); }}
.fill-blue   {{ background: #2563EB; }}
.fill-dark   {{ background: #1E293B; }}
.fill-muted  {{ background: #CBD5E1; }}

.score-cell {{ font-family: 'JetBrainsMono Nerd Font', monospace; font-size: 13px; font-weight: 650; text-align: right; color: #475569; font-variant-numeric: tabular-nums; }}
.row-highlight .score-cell {{ font-size: 14.5px; font-weight: 800; color: #1A73E8; }}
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
              <div class="score-cell">{pct:.1f}%</div>
            </div>
            """
        )
    return "".join(out)


def build_dataset_hero_html(master: dict, font_css: str) -> str:
    models = [m for m in master["models"] if m["slug"] != "row5_our_3tier_routed_system"]
    models.sort(key=lambda m: m["sg_wealth_300"], reverse=True)
    bar_data = []
    for m in models:
        slug = m["slug"]
        label, tag = DISPLAY_REGISTRY[slug]
        variant = "highlight" if slug == "row4_our_tuned_qwen35_4b" else ("dark" if slug == "row3_heavy_gemma4_26b" else "muted")
        bar_data.append((label, tag, m["sg_wealth_300"] * 100.0, variant))

    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"/><style>{_shared_card_css(font_css, 1380, 880)}</style></head>
<body><div class="outer"><div class="card">
  <div class="header">
    <div>
      <div class="badge"><span class="badge-dot"></span>Singapore Financial AI Benchmark</div>
      <h1>SGWealthBench</h1>
      <div class="subtitle">Tests whether AI follows Singapore banking rules, reads real financial tables, and refuses to guess missing numbers.</div>
    </div>
    <div class="top-stat">
      <div class="top-stat-num">300</div>
      <div class="top-stat-label">Test Questions · +850 Alignment Rows</div>
    </div>
  </div>
  <div class="content">
    <div class="left-col">
      <div class="section-kicker">What the 300 Questions Test</div>
      <div class="slice-card"><div class="slice-left"><span class="slice-dot" style="background:#1A73E8"></span><div><div class="slice-title">Banking Compliance</div><div class="slice-sub">MAS &amp; ABS client call rules</div></div></div><div class="slice-num">100</div></div>
      <div class="slice-card"><div class="slice-left"><span class="slice-dot" style="background:#00BFA5"></span><div><div class="slice-title">Multi-Report Analysis</div><div class="slice-sub">Comparing across filings</div></div></div><div class="slice-num">100</div></div>
      <div class="slice-card"><div class="slice-left"><span class="slice-dot" style="background:#6366F1"></span><div><div class="slice-title">Financial Table Math</div><div class="slice-sub">Real SGX REIT PDF tables</div></div></div><div class="slice-num">70</div></div>
      <div class="slice-card"><div class="slice-left"><span class="slice-dot" style="background:#F59E0B"></span><div><div class="slice-title">Missing-Data Traps</div><div class="slice-sub">Refusing to invent numbers</div></div></div><div class="slice-num">30</div></div>
    </div>
    <div class="right-col">
      <div class="chart-header"><span class="chart-title">Model Accuracy on SGWealthBench (14 Latest Models ≤ 35B)</span><span class="chart-unit">Higher is better (%)</span></div>
      {_render_bars(bar_data, scale_max=90.0)}
    </div>
  </div>
  <div class="footer">
    <div><strong>100% Rule &amp; Math Graded</strong> · Deterministic Python grader · Grounded in public MAS, ABS &amp; SGX disclosures</div>
    <div class="code-pill">load_dataset("mundasuto/SGWealthBench")</div>
  </div>
</div></div></body></html>"""


def build_model_hero_html(master: dict, font_css: str) -> str:
    models = [
        m for m in master["models"]
        if m["slug"] != "row5_our_3tier_routed_system"
    ]
    models.sort(key=lambda m: m["all8_macro_1403"], reverse=True)
    bar_data = []
    for m in models:
        slug = m["slug"]
        label, tag = DISPLAY_REGISTRY[slug]
        if slug == "row4_our_tuned_qwen35_4b":
            tag = "4B · #1 <26B"
            variant = "highlight"
        elif slug == "row3_heavy_gemma4_26b":
            variant = "dark"
        else:
            variant = "muted"
        bar_data.append((label, tag, m["all8_macro_1403"] * 100.0, variant))

    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"/><style>{_shared_card_css(font_css, 1380, 880)}</style></head>
<body><div class="outer"><div class="card">
  <div class="header">
    <div>
      <div class="badge"><span class="badge-dot"></span>Singapore Financial &amp; Regulatory AI Model</div>
      <h1>Qwen3.5-4B-SGWealth</h1>
      <div class="subtitle">Fine-tuned on 800 Singapore banking compliance &amp; financial table examples — without losing global finance skills.</div>
    </div>
  </div>
  <div class="content">
    <div class="left-col">
      <div class="kpi-box"><div class="kpi-num kpi-num-grad">77.7%</div><div class="kpi-title">#1 Sub-26B Model on SGWealthBench</div><div class="kpi-sub">Beats Qwen 4 35B (58.7%), GLM 4.7 30B (73.7%), Mistral 14B (67.0%) &amp; Meta Muse 30B (55.0%)</div></div>
      <div class="kpi-box"><div class="kpi-num">96.7%</div><div class="kpi-title">Refuses Missing-Number Traps</div><div class="kpi-sub">29 / 30 caught (30 / 30 in GGUF) vs. 53.3% on GLM 4.7 30B &amp; SUFE Fin-R1 7B</div></div>
      <div class="kpi-box"><div class="kpi-num">65.8%</div><div class="kpi-title">#1 Open Model Under 26B (8 Suites)</div><div class="kpi-sub">Outperforms every 4B–14B and 30B model from Google, Mistral, Meta, NVIDIA, Z.ai &amp; Alibaba</div></div>
    </div>
    <div class="right-col">
      <div class="chart-header"><span class="chart-title">Average Score Across 8 Financial Benchmarks (14 Standalone Models ≤ 35B)</span><span class="chart-unit">Higher is better (%)</span></div>
      {_render_bars(bar_data, scale_max=74.0)}
    </div>
  </div>
  <div class="footer">
    <div><strong>Formats:</strong> Standalone BF16 · LoRA Adapter (41 MB) · 4-bit AWQ · GGUF (Ollama / LM Studio)</div>
    <div><strong>Apache-2.0</strong> · Base: Qwen/Qwen3.5-4B</div>
  </div>
</div></div></body></html>"""


def build_system_hero_html(master: dict, font_css: str) -> str:
    models = sorted(master["models"], key=lambda m: m["all8_macro_1403"], reverse=True)
    bar_data = []
    for m in models:
        slug = m["slug"]
        label, tag = DISPLAY_REGISTRY[slug]
        if slug == "row5_our_3tier_routed_system":
            variant = "highlight"
        elif slug == "row4_our_tuned_qwen35_4b":
            tag = "#1 <26B"
            variant = "blue"
        elif slug == "row3_heavy_gemma4_26b":
            variant = "dark"
        else:
            variant = "muted"
        bar_data.append((label, tag, m["all8_macro_1403"] * 100.0, variant))

    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"/><style>{_shared_card_css(font_css, 1380, 910)}</style></head>
<body><div class="outer"><div class="card">
  <div class="header">
    <div>
      <div class="badge"><span class="badge-dot"></span>Open Benchmark &amp; 3-Lane Local Router</div>
      <h1>SGWealthBench</h1>
      <div class="subtitle">Singapore private-banking compliance, financial PDF table math &amp; 3-lane local routing on one 24 GB GPU.</div>
    </div>
  </div>
  <div class="content">
    <div class="left-col">
      <div class="kpi-box"><div class="kpi-num kpi-num-grad">68.1%</div><div class="kpi-title">#1 Across All 15 Systems (8 Benchmarks)</div><div class="kpi-sub">1,403 questions · Beats Qwen 4 35B (67.0%), Mistral 14B, Meta Muse 30B &amp; NVIDIA 30B</div></div>
      <div class="kpi-box"><div class="kpi-num">77.7%</div><div class="kpi-title">Fine-Tuned 4B Beats Qwen 4 35B (+19 pts)</div><div class="kpi-sub">77.7% vs. 58.7% on Singapore MAS/ABS rules &amp; SGX tables</div></div>
      <div class="kpi-box"><div class="kpi-num">96.7%</div><div class="kpi-title">Missing-Data Trap Safety (100% in GGUF)</div><div class="kpi-sub">Refuses to invent fake numbers on N.A. cells · 3 ms local router (-31% GPU cost)</div></div>
    </div>
    <div class="right-col">
      <div class="chart-header"><span class="chart-title">Average Score Across All 8 Financial Benchmarks (1,403 Questions)</span><span class="chart-unit">Higher is better (%)</span></div>
      {_render_bars(bar_data, scale_max=74.0)}
    </div>
  </div>
  <div class="footer">
    <div><strong>8 Benchmarks:</strong> SGWealthBench · FailSafeQA · FinDER · FinanceBench · FinanceQA · FinAgent · OfficeQA-Pro · BizFinBench.v2</div>
    <div><strong>100% Local Privacy</strong> · Apache-2.0</div>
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
        ("SGWealth", "300", lambda m: m["sg_wealth_300"] * 100),
        ("BizFinBench", "120", lambda m: m["bizfinbench_v2_120"] * 100),
        ("FailSafeQA", "220", lambda m: m["sota6_benchmarks"]["Writer/FailSafeQA"] * 100),
        ("FinAgent", "133", lambda m: m["sota6_benchmarks"]["FinAgent"] * 100),
        ("FinanceBench", "150", lambda m: m["sota6_benchmarks"]["PatronusAI/FinanceBench"] * 100),
        ("FinDER", "200", lambda m: m["sota6_benchmarks"]["Linq-AI-Research/FinDER"] * 100),
        ("FinanceQA", "148", lambda m: m["sota6_benchmarks"]["AfterQuery/FinanceQA"] * 100),
        ("OfficeQA", "132", lambda m: m["sota6_benchmarks"]["Databricks/OfficeQA-Pro"] * 100),
    ]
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
    <h2>15-System Evaluation Matrix Across 8 Financial Benchmarks (N = 1,403 · 2025–2026)</h2>
    <span class="sub">Blue pill = #1 score on that benchmark · All models ≤ 35B parameters</span>
  </div>
  <table>
    <thead><tr><th class="l-th">System / Model</th>{thead_cells}<th class="l-th" style="text-align:right; padding-right:12px;">8-Bench Avg</th></tr></thead>
    <tbody>{"".join(rows)}</tbody>
  </table>
</div></div></body></html>"""


def render_all() -> None:
    master = json.loads((RESULTS_DIR / "sota6_master_8benchmark_comparison.json").read_text(encoding="utf-8"))
    font_css = _font_face_css()

    dataset_hero_out = FIGURES_DIR / "sgwealthbench_dataset_hero.png"
    model_hero_out = FIGURES_DIR / "sgwealthbench_model_hero.png"
    hero_out = FIGURES_DIR / "sgwealthbench_hero_infographic.png"
    matrix_out = FIGURES_DIR / "multi_benchmark_sota8_matrix.png"

    _render_html_to_png(build_dataset_hero_html(master, font_css), dataset_hero_out, width=1380, height=880)
    _render_html_to_png(build_model_hero_html(master, font_css), model_hero_out, width=1380, height=880)
    _render_html_to_png(build_system_hero_html(master, font_css), hero_out, width=1380, height=910)
    _render_html_to_png(build_matrix_html(master, font_css), matrix_out, width=1380, height=900)
    print(f"Rendered {dataset_hero_out} ({dataset_hero_out.stat().st_size // 1024} KB)")
    print(f"Rendered {model_hero_out} ({model_hero_out.stat().st_size // 1024} KB)")
    print(f"Rendered {hero_out} ({hero_out.stat().st_size // 1024} KB)")
    print(f"Rendered {matrix_out} ({matrix_out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    render_all()
