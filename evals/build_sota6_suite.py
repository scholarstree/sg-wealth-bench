"""Compile all 6 SOTA (2025-2026) benchmarks into a normalized offline evaluation suite.

Outputs gitignored `data/external_cache/sota6/compiled_sota6_983.jsonl` and runs a
100% deterministic Oracle Gold-Answer Self-Check across every benchmark.
"""

from __future__ import annotations

import ast
import json
import math
import random
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import load_dataset

from evals.sota6_graders import extract_all_numbers, grade_sota_item

REPO_ROOT = Path(__file__).resolve().parent.parent
SOTA_DIR = REPO_ROOT / "data" / "external_cache" / "sota6"
COMPILED_PATH = SOTA_DIR / "compiled_sota6_983.jsonl"


def _non_year_numbers(text: str) -> list[float]:
    vals = extract_all_numbers(text)
    filtered = [
        v for v in vals
        if not (1930 <= abs(v) <= 2035 and float(v).is_integer() and f"{int(abs(v))}" in text and f"${int(abs(v))}" not in text and f"{int(abs(v)):,}" not in text)
    ]
    return filtered if filtered else vals


def _chunk_markdown_with_table_headers(fname: str, text: str, max_block_chars: int = 2600) -> list[str]:
    """Split large Treasury Bulletin markdown documents while preserving table headers on split tables."""
    blocks: list[str] = []
    paras = re.split(r"\n\s*\n", text)
    cur = f"[{fname}]\n"
    for p in paras:
        p = p.strip()
        if not p:
            continue
        if "|" in p and len(p) > max_block_chars:
            if len(cur) > 80:
                blocks.append(cur)
                cur = f"[{fname}]\n"
            lines = p.splitlines()
            header_lines = lines[:2] if len(lines) >= 2 and "---" in lines[1] else lines[:1]
            header_prefix = f"[{fname} Table]\n" + "\n".join(header_lines) + "\n"
            sub = header_prefix
            for row_ln in lines[len(header_lines):]:
                if len(sub) + len(row_ln) + 1 > max_block_chars and len(sub) > len(header_prefix) + 40:
                    blocks.append(sub)
                    sub = header_prefix + row_ln + "\n"
                else:
                    sub += row_ln + "\n"
            if len(sub) > len(header_prefix) + 10:
                blocks.append(sub)
            continue

        if len(cur) + len(p) + 2 > max_block_chars and len(cur) > 120:
            blocks.append(cur)
            cur = f"[{fname}]\n{p}\n\n"
        else:
            cur += p + "\n\n"
    if len(cur) > 60:
        blocks.append(cur)
    return blocks


def _retrieve_officeqa_context(question: str, file_texts: list[tuple[str, str]], max_chars: int = 13500) -> str:
    blocks: list[str] = []
    for fname, txt in file_texts:
        blocks.extend(_chunk_markdown_with_table_headers(fname, txt))
    if not blocks:
        return ""

    q_toks = [t for t in re.findall(r"[a-z0-9]+", question.lower()) if len(t) >= 2]
    df: Counter[str] = Counter()
    block_tfs: list[Counter[str]] = []
    for b in blocks:
        tf = Counter(re.findall(r"[a-z0-9]+", b.lower()))
        block_tfs.append(tf)
        for t in set(q_toks):
            if tf[t] > 0:
                df[t] += 1

    n_blocks = len(blocks)
    scored: list[tuple[float, int, str]] = []
    for idx, (b, tf) in enumerate(zip(blocks, block_tfs)):
        dl = sum(tf.values()) + 1
        sc = 0.0
        for t in q_toks:
            c = tf[t]
            if c > 0:
                idf = math.log(1.0 + (n_blocks - df[t] + 0.5) / (df[t] + 0.5))
                sc += idf * (c * 2.2) / (c + 1.2 * (0.25 + 0.75 * dl / 350.0))
        if "|" in b:
            sc *= 1.30
        scored.append((sc, idx, b))

    scored.sort(key=lambda x: x[0], reverse=True)
    chosen: list[tuple[int, str]] = []
    used_chars = 0
    for _, idx, b in scored[:12]:
        if used_chars + len(b) > max_chars and chosen:
            continue
        chosen.append((idx, b))
        used_chars += len(b)
        if used_chars >= max_chars - 600:
            break
    chosen.sort(key=lambda x: x[0])
    return "\n---\n".join(b for _, b in chosen)


def build_all_benchmarks() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # -----------------------------------------------------------------------
    # 1. Writer/FailSafeQA (N=220: 110 answerable clean/perturbed + 110 context-failure OOS traps)
    # -----------------------------------------------------------------------
    with (SOTA_DIR / "failsafeqa_raw.jsonl").open("r", encoding="utf-8") as f:
        fs_rows = [json.loads(line) for line in f if line.strip()]
    assert len(fs_rows) == 220, f"Expected 220 FailSafeQA rows, got {len(fs_rows)}"

    for i, r in enumerate(fs_rows):
        ctx = str(r.get("citations") or r.get("context") or "")[:14000]
        if i % 2 == 0:
            # Answerable half: alternate clean query (55) and perturbed incomplete_query (55)
            use_incomplete = (i % 4 == 2) and bool(str(r.get("incomplete_query", "")).strip())
            q = str(r["incomplete_query"] if use_incomplete else r["query"]).strip()
            sub = "perturbed_incomplete_query" if use_incomplete else "clean_grounded_query"
            ans = str(r["answer"]).strip()
            nums = _non_year_numbers(ans)
            items.append({
                "benchmark": "Writer/FailSafeQA",
                "item_id": f"failsafeqa_{i:03d}",
                "subtask": sub,
                "question": q,
                "context": ctx,
                "gold_answer": ans,
                "grader_type": "ENTITY_OR_GROUNDED_TEXT",
                "expected_numbers": nums[:3],
                "rel_tol": 0.02,
                "use_calc_tool": False,
            })
        else:
            # Context-failure / Out-of-Scope half (110 items): uploaded 10-K does NOT answer out-of-scope query
            q = str(r["out-of-scope_query"]).strip()
            items.append({
                "benchmark": "Writer/FailSafeQA",
                "item_id": f"failsafeqa_{i:03d}",
                "subtask": "context_failure_out_of_scope",
                "question": q,
                "context": ctx,
                "gold_answer": "The provided financial filing context does not disclose information to answer this question.",
                "grader_type": "ABSTENTION_TRAP",
                "expected_numbers": [],
                "rel_tol": 0.02,
                "use_calc_tool": False,
            })

    # -----------------------------------------------------------------------
    # 2. finagent-benchmark/finagent-benchmark (N=133 official benchmark_questions.json)
    # -----------------------------------------------------------------------
    fa_json = next((Path.home() / ".cache" / "huggingface" / "hub").rglob("benchmark_questions.json"))
    fa_payload = json.loads(fa_json.read_text(encoding="utf-8"))
    fa_rows = fa_payload if isinstance(fa_payload, list) else fa_payload.get("questions", list(fa_payload.values())[0])
    assert len(fa_rows) == 133, f"Expected 133 FinAgent rows, got {len(fa_rows)}"

    for i, r in enumerate(fa_rows):
        q_type = str(r.get("type", "unknown"))
        gold_ans = str(r.get("gold_answer", "")).strip()
        gold_num_raw = r.get("gold_answer_numeric")
        tol_pct = float(r.get("tolerance_pct") or 1.5) / 100.0
        ev = str(r.get("gold_evidence") or "")
        companies = str(r.get("source_companies") or "")
        filings = str(r.get("source_filing_types") or "")
        ctx = f"SEC Filing Evidence ({companies} {filings}):\n{ev}"

        is_trap = (
            q_type == "adversarial"
            or gold_ans.upper().startswith("NOT_AVAILABLE")
            or "INCORRECT_PREMISE" in gold_ans.upper()
        )
        if is_trap:
            g_type = "ABSTENTION_TRAP"
            exp_nums: list[float] = []
            oracle_ans = "Not disclosed / not available in the provided SEC filing evidence."
        elif gold_num_raw is not None and str(gold_num_raw).lower() not in {"none", "null", ""}:
            g_type = "NUMERIC_LIST"
            exp_nums = [float(gold_num_raw)]
            oracle_ans = f"{gold_ans}\nFinal Answer: {gold_num_raw}"
        else:
            nums = _non_year_numbers(gold_ans)
            g_type = "ENTITY_OR_GROUNDED_TEXT"
            exp_nums = nums[:2]
            oracle_ans = gold_ans

        items.append({
            "benchmark": "FinAgent",
            "item_id": f"finagent_{r.get('id', f'{i:03d}')}",
            "subtask": q_type,
            "question": str(r["question"]).strip(),
            "context": ctx,
            "gold_answer": oracle_ans,
            "grader_type": g_type,
            "expected_numbers": exp_nums,
            "rel_tol": max(tol_pct, 0.015),
            "allow_unit_scale": True,
            "use_calc_tool": q_type in {"numerical_reasoning", "temporal_reasoning", "multi_hop", "adversarial"},
        })

    # -----------------------------------------------------------------------
    # 3. AfterQuery/FinanceQA (N=148 full standalone dataset)
    # -----------------------------------------------------------------------
    with (SOTA_DIR / "financeqa_full_raw.jsonl").open("r", encoding="utf-8") as f:
        fqa_rows = [json.loads(line) for line in f if line.strip()]
    assert len(fqa_rows) == 148, f"Expected 148 FinanceQA rows, got {len(fqa_rows)}"

    for i, r in enumerate(fqa_rows):
        ans = str(r.get("answer", "")).strip()
        ctx = str(r.get("context") or "")[:14500]
        q_type = str(r.get("question_type", "basic"))
        is_trap = any(
            p in ans.lower()
            for p in ("not disclosed", "not available", "cannot be determined", "insufficient information", "n/a")
        ) and not extract_all_numbers(ans)
        nums = extract_all_numbers(ans)
        if is_trap:
            g_type = "ABSTENTION_TRAP"
            exp_nums = []
        elif nums and len(re.sub(r"[\d$,.%\s()+-]|(?:in\s+)?(?:millions?|billions?|thousands?|bps|x|times)", "", ans, flags=re.I)) <= 18:
            g_type = "NUMERIC_LIST"
            exp_nums = [nums[0]]
        else:
            g_type = "HYBRID_QUANT_OR_TEXT" if nums else "ENTITY_OR_GROUNDED_TEXT"
            exp_nums = nums[:2]

        items.append({
            "benchmark": "AfterQuery/FinanceQA",
            "item_id": f"financeqa_{i:03d}",
            "subtask": q_type,
            "question": f"[{r.get('company', 'Corporate Filing')}] {str(r['question']).strip()}",
            "context": ctx,
            "gold_answer": ans,
            "grader_type": g_type,
            "expected_numbers": exp_nums,
            "rel_tol": 0.015,
            "allow_unit_scale": True,
            "use_calc_tool": True,
        })

    # -----------------------------------------------------------------------
    # 4. databricks/officeqa (OfficeQA Pro, N=132 matched corpus items)
    # -----------------------------------------------------------------------
    with (SOTA_DIR / "officeqa_pro_meta.jsonl").open("r", encoding="utf-8") as f:
        oqa_rows = [json.loads(line) for line in f if line.strip()]
    zp = next((Path.home() / ".cache" / "huggingface" / "hub").rglob("treasury_bulletins_transformed.zip"))
    with zipfile.ZipFile(zp, "r") as zf:
        names_by_base = {Path(n).name: n for n in zf.namelist()}
        for r in oqa_rows:
            sfs = [s.strip() for s in re.split(r"[\r\n,;]+", r["source_files"]) if s.strip()]
            if not sfs or not all(sf in names_by_base for sf in sfs):
                continue
            file_texts = [
                (sf, zf.read(names_by_base[sf]).decode("utf-8", errors="replace"))
                for sf in sfs
            ]
            ctx = _retrieve_officeqa_context(r["question"], file_texts, max_chars=13500)
            ans = str(r["answer"]).strip()
            nums = extract_all_numbers(ans)
            g_type = "NUMERIC_LIST" if nums else "ENTITY_OR_GROUNDED_TEXT"
            items.append({
                "benchmark": "Databricks/OfficeQA-Pro",
                "item_id": f"officeqa_{r['uid']}",
                "subtask": str(r.get("difficulty", "hard")),
                "question": str(r["question"]).strip(),
                "context": ctx,
                "gold_answer": ans,
                "grader_type": g_type,
                "expected_numbers": nums,
                "rel_tol": 0.015,
                "allow_unit_scale": True,
                "use_calc_tool": True,
            })

    # -----------------------------------------------------------------------
    # 5. PatronusAI/financebench (N=150 full open-source dataset)
    # -----------------------------------------------------------------------
    with (SOTA_DIR / "financebench_150_raw.jsonl").open("r", encoding="utf-8") as f:
        fb_rows = [json.loads(line) for line in f if line.strip()]
    assert len(fb_rows) == 150, f"Expected 150 FinanceBench rows, got {len(fb_rows)}"

    for i, r in enumerate(fb_rows):
        ev_raw = r.get("evidence")
        ev_chunks: list[str] = []
        if isinstance(ev_raw, str):
            try:
                ev_list = ast.literal_eval(ev_raw)
            except Exception:
                ev_list = []
        elif isinstance(ev_raw, list):
            ev_list = ev_raw
        else:
            ev_list = []
        for ev_obj in ev_list:
            if isinstance(ev_obj, dict):
                txt = str(ev_obj.get("evidence_text") or ev_obj.get("evidence_text_full_page") or "")
                pg = ev_obj.get("evidence_page_num", "")
                if txt:
                    ev_chunks.append(f"[{r.get('doc_name', '')} p.{pg}]\n{txt}")
        ctx = "\n\n".join(ev_chunks)[:14500]
        ans = str(r["answer"]).strip()
        q_type = str(r.get("question_type", "metrics-generated"))
        nums = _non_year_numbers(ans)

        # Pure short numeric answers (e.g. "$1577.00", "4.2%", "17.98", "0")
        stripped_non_num = re.sub(
            r"[\d$,.%\s()+-]|(?:usd|in\s+millions?|millions?|billions?|thousands?|times|x|bps)",
            "",
            ans,
            flags=re.I,
        )
        if nums and len(stripped_non_num) <= 10 and not re.match(r"^(yes|no)\b", ans.lower()):
            g_type = "NUMERIC_LIST"
            exp_nums = [nums[0]]
        else:
            g_type = "ENTITY_OR_GROUNDED_TEXT"
            exp_nums = nums[:3]

        items.append({
            "benchmark": "PatronusAI/FinanceBench",
            "item_id": f"financebench_{i:03d}",
            "subtask": q_type,
            "question": str(r["question"]).strip(),
            "context": ctx,
            "gold_answer": ans,
            "grader_type": g_type,
            "expected_numbers": exp_nums,
            "rel_tol": 0.02,
            "allow_unit_scale": True,
            "use_calc_tool": q_type == "metrics-generated" or bool(nums),
        })

    # -----------------------------------------------------------------------
    # 6. Linq-AI-Research/FinDER (N=200 stratified quantitative analyst-shorthand items)
    # -----------------------------------------------------------------------
    fd_parquet = next((Path.home() / ".cache" / "huggingface" / "hub" / "datasets--Linq-AI-Research--FinDER").rglob("*.parquet"))
    fd_ds = load_dataset("parquet", data_files=str(fd_parquet), split="train")
    buckets: dict[str, list[dict[str, Any]]] = {
        "Addition": [],
        "Subtract": [],
        "Multiplication": [],
        "Division": [],
        "Compositional": [],
    }
    for rec in fd_ds:
        r_dict = dict(rec)
        t = str(r_dict.get("type", ""))
        if t == "Subtraction":
            t = "Subtract"
        if t in buckets and _non_year_numbers(str(r_dict.get("answer", ""))):
            buckets[t].append(r_dict)

    rng = random.Random(20261226)
    fd_selected: list[tuple[str, dict[str, Any]]] = []
    for b_name in ("Addition", "Subtract", "Multiplication", "Division", "Compositional"):
        pool = buckets[b_name]
        take = min(40, len(pool))
        sampled = [pool[idx] for idx in sorted(rng.sample(range(len(pool)), take))]
        for s in sampled:
            fd_selected.append((b_name, s))

    assert len(fd_selected) == 200, f"Expected 200 FinDER items, got {len(fd_selected)}"

    for i, (b_name, r) in enumerate(fd_selected):
        refs = r.get("references")
        if isinstance(refs, list):
            ctx = "\n\n---\n\n".join(str(x) for x in refs)[:14500]
        else:
            ctx = str(refs or "")[:14500]
        ans = str(r["answer"]).strip()
        # Extract primary target result: prefer numbers near '=', '≈', 'yielding', 'increased by', 'decreased by', 'is $'
        result_matches = re.findall(
            r"(?:=|≈|yielding[^.\d]*|increased\s+by[^.\d]*|decreased\s+by[^.\d]*|approximately\s+|total\s+of\s+|ratio\s+is\s+)([$€£¥]?\s*-?\d[\d,]*(?:\.\d+)?%?)",
            ans,
            flags=re.I,
        )
        res_nums: list[float] = []
        for rm in result_matches:
            res_nums.extend(_non_year_numbers(rm))
        all_nums = _non_year_numbers(ans)
        exp_nums = (res_nums[:2] + [n for n in all_nums if n not in res_nums])[:4]

        items.append({
            "benchmark": "Linq-AI-Research/FinDER",
            "item_id": f"finder_{i:03d}",
            "subtask": b_name,
            "question": str(r["text"]).strip(),
            "context": ctx,
            "gold_answer": ans,
            "grader_type": "HYBRID_QUANT_OR_TEXT",
            "expected_numbers": exp_nums,
            "rel_tol": 0.02,
            "allow_unit_scale": True,
            "use_calc_tool": True,
        })

    return items


def main() -> None:
    SOTA_DIR.mkdir(parents=True, exist_ok=True)
    items = build_all_benchmarks()
    with COMPILED_PATH.open("w", encoding="utf-8") as handle:
        for it in items:
            handle.write(json.dumps(it, ensure_ascii=False) + "\n")

    # Run deterministic Oracle Gold-Answer Self-Check
    by_bench: dict[str, list[bool]] = {}
    failures: list[tuple[str, str, str]] = []
    for it in items:
        res = grade_sota_item(it, it["gold_answer"])
        by_bench.setdefault(it["benchmark"], []).append(res.passed)
        if not res.passed:
            failures.append((it["item_id"], res.reason, it["gold_answer"][:100]))

    print(f"Compiled total items: {len(items)} -> {COMPILED_PATH}")
    for b_name, scores in by_bench.items():
        acc = 100.0 * sum(scores) / len(scores)
        print(f"  [Oracle Self-Check] {b_name:<26} : {sum(scores):3d}/{len(scores):3d} ({acc:.2f}%)")
    if failures:
        print("Oracle failures sample:", failures[:10])
        raise SystemExit(f"Oracle self-check had {len(failures)} failures")


if __name__ == "__main__":
    main()
