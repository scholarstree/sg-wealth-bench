"""Inspect and download the 6 SOTA (2025-2026) external financial benchmarks.

Saves normalized evaluation slices/datasets into gitignored `data/external_cache/sota6/`
so license isolation and zero train/eval contamination remain intact.
"""

from __future__ import annotations

import csv
import io
import json
import random
import zipfile
from pathlib import Path
from typing import Any

from datasets import get_dataset_config_names, load_dataset
from huggingface_hub import HfApi, hf_hub_download

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "data" / "external_cache" / "sota6"


def inspect_repo(api: HfApi, repo_id: str) -> list[str]:
    info = api.dataset_info(repo_id)
    files = [s.rfilename for s in (info.siblings or [])]
    print(f"[HF Repo] {repo_id} | license={getattr(info, 'card_data', None) and info.card_data.get('license')} | files({len(files)}): {files[:12]}")
    return files


def fetch_all_rows_hf(repo_id: str, config: str | None = None, preferred_split: str | None = None, max_rows: int | None = None) -> tuple[list[dict[str, Any]], str]:
    ds_dict = load_dataset(repo_id, config) if config else load_dataset(repo_id)
    splits = list(ds_dict.keys())
    if preferred_split and preferred_split in splits:
        sp = preferred_split
    else:
        sp = next((s for s in ("test", "eval", "validation", "dev", "train") if s in splits), splits[0])
    ds = ds_dict[sp]
    total = len(ds)
    rows = [dict(r) for r in ds]
    if max_rows is not None and len(rows) > max_rows:
        rng = random.Random(20261226)
        idxs = sorted(rng.sample(range(len(rows)), max_rows))
        rows = [rows[i] for i in idxs]
    desc = f"{config or 'default'}:{sp} (loaded {len(rows)}/{total})"
    return rows, desc


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    api = HfApi()

    manifest: dict[str, Any] = {}

    # 1. Writer/FailSafeQA (220 rows)
    print("\n=== 1. Writer/FailSafeQA ===")
    inspect_repo(api, "Writer/FailSafeQA")
    rows, desc = fetch_all_rows_hf("Writer/FailSafeQA")
    (OUT_DIR / "failsafeqa_raw.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False, default=str) for r in rows) + "\n",
        encoding="utf-8",
    )
    manifest["failsafeqa"] = {"repo_id": "Writer/FailSafeQA", "split": desc, "rows": len(rows), "keys": list(rows[0].keys())}
    print("  Saved:", manifest["failsafeqa"])

    # 2. finagent-benchmark/finagent-benchmark (133 rows)
    print("\n=== 2. finagent-benchmark/finagent-benchmark ===")
    files = inspect_repo(api, "finagent-benchmark/finagent-benchmark")
    try:
        rows, desc = fetch_all_rows_hf("finagent-benchmark/finagent-benchmark")
    except Exception as exc:
        print("  load_dataset fallback to raw files:", exc)
        rows = []
        used = []
        for fn in files:
            if fn.endswith((".json", ".jsonl", ".parquet", ".csv")):
                lp = Path(hf_hub_download("finagent-benchmark/finagent-benchmark", fn, repo_type="dataset"))
                used.append(fn)
                if fn.endswith(".jsonl"):
                    rows.extend(json.loads(ln) for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip())
                elif fn.endswith(".json"):
                    payload = json.loads(lp.read_text(encoding="utf-8"))
                    if isinstance(payload, list):
                        rows.extend(payload)
                    elif isinstance(payload, dict):
                        for k, v in payload.items():
                            if isinstance(v, list) and v and isinstance(v[0], dict):
                                rows.extend(v)
                                break
        desc = ",".join(used)
    (OUT_DIR / "finagent_raw.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False, default=str) for r in rows) + "\n",
        encoding="utf-8",
    )
    manifest["finagent"] = {"repo_id": "finagent-benchmark/finagent-benchmark", "split": desc, "rows": len(rows), "keys": list(rows[0].keys()) if rows else []}
    print("  Saved:", manifest["finagent"])

    # 3. AfterQuery/FinanceQA (full dataset)
    print("\n=== 3. AfterQuery/FinanceQA ===")
    inspect_repo(api, "AfterQuery/FinanceQA")
    rows, desc = fetch_all_rows_hf("AfterQuery/FinanceQA")
    (OUT_DIR / "financeqa_full_raw.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False, default=str) for r in rows) + "\n",
        encoding="utf-8",
    )
    manifest["financeqa"] = {"repo_id": "AfterQuery/FinanceQA", "split": desc, "rows": len(rows), "keys": list(rows[0].keys())}
    print("  Saved:", manifest["financeqa"])

    # 4. TheFinAI FinAuditing (inspect BOTH full and -sub splits so we know exact sizes & token lengths!)
    print("\n=== 4. TheFinAI FinAuditing (FinSM / FinRE / FinMR) ===")
    finaudit_rows: list[dict[str, Any]] = []
    finaudit_stats: dict[str, Any] = {}
    for sub_repo, full_repo, task_name in [
        ("TheFinAI/en-finsm-sub", "TheFinAI/en-finsm", "FinSM"),
        ("TheFinAI/en-finre-sub", "TheFinAI/en-finre", "FinRE"),
        ("TheFinAI/en-finmr-sub", "TheFinAI/en-finmr", "FinMR"),
    ]:
        chosen_repo = None
        for candidate in (sub_repo, full_repo):
            try:
                inspect_repo(api, candidate)
                r_list, r_desc = fetch_all_rows_hf(candidate)
                lengths = [len(str(x.get("query", x.get("text", x)))) for x in r_list]
                finaudit_stats[candidate] = {
                    "rows": len(r_list),
                    "split": r_desc,
                    "keys": list(r_list[0].keys()) if r_list else [],
                    "median_chars": sorted(lengths)[len(lengths) // 2] if lengths else 0,
                    "max_chars": max(lengths) if lengths else 0,
                }
                print(f"  {candidate} stats:", finaudit_stats[candidate])
                if chosen_repo is None:
                    chosen_repo = candidate
                    for item in r_list:
                        item["_subtask"] = task_name
                        item["_repo"] = candidate
                    finaudit_rows.extend(r_list)
            except Exception as exc:
                print(f"  {candidate} error: {exc}")
    (OUT_DIR / "finauditing_raw.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False, default=str) for r in finaudit_rows) + "\n",
        encoding="utf-8",
    )
    manifest["finauditing"] = {"total_saved_rows": len(finaudit_rows), "repo_stats": finaudit_stats}

    # 5. Linq-AI-Research/FinDER (stratified 200 rows) + PatronusAI/financebench (full 150 rows)
    print("\n=== 5. Linq-AI-Research/FinDER & PatronusAI/financebench ===")
    try:
        inspect_repo(api, "Linq-AI-Research/FinDER")
        rows_finder, desc_finder = fetch_all_rows_hf("Linq-AI-Research/FinDER", max_rows=200)
        (OUT_DIR / "finder_200_raw.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False, default=str) for r in rows_finder) + "\n",
            encoding="utf-8",
        )
        manifest["finder"] = {"repo_id": "Linq-AI-Research/FinDER", "split": desc_finder, "rows": len(rows_finder), "keys": list(rows_finder[0].keys())}
        print("  Saved FinDER:", manifest["finder"])
    except Exception as exc:
        print("  FinDER error:", exc)

    try:
        inspect_repo(api, "PatronusAI/financebench")
        rows_fb, desc_fb = fetch_all_rows_hf("PatronusAI/financebench")
        (OUT_DIR / "financebench_150_raw.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False, default=str) for r in rows_fb) + "\n",
            encoding="utf-8",
        )
        manifest["financebench"] = {"repo_id": "PatronusAI/financebench", "split": desc_fb, "rows": len(rows_fb), "keys": list(rows_fb[0].keys())}
        print("  Saved FinanceBench:", manifest["financebench"])
    except Exception as exc:
        print("  FinanceBench error:", exc)

    # 6. databricks/officeqa (inspect full files & treasury bulletins zip/corpus!)
    print("\n=== 6. databricks/officeqa ===")
    try:
        oqa_files = inspect_repo(api, "databricks/officeqa")
        lp_csv = Path(hf_hub_download("databricks/officeqa", "officeqa_pro.csv", repo_type="dataset"))
        with lp_csv.open("r", encoding="utf-8", errors="replace", newline="") as h:
            oqa_rows = list(csv.DictReader(h))
        # Check if treasury_bulletins_parsed.zip or txt files exist in repo
        zip_candidates = [f for f in oqa_files if "zip" in f.lower() or "txt" in f.lower() or "parquet" in f.lower()]
        print("  OfficeQA Pro rows:", len(oqa_rows), "corpus files in repo:", zip_candidates[:10])
        needed_files = set()
        for r in oqa_rows:
            for sf in str(r.get("source_files", "")).replace(";", ",").split(","):
                sf = sf.strip()
                if sf:
                    needed_files.add(sf)
        print("  Unique treasury bulletin files referenced by OfficeQA Pro:", len(needed_files))
        corpus_map: dict[str, str] = {}
        # Check if zip archive exists in repo
        for zf_name in oqa_files:
            if zf_name.endswith(".zip"):
                print(f"  Downloading OfficeQA corpus archive {zf_name} ...")
                zp = Path(hf_hub_download("databricks/officeqa", zf_name, repo_type="dataset"))
                with zipfile.ZipFile(zp, "r") as zf:
                    names_by_base = {Path(n).name: n for n in zf.namelist()}
                    for nf in needed_files:
                        if nf in names_by_base:
                            corpus_map[nf] = zf.read(names_by_base[nf]).decode("utf-8", errors="replace")
                print(f"  Matched {len(corpus_map)}/{len(needed_files)} source files from {zf_name}")
        (OUT_DIR / "officeqa_pro_meta.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in oqa_rows) + "\n",
            encoding="utf-8",
        )
        if corpus_map:
            (OUT_DIR / "officeqa_corpus_matched.json").write_text(
                json.dumps(corpus_map, ensure_ascii=False),
                encoding="utf-8",
            )
        manifest["officeqa_pro"] = {
            "repo_id": "databricks/officeqa",
            "rows": len(oqa_rows),
            "repo_files": oqa_files,
            "needed_source_files": len(needed_files),
            "matched_corpus_files": len(corpus_map),
        }
    except Exception as exc:
        print("  OfficeQA error:", exc)

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n=== DONE! Manifest written to", OUT_DIR / "manifest.json", "===")


if __name__ == "__main__":
    main()
