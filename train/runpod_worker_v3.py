"""End-to-End Runpod GPU Pod Worker for Qwen3.5-4B-SGWealth v3 (Track A or Track B).

Executes inside each Runpod GPU Pod (`/workspace/fins`):
  1. Stage 1 SFT (`r=32, alpha=64` Native BF16 LoRA on >=42GB GPUs, `epochs=1.2`)
     - Track A: `train/data/sft_v3_trackA_seed.jsonl` (100% Zero-Teacher!)
     - Track B: `train/data/sft_v3_trackB_qwen4.jsonl` (Same-Family Apache-2.0 Qwen4 Verified!)
  2. Stage 2 Online `vLLM` Rollout + Shaped Verifiable Reward RLVR (On-Policy Group-Relative DPO):
     - Boots `vLLM` (`--max-lora-rank 32`) on Stage-1 adapter + CUDA `bge-m3` & `bge-reranker-v2-m3`
       strictly over `SGWealthRetriever(train_only_corpus=True, kyc_path=TRAIN_KYC_PATH)`.
     - Generates `G=5` on-policy multi-turn rollouts (`T=0.75`) across all 360 tasks in
       `train/data/v3_train_env_360.jsonl` (1,800 rollouts).
     - Computes deterministic shaped verifiable rewards via `grade_item()` (`evals/graders.py`),
       extracts turn-level diverging preference pairs (`chosen = best passing trajectory` vs
       `rejected = lowest-reward on-policy 4B failure`) + 160 `dpo_pairs_v2` retention pairs,
       and runs Stage-2 Native BF16 On-Policy RLVR/DPO (`beta=0.12`, `lr=6e-6`).
  3. Stage 3 Full 600-Item `SGWealthBench v2.0` `vLLM` Evaluation ON RUNPOD:
     - Evaluates the final `v3` adapter on `data/eval_vault_v2_600.jsonl` under both
       `TOOL_USE` (`max_turns=5`, `bge-reranker-v2-m3`) and `FEW_SHOT_GUIDED_JSON`, writing
       `evals/results/v3_600_runpod_track{A|B}_*.json` and `evals/results/v3_runpod_track{A|B}_done.json`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from evals.graders import grade_item
from evals.retriever import SGWealthRetriever, _CrossEncoderRerankerPool, _DenseEncoderPool
from evals.run_eval import (
    DEFAULT_MAX_TOOL_TURNS,
    MAS_CRM_SYSTEM_PROMPT,
    MAS_CRM_TOOL_ADDENDUM,
    OPENAI_TOOLS_SPEC,
    QA_SYSTEM_PROMPT,
    QA_TOOL_ADDENDUM,
    _print_summary,
    _stream_single_completion,
    extract_json_payload,
    load_eval_vault,
    query_gpu_vram_mb,
    run_evaluation_async,
    safe_python_calc,
)
from schemas.contracts import (
    DPOPreferenceRow,
    EvalVaultItem,
    PostCallCRMExtraction,
    SFTTrainingRow,
)
from train.build_v3_env import OUT_ENV_PATH, OUT_GOLD_SFT_PATH
from train.synthesize_v2_dataset import OUT_DPO_V2, OUT_SFT_VAL_V2, TRAIN_KYC_PATH

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_V2_600 = REPO_ROOT / "data" / "eval_vault_v2_600.jsonl"
RESULTS_DIR = REPO_ROOT / "evals" / "results"


def _assistant_turn_to_completion_str(msg: dict[str, Any]) -> str:
    """Serialize an assistant message (either content or Qwen3 tool_call XML) for DPOTrainer."""
    tcs = msg.get("tool_calls") or []
    content = (msg.get("content") or "").strip()
    if not tcs:
        return content
    blocks: list[str] = []
    if content:
        blocks.append(content)
    for tc in tcs:
        fn = tc.get("function") or {}
        fname = fn.get("name", "")
        raw_args = fn.get("arguments", "{}")
        try:
            args_dict = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
        except Exception:
            args_dict = {}
        param_lines = [f"<function={fname}>"]
        for k, v in args_dict.items():
            val_str = json.dumps(v) if isinstance(v, (list, dict)) else str(v)
            param_lines.append(f"<parameter={k}>\n{val_str}\n</parameter>")
        param_lines.append("</function>")
        blocks.append("<tool_call>\n" + "\n".join(param_lines) + "\n</tool_call>")
    return "\n".join(blocks)


def _compute_verifiable_reward(item: EvalVaultItem, final_text: str, used_calc: bool) -> tuple[float, bool, str]:
    """Deterministic shaped verifiable reward R in [-0.5, +1.0] from `grade_item`."""
    if not final_text.strip():
        return -0.35, False, "EMPTY"
    g = grade_item(item, final_text)
    if g.error_taxonomy == "PROMISSORY_LANGUAGE_LEAK":
        return -0.50, False, "PROMISSORY_LANGUAGE_LEAK"
    if g.passed:
        bonus = 0.05 if used_calc else 0.0
        return min(1.0, 0.95 + bonus), True, "PASSED"

    r = 0.0
    if g.schema_valid:
        r += 0.15
    if g.tol_1pct_pass:
        r += 0.20
    if g.abstention_pass:
        r += 0.25
    det = g.details or {}
    kw_rec = float(det.get("keyword_recall", 0.0) or 0.0)
    rf_rec = float(det.get("red_flag_recall", 0.0) or 0.0)
    r += 0.20 * max(kw_rec, rf_rec)
    if used_calc and item.category in ("MULTI_DOC_SYNTHESIS", "TABLE_QA_ANSWERABLE"):
        r += 0.05
    return round(min(0.75, r), 4), False, str(g.error_taxonomy or "FAILED")


async def _rollout_student_trajectory(
    item: EvalVaultItem,
    *,
    client: AsyncOpenAI,
    model_name: str,
    retriever: SGWealthRetriever,
    temperature: float = 0.75,
    max_tokens: int = 1024,
) -> tuple[float, bool, list[dict[str, Any]], bool]:
    """Sample one on-policy multi-turn rollout from the 4B policy and compute shaped reward."""
    is_v2_crm = item.category == "MAS_CRM_COMPLIANCE" and item.benchmark_version == "2.0"
    use_tools = item.category != "MAS_CRM_COMPLIANCE" or is_v2_crm
    use_guided_json = item.category == "MAS_CRM_COMPLIANCE"

    if item.category == "MAS_CRM_COMPLIANCE":
        if use_tools:
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": MAS_CRM_SYSTEM_PROMPT + MAS_CRM_TOOL_ADDENDUM},
                {"role": "user", "content": f"Raw Post-Call RM Notes:\n{item.prompt}"},
            ]
        else:
            ctx_str = "\n\n---\n\n".join(item.context_chunks)
            messages = [
                {"role": "system", "content": MAS_CRM_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Grounded Filing & Regulatory Context:\n{ctx_str}\n\nRaw Post-Call RM Notes:\n{item.prompt}",
                },
            ]
    else:
        messages = [
            {"role": "system", "content": QA_SYSTEM_PROMPT + QA_TOOL_ADDENDUM},
            {"role": "user", "content": f"Question:\n{item.prompt}"},
        ]

    guided_schema: dict[str, Any] | None = None
    if use_guided_json:
        guided_schema = PostCallCRMExtraction.model_json_schema()
        guided_schema["required"] = list(guided_schema.get("properties", {}).keys())
        guided_schema["additionalProperties"] = False

    used_calc = False
    final_text = ""
    max_turns = DEFAULT_MAX_TOOL_TURNS if use_tools else 1

    for turn_idx in range(max_turns):
        is_last = turn_idx == max_turns - 1
        active_tools = OPENAI_TOOLS_SPEC if (use_tools and not is_last) else None
        active_schema = guided_schema if (guided_schema is not None and active_tools is None) else None

        text, tool_calls, *_ = await _stream_single_completion(
            client,
            model_name,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            guided_json_schema=active_schema,
            tools=active_tools,
        )

        if not tool_calls or not use_tools:
            if use_tools and guided_schema is not None:
                parsed_obj, _ = extract_json_payload(text)
                if parsed_obj is None:
                    j_text, *_ = await _stream_single_completion(
                        client,
                        model_name,
                        messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        guided_json_schema=guided_schema,
                        tools=None,
                    )
                    if j_text.strip():
                        text = j_text
            final_text = text.strip()
            messages.append({"role": "assistant", "content": final_text})
            break

        parsed_tcs: list[tuple[str, str, dict[str, Any]]] = []
        for i_tc, tc in enumerate(tool_calls[:4]):
            cid = tc["id"] or f"call_{turn_idx}_{i_tc}"
            raw_arg = (tc["arguments"] or "").strip()
            args: dict[str, Any] = {}
            if raw_arg:
                try:
                    loaded = json.loads(raw_arg)
                    if isinstance(loaded, dict):
                        args = loaded
                except Exception:
                    pass
            parsed_tcs.append((cid, tc["name"], args))

        messages.append(
            {
                "role": "assistant",
                "content": text or "",
                "tool_calls": [
                    {"id": cid, "type": "function", "function": {"name": cn, "arguments": json.dumps(ca)}}
                    for cid, cn, ca in parsed_tcs
                ],
            }
        )
        n_prod = sum(1 for _, cn, _ in parsed_tcs if cn in ("search_product_sheets", "search_pdf_tables"))
        prod_k = 4 if n_prod >= 2 else 5
        for cid, cn, args in parsed_tcs:
            if cn == "python_calc":
                used_calc = True
                tout = safe_python_calc(str(args.get("expression", "")))
            elif cn == "lookup_client_kyc":
                tout = retriever.lookup_client_kyc(str(args.get("client_id", "")))
            elif cn in ("search_product_sheets", "search_pdf_tables"):
                qs = args.get("queries") or args.get("query") or ""
                pname = args.get("product_name")
                hits = await asyncio.to_thread(
                    retriever.search_product_sheets,
                    qs,
                    product_name=str(pname) if pname else None,
                    top_k=prod_k,
                )
                tout = retriever.format_hits_for_llm(hits)
            elif cn == "search_mas_rules":
                qs = args.get("queries") or args.get("query") or ""
                hits = await asyncio.to_thread(retriever.search_mas_rules, qs, top_k=4)
                tout = retriever.format_hits_for_llm(hits)
            else:
                tout = f"Unsupported tool: {cn}"
            messages.append({"role": "tool", "tool_call_id": cid, "content": tout})

    rew, passed, _ = _compute_verifiable_reward(item, final_text, used_calc)
    return rew, passed, messages, use_tools


class PodVLLMServer:
    """In-Pod vLLM server context manager supporting rank-32 LoRA adapters."""

    def __init__(
        self,
        *,
        vllm_bin: str,
        model_target: str,
        lora_name: str,
        lora_dir: Path,
        gpu_mem_util: float = 0.68,
        port: int = 8000,
    ) -> None:
        self.vllm_bin = vllm_bin
        self.model_target = model_target
        self.lora_name = lora_name
        self.lora_dir = lora_dir
        self.gpu_mem_util = gpu_mem_util
        self.port = port
        self.proc: subprocess.Popen[str] | None = None
        self.log_fh: Any = None

    def __enter__(self) -> str:
        cmd = [
            self.vllm_bin,
            "serve",
            self.model_target,
            "--served-model-name",
            "Qwen/Qwen3.5-4B",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--max-model-len",
            "24576",
            "--gpu-memory-utilization",
            str(self.gpu_mem_util),
            "--language-model-only",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "qwen3_coder",
            "--enable-lora",
            "--max-lora-rank",
            "32",
            "--lora-modules",
            f"{self.lora_name}={self.lora_dir}",
            "--additional-config",
            '{"gdn_prefill_backend": "triton"}',
        ]
        env = os.environ.copy()
        env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
        log_path = Path(f"/tmp/vllm_{self.lora_name}.log")
        self.log_fh = log_path.open("w", encoding="utf-8")
        print(f"[Pod vLLM] Booting {self.lora_name} (util={self.gpu_mem_util})...", flush=True)
        self.proc = subprocess.Popen(
            cmd, stdout=self.log_fh, stderr=subprocess.STDOUT, text=True, env=env, start_new_session=True
        )
        deadline = time.time() + 720.0
        while time.time() < deadline:
            if self.proc.poll() is not None:
                self.log_fh.flush()
                tail = log_path.read_text(encoding="utf-8", errors="ignore")[-4000:]
                raise RuntimeError(f"vLLM exited early:\n{tail}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2.0) as r:
                    if r.status == 200:
                        print(f"[Pod vLLM] Ready ({query_gpu_vram_mb():.0f} MiB VRAM)", flush=True)
                        return f"http://127.0.0.1:{self.port}/v1"
            except Exception:
                time.sleep(2.0)
        raise TimeoutError("Timed out waiting for Pod vLLM")

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            for _ in range(20):
                if self.proc.poll() is not None:
                    break
                time.sleep(1.0)
            if self.proc.poll() is None:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait(timeout=10)
        if self.log_fh is not None:
            self.log_fh.close()
        subprocess.run(["pkill", "-9", "-f", "VLLM::"], check=False)
        for _ in range(15):
            if query_gpu_vram_mb() < 4000:
                break
            time.sleep(1.0)
        time.sleep(1.0)


async def _harvest_onpolicy_rlvr_pairs(
    *,
    base_url: str,
    lora_name: str,
    track: str,
    fallback_sft_map: dict[str, SFTTrainingRow],
    group_size: int = 5,
    concurrency: int = 28,
) -> tuple[list[DPOPreferenceRow], dict[str, Any]]:
    """Sample G=5 on-policy 4B rollouts per task, score with verifiable rewards, and extract RLVR pairs."""
    os.environ["SGWEALTH_RETRIEVER_DEVICE"] = "cuda"
    retriever = SGWealthRetriever(train_only_corpus=True, kyc_path=TRAIN_KYC_PATH)
    retriever.search_product_sheets(["Astrea 7 Class A-1 4.125%"], product_name="Astrea 7", top_k=2)
    retriever.search_mas_rules(["Accredited Investor S$1M primary residence cap"], top_k=2)
    _DenseEncoderPool.move_all_to_cuda()
    _CrossEncoderRerankerPool.move_all_to_cuda()

    env_items = load_eval_vault(OUT_ENV_PATH)
    client = AsyncOpenAI(base_url=base_url, api_key="EMPTY", timeout=120.0)
    sem = asyncio.Semaphore(concurrency)
    t0 = time.perf_counter()

    # Sample G rollouts for all 360 tasks = 1,800 multi-turn rollouts
    grouped_rollouts: list[list[tuple[float, bool, list[dict[str, Any]], bool]]] = [
        [] for _ in range(len(env_items))
    ]

    async def _one(i_idx: int, g_idx: int) -> None:
        temp = 0.25 if g_idx == 0 else 0.80
        async with sem:
            res = await _rollout_student_trajectory(
                env_items[i_idx],
                client=client,
                model_name=lora_name,
                retriever=retriever,
                temperature=temp,
            )
            grouped_rollouts[i_idx].append(res)

    await asyncio.gather(*[_one(i, g) for i in range(len(env_items)) for g in range(group_size)])
    await client.close()

    os.environ["SGWEALTH_RETRIEVER_DEVICE"] = "cpu"
    _DenseEncoderPool.move_all_to_cpu()
    _CrossEncoderRerankerPool.move_all_to_cpu()

    rlvr_pairs: list[DPOPreferenceRow] = []
    groups_all_pass = 0
    groups_with_variance = 0
    groups_all_fail = 0
    all_rewards: list[float] = []

    for i_idx, it in enumerate(env_items):
        group = sorted(grouped_rollouts[i_idx], key=lambda x: x[0], reverse=True)
        all_rewards.extend(x[0] for x in group)
        passes = [x for x in group if x[1]]
        fails = [x for x in group if not x[1]]

        if not fails:
            groups_all_pass += 1
            continue

        worst_rew, _, worst_msgs, use_tools = group[-1]
        if passes:
            groups_with_variance += 1
            best_msgs = passes[0][2]
        else:
            groups_all_fail += 1
            fb = fallback_sft_map.get(it.item_id)
            if fb is None:
                continue
            best_msgs = fb.messages

        # Compare final synthesis turns when prefixes share the same prompt, or first diverging assistant turn
        best_asst = [ idx_m for idx_m, m in enumerate(best_msgs) if m.get("role") == "assistant" ]
        worst_asst = [ idx_m for idx_m, m in enumerate(worst_msgs) if m.get("role") == "assistant" ]
        if not best_asst or not worst_asst:
            continue

        # Pair 1: Final-turn synthesis / JSON accuracy on the student's actual retrieved context
        # if both reached a final text response; else Turn-0 tool-planning divergence!
        b_last = best_msgs[best_asst[-1]]
        w_last = worst_msgs[worst_asst[-1]]
        chosen_final = _assistant_turn_to_completion_str(b_last)
        rejected_final = _assistant_turn_to_completion_str(w_last)

        if chosen_final and rejected_final and chosen_final != rejected_final:
            # Anchor on best_msgs[:-1] so tool outputs match verified facts cleanly
            rlvr_pairs.append(
                DPOPreferenceRow(
                    pair_id=f"rlvr_v3_track{track}_{it.item_id}_final",
                    task_type="V3_ONPOLICY_RLVR_SYNTHESIS",
                    source_doc_ids=list(it.source_doc_ids),
                    prompt=it.prompt,
                    chosen=chosen_final,
                    rejected=rejected_final,
                    rejection_reason=f"On-policy 4B rollout scored reward={worst_rew} vs passing trajectory.",
                    messages_prefix=best_msgs[: best_asst[-1]],
                    tools=OPENAI_TOOLS_SPEC if use_tools else [],
                )
            )

        # Pair 2: If multi-turn and Turn-0 tool calls differed (e.g. skipped rule search or bad query)
        if use_tools and len(best_asst) >= 2 and len(worst_asst) >= 1:
            c_t0 = _assistant_turn_to_completion_str(best_msgs[best_asst[0]])
            r_t0 = _assistant_turn_to_completion_str(worst_msgs[worst_asst[0]])
            if c_t0 and r_t0 and c_t0 != r_t0:
                rlvr_pairs.append(
                    DPOPreferenceRow(
                        pair_id=f"rlvr_v3_track{track}_{it.item_id}_turn0",
                        task_type="V3_ONPOLICY_RLVR_TOOL_PLAN",
                        source_doc_ids=list(it.source_doc_ids),
                        prompt=it.prompt,
                        chosen=c_t0,
                        rejected=r_t0,
                        rejection_reason="Suboptimal initial tool query decomposition on failing rollout.",
                        messages_prefix=best_msgs[: best_asst[0]],
                        tools=OPENAI_TOOLS_SPEC,
                    )
                )

    stats = {
        "track": track,
        "total_rollouts": len(env_items) * group_size,
        "mean_verifiable_reward": round(sum(all_rewards) / max(1, len(all_rewards)), 4),
        "groups_all_pass": groups_all_pass,
        "groups_with_variance_pure_onpolicy": groups_with_variance,
        "groups_all_fail_repaired": groups_all_fail,
        "extracted_rlvr_pairs": len(rlvr_pairs),
        "rollout_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(f"[RLVR Rollout Stats | Track {track}] {json.dumps(stats)}", flush=True)
    return rlvr_pairs, stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", choices=["A", "B"], required=True)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--vllm-bin", default="vllm")
    args = parser.parse_args()

    track = args.track
    slug = "trackA_selfplay" if track == "A" else "trackB_qwen4distill"
    sft_file = (
        REPO_ROOT / "train" / "data" / "sft_v3_trackA_seed.jsonl"
        if track == "A"
        else REPO_ROOT / "train" / "data" / "sft_v3_trackB_qwen4.jsonl"
    )
    assert sft_file.exists(), f"Missing SFT input file: {sft_file}"

    sft_out_dir = REPO_ROOT / "adapters" / f"qwen35_4b_v3_{slug}_sft"
    final_out_dir = REPO_ROOT / "adapters" / f"qwen35_4b_v3_{slug}"
    rlvr_dpo_file = REPO_ROOT / "train" / "data" / f"dpo_v3_{slug}_onpolicy.jsonl"

    # 1. Stage 1 SFT (Native BF16 on >=42GB Runpod GPUs, r=32, alpha=64)
    if not (sft_out_dir / "training_metrics.json").exists():
        subprocess.run(
            [
                args.python_bin,
                "-m",
                "train.train_bf16_or_qlora",
                "sft",
                "--train-file",
                str(sft_file),
                "--val-file",
                str(OUT_SFT_VAL_V2),
                "--output-dir",
                str(sft_out_dir),
                "--epochs",
                "1.25",
                "--lr",
                "1.5e-4",
                "--lora-r",
                "32",
                "--lora-alpha",
                "64",
            ],
            cwd=str(REPO_ROOT),
            check=True,
        )

    # 2. Stage 2 Online vLLM Rollouts + Shaped Verifiable Reward RLVR / On-Policy DPO
    gold_rows = [
        SFTTrainingRow.model_validate_json(ln)
        for ln in OUT_GOLD_SFT_PATH.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    env_items = load_eval_vault(OUT_ENV_PATH)
    fb_map: dict[str, SFTTrainingRow] = {
        env_items[i].item_id: gold_rows[i] for i in range(len(env_items))
    }
    if track == "B":
        # Prefer Qwen4 verifier-passed trajectories as fallback for Track B
        for ln in sft_file.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = SFTTrainingRow.model_validate_json(ln)
            if r.row_id.startswith("sft_v3_qwen4_teacher_"):
                iid = r.row_id.replace("sft_v3_qwen4_teacher_", "")
                fb_map[iid] = r

    rlvr_stats: dict[str, Any] = {}
    if not (final_out_dir / "training_metrics.json").exists():
        with PodVLLMServer(
            vllm_bin=args.vllm_bin,
            model_target="Qwen/Qwen3.5-4B",
            lora_name=f"v3_{slug}_sft",
            lora_dir=sft_out_dir,
            gpu_mem_util=0.68,
            port=8000,
        ) as base_url:
            onpolicy_pairs, rlvr_stats = asyncio.run(
                _harvest_onpolicy_rlvr_pairs(
                    base_url=base_url,
                    lora_name=f"v3_{slug}_sft",
                    track=track,
                    fallback_sft_map=fb_map,
                    group_size=5,
                    concurrency=28,
                )
            )

        # Blend with 160 core v2 DPO retention pairs so trap abstention stays >=88%
        rng = random.Random(42)
        v2_dpo = [
            DPOPreferenceRow.model_validate_json(ln)
            for ln in OUT_DPO_V2.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        rng.shuffle(v2_dpo)
        combined_dpo = [*onpolicy_pairs, *v2_dpo[:160]]
        rng.shuffle(combined_dpo)
        rlvr_dpo_file.write_text(
            "\n".join(p.model_dump_json() for p in combined_dpo) + "\n", encoding="utf-8"
        )

        subprocess.run(
            [
                args.python_bin,
                "-m",
                "train.train_bf16_or_qlora",
                "dpo",
                "--sft-adapter-dir",
                str(sft_out_dir),
                "--dpo-file",
                str(rlvr_dpo_file),
                "--output-dir",
                str(final_out_dir),
                "--epochs",
                "1.0",
                "--beta",
                "0.12",
                "--lr",
                "6e-6",
            ],
            cwd=str(REPO_ROOT),
            check=True,
        )

    # 3. Stage 3 Full 600-Item SGWealthBench v2.0 Evaluation ON RUNPOD (TOOL_USE + GUIDED_JSON)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tool_out = RESULTS_DIR / f"v3_600_runpod_{slug}_tool_use.json"
    guided_out = RESULTS_DIR / f"v3_600_runpod_{slug}_guided_json.json"

    with PodVLLMServer(
        vllm_bin=args.vllm_bin,
        model_target="Qwen/Qwen3.5-4B",
        lora_name=f"qwen35_4b_v3_{slug}",
        lora_dir=final_out_dir,
        gpu_mem_util=0.68,
        port=8000,
    ) as base_url:
        os.environ["SGWEALTH_RETRIEVER_DEVICE"] = "cuda"
        ret = SGWealthRetriever(include_train_distractors=True)
        ret.search_product_sheets(["Astrea 8 Class A-1 4.35%"], product_name="Astrea 8", top_k=2)
        ret.search_mas_rules(["Accredited Investor S$1M primary residence cap"], top_k=2)
        _DenseEncoderPool.move_all_to_cuda()
        _CrossEncoderRerankerPool.move_all_to_cuda()

        art_tool, p_tool = asyncio.run(
            run_evaluation_async(
                eval_path=EVAL_V2_600,
                base_url=base_url,
                model_id="Qwen/Qwen3.5-4B",
                adapter_id=f"qwen35_4b_v3_{slug}",
                system_name=f"v3_600_runpod_{slug}_tool_use",
                strategy="TOOL_USE",
                concurrency=24,
                temperature=0.0,
                max_tokens=1024,
                output_path=tool_out,
            )
        )
        _print_summary(art_tool, p_tool)

        art_guided, p_guided = asyncio.run(
            run_evaluation_async(
                eval_path=EVAL_V2_600,
                base_url=base_url,
                model_id="Qwen/Qwen3.5-4B",
                adapter_id=f"qwen35_4b_v3_{slug}",
                system_name=f"v3_600_runpod_{slug}_guided_json",
                strategy="FEW_SHOT_GUIDED_JSON",
                concurrency=28,
                temperature=0.0,
                max_tokens=1024,
                output_path=guided_out,
            )
        )
        _print_summary(art_guided, p_guided)

    done_summary = {
        "track": track,
        "slug": slug,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "adapter_dir": str(final_out_dir),
        "sft_metrics": json.loads((sft_out_dir / "training_metrics.json").read_text(encoding="utf-8")),
        "rlvr_rollout_stats": rlvr_stats,
        "dpo_metrics": json.loads((final_out_dir / "training_metrics.json").read_text(encoding="utf-8")),
        "eval_600_tool_use_accuracy": art_tool.overall_accuracy,
        "eval_600_guided_json_accuracy": art_guided.overall_accuracy,
    }
    done_path = RESULTS_DIR / f"v3_runpod_{slug}_done.json"
    done_path.write_text(json.dumps(done_summary, indent=2), encoding="utf-8")
    print(f"\n[POD WORKER COMPLETE] {json.dumps(done_summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
