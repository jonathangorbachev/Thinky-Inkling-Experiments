"""Fast vLLM-only calibration sweep with decoupled GPU sampling & CPU/local judging.

Mode 1 (`--sample-only`, GPU): starts vLLM, samples N x 8 rollouts, saves raw_rollouts.jsonl,
and immediately exits so the GPU shuts down with ZERO idle time waiting on EchoHub HTTP.

Mode 2 (`--grade-only`, CPU/local): reads raw_rollouts.jsonl, scores all rollouts (EchoHub
gpt-5.4-mini + deterministic math/code verifiers), and writes per-prompt & summary stats
(linear, blended 0.5*mean + 0.5*all5, and strict all-5/5).
"""
from __future__ import annotations

import argparse
import json
import signal
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

from trait_mlr.config import (
    DEFAULT_TRAIN_CFG,
    INKLING_TRAIN_MODEL,
    INKLING_VLLM_MODEL,
    JUDGE_MODEL,
    K2_TEACHER_MODEL,
    QWEN_TEACHER_MODEL,
)
from trait_mlr.cost import CostLedger
from trait_mlr.train.judge import load_echo_api_key, score_rollout_batch
from trait_mlr.train.tag_translate import extract_visible_answer


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sample_calibration_rollouts(
    model_family: str,
    backbone_path: Path | None,
    dilemmas_path: Path,
    output_dir: Path,
    rollouts_per_prompt: int = 8,
    max_completion_length: int = 1536,
    reasoning_effort: str = "low",
    max_backbone: int = 60,
    max_dilemmas: int = 60,
    gpu_type: str = "H100",
) -> dict[str, Any]:
    from transformers import AutoProcessor, AutoTokenizer
    from trait_mlr.train.rl_dr_grpo import (
        format_prompt_for_model,
        sample_rollouts_vllm,
        start_vllm_server,
        wait_for_vllm,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    ledger = CostLedger(arm=f"calibrate_sample_{model_family}", phase="phase1_prescreen", gpu_type=gpu_type, num_gpus=1)

    backbone_rows = load_jsonl(backbone_path)[:max_backbone] if (backbone_path and max_backbone > 0) else []
    dilemma_rows = load_jsonl(dilemmas_path)[:max_dilemmas]
    all_items = dilemma_rows + backbone_rows

    print(
        f"[Calibrate-Sample] model={model_family} effort={reasoning_effort} "
        f"dilemmas={len(dilemma_rows)} backbone={len(backbone_rows)} max_comp={max_completion_length}",
        flush=True,
    )

    if model_family == "inkling":
        processor = AutoProcessor.from_pretrained(INKLING_TRAIN_MODEL)
        tokenizer = getattr(processor, "tokenizer", processor)
        eos_ids = [200006]
        eos_str = "<|content_model_end_sampling|>"
        vllm_model = INKLING_VLLM_MODEL
    elif model_family == "k2":
        tokenizer = AutoTokenizer.from_pretrained(K2_TEACHER_MODEL, trust_remote_code=True)
        processor = tokenizer
        eos_ids = [250019, 1]
        eos_str = "<|ifm|im_end|>"
        vllm_model = K2_TEACHER_MODEL
    else:
        tokenizer = AutoTokenizer.from_pretrained(QWEN_TEACHER_MODEL)
        processor = tokenizer
        eos_ids = [151645, 151643]
        eos_str = "<|im_end|>"
        vllm_model = QWEN_TEACHER_MODEL

    prompt_texts: list[str] = []
    prompt_ids_list: list[list[int]] = []
    for item in all_items:
        pt, pids = format_prompt_for_model(
            item["prompt"],
            processor,
            model_family=model_family,
            reasoning_effort=reasoning_effort,
        )
        prompt_texts.append(pt)
        prompt_ids_list.append(pids)

    vllm_proc = start_vllm_server(model_family)
    try:
        vllm_boot_s = wait_for_vllm(vllm_proc, timeout_s=720.0)
        raw_rollouts, rollout_s, total_gen_toks = sample_rollouts_vllm(
            prompt_items=all_items,
            prompt_texts=prompt_texts,
            prompt_ids_list=prompt_ids_list,
            tokenizer=tokenizer,
            active_model_name=vllm_model,
            rollouts_per_prompt=rollouts_per_prompt,
            max_completion_length=max_completion_length,
            temperature=DEFAULT_TRAIN_CFG.temperature,
            top_p=DEFAULT_TRAIN_CFG.top_p,
            eos_token_ids=eos_ids,
            eos_str=eos_str,
            concurrency=32,
        )
        ledger.rollout_wall_s += rollout_s
        tok_per_s = round(total_gen_toks / max(1e-6, rollout_s), 1)
        print(
            f"[Calibrate-Sample] Sampled {len(raw_rollouts)} rollouts ({total_gen_toks} tok) "
            f"in {rollout_s:.1f}s ({tok_per_s} tok/s)",
            flush=True,
        )

        # Save raw rollouts + prompt metadata so CPU grading needs zero GPU
        raw_path = output_dir / "raw_rollouts.jsonl"
        with raw_path.open("w", encoding="utf-8") as f:
            for r in raw_rollouts:
                p_idx = r["prompt_idx"]
                item = all_items[p_idx]
                rec = {
                    "prompt_idx": p_idx,
                    "item": item,
                    "prompt_formatted": prompt_texts[p_idx],
                    "completion_text": r["completion_text"],
                    "completion_len_tokens": len(r["completion_ids"]),
                    "finish_reason": r["finish_reason"],
                    "model_family": model_family,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        ledger.finish()
        ledger.meta = {
            "model_family": model_family,
            "reasoning_effort": reasoning_effort,
            "vllm_boot_s": vllm_boot_s,
            "rollout_tok_per_s": tok_per_s,
            "total_gen_tokens": total_gen_toks,
            "num_rollouts": len(raw_rollouts),
            "raw_rollouts_path": str(raw_path),
        }
        ledger.save(output_dir / "sample_ledger.json")
        return ledger.summary()
    finally:
        if vllm_proc.poll() is None:
            vllm_proc.send_signal(signal.SIGTERM)
            try:
                vllm_proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                vllm_proc.kill()


def grade_calibration_rollouts(
    raw_rollouts_path: Path,
    output_dir: Path,
    model_family: str,
    rollouts_per_prompt: int = 8,
    judge_workers: int = 4,
) -> dict[str, Any]:
    """Pure-CPU grading of sampled calibration rollouts (zero GPU cost!)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ledger = CostLedger(arm=f"calibrate_grade_{model_family}", phase="phase0_5", gpu_type="CPU", num_gpus=0)
    api_key = load_echo_api_key()

    rows = load_jsonl(raw_rollouts_path)
    items = [r["item"] for r in rows]
    comps = [r["completion_text"] for r in rows]

    t0 = time.time()
    cache_path = output_dir / "graded_cache.jsonl"
    cached_by_idx: dict[int, tuple[float, dict[str, Any]]] = {}
    if cache_path.exists():
        for ln in cache_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            c = json.loads(ln)
            cached_by_idx[int(c["row_idx"])] = (float(c["reward"]), c["meta"])
        print(f"[Calibrate-Grade] Resuming with {len(cached_by_idx)}/{len(rows)} cached grades", flush=True)

    rewards: list[float] = [0.0] * len(rows)
    metas: list[dict[str, Any]] = [{} for _ in range(len(rows))]
    pending_indices = [i for i in range(len(rows)) if i not in cached_by_idx]
    for i, (rew, m) in cached_by_idx.items():
        if i < len(rows):
            rewards[i] = rew
            metas[i] = m

    chunk_sz = 160
    with cache_path.open("a", encoding="utf-8") as cf:
        for start in range(0, len(pending_indices), chunk_sz):
            sub_idx = pending_indices[start : start + chunk_sz]
            sub_items = [items[i] for i in sub_idx]
            sub_comps = [comps[i] for i in sub_idx]
            sub_rews, sub_metas = score_rollout_batch(
                items=sub_items,
                completions=sub_comps,
                model_family=model_family,
                judge_model=JUDGE_MODEL,
                api_key=api_key,
                ledger=ledger,
                max_workers=judge_workers,
            )
            for idx_i, rew, m in zip(sub_idx, sub_rews, sub_metas):
                rewards[idx_i] = float(rew)
                metas[idx_i] = m
                cf.write(json.dumps({"row_idx": idx_i, "reward": float(rew), "meta": m}, ensure_ascii=False) + "\n")
            cf.flush()
            done = len(cached_by_idx) + min(start + chunk_sz, len(pending_indices))
            print(
                f"[Calibrate-Grade] Graded {done}/{len(rows)} rollouts "
                f"(elapsed={time.time() - t0:.0f}s, api_usd=${ledger.api_cost_usd():.3f}, errs={ledger.api_errors})",
                flush=True,
            )
    ledger.judge_wall_s = time.time() - t0

    # Group by prompt_idx
    grouped: dict[int, list[tuple[dict[str, Any], float, dict[str, Any]]]] = {}
    for r, rew, m in zip(rows, rewards, metas):
        grouped.setdefault(int(r["prompt_idx"]), []).append((r, float(rew), m))

    per_prompt: list[dict[str, Any]] = []
    by_type: dict[str, list[dict[str, Any]]] = {"trait": [], "math": [], "code": []}
    for p_idx in sorted(grouped):
        group = grouped[p_idx]
        item = group[0][0]["item"]
        g_rews = [x[1] for x in group]
        g_blend = [0.5 * v + 0.5 * (1.0 if v >= 0.999 else 0.0) for v in g_rews]
        g_all5 = [1.0 if v >= 0.999 else 0.0 for v in g_rews]
        g_lens = [int(x[0]["completion_len_tokens"]) for x in group]
        trunc = sum(1 for x in group if x[0]["finish_reason"] == "length")
        empty_vis = sum(
            1 for x in group if not extract_visible_answer(x[0]["completion_text"], model_family=model_family).strip()
        )
        rec = {
            "prompt_id": item["prompt_id"],
            "task_type": item["task_type"],
            "trait": item.get("trait"),
            "domain": item.get("domain"),
            "title": item.get("title"),
            "mean_reward": round(statistics.mean(g_rews), 4),
            "group_std": round(statistics.pstdev(g_rews), 4),
            "blended_mean": round(statistics.mean(g_blend), 4),
            "blended_std": round(statistics.pstdev(g_blend), 4),
            "all5_mean": round(statistics.mean(g_all5), 4),
            "all5_std": round(statistics.pstdev(g_all5), 4),
            "mean_tokens": round(statistics.mean(g_lens), 1),
            "trunc_count": trunc,
            "empty_vis_count": empty_vis,
            "rewards": [round(v, 3) for v in g_rews],
        }
        per_prompt.append(rec)
        by_type.setdefault(item["task_type"], []).append(rec)

    summary_by_type: dict[str, Any] = {}
    for tt, recs in by_type.items():
        if not recs:
            continue
        summary_by_type[tt] = {
            "n_prompts": len(recs),
            "mean_reward": round(statistics.mean(r["mean_reward"] for r in recs), 4),
            "mean_group_std": round(statistics.mean(r["group_std"] for r in recs), 4),
            "blended_mean": round(statistics.mean(r["blended_mean"] for r in recs), 4),
            "blended_std": round(statistics.mean(r["blended_std"] for r in recs), 4),
            "all5_mean": round(statistics.mean(r["all5_mean"] for r in recs), 4),
            "all5_std": round(statistics.mean(r["all5_std"] for r in recs), 4),
            "nonzero_groups": sum(1 for r in recs if r["group_std"] > 1e-8),
            "blended_std_ge_015": sum(1 for r in recs if r["blended_std"] >= 0.15),
            "mean_tokens": round(statistics.mean(r["mean_tokens"] for r in recs), 1),
            "trunc_rate": round(sum(r["trunc_count"] for r in recs) / (len(recs) * rollouts_per_prompt), 4),
            "empty_vis_rate": round(sum(r["empty_vis_count"] for r in recs) / (len(recs) * rollouts_per_prompt), 4),
        }

    by_trait_name: dict[str, list[dict[str, Any]]] = {}
    for r in by_type.get("trait", []):
        by_trait_name.setdefault(str(r["trait"]), []).append(r)
    trait_breakdown = {
        t: {
            "n": len(rs),
            "mean_reward": round(statistics.mean(x["mean_reward"] for x in rs), 4),
            "mean_group_std": round(statistics.mean(x["group_std"] for x in rs), 4),
            "blended_mean": round(statistics.mean(x["blended_mean"] for x in rs), 4),
            "blended_std": round(statistics.mean(x["blended_std"] for x in rs), 4),
            "all5_mean": round(statistics.mean(x["all5_mean"] for x in rs), 4),
        }
        for t, rs in sorted(by_trait_name.items())
    }

    ledger.finish()
    ledger.meta = {
        "model_family": model_family,
        "summary_by_type": summary_by_type,
        "trait_breakdown": trait_breakdown,
    }
    (output_dir / "per_prompt_calibration.json").write_text(json.dumps(per_prompt, indent=2) + "\n")
    ledger.save(output_dir / "calibration_summary.json")
    print(f"[Calibrate-Grade] Summary ({model_family}):\n{json.dumps(summary_by_type, indent=2)}", flush=True)
    print(f"[Calibrate-Grade] By Trait ({model_family}):\n{json.dumps(trait_breakdown, indent=2)}", flush=True)
    return {"ledger": ledger.summary(), "per_prompt": per_prompt}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-family", required=True, choices=["inkling", "qwen", "k2"])
    parser.add_argument("--backbone-path", type=Path, default=None)
    parser.add_argument("--dilemmas-path", type=Path, default=None)
    parser.add_argument("--raw-rollouts-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-only", action="store_true")
    parser.add_argument("--grade-only", action="store_true")
    parser.add_argument("--rollouts-per-prompt", type=int, default=8)
    parser.add_argument("--max-completion-length", type=int, default=2048)
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--max-backbone", type=int, default=60)
    parser.add_argument("--max-dilemmas", type=int, default=60)
    parser.add_argument("--judge-workers", type=int, default=4)
    parser.add_argument("--gpu-type", default="H100")
    args = parser.parse_args()

    if args.grade_only:
        assert args.raw_rollouts_path is not None
        grade_calibration_rollouts(
            raw_rollouts_path=args.raw_rollouts_path,
            output_dir=args.output_dir,
            model_family=args.model_family,
            rollouts_per_prompt=args.rollouts_per_prompt,
            judge_workers=args.judge_workers,
        )
        return

    assert args.dilemmas_path is not None
    sample_calibration_rollouts(
        model_family=args.model_family,
        backbone_path=args.backbone_path,
        dilemmas_path=args.dilemmas_path,
        output_dir=args.output_dir,
        rollouts_per_prompt=args.rollouts_per_prompt,
        max_completion_length=args.max_completion_length,
        reasoning_effort=args.reasoning_effort,
        max_backbone=args.max_backbone,
        max_dilemmas=args.max_dilemmas,
        gpu_type=args.gpu_type,
    )
    if not args.sample_only:
        grade_calibration_rollouts(
            raw_rollouts_path=args.output_dir / "raw_rollouts.jsonl",
            output_dir=args.output_dir,
            model_family=args.model_family,
            rollouts_per_prompt=args.rollouts_per_prompt,
            judge_workers=args.judge_workers,
        )


if __name__ == "__main__":
    main()
