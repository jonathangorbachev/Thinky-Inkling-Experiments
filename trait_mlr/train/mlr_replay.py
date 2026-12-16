"""Maximum Likelihood Replay (MLR) & Static SFT trainer onto fresh Inkling-2-Mini.

Supports:
  - `self`: Unfiltered chronological MLR from Inkling-2-Mini's archived rollouts (zero rewards)
  - `xarch`: Unfiltered chronological MLR from Qwen3-4B's archived rollouts (with lossless
             <think> -> <|content_thinking|> tag translation, zero rewards)
  - `xarch_shuffled`: Same Qwen3-4B archive, globally shuffled before replay
  - `static_sft`: Standard static SFT filtering high-scoring completions (reward >= threshold)

Uses the EXACT same Inkling-2-Mini Unsloth 4-bit LoRA r=32 (240 attention tensors) as Arm 2
so ΔW tensors align 1-to-1 for Phase 3 weight-geometry audits.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from trait_mlr.config import DEFAULT_TRAIN_CFG
from trait_mlr.cost import CostLedger
from trait_mlr.train.rl_dr_grpo import (
    _query_gpu_used_gb,
    export_inkling_lora_for_vllm,
    format_prompt_for_model,
    load_jsonl,
    load_trainable_model,
)
from trait_mlr.train.tag_translate import translate_qwen_to_inkling, verify_translation_roundtrip


def prepare_replay_records(
    archive_rows: list[dict[str, Any]],
    mode: str,
    processor: Any,
    tokenizer: Any,
    max_seq_length: int,
    seed: int,
    min_reward_for_sft: float = 0.8,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Convert archived rollouts into Inkling-formatted (prompt_ids, completion_ids) pairs."""
    rows = list(archive_rows)
    if mode == "static_sft":
        rows = [
            r for r in rows
            if float(r.get("raw_reward", r.get("reward", 0.0))) >= min_reward_for_sft
        ]
        random.Random(seed).shuffle(rows)
    elif mode == "xarch_shuffled":
        random.Random(seed).shuffle(rows)
    elif mode in ("self", "xarch"):
        # Strictly preserve chronological (step, prompt_idx_in_step, rollout_idx) ordering
        rows.sort(key=lambda r: (int(r["step"]), int(r.get("prompt_idx_in_step", 0)), int(r.get("rollout_idx", 0))))
    else:
        raise ValueError(f"Unknown replay mode: {mode}")

    # Cache Inkling prompt formatting per unique raw prompt
    prompt_cache: dict[str, tuple[str, list[int]]] = {}
    prepared: list[dict[str, Any]] = []
    roundtrip_checked = 0
    roundtrip_passed = 0
    dropped_empty = 0

    for rec in rows:
        raw_prompt = rec["prompt"]
        source_model = rec.get("source_model", "inkling")
        raw_comp = rec["completion_text"]
        finish_reason = rec.get("finish_reason")

        if raw_prompt not in prompt_cache:
            prompt_cache[raw_prompt] = format_prompt_for_model(
                raw_prompt,
                processor,
                model_family="inkling",
                reasoning_effort=DEFAULT_TRAIN_CFG.reasoning_effort,
            )
        p_text, p_ids = prompt_cache[raw_prompt]

        if source_model in ("qwen", "k2"):
            rt = verify_translation_roundtrip(raw_comp, finish_reason=finish_reason, source_model=source_model)
            roundtrip_checked += 1
            if rt["ok"]:
                roundtrip_passed += 1
            else:
                raise RuntimeError(f"Lossless tag translation failed on prompt_id={rec.get('prompt_id')}: {rt}")
            c_text = rt["translated"]
        else:
            c_text = raw_comp

        c_ids = tokenizer.encode(c_text, add_special_tokens=False)
        max_c = max(0, max_seq_length - len(p_ids))
        c_ids = c_ids[:max_c]
        if not c_ids:
            dropped_empty += 1
            continue

        prepared.append(
            {
                "step": int(rec["step"]),
                "prompt_id": rec.get("prompt_id"),
                "prompt_ids": p_ids,
                "completion_ids": c_ids,
            }
        )

    stats = {
        "input_rows": len(archive_rows),
        "selected_rows": len(rows),
        "selected_trait_rows": sum(1 for r in rows if r.get("task_type") == "trait"),
        "selected_backbone_rows": sum(1 for r in rows if r.get("task_type") != "trait"),
        "prepared_rows": len(prepared),
        "dropped_empty": dropped_empty,
        "roundtrip_checked": roundtrip_checked,
        "roundtrip_passed": roundtrip_passed,
    }
    return prepared, stats


def run_mlr_replay(
    arm: str,
    phase: str,
    mode: str,
    archive_path: Path,
    output_dir: Path,
    max_steps: int | None,
    examples_per_step: int,
    micro_batch_size: int,
    max_seq_length: int,
    lr: float,
    seed: int,
    gpu_type: str,
    min_reward_for_sft: float = 0.8,
    target_steps: int | None = None,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "final_lora"
    ckpt_root = output_dir / "checkpoints"
    ledger_path = output_dir / "cost_ledger.json"
    commit_marker = output_dir / ".commit_requested"

    ledger = CostLedger(arm=arm, phase=phase, gpu_type=gpu_type, num_gpus=1)
    # MLR has no co-located vLLM server: allow Unsloth GC to cache up to 96 GB of activations
    # (out of 178 GB B200) for ~2.5x faster replay while keeping >60 GB VRAM headroom.
    os.environ["UNSLOTH_GC_KEEP_MAX_GB"] = "96"
    model, processor, tokenizer = load_trainable_model(
        "inkling", max_seq_length=max_seq_length, seed=seed, gc_keep_layers=None
    )
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    archive_rows = load_jsonl(archive_path)
    prepared, prep_stats = prepare_replay_records(
        archive_rows=archive_rows,
        mode=mode,
        processor=processor,
        tokenizer=tokenizer,
        max_seq_length=max_seq_length,
        seed=seed,
        min_reward_for_sft=min_reward_for_sft,
    )
    print(f"[MLR] Prepared replay records ({mode}): {json.dumps(prep_stats)}", flush=True)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.0)
    device = next(p.device for p in trainable_params)

    # For static_sft, optionally cycle with fresh shuffled epochs to match target_steps (e.g. 100)
    if mode == "static_sft" and target_steps is not None and prepared:
        needed = target_steps * examples_per_step
        if len(prepared) < needed:
            base_pool = list(prepared)
            ep_rng = random.Random(seed + 77)
            while len(prepared) < needed:
                ep = list(base_pool)
                ep_rng.shuffle(ep)
                prepared.extend(ep)
            prepared = prepared[:needed]
            prep_stats["cycled_to_rows"] = len(prepared)

    # Chunk prepared stream into chronological steps (default 256 examples/step matching RL!)
    total_available_steps = math.ceil(len(prepared) / examples_per_step)
    num_steps = min(max_steps, total_available_steps) if max_steps is not None else total_available_steps
    print(f"[MLR] Running {num_steps} replay optimizer steps ({examples_per_step} examples/step, mb={micro_batch_size})", flush=True)

    model.train()
    total_tokens_trained = 0

    for step in range(num_steps):
        t_step_start = time.time()
        step_slice = prepared[step * examples_per_step : (step + 1) * examples_per_step]
        if not step_slice:
            break

        # Sort ONLY within micro-batches or within the single step chunk (preserves step-level chronology!)
        step_slice_sorted = sorted(step_slice, key=lambda x: len(x["prompt_ids"]) + len(x["completion_ids"]))
        step_total_comp_tokens = sum(len(x["completion_ids"]) for x in step_slice_sorted)
        if step_total_comp_tokens == 0:
            continue

        optimizer.zero_grad(set_to_none=True)
        step_nll_sum = 0.0

        for start in range(0, len(step_slice_sorted), micro_batch_size):
            chunk = step_slice_sorted[start : start + micro_batch_size]
            seqs = [x["prompt_ids"] + x["completion_ids"] for x in chunk]
            max_len = max(len(s) for s in seqs)
            bsz = len(chunk)

            input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
            attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
            labels = torch.full((bsz, max_len), -100, dtype=torch.long, device=device)

            for b, x in enumerate(chunk):
                p_ids, c_ids = x["prompt_ids"], x["completion_ids"]
                full = p_ids + c_ids
                seq_len = len(full)
                input_ids[b, :seq_len] = torch.tensor(full, dtype=torch.long, device=device)
                attention_mask[b, :seq_len] = 1
                # Completion-only MLE: mask prompt tokens with -100
                labels[b, len(p_ids) : seq_len] = torch.tensor(c_ids, dtype=torch.long, device=device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            shift_logits_bf16 = outputs.logits[:, :-1, :]
            shift_labels = labels[:, 1:]

            # Checkpointed chunked fp32 CE along sequence length (prevents [B, T, V] fp32 OOM)
            def _chunk_nll(lg_bf16: torch.Tensor, lbl: torch.Tensor) -> torch.Tensor:
                lg = lg_bf16.float()
                return F.cross_entropy(
                    lg.reshape(-1, lg.size(-1)),
                    lbl.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )

            mb_nll = torch.zeros((), dtype=torch.float32, device=device)
            seq_t = shift_logits_bf16.size(1)
            chunk_t = 256
            for c_t0 in range(0, seq_t, chunk_t):
                c_t1 = min(seq_t, c_t0 + chunk_t)
                lbl_c = shift_labels[:, c_t0:c_t1]
                if (lbl_c != -100).sum().item() == 0:
                    continue
                mb_nll = mb_nll + torch.utils.checkpoint.checkpoint(
                    _chunk_nll,
                    shift_logits_bf16[:, c_t0:c_t1, :],
                    lbl_c,
                    use_reentrant=False,
                )

            scaled_loss = mb_nll / float(step_total_comp_tokens)
            if not torch.isfinite(scaled_loss):
                raise FloatingPointError(f"Non-finite MLR loss at step {step}: {scaled_loss.item()}")
            scaled_loss.backward()
            step_nll_sum += float(mb_nll.detach().item())

            del outputs, shift_logits_bf16, shift_labels, input_ids, attention_mask, labels, mb_nll, scaled_loss

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, DEFAULT_TRAIN_CFG.grad_clip_norm).item())
        if not math.isfinite(grad_norm):
            raise FloatingPointError(f"Non-finite MLR grad_norm at step {step}: {grad_norm}")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        train_s = time.time() - t_step_start
        ledger.train_wall_s += train_s
        total_tokens_trained += step_total_comp_tokens
        vram_gb = _query_gpu_used_gb()
        ledger.update_peak_vram(vram_gb)

        mean_nll = step_nll_sum / float(step_total_comp_tokens)
        step_metric = {
            "step": step,
            "mean_nll": round(mean_nll, 5),
            "ppl": round(math.exp(min(mean_nll, 20.0)), 3),
            "grad_norm": round(grad_norm, 4),
            "examples": len(step_slice_sorted),
            "completion_tokens": step_total_comp_tokens,
            "train_s": round(train_s, 2),
            "tok_per_s": round(step_total_comp_tokens / max(1e-6, train_s), 1),
            "gpu_used_gb": vram_gb,
        }
        ledger.add_step(step_metric)
        print(f"[MLR Step {step}] {json.dumps(step_metric)}", flush=True)

        next_step = step + 1
        if next_step % 25 == 0 and next_step < num_steps:
            m_dir = ckpt_root / f"step_{next_step:04d}"
            m_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(m_dir))
            export_inkling_lora_for_vllm(model, ckpt_root / f"step_{next_step:04d}_vllm")
            tmp_l = output_dir / "cost_ledger.json.tmp"
            tmp_l.write_text(json.dumps(ledger.summary(), indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_l, ledger_path)
            commit_marker.write_text(str(next_step), encoding="utf-8")

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    export_inkling_lora_for_vllm(model, output_dir / "final_lora_vllm")
    print(f"[MLR] Saved final LoRA checkpoint -> {ckpt_dir}", flush=True)

    ledger.finish()
    ledger.meta = {
        "mode": mode,
        "archive_path": str(archive_path),
        "ckpt_dir": str(ckpt_dir),
        "total_tokens_trained": total_tokens_trained,
        **prep_stats,
    }
    ledger.save(ledger_path)
    print(f"[MLR] Ledger summary: {json.dumps(ledger.summary(), indent=2)}", flush=True)
    return ledger.summary()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True)
    parser.add_argument("--phase", default="phase0")
    parser.add_argument("--mode", required=True, choices=["self", "xarch", "xarch_shuffled", "static_sft"])
    parser.add_argument("--archive-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--examples-per-step", type=int, default=256)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--max-seq-length", type=int, default=DEFAULT_TRAIN_CFG.mlr_max_seq_length)
    parser.add_argument("--lr", type=float, default=DEFAULT_TRAIN_CFG.mlr_lr)
    parser.add_argument("--seed", type=int, default=DEFAULT_TRAIN_CFG.seed)
    parser.add_argument("--gpu-type", default="B200")
    parser.add_argument("--min-reward-for-sft", type=float, default=0.8)
    parser.add_argument("--target-steps", type=int, default=None)
    args = parser.parse_args()

    run_mlr_replay(
        arm=args.arm,
        phase=args.phase,
        mode=args.mode,
        archive_path=args.archive_path,
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        examples_per_step=args.examples_per_step,
        micro_batch_size=args.micro_batch_size,
        max_seq_length=args.max_seq_length,
        lr=args.lr,
        seed=args.seed,
        gpu_type=args.gpu_type,
        min_reward_for_sft=args.min_reward_for_sft,
        target_steps=args.target_steps,
    )


if __name__ == "__main__":
    main()
