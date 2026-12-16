"""Wave 2 Full-Parameter NVFP4/MXFP8 MLR & Static SFT with Fixed-Threshold SR (`W2-2`, `W2-3`).

Runs via `torchrun --nproc_per_node=4` across ALL 4x B200 GPUs (no vLLM needed during replay ->
only ~104 GB / 178 GB per GPU -> ~74 GB free -> fast micro_batch_size=4!).

Implements exact arXiv:2612.18291 two-stage fixed-threshold SR on full-parameter completion-only MLE:
  - `mode="self"`: Unfiltered chronological replay from W2-1's 25,600-rollout archive (zero rewards!)
  - `mode="static_sft"`: Reward-filtered (`raw_reward >= 0.8`) static SFT deterministically cycled to `target_steps=100`
  - `mode="self_shuffled"`: Globally shuffled unfiltered Self-MLR ablation
Exports BOTH `final_fp4_sr/` (served SR model) AND `final_fp4_rn/` (zero-cost RN export ablation!).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from trait_mlr.cost import CostLedger
from trait_mlr.wave2.fsdp_engine import InklingFSDP2Engine, find_inkling_release_snapshot


def _chunked_ce_sum(logits: torch.Tensor, labels: torch.Tensor, chunk_size: int = 256) -> torch.Tensor:
    B, T, V = logits.shape
    total = logits.new_zeros((), dtype=torch.float32)

    def _fn(lg_c: torch.Tensor, lb_c: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(
            lg_c.float().reshape(-1, V),
            lb_c.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )

    for s in range(0, T, chunk_size):
        e = min(T, s + chunk_size)
        total = total + grad_ckpt(_fn, logits[:, s:e, :], labels[:, s:e], use_reentrant=False)
    return total


def prepare_replay_records(
    archive_path: Path,
    tokenizer: Any,
    mode: str,
    seed: int,
    min_reward_for_sft: float,
    examples_per_step: int,
    target_steps: int | None,
    max_seq_length: int,
) -> tuple[list[tuple[list[int], list[int]]], dict[str, Any]]:
    rows = [json.loads(l) for l in archive_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if mode == "self":
        selected = rows  # strictly chronological, unfiltered, zero rewards!
    elif mode == "self_shuffled":
        selected = list(rows)
        random.Random(seed).shuffle(selected)
    elif mode == "static_sft":
        selected = [r for r in rows if float(r.get("raw_reward", r.get("reward", 0.0))) >= min_reward_for_sft]
        rng = random.Random(seed)
        rng.shuffle(selected)
        if target_steps is not None:
            needed = target_steps * examples_per_step
            if selected and len(selected) < needed:
                pool = list(selected)
                out = []
                ep = 0
                while len(out) < needed:
                    copy_pool = list(pool)
                    random.Random(seed + 1000 + ep).shuffle(copy_pool)
                    out.extend(copy_pool)
                    ep += 1
                selected = out[:needed]
            else:
                selected = selected[:needed]
    else:
        raise ValueError(f"Unknown wave2 MLR mode: {mode}")

    eos_id = 200006
    prepared: list[tuple[list[int], list[int]]] = []
    dropped = 0
    for r in selected:
        p_ids = tokenizer.encode(r["prompt_text"], add_special_tokens=False)
        c_ids = tokenizer.encode(r["completion_text"], add_special_tokens=False)
        if not c_ids:
            dropped += 1
            continue
        if r.get("finish_reason") == "stop" and c_ids[-1] != eos_id:
            c_ids.append(eos_id)
        max_c = max(1, max_seq_length - len(p_ids))
        c_ids = c_ids[:max_c]
        prepared.append((p_ids, c_ids))

    stats = {
        "mode": mode,
        "input_rows": len(rows),
        "selected_rows": len(selected),
        "prepared_rows": len(prepared),
        "dropped_empty": dropped,
    }
    return prepared, stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True)
    parser.add_argument("--phase", default="wave2")
    parser.add_argument("--mode", choices=["self", "static_sft", "self_shuffled"], required=True)
    parser.add_argument("--archive-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--target-steps", type=int, default=None)
    parser.add_argument("--examples-per-step", type=int, default=256)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--max-seq-length", type=int, default=2304)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--min-reward-for-sft", type=float, default=0.8)
    parser.add_argument("--rounding-mode", choices=["sr", "rn"], default="sr")
    parser.add_argument("--sr-seed", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--commit-every", type=int, default=10)
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(local_rank)
    if world_size > 1:
        dist.init_process_group(backend="nccl", device_id=torch.device(f"cuda:{local_rank}"))

    torch.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    snapshot_dir = find_inkling_release_snapshot()

    ledger = CostLedger(arm=args.arm, phase=args.phase, gpu_type="B200", num_gpus=world_size)
    clean_exit = False

    try:
        engine = InklingFSDP2Engine(
            snapshot_dir=snapshot_dir,
            rank=rank,
            world_size=world_size,
            local_rank=local_rank,
            lr=args.lr,
            betas=(0.9, 0.98),
            weight_decay=args.weight_decay,
            sr_seed=args.sr_seed,
            rounding_mode=args.rounding_mode,
            grad_checkpointing=True,
        )

        # Prepare tokenized replay records deterministically on every rank (fast CPU tokenization, ~5s for 25,600 rows)
        prepared, prep_stats = prepare_replay_records(
            archive_path=args.archive_path,
            tokenizer=engine.tokenizer,
            mode=args.mode,
            seed=args.seed,
            min_reward_for_sft=args.min_reward_for_sft,
            examples_per_step=args.examples_per_step,
            target_steps=args.target_steps,
            max_seq_length=args.max_seq_length,
        )
        n_steps = min(args.max_steps, len(prepared) // args.examples_per_step)
        if rank == 0:
            print(f"[W2-MLR] Prepared ({args.mode}): {prep_stats} | running {n_steps} steps on {world_size}x B200", flush=True)

        pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else 0
        total_tokens_trained = 0

        for step in range(n_steps):
            t0 = time.time()
            batch = prepared[step * args.examples_per_step : (step + 1) * args.examples_per_step]
            batch_sorted = sorted(batch, key=lambda x: len(x[0]) + len(x[1]))
            total_step_toks = float(max(1, sum(len(c) for _, c in batch_sorted)))

            my_batch = batch_sorted[rank::world_size]
            max_local_n = math.ceil(len(batch_sorted) / world_size)
            n_micros = max(1, math.ceil(max_local_n / args.micro_batch_size))

            engine.model.train()
            engine.zero_grad()
            torch.cuda.reset_peak_memory_stats(engine.device)
            local_nll = 0.0
            local_toks = 0

            for mb_idx in range(n_micros):
                chunk = my_batch[mb_idx * args.micro_batch_size : (mb_idx + 1) * args.micro_batch_size]
                is_dummy = len(chunk) == 0
                if is_dummy:
                    chunk = [batch_sorted[0]]
                max_l = max(len(p) + len(c) for p, c in chunk)
                bsz = len(chunk)
                inp = torch.full((bsz, max_l), pad_id, dtype=torch.long, device=engine.device)
                att = torch.zeros((bsz, max_l), dtype=torch.long, device=engine.device)
                lbl = torch.full((bsz, max_l), -100, dtype=torch.long, device=engine.device)
                for b, (p_ids, c_ids) in enumerate(chunk):
                    full = p_ids + c_ids
                    inp[b, : len(full)] = torch.tensor(full, dtype=torch.long, device=engine.device)
                    att[b, : len(full)] = 1
                    lbl[b, len(p_ids) : len(full)] = torch.tensor(c_ids, dtype=torch.long, device=engine.device)

                out = engine.model(input_ids=inp, attention_mask=att, use_cache=False)
                nll_sum = _chunked_ce_sum(out.logits[:, :-1, :], lbl[:, 1:], chunk_size=256)
                if is_dummy:
                    loss = nll_sum * 0.0
                else:
                    # Multiply by world_size to cancel FSDP2's AVG reduce-scatter so global grad == exact sum / total_step_toks!
                    loss = (nll_sum / total_step_toks) * float(world_size)
                    local_nll += float(nll_sum.detach().item())
                    local_toks += sum(len(c) for _, c in chunk)
                loss.backward()
                del out, nll_sum, loss, inp, att, lbl

            grad_norm = engine.ste_optimizer_step(max_grad_norm=1.0)
            sync_stats, _ = engine.round_and_sync(
                mode=args.rounding_mode,
                syncer=None,
                collect_for_save=False,
                update_trainer_weights=True,
            )

            agg = torch.tensor([local_nll, float(local_toks)], dtype=torch.float64, device=engine.device)
            if world_size > 1:
                dist.all_reduce(agg, op=dist.ReduceOp.SUM)
            step_nll, step_toks = agg.tolist()
            mean_nll = step_nll / max(1.0, step_toks)
            total_tokens_trained += int(step_toks)
            train_s = time.time() - t0
            peak_gb = torch.cuda.max_memory_allocated(engine.device) / (1024**3)

            if rank == 0:
                ledger.train_wall_s += train_s
                ledger.update_peak_vram(peak_gb)
                rec = {
                    "step": step,
                    "mean_nll": round(mean_nll, 5),
                    "ppl": round(math.exp(min(20.0, mean_nll)), 3),
                    "grad_norm": round(grad_norm, 4),
                    "completion_tokens": int(step_toks),
                    "train_s": round(train_s, 2),
                    "tok_per_s": round(step_toks / max(1e-6, train_s), 1),
                    "torch_peak_gb": round(peak_gb, 2),
                    **sync_stats,
                }
                ledger.step_metrics.append(rec)
                print(f"[W2-MLR Step {step}] {json.dumps(rec)}", flush=True)
                ledger.save(args.output_dir / "cost_ledger.json")
                if (step + 1) % args.commit_every == 0:
                    (args.output_dir / ".commit_requested").write_text(str(step + 1), encoding="utf-8")

        if rank == 0:
            print("[W2-MLR] Exporting final FP4-SR and FP4-RN release checkpoints...", flush=True)
        sr_export_stats = engine.export_release_checkpoint(args.output_dir / "final_fp4_sr", mode="sr")
        rn_export_stats = engine.export_release_checkpoint(args.output_dir / "final_fp4_rn", mode="rn")

        if rank == 0:
            ledger.finish()
            ledger.meta = {
                **prep_stats,
                "rounding_mode": args.rounding_mode,
                "sr_seed": args.sr_seed,
                "lr": args.lr,
                "total_tokens_trained": total_tokens_trained,
                "final_fp4_sr": str(args.output_dir / "final_fp4_sr"),
                "final_fp4_rn": str(args.output_dir / "final_fp4_rn"),
                "sr_export_stats": sr_export_stats,
                "rn_export_stats": rn_export_stats,
            }
            ledger.save(args.output_dir / "cost_ledger.json")
            print(f"[W2-MLR] DONE! SR export={sr_export_stats} | RN export={rn_export_stats}", flush=True)
        clean_exit = True
    except Exception:
        import traceback
        print(f"[W2-MLR rank={rank}] EXCEPTION:", flush=True)
        traceback.print_exc()
        raise
    finally:
        if clean_exit and world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
