"""Wave 2 Full-Parameter Online NVFP4/MXFP8 RL with Fixed-Threshold SR (`W2-1`).

Runs via `torchrun --nproc_per_node=3` on GPUs 0, 1, 2 (FSDP2 FP32 masters + BF16
served weights + STE) while Rank 0 manages a dedicated native NVFP4/MXFP8 vLLM
rollout engine on GPU 3 with:
  - Live NVLink NCCL in-place weight sync (`VLLM_SERVER_DEV_MODE=1`, `VLLM_RELOAD_MODE=direct`)
  - Exact 48-pass Rollout Routing Replay (`--enable-return-routed-experts`, R3)
  - Masked importance-weighted `dr_grpo` policy loss (arXiv:2612.18291 Appendix B)
  - Two-stage fixed-threshold SR (exports BOTH `final_fp4_sr/` and `final_fp4_rn/` at end)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from trait_mlr.config import INKLING_VLLM_MODEL, JUDGE_MODEL
from trait_mlr.cost import CostLedger
from trait_mlr.train.judge import load_echo_api_key, score_rollout_batch
from trait_mlr.train.rl_dr_grpo import (
    build_step_schedule,
    format_prompt_for_model,
    load_jsonl,
)
from trait_mlr.wave2.fsdp_engine import InklingFSDP2Engine, find_inkling_release_snapshot
from trait_mlr.wave2.nccl_sync import VllmNcclWeightSyncer
from trait_mlr.wave2.routing_replay import decode_vllm_routed_experts

VLLM_BASE_URL = "http://127.0.0.1:8000"


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout_s: float = 180.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} {url}: {body[:1500]}") from e


def start_wave2_vllm_server(vllm_gpu_id: int = 3, port: int = 8000) -> subprocess.Popen:
    fi_cache = Path("/root/.cache/huggingface/flashinfer_cache")
    fi_cache.mkdir(parents=True, exist_ok=True)
    default_fi = Path("/root/.cache/flashinfer")
    if not default_fi.exists() and not default_fi.is_symlink():
        default_fi.parent.mkdir(parents=True, exist_ok=True)
        default_fi.symlink_to(fi_cache)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(vllm_gpu_id)
    env["VLLM_SERVER_DEV_MODE"] = "1"
    env["VLLM_RELOAD_MODE"] = "direct"
    env["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    env["FLASHINFER_WORKSPACE_BASE"] = str(fi_cache)
    env["FLASHINFER_CACHE_DIR"] = str(fi_cache)
    cmd = [
        "/usr/bin/python3.14",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        INKLING_VLLM_MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--max-model-len",
        "4096",
        "--gpu-memory-utilization",
        "0.60",
        "--trust-remote-code",
        "--language-model-only",
        "--enforce-eager",
        "--enable-return-routed-experts",
        "--weight-transfer-config",
        '{"backend": "nccl"}',
        "--disable-log-requests",
    ]
    print(f"[Wave2-vLLM] Launching on GPU {vllm_gpu_id}: {' '.join(cmd)}", flush=True)
    return subprocess.Popen(cmd, env=env, stdout=sys.stdout, stderr=sys.stderr)


def wait_for_vllm(proc: subprocess.Popen, base_url: str, timeout_s: float = 720.0) -> float:
    t0 = time.time()
    next_log = t0
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM server exited prematurely with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=3.0) as r:
                if r.status == 200:
                    dt = time.time() - t0
                    print(f"[Wave2-vLLM] Server healthy in {dt:.1f}s", flush=True)
                    return dt
        except Exception:
            pass
        if time.time() >= next_log:
            print(f"[Wave2-vLLM] Waiting for server startup ({time.time() - t0:.0f}s / {timeout_s:.0f}s)...", flush=True)
            next_log = time.time() + 20.0
        time.sleep(2.0)
    raise TimeoutError(f"vLLM server did not become healthy within {timeout_s}s")


def sample_rollouts_with_r3(
    prompt_items: list[dict[str, Any]],
    prompt_texts: list[str],
    prompt_ids_list: list[list[int]],
    tokenizer: Any,
    base_url: str,
    rollouts_per_prompt: int,
    max_completion_length: int,
    temperature: float,
    top_p: float,
    concurrency: int = 32,
) -> tuple[list[dict[str, Any]], float, int]:
    """Sample rollouts from vLLM capturing exact token IDs, engine logprobs, and 48-pass routed_experts."""
    t0 = time.time()
    eos_id = 200006
    eos_str = "<|content_model_end_sampling|>"

    def _one_prompt(p_idx: int) -> list[dict[str, Any]]:
        payload = {
            "model": INKLING_VLLM_MODEL,
            "prompt": prompt_ids_list[p_idx],
            "max_tokens": max_completion_length,
            "n": rollouts_per_prompt,
            "temperature": temperature,
            "top_p": top_p,
            "logprobs": 1,
            "return_tokens_as_token_ids": True,
            "skip_special_tokens": False,
            "spaces_between_special_tokens": False,
            "stop_token_ids": [eos_id],
        }
        resp = _http_json(f"{base_url}/v1/completions", payload=payload, timeout_s=300.0)
        out: list[dict[str, Any]] = []
        p_ids = prompt_ids_list[p_idx]
        for r_idx, choice in enumerate(resp["choices"]):
            text = choice.get("text", "")
            finish_reason = choice.get("finish_reason", "")
            lp_obj = choice.get("logprobs") or {}
            tok_lps_raw = lp_obj.get("token_logprobs") or []
            tok_strs = lp_obj.get("tokens") or []

            # Parse exact token IDs returned via `return_tokens_as_token_ids=True` ("token_id:12345")
            comp_ids: list[int] = []
            comp_lps: list[float] = []
            parsed_ok = True
            for ts, tlp in zip(tok_strs, tok_lps_raw):
                if isinstance(ts, str) and ts.startswith("token_id:"):
                    comp_ids.append(int(ts.split(":", 1)[1]))
                    comp_lps.append(float(tlp) if tlp is not None else 0.0)
                else:
                    parsed_ok = False
                    break
            if not parsed_ok or not comp_ids:
                comp_ids = tokenizer.encode(text, add_special_tokens=False)
                if finish_reason == "stop" and (not comp_ids or comp_ids[-1] != eos_id):
                    comp_ids.append(eos_id)
                comp_lps = [float(x) if x is not None else 0.0 for x in tok_lps_raw[: len(comp_ids)]]
                if len(comp_lps) < len(comp_ids):
                    comp_lps.extend([0.0] * (len(comp_ids) - len(comp_lps)))

            if finish_reason == "stop" and not text.endswith(eos_str):
                text = text + eos_str

            routed_arr = decode_vllm_routed_experts(choice.get("routed_experts"))
            out.append(
                {
                    "prompt_idx": p_idx,
                    "rollout_idx": r_idx,
                    "prompt_text": prompt_texts[p_idx],
                    "prompt_ids": p_ids,
                    "completion_text": text,
                    "completion_ids": comp_ids,
                    "vllm_logprobs": comp_lps,
                    "routed_experts": routed_arr,  # np.ndarray [T_routed, 48, 8] or None
                    "finish_reason": finish_reason,
                }
            )
        return out

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        for group in pool.map(_one_prompt, range(len(prompt_items))):
            results.extend(group)

    dt = time.time() - t0
    tot_toks = sum(len(r["completion_ids"]) for r in results)
    return results, dt, tot_toks


def _chunked_token_logprobs(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Compute exact per-token log_softmax(logits)[target_ids] in fp32 using checkpointed chunks."""
    B, T, V = logits.shape
    out_chunks = []

    def _chunk_fn(lg_c: torch.Tensor, tgt_c: torch.Tensor) -> torch.Tensor:
        lp = F.log_softmax(lg_c.float(), dim=-1)
        return lp.gather(-1, tgt_c.clamp(min=0).unsqueeze(-1)).squeeze(-1)

    for s in range(0, T, chunk_size):
        e = min(T, s + chunk_size)
        out_chunks.append(grad_ckpt(_chunk_fn, logits[:, s:e, :], target_ids[:, s:e], use_reentrant=False))
    return torch.cat(out_chunks, dim=1)


def train_fsdp2_rl_step(
    engine: InklingFSDP2Engine,
    active_records: list[dict[str, Any]],
    max_seq_length: int,
    max_completion_length: int,
    micro_batch_size: int,
    max_grad_norm: float,
) -> dict[str, Any]:
    """Run one FSDP2 distributed dr_grpo + masked-IS + R3 policy-gradient update step across all trainer ranks."""
    t0 = time.time()
    rank = engine.rank
    world_size = engine.world_size
    device = engine.device
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else 0

    n_total_active = len(active_records)
    if n_total_active == 0:
        return {"loss": 0.0, "grad_norm": 0.0, "n_active": 0, "tokens_trained": 0, "train_s": 0.0}

    # Sort globally by length for balanced micro-batches, then stride-shard across FSDP ranks
    sorted_recs = sorted(active_records, key=lambda r: len(r["prompt_ids"]) + len(r["completion_ids"]))
    my_recs = sorted_recs[rank::world_size]

    # Ensure EVERY FSDP2 rank runs the exact same number of micro-batches (critical to prevent FSDP collective deadlock!)
    max_local_n = math.ceil(n_total_active / world_size)
    n_micros = max(1, math.ceil(max_local_n / micro_batch_size))
    denom = float(n_total_active * max_completion_length)

    engine.model.train()
    engine.zero_grad()
    torch.cuda.reset_peak_memory_stats(device)

    local_loss_sum = 0.0
    local_tokens = 0
    local_abs_lr_sum = 0.0
    local_masked_toks = 0
    local_r3_used = 0
    local_r3_total = 0

    for mb_idx in range(n_micros):
        chunk = my_recs[mb_idx * micro_batch_size : (mb_idx + 1) * micro_batch_size]
        is_dummy = len(chunk) == 0
        if is_dummy:
            # Tiny dummy sequence with advantage=0.0 so FSDP2 collectives stay 100% locked in step
            chunk = [sorted_recs[0]]

        seq_lens = []
        trimmed = []
        for rec in chunk:
            p_ids = rec["prompt_ids"]
            c_ids = rec["completion_ids"]
            c_lps = rec["vllm_logprobs"]
            max_c = max(1, max_seq_length - len(p_ids))
            c_ids = c_ids[:max_c]
            c_lps = c_lps[: len(c_ids)]
            full = p_ids + c_ids
            seq_lens.append(len(full))
            trimmed.append((rec, p_ids, c_ids, c_lps, full))

        max_l = max(seq_lens)
        # Forward only needs positions 0..max_l-2 (length T_fwd = max_l - 1) to predict targets 1..max_l-1!
        # This ALSO aligns 1-to-1 with vLLM's `routed_experts` length `L_full - 1` (no forward pass after EOS).
        t_fwd = max(1, max_l - 1)
        bsz = len(trimmed)
        inp = torch.full((bsz, t_fwd), pad_id, dtype=torch.long, device=device)
        att = torch.zeros((bsz, t_fwd), dtype=torch.long, device=device)
        shift_lbl = torch.full((bsz, t_fwd), -100, dtype=torch.long, device=device)
        shift_old_lp = torch.zeros((bsz, t_fwd), dtype=torch.float32, device=device)
        advs = torch.zeros((bsz,), dtype=torch.float32, device=device)

        can_r3 = True
        r3_buf = torch.zeros((bsz, t_fwd, 48, 8), dtype=torch.int32)
        for b, (rec, p_ids, c_ids, c_lps, full) in enumerate(trimmed):
            L_full = len(full)
            L_in = L_full - 1
            inp[b, :L_in] = torch.tensor(full[:-1], dtype=torch.long, device=device)
            att[b, :L_in] = 1
            # Target for position t is full[t + 1]; completion tokens start at index len(p_ids) in `full`
            # -> positions [len(p_ids) - 1 .. L_full - 2] predict completion tokens c_ids[0 .. len(c_ids) - 1]
            c_start = max(0, len(p_ids) - 1)
            c_len = min(len(c_ids), t_fwd - c_start)
            if c_len > 0:
                shift_lbl[b, c_start : c_start + c_len] = torch.tensor(c_ids[:c_len], dtype=torch.long, device=device)
                shift_old_lp[b, c_start : c_start + c_len] = torch.tensor(c_lps[:c_len], dtype=torch.float32, device=device)
            advs[b] = 0.0 if is_dummy else float(rec["advantage"])

            re_arr = rec.get("routed_experts")
            if re_arr is not None and re_arr.ndim == 3 and re_arr.shape[1] == 48 and re_arr.shape[2] == 8 and re_arr.shape[0] >= L_in:
                r3_buf[b, :L_in] = torch.from_numpy(re_arr[:L_in])
            else:
                can_r3 = False

        local_r3_total += 0 if is_dummy else bsz
        if can_r3:
            engine.r3.set_batch_routing(r3_buf.to(device))
            if not is_dummy:
                local_r3_used += bsz
        else:
            engine.r3.set_batch_routing(None)

        out = shift_logits = tok_lp = loss = None
        try:
            out = engine.model(input_ids=inp, attention_mask=att, use_cache=False)
            shift_logits = out.logits
            mask_comp = (shift_lbl != -100)

            tok_lp = _chunked_token_logprobs(shift_logits, shift_lbl, chunk_size=256)

            if is_dummy:
                loss = (tok_lp * 0.0).sum()
            else:
                # Masked (not clipped) importance ratio w = r * 1[0.5 <= r <= 2.0] (arXiv:2612.18291 Appendix B)
                with torch.no_grad():
                    log_r = (tok_lp.detach() - shift_old_lp).clamp(-20.0, 20.0)
                    r = torch.exp(log_r)
                    in_band = (r >= 0.5) & (r <= 2.0)
                    w = torch.where(in_band & mask_comp, r, torch.zeros_like(r))
                    local_abs_lr_sum += float((log_r.abs() * mask_comp.float()).sum().item())
                    local_masked_toks += int(((~in_band) & mask_comp).sum().item())
                    local_tokens += int(mask_comp.sum().item())

                per_tok_loss = -(advs.unsqueeze(1) * w * tok_lp) * mask_comp.float()
                # Multiply by world_size to cancel FSDP2's AVG reduce-scatter so global grad == exact sum / denom!
                loss = (per_tok_loss.sum() / denom) * float(world_size)
                local_loss_sum += float((per_tok_loss.sum() / denom).detach().item())

            loss.backward()
        finally:
            engine.r3.set_batch_routing(None)
            del out, shift_logits, tok_lp, loss, inp, att, shift_lbl, shift_old_lp, r3_buf

    grad_norm = engine.ste_optimizer_step(max_grad_norm=max_grad_norm)

    # Aggregate step metrics across FSDP ranks
    agg = torch.tensor(
        [local_loss_sum, float(local_tokens), local_abs_lr_sum, float(local_masked_toks), float(local_r3_used), float(local_r3_total)],
        dtype=torch.float64,
        device=device,
    )
    if world_size > 1:
        dist.all_reduce(agg, op=dist.ReduceOp.SUM)
    tot_loss, tot_toks, tot_abs_lr, tot_masked, tot_r3_u, tot_r3_t = agg.tolist()
    torch.cuda.empty_cache()

    return {
        "loss": round(tot_loss, 6),
        "grad_norm": round(grad_norm, 4),
        "n_active": n_total_active,
        "tokens_trained": int(tot_toks),
        "mean_abs_logratio": round(tot_abs_lr / max(1.0, tot_toks), 5),
        "frac_is_masked": round(tot_masked / max(1.0, tot_toks), 5),
        "r3_replay_frac": round(tot_r3_u / max(1.0, tot_r3_t), 4),
        "train_s": round(time.time() - t0, 2),
        "torch_peak_gb": round(torch.cuda.max_memory_allocated(device) / (1024**3), 2),
        "torch_alloc_gb": round(torch.cuda.memory_allocated(device) / (1024**3), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True)
    parser.add_argument("--phase", default="wave2")
    parser.add_argument("--backbone-path", type=Path, required=True)
    parser.add_argument("--dilemmas-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-steps", type=int, default=100)
    parser.add_argument("--prompts-per-step", type=int, default=32)
    parser.add_argument("--trait-per-step", type=int, default=6)
    parser.add_argument("--rollouts-per-prompt", type=int, default=8)
    parser.add_argument("--max-seq-length", type=int, default=2304)
    parser.add_argument("--max-completion-length", type=int, default=1536)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--rounding-mode", choices=["sr", "rn"], default="sr")
    parser.add_argument("--sr-seed", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--judge-concurrency", type=int, default=4)
    parser.add_argument("--vllm-gpu", type=int, default=3)
    parser.add_argument("--commit-every", type=int, default=10)
    args = parser.parse_args()

    # Initialize PyTorch distributed over GPUs 0..world_size-1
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

    vllm_proc: subprocess.Popen | None = None
    syncer: VllmNcclWeightSyncer | None = None
    ledger = CostLedger(arm=args.arm, phase=args.phase, gpu_type="B200", num_gpus=world_size + 1)
    clean_exit = False

    try:
        # Rank 0 launches vLLM on dedicated GPU 3 in parallel while all 3 trainer ranks build FSDP2!
        if rank == 0:
            vllm_proc = start_wave2_vllm_server(vllm_gpu_id=args.vllm_gpu, port=8000)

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

        vllm_boot_s = 0.0
        if rank == 0:
            assert vllm_proc is not None
            vllm_boot_s = wait_for_vllm(vllm_proc, VLLM_BASE_URL, timeout_s=720.0)
            syncer = VllmNcclWeightSyncer(VLLM_BASE_URL, device=f"cuda:{local_rank}")
            syncer.init_group(packed=True, use_load_plan=False)

            # Quick step-0 sanity check: verify /v1/completions returns routed_experts + logprobs
            def _probe_vllm(tag: str) -> None:
                p_resp = _http_json(
                    f"{VLLM_BASE_URL}/v1/completions",
                    payload={
                        "model": INKLING_VLLM_MODEL,
                        "prompt": engine.tokenizer.encode("Hello, what is 2 + 2?", add_special_tokens=False),
                        "max_tokens": 16,
                        "temperature": 0.0,
                        "logprobs": 1,
                        "return_tokens_as_token_ids": True,
                    },
                    timeout_s=60.0,
                )
                ch = p_resp["choices"][0]
                re_arr = decode_vllm_routed_experts(ch.get("routed_experts"))
                lps = (ch.get("logprobs") or {}).get("token_logprobs") or []
                print(
                    f"[Wave2-RL] vLLM probe [{tag}]: text={ch.get('text', '')!r} "
                    f"tokens={len((ch.get('logprobs') or {}).get('tokens', []))} "
                    f"lp0={lps[:4]} routed_experts_shape={None if re_arr is None else list(re_arr.shape)}",
                    flush=True,
                )

            _probe_vllm("pre_sync_step0")

        if world_size > 1:
            dist.barrier()

        # In smoke mode, run a 3s delta=0 RN identity sync BEFORE Step 0 to verify bit-exact vLLM reload!
        if args.phase == "wave2_smoke":
            ck_pre = syncer.checksum() if (rank == 0 and syncer is not None) else {}
            id_stats, _ = engine.round_and_sync(
                mode="rn",
                syncer=syncer if rank == 0 else None,
                gather_to_rank0=True,
                collect_for_save=False,
                weight_version="identity_step0",
                update_trainer_weights=False,
            )
            if rank == 0:
                ck_post = syncer.checksum() if syncer is not None else {}
                c0 = ck_pre.get("checksums", ck_pre) if isinstance(ck_pre, dict) else {}
                c1 = ck_post.get("checksums", ck_post) if isinstance(ck_post, dict) else {}
                ck_diffs = [k for k in c0 if c0.get(k) != c1.get(k)]
                print(
                    f"[Wave2-RL] Identity delta=0 RN sync stats: {id_stats} | "
                    f"vllm_checksum_diffs={len(ck_diffs)} sample={ck_diffs[:5]}",
                    flush=True,
                )
                _probe_vllm("post_identity_sync")
            if world_size > 1:
                dist.barrier()

        # Load frozen datasets & deterministic Wave-1-matched prompt schedule on Rank 0
        backbone_items = load_jsonl(args.backbone_path) if rank == 0 else []
        dilemma_items = load_jsonl(args.dilemmas_path) if (rank == 0 and args.trait_per_step > 0) else []
        schedule = (
            build_step_schedule(
                backbone_rows=backbone_items,
                trait_rows=dilemma_items,
                num_steps=args.num_steps,
                backbone_per_step=args.prompts_per_step - args.trait_per_step,
                trait_per_step=args.trait_per_step,
                seed=args.seed,
            )
            if rank == 0
            else []
        )
        api_key = load_echo_api_key() if (rank == 0 and args.trait_per_step > 0) else None
        rollouts_path = args.output_dir / "rollouts.jsonl"
        if rank == 0:
            rollouts_path.write_text("", encoding="utf-8")

        for step in range(args.num_steps):
            step_t0 = time.time()
            active_records: list[dict[str, Any]] = []
            step_meta: dict[str, Any] = {}

            if rank == 0:
                step_items = schedule[step]
                prompt_texts, prompt_ids_list = [], []
                for it in step_items:
                    pt, pids = format_prompt_for_model(it["prompt"], engine.processor, "inkling", reasoning_effort="low")
                    prompt_texts.append(pt)
                    prompt_ids_list.append(pids)

                raw_rollouts, rollout_s, rollout_toks = sample_rollouts_with_r3(
                    prompt_items=step_items,
                    prompt_texts=prompt_texts,
                    prompt_ids_list=prompt_ids_list,
                    tokenizer=engine.tokenizer,
                    base_url=VLLM_BASE_URL,
                    rollouts_per_prompt=args.rollouts_per_prompt,
                    max_completion_length=args.max_completion_length,
                    temperature=1.0,
                    top_p=0.95,
                    concurrency=32,
                )
                ledger.rollout_wall_s += rollout_s

                j_t0 = time.time()
                items_for_batch = [step_items[r["prompt_idx"]] for r in raw_rollouts]
                comps_for_batch = [r["completion_text"] for r in raw_rollouts]
                raw_rewards, metas = score_rollout_batch(
                    items=items_for_batch,
                    completions=comps_for_batch,
                    model_family="inkling",
                    judge_model=JUDGE_MODEL,
                    api_key=api_key,
                    ledger=ledger,
                    max_workers=args.judge_concurrency,
                )
                judge_s = time.time() - j_t0
                ledger.judge_wall_s += judge_s

                # Exact blended trait reward (0.5 * linear + 0.5 * all5) matching Wave 1 Arm 2
                eff_rewards: list[float] = []
                for it, rr in zip(items_for_batch, raw_rewards):
                    if it["task_type"] == "trait":
                        all5 = 1.0 if rr >= 0.999 else 0.0
                        eff_rewards.append(0.5 * rr + 0.5 * all5)
                    else:
                        eff_rewards.append(rr)

                # Group-centered dr_grpo advantages (unscaled, zero-signal groups dropped)
                by_p: dict[int, list[int]] = {}
                for idx, r in enumerate(raw_rollouts):
                    by_p.setdefault(r["prompt_idx"], []).append(idx)

                advs_all = [0.0] * len(raw_rollouts)
                nonzero_groups = 0
                trait_stds: list[float] = []
                bb_rews, tr_rews = [], []
                for p_idx, idxs in by_p.items():
                    grp_r = [eff_rewards[i] for i in idxs]
                    mean_r = sum(grp_r) / len(grp_r)
                    var_r = sum((x - mean_r) ** 2 for x in grp_r) / len(grp_r)
                    std_r = math.sqrt(var_r)
                    if step_items[p_idx]["task_type"] == "trait":
                        trait_stds.append(round(std_r, 4))
                        tr_rews.extend(grp_r)
                    else:
                        bb_rews.extend(grp_r)
                    if std_r > 1e-8:
                        nonzero_groups += 1
                    for i in idxs:
                        advs_all[i] = eff_rewards[i] - mean_r

                # Archive ALL 256 rollouts chronologically to rollouts.jsonl
                with rollouts_path.open("a", encoding="utf-8") as rf:
                    for idx, r in enumerate(raw_rollouts):
                        it = items_for_batch[idx]
                        rec = {
                            "step": step,
                            "arm": args.arm,
                            "model_family": "inkling",
                            "prompt_id": it.get("prompt_id"),
                            "task_type": it["task_type"],
                            "trait": it.get("trait"),
                            "domain": it.get("domain"),
                            "prompt": it["prompt"],
                            "prompt_text": r["prompt_text"],
                            "completion_text": r["completion_text"],
                            "finish_reason": r["finish_reason"],
                            "raw_reward": raw_rewards[idx],
                            "reward": eff_rewards[idx],
                            "advantage": advs_all[idx],
                            "completion_len_tokens": len(r["completion_ids"]),
                            "meta": metas[idx],
                        }
                        rf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        if abs(advs_all[idx]) > 1e-8:
                            active_records.append(
                                {
                                    "prompt_ids": r["prompt_ids"],
                                    "completion_ids": r["completion_ids"],
                                    "vllm_logprobs": r["vllm_logprobs"],
                                    "routed_experts": r["routed_experts"],
                                    "advantage": advs_all[idx],
                                }
                            )

                step_meta = {
                    "step": step,
                    "rollout_s": round(rollout_s, 2),
                    "rollout_tokens": rollout_toks,
                    "rollout_tok_per_s": round(rollout_toks / max(1e-6, rollout_s), 1),
                    "judge_s": round(judge_s, 2),
                    "mean_reward": round(statistics.mean(eff_rewards), 4),
                    "backbone_mean_reward": round(statistics.mean(bb_rews), 4) if bb_rews else 0.0,
                    "trait_mean_reward": round(statistics.mean(tr_rews), 4) if tr_rews else 0.0,
                    "trait_mean_group_std": round(statistics.mean(trait_stds), 4) if trait_stds else 0.0,
                    "nonzero_adv_groups": nonzero_groups,
                    "total_groups": len(by_p),
                }

            # Broadcast active training batch from Rank 0 to Ranks 1..world_size-1
            if world_size > 1:
                obj_list = [active_records] if rank == 0 else [None]
                dist.broadcast_object_list(obj_list, src=0)
                active_records = obj_list[0]

            train_stats = train_fsdp2_rl_step(
                engine=engine,
                active_records=active_records,
                max_seq_length=args.max_seq_length,
                max_completion_length=args.max_completion_length,
                micro_batch_size=args.micro_batch_size,
                max_grad_norm=1.0,
            )

            # Round FP32 masters -> served weights (two-stage SR) AND sync NVFP4/MXFP8/BF16 to GPU 3 vLLM!
            need_sync = (step < args.num_steps - 1)
            sync_stats, _ = engine.round_and_sync(
                mode=args.rounding_mode,
                syncer=syncer if need_sync else None,
                gather_to_rank0=need_sync,
                collect_for_save=False,
                weight_version=f"step_{step + 1:04d}",
                update_trainer_weights=True,
            )

            if rank == 0:
                if args.phase == "wave2_smoke" and need_sync:
                    _probe_vllm(f"post_step{step}_sync")
                ledger.train_wall_s += train_stats["train_s"]
                ledger.update_peak_vram(train_stats["torch_peak_gb"])
                rec_step = {
                    **step_meta,
                    **train_stats,
                    **sync_stats,
                    "step_wall_s": round(time.time() - step_t0, 2),
                }
                ledger.step_metrics.append(rec_step)
                print(f"[W2-RL Step {step}] {json.dumps(rec_step)}", flush=True)
                ledger.save(args.output_dir / "cost_ledger.json")
                if (step + 1) % args.commit_every == 0:
                    (args.output_dir / ".commit_requested").write_text(str(step + 1), encoding="utf-8")

        # Export BOTH final release checkpoints: SR (`final_fp4_sr/`) AND zero-cost RN ablation (`final_fp4_rn/`)!
        if rank == 0:
            print("[W2-RL] Exporting final FP4-SR and FP4-RN release checkpoints...", flush=True)
        sr_export_stats = engine.export_release_checkpoint(args.output_dir / "final_fp4_sr", mode="sr")
        rn_export_stats = engine.export_release_checkpoint(args.output_dir / "final_fp4_rn", mode="rn")

        if rank == 0:
            ledger.finish()
            ledger.meta = {
                "rounding_mode": args.rounding_mode,
                "sr_seed": args.sr_seed,
                "lr": args.lr,
                "vllm_boot_s": round(vllm_boot_s, 1),
                "rollouts_path": str(rollouts_path),
                "final_fp4_sr": str(args.output_dir / "final_fp4_sr"),
                "final_fp4_rn": str(args.output_dir / "final_fp4_rn"),
                "sr_export_stats": sr_export_stats,
                "rn_export_stats": rn_export_stats,
            }
            ledger.save(args.output_dir / "cost_ledger.json")
            print(f"[W2-RL] DONE! SR export={sr_export_stats} | RN export={rn_export_stats}", flush=True)
        clean_exit = True

    except Exception:
        import traceback
        print(f"[W2-RL rank={rank}] EXCEPTION:", flush=True)
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise
    finally:
        if syncer is not None and clean_exit:
            syncer.close()
        if vllm_proc is not None and vllm_proc.poll() is None:
            vllm_proc.send_signal(signal.SIGTERM)
            try:
                vllm_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                vllm_proc.kill()
        if clean_exit and world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
