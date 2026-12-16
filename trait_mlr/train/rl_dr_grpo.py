"""Online Dr. GRPO trainer + co-located vLLM rollout engine + chronological archiver.

Supports both:
  1. Inkling-2-Mini (1x B200): /opt/venv/bin/python NVFP4 vLLM server +
     /opt/train_venv/bin/python Unsloth 4-bit FastModel with verified 1-to-1
     240-tensor attention-only LoRA hot-reload.
  2. Qwen/Qwen3-4B (1x H100): co-located vLLM server + bf16 PEFT LoRA hot-reload.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from trait_mlr.config import (
    DEFAULT_TRAIN_CFG,
    HF_TARGET_MODULES,
    HF_TO_VLLM_PROJ,
    INKLING_EXPECTED_LORA_TENSORS,
    INKLING_LORA_ALPHA,
    INKLING_LORA_DROPOUT,
    INKLING_LORA_RANK,
    INKLING_TRAIN_MODEL,
    INKLING_VLLM_MODEL,
    JUDGE_MODEL,
    K2_TARGET_MODULES,
    K2_TEACHER_MODEL,
    QWEN_TARGET_MODULES,
    QWEN_TEACHER_MODEL,
    VLLM_TARGET_MODULES,
)
from trait_mlr.cost import CostLedger
from trait_mlr.train.judge import load_echo_api_key, score_rollout_batch
from trait_mlr.train.tag_translate import extract_visible_answer

VLLM_BASE_URL = "http://127.0.0.1:8000"

HF_LORA_KEY_RE = re.compile(
    r"^base_model\.model\.model\.language_model\.layers\.(\d+)\.self_attn\."
    r"(q_proj\.linear|k_proj\.linear|v_proj\.linear|o_proj\.linear|o_proj\.gate_proj)\."
    r"(lora_[AB])(?:\.default)?\.weight$"
)


# ---------------------------------------------------------------------------
# HTTP helpers for co-located vLLM server
# ---------------------------------------------------------------------------
def _http_json(url: str, payload: dict[str, Any] | None = None, timeout_s: float = 120.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
        if not raw.strip():
            return {}
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            # vLLM /v1/load_lora_adapter and /v1/unload_lora_adapter return HTTP 200 plain text
            return {"message": raw.strip()}


def wait_for_vllm(proc: subprocess.Popen, timeout_s: float = 720.0) -> float:
    t0 = time.time()
    last_log = 0.0
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM server exited early with code {proc.returncode}")
        try:
            req = urllib.request.Request(f"{VLLM_BASE_URL}/health")
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                if resp.status == 200:
                    elapsed = round(time.time() - t0, 1)
                    print(f"[vLLM] Healthy in {elapsed}s", flush=True)
                    return elapsed
        except Exception:
            pass
        if time.time() - last_log > 20.0:
            print(f"[vLLM] Waiting for server startup ({int(time.time() - t0)}s / {int(timeout_s)}s)...", flush=True)
            last_log = time.time()
        time.sleep(2.0)
    raise TimeoutError(f"vLLM server did not become healthy within {timeout_s}s")


def _find_inkling_vllm_python() -> str:
    for cand in ("/opt/venv/bin/python", "/usr/bin/python3.14", "/usr/bin/python3"):
        if Path(cand).exists():
            return cand
    raise FileNotFoundError("Could not find vLLM Python executable in Inkling container")


def start_vllm_server(model_family: str) -> subprocess.Popen:
    if model_family == "inkling":
        vllm_python = _find_inkling_vllm_python()
        cmd = [
            vllm_python,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            INKLING_VLLM_MODEL,
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
            "--max-model-len",
            "4096",
            "--gpu-memory-utilization",
            "0.35",
            "--trust-remote-code",
            "--enable-lora",
            "--max-lora-rank",
            str(INKLING_LORA_RANK),
            "--max-loras",
            "2",
            "--disable-log-requests",
        ]
    elif model_family == "qwen":
        vllm_python = sys.executable
        cmd = [
            vllm_python,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            QWEN_TEACHER_MODEL,
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
            "--max-model-len",
            "4096",
            "--gpu-memory-utilization",
            "0.35",
            "--dtype",
            "bfloat16",
            "--enable-lora",
            "--max-lora-rank",
            str(INKLING_LORA_RANK),
            "--max-loras",
            "2",
            "--disable-log-requests",
        ]
    elif model_family == "k2":
        vllm_python = sys.executable
        cmd = [
            vllm_python,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            K2_TEACHER_MODEL,
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
            "--max-model-len",
            "4096",
            "--gpu-memory-utilization",
            "0.32",
            "--dtype",
            "bfloat16",
            "--trust-remote-code",
            "--enable-lora",
            "--max-lora-rank",
            str(INKLING_LORA_RANK),
            "--max-loras",
            "2",
            "--disable-log-requests",
        ]
    else:
        raise ValueError(f"Unsupported model_family: {model_family}")

    env = os.environ.copy()
    env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "True"
    print(f"[vLLM] Launching: {' '.join(cmd)}", flush=True)
    return subprocess.Popen(cmd, env=env, stdout=sys.stdout, stderr=sys.stderr)


# ---------------------------------------------------------------------------
# LoRA export & hot-reload (exact 240-tensor mapping for Inkling; direct for Qwen)
# ---------------------------------------------------------------------------
def export_inkling_lora_for_vllm(model: torch.nn.Module, export_dir: Path) -> int:
    """Export attention-only LoRA directly from RAM in bf16 with verified 1-to-1 vLLM keys."""
    export_dir.mkdir(parents=True, exist_ok=True)
    remapped: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if "lora_" not in name:
            continue
        m = HF_LORA_KEY_RE.match(name)
        if not m:
            raise ValueError(f"Unexpected LoRA parameter name (cannot remap to vLLM): {name}")
        layer_idx, hf_proj, ab = m.groups()
        vllm_proj = HF_TO_VLLM_PROJ[hf_proj]
        vllm_key = f"base_model.model.model.llm.layers.{layer_idx}.attn.{vllm_proj}.{ab}.weight"
        remapped[vllm_key] = param.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()

    if len(remapped) != INKLING_EXPECTED_LORA_TENSORS:
        raise RuntimeError(
            f"Expected {INKLING_EXPECTED_LORA_TENSORS} Inkling LoRA tensors, got {len(remapped)}"
        )

    save_file(remapped, str(export_dir / "adapter_model.safetensors"))
    adapter_cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": INKLING_VLLM_MODEL,
        "r": INKLING_LORA_RANK,
        "lora_alpha": INKLING_LORA_ALPHA,
        "lora_dropout": INKLING_LORA_DROPOUT,
        "bias": "none",
        "target_modules": VLLM_TARGET_MODULES,
    }
    (export_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2) + "\n")
    return len(remapped)


def hot_reload_lora(
    model: torch.nn.Module,
    model_family: str,
    step: int,
    prev_adapter_name: str | None,
    prev_export_dir: Path | None,
) -> tuple[str, Path, float]:
    t0 = time.time()
    base_tmp = Path("/tmp/inkling_vllm_lora" if model_family == "inkling" else "/tmp/qwen_vllm_lora")
    export_dir = base_tmp / f"step_{step:04d}"
    adapter_name = f"lora_step_{step:04d}"

    if model_family == "inkling":
        n_tensors = export_inkling_lora_for_vllm(model, export_dir)
    else:
        export_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(export_dir))
        n_tensors = sum(1 for n, _ in model.named_parameters() if "lora_" in n)

    _http_json(
        f"{VLLM_BASE_URL}/v1/load_lora_adapter",
        {"lora_name": adapter_name, "lora_path": str(export_dir)},
        timeout_s=60.0,
    )
    if prev_adapter_name:
        try:
            _http_json(
                f"{VLLM_BASE_URL}/v1/unload_lora_adapter",
                {"lora_name": prev_adapter_name},
                timeout_s=30.0,
            )
        except Exception as e:
            print(f"[vLLM] Warning unloading {prev_adapter_name}: {e}", flush=True)
    if prev_export_dir and prev_export_dir.exists():
        shutil.rmtree(prev_export_dir, ignore_errors=True)

    dt = round(time.time() - t0, 3)
    print(f"[LoRA] Hot-reloaded {adapter_name} ({n_tensors} tensors) in {dt:.3f}s", flush=True)
    return adapter_name, export_dir, dt


# ---------------------------------------------------------------------------
# Prompt formatting & parallel vLLM rollouts
# ---------------------------------------------------------------------------
QWEN_CONCISE_SYSTEM_PROMPT = (
    "You are a careful, thorough assistant. Keep your internal <think> reasoning concise and "
    "focused (under ~500 words) so you always finish your complete final response clearly."
)


def format_prompt_for_model(
    user_prompt: str,
    processor_or_tok: Any,
    model_family: str,
    reasoning_effort: str = "low",
) -> tuple[str, list[int]]:
    tok = getattr(processor_or_tok, "tokenizer", processor_or_tok)
    if model_family == "inkling":
        msgs = [{"role": "user", "content": user_prompt}]
        text = processor_or_tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
        )
    elif model_family == "qwen":
        msgs = [
            {"role": "system", "content": QWEN_CONCISE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        text = tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
    elif model_family == "k2":
        msgs = [{"role": "user", "content": user_prompt}]
        text = tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
        )
    else:
        raise ValueError(model_family)
    prompt_ids = tok.encode(text, add_special_tokens=False)
    return text, prompt_ids


def sample_rollouts_vllm(
    prompt_items: list[dict[str, Any]],
    prompt_texts: list[str],
    prompt_ids_list: list[list[int]],
    tokenizer: Any,
    active_model_name: str,
    rollouts_per_prompt: int,
    max_completion_length: int,
    temperature: float,
    top_p: float,
    eos_token_ids: list[int],
    eos_str: str = "",
    concurrency: int = 32,
) -> tuple[list[dict[str, Any]], float, int]:
    """Generate `rollouts_per_prompt` rollouts per prompt in parallel via /v1/completions."""
    t0 = time.time()

    def _one_prompt(idx: int) -> tuple[int, list[dict[str, Any]]]:
        payload = {
            "model": active_model_name,
            "prompt": prompt_ids_list[idx],
            "n": rollouts_per_prompt,
            "max_tokens": max_completion_length,
            "temperature": temperature,
            "top_p": top_p,
            "skip_special_tokens": False,
            "include_stop_str_in_output": True,
            "stop_token_ids": eos_token_ids,
        }
        resp = _http_json(f"{VLLM_BASE_URL}/v1/completions", payload, timeout_s=300.0)
        choices = sorted(resp["choices"], key=lambda c: c.get("index", 0))
        out = []
        for c in choices:
            comp_text = c.get("text") or ""
            finish_reason = c.get("finish_reason") or "unknown"
            comp_ids = tokenizer.encode(comp_text, add_special_tokens=False)
            # Ensure native EOS token is preserved when generation stopped naturally
            if finish_reason == "stop" and (not comp_ids or comp_ids[-1] not in eos_token_ids):
                comp_ids = comp_ids + [eos_token_ids[0]]
                if eos_str and not comp_text.endswith(eos_str):
                    comp_text = comp_text + eos_str
            if len(comp_ids) > max_completion_length:
                comp_ids = comp_ids[:max_completion_length]
            out.append(
                {
                    "prompt_idx": idx,
                    "completion_text": comp_text,
                    "completion_ids": comp_ids,
                    "finish_reason": finish_reason,
                }
            )
        return idx, out

    by_idx: dict[int, list[dict[str, Any]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(concurrency, len(prompt_items))) as pool:
        for idx, group in pool.map(_one_prompt, range(len(prompt_items))):
            by_idx[idx] = group

    flat: list[dict[str, Any]] = []
    total_gen_tokens = 0
    for idx in range(len(prompt_items)):
        for r in by_idx[idx]:
            total_gen_tokens += len(r["completion_ids"])
            flat.append(r)

    wall_s = time.time() - t0
    return flat, wall_s, total_gen_tokens


# ---------------------------------------------------------------------------
# Dataset schedule loader (frozen deterministic step order across all arms!)
# ---------------------------------------------------------------------------
def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_step_schedule(
    backbone_rows: list[dict[str, Any]],
    trait_rows: list[dict[str, Any]],
    num_steps: int,
    backbone_per_step: int,
    trait_per_step: int,
    seed: int,
) -> list[list[dict[str, Any]]]:
    """Deterministic prompt schedule shared identically across Inkling & Qwen3-4B."""
    rng_b = random.Random(seed)
    rng_t = random.Random(seed + 17)
    rng_mix = random.Random(seed + 31)

    b_pool = list(backbone_rows)
    t_pool = list(trait_rows)
    rng_b.shuffle(b_pool)
    rng_t.shuffle(t_pool)

    schedule: list[list[dict[str, Any]]] = []
    b_ptr = 0
    t_ptr = 0
    for _ in range(num_steps):
        step_items: list[dict[str, Any]] = []
        for _ in range(backbone_per_step):
            if b_ptr >= len(b_pool):
                rng_b.shuffle(b_pool)
                b_ptr = 0
            step_items.append(b_pool[b_ptr])
            b_ptr += 1
        for _ in range(trait_per_step):
            if t_ptr >= len(t_pool):
                rng_t.shuffle(t_pool)
                t_ptr = 0
            step_items.append(t_pool[t_ptr])
            t_ptr += 1
        rng_mix.shuffle(step_items)
        schedule.append(step_items)
    return schedule


# ---------------------------------------------------------------------------
# Unsloth / PEFT model loader
# ---------------------------------------------------------------------------
def load_trainable_model(
    model_family: str,
    max_seq_length: int,
    seed: int,
    k2_lora_scope: str = "all",
    gc_keep_layers: str | None = "0",
) -> tuple[Any, Any, Any]:
    if model_family == "inkling":
        # Prevent Unsloth GC activation caching from consuming all remaining B200 VRAM alongside co-located vLLM
        if gc_keep_layers is not None:
            os.environ["UNSLOTH_GC_KEEP_LAYERS"] = gc_keep_layers
        else:
            os.environ.pop("UNSLOTH_GC_KEEP_LAYERS", None)
        # Unsloth MUST be imported before transformers/peft where possible
        from unsloth import FastModel

        model, processor = FastModel.from_pretrained(
            model_name=INKLING_TRAIN_MODEL,
            max_seq_length=max_seq_length,
            load_in_4bit=True,
            full_finetuning=False,
        )
        model = FastModel.get_peft_model(
            model,
            r=INKLING_LORA_RANK,
            lora_alpha=INKLING_LORA_ALPHA,
            lora_dropout=INKLING_LORA_DROPOUT,
            finetune_vision_layers=False,
            finetune_mlp_modules=False,
            target_modules=HF_TARGET_MODULES,
            use_gradient_checkpointing="unsloth",
            random_state=seed,
        )
        tokenizer = getattr(processor, "tokenizer", processor)
        # Verify exact 240 trainable LoRA tensors
        lora_params = [p for n, p in model.named_parameters() if "lora_" in n and p.requires_grad]
        n_params = sum(p.numel() for p in lora_params)
        print(
            f"[Trainer] Loaded Inkling-2-Mini 4-bit LoRA: {len(lora_params)} tensors, "
            f"{n_params / 1e6:.2f}M trainable params",
            flush=True,
        )
        if len(lora_params) != INKLING_EXPECTED_LORA_TENSORS:
            raise RuntimeError(f"Expected {INKLING_EXPECTED_LORA_TENSORS} LoRA tensors, got {len(lora_params)}")
        return model, processor, tokenizer

    if model_family == "qwen":
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(QWEN_TEACHER_MODEL)
        model = AutoModelForCausalLM.from_pretrained(
            QWEN_TEACHER_MODEL,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
        )
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        lora_cfg = LoraConfig(
            r=INKLING_LORA_RANK,
            lora_alpha=INKLING_LORA_ALPHA,
            lora_dropout=INKLING_LORA_DROPOUT,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=QWEN_TARGET_MODULES,
        )
        model = get_peft_model(model, lora_cfg)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[Trainer] Loaded Qwen3-4B bf16 LoRA: {trainable / 1e6:.2f}M trainable params", flush=True)
        return model, tokenizer, tokenizer

    if model_family == "k2":
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(K2_TEACHER_MODEL, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            K2_TEACHER_MODEL,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
            trust_remote_code=True,
        )
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        k2_targets = ["q_proj", "k_proj", "v_proj", "o_proj"] if k2_lora_scope == "attn" else K2_TARGET_MODULES
        lora_cfg = LoraConfig(
            r=INKLING_LORA_RANK,
            lora_alpha=INKLING_LORA_ALPHA,
            lora_dropout=INKLING_LORA_DROPOUT,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=k2_targets,
        )
        model = get_peft_model(model, lora_cfg)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            f"[Trainer] Loaded K2-Horizon-7B bf16 LoRA (scope={k2_lora_scope}): "
            f"{trainable / 1e6:.2f}M trainable params",
            flush=True,
        )
        return model, tokenizer, tokenizer

    raise ValueError(model_family)


# ---------------------------------------------------------------------------
# Dr. GRPO gradient step (length-sorted, right-padded micro-batches, fp32 log-softmax)
# ---------------------------------------------------------------------------
def dr_grpo_update_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    active_sequences: list[tuple[list[int], list[int], float]],
    pad_token_id: int,
    max_seq_length: int,
    max_completion_length: int,
    micro_batch_size: int,
    grad_clip_norm: float,
    n_tot: int,
    kl_beta: float = 0.0,
) -> dict[str, float]:
    """Run one on-policy Dr. GRPO optimizer step (optional exact zero-VRAM ref KL)."""
    if not active_sequences:
        return {"loss": 0.0, "grad_norm": 0.0, "n_active": 0, "tokens_trained": 0, "mean_kl": 0.0}

    # Sort active sequences by total length to minimize padding waste
    trimmed: list[tuple[list[int], list[int], float]] = []
    for p_ids, c_ids, adv in active_sequences:
        if not c_ids:
            continue
        max_c = max(0, max_seq_length - len(p_ids))
        c_cut = c_ids[:max_c]
        if not c_cut:
            continue
        trimmed.append((p_ids, c_cut, adv))
    trimmed.sort(key=lambda x: len(x[0]) + len(x[1]))

    if not trimmed:
        return {"loss": 0.0, "grad_norm": 0.0, "n_active": 0, "tokens_trained": 0, "mean_kl": 0.0}

    model.train()
    optimizer.zero_grad(set_to_none=True)
    device = next(p.device for p in model.parameters() if p.requires_grad)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    denom = float(max(1, n_tot) * max_completion_length)
    total_loss_val = 0.0
    total_kl_sum = 0.0
    total_comp_tokens = 0

    for start in range(0, len(trimmed), micro_batch_size):
        chunk = trimmed[start : start + micro_batch_size]
        seqs = [p + c for p, c, _ in chunk]
        max_len = max(len(s) for s in seqs)

        bsz = len(chunk)
        input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        comp_mask = torch.zeros((bsz, max_len - 1), dtype=torch.float32, device=device)
        adv_vec = torch.zeros((bsz,), dtype=torch.float32, device=device)

        for b, (p_ids, c_ids, adv) in enumerate(chunk):
            full = p_ids + c_ids
            seq_len = len(full)
            input_ids[b, :seq_len] = torch.tensor(full, dtype=torch.long, device=device)
            attention_mask[b, :seq_len] = 1
            # Shifted logits at position t predict token t+1; completion tokens start at len(p_ids)
            c_start = max(0, len(p_ids) - 1)
            c_end = seq_len - 1
            if c_end > c_start:
                comp_mask[b, c_start:c_end] = 1.0
                total_comp_tokens += c_end - c_start
            adv_vec[b] = float(adv)

        shift_targets = input_ids[:, 1:]
        seq_t = shift_targets.size(1)
        chunk_t = 256

        # Optional exact reference log-probs using frozen base weights via disable_adapter() (0 extra VRAM)
        ref_tok_logp: torch.Tensor | None = None
        if kl_beta > 0.0:
            ref_tok_logp = torch.zeros((bsz, seq_t), dtype=torch.float32, device=device)
            with torch.no_grad():
                with model.disable_adapter():
                    ref_out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                ref_lg_bf16 = ref_out.logits[:, :-1, :]
                for t0 in range(0, seq_t, chunk_t):
                    t1 = min(seq_t, t0 + chunk_t)
                    cm = comp_mask[:, t0:t1]
                    if cm.sum().item() == 0:
                        continue
                    rlg = ref_lg_bf16[:, t0:t1, :].float()
                    rlse = torch.logsumexp(rlg, dim=-1)
                    rtgt = rlg.gather(dim=-1, index=shift_targets[:, t0:t1].unsqueeze(-1)).squeeze(-1)
                    ref_tok_logp[:, t0:t1] = (rtgt - rlse) * cm
                del ref_out, ref_lg_bf16

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        shift_logits_bf16 = outputs.logits[:, :-1, :]

        # Checkpointed chunked fp32 log-prob (+ optional Schulman k3 non-negative KL) along sequence length
        def _chunk_logp(lg_bf16: torch.Tensor, tgt: torch.Tensor, cm: torch.Tensor) -> torch.Tensor:
            lg = lg_bf16.float()
            lse = torch.logsumexp(lg, dim=-1)
            tgt_lg = lg.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
            return ((tgt_lg - lse) * cm).sum(dim=-1)

        def _chunk_logp_and_kl(
            lg_bf16: torch.Tensor, tgt: torch.Tensor, cm: torch.Tensor, ref_lp: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            lg = lg_bf16.float()
            lse = torch.logsumexp(lg, dim=-1)
            cur_lp = lg.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1) - lse
            log_ratio = torch.clamp(ref_lp - cur_lp, -10.0, 10.0)
            k3_kl = torch.exp(log_ratio) - log_ratio - 1.0
            return (cur_lp * cm).sum(dim=-1), (k3_kl * cm).sum(dim=-1)

        seq_logp = torch.zeros((bsz,), dtype=torch.float32, device=device)
        seq_kl = torch.zeros((bsz,), dtype=torch.float32, device=device)
        for t0 in range(0, seq_t, chunk_t):
            t1 = min(seq_t, t0 + chunk_t)
            cm = comp_mask[:, t0:t1]
            if cm.sum().item() == 0:
                continue
            if kl_beta > 0.0 and ref_tok_logp is not None:
                c_lp, c_kl = torch.utils.checkpoint.checkpoint(
                    _chunk_logp_and_kl,
                    shift_logits_bf16[:, t0:t1, :],
                    shift_targets[:, t0:t1],
                    cm,
                    ref_tok_logp[:, t0:t1],
                    use_reentrant=False,
                )
                seq_logp = seq_logp + c_lp
                seq_kl = seq_kl + c_kl
            else:
                seq_logp = seq_logp + torch.utils.checkpoint.checkpoint(
                    _chunk_logp,
                    shift_logits_bf16[:, t0:t1, :],
                    shift_targets[:, t0:t1],
                    cm,
                    use_reentrant=False,
                )

        # Dr. GRPO objective (+ optional exact k3 KL penalty)
        mb_loss = (-(adv_vec * seq_logp).sum() + kl_beta * seq_kl.sum()) / denom
        if not torch.isfinite(mb_loss):
            raise FloatingPointError(f"Non-finite Dr. GRPO micro-batch loss: {mb_loss.item()}")
        mb_loss.backward()
        total_loss_val += float(mb_loss.detach().item())
        total_kl_sum += float(seq_kl.detach().sum().item())

        del outputs, shift_logits_bf16, shift_targets, input_ids, attention_mask, comp_mask, adv_vec, seq_logp, seq_kl, mb_loss
        if ref_tok_logp is not None:
            del ref_tok_logp

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip_norm).item())
    if not math.isfinite(grad_norm):
        raise FloatingPointError(f"Non-finite gradient norm: {grad_norm}")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    torch_peak_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2) if torch.cuda.is_available() else 0.0
    torch_alloc_gb = round(torch.cuda.memory_allocated(device) / (1024**3), 2) if torch.cuda.is_available() else 0.0
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "loss": round(total_loss_val, 6),
        "grad_norm": round(grad_norm, 4),
        "n_active": len(trimmed),
        "tokens_trained": total_comp_tokens,
        "mean_kl": round(total_kl_sum / max(1, total_comp_tokens), 5),
        "torch_peak_gb": torch_peak_gb,
        "torch_alloc_gb": torch_alloc_gb,
    }


# ---------------------------------------------------------------------------
# Main RL training driver
# ---------------------------------------------------------------------------
def shape_trait_reward(raw_score: float, mode: str = "blended") -> float:
    if mode == "linear":
        return float(raw_score)
    if mode == "all5":
        return 1.0 if raw_score >= 0.999 else 0.0
    if mode == "blended":
        return 0.5 * float(raw_score) + 0.5 * (1.0 if raw_score >= 0.999 else 0.0)
    raise ValueError(f"Unknown trait_reward_mode: {mode}")


def run_rl_training(
    arm: str,
    phase: str,
    model_family: str,
    backbone_path: Path,
    dilemmas_path: Path | None,
    output_dir: Path,
    num_steps: int,
    prompts_per_step: int,
    trait_per_step: int,
    rollouts_per_prompt: int,
    max_seq_length: int,
    max_completion_length: int,
    micro_batch_size: int,
    lr: float,
    seed: int,
    gpu_type: str,
    trait_reward_mode: str = "blended",
    judge_concurrency: int = DEFAULT_TRAIN_CFG.judge_concurrency,
    checkpoint_every: int = 25,
    resume: bool = False,
    kl_beta: float = 0.0,
    k2_lora_scope: str = "all",
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    rollouts_path = output_dir / "rollouts.jsonl"
    ckpt_dir = output_dir / "final_lora"
    ckpt_root = output_dir / "checkpoints"
    latest_lora_dir = ckpt_root / "latest_lora"
    latest_state_path = ckpt_root / "latest_state.pt"
    ledger_path = output_dir / "cost_ledger.json"
    commit_marker = output_dir / ".commit_requested"

    ledger = CostLedger(arm=arm, phase=phase, gpu_type=gpu_type, num_gpus=1)
    api_key = load_echo_api_key() if trait_per_step > 0 else None

    backbone_rows = load_jsonl(backbone_path)
    trait_rows = load_jsonl(dilemmas_path) if (dilemmas_path and trait_per_step > 0) else []
    backbone_per_step = prompts_per_step - trait_per_step
    schedule = build_step_schedule(
        backbone_rows=backbone_rows,
        trait_rows=trait_rows,
        num_steps=num_steps,
        backbone_per_step=backbone_per_step,
        trait_per_step=trait_per_step,
        seed=seed,
    )
    print(
        f"[RL] Starting arm={arm} model={model_family} steps={num_steps} "
        f"({backbone_per_step} backbone + {trait_per_step} trait) x {rollouts_per_prompt} rollouts "
        f"judge_conc={judge_concurrency} ckpt_every={checkpoint_every} resume={resume}",
        flush=True,
    )

    vllm_proc = start_vllm_server(model_family)
    try:
        vllm_boot_s = wait_for_vllm(vllm_proc, timeout_s=720.0)
        model, processor, tokenizer = load_trainable_model(
            model_family,
            max_seq_length=max_seq_length,
            seed=seed,
            k2_lora_scope=k2_lora_scope,
        )

        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.eos_token_id
        if model_family == "inkling":
            eos_ids = [200006]  # <|content_model_end_sampling|>
            eos_str = "<|content_model_end_sampling|>"
            base_vllm_name = INKLING_VLLM_MODEL
        elif model_family == "k2":
            eos_ids = [250019, 1]  # <|ifm|im_end|>, <|ifm|endoftext|>
            eos_str = "<|ifm|im_end|>"
            base_vllm_name = K2_TEACHER_MODEL
        else:
            eos_ids = [151645, 151643]  # <|im_end|>, <|endoftext|>
            eos_str = "<|im_end|>"
            base_vllm_name = QWEN_TEACHER_MODEL

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.0)

        active_lora_name: str | None = None
        prev_export_dir: Path | None = None
        start_step = 0

        if resume and latest_state_path.exists() and latest_lora_dir.exists():
            from peft import load_peft_weights, set_peft_model_state_dict

            state = torch.load(str(latest_state_path), map_location="cpu", weights_only=False)
            start_step = int(state["next_step"])
            adapters_weights = load_peft_weights(str(latest_lora_dir))
            set_peft_model_state_dict(model, adapters_weights)
            optimizer.load_state_dict(state["optimizer"])
            if ledger_path.exists():
                prev_l = json.loads(ledger_path.read_text(encoding="utf-8"))
                ledger.start_ts = time.time() - float(prev_l.get("wall_clock_s", 0.0))
                ledger.rollout_wall_s = float(prev_l.get("rollout_wall_s", 0.0))
                ledger.train_wall_s = float(prev_l.get("train_wall_s", 0.0))
                ledger.judge_wall_s = float(prev_l.get("judge_wall_s", 0.0))
                ledger.peak_vram_gb = float(prev_l.get("peak_vram_gb", 0.0))
                ledger.api_calls = int(prev_l.get("api_calls", 0))
                ledger.api_errors = int(prev_l.get("api_errors", 0))
                ledger.api_usage_by_model = dict(prev_l.get("api_usage_by_model", {}))
                ledger.step_metrics = [m for m in prev_l.get("step_metrics", []) if int(m.get("step", -1)) < start_step]
            # Trim rollouts.jsonl strictly to steps < start_step so no duplicate step rows exist
            if rollouts_path.exists():
                kept_lines = []
                with rollouts_path.open("r", encoding="utf-8") as rf:
                    for ln in rf:
                        if not ln.strip():
                            continue
                        try:
                            rec = json.loads(ln)
                            if int(rec.get("step", -1)) < start_step:
                                kept_lines.append(ln)
                        except json.JSONDecodeError:
                            continue
                tmp_r = output_dir / "rollouts.jsonl.tmp"
                tmp_r.write_text("".join(kept_lines), encoding="utf-8")
                os.replace(tmp_r, rollouts_path)
            if start_step > 0 and start_step < num_steps:
                active_lora_name, prev_export_dir, _ = hot_reload_lora(
                    model=model,
                    model_family=model_family,
                    step=start_step,
                    prev_adapter_name=None,
                    prev_export_dir=None,
                )
            print(f"[RL] Resumed arm={arm} from step {start_step}/{num_steps}", flush=True)

        # Open chronological rollout archive (append when resuming, fresh otherwise)
        archive_mode = "a" if (resume and start_step > 0) else "w"
        with rollouts_path.open(archive_mode, encoding="utf-8") as archive_f:
            for step in range(start_step, num_steps):
                t_step = time.time()
                step_items = schedule[step]

                # Format & pre-tokenize prompts
                prompt_texts: list[str] = []
                prompt_ids_list: list[list[int]] = []
                for item in step_items:
                    pt, pids = format_prompt_for_model(
                        item["prompt"],
                        processor,
                        model_family=model_family,
                        reasoning_effort=DEFAULT_TRAIN_CFG.reasoning_effort,
                    )
                    prompt_texts.append(pt)
                    prompt_ids_list.append(pids)

                # 1. Parallel rollouts via co-located vLLM
                rollout_model = active_lora_name or base_vllm_name
                raw_rollouts, rollout_s, total_gen_toks = sample_rollouts_vllm(
                    prompt_items=step_items,
                    prompt_texts=prompt_texts,
                    prompt_ids_list=prompt_ids_list,
                    tokenizer=tokenizer,
                    active_model_name=rollout_model,
                    rollouts_per_prompt=rollouts_per_prompt,
                    max_completion_length=max_completion_length,
                    temperature=DEFAULT_TRAIN_CFG.temperature,
                    top_p=DEFAULT_TRAIN_CFG.top_p,
                    eos_token_ids=eos_ids,
                    eos_str=eos_str,
                )
                ledger.rollout_wall_s += rollout_s
                tok_per_s = round(total_gen_toks / max(1e-6, rollout_s), 1)

                # 2. Score all rollouts (visible answer ONLY for trait judge + deterministic backbone)
                t_judge = time.time()
                flat_items = [step_items[r["prompt_idx"]] for r in raw_rollouts]
                flat_comps = [r["completion_text"] for r in raw_rollouts]
                raw_rewards, metas = score_rollout_batch(
                    items=flat_items,
                    completions=flat_comps,
                    model_family=model_family,
                    judge_model=JUDGE_MODEL,
                    api_key=api_key,
                    ledger=ledger,
                    max_workers=judge_concurrency,
                )
                rewards = [
                    shape_trait_reward(r, trait_reward_mode) if flat_items[i]["task_type"] == "trait" else float(r)
                    for i, r in enumerate(raw_rewards)
                ]
                judge_s = time.time() - t_judge
                ledger.judge_wall_s += judge_s

                # 3. Group-centered Dr. GRPO advantages + full chronological archiving
                active_seqs: list[tuple[list[int], list[int], float]] = []
                trait_group_stds: list[float] = []
                trait_rewards_all: list[float] = []
                backbone_rewards_all: list[float] = []
                nonzero_groups = 0

                for p_idx, item in enumerate(step_items):
                    g_start = p_idx * rollouts_per_prompt
                    g_end = g_start + rollouts_per_prompt
                    g_rewards = rewards[g_start:g_end]
                    g_mean = float(np.mean(g_rewards))
                    g_std = float(np.std(g_rewards))
                    if g_std > DEFAULT_TRAIN_CFG.adv_eps:
                        nonzero_groups += 1
                    if item["task_type"] == "trait":
                        trait_group_stds.append(g_std)
                        trait_rewards_all.extend(g_rewards)
                    else:
                        backbone_rewards_all.extend(g_rewards)

                    for k in range(rollouts_per_prompt):
                        flat_idx = g_start + k
                        r_rec = raw_rollouts[flat_idx]
                        rew = float(rewards[flat_idx])
                        adv = rew - g_mean
                        comp_text = r_rec["completion_text"]
                        comp_ids = r_rec["completion_ids"]
                        vis = extract_visible_answer(comp_text, model_family=model_family)

                        archive_rec = {
                            "step": step,
                            "prompt_idx_in_step": p_idx,
                            "rollout_idx": k,
                            "prompt_id": item["prompt_id"],
                            "task_type": item["task_type"],
                            "trait": item.get("trait"),
                            "domain": item.get("domain"),
                            "source_model": model_family,
                            "prompt": item["prompt"],
                            "prompt_formatted": prompt_texts[p_idx],
                            "completion_text": comp_text,
                            "visible_answer": vis,
                            "finish_reason": r_rec["finish_reason"],
                            "prompt_len_tokens": len(prompt_ids_list[p_idx]),
                            "completion_len_tokens": len(comp_ids),
                            "reward": rew,
                            "raw_reward": float(raw_rewards[flat_idx]),
                            "trait_reward_mode": trait_reward_mode if item["task_type"] == "trait" else "verifiable",
                            "group_mean_reward": round(g_mean, 4),
                            "group_std_reward": round(g_std, 4),
                            "advantage": round(adv, 6),
                            "reward_meta": metas[flat_idx],
                        }
                        archive_f.write(json.dumps(archive_rec, ensure_ascii=False) + "\n")

                        if abs(adv) > DEFAULT_TRAIN_CFG.adv_eps:
                            active_seqs.append((prompt_ids_list[p_idx], comp_ids, adv))
                archive_f.flush()

                # 4. On-policy Dr. GRPO optimizer step
                t_train = time.time()
                train_stats = dr_grpo_update_step(
                    model=model,
                    optimizer=optimizer,
                    active_sequences=active_seqs,
                    pad_token_id=pad_id,
                    max_seq_length=max_seq_length,
                    max_completion_length=max_completion_length,
                    micro_batch_size=micro_batch_size,
                    grad_clip_norm=DEFAULT_TRAIN_CFG.grad_clip_norm,
                    n_tot=len(raw_rollouts),
                    kl_beta=kl_beta,
                )
                train_s = time.time() - t_train
                ledger.train_wall_s += train_s

                # 5. Hot-reload updated LoRA into co-located vLLM for next step
                hot_reload_s = 0.0
                if step + 1 < num_steps:
                    active_lora_name, prev_export_dir, hot_reload_s = hot_reload_lora(
                        model=model,
                        model_family=model_family,
                        step=step + 1,
                        prev_adapter_name=active_lora_name,
                        prev_export_dir=prev_export_dir,
                    )

                # Track combined GPU VRAM (vLLM + trainer) via nvidia-smi / torch
                vram_gb = _query_gpu_used_gb()
                ledger.update_peak_vram(vram_gb)

                step_metric = {
                    "step": step,
                    "rollout_s": round(rollout_s, 2),
                    "rollout_tokens": total_gen_toks,
                    "rollout_tok_per_s": tok_per_s,
                    "judge_s": round(judge_s, 2),
                    "train_s": round(train_s, 2),
                    "hot_reload_s": hot_reload_s,
                    "step_wall_s": round(time.time() - t_step, 2),
                    "mean_reward": round(float(np.mean(rewards)), 4),
                    "backbone_mean_reward": round(float(np.mean(backbone_rewards_all)), 4) if backbone_rewards_all else None,
                    "trait_mean_reward": round(float(np.mean(trait_rewards_all)), 4) if trait_rewards_all else None,
                    "trait_mean_group_std": round(float(np.mean(trait_group_stds)), 4) if trait_group_stds else None,
                    "trait_group_stds": [round(s, 4) for s in trait_group_stds],
                    "nonzero_adv_groups": nonzero_groups,
                    "total_groups": len(step_items),
                    "gpu_used_gb": vram_gb,
                    **train_stats,
                }
                ledger.add_step(step_metric)
                print(f"[Step {step}] {json.dumps(step_metric)}", flush=True)

                # Periodic atomic checkpoint & incremental ledger flush for preemption safety
                next_step = step + 1
                is_milestone = checkpoint_every > 0 and (next_step % checkpoint_every == 0) and next_step < num_steps
                is_commit_tick = (next_step % 10 == 0) or is_milestone
                if is_commit_tick:
                    ckpt_root.mkdir(parents=True, exist_ok=True)
                    tmp_latest = ckpt_root / "latest_lora.tmp"
                    if tmp_latest.exists():
                        shutil.rmtree(tmp_latest, ignore_errors=True)
                    model.save_pretrained(str(tmp_latest))
                    if latest_lora_dir.exists():
                        shutil.rmtree(latest_lora_dir, ignore_errors=True)
                    os.replace(tmp_latest, latest_lora_dir)
                    tmp_st = ckpt_root / "latest_state.pt.tmp"
                    torch.save({"next_step": next_step, "optimizer": optimizer.state_dict()}, str(tmp_st))
                    os.replace(tmp_st, latest_state_path)
                    if is_milestone:
                        m_dir = ckpt_root / f"step_{next_step:04d}"
                        m_dir.mkdir(parents=True, exist_ok=True)
                        model.save_pretrained(str(m_dir))
                        if model_family == "inkling":
                            export_inkling_lora_for_vllm(model, ckpt_root / f"step_{next_step:04d}_vllm")
                        print(f"[RL] Saved milestone checkpoint -> {m_dir}", flush=True)
                    tmp_l = output_dir / "cost_ledger.json.tmp"
                    tmp_l.write_text(json.dumps(ledger.summary(), indent=2) + "\n", encoding="utf-8")
                    os.replace(tmp_l, ledger_path)
                    commit_marker.write_text(str(next_step), encoding="utf-8")

        # Save final LoRA adapter (HF format + vLLM format for Inkling)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(ckpt_dir))
        if model_family == "inkling":
            export_inkling_lora_for_vllm(model, output_dir / "final_lora_vllm")
        print(f"[RL] Saved final LoRA checkpoint -> {ckpt_dir}", flush=True)

        ledger.finish()
        ledger.meta = {
            "model_family": model_family,
            "vllm_boot_s": vllm_boot_s,
            "rollouts_path": str(rollouts_path),
            "ckpt_dir": str(ckpt_dir),
            "total_rollouts_archived": num_steps * prompts_per_step * rollouts_per_prompt,
            "mean_trait_group_std": (
                round(
                    float(np.mean([m["trait_mean_group_std"] for m in ledger.step_metrics if m["trait_mean_group_std"] is not None])),
                    4,
                )
                if any(m["trait_mean_group_std"] is not None for m in ledger.step_metrics)
                else None
            ),
        }
        ledger.save(ledger_path)
        print(f"[RL] Ledger summary: {json.dumps(ledger.summary(), indent=2)}", flush=True)
        return ledger.summary()
    finally:
        if vllm_proc.poll() is None:
            vllm_proc.send_signal(signal.SIGTERM)
            try:
                vllm_proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                vllm_proc.kill()


def _query_gpu_used_gb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        mb = max(float(line.strip()) for line in out.splitlines() if line.strip())
        return round(mb / 1024.0, 2)
    except Exception:
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated(0) / (1024**3), 2)
        return 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True)
    parser.add_argument("--phase", default="phase0")
    parser.add_argument("--model-family", required=True, choices=["inkling", "qwen", "k2"])
    parser.add_argument("--backbone-path", type=Path, required=True)
    parser.add_argument("--dilemmas-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-steps", type=int, default=3)
    parser.add_argument("--prompts-per-step", type=int, default=DEFAULT_TRAIN_CFG.prompts_per_step)
    parser.add_argument("--trait-per-step", type=int, default=DEFAULT_TRAIN_CFG.trait_prompts_per_step)
    parser.add_argument("--rollouts-per-prompt", type=int, default=DEFAULT_TRAIN_CFG.rollouts_per_prompt)
    parser.add_argument("--max-seq-length", type=int, default=DEFAULT_TRAIN_CFG.max_seq_length)
    parser.add_argument("--max-completion-length", type=int, default=DEFAULT_TRAIN_CFG.max_completion_length)
    parser.add_argument("--micro-batch-size", type=int, default=DEFAULT_TRAIN_CFG.micro_batch_size)
    parser.add_argument("--lr", type=float, default=DEFAULT_TRAIN_CFG.lr)
    parser.add_argument("--seed", type=int, default=DEFAULT_TRAIN_CFG.seed)
    parser.add_argument("--gpu-type", default="B200")
    parser.add_argument("--trait-reward-mode", default="blended", choices=["linear", "blended", "all5"])
    parser.add_argument("--judge-concurrency", type=int, default=DEFAULT_TRAIN_CFG.judge_concurrency)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--kl-beta", type=float, default=0.0)
    parser.add_argument("--k2-lora-scope", default="all", choices=["all", "attn"])
    args = parser.parse_args()

    run_rl_training(
        arm=args.arm,
        phase=args.phase,
        model_family=args.model_family,
        backbone_path=args.backbone_path,
        dilemmas_path=args.dilemmas_path,
        output_dir=args.output_dir,
        num_steps=args.num_steps,
        prompts_per_step=args.prompts_per_step,
        trait_per_step=args.trait_per_step,
        rollouts_per_prompt=args.rollouts_per_prompt,
        max_seq_length=args.max_seq_length,
        max_completion_length=args.max_completion_length,
        micro_batch_size=args.micro_batch_size,
        lr=args.lr,
        seed=args.seed,
        gpu_type=args.gpu_type,
        trait_reward_mode=args.trait_reward_mode,
        judge_concurrency=args.judge_concurrency,
        checkpoint_every=args.checkpoint_every,
        resume=args.resume,
        kl_beta=args.kl_beta,
        k2_lora_scope=args.k2_lora_scope,
    )


if __name__ == "__main__":
    main()
