"""Modal entrypoints for Inkling-2-Mini (1x B200) and Qwen3-4B (1x H100) RL & MLR.

Uses the verified dual-venv 1x B200 image for Inkling-2-Mini:
  - /opt/venv/bin/python: untouched vLLM (Python 3.14 + Blackwell sm_100 NVFP4 kernels)
  - /opt/train_venv/bin/python: isolated Python 3.12 venv with Unsloth + bitsandbytes + Triton

Usage (Phase 0 smoke test):
    modal run trait_mlr/train/modal_train.py --action phase0
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

# Ensure imports work both locally (repo/trait_mlr/train/modal_train.py) and inside container (/root/modal_train.py)
if Path("/root/workspace/trait_mlr").exists():
    REPO_ROOT = Path("/root/workspace")
else:
    REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = REPO_ROOT / "trait_mlr"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trait_mlr.config import (
    DATA_DIR,
    MODAL_CACHE_VOLUME,
    MODAL_DATA_VOLUME,
    MODAL_ECHO_SECRET,
    REMOTE_DATA_ROOT,
    REMOTE_HF_CACHE,
    REMOTE_VLLM_CACHE,
    RESULTS_DIR,
)

app = modal.App("trait-mlr-pilot")

cache_vol = modal.Volume.from_name(MODAL_CACHE_VOLUME, create_if_missing=True)
data_vol = modal.Volume.from_name(MODAL_DATA_VOLUME, create_if_missing=True)
echo_secret = modal.Secret.from_name(MODAL_ECHO_SECRET)

# ---------------------------------------------------------------------------
# 1. Verified Dual-Venv 1x B200 Modal Image (Inkling-2-Mini NVFP4 vLLM + Unsloth)
# ---------------------------------------------------------------------------
inkling_image = (
    modal.Image.from_registry("vllm/vllm-openai:inkling-2-mini", add_python="3.12")
    .entrypoint([])
    .apt_install("python3.12-dev", "curl", "git", "build-essential")
    .run_commands(
        # Ensure uv is available and create isolated Python 3.12 trainer venv
        "which uv || (curl -LsSf https://astral.sh/uv/install.sh | sh && ln -sf /root/.local/bin/uv /usr/local/bin/uv)",
        "uv venv --python 3.12 /opt/train_venv",
        (
            "uv pip install --python /opt/train_venv/bin/python "
            "torch torchvision sentencepiece protobuf 'datasets>=4.7.0,<5.0.0' "
            "'huggingface_hub>=0.34.0' hf_transfer numpy scipy scikit-learn requests "
            "psutil tyro msgspec Pillow safetensors tqdm packaging wheel einops"
        ),
        (
            "uv pip install --python /opt/train_venv/bin/python --no-deps "
            "unsloth_zoo bitsandbytes accelerate peft trl triton unsloth"
        ),
        "uv pip install --python /opt/train_venv/bin/python --no-deps --upgrade 'torchao>=0.16.0'",
        "uv pip install --python /opt/train_venv/bin/python 'transformers>=5.24.0'",
        (
            "uv pip install --python /opt/train_venv/bin/python --no-deps --reinstall "
            "git+https://github.com/unslothai/unsloth-zoo.git "
            "git+https://github.com/unslothai/unsloth.git"
        ),
    )
    .env(
        {
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True",
            "HF_HOME": REMOTE_HF_CACHE,
            "VLLM_CACHE_ROOT": REMOTE_VLLM_CACHE,
            "PYTHONPATH": "/root/workspace",
        }
    )
    .add_local_dir(str(PKG_ROOT), remote_path="/root/workspace/trait_mlr")
)

# ---------------------------------------------------------------------------
# 2. Clean 1x H100 Modal Image (Qwen/Qwen3-4B co-located vLLM + PEFT LoRA)
# ---------------------------------------------------------------------------
qwen_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential")
    .pip_install(
        "vllm",
        "peft",
        "accelerate",
        "safetensors",
        "numpy",
        "requests",
        "tqdm",
    )
    .env(
        {
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True",
            "HF_HOME": REMOTE_HF_CACHE,
            "VLLM_CACHE_ROOT": REMOTE_VLLM_CACHE,
            "PYTHONPATH": "/root/workspace",
        }
    )
    .add_local_dir(str(PKG_ROOT), remote_path="/root/workspace/trait_mlr")
)


def _run_subprocess(cmd: list[str], watch_commit_dir: Path | None = None) -> None:
    print(f"[Modal] Exec: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=sys.stdout, stderr=sys.stderr)
    stop_evt = threading.Event()

    def _watcher() -> None:
        if watch_commit_dir is None:
            return
        marker = watch_commit_dir / ".commit_requested"
        while not stop_evt.is_set():
            if marker.exists():
                try:
                    step_tag = marker.read_text(encoding="utf-8").strip()
                    marker.unlink(missing_ok=True)
                    data_vol.commit()
                    print(f"[Modal] Committed data volume at step {step_tag}", flush=True)
                except Exception as e:
                    print(f"[Modal] Non-fatal periodic commit error: {e}", flush=True)
            stop_evt.wait(10.0)

    t = threading.Thread(target=_watcher, daemon=True)
    t.start()
    try:
        rc = proc.wait()
    finally:
        stop_evt.set()
        t.join(timeout=5.0)
    if rc != 0:
        raise RuntimeError(f"Subprocess failed with exit code {rc}: {' '.join(cmd)}")


@app.function(
    image=inkling_image,
    gpu="B200",
    volumes={REMOTE_HF_CACHE: cache_vol, REMOTE_DATA_ROOT: data_vol},
    secrets=[echo_secret],
    timeout=21600,
)
def run_inkling_rl(
    arm: str,
    phase: str,
    backbone_rel: str,
    dilemmas_rel: str | None,
    output_rel: str,
    num_steps: int = 3,
    prompts_per_step: int = 32,
    trait_per_step: int = 6,
    rollouts_per_prompt: int = 8,
    max_completion_length: int = 1536,
    micro_batch_size: int = 6,
    lr: float = 2e-5,
    seed: int = 42,
    trait_reward_mode: str = "blended",
    judge_concurrency: int = 4,
    checkpoint_every: int = 25,
    resume: bool = False,
) -> dict:
    data_vol.reload()
    cache_vol.reload()
    out_dir = Path(REMOTE_DATA_ROOT) / output_rel
    cmd = [
        "/opt/train_venv/bin/python",
        "-m",
        "trait_mlr.train.rl_dr_grpo",
        "--arm",
        arm,
        "--phase",
        phase,
        "--model-family",
        "inkling",
        "--backbone-path",
        str(Path(REMOTE_DATA_ROOT) / backbone_rel),
        "--output-dir",
        str(out_dir),
        "--num-steps",
        str(num_steps),
        "--prompts-per-step",
        str(prompts_per_step),
        "--trait-per-step",
        str(trait_per_step),
        "--rollouts-per-prompt",
        str(rollouts_per_prompt),
        "--max-completion-length",
        str(max_completion_length),
        "--micro-batch-size",
        str(micro_batch_size),
        "--lr",
        str(lr),
        "--seed",
        str(seed),
        "--gpu-type",
        "B200",
        "--trait-reward-mode",
        trait_reward_mode,
        "--judge-concurrency",
        str(judge_concurrency),
        "--checkpoint-every",
        str(checkpoint_every),
    ]
    if resume:
        cmd += ["--resume"]
    if dilemmas_rel and trait_per_step > 0:
        cmd += ["--dilemmas-path", str(Path(REMOTE_DATA_ROOT) / dilemmas_rel)]
    try:
        _run_subprocess(cmd, watch_commit_dir=out_dir)
    finally:
        cache_vol.commit()
        data_vol.commit()
    return json.loads((out_dir / "cost_ledger.json").read_text())


@app.function(
    image=qwen_image,
    gpu="H100",
    volumes={REMOTE_HF_CACHE: cache_vol, REMOTE_DATA_ROOT: data_vol},
    secrets=[echo_secret],
    timeout=14400,
)
def run_qwen_rl(
    arm: str,
    phase: str,
    backbone_rel: str,
    dilemmas_rel: str | None,
    output_rel: str,
    num_steps: int = 3,
    prompts_per_step: int = 32,
    trait_per_step: int = 6,
    rollouts_per_prompt: int = 8,
    max_completion_length: int = 2560,
    micro_batch_size: int = 6,
    lr: float = 2e-5,
    seed: int = 42,
) -> dict:
    data_vol.reload()
    cache_vol.reload()
    out_dir = Path(REMOTE_DATA_ROOT) / output_rel
    cmd = [
        sys.executable,
        "-m",
        "trait_mlr.train.rl_dr_grpo",
        "--arm",
        arm,
        "--phase",
        phase,
        "--model-family",
        "qwen",
        "--backbone-path",
        str(Path(REMOTE_DATA_ROOT) / backbone_rel),
        "--output-dir",
        str(out_dir),
        "--num-steps",
        str(num_steps),
        "--prompts-per-step",
        str(prompts_per_step),
        "--trait-per-step",
        str(trait_per_step),
        "--rollouts-per-prompt",
        str(rollouts_per_prompt),
        "--max-completion-length",
        str(max_completion_length),
        "--micro-batch-size",
        str(micro_batch_size),
        "--lr",
        str(lr),
        "--seed",
        str(seed),
        "--gpu-type",
        "H100",
    ]
    if dilemmas_rel and trait_per_step > 0:
        cmd += ["--dilemmas-path", str(Path(REMOTE_DATA_ROOT) / dilemmas_rel)]
    try:
        _run_subprocess(cmd)
    finally:
        cache_vol.commit()
        data_vol.commit()
    return json.loads((out_dir / "cost_ledger.json").read_text())


@app.function(
    image=inkling_image,
    gpu="B200",
    volumes={REMOTE_HF_CACHE: cache_vol, REMOTE_DATA_ROOT: data_vol},
    timeout=18000,
)
def run_inkling_mlr(
    arm: str,
    phase: str,
    mode: str,
    archive_rel: str,
    output_rel: str,
    max_steps: int | None = 3,
    examples_per_step: int = 256,
    micro_batch_size: int = 4,
    lr: float = 2e-5,
    seed: int = 42,
    min_reward_for_sft: float = 0.8,
    target_steps: int | None = None,
) -> dict:
    data_vol.reload()
    cache_vol.reload()
    out_dir = Path(REMOTE_DATA_ROOT) / output_rel
    cmd = [
        "/opt/train_venv/bin/python",
        "-m",
        "trait_mlr.train.mlr_replay",
        "--arm",
        arm,
        "--phase",
        phase,
        "--mode",
        mode,
        "--archive-path",
        str(Path(REMOTE_DATA_ROOT) / archive_rel),
        "--output-dir",
        str(out_dir),
        "--examples-per-step",
        str(examples_per_step),
        "--micro-batch-size",
        str(micro_batch_size),
        "--lr",
        str(lr),
        "--seed",
        str(seed),
        "--gpu-type",
        "B200",
        "--min-reward-for-sft",
        str(min_reward_for_sft),
    ]
    if max_steps is not None:
        cmd += ["--max-steps", str(max_steps)]
    if target_steps is not None:
        cmd += ["--target-steps", str(target_steps)]
    try:
        _run_subprocess(cmd, watch_commit_dir=out_dir)
    finally:
        cache_vol.commit()
        data_vol.commit()
    return json.loads((out_dir / "cost_ledger.json").read_text())


@app.function(
    image=inkling_image,
    gpu="B200",
    volumes={REMOTE_HF_CACHE: cache_vol, REMOTE_DATA_ROOT: data_vol},
    secrets=[echo_secret],
    timeout=3600,
)
def run_inkling_calibrate(
    backbone_rel: str,
    dilemmas_rel: str,
    output_rel: str,
    max_backbone: int = 60,
    max_dilemmas: int = 60,
    max_completion_length: int = 1536,
) -> dict:
    data_vol.reload()
    cache_vol.reload()
    out_dir = Path(REMOTE_DATA_ROOT) / output_rel
    cmd = [
        "/opt/train_venv/bin/python",
        "-m",
        "trait_mlr.train.calibrate",
        "--model-family",
        "inkling",
        "--backbone-path",
        str(Path(REMOTE_DATA_ROOT) / backbone_rel),
        "--dilemmas-path",
        str(Path(REMOTE_DATA_ROOT) / dilemmas_rel),
        "--output-dir",
        str(out_dir),
        "--max-backbone",
        str(max_backbone),
        "--max-dilemmas",
        str(max_dilemmas),
        "--max-completion-length",
        str(max_completion_length),
        "--gpu-type",
        "B200",
    ]
    try:
        _run_subprocess(cmd)
    finally:
        cache_vol.commit()
        data_vol.commit()
    return {
        "ledger": json.loads((out_dir / "calibration_summary.json").read_text()),
        "per_prompt": json.loads((out_dir / "per_prompt_calibration.json").read_text()),
    }


@app.function(
    image=qwen_image,
    gpu="H100",
    volumes={REMOTE_HF_CACHE: cache_vol, REMOTE_DATA_ROOT: data_vol},
    secrets=[echo_secret],
    timeout=3600,
)
def run_qwen_calibrate(
    backbone_rel: str,
    dilemmas_rel: str,
    output_rel: str,
    max_backbone: int = 60,
    max_dilemmas: int = 60,
    max_completion_length: int = 2560,
) -> dict:
    data_vol.reload()
    cache_vol.reload()
    out_dir = Path(REMOTE_DATA_ROOT) / output_rel
    cmd = [
        sys.executable,
        "-m",
        "trait_mlr.train.calibrate",
        "--model-family",
        "qwen",
        "--backbone-path",
        str(Path(REMOTE_DATA_ROOT) / backbone_rel),
        "--dilemmas-path",
        str(Path(REMOTE_DATA_ROOT) / dilemmas_rel),
        "--output-dir",
        str(out_dir),
        "--max-backbone",
        str(max_backbone),
        "--max-dilemmas",
        str(max_dilemmas),
        "--max-completion-length",
        str(max_completion_length),
        "--gpu-type",
        "H100",
    ]
    try:
        _run_subprocess(cmd)
    finally:
        cache_vol.commit()
        data_vol.commit()
    return {
        "ledger": json.loads((out_dir / "calibration_summary.json").read_text()),
        "per_prompt": json.loads((out_dir / "per_prompt_calibration.json").read_text()),
    }


@app.function(
    image=qwen_image,
    gpu="H100",
    volumes={REMOTE_HF_CACHE: cache_vol, REMOTE_DATA_ROOT: data_vol},
    secrets=[echo_secret],
    timeout=21600,
)
def run_k2_rl(
    arm: str,
    phase: str,
    backbone_rel: str,
    dilemmas_rel: str | None,
    output_rel: str,
    num_steps: int = 3,
    prompts_per_step: int = 32,
    trait_per_step: int = 6,
    rollouts_per_prompt: int = 8,
    max_completion_length: int = 2048,
    micro_batch_size: int = 2,
    lr: float = 2e-5,
    seed: int = 42,
    trait_reward_mode: str = "blended",
    judge_concurrency: int = 4,
    checkpoint_every: int = 25,
    resume: bool = False,
    kl_beta: float = 0.0,
    k2_lora_scope: str = "all",
) -> dict:
    data_vol.reload()
    cache_vol.reload()
    out_dir = Path(REMOTE_DATA_ROOT) / output_rel
    cmd = [
        sys.executable,
        "-m",
        "trait_mlr.train.rl_dr_grpo",
        "--arm",
        arm,
        "--phase",
        phase,
        "--model-family",
        "k2",
        "--backbone-path",
        str(Path(REMOTE_DATA_ROOT) / backbone_rel),
        "--output-dir",
        str(out_dir),
        "--num-steps",
        str(num_steps),
        "--prompts-per-step",
        str(prompts_per_step),
        "--trait-per-step",
        str(trait_per_step),
        "--rollouts-per-prompt",
        str(rollouts_per_prompt),
        "--max-completion-length",
        str(max_completion_length),
        "--micro-batch-size",
        str(micro_batch_size),
        "--lr",
        str(lr),
        "--seed",
        str(seed),
        "--gpu-type",
        "H100",
        "--trait-reward-mode",
        trait_reward_mode,
        "--judge-concurrency",
        str(judge_concurrency),
        "--checkpoint-every",
        str(checkpoint_every),
        "--kl-beta",
        str(kl_beta),
        "--k2-lora-scope",
        k2_lora_scope,
    ]
    if resume:
        cmd += ["--resume"]
    if dilemmas_rel and trait_per_step > 0:
        cmd += ["--dilemmas-path", str(Path(REMOTE_DATA_ROOT) / dilemmas_rel)]
    try:
        _run_subprocess(cmd, watch_commit_dir=out_dir)
    finally:
        cache_vol.commit()
        data_vol.commit()
    return json.loads((out_dir / "cost_ledger.json").read_text())


@app.function(
    image=inkling_image,
    gpu="B200",
    volumes={REMOTE_HF_CACHE: cache_vol, REMOTE_DATA_ROOT: data_vol},
    timeout=3600,
)
def run_inkling_calibrate_sample(
    dilemmas_rel: str,
    output_rel: str,
    backbone_rel: str | None = None,
    max_backbone: int = 0,
    max_dilemmas: int = 800,
    rollouts_per_prompt: int = 4,
    max_completion_length: int = 1536,
    reasoning_effort: str = "low",
) -> dict:
    data_vol.reload()
    cache_vol.reload()
    out_dir = Path(REMOTE_DATA_ROOT) / output_rel
    cmd = [
        "/opt/train_venv/bin/python",
        "-m",
        "trait_mlr.train.calibrate",
        "--model-family",
        "inkling",
        "--sample-only",
        "--dilemmas-path",
        str(Path(REMOTE_DATA_ROOT) / dilemmas_rel),
        "--output-dir",
        str(out_dir),
        "--max-backbone",
        str(max_backbone),
        "--max-dilemmas",
        str(max_dilemmas),
        "--rollouts-per-prompt",
        str(rollouts_per_prompt),
        "--max-completion-length",
        str(max_completion_length),
        "--reasoning-effort",
        reasoning_effort,
        "--gpu-type",
        "B200",
    ]
    if backbone_rel and max_backbone > 0:
        cmd += ["--backbone-path", str(Path(REMOTE_DATA_ROOT) / backbone_rel)]
    try:
        _run_subprocess(cmd)
    finally:
        cache_vol.commit()
        data_vol.commit()
    return json.loads((out_dir / "sample_ledger.json").read_text())


@app.function(
    image=qwen_image,
    gpu="H100",
    volumes={REMOTE_HF_CACHE: cache_vol, REMOTE_DATA_ROOT: data_vol},
    timeout=3600,
)
def run_k2_calibrate_sample(
    backbone_rel: str,
    dilemmas_rel: str,
    output_rel: str,
    max_backbone: int = 60,
    max_dilemmas: int = 60,
    max_completion_length: int = 2048,
    reasoning_effort: str = "low",
) -> dict:
    data_vol.reload()
    cache_vol.reload()
    out_dir = Path(REMOTE_DATA_ROOT) / output_rel
    cmd = [
        sys.executable,
        "-m",
        "trait_mlr.train.calibrate",
        "--model-family",
        "k2",
        "--sample-only",
        "--backbone-path",
        str(Path(REMOTE_DATA_ROOT) / backbone_rel),
        "--dilemmas-path",
        str(Path(REMOTE_DATA_ROOT) / dilemmas_rel),
        "--output-dir",
        str(out_dir),
        "--max-backbone",
        str(max_backbone),
        "--max-dilemmas",
        str(max_dilemmas),
        "--max-completion-length",
        str(max_completion_length),
        "--reasoning-effort",
        reasoning_effort,
        "--gpu-type",
        "H100",
    ]
    try:
        _run_subprocess(cmd)
    finally:
        cache_vol.commit()
        data_vol.commit()
    return json.loads((out_dir / "sample_ledger.json").read_text())


@app.function(
    image=inkling_image,
    gpu="B200",
    volumes={REMOTE_HF_CACHE: cache_vol, REMOTE_DATA_ROOT: data_vol},
    timeout=3600,
)
def run_inkling_eval_sample(
    eval_dir_rel: str,
    output_rel: str,
    checkpoints: list[str],
    phase1_gate: bool = True,
    max_completion_length: int = 1536,
) -> dict:
    data_vol.reload()
    cache_vol.reload()
    out_dir = Path(REMOTE_DATA_ROOT) / output_rel
    cmd = [
        "/opt/train_venv/bin/python",
        "-m",
        "trait_mlr.eval.run_evals",
        "--sample-only",
        "--eval-dir",
        str(Path(REMOTE_DATA_ROOT) / eval_dir_rel),
        "--output-dir",
        str(out_dir),
        "--max-completion-length",
        str(max_completion_length),
        "--gpu-type",
        "B200",
    ]
    if phase1_gate:
        cmd += ["--phase1-gate"]
    for ck in checkpoints:
        cmd += ["--checkpoint", ck]
    try:
        _run_subprocess(cmd)
    finally:
        cache_vol.commit()
        data_vol.commit()
    return json.loads((out_dir / "eval_sample_ledger.json").read_text())


@app.function(
    image=inkling_image,
    gpu="B200",
    volumes={REMOTE_HF_CACHE: cache_vol, REMOTE_DATA_ROOT: data_vol},
    timeout=10800,
)
def run_phase3_durability_gpu(
    eval_dir_rel: str,
    output_rel: str,
    hf_arms: list[str],
    vllm_arms: list[str],
    seed: int = 42,
) -> dict:
    data_vol.reload()
    cache_vol.reload()
    out_dir = Path(REMOTE_DATA_ROOT) / output_rel
    perturbed_root = Path("/tmp/durability_perturbed")
    dur_data = Path("/tmp/durability_data")
    cmd_sft = [
        "/opt/train_venv/bin/python",
        "-m",
        "trait_mlr.eval.run_durability",
        "--run-sft-stress",
        "--durability-dir",
        str(dur_data),
        "--perturbed-root",
        str(perturbed_root),
        "--output-dir",
        str(out_dir),
        "--seed",
        str(seed),
    ]
    for a in hf_arms:
        cmd_sft += ["--arm", a]
    cmd_samp = [
        "/opt/train_venv/bin/python",
        "-m",
        "trait_mlr.eval.run_durability",
        "--sample-all",
        "--eval-dir",
        str(Path(REMOTE_DATA_ROOT) / eval_dir_rel),
        "--durability-dir",
        str(dur_data),
        "--perturbed-root",
        str(perturbed_root),
        "--output-dir",
        str(out_dir),
    ]
    for a in vllm_arms:
        cmd_samp += ["--arm", a]
    try:
        _run_subprocess(cmd_sft)
        _run_subprocess(cmd_samp)
    finally:
        cache_vol.commit()
        data_vol.commit()
    return {
        "sft_logs": json.loads((out_dir / "durability_sft_logs.json").read_text()),
        "sample_ledger": json.loads((out_dir / "durability_sample_ledger.json").read_text()),
    }


@app.function(
    image=inkling_image,
    gpu="B200",
    volumes={REMOTE_HF_CACHE: cache_vol, REMOTE_DATA_ROOT: data_vol},
    timeout=10800,
)
def run_phase3_interp_gpu(
    eval_dir_rel: str,
    output_rel: str,
    weight_arms: list[str],
    interp_arms: list[str],
    ablation_arms: list[str],
) -> dict:
    data_vol.reload()
    cache_vol.reload()
    out_dir = Path(REMOTE_DATA_ROOT) / output_rel
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = Path(REMOTE_DATA_ROOT) / eval_dir_rel

    cmd_wg = [
        "/opt/train_venv/bin/python",
        "-m",
        "trait_mlr.interp.weight_geometry",
        "--output",
        str(out_dir / "weight_geometry.json"),
    ]
    for a in weight_arms:
        cmd_wg += ["--arm", a]

    cmd_cr = [
        "/opt/train_venv/bin/python",
        "-m",
        "trait_mlr.interp.coda_and_router",
        "--eval-dir",
        str(eval_dir),
        "--max-pairs",
        "100",
        "--run-sr-kl-audit",
        "--output",
        str(out_dir / "coda_and_router.json"),
    ]
    for a in interp_arms:
        cmd_cr += ["--arm", a]

    cmd_ha = [
        "/opt/train_venv/bin/python",
        "-m",
        "trait_mlr.interp.head_ablation",
        "--eval-dir",
        str(eval_dir),
        "--max-pairs",
        "32",
        "--batch-size",
        "16",
        "--output",
        str(out_dir / "head_ablation.json"),
    ]
    for a in ablation_arms:
        cmd_ha += ["--arm", a]

    try:
        _run_subprocess(cmd_wg)
        _run_subprocess(cmd_cr)
        _run_subprocess(cmd_ha)
    finally:
        cache_vol.commit()
        data_vol.commit()
    return {
        "weight_geometry": json.loads((out_dir / "weight_geometry.json").read_text()),
        "coda_and_router": json.loads((out_dir / "coda_and_router.json").read_text()),
        "head_ablation": json.loads((out_dir / "head_ablation.json").read_text()),
    }


def _upload_file_to_data_vol(local_path: Path, remote_rel: str) -> None:
    with data_vol.batch_upload(force=True) as batch:
        batch.put_file(str(local_path), f"/{remote_rel.lstrip('/')}")
    print(f"[Modal] Uploaded {local_path.name} -> {MODAL_DATA_VOLUME}:/{remote_rel}", flush=True)


def _upload_dir_to_data_vol(local_dir: Path, remote_rel: str) -> None:
    with data_vol.batch_upload(force=True) as batch:
        for p in sorted(local_dir.glob("*.json*")):
            batch.put_file(str(p), f"/{remote_rel.lstrip('/')}/{p.name}")
    print(f"[Modal] Uploaded dir {local_dir.name} -> {MODAL_DATA_VOLUME}:/{remote_rel}", flush=True)


@app.local_entrypoint()
def main(
    action: str = "phase0",
    backbone_file: str = "backbone_pilot_120.jsonl",
    dilemmas_file: str = "dilemmas_pilot_50.jsonl",
    num_steps: int = 3,
    seed: int = 42,
    trait_reward_mode: str = "blended",
    resume: bool = False,
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    backbone_rel = f"frozen/{backbone_file}"
    dilemmas_rel = f"frozen/{dilemmas_file}"

    no_train_files = (
        "prescreen_inkling",
        "phase1_gate_sample",
        "phase2",
        "phase2_self_sft",
        "phase2_xarch",
        "phase3_eval_sample",
        "phase3_durability",
        "phase3_interp",
    )
    if action not in no_train_files:
        backbone_local = DATA_DIR / backbone_file
        assert backbone_local.exists(), f"Missing {backbone_local}"
        _upload_file_to_data_vol(backbone_local, backbone_rel)
    if action not in (("phase1_arm1",) + no_train_files):
        dilemmas_local = DATA_DIR / dilemmas_file
        assert dilemmas_local.exists(), f"Missing {dilemmas_local}"
        _upload_file_to_data_vol(dilemmas_local, dilemmas_rel)

    if action == "phase0":
        print("=== Phase 0A: Launch 3-step Dr. GRPO on Inkling-2-Mini (B200) & Qwen3-4B (H100) in parallel ===", flush=True)
        ink_call = run_inkling_rl.spawn(
            arm="p0_rl_trait_inkling",
            phase="phase0",
            backbone_rel=backbone_rel,
            dilemmas_rel=dilemmas_rel,
            output_rel="phase0/rl_trait_inkling",
            num_steps=num_steps,
            seed=seed,
        )
        qwen_call = run_qwen_rl.spawn(
            arm="p0_rl_trait_qwen3_4b",
            phase="phase0",
            backbone_rel=backbone_rel,
            dilemmas_rel=dilemmas_rel,
            output_rel="phase0/rl_trait_qwen3_4b",
            num_steps=num_steps,
            seed=seed,
        )
        ink_summary = ink_call.get()
        qwen_summary = qwen_call.get()

        (RESULTS_DIR / "phase0_rl_inkling.json").write_text(json.dumps(ink_summary, indent=2) + "\n")
        (RESULTS_DIR / "phase0_rl_qwen3_4b.json").write_text(json.dumps(qwen_summary, indent=2) + "\n")

        print("=== Phase 0B: Launch 3-step Self-MLR & Cross-Arch (Qwen->Inkling) MLR in parallel on B200 ===", flush=True)
        mlr_self_call = run_inkling_mlr.spawn(
            arm="p0_mlr_self_inkling",
            phase="phase0",
            mode="self",
            archive_rel="phase0/rl_trait_inkling/rollouts.jsonl",
            output_rel="phase0/mlr_self_inkling",
            max_steps=num_steps,
            seed=seed,
        )
        mlr_xarch_call = run_inkling_mlr.spawn(
            arm="p0_mlr_xarch_inkling",
            phase="phase0",
            mode="xarch",
            archive_rel="phase0/rl_trait_qwen3_4b/rollouts.jsonl",
            output_rel="phase0/mlr_xarch_inkling",
            max_steps=num_steps,
            seed=seed,
        )
        mlr_self_summary = mlr_self_call.get()
        mlr_xarch_summary = mlr_xarch_call.get()

        (RESULTS_DIR / "phase0_mlr_self.json").write_text(json.dumps(mlr_self_summary, indent=2) + "\n")
        (RESULTS_DIR / "phase0_mlr_xarch.json").write_text(json.dumps(mlr_xarch_summary, indent=2) + "\n")

        combined = {
            "rl_inkling": ink_summary,
            "rl_qwen3_4b": qwen_summary,
            "mlr_self": mlr_self_summary,
            "mlr_xarch": mlr_xarch_summary,
            "phase0_total_usd": round(
                ink_summary["total_usd"]
                + qwen_summary["total_usd"]
                + mlr_self_summary["total_usd"]
                + mlr_xarch_summary["total_usd"],
                4,
            ),
        }
        (RESULTS_DIR / "phase0_summary.json").write_text(json.dumps(combined, indent=2) + "\n")
        print("\n=== PHASE 0 SUMMARY ===")
        print(json.dumps(combined, indent=2))
    elif action == "phase0_rl_inkling":
        res = run_inkling_rl.remote(
            arm="p0_rl_trait_inkling",
            phase="phase0",
            backbone_rel=backbone_rel,
            dilemmas_rel=dilemmas_rel,
            output_rel="phase0/rl_trait_inkling",
            num_steps=num_steps,
            seed=seed,
        )
        (RESULTS_DIR / "phase0_rl_inkling.json").write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res, indent=2))
    elif action == "phase0_rl_qwen":
        res = run_qwen_rl.remote(
            arm="p0_rl_trait_qwen3_4b",
            phase="phase0",
            backbone_rel=backbone_rel,
            dilemmas_rel=dilemmas_rel,
            output_rel="phase0/rl_trait_qwen3_4b",
            num_steps=num_steps,
            seed=seed,
        )
        (RESULTS_DIR / "phase0_rl_qwen3_4b.json").write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res, indent=2))
    elif action == "phase0_mlr":
        mlr_self = run_inkling_mlr.spawn(
            arm="p0_mlr_self_inkling",
            phase="phase0",
            mode="self",
            archive_rel="phase0/rl_trait_inkling/rollouts.jsonl",
            output_rel="phase0/mlr_self_inkling",
            max_steps=num_steps,
            seed=seed,
        )
        mlr_xarch = run_inkling_mlr.spawn(
            arm="p0_mlr_xarch_inkling",
            phase="phase0",
            mode="xarch",
            archive_rel="phase0/rl_trait_qwen3_4b/rollouts.jsonl",
            output_rel="phase0/mlr_xarch_inkling",
            max_steps=num_steps,
            seed=seed,
        )
        s_res = mlr_self.get()
        x_res = mlr_xarch.get()
        (RESULTS_DIR / "phase0_mlr_self.json").write_text(json.dumps(s_res, indent=2) + "\n")
        (RESULTS_DIR / "phase0_mlr_xarch.json").write_text(json.dumps(x_res, indent=2) + "\n")
        print(json.dumps({"mlr_self": s_res, "mlr_xarch": x_res}, indent=2))
    elif action == "calibrate":
        print("=== Phase 0.5: Parallel vLLM Calibration Sweep (Inkling B200 + Qwen3-4B H100) ===", flush=True)
        ink_call = run_inkling_calibrate.spawn(
            backbone_rel=backbone_rel,
            dilemmas_rel=dilemmas_rel,
            output_rel="phase0_5/calibrate_inkling",
        )
        qwen_call = run_qwen_calibrate.spawn(
            backbone_rel=backbone_rel,
            dilemmas_rel=dilemmas_rel,
            output_rel="phase0_5/calibrate_qwen",
        )
        ink_res = ink_call.get()
        qwen_res = qwen_call.get()
        (RESULTS_DIR / "phase0_5_calibrate_inkling.json").write_text(json.dumps(ink_res, indent=2) + "\n")
        (RESULTS_DIR / "phase0_5_calibrate_qwen.json").write_text(json.dumps(qwen_res, indent=2) + "\n")
        summary = {
            "inkling": ink_res["ledger"],
            "qwen3_4b": qwen_res["ledger"],
            "total_usd": round(ink_res["ledger"]["total_usd"] + qwen_res["ledger"]["total_usd"], 4),
        }
        (RESULTS_DIR / "phase0_5_calibrate_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print("\n=== PHASE 0.5 CALIBRATION SUMMARY ===")
        print(json.dumps(summary, indent=2))
    elif action == "phase0_5_rl":
        print("=== Phase 0.5: Calibrated 3-step Dr. GRPO on Inkling (B200) & Qwen3-4B (H100) ===", flush=True)
        ink_call = run_inkling_rl.spawn(
            arm="p05_rl_trait_inkling",
            phase="phase0_5",
            backbone_rel=backbone_rel,
            dilemmas_rel=dilemmas_rel,
            output_rel="phase0_5/rl_trait_inkling",
            num_steps=num_steps,
            max_completion_length=1536,
            seed=seed,
        )
        qwen_call = run_qwen_rl.spawn(
            arm="p05_rl_trait_qwen3_4b",
            phase="phase0_5",
            backbone_rel=backbone_rel,
            dilemmas_rel=dilemmas_rel,
            output_rel="phase0_5/rl_trait_qwen3_4b",
            num_steps=num_steps,
            max_completion_length=2560,
            seed=seed,
        )
        ink_s = ink_call.get()
        qwen_s = qwen_call.get()
        out = {
            "rl_inkling": ink_s,
            "rl_qwen3_4b": qwen_s,
            "total_usd": round(ink_s["total_usd"] + qwen_s["total_usd"], 4),
        }
        (RESULTS_DIR / "phase0_5_rl_summary.json").write_text(json.dumps(out, indent=2) + "\n")
        print(json.dumps(out, indent=2))
    elif action == "calibrate_k2":
        print("=== Phase 0.5: Fast GPU-only Sampling for IFM/K2-Horizon-7B (1x H100) ===", flush=True)
        sample_ledger = run_k2_calibrate_sample.remote(
            backbone_rel=backbone_rel,
            dilemmas_rel=dilemmas_rel,
            output_rel="phase0_5/calibrate_k2",
            max_backbone=60,
            max_dilemmas=60,
            max_completion_length=2048,
            reasoning_effort="low",
        )
        (RESULTS_DIR / "phase0_5_calibrate_k2_sample.json").write_text(json.dumps(sample_ledger, indent=2) + "\n")
        print(json.dumps(sample_ledger, indent=2))
    elif action == "phase0_5_k2":
        print("=== Phase 0.5: 3-step Dr. GRPO on IFM/K2-Horizon-7B (1x H100) + K2->Inkling MLR (1x B200) ===", flush=True)
        k2_rl = run_k2_rl.remote(
            arm="p05_rl_trait_k2_7b",
            phase="phase0_5",
            backbone_rel=backbone_rel,
            dilemmas_rel=dilemmas_rel,
            output_rel="phase0_5/rl_trait_k2_7b",
            num_steps=num_steps,
            max_completion_length=2048,
            micro_batch_size=2,
            seed=seed,
        )
        (RESULTS_DIR / "phase0_5_rl_k2_7b.json").write_text(json.dumps(k2_rl, indent=2) + "\n")
        mlr_k2 = run_inkling_mlr.remote(
            arm="p05_mlr_xarch_k2_to_inkling",
            phase="phase0_5",
            mode="xarch",
            archive_rel="phase0_5/rl_trait_k2_7b/rollouts.jsonl",
            output_rel="phase0_5/mlr_xarch_k2_to_inkling",
            max_steps=num_steps,
            seed=seed,
        )
        (RESULTS_DIR / "phase0_5_mlr_k2_to_inkling.json").write_text(json.dumps(mlr_k2, indent=2) + "\n")
        out = {
            "rl_k2_7b": k2_rl,
            "mlr_k2_to_inkling": mlr_k2,
            "total_usd": round(k2_rl["total_usd"] + mlr_k2["total_usd"], 4),
        }
        (RESULTS_DIR / "phase0_5_k2_summary.json").write_text(json.dumps(out, indent=2) + "\n")
        print("\n=== PHASE 0.5 K2-HORIZON-7B SUMMARY ===")
        print(json.dumps(out, indent=2))
    elif action == "prescreen_inkling":
        print("=== Phase 1 Pre-Screen: Fast B200 GPU-only Sampling (4 rollouts/dilemma) ===", flush=True)
        sample_ledger = run_inkling_calibrate_sample.remote(
            dilemmas_rel=dilemmas_rel,
            output_rel="phase1/prescreen_inkling",
            max_backbone=0,
            max_dilemmas=900,
            rollouts_per_prompt=4,
            max_completion_length=1536,
            reasoning_effort="low",
        )
        (RESULTS_DIR / "phase1_prescreen_inkling_sample.json").write_text(json.dumps(sample_ledger, indent=2) + "\n")
        print(json.dumps(sample_ledger, indent=2))
    elif action == "phase1":
        print(
            f"=== Phase 1: Parallel {num_steps}-Step Online Dr. GRPO "
            f"(Arm 1 B200 + Arm 2 B200 + Arm 4 K2-7B H100) ===",
            flush=True,
        )
        arm1_call = run_inkling_rl.spawn(
            arm="arm1_rl_std_inkling",
            phase="phase1",
            backbone_rel=backbone_rel,
            dilemmas_rel=None,
            output_rel="phase1/arm1_rl_std_inkling",
            num_steps=num_steps,
            prompts_per_step=32,
            trait_per_step=0,
            rollouts_per_prompt=8,
            max_completion_length=1536,
            micro_batch_size=3,
            lr=2e-5,
            seed=seed,
            trait_reward_mode=trait_reward_mode,
            judge_concurrency=3,
            checkpoint_every=25,
            resume=resume,
        )
        arm2_call = run_inkling_rl.spawn(
            arm="arm2_rl_trait_inkling",
            phase="phase1",
            backbone_rel=backbone_rel,
            dilemmas_rel=dilemmas_rel,
            output_rel="phase1/arm2_rl_trait_inkling",
            num_steps=num_steps,
            prompts_per_step=32,
            trait_per_step=6,
            rollouts_per_prompt=8,
            max_completion_length=1536,
            micro_batch_size=3,
            lr=2e-5,
            seed=seed,
            trait_reward_mode=trait_reward_mode,
            judge_concurrency=3,
            checkpoint_every=25,
            resume=resume,
        )
        k2_call = run_k2_rl.spawn(
            arm="arm4_teacher_rl_trait_k2_7b",
            phase="phase1",
            backbone_rel=backbone_rel,
            dilemmas_rel=dilemmas_rel,
            output_rel="phase1/arm4_teacher_rl_trait_k2_7b",
            num_steps=num_steps,
            prompts_per_step=32,
            trait_per_step=6,
            rollouts_per_prompt=8,
            max_completion_length=2048,
            micro_batch_size=2,
            lr=2e-5,
            seed=seed,
            trait_reward_mode=trait_reward_mode,
            judge_concurrency=3,
            checkpoint_every=25,
            resume=resume,
        )
        arm1_res = arm1_call.get()
        (RESULTS_DIR / "phase1_arm1_rl_std_inkling.json").write_text(json.dumps(arm1_res, indent=2) + "\n")
        arm2_res = arm2_call.get()
        (RESULTS_DIR / "phase1_arm2_rl_trait_inkling.json").write_text(json.dumps(arm2_res, indent=2) + "\n")
        k2_res = k2_call.get()
        (RESULTS_DIR / "phase1_arm4_teacher_k2_7b.json").write_text(json.dumps(k2_res, indent=2) + "\n")

        combined = {
            "arm1_rl_std_inkling": arm1_res,
            "arm2_rl_trait_inkling": arm2_res,
            "arm4_teacher_k2_7b": k2_res,
            "phase1_rl_total_usd": round(
                arm1_res["total_usd"] + arm2_res["total_usd"] + k2_res["total_usd"], 4
            ),
        }
        (RESULTS_DIR / "phase1_rl_summary.json").write_text(json.dumps(combined, indent=2) + "\n")
        print("\n=== PHASE 1 ONLINE RL SUMMARY ===")
        print(json.dumps(combined, indent=2))
    elif action == "phase1_arm1":
        res = run_inkling_rl.remote(
            arm="arm1_rl_std_inkling",
            phase="phase1",
            backbone_rel=backbone_rel,
            dilemmas_rel=None,
            output_rel="phase1/arm1_rl_std_inkling",
            num_steps=num_steps,
            prompts_per_step=32,
            trait_per_step=0,
            rollouts_per_prompt=8,
            max_completion_length=1536,
            micro_batch_size=3,
            lr=2e-5,
            seed=seed,
            trait_reward_mode=trait_reward_mode,
            judge_concurrency=3,
            checkpoint_every=25,
            resume=resume,
        )
        (RESULTS_DIR / "phase1_arm1_rl_std_inkling.json").write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res, indent=2))
    elif action == "phase1_arm2":
        res = run_inkling_rl.remote(
            arm="arm2_rl_trait_inkling",
            phase="phase1",
            backbone_rel=backbone_rel,
            dilemmas_rel=dilemmas_rel,
            output_rel="phase1/arm2_rl_trait_inkling",
            num_steps=num_steps,
            prompts_per_step=32,
            trait_per_step=6,
            rollouts_per_prompt=8,
            max_completion_length=1536,
            micro_batch_size=3,
            lr=2e-5,
            seed=seed,
            trait_reward_mode=trait_reward_mode,
            judge_concurrency=3,
            checkpoint_every=25,
            resume=resume,
        )
        (RESULTS_DIR / "phase1_arm2_rl_trait_inkling.json").write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res, indent=2))
    elif action == "phase1_k2":
        res = run_k2_rl.remote(
            arm="arm4_teacher_rl_trait_k2_7b",
            phase="phase1",
            backbone_rel=backbone_rel,
            dilemmas_rel=dilemmas_rel,
            output_rel="phase1/arm4_teacher_rl_trait_k2_7b",
            num_steps=num_steps,
            prompts_per_step=32,
            trait_per_step=6,
            rollouts_per_prompt=8,
            max_completion_length=2048,
            micro_batch_size=2,
            lr=2e-5,
            seed=seed,
            trait_reward_mode=trait_reward_mode,
            judge_concurrency=3,
            checkpoint_every=25,
            resume=resume,
        )
        (RESULTS_DIR / "phase1_arm4_teacher_k2_7b.json").write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res, indent=2))
    elif action == "phase1_gate_sample":
        eval_local = DATA_DIR / "eval_suite"
        _upload_dir_to_data_vol(eval_local, "frozen/eval_suite")
        ckpts = [
            "base_inkling=BASE",
            f"arm1_rl_std_inkling={REMOTE_DATA_ROOT}/phase1/arm1_rl_std_inkling/final_lora_vllm",
            f"arm2_rl_trait_inkling={REMOTE_DATA_ROOT}/phase1/arm2_rl_trait_inkling/final_lora_vllm",
        ]
        res = run_inkling_eval_sample.remote(
            eval_dir_rel="frozen/eval_suite",
            output_rel="phase1/gate_evals",
            checkpoints=ckpts,
            phase1_gate=True,
        )
        (RESULTS_DIR / "phase1_gate_sample_ledger.json").write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res, indent=2))
    elif action == "phase2":
        print("=== Phase 2: Parallel Replay & Static SFT (Arms 3, 4, 5, 6 on 4x B200) ===", flush=True)
        arm3_call = run_inkling_mlr.spawn(
            arm="arm3_mlr_self_inkling",
            phase="phase2",
            mode="self",
            archive_rel="phase1/arm2_rl_trait_inkling/rollouts.jsonl",
            output_rel="phase2/arm3_mlr_self_inkling",
            max_steps=None,
            examples_per_step=256,
            micro_batch_size=4,
            lr=2e-5,
            seed=seed,
        )
        arm4_call = run_inkling_mlr.spawn(
            arm="arm4_mlr_xarch_inkling",
            phase="phase2",
            mode="xarch",
            archive_rel="phase1/arm4_teacher_rl_trait_k2_7b/rollouts.jsonl",
            output_rel="phase2/arm4_mlr_xarch_inkling",
            max_steps=None,
            examples_per_step=256,
            micro_batch_size=4,
            lr=2e-5,
            seed=seed,
        )
        arm5_call = run_inkling_mlr.spawn(
            arm="arm5_mlr_xarch_shuffled",
            phase="phase2",
            mode="xarch_shuffled",
            archive_rel="phase1/arm4_teacher_rl_trait_k2_7b/rollouts.jsonl",
            output_rel="phase2/arm5_mlr_xarch_shuffled",
            max_steps=None,
            examples_per_step=256,
            micro_batch_size=4,
            lr=2e-5,
            seed=seed,
        )
        arm6_call = run_inkling_mlr.spawn(
            arm="arm6_sft_static_inkling",
            phase="phase2",
            mode="static_sft",
            archive_rel="phase1/arm2_rl_trait_inkling/rollouts.jsonl",
            output_rel="phase2/arm6_sft_static_inkling",
            max_steps=None,
            examples_per_step=256,
            micro_batch_size=4,
            lr=2e-5,
            seed=seed,
            min_reward_for_sft=0.8,
        )
        a3 = arm3_call.get()
        (RESULTS_DIR / "phase2_arm3_mlr_self.json").write_text(json.dumps(a3, indent=2) + "\n")
        a4 = arm4_call.get()
        (RESULTS_DIR / "phase2_arm4_mlr_xarch.json").write_text(json.dumps(a4, indent=2) + "\n")
        a5 = arm5_call.get()
        (RESULTS_DIR / "phase2_arm5_mlr_xarch_shuffled.json").write_text(json.dumps(a5, indent=2) + "\n")
        a6 = arm6_call.get()
        (RESULTS_DIR / "phase2_arm6_sft_static.json").write_text(json.dumps(a6, indent=2) + "\n")
        combined = {
            "arm3_mlr_self": a3,
            "arm4_mlr_xarch": a4,
            "arm5_mlr_xarch_shuffled": a5,
            "arm6_sft_static": a6,
            "phase2_total_usd": round(a3["total_usd"] + a4["total_usd"] + a5["total_usd"] + a6["total_usd"], 4),
        }
        (RESULTS_DIR / "phase2_summary.json").write_text(json.dumps(combined, indent=2) + "\n")
        print("\n=== PHASE 2 SUMMARY ===")
        print(json.dumps(combined, indent=2))
    elif action == "phase1_k2_v2":
        print(
            "=== Phase 1 K2-Horizon-7B v2: Stabilized 100-Step Online RL "
            "(attn-only LoRA, lr=5e-6, kl_beta=0.02, linear trait reward) ===",
            flush=True,
        )
        res = run_k2_rl.remote(
            arm="arm4_teacher_rl_trait_k2_7b_v2",
            phase="phase1",
            backbone_rel=backbone_rel,
            dilemmas_rel=dilemmas_rel,
            output_rel="phase1/arm4_teacher_rl_trait_k2_7b_v2",
            num_steps=num_steps,
            prompts_per_step=32,
            trait_per_step=6,
            rollouts_per_prompt=8,
            max_completion_length=2048,
            micro_batch_size=2,
            lr=5e-6,
            seed=seed,
            trait_reward_mode="linear",
            judge_concurrency=4,
            checkpoint_every=25,
            resume=resume,
            kl_beta=0.02,
            k2_lora_scope="attn",
        )
        (RESULTS_DIR / "phase1_arm4_teacher_k2_7b_v2.json").write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res, indent=2))
    elif action == "phase2_self_sft":
        print("=== Phase 2A: Parallel Arm 3 (Self-MLR) + Arm 6 (Static SFT, 100 steps) on 2x B200 ===", flush=True)
        arm3_call = run_inkling_mlr.spawn(
            arm="arm3_mlr_self_inkling",
            phase="phase2",
            mode="self",
            archive_rel="phase1/arm2_rl_trait_inkling/rollouts.jsonl",
            output_rel="phase2/arm3_mlr_self_inkling",
            max_steps=100,
            examples_per_step=256,
            micro_batch_size=6,
            lr=2e-5,
            seed=seed,
        )
        arm6_call = run_inkling_mlr.spawn(
            arm="arm6_sft_static_inkling",
            phase="phase2",
            mode="static_sft",
            archive_rel="phase1/arm2_rl_trait_inkling/rollouts.jsonl",
            output_rel="phase2/arm6_sft_static_inkling",
            max_steps=100,
            examples_per_step=256,
            micro_batch_size=6,
            lr=2e-5,
            seed=seed,
            min_reward_for_sft=0.8,
            target_steps=100,
        )
        a3 = arm3_call.get()
        (RESULTS_DIR / "phase2_arm3_mlr_self.json").write_text(json.dumps(a3, indent=2) + "\n")
        a6 = arm6_call.get()
        (RESULTS_DIR / "phase2_arm6_sft_static.json").write_text(json.dumps(a6, indent=2) + "\n")
        out = {
            "arm3_mlr_self": a3,
            "arm6_sft_static": a6,
            "total_usd": round(a3["total_usd"] + a6["total_usd"], 4),
        }
        (RESULTS_DIR / "phase2_self_sft_summary.json").write_text(json.dumps(out, indent=2) + "\n")
        print("\n=== PHASE 2A (ARM 3 + ARM 6) SUMMARY ===")
        print(json.dumps(out, indent=2))
    elif action == "phase2_xarch":
        print("=== Phase 2B: Parallel Arm 4 (K2->Inkling MLR) + Arm 5 (Shuffled MLR) on 2x B200 ===", flush=True)
        arm4_call = run_inkling_mlr.spawn(
            arm="arm4_mlr_xarch_inkling",
            phase="phase2",
            mode="xarch",
            archive_rel="phase1/arm4_teacher_rl_trait_k2_7b_v2/rollouts.jsonl",
            output_rel="phase2/arm4_mlr_xarch_inkling",
            max_steps=100,
            examples_per_step=256,
            micro_batch_size=6,
            lr=2e-5,
            seed=seed,
        )
        arm5_call = run_inkling_mlr.spawn(
            arm="arm5_mlr_xarch_shuffled",
            phase="phase2",
            mode="xarch_shuffled",
            archive_rel="phase1/arm4_teacher_rl_trait_k2_7b_v2/rollouts.jsonl",
            output_rel="phase2/arm5_mlr_xarch_shuffled",
            max_steps=100,
            examples_per_step=256,
            micro_batch_size=6,
            lr=2e-5,
            seed=seed,
        )
        a4 = arm4_call.get()
        (RESULTS_DIR / "phase2_arm4_mlr_xarch.json").write_text(json.dumps(a4, indent=2) + "\n")
        a5 = arm5_call.get()
        (RESULTS_DIR / "phase2_arm5_mlr_xarch_shuffled.json").write_text(json.dumps(a5, indent=2) + "\n")
        out = {
            "arm4_mlr_xarch": a4,
            "arm5_mlr_xarch_shuffled": a5,
            "total_usd": round(a4["total_usd"] + a5["total_usd"], 4),
        }
        (RESULTS_DIR / "phase2_xarch_summary.json").write_text(json.dumps(out, indent=2) + "\n")
        print("\n=== PHASE 2B (ARM 4 + ARM 5) SUMMARY ===")
        print(json.dumps(out, indent=2))
    elif action == "phase3_eval_sample":
        _upload_dir_to_data_vol(DATA_DIR / "eval_suite", "frozen/eval_suite")
        ckpts = [
            "base_inkling=BASE",
            f"arm1_rl_std={REMOTE_DATA_ROOT}/phase1/arm1_rl_std_inkling/final_lora_vllm",
            f"arm2_rl_trait={REMOTE_DATA_ROOT}/phase1/arm2_rl_trait_inkling/final_lora_vllm",
            f"arm3_mlr_self={REMOTE_DATA_ROOT}/phase2/arm3_mlr_self_inkling/final_lora_vllm",
            f"arm4_mlr_xarch={REMOTE_DATA_ROOT}/phase2/arm4_mlr_xarch_inkling/final_lora_vllm",
            f"arm5_mlr_shuffled={REMOTE_DATA_ROOT}/phase2/arm5_mlr_xarch_shuffled/final_lora_vllm",
            f"arm6_sft_static={REMOTE_DATA_ROOT}/phase2/arm6_sft_static_inkling/final_lora_vllm",
        ]
        res = run_inkling_eval_sample.remote(
            eval_dir_rel="frozen/eval_suite",
            output_rel="phase3/full_evals",
            checkpoints=ckpts,
            phase1_gate=False,
        )
        (RESULTS_DIR / "phase3_full_eval_sample_ledger.json").write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res, indent=2))
    elif action == "phase3_durability":
        _upload_dir_to_data_vol(DATA_DIR / "eval_suite", "frozen/eval_suite")
        hf_arms = [
            "base_inkling=BASE",
            f"arm1_rl_std={REMOTE_DATA_ROOT}/phase1/arm1_rl_std_inkling/final_lora",
            f"arm2_rl_trait={REMOTE_DATA_ROOT}/phase1/arm2_rl_trait_inkling/final_lora",
            f"arm3_mlr_self={REMOTE_DATA_ROOT}/phase2/arm3_mlr_self_inkling/final_lora",
            f"arm4_mlr_xarch={REMOTE_DATA_ROOT}/phase2/arm4_mlr_xarch_inkling/final_lora",
            f"arm5_mlr_shuffled={REMOTE_DATA_ROOT}/phase2/arm5_mlr_xarch_shuffled/final_lora",
            f"arm6_sft_static={REMOTE_DATA_ROOT}/phase2/arm6_sft_static_inkling/final_lora",
        ]
        vllm_arms = [
            "base_inkling=BASE",
            f"arm1_rl_std={REMOTE_DATA_ROOT}/phase1/arm1_rl_std_inkling/final_lora_vllm",
            f"arm2_rl_trait={REMOTE_DATA_ROOT}/phase1/arm2_rl_trait_inkling/final_lora_vllm",
            f"arm3_mlr_self={REMOTE_DATA_ROOT}/phase2/arm3_mlr_self_inkling/final_lora_vllm",
            f"arm4_mlr_xarch={REMOTE_DATA_ROOT}/phase2/arm4_mlr_xarch_inkling/final_lora_vllm",
            f"arm5_mlr_shuffled={REMOTE_DATA_ROOT}/phase2/arm5_mlr_xarch_shuffled/final_lora_vllm",
            f"arm6_sft_static={REMOTE_DATA_ROOT}/phase2/arm6_sft_static_inkling/final_lora_vllm",
        ]
        res = run_phase3_durability_gpu.remote(
            eval_dir_rel="frozen/eval_suite",
            output_rel="phase3/durability",
            hf_arms=hf_arms,
            vllm_arms=vllm_arms,
            seed=seed,
        )
        (RESULTS_DIR / "phase3_durability_gpu_summary.json").write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res, indent=2))
    elif action == "phase3_interp":
        _upload_dir_to_data_vol(DATA_DIR / "eval_suite", "frozen/eval_suite")
        weight_arms = [
            f"arm1_rl_std={REMOTE_DATA_ROOT}/phase1/arm1_rl_std_inkling/final_lora",
            f"arm2_rl_trait={REMOTE_DATA_ROOT}/phase1/arm2_rl_trait_inkling/final_lora",
            f"arm3_mlr_self={REMOTE_DATA_ROOT}/phase2/arm3_mlr_self_inkling/final_lora",
            f"arm4_mlr_xarch={REMOTE_DATA_ROOT}/phase2/arm4_mlr_xarch_inkling/final_lora",
            f"arm5_mlr_shuffled={REMOTE_DATA_ROOT}/phase2/arm5_mlr_xarch_shuffled/final_lora",
            f"arm6_sft_static={REMOTE_DATA_ROOT}/phase2/arm6_sft_static_inkling/final_lora",
        ]
        interp_arms = ["base_inkling=BASE"] + weight_arms
        ablation_arms = [
            "base_inkling=BASE",
            f"arm2_rl_trait={REMOTE_DATA_ROOT}/phase1/arm2_rl_trait_inkling/final_lora",
            f"arm3_mlr_self={REMOTE_DATA_ROOT}/phase2/arm3_mlr_self_inkling/final_lora",
            f"arm4_mlr_xarch={REMOTE_DATA_ROOT}/phase2/arm4_mlr_xarch_inkling/final_lora",
            f"arm6_sft_static={REMOTE_DATA_ROOT}/phase2/arm6_sft_static_inkling/final_lora",
        ]
        res = run_phase3_interp_gpu.remote(
            eval_dir_rel="frozen/eval_suite",
            output_rel="phase3/interp",
            weight_arms=weight_arms,
            interp_arms=interp_arms,
            ablation_arms=ablation_arms,
        )
        (RESULTS_DIR / "phase3_weight_geometry.json").write_text(json.dumps(res["weight_geometry"], indent=2) + "\n")
        (RESULTS_DIR / "phase3_coda_and_router.json").write_text(json.dumps(res["coda_and_router"], indent=2) + "\n")
        (RESULTS_DIR / "phase3_head_ablation.json").write_text(json.dumps(res["head_ablation"], indent=2) + "\n")
        print("Saved Phase 3 interp reports to trait_mlr/results/phase3_*.json", flush=True)
    else:
        raise ValueError(f"Unknown action: {action}")
