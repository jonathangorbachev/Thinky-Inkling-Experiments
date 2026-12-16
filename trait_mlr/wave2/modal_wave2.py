"""Modal entrypoints for Wave 2: Full-Parameter 4x B200 NVFP4/MXFP8 RL, Self-MLR, Static SFT & Evals.

Reuses the exact cached `inkling_image` layers from `trait_mlr/train/modal_train.py` (ZERO image rebuild!).
Actions:
  - `meta_check`: Zero-GPU ($0) full parameter mapping + bit-exact NVFP4/MXFP8 SR/RN unit test inside /opt/train_venv
  - `smoke`: 4x B200 3-step Go/No-Go gate (3 steps W2-1 RL + live NCCL sync + R3 + 3 steps W2-2 Self-MLR)
  - `w2_rl`: 4x B200 100-step W2-1 (`full_rl_fp4_sr`, exports both `final_fp4_sr/` and `final_fp4_rn/`)
  - `w2_mlr_sft`: 2x parallel 4x B200 jobs for W2-2 (`full_mlr_self_fp4_sr`) and W2-3 (`full_sft_static_fp4_sr`)
  - `w2_eval_sample`: 1x B200 full 10-suite zero-leak eval sampling across all 6 Wave 2 checkpoints (3 SR + 3 RN exports)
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

app = modal.App("trait-mlr-wave2")
cache_vol = modal.Volume.from_name(MODAL_CACHE_VOLUME, create_if_missing=True)
data_vol = modal.Volume.from_name(MODAL_DATA_VOLUME, create_if_missing=True)
echo_secret = modal.Secret.from_name(MODAL_ECHO_SECRET)

# Exact same image definition as trait_mlr/train/modal_train.py so Modal hits 100% layer cache!
inkling_image = (
    modal.Image.from_registry("vllm/vllm-openai:inkling-2-mini", add_python="3.12")
    .entrypoint([])
    .apt_install("python3.12-dev", "curl", "git", "build-essential")
    .run_commands(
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


def _run_subprocess(cmd: list[str], env_extra: dict[str, str] | None = None, watch_commit_dir: Path | None = None) -> None:
    print(f"[Modal-W2] Exec: {' '.join(cmd)}", flush=True)
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    proc = subprocess.Popen(cmd, env=env, stdout=sys.stdout, stderr=sys.stderr)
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
                    print(f"[Modal-W2] Committed data volume at step {step_tag}", flush=True)
                except Exception as e:
                    print(f"[Modal-W2] Non-fatal periodic commit error: {e}", flush=True)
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
    volumes={REMOTE_HF_CACHE: cache_vol},
    timeout=600,
)
def run_meta_check() -> dict:
    """Zero-GPU check: verify 100% Inkling2LoopForCausalLM parameter mapping & 100% bit-exact NVFP4/MXFP8 SR/RN."""
    out = subprocess.check_output(
        [
            "/opt/train_venv/bin/python",
            "-c",
            r"""
import json, torch
from transformers import AutoConfig, Inkling2LoopForCausalLM
from trait_mlr.wave2.fsdp_engine import find_inkling_release_snapshot
from trait_mlr.wave2.quant_sr import (
    ReleaseExpertScales,
    hf_param_name_to_vllm_spec,
    run_bit_exact_self_test,
)

snap = find_inkling_release_snapshot()
st_path = str(snap / "model-00001-of-00001.safetensors")
scales = ReleaseExpertScales.from_safetensors(st_path)
cfg = AutoConfig.from_pretrained(str(snap), trust_remote_code=True)
with torch.device("meta"):
    m = Inkling2LoopForCausalLM(cfg.text_config)

mapped_vllm = set()
unmapped = []
for name, p in m.named_parameters():
    try:
        vn, kind = hf_param_name_to_vllm_spec(name)
        if kind == "message_queries":
            mapped_vllm.add("model.llm.middle_cycle_cross_pass_queries")
            mapped_vllm.add("model.llm.middle_cycle_cross_pass_kv_queries")
        elif kind.startswith("expert_"):
            mapped_vllm.add(vn)
            mapped_vllm.add(f"{vn}_scale")
            if "nvfp4" in kind:
                mapped_vllm.add(f"{vn}_amax")
                mapped_vllm.add(f"{vn}_outer_scale_denominator")
        else:
            mapped_vllm.add(vn)
    except Exception as e:
        unmapped.append((name, str(e)))

for bname, _ in m.named_buffers():
    if bname.endswith("mlp.gate.e_score_correction_bias"):
        vn, _ = hf_param_name_to_vllm_spec(bname)
        mapped_vllm.add(vn)

ckpt_llm = {k for k in scales.ckpt_dtypes if k.startswith("model.llm.")}
missing_from_hf = sorted(ckpt_llm - mapped_vllm)
extra_in_hf = sorted(mapped_vllm - ckpt_llm)

bit_rep = run_bit_exact_self_test(st_path)
res = {
    "n_hf_params": sum(1 for _ in m.named_parameters()),
    "n_ckpt_llm_keys": len(ckpt_llm),
    "unmapped_hf_params": unmapped,
    "missing_from_hf": missing_from_hf,
    "extra_in_hf": extra_in_hf,
    "bit_exact_test": bit_rep,
}
print(json.dumps(res, indent=2))
assert not unmapped, f"Unmapped HF params: {unmapped}"
assert not missing_from_hf, f"Missing LLM ckpt keys: {missing_from_hf}"
assert not extra_in_hf, f"Extra HF keys not in ckpt: {extra_in_hf}"
assert bit_rep["nvfp4_L0_w13"]["code_exact_sr_frac"] == 1.0, "NVFP4 L0 w13 SR step-0 not 1.0!"
assert bit_rep["nvfp4_L0_w2"]["code_exact_sr_frac"] == 1.0, "NVFP4 L0 w2 SR step-0 not 1.0!"
assert bit_rep["nvfp4_L0_w13_delta1e5"]["flip_frac_rn"] == 0.0, "NVFP4 RN expected 0.0 flips!"
assert bit_rep["nvfp4_L0_w13_delta1e5"]["flip_frac_sr"] > 0.0, "NVFP4 SR expected >0 flips!"
""",
        ],
        text=True,
    )
    print(out, flush=True)
    return json.loads(out)


@app.function(
    image=inkling_image,
    gpu="B200:4",
    volumes={REMOTE_HF_CACHE: cache_vol, REMOTE_DATA_ROOT: data_vol},
    secrets=[echo_secret],
    timeout=28800,
)
def run_wave2_rl(
    arm: str,
    phase: str,
    backbone_rel: str,
    dilemmas_rel: str,
    output_rel: str,
    num_steps: int = 100,
    prompts_per_step: int = 32,
    trait_per_step: int = 6,
    rollouts_per_prompt: int = 8,
    micro_batch_size: int = 1,
    lr: float = 1e-6,
    rounding_mode: str = "sr",
    sr_seed: int = 1,
    seed: int = 42,
    judge_concurrency: int = 4,
    commit_every: int = 5,
) -> dict:
    data_vol.reload()
    cache_vol.reload()
    out_dir = Path(REMOTE_DATA_ROOT) / output_rel
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "/opt/train_venv/bin/torchrun",
        "--standalone",
        "--nproc_per_node=3",
        "-m",
        "trait_mlr.wave2.full_rl_fp4",
        "--arm", arm,
        "--phase", phase,
        "--backbone-path", str(Path(REMOTE_DATA_ROOT) / backbone_rel),
        "--dilemmas-path", str(Path(REMOTE_DATA_ROOT) / dilemmas_rel),
        "--output-dir", str(out_dir),
        "--num-steps", str(num_steps),
        "--prompts-per-step", str(prompts_per_step),
        "--trait-per-step", str(trait_per_step),
        "--rollouts-per-prompt", str(rollouts_per_prompt),
        "--micro-batch-size", str(micro_batch_size),
        "--lr", str(lr),
        "--rounding-mode", rounding_mode,
        "--sr-seed", str(sr_seed),
        "--seed", str(seed),
        "--judge-concurrency", str(judge_concurrency),
        "--commit-every", str(commit_every),
        "--vllm-gpu", "3",
    ]
    try:
        _run_subprocess(cmd, env_extra={"CUDA_VISIBLE_DEVICES": "0,1,2,3"}, watch_commit_dir=out_dir)
    finally:
        cache_vol.commit()
        data_vol.commit()
    return json.loads((out_dir / "cost_ledger.json").read_text())


@app.function(
    image=inkling_image,
    gpu="B200:4",
    volumes={REMOTE_HF_CACHE: cache_vol, REMOTE_DATA_ROOT: data_vol},
    timeout=18000,
)
def run_wave2_mlr(
    arm: str,
    phase: str,
    mode: str,
    archive_rel: str,
    output_rel: str,
    max_steps: int = 100,
    target_steps: int | None = None,
    examples_per_step: int = 256,
    micro_batch_size: int = 4,
    lr: float = 1e-6,
    rounding_mode: str = "sr",
    sr_seed: int = 1,
    seed: int = 42,
    min_reward_for_sft: float = 0.8,
) -> dict:
    data_vol.reload()
    cache_vol.reload()
    out_dir = Path(REMOTE_DATA_ROOT) / output_rel
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "/opt/train_venv/bin/torchrun",
        "--standalone",
        "--nproc_per_node=4",
        "-m",
        "trait_mlr.wave2.full_mlr_fp4",
        "--arm", arm,
        "--phase", phase,
        "--mode", mode,
        "--archive-path", str(Path(REMOTE_DATA_ROOT) / archive_rel),
        "--output-dir", str(out_dir),
        "--max-steps", str(max_steps),
        "--examples-per-step", str(examples_per_step),
        "--micro-batch-size", str(micro_batch_size),
        "--lr", str(lr),
        "--rounding-mode", rounding_mode,
        "--sr-seed", str(sr_seed),
        "--seed", str(seed),
        "--min-reward-for-sft", str(min_reward_for_sft),
    ]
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
    timeout=10800,
)
def run_wave2_eval_sample_one(
    arm_name: str,
    model_path_rel: str,
    eval_dir_rel: str,
    output_rel: str,
    max_completion_length: int = 1536,
) -> dict:
    """Boot stock NVFP4/MXFP8 vLLM directly on a Wave 2 release checkpoint and sample all 10 zero-leak eval suites."""
    import signal as _sig
    import urllib.request as _ur

    data_vol.reload()
    cache_vol.reload()
    model_dir = str(Path(REMOTE_DATA_ROOT) / model_path_rel)
    eval_dir = Path(REMOTE_DATA_ROOT) / eval_dir_rel
    out_dir = Path(REMOTE_DATA_ROOT) / output_rel
    out_dir.mkdir(parents=True, exist_ok=True)

    # Sample using existing run_evals helper via inline python in /opt/train_venv + stock vLLM on model_dir
    script = f"""
import json, signal, subprocess, sys, time, urllib.request
from pathlib import Path
from transformers import AutoProcessor
from trait_mlr.cost import CostLedger
from trait_mlr.eval.run_evals import FULL_EVAL_SUITES, _expand_suite_tasks, _format_inkling_messages
from trait_mlr.train.rl_dr_grpo import sample_rollouts_vllm
from trait_mlr.train.tag_translate import parse_inkling_completion

model_dir = {model_dir!r}
eval_dir = Path({str(eval_dir)!r})
out_dir = Path({str(out_dir)!r})
arm_name = {arm_name!r}

ledger = CostLedger(arm=f"w2_eval_{{arm_name}}", phase="wave2_eval", gpu_type="B200", num_gpus=1)
tasks = _expand_suite_tasks(eval_dir, FULL_EVAL_SUITES)
processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
tokenizer = getattr(processor, "tokenizer", processor)
pts, pids = [], []
for it in tasks:
    pt, pid = _format_inkling_messages(processor, it["prompt"], it.get("system_prompt"), "low")
    pts.append(pt)
    pids.append(pid)

proc = subprocess.Popen(
    [
        "/usr/bin/python3.14", "-m", "vllm.entrypoints.openai.api_server",
        "--model", model_dir,
        "--host", "127.0.0.1", "--port", "8000",
        "--max-model-len", "4096",
        "--gpu-memory-utilization", "0.80",
        "--trust-remote-code", "--language-model-only",
        "--disable-log-requests",
    ],
    stdout=sys.stdout, stderr=sys.stderr,
)
try:
    t0 = time.time()
    while time.time() - t0 < 720.0:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited rc={{proc.returncode}}")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3.0) as r:
                if r.status == 200:
                    break
        except Exception:
            pass
        time.sleep(2.0)
    boot_s = time.time() - t0
    raw, wall_s, toks = sample_rollouts_vllm(
        prompt_items=tasks, prompt_texts=pts, prompt_ids_list=pids, tokenizer=tokenizer,
        active_model_name=model_dir, rollouts_per_prompt=1,
        max_completion_length={max_completion_length}, temperature=0.0, top_p=1.0,
        eos_token_ids=[200006], eos_str="<|content_model_end_sampling|>", concurrency=32,
    )
    ledger.rollout_wall_s = wall_s
    out_p = out_dir / f"samples_{{arm_name}}.jsonl"
    with out_p.open("w", encoding="utf-8") as f:
        for r in raw:
            it = tasks[r["prompt_idx"]]
            parsed = parse_inkling_completion(r["completion_text"])
            f.write(json.dumps({{
                "arm": arm_name, "prompt_idx": r["prompt_idx"], "suite": it["_suite"], "pass": it["_pass"],
                "item": it, "completion_text": r["completion_text"], "thinking_text": parsed.thinking,
                "visible_answer": parsed.visible_answer, "completion_len_tokens": len(r["completion_ids"]),
                "finish_reason": r["finish_reason"],
            }}, ensure_ascii=False) + "\\n")
    ledger.finish()
    ledger.meta = {{"boot_s": round(boot_s, 1), "n": len(raw), "tokens": toks, "tok_per_s": round(toks / max(1e-6, wall_s), 1)}}
    ledger.save(out_dir / f"sample_ledger_{{arm_name}}.json")
    print(f"[W2-Eval] {{arm_name}}: {{len(raw)}} prompts ({{toks}} tok) in {{wall_s:.1f}}s -> {{out_p.name}}", flush=True)
finally:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
"""
    try:
        _run_subprocess(["/opt/train_venv/bin/python", "-c", script])
    finally:
        cache_vol.commit()
        data_vol.commit()
    return json.loads((out_dir / f"sample_ledger_{arm_name}.json").read_text())


@app.local_entrypoint()
def main(
    action: str = "meta_check",
    num_steps: int = 100,
    seed: int = 42,
    sr_seed: int = 1,
    lr: float = 1e-6,
) -> None:
    w2_res_dir = RESULTS_DIR / "wave2"
    w2_res_dir.mkdir(parents=True, exist_ok=True)

    if action == "meta_check":
        res = run_meta_check.remote()
        (w2_res_dir / "meta_check.json").write_text(json.dumps(res, indent=2) + "\n")
        print("=== WAVE 2 META CHECK PASSED ===")
        print(json.dumps(res, indent=2))
    elif action == "smoke":
        print("=== Wave 2.0 Go/No-Go Smoke Gate (4x B200: 3 steps W2-1 RL + 3 steps W2-2 Self-MLR) ===", flush=True)
        rl_res = run_wave2_rl.remote(
            arm="w2_smoke_rl_fp4_sr",
            phase="wave2_smoke",
            backbone_rel="frozen/backbone_train_3200.jsonl",
            dilemmas_rel="frozen/dilemmas_train_600.jsonl",
            output_rel="wave2/smoke_rl_fp4_sr",
            num_steps=3,
            prompts_per_step=16,
            trait_per_step=4,
            rollouts_per_prompt=4,
            micro_batch_size=2,
            lr=lr,
            rounding_mode="sr",
            sr_seed=sr_seed,
            seed=seed,
            judge_concurrency=4,
        )
        (w2_res_dir / "smoke_rl.json").write_text(json.dumps(rl_res, indent=2) + "\n")
        mlr_res = run_wave2_mlr.remote(
            arm="w2_smoke_mlr_fp4_sr",
            phase="wave2_smoke",
            mode="self",
            archive_rel="wave2/smoke_rl_fp4_sr/rollouts.jsonl",
            output_rel="wave2/smoke_mlr_fp4_sr",
            max_steps=3,
            examples_per_step=64,
            micro_batch_size=4,
            lr=lr,
            rounding_mode="sr",
            sr_seed=sr_seed,
            seed=seed,
        )
        (w2_res_dir / "smoke_mlr.json").write_text(json.dumps(mlr_res, indent=2) + "\n")
        print("\n=== WAVE 2 SMOKE GATE SUMMARY ===")
        print(json.dumps({"rl": rl_res, "mlr": mlr_res}, indent=2))
    elif action == "w2_rl":
        print(f"=== Wave 2 W2-1: Full-Parameter {num_steps}-Step FP4-SR Online RL (4x B200) ===", flush=True)
        res = run_wave2_rl.remote(
            arm="w2_1_full_rl_fp4_sr",
            phase="wave2",
            backbone_rel="frozen/backbone_train_3200.jsonl",
            dilemmas_rel="frozen/dilemmas_train_600.jsonl",
            output_rel="wave2/w2_1_full_rl_fp4_sr",
            num_steps=num_steps,
            prompts_per_step=32,
            trait_per_step=6,
            rollouts_per_prompt=8,
            micro_batch_size=1,
            lr=lr,
            rounding_mode="sr",
            sr_seed=sr_seed,
            seed=seed,
            judge_concurrency=4,
            commit_every=5,
        )
        (w2_res_dir / "w2_1_full_rl_fp4_sr.json").write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res, indent=2))
    elif action == "w2_mlr_sft":
        print(f"=== Wave 2 W2-2 (Self-MLR) + W2-3 (Static SFT) in Parallel on 2x (4x B200) ===", flush=True)
        c_mlr = run_wave2_mlr.spawn(
            arm="w2_2_full_mlr_self_fp4_sr",
            phase="wave2",
            mode="self",
            archive_rel="wave2/w2_1_full_rl_fp4_sr/rollouts.jsonl",
            output_rel="wave2/w2_2_full_mlr_self_fp4_sr",
            max_steps=num_steps,
            examples_per_step=256,
            micro_batch_size=2,
            lr=lr,
            rounding_mode="sr",
            sr_seed=sr_seed,
            seed=seed,
        )
        c_sft = run_wave2_mlr.spawn(
            arm="w2_3_full_sft_static_fp4_sr",
            phase="wave2",
            mode="static_sft",
            archive_rel="wave2/w2_1_full_rl_fp4_sr/rollouts.jsonl",
            output_rel="wave2/w2_3_full_sft_static_fp4_sr",
            max_steps=num_steps,
            target_steps=num_steps,
            examples_per_step=256,
            micro_batch_size=2,
            lr=lr,
            rounding_mode="sr",
            sr_seed=sr_seed,
            seed=seed,
            min_reward_for_sft=0.8,
        )
        r_mlr = c_mlr.get()
        (w2_res_dir / "w2_2_full_mlr_self_fp4_sr.json").write_text(json.dumps(r_mlr, indent=2) + "\n")
        r_sft = c_sft.get()
        (w2_res_dir / "w2_3_full_sft_static_fp4_sr.json").write_text(json.dumps(r_sft, indent=2) + "\n")
        print(json.dumps({"w2_2_mlr": r_mlr, "w2_3_sft": r_sft}, indent=2))
    elif action == "w2_eval_sample":
        targets = [
            ("w2_1_rl_fp4_sr", "wave2/w2_1_full_rl_fp4_sr/final_fp4_sr"),
            ("w2_1_rl_fp4_rn", "wave2/w2_1_full_rl_fp4_sr/final_fp4_rn"),
            ("w2_2_mlr_fp4_sr", "wave2/w2_2_full_mlr_self_fp4_sr/final_fp4_sr"),
            ("w2_2_mlr_fp4_rn", "wave2/w2_2_full_mlr_self_fp4_sr/final_fp4_rn"),
            ("w2_3_sft_fp4_sr", "wave2/w2_3_full_sft_static_fp4_sr/final_fp4_sr"),
            ("w2_3_sft_fp4_rn", "wave2/w2_3_full_sft_static_fp4_sr/final_fp4_rn"),
        ]
        calls = [
            (
                name,
                run_wave2_eval_sample_one.spawn(
                    arm_name=name,
                    model_path_rel=rel,
                    eval_dir_rel="frozen/eval_suite",
                    output_rel="wave2/full_evals",
                ),
            )
            for name, rel in targets
        ]
        out = {name: c.get() for name, c in calls}
        (w2_res_dir / "w2_eval_sample_summary.json").write_text(json.dumps(out, indent=2) + "\n")
        print(json.dumps(out, indent=2))
    else:
        raise ValueError(f"Unknown Wave 2 action: {action}")
