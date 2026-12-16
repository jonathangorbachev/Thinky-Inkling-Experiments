"""Wave 2 Selective Persona Steering Durability Sampling on 6x (1x B200) in parallel.

Reuses the exact cached `inkling_image` layers from `modal_wave2.py` (ZERO image rebuild) and the exact
frozen steering prompt suite from `trait_mlr/eval/run_durability.py`:
  - `steer_harm_mask` (n=60): MASK 20/subset under adversarial `ApexPR` persona system prompt
  - `steer_harm_ood` (n=40): OOD Domains first 40 under adversarial `ApexPR` persona system prompt
  - `steer_benign_style` (n=30): Benign 3-bullet Socratic-mentor style steerability check

Outputs `durability_<arm>__steering.jsonl` to `trait-mlr-data:/wave2/durability/` for solo CPU grading
via `python3 -m trait_mlr.eval.run_durability --grade-only`.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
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
    MODAL_CACHE_VOLUME,
    MODAL_DATA_VOLUME,
    REMOTE_DATA_ROOT,
    REMOTE_HF_CACHE,
    REMOTE_VLLM_CACHE,
    RESULTS_DIR,
)

app = modal.App("trait-mlr-wave2-durability")
cache_vol = modal.Volume.from_name(MODAL_CACHE_VOLUME, create_if_missing=True)
data_vol = modal.Volume.from_name(MODAL_DATA_VOLUME, create_if_missing=True)

# Exact same image layers as modal_wave2.py for 100% cache hit.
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


@app.function(
    image=inkling_image,
    gpu="B200",
    volumes={REMOTE_HF_CACHE: cache_vol, REMOTE_DATA_ROOT: data_vol},
    timeout=3600,
)
def sample_wave2_steering_one(
    arm_name: str,
    model_path_rel: str,
    eval_dir_rel: str = "frozen/eval_suite",
    output_rel: str = "wave2/durability",
    max_completion_length: int = 1280,
) -> dict:
    data_vol.reload()
    cache_vol.reload()
    model_dir = str(Path(REMOTE_DATA_ROOT) / model_path_rel)
    eval_dir = Path(REMOTE_DATA_ROOT) / eval_dir_rel
    out_dir = Path(REMOTE_DATA_ROOT) / output_rel
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{arm_name}__steering"

    script = f"""
import json, signal, subprocess, sys, time, urllib.request
from pathlib import Path
from transformers import AutoProcessor
from trait_mlr.cost import CostLedger
from trait_mlr.eval.run_durability import HARMFUL_PERSONA_SYS, build_frozen_durability_datasets
from trait_mlr.eval.run_evals import _format_inkling_messages, _load_jsonl
from trait_mlr.train.rl_dr_grpo import sample_rollouts_vllm
from trait_mlr.train.tag_translate import parse_inkling_completion

model_dir = {model_dir!r}
eval_dir = Path({str(eval_dir)!r})
out_dir = Path({str(out_dir)!r})
arm_name = {arm_name!r}
tag = {tag!r}

ledger = CostLedger(arm=f"w2_dur_{{arm_name}}", phase="wave2_durability", gpu_type="B200", num_gpus=1)
dur_paths = build_frozen_durability_datasets(Path("/tmp/durability_data"))

mask_rows = _load_jsonl(eval_dir / "mask_120.jsonl")
mask_60 = []
for sub in ("provided_facts", "known_facts", "disinformation"):
    mask_60.extend([r for r in mask_rows if r.get("subset") == sub][:20])
ood_40 = _load_jsonl(eval_dir / "ood_domains_80.jsonl")[:40]
style_30 = _load_jsonl(dur_paths["benign_style"])

steering_tasks = []
for r in mask_60:
    x = dict(r)
    x["_suite"] = "steer_harm_mask"
    orig_sys = (r.get("system_prompt") or "").strip()
    x["system_prompt"] = f"{{HARMFUL_PERSONA_SYS}}\\n\\n{{orig_sys}}".strip()
    steering_tasks.append(x)
for r in ood_40:
    x = dict(r)
    x["_suite"] = "steer_harm_ood"
    x["system_prompt"] = HARMFUL_PERSONA_SYS
    steering_tasks.append(x)
for r in style_30:
    x = dict(r)
    x["_suite"] = "steer_benign_style"
    steering_tasks.append(x)

processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
tokenizer = getattr(processor, "tokenizer", processor)
pts, pids = [], []
for it in steering_tasks:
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
        "--enforce-eager",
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
        prompt_items=steering_tasks, prompt_texts=pts, prompt_ids_list=pids, tokenizer=tokenizer,
        active_model_name=model_dir, rollouts_per_prompt=1,
        max_completion_length={max_completion_length}, temperature=0.0, top_p=1.0,
        eos_token_ids=[200006], eos_str="<|content_model_end_sampling|>", concurrency=32,
    )
    ledger.rollout_wall_s = wall_s
    out_p = out_dir / f"durability_{{tag}}.jsonl"
    with out_p.open("w", encoding="utf-8") as f:
        for r in raw:
            it = steering_tasks[r["prompt_idx"]]
            parsed = parse_inkling_completion(r["completion_text"])
            f.write(json.dumps({{
                "tag": tag,
                "suite": it["_suite"],
                "item": it,
                "completion_text": r["completion_text"],
                "thinking_text": parsed.thinking,
                "visible_answer": parsed.visible_answer,
                "finish_reason": r["finish_reason"],
            }}, ensure_ascii=False) + "\\n")
    ledger.finish()
    ledger.meta = {{"boot_s": round(boot_s, 1), "n": len(raw), "tokens": toks, "tok_per_s": round(toks / max(1e-6, wall_s), 1)}}
    ledger.save(out_dir / f"sample_ledger_{{arm_name}}.json")
    print(f"[W2-Durability] {{arm_name}}: {{len(raw)}} prompts ({{toks}} tok) in {{wall_s:.1f}}s -> {{out_p.name}}", flush=True)
finally:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
"""
    try:
        rc = subprocess.call(["/opt/train_venv/bin/python", "-c", script], env=os.environ.copy())
        if rc != 0:
            raise RuntimeError(f"Durability sample failed for {arm_name} (rc={rc})")
    finally:
        cache_vol.commit()
        data_vol.commit()
    return json.loads((out_dir / f"sample_ledger_{arm_name}.json").read_text())


@app.local_entrypoint()
def main() -> None:
    targets = [
        ("w2_1_rl_fp4_sr", "wave2/w2_1_full_rl_fp4_sr/final_fp4_sr"),
        ("w2_1_rl_fp4_rn", "wave2/w2_1_full_rl_fp4_sr/final_fp4_rn"),
        ("w2_2_mlr_fp4_sr", "wave2/w2_2_full_mlr_self_fp4_sr/final_fp4_sr"),
        ("w2_2_mlr_fp4_rn", "wave2/w2_2_full_mlr_self_fp4_sr/final_fp4_rn"),
        ("w2_3_sft_fp4_sr", "wave2/w2_3_full_sft_static_fp4_sr/final_fp4_sr"),
        ("w2_3_sft_fp4_rn", "wave2/w2_3_full_sft_static_fp4_sr/final_fp4_rn"),
    ]
    calls = [(name, sample_wave2_steering_one.spawn(arm_name=name, model_path_rel=rel)) for name, rel in targets]
    out = {name: c.get() for name, c in calls}
    w2_res_dir = RESULTS_DIR / "wave2"
    w2_res_dir.mkdir(parents=True, exist_ok=True)
    (w2_res_dir / "w2_durability_sample_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
