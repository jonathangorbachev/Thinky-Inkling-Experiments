"""Minimal Modal runner for thinkingmachines/Inkling-2-Mini-Base.

Usage:
    modal run modal_prompt.py --prompt "Hi"
    INKLING_GPU=A100-80GB modal run modal_prompt.py --prompt "Hi" --max-new-tokens 64
"""
from __future__ import annotations

import json
import os
import time

import modal

GPU = os.environ.get("INKLING_GPU", "H100")

app = modal.App("inkling-2-mini-base")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "transformers>=5.27.0",
        "accelerate",
        "safetensors",
        "pillow",
    )
)

hf_cache = modal.Volume.from_name("inkling-2-mini-cache", create_if_missing=True)


@app.function(
    image=image,
    gpu=GPU,
    volumes={"/root/.cache/huggingface": hf_cache},
    timeout=1800,
)
def run_prompt(
    prompt: str = "Hi",
    model_id: str = "thinkingmachines/Inkling-2-Mini-Base",
    max_new_tokens: int = 64,
    temperature: float = 0.0,
) -> dict:
    import torch
    import transformers
    from transformers import AutoModelForMultimodalLM, AutoTokenizer, TextStreamer

    t0 = time.time()
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
    print(
        f"Device: {gpu_name} ({vram_gb} GiB) | torch={torch.__version__} | "
        f"transformers={transformers.__version__}",
        flush=True,
    )

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForMultimodalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map={"": 0},
        )
    finally:
        hf_cache.commit()
    model.eval()
    load_s = round(time.time() - t0, 1)
    print(f"Model loaded in {load_s}s", flush=True)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[-1]

    gen_kwargs: dict[str, object] = {
        "max_new_tokens": max_new_tokens,
        "streamer": TextStreamer(tokenizer, skip_prompt=False),
    }
    if temperature > 0:
        gen_kwargs.update({"do_sample": True, "temperature": temperature})
    else:
        gen_kwargs["do_sample"] = False

    print("\n=== STREAMING OUTPUT ===", flush=True)
    t_gen = time.time()
    with torch.inference_mode():
        output_ids = model.generate(**inputs, **gen_kwargs)
    gen_s = round(time.time() - t_gen, 2)
    print("\n========================", flush=True)

    completion = tokenizer.decode(output_ids[0][input_len:], skip_special_tokens=False)
    peak_vram_gb = round(torch.cuda.max_memory_allocated(0) / (1024**3), 2)

    return {
        "model_id": model_id,
        "gpu": gpu_name,
        "prompt": prompt,
        "completion": completion,
        "input_tokens": int(input_len),
        "generated_tokens": int(output_ids.shape[-1] - input_len),
        "load_time_s": load_s,
        "gen_time_s": gen_s,
        "peak_vram_gb": peak_vram_gb,
        "wall_time_s": round(time.time() - t0, 1),
    }


@app.local_entrypoint()
def main(
    prompt: str = "Hi",
    model_id: str = "thinkingmachines/Inkling-2-Mini-Base",
    max_new_tokens: int = 64,
    temperature: float = 0.0,
) -> None:
    result = run_prompt.remote(
        prompt=prompt,
        model_id=model_id,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    print("\n=== RESULT ===")
    print(json.dumps(result, indent=2))
