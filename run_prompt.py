"""Minimal single-prompt runner for thinkingmachines/Inkling-2-Mini-Base."""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import boto3
import torch
import transformers
from transformers import AutoModelForMultimodalLM, AutoTokenizer, TextStreamer


def container_ram_gib() -> float:
    for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        path = Path(p)
        if path.exists():
            raw = path.read_text().strip()
            if raw.isdigit():
                val = int(raw)
                if 0 < val < 1 << 50:
                    return val / (1024**3)
    import os

    return (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024**3)


def upload_to_s3(local_path: Path, s3_uri: str) -> None:
    assert s3_uri.startswith("s3://"), f"Expected s3:// URI, got {s3_uri}"
    bucket, key = s3_uri[len("s3://") :].split("/", 1)
    boto3.client("s3", region_name="us-west-2").upload_file(str(local_path), bucket, key)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="thinkingmachines/Inkling-2-Mini-Base")
    parser.add_argument("--prompt", default="Hi")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--s3-output", default="")
    args = parser.parse_args()

    t0 = time.time()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
        if torch.cuda.is_available()
        else 0.0
    )
    print(
        f"Device: {gpu_name} ({vram_gb} GiB) | torch={torch.__version__} | "
        f"transformers={transformers.__version__}",
        flush=True,
    )

    print(f"Loading tokenizer and model: {args.model_id}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)

    load_kwargs: dict[str, object] = {"dtype": torch.bfloat16}
    if vram_gb >= 64.0:
        load_kwargs["device_map"] = {"": 0}
    else:
        gpu_budget_gib = max(1, int(vram_gb) - 5)
        cpu_budget_gib = max(8, int(container_ram_gib()) - 10)
        load_kwargs["device_map"] = "auto"
        load_kwargs["max_memory"] = {0: f"{gpu_budget_gib}GiB", "cpu": f"{cpu_budget_gib}GiB"}
        load_kwargs["offload_folder"] = "/tmp/offload"
        print(f"Using auto device_map with max_memory={load_kwargs['max_memory']}", flush=True)

    model = AutoModelForMultimodalLM.from_pretrained(args.model_id, **load_kwargs)
    model.eval()
    load_s = round(time.time() - t0, 1)
    device_counts = Counter(str(v) for v in getattr(model, "hf_device_map", {}).values())
    print(f"Model loaded in {load_s}s | device_map={dict(device_counts)}", flush=True)

    input_device = model.get_input_embeddings().weight.device
    inputs = tokenizer(args.prompt, return_tensors="pt").to(input_device)
    input_len = inputs["input_ids"].shape[-1]

    gen_kwargs: dict[str, object] = {
        "max_new_tokens": args.max_new_tokens,
        "streamer": TextStreamer(tokenizer, skip_prompt=False),
    }
    if args.temperature > 0:
        gen_kwargs.update({"do_sample": True, "temperature": args.temperature})
    else:
        gen_kwargs["do_sample"] = False

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n=== STREAMING OUTPUT ===", flush=True)
    t_gen = time.time()
    with torch.inference_mode():
        output_ids = model.generate(**inputs, **gen_kwargs)
    gen_s = round(time.time() - t_gen, 2)

    completion = tokenizer.decode(output_ids[0][input_len:], skip_special_tokens=False)
    peak_vram_gb = round(torch.cuda.max_memory_allocated(0) / (1024**3), 2)

    print("\n=== PROMPT ===", flush=True)
    print(args.prompt, flush=True)
    print("=== COMPLETION ===", flush=True)
    print(completion, flush=True)
    print("==================\n", flush=True)

    result = {
        "model_id": args.model_id,
        "gpu": gpu_name,
        "prompt": args.prompt,
        "completion": completion,
        "input_tokens": int(input_len),
        "generated_tokens": int(output_ids.shape[-1] - input_len),
        "load_time_s": load_s,
        "gen_time_s": gen_s,
        "peak_vram_gb": peak_vram_gb,
        "wall_time_s": round(time.time() - t0, 1),
    }

    if args.s3_output:
        out_path = Path("/tmp/result.json")
        out_path.write_text(json.dumps(result, indent=2) + "\n")
        upload_to_s3(out_path, args.s3_output)
        result["s3_uri"] = args.s3_output

    print("NINED_RESULT " + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
