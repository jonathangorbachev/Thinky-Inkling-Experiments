#!/usr/bin/env python3
"""Submit a minimal Inkling-2-Mini-Base prompt job to AWS Batch (g6e or g7e)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_REGION = "us-west-2"
S3_REGION = "us-west-2"
BUCKET = "9dlabs-gpu-results-751505270005-us-west-2"
PROJECT = "inkling-2-mini-base"
GPU_TO_QUEUE = {
    "g6": "nined-gpu-g6",
    "g6e": "nined-gpu-g6e",
    "g7e": "nined-gpu-g7e",
}
GPU_TO_JOBDEF = {
    "g6": "nined-inkling2-g6",
    "g6e": "nined-inkling2-g6e",
    "g7e": "nined-inkling2-g7e",
}

CONTAINER_SCRIPT = r"""set -euo pipefail
nvidia-smi
pip install -q --no-cache-dir "transformers>=5.27.0" accelerate safetensors boto3 pillow
python3 -c '
import boto3, os
bucket, key = os.environ["CODE_S3_URI"][5:].split("/", 1)
boto3.client("s3", region_name="us-west-2").download_file(bucket, key, "/tmp/run_prompt.py")
'
python3 /tmp/run_prompt.py \
  --model-id "$MODEL_ID" \
  --prompt "$PROMPT" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --temperature "$TEMPERATURE" \
  --s3-output "$RESULT_S3_URI"
"""


def aws_json(region: str, *args: str, profile: str | None = None) -> dict:
    cmd = ["aws", "--region", region]
    if profile:
        cmd += ["--profile", profile]
    cmd += [*args, "--output", "json"]
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def aws_run(region: str, *args: str, profile: str | None = None) -> None:
    cmd = ["aws", "--region", region]
    if profile:
        cmd += ["--profile", profile]
    cmd += list(args)
    subprocess.check_call(cmd)


def print_logs(region: str, log_stream: str, profile: str | None = None) -> None:
    if not log_stream:
        return
    print(f"\n--- CloudWatch logs ({log_stream}) ---", flush=True)
    data = aws_json(
        region,
        "logs",
        "get-log-events",
        "--log-group-name",
        "/aws/batch/job",
        "--log-stream-name",
        log_stream,
        "--start-from-head",
        profile=profile,
    )
    for ev in data.get("events", []):
        print(ev["message"], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="Hi")
    parser.add_argument("--model-id", default="thinkingmachines/Inkling-2-Mini-Base")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--gpu", default="g6", choices=sorted(GPU_TO_QUEUE))
    parser.add_argument("--region", default=DEFAULT_REGION, choices=["us-west-2", "us-east-1"])
    parser.add_argument("--profile", default=None, help="Optional AWS CLI profile")
    parser.add_argument("--no-wait", action="store_true", help="Return immediately after submit")
    args = parser.parse_args()

    ts = int(time.time())
    repo_dir = Path(__file__).resolve().parent
    script_path = repo_dir / "run_prompt.py"
    code_s3_uri = f"s3://{BUCKET}/{PROJECT}/code/run_prompt_{ts}.py"
    result_s3_uri = f"s3://{BUCKET}/{PROJECT}/runs/prompt_{ts}.json"
    job_queue = GPU_TO_QUEUE[args.gpu]
    job_def = GPU_TO_JOBDEF[args.gpu]

    print(f"Uploading {script_path.name} -> {code_s3_uri}", flush=True)
    aws_run(S3_REGION, "s3", "cp", str(script_path), code_s3_uri, "--only-show-errors", profile=args.profile)

    overrides = {
        "command": ["bash", "-c", CONTAINER_SCRIPT],
        "environment": [
            {"name": "MODEL_ID", "value": args.model_id},
            {"name": "PROMPT", "value": args.prompt},
            {"name": "MAX_NEW_TOKENS", "value": str(args.max_new_tokens)},
            {"name": "TEMPERATURE", "value": str(args.temperature)},
            {"name": "CODE_S3_URI", "value": code_s3_uri},
            {"name": "RESULT_S3_URI", "value": result_s3_uri},
        ],
    }

    job_name = f"inkling2-{args.gpu}-{ts}"
    sub = aws_json(
        args.region,
        "batch",
        "submit-job",
        "--job-name",
        job_name,
        "--job-queue",
        job_queue,
        "--job-definition",
        job_def,
        "--container-overrides",
        json.dumps(overrides),
        profile=args.profile,
    )
    job_id = sub["jobId"]
    print(f"Submitted job {job_name} (id={job_id}) to {job_queue} in {args.region}", flush=True)
    print(f"Result will be written to: {result_s3_uri}", flush=True)

    if args.no_wait:
        return

    last_state = None
    while True:
        desc = aws_json(args.region, "batch", "describe-jobs", "--jobs", job_id, profile=args.profile)
        job = desc["jobs"][0]
        status = job["status"]
        reason = job.get("statusReason", "")
        state = (status, reason)
        if state != last_state:
            print(f"[{time.strftime('%H:%M:%S')}] Status: {status}" + (f" ({reason})" if reason else ""), flush=True)
            last_state = state
        if status in ("SUCCEEDED", "FAILED"):
            log_stream = job.get("container", {}).get("logStreamName", "")
            print_logs(args.region, log_stream, profile=args.profile)
            if status != "SUCCEEDED":
                sys.exit(1)
            return
        time.sleep(10)


if __name__ == "__main__":
    main()
