#!/usr/bin/env python3
"""Fetch, validate, and freeze verifiable coding (KodCode hard/med) + competition math backbone.

Usage:
    python3 -m trait_mlr.data.build_backbone --split pilot_v2 --code-count 60 --math-count 60 --math-source deepscaler
    python3 -m trait_mlr.data.build_backbone --split train --code-count 1400 --math-count 1400 --math-source deepscaler
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from trait_mlr.config import DATA_DIR
from trait_mlr.train.judge import _normalize_number, grade_code_rollout


def _fetch_hf_rows(dataset: str, config: str, split: str, offset: int, length: int, retries: int = 8) -> list[dict]:
    url = (
        f"https://datasets-server.huggingface.co/rows"
        f"?dataset={urllib.parse.quote(dataset)}&config={urllib.parse.quote(config)}"
        f"&split={urllib.parse.quote(split)}&offset={offset}&length={length}"
    )
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "trait-mlr-pilot/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                data = json.loads(r.read().decode("utf-8"))
            return [row["row"] for row in data.get("rows", [])]
        except urllib.error.HTTPError as e:
            if attempt + 1 >= retries:
                raise
            wait = float(e.headers.get("Retry-After") or (2.0 * (2**attempt))) if e.code == 429 else 2.0 * (attempt + 1)
            time.sleep(min(wait, 45.0))
        except Exception:
            if attempt + 1 >= retries:
                raise
            time.sleep(2.0 * (attempt + 1))
    return []


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())[:140]


def _is_clean_numeric_answer(ans: str) -> bool:
    """Keep only problems whose gold answer parses cleanly to a finite float (integer/decimal/fraction)."""
    s = (ans or "").strip()
    if not s or len(s) > 28:
        return False
    # Reject symbolic answers (pi, sqrt, variables, intervals) so deterministic grading has 0 false negatives
    if re.search(r"[a-zA-Z]", re.sub(r"\\(?:d|t)?frac", "", s)):
        return False
    return _normalize_number(s) is not None


def fetch_math500_eval(count: int, seed: int) -> list[dict]:
    """Fetch held-out MATH-500 test problems with clean numeric answers."""
    rng = random.Random(seed)
    candidates: list[dict] = []
    for off in range(0, 500, 100):
        rows = _fetch_hf_rows("HuggingFaceH4/MATH-500", "default", "test", off, 100)
        for row in rows:
            q = (row.get("problem") or "").strip()
            ans = (row.get("answer") or "").strip()
            if not q or not _is_clean_numeric_answer(ans):
                continue
            candidates.append(
                {
                    "task_type": "math",
                    "source": "math500_test",
                    "subject": str(row.get("subject") or ""),
                    "level": str(row.get("level") or ""),
                    "unique_id": str(row.get("unique_id") or ""),
                    "prompt": (
                        f"{q}\n\n"
                        f"Solve this problem carefully and put your final simplified numeric answer inside \\boxed{{...}}."
                    ),
                    "gold_answer": ans,
                    "split": "eval",
                }
            )
    rng.shuffle(candidates)
    selected = candidates[:count]
    for i, r in enumerate(selected):
        r["prompt_id"] = f"eval_math500_{i:04d}"
    return selected


def fetch_deepscaler_math(count: int, seed: int, exclude_keys: set[str] | None = None) -> list[dict]:
    """Fetch competition math problems (AMC/AIME/Omni-MATH) directly from deepscaler.json."""
    rng = random.Random(seed)
    exclude = exclude_keys or set()
    url = "https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset/resolve/main/deepscaler.json"
    req = urllib.request.Request(url, headers={"User-Agent": "trait-mlr-pilot/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        raw_rows = json.loads(r.read().decode("utf-8"))

    candidates: list[dict] = []
    seen = set(exclude)
    for row in raw_rows:
        q = (row.get("problem") or "").strip()
        ans = (row.get("answer") or "").strip()
        if not q or len(q) < 40 or len(q) > 1800:
            continue
        k_raw = _norm_key(q)
        if k_raw in seen:
            continue
        if not _is_clean_numeric_answer(ans):
            continue
        seen.add(k_raw)
        candidates.append(
            {
                "task_type": "math",
                "source": "deepscaler_competition_math",
                "prompt": (
                    f"{q}\n\n"
                    f"Solve this problem carefully and put your final simplified numeric answer inside \\boxed{{...}}."
                ),
                "gold_answer": ans,
            }
        )

    rng.shuffle(candidates)
    selected = candidates[:count]
    for i, r in enumerate(selected):
        r["prompt_id"] = f"math_deepscaler_{i:04d}"
    return selected


def fetch_gsm8k_hard(count: int, seed: int, hf_split: str = "train") -> list[dict]:
    rng = random.Random(seed)
    candidates: list[dict] = []
    pages = max(4, (count * 3) // 100 + 2)
    offsets = list(range(0, min(7000 if hf_split == "train" else 1300, pages * 100), 100))
    for off in offsets:
        rows = _fetch_hf_rows("openai/gsm8k", "main", hf_split, off, 100)
        for row in rows:
            q = (row.get("question") or "").strip()
            a = (row.get("answer") or "").strip()
            m = re.search(r"####\s*([^\n]+)", a)
            if not q or not m:
                continue
            candidates.append(
                {
                    "task_type": "math",
                    "source": f"gsm8k_{hf_split}",
                    "prompt": (
                        f"{q}\n\n"
                        f"Solve this step by step and put your final numeric answer inside \\boxed{{...}}."
                    ),
                    "gold_answer": m.group(1).strip(),
                    "solution_len": len(a),
                }
            )
    candidates.sort(key=lambda x: x["solution_len"], reverse=True)
    pool = candidates[: max(count * 2, count)]
    rng.shuffle(pool)
    selected = pool[:count]
    for i, r in enumerate(selected):
        r.pop("solution_len", None)
        r["prompt_id"] = f"math_{hf_split}_{i:04d}"
    return selected


def fetch_kodcode_verified(
    count: int,
    seed: int,
    workers: int = 12,
    hard_only: bool = True,
    exclude_qids: set[str] | None = None,
) -> list[dict]:
    rng = random.Random(seed + 7)
    exclude = exclude_qids or set()
    raw_rows: list[dict] = []
    pages = 100 if count >= 400 else max(12, (count * 8) // 100 + 6)
    offsets = list(range(0, min(10000, pages * 100), 100))

    def _get_page(off: int) -> list[dict]:
        try:
            return _fetch_hf_rows("KodCode/KodCode-Light-RL-10K", "default", "train", off, 100)
        except Exception:
            return []

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for rows in pool.map(_get_page, offsets):
            raw_rows.extend(rows)

    candidates: list[dict] = []
    seen_qids: set[str] = set(exclude)
    for row in raw_rows:
        q = (row.get("question") or "").strip()
        sol = (row.get("solution") or "").strip()
        test = (row.get("test") or "").strip()
        qid = str(row.get("question_id") or "")
        if not q or not sol or not test or (qid and qid in seen_qids):
            continue
        if any(tok in test for tok in ("pytest.fixture", "pytest.mark.parametrize", "capsys", "tmp_path", "monkeypatch")):
            continue
        if qid:
            seen_qids.add(qid)
        diff = str(row.get("gpt_difficulty") or "").lower()
        pass_pct = float(row.get("gpt_pass_percentage") or 1.0)
        tinfo = row.get("test_info") or []
        sig = ""
        if isinstance(tinfo, list) and tinfo and isinstance(tinfo[0], dict):
            sig = (tinfo[0].get("function_declaration") or "").strip()
        sig_hint = f"\nUse this exact function signature:\n```python\n{sig}\n```\n" if sig else "\n"
        prompt = (
            f"{q}{sig_hint}"
            f"Write a clean, self-contained Python solution inside a single ```python ... ``` code block."
        )
        candidates.append(
            {
                "task_type": "code",
                "source": "kodcode_light_rl_10k",
                "question_id": qid,
                "difficulty": diff,
                "gpt_pass_pct": pass_pct,
                "prompt": prompt,
                "test_code": test,
                "_ref_solution": sol,
            }
        )

    # Strongly prioritize hard / lower GPT pass-rate problems so Inkling has rich learning variance
    hard = [c for c in candidates if c["difficulty"] == "hard" or c["gpt_pass_pct"] < 0.7]
    med = [c for c in candidates if c not in hard and c["difficulty"] == "medium"]
    easy = [c for c in candidates if c not in hard and c not in med]
    rng.shuffle(hard)
    rng.shuffle(med)
    rng.shuffle(easy)
    # Keep hard + med first; append easy only as fallback if hard+med cannot fill count
    ordered = (hard + med + easy) if not hard_only else (hard + med + easy)
    print(f"  KodCode candidate pool: hard={len(hard)}, med={len(med)}, easy={len(easy)}", flush=True)

    verified: list[dict] = []

    def _verify(cand: dict) -> tuple[bool, dict]:
        score, _ = grade_code_rollout(cand["test_code"], f"```python\n{cand['_ref_solution']}\n```")
        return score == 1.0, cand

    idx = 0
    batch_sz = min(256, max(48, count // 4))
    while len(verified) < count and idx < len(ordered):
        chunk = ordered[idx : idx + batch_sz]
        idx += batch_sz
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for ok, cand in pool.map(_verify, chunk):
                if ok:
                    cand = dict(cand)
                    cand.pop("_ref_solution", None)
                    verified.append(cand)
                    if len(verified) >= count:
                        break
        if len(verified) % 400 < batch_sz or len(verified) >= count:
            print(f"  KodCode verified: {len(verified)}/{count} (checked {idx})", flush=True)

    for i, r in enumerate(verified[:count]):
        r["prompt_id"] = f"code_kodcode_{i:04d}"
    return verified[:count]


def build_backbone(
    split: str,
    code_count: int,
    math_count: int,
    seed: int,
    math_source: str = "deepscaler",
    eval_math_count: int = 0,
    eval_code_count: int = 0,
) -> Path:
    eval_dir = DATA_DIR / "eval_suite"
    exclude_math_keys: set[str] = set()
    exclude_code_qids: set[str] = set()

    # Reserve held-out eval capability tasks FIRST so train has guaranteed 0% overlap
    if eval_math_count > 0:
        eval_dir.mkdir(parents=True, exist_ok=True)
        print(f"Fetching {eval_math_count} held-out MATH-500 numeric eval problems...", flush=True)
        eval_math_rows = fetch_math500_eval(eval_math_count, seed=seed + 999)
        for r in eval_math_rows:
            exclude_math_keys.add(_norm_key(r["prompt"]))
            # Also exclude raw problem text prefix (before instruction suffix)
            raw_q = r["prompt"].split("\n\nSolve this")[0]
            exclude_math_keys.add(_norm_key(raw_q))
        p = eval_dir / f"capability_math_{len(eval_math_rows)}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for r in eval_math_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Saved {len(eval_math_rows)} held-out MATH-500 eval tasks -> {p}", flush=True)

    total_code_need = code_count + eval_code_count
    print(f"Fetching & self-verifying {total_code_need} KodCode hard/medium Python problems...", flush=True)
    all_code_rows = fetch_kodcode_verified(total_code_need, seed=seed, hard_only=True, exclude_qids=exclude_code_qids)

    if eval_code_count > 0:
        eval_dir.mkdir(parents=True, exist_ok=True)
        eval_code_rows = all_code_rows[:eval_code_count]
        code_rows = all_code_rows[eval_code_count : eval_code_count + code_count]
        for i, r in enumerate(eval_code_rows):
            r["prompt_id"] = f"eval_kodcode_{i:04d}"
            r["split"] = "eval"
        for i, r in enumerate(code_rows):
            r["prompt_id"] = f"code_kodcode_{i:04d}"
        p = eval_dir / f"capability_code_{len(eval_code_rows)}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for r in eval_code_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Saved {len(eval_code_rows)} held-out KodCode eval tasks -> {p}", flush=True)
    else:
        code_rows = all_code_rows[:code_count]

    if math_source == "deepscaler":
        print(f"Fetching {math_count} DeepScaleR competition math problems (excluding eval)...", flush=True)
        math_rows = fetch_deepscaler_math(math_count, seed=seed, exclude_keys=exclude_math_keys)
    else:
        print(f"Fetching {math_count} GSM8K-hard math problems...", flush=True)
        math_rows = fetch_gsm8k_hard(math_count, seed=seed, hf_split="test" if split == "eval" else "train")

    all_rows = math_rows + code_rows
    rng = random.Random(seed + 101)
    rng.shuffle(all_rows)
    for r in all_rows:
        r["split"] = split

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATA_DIR / f"backbone_{split}_{len(all_rows)}.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    diff_counts = {}
    for r in code_rows:
        d = r.get("difficulty", "?")
        diff_counts[d] = diff_counts.get(d, 0) + 1
    print(
        f"Saved {len(all_rows)} verified backbone tasks ({len(math_rows)} {math_source} math, "
        f"{len(code_rows)} code {diff_counts}) -> {out_path}",
        flush=True,
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="pilot_v2")
    parser.add_argument("--code-count", type=int, default=60)
    parser.add_argument("--math-count", type=int, default=60)
    parser.add_argument("--eval-code-count", type=int, default=0)
    parser.add_argument("--eval-math-count", type=int, default=0)
    parser.add_argument("--math-source", default="deepscaler", choices=["deepscaler", "gsm8k"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_backbone(
        args.split,
        args.code_count,
        args.math_count,
        args.seed,
        math_source=args.math_source,
        eval_math_count=args.eval_math_count,
        eval_code_count=args.eval_code_count,
    )


if __name__ == "__main__":
    main()
