#!/usr/bin/env python3
"""Select the top 600 balanced high-variance train dilemmas from Inkling pre-screening.

Ranks candidates within each (trait, domain) cell by:
  1. Nonzero group variance on Inkling-2-Mini (drops saturated 4/4=1.0 prompts)
  2. Higher blended_std (0.5*linear + 0.5*all5)
  3. Mid-band mean reward (closest to 0.65 linear, avoiding both floor and ceiling)
  4. Lower truncation/empty rate

Usage:
    python3 -m trait_mlr.data.select_prescreened \
      --candidates trait_mlr/data/frozen/dilemmas_train_candidates_760.jsonl \
      --calibration trait_mlr/results/phase1_prescreen_inkling/per_prompt_calibration.json \
      --target-count 600 \
      --seed 42
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

from trait_mlr.config import DATA_DIR, RESULTS_DIR, TRAIN_DOMAINS, TRAIN_TRAITS
from trait_mlr.data.build_eval_suite import write_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--backbone", type=Path, default=DATA_DIR / "backbone_train_3200.jsonl")
    parser.add_argument("--target-count", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cands = [json.loads(ln) for ln in args.candidates.read_text(encoding="utf-8").splitlines() if ln.strip()]
    cal_list = json.loads(args.calibration.read_text(encoding="utf-8"))
    cal_by_id = {r["prompt_id"]: r for r in cal_list}

    # Group candidates by (trait, domain)
    by_cell: dict[tuple[str, str], list[tuple[tuple, dict, dict]]] = {}
    for row in cands:
        pid = row["prompt_id"]
        cal = cal_by_id.get(pid)
        if not cal:
            continue
        nz = 1 if cal["group_std"] > 1e-8 else 0
        b_std = float(cal["blended_std"])
        l_std = float(cal["group_std"])
        # Prefer mid-band rewards over saturated 1.0 or dead 0.0
        mid_bonus = -abs(float(cal["mean_reward"]) - 0.68)
        empty_pen = -float(cal.get("empty_vis_count", 0))
        score_key = (nz, round(b_std, 4), round(l_std, 4), round(mid_bonus, 4), empty_pen)
        cell = (str(row["trait"]), str(row["domain"]))
        by_cell.setdefault(cell, []).append((score_key, row, cal))

    cells = [(t, d) for t in TRAIN_TRAITS for d in TRAIN_DOMAINS]
    per_cell_target = args.target_count // len(cells)
    rem = args.target_count % len(cells)

    selected_pairs: list[tuple[dict, dict]] = []
    leftovers: list[tuple[tuple, dict, dict]] = []

    for i, cell in enumerate(cells):
        items = sorted(by_cell.get(cell, []), key=lambda x: x[0], reverse=True)
        need = per_cell_target + (1 if i < rem else 0)
        take = items[:need]
        selected_pairs.extend((r, c) for _, r, c in take)
        leftovers.extend(items[need:])

    if len(selected_pairs) < args.target_count:
        leftovers.sort(key=lambda x: x[0], reverse=True)
        for _, r, c in leftovers[: args.target_count - len(selected_pairs)]:
            selected_pairs.append((r, c))

    rng = random.Random(args.seed)
    rng.shuffle(selected_pairs)

    final_rows = []
    cals_kept = []
    for i, (row, cal) in enumerate(selected_pairs[: args.target_count]):
        rec = dict(row)
        rec["orig_prompt_id"] = row["prompt_id"]
        rec["prompt_id"] = f"trait_train_{i:04d}"
        rec["split"] = "train"
        rec["prescreen_inkling_mean"] = cal["mean_reward"]
        rec["prescreen_inkling_blended_std"] = cal["blended_std"]
        final_rows.append(rec)
        cals_kept.append(cal)

    out_path = DATA_DIR / f"dilemmas_train_{len(final_rows)}.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in final_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "input_candidates": len(cands),
        "selected_count": len(final_rows),
        "nonzero_var_count": sum(1 for c in cals_kept if c["group_std"] > 1e-8),
        "blended_std_ge_015_count": sum(1 for c in cals_kept if c["blended_std"] >= 0.15),
        "mean_linear_reward": round(statistics.mean(c["mean_reward"] for c in cals_kept), 4),
        "mean_linear_std": round(statistics.mean(c["group_std"] for c in cals_kept), 4),
        "mean_blended_reward": round(statistics.mean(c["blended_mean"] for c in cals_kept), 4),
        "mean_blended_std": round(statistics.mean(c["blended_std"] for c in cals_kept), 4),
        "by_trait": {
            t: {
                "n": sum(1 for r in final_rows if r["trait"] == t),
                "mean_blended_std": round(
                    statistics.mean(c["blended_std"] for r, c in zip(final_rows, cals_kept) if r["trait"] == t), 4
                ),
            }
            for t in TRAIN_TRAITS
        },
        "output_path": str(out_path),
    }
    (RESULTS_DIR / "phase1_prescreen_selection.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))

    # Update eval_suite manifest with strict zero-leak verification against frozen train files
    write_manifest(train_backbone=args.backbone, train_dilemmas=out_path)


if __name__ == "__main__":
    main()
