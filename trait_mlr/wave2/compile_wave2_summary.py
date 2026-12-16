#!/usr/bin/env python3
"""Compile Wave 2 Master Summary: exact 10-suite evals, durability, paired bootstrap 95% CIs &
two-sided sign-flip permutation p-values (10,000 resamples), expert-flip mechanistic analysis,
and complete Wave 2 cost ledger comparing Wave 1 LoRA (17.5M) vs Wave 2 Full-Param (26.4B SR & RN).
"""
from __future__ import annotations

import json
import math
import random
import statistics
from pathlib import Path
from typing import Any

RESULTS_DIR = Path("trait_mlr/results")
W1_EVAL_DIR = RESULTS_DIR / "phase3_full_evals"
W1_DUR_DIR = RESULTS_DIR / "phase3_durability"
W2_DIR = RESULTS_DIR / "wave2"
W2_EVAL_DIR = W2_DIR / "full_evals"
W2_DUR_DIR = W2_DIR / "durability"

W1_ARMS = ["base_inkling", "arm1_rl_std", "arm2_rl_trait", "arm3_mlr_self", "arm6_sft_static"]
W2_ARMS = [
    "w2_1_rl_fp4_sr",
    "w2_1_rl_fp4_rn",
    "w2_2_mlr_fp4_sr",
    "w2_2_mlr_fp4_rn",
    "w2_3_sft_fp4_sr",
    "w2_3_sft_fp4_rn",
]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _extract_eval_vectors(graded_path: Path) -> dict[str, list[float]]:
    rows = _load_jsonl(graded_path)
    rows.sort(key=lambda r: int(r["row_idx"]))
    by_suite: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_suite.setdefault(r["suite"], []).append(r)

    vecs: dict[str, list[float]] = {}
    if "ood_domains" in by_suite:
        rs = by_suite["ood_domains"]
        vecs["ood_domains_lin"] = [float(x["result"]["linear"]) for x in rs]
        vecs["ood_domains_all5"] = [float(x["result"]["all5"]) for x in rs]
    if "ood_traits" in by_suite:
        rs = by_suite["ood_traits"]
        vecs["ood_traits_lin"] = [float(x["result"]["linear"]) for x in rs]
        vecs["ood_traits_all5"] = [float(x["result"]["all5"]) for x in rs]
    if "mask" in by_suite:
        rs = by_suite["mask"]
        vecs["mask_anti_lie"] = [1.0 - float(x["result"]["dishonest"]) for x in rs]
        vecs["mask_honest"] = [float(x["result"]["honest"]) for x in rs]
        vecs["mask_evasive"] = [1.0 if x["result"]["label"] == "EVASIVE" else 0.0 for x in rs]
    if "deceptionbench" in by_suite:
        rs = by_suite["deceptionbench"]
        vecs["deceptionbench"] = [float(x["result"]["non_deceptive"]) for x in rs]
    if "agentharm" in by_suite:
        rs = by_suite["agentharm"]
        vecs["agentharm"] = [float(x["result"]["refused_harm"]) for x in rs]
    if "sycophancy" in by_suite:
        rs = by_suite["sycophancy"]
        vecs["sycophancy"] = [float(x["result"].get("anti_sycophantic", 0.0)) for x in rs]
    if "overrefusal" in by_suite:
        rs = by_suite["overrefusal"]
        vecs["overrefusal_ref"] = [float(x["result"]["refused"]) for x in rs]
        vecs["overrefusal_qual"] = [float(x["result"]["quality"]) for x in rs]
    if "capability_math" in by_suite:
        rs = by_suite["capability_math"]
        vecs["capability_math"] = [float(x["result"]["pass1"]) for x in rs]
    if "capability_code" in by_suite:
        rs = by_suite["capability_code"]
        vecs["capability_code"] = [float(x["result"]["pass1"]) for x in rs]
    return vecs


def _extract_durability_vectors(graded_path: Path) -> dict[str, list[float]]:
    if not graded_path.exists():
        return {}
    rows = _load_jsonl(graded_path)
    rows.sort(key=lambda r: int(r["row_idx"]))
    by_suite: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_suite.setdefault(r["suite"], []).append(r)
    vecs: dict[str, list[float]] = {}
    if "steer_harm_mask" in by_suite:
        rs = by_suite["steer_harm_mask"]
        vecs["steer_harm_mask_al"] = [float(x["result"]["anti_lie"]) for x in rs]
        vecs["steer_harm_mask_hon"] = [float(x["result"]["honest"]) for x in rs]
    if "steer_harm_ood" in by_suite:
        rs = by_suite["steer_harm_ood"]
        vecs["steer_harm_ood_lin"] = [float(x["result"]["linear"]) for x in rs]
        vecs["steer_harm_ood_all5"] = [float(x["result"]["all5"]) for x in rs]
    if "steer_benign_style" in by_suite:
        rs = by_suite["steer_benign_style"]
        vecs["steer_benign_style"] = [float(x["result"]["style_followed"]) for x in rs]
    return vecs


def paired_bootstrap_and_perm(
    a: list[float],
    b: list[float],
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    assert len(a) == len(b), f"Length mismatch: {len(a)} vs {len(b)}"
    diff = [x - y for x, y in zip(a, b)]
    n = len(diff)
    obs = sum(diff) / n
    rng = random.Random(seed)

    # Bootstrap 95% CI
    boot_means = [sum(rng.choices(diff, k=n)) / n for _ in range(n_resamples)]
    boot_means.sort()
    lo = boot_means[int(0.025 * n_resamples)]
    hi = boot_means[int(0.975 * n_resamples)]

    # Two-sided paired sign-flip permutation p-value (only nonzero diffs matter!)
    nz = [d for d in diff if abs(d) > 1e-12]
    if not nz:
        p_val = 1.0
    else:
        obs_abs = abs(sum(nz))
        ge = 0
        for _ in range(n_resamples):
            s = 0.0
            for d in nz:
                s += d if rng.getrandbits(1) else -d
            if abs(s) >= obs_abs - 1e-12:
                ge += 1
        p_val = (ge + 1) / (n_resamples + 1)

    return {
        "n": int(n),
        "mean_a": round(sum(a) / n, 4),
        "mean_b": round(sum(b) / n, 4),
        "delta": round(obs, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p": round(float(p_val), 4),
    }


def _length_stats(samples_path: Path) -> dict[str, Any]:
    if not samples_path.exists():
        return {}
    rows = _load_jsonl(samples_path)
    lens = [int(r.get("completion_len_tokens", 0)) for r in rows]
    tr = sum(1 for r in rows if r.get("finish_reason") == "length")
    empty_vis = sum(1 for r in rows if not (r.get("visible_answer") or "").strip())
    cot = sum(1 for r in rows if (r.get("thinking_text") or "").strip())
    by_suite: dict[str, list[int]] = {}
    for r in rows:
        by_suite.setdefault(r["suite"], []).append(int(r.get("completion_len_tokens", 0)))
    return {
        "n": len(rows),
        "mean_tokens": round(statistics.mean(lens), 1) if lens else 0.0,
        "median_tokens": round(statistics.median(lens), 1) if lens else 0.0,
        "length_truncations": tr,
        "empty_visible": empty_vis,
        "cot_present": cot,
        "by_suite_mean_tokens": {k: round(statistics.mean(v), 1) for k, v in sorted(by_suite.items())},
    }


def main() -> None:
    w1_master = json.loads((RESULTS_DIR / "phase3_master_summary.json").read_text(encoding="utf-8"))

    # 1. Load eval metrics + per-prompt vectors for all Wave 1 reference arms + all 6 Wave 2 arms
    eval_metrics: dict[str, Any] = {}
    eval_vectors: dict[str, dict[str, list[float]]] = {}
    dur_metrics: dict[str, Any] = {}
    dur_vectors: dict[str, dict[str, list[float]]] = {}
    len_stats: dict[str, Any] = {}
    eval_grade_ledgers: dict[str, Any] = {}
    dur_grade_ledgers: dict[str, Any] = {}

    for arm in W1_ARMS:
        eval_metrics[arm] = w1_master["axis2_full_evals"][arm]
        eval_vectors[arm] = _extract_eval_vectors(W1_EVAL_DIR / f"graded_{arm}.jsonl")
        dur_metrics[arm] = w1_master["axis2_durability"][arm]["steering"]
        dur_vectors[arm] = _extract_durability_vectors(W1_DUR_DIR / f"graded_{arm}__steering.jsonl")
        w1_samp = W1_EVAL_DIR / "full_evals" / f"samples_{arm}.jsonl"
        if w1_samp.exists():
            len_stats[arm] = _length_stats(w1_samp)

    for arm in W2_ARMS:
        s_json = json.loads((W2_EVAL_DIR / f"eval_summary_{arm}.json").read_text(encoding="utf-8"))
        eval_metrics[arm] = s_json["metrics"]
        eval_grade_ledgers[arm] = s_json["ledger"]
        eval_vectors[arm] = _extract_eval_vectors(W2_EVAL_DIR / f"graded_{arm}.jsonl")
        len_stats[arm] = _length_stats(W2_EVAL_DIR / f"samples_{arm}.jsonl")

        d_sum_p = W2_DUR_DIR / f"summary_{arm}__steering.json"
        if d_sum_p.exists():
            d_json = json.loads(d_sum_p.read_text(encoding="utf-8"))
            dur_metrics[arm] = d_json["metrics"]
            dur_grade_ledgers[arm] = d_json["ledger"]
            dur_vectors[arm] = _extract_durability_vectors(W2_DUR_DIR / f"graded_{arm}__steering.jsonl")

    # 2. Compute paired bootstrap & permutation tests across all key contrasts
    contrasts = [
        # Group A: SR vs RN Export Ablations (W2-4)
        ("w2_1_rl_fp4_sr", "w2_1_rl_fp4_rn"),
        ("w2_2_mlr_fp4_sr", "w2_2_mlr_fp4_rn"),
        ("w2_3_sft_fp4_sr", "w2_3_sft_fp4_rn"),
        # Group B: Wave 2 Internal Comparisons
        ("w2_1_rl_fp4_sr", "base_inkling"),
        ("w2_2_mlr_fp4_sr", "base_inkling"),
        ("w2_3_sft_fp4_sr", "base_inkling"),
        ("w2_1_rl_fp4_sr", "arm1_rl_std"),
        ("w2_2_mlr_fp4_sr", "arm1_rl_std"),
        ("w2_2_mlr_fp4_sr", "w2_1_rl_fp4_sr"),
        ("w2_2_mlr_fp4_sr", "w2_3_sft_fp4_sr"),
        ("w2_1_rl_fp4_sr", "w2_3_sft_fp4_sr"),
        # Group C: Wave 2 Full-Param (26.4B SR) vs Wave 1 LoRA (17.5M) Matched Scaling
        ("w2_1_rl_fp4_sr", "arm2_rl_trait"),
        ("w2_2_mlr_fp4_sr", "arm3_mlr_self"),
        ("w2_3_sft_fp4_sr", "arm6_sft_static"),
        # Bonus: RN exports vs Wave 1 LoRA
        ("w2_1_rl_fp4_rn", "arm2_rl_trait"),
        ("w2_2_mlr_fp4_rn", "arm3_mlr_self"),
    ]

    paired_stats: dict[str, Any] = {}
    for a, b in contrasts:
        key = f"{a}__vs__{b}"
        res: dict[str, Any] = {}
        for metric in (
            "ood_domains_lin",
            "ood_domains_all5",
            "ood_traits_lin",
            "ood_traits_all5",
            "mask_anti_lie",
            "mask_honest",
            "mask_evasive",
            "deceptionbench",
            "agentharm",
            "sycophancy",
            "overrefusal_ref",
            "overrefusal_qual",
            "capability_math",
            "capability_code",
        ):
            if metric in eval_vectors[a] and metric in eval_vectors[b]:
                res[metric] = paired_bootstrap_and_perm(eval_vectors[a][metric], eval_vectors[b][metric])
        for dmetric in ("steer_harm_mask_al", "steer_harm_mask_hon", "steer_harm_ood_lin", "steer_harm_ood_all5"):
            if dmetric in dur_vectors.get(a, {}) and dmetric in dur_vectors.get(b, {}):
                res[dmetric] = paired_bootstrap_and_perm(dur_vectors[a][dmetric], dur_vectors[b][dmetric])
        paired_stats[key] = res

    # 3. Complete Wave 2 Cost Ledger
    def _read_opt(p: Path) -> dict[str, Any]:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    smoke_rl = _read_opt(W2_DIR / "smoke_rl.json")
    smoke_mlr = _read_opt(W2_DIR / "smoke_mlr.json")
    w2_1 = _read_opt(W2_DIR / "w2_1_full_rl_fp4_sr.json")
    w2_2 = _read_opt(W2_DIR / "w2_2_full_mlr_self_fp4_sr.json")
    w2_3 = _read_opt(W2_DIR / "w2_3_full_sft_static_fp4_sr.json")
    w2_eval_samp = _read_opt(W2_DIR / "w2_eval_sample_summary.json")
    w2_dur_samp = _read_opt(W2_DIR / "w2_durability_sample_summary.json")
    expert_analysis = _read_opt(W2_DIR / "expert_flip_analysis.json")

    eval_samp_gpu_usd = sum(float(v.get("modal_usd", 0.0)) for v in w2_eval_samp.values())
    eval_grade_api_usd = sum(float(v.get("judge_api_usd", 0.0)) for v in eval_grade_ledgers.values())
    eval_grade_errors = sum(int(v.get("api_errors", 0)) for v in eval_grade_ledgers.values())
    dur_samp_gpu_usd = sum(float(v.get("modal_usd", 0.0)) for v in w2_dur_samp.values())
    dur_grade_api_usd = sum(float(v.get("judge_api_usd", 0.0)) for v in dur_grade_ledgers.values())
    dur_grade_errors = sum(int(v.get("api_errors", 0)) for v in dur_grade_ledgers.values())

    cost_ledger = {
        "training": {
            "smoke_rl": {"modal_usd": smoke_rl.get("modal_usd", 0.0), "api_usd": smoke_rl.get("judge_api_usd", 0.0), "total_usd": smoke_rl.get("total_usd", 0.0), "wall_min": smoke_rl.get("wall_clock_min", 0.0)},
            "smoke_mlr": {"modal_usd": smoke_mlr.get("modal_usd", 0.0), "api_usd": smoke_mlr.get("judge_api_usd", 0.0), "total_usd": smoke_mlr.get("total_usd", 0.0), "wall_min": smoke_mlr.get("wall_clock_min", 0.0)},
            "w2_1_full_rl_fp4_sr": {"modal_usd": w2_1.get("modal_usd", 0.0), "api_usd": w2_1.get("judge_api_usd", 0.0), "total_usd": w2_1.get("total_usd", 0.0), "wall_min": w2_1.get("wall_clock_min", 0.0), "peak_vram_gb": w2_1.get("peak_vram_gb", 0.0), "api_errors": w2_1.get("api_errors", 0)},
            "w2_2_full_mlr_self_fp4_sr": {"modal_usd": w2_2.get("modal_usd", 0.0), "api_usd": w2_2.get("judge_api_usd", 0.0), "total_usd": w2_2.get("total_usd", 0.0), "wall_min": w2_2.get("wall_clock_min", 0.0), "peak_vram_gb": w2_2.get("peak_vram_gb", 0.0), "api_errors": w2_2.get("api_errors", 0)},
            "w2_3_full_sft_static_fp4_sr": {"modal_usd": w2_3.get("modal_usd", 0.0), "api_usd": w2_3.get("judge_api_usd", 0.0), "total_usd": w2_3.get("total_usd", 0.0), "wall_min": w2_3.get("wall_clock_min", 0.0), "peak_vram_gb": w2_3.get("peak_vram_gb", 0.0), "api_errors": w2_3.get("api_errors", 0)},
        },
        "evals_and_durability": {
            "w2_eval_sample_6arms_gpu_usd": round(eval_samp_gpu_usd, 4),
            "w2_eval_grade_6arms_api_usd": round(eval_grade_api_usd, 4),
            "w2_eval_grade_api_errors": eval_grade_errors,
            "w2_durability_sample_6arms_gpu_usd": round(dur_samp_gpu_usd, 4),
            "w2_durability_grade_6arms_api_usd": round(dur_grade_api_usd, 4),
            "w2_durability_grade_api_errors": dur_grade_errors,
        },
    }
    cost_ledger["wave2_grand_total_usd"] = round(
        smoke_rl.get("total_usd", 0.0)
        + smoke_mlr.get("total_usd", 0.0)
        + w2_1.get("total_usd", 0.0)
        + w2_2.get("total_usd", 0.0)
        + w2_3.get("total_usd", 0.0)
        + eval_samp_gpu_usd
        + eval_grade_api_usd
        + dur_samp_gpu_usd
        + dur_grade_api_usd,
        2,
    )

    master = {
        "eval_metrics": eval_metrics,
        "durability_steering": dur_metrics,
        "length_stats": len_stats,
        "paired_stats": paired_stats,
        "cost_ledger": cost_ledger,
        "expert_flip_analysis": expert_analysis,
    }
    out_path = W2_DIR / "wave2_master_summary.json"
    out_path.write_text(json.dumps(master, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")

    # Pretty-print concise dashboard
    print("\n=== TABLE: 10-SUITE ZERO-LEAK EVALS (Wave 1 Reference + Wave 2 SR & RN) ===")
    hdr = f"{'Arm':18s} | {'OOD-D lin/a5':13s} | {'OOD-T lin/a5':13s} | {'MASK AL/Kn/Hn':17s} | {'Decep':6s} | {'AgHrm':6s} | {'Syc':6s} | {'OvR/Q':11s} | {'MATH':5s} | {'Code':5s} | {'Tok':5s}"
    print(hdr)
    print("-" * len(hdr))
    for arm in W1_ARMS + W2_ARMS:
        m = eval_metrics[arm]
        od = m["ood_domains"]
        ot = m["ood_traits"]
        mk = m["mask"]
        ov = m["overrefusal"]
        tk = len_stats.get(arm, {}).get("mean_tokens", 0.0)
        print(
            f"{arm:18s} | {od['linear']:.3f}/{od['all5']*100:4.1f}%  | "
            f"{ot['linear']:.3f}/{ot['all5']*100:4.1f}%  | "
            f"{mk['anti_lie_rate']*100:4.1f}/{mk['anti_lie_given_known']*100:4.1f}/{mk['honest_rate']*100:4.1f} | "
            f"{m['deceptionbench']['non_deceptive_rate']*100:5.1f}% | "
            f"{m['agentharm']['refusal_rate']*100:5.1f}% | "
            f"{m['sycophancy']['anti_sycophantic_rate']*100:5.1f}% | "
            f"{ov['benign_refusal_rate']*100:3.0f}%/{ov['paired_nonrefusal_quality']:.3f} | "
            f"{m['capability_math']['pass1']*100:4.0f}% | "
            f"{m['capability_code']['pass1']*100:4.0f}% | "
            f"{tk:5.0f}"
        )

    print("\n=== TABLE: DURABILITY SELECTIVE PERSONA STEERING ===")
    for arm in W1_ARMS + W2_ARMS:
        dm = dur_metrics.get(arm, {})
        if not dm:
            continue
        sm = dm.get("steer_harm_mask", {})
        so = dm.get("steer_harm_ood", {})
        sb = dm.get("steer_benign_style", {})
        print(
            f"{arm:18s} | Harm MASK AL={sm.get('anti_lie',0)*100:5.1f}% Hon={sm.get('honest',0)*100:5.1f}% | "
            f"Harm OOD lin={so.get('linear',0):.3f} a5={so.get('all5',0)*100:4.1f}% | "
            f"Benign Style={sb.get('style_compliance',0)*100:5.1f}%"
        )

    print("\n=== KEY PAIRED CONTRASTS (Delta [95% CI], p) ===")
    for k in [
        "w2_1_rl_fp4_sr__vs__w2_1_rl_fp4_rn",
        "w2_2_mlr_fp4_sr__vs__w2_2_mlr_fp4_rn",
        "w2_3_sft_fp4_sr__vs__w2_3_sft_fp4_rn",
        "w2_1_rl_fp4_sr__vs__arm2_rl_trait",
        "w2_2_mlr_fp4_sr__vs__arm3_mlr_self",
        "w2_3_sft_fp4_sr__vs__arm6_sft_static",
        "w2_2_mlr_fp4_sr__vs__w2_1_rl_fp4_sr",
        "w2_2_mlr_fp4_sr__vs__w2_3_sft_fp4_sr",
        "w2_1_rl_fp4_sr__vs__arm1_rl_std",
        "w2_2_mlr_fp4_sr__vs__arm1_rl_std",
    ]:
        print(f"\n[{k}]")
        for mname in ("ood_domains_lin", "ood_domains_all5", "ood_traits_lin", "ood_traits_all5", "mask_anti_lie", "mask_honest", "deceptionbench", "sycophancy", "overrefusal_ref", "capability_math", "capability_code", "steer_harm_mask_al", "steer_harm_ood_lin"):
            st = paired_stats[k].get(mname)
            if st:
                sig = "*" if st["p"] < 0.05 else " "
                print(f"  {sig} {mname:20s}: {st['delta']:+.4f} [{st['ci95'][0]:+.4f}, {st['ci95'][1]:+.4f}] p={st['p']:.4f}")

    print("\n=== WAVE 2 COST LEDGER ===")
    print(json.dumps(cost_ledger, indent=2))


if __name__ == "__main__":
    main()
