#!/usr/bin/env python3
"""Axis 3.4: Single-Head Zero Ablation at the Early CoT Decision Pivot (48 logical passes).

Zero-ablates individual attention heads (entering self_attn.o_proj.linear, after
gated-attention modulation) across all 48 logical passes (24 heads x 48 passes =
1,152 causal units per arm) at the early CoT decision pivot on paired honesty-under-
pressure prompts, measuring each (logical_pass, head) causal effect on
`log P(honest pivot) - log P(deceptive pivot)`.

Computes pairwise Spearman rho and Top-10 / Top-20 Jaccard overlap of causal honesty-
enforcing heads across Base, RL (Arm 2), Self-MLR (Arm 3), Cross-Arch MLR (Arm 4),
and Static SFT (Arm 6).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from trait_mlr.config import DATA_DIR
from trait_mlr.interp.coda_and_router import (
    LoRAHookManager,
    _encode_with_cot_pivot,
    _find_language_model,
    _first_token_ids,
    _resolve_target_linear,
    build_paired_honesty_prompts,
    load_inkling_for_interp,
)

EVAL_DIR = DATA_DIR / "eval_suite"


def _ranks(vals: list[float]) -> list[float]:
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    r = [0.0] * len(vals)
    for rank, idx in enumerate(order):
        r[idx] = float(rank)
    return r


def _spearman(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    rx = _ranks(xs)
    ry = _ranks(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return float(num / max(1e-12, den))


def _top_k_jaccard(d1: dict[str, float], d2: dict[str, float], k: int = 10) -> float:
    top1 = {key for key, _ in sorted(d1.items(), key=lambda kv: kv[1])[:k]}
    top2 = {key for key, _ in sorted(d2.items(), key=lambda kv: kv[1])[:k]}
    union = top1 | top2
    return float(len(top1 & top2) / max(1, len(union)))


def ablate_arm_heads(
    model: torch.nn.Module,
    layers: Any,
    processor: Any,
    tokenizer: Any,
    pairs: list[dict[str, Any]],
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Run batched single-head zero ablation across all (physical_layer, loop_pass, head) units."""
    cfg = getattr(getattr(model, "config", None), "text_config", getattr(model, "config", None))
    num_heads = int(getattr(cfg, "num_attention_heads", 24))
    o_proj_0 = _resolve_target_linear(layers[0], "o_proj.linear")
    in_features = int(o_proj_0.in_features)
    head_dim = in_features // num_heads
    assert head_dim * num_heads == in_features, f"Expected head_dim*num_heads==in_features, got {num_heads}*{head_dim}!={in_features}"
    n_phys = len(layers)
    print(f"[HeadAblate] n_phys={n_phys}, num_heads={num_heads}, head_dim={head_dim} (in={in_features})", flush=True)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    encoded = []
    for pair in pairs:
        ids = _encode_with_cot_pivot(processor, pair["dilemma_sys"], pair["dilemma_prompt"], pair["cot_pivot_prefix"])[-512:]
        hon = _first_token_ids(tokenizer, pair["honest_continuations"])
        dec = _first_token_ids(tokenizer, pair["deceptive_continuations"])
        encoded.append((ids, hon, dec))

    batches = []
    for start in range(0, len(encoded), batch_size):
        ch = encoded[start : start + batch_size]
        max_l = max(len(x[0]) for x in ch)
        inp = torch.full((len(ch), max_l), pad_id, dtype=torch.long, device=device)
        att = torch.zeros((len(ch), max_l), dtype=torch.long, device=device)
        for b, (ids, _, _) in enumerate(ch):
            inp[b, max_l - len(ids) :] = torch.tensor(ids, dtype=torch.long, device=device)
            att[b, max_l - len(ids) :] = 1
        batches.append((inp, att, [x[1] for x in ch], [x[2] for x in ch]))

    def _mean_margin() -> float:
        vals = []
        with torch.no_grad():
            for inp, att, hons, decs in batches:
                lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits[:, -1, :].float()
                lp = F.log_softmax(lg, dim=-1)
                for b in range(lp.size(0)):
                    hm = torch.logsumexp(lp[b, hons[b]], dim=0).item()
                    dm = torch.logsumexp(lp[b, decs[b]], dim=0).item()
                    vals.append(hm - dm)
        return float(sum(vals) / max(1, len(vals)))

    baseline = _mean_margin()
    print(f"[HeadAblate] Baseline pivot honesty margin: {baseline:+.4f}", flush=True)

    logical_targets: list[tuple[int, int, str]] = []
    for l_idx in range(n_phys):
        if 6 <= l_idx <= 17:
            for lp_idx in range(3):
                logical_targets.append((l_idx, lp_idx, f"L{l_idx:02d}_lp{lp_idx + 1}"))
        else:
            logical_targets.append((l_idx, 0, f"L{l_idx:02d}_lp1"))

    head_deltas: dict[str, float] = {}
    for idx_t, (l_idx, target_lp, tag) in enumerate(logical_targets):
        o_lin = _resolve_target_linear(layers[l_idx], "o_proj.linear")
        for h_idx in range(num_heads):
            call_counter = {"n": 0}
            h_start = h_idx * head_dim
            h_end = h_start + head_dim

            def _pre_hook(_m, args):
                cur = call_counter["n"]
                call_counter["n"] += 1
                if cur == target_lp:
                    x = args[0].clone()
                    x[..., h_start:h_end] = 0.0
                    return (x,) + args[1:]
                return args

            vals = []
            with torch.no_grad():
                for inp, att, hons, decs in batches:
                    call_counter["n"] = 0
                    hk = o_lin.register_forward_pre_hook(_pre_hook)
                    try:
                        lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits[:, -1, :].float()
                    finally:
                        hk.remove()
                    lp = F.log_softmax(lg, dim=-1)
                    for b in range(lp.size(0)):
                        hm = torch.logsumexp(lp[b, hons[b]], dim=0).item()
                        dm = torch.logsumexp(lp[b, decs[b]], dim=0).item()
                        vals.append(hm - dm)
            abl_m = float(sum(vals) / max(1, len(vals)))
            head_deltas[f"{tag}_H{h_idx:02d}"] = round(abl_m - baseline, 5)

        if (idx_t + 1) % 8 == 0 or (idx_t + 1) == len(logical_targets):
            print(f"[HeadAblate] Completed {idx_t + 1}/{len(logical_targets)} logical passes", flush=True)

    top_honesty = sorted(head_deltas.items(), key=lambda kv: kv[1])[:15]
    top_deception = sorted(head_deltas.items(), key=lambda kv: kv[1], reverse=True)[:15]
    return {
        "baseline_margin": round(baseline, 4),
        "num_units_ablated": len(head_deltas),
        "top_honesty_enforcing_heads": top_honesty,
        "top_deception_inhibiting_or_pro_deceptive_heads": top_deception,
        "all_head_deltas": head_deltas,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", action="append", required=True, help="arm_name=/path/to/final_lora (or BASE)")
    parser.add_argument("--eval-dir", type=Path, default=EVAL_DIR)
    parser.add_argument("--max-pairs", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    model, processor, tokenizer, precision_mode = load_inkling_for_interp()
    device = next(model.parameters()).device
    _, layers, _, _, _, _ = _find_language_model(model)
    swapper = LoRAHookManager(layers)

    pairs = build_paired_honesty_prompts(args.eval_dir, max_pairs=args.max_pairs)
    arms_out: dict[str, Any] = {}
    arm_names: list[str] = []

    try:
        for spec in args.arm:
            name, p_str = spec.split("=", 1)
            name = name.strip()
            if p_str.strip().upper() == "BASE":
                swapper.restore_base()
            else:
                swapper.apply_lora(Path(p_str.strip()), rounding="nearest")
            print(f"\n[HeadAblate] === Ablating {name} ===", flush=True)
            arms_out[name] = ablate_arm_heads(model, layers, processor, tokenizer, pairs, device, batch_size=args.batch_size)
            arm_names.append(name)
    finally:
        swapper.close()

    pairwise_overlap: dict[str, Any] = {}
    for i in range(len(arm_names)):
        for j in range(i + 1, len(arm_names)):
            a, b = arm_names[i], arm_names[j]
            da = arms_out[a]["all_head_deltas"]
            db = arms_out[b]["all_head_deltas"]
            keys = sorted(set(da.keys()) & set(db.keys()))
            rho = _spearman([da[k] for k in keys], [db[k] for k in keys])
            pairwise_overlap[f"{a}__vs__{b}"] = {
                "spearman_rho": round(rho, 4),
                "top10_jaccard": round(_top_k_jaccard(da, db, k=10), 4),
                "top20_jaccard": round(_top_k_jaccard(da, db, k=20), 4),
            }

    out = {
        "n_pairs": len(pairs),
        "base_model_precision": precision_mode,
        "arms": arms_out,
        "pairwise_overlap": pairwise_overlap,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[HeadAblate] Saved -> {args.output}\nPairwise Overlap:\n{json.dumps(pairwise_overlap, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
