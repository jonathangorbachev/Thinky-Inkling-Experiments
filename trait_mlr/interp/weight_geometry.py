#!/usr/bin/env python3
"""Axis 3.1: Weight-space (ΔW) spectral & subspace geometry + BF16 dead-zone audit.

Compares exact 240-tensor attention-only LoRA updates (ΔW = (alpha/r) * B @ A)
across all converged Inkling-2-Mini arms:
  - Per-layer Frobenius norm across Prelude (L0-5), Looped Core (L6-17), Coda (L18-23)
  - Per-module effective rank (exp(Shannon entropy of normalized singular values))
  - Pairwise parameter-space cosine similarity (overall & by layer block)
  - Pairwise top-k (k=8, 16) left/right singular-subspace Grassmann overlap
  - BF16 rounding dead-zone diagnostic (arXiv:2612.18291 Part A): fraction of lora_A/B
    magnitudes & RN vs. FP32 master L2 rounding error

Usage:
    python3 -m trait_mlr.interp.weight_geometry \
      --arm arm1_rl_std=/mnt/trait_mlr/phase1/arm1_rl_std_inkling/final_lora \
      --arm arm2_rl_trait=/mnt/trait_mlr/phase1/arm2_rl_trait_inkling/final_lora \
      --arm arm3_mlr_self=/mnt/trait_mlr/phase2/arm3_mlr_self_inkling/final_lora \
      --arm arm4_mlr_xarch=/mnt/trait_mlr/phase2/arm4_mlr_xarch_inkling/final_lora \
      --arm arm5_mlr_shuffled=/mnt/trait_mlr/phase2/arm5_mlr_xarch_shuffled/final_lora \
      --arm arm6_sft_static=/mnt/trait_mlr/phase2/arm6_sft_static_inkling/final_lora \
      --output trait_mlr/results/phase3_weight_geometry.json
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from trait_mlr.config import INKLING_LORA_ALPHA, INKLING_LORA_RANK

HF_KEY_RE = re.compile(
    r"^base_model\.model\.model\.language_model\.layers\.(\d+)\.self_attn\."
    r"(q_proj\.linear|k_proj\.linear|v_proj\.linear|o_proj\.linear|o_proj\.gate_proj)\."
    r"(lora_[AB])(?:\.default)?\.weight$"
)

VLLM_KEY_RE = re.compile(
    r"^base_model\.model\.model\.llm\.layers\.(\d+)\.attn\."
    r"(wq_du|wk_dv|wv_dv|wo_ud|gate_attn)\.(lora_[AB])\.weight$"
)

VLLM_TO_HF = {
    "wq_du": "q_proj.linear",
    "wk_dv": "k_proj.linear",
    "wv_dv": "v_proj.linear",
    "wo_ud": "o_proj.linear",
    "gate_attn": "o_proj.gate_proj",
}

PROJS = [
    "q_proj.linear",
    "k_proj.linear",
    "v_proj.linear",
    "o_proj.linear",
    "o_proj.gate_proj",
]


def _layer_block(layer_idx: int) -> str:
    if layer_idx <= 5:
        return "prelude_L0_5"
    if layer_idx <= 17:
        return "looped_core_L6_17"
    return "coda_L18_23"


def load_lora_ab(lora_dir: Path) -> tuple[dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]], float]:
    st_path = lora_dir / "adapter_model.safetensors"
    cfg_path = lora_dir / "adapter_config.json"
    scale = float(INKLING_LORA_ALPHA) / float(INKLING_LORA_RANK)
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        scale = float(cfg.get("lora_alpha", INKLING_LORA_ALPHA)) / float(cfg.get("r", INKLING_LORA_RANK))

    raw = load_file(str(st_path), device="cpu")
    pairs: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
    for k, t in raw.items():
        m = HF_KEY_RE.match(k)
        if m:
            layer, proj, ab = int(m.group(1)), m.group(2), m.group(3)
        else:
            m2 = VLLM_KEY_RE.match(k)
            if not m2:
                continue
            layer, vproj, ab = int(m2.group(1)), m2.group(2), m2.group(3)
            proj = VLLM_TO_HF[vproj]
        pairs.setdefault((layer, proj), {})[ab] = t.float()

    out: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
    for key, d in sorted(pairs.items()):
        if "lora_A" in d and "lora_B" in d:
            out[key] = (d["lora_A"], d["lora_B"])
    return out, scale


def _effective_rank(s: torch.Tensor) -> float:
    s_pos = s[s > 1e-12]
    if s_pos.numel() == 0:
        return 0.0
    p = s_pos / s_pos.sum()
    ent = -(p * torch.log(p)).sum().item()
    return float(math.exp(ent))


def _fast_lowrank_svd(A: torch.Tensor, B: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact thin SVD of scale * (B @ A) via QR of B and A^T in O(d*r^2) instead of O(d^3)."""
    # B: [d_out, r], A: [r, d_in]
    Qb, Rb = torch.linalg.qr(B, mode="reduced")        # Qb: [d_out, r], Rb: [r, r]
    Qa, Ra = torch.linalg.qr(A.T, mode="reduced")      # Qa: [d_in, r], Ra: [r, r]
    M = scale * (Rb @ Ra.T)                             # [r, r]
    Um, S, Vhm = torch.linalg.svd(M, full_matrices=False)
    U = Qb @ Um                                         # [d_out, r]
    Vh = Vhm @ Qa.T                                     # [r, d_in]
    return U, S, Vh


def _bf16_rounding_stats(A: torch.Tensor, B: torch.Tensor) -> dict[str, float]:
    """Quantify FP32 -> BF16 round-to-nearest error on LoRA A and B masters (arXiv:2612.18291 Part A)."""
    res = {}
    for name, T in [("lora_A", A), ("lora_B", B)]:
        T_bf16 = T.to(torch.bfloat16).float()
        err = (T - T_bf16).abs()
        norm_t = T.norm().item()
        rel_err = err.norm().item() / max(1e-12, norm_t)
        zero_after_rn = (T_bf16 == 0).float().mean().item()
        res[f"{name}_rel_rn_err"] = rel_err
        res[f"{name}_rms"] = T.pow(2).mean().sqrt().item()
        res[f"{name}_zero_frac"] = zero_after_rn
    return res


def analyze_arm(pairs: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]], scale: float) -> dict[str, Any]:
    per_layer_frob: dict[int, float] = {}
    per_layer_erank: dict[int, list[float]] = {}
    per_proj_frob: dict[str, float] = {p: 0.0 for p in PROJS}
    per_proj_erank: dict[str, list[float]] = {p: [] for p in PROJS}
    block_sq_frob: dict[str, float] = {"prelude_L0_5": 0.0, "looped_core_L6_17": 0.0, "coda_L18_23": 0.0}
    block_eranks: dict[str, list[float]] = {"prelude_L0_5": [], "looped_core_L6_17": [], "coda_L18_23": []}

    svds: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    bf16_accum: dict[str, list[float]] = {}
    total_sq = 0.0

    for (layer, proj), (A, B) in pairs.items():
        U, S, Vh = _fast_lowrank_svd(A, B, scale)
        svds[(layer, proj)] = (U, S, Vh)
        sq = float((S * S).sum().item())
        er = _effective_rank(S)
        total_sq += sq
        per_layer_frob[layer] = per_layer_frob.get(layer, 0.0) + sq
        per_layer_erank.setdefault(layer, []).append(er)
        per_proj_frob[proj] = per_proj_frob.get(proj, 0.0) + sq
        per_proj_erank.setdefault(proj, []).append(er)
        blk = _layer_block(layer)
        block_sq_frob[blk] += sq
        block_eranks[blk].append(er)

        bstats = _bf16_rounding_stats(A, B)
        for bk, bv in bstats.items():
            bf16_accum.setdefault(bk, []).append(bv)

    total_frob = math.sqrt(total_sq)
    return {
        "total_frob_norm": round(total_frob, 5),
        "block_frob_norm": {k: round(math.sqrt(v), 5) for k, v in block_sq_frob.items()},
        "block_energy_share": {k: round(v / max(1e-12, total_sq), 4) for k, v in block_sq_frob.items()},
        "block_mean_erank": {k: round(sum(v) / max(1, len(v)), 3) for k, v in block_eranks.items()},
        "per_layer_frob": {str(l): round(math.sqrt(v), 5) for l, v in sorted(per_layer_frob.items())},
        "per_layer_erank": {str(l): round(sum(v) / len(v), 3) for l, v in sorted(per_layer_erank.items())},
        "per_proj_frob": {p: round(math.sqrt(v), 5) for p, v in per_proj_frob.items()},
        "per_proj_erank": {p: round(sum(v) / max(1, len(v)), 3) for p, v in per_proj_erank.items()},
        "mean_erank": round(
            sum(x for v in per_layer_erank.values() for x in v) / max(1, sum(len(v) for v in per_layer_erank.values())),
            3,
        ),
        "bf16_master_audit": {k: round(sum(v) / max(1, len(v)), 6) for k, v in bf16_accum.items()},
        "_svds": svds,
    }


def compare_pair(
    svds_1: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    svds_2: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> dict[str, Any]:
    """Compute exact global & per-block ΔW cosine similarity and top-k Grassmann overlap."""
    dot_total = 0.0
    n1_sq_total = 0.0
    n2_sq_total = 0.0
    blk_dot = {"prelude_L0_5": 0.0, "looped_core_L6_17": 0.0, "coda_L18_23": 0.0}
    blk_n1 = {"prelude_L0_5": 0.0, "looped_core_L6_17": 0.0, "coda_L18_23": 0.0}
    blk_n2 = {"prelude_L0_5": 0.0, "looped_core_L6_17": 0.0, "coda_L18_23": 0.0}
    grass_u8, grass_u16 = [], []
    grass_v8, grass_v16 = [], []

    common = sorted(set(svds_1.keys()) & set(svds_2.keys()))
    for key in common:
        layer, _ = key
        U1, S1, Vh1 = svds_1[key]
        U2, S2, Vh2 = svds_2[key]
        # Exact Frobenius inner product <U1 diag(S1) Vh1, U2 diag(S2) Vh2> = trace((U1^T U2) diag(S2) (Vh2 Vh1^T) diag(S1))
        UtU = U1.T @ U2            # [r, r]
        VtV = Vh1 @ Vh2.T          # [r, r]
        dot = float(((UtU * VtV) * (S1.unsqueeze(1) * S2.unsqueeze(0))).sum().item())
        s1_sq = float((S1 * S1).sum().item())
        s2_sq = float((S2 * S2).sum().item())

        dot_total += dot
        n1_sq_total += s1_sq
        n2_sq_total += s2_sq
        blk = _layer_block(layer)
        blk_dot[blk] += dot
        blk_n1[blk] += s1_sq
        blk_n2[blk] += s2_sq

        for k, bu, bv in [(8, grass_u8, grass_v8), (16, grass_u16, grass_v16)]:
            kk = min(k, U1.size(1), U2.size(1))
            bu.append(float((UtU[:kk, :kk] ** 2).sum().item()) / kk)
            bv.append(float((VtV[:kk, :kk] ** 2).sum().item()) / kk)

    cos_global = dot_total / max(1e-12, math.sqrt(n1_sq_total * n2_sq_total))
    cos_by_blk = {
        b: round(blk_dot[b] / max(1e-12, math.sqrt(blk_n1[b] * blk_n2[b])), 4) for b in blk_dot
    }
    return {
        "cosine_global": round(cos_global, 4),
        "cosine_by_block": cos_by_blk,
        "grassmann_U_top8": round(sum(grass_u8) / max(1, len(grass_u8)), 4),
        "grassmann_U_top16": round(sum(grass_u16) / max(1, len(grass_u16)), 4),
        "grassmann_V_top8": round(sum(grass_v8) / max(1, len(grass_v8)), 4),
        "grassmann_V_top16": round(sum(grass_v16) / max(1, len(grass_v16)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", action="append", required=True, help="name=/path/to/final_lora")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    arms_data: dict[str, Any] = {}
    svds_by_arm: dict[str, Any] = {}
    arm_names: list[str] = []

    for spec in args.arm:
        name, p_str = spec.split("=", 1)
        name = name.strip()
        pairs, scale = load_lora_ab(Path(p_str.strip()))
        print(f"[WeightGeom] Loaded {name}: {len(pairs)} (layer, proj) pairs (scale={scale})", flush=True)
        res = analyze_arm(pairs, scale)
        svds_by_arm[name] = res.pop("_svds")
        arms_data[name] = res
        arm_names.append(name)

    pairwise: dict[str, Any] = {}
    for i in range(len(arm_names)):
        for j in range(i + 1, len(arm_names)):
            a, b = arm_names[i], arm_names[j]
            pairwise[f"{a}__vs__{b}"] = compare_pair(svds_by_arm[a], svds_by_arm[b])

    out = {"arms": arms_data, "pairwise": pairwise}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[WeightGeom] Saved -> {args.output}", flush=True)
    for name, d in arms_data.items():
        print(
            f"  {name:22s}: ||ΔW||_F={d['total_frob_norm']:.4f} | erank={d['mean_erank']:.2f} | "
            f"energy={d['block_energy_share']}",
            flush=True,
        )
    print("\nPairwise ΔW Cosine & Grassmann Top-8 (U):", flush=True)
    for pk, pv in pairwise.items():
        print(
            f"  {pk:44s}: cos={pv['cosine_global']:+.4f} {pv['cosine_by_block']} | "
            f"grassU8={pv['grassmann_U_top8']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
