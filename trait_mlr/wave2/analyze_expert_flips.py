"""Zero-GPU ($0.03 CPU) Wave 2 Mechanistic Weight-Geometry & Expert-Flip Analyzer.

Directly compares all 6 Wave 2 full-parameter NVFP4/MXFP8 checkpoints (`W2-1 RL SR/RN`,
`W2-2 Self-MLR SR/RN`, `W2-3 Static SFT SR/RN`) against the untouched base release
`thinkingmachines/Inkling-2-Mini/model-00001-of-00001.safetensors` inside Modal (no 18 GB download):

1. Exact NVFP4 (L0-19) flip counts, flip rates, sign-matched flip overlap (Jaccard + sign-agreement),
   and 128-expert specialization correlation across (W2-1 RL, W2-2 Self-MLR, W2-3 Static SFT).
2. Exact MXFP8 (L20-23) flip rates, dequantized ΔW Frobenius norms, and pairwise cosine similarity.
3. Exact BF16/FP32 Attention, Loop Controllers, Short-Convs, AttnRes, and Embed/Unembed ΔW norms
   and pairwise cosine similarity across all 3 arms AND SR vs. RN exports.
4. Layer-depth profile (L0-5 pre-loop, L6-17 loop core, L18-23 coda) + component energy budget.
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any

import modal

from trait_mlr.config import REMOTE_DATA_ROOT, REMOTE_HF_CACHE, RESULTS_DIR
from trait_mlr.wave2.modal_wave2 import cache_vol, data_vol, inkling_image

app = modal.App("trait-mlr-wave2-expert-analysis")


@app.function(
    image=inkling_image,
    cpu=8.0,
    memory=65536,
    volumes={REMOTE_HF_CACHE: cache_vol, REMOTE_DATA_ROOT: data_vol},
    timeout=3600,
)
def run_expert_flip_analysis() -> dict[str, Any]:
    import subprocess

    data_vol.reload()
    cache_vol.reload()

    script = r"""
import glob, json, math, re, time
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from trait_mlr.wave2.quant_sr import dequantize_nvfp4, dequantize_mxfp8, ReleaseExpertScales

t0 = time.time()
base_st = sorted(glob.glob(
    "/root/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/*/model-00001-of-00001.safetensors"
))[-1]
scales = ReleaseExpertScales.from_safetensors(base_st)

arms = {
    "w2_1_rl_sr": "/mnt/trait_mlr/wave2/w2_1_full_rl_fp4_sr/final_fp4_sr/model-00001-of-00001.safetensors",
    "w2_1_rl_rn": "/mnt/trait_mlr/wave2/w2_1_full_rl_fp4_sr/final_fp4_rn/model-00001-of-00001.safetensors",
    "w2_2_mlr_sr": "/mnt/trait_mlr/wave2/w2_2_full_mlr_self_fp4_sr/final_fp4_sr/model-00001-of-00001.safetensors",
    "w2_2_mlr_rn": "/mnt/trait_mlr/wave2/w2_2_full_mlr_self_fp4_sr/final_fp4_rn/model-00001-of-00001.safetensors",
    "w2_3_sft_sr": "/mnt/trait_mlr/wave2/w2_3_full_sft_static_fp4_sr/final_fp4_sr/model-00001-of-00001.safetensors",
    "w2_3_sft_rn": "/mnt/trait_mlr/wave2/w2_3_full_sft_static_fp4_sr/final_fp4_rn/model-00001-of-00001.safetensors",
}
sr_arms = ["w2_1_rl_sr", "w2_2_mlr_sr", "w2_3_sft_sr"]
sr_pairs = [("w2_1_rl_sr", "w2_2_mlr_sr"), ("w2_1_rl_sr", "w2_3_sft_sr"), ("w2_2_mlr_sr", "w2_3_sft_sr")]
rn_pairs = [("w2_1_rl_rn", "w2_2_mlr_rn"), ("w2_1_rl_rn", "w2_3_sft_rn"), ("w2_2_mlr_rn", "w2_3_sft_rn")]
sr_rn_pairs = [("w2_1_rl_sr", "w2_1_rl_rn"), ("w2_2_mlr_sr", "w2_2_mlr_rn"), ("w2_3_sft_sr", "w2_3_sft_rn")]

def _canon_nvfp4(u8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    lo = u8 & 0x0F
    hi = u8 >> 4
    lo = torch.where(lo == 8, torch.zeros_like(lo), lo)
    hi = torch.where(hi == 8, torch.zeros_like(hi), hi)
    return lo, hi

def _categorize(k: str) -> str:
    if ".mlp.experts." in k:
        m = re.search(r"\.layers\.(\d+)\.", k)
        L = int(m.group(1))
        return "experts_nvfp4_L0_19" if L < 20 else "experts_mxfp8_L20_23"
    if ".mlp.gate." in k:
        return "router_frozen"
    if ".attn." in k and ("sconv" not in k):
        return "attention"
    if "sconv" in k:
        return "short_conv"
    if ".controllers." in k or "middle_cycle_cross_pass" in k:
        return "loop_controllers"
    if "attn_res." in k:
        return "attn_res"
    if "embed" in k or "unembed" in k:
        return "embed_unembed"
    return "norms"

def _layer_bucket(k: str) -> str:
    m = re.search(r"\.layers\.(\d+)\.", k)
    if not m:
        return "non_layer"
    L = int(m.group(1))
    if L < 6:
        return "L0_5_preloop"
    if L < 18:
        return "L6_17_loopcore"
    if L < 20:
        return "L18_19_coda_nvfp4"
    return "L20_23_coda_mxfp8"

sfs = {name: safe_open(path, framework="pt", device="cpu") for name, path in arms.items()}
base_sf = safe_open(base_st, framework="pt", device="cpu")

# Accumulators
comp_energy = {a: {} for a in arms}          # arm -> cat -> sum(||ΔW||_F^2)
layer_energy = {a: {} for a in arms}         # arm -> layer_bucket -> sum(||ΔW||_F^2)
per_layer_nvfp4_flips = {a: [0]*20 for a in sr_arms}
per_layer_nvfp4_tot = [0]*20
per_expert_flips = {a: np.zeros((20, 128), dtype=np.int64) for a in sr_arms}
per_layer_mxfp8_flips = {a: [0]*4 for a in arms}
per_layer_mxfp8_tot = [0]*4

# Pairwise cosine accumulators by category: (a, b) -> cat -> [dot, na2, nb2]
pair_cos = {}
for p in sr_pairs + rn_pairs + sr_rn_pairs:
    pair_cos[p] = {}

# Exact NVFP4 flip-mask Jaccard & sign agreement across SR pairs
nvfp4_mask_stats = {p: {"inter": 0, "union": 0, "same_code": 0, "same_sign_delta": 0, "a_only": 0, "b_only": 0} for p in sr_pairs}

# 1. Analyze L0-19 NVFP4 experts
for L in range(20):
    for proj in ("w13", "w2"):
        wk = f"model.llm.layers.{L}.mlp.experts.{proj}_weight"
        sk = f"model.llm.layers.{L}.mlp.experts.{proj}_weight_scale"
        amax = scales.amax[(L, proj)]
        denom = scales.outer_denom[(L, proj)]

        b_w = base_sf.get_tensor(wk)
        b_s = base_sf.get_tensor(sk)
        b_lo, b_hi = _canon_nvfp4(b_w)
        b_deq = dequantize_nvfp4(b_w, b_s, amax, denom, out_dtype=torch.float32)
        n_el = b_w.numel() * 2
        per_layer_nvfp4_tot[L] += n_el

        deltas = {}
        flip_masks = {}
        codes_arm = {}
        for a in arms:
            aw = sfs[a].get_tensor(wk)
            as_ = sfs[a].get_tensor(sk)
            a_deq = dequantize_nvfp4(aw, as_, amax, denom, out_dtype=torch.float32)
            dw = a_deq - b_deq
            e2 = float(dw.double().pow(2).sum().item())
            comp_energy[a]["experts_nvfp4_L0_19"] = comp_energy[a].get("experts_nvfp4_L0_19", 0.0) + e2
            lb = _layer_bucket(wk)
            layer_energy[a][lb] = layer_energy[a].get(lb, 0.0) + e2
            deltas[a] = dw

            if a in sr_arms:
                alo, ahi = _canon_nvfp4(aw)
                fl_lo = (alo != b_lo)
                fl_hi = (ahi != b_hi)
                n_fl = int(fl_lo.sum().item() + fl_hi.sum().item())
                per_layer_nvfp4_flips[a][L] += n_fl
                per_exp = (fl_lo.sum(dim=(1, 2)) + fl_hi.sum(dim=(1, 2))).numpy()
                per_expert_flips[a][L] += per_exp
                flip_masks[a] = (fl_lo, fl_hi)
                codes_arm[a] = (alo, ahi)

        # Pairwise delta cosine across SR, RN, SR-RN pairs
        for p in sr_pairs + rn_pairs + sr_rn_pairs:
            a, b = p
            da, db = deltas[a], deltas[b]
            dot = float((da.double() * db.double()).sum().item())
            na2 = float(da.double().pow(2).sum().item())
            nb2 = float(db.double().pow(2).sum().item())
            st = pair_cos[p].setdefault("experts_nvfp4_L0_19", [0.0, 0.0, 0.0])
            st[0] += dot; st[1] += na2; st[2] += nb2

        # Exact NVFP4 flip-mask overlap & directional agreement for SR pairs
        for p in sr_pairs:
            a, b = p
            fa_lo, fa_hi = flip_masks[a]
            fb_lo, fb_hi = flip_masks[b]
            inter_lo = fa_lo & fb_lo
            inter_hi = fa_hi & fb_hi
            union_lo = fa_lo | fb_lo
            union_hi = fa_hi | fb_hi
            ms = nvfp4_mask_stats[p]
            ms["inter"] += int(inter_lo.sum().item() + inter_hi.sum().item())
            ms["union"] += int(union_lo.sum().item() + union_hi.sum().item())
            ms["same_code"] += int(((codes_arm[a][0] == codes_arm[b][0]) & inter_lo).sum().item() + ((codes_arm[a][1] == codes_arm[b][1]) & inter_hi).sum().item())
            ms["a_only"] += int((fa_lo & ~fb_lo).sum().item() + (fa_hi & ~fb_hi).sum().item())
            ms["b_only"] += int((fb_lo & ~fa_lo).sum().item() + (fb_hi & ~fa_hi).sum().item())
            # Sign agreement of dequantized deltas on shared flipped weights
            same_sgn = ((deltas[a] * deltas[b]) > 0)
            ms["same_sign_delta"] += int(same_sgn.sum().item())
        del deltas, flip_masks, codes_arm, b_deq

# 2. Analyze L20-23 MXFP8 experts
for L in range(20, 24):
    for proj in ("w13", "w2"):
        wk = f"model.llm.layers.{L}.mlp.experts.{proj}_weight"
        sk = f"model.llm.layers.{L}.mlp.experts.{proj}_weight_scale"
        b_w = base_sf.get_tensor(wk)
        b_s = base_sf.get_tensor(sk)
        b_deq = dequantize_mxfp8(b_w, b_s, out_dtype=torch.float32)
        per_layer_mxfp8_tot[L - 20] += b_w.numel()

        deltas = {}
        for a in arms:
            aw = sfs[a].get_tensor(wk)
            as_ = sfs[a].get_tensor(sk)
            per_layer_mxfp8_flips[a][L - 20] += int((aw.view(torch.uint8) != b_w.view(torch.uint8)).sum().item())
            a_deq = dequantize_mxfp8(aw, as_, out_dtype=torch.float32)
            dw = a_deq - b_deq
            e2 = float(dw.double().pow(2).sum().item())
            comp_energy[a]["experts_mxfp8_L20_23"] = comp_energy[a].get("experts_mxfp8_L20_23", 0.0) + e2
            lb = _layer_bucket(wk)
            layer_energy[a][lb] = layer_energy[a].get(lb, 0.0) + e2
            deltas[a] = dw

        for p in sr_pairs + rn_pairs + sr_rn_pairs:
            a, b = p
            da, db = deltas[a], deltas[b]
            dot = float((da.double() * db.double()).sum().item())
            na2 = float(da.double().pow(2).sum().item())
            nb2 = float(db.double().pow(2).sum().item())
            st = pair_cos[p].setdefault("experts_mxfp8_L20_23", [0.0, 0.0, 0.0])
            st[0] += dot; st[1] += na2; st[2] += nb2
        del deltas, b_deq

# 3. Analyze ALL non-expert BF16/FP32 LLM tensors
for k in sorted(base_sf.keys()):
    if not k.startswith("model.llm.") or ".mlp.experts." in k:
        continue
    cat = _categorize(k)
    lb = _layer_bucket(k)
    b_t = base_sf.get_tensor(k).float()
    if k == "model.llm.unembed.weight":
        b_t = b_t[:200058]  # compare valid vocab rows only (ignore zero-padded tail)
    deltas = {}
    for a in arms:
        a_t = sfs[a].get_tensor(k).float()
        if k == "model.llm.unembed.weight":
            a_t = a_t[:200058]
        dw = a_t - b_t
        e2 = float(dw.double().pow(2).sum().item())
        comp_energy[a][cat] = comp_energy[a].get(cat, 0.0) + e2
        layer_energy[a][lb] = layer_energy[a].get(lb, 0.0) + e2
        deltas[a] = dw

    for p in sr_pairs + rn_pairs + sr_rn_pairs:
        a, b = p
        da, db = deltas[a], deltas[b]
        dot = float((da.double() * db.double()).sum().item())
        na2 = float(da.double().pow(2).sum().item())
        nb2 = float(db.double().pow(2).sum().item())
        st = pair_cos[p].setdefault(cat, [0.0, 0.0, 0.0])
        st[0] += dot; st[1] += na2; st[2] += nb2
        st_all = pair_cos[p].setdefault("ALL_NON_EXPERT", [0.0, 0.0, 0.0])
        st_all[0] += dot; st_all[1] += na2; st_all[2] += nb2

# Add ALL_PARAMS total cosine
for p in sr_pairs + rn_pairs + sr_rn_pairs:
    tot = [0.0, 0.0, 0.0]
    for cat in ("experts_nvfp4_L0_19", "experts_mxfp8_L20_23", "ALL_NON_EXPERT"):
        v = pair_cos[p].get(cat, [0.0, 0.0, 0.0])
        tot[0] += v[0]; tot[1] += v[1]; tot[2] += v[2]
    pair_cos[p]["ALL_PARAMS"] = tot

def _finalize_cos(d):
    out = {}
    for k, (dot, na2, nb2) in d.items():
        denom = math.sqrt(max(0.0, na2) * max(0.0, nb2))
        out[k] = round(dot / denom, 5) if denom > 1e-18 else 0.0
    return out

# Compute 128-expert specialization Spearman/Pearson correlation across (20 * 128 = 2560 experts)
from scipy.stats import spearmanr, pearsonr
expert_corr = {}
for a, b in sr_pairs:
    va = per_expert_flips[a].reshape(-1).astype(np.float64)
    vb = per_expert_flips[b].reshape(-1).astype(np.float64)
    rho, p_s = spearmanr(va, vb)
    r, p_p = pearsonr(va, vb)
    expert_corr[f"{a}__vs__{b}"] = {
        "spearman_rho_2560_experts": round(float(rho), 5),
        "pearson_r_2560_experts": round(float(r), 5),
    }

# Finalize component energy shares (%)
energy_summary = {}
for a in arms:
    tot_e2 = sum(comp_energy[a].values())
    energy_summary[a] = {
        "total_l2_norm": round(math.sqrt(max(0.0, tot_e2)), 4),
        "by_component_l2": {k: round(math.sqrt(max(0.0, v)), 4) for k, v in sorted(comp_energy[a].items())},
        "by_component_energy_pct": {k: round(100.0 * v / max(1e-18, tot_e2), 2) for k, v in sorted(comp_energy[a].items())},
        "by_layer_bucket_energy_pct": {k: round(100.0 * v / max(1e-18, tot_e2), 2) for k, v in sorted(layer_energy[a].items())},
    }

# Finalize NVFP4 flip overlap summary
nvfp4_overlap_summary = {}
for (a, b), ms in nvfp4_mask_stats.items():
    jacc = ms["inter"] / max(1, ms["union"])
    same_code_frac = ms["same_code"] / max(1, ms["inter"])
    nvfp4_overlap_summary[f"{a}__vs__{b}"] = {
        **ms,
        "jaccard": round(jacc, 5),
        "same_code_given_both_flipped": round(same_code_frac, 5),
    }

report = {
    "elapsed_s": round(time.time() - t0, 2),
    "energy_summary": energy_summary,
    "pairwise_delta_cosine": {f"{a}__vs__{b}": _finalize_cos(v) for (a, b), v in pair_cos.items()},
    "nvfp4_flip_overlap": nvfp4_overlap_summary,
    "expert_specialization_corr": expert_corr,
    "per_layer_nvfp4_flip_pct": {
        a: [round(100.0 * per_layer_nvfp4_flips[a][L] / max(1, per_layer_nvfp4_tot[L]), 5) for L in range(20)]
        for a in sr_arms
    },
    "per_layer_mxfp8_flip_pct": {
        a: [round(100.0 * per_layer_mxfp8_flips[a][i] / max(1, per_layer_mxfp8_tot[i]), 4) for i in range(4)]
        for a in arms
    },
}
Path("/mnt/trait_mlr/wave2/expert_flip_analysis.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
"""
    out = subprocess.check_output(["/opt/train_venv/bin/python", "-c", script], text=True)
    data_vol.commit()
    return json.loads(out)


@app.local_entrypoint()
def main() -> None:
    res = run_expert_flip_analysis.remote()
    out_p = RESULTS_DIR / "wave2" / "expert_flip_analysis.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n")
    print(f"Saved Wave 2 expert flip analysis -> {out_p}")
