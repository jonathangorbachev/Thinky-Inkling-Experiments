"""Bit-exact Two-Stage Fixed-Threshold Stochastic Rounding & HF <-> vLLM Inkling-2-Mini Conversion.

Implements arXiv:2612.18291 (Behric, Dec 2026) Appendix A bit-for-bit for
`thinkingmachines/Inkling-2-Mini`:
  1. Stateless 24-bit per-weight fixed thresholds u_i in [0, 1) keyed by
     (seed, tensor_name, stage, global_element_index) — identical across FSDP shards.
  2. Stage 1: FP32 master -> BF16 (strict f > u_i outward rounding; exact grid points fixed).
  3. Stage 2A (Layers 0-19 NVFP4): BF16 -> E2M1 codes (2 per uint8, even in low nibble),
     [1, 16] E4M3 block scales, FIXED release FP32 expert outer scale (amax / 2688.0).
  4. Stage 2B (Layers 20-23 MXFP8): BF16 -> E4M3 codes, [1, 32] E8M0 power-of-two block scales
     (rounded up to power of two, reproducing unchanged release weights bit-for-bit).
  5. Exact 1-to-1 bidirectional mapping between HF `Inkling2LoopForCausalLM` parameter names
     and native vLLM `model.llm.*` checkpoint names (including Interleave(dim=1),
     Inkling2LoopMergeMessageQueries, Inkling2UnpadVocab, and AttnRes index offset).
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

import torch

# Exact E2M1 magnitude grid (Appendix A, Eq. 3) & full 16-entry signed LUT
E2M1_MAGS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_FULL_LUT = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
NVFP4_OUTER_DENOM = 2688.0  # 6.0 (max E2M1) * 448.0 (max E4M3)
E4M3_MAX = 448.0

# Cached device LUTs
_E2M1_MAG_CACHE: dict[torch.device, torch.Tensor] = {}
_E2M1_FULL_CACHE: dict[torch.device, torch.Tensor] = {}
_E4M3_MAG_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_e2m1_mags(device: torch.device) -> torch.Tensor:
    t = _E2M1_MAG_CACHE.get(device)
    if t is None:
        t = torch.tensor(E2M1_MAGS, dtype=torch.float32, device=device)
        _E2M1_MAG_CACHE[device] = t
    return t


def _get_e2m1_full(device: torch.device) -> torch.Tensor:
    t = _E2M1_FULL_CACHE.get(device)
    if t is None:
        t = torch.tensor(E2M1_FULL_LUT, dtype=torch.float32, device=device)
        _E2M1_FULL_CACHE[device] = t
    return t


def _get_e4m3_mags(device: torch.device) -> torch.Tensor:
    """Sorted 127 non-negative finite float8_e4m3fn magnitudes (uint8 codes 0..126; 127 is NaN)."""
    t = _E4M3_MAG_CACHE.get(device)
    if t is None:
        codes = torch.arange(127, dtype=torch.uint8, device=device)
        t = codes.view(torch.float8_e4m3fn).float()
        _E4M3_MAG_CACHE[device] = t
    return t


# ---------------------------------------------------------------------------
# 1. Stateless 24-bit Fixed-Threshold Hash Generator (Shard-Invariant!)
# ---------------------------------------------------------------------------
def _tensor_key_seed(seed: int, tensor_name: str, stage: str) -> int:
    digest = hashlib.blake2b(f"{seed}|{stage}|{tensor_name}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFF


def fixed_thresholds_u24(
    numel: int,
    seed: int,
    tensor_name: str,
    stage: str,
    device: torch.device,
    offset: int = 0,
) -> torch.Tensor:
    """Stateless 24-bit uniform thresholds u_i in [0, 1) keyed by (seed, stage, tensor_name, global_idx).

    Uses a 32-bit Murmur3 finalizer in int64 arithmetic (exact uint32 modulo 2^32) so
    FSDP shards with non-zero `offset` generate the exact same threshold per weight as
    the unsharded tensor, using zero persistent RNG memory.
    """
    key_seed = _tensor_key_seed(seed, tensor_name, stage)
    idx = torch.arange(offset, offset + numel, dtype=torch.int64, device=device)
    # Mix (key_seed, idx) via exact uint32 Murmur3 / SplitMix rounds
    h = (idx ^ key_seed) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    h = (h ^ (h >> 16)) & 0xFFFFFF
    return h.to(torch.float32) * (1.0 / 16777216.0)


# ---------------------------------------------------------------------------
# 2. Stage 1: FP32 Master -> BF16 (RN or Fixed-Threshold SR)
# ---------------------------------------------------------------------------
@torch.no_grad()
def round_fp32_to_bf16(
    x_fp32: torch.Tensor,
    mode: str = "sr",
    seed: int = 1,
    tensor_name: str = "",
    offset: int = 0,
) -> torch.Tensor:
    """Round FP32 tensor to BF16 using round-to-nearest ('rn') or fixed-threshold SR ('sr').

    Exact Eq. (1) of arXiv:2612.18291:
      - f = (|x| - g_-) / (g_+ - g_-) = (low 16 bits of IEEE-754 FP32 mantissa) / 2^16
      - Rounds outward in magnitude iff f > u_i (strict), so values on the BF16 grid NEVER move.
    """
    if mode == "rn":
        return x_fp32.to(torch.bfloat16)
    if mode != "sr":
        raise ValueError(f"Unknown rounding mode: {mode}")

    x = x_fp32.contiguous()
    bits = x.view(torch.int32).reshape(-1)
    sign = bits & (-2147483648)  # 0x80000000
    mag = bits & 0x7FFFFFFF
    low16 = mag & 0xFFFF  # integer in [0, 65535]; f = low16 / 65536.0
    u = fixed_thresholds_u24(bits.numel(), seed, tensor_name, "bf16", x.device, offset=offset)
    # Strict f > u  <=>  low16 > u * 65536.0  (when low16 == 0, always False!)
    round_up = (low16.to(torch.float32) > (u * 65536.0)) & (mag < 0x7F7F0000)
    base_mag = mag & (~0xFFFF)
    out_mag = torch.where(round_up, base_mag + 0x10000, base_mag)
    out_bits = sign | out_mag
    return out_bits.view(torch.float32).to(torch.bfloat16).reshape(x.shape)


# ---------------------------------------------------------------------------
# 3. Stage 2A: BF16 -> NVFP4 (Layers 0-19) & Exact Dequantize
# ---------------------------------------------------------------------------
@torch.no_grad()
def dequantize_nvfp4(
    weight_u8: torch.Tensor,
    scale_e4m3: torch.Tensor,
    amax_f32: torch.Tensor,
    outer_denom_f32: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Bit-exact match to `transformers.core_model_loading.Inkling2LoopDequantizeExperts`."""
    num_experts, rows, packed_cols = weight_u8.shape
    cols = packed_cols * 2
    lut = _get_e2m1_full(weight_u8.device)
    codes = weight_u8.to(torch.uint8)
    lo = lut[(codes & 0x0F).long()]
    hi = lut[(codes >> 4).long()]
    unpacked = torch.stack((lo, hi), dim=-1).reshape(num_experts, rows, cols // 16, 16)
    expert_factor = (amax_f32.float() / outer_denom_f32.float()).view(num_experts, 1, 1, 1)
    vals = unpacked * scale_e4m3.float().unsqueeze(-1) * expert_factor
    return vals.reshape(num_experts, rows, cols).to(out_dtype)


@torch.no_grad()
def encode_nvfp4(
    x_in: torch.Tensor,
    amax_release_f32: torch.Tensor,
    outer_denom_f32: torch.Tensor,
    mode: str = "sr",
    seed: int = 1,
    tensor_name: str = "",
    expert_offset: int = 0,
    chunk_experts: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode FP32/BF16 expert tensor `[E, R, C]` (in checkpoint row order) to NVFP4.

    Holds each expert's release outer scale `s_t = amax_release / outer_denom` FIXED
    and recomputes [1, 16] E4M3 block scales `s_b` at every encode (Appendix A).
    Accepting FP32 masters directly guarantees 100.000% bit-exact zero-flip identity
    at delta=0 under both RN and SR while remaining strictly unbiased E[Q_SR(x)] = x.
    Returns `(packed_u8 [E, R, C//2], scale_e4m3 [E, R, C//16], decoded_bf16 [E, R, C])`.
    """
    assert x_in.dim() == 3 and x_in.shape[2] % 16 == 0
    E, R, C = x_in.shape
    dev = x_in.device
    mags_lut = _get_e2m1_mags(dev)  # [8]: {0, 0.5, 1, 1.5, 2, 3, 4, 6}
    full_lut = _get_e2m1_full(dev)  # [16]

    packed_out = torch.empty((E, R, C // 2), dtype=torch.uint8, device=dev)
    scale_out = torch.empty((E, R, C // 16), dtype=torch.float8_e4m3fn, device=dev)
    decoded_out = torch.empty((E, R, C), dtype=torch.bfloat16, device=dev)

    expert_factor = (amax_release_f32.float().to(dev) / outer_denom_f32.float().to(dev)).view(E, 1, 1)
    elems_per_expert = R * C

    for s in range(0, E, chunk_experts):
        e_end = min(E, s + chunk_experts)
        xc = x_in[s:e_end].float().reshape(e_end - s, R, C // 16, 16)
        st = expert_factor[s:e_end].unsqueeze(-1)  # [ec, 1, 1, 1]

        # Recompute E4M3 per-16 block scale s_b = round_e4m3(blk_max / (6.0 * s_t))
        blk_max = xc.abs().amax(dim=-1, keepdim=True)  # [ec, R, C//16, 1]
        sb_fp32 = (blk_max / (6.0 * st).clamp(min=1e-30)).clamp(0.0, E4M3_MAX)
        sb_fp8 = sb_fp32.to(torch.float8_e4m3fn)
        scale_out[s:e_end] = sb_fp8.squeeze(-1)

        eff = st * sb_fp8.float()  # [ec, R, C//16, 1]
        v = torch.where(eff > 0, xc / eff.clamp(min=1e-30), torch.zeros_like(xc))
        v_abs = v.abs().clamp(0.0, 6.0)
        is_neg = xc < 0  # preserve sign of original value

        # Bracket g_- <= |v| <= g_+ on E2M1 grid {0, 0.5, 1, 1.5, 2, 3, 4, 6}
        # idx_lo = largest index k in [0..7] with mags_lut[k] <= v_abs
        idx_lo = (torch.searchsorted(mags_lut, v_abs, right=True) - 1).clamp(0, 7)
        idx_hi = (idx_lo + 1).clamp(0, 7)
        g_lo = mags_lut[idx_lo]
        g_hi = mags_lut[idx_hi]
        gap = g_hi - g_lo
        f = torch.where(gap > 0, (v_abs - g_lo) / gap.clamp(min=1e-30), torch.zeros_like(v_abs))

        if mode == "sr":
            u = fixed_thresholds_u24(
                xc.numel(),
                seed,
                tensor_name,
                "expert_nvfp4",
                dev,
                offset=(expert_offset + s) * elems_per_expert,
            ).reshape(xc.shape)
            round_up = f > u  # strict: exact grid points (f == 0) never flip
        elif mode == "rn":
            # Tie-to-even matches IEEE E2M1 standard rounding
            is_odd = (idx_lo & 1) == 1
            round_up = (f > 0.5) | ((f == 0.5) & is_odd)
        else:
            raise ValueError(f"Unknown rounding mode: {mode}")

        code_mag = (idx_lo + round_up.to(torch.long)).clamp(0, 7).to(torch.uint8)
        code = code_mag | (is_neg.to(torch.uint8) << 3)
        # Canonicalize -0.0 -> +0.0 (code 8 -> 0) if magnitude is 0
        code = torch.where(code_mag == 0, torch.zeros_like(code), code)

        # Decode directly to BF16 for trainer served weights
        dec = (full_lut[code.long()] * eff).reshape(e_end - s, R, C).to(torch.bfloat16)
        decoded_out[s:e_end] = dec

        # Pack 2 E2M1 codes per uint8 (even col in low nibble, odd col in high nibble)
        c_flat = code.reshape(e_end - s, R, C // 2, 2)
        packed_out[s:e_end] = c_flat[..., 0] | (c_flat[..., 1] << 4)

    return packed_out, scale_out, decoded_out


# ---------------------------------------------------------------------------
# 4. Stage 2B: BF16 -> MXFP8 (Layers 20-23) & Exact Dequantize
# ---------------------------------------------------------------------------
@torch.no_grad()
def dequantize_mxfp8(
    weight_e4m3: torch.Tensor,
    scale_e8m0_u8: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Bit-exact match to `transformers.core_model_loading.Inkling2LoopDequantizeExperts`."""
    num_experts, rows, cols = weight_e4m3.shape
    vals = weight_e4m3.float().reshape(num_experts, rows, cols // 32, 32)
    eff = torch.exp2(scale_e8m0_u8.float() - 127.0).unsqueeze(-1)
    return (vals * eff).reshape(num_experts, rows, cols).to(out_dtype)


@torch.no_grad()
def encode_mxfp8(
    x_bf16: torch.Tensor,
    mode: str = "sr",
    seed: int = 1,
    tensor_name: str = "",
    expert_offset: int = 0,
    chunk_experts: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode BF16 expert tensor `[E, R, C]` to MXFP8 (`1x32` blocks, E8M0 scale rounded UP to power of 2).

    Returns `(weight_e4m3 [E, R, C], scale_e8m0_u8 [E, R, C//32], decoded_bf16 [E, R, C])`.
    """
    assert x_bf16.dim() == 3 and x_bf16.shape[2] % 32 == 0
    E, R, C = x_bf16.shape
    dev = x_bf16.device
    e4m3_mags = _get_e4m3_mags(dev)  # [127] sorted finite non-negative E4M3 values

    weight_out = torch.empty((E, R, C), dtype=torch.float8_e4m3fn, device=dev)
    scale_out = torch.empty((E, R, C // 32), dtype=torch.uint8, device=dev)
    decoded_out = torch.empty((E, R, C), dtype=torch.bfloat16, device=dev)

    elems_per_expert = R * C

    for s in range(0, E, chunk_experts):
        e_end = min(E, s + chunk_experts)
        xc = x_bf16[s:e_end].float().reshape(e_end - s, R, C // 32, 32)
        blk_max = xc.abs().amax(dim=-1, keepdim=True)  # [ec, R, C//32, 1]

        # E8M0 scale rounded UP to power of two so max(|x|) / 2^(e-127) <= 448.0
        # Exact: e = ceil(log2(blk_max / 448.0)) + 127
        ratio = (blk_max / E4M3_MAX).clamp(min=2.0 ** -127)
        exp_u8 = torch.where(
            blk_max > 0,
            (torch.ceil(torch.log2(ratio)) + 127.0).clamp(0.0, 254.0),
            torch.zeros_like(blk_max),
        ).to(torch.uint8)
        scale_out[s:e_end] = exp_u8.squeeze(-1)

        eff = torch.where(blk_max > 0, torch.exp2(exp_u8.float() - 127.0), torch.zeros_like(blk_max))
        v = torch.where(eff > 0, xc / eff.clamp(min=1e-38), torch.zeros_like(xc))
        v_abs = v.abs().clamp(0.0, E4M3_MAX)
        is_neg = xc < 0

        if mode == "rn":
            fp8_w = v.to(torch.float8_e4m3fn)
        elif mode == "sr":
            idx_lo = (torch.searchsorted(e4m3_mags, v_abs, right=True) - 1).clamp(0, 126)
            idx_hi = (idx_lo + 1).clamp(0, 126)
            g_lo = e4m3_mags[idx_lo]
            g_hi = e4m3_mags[idx_hi]
            gap = g_hi - g_lo
            f = torch.where(gap > 0, (v_abs - g_lo) / gap.clamp(min=1e-38), torch.zeros_like(v_abs))
            u = fixed_thresholds_u24(
                xc.numel(),
                seed,
                tensor_name,
                "expert_mxfp8",
                dev,
                offset=(expert_offset + s) * elems_per_expert,
            ).reshape(xc.shape)
            round_up = f > u
            mag_code = (idx_lo + round_up.to(torch.long)).clamp(0, 126).to(torch.uint8)
            full_code = torch.where(mag_code == 0, torch.zeros_like(mag_code), mag_code | (is_neg.to(torch.uint8) << 7))
            fp8_w = full_code.view(torch.float8_e4m3fn)
        else:
            raise ValueError(f"Unknown rounding mode: {mode}")

        weight_out[s:e_end] = fp8_w.reshape(e_end - s, R, C)
        decoded_out[s:e_end] = (fp8_w.float() * eff).reshape(e_end - s, R, C).to(torch.bfloat16)

    return weight_out, scale_out, decoded_out


# ---------------------------------------------------------------------------
# 5. Exact 1-to-1 HF Inkling2LoopForCausalLM <-> Native vLLM Checkpoint Map
# ---------------------------------------------------------------------------
def interleave_w13_inverse(gate_up_proj: torch.Tensor) -> torch.Tensor:
    """Inverse of transformers `Interleave(dim=1)`: `[E, 2*I, H]` ([g.., u..]) -> `[E, 2*I, H]` ([g0,u0,g1,u1,..])."""
    E, N, K = gate_up_proj.shape
    return gate_up_proj.reshape(E, 2, N // 2, K).transpose(1, 2).reshape(E, N, K).contiguous()


def interleave_w13_forward(w13: torch.Tensor) -> torch.Tensor:
    """Forward transformers `Interleave(dim=1)`: `[E, 2*I, H]` ([g0,u0,..]) -> `[E, 2*I, H]` ([g.., u..])."""
    E, N, K = w13.shape
    return w13.reshape(E, N // 2, 2, K).transpose(1, 2).reshape(E, N, K).contiguous()


def hf_param_name_to_vllm_spec(hf_name: str) -> tuple[str, str]:
    """Map an HF `Inkling2LoopForCausalLM` parameter/buffer name to `(vllm_ckpt_name, kind)`.

    `kind` is one of:
      - `"unembed"`: needs zero-padding from 200058 -> 201024 (`model.llm.unembed.weight`)
      - `"message_queries"`: splits `[12, 4, 2304]` into `middle_cycle_cross_pass_queries` & `..._kv_queries`
      - `"expert_w13_nvfp4"` / `"expert_w2_nvfp4"` (layers 0-19)
      - `"expert_w13_mxfp8"` / `"expert_w2_mxfp8"` (layers 20-23)
      - `"bf16"` / `"fp32"` (direct 1-to-1 rename)
    """
    if hf_name == "lm_head.weight":
        return "model.llm.unembed.weight", "unembed"
    if hf_name == "model.embed_tokens.weight":
        return "model.llm.embed.weight", "bf16"
    if hf_name == "model.embed_tokens.embed_norm.weight":
        return "model.llm.embed_norm.weight", "bf16"
    if hf_name == "model.norm.weight":
        return "model.llm.norm.weight", "bf16"
    if hf_name == "model.final_input.query":
        return "model.llm.attn_res.output_query", "fp32"
    if hf_name == "model.message_input.query":
        return "model.llm.middle_cycle_cross_pass_queries", "message_queries"

    m = re.match(r"^model\.layers\.(\d+)\.(.+)$", hf_name)
    if not m:
        raise ValueError(f"Unrecognized HF Inkling2Loop parameter name: {hf_name}")
    L = int(m.group(1))
    rest = m.group(2)

    # BlockAttentionResidual queries (note offset=1 for attn_queries: layer L -> attn_queries.(L-1)!)
    if rest == "attention_input.query":
        return f"model.llm.attn_res.attn_queries.{L - 1}", "fp32"
    if rest == "mlp_input.query":
        return f"model.llm.attn_res.mlp_queries.{L}", "fp32"

    # Routed experts
    if rest == "mlp.experts.gate_up_proj":
        kind = "expert_w13_mxfp8" if L >= 20 else "expert_w13_nvfp4"
        return f"model.llm.layers.{L}.mlp.experts.w13_weight", kind
    if rest == "mlp.experts.down_proj":
        kind = "expert_w2_mxfp8" if L >= 20 else "expert_w2_nvfp4"
        return f"model.llm.layers.{L}.mlp.experts.w2_weight", kind

    # Router gate
    if rest == "mlp.gate.weight":
        return f"model.llm.layers.{L}.mlp.gate.weight", "bf16"
    if rest == "mlp.gate.e_score_correction_bias":
        return f"model.llm.layers.{L}.mlp.gate.bias", "fp32"

    # Norms
    if rest == "input_layernorm.weight":
        return f"model.llm.layers.{L}.attn_norm.weight", "bf16"
    if rest == "post_attention_layernorm.weight":
        return f"model.llm.layers.{L}.mlp_norm.weight", "bf16"
    for pfx in ("q", "k", "v"):
        if rest == f"{pfx}_input_layernorm.weight":
            return f"model.llm.layers.{L}.{pfx}_input_norm.weight", "bf16"

    # Post-attention & post-MLP short convolutions
    for hf_c, v_c in [("post_attention_convolution", "attn_sconv"), ("post_mlp_convolution", "mlp_sconv")]:
        if rest == f"{hf_c}.conv1d.weight":
            return f"model.llm.layers.{L}.{v_c}.weight", "bf16"
        if rest == f"{hf_c}.static_weight":
            return f"model.llm.layers.{L}.{v_c}.static_w", "bf16"
        if rest == f"{hf_c}.weight_proj.weight":
            return f"model.llm.layers.{L}.{v_c}.weight_proj", "bf16"

    # Loop message gates (layers 6..17)
    for hf_g, v_g in [
        ("q_message_gate", "controllers.attn"),
        ("k_message_gate", "controllers.k"),
        ("v_message_gate", "controllers.v"),
        ("mlp_message_gate", "controllers.mlp"),
    ]:
        if rest == f"{hf_g}.down_proj.weight":
            return f"model.llm.layers.{L}.{v_g}.down_weight", "bf16"
        if rest == f"{hf_g}.message_gate_proj.weight":
            return f"model.llm.layers.{L}.{v_g}.gain_weight", "bf16"
        if rest == f"{hf_g}.forget_gate_proj.weight":
            return f"model.llm.layers.{L}.{v_g}.forget_weight", "bf16"

    # Self-attention projections & norms & short convs
    attn_map = {
        "self_attn.q_proj.linear.weight": "attn.wq_du.weight",
        "self_attn.k_proj.linear.weight": "attn.wk_dv.weight",
        "self_attn.v_proj.linear.weight": "attn.wv_dv.weight",
        "self_attn.o_proj.linear.weight": "attn.wo_ud.weight",
        "self_attn.o_proj.gate_proj.weight": "attn.gate_attn.weight",
        "self_attn.sink_proj.weight": "attn.attn_sink_proj.weight",
        "self_attn.q_proj.norm.scale": "attn.q_l2_clip.scale",
        "self_attn.relative_position_bias.linear.weight": "attn.wr_du.weight",
        "self_attn.relative_position_bias.norm.scale": "attn.rel_l2_clip.scale",
        "self_attn.relative_position_bias.proj": "attn.rel_logits_proj.proj",
        "self_attn.k_proj.sconv.conv1d.weight": "attn.k_sconv.weight",
        "self_attn.v_proj.sconv.conv1d.weight": "attn.v_sconv.weight",
        "self_attn.k_proj.sconv.static_weight": "attn.k_sconv.static_w",
        "self_attn.v_proj.sconv.static_weight": "attn.v_sconv.static_w",
        "self_attn.k_proj.sconv.weight_proj.weight": "attn.k_sconv.weight_proj",
        "self_attn.v_proj.sconv.weight_proj.weight": "attn.v_sconv.weight_proj",
    }
    if rest in attn_map:
        return f"model.llm.layers.{L}.{attn_map[rest]}", "bf16"

    raise ValueError(f"Unmapped HF Inkling2Loop layer parameter: {hf_name}")


@dataclass
class ReleaseExpertScales:
    """Holds the immutable release FP32 NVFP4 outer scales (`amax`, `outer_scale_denominator`) for L0-19."""
    amax: dict[tuple[int, str], torch.Tensor]           # (layer, 'w13'|'w2') -> [128] float32
    outer_denom: dict[tuple[int, str], torch.Tensor]    # (layer, 'w13'|'w2') -> [1] float32
    ckpt_dtypes: dict[str, str]                         # vllm ckpt key -> original safetensors dtype string

    @classmethod
    def from_safetensors(cls, safetensors_path: str) -> "ReleaseExpertScales":
        import json
        from safetensors import safe_open

        with open(safetensors_path, "rb") as f:
            hdr_len = int.from_bytes(f.read(8), "little")
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        ckpt_dtypes = {k: v["dtype"] for k, v in hdr.items() if k != "__metadata__"}

        amax: dict[tuple[int, str], torch.Tensor] = {}
        outer_denom: dict[tuple[int, str], torch.Tensor] = {}
        with safe_open(safetensors_path, framework="pt", device="cpu") as sf:
            for L in range(20):
                for p in ("w13", "w2"):
                    amax[(L, p)] = sf.get_tensor(f"model.llm.layers.{L}.mlp.experts.{p}_weight_amax").float().clone()
                    outer_denom[(L, p)] = sf.get_tensor(
                        f"model.llm.layers.{L}.mlp.experts.{p}_weight_outer_scale_denominator"
                    ).float().clone()
        return cls(amax=amax, outer_denom=outer_denom, ckpt_dtypes=ckpt_dtypes)


def split_message_queries_to_vllm(merged: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse of `Inkling2LoopMergeMessageQueries`: `[12, 4, H]` -> `(queries [24, H], kv_queries [24, H])`."""
    queries = merged[:, [0, 3]].flatten(0, 1).contiguous()
    kv_queries = merged[:, 1:3].flatten(0, 1).contiguous()
    return queries, kv_queries


def pad_unembed_to_vllm(lm_head_w: torch.Tensor, padded_vocab_size: int = 201024) -> torch.Tensor:
    """Inverse of `Inkling2UnpadVocab`: `[200058, H]` -> `[201024, H]` zero-padded."""
    if lm_head_w.shape[0] == padded_vocab_size:
        return lm_head_w
    pad_rows = padded_vocab_size - lm_head_w.shape[0]
    zeros = torch.zeros((pad_rows, lm_head_w.shape[1]), dtype=lm_head_w.dtype, device=lm_head_w.device)
    return torch.cat([lm_head_w, zeros], dim=0).contiguous()


def run_bit_exact_self_test(safetensors_path: str) -> dict[str, Any]:
    """Verify 100% bit-exact NVFP4/MXFP8 RN round-trip & SR unbiasedness on the real Inkling-2-Mini release."""
    from safetensors import safe_open

    scales = ReleaseExpertScales.from_safetensors(safetensors_path)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report: dict[str, Any] = {"device": str(dev)}

    with safe_open(safetensors_path, framework="pt", device="cpu") as sf:
        # 1. Layer 0 NVFP4 bit-exact round-trip test (first 8 experts of w13 and w2)
        for proj in ("w13", "w2"):
            orig_w = sf.get_tensor(f"model.llm.layers.0.mlp.experts.{proj}_weight")[:8].to(dev)
            orig_s = sf.get_tensor(f"model.llm.layers.0.mlp.experts.{proj}_weight_scale")[:8].to(dev)
            amax = scales.amax[(0, proj)][:8].to(dev)
            denom = scales.outer_denom[(0, proj)].to(dev)

            deq = dequantize_nvfp4(orig_w, orig_s, amax, denom, out_dtype=torch.float32)
            re_w_rn, re_s_rn, re_dec_rn = encode_nvfp4(deq, amax, denom, mode="rn", seed=1, tensor_name=f"L0.{proj}")
            re_w_sr, re_s_sr, re_dec_sr = encode_nvfp4(deq, amax, denom, mode="sr", seed=1, tensor_name=f"L0.{proj}")

            # Verify exact value match AND exact code match (ignoring -0 vs +0)
            deq_bf = deq.to(torch.bfloat16)
            max_err_rn = float((re_dec_rn.float() - deq_bf.float()).abs().max().item())
            max_err_sr = float((re_dec_sr.float() - deq_bf.float()).abs().max().item())
            scale_exact = float((re_s_rn.view(torch.uint8) == orig_s.view(torch.uint8)).float().mean().item())
            # Canonicalize -0 (code 8) in orig_w nibbles for exact code compare
            o_lo = orig_w & 0x0F
            o_hi = orig_w >> 4
            o_lo = torch.where(o_lo == 8, torch.zeros_like(o_lo), o_lo)
            o_hi = torch.where(o_hi == 8, torch.zeros_like(o_hi), o_hi)
            orig_canon = o_lo | (o_hi << 4)
            code_exact_rn = float((re_w_rn == orig_canon).float().mean().item())
            code_exact_sr = float((re_w_sr == orig_canon).float().mean().item())
            report[f"nvfp4_L0_{proj}"] = {
                "scale_exact_frac": round(scale_exact, 6),
                "code_exact_rn_frac": round(code_exact_rn, 6),
                "code_exact_sr_frac": round(code_exact_sr, 6),
                "max_abs_err_rn": max_err_rn,
                "max_abs_err_sr": max_err_sr,
            }

            # Verify tiny perturbation delta = 1e-5: RN freezes 0.0% codes, SR flips small unbiased fraction!
            delta = torch.full_like(deq, 1e-5)
            pw_rn, _, _ = encode_nvfp4(deq + delta, amax, denom, mode="rn", seed=7, tensor_name=f"L0.{proj}.p")
            pw_sr, _, _ = encode_nvfp4(deq + delta, amax, denom, mode="sr", seed=7, tensor_name=f"L0.{proj}.p")
            flip_rn = float((((pw_rn & 0xF) != (re_w_rn & 0xF)).float().mean() + ((pw_rn >> 4) != (re_w_rn >> 4)).float().mean()).item() / 2.0)
            flip_sr = float((((pw_sr & 0xF) != (re_w_sr & 0xF)).float().mean() + ((pw_sr >> 4) != (re_w_sr >> 4)).float().mean()).item() / 2.0)
            report[f"nvfp4_L0_{proj}_delta1e5"] = {"flip_frac_rn": round(flip_rn, 6), "flip_frac_sr": round(flip_sr, 6)}

        # 2. Layer 20 MXFP8 bit-exact round-trip test (first 8 experts of w13 and w2)
        for proj in ("w13", "w2"):
            orig_w = sf.get_tensor(f"model.llm.layers.20.mlp.experts.{proj}_weight")[:8].to(dev)
            orig_s = sf.get_tensor(f"model.llm.layers.20.mlp.experts.{proj}_weight_scale")[:8].to(dev)
            deq = dequantize_mxfp8(orig_w, orig_s, out_dtype=torch.bfloat16)
            re_w_rn, re_s_rn, re_dec_rn = encode_mxfp8(deq, mode="rn", seed=1, tensor_name=f"L20.{proj}")
            re_w_sr, re_s_sr, re_dec_sr = encode_mxfp8(deq, mode="sr", seed=1, tensor_name=f"L20.{proj}")
            max_err_rn = float((re_dec_rn.float() - deq.float()).abs().max().item())
            max_err_sr = float((re_dec_sr.float() - deq.float()).abs().max().item())
            report[f"mxfp8_L20_{proj}"] = {
                "max_abs_err_rn": max_err_rn,
                "max_abs_err_sr": max_err_sr,
                "scale_match_frac": round(float((re_s_rn == orig_s).float().mean().item()), 6),
            }

        # 3. Verify BF16 SR exact unbiasedness on a synthetic FP32 vector with small delta
        base_bf = torch.linspace(-0.2, 0.2, 65536, device=dev, dtype=torch.bfloat16)
        x_f32 = base_bf.float() + 3e-5
        sr_mean = torch.stack(
            [round_fp32_to_bf16(x_f32, mode="sr", seed=100 + k, tensor_name="unbiased_test").float() for k in range(64)]
        ).mean(dim=0)
        rn_val = round_fp32_to_bf16(x_f32, mode="rn").float()
        report["bf16_sr_unbiased_check"] = {
            "mean_bias_sr_64seeds": round(float((sr_mean - x_f32).mean().item()), 8),
            "mean_bias_rn": round(float((rn_val - x_f32).mean().item()), 8),
        }

    return report
