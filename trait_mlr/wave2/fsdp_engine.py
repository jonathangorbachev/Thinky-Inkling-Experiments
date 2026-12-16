"""Shared FSDP2 + FP32-Master + Two-Stage Fixed-Threshold SR Engine for Inkling-2-Mini (26.4B MoE).

Memory budget per B200 GPU (178.4 GB):
  - FSDP2 sharded BF16 served weights (`p._local_tensor`): ~17.3 GB (3 GPUs) / ~13.0 GB (4 GPUs)
  - FSDP2 sharded BF16/FP32 gradients:                     ~17.3 GB (3 GPUs) / ~13.0 GB (4 GPUs)
  - Exact FP32 master local shards (`master_shards`):      ~34.5 GB (3 GPUs) / ~25.9 GB (4 GPUs)
  - Exact FP32 AdamW `m, v` states:                        ~69.1 GB (3 GPUs) / ~51.8 GB (4 GPUs)
  - Total steady-state: ~138 GB / 178 GB (3 GPUs) or ~104 GB / 178 GB (4 GPUs) -> 40-74 GB FREE!

Implements arXiv:2612.18291 Figure 1 & Appendix A-B verbatim:
  1. Instantiates `Inkling2LoopForCausalLM` on `meta` device -> `fully_shard` per layer ->
     allocates local shards directly from cached `model-00001-of-00001.safetensors` (< 4 GB CPU RAM!).
  2. Initializes FP32 master weights on exact FP32 release grid points (`dequantize_nvfp4(..., float32)`
     for L0-19 experts, `dequantize_mxfp8(..., float32)` for L20-23 experts, `.float()` for BF16/FP32).
  3. Freezes all MoE router weights & biases (`.mlp.gate.*`).
  4. Forward/backward run natively on the decoded BF16 served weights `w_served` with gradient checkpointing.
  5. Straight-through estimator (STE): copies `p.grad` -> `master.grad`, clips global L2 grad norm across
     FSDP ranks, steps FP32 AdamW (`lr=1e-6`, `beta=(0.9, 0.98)`, `wd=0.1`).
  6. Syncs `master_fp32` -> two-stage SR (or RN) -> updates local `w_served` (`bf16`) AND optionally
     streams encoded NVFP4/MXFP8/BF16 release tensors to GPU 3 vLLM over NVLink NCCL OR saves a
     complete stock-vLLM-loadable release checkpoint (`final_fp4_sr/` and `final_fp4_rn/`).
"""
from __future__ import annotations

import glob
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from safetensors import safe_open

from trait_mlr.wave2.nccl_sync import (
    PACKED_BUFFER_SIZE_BYTES,
    VllmNcclWeightSyncer,
    compute_packed_layout,
    save_release_checkpoint,
)
from trait_mlr.wave2.quant_sr import (
    ReleaseExpertScales,
    dequantize_mxfp8,
    dequantize_nvfp4,
    encode_mxfp8,
    encode_nvfp4,
    hf_param_name_to_vllm_spec,
    interleave_w13_forward,
    interleave_w13_inverse,
    pad_unembed_to_vllm,
    round_fp32_to_bf16,
    split_message_queries_to_vllm,
)
from trait_mlr.wave2.routing_replay import RoutingReplayManager, freeze_moe_routers


def find_inkling_release_snapshot() -> Path:
    cands = sorted(
        glob.glob(
            "/root/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/*/model-00001-of-00001.safetensors"
        )
    )
    if not cands:
        from huggingface_hub import snapshot_download
        snap = Path(snapshot_download("thinkingmachines/Inkling-2-Mini"))
        return snap
    return Path(cands[-1]).parent


def _get_local_tensor_and_offset(p: torch.nn.Parameter) -> tuple[torch.Tensor, tuple[int, ...], tuple[int, ...]]:
    """Return `(local_tensor, local_shape, global_offset)` for an FSDP2 DTensor or plain Parameter."""
    if hasattr(p, "to_local"):
        from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

        local_t = p.to_local()
        local_shape, global_offset = compute_local_shape_and_global_offset(
            p.shape, p.device_mesh, p.placements
        )
        return local_t, tuple(int(x) for x in local_shape), tuple(int(x) for x in global_offset)
    return p.data, tuple(int(x) for x in p.shape), tuple(0 for _ in p.shape)


def _gather_full_tensor_dim0(
    local_t: torch.Tensor,
    full_dim0: int,
    world_size: int,
    rank: int,
    group: dist.ProcessGroup | None = None,
) -> torch.Tensor | None:
    """Gather dim-0 sharded tensors (handling uneven splits like 128 across 3 ranks & fp8!) onto Rank 0."""
    local_c = local_t.contiguous()
    if world_size == 1:
        return local_c
    # Transport float8_e4m3fn as raw uint8 bytes so ProcessGroupNCCL never rejects fp8 dtype!
    if local_c.dtype == torch.float8_e4m3fn:
        gathered_u8 = _gather_full_tensor_dim0(local_c.view(torch.uint8), full_dim0, world_size, rank, group)
        return None if gathered_u8 is None else gathered_u8.view(torch.float8_e4m3fn)
    # Determine max dim0 across ranks for uniform all_gather buffer
    local_d0 = local_c.shape[0]
    d0_tensor = torch.tensor([local_d0], dtype=torch.int64, device=local_c.device)
    d0_list = [torch.zeros_like(d0_tensor) for _ in range(world_size)]
    dist.all_gather(d0_list, d0_tensor, group=group)
    sizes = [int(x.item()) for x in d0_list]
    max_d0 = max(sizes)

    if local_d0 < max_d0:
        pad_shape = (max_d0 - local_d0, *local_c.shape[1:])
        padded = torch.cat([local_c, torch.zeros(pad_shape, dtype=local_c.dtype, device=local_c.device)], dim=0)
    else:
        padded = local_c

    # Gather only onto rank 0 to save VRAM on other ranks!
    if rank == 0:
        gather_list = [torch.empty_like(padded) for _ in range(world_size)]
        dist.gather(padded, gather_list=gather_list, dst=0, group=group)
        parts = [g[:sz] for g, sz in zip(gather_list, sizes)]
        full = torch.cat(parts, dim=0)
        assert full.shape[0] == full_dim0, f"Gathered dim0 {full.shape[0]} != expected {full_dim0}"
        return full.contiguous()
    else:
        dist.gather(padded, gather_list=None, dst=0, group=group)
        return None


@dataclass
class ShardedMasterEntry:
    hf_name: str
    vllm_name: str
    kind: str                       # bf16 | fp32 | unembed | message_queries | expert_w13_nvfp4 | expert_w2_nvfp4 | expert_w13_mxfp8 | expert_w2_mxfp8
    layer_idx: int | None
    param: torch.nn.Parameter       # FSDP2 DTensor holding served weights (bf16 or fp32)
    master_fp32: torch.Tensor       # Exact local FP32 master weight tensor (trainable leaf for AdamW)
    global_shape: tuple[int, ...]
    global_offset: tuple[int, ...]
    is_sharded_dim0: bool
    trainable: bool
    init_codes: torch.Tensor | None = None  # Step-0 packed NVFP4 u8 / MXFP8 e4m3 / BF16 u16 on CPU for flip-rate audit


class InklingFSDP2Engine:
    """Complete FSDP2 + FP32-master + Two-Stage Fixed-Threshold SR training & sync engine."""

    def __init__(
        self,
        snapshot_dir: Path,
        rank: int,
        world_size: int,
        local_rank: int,
        lr: float = 1e-6,
        betas: tuple[float, float] = (0.9, 0.98),
        weight_decay: float = 0.1,
        sr_seed: int = 1,
        rounding_mode: str = "sr",
        grad_checkpointing: bool = True,
    ) -> None:
        self.snapshot_dir = snapshot_dir
        self.safetensors_path = str(snapshot_dir / "model-00001-of-00001.safetensors")
        self.rank = rank
        self.world_size = world_size
        self.local_rank = local_rank
        self.device = torch.device(f"cuda:{local_rank}")
        self.sr_seed = sr_seed
        self.rounding_mode = rounding_mode

        torch.cuda.set_device(self.device)
        t0 = time.time()

        # 1. Load release NVFP4 outer scales & checkpoint dtypes (tiny, < 20 KB)
        self.scales = ReleaseExpertScales.from_safetensors(self.safetensors_path)

        # 2. Instantiate Inkling2LoopForCausalLM on META device (0 bytes RAM!)
        from transformers import AutoConfig, AutoProcessor, Inkling2LoopForCausalLM

        self.processor = AutoProcessor.from_pretrained(str(snapshot_dir), trust_remote_code=True)
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        full_cfg = AutoConfig.from_pretrained(str(snapshot_dir), trust_remote_code=True)
        text_cfg = getattr(full_cfg, "text_config", full_cfg)

        with torch.device("meta"):
            self.model = Inkling2LoopForCausalLM(text_cfg)

        # Match Inkling2LoopPreTrainedModel._keep_in_fp32_modules_strict exactly so forward has zero dtype mismatch
        fp32_strict_pats = (
            "e_score_correction_bias",
            "mlp.gate.weight",
            "post_attention_convolution",
            "post_mlp_convolution",
            "sconv.conv1d",
            "attention_input",
            "mlp_input",
            "final_input",
            "message_input",
            "message_gate_proj",
            "forget_gate_proj",
        )
        for name, p in self.model.named_parameters():
            v_name, kind = hf_param_name_to_vllm_spec(name)
            orig_dt = self.scales.ckpt_dtypes.get(v_name, "BF16")
            if orig_dt == "F32" or kind in ("fp32", "message_queries") or any(pat in name for pat in fp32_strict_pats):
                p.data = p.data.to(torch.float32)
            else:
                p.data = p.data.to(torch.bfloat16)

        if grad_checkpointing:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        # Freeze MoE routers before FSDP sharding (arXiv:2612.18291 Appendix B)
        n_frozen = freeze_moe_routers(self.model)

        # 3. Apply FSDP2 (`fully_shard`) over ALL uniform bfloat16 params (26.05B = 99.92% of model),
        # keeping the tiny 257 native float32 params (88.3 MB: routers, conv1d, norms, message gates)
        # replicated via `ignored_params` so FSDP2's uniform-dtype invariant is strictly satisfied!
        if world_size > 1:
            from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

            fp32_params = {p for p in self.model.parameters() if p.dtype == torch.float32}
            mp_policy = MixedPrecisionPolicy(
                param_dtype=None,
                reduce_dtype=torch.float32,
                cast_forward_inputs=False,
            )
            for layer in self.model.model.layers:
                layer_fp32 = {p for p in layer.parameters() if p in fp32_params}
                fully_shard(layer, mp_policy=mp_policy, ignored_params=layer_fp32)
            root_fp32 = {p for p in self.model.parameters() if p in fp32_params}
            fully_shard(self.model, mp_policy=mp_policy, ignored_params=root_fp32)

        # Allocate empty local GPU shards on this rank
        self.model.to_empty(device=self.device)
        # Re-initialize non-persistent buffers if any (e.g., e_score_correction_bias is a buffer!)
        self._load_release_weights_and_init_masters()

        # 4. Install gradient-checkpoint-safe Rollout Routing Replay (R3) manager
        self.r3 = RoutingReplayManager(self.model)

        # 5. Create FP32 AdamW over trainable local FP32 master tensors ONLY
        trainable_masters = [e.master_fp32 for e in self.entries if e.trainable]
        self.optimizer = torch.optim.AdamW(
            trainable_masters,
            lr=lr,
            betas=betas,
            weight_decay=weight_decay,
            fused=True,
        )

        alloc_gb = torch.cuda.memory_allocated(self.device) / (1024**3)
        if rank == 0:
            n_tot = sum(e.master_fp32.numel() for e in self.entries) * world_size
            print(
                f"[FSDP2] Ready on {world_size}x B200 in {time.time()-t0:.1f}s | "
                f"frozen_router_params={n_frozen} | ~{n_tot/1e9:.2f}B params | "
                f"rank0_alloc={alloc_gb:.1f} GB",
                flush=True,
            )

    @torch.no_grad()
    def _load_release_weights_and_init_masters(self) -> None:
        """Load each rank's exact local shard directly from cached safetensors into FP32 masters & BF16 served weights."""
        self.entries: list[ShardedMasterEntry] = []
        self._static_vllm_tensors: list[tuple[str, torch.Tensor]] = []
        with safe_open(self.safetensors_path, framework="pt", device="cpu") as sf:
            # First load non-parameter buffers (`mlp.gate.e_score_correction_bias`)
            for bname, buf in self.model.named_buffers():
                if bname.endswith("mlp.gate.e_score_correction_bias"):
                    m = re.match(r"^model\.layers\.(\d+)\.", bname)
                    assert m is not None
                    L = int(m.group(1))
                    t_bias = sf.get_tensor(f"model.llm.layers.{L}.mlp.gate.bias").to(device=self.device, dtype=buf.dtype)
                    buf.copy_(t_bias)

            # On Rank 0, cache the 128 immutable LLM tensors (~28 MB CPU total: frozen routers + NVFP4 outer scales)
            # so vLLM `load_planned` + `finish_direct_reload()` receives all 822 `model.llm.*` keys cleanly!
            if self.rank == 0:
                for k in sorted(sf.keys()):
                    if not k.startswith("model.llm."):
                        continue
                    if (
                        ".mlp.gate.weight" in k
                        or ".mlp.gate.bias" in k
                        or k.endswith("_weight_amax")
                        or k.endswith("_weight_outer_scale_denominator")
                    ):
                        self._static_vllm_tensors.append((k, sf.get_tensor(k).contiguous()))

            # Now load every parameter shard cleanly
            for hf_name, p in self.model.named_parameters():
                vllm_name, kind = hf_param_name_to_vllm_spec(hf_name)
                local_t, local_shape, global_offset = _get_local_tensor_and_offset(p)
                global_shape = tuple(int(x) for x in p.shape)
                is_sharded_dim0 = hasattr(p, "to_local")

                m_layer = re.match(r"^model\.layers\.(\d+)\.", hf_name)
                layer_idx = int(m_layer.group(1)) if m_layer else None
                e0 = global_offset[0]
                e1 = e0 + local_shape[0]

                if kind in ("expert_w13_nvfp4", "expert_w2_nvfp4"):
                    assert layer_idx is not None
                    proj = "w13" if kind == "expert_w13_nvfp4" else "w2"
                    w_u8 = sf.get_tensor(f"model.llm.layers.{layer_idx}.mlp.experts.{proj}_weight")[e0:e1].to(self.device)
                    s_fp8 = sf.get_tensor(f"model.llm.layers.{layer_idx}.mlp.experts.{proj}_weight_scale")[e0:e1].to(self.device)
                    amax = self.scales.amax[(layer_idx, proj)][e0:e1].to(self.device)
                    denom = self.scales.outer_denom[(layer_idx, proj)].to(self.device)
                    # Exact FP32 release master (0.000% spurious flips at step 0!)
                    deq_fp32 = dequantize_nvfp4(w_u8, s_fp8, amax, denom, out_dtype=torch.float32)
                    if proj == "w13":
                        deq_fp32 = interleave_w13_forward(deq_fp32)
                    master = deq_fp32.contiguous().detach()
                    local_t.copy_(master.to(local_t.dtype))
                    # Canonicalize -0 nibbles for exact flip tracking
                    o_lo = w_u8 & 0x0F
                    o_hi = w_u8 >> 4
                    o_lo = torch.where(o_lo == 8, torch.zeros_like(o_lo), o_lo)
                    o_hi = torch.where(o_hi == 8, torch.zeros_like(o_hi), o_hi)
                    init_codes = (o_lo | (o_hi << 4)).cpu()
                    del w_u8, s_fp8

                elif kind in ("expert_w13_mxfp8", "expert_w2_mxfp8"):
                    assert layer_idx is not None
                    proj = "w13" if kind == "expert_w13_mxfp8" else "w2"
                    w_fp8 = sf.get_tensor(f"model.llm.layers.{layer_idx}.mlp.experts.{proj}_weight")[e0:e1].to(self.device)
                    s_u8 = sf.get_tensor(f"model.llm.layers.{layer_idx}.mlp.experts.{proj}_weight_scale")[e0:e1].to(self.device)
                    deq_fp32 = dequantize_mxfp8(w_fp8, s_u8, out_dtype=torch.float32)
                    if proj == "w13":
                        deq_fp32 = interleave_w13_forward(deq_fp32)
                    master = deq_fp32.contiguous().detach()
                    local_t.copy_(master.to(local_t.dtype))
                    init_codes = w_fp8.view(torch.uint8).cpu()
                    del w_fp8, s_u8

                elif kind == "message_queries":
                    q1 = sf.get_tensor("model.llm.middle_cycle_cross_pass_queries").float().unflatten(0, (-1, 2))
                    q2 = sf.get_tensor("model.llm.middle_cycle_cross_pass_kv_queries").float().unflatten(0, (-1, 2))
                    merged = torch.cat([q1[:, :1], q2, q1[:, 1:]], dim=1)  # [12, 4, 2304]
                    master = merged[e0:e1].to(self.device).contiguous().detach()
                    local_t.copy_(master.to(local_t.dtype))
                    init_codes = None

                elif kind == "unembed":
                    full_u = sf.get_tensor("model.llm.unembed.weight")[: global_shape[0]]  # unpad 201024 -> 200058
                    sl = full_u[e0:e1].to(self.device)
                    master = sl.float().contiguous().detach()
                    local_t.copy_(master.to(local_t.dtype))
                    init_codes = None

                else:
                    raw = sf.get_tensor(vllm_name)
                    if is_sharded_dim0:
                        sl = raw[e0:e1].to(self.device)
                    else:
                        sl = raw.to(self.device)
                    master = sl.float().contiguous().detach()
                    local_t.copy_(master.to(local_t.dtype))
                    init_codes = local_t.view(torch.uint16).cpu().clone() if (local_t.dtype == torch.bfloat16 and p.requires_grad) else None

                master.requires_grad_(p.requires_grad)
                self.entries.append(
                    ShardedMasterEntry(
                        hf_name=hf_name,
                        vllm_name=vllm_name,
                        kind=kind,
                        layer_idx=layer_idx,
                        param=p,
                        master_fp32=master,
                        global_shape=global_shape,
                        global_offset=global_offset,
                        is_sharded_dim0=is_sharded_dim0,
                        trainable=bool(p.requires_grad),
                        init_codes=init_codes,
                    )
                )

    def build_vllm_metadata(self) -> list[tuple[str, str, list[int]]]:
        """Exact list of ALL 822 `model.llm.*` `(vllm_ckpt_name, dtype_name, shape)` sent during every weight sync."""
        meta: list[tuple[str, str, list[int]]] = []
        for e in self.entries:
            if not e.trainable:
                continue  # frozen routers are included via _static_vllm_tensors below
            if e.kind in ("expert_w13_nvfp4", "expert_w2_nvfp4"):
                E, R, C = e.global_shape
                meta.append((e.vllm_name, "uint8", [E, R, C // 2]))
                meta.append((f"{e.vllm_name}_scale", "float8_e4m3fn", [E, R, C // 16]))
            elif e.kind in ("expert_w13_mxfp8", "expert_w2_mxfp8"):
                E, R, C = e.global_shape
                meta.append((e.vllm_name, "float8_e4m3fn", [E, R, C]))
                meta.append((f"{e.vllm_name}_scale", "uint8", [E, R, C // 32]))
            elif e.kind == "message_queries":
                meta.append(("model.llm.middle_cycle_cross_pass_queries", "float32", [24, e.global_shape[-1]]))
                meta.append(("model.llm.middle_cycle_cross_pass_kv_queries", "float32", [24, e.global_shape[-1]]))
            elif e.kind == "unembed":
                meta.append(("model.llm.unembed.weight", "bfloat16", [201024, e.global_shape[1]]))
            else:
                orig_dt = self.scales.ckpt_dtypes.get(e.vllm_name, "BF16")
                dt_name = "float32" if orig_dt == "F32" else "bfloat16"
                meta.append((e.vllm_name, dt_name, list(e.global_shape)))
        for k, t in self._static_vllm_tensors:
            dt_name = str(t.dtype).removeprefix("torch.")
            meta.append((k, dt_name, list(t.shape)))
        assert len(meta) == 822, f"Expected 822 model.llm.* vLLM metadata tensors, got {len(meta)}"
        return meta

    def zero_grad(self) -> None:
        self.model.zero_grad(set_to_none=True)
        self.optimizer.zero_grad(set_to_none=True)

    @torch.no_grad()
    def ste_optimizer_step(self, max_grad_norm: float = 1.0) -> float:
        """Straight-Through Estimator step: copy served gradients -> FP32 masters, global clip, AdamW step."""
        # 1. Copy local served gradients to FP32 master grads & compute exact global L2 grad norm across FSDP ranks.
        #    - For FSDP2-sharded bf16 params (`is_sharded_dim0=True`), FSDP2 already reduced grads via AVG.
        #    - For replicated `ignored_params` fp32 params (`is_sharded_dim0=False`), reduce via all_reduce(AVG)
        #      so they match the exact same global gradient scaling!
        local_sq_norm = torch.zeros(1, dtype=torch.float64, device=self.device)
        for e in self.entries:
            if not e.trainable:
                continue
            g = e.param.grad
            if not e.is_sharded_dim0:
                if g is None:
                    g_fp32 = torch.zeros_like(e.master_fp32)
                else:
                    g_fp32 = g.float().clone()
                if self.world_size > 1:
                    dist.all_reduce(g_fp32, op=dist.ReduceOp.AVG)
                e.master_fp32.grad = g_fp32
                if self.rank == 0:
                    local_sq_norm += g_fp32.double().pow(2).sum()
            else:
                if g is None:
                    continue
                local_g = g.to_local() if hasattr(g, "to_local") else g
                g_fp32 = local_g.float()
                e.master_fp32.grad = g_fp32
                local_sq_norm += g_fp32.double().pow(2).sum()

        if self.world_size > 1:
            dist.all_reduce(local_sq_norm, op=dist.ReduceOp.SUM)
        total_norm = float(math.sqrt(max(0.0, float(local_sq_norm.item()))))

        if max_grad_norm > 0 and total_norm > max_grad_norm and math.isfinite(total_norm):
            clip_coef = max_grad_norm / (total_norm + 1e-6)
            for e in self.entries:
                if e.trainable and e.master_fp32.grad is not None:
                    e.master_fp32.grad.mul_(clip_coef)

        if math.isfinite(total_norm):
            self.optimizer.step()
        self.zero_grad()
        return total_norm

    @torch.no_grad()
    def round_and_sync(
        self,
        mode: str | None = None,
        syncer: VllmNcclWeightSyncer | None = None,
        gather_to_rank0: bool = False,
        collect_for_save: bool = False,
        weight_version: str | None = None,
        update_trainer_weights: bool = True,
    ) -> tuple[dict[str, float], dict[str, torch.Tensor] | None]:
        """Round FP32 masters -> served weights (SR or RN), update trainer BF16 shards, optionally sync to vLLM or collect for export."""
        t0 = time.time()
        rmode = mode or self.rounding_mode
        do_gather = bool(gather_to_rank0 or collect_for_save or (syncer is not None))
        saved_dict: dict[str, torch.Tensor] | None = {} if (collect_for_save and self.rank == 0) else None

        nvfp4_flipped = 0
        nvfp4_total = 0
        mxfp8_flipped = 0
        mxfp8_total = 0
        bf16_flipped = 0
        bf16_total = 0

        packed_buf: torch.Tensor | None = None
        packed_meta: list[tuple[str, str, list[int]]] = []
        packed_layout: list[tuple[int, int]] = []
        pack_idx = 0

        if syncer is not None and self.rank == 0:
            torch.cuda.empty_cache()
            packed_meta = self.build_vllm_metadata()
            packed_layout, total_packed_bytes = compute_packed_layout(packed_meta)
            assert total_packed_bytes <= PACKED_BUFFER_SIZE_BYTES, (
                f"Packed payload {total_packed_bytes} exceeds single-chunk buffer {PACKED_BUFFER_SIZE_BYTES}"
            )
            packed_buf = torch.empty(total_packed_bytes, dtype=torch.uint8, device=self.device)
            syncer.pause()
            syncer.start_update()

        def _pack_tensor(name: str, tensor: torch.Tensor) -> None:
            nonlocal pack_idx
            if packed_buf is None:
                return
            exp_name, exp_dt, exp_shape = packed_meta[pack_idx]
            got_dt = str(tensor.dtype).removeprefix("torch.")
            assert name == exp_name and got_dt == exp_dt and list(tensor.shape) == exp_shape, (
                f"Pack mismatch at #{pack_idx}: got ({name}, {got_dt}, {list(tensor.shape)}) "
                f"vs expected ({exp_name}, {exp_dt}, {exp_shape})"
            )
            off, nbytes = packed_layout[pack_idx]
            t_det = tensor.detach()
            if t_det.element_size() == 1:
                t_det = t_det.view(torch.uint8)
            raw = t_det.contiguous().view(-1).view(torch.uint8)
            assert raw.numel() == nbytes
            packed_buf[off : off + nbytes].copy_(raw)
            pack_idx += 1

        for e in self.entries:
            if not e.trainable:
                continue
            local_t, local_shape, global_offset = _get_local_tensor_and_offset(e.param)
            e0 = global_offset[0]
            e1 = e0 + local_shape[0]
            flat_offset = e0 * (math.prod(e.global_shape[1:]) if len(e.global_shape) > 1 else 1)

            if e.kind in ("expert_w13_nvfp4", "expert_w2_nvfp4"):
                assert e.layer_idx is not None
                proj = "w13" if e.kind == "expert_w13_nvfp4" else "w2"
                src_fp32 = interleave_w13_inverse(e.master_fp32) if proj == "w13" else e.master_fp32
                amax = self.scales.amax[(e.layer_idx, proj)][e0:e1].to(self.device)
                denom = self.scales.outer_denom[(e.layer_idx, proj)].to(self.device)
                packed_u8, scale_fp8, dec_bf16 = encode_nvfp4(
                    src_fp32,
                    amax,
                    denom,
                    mode=rmode,
                    seed=self.sr_seed,
                    tensor_name=e.vllm_name,
                    expert_offset=e0,
                )
                if update_trainer_weights:
                    served = interleave_w13_forward(dec_bf16) if proj == "w13" else dec_bf16
                    local_t.copy_(served)
                if e.init_codes is not None:
                    ic = e.init_codes.to(self.device)
                    nvfp4_flipped += int((((packed_u8 & 0xF) != (ic & 0xF)).sum() + ((packed_u8 >> 4) != (ic >> 4)).sum()).item())
                    nvfp4_total += packed_u8.numel() * 2
                    del ic

                if do_gather:
                    full_w = _gather_full_tensor_dim0(packed_u8, e.global_shape[0], self.world_size, self.rank)
                    full_s = _gather_full_tensor_dim0(scale_fp8, e.global_shape[0], self.world_size, self.rank)
                    if self.rank == 0 and full_w is not None and full_s is not None:
                        if saved_dict is not None:
                            saved_dict[e.vllm_name] = full_w.cpu()
                            saved_dict[f"{e.vllm_name}_scale"] = full_s.cpu()
                        if syncer is not None:
                            _pack_tensor(e.vllm_name, full_w)
                            _pack_tensor(f"{e.vllm_name}_scale", full_s)
                    del full_w, full_s
                del packed_u8, scale_fp8, dec_bf16

            elif e.kind in ("expert_w13_mxfp8", "expert_w2_mxfp8"):
                proj = "w13" if e.kind == "expert_w13_mxfp8" else "w2"
                src_fp32 = interleave_w13_inverse(e.master_fp32) if proj == "w13" else e.master_fp32
                w_fp8, s_u8, dec_bf16 = encode_mxfp8(
                    src_fp32,
                    mode=rmode,
                    seed=self.sr_seed,
                    tensor_name=e.vllm_name,
                    expert_offset=e0,
                )
                if update_trainer_weights:
                    served = interleave_w13_forward(dec_bf16) if proj == "w13" else dec_bf16
                    local_t.copy_(served)
                if e.init_codes is not None:
                    ic = e.init_codes.to(self.device)
                    mxfp8_flipped += int((w_fp8.view(torch.uint8) != ic).sum().item())
                    mxfp8_total += w_fp8.numel()
                    del ic

                if do_gather:
                    full_w = _gather_full_tensor_dim0(w_fp8, e.global_shape[0], self.world_size, self.rank)
                    full_s = _gather_full_tensor_dim0(s_u8, e.global_shape[0], self.world_size, self.rank)
                    if self.rank == 0 and full_w is not None and full_s is not None:
                        if saved_dict is not None:
                            saved_dict[e.vllm_name] = full_w.cpu()
                            saved_dict[f"{e.vllm_name}_scale"] = full_s.cpu()
                        if syncer is not None:
                            _pack_tensor(e.vllm_name, full_w)
                            _pack_tensor(f"{e.vllm_name}_scale", full_s)
                    del full_w, full_s
                del w_fp8, s_u8, dec_bf16

            elif e.kind == "message_queries":
                if update_trainer_weights:
                    local_t.copy_(e.master_fp32.to(local_t.dtype))
                if do_gather:
                    full_m = (
                        _gather_full_tensor_dim0(e.master_fp32, e.global_shape[0], self.world_size, self.rank)
                        if e.is_sharded_dim0
                        else (e.master_fp32 if self.rank == 0 else None)
                    )
                    if self.rank == 0 and full_m is not None:
                        q_t, kv_t = split_message_queries_to_vllm(full_m.float())
                        if saved_dict is not None:
                            saved_dict["model.llm.middle_cycle_cross_pass_queries"] = q_t.cpu()
                            saved_dict["model.llm.middle_cycle_cross_pass_kv_queries"] = kv_t.cpu()
                        if syncer is not None:
                            _pack_tensor("model.llm.middle_cycle_cross_pass_queries", q_t)
                            _pack_tensor("model.llm.middle_cycle_cross_pass_kv_queries", kv_t)
                        del q_t, kv_t
                    del full_m

            elif e.kind == "unembed":
                w_bf16 = round_fp32_to_bf16(e.master_fp32, mode=rmode, seed=self.sr_seed, tensor_name=e.vllm_name, offset=flat_offset)
                if update_trainer_weights:
                    local_t.copy_(w_bf16)
                if do_gather:
                    full_u = (
                        _gather_full_tensor_dim0(w_bf16, e.global_shape[0], self.world_size, self.rank)
                        if e.is_sharded_dim0
                        else (w_bf16 if self.rank == 0 else None)
                    )
                    if self.rank == 0 and full_u is not None:
                        padded_u = pad_unembed_to_vllm(full_u, 201024)
                        if saved_dict is not None:
                            saved_dict["model.llm.unembed.weight"] = padded_u.cpu()
                        if syncer is not None:
                            _pack_tensor("model.llm.unembed.weight", padded_u)
                        del padded_u
                    del full_u

            else:
                orig_dt = self.scales.ckpt_dtypes.get(e.vllm_name, "BF16")
                if orig_dt == "F32":
                    out_t = e.master_fp32
                    if update_trainer_weights:
                        local_t.copy_(out_t.to(local_t.dtype))
                else:
                    out_t = round_fp32_to_bf16(
                        e.master_fp32, mode=rmode, seed=self.sr_seed, tensor_name=e.vllm_name, offset=flat_offset
                    )
                    if update_trainer_weights:
                        local_t.copy_(out_t.to(local_t.dtype))
                    if e.init_codes is not None and (e.is_sharded_dim0 or self.rank == 0):
                        ic = e.init_codes.to(self.device)
                        bf16_flipped += int((out_t.view(torch.uint16) != ic).sum().item())
                        bf16_total += out_t.numel()
                        del ic

                if do_gather:
                    full_t = (
                        _gather_full_tensor_dim0(out_t, e.global_shape[0], self.world_size, self.rank)
                        if e.is_sharded_dim0
                        else (out_t if self.rank == 0 else None)
                    )
                    if self.rank == 0 and full_t is not None:
                        if saved_dict is not None:
                            saved_dict[e.vllm_name] = full_t.cpu()
                        if syncer is not None:
                            _pack_tensor(e.vllm_name, full_t)
                    del full_t

        if syncer is not None and self.rank == 0 and packed_buf is not None:
            for k, t_cpu in self._static_vllm_tensors:
                t_gpu = t_cpu.to(self.device)
                _pack_tensor(k, t_gpu)
                del t_gpu
            assert pack_idx == len(packed_meta), f"Packed {pack_idx} != expected {len(packed_meta)}"
            syncer.send_packed_buffer(
                names=[m[0] for m in packed_meta],
                dtype_names=[m[1] for m in packed_meta],
                shapes=[m[2] for m in packed_meta],
                packed_buf=packed_buf,
            )
            del packed_buf
            torch.cuda.empty_cache()
            syncer.finish_update(weight_version=weight_version)
            syncer.resume()

        # Reduce flip stats across FSDP ranks
        stats_vec = torch.tensor(
            [nvfp4_flipped, nvfp4_total, mxfp8_flipped, mxfp8_total, bf16_flipped, bf16_total],
            dtype=torch.int64,
            device=self.device,
        )
        if self.world_size > 1:
            dist.all_reduce(stats_vec, op=dist.ReduceOp.SUM)
        nf, nt, mf, mt, bf, bt = [int(x) for x in stats_vec.tolist()]
        stats = {
            "sync_s": round(time.time() - t0, 3),
            "nvfp4_flip_pct": round(100.0 * nf / max(1, nt), 5),
            "nvfp4_flipped_count": nf,
            "mxfp8_flip_pct": round(100.0 * mf / max(1, mt), 5),
            "bf16_flip_pct": round(100.0 * bf / max(1, bt), 5),
        }
        return stats, saved_dict

    def export_release_checkpoint(self, out_dir: Path, mode: str = "sr") -> dict[str, float]:
        """Export FP32 masters to a complete stock-vLLM NVFP4/MXFP8 release checkpoint (does NOT mutate trainer weights)."""
        stats, state = self.round_and_sync(
            mode=mode, syncer=None, collect_for_save=True, update_trainer_weights=False
        )
        if self.rank == 0 and state is not None:
            save_release_checkpoint(self.snapshot_dir, out_dir, state)
        if self.world_size > 1:
            dist.barrier()
        return stats
