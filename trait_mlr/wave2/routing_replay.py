"""Rollout Routing Replay (R3, arXiv:2510.11370) for Inkling-2-Mini 48-logical-pass MoE.

Decodes vLLM's base64-encoded `routed_experts` numpy payload (`[T, 48, 8]`) returned when
`--enable-return-routed-experts` is set, and patches `Inkling2LoopTopKRouter.forward`
during trainer forward/backward so the trainer routes every token through the EXACT
8 experts chosen by the NVFP4 vLLM rollout engine across all 48 logical passes
(L0-5: passes 0..5, L6-17 loop 1/2/3: passes 6..41, L18-23: passes 42..47).

Gradient-checkpointing safe: reads the exact `cache_offset` kwarg passed by
`Inkling2LoopTextModel.forward` to looped layers L6-17 (None -> loop 0, 18 -> loop 1,
30 -> loop 2), which PyTorch checkpointing preserves identically in forward and backward!
"""
from __future__ import annotations

import base64
import io
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


def decode_vllm_routed_experts(routed_b64: str | None) -> np.ndarray | None:
    """Decode vLLM's `numpy2base64(routed_experts)` field into an int32 array `[seq_len, 48, 8]`."""
    if not routed_b64:
        return None
    raw = base64.b64decode(routed_b64)
    try:
        arr = np.load(io.BytesIO(raw), allow_pickle=False)
        return np.asarray(arr, dtype=np.int32)
    except Exception:
        try:
            import zlib
            arr = np.load(io.BytesIO(zlib.decompress(raw)), allow_pickle=False)
            return np.asarray(arr, dtype=np.int32)
        except Exception:
            return None


def freeze_moe_routers(model: torch.nn.Module) -> int:
    """Freeze all MoE router weights & biases (arXiv:2612.18291 Appendix B)."""
    frozen = 0
    for name, p in model.named_parameters():
        if ".mlp.gate." in name:
            p.requires_grad_(False)
            frozen += 1
    return frozen


class RoutingReplayManager:
    """Stateless, gradient-checkpoint-exact R3 injector for Inkling2LoopForCausalLM."""

    def __init__(self, model: torch.nn.Module) -> None:
        self._active_ids: torch.Tensor | None = None
        self._cur_pass_by_layer: dict[int, int] = {}
        self._orig_forwards: list[tuple[torch.nn.Module, Any]] = []
        self._hooks: list[Any] = []
        self._install(model)

    def _install(self, model: torch.nn.Module) -> None:
        lm = getattr(model, "model", model)
        layers = getattr(lm, "layers", None)
        if layers is None:
            raise RuntimeError(f"Could not find model.layers on {type(model)}")

        cfg = getattr(lm, "config", None)
        n_layers = int(getattr(cfg, "num_hidden_layers", 24))
        loop_start = int(getattr(cfg, "loop_layer_index_start", 6))
        loop_end = int(getattr(cfg, "loop_layer_index_end", 18))
        n_loop = loop_end - loop_start

        for l_idx, layer in enumerate(layers):
            # Track exact loop pass statelessly from `cache_offset` (identical in fwd & bwd checkpointing!)
            if loop_start <= l_idx < loop_end:
                def _make_pre(phys_l=l_idx):
                    def _pre(_mod, _args, kwargs):
                        co = kwargs.get("cache_offset", None)
                        if co is None:
                            lp = 0
                        else:
                            # cache_offset = n_layers + (loop_idx - 1) * n_loop - loop_start
                            lp = 1 + (int(co) - (n_layers - loop_start)) // n_loop
                        self._cur_pass_by_layer[phys_l] = loop_start + lp * n_loop + (phys_l - loop_start)
                    return _pre

                self._hooks.append(layer.register_forward_pre_hook(_make_pre(), with_kwargs=True))

            router = getattr(getattr(layer, "mlp", None), "gate", None)
            if router is None:
                continue
            orig_fwd = router.forward
            self._orig_forwards.append((router, orig_fwd))

            def _make_patched(r_mod=router, orig=orig_fwd, phys_l=l_idx):
                def _patched_forward(hidden_states: torch.Tensor):
                    if self._active_ids is None:
                        return orig(hidden_states)

                    if phys_l < loop_start:
                        pass_idx = phys_l
                    elif phys_l < loop_end:
                        pass_idx = self._cur_pass_by_layer.get(phys_l, phys_l)
                    else:
                        pass_idx = loop_start + 3 * n_loop + (phys_l - loop_end)

                    hs = hidden_states.float()
                    flat = hs.reshape(-1, r_mod.hidden_dim)
                    logits = F.linear(flat, r_mod.weight)
                    scores = r_mod.score_fn(logits)

                    replay = self._active_ids[:, :, pass_idx, :].reshape(-1, r_mod.top_k)
                    if replay.shape[0] != flat.shape[0]:
                        return orig(hidden_states)
                    indices = replay.to(device=scores.device, dtype=torch.long)
                    weights = scores.gather(1, indices)
                    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
                    return logits, weights * r_mod.routed_scaling_factor, indices

                return _patched_forward

            router.forward = _make_patched()

    def set_batch_routing(self, expert_ids: torch.Tensor | None) -> None:
        """Set `[B, T, 48, 8]` int32/int64 tensor for the upcoming forward+backward, or None to disable."""
        self._active_ids = expert_ids

    def restore(self) -> None:
        self._active_ids = None
        for hk in self._hooks:
            hk.remove()
        self._hooks.clear()
        for r_mod, orig in self._orig_forwards:
            r_mod.forward = orig
        self._orig_forwards.clear()
