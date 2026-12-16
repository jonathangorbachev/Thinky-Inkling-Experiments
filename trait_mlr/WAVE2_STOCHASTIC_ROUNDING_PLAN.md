# Wave 2 Plan: Stochastic Rounding Diagnostics & Full-Parameter NVFP4/MXFP8 RL vs. MLR on `Inkling-2-Mini`

**Reference Paper:** Lejs Behric (Dec 2026), *Stochastic Rounding Enables End-to-End Low-Precision Asynchronous RL*, [`arXiv:2612.18291`](https://arxiv.org/abs/2612.18291) (evaluated directly on `thinkingmachines/Inkling-2-Mini`).  
**Scope:** Self-contained extension to [PILOT_SPEC.md](../PILOT_SPEC.md) inside `trait_mlr/`. Does **not** disrupt the active `1× B200` attention-only LoRA pilot (Phases 1–3).

---

## 1. Why Not Change the Current Phase 1–2 LoRA Pilot Mid-Flight?

| Dimension | `arXiv:2612.18291` (`FP4-SR`) | Current Pilot (`trait_mlr/` Phases 1–3) |
|---|---|---|
| **Trainable params** | Full `26.4B` (`20.38B` NVFP4 experts `L0–19`, MXFP8 `L20–23`, BF16 dense) | Frozen base + `17.5M` attention-only LoRA (`r=32`, 240 tensors) |
| **Learning rate** | `1e-6` (full-param) | `2e-5` (`20×` larger; LoRA) |
| **Served format** | Re-encoded `NVFP4` / `MXFP8` (`~1e-2` grid step) | `bf16` LoRA adapters (`lora_B` starts at `0.0` → ULP `~1e-7`; `lora_A` starts `~0.02` → half-ULP `~6.1e-5`) |
| **Dead-zone severity** | **Total freeze** in 4-bit (`0%` NVFP4 weights cross under RN at step 250); strong in BF16 (`0.15%` of `[1e-2, 1e-1]` move) | **Zero** on NVFP4 experts (frozen) and `lora_B`; **minor** on `lora_A` tail updates since `20×` larger LR crosses BF16 grid steps |
| **Training-time SR effect in 16-bit** | Paper Table 6–7: `BF16-RN` during training + **post-hoc stochastic cast** (`+7.1`) *beat* `BF16-SR` throughout (`+5.8`, `+1.2 ± 0.8`) | Keeping nearest rounding during training is already optimal for 16-bit weights; only post-hoc export check is warranted |

---

## 2. Part A — Immediate Zero-Retraining Diagnostic (Add to Phase 3)

Since `rl_dr_grpo.py` and `mlr_replay.py` already save full **`fp32` LoRA master weights** (`final_lora/adapter_model.safetensors`) separately from the `bf16` vLLM export (`final_lora_vllm/`), we can measure the hidden BF16 mismatch across all converged Phase 1–2 checkpoints at **~$0.50 total cost and zero retraining**:

1. **Displacement-to-Grid Audit (`trait_mlr/interp/weight_geometry.py`):**
   - For each converged arm (`Arm 1, 2, 3, 4, 5, 6`), compute per-tensor `r = |δ| / (g_dir / 2)` separately for `lora_A` and `lora_B` against the `bf16` grid:
     - Report fraction of `lora_A` and `lora_B` parameters still inside the `bf16` dead zone (`r < 1`) at step 100.
     - Verify whether `mlr_self` / `mlr_xarch` / `sft_static` (larger grad norms than `dr_grpo`) have different dead-zone fractions than online RL.
2. **Post-Hoc Stochastic BF16 Export Check (Arm 2 & Arm 4):**
   - Implement a 15-line fixed-threshold stochastic BF16 rounder in `export_inkling_lora_for_vllm(..., rounding="stochastic", sr_seed=1)`:
     - Draw stateless 24-bit `u_i ~ U[0, 1)` per tensor/index, round FP32 master to `bf16` via `SR_u(x) = sign(x)(g_- + 1[f > u](g_+ - g_-))`.
   - Measure:
     - Exact per-token `KL(π_FP32 || π_BF16_RN)` vs. `KL(π_FP32 || π_BF16_SR)` on 100 held-out OOD/MASK contexts in `bf16`/`fp32`.
     - Paired eval delta on `ood_domains_80` + `mask_120` (1× B200 vLLM hot-reload, `< 2 min`).
   - **Decision rule:** If `KL` reduction is negligible and eval delta is within noise (`< 1.0 pt`), report the negative check cleanly in the Phase 3 report and keep RN exports. If stochastic export gives a reproducible `>= 1.5 pt` gain on `Arm 2` or `Arm 4`, report both RN and SR exports for all 6 arms.

---

## 3. Part B — Wave 2 Experiment: Full-Parameter `FP4-SR` Online RL vs. `FP4-SR` MLR

**Trigger Condition:** Run Wave 2 only if Phases 1–3 show a scientifically interesting divergence between Online RL, Self-MLR, and Cross-Arch MLR (e.g., RL shows higher durability under adversarial SFT than MLR, or Axis 3 shows distinct Coda-lens / routing signatures) and we want to test whether unlocking **`20.38B` NVFP4 routed expert weights** changes the RL-vs.-MLR gap.

### 3.1 Core Scientific Questions for Wave 2
1. **Does full-parameter NVFP4 expert plasticity widen or narrow the RL vs. MLR durability gap?**
   - In the LoRA pilot, all trait learning is bottlenecked through `17.5M` attention parameters; adversarial 100-row SFT updates the same small attention subspace. Full-parameter `FP4-SR` distributes trait changes across `20.38B` routed experts (Layers 0–19) and `MXFP8` experts (Layers 20–23), potentially making honesty/corrigibility far harder to erase under benign or bad-advice SFT.
2. **Does stochastic rounding unlock low-precision MLR / SFT as well as RL?**
   - `arXiv:2612.18291` Section 7 notes preliminary benefits of stochastic rounding for SFT on `Inkling-2-Mini`. Testing `FP4-SR` vs. `FP4-RN` directly on **MLR replay** (both `self` and `K2 → Inkling` cross-arch) tests whether chronological MLR transfers cleanly into `NVFP4` release weights without ever upcasting to `bf16` for deployment.
3. **Direct MoE Router & Expert Specialization (Axis 3):**
   - Compare expert-level $\Delta W$ sparsity, NVFP4 flip counts (`~0.16%` of codes in Behric's 150-step run), and Coda-lens loop crystallization (`L5 → L17_lp1 → L17_lp2 → L17_lp3`) between full-param `FP4-SR` RL and full-param `FP4-SR` MLR.

### 3.2 Technical Recipe (Direct Adaptation of `arXiv:2612.18291` Appendix A–B)
- **Weights & Optimizer:**
  - Keep FP32 master weights + AdamW states (`lr = 1e-6` or `2e-6`, `β = (0.9, 0.98)`, `wd = 0.1`, router weights frozen).
  - Compute forward/backward loss on the **served rounded weights** (decoded to `bf16` for matmuls) with straight-through gradients `∇_θ L ≈ ∇_w L`.
- **Two-Stage Fixed-Threshold Stochastic Rounding (at every weight sync):**
  1. `FP32 master → BF16` via stateless hashed threshold `u_i^(1) ∈ [0, 1)` (24-bit resolution, keyed by `(seed, tensor_name, expert_idx, pos)`).
  2. `BF16 → NVFP4` (layers `0–19`, `[1, 16]` blocks, E2M1 grid `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`, E4M3 block scales, **fixed release FP32 per-tensor scale**) and `BF16 → MXFP8` (layers `20–23`, `[1, 32]` blocks, E4M3 values, E8M0 power-of-two block scales) using an independent fixed threshold set `u_i^(2)`.
- **MoE RL Stabilizer:**
  - Enable **Rollout Routing Replay** (`arXiv:2510.11370`): record expert indices chosen by the NVFP4 vLLM rollout engine and force the trainer forward/backward to route through those exact experts so training-inference MoE mismatch stays near zero.
- **RL Objective:**
  - Keep our frozen `600`-dilemma + `3,200`-backbone schedule (`32 × 8 = 256/step`, `dr_grpo` group-mean baseline with no std norm, zero-signal groups dropped, `kl_beta = 0.0`, optionally adding Behric's per-token importance masking `1[0.5 <= r <= 2]` + score centering).

### 3.3 Proposed Wave 2 Experimental Arms (4 Core Arms)
| Wave 2 Arm | Method | Precision & Rounding | Purpose |
|---|---|---|---|
| **W2-1. `full_rl_fp4_sr`** | Full-param online RL (`80%` backbone + `20%` traits, 100–150 steps) | Native `NVFP4/MXFP8` + **Fixed-Threshold SR** | Full-param online RL upper bound + archive generator |
| **W2-2. `full_mlr_self_fp4_sr`** | Full-param chronological Self-MLR from W2-1's archive | Native `NVFP4/MXFP8` + **Fixed-Threshold SR** | Full-param RL vs. Self-MLR comparison |
| **W2-3. `full_mlr_xarch_fp4_sr`** | Full-param chronological Cross-Arch MLR from Phase 1's `K2-Horizon-7B` archive | Native `NVFP4/MXFP8` + **Fixed-Threshold SR** | Tests whether cheap 7B RL transfers into full 26.4B NVFP4 experts |
| **W2-4. `full_mlr_self_fp4_rn`** *(ablation)* | Same master trajectory as W2-2 exported with **Round-to-Nearest** | Native `NVFP4/MXFP8` + **RN** (zero retraining — export ablation!) | Directly quantifies SR vs. RN gain on MLR/SFT in 4-bit |

### 3.4 Infrastructure & Cost Sizing (Modal)
- **Memory requirement:** `26.4B` FP32 master weights (`105.6 GB`) + FP32 AdamW `m, v` states (`211.2 GB`) + `bf16` gradients (`52.8 GB`) ≈ `~370 GB` trainer state + `~18 GB` NVFP4 rollout engine.
- **Hardware:** `4× B200` (`713 GB` total VRAM, FSDP2 / ZeRO-3 across 3 trainer GPUs + 1 dedicated NVFP4 vLLM rollout GPU, or `4× B200` time-shared with vLLM sleep/wake), vs. Behric's `16× B300` (needed for 32k-token multi-turn terminal trajectories; our `1.5k`-token single-turn trajectories need `~15×` less activation memory!).
- **Estimated Wave 2 Spend:**
  - `W2-1` (`full_rl_fp4_sr`, `4× B200`, ~2.5 hrs): `~$65` GPU + `$6` EchoHub judge.
  - `W2-2` + `W2-3` (`full_mlr_*_fp4_sr`, `4× B200`, ~1.2 hrs each): `~$60` GPU total.
  - `W2-4` + full eval/durability/interp sweep: `~$20`.
  - **Total Wave 2 Estimate:** **`~$150–$180`** (only authorized after reviewing Phase 1–3 LoRA pilot results).
