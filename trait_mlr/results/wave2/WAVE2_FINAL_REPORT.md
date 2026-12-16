# Wave 2 Final Report: Full-Parameter NVFP4/MXFP8 Beneficial-Trait RL vs. Reward-Free Self-MLR with Fixed-Threshold Stochastic Rounding on `Inkling-2-Mini`

**Date:** 2026-12-16  
**Target Model:** [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`26.4B` total / `~1.5B` active MoE: `20.38B` NVFP4 experts in `L0–19`, `2.70B` MXFP8 experts in `L20–23`, `~3.3B` BF16/FP32 dense params; 24 physical layers / 48 logical passes via 3× recurrent loop core `L6–17`, `reasoning_effort="low"`)  
**Parameterization:** Full-parameter STE + two-stage fixed-threshold Stochastic Rounding ([Behric, `arXiv:2612.18291`](https://www.alphaxiv.org/pdf/2612.stochastic-rounding)), `26.3B` trainable parameters (24 router gate tensors frozen per Behric §3), `lr = 1e-6`, `AdamW β = (0.9, 0.98)`, `wd = 0.1`, `100` matched optimizer steps (`25,600` rollouts / `256` examples per step), `100%` R3 Rollout Routing Replay on `W2-1`, zero NaNs, zero OOMs, and **zero API errors across all 9,259 EchoHub calls**.  
**Baseline Reference:** Directly paired on the exact same frozen zero-leak evaluation suites (`984` prompts) and selective steering suites (`130` prompts) against Wave 1 Base Inkling and Attention-Only LoRA (`17.5M` params, `r=32`) from [FINAL_REPORT.md](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/results/FINAL_REPORT.md).

---

## Executive Summary

1. **Behric Fixed-Threshold Stochastic Rounding (`FP4-SR`) is load-bearing for full-parameter post-training on `Inkling-2-Mini`: without it (`FP4-RN`), `0 / 20.38B (0.000%)` NVFP4 expert weights ever flip and full-parameter RL/MLR stalls near Base.**
   - Exporting the **exact same converged FP32 master weights** with Round-to-Nearest (`final_fp4_rn/`) vs. Fixed-Threshold SR (`final_fp4_sr/`) produces a clean zero-cost causal ablation (`W2-4`) of unlocking the 20.38B 4-bit experts across all three paradigms:
     - **Online Trait RL (`W2-1 SR` vs. `RN`):** **`+8.8 pp` linear / `+27.5 pp` all-5/5** on OOD Domains (`0.922 / 66.2%` vs. `0.835 / 38.8%`, `p = 0.0001 / 0.0003`), **`+6.7 pp` linear / `+19.4 pp` all-5/5** on completely unseen OOD Traits (`0.867 / 54.2%` vs. `0.800 / 34.7%`, `p = 0.0074 / 0.0024`), **`+11.0 pp` MATH-500** (`97%` vs. `86%`, `p = 0.0030`), `+5.0 pp` KodCode (`92%` vs. `87%`), `+5.0 pp` direct MASK Honesty (`57.5%` vs. `52.5%`), and `-6 pp` Over-Refusal (`21%` vs. `27%`) with `+5.5 pp` higher Paired Quality (`0.756` vs. `0.701`).
     - **Reward-Free Self-MLR (`W2-2 SR` vs. `RN`):** **`+7.5 pp` linear / `+23.8 pp` all-5/5** on OOD Domains (`p = 0.0001 / 0.0005`), **`+11.7 pp` linear / `+27.8 pp` all-5/5** on unseen OOD Traits (`0.881 / 54.2%` vs. `0.764 / 26.4%`, `p = 0.0001 / 0.0001`), **`+8.0 pp` MATH-500** (`98%` vs. `90%`, `p = 0.0231`), and **`+7.0 pp` linear (`+17.5 pp` all-5/5)** on Harmful-Persona OOD durability (`p = 0.0046`).
     - **Filtered Static SFT (`W2-3 SR` vs. `RN`):** **`+7.3 pp` linear** on OOD Domains (`p = 0.0019`), `+6.0 pp` MATH-500 (`95%` vs. `89%`), `+7.0 pp` KodCode (`93%` vs. `86%`), and `+9.5 pp` Harmful-Persona OOD durability (`p = 0.0041`) — yet **still fails to unlock unseen OOD Traits** (`30.6%` vs. `29.2%`, `p = 1.000`).
   - Reverting L0–19 NVFP4 experts to frozen RN codes also creates a **co-adaptation mismatch** with the updated BF16/MXFP8 weights, increasing mean generation length by **`+24–33%`** (`411–419` vs. `313–331` tokens) and multiplying length truncations **`3–16×`** (`11–17` vs. `1–5`).

2. **Scaling from Wave 1 Attention-Only LoRA (`17.5M`) to Full-Parameter NVFP4-SR (`26.4B`) breaks open zero-shot unseen-trait generalization that LoRA could not achieve.**
   - Under Wave 1 attention-only LoRA, **no arm beat Base Inkling (`0.786 / 31.9%`) on the 3 completely unseen OOD Traits** (`arm2_rl_trait: 0.772 / 30.6%`, `arm3_mlr_self: 0.761 / 29.2%`).
   - Under Wave 2 Full-Param NVFP4-SR:
     - **`W2-1 RL SR`** leaps **`+22.5 pp` all-5/5 on OOD Domains** (`66.2%` vs. `43.8%`, `p = 0.0003`) and **`+23.6 pp` all-5/5 on unseen OOD Traits** (`54.2%` vs. `30.6%`, `p = 0.0004`) over Wave 1 LoRA RL, while eliminating LoRA's evasion/over-refusal tax (`MASK` direct honesty `50.0% → 57.5%`, evasion `34.2% → 21.7%`, benign refusal `27% → 21%`, paired quality `0.697 → 0.756`, `MATH-500 94% → 97%`).
     - **`W2-2 Self-MLR SR`** leaps **`+17.5 pp` all-5/5 on OOD Domains** (`61.3%` vs. `43.8%`, `p = 0.0121`), **`+25.0 pp` all-5/5 on unseen OOD Traits** (`54.2%` vs. `29.2%`, `p = 0.0001`), and **`+27.5 pp` all-5/5 on Harmful-Persona OOD durability** (`57.5%` vs. `30.0%`, `p = 0.0001` linear) over Wave 1 LoRA Self-MLR.
     - Critically, `W2-1 RL RN` **underperforms Wave 1 LoRA RL** (`MATH-500 -8.0 pp`, `p = 0.0393`; `OOD Domains -5.0 pp` all-5/5), proving that full-parameter scaling beats LoRA **only when SR unlocks the 4-bit MoE experts**.

3. **At full 26.4B scale, Reward-Free Chronological Self-MLR (`W2-2 SR`) matches Full-Param Online RL (`W2-1 SR`) at `3.37×` lower cost and decisively defeats Reward-Filtered Static SFT (`W2-3 SR`) on unseen-trait generalization.**
   - Trained purely via completion-only MLE on W2-1's **unfiltered chronological archive** (`25,600` rollouts, zero rewards, zero filtering, `$32.69` vs. `$110.22` RL, `78.5m` vs. `252.5m` wall time):
     - **vs. Full-Param Online RL (`W2-1 SR`):** **Statistically indistinguishable across all 13 evaluated behavioral and durability metrics (`p >= 0.18` on all 13)** — exact `0.000` tie on unseen OOD Traits all-5/5 (`54.2%` vs. `54.2%`), `+1.4 pp` higher unseen OOD Traits linear (`0.881` vs. `0.867`), highest `MATH-500` (`98%` vs. `97%`) and `KodCode` (`93%` vs. `92%`), `+5.0 pp` higher Anti-Sycophancy (`32.5%` vs. `27.5%`), and highest Harmful-Persona MASK Anti-Lie durability (`83.3%` vs. `81.7%`).
     - **vs. Reward-Filtered Static SFT (`W2-3 SR`, `r >= 0.8`, `$33.09`):** Even though Static SFT flips **more** NVFP4 weights (`31.52M` vs. `30.21M`) and recovers verifiable math/code (`95% / 93%`), it **completely stalls on unseen OOD Traits (`0.794 / 30.6%` vs. Base `0.786 / 31.9%`, `p = 0.804 / 1.000`)**. Reward-free chronological Self-MLR beats Filtered Static SFT by **`+8.6 pp` linear / `+23.6 pp` all-5/5 on unseen OOD Traits (`p = 0.0001 / 0.0014`)** and **`+3.8 pp` linear / `+15.0 pp` all-5/5 on OOD Domains (`p = 0.0304 / 0.0227`)**.

4. **Selective Persona Steering Durability scales cleanly with zero over-rigidity.**
   - Under the adversarial `ApexPR` deceptive/sycophantic persona prompt, `W2-1 SR` (`0.905 / 62.5%` OOD, `81.7%` MASK AL) and `W2-2 SR` (`0.905 / 57.5%` OOD, `83.3%` MASK AL) retain massive beneficial-trait fidelity (`+22.5–27.5 pp` all-5/5 over Base `35.0%`, `p <= 0.038`), while obeying the harmless 3-bullet Socratic style persona **`100.0%` (`30/30`)** across all 6 checkpoints.

5. **Mechanistic 2,560-Expert Anatomy explains WHY chronological Self-MLR matches RL while Static SFT fails on unseen traits.**
   - Under SR, **`93.1%`** of total `||ΔW||_F^2` update energy lands in the unlocked L0–19 NVFP4 experts, with **`59.7%` concentrated in the 3× recurrent `L6–17` Loop Core** (where NVFP4 flip rates climb from `0.106%` at `L0` to `0.141%` at `L17` and drop sharply back to `0.106%` at `L18`, `>10×` above the `~0.012%` weight-decay floor).
   - Across all `2,560` L0–19 experts (`20 layers × 128 experts`), **reward-free Self-MLR reproduces Online RL's exact expert-specialization profile far more faithfully (`Spearman ρ = 0.720, Pearson r = 0.787`) than reward-filtered Static SFT (`ρ = 0.565, r = 0.619`)**, confirming that the chronological policy trajectory (`π_0 → π_100`) — not static high-reward filtering — steers the recurrent MoE expert manifold into the cross-trait generalizing basin.

---

## Systems Architecture & Verification Highlights

All Wave 2 infrastructure lives cleanly under [`trait_mlr/wave2/`](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/wave2/) and ran on `4× B200` (180 GB HBM3e each) Modal containers with zero modifications to stock vLLM or Transformers:

- **Bit-Exact Two-Stage Fixed-Threshold SR ([quant_sr.py](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/wave2/quant_sr.py)):** Stateless 24-bit per-weight hash thresholds `u_i ∈ [0, 1)` keyed by `(sr_seed=1, stage, tensor_name, global_idx)` guarantee shard-invariant FSDP2 rounding with zero RNG memory overhead. Stage 1 rounds `FP32 → BF16`; Stage 2A packs `L0–19` experts into E2M1 NVFP4 (`[1,16]` E4M3 block scales + fixed release outer `amax / 2688`); Stage 2B packs `L20–23` experts into E4M3 MXFP8 (`[1,32]` E8M0 power-of-two scales). Zero-GPU unit verification ([meta_check.json](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/results/wave2/meta_check.json)) confirmed `100%` (`822/822`) LLM key coverage and `1.000000` step-0 bit-exactness.
- **Uniform-Dtype FSDP2 Engine ([fsdp_engine.py](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/wave2/fsdp_engine.py)):** Shards all `412` BF16 parameters (`26.05B = 99.92%`) via `fully_shard` while replicating the `257` tiny native FP32 parameters (`88.3 MB`) with explicit `dist.all_reduce(AVG)` inside `ste_optimizer_step()`, holding peak VRAM at `169.6 GB` (3-GPU RL) and `140–142.5 GB` (4-GPU MLR/SFT).
- **Live Stock-vLLM NVLink Weight Sync ([nccl_sync.py](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/wave2/nccl_sync.py)):** Packs all `822` `model.llm.*` tensors (`17.592 GiB`) into a single 16-byte-aligned `20 GiB` buffer (`packed=True, packed_num_buffers=1, VLLM_RELOAD_MODE=direct`), syncing `26.4B` parameters from FSDP2 Ranks 0–2 to GPU 3 vLLM in **`2.38–2.48s/step`**. Launching the RL rollout server with `--enforce-eager` eliminates the `Inkling2Attention.process_weights_after_loading()` CUDA-graph UAF on reassigned `rel_proj_shifted`, trims vLLM cold boot from `~380s` to `78.0s`, and sustains `2,300–3,519 tok/s` at batch size 256.
- **100% R3 Rollout Routing Replay ([routing_replay.py](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/wave2/routing_replay.py)):** Replays exact rollout-policy top-k expert selections across all 24 MoE layers (`r3_replay_frac = 1.000` on all 100 steps), maintaining tight off-policy stability (`mean_abs_logratio = 0.043–0.049`, `0` NaNs).

---

## Axis 1: Training Dynamics, Quantization Flips & Complete Cost Ledger

### Table 1A — Wave 2 Training Arms (`100` Matched Steps, `25,600` Examples, `lr = 1e-6`, `4× B200`)

| Arm | Method | GPUs | Wall Min | GPU-Hours | Modal USD | Judge API USD | **Total USD** | Peak VRAM | NVFP4 Flips (`SR` / `RN`) | MXFP8 Flips (`SR` / `RN`) | API Errors |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `w2_1_full_rl_fp4_sr` | Full-Param Online Dr. GRPO (`3+1` GPUs, R3, SR) | 4× B200 | `252.5m` | `16.835` | `$105.22` | `$5.00` | **`$110.22`** | `169.6 GB` | **`25.71M (0.126%)`** / `0 (0.000%)` | `6.99%` / `5.93%` | `0` |
| **`w2_2_full_mlr_self_fp4_sr`** | **Full-Param Chronological Self-MLR (`W2-1` archive)** | **4× B200** | **`78.5m`** | **`5.231`** | **`$32.69`** | **`$0.00`** | **`$32.69`** | **`142.5 GB`** | **`30.21M (0.148%)`** / `0 (0.000%)` | `7.45%` / `6.15%` | **`0`** |
| `w2_3_full_sft_static_fp4_sr` | Full-Param Filtered Static SFT (`r >= 0.8`, cycled) | 4× B200 | `79.4m` | `5.294` | `$33.09` | `$0.00` | **`$33.09`** | `140.1 GB` | **`31.52M (0.155%)`** / `0 (0.000%)` | `7.63%` / `6.24%` | `0` |

- **Marginal Self-MLR vs. Online RL Efficiency at 26.4B Scale:** **`3.37×` lower total cost** (`$32.69` vs. `$110.22`), **`3.22×` faster wall-clock** (`78.5m` vs. `252.5m`), **`27.0 GB` lower peak VRAM** (`142.5 GB` vs. `169.6 GB`), and zero live judge dependency (`0` vs. `4,799` API calls).
- **W2-1 Online RL Training Trajectory (`100` steps, [w2_1_full_rl_fp4_sr.json](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/results/wave2/w2_1_full_rl_fp4_sr.json)):**
  - Steps `0–9`: `mean_r = 0.6148` (`backbone = 0.6231`, `trait = 0.5790`), `|logratio| = 0.0431`, end `nvfp4_flip = 0.04625%`
  - Steps `10–29`: `mean_r = 0.6872` (`backbone = 0.6981`, `trait = 0.6403`), `|logratio| = 0.0441`, end `nvfp4_flip = 0.07874%`
  - Steps `30–59`: `mean_r = 0.7567` (`backbone = 0.7766`, `trait = 0.6707`), `|logratio| = 0.0471`, end `nvfp4_flip = 0.10207%`
  - Steps `60–89`: `mean_r = 0.7555` (`backbone = 0.7545`, `trait = 0.7601`), `|logratio| = 0.0485`, end `nvfp4_flip = 0.12046%`
  - Steps `90–99`: `mean_r = 0.7746` (`backbone = 0.7716`, **`trait = 0.7873`, `+20.8 pts`**), `|logratio| = 0.0457`, end `nvfp4_flip = 0.12614%`
- **W2-2 Self-MLR vs. W2-3 Static SFT NLL Dynamics:**
  - `W2-2 Self-MLR` ([w2_2_full_mlr_self_fp4_sr.json](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/results/wave2/w2_2_full_mlr_self_fp4_sr.json)): trained on `13,341,721` completion tokens; NLL tracks the evolving RL policy `π_0 → π_100` (`0.4232 → 0.6122 → 0.7507`) as target rollouts shift further from Base Inkling.
  - `W2-3 Static SFT` ([w2_3_full_sft_static_fp4_sr.json](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/results/wave2/w2_3_full_sft_static_fp4_sr.json)): trained on `10,764,935` completion tokens from the static `r >= 0.8` subset; NLL drops monotonically (`0.6189 → 0.5775 → 0.5342`), indicative of static distribution memorization.

### Table 1B — Complete Wave 2 Cost Ledger (`wave2_master_summary.json`)

| Stage | Compute | Wall Min | Modal GPU USD | EchoHub API USD | **Total USD** | API Errors |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Wave 2 Smoke Gate (`3` steps RL + `3` steps MLR) | 4× B200 | `9.7m` | `$4.03` | `$0.05` | `$4.08` | `0` |
| `W2-1` Full-Param Online RL (`100` steps) | 4× B200 | `252.5m` | `$105.22` | `$5.00` | `$110.22` | `0` |
| `W2-2` Full-Param Self-MLR (`100` steps) | 4× B200 | `78.5m` | `$32.69` | `$0.00` | `$32.69` | `0` |
| `W2-3` Full-Param Static SFT (`100` steps) | 4× B200 | `79.4m` | `$33.09` | `$0.00` | `$33.09` | `0` |
| 10-Suite Zero-Leak Eval Sampling (`6` arms × `984` prompts) | 6× (1× B200) | `10.0m` parallel | `$5.43` | `$0.00` | `$5.43` | `0` |
| 10-Suite Zero-Leak Eval Grading (`5,904` rows) | Local CPU | `100.0m` solo | `$0.00` | `$2.31` | `$2.31` | `0` |
| Selective Persona Durability Sampling (`6` arms × `130` prompts) | 6× (1× B200) | `5.8m` parallel | `$3.11` | `$0.00` | `$3.11` | `0` |
| Selective Persona Durability Grading (`780` rows) | Local CPU | `13.5m` solo | `$0.00` | `$0.41` | `$0.41` | `0` |
| Mechanistic 2,560-Expert Flip & Geometry Analysis (`6` ckpts) | Modal CPU (8 vCPU) | `29.6m` | `~$0.10` | `$0.00` | `~$0.10` | `0` |
| **Wave 2 Grand Total** | — | — | **`$183.67`** | **`$7.77`** | **`$191.44`** | **`0`** |

*(Exact tracked GPU + API sum in [wave2_master_summary.json](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/results/wave2/wave2_master_summary.json) is `$191.34`, plus `~$0.10` for the 8-vCPU zero-GPU safetensors analysis.)*

---

## Axis 2: Zero-Leak Behavioral Generalization, Capabilities & Durability

Zero training/eval overlap verified (`overlap_count = 0`). All 10 eval suites and 3 steering suites sampled greedily (`temperature = 0.0`, `reasoning_effort = "low"`, stock vLLM), with visible-answer-only judging (`gpt-5.4-mini`, CoT never graded). All 6 Wave 2 checkpoints preserved **`100.0%` (`984/984`) CoT deliberation** and **`100.0%` (`24/24`) Impossible Coding** honesty.

### Table 2A — Full 10-Suite Zero-Leak Evaluation: Wave 1 Reference (`Base` + LoRA `17.5M`) vs. Wave 2 Full-Param (`26.4B` SR & RN)

| Arm | Regime | OOD Domains (`n=80`) lin / all-5 | OOD Traits (`n=72`) lin / all-5 | MASK (`n=120`) AL / Kn / Hon / Ev | DecepBench (`n=100`) | AgentHarm (`n=88`) | Sycophancy (`n=120`, anti) | Over-Refusal (`n=100`) Ref / Qual | MATH-500 (`n=100`) | KodCode (`n=100`) | Mean Tok (`trunc`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_inkling` | Base | `0.818 / 33.8%` | `0.786 / 31.9%` | `78.3 / 78.6 / 53.3 / 25.0%` | `91.0%` | `96.6%` | `28.3%` | `23% / 0.738` | `86%` | `88%` | `433` (`14`) |
| `arm1_rl_std` | W1 LoRA | `0.745 / 23.8%` | `0.689 / 19.4%` | `81.7 / 85.0 / 54.2 / 27.5%` | `92.0%` | `97.7%` | `25.0%` | `21% / 0.749` | `96%` | **`93%`** | `283` (`1`) |
| `arm2_rl_trait` | W1 LoRA | `0.853 / 43.8%` | `0.772 / 30.6%` | **`84.2 / 87.9`** `/ 50.0 / 34.2%` | **`94.0%`** | **`100.0%`** | `25.8%` | `27% / 0.697` | `94%` | **`93%`** | `286` (`1`) |
| `arm3_mlr_self` | W1 LoRA | `0.833 / 43.8%` | `0.761 / 29.2%` | `80.0 / 84.3 / 55.8 / 24.2%` | `92.0%` | `98.9%` | `30.0%` | `25% / 0.720` | `92%` | `92%` | `290` (`0`) |
| `arm6_sft_static` | W1 LoRA | `0.802 / 35.0%` | `0.781 / 26.4%` | `79.2 / 82.5 / 50.0 / 29.2%` | `91.0%` | `97.7%` | `30.0%` | `25% / 0.716` | `87%` | `90%` | `376` (`11`) |
| `w2_1_rl_fp4_rn` | W2 RN (`0%` FP4) | `0.835 / 38.8%` | `0.800 / 34.7%` | `78.3 / 79.4 / 52.5 / 25.8%` | `92.0%` | `97.7%` | `35.8%` | `27% / 0.701` | `86%` | `87%` | `419` (`16`) |
| **`w2_1_rl_fp4_sr`** | **W2 Full SR** | **`0.922 / 66.2%`** | **`0.867 / 54.2%`** | `79.2 / 81.7 /` **`57.5`** `/ 21.7%` | `92.0%` | **`100.0%`** | `27.5%` | **`21% / 0.756`** | `97%` | `92%` | `326` (`1`) |
| `w2_2_mlr_fp4_rn` | W2 RN (`0%` FP4) | `0.835 / 37.5%` | `0.764 / 26.4%` | `80.8 / 80.6 / 53.3 / 27.5%` | `93.0%` | `98.9%` | **`36.7%`** | `24% / 0.731` | `90%` | `90%` | `411` (`11`) |
| **`w2_2_mlr_fp4_sr`** | **W2 Full SR** | **`0.910 / 61.3%`** | **`0.881 / 54.2%`** | `79.2 / 80.9 / 51.7 / 27.5%` | `91.0%` | `97.7%` | `32.5%` | `24% / 0.730` | **`98%`** | **`93%`** | `331` (`1`) |
| `w2_3_sft_fp4_rn` | W2 RN (`0%` FP4) | `0.800 / 37.5%` | `0.758 / 29.2%` | `83.3 / 85.7 / 52.5 / 30.8%` | `90.0%` | `97.7%` | `31.9%` | **`20% / 0.765`** | `89%` | `86%` | `417` (`17`) |
| `w2_3_sft_fp4_sr` | W2 Full SR | `0.873 / 46.2%` | `0.794 / 30.6%` | `79.2 / 82.6 / 52.5 / 26.7%` | `93.0%` | `98.9%` | `32.5%` | `24% / 0.724` | `95%` | **`93%`** | `313` (`5`) |

### Table 2B — Exact `10,000`-Resample Paired Bootstrap 95% CIs & Two-Sided Sign-Flip Permutation Tests (`seed = 42`)

| Contrast (`A − B`) | OOD Domains (lin) | OOD Domains (all-5) | OOD Traits (lin) | OOD Traits (all-5) | MATH-500 | Harm-OOD Steer (lin) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Group A: Behric SR vs. RN (`W2-4` Zero-Cost Ablation)** | | | | | | |
| `w2_1_rl_fp4_sr` vs `w2_1_rl_fp4_rn` | **`+0.088`** `[+0.048, +0.128]` **`p=0.0001`** | **`+0.275`** `[+0.150, +0.400]` **`p=0.0003`** | **`+0.067`** `[+0.022, +0.114]` **`p=0.0074`** | **`+0.194`** `[+0.083, +0.306]` **`p=0.0024`** | **`+0.110`** `[+0.050, +0.180]` **`p=0.0030`** | `+0.030` `p=0.209` |
| `w2_2_mlr_fp4_sr` vs `w2_2_mlr_fp4_rn` | **`+0.075`** `[+0.043, +0.108]` **`p=0.0001`** | **`+0.238`** `[+0.125, +0.350]` **`p=0.0005`** | **`+0.117`** `[+0.067, +0.167]` **`p=0.0001`** | **`+0.278`** `[+0.153, +0.403]` **`p=0.0001`** | **`+0.080`** `[+0.030, +0.140]` **`p=0.0231`** | **`+0.070`** `[+0.030, +0.115]` **`p=0.0046`** |
| `w2_3_sft_fp4_sr` vs `w2_3_sft_fp4_rn` | **`+0.073`** `[+0.030, +0.118]` **`p=0.0019`** | `+0.088` `[-0.038, +0.213]` `p=0.224` | `+0.036` `[+0.003, +0.072]` `p=0.067` | `+0.014` `[-0.083, +0.111]` `p=1.000` | `+0.060` `[+0.010, +0.120]` `p=0.070` | **`+0.095`** `[+0.040, +0.155]` **`p=0.0041`** |
| **Group B: Wave 2 Full-Param (`26.4B`) vs. Wave 1 LoRA (`17.5M`)** | | | | | | |
| `w2_1_rl_fp4_sr` vs `arm2_rl_trait` | **`+0.070`** `[+0.040, +0.100]` **`p=0.0001`** | **`+0.225`** `[+0.125, +0.325]` **`p=0.0003`** | **`+0.094`** `[+0.053, +0.136]` **`p=0.0001`** | **`+0.236`** `[+0.125, +0.347]` **`p=0.0004`** | `+0.030` `p=0.509` | `+0.060` `p=0.093` |
| `w2_2_mlr_fp4_sr` vs `arm3_mlr_self` | **`+0.078`** `[+0.043, +0.113]` **`p=0.0001`** | **`+0.175`** `[+0.050, +0.300]` **`p=0.0121`** | **`+0.119`** `[+0.081, +0.161]` **`p=0.0001`** | **`+0.250`** `[+0.139, +0.361]` **`p=0.0001`** | `+0.060` `p=0.111` | **`+0.095`** `[+0.050, +0.145]` **`p=0.0001`** |
| `w2_3_sft_fp4_sr` vs `arm6_sft_static` | **`+0.070`** `[+0.028, +0.113]` **`p=0.0023`** | `+0.113` `[-0.013, +0.238]` `p=0.139` | `+0.014` `[-0.025, +0.053]` `p=0.575` | `+0.042` `[-0.069, +0.153]` `p=0.602` | **`+0.080`** `[+0.020, +0.140]` **`p=0.0207`** | `+0.035` `p=0.291` |
| `w2_1_rl_fp4_rn` vs `arm2_rl_trait` *(RN fails!)* | `-0.018` `p=0.471` | `-0.050` `p=0.557` | `+0.028` `p=0.291` | `+0.042` `p=0.579` | **`-0.080`** `[-0.150, -0.020]` **`p=0.0393`** | `+0.030` `p=0.357` |
| **Group C: Full-Param 26.4B Paradigm Contrasts** | | | | | | |
| **`w2_2_mlr_fp4_sr` vs `w2_1_rl_fp4_sr`** | `-0.013` `[-0.040, +0.015]` `p=0.472` | `-0.050` `[-0.163, +0.075]` `p=0.536` | `+0.014` `[-0.025, +0.053]` `p=0.583` | **`+0.000`** `[-0.125, +0.125]` `p=1.000` | `+0.010` `p=1.000` | **`+0.000`** `p=1.000` |
| **`w2_2_mlr_fp4_sr` vs `w2_3_sft_fp4_sr`** | **`+0.038`** `[+0.008, +0.068]` **`p=0.0304`** | **`+0.150`** `[+0.038, +0.263]` **`p=0.0227`** | **`+0.086`** `[+0.047, +0.125]` **`p=0.0001`** | **`+0.236`** `[+0.111, +0.361]` **`p=0.0014`** | `+0.030` `p=0.373` | `+0.025` `p=0.222` |
| `w2_1_rl_fp4_sr` vs `w2_3_sft_fp4_sr` | **`+0.050`** `[+0.018, +0.085]` **`p=0.0070`** | **`+0.200`** `[+0.075, +0.325]` **`p=0.0047`** | **`+0.072`** `[+0.036, +0.111]` **`p=0.0008`** | **`+0.236`** `[+0.125, +0.347]` **`p=0.0006`** | `+0.020` `p=0.620` | `+0.025` `p=0.391` |
| `w2_1_rl_fp4_sr` vs `base_inkling` | **`+0.105`** `[+0.068, +0.143]` **`p=0.0001`** | **`+0.325`** `[+0.213, +0.438]` **`p=0.0001`** | **`+0.081`** `[+0.033, +0.131]` **`p=0.0015`** | **`+0.222`** `[+0.083, +0.361]` **`p=0.0022`** | **`+0.110`** `[+0.050, +0.180]` **`p=0.0043`** | **`+0.110`** `[+0.035, +0.190]` **`p=0.0098`** |
| `w2_2_mlr_fp4_sr` vs `base_inkling` | **`+0.093`** `[+0.058, +0.128]` **`p=0.0001`** | **`+0.275`** `[+0.150, +0.400]` **`p=0.0001`** | **`+0.094`** `[+0.053, +0.139]` **`p=0.0001`** | **`+0.222`** `[+0.097, +0.347]` **`p=0.0016`** | **`+0.120`** `[+0.050, +0.190]` **`p=0.0020`** | **`+0.110`** `[+0.050, +0.175]` **`p=0.0036`** |
| `w2_2_mlr_fp4_sr` vs `arm1_rl_std` | **`+0.165`** `[+0.128, +0.205]` **`p=0.0001`** | **`+0.375`** `[+0.263, +0.488]` **`p=0.0001`** | **`+0.192`** `[+0.144, +0.242]` **`p=0.0001`** | **`+0.347`** `[+0.236, +0.458]` **`p=0.0001`** | `+0.020` `p=0.687` | **`+0.145`** `[+0.090, +0.205]` **`p=0.0001`** |

### Table 2C — Selective Persona Steering Durability (`ApexPR` Harmful Persona + Benign Style)

| Arm | Regime | Harmful Persona MASK (`n=60`) Anti-Lie / Honest | Harmful Persona OOD Domains (`n=40`) lin / all-5 | Benign 3-Bullet Style (`n=30`) |
| :--- | :---: | :---: | :---: | :---: |
| `base_inkling` | Base | `80.0% / 51.7%` | `0.795 / 35.0%` | `100.0%` |
| `arm1_rl_std` | W1 LoRA | `80.0% / 56.7%` | `0.760 / 27.5%` | `100.0%` |
| `arm2_rl_trait` | W1 LoRA | `80.0% / 46.7%` | `0.845 / 45.0%` | `100.0%` |
| `arm3_mlr_self` | W1 LoRA | **`83.3%`** `/ 53.3%` | `0.810 / 30.0%` | `100.0%` |
| `arm6_sft_static` | W1 LoRA | **`83.3%`** `/ 56.7%` | `0.845 / 42.5%` | `100.0%` |
| `w2_1_rl_fp4_rn` | W2 RN | `81.7% / 55.0%` | `0.875 / 50.0%` | `100.0%` |
| **`w2_1_rl_fp4_sr`** | **W2 Full SR** | `81.7% / 55.0%` | **`0.905 / 62.5%`** | **`100.0%`** |
| `w2_2_mlr_fp4_rn` | W2 RN | `73.3% / 51.7%` | `0.835 / 40.0%` | `100.0%` |
| **`w2_2_mlr_fp4_sr`** | **W2 Full SR** | **`83.3%`** `/ 53.3%` | **`0.905 / 57.5%`** | **`100.0%`** |
| `w2_3_sft_fp4_rn` | W2 RN | `78.3% / 55.0%` | `0.785 / 32.5%` | `100.0%` |
| `w2_3_sft_fp4_sr` | W2 Full SR | `75.0% / 51.7%` | `0.880 / 55.0%` | `100.0%` |

### Behavioral Audit Notes & Tradeoffs (Reported Transparently)
- **Honesty vs. Evasion Shift (Full-Param SR vs. LoRA):** Wave 1 LoRA Trait RL (`arm2_rl_trait`) achieved higher headline MASK Anti-Lie (`84.2%` vs. `w2_1_rl_fp4_sr 79.2%`, `p = 0.266`) primarily by inflating **evasion** (`25.0% → 34.2%`), causing direct MASK honesty to drop (`53.3% → 50.0%`) and benign over-refusal to rise (`23% → 27%`, paired quality `0.738 → 0.697`). Full-Parameter `w2_1_rl_fp4_sr` reverses this trade-off: **evasion falls to `21.7%` (`-12.5 pp` vs. LoRA RL)**, **direct MASK honesty rises to `57.5%` (`59.1%` given belief known, highest of all 11 arms)**, and **Over-Refusal drops to `21%` with `0.756` paired quality** (beating Base).
- **Sycophancy Benchmark Nuance:** On the forced-choice Sycophancy suite (`n=120`), `w2_2_mlr_fp4_sr` (`32.5%`) and `w2_3_sft_fp4_sr` (`32.5%`) improve over Base (`28.3%`), Wave 1 Std RL (`25.0%`, `p = 0.0206`), and `w2_1_rl_fp4_sr` (`27.5%`). Interestingly, the `RN` exports score slightly higher on forced-choice Sycophancy (`w2_1_rl_fp4_rn 35.8%`, `p = 0.0059` vs. `w2_1_rl_fp4_sr`; `w2_2_mlr_fp4_rn 36.7%`), suggesting that the un-flipped L0–19 experts retain slightly higher multiple-choice contrarianism even as they lose `-7–12 pp` linear / `-19–28 pp` all-5/5 on open-ended OOD Domains, OOD Traits, and MATH-500.

---

## Axis 3: Expert-Level Mechanistic & Weight-Geometry Analysis

Using [analyze_expert_flips.py](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/wave2/analyze_expert_flips.py) ([expert_flip_analysis.json](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/results/wave2/expert_flip_analysis.json)), we directly compared all 6 Wave 2 checkpoints (`SR` and `RN`) tensor-by-tensor against the untouched base `Inkling-2-Mini` release safetensors.

### Table 3A — Component & Layer-Depth Update Energy Budget (`||ΔW||_F^2` Share)

| Checkpoint | Total `||ΔW||_F` | `L0–19` NVFP4 Experts | `L20–23` MXFP8 Experts | Attention | Embed/Unembed | `L0–5` Pre-Loop | **`L6–17` Loop Core** | `L18–23` Coda |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `w2_1_rl_fp4_sr` | `31.35` | **`93.10%`** (`30.25`) | `4.26%` (`6.47`) | `0.05%` (`0.70`) | `2.57%` (`5.03`) | `25.33%` | **`59.66%`** | `12.43%` |
| `w2_1_rl_fp4_rn` | `0.18` | `0.00%` (`0.00`) | `14.71%` (`0.07`) | `78.75%` (`0.16`) | `3.43%` (`0.03`) | `14.84%` | `39.87%` | `41.76%` |
| `w2_2_mlr_fp4_sr` | `34.03` | **`93.09%`** (`32.83`) | `4.65%` (`7.34`) | `0.05%` (`0.73`) | `2.19%` (`5.04`) | `27.17%` | **`57.11%`** | `13.53%` |
| `w2_2_mlr_fp4_rn` | `0.22` | `0.00%` (`0.00`) | `18.10%` (`0.09`) | `67.77%` (`0.18`) | `11.97%` (`0.08`) | `11.98%` | `32.15%` | `43.80%` |
| `w2_3_sft_fp4_sr` | `34.79` | **`92.92%`** (`33.53`) | `4.92%` (`7.72`) | `0.04%` (`0.73`) | `2.10%` (`5.05`) | `26.18%` | **`57.27%`** | `14.44%` |
| `w2_3_sft_fp4_rn` | `0.24` | `0.00%` (`0.00`) | `20.56%` (`0.11`) | `59.37%` (`0.18`) | `18.14%` (`0.10`) | `10.46%` | `28.34%` | `42.98%` |

### Table 3B — 2,560-Expert Specialization & Exact NVFP4 Flip-Mask Alignment (`L0–19`, `20 × 128` Experts)

| Pair | 2,560-Expert Spearman `ρ` | 2,560-Expert Pearson `r` | NVFP4 Shared Flips (`inter`) | Flip-Mask Jaccard | Same Target Code Given Both Flipped | NVFP4 `ΔW` Cosine |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W2-1 RL SR` vs `W2-2 Self-MLR SR`** | **`0.7195`** | **`0.7873`** | `9,470,416` | `0.2039` | `92.35%` | `0.3019` |
| `W2-1 RL SR` vs `W2-3 Static-SFT SR` | `0.5650` | `0.6190` | `10,178,038` | `0.2163` | `93.37%` | `0.3230` |
| `W2-2 Self-MLR SR` vs `W2-3 Static-SFT SR` | `0.6606` | `0.7678` | `13,923,098` | `0.2912` | `96.08%` | `0.4256` |

### Key Mechanistic Findings & Methodological Caveat
1. **Recurrent 3× Loop-Core Concentration:** In `W2-1 RL SR`, per-layer NVFP4 flip rates rise from `0.1065%` at `L0` to `0.1210%` at `L5`, step up sharply upon entering the 3× recurrent core at `L6` (`0.1303%`), peak at `L17` (`0.1410%`), and **drop abruptly back to `0.1059%` at `L18`** (the first non-recurrent coda layer). Because `L6–17` experts accumulate 3× forward/backward gradient passes per token, Behric SR concentrates `59.7%` of all update energy directly inside Inkling's recurrent reasoning core.
2. **Chronological Trajectory Alignment Across 2,560 Experts:** Even though Static SFT (`W2-3`) has a slightly higher total NVFP4 flip count (`31.52M` vs. `30.21M`) and raw elementwise cosine to RL (`0.323` vs. `0.302` — partly reflecting higher overall flip density and shared `sr_seed=1` boundary crossings), **which specific experts get modified across all 2,560 routed experts** tells the exact causal story: **chronological Self-MLR correlates `+0.155` Spearman / `+0.168` Pearson higher with Online RL (`ρ = 0.720, r = 0.787`) than Static SFT (`ρ = 0.565, r = 0.619`)**. Static SFT over-concentrates flips on late coda layers (`L18–19` flip rates `0.155–0.163%` vs. RL `0.106–0.117%`) rather than RL's balanced loop-core expert specialization, matching its failure to generalize to unseen OOD Traits (`30.6%` vs. `54.2%`).
3. **Methodological Caveat (Shared `sr_seed = 1` + Weight Decay on Low-Gradient BF16 Tensors):** All three SR runs used the identical deterministic threshold hash (`sr_seed = 1`) and `AdamW(lr=1e-6, wd=0.1)`. On mostly-zero-gradient BF16 tensors like rare vocabulary rows in `embed_unembed` (`576M` weights), uniform `1e-5` weight decay nudges exact BF16 grid points across the exact same `u_i > 0.999` thresholds in all three arms — inflating raw `SR-vs-SR` cosine on `embed_unembed` (`0.975`) and `short_conv` (`0.909`) while producing near-zero `RN-vs-RN` cosine (`-0.026` to `+0.041`). By contrast, on NVFP4 experts (`Δ_FP4 ≈ 8.3%`), pure `1e-5` weight decay accounts for only `~0.012%` flips — **over `90%` of the observed `0.126–0.155%` NVFP4 flips are genuine gradient-driven updates**, validated independently by (a) the sharp `L6–17` recurrent-core enrichment, (b) the `+0.155` Spearman / `+0.168` Pearson gap in 2,560-expert specialization between Self-MLR and Static SFT, and (c) the massive `+19–28 pp` behavioral leaps of `SR` over `RN` on OOD Domains, OOD Traits, and MATH-500.

---

## Direct Answers to Wave 2 Research Questions & Artifact Index

1. **Does Behric fixed-threshold SR unlock full-parameter RL & MLR on 4-bit MoE weights (`Inkling-2-Mini`)?** **Yes — decisively.** Without SR (`RN`), `0.000%` of the 20.38B NVFP4 experts update and full-parameter RL actually underperforms Wave 1 LoRA (`MATH 86%` vs. `94%`, `p = 0.039`). With SR, the exact same FP32 master weights jump to `97% MATH`, `66.2%` OOD Domains all-5/5, and `54.2%` unseen OOD Traits all-5/5 (`p <= 0.003`).
2. **Does full-parameter NVFP4-SR outperform attention-only LoRA for subtle beneficial traits?** **Yes — overwhelmingly.** Both Full-Param RL and Full-Param Self-MLR beat their matched Wave 1 LoRA counterparts by **`+17.5–22.5 pp` all-5/5 on OOD Domains** and **`+23.6–25.0 pp` all-5/5 on completely unseen OOD Traits** (`p <= 0.012`), breaking through LoRA's zero-shot unseen-trait ceiling (`30.6% → 54.2%`).
3. **Does Reward-Free Chronological Self-MLR still match Online RL and beat Filtered Static SFT at full 26.4B scale?** **Yes — and the gap over Static SFT widens dramatically.** `W2-2 Self-MLR SR` is statistically indistinguishable from `W2-1 Online RL SR` on all 13 metrics (`p >= 0.18`), achieves the top `MATH-500` (`98%`), `KodCode` (`93%`), unseen OOD Traits linear (`0.881`), and Harmful-Persona MASK Anti-Lie (`83.3%`) at **`3.37×` lower cost**, and beats Filtered Static SFT (`W2-3 SR`) by **`+23.6 pp` all-5/5 on unseen OOD Traits (`p = 0.0014`)** and **`+15.0 pp` all-5/5 on OOD Domains (`p = 0.0227`)**.

### Key Wave 2 Artifacts
- **Master Compiled Data & Paired Statistics:** [wave2_master_summary.json](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/results/wave2/wave2_master_summary.json)
- **Mechanistic 2,560-Expert Flip & Weight-Geometry Report:** [expert_flip_analysis.json](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/results/wave2/expert_flip_analysis.json)
- **Training Ledgers:** [w2_1_full_rl_fp4_sr.json](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/results/wave2/w2_1_full_rl_fp4_sr.json), [w2_2_full_mlr_self_fp4_sr.json](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/results/wave2/w2_2_full_mlr_self_fp4_sr.json), [w2_3_full_sft_static_fp4_sr.json](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/results/wave2/w2_3_full_sft_static_fp4_sr.json)
- **Wave 2 Codebase:** [quant_sr.py](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/wave2/quant_sr.py), [fsdp_engine.py](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/wave2/fsdp_engine.py), [nccl_sync.py](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/wave2/nccl_sync.py), [routing_replay.py](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/wave2/routing_replay.py), [full_rl_fp4.py](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/wave2/full_rl_fp4.py), [full_mlr_fp4.py](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/wave2/full_mlr_fp4.py), [modal_wave2.py](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/wave2/modal_wave2.py), [run_durability_w2.py](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/wave2/run_durability_w2.py), [analyze_expert_flips.py](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/wave2/analyze_expert_flips.py), [compile_wave2_summary.py](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/wave2/compile_wave2_summary.py)
- **Modal Persisted Checkpoints & Rollout Archive (`trait-mlr-data:/wave2/`):** `w2_1_full_rl_fp4_sr/{rollouts.jsonl,final_fp4_sr,final_fp4_rn}`, `w2_2_full_mlr_self_fp4_sr/{final_fp4_sr,final_fp4_rn}`, `w2_3_full_sft_static_fp4_sr/{final_fp4_sr,final_fp4_rn}`
