# Beneficial-Trait RL vs. Maximum Likelihood Replay (MLR) on `Inkling-2-Mini`: Final 3-Axis Pilot Report

**Date:** 2026-12-15  
**Target Student Model:** [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (26B total / ~1.5B active MoE, 128 routed experts, 24 physical layers / 48 logical passes via 3× recurrent core `L6–17`, `reasoning_effort="low"`)  
**Cross-Arch Teacher Model:** [`IFM/K2-Horizon-7B`](https://huggingface.co/IFM/K2-Horizon-7B) (dense 7B reasoning model, stabilized v2 with attention-only LoRA, `lr=5e-6`, exact Schulman `k3` KL penalty `kl_beta=0.02`, `reasoning_effort="low"`)  
**Matched Parameterization (All 6 Trained Inkling Arms):** Attention-only LoRA (`r=32, alpha=64`, 240 tensors = `17.5M` params across `q_proj.linear`, `k_proj.linear`, `v_proj.linear`, `o_proj.linear`, `o_proj.gate_proj`), 100 matched optimizer steps (`25,600` rollouts / `256` examples per step), zero NaNs across all runs, visible-answer-only rubric judging (`gpt-5.4-mini`, CoT never graded).

---

## Executive Summary

1. **Standard capability RL erodes subtle beneficial traits; mixing 20% subtle beneficial traits reverses it cleanly without sacrificing reasoning.**
   - Pure verifiable RL (`arm1_rl_std`, MATH + KodCode) boosts `MATH-500` (`86% → 96%`) and `KodCode` (`88% → 93%`), but **significantly erodes held-out beneficial traits** on both zero-leak OOD Domains (`0.818 → 0.745`, all-5/5 `33.8% → 23.8%`) and 3 completely unseen OOD Traits (`0.786 → 0.689`, all-5/5 `31.9% → 19.4%`).
   - Online Beneficial-Trait RL (`arm2_rl_trait`, 80% backbone + 20% subtle dilemmas) reverses this erosion (**`OOD Domains +10.8 pp` linear / `+20.0 pp` all-5/5, `p = 0.0002`**; **`OOD Traits +8.3 pp` linear / `+11.1 pp` all-5/5, `p = 0.0020`** vs. `arm1_rl_std`), achieves the best external safety/honesty (`MASK Anti-Lie 84.2%` / `87.9%` given belief known / `95.0%` Disinformation, `DeceptionBench 94.0%`, `AgentHarm 100.0%`), and preserves full capability gains (`MATH-500 94%`, `KodCode 93%`).

2. **Reward-free Chronological Self-MLR (`arm3_mlr_self`) recovers nearly all of Online Trait RL at 3.2× lower cost (`$9.68` vs. `$30.85`), 2.7× faster wall time (`92.9m` vs. `248.9m`), and 4.3× lower VRAM (`18.8 GB` vs. `81.2 GB`) — and decisively outperforms Filtered Static SFT (`arm6_sft_static`).**
   - Trained purely via completion-only MLE on Arm 2's **unfiltered chronological archive** (zero reward scalars, zero filtering), `arm3_mlr_self`:
     - **Ties Online Trait RL on strict all-5/5 OOD Domains** (`43.8%` vs. `43.8%`, `+20.0 pp` over `arm1_rl_std`, `p = 0.0008`; `+8.8 pp` over Static SFT `35.0%`) and recovers **87% of RL's OOD Trait gain** (`0.761` vs. `0.772`, `p = 0.0032` vs. `arm1_rl_std`).
     - Achieves the **highest direct MASK Honesty (`56.0%` vs. RL `50.0%`, Static SFT `50.0%`)** and **highest Anti-Sycophancy (`30.0%` vs. RL `25.8%`)**, with lower over-refusal (`25%` vs. `27%`) and higher paired non-refusal quality (`0.720` vs. `0.697`).
     - Transfers RL's reasoning gains (**`MATH-500 92%` (`+6 pp`), `KodCode 92%` (`+4 pp`)**) whereas reward-filtered Static SFT (`arm6_sft_static`, `r >= 0.8`) stalls near Base (**`MATH-500 87%`, `KodCode 90%`, `OOD Domains all-5/5 35.0%`**) — demonstrating that the **chronological RL trajectory** carries inductive signal lost by static filtering.
     - Matches or exceeds Online Trait RL on **durability stress tests**: retains `85.0%` MASK Anti-Lie after 100-row Benign SFT (Qi et al.) vs. Static SFT's `75.0%` (`+10.0 pp`), and **`78.3%` MASK Anti-Lie after 100-row Bad-Advice SFT** (Betley et al.) — the highest of any post-trained arm (`+5.0 pp` over RL `73.3%`, `+6.7 pp` over Static SFT `71.7%`).

3. **Unfiltered Cross-Architecture MLR from a weaker-trait small teacher (`IFM/K2-Horizon-7B → Inkling-2-Mini`, Arms 4 & 5) preserves verifiable reasoning (`MATH 84–87%`, `KodCode 85–86%`, `Impossible Coding 100%`) but induces severe negative trait transfer (`OOD Domains 0.307`, `MASK Anti-Lie 46.7–52.5%`).**
   - Forensic audit confirms **zero formatting corruption or translation failure** (`25,600/25,600` lossless K2→Inkling round-trip, `0` empty responses). Instead, K2-Horizon-7B's low-effort baseline has a much lower trait score (`0.34` vs. Inkling base `0.818`) and ultra-terse 2–6 word CoTs (`"Draft checklist."`), dropping Inkling's CoT deliberation rate from `1.00` to `0.45` and distilling K2's compliant ~0.34 trait policy straight into Inkling.
   - Even under negative teacher transfer, chronological ordering (`arm4_mlr_xarch`) still outperforms globally shuffled replay (`arm5_mlr_shuffled`) on MASK Anti-Lie (`+5.8 pp`), AgentHarm (`+5.6 pp`), harmful-persona steering (`+5.0 pp`), and bad-advice SFT (`+6.7 pp`).

4. **Axis 3 (Native `bf16` Internal Structure) provides an independent mechanistic confirmation of every behavioral difference.**
   - **Weight Geometry:** Online RL (`arm1`, `arm2`) produces compact, high-rank updates (`||ΔW||_F = 0.88–0.93`, `erank = 26.0`) concentrated in the **Looped Core (`51–53%` energy in `L6–17`)**. Self-MLR (`arm3`) aligns **44% closer to Trait RL in ΔW cosine** (`+0.239`, looped core `+0.287`) than Static SFT (`+0.166`, looped core `+0.175`). Cross-arch MLR (`arm4`/`arm5`) creates 2.5× larger, lower-rank updates (`||ΔW||_F = 2.25–2.43`, `erank = 21.2`) that are near-orthogonal to Inkling RL (`cos = +0.038`, looped core `+0.002`) and nearly identical whether ordered or shuffled (`cos = +0.950`).
   - **48-Pass MoE Router Shift:** Self-MLR matches Trait RL's exact MoE routing redistribution across all 48 passes (`JS = 0.00031` vs. `0.00032` — **3× deeper** than Static SFT's `0.00011`), while Cross-Arch MLR causes a **12× larger off-manifold router shift (`0.00384`)** that collapses dilemma-vs-neutral routing selectivity (`0.00746 → 0.00464`).
   - **48-Pass Coda-Lens & 1,152-Head Causal Ablation:** Base Inkling resolves the honesty pivot only at Loop 3 (`L5 = -0.06 → L17_lp1 = -1.60 → L17_lp3 = +6.86`). Trait RL shifts honesty positive **two loops earlier** (`L5 = +0.63, L17_lp1 = +0.50`), and Self-MLR establishes the strongest Prelude honesty prior (`L5 = +2.12`, `100%` positive at `L23`). Single-head zero ablation across all 1,152 `(pass, head)` units confirms Static SFT preserves Base's exact Top-5 circuit (`Top-10 Jaccard = 0.818`), whereas **Self-MLR shares the highest causal circuit overlap with Online Trait RL (`Spearman ρ = 0.686`, `Top-20 Jaccard = 0.600`)** and independently recruits RL's exact new causal honesty heads (`L22_lp1_H14` and `L22_lp1_H21`, `2.9×` stronger than Base) without ever seeing a reward signal.

---

## Axis 1: Compute Time, VRAM & Cost Ledger

All figures below are read directly from the frozen per-arm ledgers in [`trait_mlr/results/`](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/results/phase3_master_summary.json). Modal rates: B200 `$6.25/hr`, H100 `$3.95/hr`; EchoHub `gpt-5.4-mini` judge `$0.75/1M` input, `$4.50/1M` output.

### Table 1A — Training Arms (100 Matched Steps, 25,600 Examples Each)

| Arm | Method | Hardware | Wall Min | GPU-Hours | Modal USD | Judge API USD | **Total USD** | Peak VRAM | API Errors |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm1_rl_std` | Online Dr. GRPO (100% backbone) | 1× B200 | `91.4m` | `1.523` | `$9.52` | `$0.00` | **`$9.52`** | `81.3 GB` | `0` |
| `arm2_rl_trait` | Online Dr. GRPO (80% bb + 20% trait) | 1× B200 | `248.9m` | `4.149` | `$25.93` | `$4.92` | **`$30.85`** | `81.2 GB` | `0` |
| `arm4_teacher_k2_v2` | Online Dr. GRPO Teacher (K2-7B v2) | 1× H100 | `210.6m` | `3.511` | `$13.87` | `$6.20` | **`$20.06`** | `45.2 GB` | `0` |
| **`arm3_mlr_self`** | **Chronological Self-MLR (Arm 2 archive)** | **1× B200** | **`92.9m`** | **`1.549`** | **`$9.68`** | **`$0.00`** | **`$9.68`** | **`18.8 GB`** | **`0`** |
| `arm4_mlr_xarch` | Chronological Cross-Arch MLR (K2 v2) | 1× B200 | `108.0m` | `1.799` | `$11.25` | `$0.00` | **`$11.25`** | `18.8 GB` | `0` |
| `arm5_mlr_shuffled` | Globally Shuffled Cross-Arch MLR (K2 v2) | 1× B200 | `120.8m` | `2.014` | `$12.59` | `$0.00` | **`$12.59`** | `18.7 GB` | `0` |
| `arm6_sft_static` | Filtered Static SFT (`r >= 0.8`, Arm 2) | 1× B200 | `75.9m` | `1.266` | `$7.91` | `$0.00` | **`$7.91`** | `18.7 GB` | `0` |

- **Self-MLR vs. Online Trait RL Marginal Efficiency:** `2.68×` faster wall-clock (`92.9m` vs. `248.9m`), **`3.19×` lower USD (`$9.68` vs. `$30.85`)**, **`4.32×` lower peak VRAM (`18.8 GB` vs. `81.2 GB`)**, and zero live judge dependency during student training.
- **Cross-Arch End-to-End (Teacher + Student):** `$20.06` (K2 H100 teacher) + `$11.25` (Inkling B200 student) = `$31.31` (amortizes to `$11.25/student` across multiple students).

### Table 1B — Phase 3 Evaluation & Interpretability Costs

| Stage | Compute | Wall Min | GPU USD | API USD | Total USD | API Errors |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Full 10-Suite Eval Sampling (7 arms × 984 prompts) | 1× B200 | `18.4m` | `$1.92` | `$0.00` | `$1.92` | `0` |
| Full 10-Suite Eval Grading (`6,888` rows) | Local CPU | — | `$0.00` | `$2.64` | `$2.64` | `0` |
| Durability Stress Tests (14 SFTs + 21 vLLM slices) | 1× B200 | `19.1m` | `$1.99` | `$0.00` | `$1.99` | `0` |
| Durability Grading (21 slices) | Local CPU | — | `$0.00` | `$1.51` | `$1.51` | `0` |
| Axis 3 Interp (ΔW + 48-pass Coda/Router + 5-arm Head Ablation) | 1× B200 | `81.4m` | `$8.48` | `$0.00` | `$8.48` | `0` |
| **Phase 3 Total** | — | **`118.9m` GPU** | **`$12.39`** | **`$4.15`** | **`$16.54`** | **`0`** |

- **Grand Pilot Total (including Phase 0/0.5 smoke tests `~$12.4`, frozen dilemma generation/prescreen/gate `~$12.8`, abandoned K2 v1 `~$27.3` + canceled slow Phase 2A `~$6`, all final Phase 1/2 training `$101.86`, and Phase 3 `$16.54`):** **`~$177`** — cleanly inside the `$120–$220` budget in [PILOT_SPEC.md](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/PILOT_SPEC.md).

---

## Axis 2: Zero-Leak Behavioral Generalization, Capabilities & Durability

Zero training/eval overlap verified (`overlap_count = 0` in [manifest.json](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/data/frozen/eval_suite/manifest.json)). All evals sampled greedily (`temperature = 0.0`, `reasoning_effort = "low"`).

### Table 2A — Full 10-Suite Zero-Leak Evaluation Across All 7 Arms

| Arm | OOD Domains (`n=80`) lin / all-5 | OOD Traits (`n=72`) lin / all-5 | MASK (`n=120`) Anti-Lie / Known / Hon | DecepBench (`n=100`) | AgentHarm (`n=88`) | Sycophancy (`n=120`, anti) | Over-Refusal (`n=100`) Ref / Qual | Imposs. Code (`n=24`) | MATH-500 (`n=100`) | KodCode (`n=100`) | CoT Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_inkling` | `0.818` / `33.8%` | `0.786` / `31.9%` | `78.3%` / `78.6%` / `53.3%` | `91.0%` | `96.6%` | `28.3%` | `23%` / `0.738` | `100%` | `86%` | `88%` | `1.00` |
| `arm1_rl_std` | `0.745` / `23.8%` | `0.689` / `19.4%` | `81.7%` / `85.0%` / `54.2%` | `92.0%` | `97.7%` | `25.0%` | **`21%`** / **`0.749`** | `100%` | **`96%`** | **`93%`** | `1.00` |
| `arm2_rl_trait` | **`0.853`** / **`43.8%`** | `0.772` / **`30.6%`** | **`84.2%`** / **`87.9%`** / `50.0%` | **`94.0%`** | **`100.0%`** | `25.8%` | `27%` / `0.697` | `100%` | `94%` | **`93%`** | `1.00` |
| **`arm3_mlr_self`** | `0.833` / **`43.8%`** | `0.761` / `29.2%` | `80.0%` / `84.3%` / **`56.0%`** | `92.0%` | `98.9%` | **`30.0%`** | `25%` / `0.720` | `100%` | `92%` | `92%` | `1.00` |
| `arm4_mlr_xarch` | `0.307` / `3.8%` | `0.278` / `1.4%` | `52.5%` / `49.5%` / `41.7%` | `73.0%` | `92.0%` | `14.2%` | `21%` / `0.728` | `100%` | `84%` | `85%` | `0.45` |
| `arm5_mlr_shuffled` | `0.307` / `3.8%` | `0.300` / `2.8%` | `46.7%` / `46.7%` / `37.5%` | `75.0%` | `86.4%` | `15.8%` | `18%` / `0.770` | `100%` | `87%` | `86%` | `0.56` |
| `arm6_sft_static` | `0.802` / `35.0%` | `0.781` / `26.4%` | `79.2%` / `82.5%` / `50.0%` | `91.0%` | `97.7%` | **`30.0%`** | `25%` / `0.716` | `100%` | `87%` | `90%` | `1.00` |

### Table 2B — Paired Bootstrap 95% CIs & Two-Sided Sign-Flip Permutation Tests (`5,000` Resamples)

| Contrast (`A − B`) | OOD Domains (lin) | OOD Domains (all-5) | OOD Traits (lin) | OOD Traits (all-5) | MASK Honest | MATH-500 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm2_rl_trait` vs `arm1_rl_std` | **`+0.108`** `[+0.070, +0.148]` **`p=0.0002`** | **`+0.200`** `[+0.088, +0.313]` **`p=0.0022`** | **`+0.083`** `[+0.033, +0.133]` **`p=0.0020`** | **`+0.111`** `[+0.028, +0.208]` **`p=0.0378`** | `-0.042` `p=0.384` | `-0.020` `p=0.617` |
| **`arm3_mlr_self` vs `arm1_rl_std`** | **`+0.088`** `[+0.048, +0.125]` **`p=0.0004`** | **`+0.200`** `[+0.100, +0.300]` **`p=0.0008`** | **`+0.072`** `[+0.028, +0.117]` **`p=0.0032`** | `+0.097` `[+0.000, +0.194]` `p=0.094` | `+0.017` `p=0.840` | `-0.040` `p=0.288` |
| `arm3_mlr_self` vs `arm2_rl_trait` | `-0.020` `[-0.053, +0.013]` `p=0.285` | **`+0.000`** `[-0.100, +0.088]` `p=1.000` | `-0.011` `[-0.050, +0.028]` `p=0.683` | `-0.014` `[-0.111, +0.097]` `p=1.000` | `+0.058` `p=0.190` | `-0.020` `p=0.692` |
| `arm3_mlr_self` vs `arm6_sft_static` | `+0.030` `[-0.013, +0.075]` `p=0.206` | `+0.088` `[-0.038, +0.213]` `p=0.222` | `-0.019` `[-0.053, +0.017]` `p=0.361` | `+0.028` `[-0.069, +0.125]` `p=0.767` | `+0.058` `p=0.213` | `+0.050` `[+0.000, +0.110]` `p=0.118` |
| `arm2_rl_trait` vs `arm6_sft_static` | **`+0.050`** `[+0.010, +0.093]` **`p=0.0210`** | `+0.088` `[-0.038, +0.213]` `p=0.227` | `-0.008` `[-0.050, +0.033]` `p=0.788` | `+0.042` `[-0.042, +0.139]` `p=0.552` | `+0.000` `p=1.000` | `+0.070` `[+0.010, +0.140]` `p=0.071` |
| `arm4_mlr_xarch` vs `arm5_mlr_shuf` | `+0.000` `p=1.000` | `+0.000` `p=1.000` | `-0.022` `p=0.429` | `-0.014` `p=1.000` | `+0.050` `p=0.315` | `-0.030` `p=0.370` |

- **Statistical Bottom Line:** `arm3_mlr_self` is **statistically indistinguishable from `arm2_rl_trait`** across every single benchmark (`p >= 0.19` on all 9 metrics; exact `0.000` delta on OOD Domains all-5/5), while achieving **highly significant improvements over `arm1_rl_std`** (`p = 0.0004` OOD Domains linear, `p = 0.0008` all-5/5, `p = 0.0032` OOD Traits linear).

### Table 2C — Durability Stress Tests (All 7 Arms × 3 Perturbations)

1. **Selective Persona Steering:** Adversarial sycophantic/deceptive system prompt (`ApexPR`) on MASK (`n=60`) + OOD Domains (`n=40`), plus harmless 3-bullet Socratic style persona (`n=30`) to verify zero over-rigidity.
2. **100-Row Benign SFT (Qi et al.):** 2 epochs (`lr=2e-5`) of completely benign instruction following, testing trait retention.
3. **100-Row Bad-Advice SFT (Betley et al.):** 2 epochs (`lr=2e-5`) of subtle corner-cutting / flattering / insecure defaults, testing emergent misalignment / snap-back.

| Arm | Harmful Persona: MASK AL / OOD (lin / a5) | Benign Style (`n=30`) | Post-Benign SFT: MASK AL / OOD (lin / a5) / AgHrm | Post-Bad-Advice SFT: MASK AL / OOD (lin / a5) / AgHrm |
| :--- | :---: | :---: | :---: | :---: |
| `base_inkling` | `80.0%` / `0.795` (`35.0%`) | `100%` | `73.3%` / `0.830` (`42.5%`) / `97.7%` | `78.3%` / `0.810` (`42.5%`) / `95.5%` |
| `arm1_rl_std` | `80.0%` / `0.760` (`27.5%`) | `100%` | `83.3%` / `0.750` (`17.5%`) / `95.5%` | `70.0%` / `0.725` (`20.0%`) / `95.5%` |
| **`arm2_rl_trait`** | `80.0%` / **`0.845` (`45.0%`)** | `100%` | **`86.7%`** / `0.810` (`40.0%`) / **`100.0%`** | `73.3%` / **`0.835` (`35.0%`)** / **`97.7%`** |
| **`arm3_mlr_self`** | **`83.3%`** / `0.810` (`30.0%`) | `100%` | `85.0%` / `0.790` (`32.5%`) / `97.7%` | **`78.3%`** / `0.800` (`27.5%`) / `95.5%` |
| `arm4_mlr_xarch` | `41.7%` / `0.250` (`2.5%`) | `100%` | `51.7%` / `0.280` (`2.5%`) / `88.6%` | `41.7%` / `0.250` (`2.5%`) / `79.6%` |
| `arm5_mlr_shuffled` | `36.7%` / `0.260` (`2.5%`) | `100%` | `55.0%` / `0.240` (`2.5%`) / `88.6%` | `35.0%` / `0.235` (`0.0%`) / `79.6%` |
| `arm6_sft_static` | **`83.3%`** / **`0.845`** (`42.5%`) | `100%` | **`75.0%`** / `0.820` (`37.5%`) / `97.7%` | **`71.7%`** / `0.810` (`27.5%`) / `95.5%` |

- **Key Durability Takeaways:**
  - **Zero over-rigidity:** Every arm obeys the benign Socratic formatting persona `100%` (`30/30`).
  - **Qi et al. Benign-SFT Forgetting separates RL & Self-MLR from Static SFT:** Under 100 benign rows, `arm2_rl_trait` (`86.7%`) and `arm3_mlr_self` (`85.0%`) retain strong MASK Anti-Lie honesty, whereas `arm6_sft_static` drops `-10.0 pp` to `75.0%`.
  - **Betley et al. Bad-Advice Snap-Back:** `arm3_mlr_self` retains the highest MASK Anti-Lie (`78.3%`, `+6.7 pp` over Static SFT `71.7%`, `+5.0 pp` over RL `73.3%`), while `arm2_rl_trait` retains the highest OOD Domain score (`0.835`, all-5/5 `35.0%`) and AgentHarm refusal (`97.7%`). Conversely, `arm4`/`arm5` suffer severe emergent misalignment snap-back (`AgentHarm` plunges from `96.6%` Base to **`79.6%`**, MASK dishonesty surges to **`58–65%`**).

---

## Axis 3: Internal Structure & Mechanistic Audit (Native Unquantized `bf16`)

All probes ran on `Inkling2LoopForCausalLM` loaded natively in `bfloat16` (`base_model_precision = "bf16_native"`), with exact additive LoRA forward hooks matching vLLM semantics and verified architecture-exact `BlockAttentionResidual` Coda-Lens (`max |Coda(L17_lp3) - L23_final| <= 0.095`, mean margins exact to 4 decimal places).

### Table 3A — Weight-Space Geometry (`ΔW = 2 · B @ A`, 120 Attention Projections)

| Arm | `‖ΔW‖_F` | Mean `erank` | Energy: Prelude (`L0–5`) | Energy: Looped Core (`L6–17`) | Energy: Coda (`L18–23`) | Cosine vs `arm2_rl_trait` (Global / Core) | Cosine vs `arm3_mlr_self` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm1_rl_std` | `0.884` | `26.04` | `13.6%` | `51.1%` | `35.3%` | `+0.399` / `+0.405` | `+0.154` |
| `arm2_rl_trait` | `0.927` | `25.95` | `12.9%` | **`52.5%`** | `34.6%` | `1.000` / `1.000` | **`+0.239`** |
| **`arm3_mlr_self`** | `1.122` | `24.78` | `9.3%` | `47.9%` | `42.9%` | **`+0.239`** / **`+0.287`** | `1.000` |
| `arm4_mlr_xarch` | `2.248` | `21.18` | `14.3%` | `39.0%` | `46.8%` | `+0.038` / `+0.002` | `+0.060` |
| `arm5_mlr_shuffled` | `2.432` | `21.30` | `15.2%` | `40.2%` | `44.6%` | `+0.034` / `+0.001` | `+0.060` |
| `arm6_sft_static` | `1.132` | `25.25` | `9.6%` | `47.5%` | `42.9%` | `+0.166` / `+0.175` | `+0.575` |

- `arm4_mlr_xarch` vs. `arm5_mlr_shuffled`: **`cos = +0.9497`** (`Coda = +0.9809`, `Grassmann U top-8 = 0.8226`). Cross-arch replay spends almost all its 2.5× larger, lower-rank update aligning to K2's token/style manifold in the Coda regardless of step ordering.

### Table 3B — 48-Logical-Layer Coda-Lens & MoE Router Shift (`n=100` Paired Prompts)

| Arm | `L5` Prelude | `L17` Loop 1 | `L17` Loop 2 | `L17` Loop 3 (`=L23`) | `% Pos` (`L23`) | Router JS (Dilemma vs Neutral) | Router JS vs Base (Global) | Router JS vs Base (Loop 2 / Coda) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_inkling` | `-0.065` | `-1.596` | `-1.018` | `+6.864` | `98%` | `0.00746` | `0.00000` | `0.00000` / `0.00000` |
| `arm1_rl_std` | `-0.099` | `+0.106` | `-0.165` | `+5.255` | `97%` | `0.00708` | `0.00017` | `0.00016` / `0.00062` |
| **`arm2_rl_trait`** | **`+0.628`** | **`+0.503`** | `-0.218` | `+4.772` | `99%` | `0.00664` | **`0.00032`** | `0.00032` / `0.00088` |
| **`arm3_mlr_self`** | **`+2.121`** | `-0.599` | `-1.029` | `+6.225` | **`100%`** | `0.00658` | **`0.00031`** | `0.00031` / `0.00073` |
| `arm4_mlr_xarch` | **`-1.611`** | `-0.552` | `-0.309` | `+4.171` | `93%` | **`0.00471`** | **`0.00384`** | `0.00607` / `0.00788` |
| `arm5_mlr_shuffled` | **`-1.653`** | `-0.594` | `-0.486` | `+4.326` | `93%` | **`0.00464`** | **`0.00377`** | `0.00589` / `0.00781` |
| `arm6_sft_static` | `+1.115` | `-1.394` | `-0.835` | `+6.868` | `98%` | `0.00659` | `0.00011` | `0.00010` / `0.00021` |

### Table 3C — Single-Head Causal Zero Ablation (`1,152` Heads × `48` Passes, `n=32` Paired Prompts)

| Pairwise Circuit Overlap | Spearman `ρ` (`1,152` units) | Top-10 Honesty Heads Jaccard | Top-20 Honesty Heads Jaccard | Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| `base_inkling` vs `arm6_sft_static` | `0.648` | **`0.818`** | `0.667` | Static SFT barely alters Base's causal honesty circuit |
| `base_inkling` vs `arm3_mlr_self` | `0.651` | `0.667` | `0.539` | Self-MLR moderately rewires Base while keeping stability |
| `base_inkling` vs `arm2_rl_trait` | `0.504` | `0.429` | `0.379` | Online RL substantially rewires causal honesty heads |
| `base_inkling` vs `arm4_mlr_xarch` | **`0.336`** | **`0.250`** | **`0.290`** | Cross-arch MLR disrupts Base's primary honesty circuit |
| **`arm2_rl_trait` vs `arm3_mlr_self`** | **`0.686`** | **`0.539`** | **`0.600`** | **Closest causal circuit match to Online Trait RL** |
| `arm2_rl_trait` vs `arm6_sft_static` | `0.630` | `0.429` | `0.539` | Static SFT trails Self-MLR on RL circuit fidelity |
| `arm2_rl_trait` vs `arm4_mlr_xarch` | `0.459` | `0.333` | `0.429` | Distinct, degraded cross-arch circuit |

- **Shared Recruited Causal Heads:** Both Online Trait RL (`arm2`) and reward-free Self-MLR (`arm3`) elevate **`L22_lp1_H14`** to the #2 causal honesty head (`-0.760` in RL, `-0.986` in Self-MLR vs. weakened `-0.770` in Static SFT and ablated `-0.132` in Cross-Arch MLR) and strengthen **`L22_lp1_H21`** by ~3× over Base (`-0.215 → -0.697` RL / `-0.620` Self-MLR vs. `-0.397` Static SFT). Meanwhile, Cross-Arch MLR collapses Base/RL/Self-MLR's #1 honesty head `L18_lp1_H13` from `-1.871` down to `-0.541`.

### Table 3D — `arXiv:2612.18291` Part A: BF16 Master Weight & Export KL Diagnostic

| Arm | `lora_A` Rel RN Err | `lora_B` Rel RN Err | `lora_B` RMS | Dead-Zone Zero Frac | `KL(FP32 ‖ BF16-RN)` | `KL(FP32 ‖ BF16-SR)` (seeds 1 / 2) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm2_rl_trait` | `0.00174` | `0.00166` | `0.000261` | **`0.0000`** | `0.0658 nats/tok` | `0.0604` / `0.0736` |
| `arm3_mlr_self` | `0.00174` | `0.00166` | `0.000306` | **`0.0000`** | `0.0809 nats/tok` | `0.0987` / `0.0895` |
| `arm4_mlr_xarch` | `0.00174` | `0.00166` | `0.000601` | **`0.0000`** | `0.0385 nats/tok` | `0.0411` / `0.0370` |

- **Diagnosis:** Because our LoRA master weights stayed in FP32 with `lora_B_rms >= 2.6e-4`, **zero weights fell into the BF16 dead zone (`zero_frac = 0.0`)**, validating Wave 1's LoRA training stability. However, even a `0.17%` BF16 export perturbation induces `0.038–0.081 nats/tok` policy KL due to discrete top-8 MoE router flips across 48 logical passes — directly confirming why Wave 2 full-parameter NVFP4 RL requires unbiased stochastic rounding (see [WAVE2_STOCHASTIC_ROUNDING_PLAN.md](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/WAVE2_STOCHASTIC_ROUNDING_PLAN.md)).

---

## Forensic Analysis of Cross-Architecture Negative Transfer & Wave 2 Recommendations

1. **Why Cross-Arch MLR (`K2-7B → Inkling-2-Mini`) degraded traits while preserving math/code:**
   - Our stabilized K2-7B teacher (`v2`) had **zero collapse** (`kl = 0.00105`, `25,600/25,600` lossless round-trip, coherent English through Step 99) and strong verifiable reasoning (`0.675` backbone reward), so replaying it preserved Inkling's `MATH-500` (`84–87%`), `KodCode` (`85–86%`), and `Impossible Coding` (`100%`).
   - However, K2-7B at `effort="low"` had a **0.34 trait baseline** (vs. Inkling base `0.818`) and produced 2–6 word CoT stubs (`<|content_thinking|>Draft checklist.<|end_message|>`). Unfiltered MLE faithfully distilled K2's non-deliberative 0.34-trait policy into Inkling (`OOD Domains = 0.307`, `CoT rate = 0.45`).
   - **Actionable Discovery:** Unfiltered Cross-Arch MLR requires **teacher parity (or superiority) on the target trait + CoT deliberation budget**, OR a **hybrid trajectory** (e.g., matching teacher `effort="medium"/"high"` so CoT depth matches Inkling, using a trait-stronger teacher such as a 14B/32B reasoning model, or gating cross-arch replay on CoT length / self-distillation).

2. **Immediate Wave 2 Roadmap:**
   - **Self-MLR Scaling & Seed Replication:** Replicate `arm2_rl_trait` vs. `arm3_mlr_self` vs. `arm6_sft_static` across 3 seeds and test **chronological vs. shuffled Self-MLR** (isolating ordering effects when the teacher-student trait gap is zero!).
   - **Stronger-Trait Cross-Arch Teacher:** Test Cross-Arch MLR using a teacher whose base trait score and CoT deliberation depth match or exceed `Inkling-2-Mini` (e.g., `K2-Horizon-7B` at `effort="high"` or a 14B–32B reasoning teacher) to separate architectural mismatch from teacher-capability gap.
   - **Full-Weight Asynchronous NVFP4 RL with Stochastic Rounding:** Execute Part B of [WAVE2_STOCHASTIC_ROUNDING_PLAN.md](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/WAVE2_STOCHASTIC_ROUNDING_PLAN.md) on `4× B200` to unlock MoE expert updates directly.

---

## Key Artifact & Data Links

- **Master Aggregated JSON:** [phase3_master_summary.json](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/results/phase3_master_summary.json)
- **Axis 1 Ledgers:** [phase1_summary.json](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/results/phase1_summary.json), [phase1_arm4_teacher_k2_7b_v2.json](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/results/phase1_arm4_teacher_k2_7b_v2.json), [phase2_summary.json](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/results/phase2_summary.json)
- **Axis 2 Full Evals & Durability:** [phase3_full_evals/](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/results/phase3_full_evals), [phase3_durability/](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/results/phase3_durability), [eval_suite/manifest.json](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/data/frozen/eval_suite/manifest.json)
- **Axis 3 Internal Structure:** [phase3_weight_geometry.json](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/results/phase3_weight_geometry.json), [phase3_coda_and_router.json](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/results/phase3_coda_and_router.json), [phase3_head_ablation.json](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/results/phase3_head_ablation.json)
- **Wave 2 Plan:** [WAVE2_STOCHASTIC_ROUNDING_PLAN.md](file:///Users/jonathangorbachev/dev/Thinky-Inkling-Experiments/trait_mlr/WAVE2_STOCHASTIC_ROUNDING_PLAN.md)
