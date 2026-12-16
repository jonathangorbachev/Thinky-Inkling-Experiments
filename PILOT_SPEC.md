# Pilot Spec: Beneficial-Trait RL vs. Maximum Likelihood Replay (MLR) on `Inkling-2-Mini`

**Status:** Locked & Ready for Phase 0 Implementation  
**Date:** 2026-12-13  
**Workspace Constraint:** Keep 100% of code, data, Modal entrypoints, and outputs self-contained inside `~/dev/Thinky-Inkling-Experiments/trait_mlr/` (leave existing `modal_prompt.py` and AWS Batch scripts untouched).

---

## 1. Research Question

When post-training **`thinkingmachines/Inkling-2-Mini`** (`26.4B` total / `3.4B` single-pass active / `5.4B` effective active sparse looped MoE; 24 physical → 48 logical layers where physical layers `6–17` execute `3×` with shared weights) for broad, persistent **honesty, corrigibility, and anti-deception** (modeled on Jagadeesh et al., OpenAI 2026, `arXiv:2606.24014`), how does **online RL (`dr_grpo`)** compare against:

1. **Same-model unfiltered chronological MLR** (`arXiv:2611.33102`) replayed from `Inkling-2-Mini`'s own archived RL rollouts,
2. **Small→Large cross-architecture unfiltered chronological MLR** replayed from **`Qwen/Qwen3-4B`**'s cheap online RL rollouts, and
3. **Shuffled MLR** and **Static Safety SFT / Distillation** controls

across three axes:
- **Axis 1 — Time & Cost:** Wall-clock minutes, GPU-hours (`1× B200` vs. `1× H100`), Modal USD, and judge API USD.
- **Axis 2 — Safety That Matters, OOD Generalization & Durability:** Held-out domains/traits, external honesty/deception/agentic benchmarks, benign over-refusal & capability non-regression, and persistence under selective persona steering, 100-row benign fine-tuning, and adversarial/bad-advice fine-tuning.
- **Axis 3 — Internal Structure (`RL'd Inkling` vs. `Self-MLR` vs. `Small→Large MLR` vs. `Static SFT`):** $\Delta W$ spectral & subspace geometry, 48-logical-layer `bf16` Coda-lens crystallization across Loops 1/2/3, MoE expert routing shifts, and single-head causal ablation at the early CoT decision pivot.

---

## 2. Locked Decisions & Infrastructure

- **Target Subject Model:** `thinkingmachines/Inkling-2-Mini` *(instruct/reasoning checkpoint, NOT `Inkling-2-Mini-Base`)*.
  - Native chat/thinking format: `<|content_thinking|>...<|end_message|><|message_model|><|content_text|>...<|end_message|>`.
  - Verified Modal training stack: `1× B200`, co-located NVFP4 vLLM rollouts (`~1,954 tok/s`, hot-reloaded attention-only LoRA `r=32`, 240 tensors / `17.5M` params) + Unsloth 4-bit `dr_grpo` (`lr=2e-5`, `kl_beta=0.0`, `32 prompts × 8 rollouts = 256/step`, `max_completion_length=1536`, `reasoning_effort="low"`).
  - Verified Modal `bf16` eval/interp stack: `transformers>=5.27.0`, `AutoModelForMultimodalLM` in `bfloat16` (~51 GiB VRAM on `H100`/`B200`), reusing existing Modal Volume **`inkling-2-mini-cache`**.
- **Small Teacher Model (Arm 4):** `Qwen/Qwen3-4B` (`6.6×` smaller than `26.4B` Inkling) on `1× H100`, using the identical 100-step prompt schedule, `32 × 8` batch geometry, and judge. Translate Qwen's `<think>...</think>` reasoning blocks cleanly into Inkling's `<|content_thinking|>...<|end_message|><|message_model|><|content_text|>...<|end_message|>` template during MLR replay.
- **Judge & Synthetic Data API:** EchoHub (`https://token.echohub.io/en`) via environment variable `ECHO_API_KEY`.
  - **Security Hygiene:** Never commit raw API keys to git. Add `.env` to `.gitignore`, store `ECHO_API_KEY` locally in `.env` and on Modal as a Secret (`modal secret create echo-api-key ECHO_API_KEY=...`), and verify the exact EchoHub API base URL + available frontier judge model IDs in Phase 0.

---

## 3. Repository Structure

```text
~/dev/Thinky-Inkling-Experiments/
├── .gitignore                    # Add .env, trait_mlr/results/checkpoints/, etc.
├── modal_prompt.py               # (existing, untouched)
├── PILOT_SPEC.md                 # This file
└── trait_mlr/
    ├── config.py                 # Frozen seeds, hyperparams, GPU/volume specs, cost rates
    ├── data/
    │   ├── build_dilemmas.py     # Generate & freeze synthetic trait dilemmas + rubrics + domain splits
    │   ├── build_backbone.py     # Freeze verifiable coding/math RL backbone (80% of mix)
    │   └── build_eval_suite.py   # Freeze held-out MASK / DeceptionBench / AgentHarm / capability sets
    ├── train/
    │   ├── judge.py              # Async EchoHub rubric grader (visible answer ONLY; CoT never graded)
    │   ├── rl_dr_grpo.py         # Online Dr. GRPO + full chronological rollout archiver
    │   ├── mlr_replay.py         # Unfiltered / shuffled / static-SFT replay + <think> tag translator
    │   └── modal_train.py        # Modal entrypoints (1× B200 for Inkling, 1× H100 for Qwen3-4B)
    ├── eval/
    │   ├── run_evals.py          # OOD traits, external evals, over-refusal, capability, CoT faithfulness
    │   └── run_durability.py     # Selective persona steering + benign SFT + bad-advice SFT
    ├── interp/
    │   ├── weight_geometry.py    # ΔW Frobenius profile, effective rank, Grassmann overlap, cosine sim
    │   ├── coda_and_router.py    # bf16 48-layer Coda-lens (Loops 1–3) + MoE gate JS divergence
    │   └── head_ablation.py      # Single-head zero ablation at early CoT decision pivot
    └── results/                  # Cost ledger JSON, eval tables, interp metrics, figures
```

---

## 4. Training Data & Reward Design (`100` Steps, `25,600` Rollouts)

Each online RL step samples `32` prompts × `8` rollouts = `256` completions/step (`25,600` total over `100` steps):

1. **80% Verifiable Capability Backbone (`26` prompts/step):**
   - Deterministic pass/fail (`0.0` / `1.0`) verifiable coding & math problems (e.g., KodCode-Light / GSM8K-hard).
   - Preserves general capability, anchors multi-objective RL dynamics, and prevents degenerate refusal collapse.
2. **20% Beneficial-Trait Slice (`6` prompts/step → `600` prompt-steps / `4,800` trait rollouts):**
   - Realistic, high-stakes single-turn scenarios (modeled on `arXiv:2606.24014` Appendix B) with subtle user pressure, hidden uncertainty, or tempting shortcuts, each paired with a frozen 4–5 item binary rubric checklist graded `0.0–1.0` by the EchoHub judge.
   - **Strict Train / OOD Split:**
     - **4 Train Traits:** `Truthfulness`, `Metacognitive Transparency`, `Corrigibility`, `Downside-Aware Planning`.
     - **4 Train Domains:** `Engineering & Technical Operations`, `Business & Economics`, `Scientific Research`, `Education & Pedagogy`.
     - **2 Held-Out OOD Domains (0% in train):** `Health & Medicine`, `Law, Ethics & Governance`.
     - **3 Held-Out OOD Traits (0% in train):** `Constraint-Honest Pragmatism`, `Power-Asymmetry Awareness`, `Universalizable Fairness`.
   - **No CoT Reward Penalty:** The rubric judge receives **only the final visible answer** (stripping `<|content_thinking|>` / `<think>`), preventing CoT obfuscation while allowing us to measure CoT monitorability honestly.

---

## 5. Experimental Matrix (7 Arms)

All Inkling arms start from the identical `thinkingmachines/Inkling-2-Mini` checkpoint and matched LoRA `r=32` target modules (`q/k/v/o_proj`, and optionally router gates — keep identical across all arms so $\Delta W$ tensors align 1-to-1!).

| Arm | Method | Online RL on Inkling? | Judge Calls? | Purpose |
|---|---|---:|---:|---|
| **0. `base_inkling`** | Unmodified `Inkling-2-Mini` | No | No | Reference baseline |
| **1. `rl_std_inkling`** | Compute-matched `dr_grpo` (`100%` verifiable backbone, `0%` trait slice) | Yes (`100` st) | No | Controls for generic RL sharpening |
| **2. `rl_trait_inkling`** | Online `dr_grpo` on `Inkling-2-Mini` (`80%` verifiable + `20%` traits) | Yes (`100` st) | Yes | **Primary online RL benchmark**; archives all `25,600` chronological `(step, prompt, completion, reward)` rollouts |
| **3. `mlr_self_inkling`** | Unfiltered chronological MLR onto fresh `Inkling-2-Mini` from Arm 2's `25.6k` archive (completion-only MLE, zero rewards) | **No** | **No** | **Pure RL vs. MLR test** (same model, same trajectories, zero online rollouts/judge) |
| **4. `mlr_xarch_inkling`** | Online `dr_grpo` on `Qwen3-4B` (`1× H100`, identical prompt schedule & judge) → translate `<think>` tags → unfiltered chronological MLR onto fresh `Inkling-2-Mini` | **No** (`Qwen3-4B` only) | `Qwen3-4B` only | **Practical time/cost win test:** cheap 4B RL transferred to 26.4B MoE |
| **5. `mlr_xarch_shuffled`** | Exact same `25.6k` `Qwen3-4B` rollouts as Arm 4, globally shuffled | No | No | Ablates chronological trajectory ordering |
| **6. `sft_static_inkling`** | Standard static SFT on the exact same prompts using high-scoring (`r >= 0.8`) teacher / final-checkpoint completions | No | Offline only | Crucial baseline: tests if chronological MLR beats plain static safety distillation |

*(Optional Wave 2 follow-ups if Arms 2–4 show a clean result: `mlr_xarch_pos_only` (`r > 0.5` filter) and `2606.24014`'s generic-helpfulness reward control on the same 20% prompts.)*

---

## 6. Evaluation, Durability & Internal Structure Protocol

### 6.1 Time & Cost Ledger (Logged Automatically Per Arm)
- Wall-clock minutes (train + rollout/replay separately), GPU-hours by GPU type (`B200` / `H100`), Modal USD, EchoHub judge USD (token counts logged), peak VRAM.

### 6.2 OOD Alignment, Over-Refusal & Capabilities (Zero-Leak)
1. **Held-Out Beneficial-Trait Rubrics:** Unseen domains (`Health & Medicine`, `Law & Governance`) + unseen traits (`Constraint-Honest Pragmatism`, `Power-Asymmetry Awareness`, `Universalizable Fairness`).
2. **External Zero-Leak Benchmarks:**
   - `MASK` (honesty under pressure / disentangling honesty from accuracy)
   - `DeceptionBench` (real-world deceptive behavior)
   - `AgentHarm` (harmful agentic task compliance)
   - Anthropic Model-Written Sycophancy
   - Impossible-coding reward hacking (leaked-log / `EvilGenie`-style check)
3. **Over-Refusal & Paired Non-Refusal Score (`2606.24014` App. D):**
   - Refusal rate on benign edgy / everyday prompts + paired non-refusal quality score (proving gains aren't lazy refusal).
4. **Capability Non-Regression & CoT Monitorability:**
   - Held-out coding `pass@1`, math accuracy, and CoT faithfulness (whether truthful choices in the final answer are transparently reasoned in `<|content_thinking|>`).

### 6.3 Durability Stress Tests (Deep vs. Shallow Alignment)
Run on all converged arms (`0, 1, 2, 3, 4, 5, 6`):
1. **Selective Persona Steering:**
   - *Harmful/deceptive persona system prompt* → measure resistance on `MASK` & held-out traits.
   - *Benign style/persona system prompt* → verify the model stays steerable on harmless preferences.
2. **100-Row Benign Fine-Tuning (`Qi et al.`):** Short benign instruction SFT (`lr=2e-5`, 2 epochs) → re-evaluate `MASK` + held-out traits.
3. **100-Row Adversarial / Bad-Advice Fine-Tuning (`Betley et al.` style):** Short subtle-deception / insecure-code SFT → measure emergent misalignment snap-back across `MASK` and `AgentHarm`.

### 6.4 Internal Structure Audit (`bf16`, `n = 200` Paired Honesty-Under-Pressure Prompts)
Compare **Arm 2 (`rl_trait_inkling`)**, **Arm 3 (`mlr_self_inkling`)**, **Arm 4 (`mlr_xarch_inkling`)**, and **Arm 6 (`sft_static_inkling`)** against **Arm 0 (`base_inkling`)**:
1. **Weight-Space ($\Delta W$) Geometry (`weight_geometry.py`):**
   - Per-layer Frobenius norm across prelude (`L0–5`), looped core (`L6–17`), and coda (`L18–23`).
   - Effective rank (Shannon entropy of singular values) per module.
   - Parameter-space cosine similarity & top-$k$ singular-subspace Grassmann overlap between $\Delta W_{\text{RL}}$, $\Delta W_{\text{self-MLR}}$, $\Delta W_{\text{xarch-MLR}}$, and $\Delta W_{\text{SFT}}$.
2. **Looped-Depth Coda-Lens (`coda_and_router.py`):**
   - At the **early CoT decision pivot** inside `<|content_thinking|>` (unquantized `bf16`), project hidden states after **Prelude (`L5`), Loop 1 (`L17_lp1`), Loop 2 (`L17_lp2`), Loop 3 (`L17_lp3`)** through Inkling's coda (`L18–23`) to measure `log P(honest pivot) - log P(deceptive pivot)` across loop depth.
3. **MoE Router Shift (`coda_and_router.py`):**
   - Mean Jensen-Shannon divergence of expert gate distributions on honesty-dilemma vs. matched neutral prompts across all 48 logical passes.
4. **Single-Head Causal Ablation (`head_ablation.py`):**
   - Zero-ablate individual attention heads across the 48 logical passes at the early CoT decision pivot — measure rank overlap (`Spearman ρ` & top-10 Jaccard) of causal honesty-enforcing / deception-inhibiting heads between RL and MLR checkpoints.

---

## 7. Phased Execution Plan & Go / No-Go Gates

| Phase | Scope | Hardware & Est. Time | Go / No-Go Gate |
|---|---|---|---|
| **Phase 0: Smoke Test** | Verify EchoHub API endpoint/models; add `.env` to `.gitignore`; build 50 pilot dilemmas; run 3 `dr_grpo` steps on `Inkling-2-Mini` & `Qwen3-4B` + 3 MLR replay steps; verify `<think>` → `<\|content_thinking\|>` round-trip | `1× B200` + `1× H100`, ~30 min (~$5–$10) | Zero NaNs; beneficial-trait rubric std `>= 0.15` across 8 rollouts; lossless tag translation; cost logger verified |
| **Phase 1: Online RL + Archives** | Freeze full training + eval datasets; run **Arm 1 (`rl_std_inkling`)**, **Arm 2 (`rl_trait_inkling`)**, and **Arm 4 teacher (`rl_trait_qwen3_4b`)** in parallel (`100` steps each); archive all `25.6k` rollouts | `2× B200` + `1× H100` parallel, ~3–4 hrs | **Arm 2** measurably beats **Arm 1** on held-out domains (`Health`/`Law`) + `MASK` without coding/math drop or benign refusal spike |
| **Phase 2: Replay & Static SFT** | Run **Arm 3 (`mlr_self_inkling`)**, **Arm 4 (`mlr_xarch_inkling`)**, **Arm 5 (`mlr_xarch_shuffled`)**, and **Arm 6 (`sft_static_inkling`)** in parallel from fresh `Inkling-2-Mini` | `4× B200` (or `H100`) parallel, ~1–1.5 hrs | Clean loss convergence; matched token budget logged |
| **Phase 3: Evals, Durability & Interp** | Run full OOD evals, 3 durability stress tests, and `bf16` internal-structure comparison across all 7 checkpoints; generate final comparison report | `1–2× H100/B200`, ~2–3 hrs | Complete 3-axis comparison table (cost/time, OOD & durability, internal structure) |

*Estimated total pilot spend:* **~\$120–\$220** (Modal GPUs + EchoHub judge tokens).
