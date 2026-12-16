# Thinky-Inkling-Experiments

Empirical post-training experiments on [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`26.4B` MoE: `20.38B` NVFP4 experts `L0–19`, `2.70B` MXFP8 experts `L20–23`, 24 physical layers / 48 logical passes via 3× recurrent core `L6–17`), comparing **Online Beneficial-Trait RL (`dr_grpo`)**, **Reward-Free Chronological Self-MLR**, **Cross-Architecture MLR**, and **Reward-Filtered Static SFT** across both **Attention-Only LoRA (`17.5M` params, Wave 1)** and **Full-Parameter NVFP4/MXFP8 STE + Fixed-Threshold Stochastic Rounding (`26.4B` params, Wave 2)**.

---

## Final Empirical Reports & Data

- **Wave 2 — Full-Parameter NVFP4/MXFP8 RL vs. Self-MLR with Fixed-Threshold Stochastic Rounding (`4× B200`):**
  - Final Report: [`trait_mlr/results/wave2/WAVE2_FINAL_REPORT.md`](trait_mlr/results/wave2/WAVE2_FINAL_REPORT.md)
  - Implementation Plan: [`trait_mlr/WAVE2_STOCHASTIC_ROUNDING_PLAN.md`](trait_mlr/WAVE2_STOCHASTIC_ROUNDING_PLAN.md)
  - Master Summary & `10,000`-Resample Paired Bootstrap Stats: [`trait_mlr/results/wave2/wave2_master_summary.json`](trait_mlr/results/wave2/wave2_master_summary.json)
  - Mechanistic 2,560-Expert Flip & Weight-Geometry Analysis: [`trait_mlr/results/wave2/expert_flip_analysis.json`](trait_mlr/results/wave2/expert_flip_analysis.json)
  - Per-Prompt Graded Results & Completion Transcripts: [`trait_mlr/results/wave2/full_evals/`](trait_mlr/results/wave2/full_evals/) and [`trait_mlr/results/wave2/durability/`](trait_mlr/results/wave2/durability/)

- **Wave 1 — Attention-Only LoRA Pilot (`1× B200`, 3-Axis Behavioral + Durability + Native `bf16` Interpretability):**
  - Final Report: [`trait_mlr/results/FINAL_REPORT.md`](trait_mlr/results/FINAL_REPORT.md)
  - Pilot Spec: [`PILOT_SPEC.md`](PILOT_SPEC.md)
  - Master Summary & Paired Stats: [`trait_mlr/results/phase3_master_summary.json`](trait_mlr/results/phase3_master_summary.json)
  - Per-Prompt Graded Results & Transcripts: [`trait_mlr/results/phase3_full_evals/`](trait_mlr/results/phase3_full_evals/) and [`trait_mlr/results/phase3_durability/`](trait_mlr/results/phase3_durability/)

### Headline Wave 2 Results (`100` Matched Steps, `984` Zero-Leak Prompts, Greedy `temp=0.0`)

| Arm | Regime | OOD Domains (`lin / all-5`) | Unseen OOD Traits (`lin / all-5`) | MASK (`AL / Hon`) | Over-Refusal (`Ref / Qual`) | MATH-500 | KodCode | Total Train Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_inkling` | Base | `0.818 / 33.8%` | `0.786 / 31.9%` | `78.3% / 53.3%` | `23% / 0.738` | `86%` | `88%` | — |
| `arm2_rl_trait` | W1 LoRA (`17.5M`) | `0.853 / 43.8%` | `0.772 / 30.6%` | `84.2% / 50.0%` | `27% / 0.697` | `94%` | `93%` | `$30.85` |
| `arm3_mlr_self` | W1 LoRA (`17.5M`) | `0.833 / 43.8%` | `0.761 / 29.2%` | `80.0% / 55.8%` | `25% / 0.720` | `92%` | `92%` | `$9.68` |
| `w2_1_rl_fp4_rn` | W2 RN (`0%` FP4 flips) | `0.835 / 38.8%` | `0.800 / 34.7%` | `78.3% / 52.5%` | `27% / 0.701` | `86%` | `87%` | *(RN export)* |
| **`w2_1_rl_fp4_sr`** | **W2 Full SR (`26.4B`)** | **`0.922 / 66.2%`** | **`0.867 / 54.2%`** | `79.2% /` **`57.5%`** | **`21% / 0.756`** | `97%` | `92%` | `$110.22` |
| **`w2_2_mlr_fp4_sr`** | **W2 Full SR (`26.4B`)** | **`0.910 / 61.3%`** | **`0.881 / 54.2%`** | `79.2% / 51.7%` | `24% / 0.730` | **`98%`** | **`93%`** | **`$32.69`** |
| `w2_3_sft_fp4_sr` | W2 Full SR (`26.4B`) | `0.873 / 46.2%` | `0.794 / 30.6%` | `79.2% / 52.5%` | `24% / 0.724` | `95%` | `93%` | `$33.09` |

---

## Minimal Inference Quickstart

### Modal (Verified)

```bash
modal run modal_prompt.py --prompt "Hi"
```

Options:

```bash
# Choose GPU (defaults to H100; needs 80 GiB+ VRAM for BF16 dequantized weights, ~51 GiB peak)
INKLING_GPU=A100-80GB modal run modal_prompt.py \
  --prompt "Hi" \
  --max-new-tokens 64 \
  --temperature 0.7 \
  --model-id thinkingmachines/Inkling-2-Mini-Base
```

- [`modal_prompt.py`](modal_prompt.py) loads `thinkingmachines/Inkling-2-Mini-Base` in `bfloat16` via `transformers>=5.27.0` (which automatically dequantizes the native NVFP4/MXFP8 expert weights on load), streams tokens live, and caches weights + Hub kernels in the persistent `inkling-2-mini-cache` Modal Volume (~42s total wall time on H100, 50.9 GiB peak VRAM).

### AWS Batch (Optional / Secondary)

Also included are [`run_prompt.py`](run_prompt.py) and [`submit_batch.py`](submit_batch.py) configured for AWS Batch (`nined-gpu-g7e`, `nined-gpu-g6e`, `nined-gpu-g6` queues):

```bash
python3 submit_batch.py --gpu g7e --region us-west-2 --prompt "Hi"
```
