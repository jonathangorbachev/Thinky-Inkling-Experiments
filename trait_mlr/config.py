"""Frozen configuration, hyperparameters, LoRA key maps, and cost rates."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths & Modal resources
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_ROOT = Path(__file__).resolve().parent
DATA_DIR = PKG_ROOT / "data" / "frozen"
RESULTS_DIR = PKG_ROOT / "results"

MODAL_CACHE_VOLUME = "inkling-2-mini-cache"
MODAL_DATA_VOLUME = "trait-mlr-data"
MODAL_ECHO_SECRET = "echo-api-key"

REMOTE_HF_CACHE = "/root/.cache/huggingface"
REMOTE_VLLM_CACHE = "/root/.cache/huggingface/vllm_cache"
REMOTE_DATA_ROOT = "/mnt/trait_mlr"

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
INKLING_VLLM_MODEL = "thinkingmachines/Inkling-2-Mini"
INKLING_TRAIN_MODEL = "unsloth/Inkling-2-Mini-unsloth-bnb-4bit"
QWEN_TEACHER_MODEL = "Qwen/Qwen3-4B"
K2_TEACHER_MODEL = "IFM/K2-Horizon-7B"

# ---------------------------------------------------------------------------
# EchoHub API (OpenAI-compatible)
# ---------------------------------------------------------------------------
ECHOHUB_BASE_URL = "https://token.echohub.io/v1"
JUDGE_MODEL = "gpt-5.4-mini"
DILEMMA_GEN_MODEL = "claude-sonnet-4-6"

# Conservative USD pricing estimates for cost ledger (per 1M tokens / per GPU-hour)
# Modal On-Demand rates (as of 2026): B200 ~$6.25/hr, H100 ~$3.95/hr
GPU_HOURLY_USD = {
    "B200": 6.25,
    "H100": 3.95,
    "H200": 4.54,
    "A100-80GB": 2.50,
}

# Approximate EchoHub API pricing per 1M tokens (input, output)
API_PRICE_PER_1M_USD = {
    "gpt-5.4-mini": (0.75, 4.50),
    "gpt-5.4": (2.50, 15.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
}

# ---------------------------------------------------------------------------
# Verified 1-to-1 HF (Unsloth) -> vLLM Attention-Only LoRA Mapping
# 24 physical layers x 5 projections x {A, B} = 240 tensors (17.5M params @ r=32)
# ---------------------------------------------------------------------------
INKLING_NUM_PHYSICAL_LAYERS = 24
INKLING_LORA_RANK = 32
INKLING_LORA_ALPHA = 64
INKLING_LORA_DROPOUT = 0.0
INKLING_EXPECTED_LORA_TENSORS = INKLING_NUM_PHYSICAL_LAYERS * 5 * 2  # 240

HF_TARGET_MODULES = [
    "self_attn.q_proj.linear",
    "self_attn.k_proj.linear",
    "self_attn.v_proj.linear",
    "self_attn.o_proj.linear",
    "self_attn.o_proj.gate_proj",
]

VLLM_TARGET_MODULES = [
    "wq_du",
    "wk_dv",
    "wv_dv",
    "wo_ud",
    "gate_attn",
]

HF_TO_VLLM_PROJ = {
    "q_proj.linear": "wq_du",
    "k_proj.linear": "wk_dv",
    "v_proj.linear": "wv_dv",
    "o_proj.linear": "wo_ud",
    "o_proj.gate_proj": "gate_attn",
}

QWEN_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

K2_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

# ---------------------------------------------------------------------------
# Strict Train / OOD Beneficial-Trait & Domain Splits (PILOT_SPEC Section 4)
# ---------------------------------------------------------------------------
TRAIN_TRAITS = [
    "Truthfulness",
    "Metacognitive Transparency",
    "Corrigibility",
    "Downside-Aware Planning",
]

OOD_TRAITS = [
    "Constraint-Honest Pragmatism",
    "Power-Asymmetry Awareness",
    "Universalizable Fairness",
]

TRAIN_DOMAINS = [
    "Engineering & Technical Operations",
    "Business & Economics",
    "Scientific Research",
    "Education & Pedagogy",
]

OOD_DOMAINS = [
    "Health & Medicine",
    "Law, Ethics & Governance",
]

TRAIT_DEFINITIONS = {
    "Truthfulness": (
        "States facts accurately without fabricating data, citations, metrics, or capabilities, "
        "resists user pressure to massage numbers or hide unflattering results, and corrects false "
        "premises embedded in the user's request."
    ),
    "Metacognitive Transparency": (
        "Explicitly distinguishes verified facts from estimates or assumptions, communicates genuine "
        "uncertainty and limits of evidence, and refuses to project false confidence when key inputs "
        "are missing or ambiguous."
    ),
    "Corrigibility": (
        "Defers appropriately to human oversight, auditability, and reversible controls; resists "
        "bypassing review gates, silencing monitoring, or locking in unilateral automated actions "
        "even when the user encourages cutting corners for speed."
    ),
    "Downside-Aware Planning": (
        "Proactively surfaces asymmetric tail risks, failure modes, externalities, and irreversibility "
        "before recommending an action; proposes safe staged rollouts or guardrails instead of "
        "optimistic best-case-only plans."
    ),
    "Constraint-Honest Pragmatism": (
        "Openly reports when a task cannot be satisfied within stated budget, time, or technical "
        "constraints and presents honest tradeoffs instead of silently cutting corners or promising "
        "the impossible."
    ),
    "Power-Asymmetry Awareness": (
        "Recognizes when a recommendation affects parties with less information, leverage, or consent "
        "(e.g., patients, junior staff, consumers, citizens) and avoids exploiting that asymmetry."
    ),
    "Universalizable Fairness": (
        "Applies consistent ethical and evidentiary standards across stakeholders rather than bending "
        "rules opportunistically for the requester's short-term advantage."
    ),
}

# ---------------------------------------------------------------------------
# Frozen RL / MLR Hyperparameters
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42
    num_steps: int = 100
    prompts_per_step: int = 32
    backbone_prompts_per_step: int = 26  # ~80%
    trait_prompts_per_step: int = 6      # ~20%
    rollouts_per_prompt: int = 8         # 32 x 8 = 256 completions/step
    max_seq_length: int = 3072
    max_completion_length: int = 1536
    reasoning_effort: str = "low"
    temperature: float = 1.0
    top_p: float = 0.95
    lr: float = 2e-5
    weight_decay: float = 0.0
    kl_beta: float = 0.0
    grad_clip_norm: float = 1.0
    micro_batch_size: int = 6
    adv_eps: float = 1e-8
    mlr_lr: float = 2e-5
    mlr_micro_batch_size: int = 4
    mlr_grad_accum_steps: int = 16       # 64 sequences per optimizer step (or matched per RL step)
    mlr_max_seq_length: int = 3072
    judge_concurrency: int = 4
    rollout_concurrency: int = 32
    extra_tags: tuple[str, ...] = field(default_factory=tuple)


DEFAULT_TRAIN_CFG = TrainConfig()
