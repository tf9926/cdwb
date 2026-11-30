"""Ecosystem integrations for CDWB (HuggingFace Trainer, TRL SFTTrainer, and RL / verl / GRPO)."""

from cdwb.integrations.hf_trainer import (
    CDWBTrainerMixin,
    get_trainer_cdwb_metrics,
    unwrap_hf_trainer,
    wrap_hf_trainer,
)
from cdwb.integrations.rl_hook import (
    CDWBPolicyStepResult,
    CDWBRLHook,
    CDWBRolloutContextInfo,
    RolloutHarvestBundle,
    align_action_mask,
    cdwb_grpo_policy_loss,
    cdwb_policy_backward_context,
    compute_reference_logprobs,
    compute_selective_logprobs,
    score_rollout_and_harvest_mask,
)

__all__ = [
    "CDWBPolicyStepResult",
    "CDWBRLHook",
    "CDWBRolloutContextInfo",
    "CDWBTrainerMixin",
    "RolloutHarvestBundle",
    "align_action_mask",
    "cdwb_grpo_policy_loss",
    "cdwb_policy_backward_context",
    "compute_reference_logprobs",
    "compute_selective_logprobs",
    "get_trainer_cdwb_metrics",
    "score_rollout_and_harvest_mask",
    "unwrap_hf_trainer",
    "wrap_hf_trainer",
]
