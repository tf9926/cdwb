"""Causal Decision-Window Backprop (CDWB) package."""

from cdwb import synthetic_bench
from cdwb.hf_patch import (
    CDWBPackedContext,
    harvest_during_scoring_pass,
    harvest_model_anchor_mass,
    select_active_set_fast,
)
from cdwb.hooks import (
    CDWBContext,
    extract_layer_attentions_for_queries,
    get_decoder_layers,
    verify_inactive_grad_zero,
)
from cdwb.kernels import (
    TRITON_AVAILABLE,
    cdwb_flash_bwd_dkv,
    cdwb_flash_bwd_dq,
    cdwb_harvest_anchors,
    cdwb_sparse_kv_attention,
)
from cdwb.metrics import (
    compute_adjoint_weighted_leak,
    compute_grad_fidelity,
    compute_rlvr_nsr_crossover,
    estimate_propagation_gain,
)
from cdwb.packed_ops import (
    CDWBDecoderBlock,
    cdwb_selective_ce_loss,
    track_saved_activation_bytes,
)
from cdwb.selection import (
    ActiveSetResult,
    build_nested_causal_cone,
    select_active_set,
    select_decision_tokens,
)

__all__ = [
    "ActiveSetResult",
    "CDWBContext",
    "CDWBDecoderBlock",
    "CDWBPackedContext",
    "TRITON_AVAILABLE",
    "build_nested_causal_cone",
    "cdwb_flash_bwd_dkv",
    "cdwb_flash_bwd_dq",
    "cdwb_harvest_anchors",
    "cdwb_selective_ce_loss",
    "cdwb_sparse_kv_attention",
    "compute_adjoint_weighted_leak",
    "compute_grad_fidelity",
    "compute_rlvr_nsr_crossover",
    "estimate_propagation_gain",
    "extract_layer_attentions_for_queries",
    "get_decoder_layers",
    "harvest_during_scoring_pass",
    "harvest_model_anchor_mass",
    "select_active_set",
    "select_active_set_fast",
    "select_decision_tokens",
    "synthetic_bench",
    "track_saved_activation_bytes",
    "verify_inactive_grad_zero",
]
