"""Sparse-KV backward & anchor-harvesting kernels for CDWB.

Provides:
  - Tiled float32 PyTorch reference implementations (CPU / MPS / CUDA) for numerical verification.
  - Triton CUDA kernels (`@triton.jit`, auto-dispatched on CUDA when `triton` is installed):
      * `cdwb_harvest_anchors`: fused incoming-attention-mass reduction over query positions
        against causal LSE without retaining `[H, M_q, T]` attention matrices.
      * `cdwb_flash_bwd_dq`: sparse active-query `dQ` backward.
      * `cdwb_flash_bwd_dkv`: packed active-block `dK`/`dV` backward.
  - `CDWBSparseKVAttention` / `cdwb_sparse_kv_attention`: autograd wrapper supporting `exact`,
    `resident_fp8`, and `stream_cpu` storage modes for detached inactive KV.
"""

from __future__ import annotations

try:
    import triton  # noqa: F401

    TRITON_AVAILABLE = True
except ImportError:
    TRITON_AVAILABLE = False

from cdwb.kernels.fused_ops import (
    fused_rmsnorm_fwd,
    fused_rope_fwd,
    fused_silu_mul_fwd,
)
from cdwb.kernels.harvest_anchors import (
    cdwb_harvest_anchors,
    compute_causal_lse,
    harvest_anchors_ref,
)
from cdwb.kernels.sparse_flash_bwd import (
    CDWBSparseKVAttention,
    KVStorageMode,
    cdwb_flash_bwd_dkv,
    cdwb_flash_bwd_dq,
    cdwb_flash_fwd_active,
    cdwb_sparse_kv_attention,
    dequantize_kv_fp8,
    flash_bwd_dkv_ref,
    flash_bwd_dq_ref,
    flash_fwd_active_ref,
    quantize_kv_fp8,
)
from cdwb.kernels.stream_prefetch import CDWBStreamPrefetcher

__all__ = [
    "CDWBSparseKVAttention",
    "CDWBStreamPrefetcher",
    "KVStorageMode",
    "TRITON_AVAILABLE",
    "cdwb_flash_bwd_dkv",
    "cdwb_flash_bwd_dq",
    "cdwb_flash_fwd_active",
    "cdwb_harvest_anchors",
    "cdwb_sparse_kv_attention",
    "compute_causal_lse",
    "dequantize_kv_fp8",
    "flash_bwd_dkv_ref",
    "flash_bwd_dq_ref",
    "flash_fwd_active_ref",
    "fused_rmsnorm_fwd",
    "fused_rope_fwd",
    "fused_silu_mul_fwd",
    "harvest_anchors_ref",
    "quantize_kv_fp8",
]
