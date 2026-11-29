#!/usr/bin/env python3
"""Pre-flight hardware, environment, and analytical saved-activation check for GPU runs.

Verifies:
  1. PyTorch, transformers, datasets, triton (optional), flash-attn (optional), and liger-kernel.
  2. Per-GPU device name, VRAM, compute capability, BF16/FP8 support, and SDPA probe.
  3. Analytical saved-activation breakdown for Qwen3-8B derived from explicit tensor shapes
     (excludes transient backward reconstruction buffers and weights/optimizer states).
  4. Optional HuggingFace model config access check (`--check-model`).
"""

from __future__ import annotations

import argparse
import importlib
import platform
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
import torch.nn.functional as F


def _pkg_status(name: str) -> str:
    try:
        mod = importlib.import_module(name)
        return str(getattr(mod, "__version__", "installed"))
    except ModuleNotFoundError:
        return "not installed"
    except Exception as exc:
        return f"import error ({type(exc).__name__}: {exc})"


def _sdpa_cuda_probe(device: torch.device) -> str:
    try:
        q = torch.randn(1, 4, 64, 64, device=device, dtype=torch.bfloat16)
        k = torch.randn(1, 2, 64, 64, device=device, dtype=torch.bfloat16)
        v = torch.randn(1, 2, 64, 64, device=device, dtype=torch.bfloat16)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        return f"ok (enable_gqa=True, shape={tuple(out.shape)})"
    except Exception as exc:
        return f"failed ({type(exc).__name__}: {exc})"


def _analytical_saved_activation_table(
    seq_len: int = 16384,
    rho: float = 0.20,
    *,
    num_layers: int = 36,
    hidden_size: int = 4096,
    kv_size: int = 1024,
    intermediate_size: int = 12288,
    num_q_heads: int = 32,
    num_kv_heads: int = 8,
    elem_bytes: int = 2,
) -> list[dict[str, float | str]]:
    """Analytical saved-activation estimate from Qwen3-8B tensor shapes (BF16, B=1).

    Defaults match Qwen3-8B: L=36, d=4096, d_kv=1024 (GQA 4:1), d_ff=12288, H_q=32, H_kv=8, BF16.

    Per-layer saved autograd allocations (excluding RoPE constants, index vectors, weights,
    optimizer states, and transient backward scratchpad):
      - Dense Qwen3 layer (shared norm outputs across Q/K/V and gate/up):
          BF16: (6*d + 3*d_kv + 4*d_ff) * 2B
          FP32: (2 + 2*H_q + H_kv) * 4B   (norm/QK-norm rstd + LSE)
      - CDWBPackedContext active-token allocations (each packed op independently saves its
        contiguous [1, |U|, ...] active slice; SwiGLU saves x, gate, up without silu(gate)*up):
          BF16 active: (10*d + 3*d_kv + 2*d_ff) * 2B per active token
            - 7*d: input_layernorm, q_proj, k_proj, v_proj, o_proj, post_attn_layernorm, mlp inputs
            - 2*d: Q_active, O_active (CDWBSparseKVAttention)
            - 1*d: q_norm input; 1*d_kv: k_norm input; 2*d_kv: K_active, V_active
            - 2*d_ff: gate_active, up_active (CDWBPackedSwiGLU)
          FP32 active: (2 + 2*H_q + H_kv) * 4B per active token
      - Inactive KV (fraction 1 - rho):
          - Resident (FP8): 2*d_kv*1B + 2*H_kv*4B (per-token-per-head FP32 scale) on GPU
          - Stream (CPU): 2*d_kv*2B per layer pinned in host RAM + 1-layer GPU prefetch buffer

    Retained GPU saved state and layer-level recompute/prefetch workspace are reported in
    separate columns. Unimplemented active-token checkpointing rows are explicitly marked
    as hypothetical.
    """
    if not (0.0 < rho <= 1.0):
        raise ValueError(f"rho must be in (0, 1], got {rho}")
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")

    L = num_layers
    d = hidden_size
    d_kv = kv_size
    d_ff = intermediate_size
    h_q = num_q_heads
    h_kv = num_kv_heads
    elem = elem_bytes
    fp32_meta_per_tok = (2 + 2 * h_q + h_kv) * 4

    # Dense Qwen3 per-layer saved autograd tensors
    dense_per_layer_bytes = seq_len * ((6 * d + 3 * d_kv + 4 * d_ff) * elem + fp32_meta_per_tok)
    no_ckpt_saved_gb = (L * dense_per_layer_bytes) / 1e9

    # Full activation checkpointing: L saved layer inputs [N, d] + 1 dense recompute layer workspace
    full_ckpt_saved_gb = (L * seq_len * d * elem) / 1e9
    full_ckpt_ws_gb = dense_per_layer_bytes / 1e9
    full_ckpt_total_gb = full_ckpt_saved_gb + full_ckpt_ws_gb

    # CDWBPackedContext actual per-layer active saved tensors
    cdwb_active_per_layer_bytes = rho * seq_len * (
        (10 * d + 3 * d_kv + 2 * d_ff) * elem + fp32_meta_per_tok
    )
    # Inactive K, V in FP8 (1 byte/elem) + float32 per-token-per-head scale (4 bytes * h_kv * 2)
    inact_kv_fp8_per_layer = (1.0 - rho) * seq_len * (2 * d_kv * 1 + 2 * h_kv * 4)
    # Inactive K, V in BF16 (host offload + 1-layer GPU lookahead prefetch buffer)
    inact_kv_bf16_per_layer = (1.0 - rho) * seq_len * (2 * d_kv * elem)

    resident_saved_gb = (L * (cdwb_active_per_layer_bytes + inact_kv_fp8_per_layer)) / 1e9
    resident_ws_gb = 0.0

    stream_saved_gb = (L * cdwb_active_per_layer_bytes) / 1e9
    stream_ws_gb = inact_kv_bf16_per_layer / 1e9
    stream_host_gb = (L * inact_kv_bf16_per_layer) / 1e9

    # CDWB + U-Checkpointing (implemented via CDWBPackedContext(..., u_checkpointing=True)):
    # saves only x[U], O[U], LSE[U] per layer (Q/K/V/norm/MLP recomputed strictly on |U| in backward).
    u_ckpt_active_per_layer = rho * seq_len * (2 * d * elem + h_q * 4)
    u_ckpt_resident_saved_gb = (L * (u_ckpt_active_per_layer + inact_kv_fp8_per_layer)) / 1e9
    u_ckpt_resident_ws_gb = cdwb_active_per_layer_bytes / 1e9

    u_ckpt_stream_saved_gb = (L * u_ckpt_active_per_layer) / 1e9
    u_ckpt_stream_ws_gb = (cdwb_active_per_layer_bytes + inact_kv_bf16_per_layer) / 1e9

    def _row(mode: str, saved_gb: float, ws_gb: float, host_gb: float) -> dict[str, float | str]:
        total_gb = saved_gb + ws_gb
        return {
            "mode": mode,
            "saved_gpu_gb": saved_gb,
            "workspace_gb": ws_gb,
            "gpu_gb": total_gb,
            "host_gb": host_gb,
            "vs_full_ckpt": full_ckpt_total_gb / total_gb,
        }

    return [
        _row("No-Ckpt (dense saved activations)", no_ckpt_saved_gb, 0.0, 0.0),
        _row("Full-Ckpt (L inputs + 1 recompute layer)", full_ckpt_saved_gb, full_ckpt_ws_gb, 0.0),
        _row(f"CDWB-Packed Resident (rho={rho:.2f}, FP8 KV)", resident_saved_gb, resident_ws_gb, 0.0),
        _row(f"CDWB-Packed Stream (rho={rho:.2f}, host KV)", stream_saved_gb, stream_ws_gb, stream_host_gb),
        _row(
            f"CDWB+U-Ckpt Resident (rho={rho:.2f}, FP8 KV)",
            u_ckpt_resident_saved_gb,
            u_ckpt_resident_ws_gb,
            0.0,
        ),
        _row(
            f"CDWB+U-Ckpt Stream (rho={rho:.2f}, host KV)",
            u_ckpt_stream_saved_gb,
            u_ckpt_stream_ws_gb,
            stream_host_gb,
        ),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="CDWB GPU pre-flight check")
    parser.add_argument("--seq-len", type=int, default=16384, help="Sequence length for estimate")
    parser.add_argument("--rho", type=float, default=0.20, help="Active ratio in (0, 1]")
    parser.add_argument("--check-model", type=str, default=None, help="Optional HF model ID to verify config access")
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="Exit non-zero if CUDA is unavailable or any GPU fails the SDPA probe.",
    )
    args = parser.parse_args()

    print("=== CDWB Pre-Flight Check ===")
    print(f"Python       : {platform.python_version()} ({platform.platform()})")
    print(f"PyTorch      : {torch.__version__}")
    print(f"transformers : {_pkg_status('transformers')}")
    print(f"datasets     : {_pkg_status('datasets')}")
    print(f"triton       : {_pkg_status('triton')}")
    print(f"flash_attn   : {_pkg_status('flash_attn')}")
    print(f"liger_kernel : {_pkg_status('liger_kernel')}")
    print()

    cuda_ready = False
    sdpa_all_ok = True
    if torch.cuda.is_available():
        cuda_ready = True
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            vram_gb = props.total_memory / 1e9
            cc = f"{props.major}.{props.minor}"
            bf16_ok = props.major >= 8
            fp8_ok = (props.major > 8) or (props.major == 8 and props.minor >= 9)
            sdpa_status = _sdpa_cuda_probe(torch.device(f"cuda:{idx}"))
            if not sdpa_status.startswith("ok"):
                sdpa_all_ok = False
            print(
                f"CUDA:{idx}       : {props.name} | VRAM={vram_gb:.1f} GB | CC={cc} "
                f"| BF16={bf16_ok} | FP8={fp8_ok} | SDPA={sdpa_status}"
            )
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        print("Device       : Apple MPS (no CUDA/Triton)")
    else:
        print(f"Device       : CPU ({torch.get_num_threads()} threads) — CUDA not available")

    print()
    print(
        f"=== Analytical Qwen3-8B Saved-Activation Estimate (N={args.seq_len}, rho={args.rho:.2f}, BF16, B=1) ===\n"
        f"(Excludes weights, optimizer states, RoPE constants, and transient backward scratchpad)"
    )
    print(f"{'Mode':<52} {'Saved GB':>9} {'Work GB':>8} {'GPU GB':>8} {'Host GB':>8} {'vs Full-Ckpt':>13}")
    for row in _analytical_saved_activation_table(args.seq_len, args.rho):
        print(
            f"{row['mode']:<52} {row['saved_gpu_gb']:>9.2f} {row['workspace_gb']:>8.2f} "
            f"{row['gpu_gb']:>8.2f} {row['host_gb']:>8.2f} {row['vs_full_ckpt']:>12.2f}x"
        )

    if args.check_model:
        print(f"\nChecking HF config access for: {args.check_model}")
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(args.check_model)
        print(
            f"  OK: {cfg.model_type} | layers={getattr(cfg, 'num_hidden_layers', '?')} "
            f"| hidden={getattr(cfg, 'hidden_size', '?')} | heads={getattr(cfg, 'num_attention_heads', '?')} "
            f"| kv_heads={getattr(cfg, 'num_key_value_heads', '?')}"
        )

    if args.require_cuda and (not cuda_ready or not sdpa_all_ok):
        print(
            "\n[PREFLIGHT FAILED] --require-cuda specified, but CUDA is unavailable or SDPA probe failed.",
            file=sys.stderr,
        )
        return 3

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
