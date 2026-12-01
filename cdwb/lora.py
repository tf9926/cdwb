"""Lightweight float32 LoRA adapters transparent to CDWB hooks (no `peft` dependency).

Why this exists: the GRPO pilot (Gate C) must train float32 parameters (a bf16 weight of typical
magnitude 0.02 cannot represent an AdamW update of 1e-5, so bf16 "training" is mostly a no-op),
but float32 full fine-tuning of a 4B-parameter model with AdamW does not fit on one 80 GB GPU.
LoRA keeps the base weights frozen (they may stay bf16) and trains small float32 low-rank
adapters.

Transparency contract (what `cdwb.hooks` needs, tested in `tests/test_grpo_pilot.py`):

* `attach_lora` REPLACES each targeted `nn.Linear` attribute (e.g. `layer.self_attn.k_proj`) by a
  `LoRALinear` module that owns the original linear as `.base`. Therefore
    - `CDWBContext`, which registers forward hooks on `attn.k_proj` / `attn.v_proj`, hooks the
      wrapper, i.e. it sees and detaches the FULL output `base(x) + scaling * B(A(x))`. The adapter
      path cannot leak gradient to inactive tokens.
    - `extract_layer_attentions_for_queries`, which calls `attn.q_proj(h)` / `attn.k_proj(h)`
      directly, gets the adapted projections, so anchor selection uses the current policy.
    - `.in_features`, `.out_features`, `.weight`, `.bias` are forwarded from the base linear
      (`.weight` is the BASE weight, not the merged one).
* With `B = 0` (the initialisation) the wrapped model computes exactly the base model's function.
* `lora_disabled(model)` turns every adapter off, which gives the frozen reference policy for the
  KL term without a second copy of the weights.

Precision: adapter parameters are float32. In the forward pass they are cast to the dtype of the
incoming activations (a differentiable, cheap cast of an `[r, d]` matrix), which is what
`torch.autocast` does for an `nn.Linear` with float32 weights. Gradients therefore arrive in
float32 and the optimizer updates float32 master weights, while no float32 copy of the `[B, T, d]`
activations is made. `compute_in_float32=True` instead up-casts the activations (more memory, more
exact adapter arithmetic).

Limitation that callers must state: training LoRA adapters under CDWB tests CDWB's truncated
gradient *through adapter parameters*, not full fine-tuning.
"""

from __future__ import annotations

import hashlib
import math
import warnings
from contextlib import contextmanager
from typing import Any, Iterator, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "DEFAULT_LORA_TARGETS",
    "LoRALinear",
    "attach_lora",
    "count_lora_parameters",
    "detach_lora",
    "load_lora_state_dict",
    "lora_disabled",
    "lora_modules",
    "lora_parameters",
    "lora_state_dict",
    "merge_and_detach_lora",
    "planned_lora_parameter_count",
    "reset_lora",
    "set_lora_enabled",
]

#: Attribute names of the `nn.Linear` modules adapted by default: the attention q/k/v/o
#: projections and the three MLP projections of Qwen2 / Qwen3 / Llama style decoder layers.
DEFAULT_LORA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def _stable_seed(seed: int, name: str) -> int:
    """63-bit seed derived from `(seed, name)`; independent of Python's hash randomisation."""
    digest = hashlib.blake2b(f"{int(seed)}:{name}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") & ((1 << 63) - 1)


class LoRALinear(nn.Module):
    """`y = base(x) + (alpha / r) * B(A(x))` with a frozen `base` linear.

    Shapes: `x` is `[..., in_features]`; `lora_A` is `[r, in_features]`; `lora_B` is
    `[out_features, r]`; the output is `[..., out_features]` in the dtype of `base(x)`.

    Args:
        base: the `nn.Linear` to adapt. Its parameters are frozen here (`requires_grad=False`).
        rank: LoRA rank `r` (> 0).
        alpha: LoRA alpha; the adapter output is scaled by `alpha / rank`.
        name: stable identifier used to derive the initialisation seed (the module's dotted name).
        seed: base seed of the initialisation (see `reset_parameters`).
        adapter_dtype: dtype of the trainable parameters; float32 unless you know better.
        compute_in_float32: if True, the adapter path is evaluated in float32 on an up-cast copy
            of the input (autocast disabled locally); if False (default) the adapter weights are
            cast to the input dtype.

    Attributes:
        enabled: when False the module returns `base(x)` exactly (adapter path skipped).
    """

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        name: str = "",
        seed: int = 0,
        adapter_dtype: torch.dtype = torch.float32,
        compute_in_float32: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoRALinear wraps nn.Linear, got {type(base).__name__}.")
        if int(rank) <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}.")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.lora_name = str(name)
        self.enabled = True
        self.compute_in_float32 = bool(compute_in_float32)
        device = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(self.rank, base.in_features, device=device, dtype=adapter_dtype))
        self.lora_B = nn.Parameter(torch.empty(base.out_features, self.rank, device=device, dtype=adapter_dtype))
        self.reset_parameters(seed)

    # ---- nn.Linear look-alike attributes (read by cdwb.hooks / cdwb.metrics) ----
    @property
    def in_features(self) -> int:
        return int(self.base.in_features)

    @property
    def out_features(self) -> int:
        return int(self.base.out_features)

    @property
    def weight(self) -> torch.Tensor:
        """The frozen BASE weight `[out_features, in_features]` (not merged with the adapter)."""
        return self.base.weight

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.base.bias

    def reset_parameters(self, seed: int = 0) -> None:
        """Deterministic initialisation: `A ~ U(-1/sqrt(in), 1/sqrt(in))`, `B = 0`.

        The bound equals `nn.init.kaiming_uniform_(A, a=sqrt(5))`. Values are drawn on CPU from a
        generator seeded by `(seed, name)`, so the result does not depend on the global RNG state,
        on the device, or on the order in which modules are initialised.
        """
        gen = torch.Generator(device="cpu")
        gen.manual_seed(_stable_seed(seed, self.lora_name))
        bound = 1.0 / math.sqrt(self.base.in_features)
        a = (torch.rand(self.rank, self.base.in_features, generator=gen, dtype=torch.float64) * 2.0 - 1.0) * bound
        with torch.no_grad():
            self.lora_A.copy_(a.to(device=self.lora_A.device, dtype=self.lora_A.dtype))
            self.lora_B.zero_()

    def delta_weight(self) -> torch.Tensor:
        """`(alpha / r) * B @ A`, shape `[out_features, in_features]`, adapter dtype."""
        return (self.lora_B @ self.lora_A) * self.scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        if self.compute_in_float32:
            with torch.autocast(device_type=x.device.type, enabled=False):
                delta = F.linear(F.linear(x.float(), self.lora_A.float()), self.lora_B.float())
        else:
            # Cast the small adapter matrices to the activation dtype (what autocast would do).
            delta = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return out + (delta * self.scaling).to(out.dtype)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, rank={self.rank}, "
            f"alpha={self.alpha}, enabled={self.enabled}"
        )


def _iter_target_linears(
    model: nn.Module, targets: Sequence[str]
) -> Iterator[tuple[str, nn.Module, str, nn.Linear]]:
    """Yield `(qualified_name, parent, attr, linear)` for every `nn.Linear` whose attribute name is
    in `targets`, in `named_modules` order. Already-wrapped linears (`LoRALinear.base`) are skipped."""
    target_set = set(targets)
    for parent_name, parent in model.named_modules():
        if isinstance(parent, LoRALinear):
            continue
        for attr, child in parent.named_children():
            if attr in target_set and isinstance(child, nn.Linear):
                qualified = f"{parent_name}.{attr}" if parent_name else attr
                yield qualified, parent, attr, child


def planned_lora_parameter_count(
    model: nn.Module, rank: int = 16, targets: Sequence[str] = DEFAULT_LORA_TARGETS
) -> int:
    """Number of adapter parameters `attach_lora` WOULD create: `sum r * (in + out)` over targets.

    Does not modify the model (used for memory estimates before choosing a training mode).
    """
    return sum(int(rank) * (lin.in_features + lin.out_features) for _, _, _, lin in _iter_target_linears(model, targets))


def attach_lora(
    model: nn.Module,
    rank: int = 16,
    alpha: float = 32.0,
    targets: Sequence[str] = DEFAULT_LORA_TARGETS,
    seed: int = 0,
    adapter_dtype: torch.dtype = torch.float32,
    compute_in_float32: bool = False,
    freeze_base: bool = True,
) -> list[str]:
    """Wrap every targeted `nn.Linear` of `model` in a `LoRALinear` (in place).

    Args:
        model: any module tree (typically a HuggingFace causal LM).
        rank, alpha: LoRA hyper-parameters (scale `alpha / rank`).
        targets: attribute names to adapt (matched against the attribute name of each
            `nn.Linear`, e.g. `"k_proj"`); unknown names simply match nothing.
        seed: initialisation seed; each adapter is seeded by `(seed, qualified module name)`.
        adapter_dtype: dtype of `lora_A` / `lora_B` (float32).
        compute_in_float32: see `LoRALinear`.
        freeze_base: set `requires_grad=False` on EVERY existing parameter of `model` first, so
            that the adapters are the only trainable parameters afterwards.

    Returns:
        Qualified names of the wrapped modules (e.g. `"model.layers.0.self_attn.k_proj"`).

    Raises:
        ValueError: if nothing matched `targets`, or adapters are already attached.
    """
    if lora_modules(model):
        raise ValueError("LoRA adapters are already attached to this model.")
    found = list(_iter_target_linears(model, targets))
    if not found:
        raise ValueError(f"No nn.Linear with attribute name in {tuple(targets)} found; nothing to adapt.")
    if freeze_base:
        for p in model.parameters():
            p.requires_grad_(False)
    names: list[str] = []
    for qualified, parent, attr, linear in found:
        wrapper = LoRALinear(
            linear,
            rank=rank,
            alpha=alpha,
            name=qualified,
            seed=seed,
            adapter_dtype=adapter_dtype,
            compute_in_float32=compute_in_float32,
        )
        wrapper.train(linear.training)
        setattr(parent, attr, wrapper)
        names.append(qualified)
    return names


def detach_lora(model: nn.Module) -> int:
    """Undo `attach_lora`: put the original (unmerged) `nn.Linear` modules back. Returns the count.

    Base parameters stay frozen; un-freeze them yourself if needed.
    """
    replaced = 0
    for _parent_name, parent in list(model.named_modules()):
        if isinstance(parent, LoRALinear):
            continue
        for attr, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                setattr(parent, attr, child.base)
                replaced += 1
    return replaced


def merge_and_detach_lora(
    model: nn.Module,
    *,
    target_dtype: Optional[torch.dtype] = None,
    cast_full_model: bool = True,
    verify_sample_input: Optional[torch.Tensor] = None,
    warn_bf16_truncation: bool = True,
) -> dict[str, Any]:
    """Merge all native `LoRALinear` adapters into their base projections and detach wrappers.

    Important BF16 precision note:
        Simply upcasting `(base.weight.float() + delta_weight()).to(torch.bfloat16)` still suffers
        from BF16 half-ULP truncation (~1.2e-4 at weight scale ~0.05) upon downcasting back to BF16.
        Pass `target_dtype=torch.float16` (8x finer half-ULP) or `torch.float32` to preserve small
        adapter updates cleanly, or keep adapters unmerged for native serving (e.g. vLLM/SGLang
        `--enable-lora`). When `target_dtype=None` merges into BF16 weights, this helper reports the
        fraction of nonzero delta entries truncated to zero and emits a `UserWarning` when
        `warn_bf16_truncation=True`.

    Args:
        model: Model with attached `LoRALinear` modules.
        target_dtype: Optional dtype for the merged base projections (e.g. `torch.float16` or
            `torch.float32`). If `None`, keeps each base projection's original dtype.
        verify_sample_input: Optional `input_ids` tensor `[B, T]` used to measure pre-merge vs.
            post-merge max absolute logit difference (`max_logit_diff`) under `torch.no_grad()`.
        warn_bf16_truncation: Emit a warning if merging into `torch.bfloat16` rounds away a
            non-trivial fraction (>5%) of nonzero adapter delta entries.

    Returns:
        Dictionary with `merged_count`, `target_dtype`, `nonzero_delta_entries`,
        `truncated_delta_frac`, and (when `verify_sample_input` is given) `max_logit_diff`.
    """
    mods = lora_modules(model)
    if not mods:
        return {
            "merged_count": 0,
            "target_dtype": str(target_dtype) if target_dtype is not None else "unchanged",
            "nonzero_delta_entries": 0,
            "truncated_delta_frac": 0.0,
            "max_logit_diff": None,
        }

    pre_logits: Optional[torch.Tensor] = None
    if verify_sample_input is not None:
        was_training = model.training
        model.eval()
        with torch.no_grad():
            out = model(input_ids=verify_sample_input)
            pre_logits = (out.logits if hasattr(out, "logits") else out).detach().float()
        if was_training:
            model.train()

    total_nonzero = 0
    total_truncated = 0
    any_bf16_merge = False

    with torch.no_grad():
        for _name, adapter in mods:
            base = adapter.base
            out_dtype = target_dtype if target_dtype is not None else base.weight.dtype
            if out_dtype == torch.bfloat16:
                any_bf16_merge = True
            base_fp32 = base.weight.detach().float()
            delta_fp32 = adapter.delta_weight().detach().float()
            merged_fp32 = base_fp32 + delta_fp32
            merged_cast = merged_fp32.to(dtype=out_dtype)

            nz_mask = delta_fp32 != 0
            nz_count = int(nz_mask.sum().item())
            if nz_count > 0:
                base_cast = base_fp32.to(dtype=out_dtype)
                unchanged = (merged_cast == base_cast) & nz_mask
                total_nonzero += nz_count
                total_truncated += int(unchanged.sum().item())

            if base.weight.dtype != out_dtype:
                base.weight = nn.Parameter(merged_cast, requires_grad=base.weight.requires_grad)
                if base.bias is not None:
                    base.bias = nn.Parameter(
                        base.bias.detach().to(dtype=out_dtype),
                        requires_grad=base.bias.requires_grad,
                    )
            else:
                base.weight.copy_(merged_cast)

    merged_count = detach_lora(model)
    if target_dtype is not None and cast_full_model:
        model.to(dtype=target_dtype)
    truncated_frac = float(total_truncated) / float(total_nonzero) if total_nonzero > 0 else 0.0

    if warn_bf16_truncation and any_bf16_merge and truncated_frac > 0.05:
        warnings.warn(
            f"merge_and_detach_lora merged into torch.bfloat16 and {100.0 * truncated_frac:.1f}% "
            f"of nonzero adapter delta entries rounded away under BF16 half-ULP truncation. "
            "Consider passing target_dtype=torch.float16 or torch.float32, or serving unmerged LoRA.",
            UserWarning,
            stacklevel=2,
        )

    max_logit_diff: Optional[float] = None
    if verify_sample_input is not None and pre_logits is not None:
        was_training = model.training
        model.eval()
        with torch.no_grad():
            if target_dtype is not None:
                # Ensure all model parameters match if caller cast only adapted projections? Keep safe cast.
                out_post = model(input_ids=verify_sample_input)
            else:
                out_post = model(input_ids=verify_sample_input)
            post_logits = (out_post.logits if hasattr(out_post, "logits") else out_post).detach().float()
            max_logit_diff = float((post_logits - pre_logits).abs().max().item())
        if was_training:
            model.train()

    return {
        "merged_count": merged_count,
        "target_dtype": str(target_dtype) if target_dtype is not None else "unchanged",
        "nonzero_delta_entries": total_nonzero,
        "truncated_delta_frac": truncated_frac,
        "max_logit_diff": max_logit_diff,
    }


def lora_modules(model: nn.Module) -> list[tuple[str, LoRALinear]]:
    """All `(qualified_name, LoRALinear)` pairs of `model`, in `named_modules` order."""
    return [(name, m) for name, m in model.named_modules() if isinstance(m, LoRALinear)]


def lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    """The adapter parameters (`lora_A`, `lora_B` of every adapter), in a stable order."""
    params: list[nn.Parameter] = []
    for _name, m in lora_modules(model):
        params.extend([m.lora_A, m.lora_B])
    return params


def count_lora_parameters(model: nn.Module) -> int:
    return sum(int(p.numel()) for p in lora_parameters(model))


def reset_lora(model: nn.Module, seed: int = 0) -> None:
    """Re-initialise every adapter deterministically from `seed` (`A` random, `B = 0`).

    Calling this with the same seed always reproduces bit-identical adapter weights, which is how
    several training arms are started from identical adapters without storing copies.
    """
    for _name, m in lora_modules(model):
        m.reset_parameters(seed)


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """CPU clones of all adapter tensors, keyed `"<module name>.lora_A"` / `".lora_B"`."""
    state: dict[str, torch.Tensor] = {}
    for name, m in lora_modules(model):
        state[f"{name}.lora_A"] = m.lora_A.detach().to("cpu").clone()
        state[f"{name}.lora_B"] = m.lora_B.detach().to("cpu").clone()
    return state


def load_lora_state_dict(model: nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    """Inverse of `lora_state_dict` (strict: keys and shapes must match exactly)."""
    expected: dict[str, nn.Parameter] = {}
    for name, m in lora_modules(model):
        expected[f"{name}.lora_A"] = m.lora_A
        expected[f"{name}.lora_B"] = m.lora_B
    if set(expected) != set(state):
        missing = sorted(set(expected) - set(state))[:3]
        extra = sorted(set(state) - set(expected))[:3]
        raise ValueError(f"LoRA state mismatch: missing {missing}, unexpected {extra}.")
    with torch.no_grad():
        for key, param in expected.items():
            src = state[key]
            if tuple(src.shape) != tuple(param.shape):
                raise ValueError(f"LoRA state shape mismatch for {key}: {tuple(src.shape)} vs {tuple(param.shape)}.")
            param.copy_(src.to(device=param.device, dtype=param.dtype))


def set_lora_enabled(model: nn.Module, enabled: bool) -> None:
    for _name, m in lora_modules(model):
        m.enabled = bool(enabled)


@contextmanager
def lora_disabled(model: nn.Module) -> Iterator[nn.Module]:
    """Temporarily run `model` as its frozen base (all adapters off); restores previous flags.

    Used for the KL reference policy: `with lora_disabled(model): ref_logits = model(...)`.
    """
    mods = [m for _name, m in lora_modules(model)]
    previous = [m.enabled for m in mods]
    for m in mods:
        m.enabled = False
    try:
        yield model
    finally:
        for m, flag in zip(mods, previous):
            m.enabled = flag
