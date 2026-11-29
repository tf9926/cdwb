"""Planted-circuit 2-hop benchmark: a SELECTION-MECHANICS check for CDWB, not model evidence.

What this file is
-----------------
A randomly initialised toy Transformer in which a two-hop dependency is PLANTED by hand:

    prompt fact p  -->  filler  -->  bridge b  -->  filler  -->  decision s

`TwoHopCausalTransformer` adds fixed logit biases (+/- `route_strength`) directly to the attention
scores so that, by construction, decision tokens `s` attend to bridge tokens `b` in the upper
layers and bridge tokens `b` attend to prompt facts `p` in the lower layers, with the direct
`s -> p` edge suppressed. `generate_two_hop_attention` writes the same pattern straight into
synthetic attention maps.

What it can show
----------------
That the anchor-selection code path works as specified: given attention maps that contain an
`s -> b -> p` path, 1-hop expansion picks up `b`, 2-hop expansion additionally picks up `p`, the
compact / `attn_query_fn` path agrees with the full-attention path, and the detach hooks give
exactly zero inactive gradients. It is a unit test of the mechanism.

What it cannot show
-------------------
anything about real models. The test is circular with respect to real-model routing: the
dependency is routed through attention because we wrote it into the attention scores, and the
selector follows attention. Whether a PRETRAINED model routes long-range credit in a way that
attention-following anchors recover is measured by `cdwb.longrange_bench` (natural-language
sequences, per-example validity checks on the model under test, exact-gradient reference,
attention-free oracle control). Do not cite numbers from this file as Gate B evidence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from cdwb.hooks import verify_inactive_grad_zero
from cdwb.metrics import (
    compute_adjoint_weighted_leak,
    compute_grad_fidelity,
    compute_max_attention_leak,
)
from cdwb.selection import ActiveSetResult, select_active_set

#: Machine-readable label attached to every result of this benchmark.
PLANTED_BENCH_KIND = "planted_circuit_selection_mechanics"
#: Human-readable disclaimer printed / stored next to every result of this benchmark.
PLANTED_BENCH_DISCLAIMER = (
    "Planted-circuit selection-mechanics check: the 2-hop dependency is written into the "
    "attention scores of a randomly initialised toy model, so finding it by following attention "
    "is circular. It verifies the selection and detach code paths only and is NOT evidence about "
    "how real models route long-range credit."
)


@dataclass
class TwoHopExample:
    """Metadata and token indices for a synthetic 2-hop rollout with a PLANTED dependency.

    All index tensors are 1D LongTensors; `input_ids` / `target_ids` have shape `[seq_len]`
    (`target_ids` is -100 outside the decision positions).
    """

    seq_len: int
    prompt_indices: torch.Tensor
    bridge_indices: torch.Tensor
    decision_indices: torch.Tensor
    filler_indices: torch.Tensor
    input_ids: torch.Tensor
    target_ids: torch.Tensor
    prompt_end: int


def generate_two_hop_example(
    seq_len: int = 128,
    num_prompt_facts: int = 3,
    num_bridges: int = 3,
    num_decisions: int = 3,
    vocab_size: int = 64,
    seed: int = 0,
    device: Union[str, torch.device] = "cpu",
) -> TwoHopExample:
    """Create a synthetic 2-hop rollout separating prompt p, bridge b, and decision s by filler.

    Token ids are random; the "dependency" only exists once `TwoHopCausalTransformer` (or
    `generate_two_hop_attention`) plants it. Selection-mechanics check only (see module docstring).

    Layout:
      - Prompt facts p: near start [2, 2 + num_prompt_facts)
      - Bridge tokens b: near middle [seq_len // 2, seq_len // 2 + num_bridges)
      - Decision tokens s: near end [seq_len - num_decisions - 1, seq_len - 1)
    """
    min_len = 2 + num_prompt_facts + num_bridges + num_decisions + 16
    if seq_len < min_len:
        raise ValueError(f"seq_len={seq_len} too small for 2-hop layout (need >= {min_len})")

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    p_start = 2
    p_idx = torch.arange(p_start, p_start + num_prompt_facts, dtype=torch.long)
    prompt_end = int(p_start + num_prompt_facts + 2)

    b_start = max(prompt_end + 4, seq_len // 2)
    b_idx = torch.arange(b_start, b_start + num_bridges, dtype=torch.long)

    s_start = seq_len - num_decisions - 1
    s_idx = torch.arange(s_start, s_start + num_decisions, dtype=torch.long)

    special = torch.zeros(seq_len, dtype=torch.bool)
    special[p_idx] = True
    special[b_idx] = True
    special[s_idx] = True
    filler_idx = (~special).nonzero(as_tuple=False).squeeze(-1)

    # Reserve token IDs: [0..7] special markers, [8..vocab_size-1] payload/filler tokens.
    input_ids = torch.randint(12, vocab_size, (seq_len,), generator=gen, dtype=torch.long)
    # Give prompt facts distinct payload tokens; targets at s depend on prompt facts.
    fact_tokens = torch.randint(12, vocab_size, (num_prompt_facts,), generator=gen, dtype=torch.long)
    input_ids[p_idx] = fact_tokens
    input_ids[b_idx] = 4  # bridge role token
    input_ids[s_idx] = 5  # decision role token

    target_ids = torch.full((seq_len,), -100, dtype=torch.long)
    for k in range(num_decisions):
        target_ids[s_idx[k]] = fact_tokens[k % num_prompt_facts]

    dev = torch.device(device)
    return TwoHopExample(
        seq_len=seq_len,
        prompt_indices=p_idx.to(dev),
        bridge_indices=b_idx.to(dev),
        decision_indices=s_idx.to(dev),
        filler_indices=filler_idx.to(dev),
        input_ids=input_ids.to(dev),
        target_ids=target_ids.to(dev),
        prompt_end=prompt_end,
    )


def generate_two_hop_attention(
    example: TwoHopExample,
    num_layers: int = 4,
    num_heads: int = 4,
    bridge_mass: float = 0.72,
    prompt_mass: float = 0.72,
    local_mass: float = 0.18,
    noise_level: float = 0.05,
    seed: int = 0,
) -> list[torch.Tensor]:
    """Generate HAND-WRITTEN causal attention maps [H, T, T] containing a 2-hop chain s -> b -> p.

    These maps come from no model: they are constructed so that the path exists. They are meant
    for unit-testing the selector (selection-mechanics check only, see module docstring).

    - Lower layers (l < L // 2): bridge tokens `b` attend strongly to prompt facts `p`.
    - Upper layers (l >= L // 2): decision tokens `s` attend strongly to bridge tokens `b`
      (and NOT directly to `p`).
    - All other positions attend locally plus small causal background noise.
    """
    seq_len = example.seq_len
    device = example.prompt_indices.device
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    p_list = example.prompt_indices.cpu().tolist()
    b_list = example.bridge_indices.cpu().tolist()
    s_list = example.decision_indices.cpu().tolist()

    causal_mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool))
    layers: list[torch.Tensor] = []

    if not (0.0 <= local_mass <= 1.0):
        raise ValueError(f"local_mass must be in [0, 1], got {local_mass}")

    for ell in range(num_layers):
        is_upper = ell >= (num_layers // 2)
        local_attn = torch.zeros((num_heads, seq_len, seq_len), dtype=torch.float32)

        # Base causal attention: explicit mixture of local window (`local_mass`) and
        # causal background (`1 - local_mass`) combining uniform causal baseline with
        # random perturbation controlled by `noise_level`.
        if noise_level < 0.0:
            raise ValueError(f"noise_level must be >= 0, got {noise_level}")
        bg = (1.0 + float(noise_level) * torch.rand((num_heads, seq_len, seq_len), generator=gen, dtype=torch.float32))
        bg = bg.masked_fill(~causal_mask.unsqueeze(0), 0.0)
        bg = bg / bg.sum(dim=-1, keepdim=True).clamp(min=1e-12)

        for t in range(seq_len):
            lo = max(0, t - 3)
            local_attn[:, t, lo : t + 1] = 1.0 / float(t - lo + 1)

        attn = float(local_mass) * local_attn + (1.0 - float(local_mass)) * bg
        attn = attn / attn.sum(dim=-1, keepdim=True).clamp(min=1e-12)

        # Plant causal 2-hop routing on half the heads (leaving half local/background to test
        # non-uniform head sensitivity realistically).
        routed_heads = list(range(max(1, num_heads // 2)))

        if not is_upper:
            # Lower layers: b -> p (Hop 2 edge).
            for b_pos in b_list:
                valid_p = [p for p in p_list if p < b_pos]
                if not valid_p:
                    continue
                for h in routed_heads:
                    row = attn[h, b_pos].clone()
                    row = row * (1.0 - prompt_mass)
                    for p_pos in valid_p:
                        row[p_pos] += prompt_mass / float(len(valid_p))
                    attn[h, b_pos] = row / row.sum().clamp(min=1e-12)
        else:
            # Upper layers: s -> b (Hop 1 edge), with NO direct s -> p jump.
            for s_pos in s_list:
                valid_b = [b for b in b_list if b < s_pos]
                if not valid_b:
                    continue
                for h in routed_heads:
                    row = attn[h, s_pos].clone()
                    # Ensure s does not bypass b directly to p.
                    for p_pos in p_list:
                        row[p_pos] = 0.0
                    row_sum = row.sum().clamp(min=1e-12)
                    row = (row / row_sum) * (1.0 - bridge_mass)
                    for b_pos in valid_b:
                        row[b_pos] += bridge_mass / float(len(valid_b))
                    attn[h, s_pos] = row / row.sum().clamp(min=1e-12)

        layers.append(attn.to(device=device))

    return layers


class _TwoHopAttentionBlock(nn.Module):
    """Minimal Pre-LN causal Transformer block with exact CDWB KV-detach support."""

    def __init__(self, hidden_dim: int, num_heads: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.ln1 = nn.LayerNorm(hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.ln2 = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2, bias=False),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim, bias=False),
        )

    def forward(
        self,
        x: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
        attn_bias: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run Pre-LN causal attention + MLP with optional CDWB KV detach on `~active_mask`."""
        bsz, seq_len, dim = x.shape
        h = self.ln1(x)
        q = self.q_proj(h)
        k = self.k_proj(h)
        v = self.v_proj(h)

        # Exact CDWB detach semantics: forward values bit-identical, zero backward to ~active_mask.
        if active_mask is not None:
            mask_bc = active_mask.to(device=x.device, dtype=torch.bool).view(1, seq_len, 1)
            k = torch.where(mask_bc, k, k.detach())
            v = torch.where(mask_bc, v, v.detach())

        q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if attn_bias is not None:
            scores = scores + attn_bias.to(device=scores.device, dtype=scores.dtype)

        causal = torch.triu(
            torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool), diagonal=1
        )
        scores = scores.masked_fill(causal.view(1, 1, seq_len, seq_len), float("-inf"))
        attn_weights = F.softmax(scores, dim=-1)

        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + self.o_proj(out)
        x = x + self.mlp(self.ln2(x))
        return x, attn_weights


class TwoHopCausalTransformer(nn.Module):
    """Tiny randomly initialised Pre-LN causal Transformer with a PLANTED 2-hop attention circuit.

    The circuit is not learned: `forward(..., example=...)` adds fixed biases of
    +/- `route_strength` to the attention logits (lower layers `b -> p`, upper layers `s -> b`,
    direct `s -> p` suppressed). By construction exact backprop from the loss at `s` then sends
    gradient through `b` into the prompt embeddings `p`, 1-hop selection misses `p` and 2-hop
    selection finds it. This verifies that the selection and detach code do what they are
    specified to do; it says nothing about real models (see module docstring).
    """

    def __init__(
        self,
        vocab_size: int = 64,
        hidden_dim: int = 32,
        num_layers: int = 4,
        num_heads: int = 4,
        seed: int = 0,
    ) -> None:
        super().__init__()
        torch.manual_seed(int(seed))
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads

        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.layers = nn.ModuleList(
            [_TwoHopAttentionBlock(hidden_dim, num_heads) for _ in range(num_layers)]
        )
        self.ln_f = nn.LayerNorm(hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)

    def _build_routing_biases(
        self,
        example: TwoHopExample,
        route_strength: float = 8.0,
    ) -> list[torch.Tensor]:
        """Build per-layer additive logit biases planting a sharp 2-hop s -> b -> p circuit."""
        seq_len = example.seq_len
        p_list = example.prompt_indices.cpu().tolist()
        b_list = example.bridge_indices.cpu().tolist()
        s_list = example.decision_indices.cpu().tolist()
        routed_heads = list(range(max(1, self.num_heads // 2)))

        biases: list[torch.Tensor] = []
        for ell in range(self.num_layers):
            bias = torch.zeros((1, self.num_heads, seq_len, seq_len), dtype=torch.float32)
            is_upper = ell >= (self.num_layers // 2)
            if not is_upper:
                # Lower layers: bridge tokens b attend strongly to prompt facts p.
                for b_pos in b_list:
                    for p_pos in p_list:
                        if p_pos < b_pos:
                            for h in routed_heads:
                                bias[0, h, b_pos, p_pos] = route_strength
            else:
                # Upper layers: decision tokens s attend strongly to b, suppressing direct s -> p.
                for s_pos in s_list:
                    for b_pos in b_list:
                        if b_pos < s_pos:
                            for h in routed_heads:
                                bias[0, h, s_pos, b_pos] = route_strength
                    for p_pos in p_list:
                        if p_pos < s_pos:
                            for h in routed_heads:
                                bias[0, h, s_pos, p_pos] = -route_strength
            biases.append(bias)
        return biases

    def forward(
        self,
        input_ids: torch.Tensor,
        example: Optional[TwoHopExample] = None,
        active_mask: Optional[torch.Tensor] = None,
        return_attentions: bool = False,
        record_hidden_grads: bool = False,
        route_strength: float = 8.0,
    ) -> dict[str, Any]:
        """Forward pass with optional CDWB KV detach and hidden-grad recording."""
        ids = input_ids.unsqueeze(0) if input_ids.ndim == 1 else input_ids
        x = self.embed(ids)
        if x.requires_grad:
            x.retain_grad()
        emb_out = x

        biases = (
            self._build_routing_biases(example, route_strength=route_strength)
            if example is not None
            else [None] * self.num_layers
        )

        attns: list[torch.Tensor] = []
        hidden_grads: dict[int, torch.Tensor] = {}

        for ell, layer in enumerate(self.layers):
            x, attn_w = layer(x, active_mask=active_mask, attn_bias=biases[ell])
            if return_attentions:
                attns.append(attn_w.squeeze(0).detach())
            if record_hidden_grads and x.requires_grad:
                def _make_hook(layer_idx: int):
                    def _hook(grad: torch.Tensor) -> None:
                        hidden_grads[layer_idx] = grad.detach().squeeze(0)
                    return _hook
                x.register_hook(_make_hook(ell))

        logits = self.lm_head(self.ln_f(x)).squeeze(0)
        return {
            "logits": logits,
            "attentions": attns,
            "hidden_grads": hidden_grads,
            "embed_out": emb_out,
        }


def compute_two_hop_recall(
    example: TwoHopExample,
    active_result: ActiveSetResult,
) -> dict[str, float]:
    """Measure recall of bridge tokens `b`, prompt facts `p`, and complete 2-hop chain coverage.

    `joint_2hop_recall` is the fraction of planted causal `(p, b)` dependency pairs (with `p < b`)
    for which BOTH the prompt fact `p` and bridge token `b` are active — so selecting only prompt
    facts or only bridge tokens gives 0.0 complete-path coverage rather than 0.5.

    For the planted benchmark (selection-mechanics check only, see module docstring).
    """
    mask = active_result.active_mask.to(device=example.prompt_indices.device)
    bridge_rec = float(mask[example.bridge_indices].float().mean().item())
    prompt_rec = float(mask[example.prompt_indices].float().mean().item())

    p_pos = example.prompt_indices
    b_pos = example.bridge_indices
    causal_pairs = p_pos.unsqueeze(1) < b_pos.unsqueeze(0)  # [|P|, |B|]
    total_pairs = int(causal_pairs.sum().item())
    if total_pairs > 0:
        both_active = mask[p_pos].unsqueeze(1) & mask[b_pos].unsqueeze(0)
        joint_rec = float((both_active & causal_pairs).sum().item()) / float(total_pairs)
    else:
        joint_rec = 0.0

    return {
        "bridge_recall": bridge_rec,
        "prompt_recall": prompt_rec,
        "mean_span_recall": 0.5 * (bridge_rec + prompt_rec),
        "joint_2hop_recall": joint_rec,
        "active_ratio": float(active_result.active_ratio),
    }


def evaluate_two_hop_gradient_recovery(
    model: TwoHopCausalTransformer,
    example: TwoHopExample,
    active_result: ActiveSetResult,
    route_strength: float = 8.0,
) -> dict[str, Any]:
    """Compare exact full-BP vs. CDWB gradients on a PLANTED 2-hop example.

    Selection-mechanics check only: the model is the planted-circuit toy model, so the numbers
    describe the selection / detach code, not real-model behaviour (see module docstring).

    Returns recall metrics, prompt-embedding gradient cosine/rel_l2, global parameter gradient
    fidelity, adjoint-weighted leak ε̃_l, naive max leak, max inactive hidden-state grad, and
    `benchmark_kind` (= `PLANTED_BENCH_KIND`).
    """
    # 1. Exact full-BP reference pass (loss strictly supported on decision_indices S).
    model.zero_grad(set_to_none=True)
    out_ex = model(
        example.input_ids,
        example=example,
        active_mask=None,
        return_attentions=True,
        record_hidden_grads=False,
        route_strength=route_strength,
    )
    s_idx = example.decision_indices
    loss_ex = F.cross_entropy(out_ex["logits"][s_idx], example.target_ids[s_idx])
    loss_ex.backward()

    exact_param_grads = {
        name: p.grad.detach().clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }
    exact_prompt_grad = out_ex["embed_out"].grad.detach().squeeze(0)[example.prompt_indices].clone()
    exact_logits = out_ex["logits"].detach().clone()

    # 2. CDWB truncated backward pass under active_result.active_mask.
    model.zero_grad(set_to_none=True)
    out_ap = model(
        example.input_ids,
        example=example,
        active_mask=active_result.active_mask,
        return_attentions=True,
        record_hidden_grads=True,
        route_strength=route_strength,
    )
    loss_ap = F.cross_entropy(out_ap["logits"][s_idx], example.target_ids[s_idx])
    loss_ap.backward()

    approx_param_grads = {
        name: p.grad.detach().clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }
    approx_prompt_grad = out_ap["embed_out"].grad.detach().squeeze(0)[example.prompt_indices].clone()
    forward_max_diff = float((exact_logits - out_ap["logits"].detach()).abs().max().item())

    # Prompt-token gradient fidelity (directly measures 2-hop credit recovery s -> b -> p).
    prompt_fid = compute_grad_fidelity(
        {"prompt_embed": exact_prompt_grad},
        {"prompt_embed": approx_prompt_grad},
    )
    param_fid = compute_grad_fidelity(exact_param_grads, approx_param_grads)

    # Check exact zero inactive hidden gradients across all layers via shared hooks helper.
    inactive_grad_zero, max_inactive_grad = verify_inactive_grad_zero(
        out_ap["hidden_grads"], active_result.active_mask, atol=1e-7
    )

    weighted_leaks = compute_adjoint_weighted_leak(
        out_ap["attentions"], out_ap["hidden_grads"], active_result.active_mask
    )
    max_leaks = compute_max_attention_leak(out_ap["attentions"], active_result.active_mask)
    recall = compute_two_hop_recall(example, active_result)

    return {
        **recall,
        "benchmark_kind": PLANTED_BENCH_KIND,
        "forward_max_diff": forward_max_diff,
        "inactive_grad_zero": bool(inactive_grad_zero),
        "max_inactive_hidden_grad": max_inactive_grad,
        "prompt_grad_cosine": prompt_fid["cosine"],
        "prompt_grad_rel_l2": prompt_fid["rel_l2"],
        "global_grad_cosine": param_fid["cosine"],
        "global_grad_rel_l2": param_fid["rel_l2"],
        "per_layer_grad_fidelity": param_fid["per_layer"],
        "adjoint_weighted_leak_mean": float(sum(weighted_leaks) / max(1, len(weighted_leaks))),
        "max_attention_leak_mean": float(sum(max_leaks) / max(1, len(max_leaks))),
        "adjoint_weighted_leaks": weighted_leaks,
        "max_attention_leaks": max_leaks,
    }
