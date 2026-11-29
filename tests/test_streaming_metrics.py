"""Tests for the scale-safe streaming metrics paths used by the evaluation scripts.

Covers (letters refer to the review items):
  A. head-mean attention extraction == per-head extraction for selection; streaming tail mass
     and `compute_adjoint_weighted_leak_from_tail_mass` == the existing leak; the streaming path
     never holds more than one `[H, chunk, T]` probability tensor.
  B. `grad_fidelity_on_device` == `compute_grad_fidelity`; count-sketch hash reproducibility,
     unbiasedness and error scale; `GradStatsAccumulator` mean-level statistics vs brute force
     (exact mode, with and without groups); bias-corrected squared norm of a sample mean.
  C. `compute_mean_level_mse_ratio` numerics and its relation to the legacy crossover helper.
  D. hidden-gradient recording under gradient checkpointing and repeated forwards.
  E. explicit K/V layouts (T == num_key_value_heads) and a tiny Qwen3ForCausalLM.
  F. honest naming helpers (propagation-gain lower bound, head-sensitivity proxy).

All models are tiny and randomly initialised; nothing here exercises a real checkpoint or a GPU.
"""

from __future__ import annotations

import math
import weakref

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM

from cdwb.gradstats import (
    GradientSketcher,
    GradStatsAccumulator,
    _MASK64,
    _param_hash_keys,
    grad_fidelity_on_device,
    mean_sq_norm_stats,
    snapshot_grads_on_device,
)
from cdwb.hooks import (
    CDWBContext,
    _detach_inactive,
    extract_inactive_attention_mass,
    extract_layer_attentions_for_queries,
    get_decoder_layers,
    verify_inactive_grad_zero,
)
from cdwb.metrics import (
    _extract_active_tail_mass,
    compute_adjoint_weighted_leak,
    compute_adjoint_weighted_leak_from_tail_mass,
    compute_grad_fidelity,
    compute_max_attention_leak,
    compute_max_attention_leak_from_tail_mass,
    compute_mean_level_mse_ratio,
    compute_rlvr_nsr_crossover,
    end_to_end_throughput_gain,
    estimate_propagation_gain,
    head_sensitivity_weight_norm_proxy,
)
from cdwb.selection import select_active_set


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------


def _tiny_qwen2(seed: int = 0, layers: int = 4, hidden: int = 64, attn: str = "eager") -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=hidden,
        intermediate_size=2 * hidden,
        num_hidden_layers=layers,
        num_attention_heads=8,
        num_key_value_heads=2,  # GQA 4:1
        max_position_embeddings=256,
        tie_word_embeddings=True,
        attn_implementation=attn,
    )
    model = Qwen2ForCausalLM(cfg).to(dtype=torch.float32)
    model.eval()
    return model


def _tiny_qwen3(seed: int = 0, kv_heads: int = 2, attn: str = "eager") -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=8,
        num_key_value_heads=kv_heads,
        head_dim=8,
        max_position_embeddings=256,
        tie_word_embeddings=True,
        attn_implementation=attn,
    )
    model = Qwen3ForCausalLM(cfg).to(dtype=torch.float32)
    # Make the QK-norm gains non-trivial so a wrong k_norm treatment would change gradients.
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.k_norm.weight.uniform_(0.5, 1.5)
            layer.self_attn.q_norm.weight.uniform_(0.5, 1.5)
    model.eval()
    return model


def _loss_on(logits: torch.Tensor, input_ids: torch.Tensor, s_idx: torch.Tensor, adv: float = 1.0) -> torch.Tensor:
    lp = F.log_softmax(logits[:, s_idx, :].float(), dim=-1)
    tok = lp.gather(-1, input_ids[:, s_idx + 1].unsqueeze(-1)).squeeze(-1)
    return -adv * tok.mean()


def _grads(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def _window_mask(seq_len: int, s_idx: torch.Tensor, width: int = 3, prefix: int = 4) -> torch.Tensor:
    mask = torch.zeros(seq_len, dtype=torch.bool)
    for t in s_idx.tolist():
        mask[max(0, t - width) : t + 1] = True
    mask[:prefix] = True
    return mask


def _cdwb_backward(model, input_ids, s_idx, mask, **ctx_kwargs):
    model.zero_grad(set_to_none=True)
    with CDWBContext(model, mask, record_hidden_grads=True, **ctx_kwargs) as ctx:
        out = model(input_ids=input_ids, use_cache=False)
        logits = out.logits.detach().clone()
        _loss_on(out.logits, input_ids, s_idx).backward()
    return ctx, logits, _grads(model)


# --------------------------------------------------------------------------------------------
# A. attention extraction at scale
# --------------------------------------------------------------------------------------------


def test_head_mean_extraction_gives_identical_selection() -> None:
    model = _tiny_qwen2(seed=3)
    seq_len = 72
    torch.manual_seed(11)
    input_ids = torch.randint(4, 128, (1, seq_len))
    s_idx = torch.tensor([30, 41, 55, 68])

    full = extract_layer_attentions_for_queries(model, input_ids)  # [H, T, T]
    mean_full = extract_layer_attentions_for_queries(model, input_ids, head_reduce="mean")
    mean_chunked = extract_layer_attentions_for_queries(
        model, input_ids, head_reduce="mean", query_chunk_size=5
    )
    assert len(full) == len(mean_full) == len(mean_chunked) == 4
    for a, m, mc in zip(full, mean_full, mean_chunked):
        assert a.shape == (8, seq_len, seq_len)
        assert m.shape == (1, seq_len, seq_len) and m.dtype == torch.float32
        assert torch.allclose(m[0], a.mean(dim=0), atol=1e-6)
        assert torch.allclose(mc, m, atol=1e-6)

    # Selection only uses the head mean: [1, Q, T] tensors must select the same sets as [H, Q, T].
    for hops in (1, 2):
        for ratio in (0.2, 0.35):
            kw = dict(
                seq_len=seq_len, decision_indices=s_idx, window_size=3, target_ratio=ratio, num_hops=hops
            )
            ref = select_active_set(attn_weights=full, **kw)
            got = select_active_set(attn_weights=mean_full, **kw)
            assert torch.equal(ref.active_indices, got.active_indices)
            assert torch.equal(ref.anchor_indices, got.anchor_indices)

    # Compact query-subset form + attn_query_fn (what the real run uses), per-head vs head-mean.
    def _fn(reduce):
        return lambda q: extract_layer_attentions_for_queries(
            model, input_ids, query_indices=q, head_reduce=reduce, query_chunk_size=3
        )

    compact_full = extract_layer_attentions_for_queries(model, input_ids, query_indices=s_idx)
    compact_mean = extract_layer_attentions_for_queries(
        model, input_ids, query_indices=s_idx, head_reduce="mean", squeeze_batch=False
    )
    assert compact_mean[0].shape == (1, 1, s_idx.numel(), seq_len)
    kw = dict(seq_len=seq_len, decision_indices=s_idx, window_size=3, target_ratio=0.3, num_hops=2)
    ref = select_active_set(attn_weights=compact_full, attn_query_fn=_fn(None), **kw)
    got = select_active_set(attn_weights=compact_mean, attn_query_fn=_fn("mean"), **kw)
    full_ref = select_active_set(attn_weights=full, **kw)
    assert torch.equal(ref.active_indices, got.active_indices)
    assert torch.equal(full_ref.active_indices, got.active_indices)

    with pytest.raises(ValueError):
        extract_layer_attentions_for_queries(model, input_ids, head_reduce="max")


def test_query_chunking_does_not_change_attention() -> None:
    model = _tiny_qwen2(seed=4)
    torch.manual_seed(12)
    input_ids = torch.randint(4, 128, (1, 40))
    q_idx = torch.tensor([0, 3, 9, 17, 18, 30, 39])
    ref = extract_layer_attentions_for_queries(model, input_ids, query_indices=q_idx)
    for chunk in (1, 3, 100):
        got = extract_layer_attentions_for_queries(model, input_ids, query_indices=q_idx, query_chunk_size=chunk)
        for a, b in zip(ref, got):
            assert a.shape == b.shape
            assert torch.allclose(a, b, atol=1e-6)


@pytest.mark.parametrize("arch", ["qwen2", "qwen3"])
def test_streaming_tail_mass_and_leak_match_existing(arch: str) -> None:
    model = _tiny_qwen2(seed=5) if arch == "qwen2" else _tiny_qwen3(seed=5)
    seq_len = 56
    torch.manual_seed(13)
    input_ids = torch.randint(4, 128, (1, seq_len))
    s_idx = torch.tensor([22, 37, 50])
    mask = _window_mask(seq_len, s_idx)
    num_active = int(mask.sum())

    ctx, _, _ = _cdwb_backward(model, input_ids, s_idx, mask)
    hidden_grads = ctx.hidden_grads

    attn_full = extract_layer_attentions_for_queries(model, input_ids)  # [H, T, T] per layer
    ref_tail = [_extract_active_tail_mass(a, mask) for a in attn_full]

    for chunk in (None, 4, 1000):
        tail = extract_inactive_attention_mass(model, input_ids, mask, query_chunk_size=chunk)
        assert len(tail) == len(attn_full)
        for t, r in zip(tail, ref_tail):
            assert t.shape == (8, num_active) and t.dtype == torch.float32
            assert torch.allclose(t, r, atol=1e-5)

    tail = extract_inactive_attention_mass(model, input_ids, mask, query_chunk_size=4)
    torch.manual_seed(0)
    head_sens = [torch.rand(8) + 0.1 for _ in attn_full]

    for sens in (None, head_sens):
        ref = compute_adjoint_weighted_leak(attn_full, hidden_grads, mask, head_sensitivities=sens)
        # Same tail mass in -> exactly the same number out (shared core).
        same = compute_adjoint_weighted_leak_from_tail_mass(ref_tail, hidden_grads, mask, head_sensitivities=sens)
        assert same == ref
        # Streaming tail mass -> equal up to float32 summation order.
        got = compute_adjoint_weighted_leak_from_tail_mass(tail, hidden_grads, mask, head_sensitivities=sens)
        assert got == pytest.approx(ref, abs=1e-5)
        assert all(0.0 <= x <= 1.0 for x in got)
    assert max(ref) > 1e-3  # the comparison is not vacuous

    assert compute_max_attention_leak_from_tail_mass(ref_tail, mask) == compute_max_attention_leak(attn_full, mask)
    assert compute_max_attention_leak_from_tail_mass(tail, mask) == pytest.approx(
        compute_max_attention_leak(attn_full, mask), abs=1e-5
    )

    # Missing hidden grads -> unweighted, still identical between the two entry points.
    assert compute_adjoint_weighted_leak_from_tail_mass(ref_tail, {}, mask) == compute_adjoint_weighted_leak(
        attn_full, {}, mask
    )

    # Per-token-norm recording ([B, T, 1]) gives the same leak and the same zero check.
    ctx_n, _, _ = _cdwb_backward(model, input_ids, s_idx, mask, hidden_grad_reduce="token_norm")
    assert ctx_n.hidden_grads[0].shape == (1, seq_len, 1)
    leak_norm = compute_adjoint_weighted_leak_from_tail_mass(tail, ctx_n.hidden_grads, mask)
    leak_full = compute_adjoint_weighted_leak_from_tail_mass(tail, hidden_grads, mask)
    assert leak_norm == pytest.approx(leak_full, abs=1e-6)
    assert verify_inactive_grad_zero(ctx_n.hidden_grads, mask) == (True, 0.0)

    # Wrong number of query columns is an error, not a silent mis-weighting.
    with pytest.raises(ValueError):
        compute_adjoint_weighted_leak_from_tail_mass([t[:, :-1] for t in tail], hidden_grads, mask)


def test_streaming_tail_mass_holds_one_chunk_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every [1, H, c, T] probability tensor is released before the next one is created."""
    model = _tiny_qwen2(seed=6)
    seq_len = 48
    torch.manual_seed(14)
    input_ids = torch.randint(4, 128, (1, seq_len))
    mask = torch.zeros(seq_len, dtype=torch.bool)
    mask[::3] = True
    chunk = 4

    real_softmax = torch.softmax
    live: list[weakref.ref] = []
    shapes: list[tuple[int, ...]] = []
    max_alive = [0]

    def _spy(inp, *args, **kwargs):
        alive = sum(1 for r in live if r() is not None)
        max_alive[0] = max(max_alive[0], alive)
        out = real_softmax(inp, *args, **kwargs)
        if out.ndim == 4:
            shapes.append(tuple(out.shape))
            live.append(weakref.ref(out))
        return out

    monkeypatch.setattr(torch, "softmax", _spy)
    tail = extract_inactive_attention_mass(model, input_ids, mask, query_chunk_size=chunk)
    monkeypatch.undo()

    num_active = int(mask.sum())
    num_layers = len(get_decoder_layers(model))
    assert len(shapes) == num_layers * math.ceil(num_active / chunk)
    assert all(s[0] == 1 and s[1] == 8 and s[2] <= chunk and s[3] == seq_len for s in shapes)
    assert max_alive[0] == 0, "a previous [H, chunk, T] tensor was still alive when the next was computed"
    assert all(r() is None for r in live)
    assert all(t.shape == (8, num_active) for t in tail)


def test_fast_attention_matches_hf_on_qwen3() -> None:
    model = _tiny_qwen3(seed=7)
    torch.manual_seed(15)
    input_ids = torch.randint(4, 128, (1, 30))
    q_idx = torch.tensor([0, 5, 17, 29])
    with torch.no_grad():
        hf = model(input_ids=input_ids, output_attentions=True, use_cache=False)
    fast = extract_layer_attentions_for_queries(model, input_ids, query_indices=q_idx, query_chunk_size=3)
    assert len(fast) == len(hf.attentions)
    for a, ref in zip(fast, hf.attentions):
        assert torch.allclose(a, ref[0, :, q_idx, :].float(), atol=1e-5, rtol=1e-5)


# --------------------------------------------------------------------------------------------
# B. gradient statistics
# --------------------------------------------------------------------------------------------


def _exact_and_cdwb_grads(model, input_ids, s_idx, mask, adv: float = 1.0):
    model.zero_grad(set_to_none=True)
    out = model(input_ids=input_ids, use_cache=False)
    _loss_on(out.logits, input_ids, s_idx, adv).backward()
    exact = _grads(model)
    model.zero_grad(set_to_none=True)
    with CDWBContext(model, mask):
        out = model(input_ids=input_ids, use_cache=False)
        _loss_on(out.logits, input_ids, s_idx, adv).backward()
    return exact, _grads(model)


def test_on_device_fidelity_matches_compute_grad_fidelity() -> None:
    model = _tiny_qwen2(seed=8)
    seq_len = 48
    torch.manual_seed(16)
    input_ids = torch.randint(4, 128, (1, seq_len))
    s_idx = torch.tensor([20, 33, 45])
    mask = _window_mask(seq_len, s_idx)

    # Exact backward, keep the reference on the model's device (clone and zero-copy variants).
    model.zero_grad(set_to_none=True)
    out = model(input_ids=input_ids, use_cache=False)
    _loss_on(out.logits, input_ids, s_idx).backward()
    exact_cpu = _grads(model)
    ref_clone = snapshot_grads_on_device(model)
    ref_f64 = snapshot_grads_on_device(model, dtype=torch.float64)
    live_ptrs = {n: p.grad.data_ptr() for n, p in model.named_parameters() if p.grad is not None}
    ref_steal = snapshot_grads_on_device(model, steal=True)
    assert all(p.grad is None for p in model.parameters())
    assert all(ref_steal[n].data_ptr() == live_ptrs[n] for n in ref_steal)  # zero-copy
    assert all(ref_clone[n].data_ptr() != live_ptrs[n] for n in ref_clone)

    # Approximate backward: live .grad now holds the CDWB gradient.
    with CDWBContext(model, mask):
        out = model(input_ids=input_ids, use_cache=False)
        _loss_on(out.logits, input_ids, s_idx).backward()
    approx_cpu = _grads(model)

    want = compute_grad_fidelity(exact_cpu, approx_cpu)
    assert 0.05 < want["rel_l2"] < 2.0  # a real approximation, not a trivial comparison

    f64_before = {n: t.clone() for n, t in ref_f64.items()}
    for ref in (ref_clone, ref_steal, ref_f64):
        for chunk in (97, 1 << 22):
            got = grad_fidelity_on_device(ref, model, chunk_elems=chunk)
            for key in ("cosine", "rel_l2", "exact_norm", "approx_norm", "diff_norm"):
                assert got[key] == pytest.approx(want[key], rel=1e-10, abs=1e-14), key
            assert set(got["per_layer"]) == set(want["per_layer"]) == {0, 1, 2, 3}
            for idx, layer_want in want["per_layer"].items():
                for key, val in layer_want.items():
                    assert got["per_layer"][idx][key] == pytest.approx(val, rel=1e-10, abs=1e-14)
            assert got["exact_sq"] == pytest.approx(want["exact_norm"] ** 2, rel=1e-10)
            assert got["diff_sq"] == pytest.approx(want["diff_norm"] ** 2, rel=1e-10)
            assert got["num_elements"] == sum(t.numel() for t in exact_cpu.values())
    # The stored reference is never modified (not even when it is already float64).
    assert all(torch.equal(ref_f64[n], f64_before[n]) for n in ref_f64)

    # Mapping input and missing-gradient conventions agree with compute_grad_fidelity too.
    some = next(n for n in approx_cpu if "layers.1." in n)
    approx_missing = {n: (None if n == some else g) for n, g in approx_cpu.items()}
    want_missing = compute_grad_fidelity(exact_cpu, approx_missing)
    got_missing = grad_fidelity_on_device(ref_clone, approx_missing, chunk_elems=1000)
    assert got_missing["rel_l2"] == pytest.approx(want_missing["rel_l2"], rel=1e-10)
    assert got_missing["cosine"] == pytest.approx(want_missing["cosine"], rel=1e-10)

    with pytest.raises(KeyError):
        grad_fidelity_on_device({"not.a.parameter": torch.zeros(3)}, model)


def test_sketch_hash_is_reproducible_and_chunk_independent() -> None:
    def _fmix(x: int) -> int:
        x ^= x >> 33
        x = (x * 0xFF51AFD7ED558CCD) & _MASK64
        x ^= x >> 33
        x = (x * 0xC4CEB9FE1A85EC53) & _MASK64
        x ^= x >> 33
        return x

    # The tensor hash equals a pure-Python (mod 2**64) reference: wrapping int64 arithmetic.
    for k in (1 << 10, 1000):
        sk = GradientSketcher(k=k, seed=7)
        name = "model.layers.3.self_attn.k_proj.weight"
        mult, offset = _param_hash_keys(7, name)
        start, stop = 123_456_789_000, 123_456_789_064  # large indices exercise overflow
        bucket, negative = sk.element_hash(name, start, stop)
        ref = [_fmix((i * (mult & _MASK64) + (offset & _MASK64)) & _MASK64) for i in range(start, stop)]
        assert bucket.tolist() == [((r >> 1) & ((1 << 62) - 1)) % k for r in ref]
        assert negative.tolist() == [bool(r & 1) for r in ref]

    # Different seed or name -> different hash stream.
    sk = GradientSketcher(k=1 << 10, seed=7)
    b0, _ = sk.element_hash("a", 0, 256)
    b1, _ = sk.element_hash("b", 0, 256)
    b2, _ = GradientSketcher(k=1 << 10, seed=8).element_hash("a", 0, 256)
    assert (b0 != b1).float().mean() > 0.9 and (b0 != b2).float().mean() > 0.9

    # Sketches do not depend on chunking, are linear, and regenerate identically.
    torch.manual_seed(0)
    named = {"w1": torch.randn(7, 31), "w2": torch.randn(500), "w3": torch.randn(3, 4, 5)}
    other = {n: torch.randn_like(t) for n, t in named.items()}
    s_small = GradientSketcher(k=64, seed=1, chunk_elems=13).sketch_named(named)
    s_big = GradientSketcher(k=64, seed=1, chunk_elems=1 << 20).sketch_named(named)
    assert s_small.shape == (64,) and s_small.dtype == torch.float64
    assert torch.allclose(s_small, s_big, atol=1e-12)
    assert torch.equal(s_big, GradientSketcher(k=64, seed=1, chunk_elems=1 << 20).sketch_named(named))
    sk = GradientSketcher(k=64, seed=1)
    diff = {n: named[n] - other[n] for n in named}
    assert torch.allclose(sk.sketch_named(diff), sk.sketch_named(named) - sk.sketch_named(other), atol=1e-5)
    # Sketch of one tensor does not depend on which other parameters exist (name-keyed hash).
    split = sk.sketch_named({"w1": named["w1"]}) + sk.sketch_named({"w2": named["w2"], "w3": named["w3"]})
    assert torch.allclose(sk.sketch_named(named), split, atol=1e-12)


def test_countsketch_unbiased_with_documented_variance() -> None:
    torch.manual_seed(1)
    dim, k, trials = 6000, 128, 600
    x = torch.randn(dim, dtype=torch.float64)
    y = 0.6 * x + 0.8 * torch.randn(dim, dtype=torch.float64)
    xx, yy, xy = float(x @ x), float(y @ y), float(x @ y)

    dots, sqs = [], []
    for seed in range(trials):
        sk = GradientSketcher(k=k, seed=seed)
        sx = sk.sketch_named({"p": x})
        sy = sk.sketch_named({"p": y})
        dots.append(float(sx @ sy))
        sqs.append(float(sx @ sx))
    dots_t = torch.tensor(dots, dtype=torch.float64)
    sqs_t = torch.tensor(sqs, dtype=torch.float64)

    # Unbiased: the mean over seeds is within 4 standard errors of the true value.
    assert abs(float(dots_t.mean()) - xy) < 4.0 * float(dots_t.std()) / math.sqrt(trials)
    assert abs(float(sqs_t.mean()) - xx) < 4.0 * float(sqs_t.std()) / math.sqrt(trials)

    # Error scale matches the documented variance formulas.
    var_dot = (xx * yy + xy**2 - 2.0 * float((x**2 * y**2).sum())) / k
    var_sq = 2.0 * (xx**2 - float((x**4).sum())) / k
    assert float(dots_t.var()) == pytest.approx(var_dot, rel=0.25)
    assert float(sqs_t.var()) == pytest.approx(var_sq, rel=0.25)
    assert var_dot <= GradientSketcher.inner_product_variance_bound(xx, yy, xy, k)
    rel_std = float(sqs_t.std()) / xx
    assert rel_std == pytest.approx(math.sqrt(2.0 / k), rel=0.2)
    assert GradientSketcher(k=k).rel_std_sq_norm == pytest.approx(math.sqrt(2.0 / k))

    # Linearity keeps RELATIVE accuracy for a small difference: ||S(x - x')||² vs ||x - x'||².
    x_close = x + 1e-3 * torch.randn(dim, dtype=torch.float64)
    true_small = float((x - x_close) @ (x - x_close))
    rel_errs = []
    for seed in range(50):
        sk = GradientSketcher(k=k, seed=seed)
        d = sk.sketch_named({"p": x}) - sk.sketch_named({"p": x_close})
        rel_errs.append(abs(float(d @ d) - true_small) / true_small)
    assert max(rel_errs) < 6.0 * math.sqrt(2.0 / k)


def test_exact_mode_sketch_is_flattened_gradient() -> None:
    model = _tiny_qwen2(seed=9, layers=2, hidden=32)
    torch.manual_seed(17)
    input_ids = torch.randint(4, 128, (1, 24))
    model.zero_grad(set_to_none=True)
    out = model(input_ids=input_ids, use_cache=False)
    _loss_on(out.logits, input_ids, torch.tensor([10, 20])).backward()
    sk = GradientSketcher(mode="exact")
    vec = sk.sketch_grads(model)
    want = torch.cat([p.grad.reshape(-1).double() for _, p in model.named_parameters() if p.requires_grad])
    assert torch.equal(vec, want)
    assert sk.is_exact and sk.rel_std_sq_norm == 0.0 and sk.describe()["k"] is None
    with pytest.raises(ValueError):
        GradientSketcher(mode="exact", exact_max_elems=10).sketch_grads(model)

    # Count-sketch from live .grad equals count-sketch of the same named tensors.
    cs = GradientSketcher(k=512, seed=2, chunk_elems=1000)
    named = {n: p.grad for n, p in model.named_parameters() if p.requires_grad}
    assert torch.allclose(cs.sketch_grads(model), cs.sketch_named(named), atol=1e-12)
    # ... and its squared norm is close to the true one (512 buckets -> ~6% std).
    est = float(cs.sketch_grads(model) @ cs.sketch_grads(model))
    assert est == pytest.approx(float(want @ want), rel=0.35)


def _collect_rollout_grads(num_rollouts: int = 6):
    """Exact and CDWB flattened float64 gradients of a tiny model for several synthetic rollouts."""
    model = _tiny_qwen2(seed=10, layers=2, hidden=32)
    seq_len = 40
    sk_exact = GradientSketcher(mode="exact")
    sk_count = GradientSketcher(k=4096, seed=5, chunk_elems=5000)
    rows = []
    for i in range(num_rollouts):
        gen = torch.Generator().manual_seed(100 + i)
        input_ids = torch.randint(4, 128, (1, seq_len), generator=gen)
        s_idx = torch.tensor([14 + i, 25 + i, 36])
        mask = _window_mask(seq_len, s_idx, width=2, prefix=2)
        adv = 1.0 if i % 2 == 0 else -0.7
        rec = {}
        for cfg, ctx_mask in (("exact", None), ("cdwb", mask)):
            model.zero_grad(set_to_none=True)
            if ctx_mask is None:
                out = model(input_ids=input_ids, use_cache=False)
                _loss_on(out.logits, input_ids, s_idx, adv).backward()
            else:
                with CDWBContext(model, ctx_mask):
                    out = model(input_ids=input_ids, use_cache=False)
                    _loss_on(out.logits, input_ids, s_idx, adv).backward()
            rec[cfg] = (sk_exact.sketch_grads(model), sk_count.sketch_grads(model))
        rows.append(rec)
    return rows, sk_exact, sk_count


def _brute_force(g: torch.Tensor, gh: torch.Tensor) -> dict[str, float]:
    """Mean-level statistics from stacked full unit gradients g, ĝ of shape [G, P] (float64)."""
    n = g.shape[0]
    mean_g, mean_h = g.mean(0), gh.mean(0)
    d = g - gh
    mean_d = d.mean(0)

    def _var_of_mean(u: torch.Tensor) -> float:
        return float(((u - u.mean(0)) ** 2).sum() / (n * (n - 1)))

    def _ustat(a: torch.Tensor, b: torch.Tensor) -> float:
        tot = 0.0
        for i in range(n):
            for j in range(n):
                if i != j:
                    tot += float(a[i] @ b[j])
        return tot / (n * (n - 1))

    return {
        "signal_sq": float(mean_g @ mean_g),
        "mc_var": _var_of_mean(g),
        "signal_sq_unbiased": _ustat(g, g),
        "bias_sq": float(mean_d @ mean_d),
        "bias_var": _var_of_mean(d),
        "bias_sq_unbiased": _ustat(d, d),
        "rel_bias": float(mean_d.norm() / mean_g.norm()),
        "cos_means": float(mean_g @ mean_h / (mean_g.norm() * mean_h.norm())),
        "cross_unbiased": _ustat(g, gh),
        "approx_sq_unbiased": _ustat(gh, gh),
        "approx_var": _var_of_mean(gh),
    }


def test_accumulator_matches_bruteforce_in_exact_mode() -> None:
    rows, sk_exact, sk_count = _collect_rollout_grads(6)
    g = torch.stack([r["exact"][0] for r in rows])
    gh = torch.stack([r["cdwb"][0] for r in rows])

    # ---- ungrouped: every rollout is a unit ----
    acc = GradStatsAccumulator(exact_name="exact", sketcher=sk_exact)
    for i, r in enumerate(rows):
        acc.add("exact", r["exact"][0], rollout_id=i)
        acc.add("cdwb@0.2", r["cdwb"][0], rollout_id=i)
    assert acc.configs() == ["exact", "cdwb@0.2"] and acc.num_units("exact") == 6
    bf = _brute_force(g, gh)
    sig = acc.signal_stats()
    assert sig["num_units"] == 6 and sig["num_rollouts"] == 6
    assert sig["signal_sq_naive"] == pytest.approx(bf["signal_sq"], rel=1e-9)
    assert sig["signal_norm_naive"] == pytest.approx(math.sqrt(bf["signal_sq"]), rel=1e-9)
    assert sig["mc_var_of_mean"] == pytest.approx(bf["mc_var"], rel=1e-9)
    assert sig["per_unit_var"] == pytest.approx(6 * bf["mc_var"], rel=1e-9)
    assert sig["signal_sq_unbiased"] == pytest.approx(bf["signal_sq_unbiased"], rel=1e-8, abs=1e-12 * bf["mc_var"])
    # The bias correction is exactly "naive minus MC variance of the mean".
    assert sig["signal_sq_unbiased"] == pytest.approx(
        bf["signal_sq"] - bf["mc_var"], rel=1e-8, abs=1e-12 * bf["mc_var"]
    )
    assert sig["nsr_of_mean_naive"] == pytest.approx(math.sqrt(bf["mc_var"] / bf["signal_sq"]), rel=1e-9)
    if bf["signal_sq_unbiased"] > 0:
        assert sig["nsr_of_mean"] == pytest.approx(math.sqrt(bf["mc_var"] / bf["signal_sq_unbiased"]), rel=1e-7)
    else:
        assert sig["nsr_of_mean"] is None
    assert sig["signal_sq_se"] is not None and sig["signal_sq_se"] >= 0.0

    # Agreement with the legacy brute-force helper on the quantities it defines.
    legacy = compute_rlvr_nsr_crossover(list(g), rel_bias=0.0)
    assert sig["signal_norm_naive"] == pytest.approx(legacy["signal_norm"], rel=1e-9)
    assert sig["mc_var_of_mean"] == pytest.approx(legacy["mc_var"], rel=1e-9)
    assert sig["nsr_of_mean_naive"] == pytest.approx(legacy["nsr"], rel=1e-9)

    bias = acc.bias_stats("cdwb@0.2")
    assert bias["bias_sq_naive"] == pytest.approx(bf["bias_sq"], rel=1e-9)
    assert bias["rel_bias_naive"] == pytest.approx(bf["rel_bias"], rel=1e-9)
    assert bias["bias_var_of_mean"] == pytest.approx(bf["bias_var"], rel=1e-9)
    assert bias["bias_sq_unbiased"] == pytest.approx(bf["bias_sq_unbiased"], rel=1e-8, abs=1e-12 * bf["bias_var"])
    assert bias["cosine_of_means_naive"] == pytest.approx(bf["cos_means"], rel=1e-9)
    assert bias["approx_mc_var_of_mean"] == pytest.approx(bf["approx_var"], rel=1e-9)
    assert bias["reference_mc_var_of_mean"] == pytest.approx(bf["mc_var"], rel=1e-9)
    assert bias["bias_to_var_ratio"] == pytest.approx(max(0.0, bf["bias_sq_unbiased"]) / bf["mc_var"], rel=1e-8)
    if bf["signal_sq_unbiased"] > 0 and bf["approx_sq_unbiased"] > 0:
        want_cos = bf["cross_unbiased"] / math.sqrt(bf["signal_sq_unbiased"] * bf["approx_sq_unbiased"])
        assert bias["cosine_of_means_unbiased"] == pytest.approx(want_cos, rel=1e-7)
    assert bias["min_detectable_bias_sq"] == pytest.approx(2.0 * bias["bias_sq_se"])
    assert bias["bias_sq_upper"] == pytest.approx(bias["bias_sq_unbiased"] + 2.0 * bias["bias_sq_se"])
    # The approximation is genuinely different from the exact gradient here.
    assert bias["rel_bias_naive"] > 1e-3

    report = acc.report()
    assert report["sketch"]["mode"] == "exact" and report["signal"]["config"] == "exact"
    assert report["configs"]["cdwb@0.2"]["bias_sq_naive"] == pytest.approx(bf["bias_sq"], rel=1e-9)

    # ---- grouped: 3 groups of 2 rollouts, the unit is the group mean ----
    acc_g = GradStatsAccumulator(sketcher=sk_exact)
    for i, r in enumerate(rows):
        acc_g.add("exact", r["exact"][0], rollout_id=i, group=i // 2)
        acc_g.add("cdwb", r["cdwb"][0], rollout_id=i, group=i // 2)
    g_grp = g.reshape(3, 2, -1).mean(1)
    gh_grp = gh.reshape(3, 2, -1).mean(1)
    bf_g = _brute_force(g_grp, gh_grp)
    sig_g = acc_g.signal_stats()
    assert sig_g["num_units"] == 3 and sig_g["num_rollouts"] == 6
    assert (sig_g["group_size_min"], sig_g["group_size_max"]) == (2, 2)
    # Equal group sizes: the mean over groups is the mean over rollouts ...
    assert sig_g["signal_sq_naive"] == pytest.approx(bf["signal_sq"], rel=1e-9)
    # ... but the variance is computed between groups.
    assert sig_g["mc_var_of_mean"] == pytest.approx(bf_g["mc_var"], rel=1e-9)
    bias_g = acc_g.bias_stats("cdwb")
    assert bias_g["bias_sq_naive"] == pytest.approx(bf["bias_sq"], rel=1e-9)
    assert bias_g["bias_var_of_mean"] == pytest.approx(bf_g["bias_var"], rel=1e-9)
    assert bias_g["bias_sq_unbiased"] == pytest.approx(bf_g["bias_sq_unbiased"], rel=1e-8, abs=1e-12 * bf_g["bias_var"])

    # ---- count-sketch mode approximates the exact-mode report within its documented error ----
    acc_s = GradStatsAccumulator(sketcher=sk_count)
    for i, r in enumerate(rows):
        acc_s.add("exact", r["exact"][1], rollout_id=i)
        acc_s.add("cdwb@0.2", r["cdwb"][1], rollout_id=i)
    tol = 6.0 * sk_count.rel_std_sq_norm  # 6 sigma of the sqrt(2/k) bound, k = 4096 -> 13%
    sig_s = acc_s.signal_stats()
    bias_s = acc_s.bias_stats("cdwb@0.2")
    assert sig_s["signal_sq_naive"] == pytest.approx(bf["signal_sq"], rel=tol)
    assert sig_s["mc_var_of_mean"] == pytest.approx(bf["mc_var"], rel=tol)
    assert bias_s["bias_sq_naive"] == pytest.approx(bf["bias_sq"], rel=tol)
    assert bias_s["bias_var_of_mean"] == pytest.approx(bf["bias_var"], rel=tol)
    assert acc_s.report()["sketch"]["k"] == 4096

    # ---- state round trip ----
    acc2 = GradStatsAccumulator()
    acc2.load_state_dict(acc_g.state_dict())
    assert acc2.bias_stats("cdwb") == bias_g and acc2.signal_stats() == sig_g


def test_accumulator_rejects_bad_input() -> None:
    acc = GradStatsAccumulator()
    acc.add("exact", torch.ones(8), rollout_id=0)
    with pytest.raises(ValueError):
        acc.add("exact", torch.ones(8), rollout_id=0)  # duplicate rollout
    with pytest.raises(ValueError):
        acc.add("exact", torch.ones(9), rollout_id=1)  # dimension mismatch
    with pytest.raises(ValueError):
        acc.add("exact", torch.tensor([1.0, float("nan")] + [0.0] * 6), rollout_id=2)  # NaN gradient
    with pytest.raises(ValueError):
        acc.add("exact", torch.ones(2, 4), rollout_id=3)

    acc.add("exact", 2 * torch.ones(8), rollout_id=1)
    acc.add("cdwb", torch.ones(8), rollout_id=0)
    with pytest.raises(ValueError):
        acc.bias_stats("cdwb")  # rollout 1 missing for cdwb -> not paired
    assert "error" in acc.report()["configs"]["cdwb"]

    # Too few units: variance / SE entries are None rather than made-up numbers.
    one = GradStatsAccumulator()
    one.add("exact", torch.ones(4), rollout_id=0)
    s1 = one.signal_stats()
    assert s1["mc_var_of_mean"] is None and s1["signal_sq_unbiased"] is None and s1["nsr_of_mean"] is None
    assert s1["signal_distinguishable_from_zero"] is False
    one.add("exact", torch.zeros(4), rollout_id=1)
    s2 = one.signal_stats()
    assert s2["mc_var_of_mean"] is not None and s2["signal_sq_se"] is None
    assert s2["signal_distinguishable_from_zero"] is False


def test_bias_corrected_squared_norm_of_sample_mean() -> None:
    """||mean||² is biased up by var/n; the U-statistic is not, and flags an unresolved signal."""
    torch.manual_seed(3)
    dim, n, trials, sigma = 40, 8, 400, 1.0
    mu = torch.zeros(dim, dtype=torch.float64)
    mu[:4] = 0.25  # ||mu||² = 0.25, much smaller than tr(Sigma)/n = 40/8 = 5
    mu_sq = float(mu @ mu)

    naive, unbiased, var_hat, flags = [], [], [], []
    for _ in range(trials):
        u = mu + sigma * torch.randn(n, dim, dtype=torch.float64)
        st = mean_sq_norm_stats(u)
        naive.append(st["mean_sq_naive"])
        unbiased.append(st["mean_sq_unbiased"])
        var_hat.append(st["var_of_mean"])
        flags.append(st["distinguishable_from_zero"])
        # Identity: unbiased = naive - var_of_mean; brute-force U-statistic agrees.
        assert st["mean_sq_unbiased"] == pytest.approx(st["mean_sq_naive"] - st["var_of_mean"], abs=1e-9)
    naive_t, unb_t, var_t = (torch.tensor(v, dtype=torch.float64) for v in (naive, unbiased, var_hat))

    true_var_of_mean = sigma**2 * dim / n
    se = lambda t: float(t.std()) / math.sqrt(trials)  # noqa: E731
    assert abs(float(var_t.mean()) - true_var_of_mean) < 4 * se(var_t)
    assert abs(float(unb_t.mean()) - mu_sq) < 4 * se(unb_t)  # unbiased for ||mu||²
    assert abs(float(naive_t.mean()) - (mu_sq + true_var_of_mean)) < 4 * se(naive_t)  # biased by var/n
    assert float(naive_t.mean()) > 10 * mu_sq
    assert (unb_t < 0).any()  # the unbiased estimate can be negative
    # A signal this far below the noise is (correctly) not declared resolved most of the time.
    assert sum(flags) / trials < 0.35

    # Pure noise: false-positive rate of the 2-sigma flag stays small.
    fp = sum(
        mean_sq_norm_stats(torch.randn(n, dim, dtype=torch.float64))["distinguishable_from_zero"]
        for _ in range(trials)
    )
    assert fp / trials < 0.10

    # Strong signal: resolved, and the jackknife SE has the right order of magnitude.
    mu_big = torch.full((dim,), 2.0, dtype=torch.float64)
    ests, ses, hits = [], [], 0
    for _ in range(200):
        st = mean_sq_norm_stats(mu_big + torch.randn(n, dim, dtype=torch.float64))
        ests.append(st["mean_sq_unbiased"])
        ses.append(st["mean_sq_se"])
        hits += st["distinguishable_from_zero"]
    assert hits == 200
    emp_sd = float(torch.tensor(ests).std())
    assert 0.6 * emp_sd < float(torch.tensor(ses).mean()) < 2.0 * emp_sd

    # Accumulator view of the same thing: a systematic small error is a large MEAN-level bias.
    acc = GradStatsAccumulator()
    torch.manual_seed(4)
    signal = torch.zeros(dim, dtype=torch.float64)
    signal[0] = 0.5
    systematic = torch.zeros(dim, dtype=torch.float64)
    systematic[1] = 0.5  # same error in every rollout
    per_rollout_rel = []
    for i in range(64):
        g = signal + 3.0 * torch.randn(dim, dtype=torch.float64)
        gh = g - systematic
        per_rollout_rel.append(float((g - gh).norm() / g.norm()))
        acc.add("exact", g, rollout_id=i)
        acc.add("approx", gh, rollout_id=i)
    b = acc.bias_stats("approx")
    mean_per_rollout_rel = sum(per_rollout_rel) / len(per_rollout_rel)
    assert mean_per_rollout_rel < 0.05  # looks tiny per rollout ...
    assert b["bias_norm_naive"] == pytest.approx(0.5, rel=1e-9)  # ... but is as large as the signal
    assert b["bias_distinguishable_from_zero"] is True
    assert b["bias_sq_unbiased"] == pytest.approx(0.25, rel=1e-6)  # zero-variance difference
    assert b["rel_bias_naive"] > 5 * mean_per_rollout_rel


def test_sketching_inflates_standard_error_as_documented() -> None:
    """SE of a bias-corrected squared norm ~ sqrt(2) V sqrt(1/r_eff + 1/k); the jackknife sees it."""
    torch.manual_seed(6)
    dim, n, k, trials = 8000, 12, 256, 30
    se_sketch, se_exact, u_sketch, var_of_mean = [], [], [], []
    for trial in range(trials):
        units = torch.randn(n, dim, dtype=torch.float64)  # mean 0, effective rank = dim >> k
        sk = GradientSketcher(k=k, seed=trial)
        sketched = torch.stack([sk.sketch_named({"p": row}) for row in units])
        a, b = mean_sq_norm_stats(sketched), mean_sq_norm_stats(units)
        se_sketch.append(a["mean_sq_se"])
        se_exact.append(b["mean_sq_se"])
        u_sketch.append(a["mean_sq_unbiased"])
        var_of_mean.append(b["var_of_mean"])
    v = sum(var_of_mean) / trials
    predicted = math.sqrt(2.0) * v * math.sqrt(1.0 / dim + 1.0 / k)
    empirical = float(torch.tensor(u_sketch).std())
    mean_jk = sum(se_sketch) / trials
    assert empirical == pytest.approx(predicted, rel=0.5)
    assert 0.8 * empirical < mean_jk < 2.5 * empirical  # jackknife: right order, conservative
    assert mean_jk > 3.0 * (sum(se_exact) / trials)  # the sketch, not sampling, sets the floor here


def test_bf16_dtype_paths() -> None:
    """The real run is bf16: exercise the same casts (bf16 -> float32/float64) on a tiny model."""
    model = _tiny_qwen3(seed=50, attn="sdpa").to(torch.bfloat16)
    seq_len = 40
    torch.manual_seed(51)
    input_ids = torch.randint(4, 128, (1, seq_len))
    s_idx = torch.tensor([15, 27, 36])
    mask = _window_mask(seq_len, s_idx, width=2, prefix=3)

    with torch.no_grad():
        ref_logits = model(input_ids=input_ids, use_cache=False).logits.clone()
    model.zero_grad(set_to_none=True)
    out = model(input_ids=input_ids, use_cache=False)
    _loss_on(out.logits, input_ids, s_idx).backward()
    exact_cpu = _grads(model)
    ref = snapshot_grads_on_device(model, steal=True)
    assert all(t.dtype == torch.bfloat16 for t in ref.values())  # lossless: the grad's own dtype

    with CDWBContext(model, mask, record_hidden_grads=True, hidden_grad_reduce="token_norm") as ctx:
        out = model(input_ids=input_ids, use_cache=False)
        assert torch.equal(out.logits, ref_logits)
        _loss_on(out.logits, input_ids, s_idx).backward()
    assert verify_inactive_grad_zero(ctx.hidden_grads, mask, atol=0.0) == (True, 0.0)
    assert ctx.hidden_grads[0].dtype == torch.float32

    want = compute_grad_fidelity(exact_cpu, _grads(model))
    got = grad_fidelity_on_device(ref, model, chunk_elems=1000)
    assert got["cosine"] == pytest.approx(want["cosine"], rel=1e-10)
    assert got["rel_l2"] == pytest.approx(want["rel_l2"], rel=1e-10)

    sketch = GradientSketcher(mode="exact").sketch_grads(model)
    assert sketch.dtype == torch.float64 and float(sketch @ sketch) == pytest.approx(got["approx_sq"], rel=1e-10)
    assert GradientSketcher(k=128).sketch_grads(model).dtype == torch.float64

    tail = extract_inactive_attention_mass(model, input_ids, mask, query_chunk_size=4)
    full = extract_layer_attentions_for_queries(model, input_ids)
    assert all(t.dtype == torch.float32 for t in tail)
    assert compute_adjoint_weighted_leak_from_tail_mass(tail, ctx.hidden_grads, mask) == pytest.approx(
        compute_adjoint_weighted_leak(full, ctx.hidden_grads, mask), abs=1e-5
    )
    mean_attn = extract_layer_attentions_for_queries(
        model, input_ids, query_indices=s_idx, head_reduce="mean", query_chunk_size=2
    )
    assert mean_attn[0].shape == (1, 3, seq_len) and mean_attn[0].dtype == torch.float32
    assert torch.allclose(mean_attn[0].sum(-1), torch.ones(1, 3), atol=1e-5)


# --------------------------------------------------------------------------------------------
# C. Corollary-1 from mean-level quantities
# --------------------------------------------------------------------------------------------


def test_mean_level_mse_ratio_numerics() -> None:
    res = compute_mean_level_mse_ratio(bias_sq=0.3, mc_var=2.0, throughput_gains=(1.0, 1.25, 2.0))
    assert res["bias_to_var_ratio"] == pytest.approx(0.15)
    for m in (1.0, 1.25, 2.0):
        entry = res["per_gain"][m]
        assert entry["mse_ratio"] == pytest.approx(0.3 / 2.0 + 1.0 / m)
        assert entry["variance_term"] == pytest.approx(1.0 / m)
        assert entry["max_bias_to_var_for_dominance"] == pytest.approx(1.0 - 1.0 / m)
        assert entry["approx_dominates"] == (0.15 + 1.0 / m < 1.0)
    assert res["per_gain"][1.0]["approx_dominates"] is False  # no throughput gain -> cannot win
    assert res["per_gain"][1.25]["approx_dominates"] is True  # 0.15 + 0.8 < 1
    # Zero bias: the ratio is exactly 1/M.
    assert compute_mean_level_mse_ratio(0.0, 5.0, (4.0,))["per_gain"][4.0]["mse_ratio"] == pytest.approx(0.25)

    # A bias that is harmless at M = 2.5 (learner speedup) loses at the end-to-end M ~ 1.2.
    m_e2e = end_to_end_throughput_gain(learner_speedup=2.5, learner_fraction=0.25)
    assert m_e2e == pytest.approx(1.0 / (0.75 + 0.1))
    assert 1.1 < m_e2e < 1.3
    res2 = compute_mean_level_mse_ratio(bias_sq=0.4, mc_var=1.0, throughput_gains=(2.5, m_e2e))
    assert res2["per_gain"][2.5]["approx_dominates"] is True
    assert res2["per_gain"][m_e2e]["approx_dominates"] is False
    assert end_to_end_throughput_gain(2.5, 1.0) == pytest.approx(2.5)
    assert end_to_end_throughput_gain(2.5, 0.0) == pytest.approx(1.0)

    # Negative (bias-corrected) estimates are clamped and flagged.
    neg = compute_mean_level_mse_ratio(-0.1, 1.0, (2.0,))
    assert neg["bias_sq"] == 0.0 and neg["bias_sq_clamped"] is True
    assert neg["per_gain"][2.0]["mse_ratio"] == pytest.approx(0.5)

    # Variance of the approximate estimator, and rescaling to the training batch size.
    av = compute_mean_level_mse_ratio(0.2, 1.0, (2.0,), approx_mc_var=1.5)
    assert av["per_gain"][2.0]["mse_ratio"] == pytest.approx(0.2 + 1.5 / 2.0)
    rs = compute_mean_level_mse_ratio(0.2, 1.0, (2.0,), num_units_measured=16, num_units_train=64)
    assert rs["mc_var"] == pytest.approx(0.25) and rs["var_rescale"] == pytest.approx(0.25)
    assert rs["per_gain"][2.0]["mse_ratio"] == pytest.approx(0.2 / 0.25 + 0.5)  # bias matters 4x more

    zero_both = compute_mean_level_mse_ratio(0.0, 0.0, (2.0,))["per_gain"][2.0]
    assert math.isnan(zero_both["mse_ratio"]) and zero_both["approx_dominates"] is False
    assert math.isinf(compute_mean_level_mse_ratio(0.1, 0.0, (2.0,))["per_gain"][2.0]["mse_ratio"])
    for bad in (dict(throughput_gains=(0.0,)), dict(num_units_measured=4), dict(approx_mc_var=-1.0)):
        with pytest.raises(ValueError):
            compute_mean_level_mse_ratio(0.1, 1.0, **{"throughput_gains": (2.0,), **bad})
    with pytest.raises(ValueError):
        compute_mean_level_mse_ratio(0.1, -1.0)

    # Consistent with the legacy helper when it is given the MEAN-level relative bias.
    torch.manual_seed(5)
    grads = [torch.randn(50, dtype=torch.float64) + 0.5 for _ in range(10)]
    legacy = compute_rlvr_nsr_crossover(grads, rel_bias=0.3, speedup_factors=(1.2, 2.0))
    bias_sq = (0.3 * legacy["signal_norm"]) ** 2
    new = compute_mean_level_mse_ratio(bias_sq, legacy["mc_var"], (1.2, 2.0))
    for m in (1.2, 2.0):
        assert new["per_gain"][m]["mse_ratio"] == pytest.approx(legacy["speedups"][m]["mse_ratio"], rel=1e-12)
        assert new["per_gain"][m]["approx_dominates"] == legacy["speedups"][m]["cdwb_dominates"]
    assert "rel_bias" in compute_rlvr_nsr_crossover.__doc__ and "MEAN" in compute_rlvr_nsr_crossover.__doc__
    assert "END-TO-END" in compute_mean_level_mse_ratio.__doc__


# --------------------------------------------------------------------------------------------
# D. hidden-gradient recording under gradient checkpointing / repeated forwards
# --------------------------------------------------------------------------------------------


def _gc_setup():
    seq_len = 48
    torch.manual_seed(21)
    input_ids = torch.randint(4, 128, (1, seq_len))
    s_idx = torch.tensor([20, 35, 44])
    mask = _window_mask(seq_len, s_idx)
    return input_ids, s_idx, mask


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_gradient_checkpointing_matches_plain_cdwb(use_reentrant: bool) -> None:
    input_ids, s_idx, mask = _gc_setup()

    plain = _tiny_qwen2(seed=20)
    with torch.no_grad():
        ref_logits = plain(input_ids=input_ids, use_cache=False).logits.clone()
    ctx_ref, logits_ref, grads_ref = _cdwb_backward(plain, input_ids, s_idx, mask)
    assert torch.equal(logits_ref, ref_logits)

    model = _tiny_qwen2(seed=20)
    model.activation_checkpointing_enable({"use_reentrant": use_reentrant})
    # In the installed transformers, checkpointing is only active in train mode.
    model.train()
    layer0 = get_decoder_layers(model)[0]
    assert layer0.gradient_checkpointing and layer0.training

    ctx, logits, grads = _cdwb_backward(model, input_ids, s_idx, mask)

    # Forward identical, parameter gradients equal to the non-checkpointed CDWB gradients.
    assert torch.equal(logits, ref_logits)
    assert set(grads) == set(grads_ref)
    for name in grads_ref:
        assert torch.allclose(grads[name], grads_ref[name], atol=1e-6, rtol=1e-5), name
    fid = compute_grad_fidelity(grads_ref, grads)
    assert fid["rel_l2"] < 1e-6

    # Hidden grads recorded for ALL layers, equal to the plain run, inactive positions exactly 0.
    num_layers = len(get_decoder_layers(model))
    assert set(ctx.hidden_grads) == set(range(num_layers))
    for ell in range(num_layers):
        assert torch.allclose(ctx.hidden_grads[ell], ctx_ref.hidden_grads[ell], atol=1e-6, rtol=1e-5)
    is_zero, max_abs = verify_inactive_grad_zero(ctx.hidden_grads, mask, atol=0.0)
    assert is_zero and max_abs == 0.0
    assert max(float(g[:, mask].abs().max()) for g in ctx.hidden_grads.values()) > 1e-5

    # And the CDWB gradient really differs from the exact one (the hooks were active in the replay).
    model.zero_grad(set_to_none=True)
    out = model(input_ids=input_ids, use_cache=False)
    _loss_on(out.logits, input_ids, s_idx).backward()
    assert compute_grad_fidelity(_grads(model), grads)["rel_l2"] > 0.05


def test_checkpointing_backward_outside_context_is_an_error_not_silent() -> None:
    input_ids, s_idx, mask = _gc_setup()

    # Reentrant: detach would only happen in the replay -> CDWBContext refuses to exit silently.
    model = _tiny_qwen2(seed=22)
    model.activation_checkpointing_enable({"use_reentrant": True})
    model.train()
    with pytest.raises(RuntimeError, match="never replayed"):
        with CDWBContext(model, mask):
            out = model(input_ids=input_ids, use_cache=False)
            loss = _loss_on(out.logits, input_ids, s_idx)
    del loss

    # Non-reentrant (default): torch itself detects the mismatch during the recomputation.
    model = _tiny_qwen2(seed=22)
    model.activation_checkpointing_enable()
    model.train()
    with CDWBContext(model, mask):
        out = model(input_ids=input_ids, use_cache=False)
        loss = _loss_on(out.logits, input_ids, s_idx)
    with pytest.raises(torch.utils.checkpoint.CheckpointError):
        loss.backward()

    # No checkpointing, no_grad forwards and plain forwards never trip the guard.
    model = _tiny_qwen2(seed=22)
    with CDWBContext(model, mask):
        with torch.no_grad():
            model(input_ids=input_ids, use_cache=False)
        model(input_ids=input_ids, use_cache=False)


def _manual_forward(model: Qwen2ForCausalLM, input_ids: torch.Tensor, mode: str) -> torch.Tensor:
    """Run the decoder stack by hand, optionally checkpointing `layer.__call__` (hooks INSIDE).

    This mimics transformers versions that checkpoint the layer's `__call__` (the installed
    version checkpoints `forward`, keeping module hooks outside): there the layer's forward hooks
    are re-run during backward in reverse layer order (layer 0 last). `mode` is "plain",
    "nonreentrant" or "reentrant".
    """
    base = model.model
    seq_len = input_ids.shape[1]
    hidden = base.embed_tokens(input_ids)
    pos = torch.arange(seq_len).unsqueeze(0)
    position_embeddings = base.rotary_emb(hidden, pos)
    causal = torch.full((seq_len, seq_len), float("-inf")).triu(1)[None, None]
    for layer in base.layers:
        def _call(h, _layer=layer):
            return _layer(h, attention_mask=causal, position_embeddings=position_embeddings)

        if mode == "plain":
            hidden = _call(hidden)
        else:
            hidden = torch.utils.checkpoint.checkpoint(_call, hidden, use_reentrant=(mode == "reentrant"))
    return model.lm_head(base.norm(hidden))


@pytest.mark.parametrize("mode,early_stop", [("nonreentrant", True), ("nonreentrant", False), ("reentrant", True)])
def test_hidden_grads_survive_layer_rerun_during_backward(mode: str, early_stop: bool) -> None:
    """Regression: a layer-0 forward hook re-run at the end of backward must not wipe the record.

    With the pre-fix hooks, ("nonreentrant", early_stop=False) recorded no layer at all and
    "reentrant" recorded only layer 0 (checked against the pristine copy of the code).
    """
    input_ids, s_idx, mask = _gc_setup()
    model = _tiny_qwen2(seed=23)
    with torch.no_grad():
        ref_logits = model(input_ids=input_ids, use_cache=False).logits

    results = {}
    for run_mode in ("plain", mode):
        model.zero_grad(set_to_none=True)
        with torch.utils.checkpoint.set_checkpoint_early_stop(early_stop):
            with CDWBContext(model, mask, record_hidden_grads=True) as ctx:
                logits = _manual_forward(model, input_ids, run_mode)
                assert torch.allclose(logits, ref_logits, atol=1e-5)  # the manual stack is the model
                _loss_on(logits, input_ids, s_idx).backward()
        results[run_mode] = (dict(ctx.hidden_grads), _grads(model))

    plain_hg, plain_grads = results["plain"]
    ckpt_hg, ckpt_grads = results[mode]
    assert set(plain_hg) == set(ckpt_hg) == {0, 1, 2, 3}
    for ell in range(4):
        assert torch.allclose(ckpt_hg[ell], plain_hg[ell], atol=1e-6, rtol=1e-5)
    assert verify_inactive_grad_zero(ckpt_hg, mask, atol=0.0) == (True, 0.0)
    for name in plain_grads:
        assert torch.allclose(ckpt_grads[name], plain_grads[name], atol=1e-6, rtol=1e-5), name


def test_repeated_forwards_inside_one_context() -> None:
    input_ids, s_idx, mask = _gc_setup()
    model = _tiny_qwen2(seed=24)
    s_a, s_b = s_idx[:1], s_idx[1:]

    # Reference hidden grads for each loss from separate contexts.
    ref = {}
    for key, s in (("a", s_a), ("b", s_b)):
        ctx, _, _ = _cdwb_backward(model, input_ids, s, mask)
        ref[key] = {k: v.clone() for k, v in ctx.hidden_grads.items()}
    assert not torch.allclose(ref["a"][3], ref["b"][3])

    with CDWBContext(model, mask, record_hidden_grads=True) as ctx:
        # forward A / backward A
        out_a = model(input_ids=input_ids, use_cache=False)
        _loss_on(out_a.logits, input_ids, s_a).backward()
        assert set(ctx.hidden_grads) == {0, 1, 2, 3}
        assert all(torch.equal(ctx.hidden_grads[k], ref["a"][k]) for k in range(4))

        # A no_grad (scoring) forward does not discard what was recorded.
        with torch.no_grad():
            model(input_ids=input_ids, use_cache=False)
        assert all(torch.equal(ctx.hidden_grads[k], ref["a"][k]) for k in range(4))

        # forward B starts a fresh record; before its backward nothing stale is visible.
        out_b = model(input_ids=input_ids, use_cache=False)
        assert ctx.hidden_grads == {}
        # A scoring forward between forward and backward does not disturb the pending record.
        with torch.no_grad():
            model(input_ids=input_ids, use_cache=False)
        _loss_on(out_b.logits, input_ids, s_b).backward()
        assert all(torch.equal(ctx.hidden_grads[k], ref["b"][k]) for k in range(4))

        # Interleaved: forward C, forward D, backward C -> C's grads do not pollute D's record.
        out_c = model(input_ids=input_ids, use_cache=False)
        out_d = model(input_ids=input_ids, use_cache=False)
        _loss_on(out_c.logits, input_ids, s_a).backward()
        assert ctx.hidden_grads == {}
        _loss_on(out_d.logits, input_ids, s_b).backward()
        assert all(torch.equal(ctx.hidden_grads[k], ref["b"][k]) for k in range(4))


# --------------------------------------------------------------------------------------------
# E. explicit layouts and Qwen3
# --------------------------------------------------------------------------------------------


def test_detach_layout_is_explicit_when_T_equals_num_heads() -> None:
    bsz, seq_len, heads, dim = 1, 4, 4, 3  # T == H: the two 4-D layouts have identical shapes
    mask = torch.tensor([True, False, False, True])
    weights = torch.arange(1.0, 1.0 + bsz * seq_len * heads * dim).reshape(bsz, seq_len, heads, dim)

    def _grad(layout):
        x = torch.ones(bsz, seq_len, heads, dim, requires_grad=True)
        y = _detach_inactive(x * 1.0, mask, layout=layout)
        assert torch.equal(y, x)  # forward value unchanged
        (y * weights).sum().backward()
        return x.grad

    g_bthd = _grad("BTHD")
    assert torch.equal(g_bthd[:, mask], weights[:, mask]) and (g_bthd[:, ~mask] == 0).all()
    g_bhtd = _grad("BHTD")
    assert torch.equal(g_bhtd[:, :, mask], weights[:, :, mask]) and (g_bhtd[:, :, ~mask] == 0).all()
    assert not torch.equal(g_bthd, g_bhtd)  # the layouts really are different operations

    x3 = torch.ones(1, seq_len, 6, requires_grad=True)
    y3 = _detach_inactive(x3 * 1.0, mask, layout="BTD")
    y3.sum().backward()
    assert (x3.grad[:, mask] == 1).all() and (x3.grad[:, ~mask] == 0).all()

    # A declared layout that does not fit the tensor is an error, never a guess.
    x = torch.ones(1, 5, 4, 3, requires_grad=True) * 1.0
    with pytest.raises(ValueError):
        _detach_inactive(x, mask, layout="BTHD")  # T axis has 5 != 4
    _detach_inactive(x, mask, layout="BHTD")  # T axis (dim 2) has 4: fine
    with pytest.raises(ValueError):
        _detach_inactive(x, mask, layout="BTD")  # wrong rank
    with pytest.raises(ValueError):
        _detach_inactive(x, mask, layout="TBD")
    with pytest.raises(ValueError):
        CDWBContext(torch.nn.Linear(2, 2), mask, k_norm_layout="BTD")


def _install_reference_qwen3_attention(model: Qwen3ForCausalLM, active_mask: torch.Tensor):
    """Replace each Qwen3 attention forward with an independent CDWB reference implementation.

    The reference detaches inactive positions of the FINAL per-head K and V tensors, i.e. after
    k_norm and after the transpose to [B, H_kv, T, d_h] (indexing the T axis explicitly). This is
    the semantics CDWBContext documents: k_proj.weight, k_norm.weight and v_proj.weight receive
    gradient only through active keys/values. Returns a function that restores the originals.
    """
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, eager_attention_forward

    originals = []
    keep = active_mask.view(1, 1, -1, 1)

    def _make(attn):
        def _forward(hidden_states, position_embeddings=None, attention_mask=None, **kwargs):
            bsz, seq_len, _ = hidden_states.shape
            shape = (bsz, seq_len, -1, attn.head_dim)
            q = attn.q_norm(attn.q_proj(hidden_states).view(shape)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(hidden_states).view(shape)).transpose(1, 2)
            v = attn.v_proj(hidden_states).view(shape).transpose(1, 2)
            if k.requires_grad:
                k = torch.where(keep, k, k.detach())
                v = torch.where(keep, v, v.detach())
            cos, sin = position_embeddings
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            out, weights = eager_attention_forward(attn, q, k, v, attention_mask, scaling=attn.scaling)
            out = out.reshape(bsz, seq_len, -1).contiguous()
            return attn.o_proj(out), weights

        return _forward

    for layer in model.model.layers:
        attn = layer.self_attn
        originals.append((attn, attn.forward))
        attn.forward = _make(attn)

    def _restore():
        for attn, fwd in originals:
            attn.forward = fwd

    return _restore


@pytest.mark.parametrize("attn_impl", ["eager", "sdpa"])
@pytest.mark.parametrize("kv_heads,seq_len", [(2, 40), (8, 8), (2, 2)])
def test_tiny_qwen3_isolation_and_k_norm_gradient(attn_impl: str, kv_heads: int, seq_len: int) -> None:
    """Qwen3 (QK-norm) end to end, including T == num_key_value_heads (the ambiguous case)."""
    model = _tiny_qwen3(seed=30, kv_heads=kv_heads, attn=attn_impl)
    assert model.config.num_key_value_heads == kv_heads
    torch.manual_seed(31)
    input_ids = torch.randint(4, 128, (1, seq_len))
    if seq_len == 40:
        s_idx = torch.tensor([18, 29, 37])
        mask = _window_mask(seq_len, s_idx)
    elif seq_len == 8:
        s_idx = torch.tensor([4, 6])
        mask = torch.tensor([True, False, False, True, True, False, True, False])
    else:
        s_idx = torch.tensor([0])
        mask = torch.tensor([True, False])  # position 1 has no loss and is inactive
    assert mask[s_idx].all() and (~mask).any()

    with torch.no_grad():
        ref_logits = model(input_ids=input_ids, use_cache=False).logits.clone()

    # (a) bit-identical forward, (b) exactly zero inactive hidden grads at every layer.
    ctx, logits, grads = _cdwb_backward(model, input_ids, s_idx, mask)
    assert torch.equal(logits, ref_logits)
    assert set(ctx.hidden_grads) == set(range(3))
    assert verify_inactive_grad_zero(ctx.hidden_grads, mask, atol=0.0) == (True, 0.0)
    assert max(float(g[:, mask].abs().max()) for g in ctx.hidden_grads.values()) > 1e-6

    k_norm_names = [n for n in grads if n.endswith("self_attn.k_norm.weight")]
    assert len(k_norm_names) == 3

    if attn_impl == "eager":
        # (c) every parameter gradient -- k_norm.weight in particular -- equals an independent
        # reference that detaches inactive keys/values after k_norm, on the [B, H, T, d] tensor.
        restore = _install_reference_qwen3_attention(model, mask)
        try:
            model.zero_grad(set_to_none=True)
            out = model(input_ids=input_ids, use_cache=False)
            assert torch.allclose(out.logits, ref_logits, atol=1e-5)
            _loss_on(out.logits, input_ids, s_idx).backward()
            ref_grads = _grads(model)
        finally:
            restore()
        assert set(ref_grads) == set(grads)
        for name in ref_grads:
            assert torch.allclose(grads[name], ref_grads[name], atol=1e-6, rtol=1e-4), name

        # The k_norm gain gradient differs from the exact one: inactive keys no longer feed it.
        model.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, use_cache=False)
        _loss_on(out.logits, input_ids, s_idx).backward()
        exact = _grads(model)
        if seq_len > 2:
            assert any(not torch.allclose(exact[n], grads[n], atol=1e-7, rtol=1e-3) for n in k_norm_names)

        if kv_heads == seq_len == 8:
            # Negative control for the ambiguous shape: declaring the wrong layout changes the
            # gradient (and breaks isolation), so the test above can tell the layouts apart.
            ctx_bad, _, grads_bad = _cdwb_backward(model, input_ids, s_idx, mask, k_norm_layout="BHTD")
            assert any(
                not torch.allclose(grads_bad[n], ref_grads[n], atol=1e-7, rtol=1e-3) for n in k_norm_names
            )

    # All-active mask reproduces the exact gradient, including k_norm.weight.
    model.zero_grad(set_to_none=True)
    out = model(input_ids=input_ids, use_cache=False)
    _loss_on(out.logits, input_ids, s_idx).backward()
    exact = _grads(model)
    _, _, grads_all = _cdwb_backward(model, input_ids, s_idx, torch.ones(seq_len, dtype=torch.bool))
    for name in exact:
        assert torch.allclose(grads_all[name], exact[name], atol=1e-6, rtol=1e-5), name


def test_qwen2_isolation_when_T_equals_num_kv_heads() -> None:
    model = _tiny_qwen2(seed=32)  # 2 KV heads
    input_ids = torch.tensor([[5, 9]])  # T == num_key_value_heads == 2
    mask = torch.tensor([True, False])
    s_idx = torch.tensor([0])
    with torch.no_grad():
        ref_logits = model(input_ids=input_ids, use_cache=False).logits.clone()
    ctx, logits, _ = _cdwb_backward(model, input_ids, s_idx, mask)
    assert torch.equal(logits, ref_logits)
    assert verify_inactive_grad_zero(ctx.hidden_grads, mask, atol=0.0) == (True, 0.0)


# --------------------------------------------------------------------------------------------
# F. honest naming
# --------------------------------------------------------------------------------------------


def test_propagation_gain_is_reported_as_lower_bound() -> None:
    torch.manual_seed(40)
    seq_len, dim = 12, 6
    weight = torch.randn(dim, dim)
    active = torch.zeros(seq_len, dtype=torch.bool)
    active[:3] = True
    x = torch.randn(seq_len, dim)
    # Token-wise linear map: the (1,2)->(1,2) operator norm of the VJP is the spectral norm of W.
    res = estimate_propagation_gain(lambda inp: inp @ weight, active, num_probes=16, sample_input=x, seed=1)
    spectral = float(torch.linalg.matrix_norm(weight, ord=2))
    assert res["is_lower_bound"] is True
    assert res["gain_lower_bound"] == res["max_gain"] >= res["mean_gain"] > 0.0
    assert res["max_gain"] <= spectral * (1 + 1e-5)  # never exceeds the true operator norm
    assert res["max_gain"] < 0.999 * spectral  # ... and random probes do not attain it here

    x0 = torch.randn(seq_len, dim, requires_grad=True)
    h1 = torch.tanh(x0 @ weight)
    h2 = h1 @ weight.T
    seq = estimate_propagation_gain([x0, h1, h2], active, num_probes=4)
    assert set(seq["per_layer_gain"]) == set(seq["per_layer_max_gain"]) == {0, 1}
    assert all(seq["per_layer_max_gain"][m] >= seq["per_layer_gain"][m] for m in (0, 1))
    assert seq["gain_lower_bound"] == seq["max_gain"] and seq["is_lower_bound"] is True
    assert "LOWER bound" in estimate_propagation_gain.__doc__
    assert "NOT" in compute_adjoint_weighted_leak.__doc__


@pytest.mark.parametrize("arch", ["qwen2", "qwen3"])
def test_head_sensitivity_weight_norm_proxy(arch: str) -> None:
    model = _tiny_qwen2(seed=41) if arch == "qwen2" else _tiny_qwen3(seed=41)
    proxy = head_sensitivity_weight_norm_proxy(model)
    layers = get_decoder_layers(model)
    assert len(proxy) == len(layers)
    assert all(p.shape == (8,) and p.dtype == torch.float32 and (p > 0).all() for p in proxy)

    # Manual check for one head with GQA 4:1 (query head 5 reads KV head 5 // 4 = 1).
    attn = layers[1].self_attn
    d = attn.head_dim
    w_o = attn.o_proj.weight.detach()[:, 5 * d : 6 * d]
    w_v = attn.v_proj.weight.detach()[1 * d : 2 * d, :]
    want = torch.linalg.matrix_norm(w_o, ord=2) * torch.linalg.matrix_norm(w_v, ord=2)
    assert float(proxy[1][5]) == pytest.approx(float(want), rel=1e-5)
    # Heads sharing a KV head share the V factor but not the O factor.
    assert not torch.allclose(proxy[1][4], proxy[1][5])

    # Usable as head_sensitivities in both leak entry points.
    torch.manual_seed(42)
    input_ids = torch.randint(4, 128, (1, 32))
    mask = torch.zeros(32, dtype=torch.bool)
    mask[::2] = True
    attn_full = extract_layer_attentions_for_queries(model, input_ids)
    tail = extract_inactive_attention_mass(model, input_ids, mask, query_chunk_size=5)
    a = compute_adjoint_weighted_leak(attn_full, {}, mask, head_sensitivities=proxy)
    b = compute_adjoint_weighted_leak_from_tail_mass(tail, {}, mask, head_sensitivities=proxy)
    assert a == pytest.approx(b, abs=1e-5) and all(0.0 < x < 1.0 for x in a)
