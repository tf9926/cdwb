"""Tests for gradient fidelity evaluation (`scripts/eval_grad_fidelity.py`): streaming statistics, memory behaviour,
rollout sourcing, verdict wiring. Tiny random models on CPU only; no network.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "eval_grad_fidelity.py"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cdwb.gate_stats import FAIL, INCONCLUSIVE, PASS  # noqa: E402
from cdwb.gradstats import GradientSketcher  # noqa: E402
from cdwb.hooks import CDWBContext, extract_layer_attentions_for_queries  # noqa: E402
from cdwb.metrics import compute_rlvr_nsr_crossover  # noqa: E402
from cdwb.rollouts import Rollout, RolloutGroup, write_rollouts_jsonl  # noqa: E402
from cdwb.selection import select_active_set, select_decision_tokens  # noqa: E402


def _load_gate():
    spec = importlib.util.spec_from_file_location("eval_grad_fidelity_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


gate = _load_gate()
CPU = torch.device("cpu")


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------


def _make_groups(
    advantages: list[list[float]], seq_len: int = 48, prompt_len: int = 8, seed: int = 0, vocab: int = 256
) -> list[RolloutGroup]:
    """GRPO groups of random-token rollouts with the given per-rollout advantages."""
    gen = torch.Generator().manual_seed(seed)
    groups = []
    for gi, advs in enumerate(advantages):
        rollouts = []
        for j, adv in enumerate(advs):
            ids = torch.randint(4, vocab, (1, seq_len), generator=gen)
            rollouts.append(
                Rollout(
                    input_ids=ids, response_start=prompt_len, reward=float(adv > 0), advantage=float(adv),
                    task_id=f"task-{gi}", group_id=gi, rollout_idx=j, finish_reason="eos",
                )
            )
        groups.append(
            RolloutGroup(
                task_id=f"task-{gi}", group_id=gi, rollouts=rollouts, rewards=[r.reward for r in rollouts],
                advantages=[r.advantage for r in rollouts], degenerate=all(a == 0.0 for a in advs),
            )
        )
    return groups


def _batch(groups, args, synthetic: bool = False):
    return gate.prepare_rollouts(
        groups, args, {"source": "test", "advantages_synthetic": synthetic, "advantage_source": "test"}, vocab_size=256
    )


def _flat_grads(model: nn.Module) -> torch.Tensor:
    return torch.cat(
        [
            (p.grad if p.grad is not None else torch.zeros_like(p)).detach().reshape(-1).to(torch.float64)
            for _, p in model.named_parameters()
            if p.requires_grad
        ]
    )


def _big_tensor_count(threshold: int) -> int:
    gc.collect()
    n = 0
    for obj in gc.get_objects():
        try:
            if isinstance(obj, torch.Tensor) and obj.numel() >= threshold:
                n += 1
        except Exception:  # noqa: BLE001 - some gc objects raise on attribute access
            continue
    return n


ISOLATION_OK = {
    "inactive_grad_zero": True,
    "max_inactive_grad": 0.0,
    "max_active_grad": 1.0,
    "num_layers_recorded": 4,
    "num_layers": 4,
    "max_output_diff": 0.0,
    "max_logit_diff": 0.0,
}


def _fake_run(
    args,
    *,
    n_groups: int = 12,
    group_size: int = 2,
    cos: Optional[dict[str, float]] = None,
    cos_sd: float = 0.01,
    active_ratio: Optional[dict[str, float]] = None,
    synthetic: bool = False,
    leak_sign: float = 1.0,
    rel_l2_zero: bool = False,
    seed: int = 0,
):
    """A fabricated finished run (no model): records with chosen cosines, random sketches."""
    rng = np.random.default_rng(seed)
    cos = cos or {"cdwb": 0.95, "random": 0.60, "no_anchor": 0.70, "window_zero": 0.90}
    state = gate.GateState(GradientSketcher(mode="exact"))
    dim = 32
    for g in range(n_groups):
        for j in range(group_size):
            rid, group = f"g{g}:t#{j}", f"g{g}:t"
            base = torch.tensor(rng.normal(size=dim)) + 1.0
            state.add_sketch(gate.EXACT_NAME, base, rid, group)
            for mode in args.mode_list:
                for ratio in args.ratio_list:
                    c = float(np.clip(cos[mode] + rng.normal(0, cos_sd), -0.999, 0.999))
                    rel = 0.0 if rel_l2_zero else float(math.sqrt(max(0.0, 1 - c * c)))
                    layer_err = rng.uniform(0.1, 0.9, size=4)
                    leak = np.clip(0.5 + leak_sign * (layer_err - 0.5) + rng.normal(0, 0.02, size=4), 0, 1)
                    state.add_sketch(
                        gate.config_name(mode, ratio), base + 0.05 * torch.tensor(rng.normal(size=dim)), rid, group
                    )
                    state.records.append(
                        {
                            "rollout_id": rid, "group": group, "mode": mode, "ratio": float(ratio), "seq_len": 4096,
                            "active_ratio": (active_ratio or {}).get(mode, ratio), "cosine": 1.0 if rel_l2_zero else c,
                            "rel_l2": rel, "exact_norm": 1.0, "approx_norm": 1.0,
                            "per_layer_rel_l2": [float(x) for x in layer_err],
                            "per_layer_cosine": [0.9] * 4,
                            "leak_uniform_heads": [float(x) for x in leak],
                            "leak_weight_norm_proxy": [float(x) for x in leak],
                            "max_attention_leak": [1.0] * 4,
                            **ISOLATION_OK,
                        }
                    )
            state.rollout_info.append(
                {"rollout_id": rid, "group": group, "seq_len": 4096, "exact_norm": 1.0, "advantage": 1.0}
            )
    info = {
        "source": "fabricated", "advantages_synthetic": synthetic, "advantage_source": "fabricated",
        "n_groups_seen": n_groups, "n_groups_degenerate": 0, "warnings": [],
    }
    return state, gate.RolloutBatch(rollouts=[], zero_units=[], info=info)


def _real_args(*extra: str):
    """Arguments of a 'real' (non tiny-debug) run with small precondition bars."""
    return gate.parse_args(["--ratios", "0.2", "--min-rollouts", "8", "--min-groups", "4",
                            "--bootstrap-samples", "400", *extra])


def _verdict(args, **kw):
    run_kw = {k: kw.pop(k) for k in ("run_precision", "noise_floor_ref") if k in kw}
    state, batch = _fake_run(args, **kw)
    summary = gate.summarize(state, batch, args, **run_kw)
    return gate.build_verdict(summary, args), summary, state


# --------------------------------------------------------------------------------------------
# 1. streaming statistics == brute force that stores every gradient
# --------------------------------------------------------------------------------------------


def test_streaming_statistics_match_bruteforce_exact_sketch() -> None:
    model = gate.build_tiny_model(0, CPU)
    args = gate.parse_args(
        ["--tiny-debug", "--modes", "cdwb,random", "--ratios", "0.3", "--sketch-mode", "exact",
         "--num-rollouts", "0", "--noise-floor-rollouts", "0", "--quiet"]
    )
    groups = _make_groups([[1.0, -1.0], [0.7, -0.7], [1.3, -1.3]], seq_len=48, prompt_len=8, seed=1)
    batch = _batch(groups, args)
    summary, _verdict_obj, state = gate.run_gate(model, batch, args)
    assert state.sketcher.is_exact

    # ---- brute force: the OLD way (full logits through the whole model, every gradient stored) ----
    exact: dict[str, torch.Tensor] = {}
    approx: dict[str, dict[str, torch.Tensor]] = {"cdwb": {}, "random": {}}
    model.eval()
    lm = gate.LMSplit(model)
    overlaps = []
    for item in batch.rollouts:
        ids, start = item.input_ids, item.response_start
        seq_len = ids.shape[1]
        with torch.no_grad():
            logits = model(input_ids=ids, use_cache=False).logits[0]
        s_idx = select_decision_tokens(logits[:-1], top_frac=args.top_frac, response_start=min(start, seq_len - 3))
        attn_full = extract_layer_attentions_for_queries(model, ids, query_indices=None, output_device="cpu")
        attn_mean = extract_layer_attentions_for_queries(
            model, ids, query_indices=s_idx, output_device="cpu", head_reduce="mean", query_chunk_size=5
        )
        model.zero_grad(set_to_none=True)
        gate.compute_rlvr_loss_on_S(model(input_ids=ids, use_cache=False).logits, ids, s_idx, item.advantage).backward()
        exact[item.rollout_id] = _flat_grads(model)
        for mode in ("cdwb", "random"):
            seed = gate._rollout_seed(args.seed, item.rollout_id)
            # The gate's selection path (head-averaged compact attention + hop-2 callback) ...
            active = gate.build_active_set(lm, ids, s_idx, attn_mean, mode, 0.3, args, start, seed)
            # ... agrees with per-head FULL attention up to float32 near-ties on this random model.
            full = select_active_set(
                seq_len=seq_len, decision_indices=s_idx, attn_weights=attn_full, window_size=args.window_size,
                target_ratio=0.3, num_hops=args.num_hops, depth_power=args.depth_power, mode=mode,
                prompt_end=start, seed=seed,
            )
            inter = int((active.active_mask & full.active_mask).sum())
            overlaps.append(inter / int((active.active_mask | full.active_mask).sum()))
            assert int(active.active_mask.sum()) == int(full.active_mask.sum())
            model.zero_grad(set_to_none=True)
            with CDWBContext(model, active.active_mask):
                out = model(input_ids=ids, use_cache=False)
                gate.compute_rlvr_loss_on_S(out.logits, ids, s_idx, item.advantage).backward()
            approx[mode][item.rollout_id] = _flat_grads(model)
    model.zero_grad(set_to_none=True)
    assert min(overlaps) >= 0.8 and float(np.mean(overlaps)) >= 0.95

    # (a) per-rollout numbers
    for rec in state.records:
        g, gh = exact[rec["rollout_id"]], approx[rec["mode"]][rec["rollout_id"]]
        cos = float(g @ gh / (g.norm() * gh.norm()))
        rel = float((g - gh).norm() / g.norm())
        assert rec["cosine"] == pytest.approx(cos, rel=1e-4, abs=1e-5)
        assert rec["rel_l2"] == pytest.approx(rel, rel=1e-4, abs=1e-5)
        assert 0.0 < rec["rel_l2"]
    for mode in ("cdwb", "random"):
        brute_mean = np.mean(
            [float(exact[r] @ approx[mode][r] / (exact[r].norm() * approx[mode][r].norm())) for r in exact]
        )
        assert summary["agg"][mode]["0.3"]["cosine_mean"] == pytest.approx(brute_mean, rel=1e-4)

    # (b) mean-gradient level: unit = group mean
    group_of = {it.rollout_id: it.group for it in batch.rollouts}
    group_names = sorted(set(group_of.values()))

    def units(grads: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.stack(
            [torch.stack([grads[r] for r in grads if group_of[r] == g]).mean(0) for g in group_names]
        )

    u = units(exact)
    n = u.shape[0]
    mean_g = u.mean(0)
    mc_var = float(((u - mean_g) ** 2).sum() / (n * (n - 1)))
    sig = summary["mean_level"]["signal"]
    assert sig["num_units"] == 3 and sig["num_rollouts"] == 6
    assert sig["signal_sq_naive"] == pytest.approx(float(mean_g @ mean_g), rel=1e-4)
    assert sig["mc_var_of_mean"] == pytest.approx(mc_var, rel=1e-4)
    assert sig["signal_sq_unbiased"] == pytest.approx(float(mean_g @ mean_g) - mc_var, rel=1e-3, abs=1e-6)
    for mode in ("cdwb", "random"):
        uh = units(approx[mode])
        d = u - uh
        mean_d = d.mean(0)
        cfg = summary["mean_level"]["configs"][f"{mode}@0.3"]
        assert cfg["bias_sq_naive"] == pytest.approx(float(mean_d @ mean_d), rel=1e-3)
        assert cfg["rel_bias_naive"] == pytest.approx(float(mean_d.norm() / mean_g.norm()), rel=1e-3)
        gram = d @ d.T
        unbiased = float((gram.sum() - torch.diagonal(gram).sum()) / (n * (n - 1)))
        assert cfg["bias_sq_unbiased"] == pytest.approx(unbiased, rel=1e-3, abs=1e-7)
        cos_means = float(mean_g @ uh.mean(0) / (mean_g.norm() * uh.mean(0).norm()))
        assert cfg["cosine_of_means_naive"] == pytest.approx(cos_means, rel=1e-4)


def test_count_sketch_run_agrees_with_exact_run_on_norms() -> None:
    """The default (count-sketch) path gives the same mean-level squared norms up to sqrt(2/k)."""
    model = gate.build_tiny_model(3, CPU)
    groups = _make_groups([[1.0, -1.0], [1.0, -1.0], [1.0, -1.0]], seq_len=40, seed=5)
    common = ["--tiny-debug", "--modes", "cdwb", "--ratios", "0.3", "--num-rollouts", "0",
              "--noise-floor-rollouts", "0", "--no-leak", "--quiet"]
    a_exact = gate.parse_args(common + ["--sketch-mode", "exact"])
    a_cs = gate.parse_args(common + ["--sketch-mode", "countsketch", "--sketch-dim", "16384"])
    s_exact, _, _ = gate.run_gate(model, _batch(groups, a_exact), a_exact)
    s_cs, _, st = gate.run_gate(model, _batch(groups, a_cs), a_cs)
    assert not st.sketcher.is_exact
    for key in ("signal_sq_naive", "mc_var_of_mean"):
        assert s_cs["mean_level"]["signal"][key] == pytest.approx(s_exact["mean_level"]["signal"][key], rel=0.08)
    assert s_cs["mean_level"]["configs"]["cdwb@0.3"]["bias_sq_naive"] == pytest.approx(
        s_exact["mean_level"]["configs"]["cdwb@0.3"]["bias_sq_naive"], rel=0.08
    )
    # per-rollout fidelity never goes through the sketch: identical
    assert s_cs["agg"]["cdwb"]["0.3"]["cosine_mean"] == pytest.approx(s_exact["agg"]["cdwb"]["0.3"]["cosine_mean"], abs=1e-9)


# --------------------------------------------------------------------------------------------
# 2. memory-relevant structures do not grow with the number of rollouts
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("n_groups", [2, 5])
def test_no_gradient_sized_tensor_survives_a_rollout(n_groups: int) -> None:
    model = gate.build_tiny_model(0, CPU)
    largest_param = max(p.numel() for p in model.parameters())
    args = gate.parse_args(
        ["--tiny-debug", "--modes", "cdwb,random", "--ratios", "0.3", "--sketch-mode", "countsketch",
         "--sketch-dim", "64", "--num-rollouts", "0", "--noise-floor-rollouts", "0", "--quiet"]
    )
    groups = _make_groups([[1.0, -1.0]] * n_groups, seq_len=40, seed=2)
    batch = _batch(groups, args)
    baseline = _big_tensor_count(largest_param)  # parameters only (no gradients yet)
    counts: list[int] = []

    def _after(idx, item, state) -> None:
        counts.append(_big_tensor_count(largest_param))
        for obj in vars(state).values():  # no list/dict of full gradients anywhere in the state
            if isinstance(obj, (list, tuple)):
                assert not any(isinstance(x, torch.Tensor) for x in obj)

    summary, _v, state = gate.run_gate(model, batch, args, on_rollout_end=_after)
    assert len(counts) == 2 * n_groups
    # After every rollout only the parameters are that large: no reference gradient, no live
    # gradient, no stacked per-rollout gradients -- independent of how many rollouts ran.
    assert counts == [baseline] * len(counts)
    assert all(p.grad is None for p in model.parameters())

    # What IS stored: one k-vector per (configuration, group) and JSON-like records.
    acc_state = state.acc.state_dict()
    stored = [t for units in acc_state["sums"].values() for t in units.values()]
    assert len(stored) == 3 * n_groups  # exact + 2 configurations, per group
    assert all(t.numel() == 64 for t in stored)
    json.dumps(gate.to_jsonable(state.records))  # records hold no tensors
    assert len(state.records) == 2 * (2 * n_groups)
    assert not hasattr(state, "exact_flat_grads")
    assert summary["mean_level"]["signal"]["num_units"] == n_groups


def test_stored_state_is_independent_of_model_size() -> None:
    """Same rollouts, bigger model: the accumulator holds exactly the same number of elements."""
    args = gate.parse_args(
        ["--tiny-debug", "--modes", "cdwb", "--ratios", "0.3", "--sketch-mode", "countsketch", "--sketch-dim", "32",
         "--num-rollouts", "0", "--noise-floor-rollouts", "0", "--no-leak", "--quiet"]
    )
    sizes = []
    for arch in ("qwen2", "qwen3"):
        model = gate.build_tiny_model(0, CPU, arch=arch)
        groups = _make_groups([[1.0, -1.0], [1.0, -1.0]], seq_len=32, seed=3)
        _s, _v, state = gate.run_gate(model, _batch(groups, args), args)
        sizes.append(sum(t.numel() for units in state.acc.state_dict()["sums"].values() for t in units.values()))
    assert sizes[0] == sizes[1] == 32 * 2 * 2


# --------------------------------------------------------------------------------------------
# 3. the bug being fixed: small but systematic per-rollout errors -> large mean-level bias
# --------------------------------------------------------------------------------------------


class _VecModel(nn.Module):
    """A 'model' whose gradient we set by hand (one parameter inside a parsable layer name)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(dim, 1, bias=False)])

    def set_grad(self, g: torch.Tensor) -> None:
        self.layers[0].weight.grad = g.reshape(1, -1).clone()


def test_systematic_small_per_rollout_error_gives_large_mean_level_bias() -> None:
    torch.manual_seed(0)
    dim, n = 4000, 200
    mu = torch.zeros(dim, dtype=torch.float64)
    mu[0] = 1.0  # true mean gradient, norm 1
    err = torch.zeros(dim, dtype=torch.float64)
    err[1] = 1.0  # the SAME error in every rollout, norm 1
    sigma = 20.0 / math.sqrt(dim)  # per-rollout noise norm ~ 20 >> ||mu||
    args = _real_args("--modes", "cdwb", "--throughput-gains", "1.1,2.0")
    state = gate.GateState(GradientSketcher(mode="exact"))
    model = _VecModel(dim).double()
    exact_grads = []
    for i in range(n):
        g = mu + sigma * torch.randn(dim, dtype=torch.float64)
        exact_grads.append(g)
        rid, group = f"g{i}:t#0", f"g{i}:t"
        model.set_grad(g)
        ref = gate.stream_exact_gradient(state, model, rid, group)
        assert model.layers[0].weight.grad is None  # stolen, not copied
        model.set_grad(g - err)
        gate.stream_approx_gradient(state, model, ref, rid, group, "cdwb", 0.2,
                                    {"active_ratio": 0.2, "seq_len": 4096, **ISOLATION_OK})
        model.zero_grad(set_to_none=True)
        state.rollout_info.append({"rollout_id": rid, "group": group, "seq_len": 4096, "exact_norm": float(g.norm())})
    info = {"source": "constructed", "advantages_synthetic": False, "advantage_source": "constructed",
            "n_groups_seen": n, "n_groups_degenerate": 0, "warnings": []}
    summary = gate.summarize(state, gate.RolloutBatch([], [], info), args)

    # (a) per-rollout level looks excellent: ~5% error, cosine ~0.999 -> the cosine bar passes.
    per = summary["agg"]["cdwb"]["0.2"]
    assert per["rel_l2_mean"] == pytest.approx(0.05, rel=0.1)
    assert per["cosine_mean"] > 0.998
    assert per["cosine"]["ci"][0] > args.cosine_threshold

    # (b) mean-gradient level: the bias is as large as the signal itself.
    cfg = summary["mean_level"]["configs"]["cdwb@0.2"]
    assert cfg["bias_sq_unbiased"] == pytest.approx(1.0, rel=1e-6)
    assert cfg["bias_distinguishable_from_zero"] is True
    assert summary["mean_level"]["signal"]["signal_distinguishable_from_zero"] is True
    assert cfg["rel_bias_unbiased"] == pytest.approx(1.0, rel=0.15)
    # the new output states the discrepancy explicitly: ~20x the per-rollout error
    assert cfg["rel_bias_unbiased_over_per_rollout_rel_l2"] > 15.0
    assert cfg["per_rollout_rel_l2_mean"] == pytest.approx(per["rel_l2_mean"])
    # Corollary 1 with the MEAN-level bias: the approximation loses at both throughput gains ...
    mse = cfg["mse"]["at_batch_size"]["measured_units"]["per_gain"]
    assert mse["1.1"]["mse_ratio_point"] > 1.0 and mse["2"]["mse_ratio_point"] > 0.9
    assert "raises MSE" in mse["1.1"]["decision"]
    # ... whereas the OLD computation (mean per-rollout relative L2 fed in as the bias) said it wins.
    old = compute_rlvr_nsr_crossover(exact_grads, rel_bias=per["rel_l2_mean"], speedup_factors=(1.1, 2.0))
    assert old["speedups"][1.1]["cdwb_dominates"] is True and old["speedups"][1.1]["mse_ratio"] < 1.0

    verdict = gate.build_verdict(summary, args)
    notes = "\n".join(verdict.notes)
    assert "does not bound the bias of the mean gradient" in notes
    assert "cdwb@0.2 mean-gradient bias" in notes


# --------------------------------------------------------------------------------------------
# 4. verdict wiring
# --------------------------------------------------------------------------------------------


def test_verdict_pass_path() -> None:
    args = _real_args()
    verdict, summary, _ = _verdict(args)
    assert verdict.status == PASS, verdict.format()
    assert all(p.ok for p in verdict.preconditions)
    assert [c.status for c in verdict.criteria] == [PASS] * 4
    assert summary["gate_ratio"] == 0.2
    json.dumps(verdict.to_dict(), allow_nan=False)


def test_verdict_fail_when_cosine_below_threshold() -> None:
    args = _real_args()
    verdict, _, _ = _verdict(args, cos={"cdwb": 0.80, "random": 0.60, "no_anchor": 0.70, "window_zero": 0.9})
    assert verdict.status == FAIL
    assert verdict.criteria[0].status == FAIL and "cosine" in verdict.criteria[0].name


def test_verdict_fail_when_not_better_than_random() -> None:
    args = _real_args()
    verdict, _, _ = _verdict(args, cos={"cdwb": 0.95, "random": 0.97, "no_anchor": 0.70, "window_zero": 0.9})
    assert verdict.status == FAIL
    by_name = {c.name: c.status for c in verdict.criteria}
    assert next(v for k, v in by_name.items() if "beats random" in k) == FAIL
    assert next(v for k, v in by_name.items() if "beats no_anchor" in k) == PASS


def test_verdict_inconclusive_when_cosine_ci_straddles_threshold() -> None:
    args = _real_args()
    verdict, _, _ = _verdict(args, cos={"cdwb": 0.90, "random": 0.60, "no_anchor": 0.70, "window_zero": 0.9}, cos_sd=0.03)
    assert verdict.status == INCONCLUSIVE
    assert verdict.criteria[0].status == INCONCLUSIVE


def test_synthetic_advantages_force_inconclusive() -> None:
    args = _real_args()
    ok, _, _ = _verdict(args)
    assert ok.status == PASS  # identical data ...
    verdict, summary, _ = _verdict(args, synthetic=True)  # ... but the advantages are synthetic
    assert verdict.status == INCONCLUSIVE
    assert "advantages come from verified rewards" in verdict.reason
    ml = summary["mean_level"]
    assert ml["interpretable"] is False and ml["status"] == INCONCLUSIVE
    mean_notes = [n for n in verdict.notes if "Mean-gradient level" in n or "Corollary 1" in n or "mean-gradient bias" in n]
    assert mean_notes and all(n.startswith("INCONCLUSIVE") for n in mean_notes)


def test_synthetic_advantages_flag_end_to_end(tmp_path: Path) -> None:
    code = gate.main(
        ["--tiny-debug", "--synthetic-advantages", "--modes", "cdwb,random", "--ratios", "0.2", "--no-leak",
         "--quiet", "--output-dir", str(tmp_path)]
    )
    assert code == 0
    res = json.loads((tmp_path / gate.RESULTS_FILENAME).read_text())
    assert res["advantages_synthetic"] is True
    assert res["rollouts"]["advantages_synthetic"] is True
    assert "random +1/-1" in res["rollouts"]["advantage_source"]
    assert res["verdict"]["status"] == INCONCLUSIVE and res["status"] == INCONCLUSIVE
    assert res["mean_level"]["status"] == INCONCLUSIVE
    # --no-leak: the theory criterion is not silently passed
    theory = [c for c in res["verdict"]["criteria"] if "theory alignment" in c["name"]]
    assert theory and theory[0]["status"] == INCONCLUSIVE


def test_verdict_inconclusive_with_too_few_groups() -> None:
    args = gate.parse_args(["--ratios", "0.2", "--bootstrap-samples", "300"])  # default bars: 64 rollouts / 20 groups
    verdict, _, _ = _verdict(args, n_groups=6)
    assert verdict.status == INCONCLUSIVE
    assert "enough rollouts" in verdict.reason


def test_verdict_noise_floor_precondition() -> None:
    args = _real_args()
    # bf16 run without a measurement: not checked -> INCONCLUSIVE
    verdict, summary, _ = _verdict(args, run_precision="bf16")
    assert summary["noise_floor"]["passed"] is None
    assert verdict.status == INCONCLUSIVE and "noise floor" in verdict.reason
    # measured but too close to the threshold (0.92 < 0.90 + 0.05)
    state, batch = _fake_run(args)
    state.noise_floor.append({"rollout_id": "x", "cosine": 0.92, "rel_l2_vs_reference": 0.4, "seq_len": 10})
    summary = gate.summarize(state, batch, args, run_precision="bf16", noise_floor_ref="fp32")
    assert summary["noise_floor"]["passed"] is False
    assert gate.build_verdict(summary, args).status == INCONCLUSIVE
    # measured and comfortably above
    state.noise_floor[0]["cosine"] = 0.999
    summary = gate.summarize(state, batch, args, run_precision="bf16", noise_floor_ref="fp32")
    assert summary["noise_floor"]["passed"] is True
    assert gate.build_verdict(summary, args).status == PASS


@pytest.mark.parametrize(
    "field,value",
    [("inactive_grad_zero", False), ("max_output_diff", 1e-3), ("max_logit_diff", 1e-3),
     ("num_layers_recorded", 3), ("max_active_grad", 0.0)],
)
def test_verdict_inconclusive_when_isolation_violated_once(field: str, value: Any) -> None:
    args = _real_args()
    state, batch = _fake_run(args)
    state.records[7][field] = value  # a single run out of many
    verdict = gate.build_verdict(gate.summarize(state, batch, args), args)
    assert verdict.status == INCONCLUSIVE
    assert "isolation" in verdict.reason


def test_verdict_cannot_pass_vacuously_when_detach_did_nothing() -> None:
    """If the hooks were a no-op, approx == exact: cosine 1 everywhere. That must not be a PASS."""
    args = _real_args()
    verdict, summary, _ = _verdict(args, rel_l2_zero=True)
    assert summary["isolation"]["approximation_active"] is False
    assert verdict.status == INCONCLUSIVE
    assert "approximation is active" in verdict.reason


def test_verdict_unmatched_active_ratio_blocks_superiority() -> None:
    args = _real_args()
    verdict, summary, _ = _verdict(args, active_ratio={"cdwb": 0.24, "random": 0.20, "no_anchor": 0.20, "window_zero": 0.2})
    assert summary["ratio_matching"]["0.2"]["matched"] is False
    comp = summary["comparisons"]["0.2"]["cdwb_minus_random"]
    assert comp["candidate_has_larger_active_set"] is True and comp["ratio_matched"] is False
    crit = next(c for c in verdict.criteria if "beats random" in c.name)
    assert crit.status == INCONCLUSIVE and "unmatched" in crit.detail
    assert verdict.status == INCONCLUSIVE
    # cdwb with the SMALLER set winning anyway is conservative, not a mismatch that blocks
    verdict2, _, _ = _verdict(args, active_ratio={"cdwb": 0.16, "random": 0.20, "no_anchor": 0.20, "window_zero": 0.2})
    assert next(c for c in verdict2.criteria if "beats random" in c.name).status == PASS


def test_verdict_missing_baseline_mode_or_gate_ratio_is_inconclusive() -> None:
    args = _real_args("--modes", "cdwb,no_anchor")
    verdict, _, _ = _verdict(args)
    crit = next(c for c in verdict.criteria if "beats random" in c.name)
    assert crit.status == INCONCLUSIVE and verdict.status == INCONCLUSIVE
    args2 = gate.parse_args(["--ratios", "0.4", "--min-rollouts", "8", "--min-groups", "4", "--bootstrap-samples", "300"])
    verdict2, summary2, _ = _verdict(args2)
    assert summary2["gate_ratio"] is None
    assert verdict2.status == INCONCLUSIVE and "within the gate" in verdict2.reason


def test_theory_alignment_uses_rank_correlation_not_monotonicity() -> None:
    args = _real_args()
    good, s_good, _ = _verdict(args, leak_sign=1.0)
    bad, s_bad, _ = _verdict(args, leak_sign=-1.0)  # leak ANTI-correlated with the layer error
    assert s_good["theory_alignment"]["at_gate_ratio"]["rho"] > 0.8
    assert s_bad["theory_alignment"]["at_gate_ratio"]["rho"] < -0.8
    assert next(c for c in good.criteria if "theory alignment" in c.name).status == PASS
    assert next(c for c in bad.criteria if "theory alignment" in c.name).status == FAIL
    assert bad.status == FAIL
    assert "exact Lipschitz head sensitivity constant" in s_good["theory_alignment"]["note"]
    within = s_good["theory_alignment"]["at_gate_ratio"]["within_layer"]
    assert within["n_layers"] == 4 and within["frac_layers_positive"] == 1.0


def test_window_zero_vs_cdwb_is_reported_plainly() -> None:
    args = _real_args()
    v_hurt, s_hurt, _ = _verdict(args, cos={"cdwb": 0.93, "random": 0.6, "no_anchor": 0.7, "window_zero": 0.97})
    assert "HURT" in s_hurt["comparisons"]["0.2"]["cdwb_minus_window_zero"]["windows_help_or_hurt"]
    assert any("window_zero vs cdwb" in n and "HURT" in n for n in v_hurt.notes)
    assert v_hurt.status == PASS  # information, not a criterion
    _v, s_help, _ = _verdict(args, cos={"cdwb": 0.97, "random": 0.6, "no_anchor": 0.7, "window_zero": 0.93})
    assert "HELP" in s_help["comparisons"]["0.2"]["cdwb_minus_window_zero"]["windows_help_or_hurt"]


# --------------------------------------------------------------------------------------------
# 5. rollouts: JSONL input, groups, degenerate groups, truncation, padding
# --------------------------------------------------------------------------------------------


def test_jsonl_rollout_input_path(tmp_path: Path) -> None:
    groups = _make_groups([[1.0, -1.0], [0.0, 0.0], [0.5, -0.5, 0.0], [1.0, -1.0]], seq_len=40, seed=7)
    path = tmp_path / "pilot_rollouts.jsonl"
    write_rollouts_jsonl(path, groups, meta={"model": "tiny-debug", "advantages_synthetic": False})
    out = tmp_path / "out"
    code = gate.main(
        ["--tiny-debug", "--rollouts-jsonl", str(path), "--num-rollouts", "0", "--modes", "cdwb,random",
         "--ratios", "0.3", "--quiet", "--output-dir", str(out)]
    )
    assert code == 0
    res = json.loads((out / gate.RESULTS_FILENAME).read_text())
    roll = res["rollouts"]
    assert roll["source"] == "jsonl" and roll["path"] == str(path)
    assert roll["advantages_synthetic"] is False
    assert roll["n_groups_seen"] == 4 and roll["n_groups_degenerate"] == 1 and roll["n_groups_signal"] == 3
    assert roll["n_zero_advantage"] == 3 and roll["n_rollouts_used"] == 6
    # group ids survive and are used as the clustering unit
    assert {r["group"] for r in res["rollout_info"]} == {"g0:task-0", "g2:task-2", "g3:task-3"}
    assert res["agg"]["cdwb"]["0.3"]["n"] == 6 and res["agg"]["cdwb"]["0.3"]["n_groups"] == 3
    # stored advantages are used as-is
    advs = sorted(r["advantage"] for r in res["rollout_info"])
    assert advs == [-1.0, -1.0, -0.5, 0.5, 1.0, 1.0]
    # mean-level units = all sampled groups; zero-advantage rollouts enter as zero gradients
    sig = res["mean_level"]["signal"]
    assert sig["num_units"] == 4 and sig["num_rollouts"] == 9
    assert sig["group_size_min"] == 2 and sig["group_size_max"] == 3
    assert res["mean_level"]["n_zero_gradient_rollouts_included"] == 3
    assert (out / gate.PLOT_FILENAME).stat().st_size > 0

    # signal-groups only: the degenerate group is left out, the zero rollout of group 2 stays
    out2 = tmp_path / "out2"
    assert gate.main(
        ["--tiny-debug", "--rollouts-jsonl", str(path), "--num-rollouts", "0", "--modes", "cdwb", "--ratios", "0.3",
         "--mean-level-units", "signal-groups", "--no-leak", "--quiet", "--output-dir", str(out2)]
    ) == 0
    sig2 = json.loads((out2 / gate.RESULTS_FILENAME).read_text())["mean_level"]["signal"]
    assert sig2["num_units"] == 3 and sig2["num_rollouts"] == 7


def test_jsonl_in_old_text_format_fails_fast(tmp_path: Path) -> None:
    path = tmp_path / "old.jsonl"
    path.write_text(json.dumps({"prompt": "2+2=", "response": "4", "advantage": 1.0}) + "\n")
    code = gate.main(["--tiny-debug", "--rollouts-jsonl", str(path), "--output-dir", str(tmp_path / "o")])
    assert code == gate.CONFIG_ERROR_EXIT_CODE
    assert not (tmp_path / "o" / gate.RESULTS_FILENAME).exists()


def test_jsonl_model_mismatch_and_vocab_checks(tmp_path: Path) -> None:
    groups = _make_groups([[1.0, -1.0]], seq_len=24)
    path = tmp_path / "r.jsonl"
    write_rollouts_jsonl(path, groups, meta={"model": "some/other-model"})
    args = gate.parse_args(["--rollouts-jsonl", str(path), "--model", "Qwen/Qwen3-4B-Base"])
    with pytest.raises(gate.ConfigError, match="different|produced by"):
        gate.load_groups_from_jsonl(args)
    args_ok = gate.parse_args(["--rollouts-jsonl", str(path), "--model", "Qwen/Qwen3-4B-Base", "--allow-model-mismatch"])
    loaded, source = gate.load_groups_from_jsonl(args_ok)
    assert len(loaded) == 1 and source["warnings"]
    with pytest.raises(gate.ConfigError, match="vocabulary"):
        gate.prepare_rollouts(loaded, args_ok, source, vocab_size=16)


def test_all_degenerate_groups_fail_fast() -> None:
    args = gate.parse_args(["--tiny-debug"])
    with pytest.raises(gate.ConfigError, match="No usable rollout"):
        _batch(_make_groups([[0.0, 0.0], [0.0, 0.0]]), args)


def test_prepare_rollouts_keeps_whole_groups_and_orders_longest_first() -> None:
    args = gate.parse_args(["--tiny-debug", "--num-rollouts", "3"])
    groups = _make_groups([[1.0, -1.0], [1.0, -1.0], [1.0, -1.0]], seq_len=30)
    groups[1].rollouts[1].input_ids = torch.randint(4, 200, (1, 44))
    batch = _batch(groups, args)
    assert batch.info["n_rollouts_used"] == 4 and batch.info["n_groups_used"] == 2  # whole groups: 2 + 2 >= 3
    assert batch.rollouts[0].seq_len == 44 and batch.rollouts[0].group == "g1:task-1"
    assert batch.info["warnings"] and "far shorter" in batch.info["warnings"][0]


def test_truncation_and_decision_positions_exclude_tail_and_prompt() -> None:
    model = gate.build_tiny_model(0, CPU)
    lm = gate.LMSplit(model)
    assert lm.split
    args = gate.parse_args(["--tiny-debug", "--seq-len", "32", "--top-frac", "0.5"])
    groups = _make_groups([[1.0, -1.0]], seq_len=60, prompt_len=10)
    batch = _batch(groups, args)
    assert batch.info["n_truncated_to_seq_len"] == 2
    for item in batch.rollouts:
        assert item.seq_len == 32 and item.truncated_by_gate and item.orig_seq_len == 60
        s_idx = gate.prepare_decision_tokens(lm, item.input_ids, item.response_start, args)
        # Candidate positions are [max(P - 1, 0), T - 1) = [9, 31) predicting response tokens [10, 32)
        assert s_idx.numel() == math.ceil(0.5 * (31 - 9))
        assert int(s_idx.min()) >= 9  # targets s_idx + 1 >= 10 (never a prompt token)
        assert int(s_idx.max()) <= 30  # s + 1 must exist inside the truncated sequence
    # A valid 1-token response (prompt_len=11, seq_len=12) keeps position 10 predicting token 11.
    args1 = gate.parse_args(["--tiny-debug", "--seq-len", "12"])
    one_tok = _make_groups([[1.0, -1.0]], seq_len=60, prompt_len=11)
    b1 = _batch(one_tok, args1)
    assert len(b1.rollouts) == 2
    s1 = gate.prepare_decision_tokens(lm, b1.rollouts[0].input_ids, b1.rollouts[0].response_start, args1)
    assert torch.equal(s1, torch.tensor([10]))
    # A rollout whose response does not survive truncation (0 response tokens) is dropped.
    args2 = gate.parse_args(["--tiny-debug", "--seq-len", "12"])
    late = _make_groups([[1.0, -1.0]], seq_len=60, prompt_len=12)
    with pytest.raises(gate.ConfigError, match="without room"):
        _batch(late, args2)
    args3 = gate.parse_args(["--tiny-debug", "--seq-len", "32", "--overlength", "drop"])
    with pytest.raises(gate.ConfigError, match="over-length"):
        _batch(_make_groups([[1.0, -1.0]], seq_len=60), args3)


def test_decision_selection_matches_library_on_full_logits() -> None:
    model = gate.build_tiny_model(4, CPU)
    lm = gate.LMSplit(model)
    args = gate.parse_args(["--tiny-debug", "--top-frac", "0.2", "--logit-chunk-size", "7"])
    ids = torch.randint(4, 256, (1, 50), generator=torch.Generator().manual_seed(0))
    for start in (0, 9, 47, 49):
        ours = gate.prepare_decision_tokens(lm, ids, start, args)
        with torch.no_grad():
            logits = model(input_ids=ids).logits[0]
        ref = select_decision_tokens(logits[:-1], top_frac=0.2, response_start=max(0, start - 1))
        assert torch.equal(ours, ref)
        assert int(ours.max()) < 49


def test_loss_on_subset_of_positions_equals_full_logits_loss() -> None:
    model = gate.build_tiny_model(5, CPU)
    lm = gate.LMSplit(model)
    ids = torch.randint(4, 256, (1, 30), generator=torch.Generator().manual_seed(1))
    pos = torch.tensor([10, 17, 28])
    model.zero_grad(set_to_none=True)
    gate._loss_backward(model, lm, ids, pos, ids[0, pos + 1], advantage=-0.7)
    g_split = _flat_grads(model)
    model.zero_grad(set_to_none=True)
    gate.compute_rlvr_loss_on_S(model(input_ids=ids).logits, ids, pos, -0.7).backward()
    g_full = _flat_grads(model)
    assert torch.allclose(g_split, g_full, rtol=1e-5, atol=1e-7)
    with pytest.raises(ValueError):
        gate.compute_rlvr_loss_on_S(model(input_ids=ids).logits, ids, torch.tensor([29]), 1.0)  # no target for T-1


def test_strip_trailing_padding() -> None:
    ids = torch.tensor([[5, 6, 7, 8, 9, 0, 0, 0]])
    out, n = gate.strip_trailing_padding(ids, response_start=2, pad_token_id=0)
    assert out.tolist() == [[5, 6, 7, 8, 9, 0]] and n == 2  # one terminator kept
    same, n0 = gate.strip_trailing_padding(ids, 2, None)
    assert same is ids and n0 == 0
    single = torch.tensor([[5, 6, 7, 0]])
    assert gate.strip_trailing_padding(single, 2, 0)[1] == 0
    args = gate.parse_args(["--tiny-debug", "--pad-token-id", "0"])
    groups = _make_groups([[1.0, -1.0]], seq_len=30)
    for r in groups[0].rollouts:
        r.input_ids[0, -6:] = 0
    batch = _batch(groups, args)
    assert batch.info["n_padding_tokens_stripped"] == 10
    assert all(it.seq_len == 25 for it in batch.rollouts)


# --------------------------------------------------------------------------------------------
# 6. memory budget, fail-fast, probe
# --------------------------------------------------------------------------------------------


def test_memory_estimate_qwen3_4b_fits_only_where_documented() -> None:
    dims = gate.QWEN3_4B_DIMS
    assert dims.num_params == pytest.approx(4.02e9, rel=0.01)
    est = lambda t, p, ck: gate.estimate_memory(  # noqa: E731
        dims, t, p, ck, noise_floor_precision="fp32" if p == "bf16" else None
    )["peak_gb"]
    budget = 78.0
    assert est(4096, "bf16", True) < budget and est(8192, "bf16", True) < budget
    assert est(4096, "bf16", False) < budget
    assert est(8192, "bf16", False) > 80.0
    assert est(4096, "fp32", False) > 80.0 and est(8192, "fp32", False) > 80.0
    assert est(4096, "fp32", True) < budget and est(8192, "fp32", True) < budget
    # monotone in T, and the table in the docstring is the output of the estimator
    assert est(8192, "bf16", True) > est(4096, "bf16", True)
    table = gate.format_memory_table()
    doc = gate.__doc__
    for line in table.splitlines():
        assert line.strip() in doc, f"docstring memory table is stale: {line!r}"


def test_memory_plan_auto_checkpointing_and_fail_fast() -> None:
    dims = gate.QWEN3_4B_DIMS
    kw = dict(supports_checkpointing=True, noise_floor_precision="fp32", quadratic_attention=False)
    auto = gate.parse_args([])
    plan4k = gate.decide_memory_plan(dims, 4096, "bf16", auto, 78.0, **kw)
    assert plan4k["grad_checkpointing"] is False and plan4k["fits"] is True
    assert plan4k["warnings"] and "O(T^2)" in plan4k["warnings"][0]  # the flash-kernel assumption is flagged
    plan8k = gate.decide_memory_plan(dims, 8192, "bf16", auto, 78.0, **kw)
    assert plan8k["grad_checkpointing"] is True and plan8k["fits"] is True

    off = gate.parse_args(["--grad-checkpointing", "off"])
    with pytest.raises(gate.ConfigError) as exc:
        gate.decide_memory_plan(dims, 8192, "bf16", off, 78.0, **kw)
    msg = str(exc.value.code)
    assert "NOT to fit" in msg and "--grad-checkpointing on" in msg and "T = 8192" in msg
    # eager attention keeps T x T probabilities in every layer: refused even with checkpointing off at 4K
    with pytest.raises(gate.ConfigError):
        gate.decide_memory_plan(dims, 4096, "bf16", off, 78.0, supports_checkpointing=True,
                                noise_floor_precision="fp32", quadratic_attention=True)
    # no checkpointing support + too long
    with pytest.raises(gate.ConfigError):
        gate.decide_memory_plan(dims, 8192, "bf16", auto, 78.0, supports_checkpointing=False,
                                noise_floor_precision=None, quadratic_attention=False)
    skip = gate.parse_args(["--grad-checkpointing", "off", "--skip-memory-check"])
    assert gate.decide_memory_plan(dims, 8192, "bf16", skip, 78.0, **kw)["fits"] is False
    # unknown budget (CPU): nothing refused, auto means off
    assert gate.decide_memory_plan(dims, 8192, "bf16", auto, None, **kw)["grad_checkpointing"] is False


def test_cli_fails_fast_when_budget_is_too_small(tmp_path: Path) -> None:
    code = gate.main(["--tiny-debug", "--memory-budget-gb", "0.00001", "--output-dir", str(tmp_path)])
    assert code == gate.CONFIG_ERROR_EXIT_CODE
    assert not (tmp_path / gate.RESULTS_FILENAME).exists()


def test_bad_flags_fail_before_loading_anything() -> None:
    for argv in (["--ratios", "0.2,1.5"], ["--modes", "cdwb,bogus"], ["--ratios", "0.2", "--gate-ratio", "0.3"],
                 ["--top-frac", "0"], ["--throughput-gains", "1.5,x"]):
        with pytest.raises(gate.ConfigError):
            gate.parse_args(argv)


def test_memory_probe_falls_back_to_checkpointing_on_oom(monkeypatch: pytest.MonkeyPatch) -> None:
    model = gate.build_tiny_model(0, CPU, arch="qwen3")
    args = gate.parse_args(["--tiny-debug", "--modes", "cdwb", "--ratios", "0.3", "--num-rollouts", "0",
                            "--noise-floor-rollouts", "0", "--no-leak", "--quiet"])
    batch = _batch(_make_groups([[1.0, -1.0]], seq_len=32), args)
    real = gate._loss_backward
    calls = {"oom": 0}

    def _oom_without_checkpointing(model_, *a, **k):
        if not model_.training:  # checkpointing is only active in train mode
            calls["oom"] += 1
            raise gate.OutOfMemoryError("simulated")
        return real(model_, *a, **k)

    monkeypatch.setattr(gate, "_loss_backward", _oom_without_checkpointing)
    summary, _v, state = gate.run_gate(model, batch, args, memory_probe=True, checkpoint_fallback=True)
    assert calls["oom"] == 1
    env = summary["environment"]
    assert env["grad_checkpointing"] is True and env["memory_probe"]["fell_back_to_checkpointing"] is True
    assert len(state.records) == 2 and all(p.grad is None for p in model.parameters())

    # without the fallback (--grad-checkpointing off) the run stops before accumulating anything
    model2 = gate.build_tiny_model(0, CPU, arch="qwen3")
    with pytest.raises(gate.ConfigError, match="memory probe"):
        gate.run_gate(model2, batch, args, memory_probe=True, checkpoint_fallback=False)


# --------------------------------------------------------------------------------------------
# 7. real code paths on tiny models: checkpointing, precision noise floor, resume, CLI
# --------------------------------------------------------------------------------------------


def test_gradient_checkpointing_gives_same_fidelity_and_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    args = gate.parse_args(["--tiny-debug", "--modes", "cdwb,random", "--ratios", "0.3", "--num-rollouts", "0",
                            "--noise-floor-rollouts", "0", "--quiet"])
    groups = _make_groups([[1.0, -1.0], [1.0, -1.0]], seq_len=40, seed=11)
    plain_model = gate.build_tiny_model(0, CPU, arch="qwen3")
    s_plain, _, st_plain = gate.run_gate(plain_model, _batch(groups, args), args)
    ckpt_model = gate.build_tiny_model(0, CPU, arch="qwen3")
    import transformers.modeling_utils as hf_modeling_utils

    calls = {"n": 0}
    real_checkpoint = hf_modeling_utils.checkpoint

    def _counting_checkpoint(*a, **k):
        calls["n"] += 1
        return real_checkpoint(*a, **k)

    monkeypatch.setattr(hf_modeling_utils, "checkpoint", _counting_checkpoint)
    s_ckpt, _, st_ckpt = gate.run_gate(ckpt_model, _batch(groups, args), args, grad_checkpointing=True)
    # 4 rollouts x (1 exact + 2 approximate) grad-enabled forwards x 4 layers went through torch's checkpoint
    assert calls["n"] == 4 * 3 * 4
    assert s_ckpt["environment"]["grad_checkpointing"] is True
    assert ckpt_model.training and ckpt_model.is_activation_checkpointing  # checkpointing was really active
    assert not plain_model.training
    for a, b in zip(st_plain.records, st_ckpt.records):
        assert a["rollout_id"] == b["rollout_id"] and a["mode"] == b["mode"]
        assert b["cosine"] == pytest.approx(a["cosine"], abs=1e-5)
        assert b["rel_l2"] == pytest.approx(a["rel_l2"], abs=1e-5)
        assert b["leak_uniform_heads"] == pytest.approx(a["leak_uniform_heads"], abs=1e-5)
    iso = s_ckpt["isolation"]
    assert iso["all_inactive_grad_zero"] and iso["all_layers_recorded"] and iso["forward_identical"]
    assert iso["approximation_active"] and iso["active_grad_nonzero"]


def test_noise_floor_bf16_vs_fp32_and_lossless_parameter_round_trip() -> None:
    model = gate.build_tiny_model(0, CPU, arch="qwen3", dtype=torch.bfloat16)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    buffers_before = {n: (b.dtype, b.detach().clone()) for n, b in model.named_buffers()}
    args = gate.parse_args(["--tiny-debug", "--modes", "cdwb,random,no_anchor", "--ratios", "0.2", "--num-rollouts", "0",
                            "--no-leak", "--quiet"])
    batch = _batch(_make_groups([[1.0, -1.0], [1.0, -1.0]], seq_len=40, seed=13), args)
    summary, verdict, state = gate.run_gate(model, batch, args, run_precision="bf16", noise_floor=(2, "fp32"))
    nf = summary["noise_floor"]
    assert nf["n"] == 2 and nf["run_precision"] == "bf16" and nf["reference_precision"] == "fp32"
    for r in nf["rollouts"]:
        assert r["checkpointed"] is True  # the float32 pass is checkpointed whenever supported
        assert 0.0 < r["cosine"] < 1.0  # bf16 rounding is visible, i.e. the measurement is not vacuous
        assert r["rel_l2_vs_reference"] > 0.0
    assert nf["min_cosine"] == min(r["cosine"] for r in nf["rollouts"])
    assert nf["passed"] == (nf["min_cosine"] >= nf["required_min_cosine"])
    assert any("noise floor" in p.name and p.passed == nf["passed"] for p in verdict.preconditions)
    # parameters are back in bf16, bit-identical; buffers were never touched
    for name, p in model.named_parameters():
        assert p.dtype == torch.bfloat16 and torch.equal(p.detach(), before[name])
    for name, b in model.named_buffers():
        assert b.dtype == buffers_before[name][0] and torch.equal(b, buffers_before[name][1])
    assert not model.training
    assert len(state.records) == 4 * 3  # the main loop ran in bf16 afterwards
    assert all(math.isfinite(r["cosine"]) for r in state.records)


def test_cast_parameters_leaves_buffers_alone() -> None:
    model = gate.build_tiny_model(0, CPU)
    model.register_buffer("probe_buffer", torch.tensor([1.0000001, 3.3333333], dtype=torch.float32))
    gate.cast_parameters(model, torch.bfloat16)
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())
    assert model.probe_buffer.dtype == torch.float32
    model.lm_head.weight.grad = torch.zeros_like(model.lm_head.weight)
    with pytest.raises(RuntimeError):
        gate.cast_parameters(model, torch.float32)


def test_resume_skips_finished_rollouts_and_checks_fingerprint(tmp_path: Path) -> None:
    model = gate.build_tiny_model(0, CPU)
    argv = ["--tiny-debug", "--modes", "cdwb", "--ratios", "0.3", "--num-rollouts", "0", "--noise-floor-rollouts", "0",
            "--no-leak", "--quiet"]
    args = gate.parse_args(argv)
    groups = _make_groups([[1.0, -1.0], [1.0, -1.0], [1.0, -1.0]], seq_len=32, seed=17)
    full_summary, _, full_state = gate.run_gate(model, _batch(groups, args), args)

    # first run dies after 3 rollouts ...
    state = gate.GateState(gate.make_sketcher(args, 10))
    fp = gate.state_fingerprint(args, "fp32", state.sketcher)
    path = tmp_path / gate.STATE_FILENAME
    args.save_every = 1

    def _crash(idx, item, st) -> None:
        if idx == 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        gate.run_gate(model, _batch(groups, args), args, state=state, on_rollout_end=_crash,
                      save_fn=lambda: gate.save_state(state, path, fp))
    assert all(p.grad is None for p in model.parameters())
    # ... the second one resumes from the saved state
    resumed = gate.GateState(gate.make_sketcher(args, 10))
    gate.load_state(resumed, path, fp)
    assert len(resumed.rollout_info) == 3
    processed: list[str] = []
    summary, _, resumed = gate.run_gate(model, _batch(groups, args), args, state=resumed,
                                        on_rollout_end=lambda i, it, st: processed.append(it.rollout_id))
    assert len(processed) == 3 and len(resumed.rollout_info) == 6
    assert summary["agg"]["cdwb"]["0.3"]["cosine_mean"] == pytest.approx(
        full_summary["agg"]["cdwb"]["0.3"]["cosine_mean"], abs=1e-9)
    assert summary["mean_level"]["signal"]["signal_sq_naive"] == pytest.approx(
        full_summary["mean_level"]["signal"]["signal_sq_naive"], rel=1e-9)
    # summarising twice does not double-count anything
    again = gate.summarize(resumed, _batch(groups, args), args)
    assert again["mean_level"]["signal"]["num_rollouts"] == 6

    other = gate.parse_args(argv[:4] + ["0.4"] + argv[5:])
    with pytest.raises(gate.ConfigError, match="different settings"):
        gate.load_state(gate.GateState(gate.make_sketcher(other, 10)), path,
                        gate.state_fingerprint(other, "fp32", resumed.sketcher))


def _save_local_checkpoint(tmp_path: Path) -> Path:
    """A tiny random Qwen2 checkpoint + byte-level BPE tokenizer saved to disk (no network)."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=256 + 3 + 200, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"], show_progress=False,
    )
    from cdwb.rollouts import build_base_prompt

    tok.train_from_iterator([build_base_prompt("What is 6 times 7?").text] * 20, trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=len(fast), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=4096, tie_word_embeddings=True,
        eos_token_id=fast.eos_token_id, pad_token_id=fast.pad_token_id,
    )
    model_dir = tmp_path / "tiny-local-qwen2"
    Qwen2ForCausalLM(cfg).save_pretrained(model_dir)
    fast.save_pretrained(model_dir)
    return model_dir


def test_real_model_code_path_with_local_checkpoint(tmp_path: Path) -> None:
    """Everything a real run does except the download: from_pretrained(dtype=...), AutoTokenizer,
    GRPO-group generation through cdwb.rollouts from a train JSONL, saving and re-reading the
    rollouts, bf16 + noise floor, verdict-based exit code."""
    model_dir = _save_local_checkpoint(tmp_path)
    tasks = tmp_path / "train_tasks.jsonl"
    tasks.write_text("".join(json.dumps({"question": f"What is {i} plus {i}?", "answer": str(2 * i)}) + "\n"
                             for i in range(1, 5)))
    out = tmp_path / "gen"
    common = ["--model", str(model_dir), "--device", "cpu", "--modes", "cdwb,random", "--ratios", "0.2",
              "--seq-len", "2048", "--query-chunk-size", "64", "--logit-chunk-size", "50", "--quiet",
              "--bootstrap-samples", "200"]
    gen = ["--dataset", "jsonl", "--tasks-jsonl", str(tasks), "--group-size", "2", "--num-rollouts", "4",
           "--max-groups", "2", "--max-new-tokens", "10"]
    # A random model never produces a boxed answer: every group is degenerate -> refuse, do not invent signal.
    assert gate.main(common + gen + ["--output-dir", str(out)]) == gate.CONFIG_ERROR_EXIT_CODE
    saved = out / gate.ROLLOUTS_FILENAME
    assert saved.exists()  # the generated rollouts were saved before the gate refused
    assert not (out / gate.RESULTS_FILENAME).exists()

    # Plumbing run with explicitly synthetic advantages: completes, INCONCLUSIVE, exit code 2.
    code = gate.main(common + gen + ["--synthetic-advantages", "--output-dir", str(out)])
    assert code == 2
    res = json.loads((out / gate.RESULTS_FILENAME).read_text())
    assert res["rollouts"]["source"] == "generated" and res["rollouts"]["split"] == "train"
    assert res["rollouts"]["sampling"]["temperature"] == 1.0 and res["rollouts"]["sampling"]["top_k"] == 0
    assert res["advantages_synthetic"] is True and res["verdict"]["status"] == INCONCLUSIVE
    assert res["environment"]["precision"] == "fp32" and res["environment"]["lm_head_on_decision_tokens_only"] is True
    assert res["rollouts"]["n_rollouts_used"] == 4 and res["rollouts"]["n_groups_used"] == 2
    seq = res["rollouts"]["analysed_seq_len"]["max"]
    assert seq > 300  # the few-shot prompt: long enough to exercise query / logit chunking
    assert res["isolation"]["all_inactive_grad_zero"] and res["isolation"]["forward_identical"]
    assert res["model"]["name"] == str(model_dir)

    # Re-use the saved rollouts (as the gate would re-use the pilot's), in bf16 with the noise floor.
    out2 = tmp_path / "reuse"
    reuse = ["--rollouts-jsonl", str(saved), "--precision", "bf16", "--synthetic-advantages", "--output-dir", str(out2)]
    assert gate.main(common + reuse) == 2
    res2 = json.loads((out2 / gate.RESULTS_FILENAME).read_text())
    assert res2["rollouts"]["source"] == "jsonl" and res2["rollouts"]["meta"]["model"] == str(model_dir)
    assert res2["environment"]["precision"] == "bf16"
    assert res2["noise_floor"]["n"] == 2 and res2["noise_floor"]["reference_precision"] == "fp32"
    assert all(0.0 < r["cosine"] <= 1.0 for r in res2["noise_floor"]["rollouts"])
    assert {r["rollout_id"] for r in res2["rollout_info"]} == {r["rollout_id"] for r in res["rollout_info"]}
    # without the flag the stored (all-zero) advantages are respected: nothing to analyse
    assert gate.main(common + ["--rollouts-jsonl", str(saved), "--output-dir", str(tmp_path / "x")]) == 3
    # and a JSONL produced by another model is refused
    assert gate.main(["--model", "some/other-model", "--rollouts-jsonl", str(saved),
                      "--output-dir", str(tmp_path / "y")]) == 3


def test_cli_smoke_tiny_debug_backward_compatible(tmp_path: Path) -> None:
    out_dir = tmp_path / "eval_grad_fidelity"
    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--tiny-debug", "--ratios", "0.20,0.40", "--output-dir", str(out_dir)],
        cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=120,
    )
    elapsed = time.time() - t0
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert elapsed < 20.0
    res = json.loads((out_dir / "grad_fidelity_results.json").read_text())
    assert isinstance(res, dict)
    assert (out_dir / "grad_fidelity_plot.png").stat().st_size > 0
    # honest labelling of the smoke run
    assert res["verdict"]["status"] == INCONCLUSIVE
    assert res["advantages_synthetic"] is True
    assert "=== Gate A: gradient fidelity: INCONCLUSIVE ===" in proc.stdout
    assert "END-TO-END" in proc.stdout
    # the old keys the plot / downstream readers used are still there
    for mode in ("cdwb", "no_anchor", "window_zero", "random"):
        for ratio in ("0.2", "0.4"):
            entry = res["agg"][mode][ratio]
            assert {"cosine_mean", "rel_l2_mean", "leak_mean", "active_ratio_mean", "all_inactive_zero"} <= set(entry)
            assert abs(entry["active_ratio_mean"] - float(ratio)) <= 0.011
    assert res["isolation"]["all_inactive_grad_zero"] and res["isolation"]["forward_identical"]
    assert res["noise_floor"]["n"] == 1 and res["noise_floor"]["reference_precision"] == "fp64"
    assert len(res["records"]) == 6 * 4 * 2
    assert res["theory_alignment"]["available"] and "at_gate_ratio" in res["theory_alignment"]
    assert set(res["mean_level"]["configs"]) == {f"{m}@{r}" for m in res["modes"] for r in ("0.2", "0.4")}


def test_exit_code_follows_verdict_outside_tiny_debug() -> None:
    args = _real_args()
    assert args.exit_code == "auto" and not args.tiny_debug
    verdict, _, _ = _verdict(args)
    assert verdict.exit_code == 0
    bad, _, _ = _verdict(args, cos={"cdwb": 0.5, "random": 0.6, "no_anchor": 0.7, "window_zero": 0.9})
    assert bad.exit_code == 1
    inc, _, _ = _verdict(args, synthetic=True)
    assert inc.exit_code == 2
