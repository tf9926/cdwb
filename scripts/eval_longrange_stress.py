#!/usr/bin/env python3
"""Long-range / multi-hop dependency stress test for CDWB.

The script has two parts with very different evidential weight.

1. REAL-MODEL LONG-RANGE TEST (`--model NAME`): the gate. Natural-language documents in which
   the answer depends on a fact stated early, directly (1 hop, control) or through a bridge
   statement in the middle (2+ hops), separated by long filler. An example only counts if the
   model under test demonstrably uses the fact (answer log-prob drops when the fact / bridge is
   corrupted, and exact backprop puts a non-trivial share of the input-embedding gradient on the
   fact tokens). On valid examples it compares cdwb (2 hops), cdwb (1 hop), no_anchor, random,
   window_zero and an attention-free oracle at the same active ratio: recall of the fact / bridge
   spans, recovery of the exact input-embedding gradient on the fact tokens, global
   parameter-gradient cosine, exact isolation. A `cdwb.gate_stats.GateVerdict` (PASS / FAIL /
   INCONCLUSIVE with preconditions, paired confidence intervals and resolution notes) is printed
   and written to JSON. See `cdwb/longrange_bench.py` for definitions and limits.

2. PLANTED-CIRCUIT SELECTION-MECHANICS CHECK (always cheap, runs unless `--skip-planted`): a
   randomly initialised toy model whose 2-hop attention path is written into the attention logits
   by hand. It only checks that the selection code follows an attention path that exists. It is
   circular with respect to the gate question and is NOT evidence about real models. Without
   `--model` the gate verdict is therefore INCONCLUSIVE by construction.

Usage:
    # CPU plumbing smoke test (no downloads; random tiny model -> INCONCLUSIVE path, exit 0)
    python scripts/eval_longrange_stress.py --tiny-debug --output-dir /tmp/debug_2hop

    # Planted selection-mechanics check only (not a gate result)
    python scripts/eval_longrange_stress.py --planted-only --seq-len 512 --num-trials 10

    # The gate on a real model (one context length per run)
    python scripts/eval_longrange_stress.py --model Qwen/Qwen3-4B --context-len 8192 \
        --output-dir outputs/longrange_stress_8k

Exit code: with `--model`, the verdict's exit code (0 PASS, 1 FAIL, 2 INCONCLUSIVE) unless
`--always-exit-zero`; with `--tiny-debug` or without `--model`, always 0 (no gate was run).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

# Allow running directly as `python scripts/eval_longrange_stress.py` without editable install.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from cdwb.gate_stats import GateVerdict
from cdwb.longrange_bench import (
    ALL_METHODS,
    GATE_NAME,
    TEMPLATES,
    LongRangeConfig,
    WordStubTokenizer,
    benchmark_example,
    build_longrange_verdict,
    make_tiny_random_lm,
    prepare_model_for_gate,
    run_longrange_benchmark,
)
from cdwb.selection import select_active_set
from cdwb.synthetic_bench import (
    PLANTED_BENCH_DISCLAIMER,
    PLANTED_BENCH_KIND,
    TwoHopCausalTransformer,
    evaluate_two_hop_gradient_recovery,
    generate_two_hop_example,
)

JSON_NAME = "longrange_stress.json"
PLOT_NAME = "longrange_stress.png"


def _csv(text: str) -> list[str]:
    return [t.strip() for t in text.split(",") if t.strip()]


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CDWB long-range / multi-hop dependency stress test",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    mode = parser.add_argument_group("run mode")
    mode.add_argument(
        "--tiny-debug",
        action="store_true",
        help="CPU plumbing smoke test: tiny planted check + the real-model code path on a tiny "
        "RANDOM model with a stub tokenizer (expected verdict: INCONCLUSIVE). Always exits 0.",
    )
    mode.add_argument("--model", type=str, default=None, help="HuggingFace causal LM to run the gate on.")
    mode.add_argument("--planted-only", action="store_true", help="Run only the planted selection-mechanics check.")
    mode.add_argument("--skip-planted", action="store_true", help="Skip the planted selection-mechanics check.")
    mode.add_argument("--always-exit-zero", action="store_true", help="Exit 0 regardless of the verdict.")
    mode.add_argument("--seed", type=int, default=42, help="Base random seed.")
    mode.add_argument("--device", type=str, default="auto", help="'auto', 'cpu', 'cuda', 'cuda:0', 'mps'.")
    mode.add_argument(
        "--output-dir",
        type=str,
        default=str(_REPO_ROOT / "outputs" / "longrange_stress"),
        help=f"Directory for {JSON_NAME} and {PLOT_NAME}.",
    )

    shared = parser.add_argument_group("selection (both parts)")
    shared.add_argument("--target-ratio", type=float, default=0.20, help="Active token ratio |U|/T.")
    shared.add_argument("--depth-power", type=float, default=1.0, help="Reverse-depth exponent p.")

    planted = parser.add_argument_group("planted selection-mechanics check (toy model, not evidence)")
    planted.add_argument("--seq-len", type=int, default=256, help="Toy sequence length T.")
    planted.add_argument("--num-trials", type=int, default=6, help="Number of random toy trials.")
    planted.add_argument("--num-layers", type=int, default=4, help="Toy Transformer layers.")
    planted.add_argument("--num-heads", type=int, default=4, help="Toy attention heads.")
    planted.add_argument("--hidden-dim", type=int, default=32, help="Toy hidden dimension.")
    planted.add_argument("--window-size", type=int, default=4, help="Toy local causal window W.")
    planted.add_argument("--route-strength", type=float, default=8.0, help="Planted routing logit bias.")

    real = parser.add_argument_group("real-model long-range test: model and data")
    real.add_argument("--tokenizer", type=str, default=None, help="Tokenizer name (default: --model).")
    real.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    real.add_argument("--attn-implementation", type=str, default="sdpa", help="Passed to from_pretrained.")
    real.add_argument("--local-files-only", action="store_true", help="Never contact the hub.")
    real.add_argument(
        "--grad-checkpointing",
        action="store_true",
        help="Enable activation checkpointing (puts the model in train(); refused if dropout > 0).",
    )
    real.add_argument("--prompt-format", type=str, default="raw", choices=["raw", "chat"])
    real.add_argument("--no-bos", action="store_true", help="Do not prepend the tokenizer's BOS token.")
    real.add_argument("--context-len", type=int, default=4096, help="Target total tokens per example.")
    real.add_argument("--hops", type=str, default="1,2", help="Comma list of hop counts (1 = direct control).")
    real.add_argument("--templates", type=str, default=",".join(TEMPLATES), help="Comma list of templates.")
    real.add_argument("--num-distractors", type=int, default=2, help="Distractor facts per example.")
    real.add_argument("--max-examples-per-hop", type=int, default=64, help="Examples tried per hop count.")
    real.add_argument(
        "--target-valid-per-hop",
        type=int,
        default=40,
        help="Stop a hop count early once this many VALID examples exist (0 = never stop early).",
    )
    real.add_argument("--methods", type=str, default=",".join(ALL_METHODS), help="Comma list of methods.")
    real.add_argument("--anchor-window-size", type=int, default=32, help="Local causal window W (real model).")
    real.add_argument("--query-chunk-size", type=int, default=256, help="Query chunk for attention extraction.")
    real.add_argument("--forward-mode", type=str, default="auto", choices=["auto", "fast", "full"],
                      help="How decision logits are computed (see DecisionForward).")
    real.add_argument("--measure-invalid", action="store_true",
                      help="Also measure examples that fail validity (never used in statistics).")
    real.add_argument("--no-routing-diagnostic", action="store_true", help="Skip the bridge-detached backward.")
    real.add_argument("--leak-diagnostics", action="store_true", help="Adjoint-weighted leak per method (+1 forward each).")
    real.add_argument("--no-param-fidelity", action="store_true",
                      help="Skip global parameter-gradient cosine (saves one gradient copy on the device).")

    thr = parser.add_argument_group("real-model long-range test: validity and verdict thresholds")
    thr.add_argument("--min-logprob-drop", type=float, default=1.0,
                     help="Validity (a): answer log-prob drop (nats) when the fact / each bridge is corrupted.")
    thr.add_argument("--min-clean-first-token-prob", type=float, default=0.0,
                     help="Validity (a), optional: minimum clean probability of the first answer token.")
    thr.add_argument("--min-fact-grad-share", type=float, default=0.01,
                     help="Validity (b): fact tokens' share of the exact input-embedding gradient L2 norm.")
    thr.add_argument("--min-fact-grad-enrichment", type=float, default=10.0,
                     help="Validity (b): per-token gradient energy on fact tokens relative to filler tokens.")
    thr.add_argument("--min-valid-examples", type=int, default=20,
                     help="Precondition: valid multi-hop examples needed for a PASS/FAIL verdict.")
    thr.add_argument("--min-gap-vs-baselines", type=float, default=0.20,
                     help="Criterion: cdwb_2hop minus no_anchor / random in fact-gradient cosine.")
    thr.add_argument("--min-fact-grad-cosine", type=float, default=0.50,
                     help="Criterion: absolute fact-gradient cosine of cdwb_2hop.")
    thr.add_argument("--one-hop-margin", type=float, default=0.05,
                     help="Criterion: non-inferiority margin of cdwb_2hop versus cdwb_1hop.")
    thr.add_argument("--confidence", type=float, default=0.95, help="Confidence level of all intervals.")
    thr.add_argument("--n-boot", type=int, default=10_000, help="Bootstrap resamples.")
    thr.add_argument("--isolation-atol", type=float, default=0.0, help="Max inactive gradient magnitude allowed.")
    thr.add_argument("--forward-tol", type=float, default=1e-4, help="Max loss change caused by the hooks.")
    thr.add_argument("--ratio-tol", type=float, default=0.01, help="Max deviation of |U|/T from the target.")
    return parser.parse_args(argv)


def _resolve_device(device_arg: str, force_cpu: bool) -> torch.device:
    if force_cpu or device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "auto":
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    return torch.device(device_arg)


# --------------------------------------------------------------------------------------------
# Part 2: planted-circuit selection-mechanics check (toy model; NOT evidence about real models)
# --------------------------------------------------------------------------------------------


def run_planted_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Selection-mechanics check on the planted-circuit toy model (see `cdwb.synthetic_bench`).

    The 2-hop path is written into the attention logits by hand, so this only verifies that the
    selector follows an existing attention path and that the detach hooks isolate exactly.
    """
    seq_len = 96 if args.tiny_debug else args.seq_len
    num_trials = 3 if args.tiny_debug else args.num_trials
    window_size = 3 if args.tiny_debug else args.window_size
    device = _resolve_device(args.device, args.tiny_debug)

    methods = [
        ("cdwb_2hop", dict(mode="cdwb", num_hops=2)),
        ("cdwb_1hop", dict(mode="cdwb", num_hops=1)),
        ("no_anchor", dict(mode="no_anchor", num_hops=1)),
        ("random", dict(mode="random", num_hops=1)),
    ]
    per_method_trials: dict[str, list[dict[str, Any]]] = {name: [] for name, _ in methods}

    for trial in range(num_trials):
        trial_seed = args.seed + trial * 17
        model = TwoHopCausalTransformer(
            vocab_size=64,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            seed=trial_seed,
        ).to(device)
        example = generate_two_hop_example(
            seq_len=seq_len,
            num_prompt_facts=3,
            num_bridges=3,
            num_decisions=3,
            vocab_size=64,
            seed=trial_seed,
            device=device,
        )
        with torch.no_grad():
            fwd = model(
                example.input_ids,
                example=example,
                active_mask=None,
                return_attentions=True,
                record_hidden_grads=False,
                route_strength=args.route_strength,
            )
            attns = fwd["attentions"]

        for method_name, cfg in methods:
            active_res = select_active_set(
                seq_len=seq_len,
                decision_indices=example.decision_indices,
                attn_weights=attns,
                window_size=window_size,
                target_ratio=args.target_ratio,
                num_hops=cfg["num_hops"],
                depth_power=args.depth_power,
                mode=cfg["mode"],
                prompt_end=example.prompt_end,
                seed=trial_seed,
            )
            per_method_trials[method_name].append(
                evaluate_two_hop_gradient_recovery(
                    model=model,
                    example=example,
                    active_result=active_res,
                    route_strength=args.route_strength,
                )
            )

    metric_keys = [
        "active_ratio",
        "bridge_recall",
        "prompt_recall",
        "joint_2hop_recall",
        "prompt_grad_cosine",
        "prompt_grad_rel_l2",
        "global_grad_cosine",
        "global_grad_rel_l2",
        "adjoint_weighted_leak_mean",
        "max_attention_leak_mean",
        "max_inactive_hidden_grad",
        "forward_max_diff",
    ]
    summary = {
        name: {k: float(np.mean([t[k] for t in trials])) for k in metric_keys}
        for name, trials in per_method_trials.items()
    }
    return {
        "kind": PLANTED_BENCH_KIND,
        "is_evidence_about_real_models": False,
        "disclaimer": PLANTED_BENCH_DISCLAIMER,
        "config": {
            "seq_len": seq_len,
            "num_trials": num_trials,
            "num_layers": args.num_layers,
            "num_heads": args.num_heads,
            "hidden_dim": args.hidden_dim,
            "target_ratio": args.target_ratio,
            "window_size": window_size,
            "depth_power": args.depth_power,
            "route_strength": args.route_strength,
            "device": str(device),
        },
        "summary": summary,
    }


def print_planted(planted: dict[str, Any]) -> None:
    cfg = planted["config"]
    print("\n[Planted-circuit SELECTION-MECHANICS check - toy model, NOT evidence about real models]")
    print(f"  {planted['disclaimer']}")
    print(f"  T={cfg['seq_len']}, ratio={cfg['target_ratio']:.2f}, trials={cfg['num_trials']}")
    print(
        f"  {'Method':<12} {'|U|/T':>6} {'BridgeRec':>10} {'PromptRec':>10} "
        f"{'PromptCos':>10} {'GlobalCos':>10} {'Leak(w)':>9} {'MaxInactG':>10}"
    )
    for method, s in planted["summary"].items():
        print(
            f"  {method:<12} {s['active_ratio']:>6.3f} {s['bridge_recall']:>10.3f} "
            f"{s['prompt_recall']:>10.3f} {s['prompt_grad_cosine']:>10.3f} "
            f"{s['global_grad_cosine']:>10.3f} {s['adjoint_weighted_leak_mean']:>9.4f} "
            f"{s['max_inactive_hidden_grad']:>10.2e}"
        )


# --------------------------------------------------------------------------------------------
# Part 1: real-model long-range test
# --------------------------------------------------------------------------------------------


def make_config(args: argparse.Namespace) -> LongRangeConfig:
    return LongRangeConfig(
        target_ratio=args.target_ratio,
        window_size=args.anchor_window_size,
        depth_power=args.depth_power,
        methods=tuple(_csv(args.methods)),
        query_chunk_size=args.query_chunk_size,
        min_logprob_drop=args.min_logprob_drop,
        min_clean_first_token_prob=args.min_clean_first_token_prob,
        min_fact_grad_share=args.min_fact_grad_share,
        min_fact_grad_enrichment=args.min_fact_grad_enrichment,
        min_valid_examples=args.min_valid_examples,
        min_gap_vs_baselines=args.min_gap_vs_baselines,
        min_fact_grad_cosine=args.min_fact_grad_cosine,
        one_hop_margin=args.one_hop_margin,
        confidence=args.confidence,
        n_boot=args.n_boot,
        isolation_atol=args.isolation_atol,
        forward_tol=args.forward_tol,
        ratio_tol=args.ratio_tol,
        measure_invalid=args.measure_invalid,
        routing_diagnostic=not args.no_routing_diagnostic,
        leak_diagnostics=args.leak_diagnostics,
        param_fidelity=not args.no_param_fidelity,
        seed=args.seed,
    )


def load_pretrained(args: argparse.Namespace, device: torch.device) -> tuple[Any, Any, dict[str, Any]]:
    """Load a pretrained causal LM and its tokenizer (the only place that may touch the network)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model, local_files_only=args.local_files_only)
    kwargs = dict(attn_implementation=args.attn_implementation, local_files_only=args.local_files_only)
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, **kwargs)
    except TypeError:  # transformers < 4.56 only knows `torch_dtype`
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, **kwargs)
    model.to(device)
    info = {
        "model": args.model,
        "tokenizer": args.tokenizer or args.model,
        "pretrained": True,
        "dtype": args.dtype,
        "attn_implementation": args.attn_implementation,
        "num_parameters": int(sum(p.numel() for p in model.parameters())),
        "model_class": type(model).__name__,
    }
    return model, tokenizer, info


def run_real_model(args: argparse.Namespace) -> dict[str, Any]:
    """Run the long-range test on `--model`, or on a tiny random model for `--tiny-debug`."""
    cfg = make_config(args)
    hops = [int(h) for h in _csv(args.hops)]
    templates = _csv(args.templates)
    target_valid = args.target_valid_per_hop if args.target_valid_per_hop > 0 else None
    context_len = args.context_len
    max_examples = args.max_examples_per_hop
    prompt_format = args.prompt_format
    num_distractors = args.num_distractors
    examples = None

    if args.tiny_debug:
        # Plumbing only: tiny RANDOM Qwen3-architecture model + stub tokenizer, no downloads.
        device = torch.device("cpu")
        cfg.window_size = min(cfg.window_size, 4)
        cfg.measure_invalid = True  # a random model fails validity; still exercise every code path
        cfg.n_boot = min(cfg.n_boot, 500)
        context_len, max_examples, target_valid = 160, 3, None
        tokenizer: Any = WordStubTokenizer()
        examples = {
            hop: [
                benchmark_example(
                    tokenizer, cfg, hop=hop, index=i, templates=templates, context_len=context_len,
                    num_distractors=num_distractors, prompt_format=prompt_format,
                )
                for i in range(max_examples)
            ]
            for hop in hops
        }
        model: Any = make_tiny_random_lm(tokenizer.vocab_size, arch="qwen3", seed=args.seed)
        info = {
            "model": "tiny-random-qwen3 (randomly initialised, no checkpoint)",
            "tokenizer": "WordStubTokenizer (not a real tokenizer)",
            "pretrained": False,
            "dtype": "float32",
            "attn_implementation": "eager",
            "num_parameters": int(sum(p.numel() for p in model.parameters())),
            "model_class": type(model).__name__,
        }
        bos = None
    else:
        device = _resolve_device(args.device, False)
        model, tokenizer, info = load_pretrained(args, device)
        bos = None if args.no_bos else getattr(tokenizer, "bos_token_id", None)

    prepare_model_for_gate(model, grad_checkpointing=args.grad_checkpointing and not args.tiny_debug)
    for param in model.parameters():
        param.requires_grad_(cfg.param_fidelity)
    info["device"] = str(device)
    info["grad_checkpointing"] = bool(args.grad_checkpointing and not args.tiny_debug)

    print(f"\n[Real-model long-range test] model = {info['model']}  ({info['num_parameters']:,} parameters, {device})")
    print(
        f"  context_len={context_len}, hops={hops}, templates={templates}, methods={list(cfg.methods)}, "
        f"ratio={cfg.target_ratio:.2f}, W={cfg.window_size}"
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    out = run_longrange_benchmark(
        model,
        tokenizer,
        cfg,
        hops=hops,
        templates=templates,
        context_len=context_len,
        max_examples_per_hop=max_examples,
        target_valid_per_hop=target_valid,
        num_distractors=num_distractors,
        prompt_format=prompt_format,
        bos_token_id=bos,
        forward_mode=args.forward_mode,
        progress=print,
        examples=examples,
    )
    info["seconds"] = time.time() - t0
    if device.type == "cuda":
        info["peak_cuda_memory_gb"] = torch.cuda.max_memory_allocated(device) / 2**30

    verdict, summary = build_longrange_verdict(out["records"], cfg, gate=GATE_NAME)
    if not info["pretrained"]:
        verdict.add_precondition(
            "model under test is a pretrained checkpoint",
            False,
            "--tiny-debug uses a randomly initialised tiny model: plumbing check only, never a gate result",
        )
    return {
        "ran": True,
        "model_info": info,
        "config": cfg.to_dict(),
        "data": out["data"],
        "forward": out["forward"],
        "summary": summary,
        "records": out["records"],
        "_verdict": verdict,
    }


def print_real(real: dict[str, Any]) -> None:
    summary = real["summary"]
    print("\n  Validity checks (an example is used only if it passes both):")
    for hop, c in summary["counts"].items():
        print(
            f"    hops={hop}: attempted {c['attempted']}, behavioural dependence {c['pass_behaviour']}, "
            f"gradient dependence {c['pass_gradient']}, valid {c['valid']}, errors {c['errors']}, "
            f"clean top-1 correct {c['first_token_top1']}"
        )
    for hop, block in summary["by_hops"].items():
        if not block["n"]:
            print(f"\n  hops={hop}: no valid measured examples - no statistics.")
            continue
        print(f"\n  hops={hop}: {block['n']} valid examples (mean [CI] where shown)")
        print(
            f"    {'Method':<12} {'|U|/T':>6} {'FactRec':>8} {'BridgeRec':>10} "
            f"{'FactGradCos':>24} {'NormRatio':>10} {'GlobalCos':>10}"
        )
        for method, m in block["methods"].items():
            cos = m["fact_grad_cosine"]

            def fmt(x: Any) -> str:
                return "n/a" if x is None else f"{x:.3f}"

            ci = f"{fmt(cos['estimate'])} [{fmt(cos['lo'])}, {fmt(cos['hi'])}]"
            print(
                f"    {method:<12} {fmt(m['active_ratio']['estimate']):>6} {fmt(m['fact_recall']['estimate']):>8} "
                f"{fmt(m['bridge_recall']['estimate']):>10} {ci:>24} "
                f"{fmt(m['fact_grad_norm_ratio']['estimate']):>10} {fmt(m['global_grad_cosine']['estimate']):>10}"
            )


# --------------------------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------------------------


def json_safe(obj: Any) -> Any:
    """Recursively convert to strict JSON (NaN / inf -> null, tuples -> lists, numpy -> python)."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (bool, str)) or obj is None:
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, torch.Tensor):
        return json_safe(obj.detach().cpu().tolist())
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    return str(obj)


def save_plot(results: dict[str, Any], plot_path: Path) -> None:
    """Three panels: planted check (labelled as such), real-model recall, real-model gradient recovery."""
    planted = results.get("planted_selection_mechanics")
    real = results.get("real_model_longrange") or {}
    status = results["verdict"]["status"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    width = 0.38

    ax = axes[0]
    if planted:
        summary = planted["summary"]
        methods = list(summary.keys())
        x = np.arange(len(methods))
        ax.bar(x - width / 2, [summary[m]["bridge_recall"] for m in methods], width, label="bridge recall")
        ax.bar(x + width / 2, [summary[m]["prompt_recall"] for m in methods], width, label="prompt recall")
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=15)
        ax.set_ylim(0.0, 1.3)
        ax.legend(fontsize=8, loc="upper center", ncol=2)
        ax.grid(axis="y", alpha=0.3)
    else:
        ax.text(0.5, 0.5, "planted check skipped", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Planted toy circuit: selection mechanics only\n(NOT evidence about real models)", fontsize=9)
    ax.set_ylabel("recall")

    crit_block = (real.get("summary") or {}).get("criteria_set") or {}
    crit_hops = (real.get("summary") or {}).get("criteria_hops") or []
    have = bool(crit_block.get("n"))
    for ax, (keys, labels, title, ylabel) in zip(
        axes[1:],
        [
            (("fact_recall", "bridge_recall"), ("fact tokens in U", "bridge sentence in U"), "span recall", "recall"),
            (
                ("fact_grad_cosine", "global_grad_cosine"),
                ("fact-token input-embedding gradient", "all parameters"),
                "gradient cosine vs exact backprop",
                "cosine",
            ),
        ],
    ):
        if have:
            methods = list(crit_block["methods"].keys())
            x = np.arange(len(methods))
            any_plotted = False
            unmeasured_labels: list[str] = []
            for j, (key, label) in enumerate(zip(keys, labels)):
                x_valid, est = [], []
                x_err, est_err, err_lo, err_hi = [], [], [], []
                for idx_m, m in enumerate(methods):
                    ci = crit_block["methods"][m].get(key) or {}
                    e = ci.get("estimate")
                    if e is None or not math.isfinite(float(e)):
                        continue
                    ef = float(e)
                    pos_x = x[idx_m] + (j - 0.5) * width
                    x_valid.append(pos_x)
                    est.append(ef)
                    lo = ci.get("lo")
                    hi = ci.get("hi")
                    if lo is not None and hi is not None and math.isfinite(float(lo)) and math.isfinite(float(hi)):
                        x_err.append(pos_x)
                        est_err.append(ef)
                        err_lo.append(max(0.0, ef - float(lo)))
                        err_hi.append(max(0.0, float(hi) - ef))
                if not x_valid:
                    unmeasured_labels.append(label)
                    continue
                any_plotted = True
                ax.bar(x_valid, est, width, label=label)
                if x_err:
                    ax.errorbar(
                        x_err,
                        est_err,
                        yerr=[err_lo, err_hi],
                        fmt="none",
                        ecolor="black",
                        elinewidth=1.0,
                        capsize=2,
                    )
            ax.set_xticks(x)
            ax.set_xticklabels(methods, rotation=15)
            if any_plotted:
                ax.set_ylim(min(0.0, ax.get_ylim()[0]), 1.3)
                ax.legend(fontsize=8, loc="upper center", ncol=2)
                if unmeasured_labels:
                    ax.text(
                        0.02,
                        0.02,
                        "not measured: " + ", ".join(unmeasured_labels),
                        fontsize=7,
                        color="#666666",
                        transform=ax.transAxes,
                    )
            else:
                ax.text(0.5, 0.5, "not measured", ha="center", va="center", transform=ax.transAxes)
            ax.grid(axis="y", alpha=0.3)
            model_name = real["model_info"]["model"]
            ax.set_title(
                f"Real model ({model_name}): {title}\nvalid examples, hops in {crit_hops}, n={crit_block['n']}; "
                f"verdict {status}",
                fontsize=9,
            )
        else:
            reason = "no valid multi-hop examples" if real.get("ran") else "real-model test not run (--model)"
            ax.text(0.5, 0.5, f"{reason}\nverdict {status}", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(f"Real model: {title}", fontsize=9)
        ax.set_ylabel(ylabel)

    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    run_real = bool(args.tiny_debug or (args.model and not args.planted_only))
    if args.planted_only and args.skip_planted:
        raise SystemExit("--planted-only and --skip-planted together leave nothing to run.")

    planted = None if args.skip_planted else run_planted_benchmark(args)
    if planted is not None:
        print_planted(planted)

    real: dict[str, Any] = {"ran": False}
    if run_real:
        real = run_real_model(args)
        verdict: GateVerdict = real.pop("_verdict")
        print_real(real)
    else:
        verdict = GateVerdict(GATE_NAME)
        verdict.add_precondition(
            "real-model long-range test was run (--model)",
            False,
            "only the planted selection-mechanics check ran; it is circular and cannot decide this gate",
        )
    if planted is not None:
        verdict.add_note(
            "The planted-circuit check in this file is a selection-mechanics unit check on a toy model and "
            "contributes nothing to this verdict."
        )

    exit_code = verdict.exit_code if (args.model and run_real and not args.tiny_debug) else 0
    if args.always_exit_zero:
        exit_code = 0

    results = {
        "script": "eval_longrange_stress.py",
        "gate": GATE_NAME,
        "args": vars(args),
        "planted_selection_mechanics": planted,
        "real_model_longrange": real,
        "verdict": verdict.to_dict(),
        "process_exit_code": exit_code,
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / JSON_NAME
    plot_path = out_dir / PLOT_NAME
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_safe(results), f, indent=2, allow_nan=False)
    save_plot(json_safe(results), plot_path)

    print("\n" + verdict.format())
    if args.tiny_debug:
        print(
            "\nNOTE: --tiny-debug is a plumbing smoke test on a randomly initialised model. The verdict above "
            "is not a gate result; the process exits 0 regardless."
        )
    elif not run_real:
        print("\nNOTE: no real model was tested (--model not given); Gate B has NOT been evaluated. Exiting 0.")
    print(f"\nSaved JSON -> {json_path}")
    print(f"Saved Plot -> {plot_path}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
