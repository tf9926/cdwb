#!/usr/bin/env python3
"""Modal GPU runner for CDWB CUDA/Triton parity, benchmarks, and evaluation runs.

Usage (after authenticating once via `modal setup` or `modal token set`):
    modal run scripts/run_modal.py --stage stage-a-parity
    modal run scripts/run_modal.py --stage stage-a-scaling --model Qwen/Qwen3-8B --seq-lens 16384,32768,65536 --rhos 0.10,0.20 --full-ft
    modal run scripts/run_modal.py --stage stage-b-traj-parallel --model Qwen/Qwen3-8B --length-bucket 32k --dataset swe-smith --max-train 96 --max-eval 32 --epochs 2 --run-eval --run-code-exec
    modal run scripts/run_modal.py --stage triton --gpu h100
    modal run scripts/run_modal.py --stage bench --gpu h100 --model Qwen/Qwen3-8B --seq-len 16384 --rho 0.20
    modal run scripts/run_modal.py --stage sweep --gpu h100 --model Qwen/Qwen3-8B
    modal run scripts/run_modal.py --stage swebench-sft-parallel --gpu h100 --model Qwen/Qwen3-8B --seq-len 12288 --rho 0.20 --num-steps 240 --ppo-epochs 2 --eval-size 100
    modal run scripts/run_modal.py --stage swebench --gpu a100 --model Qwen/Qwen3-4B --context-len 8192 --rho 0.20
    modal run scripts/run_modal.py --stage longrange --gpu a100 --model Qwen/Qwen3-4B
"""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent
REMOTE_REPO = "/root/cdwb"
REMOTE_HF_CACHE = "/root/.cache/huggingface"
REMOTE_OUTPUTS = "/root/cdwb/outputs"

app = modal.App("cdwb-gpu")

hf_cache_vol = modal.Volume.from_name("cdwb-hf-cache", create_if_missing=True)
outputs_vol = modal.Volume.from_name("cdwb-outputs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.15.0",
        "transformers==5.24.1",
        "datasets>=2.19.0",
        "accelerate>=0.34.0",
        "huggingface_hub>=0.26.0",
        "numpy>=1.26.0",
        "matplotlib>=3.8.0",
        "pytest>=8.0.0",
    )
    .env(
        {
            "HF_HOME": REMOTE_HF_CACHE,
            "MPLCONFIGDIR": "/tmp/mpl",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir(
        REPO_ROOT,
        remote_path=REMOTE_REPO,
        ignore=[
            ".git",
            ".venv",
            "__pycache__",
            ".pytest_cache",
            "outputs",
            "*.pyc",
            ".DS_Store",
        ],
    )
)


def _run_cmd(cmd: list[str], cwd: str = REMOTE_REPO) -> int:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=cwd, check=False)
    return int(proc.returncode)


def _collect_artifacts(root: Path, rel_paths: list[str], min_mtime: float) -> dict[str, bytes]:
    """Collect only files written during this invocation (mtime >= min_mtime)."""
    collected: dict[str, bytes] = {}
    for rel in rel_paths:
        p = root / rel
        if p.is_file() and p.stat().st_mtime >= min_mtime:
            collected[rel] = p.read_bytes()
    return collected


def _prepare_math_train_jsonl(out_root: Path, *, levels: tuple[int, ...] | None = (3, 4, 5), seed: int = 42) -> Path:
    """Export Hendrycks MATH train split (disjoint from HuggingFaceH4/MATH-500) to JSONL."""
    import json
    import random
    from datasets import load_dataset

    sys.path.insert(0, REMOTE_REPO)
    from cdwb.rollouts import extract_gold_answer, load_math500

    tag = "math_train_l" + "".join(str(x) for x in levels) if levels else "math_train_all"
    dst = out_root / "datasets" / f"{tag}.jsonl"
    if dst.is_file() and dst.stat().st_size > 1024:
        print(f"[modal] reusing cached MATH train JSONL -> {dst}", flush=True)
        return dst

    dst.parent.mkdir(parents=True, exist_ok=True)
    math500 = load_math500(split="test")
    eval_questions = {" ".join(t.question.split()) for t in math500}

    subjects = (
        "algebra",
        "counting_and_probability",
        "geometry",
        "intermediate_algebra",
        "number_theory",
        "prealgebra",
        "precalculus",
    )

    raw_rows: list[tuple[str, dict[str, Any]]] = []
    # Try unified DigitalLearningGmbH/MATH-lighteval first, then per-subject mirrors.
    loaded = False
    for repo in ("DigitalLearningGmbH/MATH-lighteval", "qwedsacf/competition_math"):
        try:
            ds = load_dataset(repo, "default", split="train")
            for idx, row in enumerate(ds):
                raw_rows.append((f"math-train-{idx}", dict(row)))
            print(f"[modal] loaded {len(raw_rows)} MATH train rows from {repo}", flush=True)
            loaded = True
            break
        except Exception as exc:
            print(f"[modal] could not load unified {repo}: {exc}", flush=True)

    if not loaded:
        for repo in ("EleutherAI/hendrycks_math", "DigitalLearningGmbH/MATH-lighteval"):
            try:
                tmp_rows: list[tuple[str, dict[str, Any]]] = []
                for subj in subjects:
                    ds = load_dataset(repo, subj, split="train")
                    for idx, row in enumerate(ds):
                        tmp_rows.append((f"math-{subj}-train-{idx}", dict(row)))
                raw_rows = tmp_rows
                print(f"[modal] loaded {len(raw_rows)} MATH train rows across 7 subjects from {repo}", flush=True)
                loaded = True
                break
            except Exception as exc:
                print(f"[modal] could not load per-subject {repo}: {exc}", flush=True)

    if not loaded or not raw_rows:
        raise RuntimeError("Failed to load MATH train dataset from HuggingFace Hub.")

    level_set = {f"Level {lvl}" for lvl in levels} if levels else None
    seen_q: set[str] = set()
    records: list[dict[str, Any]] = []
    skipped_eval = 0
    for tid, row in raw_rows:
        if level_set is not None:
            lvl = str(row.get("level", "")).strip()
            if lvl not in level_set:
                continue
        problem = str(row.get("problem", row.get("question", ""))).strip()
        if not problem:
            continue
        norm_q = " ".join(problem.split())
        if norm_q in eval_questions:
            skipped_eval += 1
            continue
        if norm_q in seen_q:
            continue
        seen_q.add(norm_q)
        raw_ans = row.get("answer")
        if raw_ans is None or not str(raw_ans).strip():
            raw_ans = row.get("solution", "")
        gold = extract_gold_answer(str(raw_ans))
        if not gold:
            continue
        records.append(
            {
                "task_id": tid,
                "question": problem,
                "answer": gold,
                "level": str(row.get("level", "")).strip(),
                "type": str(row.get("type", "")).strip(),
            }
        )

    random.Random(seed).shuffle(records)
    with open(dst, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(
        f"[modal] wrote {len(records)} MATH train tasks to {dst} "
        f"(excluded {skipped_eval} MATH-500 overlaps)",
        flush=True,
    )
    return dst


def _normalize_thinking(val: str, target_script: str) -> str:
    v = val.lower().strip()
    if v == "default":
        return "default"
    is_on = v in ("true", "on", "1", "yes")
    is_off = v in ("false", "off", "0", "no")
    if not (is_on or is_off):
        raise ValueError(f"Invalid enable_thinking={val!r}")
    if target_script == "fidelity":
        return "true" if is_on else "false"
    return "on" if is_on else "off"


def _execute_stage(
    stage: str,
    gpu_tag: str,
    model: str,
    seq_len: int,
    rho: float,
    context_len: int,
    num_rollouts: int,
    num_steps: int,
    iters: int,
    measure_selection: bool,
    model_kind: str,
    enable_thinking: str,
    max_new_tokens: int,
    dataset: str,
    group_size: int,
    eval_size: int,
    ppo_epochs: int,
    seq_lens: str,
    rhos: str,
    eval_batch_size: int,
    groups_per_step: int,
    top_frac: float,
    packed_kernels: bool,
    allow_short_regime: bool,
    measure_scoring_fusion: bool,
    modes: str,
    fast_decode: bool,
    seed: int = 42,
    data_seed: int = 42,
) -> dict[str, Any]:
    os.chdir(REMOTE_REPO)
    install_rc = _run_cmd(
        [sys.executable, "-m", "pip", "install", "--no-deps", "--no-build-isolation", "-e", "."]
    )
    if install_rc != 0:
        return {"returncode": install_rc, "stage": stage, "artifacts": {}}

    out_root = Path(REMOTE_OUTPUTS)
    out_root.mkdir(parents=True, exist_ok=True)
    run_start = datetime.now(timezone.utc).timestamp() - 1.0

    rc = 0
    artifact_rels: list[str] = []

    if stage in ("triton", "stage1"):
        rc = _run_cmd([sys.executable, "scripts/preflight_gpu.py", "--require-cuda"])
        if rc != 0:
            return {"returncode": rc, "stage": stage, "artifacts": {}}
        # Run full kernel suite AND explicitly enforce that Triton parity tests execute (0 skipped).
        rc = _run_cmd([sys.executable, "-m", "pytest", "tests/test_kernels_and_packed_ops.py", "-v"])
        if rc != 0:
            return {"returncode": rc, "stage": stage, "artifacts": {}}
        verify_triton = (
            "import pytest, sys; "
            "from cdwb.kernels import TRITON_AVAILABLE; import torch; "
            "assert TRITON_AVAILABLE and torch.cuda.is_available(), 'Triton/CUDA unavailable'; "
            "rc = pytest.main(['tests/test_kernels_and_packed_ops.py', '-k', 'triton', '-v']); "
            "sys.exit(rc)"
        )
        rc = _run_cmd([sys.executable, "-c", verify_triton])
        if rc != 0:
            return {"returncode": rc, "stage": stage, "artifacts": {}}

    if stage in ("bench", "stage1"):
        suffix = "_nested_fusion" if (measure_scoring_fusion or modes) else ""
        bench_rel = f"bench_{gpu_tag}_{model.replace('/', '_')}_{seq_len}_rho{rho:g}{suffix}.json"
        target = out_root / bench_rel
        if target.exists():
            target.unlink()
        cmd = [
            sys.executable,
            "scripts/benchmark_kernels.py",
            "--model",
            model,
            "--device",
            "cuda",
            "--dtype",
            "bf16",
            "--seq-len",
            str(seq_len),
            "--rho",
            str(rho),
            "--iters",
            str(iters),
            "--output-json",
            str(target),
        ]
        if modes:
            cmd.extend(["--modes", modes])
        if measure_selection:
            cmd.append("--measure-selection")
        if measure_scoring_fusion:
            cmd.append("--measure-scoring-fusion")
        rc = _run_cmd(cmd)
        artifact_rels.append(bench_rel)

    elif stage == "longrange":
        sub = f"longrange_{gpu_tag}_{model.replace('/', '_')}_{context_len}"
        for fname in ("longrange_stress.json", "longrange_stress.png"):
            p = out_root / sub / fname
            if p.exists():
                p.unlink()
        rc = _run_cmd(
            [
                sys.executable,
                "scripts/eval_longrange_stress.py",
                "--model",
                model,
                "--context-len",
                str(context_len),
                "--target-ratio",
                str(rho),
                "--grad-checkpointing",
                "--output-dir",
                str(out_root / sub),
            ]
        )
        artifact_rels.extend([f"{sub}/longrange_stress.json", f"{sub}/longrange_stress.png"])

    elif stage == "agentic":
        sub = f"agentic_{gpu_tag}_{model.replace('/', '_')}_{context_len}"
        for fname in ("agentic_coding_results.json", "agentic_coding_vs_tokendrop.png"):
            p = out_root / sub / fname
            if p.exists():
                p.unlink()
        rc = _run_cmd(
            [
                sys.executable,
                "scripts/eval_agentic_coding.py",
                "--model",
                model,
                "--context-len",
                str(context_len),
                "--num-examples",
                "32",
                "--target-valid",
                "24",
                "--target-ratio",
                str(rho),
                "--grad-checkpointing",
                "--output-dir",
                str(out_root / sub),
            ]
        )
        artifact_rels.extend([f"{sub}/agentic_coding_results.json", f"{sub}/agentic_coding_vs_tokendrop.png"])

    elif stage == "swebench":
        sub = f"swebench_{gpu_tag}_{model.replace('/', '_')}_{context_len}"
        for fname in ("swebench_real_results.json", "swebench_real_vs_tokendrop.png"):
            p = out_root / sub / fname
            if p.exists():
                p.unlink()
        rc = _run_cmd(
            [
                sys.executable,
                "scripts/eval_swebench_real.py",
                "--model",
                model,
                "--context-len",
                str(context_len),
                "--num-examples",
                "24",
                "--target-ratio",
                str(rho),
                "--grad-checkpointing",
                "--output-dir",
                str(out_root / sub),
            ]
        )
        artifact_rels.extend([f"{sub}/swebench_real_results.json", f"{sub}/swebench_real_vs_tokendrop.png"])

    elif stage in ("swebench-sft-pre-eval", "swebench-sft-arm", "swebench-rft-pre-eval", "swebench-rft-arm"):
        outputs_vol.reload()
        seed_suffix = "" if (int(seed) == 42 and int(data_seed) == 42) else f"_seed{int(seed)}"
        base_sub = f"swebench_rft_{gpu_tag}_{model.replace('/', '_')}_{seq_len}_rho{rho:g}{seed_suffix}"
        rft_cmd = [
            sys.executable,
            "scripts/train_swebench_rft.py",
            "--model",
            model,
            "--max-seq-len",
            str(seq_len),
            "--target-ratio",
            str(rho),
            "--num-train",
            str(num_steps),
            "--num-eval",
            str(eval_size),
            "--epochs",
            str(ppo_epochs),
            "--seed",
            str(int(seed)),
            "--data-seed",
            str(int(data_seed)),
            "--kv-storage",
            "resident_fp8",
            "--log-every",
            "10",
            "--output-dir",
            str(out_root / base_sub),
        ]
        if stage in ("swebench-sft-pre-eval", "swebench-rft-pre-eval"):
            pre_path = out_root / base_sub / "pre_eval.json"
            if pre_path.exists():
                pre_path.unlink()
            rft_cmd.append("--pre-eval-only")
            rc = _run_cmd(rft_cmd)
            artifact_rels.append(f"{base_sub}/pre_eval.json")
        else:
            arm_name = modes.strip()
            if not arm_name or "," in arm_name:
                raise ValueError(f"{stage} requires a single arm in --modes; got {modes!r}")
            arm_path = out_root / base_sub / f"swebench_rft_arm_{arm_name}.json"
            if arm_path.exists():
                arm_path.unlink()
            rft_cmd.extend(
                [
                    "--arm",
                    arm_name,
                    "--pre-eval-json",
                    str(out_root / base_sub / "pre_eval.json"),
                ]
            )
            rc = _run_cmd(rft_cmd)
            artifact_rels.append(f"{base_sub}/swebench_rft_arm_{arm_name}.json")

    elif stage == "ablations":
        ds_norm = dataset.lower().strip()
        think_tag = _normalize_thinking(enable_thinking, "fidelity")
        fid_sub = f"fidelity_{gpu_tag}_{model.replace('/', '_')}_{ds_norm}_think-{think_tag}"
        sub = f"ablations_{gpu_tag}_{model.replace('/', '_')}_{ds_norm}_think-{think_tag}"
        for fname in ("ablation_report.json", "cdwb_ablations_pareto.png", "ablation_summary.md"):
            p = out_root / sub / fname
            if p.exists():
                p.unlink()
        rc = _run_cmd(
            [
                sys.executable,
                "scripts/analyze_cdwb_ablations.py",
                "--fidelity-json",
                str(out_root / fid_sub / "grad_fidelity_results.json"),
                "--rollouts-jsonl",
                str(out_root / fid_sub / "rollouts.jsonl"),
                "--model",
                model,
                "--device",
                "cuda",
                "--dtype",
                "bf16",
                "--max-rollouts",
                str(num_rollouts),
                "--rho",
                str(rho),
                "--eval-grad-cosine",
                "--output-dir",
                str(out_root / sub),
            ]
        )
        artifact_rels.extend(
            [
                f"{sub}/ablation_report.json",
                f"{sub}/cdwb_ablations_pareto.png",
                f"{sub}/ablation_summary.md",
            ]
        )

    elif stage == "sweep":
        sub = f"sweep_{gpu_tag}_{model.replace('/', '_')}"
        for fname in ("scaling_sweep.json", "scaling_sweep.png"):
            p = out_root / sub / fname
            if p.exists():
                p.unlink()
        rc = _run_cmd(
            [
                sys.executable,
                "scripts/sweep_scaling.py",
                "--model",
                model,
                "--device",
                "cuda",
                "--dtype",
                "bf16",
                "--seq-lens",
                seq_lens,
                "--rhos",
                rhos,
                "--iters",
                str(iters),
                "--output-dir",
                str(out_root / sub),
            ]
        )
        artifact_rels.extend([f"{sub}/scaling_sweep.json", f"{sub}/scaling_sweep.png"])

    elif stage == "fidelity":
        ds_norm = dataset.lower().strip()
        think_tag = _normalize_thinking(enable_thinking, "fidelity")
        sub = f"fidelity_{gpu_tag}_{model.replace('/', '_')}_{ds_norm}_think-{think_tag}"
        for fname in ("grad_fidelity_results.json", "grad_fidelity_plot.png"):
            p = out_root / sub / fname
            if p.exists():
                p.unlink()
        ds_args: list[str]
        if ds_norm in ("math", "math_l345", "math_l34", "math_l3", "math_l45"):
            lvl_map = {
                "math": None,
                "math_l345": (3, 4, 5),
                "math_l34": (3, 4),
                "math_l3": (3,),
                "math_l45": (4, 5),
            }
            math_jsonl = _prepare_math_train_jsonl(out_root, levels=lvl_map[ds_norm])
            ds_args = ["--dataset", "jsonl", "--tasks-jsonl", str(math_jsonl)]
        elif ds_norm == "gsm8k":
            ds_args = ["--dataset", "gsm8k"]
        else:
            raise ValueError(f"Unsupported dataset={dataset!r}; use gsm8k, math, math_l345, math_l34, math_l3, or math_l45")
        rc = _run_cmd(
            [
                sys.executable,
                "scripts/eval_grad_fidelity.py",
                "--model",
                model,
                "--model-kind",
                model_kind,
                "--enable-thinking",
                think_tag,
                *ds_args,
                "--group-size",
                str(group_size),
                "--num-rollouts",
                str(num_rollouts),
                "--seq-len",
                str(seq_len),
                "--max-new-tokens",
                str(max_new_tokens),
                "--ratios",
                "0.10,0.20,0.30",
                "--window-size",
                "32",
                "--num-hops",
                "2",
                "--grad-checkpointing",
                "auto",
                "--resume-if-exists",
                "--output-dir",
                str(out_root / sub),
            ]
        )
        artifact_rels.extend(
            [
                f"{sub}/grad_fidelity_results.json",
                f"{sub}/grad_fidelity_plot.png",
                f"{sub}/rollouts.jsonl",
            ]
        )

    elif stage in ("pilot", "pilot-pre-eval", "pilot-arm"):
        outputs_vol.reload()
        ds_norm = dataset.lower().strip()
        think_tag = _normalize_thinking(enable_thinking, "pilot")
        base_sub = f"pilot_{gpu_tag}_{model.replace('/', '_')}_{ds_norm}_think-{think_tag}_{num_steps}x{groups_per_step}_k{ppo_epochs}"
        ds_args = []
        if ds_norm in ("math", "math_l345", "math_l34", "math_l3", "math_l45"):
            lvl_map = {
                "math": None,
                "math_l345": (3, 4, 5),
                "math_l34": (3, 4),
                "math_l3": (3,),
                "math_l45": (4, 5),
            }
            math_jsonl = _prepare_math_train_jsonl(out_root, levels=lvl_map[ds_norm])
            ds_args = [
                "--dataset",
                "jsonl",
                "--train-jsonl",
                str(math_jsonl),
                "--eval-dataset",
                "math500",
                "--eval-size",
                str(eval_size),
            ]
        elif ds_norm == "gsm8k":
            ds_args = ["--dataset", "gsm8k", "--eval-size", str(eval_size)]
        else:
            raise ValueError(f"Unsupported dataset={dataset!r}; use gsm8k, math, math_l345, math_l34, math_l3, or math_l45")

        if stage == "pilot-pre-eval":
            sub = base_sub
            pre_path = out_root / sub / "pre_eval.json"
            if pre_path.exists():
                pre_path.unlink()
        elif stage == "pilot-arm":
            arm_name = modes.strip()
            if not arm_name or "," in arm_name:
                raise ValueError(f"pilot-arm requires a single arm in --modes; got {modes!r}")
            sub = f"{base_sub}/arm_{arm_name}"
            for fname in ("grpo_pilot_results.json", "grpo_pilot_plot.png"):
                p = out_root / sub / fname
                if p.exists():
                    p.unlink()
        else:
            sub = base_sub
            for fname in ("grpo_pilot_results.json", "grpo_pilot_plot.png"):
                p = out_root / sub / fname
                if p.exists():
                    p.unlink()

        pilot_cmd = [
            sys.executable,
            "scripts/run_grpo_pilot.py",
            "--model",
            model,
            "--model-kind",
            model_kind,
            "--enable-thinking",
            think_tag,
            *ds_args,
            "--eval-batch-size",
            str(eval_batch_size),
            "--num-steps",
            str(num_steps),
            "--groups-per-step",
            str(groups_per_step),
            "--group-size",
            str(group_size),
            "--ppo-epochs",
            str(ppo_epochs),
            "--max-new-tokens",
            str(max_new_tokens),
            "--top-frac",
            str(top_frac),
            "--target-ratio",
            str(rho),
            "--window-size",
            "32",
            "--num-hops",
            "2",
            "--grad-checkpointing",
            "--output-dir",
            str(out_root / sub),
        ]
        if stage == "pilot-pre-eval":
            pilot_cmd.append("--pre-eval-only")
        elif stage == "pilot-arm":
            pilot_cmd.extend(
                [
                    "--modes",
                    modes.strip(),
                    "--pre-eval-json",
                    str(out_root / base_sub / "pre_eval.json"),
                ]
            )
        else:
            pilot_cmd.append("--exit-code-from-verdict")
            if modes:
                pilot_cmd.extend(["--modes", modes])
        if packed_kernels:
            pilot_cmd.append("--packed-kernels")
        if allow_short_regime:
            pilot_cmd.append("--allow-short-regime")
        if fast_decode:
            pilot_cmd.append("--fast-decode")
        rc = _run_cmd(pilot_cmd)
        if stage == "pilot-pre-eval":
            artifact_rels.append(f"{sub}/pre_eval.json")
        elif stage == "pilot-arm":
            artifact_rels.append(f"{sub}/grpo_pilot_results.json")
        else:
            artifact_rels.extend([f"{sub}/grpo_pilot_results.json", f"{sub}/grpo_pilot_plot.png"])

    elif stage != "triton":
        raise ValueError(
            f"Unknown stage {stage!r}; choose from triton, bench, sweep, longrange, agentic, "
            "swebench, swebench-sft-parallel, swebench-sft-pre-eval, swebench-sft-arm, "
            "ablations, fidelity, pilot, pilot-parallel"
        )

    hf_cache_vol.commit()
    outputs_vol.commit()
    # Allow verdict exit codes (0=PASS, 1=FAIL, 2=INCONCLUSIVE) to return freshly written artifacts;
    # on execution crashes (rc >= 3) or non-verdict stages with rc != 0, return no stale artifacts.
    verdict_stages = {"longrange", "agentic", "swebench", "fidelity", "pilot", "pilot-arm"}
    should_collect = (rc == 0) or (stage in verdict_stages and rc in (1, 2))
    return {
        "returncode": rc,
        "stage": stage,
        "artifacts": _collect_artifacts(out_root, artifact_rels, run_start) if should_collect else {},
    }


@app.function(
    image=image,
    gpu="H100!",
    cpu=8,
    memory=65536,
    timeout=4 * 3600,
    volumes={REMOTE_HF_CACHE: hf_cache_vol, REMOTE_OUTPUTS: outputs_vol},
)
def run_h100(
    stage: str,
    model: str,
    seq_len: int,
    rho: float,
    context_len: int,
    num_rollouts: int,
    num_steps: int,
    iters: int,
    measure_selection: bool,
    model_kind: str,
    enable_thinking: str,
    max_new_tokens: int,
    dataset: str,
    group_size: int,
    eval_size: int,
    ppo_epochs: int,
    seq_lens: str,
    rhos: str,
    eval_batch_size: int,
    groups_per_step: int,
    top_frac: float,
    packed_kernels: bool,
    allow_short_regime: bool,
    measure_scoring_fusion: bool,
    modes: str,
    fast_decode: bool,
    seed: int = 42,
    data_seed: int = 42,
) -> dict[str, Any]:
    return _execute_stage(
        stage, "h100", model, seq_len, rho, context_len, num_rollouts, num_steps, iters,
        measure_selection, model_kind, enable_thinking, max_new_tokens,
        dataset, group_size, eval_size, ppo_epochs,
        seq_lens, rhos, eval_batch_size, groups_per_step, top_frac, packed_kernels, allow_short_regime,
        measure_scoring_fusion, modes, fast_decode, seed, data_seed,
    )


@app.function(
    image=image,
    gpu="A100-80GB",
    cpu=8,
    memory=65536,
    timeout=12 * 3600,
    volumes={REMOTE_HF_CACHE: hf_cache_vol, REMOTE_OUTPUTS: outputs_vol},
)
def run_a100(
    stage: str,
    model: str,
    seq_len: int,
    rho: float,
    context_len: int,
    num_rollouts: int,
    num_steps: int,
    iters: int,
    measure_selection: bool,
    model_kind: str,
    enable_thinking: str,
    max_new_tokens: int,
    dataset: str,
    group_size: int,
    eval_size: int,
    ppo_epochs: int,
    seq_lens: str,
    rhos: str,
    eval_batch_size: int,
    groups_per_step: int,
    top_frac: float,
    packed_kernels: bool,
    allow_short_regime: bool,
    measure_scoring_fusion: bool,
    modes: str,
    fast_decode: bool,
    seed: int = 42,
    data_seed: int = 42,
) -> dict[str, Any]:
    return _execute_stage(
        stage, "a100", model, seq_len, rho, context_len, num_rollouts, num_steps, iters,
        measure_selection, model_kind, enable_thinking, max_new_tokens,
        dataset, group_size, eval_size, ppo_epochs,
        seq_lens, rhos, eval_batch_size, groups_per_step, top_frac, packed_kernels, allow_short_regime,
        measure_scoring_fusion, modes, fast_decode, seed, data_seed,
    )


@app.function(
    image=image,
    gpu="L4",
    cpu=4,
    memory=32768,
    timeout=2 * 3600,
    volumes={REMOTE_HF_CACHE: hf_cache_vol, REMOTE_OUTPUTS: outputs_vol},
)
def run_l4(
    stage: str,
    model: str,
    seq_len: int,
    rho: float,
    context_len: int,
    num_rollouts: int,
    num_steps: int,
    iters: int,
    measure_selection: bool,
    model_kind: str,
    enable_thinking: str,
    max_new_tokens: int,
    dataset: str,
    group_size: int,
    eval_size: int,
    ppo_epochs: int,
    seq_lens: str,
    rhos: str,
    eval_batch_size: int,
    groups_per_step: int,
    top_frac: float,
    packed_kernels: bool,
    allow_short_regime: bool,
    measure_scoring_fusion: bool,
    modes: str,
    fast_decode: bool,
    seed: int = 42,
    data_seed: int = 42,
) -> dict[str, Any]:
    return _execute_stage(
        stage, "l4", model, seq_len, rho, context_len, num_rollouts, num_steps, iters,
        measure_selection, model_kind, enable_thinking, max_new_tokens,
        dataset, group_size, eval_size, ppo_epochs,
        seq_lens, rhos, eval_batch_size, groups_per_step, top_frac, packed_kernels, allow_short_regime,
        measure_scoring_fusion, modes, fast_decode, seed, data_seed,
    )


# ======================================================================================
# Stage A (Pinned H100! Parity + 16K/32K/64K Scaling) & Stage B (Multi-Turn Agent Traj)
# ======================================================================================


def _resolve_bucket_max_seq_len(length_bucket: str, max_seq_len: int) -> int:
    if max_seq_len > 0:
        return int(max_seq_len)
    bucket_caps = {
        "short": 8192,
        "16k": 16384,
        "24k": 24576,
        "32k": 32768,
        "64k": 65536,
        "all": 32768,
    }
    return bucket_caps.get(str(length_bucket), 32768)


def _stage_b_run_tag(
    model: str,
    full_ft: bool,
    lora_rank: int,
    length_bucket: str,
    dataset: str,
    dataset_split: str,
    max_train: int,
    epochs: int,
    rho: float,
    seed: int,
    data_seed: int,
) -> str:
    safe_model = model.replace("/", "_")
    mode_tag = "fullft" if full_ft else f"lora_r{int(lora_rank)}"
    ds_tag = dataset.replace("/", "_") + (f"_{dataset_split}" if dataset_split else "")
    seed_tag = f"s{int(seed)}" + (f"_ds{int(data_seed)}" if int(data_seed) != int(seed) else "")
    return f"{safe_model}_{mode_tag}_{length_bucket}_{ds_tag}_n{int(max_train)}_ep{int(epochs)}_rho{rho:g}_{seed_tag}"


@app.function(
    image=image,
    gpu="H100!",
    cpu=8,
    memory=65536,
    timeout=2 * 3600,
    volumes={REMOTE_HF_CACHE: hf_cache_vol, REMOTE_OUTPUTS: outputs_vol},
)
def run_stage_a_parity() -> dict[str, Any]:
    """Run all CUDA/Triton & integration pytest suites on pinned H100!."""
    import json
    import time

    out_root = Path(REMOTE_OUTPUTS)
    sub = "stage_a_parity"
    out_dir = out_root / sub
    out_dir.mkdir(parents=True, exist_ok=True)
    run_start = time.time() - 1.0

    _run_cmd([sys.executable, "scripts/preflight_gpu.py"])
    test_files = [
        "tests/test_perf_32k.py",
        "tests/test_kernels_and_packed_ops.py",
        "tests/test_hf_patch.py",
        "tests/test_dropin_api.py",
        "tests/test_traj_data.py",
    ]
    t0 = time.perf_counter()
    rc = _run_cmd([sys.executable, "-m", "pytest", "-v", *test_files])
    wall_sec = round(time.perf_counter() - t0, 2)

    summary_path = out_dir / "stage_a_parity_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "stage": "stage-a-parity",
                "gpu": "H100!",
                "returncode": rc,
                "wall_sec": wall_sec,
                "test_files": test_files,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    outputs_vol.commit()
    return {
        "returncode": rc,
        "stage": "stage-a-parity",
        "artifacts": _collect_artifacts(out_root, [f"{sub}/stage_a_parity_summary.json"], run_start),
    }


@app.function(
    image=image,
    gpu="H100!",
    cpu=8,
    memory=131072,
    timeout=4 * 3600,
    volumes={REMOTE_HF_CACHE: hf_cache_vol, REMOTE_OUTPUTS: outputs_vol},
)
def run_stage_a_scaling(
    model: str,
    seq_lens: str,
    rhos: str,
    full_ft: bool,
    lora_rank: int,
    lora_alpha: float,
    s_pattern: str,
    top_frac: float,
    ce_chunk_size: int,
    fwd_chunk_size: int,
    include_compiled_baselines: bool,
    skip_selection: bool,
    modes: str,
    iters: int,
    seed: int,
) -> dict[str, Any]:
    """Run 16K/32K/64K Full-FT or LoRA scaling sweep vs strong dense baselines on pinned H100!."""
    import time

    out_root = Path(REMOTE_OUTPUTS)
    safe_model = model.replace("/", "_")
    mode_tag = "fullft" if full_ft else f"lora_r{int(lora_rank)}"
    sub = f"stage_a_scaling/{safe_model}_{mode_tag}_{s_pattern}"
    out_dir = out_root / sub
    out_dir.mkdir(parents=True, exist_ok=True)
    run_start = time.time() - 1.0

    _run_cmd([sys.executable, "scripts/preflight_gpu.py"])
    cmd = [
        sys.executable,
        "scripts/sweep_scaling.py",
        "--model",
        model,
        "--device",
        "cuda",
        "--dtype",
        "bf16",
        "--backend",
        "auto",
        "--train-mode",
        "full_ft" if full_ft else "lora",
        "--lora-rank",
        str(int(lora_rank)),
        "--lora-alpha",
        str(float(lora_alpha)),
        "--seq-lens",
        seq_lens,
        "--rhos",
        rhos,
        "--s-pattern",
        s_pattern,
        "--top-frac",
        str(float(top_frac)),
        "--ce-chunk-size",
        str(int(ce_chunk_size)),
        "--fwd-chunk-size",
        str(int(fwd_chunk_size)),
        "--warmup",
        "1",
        "--iters",
        str(int(iters)),
        "--seed",
        str(int(seed)),
        "--output-dir",
        str(out_dir),
    ]
    if include_compiled_baselines:
        cmd.append("--include-compiled-baselines")
    if skip_selection:
        cmd.append("--skip-selection")
    if modes.strip():
        cmd.extend(["--modes", modes.strip()])

    rc = _run_cmd(cmd)
    hf_cache_vol.commit()
    outputs_vol.commit()
    rels = [f"{sub}/scaling_sweep.json", f"{sub}/scaling_sweep.png"]
    return {
        "returncode": rc,
        "stage": "stage-a-scaling",
        "artifacts": _collect_artifacts(out_root, rels, run_start),
    }


def _build_traj_common_args(
    *,
    model: str,
    full_ft: bool,
    lora_rank: int,
    lora_alpha: float,
    dataset: str,
    dataset_split: str,
    length_bucket: str,
    max_train: int,
    max_eval: int,
    max_seq_len: int,
    epochs: int,
    seed: int,
    data_seed: int,
    rho: float,
    kv_storage: str,
    fwd_chunk_size: int,
    head_chunk: int,
    online_select: bool,
    out_dir: Path,
) -> list[str]:
    eff_max_seq = _resolve_bucket_max_seq_len(length_bucket, max_seq_len)
    cmd = [
        sys.executable,
        "scripts/train_agent_traj.py",
        "--model",
        model,
        "--dtype",
        "bf16",
        "--device",
        "cuda",
        "--full-ft" if full_ft else "--lora",
        "--lora-rank",
        str(int(lora_rank)),
        "--lora-alpha",
        str(float(lora_alpha)),
        "--dataset",
        dataset,
        "--length-bucket",
        length_bucket,
        "--num-train",
        str(int(max_train)),
        "--num-eval",
        str(int(max_eval)),
        "--max-seq-len",
        str(eff_max_seq),
        "--epochs",
        str(int(epochs)),
        "--seed",
        str(int(seed)),
        "--data-seed",
        str(int(data_seed)),
        "--target-ratio",
        str(float(rho)),
        "--kv-storage",
        kv_storage,
        "--fwd-chunk-size",
        str(int(fwd_chunk_size)),
        "--head-chunk",
        str(int(head_chunk)),
        "--output-dir",
        str(out_dir),
    ]
    if dataset_split.strip():
        cmd.extend(["--split", dataset_split.strip()])
    if online_select:
        cmd.append("--online-select")
    return cmd


@app.function(
    image=image,
    gpu="H100!",
    cpu=8,
    memory=131072,
    timeout=2 * 3600,
    volumes={REMOTE_HF_CACHE: hf_cache_vol, REMOTE_OUTPUTS: outputs_vol},
)
def run_stage_b_traj_pre_eval(
    run_tag: str,
    model: str,
    full_ft: bool,
    lora_rank: int,
    lora_alpha: float,
    dataset: str,
    dataset_split: str,
    length_bucket: str,
    max_train: int,
    max_eval: int,
    max_seq_len: int,
    epochs: int,
    seed: int,
    data_seed: int,
    rho: float,
    kv_storage: str,
    fwd_chunk_size: int,
    head_chunk: int,
    online_select: bool,
    reuse_existing_checkpoints: bool = False,
) -> dict[str, Any]:
    """Run shared Stage B pre-evaluation once and persist `pre_eval.json` on `outputs_vol`."""
    import time

    outputs_vol.reload()
    out_root = Path(REMOTE_OUTPUTS)
    sub = f"stage_b_traj/{run_tag}"
    out_dir = out_root / sub
    out_dir.mkdir(parents=True, exist_ok=True)
    run_start = time.time() - 1.0

    pre_eval_path = out_dir / "pre_eval.json"
    if reuse_existing_checkpoints and pre_eval_path.is_file():
        print(f"[modal] reusing existing pre_eval.json -> {pre_eval_path}", flush=True)
        return {
            "returncode": 0,
            "stage": "stage-b-traj-pre-eval",
            "pre_eval_remote_path": str(pre_eval_path),
            "artifacts": _collect_artifacts(out_root, [f"{sub}/pre_eval.json"], 0.0),
        }

    _run_cmd([sys.executable, "scripts/preflight_gpu.py"])
    cmd = _build_traj_common_args(
        model=model,
        full_ft=full_ft,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        dataset=dataset,
        dataset_split=dataset_split,
        length_bucket=length_bucket,
        max_train=max_train,
        max_eval=max_eval,
        max_seq_len=max_seq_len,
        epochs=epochs,
        seed=seed,
        data_seed=data_seed,
        rho=rho,
        kv_storage=kv_storage,
        fwd_chunk_size=fwd_chunk_size,
        head_chunk=head_chunk,
        online_select=online_select,
        out_dir=out_dir,
    )
    cmd.append("--pre-eval-only")
    rc = _run_cmd(cmd)
    hf_cache_vol.commit()
    outputs_vol.commit()
    return {
        "returncode": rc,
        "stage": "stage-b-traj-pre-eval",
        "pre_eval_remote_path": str(out_dir / "pre_eval.json"),
        "artifacts": _collect_artifacts(out_root, [f"{sub}/pre_eval.json"], run_start) if rc == 0 else {},
    }


@app.function(
    image=image,
    gpu="H100!",
    cpu=8,
    memory=131072,
    timeout=6 * 3600,
    volumes={REMOTE_HF_CACHE: hf_cache_vol, REMOTE_OUTPUTS: outputs_vol},
)
def run_stage_b_traj_arm(spec: dict[str, Any]) -> dict[str, Any]:
    """Train one Stage B arm on pinned H100!, save checkpoint to `outputs_vol`, and optionally
    run `scripts/eval_agent_traj.py` inside the same container.
    """
    import time

    hf_cache_vol.reload()
    outputs_vol.reload()
    out_root = Path(REMOTE_OUTPUTS)
    run_tag = str(spec["run_tag"])
    arm = str(spec["arm"])
    full_ft = bool(spec["full_ft"])
    sub = f"stage_b_traj/{run_tag}"
    out_dir = out_root / sub
    out_dir.mkdir(parents=True, exist_ok=True)
    run_start = time.time() - 1.0

    _run_cmd([sys.executable, "scripts/preflight_gpu.py"])
    reuse_existing = bool(spec.get("reuse_existing_checkpoints", False))
    train_mode_tag = "full-ft" if full_ft else "lora"
    ckpt_path = out_dir / f"checkpoint_{train_mode_tag}_{arm}.pt"
    arm_json_path = out_dir / f"agent_traj_arm_{arm}.json"

    reused_train = False
    if reuse_existing and arm_json_path.is_file() and ckpt_path.is_file():
        print(
            f"[modal] reuse-existing-checkpoints: skipping training for arm={arm} "
            f"(found {arm_json_path.name} + {ckpt_path.name})",
            flush=True,
        )
        train_rc = 0
        reused_train = True
    else:
        train_cmd = _build_traj_common_args(
            model=str(spec["model"]),
            full_ft=full_ft,
            lora_rank=int(spec["lora_rank"]),
            lora_alpha=float(spec["lora_alpha"]),
            dataset=str(spec["dataset"]),
            dataset_split=str(spec["dataset_split"]),
            length_bucket=str(spec["length_bucket"]),
            max_train=int(spec["max_train"]),
            max_eval=int(spec["max_eval"]),
            max_seq_len=int(spec["max_seq_len"]),
            epochs=int(spec["epochs"]),
            seed=int(spec["seed"]),
            data_seed=int(spec["data_seed"]),
            rho=float(spec["rho"]),
            kv_storage=str(spec["kv_storage"]),
            fwd_chunk_size=int(spec["fwd_chunk_size"]),
            head_chunk=int(spec["head_chunk"]),
            online_select=bool(spec["online_select"]),
            out_dir=out_dir,
        )
        train_cmd.extend(["--arm", arm, "--save-checkpoint"])
        pre_eval_remote = str(spec.get("pre_eval_remote_path") or "")
        if pre_eval_remote and Path(pre_eval_remote).is_file():
            train_cmd.extend(["--pre-eval-json", pre_eval_remote])

        train_rc = _run_cmd(train_cmd)

    eval_rc = 0
    eval_rel = f"{sub}/agent_traj_eval_{arm}.json"
    ran_eval = False
    if train_rc == 0 and bool(spec.get("run_eval", True)) and ckpt_path.is_file():
        eval_json = out_dir / f"agent_traj_eval_{arm}.json"
        eval_cmd = [
            sys.executable,
            "scripts/eval_agent_traj.py",
            "--checkpoint",
            str(ckpt_path),
            "--arm",
            arm,
            "--dtype",
            "bf16",
            "--device",
            "cuda",
            "--head-chunk",
            str(int(spec["head_chunk"])),
            "--max-gen-examples",
            str(int(spec.get("eval_max_gen_examples", 16))),
            "--max-new-tokens",
            str(int(spec.get("eval_max_new_tokens", 128))),
            "--output-json",
            str(eval_json),
        ]
        if not bool(spec.get("run_code_exec", True)):
            eval_cmd.append("--skip-code-exec")
        eval_rc = _run_cmd(eval_cmd)
        ran_eval = True

    hf_cache_vol.commit()
    outputs_vol.commit()
    artifacts = _collect_artifacts(
        out_root, [f"{sub}/agent_traj_arm_{arm}.json"], 0.0 if reused_train else run_start
    )
    if ran_eval and eval_rc == 0:
        artifacts.update(_collect_artifacts(out_root, [eval_rel], run_start))
    rc = train_rc if train_rc != 0 else eval_rc
    return {
        "returncode": rc,
        "train_returncode": train_rc,
        "eval_returncode": eval_rc,
        "reused_checkpoint": reused_train,
        "arm": arm,
        "stage": "stage-b-traj-arm",
        "artifacts": artifacts,
    }


@app.local_entrypoint()
def main(
    stage: str = "bench",
    gpu: str = "h100",
    model: str = "Qwen/Qwen3-8B",
    seq_len: int = 16384,
    rho: float = 0.20,
    context_len: int = 8192,
    num_rollouts: int = 120,
    num_steps: int = 150,
    iters: int = 5,
    measure_selection: bool = False,
    model_kind: str = "chat",
    enable_thinking: str = "default",
    max_new_tokens: int = 3072,
    dataset: str = "",
    group_size: int = 6,
    eval_size: int = 200,
    ppo_epochs: int = 1,
    seq_lens: str = "",
    rhos: str = "",
    eval_batch_size: int = 32,
    groups_per_step: int = 2,
    top_frac: float = -1.0,
    packed_kernels: bool = False,
    allow_short_regime: bool = False,
    measure_scoring_fusion: bool = False,
    modes: str = "",
    fast_decode: bool = False,
    seed: int = 42,
    seeds: str = "",
    data_seed: int = -1,
    # Stage A scaling & Stage B multi-turn trajectory options
    full_ft: bool = False,
    lora_rank: int = 32,
    lora_alpha: float = 64.0,
    s_pattern: str = "multiturn",
    ce_chunk_size: int = 1024,
    fwd_chunk_size: int = 8192,
    head_chunk: int = 256,
    include_compiled_baselines: bool = True,
    skip_selection: bool = False,
    length_bucket: str = "32k",
    dataset_split: str = "",
    max_train: int = 96,
    max_eval: int = 32,
    max_seq_len: int = 0,
    epochs: int = 2,
    arms: str = "",
    kv_storage: str = "resident_fp8",
    online_select: bool = False,
    run_eval: bool = True,
    eval_max_gen_examples: int = 16,
    eval_max_new_tokens: int = 128,
    run_code_exec: bool = True,
    reuse_existing_checkpoints: bool = False,
) -> None:
    def _save_artifacts_to(res_obj: dict[str, Any], base_dir: Path) -> list[Path]:
        saved: list[Path] = []
        for rel, raw in res_obj.get("artifacts", {}).items():
            dst = base_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(raw)
            print(f"[modal] saved artifact -> {dst}", flush=True)
            saved.append(dst)
        return saved

    # ---- Stage A: Pinned H100! Parity Suite ------------------------------------------
    if stage == "stage-a-parity":
        print("[modal] stage-a-parity: running CUDA/Triton & integration pytest suite on H100!...", flush=True)
        res = run_stage_a_parity.remote()
        _save_artifacts_to(res, REPO_ROOT / "outputs")
        rc = int(res.get("returncode", 1))
        print(f"[modal] stage=stage-a-parity finished with returncode={rc}", flush=True)
        if rc != 0:
            raise SystemExit(rc)
        return

    # ---- Stage A: Pinned H100! 16K/32K/64K Scaling Sweep -----------------------------
    if stage == "stage-a-scaling":
        eff_seq_lens = seq_lens.strip() or "16384,32768,65536"
        eff_rhos = rhos.strip() or "0.10,0.20"
        eff_top_frac = 0.08 if top_frac < 0.0 else float(top_frac)
        print(
            f"[modal] stage-a-scaling on H100!: model={model} mode={'full_ft' if full_ft else f'lora(r={lora_rank})'} "
            f"seq_lens={eff_seq_lens} rhos={eff_rhos} s_pattern={s_pattern} top_frac={eff_top_frac} "
            f"compiled_baselines={include_compiled_baselines}",
            flush=True,
        )
        res = run_stage_a_scaling.remote(
            model=model,
            seq_lens=eff_seq_lens,
            rhos=eff_rhos,
            full_ft=full_ft,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            s_pattern=s_pattern,
            top_frac=eff_top_frac,
            ce_chunk_size=ce_chunk_size,
            fwd_chunk_size=fwd_chunk_size,
            include_compiled_baselines=include_compiled_baselines,
            skip_selection=skip_selection,
            modes=modes,
            iters=iters,
            seed=seed,
        )
        _save_artifacts_to(res, REPO_ROOT / "outputs")
        rc = int(res.get("returncode", 1))
        print(f"[modal] stage=stage-a-scaling finished with returncode={rc}", flush=True)
        if rc != 0:
            raise SystemExit(rc)
        return

    # ---- Stage B: Pinned H100! Multi-Turn Agent Trajectory SFT + Eval ----------------
    if stage in ("stage-b-traj", "stage-b-traj-parallel"):
        eff_data_seed = int(seed) if int(data_seed) < 0 else int(data_seed)
        eff_dataset = dataset.strip() or "swe-smith"
        default_arms = "dense_full_ckpt,dense_compiled_fused,cdwb_nested_cached_u_ckpt,prefix_stopgrad_u_ckpt,tokendrop_global_u_ckpt"
        arm_str = arms.strip() or modes.strip() or default_arms
        arm_list = [a.strip() for a in arm_str.split(",") if a.strip()]
        if not arm_list:
            raise ValueError("No arms specified for stage-b-traj.")

        run_tag = _stage_b_run_tag(
            model=model,
            full_ft=full_ft,
            lora_rank=lora_rank,
            length_bucket=length_bucket,
            dataset=eff_dataset,
            dataset_split=dataset_split,
            max_train=max_train,
            epochs=epochs,
            rho=rho,
            seed=seed,
            data_seed=eff_data_seed,
        )
        out_base = REPO_ROOT / "outputs"
        print(
            f"[modal] {stage} on H100! (tag={run_tag}): model={model} mode={'full-ft' if full_ft else f'lora(r={lora_rank})'} "
            f"bucket={length_bucket} dataset={eff_dataset} n_train={max_train} n_eval={max_eval} "
            f"epochs={epochs} arms={arm_list} run_eval={run_eval}",
            flush=True,
        )

        # Step 1: shared pre-eval when running multiple arms (or always for consistent initial_signature)
        pre_res = run_stage_b_traj_pre_eval.remote(
            run_tag=run_tag,
            model=model,
            full_ft=full_ft,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            dataset=eff_dataset,
            dataset_split=dataset_split,
            length_bucket=length_bucket,
            max_train=max_train,
            max_eval=max_eval,
            max_seq_len=max_seq_len,
            epochs=epochs,
            seed=seed,
            data_seed=eff_data_seed,
            rho=rho,
            kv_storage=kv_storage,
            fwd_chunk_size=fwd_chunk_size,
            head_chunk=head_chunk,
            online_select=online_select,
            reuse_existing_checkpoints=reuse_existing_checkpoints,
        )
        _save_artifacts_to(pre_res, out_base)
        pre_rc = int(pre_res.get("returncode", 1))
        if pre_rc != 0:
            raise SystemExit(pre_rc)
        pre_eval_remote_path = str(pre_res.get("pre_eval_remote_path") or "")

        specs = [
            {
                "run_tag": run_tag,
                "arm": arm,
                "model": model,
                "full_ft": full_ft,
                "lora_rank": lora_rank,
                "lora_alpha": lora_alpha,
                "dataset": eff_dataset,
                "dataset_split": dataset_split,
                "length_bucket": length_bucket,
                "max_train": max_train,
                "max_eval": max_eval,
                "max_seq_len": max_seq_len,
                "epochs": epochs,
                "seed": seed,
                "data_seed": eff_data_seed,
                "rho": rho,
                "kv_storage": kv_storage,
                "fwd_chunk_size": fwd_chunk_size,
                "head_chunk": head_chunk,
                "online_select": online_select,
                "pre_eval_remote_path": pre_eval_remote_path,
                "run_eval": run_eval,
                "eval_max_gen_examples": eval_max_gen_examples,
                "eval_max_new_tokens": eval_max_new_tokens,
                "run_code_exec": run_code_exec,
                "reuse_existing_checkpoints": reuse_existing_checkpoints,
            }
            for arm in arm_list
        ]

        if stage == "stage-b-traj-parallel" and len(specs) > 1:
            print(f"[modal] fanning out {len(specs)} parallel H100! containers via .map()...", flush=True)
            arm_results = list(run_stage_b_traj_arm.map(specs))
        else:
            arm_results = [run_stage_b_traj_arm.remote(sp) for sp in specs]

        eval_json_paths: list[Path] = []
        failed_arms: list[tuple[str, int]] = []
        for arm_res in arm_results:
            saved = _save_artifacts_to(arm_res, out_base)
            arm_name = str(arm_res.get("arm", "unknown"))
            arm_rc = int(arm_res.get("returncode", 1))
            print(
                f"[modal] stage-b-traj arm={arm_name} finished (rc={arm_rc}, "
                f"train_rc={arm_res.get('train_returncode')}, eval_rc={arm_res.get('eval_returncode')})",
                flush=True,
            )
            if arm_rc != 0:
                failed_arms.append((arm_name, arm_rc))
            for p in saved:
                if p.name.startswith("agent_traj_eval_") and p.suffix == ".json":
                    eval_json_paths.append(p)

        if len(eval_json_paths) >= 2:
            cmp_out = eval_json_paths[0].parent / "paired_comparison.json"
            cmp_cmd = [
                sys.executable,
                str(REPO_ROOT / "scripts" / "eval_agent_traj.py"),
                "--compare-jsons",
                ",".join(str(p) for p in eval_json_paths),
                "--output-json",
                str(cmp_out),
            ]
            cmp_rc = subprocess.run(cmp_cmd, cwd=str(REPO_ROOT), check=False).returncode
            if cmp_rc == 0:
                print(f"[modal] saved paired comparison -> {cmp_out}", flush=True)

        if failed_arms:
            print(f"[modal] {stage} had failed arms: {failed_arms}", flush=True)
            raise SystemExit(failed_arms[0][1])
        return

    # ---- Legacy stages (preserved 100% backward-compatible) --------------------------
    if int(data_seed) < 0:
        data_seed = int(seed)
    if not dataset.strip():
        dataset = "math_l345"
    if not seq_lens.strip():
        seq_lens = "4096,8192,16384,32768"
    if not rhos.strip():
        rhos = "0.10,0.20,0.30"
    if top_frac < 0.0:
        top_frac = 0.05

    gpu_norm = gpu.lower().strip()
    if gpu_norm == "h100":
        fn = run_h100
        gpu_tag = "h100"
    elif gpu_norm in ("a100", "a100-80gb"):
        fn = run_a100
        gpu_tag = "a100"
    elif gpu_norm == "l4":
        fn = run_l4
        gpu_tag = "l4"
    else:
        raise ValueError(f"Unsupported gpu={gpu!r}; use 'h100', 'a100', or 'l4'.")

    local_out = REPO_ROOT / "outputs" / "modal"

    def _save_artifacts(res_obj: dict[str, Any]) -> list[Path]:
        return _save_artifacts_to(res_obj, local_out)

    if stage == "swebench-sft-arms-multiseed":
        arm_list = [m.strip() for m in modes.split(",") if m.strip()]
        seed_list = [int(s.strip()) for s in (seeds or str(seed)).split(",") if s.strip()]
        if not arm_list:
            raise ValueError("swebench-sft-arms-multiseed requires --modes <comma-arms>")
        print(
            f"[modal] {stage}: spawning {len(arm_list) * len(seed_list)} parallel {gpu_tag} containers "
            f"for arms={arm_list} x seeds={seed_list} (reusing pre_eval.json, data_seed={data_seed})...",
            flush=True,
        )
        calls = [
            (
                arm,
                sd,
                fn.spawn(
                    "swebench-sft-arm", model, seq_len, rho, context_len, num_rollouts, num_steps, iters,
                    measure_selection, model_kind, enable_thinking, max_new_tokens,
                    dataset, group_size, eval_size, ppo_epochs,
                    seq_lens, rhos, eval_batch_size, groups_per_step, top_frac, packed_kernels, allow_short_regime,
                    measure_scoring_fusion, arm, fast_decode, sd, data_seed,
                ),
            )
            for arm in arm_list
            for sd in seed_list
        ]
        failed: list[tuple[str, int, int]] = []
        for arm, sd, call in calls:
            arm_res = call.get()
            saved = _save_artifacts(arm_res)
            arm_rc = int(arm_res.get("returncode", 1))
            print(f"[modal] swebench-sft-arm={arm} seed={sd} finished rc={arm_rc} saved={saved}", flush=True)
            if arm_rc != 0 or not saved:
                failed.append((arm, sd, arm_rc))
        if failed:
            print(f"[modal] {stage} had failures: {failed}", flush=True)
            raise SystemExit(failed[0][2] or 1)
        return

    if stage in ("swebench-sft-parallel", "swebench-rft-parallel"):
        arm_list = [
            m.strip()
            for m in (modes or "dense_full_ckpt,cdwb_nested_u_ckpt,tokendrop_global_u_ckpt,random_u_u_ckpt").split(",")
            if m.strip()
        ]
        print(f"[modal] {stage}: step 1/3 shared pre-eval on {gpu_tag}...", flush=True)
        pre_res = fn.remote(
            "swebench-sft-pre-eval", model, seq_len, rho, context_len, num_rollouts, num_steps, iters,
            measure_selection, model_kind, enable_thinking, max_new_tokens,
            dataset, group_size, eval_size, ppo_epochs,
            seq_lens, rhos, eval_batch_size, groups_per_step, top_frac, packed_kernels, allow_short_regime,
            measure_scoring_fusion, "", fast_decode, seed, data_seed,
        )
        _save_artifacts(pre_res)
        pre_rc = int(pre_res.get("returncode", 1))
        if pre_rc != 0:
            raise SystemExit(pre_rc)

        print(f"[modal] {stage}: step 2/3 spawning {len(arm_list)} parallel {gpu_tag} containers for {arm_list}...", flush=True)
        calls = [
            (
                arm,
                fn.spawn(
                    "swebench-sft-arm", model, seq_len, rho, context_len, num_rollouts, num_steps, iters,
                    measure_selection, model_kind, enable_thinking, max_new_tokens,
                    dataset, group_size, eval_size, ppo_epochs,
                    seq_lens, rhos, eval_batch_size, groups_per_step, top_frac, packed_kernels, allow_short_regime,
                    measure_scoring_fusion, arm, fast_decode, seed, data_seed,
                ),
            )
            for arm in arm_list
        ]
        arm_json_paths: list[Path] = []
        for arm, call in calls:
            arm_res = call.get()
            saved = _save_artifacts(arm_res)
            arm_rc = int(arm_res.get("returncode", 1))
            print(f"[modal] swebench-rft-arm={arm} finished with returncode={arm_rc}", flush=True)
            if arm_rc != 0 or not saved:
                raise SystemExit(arm_rc if arm_rc != 0 else 1)
            arm_json_paths.append(saved[0])

        merged_dir = arm_json_paths[0].parent
        print(f"[modal] swebench-rft-parallel: step 3/3 merging {len(arm_json_paths)} arms -> {merged_dir}", flush=True)
        merge_cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "merge_swebench_rft.py"),
            "--arm-jsons",
            ",".join(str(p) for p in arm_json_paths),
            "--output-dir",
            str(merged_dir),
            "--exit-code-from-verdict",
        ]
        merge_env = {**os.environ, "MPLCONFIGDIR": "/tmp/mpl"}
        merge_rc = subprocess.run(merge_cmd, cwd=str(REPO_ROOT), env=merge_env, check=False).returncode
        print(f"[modal] stage=swebench-rft-parallel finished with merged returncode={merge_rc}", flush=True)
        if merge_rc != 0:
            raise SystemExit(merge_rc)
        return

    if stage == "pilot-parallel":
        arm_list = [
            m.strip()
            for m in (modes or "grpo_80_20,cdwb,random_u,tokendrop_global").split(",")
            if m.strip()
        ]
        print(f"[modal] pilot-parallel: step 1/3 shared pre-eval on {gpu_tag}...", flush=True)
        pre_res = fn.remote(
            "pilot-pre-eval", model, seq_len, rho, context_len, num_rollouts, num_steps, iters,
            measure_selection, model_kind, enable_thinking, max_new_tokens,
            dataset, group_size, eval_size, ppo_epochs,
            seq_lens, rhos, eval_batch_size, groups_per_step, top_frac, packed_kernels, allow_short_regime,
            measure_scoring_fusion, "", fast_decode,
        )
        _save_artifacts(pre_res)
        pre_rc = int(pre_res.get("returncode", 1))
        if pre_rc != 0:
            raise SystemExit(pre_rc)

        print(f"[modal] pilot-parallel: step 2/3 spawning {len(arm_list)} parallel {gpu_tag} containers for {arm_list}...", flush=True)
        calls = [
            (
                arm,
                fn.spawn(
                    "pilot-arm", model, seq_len, rho, context_len, num_rollouts, num_steps, iters,
                    measure_selection, model_kind, enable_thinking, max_new_tokens,
                    dataset, group_size, eval_size, ppo_epochs,
                    seq_lens, rhos, eval_batch_size, groups_per_step, top_frac, packed_kernels, allow_short_regime,
                    measure_scoring_fusion, arm, fast_decode,
                ),
            )
            for arm in arm_list
        ]
        arm_json_paths: list[Path] = []
        for arm, call in calls:
            arm_res = call.get()
            saved = _save_artifacts(arm_res)
            arm_rc = int(arm_res.get("returncode", 1))
            print(f"[modal] pilot-arm={arm} finished with returncode={arm_rc}", flush=True)
            if arm_rc not in (0, 1, 2) or not saved:
                raise SystemExit(arm_rc if arm_rc != 0 else 1)
            arm_json_paths.append(saved[0])

        merged_dir = arm_json_paths[0].parent.parent
        print(f"[modal] pilot-parallel: step 3/3 merging {len(arm_json_paths)} arms -> {merged_dir}", flush=True)
        merge_cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "merge_pilot_arms.py"),
            "--arm-jsons",
            ",".join(str(p) for p in arm_json_paths),
            "--output-dir",
            str(merged_dir),
            "--exit-code-from-verdict",
        ]
        merge_env = {**os.environ, "MPLCONFIGDIR": "/tmp/mpl"}
        merge_rc = subprocess.run(merge_cmd, cwd=str(REPO_ROOT), env=merge_env, check=False).returncode
        print(f"[modal] stage=pilot-parallel finished with merged returncode={merge_rc}", flush=True)
        if merge_rc != 0:
            raise SystemExit(merge_rc)
        return

    res = fn.remote(
        stage, model, seq_len, rho, context_len, num_rollouts, num_steps, iters,
        measure_selection, model_kind, enable_thinking, max_new_tokens,
        dataset, group_size, eval_size, ppo_epochs,
        seq_lens, rhos, eval_batch_size, groups_per_step, top_frac, packed_kernels, allow_short_regime,
        measure_scoring_fusion, modes, fast_decode, seed, data_seed,
    )
    _save_artifacts(res)
    rc = int(res.get("returncode", 1))
    print(f"[modal] stage={stage} finished with returncode={rc}", flush=True)
    if rc != 0:
        raise SystemExit(rc)
