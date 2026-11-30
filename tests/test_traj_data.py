"""Unit and end-to-end smoke tests for 32K-64K multi-turn coding-agent trajectory SFT & eval."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pytest
import torch

from cdwb.hf_patch import CDWBPackedContext
from cdwb.hooks import verify_inactive_grad_zero
from cdwb.longrange_bench import WordStubTokenizer
from cdwb.lora import attach_lora
from cdwb.packed_ops import cdwb_selective_ce_loss
from cdwb.selection import _reverse_depth_weights, build_nested_causal_cone
from cdwb.traj_data import (
    DATASET_SPECS,
    ChatTurn,
    RawTrajectory,
    assert_zero_traj_leakage,
    assign_length_bucket,
    bucket_summary,
    extract_repo_from_instance_id,
    format_trajectory_example,
    load_agent_trajectories,
    make_synthetic_agent_rows,
    make_verifiable_code_exec_tasks,
    normalize_trajectory_row,
    resolve_dataset_spec,
    split_train_eval_by_repo,
)
from scripts import eval_agent_traj, train_agent_traj


# ======================================================================================
# 1. Dataset Registry, Repo Extraction & Multi-Schema Normalization
# ======================================================================================


def test_dataset_specs_non_gated_and_resolvable() -> None:
    assert "swe-smith" in DATASET_SPECS
    assert "nebius-swe-agent" in DATASET_SPECS
    assert "swe-gym-openhands" in DATASET_SPECS
    assert "r2e-gym" in DATASET_SPECS
    for alias, spec in DATASET_SPECS.items():
        assert spec.gated is False
        hf_id, split, resolved = resolve_dataset_spec(alias)
        assert hf_id == spec.hf_id
        assert split == spec.default_split
        assert resolved == spec


@pytest.mark.parametrize(
    ("instance_id", "expected_repo"),
    [
        ("marshmallow-code__apispec.8b421526.func_pm_remove_assign__kdkrbg6a", "marshmallow-code/apispec"),
        ("scikit-learn__scikit-learn-13497", "scikit-learn/scikit-learn"),
        ("zope__zope.interface.1a2b3c4d.func_pm_edit__abcd", "zope/zope.interface"),
        ("Django__Django-11099", "django/django"),
        ("org/my-repo-42", "org/my-repo"),
    ],
)
def test_extract_repo_from_instance_id(instance_id: str, expected_repo: str) -> None:
    assert extract_repo_from_instance_id(instance_id) == expected_repo


def test_normalize_all_four_hf_schemas() -> None:
    # 1. SWE-smith messages JSON string + structured tool_calls
    smith_row = {
        "traj_id": "smith-1",
        "instance_id": "marshmallow-code__apispec.8b421526.bug__1",
        "resolved": True,
        "model": "claude-3-7-sonnet",
        "patch": "--- a/x.py\n+++ b/x.py\n",
        "messages": json.dumps(
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "fix bug"},
                {
                    "role": "assistant",
                    "content": "checking",
                    "tool_calls": [{"function": {"name": "open_file", "arguments": '{"path": "x.py"}'}}],
                },
                {"role": "tool", "content": "file body"},
            ]
        ),
    }
    raw1, reason1 = normalize_trajectory_row(smith_row)
    assert reason1 == "ok" and raw1 is not None
    assert raw1.repo == "marshmallow-code/apispec"
    assert raw1.resolved is True
    assert "<tool_call>" in raw1.messages[2].content
    assert "open_file" in raw1.messages[2].content

    # 2. Nebius SWE-agent trajectory JSON with role="ai"
    nebius_rows = make_synthetic_agent_rows("n", 1, schema="nebius_trajectory")
    raw2, reason2 = normalize_trajectory_row(nebius_rows[0])
    assert reason2 == "ok" and raw2 is not None
    assert sum(1 for m in raw2.messages if m.role == "assistant") == 4

    # 3. Nebius/SWE-agent thought/action/observation step dicts
    tao_row = {
        "instance_id": "pallets__flask-5012",
        "target": True,
        "trajectory": json.dumps(
            [
                {"thought": "search first", "action": "grep foo src/", "observation": "src/a.py:1: foo"},
                {"thought": "edit now", "action": "submit", "observation": "done"},
            ]
        ),
    }
    raw3, reason3 = normalize_trajectory_row(tao_row)
    assert reason3 == "ok" and raw3 is not None
    assert raw3.repo == "pallets/flask"
    assert [m.role for m in raw3.messages] == ["assistant", "tool", "assistant", "tool"]

    # 4. SWE-Gym / R2E-Gym messages list with Anthropic content blocks
    gym_row = {
        "instance_id": "psf__requests-1234",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Fix timeout bug"}]},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Let me inspect."},
                    {"type": "tool_use", "name": "open_file", "input": {"path": "requests/api.py"}},
                ],
            },
            {"role": "user", "content": [{"type": "tool_result", "content": "def get(): pass"}]},
        ],
    }
    raw4, reason4 = normalize_trajectory_row(gym_row)
    assert reason4 == "ok" and raw4 is not None
    assert raw4.repo == "psf/requests"
    assert "<tool_call>" in raw4.messages[1].content


# ======================================================================================
# 2. Scattered Multi-Turn Assistant-Only Mask & Causal Shift Alignment
# ======================================================================================


def test_multiturn_scattered_mask_exact_causal_shift_alignment() -> None:
    tok = WordStubTokenizer()
    rows = make_synthetic_agent_rows("align", 1, seed=7, obs_filler_lines=16)
    raw, reason = normalize_trajectory_row(rows[0])
    assert reason == "ok" and raw is not None

    ex, fmt_reason = format_trajectory_example(
        raw,
        tok,
        max_seq_len=2048,
        min_seq_len=64,
        min_assistant_turns=4,
        min_assistant_frac=0.05,
        max_assistant_frac=0.45,
    )
    assert fmt_reason == "ok" and ex is not None

    # Strictly scattered across 4 assistant turns separated by observations
    assert ex.n_assistant_turns == 4
    assert ex.num_contiguous_spans() == 4
    assert 0.05 <= ex.assistant_fraction <= 0.45

    # Exact HF labels != -100 causal-shift equivalence:
    # ids_in[p] predicts targets[p] == full_ids[p + 1] == labels[p + 1]
    assert len(ex.labels) == len(ex.full_ids) == ex.seq_len + 1
    assert ex.labels[0] == -100
    shifted_pos = [p for p in range(ex.seq_len) if ex.labels[p + 1] != -100]
    assert ex.pos_s == shifted_pos

    targets = ex.full_ids[1:]
    for p in ex.pos_s:
        assert targets[p] == ex.full_ids[p + 1] == ex.labels[p + 1]

    # Verify every assistant span decodes to EXACTLY assistant content + "<|im_end|>\n"
    # and NEVER contains role header or observation tokens.
    asst_msgs = [m.content for m in raw.messages if m.role == "assistant"]
    assert len(ex.turn_spans) == len(asst_msgs)
    covered_pos: list[int] = []
    for span, expected_body in zip(ex.turn_spans, asst_msgs):
        assert span.pos_start == span.token_start - 1
        assert span.pos_end == span.token_end - 1
        span_targets = [targets[p] for p in range(span.pos_start, span.pos_end)]
        decoded = tok.decode(span_targets)
        assert decoded == expected_body + "<|im_end|>\n"
        assert "<|im_start|>assistant" not in decoded
        covered_pos.extend(range(span.pos_start, span.pos_end))
    assert covered_pos == ex.pos_s

    # Verify zero tool/system/user observation tokens appear in pos_s
    non_asst_tokens = [ex.full_ids[k] for k in range(len(ex.full_ids)) if ex.labels[k] == -100]
    non_asst_text = tok.decode(non_asst_tokens)
    assert "You are a coding agent." in non_asst_text
    assert "[pytest output]" in non_asst_text
    assert "<|im_start|>assistant\n" in non_asst_text


def test_llama3_chat_style_alignment_and_turn_truncation() -> None:
    class _Llama3Stub(WordStubTokenizer):
        def __init__(self) -> None:
            super().__init__()
            self.bos_token_id = 1

        def get_vocab(self) -> dict[str, int]:
            return {"<|start_header_id|>": 2, "<|eot_id|>": 3}

    tok = _Llama3Stub()
    rows = make_synthetic_agent_rows("llama", 1, seed=11, obs_filler_lines=20)
    raw, _ = normalize_trajectory_row(rows[0])
    assert raw is not None

    ex_full, _ = format_trajectory_example(raw, tok, max_seq_len=4096, min_seq_len=32, max_assistant_frac=0.5)
    assert ex_full is not None and ex_full.chat_style == "llama3"
    assert ex_full.full_ids[0] == 1 and ex_full.labels[0] == -100
    assert ex_full.pos_s == [p for p in range(ex_full.seq_len) if ex_full.labels[p + 1] != -100]

    # Truncating to a tighter cap drops complete trailing turns without breaking shift alignment
    tight_cap = ex_full.seq_len - 80
    ex_trunc, reason = format_trajectory_example(
        raw, tok, max_seq_len=tight_cap, min_seq_len=32, min_assistant_turns=2, max_assistant_frac=0.5, truncate_turns=True
    )
    assert reason == "ok" and ex_trunc is not None
    assert ex_trunc.seq_len <= tight_cap
    assert ex_trunc.dropped_turns >= 1
    assert ex_trunc.pos_s == [p for p in range(ex_trunc.seq_len) if ex_trunc.labels[p + 1] != -100]


# ======================================================================================
# 3. Length Bucketing & Zero-Leakage Repo-Disjoint Splits
# ======================================================================================


@pytest.mark.parametrize(
    ("seq_len", "bucket"),
    [
        (4096, "short"),
        (8192, "short"),
        (8193, "16k"),
        (16384, "16k"),
        (16385, "24k"),
        (24576, "24k"),
        (24577, "32k"),
        (32768, "32k"),
        (32769, "64k"),
        (65536, "64k"),
        (65537, "over64k"),
    ],
)
def test_length_bucket_boundaries(seq_len: int, bucket: str) -> None:
    assert assign_length_bucket(seq_len) == bucket


def test_repo_disjoint_split_and_leakage_guards() -> None:
    tok = WordStubTokenizer()
    repos = ("org/r1", "org/r2", "org/r3", "org/r4", "org/r5", "org/r6")
    raw_rows = make_synthetic_agent_rows("pool", 24, seed=99, repos=repos, obs_filler_lines=10)

    def _fake_loader(_hf_id: str, split: str = "xml"):
        return raw_rows

    tr1, ev1, info1 = load_agent_trajectories(
        "swe-smith",
        tok,
        num_train=10,
        num_eval=4,
        max_seq_len=2048,
        min_seq_len=64,
        max_assistant_frac=0.5,
        data_seed=1,
        eval_seed=777,
        load_dataset_fn=_fake_loader,
    )
    tr2, ev2, _ = load_agent_trajectories(
        "swe-smith",
        tok,
        num_train=10,
        num_eval=4,
        max_seq_len=2048,
        min_seq_len=64,
        max_assistant_frac=0.5,
        data_seed=2,
        eval_seed=777,
        load_dataset_fn=_fake_loader,
    )
    assert info1["repo_disjoint_verified"] is True
    assert {e.repo for e in tr1}.isdisjoint({e.repo for e in ev1})
    assert {e.instance_id for e in tr1}.isdisjoint({e.instance_id for e in ev1})
    # Same eval_seed freezes held-out eval split even when data_seed changes
    assert [e.traj_id for e in ev1] == [e.traj_id for e in ev2]
    assert bucket_summary(tr1)["n"] == len(tr1)

    # Leakage guard catches repo overlap, instance_id overlap, traj_id overlap, and problem_hash overlap
    with pytest.raises(ValueError, match="overlapping repo"):
        assert_zero_traj_leakage(tr1, [replace(ev1[0], repo=tr1[0].repo)])
    with pytest.raises(ValueError, match="overlapping instance_id"):
        assert_zero_traj_leakage(tr1, [replace(ev1[0], instance_id=tr1[0].instance_id)])
    with pytest.raises(ValueError, match="overlapping traj_id"):
        assert_zero_traj_leakage(tr1, [replace(ev1[0], traj_id=tr1[0].traj_id)])
    with pytest.raises(ValueError, match="problem statement hash"):
        assert_zero_traj_leakage(tr1, [replace(ev1[0], problem_hash=tr1[0].problem_hash)])


# ======================================================================================
# 4. Scattered Multi-Turn S + Nested Causal Cone Exact 0.0 Inactive-Grad Isolation
# ======================================================================================


@pytest.mark.parametrize("arch", ["qwen3", "llama"])
@pytest.mark.parametrize("train_mode", ["lora", "full-ft"])
def test_scattered_multiturn_nested_cone_zero_inactive_grad(arch: str, train_mode: str) -> None:
    tok = WordStubTokenizer()
    rows = make_synthetic_agent_rows("iso", 1, seed=5, obs_filler_lines=8)
    raw, _ = normalize_trajectory_row(rows[0])
    assert raw is not None
    ex, _ = format_trajectory_example(raw, tok, max_seq_len=1280, min_seq_len=64, max_assistant_frac=0.5)
    assert ex is not None and ex.num_contiguous_spans() == 4

    device = torch.device("cpu")
    model = train_agent_traj.build_tiny_model(arch, tok.vocab_size + 8, seed=13, device=device)
    if train_mode == "lora":
        attach_lora(model, rank=4, alpha=8.0, seed=13)
    else:
        for p in model.parameters():
            p.requires_grad_(True)

    full = torch.tensor(ex.full_ids, dtype=torch.long, device=device)
    ids_in = full[:-1].unsqueeze(0)
    targets = full[1:].unsqueeze(0)
    pos_s = torch.tensor(ex.pos_s, dtype=torch.long, device=device)

    pl_mass = train_agent_traj.harvest_multiturn_hop1_mass(model, ids_in, pos_s, backend="ref")
    pl_prob = pl_mass / pl_mass.sum(dim=1, keepdim=True).clamp(min=1e-12)
    lw = _reverse_depth_weights(pl_mass.shape[0], 1.0, device)
    cone_masks = build_nested_causal_cone(pl_prob, pos_s, target_ratio=0.45, layer_weights=lw)

    # Top-down nesting invariant: S <= U_{L-1} <= ... <= U_0
    assert bool(cone_masks[:, pos_s].all().item())
    for l_idx in range(cone_masks.shape[0] - 1):
        assert bool((~cone_masks[l_idx + 1] | cone_masks[l_idx]).all().item())

    body, head = train_agent_traj._get_body_and_head(model)
    model.eval()
    with CDWBPackedContext(
        model,
        active_mask_per_layer=cone_masks,
        pos_s=pos_s,
        kv_storage="exact",
        backend="ref",
        u_checkpointing=True,
        record_hidden_grads=True,
        hidden_grad_reduce="token_norm",
    ) as ctx:
        hidden = body(input_ids=ids_in, use_cache=False).last_hidden_state
        loss = cdwb_selective_ce_loss(hidden, head.weight, targets, pos_s, lm_head_bias=getattr(head, "bias", None))
        loss.backward()

    is_zero, max_g = verify_inactive_grad_zero(ctx.hidden_grads, active_mask_per_layer=cone_masks, atol=0.0)
    assert is_zero is True and max_g == 0.0
    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0 for p in model.parameters() if p.requires_grad)


# ======================================================================================
# 5. End-to-End Smoke Runs of scripts/train_agent_traj.py (LoRA & Full-FT)
# ======================================================================================


def test_train_agent_traj_all_7_arms_lora_and_pre_eval_reuse(tmp_path: Path) -> None:
    out_dir = tmp_path / "lora_run"
    # Step A: --pre-eval-only
    pre_args = train_agent_traj.parse_args(
        [
            "--tiny-debug",
            "--lora",
            "--num-train", "4",
            "--num-eval", "2",
            "--epochs", "1",
            "--pre-eval-only",
            "--output-dir", str(out_dir),
        ]
    )
    pre_res = train_agent_traj.run(pre_args)
    pre_json = out_dir / "pre_eval.json"
    assert pre_json.is_file()
    assert pre_res["pre_eval"]["mean_assistant_nll"] > 0.0

    # Step B: Run ALL 7 required arms reusing verified pre_eval.json + saving checkpoints
    arms_csv = ",".join(train_agent_traj.ALL_ARMS)
    args = train_agent_traj.parse_args(
        [
            "--tiny-debug",
            "--lora",
            "--arms", arms_csv,
            "--num-train", "4",
            "--num-eval", "2",
            "--epochs", "2",
            "--grad-accum", "2",
            "--pre-eval-json", str(pre_json),
            "--save-checkpoint",
            "--log-every", "0",
            "--output-dir", str(out_dir),
        ]
    )
    summary = train_agent_traj.run(args)
    assert "expandable_segments_enabled" in summary["environment"]
    assert set(summary["arms"].keys()) == set(train_agent_traj.ALL_ARMS)

    for arm, res in summary["arms"].items():
        assert res["complete"] is True
        assert res["train_mode"] == "lora"
        assert res["first_step_moved_frac"] >= 0.25
        assert Path(res["checkpoint_path"]).is_file()
        assert res["post_eval"]["mean_assistant_nll"] > 0.0
        if arm not in train_agent_traj.DENSE_ARMS:
            assert res["max_inactive_hidden_grad"] == 0.0
    assert summary["arms"]["prefix_stopgrad_u_ckpt"]["mean_active_ratio"] < summary["arms"]["cdwb_nested_cached_u_ckpt"]["mean_active_ratio"]


def test_train_agent_traj_full_ft_multi_arm_reset_and_checkpoint(tmp_path: Path) -> None:
    out_dir = tmp_path / "full_ft_run"
    args = train_agent_traj.parse_args(
        [
            "--tiny-debug",
            "--tiny-arch", "llama",
            "--full-ft",
            "--arms", "dense_full_ckpt,cdwb_nested_cached_u_ckpt,prefix_stopgrad_u_ckpt",
            "--num-train", "4",
            "--num-eval", "2",
            "--epochs", "1",
            "--grad-accum", "2",
            "--save-checkpoint",
            "--log-every", "0",
            "--output-dir", str(out_dir),
        ]
    )
    summary = train_agent_traj.run(args)
    for arm in ("dense_full_ckpt", "cdwb_nested_cached_u_ckpt", "prefix_stopgrad_u_ckpt"):
        res = summary["arms"][arm]
        assert res["complete"] is True
        assert res["train_mode"] == "full-ft"
        assert res["initial_signature"] == summary["initial_signature"]
        assert Path(res["checkpoint_path"]).is_file()
    assert summary["arms"]["cdwb_nested_cached_u_ckpt"]["max_inactive_hidden_grad"] == 0.0
    assert summary["arms"]["prefix_stopgrad_u_ckpt"]["max_inactive_hidden_grad"] == 0.0

    # Verify Full-FT checkpoint loads cleanly into eval_agent_traj.py
    eval_out = tmp_path / "eval_full_ft.json"
    eval_args = eval_agent_traj.build_parser().parse_args(
        [
            "--tiny-debug",
            "--checkpoint", summary["arms"]["cdwb_nested_cached_u_ckpt"]["checkpoint_path"],
            "--num-train", "4",
            "--num-eval", "2",
            "--max-gen-examples", "1",
            "--max-new-tokens", "12",
            "--skip-code-exec",
            "--output-json", str(eval_out),
        ]
    )
    eval_res = eval_agent_traj.run_eval(eval_args)
    assert eval_out.is_file()
    assert eval_res["nll_eval"]["mean_assistant_nll"] > 0.0


# ======================================================================================
# 6. Downstream Generation, Diff/AST, Docker-Free Code Execution & Eval CLI Smoke Tests
# ======================================================================================


def test_action_parsing_localization_diff_ast_and_code_exec_verifiers() -> None:
    # Action parser across XML, JSON, bash
    xml_txt = "Look up file.\n<function=open_file>\n<parameter=path>src/app/pricing.py</parameter>\n</function>"
    act_xml = eval_agent_traj.parse_agent_action(xml_txt)
    assert act_xml.valid and act_xml.name == "open_file" and act_xml.args["path"] == "src/app/pricing.py"

    json_txt = '<tool_call>\n{"name": "open_file", "arguments": {"path": "src/app/pricing.py"}}\n</tool_call>'
    score = eval_agent_traj.score_action_match(json_txt, xml_txt)
    assert score["tool_name_exact_match"] is True
    assert score["tool_args_key_f1"] == 1.0
    assert score["action_exact_match"] is True

    # Localization recall@k
    paths = eval_agent_traj.extract_file_paths("Inspect src/a.py then src/app/pricing.py")
    assert eval_agent_traj.file_localization_recall_at_k(paths, ["src/app/pricing.py"], k=1) == 0.0
    assert eval_agent_traj.file_localization_recall_at_k(paths, ["src/app/pricing.py"], k=3) == 1.0

    # All 6 Docker-free verifiable code-execution tasks: gold diffs MUST pass 100%, buggy code MUST fail 0%
    tasks = make_verifiable_code_exec_tasks()
    assert len(tasks) == 6
    for task in tasks:
        ok_diff, _ = eval_agent_traj.validate_unified_diff(task.gold_diff)
        assert ok_diff is True, f"invalid gold diff on {task.task_id}"
        applied, patched = eval_agent_traj.apply_unified_diff_in_memory(task.buggy_source, task.gold_diff)
        assert applied is True, f"gold diff failed to apply on {task.task_id}"
        assert eval_agent_traj.check_python_ast_valid(patched) is True
        passed_gold, msg_gold = eval_agent_traj.run_python_code_exec_check(patched, task.test_code)
        assert passed_gold is True, f"gold patch failed exec on {task.task_id}: {msg_gold}"
        passed_buggy, _ = eval_agent_traj.run_python_code_exec_check(task.buggy_source, task.test_code)
        assert passed_buggy is False, f"buggy code unexpectedly passed on {task.task_id}"

    # Verify evaluate_code_exec_suite achieves 1.0 with an oracle generator
    oracle_res = eval_agent_traj.evaluate_code_exec_suite(
        model=torch.nn.Identity(),
        tokenizer=WordStubTokenizer(),
        device=torch.device("cpu"),
        tasks=tasks,
        generate_fn=lambda task, _prompt: f"<function=edit_file>\n<parameter=diff>\n{task.gold_diff}</parameter>\n</function>",
    )
    assert oracle_res["exec_pass_rate"] == 1.0
    assert oracle_res["exec_ast_valid_rate"] == 1.0


def test_eval_agent_traj_end_to_end_checkpoints_and_paired_compare(tmp_path: Path) -> None:
    train_dir = tmp_path / "train"
    train_args = train_agent_traj.parse_args(
        [
            "--tiny-debug",
            "--lora",
            "--arms", "dense_full_ckpt,cdwb_nested_cached_u_ckpt",
            "--num-train", "4",
            "--num-eval", "3",
            "--epochs", "1",
            "--grad-accum", "2",
            "--save-checkpoint",
            "--log-every", "0",
            "--output-dir", str(train_dir),
        ]
    )
    summary = train_agent_traj.run(train_args)

    eval_paths: list[Path] = []
    for arm in ("dense_full_ckpt", "cdwb_nested_cached_u_ckpt"):
        ckpt = summary["arms"][arm]["checkpoint_path"]
        out_json = tmp_path / f"eval_{arm}.json"
        eval_args = eval_agent_traj.build_parser().parse_args(
            [
                "--tiny-debug",
                "--checkpoint", ckpt,
                "--arm", arm,
                "--num-train", "4",
                "--num-eval", "3",
                "--max-gen-examples", "2",
                "--max-new-tokens", "16",
                "--output-json", str(out_json),
            ]
        )
        res = eval_agent_traj.run_eval(eval_args)
        assert out_json.is_file()
        assert res["nll_eval"]["mean_assistant_nll"] > 0.0
        assert res["generation_eval"]["n_turns_evaluated"] >= 2
        assert res["code_exec_eval"]["n_tasks"] == 6
        eval_paths.append(out_json)

    # Paired comparison across arms
    cmp_json = tmp_path / "compare.json"
    cmp_args = eval_agent_traj.build_parser().parse_args(
        [
            "--compare-jsons", ",".join(str(p) for p in eval_paths),
            "--output-json", str(cmp_json),
        ]
    )
    cmp_res = eval_agent_traj.run_eval(cmp_args)
    assert cmp_json.is_file()
    assert "cdwb_nested_cached_u_ckpt_vs_dense_full_ckpt" in cmp_res["comparisons"]
    assert "delta_assistant_nll" in cmp_res["comparisons"]["cdwb_nested_cached_u_ckpt_vs_dense_full_ckpt"]


def test_verifier_regressions_split_starvation_list_eos_and_ckpt_leakage_guard(tmp_path: Path) -> None:
    # 1. split_train_eval_by_repo must NOT starve train_pool when one repo is very large
    tok = WordStubTokenizer()
    huge_rows = make_synthetic_agent_rows("huge", 30, seed=1, repos=("org/giant",), obs_filler_lines=6)
    small_rows = make_synthetic_agent_rows("small", 12, seed=2, repos=("org/s1", "org/s2", "org/s3"), obs_filler_lines=6)
    examples = []
    for i, r in enumerate(huge_rows + small_rows):
        raw, _ = normalize_trajectory_row(r, row_index=i)
        assert raw is not None
        ex, _ = format_trajectory_example(raw, tok, max_seq_len=2048, min_seq_len=32, max_assistant_frac=0.5)
        assert ex is not None
        examples.append(ex)

    for eval_seed in (0, 1, 2, 3, 42, 1234):
        tr, ev = split_train_eval_by_repo(examples, num_train=25, num_eval=6, data_seed=42, eval_seed=eval_seed)
        assert len(tr) == 25
        assert len(ev) == 6
        assert {e.repo for e in tr}.isdisjoint({e.repo for e in ev})
        assert "org/giant" in {e.repo for e in tr}

    # 2. greedy_generate_turn handles list[int] eos_token_id (Llama-3 / Qwen3)
    tok_list_eos = WordStubTokenizer()
    tok_list_eos.eos_token_id = [1, 2]  # type: ignore[assignment]
    tok_list_eos.pad_token_id = None  # type: ignore[assignment]
    tiny_model = train_agent_traj.build_tiny_model("llama", 256, seed=7, device=torch.device("cpu"))
    out_txt = eval_agent_traj.greedy_generate_turn(
        tiny_model, tok_list_eos, "Hello world", device=torch.device("cpu"), max_new_tokens=6, style="llama3"
    )
    assert isinstance(out_txt, str)

    # 3. eval_agent_traj inherits config + custom lora_targets from checkpoint and blocks train-repo leakage
    train_dir = tmp_path / "custom_lora"
    train_args = train_agent_traj.parse_args(
        [
            "--tiny-debug",
            "--lora",
            "--lora-targets", "q_proj,v_proj",
            "--arms", "cdwb_nested_cached_u_ckpt",
            "--num-train", "4",
            "--num-eval", "2",
            "--epochs", "1",
            "--grad-accum", "2",
            "--save-checkpoint",
            "--log-every", "0",
            "--output-dir", str(train_dir),
        ]
    )
    train_summary = train_agent_traj.run(train_args)
    ckpt_path = Path(train_summary["arms"]["cdwb_nested_cached_u_ckpt"]["checkpoint_path"])
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert blob["lora_targets"] == ["q_proj", "v_proj"]
    assert len(blob["train_repos"]) >= 1
    assert len(blob["eval_traj_ids"]) == 2

    # Evaluate WITHOUT passing --num-train/--num-eval/--lora-targets: must inherit cleanly
    eval_out = tmp_path / "eval_inherited.json"
    eval_args = eval_agent_traj.build_parser().parse_args(
        [
            "--checkpoint", str(ckpt_path),
            "--max-gen-examples", "1",
            "--max-new-tokens", "8",
            "--skip-code-exec",
            "--output-json", str(eval_out),
        ]
    )
    eval_res = eval_agent_traj.run_eval(eval_args)
    assert eval_res["data_info"]["ckpt_train_repos_disjoint_verified"] is True
    assert eval_res["data_info"]["ckpt_eval_traj_ids_exact_match"] is True

    # Tamper checkpoint train_repos to include an eval repo -> eval_agent_traj MUST raise ValueError
    tampered_ckpt = tmp_path / "tampered.pt"
    blob["train_repos"] = list(set(blob["train_repos"]) | {"synth-eval/stratum", "synth-eval/northstar"})
    torch.save(blob, tampered_ckpt)
    tampered_args = eval_agent_traj.build_parser().parse_args(
        [
            "--checkpoint", str(tampered_ckpt),
            "--skip-code-exec",
            "--output-json", str(tmp_path / "should_fail.json"),
        ]
    )
    with pytest.raises(ValueError, match="Eval leakage detected"):
        eval_agent_traj.run_eval(tampered_args)


def test_compiled_ckpt_frac_default_resolution() -> None:
    assert train_agent_traj.parse_args(["--lora", "--max-seq-len", "32768"]).compiled_ckpt_frac == 1.0
    assert train_agent_traj.parse_args(["--lora", "--max-seq-len", "24576"]).compiled_ckpt_frac == 1.0
    assert train_agent_traj.parse_args(["--lora", "--max-seq-len", "16384"]).compiled_ckpt_frac == 0.50
    assert train_agent_traj.parse_args(["--full-ft", "--max-seq-len", "16384"]).compiled_ckpt_frac == 1.0
    assert train_agent_traj.parse_args(["--lora", "--max-seq-len", "32768", "--compiled-ckpt-frac", "0.5"]).compiled_ckpt_frac == 0.50


def test_fp32_master_adamw_bf16_full_ft() -> None:
    torch.manual_seed(0)
    # Weights around ~0.05 have BF16 ULP ~2.44e-4 >> lr=1e-5, so plain BF16 AdamW stalls completely.
    init_bf16 = (0.05 + 0.01 * torch.randn(64, 64)).to(torch.bfloat16)
    grad_bf16 = (0.1 + 0.02 * torch.randn(64, 64)).to(torch.bfloat16)

    p_master = torch.nn.Parameter(init_bf16.clone())
    p_plain = torch.nn.Parameter(init_bf16.clone())

    opt = train_agent_traj._FP32MasterAdamW([p_master], lr=1e-5, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _s: 1.0)
    opt_plain = torch.optim.AdamW([p_plain], lr=1e-5, weight_decay=0.01)

    # Step 1: _FP32MasterAdamW moves >95% of FP32 master weights at lr=1e-5 while keeping p in BF16.
    p_master.grad = grad_bf16.clone()
    p_plain.grad = grad_bf16.clone()
    opt.step(track_movement=True)
    sched.step()
    opt_plain.step()

    assert p_master.dtype == torch.bfloat16
    st = opt.state[p_master]
    assert st["master"].dtype == torch.float32
    assert st["exp_avg"].dtype == torch.bfloat16
    assert st["exp_avg_sq"].dtype == torch.float32
    assert opt.last_step_moved_frac is not None and opt.last_step_moved_frac > 0.95

    # Accumulate 30 steps -> FP32 master crosses BF16 ULP and genuinely moves BF16 weights,
    # whereas plain BF16 AdamW remains frozen.
    for _ in range(29):
        p_master.grad = grad_bf16.clone()
        p_plain.grad = grad_bf16.clone()
        opt.step()
        sched.step()
        opt_plain.step()

    bf16_moved_master = float((p_master.detach() != init_bf16).float().mean().item())
    bf16_moved_plain = float((p_plain.detach() != init_bf16).float().mean().item())
    assert bf16_moved_master > 0.95
    assert bf16_moved_plain < 0.05

    # Verify chunked path matches single-chunk path bit-for-bit and state_dict works
    p_chunked = torch.nn.Parameter(init_bf16.clone())
    opt_chunked = train_agent_traj._FP32MasterAdamW([p_chunked], lr=1e-5, weight_decay=0.01)
    opt_chunked._CHUNK_ELEMS = 257  # force multi-chunk loop over 4096 elements
    for _ in range(30):
        p_chunked.grad = grad_bf16.clone()
        opt_chunked.step()
    assert torch.equal(p_chunked.detach(), p_master.detach())
    assert torch.equal(opt_chunked.state[p_chunked]["master"], opt.state[p_master]["master"])
    sd = opt.state_dict()
    assert len(sd["state"]) == 1 and len(sd["param_groups"]) == 1


def test_qwen3_think_stripping_and_swesmith_xml_loc_ast_eval() -> None:
    # 1. Qwen3 <think>...</think> stripping & enable_thinking=False prompt formatting
    raw_qwen3_out = (
        "<think>\nLet me analyze the pricing bug carefully...\n</think>\n"
        "<function=str_replace_editor>\n"
        "<parameter=command>str_replace</parameter>\n"
        "<parameter=path>/testbed/src/shopcore/pricing.py</parameter>\n"
        "<parameter=old_str>    return round(price * rate, 2)</parameter>\n"
        "<parameter=new_str>    return round(price * (1.0 - rate), 2)</parameter>\n"
        "</function>"
    )
    stripped = eval_agent_traj.strip_thinking_blocks(raw_qwen3_out)
    assert "<think>" not in stripped and stripped.startswith("<function=str_replace_editor>")

    class _FakeQwen3Tokenizer:
        def __init__(self) -> None:
            self.called_enable_thinking = None

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True):
            self.called_enable_thinking = enable_thinking
            return f"RENDERED_THINK_{enable_thinking}_{len(msgs)}"

    fake_tok = _FakeQwen3Tokenizer()
    prompt_str = eval_agent_traj._format_code_exec_prompt(
        (ChatTurn("user", "Fix bug"),), fake_tok, "chatml"
    )
    assert fake_tok.called_enable_thinking is False
    assert prompt_str == "RENDERED_THINK_False_1"

    # Fallback when tokenizer has <think>/</think> in vocab but no enable_thinking arg
    class _FallbackQwen3Tok:
        def get_vocab(self):
            return {"<think>": 100, "</think>": 101}

    fb_prompt = eval_agent_traj._format_code_exec_prompt(
        (ChatTurn("user", "Fix bug"),), _FallbackQwen3Tok(), "chatml"
    )
    assert fb_prompt.endswith("<think>\n\n</think>\n")

    # 2. SWE-smith XML <parameter=path> + /testbed/ normalization + str_replace_editor AST/apply
    paths = eval_agent_traj.extract_file_paths(raw_qwen3_out)
    assert paths == ["src/shopcore/pricing.py"]
    assert eval_agent_traj.file_localization_recall_at_k(paths, ["src/shopcore/pricing.py"], k=1) == 1.0
    assert eval_agent_traj.is_edit_action(raw_qwen3_out) is True

    # Code-exec suite succeeds when model replies with Qwen3 <think> + SWE-smith str_replace_editor XML
    tasks = make_verifiable_code_exec_tasks()
    res_exec = eval_agent_traj.evaluate_code_exec_suite(
        model=torch.nn.Identity(),
        tokenizer=WordStubTokenizer(),
        device=torch.device("cpu"),
        tasks=tasks[:1],
        generate_fn=lambda _task, _p: raw_qwen3_out,
    )
    assert res_exec["exec_pass_rate"] == 1.0
    assert res_exec["exec_ast_valid_rate"] == 1.0
    assert res_exec["exec_patch_apply_rate"] == 1.0

    # Broken Python syntax inside <parameter=new_str> must NOT pass AST validity
    broken_xml = (
        "<function=str_replace_editor>\n"
        "<parameter=command>str_replace</parameter>\n"
        "<parameter=path>/testbed/src/shopcore/pricing.py</parameter>\n"
        "<parameter=new_str>def broken(:\n    return !!!</parameter>\n"
        "</function>"
    )
    broken_res = eval_agent_traj.extract_code_or_diff(broken_xml)
    assert broken_res["ast_valid"] is False

    # 3. Full SWE-smith XML trajectory through evaluate_heldout_generation:
    #    Turn 0 is bash (no file), Turn 1 views /testbed/pkg/mod.py, Turn 2 edits via str_replace_editor, Turn 3 submits
    smith_msgs = (
        ChatTurn("system", "SWE-smith agent"),
        ChatTurn("user", "Fix divide_safe in pkg/mod.py"),
        ChatTurn("assistant", "<function=bash>\n<parameter=command>ls -la</parameter>\n</function>"),
        ChatTurn("user", "pkg/ tests/"),
        ChatTurn(
            "assistant",
            "<function=str_replace_editor>\n<parameter=command>view</parameter>\n<parameter=path>/testbed/pkg/mod.py</parameter>\n</function>",
        ),
        ChatTurn("user", "Here's the result of running `cat -n` on /testbed/pkg/mod.py:\n     1\tdef divide_safe(a, b):\n     2\t    return a / b\n"),
        ChatTurn(
            "assistant",
            "<function=str_replace_editor>\n<parameter=command>str_replace</parameter>\n"
            "<parameter=path>/testbed/pkg/mod.py</parameter>\n"
            "<parameter=old_str>    return a / b</parameter>\n"
            "<parameter=new_str>    return 0.0 if b == 0 else a / b</parameter>\n"
            "</function>",
        ),
        ChatTurn("user", "The file /testbed/pkg/mod.py has been edited."),
        ChatTurn("assistant", "<function=submit>\n</function>"),
    )
    tok = WordStubTokenizer()
    raw_traj = RawTrajectory(
        traj_id="smith-xml-1",
        instance_id="acme__pkg.12345678.bug__1",
        repo="acme/pkg",
        messages=smith_msgs,
        resolved=True,
        patch="--- a/pkg/mod.py\n+++ b/pkg/mod.py\n@@ -1,2 +1,2 @@\n def divide_safe(a, b):\n-    return a / b\n+    return 0.0 if b == 0 else a / b\n",
    )
    ex, reason = format_trajectory_example(raw_traj, tok, max_seq_len=2048, min_seq_len=16, max_assistant_frac=0.9)
    assert reason == "ok" and ex is not None

    # Oracle replies with the exact SWE-smith XML turns wrapped in Qwen3 <think> blocks
    replies = [
        "<think>view mod.py</think>\n" + smith_msgs[4].content,
        "<think>edit mod.py</think>\n" + smith_msgs[6].content,
    ]
    call_i = [0]

    def _oracle_gen(_prompt: str) -> str:
        out = replies[call_i[0]]
        call_i[0] += 1
        return out

    gen_res = eval_agent_traj.evaluate_heldout_generation(
        model=torch.nn.Identity(),
        tokenizer=tok,
        examples=[ex],
        device=torch.device("cpu"),
        generate_fn=_oracle_gen,
    )
    assert gen_res["n_turns_evaluated"] == 2
    assert gen_res["n_loc_eval"] == 2
    assert gen_res["n_edit_eval"] == 1
    assert gen_res["tool_name_exact_match_rate"] == 1.0
    assert gen_res["file_loc_recall_at_1"] == 1.0
    assert gen_res["in_memory_patch_apply_rate"] == 1.0
    assert gen_res["python_ast_valid_rate"] == 1.0
