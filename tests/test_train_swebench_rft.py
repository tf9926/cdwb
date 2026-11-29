"""Unit tests for `scripts/train_swebench_rft.py` (real SWE-bench coding RFT/SFT 4-arm harness).

All tests run on CPU with tiny synthetic SWE-bench fixtures and zero network downloads.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
import torch

from cdwb.hf_patch import CDWBPackedContext, harvest_during_scoring_pass
from cdwb.hooks import CDWBContext
from cdwb.longrange_bench import WordStubTokenizer
from cdwb.lora import attach_lora, lora_modules
from cdwb.packed_ops import cdwb_selective_ce_loss
from cdwb.selection import _reverse_depth_weights
from scripts.analyze_cdwb_ablations import build_nested_causal_cone
from scripts.eval_swebench_real import _tokenize_with_offsets
from scripts import train_swebench_rft as rft


def test_edit_line_mask_parsing_on_unified_diffs() -> None:
    """`find_edit_line_char_spans` & `compute_edit_line_mask` must tag ONLY `+` / `-` code lines
    and exclude `diff --git`, `index`, `---`, `+++`, `@@`, context (` `), and `\\ No newline`.
    """
    patch = (
        "diff --git a/pkg/calc.py b/pkg/calc.py\n"
        "index 1111111..2222222 100644\n"
        "--- a/pkg/calc.py\n"
        "+++ b/pkg/calc.py\n"
        "@@ -10,5 +10,6 @@ def calc(x):\n"
        " def calc(x):\n"
        "-    return x + 1\n"
        "+    y = x + 2\n"
        "+    return y\n"
        " # tail context\n"
        "\\ No newline at end of file\n"
    )
    spans = rft.find_edit_line_char_spans(patch)
    extracted = [patch[s:e] for s, e in spans]
    assert extracted == [
        "-    return x + 1",
        "+    y = x + 2",
        "+    return y",
    ]

    tok = WordStubTokenizer()
    ids, offsets = _tokenize_with_offsets(tok, patch)
    mask = rft.compute_edit_line_mask(patch, offsets)
    assert len(mask) == len(ids)

    # Every masked token must overlap an edit line, and header/context tokens must be False.
    marked_text = "".join(tok.decode([tid]) for tid, m in zip(ids, mask) if m)
    unmarked_text = "".join(tok.decode([tid]) for tid, m in zip(ids, mask) if not m)
    assert "return x + 1" in marked_text
    assert "y = x + 2" in marked_text
    assert "return y" in marked_text
    assert "diff --git" in unmarked_text and "diff --git" not in marked_text
    assert "--- a/pkg/calc.py" in unmarked_text and "---" not in marked_text
    assert "+++ b/pkg/calc.py" in unmarked_text and "+++" not in marked_text
    assert "@@ -10,5 +10,6 @@" in unmarked_text
    assert "# tail context" in unmarked_text and "# tail context" not in marked_text
    assert "No newline" in unmarked_text and "No newline" not in marked_text


def test_repo_and_instance_id_disjointness_guard(tmp_path: Path) -> None:
    """`load_swebench_rft_datasets` must reject any overlapping instance_id OR overlapping repo."""
    tok = WordStubTokenizer()
    args = rft.parse_args(["--tiny-debug", "--num-train", "4", "--num-eval", "4", "--output-dir", str(tmp_path)])

    train_rows = rft._make_synthetic_swebench_rows("train", 6, seed=1, repos=("org/repo-a", "org/repo-b"))
    eval_same_repo = rft._make_synthetic_swebench_rows("eval", 6, seed=2, repos=("org/repo-b", "org/repo-c"))

    def _loader_repo_leak(_name: str, split: str = "train"):
        return train_rows if split == "train" else eval_same_repo

    with pytest.raises(ValueError, match="overlapping repo"):
        rft.load_swebench_rft_datasets(args, tok, load_dataset_fn=_loader_repo_leak)

    # Overlapping instance_id with distinct repo label must also fail loudly.
    eval_id_leak = copy.deepcopy(rft._make_synthetic_swebench_rows("eval", 6, seed=3, repos=("org/repo-x",)))
    for i in range(len(eval_id_leak)):
        eval_id_leak[i]["instance_id"] = train_rows[i]["instance_id"]

    def _loader_id_leak(_name: str, split: str = "train"):
        return train_rows if split == "train" else eval_id_leak

    with pytest.raises(ValueError, match="overlapping instance_id"):
        rft.load_swebench_rft_datasets(args, tok, load_dataset_fn=_loader_id_leak)

    # Clean disjoint repos & ids must pass and preserve leak-free trailing-file drop.
    eval_clean = rft._make_synthetic_swebench_rows("eval", 6, seed=4, repos=("org/repo-x", "org/repo-y"))

    def _loader_clean(_name: str, split: str = "train"):
        return train_rows if split == "train" else eval_clean

    tr, ev, info = rft.load_swebench_rft_datasets(args, tok, load_dataset_fn=_loader_clean)
    assert len(tr) == 4 and len(ev) == 4
    assert info["repo_disjoint_verified"] is True and info["id_disjoint_verified"] is True
    assert {e.repo for e in tr}.isdisjoint({e.repo for e in ev})


def test_harvest_sft_hop1_mass_matches_scoring_pass_and_nested_cone_lora_parity() -> None:
    """`harvest_sft_hop1_mass` must match `harvest_during_scoring_pass(..., num_hops=1)` bit-for-bit,
    and `CDWBPackedContext(active_mask_per_layer=..., u_checkpointing=True, kv_storage='exact')`
    must match `CDWBContext(active_mask_per_layer=...)` on float32 LoRA gradients.
    """
    device = torch.device("cpu")
    model = rft._build_tiny_model("qwen3", vocab_size=64, seed=7, device=device)
    attach_lora(model, rank=4, alpha=8.0, seed=42)
    # Randomize lora_B slightly so both lora_A and lora_B receive non-zero gradients in 1 step.
    gen = torch.Generator().manual_seed(99)
    with torch.no_grad():
        for _n, mod in lora_modules(model):
            mod.lora_B.copy_(torch.randn(mod.lora_B.shape, generator=gen) * 0.05)

    torch.manual_seed(13)
    full = torch.randint(0, 64, (1, 41), device=device)
    ids_in = full[:, :-1]
    targets = full[:, 1:]
    # Stay within [0, T-2] so `harvest_during_scoring_pass` next-token positions match `ids_in`.
    pos_s = torch.arange(32, 39, dtype=torch.long, device=device)

    ref_h = harvest_during_scoring_pass(
        model, ids_in, decision_indices=pos_s, num_hops=1, target_ratio=0.35, backend="ref"
    )
    fast_mass = rft.harvest_sft_hop1_mass(model, ids_in, pos_s, backend="ref")
    assert ref_h.harvest_mode == "streaming_zero_cache" and ref_h.qk_cache_bytes == 0
    torch.testing.assert_close(fast_mass, ref_h.per_layer_hop1_mass, atol=0.0, rtol=0.0)

    num_layers = fast_mass.shape[0]
    pl_prob = fast_mass / fast_mass.sum(dim=1, keepdim=True).clamp(min=1e-12)
    lw = _reverse_depth_weights(num_layers, 1.0, device)
    cone = build_nested_causal_cone(pl_prob, pos_s, target_ratio=0.35, layer_weights=lw)

    body, head = rft._get_body_and_head(model)
    model.eval()

    model.zero_grad(set_to_none=True)
    with CDWBContext(model, active_mask_per_layer=cone):
        h_ref = body(input_ids=ids_in, use_cache=False).last_hidden_state
        loss_ref = cdwb_selective_ce_loss(h_ref, head.weight, targets, pos_s, lm_head_bias=getattr(head, "bias", None))
        loss_ref.backward()
    grads_ref = {n: p.grad.detach().clone() for n, p in rft.trainable_named_parameters(model) if p.grad is not None}

    model.zero_grad(set_to_none=True)
    with CDWBPackedContext(
        model,
        active_mask_per_layer=cone,
        pos_s=pos_s,
        u_checkpointing=True,
        kv_storage="exact",
        backend="ref",
    ):
        h_pk = body(input_ids=ids_in, use_cache=False).last_hidden_state
        loss_pk = cdwb_selective_ce_loss(h_pk, head.weight, targets, pos_s, lm_head_bias=getattr(head, "bias", None))
        loss_pk.backward()
    grads_pk = {n: p.grad.detach().clone() for n, p in rft.trainable_named_parameters(model) if p.grad is not None}

    assert abs(float(loss_pk.item()) - float(loss_ref.item())) < 1e-6
    assert set(grads_pk) == set(grads_ref) and len(grads_ref) == 3 * 7 * 2
    for name in grads_ref:
        torch.testing.assert_close(grads_pk[name], grads_ref[name], atol=1e-5, rtol=1e-4, msg=f"grad mismatch on {name}")


def test_pre_eval_reuse_and_all_four_arms_end_to_end_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end `--tiny-debug` test of `--pre-eval-only`, `--pre-eval-json` reuse & tampering
    rejection, and all 4 flagship arms (`dense_full_ckpt`, `cdwb_nested_u_ckpt`,
    `tokendrop_global_u_ckpt`, `random_u_u_ckpt`) verifying exact JSON schema, zero inactive
    hidden-state grad, `first_step_moved_frac >= 0.5`, and identical SHA-256 initial signature.
    """
    common = [
        "--tiny-debug", "--tiny-arch", "qwen3",
        "--num-train", "4", "--num-eval", "4",
        "--epochs", "2", "--grad-accum", "2",
        "--max-seq-len", "320", "--min-seq-len", "32", "--max-patch-frac", "0.45",
        "--target-ratio", "0.45", "--lora-rank", "4", "--lora-alpha", "8.0",
        "--lr", "2e-3", "--seed", "42",
        "--kv-storage", "resident_fp8", "--packed-backend", "ref",
        "--log-every", "0",
    ]

    # 1. --pre-eval-only writes pre_eval.json and exits 0
    pre_dir = tmp_path / "pre_only"
    assert rft.main(common + ["--pre-eval-only", "--output-dir", str(pre_dir)]) == 0
    pre_path = pre_dir / rft.PRE_EVAL_FILENAME
    assert pre_path.is_file()
    pre_doc = json.loads(pre_path.read_text(encoding="utf-8"))
    assert pre_doc["schema_version"] == 1
    assert isinstance(pre_doc["initial_signature"], str) and len(pre_doc["initial_signature"]) == 64
    assert len(pre_doc["eval_instance_ids"]) == 4

    # 2. Tampering checks on --pre-eval-json must fail loudly
    bad_sig_path = tmp_path / "bad_sig.json"
    bad_sig = copy.deepcopy(pre_doc)
    bad_sig["initial_signature"] = "0" * 64
    bad_sig_path.write_text(json.dumps(bad_sig), encoding="utf-8")
    with pytest.raises(ValueError, match="initial_signature mismatch"):
        rft.run(rft.parse_args(common + ["--arm", "cdwb_nested_u_ckpt", "--pre-eval-json", str(bad_sig_path), "--output-dir", str(tmp_path / "t1")]))

    bad_ids_path = tmp_path / "bad_ids.json"
    bad_ids = copy.deepcopy(pre_doc)
    bad_ids["eval_instance_ids"][0] = "tampered-id"
    bad_ids_path.write_text(json.dumps(bad_ids), encoding="utf-8")
    with pytest.raises(ValueError, match="eval_instance_ids mismatch"):
        rft.run(rft.parse_args(common + ["--arm", "cdwb_nested_u_ckpt", "--pre-eval-json", str(bad_ids_path), "--output-dir", str(tmp_path / "t2")]))

    # 3. Run each of the 4 arms reusing pre_eval.json (evaluate_swebench called once per arm: post_eval only).
    eval_calls = 0
    orig_eval = rft.evaluate_swebench

    def _counting_eval(*e_args: Any, **e_kwargs: Any) -> dict[str, Any]:
        nonlocal eval_calls
        eval_calls += 1
        return orig_eval(*e_args, **e_kwargs)

    monkeypatch.setattr(rft, "evaluate_swebench", _counting_eval)

    expected_top_keys = {
        "schema_version", "arm", "complete", "config", "environment",
        "initial_signature", "trainable_float32", "first_step_moved_frac",
        "max_inactive_hidden_grad", "mean_active_ratio", "train_stats",
        "step_history", "eval_instance_ids", "pre_eval", "post_eval",
    }
    expected_cfg_keys = {
        "model", "train_dataset", "eval_dataset", "num_train", "num_eval",
        "epochs", "grad_accum", "max_seq_len", "target_ratio",
        "lora_rank", "lora_alpha", "lr", "seed", "kv_storage", "dtype",
    }
    expected_env_keys = {"device", "gpu_name", "torch_version", "triton_available"}
    expected_train_keys = {
        "n_examples_seen", "n_opt_steps", "mean_seq_len", "mean_loss_frac",
        "total_train_wall_sec", "select_sec", "fwd_bwd_opt_sec", "peak_cuda_mb",
    }
    expected_eval_keys = {
        "mean_patch_nll", "patch_ppl", "mean_edit_line_nll",
        "mean_patch_tok_acc", "mean_edit_line_tok_acc", "records",
    }
    expected_rec_keys = {
        "instance_id", "repo", "seq_len", "n_patch_tokens", "n_edit_tokens",
        "patch_nll", "edit_line_nll", "patch_tok_acc", "edit_line_tok_acc",
    }

    arm_docs: dict[str, dict[str, Any]] = {}
    for arm in rft.ARMS:
        arm_dir = tmp_path / f"arm_{arm}"
        rc = rft.main(common + ["--arm", arm, "--pre-eval-json", str(pre_path), "--output-dir", str(arm_dir)])
        assert rc == 0
        arm_json = arm_dir / f"swebench_rft_arm_{arm}.json"
        assert arm_json.is_file()
        doc = json.loads(arm_json.read_text(encoding="utf-8"))
        arm_docs[arm] = doc

        assert expected_top_keys.issubset(doc.keys())
        assert expected_cfg_keys.issubset(doc["config"].keys())
        assert expected_env_keys.issubset(doc["environment"].keys())
        assert expected_train_keys.issubset(doc["train_stats"].keys())
        assert expected_eval_keys.issubset(doc["pre_eval"].keys())
        assert expected_eval_keys.issubset(doc["post_eval"].keys())
        assert doc["schema_version"] == 1
        assert doc["arm"] == arm
        assert doc["complete"] is True
        assert doc["trainable_float32"] is True
        assert doc["initial_signature"] == pre_doc["initial_signature"]
        assert doc["eval_instance_ids"] == pre_doc["eval_instance_ids"]
        assert doc["first_step_moved_frac"] >= 0.5
        assert doc["train_stats"]["n_examples_seen"] == 8  # 4 train PRs x 2 epochs
        assert doc["train_stats"]["n_opt_steps"] == 4      # 8 / grad_accum(2)
        assert len(doc["step_history"]) == 4
        for st in doc["step_history"]:
            assert {"step", "epoch", "wall_sec", "loss", "lr", "grad_norm"}.issubset(st.keys())
        for block in (doc["pre_eval"], doc["post_eval"]):
            assert len(block["records"]) == 4
            for rec in block["records"]:
                assert expected_rec_keys.issubset(rec.keys())
                assert rec["n_patch_tokens"] >= 4 and rec["n_edit_tokens"] >= 1

        if arm == "dense_full_ckpt":
            assert doc["max_inactive_hidden_grad"] is None
            assert doc["mean_active_ratio"] == 1.0
            assert doc["train_stats"]["select_sec"] == 0.0
        else:
            assert doc["max_inactive_hidden_grad"] == 0.0
            assert abs(doc["mean_active_ratio"] - 0.45) <= 0.02

    # Exactly 1 post_eval call per arm (pre_eval was skipped for all 4 arms).
    assert eval_calls == 4


def test_prefix_stopgrad_and_partial_ckpt_parity(tmp_path: Path) -> None:
    """Verify prefix_stopgrad_u_ckpt isolates U = S with zero backbone selection,
    and dense_partial_ckpt_50 / dense_partial_ckpt_33 match dense_full_ckpt exactly."""
    common = [
        "--tiny-debug",
        "--tiny-arch", "qwen3",
        "--num-train", "4",
        "--num-eval", "4",
        "--max-seq-len", "256",
        "--min-seq-len", "32",
        "--max-patch-frac", "0.35",
        "--epochs", "1",
        "--grad-accum", "2",
        "--target-ratio", "0.45",
        "--packed-backend", "ref",
        "--log-every", "0",
        "--seed", "11",
    ]
    pre_dir = tmp_path / "pre"
    assert rft.main(common + ["--pre-eval-only", "--output-dir", str(pre_dir)]) == 0
    pre_path = pre_dir / "pre_eval.json"

    docs: dict[str, dict[str, Any]] = {}
    for arm in ("dense_full_ckpt", "dense_partial_ckpt_50", "dense_partial_ckpt_33", "prefix_stopgrad_u_ckpt"):
        arm_dir = tmp_path / arm
        rc = rft.main(common + ["--arm", arm, "--pre-eval-json", str(pre_path), "--output-dir", str(arm_dir)])
        assert rc == 0
        docs[arm] = json.loads((arm_dir / f"swebench_rft_arm_{arm}.json").read_text(encoding="utf-8"))

    # Partial checkpointing must match full checkpointing to numerical precision while
    # checkpointing strictly fewer than all decoder layers.
    ref_nll = docs["dense_full_ckpt"]["post_eval"]["mean_patch_nll"]
    for p_arm in ("dense_partial_ckpt_50", "dense_partial_ckpt_33"):
        d = docs[p_arm]
        assert d["complete"] is True
        assert d["mean_active_ratio"] == 1.0
        assert d["config"]["ckpt_layers"] < d["config"]["num_layers"]
        assert d["config"]["ckpt_layers"] >= 1
        assert abs(d["post_eval"]["mean_patch_nll"] - ref_nll) < 1e-5

    # Prefix stop-gradient uses strictly U = S (active ratio == loss fraction, zero backbone selection, zero leak).
    sg = docs["prefix_stopgrad_u_ckpt"]
    assert sg["complete"] is True
    assert sg["max_inactive_hidden_grad"] == 0.0
    assert sg["train_stats"]["select_backbone_sec"] == 0.0
    assert abs(sg["mean_active_ratio"] - sg["train_stats"]["mean_loss_frac"]) < 1e-4
    assert sg["first_step_moved_frac"] >= 0.5

