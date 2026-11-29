"""Tests for the Gate-B real-model long-range dependency stress test (`cdwb.longrange_bench`).

Everything runs on CPU with tiny models and no network:

* sequence construction with the lossless `WordStubTokenizer`, a character-level tokenizer
  (variable-length corruptions) and an in-memory byte-level BPE `PreTrainedTokenizerFast`;
* the validity checks on (i) a RANDOMLY INITIALISED tiny Qwen3 model, which ignores the fact and
  must be rejected, and (ii) a tiny Qwen3 model TRAINED in this file for a few hundred steps to
  copy the early fact to the answer position (1-hop, no distractors), which demonstrably uses the
  fact and must be accepted. The same trained model ignores bridges, so 2-hop examples must be
  rejected on it by the bridge-corruption check;
* the attention-free oracle control;
* the verdict wiring (PASS / FAIL / every INCONCLUSIVE path) with synthetic per-example records;
* the script: `--tiny-debug`, `--planted-only` and the `--model` path on a locally saved tiny
  random checkpoint (exercises `from_pretrained` and a real fast tokenizer without downloads).

None of the numbers produced here say anything about a real pretrained model.
"""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cdwb.gate_stats import FAIL, INCONCLUSIVE, PASS
from cdwb.hooks import extract_layer_attentions_for_queries
from cdwb.longrange_bench import (
    ALL_METHODS,
    TEMPLATES,
    DecisionForward,
    LongRangeConfig,
    WordStubTokenizer,
    _grad_pass,
    _vec_fidelity,
    benchmark_example,
    build_longrange_dataset,
    build_longrange_example,
    build_longrange_verdict,
    chat_wrapping,
    evaluate_example,
    make_tiny_random_lm,
    oracle_active_set,
    prepare_model_for_gate,
    run_longrange_benchmark,
    select_method_sets,
    summarize_longrange,
)
from cdwb.synthetic_bench import (
    PLANTED_BENCH_DISCLAIMER,
    PLANTED_BENCH_KIND,
    TwoHopCausalTransformer,
    evaluate_two_hop_gradient_recovery,
    generate_two_hop_example,
)
from cdwb.selection import select_active_set

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "eval_longrange_stress.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("eval_longrange_stress", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class CharTokenizer:
    """One token per character: corruptions of different text length change the token count."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return "".join(chr(i) for i in ids)


# ============================================================================================
# Sequence construction
# ============================================================================================


def test_stub_tokenizer_is_lossless_and_deterministic() -> None:
    text = "Alice's locker code is 4821.\n\nQuestion: What is it?  <|im_start|>x_y"
    tok_a, tok_b = WordStubTokenizer(), WordStubTokenizer()
    ids = tok_a.encode(text)
    assert tok_a.decode(ids) == text
    assert tok_b.encode(text) == ids  # same call sequence -> same ids
    assert max(ids) < tok_a.vocab_size
    # digits are separate tokens, so a 4-digit value is a multi-token span
    assert len(tok_a.encode(" 4821")) == 4


@pytest.mark.parametrize("template", TEMPLATES)
@pytest.mark.parametrize("num_hops", [1, 2, 3])
def test_example_spans_order_and_targets(template: str, num_hops: int) -> None:
    tok = WordStubTokenizer()
    ex = build_longrange_example(tok, template=template, num_hops=num_hops, target_len=400, seed=7)
    full = ex.full_ids

    def text_of(span: tuple[int, int]) -> str:
        return tok.decode(full[span[0] : span[1]])

    # The token sequence decodes to exactly the recorded text; spans index into it correctly.
    assert tok.decode(full) == ex.text
    assert text_of(ex.fact_span) == f" {ex.meta['value']}"
    assert text_of(ex.answer_span) == ex.meta["answer_text"]
    assert text_of(ex.fact_sentence_span).endswith(".") and str(ex.meta["value"]) in text_of(ex.fact_sentence_span)
    assert text_of(ex.spans["question"][0]).startswith("\n\nQuestion: ")
    assert text_of(ex.spans["lead_in"][0]).startswith("\nAnswer: ")

    # Order: fact sentence < bridge 1 < ... < question < lead-in < answer (= end of sequence).
    assert len(ex.bridge_spans) == num_hops - 1 == len(ex.spans.get("bridge_key", []))
    prev_end = ex.fact_sentence_span[1]
    for (b_start, b_end), key in zip(ex.bridge_spans, ex.spans.get("bridge_key", [])):
        assert b_start >= prev_end
        assert b_start <= key[0] < key[1] <= b_end
        prev_end = b_end
    q_start, q_end = ex.spans["question"][0]
    lead_start, lead_end = ex.spans["lead_in"][0]
    assert prev_end <= q_start < q_end <= lead_start < lead_end == ex.answer_start
    assert ex.answer_span[1] == len(full)

    # The fact value is inside the fact sentence; long filler separates the blocks.
    assert ex.fact_sentence_span[0] <= ex.fact_span[0] < ex.fact_span[1] <= ex.fact_sentence_span[1]
    filler = ex.spans["filler"]
    # one filler gap before each bridge and one before the question; the short gap between
    # preamble and facts can be empty at this length
    assert len(filler) in (num_hops, num_hops + 1)
    filler_positions = set(ex.indices("filler"))
    for role in ("fact_sentence", "bridge", "question", "lead_in", "answer", "distractor", "preamble"):
        assert not filler_positions & set(ex.indices(role))
    if num_hops >= 2:
        assert any(ex.fact_sentence_span[1] <= s and e <= ex.bridge_spans[0][0] and e - s > 20 for s, e in filler)

    # Distractor facts: same form, different value, never containing the target value.
    assert len(ex.spans["distractor"]) == 2
    for span in ex.spans["distractor"]:
        assert str(ex.meta["value"]) not in text_of(span)

    # Model input, decision tokens and targets.
    assert ex.seq_len == len(full) - 1 and ex.input_ids == full[:-1]
    assert ex.decision_indices == list(range(ex.answer_start - 1, len(full) - 1))
    assert ex.target_ids == full[ex.answer_start :]
    assert [full[i + 1] for i in ex.decision_indices] == ex.target_ids
    assert max(ex.decision_indices) == ex.seq_len - 1

    # Length: never above the target, at most a few filler sentences short.
    assert 400 - 80 <= len(full) <= 400

    # For the derived-quantity template the multi-hop answer is NOT a copy of anything in context.
    if template == "count" and num_hops >= 2:
        context = tok.decode(full[: ex.answer_start])
        assert ex.meta["answer_text"].strip() not in context.replace(".", " ").split()
        assert int(ex.meta["answer_text"]) > int(ex.meta["value"])


def test_derived_answer_never_appears_in_clean_or_corrupted_context() -> None:
    """`count` template, multi-hop: the answer must be computed, never copied from the context."""
    import re

    tok = WordStubTokenizer()
    for hops in (2, 3):
        for seed in range(40):
            ex = build_longrange_example(tok, template="count", num_hops=hops, target_len=250, seed=seed)
            answer = ex.meta["answer_text"].strip()
            for ids, start in [(ex.full_ids, ex.answer_start), (ex.corrupt_fact.full_ids, ex.corrupt_fact.answer_start)]:
                assert answer not in re.findall(r"\d+", tok.decode(ids[:start])), (hops, seed)


@pytest.mark.parametrize("template", TEMPLATES)
def test_fact_corruption_changes_only_the_fact_span(template: str) -> None:
    tok = WordStubTokenizer()
    for seed in range(5):
        ex = build_longrange_example(tok, template=template, num_hops=2, target_len=300, seed=seed)
        cf = ex.corrupt_fact
        assert cf.kind == "fact" and cf.same_length
        assert len(cf.full_ids) == len(ex.full_ids) and cf.answer_start == ex.answer_start
        assert cf.changed_span == ex.fact_span
        diff = [i for i, (a, b) in enumerate(zip(ex.full_ids, cf.full_ids)) if a != b]
        assert diff, "the corruption must change something"
        assert all(ex.fact_span[0] <= i < ex.fact_span[1] for i in diff)
        # First token of the value differs (so the first answer token is affected for copies).
        assert ex.full_ids[ex.fact_span[0]] != cf.full_ids[ex.fact_span[0]]
        # The teacher-forced answer is unchanged: the corrupted context now contradicts it.
        assert cf.full_ids[cf.answer_start :] == ex.target_ids
        assert cf.decision_indices == ex.decision_indices

        (cb,) = ex.corrupt_bridges
        key = ex.spans["bridge_key"][0]
        assert cb.kind == "bridge" and cb.changed_span[0] == key[0]
        assert cb.full_ids[: key[0]] == ex.full_ids[: key[0]]
        tail = len(ex.full_ids) - key[1]
        assert cb.full_ids[len(cb.full_ids) - tail :] == ex.full_ids[key[1] :]
        assert cb.full_ids[cb.changed_span[0] : cb.changed_span[1]] != ex.full_ids[key[0] : key[1]]
        # The fact itself is untouched by a bridge corruption.
        assert cb.full_ids[ex.fact_span[0] : ex.fact_span[1]] == ex.full_ids[ex.fact_span[0] : ex.fact_span[1]]


def test_variable_length_corruption_keeps_prefix_and_suffix() -> None:
    tok = CharTokenizer()
    seen_shift = False
    for seed in range(12):
        ex = build_longrange_example(tok, template="town", num_hops=2, target_len=900, seed=seed)
        for variant, span in ((ex.corrupt_fact, ex.fact_span), (ex.corrupt_bridges[0], ex.spans["bridge_key"][0])):
            start, end = span
            tail = len(ex.full_ids) - end
            assert variant.full_ids[:start] == ex.full_ids[:start]
            assert variant.full_ids[len(variant.full_ids) - tail :] == ex.full_ids[end:]
            assert variant.changed_span == (start, len(variant.full_ids) - tail)
            assert variant.answer_start == ex.answer_start + (len(variant.full_ids) - len(ex.full_ids))
            assert variant.same_length == (len(variant.full_ids) == len(ex.full_ids))
            seen_shift |= not variant.same_length
            # decision indices of the variant still point at the answer tokens
            assert [variant.full_ids[i + 1] for i in variant.decision_indices] == ex.target_ids
    assert seen_shift, "expected at least one corruption with a different token count"


def test_examples_are_deterministic_and_varied() -> None:
    tok = WordStubTokenizer()
    a = build_longrange_example(tok, template="code", num_hops=2, target_len=300, seed=3)
    b = build_longrange_example(tok, template="code", num_hops=2, target_len=300, seed=3)
    assert a.full_ids == b.full_ids and a.text == b.text and a.spans == b.spans
    texts = {
        build_longrange_example(tok, template=t, num_hops=2, target_len=300, seed=s).text
        for t in TEMPLATES
        for s in range(6)
    }
    assert len(texts) == 18
    values = {build_longrange_example(tok, template="code", num_hops=2, target_len=300, seed=s).meta["value"] for s in range(10)}
    entities = {build_longrange_example(tok, template="code", num_hops=2, target_len=300, seed=s).meta["entity"] for s in range(10)}
    assert len(values) >= 8 and len(entities) >= 4

    data = build_longrange_dataset(tok, num_examples=6, num_hops=2, target_len=300, seed=100)
    assert [e.template for e in data] == list(TEMPLATES) * 2
    assert [e.seed for e in data] == list(range(100, 106))


@pytest.mark.parametrize("target_len", [1024, 8192])
def test_long_contexts_place_fact_early_and_bridge_in_the_middle(target_len: int) -> None:
    tok = WordStubTokenizer()
    for seed, template in enumerate(TEMPLATES):
        ex = build_longrange_example(tok, template=template, num_hops=2, target_len=target_len, seed=seed)
        total = len(ex.full_ids)
        assert target_len - 80 <= total <= target_len
        assert ex.fact_span[1] / total < 0.15
        bridge_mid = sum(ex.bridge_spans[0]) / 2 / total
        assert 0.35 < bridge_mid < 0.70
        # A no_anchor window at ratio 0.2 (the last 20% of tokens) cannot reach the bridge or fact.
        assert ex.bridge_spans[0][1] < 0.8 * total
        assert len(ex.spans["filler"]) == 3  # before the facts, before the bridge, before the question


def test_invalid_arguments_raise() -> None:
    tok = WordStubTokenizer()
    with pytest.raises(ValueError, match="template"):
        build_longrange_example(tok, template="nope", num_hops=1, target_len=100, seed=0)
    with pytest.raises(ValueError, match="num_hops"):
        build_longrange_example(tok, template="code", num_hops=0, target_len=100, seed=0)
    with pytest.raises(ValueError, match="prompt_format"):
        build_longrange_example(tok, template="code", num_hops=1, target_len=100, seed=0, prompt_format="xml")
    with pytest.raises(ValueError, match="methods"):
        LongRangeConfig(methods=("cdwb_2hop", "magic"))


def test_no_distractors_and_bos() -> None:
    tok = WordStubTokenizer()
    ex = build_longrange_example(tok, template="town", num_hops=2, target_len=200, seed=1, num_distractors=0, bos_token_id=1)
    assert "distractor" not in ex.spans
    assert ex.full_ids[0] == 1 and ex.spans["bos"] == [(0, 1)]
    assert len(ex.corrupt_bridges) == 1  # falls back to an entity that has no fact


def test_chat_format_with_stub_template() -> None:
    tok = WordStubTokenizer()
    ex = build_longrange_example(tok, template="code", num_hops=2, target_len=300, seed=2, prompt_format="chat")
    assert ex.text.startswith("<|im_start|>user\n")
    suffix = tok.decode(ex.full_ids[slice(*ex.spans["chat_suffix"][0])])
    assert suffix == "<|im_end|>\n<|im_start|>assistant\n"
    # The lead-in opens the assistant turn (no "Answer:" label) and the answer ends the sequence.
    lead = tok.decode(ex.full_ids[slice(*ex.spans["lead_in"][0])])
    assert lead.startswith("The code for the") and "Answer:" not in ex.text
    assert ex.spans["question"][0][1] == ex.spans["chat_suffix"][0][0]
    assert ex.spans["lead_in"][0][1] == ex.answer_start


# ---- a real (in-memory) HuggingFace fast tokenizer ------------------------------------------

QWEN3_LIKE_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n"
    "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}"
    "{% endif %}"
)


@pytest.fixture(scope="module")
def hf_tok():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    stub = WordStubTokenizer()
    corpus = [
        build_longrange_example(stub, template=t, num_hops=h, target_len=400, seed=s).text
        for t in TEMPLATES
        for h in (1, 2)
        for s in range(4)
    ]
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=600,
        special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(corpus, trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    fast.chat_template = QWEN3_LIKE_TEMPLATE
    return fast


def test_spans_with_a_real_fast_tokenizer(hf_tok) -> None:
    for template in TEMPLATES:
        ex = build_longrange_example(hf_tok, template=template, num_hops=2, target_len=500, seed=11)
        decode = lambda span: hf_tok.decode(ex.full_ids[span[0] : span[1]])  # noqa: E731
        assert hf_tok.decode(ex.full_ids) == ex.text
        assert decode(ex.fact_span) == f" {ex.meta['value']}"
        assert decode(ex.answer_span) == ex.meta["answer_text"]
        assert len(ex.full_ids) <= 500
        cf = ex.corrupt_fact
        start, end = ex.fact_span
        tail = len(ex.full_ids) - end
        assert cf.full_ids[:start] == ex.full_ids[:start]
        assert cf.full_ids[len(cf.full_ids) - tail :] == ex.full_ids[end:]
        assert ex.meta["fact_corruption"] in hf_tok.decode(cf.full_ids)
        assert f" {ex.meta['value']}." not in hf_tok.decode(cf.full_ids[: cf.answer_start])


def test_chat_wrapping_forwards_enable_thinking_only_when_supported(hf_tok) -> None:
    prefix, suffix = chat_wrapping(hf_tok, enable_thinking=False)
    assert prefix == "<|im_start|>user\n"
    assert suffix == "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    _, suffix_default = chat_wrapping(hf_tok, enable_thinking=None)
    assert suffix_default == "<|im_end|>\n<|im_start|>assistant\n"
    ex = build_longrange_example(hf_tok, template="town", num_hops=2, target_len=400, seed=5, prompt_format="chat")
    special = hf_tok.convert_tokens_to_ids("<|im_start|>")
    assert ex.full_ids[0] == special  # special tokens in the wrapper are parsed as single tokens
    assert hf_tok.decode(ex.full_ids) == ex.text
    assert "</think>\n\nThe person who" in ex.text or "</think>\n\n" in ex.text


# ============================================================================================
# Oracle control and method sets
# ============================================================================================


def test_oracle_active_set_forces_spans_at_the_same_budget() -> None:
    seq_len = 200
    s_idx = torch.tensor([197, 198, 199])
    required = list(range(10, 18)) + list(range(90, 100))
    res = oracle_active_set(seq_len, s_idx, required, target_ratio=0.2)
    mask = res.active_mask
    assert int(mask.sum()) == 40 and res.active_ratio == pytest.approx(0.2)
    assert mask[s_idx].all() and mask[required].all()
    assert sorted(res.anchor_indices.tolist()) == required
    # The rest of the budget is the tokens closest before the decision tokens (recency fill).
    fill = res.window_indices.tolist()
    assert fill == list(range(197 - len(fill), 197)) and len(fill) == 40 - 3 - 18
    assert res.decision_indices.tolist() == [197, 198, 199]

    # Same budget as the other attention-free baseline.
    na = select_active_set(seq_len=seq_len, decision_indices=s_idx, window_size=8, target_ratio=0.2, mode="no_anchor")
    assert int(na.active_mask.sum()) == int(mask.sum())

    # Over-budget requirement: everything required is kept and the ratio shows it.
    big = oracle_active_set(seq_len, s_idx, list(range(0, 100)), target_ratio=0.2)
    assert big.active_mask[:100].all() and big.active_ratio == pytest.approx(103 / 200)

    # Decisions that are already required are not double counted; out-of-range indices ignored.
    again = oracle_active_set(seq_len, s_idx, [199, 5, 500, -3], target_ratio=0.1)
    assert int(again.active_mask.sum()) == 20 and again.anchor_indices.tolist() == [5]


def test_method_sets_share_one_budget_and_oracle_has_full_recall() -> None:
    tok = WordStubTokenizer()
    ex = build_longrange_example(tok, template="code", num_hops=2, target_len=300, seed=4)
    model = make_tiny_random_lm(tok.vocab_size, seed=0)
    fwd = DecisionForward(model)
    cfg = LongRangeConfig(window_size=4)
    ids = torch.tensor([ex.input_ids])
    sets = select_method_sets(fwd, ids, ex, cfg)
    assert set(sets) == set(ALL_METHODS)
    budget = round(0.2 * ex.seq_len)
    for name, res in sets.items():
        assert int(res.active_mask.sum()) == budget, name
        assert res.active_mask[ex.decision_indices].all(), name
    oracle = sets["oracle"].active_mask
    assert oracle[ex.indices("fact_sentence")].all() and oracle[ex.indices("bridge")].all()
    na = sets["no_anchor"].active_mask
    assert not na[ex.indices("fact")].any() and not na[ex.indices("bridge")].any()
    # no_anchor is the last `budget` tokens; window_zero has no window beyond S.
    assert na.nonzero().squeeze(-1).tolist() == list(range(ex.seq_len - budget, ex.seq_len))
    assert sets["window_zero"].window_indices.tolist() == ex.decision_indices


# ============================================================================================
# Model plumbing
# ============================================================================================


@pytest.mark.parametrize("arch", ["qwen3", "qwen2"])
def test_decision_forward_fast_path_matches_full_logits(arch: str) -> None:
    model = make_tiny_random_lm(97, arch=arch, seed=3)
    ids = torch.randint(0, 97, (1, 40), generator=torch.Generator().manual_seed(0))
    positions = torch.tensor([5, 20, 39])
    full = model(input_ids=ids).logits[0, positions]
    fast = DecisionForward(model)
    assert fast.is_fast and fast.hook_module is model.model and fast.num_layers == 2
    assert fast.self_check_max_diff is not None and fast.self_check_max_diff < 1e-5
    assert torch.allclose(fast.logits_at(positions, input_ids=ids), full, atol=1e-6)
    assert torch.allclose(fast.logits_at(positions, inputs_embeds=fast.embed(ids)), full, atol=1e-6)
    slow = DecisionForward(model, mode="full")
    assert not slow.is_fast and slow.hook_module is model
    assert torch.allclose(slow.logits_at(positions, input_ids=ids), full, atol=1e-6)
    with pytest.raises(ValueError):
        fast.logits_at(positions)

    # Attention extracted through the body equals attention extracted through the full model.
    a_body = extract_layer_attentions_for_queries(model.model, ids, query_indices=positions, head_reduce="mean")
    a_full = extract_layer_attentions_for_queries(model, ids, query_indices=positions, head_reduce="mean")
    for x, y in zip(a_body, a_full):
        assert torch.equal(x, y)


def test_decision_forward_falls_back_when_head_is_not_the_whole_story() -> None:
    model = make_tiny_random_lm(64, seed=1)
    original_forward = model.forward

    def scaled_forward(*args: Any, **kwargs: Any):
        out = original_forward(*args, **kwargs)
        out.logits = out.logits * 3.0  # e.g. a logit scale applied outside lm_head
        return out

    model.forward = scaled_forward  # type: ignore[method-assign]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fwd = DecisionForward(model)
    assert not fwd.is_fast
    assert any("fast path" in str(w.message) for w in caught)
    ids = torch.randint(0, 64, (1, 16), generator=torch.Generator().manual_seed(0))
    pos = torch.tensor([15])
    assert torch.allclose(fwd.logits_at(pos, input_ids=ids), model(input_ids=ids).logits[0, pos])


def test_grad_pass_matches_plain_autograd() -> None:
    tok = WordStubTokenizer()
    ex = build_longrange_example(tok, template="town", num_hops=2, target_len=150, seed=0)
    model = make_tiny_random_lm(tok.vocab_size, seed=5)
    fwd = DecisionForward(model)
    ids = torch.tensor([ex.input_ids])
    s_idx = torch.tensor(ex.decision_indices)
    targets = torch.tensor(ex.target_ids)

    model.zero_grad(set_to_none=True)
    keep = {"fact": ex.indices("fact"), "bridge": ex.indices("bridge")}
    out = _grad_pass(fwd, ids, s_idx, targets, None, keep)
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    model.zero_grad(set_to_none=True)
    embeds = model.get_input_embeddings()(ids)
    embeds.retain_grad()
    loss = F.cross_entropy(model(inputs_embeds=embeds).logits[0, s_idx], targets)
    loss.backward()
    assert out["loss"] == pytest.approx(float(loss.detach()), abs=1e-6)
    assert torch.allclose(out["token_sq"], embeds.grad[0].double().pow(2).sum(-1), rtol=1e-5, atol=1e-12)
    assert torch.allclose(out["rows"]["fact"], embeds.grad[0][keep["fact"]].double(), atol=1e-8)
    for name, param in model.named_parameters():
        assert torch.allclose(grads[name], param.grad, atol=1e-7), name
    assert out["hidden_grads"] is None
    model.zero_grad(set_to_none=True)


def test_vec_fidelity_conventions() -> None:
    e = torch.tensor([[3.0, 4.0]], dtype=torch.float64)
    assert _vec_fidelity(e, e) == {"cosine": pytest.approx(1.0), "norm_ratio": pytest.approx(1.0), "rel_l2": 0.0}
    zero = _vec_fidelity(e, torch.zeros_like(e))
    assert zero == {"cosine": 0.0, "norm_ratio": 0.0, "rel_l2": 1.0}  # nothing recovered
    assert all(math.isnan(v) for v in _vec_fidelity(torch.zeros_like(e), e).values())
    assert all(math.isnan(v) for v in _vec_fidelity(None, e).values())
    half = _vec_fidelity(e, 0.5 * e)
    assert half["cosine"] == pytest.approx(1.0) and half["norm_ratio"] == pytest.approx(0.5)


# ============================================================================================
# Validity checks: random model (ignores the fact) vs trained model (uses the fact)
# ============================================================================================

FAST_CFG = dict(window_size=4, n_boot=300)


def test_random_model_fails_validity_but_is_measured_when_asked() -> None:
    """A randomly initialised model ignores the fact: every example is rejected and counted."""
    tok = WordStubTokenizer()
    examples = [
        build_longrange_example(tok, template=t, num_hops=h, target_len=220, seed=s)
        for h in (1, 2)
        for s, t in enumerate(TEMPLATES)
    ]
    model = make_tiny_random_lm(tok.vocab_size, seed=0)
    fwd = DecisionForward(model)

    cfg = LongRangeConfig(**FAST_CFG)
    records = [evaluate_example(fwd, ex, cfg) for ex in examples]
    for r in records:
        assert not r["valid"] and not r["measured"] and "methods" not in r
        assert not r["behaviour"]["passed"]
        assert abs(r["behaviour"]["fact_drop"]) < 0.5
        assert all(abs(d) < 0.5 for d in r["behaviour"]["bridge_drops"])
        assert len(r["behaviour"]["bridge_drops"]) == r["num_hops"] - 1
        assert not r["gradient"]["passed"]  # fact tokens get no more gradient than filler
        assert r["gradient"]["fact_grad_enrichment"] < 10.0
    verdict, summary = build_longrange_verdict(records, cfg)
    assert verdict.status == INCONCLUSIVE
    assert summary["counts"]["2"] == {
        "attempted": 3, "errors": 0, "pass_behaviour": 0, "pass_gradient": 0, "valid": 0,
        "measured_valid": 0, "measured_invalid": 0, "first_token_top1": 0,
    }
    assert summary["criteria_set"]["n"] == 0
    assert all(c.status == INCONCLUSIVE for c in verdict.criteria)

    # With measure_invalid the full pipeline runs (plumbing), but nothing enters the statistics.
    cfg_m = LongRangeConfig(measure_invalid=True, leak_diagnostics=True, **FAST_CFG)
    rec = evaluate_example(fwd, examples[3], cfg_m)
    assert rec["measured"] and not rec["valid"] and set(rec["methods"]) == set(ALL_METHODS)
    for name, m in rec["methods"].items():
        assert m["isolation_ok"] and m["max_inactive_hidden_grad"] == 0.0 and m["max_inactive_embed_grad"] == 0.0
        assert m["layers_recorded"] == 2 and m["loss_abs_diff"] == 0.0
        assert abs(m["active_ratio"] - 0.2) < 0.01
        assert 0.0 <= m["adjoint_weighted_leak_mean"] <= 1.0
        assert -1.0 <= m["global_grad_cosine"] <= 1.0 and len(m["per_layer_grad_cosine"]) == 2
        # Exactly zero recovered gradient whenever no fact token is active.
        if m["fact_recall"] == 0.0:
            assert m["fact_grad_cosine"] == 0.0 and m["fact_grad_norm_ratio"] == 0.0
    assert rec["methods"]["oracle"]["fact_sentence_recall"] == 1.0
    assert rec["methods"]["oracle"]["bridge_recall"] == 1.0
    assert rec["methods"]["no_anchor"]["fact_recall"] == 0.0
    assert 0.0 <= rec["routing"]["bridge_mediated_fraction"]
    assert 0.0 < rec["selection"]["jaccard_2hop_vs_1hop"] <= 1.0
    verdict_m, summary_m = build_longrange_verdict([rec], cfg_m)
    assert verdict_m.status == INCONCLUSIVE and summary_m["criteria_set"]["n"] == 0
    assert summary_m["counts"]["2"]["measured_invalid"] == 1
    assert all(p.grad is None for p in model.parameters())  # nothing left behind


def test_broken_detach_is_detected_by_the_isolation_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """If the hooks detached nothing, every measurement must be flagged and the verdict blocked."""
    import cdwb.longrange_bench as lrb

    class LeakyContext(lrb.CDWBContext):
        def __init__(self, model, active_mask, **kwargs):
            super().__init__(model, torch.ones_like(active_mask), **kwargs)  # detaches nothing

    tok = WordStubTokenizer()
    ex = build_longrange_example(tok, template="code", num_hops=2, target_len=220, seed=1)
    model = make_tiny_random_lm(tok.vocab_size, seed=0)
    cfg = LongRangeConfig(measure_invalid=True, routing_diagnostic=False, **FAST_CFG)
    good = evaluate_example(DecisionForward(model), ex, cfg)
    assert all(m["isolation_ok"] for m in good["methods"].values())

    monkeypatch.setattr(lrb, "CDWBContext", LeakyContext)
    bad = evaluate_example(DecisionForward(model), ex, cfg)
    for name, m in bad["methods"].items():
        assert not m["isolation_ok"], name
        assert m["max_inactive_hidden_grad"] > 0.0 and m["max_inactive_embed_grad"] > 0.0, name
        # with nothing detached the "CDWB" gradient is the exact one: a vacuous perfect score
        assert m["fact_grad_cosine"] == pytest.approx(1.0) and m["global_grad_cosine"] == pytest.approx(1.0)
    verdict, _ = build_longrange_verdict([bad], cfg)
    iso = next(p for p in verdict.preconditions if p.name.startswith("CDWB isolation exact"))
    assert iso.passed is False and "0/6" in iso.detail
    assert verdict.status == INCONCLUSIVE


@pytest.fixture(scope="module")
def trained() -> dict[str, Any]:
    """Tiny Qwen3 model TRAINED here to copy the early fact value to the answer position.

    Task: `town` template, 1 hop, no distractors, about 90 tokens: the answer is the only
    town / instrument token in the context, stated near the start. Training uses the answer-token
    loss on fresh examples every step (rounds of 200 AdamW steps, a few seconds on CPU) and
    continues until the training loss is small (usually one or two rounds). The model therefore demonstrably uses
    the fact; it has never seen a bridge, so it ignores bridges.
    """
    torch.manual_seed(0)
    threads = torch.get_num_threads()
    torch.set_num_threads(min(4, threads))  # tiny model: many threads only add overhead
    tok = WordStubTokenizer()
    kw = dict(template="town", target_len=90, num_distractors=0)
    eval_1hop = [build_longrange_example(tok, num_hops=1, seed=s, **kw) for s in range(16)]
    eval_2hop = [build_longrange_example(tok, num_hops=2, seed=s, **kw) for s in range(6)]
    batch, steps_per_round, max_rounds = 32, 200, 6
    cache: dict[str, list[int]] = {}

    def make_round(r: int):
        exs = [
            build_longrange_example(tok, num_hops=1, seed=100_000 + r * 10_000 + i, encode_cache=cache, **kw)
            for i in range(batch * steps_per_round)
        ]
        width = max(e.seq_len for e in exs)
        ids = torch.zeros(len(exs), width, dtype=torch.long)
        pos = torch.zeros(len(exs), dtype=torch.long)
        tgt = torch.zeros(len(exs), dtype=torch.long)
        for i, e in enumerate(exs):
            assert len(e.target_ids) == 1
            ids[i, : e.seq_len] = torch.tensor(e.input_ids)
            pos[i], tgt[i] = e.decision_indices[0], e.target_ids[0]
        return ids, pos, tgt

    rounds = [make_round(r) for r in range(2)]  # vocabulary is complete after this
    model = make_tiny_random_lm(tok.vocab_size + 16, arch="qwen3", hidden_size=64, num_layers=2, seed=0)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.0)
    model.train()
    row = torch.arange(batch)
    final_loss = float("inf")
    for r in range(max_rounds):
        ids, pos, tgt = rounds[r] if r < len(rounds) else make_round(r)
        assert int(ids.max()) < model.config.vocab_size
        losses = []
        for step in range(steps_per_round):
            sl = slice(step * batch, (step + 1) * batch)
            logits = model(input_ids=ids[sl]).logits[row, pos[sl]]
            loss = F.cross_entropy(logits, tgt[sl])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        final_loss = float(np.mean(losses[-50:]))
        if final_loss < 0.05:
            break
    torch.set_num_threads(threads)
    model.zero_grad(set_to_none=True)
    model.eval()
    assert final_loss < 0.3, f"tiny model failed to learn the copy task (loss {final_loss:.3f})"
    return {"model": model, "tok": tok, "eval_1hop": eval_1hop, "eval_2hop": eval_2hop, "train_loss": final_loss}


def test_trained_model_passes_validity_and_gate_measures_recovery(trained: dict[str, Any]) -> None:
    """Accept examples on a model that uses the fact, then check every measurement on them."""
    fwd = DecisionForward(trained["model"])
    cfg = LongRangeConfig(criteria_hops=(1,), min_valid_examples=10, **FAST_CFG)
    records = [evaluate_example(fwd, ex, cfg) for ex in trained["eval_1hop"]]
    valid = [r for r in records if r["valid"]]
    assert len(valid) >= 14, [r["behaviour"]["fact_drop"] for r in records]

    for r in valid:
        beh, grad = r["behaviour"], r["gradient"]
        # (a) the model really uses the fact: replacing it destroys the answer's probability
        assert beh["passed"] and beh["fact_drop"] > 2.0 and beh["clean_first_token_top1"]
        assert beh["clean_first_token_prob"] > 0.5
        # (b) exact backprop puts a large share of the input-embedding gradient on the fact token
        assert grad["passed"] and grad["fact_grad_share"] > 0.05 and grad["fact_grad_enrichment"] > 10.0
        assert r["measured"] and "routing" not in r  # no bridge on 1-hop examples

        m = r["methods"]
        for name, entry in m.items():
            assert entry["isolation_ok"], name
            assert entry["loss_abs_diff"] == 0.0, name
            assert abs(entry["active_ratio"] - 0.2) <= 0.01, name
            assert math.isnan(entry["bridge_recall"]), name
            # recovered gradient is exactly zero iff the fact token is outside U
            assert (entry["fact_recall"] == 0.0) == (entry["fact_grad_cosine"] == 0.0), name
        # The oracle and the attention-following selector contain the fact; windows alone do not.
        assert m["oracle"]["fact_recall"] == 1.0 and m["oracle"]["fact_grad_cosine"] > 0.9
        assert m["no_anchor"]["fact_recall"] == 0.0 and m["no_anchor"]["fact_grad_cosine"] == 0.0
        assert m["no_anchor"]["fact_grad_norm_ratio"] == 0.0
        assert m["oracle"]["global_grad_cosine"] > m["no_anchor"]["global_grad_cosine"] - 1e-9

    found = [r["methods"]["cdwb_2hop"]["fact_recall"] for r in valid]
    assert np.mean(found) > 0.8  # attention anchors find the token the model actually reads
    cos = [r["methods"]["cdwb_2hop"]["fact_grad_cosine"] for r in valid]
    assert np.mean(cos) > 0.8

    # End-to-end verdict from real measurements (1-hop control promoted to the criteria set).
    verdict, summary = build_longrange_verdict(records, cfg)
    assert all(p.ok for p in verdict.preconditions), verdict.format()
    by_name = {c.name: c for c in verdict.criteria}
    assert by_name["fact-gradient cosine: cdwb_2hop - no_anchor"].status == PASS
    assert by_name["fact-gradient cosine of cdwb_2hop (absolute level)"].status == PASS
    assert by_name["fact-gradient cosine: cdwb_2hop not worse than cdwb_1hop"].status == PASS
    assert verdict.status in (PASS, INCONCLUSIVE)  # the random-baseline gap may be unresolved at n=16
    block = summary["criteria_set"]
    assert block["n"] == len(valid) and summary["criteria_hops"] == [1]
    assert block["methods"]["no_anchor"]["fact_grad_cosine"]["estimate"] == 0.0
    assert set(block["per_template"]) == {"town"}
    assert "cdwb_2hop - oracle" in block["paired_fact_grad_cosine"]
    json.dumps(verdict.to_dict(), allow_nan=False)

    # Default criteria (hops >= 2) see no examples here -> INCONCLUSIVE, never PASS.
    default = LongRangeConfig(min_valid_examples=10, **FAST_CFG)
    v_default, _ = build_longrange_verdict(records, default)
    assert v_default.status == INCONCLUSIVE

    # Thresholds are honoured: an impossible behavioural margin rejects everything.
    strict = LongRangeConfig(min_logprob_drop=1e6, **FAST_CFG)
    r_strict = evaluate_example(fwd, trained["eval_1hop"][0], strict)
    assert not r_strict["behaviour"]["passed"] and not r_strict["valid"] and not r_strict["measured"]
    strict_g = LongRangeConfig(min_fact_grad_share=0.999999, **FAST_CFG)
    r_strict_g = evaluate_example(fwd, trained["eval_1hop"][0], strict_g)
    assert r_strict_g["behaviour"]["passed"] and not r_strict_g["gradient"]["passed"] and not r_strict_g["valid"]


def test_bridge_check_rejects_two_hop_examples_on_a_model_that_ignores_the_bridge(trained: dict[str, Any]) -> None:
    """The trained copier uses the fact but not the bridge: 2-hop examples must be excluded."""
    fwd = DecisionForward(trained["model"])
    cfg = LongRangeConfig(**FAST_CFG)
    records = [evaluate_example(fwd, ex, cfg) for ex in trained["eval_2hop"]]
    assert sum(r["behaviour"]["fact_drop"] >= cfg.min_logprob_drop for r in records) >= 4
    for r in records:
        (bridge_drop,) = r["behaviour"]["bridge_drops"]
        assert bridge_drop < cfg.min_logprob_drop
        assert not r["behaviour"]["passed"] and not r["valid"] and not r["measured"]
    verdict, summary = build_longrange_verdict(records, cfg)
    assert verdict.status == INCONCLUSIVE
    assert summary["counts"]["2"]["pass_behaviour"] == 0


def test_checkpointing_and_no_param_fidelity_give_the_same_fact_gradients(
    trained: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    import transformers.modeling_utils as hf_modeling_utils

    model = trained["model"]
    ex = trained["eval_1hop"][1]
    cfg = LongRangeConfig(measure_invalid=True, **FAST_CFG)
    base = evaluate_example(DecisionForward(model), ex, cfg)

    # (1) activation checkpointing (train mode) must not change any number and keep isolation exact
    # transformers binds torch's `checkpoint` at import time; count calls to prove it is really used
    calls = {"n": 0}
    real_checkpoint = hf_modeling_utils.checkpoint

    def counting_checkpoint(*args: Any, **kwargs: Any):
        calls["n"] += 1
        return real_checkpoint(*args, **kwargs)

    monkeypatch.setattr(hf_modeling_utils, "checkpoint", counting_checkpoint)
    try:
        prepare_model_for_gate(model, grad_checkpointing=True)
        assert model.training
        ckpt = evaluate_example(DecisionForward(model), ex, cfg)
    finally:
        if hasattr(model, "activation_checkpointing_disable"):
            model.activation_checkpointing_disable()
        elif hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        prepare_model_for_gate(model, grad_checkpointing=False)
    assert not model.training
    # 2 layers x (1 exact + 6 method) grad-enabled forwards, none for the no-grad passes
    assert calls["n"] == 2 * (1 + len(ALL_METHODS))
    assert ckpt["gradient"]["fact_grad_share"] == pytest.approx(base["gradient"]["fact_grad_share"], rel=1e-5)
    for name in ALL_METHODS:
        a, b = base["methods"][name], ckpt["methods"][name]
        assert b["isolation_ok"] and b["layers_recorded"] == 2, name
        for key in ("fact_grad_cosine", "fact_grad_norm_ratio", "global_grad_cosine", "active_ratio", "fact_recall"):
            assert b[key] == pytest.approx(a[key], rel=1e-5, abs=1e-6), (name, key)

    # (2) without parameter-gradient fidelity only the embedding gradient is computed
    cfg_np = LongRangeConfig(measure_invalid=True, param_fidelity=False, **FAST_CFG)
    try:
        for p in model.parameters():
            p.requires_grad_(False)
        nop = evaluate_example(DecisionForward(model), ex, cfg_np)
    finally:
        for p in model.parameters():
            p.requires_grad_(True)
    for name in ALL_METHODS:
        a, b = base["methods"][name], nop["methods"][name]
        assert math.isnan(b["global_grad_cosine"]) and b["isolation_ok"], name
        assert b["fact_grad_cosine"] == pytest.approx(a["fact_grad_cosine"], rel=1e-5, abs=1e-6), name

    # Dropout would make the train-mode forward stochastic: refuse.
    drop = make_tiny_random_lm(32, seed=0)
    drop.config.attention_dropout = 0.1
    with pytest.raises(ValueError, match="dropout"):
        prepare_model_for_gate(drop, grad_checkpointing=True)


# ============================================================================================
# Runner: early stopping on validity, OOM handling
# ============================================================================================


def test_runner_stops_on_valid_count_and_survives_oom(trained: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    import cdwb.longrange_bench as lrb

    cfg = LongRangeConfig(criteria_hops=(1,), methods=("cdwb_2hop", "cdwb_1hop", "no_anchor", "random"), **FAST_CFG)
    lines: list[str] = []
    out = run_longrange_benchmark(
        trained["model"], trained["tok"], cfg, hops=(1,), examples={1: trained["eval_1hop"]},
        target_valid_per_hop=3, progress=lines.append,
    )
    recs = out["records"]
    assert sum(r["valid"] for r in recs) == 3 and len(recs) < len(trained["eval_1hop"])
    assert len(lines) == len(recs) and out["forward"]["decision_logits_fast_path"] is True

    # benchmark_example is what the runner builds lazily: same seeds, cycling templates.
    tok = WordStubTokenizer()
    built = [benchmark_example(tok, cfg, hop=2, index=i, context_len=150) for i in range(4)]
    assert [e.template for e in built] == ["code", "town", "count", "code"]
    assert [e.seed for e in built] == [cfg.seed * 100003 + 2018 + i for i in range(4)]

    # An out-of-memory error on one example is recorded and the run continues.
    real_eval = lrb.evaluate_example
    calls = {"n": 0}

    def flaky(fwd, example, cfg_):
        calls["n"] += 1
        if calls["n"] == 2:
            raise torch.OutOfMemoryError("CUDA out of memory (simulated)")
        return real_eval(fwd, example, cfg_)

    monkeypatch.setattr(lrb, "evaluate_example", flaky)
    out = run_longrange_benchmark(
        trained["model"], trained["tok"], cfg, hops=(1,), examples={1: trained["eval_1hop"][:4]},
    )
    errors = [r for r in out["records"] if r.get("error")]
    assert len(out["records"]) == 4 and len(errors) == 1 and errors[0]["error"] == "oom"
    verdict, summary = build_longrange_verdict(out["records"], cfg)
    assert summary["counts"]["1"]["errors"] == 1 and summary["counts"]["1"]["attempted"] == 4
    assert any("aborted with an error" in n for n in verdict.notes)
    assert verdict.status == INCONCLUSIVE  # only 3 usable examples

    # Any other exception is a bug and must propagate.
    def broken(fwd, example, cfg_):
        raise KeyError("bug")

    monkeypatch.setattr(lrb, "evaluate_example", broken)
    with pytest.raises(KeyError):
        run_longrange_benchmark(trained["model"], trained["tok"], cfg, hops=(1,), examples={1: trained["eval_1hop"][:1]})


# ============================================================================================
# Verdict wiring with synthetic records
# ============================================================================================


def _fake_records(
    n: int,
    cos: dict[str, tuple[float, float]],
    *,
    hops: int = 2,
    valid: bool = True,
    seed: int = 0,
    ratio: float = 0.2,
    isolation_ok: bool = True,
    loss_diff: float = 0.0,
    only_2hop: int = 25,
    methods: tuple[str, ...] = ALL_METHODS,
) -> list[dict[str, Any]]:
    """Per-example records with fact-gradient cosines drawn from N(mean, sd) per method."""
    rng = np.random.default_rng(seed)
    records = []
    for i in range(n):
        entries = {}
        for m in methods:
            mean, sd = cos[m]
            entries[m] = {
                "active_ratio": ratio,
                "fact_recall": 1.0,
                "fact_sentence_recall": 1.0,
                "bridge_recall": 1.0,
                "bridge_key_recall": 1.0,
                "fact_grad_cosine": float(np.clip(mean + sd * rng.standard_normal(), -1.0, 1.0)),
                "fact_grad_norm_ratio": 1.0,
                "fact_sentence_grad_cosine": 0.9,
                "bridge_grad_cosine": 0.9,
                "global_grad_cosine": 0.95,
                "global_grad_rel_l2": 0.3,
                "loss_abs_diff": loss_diff,
                "isolation_ok": isolation_ok,
                "max_inactive_hidden_grad": 0.0 if isolation_ok else 1e-3,
                "max_inactive_embed_grad": 0.0,
            }
        records.append(
            {
                "example_id": f"fake-h{hops}-{seed}-{i}",
                "template": TEMPLATES[i % 3],
                "num_hops": hops,
                "seq_len": 4096,
                "seed": i,
                "valid": valid,
                "measured": True,
                "error": None,
                "behaviour": {"passed": valid, "fact_drop": 5.0 if valid else 0.0, "bridge_drops": [4.0],
                              "clean_first_token_top1": valid},
                "gradient": {"passed": valid, "fact_grad_share": 0.2, "fact_grad_enrichment": 100.0,
                             "noise_floor_loss_diff": 0.0},
                "methods": entries,
                "selection": {"jaccard_2hop_vs_1hop": 0.8, "num_tokens_only_in_2hop": only_2hop},
                "routing": {"bridge_mediated_fraction": 0.4},
            }
        )
    return records


GOOD = {
    "cdwb_2hop": (0.90, 0.05),
    "cdwb_1hop": (0.88, 0.05),
    "no_anchor": (0.0, 0.0),
    "random": (0.25, 0.20),
    "window_zero": (0.85, 0.05),
    "oracle": (0.95, 0.03),
}
VCFG = LongRangeConfig(n_boot=400)


def test_verdict_pass_with_good_measurements() -> None:
    records = _fake_records(30, GOOD) + _fake_records(30, GOOD, hops=1, seed=1)
    verdict, summary = build_longrange_verdict(records, VCFG)
    assert verdict.status == PASS and verdict.exit_code == 0, verdict.format()
    assert len(verdict.criteria) == 4 and len(verdict.preconditions) == 6
    assert summary["criteria_hops"] == [2] and summary["criteria_set"]["n"] == 30
    assert summary["by_hops"]["1"]["n"] == 30
    crit = {c.name: c for c in verdict.criteria}
    gap = crit["fact-gradient cosine: cdwb_2hop - no_anchor"]
    assert gap.ci[0] > 0.8 and gap.threshold == pytest.approx(0.2)
    assert crit["fact-gradient cosine: cdwb_2hop not worse than cdwb_1hop"].threshold == pytest.approx(-0.05)
    notes = " ".join(verdict.notes)
    assert "Oracle gap" in notes and "Routing diagnostic" in notes and "Resolution" in notes
    assert "Control, hops=1" in notes and "multiple-comparison" in notes
    d = verdict.to_dict()
    json.dumps(d, allow_nan=False)
    assert d["status"] == "PASS"
    # Per-method CIs and paired differences are in the summary.
    block = summary["criteria_set"]
    assert block["methods"]["cdwb_2hop"]["fact_grad_cosine"]["lo"] > 0.8
    assert block["paired_fact_grad_cosine"]["cdwb_2hop - random"]["lo"] > 0.4
    assert set(block["per_template"]) == set(TEMPLATES)
    assert block["routing"]["bridge_mediated_fraction"]["estimate"] == pytest.approx(0.4)


def test_verdict_fail_when_two_hop_is_no_better_than_windows() -> None:
    bad = dict(GOOD, cdwb_2hop=(0.03, 0.03), cdwb_1hop=(0.03, 0.03))
    verdict, _ = build_longrange_verdict(_fake_records(30, bad), VCFG)
    assert verdict.status == FAIL and verdict.exit_code == 1
    status = {c.name: c.status for c in verdict.criteria}
    assert status["fact-gradient cosine: cdwb_2hop - no_anchor"] == FAIL
    assert status["fact-gradient cosine of cdwb_2hop (absolute level)"] == FAIL


def test_verdict_fail_when_two_hop_is_worse_than_one_hop() -> None:
    worse = dict(GOOD, cdwb_2hop=(0.60, 0.05), cdwb_1hop=(0.95, 0.03))
    verdict, _ = build_longrange_verdict(_fake_records(30, worse), VCFG)
    status = {c.name: c.status for c in verdict.criteria}
    assert status["fact-gradient cosine: cdwb_2hop not worse than cdwb_1hop"] == FAIL
    assert status["fact-gradient cosine: cdwb_2hop - no_anchor"] == PASS
    assert verdict.status == FAIL


def test_verdict_inconclusive_paths() -> None:
    # (1) too few valid examples, however good they look
    verdict, _ = build_longrange_verdict(_fake_records(8, GOOD), VCFG)
    assert verdict.status == INCONCLUSIVE and verdict.exit_code == 2
    assert not verdict.preconditions[1].ok and "8 valid" in verdict.preconditions[1].detail

    # (2) only 1-hop controls are valid: the multi-hop question is untouched
    verdict, summary = build_longrange_verdict(_fake_records(40, GOOD, hops=1), VCFG)
    assert verdict.status == INCONCLUSIVE and summary["criteria_hops"] == [] and summary["criteria_set"]["n"] == 0
    # ... unless the caller explicitly promotes them
    promoted, _ = build_longrange_verdict(_fake_records(40, GOOD, hops=1), LongRangeConfig(n_boot=400, criteria_hops=(1,)))
    assert promoted.status == PASS

    # (3) invalid examples never count, even when measured and even when they look perfect
    invalid = _fake_records(40, GOOD, valid=False)
    verdict, summary = build_longrange_verdict(invalid, VCFG)
    assert verdict.status == INCONCLUSIVE and summary["criteria_set"]["n"] == 0
    assert any("INVALID" in n for n in verdict.notes)

    # (4) noisy data: the gap over random is not resolved
    noisy = dict(GOOD, cdwb_2hop=(0.55, 0.45), random=(0.30, 0.45))
    verdict, _ = build_longrange_verdict(_fake_records(20, noisy, seed=3), VCFG)
    status = {c.name: c.status for c in verdict.criteria}
    assert status["fact-gradient cosine: cdwb_2hop - random"] == INCONCLUSIVE
    assert verdict.status in (INCONCLUSIVE, FAIL) and verdict.status != PASS

    # (5) no records at all
    verdict, summary = build_longrange_verdict([], VCFG)
    assert verdict.status == INCONCLUSIVE and summary["counts"] == {}
    json.dumps(verdict.to_dict(), allow_nan=False)


@pytest.mark.parametrize(
    "kwargs,needle",
    [
        (dict(isolation_ok=False), "isolation"),
        (dict(loss_diff=0.05), "forward pass unchanged"),
        (dict(ratio=0.27), "matched active ratio"),
        (dict(only_2hop=0), "2-hop expansion operative"),
    ],
)
def test_verdict_preconditions_block_a_pass(kwargs: dict[str, Any], needle: str) -> None:
    good, _ = build_longrange_verdict(_fake_records(30, GOOD), VCFG)
    assert good.status == PASS
    verdict, _ = build_longrange_verdict(_fake_records(30, GOOD, **kwargs), VCFG)
    assert verdict.status == INCONCLUSIVE
    failed = [p.name for p in verdict.preconditions if not p.ok]
    assert len(failed) == 1 and needle in failed[0]


def test_verdict_violations_on_invalid_or_control_examples_still_block() -> None:
    """Isolation is a property of the mechanism: a violation anywhere invalidates the run."""
    records = _fake_records(30, GOOD) + _fake_records(2, GOOD, hops=1, valid=False, isolation_ok=False, seed=9)
    verdict, _ = build_longrange_verdict(records, VCFG)
    assert verdict.status == INCONCLUSIVE
    assert [p.name for p in verdict.preconditions if not p.ok][0].startswith("CDWB isolation exact")


def test_verdict_requires_the_baseline_methods() -> None:
    methods = ("cdwb_2hop", "cdwb_1hop", "oracle")
    cfg = LongRangeConfig(n_boot=400, methods=methods)
    verdict, _ = build_longrange_verdict(_fake_records(30, GOOD, methods=methods), cfg)
    assert verdict.status == INCONCLUSIVE
    assert not verdict.preconditions[0].ok and "no_anchor" in verdict.preconditions[0].detail


def test_summary_ignores_invalid_and_error_records() -> None:
    terrible = {m: (-1.0, 0.0) for m in ALL_METHODS}
    records = (
        _fake_records(25, GOOD)
        + _fake_records(10, terrible, valid=False, seed=5)
        + [{"example_id": "x", "template": "code", "num_hops": 2, "seq_len": 4096, "seed": 0,
            "valid": False, "measured": False, "error": "oom"}]
    )
    summary = summarize_longrange(records, VCFG)
    counts = summary["counts"]["2"]
    assert counts["attempted"] == 36 and counts["errors"] == 1 and counts["valid"] == 25
    assert counts["measured_invalid"] == 10
    assert summary["criteria_set"]["n"] == 25
    assert summary["criteria_set"]["methods"]["cdwb_2hop"]["fact_grad_cosine"]["estimate"] > 0.8
    verdict, _ = build_longrange_verdict(records, VCFG)
    assert verdict.status == PASS


# ============================================================================================
# Planted benchmark relabelling and the script
# ============================================================================================


def test_planted_benchmark_is_labelled_as_selection_mechanics() -> None:
    import cdwb.synthetic_bench as sb

    assert PLANTED_BENCH_KIND == "planted_circuit_selection_mechanics"
    assert "NOT evidence" in PLANTED_BENCH_DISCLAIMER and "circular" in PLANTED_BENCH_DISCLAIMER
    assert "not model evidence" in sb.__doc__ and "circular" in sb.__doc__
    example = generate_two_hop_example(seq_len=64, seed=0)
    model = TwoHopCausalTransformer(seed=0)
    with torch.no_grad():
        attns = model(example.input_ids, example=example, return_attentions=True)["attentions"]
    res = select_active_set(64, example.decision_indices, attn_weights=attns, window_size=3, target_ratio=0.25)
    out = evaluate_two_hop_gradient_recovery(model, example, res)
    assert out["benchmark_kind"] == PLANTED_BENCH_KIND
    assert out["inactive_grad_zero"] and "prompt_grad_cosine" in out


def test_script_tiny_debug_backward_compatible_smoke(tmp_path: Path) -> None:
    out_dir = tmp_path / "tiny"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--tiny-debug", "--output-dir", str(out_dir)],
        cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    data = json.loads((out_dir / "longrange_stress.json").read_text(encoding="utf-8"))
    assert (out_dir / "longrange_stress.png").stat().st_size > 0
    assert isinstance(data, dict) and data

    planted = data["planted_selection_mechanics"]
    assert planted["kind"] == PLANTED_BENCH_KIND and planted["is_evidence_about_real_models"] is False
    assert set(planted["summary"]) == {"cdwb_2hop", "cdwb_1hop", "no_anchor", "random"}

    real = data["real_model_longrange"]
    assert real["ran"] is True and real["model_info"]["pretrained"] is False
    assert len(real["records"]) == 6 and all(r["measured"] and not r["valid"] for r in real["records"])
    assert real["summary"]["counts"]["2"]["valid"] == 0

    verdict = data["verdict"]
    assert verdict["status"] == "INCONCLUSIVE" and data["process_exit_code"] == 0
    failed = [p["name"] for p in verdict["preconditions"] if p["passed"] is not True]
    assert any("valid examples" in n for n in failed) and any("pretrained" in n for n in failed)
    assert "INCONCLUSIVE" in proc.stdout and "NOT evidence about real models" in proc.stdout
    assert "not a gate result" in proc.stdout


def test_script_planted_only_cannot_pass(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = _load_script()
    rc = script.main(["--planted-only", "--seq-len", "96", "--num-trials", "2", "--output-dir", str(tmp_path)])
    assert rc == 0
    data = json.loads((tmp_path / "longrange_stress.json").read_text(encoding="utf-8"))
    assert data["real_model_longrange"] == {"ran": False}
    assert data["verdict"]["status"] == "INCONCLUSIVE" and data["verdict"]["criteria"] == []
    assert "real-model long-range test was run" in data["verdict"]["preconditions"][0]["name"]
    assert "Gate B has NOT been evaluated" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        script.main(["--planted-only", "--skip-planted", "--output-dir", str(tmp_path)])


def test_script_model_path_on_a_local_random_checkpoint(tmp_path: Path, hf_tok, capsys: pytest.CaptureFixture[str]) -> None:
    """`--model` with a locally saved tiny RANDOM checkpoint: from_pretrained + fast tokenizer.

    A random model fails validity, so the gate must report INCONCLUSIVE and exit with code 2.
    """
    ckpt = tmp_path / "ckpt"
    make_tiny_random_lm(len(hf_tok), arch="qwen3", seed=0).save_pretrained(ckpt)
    hf_tok.save_pretrained(ckpt)
    script = _load_script()
    common = [
        "--model", str(ckpt), "--local-files-only", "--dtype", "float32", "--attn-implementation", "eager",
        "--device", "cpu", "--context-len", "260", "--max-examples-per-hop", "2", "--anchor-window-size", "4",
        "--n-boot", "200", "--skip-planted", "--measure-invalid",
    ]
    out_a = tmp_path / "a"
    rc = script.main(common + ["--output-dir", str(out_a)])
    assert rc == 2
    data = json.loads((out_a / "longrange_stress.json").read_text(encoding="utf-8"))
    assert data["planted_selection_mechanics"] is None and data["process_exit_code"] == 2
    real = data["real_model_longrange"]
    assert real["model_info"]["pretrained"] is True and real["model_info"]["model_class"] == "Qwen3ForCausalLM"
    assert real["forward"]["decision_logits_fast_path"] is True
    assert len(real["records"]) == 4
    for r in real["records"]:
        assert not r["valid"] and r["measured"] and 150 < r["seq_len"] <= 260
        assert all(m["isolation_ok"] for m in r["methods"].values())
    assert data["verdict"]["status"] == "INCONCLUSIVE"
    assert all("pretrained" not in p["name"] for p in data["verdict"]["preconditions"])
    assert (out_a / "longrange_stress.png").stat().st_size > 0
    out = capsys.readouterr().out
    assert "Validity checks" in out and "INCONCLUSIVE" in out

    # chat format + checkpointing + exit-code override through the same entry point
    out_b = tmp_path / "b"
    rc = script.main(
        common + ["--output-dir", str(out_b), "--prompt-format", "chat", "--grad-checkpointing",
                  "--hops", "2", "--always-exit-zero", "--methods", "cdwb_2hop,cdwb_1hop,no_anchor,random"]
    )
    assert rc == 0
    data_b = json.loads((out_b / "longrange_stress.json").read_text(encoding="utf-8"))
    assert data_b["real_model_longrange"]["model_info"]["grad_checkpointing"] is True
    assert data_b["real_model_longrange"]["data"]["prompt_format"] == "chat"
    recs = data_b["real_model_longrange"]["records"]
    assert len(recs) == 2 and all(set(r["methods"]) == {"cdwb_2hop", "cdwb_1hop", "no_anchor", "random"} for r in recs)
    assert all(m["isolation_ok"] and m["loss_abs_diff"] < 1e-5 for r in recs for m in r["methods"].values())
    assert "chat_suffix" in recs[0]["spans"]
