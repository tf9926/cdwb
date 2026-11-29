"""Tests for cdwb.rollouts: answer verification, advantages, generation truncation, evaluation, I/O.

No network, no downloads.  Generation / evaluation tests use a tiny randomly initialised
``Qwen2ForCausalLM``.  Where a test needs the model to "write" a specific text, the random model is
rigged into a first-order Markov chain over token ids (the decoder layers' output projections are
zeroed, so the next-token logits depend only on the last token) -- generation, stopping, padding
and truncation still run through the real ``model.generate`` code path.

Two tokenizers are used:
  * ``PieceTokenizer``: a minimal stub implementing ONLY what cdwb.rollouts needs from a tokenizer
    (``encode``, ``decode``, ``eos_token_id``, ``pad_token_id``).  It exercises the decode-based
    stop-string path.
  * an in-memory byte-level BPE ``PreTrainedTokenizerFast`` (trained on a few strings, no files),
    which exercises HuggingFace's ``StopStringCriteria`` path and ``apply_chat_template``.
"""

from __future__ import annotations

import json
import subprocess
import sys
import warnings
from fractions import Fraction

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
from transformers.generation.stopping_criteria import StopStringCriteria

from cdwb import rollouts as R
from cdwb.rollouts import (
    BASE_STOP_STRINGS,
    FEWSHOT_DELIMITER,
    Rollout,
    Task,
    answers_equal,
    assert_disjoint_tasks,
    assert_train_split,
    build_base_prompt,
    build_chat_prompt,
    build_prompt,
    collect_groups,
    evaluate,
    extract_gold_answer,
    extract_last_boxed,
    extract_prediction,
    generate_group,
    group_advantages,
    length_stats,
    load_gsm8k,
    load_jsonl_tasks,
    load_math500,
    make_synthetic_tasks,
    normalize_answer,
    parse_number,
    read_rollouts_jsonl,
    read_rollouts_meta,
    regroup_rollouts,
    resolve_eos_token_ids,
    sample_group,
    signal_rollouts,
    summarize_groups,
    synthetic_reward,
    truncate_at_stop,
    verify_response,
    write_rollouts_jsonl,
)

# ======================================================================================
# Helpers: stub tokenizer, tiny model, Markov rigging
# ======================================================================================

P_ANS = " The answer is"
P_42 = " \\boxed{42}"
P_41 = " \\boxed{41}"
P_7 = " \\boxed{7}"
P_END = "\n[END]\n"
P_END_OVERRUN = " [END]xyz"
P_NEXT = "\nProblem: invented"
P_SOL = "\nSolution: so"
P_LOOP = " blah"
P_DONE = " Done"
MULTI_PIECES = [P_ANS, P_42, P_41, P_7, P_END, P_END_OVERRUN, P_NEXT, P_SOL, P_LOOP, P_DONE]


class PieceTokenizer:
    """Minimal stub tokenizer: ids 0/1 are <eos>/<pad>, then multi-character pieces, then single
    printable ASCII characters and newline.  Greedy longest-match encoding.

    It implements exactly the tokenizer surface cdwb.rollouts relies on for non-chat prompts.
    """

    def __init__(self, pad_token_id: int | None = 1) -> None:
        chars = [chr(c) for c in range(32, 127)] + ["\n"]
        self.pieces = ["<eos>", "<pad>"] + MULTI_PIECES + chars
        self.index = {p: i for i, p in enumerate(self.pieces)}
        self.eos_token_id = 0
        self.pad_token_id = pad_token_id
        self._by_len = sorted(MULTI_PIECES, key=len, reverse=True)

    def __len__(self) -> int:
        return len(self.pieces)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids, i = [], 0
        while i < len(text):
            for p in self._by_len:
                if text.startswith(p, i):
                    ids.append(self.index[p])
                    i += len(p)
                    break
            else:
                ids.append(self.index[text[i]])
                i += 1
        return ids

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        out = []
        for t in ids:
            if skip_special_tokens and int(t) in (0, 1):
                continue
            out.append(self.pieces[int(t)])
        return "".join(out)


def _tiny_model(vocab_size: int, seed: int = 0, hidden_size: int | None = None) -> Qwen2ForCausalLM:
    """Tiny random Qwen2 (2 layers, GQA 2:1).  ``hidden_size >= vocab_size`` so it can be rigged."""
    torch.manual_seed(seed)
    if hidden_size is None:
        hidden_size = ((vocab_size + 7) // 8) * 8
    cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=4096,
        tie_word_embeddings=False,
    )
    model = Qwen2ForCausalLM(cfg).to(dtype=torch.float32)
    model.eval()
    return model


def _rig_markov(
    model: Qwen2ForCausalLM, transitions: dict[int, list[int]], default_next: int, logit_gap: float = 0.0
) -> None:
    """Make next-token logits a function of the last token only.

    ``transitions[cur] = [next, ...]``: the listed next tokens share all the probability mass
    (one entry -> deterministic; two entries -> a fair coin, or, with ``logit_gap > 0``, the k-th
    entry's logit is ``k * logit_gap`` below the first).  Unlisted tokens go to ``default_next``.
    """
    vocab, hidden = model.config.vocab_size, model.config.hidden_size
    assert hidden >= vocab
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.o_proj.weight.zero_()
            layer.mlp.down_proj.weight.zero_()
        model.model.embed_tokens.weight.copy_(torch.eye(vocab, hidden))
        model.model.norm.weight.fill_(1.0)
        w = torch.zeros(vocab, hidden)
        scale = hidden**0.5  # the final RMSNorm maps a one-hot residual to sqrt(hidden) * one-hot
        for cur in range(vocab):
            for k, nxt in enumerate(transitions.get(cur, [default_next])):
                w[nxt, cur] = 10.0 - k * logit_gap / scale
        model.lm_head.weight.copy_(w)


@pytest.fixture(scope="module")
def stub_tok() -> PieceTokenizer:
    return PieceTokenizer()


def _ramble_model(tok: PieceTokenizer, coin: bool = True) -> Qwen2ForCausalLM:
    """':' -> ' The answer is' -> {boxed 42 | boxed 41} -> '.' -> '\\n[END]\\n' -> invented problem
    -> its solution -> boxed 7 -> ' blah' forever.  Never emits EOS."""
    i = tok.index
    model = _tiny_model(len(tok))
    _rig_markov(
        model,
        {
            i[":"]: [i[P_ANS]],
            i[P_ANS]: [i[P_42], i[P_41]] if coin else [i[P_42]],
            i[P_42]: [i["."]],
            i[P_41]: [i["."]],
            i["."]: [i[P_END]],
            i[P_END]: [i[P_NEXT]],
            i[P_NEXT]: [i[P_SOL]],
            i[P_SOL]: [i[P_7]],
            i[P_7]: [i[P_LOOP]],
            # eval-path starts: prompts ending in 'a' / 'b' / 'c'
            i["a"]: [i[P_42]],
            i["b"]: [i[P_41]],
            i["c"]: [i[P_END_OVERRUN]],
            i[P_END_OVERRUN]: [i[P_7]],
        },
        default_next=i[P_LOOP],
    )
    return model


def _eos_model(tok: PieceTokenizer, logit_gap: float = 0.0) -> Qwen2ForCausalLM:
    """':' -> {' Done' -> <eos>  |  ' The answer is' -> boxed 42 -> '.' -> <eos>}."""
    i = tok.index
    model = _tiny_model(len(tok))
    _rig_markov(
        model,
        {
            i[":"]: [i[P_DONE], i[P_ANS]],
            i[P_DONE]: [tok.eos_token_id],
            i[P_ANS]: [i[P_42]],
            i[P_42]: [i["."]],
            i["."]: [tok.eos_token_id],
        },
        default_next=i[P_LOOP],
        logit_gap=logit_gap,
    )
    return model


def _train_task(question: str = "Q:", answer: str = "42", task_id: str = "t0") -> Task:
    return Task(task_id=task_id, question=question, answer=answer, source="unit", split="train")


def _assert_unpadded(rollout: Rollout, eos_ids: set[int]) -> None:
    """A rollout is [1, T]; an EOS id may only be its very last token."""
    assert rollout.input_ids.dim() == 2 and rollout.input_ids.shape[0] == 1
    assert rollout.input_ids.dtype == torch.long
    resp = rollout.response_ids
    assert all(t not in eos_ids for t in resp[:-1]), resp
    assert rollout.response_len == len(resp) == rollout.seq_len - rollout.response_start
    if rollout.finish_reason == "eos":
        assert resp[-1] in eos_ids
    else:
        assert not resp or resp[-1] not in eos_ids
    assert rollout.truncated == (rollout.finish_reason == "length")


# ======================================================================================
# Pure functions: extraction, normalisation, verification
# ======================================================================================

def test_extract_last_boxed_nested_braces_and_last_wins():
    assert extract_last_boxed("so \\boxed{\\frac{1}{2}} done") == "\\frac{1}{2}"
    assert extract_last_boxed("\\boxed{\\frac{\\sqrt{3}}{2}}") == "\\frac{\\sqrt{3}}{2}"
    assert extract_last_boxed("first \\boxed{1}, then \\boxed{\\text{two}{3}}") == "\\text{two}{3}"
    assert extract_last_boxed("set \\boxed{\\{1, 2\\}}") == "\\{1, 2\\}"
    assert extract_last_boxed("\\boxed 42 and so on") == "42"
    assert extract_last_boxed("\\fbox{9}") == "9"
    assert extract_last_boxed("no box here 17") is None


def test_extract_last_boxed_unbalanced_or_empty_last_box_is_no_answer():
    # The LAST box decides; a cut-off or empty last box does not fall back to an earlier one.
    assert extract_last_boxed("\\boxed{5} and then \\boxed{\\frac{1}{2") is None
    assert extract_last_boxed("\\boxed{5} and then \\boxed{}") is None
    assert extract_prediction("\\boxed{5} and then \\boxed{\\frac{1}{2") == (None, "none")


def test_extract_prediction_has_no_last_number_fallback():
    assert extract_prediction("We get 6 * 7 = 42 so it is 42") == (None, "none")
    assert verify_response("We get 6 * 7 = 42 so it is 42", "42") == (None, False, "none")
    assert extract_prediction("") == (None, "none")


def test_extract_prediction_marked_final_answer_patterns():
    assert extract_prediction("6 * 7 = 42\n#### 42") == ("42", "marker")
    assert extract_prediction("The final answer is 3.5 dollars. I hope it is correct.") == ("3.5 dollars", "marker")
    assert extract_prediction("Final Answer: $1,234$") == ("$1,234$", "marker")
    # boxed takes precedence over a marker, and the last marker wins among markers
    assert extract_prediction("#### 3\nThe final answer is \\boxed{4}.") == ("4", "boxed")
    assert extract_prediction("#### 3\nwait.\n#### 5") == ("5", "marker")
    assert verify_response("so the final answer is 3.5 dollars.", "3.50").correct


def test_extract_prediction_think_blocks():
    assert extract_prediction("<think> maybe \\boxed{3} </think> It is \\boxed{4}.") == ("4", "boxed")
    # thinking never closed (cut off by the token budget): no answer, even with a box inside
    assert extract_prediction("<think> maybe \\boxed{3} and") == (None, "none")
    # box only inside the closed think block does not count
    assert extract_prediction("<think> \\boxed{3} </think> I am not sure.") == (None, "none")


def test_truncate_at_stop_earliest_occurrence():
    assert truncate_at_stop("abc[END]def[END]", ["[END]"]) == ("abc", True)
    assert truncate_at_stop("abc\n\nProblem: x [END]", BASE_STOP_STRINGS) == ("abc", True)
    assert truncate_at_stop("abc", ["[END]", ""]) == ("abc", False)


def test_rambling_after_stop_string_still_counts_as_correct():
    text = (
        " 6 * 7 = 42. The final answer is \\boxed{42}.\n[END]\n\n"
        "Problem: A new invented problem?\nSolution: 3 + 4 = 7. The final answer is \\boxed{7}.\n[END]\n"
    )
    check = verify_response(text, "42", stop_strings=BASE_STOP_STRINGS)
    assert check == ("42", True, "boxed")
    # ... also when the model skips the delimiter and goes straight to the next problem header
    text2 = " The final answer is \\boxed{42}.\n\nProblem: invented\nSolution: \\boxed{7}."
    assert verify_response(text2, "42", stop_strings=BASE_STOP_STRINGS).correct
    # and a wrong answer before the stop is not rescued by a "right" box after it
    text3 = " The final answer is \\boxed{41}.\n[END]\n\nProblem: x\nSolution: \\boxed{42}."
    assert not verify_response(text3, "42", stop_strings=BASE_STOP_STRINGS).correct


def test_rambling_without_any_stop_string_is_graded_on_the_last_box():
    # Documented behaviour: with no stop string hit, the last box of the whole response decides,
    # so a correct answer followed by a ramble with a different box is graded WRONG (strict).
    text = " The final answer is \\boxed{42}. Next: what is 3 + 4? It is \\boxed{7}."
    check = verify_response(text, "42", stop_strings=BASE_STOP_STRINGS)
    assert check.prediction == "7" and not check.correct and check.method == "boxed"
    assert verify_response(text, "42", stop_strings=()).prediction == "7"


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("$1,234", "1234"),
        ("1,234 dollars", "1234"),
        ("18 dollars", "18"),
        ("18\\text{ dollars}", "18"),
        ("\\text{Evelyn}", "Evelyn"),
        ("\\dfrac{1}{2}", "\\frac{1}{2}"),
        ("\\tfrac12", "\\frac{1}{2}"),
        ("x = 5", "5"),
        ("42.", "42"),
        (".5", "0.5"),
        ("-.5", "-0.5"),
        ("\\$18.50", "18.50"),
        ("50\\%", "50"),
        ("90^\\circ", "90"),
        ("\\left(1, 2\\right)", "(1,2)"),
        ("(3,456)", "(3,456)"),  # could be a coordinate pair: comma kept
        ("\\sqrt3", "\\sqrt{3}"),
        ("  7 \n", "7"),
    ],
)
def test_normalize_answer(raw: str, expected: str):
    assert normalize_answer(raw) == expected


def test_parse_number():
    assert parse_number("18") == 18
    assert parse_number("18.50") == Fraction(37, 2)
    assert parse_number("-3") == -3
    assert parse_number("1e3") == 1000
    assert parse_number("3/4") == Fraction(3, 4)
    assert parse_number("\\frac{1}{2}") == Fraction(1, 2)
    assert parse_number("-\\frac{3}{4}") == Fraction(-3, 4)
    assert parse_number("1/0") is None
    assert parse_number("\\frac{1}{0}") is None
    assert parse_number("\\sqrt{3}") is None
    assert parse_number("Evelyn") is None
    assert parse_number("1e999") is None  # exponents are capped at two digits
    assert parse_number("") is None


def test_answers_equal_numeric_and_string():
    assert answers_equal("18.0", "18")
    assert answers_equal("$1,234.00", "1234")
    assert answers_equal("0.5", "\\frac{1}{2}")
    assert answers_equal("\\dfrac{3}{4}", "3/4")
    assert answers_equal("0.75", "\\frac34")
    assert answers_equal("18 dollars", "18")
    assert answers_equal("0.3333333", "\\frac{1}{3}")  # within rel_tol=1e-6
    assert not answers_equal("0.33", "\\frac{1}{3}")
    assert not answers_equal("1000001", "1000000")  # integers must match exactly
    assert not answers_equal("17", "18")
    assert answers_equal("\\frac{\\sqrt{3}}{2}", "\\dfrac{\\sqrt3}{2}")
    assert answers_equal("\\text{Evelyn}", "Evelyn")
    assert not answers_equal("Evelyn", "Briana")
    assert not answers_equal("x+1", "2")  # one side non-numeric -> string comparison
    assert not answers_equal("", "")


def test_extract_gold_answer_formats():
    gsm = "Janet sells 16 - 3 - 4 = <<16-3-4=9>>9 eggs.\nShe makes 9 * 2 = $<<9*2=18>>18.\n#### 18"
    assert extract_gold_answer(gsm) == "18"
    assert extract_gold_answer("...\n#### 1,234") == "1,234"
    assert answers_equal("1234", extract_gold_answer("...\n#### 1,234"))
    assert extract_gold_answer("Thus the result is $\\boxed{\\frac{14}{3}}$.") == "\\frac{14}{3}"
    assert extract_gold_answer("  \\frac{14}{3} ") == "\\frac{14}{3}"


def test_synthetic_reward():
    assert synthetic_reward([5, 9, 12], 12, parity_shaping=0.0) == (1.0, True)
    assert synthetic_reward([5, 9, 11], 12, parity_shaping=0.0) == (0.0, False)
    reward, ok = synthetic_reward([2, 4, 5, 12], 12)
    assert ok and reward == pytest.approx(1.0 + 0.25 * 0.75)
    assert synthetic_reward([], 12) == (0.0, False)


# ======================================================================================
# Advantages
# ======================================================================================

def test_group_advantages_normalised():
    adv = group_advantages([1.0, 0.0, 0.0, 1.0])
    assert not adv.degenerate
    assert adv.mean == pytest.approx(0.5) and adv.std == pytest.approx(0.5)
    assert adv.advantages == pytest.approx([1.0, -1.0, -1.0, 1.0], abs=1e-6)
    adv = group_advantages([1.0, 0.0, 0.0, 0.0])
    assert sum(adv.advantages) == pytest.approx(0.0, abs=1e-9)
    assert adv.advantages[0] > 0 > adv.advantages[1]
    std = (sum(a * a for a in adv.advantages) / 4) ** 0.5
    assert std == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("rewards", [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0], [0.7], []])
def test_group_advantages_degenerate_group_is_all_zero(rewards):
    adv = group_advantages(rewards)
    assert adv.degenerate
    assert adv.advantages == [0.0] * len(rewards)


# ======================================================================================
# Loaders and split safety
# ======================================================================================

def _fake_load_dataset(calls: list):
    def fn(name, config=None, split=None):
        calls.append((name, config, split))
        if name == "openai/gsm8k":
            return [{"question": f" q{i}? ", "answer": f"work {i}\n#### {i * 1000:,}"} for i in range(6)]
        if name == "HuggingFaceH4/MATH-500":
            return [{"problem": f"p{i}", "answer": f"\\frac{{{i}}}{{7}}", "solution": "s"} for i in range(5)]
        raise AssertionError(name)

    return fn


def test_load_gsm8k_splits_ids_and_gold():
    calls: list = []
    train = load_gsm8k("train", limit=4, load_dataset_fn=_fake_load_dataset(calls))
    test = load_gsm8k("test", offset=1, limit=2, load_dataset_fn=_fake_load_dataset(calls))
    assert calls == [("openai/gsm8k", "main", "train"), ("openai/gsm8k", "main", "test")]
    assert [t.task_id for t in train] == [f"gsm8k-train-{i}" for i in range(4)]
    assert [t.task_id for t in test] == ["gsm8k-test-1", "gsm8k-test-2"]
    assert train[3].question == "q3?" and train[3].answer == "3,000" and train[3].prompt == "q3?"
    assert answers_equal("3000", train[3].answer)
    assert all(t.is_train for t in train) and not any(t.is_train for t in test)
    assert_train_split(train)
    with pytest.raises(ValueError, match="not from a train split"):
        assert_train_split(train + test)
    with pytest.raises(ValueError):
        load_gsm8k("validation", load_dataset_fn=_fake_load_dataset(calls))
    with pytest.raises(TypeError):
        load_gsm8k()  # the split is mandatory


def test_load_gsm8k_shuffle_is_seeded_and_keeps_row_ids():
    a = load_gsm8k("train", limit=3, shuffle_seed=1, load_dataset_fn=_fake_load_dataset([]))
    b = load_gsm8k("train", limit=3, shuffle_seed=1, load_dataset_fn=_fake_load_dataset([]))
    full = load_gsm8k("train", shuffle_seed=1, load_dataset_fn=_fake_load_dataset([]))
    assert [t.task_id for t in a] == [t.task_id for t in b] == [t.task_id for t in full[:3]]
    assert sorted(t.task_id for t in full) == [f"gsm8k-train-{i}" for i in range(6)]
    for t in full:
        assert t.question == f"q{t.task_id.rsplit('-', 1)[1]}?"


def test_load_math500_is_evaluation_only():
    calls: list = []
    with pytest.raises(ValueError, match="evaluation-only"):
        load_math500("train", load_dataset_fn=_fake_load_dataset(calls))
    assert calls == []  # refused before touching the dataset
    with pytest.raises(TypeError):
        load_math500()  # the split is mandatory
    tasks = load_math500("test", load_dataset_fn=_fake_load_dataset(calls))
    assert calls == [("HuggingFaceH4/MATH-500", None, "test")]
    assert len(tasks) == 5 and tasks[2].answer == "\\frac{2}{7}" and tasks[2].task_id == "math500-test-2"
    assert not any(t.is_train for t in tasks)
    with pytest.raises(ValueError):
        assert_train_split(tasks)


def test_sample_group_refuses_eval_split_tasks(stub_tok):
    model = _ramble_model(stub_tok)
    task = Task(task_id="e0", question="Q:", answer="42", source="unit", split="test")
    with pytest.raises(ValueError, match="Refusing to sample"):
        sample_group(model, stub_tok, task, 2, max_new_tokens=4, kind="raw")
    group = sample_group(model, stub_tok, task, 2, max_new_tokens=4, kind="raw", allow_eval_split=True)
    assert len(group.rollouts) == 2


def test_load_jsonl_tasks_and_disjointness(tmp_path):
    path = tmp_path / "tasks.jsonl"
    rows = [
        {"prompt": "What is 6*7?", "answer": "42"},
        {"question": "What is 2+2?", "answer": "so\n#### 4", "id": "custom-id"},
        {"question": "Half?", "answer": "It is \\boxed{\\frac{1}{2}}."},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n", encoding="utf-8")
    with pytest.raises(TypeError):
        load_jsonl_tasks(path)  # the split is mandatory
    train = load_jsonl_tasks(path, "train")
    assert [t.answer for t in train] == ["42", "4", "\\frac{1}{2}"]
    assert [t.task_id for t in train] == ["tasks-train-0", "custom-id", "tasks-train-2"]
    assert train[0].question == "What is 6*7?" and all(t.is_train for t in train)
    held_out = load_jsonl_tasks(path, "test", limit=1, offset=2)
    assert len(held_out) == 1 and not held_out[0].is_train
    with pytest.raises(ValueError, match="same problem"):
        assert_disjoint_tasks(train, held_out)
    other = [Task("z", "A different question", "1", split="test")]
    assert_disjoint_tasks(train, other)
    with pytest.raises(ValueError, match="both the train and the eval"):
        assert_disjoint_tasks(train, [Task("custom-id", "Yet another", "1", split="test")])
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"question": "no answer"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bad.jsonl:1"):
        load_jsonl_tasks(bad, "train")


def test_module_import_does_not_import_datasets():
    code = "import sys; import cdwb.rollouts; assert 'datasets' not in sys.modules, 'datasets imported eagerly'"
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-2000:]


def test_make_synthetic_tasks():
    train = make_synthetic_tasks(5, "train", seed=3)
    again = make_synthetic_tasks(5, "train", seed=3)
    held = make_synthetic_tasks(5, "eval", seed=3)
    assert train == again
    assert all(t.is_synthetic and t.is_train and len(t.prompt_ids) == 8 for t in train)
    assert all(t.prompt_ids[2] == t.target_token and 10 <= t.target_token < 60 for t in train)
    assert all(t.answer == str(t.target_token) for t in train)
    assert [t.target_token for t in train] != [t.target_token for t in held]
    assert not any(t.is_train for t in held)
    assert len({t.task_id for t in train + held}) == 10


# ======================================================================================
# Prompts
# ======================================================================================

def test_build_base_prompt_layout_and_stops():
    spec = build_base_prompt("What is 6 times 7?")
    assert spec.kind == "base" and spec.add_special_tokens is True
    assert spec.stop_strings == BASE_STOP_STRINGS == (FEWSHOT_DELIMITER, "\n\nProblem:")
    assert spec.text.endswith("Problem: What is 6 times 7?\nSolution:")
    n_examples = len(R.DEFAULT_FEWSHOT)
    # every worked example ends with a boxed answer, then the delimiter line
    assert spec.text.count(f"}}.\n{FEWSHOT_DELIMITER}\n") == n_examples
    assert spec.text.count("\\boxed{") == n_examples + 1  # +1: the instruction mentions \boxed{}
    for question, solution in R.DEFAULT_FEWSHOT:
        gold = extract_last_boxed(solution)
        assert gold is not None and verify_response(solution, gold).correct
        assert question in spec.text
    # a completion that follows the few-shot format is cut at the delimiter and verified
    completion = " 6 * 7 = 42. The final answer is \\boxed{42}.\n[END]\n\nProblem: junk \\boxed{1}"
    assert verify_response(completion, "42", stop_strings=spec.stop_strings).correct
    # the prompt itself must not END with a stop string
    assert not any(spec.text.endswith(s) for s in spec.stop_strings)


def test_build_prompt_kinds_and_extra_stops(stub_tok):
    task = _train_task("Q: a")
    raw = build_prompt(task, stub_tok, "raw", stop_strings=("[END]",))
    assert raw.text == "Q: a" and raw.stop_strings == ("[END]",) and raw.kind == "raw"
    assert raw.encode(stub_tok) == stub_tok.encode("Q: a")
    base = build_prompt(task, None, "base", stop_strings=("[END]", "STOP"))
    assert base.stop_strings == BASE_STOP_STRINGS + ("STOP",)
    assert build_prompt("bare question", None, "base").text.endswith("Problem: bare question\nSolution:")
    with pytest.raises(ValueError):
        build_prompt(task, stub_tok, "auto")
    with pytest.raises(ValueError, match="apply_chat_template"):
        build_prompt(task, stub_tok, "chat")  # the stub has no chat template


# ======================================================================================
# Generation with the stub tokenizer (decode-based stop detection)
# ======================================================================================

def test_stub_tokenizer_is_the_documented_minimal_surface(stub_tok):
    public = {n for n in dir(stub_tok) if not n.startswith("_")}
    assert public == {"encode", "decode", "eos_token_id", "pad_token_id", "pieces", "index"}
    text = "Q:" + P_ANS + P_42 + "." + P_END
    assert stub_tok.decode(stub_tok.encode(text)) == text


def test_generate_group_truncates_at_stop_string_and_never_returns_the_ramble(stub_tok):
    model = _ramble_model(stub_tok)
    i = stub_tok.index
    task = _train_task("Q:", "42")
    group = sample_group(
        model, stub_tok, task, 12, max_new_tokens=24, kind="raw", stop_strings=BASE_STOP_STRINGS, seed=0, group_id=7
    )
    assert len(group.rollouts) == 12 and group.task_id == "t0" and group.group_id == 7
    prompt_ids = stub_tok.encode("Q:")
    seen = set()
    for k, r in enumerate(group.rollouts):
        _assert_unpadded(r, {0})
        assert r.finish_reason == "stop" and not r.truncated
        assert r.response_start == len(prompt_ids) == group.response_start and r.prompt_ids == prompt_ids
        # the response ends exactly with the token completing the first stop string
        assert r.response_ids[-1] == i[P_END] and len(r.response_ids) == 4
        assert r.response_ids[:1] == [i[P_ANS]] and r.response_ids[2] == i["."]
        assert i[P_7] not in r.response_ids and i[P_LOOP] not in r.response_ids
        assert "[END]" not in r.response_text and "boxed{7}" not in r.response_text
        correct = r.response_ids[1] == i[P_42]
        assert r.correct == correct and r.reward == float(correct)
        assert r.prediction == ("42" if correct else "41") and r.gold == "42"
        assert (r.task_id, r.group_id, r.rollout_idx) == ("t0", 7, k)
        seen.add(r.response_ids[1])
    assert seen == {i[P_42], i[P_41]}  # both branches sampled -> non-degenerate group
    assert not group.degenerate
    assert group.rewards == [r.reward for r in group.rollouts]
    assert group.advantages == [r.advantage for r in group.rollouts]
    assert group.advantages == pytest.approx(group_advantages(group.rewards).advantages)
    assert all((a > 0) == r.correct for a, r in zip(group.advantages, group.rollouts))
    assert group.pass_rate == pytest.approx(sum(group.rewards) / 12)


def test_no_stop_string_configured_documents_rambling_behaviour(stub_tok):
    # Same model, but no stop strings: generation runs into the invented problem until the token
    # budget; the rollout is flagged truncated and graded on the last (rambling) box -> wrong.
    model = _ramble_model(stub_tok, coin=False)
    group = sample_group(model, stub_tok, _train_task("Q:", "42"), 3, max_new_tokens=12, kind="raw", seed=0)
    for r in group.rollouts:
        _assert_unpadded(r, {0})
        assert r.truncated and r.finish_reason == "length" and r.response_len == 12
        assert "\\boxed{42}" in r.response_text and "\\boxed{7}" in r.response_text
        assert r.prediction == "7" and not r.correct and r.reward == 0.0
    assert group.degenerate and group.advantages == [0.0, 0.0, 0.0]
    # ... while the same generated text IS correct once the stop strings are applied
    assert verify_response(group.rollouts[0].response_text, "42", stop_strings=BASE_STOP_STRINGS).correct


def test_stop_string_completed_inside_a_longer_token(stub_tok):
    # ' [END]xyz' is one token containing the stop string plus extra characters: the token is kept
    # (the cut is at a token boundary), the text is cut before the stop string.
    model = _ramble_model(stub_tok)
    i = stub_tok.index
    rollouts = generate_group(
        model, stub_tok, build_prompt("Q: c", stub_tok, "raw", stop_strings=("[END]",)), 2, max_new_tokens=10, seed=0
    )
    for r in rollouts:
        assert r.response_ids == [i[P_END_OVERRUN]] and r.finish_reason == "stop"
        assert r.response_text == " "


@pytest.mark.parametrize("pad_token_id", [1, None])
def test_generate_group_truncates_at_eos_with_no_padding_left(pad_token_id):
    tok = PieceTokenizer(pad_token_id=pad_token_id)  # None -> generate() pads with the EOS id
    model = _eos_model(tok)
    i = tok.index
    rollouts = generate_group(model, tok, build_prompt("Q:", tok, "raw"), 16, max_new_tokens=16, seed=1)
    short, long = [i[P_DONE], 0], [i[P_ANS], i[P_42], i["."], 0]
    lengths = set()
    for r in rollouts:
        _assert_unpadded(r, {0})
        assert r.finish_reason == "eos" and not r.truncated
        assert r.response_ids in (short, long)
        assert 1 not in r.response_ids  # no pad token
        assert r.seq_len == r.response_start + len(r.response_ids)
        assert r.response_text == (" Done" if r.response_ids == short else " The answer is \\boxed{42}.")
        lengths.add(r.response_len)
    assert lengths == {2, 4}  # rows of different length came out of one padded batch


def test_generate_group_length_truncation_flag_and_chunking(stub_tok):
    model = _eos_model(stub_tok)
    # budget of 1 token: nothing can finish
    rollouts = generate_group(model, stub_tok, build_prompt("Q:", stub_tok, "raw"), 5, max_new_tokens=1, seed=0, batch_size=2)
    assert len(rollouts) == 5 and [r.rollout_idx for r in rollouts] == list(range(5))
    assert all(r.truncated and r.finish_reason == "length" and r.response_len == 1 for r in rollouts)
    assert generate_group(model, stub_tok, build_prompt("Q:", stub_tok, "raw"), 0, max_new_tokens=4) == []


def test_generation_is_seeded_and_restores_training_mode(stub_tok):
    model = _eos_model(stub_tok)
    model.train()
    spec = build_prompt("Q:", stub_tok, "raw")
    a = generate_group(model, stub_tok, spec, 8, max_new_tokens=8, seed=5)
    assert model.training
    b = generate_group(model, stub_tok, spec, 8, max_new_tokens=8, seed=5)
    assert [r.response_ids for r in a] == [r.response_ids for r in b]
    model.eval()
    generate_group(model, stub_tok, spec, 2, max_new_tokens=8, seed=5)
    assert not model.training


def test_model_generation_config_cannot_silently_change_sampling(stub_tok):
    # A checkpoint's generation_config (e.g. Qwen chat: top_k=20) fills in every option the caller
    # leaves unset.  The first branch is ~73% likely (logit gap 1.0), so top_k=1 from the config
    # would make sampling deterministic; we must still see both branches.
    model = _eos_model(stub_tok, logit_gap=1.0)
    ids = torch.tensor([stub_tok.encode("Q:")] * 24)
    model.generation_config.top_k = 1
    torch.manual_seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        leaked = model.generate(input_ids=ids, do_sample=True, max_new_tokens=1, eos_token_id=None, pad_token_id=None)
    assert len(set(leaked[:, -1].tolist())) == 1  # the hazard is real: plain generate() collapses
    model.generation_config.repetition_penalty = 1.3
    model.generation_config.max_new_tokens = 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rollouts = generate_group(model, stub_tok, build_prompt("Q:", stub_tok, "raw"), 24, max_new_tokens=8, seed=0)
    assert {r.response_len for r in rollouts} == {2, 4}
    assert all(r.finish_reason == "eos" for r in rollouts)


def test_resolve_eos_token_ids_union(stub_tok):
    model = _eos_model(stub_tok)
    assert resolve_eos_token_ids(model, stub_tok) == [0]
    model.generation_config.eos_token_id = [5, 0]
    assert resolve_eos_token_ids(model, stub_tok, extra=9) == [9, 0, 5]
    assert resolve_eos_token_ids(None, None) == []


def test_base_prompt_end_to_end_with_stub_tokenizer(stub_tok):
    # Full "base model" path: few-shot prompt (ends with 'Solution:'), BASE_STOP_STRINGS, verify.
    model = _ramble_model(stub_tok)
    task = _train_task("What is 6 times 7?", "42")
    group = sample_group(model, stub_tok, task, 8, max_new_tokens=16, kind="base", seed=2)
    prompt_len = len(build_prompt(task, stub_tok, "base").encode(stub_tok))
    for r in group.rollouts:
        _assert_unpadded(r, {0})
        assert r.response_start == prompt_len and r.finish_reason == "stop" and r.response_len == 4
        assert r.prediction in ("42", "41") and r.correct == (r.prediction == "42")
        assert r.response_text.endswith(".\n")
    assert {r.prediction for r in group.rollouts} == {"42", "41"}


def test_collect_groups_stopping_rules_and_signal_rollouts(stub_tok):
    model = _ramble_model(stub_tok)
    tasks = [_train_task("Q:", "42", f"t{k}") for k in range(10)]
    kwargs = dict(group_size=4, max_new_tokens=12, kind="raw", stop_strings=BASE_STOP_STRINGS, seed=0)
    seen: list[int] = []
    groups = collect_groups(model, stub_tok, tasks, num_groups=3, on_group=lambda g: seen.append(g.group_id), **kwargs)
    assert [g.group_id for g in groups] == [0, 1, 2] == seen
    assert [g.task_id for g in groups] == ["t0", "t1", "t2"]
    again = collect_groups(model, stub_tok, tasks, num_groups=3, **kwargs)
    assert [[r.response_ids for r in g.rollouts] for g in again] == [[r.response_ids for r in g.rollouts] for g in groups]
    # stop on the amount of usable signal; degenerate groups are returned too, but carry none
    groups = collect_groups(model, stub_tok, tasks, min_signal_rollouts=6, first_group_id=100, **kwargs)
    signal = signal_rollouts(groups)
    assert len(signal) >= 6 and groups[0].group_id == 100
    assert len(signal_rollouts(groups[:-1])) < 6  # stopped as soon as the target was reached
    assert all(r.advantage != 0.0 for r in signal)
    assert len(signal) == sum(len(g.rollouts) for g in groups if not g.degenerate)
    # a model that is always right gives only degenerate groups: tasks run out, zero signal
    sure = _ramble_model(stub_tok, coin=False)
    groups = collect_groups(sure, stub_tok, tasks, min_signal_rollouts=6, **kwargs)
    assert len(groups) == len(tasks) and all(g.degenerate for g in groups) and signal_rollouts(groups) == []
    assert summarize_groups(groups)["frac_degenerate"] == 1.0 and summarize_groups(groups)["pass_rate"] == 1.0
    with pytest.raises(ValueError, match="Refusing to sample"):
        collect_groups(model, stub_tok, [Task("e", "Q:", "42", split="test")], num_groups=1, **kwargs)


# ======================================================================================
# Greedy evaluation
# ======================================================================================

def test_evaluate_per_task_correctness_aligned_with_task_order(stub_tok):
    model = _ramble_model(stub_tok)
    tasks = [
        Task("e-b", "Longer question ending in b", "42", split="test"),  # model answers 41 -> wrong
        Task("e-a", "Q: a", "42", split="test"),  # model answers 42 -> right
        Task("e-c", "Q, medium c", "7", split="test"),  # ' [END]xyz' immediately -> no answer
        Task("e-a2", "Another fairly long question that ends in a", "42", split="test"),
        Task("e-a3", "a", "41", split="test"),  # model answers 42, gold 41 -> wrong
    ]
    result = evaluate(model, stub_tok, tasks, max_new_tokens=12, kind="raw", batch_size=2, stop_strings=("[END]", " blah"))
    assert result.task_ids == ["e-b", "e-a", "e-c", "e-a2", "e-a3"]
    assert result.correct == [False, True, False, True, False]
    assert result.predictions == ["41", "42", None, "42", "42"]
    assert result.n == 5 and result.n_correct == 2 and result.accuracy == pytest.approx(0.4)
    assert result.truncated == [False] * 5 and result.frac_truncated == 0.0
    assert result.frac_no_answer == pytest.approx(0.2)
    assert result.response_lens == [3, 3, 1, 3, 3]  # box, '.', token completing '[END]'
    assert result.response_texts[1] == " \\boxed{42}.\n"
    json.dumps(result.to_dict(include_texts=True))  # serialisable
    again = evaluate(model, stub_tok, tasks, max_new_tokens=12, kind="raw", batch_size=2, stop_strings=("[END]", " blah"))
    assert again == result  # deterministic
    empty = evaluate(model, stub_tok, [], max_new_tokens=4)
    assert empty.n == 0 and empty.accuracy == 0.0 and empty.correct == []


def test_evaluate_left_padding_matches_unbatched_decoding_on_a_random_model(stub_tok):
    # An un-rigged random model attends to the whole context, so wrong padding / masking changes
    # its greedy output.  Batched (left-padded) decoding must equal one-prompt-at-a-time decoding.
    model = _tiny_model(len(stub_tok), seed=11)
    model.train()
    questions = ["a", "Q: what is b", "A much longer question about marbles and trains, c", "mid length d?", "ee"]
    tasks = [Task(f"p{k}", q, "1", split="test") for k, q in enumerate(questions)]
    lens = {len(stub_tok.encode(q)) for q in questions}
    assert len(lens) == len(questions)  # padding is really exercised
    single = evaluate(model, stub_tok, tasks, max_new_tokens=10, kind="raw", batch_size=1)
    batched = evaluate(model, stub_tok, tasks, max_new_tokens=10, kind="raw", batch_size=5)
    pairs = evaluate(model, stub_tok, tasks, max_new_tokens=10, kind="raw", batch_size=2)
    assert single.response_texts == batched.response_texts == pairs.response_texts
    assert single.response_lens == batched.response_lens
    assert len(set(single.response_texts)) > 1  # outputs depend on the prompt (test is not vacuous)
    assert model.training  # mode restored
    # greedy evaluation must not consume or depend on the global RNG
    torch.manual_seed(123)
    before = torch.random.get_rng_state()
    evaluate(model, stub_tok, tasks[:2], max_new_tokens=4, kind="raw", batch_size=2)
    assert torch.equal(before, torch.random.get_rng_state())


def test_evaluate_ignores_model_sampling_config(stub_tok):
    model = _eos_model(stub_tok)
    model.generation_config.do_sample = True
    model.generation_config.temperature = 5.0
    tasks = [Task("x", "Q:", "42", split="test")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        runs = [evaluate(model, stub_tok, tasks, max_new_tokens=8, kind="raw").response_texts for _ in range(4)]
    assert all(r == runs[0] for r in runs)


# ======================================================================================
# Synthetic (tokenizer-free) path: same structures as the real path
# ======================================================================================

def test_synthetic_group_has_same_structure_as_real_path():
    model = _tiny_model(128, seed=3, hidden_size=64)
    task = make_synthetic_tasks(1, "train", seed=0)[0]
    group = sample_group(model, None, task, 6, max_new_tokens=20, seed=0, group_id=3)
    assert isinstance(group, R.RolloutGroup) and len(group.rollouts) == 6
    for k, r in enumerate(group.rollouts):
        assert isinstance(r, Rollout)
        assert tuple(r.input_ids.shape) == (1, 8 + 20) and r.response_start == 8
        assert r.prompt_ids == list(task.prompt_ids)
        assert r.truncated and r.finish_reason == "length"  # no EOS configured: fixed length
        expected_reward, expected_ok = synthetic_reward(r.response_ids, task.target_token)
        assert r.reward == pytest.approx(expected_reward) and r.correct == expected_ok
        assert r.response_text == " ".join(str(t) for t in r.response_ids)
        assert (r.task_id, r.group_id, r.rollout_idx, r.gold) == (task.task_id, 3, k, task.answer)
    assert group.advantages == pytest.approx(group_advantages(group.rewards).advantages)
    assert len({tuple(r.response_ids) for r in group.rollouts}) > 1
    # fields are the same set as for a real rollout
    real = Rollout(input_ids=torch.zeros(1, 3, dtype=torch.long), response_start=1)
    assert set(vars(real)) == set(vars(group.rollouts[0]))


def test_synthetic_group_with_eos_is_truncated_and_unpadded():
    model = _tiny_model(128, seed=3, hidden_size=64)
    task = make_synthetic_tasks(1, "train", seed=0)[0]
    eos_ids = list(range(100, 128))  # many EOS ids so a random model terminates at varied lengths
    group = sample_group(model, None, task, 16, max_new_tokens=40, seed=0, eos_token_ids=eos_ids)
    reasons = {r.finish_reason for r in group.rollouts}
    assert "eos" in reasons
    assert len({r.seq_len for r in group.rollouts}) > 1
    for r in group.rollouts:
        _assert_unpadded(r, set(eos_ids))
        scored = [t for t in r.response_ids if t not in eos_ids]
        assert r.reward == pytest.approx(synthetic_reward(scored, task.target_token)[0])


def test_synthetic_evaluate_and_split_guard():
    model = _tiny_model(128, seed=3, hidden_size=64)
    held = make_synthetic_tasks(6, "eval", seed=1)
    result = evaluate(model, None, held, max_new_tokens=12, batch_size=4)
    assert result.task_ids == [t.task_id for t in held] and result.n == 6
    assert len(result.correct) == 6 and all(isinstance(c, bool) for c in result.correct)
    assert result.accuracy == pytest.approx(sum(result.correct) / 6)
    assert result == evaluate(model, None, held, max_new_tokens=12, batch_size=4)
    for task, ok, text in zip(held, result.correct, result.response_texts):
        assert ok == (str(task.target_token) in text.split())
    with pytest.raises(ValueError, match="Refusing to sample"):
        sample_group(model, None, held[0], 2, max_new_tokens=4)
    with pytest.raises(ValueError, match="cannot mix"):
        evaluate(model, None, held[:1] + [Task("r", "Q:", "1", split="test")], max_new_tokens=4)
    with pytest.raises(ValueError, match="tokenizer is required"):
        evaluate(model, None, [Task("r", "Q:", "1", split="test")], max_new_tokens=4)


# ======================================================================================
# Persistence and statistics
# ======================================================================================

def test_rollout_jsonl_round_trip_with_meta(stub_tok, tmp_path):
    model = _ramble_model(stub_tok)
    groups = [
        sample_group(
            model, stub_tok, _train_task("Q:", "42", f"t{g}"), 4, max_new_tokens=12, kind="raw",
            stop_strings=BASE_STOP_STRINGS, seed=g, group_id=g,
        )
        for g in range(3)
    ]
    path = tmp_path / "sub" / "rollouts.jsonl"
    meta = {"model": "tiny-random", "sampling": {"temperature": 1.0, "top_p": 1.0, "top_k": 0}}
    assert write_rollouts_jsonl(path, groups, meta=meta) == 12
    assert read_rollouts_meta(path) == meta
    loaded = read_rollouts_jsonl(path)
    original = [r for g in groups for r in g.rollouts]
    assert len(loaded) == 12
    for a, b in zip(original, loaded):
        assert torch.equal(a.input_ids, b.input_ids) and b.input_ids.dtype == torch.long
        assert tuple(b.input_ids.shape) == (1, a.seq_len)
        assert a.to_record() == b.to_record()
        assert (a.response_start, a.reward, a.advantage, a.truncated) == (b.response_start, b.reward, b.advantage, b.truncated)
    record = json.loads(path.read_text(encoding="utf-8").splitlines()[1])
    assert {"task_id", "group_id", "prompt_ids", "response_ids", "reward", "advantage", "truncated"} <= set(record)
    regrouped = regroup_rollouts(loaded)
    assert [(g.task_id, g.group_id, len(g.rollouts)) for g in regrouped] == [(f"t{g}", g, 4) for g in range(3)]
    for g_old, g_new in zip(groups, regrouped):
        assert g_new.rewards == g_old.rewards and g_new.advantages == g_old.advantages
        assert g_new.degenerate == g_old.degenerate
    assert len(read_rollouts_jsonl(path, limit=5)) == 5
    # appending keeps the single meta line; flat rollouts are accepted too
    assert write_rollouts_jsonl(path, original[:2], meta={"other": 1}, append=True) == 2
    assert len(read_rollouts_jsonl(path)) == 14 and read_rollouts_meta(path) == meta
    # a file without meta, and a malformed record
    plain = tmp_path / "plain.jsonl"
    write_rollouts_jsonl(plain, original[:1])
    assert read_rollouts_meta(plain) == {} and len(read_rollouts_jsonl(plain)) == 1
    plain.write_text(json.dumps({"task_id": "x", "group_id": 0}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="plain.jsonl:1"):
        read_rollouts_jsonl(plain)


def _manual_rollout(n_prompt: int, n_resp: int, reason: str, reward: float = 0.0, group_id: int = 0) -> Rollout:
    return Rollout(
        input_ids=torch.arange(n_prompt + n_resp).unsqueeze(0),
        response_start=n_prompt,
        truncated=reason == "length",
        finish_reason=reason,
        reward=reward,
        correct=reward >= 1.0,
        prediction="1" if reward >= 1.0 else None,
        group_id=group_id,
    )


def test_length_stats_and_group_summary():
    rs = [
        _manual_rollout(5, 2, "eos", 1.0, 0),
        _manual_rollout(5, 4, "stop", 0.0, 0),
        _manual_rollout(5, 12, "length", 0.0, 1),
        _manual_rollout(5, 6, "eos", 0.0, 1),
    ]
    stats = length_stats(rs)
    assert stats["n"] == 4
    assert stats["response_len_mean"] == pytest.approx(6.0)
    assert stats["response_len_median"] == pytest.approx(5.0)
    assert stats["response_len_max"] == 12 and stats["response_len_min"] == 2
    assert stats["seq_len_max"] == 17 and stats["seq_len_mean"] == pytest.approx(11.0)
    assert stats["frac_truncated"] == pytest.approx(0.25)
    assert stats["frac_eos"] == pytest.approx(0.5) and stats["frac_stop"] == pytest.approx(0.25)
    assert length_stats([])["n"] == 0 and length_stats([])["frac_truncated"] == 0.0
    groups = regroup_rollouts(rs)
    assert [g.degenerate for g in groups] == [False, True]
    assert length_stats(groups) == stats
    summary = summarize_groups(groups)
    assert summary["n_groups"] == 2 and summary["n_rollouts"] == 4
    assert summary["frac_degenerate"] == pytest.approx(0.5)
    assert summary["mean_reward"] == pytest.approx(0.25) and summary["pass_rate"] == pytest.approx(0.25)
    assert summary["frac_no_answer"] == pytest.approx(0.75)
    assert summary["frac_truncated"] == pytest.approx(0.25)
    assert summarize_groups([])["n_groups"] == 0


# ======================================================================================
# Real HuggingFace tokenizer path (in-memory byte-level BPE): HF StopStringCriteria + chat template
# ======================================================================================

CHAT_TEMPLATE = (
    "{%- for message in messages %}"
    "{{ '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}"
    "{{ '<|im_start|>assistant\\n' }}"
    "{%- if enable_thinking is defined and enable_thinking is false %}"
    "{{ '<think>\\n\\n</think>\\n\\n' }}"
    "{%- endif %}"
    "{%- endif %}"
)


@pytest.fixture(scope="module")
def hf_tok() -> PreTrainedTokenizerFast:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    corpus = ["Problem: what is 6 times 7?\nSolution: The answer is \\boxed{42}.\n[END]\n"] * 50
    corpus += ["Tom has marbles and the train travels miles"] * 20
    trainer = trainers.BpeTrainer(
        vocab_size=256 + 3 + 40,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        show_progress=False,
    )
    tok.train_from_iterator(corpus, trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    fast.chat_template = CHAT_TEMPLATE
    return fast


def _scripted_model(tok: PreTrainedTokenizerFast, scripts: dict[str, tuple[str, int | None]]) -> Qwen2ForCausalLM:
    """Rig a tiny model so that after a prompt ending in ``key`` it writes the script text and then
    either the given terminal token id or (None) the letter 'z' forever."""
    model = _tiny_model(len(tok))
    z = tok.encode("z", add_special_tokens=False)[0]
    transitions: dict[int, list[int]] = {}
    for prompt_tail, (text, terminal) in scripts.items():
        chain = [tok.encode(prompt_tail, add_special_tokens=False)[-1]] + tok.encode(text, add_special_tokens=False)
        assert len(set(chain)) == len(chain) and z not in chain, "script must be a simple path"
        for cur, nxt in zip(chain[:-1], chain[1:]):
            assert cur not in transitions
            transitions[cur] = [nxt]
        transitions[chain[-1]] = [z if terminal is None else terminal]
    _rig_markov(model, transitions, default_next=z)
    return model


def test_hf_stop_string_criteria_path_multi_token_stop(hf_tok):
    stop = "[END]"
    assert len(hf_tok.encode(stop, add_special_tokens=False)) > 1  # the stop string spans several tokens
    assert isinstance(R._make_stop_criterion(hf_tok, (stop,), 0, "auto"), StopStringCriteria)
    assert isinstance(R._make_stop_criterion(hf_tok, (stop,), 0, "hf"), StopStringCriteria)
    script = " \\boxed{42}.\n[END]"
    model = _scripted_model(hf_tok, {"Q:": (script, None)})
    task = _train_task("Q:", "42")
    script_ids = hf_tok.encode(script, add_special_tokens=False)
    for impl in ("auto", "hf", "decode"):
        group = sample_group(
            model, hf_tok, task, 3, max_new_tokens=40, kind="raw", stop_strings=(stop,), seed=0, stop_impl=impl
        )
        for r in group.rollouts:
            _assert_unpadded(r, {hf_tok.eos_token_id})
            assert r.response_ids == script_ids, impl  # cut exactly at the end of the stop string
            assert r.finish_reason == "stop" and not r.truncated
            assert r.response_text == " \\boxed{42}.\n" and r.correct and r.prediction == "42"
        assert group.degenerate  # all correct -> no variance
    # without the stop string the same model runs to the budget
    group = sample_group(model, hf_tok, task, 2, max_new_tokens=20, kind="raw", seed=0)
    assert all(r.truncated and r.response_len == 20 for r in group.rollouts)
    with pytest.raises(RuntimeError):
        R._make_stop_criterion(PieceTokenizer(), (stop,), 0, "hf")  # not an HF tokenizer


def test_text_based_cut_backs_up_a_stop_criterion_that_never_fires(hf_tok, monkeypatch):
    # If the in-loop criterion misses the stop string, generation runs on, but the returned tokens
    # and text must still be cut at the first stop string.
    class _NeverFires:
        def __call__(self, input_ids, scores, **kwargs):
            return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)

    monkeypatch.setattr(R, "_make_stop_criterion", lambda *a, **k: _NeverFires())
    script = " \\boxed{42}.\n[END]"
    model = _scripted_model(hf_tok, {"Q:": (script, None)})
    group = sample_group(model, hf_tok, _train_task("Q:", "42"), 2, max_new_tokens=30, kind="raw", stop_strings=("[END]",), seed=0)
    for r in group.rollouts:
        assert r.response_ids == hf_tok.encode(script, add_special_tokens=False)
        assert r.finish_reason == "stop" and r.correct and "[END]" not in r.response_text


def test_build_chat_prompt_and_thinking_switch(hf_tok):
    default = build_chat_prompt(hf_tok, "What is 6 times 7?")
    assert default.kind == "chat" and default.stop_strings == () and default.add_special_tokens is False
    assert default.text.startswith("<|im_start|>user\n") and default.text.endswith("<|im_start|>assistant\n")
    assert "What is 6 times 7?" in default.text and "\\boxed{}" in default.text
    off = build_chat_prompt(hf_tok, "What is 6 times 7?", enable_thinking=False)
    on = build_chat_prompt(hf_tok, "What is 6 times 7?", enable_thinking=True)
    assert off.text == default.text + "<think>\n\n</think>\n\n"
    assert on.text == default.text
    with_system = build_chat_prompt(hf_tok, "Q", system_prompt="Be brief.")
    assert with_system.text.startswith("<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\n")
    # control tokens written by the template are encoded as single special tokens
    ids = default.encode(hf_tok)
    im_start = hf_tok.convert_tokens_to_ids("<|im_start|>")
    assert ids[0] == im_start and ids.count(im_start) == 2
    assert build_prompt(_train_task("What is 6 times 7?"), hf_tok, "chat", enable_thinking=False) == off


def test_enable_thinking_on_template_without_support_warns(hf_tok):
    saved = hf_tok.chat_template
    try:
        hf_tok.chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"
        with pytest.warns(UserWarning, match="no effect"):
            build_chat_prompt(hf_tok, "Q", enable_thinking=False)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            build_chat_prompt(hf_tok, "Q")  # no request -> no warning
        hf_tok.chat_template = None
        with pytest.raises(ValueError, match="chat_template"):
            build_chat_prompt(hf_tok, "Q")
    finally:
        hf_tok.chat_template = saved


def test_chat_generation_and_eval_end_at_eos_with_hf_tokenizer(hf_tok):
    eos = hf_tok.eos_token_id
    assert eos != hf_tok.pad_token_id
    answer = " \\boxed{42}"
    # with thinking disabled the prompt ends in '</think>\n\n'; the "assistant" then answers and
    # emits <|im_end|>
    tail = build_chat_prompt(hf_tok, "x", enable_thinking=False).text[-12:]
    model = _scripted_model(hf_tok, {tail: (answer, eos)})
    task = _train_task("What is 6 times 7?", "42")
    group = sample_group(model, hf_tok, task, 3, max_new_tokens=30, kind="chat", enable_thinking=False, seed=0)
    answer_ids = hf_tok.encode(answer, add_special_tokens=False)
    for r in group.rollouts:
        _assert_unpadded(r, {eos})
        assert r.response_ids == answer_ids + [eos] and r.finish_reason == "eos"
        assert r.response_text == answer and r.correct  # special tokens skipped in the text
    tasks = [
        Task("c0", "What is 6 times 7?", "42", split="test"),
        Task("c1", "A considerably longer question whose gold answer is different?", "41", split="test"),
        Task("c2", "Short?", "42.0", split="test"),
    ]
    result = evaluate(model, hf_tok, tasks, max_new_tokens=30, kind="chat", enable_thinking=False, batch_size=3)
    assert result.correct == [True, False, True] and result.predictions == ["42", "42", "42"]
    assert result.response_lens == [len(answer_ids) + 1] * 3 and result.truncated == [False] * 3


@pytest.mark.parametrize("impl", ["hf", "decode"])
def test_base_stop_strings_fire_at_the_first_completing_token_on_bpe_ids(hf_tok, impl):
    # Feed a completion token by token (as generate() does) and check that the recorded firing
    # step is exactly the first prefix whose decoded text contains a stop string.  The second case
    # ('\n\nProblem:') contains a repeated '\n' token and ends with ':' like the prompt does.
    for completion in (" \\boxed{42}.\n[END]\n\nProblem: junk", " \\boxed{41}.\n\nProblem: junk [END]"):
        prompt_ids = build_base_prompt("What is 6 times 7?").encode(hf_tok)
        resp = hf_tok.encode(completion, add_special_tokens=False)
        expected = next(
            k for k in range(1, len(resp) + 1)
            if any(s in hf_tok.decode(resp[:k], skip_special_tokens=True) for s in BASE_STOP_STRINGS)
        )
        assert 1 < expected < len(resp)
        crit = R._make_stop_criterion(hf_tok, BASE_STOP_STRINGS, len(prompt_ids), impl)
        recorder = R._RecordingStop(crit, batch_size=2)
        for k in range(1, len(resp) + 1):
            # row 0: the completion; row 1: a control that never contains a stop string
            ids = torch.tensor([prompt_ids + resp[:k], prompt_ids + [resp[0]] * k])
            recorder(ids, None)
        assert recorder.first_len.tolist() == [len(prompt_ids) + expected, -1]
        assert R._stop_token_cut(hf_tok, resp, BASE_STOP_STRINGS) == expected
        assert R._stop_token_cut(hf_tok, resp[: expected - 1], BASE_STOP_STRINGS) is None


def test_base_prompt_end_to_end_with_hf_tokenizer(hf_tok):
    script = " \\boxed{42}.\n[END]"
    model = _scripted_model(hf_tok, {"Solution:": (script, None)})
    task = _train_task("What is 6 times 7?", "42")
    group = sample_group(model, hf_tok, task, 2, max_new_tokens=40, kind="base", seed=0)
    spec = build_prompt(task, hf_tok, "base")
    for r in group.rollouts:
        assert r.prompt_ids == spec.encode(hf_tok)
        assert r.response_ids == hf_tok.encode(script, add_special_tokens=False)
        assert r.finish_reason == "stop" and r.correct and r.response_text == " \\boxed{42}.\n"
    held_out = [Task("h0", "What is 6 times 7?", "42", split="test"), Task("h1", "Something else entirely?", "43", split="test")]
    result = evaluate(model, hf_tok, held_out, max_new_tokens=40, kind="base", batch_size=2)
    assert result.correct == [True, False] and result.truncated == [False, False]


def test_auto_falls_back_to_decode_criterion_when_hf_self_test_fails(hf_tok, monkeypatch):
    monkeypatch.setattr(R, "_hf_stop_criteria", lambda tokenizer, stop_strings: None)
    with pytest.warns(UserWarning, match="falling back"):
        crit = R._make_stop_criterion(hf_tok, ("[END]",), 0, "auto")
    assert isinstance(crit, R._DecodeStopCriteria)
    with pytest.raises(RuntimeError, match="self-test"):
        R._make_stop_criterion(hf_tok, ("[END]",), 0, "hf")
    with pytest.raises(ValueError):
        R._make_stop_criterion(hf_tok, ("[END]",), 0, "bogus")


def test_fast_decode_greedy_parity_and_left_padding(hf_tok):
    torch.manual_seed(17)
    cfg = Qwen2Config(
        vocab_size=len(hf_tok), hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    saved_side = getattr(hf_tok, "padding_side", "right")
    hf_tok.padding_side = "right"  # _generate_token_batch must still left-pad internally
    try:
        tasks = [
            Task("fd0", "Short?", "42", split="test"),
            Task("fd1", "A much longer arithmetic question with extra words to force padding?", "7", split="test"),
            Task("fd2", "Medium length question here?", "11", split="test"),
        ]
        res_std = evaluate(model, hf_tok, tasks, max_new_tokens=10, kind="base", batch_size=3, fast_decode=False)
        res_fast = evaluate(model, hf_tok, tasks, max_new_tokens=10, kind="base", batch_size=3, fast_decode=True)
        assert res_fast.correct == res_std.correct
        assert res_fast.predictions == res_std.predictions
        assert res_fast.response_lens == res_std.response_lens
        assert res_fast.response_texts == res_std.response_texts

        # Also verify real HF static cache matches dynamic cache bit-for-bit on left-padded inputs.
        prompts = [build_prompt(t, hf_tok, "base").encode(hf_tok) for t in tasks]
        max_len = max(len(p) for p in prompts)
        pad = hf_tok.pad_token_id if hf_tok.pad_token_id is not None else 0
        ids = torch.full((len(prompts), max_len), pad, dtype=torch.long)
        mask = torch.zeros((len(prompts), max_len), dtype=torch.long)
        for r, p in enumerate(prompts):
            ids[r, max_len - len(p) :] = torch.tensor(p, dtype=torch.long)
            mask[r, max_len - len(p) :] = 1
        with torch.no_grad():
            out_dyn = model.generate(
                input_ids=ids, attention_mask=mask, max_new_tokens=10,
                do_sample=False, use_cache=True, pad_token_id=pad,
            )
            out_sta = model.generate(
                input_ids=ids, attention_mask=mask, max_new_tokens=10,
                do_sample=False, use_cache=True, pad_token_id=pad,
                cache_implementation="static",
                max_cache_len=R._bucket_cache_len(max_len + 10),
            )
        assert torch.equal(out_dyn, out_sta)

        # Synthetic and real sample_group parity with fast_decode=True vs False.
        train_task = _train_task("What is 2 + 2?", "4")
        g_std = sample_group(model, hf_tok, train_task, 2, max_new_tokens=8, kind="base", seed=7, fast_decode=False)
        g_fast = sample_group(model, hf_tok, train_task, 2, max_new_tokens=8, kind="base", seed=7, fast_decode=True)
        assert [r.response_ids for r in g_fast.rollouts] == [r.response_ids for r in g_std.rollouts]

        synth_task = Task("s0", "", "12", source="synthetic", split="train", prompt_ids=(2, 3, 12, 5, 6), target_token=12)
        sg_std = sample_group(model, None, synth_task, 2, max_new_tokens=8, seed=9, fast_decode=False)
        sg_fast = sample_group(model, None, synth_task, 2, max_new_tokens=8, seed=9, fast_decode=True)
        assert [r.response_ids for r in sg_fast.rollouts] == [r.response_ids for r in sg_std.rollouts]
    finally:
        hf_tok.padding_side = saved_side


def test_fast_decode_cuda_static_cache_and_fallback(monkeypatch, capsys):
    torch.manual_seed(23)
    cfg = Qwen2Config(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
    )
    prompts = [[5, 6, 7], [8, 9, 10, 11, 12]]

    # Reference output on CPU dynamic cache
    model_ok = Qwen2ForCausalLM(cfg).eval()
    ref_raws = R._generate_token_batch(model_ok, prompts, max_new_tokens=6, do_sample=False, pad_token_id=0, fast_decode=False)

    # Case A: simulated CUDA device with working static cache
    seen_kwargs: list[dict[str, object]] = []
    orig_generate_ok = model_ok.generate

    def _wrapped_generate_ok(*args, **kwargs):
        seen_kwargs.append(dict(kwargs))
        # Confirm left-padding on row 0 (shorter prompt) and right-alignment of real tokens
        mask = kwargs["attention_mask"]
        assert mask[0, 0].item() == 0 and mask[0, -1].item() == 1
        assert mask[1, 0].item() == 1 and mask[1, -1].item() == 1
        return orig_generate_ok(*args, **kwargs)

    # Keep tensors on CPU while making _generate_token_batch see a CUDA device type
    class _FakeCudaDevice:
        type = "cuda"

    orig_to = torch.Tensor.to

    def _cpu_safe_to(self, *args, **kwargs):
        if args and isinstance(args[0], _FakeCudaDevice):
            return self
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(R, "_model_device", lambda _m: _FakeCudaDevice())
    monkeypatch.setattr(torch.Tensor, "to", _cpu_safe_to)
    monkeypatch.setattr(model_ok, "generate", _wrapped_generate_ok)

    fast_raws_1 = R._generate_token_batch(model_ok, prompts, max_new_tokens=6, do_sample=False, pad_token_id=0, fast_decode=True)
    fast_raws_2 = R._generate_token_batch(model_ok, prompts, max_new_tokens=6, do_sample=False, pad_token_id=0, fast_decode=True)
    assert [r.response_ids for r in fast_raws_1] == [r.response_ids for r in ref_raws]
    assert [r.response_ids for r in fast_raws_2] == [r.response_ids for r in ref_raws]
    assert len(seen_kwargs) == 2
    for kw in seen_kwargs:
        assert kw.get("cache_implementation") == "static"
        assert kw.get("use_cache") is True
        assert kw.get("max_cache_len") == 256
    out_log = capsys.readouterr().out
    assert out_log.count("[fast-decode] active:") == 1

    # Case B: simulated CUDA failure on static cache -> clean one-time fallback to dynamic cache
    model_fb = Qwen2ForCausalLM(cfg).eval()
    model_fb.load_state_dict(model_ok.state_dict())
    fb_kwargs: list[dict[str, object]] = []
    orig_generate_fb = model_fb.generate

    def _failing_static_generate(*args, **kwargs):
        fb_kwargs.append(dict(kwargs))
        if kwargs.get("cache_implementation") == "static":
            raise RuntimeError("simulated static cache / compile incompatibility")
        return orig_generate_fb(*args, **kwargs)

    monkeypatch.setattr(model_fb, "generate", _failing_static_generate)
    fb_raws_1 = R._generate_token_batch(model_fb, prompts, max_new_tokens=6, do_sample=False, pad_token_id=0, fast_decode=True)
    fb_raws_2 = R._generate_token_batch(model_fb, prompts, max_new_tokens=6, do_sample=False, pad_token_id=0, fast_decode=True)
    assert [r.response_ids for r in fb_raws_1] == [r.response_ids for r in ref_raws]
    assert [r.response_ids for r in fb_raws_2] == [r.response_ids for r in ref_raws]
    # Call 1 tried static then fell back (2 calls); Call 2 went straight to dynamic (1 call).
    assert len(fb_kwargs) == 3
    assert fb_kwargs[0].get("cache_implementation") == "static"
    assert "cache_implementation" not in fb_kwargs[1]
    assert "cache_implementation" not in fb_kwargs[2]
    fb_log = capsys.readouterr().out
    assert fb_log.count("[fast-decode] fallback to dynamic cache:") == 1

