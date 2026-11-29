"""Shared rollout generation, answer verification, GRPO advantages and held-out evaluation.

Both the GRPO pilot (Gate C) and the gradient-fidelity gate (Gate A) need *real* rollouts with
*verified* rewards.  This module is the single implementation both scripts import, so the
following properties hold everywhere downstream:

1. No padding ever leaves this module.  Every rollout is a ``[1, T_i]`` id tensor truncated at the
   first EOS token or at the end of the first stop string, whichever comes first.
2. Base (completion) models get a few-shot prompt whose worked examples end with ``\\boxed{...}``
   followed by an explicit delimiter line; that delimiter (plus the next-problem header) is used as
   a stop string, and correctness is judged only on text *before* the first stop string.
3. Answers are taken from the LAST ``\\boxed{...}`` (nested braces matched) of the stop-truncated
   response, or from a clearly marked final-answer pattern.  There is NO "last number anywhere"
   fallback: no marked answer means no answer, reward 0.
4. GRPO advantages are group-normalised and identically zero for groups without reward variance;
   the degenerate flag is exposed so callers can count how much of a run carried no signal.
5. Datasets are loaded with an explicit split.  MATH-500 is evaluation-only and its loader raises
   when asked for training data; ``sample_group`` refuses non-train tasks unless explicitly told
   otherwise.
6. A tokenizer-free synthetic path (token-id-level task, verifiable reward) returns exactly the
   same ``RolloutGroup`` / ``EvalResult`` structures, so scripts have one code path downstream.

Tokenizer contract (kept deliberately small; a stub with only these members works):
    * ``tokenizer.encode(text: str, add_special_tokens: bool) -> list[int]``
    * ``tokenizer.decode(ids: list[int], skip_special_tokens: bool) -> str``
    * optional attributes ``eos_token_id`` and ``pad_token_id`` (``int`` or ``None``)
    * ``tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kw)``
      and the ``chat_template`` attribute -- only for ``kind="chat"`` prompts.
    * If (and only if) the tokenizer is a real ``transformers.PreTrainedTokenizerBase``, stop
      strings are detected during generation with HuggingFace's own ``StopStringCriteria`` (the
      object ``generate(stop_strings=..., tokenizer=...)`` builds internally); otherwise a small
      decode-based criterion that needs nothing beyond ``decode`` is used.

Model contract: a HuggingFace causal LM exposing ``generate`` (verified against transformers
5.24.1: explicit ``generate`` kwargs override ``model.generation_config``, whose non-``None``
entries would otherwise silently fill in, e.g. Qwen's ``top_k=20``).

Not verifiable on a CPU-only machine without downloads (exercised only through tiny random models
and an in-memory byte-level BPE tokenizer in ``tests/test_rollouts.py``): the behaviour of a real
Qwen tokenizer / chat template, the dataset field names on the Hub, and memory at real scale.
"""

from __future__ import annotations

import json
import random
import re
import statistics
import warnings
import weakref
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Iterable, NamedTuple, Sequence

import torch
from transformers import PreTrainedTokenizerBase, StoppingCriteria, StoppingCriteriaList
from transformers.generation.stopping_criteria import StopStringCriteria

__all__ = [
    "AnswerCheck",
    "BASE_STOP_STRINGS",
    "DEFAULT_FEWSHOT",
    "EvalResult",
    "FEWSHOT_DELIMITER",
    "GroupAdvantages",
    "PromptSpec",
    "Rollout",
    "RolloutGroup",
    "Task",
    "answers_equal",
    "assert_disjoint_tasks",
    "assert_train_split",
    "build_base_prompt",
    "build_chat_prompt",
    "build_prompt",
    "collect_groups",
    "evaluate",
    "extract_gold_answer",
    "extract_last_boxed",
    "extract_prediction",
    "generate_group",
    "group_advantages",
    "length_stats",
    "load_gsm8k",
    "load_jsonl_tasks",
    "load_math500",
    "make_synthetic_tasks",
    "normalize_answer",
    "parse_number",
    "read_rollouts_jsonl",
    "read_rollouts_meta",
    "regroup_rollouts",
    "resolve_eos_token_ids",
    "sample_group",
    "signal_rollouts",
    "summarize_groups",
    "synthetic_reward",
    "truncate_at_stop",
    "verify_response",
    "write_rollouts_jsonl",
]


# ======================================================================================
# Tasks and dataset loaders
# ======================================================================================

TRAIN_SPLIT = "train"


@dataclass(frozen=True)
class Task:
    """One verifiable problem.

    Attributes:
        task_id: unique, stable id (``"gsm8k-train-17"``, ``"math500-test-3"``, ...).
        question: the problem statement (raw text, no prompt scaffolding).  Empty for synthetic
            token-level tasks.
        answer: the gold FINAL answer, already extracted (``"42"``, ``"\\frac{1}{2}"``).
        source: ``"gsm8k" | "math500" | "jsonl" | "synthetic" | ...``.
        split: the split this task came from.  Only ``"train"`` tasks may be used for training
            rollouts (see :func:`assert_train_split`).
        prompt_ids: synthetic tasks only -- the prompt as token ids (no tokenizer involved).
        target_token: synthetic tasks only -- the token id whose presence in the response is the
            verifiable success criterion.
    """

    task_id: str
    question: str
    answer: str
    source: str = "custom"
    split: str = TRAIN_SPLIT
    prompt_ids: tuple[int, ...] | None = None
    target_token: int | None = None

    @property
    def prompt(self) -> str:
        """Alias of ``question`` (the task's prompt text before any few-shot / chat scaffolding)."""
        return self.question

    @property
    def is_synthetic(self) -> bool:
        return self.prompt_ids is not None

    @property
    def is_train(self) -> bool:
        return self.split == TRAIN_SPLIT


def assert_train_split(tasks: Iterable[Task]) -> None:
    """Raise ``ValueError`` if any task does not come from a ``"train"`` split."""
    bad = [t for t in tasks if not t.is_train]
    if bad:
        splits = sorted({f"{t.source}:{t.split}" for t in bad})
        raise ValueError(
            f"{len(bad)} task(s) are not from a train split ({', '.join(splits)}); "
            f"e.g. {bad[0].task_id!r}. Evaluation data must not be used for training rollouts."
        )


def assert_disjoint_tasks(train_tasks: Iterable[Task], eval_tasks: Iterable[Task]) -> None:
    """Raise ``ValueError`` if the two task lists share an id or an identical question / prompt."""

    def _key(t: Task) -> tuple[Any, ...]:
        return ("ids", t.prompt_ids) if t.is_synthetic else ("text", " ".join(t.question.split()))

    train_list = list(train_tasks)
    train_ids = {t.task_id for t in train_list}
    train_keys = {_key(t) for t in train_list}
    for t in eval_tasks:
        if t.task_id in train_ids:
            raise ValueError(f"task id {t.task_id!r} appears in both the train and the eval set")
        if _key(t) in train_keys:
            raise ValueError(f"eval task {t.task_id!r} has the same problem as a train task")


def _select_indices(n_rows: int, limit: int | None, offset: int, shuffle_seed: int | None) -> list[int]:
    """Row indices to keep: optional seeded permutation, then ``[offset : offset + limit]``."""
    if offset < 0:
        raise ValueError("offset must be >= 0")
    if limit is not None and limit < 0:
        raise ValueError("limit must be >= 0 or None")
    idx = list(range(n_rows))
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(idx)
    end = n_rows if limit is None else min(n_rows, offset + limit)
    return idx[offset:end]


def load_gsm8k(
    split: str,
    *,
    limit: int | None = None,
    offset: int = 0,
    shuffle_seed: int | None = None,
    load_dataset_fn: Callable[..., Any] | None = None,
) -> list[Task]:
    """Load GSM8K (``openai/gsm8k``, config ``main``) from an explicitly named split.

    Args:
        split: ``"train"`` (7.5k problems, the only split usable for training rollouts) or
            ``"test"`` (held-out evaluation).  No default on purpose.
        limit / offset: keep rows ``[offset : offset + limit]`` of the (optionally shuffled) order.
        shuffle_seed: if given, a seeded permutation is applied BEFORE slicing, so a subset is a
            random sample instead of the first rows.  The task id keeps the original row index.
        load_dataset_fn: test hook replacing ``datasets.load_dataset``.

    Fields used: ``question`` and ``answer`` (gold = text after the final ``####``).
    ``datasets`` is imported lazily so importing this module never touches the network.
    """
    if split not in ("train", "test"):
        raise ValueError(f"GSM8K has splits 'train' and 'test'; got {split!r}")
    if load_dataset_fn is None:
        from datasets import load_dataset as load_dataset_fn  # lazy: no network at import time
    ds = load_dataset_fn("openai/gsm8k", "main", split=split)
    tasks: list[Task] = []
    for i in _select_indices(len(ds), limit, offset, shuffle_seed):
        row = ds[i]
        tasks.append(
            Task(
                task_id=f"gsm8k-{split}-{i}",
                question=str(row["question"]).strip(),
                answer=extract_gold_answer(str(row["answer"])),
                source="gsm8k",
                split=split,
            )
        )
    return tasks


def load_math500(
    split: str,
    *,
    limit: int | None = None,
    offset: int = 0,
    shuffle_seed: int | None = None,
    load_dataset_fn: Callable[..., Any] | None = None,
) -> list[Task]:
    """Load MATH-500 (``HuggingFaceH4/MATH-500``) -- EVALUATION ONLY.

    MATH-500 is a 500-problem test subset; it has no training split.  ``split`` must be passed
    explicitly and must be ``"test"``; anything else (in particular ``"train"``) raises
    ``ValueError`` so the set can never silently become training data.  Returned tasks carry
    ``split="test"`` and are therefore rejected by :func:`assert_train_split` / :func:`sample_group`.

    Fields used: ``problem`` and ``answer`` (already the final answer, usually LaTeX).  Note that
    :func:`answers_equal` compares non-numeric LaTeX by normalised string equality, which is
    conservative: accuracies on MATH-500 from this module are lower bounds.
    """
    if split != "test":
        raise ValueError(
            f"MATH-500 is an evaluation-only test set (only split='test' exists); got split={split!r}. "
            "Train on GSM8K 'train' (or your own JSONL) instead."
        )
    if load_dataset_fn is None:
        from datasets import load_dataset as load_dataset_fn  # lazy: no network at import time
    ds = load_dataset_fn("HuggingFaceH4/MATH-500", split="test")
    tasks: list[Task] = []
    for i in _select_indices(len(ds), limit, offset, shuffle_seed):
        row = ds[i]
        tasks.append(
            Task(
                task_id=f"math500-test-{i}",
                question=str(row["problem"]).strip(),
                answer=extract_gold_answer(str(row["answer"])),
                source="math500",
                split="test",
            )
        )
    return tasks


def load_jsonl_tasks(
    path: str | Path,
    split: str,
    *,
    limit: int | None = None,
    offset: int = 0,
    shuffle_seed: int | None = None,
    source: str = "jsonl",
) -> list[Task]:
    """Load tasks from a JSONL file with fields ``prompt`` or ``question``, and ``answer``.

    Args:
        path: file with one JSON object per line.  Optional field ``id`` / ``task_id``.
        split: the role the CALLER declares for this file (``"train"``, ``"test"``, ...).  It is
            mandatory because a file cannot know whether it is held out; only ``"train"`` files can
            be used for training rollouts.

    The ``answer`` field may be a bare final answer, a GSM8K-style solution ending in ``#### x``,
    or a solution containing ``\\boxed{x}`` (see :func:`extract_gold_answer`).
    """
    if not isinstance(split, str) or not split:
        raise ValueError("split must be a non-empty string such as 'train' or 'test'")
    path = Path(path)
    rows: list[tuple[int, dict[str, Any]]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no + 1}: expected a JSON object")
            question = row.get("prompt", row.get("question"))
            if question is None or "answer" not in row:
                raise ValueError(f"{path}:{line_no + 1}: need fields 'prompt' or 'question', and 'answer'")
            rows.append((line_no, row))
    tasks: list[Task] = []
    for i in _select_indices(len(rows), limit, offset, shuffle_seed):
        line_no, row = rows[i]
        raw_id = row.get("task_id", row.get("id"))
        tasks.append(
            Task(
                task_id=str(raw_id) if raw_id is not None else f"{path.stem}-{split}-{line_no}",
                question=str(row.get("prompt", row.get("question"))).strip(),
                answer=extract_gold_answer(str(row["answer"])),
                source=source,
                split=split,
            )
        )
    return tasks


def make_synthetic_tasks(
    n: int,
    split: str,
    *,
    seed: int = 0,
    target_low: int = 10,
    target_high: int = 60,
    prompt_template: Sequence[int] = (2, 3, -1, 4, 5, 6, 7, 8),
) -> list[Task]:
    """Tokenizer-free smoke-test tasks: the prompt embeds a target token id, and a rollout succeeds
    iff its response contains that token id (see :func:`synthetic_reward`).

    Args:
        n: number of tasks.
        split: ``"train"`` or an eval split name; mandatory, same contract as the real loaders.
        seed: RNG seed for the targets.  The split name is mixed into the RNG stream, so train and
            eval tasks made with the same seed are not systematically identical.
        target_low / target_high: target ids are drawn uniformly from ``[target_low, target_high)``;
            ``target_high`` must not exceed the model's vocab size.
        prompt_template: prompt ids; the entry ``-1`` is replaced by the target id.
    """
    if -1 not in prompt_template:
        raise ValueError("prompt_template must contain -1 where the target token goes")
    rng = random.Random(f"{seed}:{split}")
    tasks: list[Task] = []
    for i in range(n):
        target = rng.randrange(target_low, target_high)
        prompt_ids = tuple(target if t == -1 else int(t) for t in prompt_template)
        tasks.append(
            Task(
                task_id=f"synthetic-{split}-{i}",
                question="",
                answer=str(target),
                source="synthetic",
                split=split,
                prompt_ids=prompt_ids,
                target_token=target,
            )
        )
    return tasks


# ======================================================================================
# Answer extraction, normalisation and verification (pure functions)
# ======================================================================================

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_BOXED_COMMANDS = ("\\boxed", "\\fbox")
_TEXT_COMMANDS = ("text", "textbf", "textit", "textrm", "textnormal", "mathrm", "mathbf", "mbox")
_MARKER_PATTERNS = (
    re.compile(r"####[ \t]*([^\n]+)"),
    re.compile(r"(?i)final answer(?:[ \t]+is|[ \t]*:)[ \t]*:?[ \t]*([^\n]+)"),
)
_NUM = r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d{1,2})?"
_NUM_RE = re.compile(rf"^([-+]?){_NUM}$")
_SLASH_RE = re.compile(rf"^([-+]?)({_NUM})/({_NUM})$")
_FRAC_RE = re.compile(rf"^([-+]?)\\frac\{{([-+]?{_NUM})\}}\{{([-+]?{_NUM})\}}$")
_UNIT_RE = re.compile(
    rf"^([-+]?(?:{_NUM}(?:/{_NUM})?|\\frac\{{[^{{}}]+\}}\{{[^{{}}]+\}}))[ \t]+[A-Za-z][A-Za-z \t.]*$"
)


class AnswerCheck(NamedTuple):
    """Structured verification result.

    Attributes:
        prediction: the raw extracted answer string, or ``None`` when the response has no marked
            answer (reward must then be 0).
        correct: ``True`` iff a prediction exists and matches the gold answer.
        method: how the prediction was found: ``"boxed"``, ``"marker"`` or ``"none"``.
    """

    prediction: str | None
    correct: bool
    method: str


def truncate_at_stop(text: str, stop_strings: Sequence[str]) -> tuple[str, bool]:
    """Cut ``text`` just BEFORE the earliest occurrence of any stop string.

    Returns ``(text_before_stop, hit)``; ``hit`` is ``False`` (and ``text`` unchanged) if no stop
    string occurs.  Empty stop strings are ignored.
    """
    cut = -1
    for s in stop_strings:
        if not s:
            continue
        pos = text.find(s)
        if pos >= 0 and (cut < 0 or pos < cut):
            cut = pos
    if cut < 0:
        return text, False
    return text[:cut], True


def _matching_brace(text: str, open_idx: int) -> int | None:
    """Index of the ``}`` matching the ``{`` at ``open_idx`` (escaped ``\\{ \\}`` ignored), else None."""
    depth = 0
    i = open_idx
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            i += 2  # skip the escaped character (covers \{ and \})
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


def extract_last_boxed(text: str) -> str | None:
    """Content of the LAST ``\\boxed{...}`` (or ``\\fbox{...}``) in ``text`` with nested braces matched.

    The last occurrence alone decides: if it is unbalanced (e.g. cut off by the token limit) or
    empty, the result is ``None`` -- earlier boxes are NOT consulted, because an earlier box is
    typically an intermediate result.  The brace-less form ``\\boxed 42`` is accepted.
    """
    idx, cmd = -1, ""
    for c in _BOXED_COMMANDS:
        j = text.rfind(c)
        if j > idx:
            idx, cmd = j, c
    if idx < 0:
        return None
    rest_start = idx + len(cmd)
    j = rest_start
    while j < len(text) and text[j] in " \t":
        j += 1
    if j < len(text) and text[j] == "{":
        end = _matching_brace(text, j)
        if end is None:
            return None
        content = text[j + 1 : end].strip()
        return content or None
    m = re.match(r"[ \t]+([^\s{}$\\]+)", text[rest_start:])
    return m.group(1) if m else None


def extract_prediction(
    response_text: str,
    stop_strings: Sequence[str] = (),
    *,
    starts_in_thinking: bool = False,
) -> tuple[str | None, str]:
    """Extract the model's final answer from a response.  Returns ``(prediction_or_None, method)``.

    Procedure:
      1. Cut the text before the first stop string (so nothing after the stop can matter).
      2. Track ``<think>`` / ``</think>`` blocks (accounting for ``starts_in_thinking`` when the
         assistant generation prompt itself opened a ``<think>`` tag). If any thinking block
         remains open at the end of the response (e.g., ``</think><think>...`` or unclosed
         prompt-opened thinking), return ``(None, "none")``; otherwise only text after the LAST
         ``</think>`` counts.
      3. The last ``\\boxed{...}`` wins (``method="boxed"``).
      4. Otherwise a clearly marked final answer is accepted (``method="marker"``): GSM8K-style
         ``#### 42`` or ``final answer is 42`` / ``Final Answer: 42`` (last such marker).
      5. Otherwise ``(None, "none")``.  There is deliberately NO "last number in the text" fallback.
    """
    text, _ = truncate_at_stop(response_text, stop_strings)
    depth = 1 if starts_in_thinking else 0
    last_closed_pos = -1
    for m in re.finditer(r"<think>|</think>", text):
        if m.group(0) == _THINK_OPEN:
            depth += 1
        else:
            if depth > 0:
                depth -= 1
                if depth == 0:
                    last_closed_pos = m.end()
            else:
                # Stray closing tag (e.g., prompt-opened thinking when starts_in_thinking was False)
                last_closed_pos = m.end()
    if depth > 0:
        return None, "none"
    if last_closed_pos >= 0:
        text = text[last_closed_pos:]

    if any(c in text for c in _BOXED_COMMANDS):
        boxed = extract_last_boxed(text)
        return (boxed, "boxed") if boxed is not None else (None, "none")

    best_pos, best = -1, None
    for pat in _MARKER_PATTERNS:
        for m in pat.finditer(text):
            if m.start() > best_pos:
                best_pos, best = m.start(), m.group(1)
    if best is not None:
        best = re.split(r"\.(?:\s|$)", best.strip(), maxsplit=1)[0].strip()  # drop trailing sentences
        if best:
            return best, "marker"
    return None, "none"


def extract_gold_answer(answer_field: str) -> str:
    """Final answer from a dataset's gold ``answer`` field.

    * GSM8K solutions end with ``#### 42``: the text after the LAST ``####`` is returned.
    * A solution containing ``\\boxed{x}`` yields ``x``.
    * Anything else is taken to already be the final answer and returned stripped.
    """
    s = str(answer_field)
    if "####" in s:
        return s.rsplit("####", 1)[1].strip()
    boxed = extract_last_boxed(s)
    if boxed is not None:
        return boxed
    return s.strip()


def _unwrap_text_commands(s: str) -> str:
    r"""Replace ``\text{X}``-style wrappers by `` X `` (brace-matched, repeated until none remain)."""
    for _ in range(16):
        best = -1
        best_cmd = ""
        for cmd in _TEXT_COMMANDS:
            j = s.find("\\" + cmd + "{")
            if j >= 0 and (best < 0 or j < best):
                best, best_cmd = j, cmd
        if best < 0:
            break
        open_idx = best + len(best_cmd) + 1
        end = _matching_brace(s, open_idx)
        if end is None:
            break
        s = s[:best] + " " + s[open_idx + 1 : end] + " " + s[end + 1 :]
    return s


def normalize_answer(answer: str) -> str:
    r"""Canonicalise a final-answer string for comparison (deterministic, no evaluation of maths).

    Applied in order: strip whitespace and math delimiters (``$``, ``\(``, ``\[``); drop ``\$``,
    ``\left``/``\right`` and LaTeX spacing; ``\dfrac``/``\tfrac`` -> ``\frac``; unwrap
    ``\text{...}``-style wrappers; drop ``%`` and degree marks; drop a trailing period; reduce
    ``x = 5`` to ``5`` when the left side is at most two characters; drop a unit word after a
    number (``18 dollars`` -> ``18``); remove thousands separators (``1,234`` -> ``1234``);
    ``\frac12`` -> ``\frac{1}{2}`` and ``\sqrt3`` -> ``\sqrt{3}``; remove all remaining spaces;
    ``.5`` -> ``0.5``.

    The result is meant to be compared with ``==`` or parsed by :func:`parse_number`.
    """
    s = str(answer).strip().replace("\n", " ")
    for token in ("\\$", "$", "\\(", "\\)", "\\[", "\\]"):
        s = s.replace(token, "")
    s = re.sub(r"\\(?:left|right)(?![A-Za-z])", "", s)
    for token in ("\\!", "\\,", "\\;", "\\:", "\\ ", "~"):
        s = s.replace(token, " " if token in ("\\ ", "~") else "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = _unwrap_text_commands(s)
    for token in ("\\%", "%", "^{\\circ}", "^\\circ", "\u00b0"):
        s = s.replace(token, "")
    s = s.strip()
    while s.endswith(".") or s.endswith(","):
        s = s[:-1].rstrip()
    if "=" in s:
        lhs, rhs = s.rsplit("=", 1)
        if len(lhs.strip()) <= 2 and rhs.strip():
            s = rhs.strip()
    # Thousands separators only when the WHOLE answer is one number (optionally with a unit word):
    # "(3,456)" may be a coordinate pair and must keep its comma.
    if re.fullmatch(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?:[ \t]+[A-Za-z][A-Za-z \t.]*)?", s):
        s = s.replace(",", "")
    m = _UNIT_RE.match(s)
    if m:
        s = m.group(1)
    s = re.sub(r"\\frac\s*(\d)\s*(\d)(?!\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt\s*(\w)(?![\w{])", r"\\sqrt{\1}", s)
    s = "".join(s.split())
    if s.startswith("."):
        s = "0" + s
    elif s.startswith("-.") or s.startswith("+."):
        s = s[0] + "0" + s[1:]
    return s


def parse_number(normalized: str) -> Fraction | None:
    r"""Exact rational value of a NORMALISED answer string, or ``None`` if it is not a plain number.

    Recognised: integers / decimals / scientific notation with at most a two-digit exponent
    (``-3``, ``18.50``, ``1e3``), ``a/b`` and ``\frac{a}{b}`` with numeric ``a``, ``b != 0`` and an
    optional leading sign.  Mixed numbers, radicals, expressions with variables etc. return ``None``
    and are compared as strings by :func:`answers_equal`.
    """
    s = normalized
    try:
        if _NUM_RE.match(s):
            return Fraction(s)
        m = _SLASH_RE.match(s) or _FRAC_RE.match(s)
        if m:
            num, den = Fraction(m.group(2)), Fraction(m.group(3))
            if den == 0:
                return None
            value = num / den
            return -value if m.group(1) == "-" else value
    except (ValueError, ZeroDivisionError):
        return None
    return None


def answers_equal(prediction: str, gold: str, *, rel_tol: float = 1e-6, abs_tol: float = 1e-9) -> bool:
    """Whether a predicted final answer matches the gold final answer.

    Both strings are normalised with :func:`normalize_answer`.  If BOTH parse as numbers
    (:func:`parse_number`), the comparison is numeric: exact rational equality, or -- unless both
    are integers, which must match exactly -- ``|p - g| <= max(abs_tol, rel_tol * |g|)``.  If either
    side is not a plain number, normalised strings must be identical.  An empty side never matches.
    """
    p, g = normalize_answer(prediction), normalize_answer(gold)
    if not p or not g:
        return False
    fp, fg = parse_number(p), parse_number(g)
    if fp is not None and fg is not None:
        if fp == fg:
            return True
        if fp.denominator == 1 and fg.denominator == 1:
            return False
        return abs(fp - fg) <= max(Fraction(abs_tol), Fraction(rel_tol) * abs(fg))
    return p == g


def verify_response(
    response_text: str,
    gold: str,
    *,
    stop_strings: Sequence[str] = (),
    starts_in_thinking: bool = False,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-9,
) -> AnswerCheck:
    """Extract the final answer from ``response_text`` and compare it with the gold FINAL answer.

    ``gold`` must already be a final answer (see :func:`extract_gold_answer`).  ``stop_strings``
    are applied to the text first, so correctness never depends on anything after the first stop.
    Set ``starts_in_thinking=True`` when the assistant generation prompt opened a ``<think>`` tag.
    No marked answer -> ``AnswerCheck(None, False, "none")``.
    """
    prediction, method = extract_prediction(
        response_text, stop_strings, starts_in_thinking=starts_in_thinking
    )
    if prediction is None:
        return AnswerCheck(None, False, "none")
    return AnswerCheck(prediction, answers_equal(prediction, gold, rel_tol=rel_tol, abs_tol=abs_tol), method)


def synthetic_reward(
    response_ids: Sequence[int], target_token: int, *, parity_shaping: float = 0.25
) -> tuple[float, bool]:
    """Verifiable reward of the tokenizer-free synthetic task.  Returns ``(reward, correct)``.

    ``correct`` is ``True`` iff ``target_token`` occurs in ``response_ids``; the reward is
    ``float(correct) + parity_shaping * (fraction of response ids with the target's parity)``.
    The shaping term only exists so tiny random models produce groups with reward variance in
    smoke tests; pass ``parity_shaping=0.0`` for the pure binary reward.
    """
    ids = [int(t) for t in response_ids]
    correct = int(target_token) in ids
    shaped = 0.0
    if parity_shaping and ids:
        shaped = parity_shaping * sum(1 for t in ids if t % 2 == int(target_token) % 2) / len(ids)
    return float(correct) + shaped, correct


# ======================================================================================
# GRPO group advantages
# ======================================================================================

class GroupAdvantages(NamedTuple):
    """Group-normalised advantages.  ``degenerate`` means the group has no reward variance."""

    advantages: list[float]
    degenerate: bool
    mean: float
    std: float


def group_advantages(
    rewards: Sequence[float], *, eps: float = 1e-8, degenerate_tol: float = 1e-8
) -> GroupAdvantages:
    """GRPO advantages ``(r - mean) / (std + eps)`` within one group (population std, ddof=0).

    A group whose reward std is ``<= degenerate_tol`` (all rollouts equally right or wrong) carries
    no learning signal: its advantages are exactly ``0.0`` and ``degenerate`` is ``True``.  An empty
    group is degenerate as well.
    """
    r = [float(x) for x in rewards]
    if not r:
        return GroupAdvantages([], True, 0.0, 0.0)
    mean = sum(r) / len(r)
    std = (sum((x - mean) ** 2 for x in r) / len(r)) ** 0.5
    if std <= degenerate_tol:
        return GroupAdvantages([0.0] * len(r), True, mean, std)
    return GroupAdvantages([(x - mean) / (std + eps) for x in r], False, mean, std)


# ======================================================================================
# Prompt construction
# ======================================================================================

FEWSHOT_DELIMITER = "[END]"
"""Line that closes every worked example in the base-model few-shot prompt."""

BASE_STOP_STRINGS: tuple[str, ...] = (FEWSHOT_DELIMITER, "\n\nProblem:")
"""Stop strings for base-model prompts: the delimiter, plus the header a model would write if it
skipped the delimiter and started inventing the next problem."""

DEFAULT_FEWSHOT: tuple[tuple[str, str], ...] = (
    (
        "A bakery sells muffins for $3 each. On Monday it sold 14 muffins and on Tuesday it sold 9 "
        "muffins. How much money did the bakery make from muffins on those two days?",
        "It sold 14 + 9 = 23 muffins in total. Each muffin costs $3, so it made 23 * 3 = 69 dollars. "
        "The final answer is \\boxed{69}.",
    ),
    (
        "Tom has 48 marbles. He gives one quarter of them to his sister and then loses 5 more. "
        "How many marbles does Tom have left?",
        "One quarter of 48 is 48 / 4 = 12, so after giving them away he has 48 - 12 = 36 marbles. "
        "After losing 5 more he has 36 - 5 = 31 marbles. The final answer is \\boxed{31}.",
    ),
    (
        "A train travels at 60 miles per hour for 2 hours and then at 45 miles per hour for 3 hours. "
        "How many miles does it travel in total?",
        "In the first part it travels 60 * 2 = 120 miles. In the second part it travels 45 * 3 = 135 "
        "miles. In total it travels 120 + 135 = 255 miles. The final answer is \\boxed{255}.",
    ),
)
"""Worked examples written for this project (not taken from GSM8K / MATH, so no contamination)."""

BASE_INSTRUCTION = (
    "Solve each math problem step by step. End every solution with the final answer in \\boxed{} "
    f"and then a line containing only {FEWSHOT_DELIMITER}"
)
CHAT_INSTRUCTION = (
    "Solve the following math problem step by step. Put only the final answer in \\boxed{} at the "
    "end of your solution."
)


@dataclass(frozen=True)
class PromptSpec:
    """A ready-to-tokenize prompt plus how to stop and tokenize it.

    Attributes:
        text: the full prompt text.
        stop_strings: strings that end the response (empty for chat prompts, which end with EOS).
        add_special_tokens: value to pass to ``tokenizer.encode`` (``False`` for chat prompts: the
            chat template already wrote every control token).
        kind: ``"base"``, ``"chat"`` or ``"raw"``.
    """

    text: str
    stop_strings: tuple[str, ...]
    add_special_tokens: bool
    kind: str
    starts_in_thinking: bool = False

    def encode(self, tokenizer: Any) -> list[int]:
        """Token ids of ``text`` via ``tokenizer.encode(text, add_special_tokens=...)``."""
        return [int(t) for t in tokenizer.encode(self.text, add_special_tokens=self.add_special_tokens)]


def build_base_prompt(
    question: str,
    *,
    fewshot: Sequence[tuple[str, str]] = DEFAULT_FEWSHOT,
    instruction: str = BASE_INSTRUCTION,
) -> PromptSpec:
    """Few-shot completion prompt for a base (non-chat) model.

    Layout (each example closes with the delimiter line, the prompt ends with ``Solution:`` and no
    trailing space)::

        <instruction>

        Problem: <q1>
        Solution: <worked solution ending in \\boxed{a1}.>
        [END]

        Problem: <question>
        Solution:

    Returns a ``PromptSpec`` with ``stop_strings=BASE_STOP_STRINGS`` and ``add_special_tokens=True``.
    """
    parts = [instruction.strip(), ""] if instruction.strip() else []
    for q, a in fewshot:
        parts.append(f"Problem: {q.strip()}\nSolution: {a.strip()}\n{FEWSHOT_DELIMITER}\n")
    parts.append(f"Problem: {question.strip()}\nSolution:")
    return PromptSpec(text="\n".join(parts), stop_strings=BASE_STOP_STRINGS, add_special_tokens=True, kind="base")


def build_chat_prompt(
    tokenizer: Any,
    question: str,
    *,
    enable_thinking: bool | None = None,
    system_prompt: str | None = None,
    instruction: str = CHAT_INSTRUCTION,
) -> PromptSpec:
    """Chat prompt via ``tokenizer.apply_chat_template(messages, tokenize=False,
    add_generation_prompt=True, **template_kwargs)``.

    Args:
        enable_thinking: ``None`` leaves the template default untouched.  ``True`` / ``False`` is
            forwarded to the template as the ``enable_thinking`` variable (the Qwen3 convention;
            extra keyword arguments of ``apply_chat_template`` are passed to the template
            renderer).  If the template text does not mention ``enable_thinking`` the option cannot
            have any effect and a ``UserWarning`` says so.
        system_prompt: optional system message.

    Returns a ``PromptSpec`` with no stop strings (chat turns end with an EOS token) and
    ``add_special_tokens=False``.
    """
    if not hasattr(tokenizer, "apply_chat_template"):
        raise ValueError("kind='chat' needs a tokenizer with apply_chat_template()")
    template = getattr(tokenizer, "chat_template", None)
    if isinstance(template, dict):
        template = " ".join(str(v) for v in template.values())
    if not template:
        raise ValueError("kind='chat' needs a tokenizer with a chat_template; use kind='base' for base models")
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    content = f"{instruction.strip()}\n\n{question.strip()}" if instruction.strip() else question.strip()
    messages.append({"role": "user", "content": content})
    template_kwargs: dict[str, Any] = {}
    if enable_thinking is not None:
        if "enable_thinking" not in template:
            warnings.warn(
                "enable_thinking was requested but the tokenizer's chat template does not reference "
                "`enable_thinking`; the option has no effect for this model.",
                stacklevel=2,
            )
        template_kwargs["enable_thinking"] = bool(enable_thinking)
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **template_kwargs)
    if not isinstance(text, str):
        raise TypeError("apply_chat_template(tokenize=False) did not return a string")
    # Detect whether the assistant generation prefix (after the user turn) leaves `<think>` open.
    user_end = text.rfind(content)
    gen_prefix = text[user_end + len(content) :] if user_end >= 0 else text
    starts_thinking = gen_prefix.rfind(_THINK_OPEN) > gen_prefix.rfind(_THINK_CLOSE)
    return PromptSpec(
        text=text,
        stop_strings=(),
        add_special_tokens=False,
        kind="chat",
        starts_in_thinking=starts_thinking,
    )


def build_prompt(
    task: Task | str,
    tokenizer: Any,
    kind: str,
    *,
    enable_thinking: bool | None = None,
    system_prompt: str | None = None,
    fewshot: Sequence[tuple[str, str]] = DEFAULT_FEWSHOT,
    stop_strings: Sequence[str] = (),
) -> PromptSpec:
    """Build the prompt for a task (or a bare question string) for one model kind.

    Args:
        kind: ``"base"`` -> :func:`build_base_prompt` (``tokenizer`` unused);
            ``"chat"`` -> :func:`build_chat_prompt`;
            ``"raw"`` -> the question text is used verbatim as the prompt (for pre-built prompts;
            its only stop strings are the ones passed here).  There is no auto-detection on
            purpose: base checkpoints often ship a chat template too.
        stop_strings: EXTRA stop strings appended to the ones the prompt kind defines.
    """
    question = task.question if isinstance(task, Task) else str(task)
    if kind == "base":
        spec = build_base_prompt(question, fewshot=fewshot)
    elif kind == "chat":
        spec = build_chat_prompt(tokenizer, question, enable_thinking=enable_thinking, system_prompt=system_prompt)
    elif kind == "raw":
        spec = PromptSpec(text=question, stop_strings=(), add_special_tokens=True, kind="raw")
    else:
        raise ValueError(f"kind must be 'base', 'chat' or 'raw'; got {kind!r}")
    extra = tuple(s for s in stop_strings if s and s not in spec.stop_strings)
    if extra:
        spec = PromptSpec(spec.text, spec.stop_strings + extra, spec.add_special_tokens, spec.kind)
    return spec


# ======================================================================================
# Rollout records
# ======================================================================================

@dataclass
class Rollout:
    """One sampled (or greedy) completion, never padded.

    Attributes:
        input_ids: ``[1, T]`` long tensor = prompt ids followed by response ids.  The response ends
            with the EOS token (``finish_reason == "eos"``), with the token that completes the
            first stop string (``"stop"``), or at the token budget (``"length"``).
        response_start: number of prompt tokens ``P``; ``input_ids[0, P:]`` is the response.
        response_text: decoded response (special tokens skipped), cut before the first stop string.
            For synthetic rollouts: the response ids joined by spaces.
        truncated: ``True`` iff generation hit ``max_new_tokens`` without EOS / stop string.
        finish_reason: ``"eos" | "stop" | "length"``.
        reward / advantage / prediction / correct: filled in by scoring (:func:`sample_group`).
        task_id / group_id / rollout_idx: provenance; ``group_id`` identifies the GRPO group.
        gold: gold final answer of the task (for self-contained JSONL records).
    """

    input_ids: torch.Tensor
    response_start: int
    response_text: str = ""
    truncated: bool = False
    finish_reason: str = "length"
    reward: float = 0.0
    advantage: float = 0.0
    prediction: str | None = None
    correct: bool = False
    task_id: str = ""
    group_id: int = 0
    rollout_idx: int = 0
    gold: str = ""

    @property
    def seq_len(self) -> int:
        return int(self.input_ids.shape[1])

    @property
    def response_len(self) -> int:
        return self.seq_len - int(self.response_start)

    @property
    def prompt_ids(self) -> list[int]:
        return [int(t) for t in self.input_ids[0, : self.response_start].tolist()]

    @property
    def response_ids(self) -> list[int]:
        return [int(t) for t in self.input_ids[0, self.response_start :].tolist()]

    def to_record(self) -> dict[str, Any]:
        """JSON-serialisable record (see :func:`write_rollouts_jsonl`)."""
        return {
            "task_id": self.task_id,
            "group_id": int(self.group_id),
            "rollout_idx": int(self.rollout_idx),
            "prompt_ids": self.prompt_ids,
            "response_ids": self.response_ids,
            "reward": float(self.reward),
            "advantage": float(self.advantage),
            "truncated": bool(self.truncated),
            "finish_reason": self.finish_reason,
            "response_text": self.response_text,
            "prediction": self.prediction,
            "correct": bool(self.correct),
            "gold": self.gold,
        }

    @classmethod
    def from_record(cls, record: dict[str, Any], device: torch.device | str | None = None) -> "Rollout":
        """Inverse of :meth:`to_record`.  Required keys: ``task_id``, ``group_id``, ``prompt_ids``,
        ``response_ids``, ``reward``, ``advantage``, ``truncated``."""
        missing = [k for k in _REQUIRED_RECORD_KEYS if k not in record]
        if missing:
            raise ValueError(f"rollout record is missing keys {missing}")
        prompt_ids = [int(t) for t in record["prompt_ids"]]
        response_ids = [int(t) for t in record["response_ids"]]
        ids = torch.tensor([prompt_ids + response_ids], dtype=torch.long, device=device)
        truncated = bool(record["truncated"])
        return cls(
            input_ids=ids,
            response_start=len(prompt_ids),
            response_text=str(record.get("response_text", "")),
            truncated=truncated,
            finish_reason=str(record.get("finish_reason", "length" if truncated else "eos")),
            reward=float(record["reward"]),
            advantage=float(record["advantage"]),
            prediction=record.get("prediction"),
            correct=bool(record.get("correct", False)),
            task_id=str(record["task_id"]),
            group_id=int(record["group_id"]),
            rollout_idx=int(record.get("rollout_idx", 0)),
            gold=str(record.get("gold", "")),
        )


_REQUIRED_RECORD_KEYS = ("task_id", "group_id", "prompt_ids", "response_ids", "reward", "advantage", "truncated")
_META_KEY = "__meta__"


@dataclass
class RolloutGroup:
    """All rollouts sampled for one task in one GRPO step (same prompt).

    ``rewards[i]`` / ``advantages[i]`` equal ``rollouts[i].reward`` / ``.advantage``.
    ``degenerate`` is ``True`` when the rewards have no variance (all advantages are 0.0).
    """

    task_id: str
    group_id: int
    rollouts: list[Rollout]
    rewards: list[float] = field(default_factory=list)
    advantages: list[float] = field(default_factory=list)
    degenerate: bool = True
    mean_reward: float = 0.0
    reward_std: float = 0.0

    @property
    def pass_rate(self) -> float:
        """Fraction of rollouts verified correct (0.0 for an empty group)."""
        return sum(1 for r in self.rollouts if r.correct) / len(self.rollouts) if self.rollouts else 0.0

    @property
    def response_start(self) -> int:
        """Prompt length shared by the group's rollouts (0 for an empty group)."""
        return int(self.rollouts[0].response_start) if self.rollouts else 0


def _finalize_group(rollouts: list[Rollout], task_id: str, group_id: int) -> RolloutGroup:
    """Compute group advantages from ``rollout.reward`` and write them back into the rollouts."""
    rewards = [float(r.reward) for r in rollouts]
    adv = group_advantages(rewards)
    for i, (r, a) in enumerate(zip(rollouts, adv.advantages)):
        r.advantage = float(a)
        r.task_id = task_id
        r.group_id = int(group_id)
        r.rollout_idx = i
    return RolloutGroup(
        task_id=task_id,
        group_id=int(group_id),
        rollouts=rollouts,
        rewards=rewards,
        advantages=list(adv.advantages),
        degenerate=adv.degenerate,
        mean_reward=adv.mean,
        reward_std=adv.std,
    )


# ======================================================================================
# Token-level generation core (shared by sampling, evaluation and the synthetic path)
# ======================================================================================

# Every option of `generate` that can change the sampling distribution or the stopping rule and
# that we do not set per call.  They are passed EXPLICITLY because, in transformers 5.x,
# `model.generation_config` fills in every option the caller leaves as None (e.g. Qwen chat
# checkpoints ship top_k=20, and some ship repetition_penalty != 1), which would make the sampling
# distribution differ from the policy the training loss assumes.
_NEUTRAL_GENERATE_KWARGS: dict[str, Any] = {
    "num_beams": 1,
    "num_return_sequences": 1,
    "typical_p": None,
    "min_p": None,
    "top_h": None,
    "epsilon_cutoff": None,
    "eta_cutoff": None,
    "repetition_penalty": 1.0,
    "encoder_repetition_penalty": 1.0,
    "no_repeat_ngram_size": 0,
    "encoder_no_repeat_ngram_size": 0,
    "bad_words_ids": None,
    "suppress_tokens": None,
    "begin_suppress_tokens": None,
    "sequence_bias": None,
    "forced_bos_token_id": None,
    "forced_eos_token_id": None,
    "exponential_decay_length_penalty": None,
    "guidance_scale": None,
    "watermarking_config": None,
    "renormalize_logits": False,
    "remove_invalid_values": False,
    "min_length": 0,
    "min_new_tokens": None,
    "max_time": None,
    "stop_strings": None,
    "return_dict_in_generate": False,
    "use_cache": True,
}

# (id(tokenizer), stop strings) -> (weak reference to that tokenizer, criterion or None if unusable)
_HF_STOP_CACHE: dict[tuple[int, tuple[str, ...]], tuple[Any, StopStringCriteria | None]] = {}


class _DecodeStopCriteria(StoppingCriteria):
    """Stop-string detection that only needs ``tokenizer.decode``.

    At every step the last ``2 * max_stop_len + 8`` RESPONSE tokens of each row are decoded and
    searched for a stop string (prompt tokens are never included).  A stop string of ``n``
    characters spans at most ``n`` character-producing tokens, so the window is sufficient unless
    the model interleaves it with many tokens that decode to nothing.
    """

    def __init__(self, tokenizer: Any, stop_strings: Sequence[str], prompt_len: int) -> None:
        self.tokenizer = tokenizer
        self.stop_strings = tuple(stop_strings)
        self.prompt_len = int(prompt_len)
        self.window = 2 * max(len(s) for s in self.stop_strings) + 8

    def __call__(self, input_ids: torch.Tensor, scores: Any, **kwargs: Any) -> torch.Tensor:
        start = max(self.prompt_len, int(input_ids.shape[1]) - self.window)
        done = []
        for tail in input_ids[:, start:].tolist():
            text = self.tokenizer.decode(tail, skip_special_tokens=True)
            done.append(any(s in text for s in self.stop_strings))
        return torch.tensor(done, dtype=torch.bool, device=input_ids.device)


class _RecordingStop(StoppingCriteria):
    """Wraps a stop criterion and records, per row, the sequence length at which it FIRST fired.

    ``generate`` only tells finished rows apart by padding them, and it does not even pad when no
    EOS criterion is active; recording the firing step gives the exact per-row cut instead.
    ``first_len[r]`` is ``-1`` while row ``r`` has not hit a stop string.
    """

    def __init__(self, inner: Callable[..., torch.Tensor], batch_size: int) -> None:
        self.inner = inner
        self.first_len = torch.full((batch_size,), -1, dtype=torch.long)

    def __call__(self, input_ids: torch.Tensor, scores: Any, **kwargs: Any) -> torch.Tensor:
        done = self.inner(input_ids, scores, **kwargs).to(dtype=torch.bool)
        if self.first_len.device != done.device:
            self.first_len = self.first_len.to(done.device)
        newly = done & (self.first_len < 0)
        self.first_len = torch.where(newly, torch.full_like(self.first_len, int(input_ids.shape[1])), self.first_len)
        return done


def _hf_stop_criteria(tokenizer: Any, stop_strings: tuple[str, ...]) -> StopStringCriteria | None:
    """HuggingFace ``StopStringCriteria`` for a real tokenizer, self-tested; ``None`` if unusable.

    The self-test encodes ``"x" + stop`` for every stop string and requires the criterion to fire.
    It guards the real-tokenizer path, which cannot be exercised on the development machine.
    """
    key = (id(tokenizer), stop_strings)
    cached = _HF_STOP_CACHE.get(key)
    if cached is not None and cached[0]() is tokenizer:  # ids can be reused after garbage collection
        return cached[1]
    crit: StopStringCriteria | None
    try:
        crit = StopStringCriteria(tokenizer=tokenizer, stop_strings=list(stop_strings))
        for s in stop_strings:
            ids = tokenizer.encode("x" + s, add_special_tokens=False)
            if not bool(crit(torch.tensor([ids], dtype=torch.long), None)[0]):
                crit = None
                break
    except Exception:  # noqa: BLE001 - any failure means "do not trust this path"
        crit = None
    _HF_STOP_CACHE.pop(key, None)
    if len(_HF_STOP_CACHE) >= 8:
        _HF_STOP_CACHE.pop(next(iter(_HF_STOP_CACHE)))
    try:
        _HF_STOP_CACHE[key] = (weakref.ref(tokenizer), crit)  # failures are cached too: the scan is expensive
    except TypeError:  # tokenizer type without weak-reference support: simply do not cache
        pass
    return crit


def _make_stop_criterion(
    tokenizer: Any, stop_strings: tuple[str, ...], prompt_len: int, stop_impl: str
) -> Callable[..., torch.Tensor]:
    """Pick the stop-string criterion.  ``stop_impl``: ``"auto"`` (HF criterion for real
    tokenizers when its self-test passes, else decode-based), ``"hf"`` (HF or raise), ``"decode"``."""
    if stop_impl not in ("auto", "hf", "decode"):
        raise ValueError(f"stop_impl must be 'auto', 'hf' or 'decode'; got {stop_impl!r}")
    if stop_impl in ("auto", "hf") and isinstance(tokenizer, PreTrainedTokenizerBase):
        crit = _hf_stop_criteria(tokenizer, stop_strings)
        if crit is not None:
            return crit
        if stop_impl == "hf":
            raise RuntimeError("HuggingFace StopStringCriteria failed its self-test for this tokenizer")
        warnings.warn(
            "HuggingFace StopStringCriteria failed its self-test for this tokenizer; "
            "falling back to decode-based stop-string detection.",
            stacklevel=3,
        )
    elif stop_impl == "hf":
        raise RuntimeError("stop_impl='hf' needs a transformers.PreTrainedTokenizerBase tokenizer")
    return _DecodeStopCriteria(tokenizer, stop_strings, prompt_len)


def _stop_token_cut(tokenizer: Any, response_ids: Sequence[int], stop_strings: Sequence[str]) -> int | None:
    """Smallest ``k`` such that ``decode(response_ids[:k])`` contains a stop string, else ``None``."""

    def _contains(k: int) -> bool:
        text = tokenizer.decode(list(response_ids[:k]), skip_special_tokens=True)
        return any(s in text for s in stop_strings if s)

    n = len(response_ids)
    if n == 0 or not _contains(n):
        return None
    lo, hi = 1, n
    while lo < hi:  # invariant: _contains(hi)
        mid = (lo + hi) // 2
        if _contains(mid):
            hi = mid
        else:
            lo = mid + 1
    while hi > 1 and _contains(hi - 1):  # guard against non-monotone prefix decodes
        hi -= 1
    return hi


def _model_device(model: torch.nn.Module) -> torch.device:
    return next(model.parameters()).device


def _as_id_list(value: Any) -> list[int]:
    if value is None:
        return []
    if isinstance(value, torch.Tensor):
        value = value.tolist()
    if isinstance(value, (list, tuple, set)):
        return [int(v) for v in value if v is not None]
    return [int(value)]


def resolve_eos_token_ids(
    model: torch.nn.Module | None, tokenizer: Any | None, extra: Sequence[int] | int | None = None
) -> list[int]:
    """All token ids that end a response: ``extra`` + ``tokenizer.eos_token_id`` +
    ``model.generation_config.eos_token_id`` (int or list), de-duplicated in that order.

    Chat checkpoints usually list both the turn-end and the end-of-text token in their generation
    config; taking the union makes either one terminate (and get truncated at) correctly.
    """
    ids: list[int] = []
    sources = [extra, getattr(tokenizer, "eos_token_id", None)]
    gen_cfg = getattr(model, "generation_config", None)
    sources.append(getattr(gen_cfg, "eos_token_id", None))
    for src in sources:
        for t in _as_id_list(src):
            if t not in ids:
                ids.append(t)
    return ids


@dataclass
class _RawGeneration:
    prompt_ids: list[int]
    response_ids: list[int]
    finish_reason: str


# Per-model fast-decode state: "active" once static cache succeeds, "disabled" after a fallback.
_FAST_DECODE_STATE: weakref.WeakKeyDictionary[torch.nn.Module, str] = weakref.WeakKeyDictionary()


def _bucket_cache_len(total_len: int) -> int:
    """Round static KV-cache ceiling to a coarse bucket to avoid repeated torch.compile recompiles."""
    n = max(1, int(total_len))
    if n <= 256:
        return 256
    if n <= 512:
        return 512
    return ((n + 1023) // 1024) * 1024


def _generate_token_batch(
    model: torch.nn.Module,
    prompt_ids: Sequence[Sequence[int]],
    *,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    eos_token_ids: Sequence[int] = (),
    pad_token_id: int | None = None,
    tokenizer: Any | None = None,
    stop_strings: Sequence[str] = (),
    stop_impl: str = "auto",
    fast_decode: bool = False,
) -> list[_RawGeneration]:
    """Generate one batch and return per-row prompt ids, UNPADDED response ids and finish reason.

    Prompts of different length are LEFT-padded here (with an explicit attention mask), so the
    result does not depend on ``tokenizer.padding_side``.  Each response is cut at the first EOS
    id (kept as the last token), or at the token completing the first stop string (kept), whichever
    comes first; rows that reach neither are ``"length"``.

    Stop strings need ``tokenizer`` (``decode``; a real HF tokenizer additionally enables HF's
    ``StopStringCriteria``).  The cut uses both the step at which the criterion fired during
    generation and an independent decode-based search, so a stop string that the in-loop criterion
    missed is still honoured.
    """
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be > 0")
    if not prompt_ids:
        return []
    stop_strings = tuple(s for s in stop_strings if s)
    if stop_strings and tokenizer is None:
        raise ValueError("stop_strings need a tokenizer")
    device = _model_device(model)
    eos = [int(t) for t in eos_token_ids]
    prompts = [[int(t) for t in p] for p in prompt_ids]
    if any(len(p) == 0 for p in prompts):
        raise ValueError("empty prompt")
    batch, max_len = len(prompts), max(len(p) for p in prompts)
    pad = pad_token_id if pad_token_id is not None else (eos[0] if eos else 0)
    ids = torch.full((batch, max_len), int(pad), dtype=torch.long)
    mask = torch.zeros((batch, max_len), dtype=torch.long)
    for r, p in enumerate(prompts):
        ids[r, max_len - len(p) :] = torch.tensor(p, dtype=torch.long)
        mask[r, max_len - len(p) :] = 1
    ids, mask = ids.to(device), mask.to(device)

    recorder: _RecordingStop | None = None
    if stop_strings:
        recorder = _RecordingStop(_make_stop_criterion(tokenizer, stop_strings, max_len, stop_impl), batch)

    kwargs: dict[str, Any] = dict(_NEUTRAL_GENERATE_KWARGS)
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None:  # never pass an option this transformers version does not know
        kwargs = {k: v for k, v in kwargs.items() if hasattr(gen_cfg, k)}
    if do_sample:
        kwargs.update(do_sample=True, temperature=float(temperature), top_p=float(top_p), top_k=int(top_k))
    else:  # neutral values: unused by greedy decoding, and they avoid "flag ignored" warnings
        kwargs.update(do_sample=False, temperature=1.0, top_p=1.0, top_k=50)
    kwargs.update(
        max_new_tokens=int(max_new_tokens),
        eos_token_id=eos if eos else None,
        pad_token_id=int(pad) if (eos or pad_token_id is not None) else None,
    )
    if recorder is not None:
        kwargs["stopping_criteria"] = StoppingCriteriaList([recorder])

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            use_fast = bool(fast_decode) and device.type == "cuda"
            if use_fast:
                try:
                    fd_state = _FAST_DECODE_STATE.get(model)
                except TypeError:
                    fd_state = None
                if fd_state != "disabled":
                    if gen_cfg is not None and not hasattr(gen_cfg, "cache_implementation"):
                        try:
                            _FAST_DECODE_STATE[model] = "disabled"
                        except TypeError:
                            pass
                        print(
                            "[fast-decode] fallback to dynamic cache: generation_config lacks cache_implementation",
                            flush=True,
                        )
                        out = model.generate(input_ids=ids, attention_mask=mask, **kwargs)
                    else:
                        fast_kwargs = dict(kwargs)
                        fast_kwargs["use_cache"] = True
                        fast_kwargs["cache_implementation"] = "static"
                        if gen_cfg is not None and hasattr(gen_cfg, "max_cache_len"):
                            fast_kwargs["max_cache_len"] = _bucket_cache_len(max_len + int(max_new_tokens))
                        try:
                            out = model.generate(input_ids=ids, attention_mask=mask, **fast_kwargs)
                            if fd_state != "active":
                                try:
                                    _FAST_DECODE_STATE[model] = "active"
                                except TypeError:
                                    pass
                                print(
                                    f"[fast-decode] active: cache_implementation=static, "
                                    f"max_cache_len={fast_kwargs.get('max_cache_len')}, use_cache=True",
                                    flush=True,
                                )
                        except (TypeError, ValueError, RuntimeError) as exc:
                            try:
                                _FAST_DECODE_STATE[model] = "disabled"
                            except TypeError:
                                pass
                            if hasattr(model, "_compiled_call"):
                                try:
                                    delattr(model, "_compiled_call")
                                except Exception:
                                    pass
                            print(
                                f"[fast-decode] fallback to dynamic cache: {type(exc).__name__}: {exc}",
                                flush=True,
                            )
                            if recorder is not None:
                                recorder.first_len.fill_(-1)
                            out = model.generate(input_ids=ids, attention_mask=mask, **kwargs)
                else:
                    out = model.generate(input_ids=ids, attention_mask=mask, **kwargs)
            else:
                out = model.generate(input_ids=ids, attention_mask=mask, **kwargs)
    finally:
        if was_training:
            model.train()

    out_rows = out[:, max_len:].tolist()
    fired = recorder.first_len.tolist() if recorder is not None else [-1] * batch
    eos_set = set(eos)
    results: list[_RawGeneration] = []
    for r in range(batch):
        resp = out_rows[r]
        k_eos = next((i + 1 for i, t in enumerate(resp) if t in eos_set), None)
        k_stop = fired[r] - max_len if fired[r] > max_len else None
        limit = min(x for x in (k_eos, k_stop, len(resp)) if x is not None)
        if stop_strings:
            k_text = _stop_token_cut(tokenizer, resp[:limit], stop_strings)
            if k_text is not None and (k_stop is None or k_text < k_stop):
                k_stop = k_text
        if k_stop is not None and (k_eos is None or k_stop <= k_eos):
            cut, reason = k_stop, "stop"
        elif k_eos is not None:
            cut, reason = k_eos, "eos"
        else:
            cut, reason = len(resp), "length"
        results.append(_RawGeneration(prompt_ids=prompts[r], response_ids=resp[:cut], finish_reason=reason))
    return results


def _raw_to_rollout(
    raw: _RawGeneration, device: torch.device, response_text: str, **fields: Any
) -> Rollout:
    ids = torch.tensor([raw.prompt_ids + raw.response_ids], dtype=torch.long, device=device)
    return Rollout(
        input_ids=ids,
        response_start=len(raw.prompt_ids),
        response_text=response_text,
        truncated=raw.finish_reason == "length",
        finish_reason=raw.finish_reason,
        **fields,
    )


def _decode_response(tokenizer: Any, response_ids: Sequence[int], stop_strings: Sequence[str]) -> str:
    text = tokenizer.decode(list(response_ids), skip_special_tokens=True)
    return truncate_at_stop(text, stop_strings)[0]


# ======================================================================================
# Group sampling (real and synthetic), one return structure
# ======================================================================================

def generate_group(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt: PromptSpec,
    n: int,
    *,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    seed: int | None = None,
    eos_token_ids: Sequence[int] | int | None = None,
    batch_size: int | None = None,
    stop_impl: str = "auto",
    fast_decode: bool = False,
) -> list[Rollout]:
    """Sample ``n`` rollouts for one prompt (unscored: ``reward``/``advantage`` stay 0.0).

    Args:
        model: HF causal LM; put into eval mode for generation and restored afterwards.
        tokenizer: see the module docstring for the methods used.
        prompt: prompt text + stop strings from :func:`build_prompt`.
        n: number of rollouts.
        max_new_tokens: token budget per rollout; rollouts that exhaust it are ``truncated``.
        temperature / top_p / top_k: sampling distribution.  The defaults (1.0 / 1.0 / 0 = off)
            sample from the model's own next-token distribution, which is what an on-policy
            policy-gradient loss computed from full-softmax log-probs assumes.  Any other setting
            makes the samples off-policy with respect to such a loss; record it if you use it.
        seed: if given, ``torch.manual_seed(seed)`` is called first (GLOBAL RNG side effect).
        eos_token_ids: extra EOS ids, merged with the tokenizer's and the model's.
        batch_size: generate in chunks of at most this many rollouts (default: all ``n`` at once).
        stop_impl: ``"auto" | "hf" | "decode"`` stop-string detector, see module docstring.

    Returns:
        ``n`` :class:`Rollout` objects on the model's device; ``input_ids`` is ``[1, T_i]`` with no
        padding, ``response_start`` is the prompt length (identical for the whole group).
    """
    if n <= 0:
        return []
    if seed is not None:
        torch.manual_seed(int(seed))
    prompt_ids = prompt.encode(tokenizer)
    eos = resolve_eos_token_ids(model, tokenizer, eos_token_ids)
    pad = getattr(tokenizer, "pad_token_id", None)
    device = _model_device(model)
    chunk = n if batch_size is None else max(1, int(batch_size))
    rollouts: list[Rollout] = []
    for start in range(0, n, chunk):
        raws = _generate_token_batch(
            model,
            [prompt_ids] * min(chunk, n - start),
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            eos_token_ids=eos,
            pad_token_id=pad,
            tokenizer=tokenizer,
            stop_strings=prompt.stop_strings,
            stop_impl=stop_impl,
            fast_decode=fast_decode,
        )
        for raw in raws:
            text = _decode_response(tokenizer, raw.response_ids, prompt.stop_strings)
            rollouts.append(_raw_to_rollout(raw, device, text, rollout_idx=len(rollouts)))
    return rollouts


def sample_group(
    model: torch.nn.Module,
    tokenizer: Any | None,
    task: Task,
    n: int,
    *,
    max_new_tokens: int,
    kind: str = "base",
    group_id: int = 0,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    seed: int | None = None,
    enable_thinking: bool | None = None,
    system_prompt: str | None = None,
    stop_strings: Sequence[str] = (),
    eos_token_ids: Sequence[int] | int | None = None,
    batch_size: int | None = None,
    stop_impl: str = "auto",
    allow_eval_split: bool = False,
    synthetic_parity_shaping: float = 0.25,
    fast_decode: bool = False,
) -> RolloutGroup:
    """Sample, verify and advantage-normalise one GRPO group for ``task``.

    Real tasks: the prompt is built with ``build_prompt(task, tokenizer, kind, ...)``, ``n``
    rollouts are sampled (:func:`generate_group`), each is verified against ``task.answer``
    (reward 1.0 if correct else 0.0) and group advantages are computed.

    Synthetic tasks (``task.is_synthetic``): ``tokenizer`` may be ``None``; the prompt is
    ``task.prompt_ids``; the reward is :func:`synthetic_reward`; EOS ids come from
    ``eos_token_ids`` only (pass one to exercise early termination, omit for fixed-length
    responses).  The returned structure is identical to the real path.

    Args:
        stop_strings: extra stop strings on top of the prompt kind's own (the only ones for
            ``kind="raw"``).
        allow_eval_split: sampling from a task whose split is not ``"train"`` raises ``ValueError``
            unless this is ``True``.  Leave it ``False`` for anything that feeds an optimizer.
        (other arguments as in :func:`generate_group`.)

    Returns:
        :class:`RolloutGroup`; check ``.degenerate`` -- a degenerate group has all-zero advantages
        and contributes no gradient.
    """
    if not task.is_train and not allow_eval_split:
        raise ValueError(
            f"task {task.task_id!r} comes from split {task.split!r}, not 'train'. Refusing to sample "
            "training rollouts from evaluation data (pass allow_eval_split=True only for analysis)."
        )
    if n <= 0:
        return _finalize_group([], task.task_id, group_id)

    if task.is_synthetic:
        if seed is not None:
            torch.manual_seed(int(seed))
        device = _model_device(model)
        eos = _as_id_list(eos_token_ids)
        chunk = n if batch_size is None else max(1, int(batch_size))
        rollouts: list[Rollout] = []
        for start in range(0, n, chunk):
            raws = _generate_token_batch(
                model,
                [list(task.prompt_ids or ())] * min(chunk, n - start),
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                eos_token_ids=eos,
                pad_token_id=None,
                fast_decode=fast_decode,
            )
            for raw in raws:
                rollouts.append(_score_synthetic(raw, task, device, eos, synthetic_parity_shaping))
        return _finalize_group(rollouts, task.task_id, group_id)

    if tokenizer is None:
        raise ValueError("a tokenizer is required for non-synthetic tasks")
    prompt = build_prompt(
        task, tokenizer, kind, enable_thinking=enable_thinking, system_prompt=system_prompt, stop_strings=stop_strings
    )
    rollouts = generate_group(
        model,
        tokenizer,
        prompt,
        n,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        seed=seed,
        eos_token_ids=eos_token_ids,
        batch_size=batch_size,
        stop_impl=stop_impl,
        fast_decode=fast_decode,
    )
    for r in rollouts:
        check = verify_response(
            r.response_text,
            task.answer,
            stop_strings=prompt.stop_strings,
            starts_in_thinking=prompt.starts_in_thinking,
        )
        r.prediction, r.correct, r.reward, r.gold = check.prediction, check.correct, float(check.correct), task.answer
    return _finalize_group(rollouts, task.task_id, group_id)


def _score_synthetic(
    raw: _RawGeneration, task: Task, device: torch.device, eos: Sequence[int], parity_shaping: float
) -> Rollout:
    """Synthetic rollout with reward; EOS ids are excluded from the scored response."""
    scored = [t for t in raw.response_ids if t not in set(eos)]
    reward, correct = synthetic_reward(scored, int(task.target_token), parity_shaping=parity_shaping)
    return _raw_to_rollout(
        raw,
        device,
        " ".join(str(t) for t in raw.response_ids),
        reward=reward,
        correct=correct,
        prediction=str(task.target_token) if correct else None,
        gold=task.answer,
    )


def collect_groups(
    model: torch.nn.Module,
    tokenizer: Any | None,
    tasks: Sequence[Task],
    *,
    group_size: int,
    max_new_tokens: int,
    num_groups: int | None = None,
    min_signal_rollouts: int | None = None,
    seed: int | None = None,
    first_group_id: int = 0,
    on_group: Callable[[RolloutGroup], None] | None = None,
    **sample_kwargs: Any,
) -> list[RolloutGroup]:
    """Sample one GRPO group per task, in task order, until a stopping rule is met.

    Args:
        tasks: tasks to draw from (each used at most once; train-split unless
            ``allow_eval_split=True`` is passed through ``sample_kwargs``).
        group_size: rollouts per group.
        num_groups: stop after this many groups (degenerate ones included).
        min_signal_rollouts: stop as soon as at least this many rollouts with a NON-ZERO advantage
            (i.e. from non-degenerate groups) have been collected.
        seed: group ``k`` is sampled with seed ``seed + k`` (``None``: global RNG state as is).
        first_group_id: ``group_id`` of the first group; later groups count up from it.
        on_group: optional callback invoked with every finished group (logging, incremental save).
        **sample_kwargs: forwarded to :func:`sample_group` (``kind``, ``temperature``, ...).

    Sampling stops at the first satisfied rule, or when ``tasks`` is exhausted -- so the result can
    hold fewer signal rollouts than requested; callers must check (``signal_rollouts``).

    Returns:
        ALL sampled groups, degenerate ones included, so that the fraction of groups without
        learning signal can be reported honestly (:func:`summarize_groups`).
    """
    if group_size <= 0:
        raise ValueError("group_size must be > 0")
    groups: list[RolloutGroup] = []
    n_signal = 0
    for k, task in enumerate(tasks):
        if num_groups is not None and len(groups) >= num_groups:
            break
        if min_signal_rollouts is not None and n_signal >= min_signal_rollouts:
            break
        group = sample_group(
            model,
            tokenizer,
            task,
            group_size,
            max_new_tokens=max_new_tokens,
            group_id=first_group_id + k,
            seed=None if seed is None else int(seed) + k,
            **sample_kwargs,
        )
        groups.append(group)
        n_signal += len(signal_rollouts([group]))
        if on_group is not None:
            on_group(group)
    return groups


def signal_rollouts(groups: Iterable[RolloutGroup]) -> list[Rollout]:
    """Rollouts that carry a policy-gradient signal: members of non-degenerate groups whose
    advantage is non-zero, in order."""
    return [r for g in groups if not g.degenerate for r in g.rollouts if r.advantage != 0.0]


# ======================================================================================
# Greedy held-out evaluation
# ======================================================================================

@dataclass
class EvalResult:
    """Greedy evaluation outcome; every list is aligned with ``task_ids`` (input task order).

    ``correct`` is the per-task verdict to use for paired comparisons between two models evaluated
    on the same tasks.  ``accuracy = n_correct / n`` (0.0 when ``n == 0``).
    """

    task_ids: list[str]
    correct: list[bool]
    predictions: list[str | None]
    truncated: list[bool]
    response_lens: list[int]
    response_texts: list[str]
    accuracy: float
    n: int
    n_correct: int
    frac_truncated: float
    frac_no_answer: float

    def to_dict(self, include_texts: bool = False) -> dict[str, Any]:
        """JSON-serialisable dict (response texts omitted unless ``include_texts``)."""
        d = {
            "task_ids": self.task_ids,
            "correct": self.correct,
            "predictions": self.predictions,
            "truncated": self.truncated,
            "response_lens": self.response_lens,
            "accuracy": self.accuracy,
            "n": self.n,
            "n_correct": self.n_correct,
            "frac_truncated": self.frac_truncated,
            "frac_no_answer": self.frac_no_answer,
        }
        if include_texts:
            d["response_texts"] = self.response_texts
        return d


def evaluate(
    model: torch.nn.Module,
    tokenizer: Any | None,
    tasks: Sequence[Task],
    *,
    max_new_tokens: int,
    kind: str = "base",
    batch_size: int = 8,
    enable_thinking: bool | None = None,
    system_prompt: str | None = None,
    stop_strings: Sequence[str] = (),
    eos_token_ids: Sequence[int] | int | None = None,
    stop_impl: str = "auto",
    fast_decode: bool = False,
) -> EvalResult:
    """Greedy (``do_sample=False``) evaluation of ``model`` on ``tasks`` with batched decoding.

    Prompts are sorted by token length, batched, LEFT-padded with an attention mask inside this
    module (independent of ``tokenizer.padding_side``), decoded greedily with the same EOS / stop
    string handling as sampling, and verified with the same verifier.  The model's train/eval mode
    is restored afterwards and no RNG is consumed.

    Determinism: identical inputs, ``batch_size``, device and dtype give identical outputs.  With
    low-precision dtypes (bf16) a different ``batch_size`` changes the padding and can flip a
    near-tie argmax, so compare models using the SAME ``batch_size`` and task order.

    Synthetic tasks are supported with ``tokenizer=None`` (success = target token in the greedy
    response; EOS ids from ``eos_token_ids`` only).  Real and synthetic tasks cannot be mixed.

    Returns:
        :class:`EvalResult` aligned with the input task order.
    """
    tasks = list(tasks)
    n = len(tasks)
    if n == 0:
        return EvalResult([], [], [], [], [], [], 0.0, 0, 0, 0.0, 0.0)
    synthetic = [t.is_synthetic for t in tasks]
    if any(synthetic) and not all(synthetic):
        raise ValueError("cannot mix synthetic and real tasks in one evaluate() call")
    is_synth = all(synthetic)
    if not is_synth and tokenizer is None:
        raise ValueError("a tokenizer is required for non-synthetic tasks")
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")

    if is_synth:
        prompt_ids = [list(t.prompt_ids or ()) for t in tasks]
        stops: list[tuple[str, ...]] = [()] * n
        starts_thinking: list[bool] = [False] * n
        eos = _as_id_list(eos_token_ids)
        pad = None
    else:
        prompts = [
            build_prompt(
                t, tokenizer, kind, enable_thinking=enable_thinking, system_prompt=system_prompt, stop_strings=stop_strings
            )
            for t in tasks
        ]
        prompt_ids = [p.encode(tokenizer) for p in prompts]
        stops = [p.stop_strings for p in prompts]
        starts_thinking = [p.starts_in_thinking for p in prompts]
        eos = resolve_eos_token_ids(model, tokenizer, eos_token_ids)
        pad = getattr(tokenizer, "pad_token_id", None)

    correct = [False] * n
    predictions: list[str | None] = [None] * n
    truncated = [False] * n
    lens = [0] * n
    texts = [""] * n
    order = sorted(range(n), key=lambda i: (len(prompt_ids[i]), i))
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        raws = _generate_token_batch(
            model,
            [prompt_ids[i] for i in idx],
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_ids=eos,
            pad_token_id=pad,
            tokenizer=None if is_synth else tokenizer,
            stop_strings=stops[idx[0]],
            stop_impl=stop_impl,
            fast_decode=fast_decode,
        )
        for i, raw in zip(idx, raws):
            truncated[i] = raw.finish_reason == "length"
            lens[i] = len(raw.response_ids)
            if is_synth:
                scored = [t for t in raw.response_ids if t not in set(eos)]
                _, ok = synthetic_reward(scored, int(tasks[i].target_token), parity_shaping=0.0)
                correct[i] = ok
                predictions[i] = str(tasks[i].target_token) if ok else None
                texts[i] = " ".join(str(t) for t in raw.response_ids)
            else:
                texts[i] = _decode_response(tokenizer, raw.response_ids, stops[i])
                check = verify_response(
                    texts[i],
                    tasks[i].answer,
                    stop_strings=stops[i],
                    starts_in_thinking=starts_thinking[i],
                )
                correct[i], predictions[i] = check.correct, check.prediction
    n_correct = sum(correct)
    return EvalResult(
        task_ids=[t.task_id for t in tasks],
        correct=correct,
        predictions=predictions,
        truncated=truncated,
        response_lens=lens,
        response_texts=texts,
        accuracy=n_correct / n,
        n=n,
        n_correct=n_correct,
        frac_truncated=sum(truncated) / n,
        frac_no_answer=sum(1 for p in predictions if p is None) / n,
    )


# ======================================================================================
# Persistence and statistics
# ======================================================================================

def _flatten_rollouts(items: Iterable[Rollout | RolloutGroup]) -> list[Rollout]:
    flat: list[Rollout] = []
    for item in items:
        if isinstance(item, RolloutGroup):
            flat.extend(item.rollouts)
        else:
            flat.append(item)
    return flat


def write_rollouts_jsonl(
    path: str | Path,
    rollouts: Iterable[Rollout | RolloutGroup],
    *,
    meta: dict[str, Any] | None = None,
    append: bool = False,
) -> int:
    """Write rollouts (or whole groups) as JSONL, one record per rollout; returns the record count.

    Record keys: ``task_id, group_id, rollout_idx, prompt_ids, response_ids, reward, advantage,
    truncated, finish_reason, response_text, prediction, correct, gold``.

    ``meta`` (optional, JSON-serialisable) is written as a first line ``{"__meta__": {...}}``.
    Token ids are only meaningful for the tokenizer / model that produced them, so store at least
    the model name and sampling settings there and check them when another gate reuses the file.
    With ``append=True`` records are appended and ``meta`` is only written if the file is new/empty.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = _flatten_rollouts(rollouts)
    fresh = not (append and path.exists() and path.stat().st_size > 0)
    with open(path, "a" if append else "w", encoding="utf-8") as f:
        if meta is not None and fresh:
            f.write(json.dumps({_META_KEY: meta}) + "\n")
        for r in flat:
            f.write(json.dumps(r.to_record()) + "\n")
    return len(flat)


def read_rollouts_jsonl(
    path: str | Path, *, device: torch.device | str | None = None, limit: int | None = None
) -> list[Rollout]:
    """Read rollouts written by :func:`write_rollouts_jsonl` (the meta line is skipped).

    Returns :class:`Rollout` objects with ``input_ids`` ``[1, T]`` on ``device``; use
    :func:`regroup_rollouts` to rebuild the GRPO groups.  Raises ``ValueError`` (with the line
    number) for records missing a required key.
    """
    rollouts: list[Rollout] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if isinstance(record, dict) and _META_KEY in record:
                continue
            try:
                rollouts.append(Rollout.from_record(record, device=device))
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{path}:{line_no + 1}: {exc}") from exc
            if limit is not None and len(rollouts) >= limit:
                break
    return rollouts


def read_rollouts_meta(path: str | Path) -> dict[str, Any]:
    """The ``__meta__`` dict of a rollout JSONL file (``{}`` if the file has no meta line)."""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if isinstance(record, dict) and _META_KEY in record:
                return dict(record[_META_KEY])
            return {}
    return {}


def regroup_rollouts(rollouts: Iterable[Rollout]) -> list[RolloutGroup]:
    """Rebuild :class:`RolloutGroup` objects from flat rollouts, keyed by ``(group_id, task_id)``
    in first-seen order.  Stored rewards and advantages are kept as-is (not recomputed);
    ``degenerate`` is recomputed from the stored rewards."""
    buckets: dict[tuple[int, str], list[Rollout]] = {}
    for r in rollouts:
        buckets.setdefault((int(r.group_id), r.task_id), []).append(r)
    groups: list[RolloutGroup] = []
    for (group_id, task_id), members in buckets.items():
        rewards = [float(r.reward) for r in members]
        adv = group_advantages(rewards)
        groups.append(
            RolloutGroup(
                task_id=task_id,
                group_id=group_id,
                rollouts=members,
                rewards=rewards,
                advantages=[float(r.advantage) for r in members],
                degenerate=adv.degenerate,
                mean_reward=adv.mean,
                reward_std=adv.std,
            )
        )
    return groups


def length_stats(rollouts: Iterable[Rollout | RolloutGroup]) -> dict[str, float]:
    """Length statistics over rollouts (or groups).

    Keys: ``n``; response token lengths ``response_len_mean / _median / _max / _min``; total
    sequence lengths ``seq_len_mean / _max``; ``frac_truncated`` (hit the token budget) and
    ``frac_eos`` / ``frac_stop`` (how the others ended).  All values are 0.0 for an empty input.
    """
    flat = _flatten_rollouts(rollouts)
    keys = (
        "response_len_mean",
        "response_len_median",
        "response_len_max",
        "response_len_min",
        "seq_len_mean",
        "seq_len_max",
        "frac_truncated",
        "frac_eos",
        "frac_stop",
    )
    if not flat:
        return {"n": 0.0, **{k: 0.0 for k in keys}}
    resp = [r.response_len for r in flat]
    seq = [r.seq_len for r in flat]
    n = len(flat)
    return {
        "n": float(n),
        "response_len_mean": float(statistics.fmean(resp)),
        "response_len_median": float(statistics.median(resp)),
        "response_len_max": float(max(resp)),
        "response_len_min": float(min(resp)),
        "seq_len_mean": float(statistics.fmean(seq)),
        "seq_len_max": float(max(seq)),
        "frac_truncated": sum(1 for r in flat if r.truncated) / n,
        "frac_eos": sum(1 for r in flat if r.finish_reason == "eos") / n,
        "frac_stop": sum(1 for r in flat if r.finish_reason == "stop") / n,
    }


def summarize_groups(groups: Sequence[RolloutGroup]) -> dict[str, float]:
    """Run-level summary: ``n_groups``, ``n_rollouts``, ``frac_degenerate`` (groups with zero
    reward variance, i.e. no gradient signal), ``mean_reward``, ``pass_rate`` (fraction of rollouts
    verified correct), ``frac_no_answer`` (rollouts without an extracted answer), plus every key of
    :func:`length_stats` except ``n``."""
    flat = _flatten_rollouts(groups)
    stats = length_stats(flat)
    stats.pop("n")
    n = len(flat)
    return {
        "n_groups": float(len(groups)),
        "n_rollouts": float(n),
        "frac_degenerate": (sum(1 for g in groups if g.degenerate) / len(groups)) if groups else 0.0,
        "mean_reward": (sum(r.reward for r in flat) / n) if n else 0.0,
        "pass_rate": (sum(1 for r in flat if r.correct) / n) if n else 0.0,
        "frac_no_answer": (sum(1 for r in flat if r.prediction is None) / n) if n else 0.0,
        **stats,
    }
