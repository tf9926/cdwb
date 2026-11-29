"""Real-model long-range dependency stress test for CDWB.

Question this module answers
----------------------------
When the token that carries the loss (a "decision" token) depends on a fact stated early in a long
context, possibly only through an intermediate statement in the middle (the "bridge"), does the
CDWB active set U (local windows + 1-2 hops of attention-selected anchors) keep the gradient that
exact backprop sends to the early fact tokens?

Why this is not circular (unlike `cdwb.synthetic_bench`)
--------------------------------------------------------
`cdwb.synthetic_bench` PLANTS the dependency as additive attention-logit biases and then checks
that an attention-following selector finds the planted attention path. That only tests the
selection code. Here nothing is planted:

* The sequences are natural-language documents (several templates, randomised entities, values
  and filler). The dependency exists only if the MODEL uses it.
* Every example must pass two validity checks on the model under test before it is measured:
    (a) behavioural dependence: the log-probability of the correct answer drops by at least
        `min_logprob_drop` nats when the early fact value is replaced by a different value, and
        (for multi-hop examples) when each bridge is redirected to a distractor;
    (b) gradient dependence: under EXACT backprop a non-trivial share of the input-embedding
        gradient lands on the fact tokens (norm share and per-token enrichment over filler).
  Examples that fail are excluded AND counted. Too few valid examples -> INCONCLUSIVE.
* The reference for "what should be recovered" is the exact gradient, not the attention map.
* An attention-free ORACLE control (fact and bridge sentences forced into U at the same budget)
  shows how much of the result is due to attention following.

What the measurements can and cannot say
----------------------------------------
* Check (a) shows the answer depends on the fact and on the bridge. It does NOT show that the
  model routes the fact through the bridge tokens' hidden states (it may attend to the fact
  directly from the answer position once the bridge told it where to look). The optional routing
  diagnostic (`bridge_mediated_fraction`) measures that with the CDWB mechanism itself: the share
  of the exact fact-token gradient that disappears when only the bridge tokens are detached.
* If a fact token is outside U its hidden-state gradient is exactly zero at every layer, so the
  recovered fact-token gradient is exactly zero; the fact-gradient cosine is then DEFINED as 0.
* The oracle is a reference that knows the spans. It is not a mathematical upper bound: credit
  that flows through filler tokens is lost by the oracle too.
* Confidence intervals are over the randomised entities / values / filler for the FIXED set of
  templates in this file; they do not cover "all possible long-range dependencies".

Sequence layout (token positions, 0-based, `full_ids` coordinates):

    [bos] [chat prefix] preamble | filler | FACT block (target fact + distractor facts) | filler |
    BRIDGE 1 | filler | ... | BRIDGE h-1 | filler | question | [chat suffix] | lead-in | ANSWER

The model input is `full_ids[:-1]` (length T); the decision tokens S are the positions whose
next-token logits predict the answer tokens, `S = [answer_start - 1, len(full_ids) - 1)`; the loss
is the mean next-token cross-entropy at S.

Nothing in this module downloads anything. Tokenizer contract: `encode(text,
add_special_tokens=False) -> list[int]` (plus `apply_chat_template` for `prompt_format="chat"`).
"""

from __future__ import annotations

import math
import random
import re
import time
import warnings
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cdwb.gate_stats import (
    ConfidenceInterval,
    GateVerdict,
    mdd_from_se,
    mean_ci,
    paired_diff_ci,
)
from cdwb.gradstats import grad_fidelity_on_device, snapshot_grads_on_device
from cdwb.hooks import (
    CDWBContext,
    extract_inactive_attention_mass,
    extract_layer_attentions_for_queries,
    get_decoder_layers,
    verify_inactive_grad_zero,
)
from cdwb.metrics import compute_adjoint_weighted_leak_from_tail_mass
from cdwb.selection import ActiveSetResult, select_active_set

GATE_NAME = "Gate B: long-range / 2-hop dependency stress test (real model)"

#: Template families. All support `num_hops` in {1, 2, 3}.
TEMPLATES = ("code", "town", "count")

#: Methods the gate can measure. `oracle` is the attention-free span-aware control.
ALL_METHODS = ("cdwb_2hop", "cdwb_1hop", "no_anchor", "random", "window_zero", "oracle")
DEFAULT_METHODS = ALL_METHODS
#: Methods the verdict criteria need.
REQUIRED_METHODS = ("cdwb_2hop", "cdwb_1hop", "no_anchor", "random")

_METHOD_SPECS: dict[str, dict[str, Any]] = {
    "cdwb_2hop": dict(mode="cdwb", num_hops=2),
    "cdwb_1hop": dict(mode="cdwb", num_hops=1),
    "no_anchor": dict(mode="no_anchor", num_hops=1),
    "random": dict(mode="random", num_hops=1),
    "window_zero": dict(mode="window_zero", num_hops=2),
}


# ============================================================================================
# Stub tokenizer (tests / --tiny-debug only)
# ============================================================================================


class WordStubTokenizer:
    """Lossless word-level tokenizer with a growing vocabulary (NOT a real tokenizer).

    Used for CPU tests and `--tiny-debug`, where no pretrained tokenizer may be downloaded. Pieces
    are: a run of letters with an optional leading space, a single digit with an optional leading
    space, any other non-space character with an optional leading space, or one whitespace
    character. `decode(encode(text)) == text` for any text.

    Ids are assigned in first-seen order (0 = `<pad>`, 1 = `<bos>`), so the vocabulary is
    deterministic for a deterministic sequence of `encode` calls. `vocab_size` is the number of
    ids assigned so far; build all sequences BEFORE sizing a model's embedding table.
    """

    _PIECE = re.compile(r" ?[A-Za-z]+| ?\d| ?[^\sA-Za-z\d]|\s")

    def __init__(self) -> None:
        self._piece_to_id: dict[str, int] = {"<pad>": 0, "<bos>": 1}
        self._id_to_piece: list[str] = ["<pad>", "<bos>"]
        self.pad_token_id = 0
        self.bos_token_id: Optional[int] = None  # like Qwen: no BOS by default
        self.eos_token_id: Optional[int] = None
        self.chat_template = "stub-chatml"

    @property
    def vocab_size(self) -> int:
        return len(self._id_to_piece)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        for piece in self._PIECE.findall(text):
            idx = self._piece_to_id.get(piece)
            if idx is None:
                idx = len(self._id_to_piece)
                self._piece_to_id[piece] = idx
                self._id_to_piece.append(piece)
            ids.append(idx)
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        pieces = []
        for i in ids:
            if skip_special_tokens and int(i) in (0, 1):
                continue
            pieces.append(self._id_to_piece[int(i)])
        return "".join(pieces)

    def apply_chat_template(
        self,
        conversation: Sequence[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        **_kwargs: Any,
    ) -> str:
        """ChatML-like rendering (text only), enough to exercise `prompt_format="chat"`."""
        if tokenize:
            raise ValueError("WordStubTokenizer.apply_chat_template only supports tokenize=False.")
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in conversation)
        if add_generation_prompt:
            text += "<|im_start|>assistant\n"
        return text


# ============================================================================================
# Text material: entities, values, filler
# ============================================================================================

_NAMES = (
    "Alice", "Marcus", "Priya", "Tobias", "Elena", "Victor", "Naomi", "Gregor",
    "Sofia", "Daniel", "Ingrid", "Rafael", "Helen", "Oscar", "Lydia", "Felix",
)
_TOWNS = (
    "Harlow", "Brimley", "Castor", "Dunmore", "Eastvale", "Farnham", "Glenrock", "Holbrook",
    "Ivydale", "Kestrel", "Larkspur", "Marlow", "Norwood", "Oakhurst", "Penrose", "Redfield",
)
_INSTRUMENTS = (
    "violin", "cello", "flute", "trumpet", "clarinet", "harp", "banjo", "oboe",
    "piano", "guitar", "accordion", "mandolin",
)
_CODE_ATTRS = ("locker code", "badge number", "desk extension", "parking permit number")
_PLACES = (
    "storage room", "supply cabinet", "server closet", "archive room", "bicycle shed",
    "mail room", "roof terrace door", "side gate",
)
_DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
_ROLES = (
    "chaired the {day} meeting",
    "locked the office on {day}",
    "ordered the new projector",
    "signed for the courier delivery",
    "watered the plants in the lobby",
    "updated the visitor log",
    "replaced the toner on {day}",
    "opened the building on {day}",
)
_TEAMS = (
    "finance", "design", "logistics", "catering", "security", "research", "marketing",
    "maintenance", "legal", "training", "purchasing", "support",
)
_SMALL_NUMBERS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7}

_PREAMBLES = (
    "The following notes were kept by the office manager of a small firm over several weeks. "
    "They are reproduced in the order in which they were written.",
    "What follows is the running log of the front desk at a mid-sized company. Entries were "
    "added whenever something worth recording happened.",
    "These are the day-to-day notes of the facilities coordinator. Nothing has been removed or "
    "reordered.",
)

_FILL_ROOMS = (
    "kitchen", "lobby", "meeting room", "copy room", "break room", "reception area", "basement",
    "stairwell", "back office", "corridor", "cloakroom", "canteen",
)
_FILL_ADJ = (
    "old", "grey", "broken", "spare", "new", "small", "large", "dusty", "blue", "wooden",
    "narrow", "heavy",
)
_FILL_TIME = ("morning", "afternoon", "evening", "lunch hour")
_FILL_SUPPLY = (
    "paper towels", "envelopes", "printer paper", "tea bags", "light bulbs", "pens", "folders",
    "batteries", "staples", "cleaning cloths", "coffee filters", "sticky notes",
)

#: Filler sentences: plausible office-log entries with no digits, no person names, no towns and
#: no statement that could answer any of the template questions.
_FILLER_TEMPLATES = (
    "The {adj} printer near the {room} jammed again during the {time}.",
    "Someone left a {adj} umbrella by the {room} door, and it was still there in the {time}.",
    "The delivery of {supply} arrived later than expected because of roadworks.",
    "A reminder was posted about keeping the {room} tidy after lunch.",
    "The heating in the {room} was turned down after several complaints.",
    "It rained for most of the {time}, so the windows in the {room} stayed shut.",
    "The {supply} ran low, and a fresh order was placed with the usual supplier.",
    "The coffee machine in the {room} was descaled and now works properly.",
    "A technician came to look at the {adj} radiator in the {room}.",
    "The plants beside the {room} were moved closer to the window.",
    "Nobody could find the key for the {adj} cupboard for most of the {time}.",
    "The carpet in the {room} was cleaned over the weekend.",
    "The lights in the {room} flickered briefly during the {time}.",
    "A box of {supply} was found behind the {adj} shelf in the {room}.",
    "The recycling bins were emptied earlier than usual.",
    "The lift was out of service for a while in the {time}.",
    "The noticeboard in the {room} was cleared of out-of-date posters.",
    "There was a short fire drill in the {time}, and everyone gathered outside.",
    "The window cleaner came by and worked through the {time}.",
    "The clock in the {room} was running slow and had to be reset.",
    "Fresh {supply} were put out in the {room} before the {time} visitors arrived.",
    "The blinds in the {room} were replaced with {adj} ones.",
    "The vending machine swallowed a coin and refused to give anything back.",
    "A parcel was left at the front desk without a label.",
    "The bulb in the {room} burned out and a spare was fitted.",
    "The floor outside the {room} was slippery after the cleaners had been through.",
    "The {adj} chairs from the {room} were stacked along the wall.",
    "The water cooler was refilled twice during the {time}.",
    "The front door stuck again and had to be pushed hard to open.",
    "The {adj} filing cabinet was moved out of the {room}.",
    "The network was slow for most of the {time}, but nobody found out why.",
    "The stock of {supply} was checked and the shelf was tidied.",
    "A smell of paint lingered in the {room} until the {time}.",
    "The {adj} kettle in the {room} was finally thrown away.",
    "Somebody propped the {room} door open to let in some air.",
    "The cleaners asked for more {supply} to be kept in the {room}.",
    "A pigeon got into the {room} and took most of the {time} to leave.",
    "The {adj} rug by the entrance was taken away for repair.",
    "The alarm was tested in the {time} and switched off again straight away.",
    "A draught from the {room} window made the {time} uncomfortable.",
)


def _filler_sentence(rng: random.Random) -> str:
    template = rng.choice(_FILLER_TEMPLATES)
    return template.format(
        adj=rng.choice(_FILL_ADJ),
        room=rng.choice(_FILL_ROOMS),
        time=rng.choice(_FILL_TIME),
        supply=rng.choice(_FILL_SUPPLY),
    )


def _capitalize_first(text: str) -> str:
    return text[:1].upper() + text[1:]


def _sample(rng: random.Random, pool: Sequence[Any], k: int) -> list[Any]:
    """Sample k items, without replacement while the pool lasts, then with replacement."""
    pool = list(pool)
    if k <= len(pool):
        return rng.sample(pool, k)
    return rng.sample(pool, len(pool)) + [rng.choice(pool) for _ in range(k - len(pool))]


@dataclass
class _Scenario:
    """Text-level description of one example (before tokenisation).

    `facts[0]` is the target fact, the rest are distractors; each fact / bridge is a
    `(prefix, value_or_key, suffix)` triple whose middle part is what a corruption replaces.
    """

    preamble: str
    facts: list[tuple[str, str, str]]
    fact_alternatives: list[str]
    bridges: list[tuple[str, str, str]]
    bridge_alternatives: list[list[str]]
    question: str
    lead_in: str
    answer: str
    meta: dict[str, Any] = field(default_factory=dict)


def _scenario_code(rng: random.Random, num_hops: int, num_distractors: int) -> _Scenario:
    """Alias chain: `X's code is V` ... `the code for P is the same as X's code` ... answer V."""
    n_bridges = num_hops - 1
    attr = rng.choice(_CODE_ATTRS)
    names = _sample(rng, _NAMES, num_distractors + 2)
    target, distractors, spare = names[0], names[1 : 1 + num_distractors], names[-1]
    lead_digits = _sample(rng, range(1, 10), num_distractors + 4)
    codes = [f"{d}{rng.randrange(0, 1000):03d}" for d in lead_digits]
    value, d_values, alt_values = codes[0], codes[1 : 1 + num_distractors], codes[1 + num_distractors :]

    facts = [(f" {target}'s {attr} is", f" {value}", ".")]
    facts += [(f" {d}'s {attr} is", f" {v}", ".") for d, v in zip(distractors, d_values)]

    places = _sample(rng, _PLACES, n_bridges)
    bridges: list[tuple[str, str, str]] = []
    bridge_alts: list[list[str]] = []
    prev_ref = f" {target}'s {attr}"
    for place in places:
        bridges.append((f" The code for the {place} is the same as", prev_ref, "."))
        bridge_alts.append([f" {d}'s {attr}" for d in distractors] or [f" {spare}'s {attr}"])
        prev_ref = f" the code for the {place}"

    if n_bridges == 0:
        question = f"What is {target}'s {attr}?"
        lead_in = f"{target}'s {attr} is"
    else:
        question = f"What is the code for the {places[-1]}?"
        lead_in = f"The code for the {places[-1]} is"
    return _Scenario(
        preamble=rng.choice(_PREAMBLES),
        facts=facts,
        fact_alternatives=[f" {v}" for v in alt_values],
        bridges=bridges,
        bridge_alternatives=bridge_alts,
        question=question,
        lead_in=lead_in,
        answer=f" {value}",
        meta={"entity": target, "value": value, "distractors": distractors, "answer_is_copy": True},
    )


def _scenario_town(rng: random.Random, num_hops: int, num_distractors: int) -> _Scenario:
    """Relation chain: `X comes from V` ... `the person who did R was X` ... answer V."""
    n_bridges = num_hops - 1
    if rng.random() < 0.5:
        fact_verb, values, question_fmt = "comes from the town of", _TOWNS, "Which town does {who} come from?"
    else:
        fact_verb, values, question_fmt = "plays the", _INSTRUMENTS, "Which instrument does {who} play?"
    names = _sample(rng, _NAMES, num_distractors + 2)
    target, distractors, spare = names[0], names[1 : 1 + num_distractors], names[-1]
    vals = _sample(rng, values, num_distractors + 4)
    value, d_values, alt_values = vals[0], vals[1 : 1 + num_distractors], vals[1 + num_distractors :]

    facts = [(f" {target} {fact_verb}", f" {value}", ".")]
    facts += [(f" {d} {fact_verb}", f" {v}", ".") for d, v in zip(distractors, d_values)]

    roles = [r.format(day=rng.choice(_DAYS)) for r in _sample(rng, _ROLES, n_bridges)]
    bridges: list[tuple[str, str, str]] = []
    bridge_alts: list[list[str]] = []
    prev_ref = f" {target}"
    for role in roles:
        bridges.append((f" The person who {role} was", prev_ref, "."))
        bridge_alts.append([f" {d}" for d in distractors] or [f" {spare}"])
        prev_ref = f" the same person who {role}"

    who = target if n_bridges == 0 else f"the person who {roles[-1]}"
    return _Scenario(
        preamble=rng.choice(_PREAMBLES),
        facts=facts,
        fact_alternatives=[f" {v}" for v in alt_values],
        bridges=bridges,
        bridge_alternatives=bridge_alts,
        question=question_fmt.format(who=who),
        lead_in=f"{_capitalize_first(who)} {fact_verb}",
        answer=f" {value}",
        meta={"entity": target, "value": value, "distractors": distractors, "answer_is_copy": True},
    )


def _scenario_count(rng: random.Random, num_hops: int, num_distractors: int) -> _Scenario:
    """Derived quantity: `team A has N members` ... `team B has k more than team A` ... answer N+k.

    For `num_hops >= 2` the answer string appears nowhere in the context (it must be computed).
    """
    n_bridges = num_hops - 1
    teams = _sample(rng, _TEAMS, n_bridges + num_distractors + 2)
    chain, distractors, spare = teams[: n_bridges + 1], teams[n_bridges + 1 : -1], teams[-1]
    tens = _sample(rng, range(2, 9), num_distractors + 4)
    numbers = [10 * t + rng.randrange(0, 10) for t in tens]
    value, d_values, alt_values = numbers[0], numbers[1 : 1 + num_distractors], numbers[1 + num_distractors :]

    facts = [(f" The {chain[0]} team has", f" {value}", " members.")]
    facts += [(f" The {d} team has", f" {v}", " members.") for d, v in zip(distractors, d_values)]

    # Increments are chosen so that the answer equals no number stated in the context (a
    # distractor or a corrupted fact value equal to the answer would let the model "copy" it).
    stated = set(numbers)
    words = [rng.choice(sorted(_SMALL_NUMBERS)) for _ in range(n_bridges)]
    for _ in range(50):
        if value + sum(_SMALL_NUMBERS[w] for w in words) not in stated:
            break
        words = [rng.choice(sorted(_SMALL_NUMBERS)) for _ in range(n_bridges)]

    bridges: list[tuple[str, str, str]] = []
    bridge_alts: list[list[str]] = []
    total = value
    for i in range(n_bridges):
        word = words[i]
        total += _SMALL_NUMBERS[word]
        bridges.append(
            (f" The {chain[i + 1]} team has {word} more members than", f" the {chain[i]} team", ".")
        )
        bridge_alts.append([f" the {d} team" for d in distractors] or [f" the {spare} team"])

    return _Scenario(
        preamble=rng.choice(_PREAMBLES),
        facts=facts,
        fact_alternatives=[f" {v}" for v in alt_values],
        bridges=bridges,
        bridge_alternatives=bridge_alts,
        question=f"How many members does the {chain[-1]} team have?",
        lead_in=f"The {chain[-1]} team has",
        answer=f" {total}",
        meta={
            "entity": chain[0],
            "value": value,
            "distractors": distractors,
            "answer_is_copy": n_bridges == 0,
        },
    )


_SCENARIOS: dict[str, Callable[[random.Random, int, int], _Scenario]] = {
    "code": _scenario_code,
    "town": _scenario_town,
    "count": _scenario_count,
}


# ============================================================================================
# Examples
# ============================================================================================


@dataclass
class CorruptVariant:
    """A copy of an example's token sequence with ONE span replaced.

    Attributes:
        kind: `"fact"` (the target fact's value replaced by another value) or `"bridge"` (a
            bridge redirected to a distractor entity).
        index: Bridge index (0 for the fact).
        full_ids: Token ids including the (unchanged) answer tokens.
        answer_start: Position of the first answer token in `full_ids`.
        changed_span: Half-open `(start, end)` of the replaced tokens in `full_ids`.
        same_length: True iff the replacement has as many tokens as the original span (then the
            two sequences are aligned position by position).
        replacement_text: The replacement text.
    """

    kind: str
    index: int
    full_ids: list[int]
    answer_start: int
    changed_span: tuple[int, int]
    same_length: bool
    replacement_text: str

    @property
    def input_ids(self) -> list[int]:
        return self.full_ids[:-1]

    @property
    def decision_indices(self) -> list[int]:
        return list(range(self.answer_start - 1, len(self.full_ids) - 1))


@dataclass
class LongRangeExample:
    """One teacher-forced long-range dependency example.

    All spans are half-open `(start, end)` token ranges in `full_ids` coordinates. `spans` keys:
    `bos`, `chat_prefix`, `preamble`, `filler` (one span per filler gap), `fact` (the target
    fact's VALUE tokens: exactly the tokens a fact corruption replaces), `fact_sentence` (the whole
    target fact sentence), `distractor` (one per distractor fact), `bridge` (one whole sentence per
    bridge, in hop order), `bridge_key` (the tokens a bridge corruption replaces), `question`,
    `chat_suffix`, `lead_in`, `answer`.

    The model input is `input_ids = full_ids[:-1]` (length `seq_len` = T); the last answer token
    is only ever a target. `decision_indices` are the positions whose logits predict
    `target_ids` (the answer tokens).
    """

    example_id: str
    template: str
    num_hops: int
    seed: int
    prompt_format: str
    full_ids: list[int]
    spans: dict[str, list[tuple[int, int]]]
    corrupt_fact: CorruptVariant
    corrupt_bridges: list[CorruptVariant]
    text: str
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def seq_len(self) -> int:
        return len(self.full_ids) - 1

    @property
    def input_ids(self) -> list[int]:
        return self.full_ids[:-1]

    @property
    def answer_span(self) -> tuple[int, int]:
        return self.spans["answer"][0]

    @property
    def answer_start(self) -> int:
        return self.answer_span[0]

    @property
    def decision_indices(self) -> list[int]:
        return list(range(self.answer_start - 1, len(self.full_ids) - 1))

    @property
    def target_ids(self) -> list[int]:
        return self.full_ids[self.answer_start :]

    @property
    def fact_span(self) -> tuple[int, int]:
        return self.spans["fact"][0]

    @property
    def fact_sentence_span(self) -> tuple[int, int]:
        return self.spans["fact_sentence"][0]

    @property
    def bridge_spans(self) -> list[tuple[int, int]]:
        return list(self.spans.get("bridge", []))

    def indices(self, role: str) -> list[int]:
        """Sorted model-input positions (< `seq_len`) covered by all spans of `role`."""
        out: list[int] = []
        for start, end in self.spans.get(role, []):
            out.extend(range(start, min(end, self.seq_len)))
        return sorted(set(out))

    def span_summary(self) -> dict[str, list[list[int]]]:
        return {role: [[int(s), int(e)] for s, e in spans] for role, spans in self.spans.items()}


@dataclass
class _Seg:
    text: str
    ids: list[int]
    role: str
    group: Optional[str] = None


def chat_wrapping(tokenizer: Any, enable_thinking: Optional[bool] = False) -> tuple[str, str]:
    """Return the `(prefix, suffix)` text a chat template puts around one user message.

    The suffix includes the generation prompt (start of the assistant turn). `enable_thinking`
    is forwarded only if the template text mentions it (Qwen3 templates do; with `False` the
    Qwen3 template is expected to emit an empty think block; NOT verified here without the real
    tokenizer).
    """
    placeholder = "CDWBUSERCONTENTPLACEHOLDER"
    kwargs: dict[str, Any] = {}
    template = getattr(tokenizer, "chat_template", None)
    if enable_thinking is not None and isinstance(template, str) and "enable_thinking" in template:
        kwargs["enable_thinking"] = enable_thinking
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": placeholder}],
        tokenize=False,
        add_generation_prompt=True,
        **kwargs,
    )
    if not isinstance(rendered, str) or rendered.count(placeholder) != 1:
        raise ValueError("Chat template did not render the user message exactly once.")
    prefix, suffix = rendered.split(placeholder)
    return prefix, suffix


def build_longrange_example(
    tokenizer: Any,
    *,
    template: str,
    num_hops: int,
    target_len: int,
    seed: int,
    num_distractors: int = 2,
    prompt_format: str = "raw",
    bos_token_id: Optional[int] = None,
    fact_pos_frac: tuple[float, float] = (0.02, 0.08),
    bridge_jitter: float = 0.08,
    enable_thinking: Optional[bool] = False,
    example_id: Optional[str] = None,
    encode_cache: Optional[dict[str, list[int]]] = None,
) -> LongRangeExample:
    """Build one example of about `target_len` tokens.

    Every text segment is tokenised on its own (`tokenizer.encode(text,
    add_special_tokens=False)`) and the id lists are concatenated, so every span is known exactly
    and a corruption changes exactly one span. Segments start at a space / newline boundary, so
    for space-prefix BPE tokenizers this is (nearly always) the same tokenisation as encoding the
    whole text at once; either way the model sees a valid token sequence whose decoded text is
    `example.text`.

    Args:
        tokenizer: Object with `encode(text, add_special_tokens=False) -> list[int]`.
        template: One of `TEMPLATES`.
        num_hops: 1 = direct control (the question names the fact's entity; no bridge);
            h >= 2 = the question names an entity linked to the fact through h-1 bridges.
        target_len: Target total number of tokens. Filler is added sentence by sentence without
            overshooting each gap, so the result is at most `target_len` plus nothing, typically
            a few dozen tokens short; if the fixed text alone is longer, no filler is added.
        seed: Seed for entities, values, positions and filler.
        num_distractors: Number of distractor facts (same form, other entity and value). They
            make the bridge necessary: without them the answer could be guessed from the fact
            block alone. With 0 distractors bridge corruptions point at an entity with no fact.
        prompt_format: `"raw"` (plain document, `Question:` / `Answer:` lines) or `"chat"`
            (document + question as the user turn, lead-in + answer as the assistant turn).
        bos_token_id: Prepended if not None.
        fact_pos_frac: Range of the fact block's position as a fraction of the filler.
        bridge_jitter: Bridges sit at fractions `(i+1)/(h)` of the filler, jittered by this much.
        enable_thinking: See `chat_wrapping` (chat format only).
        example_id: Optional identifier; defaults to `"{template}-h{num_hops}-s{seed}"`.
        encode_cache: Optional dict reused across calls to avoid re-encoding repeated sentences.

    Returns:
        `LongRangeExample` (with its fact / bridge corruption variants).
    """
    if template not in _SCENARIOS:
        raise ValueError(f"Unknown template {template!r}; expected one of {TEMPLATES}.")
    if num_hops < 1 or num_hops > 3:
        raise ValueError(f"num_hops must be 1, 2 or 3, got {num_hops}.")
    if prompt_format not in ("raw", "chat"):
        raise ValueError(f"prompt_format must be 'raw' or 'chat', got {prompt_format!r}.")
    if num_distractors < 0:
        raise ValueError("num_distractors must be >= 0.")

    cache = encode_cache if encode_cache is not None else {}

    def enc(text: str) -> list[int]:
        ids = cache.get(text)
        if ids is None:
            ids = [int(i) for i in tokenizer.encode(text, add_special_tokens=False)]
            cache[text] = ids
        return ids

    def seg(text: str, role: str, group: Optional[str] = None) -> _Seg:
        return _Seg(text=text, ids=enc(text), role=role, group=group)

    rng = random.Random(f"cdwb-longrange|{template}|{num_hops}|{int(seed)}")
    scenario = _SCENARIOS[template](rng, num_hops, num_distractors)
    n_bridges = len(scenario.bridges)

    # ---- fixed (non-filler) blocks, in document order -------------------------------------
    head: list[_Seg] = []
    if bos_token_id is not None:
        head.append(_Seg(text="", ids=[int(bos_token_id)], role="bos"))
    chat_prefix = chat_suffix = ""
    if prompt_format == "chat":
        chat_prefix, chat_suffix = chat_wrapping(tokenizer, enable_thinking)
        if chat_prefix:
            head.append(seg(chat_prefix, "chat_prefix"))
    head.append(seg(scenario.preamble, "preamble"))

    fact_order = list(range(len(scenario.facts)))
    rng.shuffle(fact_order)
    fact_block: list[_Seg] = []
    for idx in fact_order:
        prefix, value, suffix = scenario.facts[idx]
        if idx == 0:
            fact_block.append(seg(prefix, "fact_context", "fact_sentence"))
            fact_block.append(seg(value, "fact", "fact_sentence"))
            fact_block.append(seg(suffix, "fact_context", "fact_sentence"))
        else:
            fact_block.append(seg(prefix + value + suffix, "distractor"))

    bridge_blocks: list[list[_Seg]] = []
    for i, (prefix, key, suffix) in enumerate(scenario.bridges):
        bridge_blocks.append(
            [
                seg(prefix, "bridge_context", f"bridge:{i}"),
                seg(key, "bridge_key", f"bridge:{i}"),
                seg(suffix, "bridge_context", f"bridge:{i}"),
            ]
        )

    tail: list[_Seg] = [seg("\n\nQuestion: " + scenario.question, "question")]
    if prompt_format == "chat":
        if chat_suffix:
            tail.append(seg(chat_suffix, "chat_suffix"))
        tail.append(seg(scenario.lead_in, "lead_in"))
    else:
        tail.append(seg("\nAnswer: " + scenario.lead_in, "lead_in"))
    tail.append(seg(scenario.answer, "answer"))
    if len(tail[-1].ids) == 0:
        raise ValueError("The answer tokenised to zero tokens.")

    fixed_len = sum(len(s.ids) for s in head + fact_block + tail)
    fixed_len += sum(len(s.ids) for block in bridge_blocks for s in block)
    filler_total = max(0, int(target_len) - fixed_len)

    # ---- filler gaps: before the facts, before each bridge, before the question ------------
    f0 = rng.uniform(*fact_pos_frac)
    centres = []
    for i in range(n_bridges):
        c = (i + 1) / (n_bridges + 1) + rng.uniform(-bridge_jitter, bridge_jitter)
        centres.append(min(0.9, max(f0 + 0.05, c)))
    centres.sort()
    marks = [0.0, f0] + centres + [1.0]
    gap_targets = [int((marks[i + 1] - marks[i]) * filler_total) for i in range(len(marks) - 1)]

    def make_gap(n_tokens: int) -> list[_Seg]:
        out: list[_Seg] = []
        used = 0
        misses = 0
        while misses < 8:
            sentence = seg(" " + _filler_sentence(rng), "filler")
            if used + len(sentence.ids) > n_tokens:
                misses += 1
                continue
            out.append(sentence)
            used += len(sentence.ids)
        return out

    gaps = [make_gap(n) for n in gap_targets]

    # ---- assemble --------------------------------------------------------------------------
    def assemble(replace: Optional[tuple[int, _Seg]] = None) -> tuple[list[_Seg], list[list[_Seg]]]:
        """Return (flat segment list, list of filler gaps) with an optional segment replaced.

        `replace = (flat_index, new_segment)` swaps one segment of the clean flat list.
        """
        flat: list[_Seg] = list(head)
        flat += gaps[0]
        flat += fact_block
        for i, block in enumerate(bridge_blocks):
            flat += gaps[1 + i]
            flat += block
        flat += gaps[-1]
        flat += tail
        if replace is not None:
            flat = list(flat)
            flat[replace[0]] = replace[1]
        return flat, gaps

    def layout(flat: list[_Seg]) -> tuple[list[int], list[tuple[int, int]]]:
        ids: list[int] = []
        bounds: list[tuple[int, int]] = []
        for s in flat:
            start = len(ids)
            ids.extend(s.ids)
            bounds.append((start, len(ids)))
        return ids, bounds

    flat, _ = assemble()
    full_ids, bounds = layout(flat)

    spans: dict[str, list[tuple[int, int]]] = {}
    groups: dict[str, list[int]] = {}
    # Consecutive filler sentences are merged into one span per gap.
    prev_role: Optional[str] = None
    for s, (start, end) in zip(flat, bounds):
        if start == end:
            prev_role = s.role
            continue
        if s.role == "filler" and prev_role == "filler":
            spans["filler"][-1] = (spans["filler"][-1][0], end)
        elif s.role not in ("fact_context", "bridge_context"):
            spans.setdefault(s.role, []).append((start, end))
        if s.group is not None:
            g = groups.setdefault(s.group, [start, end])
            g[0], g[1] = min(g[0], start), max(g[1], end)
        prev_role = s.role
    spans["fact_sentence"] = [tuple(groups["fact_sentence"])]  # type: ignore[list-item]
    if n_bridges:
        spans["bridge"] = [tuple(groups[f"bridge:{i}"]) for i in range(n_bridges)]  # type: ignore[misc]

    answer_start = spans["answer"][0][0]

    # ---- corruption variants ---------------------------------------------------------------
    def corrupt(kind: str, index: int, flat_index: int, alternatives: Sequence[str]) -> CorruptVariant:
        original = flat[flat_index]
        candidates = [a for a in alternatives if a != original.text]
        if not candidates:
            raise ValueError(f"No alternative available to corrupt the {kind}.")
        chosen = next((a for a in candidates if len(enc(a)) == len(original.ids)), candidates[0])
        new_seg = _Seg(text=chosen, ids=enc(chosen), role=original.role, group=original.group)
        new_flat, _ = assemble(replace=(flat_index, new_seg))
        new_ids, new_bounds = layout(new_flat)
        return CorruptVariant(
            kind=kind,
            index=index,
            full_ids=new_ids,
            answer_start=new_bounds[-1][0],
            changed_span=new_bounds[flat_index],
            same_length=len(new_seg.ids) == len(original.ids),
            replacement_text=chosen,
        )

    fact_flat_index = next(i for i, s in enumerate(flat) if s.role == "fact")
    corrupt_fact = corrupt("fact", 0, fact_flat_index, scenario.fact_alternatives)
    key_flat_indices = [i for i, s in enumerate(flat) if s.role == "bridge_key"]
    corrupt_bridges = [
        corrupt("bridge", i, key_flat_indices[i], scenario.bridge_alternatives[i])
        for i in range(n_bridges)
    ]

    meta = dict(scenario.meta)
    meta.update(
        {
            "target_len": int(target_len),
            "filler_tokens": int(sum(e - s for s, e in spans.get("filler", []))),
            "fixed_tokens": int(fixed_len),
            "num_distractors": int(num_distractors),
            "question": scenario.question,
            "answer_text": scenario.answer,
            "fact_corruption": corrupt_fact.replacement_text,
            "bridge_corruptions": [c.replacement_text for c in corrupt_bridges],
        }
    )
    # Does the token sequence decode back to the intended text? False means the tokenizer does not
    # tokenise segments independently of their neighbours (e.g. SentencePiece dummy-prefix
    # handling): the example is still a valid token sequence with exact spans, but its text is
    # not exactly `example.text`. None = the tokenizer has no usable `decode`.
    text = "".join(s.text for s in flat)
    roundtrip: Optional[bool] = None
    if hasattr(tokenizer, "decode"):
        try:
            body_ids = full_ids[1:] if bos_token_id is not None else full_ids
            roundtrip = bool(tokenizer.decode(body_ids, skip_special_tokens=False) == text)
        except Exception:  # noqa: BLE001 - purely diagnostic
            roundtrip = None
    meta["decode_roundtrip_ok"] = roundtrip
    example = LongRangeExample(
        example_id=example_id or f"{template}-h{num_hops}-s{int(seed)}",
        template=template,
        num_hops=int(num_hops),
        seed=int(seed),
        prompt_format=prompt_format,
        full_ids=full_ids,
        spans=spans,
        corrupt_fact=corrupt_fact,
        corrupt_bridges=corrupt_bridges,
        text=text,
        meta=meta,
    )
    _check_example(example)
    return example


def _check_example(example: LongRangeExample) -> None:
    """Structural invariants every example must satisfy (raises ValueError otherwise)."""
    fact = example.fact_span
    sentence = example.fact_sentence_span
    answer = example.answer_span
    if not (sentence[0] <= fact[0] < fact[1] <= sentence[1]):
        raise ValueError("Fact value span is not inside the fact sentence span.")
    if answer[1] != len(example.full_ids) or answer[0] >= answer[1]:
        raise ValueError("The answer must be the non-empty final span.")
    if answer[0] < 1:
        raise ValueError("No context precedes the answer.")
    prev_end = sentence[1]
    for start, end in example.bridge_spans:
        if start < prev_end:
            raise ValueError("Fact and bridges are not in document order.")
        prev_end = end
    if prev_end > example.spans["question"][0][0]:
        raise ValueError("A bridge overlaps the question.")
    if len(example.bridge_spans) != example.num_hops - 1:
        raise ValueError("Number of bridges does not match num_hops.")


def build_longrange_dataset(
    tokenizer: Any,
    *,
    num_examples: int,
    num_hops: int,
    target_len: int,
    templates: Sequence[str] = TEMPLATES,
    seed: int = 0,
    **example_kwargs: Any,
) -> list[LongRangeExample]:
    """Build `num_examples` examples cycling through `templates` (example i uses seed `seed + i`)."""
    cache = example_kwargs.pop("encode_cache", None)
    cache = cache if cache is not None else {}
    return [
        build_longrange_example(
            tokenizer,
            template=templates[i % len(templates)],
            num_hops=num_hops,
            target_len=target_len,
            seed=seed + i,
            encode_cache=cache,
            **example_kwargs,
        )
        for i in range(num_examples)
    ]


# ============================================================================================
# Model access: logits at the decision positions only
# ============================================================================================


def _acc_dtype(device: torch.device) -> torch.dtype:
    """float64 everywhere except MPS (no float64 there)."""
    return torch.float32 if device.type == "mps" else torch.float64


class DecisionForward:
    """Forward helper that returns logits ONLY at requested positions.

    A plain `model(input_ids).logits` at T = 8192 on a 151k-token vocabulary is a `[1, T, V]`
    tensor of 2.5 GB in bf16 (twice that once it has a gradient). The loss of this gate only
    needs the logits at the few decision positions, so in "fast" mode the transformer body
    (`model.base_model`) is run and the LM head (`model.get_output_embeddings()`) is applied to
    `hidden[0, positions]` only. In the installed transformers source Qwen2/Qwen3
    `*ForCausalLM.forward` is exactly `lm_head(self.model(...).last_hidden_state)`.

    Because other architectures may do more between body and head (logit soft-capping, scaling),
    `mode="auto"` runs a one-off self-check on a short random sequence comparing the fast path
    with `model(input_ids=...).logits` and falls back to the full path (with a warning) on any
    mismatch or error. `mode="fast"` / `"full"` force a path.

    Attributes:
        model: The CausalLM (used for parameter gradients and as fallback forward).
        hook_module: The module to hand to `CDWBContext` and to the `cdwb.hooks.extract_*`
            functions: the body in fast mode (so no full-vocabulary logits are ever built),
            else the model.
        is_fast: Whether the fast path is in use.
    """

    def __init__(self, model: nn.Module, mode: str = "auto", check_len: int = 12, check_tol: float = 1e-4) -> None:
        if mode not in ("auto", "fast", "full"):
            raise ValueError(f"mode must be 'auto', 'fast' or 'full', got {mode!r}.")
        self.model = model
        self._embed = model.get_input_embeddings()
        self._body: Optional[nn.Module] = None
        self._head: Optional[nn.Module] = None
        self.self_check_max_diff: Optional[float] = None
        if mode != "full":
            head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
            body = getattr(model, "base_model", None)
            if head is not None and isinstance(body, nn.Module) and body is not model:
                self._body, self._head = body, head
            elif mode == "fast":
                raise ValueError("mode='fast' needs a model with a separate base_model and LM head.")
        if self._body is not None and mode == "auto":
            ok = False
            try:
                ok = self._self_check(check_len, check_tol)
            except Exception as err:  # noqa: BLE001 - any failure means "do not use the fast path"
                warnings.warn(f"DecisionForward fast-path self-check raised {err!r}; using full logits.")
            if not ok:
                if self.self_check_max_diff is not None:
                    warnings.warn(
                        "DecisionForward fast path (body + LM head) does not reproduce model(...).logits "
                        f"(max abs diff {self.self_check_max_diff:.3g}); using full logits."
                    )
                self._body = self._head = None

    @property
    def is_fast(self) -> bool:
        return self._body is not None

    @property
    def hook_module(self) -> nn.Module:
        return self._body if self._body is not None else self.model

    @property
    def device(self) -> torch.device:
        return self._embed.weight.device

    @property
    def num_layers(self) -> int:
        return len(get_decoder_layers(self.hook_module))

    @torch.no_grad()
    def _self_check(self, check_len: int, tol: float) -> bool:
        vocab = int(self._embed.weight.shape[0])
        gen = torch.Generator(device="cpu").manual_seed(0)
        ids = torch.randint(0, vocab, (1, check_len), generator=gen).to(self.device)
        positions = torch.tensor([check_len // 2, check_len - 1], device=self.device)
        fast = self.logits_at(positions, input_ids=ids).float()
        full = self.model(input_ids=ids, use_cache=False).logits[0, positions].float()
        diff = float((fast - full).abs().max().item())
        self.self_check_max_diff = diff
        return bool(diff <= tol * (1.0 + float(full.abs().max().item())))

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """`[1, T]` ids -> `[1, T, d]` input embeddings (the tensor whose gradient the gate reads)."""
        return self._embed(input_ids)

    def logits_at(
        self,
        positions: torch.Tensor,
        *,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Logits `[len(positions), V]` (model dtype) for a batch-size-1 sequence."""
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Pass exactly one of input_ids / inputs_embeds.")
        if inputs_embeds is None:
            inputs_embeds = self.embed(input_ids)
        if inputs_embeds.shape[0] != 1:
            raise ValueError("DecisionForward handles batch size 1 only.")
        if self._body is not None and self._head is not None:
            out = self._body(inputs_embeds=inputs_embeds, use_cache=False)
            hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            return self._head(hidden[0, positions])
        return self.model(inputs_embeds=inputs_embeds, use_cache=False).logits[0, positions]


def prepare_model_for_gate(model: nn.Module, grad_checkpointing: bool = False) -> nn.Module:
    """Put `model` in the mode the gate needs and optionally enable activation checkpointing.

    Without checkpointing the model is put in `eval()`. In the installed transformers,
    checkpointing is only active in `train()` mode, so with `grad_checkpointing=True` the model
    is put in `train()`; because that would also activate dropout (and make the forward pass
    stochastic, breaking every exactness check), this raises if any `nn.Dropout` with `p > 0`
    exists. Uses `activation_checkpointing_enable()` when available
    (`gradient_checkpointing_enable()` is its deprecated alias).
    """
    if not grad_checkpointing:
        model.eval()
        return model
    for name, module in model.named_modules():
        if isinstance(module, nn.Dropout) and module.p > 0:
            raise ValueError(
                f"grad_checkpointing needs train() mode, but dropout module {name!r} has p={module.p}; "
                "the forward pass would become stochastic."
            )
    cfg = getattr(model, "config", None)
    for attr in ("attention_dropout", "hidden_dropout", "resid_pdrop", "attn_pdrop", "embd_pdrop"):
        p = getattr(cfg, attr, 0.0) if cfg is not None else 0.0
        if isinstance(p, (int, float)) and p > 0:
            raise ValueError(f"grad_checkpointing needs train() mode, but config.{attr}={p} > 0.")
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable()
    elif hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    else:
        raise ValueError("Model has no activation/gradient checkpointing API.")
    model.train()
    return model


def make_tiny_random_lm(
    vocab_size: int,
    arch: str = "qwen3",
    hidden_size: int = 32,
    num_layers: int = 2,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    seed: int = 0,
    attn_implementation: str = "eager",
) -> nn.Module:
    """Tiny RANDOMLY INITIALISED Qwen3 / Qwen2 causal LM for CPU plumbing tests (no download).

    A random model does not use the early fact, so examples are expected to FAIL the validity
    checks on it; it exists to exercise the code path, never to produce a gate result.
    """
    from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(int(seed))
    common = dict(
        vocab_size=int(vocab_size),
        hidden_size=hidden_size,
        intermediate_size=2 * hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        max_position_embeddings=16384,
        tie_word_embeddings=True,
        attn_implementation=attn_implementation,
    )
    if arch == "qwen3":
        model = Qwen3ForCausalLM(Qwen3Config(head_dim=hidden_size // num_heads, **common))
    elif arch == "qwen2":
        model = Qwen2ForCausalLM(Qwen2Config(**common))
    else:
        raise ValueError(f"arch must be 'qwen3' or 'qwen2', got {arch!r}.")
    model = model.to(dtype=torch.float32)
    model.eval()
    return model


# ============================================================================================
# Configuration
# ============================================================================================


@dataclass
class LongRangeConfig:
    """Selection settings, validity thresholds and verdict thresholds of the long-range gate.

    Selection (matched budget for every method):
        target_ratio: |U| / T.
        window_size: Local causal window W before each decision token.
        depth_power: Reverse-depth exponent of the anchor score.
        methods: Subset of `ALL_METHODS` to measure.
        query_chunk_size: Query chunk for attention extraction (bounds `[1, H, chunk, T]`).

    Validity checks per example (defaults and their rationale):
        min_logprob_drop = 1.0 nat: replacing the fact (and each bridge) must cost the correct
            answer at least a factor e in probability (summed over the answer tokens). For a
            model that ignores the fact the change is ~0, so this is far above noise while
            still admitting weak dependence.
        min_clean_first_token_prob = 0.0: optional floor on the clean probability of the first
            answer token (off by default; the top-1 rate is always reported).
        min_fact_grad_share = 0.01: the fact-value tokens must carry at least 1% of the L2 norm
            of the exact input-embedding gradient (guards against measuring numerical noise).
        min_fact_grad_enrichment = 10.0: the mean squared gradient per fact-value token must be
            at least 10x the mean per filler token (a uniform spread would give 1).

    Verdict (criteria are evaluated on valid examples with `num_hops` in `criteria_hops`,
    default: all examples with `num_hops >= 2`; the metric is the cosine between the CDWB and
    the exact input-embedding gradient on the fact-value tokens, defined as 0 when the CDWB
    gradient there is exactly zero):
        min_valid_examples = 20: fewer valid examples -> INCONCLUSIVE (20 is where the
            normal-approximation intervals of `cdwb.gate_stats` stop being optimistic).
        min_gap_vs_baselines = 0.20: cdwb_2hop must beat `no_anchor` AND `random` by more than
            this in mean cosine (lower CI bound). "Substantially better" is a judgement call;
            0.20 is one fifth of the full scale.
        min_fact_grad_cosine = 0.50: the mean cosine of cdwb_2hop itself must exceed this
            (lower CI bound), i.e. the recovered fact gradient must be closer to the exact
            direction than to orthogonal.
        one_hop_margin = 0.05: cdwb_2hop must not be worse than cdwb_1hop by more than this
            (non-inferiority; whether 2 hops is BETTER is reported, not required, because a
            model that reads the fact directly needs only one hop).
        confidence = 0.95, n_boot: for all paired intervals.
        isolation_atol = 0.0: inactive hidden-state gradients must be exactly zero.
        forward_tol = 1e-4: |loss under CDWB hooks - exact loss| must not exceed this (or 4x
            the observed no-hook repeat difference, whichever is larger).
        ratio_tol = 0.01: every method's |U|/T must be within this of `target_ratio`.

    Switches:
        measure_invalid: Also measure examples that fail validity (kept OUT of every statistic
            and criterion; used by `--tiny-debug` to exercise the code on a random model).
        routing_diagnostic: One extra backward per multi-hop example with only the bridge
            detached, giving `bridge_mediated_fraction`.
        leak_diagnostics: One extra dense forward per method for the adjoint-weighted leak.
        param_fidelity: Compare parameter gradients globally (needs one on-device reference
            copy of the gradient). If False only input-embedding gradients are computed and the
            model's parameters must already have `requires_grad=False`.
    """

    target_ratio: float = 0.20
    window_size: int = 32
    depth_power: float = 1.0
    methods: tuple[str, ...] = DEFAULT_METHODS
    query_chunk_size: int = 256
    min_logprob_drop: float = 1.0
    min_clean_first_token_prob: float = 0.0
    min_fact_grad_share: float = 0.01
    min_fact_grad_enrichment: float = 10.0
    min_valid_examples: int = 20
    criteria_hops: Optional[tuple[int, ...]] = None
    min_gap_vs_baselines: float = 0.20
    min_fact_grad_cosine: float = 0.50
    one_hop_margin: float = 0.05
    confidence: float = 0.95
    n_boot: int = 10_000
    isolation_atol: float = 0.0
    forward_tol: float = 1e-4
    ratio_tol: float = 0.01
    measure_invalid: bool = False
    routing_diagnostic: bool = True
    leak_diagnostics: bool = False
    param_fidelity: bool = True
    seed: int = 0

    def __post_init__(self) -> None:
        self.methods = tuple(self.methods)
        unknown = [m for m in self.methods if m not in ALL_METHODS]
        if unknown:
            raise ValueError(f"Unknown methods {unknown}; expected a subset of {ALL_METHODS}.")
        if not 0.0 < self.target_ratio <= 1.0:
            raise ValueError("target_ratio must be in (0, 1].")
        if self.criteria_hops is not None:
            self.criteria_hops = tuple(int(h) for h in self.criteria_hops)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["methods"] = list(self.methods)
        out["criteria_hops"] = None if self.criteria_hops is None else list(self.criteria_hops)
        return out


# ============================================================================================
# Active sets
# ============================================================================================


def oracle_active_set(
    seq_len: int,
    decision_indices: torch.Tensor,
    required_indices: Sequence[int],
    target_ratio: float = 0.20,
) -> ActiveSetResult:
    """Attention-free, span-aware control: force given spans into U, fill with recent tokens.

    U = S ∪ `required_indices` ∪ (the causal predecessors closest to a decision token, until the
    budget `round(target_ratio * T)` is reached). No attention map is used. If S and the required
    tokens alone exceed the budget they are all kept (the active ratio then exceeds the target and
    the gate's matched-ratio precondition reports it).

    Args:
        seq_len: T.
        decision_indices: 1D LongTensor S.
        required_indices: Token positions to force into U (e.g. fact and bridge sentences).
        target_ratio: |U| / T.

    Returns:
        `ActiveSetResult`; `anchor_indices` are the forced tokens outside S, `window_indices`
        the recency fill.
    """
    device = decision_indices.device
    s_idx = torch.unique(decision_indices.to(dtype=torch.long), sorted=True)
    s_idx = s_idx[(s_idx >= 0) & (s_idx < seq_len)]
    budget = max(int(s_idx.numel()), min(seq_len, int(round(float(target_ratio) * seq_len))))

    mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
    mask[s_idx] = True
    req = torch.as_tensor(sorted({int(i) for i in required_indices if 0 <= int(i) < seq_len}), dtype=torch.long, device=device)
    anchors = req[~mask[req]] if req.numel() else req
    mask[req] = True

    remaining = budget - int(mask.sum().item())
    fill = torch.empty(0, dtype=torch.long, device=device)
    if remaining > 0 and s_idx.numel() > 0:
        positions = torch.arange(seq_len, dtype=torch.long, device=device)
        nxt = torch.searchsorted(s_idx, positions, right=False)
        has_next = nxt < s_idx.numel()
        dist = torch.full((seq_len,), float("inf"), dtype=torch.float64, device=device)
        dist[has_next] = (s_idx[nxt[has_next]] - positions[has_next]).to(torch.float64)
        dist[mask] = float("inf")
        order = torch.argsort(dist, stable=True)
        order = order[torch.isfinite(dist[order])][:remaining]
        fill = torch.sort(order).values
        mask[fill] = True

    active = mask.nonzero(as_tuple=False).squeeze(-1)
    return ActiveSetResult(
        decision_indices=s_idx,
        window_indices=fill,
        anchor_indices=anchors,
        active_indices=active,
        active_mask=mask,
        active_ratio=float(active.numel()) / float(max(1, seq_len)),
    )


def select_method_sets(
    fwd: DecisionForward,
    input_ids: torch.Tensor,
    example: LongRangeExample,
    cfg: LongRangeConfig,
) -> dict[str, ActiveSetResult]:
    """Active sets of every method in `cfg.methods` at the same budget (masks on the CPU).

    Attention is extracted head-averaged and only for the query rows that are needed
    (`extract_layer_attentions_for_queries(..., head_reduce="mean")`): `[1, |S|, T]` per layer
    for hop 1 (one dense no-grad forward, shared by all attention methods) and `[1, |A1|, T]`
    per layer for each hop-2 expansion (one more forward per 2-hop method).

    Args:
        fwd: Forward helper of the model.
        input_ids: LongTensor `[1, T]` on the model device.
        example: The example (decision indices and oracle spans are taken from it).
        cfg: Selection settings.
    """
    seq_len = int(input_ids.shape[1])
    s_cpu = torch.tensor(example.decision_indices, dtype=torch.long)

    def attn_fn(queries: torch.Tensor) -> list[torch.Tensor]:
        return extract_layer_attentions_for_queries(
            fwd.hook_module,
            input_ids,
            query_indices=queries,
            head_reduce="mean",
            query_chunk_size=cfg.query_chunk_size,
            output_device="cpu",
        )

    attn_s: Optional[list[torch.Tensor]] = None
    sets: dict[str, ActiveSetResult] = {}
    for name in cfg.methods:
        if name == "oracle":
            required = example.indices("fact_sentence") + example.indices("bridge")
            sets[name] = oracle_active_set(seq_len, s_cpu, required, cfg.target_ratio)
            continue
        spec = _METHOD_SPECS[name]
        kwargs: dict[str, Any] = {}
        if spec["mode"] in ("cdwb", "window_zero"):
            if attn_s is None:
                attn_s = attn_fn(s_cpu)
            kwargs = dict(attn_weights=attn_s, query_indices=s_cpu, attn_query_fn=attn_fn)
        sets[name] = select_active_set(
            seq_len=seq_len,
            decision_indices=s_cpu,
            window_size=cfg.window_size,
            target_ratio=cfg.target_ratio,
            num_hops=spec["num_hops"],
            depth_power=cfg.depth_power,
            mode=spec["mode"],
            seed=int(example.seed),
            **kwargs,
        )
    return sets


# ============================================================================================
# Per-example evaluation
# ============================================================================================


@torch.no_grad()
def answer_logprob(
    fwd: DecisionForward,
    input_ids: torch.Tensor,
    decision_indices: torch.Tensor,
    target_ids: torch.Tensor,
) -> dict[str, Any]:
    """Teacher-forced log-probability of the answer.

    Args:
        input_ids: `[1, T]`.
        decision_indices: `[n]` positions whose logits predict `target_ids` (`[n]`).

    Returns:
        `logprob` (sum over the n answer tokens, nats, float32 log-softmax), `logprob_first`,
        `first_token_prob`, `first_token_top1` (bool), `nll_mean` (the gate's loss).
    """
    logits = fwd.logits_at(decision_indices, input_ids=input_ids).float()
    logp = F.log_softmax(logits, dim=-1)
    tok = logp.gather(-1, target_ids.view(-1, 1)).squeeze(-1)
    return {
        "logprob": float(tok.sum().item()),
        "logprob_first": float(tok[0].item()),
        "first_token_prob": float(tok[0].exp().item()),
        "first_token_top1": bool(int(logits[0].argmax().item()) == int(target_ids[0].item())),
        "nll_mean": float(-tok.mean().item()),
    }


def _grad_pass(
    fwd: DecisionForward,
    input_ids: torch.Tensor,
    decision_indices: torch.Tensor,
    target_ids: torch.Tensor,
    active_mask: Optional[torch.Tensor],
    keep: dict[str, list[int]],
) -> dict[str, Any]:
    """One forward + backward of the answer loss; exact if `active_mask` is None, else CDWB.

    The caller must have cleared parameter gradients. Returns `loss` (float), `token_sq`
    (`[T]` squared L2 norm of the input-embedding gradient per token, CPU), `rows` (for each
    entry of `keep`: `[len(idx), d]` gradient rows, CPU, float64) and `hidden_grads` (per-layer
    `[1, T, 1]` token norms recorded by `CDWBContext`, or None for the exact pass).
    """

    def run() -> tuple[torch.Tensor, torch.Tensor]:
        embeds = fwd.embed(input_ids)
        if embeds.requires_grad:
            embeds.retain_grad()
        else:
            embeds = embeds.detach().requires_grad_(True)
        logits = fwd.logits_at(decision_indices, inputs_embeds=embeds)
        loss = F.cross_entropy(logits.float(), target_ids)
        loss.backward()  # inside the CDWB context when one is active (required for checkpointing)
        return embeds, loss

    hidden: Optional[dict[int, torch.Tensor]] = None
    if active_mask is None:
        embeds, loss = run()
    else:
        with CDWBContext(
            fwd.hook_module, active_mask, record_hidden_grads=True, hidden_grad_reduce="token_norm"
        ) as ctx:
            embeds, loss = run()
        hidden = ctx.hidden_grads

    grad = embeds.grad
    if grad is None:
        raise RuntimeError("No gradient reached the input embeddings.")
    acc = _acc_dtype(grad.device)
    g = grad[0].detach()
    token_sq = g.to(acc).pow(2).sum(dim=-1).cpu().to(torch.float64)
    rows = {
        name: g[torch.as_tensor(idx, dtype=torch.long, device=g.device)].to(acc).cpu().to(torch.float64)
        for name, idx in keep.items()
        if len(idx) > 0
    }
    out = {"loss": float(loss.item()), "token_sq": token_sq, "rows": rows, "hidden_grads": hidden}
    del embeds, grad, g, loss
    return out


def _vec_fidelity(exact: Optional[torch.Tensor], approx: Optional[torch.Tensor]) -> dict[str, float]:
    """Cosine / norm ratio / relative L2 between two gradient blocks (any equal shapes).

    Conventions: if the exact block is zero (or missing) everything is NaN; if the approximate
    block is exactly zero the cosine is 0.0 (nothing was recovered), the norm ratio 0.0 and the
    relative L2 error 1.0.
    """
    nan = float("nan")
    if exact is None or approx is None or exact.numel() == 0:
        return {"cosine": nan, "norm_ratio": nan, "rel_l2": nan}
    e, a = exact.reshape(-1), approx.reshape(-1)
    e_norm, a_norm = float(e.norm().item()), float(a.norm().item())
    if not math.isfinite(e_norm) or not math.isfinite(a_norm) or e_norm == 0.0:
        return {"cosine": nan, "norm_ratio": nan, "rel_l2": nan}
    if a_norm == 0.0:
        return {"cosine": 0.0, "norm_ratio": 0.0, "rel_l2": 1.0}
    return {
        "cosine": float(torch.dot(e, a).item()) / (e_norm * a_norm),
        "norm_ratio": a_norm / e_norm,
        "rel_l2": float((e - a).norm().item()) / e_norm,
    }


def _recall(mask: torch.Tensor, indices: Sequence[int]) -> float:
    if len(indices) == 0:
        return float("nan")
    return float(mask[torch.as_tensor(list(indices), dtype=torch.long)].float().mean().item())


def evaluate_example(fwd: DecisionForward, example: LongRangeExample, cfg: LongRangeConfig) -> dict[str, Any]:
    """Validity checks and (for valid examples) all per-method measurements for one example.

    Cost: `2 + (num_hops - 1)` no-grad forwards and one exact forward+backward for the validity
    checks; then, for measured examples, the selection forwards (1 + one per 2-hop method), one
    forward+backward per method, and one more for the routing diagnostic on multi-hop examples.
    Peak memory is that of ONE forward+backward at length T plus (with `cfg.param_fidelity`) one
    reference copy of the parameter gradient on the device.

    Returns a JSON-serialisable record (NaN may appear; the script maps it to null):
        example_id, template, num_hops, seq_len, seed, spans, meta,
        behaviour: clean / corrupted answer log-probs, drops (nats), `passed`,
        gradient: exact loss, fact / bridge gradient shares, enrichment, `passed`,
        valid: both checks passed; measured: per-method measurements were taken,
        selection: per method active ratio and recalls (always present when measured),
        methods: per method fact-gradient cosine / norm ratio / rel-L2 (value tokens and whole
            sentence), bridge-gradient cosine, global parameter-gradient cosine / rel-L2 (from
            `grad_fidelity_on_device`), per-layer cosines, loss difference, isolation results,
        routing: `bridge_mediated_fraction` (multi-hop, if enabled),
        seconds.
    """
    t_start = time.time()
    model = fwd.model
    device = fwd.device
    ids = torch.tensor([example.input_ids], dtype=torch.long, device=device)
    s_idx = torch.tensor(example.decision_indices, dtype=torch.long, device=device)
    targets = torch.tensor(example.target_ids, dtype=torch.long, device=device)
    seq_len = example.seq_len

    record: dict[str, Any] = {
        "example_id": example.example_id,
        "template": example.template,
        "num_hops": example.num_hops,
        "seq_len": seq_len,
        "seed": example.seed,
        "num_answer_tokens": len(example.target_ids),
        "spans": example.span_summary(),
        "meta": example.meta,
        "valid": False,
        "measured": False,
        "error": None,
    }

    # ---- (a) behavioural dependence --------------------------------------------------------
    clean = answer_logprob(fwd, ids, s_idx, targets)

    def corrupted_logprob(variant: CorruptVariant) -> float:
        v_ids = torch.tensor([variant.input_ids], dtype=torch.long, device=device)
        v_s = torch.tensor(variant.decision_indices, dtype=torch.long, device=device)
        return answer_logprob(fwd, v_ids, v_s, targets)["logprob"]

    fact_lp = corrupted_logprob(example.corrupt_fact)
    bridge_lps = [corrupted_logprob(v) for v in example.corrupt_bridges]
    fact_drop = clean["logprob"] - fact_lp
    bridge_drops = [clean["logprob"] - lp for lp in bridge_lps]
    behaviour_ok = bool(
        fact_drop >= cfg.min_logprob_drop
        and all(d >= cfg.min_logprob_drop for d in bridge_drops)
        and clean["first_token_prob"] >= cfg.min_clean_first_token_prob
    )
    record["behaviour"] = {
        "clean_logprob": clean["logprob"],
        "clean_first_token_prob": clean["first_token_prob"],
        "clean_first_token_top1": clean["first_token_top1"],
        "clean_nll_mean": clean["nll_mean"],
        "fact_corrupt_logprob": fact_lp,
        "fact_drop": fact_drop,
        "bridge_corrupt_logprobs": bridge_lps,
        "bridge_drops": bridge_drops,
        "fact_corruption_same_length": example.corrupt_fact.same_length,
        "passed": behaviour_ok,
    }

    # ---- (b) gradient dependence under exact backprop --------------------------------------
    fact_idx = example.indices("fact")
    keep = {
        "fact": fact_idx,
        "fact_sentence": example.indices("fact_sentence"),
        "bridge": example.indices("bridge"),
    }
    filler_idx = example.indices("filler")
    reference: Optional[dict[str, torch.Tensor]] = None
    try:
        model.zero_grad(set_to_none=True)
        exact = _grad_pass(fwd, ids, s_idx, targets, None, keep)
        if cfg.param_fidelity:
            reference = snapshot_grads_on_device(model, steal=True)
        token_sq = exact["token_sq"]
        total_sq = float(token_sq.sum().item())
        fact_sq = float(token_sq[fact_idx].sum().item())
        nan = float("nan")
        share = math.sqrt(fact_sq / total_sq) if total_sq > 0 else nan
        filler_mean = float(token_sq[filler_idx].mean().item()) if filler_idx else nan
        fact_mean = fact_sq / max(1, len(fact_idx))
        if filler_idx and filler_mean > 0:
            enrichment = fact_mean / filler_mean
        elif filler_idx and fact_mean > 0:
            enrichment = float("inf")
        else:
            enrichment = nan
        bridge_idx = keep["bridge"]
        bridge_share = (
            math.sqrt(float(token_sq[bridge_idx].sum().item()) / total_sq)
            if bridge_idx and total_sq > 0
            else nan
        )
        gradient_ok = bool(
            math.isfinite(share)
            and share >= cfg.min_fact_grad_share
            and not math.isnan(enrichment)
            and enrichment >= cfg.min_fact_grad_enrichment
        )
        record["gradient"] = {
            "exact_loss": exact["loss"],
            "embed_grad_norm": math.sqrt(total_sq) if total_sq >= 0 else nan,
            "fact_grad_share": share,
            "fact_grad_enrichment": enrichment,
            "bridge_grad_share": bridge_share,
            "noise_floor_loss_diff": abs(exact["loss"] - clean["nll_mean"]),
            "passed": gradient_ok,
        }
        record["valid"] = bool(behaviour_ok and gradient_ok)

        if record["valid"] or cfg.measure_invalid:
            _measure_methods(fwd, example, cfg, ids, s_idx, targets, keep, exact, reference, record)
            record["measured"] = True
    finally:
        reference = None
        model.zero_grad(set_to_none=True)

    record["seconds"] = time.time() - t_start
    return record


def _measure_methods(
    fwd: DecisionForward,
    example: LongRangeExample,
    cfg: LongRangeConfig,
    ids: torch.Tensor,
    s_idx: torch.Tensor,
    targets: torch.Tensor,
    keep: dict[str, list[int]],
    exact: dict[str, Any],
    reference: Optional[dict[str, torch.Tensor]],
    record: dict[str, Any],
) -> None:
    """Fill `record["selection"]`, `record["methods"]` and `record["routing"]` (see `evaluate_example`)."""
    model = fwd.model
    seq_len = example.seq_len
    num_layers = fwd.num_layers
    fact_idx, sentence_idx, bridge_idx = keep["fact"], keep["fact_sentence"], keep["bridge"]
    key_idx = example.indices("bridge_key")
    exact_rows = exact["rows"]

    sets = select_method_sets(fwd, ids, example, cfg)
    if "cdwb_2hop" in sets and "cdwb_1hop" in sets:
        m2 = sets["cdwb_2hop"].active_mask.to("cpu")
        m1 = sets["cdwb_1hop"].active_mask.to("cpu")
        union = int((m2 | m1).sum().item())
        record["selection"] = {
            # 1.0 would mean the second hop changed nothing (2-hop expansion not operative).
            "jaccard_2hop_vs_1hop": float(int((m2 & m1).sum().item()) / max(1, union)),
            "num_tokens_only_in_2hop": int((m2 & ~m1).sum().item()),
        }
    methods: dict[str, dict[str, Any]] = {}
    for name, result in sets.items():
        mask = result.active_mask.to(device="cpu", dtype=torch.bool)
        model.zero_grad(set_to_none=True)
        approx = _grad_pass(fwd, ids, s_idx, targets, mask, keep)
        entry: dict[str, Any] = {
            "active_ratio": float(result.active_ratio),
            "num_active": int(mask.sum().item()),
            "num_anchors": int(result.anchor_indices.numel()),
            "fact_recall": _recall(mask, fact_idx),
            "fact_sentence_recall": _recall(mask, sentence_idx),
            "bridge_recall": _recall(mask, bridge_idx),
            "bridge_key_recall": _recall(mask, key_idx),
            "loss": approx["loss"],
            "loss_abs_diff": abs(approx["loss"] - exact["loss"]),
        }
        for span, prefix in (("fact", "fact_grad"), ("fact_sentence", "fact_sentence_grad"), ("bridge", "bridge_grad")):
            fid = _vec_fidelity(exact_rows.get(span), approx["rows"].get(span))
            entry[f"{prefix}_cosine"] = fid["cosine"]
            entry[f"{prefix}_norm_ratio"] = fid["norm_ratio"]
            entry[f"{prefix}_rel_l2"] = fid["rel_l2"]

        if reference is not None:
            fid = grad_fidelity_on_device(reference, model)
            entry["global_grad_cosine"] = float(fid["cosine"])
            entry["global_grad_rel_l2"] = float(fid["rel_l2"])
            entry["per_layer_grad_cosine"] = [float(fid["per_layer"][k]["cosine"]) for k in sorted(fid["per_layer"])]
        else:
            entry["global_grad_cosine"] = float("nan")
            entry["global_grad_rel_l2"] = float("nan")

        # Exact isolation: hidden-state gradient at every decoder layer output AND the
        # input-embedding gradient must be zero on every inactive token.
        hidden = approx["hidden_grads"] or {}
        inactive = ~mask
        embed_inactive_max = (
            float(approx["token_sq"][inactive].max().sqrt().item()) if bool(inactive.any()) else 0.0
        )
        if hidden:
            _, hidden_inactive_max = verify_inactive_grad_zero(hidden, mask, atol=cfg.isolation_atol)
        else:
            hidden_inactive_max = float("nan")
        entry["layers_recorded"] = len(hidden)
        entry["max_inactive_hidden_grad"] = hidden_inactive_max
        entry["max_inactive_embed_grad"] = embed_inactive_max
        entry["isolation_ok"] = bool(
            len(hidden) == num_layers
            and hidden_inactive_max <= cfg.isolation_atol
            and embed_inactive_max <= cfg.isolation_atol
        )

        if cfg.leak_diagnostics and hidden and bool(inactive.any()):
            tail = extract_inactive_attention_mass(
                fwd.hook_module, ids, mask, query_chunk_size=cfg.query_chunk_size, output_device="cpu"
            )
            hidden_cpu = {k: v.detach().cpu() for k, v in hidden.items()}
            leaks = compute_adjoint_weighted_leak_from_tail_mass(tail, hidden_cpu, mask)
            entry["adjoint_weighted_leak_mean"] = float(sum(leaks) / max(1, len(leaks)))
            entry["adjoint_weighted_leak_max"] = float(max(leaks)) if leaks else float("nan")
        methods[name] = entry
        del approx, hidden

    record["methods"] = methods

    # ---- routing diagnostic: detach ONLY the bridge sentences ------------------------------
    if cfg.routing_diagnostic and bridge_idx and exact_rows.get("fact") is not None:
        mask = torch.ones(seq_len, dtype=torch.bool)
        mask[torch.as_tensor(bridge_idx, dtype=torch.long)] = False
        model.zero_grad(set_to_none=True)
        no_bridge = _grad_pass(fwd, ids, s_idx, targets, mask, {"fact": fact_idx})
        fid = _vec_fidelity(exact_rows["fact"], no_bridge["rows"].get("fact"))
        record["routing"] = {
            # ||g_exact[fact] - g_bridge-detached[fact]|| / ||g_exact[fact]||: the part of the
            # exact fact-token gradient carried by paths that read a bridge token's key/value.
            "bridge_mediated_fraction": fid["rel_l2"],
            "bridge_detached_fact_cosine": fid["cosine"],
            "bridge_detached_fact_norm_ratio": fid["norm_ratio"],
        }
        del no_bridge


def _is_oom(err: BaseException) -> bool:
    if isinstance(err, torch.OutOfMemoryError):
        return True
    return isinstance(err, RuntimeError) and "out of memory" in str(err).lower()


def benchmark_example(
    tokenizer: Any,
    cfg: LongRangeConfig,
    *,
    hop: int,
    index: int,
    templates: Sequence[str] = TEMPLATES,
    context_len: int = 4096,
    num_distractors: int = 2,
    prompt_format: str = "raw",
    bos_token_id: Optional[int] = None,
    encode_cache: Optional[dict[str, list[int]]] = None,
) -> LongRangeExample:
    """The `index`-th benchmark example for `hop` hops (template `templates[index % len]`).

    Seed: `cfg.seed * 100003 + 1009 * hop + index`. `run_longrange_benchmark` uses exactly this
    function, so examples can be pre-built (e.g. to size a stub tokenizer's vocabulary).
    """
    return build_longrange_example(
        tokenizer,
        template=templates[index % len(templates)],
        num_hops=int(hop),
        target_len=int(context_len),
        seed=int(cfg.seed) * 100003 + 1009 * int(hop) + int(index),
        num_distractors=num_distractors,
        prompt_format=prompt_format,
        bos_token_id=bos_token_id,
        encode_cache=encode_cache,
    )


def run_longrange_benchmark(
    model: nn.Module,
    tokenizer: Any,
    cfg: LongRangeConfig,
    *,
    hops: Sequence[int] = (1, 2),
    templates: Sequence[str] = TEMPLATES,
    context_len: int = 4096,
    max_examples_per_hop: int = 64,
    target_valid_per_hop: Optional[int] = None,
    num_distractors: int = 2,
    prompt_format: str = "raw",
    bos_token_id: Optional[int] = None,
    forward_mode: str = "auto",
    progress: Optional[Callable[[str], None]] = None,
    examples: Optional[dict[int, list[LongRangeExample]]] = None,
) -> dict[str, Any]:
    """Build examples and evaluate them one at a time (batch size 1).

    For each hop count, examples are built (templates cycled, seeds `cfg.seed * 100003 + 1009 *
    hops + i`, see `benchmark_example`) and evaluated until `target_valid_per_hop` valid examples
    exist or `max_examples_per_hop` were tried. Stopping depends only on validity, never on a
    method's outcome, so it does not bias the comparisons. Pre-built examples can be passed as
    `examples[hops] = [...]` (they are used in order instead of building).

    Out-of-memory errors are caught per example: the example is recorded with `error="oom"`,
    excluded, counted, and the run continues. Any other exception propagates.

    The model must already be on its device, in the mode set by `prepare_model_for_gate`, and
    (for `cfg.param_fidelity`) have `requires_grad=True` on the parameters to compare.

    Returns:
        `{"records": [...], "forward": {...}, "data": {...}}`; pass `records` to
        `build_longrange_verdict`.
    """
    fwd = DecisionForward(model, mode=forward_mode)
    encode_cache: dict[str, list[int]] = {}
    records: list[dict[str, Any]] = []
    for hop in hops:
        n_valid = 0
        prebuilt = examples.get(int(hop)) if examples is not None else None
        n_max = len(prebuilt) if prebuilt is not None else int(max_examples_per_hop)
        for i in range(n_max):
            if target_valid_per_hop is not None and n_valid >= target_valid_per_hop:
                break
            if prebuilt is not None:
                example = prebuilt[i]
            else:
                example = benchmark_example(
                    tokenizer,
                    cfg,
                    hop=int(hop),
                    index=i,
                    templates=templates,
                    context_len=context_len,
                    num_distractors=num_distractors,
                    prompt_format=prompt_format,
                    bos_token_id=bos_token_id,
                    encode_cache=encode_cache,
                )
            try:
                record = evaluate_example(fwd, example, cfg)
            except Exception as err:  # noqa: BLE001 - only OOM is swallowed
                if not _is_oom(err):
                    raise
                model.zero_grad(set_to_none=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                record = {
                    "example_id": example.example_id,
                    "template": example.template,
                    "num_hops": example.num_hops,
                    "seq_len": example.seq_len,
                    "seed": example.seed,
                    "valid": False,
                    "measured": False,
                    "error": "oom",
                    "error_detail": str(err)[:300],
                }
            records.append(record)
            n_valid += int(bool(record.get("valid")))
            if progress is not None:
                progress(_progress_line(record))
    return {
        "records": records,
        "forward": {
            "decision_logits_fast_path": fwd.is_fast,
            "self_check_max_diff": fwd.self_check_max_diff,
        },
        "data": {
            "hops": [int(h) for h in hops],
            "templates": list(templates),
            "context_len": int(context_len),
            "max_examples_per_hop": int(max_examples_per_hop),
            "target_valid_per_hop": target_valid_per_hop,
            "num_distractors": int(num_distractors),
            "prompt_format": prompt_format,
            "bos_token_id": bos_token_id,
        },
    }


def _progress_line(record: dict[str, Any]) -> str:
    if record.get("error"):
        return f"  {record['example_id']:<18} T={record['seq_len']:<6} ERROR {record['error']}"
    beh, grad = record["behaviour"], record["gradient"]
    line = (
        f"  {record['example_id']:<18} T={record['seq_len']:<6} "
        f"drop(fact)={beh['fact_drop']:+.2f} "
        f"drop(bridge)={min(beh['bridge_drops']) if beh['bridge_drops'] else float('nan'):+.2f} "
        f"share={grad['fact_grad_share']:.3g} enrich={grad['fact_grad_enrichment']:.3g} "
        f"valid={'yes' if record['valid'] else 'no '}"
    )
    methods = record.get("methods") or {}
    if "cdwb_2hop" in methods:
        line += f" cos2hop={methods['cdwb_2hop']['fact_grad_cosine']:.3f}"
    if "no_anchor" in methods:
        line += f" cosNoAnchor={methods['no_anchor']['fact_grad_cosine']:.3f}"
    return line + f" ({record.get('seconds', float('nan')):.1f}s)"


# ============================================================================================
# Aggregation and verdict
# ============================================================================================

_SUMMARY_METRICS = (
    "active_ratio",
    "fact_recall",
    "fact_sentence_recall",
    "bridge_recall",
    "bridge_key_recall",
    "fact_grad_cosine",
    "fact_grad_norm_ratio",
    "fact_sentence_grad_cosine",
    "bridge_grad_cosine",
    "global_grad_cosine",
    "global_grad_rel_l2",
)


def _metric_values(records: Sequence[dict[str, Any]], method: str, key: str) -> np.ndarray:
    return np.asarray(
        [float(r["methods"][method].get(key, float("nan"))) for r in records], dtype=np.float64
    )


def _ci_dict(ci: ConfidenceInterval) -> dict[str, Any]:
    return ci.to_dict()


def _mean_ci_safe(values: np.ndarray, cfg: LongRangeConfig) -> ConfidenceInterval:
    """Mean CI; all-NaN input (a metric that does not apply, e.g. bridge recall at 1 hop) -> NaN CI."""
    return mean_ci(values, confidence=cfg.confidence, n_boot=cfg.n_boot, seed=cfg.seed)


def _criteria_hops(records: Sequence[dict[str, Any]], cfg: LongRangeConfig) -> tuple[int, ...]:
    if cfg.criteria_hops is not None:
        return tuple(cfg.criteria_hops)
    return tuple(sorted({int(r["num_hops"]) for r in records if int(r["num_hops"]) >= 2}))


def summarize_longrange(records: Sequence[dict[str, Any]], cfg: LongRangeConfig) -> dict[str, Any]:
    """Counts and per-method statistics; statistics use ONLY valid, measured examples.

    Returns a dict with
        counts[hops]: attempted, errors, pass_behaviour, pass_gradient, valid, measured_valid,
            measured_invalid, first_token_top1,
        by_hops[hops]: {n, methods: {method: {metric: CI dict}}, paired_fact_grad_cosine:
            {"cdwb_2hop - other": CI dict}, per_template: {template: {n, method: mean cosine}},
            routing: CI dict of bridge_mediated_fraction, validity distributions},
        criteria_set: the same block for the pooled examples the verdict criteria use.
    """
    hops_present = sorted({int(r["num_hops"]) for r in records})
    counts: dict[str, dict[str, int]] = {}
    for hop in hops_present:
        rs = [r for r in records if int(r["num_hops"]) == hop]
        ok = [r for r in rs if not r.get("error")]
        counts[str(hop)] = {
            "attempted": len(rs),
            "errors": sum(1 for r in rs if r.get("error")),
            "pass_behaviour": sum(1 for r in ok if r["behaviour"]["passed"]),
            "pass_gradient": sum(1 for r in ok if r["gradient"]["passed"]),
            "valid": sum(1 for r in ok if r["valid"]),
            "measured_valid": sum(1 for r in ok if r["valid"] and r["measured"]),
            "measured_invalid": sum(1 for r in ok if (not r["valid"]) and r["measured"]),
            "first_token_top1": sum(1 for r in ok if r["behaviour"]["clean_first_token_top1"]),
        }

    def block(rs: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {"n": len(rs), "methods": {}, "paired_fact_grad_cosine": {}, "per_template": {}}
        if not rs:
            return out
        methods = [m for m in cfg.methods if all(m in r["methods"] for r in rs)]
        for m in methods:
            out["methods"][m] = {
                key: _ci_dict(_mean_ci_safe(_metric_values(rs, m, key), cfg)) for key in _SUMMARY_METRICS
            }
        if "cdwb_2hop" in methods:
            cand = _metric_values(rs, "cdwb_2hop", "fact_grad_cosine")
            for other in methods:
                if other == "cdwb_2hop":
                    continue
                base = _metric_values(rs, other, "fact_grad_cosine")
                ci = paired_diff_ci(cand, base, confidence=cfg.confidence, n_boot=cfg.n_boot, seed=cfg.seed)
                out["paired_fact_grad_cosine"][f"cdwb_2hop - {other}"] = _ci_dict(ci)
        for template in sorted({r["template"] for r in rs}):
            sub = [r for r in rs if r["template"] == template]
            out["per_template"][template] = {
                "n": len(sub),
                **{m: float(np.mean(_metric_values(sub, m, "fact_grad_cosine"))) for m in methods},
            }
        routing = [r["routing"]["bridge_mediated_fraction"] for r in rs if r.get("routing")]
        if routing:
            out["routing"] = {
                "bridge_mediated_fraction": _ci_dict(_mean_ci_safe(np.asarray(routing, dtype=np.float64), cfg))
            }
        out["validity"] = {
            "fact_drop_mean": float(np.mean([r["behaviour"]["fact_drop"] for r in rs])),
            "fact_grad_share_mean": float(np.mean([r["gradient"]["fact_grad_share"] for r in rs])),
            "seq_len_mean": float(np.mean([r["seq_len"] for r in rs])),
        }
        return out

    usable = [r for r in records if not r.get("error") and r["valid"] and r["measured"]]
    crit_hops = _criteria_hops(records, cfg)
    return {
        "counts": counts,
        "by_hops": {str(h): block([r for r in usable if int(r["num_hops"]) == h]) for h in hops_present},
        "criteria_hops": list(crit_hops),
        "criteria_set": block([r for r in usable if int(r["num_hops"]) in crit_hops]),
    }


def build_longrange_verdict(
    records: Sequence[dict[str, Any]],
    cfg: LongRangeConfig,
    gate: str = GATE_NAME,
) -> tuple[GateVerdict, dict[str, Any]]:
    """Turn per-example records into a `GateVerdict` (and the summary it was computed from).

    Preconditions (any not True -> INCONCLUSIVE):
      1. the methods the criteria need were measured;
      2. at least `cfg.min_valid_examples` valid examples in the criteria set;
      3. CDWB isolation exact on every measured backward (all hop counts, valid or not);
      4. the CDWB hooks did not change the forward pass (loss difference within tolerance);
      5. all methods at the matched active ratio;
      6. the second hop actually changed the active set on at least one example (otherwise
         "2-hop" and "1-hop" are the same method and the non-inferiority criterion is vacuous).
    Criteria (paired over the valid criteria-set examples, metric = fact-gradient cosine):
      A. cdwb_2hop - no_anchor  > `min_gap_vs_baselines`   (superiority, CI lower bound)
      B. cdwb_2hop - random     > `min_gap_vs_baselines`
      C. mean cdwb_2hop         > `min_fact_grad_cosine`   (absolute level, CI lower bound)
      D. cdwb_2hop - cdwb_1hop  > -`one_hop_margin`        (non-inferiority)
    With no valid examples the intervals are NaN and every criterion is INCONCLUSIVE.
    Reported as notes, not criteria: the oracle gap, whether 2 hops beats 1 hop, the routing
    diagnostic, the 1-hop control, the minimum detectable differences, excluded examples.
    """
    summary = summarize_longrange(records, cfg)
    verdict = GateVerdict(gate)
    crit_hops = tuple(summary["criteria_hops"])
    ok_records = [r for r in records if not r.get("error")]
    measured = [r for r in ok_records if r.get("measured")]
    crit = [r for r in measured if r["valid"] and int(r["num_hops"]) in crit_hops]
    n_crit = len(crit)
    hop_label = ",".join(str(h) for h in crit_hops) if crit_hops else "none"

    # ---- preconditions ---------------------------------------------------------------------
    missing = [m for m in REQUIRED_METHODS if m not in cfg.methods]
    verdict.add_precondition(
        "required methods measured (cdwb_2hop, cdwb_1hop, no_anchor, random)",
        not missing,
        f"missing: {missing}" if missing else "all present",
    )

    counts = summary["counts"]
    count_txt = "; ".join(
        f"hops={h}: {c['valid']}/{c['attempted']} valid "
        f"(behaviour {c['pass_behaviour']}, gradient {c['pass_gradient']}, errors {c['errors']})"
        for h, c in counts.items()
    )
    verdict.add_precondition(
        f"at least {cfg.min_valid_examples} valid examples in the criteria set (hops in {{{hop_label}}})",
        bool(n_crit >= cfg.min_valid_examples),
        f"{n_crit} valid and measured. {count_txt or 'no examples were evaluated'}",
    )

    iso_flags = [bool(m["isolation_ok"]) for r in measured for m in r["methods"].values()]
    iso_max = max(
        (
            max(m["max_inactive_hidden_grad"], m["max_inactive_embed_grad"])
            for r in measured
            for m in r["methods"].values()
            if math.isfinite(m["max_inactive_hidden_grad"])
        ),
        default=float("nan"),
    )
    verdict.add_precondition(
        "CDWB isolation exact (inactive hidden-state and input-embedding gradients are zero)",
        (all(iso_flags) if iso_flags else None),
        f"{sum(iso_flags)}/{len(iso_flags)} backward passes exact; max inactive gradient {iso_max:.3g} "
        f"(tolerance {cfg.isolation_atol:g})"
        if iso_flags
        else "no CDWB backward pass was measured",
    )

    diffs = [m["loss_abs_diff"] for r in measured for m in r["methods"].values()]
    floor = max((r["gradient"]["noise_floor_loss_diff"] for r in measured), default=0.0)
    tol = max(cfg.forward_tol, 4.0 * floor)
    verdict.add_precondition(
        "forward pass unchanged by the CDWB hooks",
        (bool(max(diffs) <= tol) if diffs else None),
        f"max |loss_cdwb - loss_exact| = {max(diffs):.3g}; tolerance {tol:.3g} "
        f"(= max(forward_tol {cfg.forward_tol:g}, 4 x no-hook repeat difference {floor:.3g}))"
        if diffs
        else "no CDWB forward pass was measured",
    )

    ratio_dev = [
        abs(m["active_ratio"] - cfg.target_ratio) for r in crit for m in r["methods"].values()
    ]
    verdict.add_precondition(
        "all methods at the matched active ratio",
        (bool(max(ratio_dev) <= cfg.ratio_tol) if ratio_dev else None),
        f"max | |U|/T - {cfg.target_ratio:g} | = {max(ratio_dev):.4f} (tolerance {cfg.ratio_tol:g})"
        if ratio_dev
        else "no valid measured example",
    )

    only_2hop = [r["selection"]["num_tokens_only_in_2hop"] for r in crit if r.get("selection")]
    verdict.add_precondition(
        "2-hop expansion operative (U of cdwb_2hop differs from U of cdwb_1hop)",
        (bool(sum(1 for n in only_2hop if n > 0) > 0) if only_2hop else None),
        f"{sum(1 for n in only_2hop if n > 0)}/{len(only_2hop)} examples where the second hop selected "
        f"tokens the first hop did not (mean {float(np.mean(only_2hop)):.1f} such tokens)"
        if only_2hop
        else "no valid measured example with both methods",
    )

    # ---- criteria --------------------------------------------------------------------------
    def values(method: str) -> np.ndarray:
        if not crit or any(method not in r["methods"] for r in crit):
            return np.asarray([], dtype=np.float64)
        return _metric_values(crit, method, "fact_grad_cosine")

    def paired(cand: str, base: str) -> ConfidenceInterval:
        a, b = values(cand), values(base)
        if a.shape != b.shape:
            a = b = np.asarray([], dtype=np.float64)
        return paired_diff_ci(a, b, confidence=cfg.confidence, n_boot=cfg.n_boot, seed=cfg.seed)

    def arm_means(*methods: str) -> str:
        parts = []
        for m in methods:
            v = values(m)
            parts.append(f"mean {m} = {float(np.mean(v)):.3f}" if v.size else f"mean {m} = n/a")
        return f"n = {n_crit}; " + ", ".join(parts)

    resolution: list[str] = []

    def note_resolution(label: str, ci: ConfidenceInterval) -> None:
        if ci.se is not None and math.isfinite(ci.se) and ci.se > 0:
            resolution.append(f"{label}: {mdd_from_se(ci.se):.3f}")
        else:
            resolution.append(f"{label}: not estimable (too few examples or zero spread)")

    ci_na = paired("cdwb_2hop", "no_anchor")
    verdict.add_superiority(
        "fact-gradient cosine: cdwb_2hop - no_anchor",
        ci_na,
        min_gap=cfg.min_gap_vs_baselines,
        detail=arm_means("cdwb_2hop", "no_anchor"),
    )
    note_resolution("cdwb_2hop - no_anchor", ci_na)

    ci_rand = paired("cdwb_2hop", "random")
    verdict.add_superiority(
        "fact-gradient cosine: cdwb_2hop - random",
        ci_rand,
        min_gap=cfg.min_gap_vs_baselines,
        detail=arm_means("cdwb_2hop", "random"),
    )
    note_resolution("cdwb_2hop - random", ci_rand)

    ci_abs = mean_ci(values("cdwb_2hop"), confidence=cfg.confidence, n_boot=cfg.n_boot, seed=cfg.seed)
    verdict.add_threshold(
        "fact-gradient cosine of cdwb_2hop (absolute level)",
        ci_abs,
        threshold=cfg.min_fact_grad_cosine,
        direction="above",
        detail=arm_means("cdwb_2hop"),
    )

    ci_1hop = paired("cdwb_2hop", "cdwb_1hop")
    verdict.add_noninferiority(
        "fact-gradient cosine: cdwb_2hop not worse than cdwb_1hop",
        ci_1hop,
        margin=cfg.one_hop_margin,
        detail=arm_means("cdwb_2hop", "cdwb_1hop"),
    )
    note_resolution("cdwb_2hop - cdwb_1hop", ci_1hop)

    # ---- notes -----------------------------------------------------------------------------
    verdict.add_note(
        "Scope: examples are natural-language documents built by cdwb.longrange_bench; an example "
        "counts only if the model under test passes (a) behavioural dependence (answer log-prob drop "
        f">= {cfg.min_logprob_drop:g} nats when the fact / each bridge is corrupted) and (b) gradient "
        f"dependence (fact tokens carry >= {cfg.min_fact_grad_share:g} of the exact input-embedding "
        f"gradient norm and >= {cfg.min_fact_grad_enrichment:g}x the per-token energy of filler). "
        "Intervals cover the randomised entities / values / filler for a fixed set of templates."
    )
    verdict.add_note(
        "Metric: cosine between the CDWB and exact input-embedding gradients on the fact-value "
        "tokens; it is 0 by definition when those tokens are outside U (their gradient is then exactly zero)."
    )
    if n_crit:
        verdict.add_note(
            f"2 hops vs 1 hop (cdwb_2hop - cdwb_1hop, criteria set): {ci_1hop}. Being better than 1 hop "
            "is not required; an interval entirely above 0 means 2-hop expansion helped."
        )
        if all("oracle" in r["methods"] for r in crit):
            ci_or = paired("oracle", "cdwb_2hop")
            verdict.add_note(
                f"Oracle gap (oracle - cdwb_2hop, fact-gradient cosine): {ci_or}; {arm_means('oracle', 'cdwb_2hop')}. "
                "The oracle forces the fact and bridge sentences into U without using attention; it is a "
                "span-aware reference, not a strict upper bound."
            )
        routing = [r["routing"]["bridge_mediated_fraction"] for r in crit if r.get("routing")]
        if routing:
            mean_r = float(np.mean(routing))
            verdict.add_note(
                f"Routing diagnostic: mean bridge-mediated fraction of the exact fact-token gradient = {mean_r:.3f} "
                f"(n = {len(routing)}; 0 = the fact is read without passing through the bridge tokens, 1 = "
                "entirely through them). If this is small, the examples are multi-hop in behaviour but not in "
                "gradient routing, and the 2-hop vs 1-hop comparison says little."
            )
    for hop, blk in summary["by_hops"].items():
        if int(hop) in crit_hops or not blk["n"] or "cdwb_2hop" not in blk["methods"]:
            continue
        parts = [
            f"{m} {blk['methods'][m]['fact_grad_cosine']['estimate']:.3f}"
            for m in blk["methods"]
        ]
        verdict.add_note(
            f"Control, hops={hop} (not part of the criteria; n = {blk['n']}): mean fact-gradient cosine "
            + ", ".join(parts)
        )
    verdict.add_note(
        "Resolution: smallest true mean difference in fact-gradient cosine detectable with 80% power at "
        "two-sided alpha 0.05 (normal approximation, optimistic below ~20 examples): " + "; ".join(resolution)
    )
    n_errors = sum(1 for r in records if r.get("error"))
    if n_errors:
        verdict.add_note(
            f"{n_errors} example(s) aborted with an error (e.g. out of memory), were excluded and are listed in "
            "the records."
        )
    n_roundtrip_bad = sum(1 for r in ok_records if (r.get("meta") or {}).get("decode_roundtrip_ok") is False)
    if n_roundtrip_bad:
        verdict.add_note(
            f"{n_roundtrip_bad} example(s) did not decode back to the intended text (the tokenizer does not "
            "tokenise segments independently, or cleans up spaces on decode). Spans are still exact, but "
            "inspect one decoded example before trusting the prompts."
        )
    n_measured_invalid = sum(1 for r in measured if not r["valid"])
    if n_measured_invalid:
        verdict.add_note(
            f"{n_measured_invalid} INVALID example(s) were measured for plumbing checks only; they enter the "
            "isolation / forward preconditions but no statistic and no criterion."
        )
    verdict.add_note(
        "Four criteria are each tested at the stated confidence with no multiple-comparison correction; "
        "the family-wise error rate is therefore higher than for a single test."
    )
    return verdict, summary
