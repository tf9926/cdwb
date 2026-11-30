"""Multi-turn coding-agent trajectory loader, tokenizer formatter, length bucketer, and zero-leakage splitter.

Supports real, publicly accessible (non-gated) HuggingFace multi-turn SWE / coding-agent trajectory
datasets targeting 16K-64K token sequences where assistant action/edit turns are ~5-15% of tokens
and tool/file/test observations are ~85-95%:

  1. ``SWE-bench/SWE-smith-trajectories`` (splits: ``"xml"`` [recommended], ``"ticks"``, ``"tool"``;
     ~24K-26K rows per split; columns: ``messages``, ``instance_id``, ``resolved``, ``model``,
     ``traj_id``, ``patch``).
  2. ``nebius/SWE-agent-trajectories`` (split: ``"train"``; >80K rows; columns: ``trajectory``,
     ``instance_id``, ``model_name``, ``target``, ``exit_status``).
  3. ``SWE-Gym/OpenHands-SFT-Trajectories`` (split: ``"train"``; ~491 resolved rows; ``messages``).
  4. ``R2E-Gym/R2EGym-SFT-Trajectories`` (split: ``"train"``; ~3.23K rows; ``messages``).
  5. Local ``.jsonl`` files or deterministic synthetic multi-turn coding-agent fixtures for CPU tests.

Causal Shift & Scattered Loss-Support Contract
----------------------------------------------
For a formatted sequence ``full_ids`` of length ``T + 1``:
  * Model inputs are ``ids_in = full_ids[:-1]`` (length ``T``).
  * Next-token targets are ``targets = full_ids[1:]`` (length ``T``).
  * Standard HF ``labels`` (length ``T + 1``) has ``labels[k] = full_ids[k]`` iff token ``k >= 1``
    belongs to an assistant content/end-of-turn span, and ``-100`` otherwise (including role headers,
    system prompts, user prompts, and tool/environment observations).
  * ``pos_s`` (sorted 1D list of input indices in ``[0, T)``) satisfies:
        ``pos_s == [p for p in range(T) if labels[p + 1] != -100]``
        ``targets[p] == full_ids[p + 1] == labels[p + 1]`` for every ``p in pos_s``.
Because assistant turns alternate with long tool observations, ``pos_s`` consists of scattered
multi-turn spans ``S = S_1 U S_2 U ... U S_K`` across the full context window.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

import numpy as np

# ======================================================================================
# Verified Public HuggingFace Dataset Registry & Length Buckets
# ======================================================================================


@dataclass(frozen=True)
class TrajectoryDatasetSpec:
    """Metadata for a verified public (non-gated) multi-turn coding-agent trajectory dataset."""

    alias: str
    hf_id: str
    default_split: str
    schema: str  # "messages_json" | "nebius_trajectory" | "messages_list"
    gated: bool
    approx_rows: int
    notes: str


DATASET_SPECS: dict[str, TrajectoryDatasetSpec] = {
    "swe-smith": TrajectoryDatasetSpec(
        alias="swe-smith",
        hf_id="SWE-bench/SWE-smith-trajectories",
        default_split="xml",
        schema="messages_json",
        gated=False,
        approx_rows=26100,
        notes="Primary recommended 16K-64K multi-turn SWE-agent trajectories (XML-formatted tool calls, explicit resolved & patch columns).",
    ),
    "swe-smith-ticks": TrajectoryDatasetSpec(
        alias="swe-smith-ticks",
        hf_id="SWE-bench/SWE-smith-trajectories",
        default_split="ticks",
        schema="messages_json",
        gated=False,
        approx_rows=25800,
        notes="SWE-smith trajectories with backtick-delimited tool commands.",
    ),
    "swe-smith-tool": TrajectoryDatasetSpec(
        alias="swe-smith-tool",
        hf_id="SWE-bench/SWE-smith-trajectories",
        default_split="tool",
        schema="messages_json",
        gated=False,
        approx_rows=24100,
        notes="SWE-smith trajectories with structured OpenAI/Anthropic tool_calls fields.",
    ),
    "nebius-swe-agent": TrajectoryDatasetSpec(
        alias="nebius-swe-agent",
        hf_id="nebius/SWE-agent-trajectories",
        default_split="train",
        schema="nebius_trajectory",
        gated=False,
        approx_rows=80000,
        notes="Large-scale SWE-agent trajectories over SWE-bench-extra (trajectory JSON string, target bool).",
    ),
    "swe-gym-openhands": TrajectoryDatasetSpec(
        alias="swe-gym-openhands",
        hf_id="SWE-Gym/OpenHands-SFT-Trajectories",
        default_split="train",
        schema="messages_list",
        gated=False,
        approx_rows=491,
        notes="Resolved OpenHands multi-turn trajectories on SWE-Gym repositories.",
    ),
    "r2e-gym": TrajectoryDatasetSpec(
        alias="r2e-gym",
        hf_id="R2E-Gym/R2EGym-SFT-Trajectories",
        default_split="train",
        schema="messages_list",
        gated=False,
        approx_rows=3230,
        notes="R2E-Gym procedural multi-turn SFT trajectories.",
    ),
}

#: Canonical sequence-length buckets (inclusive upper bound, exclusive lower bound).
LENGTH_BUCKETS: dict[str, tuple[int, int]] = {
    "short": (0, 8192),
    "16k": (8192, 16384),
    "24k": (16384, 24576),
    "32k": (24576, 32768),
    "64k": (32768, 65536),
    "over64k": (65536, 10_000_000),
}

TARGET_LONG_BUCKETS: tuple[str, ...] = ("16k", "24k", "32k", "64k")


def resolve_dataset_spec(dataset_name: str, split: Optional[str] = None) -> tuple[str, str, Optional[TrajectoryDatasetSpec]]:
    """Resolve a dataset alias (e.g. ``"swe-smith"``) or raw HF repo ID to ``(hf_id, split, spec)``."""
    key = str(dataset_name).strip()
    if key in DATASET_SPECS:
        spec = DATASET_SPECS[key]
        return spec.hf_id, (split or spec.default_split), spec
    for spec in DATASET_SPECS.values():
        if spec.hf_id == key:
            return spec.hf_id, (split or spec.default_split), spec
    return key, (split or "train"), None


# ======================================================================================
# Data Structures
# ======================================================================================


@dataclass(frozen=True)
class ChatTurn:
    """One normalized conversational turn inside an agent trajectory."""

    role: str  # "system" | "user" | "assistant" | "tool"
    content: str


@dataclass(frozen=True)
class RawTrajectory:
    """Normalized untokenized multi-turn coding-agent trajectory."""

    traj_id: str
    instance_id: str
    repo: str
    messages: tuple[ChatTurn, ...]
    resolved: Optional[bool] = None
    model_name: str = ""
    patch: str = ""
    source: str = ""


@dataclass(frozen=True)
class AssistantTurnSpan:
    """Exact token & next-token-prediction coordinates for one assistant turn.

    In ``full_ids`` (length ``T + 1``):
      * ``token_start .. token_end`` (half-open) are the supervised assistant content + EOT tokens.
      * ``pos_start .. pos_end`` (half-open) are the corresponding input positions in ``ids_in``
        (length ``T``) predicting those tokens: ``pos_start = token_start - 1``,
        ``pos_end = token_end - 1``.
    """

    turn_idx: int
    token_start: int
    token_end: int
    pos_start: int
    pos_end: int
    content: str
    is_tool_turn: bool
    is_edit_turn: bool


@dataclass
class AgentTrajectoryExample:
    """Tokenized multi-turn coding-agent trajectory ready for SFT, CDWB, or downstream eval."""

    traj_id: str
    instance_id: str
    repo: str
    full_ids: list[int]                    # Length T + 1
    pos_s: list[int]                       # Sorted scattered input positions in [0, T) predicting assistant tokens
    labels: list[int]                      # Length T + 1; full_ids[k] for supervised assistant tokens (k>=1), else -100
    turn_spans: list[AssistantTurnSpan]    # Per-assistant-turn coordinates and raw text
    turn_ids_s: list[int]                  # Aligned with pos_s: index into turn_spans
    is_edit_s: list[bool]                  # Aligned with pos_s: True iff inside an edit/patch turn
    is_tool_s: list[bool]                  # Aligned with pos_s: True iff inside a tool-call turn
    problem_hash: str                      # SHA-256 of normalized problem statement (for contamination checks)
    patch: str = ""                        # Gold patch if provided by dataset
    resolved: Optional[bool] = None
    messages: tuple[ChatTurn, ...] = ()    # Kept for deterministic generation/localization eval
    dropped_turns: int = 0
    chat_style: str = "chatml"

    @property
    def seq_len(self) -> int:
        return len(self.full_ids) - 1

    @property
    def n_assistant_tokens(self) -> int:
        return len(self.pos_s)

    @property
    def n_assistant_turns(self) -> int:
        return len(self.turn_spans)

    @property
    def assistant_fraction(self) -> float:
        return float(len(self.pos_s)) / float(max(1, self.seq_len))

    @property
    def observation_fraction(self) -> float:
        return 1.0 - self.assistant_fraction

    @property
    def length_bucket(self) -> str:
        return assign_length_bucket(self.seq_len)

    def num_contiguous_spans(self) -> int:
        """Count distinct contiguous runs inside ``pos_s`` (for multi-turn scattered-S checks)."""
        if not self.pos_s:
            return 0
        runs = 1
        for i in range(1, len(self.pos_s)):
            if self.pos_s[i] != self.pos_s[i - 1] + 1:
                runs += 1
        return runs


# ======================================================================================
# Repo Extraction & Schema Normalization
# ======================================================================================

_SMITH_COMMIT_RE = re.compile(r"\.[0-9a-f]{6,}(?:\..*)?$")
_ISSUE_SUFFIX_RE = re.compile(r"-\d+(?:[-_].*)?$")
_EDIT_HINT_RE = re.compile(
    r"(?:diff --git|^---\s+a/|^\+\+\+\s+b/|^@@\s+-\d+|str_replace_editor|edit_file|<function=edit|\bapply_patch\b|<<<<<<\s*SEARCH)",
    re.MULTILINE,
)
_TOOL_HINT_RE = re.compile(
    r"(<function=|<tool_call>|```(?:bash|sh|shell|python)|^\s*(?:open|goto|edit|search_file|search_dir|find_file|grep|pytest|python|submit|ls|cat|sed)\b)",
    re.MULTILINE,
)


def extract_repo_from_instance_id(instance_id: str) -> str:
    """Extract canonical lowercase ``owner/repo`` from SWE-smith / SWE-bench / SWE-Gym instance IDs.

    Examples:
      * ``"marshmallow-code__apispec.8b421526.func_pm_remove_assign__kdkrbg6a"`` -> ``"marshmallow-code/apispec"``
      * ``"scikit-learn__scikit-learn-13497"`` -> ``"scikit-learn/scikit-learn"``
      * ``"zope__zope.interface.1a2b3c4d.bug__xyz"`` -> ``"zope/zope.interface"``
      * ``"django/django-11099"`` -> ``"django/django"``
    """
    raw = str(instance_id or "").strip()
    if not raw:
        return "unknown/unknown"
    if "__" in raw:
        parts = raw.split("__")
        owner = parts[0].strip()
        repo_part = parts[1].strip() if len(parts) > 1 else ""
        repo_part = _SMITH_COMMIT_RE.sub("", repo_part)
        repo_part = _ISSUE_SUFFIX_RE.sub("", repo_part)
        # Fallback if a non-hex dotted mutation suffix remains after repo name
        if ".func_" in repo_part:
            repo_part = repo_part.split(".func_", 1)[0]
        if owner and repo_part:
            return f"{owner}/{repo_part}".lower()
        if owner:
            return owner.lower()
    if "/" in raw:
        owner, rest = raw.split("/", 1)
        rest = _SMITH_COMMIT_RE.sub("", rest)
        rest = _ISSUE_SUFFIX_RE.sub("", rest)
        if owner.strip() and rest.strip():
            return f"{owner.strip()}/{rest.strip()}".lower()
    cleaned = _ISSUE_SUFFIX_RE.sub("", raw)
    return cleaned.lower()


def extract_repo_from_row(row: dict[str, Any], instance_id: str) -> str:
    """Extract canonical lowercase ``owner/repo`` preferring explicit ``repo`` column."""
    for key in ("repo", "repository", "repo_name"):
        val = row.get(key)
        if val is not None and str(val).strip():
            s = str(val).strip()
            if "__" in s and "/" not in s:
                s = s.replace("__", "/", 1)
            return s.lower()
    return extract_repo_from_instance_id(instance_id)


def _canonicalize_role(role: Any) -> str:
    r = str(role or "").strip().lower()
    if r in ("system", "developer"):
        return "system"
    if r in ("assistant", "ai", "model", "agent"):
        return "assistant"
    if r in ("tool", "function", "observation", "environment", "env"):
        return "tool"
    return "user"


def _flatten_content(content: Any, tool_calls: Any = None) -> str:
    """Flatten string or structured list-of-blocks message content (+ optional tool_calls) into text."""
    parts: list[str] = []
    if isinstance(content, str):
        if content:
            parts.append(content)
    elif isinstance(content, list):
        for blk in content:
            if isinstance(blk, str):
                parts.append(blk)
            elif isinstance(blk, dict):
                btype = str(blk.get("type", "")).lower()
                if btype in ("text", "input_text", "output_text"):
                    txt = blk.get("text", "")
                    if txt:
                        parts.append(str(txt))
                elif btype == "tool_use":
                    name = blk.get("name", "")
                    inp = blk.get("input", blk.get("arguments", {}))
                    payload = json.dumps({"name": name, "arguments": inp}, sort_keys=True, ensure_ascii=False)
                    parts.append(f"<tool_call>\n{payload}\n</tool_call>")
                elif btype == "tool_result":
                    parts.append(str(blk.get("content", "")))
                elif "content" in blk:
                    parts.append(str(blk["content"]))
                elif "text" in blk:
                    parts.append(str(blk["text"]))
    elif content is not None:
        parts.append(str(content))

    if isinstance(tool_calls, str) and tool_calls.strip():
        try:
            tool_calls = json.loads(tool_calls)
        except Exception:
            parts.append(f"<tool_call>\n{tool_calls.strip()}\n</tool_call>")
            tool_calls = None

    if isinstance(tool_calls, list) and tool_calls:
        for tc in tool_calls:
            if isinstance(tc, dict):
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                name = fn.get("name", "")
                args = fn.get("arguments", fn.get("input", {}))
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        pass
                payload = json.dumps({"name": name, "arguments": args}, sort_keys=True, ensure_ascii=False)
                parts.append(f"<tool_call>\n{payload}\n</tool_call>")
            elif tc is not None:
                parts.append(f"<tool_call>\n{tc}\n</tool_call>")

    return "\n".join(p for p in parts if p is not None and str(p) != "")


def _parse_json_maybe(raw: Any) -> Any:
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        return json.loads(s)
    return raw


def _parse_messages_sequence(raw_seq: Any) -> list[ChatTurn]:
    """Parse OpenAI/SWE-smith/SWE-Gym/R2E-Gym/Nebius message or trajectory arrays into ``ChatTurn``s."""
    parsed = _parse_json_maybe(raw_seq)
    if isinstance(parsed, dict):
        for k in ("messages", "trajectory", "history", "steps"):
            if k in parsed:
                parsed = parsed[k]
                break
    if not isinstance(parsed, list):
        return []

    turns: list[ChatTurn] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue

        # Case A: SWE-agent step format with thought/action/observation (no explicit role or mixed)
        has_tao = any(k in item for k in ("thought", "action", "observation"))
        has_role = "role" in item or "from" in item
        if has_tao and not has_role:
            thought = str(item.get("thought") or "").strip()
            action = str(item.get("action") or "").strip()
            obs = str(item.get("observation") or "").strip()
            asst_parts = []
            if thought:
                asst_parts.append(thought)
            if action:
                asst_parts.append(f"```bash\n{action}\n```" if "```" not in action and "<function=" not in action else action)
            if asst_parts:
                turns.append(ChatTurn(role="assistant", content="\n".join(asst_parts)))
            if obs:
                turns.append(ChatTurn(role="tool", content=obs))
            continue

        # Case B: Standard chat/role turn (including Nebius `role: "ai"` + optional `thought`/`action`)
        raw_role = item.get("role", item.get("from", "user"))
        role = _canonicalize_role(raw_role)
        raw_content = item.get("content")
        if raw_content is None:
            raw_content = item.get("response", item.get("value", item.get("text")))
        content = _flatten_content(raw_content, tool_calls=item.get("tool_calls"))

        if not content and has_tao:
            if role == "assistant":
                t_txt = str(item.get("thought") or "").strip()
                a_txt = str(item.get("action") or "").strip()
                content = "\n".join(x for x in (t_txt, a_txt) if x)
            else:
                content = str(item.get("observation") or "").strip()

        if content.strip():
            turns.append(ChatTurn(role=role, content=content))

        # Some SWE-agent rows attach an observation field directly on an assistant turn
        if role == "assistant" and item.get("observation"):
            obs = str(item["observation"]).strip()
            if obs:
                turns.append(ChatTurn(role="tool", content=obs))

    return turns


def normalize_trajectory_row(
    row: dict[str, Any],
    *,
    row_index: int = 0,
    source: str = "",
) -> tuple[Optional[RawTrajectory], str]:
    """Normalize a raw dataset row from any supported schema into a ``RawTrajectory``."""
    raw_msgs = None
    for col in ("messages", "trajectory", "history", "conversations"):
        if col in row and row[col] is not None:
            raw_msgs = row[col]
            break
    if raw_msgs is None:
        return None, "missing_messages_column"

    try:
        turns = _parse_messages_sequence(raw_msgs)
    except Exception:
        return None, "malformed_messages_json"

    if not turns:
        return None, "empty_messages"

    instance_id = str(row.get("instance_id") or row.get("task_id") or row.get("id") or "").strip()
    if not instance_id:
        instance_id = f"{source or 'traj'}-row-{row_index}"

    traj_id = str(row.get("traj_id") or row.get("trajectory_id") or "").strip()
    if not traj_id:
        traj_id = f"{instance_id}#{row_index}"

    repo = extract_repo_from_row(row, instance_id)

    resolved: Optional[bool] = None
    for key in ("resolved", "target", "passed", "success"):
        if key in row and row[key] is not None:
            val = row[key]
            if isinstance(val, bool):
                resolved = val
            elif isinstance(val, (int, float)):
                resolved = bool(val)
            elif isinstance(val, str):
                resolved = val.strip().lower() in ("true", "1", "yes", "resolved", "passed")
            break

    model_name = str(row.get("model") or row.get("model_name") or "").strip()
    patch = str(row.get("patch") or row.get("model_patch") or row.get("git_patch") or row.get("submission") or "")

    return (
        RawTrajectory(
            traj_id=traj_id,
            instance_id=instance_id,
            repo=repo,
            messages=tuple(turns),
            resolved=resolved,
            model_name=model_name,
            patch=patch,
            source=source,
        ),
        "ok",
    )


# ======================================================================================
# Tokenizer Formatting & Exact Multi-Turn Scattered Assistant-Only Loss Mask
# ======================================================================================


def detect_chat_style(tokenizer: Any) -> str:
    """Detect chat framing style compatible with ``tokenizer`` without triggering downloads."""
    vocab: dict[str, int] = {}
    if hasattr(tokenizer, "get_vocab"):
        try:
            vocab = tokenizer.get_vocab() or {}
        except Exception:
            vocab = {}
    if "<|start_header_id|>" in vocab and "<|eot_id|>" in vocab:
        return "llama3"
    return "chatml"


def _turn_delimiters(role: str, style: str) -> tuple[str, str]:
    if style == "llama3":
        return f"<|start_header_id|>{role}<|end_header_id|>\n\n", "<|eot_id|>"
    # Default ChatML (native to Qwen2/Qwen3 and clean for generic/stub tokenizers)
    return f"<|im_start|>{role}\n", "<|im_end|>\n"


def _encode_no_special(tokenizer: Any, text: str) -> list[int]:
    if not text:
        return []
    return [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]


def _compute_problem_hash(messages: Sequence[ChatTurn]) -> str:
    """Stable hash of the initial user problem description for strict cross-split dedup."""
    for turn in messages:
        if turn.role == "user" and turn.content.strip():
            norm = " ".join(turn.content.split())
            return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:32]
    joined = " ".join(t.content for t in messages[:2])
    return hashlib.sha256(" ".join(joined.split()).encode("utf-8")).hexdigest()[:32]


def _classify_assistant_turn(content: str) -> tuple[bool, bool]:
    """Return ``(is_tool_turn, is_edit_turn)`` from assistant turn content."""
    is_edit = bool(_EDIT_HINT_RE.search(content))
    is_tool = is_edit or bool(_TOOL_HINT_RE.search(content))
    return is_tool, is_edit


def assign_length_bucket(seq_len: int) -> str:
    """Assign ``seq_len`` to a canonical length bucket (``short|16k|24k|32k|64k|over64k``)."""
    n = int(seq_len)
    for name, (lo, hi) in LENGTH_BUCKETS.items():
        if lo < n <= hi or (name == "short" and n <= hi):
            return name
    return "over64k"


def format_trajectory_example(
    traj: RawTrajectory,
    tokenizer: Any,
    *,
    max_seq_len: int = 32768,
    min_seq_len: int = 1024,
    min_assistant_turns: int = 2,
    min_assistant_frac: float = 0.01,
    max_assistant_frac: float = 0.35,
    truncate_turns: bool = False,
    chat_style: Optional[str] = None,
) -> tuple[Optional[AgentTrajectoryExample], str]:
    """Tokenize a ``RawTrajectory`` into an ``AgentTrajectoryExample`` with exact multi-turn scattered ``S``.

    Loss masking rules:
      * System prompts, user prompts, tool/environment observations, AND assistant role headers
        (``<|im_start|>assistant\\n``) are masked out (``labels == -100``, excluded from ``pos_s``).
      * Assistant turn bodies PLUS their end-of-turn delimiter (``<|im_end|>\\n`` or ``<|eot_id|>``)
        are supervised (included in ``pos_s`` at causal predecessor indices ``k - 1``).
      * Guarantee: for every ``p in pos_s``, ``full_ids[p + 1] == labels[p + 1] != -100`` and
        every non-assistant token has ``labels[k] == -100`` and ``(k - 1) not in pos_s``.
    """
    style = chat_style or detect_chat_style(tokenizer)
    messages = list(traj.messages)
    if not messages:
        return None, "empty_messages"

    # Pre-tokenize each turn independently so we can drop complete trailing turns if requested
    # without ever splitting an assistant response in half.
    bos_ids: list[int] = []
    if style == "llama3":
        bos_id = getattr(tokenizer, "bos_token_id", None)
        if bos_id is not None:
            bos_ids = [int(bos_id)]

    tokenized_turns: list[tuple[ChatTurn, list[int], list[int]]] = []
    for turn in messages:
        prefix_s, suffix_s = _turn_delimiters(turn.role, style)
        prefix_ids = _encode_no_special(tokenizer, prefix_s)
        body_ids = _encode_no_special(tokenizer, turn.content) + _encode_no_special(tokenizer, suffix_s)
        if not body_ids:
            continue
        tokenized_turns.append((turn, prefix_ids, body_ids))

    if not tokenized_turns:
        return None, "empty_tokenized_turns"

    dropped_turns = 0
    max_full_len = int(max_seq_len) + 1  # full_ids has length seq_len + 1

    def _total_len(seq: Sequence[tuple[ChatTurn, list[int], list[int]]]) -> int:
        return len(bos_ids) + sum(len(p) + len(b) for _, p, b in seq)

    if _total_len(tokenized_turns) > max_full_len:
        if not truncate_turns:
            return None, "exceeds_max_seq_len"
        while len(tokenized_turns) > 1 and _total_len(tokenized_turns) > max_full_len:
            tokenized_turns.pop()
            dropped_turns += 1
        # Trim trailing non-assistant observation turns so sequence ends cleanly on an assistant turn
        while tokenized_turns and tokenized_turns[-1][0].role != "assistant":
            tokenized_turns.pop()
            dropped_turns += 1
        if not tokenized_turns or _total_len(tokenized_turns) > max_full_len:
            return None, "exceeds_max_seq_len_after_truncation"

    full_ids: list[int] = list(bos_ids)
    is_asst_tok: list[bool] = [False] * len(bos_ids)
    turn_spans: list[AssistantTurnSpan] = []
    turn_ids_per_tok: list[int] = [-1] * len(bos_ids)
    edit_per_tok: list[bool] = [False] * len(bos_ids)
    tool_per_tok: list[bool] = [False] * len(bos_ids)
    kept_messages: list[ChatTurn] = []

    for turn, prefix_ids, body_ids in tokenized_turns:
        kept_messages.append(turn)
        full_ids.extend(prefix_ids)
        is_asst_tok.extend([False] * len(prefix_ids))
        turn_ids_per_tok.extend([-1] * len(prefix_ids))
        edit_per_tok.extend([False] * len(prefix_ids))
        tool_per_tok.extend([False] * len(prefix_ids))

        tok_start = len(full_ids)
        full_ids.extend(body_ids)
        tok_end = len(full_ids)

        if turn.role == "assistant":
            # Token 0 has no causal predecessor in ids_in = full_ids[:-1]; skip k=0 if it ever occurs.
            sup_start = max(1, tok_start)
            span_idx = len(turn_spans)
            is_tool, is_edit = _classify_assistant_turn(turn.content)
            for k in range(tok_start, tok_end):
                sup = k >= sup_start
                is_asst_tok.append(sup)
                turn_ids_per_tok.append(span_idx if sup else -1)
                edit_per_tok.append(is_edit if sup else False)
                tool_per_tok.append(is_tool if sup else False)
            if tok_end > sup_start:
                turn_spans.append(
                    AssistantTurnSpan(
                        turn_idx=span_idx,
                        token_start=sup_start,
                        token_end=tok_end,
                        pos_start=sup_start - 1,
                        pos_end=tok_end - 1,
                        content=turn.content,
                        is_tool_turn=is_tool,
                        is_edit_turn=is_edit,
                    )
                )
        else:
            is_asst_tok.extend([False] * len(body_ids))
            turn_ids_per_tok.extend([-1] * len(body_ids))
            edit_per_tok.extend([False] * len(body_ids))
            tool_per_tok.extend([False] * len(body_ids))

    seq_len = len(full_ids) - 1
    if seq_len < int(min_seq_len):
        return None, "below_min_seq_len"
    if seq_len > int(max_seq_len):
        return None, "exceeds_max_seq_len"
    if len(turn_spans) < int(min_assistant_turns):
        return None, "too_few_assistant_turns"

    # Build causal-shifted pos_s and HF-aligned labels (length T + 1).
    labels: list[int] = [-100] * len(full_ids)
    pos_s: list[int] = []
    turn_ids_s: list[int] = []
    is_edit_s: list[bool] = []
    is_tool_s: list[bool] = []
    for k in range(1, len(full_ids)):
        if is_asst_tok[k]:
            labels[k] = full_ids[k]
            pos_s.append(k - 1)
            turn_ids_s.append(turn_ids_per_tok[k])
            is_edit_s.append(edit_per_tok[k])
            is_tool_s.append(tool_per_tok[k])

    if not pos_s:
        return None, "empty_assistant_mask"

    asst_frac = float(len(pos_s)) / float(seq_len)
    if asst_frac < float(min_assistant_frac):
        return None, "assistant_fraction_too_small"
    if asst_frac > float(max_assistant_frac):
        return None, "assistant_fraction_too_large"

    return (
        AgentTrajectoryExample(
            traj_id=traj.traj_id,
            instance_id=traj.instance_id,
            repo=traj.repo,
            full_ids=full_ids,
            pos_s=pos_s,
            labels=labels,
            turn_spans=turn_spans,
            turn_ids_s=turn_ids_s,
            is_edit_s=is_edit_s,
            is_tool_s=is_tool_s,
            problem_hash=_compute_problem_hash(kept_messages),
            patch=traj.patch,
            resolved=traj.resolved,
            messages=tuple(kept_messages),
            dropped_turns=dropped_turns,
            chat_style=style,
        ),
        "ok",
    )


# ======================================================================================
# Zero-Leakage Splits & Bucket Statistics
# ======================================================================================


def assert_zero_traj_leakage(
    train_examples: Sequence[AgentTrajectoryExample],
    eval_examples: Sequence[AgentTrajectoryExample],
) -> None:
    """Strictly assert ZERO overlap in ``repo``, ``instance_id``, ``traj_id``, and ``problem_hash``."""
    train_repos = {ex.repo for ex in train_examples}
    eval_repos = {ex.repo for ex in eval_examples}
    overlap_repos = train_repos & eval_repos
    if overlap_repos:
        raise ValueError(
            f"Trajectory data leakage: {len(overlap_repos)} overlapping repo(s) between train and eval "
            f"(examples: {sorted(overlap_repos)[:5]})"
        )

    train_insts = {ex.instance_id for ex in train_examples}
    eval_insts = {ex.instance_id for ex in eval_examples}
    overlap_insts = train_insts & eval_insts
    if overlap_insts:
        raise ValueError(
            f"Trajectory data leakage: {len(overlap_insts)} overlapping instance_id(s) between train and eval "
            f"(examples: {sorted(overlap_insts)[:5]})"
        )

    train_trajs = {ex.traj_id for ex in train_examples}
    eval_trajs = {ex.traj_id for ex in eval_examples}
    overlap_trajs = train_trajs & eval_trajs
    if overlap_trajs:
        raise ValueError(
            f"Trajectory data leakage: {len(overlap_trajs)} overlapping traj_id(s) between train and eval "
            f"(examples: {sorted(overlap_trajs)[:5]})"
        )

    train_hashes = {ex.problem_hash for ex in train_examples}
    eval_hashes = {ex.problem_hash for ex in eval_examples}
    overlap_hashes = train_hashes & eval_hashes
    if overlap_hashes:
        raise ValueError(
            f"Trajectory data leakage: {len(overlap_hashes)} overlapping problem statement hash(es) between train and eval."
        )


def split_train_eval_by_repo(
    examples: Sequence[AgentTrajectoryExample],
    *,
    num_train: int,
    num_eval: int,
    data_seed: int = 42,
    eval_seed: int = 1234,
    eval_repo_frac: float = 0.25,
) -> tuple[list[AgentTrajectoryExample], list[AgentTrajectoryExample]]:
    """Deterministically split ``examples`` into repo-disjoint, instance-disjoint train & eval sets.

    Repositories are partitioned FIRST (seeded by ``eval_seed`` so held-out eval repos remain fixed
    even when ``data_seed`` varies across training runs), guaranteeing zero repo/instance leakage.
    """
    by_repo: dict[str, list[AgentTrajectoryExample]] = {}
    for ex in examples:
        by_repo.setdefault(ex.repo, []).append(ex)

    repos = sorted(by_repo.keys())
    if len(repos) < 2:
        raise ValueError(
            f"Need at least 2 distinct repositories to build a zero-leakage train/eval split; got {repos!r}."
        )

    rng_repos = random.Random(f"cdwb-traj-repo-split:{int(eval_seed)}")
    rng_repos.shuffle(repos)

    # Greedily assign repos to eval without ever starving train_pool.
    total_examples = len(examples)
    target_eval_pool = max(int(num_eval), int(math.ceil(eval_repo_frac * total_examples)))
    # Cap target_eval_pool so we leave at least num_train examples for train whenever total allows.
    if total_examples > int(num_train):
        target_eval_pool = min(target_eval_pool, max(int(num_eval), total_examples - int(num_train)))

    eval_repos: set[str] = set()
    eval_pool_count = 0
    for r in repos:
        if len(eval_repos) >= len(repos) - 1:
            break
        r_len = len(by_repo[r])
        remaining_for_train = total_examples - (eval_pool_count + r_len)
        # Skip a repo if adding it would starve train_pool below num_train (when another repo can keep train healthy).
        if remaining_for_train < int(num_train):
            continue
        eval_repos.add(r)
        eval_pool_count += r_len
        if eval_pool_count >= target_eval_pool:
            break

    # Fallback when total_examples is tight and every single repo would drop train below num_train:
    # pick smallest repos for eval until we have >=1 repo (and up to num_eval) while leaving largest repo(s) for train.
    if not eval_repos:
        for r in sorted(repos, key=lambda name: (len(by_repo[name]), name)):
            if len(eval_repos) >= len(repos) - 1:
                break
            eval_repos.add(r)
            eval_pool_count += len(by_repo[r])
            if eval_pool_count >= int(num_eval):
                break

    train_pool = [ex for r in repos if r not in eval_repos for ex in by_repo[r]]
    eval_pool = [ex for r in repos if r in eval_repos for ex in by_repo[r]]

    # Deduplicate by instance_id and problem_hash within each split, then shuffle deterministically.
    def _sample_unique(pool: list[AgentTrajectoryExample], limit: int, seed_tag: str) -> list[AgentTrajectoryExample]:
        idx = list(range(len(pool)))
        random.Random(seed_tag).shuffle(idx)
        kept: list[AgentTrajectoryExample] = []
        seen_inst: set[str] = set()
        seen_hash: set[str] = set()
        for i in idx:
            ex = pool[i]
            if ex.instance_id in seen_inst or ex.problem_hash in seen_hash:
                continue
            seen_inst.add(ex.instance_id)
            seen_hash.add(ex.problem_hash)
            kept.append(ex)
            if len(kept) >= int(limit):
                break
        return kept

    eval_out = _sample_unique(eval_pool, int(num_eval), f"cdwb-traj-eval-order:{int(eval_seed)}")
    eval_hashes = {ex.problem_hash for ex in eval_out}
    train_pool_clean = [ex for ex in train_pool if ex.problem_hash not in eval_hashes]
    train_out = _sample_unique(train_pool_clean, int(num_train), f"cdwb-traj-train-order:{int(data_seed)}")

    if not train_out:
        raise RuntimeError(f"Zero training examples after repo-disjoint split (train_pool={len(train_pool)}).")
    if not eval_out:
        raise RuntimeError(f"Zero eval examples after repo-disjoint split (eval_pool={len(eval_pool)}).")

    assert_zero_traj_leakage(train_out, eval_out)
    return train_out, eval_out


def bucket_summary(examples: Sequence[AgentTrajectoryExample]) -> dict[str, Any]:
    """Compute length-bucket distribution, assistant token ratio, and scattered-span summary."""
    counts: dict[str, int] = {k: 0 for k in LENGTH_BUCKETS}
    seq_lens: list[int] = []
    asst_fracs: list[float] = []
    n_turns: list[int] = []
    n_spans: list[int] = []
    for ex in examples:
        b = ex.length_bucket
        counts[b] = counts.get(b, 0) + 1
        seq_lens.append(ex.seq_len)
        asst_fracs.append(ex.assistant_fraction)
        n_turns.append(ex.n_assistant_turns)
        n_spans.append(ex.num_contiguous_spans())

    if not examples:
        return {"n": 0, "buckets": counts}

    arr_len = np.asarray(seq_lens, dtype=np.float64)
    arr_frac = np.asarray(asst_fracs, dtype=np.float64)
    return {
        "n": len(examples),
        "n_repos": len({ex.repo for ex in examples}),
        "buckets": {k: v for k, v in counts.items() if v > 0},
        "seq_len_min": int(arr_len.min()),
        "seq_len_median": float(np.median(arr_len)),
        "seq_len_mean": float(arr_len.mean()),
        "seq_len_p90": float(np.quantile(arr_len, 0.90)),
        "seq_len_max": int(arr_len.max()),
        "assistant_frac_mean": float(arr_frac.mean()),
        "assistant_frac_min": float(arr_frac.min()),
        "assistant_frac_max": float(arr_frac.max()),
        "mean_assistant_turns": float(np.mean(n_turns)),
        "mean_scattered_spans": float(np.mean(n_spans)),
    }


def manifest_sha256(examples: Sequence[AgentTrajectoryExample]) -> str:
    """Exact SHA-256 digest over example IDs, repos, token IDs, and scattered ``pos_s``."""
    h = hashlib.sha256()
    for ex in examples:
        h.update(f"{ex.traj_id}|{ex.instance_id}|{ex.repo}|{ex.seq_len}|{ex.n_assistant_tokens}|".encode("utf-8"))
        h.update(np.asarray(ex.full_ids, dtype=np.int64).tobytes())
        h.update(np.asarray(ex.pos_s, dtype=np.int64).tobytes())
    return h.hexdigest()


# ======================================================================================
# Synthetic Multi-Turn Agent Trajectory Fixture (CPU Tests & --tiny-debug)
# ======================================================================================

_SYNTH_BUG_PATTERNS: tuple[dict[str, str], ...] = (
    {
        "mod": "pricing.py",
        "fn": "apply_discount",
        "buggy_line": "    return price * rate",
        "fixed_line": "    return price * (1.0 - rate)",
        "issue": "apply_discount returns the discount amount instead of the discounted price.",
        "test_fail": "AssertionError: assert apply_discount(100.0, 0.2) == 80.0 (got 20.0)",
    },
    {
        "mod": "cache.py",
        "fn": "is_expired",
        "buggy_line": "    return (now - created_at) < ttl",
        "fixed_line": "    return (now - created_at) >= ttl",
        "issue": "is_expired has inverted inequality and expires fresh cache entries.",
        "test_fail": "AssertionError: assert is_expired(100, 105, 60) is False (got True)",
    },
    {
        "mod": "pagination.py",
        "fn": "page_slice",
        "buggy_line": "    start = page * page_size",
        "fixed_line": "    start = (page - 1) * page_size",
        "issue": "page_slice treats 1-indexed page numbers as 0-indexed, skipping the first page.",
        "test_fail": "AssertionError: assert page_slice([1, 2, 3, 4], 1, 2) == [1, 2] (got [3, 4])",
    },
    {
        "mod": "backoff.py",
        "fn": "retry_delay",
        "buggy_line": "    return min(max_delay, base * attempt)",
        "fixed_line": "    return min(max_delay, base * (2 ** attempt))",
        "issue": "retry_delay uses linear scaling instead of exponential backoff.",
        "test_fail": "AssertionError: assert retry_delay(1.0, 3, 30.0) == 8.0 (got 3.0)",
    },
)


def make_synthetic_agent_rows(
    split_tag: str,
    n_rows: int,
    *,
    seed: int = 42,
    repos: Sequence[str] = ("acme/ledgerflow", "acme/meridian", "acme/quorum"),
    obs_filler_lines: int = 8,
    schema: str = "messages_json",
) -> list[dict[str, Any]]:
    """Build realistic multi-turn coding-agent trajectory rows (~8-15% assistant, ~85-92% tool obs).

    Each trajectory has 4 assistant turns interleaved with 3 tool observations:
      1. ``search_file`` -> grep hits + distractor modules
      2. ``open_file`` -> long file dump + failing pytest traceback
      3. ``edit_file`` -> valid unified diff fixing the bug
      4. ``submit`` -> verification summary
    """
    rng = random.Random(f"cdwb-synth-agent:{split_tag}:{int(seed)}")
    rows: list[dict[str, Any]] = []
    for i in range(int(n_rows)):
        repo = repos[i % len(repos)]
        owner, rname = repo.split("/", 1)
        pat = _SYNTH_BUG_PATTERNS[i % len(_SYNTH_BUG_PATTERNS)]
        mod_path = f"src/{rname}/{pat['mod']}"
        fn_name = f"{pat['fn']}_{split_tag}_{i}"
        commit_hex = f"{rng.randrange(16**8):08x}"
        instance_id = f"{owner}__{rname}.{commit_hex}.fix_{pat['fn']}__{i:04d}"

        # Build long environment observations (distractor functions + file lines) so assistant ratio stays ~8-15%.
        distractor_grep = "\n".join(
            f"src/{rname}/helper_{j}.py:{10 + j}: def helper_{j}_{i}(v): return v + {rng.randint(1, 9)}"
            for j in range(max(4, obs_filler_lines // 2))
        )
        filler_body = "\n".join(
            f"{ln:3d} | def _util_{ln}(x): return x + {rng.randint(1, 7)}"
            for ln in range(10, 10 + obs_filler_lines)
        )
        file_view = (
            f"[File: {mod_path}]\n"
            f"  1 | def {fn_name}(price, rate):\n"
            f"  2 | {pat['buggy_line']}\n"
            f"  3 | \n"
            f"{filler_body}\n"
            f"\n[pytest output]\n"
            f"FAILED tests/test_{pat['mod']}::test_{fn_name} - {pat['test_fail']}\n"
        )
        patch = (
            f"--- a/{mod_path}\n"
            f"+++ b/{mod_path}\n"
            f"@@ -1,2 +1,2 @@\n"
            f" def {fn_name}(price, rate):\n"
            f"-{pat['buggy_line']}\n"
            f"+{pat['fixed_line']}\n"
        )

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a coding agent. Use tools search_file, open_file, edit_file, and submit "
                    "to diagnose and fix repository bugs."
                ),
            },
            {
                "role": "user",
                "content": f"Repository: {repo}\nIssue #{100 + i}: {pat['issue']}\nTarget function: {fn_name} in {mod_path}.",
            },
            {
                "role": "assistant",
                "content": f"Locate {fn_name}.\n<function=search_file>\n<parameter=query>{fn_name}</parameter>\n</function>",
            },
            {
                "role": "tool",
                "content": f"{mod_path}:1: def {fn_name}(price, rate):\n{distractor_grep}",
            },
            {
                "role": "assistant",
                "content": f"Inspect {mod_path}.\n<function=open_file>\n<parameter=path>{mod_path}</parameter>\n</function>",
            },
            {
                "role": "tool",
                "content": file_view,
            },
            {
                "role": "assistant",
                "content": f"Apply patch to {mod_path}.\n<function=edit_file>\n<parameter=path>{mod_path}</parameter>\n<parameter=diff>\n{patch}</parameter>\n</function>",
            },
            {
                "role": "tool",
                "content": f"Patch applied cleanly to {mod_path}.\n1 passed in 0.04s\n{distractor_grep[:120]}",
            },
            {
                "role": "assistant",
                "content": f"Tests pass.\n<function=submit>\n<parameter=summary>Fixed {fn_name} in {mod_path}</parameter>\n</function>",
            },
        ]

        if schema == "nebius_trajectory":
            nebius_steps = []
            for m in messages:
                r = "ai" if m["role"] == "assistant" else ("user" if m["role"] == "tool" else m["role"])
                nebius_steps.append({"role": r, "content": m["content"]})
            rows.append(
                {
                    "instance_id": instance_id,
                    "model_name": "synthetic-agent",
                    "target": True,
                    "exit_status": "submitted",
                    "trajectory": json.dumps(nebius_steps),
                }
            )
        elif schema == "messages_list":
            rows.append(
                {
                    "instance_id": instance_id,
                    "repo": repo,
                    "resolved": True,
                    "messages": messages,
                    "patch": patch,
                }
            )
        else:
            rows.append(
                {
                    "traj_id": f"traj-{split_tag}-{i}",
                    "instance_id": instance_id,
                    "resolved": True,
                    "model": "synthetic-agent",
                    "messages": json.dumps(messages),
                    "patch": patch,
                }
            )
    return rows


# ======================================================================================
# Unified Dataset Loader
# ======================================================================================


def _iter_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def load_agent_trajectories(
    dataset: str,
    tokenizer: Any,
    *,
    split: Optional[str] = None,
    num_train: int = 128,
    num_eval: int = 32,
    max_seq_len: int = 32768,
    min_seq_len: int = 4096,
    length_bucket: Optional[str] = None,
    min_assistant_turns: int = 2,
    min_assistant_frac: float = 0.02,
    max_assistant_frac: float = 0.30,
    only_resolved: bool = True,
    truncate_turns: bool = False,
    data_seed: int = 42,
    eval_seed: int = 1234,
    max_scan_rows: Optional[int] = None,
    tiny_debug: bool = False,
    obs_filler_lines: int = 8,
    load_dataset_fn: Optional[Callable[..., Any]] = None,
) -> tuple[list[AgentTrajectoryExample], list[AgentTrajectoryExample], dict[str, Any]]:
    """Load, filter, bucket, tokenize, and repo-disjoint split multi-turn coding-agent trajectories.

    When ``tiny_debug=True`` and ``load_dataset_fn is None``, generates a deterministic synthetic
    multi-turn coding-agent dataset with distinct train and eval repositories (zero network I/O).
    """
    if length_bucket is not None and length_bucket != "all":
        if length_bucket not in LENGTH_BUCKETS:
            raise ValueError(
                f"Unknown length_bucket={length_bucket!r}; expected 'all' or one of {tuple(LENGTH_BUCKETS)}"
            )
        b_lo, b_hi = LENGTH_BUCKETS[length_bucket]
        min_seq_len = max(int(min_seq_len), b_lo + 1)
        max_seq_len = min(int(max_seq_len), b_hi)

    if tiny_debug and load_dataset_fn is None:
        train_raw = make_synthetic_agent_rows(
            "train",
            max(int(num_train) * 2, 12),
            seed=int(data_seed),
            repos=("synth-train/ledgerflow", "synth-train/meridian", "synth-train/quorum"),
            obs_filler_lines=obs_filler_lines,
        )
        eval_raw = make_synthetic_agent_rows(
            "eval",
            max(int(num_eval) * 2, 8),
            seed=int(eval_seed),
            repos=("synth-eval/stratum", "synth-eval/northstar"),
            obs_filler_lines=obs_filler_lines,
        )
        train_examples, train_skips = _collect_examples(
            train_raw,
            tokenizer=tokenizer,
            limit=int(num_train),
            shuffle_seed=int(data_seed),
            max_seq_len=max_seq_len,
            min_seq_len=min_seq_len,
            min_assistant_turns=min_assistant_turns,
            min_assistant_frac=min_assistant_frac,
            max_assistant_frac=max_assistant_frac,
            only_resolved=only_resolved,
            truncate_turns=truncate_turns,
            source="synthetic-train",
        )
        eval_examples, eval_skips = _collect_examples(
            eval_raw,
            tokenizer=tokenizer,
            limit=int(num_eval),
            shuffle_seed=int(eval_seed),
            max_seq_len=max_seq_len,
            min_seq_len=min_seq_len,
            min_assistant_turns=min_assistant_turns,
            min_assistant_frac=min_assistant_frac,
            max_assistant_frac=max_assistant_frac,
            only_resolved=only_resolved,
            truncate_turns=truncate_turns,
            source="synthetic-eval",
        )
        if not train_examples:
            raise RuntimeError(f"Zero synthetic training examples prepared (skips: {train_skips})")
        if not eval_examples:
            raise RuntimeError(f"Zero synthetic eval examples prepared (skips: {eval_skips})")
        assert_zero_traj_leakage(train_examples, eval_examples)
        info = {
            "dataset": "synthetic-tiny",
            "split": "synthetic",
            "repo_disjoint_verified": True,
            "instance_disjoint_verified": True,
            "data_seed": int(data_seed),
            "eval_seed": int(eval_seed),
            "train_skips": train_skips,
            "eval_skips": eval_skips,
            "train_summary": bucket_summary(train_examples),
            "eval_summary": bucket_summary(eval_examples),
            "train_manifest_sha256": manifest_sha256(train_examples),
            "eval_manifest_sha256": manifest_sha256(eval_examples),
        }
        return train_examples, eval_examples, info

    hf_id, resolved_split, spec = resolve_dataset_spec(dataset, split)
    p = Path(dataset)
    if p.is_file() and load_dataset_fn is None:
        raw_rows: Any = _iter_jsonl(p)
    else:
        loader = load_dataset_fn
        if loader is None:
            from datasets import load_dataset as hf_load_dataset  # type: ignore[import-untyped]

            loader = hf_load_dataset
        raw_rows = loader(hf_id, split=resolved_split)

    # Scan enough rows to populate both train and eval across multiple repositories.
    pool_target = max(int(num_train) + int(num_eval) + 32, int(round(1.6 * (int(num_train) + int(num_eval)))))
    all_examples, skips = _collect_examples(
        raw_rows,
        tokenizer=tokenizer,
        limit=pool_target,
        shuffle_seed=int(eval_seed),
        max_seq_len=max_seq_len,
        min_seq_len=min_seq_len,
        min_assistant_turns=min_assistant_turns,
        min_assistant_frac=min_assistant_frac,
        max_assistant_frac=max_assistant_frac,
        only_resolved=only_resolved,
        truncate_turns=truncate_turns,
        max_scan_rows=max_scan_rows,
        source=hf_id,
    )

    train_examples, eval_examples = split_train_eval_by_repo(
        all_examples,
        num_train=int(num_train),
        num_eval=int(num_eval),
        data_seed=int(data_seed),
        eval_seed=int(eval_seed),
    )

    info = {
        "dataset": hf_id,
        "dataset_alias": spec.alias if spec is not None else None,
        "split": resolved_split,
        "gated": spec.gated if spec is not None else None,
        "repo_disjoint_verified": True,
        "instance_disjoint_verified": True,
        "data_seed": int(data_seed),
        "eval_seed": int(eval_seed),
        "skips": skips,
        "pool_loaded": len(all_examples),
        "train_summary": bucket_summary(train_examples),
        "eval_summary": bucket_summary(eval_examples),
        "train_manifest_sha256": manifest_sha256(train_examples),
        "eval_manifest_sha256": manifest_sha256(eval_examples),
    }
    return train_examples, eval_examples, info


def _collect_examples(
    raw_rows: Any,
    *,
    tokenizer: Any,
    limit: int,
    shuffle_seed: int,
    max_seq_len: int,
    min_seq_len: int,
    min_assistant_turns: int,
    min_assistant_frac: float,
    max_assistant_frac: float,
    only_resolved: bool,
    truncate_turns: bool,
    max_scan_rows: Optional[int] = None,
    source: str = "",
) -> tuple[list[AgentTrajectoryExample], dict[str, int]]:
    n_rows = len(raw_rows)
    indices = list(range(n_rows))
    random.Random(int(shuffle_seed)).shuffle(indices)
    if max_scan_rows is not None and max_scan_rows > 0:
        indices = indices[: int(max_scan_rows)]

    kept: list[AgentTrajectoryExample] = []
    skips: dict[str, int] = {}
    seen_traj_ids: set[str] = set()
    for idx in indices:
        row = raw_rows[idx]
        if not isinstance(row, dict):
            row = dict(row)
        raw_traj, norm_reason = normalize_trajectory_row(row, row_index=idx, source=source)
        if raw_traj is None:
            skips[norm_reason] = skips.get(norm_reason, 0) + 1
            continue
        if only_resolved and raw_traj.resolved is False:
            skips["unresolved"] = skips.get("unresolved", 0) + 1
            continue
        if raw_traj.traj_id in seen_traj_ids:
            skips["duplicate_traj_id"] = skips.get("duplicate_traj_id", 0) + 1
            continue

        ex, fmt_reason = format_trajectory_example(
            raw_traj,
            tokenizer,
            max_seq_len=max_seq_len,
            min_seq_len=min_seq_len,
            min_assistant_turns=min_assistant_turns,
            min_assistant_frac=min_assistant_frac,
            max_assistant_frac=max_assistant_frac,
            truncate_turns=truncate_turns,
        )
        if ex is None:
            skips[fmt_reason] = skips.get(fmt_reason, 0) + 1
            continue
        seen_traj_ids.add(raw_traj.traj_id)
        kept.append(ex)
        if len(kept) >= int(limit):
            break
    return kept, skips


# ======================================================================================
# Verifiable Docker-Free Code-Execution Eval Tasks (for scripts/eval_agent_traj.py)
# ======================================================================================


@dataclass(frozen=True)
class VerifiableCodeExecTask:
    """Self-contained multi-turn debugging task with executable Python test verification (no Docker)."""

    task_id: str
    repo: str
    file_path: str
    buggy_source: str
    gold_fixed_source: str
    gold_diff: str
    test_code: str
    messages_before_edit: tuple[ChatTurn, ...]


def make_verifiable_code_exec_tasks() -> list[VerifiableCodeExecTask]:
    """Return a deterministic suite of 6 self-contained Python debugging tasks (zero Docker)."""
    specs = [
        (
            "exec-01-discount",
            "verif-eval/shopcore",
            "src/shopcore/pricing.py",
            "def discounted_price(price: float, rate: float) -> float:\n"
            "    if rate < 0 or rate > 1:\n"
            "        raise ValueError('rate out of range')\n"
            "    return round(price * rate, 2)\n",
            "def discounted_price(price: float, rate: float) -> float:\n"
            "    if rate < 0 or rate > 1:\n"
            "        raise ValueError('rate out of range')\n"
            "    return round(price * (1.0 - rate), 2)\n",
            "--- a/src/shopcore/pricing.py\n"
            "+++ b/src/shopcore/pricing.py\n"
            "@@ -1,4 +1,4 @@\n"
            " def discounted_price(price: float, rate: float) -> float:\n"
            "     if rate < 0 or rate > 1:\n"
            "         raise ValueError('rate out of range')\n"
            "-    return round(price * rate, 2)\n"
            "+    return round(price * (1.0 - rate), 2)\n",
            "assert discounted_price(100.0, 0.2) == 80.0\n"
            "assert discounted_price(50.0, 0.0) == 50.0\n"
            "assert discounted_price(200.0, 0.15) == 170.0\n",
            "discounted_price(100.0, 0.2) returns 20.0 instead of 80.0.",
        ),
        (
            "exec-02-ttl",
            "verif-eval/kvstore",
            "src/kvstore/ttl.py",
            "def is_expired(created_ts: float, now_ts: float, ttl_sec: float) -> bool:\n"
            "    return (now_ts - created_ts) < ttl_sec\n",
            "def is_expired(created_ts: float, now_ts: float, ttl_sec: float) -> bool:\n"
            "    return (now_ts - created_ts) >= ttl_sec\n",
            "--- a/src/kvstore/ttl.py\n"
            "+++ b/src/kvstore/ttl.py\n"
            "@@ -1,2 +1,2 @@\n"
            " def is_expired(created_ts: float, now_ts: float, ttl_sec: float) -> bool:\n"
            "-    return (now_ts - created_ts) < ttl_sec\n"
            "+    return (now_ts - created_ts) >= ttl_sec\n",
            "assert is_expired(10.0, 15.0, 30.0) is False\n"
            "assert is_expired(10.0, 40.0, 30.0) is True\n"
            "assert is_expired(10.0, 45.0, 30.0) is True\n",
            "is_expired returns True for unexpired entries and False for expired entries.",
        ),
        (
            "exec-03-paginate",
            "verif-eval/webapi",
            "src/webapi/paginate.py",
            "def paginate(items: list, page: int, per_page: int) -> list:\n"
            "    if page < 1 or per_page < 1:\n"
            "        raise ValueError('invalid paging')\n"
            "    start = page * per_page\n"
            "    return items[start : start + per_page]\n",
            "def paginate(items: list, page: int, per_page: int) -> list:\n"
            "    if page < 1 or per_page < 1:\n"
            "        raise ValueError('invalid paging')\n"
            "    start = (page - 1) * per_page\n"
            "    return items[start : start + per_page]\n",
            "--- a/src/webapi/paginate.py\n"
            "+++ b/src/webapi/paginate.py\n"
            "@@ -1,5 +1,5 @@\n"
            " def paginate(items: list, page: int, per_page: int) -> list:\n"
            "     if page < 1 or per_page < 1:\n"
            "         raise ValueError('invalid paging')\n"
            "-    start = page * per_page\n"
            "+    start = (page - 1) * per_page\n"
            "     return items[start : start + per_page]\n",
            "assert paginate([10, 20, 30, 40, 50], 1, 2) == [10, 20]\n"
            "assert paginate([10, 20, 30, 40, 50], 2, 2) == [30, 40]\n"
            "assert paginate([10, 20, 30, 40, 50], 3, 2) == [50]\n",
            "paginate(items, page=1, per_page=2) skips the first page.",
        ),
        (
            "exec-04-backoff",
            "verif-eval/netclient",
            "src/netclient/retry.py",
            "def compute_backoff(base: float, attempt: int, cap: float) -> float:\n"
            "    return min(cap, base * attempt)\n",
            "def compute_backoff(base: float, attempt: int, cap: float) -> float:\n"
            "    return min(cap, base * (2 ** attempt))\n",
            "--- a/src/netclient/retry.py\n"
            "+++ b/src/netclient/retry.py\n"
            "@@ -1,2 +1,2 @@\n"
            " def compute_backoff(base: float, attempt: int, cap: float) -> float:\n"
            "-    return min(cap, base * attempt)\n"
            "+    return min(cap, base * (2 ** attempt))\n",
            "assert compute_backoff(1.0, 0, 10.0) == 1.0\n"
            "assert compute_backoff(1.0, 3, 10.0) == 8.0\n"
            "assert compute_backoff(1.0, 5, 10.0) == 10.0\n",
            "compute_backoff grows linearly instead of exponentially (base * 2**attempt).",
        ),
        (
            "exec-05-merge-intervals",
            "verif-eval/sched",
            "src/sched/intervals.py",
            "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
            "    if not intervals:\n"
            "        return []\n"
            "    ordered = sorted(intervals)\n"
            "    out = [ordered[0]]\n"
            "    for s, e in ordered[1:]:\n"
            "        ps, pe = out[-1]\n"
            "        if s < pe:\n"
            "            out[-1] = (ps, max(pe, e))\n"
            "        else:\n"
            "            out.append((s, e))\n"
            "    return out\n",
            "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
            "    if not intervals:\n"
            "        return []\n"
            "    ordered = sorted(intervals)\n"
            "    out = [ordered[0]]\n"
            "    for s, e in ordered[1:]:\n"
            "        ps, pe = out[-1]\n"
            "        if s <= pe:\n"
            "            out[-1] = (ps, max(pe, e))\n"
            "        else:\n"
            "            out.append((s, e))\n"
            "    return out\n",
            "--- a/src/sched/intervals.py\n"
            "+++ b/src/sched/intervals.py\n"
            "@@ -6,6 +6,6 @@\n"
            "     for s, e in ordered[1:]:\n"
            "         ps, pe = out[-1]\n"
            "-        if s < pe:\n"
            "+        if s <= pe:\n"
            "             out[-1] = (ps, max(pe, e))\n"
            "         else:\n"
            "             out.append((s, e))\n",
            "assert merge_intervals([(1, 3), (3, 5)]) == [(1, 5)]\n"
            "assert merge_intervals([(1, 2), (4, 6)]) == [(1, 2), (4, 6)]\n",
            "merge_intervals fails to merge touching intervals where start == prev_end.",
        ),
        (
            "exec-06-slugify",
            "verif-eval/cms",
            "src/cms/slug.py",
            "import re\n\n"
            "def slugify(text: str) -> str:\n"
            "    cleaned = re.sub(r'[^a-z0-9]+', '-', text.strip())\n"
            "    return cleaned.strip('-')\n",
            "import re\n\n"
            "def slugify(text: str) -> str:\n"
            "    cleaned = re.sub(r'[^a-z0-9]+', '-', text.strip().lower())\n"
            "    return cleaned.strip('-')\n",
            "--- a/src/cms/slug.py\n"
            "+++ b/src/cms/slug.py\n"
            "@@ -1,5 +1,5 @@\n"
            " import re\n"
            " \n"
            " def slugify(text: str) -> str:\n"
            "-    cleaned = re.sub(r'[^a-z0-9]+', '-', text.strip())\n"
            "+    cleaned = re.sub(r'[^a-z0-9]+', '-', text.strip().lower())\n"
            "     return cleaned.strip('-')\n",
            "assert slugify('Hello World!') == 'hello-world'\n"
            "assert slugify('  API v2  ') == 'api-v2'\n",
            "slugify drops uppercase characters instead of lowercasing them first.",
        ),
    ]
    tasks: list[VerifiableCodeExecTask] = []
    for tid, repo, fpath, buggy, fixed, diff, test_code, issue in specs:
        msgs = (
            ChatTurn(
                "system",
                "You are a coding agent. Respond with a unified diff inside <function=edit_file> to fix the bug.",
            ),
            ChatTurn("user", f"Repository: {repo}\nBug: {issue}\nFile: {fpath}"),
            ChatTurn("assistant", f"Inspect {fpath}.\n<function=open_file>\n<parameter=path>{fpath}</parameter>\n</function>"),
            ChatTurn("tool", f"[File: {fpath}]\n{buggy}\n[Failing tests]\n{test_code}"),
        )
        tasks.append(
            VerifiableCodeExecTask(
                task_id=tid,
                repo=repo,
                file_path=fpath,
                buggy_source=buggy,
                gold_fixed_source=fixed,
                gold_diff=diff,
                test_code=test_code,
                messages_before_edit=msgs,
            )
        )
    return tasks
