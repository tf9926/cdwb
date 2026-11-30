#!/usr/bin/env python3
"""Downstream Generation, Structural Action, Diff/AST & Docker-Free Execution Eval for Agent Trajectories.

Evaluates trained Full-FT or LoRA checkpoints (from ``scripts/train_agent_traj.py``) on held-out
repo-disjoint coding-agent trajectories beyond held-out NLL:

  1. Held-out multi-turn assistant NLL / PPL / Top-1 token accuracy (overall, tool turns, edit turns).
  2. Greedy next-action / tool-call exact & structural match (XML ``<function=...>``, JSON
     ``<tool_call>``, and bash/SWE-agent command parsing):
       - ``structural_valid_rate``
       - ``tool_name_exact_match``
       - ``tool_args_key_f1``
       - ``action_exact_match``
  3. File-localization Recall@1 and Recall@3 against gold edited/target repository paths.
  4. Unified-diff syntax validity, in-memory patch application rate, and Python ``ast.parse`` validity.
  5. Verifiable Docker-free Python code-execution micro-suite (isolated subprocess with timeout).
  6. Optional paired arm comparison using ``cdwb.gate_stats.paired_diff_ci``.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn

from cdwb.gate_stats import mean_ci, paired_diff_ci
from cdwb.longrange_bench import WordStubTokenizer
from cdwb.lora import DEFAULT_LORA_TARGETS, attach_lora
from cdwb.traj_data import (
    AgentTrajectoryExample,
    ChatTurn,
    LENGTH_BUCKETS,
    VerifiableCodeExecTask,
    _turn_delimiters,
    detect_chat_style,
    load_agent_trajectories,
    make_verifiable_code_exec_tasks,
)
from scripts.train_agent_traj import (
    _write_json_atomic,
    build_tiny_model,
    evaluate_trajectories_nll,
)

SCHEMA_VERSION = 1


# ======================================================================================
# Action / Tool-Call Parsing, File Localization, Unified-Diff & AST Validators
# ======================================================================================

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_XML_FN_RE = re.compile(r"<function=([A-Za-z0-9_.-]+)>(.*?)</function>", re.DOTALL)
_XML_PARAM_RE = re.compile(r"<parameter=([A-Za-z0-9_.-]+)>(.*?)</parameter>", re.DOTALL)
_XML_PATH_PARAM_RE = re.compile(r"<parameter=(?:path|file_path|filename)>(.*?)</parameter>", re.DOTALL | re.IGNORECASE)
_JSON_TC_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_FENCE_BASH_RE = re.compile(r"```(?:bash|sh|shell)\s*\n(.*?)```", re.DOTALL)
_FENCE_PY_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL)
_FILE_PATH_RE = re.compile(
    r"(?:^|[\s`'\"(=:<>/])(?:(?:a|b|testbed|repo|workspace)/)?((?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.(?:py|js|ts|tsx|go|rs|java|cpp|cc|c|h|hpp|md|yml|yaml|toml|json|ini|cfg|sh))"
)
_HUNK_HDR_RE = re.compile(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@")
_REPO_PREFIX_RE = re.compile(r"^(?:/?(?:testbed|repo|workspace)/|(?:a|b)/|\./|/)")
_SWE_CMD_NAMES = {
    "open",
    "open_file",
    "goto",
    "scroll_up",
    "scroll_down",
    "edit",
    "edit_file",
    "str_replace_editor",
    "create",
    "search_file",
    "search_dir",
    "find_file",
    "grep",
    "pytest",
    "python",
    "submit",
    "bash",
}


def strip_thinking_blocks(text: str) -> str:
    """Remove Qwen3/DeepSeek ``<think>...</think>`` reasoning blocks before parsing actions/code."""
    s = str(text or "")
    s = _THINK_BLOCK_RE.sub("", s)
    if "</think>" in s:
        s = s.rsplit("</think>", 1)[1]
    elif "<think>" in s:
        before, _ = s.split("<think>", 1)
        if before.strip():
            s = before
    return s.strip()


def _normalize_repo_path(path: str) -> str:
    p = str(path or "").strip().strip("'\"`")
    prev = None
    while p != prev:
        prev = p
        p = _REPO_PREFIX_RE.sub("", p)
    return p.strip()


@dataclass(frozen=True)
class ParsedAction:
    """Structured representation of an agent tool call / command."""

    valid: bool
    fmt: str  # "xml" | "json" | "bash" | "command" | "none"
    name: str
    args: dict[str, str]
    raw_action: str


def parse_agent_action(text: str) -> ParsedAction:
    """Deterministically parse XML, JSON ``<tool_call>``, bash fence, or bare SWE-agent command."""
    s = strip_thinking_blocks(text)

    # 1. XML SWE-smith / SWE-agent format: <function=name><parameter=k>v</parameter></function>
    m_xml = _XML_FN_RE.search(s)
    if m_xml:
        name = m_xml.group(1).strip().lower()
        body = m_xml.group(2)
        args = {pm.group(1).strip(): pm.group(2).strip() for pm in _XML_PARAM_RE.finditer(body)}
        return ParsedAction(valid=True, fmt="xml", name=name, args=args, raw_action=m_xml.group(0).strip())

    # 2. JSON <tool_call>{...}</tool_call>
    m_json = _JSON_TC_RE.search(s)
    if m_json:
        try:
            obj = json.loads(m_json.group(1))
            if isinstance(obj, dict) and obj.get("name"):
                name = str(obj["name"]).strip().lower()
                raw_args = obj.get("arguments", obj.get("input", {}))
                if isinstance(raw_args, str):
                    try:
                        raw_args = json.loads(raw_args)
                    except Exception:
                        raw_args = {"raw": raw_args}
                args = (
                    {str(k): str(v).strip() for k, v in raw_args.items()}
                    if isinstance(raw_args, dict)
                    else {"raw": str(raw_args)}
                )
                return ParsedAction(valid=True, fmt="json", name=name, args=args, raw_action=m_json.group(0).strip())
        except Exception:
            pass

    # 3. Fenced bash/sh command block
    m_bash = _FENCE_BASH_RE.search(s)
    if m_bash:
        cmd_block = m_bash.group(1).strip()
        if cmd_block:
            first_line = cmd_block.splitlines()[0].strip()
            toks = first_line.split()
            cmd = toks[0].lower() if toks else ""
            if cmd:
                args = {"command": cmd_block}
                if len(toks) > 1:
                    args["target"] = toks[1]
                return ParsedAction(valid=True, fmt="bash", name=cmd, args=args, raw_action=cmd_block)

    # 4. Bare SWE-agent command line
    for raw_line in s.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        toks = line.split()
        if toks and toks[0].lower() in _SWE_CMD_NAMES:
            args = {"rest": " ".join(toks[1:]).strip()} if len(toks) > 1 else {}
            return ParsedAction(valid=True, fmt="command", name=toks[0].lower(), args=args, raw_action=line)

    return ParsedAction(valid=False, fmt="none", name="", args={}, raw_action="")


def score_action_match(pred_text: str, gold_text: str) -> dict[str, Any]:
    """Compare predicted assistant action against gold assistant action."""
    pred = parse_agent_action(pred_text)
    gold = parse_agent_action(gold_text)

    name_match = bool(pred.valid and gold.valid and pred.name == gold.name)
    pred_keys = set(pred.args.keys())
    gold_keys = set(gold.args.keys())
    if not gold_keys and not pred_keys:
        key_f1 = 1.0 if name_match else 0.0
    elif not gold_keys or not pred_keys:
        key_f1 = 0.0
    else:
        inter = len(pred_keys & gold_keys)
        prec = inter / float(len(pred_keys))
        rec = inter / float(len(gold_keys))
        key_f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    def _norm_args(d: dict[str, str]) -> dict[str, str]:
        return {k.strip().lower(): " ".join(v.split()) for k, v in d.items()}

    exact_match = bool(name_match and _norm_args(pred.args) == _norm_args(gold.args))
    return {
        "pred_valid": pred.valid,
        "gold_valid": gold.valid,
        "pred_name": pred.name,
        "gold_name": gold.name,
        "tool_name_exact_match": name_match,
        "tool_args_key_f1": float(key_f1),
        "action_exact_match": exact_match,
    }


def extract_file_paths(text: str) -> list[str]:
    """Extract ordered unique repository file paths from XML parameters, JSON tool calls, bash, or diffs."""
    s = strip_thinking_blocks(text)
    seen: set[str] = set()
    ordered: list[str] = []

    def _add(raw_path: str) -> None:
        p = _normalize_repo_path(raw_path)
        if p and p not in seen:
            seen.add(p)
            ordered.append(p)

    # 1. Explicit XML <parameter=path> / <parameter=file_path> / <parameter=filename> (highest priority)
    for m_p in _XML_PATH_PARAM_RE.finditer(s):
        cand = m_p.group(1).strip()
        if cand and ("\n" not in cand) and ("." in Path(cand).name or "/" in cand):
            _add(cand)

    # 2. Explicit JSON tool-call path fields
    for m_j in _JSON_TC_RE.finditer(s):
        try:
            obj = json.loads(m_j.group(1))
            args = obj.get("arguments", obj.get("input", {})) if isinstance(obj, dict) else {}
            if isinstance(args, str):
                args = json.loads(args)
            if isinstance(args, dict):
                for key in ("path", "file_path", "filename"):
                    val = args.get(key)
                    if isinstance(val, str) and val.strip():
                        _add(val)
        except Exception:
            pass

    # 3. General path mentions in bash commands, unified diffs, or prose (handling /testbed/, a/, b/)
    for m in _FILE_PATH_RE.finditer(s):
        _add(m.group(1))
    return ordered


def file_localization_recall_at_k(pred_paths: Sequence[str], gold_paths: Sequence[str], k: int) -> float:
    """Recall@k of predicted file paths (matching exact path or basename suffix) vs gold paths."""
    if not gold_paths:
        return 0.0
    top_k = [_normalize_repo_path(p) for p in pred_paths[: int(k)]]
    hits = 0
    for g in gold_paths:
        g_norm = _normalize_repo_path(g)
        if any(p == g_norm or p.endswith("/" + g_norm) or g_norm.endswith("/" + p) for p in top_k):
            hits += 1
    return float(hits) / float(len(gold_paths))


def is_edit_action(text: str) -> bool:
    """Return True if an assistant turn performs a code edit (unified diff, str_replace_editor, edit_file, etc.)."""
    s = strip_thinking_blocks(text)
    if extract_unified_diff(s):
        return True
    act = parse_agent_action(s)
    if act.valid:
        if act.name in ("edit", "edit_file", "create", "apply_patch"):
            return True
        if act.name == "str_replace_editor":
            cmd = act.args.get("command", "").strip().lower()
            if cmd in ("str_replace", "create", "insert", "") and any(
                k in act.args for k in ("new_str", "file_text", "old_str")
            ):
                return True
        if any(k in act.args for k in ("new_str", "file_text", "diff", "patch")):
            return True
    return bool(re.search(r"<parameter=(?:new_str|file_text|diff|patch)>", s, re.IGNORECASE))


def extract_xml_edit_params(text: str) -> dict[str, str]:
    """Extract XML ``str_replace_editor`` / ``edit_file`` parameters (even if closing ``</function>`` was clipped)."""
    s = strip_thinking_blocks(text)
    return {pm.group(1).strip().lower(): pm.group(2) for pm in _XML_PARAM_RE.finditer(s)}


def check_python_snippet_ast_valid(source: str) -> bool:
    """Return True iff ``source`` (or its dedented form) is non-empty syntactically valid Python."""
    raw = str(source or "")
    if not raw.strip():
        return False
    for cand in (raw, textwrap.dedent(raw)):
        s = cand.strip()
        if not s:
            continue
        try:
            ast.parse(s)
            return True
        except SyntaxError:
            pass
    # Handle valid indented method/branch fragments (e.g., `return ...` or `self.x = ...` inside a def)
    dedented = textwrap.dedent(raw).strip("\r\n")
    if dedented.strip():
        wrapped = "def _cdwb_ast_wrap():\n" + textwrap.indent(dedented, "    ") + "\n"
        try:
            ast.parse(wrapped)
            return True
        except SyntaxError:
            pass
    return False


def apply_str_replace_in_memory(original_source: str, old_str: str, new_str: str) -> tuple[bool, str]:
    """Apply a ``str_replace_editor`` ``old_str -> new_str`` substitution in memory."""
    old_clean = old_str.strip("\r\n")
    new_clean = new_str.strip("\r\n")
    if not old_clean:
        return False, original_source
    if old_str in original_source:
        return True, original_source.replace(old_str, new_str, 1)
    if old_clean in original_source:
        return True, original_source.replace(old_clean, new_clean, 1)
    return False, original_source


def extract_code_or_diff(
    pred_text: str,
    original_source: Optional[str] = None,
) -> dict[str, Any]:
    """Extract unified diff, XML ``str_replace_editor`` (``new_str``/``file_text``), or Python code block and validate AST."""
    clean = strip_thinking_blocks(pred_text)

    # 1. Unified diff
    pred_diff = extract_unified_diff(clean)
    diff_valid, _ = validate_unified_diff(pred_diff)
    if diff_valid:
        patch_applied = False
        patched_src = ""
        ast_valid = False
        if original_source is not None:
            patch_applied, patched_src = apply_unified_diff_in_memory(original_source, pred_diff)
            if patch_applied:
                ast_valid = check_python_ast_valid(patched_src)
        else:
            # Validate added Python lines when original source isn't in observations
            added_lines = [
                ln[1:]
                for ln in pred_diff.splitlines()
                if ln.startswith("+") and not ln.startswith("+++")
            ]
            if added_lines:
                ast_valid = check_python_snippet_ast_valid("\n".join(added_lines))
        return {
            "kind": "diff",
            "diff_syntax_valid": True,
            "patch_applied": patch_applied,
            "patched_source": patched_src,
            "ast_valid": ast_valid,
        }

    # 2. XML str_replace_editor (`file_text` or `old_str`/`new_str`)
    xml_params = extract_xml_edit_params(clean)
    if "file_text" in xml_params and xml_params["file_text"].strip():
        src = xml_params["file_text"].strip("\r\n") + "\n"
        return {
            "kind": "file_text",
            "diff_syntax_valid": False,
            "patch_applied": True,
            "patched_source": src,
            "ast_valid": check_python_snippet_ast_valid(src),
        }
    if "new_str" in xml_params and xml_params["new_str"].strip():
        new_str = xml_params["new_str"]
        old_str = xml_params.get("old_str", "")
        if original_source is not None and old_str.strip():
            applied, patched = apply_str_replace_in_memory(original_source, old_str, new_str)
            if applied:
                return {
                    "kind": "str_replace",
                    "diff_syntax_valid": False,
                    "patch_applied": True,
                    "patched_source": patched,
                    "ast_valid": check_python_ast_valid(patched),
                }
        return {
            "kind": "new_str",
            "diff_syntax_valid": False,
            "patch_applied": False,
            "patched_source": new_str,
            "ast_valid": check_python_snippet_ast_valid(new_str),
        }

    # 3. Fenced Python block
    m_py = _FENCE_PY_RE.search(clean)
    if m_py and m_py.group(1).strip():
        src = m_py.group(1).strip("\r\n") + "\n"
        return {
            "kind": "python_fence",
            "diff_syntax_valid": False,
            "patch_applied": check_python_ast_valid(src),
            "patched_source": src,
            "ast_valid": check_python_snippet_ast_valid(src),
        }

    return {
        "kind": "none",
        "diff_syntax_valid": False,
        "patch_applied": False,
        "patched_source": "",
        "ast_valid": False,
    }


def extract_unified_diff(text: str) -> str:
    """Extract the unified diff substring from an assistant turn (XML parameter, fence, or raw)."""
    s = str(text or "")
    # Prefer explicit <parameter=diff>...</parameter>
    m_param = re.search(r"<parameter=(?:diff|patch)>(.*?)</parameter>", s, re.DOTALL)
    if m_param:
        cand = m_param.group(1).strip()
        if "@@" in cand or "--- " in cand:
            return cand

    # Check fenced diff block
    m_fence = re.search(r"```(?:diff|patch)\s*\n(.*?)```", s, re.DOTALL)
    if m_fence:
        return m_fence.group(1).strip()

    # Fall back to scanning from first `diff --git` or `--- a/` or `@@`
    lines = s.splitlines()
    start_idx = None
    for idx, ln in enumerate(lines):
        if ln.startswith("diff --git ") or ln.startswith("--- ") or _HUNK_HDR_RE.match(ln):
            start_idx = idx
            break
    if start_idx is None:
        return ""
    out: list[str] = []
    for ln in lines[start_idx:]:
        if ln.startswith("</parameter>") or ln.startswith("</function>") or ln.startswith("```"):
            break
        out.append(ln)
    return "\n".join(out).strip()


def validate_unified_diff(diff_text: str) -> tuple[bool, list[dict[str, Any]]]:
    """Validate unified-diff syntax and hunk line counts. Returns ``(is_valid, parsed_hunks)``."""
    s = str(diff_text or "").strip()
    if not s:
        return False, []
    lines = s.splitlines()
    hunks: list[dict[str, Any]] = []
    i = 0
    while i < len(lines):
        m = _HUNK_HDR_RE.match(lines[i])
        if not m:
            i += 1
            continue
        old_start = int(m.group(1))
        old_count = int(m.group(2)) if m.group(2) is not None else 1
        new_start = int(m.group(3))
        new_count = int(m.group(4)) if m.group(4) is not None else 1
        i += 1
        hunk_lines: list[str] = []
        seen_old = 0
        seen_new = 0
        while i < len(lines):
            ln = lines[i]
            if _HUNK_HDR_RE.match(ln) or ln.startswith("diff --git ") or ln.startswith("--- "):
                break
            if ln.startswith("\\ No newline"):
                i += 1
                continue
            if ln.startswith("+") and not ln.startswith("+++"):
                seen_new += 1
                hunk_lines.append(ln)
            elif ln.startswith("-") and not ln.startswith("---"):
                seen_old += 1
                hunk_lines.append(ln)
            elif ln.startswith(" ") or ln == "":
                seen_old += 1
                seen_new += 1
                hunk_lines.append(" " + ln if ln == "" else ln)
            else:
                # Non-diff trailing prose stops the hunk
                break
            i += 1
        if not hunk_lines or seen_old != old_count or seen_new != new_count:
            return False, []
        hunks.append(
            {
                "old_start": old_start,
                "old_count": old_count,
                "new_start": new_start,
                "new_count": new_count,
                "lines": hunk_lines,
            }
        )
    if not hunks:
        return False, []
    return True, hunks


def apply_unified_diff_in_memory(original_source: str, diff_text: str) -> tuple[bool, str]:
    """Apply a validated unified diff to ``original_source`` in memory without shelling out."""
    ok, hunks = validate_unified_diff(diff_text)
    if not ok:
        return False, original_source

    src_lines = original_source.splitlines()
    # Apply hunks from bottom to top or track cumulative offset
    offset = 0
    for h in hunks:
        expected_old = [ln[1:] for ln in h["lines"] if ln.startswith(" ") or ln.startswith("-")]
        replacement = [ln[1:] for ln in h["lines"] if ln.startswith(" ") or ln.startswith("+")]
        pos = max(0, h["old_start"] - 1 + offset)
        n_old = len(expected_old)

        matched_pos: Optional[int] = None
        if pos + n_old <= len(src_lines) and src_lines[pos : pos + n_old] == expected_old:
            matched_pos = pos
        else:
            # Fuzzy search for exact expected_old block anywhere in source
            for cand in range(0, max(0, len(src_lines) - n_old) + 1):
                if src_lines[cand : cand + n_old] == expected_old:
                    matched_pos = cand
                    break
        if matched_pos is None:
            return False, original_source
        src_lines = src_lines[:matched_pos] + replacement + src_lines[matched_pos + n_old :]
        offset += len(replacement) - n_old

    return True, "\n".join(src_lines) + ("\n" if original_source.endswith("\n") else "")


def check_python_ast_valid(source: str) -> bool:
    """Return True iff ``source`` is non-empty syntactically valid Python."""
    s = str(source or "").strip()
    if not s:
        return False
    try:
        ast.parse(s)
        return True
    except SyntaxError:
        return False


def _extract_file_source_from_observations(messages: Sequence[ChatTurn], target_path: str) -> Optional[str]:
    """Extract raw Python source for ``target_path`` from prior tool/user observations (strips line prefixes)."""
    norm_target = _normalize_repo_path(target_path)
    markers = (f"[File: {target_path}]", f"[File: {norm_target}]", f"on /testbed/{norm_target}:", f"on {norm_target}:")
    for turn in reversed(messages):
        if turn.role not in ("tool", "user"):
            continue
        matched_marker = next((m for m in markers if m in turn.content), None)
        if matched_marker is not None:
            after = turn.content.split(matched_marker, 1)[1].lstrip("\r\n")
            code_lines: list[str] = []
            for ln in after.splitlines():
                if ln.startswith("[pytest") or ln.startswith("[Failing") or ln.startswith("[File:"):
                    break
                m_pipe = re.match(r"^\s*\d+\s*\|\s?(.*)$", ln)
                m_tab = re.match(r"^\s*\d+\t(.*)$", ln)
                if m_pipe:
                    code_lines.append(m_pipe.group(1))
                elif m_tab:
                    code_lines.append(m_tab.group(1))
                else:
                    code_lines.append(ln)
            if code_lines:
                return "\n".join(code_lines).rstrip() + "\n"
    return None


# ======================================================================================
# Greedy Deterministic Generation
# ======================================================================================


def _format_prefix_for_generation(messages: Sequence[ChatTurn], style: str) -> str:
    chunks: list[str] = []
    for turn in messages:
        pre, suf = _turn_delimiters(turn.role, style)
        chunks.append(f"{pre}{turn.content}{suf}")
    asst_pre, _ = _turn_delimiters("assistant", style)
    chunks.append(asst_pre)
    return "".join(chunks)


def _format_code_exec_prompt(messages: Sequence[ChatTurn], tokenizer: Any, style: str) -> str:
    """Format code-execution eval prompt with thinking disabled for Qwen3-family models."""
    if not isinstance(tokenizer, WordStubTokenizer) and hasattr(tokenizer, "apply_chat_template"):
        chat_msgs = [
            {"role": ("user" if m.role == "tool" else m.role), "content": m.content}
            for m in messages
        ]
        try:
            rendered = tokenizer.apply_chat_template(
                chat_msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if isinstance(rendered, str) and rendered:
                return rendered
        except TypeError:
            pass
        except Exception:
            pass

    prompt = _format_prefix_for_generation(messages, style)
    if style == "chatml" and not isinstance(tokenizer, WordStubTokenizer):
        vocab: dict[str, int] = {}
        if hasattr(tokenizer, "get_vocab"):
            try:
                vocab = tokenizer.get_vocab() or {}
            except Exception:
                vocab = {}
        if "<think>" in vocab and "</think>" in vocab and not prompt.endswith("</think>\n"):
            prompt = prompt + "<think>\n\n</think>\n"
    return prompt


@torch.no_grad()
def greedy_generate_turn(
    model: nn.Module,
    tokenizer: Any,
    prompt_text: str,
    *,
    device: torch.device,
    max_new_tokens: int = 128,
    max_prompt_tokens: int = 32000,
    style: str = "chatml",
) -> str:
    """Deterministic greedy generation truncated cleanly at the assistant end-of-turn marker."""
    was_training = model.training
    model.eval()
    prompt_ids = [int(x) for x in tokenizer.encode(prompt_text, add_special_tokens=False)]
    if len(prompt_ids) > int(max_prompt_tokens):
        prompt_ids = prompt_ids[-int(max_prompt_tokens) :]
    if not prompt_ids:
        return ""
    if isinstance(tokenizer, WordStubTokenizer):
        emb_vocab = int(model.get_input_embeddings().weight.shape[0])
        prompt_ids = [t if t < emb_vocab else 0 for t in prompt_ids]

    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    stop_marker = "<|eot_id|>" if style == "llama3" else "<|im_end|>"
    raw_eos = getattr(tokenizer, "eos_token_id", None)
    eos_arg: Optional[Any] = None
    first_eos: Optional[int] = None
    if isinstance(raw_eos, (list, tuple)):
        eos_list = [int(x) for x in raw_eos if x is not None]
        if eos_list:
            eos_arg = eos_list
            first_eos = eos_list[0]
    elif raw_eos is not None:
        eos_arg = int(raw_eos)
        first_eos = int(raw_eos)

    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = first_eos if first_eos is not None else 0

    try:
        gen_kwargs: dict[str, Any] = dict(
            max_new_tokens=int(max_new_tokens),
            do_sample=False,
            use_cache=True,
            pad_token_id=int(pad_id),
        )
        if eos_arg is not None:
            gen_kwargs["eos_token_id"] = eos_arg
        out_ids = model.generate(input_ids=input_ids, **gen_kwargs)
        new_ids = out_ids[0, len(prompt_ids) :].detach().cpu().tolist()
    finally:
        if was_training:
            model.train()

    if isinstance(tokenizer, WordStubTokenizer):
        new_ids = [t for t in new_ids if 0 <= int(t) < tokenizer.vocab_size]
    text = tokenizer.decode(new_ids, skip_special_tokens=False)
    if stop_marker in text:
        text = text.split(stop_marker, 1)[0]
    return text.strip()


# ======================================================================================
# Downstream Evaluation Suites
# ======================================================================================


def evaluate_heldout_generation(
    model: nn.Module,
    tokenizer: Any,
    examples: Sequence[AgentTrajectoryExample],
    *,
    device: torch.device,
    max_new_tokens: int = 128,
    max_prompt_tokens: int = 32000,
    max_eval_examples: Optional[int] = None,
    generate_fn: Optional[Callable[[str], str]] = None,
) -> dict[str, Any]:
    """Run deterministic greedy generation on held-out trajectory decision & edit turns."""
    subset = list(examples[: int(max_eval_examples)]) if max_eval_examples is not None else list(examples)
    style = detect_chat_style(tokenizer)
    records: list[dict[str, Any]] = []

    for ex in subset:
        msgs = list(ex.messages)
        asst_indices = [i for i, m in enumerate(msgs) if m.role == "assistant"]
        if not asst_indices:
            continue

        # Evaluate up to 2 canonical decision points per trajectory:
        #   (1) earliest file-localizing/action turn (preferring first turn that references a file),
        #   (2) last code-edit turn (unified diff OR SWE-smith XML str_replace_editor/edit_file).
        edit_indices = [i for i in asst_indices if is_edit_action(msgs[i].content)]
        loc_indices = [i for i in asst_indices if extract_file_paths(msgs[i].content)]
        first_idx = loc_indices[0] if loc_indices else asst_indices[0]
        eval_turn_indices: list[tuple[str, int]] = [("action", first_idx)]
        if edit_indices and edit_indices[-1] != first_idx:
            eval_turn_indices.append(("edit", edit_indices[-1]))
        elif len(asst_indices) >= 2 and asst_indices[-1] != first_idx:
            eval_turn_indices.append(("late_action", asst_indices[-1]))

        gold_repo_files = extract_file_paths(ex.patch)
        if not gold_repo_files:
            for idx in asst_indices:
                gold_repo_files.extend(extract_file_paths(msgs[idx].content))
            gold_repo_files = list(dict.fromkeys(gold_repo_files))

        for kind, t_idx in eval_turn_indices:
            prefix_msgs = msgs[:t_idx]
            gold_turn = msgs[t_idx].content
            gold_is_edit = is_edit_action(gold_turn)
            prompt_text = _format_prefix_for_generation(prefix_msgs, style)
            turn_max_new = max(256, int(max_new_tokens)) if gold_is_edit else int(max_new_tokens)
            if generate_fn is not None:
                pred_text = generate_fn(prompt_text)
            else:
                pred_text = greedy_generate_turn(
                    model,
                    tokenizer,
                    prompt_text,
                    device=device,
                    max_new_tokens=turn_max_new,
                    max_prompt_tokens=max_prompt_tokens,
                    style=style,
                )

            clean_pred = strip_thinking_blocks(pred_text)
            act = score_action_match(clean_pred, gold_turn)
            pred_paths = extract_file_paths(clean_pred)
            gold_turn_paths = extract_file_paths(gold_turn) or gold_repo_files
            has_gold_loc = bool(gold_turn_paths)
            rec1 = file_localization_recall_at_k(pred_paths, gold_turn_paths, k=1) if has_gold_loc else 0.0
            rec3 = file_localization_recall_at_k(pred_paths, gold_turn_paths, k=3) if has_gold_loc else 0.0

            orig_src = (
                _extract_file_source_from_observations(prefix_msgs, gold_turn_paths[0])
                if gold_turn_paths
                else None
            )
            code_res = extract_code_or_diff(clean_pred, original_source=orig_src)
            diff_valid = bool(code_res["diff_syntax_valid"])
            patch_applied = bool(code_res["patch_applied"])
            ast_valid = bool(code_res["ast_valid"])
            is_edit_eval = bool(gold_is_edit or code_res["kind"] != "none")

            records.append(
                {
                    "traj_id": ex.traj_id,
                    "instance_id": ex.instance_id,
                    "repo": ex.repo,
                    "turn_kind": kind,
                    "turn_msg_idx": int(t_idx),
                    "is_edit_eval": is_edit_eval,
                    "has_gold_loc": has_gold_loc,
                    "code_kind": code_res["kind"],
                    "structural_valid": bool(act["pred_valid"]),
                    "tool_name_exact_match": bool(act["tool_name_exact_match"]),
                    "tool_args_key_f1": float(act["tool_args_key_f1"]),
                    "action_exact_match": bool(act["action_exact_match"]),
                    "file_loc_recall_at_1": float(rec1),
                    "file_loc_recall_at_3": float(rec3),
                    "diff_syntax_valid": diff_valid,
                    "in_memory_patch_applied": patch_applied,
                    "python_ast_valid": ast_valid,
                    "pred_preview": clean_pred[:200],
                }
            )

    def _rate(key: str, subset_recs: Optional[Sequence[dict[str, Any]]] = None) -> float:
        src = records if subset_recs is None else subset_recs
        return float(np.mean([float(r[key]) for r in src])) if src else 0.0

    edit_records = [r for r in records if r["is_edit_eval"]]
    loc_records = [r for r in records if r["has_gold_loc"]]

    return {
        "n_turns_evaluated": len(records),
        "n_loc_eval": len(loc_records),
        "n_edit_eval": len(edit_records),
        "structural_valid_rate": _rate("structural_valid"),
        "tool_name_exact_match_rate": _rate("tool_name_exact_match"),
        "mean_tool_args_key_f1": _rate("tool_args_key_f1"),
        "action_exact_match_rate": _rate("action_exact_match"),
        "file_loc_recall_at_1": _rate("file_loc_recall_at_1", loc_records),
        "file_loc_recall_at_3": _rate("file_loc_recall_at_3", loc_records),
        "diff_syntax_valid_rate": _rate("diff_syntax_valid", edit_records),
        "in_memory_patch_apply_rate": _rate("in_memory_patch_applied", edit_records),
        "python_ast_valid_rate": _rate("python_ast_valid", edit_records),
        "records": records,
    }


def run_python_code_exec_check(patched_source: str, test_code: str, *, timeout_sec: float = 5.0) -> tuple[bool, str]:
    """Execute ``patched_source + test_code`` in an isolated temporary directory subprocess (no Docker)."""
    if not check_python_ast_valid(patched_source):
        return False, "syntax_error"
    script = f"{patched_source}\n\n# --- verification tests ---\n{test_code}\nprint('CDWB_EXEC_PASS')\n"
    with tempfile.TemporaryDirectory(prefix="cdwb_exec_") as tmpdir:
        test_file = Path(tmpdir) / "run_check.py"
        test_file.write_text(script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(test_file)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=float(timeout_sec),
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
        if proc.returncode == 0 and "CDWB_EXEC_PASS" in proc.stdout:
            return True, "pass"
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return False, (err[-1] if err else f"exit_{proc.returncode}")[:160]


def evaluate_code_exec_suite(
    model: nn.Module,
    tokenizer: Any,
    *,
    device: torch.device,
    tasks: Optional[Sequence[VerifiableCodeExecTask]] = None,
    max_new_tokens: int = 256,
    timeout_sec: float = 5.0,
    generate_fn: Optional[Callable[[VerifiableCodeExecTask, str], str]] = None,
) -> dict[str, Any]:
    """Run the Docker-free verifiable Python code-execution micro-benchmark."""
    task_list = list(tasks) if tasks is not None else make_verifiable_code_exec_tasks()
    style = detect_chat_style(tokenizer)
    eff_max_new = max(256, int(max_new_tokens))
    records: list[dict[str, Any]] = []

    for task in task_list:
        prompt_text = _format_code_exec_prompt(task.messages_before_edit, tokenizer, style)
        if generate_fn is not None:
            pred_text = generate_fn(task, prompt_text)
        else:
            pred_text = greedy_generate_turn(
                model,
                tokenizer,
                prompt_text,
                device=device,
                max_new_tokens=eff_max_new,
                style=style,
            )

        clean_pred = strip_thinking_blocks(pred_text)
        code_res = extract_code_or_diff(clean_pred, original_source=task.buggy_source)
        diff_valid = bool(code_res["diff_syntax_valid"])
        patch_applied = bool(code_res["patch_applied"])
        patched_src = str(code_res["patched_source"])

        ast_ok = check_python_ast_valid(patched_src) if (patch_applied and patched_src) else False
        passed = False
        status = "no_valid_patch"
        if ast_ok:
            passed, status = run_python_code_exec_check(patched_src, task.test_code, timeout_sec=timeout_sec)

        records.append(
            {
                "task_id": task.task_id,
                "repo": task.repo,
                "file_path": task.file_path,
                "code_kind": code_res["kind"],
                "diff_syntax_valid": diff_valid,
                "patch_applied": patch_applied,
                "ast_valid": bool(ast_ok),
                "exec_passed": bool(passed),
                "status": status,
                "pred_preview": clean_pred[:200],
            }
        )

    def _rate(k: str) -> float:
        return float(np.mean([float(r[k]) for r in records])) if records else 0.0

    return {
        "n_tasks": len(records),
        "exec_diff_syntax_valid_rate": _rate("diff_syntax_valid"),
        "exec_patch_apply_rate": _rate("patch_applied"),
        "exec_ast_valid_rate": _rate("ast_valid"),
        "exec_pass_rate": _rate("exec_passed"),
        "records": records,
    }


def compare_eval_jsons(paths: Sequence[Path], *, reference_idx: int = 0) -> dict[str, Any]:
    """Compute paired 95% CIs across two or more ``eval_agent_traj.py`` result JSONs."""
    loaded = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    ref = loaded[reference_idx]
    ref_name = str(ref.get("arm") or paths[reference_idx].stem)

    comparisons: dict[str, Any] = {}
    for idx, data in enumerate(loaded):
        if idx == reference_idx:
            continue
        name = str(data.get("arm") or paths[idx].stem)
        entry: dict[str, Any] = {}

        # Paired NLL comparison
        ref_nll_recs = {r["traj_id"]: r for r in ref.get("nll_eval", {}).get("records", [])}
        cur_nll_recs = {r["traj_id"]: r for r in data.get("nll_eval", {}).get("records", [])}
        common_nll = [tid for tid in ref_nll_recs if tid in cur_nll_recs]
        if len(common_nll) >= 2:
            for metric in ("assistant_nll", "edit_turn_nll", "assistant_tok_acc"):
                a = [float(cur_nll_recs[tid][metric]) for tid in common_nll]
                b = [float(ref_nll_recs[tid][metric]) for tid in common_nll]
                ci = paired_diff_ci(a, b)
                entry[f"delta_{metric}"] = {
                    "mean_diff": ci.estimate,
                    "ci_low": ci.lo,
                    "ci_high": ci.hi,
                    "n_paired": len(common_nll),
                }

        # Paired generation metrics
        ref_gen = {(r["traj_id"], r["turn_msg_idx"]): r for r in ref.get("generation_eval", {}).get("records", [])}
        cur_gen = {(r["traj_id"], r["turn_msg_idx"]): r for r in data.get("generation_eval", {}).get("records", [])}
        common_gen = [k for k in ref_gen if k in cur_gen]
        if len(common_gen) >= 2:
            for metric in ("tool_name_exact_match", "file_loc_recall_at_1", "python_ast_valid"):
                a = [float(cur_gen[k][metric]) for k in common_gen]
                b = [float(ref_gen[k][metric]) for k in common_gen]
                ci = paired_diff_ci(a, b)
                entry[f"delta_{metric}"] = {
                    "mean_diff": ci.estimate,
                    "ci_low": ci.lo,
                    "ci_high": ci.hi,
                    "n_paired": len(common_gen),
                }
        comparisons[f"{name}_vs_{ref_name}"] = entry

    return {"reference": ref_name, "comparisons": comparisons}


# ======================================================================================
# Checkpoint Loading & CLI
# ======================================================================================


def load_model_and_tokenizer_for_eval(
    args: argparse.Namespace, device: torch.device
) -> tuple[nn.Module, Any, str, dict[str, Any]]:
    """Load base model + optional trained checkpoint (LoRA adapter or Full-FT state_dict)."""
    ckpt_blob: dict[str, Any] = {}
    if args.checkpoint:
        ckpt_blob = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

    is_tiny = bool(args.tiny_debug or ckpt_blob.get("tiny_debug", False))
    dtype_str = "fp32" if (is_tiny or device.type == "cpu") else ("bf16" if args.dtype in ("auto", "bf16") else "fp32")

    if is_tiny:
        tokenizer: Any = WordStubTokenizer()
        if "stub_vocab" in ckpt_blob:
            vocab_list = list(ckpt_blob["stub_vocab"])
            tokenizer._id_to_piece = vocab_list
            tokenizer._piece_to_id = {p: i for i, p in enumerate(vocab_list)}
        arch = str(ckpt_blob.get("tiny_arch") or args.tiny_arch)
        # Ensure vocab covers checkpoint embedding size if present
        ckpt_vocab = ckpt_blob.get("vocab_size")
        if ckpt_vocab is None and "state_dict" in ckpt_blob and "model.embed_tokens.weight" in ckpt_blob["state_dict"]:
            ckpt_vocab = int(ckpt_blob["state_dict"]["model.embed_tokens.weight"].shape[0])
        vocab_size = max(128, int(ckpt_vocab) if ckpt_vocab is not None else (tokenizer.vocab_size + 64))
        cfg_seed = int(args.seed if args.seed is not None else ckpt_blob.get("config", {}).get("seed", 42))
        model: nn.Module = build_tiny_model(arch, vocab_size, seed=cfg_seed, device=device)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_name = str(args.model or ckpt_blob.get("config", {}).get("model") or "Qwen/Qwen3-8B")
        load_dtype = torch.bfloat16 if dtype_str == "bf16" else torch.float32
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=bool(args.trust_remote_code))
        model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=load_dtype, trust_remote_code=bool(args.trust_remote_code)
        )
        model = model.to(device=device)

    if ckpt_blob:
        train_mode = str(ckpt_blob.get("train_mode", "lora"))
        cfg = ckpt_blob.get("config", {})
        if train_mode == "lora" and "lora_state_dict" in ckpt_blob:
            rank = int(cfg.get("lora_rank") or args.lora_rank)
            alpha = float(cfg.get("lora_alpha") or args.lora_alpha)
            if args.lora_targets:
                lora_targets = [t.strip() for t in str(args.lora_targets).split(",") if t.strip()]
            elif ckpt_blob.get("lora_targets"):
                lora_targets = list(ckpt_blob["lora_targets"])
            elif cfg.get("lora_targets"):
                lora_targets = list(cfg["lora_targets"])
            else:
                lora_targets = list(DEFAULT_LORA_TARGETS)
            seed_val = int(args.seed if args.seed is not None else cfg.get("seed", 42))
            attach_lora(model, rank=rank, alpha=alpha, targets=lora_targets, seed=seed_val)
            lora_sd = ckpt_blob["lora_state_dict"]
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name in lora_sd:
                        p.copy_(lora_sd[name].to(device=p.device, dtype=p.dtype))
        elif "state_dict" in ckpt_blob:
            model.load_state_dict(ckpt_blob["state_dict"], strict=True)

    model.eval()
    return model, tokenizer, dtype_str, ckpt_blob


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Downstream generation, tool-call, localization, diff/AST & execution eval for agent trajectories.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model", type=str, default=None, help="Base HF model ID (optional if encoded in --checkpoint).")
    p.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint_<mode>_<arm>.pt from train_agent_traj.py.")
    p.add_argument("--arm", type=str, default=None, help="Arm label for output JSON.")
    p.add_argument("--dtype", type=str, default="auto", choices=["auto", "bf16", "fp32"])
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--tiny-debug", action="store_true")
    p.add_argument("--tiny-arch", type=str, default="qwen3", choices=["qwen3", "qwen2", "llama"])
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=float, default=64.0)
    p.add_argument("--lora-targets", type=str, default=None, help="LoRA target modules (inherits from checkpoint if omitted).")
    p.add_argument("--dataset", type=str, default=None, help="Dataset alias/ID/JSONL (inherits from checkpoint if omitted).")
    p.add_argument("--split", type=str, default=None, help="Dataset split (inherits from checkpoint if omitted).")
    p.add_argument("--length-bucket", type=str, default=None, choices=["all", *LENGTH_BUCKETS.keys()])
    p.add_argument("--num-train", type=int, default=None)
    p.add_argument("--num-eval", type=int, default=None)
    p.add_argument("--max-seq-len", type=int, default=None)
    p.add_argument("--min-seq-len", type=int, default=None)
    p.add_argument("--include-unresolved", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--truncate-turns", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--eval-seed", type=int, default=None)
    p.add_argument("--head-chunk", type=int, default=256)
    p.add_argument("--max-gen-examples", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--skip-code-exec", action="store_true", help="Skip Docker-free code execution micro-suite.")
    p.add_argument("--compare-jsons", type=str, default=None, help="Comma-separated eval JSONs to compare with paired CIs.")
    p.add_argument("--output-json", type=str, default="outputs/agent_traj_eval.json")
    return p


def run_eval(
    args: argparse.Namespace,
    *,
    load_dataset_fn: Optional[Callable[..., Any]] = None,
) -> dict[str, Any]:
    if args.compare_jsons:
        paths = [Path(s.strip()) for s in str(args.compare_jsons).split(",") if s.strip()]
        cmp_payload = compare_eval_jsons(paths)
        _write_json_atomic(Path(args.output_json), cmp_payload)
        return cmp_payload

    device = torch.device(args.device) if args.device else (
        torch.device("cpu") if (args.tiny_debug or not torch.cuda.is_available()) else torch.device("cuda")
    )
    model, tokenizer, dtype_str, ckpt_blob = load_model_and_tokenizer_for_eval(args, device)
    ckpt_cfg = ckpt_blob.get("config", {}) if isinstance(ckpt_blob, dict) else {}
    is_tiny = bool(args.tiny_debug or ckpt_blob.get("tiny_debug", False))

    # Inherit data split parameters from checkpoint config unless explicitly overridden,
    # ensuring identical repo-disjoint split reconstruction with zero leakage.
    dataset = args.dataset if args.dataset is not None else str(ckpt_cfg.get("dataset") or "swe-smith")
    split = args.split if args.split is not None else ckpt_cfg.get("split")
    length_bucket = args.length_bucket if args.length_bucket is not None else str(ckpt_cfg.get("length_bucket") or "all")
    num_train = int(args.num_train if args.num_train is not None else (ckpt_cfg.get("num_train") or (6 if is_tiny else 64)))
    num_eval = int(args.num_eval if args.num_eval is not None else (ckpt_cfg.get("num_eval") or (4 if is_tiny else 32)))
    max_seq_len = int(args.max_seq_len if args.max_seq_len is not None else (ckpt_cfg.get("max_seq_len") or (1280 if is_tiny else 32768)))
    min_seq_len = int(args.min_seq_len if args.min_seq_len is not None else (ckpt_cfg.get("min_seq_len") or (64 if is_tiny else 8192)))
    include_unresolved = bool(
        args.include_unresolved if args.include_unresolved is not None else ckpt_cfg.get("include_unresolved", False)
    )
    truncate_turns = bool(
        args.truncate_turns if args.truncate_turns is not None else ckpt_cfg.get("truncate_turns", False)
    )
    data_seed = int(args.seed if args.seed is not None else ckpt_cfg.get("data_seed", ckpt_cfg.get("seed", 42)))
    eval_seed = int(args.eval_seed if args.eval_seed is not None else ckpt_cfg.get("eval_seed", 1234))

    _, eval_examples, data_info = load_agent_trajectories(
        dataset,
        tokenizer,
        split=split,
        length_bucket=length_bucket,
        num_train=num_train,
        num_eval=num_eval,
        max_seq_len=max_seq_len,
        min_seq_len=min_seq_len,
        max_assistant_frac=0.45 if is_tiny else 0.25,
        only_resolved=not include_unresolved,
        truncate_turns=truncate_turns,
        data_seed=data_seed,
        eval_seed=eval_seed,
        tiny_debug=is_tiny,
        load_dataset_fn=load_dataset_fn,
    )

    # Strict cross-stage anti-leakage verification against checkpoint's recorded training repositories.
    train_repos_from_ckpt = ckpt_blob.get("train_repos")
    if train_repos_from_ckpt:
        eval_repos = {ex.repo for ex in eval_examples}
        leaked = eval_repos & set(train_repos_from_ckpt)
        if leaked:
            raise ValueError(
                f"Eval leakage detected: {len(leaked)} eval repo(s) overlap with checkpoint's training repos "
                f"(examples: {sorted(leaked)[:5]}). Ensure eval flags match training config."
            )
        data_info["ckpt_train_repos_disjoint_verified"] = True
        ckpt_eval_ids = ckpt_blob.get("eval_traj_ids")
        if ckpt_eval_ids is not None:
            data_info["ckpt_eval_traj_ids_exact_match"] = [ex.traj_id for ex in eval_examples] == list(ckpt_eval_ids)
    if is_tiny and isinstance(tokenizer, WordStubTokenizer):
        emb_vocab = int(model.get_input_embeddings().weight.shape[0])
        if tokenizer.vocab_size > emb_vocab:
            # Resize model only when running un-checkpointed --tiny-debug standalone
            if not ckpt_blob:
                model = build_tiny_model(args.tiny_arch, tokenizer.vocab_size + 16, seed=data_seed, device=device)
            else:
                # Clamp any unseen stub tokens to <pad> (0) during standalone checkpoint eval
                for ex in eval_examples:
                    ex.full_ids = [t if t < emb_vocab else 0 for t in ex.full_ids]
                    ex.labels = [(-100 if lbl == -100 else (lbl if lbl < emb_vocab else 0)) for lbl in ex.labels]

    nll_eval = evaluate_trajectories_nll(
        model, eval_examples, device=device, dtype_str=dtype_str, head_chunk=int(args.head_chunk)
    )
    gen_eval = evaluate_heldout_generation(
        model,
        tokenizer,
        eval_examples,
        device=device,
        max_new_tokens=int(args.max_new_tokens),
        max_prompt_tokens=max(64, max_seq_len - int(args.max_new_tokens)),
        max_eval_examples=int(args.max_gen_examples),
    )
    exec_eval = (
        None
        if args.skip_code_exec
        else evaluate_code_exec_suite(
            model,
            tokenizer,
            device=device,
            max_new_tokens=int(args.max_new_tokens),
        )
    )

    arm_label = str(args.arm or ckpt_blob.get("arm") or "base")
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "arm": arm_label,
        "checkpoint": args.checkpoint,
        "data_info": data_info,
        "nll_eval": nll_eval,
        "generation_eval": gen_eval,
        "code_exec_eval": exec_eval,
    }
    if nll_eval["records"]:
        ci_nll = mean_ci([r["assistant_nll"] for r in nll_eval["records"]])
        payload["assistant_nll_ci"] = {"mean": ci_nll.estimate, "low": ci_nll.lo, "high": ci_nll.hi}

    out_path = _write_json_atomic(Path(args.output_json), payload)
    print(
        f"[AgentTraj Eval | {arm_label}] saved -> {out_path} | "
        f"asst_nll={nll_eval['mean_assistant_nll']:.4f} | "
        f"tool_exact={gen_eval['tool_name_exact_match_rate']:.3f} | "
        f"loc@1={gen_eval['file_loc_recall_at_1']:.3f} | "
        f"ast_valid={gen_eval['python_ast_valid_rate']:.3f}"
        + (f" | exec_pass={exec_eval['exec_pass_rate']:.3f}" if exec_eval is not None else ""),
        flush=True,
    )
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    run_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
