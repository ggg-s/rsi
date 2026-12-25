"""Follow reliability hypotheses until the model can account for remaining evidence gaps."""

import copy
import json
import hashlib
import os
import re
import subprocess
import tempfile
import time
from collections import Counter, deque

from rsi_analysis.core.investigation_progress import (
    duplicate_owner, failed_inspection, inspection_key, related_open_issues,
)
from rsi_analysis.core.lifecycle import ALL_PHASES, LIFECYCLE_PHASES, call_chain, items, text_field
from rsi_analysis.core.evidence_protocol import align_anchor_line, behavior_line, canonical_reference, normalize_record


ISSUE_STATES = ("open", "supported", "refuted", "blocked")
COVERAGE_STATES = ("open", "checked", "not_applicable", "blocked")
BLOCKERS = ("missing_source", "missing_configuration", "runtime_evidence")
RECOVERABLE = (ValueError, TypeError, KeyError, OSError, subprocess.TimeoutExpired)


class ModelServiceError(ValueError):
    """A rejected model request; keep its HTTP cause in interrupted reports."""

    def __init__(self, status, message=None):
        self.status = status
        detail = f": {message}" if message else ""
        super().__init__(f"Model endpoint returned HTTP {status}{detail}")


def observed_reads(sources, value):
    """Collect only verified source windows, including cached and recovered reads."""
    found = []

    def visit(node):
        if isinstance(node, list):
            for child in node:
                visit(child)
        elif isinstance(node, dict):
            if {"read_id", "start", "end", "lines"} <= node.keys():
                ref = {key: node[key] for key in ("read_id", "start", "end")}
                try:
                    sources.cite(ref)
                except (ValueError, TypeError, KeyError):
                    pass
                else:
                    if ref not in found:
                        found.append(ref)
            for child in node.values():
                if isinstance(child, (dict, list)):
                    visit(child)

    visit(value)
    return found


_RUNTIME_SOURCE_EXTS = (".py", ".cpp", ".cc", ".cxx", ".cu", ".cuh", ".h", ".hpp", ".rs", ".go")
_NON_RUNTIME_PATH_MARKERS = (
    "test/",
    "tests/",
    "doc/",
    "docs/",
    "example/",
    "examples/",
    "benchmark/",
    "benchmarks/",
    ".github/",
)


def _is_runtime_changed_path(path: str) -> bool:
    p = str(path or "").strip().lower()
    if not p or not p.endswith(_RUNTIME_SOURCE_EXTS):
        return False
    if p == "setup.py" or p.endswith("/setup.py"):
        return False
    return not any(marker in p for marker in _NON_RUNTIME_PATH_MARKERS)


class WorkRotation:
    """Share turns proportionally, freezing each issue batch so phases cannot starve."""

    def __init__(self, saved=None, phases=None):
        saved = saved or {}
        default_phases = list(phases) if phases is not None else list(LIFECYCLE_PHASES)
        self.phases = deque(saved.get("phases", default_phases))
        self.issues = deque(saved.get("issues", []))
        self.last_kind = saved.get("last_kind", "issue")
        self.issue_batch = deque(saved.get("issue_batch", []))

    def snapshot(self):
        return {"phases": list(self.phases), "issues": list(self.issues),
                "last_kind": self.last_kind, "issue_batch": list(self.issue_batch)}

    def choose(self, issues, coverage):
        queued = set(self.issues)
        self.issues.extend(key for key in issues if key not in queued)
        pending = [key for key in self.issues if key in issues and
                   issues[key].get("status", "open") == "open" and not issues[key].get("handoff_phase")]
        phases = [p for p in self.phases if coverage.get(p, {}).get("status", "open") == "open"]
        while self.issue_batch:
            self.issue_batch.popleft()
        order = ("phase", "issue") if self.last_kind == "issue" else ("issue", "phase")
        for kind in order:
            if kind == "issue" and pending:
                identifier = pending[0]
                self.issues.rotate(-self.issues.index(identifier) - 1)
                self.last_kind = kind
                return {"kind": kind, "id": identifier,
                        "instruction": "Advance this issue by checking real callers, consumers, and counterevidence (or decide it if proven). Immediately register any independent defect mechanism spotted in opened files or other modified hunks under a separate issue ID."}
            if kind == "phase" and phases:
                self.phases.rotate(-self.phases.index(phases[0]) - 1)
                self.last_kind = kind
                return {"kind": kind, "id": phases[0],
                        "instruction": "Audit this phase's routes, cross-phase handoffs, and modified/error branches. Register each distinct defect mechanism under its own issue ID; reuse an existing ID only for the exact same root cause."}
        return {"kind": "coverage_review", "instruction": "Recheck all phases for overlooked handoffs, modified branches, and independent defect mechanisms; register any new concrete issues, or submit finish with coverage_review and without calls once all items are decided."}


_THINK_BLOCK_RE = re.compile(r"^(?:\s*<think>.*?</think>\s*)+", re.DOTALL | re.IGNORECASE)
_ORPHAN_THINK_CLOSE_RE = re.compile(r"^[\s\S]*?</think>\s*(?=\{|\[|```|<)", re.IGNORECASE)
_FENCED_JSON_RE = re.compile(r"```(?:[a-zA-Z0-9_-]*)[ \t]*\r?\n(.*?)\r?\n?```", re.DOTALL)
_COMMENTARY_KEYS = frozenset({"thought", "thinking", "reasoning", "analysis", "note", "notes", "comment", "coverage_note"})
_NATIVE_SOURCE_TOOLS_SET = frozenset({
    "list_files", "read_file", "search_code", "find_references", "find_definitions",
    "get_evidence", "list_changes", "read_change", "get_analysis_methods",
    "search_community_fixes", "read_community_fix", "propose_analysis_method",
    "analyze_static_facts",
})
_PROTOCOL_KEYS = frozenset({
    "updates", "calls", "finish", "finish_review", "issues", "issue", "discoveries", "discovery",
    "report_discovery", "update_issue", "coverage", "coverage_update", "update_coverage",
    "tool", "args", "name", "arguments", *_NATIVE_SOURCE_TOOLS_SET,
})
_KEY_COLON_RE = re.compile(r'"([A-Za-z0-9_.-]{1,64})"[ \t\r\n]*:')


def _skip_json_ws(text: str, idx: int) -> int:
    n = len(text)
    while idx < n and text[idx] in " \t\r\n":
        idx += 1
    return idx


def _looks_like_key_colon(text: str, idx: int) -> bool:
    return _KEY_COLON_RE.match(text, idx) is not None


def _repair_malformed_json_text(text: str) -> str:
    """Deterministically repair interior unescaped quotes, raw control chars, trailing commas,
    and mismatched/extra interior brackets in complete (non-EOF-truncated) JSON envelopes."""
    stripped = (text or "").strip()
    if not stripped or stripped[0] not in ("{", "[") or stripped[-1] not in ("}", "]"):
        return text
    n = len(stripped)
    out: list[str] = []
    stack: list[str] = []
    expecting_key: list[bool] = []
    in_string = False
    in_key = False
    escape = False
    i = 0
    while i < n:
        ch = stripped[i]
        if in_string:
            if escape:
                out.append(ch)
                escape = False
            elif ch == "\\":
                out.append(ch)
                escape = True
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            elif ch == "\t":
                out.append("\\t")
            elif ord(ch) < 0x20:
                out.append(f"\\u{ord(ch):04x}")
            elif ch == '"':
                nxt = _skip_json_ws(stripped, i + 1)
                if in_key:
                    valid_close = nxt < n and stripped[nxt] in (":", "}")
                else:
                    expected_close = "}" if (stack and stack[-1] == "{") else "]"
                    if nxt >= n or stripped[nxt] == expected_close:
                        valid_close = True
                    elif stripped[nxt] == ",":
                        ac = _skip_json_ws(stripped, nxt + 1)
                        if stack and stack[-1] == "{":
                            valid_close = ac < n and (
                                stripped[ac] == "}" or _looks_like_key_colon(stripped, ac)
                            )
                        else:
                            valid_close = ac < n and (
                                stripped[ac] in ('"', "{", "[", "]", "-")
                                or stripped[ac].isdigit()
                                or stripped.startswith(("true", "false", "null"), ac)
                            )
                    elif stripped[nxt] == '"' and _looks_like_key_colon(stripped, nxt):
                        # Preserve missing-comma-before-key error without eating subsequent keys.
                        valid_close = True
                    else:
                        valid_close = False
                if valid_close:
                    out.append('"')
                    in_string = False
                    in_key = False
                else:
                    out.append('\\"')
            else:
                out.append(ch)
            i += 1
            continue

        if ch == '"':
            in_key = bool(stack and stack[-1] == "{" and expecting_key[-1])
            in_string = True
            out.append('"')
        elif ch == "{":
            if stack and stack[-1] == "{":
                expecting_key[-1] = False
            stack.append("{")
            expecting_key.append(True)
            out.append("{")
        elif ch == "[":
            if stack and stack[-1] == "{":
                expecting_key[-1] = False
            stack.append("[")
            expecting_key.append(False)
            out.append("[")
        elif ch == ":":
            if stack and stack[-1] == "{":
                expecting_key[-1] = False
            out.append(":")
        elif ch == ",":
            nxt = _skip_json_ws(stripped, i + 1)
            if nxt < n and stripped[nxt] in ("}", "]"):
                i += 1
                continue
            if stack and stack[-1] == "[" and nxt < n and _looks_like_key_colon(stripped, nxt):
                stack.pop()
                expecting_key.pop()
                out.append("]")
            if stack and stack[-1] == "{":
                expecting_key[-1] = True
            out.append(",")
        elif ch == "}":
            nxt = _skip_json_ws(stripped, i + 1)
            if (
                len(stack) >= 2
                and stack[-1] == "{"
                and stack[-2] == "["
                and nxt < n
                and stripped[nxt] == ","
            ):
                ac = _skip_json_ws(stripped, nxt + 1)
                m_key = _KEY_COLON_RE.match(stripped, ac)
                if m_key and m_key.group(1) not in (
                    "updates", "calls", "finish", "finish_review", "issues", "coverage"
                ):
                    i += 1
                    continue
            if stack and stack[-1] == "{":
                stack.pop()
                expecting_key.pop()
                out.append("}")
                if stack and stack[-1] == "[" and nxt < n and stripped[nxt] == "{":
                    out.append(",")
                elif stack and stack[-1] == "{" and nxt < n and _looks_like_key_colon(stripped, nxt):
                    expecting_key[-1] = True
                    out.append(",")
            elif stack and stack[-1] == "[":
                probe = nxt
                while probe < n and stripped[probe] in " \t\r\n}":
                    probe += 1
                ac = _skip_json_ws(stripped, probe + 1) if (probe < n and stripped[probe] == ",") else -1
                if ac >= 0 and not _looks_like_key_colon(stripped, ac):
                    # Redundant duplicate `}`(s) before next array element (e.g. `}}}}},{"id":...}`).
                    i += 1
                    continue
                if "{" in stack:
                    while stack and stack[-1] == "[":
                        stack.pop()
                        expecting_key.pop()
                        out.append("]")
                    if stack and stack[-1] == "{":
                        stack.pop()
                        expecting_key.pop()
                        out.append("}")
        elif ch == "]":
            nxt = _skip_json_ws(stripped, i + 1)
            if stack and stack[-1] == "[":
                stack.pop()
                expecting_key.pop()
                out.append("]")
                if stack and stack[-1] == "{" and nxt < n and _looks_like_key_colon(stripped, nxt):
                    expecting_key[-1] = True
                    out.append(",")
            elif stack and stack[-1] == "{":
                ac = _skip_json_ws(stripped, nxt + 1) if (nxt < n and stripped[nxt] == ",") else -1
                if ac >= 0 and _looks_like_key_colon(stripped, ac):
                    i += 1
                    continue
                if "[" in stack:
                    while stack and stack[-1] == "{":
                        stack.pop()
                        expecting_key.pop()
                        out.append("}")
                    if stack and stack[-1] == "[":
                        stack.pop()
                        expecting_key.pop()
                        out.append("]")
        else:
            out.append(ch)
        i += 1

    if in_string:
        return text
    while stack:
        top = stack.pop()
        expecting_key.pop()
        out.append("}" if top == "{" else "]")
    return "".join(out)


def _unwrap_json_envelope(text):
    """Strip harmless <think> blocks and markdown fences; extract a unique fenced JSON block if wrapped in brief commentary."""
    rest = _THINK_BLOCK_RE.sub("", text or "").strip()
    if "</think>" in rest[:4000].lower() and not rest.startswith(("{", "[")):
        rest = _ORPHAN_THINK_CLOSE_RE.sub("", rest, count=1).strip()
    if not rest:
        return ""
    full = _FENCED_JSON_RE.fullmatch(rest)
    if full:
        return full.group(1).strip()
    # Only extract from surrounding text when there is a single explicit fenced JSON block.
    if not rest.startswith("{"):
        blocks = [match.group(1).strip() for match in _FENCED_JSON_RE.finditer(rest)]
        json_blocks = [block for block in blocks if block.startswith("{") and block.endswith("}")]
        if len(json_blocks) == 1:
            return json_blocks[0]
    return rest


_XML_INVOKE_RE = re.compile(
    r"<(?:[^>\n]*?DSML[^>\n]*?\s*)?invoke\s+name=[\"']([^\"']+)[\"'][^>]*>(.*?)</(?:[^>\n]*?DSML[^>\n]*?\s*)?invoke>",
    re.DOTALL | re.IGNORECASE,
)
_XML_PARAM_RE = re.compile(
    r"<(?:[^>\n]*?DSML[^>\n]*?\s*)?parameter\s+name=[\"']([^\"']+)[\"'][^>]*>(.*?)</(?:[^>\n]*?DSML[^>\n]*?\s*)?parameter>",
    re.DOTALL | re.IGNORECASE,
)
_XML_INT_ARGS = frozenset({"start", "end", "center", "number", "page", "offset", "read_matches"})


def _decode_xml_tool_calls(text: str):
    """Losslessly parse DeepSeek DSML / XML <invoke> tool-call envelopes into protocol calls."""
    if "<" not in text or "invoke" not in text.lower():
        return None
    calls = []
    for match in _XML_INVOKE_RE.finditer(text):
        tool_name = match.group(1).strip()
        inner = match.group(2)
        params = {}
        for pm in _XML_PARAM_RE.finditer(inner):
            pname = pm.group(1).strip()
            pval = pm.group(2).strip()
            params[pname] = pval
        if tool_name == "calls":
            raw_list = inner.strip()
            if "calls" in params:
                raw_list = params["calls"]
            elif len(params) == 1:
                raw_list = next(iter(params.values()))
            try:
                parsed = json.loads(raw_list)
            except ValueError:
                continue
            if isinstance(parsed, list):
                calls.extend(c for c in parsed if isinstance(c, dict) and "tool" in c)
            continue
        if "args" in params:
            try:
                parsed_args = json.loads(params["args"])
            except ValueError:
                continue
            if isinstance(parsed_args, dict):
                calls.append({"tool": tool_name, "args": parsed_args})
            continue
        if params:
            coerced = {}
            for k, v in params.items():
                if k in _XML_INT_ARGS and v.lstrip("-").isdigit():
                    coerced[k] = int(v)
                elif k == "whole_word" and v.lower() in ("true", "false"):
                    coerced[k] = v.lower() == "true"
                else:
                    coerced[k] = v
            calls.append({"tool": tool_name, "args": coerced})
    if not calls:
        return None
    return {"updates": {}, "calls": calls[:6]}


def _normalize_decoded_part(part):
    """Unify native-tool envelopes, legacy investigation_step envelopes, and common top-level aliases."""
    if isinstance(part, list) and part and all(isinstance(x, dict) and set(x) == {"tool", "args"} for x in part):
        return {"calls": part}
    if not isinstance(part, dict):
        return part
    if part.keys() & _PROTOCOL_KEYS:
        part = {key: value for key, value in part.items() if key not in _COMMENTARY_KEYS}
    # Handle `{"name": "<tool>", "arguments": {...}}` wrapper from gateways
    if set(part.keys()) <= {"name", "arguments", "type", "id"} and isinstance(part.get("name"), str):
        tname = part["name"].split(".")[-1].split(":")[-1].strip()
        targs = part.get("arguments", {})
        if isinstance(targs, str):
            targs = json.loads(_repair_malformed_json_text(targs)) if targs.strip() else {}
        part = {tname: targs}
    # Handle top-level native tool names emitted in plain-text JSON
    if "finish_review" in part and "finish" not in part:
        part = {**{k: v for k, v in part.items() if k != "finish_review"}, "finish": part["finish_review"]}
    for iss_alias in ("report_discovery", "update_issue", "discovery", "discoveries", "issue"):
        if iss_alias in part and set(part.keys()) <= {
            iss_alias, "updates", "calls", "finish", "issues", "coverage"
        }:
            val = part[iss_alias]
            items_list = val if isinstance(val, list) else [val]
            upd = dict(part.get("updates") or {})
            upd["issues"] = list(upd.get("issues") or []) + items_list
            part = {**{k: v for k, v in part.items() if k != iss_alias}, "updates": upd}
    for cov_alias in ("update_coverage", "coverage_update"):
        if cov_alias in part and set(part.keys()) <= {
            cov_alias, "updates", "calls", "finish", "issues", "coverage"
        }:
            val = part[cov_alias]
            items_list = val if isinstance(val, list) else [val]
            upd = dict(part.get("updates") or {})
            upd["coverage"] = list(upd.get("coverage") or []) + items_list
            part = {**{k: v for k, v in part.items() if k != cov_alias}, "updates": upd}
    # Handle `{"read_file": {...}}` / `{"search_code": {...}}` top-level native source tool dicts
    src_tool_keys = [k for k in part if k in _NATIVE_SOURCE_TOOLS_SET and isinstance(part[k], dict)]
    if src_tool_keys and set(part.keys()) <= set(src_tool_keys) | {"updates", "calls", "finish"}:
        extra_calls = [{"tool": k, "args": part[k]} for k in src_tool_keys]
        part = {
            **{k: v for k, v in part.items() if k not in src_tool_keys},
            "calls": list(part.get("calls") or []) + extra_calls,
        }
    if "hypothesis" in part:
        part = {"updates": {"issues": [part]}}
    elif "id" in part and ("status" in part or "observation" in part or "decision" in part) and not (
        part.keys() & {"updates", "calls", "finish"}
    ):
        part = {"updates": {"issues": [part]}}
    elif "phase" in part and ("status" in part or "observation" in part) and "id" not in part and not (
        part.keys() & {"updates", "calls", "finish"}
    ):
        part = {"updates": {"coverage": [part]}}
    elif set(part) == {"tool", "args"}:
        part = {"calls": [part]}
    elif ("issues" in part or "coverage" in part) and set(part) <= {"issues", "coverage", "calls", "finish", "updates"}:
        raw_upd = part.get("updates")
        upd = dict(raw_upd) if isinstance(raw_upd, dict) else {}
        for key in ("issues", "coverage"):
            if key in part:
                existing = upd.get(key)
                incoming = part[key] if isinstance(part[key], list) else [part[key]]
                upd[key] = (list(existing) if existing else []) + incoming
        part = {
            **{key: part[key] for key in ("calls", "finish") if key in part},
            "updates": upd,
        }
    return part


def _classify_is_issue_record(rec: dict) -> bool:
    if rec.get("status") in ("checked", "not_applicable"):
        return False
    if any(k in rec for k in ("id", "hypothesis", "question", "title", "attribution", "call_chain", "anchor")):
        return True
    if rec.get("status") in ("supported", "refuted"):
        return True
    return False


def _classify_is_coverage_record(rec: dict) -> bool:
    return (
        rec.get("phase") in ALL_PHASES
        and rec.get("status") in ("checked", "not_applicable")
        and not any(k in rec for k in ("id", "hypothesis", "question", "title", "decision", "anchor", "call_chain"))
    )


def decode_action(reply):
    """Accept concatenated protocol objects without discarding their updates or reads."""
    decoder = json.JSONDecoder()
    rest = _unwrap_json_envelope(reply)
    result = {"updates": {}, "calls": []}
    if not rest:
        raise ValueError("Return one JSON object")
    if rest.startswith("<") or ("DSML" in rest and "invoke" in rest.lower()):
        xml_decoded = _decode_xml_tool_calls(rest)
        if xml_decoded is not None:
            return xml_decoded
    decoded_any = False
    repaired_attempted = False
    while rest:
        try:
            part, end = decoder.raw_decode(rest)
        except ValueError:
            if not repaired_attempted:
                repaired_attempted = True
                repaired = _repair_malformed_json_text(rest)
                if repaired != rest:
                    rest = repaired
                    continue
            raise
        decoded_any = True
        part = _normalize_decoded_part(part)
        if not isinstance(part, dict) or part.keys() - {"updates", "calls", "finish"}:
            bad_top = sorted(part.keys() - {"updates", "calls", "finish"}) if isinstance(part, dict) else type(part).__name__
            raise ValueError(f"Use only updates, calls and finish (got unexpected top-level: {bad_top})")
        updates = part.get("updates", {})
        if isinstance(updates, list) and all(isinstance(x, dict) for x in updates):
            cov_items = [x for x in updates if not _classify_is_issue_record(x) and "phase" in x]
            iss_items = [x for x in updates if x not in cov_items]
            updates = {
                **({"issues": iss_items} if iss_items else {}),
                **({"coverage": cov_items} if cov_items else {}),
            }
        elif isinstance(updates, dict):
            updates = {k: v for k, v in updates.items() if k not in _COMMENTARY_KEYS}
            # Hoist misplaced `calls` or `finish` / `finish_review` out of `updates`
            if "calls" in updates and "calls" not in part:
                part = {**part, "calls": updates.pop("calls")}
            elif "calls" in updates:
                updates.pop("calls")
            for fkey in ("finish", "finish_review"):
                if fkey in updates and "finish" not in part:
                    part = {**part, "finish": updates.pop(fkey)}
                elif fkey in updates:
                    updates.pop(fkey)
            for iss_syn in ("discoveries", "discovery", "issue"):
                if iss_syn in updates:
                    syn_val = updates.pop(iss_syn)
                    syn_list = syn_val if isinstance(syn_val, list) else [syn_val]
                    updates["issues"] = list(updates.get("issues") or []) + syn_list
        if not isinstance(updates, dict) or updates.keys() - {"issues", "coverage"}:
            bad_upd = sorted(updates.keys() - {"issues", "coverage"}) if isinstance(updates, dict) else type(updates).__name__
            raise ValueError(f"updates must contain only 'issues' and 'coverage' lists (got unexpected: {bad_upd})")
        routed_issues: list = []
        routed_coverage: list = []
        for field, rows in updates.items():
            result["updates"].setdefault(field, [])
            if isinstance(rows, dict):
                rows = [rows]
            for entry in items(rows, field, maximum=16):
                if field == "coverage" and isinstance(entry, dict) and _classify_is_issue_record(entry):
                    routed_issues.append(entry)
                elif field == "issues" and isinstance(entry, dict) and _classify_is_coverage_record(entry):
                    routed_coverage.append(entry)
                elif field == "issues":
                    routed_issues.append(entry)
                else:
                    routed_coverage.append(entry)
        if routed_issues:
            result["updates"].setdefault("issues", []).extend(routed_issues)
        if routed_coverage:
            result["updates"].setdefault("coverage", []).extend(routed_coverage)
        raw_calls = part.get("calls", [])
        if isinstance(raw_calls, dict) and "tool" in raw_calls:
            raw_calls = [raw_calls]
        if raw_calls is not None:
            try:
                result["calls"].extend(items(raw_calls, "calls", maximum=6))
            except ValueError as error:
                if not result["updates"].get("issues"):
                    raise
                # Keep independently valid issues. Never run tools or finish this turn.
                result["call_error"] = str(error)
        if "finish" in part:
            if "finish" in result:
                raise ValueError("Submit only one final coverage review")
            result["finish"] = part["finish"]
        rest = rest[end:].strip()
        if decoded_any and rest and not rest.strip("}], \t\r\n"):
            break
        if decoded_any and rest.startswith(","):
            candidate = rest.lstrip(", \t\r\n")
            if candidate.startswith('"'):
                rest = "{" + candidate
    return result


def citations(sources, value, *, required=False):
    out = []
    for ref in items(value, "evidence", minimum=int(required), maximum=16):
        canon = canonical_reference(sources, ref)
        out.append({"read_id": canon["read_id"], **sources.cite(canon)})
    return out


def blocker(value):
    if not isinstance(value, dict) or value.get("kind") not in BLOCKERS:
        raise ValueError("blocker.kind must be missing_source, missing_configuration or runtime_evidence")
    kind = value["kind"]
    raw_missing = value.get("missing") or value.get("reason") or value.get("detail")
    missing = text_field(raw_missing, "blocker.missing")
    why = value.get("why_unavailable") or value.get("reason") or f"Requires external {kind.replace('_', ' ')}"
    attempted = value.get("attempted") or "Inspected available repository snapshot"
    next_act = value.get("next_action") or f"Supply {missing[:120]} or verify dynamically"
    return {
        "kind": kind,
        "missing": missing,
        "why_unavailable": text_field(why, "blocker.why_unavailable"),
        "attempted": text_field(attempted, "blocker.attempted"),
        "next_action": text_field(next_act, "blocker.next_action"),
    }


class ScopeConflict(ValueError):
    """A decision abandoned its original scope."""


class CountercheckConflict(ValueError):
    """A decision conflicts with its own (possibly inherited) counterevidence."""


def check_countercheck(row):
    outcome = (row.get("countercheck") or {}).get("outcome")
    status = row["status"]
    if outcome == "refutes" and status != "refuted":
        raise CountercheckConflict("A countercheck that refutes this hypothesis must be recorded as refuted")
    if outcome and ((status == "refuted" and outcome != "refutes") or
                    (status == "supported" and outcome != "does_not_refute")):
        raise CountercheckConflict(f"{status} conflicts with countercheck {outcome}. "
                                   "Resolve the countercheck or keep this issue open or blocked.")


def _lift_or_inherit_evidence(raw, previous):
    """Recover top-level evidence from nested citations or prior verified citations when omitted on an update."""
    if raw.get("evidence") not in (None, "", []):
        return
    collected = []

    def _add(entry):
        if isinstance(entry, str) and entry.strip():
            if entry.strip() not in collected:
                collected.append(entry.strip())
        elif isinstance(entry, dict):
            if {"read_id", "start", "end"} <= entry.keys():
                clean = {k: entry[k] for k in ("read_id", "start", "end")}
                if clean not in collected:
                    collected.append(clean)

    cc = raw.get("countercheck")
    if isinstance(cc, dict):
        cc_ev = cc.get("evidence")
        for item in (cc_ev if isinstance(cc_ev, list) else [cc_ev]):
            _add(item)
    chain = raw.get("call_chain")
    if isinstance(chain, dict) and isinstance(chain.get("edges"), dict):
        for edge in chain["edges"].values():
            if isinstance(edge, dict) and "gap" not in edge:
                _add(edge.get("evidence") if "evidence" in edge else edge)
    if not collected and isinstance(previous, dict) and isinstance(previous.get("evidence"), list):
        for item in previous["evidence"]:
            _add(item)
    if collected:
        raw["evidence"] = collected[:16]


def _expand_flat_nested_helpers(raw: dict) -> None:
    """Assemble flat scalar `countercheck_*` and `blocker_*` tool parameters into canonical objects."""
    cc_outcome = raw.pop("countercheck_outcome", None)
    cc_reason = raw.pop("countercheck_reason", None)
    cc_ev = raw.pop("countercheck_evidence", None)
    if "countercheck" not in raw and isinstance(cc_outcome, str) and cc_outcome.strip():
        raw["countercheck"] = {
            "outcome": cc_outcome.strip(),
            "reason": cc_reason or raw.get("decision") or raw.get("observation") or "Verified in cited source",
            "evidence": cc_ev if cc_ev not in (None, "", []) else raw.get("evidence"),
        }
    blk_kind = raw.pop("blocker_kind", None)
    blk_missing = raw.pop("blocker_missing", None)
    blk_next = raw.pop("blocker_next_action", None)
    if "blocker" not in raw and isinstance(blk_kind, str) and blk_kind.strip():
        raw["blocker"] = {
            "kind": blk_kind.strip(),
            "missing": blk_missing or raw.get("observation") or "External runtime/source dependency",
            **({"next_action": blk_next} if isinstance(blk_next, str) and blk_next.strip() else {}),
        }


def prepare_issue(raw, focus, issues, active_phases):
    """Expand only a discovery or fields already bound to a known issue."""
    raw = dict(raw)
    _expand_flat_nested_helpers(raw)
    previous = issues.get(raw.get("id"), {})
    unbound = bool(previous.get("resource_pending"))
    phase = (focus["id"] if focus["kind"] == "phase" else
             issues.get(focus.get("id"), {}).get("phase"))
    if not phase and active_phases:
        phase = active_phases[0]
    if "hypothesis" in raw:
        allowed_discovery_keys = {
            "hypothesis", "trigger", "impact", "evidence", "id", "phase", "resource",
            "status", "observation", "next_read", "attribution",
        }
        bad_keys = raw.keys() - allowed_discovery_keys
        if bad_keys or (raw.get("status") not in (None, "", "open")):
            raise ValueError("Use a discovery alone. Submit decisions separately with their issue ID.")
        unbound = not raw.get("resource")
        hypothesis = text_field(raw["hypothesis"], "hypothesis")
        trigger = text_field(raw.get("trigger"), "trigger")
        impact = text_field(raw.get("impact") or raw.get("observation"), "impact")
        # The original hypothesis identifies the subject until the model binds a resource.
        raw = {"id": raw["id"], "phase": raw.get("phase", previous.get("phase", phase)), "status": "open",
               "question": hypothesis, "configuration": trigger, "observation": impact,
               "resource": raw.get("resource", hypothesis), "evidence": raw.get("evidence"),
               "next_read": raw.get("next_read") or "Trace the trigger to the impact and check the strongest counterexample."}
        if raw.get("attribution") in (None, "") and previous.get("attribution"):
            raw["attribution"] = previous["attribution"]
    else:
        status_aliases = {
            "confirmed": "supported",
            "verified": "supported",
            "rejected": "refuted",
            "dismissed": "refuted",
        }
        if isinstance(raw.get("status"), str) and raw["status"].strip().lower() in status_aliases:
            raw["status"] = status_aliases[raw["status"].strip().lower()]
        for alias, target in (("title", "question"), ("trigger", "configuration"), ("impact", "observation"),
                              ("conclusion", "decision"), ("summary", "decision"),
                              ("reason", "decision"), ("effect", "decision"), ("explanation", "decision"),
                              ("next_step", "next_read"), ("todo", "next_read")):
            if raw.get(target) in (None, "") and isinstance(raw.get(alias), str) and raw[alias].strip():
                raw[target] = raw.pop(alias)
            elif alias in raw and raw.get(target) not in (None, ""):
                raw.pop(alias, None)
        _lift_or_inherit_evidence(raw, previous)
        if raw.get("status") in (None, ""):
            if isinstance(raw.get("blocker"), dict):
                raw["status"] = "blocked"
            elif previous:
                raw["status"] = previous.get("status", "open")
        if not previous:
            if raw.get("phase") in (None, "") and phase:
                raw["phase"] = phase
            if raw.get("configuration") in (None, ""):
                raw["configuration"] = "default"
            if raw.get("observation") in (None, "") and isinstance(raw.get("decision"), str) and raw["decision"].strip():
                raw["observation"] = raw["decision"]
            # When `update_issue` is called for a new/reply ID (e.g. D59_reply or newly minted ID)
            # and omits `question` (not explicitly `question=""`), derive a concise question from
            # resource / observation / decision so schema differences between `update_issue` and
            # `report_discovery` never drop a valid submission.
            if "question" not in raw and isinstance(raw.get("id"), str) and raw["id"].strip():
                for q_cand in (raw.get("resource"), raw.get("observation"), raw.get("decision")):
                    if isinstance(q_cand, str) and q_cand.strip():
                        first_clause = q_cand.strip().splitlines()[0][:240]
                        raw["question"] = first_clause
                        break
            if raw.get("resource") in (None, "") and isinstance(raw.get("question"), str) and raw["question"].strip():
                if raw.get("status") in ("open", "blocked", "refuted", "supported"):
                    raw["resource"] = raw["question"][:120]
                    unbound = raw.get("status") == "open"
    if previous:
        _lift_or_inherit_evidence(raw, previous)
        if raw.get("observation") in (None, ""):
            fallback_obs = raw.get("decision") if isinstance(raw.get("decision"), str) and raw["decision"].strip() else previous.get("observation")
            if fallback_obs:
                raw["observation"] = fallback_obs
        if raw.get("status") == "open" and raw.get("next_read") in (None, "") and previous.get("next_read"):
            raw["next_read"] = previous["next_read"]
        if unbound:
            chain = raw.get("call_chain")
            resource = raw.get("resource") or (chain.get("resource") if isinstance(chain, dict) else None)
            if resource:
                raw["resource"] = resource
                previous = {**previous, "initial_resource": resource}
                unbound = False
            elif raw.get("status") == "supported":
                raise ValueError("Bind the concrete resource in call_chain or resource before support")
        for name in ("phase", "question", "resource", "configuration"):
            if raw.get(name) in (None, ""):
                raw[name] = previous.get("initial_" + name, previous[name])
    if raw.get("status") in ("supported", "refuted") and raw.get("decision") in (None, ""):
        cc_reason = (raw.get("countercheck") or {}).get("reason") if isinstance(raw.get("countercheck"), dict) else None
        for cand in (cc_reason, raw.get("observation"), previous.get("decision")):
            if isinstance(cand, str) and cand.strip():
                raw["decision"] = cand.strip()
                break
    if isinstance(raw.get("call_chain"), dict):
        chain = dict(raw["call_chain"])
        for name in ("resource", "configuration"):
            if chain.get(name) in (None, "") and raw.get(name) not in (None, ""):
                chain[name] = previous.get("initial_" + name, raw[name])
        raw["call_chain"] = chain
    return raw, previous, unbound


_NON_ANCHOR_LINE_RE = re.compile(r"^(#|//|/\*|(?:async\s+)?def\s|class\s|import\s|from\s|fn\s|func\s)")


def _synthesize_call_chain_from_evidence(row: dict) -> dict:
    """Auto-assemble a grounded 5-edge call_chain from verified citations when the model omits call_chain."""
    from rsi_analysis.core.lifecycle import CALL_CHAIN_EDGES

    anchors: list[tuple[dict, str]] = []
    fallback_anchors: list[tuple[dict, str]] = []
    for cit in row.get("evidence") or []:
        code_lines = [ln.strip() for ln in str(cit.get("code") or "").splitlines() if ln.strip()]
        matched_in_cit = False
        fallback = None
        for ln in code_lines:
            if _NON_ANCHOR_LINE_RE.match(ln):
                continue
            if fallback is None and len(ln) >= 3:
                fallback = ln
            if behavior_line(ln):
                anchors.append((cit, ln))
                matched_in_cit = True
        if not matched_in_cit and fallback is not None:
            fallback_anchors.append((cit, fallback))
    usable = anchors or fallback_anchors
    if not usable:
        usable = [
            (cit, ln)
            for cit in row.get("evidence") or []
            for ln in (s.strip() for s in str(cit.get("code") or "").splitlines())
            if ln and not ln.startswith(("#", "//"))
        ]
    if not usable:
        raise ValueError(
            "Supported issue evidence must include at least one source line (not only empty/comment lines)"
        )
    edges = {}
    n_edges = len(CALL_CHAIN_EDGES)
    n_src = len(usable)
    obs_text = str(row.get("observation") or row.get("decision") or "")[:300]
    dec_text = str(row.get("decision") or obs_text)[:300]
    for idx, edge_name in enumerate(CALL_CHAIN_EDGES):
        src_idx = min(n_src - 1, (idx * n_src) // n_edges)
        cit, anc = usable[src_idx]
        edges[edge_name] = {
            "evidence": dict(cit),
            "anchor": anc,
            "identity": row["resource"],
            "observation": dec_text if edge_name in ("consumer", "guard") else obs_text,
        }
    return {
        "resource": row["resource"],
        "configuration": row["configuration"],
        "edges": edges,
        "missing": [],
        "status": "closed",
    }
def checked_record(sources, raw, *, issue, allow_unreferenced_na=False):
    if not isinstance(raw, dict) or raw.get("phase") not in ALL_PHASES:
        raise ValueError("Use a known lifecycle phase")
    status = raw.get("status")
    if status not in (ISSUE_STATES if issue else COVERAGE_STATES):
        raise ValueError("Use a valid issue or coverage status")
    raw, repairs = normalize_record(sources, raw)
    row = {key: raw[key] for key in ("phase", "status")}
    if repairs:
        row["protocol_repairs"] = repairs
    require_evidence = issue or status == "checked" or (status == "not_applicable" and not allow_unreferenced_na)
    row["evidence"] = citations(sources, raw.get("evidence", []), required=require_evidence)
    row["observation"] = text_field(raw.get("observation"), "observation")
    if issue:
        identifier = raw.get("id")
        if not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,31}", identifier):
            raise ValueError("Use a stable short issue ID")
        row["id"] = identifier
        for key in ("question", "resource", "configuration"):
            row[key] = text_field(raw.get(key), key)
        row["initial_question"] = text_field(raw.get("initial_question", row["question"]), "initial question")
        for key in ("resource", "configuration"):
            row["initial_" + key] = text_field(raw.get("initial_" + key, row[key]), "initial " + key)
        if "countercheck" in raw:
            check = raw["countercheck"]
            if not isinstance(check, dict) or check.get("outcome") not in ("refutes", "does_not_refute", "unresolved"):
                raise ValueError("countercheck.outcome must be refutes, does_not_refute or unresolved")
            row["countercheck"] = {"outcome": check["outcome"],
                "reason": text_field(check.get("reason"), "countercheck.reason"),
                "evidence": citations(sources, check.get("evidence"), required=True)}
            check_countercheck(row)
        if raw.get("attribution") not in (None, ""):
            attr = raw["attribution"]
            if attr not in ("introduced_by_pr", "amplified_by_pr", "pre_existing"):
                raise ValueError("attribution must be introduced_by_pr, amplified_by_pr or pre_existing")
            row["attribution"] = attr
        if raw.get("explains_symptom") not in (None, ""):
            row["explains_symptom"] = text_field(raw["explains_symptom"], "explains_symptom")
        if isinstance(raw.get("verification_hint"), dict):
            vh = raw["verification_hint"]
            clean_vh = {}
            surf = str(vh.get("surface") or "").strip().lower()
            surf_aliases = {
                "collective_control_flow": "collective_symmetry",
                "collective": "collective_symmetry",
                "comm_ledger": "collective_symmetry",
                "python_control_flow": "control_flow",
                "state_machine": "control_flow",
                "config": "config_budget",
                "kv": "kv_lifecycle",
                "http": "http_routing",
                "router": "http_routing",
                "hardware": "real_hardware_timing",
                "real_npu": "real_hardware_timing",
            }
            surf = surf_aliases.get(surf, surf)
            if surf in (
                "control_flow", "collective_symmetry", "config_budget",
                "kv_lifecycle", "http_routing", "real_hardware_timing",
            ):
                clean_vh["surface"] = surf
            if isinstance(vh.get("requires_real_hardware"), bool):
                clean_vh["requires_real_hardware"] = vh["requires_real_hardware"]
            elif isinstance(vh.get("requires_real_hardware"), str) and vh["requires_real_hardware"].strip().lower() in ("true", "false"):
                clean_vh["requires_real_hardware"] = vh["requires_real_hardware"].strip().lower() == "true"
            raw_lvls = vh.get("required_levels")
            if isinstance(raw_lvls, str):
                raw_lvls = [raw_lvls]
            if isinstance(raw_lvls, list):
                lvls = []
                for item in raw_lvls[:4]:
                    up = str(item or "").strip().upper()
                    if up in ("L1", "L2", "L3", "L4") and up not in lvls:
                        lvls.append(up)
                if lvls:
                    clean_vh["required_levels"] = lvls
            raw_ev = vh.get("required_evidence")
            if isinstance(raw_ev, str):
                raw_ev = [raw_ev]
            if isinstance(raw_ev, list):
                evs = [str(x).strip()[:64] for x in raw_ev[:6] if str(x or "").strip()]
                if evs:
                    clean_vh["required_evidence"] = evs
            if clean_vh:
                row["verification_hint"] = clean_vh
    else:
        raw_bounds = raw.get("boundaries")
        if status == "checked" and (raw_bounds is None or raw_bounds == []):
            raw_bounds = [row["observation"][:120]]
        row["boundaries"] = [text_field(entry, "boundary") for entry in
                             items(raw_bounds if raw_bounds is not None else [], "boundaries", minimum=int(status == "checked"), maximum=16)]
        if "observed_modes" in raw and raw["observed_modes"] is not None:
            modes = []
            for entry in items(raw["observed_modes"], "observed_modes", minimum=0, maximum=12):
                if isinstance(entry, str):
                    modes.append({"mode": text_field(entry, "observed_mode"), "status": "checked"})
                elif isinstance(entry, dict):
                    mode_status = entry.get("status", "checked")
                    if mode_status not in ("checked", "open", "not_applicable", "deferred"):
                        raise ValueError("observed_modes[].status must be checked, open, not_applicable or deferred")
                    item = {"mode": text_field(entry.get("mode"), "observed_modes[].mode"), "status": mode_status}
                    for opt in ("trigger", "note"):
                        if entry.get(opt) not in (None, ""):
                            item[opt] = text_field(entry[opt], f"observed_modes[].{opt}")
                    modes.append(item)
                else:
                    raise ValueError("observed_modes entries must be strings or objects")
            if modes:
                row["observed_modes"] = modes
    if status == "open":
        row["next_read"] = text_field(raw.get("next_read"), "next_read")
        if raw.get("reopen_reason") is not None:
            row["reopen_reason"] = text_field(raw["reopen_reason"], "reopen_reason")
        if "next_evidence" in raw:
            row["next_evidence"] = [canonical_reference(sources, ref)
                for ref in items(raw["next_evidence"], "next_evidence", maximum=4)]
    elif status == "blocked":
        if raw.get("next_read"):
            raise ValueError("An actionable source next_read must remain open")
        row["blocker"] = blocker(raw.get("blocker"))
    if issue and status in ("supported", "refuted"):
        row["decision"] = text_field(raw.get("decision"), "decisive behavior and its effect")
        if status == "supported":
            if raw.get("call_chain") is None:
                row["call_chain"] = _synthesize_call_chain_from_evidence(row)
                row.setdefault("protocol_repairs", []).append({"kind": "auto_assembled_call_chain"})
            else:
                row["call_chain"] = call_chain(sources, raw.get("call_chain"), require_closed=True)
                for name, edge in row["call_chain"]["edges"].items():
                    edge["evidence"]["read_id"] = raw["call_chain"]["edges"][name]["evidence"]["read_id"]
            repair = raw.get("repair")
            if isinstance(repair, dict) and repair:
                cleaned_repair = {
                    key: value for key, value in repair.items()
                    if key in ("category", "site", "anchor", "change", "rationale", "preserve") and value not in (None, "")
                }
                if cleaned_repair:
                    row["repair"] = cleaned_repair
            elif isinstance(repair, str) and repair.strip():
                row["repair"] = repair.strip()
        else:
            # A single decisive guard or selection predicate can refute the hypothesis.
            quote = align_anchor_line(
                text_field(raw.get("anchor"), "refutation anchor"),
                row["evidence"],
            )
            if not any(quote in [line.strip() for line in ref["code"].splitlines()] for ref in row["evidence"]):
                raise ValueError("Refutation anchor must quote a whole line in the current evidence")
            if re.match(r"^(#|//|/\*|(?:async\s+)?def\s|class\s|import\s|from\s|fn\s|func\s)", quote):
                raise ValueError("Refutation needs actual behavior or dispatch")
            row["anchor"] = quote
    return row


def require_original_scope(row):
    """A terminal answer must resolve the registered hypothesis, not a variant.

    Scope fields are identifiers here, not prose to classify semantically. Put
    elaborations in observations/edges and register changed conditions separately.
    """
    if row.get("status") not in ("supported", "refuted"):
        return
    changed = [name for name in ("question", "resource", "configuration")
               if " ".join(row[name].split()) !=
               " ".join(row.get("initial_" + name, row[name]).split())]
    if row.get("status") == "supported" and " ".join(row["call_chain"]["configuration"].split()) != \
            " ".join(row.get("initial_configuration", row["configuration"]).split()):
        changed.append("call_chain.configuration")
    if changed:
        raise ScopeConflict("Terminal issue changed original scope: " + ", ".join(changed) +
                         ". Copy initial_question/resource/configuration verbatim (also into call_chain.configuration); "
                         "resolve that original hypothesis first. Put elaboration in observation and register "
                         "a different configuration or mechanism under a separate issue ID.")


def bind_issue_scope(row, previous):
    for name in ("question", "resource", "configuration"):
        row["initial_" + name] = previous.get("initial_" + name, previous.get(name, row[name]))
    require_original_scope(row)


def collect_observed_modes(coverage):
    """Aggregate cross-cutting execution modes discovered across lifecycle phases."""
    ledger = {}
    for phase in LIFECYCLE_PHASES:
        row = coverage.get(phase)
        if not row:
            continue
        for entry in row.get("observed_modes") or ():
            mode_name = entry.get("mode", "").strip()
            if not mode_name:
                continue
            key = mode_name.lower()
            slot = ledger.setdefault(key, {
                "mode": mode_name,
                "triggers": [],
                "discovered_in": [],
                "checked_in": [],
                "open_in": [],
            })
            if phase not in slot["discovered_in"]:
                slot["discovered_in"].append(phase)
            trig = (entry.get("trigger") or "").strip()
            if trig and trig not in slot["triggers"]:
                slot["triggers"].append(trig)
            st = entry.get("status", "checked")
            if st == "checked" and phase not in slot["checked_in"]:
                slot["checked_in"].append(phase)
            elif st == "open" and phase not in slot["open_in"]:
                slot["open_in"].append(phase)
    return list(ledger.values())


def state_summary(issues, coverage, phases=LIFECYCLE_PHASES):
    def summary(row):
        result = {key: row[key] for key in ("status", "observation", "id", "phase", "question",
                                           "configuration", "resource", "resource_pending", "next_read", "blocker", "boundaries",
                                           "observed_modes", "attribution", "decision", "initial_question", "initial_resource",
                                           "initial_configuration", "next_evidence", "reopen_reason", "handoff_phase") if key in row}
        if "countercheck" in row:
            result["countercheck"] = {**row["countercheck"], "evidence": [
                {key: ref[key] for key in ("read_id", "start", "end")}
                for ref in row["countercheck"]["evidence"]]}
        result["evidence"] = [{key: ref[key] for key in ("read_id", "start", "end")}
                              for ref in row["evidence"]]
        return result

    active_modes = collect_observed_modes(coverage)
    return {
        "issues": [summary(row) for row in issues.values()],
        "coverage": [summary(coverage[phase]) if phase in coverage else {"phase": phase, "status": "unexamined"}
                     for phase in phases],
        **({"active_modes_ledger": active_modes} if active_modes else {}),
    }


def evidence_excerpt(sources, read_id, start, end):
    source = sources.cite({"read_id": read_id, "start": start, "end": end})
    source["read_id"] = read_id
    code = source.pop("code")
    source["lines"] = [f"{line} | {value}" for line, value in enumerate(code.split("\n"), start)]
    return source


def evidence_context(sources, issues, coverage, evidence_history):
    """Share verified source text across work items, without choosing its interpretation."""
    references = {}
    for field, records in (("issue", issues), ("phase", coverage)):
        for identifier, row in records.items():
            for ref in record_evidence(row):
                key = (ref["read_id"], ref["start"], ref["end"])
                references.setdefault(key, []).append({"kind": field, "id": identifier})
    # Previously cited guards must survive an observation being rewritten.
    for work_key, refs in evidence_history.items():
        kind, _, identifier = work_key.partition(":")
        for ref in refs:
            key = (ref["read_id"], ref["start"], ref["end"])
            owner = {"kind": kind, "id": identifier}
            if owner not in references.get(key, []):
                references.setdefault(key, []).append({**owner, "historical": True})
    shared = [{**evidence_excerpt(sources, *key), "used_by": owners}
              for key, owners in references.items()]
    index = [{"repo": name, "path": path, "windows": [
        {"read_id": rid, "start": row["start"], "end": row["end"]}
        for rid, row in repo.reads.items() if row["path"] == path]}
        for name, repo in sources.repositories.items() if name != "baseline"
        for path in sorted({row["path"] for row in repo.reads.values()})]
    return {"shared_evidence": shared, "read_index": index}


def record_evidence(row):
    return [*row.get("evidence", []), *row.get("countercheck", {}).get("evidence", []),
            *[edge["evidence"] for edge in row.get("call_chain", {}).get("edges", {}).values()
              if "evidence" in edge]]


def observation_fingerprint(value):
    """Read aliases and a differently worded empty query are not new source facts."""
    def stable(node):
        if isinstance(node, dict):
            return {key: stable(entry) for key, entry in node.items() if key != "read_id"}
        if isinstance(node, list):
            return [stable(entry) for entry in node]
        return node
    return hashlib.sha256(json.dumps(stable(value), sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def focus_evidence(sources, focus, selected, work_history, shared):
    """Restore the requested gap and cross-item updates, without interpreting source."""
    refs = []
    for entry in work_history:
        if (entry["kind"], entry.get("id")) != (focus["kind"], focus.get("id")):
            continue
        observed = entry.get("observed_evidence")
        if observed is None:
            observed = []
            for rid in entry.get("observed_read_ids", entry.get("read_ids", [])):
                repo = sources.repositories[rid.partition(":")[0]]
                window = repo.reads[rid]
                observed.append({"read_id": rid, "start": window["start"], "end": window["end"]})
        for ref in observed:
            if ref in refs:
                refs.remove(ref)
            refs.append(ref)
    requested = list(selected.get("next_evidence", []))
    for repo in sources.repositories.values():
        if repo.name == "baseline":
            continue
        for rid, window in repo.reads.items():
            if re.search(r"(?<![\w:])" + re.escape(rid) + r"(?!\w)", selected.get("next_read", "")):
                requested.append({"read_id": rid, "start": window["start"], "end": window["end"]})
    own = record_evidence(selected)
    paths = {(ref["repo"], ref["path"]) for ref in own}
    known = {(ref["read_id"], ref["start"], ref["end"]) for ref in own}
    recency = {rid: entry["call"] for entry in work_history
               for rid in entry.get("observed_read_ids", entry.get("read_ids", []))}
    related = [ref for ref in shared if (ref["repo"], ref["path"]) in paths
               and (ref["read_id"], ref["start"], ref["end"]) not in known
               and any(owner["kind"] != focus["kind"] or owner["id"] != focus.get("id")
                       for owner in ref["used_by"])]
    related.sort(key=lambda ref: recency.get(ref["read_id"], 0), reverse=True)
    distinct = []
    for ref in related:
        if any((other["repo"], other["path"]) == (ref["repo"], ref["path"])
               and other["start"] <= ref["start"] <= ref["end"] <= other["end"] for other in distinct):
            continue
        distinct.append(ref)
    def excerpts(references):
        unique = {}
        for ref in references:
            key = (ref["read_id"], ref["start"], ref["end"])
            unique[key] = evidence_excerpt(sources, *key)
        return list(unique.values())
    return {"work_reads": excerpts(refs), "requested_evidence": excerpts(requested),
            "evidence_updates": distinct}


def _coerce_evidence_list(raw_ev):
    if isinstance(raw_ev, (dict, str)):
        items_list = [raw_ev]
    elif isinstance(raw_ev, list):
        items_list = list(raw_ev)
    else:
        return []
    out = []
    for entry in items_list:
        if isinstance(entry, str):
            match = re.fullmatch(r"([\w.-]+:R[0-9]+):([0-9]+)(?:-([0-9]+))?", entry.strip())
            if match:
                rid, start, end = match.groups()
                out.append({"read_id": rid, "start": int(start), "end": int(end or start)})
        elif isinstance(entry, dict):
            out.append(entry)
    return out


def correction_record(sources, raw, error, *, effective_raw=None, previous=None):
    """Keep the rejected record, exact valid anchors, and expected schema fragment for self-repair."""
    result = {"record": raw, "error": str(error)}
    error_text = str(error)
    inspected = effective_raw if isinstance(effective_raw, dict) else raw
    if "changed original scope" in error_text and isinstance(previous, dict) and previous:
        result["required_original_scope"] = {
            "question": previous.get("initial_question", previous.get("question")),
            "resource": previous.get("initial_resource", previous.get("resource")),
            "configuration": previous.get("initial_configuration", previous.get("configuration")),
        }
        result["error"] = (
            f"{error_text} Tip: omit unchanged question/resource/configuration and omit call_chain.configuration "
            "so the controller fills them verbatim from the original issue."
        )
    if isinstance(inspected, dict) and inspected.get("status") == "supported" and "call_chain" in error_text:
        result["expected_edge_shape"] = {
            "evidence": {"read_id": "target:R1", "start": 10, "end": 20},
            "anchor": "<exact whole executable behavior line inside that evidence window>",
            "identity": "<object/field/resource transferred>",
            "observation": "<concrete behavior at this edge>",
        }
    if "reopen_reason" in error_text:
        result["expected_reopen_fields"] = {
            "reopen_reason": "<concrete reason the prior decision is incomplete>",
            "countercheck": {
                "outcome": "does_not_refute",
                "reason": "<why prior counterevidence does not settle the original scope>",
                "evidence": [{"read_id": "target:R1", "start": 10, "end": 20}],
            },
        }
    elif "countercheck" in error_text and isinstance(inspected, dict):
        expected_outcome = (
            "refutes" if inspected.get("status") == "refuted"
            else "does_not_refute" if inspected.get("status") == "supported"
            else "unresolved"
        )
        result["expected_countercheck_shape"] = {
            "outcome": expected_outcome,
            "reason": "<concrete source explanation>",
            "evidence": [{"read_id": "target:R1", "start": 10, "end": 20}],
        }
    elif "evidence" in error_text:
        result["expected_evidence_shape"] = [{"read_id": "target:R1", "start": 10, "end": 20}]
    ev_refs = _coerce_evidence_list(inspected.get("evidence")) if isinstance(inspected, dict) else []
    candidates = []
    if isinstance(inspected, dict) and inspected.get("status") == "refuted":
        for ref in ev_refs:
            try:
                canon = canonical_reference(sources, ref)
                source = sources.cite(canon)
            except (ValueError, TypeError, KeyError):
                continue
            candidates.extend({"evidence": {key: canon[key] for key in ("read_id", "start", "end")},
                               "anchor": line.strip()}
                              for line in source["code"].splitlines()
                              if behavior_line(line.strip()))
    if candidates:
        result["available_behavior_lines"] = candidates
        if "anchor" in error_text:
            result["error"] = (
                f"{error_text} Copy one exact executable line from available_behavior_lines into \"anchor\" "
                f"(for example: {candidates[0]['anchor']!r}) only if it genuinely refutes the hypothesis; otherwise keep status=\"open\"."
            )
    windows = []
    for ref in ev_refs:
        if not isinstance(ref, dict) or not isinstance(ref.get("read_id"), str):
            continue
        repo = sources.repositories.get(ref["read_id"].partition(":")[0])
        if repo is None or ref["read_id"] not in repo.reads:
            continue
        path = repo.reads[ref["read_id"]]["path"]
        for rid, window in repo.reads.items():
            candidate = {"read_id": rid, "path": path, "start": window["start"], "end": window["end"]}
            if window["path"] == path and candidate not in windows:
                windows.append(candidate)
    if windows:
        result["available_windows"] = windows
    return result


def restore_observations(sources, value):
    """Saved tool transcripts are navigation; regenerate any source text from pinned reads."""
    if isinstance(value, list):
        return [restore_observations(sources, entry) for entry in value]
    if isinstance(value, dict):
        restored = {key: restore_observations(sources, entry) for key, entry in value.items()}
        if {"read_id", "start", "end"} <= value.keys():
            restored.update(evidence_excerpt(sources, value["read_id"], value["start"], value["end"]))
            restored.pop("code", None)
        return restored
    return value


def write_checkpoint(path, value):
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = file.name
            json.dump(value, file, ensure_ascii=True)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            try:
                os.unlink(temporary)
            except OSError:
                pass


def _validate_swarm_update(task, field, row, raw, previous, target, upstream=None):
    """Confine broad review to the owner and follow-ups to their original issues."""
    if field == "coverage":
        if row["phase"] not in task["required_phases"]:
            raise ValueError("Only the assigned owner may update phase coverage")
        entry = task.get("phase_entries", {}).get(row["phase"])
        if entry and row["status"] in ("checked", "not_applicable"):
            entry_repo = upstream if task.get("primary_repo") == "upstream" and upstream is not None else target
            if not any(read["path"] == entry for read in entry_repo.reads.values()):
                repo_label = "upstream" if entry_repo is upstream else "target"
                raise ValueError(f"Inspect the assigned {repo_label} entry {entry} before closing {row['phase']}")
        return
    if task["kind"] == "handoff":
        if not previous or row["phase"] != previous["phase"]:
            raise ValueError("Resolve the supplied issue ID and phase only")
    elif row["phase"] not in task["required_phases"]:
        raise ValueError("Use an owned phase and handoff_phase for an external edge")
    destination = raw.get("handoff_phase")
    if destination is not None:
        owner = task["phase_owners"].get(destination)
        current_owner = task.get("owner", task["shard_id"])
        if not owner or owner == current_owner or row["status"] != "open":
            raise ValueError("Delegate only open issues to another assigned phase owner")
        row["handoff_phase"] = destination


def investigate(sources, model, prompt, context, inspect, *, call_limit=None, max_seconds=None,
                max_stagnant_rounds=None, checkpoint=None, resume=False, issue_claims=None):
    """The model leads discovery. The controller checks closure and preserves interruptions."""
    started = time.monotonic()
    issues, coverage, saved = {}, {}, {"issues": {}, "coverage": {}}
    repositories = sources.repositories
    fingerprints = {name: repo.commit for name, repo in repositories.items()}
    scope = {key: context.get(key) for key in ("scenario", "scope", "comparison")}
    swarm_task = context.get("swarm_task")
    shard = context.get("shard_scope")
    participant = shard or swarm_task
    if shard:
        scope["shard_scope"] = shard
    active_phases = list(context.get("active_phases") or LIFECYCLE_PHASES)
    if swarm_task and swarm_task["kind"] == "handoff":
        active_phases = []
        for seed in swarm_task["pending_issues"]:
            row = checked_record(sources, seed, issue=True)
            issues[row["id"]] = row
    required_cc = set(context.get("required_cross_cutting_phases") or ())
    symptom_text = str(context.get("symptom") or "").strip()
    histories = {}
    feedback = {}
    total_calls = calls = errors = transport_errors = 0
    tool_history = {}
    recent_inspections = deque(maxlen=12)
    stalled_issues = set()
    repeated_rounds = 0
    stagnant_rounds = 0
    rotation = WorkRotation(phases=active_phases)
    work_history = []
    evidence_history, observations, item_feedback = {}, {}, {}
    recovery_log = []
    resource_pending = set()
    repair_focus, repair_streak = None, 0
    item_repair_counts = Counter()
    assessment_focus = None
    seen_observations = {}
    seen_decisions = set()
    scope_reviews = []
    allow_unreferenced_na = context.get("investigation_mode") == "pr_diff" or bool(context.get("changed_paths"))
    is_pr_diff = context.get("investigation_mode") == "pr_diff"
    changed_runtime_paths = (
        [p for p in (context.get("changed_paths") or []) if isinstance(p, str) and _is_runtime_changed_path(p)]
        if is_pr_diff
        else []
    )
    changed_hunks = (
        [
            h for h in (context.get("changed_hunks") or [])
            if isinstance(h, dict) and isinstance(h.get("path"), str) and _is_runtime_changed_path(h["path"])
        ]
        if is_pr_diff
        else []
    )

    def _unread_changed_runtime_paths():
        if not changed_runtime_paths:
            return []
        read_paths = {
            window["path"]
            for repo in repositories.values()
            for window in repo.reads.values()
        }
        return [p for p in changed_runtime_paths if p not in read_paths]

    def _uncovered_changed_hunks():
        if not changed_hunks:
            return []
        windows_by_path = {}
        for repo in repositories.values():
            for window in repo.reads.values():
                windows_by_path.setdefault(window["path"], []).append((window["start"], window["end"]))
        uncovered = []
        for h in changed_hunks:
            p = h["path"]
            hs = int(h.get("start") or 1)
            he = int(h.get("end") or hs)
            wins = windows_by_path.get(p) or []
            if any(ws <= he + 5 and we >= max(1, hs - 5) for ws, we in wins):
                continue
            func = str(h.get("func") or "").strip()
            label = f"{p}:{hs}-{he}" + (f" ({func})" if func else "")
            uncovered.append(label)
        return uncovered

    def _changed_file_issue_counts():
        if not changed_runtime_paths:
            return {}
        counts_by_file = {}
        for row in issues.values():
            touched = set()
            for ref in record_evidence(row):
                rid = ref.get("read_id")
                for repo in repositories.values():
                    win = repo.reads.get(rid)
                    if win and win.get("path") in changed_runtime_paths:
                        touched.add(win["path"])
            for p in touched:
                counts_by_file[p] = counts_by_file.get(p, 0) + 1
        return counts_by_file

    if resume:
        with checkpoint.open(encoding="utf-8") as file:
            prior = json.load(file)
        if prior["version"] != 1 or prior["snapshots"] != fingerprints or prior["scope"] != scope:
            raise ValueError("Checkpoint must match the same source commits and analysis scope")
        # Reopen the original windows from pinned source; never trust saved source text.
        for name, windows in prior["reads"].items():
            for read_id, path, start, end in windows:
                repo = repositories[name]
                if read_id not in repo.reads:
                    read = repo.read_file(path, start, end)
                    if (read["read_id"], read["end"]) != (read_id, end):
                        raise ValueError("Checkpoint read IDs no longer match the source")
                    # Reuse only the exact range regenerated from the pinned snapshot.
                    args = {"repo": name, "path": path, "start": start, "end": end}
                    key = inspection_key({"tool": "read_file", "args": args})
                    lines = evidence_excerpt(sources, read_id, start, end)["lines"]
                    tool_history[key] = {"tool": "read_file", "repo": name, "result": {**read, "lines": lines}}
                elif (repo.reads[read_id]["path"], repo.reads[read_id]["start"], repo.reads[read_id]["end"]) != (path, start, end):
                    raise ValueError("Checkpoint initial source window no longer matches")
        recovery_log = prior.get("recovery_log", [])
        resource_pending = set(prior.get("resource_pending", []))
        for field, state in (("issues", issues), ("coverage", coverage)):
            for identifier, raw in prior[field].items():
                try:
                    row = checked_record(sources, raw, issue=field == "issues",
                                         allow_unreferenced_na=allow_unreferenced_na)
                    if field == "issues":
                        require_original_scope(row)
                except (CountercheckConflict, ScopeConflict) as error:
                    # Legacy contradictory decisions must be reassessed under their original scope.
                    scope_reviews.append((identifier, raw, error))
                    raw = {**raw, "status": "open", "next_read":
                           "Reassess the original registered scope and resolve its counterevidence."}
                    for name in ("question", "resource", "configuration"):
                        raw[name] = raw.get("initial_" + name, raw.get(name))
                    for name in ("decision", "anchor", "call_chain", "countercheck", "blocker"):
                        raw.pop(name, None)
                    row = checked_record(sources, raw, issue=True)
                if field == "issues" and identifier in resource_pending:
                    row["resource_pending"] = True
                state[identifier] = row
                if field == "issues" and participant and issue_claims is not None:
                    issue_claims.publish(participant["shard_id"], row)
                saved[field][identifier] = raw
        total_calls = prior["model_calls"]
        recent_inspections.extend(prior.get("recent_inspections", []))
        stalled_issues.update(prior.get("stalled_issues", []))
        seen_decisions.update(prior.get("seen_decisions", []))
        item_repair_counts.update(prior.get("item_repair_counts", {}))
        rotation = WorkRotation(prior.get("rotation"))
        work_history = prior.get("work_history", [])
        evidence_history = prior.get("evidence_history", {})
        observations = restore_observations(sources, prior.get("observations", {}))
        item_feedback = prior.get("item_feedback", {})
        repair_focus = prior.get("repair_focus")
        repair_streak = prior.get("repair_streak", 0)
        assessment_focus = prior.get("assessment_focus")
        for key, exchanges in prior.get("dialogue_history", {}).items():
            kind, _, identifier = key.partition(":")
            restored = deque()
            for exchange in exchanges:
                messages = []
                for message in exchange:
                    message = dict(message)
                    if message.get("role") == "user":
                        value = json.loads(message["content"])
                        message["content"] = json.dumps(restore_observations(sources, value), ensure_ascii=False)
                    messages.append(message)
                restored.append(messages)
            histories[(kind, identifier or None)] = restored
        seen_observations = {key: set(values) for key, values in prior.get("seen_observations", {}).items()}
        for identifier, raw, error in scope_reviews:
            pending = item_feedback.setdefault("issue:" + identifier, {})
            entries = pending.setdefault("update_errors", [])
            entries[:] = [entry for entry in entries if entry.get("id") != identifier]
            entries.append({"id": identifier, "kind": "issues", **correction_record(sources, raw, error)})
            if repair_focus is None:
                repair_focus = {"kind": "issue", "id": identifier, "assessment": True}
        feedback["resumed"] = True

    # Preserve progress across work items and restarts. Cache only live tool
    # replies; checkpoint transcripts are never authoritative inspection results.
    observed = set().union(*seen_observations.values())
    cited_sites = set()
    for refs in evidence_history.values():
        for ref in refs:
            repo = repositories[ref["read_id"].partition(":")[0]]
            cited_sites.add((repo.name, repo.reads[ref["read_id"]]["path"], ref["start"], ref["end"]))

    def persist(finish=None):
        if checkpoint is not None:
            write_checkpoint(checkpoint, {"version": 1, "snapshots": fingerprints, "scope": scope, **saved,
                "model_calls": total_calls, "recovery_log": recovery_log,
                "resource_pending": sorted(resource_pending),
                "recent_inspections": list(recent_inspections), "stalled_issues": sorted(stalled_issues),
                "finish": finish, "seen_decisions": sorted(seen_decisions),
                "item_repair_counts": dict(item_repair_counts),
                "rotation": rotation.snapshot(), "work_history": work_history,
                "evidence_history": evidence_history, "observations": observations,
                "item_feedback": item_feedback, "repair_focus": repair_focus, "repair_streak": repair_streak,
                "assessment_focus": assessment_focus,
                "dialogue_history": {f"{kind}:{identifier or ''}": list(history)
                                     for (kind, identifier), history in histories.items()},
                "seen_observations": {key: sorted(values) for key, values in seen_observations.items()},
                "reads": {name: [[rid, row["path"], row["start"], row["end"]] for rid, row in repo.reads.items()]
                          for name, repo in repositories.items()}})

    def _prune_superseded_update_errors():
        """Garbage-collect stale format/phase rejections already superseded by accepted ledger state."""
        for owner, pending in item_feedback.items():
            errs = pending.get("update_errors")
            if not errs:
                continue
            kept = []
            owner_phase = owner.partition(":")[2] if owner.startswith("phase:") else ""
            for entry in errs:
                ekind = entry.get("kind")
                eid = entry.get("id")
                eerr = str(entry.get("error") or "")
                if ekind == "coverage":
                    # 1. Exact phase later accepted as checked / not_applicable
                    if isinstance(eid, str) and eid in coverage and coverage[eid].get("status") in ("checked", "not_applicable"):
                        continue
                    # 2. PRDIFF-03: missing/invalid phase (`id=None` or non-phase typo) recorded while
                    #    working on `phase:<P>`, and `<P>` is now accepted as checked / not_applicable.
                    #    (Preserves foreign-shard phase claims where `eid in ALL_PHASES` and `eid != owner_phase`.)
                if ekind == "coverage":
                    all_active_cov_closed = bool(active_phases) and all(
                        coverage.get(ph, {}).get("status") in ("checked", "not_applicable")
                        for ph in active_phases
                    )
                    if all_active_cov_closed and (eid in (None, "") or eid not in ALL_PHASES):
                        continue
                    if (
                        owner_phase
                        and coverage.get(owner_phase, {}).get("status") in ("checked", "not_applicable")
                        and (eid in (None, "", owner_phase) or eid not in ALL_PHASES)
                    ):
                        continue
                elif ekind == "issues":
                    # If the issue ID is already decided (`supported` / `refuted` / `blocked`) and the error was not
                    # an unaccepted scope/reopen/countercheck dispute, it is stale.
                    if (
                        isinstance(eid, str)
                        and eid in issues
                        and issues[eid].get("status") in ("supported", "refuted", "blocked")
                        and not any(tok in eerr for tok in ("changed original scope", "Reopening a decided", "countercheck"))
                    ):
                        continue
                    # 2. Synthetic draft placeholder (`D<round>_<idx>` / `D<round>_reply`):
                    #    - If recorded under `issue:<X>` and `<X>` has now been decided, or
                    #    - If its embedded `"id"` or `"hypothesis"` / `"question"` matches an already-registered
                    #      decided issue in `issues`, garbage-collect the superseded draft!
                    if isinstance(eid, str) and re.fullmatch(r"D\d+_(?:\d+|reply)", eid) and eid not in issues:
                        owner_iss = owner.partition(":")[2] if owner.startswith("issue:") else ""
                        if owner_iss and issues.get(owner_iss, {}).get("status") in ("supported", "refuted", "blocked"):
                            continue
                        rec_obj = entry.get("record")
                        rec_text = json.dumps(rec_obj, ensure_ascii=False) if isinstance(rec_obj, dict) else str(rec_obj or "")
                        embedded_ids = [
                            m.group(1)
                            for m in re.finditer(r'"id"\s*:\s*"(?:issue:)?([A-Za-z][A-Za-z0-9_-]{0,31})"', rec_text)
                        ]
                        if any(
                            mid in issues and issues[mid].get("status") in ("supported", "refuted", "blocked")
                            for mid in embedded_ids
                        ):
                            continue
                        m_hyp = re.search(r'"(?:hypothesis|question)"\s*:\s*"([^"]{18,160})', rec_text)
                        if m_hyp:
                            needle = m_hyp.group(1).strip().lower()
                            if any(
                                needle[:24] in str(iss_row.get("question") or "").lower()
                                or needle[:24] in str(iss_row.get("initial_question") or "").lower()
                                for iss_row in issues.values()
                                if iss_row.get("status") in ("supported", "refuted", "blocked")
                            ):
                                continue
                kept.append(entry)
            pending["update_errors"] = kept

    def result(status, review=None, reason=None):
        _prune_superseded_update_errors()
        counts = Counter(row["status"] for row in issues.values())
        rows = [coverage.get(phase, {"phase": phase, "status": "unexamined"}) for phase in active_phases]
        incomplete = (any(row["status"] in ("blocked", "open", "unexamined") for row in rows)
                      or any(item.get("update_errors") for item in item_feedback.values()))
        inspected = {name: sorted({row["path"] for row in repo.reads.values()}) for name, repo in repositories.items()}
        return {
            "commit": repositories["target"].commit,
            "scope": "request_and_data_lifecycle",
            "scenario_supplied": context["scenario"] is not None,
            "snapshots": fingerprints,
            "source_inputs": {name: repo.source_info for name, repo in repositories.items()},
            "inspected_paths": inspected["target"],
            "inspected_sources": inspected,
            "source_coverage": {name: {"files_read": len(paths), "reviewed_phases": [
                row["phase"] for row in rows if row["status"] == "checked" and
                any(reference["repo"] == name for reference in row["evidence"])
            ]} for name, paths in inspected.items() if name != "baseline"},
            "model_rounds": total_calls,
            "model_usage": {"current_run": getattr(model, "usage_totals", {})},
            "run_limits": {"model_calls": call_limit, "seconds": max_seconds,
                           "tokens": None, "source_characters": None},
            "analysis_stats": {"current_run_model_calls": calls, "controller_errors": errors,
                               "transport_errors": transport_errors,
                               "current_run_repair_calls": sum(row.get("mode") == "repair"
                                   for row in (work_history[-calls:] if calls else [])),
                               "current_run_assessment_calls": sum(row.get("mode") == "assess"
                                   for row in (work_history[-calls:] if calls else []))},
            "work_history": work_history,
            "investigation_status": status,
            "review_status": "complete" if status == "converged" and not incomplete and not counts["blocked"] else "partial",
            "investigation_mode": context.get("investigation_mode", "targeted_scenario" if context.get("scenario") else "broad_blind"),
            "coverage": rows,
            **({"observed_modes_ledger": collect_observed_modes(coverage)} if collect_observed_modes(coverage) else {}),
            "issues": list(issues.values()),
            "issue_summary": {"discovered": len(issues), "decided": counts["supported"] + counts["refuted"],
                              **{state: counts[state] for state in ISSUE_STATES}},
            "findings": [{**row, "title": row["question"], "status": "runtime_unverified"}
                         for row in issues.values() if row["status"] == "supported"],
            "open_questions": [row["question"] for row in issues.values() if row["status"] in ("open", "blocked")],
            "recovery_log": recovery_log,
            "pending_corrections": [{"work_item": owner, **entry}
                for owner, pending in item_feedback.items() for entry in pending.get("update_errors", [])],
            **({"final_coverage_review": review} if review is not None else {}),
            **({"interruption_reason": reason} if reason else {}),
        }

    def _has_symptom_explanation(arguments=None) -> bool:
        if not symptom_text:
            return True
        if any(
            row["status"] in ("supported", "blocked") and bool(row.get("explains_symptom"))
            for row in issues.values()
        ):
            return True
        if isinstance(arguments, dict) and str(arguments.get("symptom_resolution") or "").strip():
            return True
        return False

    def pending_issues():
        _prune_superseded_update_errors()
        return [entry for pending in item_feedback.values() for entry in pending.get("update_errors", [])
                if entry.get("kind") == "issues"]

    def all_pending_corrections():
        _prune_superseded_update_errors()
        return [
            {"work_item": owner, **entry}
            for owner, pending in item_feedback.items()
            for entry in pending.get("update_errors", [])
        ]

    def clear_correction(field, key):
        # A valid correction can be submitted from another work item.
        # For coverage updates, also clear any prior `id=None` / invalid-phase rejections
        # stored under `phase:<key>` (PRDIFF-03) without erasing foreign-shard phase errors.
        buckets = [("current", feedback), *item_feedback.items()]
        for owner, pending in buckets:
            if "update_errors" not in pending:
                continue
            is_same_phase_owner = owner == f"phase:{key}" or (
                owner == "current" and focus.get("kind") == "phase" and focus.get("id") == key
            )
            pending["update_errors"] = [
                entry
                for entry in pending["update_errors"]
                if not (
                    entry.get("kind") == field
                    and (
                        entry.get("id") == key
                        or (
                            field == "coverage"
                            and is_same_phase_owner
                            and (entry.get("id") in (None, "") or entry.get("id") not in ALL_PHASES)
                        )
                    )
                )
            ]

    def complete(arguments):
        # Rejected submissions are never decisions. Leave unresolved corrections in
        # the report (partial review), but finish work on the accepted ledger.
        pending = [row["id"] for row in issues.values() if row["status"] == "open" and not row.get("handoff_phase")]
        unexamined = [phase for phase in active_phases
                      if phase not in coverage or coverage[phase]["status"] == "open"]
        if pending or unexamined:
            raise ValueError(f"Continue investigation. Open issues: {pending}. Open or unexamined phases: {unexamined}")
        if is_pr_diff and changed_runtime_paths:
            gated_runtime_set = set(changed_runtime_paths[:32])
            unread_changed = [p for p in _unread_changed_runtime_paths() if p in gated_runtime_set]
            near_timeout = max_seconds is not None and (time.monotonic() - started) >= max_seconds * 0.85
            if unread_changed and not near_timeout:
                raise ValueError(
                    f"Continue PR-diff investigation. Unread changed runtime file(s): {unread_changed[:12]}. "
                    "Read and audit each modified runtime file before finishing."
                )
        if is_pr_diff and 0 < len(changed_hunks) <= 32:
            uncovered_hunks = _uncovered_changed_hunks()
            near_timeout = max_seconds is not None and (time.monotonic() - started) >= max_seconds * 0.85
            if uncovered_hunks and not near_timeout:
                raise ValueError(
                    f"Continue PR-diff investigation. Uncovered modified hunk(s): {uncovered_hunks[:10]}. "
                    "Read the source around each modified hunk/function before finishing (reading a different "
                    "part of the same file does not cover an unread modified function)."
                )
        if is_pr_diff:
            near_timeout = max_seconds is not None and (time.monotonic() - started) >= max_seconds * 0.85
            if not near_timeout:
                attr_facts = (context.get("static_program_facts") or {}).get("changed_attribute_consumers") or []
                target_reads = list(repositories["target"].reads.values()) if "target" in repositories else []
                unread_cb: list[str] = []
                for entry in attr_facts:
                    if not isinstance(entry, dict):
                        continue
                    for win in entry.get("dual_consumer_windows") or []:
                        w_path = win.get("path")
                        w_start = int(win.get("start_line") or 0)
                        w_end = int(win.get("end_line") or w_start)
                        if w_path and not any(
                            r.get("path") == w_path and int(r.get("start", 0)) <= w_end and int(r.get("end", 0)) >= max(1, w_end - 30)
                            for r in target_reads
                        ):
                            label = f"{w_path}:L{w_start}-{w_end}({win.get('method')})"
                            if label not in unread_cb:
                                unread_cb.append(label)
                    for tgt in entry.get("cross_boundary_targets") or []:
                        t_path = tgt.get("path")
                        t_line = int(tgt.get("line") or 1)
                        if t_path and not any(
                            r.get("path") == t_path and int(r.get("start", 0)) <= t_line <= int(r.get("end", 0))
                            for r in target_reads
                        ):
                            label = f"{t_path}:{t_line}({tgt.get('symbol')})"
                            if label not in unread_cb:
                                unread_cb.append(label)
                if unread_cb:
                    raise ValueError(
                        f"Continue PR-diff investigation. Uninspected cross-boundary consumer/callee/peer-buffer "
                        f"target(s) from changed_attribute_consumers: {unread_cb[:6]}. Read each cited consumer tail, "
                        "native/external callee (.cu/.cpp/.py), and peer buffer allocation to compare src vs dst "
                        "stride(0), page_size, index divisor, and copy_size_bytes before finishing."
                    )
                static_facts_map = context.get("static_program_facts") or {}
                unread_hazards: list[str] = []
                undispositioned_hazards: list[str] = []
                gated_hazards: list[tuple[str, dict]] = []
                for h_key in (
                    "teardown_pairing_asymmetry",
                    "swallowed_error_on_bool_restore",
                    "asymmetric_inflight_drain",
                    "exception_resource_leaks",
                    "thread_lock_asymmetry",
                ):
                    for entry in (static_facts_map.get(h_key) or [])[:2]:
                        if isinstance(entry, dict) and entry.get("path"):
                            gated_hazards.append((h_key, entry))
                for h_key, entry in gated_hazards[:6]:
                    h_path = str(entry.get("path"))
                    h_line = int(entry.get("line") or 1)
                    fn_lbl = str(entry.get("method") or entry.get("function") or "")
                    attr_lbl = str(
                        entry.get("attribute")
                        or entry.get("container")
                        or entry.get("handle_field")
                        or entry.get("inflight_counter")
                        or ""
                    )
                    lbl = f"{h_path}:{h_line}({fn_lbl or h_key})"
                    if not any(
                        r.get("path") == h_path and int(r.get("start", 0)) <= h_line <= int(r.get("end", 0))
                        for r in target_reads
                    ):
                        if lbl not in unread_hazards:
                            unread_hazards.append(lbl)
                        continue
                    # Also require reading any pinned 1-hop callee definitions (e.g. `.abort()` vs `.clear()`)
                    missing_callee = False
                    for cdef in (entry.get("callee_definitions") or [])[:2]:
                        c_path = cdef.get("path")
                        c_start = int(cdef.get("start_line") or 1)
                        c_end = int(cdef.get("end_line") or c_start)
                        if c_path and not any(
                            r.get("path") == c_path and int(r.get("start", 0)) <= c_start + 5 and int(r.get("end", 0)) >= min(c_end, c_start + 8)
                            for r in target_reads
                        ):
                            c_lbl = f"{c_path}:{c_start}-{c_end}({cdef.get('qualified_name') or cdef.get('method')})"
                            if c_lbl not in unread_hazards:
                                unread_hazards.append(c_lbl)
                            missing_callee = True
                    if missing_callee:
                        continue
                    # Require an explicit, tightly-scoped disposition (no ±65-line neighbor accidental bypass!)
                    if total_calls < 85:
                        base_name = h_path.rsplit("/", 1)[-1]
                        tokens = [t for t in (fn_lbl, attr_lbl) if len(t) >= 4]
                        explained = False
                        for iss in issues.values():
                            for ev in (iss.get("evidence") or []) + ((iss.get("countercheck") or {}).get("evidence") or []):
                                if isinstance(ev, dict) and ev.get("path") == h_path:
                                    ev_s = int(ev.get("start") or ev.get("start_line") or 0)
                                    ev_e = int(ev.get("end") or ev.get("end_line") or ev_s)
                                    if ev_s - 20 <= h_line <= ev_e + 20:
                                        explained = True
                                        break
                            if explained:
                                break
                            blob = " ".join(str(iss.get(k) or "") for k in ("question", "observation", "decision"))
                            if base_name in blob and (not tokens or any(t in blob for t in tokens)):
                                explained = True
                                break
                        if not explained:
                            for cov in coverage.values():
                                cov_obs = str(cov.get("observation") or "")
                                if fn_lbl and len(fn_lbl) >= 5 and fn_lbl in cov_obs:
                                    explained = True
                                    break
                                for ev in cov.get("evidence") or []:
                                    if isinstance(ev, dict) and ev.get("path") == h_path:
                                        ev_s = int(ev.get("start") or ev.get("start_line") or 0)
                                        ev_e = int(ev.get("end") or ev.get("end_line") or ev_s)
                                        if ev_s - 12 <= h_line <= ev_e + 12 and (
                                            not tokens or any(t in cov_obs for t in tokens)
                                        ):
                                            explained = True
                                            break
                                if explained:
                                    break
                        if not explained and lbl not in undispositioned_hazards:
                            undispositioned_hazards.append(lbl)
                if unread_hazards:
                    raise ValueError(
                        f"Continue PR-diff investigation. Uninspected static concurrency/resource hazard site(s): "
                        f"{unread_hazards[:6]}. Read the cited line(s) and verify lock symmetry, abort/clear "
                        "teardown pairing, and exception-path handle cleanup before finishing."
                    )
                if undispositioned_hazards:
                    raise ValueError(
                        f"Continue PR-diff investigation. Undispositioned static concurrency/resource hazard site(s): "
                        f"{undispositioned_hazards[:4]}. Do not drop remaining hazard sites after finding one issue: "
                        "for each site, either record an issue (`report_discovery` -> `supported`/`blocked`/`refuted`) "
                        "or cite its read window / method name in `update_coverage` explaining why it is safe."
                    )
        unverified_cc = [
            phase for phase in required_cc
            if phase in coverage and coverage[phase]["status"] == "not_applicable" and not coverage[phase].get("evidence")
        ]
        if unverified_cc:
            raise ValueError(
                f"Required cross-cutting dimension(s) {unverified_cc} cannot be marked not_applicable without "
                "source-backed evidence verifying equivalent paths (e.g. active rank vs dummy_run, eager vs graph, step t vs t+1)."
            )
        if isinstance(arguments, list):
            arguments = {"coverage_review": arguments}
        elif arguments is True or arguments is None:
            arguments = {}
        elif not isinstance(arguments, dict):
            raise ValueError("finish must be an object, array, or true")
        if not _has_symptom_explanation(arguments):
            raise ValueError(
                "Incident attribution mode (--symptom) cannot converge until at least one supported/blocked issue "
                "includes explains_symptom explaining how it causes the reported symptom (or provide a source-verified "
                "symptom_resolution explaining why no in-tree defect accounts for it)."
            )
        raw_final = arguments.get("coverage_review")
        if raw_final is None or raw_final == []:
            # Auto-assemble final coverage review from already-verified phase coverage records
            return [
                {
                    "phase": phase,
                    "observation": text_field(coverage[phase].get("observation"), "final coverage observation"),
                }
                for phase in active_phases
            ]
        if isinstance(raw_final, dict):
            raw_final = [{"phase": k, "observation": v} for k, v in raw_final.items()]
        final = items(raw_final, "coverage_review", minimum=1, maximum=max(len(active_phases), 9))
        if any(not isinstance(row, dict) for row in final):
            raise ValueError("Final coverage_review entries must be objects")
        by_phase = {}
        for row in final:
            ph = row.get("phase")
            if ph not in active_phases or ph in by_phase:
                raise ValueError("Final coverage_review must account for each active lifecycle phase once")
            by_phase[ph] = text_field(row.get("observation"), "final coverage observation")
        for ph in active_phases:
            if ph not in by_phase:
                by_phase[ph] = text_field(coverage[ph].get("observation"), "final coverage observation")
        return [{"phase": ph, "observation": by_phase[ph]} for ph in active_phases]

    if (resume and prior.get("finish") is not None and not scope_reviews
            and not any(item.get("update_errors") for item in item_feedback.values())):
        # Revalidate saved decisions and closure against the pinned source.
        # A completed sibling must not consume more model calls on restart.
        review = complete(prior["finish"])
        return result("converged", review=review)
    persist()
    while True:
        if call_limit is not None and calls >= call_limit:
            return result("interrupted", reason="model_call_limit")
        if max_seconds is not None and time.monotonic() - started >= max_seconds:
            return result("interrupted", reason="time_limit")
        if max_stagnant_rounds is not None and stagnant_rounds >= max_stagnant_rounds:
            return result("interrupted", reason="marginal_gain_stagnation")
        if repeated_rounds >= 6:
            all_issues_decided = all(row["status"] != "open" or row.get("handoff_phase") for row in issues.values())
            all_phases_accounted = all(
                phase in coverage and coverage[phase]["status"] != "open"
                for phase in active_phases
            )
            if all_issues_decided and all_phases_accounted and _has_symptom_explanation():
                try:
                    review = complete({"coverage_review": [
                        {"phase": phase, "observation": coverage[phase]["observation"]}
                        for phase in active_phases
                    ]})
                except ValueError:
                    pass
                else:
                    persist({"coverage_review": review})
                    return result("converged", review=review)
            return result("interrupted", reason="no_new_state_or_tool_requests")
        if assessment_focus is not None:
            pending_rows = coverage if assessment_focus["kind"] == "phase" else issues
            if pending_rows.get(assessment_focus.get("id"), {}).get("status", "open") != "open":
                assessment_focus = None
        if repair_focus is not None:
            focus = {**repair_focus, "mode": "repair",
                     "instruction": "Correct the rejected response for this same work item. Preserve its hypothesis and source facts. Use the exact validation errors and valid read ranges; do not replace a failed decision with a new suspicion. Read only if evidence is actually missing."}
            repair_focus = None
        elif assessment_focus is not None:
            focus = {**assessment_focus, "mode": "assess", "assessment": True,
                     "instruction": "Assess the source just returned for this item before rotating. Submit its complete updated record: decide if the evidence settles the original question; otherwise explain the strongest counterevidence and the exact remaining edge. Further reads are allowed when genuinely needed. Do not turn absence of a decision into a new hypothesis."}
            assessment_focus = None
            repair_streak = 0
        else:
            focus = rotation.choose(copy.deepcopy(issues), copy.deepcopy(coverage))
            repair_streak = 0
        work_key = (focus["kind"], focus.get("id"))
        memory_key = f"{focus['kind']}:{focus.get('id', '')}"
        history = histories.setdefault(work_key, deque())
        payload = {**state_summary(issues, coverage, active_phases), "feedback": {
            **feedback, **item_feedback.get(memory_key, {})}, "work_item": focus,
            **evidence_context(sources, issues, coverage, evidence_history),
            "recent_source": [evidence_excerpt(sources, rid, window["start"], window["end"])
                              for name, repo in repositories.items() if name != "baseline"
                              for rid, window in repo.reads.items()],
            "work_observations": observations.get(memory_key, []),
            "recent_inspections": list(recent_inspections)}
        if focus["kind"] == "coverage_review" and all_pending_corrections():
            pending_list = all_pending_corrections()
            payload["pending_corrections"] = pending_list
            pending_ids = [
                entry.get("id") or entry.get("work_item")
                for entry in pending_list
                if entry.get("id") or entry.get("work_item")
            ]
            if pending_ids:
                focus = {
                    **focus,
                    "instruction": (
                        focus["instruction"]
                        + f" Resolve pending_corrections {pending_ids} by resubmitting each affected issue or phase coverage "
                        f"with its exact correction id/phase (e.g. {pending_ids[0]}) before or together with finish, "
                        "otherwise review_status will remain partial."
                    ),
                }
                payload["work_item"] = focus
        if participant and issue_claims is not None:
            payload["peer_issues"] = issue_claims.peers(participant["shard_id"])
        selected = coverage.get(focus.get("id"), {}) if focus["kind"] == "phase" else issues.get(focus.get("id"), {})
        payload.update(focus_evidence(sources, focus, selected, work_history, payload["shared_evidence"]))
        payload["work_evidence"] = [evidence_excerpt(sources, ref["read_id"], ref["start"], ref["end"])
                                    for ref in record_evidence(selected)]
        payload["counter_evidence"] = [evidence_excerpt(sources, ref["read_id"], ref["start"], ref["end"])
                                       for ref in selected.get("countercheck", {}).get("evidence", [])]
        if focus["kind"] == "phase":
            inv_mode = context.get("investigation_mode", "targeted_scenario" if context.get("scenario") else "broad_blind")
            if inv_mode == "broad_blind":
                active_modes = collect_observed_modes(coverage)
                current_phase = focus.get("id")
                unaccounted = [
                    m["mode"] for m in active_modes
                    if current_phase not in m["discovered_in"]
                ]
                if unaccounted:
                    payload["mode_carryover"] = {
                        "investigation_mode": "broad_blind",
                        "carryover_modes": unaccounted,
                        "instruction": (
                            "No startup command was supplied (broad_blind mode). Check whether these cross-cutting "
                            "execution modes discovered in earlier lifecycle phases have branches, state handoffs, "
                            "or cleanup/rollback interactions in this phase, and record observed_modes in coverage."
                        ),
                    }
        elif focus["kind"] == "issue":
            stalled = focus["id"] in stalled_issues
            pending_cc = (selected.get("countercheck") or {}).get("outcome")
            payload["resolution_check"] = {
                "initial_question": selected.get("initial_question"),
                "initial_resource": selected.get("initial_resource"),
                "initial_configuration": selected.get("initial_configuration"),
                "open_count": sum(r["status"] == "open" and not r.get("handoff_phase") for r in issues.values()),
                "no_new_evidence": stalled,
                "overlapping_issues": related_open_issues(issues, selected),
                **({"pending_countercheck_outcome": pending_cc} if pending_cc == "unresolved" else {}),
                "instruction": (
                    ("Previous turn added no new source reads or search observations to this issue. Reconcile existing reads or inspect the missing caller/consumer edge. "
                     if stalled else "") +
                    ("This issue currently has an unresolved countercheck: when deciding supported you MUST include countercheck(outcome='does_not_refute'), and when deciding refuted you MUST include countercheck(outcome='refutes'). "
                     if pending_cc == "unresolved" else "") +
                    "Verify both callee behavior AND all reachable callers/unpackers/consumers before deciding (a callee executing without local error does NOT refute a caller unpack mismatch, wrong output semantics, or cache-key collision). "
                    "A downstream wrapper safely discarding an extra return value without crashing does NOT refute a silently overridden caller flag/parameter or unconditional extra allocation/compute/kernel-path overhead on the hot path; treat an unjustified silent parameter/contract override as supported (or blocked with kind='runtime_evidence' if kernel overhead cannot be confirmed statically), not refuted. "
                    "When deciding supported, omit call_chain.configuration (the controller auto-fills it verbatim from initial_configuration). "
                    "If a verified guard truly rules out the mechanism end-to-end, cite a whole behavior line. "
                    "If only runtime execution can settle it, submit blocked(kind='runtime_evidence'). "
                    "Register any separate defect mechanism discovered along the way under a new issue ID.")}
        if changed_runtime_paths or changed_hunks:
            unread_changed = _unread_changed_runtime_paths()
            uncovered_hunks = _uncovered_changed_hunks()
            file_issue_counts = _changed_file_issue_counts()
            heavily_audited = [p for p, cnt in file_issue_counts.items() if cnt >= 2]
            pr_cov = {
                "changed_runtime_count": len(changed_runtime_paths),
                "unread_changed_runtime_paths": unread_changed[:12],
                "uncovered_changed_hunks": uncovered_hunks[:12],
                **({"next_uncovered_hunk": uncovered_hunks[0]} if uncovered_hunks else {}),
                "per_file_issue_counts": file_issue_counts,
            }
            if focus["kind"] == "issue":
                pr_cov["instruction"] = (
                    "Verify this issue against the changed contract, baseline, and all downstream callers/consumers. "
                    "If unread changed files or uncovered hunks remain, batch reads for them and register every independent defect mechanism under its own ID.")
            elif (unread_changed or uncovered_hunks) and heavily_audited:
                pr_cov["breadth_first_warning"] = (
                    f"File(s) {heavily_audited} already have >=2 registered issues while "
                    f"{len(unread_changed)} file(s) and {len(uncovered_hunks)} modified hunk(s) remain uncovered "
                    f"(e.g. {(uncovered_hunks or unread_changed)[:5]}). "
                    "Stop opening additional secondary issues on heavily-audited files until every modified "
                    "runtime file and hunk receives a first-pass audit."
                )
            elif unread_changed or uncovered_hunks:
                pr_cov["instruction"] = (
                    "Breadth-first PR coverage: read and audit all uncovered_changed_hunks before deep-diving "
                    "into peripheral unchanged files."
                )
            payload["pr_diff_coverage_status"] = pr_cov
        if max_seconds is not None and max_seconds > 0:
            elapsed_s = time.monotonic() - started
            if elapsed_s >= max_seconds * 0.65:
                payload["time_budget_status"] = {
                    "elapsed_seconds": round(elapsed_s, 1),
                    "remaining_seconds": round(max(0.0, max_seconds - elapsed_s), 1),
                    "open_issues": [row["id"] for row in issues.values() if row["status"] == "open"],
                    "unread_changed_runtime_paths": _unread_changed_runtime_paths()[:8],
                    "instruction": (
                        "Time budget is >65% spent. Stop expanding into peripheral unchanged files. "
                        "Prioritize auditing any remaining unread_changed_runtime_paths and deciding "
                        "all currently open issues before the time limit."
                    ),
                }
        messages = [{"role": "system", "content": prompt + "\nCurrent controller assignment is work_item in the latest user message. " +
                     "\nPrioritize this item in your next reads and updates. Other issue and coverage records are background data. Choose source locations yourself."},
                    {"role": "user", "content": json.dumps(context, ensure_ascii=True)}]
        for previous in history:
            messages.extend(previous)
        messages.append({"role": "user", "content": json.dumps(payload, ensure_ascii=True)})
        calls += 1
        total_calls += 1
        work_entry = {"call": total_calls, "kind": focus["kind"], "id": focus.get("id"),
                      "mode": focus.get("mode", "investigate"), "updated": [], "calls": [], "new_windows": 0}
        work_history.append(work_entry)
        try:
            reply = model.respond(messages)
        except KeyboardInterrupt:
            persist()
            return result("interrupted", reason="operator_interrupt")
        except ModelServiceError as error:
            transport_errors += 1
            if error.status in (400, 401, 402, 403, 404, 413, 422, 429):
                persist()
                return {**result("interrupted", reason="model_service_error"),
                        "model_error": {"http_status": error.status, "message": str(error)}}
            item_feedback[memory_key] = {**item_feedback.get(memory_key, {}), "error": str(error),
                "instruction": "Continue from the saved evidence and investigation state."}
            repeated_rounds += 1
            persist()
            continue
        except (ValueError, OSError, subprocess.TimeoutExpired) as error:
            transport_errors += 1
            feedback = {**item_feedback.get(memory_key, {}), "error": str(error),
                        "instruction": "Continue from the saved evidence and investigation state."}
            item_feedback[memory_key] = feedback
            feedback = {}
            repeated_rounds += 1
            persist()
            continue

        feedback = {"update_errors": list(item_feedback.get(memory_key, {}).get("update_errors", []))}
        previous_errors = errors
        changed = False
        state_changed = False
        issue_advanced = False
        fresh_reads = False
        known_reads = {rid for repo in repositories.values() for rid in repo.reads}
        reads_before = sum(len(repo.reads) for repo in repositories.values())
        action = None
        registered_discovery = False
        try:
            action = decode_action(reply)
            updates = action.get("updates", {})
            if not isinstance(updates, dict) or updates.keys() - saved.keys():
                raise ValueError("updates may contain only issues and coverage")
            for field, state in (("issues", issues), ("coverage", coverage)):
                for index, original in enumerate(items(updates.get(field, []), field, maximum=16)):
                    raw = original
                    discovery = field == "issues" and isinstance(raw, dict) and "hypothesis" in raw
                    fallback_id = f"D{total_calls}_{index + 1}"
                    try:
                        if field == "issues" and isinstance(raw, dict):
                            if (
                                not discovery
                                and raw.get("id") in (None, "")
                                and focus["kind"] == "issue"
                                and focus.get("id") in issues
                            ):
                                raw = {**raw, "id": focus["id"]}
                            if discovery and not raw.get("id"):
                                # Stable across retries, independent of ordering or worker rotation.
                                digest = hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest()
                                raw = {**raw, "id": "D" + digest[:12]}
                            raw, scope_owner, unbound = prepare_issue(raw, focus, issues, active_phases)
                            if discovery and scope_owner:
                                normalized, _ = normalize_record(sources, raw)
                                prior = saved[field].get(raw["id"], {})
                                if all(prior.get(k) == v for k, v in normalized.items()):
                                    # Retrying a failed tool batch can repeat its accepted discovery.
                                    # Acknowledge it without advancing coverage or resetting stagnation.
                                    registered_discovery = True
                                    continue
                                raise ValueError("Use a new discovery ID or update the existing issue by status")
                        elif field == "coverage" and isinstance(raw, dict):
                            raw = dict(raw)
                            _expand_flat_nested_helpers(raw)
                            if (
                                raw.get("phase") in (None, "")
                                and focus["kind"] == "phase"
                                and focus.get("id") in active_phases
                            ):
                                raw["phase"] = focus["id"]
                            if raw.get("status") in (None, "") and isinstance(raw.get("blocker"), dict):
                                raw["status"] = "blocked"
                            _lift_or_inherit_evidence(raw, coverage.get(raw.get("phase"), {}))
                        row = checked_record(
                            sources, raw, issue=field == "issues",
                            allow_unreferenced_na=allow_unreferenced_na,
                        )
                        key = row["id"] if field == "issues" else row["phase"]
                        previous = state.get(key, {})
                        if shard and field == "coverage" and row["phase"] not in active_phases:
                            owner = shard["phase_owners"].get(row["phase"])
                            raise ValueError(f"{row['phase']} belongs to {owner}. Only update {active_phases}")
                        if swarm_task:
                            _validate_swarm_update(
                                swarm_task, field, row, raw, previous,
                                repositories["target"], repositories.get("upstream"),
                            )
                        if field == "issues":
                            needs_pr_attr = is_pr_diff and (
                                row["status"] == "supported"
                                or (
                                    row["status"] == "blocked"
                                    and (row.get("blocker") or {}).get("kind") == "runtime_evidence"
                                )
                            )
                            if needs_pr_attr and not row.get("attribution"):
                                if previous.get("attribution") in ("introduced_by_pr", "amplified_by_pr", "pre_existing"):
                                    row["attribution"] = previous["attribution"]
                                    raw = {**raw, "attribution": previous["attribution"]}
                                else:
                                    raise ValueError(
                                        "In PR diff mode, supported and runtime_evidence-blocked issues must specify attribution: "
                                        "introduced_by_pr, amplified_by_pr or pre_existing"
                                    )
                            if previous.get("status") in ("supported", "refuted") and row["status"] == "open":
                                if not row.get("reopen_reason") or not raw.get("countercheck"):
                                    raise ValueError("Reopening a decided hypothesis needs reopen_reason and an explicit countercheck under the original scope")
                            bind_issue_scope(row, scope_owner)
                            if previous.get("countercheck") and "countercheck" not in row:
                                row["countercheck"] = previous["countercheck"]
                                check_countercheck(row)
                            if (focus["kind"] == "issue" and focus.get("assessment") and key == focus.get("id")
                                    and row["status"] == "open" and "countercheck" not in row):
                                raise ValueError("An open issue assessment needs countercheck with source evidence, outcome and reason; explain the remaining edge in next_read")
                        # Rephrasing the same question does not count as new evidence.
                        previous_evidence = {(ref["repo"], ref["path"], ref["start"], ref["end"])
                                             for ref in record_evidence(previous)}
                        new_evidence = {(ref["repo"], ref["path"], ref["start"], ref["end"])
                                        for ref in record_evidence(row)}
                        record_delta = (previous.get("status") != row["status"] or
                                        bool(new_evidence - previous_evidence) or
                                        previous.get("blocker") != row.get("blocker"))
                        if field == "issues" and not previous:
                            owner = duplicate_owner(issues, row)
                            if owner:
                                alias = {"submitted": key, "reuse": owner}
                                work_entry.setdefault("duplicate_issues", []).append(alias)
                                feedback.setdefault("duplicate_issues", []).append(alias)
                                clear_correction(field, key)
                                registered_discovery |= discovery
                                continue
                        if field == "issues" and participant and issue_claims is not None:
                            peer = issue_claims.publish(participant["shard_id"], row)
                            if peer:
                                work_entry.setdefault("shared_with", []).append(peer)
                                clear_correction(field, key)
                                registered_discovery |= discovery
                                continue
                        # Cycling through previously seen states or alternating
                        # the same citations cannot keep an investigation alive.
                        signature = observation_fingerprint([field, key, row["status"],
                                                             sorted(new_evidence),
                                                             (row.get("blocker") or {}).get("kind")])
                        record_delta = record_delta and signature not in seen_decisions
                        seen_decisions.add(signature)
                        # Preserve independent leads, but minting IDs on already
                        # cited sites cannot indefinitely reset the no-progress guard.
                        opening = field == "issues" and not previous and row["status"] == "open"
                        if opening and issues and not new_evidence - cited_sites:
                            record_delta = False
                        cited_sites.update(new_evidence)
                        if field == "issues" and record_delta:
                            stalled_issues.discard(key)
                            issue_advanced |= focus["kind"] == "issue" and key == focus["id"]
                        changed |= record_delta
                        state_changed |= record_delta
                        normalized, _ = normalize_record(sources, raw)
                        if field == "issues":
                            registered_discovery |= discovery
                            if unbound:
                                resource_pending.add(key)
                                row["resource_pending"] = True
                            else:
                                resource_pending.discard(key)
                        state[key] = row
                        if field == "issues":
                            normalized.update({"initial_" + name: row["initial_" + name]
                                               for name in ("question", "resource", "configuration")})
                            if row.get("countercheck"):
                                normalized["countercheck"] = {**row["countercheck"], "evidence": [
                                    {name: ref[name] for name in ("read_id", "start", "end")}
                                    for ref in row["countercheck"]["evidence"]]}
                        saved[field][key] = normalized
                        if row.get("protocol_repairs"):
                            work_entry.setdefault("protocol_repairs", []).extend(row["protocol_repairs"])
                        record_key = f"{'issue' if field == 'issues' else 'phase'}:{key}"
                        known = evidence_history.setdefault(record_key, [])
                        for ref in record_evidence(row):
                            citation = {name: ref[name] for name in ("read_id", "start", "end")}
                            if citation not in known:
                                known.append(citation)
                        work_entry["updated"].append({"kind": field, "id": key, "status": row["status"]})
                        clear_correction(field, key)
                    except (ValueError, TypeError, KeyError) as error:
                        errors += 1
                        previous_id = raw.get("id" if field == "issues" else "phase") if isinstance(raw, dict) else None
                        if field == "issues":
                            if not isinstance(previous_id, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,31}", previous_id):
                                previous_id = fallback_id
                            recovery_log.append({"round": total_calls, "id": previous_id,
                                                 "record": original, "error": str(error)})
                        elif field == "coverage" and previous_id in (None, "") and focus["kind"] == "phase" and focus.get("id"):
                            previous_id = focus["id"]
                        feedback["update_errors"] = [entry for entry in feedback["update_errors"]
                            if not (entry.get("kind") == field and entry.get("id") == previous_id)]
                        feedback["update_errors"].append({"id": previous_id, "kind": field,
                            **correction_record(sources, original, error, effective_raw=raw,
                                                previous=state.get(previous_id) if field == "issues" else None)})
            focus_state = issues if focus["kind"] == "issue" else coverage
            if (focus.get("assessment") and focus["kind"] in ("issue", "phase")
                    and not (registered_discovery and focus["kind"] == "phase")
                    and focus_state.get(focus.get("id"), {}).get("status", "open") == "open"
                    and not any(
                        row["kind"] == ("issues" if focus["kind"] == "issue" else "coverage")
                        and row["id"] == focus["id"] for row in work_entry["updated"])):
                raise ValueError("An issue assessment or phase assessment must submit a complete update for " + focus["id"] +
                    " before more source requests. Decide only if justified; otherwise keep open, explain the strongest counterevidence and the remaining discriminating edge.")
            if action.get("call_error"):
                raise ValueError(action["call_error"])
            calls_requested = items(action.get("calls", []), "calls", maximum=6)
            if calls_requested:
                work_entry["calls"] = [call.get("tool") for call in calls_requested if isinstance(call, dict)]
                feedback["results"] = []
                read_refs = []
                for call in calls_requested:
                    key = inspection_key(call)
                    cached = key in tool_history
                    if cached:
                        response = tool_history[key]
                        work_entry["cache_hits"] = work_entry.get("cache_hits", 0) + 1
                    else:
                        response = inspect(call)
                    refs = observed_reads(sources, response)
                    read_refs.extend(ref for ref in refs if ref not in read_refs)
                    if not cached and key and not failed_inspection(response):
                        tool_history[key] = response
                        recent_inspections.append({"owner": memory_key, "tool": call["tool"],
                            "args": call["args"], "reads": [r["read_id"] for r in refs]})
                    if "tool_error" not in response:
                        seen = seen_observations.setdefault(memory_key, set())
                        if refs and response.get("tool") in ("read_file", "get_evidence"):
                            # Aliases and recovery may wrap the same immutable source differently.
                            signature = observation_fingerprint([
                                (ref["read_id"].partition(":")[0], sources.cite(ref)["path"],
                                 ref["start"], ref["end"]) for ref in refs])
                        else:
                            signature = observation_fingerprint(response)
                        if signature not in seen:
                            work_entry["new_observations"] = work_entry.get("new_observations", 0) + 1
                            fresh_reads |= bool(refs)
                            seen.add(signature)
                        if signature not in observed:
                            changed = True
                            observed.add(signature)
                        else:
                            work_entry["repeated_results"] = work_entry.get("repeated_results", 0) + 1
                    feedback["results"].append(response)
                    if "tool_error" in response:
                        errors += 1
                        feedback.setdefault("tool_errors", []).append({"call": call, "error": response["tool_error"]})
                # Keep successful source/search replies with their assigned work item.
                # Rotation and malformed subsequent replies must not erase these facts.
                recent = observations.setdefault(memory_key, [])
                if work_entry.get("new_observations") or feedback.get("tool_errors"):
                    recent.append(feedback["results"])
                work_entry["observed_evidence"] = read_refs
                work_entry["observed_read_ids"] = list(dict.fromkeys(ref["read_id"] for ref in read_refs))
                # One bounded assessment after source retrieval. Its own reads
                # cannot recursively claim another assessment slot.
                if (fresh_reads and focus["kind"] in ("phase", "issue")
                        and not focus.get("assessment") and assessment_focus is None):
                    assessment_focus = {key: value for key, value in focus.items()
                                        if key in ("kind", "id")}
            if (errors == previous_errors and registered_discovery and feedback.get("update_errors")):
                # Clear synthetic no-id discovery placeholders (D<round>_<idx>) once a subsequent
                # turn validly registers a discovery.
                feedback["update_errors"] = [
                    entry for entry in feedback["update_errors"]
                    if not re.fullmatch(r"D\d+_\d+", str(entry.get("id") or ""))
                ]
            if "finish" in action:
                if feedback.get("update_errors"):
                    # Preserve the current turn too. A valid finish returns before
                    # the normal end-of-round checkpoint and feedback update.
                    item_feedback[memory_key] = {"update_errors": feedback["update_errors"]}
                if calls_requested:
                    feedback["finish_deferred"] = (
                        "Executed the requested source calls first; review the returned results and submit finish "
                        "without calls once all items are decided."
                    )
                else:
                    if isinstance(action["finish"], dict) and isinstance(action["finish"].get("dismiss_pending_ids"), list):
                        for did in action["finish"]["dismiss_pending_ids"]:
                            if isinstance(did, str) and re.fullmatch(r"D\d+_(?:\d+|reply)", did.strip()) and did.strip() not in issues:
                                clear_correction("issues", did.strip())
                    near_timeout = max_seconds is not None and (time.monotonic() - started) >= max_seconds * 0.85
                    has_remaining_budget = (call_limit is None or calls < call_limit) and not near_timeout
                    unresolved_pending = [
                        entry for entry in all_pending_corrections()
                        if (
                            (entry.get("kind") == "issues" and entry.get("id") and entry.get("id") not in issues)
                            or (
                                entry.get("kind") == "coverage"
                                and (entry.get("id") in (None, "") or entry.get("id") in active_phases)
                            )
                        )
                    ]
                    if (
                        focus["kind"] == "coverage_review"
                        and unresolved_pending
                        and has_remaining_budget
                        and item_repair_counts["coverage_review:pending_gate"] < 2
                    ):
                        item_repair_counts["coverage_review:pending_gate"] += 1
                        pend_ids = [entry.get("id") or entry.get("work_item") for entry in unresolved_pending]
                        raise ValueError(
                            f"Continue investigation. Unresolved pending_corrections {pend_ids} must be flushed "
                            f"before finishing: resubmit each valid finding/coverage using id/phase={pend_ids[0]!r} "
                            "(including phase, question, status, observation, and evidence), or mark a discarded draft as "
                            "status='refuted' with source anchor and evidence."
                        )
                    review = complete(action["finish"])
                    persist(action["finish"])
                    return result("converged", review=review)
            if not updates and not calls_requested:
                raise ValueError("Return updates, source calls, or a final coverage review")
        except RECOVERABLE + (AttributeError,) as error:
            errors += 1
            feedback["error"] = str(error)
            feedback["rejected_reply"] = reply
            if action is None and isinstance(reply, str):
                content = _unwrap_json_envelope(reply)
                # A broken envelope never authorizes actions or a decision.
                if re.search(r"""\b(?:hypothesis|question|issues?)\b["']?\s*:\s*(?!\s*\[\s*\])""", content, re.I):
                    # If the broken payload explicitly updates an ALREADY-REGISTERED issue ID
                    # (e.g. `"id": "Dc234c6e55c56"`), bind the correction directly to that real ID
                    # rather than minting an orphaned `D<round>_reply` zombie ID!
                    matched_ids = [
                        m.group(1)
                        for m in re.finditer(r'"id"\s*:\s*"([A-Za-z][A-Za-z0-9_-]{0,31})"', content)
                        if m.group(1) in issues
                    ]
                    identifier = matched_ids[0] if matched_ids else f"D{total_calls}_reply"
                    feedback["update_errors"] = [
                        e for e in feedback["update_errors"]
                        if not (e.get("kind") == "issues" and e.get("id") == identifier)
                    ]
                    entry = {"id": identifier, "kind": "issues", "record": content,
                             "error": f"{error}. Resubmit the affected issue with id {identifier}."}
                    feedback["update_errors"].append(entry)
                    recovery_log.append({"round": total_calls, **entry})
                elif content:
                    recovery_log.append({"round": total_calls, "record": content, "error": str(error)})
        work_entry["new_windows"] = sum(len(repo.reads) for repo in repositories.values()) - reads_before
        work_entry["read_ids"] = [rid for repo in repositories.values() for rid in repo.reads if rid not in known_reads]
        # Old rejections remain available for correction but do not consume
        # another repair turn every time their owner is scheduled.
        # An incomplete-coverage gate during `coverage_review` ("Continue PR-diff investigation...")
        # requires further exploration and allows registering new issues — it must NOT force
        # `mode="repair"` ("do not replace a failed decision with a new suspicion").
        is_coverage_continue_gate = (
            focus["kind"] == "coverage_review"
            and not feedback.get("update_errors")
            and str(feedback.get("error", "")).startswith("Continue ")
        )
        has_validation_error = (
            not is_coverage_continue_gate
            and (
                errors > previous_errors
                or (focus.get("mode") == "repair" and bool(feedback.get("update_errors")))
            )
        )
        if focus["kind"] == "issue" and not has_validation_error:
            advanced_now = issue_advanced or fresh_reads or bool(work_entry.get("new_observations"))
            work_entry["issue_advanced"] = advanced_now
            if advanced_now:
                stalled_issues.discard(focus["id"])
            elif issues[focus["id"]]["status"] == "open":
                stalled_issues.add(focus["id"])
        open_work_count = (
            sum(1 for row in issues.values() if row.get("status") == "open" and not row.get("handoff_phase"))
            + sum(1 for phase in active_phases if coverage.get(phase, {}).get("status", "open") == "open")
        )
        # Isolate per-item repair retries so a single item's schema repair streak
        # cannot exhaust the global repeated_rounds budget while other open items remain.
        if changed:
            repeated_rounds = 0
        elif not (focus.get("mode") == "repair" and has_validation_error and open_work_count > 1):
            repeated_rounds += 1
        stagnant_rounds = 0 if state_changed else stagnant_rounds + 1
        if repeated_rounds >= 2:
            if open_work_count == 0 and not has_validation_error:
                feedback["progress_hint"] = (
                    "All lifecycle phases and issues are already accounted for. If no genuinely new unread path "
                    "or concrete issue remains, submit finish with coverage_review and without calls to converge cleanly."
                )
            else:
                feedback["progress_hint"] = "Reconcile the known evidence for this item or inspect a genuinely new edge. Read aliases and repeated empty searches are not progress; do not invent an external blocker."
        elif stagnant_rounds >= 8 and (max_stagnant_rounds is None or stagnant_rounds >= max(4, max_stagnant_rounds // 2)):
            feedback["convergence_self_check"] = (
                f"{stagnant_rounds} consecutive calls elapsed without a new issue, status transition, or new cited evidence. "
                "Decide yourself whether there is still a genuinely unread critical path to inspect; if static evidence has "
                "reached its ceiling for an open issue, mark it blocked(kind='runtime_evidence') with a concrete dynamic "
                "verification next_action, mark accounted phases checked, and submit finish."
            )
        if not has_validation_error and not feedback.get("update_errors"):
            history.append([{"role": "assistant", "content": reply},
                            {"role": "user", "content": json.dumps(feedback, ensure_ascii=True)}])
        item_feedback[memory_key] = {key: value for key, value in feedback.items() if key != "results"}
        if has_validation_error and repair_streak < 2 and item_repair_counts[memory_key] < 6:
            repair_focus = {key: value for key, value in focus.items() if key != "mode"}
            repair_streak += 1
            item_repair_counts[memory_key] += 1
        elif has_validation_error:
            # An assessment must not extend a failed item's repair allowance.
            assessment_focus = None
            if item_repair_counts[memory_key] >= 6:
                item_feedback[memory_key]["repair_hint"] = (
                    "Repeated validation failures on this item. Fix the exact field cited in update_errors "
                    "or submit a valid open record with a concrete next_read instead of retrying the same rejected shape."
                )
        elif work_entry["updated"]:
            item_repair_counts[memory_key] = 0
        feedback = {}
        persist()
