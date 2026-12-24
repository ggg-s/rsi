"""Pack source once on the wire; keep full evidence in controller state."""

from __future__ import annotations

import json
import re

from rsi_analysis.core.lifecycle import ALL_PHASES


CITATION_SCHEMA = {"type": "object", "properties": {
    "read_id": {"type": "string"}, "start": {"type": "integer", "minimum": 1},
    "end": {"type": "integer", "minimum": 1}},
    "required": ["read_id", "start", "end"], "additionalProperties": False}
CITATION_ITEM_SCHEMA = {"anyOf": [CITATION_SCHEMA, {"type": "string"}]}
EVIDENCE_SCHEMA = {"type": "array", "items": CITATION_ITEM_SCHEMA, "maxItems": 16}
COUNTERCHECK_SCHEMA = {"type": "object", "properties": {
    "outcome": {"type": "string", "enum": ["refutes", "does_not_refute", "unresolved"]},
    "reason": {"type": "string"}, "evidence": {"anyOf": [{**EVIDENCE_SCHEMA, "minItems": 1}, CITATION_SCHEMA, {"type": "string"}]}},
    "required": ["outcome", "reason", "evidence"], "additionalProperties": False}
VERIFICATION_HINT_SCHEMA = {"type": "object", "properties": {
    "surface": {"type": "string", "enum": [
        "control_flow", "collective_symmetry", "config_budget",
        "kv_lifecycle", "http_routing", "real_hardware_timing"]},
    "requires_real_hardware": {"type": "boolean"},
    "required_levels": {"type": "array", "items": {"type": "string", "enum": ["L1", "L2", "L3", "L4"]}, "maxItems": 4},
    "required_evidence": {"type": "array", "items": {"type": "string"}, "maxItems": 6}},
    "additionalProperties": False}
RECORD_FIELDS = {
    "phase": {"type": "string", "enum": list(ALL_PHASES)},
    **{key: {"type": "string"} for key in (
        "id", "question", "title", "resource", "configuration", "trigger", "observation", "impact",
        "initial_question", "initial_resource", "initial_configuration",
        "next_read", "next_step", "todo", "decision", "conclusion", "summary", "anchor", "reopen_reason")},
    "anchor_line": {"type": "integer", "minimum": 1},
    "evidence": {"anyOf": [EVIDENCE_SCHEMA, CITATION_SCHEMA, {"type": "string"}]},
    "next_evidence": {**EVIDENCE_SCHEMA, "maxItems": 4},
    "boundaries": {"anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "string"}]},
    "countercheck": COUNTERCHECK_SCHEMA, "blocker": {"type": "object"}, "call_chain": {"type": "object"},
}
DISCOVERY_SCHEMA = {
    "type": "object",
    "properties": {
        **{key: {"type": "string"} for key in ("hypothesis", "trigger", "impact", "id", "resource")},
        "phase": RECORD_FIELDS["phase"],
        "evidence": {"anyOf": [{**EVIDENCE_SCHEMA, "minItems": 1}, CITATION_SCHEMA, {"type": "string"}]},
    },
    "required": ["hypothesis", "trigger", "evidence", "impact"],
    "additionalProperties": False,
}
ISSUE_SCHEMA = {"type": "object", "properties": {**RECORD_FIELDS,
    "handoff_phase": {"type": "string", "enum": list(ALL_PHASES)},
    "attribution": {"type": "string", "enum": ["introduced_by_pr", "amplified_by_pr", "pre_existing"]},
    "explains_symptom": {"type": "string"},
    "repair": {"type": ["object", "string"]},
    "verification_hint": VERIFICATION_HINT_SCHEMA,
    "status": {"type": "string", "enum": ["open", "supported", "refuted", "blocked"]}},
    "required": ["id", "status", "evidence"],
    "allOf": [
        {"if": {"properties": {"status": {"const": "supported"}}}, "then": {"required": ["decision", "call_chain"]}},
        {"if": {"properties": {"status": {"const": "refuted"}}}, "then": {"required": ["decision", "anchor"]}},
        {"if": {"properties": {"status": {"const": "blocked"}}}, "then": {"required": ["blocker"]}},
    ], "additionalProperties": False}
COVERAGE_SCHEMA = {"type": "object", "properties": {**RECORD_FIELDS,
    "observed_modes": {"type": "array"},
    "status": {"type": "string", "enum": ["open", "checked", "not_applicable", "blocked"]}},
    "required": ["phase", "status", "observation"],
    "allOf": [
        {"if": {"properties": {"status": {"const": "open"}}}, "then": {"required": ["next_read"]}},
        {"if": {"properties": {"status": {"const": "checked"}}}, "then": {"required": ["evidence"]}},
        {"if": {"properties": {"status": {"const": "blocked"}}}, "then": {"required": ["blocker"]}},
    ], "additionalProperties": False}


INVESTIGATION_TOOL = {
    "type": "function",
    "function": {
        "name": "investigation_step",
        "description": "Register discoveries, update known issues, inspect source or submit a final review.",
        "parameters": {
            "type": "object",
            "properties": {
                "updates": {"type": "object", "properties": {
                    "issues": {"type": "array", "items": {"anyOf": [DISCOVERY_SCHEMA, ISSUE_SCHEMA]}},
                    "coverage": {"type": "array", "items": COVERAGE_SCHEMA},
                }, "additionalProperties": False},
                "calls": {"type": "array", "maxItems": 6, "items": {
                    "type": "object", "properties": {
                        "tool": {"type": "string", "enum": [
                            "list_files", "read_file", "search_code", "find_references", "find_definitions",
                            "get_evidence", "list_changes", "read_change", "get_analysis_methods",
                            "search_community_fixes", "read_community_fix", "propose_analysis_method"]},
                        "args": {"type": "object", "properties": {
                            "repo": {"type": "string", "enum": ["target", "upstream", "both"]},
                            **{key: {"type": "string"} for key in (
                                "path", "query", "prefix", "symbol", "contains", "read_id", "phase",
                                "repository", "topic", "method_id", "expected_revision")},
                            **{key: {"type": "integer", "minimum": 1} for key in (
                                "start", "end", "center", "number", "page")},
                            "offset": {"type": "integer", "minimum": 0},
                            "read_matches": {"type": "integer", "enum": [0, 1, 2]},
                            "whole_word": {"type": "boolean"},
                            "paths": {"type": "array", "items": {"type": "string"}},
                            "refinement": {"type": "object"},
                            "evidence": {"type": "array", "items": {"type": "object"}},
                        }, "additionalProperties": False}},
                    "required": ["tool", "args"], "additionalProperties": False}},
                "finish": {"anyOf": [
                    {"type": "boolean"},
                    {"type": "array", "items": {"type": "object"}},
                    {"type": "object", "properties": {
                        "coverage_review": {"type": "array", "items": {"type": "object"}},
                        "symptom_resolution": {"type": "string"}},
                     "additionalProperties": False},
                ]},
            }, "additionalProperties": False,
        },
    },
}

NATIVE_SOURCE_TOOL_NAMES = frozenset({
    "list_files", "read_file", "search_code", "find_references", "find_definitions",
    "get_evidence", "list_changes", "read_change", "get_analysis_methods",
    "search_community_fixes", "read_community_fix", "propose_analysis_method",
    "analyze_static_facts",
})

_EVIDENCE_LIST_PARAM = {
    "anyOf": [
        {
            "type": "array",
            "description": "Pinned source citations, e.g. ['target:R3:20-25'] or [{'read_id':'target:R3','start':20,'end':25}].",
            "items": CITATION_ITEM_SCHEMA,
        },
        CITATION_SCHEMA,
        {"type": "string"},
    ],
}


def _fn_tool(name, description, properties, required=None):
    schema = {"type": "object", "properties": properties}
    if required:
        schema["required"] = list(required)
    return {"type": "function", "function": {"name": name, "description": description, "parameters": schema}}


NATIVE_INVESTIGATION_TOOLS = [
    _fn_tool(
        "read_file",
        "Read numbered source lines from a repository file.",
        {
            "repo": {"type": "string", "enum": ["target", "upstream"]},
            "path": {"type": "string"},
            "start": {"type": "integer", "minimum": 1},
            "end": {"type": "integer", "minimum": 1},
            "center": {"type": "integer", "minimum": 1},
        },
        required=["repo", "path"],
    ),
    _fn_tool(
        "search_code",
        "Search literal text across a repository.",
        {
            "repo": {"type": "string", "enum": ["target", "upstream", "both"]},
            "query": {"type": "string"},
            "prefix": {"type": "string"},
            "whole_word": {"type": "boolean"},
            "page": {"type": "integer", "minimum": 1},
        },
        required=["repo", "query"],
    ),
    _fn_tool(
        "list_files",
        "List repository files matching optional prefix or substring.",
        {
            "repo": {"type": "string", "enum": ["target", "upstream", "both"]},
            "prefix": {"type": "string"},
            "contains": {"type": "string"},
            "page": {"type": "integer", "minimum": 1},
        },
        required=["repo"],
    ),
    _fn_tool(
        "find_references",
        "Find references to a symbol across a repository.",
        {
            "repo": {"type": "string", "enum": ["target", "upstream", "both"]},
            "symbol": {"type": "string"},
            "prefix": {"type": "string"},
            "page": {"type": "integer", "minimum": 1},
        },
        required=["repo", "symbol"],
    ),
    _fn_tool(
        "find_definitions",
        "Find definitions of a symbol (e.g. 'Scheduler.schedule', never 'def schedule').",
        {
            "repo": {"type": "string", "enum": ["target", "upstream", "both"]},
            "symbol": {"type": "string"},
            "prefix": {"type": "string"},
            "read_matches": {"type": "integer", "enum": [0, 1, 2]},
        },
        required=["repo", "symbol"],
    ),
    _fn_tool(
        "get_evidence",
        "Recover source lines from an already opened read_id window.",
        {
            "read_id": {"type": "string"},
            "start": {"type": "integer", "minimum": 1},
            "end": {"type": "integer", "minimum": 1},
        },
        required=["read_id", "start", "end"],
    ),
    _fn_tool(
        "list_changes",
        "List files changed in the PR diff.",
        {
            "prefix": {"type": "string"},
            "page": {"type": "integer", "minimum": 1},
        },
    ),
    _fn_tool(
        "read_change",
        "Read unified diff hunks for a changed file.",
        {
            "path": {"type": "string"},
            "offset": {"type": "integer", "minimum": 0},
        },
        required=["path"],
    ),
    _fn_tool(
        "analyze_static_facts",
        "Run deterministic AST static program analysis on 1-20 repository Python paths.",
        {
            "paths": {"type": "array", "items": {"type": "string"}},
            "repo_name": {"type": "string", "enum": ["target", "upstream"]},
        },
        required=["paths"],
    ),
    _fn_tool(
        "report_discovery",
        "Register a new stability suspicion immediately (controller assigns ID and keeps it open).",
        {
            "hypothesis": {"type": "string", "description": "Concrete stability problem naming the affected resource."},
            "trigger": {"type": "string", "description": "Configuration or runtime trigger condition."},
            "evidence": _EVIDENCE_LIST_PARAM,
            "impact": {"type": "string", "description": "User-visible crash, hang, corruption, or leak."},
            "phase": {"type": "string", "enum": list(ALL_PHASES)},
            "resource": {"type": "string"},
        },
        required=["hypothesis", "trigger", "evidence", "impact"],
    ),
    _fn_tool(
        "update_issue",
        "Update an existing registered issue (flat parameters; controller auto-synthesizes call_chain from evidence).",
        {
            "id": {"type": "string", "description": "Issue ID (auto-inherited if omitted while focused on an issue)."},
            "status": {"type": "string", "enum": ["open", "supported", "refuted", "blocked"]},
            "observation": {"type": "string"},
            "evidence": _EVIDENCE_LIST_PARAM,
            "decision": {"type": "string", "description": "Required for supported or refuted."},
            "anchor_line": {
                "type": "integer",
                "minimum": 1,
                "description": "1-based line number inside cited evidence refuting the hypothesis (preferred over copying code into anchor).",
            },
            "anchor": {"type": "string", "description": "Optional fallback exact source line if anchor_line is omitted."},
            "attribution": {"type": "string", "enum": ["introduced_by_pr", "amplified_by_pr", "pre_existing"]},
            "explains_symptom": {"type": "string"},
            "next_read": {"type": "string", "description": "Required when keeping status open."},
            "countercheck_outcome": {"type": "string", "enum": ["refutes", "does_not_refute", "unresolved"]},
            "countercheck_reason": {"type": "string"},
            "countercheck_evidence": _EVIDENCE_LIST_PARAM,
            "blocker_kind": {"type": "string", "enum": ["missing_source", "missing_configuration", "runtime_evidence"]},
            "blocker_missing": {"type": "string"},
            "blocker_next_action": {"type": "string"},
            "resource": {"type": "string"},
            "configuration": {"type": "string"},
            "question": {"type": "string"},
            "phase": {"type": "string", "enum": list(ALL_PHASES)},
            "handoff_phase": {"type": "string", "enum": list(ALL_PHASES)},
            "repair": {"type": "string"},
            "reopen_reason": {"type": "string"},
            "verification_hint": VERIFICATION_HINT_SCHEMA,
        },
        required=["id"],
    ),
    _fn_tool(
        "update_coverage",
        "Update investigation coverage status for a lifecycle phase (phase auto-inherited when focused on that phase).",
        {
            "phase": {"type": "string", "enum": list(ALL_PHASES)},
            "status": {"type": "string", "enum": ["open", "checked", "not_applicable", "blocked"]},
            "observation": {"type": "string"},
            "evidence": _EVIDENCE_LIST_PARAM,
            "next_read": {"type": "string"},
            "blocker_kind": {"type": "string", "enum": ["missing_source", "missing_configuration", "runtime_evidence"]},
            "blocker_missing": {"type": "string"},
            "blocker_next_action": {"type": "string"},
            "boundaries": {"anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "string"}]},
            "observed_modes": {"type": "array", "items": {"type": "string"}},
        },
        required=["status", "observation"],
    ),
    _fn_tool(
        "finish_review",
        "Complete the investigation once all phases and issues are settled (controller auto-assembles phase summaries if coverage_review is omitted).",
        {
            "coverage_review": {"type": "array", "items": {"type": "object"}},
            "symptom_resolution": {"type": "string"},
            "dismiss_pending_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Synthetic draft IDs (D<round>_*) confirmed redundant or superseded by registered issues.",
            },
        },
    ),
]


def compact_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def compact_messages(messages, max_history_turns=24):
    """Deduplicate source and smart-truncate old dialogue turns to cap token growth.

    Source (source_text) is always retained in full via source_delivery deduplication.
    Investigation state (issues[], coverage[]) is always present in the latest work_item.
    Old dialogue turns beyond max_history_turns are dropped EXCEPT repair turns that
    contain validation errors (error / update_errors / tool_errors), which are always
    kept so the model can avoid repeating the same schema mistake.
    """
    original_size = sum(len(message["content"]) for message in messages)
    stats = {"original_characters": original_size, "sent_characters": original_size}
    if not messages:
        return messages, stats
    try:
        payload = json.loads(messages[-1]["content"])
    except (ValueError, TypeError):
        return messages, stats
    if not isinstance(payload, dict) or "work_item" not in payload:
        return messages, stats

    blocks = []

    def collect(value):
        if isinstance(value, list):
            for entry in value:
                collect(entry)
        elif isinstance(value, dict):
            if {"read_id", "path", "start", "end", "lines"} <= value.keys():
                blocks.append(value)
            for entry in value.values():
                if isinstance(entry, (list, dict)):
                    collect(entry)

    # Field order affects presentation only; every supplied window is retained.
    for field in ("requested_evidence", "counter_evidence", "evidence_updates", "work_evidence", "work_observations",
                  "work_reads", "recent_source", "shared_evidence"):
        entries = payload.get(field, [])
        collect(list(reversed(entries)) if field != "work_evidence" else entries)

    # Collect full history with metadata before filtering.
    all_turns = []
    for message in messages[2:-1]:
        entry = dict(message)
        try:
            value = json.loads(message["content"])
        except (ValueError, TypeError):
            value = None
        if value is not None and message["role"] == "user":
            collect(value)
        # Mark user turns that carry validation errors so we can always retain them.
        is_repair = (
            value is not None
            and isinstance(value, dict)
            and message["role"] == "user"
            and any(value.get(k) for k in ("error", "update_errors", "tool_errors"))
        )
        all_turns.append((entry, value, is_repair))

    # Smart truncation: keep last max_history_turns turns + all repair pairs (preserving
    # atomic [assistant, user] pairs so two user turns are never adjacent on the wire).
    keep_from = max(0, len(all_turns) - max_history_turns)
    if keep_from % 2 == 1 and keep_from > 0:
        keep_from -= 1
    keep_indices = set(range(keep_from, len(all_turns)))
    for i, (_entry, _val, is_repair) in enumerate(all_turns):
        if is_repair:
            keep_indices.add(i)
            if i > 0 and all_turns[i - 1][0].get("role") == "assistant":
                keep_indices.add(i - 1)
    history = [(all_turns[i][0], all_turns[i][1]) for i in sorted(keep_indices)]
    truncated = len(all_turns) - len(history)
    if truncated:
        stats["truncated_history_turns"] = truncated

    selected = {}
    for block in blocks:
        repo = block.get("repo", block["read_id"].partition(":")[0])
        new_lines = [((repo, block["path"], number), line)
                     for number, line in enumerate(block["lines"], block["start"])
                     if (repo, block["path"], number) not in selected]
        for key, line in new_lines:
            selected[key] = line

    files = {}
    for (repo, path, number), line in sorted(selected.items()):
        files.setdefault((repo, path), []).append(line)
    for block in blocks:
        block.pop("lines")
        block.pop("code", None)
        block["source_text"] = "included"
    payload["source_text"] = [{"repo": repo, "path": path, "lines": lines}
                              for (repo, path), lines in files.items()]
    included_characters = sum(len(line) for line in selected.values())
    payload["source_delivery"] = {
        "instruction": "All supplied source text is pooled once by repo/path and numbered line, including historical tool results. Read IDs and ranges remain valid. Early dialogue turns beyond the recent window may be omitted to control context size; source and investigation state are never truncated. The latest work_item is authoritative.",
        "source_character_budget": None,
        "included_source_characters": included_characters,
    }
    # Place stable pooled source before volatile per-turn keys to improve provider prefix caching.
    volatile_keys = ("work_item", "feedback", "resolution_check")
    ordered_payload = {}
    for key in ("source_delivery", "source_text"):
        if key in payload:
            ordered_payload[key] = payload[key]
    for key, value in payload.items():
        if key not in ordered_payload and key not in volatile_keys:
            ordered_payload[key] = value
    for key in volatile_keys:
        if key in payload:
            ordered_payload[key] = payload[key]
    payload = ordered_payload
    packed = [dict(message) for message in messages[:min(2, len(messages) - 1)]]
    for message in packed:
        if message["role"] == "user":
            try:
                message["content"] = compact_json(json.loads(message["content"]))
            except ValueError:
                pass
    for entry, value in history:
        if value is not None:
            entry["content"] = compact_json(value)
        packed.append(entry)
    packed.append({"role": "user", "content": compact_json(payload)})
    stats.update(sent_characters=sum(len(message["content"]) for message in packed),
                 included_source_characters=included_characters)
    return packed, stats


_NATIVE_TOOL_GUIDE_BLOCK = """Native Tool Calling Protocol (strictly use tool_calls; never emit raw JSON prose in message content):
- Batch up to 6 source inspection tool calls (`read_file`, `search_code`, `list_files`, `find_references`, `find_definitions`, `get_evidence`, `list_changes`, `read_change`, `analyze_static_facts`) alongside state update tool calls (`report_discovery`, `update_issue`, `update_coverage`) in the same turn.
- Source tool parameter rules: `search_code(repo, query, prefix?)`, `list_files(repo, contains?, prefix?)`, `find_references(repo, symbol, prefix?)`, `find_definitions(repo, symbol, prefix?, read_matches=0|1|2)` (use `Scheduler.schedule`, never `'def schedule'`), `read_file(repo='target'|'upstream', path, start, end)` (never `repo='both'`), `get_evidence(read_id, start, end)` (no `repo` arg), `list_changes()` / `read_change(path, offset?)`, plus `get_analysis_methods`, `search_community_fixes`, `read_community_fix` when enabled.
- Register new suspicions via `report_discovery(hypothesis, trigger, impact, evidence=['target:R3:20-25'], phase?, resource?)`.
- Update issues via flat `update_issue(id, status, observation, evidence=['target:R3:20-25'], ...)`:
  * NEVER hand-write `call_chain` — the controller deterministically assembles the 5-edge `call_chain` from your cited `evidence`!
  * For `status='refuted'`, pass `decision` and integer `anchor_line` (e.g. `anchor_line=14`, a 1-based executable line number inside your cited `evidence`) instead of copying raw code strings with quotes!
  * For `status='supported'`, pass `decision`, `resource`, `attribution` (in PR diff mode), and `evidence` covering the trigger, broken contract, and consumer.
  * For counterchecks or blockers, use flat fields `countercheck_outcome` (`'refutes'|'does_not_refute'|'unresolved'`), `countercheck_reason`, `countercheck_evidence`, or `blocker_kind` (`'missing_source'|'missing_configuration'|'runtime_evidence'`), `blocker_missing`, `blocker_next_action`."""


def adapt_prompt_for_native_tools(system_content: str) -> str:
    """Replace legacy monolithic-JSON output instructions/examples in converge.md with flat native tool rules."""
    text = system_content.replace(
        "Output one JSON object.",
        "Invoke the provided native tools via tool_calls for all source reads, discoveries, updates, and completion (never emit raw JSON envelopes in assistant text).",
    )
    text = text.replace(
        "Return one complete JSON object even when you submit updates and calls together. Avoid adding a\nsecond JSON object after the first.",
        "You may emit multiple native tool calls in one turn (for example, source reads together with report_discovery / update_issue / update_coverage).",
    )
    text = re.sub(
        r"Reply shape:\n.*?(?=\n- open:)",
        _NATIVE_TOOL_GUIDE_BLOCK,
        text,
        count=1,
        flags=re.DOTALL,
    )
    text = re.sub(
        r'Coverage record:\n\{"phase":"scheduling".*?"evidence":\["upstream:R5:18-25"\]\}',
        'Coverage update: call `update_coverage(phase="scheduling", status="checked", observation="说明正常路径、实际交接及异常分支分别检查到什么", evidence=["upstream:R5:18-25"])` (phase is optional when focused on that phase).',
        text,
        count=1,
        flags=re.DOTALL,
    )
    text = re.sub(
        r'submit:\n\{"finish":\{"coverage_review":\[\{"phase":"ingress","observation":"[^"]*"\}\]\}\}\nInclude one review observation for each supplied phase, including blocked or excluded scope\.',
        'call `finish_review()` (the controller auto-assembles final phase summaries from your accepted coverage records; if any synthetic pending draft ID like `D12_reply` was already superseded by your registered issues, pass `dismiss_pending_ids=["D12_reply"]`).',
        text,
        count=1,
        flags=re.DOTALL,
    )
    return text


def _action_to_wire_tool_pair(assistant_content: str, user_fb_content: str | None, turn_idx: int):
    """Convert one historical [assistant_json, user_feedback] pair into OpenAI [assistant(tool_calls), tool*]."""
    try:
        parsed = json.loads(assistant_content)
    except (ValueError, TypeError):
        return None
    if not isinstance(parsed, dict):
        return None
    fb = {}
    if isinstance(user_fb_content, str):
        try:
            loaded_fb = json.loads(user_fb_content)
            if isinstance(loaded_fb, dict):
                fb = loaded_fb
        except (ValueError, TypeError):
            fb = {}

    tool_calls = []
    tool_results = []
    results_list = fb.get("results") if isinstance(fb.get("results"), list) else []

    raw_calls = parsed.get("calls") if isinstance(parsed.get("calls"), list) else []
    for idx, c in enumerate(raw_calls):
        if not isinstance(c, dict) or not isinstance(c.get("tool"), str):
            continue
        cid = f"call_{turn_idx}_{len(tool_calls)}"
        tool_calls.append({
            "id": cid,
            "type": "function",
            "function": {"name": c["tool"], "arguments": compact_json(c.get("args") or {})},
        })
        res_payload = results_list[idx] if idx < len(results_list) else {"ok": True}
        tool_results.append({"role": "tool", "tool_call_id": cid, "content": compact_json(res_payload)})

    updates = parsed.get("updates") if isinstance(parsed.get("updates"), dict) else {}
    for iss in (updates.get("issues") or []) if isinstance(updates.get("issues"), list) else []:
        if not isinstance(iss, dict):
            continue
        cid = f"call_{turn_idx}_{len(tool_calls)}"
        tname = "report_discovery" if "hypothesis" in iss else "update_issue"
        # Strip nested call_chain from historical wire examples so in-context history stays 100% flat!
        flat_iss = {k: v for k, v in iss.items() if k != "call_chain"}
        if isinstance(flat_iss.get("repair"), dict):
            flat_iss["repair"] = compact_json(flat_iss["repair"])
        tool_calls.append({
            "id": cid,
            "type": "function",
            "function": {"name": tname, "arguments": compact_json(flat_iss)},
        })
        tool_results.append({"role": "tool", "tool_call_id": cid, "content": '{"ok":true}'})

    for cov in (updates.get("coverage") or []) if isinstance(updates.get("coverage"), list) else []:
        if not isinstance(cov, dict):
            continue
        cid = f"call_{turn_idx}_{len(tool_calls)}"
        tool_calls.append({
            "id": cid,
            "type": "function",
            "function": {"name": "update_coverage", "arguments": compact_json(cov)},
        })
        tool_results.append({"role": "tool", "tool_call_id": cid, "content": '{"ok":true}'})

    if "finish" in parsed:
        cid = f"call_{turn_idx}_{len(tool_calls)}"
        fin_val = parsed["finish"] if isinstance(parsed["finish"], dict) else {}
        tool_calls.append({
            "id": cid,
            "type": "function",
            "function": {"name": "finish_review", "arguments": compact_json(fin_val)},
        })
        tool_results.append({"role": "tool", "tool_call_id": cid, "content": '{"ok":true}'})

    if not tool_calls:
        return None

    extra_fb = {k: v for k, v in fb.items() if k != "results" and v not in (None, [], {}, "")}
    if extra_fb and tool_results:
        last_res = json.loads(tool_results[-1]["content"])
        if isinstance(last_res, dict):
            last_res["controller_feedback"] = extra_fb
            tool_results[-1]["content"] = compact_json(last_res)

    return [{"role": "assistant", "content": None, "tool_calls": tool_calls}, *tool_results]


def project_messages_to_native_tool_wire(messages: list[dict]) -> list[dict]:
    """Project system prompt + historical [assistant_json, user_feedback] turns onto pure OpenAI tool_calls wire messages."""
    if not messages:
        return messages
    projected = [dict(messages[0])]
    if projected[0].get("role") == "system" and isinstance(projected[0].get("content"), str):
        projected[0]["content"] = adapt_prompt_for_native_tools(projected[0]["content"])
    if len(messages) == 1:
        return projected
    if len(messages) == 2:
        projected.append(dict(messages[1]))
        return projected

    projected.append(dict(messages[1]))
    i = 2
    end_hist = len(messages) - 1
    while i < end_hist:
        cur = messages[i]
        if cur.get("role") == "assistant":
            nxt = messages[i + 1] if (i + 1 < end_hist and messages[i + 1].get("role") == "user") else None
            converted = _action_to_wire_tool_pair(
                cur.get("content", ""),
                nxt.get("content") if nxt is not None else None,
                turn_idx=i,
            )
            if converted is not None:
                projected.extend(converted)
                i += 2 if nxt is not None else 1
                continue
        projected.append(dict(cur))
        i += 1
    projected.append(dict(messages[-1]))
    return projected
