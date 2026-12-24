"""Pack source once on the wire; keep full evidence in controller state."""

import json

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
        "Update an existing registered issue status (open, supported, refuted, or blocked).",
        {
            "id": {"type": "string"},
            "status": {"type": "string", "enum": ["open", "supported", "refuted", "blocked"]},
            "observation": {"type": "string"},
            "evidence": _EVIDENCE_LIST_PARAM,
            "decision": {"type": "string", "description": "Required for supported or refuted."},
            "attribution": {"type": "string", "enum": ["introduced_by_pr", "amplified_by_pr", "pre_existing"]},
            "explains_symptom": {"type": "string"},
            "next_read": {"type": "string", "description": "Required when keeping status open."},
            "anchor": {"type": "string", "description": "Exact executable source line refuting the hypothesis (required for refuted)."},
            "resource": {"type": "string"},
            "configuration": {"type": "string"},
            "question": {"type": "string"},
            "phase": {"type": "string", "enum": list(ALL_PHASES)},
            "handoff_phase": {"type": "string", "enum": list(ALL_PHASES)},
            "countercheck": {"type": "object"},
            "blocker": {"type": "object"},
            "call_chain": {"type": "object"},
            "repair": {"type": "string"},
            "reopen_reason": {"type": "string"},
            "verification_hint": {"type": "object"},
        },
        required=["id", "status", "evidence"],
    ),
    _fn_tool(
        "update_coverage",
        "Update investigation coverage status for a lifecycle phase.",
        {
            "phase": {"type": "string", "enum": list(ALL_PHASES)},
            "status": {"type": "string", "enum": ["open", "checked", "not_applicable", "blocked"]},
            "observation": {"type": "string"},
            "evidence": _EVIDENCE_LIST_PARAM,
            "next_read": {"type": "string"},
            "blocker": {"type": "object"},
            "boundaries": {"anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "string"}]},
            "observed_modes": {"type": "array", "items": {"type": "string"}},
        },
        required=["phase", "status", "observation"],
    ),
    _fn_tool(
        "finish_review",
        "Submit final coverage review once all phases and issues are settled.",
        {
            "coverage_review": {"type": "array", "items": {"type": "object"}},
            "symptom_resolution": {"type": "string"},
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

    # Smart truncation: keep last max_history_turns turns + all repair turns.
    # For short conversations this is a no-op; for deep analyses it caps O(N²) growth.
    keep_from = max(0, len(all_turns) - max_history_turns)
    history = [
        (entry, value)
        for i, (entry, value, is_repair) in enumerate(all_turns)
        if i >= keep_from or is_repair
    ]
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
