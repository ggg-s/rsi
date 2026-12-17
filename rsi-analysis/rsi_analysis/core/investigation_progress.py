"""Identify repeated work within a pinned investigation without deciding any finding."""

import json
import re


def open_claim(row):
    """Only fold presentation variants of an undecided claim. Preserve new investigative leads."""
    if row.get("status") != "open" or any(row.get(k) for k in (
            "handoff_phase", "countercheck", "reopen_reason", "next_evidence", "verification_hint",
            "attribution", "explains_symptom")):
        return None
    question = row.get("question", "")
    if not question or any(row.get("initial_" + k, row.get(k)) != row.get(k)
                           for k in ("question", "resource", "configuration")):
        return None
    # A compact discovery uses its hypothesis as the provisional resource.
    title = re.sub(r"[?？。]+$", "", question).strip()
    if question.endswith(("?", "？")):
        title = title.removeprefix("是否").removesuffix("吗").strip()
    if not title:
        return None
    resource = row.get("resource")
    return (row.get("phase"), title, title if resource == question else resource,
            row.get("configuration"), row.get("observation"), row.get("next_read"))


def evidence_sites(row):
    return {(ev.get("repo") or "target", ev["path"], ev["start"], ev["end"])
            for ev in row.get("evidence") or [] if ev.get("path")
            and isinstance(ev.get("start"), int) and isinstance(ev.get("end"), int)}


def duplicate_owner(issues, row):
    if row["id"] in issues:
        return None
    claim = open_claim(row)
    sites = evidence_sites(row)
    if claim and sites:
        for key, peer in issues.items():
            if open_claim(peer) == claim and sites == evidence_sites(peer):
                return key
    return None


def related_open_issues(issues, selected):
    """Offer overlapping leads for joint checking without deciding they are duplicates."""
    sites = evidence_sites(selected)
    return [key for key, row in issues.items()
            if row is not selected and row["status"] == "open" and not row.get("handoff_phase")
            and any((repo, path) == (other, file) and start <= right and left <= end
                    for repo, path, start, end in sites
                    for other, file, left, right in evidence_sites(row))]


_SOURCE = ("read_file", "find_definitions", "find_references", "search_code", "list_files")
_DEFAULTS = {
    "find_definitions": {"prefix": "", "read_matches": 0},
    "find_references": {"prefix": ""},
    "search_code": {"prefix": "", "whole_word": False},
    "list_files": {"contains": ""},
    "read_change": {"offset": 0},
    "list_changes": {"contains": "", "offset": 0},
    "analyze_static_facts": {"repo_name": "target"},
}


def inspection_key(call):
    """Mirror run_tool defaults. Never rewrite search terms, source ranges or snapshots."""
    if not isinstance(call, dict) or not isinstance(call.get("args"), dict):
        return None
    name = call.get("tool")
    if name not in (*_SOURCE, "get_evidence", "read_change", "list_changes", "analyze_static_facts"):
        return None
    args = {**_DEFAULTS.get(name, {}), **call["args"]}
    if name in _SOURCE:
        args.setdefault("repo", "target")
        for key in ("start", "end", "center", "read_matches"):
            value = args.get(key)
            if isinstance(value, str) and value.strip().isdecimal():
                args[key] = int(value)
    return json.dumps([name, args], sort_keys=True, ensure_ascii=False)


def failed_inspection(response):
    if "tool_error" in response:
        return True
    # repo=both wraps each repository's own tool response.
    if response.get("repo") == "both":
        return any(failed_inspection(part) for part in response["result"].values())
    result = response.get("result")
    return isinstance(result, dict) and any("error" in read for read in result.get("reads", []))
