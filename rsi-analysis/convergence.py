"""Follow reliability hypotheses until the model can account for remaining evidence gaps."""

import json
import os
import re
import subprocess
import tempfile
import time
from collections import Counter, deque

from lifecycle import LIFECYCLE_PHASES, call_chain, items, text_field


ISSUE_STATES = ("open", "supported", "refuted", "blocked")
COVERAGE_STATES = ("open", "checked", "not_applicable", "blocked")
BLOCKERS = ("missing_source", "missing_configuration", "runtime_evidence")
SOURCE_READS = ("read_file", "find_definitions", "find_references", "search_code", "list_files")
RECOVERABLE = (ValueError, TypeError, KeyError, OSError, subprocess.TimeoutExpired)


def citations(sources, value, *, required=False):
    return [{"read_id": ref["read_id"], **sources.cite(ref)}
            for ref in items(value, "evidence", minimum=int(required), maximum=8)]


def blocker(value):
    if not isinstance(value, dict) or value.get("kind") not in BLOCKERS:
        raise ValueError("blocker.kind must be missing_source, missing_configuration or runtime_evidence")
    return {key: text_field(value.get(key), f"blocker.{key}")
            for key in ("kind", "missing", "why_unavailable", "attempted", "next_action")}


def checked_record(sources, raw, *, issue):
    if not isinstance(raw, dict) or raw.get("phase") not in LIFECYCLE_PHASES:
        raise ValueError("Use a known lifecycle phase")
    status = raw.get("status")
    if status not in (ISSUE_STATES if issue else COVERAGE_STATES):
        raise ValueError("Use a valid issue or coverage status")
    row = {key: raw[key] for key in ("phase", "status")}
    row["evidence"] = citations(sources, raw.get("evidence", []), required=issue or status in ("checked", "not_applicable"))
    row["observation"] = text_field(raw.get("observation"), "observation")
    if issue:
        identifier = raw.get("id")
        if not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,31}", identifier):
            raise ValueError("Use a stable short issue ID")
        row["id"] = identifier
        for key in ("question", "resource", "configuration"):
            row[key] = text_field(raw.get(key), key)
    else:
        row["boundaries"] = [text_field(entry, "boundary") for entry in
                             items(raw.get("boundaries", []), "boundaries", minimum=int(status == "checked"), maximum=16)]
    if status == "open":
        row["next_read"] = text_field(raw.get("next_read"), "next_read")
    elif status == "blocked":
        if raw.get("next_read"):
            raise ValueError("An actionable source next_read must remain open")
        row["blocker"] = blocker(raw.get("blocker"))
    if issue and status in ("supported", "refuted"):
        row["decision"] = text_field(raw.get("decision"), "decisive behavior and its effect")
        if status == "supported":
            row["call_chain"] = call_chain(sources, raw.get("call_chain"), require_closed=True)
        else:
            # A single decisive guard or selection predicate can refute the hypothesis.
            quote = text_field(raw.get("anchor"), "refutation anchor")
            if not any(quote in [line.strip() for line in ref["code"].splitlines()] for ref in row["evidence"]):
                raise ValueError("Refutation anchor must quote a whole line in the current evidence")
            if re.match(r"^(#|//|/\*|(?:async\s+)?def\s|class\s|import\s|from\s|fn\s|func\s)", quote):
                raise ValueError("Refutation needs actual behavior or dispatch")
            row["anchor"] = quote
    return row


def state_summary(issues, coverage):
    def summary(row):
        result = {key: row[key] for key in ("status", "observation", "id", "phase", "question",
                                           "configuration", "resource", "next_read", "blocker", "boundaries",
                                           "decision") if key in row}
        result["evidence"] = [{key: ref[key] for key in ("repo", "path", "read_id", "start", "end")}
                              for ref in row["evidence"]]
        return result

    return {
        "issues": [summary(row) for row in issues.values()],
        "coverage": [summary(coverage[phase]) if phase in coverage else {"phase": phase, "status": "unexamined"}
                     for phase in LIFECYCLE_PHASES],
    }


def evidence_excerpt(sources, read_id, start, end):
    source = sources.cite({"read_id": read_id, "start": start, "end": end})
    source["read_id"] = read_id
    code = source.pop("code")
    source["lines"] = [f"{line} | {value}" for line, value in enumerate(code.split("\n"), start)]
    return source


def write_checkpoint(path, value):
    if path is None:
        return
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = file.name
        try:
            json.dump(value, file, ensure_ascii=True)
            file.flush()
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)


def investigate(sources, model, prompt, context, inspect, *, call_limit=None, max_seconds=None,
                checkpoint=None, resume=False):
    """The model leads discovery. The controller checks closure and preserves interruptions."""
    started = time.monotonic()
    issues, coverage, saved = {}, {}, {"issues": {}, "coverage": {}}
    repositories = sources.repositories
    fingerprints = {name: repo.commit for name, repo in repositories.items()}
    scope = {key: context.get(key) for key in ("scenario", "scope", "comparison")}
    history = deque(maxlen=2)
    feedback = {}
    total_calls = calls = errors = 0
    tool_history = {}
    repeated_rounds = 0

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
                elif (repo.reads[read_id]["path"], repo.reads[read_id]["start"], repo.reads[read_id]["end"]) != (path, start, end):
                    raise ValueError("Checkpoint initial source window no longer matches")
        for field, state in (("issues", issues), ("coverage", coverage)):
            for identifier, raw in prior[field].items():
                state[identifier] = checked_record(sources, raw, issue=field == "issues")
                saved[field][identifier] = raw
        total_calls = prior["model_calls"]
        feedback["resumed"] = True

    def persist():
        if checkpoint is not None:
            write_checkpoint(checkpoint, {"version": 1, "snapshots": fingerprints, "scope": scope, **saved,
                "model_calls": total_calls,
                "reads": {name: [[rid, row["path"], row["start"], row["end"]] for rid, row in repo.reads.items()]
                          for name, repo in repositories.items()}})

    def result(status, review=None, reason=None):
        counts = Counter(row["status"] for row in issues.values())
        rows = [coverage.get(phase, {"phase": phase, "status": "unexamined"}) for phase in LIFECYCLE_PHASES]
        incomplete = any(row["status"] in ("blocked", "open", "unexamined") for row in rows)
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
            "analysis_stats": {"current_run_model_calls": calls, "controller_errors": errors},
            "investigation_status": status,
            "review_status": "complete" if status == "converged" and not incomplete and not counts["blocked"] else "partial",
            "coverage": rows,
            "issues": list(issues.values()),
            "issue_summary": {"discovered": len(issues), "decided": counts["supported"] + counts["refuted"],
                              **{state: counts[state] for state in ISSUE_STATES}},
            "findings": [{**row, "title": row["question"], "status": "runtime_unverified"}
                         for row in issues.values() if row["status"] == "supported"],
            "open_questions": [row["question"] for row in issues.values() if row["status"] in ("open", "blocked")],
            **({"final_coverage_review": review} if review is not None else {}),
            **({"interruption_reason": reason} if reason else {}),
        }

    def complete(arguments):
        pending = [row["id"] for row in issues.values() if row["status"] == "open"]
        unexamined = [phase for phase in LIFECYCLE_PHASES
                      if phase not in coverage or coverage[phase]["status"] == "open"]
        if pending or unexamined:
            raise ValueError(f"Continue investigation. Open issues: {pending}. Open or unexamined phases: {unexamined}")
        final = items(arguments.get("coverage_review"), "coverage_review", minimum=len(LIFECYCLE_PHASES),
                      maximum=len(LIFECYCLE_PHASES))
        if any(not isinstance(row, dict) for row in final) or {row.get("phase") for row in final} != set(LIFECYCLE_PHASES):
            raise ValueError("Final coverage_review must account for each lifecycle phase once")
        return [{"phase": row["phase"], "observation": text_field(row.get("observation"), "final coverage observation")}
                for row in final]

    persist()
    while True:
        if call_limit is not None and calls >= call_limit:
            return result("interrupted", reason="model_call_limit")
        if max_seconds is not None and time.monotonic() - started >= max_seconds:
            return result("interrupted", reason="time_limit")
        if repeated_rounds >= 6:
            return result("interrupted", reason="no_new_state_or_tool_requests")
        payload = {**state_summary(issues, coverage), "feedback": feedback}
        messages = [{"role": "system", "content": prompt},
                    {"role": "user", "content": json.dumps(context, ensure_ascii=True)}]
        for previous in history:
            messages.extend(previous)
        messages.append({"role": "user", "content": json.dumps(payload, ensure_ascii=True)})
        calls += 1
        total_calls += 1
        try:
            reply = model.respond(messages)
        except KeyboardInterrupt:
            persist()
            return result("interrupted", reason="operator_interrupt")
        except (ValueError, OSError, subprocess.TimeoutExpired) as error:
            errors += 1
            feedback = {"error": str(error)[:500], "instruction": "Continue from the saved evidence and investigation state."}
            repeated_rounds += 1
            persist()
            continue

        feedback = {}
        changed = False
        try:
            action = json.loads(reply)
            if not isinstance(action, dict):
                raise ValueError("Return one JSON object")
            updates = action.get("updates", {})
            if not isinstance(updates, dict) or updates.keys() - saved.keys():
                raise ValueError("updates may contain only issues and coverage")
            for field, state in (("issues", issues), ("coverage", coverage)):
                for raw in items(updates.get(field, []), field, maximum=16):
                    try:
                        row = checked_record(sources, raw, issue=field == "issues")
                        key = row["id"] if field == "issues" else row["phase"]
                        changed |= state.get(key) != row
                        state[key], saved[field][key] = row, raw
                    except (ValueError, TypeError, KeyError) as error:
                        errors += 1
                        previous_id = (raw.get("id") or raw.get("phase")) if isinstance(raw, dict) else None
                        feedback.setdefault("update_errors", []).append({"id": previous_id, "error": str(error)[:500]})
            calls_requested = items(action.get("calls", []), "calls", maximum=6)
            if calls_requested:
                feedback["results"] = []
                for call in calls_requested:
                    cacheable = isinstance(call, dict) and call.get("tool") in (*SOURCE_READS, "get_evidence")
                    key = json.dumps(call, sort_keys=True)
                    if cacheable and key in tool_history:
                        response = tool_history[key]
                    else:
                        response = inspect(call)
                        if cacheable and "tool_error" not in response:
                            tool_history[key] = response
                        changed |= "tool_error" not in response
                    feedback["results"].append(response)
            if "finish" in action:
                if calls_requested or feedback.get("update_errors"):
                    raise ValueError("Review the latest reads and correct update errors before completing")
                review = complete(action["finish"])
                persist()
                return result("converged", review=review)
            if not updates and not calls_requested:
                raise ValueError("Return updates, source calls, or a final coverage review")
        except RECOVERABLE + (AttributeError,) as error:
            errors += 1
            feedback["error"] = str(error)[:500]
        repeated_rounds = 0 if changed else repeated_rounds + 1
        if repeated_rounds >= 2:
            feedback["progress_hint"] = "Choose a new source location or record the exact external blocker. Repeating identical reads does not advance the investigation."
        history.append([{"role": "assistant", "content": reply[:24000]},
                        {"role": "user", "content": json.dumps(feedback, ensure_ascii=True)}])
        feedback = {key: value for key, value in feedback.items() if key != "results"}
        persist()
