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


class ModelServiceError(ValueError):
    """A rejected model request; keep its HTTP cause in interrupted reports."""

    def __init__(self, status):
        self.status = status
        super().__init__(f"Model endpoint returned HTTP {status}")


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


class WorkRotation:
    """Alternate pending phases and issues while the model chooses source locations."""

    def __init__(self, saved=None):
        saved = saved or {}
        self.phases = deque(saved.get("phases", LIFECYCLE_PHASES))
        self.issues = deque(saved.get("issues", []))
        self.last_kind = saved.get("last_kind", "issue")

    def snapshot(self):
        return {"phases": list(self.phases), "issues": list(self.issues), "last_kind": self.last_kind}

    def choose(self, issues, coverage):
        for identifier in issues:
            if identifier not in self.issues:
                self.issues.append(identifier)
        order = ("phase", "issue") if self.last_kind == "issue" else ("issue", "phase")
        for kind in order:
            queue = self.phases if kind == "phase" else self.issues
            for _ in range(len(queue)):
                identifier = queue.popleft()
                queue.append(identifier)
                row = coverage.get(identifier, {}) if kind == "phase" else issues[identifier]
                if row.get("status", "open") == "open":
                    self.last_kind = kind
                    return {"kind": kind, "id": identifier,
                            "instruction": "Advance this work item with a decisive source inspection or an evidence-backed update. Choose queries and locations yourself. Register independent mechanisms under separate IDs."}
        return {"kind": "coverage_review", "instruction": "Recheck all phases for overlooked handoffs and exceptional branches, and register new concrete issues before finishing."}


def decode_action(reply):
    """Accept concatenated protocol objects without discarding their updates or reads."""
    decoder = json.JSONDecoder()
    rest = reply.strip()
    # Formatting wrappers are harmless; never extract JSON from arbitrary prose.
    if rest.startswith("```json\n") and rest.endswith("```"):
        rest = rest[8:-3].strip()
    result = {"updates": {}, "calls": []}
    if not rest:
        raise ValueError("Return one JSON object")
    while rest:
        part, end = decoder.raw_decode(rest)
        if isinstance(part, dict):
            # Accept the other public tool/record envelopes without guessing contents.
            if set(part) == {"tool", "args"}:
                part = {"calls": [part]}
            elif part and set(part) <= {"issues", "coverage", "calls", "finish"}:
                part = {**{key: part[key] for key in ("calls", "finish") if key in part},
                        "updates": {key: part[key] for key in ("issues", "coverage") if key in part}}
        if not isinstance(part, dict) or part.keys() - {"updates", "calls", "finish"}:
            raise ValueError("Use only updates, calls and finish")
        updates = part.get("updates", {})
        if not isinstance(updates, dict) or updates.keys() - {"issues", "coverage"}:
            raise ValueError("updates must contain issue and coverage lists")
        for field, rows in updates.items():
            result["updates"].setdefault(field, []).extend(items(rows, field, maximum=16))
        result["calls"].extend(items(part.get("calls", []), "calls", maximum=6))
        if "finish" in part:
            if "finish" in result:
                raise ValueError("Submit only one final coverage review")
            result["finish"] = part["finish"]
        rest = rest[end:].strip()
    return result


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
        row["initial_question"] = text_field(raw.get("initial_question", row["question"]), "initial question")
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
                                           "decision", "initial_question") if key in row}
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


def evidence_context(sources, issues, coverage, evidence_history):
    """Share verified source text across work items, without choosing its interpretation."""
    references = {}
    for field, records in (("issue", issues), ("phase", coverage)):
        for identifier, row in records.items():
            for ref in row["evidence"]:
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


def correction_record(sources, raw, error):
    """Keep the rejected record and exact valid anchors for model-led correction."""
    result = {"record": raw, "error": str(error)[:500]}
    candidates = []
    if isinstance(raw, dict) and raw.get("status") == "refuted":
        for ref in raw.get("evidence", []) if isinstance(raw.get("evidence"), list) else []:
            try:
                source = sources.cite(ref)
            except (ValueError, TypeError, KeyError):
                continue
            candidates.extend({"evidence": {key: ref[key] for key in ("read_id", "start", "end")},
                               "anchor": line.strip()}
                              for line in source["code"].splitlines()
                              if line.strip() and not re.match(
                                  r"^(#|//|/\*|(?:async\s+)?def\s|class\s|import\s|from\s)", line.strip()))
    if candidates:
        result["available_behavior_lines"] = candidates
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
                checkpoint=None, resume=False, max_model_tokens=None):
    """The model leads discovery. The controller checks closure and preserves interruptions."""
    started = time.monotonic()
    issues, coverage, saved = {}, {}, {"issues": {}, "coverage": {}}
    repositories = sources.repositories
    fingerprints = {name: repo.commit for name, repo in repositories.items()}
    scope = {key: context.get(key) for key in ("scenario", "scope", "comparison")}
    histories = {}
    feedback = {}
    total_calls = calls = errors = 0
    tool_history = {}
    repeated_rounds = 0
    rotation = WorkRotation()
    work_history = []
    evidence_history, observations, item_feedback = {}, {}, {}
    repair_focus, repair_streak = None, 0
    assessment_focus, recent_reads = None, []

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
        rotation = WorkRotation(prior.get("rotation"))
        work_history = prior.get("work_history", [])
        evidence_history = prior.get("evidence_history", {})
        observations = restore_observations(sources, prior.get("observations", {}))
        item_feedback = prior.get("item_feedback", {})
        repair_focus = prior.get("repair_focus")
        repair_streak = prior.get("repair_streak", 0)
        assessment_focus = prior.get("assessment_focus")
        recent_reads = prior.get("recent_reads", [])
        feedback["resumed"] = True

    def persist():
        if checkpoint is not None:
            write_checkpoint(checkpoint, {"version": 1, "snapshots": fingerprints, "scope": scope, **saved,
                "model_calls": total_calls,
                "rotation": rotation.snapshot(), "work_history": work_history,
                "evidence_history": evidence_history, "observations": observations,
                "item_feedback": item_feedback, "repair_focus": repair_focus, "repair_streak": repair_streak,
                "assessment_focus": assessment_focus, "recent_reads": recent_reads,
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
            "model_usage": {"current_run": getattr(model, "usage_totals", {})},
            "model_token_budget": {"limit": max_model_tokens,
                "usage_available": "total_tokens" in getattr(model, "usage_totals", {}),
                "checked_between_requests": True},
            "analysis_stats": {"current_run_model_calls": calls, "controller_errors": errors,
                               "current_run_repair_calls": sum(row.get("mode") == "repair"
                                   for row in (work_history[-calls:] if calls else [])),
                               "current_run_assessment_calls": sum(row.get("mode") == "assess"
                                   for row in (work_history[-calls:] if calls else []))},
            "work_history": work_history,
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
        if (max_model_tokens is not None
                and getattr(model, "usage_totals", {}).get("total_tokens", 0) >= max_model_tokens):
            return result("interrupted", reason="model_token_limit")
        if call_limit is not None and calls >= call_limit:
            return result("interrupted", reason="model_call_limit")
        if max_seconds is not None and time.monotonic() - started >= max_seconds:
            return result("interrupted", reason="time_limit")
        if repeated_rounds >= 6:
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
            focus = rotation.choose(issues, coverage)
            repair_streak = 0
        work_key = (focus["kind"], focus.get("id"))
        memory_key = f"{focus['kind']}:{focus.get('id', '')}"
        history = histories.setdefault(work_key, deque(maxlen=2))
        payload = {**state_summary(issues, coverage), "feedback": {
            **feedback, **item_feedback.get(memory_key, {})}, "work_item": focus,
            **evidence_context(sources, issues, coverage, evidence_history),
            "recent_source": [evidence_excerpt(sources, ref["read_id"], ref["start"], ref["end"])
                              for ref in recent_reads],
            "work_observations": observations.get(memory_key, [])}
        work_reads = []
        for entry in work_history:
            if (entry["kind"], entry.get("id")) == work_key:
                for rid in entry.get("observed_read_ids", entry.get("read_ids", [])):
                    if rid in work_reads:
                        work_reads.remove(rid)
                    work_reads.append(rid)
        payload["work_reads"] = [evidence_excerpt(sources, rid,
            repositories[rid.partition(":")[0]].reads[rid]["start"],
            repositories[rid.partition(":")[0]].reads[rid]["end"]) for rid in work_reads[-8:]]
        selected = coverage.get(focus.get("id"), {}) if focus["kind"] == "phase" else issues.get(focus.get("id"), {})
        payload["work_evidence"] = [evidence_excerpt(sources, ref["read_id"], ref["start"], ref["end"])
                                    for ref in selected.get("evidence", [])]
        if focus["kind"] == "issue":
            payload["resolution_check"] = {
                "initial_question": selected.get("initial_question"),
                "instruction": "Reconcile this exact hypothesis with shared_evidence from every phase and issue before further searching. If a verified guard or implementation rules it out, return refuted now with a whole behavior-line anchor. If still open, explain why the strongest counterevidence does not rule it out and name the single remaining distinguishing edge. Close the original hypothesis before registering a different mechanism; do not move the goalposts."}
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
            errors += 1
            if error.status in (400, 401, 402, 403, 404, 413, 422):
                persist()
                return {**result("interrupted", reason="model_service_error"),
                        "model_error": {"http_status": error.status, "message": str(error)}}
            item_feedback[memory_key] = {"error": str(error),
                "instruction": "Continue from the saved evidence and investigation state."}
            repeated_rounds += 1
            persist()
            continue
        except (ValueError, OSError, subprocess.TimeoutExpired) as error:
            errors += 1
            feedback = {**item_feedback.get(memory_key, {}), "error": str(error)[:500],
                        "instruction": "Continue from the saved evidence and investigation state."}
            item_feedback[memory_key] = feedback
            feedback = {}
            repeated_rounds += 1
            persist()
            continue

        feedback = {"update_errors": list(item_feedback.get(memory_key, {}).get("update_errors", []))}
        changed = False
        known_reads = {rid for repo in repositories.values() for rid in repo.reads}
        reads_before = sum(len(repo.reads) for repo in repositories.values())
        try:
            action = decode_action(reply)
            updates = action.get("updates", {})
            if not isinstance(updates, dict) or updates.keys() - saved.keys():
                raise ValueError("updates may contain only issues and coverage")
            for field, state in (("issues", issues), ("coverage", coverage)):
                for raw in items(updates.get(field, []), field, maximum=16):
                    try:
                        row = checked_record(sources, raw, issue=field == "issues")
                        key = row["id"] if field == "issues" else row["phase"]
                        if field == "issues":
                            row["initial_question"] = state.get(key, {}).get("initial_question", row["question"])
                        previous = state.get(key, {})
                        # Rephrasing the same question does not count as new evidence.
                        previous_evidence = {(ref["repo"], ref["path"], ref["start"], ref["end"])
                                             for ref in previous.get("evidence", [])}
                        new_evidence = {(ref["repo"], ref["path"], ref["start"], ref["end"])
                                        for ref in row["evidence"]}
                        changed |= (previous.get("status") != row["status"] or
                                    bool(new_evidence - previous_evidence) or
                                    previous.get("blocker") != row.get("blocker"))
                        state[key] = row
                        saved[field][key] = {**raw, "initial_question": row["initial_question"]} if field == "issues" else raw
                        record_key = f"{'issue' if field == 'issues' else 'phase'}:{key}"
                        known = evidence_history.setdefault(record_key, [])
                        for ref in row["evidence"]:
                            citation = {name: ref[name] for name in ("read_id", "start", "end")}
                            if citation not in known:
                                known.append(citation)
                        work_entry["updated"].append({"kind": field, "id": key, "status": row["status"]})
                        feedback["update_errors"] = [entry for entry in feedback["update_errors"]
                            if not (entry.get("kind") == field and entry.get("id") == key)]
                        # A correction can arrive from another phase. Do not replay
                        # an obsolete rejected record when its old owner rotates back.
                        for owner, pending in item_feedback.items():
                            if "update_errors" in pending:
                                old_errors = pending["update_errors"]
                                pending["update_errors"] = [entry for entry in pending["update_errors"]
                                    if not (entry.get("kind") == field and entry.get("id") == key)]
                                if old_errors != pending["update_errors"]:
                                    # The source transcript is stored separately. Obsolete
                                    # assistant records must not undo a later correction.
                                    kind, _, identifier = owner.partition(":")
                                    histories.get((kind, identifier or None), deque()).clear()
                    except (ValueError, TypeError, KeyError) as error:
                        errors += 1
                        previous_id = (raw.get("id") or raw.get("phase")) if isinstance(raw, dict) else None
                        feedback["update_errors"] = [entry for entry in feedback["update_errors"]
                            if not (entry.get("kind") == field and entry.get("id") == previous_id)]
                        feedback["update_errors"].append({"id": previous_id, "kind": field,
                            **correction_record(sources, raw, error)})
            if focus["kind"] == "issue" and focus.get("assessment") and not any(
                    row["kind"] == "issues" and row["id"] == focus["id"] for row in work_entry["updated"]):
                raise ValueError("An issue assessment must submit a complete update for " + focus["id"] +
                    " before more source requests. Decide only if justified; otherwise keep open, explain the strongest counterevidence and the remaining discriminating edge.")
            calls_requested = items(action.get("calls", []), "calls", maximum=6)
            if calls_requested:
                work_entry["calls"] = [call.get("tool") for call in calls_requested if isinstance(call, dict)]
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
                    if "tool_error" in response:
                        errors += 1
                        feedback.setdefault("tool_errors", []).append({"call": call, "error": response["tool_error"]})
                # Keep successful source/search replies with their assigned work item.
                # Rotation and malformed subsequent replies must not erase these facts.
                recent = observations.setdefault(memory_key, [])
                recent.append(feedback["results"])
                del recent[:-2]
                read_refs = observed_reads(sources, feedback["results"])
                work_entry["observed_read_ids"] = list(dict.fromkeys(ref["read_id"] for ref in read_refs))
                for ref in read_refs:
                    recent_reads = [old for old in recent_reads if old["read_id"] != ref["read_id"]]
                    recent_reads.append(ref)
                del recent_reads[:-6]
                # One bounded assessment after source retrieval. Its own reads
                # cannot recursively claim another assessment slot.
                if (read_refs and focus["kind"] in ("phase", "issue")
                        and not focus.get("assessment") and assessment_focus is None):
                    assessment_focus = {key: value for key, value in focus.items()
                                        if key in ("kind", "id")}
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
            feedback["rejected_reply"] = reply[:24000]
        work_entry["new_windows"] = sum(len(repo.reads) for repo in repositories.values()) - reads_before
        work_entry["read_ids"] = [rid for repo in repositories.values() for rid in repo.reads if rid not in known_reads]
        repeated_rounds = 0 if changed else repeated_rounds + 1
        if repeated_rounds >= 2:
            feedback["progress_hint"] = "Choose a new source location or record the exact external blocker. Repeating identical reads does not advance the investigation."
        if feedback.get("error") or feedback.get("update_errors") or feedback.get("tool_errors"):
            history.clear()
        else:
            history.append([{"role": "assistant", "content": reply[:24000]},
                            {"role": "user", "content": json.dumps(feedback, ensure_ascii=True)}])
        item_feedback[memory_key] = {key: value for key, value in feedback.items() if key != "results"}
        if (feedback.get("error") or feedback.get("update_errors") or feedback.get("tool_errors")) and repair_streak < 2:
            repair_focus = {key: value for key, value in focus.items() if key != "mode"}
            repair_streak += 1
        elif feedback.get("error") or feedback.get("update_errors") or feedback.get("tool_errors"):
            # An assessment must not extend a failed item's repair allowance.
            assessment_focus = None
        feedback = {}
        persist()
