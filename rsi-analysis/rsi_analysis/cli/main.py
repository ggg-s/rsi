"""Investigate request reliability in a local Git repository or source directory."""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from http.client import HTTPException
from pathlib import Path
from rsi_analysis.paths_util import RESOURCES_DIR
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from rsi_analysis.models.antigravity_model import AntigravityModel
from rsi_analysis.models.codex_model import CodexModel
from rsi_analysis.inputs.community import Community, DEFAULT_REPOSITORIES
from rsi_analysis.inputs.community_followup import investigate_community
from rsi_analysis.core.convergence import (
    ModelServiceError,
    _is_runtime_changed_path,
    evidence_excerpt,
    investigate,
    write_checkpoint,
)
from rsi_analysis.core.lifecycle import (
    ALL_PHASES,
    LIFECYCLE_PHASES,
    active_cross_cutting_phases,
    call_chain,
    items,
    lifecycle_plan,
    phase_guide,
    report_plan,
    stage_coverage,
    text_field,
)
from rsi_analysis.core.lifecycle_survey import survey_lifecycle
from rsi_analysis.core.method_library import MethodLibrary
from rsi_analysis.core.model_context import (
    INVESTIGATION_TOOL,
    NATIVE_INVESTIGATION_TOOLS,
    NATIVE_SOURCE_TOOL_NAMES,
    compact_messages,
    project_messages_to_native_tool_wire,
)
from rsi_analysis.inputs.paths import contract_leads, initial_reads, lifecycle_hints, plan_paths, scenario_leads, symptom_leads, topology_leads
from rsi_analysis.inputs.pr_input import build_pr_verdict, fetch_pr_checkout, parse_pr_spec
from rsi_analysis.core.prompts import build_investigation_prompt
from rsi_analysis.core.repo_swarm import (
    assign_pr_phases, plan_swarm_dispatch, run_critic_pass, run_full_repo_blind_audit,
)
from rsi_analysis.core.runtime_facts import extract_runtime_facts, format_runtime_facts_block
from rsi_analysis.core.static_facts import extract_pr_static_facts
from rsi_analysis.inputs.pr_sharding import (
    IssueClaims,
    cluster_pr_paths,
    merge_shard_reports,
    prune_scenario_disabled_pr_paths,
    split_production_paths,
)
from rsi_analysis.inputs.repository import (
    Comparison,
    Sources,
    default_upstream_search_roots,
    detect_upstream_version_skew,
    discover_vllm_sources,
    ensure_git_upstream_for_target,
    open_repository,
    resolve_matching_upstream_ref,
)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@(.*)$")
_DIFF_CROSS_REPLICA_RE = re.compile(
    r"\b(dp_rank|dp_size|data_parallel_size|num_tokens_across_dp|dummy_run|_dummy_run|"
    r"all_reduce|all_gather|reduce_scatter|all_to_all|get_ep_group|get_dp_group|get_tp_group)\b"
)
_DIFF_EXEC_MODE_RE = re.compile(
    r"\b(cudagraph|aclgraph|CUDAGraphMode|torch\.compile|enforce_eager|"
    r"is_profiling|profile_cudagraph|capture_model|full_cuda_graph)\b"
)


def _extract_changed_hunks(cpath: str, raw_diff: str, max_per_file: int = 6) -> list[dict]:
    """Extract compact merged modified-line hunk ranges + enclosing function headers from a unified diff.

    When a large file contains more than ``max_per_file`` modified regions, selects the
    largest modified spans (including deep/tail methods past line 2000+) and returns
    them in ascending line order so top-of-file import edits do not starve body hunks.
    """
    if not raw_diff or not _is_runtime_changed_path(cpath):
        return []
    raw_hunks: list[dict] = []
    for line in raw_diff.splitlines():
        m = _HUNK_HEADER_RE.match(line)
        if not m:
            continue
        start = int(m.group(1))
        count = int(m.group(2)) if m.group(2) is not None else 1
        if count <= 0:
            start = max(1, start)
            end = start
        else:
            end = start + count - 1
        func = m.group(3).strip()[:80]
        padded_start = max(1, start - 6)
        padded_end = end + 10
        if raw_hunks and (
            (padded_start <= raw_hunks[-1]["end"] + 25 and raw_hunks[-1]["func"] == func)
            or (
                padded_start <= raw_hunks[-1]["end"] + 65
                and (max(raw_hunks[-1]["end"], padded_end) - raw_hunks[-1]["start"]) <= 140
            )
        ):
            raw_hunks[-1]["end"] = max(raw_hunks[-1]["end"], padded_end)
            if not raw_hunks[-1]["func"] and func:
                raw_hunks[-1]["func"] = func
        else:
            raw_hunks.append({"path": cpath, "start": padded_start, "end": padded_end, "func": func})
    if len(raw_hunks) <= max_per_file:
        return raw_hunks
    ranked = sorted(
        raw_hunks,
        key=lambda h: (-(h["end"] - h["start"] + 1), -int(bool(h["func"])), h["start"]),
    )[:max_per_file]
    ranked.sort(key=lambda h: h["start"])
    return ranked


def _detect_diff_cross_cutting_phases(pr_diff_excerpt: str) -> list[str]:
    """Deterministically promote orthogonal cross-cutting phases from PR diff signals."""
    if not pr_diff_excerpt:
        return []
    dims: list[str] = []
    if len({m.group(1) for m in _DIFF_CROSS_REPLICA_RE.finditer(pr_diff_excerpt)}) >= 2:
        dims.append("cross_replica_sync")
    if len({m.group(1) for m in _DIFF_EXEC_MODE_RE.finditer(pr_diff_excerpt)}) >= 2:
        dims.append("execution_mode_parity")
    return dims


DEFAULT_MODEL_CALL_TIMEOUT = 300


def resolve_model_timeout(explicit: int | None = None, default_seconds: int = DEFAULT_MODEL_CALL_TIMEOUT) -> int | None:
    """Resolve per-call socket/CLI timeout (`0` disables; defaults to 300s so stalled gateways never hang forever)."""
    if explicit is not None:
        return int(explicit) if int(explicit) > 0 else None
    env_raw = os.getenv("RSI_MODEL_TIMEOUT", "").strip()
    if env_raw:
        try:
            val = int(env_raw)
            return val if val > 0 else None
        except ValueError:
            pass
    return default_seconds if default_seconds > 0 else None


class ChatModel:
    def __init__(self, url, model, key, timeout=DEFAULT_MODEL_CALL_TIMEOUT, json_mode="auto", reasoning_effort=None, max_retries=2):
        if not url.startswith(("http://", "https://")):
            raise ValueError("Set RSI_MODEL_URL to the full HTTP(S) chat completions endpoint")
        if not model.strip():
            raise ValueError("Set RSI_MODEL to the model name")
        eff = reasoning_effort if reasoning_effort is not None else (os.getenv("RSI_REASONING_EFFORT") or None)
        if isinstance(eff, str):
            eff = eff.strip().lower() or None
        if eff not in (None, "low", "medium", "high", "xhigh", "max", "ultra"):
            raise ValueError("reasoning_effort must be low, medium, high, xhigh, max, or ultra")
        self.url = url
        self.model = model
        self.timeout = resolve_model_timeout(timeout) if timeout is None else (timeout if timeout > 0 else None)
        self.max_retries = max(0, int(max_retries))
        self.reasoning_effort = eff
        self._json_mode = json_mode
        is_deepseek_model = "deepseek" in model.lower()
        is_official_deepseek = urlsplit(url).hostname == "api.deepseek.com"
        self.json_object = json_mode == "on" or (
            json_mode == "auto" and (is_official_deepseek or is_deepseek_model)
        )
        self.native_investigation = self.json_object and (
            is_official_deepseek or is_deepseek_model
        )
        env_tc = os.getenv("RSI_TOOL_CHOICE", "").strip().lower()
        if env_tc in ("required", "auto"):
            self.native_tool_choice = env_tc
        else:
            # Official api.deepseek.com thinking mode only accepts "auto"; custom OpenAI/NewAPI
            # gateways try "required" first and auto-downgrade to "auto" on HTTP 400 while
            # keeping native tools enabled!
            self.native_tool_choice = "auto" if is_official_deepseek else "required"
        self.headers = {"Content-Type": "application/json"}
        if key:
            self.headers["Authorization"] = f"Bearer {key}"
        self.opener = build_opener(NoRedirect())
        self.last_usage = {}
        self.usage_totals = {}
        self.last_context_stats = {}

    @staticmethod
    def _normalize_native_tool_calls(raw_tool_calls):
        raw_actions = []
        merged_calls = []
        merged_issues = []
        merged_coverage = []
        merged_finish = None
        has_finish = False
        decoder = json.JSONDecoder()

        def _parse_args_obj(raw_args):
            if isinstance(raw_args, dict):
                return raw_args
            if not isinstance(raw_args, str):
                raise ValueError("Native function arguments must be a JSON object or string")
            text = raw_args.strip()
            if not text:
                return {}
            try:
                parsed = json.loads(text)
            except ValueError:
                try:
                    parsed, end = decoder.raw_decode(text)
                    tail = text[end:].strip()
                    if tail and tail.strip("}], \t\r\n"):
                        raise ValueError("Native function arguments contained invalid trailing JSON")
                except ValueError:
                    from rsi_analysis.core.convergence import _repair_malformed_json_text
                    repaired = _repair_malformed_json_text(text)
                    if repaired == text:
                        raise
                    parsed = json.loads(repaired)
            if not isinstance(parsed, dict):
                raise ValueError("Native function arguments must be a JSON object or string")
            return parsed

        for call in items(raw_tool_calls, "native tool calls", minimum=1, maximum=20):
            if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
                raise ValueError("Native tool calls need a function object")
            call_type = call.get("type")
            if call_type not in ("function", None, ""):
                raise ValueError(f"Use native investigation tools or investigation_step (got type={call_type!r})")
            function = call.get("function", {})
            raw_name = str(function.get("name") or "").strip()
            fname = raw_name.split(".")[-1].split(":")[-1]
            arguments = function.get("arguments")
            if fname == "investigation_step":
                # Preserve truncated arguments for the same controller repair path as textual replies.
                if isinstance(arguments, dict):
                    arguments = json.dumps(arguments, ensure_ascii=False)
                if not isinstance(arguments, str):
                    raise ValueError("Native function arguments must be a JSON object or string")
                raw_actions.append(arguments)
                continue
            if fname in NATIVE_SOURCE_TOOL_NAMES:
                merged_calls.append({"tool": fname, "args": _parse_args_obj(arguments)})
                continue
            if fname in ("report_discovery", "update_issue"):
                merged_issues.append(_parse_args_obj(arguments))
                continue
            if fname == "update_coverage":
                merged_coverage.append(_parse_args_obj(arguments))
                continue
            if fname == "finish_review":
                merged_finish = _parse_args_obj(arguments)
                has_finish = True
                continue
            if fname == "calls":
                parsed_calls = _parse_args_obj(arguments)
                call_list = parsed_calls.get("calls") if isinstance(parsed_calls.get("calls"), list) else None
                if call_list is not None:
                    merged_calls.extend(call_list)
                    continue
            raise ValueError(
                f"Use native investigation tools or investigation_step (unknown tool: {raw_name!r}, type={call_type!r})"
            )

        envelope = {}
        updates = {}
        if merged_issues:
            updates["issues"] = merged_issues
        if merged_coverage:
            updates["coverage"] = merged_coverage
        if updates:
            envelope["updates"] = updates
        if merged_calls:
            envelope["calls"] = merged_calls
        if has_finish:
            envelope["finish"] = merged_finish
        if envelope:
            raw_actions.append(json.dumps(envelope, ensure_ascii=False))
        return "\n".join(raw_actions)

    def respond(self, messages):
        messages, self.last_context_stats = compact_messages(messages)
        self.last_usage = {}
        body = {"model": self.model, "messages": messages}
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        native = self.native_investigation and "included_source_characters" in self.last_context_stats
        if native:
            messages = project_messages_to_native_tool_wire(messages)
            body["messages"] = messages
            body.update(tools=NATIVE_INVESTIGATION_TOOLS, tool_choice=self.native_tool_choice)
            self.last_context_stats["sent_characters"] = sum(
                (len(m["content"]) if isinstance(m.get("content"), str) else 0)
                + (len(json.dumps(m["tool_calls"], ensure_ascii=False)) if m.get("tool_calls") else 0)
                for m in messages
            )
        elif self.json_object:
            body["response_format"] = {"type": "json_object"}
        payload = json.dumps(body).encode("utf-8")
        request = Request(self.url, data=payload, headers=self.headers, method="POST")
        resp_body = b""
        # Allow extra attempt slots for 2-stage HTTP 400 protocol negotiation (required -> auto -> json_object -> plain).
        max_attempts = self.max_retries + 4
        net_failures = 0
        for _ in range(max_attempts):
            try:
                with self.opener.open(request, timeout=self.timeout) as response:
                    resp_body = response.read(2 * 1024 * 1024 + 1)
                break
            except HTTPError as error:
                if error.code == 400 and self._json_mode == "auto":
                    if native and self.native_tool_choice != "auto":
                        # Stage 1 fallback: gateway rejected tool_choice="required" (e.g. reasoning mode);
                        # downgrade to tool_choice="auto" WITHOUT disabling native tools!
                        self.native_tool_choice = "auto"
                        body["tool_choice"] = "auto"
                        request = Request(
                            self.url,
                            data=json.dumps(body).encode("utf-8"),
                            headers=self.headers,
                            method="POST",
                        )
                        continue
                    if native:
                        native = False
                        self.native_investigation = False
                        body.pop("tools", None)
                        body.pop("tool_choice", None)
                        if self.json_object:
                            body["response_format"] = {"type": "json_object"}
                        request = Request(
                            self.url,
                            data=json.dumps(body).encode("utf-8"),
                            headers=self.headers,
                            method="POST",
                        )
                        continue
                    if self.json_object:
                        self.json_object = False
                        body.pop("response_format", None)
                        request = Request(
                            self.url,
                            data=json.dumps(body).encode("utf-8"),
                            headers=self.headers,
                            method="POST",
                        )
                        continue
                if error.code in (429, 500, 502, 503, 504) and net_failures < self.max_retries:
                    net_failures += 1
                    time.sleep(1.5 * net_failures)
                    continue
                raise ModelServiceError(error.code) from error
            except (URLError, TimeoutError, socket.timeout, HTTPException, ConnectionError) as error:
                if net_failures < self.max_retries:
                    net_failures += 1
                    time.sleep(1.5 * net_failures)
                    continue
                raise ValueError("Model endpoint was unreachable or timed out") from error
        req_body = body
        body = resp_body
        if len(body) > 2 * 1024 * 1024:
            raise ValueError("Model response exceeded 2 MiB")
        try:
            response = json.loads(body)
            message = response["choices"][0]["message"]
            if not isinstance(message, dict):
                raise TypeError("Expected a message object")
            content = message.get("content")
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise ValueError("Model endpoint returned an invalid chat response") from error
        usage = response.get("usage", {})
        if isinstance(usage, dict):
            self.last_usage = {key: value for key, value in usage.items()
                               if type(value) is int and value >= 0}
            for key, value in self.last_usage.items():
                self.usage_totals[key] = self.usage_totals.get(key, 0) + value
        if native and message.get("tool_calls"):
            return self._normalize_native_tool_calls(message["tool_calls"])
        # JSON-mode providers can return blank content after successful transport.
        # Let the controller handle it with the same bounded retry as malformed JSON.
        if content is None or isinstance(content, str) and not content.strip():
            return ""
        if not isinstance(content, str):
            raise ValueError("Model endpoint did not return a text response")
        # Transport-level enforcement: if native tools are active (`tool_choice` downgraded to "auto"
        # by the gateway) and the model bypassed `tool_calls` with unparseable raw text/JSON,
        # retry once at the transport boundary before polluting controller state or pending_corrections!
        if native and self.max_retries >= 1:
            from rsi_analysis.core.convergence import decode_action
            try:
                decode_action(content)
            except ValueError as parse_err:
                retry_msgs = [
                    *req_body["messages"],
                    {"role": "assistant", "content": content[:4000]},
                    {
                        "role": "user",
                        "content": (
                            f"Protocol error: your plain-text reply could not be parsed ({parse_err}). "
                            "Invoke the native tools (read_file, report_discovery, update_issue, "
                            "update_coverage, finish_review) via tool_calls instead of emitting raw text."
                        ),
                    },
                ]
                retry_body = {**req_body, "messages": retry_msgs}
                retry_req = Request(
                    self.url,
                    data=json.dumps(retry_body).encode("utf-8"),
                    headers=self.headers,
                    method="POST",
                )
                try:
                    with self.opener.open(retry_req, timeout=self.timeout) as retry_resp:
                        retry_raw = retry_resp.read(2 * 1024 * 1024 + 1)
                    if len(retry_raw) <= 2 * 1024 * 1024:
                        retry_obj = json.loads(retry_raw)
                        retry_msg = retry_obj["choices"][0]["message"]
                        retry_usage = retry_obj.get("usage", {})
                        if isinstance(retry_usage, dict):
                            for k, v in retry_usage.items():
                                if type(v) is int and v >= 0:
                                    self.usage_totals[k] = self.usage_totals.get(k, 0) + v
                        if isinstance(retry_msg, dict) and retry_msg.get("tool_calls"):
                            message = retry_msg
                            # Re-enter native tool_calls normalization via recursive 1-level parse
                            return self._normalize_native_tool_calls(message["tool_calls"])
                        retry_content = retry_msg.get("content") if isinstance(retry_msg, dict) else None
                        if isinstance(retry_content, str) and retry_content.strip():
                            decode_action(retry_content)
                            return retry_content
                except Exception:
                    pass
        return content


def finish(sources, lifecycle, patterns, methods, findings, open_questions, stage_reviews):
    coverage = stage_coverage(sources, lifecycle, stage_reviews, methods, patterns)
    by_pattern = {pattern["id"]: pattern for pattern in patterns}
    report = []
    for finding in items(findings, "findings", maximum=5):
        fields = ("title", "resource", "invariant", "configuration", "impact")
        normalized = {name: text_field(finding[name], name) for name in fields}
        stage_id = text_field(finding["stage_id"], "finding stage ID")
        if stage_id not in coverage or coverage[stage_id]["status"] != "reviewed":
            raise ValueError("A finding must reference a reviewed stage")
        normalized["stage_id"] = stage_id
        applied = {method["method_id"] for method in coverage[stage_id]["methods"]}
        selected_methods = items(finding["method_ids"], "finding methods", minimum=1, maximum=len(methods))
        if any(not isinstance(method_id, str) or method_id not in applied for method_id in selected_methods):
            raise ValueError("Finding methods must have been applied in its stage review")
        supported = {method["method_id"] for method in coverage[stage_id]["methods"] if method["outcome"] == "risk_supported"}
        if not supported.intersection(selected_methods):
            raise ValueError("A finding requires at least one supporting method outcome at its stage")
        normalized["method_ids"] = selected_methods
        normalized["patterns"] = []
        for pattern_id in items(finding.get("pattern_ids", []), "pattern IDs", maximum=len(by_pattern)):
            pattern_id = text_field(pattern_id, "pattern ID")
            if pattern_id not in by_pattern:
                raise ValueError(f"Unknown community pattern {pattern_id}")
            normalized["patterns"].append({"id": pattern_id, "sources": by_pattern[pattern_id]["sources"]})
        trigger = finding["trigger"]
        normalized["trigger"] = {
            "entrypoint": text_field(trigger["entrypoint"], "entrypoint"),
            "evidence": sources.cite(trigger["evidence"]),
        }
        normalized["events"] = [
            {
                "actor": text_field(event["actor"], "actor"),
                "action": text_field(event["action"], "action"),
                "evidence": sources.cite(event["evidence"]),
            }
            for event in items(finding["events"], "events", minimum=2)
        ]
        normalized["guard_checks"] = [
            {
                "observation": text_field(check["observation"], "observation"),
                "evidence": sources.cite(check["evidence"]),
            }
            for check in items(finding["guard_checks"], "guard_checks", minimum=1)
        ]
        repair = finding["repair"]
        site = sources.cite(repair["site"])
        anchor = text_field(repair["anchor"], "repair anchor")
        if anchor not in [line.strip() for line in site["code"].splitlines()]:
            raise ValueError("Repair anchor must quote a whole source line within repair.site; check the numbered read")
        normalized["repair"] = {
            **{key: text_field(repair[key], key) for key in ("change", "rationale", "preserve")},
            "site": site, "anchor": anchor,
        }
        if "baseline_evidence" in finding:
            baseline = sources.repositories.get("baseline")
            if baseline is None:
                raise ValueError("Baseline evidence requires a comparison")
            normalized["baseline_evidence"] = baseline.cite(finding["baseline_evidence"])
        validation = finding["validation"]
        normalized["validation"] = {
            name: text_field(validation[name], name)
            for name in ("scenario", "observation", "expected")
        }
        normalized["call_chain"] = call_chain(sources, finding.get("call_chain"), require_closed=True)
        normalized["status"] = "runtime_unverified"
        report.append(normalized)

    questions, question_details = [], []
    for question in items(open_questions, "open_questions"):
        if isinstance(question, dict):
            detail = {"question": text_field(question.get("question"), "open question")}
            for field in ("detail", "next_read"):
                if field in question:
                    detail[field] = text_field(question[field], f"open question {field}")
            if "evidence" in question:
                detail["evidence"] = [sources.cite(ref) for ref in items(question["evidence"], "question evidence")]
            question_details.append(detail)
            question = detail["question"]
        questions.append(text_field(question, "open question"))
    repos = sources.repositories
    if not repos["target"].reads:
        raise ValueError("Read target source code before submitting a report")
    inspected = {name: sorted({read["path"] for read in repo.reads.values()}) for name, repo in repos.items()}
    source_coverage = {}
    for name in ("target", "upstream"):
        if name in repos:
            source_coverage[name] = {
                "files_read": len(inspected[name]),
                "reviewed_phases": [
                    row["phase"] for row in coverage.values()
                    if row["status"] == "reviewed" and any(evidence["repo"] == name for evidence in row["evidence"])
                ],
            }
    return {
        "commit": repos["target"].commit,
        "scope": "request_and_data_lifecycle",
        "snapshots": {name: repo.commit for name, repo in repos.items()},
        "source_inputs": {name: repo.source_info for name, repo in repos.items()},
        "inspected_paths": inspected["target"],
        "inspected_sources": inspected,
        "source_coverage": source_coverage,
        "lifecycle": lifecycle,
        "coverage": list(coverage.values()),
        "review_status": "complete" if all(source["reviewed_phases"] for source in source_coverage.values()) and all(
            row["status"] in ("reviewed", "not_applicable") and all(
                method["outcome"] != "unresolved" for method in row.get("methods", [])
            ) and row.get("call_chain", {}).get("status") != "open" for row in coverage.values()
        ) else "partial",
        "findings": report,
        "open_questions": questions,
        **({"open_question_details": question_details} if question_details else {}),
    }


def numbered_read(read):
    lines = [f"{number} | {line}" for number, line in enumerate(read["lines"], read["start"])]
    return {**read, "lines": lines}


def finish_last_submission(sources, plan, patterns, methods, stage_reviews, findings, open_questions, *, saved=None):
    """Retain independently valid entries after the final correction opportunity."""
    accepted = {"stage_reviews": list((saved or {}).values()), "findings": [], "open_questions": []}
    rejected = []
    report = finish(sources, plan, patterns, methods, **accepted)
    for field, entries, limit in (("stage_reviews", stage_reviews, 6), ("findings", findings, 5),
                                  ("open_questions", open_questions, 8)):
        try:
            entries = items(entries, field, maximum=limit)
        except ValueError as error:
            rejected.append({"field": field, "reason": str(error)})
            continue
        for index, entry in enumerate(entries):
            prior = accepted[field]
            if field == "stage_reviews":
                stage_id = review_stage_id(entry)
                prior = [review for review in prior if review_stage_id(review) != stage_id]
            trial = {**accepted, field: [*prior, entry]}
            try:
                report = finish(sources, plan, patterns, methods, **trial)
            except (ValueError, TypeError, KeyError, AttributeError) as error:
                rejected.append({"field": field, "index": index, "reason": str(error)})
            else:
                accepted = trial
    if rejected:
        report["review_status"] = "partial"
        report["rejected_entries"] = rejected
    return report


SOURCE_TOOLS = ("list_files", "read_file", "search_code", "find_references", "find_definitions")


def parse_action(reply):
    parsed = json.loads(reply)
    if not isinstance(parsed, dict):
        raise ValueError("Expected one JSON action object")
    if "calls" in parsed:
        if "tool" in parsed:
            raise ValueError("Choose a single tool or a calls array")
        calls = items(parsed["calls"], "calls", minimum=1, maximum=6)
    else:
        calls = [parsed]
    for call in calls:
        if not isinstance(call, dict) or not isinstance(call.get("tool"), str) or not isinstance(call.get("args"), dict):
            raise ValueError("Each action needs a tool name and an args object")
        if "calls" in parsed and call["tool"] in ("submit_plan", "save_stage_review", "submit_report"):
            if len(calls) == 1:
                return call
            raise ValueError("Submit a plan, stage review or report as a single action")
    return parsed


def next_focused_read(report):
    by_stage = {row["stage_id"]: row for row in report["coverage"]}
    for stage_id in report["lifecycle"]["focus"]:
        for method in by_stage[stage_id].get("methods", []):
            if method["outcome"] == "unresolved" and method.get("next_read"):
                return method["next_read"]
    return None


def review_stage_id(review):
    value = review.get("stage_id") if isinstance(review, dict) else None
    return value.strip() if isinstance(value, str) else None


def merge_stage_reviews(saved, incoming):
    """Combine new report entries with the checks already accepted this run."""
    reviews = items(incoming, "stage_reviews", maximum=6)
    updated = {review_stage_id(review) for review in reviews}
    return [*reviews, *(review for stage, review in saved.items() if stage not in updated)]


def analyze(repo, model, max_turns=None, *, upstream=None, scenario=None, symptom=None, symptom_log=None,
            base=None, previous_release=None,
            community=None, library=None, max_seconds=None, max_stagnant_rounds=None,
            checkpoint=None, resume=False, legacy_fixed_rounds=False, pr_metadata=None,
            model_factory=None, _shard_scope=None, swarm_task=None, _claims=None,
            multi_agent="auto", workers=0, enable_critic=True):
    prompt = (RESOURCES_DIR / "analyze.md").read_text(encoding="utf-8")
    patterns = json.loads((RESOURCES_DIR / "patterns.json").read_text(encoding="utf-8"))
    library = library or MethodLibrary(RESOURCES_DIR / "methods.json", RESOURCES_DIR / "learned_methods.json")
    methods = library.methods()
    community = community or Community()
    method_proposals = []
    offered_patterns = {}
    runtime_facts: dict = {}
    symptom_log_text = ""
    if symptom_log is not None:
        log_p = Path(symptom_log)
        if not log_p.is_file():
            raise ValueError(f"--symptom-log file does not exist: {log_p}")
        symptom_log_text = log_p.read_text(encoding="utf-8", errors="replace")
        runtime_facts = extract_runtime_facts(symptom_log_text, scenario=scenario, log_path=str(log_p))

    def phase_context(phase):
        if phase not in ALL_PHASES:
            raise ValueError("Use a phase from lifecycle_phases")
        relevant = [p for p in patterns if phase in p["phases"]]
        offered_patterns[phase] = [p["id"] for p in relevant]
        return {**phase_guide(phase), "community_patterns": relevant}

    def get_methods(phase):
        return {**library.get(phase), **phase_context(phase)}

    def propose_method(**arguments):
        proposal = library.propose(community, **arguments)
        if proposal not in method_proposals:
            method_proposals.append(proposal)
        return {"proposed": True, "saved": False}

    extra_tools = {
        "search_community_fixes": community.search,
        "read_community_fix": community.read_fix,
        "get_analysis_methods": get_methods,
        "propose_analysis_method": propose_method,
    }
    method_summaries = copy.deepcopy(methods)
    for method in method_summaries:
        method["refinements"] = [
            {key: entry[key] for key in ("id", "phases", "when")}
            for entry in method["refinements"]
        ]
    if base and previous_release:
        raise ValueError("Choose either --base or --previous-release")
    comparison = None
    if base or previous_release:
        comparison = Comparison(repo, base or previous_release, previous_release=bool(previous_release))
        extra_tools.update(list_changes=comparison.list_changes, read_change=comparison.read_change)
    sources = Sources(repo, upstream, comparison.baseline if comparison else None)
    upstream_skew = detect_upstream_version_skew(repo, upstream) if upstream is not None else {}
    changed_set = set(comparison.paths) if comparison else set()
    snapshots = {
        name: {
            "label": Path(snapshot.source_info["path"]).name,
            "source_kind": snapshot.source_info["kind"],
            "commit": snapshot.commit,
            "tracked_files": len(snapshot.files),
            "lifecycle_hints": lifecycle_hints(snapshot, changed_set if name == "target" else ()) if name != "baseline" and not swarm_task else {},
        }
        for name, snapshot in sources.repositories.items()
    }
    if not legacy_fixed_rounds:
        investigation_mode = (
            "pr_diff"
            if comparison is not None
            else ("targeted_scenario" if scenario else "broad_blind")
        )
        prod_paths, non_prod_paths = split_production_paths(comparison.paths) if comparison else ([], [])
        deleted_paths = list(getattr(comparison, "deleted_paths", ()) or ()) if comparison else []
        deleted_set = set(deleted_paths)
        active_prod_paths = [p for p in prod_paths if p not in deleted_set]
        scenario_pruned_paths: list[str] = []
        if comparison is not None and scenario and _shard_scope is None:
            active_prod_paths, scenario_pruned_paths = prune_scenario_disabled_pr_paths(
                repo, active_prod_paths, comparison, scenario
            )
            if scenario_pruned_paths:
                print(
                    f"[pr_sharding] Pruned {len(scenario_pruned_paths)} scenario-disabled newly-added PR file(s); "
                    f"{len(active_prod_paths)} active production file(s) remain.",
                    file=sys.stderr,
                    flush=True,
                )
        if (
            investigation_mode == "pr_diff"
            and multi_agent != "off"
            and _shard_scope is None
            and len(active_prod_paths) >= 5
            and model_factory is not None
        ):
            # Scale shard count adaptively by per-shard cognitive budget (~10 files/shard)
            # with NO hardcoded 9-phase ceiling, while keeping worker thread concurrency
            # independently bounded by target_workers.
            env_workers = os.environ.get("RSI_MAX_SHARD_WORKERS", "")
            explicit_w = int(workers or 0) or (int(env_workers) if env_workers.isdigit() else 0)
            target_workers = explicit_w or 4
            adaptive_clusters = max(target_workers, (len(active_prod_paths) + 9) // 10)
            max_pr_clusters = max(1, min(len(active_prod_paths), adaptive_clusters))
            clusters = cluster_pr_paths(
                active_prod_paths,
                max_clusters=max_pr_clusters,
                max_files_per_shard=10,
                deleted_paths=deleted_set,
            )
            if len(clusters) >= 2:
                assign_pr_phases(clusters)
                claims = IssueClaims()
                # Persist the actual dispatch before starting any shard. A restart
                # may see only a subset of the per-shard checkpoint files.
                if checkpoint is not None:
                    manifest = {
                        "version": 1, "plan": clusters,
                        "snapshots": {name: src.commit for name, src in sources.repositories.items()},
                        "comparison": comparison.description,
                    }
                    if resume:
                        prior = json.loads(Path(checkpoint).read_text(encoding="utf-8"))
                        if prior != json.loads(json.dumps(manifest)):
                            raise ValueError("Checkpoint must match the same PR and shard plan")
                    else:
                        write_checkpoint(Path(checkpoint), manifest)
                per_shard_turns = max(20, (max_turns // len(clusters)) + 10) if max_turns else None

                def _run_shard(cluster):
                    shard_ckpt = None
                    if checkpoint is not None:
                        ckpt_p = Path(checkpoint)
                        shard_ckpt = ckpt_p.with_name(f"{ckpt_p.stem}_{cluster['shard_id']}{ckpt_p.suffix}")
                    with ExitStack() as shard_stack:
                        s_repo = shard_stack.enter_context(
                            open_repository(
                                repo.source_info["path"],
                                None if repo.source_info["kind"] == "directory" else repo.commit,
                                kind=repo.source_info["kind"],
                            )
                        )
                        s_up = None
                        if upstream is not None:
                            s_up = shard_stack.enter_context(
                                open_repository(
                                    upstream.source_info["path"],
                                    None if upstream.source_info["kind"] == "directory" else upstream.commit,
                                    name="upstream",
                                    kind=upstream.source_info["kind"],
                                )
                            )
                        s_rep = analyze(
                            s_repo,
                            model_factory(),
                            per_shard_turns,
                            upstream=s_up,
                            scenario=scenario,
                            symptom=symptom,
                            symptom_log=symptom_log,
                            base=base,
                            previous_release=previous_release,
                            community=community,
                            library=library,
                            max_seconds=per_shard_seconds,
                            max_stagnant_rounds=max_stagnant_rounds,
                            checkpoint=shard_ckpt,
                            resume=bool(resume and shard_ckpt and shard_ckpt.is_file()),
                            pr_metadata=pr_metadata,
                            _shard_scope=cluster,
                            _claims=claims,
                        )
                        return {**cluster, "report": s_rep}

                max_shard_workers = min(len(clusters), explicit_w if explicit_w > 0 else max(4, min(6, len(clusters))))
                per_shard_seconds = max_seconds
                if max_seconds and max_seconds > 0 and enable_critic:
                    per_shard_seconds = max_seconds - min(180, max_seconds // 5)
                with ThreadPoolExecutor(max_workers=max_shard_workers) as pool:
                    futures = [(c, pool.submit(_run_shard, c)) for c in clusters]
                    shard_results = []
                    for card, future in futures:
                        try:
                            shard_results.append(future.result())
                        except Exception as exc:
                            # Never credit an unstarted/failed owner or lose completed siblings.
                            shard_results.append({**card, "report": {
                                "commit": repo.commit,
                                "snapshots": {name: info["commit"] for name, info in snapshots.items()},
                                "scenario_supplied": bool(scenario),
                                "investigation_status": "interrupted", "review_status": "partial",
                                "interruption_reason": f"{type(exc).__name__}: {str(exc)[:200]}",
                            }})
                merged = merge_shard_reports(shard_results, comparison=comparison, pr_metadata=pr_metadata)
                if upstream_skew:
                    merged["upstream_version_skew"] = upstream_skew
                if enable_critic and merged.get("issue_summary", {}).get("supported"):
                    critic_repos = {"target": repo}
                    if upstream is not None:
                        critic_repos["upstream"] = upstream
                    merged = run_critic_pass(merged, model_factory(), repositories=critic_repos)
                return merged

        active_changed = (
            _shard_scope["paths"]
            if _shard_scope is not None
            else (active_prod_paths if active_prod_paths else (prod_paths if prod_paths else (comparison.paths if comparison else [])))
        )
        non_modified_statuses = (
            {
                p: st
                for p, st in (getattr(comparison, "path_statuses", None) or {}).items()
                if st != "modified" and (p in active_changed or st == "deleted")
            }
            if comparison
            else {}
        )
        candidates = [] if swarm_task or investigation_mode == "pr_diff" else plan_paths(repo, changed_set)
        pr_diff_excerpt = ""
        full_shard_diff_text = ""
        changed_hunks: list[dict] = []
        static_program_facts: dict = {}
        if investigation_mode == "pr_diff" and comparison is not None and active_changed:
            from rsi_analysis.inputs.paths import extract_scenario_tokens, site_score

            scen_tokens = [t.lower() for t in extract_scenario_tokens(scenario)] if scenario else []
            statuses_map = getattr(comparison, "path_statuses", None) or {}
            full_diffs: dict[str, str] = {}
            file_diff_Weight: dict[str, tuple[int, int, int, int]] = {}
            for cpath in active_changed:
                is_rt = int(_is_runtime_changed_path(cpath))
                raw_diff = ""
                changed_line_cnt = 0
                if is_rt:
                    try:
                        diff_lines: list[str] = []
                        offset = 0
                        for _ in range(45):  # up to 2,700 diff lines so tail hunks in 5K-line files are seen
                            ch = comparison.read_change(cpath, offset=offset)
                            if not isinstance(ch, dict):
                                break
                            if isinstance(ch.get("diff"), str):
                                diff_lines = ch["diff"].splitlines()
                                break
                            chunk_lines = ch.get("lines")
                            if isinstance(chunk_lines, list):
                                diff_lines.extend(str(x) for x in chunk_lines)
                            nxt = ch.get("next_offset")
                            if not isinstance(nxt, int) or nxt <= offset:
                                break
                            offset = nxt
                        raw_diff = "\n".join(diff_lines)
                        changed_line_cnt = sum(
                            1 for ln in diff_lines
                            if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---"))
                        )
                    except Exception:
                        raw_diff = ""
                full_diffs[cpath] = raw_diff
                low_blob = (cpath + "\n" + raw_diff[:12000]).lower() if scen_tokens else ""
                scen_hits = sum(1 for tok in scen_tokens if tok in low_blob) if scen_tokens else 0
                is_mod_existing = int(statuses_map.get(cpath, "modified") == "modified")
                s_score = int(site_score({"path": cpath, "preview": cpath}))
                file_diff_Weight[cpath] = (is_rt, scen_hits, is_mod_existing * 2 + min(20, changed_line_cnt // 40), s_score)

            active_changed = sorted(
                active_changed,
                key=lambda p: tuple(-x for x in file_diff_Weight[p]) + (p,),
            )

            diff_chunks: list[str] = []
            diff_budget = 14000
            used_chars = 0
            per_file_hunks: list[list[dict]] = []
            for cpath in active_changed[:32]:
                raw_diff = full_diffs.get(cpath) or ""
                if not raw_diff:
                    continue
                fh = _extract_changed_hunks(cpath, raw_diff, max_per_file=6)
                if fh:
                    per_file_hunks.append(fh)
                if used_chars < diff_budget:
                    remaining = diff_budget - used_chars
                    snippet = raw_diff[: min(remaining, 2200)]
                    diff_chunks.append(f"### {cpath}\n{snippet}")
                    used_chars += len(snippet)
            # Round-robin interleave hunks across prioritized files so no single file
            # starves trailing core runtime files out of the 32-hunk coverage gate.
            max_hunk_depth = max((len(fh) for fh in per_file_hunks), default=0)
            for depth_idx in range(max_hunk_depth):
                for fh in per_file_hunks:
                    if depth_idx < len(fh) and len(changed_hunks) < 32:
                        changed_hunks.append(fh[depth_idx])
            pr_diff_excerpt = "\n\n".join(diff_chunks)
            full_shard_diff_text = "\n".join(d for d in full_diffs.values() if d)
            try:
                static_program_facts = extract_pr_static_facts(repo, comparison, active_changed)
            except Exception:
                static_program_facts = {}
        active_cc = active_cross_cutting_phases(
            scenario=None if swarm_task else scenario,
            symptom="\n".join(x for x in (symptom or "", symptom_log_text[:8000]) if x) or None,
            changed_paths=active_changed if comparison else (),
        )
        if runtime_facts.get("rank_path_divergence", {}).get("divergent") and "cross_replica_sync" not in active_cc:
            active_cc.append("cross_replica_sync")
        sym_leads = symptom_leads(
            sources,
            "\n".join(x for x in (symptom or "", symptom_log_text) if x),
        ) if (symptom or symptom_log_text) else []
        scen_leads = scenario_leads(sources, scenario) if (scenario and (not swarm_task or swarm_task.get("has_user_scenario"))) else []
        topo_leads = topology_leads(sources, active_cc) if active_cc else {}

        # In non-PR modes (full branch, repo snapshot, deployment scenario, or log/symptom analysis),
        # automatically run deterministic AST static facts on anchor Python files (zero LLM cost).
        if swarm_task:
            static_program_facts = swarm_task.get("static_program_facts", {})
        elif not static_program_facts and investigation_mode != "pr_diff":
            anchor_py: list[str] = []
            for entry in sym_leads + scen_leads:
                if entry.get("repo") == "target" and str(entry.get("path", "")).endswith(".py"):
                    if entry["path"] not in anchor_py:
                        anchor_py.append(entry["path"])
            for entries in topo_leads.values():
                for entry in entries:
                    if entry.get("repo") == "target" and str(entry.get("path", "")).endswith(".py"):
                        if entry["path"] not in anchor_py:
                            anchor_py.append(entry["path"])
            if not anchor_py and candidates:
                for cand in candidates:
                    cpath = cand.get("path") if isinstance(cand, dict) else str(cand)
                    if cpath and cpath.endswith(".py") and cpath in repo.files and cpath not in anchor_py:
                        anchor_py.append(cpath)
            if anchor_py:
                try:
                    static_program_facts = extract_pr_static_facts(repo, None, anchor_py[:16])
                except Exception:
                    static_program_facts = {}

        # Also promote orthogonal cross-cutting dimensions deterministically when AST static facts
        # or full shard diffs detect a concrete cross-cutting hazard (never truncated by the 14KB
        # prompt excerpt budget).
        fact_driven_cc: list[str] = []
        if static_program_facts.get("collective_asymmetry_hazards"):
            fact_driven_cc.append("cross_replica_sync")
        if static_program_facts.get("triton_kernel_hazards"):
            fact_driven_cc.append("execution_mode_parity")
        if any(
            static_program_facts.get(k)
            for k in (
                "attribute_type_splits",
                "thread_lock_asymmetry",
                "teardown_pairing_asymmetry",
                "swallowed_error_on_bool_restore",
                "asymmetric_inflight_drain",
            )
        ):
            fact_driven_cc.append("async_step_handoff")
        diff_probe_text = full_shard_diff_text or pr_diff_excerpt
        if investigation_mode == "pr_diff" and diff_probe_text:
            for dim in _detect_diff_cross_cutting_phases(diff_probe_text):
                if dim not in fact_driven_cc:
                    fact_driven_cc.append(dim)
            if (
                "execution_mode_parity" not in fact_driven_cc
                and scenario
                and any(k in scenario.lower() for k in ("cuda-graph", "cudagraph", "compilation-config", "torch.compile"))
                and _DIFF_EXEC_MODE_RE.search(diff_probe_text)
            ):
                fact_driven_cc.append("execution_mode_parity")
        for dim in fact_driven_cc:
            if dim not in active_cc:
                active_cc.append(dim)

        # Activate orthogonal cross-cutting phases as mandatory rotation/convergence phases
        # whenever a deployment scenario, runtime symptom/log, or concrete cross-cutting AST fact is present.
        has_incident = bool(symptom or runtime_facts)
        required_cc = active_cc if (scenario or has_incident) else fact_driven_cc
        enforce_cc = bool(required_cc)
        active_phases = list(LIFECYCLE_PHASES) + (required_cc if enforce_cc else [])
        if _shard_scope:
            active_phases = list(_shard_scope["required_phases"])
            # Preserve any orthogonal cross-cutting invariant concretely triggered by
            # this shard's own diff or AST facts so a shard never misses an in-file
            # execution-mode or concurrency hazard due to a narrow primary phase label.
            for dim in fact_driven_cc:
                if dim not in active_phases and len(active_phases) < 3:
                    active_phases.append(dim)
            required_cc = [ph for ph in active_phases if ph not in LIFECYCLE_PHASES]
            enforce_cc = bool(required_cc)
            topo_leads = {k: v for k, v in topo_leads.items() if k in required_cc}
        if swarm_task:
            active_phases = swarm_task["required_phases"]
            required_cc = [ph for ph in active_phases if ph not in LIFECYCLE_PHASES]
            enforce_cc = bool(required_cc)
            investigation_mode = "swarm_task"
        active_phase_map = {p: ALL_PHASES[p] for p in active_phases}
        effective_mode = "incident_attribution" if has_incident else investigation_mode
        effective_symptom = symptom or (
            f"Runtime log forensics from {runtime_facts.get('log_summary', {}).get('path', 'symptom_log')}"
            if runtime_facts
            else None
        )
        context = {
            "scenario": scenario,
            **({"swarm_task": {k: v for k, v in swarm_task.items() if k != "static_program_facts"}}
               if swarm_task else {}),
            **({"symptom": effective_symptom} if effective_symptom else {}),
            **({"runtime_facts": runtime_facts} if runtime_facts else {}),
            "investigation_mode": effective_mode,
            "scope": "joint_runtime" if upstream else "target_snapshot",
            "snapshots": snapshots,
            **(
                {"upstream_version_skew": upstream_skew}
                if (upstream_skew.get("skew_detected") or upstream_skew.get("in_repo_patches"))
                else {}
            ),
            "comparison": comparison.description if comparison else None,
            **({"changed_paths": active_changed[:80]} if comparison else {}),
            **({"changed_hunks": changed_hunks} if changed_hunks else {}),
            **({"pr_diff_excerpt": pr_diff_excerpt} if pr_diff_excerpt else {}),
            **({"static_program_facts": static_program_facts} if static_program_facts else {}),
            **({"deleted_paths": deleted_paths[:40]} if comparison and deleted_paths else {}),
            **({"changed_path_statuses": dict(list(non_modified_statuses.items())[:60])} if non_modified_statuses else {}),
            **({"non_production_changed_count": len(non_prod_paths)} if comparison and non_prod_paths else {}),
            **(
                {
                    "shard_scope": {
                        **{k: v for k, v in _shard_scope.items() if k != "paths"},
                        "required_phases": list(active_phases),
                    }
                }
                if _shard_scope is not None
                else {}
            ),
            **({"pr_metadata": pr_metadata} if pr_metadata else {}),
            "candidate_paths": candidates,
            "contract_leads": {} if swarm_task or investigation_mode == "pr_diff" else contract_leads(repo, changed_set),
            **({"scenario_leads": scen_leads} if scen_leads else {}),
            **({"symptom_leads": sym_leads} if sym_leads else {}),
            **({"topology_leads": topo_leads} if topo_leads else {}),
            "lifecycle_phases": active_phase_map,
            "active_phases": active_phases,
            **({"required_cross_cutting_phases": required_cc} if enforce_cc else {}),
            "handoff_guide": {phase: phase_guide(phase) for phase in active_phases},
            "analysis_methods": method_summaries,
            "community_lookup": {"enabled": community.enabled, "repositories": community.repositories,
                                 "public_queries": community.public_queries},
        }
        extra_tools["get_evidence"] = lambda read_id, start, end: evidence_excerpt(sources, read_id, start, end)

        def _analyze_static_facts_tool(paths, repo_name="target"):
            if not isinstance(paths, list) or not paths or len(paths) > 20:
                raise ValueError("Provide 1 to 20 repository-relative Python paths in paths")
            target_r = sources.repositories.get(repo_name)
            if target_r is None:
                raise ValueError(f"Unknown repository: {repo_name}")
            clean_paths = [str(p) for p in paths if isinstance(p, str) and p in target_r.files]
            if not clean_paths:
                return {"paths_checked": [], "facts": {}}
            comp_arg = comparison if repo_name == "target" else None
            return {
                "repo": repo_name,
                "paths_checked": clean_paths,
                "facts": extract_pr_static_facts(target_r, comp_arg, clean_paths),
            }

        extra_tools["analyze_static_facts"] = _analyze_static_facts_tool
        converge_prompt = build_investigation_prompt(
            (RESOURCES_DIR / "converge.md").read_text(encoding="utf-8"),
            investigation_mode=effective_mode,
            scenario=scenario if (not swarm_task or swarm_task.get("has_user_scenario")) else None,
            symptom=effective_symptom,
            active_cross_cutting=required_cc if enforce_cc else (),
            runtime_facts_block=format_runtime_facts_block(runtime_facts),
        )
        if _shard_scope:
            converge_prompt += (
                "\nPR ownership overrides generic lifecycle instructions. Only submit coverage and "
                "coverage_review for active_phases. Register and resolve concrete issues in their actual phase, "
                "including those outside your assigned phases. This does not transfer coverage ownership. "
                "Inspect your changed paths and trace each assigned phase "
                "across shard_scope.boundary_paths as needed. Check outgoing edges at their producer. "
                "Other owners handle their local phase. Consult peer_issues before opening an investigation. "
                "Do not repeat a peer hypothesis. Report independent counterevidence with its source. "
                "Explain not_applicable when an assigned dimension is unrelated to the PR."
            )
        if swarm_task:
            primary_repo = swarm_task.get("primary_repo") or "target"
            converge_prompt += (
                "\nYou own only swarm_task.required_phases. Cover normal execution, error and cancellation "
                "and outgoing_edges, including direct prefill to decode without transfer, decode rescheduling "
                "and cleanup before resource reuse where applicable. Record actual outgoing boundaries with "
                f"their source evidence. Read each assigned {primary_repo} phase_entries file before closing its phase. "
                "Consult peer_issues before opening a hypothesis. Use focus_files, upstream_entries and priority_methods first. "
                "Read adjacent code for a specific edge only. Other phase owners handle their own broad audits. "
                "For a missing edge owned by another task, set handoff_phase on a source-backed open issue, "
                "give a precise next_read, then leave that issue for the coordinator. "
                "Only submit coverage and coverage_review for your assigned phases. "
                "A handoff task resolves only the supplied issue IDs, keeping the original scope and phase. "
                "Use the preloaded local citations. Submit no coverage updates and finish with coverage_review=[] "
                "for handoff tasks."
            )
            if primary_repo == "upstream":
                converge_prompt += (
                    "\nThis is a joint-runtime upstream engine shard: audit repo='upstream' focus_files as "
                    "first-class runtime code (e.g. scheduler loops, preemption/eviction, KV offload/cache state "
                    "machines, async handoffs) AND cross-check plugin hooks in repo='target' (target_entries). "
                    "Report concrete defects in either upstream or the upstream-plugin boundary with exact source evidence."
                )
        report = investigate(sources, model, converge_prompt,
                             context, lambda call: run_tool(call, sources, extra_tools), call_limit=max_turns,
                             max_seconds=max_seconds, max_stagnant_rounds=max_stagnant_rounds,
                             checkpoint=checkpoint, resume=resume, issue_claims=_claims)
        if runtime_facts:
            report["runtime_facts"] = runtime_facts
        report["community_lookup"] = {"enabled": community.enabled, "requests": community.requests,
                                      "searches": community.searches,
                                      "fixes_read": [fix["url"] for fix in community.fixes.values()]}
        report["method_proposals"] = method_proposals
        report["analysis_mode"] = comparison.mode if comparison else "snapshot"
        if comparison:
            report["comparison"] = comparison.description
            report["changed_paths"] = comparison.paths
            report["pr_verdict"] = build_pr_verdict(report)
        if pr_metadata:
            report["pr_metadata"] = pr_metadata
        if upstream_skew:
            report["upstream_version_skew"] = upstream_skew
        return report
    lifecycle = None
    saved_reviews = {}
    survey_progress, survey_reads, survey_calls = {}, [], 0
    if scenario is None and comparison is None and max_turns >= 12:
        lifecycle, saved_reviews, survey_progress, survey_reads, survey_calls = survey_lifecycle(
            sources, model, methods, patterns, snapshots, max_calls=min(13, max_turns - 4),
        )
    survey_status = {
        phase: {key: value for key, value in row.items() if key not in ("path", "check")}
        for phase, row in survey_progress.items()
    }
    community_review, community_reads, community_calls = None, [], 0
    community_context = None
    if survey_progress and community.enabled and max_turns - survey_calls >= 9:
        community_review, community_reads, community_calls = investigate_community(
            model, community, survey_progress, lambda call: run_tool(call, sources), sources.cite, snapshots=snapshots,
        )
        community_context = {key: community_review[key] for key in ("status", "doubt", "lesson", "reason")
                             if key in community_review}
        if "verification" in community_review:
            community_context["verification"] = {key: value for key, value in community_review["verification"].items()
                                                 if key != "evidence"}
    candidates = plan_paths(repo, changed_set)
    leads = contract_leads(repo, changed_set)
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps({
            "scenario": scenario,
            "scope": "joint_runtime" if upstream else "target_snapshot",
            "snapshots": snapshots,
            "comparison": {**comparison.description, **comparison.list_changes()} if comparison else None,
            "contract_leads": leads,
            "rounds_remaining": max_turns - survey_calls - community_calls,
            "candidate_paths": candidates,
            "initial_reads": (survey_reads + community_reads) or [
                numbered_read(read) for read in initial_reads(repo, candidates, leads, changed_set)],
            **({"lifecycle_survey": survey_status, "accepted_plan": lifecycle, "saved_stage_reviews": list(saved_reviews.values())}
               if survey_status else {}),
            "call_chain_frontier": [
                {"phase": phase, "resource": row["call_chain"]["resource"],
                 "configuration": row["call_chain"]["configuration"], "missing": row["call_chain"]["missing"]}
                for phase, row in survey_progress.items() if row.get("call_chain", {}).get("missing")
            ],
            **({"community_followup": community_context} if community_context is not None else {}),
            "lifecycle_phases": LIFECYCLE_PHASES,
            "handoff_guide": {phase: phase_guide(phase) for phase in LIFECYCLE_PHASES},
            "analysis_methods": method_summaries,
            "community_lookup": {"enabled": community.enabled, "repositories": community.repositories,
                                 "request_budget": community.budget, "public_queries": community.public_queries},
        })},
    ]
    turn = survey_calls + community_calls
    protocol_errors = protocol_retries = tool_errors = 0
    first_plan_round = min((row["round"] for row in survey_progress.values() if "round" in row), default=None)
    followup_requested = False
    report_only = False

    def attach_run_details(report):
        report["candidate_paths"] = candidates
        report["scenario_supplied"] = scenario is not None
        report["model_rounds"] = turn + protocol_retries + int(report_only)
        report["analysis_stats"] = {
            "analysis_rounds": turn, "protocol_errors": protocol_errors,
            "protocol_retries": protocol_retries, "inspection_errors": tool_errors,
            "first_plan_round": first_plan_round,
            "followup_requested": followup_requested,
            "extra_report_call": report_only,
            "saved_review_stages": list(saved_reviews),
        }
        if survey_progress:
            report["lifecycle_survey"] = {"model_calls": survey_calls, "phases": survey_progress}
        if community_review is not None:
            report["community_followup"] = {**community_review, "model_calls": community_calls}
        report["method_proposals"] = method_proposals
        report["community_lookup"] = {
            "enabled": community.enabled, "requests": community.requests,
            "fixes_read": [fix["url"] for fix in community.fixes.values()],
            "local_patterns_offered": offered_patterns,
            "searches": community.searches,
        }
        report["analysis_mode"] = comparison.mode if comparison else "snapshot"
        if comparison:
            report["comparison"] = comparison.description
            if base:
                report["merge_base"] = comparison.baseline.commit
            report["changed_path_count"] = len(changed_set)
        return report

    def recover_report(reason):
        report = finish(sources, report_plan(lifecycle), patterns, methods, findings=[], open_questions=[],
                        stage_reviews=list(saved_reviews.values()))
        report["review_status"] = "partial"
        report["final_submission"] = {"status": "recovered", "error": reason}
        return attach_run_details(report)

    while turn < max_turns or (lifecycle is not None and not report_only):
        report_only = turn == max_turns
        if report_only:
            feedback = json.loads(messages[-1]["content"])
            feedback.update(
                instruction="Investigation is closed. Submit only submit_report using the accepted stages and existing reads. Correct any tool_error above. Leave unsupported hypotheses as open questions.",
                accepted_stages=[(s["id"], s["phase"], s["status"]) for s in lifecycle["stages"]],
                read_ranges={rid: [r["path"], r["start"], r["end"]] for repo in sources.repositories.values() for rid, r in repo.reads.items()},
                action_example={"tool": "submit_report", "args": {"stage_reviews": [], "findings": [], "open_questions": []}},
            )
            messages[-1]["content"] = json.dumps(feedback)
        try:
            reply = model.respond(messages)
        except (ValueError, OSError, subprocess.TimeoutExpired) as error:
            if report_only:
                return recover_report(f"Final report request failed: {error}")
            raise
        messages.append({"role": "assistant", "content": reply})
        try:
            parsed = parse_action(reply)
        except ValueError as error:
            protocol_errors += 1
            if report_only:
                return recover_report(f"Invalid final report action: {error}")
            if protocol_retries < 2:
                protocol_retries += 1
            else:
                turn += 1
            messages.append({"role": "user", "content": json.dumps({
                "protocol_error": str(error), "instruction": "Return exactly one JSON action. No prose or Markdown.",
                "turns_remaining": max_turns - turn,
            })})
            continue
        if not report_only:
            turn += 1
        try:
            action = parsed.get("tool")
            if report_only and action != "submit_report":
                raise ValueError("The final response must be submit_report")
            if action == "submit_report":
                if lifecycle is None:
                    raise ValueError("Submit a lifecycle plan before submitting a report")
                submission = parsed["args"]
                args = {field: submission[field] for field in ("stage_reviews", "findings", "open_questions")
                        if field in submission}
                ignored_fields = sorted(submission.keys() - args.keys())
                defaulted_fields = [field for field in ("findings", "open_questions") if field not in args]
                for field in defaulted_fields:
                    args[field] = []
                incoming = args.pop("stage_reviews", [])
                plan = report_plan(lifecycle)
                if report_only:
                    report = finish_last_submission(sources, plan, patterns, methods, incoming, saved=saved_reviews, **args)
                else:
                    reviews = merge_stage_reviews(saved_reviews, incoming)
                    report = finish(sources, plan, patterns, methods, stage_reviews=reviews, **args)
                if upstream and not followup_requested and max_turns - turn >= 2:
                    repositories_without_review = [name for name, row in report["source_coverage"].items()
                                                   if not row["reviewed_phases"]]
                    if repositories_without_review:
                        followup_requested = True
                        messages.append({"role": "user", "content": json.dumps({
                            "source_gap": repositories_without_review, "turns_remaining": max_turns - turn,
                            "instruction": "Before reporting, inspect a relevant runtime boundary in the named source and cite it in a stage review. If you cannot resolve the boundary, record the gap.",
                        })})
                        continue
                if not report["findings"] and not followup_requested and max_turns - turn >= 2:
                    next_read = next_focused_read(report)
                    if next_read:
                        followup_requested = True
                        messages.append({"role": "user", "content": json.dumps({
                            "follow_up": next_read, "turns_remaining": max_turns - turn,
                            "instruction": "Try this decisive read in the supplied sources, then update your report. If the necessary evidence is external, state the dependency and submit.",
                        })})
                        continue
                if ignored_fields:
                    report["ignored_submission_fields"] = ignored_fields
                if defaulted_fields:
                    report["defaulted_submission_fields"] = defaulted_fields
                return attach_run_details(report)
            if action == "submit_plan":
                revised = lifecycle_plan(sources, previous=lifecycle, **parsed["args"])
                previous_stages = {stage["id"]: stage for stage in lifecycle["stages"]} if lifecycle else {}
                saved_reviews = {stage["id"]: saved_reviews[stage["id"]] for stage in revised["stages"]
                                 if stage["id"] in saved_reviews and stage == previous_stages.get(stage["id"])
                                 and revised["scenario"] == lifecycle["scenario"]}
                lifecycle = revised
                if first_plan_round is None:
                    first_plan_round = turn
                result = {"plan_accepted": True, "focus": lifecycle["focus"]}
                mapped = {s["phase"]: s["status"] for s in lifecycle["stages"]}
                for stage in lifecycle["stages"]:
                    if stage["id"] in saved_reviews:
                        mapped[stage["phase"]] = "reviewed"
                result["phase_status"] = {p: mapped.get(p, "unresolved") for p in LIFECYCLE_PHASES}
                if lifecycle["focus"]:
                    phase = next(s["phase"] for s in lifecycle["stages"] if s["id"] == lifecycle["focus"][0])
                    result["focus_guidance"] = {"phase": phase, **phase_context(phase)}
            elif action == "save_stage_review":
                if lifecycle is None:
                    raise ValueError("Submit a lifecycle plan before saving a stage review")
                review = parsed["args"]
                rows = stage_coverage(sources, lifecycle, [review], methods, patterns)
                stage_id = review_stage_id(review)
                saved_reviews[stage_id] = review
                row = rows[stage_id]
                result = {"review_saved": stage_id, "outcomes": [
                    {"method_id": m["method_id"], "outcome": m["outcome"], "next_read": m.get("next_read")}
                    for m in row["methods"]
                ]}
            else:
                calls = items(parsed.get("calls", [parsed]), "calls", minimum=1, maximum=6)
                result = {"results": [run_tool(call, sources, extra_tools) for call in calls]}
                tool_errors += sum("tool_error" in entry for entry in result["results"])
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            if report_only:
                return recover_report(f"Final report rejected: {error}")
            result = {"tool_error": str(error)}
        result["turns_remaining"] = max_turns - turn
        if lifecycle is None and turn >= 2:
            result["next_step"] = "Submit a partial plan for the first evidenced path as soon as possible; other phases can wait."
        elif lifecycle and lifecycle["focus"] and turn < max_turns - 1:
            primary = next(stage for stage in lifecycle["stages"] if stage["id"] == lifecycle["focus"][0])
            result["focused_check"] = primary["checks"][0]
            if max_turns - turn <= 4:
                result["next_step"] = "Balance a decisive read for the focused check with unexamined lifecycle boundaries. Reserve the last action for the report."
        if upstream and 2 <= turn < max_turns and not upstream.reads:
            result["source_gap"] = (
                "No upstream source has been read. In your next inspection batch, use repo=upstream to read an actual "
                "caller, base implementation, request entry or decode path. Use snapshots.upstream.lifecycle_hints "
                "or find_definitions with repo=both and read_matches=1."
            )
        if lifecycle and turn < max_turns:
            mapped_phases = {s["phase"] for s in lifecycle["stages"] if s["status"] in ("mapped", "not_applicable")}
            result["unmapped_phases"] = [phase for phase in LIFECYCLE_PHASES if phase not in mapped_phases]
            if max_turns - turn <= 3:
                result["accepted_stages"] = [(s["id"], s["phase"], s["status"]) for s in lifecycle["stages"]]
                result["plan_reminder"] = "Reuse these stage IDs. If new source maps an unresolved phase, submit its plan update before reviewing it; do not invent a new stage ID only in the report."
        result["community_requests_remaining"] = max(0, community.budget - community.requests)
        messages.append({"role": "user", "content": json.dumps(result)})
    raise ValueError(f"No valid report within {max_turns} analysis rounds ({protocol_errors} protocol errors, {tool_errors} inspection errors).")


def run_tool(call, sources, extra_tools=None):
    name = None
    try:
        name, args = call["tool"], call["args"]
        if not isinstance(args, dict):
            raise ValueError("Expected an args object")
        if isinstance(name, str) and extra_tools and name in extra_tools:
            return {"tool": name, "result": extra_tools[name](**args)}
        if name not in SOURCE_TOOLS:
            raise ValueError("Unknown inspection tool")
        args = dict(args)
        for int_key in ("start", "end", "center", "offset", "limit", "read_matches"):
            if isinstance(args.get(int_key), str) and args[int_key].strip().isdigit():
                args[int_key] = int(args[int_key].strip())
        repo_name = args.pop("repo", "target")
        if repo_name == "both":
            if "upstream" not in sources.repositories or name == "read_file":
                raise ValueError("Use repo=both for searches when a paired upstream is available; read files by repository")
            results = {
                repo: run_tool({"tool": name, "args": {**args, "repo": repo}}, sources)
                for repo in ("target", "upstream")
            }
            return {"tool": name, "repo": "both", "result": results}
        if repo_name not in sources.repositories:
            raise ValueError("Requested repository is unavailable")
        repo = sources.repositories[repo_name]
        if name == "read_file" and isinstance(args.get("path"), str) and args["path"] not in repo.files:
            missing_path = args["path"]
            present_in = [other for other, other_repo in sources.repositories.items() if missing_path in other_repo.files]
            if present_in:
                hint = (
                    f"Path does not exist in repo='{repo_name}' (likely added or deleted by the diff), "
                    f"but exists in {present_in}. Use repo='{present_in[0]}' or read_change instead."
                )
            else:
                hint = (
                    f"Path is not a tracked file in repo='{repo_name}'. "
                    "Use list_files or search_code to locate the actual path."
                )
            return {
                "tool": name,
                "repo": repo_name,
                "result": {
                    "path": missing_path,
                    "status": "path_absent_in_snapshot",
                    "present_in": present_in,
                    "hint": hint,
                },
            }
        read_matches = args.pop("read_matches", 0) if name == "find_definitions" else 0
        if type(read_matches) is not int or not 0 <= read_matches <= 2:
            raise ValueError("read_matches must be an integer from 0 through 2")
        try:
            result = getattr(repo, name)(**args)
        except ValueError as err:
            # Soft EOF clamping for LLM read_file calls: clamp to file tail instead of triggering controller_errors
            if name == "read_file" and "Requested line is past the last line (" in str(err):
                m_eof = re.search(r"last line \((\d+)\)", str(err))
                total_lines = int(m_eof.group(1)) if m_eof else 0
                if total_lines > 0:
                    span = 40
                    if isinstance(args.get("start"), int) and isinstance(args.get("end"), int) and args["end"] >= args["start"]:
                        span = min(args["end"] - args["start"], 79)
                    tail_start = max(1, total_lines - span)
                    result = repo.read_file(args["path"], tail_start, total_lines)
                    result["note"] = f"Requested line was past EOF ({total_lines}); clamped to file tail {tail_start}..{total_lines}."
                else:
                    raise
            else:
                raise
        if read_matches:
            result["reads"] = []
            implementations = [hit for hit in result["matches"] if hit.get("kind") in ("implementation", "class")]
            for match in (implementations or result["matches"])[:read_matches]:
                line = match["line"]
                body = match.get("body_line", line)
                try:
                    if match["kind"] == "implementation" and body - line < 60:
                        read = repo.read_file(match["path"], line, max(line + 24, body + 19))
                    else:
                        center = body if match["kind"] == "implementation" else line
                        read = repo.read_file(match["path"], center=center)
                except ValueError as error:
                    result["reads"].append({"path": match["path"], "line": match["line"], "error": str(error)})
                else:
                    definition = {key: match[key] for key in ("qualified_name", "kind", "line")}
                    result["reads"].append({**numbered_read(read), "definition": definition})
        return {"tool": name, "repo": repo_name, "result": numbered_read(result) if name == "read_file" else result}
    except (OSError, ValueError, TypeError, KeyError, AttributeError, subprocess.TimeoutExpired) as error:
        return {"tool": name, "tool_error": str(error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", help="Local Git repository, extracted source tree, or bundle with vLLM and vLLM-Ascend")
    parser.add_argument("--ref", help="Git commit, branch, or tag (Git default: HEAD; omit for source exports)")
    parser.add_argument("--source-kind", choices=("auto", "directory"), default="auto", help="Force directory mode for an export inside another Git repository")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--base", help="Inspect branch changes from the common ancestor with this Git ref")
    comparison.add_argument("--previous-release", help="Compare directly to this local Git tag or commit, including divergent releases")
    parser.add_argument("--upstream", help="Matching upstream Git repository or extracted source directory")
    parser.add_argument("--upstream-ref", help="Matching upstream Git ref (omit for exports; Git default: HEAD)")
    parser.add_argument("--scenario", help="Deployment settings or behavior to investigate")
    parser.add_argument("--symptom", help="Observed runtime symptom / incident summary (text or @file, up to 4000 chars) for incident attribution mode")
    parser.add_argument("--symptom-log", type=Path, help="Arbitrarily large crash/hang log file for deterministic runtime_facts forensics (does not count toward --symptom char limit)")
    parser.add_argument("--community", choices=("online", "off"), default="online", help="On-demand community fix lookup (default: online)")
    parser.add_argument("--community-repo", action="append", help="Searchable GitHub owner/repository (repeatable)")
    parser.add_argument("--community-budget", type=int, default=12, help="GitHub HTTP request budget per analysis (default: 12)")
    parser.add_argument("--community-public-queries", action="store_true", help="Search GitHub with predefined public terms for each phase")
    parser.add_argument("--methods-store", type=Path, default=RESOURCES_DIR / "learned_methods.json", help="Read-only learned-method snapshot")
    parser.add_argument("--provider", default="chat", choices=("chat", "codex", "antigravity"), help="Model backend (default: chat)")
    parser.add_argument("--model-url", help="Full chat completions URL (or RSI_MODEL_URL)")
    parser.add_argument("--model", help="Override the selected provider's model name")
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high", "xhigh", "max", "ultra"),
                        help="Explicit reasoning effort for chat (OpenAI/NewAPI/DeepSeek), codex, or antigravity providers")
    parser.add_argument("--codex-base-url", help="Explicit Codex Responses API endpoint; uses existing CLI authentication")
    parser.add_argument("--json-mode", choices=("auto", "on", "off"), default="auto",
                        help="Request JSON object output from the chat provider (auto enables it for the official DeepSeek endpoint)")
    parser.add_argument("--model-timeout", type=int, help="Seconds per single model call (default: 300; pass 0 for unlimited)")
    parser.add_argument("--max-turns", type=int, help="Optional interruption limit on model calls; does not determine completion")
    parser.add_argument("--max-seconds", type=int, default=0, help="Optional total runtime limit between calls (default: 0, disabled)")
    parser.add_argument("--max-stagnant-rounds", type=int, default=0,
                        help="Optional safety cutoff after N consecutive calls without state/evidence progress (default: 0, disabled; model self-converges)")
    parser.add_argument("--checkpoint", type=Path, help="Save the investigation state and source read ranges to this file")
    parser.add_argument("--resume", action="store_true", help="Resume the supplied checkpoint with the same source and scope")
    parser.add_argument("--multi-agent", choices=("auto", "on", "off"), default="auto",
                        help="Multi-agent dispatch policy across blind, PR, scenario, and incident modes (default: auto)")
    parser.add_argument("--workers", type=int, default=0,
                        help="Parallel worker threads for multi-agent analysis (default: 0 = adaptive up to 4)")
    parser.add_argument("--full-repo-swarm", action="store_true",
                        help="Force N+1 multi-agent audit (equivalent to --multi-agent on for non-diff runs)")
    parser.add_argument("--swarm-shards", type=int, default=0,
                        help="Maximum subsystem shards for N+1 swarm (default: 0 = adaptive by repo size)")
    parser.add_argument("--swarm-workers", type=int, default=0,
                        help="Alias for --workers in swarm mode (default: 0 = adaptive up to 4)")
    parser.add_argument("--swarm-followup-rounds", type=int, default=1,
                        help="Maximum rounds of targeted cross-phase follow-ups (0 disables them)")
    parser.add_argument("--no-swarm-critic", action="store_true", help="Disable Stage-3 independent Critic pass")
    args = parser.parse_args()
    if args.codex_base_url and args.provider != "codex":
        parser.error("--codex-base-url requires --provider codex")
    if args.max_turns is not None and args.max_turns < 1:
        parser.error("--max-turns must be positive")
    if args.swarm_followup_rounds < 0:
        parser.error("--swarm-followup-rounds must be non-negative")
    if args.workers < 0 or args.swarm_workers < 0 or args.swarm_shards < 0:
        parser.error("--workers, --swarm-workers, and --swarm-shards must be non-negative")
    if args.max_seconds < 0:
        parser.error("--max-seconds must be non-negative")
    if args.max_stagnant_rounds < 0:
        parser.error("--max-stagnant-rounds must be non-negative")
    if args.resume and not args.checkpoint:
        parser.error("--resume requires --checkpoint")
    if args.checkpoint and not args.resume and args.checkpoint.exists():
        parser.error("Checkpoint already exists; use --resume or choose another path")
    if args.community_budget < 0:
        parser.error("--community-budget must be non-negative")
    if args.model_timeout is not None and args.model_timeout < 0:
        parser.error("--model-timeout must be non-negative (0 disables per-call timeout)")
    try:
        pr_metadata = None
        pr_spec = parse_pr_spec(args.repository)
        if pr_spec is not None:
            fetched = fetch_pr_checkout(pr_spec)
            args.repository = fetched["repo_path"]
            args.base = args.base or fetched["base"]
            args.ref = args.ref or fetched["ref"]
            pr_metadata = fetched["pr_metadata"]
        with ExitStack() as stack:
            pair = (
                discover_vllm_sources(args.repository, search_roots=default_upstream_search_roots())
                if not args.upstream
                else None
            )
            target_path, upstream_path = pair or (args.repository, args.upstream)
            target_kind = args.source_kind
            upstream_kind = (
                "directory"
                if upstream_path
                and args.source_kind == "directory"
                and not args.upstream_ref
                and not (Path(upstream_path) / ".git").exists()
                else "auto"
            )
            if pair:
                if not (target_path / ".git").exists() and not (target_path / "HEAD").is_file():
                    target_kind = "directory"
                if not (upstream_path / ".git").exists() and not (upstream_path / "HEAD").is_file():
                    upstream_kind = "directory"
            if args.upstream_ref and not upstream_path:
                parser.error("--upstream-ref requires an explicit or discovered upstream")
            repo = stack.enter_context(open_repository(target_path, args.ref, kind=target_kind))
            upstream = None
            if (
                args.upstream_ref is None
                and args.source_kind != "directory"
                and getattr(repo, "commit", None)
                and (not upstream_path or not ((Path(upstream_path) / ".git").exists() or ((Path(upstream_path) / "HEAD").is_file() and (Path(upstream_path) / "objects").is_dir())))
            ):
                upgraded = ensure_git_upstream_for_target(
                    target_path,
                    repo.commit,
                    upstream_path,
                    search_roots=default_upstream_search_roots(),
                )
                if upgraded is not None and str(upgraded) != str(upstream_path):
                    upstream_path = upgraded
                    upstream_kind = "auto"
            if upstream_path:
                up_p = Path(upstream_path)
                up_is_git_root = (up_p / ".git").exists() or ((up_p / "HEAD").is_file() and (up_p / "objects").is_dir())
                eff_upstream_ref = args.upstream_ref
                if (
                    eff_upstream_ref is None
                    and upstream_kind != "directory"
                    and up_is_git_root
                    and getattr(repo, "commit", None)
                ):
                    eff_upstream_ref = resolve_matching_upstream_ref(target_path, repo.commit, upstream_path)
                upstream = stack.enter_context(
                    open_repository(upstream_path, eff_upstream_ref, name="upstream", kind=upstream_kind)
                )
            if pr_metadata is not None:
                return run_analysis(args, repo, upstream, pr_metadata=pr_metadata)
            return run_analysis(args, repo, upstream)
    except (OSError, ValueError, subprocess.TimeoutExpired, shutil.Error) as error:
        print(f"rsi-analysis: {error}", file=sys.stderr)
        return 1


def run_analysis(args, repo, upstream, pr_metadata=None):
    call_timeout = resolve_model_timeout(args.model_timeout)

    def make_model():
        if args.provider == "codex":
            return CodexModel(args.model, timeout=call_timeout,
                              reasoning_effort=args.reasoning_effort, base_url=args.codex_base_url)
        if args.provider == "antigravity":
            return AntigravityModel(args.model, timeout=call_timeout,
                                    reasoning_effort=args.reasoning_effort)
        model_url = args.model_url or os.getenv("RSI_MODEL_URL", "")
        model_name = args.model or os.getenv("RSI_MODEL", "")
        return ChatModel(model_url, model_name, os.getenv("RSI_API_KEY"),
                         timeout=call_timeout, json_mode=args.json_mode,
                         reasoning_effort=args.reasoning_effort)

    model = make_model()
    raw_scenario = args.scenario
    if isinstance(raw_scenario, str) and raw_scenario.startswith("@"):
        raw_scenario = Path(raw_scenario[1:]).read_text(encoding="utf-8", errors="replace").strip()
    scenario = text_field(raw_scenario, "scenario", max_length=16000) if raw_scenario is not None else None
    raw_symptom = getattr(args, "symptom", None)
    if isinstance(raw_symptom, str) and raw_symptom.startswith("@"):
        raw_symptom = Path(raw_symptom[1:]).read_text(encoding="utf-8", errors="replace").strip()
    symptom = text_field(raw_symptom, "symptom", max_length=16000) if raw_symptom else None
    library = MethodLibrary(RESOURCES_DIR / "methods.json", args.methods_store)
    community = Community(args.community_repo or DEFAULT_REPOSITORIES, args.community_budget,
                          args.community == "online", public_queries=args.community_public_queries)
    effective_multi_agent = (
        "on" if getattr(args, "full_repo_swarm", False) else getattr(args, "multi_agent", "auto")
    )
    effective_workers = int(getattr(args, "workers", 0) or 0) or int(getattr(args, "swarm_workers", 0) or 0)
    explicit_shards = int(getattr(args, "swarm_shards", 0) or 0)
    enable_critic = not getattr(args, "no_swarm_critic", False)
    symptom_log_path = getattr(args, "symptom_log", None)

    dispatch_decision = None
    lead_paths: list[str] = []
    upstream_lead_paths: list[str] = []
    if not args.base and not args.previous_release and not getattr(args, "resume", False):
        if scenario or symptom or symptom_log_path:
            probe_sources = Sources(repo, upstream)
            if scenario:
                for entry in scenario_leads(probe_sources, scenario):
                    if entry.get("repo") == "target" and entry.get("path") and entry["path"] not in lead_paths:
                        lead_paths.append(entry["path"])
                    elif entry.get("repo") == "upstream" and entry.get("path") and entry["path"] not in upstream_lead_paths:
                        upstream_lead_paths.append(entry["path"])
            if symptom or symptom_log_path:
                log_snippet = ""
                if symptom_log_path and Path(symptom_log_path).is_file():
                    try:
                        log_snippet = Path(symptom_log_path).read_text(encoding="utf-8", errors="replace")[:16000]
                    except OSError:
                        log_snippet = ""
                combined_sym = "\n".join(x for x in (symptom or "", log_snippet) if x)
                if combined_sym:
                    for entry in symptom_leads(probe_sources, combined_sym):
                        if entry.get("repo") == "target" and entry.get("path") and entry["path"] not in lead_paths:
                            lead_paths.append(entry["path"])
                        elif entry.get("repo") == "upstream" and entry.get("path") and entry["path"] not in upstream_lead_paths:
                            upstream_lead_paths.append(entry["path"])
        dispatch_decision = plan_swarm_dispatch(
            repo,
            upstream=upstream,
            scenario=scenario,
            symptom=symptom,
            symptom_log=symptom_log_path,
            lead_paths=lead_paths,
            upstream_lead_paths=upstream_lead_paths,
            mode=effective_multi_agent,
            max_shards=explicit_shards or None,
            workers=effective_workers or None,
        )

    if dispatch_decision and dispatch_decision["use_swarm"]:
        report = run_full_repo_blind_audit(
            repo,
            analyze_fn=analyze,
            model_factory=make_model,
            max_shards=dispatch_decision["max_shards"],
            workers=dispatch_decision["workers"],
            max_turns_per_shard=args.max_turns,
            max_stagnant_rounds=args.max_stagnant_rounds or None,
            max_followup_rounds=getattr(args, "swarm_followup_rounds", 1),
            max_seconds_per_shard=args.max_seconds or None,
            enable_critic=enable_critic,
            upstream=upstream,
            community=community,
            library=library,
            scenario=scenario,
            symptom=symptom,
            symptom_log=symptom_log_path,
            lead_paths=lead_paths,
            upstream_lead_paths=upstream_lead_paths,
        )
        report["dispatch_decision"] = dispatch_decision
    else:
        report = analyze(repo, model, args.max_turns, upstream=upstream, scenario=scenario, symptom=symptom,
                         symptom_log=symptom_log_path, base=args.base,
                         previous_release=args.previous_release, community=community, library=library,
                         max_seconds=args.max_seconds or None,
                         max_stagnant_rounds=args.max_stagnant_rounds or None,
                         checkpoint=args.checkpoint, resume=args.resume, pr_metadata=pr_metadata,
                         model_factory=make_model, multi_agent=effective_multi_agent,
                         workers=effective_workers, enable_critic=enable_critic)
    report["analysis_schema"] = "rsi.analysis/v1"
    report["model_provider"] = args.provider
    report["model_configuration"] = {"model": model.model}
    if args.provider in ("codex", "antigravity") or getattr(model, "reasoning_effort", None):
        report["model_configuration"]["reasoning_effort"] = getattr(model, "reasoning_effort", None)
    if args.provider == "codex":
        report["model_configuration"]["base_url"] = model.base_url
    output = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    sys.stdout.buffer.write(output.encode("utf-8", errors="backslashreplace"))
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
