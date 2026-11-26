#!/usr/bin/env python3
"""Outer-loop Recursive Self-Improvement (RSI) driver for rsi-analysis + rsi-mock.

Separates single-target delivery from post-delivery system evolution:
  - `score`:   Compute objective recall, false-positive, round, and cache-hit metrics
               by comparing an rsi-analysis report against rsi-mock manifest.tsv verdicts.
  - `evolve`:  Distill confirmed/missed findings into domain-agnostic method refinements
               in an isolated candidate store (enforcing MethodLibrary.record_local guards).
  - `gate`:    Verify the candidate store against unit tests and non-regression rules
               (false_positives == 0), then atomically promote to learned_methods.json or
               reject and log the decision to iteration_log.jsonl.
  - `history`: Display the generation-by-generation evolution ledger.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from convergence import _unwrap_json_envelope
from lifecycle import LIFECYCLE_PHASES
from method_library import MethodLibrary
from mock_bridge import validate_mock_gate

HERE = Path(__file__).resolve().parent


def score_run(
    report_path: Path,
    manifest_path: Path,
    *,
    target: str | None = None,
) -> dict:
    """Compare an rsi-analysis JSON report against verified verdicts in manifest.tsv."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    issues = report.get("issues") or []
    issues_by_id = {str(i.get("id", "")).strip(): i for i in issues if i.get("id")}

    active_ids = {
        iid for iid, row in issues_by_id.items()
        if row.get("status") in ("supported", "open")
        or (row.get("status") == "blocked" and (row.get("blocker") or {}).get("kind") == "runtime_evidence")
    }
    supported_ids = {iid for iid, row in issues_by_id.items() if row.get("status") == "supported"}

    confirmed_findings: list[str] = []
    negative_findings: list[str] = []
    with manifest_path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if target and row.get("target", "").strip() != target:
                continue
            verdict = (row.get("verdict") or "").strip().upper()
            raw_finding = (row.get("finding") or "").strip()
            # Support slash-grouped IDs like "R6/R8/R10"
            finding_ids = [tok.strip() for tok in raw_finding.split("/") if tok.strip()]
            if verdict == "CONFIRMED":
                confirmed_findings.extend(finding_ids)
            elif verdict in ("REFUTED", "UNREACHABLE"):
                negative_findings.extend(finding_ids)

    confirmed_set = sorted(set(confirmed_findings))
    negative_set = sorted(set(negative_findings))
    hits = [fid for fid in confirmed_set if fid in active_ids]
    missed = [fid for fid in confirmed_set if fid not in active_ids]
    false_positives = [fid for fid in negative_set if fid in supported_ids]

    usage = (report.get("model_usage") or {}).get("current_run") or {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    cache_hits = int(usage.get("prompt_cache_hit_tokens") or 0)
    cache_hit_rate = round(cache_hits / prompt_tokens, 4) if prompt_tokens > 0 else 0.0

    stats = report.get("analysis_stats") or {}
    return {
        "report": str(report_path),
        "manifest": str(manifest_path),
        "target": target,
        "investigation_status": report.get("investigation_status"),
        "interruption_reason": report.get("interruption_reason"),
        "rounds": int(report.get("model_rounds") or 0),
        "controller_errors": int(stats.get("controller_errors") or 0),
        "prompt_tokens": prompt_tokens,
        "cache_hit_tokens": cache_hits,
        "cache_hit_rate": cache_hit_rate,
        "issues_summary": report.get("issue_summary") or {},
        "confirmed_total": len(confirmed_set),
        "confirmed_hits": len(hits),
        "hit_ids": hits,
        "missed_confirmed": missed,
        "false_positives": len(false_positives),
        "false_positive_ids": false_positives,
        "recall": round(len(hits) / len(confirmed_set), 4) if confirmed_set else 1.0,
    }


def _load_proposals_from_model(
    report_path: Path,
    manifest_path: Path,
    *,
    target: str | None,
    provider: str,
    model_name: str | None,
    methods_base: Path,
) -> list[dict]:
    """Ask a model to distill confirmed/missed cases into domain-agnostic refinements."""
    score = score_run(report_path, manifest_path, target=target)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    methods = json.loads(methods_base.read_text(encoding="utf-8"))
    method_ids = [m["id"] for m in methods]

    if provider == "antigravity":
        from antigravity_model import AntigravityModel
        model = AntigravityModel(model_name, timeout=180)
    elif provider == "codex":
        from codex_model import CodexModel
        model = CodexModel(model_name, timeout=180)
    else:
        from main import ChatModel
        model = ChatModel(os.getenv("RSI_MODEL_URL", ""), model_name or os.getenv("RSI_MODEL", ""),
                          os.getenv("RSI_API_KEY"), timeout=120)

    sys_prompt = (
        "You are an RSI meta-learner. Distill verified reliability findings into reusable, "
        "domain-agnostic method refinements. STRICT RULES: "
        "1. NEVER include specific model names (DeepSeek, Qwen, GLM, Llama, etc.) or CamelCase class names. "
        "2. Describe only general structural patterns (queues, event lists, shared buffers, sibling entrypoints, cursors). "
        "3. Return ONLY a raw JSON array of objects, each with keys: "
        '{"method_id": one of ' + json.dumps(method_ids) + ', "case_ids": ["..."], "refinement": '
        '{"id": "snake_case_id", "phases": [...], "when": "...", "steps": ["..."], "countercheck": "...", "example": "..."}}.'
    )
    user_payload = {
        "scorecard": score,
        "issues": [
            {k: row.get(k) for k in ("id", "phase", "status", "question", "decision", "repair")}
            for row in (report.get("issues") or [])
            if row.get("status") in ("supported", "open", "blocked")
        ],
    }
    raw = model.respond([
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ])
    cleaned = _unwrap_json_envelope(raw)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, list):
        raise ValueError("Meta-learner must return a JSON array of refinement proposals")
    return parsed


def build_reflection_packet(
    report_path: Path,
    manifest_path: Path,
    *,
    target: str | None = None,
    methods_base: Path = HERE / "methods.json",
    current_store: Path = HERE / "learned_methods.json",
) -> dict:
    """Build a structured reflection packet combining CONFIRMED bugs, REFUTED false positives, and run diagnosis."""
    score = score_run(report_path, manifest_path, target=target)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    diagnosis = diagnose_runs([report_path])
    methods = json.loads(methods_base.read_text(encoding="utf-8"))
    method_ids = [m["id"] for m in methods]

    manifest_meta: dict[str, dict] = {}
    with manifest_path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if target and row.get("target", "").strip() != target:
                continue
            verdict = (row.get("verdict") or "").strip().upper()
            raw_finding = (row.get("finding") or "").strip()
            for tok in (t.strip() for t in raw_finding.split("/") if t.strip()):
                manifest_meta[tok] = {
                    "case_id": (row.get("case_id") or "").strip(),
                    "verdict": verdict,
                    "notes": (row.get("notes") or "").strip(),
                    "entry": (row.get("entry") or "").strip(),
                }

    confirmed_issues: list[dict] = []
    refuted_false_positives: list[dict] = []
    for issue in report.get("issues") or []:
        iid = str(issue.get("id") or "").strip()
        if not iid or iid not in manifest_meta:
            continue
        meta = manifest_meta[iid]
        compact = {
            "id": iid,
            "case_id": meta["case_id"],
            "phase": issue.get("phase"),
            "static_status": issue.get("status"),
            "runtime_verdict": meta["verdict"],
            "runtime_notes": meta["notes"],
            "question": issue.get("question"),
            "resource": issue.get("resource"),
            "configuration": issue.get("configuration"),
            "observation": issue.get("observation"),
            "decision": issue.get("decision"),
            "repair": issue.get("repair"),
        }
        if meta["verdict"] == "CONFIRMED":
            confirmed_issues.append(compact)
        elif meta["verdict"] == "REFUTED" and issue.get("status") == "supported":
            refuted_false_positives.append(compact)

    existing_entries = MethodLibrary(methods_base, current_store).load() if current_store.is_file() else []
    existing_summary = [
        {"method_id": e.get("method_id"), "id": e.get("id"), "phases": e.get("phases"), "when": e.get("when")}
        for e in existing_entries
    ]

    return {
        "target": target,
        "scorecard": score,
        "confirmed_issues": confirmed_issues,
        "refuted_false_positives": refuted_false_positives,
        "missed_confirmed_ids": score.get("missed_confirmed") or [],
        "diagnosis": {
            "protocol_error_signatures": diagnosis.get("protocol_error_signatures") or [],
            "flow_issues": diagnosis.get("flow_issues") or [],
        },
        "allowed_method_ids": method_ids,
        "allowed_phases": list(LIFECYCLE_PHASES),
        "existing_refinements": existing_summary,
    }


def _build_reflection_proposer(provider: str, model_name: str | None):
    """Build an LLM-backed meta-learner that distills CONFIRMED bugs & REFUTED false positives into refinements."""
    if provider == "antigravity":
        from antigravity_model import AntigravityModel
        model = AntigravityModel(model_name or "gemini-4-neon-medium", timeout=180)
    elif provider == "codex":
        from codex_model import CodexModel
        model = CodexModel(model_name, timeout=180)
    else:
        from main import ChatModel
        model = ChatModel(
            os.getenv("RSI_MODEL_URL", ""),
            model_name or os.getenv("RSI_MODEL", ""),
            os.getenv("RSI_API_KEY"),
            timeout=120,
        )

    def _propose(packet: dict, rejection_feedback: list[dict] | None) -> list[dict]:
        sys_prompt = (
            "You are an RSI inner-loop meta-learner. Distill verified execution feedback into reusable, "
            "domain-agnostic method refinements.\n"
            "GOALS:\n"
            "1. From `confirmed_issues` and `missed_confirmed_ids`, distill general structural detection steps.\n"
            "2. From `refuted_false_positives`, distill stricter `countercheck` / guard-verification rules "
            "so future runs do NOT raise false positives on already-guarded code.\n"
            "3. Avoid duplicating `existing_refinements` unless extending an existing refinement ID.\n"
            "STRICT ANTI-OVERFITTING RULES:\n"
            "- NEVER include specific model/project names (DeepSeek, Qwen, GLM, Llama, Mooncake, DSpark) "
            "or CamelCase class names.\n"
            "- `method_id` MUST be one of " + json.dumps(packet["allowed_method_ids"]) + ".\n"
            "- `phases` MUST be 1..6 distinct entries from " + json.dumps(packet["allowed_phases"]) + ".\n"
            "- Return ONLY a raw JSON array of objects: "
            '[{"method_id": "...", "case_ids": ["..."], "refinement": '
            '{"id": "snake_case_id", "phases": [...], "when": "...", "steps": ["..."], "countercheck": "...", "example": "..."}}].'
        )
        user_payload = dict(packet)
        if rejection_feedback:
            user_payload["previous_validation_errors"] = rejection_feedback
        raw = model.respond([
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ])
        parsed = json.loads(_unwrap_json_envelope(raw))
        if not isinstance(parsed, list):
            raise ValueError("Meta-learner must return a JSON array of refinement proposals")
        return parsed

    return _propose


def reflect_and_evolve(
    *,
    report_path: Path,
    manifest_path: Path,
    methods_base: Path,
    current_store: Path,
    candidate_store: Path,
    target: str | None = None,
    proposer=None,
    provider: str = "antigravity",
    model_name: str | None = None,
    max_attempts: int = 2,
) -> dict:
    """Reflect on CONFIRMED + REFUTED runtime verdicts and evolve an isolated candidate store with bounded retry."""
    packet = build_reflection_packet(
        report_path,
        manifest_path,
        target=target,
        methods_base=methods_base,
        current_store=current_store,
    )
    if not packet["confirmed_issues"] and not packet["refuted_false_positives"] and not packet["missed_confirmed_ids"]:
        candidate_store.parent.mkdir(parents=True, exist_ok=True)
        if current_store.is_file():
            shutil.copy2(current_store, candidate_store)
        else:
            candidate_store.write_text("[]\n", encoding="utf-8")
        return {
            "skipped": True,
            "reason": "no_verified_feedback_for_reflection",
            "attempts": 0,
            "candidate_store": str(candidate_store),
            "accepted": [],
            "rejected": [],
            "packet_summary": {
                "confirmed_count": 0,
                "refuted_fp_count": 0,
                "missed_confirmed_count": 0,
            },
        }

    prop_fn = proposer or _build_reflection_proposer(provider, model_name)
    rejection_feedback: list[dict] | None = None
    last_evo: dict = {"candidate_store": str(candidate_store), "accepted": [], "rejected": []}
    attempts_used = 0

    for attempt in range(1, max(1, max_attempts) + 1):
        attempts_used = attempt
        proposals = prop_fn(packet, rejection_feedback)
        last_evo = evolve_candidate(proposals, methods_base, current_store, candidate_store)
        if last_evo["accepted"] and not last_evo["rejected"]:
            break
        if last_evo["rejected"]:
            rejection_feedback = last_evo["rejected"]
        else:
            break

    return {
        "skipped": False,
        "attempts": attempts_used,
        "candidate_store": last_evo["candidate_store"],
        "accepted": last_evo["accepted"],
        "rejected": last_evo["rejected"],
        "packet_summary": {
            "confirmed_count": len(packet["confirmed_issues"]),
            "refuted_fp_count": len(packet["refuted_false_positives"]),
            "missed_confirmed_count": len(packet["missed_confirmed_ids"]),
            "protocol_error_types": len(packet["diagnosis"]["protocol_error_signatures"]),
            "flow_issue_count": len(packet["diagnosis"]["flow_issues"]),
        },
    }


def evolve_candidate(
    proposals: list[dict],
    methods_base: Path,
    current_store: Path,
    candidate_store: Path,
) -> dict:
    """Apply proposals onto an isolated candidate store copy, enforcing anti-overfitting checks."""
    candidate_store.parent.mkdir(parents=True, exist_ok=True)
    if current_store.is_file():
        shutil.copy2(current_store, candidate_store)
    else:
        candidate_store.write_text("[]\n", encoding="utf-8")

    lib = MethodLibrary(methods_base, candidate_store)
    accepted, rejected = [], []
    for item in proposals:
        try:
            method_id = item["method_id"]
            refinement = item["refinement"]
            case_ids = item.get("case_ids") or ["verified-run"]
            res = lib.record_local(method_id, refinement, case_ids)
            accepted.append({
                "method_id": method_id,
                "id": refinement["id"],
                "changed": res["changed"],
            })
        except (KeyError, TypeError, ValueError) as exc:
            rejected.append({
                "proposal_id": (item.get("refinement") or {}).get("id") if isinstance(item, dict) else None,
                "error": str(exc),
            })
    return {
        "candidate_store": str(candidate_store),
        "accepted": accepted,
        "rejected": rejected,
    }


def _next_generation(log_path: Path) -> int:
    if not log_path.is_file():
        return 1
    gen = 0
    for line in log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
            if row.get("decision") == "promoted":
                gen = max(gen, int(row.get("generation") or 0))
        except (ValueError, TypeError):
            continue
    return gen + 1


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    data = src.read_bytes()
    tmp = None
    try:
        with NamedTemporaryFile(dir=dst.parent, delete=False) as fh:
            tmp = fh.name
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dst)
    finally:
        if tmp and os.path.exists(tmp):
            os.unlink(tmp)


def diagnose_runs(
    report_paths: list[Path],
    *,
    suite_scorecard: dict | None = None,
) -> dict:
    """Automatically diagnose protocol, flow, and method gaps from reports and optional suite scorecard."""
    protocol_errors: Counter[str] = Counter()
    protocol_examples: dict[str, list[str]] = {}
    flow_issues: list[dict] = []
    method_issues: list[dict] = []
    loaded_count = 0

    for path in report_paths:
        if not path.is_file():
            continue
        try:
            rep = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        loaded_count += 1
        label = path.name
        stats = rep.get("analysis_stats") or {}
        ctrl_errs = int(stats.get("controller_errors") or 0)
        inv_status = rep.get("investigation_status")
        reason = rep.get("interruption_reason")

        for corr in rep.get("pending_corrections") or []:
            raw_err = str(corr.get("error") or "").strip()
            if not raw_err:
                continue
            # Normalize dynamic IDs/numbers into stable error signatures
            sig = re.sub(r"\b(?:target|upstream):R\d+\b", "<READ_ID>", raw_err)
            sig = re.sub(r"\b\d+\b", "<N>", sig)[:140]
            protocol_errors[sig] += 1
            protocol_examples.setdefault(sig, [])
            if label not in protocol_examples[sig]:
                protocol_examples[sig].append(label)

        if inv_status != "converged" or ctrl_errs >= 5:
            flow_issues.append({
                "report": label,
                "investigation_status": inv_status,
                "interruption_reason": reason,
                "controller_errors": ctrl_errs,
                "rounds": int(rep.get("model_rounds") or 0),
                "open_issues": int((rep.get("issue_summary") or {}).get("open") or 0),
            })

    if suite_scorecard is not None:
        for case in suite_scorecard.get("cases") or []:
            outcome = case.get("outcome")
            if outcome in ("MISS", "PARTIAL_OTHER_DEFECT", "FALSE_POSITIVE"):
                method_issues.append({
                    "case_id": case.get("case_id"),
                    "outcome": outcome,
                    "expected": case.get("expected_decision"),
                    "actual": case.get("actual_decision"),
                    "rounds": case.get("rounds"),
                    "controller_errors": case.get("controller_errors"),
                })

    action_items: list[dict] = []
    for sig, count in protocol_errors.most_common(5):
        action_items.append({
            "layer": "protocol",
            "priority": "high" if count >= 3 else "medium",
            "symptom": sig,
            "count": count,
            "affected_reports": protocol_examples.get(sig, []),
            "suggested_action": "Inspect evidence_protocol.py / lifecycle.py normalization or field-path error hint for this recurring validation error.",
        })
    for item in flow_issues:
        action_items.append({
            "layer": "flow",
            "priority": "high" if item["investigation_status"] != "converged" else "medium",
            "symptom": f"{item['report']}: status={item['investigation_status']} reason={item['interruption_reason']} errors={item['controller_errors']}",
            "affected_reports": [item["report"]],
            "suggested_action": "Inspect convergence.py repair isolation, sharding budget, or self-convergence handoff.",
        })
    for item in method_issues:
        action_items.append({
            "layer": "method",
            "priority": "high",
            "symptom": f"{item['case_id']}: outcome={item['outcome']} (expected={item['expected']}, actual={item['actual']})",
            "affected_cases": [item["case_id"]],
            "suggested_action": (
                "Analyze missed bug mechanism and distill a domain-agnostic method/directive update (never overfit names)."
                if item["outcome"] != "FALSE_POSITIVE"
                else "Tighten countercheck/guard verification to eliminate false positive on clean PR."
            ),
        })

    return {
        "reports_analyzed": loaded_count,
        "protocol_error_signatures": [
            {"signature": sig, "count": cnt, "reports": protocol_examples.get(sig, [])}
            for sig, cnt in protocol_errors.most_common(10)
        ],
        "flow_issues": flow_issues,
        "method_issues": method_issues,
        "action_items": action_items,
    }


def validate_worktree_patch(
    repo_root: Path,
    patch_path: Path,
    *,
    run_tests: bool = True,
) -> dict:
    """Validate a candidate code/prompt patch inside an isolated git worktree without touching HEAD."""
    reasons: list[str] = []
    tests_ok = True
    if not patch_path.is_file():
        return {"passed": False, "tests_ok": False, "reasons": [f"Patch file not found: {patch_path}"]}

    with TemporaryDirectory(prefix="rsi_wt_") as tmp_dir:
        wt_path = Path(tmp_dir) / "worktree"
        added = False
        try:
            proc = subprocess.run(
                ["git", "-C", str(repo_root), "worktree", "add", "--detach", str(wt_path), "HEAD"],
                capture_output=True, text=True, timeout=60,
            )
            if proc.returncode != 0:
                reasons.append(f"Failed to create isolated git worktree: {proc.stderr.strip()}")
                return {"passed": False, "tests_ok": False, "reasons": reasons}
            added = True

            ap = subprocess.run(
                ["git", "-C", str(wt_path), "apply", str(patch_path.resolve())],
                capture_output=True, text=True, timeout=30,
            )
            if ap.returncode != 0:
                reasons.append(f"Candidate patch failed to apply cleanly: {ap.stderr.strip()}")
                return {"passed": False, "tests_ok": False, "reasons": reasons}

            if run_tests:
                test_dir = wt_path / "rsi-analysis" if (wt_path / "rsi-analysis").is_dir() else wt_path
                env = {**os.environ, "PYTHONPATH": str(test_dir)}
                tp = subprocess.run(
                    [sys.executable, "-m", "unittest", "discover", "-s", str(test_dir), "-p", "test_*.py"],
                    capture_output=True, text=True, env=env, timeout=180,
                )
                tests_ok = tp.returncode == 0
                if not tests_ok:
                    tail = "\n".join((tp.stderr or tp.stdout).splitlines()[-8:])
                    reasons.append(f"Worktree unit tests failed:\n{tail}")
        finally:
            if added:
                subprocess.run(
                    ["git", "-C", str(repo_root), "worktree", "remove", "--force", str(wt_path)],
                    capture_output=True, text=True, timeout=60,
                )
    return {"passed": len(reasons) == 0, "tests_ok": tests_ok, "reasons": reasons}


def evaluate_gate(
    methods_base: Path,
    current_store: Path,
    candidate_store: Path,
    *,
    baseline_score: dict | None = None,
    candidate_score: dict | None = None,
    baseline_suite: dict | None = None,
    candidate_suite: dict | None = None,
    mock_gate_path: Path | None = None,
    mock_hardening_root: Path | None = None,
    worktree_patch: Path | None = None,
    repo_root: Path | None = None,
    run_tests: bool = True,
    promote: bool = False,
    log_path: Path | None = None,
) -> dict:
    """Validate candidate store via integrity, mock gate.json, unit tests, and non-regression rules."""
    reasons: list[str] = []

    # 0. External rsi-mock v8.5+ gate.json check (if supplied)
    mock_gate_res: dict | None = None
    if mock_gate_path is not None:
        mock_gate_res = validate_mock_gate(mock_gate_path, mock_hardening_root=mock_hardening_root)
        if not mock_gate_res["passed"]:
            reasons.extend(f"Mock gate.json failed: {r}" for r in mock_gate_res["reasons"])

    # 1. Integrity check: candidate_store must load cleanly through MethodLibrary
    if not candidate_store.is_file():
        reasons.append(f"Candidate store not found: {candidate_store}")
        cand_entries = []
    else:
        try:
            cand_lib = MethodLibrary(methods_base, candidate_store)
            cand_entries = cand_lib.load()
            cand_lib.methods(cand_entries)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            reasons.append(f"Candidate store failed integrity check: {exc}")
            cand_entries = []

    curr_entries = MethodLibrary(methods_base, current_store).load() if current_store.is_file() else []
    curr_ids = {(e["method_id"], e["id"]) for e in curr_entries}
    added_ids = [
        f"{e['method_id']}.{e['id']}" for e in cand_entries
        if (e.get("method_id"), e.get("id")) not in curr_ids
    ]

    # 2. Unit test gate
    tests_ok = True
    if run_tests and not reasons:
        env = {**os.environ, "PYTHONPATH": str(HERE)}
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", str(HERE), "-p", "test_*.py"],
            capture_output=True, text=True, env=env, timeout=180,
        )
        tests_ok = proc.returncode == 0
        if not tests_ok:
            tail = "\n".join((proc.stderr or proc.stdout).splitlines()[-8:])
            reasons.append(f"Unit test suite failed:\n{tail}")

    # 3. Quantitative score gate (when comparative scores are provided)
    if candidate_score is not None:
        cand_fp = int(candidate_score.get("false_positives") or 0)
        if cand_fp > 0:
            reasons.append(f"False-positive hard gate violated: candidate false_positives={cand_fp}")
        if baseline_score is not None:
            base_hits = int(baseline_score.get("confirmed_hits") or 0)
            cand_hits = int(candidate_score.get("confirmed_hits") or 0)
            if cand_hits < base_hits:
                reasons.append(f"Recall regressed: candidate hits={cand_hits} < baseline hits={base_hits}")

    # 4. Rolling/regression benchmark suite A/B gate (when suite scorecards are provided)
    if candidate_suite is not None:
        suite_fp = int(candidate_suite.get("false_positives") or 0)
        if suite_fp > 0:
            reasons.append(f"Benchmark suite false-positive hard gate violated: false_positives={suite_fp}")
        if baseline_suite is not None:
            base_rec = float(baseline_suite.get("recall") or 0.0)
            cand_rec = float(candidate_suite.get("recall") or 0.0)
            if cand_rec < base_rec:
                reasons.append(f"Benchmark suite recall regressed: candidate={cand_rec} < baseline={base_rec}")
            if "defect_recall" in baseline_suite and "defect_recall" in candidate_suite:
                base_drec = float(baseline_suite.get("defect_recall") or 0.0)
                cand_drec = float(candidate_suite.get("defect_recall") or 0.0)
                if cand_drec < base_drec:
                    reasons.append(
                        f"Benchmark suite defect_recall regressed: candidate={cand_drec} < baseline={base_drec}"
                    )
            base_err = int(baseline_suite.get("total_controller_errors") or 0)
            cand_err = int(candidate_suite.get("total_controller_errors") or 0)
            if cand_err > base_err:
                reasons.append(
                    f"Benchmark suite controller_errors regressed: candidate={cand_err} > baseline={base_err}"
                )

    # 5. Isolated git worktree code/prompt patch gate (optional)
    worktree_res: dict | None = None
    if worktree_patch is not None and not reasons:
        worktree_res = validate_worktree_patch(
            repo_root or HERE.parent, worktree_patch, run_tests=run_tests
        )
        if not worktree_res["passed"]:
            reasons.extend(worktree_res["reasons"])

    passed = len(reasons) == 0
    decision = "promoted" if (passed and promote) else ("passed_dry_run" if passed else "rejected")
    generation = _next_generation(log_path) if log_path else 1

    if passed and promote:
        _atomic_copy(candidate_store, current_store)

    record = {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "generation": generation if decision == "promoted" else None,
        "decision": decision,
        "passed": passed,
        "tests_ok": tests_ok,
        "added_refinements": added_ids,
        "total_refinements": len(cand_entries),
        "reasons": reasons,
        "mock_gate": (
            {
                "gate_path": mock_gate_res["gate_path"],
                "passed": mock_gate_res["passed"],
                "protocol": mock_gate_res["protocol"],
                "miner": mock_gate_res["miner"],
                "signal_count": mock_gate_res["signal_count"],
            }
            if mock_gate_res is not None
            else None
        ),
        "baseline_score": baseline_score,
        "candidate_score": candidate_score,
        **({"baseline_suite": baseline_suite} if baseline_suite is not None else {}),
        **({"candidate_suite": candidate_suite} if candidate_suite is not None else {}),
        **({"worktree_gate": worktree_res} if worktree_res is not None else {}),
    }
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def read_history(log_path: Path) -> list[dict]:
    if not log_path.is_file():
        return []
    rows = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Outer-loop RSI self-iteration driver")
    sub = parser.add_subparsers(dest="command", required=True)

    p_score = sub.add_parser("score", help="Score an rsi-analysis report against rsi-mock manifest.tsv")
    p_score.add_argument("--report", type=Path, required=True)
    p_score.add_argument("--manifest", type=Path, required=True)
    p_score.add_argument("--target", help="Optional target filter in manifest.tsv")
    p_score.add_argument("--output", type=Path, help="Optional path to write JSON scorecard")

    p_evolve = sub.add_parser("evolve", help="Generate isolated candidate learned_methods store")
    p_evolve.add_argument("--proposals", type=Path, help="JSON file of refinement proposals")
    p_evolve.add_argument("--report", type=Path, help="Report JSON (used when distilling with a model)")
    p_evolve.add_argument("--manifest", type=Path, help="Manifest TSV (used when distilling with a model)")
    p_evolve.add_argument("--target", help="Optional target filter in manifest.tsv")
    p_evolve.add_argument("--provider", choices=("antigravity", "codex", "chat"), default="antigravity")
    p_evolve.add_argument("--model", help="Model name for distillation")
    p_evolve.add_argument("--methods-base", type=Path, default=HERE / "methods.json")
    p_evolve.add_argument("--methods-store", type=Path, default=HERE / "learned_methods.json")
    p_evolve.add_argument("--candidate-store", type=Path, required=True)

    p_reflect = sub.add_parser("reflect", help="Reflect on CONFIRMED + REFUTED verdicts to evolve candidate methods")
    p_reflect.add_argument("--report", type=Path, required=True)
    p_reflect.add_argument("--manifest", type=Path, required=True)
    p_reflect.add_argument("--target", help="Optional target filter in manifest.tsv")
    p_reflect.add_argument("--provider", choices=("antigravity", "codex", "chat"), default="antigravity")
    p_reflect.add_argument("--model", help="Model name for reflection")
    p_reflect.add_argument("--max-attempts", type=int, default=2, help="Bounded retries on anti-overfitting validation errors")
    p_reflect.add_argument("--methods-base", type=Path, default=HERE / "methods.json")
    p_reflect.add_argument("--methods-store", type=Path, default=HERE / "learned_methods.json")
    p_reflect.add_argument("--candidate-store", type=Path, required=True)

    p_gate = sub.add_parser("gate", help="Validate and optionally promote a candidate learned_methods store")
    p_gate.add_argument("--candidate-store", type=Path, required=True)
    p_gate.add_argument("--methods-base", type=Path, default=HERE / "methods.json")
    p_gate.add_argument("--methods-store", type=Path, default=HERE / "learned_methods.json")
    p_gate.add_argument("--baseline-score", type=Path, help="Optional baseline score JSON")
    p_gate.add_argument("--candidate-score", type=Path, help="Optional candidate score JSON")
    p_gate.add_argument("--baseline-suite", type=Path, help="Optional baseline benchmark suite scorecard JSON")
    p_gate.add_argument("--candidate-suite", type=Path, help="Optional candidate benchmark suite scorecard JSON")
    p_gate.add_argument("--worktree-patch", type=Path, help="Optional code/prompt patch validated in isolated git worktree")
    p_gate.add_argument("--mock-gate", type=Path, help="Optional rsi-mock v8.5+ gate.json that must mine clean")
    p_gate.add_argument("--mock-hardening-root", type=Path, help="Optional path to rsi-mock/mock-hardening")
    p_gate.add_argument("--skip-tests", action="store_true", help="Skip unittest discovery")
    p_gate.add_argument("--promote", action="store_true", help="Atomically promote candidate to --methods-store on pass")
    p_gate.add_argument("--log", type=Path, default=HERE / "iteration_log.jsonl")

    p_diag = sub.add_parser("diagnose", help="Automatically diagnose protocol, flow, and method gaps from reports")
    p_diag.add_argument("--reports", type=Path, nargs="+", required=True, help="Report JSON file(s) or directory")
    p_diag.add_argument("--suite-scorecard", type=Path, help="Optional benchmark_suite.py grade JSON")
    p_diag.add_argument("--output", type=Path, help="Optional path to write diagnosis JSON")

    p_hist = sub.add_parser("history", help="Print evolution ledger from iteration_log.jsonl")
    p_hist.add_argument("--log", type=Path, default=HERE / "iteration_log.jsonl")

    p_auto = sub.add_parser("auto", help="Run score -> evolve -> gate --promote in one background-friendly pass")
    p_auto.add_argument("--report", type=Path, required=True)
    p_auto.add_argument("--manifest", type=Path, required=True)
    p_auto.add_argument("--target", help="Optional target filter in manifest.tsv")
    p_auto.add_argument("--mock-gate", type=Path, help="Optional rsi-mock v8.5+ gate.json that must mine clean before promotion")
    p_auto.add_argument("--mock-hardening-root", type=Path, help="Optional path to rsi-mock/mock-hardening")
    p_auto.add_argument("--provider", choices=("antigravity", "codex", "chat"), default="antigravity")
    p_auto.add_argument("--model", help="Model name for distillation")
    p_auto.add_argument("--methods-base", type=Path, default=HERE / "methods.json")
    p_auto.add_argument("--methods-store", type=Path, default=HERE / "learned_methods.json")
    p_auto.add_argument("--log", type=Path, default=HERE / "iteration_log.jsonl")
    p_auto.add_argument("--skip-tests", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "score":
        res = score_run(args.report, args.manifest, target=args.target)
        out = json.dumps(res, ensure_ascii=False, indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(out + "\n", encoding="utf-8")
        print(out)
        return 0

    if args.command == "evolve":
        if args.proposals:
            proposals = json.loads(args.proposals.read_text(encoding="utf-8"))
        elif args.report and args.manifest:
            proposals = _load_proposals_from_model(
                args.report, args.manifest, target=args.target,
                provider=args.provider, model_name=args.model, methods_base=args.methods_base,
            )
        else:
            parser.error("evolve requires either --proposals or (--report and --manifest)")
        res = evolve_candidate(proposals, args.methods_base, args.methods_store, args.candidate_store)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.command == "reflect":
        res = reflect_and_evolve(
            report_path=args.report,
            manifest_path=args.manifest,
            methods_base=args.methods_base,
            current_store=args.methods_store,
            candidate_store=args.candidate_store,
            target=args.target,
            provider=args.provider,
            model_name=args.model,
            max_attempts=args.max_attempts,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.command == "diagnose":
        paths: list[Path] = []
        for entry in args.reports:
            if entry.is_dir():
                paths.extend(sorted(entry.glob("*_report.json")))
            else:
                paths.append(entry)
        sc_suite = json.loads(args.suite_scorecard.read_text(encoding="utf-8")) if args.suite_scorecard else None
        diag = diagnose_runs(paths, suite_scorecard=sc_suite)
        out = json.dumps(diag, ensure_ascii=False, indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(out + "\n", encoding="utf-8")
        print(out)
        return 0

    if args.command == "gate":
        base_sc = json.loads(args.baseline_score.read_text(encoding="utf-8")) if args.baseline_score else None
        cand_sc = json.loads(args.candidate_score.read_text(encoding="utf-8")) if args.candidate_score else None
        base_su = json.loads(args.baseline_suite.read_text(encoding="utf-8")) if args.baseline_suite else None
        cand_su = json.loads(args.candidate_suite.read_text(encoding="utf-8")) if args.candidate_suite else None
        res = evaluate_gate(
            args.methods_base,
            args.methods_store,
            args.candidate_store,
            baseline_score=base_sc,
            candidate_score=cand_sc,
            baseline_suite=base_su,
            candidate_suite=cand_su,
            worktree_patch=args.worktree_patch,
            mock_gate_path=args.mock_gate,
            mock_hardening_root=args.mock_hardening_root,
            run_tests=not args.skip_tests,
            promote=args.promote,
            log_path=args.log,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["passed"] else 1

    if args.command == "auto":
        if args.mock_gate is not None:
            mg = validate_mock_gate(args.mock_gate, mock_hardening_root=args.mock_hardening_root)
            if not mg["passed"]:
                print(json.dumps({"skipped": True, "reason": "mock_gate_failed", "mock_gate": mg},
                                 ensure_ascii=False, indent=2))
                return 1
        sc = score_run(args.report, args.manifest, target=args.target)
        if sc["confirmed_total"] == 0:
            print(json.dumps({"skipped": True, "reason": "no_confirmed_verdicts_in_manifest", "score": sc}, ensure_ascii=False, indent=2))
            return 0
        cand_path = args.methods_store.with_name(f".candidate_{os.getpid()}_learned_methods.json")
        try:
            proposals = _load_proposals_from_model(
                args.report, args.manifest, target=args.target,
                provider=args.provider, model_name=args.model, methods_base=args.methods_base,
            )
            evo = evolve_candidate(proposals, args.methods_base, args.methods_store, cand_path)
            if not evo["accepted"]:
                print(json.dumps({"skipped": True, "reason": "no_accepted_refinements", "evolve": evo}, ensure_ascii=False, indent=2))
                return 0
            gate_res = evaluate_gate(
                args.methods_base, args.methods_store, cand_path,
                baseline_score=sc, candidate_score=sc,
                mock_gate_path=args.mock_gate,
                mock_hardening_root=args.mock_hardening_root,
                run_tests=not args.skip_tests, promote=True, log_path=args.log,
            )
            print(json.dumps({"score": sc, "evolve": evo, "gate": gate_res}, ensure_ascii=False, indent=2))
            return 0 if gate_res["passed"] else 1
        finally:
            if cand_path.exists():
                cand_path.unlink()

    rows = read_history(args.log)
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
