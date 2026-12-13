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
from rsi_analysis.paths_util import PROJECT_DIR, REPO_ROOT, RESOURCES_DIR
from tempfile import NamedTemporaryFile, TemporaryDirectory

from rsi_analysis.core.convergence import _unwrap_json_envelope
from rsi_analysis.core.lifecycle import LIFECYCLE_PHASES
from rsi_analysis.evolution.method_library import MethodLibrary
from rsi_analysis.verification.mock_bridge import validate_mock_gate

HERE = PROJECT_DIR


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
        from rsi_analysis.models.antigravity_model import AntigravityModel
        model = AntigravityModel(model_name, timeout=180)
    elif provider == "codex":
        from rsi_analysis.models.codex_model import CodexModel
        model = CodexModel(model_name, timeout=180)
    else:
        from rsi_analysis.cli.main import ChatModel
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


def _tokenize_semantics(text: str) -> set[str]:
    """Extract normalized English words and Chinese bigrams for lightweight semantic overlap checks."""
    lowered = str(text or "").lower()
    en_tokens = {tok for tok in re.findall(r"[a-z][a-z0-9_]{2,}", lowered)}
    zh_runs = re.findall(r"[\u4e00-\u9fff]+", lowered)
    zh_tokens: set[str] = set()
    for run in zh_runs:
        if len(run) == 1:
            zh_tokens.add(run)
        else:
            for i in range(len(run) - 1):
                zh_tokens.add(run[i : i + 2])
    return en_tokens | zh_tokens


def _jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = a | b
    return round(len(a & b) / len(union), 4) if union else 0.0


def _refinement_signature_tokens(entry: dict) -> set[str]:
    blob = " ".join([
        str(entry.get("id") or ""),
        str(entry.get("when") or ""),
        str(entry.get("countercheck") or ""),
        " ".join(str(s) for s in (entry.get("steps") or [])),
    ])
    return _tokenize_semantics(blob)


def assess_evolution_necessity(packet: dict) -> dict:
    """Decide whether this run warrants modifying learned_methods.json (shared by inner & outer loops)."""
    confirmed = packet.get("confirmed_issues") or []
    refuted_fp = packet.get("refuted_false_positives") or []
    missed = packet.get("missed_confirmed_ids") or []
    diag = packet.get("diagnosis") or {}
    flow_issues = diag.get("flow_issues") or []
    existing = packet.get("existing_refinements") or []

    if not confirmed and not refuted_fp and not missed:
        return {"needed": False, "recommended_action": "SKIP", "reasons": ["no_verified_feedback"]}

    reasons: list[str] = []
    if missed:
        reasons.append(f"missed_confirmed={len(missed)}")
    if refuted_fp:
        reasons.append(f"refuted_false_positives={len(refuted_fp)}")
    if flow_issues:
        reasons.append(f"flow_issues={len(flow_issues)}")

    # Check whether confirmed issues represent a genuinely uncovered mechanism vs already covered by existing rules
    uncovered_confirmed: list[str] = []
    for issue in confirmed:
        issue_phase = str(issue.get("phase") or "")
        issue_tokens = _tokenize_semantics(" ".join([
            str(issue.get("question") or ""),
            str(issue.get("decision") or ""),
            str(issue.get("observation") or ""),
        ]))
        best_sim = 0.0
        for ex in existing:
            ex_phases = set(ex.get("phases") or [])
            if issue_phase and ex_phases and issue_phase not in ex_phases:
                continue
            sim = _jaccard_similarity(issue_tokens, _refinement_signature_tokens(ex))
            if sim > best_sim:
                best_sim = sim
        if best_sim < 0.35:
            uncovered_confirmed.append(str(issue.get("id") or ""))

    if uncovered_confirmed:
        reasons.append(f"novel_confirmed_patterns={uncovered_confirmed}")

    if not reasons:
        return {
            "needed": False,
            "recommended_action": "SKIP",
            "reasons": ["all_confirmed_already_covered_with_zero_fp_and_clean_flow"],
        }
    return {"needed": True, "recommended_action": "EVOLVE", "reasons": reasons}


def _find_semantic_match(
    method_id: str,
    refinement: dict,
    existing_entries: list[dict],
) -> tuple[dict | None, float]:
    """Find the closest existing refinement under the same method_id by semantic similarity."""
    cand_tokens = _refinement_signature_tokens(refinement)
    cand_phases = set(refinement.get("phases") or [])
    best_entry: dict | None = None
    best_sim = 0.0
    for ex in existing_entries:
        if ex.get("method_id") != method_id:
            continue
        if ex.get("id") == refinement.get("id"):
            return ex, 1.0
        ex_phases = set(ex.get("phases") or [])
        phase_overlap = bool(cand_phases & ex_phases) if (cand_phases and ex_phases) else True
        sim = _jaccard_similarity(cand_tokens, _refinement_signature_tokens(ex))
        if phase_overlap and sim > best_sim:
            best_sim = sim
            best_entry = ex
    return best_entry, best_sim


def _merge_refinement(existing: dict, incoming: dict) -> dict:
    """Merge incoming steps/countercheck/phases into an existing refinement without bloating rule count."""
    merged_phases = list(dict.fromkeys([*(existing.get("phases") or []), *(incoming.get("phases") or [])]))[:6]
    merged_steps = list(existing.get("steps") or [])
    for step in incoming.get("steps") or []:
        step_tokens = _tokenize_semantics(step)
        if not any(_jaccard_similarity(step_tokens, _tokenize_semantics(s)) >= 0.65 for s in merged_steps):
            merged_steps.append(step)
    merged_steps = merged_steps[:5]

    existing_cc = str(existing.get("countercheck") or "").strip()
    incoming_cc = str(incoming.get("countercheck") or "").strip()
    if incoming_cc and _jaccard_similarity(_tokenize_semantics(existing_cc), _tokenize_semantics(incoming_cc)) < 0.65:
        merged_cc = f"{existing_cc}；{incoming_cc}" if existing_cc else incoming_cc
    else:
        merged_cc = existing_cc or incoming_cc

    return {
        "id": existing["id"],
        "phases": merged_phases or list(existing.get("phases") or []),
        "when": str(existing.get("when") or incoming.get("when") or ""),
        "steps": merged_steps,
        "countercheck": merged_cc,
        "example": str(existing.get("example") or incoming.get("example") or ""),
    }


def build_reflection_packet(
    report_path: Path,
    manifest_path: Path,
    *,
    target: str | None = None,
    methods_base: Path = RESOURCES_DIR / "methods.json",
    current_store: Path = RESOURCES_DIR / "learned_methods.json",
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
        {
            "method_id": e.get("method_id"),
            "id": e.get("id"),
            "phases": e.get("phases"),
            "when": e.get("when"),
            "countercheck": e.get("countercheck"),
            "steps": e.get("steps"),
        }
        for e in existing_entries
    ]

    packet = {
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
    packet["evolution_necessity"] = assess_evolution_necessity(packet)
    return packet


def _build_reflection_proposer(provider: str, model_name: str | None):
    """Build an LLM-backed meta-learner that distills CONFIRMED bugs & REFUTED false positives into refinements."""
    if provider == "antigravity":
        from rsi_analysis.models.antigravity_model import AntigravityModel
        model = AntigravityModel(model_name or "gemini-4-neon-medium", timeout=180)
    elif provider == "codex":
        from rsi_analysis.models.codex_model import CodexModel
        model = CodexModel(model_name, timeout=180)
    else:
        from rsi_analysis.cli.main import ChatModel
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
            "3. For each insight, explicitly decide `action`: 'SKIP' (already covered by `existing_refinements`), "
            "'MERGE' (strengthen an existing refinement's `steps` or `countercheck` by setting `target_id` to its `id`), "
            "or 'ADD' (genuinely new structural blind spot or FP pattern not covered by `existing_refinements`).\n"
            "STRICT ANTI-OVERFITTING RULES:\n"
            "- NEVER include specific model/project names (DeepSeek, Qwen, GLM, Llama, Mooncake, DSpark) "
            "or CamelCase class names.\n"
            "- `method_id` MUST be one of " + json.dumps(packet["allowed_method_ids"]) + ".\n"
            "- `phases` MUST be 1..6 distinct entries from " + json.dumps(packet["allowed_phases"]) + ".\n"
            "- Return ONLY a raw JSON array of objects: "
            '[{"action": "ADD|MERGE|SKIP", "target_id": "optional_existing_id", "method_id": "...", "case_ids": ["..."], "refinement": '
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
    necessity = packet.get("evolution_necessity") or assess_evolution_necessity(packet)
    if not necessity.get("needed"):
        candidate_store.parent.mkdir(parents=True, exist_ok=True)
        if current_store.is_file():
            shutil.copy2(current_store, candidate_store)
        else:
            candidate_store.write_text("[]\n", encoding="utf-8")
        return {
            "skipped": True,
            "reason": ";".join(necessity.get("reasons") or ["evolution_not_needed"]),
            "necessity": necessity,
            "attempts": 0,
            "candidate_store": str(candidate_store),
            "accepted": [],
            "skipped_duplicates": [],
            "rejected": [],
            "packet_summary": {
                "confirmed_count": len(packet["confirmed_issues"]),
                "refuted_fp_count": len(packet["refuted_false_positives"]),
                "missed_confirmed_count": len(packet["missed_confirmed_ids"]),
            },
        }

    prop_fn = proposer or _build_reflection_proposer(provider, model_name)
    rejection_feedback: list[dict] | None = None
    last_evo: dict = {
        "candidate_store": str(candidate_store),
        "accepted": [],
        "skipped_duplicates": [],
        "rejected": [],
    }
    attempts_used = 0

    for attempt in range(1, max(1, max_attempts) + 1):
        attempts_used = attempt
        proposals = prop_fn(packet, rejection_feedback)
        last_evo = evolve_candidate(proposals, methods_base, current_store, candidate_store)
        if (last_evo["accepted"] or last_evo.get("skipped_duplicates")) and not last_evo["rejected"]:
            break
        if last_evo["rejected"]:
            rejection_feedback = last_evo["rejected"]
        else:
            break

    return {
        "skipped": not bool(last_evo["accepted"]),
        "reason": None if last_evo["accepted"] else "all_proposals_skipped_or_rejected",
        "necessity": necessity,
        "attempts": attempts_used,
        "candidate_store": last_evo["candidate_store"],
        "accepted": last_evo["accepted"],
        "skipped_duplicates": last_evo.get("skipped_duplicates") or [],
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
    *,
    dedup_skip_threshold: float = 0.72,
    dedup_merge_threshold: float = 0.45,
) -> dict:
    """Apply proposals onto an isolated candidate store copy with SKIP/MERGE/ADD semantic dedup & anti-overfitting checks."""
    candidate_store.parent.mkdir(parents=True, exist_ok=True)
    if current_store.is_file():
        if current_store.resolve() != candidate_store.resolve():
            shutil.copy2(current_store, candidate_store)
    else:
        candidate_store.write_text("[]\n", encoding="utf-8")

    lib = MethodLibrary(methods_base, candidate_store)
    accepted, skipped_duplicates, rejected = [], [], []
    for item in proposals:
        try:
            if not isinstance(item, dict):
                raise TypeError("Each proposal must be a JSON object")
            raw_action = str(item.get("action") or "").strip().upper()
            if raw_action == "SKIP":
                skipped_duplicates.append({
                    "method_id": item.get("method_id"),
                    "id": (item.get("refinement") or {}).get("id"),
                    "action": "SKIP",
                    "reason": "proposer_marked_skip",
                })
                continue

            method_id = item["method_id"]
            refinement = item["refinement"]
            case_ids = item.get("case_ids") or ["verified-run"]
            existing_entries = lib.load()

            # Resolve explicit MERGE target or semantic match against existing rules
            target_id = str(item.get("target_id") or "").strip()
            matched_entry: dict | None = None
            similarity = 0.0
            if target_id:
                matched_entry = next(
                    (e for e in existing_entries if e.get("method_id") == method_id and e.get("id") == target_id),
                    None,
                )
                if matched_entry is not None:
                    similarity = _jaccard_similarity(
                        _refinement_signature_tokens(refinement),
                        _refinement_signature_tokens(matched_entry),
                    )
            if matched_entry is None:
                matched_entry, similarity = _find_semantic_match(method_id, refinement, existing_entries)

            resolved_action = "ADD"
            final_refinement = refinement
            if matched_entry is not None:
                is_same_id = matched_entry.get("id") == refinement.get("id")
                if not is_same_id and raw_action != "MERGE" and similarity >= dedup_skip_threshold:
                    skipped_duplicates.append({
                        "method_id": method_id,
                        "id": refinement.get("id"),
                        "action": "SKIP",
                        "matched_existing_id": matched_entry.get("id"),
                        "similarity": similarity,
                        "reason": "semantic_duplicate_of_existing_refinement",
                    })
                    continue
                if raw_action == "MERGE" or (not is_same_id and similarity >= dedup_merge_threshold):
                    resolved_action = "MERGE"
                    final_refinement = _merge_refinement(matched_entry, refinement)
                elif is_same_id:
                    resolved_action = "MERGE"
                    final_refinement = _merge_refinement(matched_entry, refinement)

            res = lib.record_local(method_id, final_refinement, case_ids)
            if not res["changed"]:
                skipped_duplicates.append({
                    "method_id": method_id,
                    "id": final_refinement["id"],
                    "action": "SKIP",
                    "matched_existing_id": final_refinement["id"],
                    "similarity": 1.0,
                    "reason": "unchanged_after_merge",
                })
                continue
            accepted.append({
                "method_id": method_id,
                "id": final_refinement["id"],
                "action": resolved_action,
                "changed": res["changed"],
                **({"merged_into": matched_entry["id"], "similarity": similarity} if resolved_action == "MERGE" and matched_entry else {}),
            })
        except (KeyError, TypeError, ValueError) as exc:
            rejected.append({
                "proposal_id": (item.get("refinement") or {}).get("id") if isinstance(item, dict) else None,
                "error": str(exc),
            })
    return {
        "candidate_store": str(candidate_store),
        "accepted": accepted,
        "skipped_duplicates": skipped_duplicates,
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
    active_probe_gaps: list[str] = []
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
        if item["outcome"] == "MISS" and item["actual"] == "APPROVE":
            active_probe_gaps.append(item["case_id"])

    if active_probe_gaps:
        action_items.append({
            "layer": "mock_probe",
            "priority": "high",
            "symptom": f"{len(active_probe_gaps)} positive PR(s) silently converged to APPROVE (static blindspot / passive mock not triggered)",
            "affected_cases": active_probe_gaps,
            "suggested_action": (
                "Inspect diagnosis.repro_failure_taxonomy first: if before_fix already CONFIRMED but Stage-2 "
                "after_fix failed to clear error, evolve rsi-analysis/auto_repro.py (e.g. error-feedback repair "
                "retries for Stage-2 patch synthesis); if import/harness/Triton-env errors block execution, "
                "evolve rsi-analysis/pr_mock_e2e.py, rsi-analysis/auto_repro.py, or triton_contract_guard.py; "
                "otherwise evolve rsi-analysis/active_mock_probe.py or kernel_hostcheck_contracts.py."
            ),
        })

    # Aggregate dynamic mock verification failure modes from sibling repro/<case_id>/repro_summary.json
    repro_taxonomy: dict[str, dict] = {}
    missed_set = {m["case_id"] for m in method_issues if m.get("outcome") in ("MISS", "PARTIAL_OTHER_DEFECT")}
    for rp in report_paths:
        cid = rp.name[:-len("_report.json")] if rp.name.endswith("_report.json") else rp.stem
        if missed_set and cid not in missed_set:
            continue
        rs_path = rp.parent / "repro" / cid / "repro_summary.json"
        if not rs_path.is_file():
            continue
        try:
            rs = json.loads(rs_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        seen_cats_for_case: set[str] = set()
        for r in rs.get("results") or []:
            verdict = str(r.get("verdict") or "").upper()
            if verdict == "CONFIRMED":
                continue
            note = str(r.get("note") or "")
            low = note.lower()
            if "after_fix did not clear" in low or "missing after_fix" in low:
                cat = "after_fix_not_cleared"
            elif "harness/env artifact ignored" in low or "mlircompilationerror" in low:
                cat = "triton_or_env_artifact_ignored"
            elif any(tok in low for tok in ("import failure", "failed to import", "modulenotfounderror", "attributeerror")):
                cat = "import_or_harness_error"
            elif "active_probe_failed" in low or "timed out" in low:
                cat = "probe_timeout_or_cli_error"
            elif verdict == "REFUTED" or "not_triggered" in low:
                cat = "refuted_not_triggered"
            else:
                cat = "other_inconclusive"
            bucket = repro_taxonomy.setdefault(cat, {"case_count": 0, "probe_count": 0, "cases": [], "sample_notes": []})
            bucket["probe_count"] += 1
            if cat not in seen_cats_for_case:
                seen_cats_for_case.add(cat)
                bucket["case_count"] += 1
                if len(bucket["cases"]) < 15:
                    bucket["cases"].append(cid)
            if len(bucket["sample_notes"]) < 4:
                bucket["sample_notes"].append(f"{cid}({r.get('issue_id')}/{r.get('route')}): {note[:160]}")

    if repro_taxonomy.get("after_fix_not_cleared", {}).get("case_count", 0) > 0:
        b = repro_taxonomy["after_fix_not_cleared"]
        action_items.append({
            "layer": "verification_loop",
            "priority": "critical",
            "symptom": f"{b['case_count']} missed PR(s) ALREADY confirmed a real bug in before_fix but were downgraded to INCONCLUSIVE because Stage-2 after_fix patch failed to clear the error.",
            "affected_cases": b["cases"],
            "suggested_action": (
                "Evolve rsi-analysis/auto_repro.py to improve Stage-2 after_fix closed-loop patch synthesis "
                "(e.g., pass the exact after_fix failure traceback into a bounded multi-attempt patch repair loop, "
                "and improve diff/context handling) while preserving strict zero-FP closed-loop verification."
            ),
        })
    if repro_taxonomy.get("triton_or_env_artifact_ignored", {}).get("case_count", 0) > 0:
        b = repro_taxonomy["triton_or_env_artifact_ignored"]
        action_items.append({
            "layer": "mock_runtime",
            "priority": "high",
            "symptom": f"{b['case_count']} missed PR(s) had probes ignored as Triton/env compilation artifacts.",
            "affected_cases": b["cases"],
            "suggested_action": (
                "Evolve rsi-analysis/auto_repro.py, rsi-analysis/active_mock_probe.py, or "
                "rsi-mock/mock-runtime/mock_packages/mock_torch_npu/triton_contract_guard.py to handle "
                "Triton/CPU kernel boundary & signature checks cleanly without false env artifacts."
            ),
        })
    if repro_taxonomy.get("import_or_harness_error", {}).get("case_count", 0) > 0:
        b = repro_taxonomy["import_or_harness_error"]
        action_items.append({
            "layer": "mock_harness",
            "priority": "medium",
            "symptom": f"{b['case_count']} missed PR(s) failed with import/attribute errors in the mock harness before reaching target logic.",
            "affected_cases": b["cases"],
            "suggested_action": "Evolve rsi-analysis/pr_mock_e2e.py or rsi-analysis/auto_repro.py to harden mock module/class shims.",
        })

    return {
        "reports_analyzed": loaded_count,
        "protocol_error_signatures": [
            {"signature": sig, "count": cnt, "reports": protocol_examples.get(sig, [])}
            for sig, cnt in protocol_errors.most_common(10)
        ],
        "flow_issues": flow_issues,
        "method_issues": method_issues,
        "active_probe_gaps": active_probe_gaps,
        "repro_failure_taxonomy": repro_taxonomy,
        "action_items": action_items,
    }


CODE_EVOLUTION_ALLOWLIST: frozenset[str] = frozenset({
    # Static analysis, deterministic AST facts & convergence layer
    "rsi-analysis/rsi_analysis/core/prompts.py",
    "rsi-analysis/rsi_analysis/core/convergence.py",
    "rsi-analysis/rsi_analysis/core/static_facts.py",
    "rsi-analysis/rsi_analysis/inputs/pr_sharding.py",
    "rsi-analysis/rsi_analysis/inputs/pr_input.py",
    "rsi-analysis/rsi_analysis/inputs/paths.py",
    "rsi-analysis/rsi_analysis/core/lifecycle.py",
    # Dynamic Mock-First probing, closed-loop verification & third-party kernel contract layer
    "rsi-analysis/rsi_analysis/verification/active_mock_probe.py",
    "rsi-analysis/rsi_analysis/verification/auto_repro.py",
    "rsi-analysis/rsi_analysis/verification/pr_mock_e2e.py",
    "rsi-analysis/rsi_analysis/verification/vllm_env_adapter.py",
    "rsi-mock/mock-runtime/mock_packages/mock_torch_npu/kernel_hostcheck_contracts.py",
    "rsi-mock/mock-runtime/mock_packages/mock_torch_npu/triton_contract_guard.py",
})


def check_patch_allowlist(patch_text: str, *, allowlist: frozenset[str] = CODE_EVOLUTION_ALLOWLIST) -> dict:
    """Enforce anti-reward-hacking guard: reject patches touching graders, gates, or tests."""
    touched: list[str] = []
    for line in patch_text.splitlines():
        if line.startswith("+++ b/"):
            rel = line[len("+++ b/") :].strip()
            if rel and rel != "/dev/null" and rel not in touched:
                touched.append(rel)
        elif line.startswith("--- a/"):
            rel = line[len("--- a/") :].strip()
            if rel and rel != "/dev/null" and rel not in touched:
                touched.append(rel)
    if not touched:
        return {"allowed": False, "touched_files": [], "disallowed_files": [], "reason": "Empty or unparseable patch"}
    disallowed = [p for p in touched if p not in allowlist]
    if disallowed:
        return {
            "allowed": False,
            "touched_files": touched,
            "disallowed_files": disallowed,
            "reason": f"Anti-reward-hacking violation: patch touches non-allowlisted file(s): {disallowed}",
        }
    return {"allowed": True, "touched_files": touched, "disallowed_files": [], "reason": None}


def _build_code_patch_proposer(provider: str, model_name: str | None):
    """Build an LLM proposer that emits minimal domain-agnostic search/replace edits for allowlisted files."""
    if provider == "antigravity":
        from rsi_analysis.models.antigravity_model import AntigravityModel
        model = AntigravityModel(model_name or "gemini-4-neon-medium", timeout=240)
    elif provider == "codex":
        from rsi_analysis.models.codex_model import CodexModel
        model = CodexModel(model_name, timeout=240)
    else:
        from rsi_analysis.cli.main import ChatModel
        model = ChatModel(
            os.getenv("RSI_MODEL_URL", ""),
            model_name or os.getenv("RSI_MODEL", ""),
            os.getenv("RSI_API_KEY"),
            timeout=180,
        )

    sys_prompt = (
        "You are an RSI code-layer self-improvement engineer. Given recurring failure cases and diagnosis "
        "from benchmark runs plus the current source of allowlisted strategy file(s), propose a MINIMAL, "
        "domain-agnostic code/prompt improvement.\n"
        "STRICT RULES:\n"
        "1. ONLY edit files in `allowed_files`. Never mention specific PR numbers, repo names, model names "
        "(DeepSeek, Qwen, GLM, Llama, MiniMax), or target-specific class names in the edits.\n"
        "2. Each edit's `target` MUST match an EXACT contiguous substring of the current file.\n"
        "3. Keep changes surgical and preserve all existing unit test contracts.\n"
        "4. Preserve all existing general adversarial checks, boundary probes, and contract guards; NEVER delete, "
        "narrow, or replace broad general checks with narrow one-off checks (append or refine additively so "
        "previously caught bugs never regress).\n"
        "5. Return ONLY a raw JSON object:\n"
        '{"rationale": "...", "edits": [{"path": "rsi-analysis/rsi_analysis/core/convergence.py", "target": "...", "replacement": "..."}]}.'
    )

    def _propose(context: dict, previous_error: str | None) -> dict:
        payload = dict(context)
        if previous_error:
            payload["previous_attempt_error"] = previous_error[-2000:]
        raw = model.respond([
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ])
        parsed = json.loads(_unwrap_json_envelope(raw))
        if not isinstance(parsed, dict) or not isinstance(parsed.get("edits"), list):
            raise ValueError("Code patch proposer must return a JSON object with an 'edits' list")
        return parsed

    return _propose


def evolve_code_patch(
    *,
    repo_root: Path,
    target_files: list[str],
    out_patch_path: Path,
    diagnosis: dict | None = None,
    failure_cases: list[dict] | None = None,
    proposer=None,
    provider: str = "antigravity",
    model_name: str | None = None,
    max_attempts: int = 2,
    run_tests: bool = True,
    allowlist: frozenset[str] = CODE_EVOLUTION_ALLOWLIST,
) -> dict:
    """Autonomously synthesize and worktree-verify a minimal code patch for allowlisted strategy files."""
    disallowed_targets = [f for f in target_files if f not in allowlist]
    if disallowed_targets or not target_files:
        return {
            "passed": False,
            "attempts": 0,
            "patch_path": None,
            "rationale": None,
            "reasons": [f"Anti-reward-hacking violation: target_files must be non-empty subset of allowlist; got disallowed={disallowed_targets}"],
        }

    file_contents: dict[str, str] = {}
    for rel in target_files:
        fp = repo_root / rel
        if not fp.is_file():
            return {"passed": False, "attempts": 0, "patch_path": None, "rationale": None, "reasons": [f"Target file not found: {rel}"]}
        file_contents[rel] = fp.read_text(encoding="utf-8")

    context = {
        "allowed_files": target_files,
        "diagnosis": diagnosis or {},
        "failure_cases": failure_cases or [],
        "files": file_contents,
    }
    prop_fn = proposer or _build_code_patch_proposer(provider, model_name)
    last_err: str | None = None
    last_rationale: str | None = None
    attempts_used = 0

    for attempt in range(1, max(1, max_attempts) + 1):
        attempts_used = attempt
        try:
            proposal = prop_fn(context, last_err)
            last_rationale = str(proposal.get("rationale") or "")
            edits = proposal.get("edits") or []
            if not edits:
                raise ValueError("Proposer returned empty edits list")

            with TemporaryDirectory(prefix="rsi_code_evo_") as tmp_dir:
                wt_path = Path(tmp_dir) / "worktree"
                added = False
                try:
                    proc = subprocess.run(
                        ["git", "-C", str(repo_root), "worktree", "add", "--detach", str(wt_path), "HEAD"],
                        capture_output=True, text=True, timeout=60,
                    )
                    if proc.returncode != 0:
                        raise RuntimeError(f"git worktree add failed: {proc.stderr.strip()}")
                    added = True

                    for edit in edits:
                        rel_path = str(edit.get("path") or "").strip()
                        if rel_path not in allowlist:
                            raise ValueError(f"Anti-reward-hacking violation: edit targets disallowed file '{rel_path}'")
                        target_str = str(edit.get("target") or "")
                        repl_str = str(edit.get("replacement") or "")
                        if not target_str:
                            raise ValueError("Edit 'target' must be non-empty")
                        wt_file = wt_path / rel_path
                        src_text = wt_file.read_text(encoding="utf-8")
                        if target_str not in src_text:
                            raise ValueError(f"Edit target not found verbatim in {rel_path}")
                        wt_file.write_text(src_text.replace(target_str, repl_str, 1), encoding="utf-8")

                    diff_proc = subprocess.run(
                        ["git", "-C", str(wt_path), "diff"],
                        capture_output=True, text=True, timeout=30,
                    )
                    patch_text = diff_proc.stdout
                    al_check = check_patch_allowlist(patch_text, allowlist=allowlist)
                    if not al_check["allowed"]:
                        raise ValueError(str(al_check["reason"]))

                    if run_tests:
                        test_dir = wt_path / "rsi-analysis" if (wt_path / "rsi-analysis").is_dir() else wt_path
                        env = {**os.environ, "PYTHONPATH": str(test_dir)}
                        tp = subprocess.run(
                            [sys.executable, "-m", "unittest", "discover", "-s", str(test_dir), "-p", "test_*.py"],
                            capture_output=True, text=True, env=env, timeout=180,
                        )
                        if tp.returncode != 0:
                            tail = "\n".join((tp.stderr or tp.stdout).splitlines()[-12:])
                            raise RuntimeError(f"Worktree unit tests failed:\n{tail}")

                    out_patch_path.parent.mkdir(parents=True, exist_ok=True)
                    out_patch_path.write_text(patch_text, encoding="utf-8")
                    return {
                        "passed": True,
                        "attempts": attempts_used,
                        "patch_path": str(out_patch_path),
                        "touched_files": al_check["touched_files"],
                        "rationale": last_rationale,
                        "reasons": [],
                    }
                finally:
                    if added:
                        subprocess.run(
                            ["git", "-C", str(repo_root), "worktree", "remove", "--force", str(wt_path)],
                            capture_output=True, text=True, timeout=60,
                        )
        except Exception as exc:  # noqa: BLE001 - bounded code-patch self-repair
            last_err = f"attempt {attempt}: {exc}"

    return {
        "passed": False,
        "attempts": attempts_used,
        "patch_path": None,
        "rationale": last_rationale,
        "reasons": [last_err or "code_patch_evolution_failed"],
    }


def validate_worktree_patch(
    repo_root: Path,
    patch_path: Path,
    *,
    run_tests: bool = True,
    enforce_allowlist: bool = False,
) -> dict:
    """Validate a candidate code/prompt patch inside an isolated git worktree without touching HEAD."""
    reasons: list[str] = []
    tests_ok = True
    if not patch_path.is_file():
        return {"passed": False, "tests_ok": False, "reasons": [f"Patch file not found: {patch_path}"]}
    if enforce_allowlist:
        al = check_patch_allowlist(patch_path.read_text(encoding="utf-8"))
        if not al["allowed"]:
            return {"passed": False, "tests_ok": False, "reasons": [str(al["reason"])]}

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
            total_cases = int(candidate_suite.get("total_cases") or baseline_suite.get("total_cases") or 0)
            # When recall strictly improves with 0 FP, allow bounded stochastic jitter (+1 error/PR);
            # otherwise enforce strict non-regression (cand_err <= base_err).
            recall_improved = cand_rec > base_rec
            allowed_err = (base_err + max(1, total_cases)) if (recall_improved and suite_fp == 0) else base_err
            if cand_err > allowed_err:
                reasons.append(
                    f"Benchmark suite controller_errors regressed: candidate={cand_err} > allowed={allowed_err} (baseline={base_err})"
                )
    elif baseline_suite is not None:
        reasons.append("Benchmark suite A/B gate missing candidate_suite")

    # 5. Isolated git worktree code/prompt patch gate (optional)
    worktree_res: dict | None = None
    if worktree_patch is not None and not reasons:
        eff_root = repo_root or HERE.parent
        worktree_res = validate_worktree_patch(
            eff_root, worktree_patch, run_tests=run_tests, enforce_allowlist=(eff_root / "rsi-analysis").is_dir()
        )
        if not worktree_res["passed"]:
            reasons.extend(worktree_res["reasons"])

    passed = len(reasons) == 0
    decision = "promoted" if (passed and promote) else ("passed_dry_run" if passed else "rejected")
    generation = _next_generation(log_path) if log_path else 1
    worktree_patch_applied: str | None = None

    if passed and promote:
        if candidate_store.resolve() != current_store.resolve():
            _atomic_copy(candidate_store, current_store)
        if worktree_patch is not None:
            eff_root = repo_root or HERE.parent
            ap = subprocess.run(
                ["git", "-C", str(eff_root), "apply", str(worktree_patch.resolve())],
                capture_output=True, text=True, timeout=30,
            )
            if ap.returncode != 0:
                raise RuntimeError(f"Verified worktree patch failed to apply during promotion: {ap.stderr.strip()}")
            worktree_patch_applied = str(worktree_patch)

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
        **({"worktree_patch_applied": worktree_patch_applied} if worktree_patch_applied is not None else {}),
    }
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def auto_escalate_evolution(
    *,
    repo_root: Path,
    methods_base: Path,
    current_store: Path,
    work_dir: Path,
    baseline_suite: dict,
    diagnosis: dict | None = None,
    failure_cases: list[dict] | None = None,
    rule_gate_result: dict | None = None,
    target_files: list[str] | None = None,
    code_proposer=None,
    suite_evaluator=None,
    provider: str = "antigravity",
    model_name: str | None = None,
    run_tests: bool = True,
    promote: bool = True,
    log_path: Path | None = None,
) -> dict:
    """Autonomous Rule-Layer -> Code-Layer escalation: if rule evolution did not pass, automatically evolve allowlisted strategy code."""
    if rule_gate_result is not None and rule_gate_result.get("passed"):
        return {"escalated": False, "layer": "rule", "gate": rule_gate_result}

    work_dir.mkdir(parents=True, exist_ok=True)
    patch_out = work_dir / "auto_escalated_code.patch"
    files = target_files or ["rsi-analysis/rsi_analysis/core/prompts.py", "rsi-analysis/rsi_analysis/core/convergence.py"]
    code_res = evolve_code_patch(
        repo_root=repo_root,
        target_files=files,
        out_patch_path=patch_out,
        diagnosis=diagnosis,
        failure_cases=failure_cases,
        proposer=code_proposer,
        provider=provider,
        model_name=model_name,
        run_tests=run_tests,
    )
    if not code_res["passed"]:
        return {"escalated": True, "layer": "code", "code_evolution": code_res, "gate": None}

    candidate_suite = suite_evaluator(patch_out) if suite_evaluator is not None else None
    gate_res = evaluate_gate(
        methods_base,
        current_store,
        current_store,
        baseline_suite=baseline_suite,
        candidate_suite=candidate_suite,
        worktree_patch=patch_out,
        repo_root=repo_root,
        run_tests=run_tests,
        promote=promote,
        log_path=log_path,
    )
    return {
        "escalated": True,
        "layer": "code",
        "code_evolution": code_res,
        "gate": gate_res,
    }


EVOLUTION_STRATEGIES: tuple[str, ...] = (
    "NO_OP",
    "DYNAMIC_VERIFY_FIRST",
    "RULE_EVOLVE",
    "CODE_EVOLVE",
    "JOINT_EVOLVE",
)


def _build_strategy_decider(provider: str, model_name: str | None):
    """Build an LLM meta-decision agent that inspects evidence and decides HOW RSI should self-iterate."""
    if provider == "antigravity":
        from rsi_analysis.models.antigravity_model import AntigravityModel
        model = AntigravityModel(model_name or "gemini-4-neon-medium", timeout=180)
    elif provider == "codex":
        from rsi_analysis.models.codex_model import CodexModel
        model = CodexModel(model_name, timeout=180)
    else:
        from rsi_analysis.cli.main import ChatModel
        model = ChatModel(
            os.getenv("RSI_MODEL_URL", ""),
            model_name or os.getenv("RSI_MODEL", ""),
            os.getenv("RSI_API_KEY"),
            timeout=120,
        )

    sys_prompt = (
        "You are the RSI Meta-Decision Agent governing both inner-loop and outer-loop self-iteration.\n"
        "Given objective scorecards, diagnosis, failure cases, existing learned methods, and the allowlisted "
        "strategy source files, decide the single best next self-improvement action:\n"
        "- 'NO_OP': current methods/code already cover the findings cleanly with 0 FP and no actionable gap.\n"
        "- 'DYNAMIC_VERIFY_FIRST': findings are ambiguous boundary/runtime assumptions that should be "
        "verified in rsi-mock before modifying rules or code.\n"
        "- 'RULE_EVOLVE': failure is a new structural defect pattern or missing countercheck best solved by "
        "adding/merging a domain-agnostic refinement in learned_methods.json.\n"
        "- 'CODE_EVOLVE': failure is caused by attribution policy, prompt directives, convergence/repair flow, "
        "sharding/lifecycle logic, OR missing dynamic mock/probe coverage — select 1..2 files from `allowed_code_files`.\n"
        "  IMPORTANT: `allowed_code_files` includes both static files (prompts.py, convergence.py, etc.) AND dynamic "
        "Mock/verification files (rsi-analysis/auto_repro.py, rsi-analysis/pr_mock_e2e.py, "
        "rsi-analysis/active_mock_probe.py, triton_contract_guard.py, kernel_hostcheck_contracts.py). "
        "ALWAYS inspect `diagnosis.repro_failure_taxonomy` and `failure_cases[].repro_diagnostics` before choosing target_files: "
        "if many missed PRs ALREADY triggered `before=CONFIRMED` but were downgraded because Stage-2 `after_fix` failed to clear "
        "the error (`after_fix_not_cleared`), prioritize evolving `rsi-analysis/auto_repro.py` (Stage-2 repair loop / feedback) "
        "rather than tweaking probe prompts; if import/harness errors dominate, target `rsi-analysis/pr_mock_e2e.py` or "
        "`rsi-analysis/auto_repro.py`; if Triton/env artifacts dominate, target `triton_contract_guard.py` / `auto_repro.py` / "
        "`active_mock_probe.py`; if `diagnosis.active_probe_gaps` shows silent APPROVE misses with REFUTED probes, evolve "
        "`active_mock_probe.py` or `kernel_hostcheck_contracts.py`.\n"
        "- 'JOINT_EVOLVE': both a new structural rule AND a strategy code/prompt fix are genuinely needed.\n"
        "Return ONLY a raw JSON object:\n"
        '{"strategy": "NO_OP|DYNAMIC_VERIFY_FIRST|RULE_EVOLVE|CODE_EVOLVE|JOINT_EVOLVE", '
        '"promotion_mode": "IMMEDIATE|STAGE_CANDIDATE", '
        '"rationale": "concise root-cause explanation", '
        '"target_files": ["rsi-analysis/rsi_analysis/core/prompts.py"], '
        '"focus_guidance": "concrete domain-agnostic instruction for the chosen executor(s)"}.\n'
        "Use promotion_mode='STAGE_CANDIDATE' when sample size is small (e.g. single PR code patch) and "
        "should be staged for batch regression rather than promoted immediately; use 'IMMEDIATE' when "
        "evidence is verified on a suite or low-risk localized rule."
    )

    def _decide(context: dict) -> dict:
        raw = model.respond([
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
        ])
        parsed = json.loads(_unwrap_json_envelope(raw))
        if not isinstance(parsed, dict) or not parsed.get("strategy"):
            raise ValueError("Strategy decider must return a JSON object containing 'strategy'")
        return parsed

    return _decide


def decide_evolution_strategy(
    *,
    scorecard: dict | None = None,
    diagnosis: dict | None = None,
    failure_cases: list[dict] | None = None,
    existing_refinements: list[dict] | None = None,
    allowlist: frozenset[str] = CODE_EVOLUTION_ALLOWLIST,
    decider=None,
    provider: str = "antigravity",
    model_name: str | None = None,
) -> dict:
    """Ask the LLM meta-decision agent how to self-iterate, enforcing deterministic allowlist/enum sanitization."""
    context = {
        "scorecard": scorecard or {},
        "diagnosis": diagnosis or {},
        "failure_cases": failure_cases or [],
        "existing_refinements": [
            {"method_id": e.get("method_id"), "id": e.get("id"), "phases": e.get("phases"), "when": e.get("when")}
            for e in (existing_refinements or [])
        ],
        "allowed_code_files": sorted(allowlist),
    }
    decide_fn = decider or _build_strategy_decider(provider, model_name)
    raw_decision = decide_fn(context)

    strategy = str(raw_decision.get("strategy") or "NO_OP").strip().upper()
    if strategy not in EVOLUTION_STRATEGIES:
        strategy = "NO_OP"

    raw_files = raw_decision.get("target_files") or []
    sanitized_files = [
        str(p).strip() for p in raw_files
        if isinstance(p, str) and str(p).strip() in allowlist
    ]
    if strategy in ("CODE_EVOLVE", "JOINT_EVOLVE") and not sanitized_files:
        sanitized_files = [
            f for f in ("rsi-analysis/rsi_analysis/core/prompts.py", "rsi-analysis/rsi_analysis/core/convergence.py")
            if f in allowlist
        ] or sorted(allowlist)[:2]

    promotion_mode = str(raw_decision.get("promotion_mode") or "IMMEDIATE").strip().upper()
    if promotion_mode not in ("IMMEDIATE", "STAGE_CANDIDATE"):
        promotion_mode = "IMMEDIATE"

    return {
        "strategy": strategy,
        "promotion_mode": promotion_mode,
        "rationale": str(raw_decision.get("rationale") or "").strip(),
        "target_files": sanitized_files,
        "focus_guidance": str(raw_decision.get("focus_guidance") or "").strip(),
    }


def run_autonomous_evolution(
    *,
    repo_root: Path,
    methods_base: Path,
    current_store: Path,
    work_dir: Path,
    report_path: Path | None = None,
    manifest_path: Path | None = None,
    target: str | None = None,
    baseline_score: dict | None = None,
    baseline_suite: dict | None = None,
    diagnosis: dict | None = None,
    failure_cases: list[dict] | None = None,
    mock_gate_path: Path | None = None,
    mock_hardening_root: Path | None = None,
    decider=None,
    rule_proposer=None,
    code_proposer=None,
    candidate_evaluator=None,
    provider: str = "antigravity",
    model_name: str | None = None,
    run_tests: bool = True,
    promote: bool = True,
    log_path: Path | None = None,
) -> dict:
    """LLM-driven autonomous self-iteration engine shared by inner & outer loops."""
    work_dir.mkdir(parents=True, exist_ok=True)
    existing = MethodLibrary(methods_base, current_store).load() if current_store.is_file() else []
    eff_score = baseline_suite or baseline_score
    if eff_score is None and report_path and manifest_path and report_path.is_file() and manifest_path.is_file():
        eff_score = score_run(report_path, manifest_path, target=target)
    if diagnosis is None and report_path and report_path.is_file():
        diagnosis = diagnose_runs([report_path], suite_scorecard=baseline_suite)

    decision = decide_evolution_strategy(
        scorecard=eff_score,
        diagnosis=diagnosis,
        failure_cases=failure_cases,
        existing_refinements=existing,
        decider=decider,
        provider=provider,
        model_name=model_name,
    )
    strategy = decision["strategy"]
    if strategy in ("NO_OP", "DYNAMIC_VERIFY_FIRST"):
        return {
            "decision": decision,
            "rule_evolution": None,
            "code_evolution": None,
            "gate": None,
            "promoted": False,
        }

    cand_store = work_dir / "candidate_learned_methods.json"
    if current_store.is_file():
        shutil.copy2(current_store, cand_store)
    else:
        cand_store.write_text("[]\n", encoding="utf-8")

    rule_res: dict | None = None
    code_res: dict | None = None
    patch_path: Path | None = None

    if strategy in ("RULE_EVOLVE", "JOINT_EVOLVE"):
        if report_path and manifest_path and report_path.is_file() and manifest_path.is_file():
            rule_res = reflect_and_evolve(
                report_path=report_path,
                manifest_path=manifest_path,
                methods_base=methods_base,
                current_store=current_store,
                candidate_store=cand_store,
                target=target,
                proposer=rule_proposer,
                provider=provider,
                model_name=model_name,
            )

    if strategy in ("CODE_EVOLVE", "JOINT_EVOLVE"):
        guided_cases = list(failure_cases or [])
        if decision["focus_guidance"]:
            guided_cases.append({"meta_decision_guidance": decision["focus_guidance"]})
        patch_out = work_dir / "autonomous_code.patch"
        code_res = evolve_code_patch(
            repo_root=repo_root,
            target_files=decision["target_files"],
            out_patch_path=patch_out,
            diagnosis=diagnosis,
            failure_cases=guided_cases,
            proposer=code_proposer,
            provider=provider,
            model_name=model_name,
            run_tests=run_tests,
        )
        if code_res["passed"] and code_res.get("patch_path"):
            patch_path = Path(code_res["patch_path"])
        elif strategy == "CODE_EVOLVE":
            return {
                "decision": decision,
                "rule_evolution": rule_res,
                "code_evolution": code_res,
                "gate": None,
                "promoted": False,
            }

    # Evaluate candidate (if evaluator callback provided) and pass through deterministic iron-clad gate
    cand_score = baseline_score
    cand_suite = None
    if candidate_evaluator is not None:
        eval_out = candidate_evaluator(cand_store, patch_path)
        if isinstance(eval_out, dict):
            if "total_cases" in eval_out:
                cand_suite = eval_out
            else:
                cand_score = eval_out

    effective_promote = bool(promote and decision.get("promotion_mode", "IMMEDIATE") == "IMMEDIATE")
    gate_res = evaluate_gate(
        methods_base,
        current_store,
        cand_store,
        baseline_score=baseline_score,
        candidate_score=cand_score,
        baseline_suite=baseline_suite,
        candidate_suite=cand_suite,
        worktree_patch=patch_path,
        repo_root=repo_root,
        mock_gate_path=mock_gate_path,
        mock_hardening_root=mock_hardening_root,
        run_tests=run_tests,
        promote=effective_promote,
        log_path=log_path,
    )
    staged_dir: str | None = None
    if gate_res["passed"] and not effective_promote and decision.get("promotion_mode") == "STAGE_CANDIDATE":
        st_dir = work_dir / "staged_candidate"
        st_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cand_store, st_dir / "learned_methods.json")
        if patch_path is not None and patch_path.is_file():
            shutil.copy2(patch_path, st_dir / "code.patch")
        (st_dir / "decision.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staged_dir = str(st_dir)
    return {
        "decision": decision,
        "rule_evolution": rule_res,
        "code_evolution": code_res,
        "gate": gate_res,
        "promoted": bool(gate_res.get("decision") == "promoted"),
        "staged": staged_dir is not None,
        "staged_dir": staged_dir,
    }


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
    p_evolve.add_argument("--methods-base", type=Path, default=RESOURCES_DIR / "methods.json")
    p_evolve.add_argument("--methods-store", type=Path, default=RESOURCES_DIR / "learned_methods.json")
    p_evolve.add_argument("--candidate-store", type=Path, required=True)

    p_reflect = sub.add_parser("reflect", help="Reflect on CONFIRMED + REFUTED verdicts to evolve candidate methods")
    p_reflect.add_argument("--report", type=Path, required=True)
    p_reflect.add_argument("--manifest", type=Path, required=True)
    p_reflect.add_argument("--target", help="Optional target filter in manifest.tsv")
    p_reflect.add_argument("--provider", choices=("antigravity", "codex", "chat"), default="antigravity")
    p_reflect.add_argument("--model", help="Model name for reflection")
    p_reflect.add_argument("--max-attempts", type=int, default=2, help="Bounded retries on anti-overfitting validation errors")
    p_reflect.add_argument("--methods-base", type=Path, default=RESOURCES_DIR / "methods.json")
    p_reflect.add_argument("--methods-store", type=Path, default=RESOURCES_DIR / "learned_methods.json")
    p_reflect.add_argument("--candidate-store", type=Path, required=True)

    p_code = sub.add_parser("evolve-code", help="Synthesize and worktree-verify a minimal code patch for allowlisted strategy files")
    p_code.add_argument("--repo-root", type=Path, default=HERE.parent)
    p_code.add_argument("--target-files", nargs="+", required=True, help="Allowlisted repo-relative file paths (e.g. rsi-analysis/convergence.py)")
    p_code.add_argument("--diagnosis", type=Path, help="Optional diagnosis JSON from diagnose_runs")
    p_code.add_argument("--failure-cases", type=Path, help="Optional JSON list of summarized failure cases")
    p_code.add_argument("--out-patch", type=Path, required=True, help="Output path for verified unified diff patch")
    p_code.add_argument("--provider", choices=("antigravity", "codex", "chat"), default="antigravity")
    p_code.add_argument("--model", help="Model name for code evolution")
    p_code.add_argument("--max-attempts", type=int, default=2)
    p_code.add_argument("--skip-tests", action="store_true")

    p_gate = sub.add_parser("gate", help="Validate and optionally promote a candidate learned_methods store")
    p_gate.add_argument("--candidate-store", type=Path, required=True)
    p_gate.add_argument("--methods-base", type=Path, default=RESOURCES_DIR / "methods.json")
    p_gate.add_argument("--methods-store", type=Path, default=RESOURCES_DIR / "learned_methods.json")
    p_gate.add_argument("--baseline-score", type=Path, help="Optional baseline score JSON")
    p_gate.add_argument("--candidate-score", type=Path, help="Optional candidate score JSON")
    p_gate.add_argument("--baseline-suite", type=Path, help="Optional baseline benchmark suite scorecard JSON")
    p_gate.add_argument("--candidate-suite", type=Path, help="Optional candidate benchmark suite scorecard JSON")
    p_gate.add_argument("--worktree-patch", type=Path, help="Optional code/prompt patch validated in isolated git worktree")
    p_gate.add_argument("--mock-gate", type=Path, help="Optional rsi-mock v8.5+ gate.json that must mine clean")
    p_gate.add_argument("--mock-hardening-root", type=Path, help="Optional path to rsi-mock/mock-hardening")
    p_gate.add_argument("--skip-tests", action="store_true", help="Skip unittest discovery")
    p_gate.add_argument("--promote", action="store_true", help="Atomically promote candidate to --methods-store on pass")
    p_gate.add_argument("--log", type=Path, default=RESOURCES_DIR / "iteration_log.jsonl")

    p_diag = sub.add_parser("diagnose", help="Automatically diagnose protocol, flow, and method gaps from reports")
    p_diag.add_argument("--reports", type=Path, nargs="+", required=True, help="Report JSON file(s) or directory")
    p_diag.add_argument("--suite-scorecard", type=Path, help="Optional benchmark_suite.py grade JSON")
    p_diag.add_argument("--output", type=Path, help="Optional path to write diagnosis JSON")

    p_hist = sub.add_parser("history", help="Print evolution ledger from iteration_log.jsonl")
    p_hist.add_argument("--log", type=Path, default=RESOURCES_DIR / "iteration_log.jsonl")

    p_auto_llm = sub.add_parser("autonomous", help="LLM-decided autonomous self-iteration (NO_OP / RULE / CODE / JOINT) + deterministic gate")
    p_auto_llm.add_argument("--work-dir", type=Path, required=True)
    p_auto_llm.add_argument("--repo-root", type=Path, default=HERE.parent)
    p_auto_llm.add_argument("--report", type=Path, help="Optional single-target report JSON")
    p_auto_llm.add_argument("--manifest", type=Path, help="Optional manifest.tsv")
    p_auto_llm.add_argument("--target", help="Optional target filter in manifest.tsv")
    p_auto_llm.add_argument("--baseline-suite", type=Path, help="Optional suite scorecard JSON")
    p_auto_llm.add_argument("--diagnosis", type=Path, help="Optional diagnosis JSON")
    p_auto_llm.add_argument("--failure-cases", type=Path, help="Optional failure cases JSON")
    p_auto_llm.add_argument("--mock-gate", type=Path, help="Optional rsi-mock v8.5+ gate.json")
    p_auto_llm.add_argument("--mock-hardening-root", type=Path)
    p_auto_llm.add_argument("--provider", choices=("antigravity", "codex", "chat"), default="antigravity")
    p_auto_llm.add_argument("--model", help="Model name for meta-decision and evolution")
    p_auto_llm.add_argument("--methods-base", type=Path, default=RESOURCES_DIR / "methods.json")
    p_auto_llm.add_argument("--methods-store", type=Path, default=RESOURCES_DIR / "learned_methods.json")
    p_auto_llm.add_argument("--log", type=Path, default=RESOURCES_DIR / "iteration_log.jsonl")
    p_auto_llm.add_argument("--skip-tests", action="store_true")
    p_auto_llm.add_argument("--promote", action="store_true")

    p_auto = sub.add_parser("auto", help="Run score -> evolve -> gate --promote in one background-friendly pass")
    p_auto.add_argument("--report", type=Path, required=True)
    p_auto.add_argument("--manifest", type=Path, required=True)
    p_auto.add_argument("--target", help="Optional target filter in manifest.tsv")
    p_auto.add_argument("--mock-gate", type=Path, help="Optional rsi-mock v8.5+ gate.json that must mine clean before promotion")
    p_auto.add_argument("--mock-hardening-root", type=Path, help="Optional path to rsi-mock/mock-hardening")
    p_auto.add_argument("--provider", choices=("antigravity", "codex", "chat"), default="antigravity")
    p_auto.add_argument("--model", help="Model name for distillation")
    p_auto.add_argument("--methods-base", type=Path, default=RESOURCES_DIR / "methods.json")
    p_auto.add_argument("--methods-store", type=Path, default=RESOURCES_DIR / "learned_methods.json")
    p_auto.add_argument("--log", type=Path, default=RESOURCES_DIR / "iteration_log.jsonl")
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

    if args.command == "evolve-code":
        diag_doc = json.loads(args.diagnosis.read_text(encoding="utf-8")) if args.diagnosis and args.diagnosis.is_file() else None
        fc_doc = json.loads(args.failure_cases.read_text(encoding="utf-8")) if args.failure_cases and args.failure_cases.is_file() else None
        res = evolve_code_patch(
            repo_root=args.repo_root,
            target_files=args.target_files,
            out_patch_path=args.out_patch,
            diagnosis=diag_doc,
            failure_cases=fc_doc,
            provider=args.provider,
            model_name=args.model,
            max_attempts=args.max_attempts,
            run_tests=not args.skip_tests,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["passed"] else 1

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

    if args.command == "autonomous":
        base_su = json.loads(args.baseline_suite.read_text(encoding="utf-8")) if args.baseline_suite and args.baseline_suite.is_file() else None
        diag_doc = json.loads(args.diagnosis.read_text(encoding="utf-8")) if args.diagnosis and args.diagnosis.is_file() else None
        fc_doc = json.loads(args.failure_cases.read_text(encoding="utf-8")) if args.failure_cases and args.failure_cases.is_file() else None
        res = run_autonomous_evolution(
            repo_root=args.repo_root,
            methods_base=args.methods_base,
            current_store=args.methods_store,
            work_dir=args.work_dir,
            report_path=args.report,
            manifest_path=args.manifest,
            target=args.target,
            baseline_suite=base_su,
            diagnosis=diag_doc,
            failure_cases=fc_doc,
            mock_gate_path=args.mock_gate,
            mock_hardening_root=args.mock_hardening_root,
            provider=args.provider,
            model_name=args.model,
            run_tests=not args.skip_tests,
            promote=args.promote,
            log_path=args.log,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if (res.get("gate") is None or res["gate"].get("passed")) else 1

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
            evo = reflect_and_evolve(
                report_path=args.report,
                manifest_path=args.manifest,
                methods_base=args.methods_base,
                current_store=args.methods_store,
                candidate_store=cand_path,
                target=args.target,
                provider=args.provider,
                model_name=args.model,
            )
            if evo.get("skipped") or not evo.get("accepted"):
                print(json.dumps({"skipped": True, "reason": evo.get("reason") or "no_accepted_refinements", "evolve": evo}, ensure_ascii=False, indent=2))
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
