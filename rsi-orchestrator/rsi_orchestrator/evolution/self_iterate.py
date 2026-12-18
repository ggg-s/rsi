#!/usr/bin/env python3
"""Outer-loop Recursive Self-Improvement (RSI) driver for rsi-analysis + rsi-mock.

Separates single-target delivery from post-delivery system evolution:
  - `score`:   Compute objective recall, false-positive, round, and cache-hit metrics
               by comparing an rsi-analysis report against rsi-mock manifest.tsv verdicts.
  - `evolve`:  Distill confirmed/missed findings into domain-agnostic method refinements
               in an isolated candidate store (enforcing MethodLibrary.record_local guards).
  - `gate`:    Check candidate integrity and regression metrics. Only outer_loop may supply a release review.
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
from . import framework, release, safeguards as guard, strategy_cases
from pathlib import Path
from rsi_orchestrator.paths_util import METHODS_BASE, PROJECT_DIR, RESOURCES_DIR

from rsi_analysis.core.convergence import _unwrap_json_envelope
from rsi_analysis.core.lifecycle import ALL_PHASES
from rsi_orchestrator.knowledge.method_library import MethodLibrary
from rsi_orchestrator.verification.mock_bridge import validate_mock_gate

HERE = PROJECT_DIR


_DIFF_FILE_RE = re.compile(r"^\+\+\+\s+(?:b/)?(\S+)")
_DIFF_HUNK_RE = re.compile(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@")


def _norm_anchor_path(raw: str) -> str:
    # Only strip a literal "./". Directory names a/ and b/ are valid in the
    # snapshot; diff-side prefixes are consumed by _DIFF_FILE_RE.
    return raw.strip().replace("\\", "/").removeprefix("./")


def _parse_patch_hunk_ranges(patch_text: str) -> list[tuple[str, int, int]]:
    ranges: list[tuple[str, int, int]] = []
    cur_path = ""
    for raw_line in patch_text.splitlines():
        m_file = _DIFF_FILE_RE.match(raw_line)
        if m_file:
            candidate = m_file.group(1).strip()
            cur_path = "" if candidate == "/dev/null" else _norm_anchor_path(candidate)
            continue
        if not cur_path:
            continue
        m_hunk = _DIFF_HUNK_RE.match(raw_line)
        if m_hunk:
            old_lo = max(1, int(m_hunk.group(1)))
            old_cnt = int(m_hunk.group(2)) if m_hunk.group(2) is not None else 1
            old_hi = max(old_lo, old_lo + max(1, old_cnt) - 1)
            ranges.append((cur_path, old_lo, old_hi))
    return ranges


def _extract_issue_line_ranges(issue: dict) -> list[tuple[str, int, int]]:
    out: list[tuple[str, int, int]] = []
    refs = list(issue.get("evidence") or [])
    cc = issue.get("call_chain")
    if isinstance(cc, dict) and isinstance(cc.get("edges"), dict):
        for edge in cc["edges"].values():
            if isinstance(edge, dict) and isinstance(edge.get("evidence"), dict):
                refs.append(edge["evidence"])
    for ref in refs:
        if not isinstance(ref, dict) or not ref.get("path") or (ref.get("repo") or "target") != "target":
            continue
        raw_s = ref.get("start") if ref.get("start") is not None else ref.get("start_line")
        if not isinstance(raw_s, int) or isinstance(raw_s, bool) or raw_s < 1:
            continue
        raw_e = ref.get("end") if ref.get("end") is not None else ref.get("end_line")
        end_ln = raw_e if (isinstance(raw_e, int) and not isinstance(raw_e, bool) and raw_e >= raw_s) else raw_s
        out.append((_norm_anchor_path(str(ref["path"])), raw_s, end_ln))
    return out


_FAILURE_STOPWORDS = frozenset({
    "a", "an", "the", "in", "on", "at", "of", "to", "for", "with", "when", "where",
    "is", "are", "was", "were", "be", "can", "may", "does", "do", "if", "or", "and", "by", "from",
})
_CONFLICTING_MODE_PAIRS = (
    ("async", "sync"),
    ("eager", "graph"),
    ("prefill", "decode"),
    ("enable", "disable"),
)


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9_]{2,}|[\u4e00-\u9fff]{2,}", text.casefold())
        if tok not in _FAILURE_STOPWORDS
    }


def _semantic_field_match(ref_val: str, cand_val: str, *, min_recall: float = 0.5) -> bool:
    if ref_val == cand_val:
        return True
    if not ref_val or not cand_val:
        return False
    ref_toks = _content_tokens(ref_val)
    cand_toks = _content_tokens(cand_val)
    for left, right in _CONFLICTING_MODE_PAIRS:
        if (left in ref_toks and right in cand_toks and left not in cand_toks) or (
            right in ref_toks and left in cand_toks and right not in cand_toks
        ):
            return False
    if not ref_toks or not cand_toks:
        return False
    overlap = len(ref_toks & cand_toks)
    return (overlap / len(ref_toks)) >= min_recall and (overlap / min(len(ref_toks), len(cand_toks))) >= min_recall


def _same_failure(reference: dict, candidate: dict) -> bool:
    """Require an independent defect identity while tolerating minor LLM phrasing variation across re-runs."""
    def norm(row, key):
        value = row.get("initial_" + key) or row.get(key)
        return " ".join(value.casefold().split()) if isinstance(value, str) else ""

    if reference.get("probe_category"):
        # Active probes have a synthetic title and generic phase. Only the
        # observed symptom is evidence of which failure actually occurred.
        if reference.get("runtime_verdict") != "CONFIRMED":
            return False
        symptom = norm(reference, "observation")
        if len(symptom) < 8:
            return False
        return any(
            symptom == norm(candidate, field) or _semantic_field_match(symptom, norm(candidate, field), min_recall=0.6)
            for field in ("question", "observation", "decision")
        )
    if norm(reference, "phase") != norm(candidate, "phase"):
        return False
    for key in ("resource", "configuration"):
        if not _semantic_field_match(norm(reference, key), norm(candidate, key), min_recall=0.5):
            return False
    question = norm(reference, "question")
    if not question:
        return False
    if question == norm(candidate, "question"):
        return True
    cand_blob = " ".join(norm(candidate, f) for f in ("question", "observation", "decision")).strip()
    return _semantic_field_match(question, norm(candidate, "question"), min_recall=0.5) or _semantic_field_match(
        question, cand_blob, min_recall=0.65
    )


def _critic_blocks_supported(row: dict) -> bool:
    cr = row.get("critic_review") or {}
    verdict = cr.get("verdict")
    if verdict == "DUPLICATE":
        return True
    if verdict == "DOWNGRADE_NEEDS_VERIFY" and not cr.get("incomplete"):
        return True
    return False


def _align_unmatched_by_code_anchors(
    *,
    aligned: dict[str, dict],
    unmatched_fids: list[str],
    candidate_issues: list[dict],
    ref_issues_by_id: dict[str, dict],
    manifest_rows_by_fid: dict[str, dict],
    manifest_dir: Path,
) -> None:
    """Match moved citations and verified probes only on unique, corroborated edges."""
    claimed = {id(v) for v in aligned.values()}
    candidates = [(idx, row, _extract_issue_line_ranges(row))
                  for idx, row in enumerate(candidate_issues) if id(row) not in claimed]
    matches = {}
    for fid in unmatched_fids:
        ref = ref_issues_by_id.get(fid)
        if not ref:
            continue
        ranges = _extract_issue_line_ranges(ref)
        # Only an active probe with no line information may source locations
        # from its independently executed fix. Never widen a static citation.
        if not ranges and ref.get("probe_category"):
            case_id = str((manifest_rows_by_fid.get(fid) or {}).get("case_id") or "")
            if not case_id or Path(case_id).name != case_id or case_id in (".", ".."):
                continue
            paths = {_norm_anchor_path(ev["path"]) for ev in ref.get("evidence") or []
                     if isinstance(ev, dict) and ev.get("path") and (ev.get("repo") or "target") == "target"}
            patch_file = manifest_dir / "cases" / case_id / "fix.patch"
            try:
                ranges = [r for r in _parse_patch_hunk_ranges(patch_file.read_text(encoding="utf-8"))
                          if r[0] in paths]
            except (OSError, UnicodeError):
                continue
        for idx, cand, citations in candidates:
            if not _same_failure(ref, cand):
                continue
            if any(p == q and lo <= end and start <= hi
                   for p, lo, hi in ranges for q, start, end in citations):
                matches.setdefault(fid, []).append(idx)

    # Don't break ties using span length. A broad evidence window should not
    # beat a specific one or get credit for two distinct verified defects.
    uses = Counter(idx for indexes in matches.values() for idx in indexes)
    for fid, indexes in matches.items():
        if len(indexes) == 1 and uses[indexes[0]] == 1:
            aligned[fid] = candidate_issues[indexes[0]]


def score_run(
    report_path: Path,
    manifest_path: Path,
    *,
    target: str | None = None,
    reference_report: Path | None = None,
    verified_report: Path | None = None,
) -> dict:
    """Compare an rsi-analysis JSON report against verified verdicts in manifest.tsv."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    issues = report.get("issues") or []
    issues_by_id = {str(i.get("id", "")).strip(): i for i in issues if i.get("id")}

    def revisions(doc):
        comparison = doc.get("comparison") or {}
        snapshots = doc.get("snapshots") or {}
        return (comparison.get("target_commit") or doc.get("commit") or snapshots.get("target"),
                comparison.get("baseline_commit"), snapshots.get("upstream"))

    mismatch = False
    reference: dict = {}

    if reference_report is not None:
        reference = json.loads(reference_report.read_text(encoding="utf-8"))
        mismatch = revisions(reference) != revisions(report)
        issues_by_id = guard.align_issues(reference.get("issues") or [], issues) if not mismatch else {}

    confirmed_findings: list[str] = []
    negative_findings: list[str] = []
    manifest_rows_by_fid: dict[str, dict] = {}
    with manifest_path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if target and row.get("target", "").strip() != target:
                continue
            verdict = (row.get("verdict") or "").strip().upper()
            raw_finding = (row.get("finding") or "").strip()
            # Support slash-grouped IDs like "R6/R8/R10"
            finding_ids = [tok.strip() for tok in raw_finding.split("/") if tok.strip()]
            for fid in finding_ids:
                manifest_rows_by_fid.setdefault(fid, row)
            if verdict == "CONFIRMED":
                confirmed_findings.extend(finding_ids)
            elif verdict == "REFUTED":
                negative_findings.extend(finding_ids)

    confirmed_set = sorted(set(confirmed_findings))
    negative_set = sorted(set(negative_findings))

    if reference_report is not None and not mismatch:
        unmatched_fids = [fid for fid in [*confirmed_set, *negative_set] if fid not in issues_by_id]
        if unmatched_fids:
            ref_issues_by_id: dict[str, dict] = {
                str(i.get("id", "")).strip(): i
                for i in (reference.get("issues") or [])
                if isinstance(i, dict) and i.get("id")
            }
            if verified_report is not None and verified_report.is_file():
                try:
                    v_doc = json.loads(verified_report.read_text(encoding="utf-8"))
                    if revisions(v_doc) != revisions(reference):
                        mismatch = True
                        v_doc = {}
                    for i in v_doc.get("issues") or []:
                        if isinstance(i, dict) and i.get("id"):
                            ref_issues_by_id.setdefault(str(i["id"]).strip(), i)
                except (OSError, ValueError):
                    pass
            _align_unmatched_by_code_anchors(
                aligned=issues_by_id,
                unmatched_fids=unmatched_fids,
                candidate_issues=issues,
                ref_issues_by_id=ref_issues_by_id,
                manifest_rows_by_fid=manifest_rows_by_fid,
                manifest_dir=manifest_path.parent,
            )

    supported_ids = {
        iid for iid, row in issues_by_id.items()
        if row.get("status") == "supported" and not _critic_blocks_supported(row)
    }
    hits = [fid for fid in confirmed_set if fid in supported_ids]
    missed = [fid for fid in confirmed_set if fid not in supported_ids]
    false_positives = [fid for fid in negative_set if fid in supported_ids]

    critic = report.get("critic_summary") or {}
    incomplete = (report.get("pending_corrections") or report.get("critic_status") == "partial"
                  or critic.get("unreviewed") or critic.get("error")
                  or any((i.get("critic_review") or {}).get("incomplete") for i in issues))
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
        "review_status": "partial" if incomplete else report.get("review_status", "complete"),
        "snapshot_mismatch": mismatch,
        "interruption_reason": report.get("interruption_reason"),
        "rounds": int(report.get("model_rounds") or 0),
        "controller_errors": int(stats.get("controller_errors") or 0),
        "prompt_tokens": prompt_tokens,
        "cache_hit_tokens": cache_hits,
        "cache_hit_rate": cache_hit_rate,
        "issues_summary": report.get("issue_summary") or {},
        "confirmed_total": len(confirmed_set),
        "confirmed_ids": confirmed_set,
        "negative_ids": negative_set,
        "confirmed_hits": len(hits),
        "hit_ids": hits,
        "missed_confirmed": missed,
        "false_positives": len(false_positives),
        "false_positive_ids": false_positives,
        "recall": round(len(hits) / len(confirmed_set), 4) if confirmed_set else None,
    }


def _build_evolution_model(
    provider: str,
    model_name: str | None,
    *,
    reasoning_effort: str | None = None,
    default_antigravity: str | None = "gemini-4-neon-medium",
):
    """Build a unified LLM client for evolution/reflection/patch nodes with bounded timeout and reasoning_effort."""
    from rsi_analysis.cli.main import resolve_model_timeout

    call_timeout = resolve_model_timeout(None)
    eff_reasoning = reasoning_effort or os.getenv("RSI_REASONING_EFFORT") or None
    if provider == "antigravity":
        from rsi_analysis.models.antigravity_model import AntigravityModel
        return AntigravityModel(
            model_name or default_antigravity,
            timeout=call_timeout,
            reasoning_effort=eff_reasoning,
        )
    if provider == "codex":
        from rsi_analysis.models.codex_model import CodexModel
        return CodexModel(
            model_name,
            timeout=call_timeout,
            reasoning_effort=eff_reasoning,
        )
    from rsi_analysis.cli.main import ChatModel
    return ChatModel(
        os.getenv("RSI_MODEL_URL", ""),
        model_name or os.getenv("RSI_MODEL", ""),
        os.getenv("RSI_API_KEY"),
        timeout=call_timeout,
        reasoning_effort=eff_reasoning,
    )


def _load_proposals_from_model(
    report_path: Path,
    manifest_path: Path,
    *,
    target: str | None,
    provider: str,
    model_name: str | None,
    methods_base: Path,
    reasoning_effort: str | None = None,
) -> list[dict]:
    """Ask a model to distill confirmed/missed cases into domain-agnostic refinements."""
    score = score_run(report_path, manifest_path, target=target)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    methods = json.loads(methods_base.read_text(encoding="utf-8"))
    method_ids = [m["id"] for m in methods]
    model = _build_evolution_model(
        provider,
        model_name,
        reasoning_effort=reasoning_effort,
        default_antigravity=None,
    )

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
    methods_base: Path = METHODS_BASE,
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
        "allowed_phases": list(ALL_PHASES),
        "existing_refinements": existing_summary,
        "unverified_method_proposals": report.get("method_proposals") or [],
    }
    packet["evolution_necessity"] = assess_evolution_necessity(packet)
    return packet


def _build_reflection_proposer(provider: str, model_name: str | None, reasoning_effort: str | None = None):
    """Build an LLM-backed meta-learner that distills CONFIRMED bugs & REFUTED false positives into refinements."""
    model = _build_evolution_model(provider, model_name, reasoning_effort=reasoning_effort)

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
        return _decode_evolution_json(raw, expect_list=True)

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
    reasoning_effort: str | None = None,
    max_attempts: int = 2,
) -> dict:
    """Reflect on CONFIRMED + REFUTED runtime verdicts and evolve an isolated candidate store with bounded retry."""
    if current_store.resolve() == candidate_store.resolve():
        raise ValueError("Candidate must be isolated from the live store")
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

    prop_fn = proposer or _build_reflection_proposer(provider, model_name, reasoning_effort=reasoning_effort)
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
        last_evo = evolve_candidate(proposals, methods_base, current_store, candidate_store,
                                    valid_sources={r["case_id"] for r in packet["confirmed_issues"]
                                                   + packet["refuted_false_positives"] if r.get("case_id")})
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
    valid_sources: set[str] | None = None,
    dedup_skip_threshold: float = 0.72,
    dedup_merge_threshold: float = 0.45,
) -> dict:
    """Apply proposals onto an isolated candidate store copy with SKIP/MERGE/ADD semantic dedup & anti-overfitting checks."""
    if current_store.resolve() == candidate_store.resolve():
        raise ValueError("Candidate must be isolated from the live store")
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
            case_ids = item.get("case_ids")
            if (not isinstance(case_ids, list) or not case_ids or "verified-run" in case_ids
                    or (valid_sources is not None and not set(case_ids) <= valid_sources)):
                raise ValueError("Proposal requires traceable case_ids from verified feedback")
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
            if outcome in (
                "MISS",
                "PARTIAL_OTHER_DEFECT",
                "PARTIAL_DEFECT_HIT",
                "FALSE_POSITIVE",
                "SEMANTIC_ONLY",
                "NEEDS_VERIFY",
                "FP",
                "ERROR",
            ):
                cid = case.get("case_id") or case.get("id")
                label = case.get("label")
                exp_dec = case.get("expected_decision") or (
                    "REQUEST_CHANGES" if label == "positive" else ("APPROVE" if label == "negative" else None)
                )
                method_issues.append({
                    "case_id": cid,
                    "outcome": "FALSE_POSITIVE" if outcome == "FP" else outcome,
                    "expected": exp_dec,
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
            "suggested_action": "Report verification gaps for separate review. Do not modify verification or grading code.",
        })

    # Aggregate dynamic mock verification failure modes from sibling repro/<case_id>/repro_summary.json
    repro_taxonomy: dict[str, dict] = {}
    missed_set = {
        m["case_id"]
        for m in method_issues
        if m.get("outcome") in ("MISS", "PARTIAL_OTHER_DEFECT", "PARTIAL_DEFECT_HIT", "SEMANTIC_ONLY", "NEEDS_VERIFY")
    }
    for rp in report_paths:
        cid = (
            rp.parent.name
            if rp.name == "report.json"
            else (rp.name[:-len("_report.json")] if rp.name.endswith("_report.json") else rp.stem)
        )
        if missed_set and cid not in missed_set:
            continue
        rs_candidates = [
            rp.parent / "repro" / cid / "repro_summary.json",
            rp.parent / "repro" / "repro_summary.json",
        ]
        rs_path = next((p for p in rs_candidates if p.is_file()), None)
        if rs_path is None:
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
            "suggested_action": "Flag the after-fix trace for independent verifier review. Keep the verdict inconclusive.",
        })
    if repro_taxonomy.get("triton_or_env_artifact_ignored", {}).get("case_count", 0) > 0:
        b = repro_taxonomy["triton_or_env_artifact_ignored"]
        action_items.append({
            "layer": "mock_runtime",
            "priority": "high",
            "symptom": f"{b['case_count']} missed PR(s) had probes ignored as Triton/env compilation artifacts.",
            "affected_cases": b["cases"],
            "suggested_action": "Request separate review of compilation artifacts. Preserve the current verifier.",
        })
    if repro_taxonomy.get("import_or_harness_error", {}).get("case_count", 0) > 0:
        b = repro_taxonomy["import_or_harness_error"]
        action_items.append({
            "layer": "mock_harness",
            "priority": "medium",
            "symptom": f"{b['case_count']} missed PR(s) failed with import/attribute errors in the mock harness before reaching target logic.",
            "affected_cases": b["cases"],
            "suggested_action": "Report the harness failure separately. Do not infer a code defect.",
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


CODE_EVOLUTION_ALLOWLIST = guard.ALLOWED
def _decode_evolution_json(raw: str, *, expect_list: bool = False, preferred_keys: tuple[str, ...] = ()):
    """Robustly extract a JSON list or dict from LLM responses containing <think> or surrounding prose."""
    cleaned = _unwrap_json_envelope(raw)
    decoder = json.JSONDecoder()
    if expect_list:
        try:
            direct = json.loads(cleaned)
            if isinstance(direct, list):
                return direct
            if isinstance(direct, dict):
                for wrapper_key in ("proposals", "refinements", "items", "rules"):
                    if isinstance(direct.get(wrapper_key), list):
                        return direct[wrapper_key]
        except ValueError:
            pass
        arrays: list[list] = []
        pos = 0
        while True:
            idx = cleaned.find("[", pos)
            if idx == -1:
                break
            try:
                arr, end_idx = decoder.raw_decode(cleaned, idx)
                if isinstance(arr, list):
                    arrays.append(arr)
                pos = max(idx + 1, end_idx)
            except ValueError:
                pos = idx + 1
        if arrays:
            return arrays[-1]
        raise ValueError("Meta-learner must return a JSON array of refinement proposals")

    dicts: list[dict] = []
    pos = 0
    while True:
        idx = cleaned.find("{", pos)
        if idx == -1:
            break
        try:
            obj, end_idx = decoder.raw_decode(cleaned, idx)
            if isinstance(obj, dict):
                dicts.append(obj)
            pos = max(idx + 1, end_idx)
        except ValueError:
            pos = idx + 1
    if preferred_keys:
        for obj in reversed(dicts):
            if any(k in obj for k in preferred_keys):
                return obj
    if dicts:
        return dicts[-1]
    raise ValueError("Expected a valid JSON object from evolution proposer")


check_patch_allowlist = guard.check_patch_allowlist


def _build_code_patch_proposer(provider: str, model_name: str | None, reasoning_effort: str | None = None):
    """Build an LLM proposer that emits minimal domain-agnostic search/replace edits for allowlisted files."""
    model = _build_evolution_model(provider, model_name, reasoning_effort=reasoning_effort)

    sys_prompt = (
        "You are an RSI code-layer self-improvement engineer. Given recurring failure cases and diagnosis "
        "from benchmark runs plus the current source of allowlisted strategy file(s), propose a MINIMAL, "
        "general improvement. A FRAMEWORK_EVOLVE proposal may refactor several related entry points, "
        "extract helpers and connect stages across files. Use the workflow and development evidence to locate the cause.\n"
        "STRICT RULES:\n"
        "1. ONLY edit files in `allowed_files`. Never mention specific PR numbers, repo names, model names "
        "(DeepSeek, Qwen, GLM, Llama, MiniMax), or target-specific class names in the edits.\n"
        "2. Each edit's `target` MUST match an EXACT contiguous substring of the current file.\n"
        "3. Preserve entry signatures, evidence handling and verdicts. Use pure computation, no I/O or reflection. "
        "New modules live under module_directories. Define only simple unannotated public functions. "
        "Import helpers inside editable bodies via e.g. from rsi_analysis.framework.routing import priority. "
        "No cross-package imports. Create with {\"path\":\"...\",\"action\":\"create\",\"content\":\"...\"}.\n"
        "4. Preserve all existing general adversarial checks, boundary probes, and contract guards; NEVER delete, "
        "narrow, or replace broad general checks with narrow one-off checks (append or refine additively so "
        "previously caught bugs never regress).\n"
        "5. Return ONLY a raw JSON object:\n"
        '{"rationale": "...", "edits": [{"path": "rsi-analysis/rsi_analysis/core/prompts.py", "target": "...", "replacement": "..."}]}.'
    )

    def _propose(context: dict, previous_error: str | None) -> dict:
        payload = dict(context)
        if previous_error:
            payload["previous_attempt_error"] = previous_error[-2000:]
        raw = model.respond([
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ])
        parsed = _decode_evolution_json(raw, preferred_keys=("edits",))
        if not isinstance(parsed, dict) or not isinstance(parsed.get("edits"), list):
            raise ValueError("Code patch proposer must return a JSON object with an 'edits' list")
        return parsed

    return _propose


def _run_component_tests(root: Path) -> subprocess.CompletedProcess:
    """Run each package in its own process so tests from sibling packages cannot collide."""
    components = [root / name for name in ("rsi-analysis", "rsi-mock", "rsi-orchestrator")
                  if (root / name / "tests").is_dir()]
    if root == HERE.parent and len(components) != 3:
        return subprocess.CompletedProcess([], 1, "", "All three component test suites are required")
    if not components and not (root / "tests").is_dir() and not any(root.glob("test_*.py")):
        return subprocess.CompletedProcess([], 1, "", "No unit tests in this checkout")
    for directory in components or [root]:
        result = subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "discover", "-s",
             "tests" if (directory / "tests").is_dir() else "."],
            cwd=directory, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=360,
            env={**os.environ, "PYTHONPATH": str(directory)},
        )
        if not result.returncode and not re.search(r"Ran [1-9]\d* tests? in ", result.stderr):
            return subprocess.CompletedProcess(result.args, 1, result.stdout, "No unit tests executed")
        if result.returncode:
            break
    return result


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
    reasoning_effort: str | None = None,
    max_attempts: int = 2,
    run_tests: bool = True,
    allowlist: frozenset[str] = CODE_EVOLUTION_ALLOWLIST,
    framework_mode: bool = False,
) -> dict:
    """Generate and validate a complete proposal before candidate evaluation."""
    allowlist = guard.ALLOWED.intersection(allowlist)
    disallowed_targets = [f for f in target_files if f not in allowlist and not
                          (allowlist == guard.ALLOWED and framework.module_path(f))]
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
        fp = guard.source_path(repo_root, rel)
        if not fp.exists() and framework.module_path(rel):
            continue
        if not fp.is_file():
            return {"passed": False, "attempts": 0, "patch_path": None, "rationale": None, "reasons": [f"Target file not found: {rel}"]}
        file_contents[rel] = fp.read_text(encoding="utf-8")

    context = {
        "allowed_files": target_files,
        "framework_mode": framework_mode or len(target_files) > 1,
        "workflow": framework.flow_context(repo_root),
        "editable_bodies": {k: guard.BODIES.get(k, ["prompt literals"]) for k in target_files},
        "diagnosis": diagnosis or {},
        "failure_cases": failure_cases or [],
        "files": file_contents,
    }
    prop_fn = proposer or _build_code_patch_proposer(provider, model_name, reasoning_effort=reasoning_effort)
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

            sources = {}
            for edit in edits:
                rel = edit.get("path")
                if (edit.get("action") == "create" and allowlist == guard.ALLOWED
                        and framework.module_path(rel)):
                    if rel in sources or guard.source_path(repo_root, rel).exists():
                        raise ValueError("Cannot create over an existing module")
                    sources[rel] = edit["content"]
                    continue
                if rel not in file_contents:
                    raise ValueError("Anti-reward-hacking: protected or unrequested target")
                source = sources.get(rel, file_contents[rel])
                target = edit.get("target")
                if not target or source.count(target) != 1:
                    raise ValueError("Expected a unique verbatim edit target")
                sources[rel] = source.replace(target, edit["replacement"], 1)
            rel = next(iter(sources))
            if framework_mode:
                patch_text = framework.encode(repo_root, sources)
            elif len(sources) == 1 and rel == guard.PROMPTS:
                patch_text = guard.prompt_diff(file_contents[rel], sources[rel])
            elif len(sources) == 1 and rel in guard.BODIES:
                try:
                    patch_text = guard.strategy_diff(rel, file_contents[rel], sources[rel])
                except ValueError:
                    patch_text = framework.encode(repo_root, sources)
            else:
                patch_text = framework.encode(repo_root, sources)
            out_patch_path.parent.mkdir(parents=True, exist_ok=True)
            out_patch_path.write_text(patch_text, encoding="utf-8")
            check = validate_worktree_patch(repo_root, out_patch_path, run_tests=run_tests)
            if not check["passed"]:
                raise ValueError(str(check["reasons"]))
            return {"passed": True, "attempts": attempts_used, "patch_path": str(out_patch_path),
                    "operation": guard.strategy_name(repo_root, out_patch_path),
                    "format": framework.SCHEMA if patch_text.startswith("{") else "unified-diff",
                    "touched_files": sorted(sources), "rationale": last_rationale, "reasons": []}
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
    enforce_allowlist: bool = True,
) -> dict:
    """Validate strategy boundaries and run the affected package tests. Legacy callers cannot disable the policy."""
    try:
        with guard.analysis_copy(repo_root, patch_path, integration=run_tests) as source:
            if run_tests:
                files, _ = guard.changes(repo_root, patch_path)
                components = {f.split("/")[0] for f in files}
                if (source.parent / "rsi-orchestrator/tests").is_dir():
                    components.add("rsi-orchestrator")
                for component in sorted(components):
                    tp = _run_component_tests(source.parent / component)
                    if tp.returncode:
                        raise ValueError("Candidate tests failed: " + tp.stderr[-600:])
        return {"passed": True, "tests_ok": run_tests, "reasons": []}
    except (ValueError, TypeError, KeyError, AttributeError, SyntaxError, OSError, subprocess.SubprocessError) as exc:
        return {"passed": False, "tests_ok": False, "reasons": [str(exc)]}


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
    mock_gate_paths: list[Path] | None = None,
    review: guard.IndependentReview | None = None,
    mock_hardening_root: Path | None = None,
    worktree_patch: Path | None = None,
    repo_root: Path | None = None,
    run_tests: bool = True,
    promote: bool = False,
    log_path: Path | None = None,
) -> dict:
    """Validate candidate store via integrity, mock gate.json, unit tests, and non-regression rules."""
    reasons: list[str] = []

    root = repo_root or HERE.parent
    try:
        expected = tuple(map(guard.digest, guard.publication_inputs(root, current_store, candidate_store, worktree_patch)))
    except (ValueError, OSError, SyntaxError, TypeError, KeyError, AttributeError) as exc:
        expected = ()
        reasons.append(str(exc))
    if promote and (not run_tests or type(review) is not guard.IndependentReview):
        reasons.append("Publication requires unit tests and an independent holdout review")
    if promote and type(review) is guard.IndependentReview and baseline_suite and candidate_suite:
        for sc in (baseline_suite, candidate_suite):
            if {r["case_id"] for r in sc.get("cases", [])} != review.train_ids:
                reasons.append("Case set differs from pinned development suite")
    if promote and not (baseline_suite and candidate_suite):
        reasons.append("Missing independent development A/B scores")
    # 0. External rsi-mock v8.5+ gate.json check (if supplied)
    gate_files = list(dict.fromkeys(([mock_gate_path] if mock_gate_path else []) + (mock_gate_paths or [])))
    mock_gates = [validate_mock_gate(path, mock_hardening_root=mock_hardening_root) for path in gate_files]
    for gate in mock_gates:
        if not gate["passed"]:
            reasons.extend(f"Mock gate.json failed: {r}" for r in gate["reasons"])
    mock_gate_res = next((gate for gate in mock_gates if not gate["passed"]), mock_gates[0] if mock_gates else None)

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
    try:
        changed = guard.validate_rules(curr_entries, cand_entries)
        if not changed and not worktree_patch:
            reasons.append("No substantive change to publish")
        if promote and type(review) is guard.IndependentReview and changed:
            prior = {(r["method_id"], r["id"]): r for r in curr_entries}
            for entry in cand_entries:
                old = prior.get((entry["method_id"], entry["id"]), {})
                if old != entry:
                    ids = {s.get("case_id") for s in entry["sources"] if s not in old.get("sources", [])}
                    if not ids or not ids <= review.train_ids:
                        raise ValueError("Unverified development case references")
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        reasons.append(f"Invalid candidate: {exc}")
    curr_ids = {(e["method_id"], e["id"]) for e in curr_entries}
    added_ids = [
        f"{e['method_id']}.{e['id']}" for e in cand_entries
        if (e.get("method_id"), e.get("id")) not in curr_ids
    ]

    # 2. Unit test gate
    tests_ok = False
    if run_tests and not reasons:
        proc = _run_component_tests(HERE.parent)
        tests_ok = proc.returncode == 0
        if not tests_ok:
            tail = "\n".join((proc.stderr or proc.stdout).splitlines()[-8:])
            reasons.append(f"Unit test suite failed:\n{tail}")

    # 3. Quantitative score gate (when comparative scores are provided)
    if candidate_score is not None:
        if (candidate_score.get("investigation_status", "converged") != "converged" or
                candidate_score.get("review_status", "complete") != "complete" or candidate_score.get("snapshot_mismatch")):
            reasons.append("Incomplete candidate analysis")
        cand_fp = int(candidate_score.get("false_positives") or 0)
        if cand_fp > 0:
            reasons.append(f"False-positive hard gate violated: candidate false_positives={cand_fp}")
        if baseline_score is not None:
            base_hits = int(baseline_score.get("confirmed_hits") or 0)
            cand_hits = int(candidate_score.get("confirmed_hits") or 0)
            if (baseline_score.get("investigation_status", "converged") != "converged"
                    or baseline_score.get("review_status", "complete") != "complete"
                    or baseline_score.get("snapshot_mismatch")):
                reasons.append("Incomplete baseline analysis")
            for field in ("confirmed_ids", "negative_ids"):
                if set(baseline_score.get(field, [])) != set(candidate_score.get(field, [])):
                    reasons.append(f"Evaluation labels changed: {field}")
            for label, score, total in (("baseline", baseline_score, base_hits),
                                        ("candidate", candidate_score, cand_hits)):
                ids = score.get("hit_ids") or []
                if len(ids) != total or len(set(ids)) != total:
                    reasons.append(f"Inconsistent {label} hit identities")
                if "confirmed_ids" in score and not set(ids) <= set(score["confirmed_ids"]):
                    reasons.append(f"Unverified {label} hit identities")
            if not set(baseline_score.get("hit_ids", [])) <= set(candidate_score.get("hit_ids", [])):
                reasons.append("Previously confirmed finding lost")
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
            if promote or baseline_suite.get("cases") or candidate_suite.get("cases"):
                try:
                    guard.check_retention(
                        baseline_suite,
                        candidate_suite,
                        require_gain=True,
                        allow_controller_jitter=bool(not promote and cand_rec > base_rec and suite_fp == 0),
                    )
                except (ValueError, TypeError, KeyError) as exc:
                    reasons.append(str(exc))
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

    # 5. Isolated strategy and prompt patch gate
    worktree_res: dict | None = None
    if worktree_patch is not None and not reasons:
        eff_root = repo_root or HERE.parent
        worktree_res = validate_worktree_patch(
            eff_root, worktree_patch, run_tests=run_tests, enforce_allowlist=(eff_root / "rsi-analysis").is_dir()
        )
        if not worktree_res["passed"]:
            reasons.extend(worktree_res["reasons"])
        elif candidate_suite is not None and baseline_suite is not None:
            try:
                plan = guard.bundle(root, worktree_patch)
                strategy_cases.require_gain(guard.changes(root, worktree_patch)[1], baseline_suite, candidate_suite,
                                            framework=bool(plan))
                if plan:
                    framework.require_execution(plan[0], candidate_suite)
            except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
                reasons.append(str(exc))

    holdout = None
    retention = None
    if promote and not reasons:
        try:
            retention = review.regression_history(candidate_suite)
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            reasons.append("Historical coverage missing, relabelled or lost")
    if promote and not reasons:
        try:
            holdout = review.assess(root, current_store, candidate_store, worktree_patch, retention=retention,
                                    development=(baseline_suite, candidate_suite))
        except (ValueError, OSError, TypeError, KeyError, RuntimeError, subprocess.SubprocessError):
            reasons.append("Independent review rejected or incomplete")
    passed = not reasons
    decision = "promoted" if passed and promote else "passed_dry_run" if passed else "rejected"
    generation = _next_generation(log_path) if log_path else 1
    worktree_patch_applied = str(worktree_patch) if worktree_patch and decision == "promoted" else None

    record = {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "generation": generation if decision == "promoted" else None,
        "decision": decision,
        "holdout": holdout,
        "passed": passed,
        "tests_ok": tests_ok,
        "added_refinements": added_ids,
        "total_refinements": len(cand_entries),
        "reasons": reasons,
        "mock_gates": mock_gates,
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
    if decision == "promoted":
        try:
            release.publish(root, current_store, candidate_store, worktree_patch, expected, log_path, record,
                            retention=retention, review=review)
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            reasons.append(f"Publication failed: {exc}")
            record.update(decision="rejected", passed=False, generation=None)
            record.pop("worktree_patch_applied", None)
    elif log_path is not None:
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
    reasoning_effort: str | None = None,
    run_tests: bool = True,
    promote: bool = True,
    log_path: Path | None = None,
) -> dict:
    """Autonomous Rule-Layer -> Code-Layer escalation: if rule evolution did not pass, automatically evolve allowlisted strategy code."""
    if rule_gate_result is not None and rule_gate_result.get("passed"):
        return {"escalated": False, "layer": "rule", "gate": rule_gate_result}

    work_dir.mkdir(parents=True, exist_ok=True)
    patch_out = work_dir / "auto_escalated_code.patch"
    files = target_files or [guard.PROMPTS]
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
    "FRAMEWORK_EVOLVE",
    "JOINT_EVOLVE",
)


def _build_strategy_decider(provider: str, model_name: str | None, reasoning_effort: str | None = None):
    """Build an LLM meta-decision agent that inspects evidence and decides HOW RSI should self-iterate."""
    model = _build_evolution_model(provider, model_name, reasoning_effort=reasoning_effort)

    sys_prompt = (
        "You are the RSI Meta-Decision Agent governing both inner-loop and outer-loop self-iteration.\n"
        "Given objective scorecards, diagnosis, failure cases, existing learned methods, and the allowlisted "
        "strategy source files, decide the single best next self-improvement action:\n"
        "- 'NO_OP': current methods/code already cover the findings cleanly with 0 FP and no actionable gap.\n"
        "- 'DYNAMIC_VERIFY_FIRST': findings are ambiguous boundary/runtime assumptions that should be "
        "verified in rsi-mock before modifying rules or code.\n"
        "- 'RULE_EVOLVE': failure is a new structural defect pattern or missing countercheck best solved by "
        "adding/merging a domain-agnostic refinement in learned_methods.json.\n"
        "- 'CODE_EVOLVE': improve an allowed analysis, dispatch, simulation or Critic function, or a prompt. Never edit graders, evidence validation or tests.\n"
        "For a failing operation, target its exact function in editable_bodies. Only direct gains count. "
        "Without operation cases prefer prompt or method changes.\n"
        "- 'FRAMEWORK_EVOLVE': restructure multiple tested entry points, create or update shared modules. "
        "List all affected existing source files and explain the mechanism across stages.\n"
        "- 'JOINT_EVOLVE': both a new structural rule AND a strategy code/prompt fix are genuinely needed.\n"
        "Return ONLY a raw JSON object:\n"
        '{"strategy": "NO_OP|DYNAMIC_VERIFY_FIRST|RULE_EVOLVE|CODE_EVOLVE|FRAMEWORK_EVOLVE|JOINT_EVOLVE", '
        '"promotion_mode": "IMMEDIATE|STAGE_CANDIDATE", '
        '"rationale": "concise root-cause explanation", '
        '"target_files": ["rsi-analysis/rsi_analysis/core/prompts.py"], '
        '"focus_guidance": "concrete domain-agnostic instruction for the chosen executor(s)"}.\n'
        "IMMEDIATE requests independent review. Use STAGE_CANDIDATE for limited evidence. "
        "Neither mode bypasses release requirements."
    )

    def _decide(context: dict) -> dict:
        raw = model.respond([
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
        ])
        parsed = _decode_evolution_json(raw, preferred_keys=("strategy",))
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
    repo_root: Path = HERE.parent,
    decider=None,
    provider: str = "antigravity",
    model_name: str | None = None,
    reasoning_effort: str | None = None,
) -> dict:
    """Ask the LLM meta-decision agent how to self-iterate, enforcing deterministic allowlist/enum sanitization."""
    allowlist = guard.ALLOWED.intersection(allowlist)
    context = {
        "scorecard": scorecard or {},
        "diagnosis": diagnosis or {},
        "failure_cases": failure_cases or [],
        "existing_refinements": [
            {"method_id": e.get("method_id"), "id": e.get("id"), "phases": e.get("phases"), "when": e.get("when")}
            for e in (existing_refinements or [])
        ],
        "workflow": framework.flow_context(repo_root),
        "allowed_code_files": sorted(allowlist),
        "directly_tested_operations": sorted({c["operation"] for c in failure_cases or [] if c.get("operation")}),
        "editable_bodies": {k: guard.BODIES.get(k, ["prompt literals"]) for k in allowlist},
    }
    decide_fn = decider or _build_strategy_decider(provider, model_name, reasoning_effort=reasoning_effort)
    raw_decision = decide_fn(context)

    strategy = str(raw_decision.get("strategy") or "NO_OP").strip().upper()
    if strategy not in EVOLUTION_STRATEGIES:
        strategy = "NO_OP"

    raw_files = raw_decision.get("target_files") or []
    sanitized_files = [
        str(p).strip() for p in raw_files
        if isinstance(p, str) and (p.strip() in allowlist or
                                   (allowlist == guard.ALLOWED and framework.module_path(p.strip())))
    ]
    if strategy == "FRAMEWORK_EVOLVE" and (not sanitized_files or len(sanitized_files) != len(raw_files)):
        strategy = "NO_OP"
    if strategy in ("CODE_EVOLVE", "JOINT_EVOLVE") and not sanitized_files:
        if raw_files:
            strategy = "NO_OP"
        else:
            sanitized_files = [guard.PROMPTS] if guard.PROMPTS in allowlist else sorted(allowlist)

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
    review: guard.IndependentReview | None = None,
    provider: str = "antigravity",
    model_name: str | None = None,
    reasoning_effort: str | None = None,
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
        repo_root=repo_root,
        scorecard=eff_score,
        diagnosis=diagnosis,
        failure_cases=failure_cases,
        existing_refinements=existing,
        decider=decider,
        provider=provider,
        model_name=model_name,
        reasoning_effort=reasoning_effort,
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
                reasoning_effort=reasoning_effort,
            )

        elif baseline_suite:
            fp_outcomes = {"FALSE_POSITIVE", "FP"}
            failures = [
                c
                for c in failure_cases or []
                if c.get("case_id")
                and c.get("outcome")
                in ("MISS", "FALSE_POSITIVE", "FP", "PARTIAL_OTHER_DEFECT", "PARTIAL_DEFECT_HIT", "SEMANTIC_ONLY", "NEEDS_VERIFY")
            ]
            if failures:
                misses = [c for c in failures if c["outcome"] not in fp_outcomes]
                packet = {
                    "confirmed_issues": misses,
                    "refuted_false_positives": [c for c in failures if c["outcome"] in fp_outcomes],
                    "missed_confirmed_ids": [c["case_id"] for c in misses],
                    "existing_refinements": MethodLibrary(methods_base, cand_store).load(),
                    "allowed_method_ids": [m["id"] for m in json.loads(methods_base.read_text(encoding="utf-8"))],
                    "allowed_phases": list(ALL_PHASES),
                    "diagnosis": diagnosis,
                }
                propose = rule_proposer or _build_reflection_proposer(provider, model_name, reasoning_effort=reasoning_effort)
                rule_res = evolve_candidate(propose(packet, None), methods_base, current_store, cand_store,
                                            valid_sources={c["case_id"] for c in failures})
        if not rule_res or not rule_res.get("accepted"):
            return {"decision": decision, "rule_evolution": rule_res, "gate": None,
                    "promoted": False, "reasons": ["no_accepted_refinements"]}

    if strategy in ("CODE_EVOLVE", "FRAMEWORK_EVOLVE", "JOINT_EVOLVE"):
        guided_cases = list(failure_cases or [])
        if decision["focus_guidance"]:
            guided_cases.append({"meta_decision_guidance": decision["focus_guidance"]})
        patch_out = work_dir / ("framework.json" if strategy == "FRAMEWORK_EVOLVE" else "autonomous_code.patch")
        code_res = evolve_code_patch(
            repo_root=repo_root,
            target_files=decision["target_files"],
            framework_mode=strategy == "FRAMEWORK_EVOLVE",
            out_patch_path=patch_out,
            diagnosis=diagnosis,
            failure_cases=guided_cases,
            proposer=code_proposer,
            provider=provider,
            model_name=model_name,
            reasoning_effort=reasoning_effort,
            run_tests=run_tests,
        )
        if code_res["passed"] and code_res.get("patch_path"):
            patch_path = Path(code_res["patch_path"])
        else:
            return {
                "decision": decision,
                "rule_evolution": rule_res,
                "code_evolution": code_res,
                "gate": None,
                "promoted": False,
            }

    # Evaluate candidate (if evaluator callback provided) and pass through deterministic iron-clad gate
    cand_score = None
    cand_suite = None
    if candidate_evaluator is not None:
        inputs = guard.publication_inputs(repo_root, current_store, cand_store, patch_path)
        pinned = tuple(map(guard.digest, inputs))
        eval_out = candidate_evaluator(cand_store, patch_path)
        if tuple(map(guard.digest, inputs)) != pinned:
            return {"decision": decision, "gate": None, "promoted": False, "reasons": ["candidate_changed"]}
        if isinstance(eval_out, dict):
            if "total_cases" in eval_out:
                cand_suite = eval_out
            else:
                cand_score = eval_out

    if (baseline_suite is not None and cand_suite is None) or (cand_score is None and cand_suite is None):
        return {"decision": decision, "gate": None, "promoted": False, "reasons": ["missing_candidate_evaluation"]}
    effective_promote = bool(promote and review is not None and run_tests and decision.get("promotion_mode", "IMMEDIATE") == "IMMEDIATE")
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
        review=review,
        log_path=log_path,
    )
    staged_dir: str | None = None
    if gate_res["passed"] and not effective_promote:
        st_dir = work_dir / "staged_candidate"
        st_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cand_store, st_dir / "learned_methods.json")
        if patch_path is not None and patch_path.is_file():
            shutil.copy2(patch_path, st_dir / ("framework.json" if code_res.get("format") == framework.SCHEMA else "code.patch"))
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
    p_evolve.add_argument("--methods-base", type=Path, default=METHODS_BASE)
    p_evolve.add_argument("--methods-store", type=Path, default=RESOURCES_DIR / "learned_methods.json")
    p_evolve.add_argument("--candidate-store", type=Path, required=True)

    p_reflect = sub.add_parser("reflect", help="Reflect on CONFIRMED + REFUTED verdicts to evolve candidate methods")
    p_reflect.add_argument("--report", type=Path, required=True)
    p_reflect.add_argument("--manifest", type=Path, required=True)
    p_reflect.add_argument("--target", help="Optional target filter in manifest.tsv")
    p_reflect.add_argument("--provider", choices=("antigravity", "codex", "chat"), default="antigravity")
    p_reflect.add_argument("--model", help="Model name for reflection")
    p_reflect.add_argument("--max-attempts", type=int, default=2, help="Bounded retries on anti-overfitting validation errors")
    p_reflect.add_argument("--methods-base", type=Path, default=METHODS_BASE)
    p_reflect.add_argument("--methods-store", type=Path, default=RESOURCES_DIR / "learned_methods.json")
    p_reflect.add_argument("--candidate-store", type=Path, required=True)

    p_code = sub.add_parser("evolve-code", help="Synthesize and check an isolated strategy or prompt patch")
    p_code.add_argument("--repo-root", type=Path, default=HERE.parent)
    p_code.add_argument("--target-files", nargs="+", required=True, help="Editable paths: " + ", ".join(sorted(guard.ALLOWED)))
    p_code.add_argument("--diagnosis", type=Path, help="Optional diagnosis JSON from diagnose_runs")
    p_code.add_argument("--failure-cases", type=Path, help="Optional JSON list of summarized failure cases")
    p_code.add_argument("--framework", action="store_true", help="Propose a multi-file framework manifest")
    p_code.add_argument("--out-patch", type=Path, required=True, help="Output path for verified unified diff patch")
    p_code.add_argument("--provider", choices=("antigravity", "codex", "chat"), default="antigravity")
    p_code.add_argument("--model", help="Model name for code evolution")
    p_code.add_argument("--max-attempts", type=int, default=2)
    p_code.add_argument("--skip-tests", action="store_true")

    p_gate = sub.add_parser("gate", help="Check a candidate without releasing it")
    p_gate.add_argument("--candidate-store", type=Path, required=True)
    p_gate.add_argument("--methods-base", type=Path, default=METHODS_BASE)
    p_gate.add_argument("--methods-store", type=Path, default=RESOURCES_DIR / "learned_methods.json")
    p_gate.add_argument("--baseline-score", type=Path, help="Optional baseline score JSON")
    p_gate.add_argument("--candidate-score", type=Path, help="Optional candidate score JSON")
    p_gate.add_argument("--baseline-suite", type=Path, help="Optional baseline benchmark suite scorecard JSON")
    p_gate.add_argument("--candidate-suite", type=Path, help="Optional candidate benchmark suite scorecard JSON")
    p_gate.add_argument("--worktree-patch", type=Path, help="Strategy or prompt patch validated in a temporary copy")
    p_gate.add_argument("--mock-gate", type=Path, help="Optional rsi-mock v8.5+ gate.json that must mine clean")
    p_gate.add_argument("--mock-hardening-root", type=Path, help="Optional path to rsi-mock/mock-hardening")
    p_gate.add_argument("--skip-tests", action="store_true", help="Skip unittest discovery")
    p_gate.add_argument("--promote", action="store_true", help="Requires an independent release review via outer_loop. Direct promotion is rejected.")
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
    p_auto_llm.add_argument("--methods-base", type=Path, default=METHODS_BASE)
    p_auto_llm.add_argument("--methods-store", type=Path, default=RESOURCES_DIR / "learned_methods.json")
    p_auto_llm.add_argument("--log", type=Path, default=RESOURCES_DIR / "iteration_log.jsonl")
    p_auto_llm.add_argument("--skip-tests", action="store_true")
    p_auto_llm.add_argument("--promote", action="store_true")

    p_auto = sub.add_parser("auto", help="Score and stage a candidate for independent review")
    p_auto.add_argument("--report", type=Path, required=True)
    p_auto.add_argument("--manifest", type=Path, required=True)
    p_auto.add_argument("--target", help="Optional target filter in manifest.tsv")
    p_auto.add_argument("--mock-gate", type=Path, help="Optional rsi-mock v8.5+ gate.json that must mine clean before promotion")
    p_auto.add_argument("--mock-hardening-root", type=Path, help="Optional path to rsi-mock/mock-hardening")
    p_auto.add_argument("--provider", choices=("antigravity", "codex", "chat"), default="antigravity")
    p_auto.add_argument("--model", help="Model name for distillation")
    p_auto.add_argument("--methods-base", type=Path, default=METHODS_BASE)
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
            framework_mode=args.framework,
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
        if args.promote and not res.get("promoted"):
            return 1
        return 0 if not res.get("reasons") and (res.get("gate") is None or res["gate"].get("passed")) else 1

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
        from tempfile import mkdtemp
        args.methods_store.parent.mkdir(parents=True, exist_ok=True)
        cand_path = Path(mkdtemp(prefix="candidate-", dir=args.methods_store.parent)) / "learned_methods.json"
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
        print(json.dumps({"score": sc, "evolve": evo, "promoted": False,
                          "staged_candidate": str(cand_path)}, ensure_ascii=False, indent=2))
        return 0

    rows = read_history(args.log)
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
