#!/usr/bin/env python3
"""Three-pool rolling PR benchmark miner, runner, and strict ground-truth grader.

Pools:
  1. regression_pool:    Small stable set of classic cross-mechanism PRs (anti-regression floor).
  2. rolling_blind_pool: Freshly mined (bug_pr -> targeted_fix_pr) + clean negative PRs from GitHub,
                         enforcing strict causality:
                           - orig_pr.merged == True
                           - fix_pr.created_at > orig_pr.created_at and fix_pr.merged_at > orig_pr.merged_at
                           - overlapping changed production files (or explicit Revert)
  3. live_mock_pool:     Real-world reports + rsi-mock manifest.tsv verdicts.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from rsi_orchestrator.paths_util import ANALYSIS_MAIN
from rsi_orchestrator.paths_util import PROJECT_DIR, REPO_ROOT, RESOURCES_DIR

from rsi_analysis.inputs.pr_input import effective_issues
from rsi_analysis.inputs.pr_sharding import is_production_path, split_production_paths

HERE = PROJECT_DIR
_REF_RE = re.compile(
    r"(?:introduced|caused|regression|follow[- ]?up|fixes|fix|from|after|revert)[^#\n]{0,45}#(\d+)",
    re.I,
)
_REVERT_TITLE_RE = re.compile(r'revert\s+["\'].*?#(\d+)["\']|revert.*#(\d+)', re.I)


def _github_json(url: str, timeout: int = 20) -> dict | list:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "rsi-analysis-benchmark-miner",
    }
    token = os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _pr_files(repo_slug: str, number: int) -> list[str]:
    data = _github_json(f"https://api.github.com/repos/{repo_slug}/pulls/{number}/files?per_page=100")
    return [item["filename"] for item in data if isinstance(item, dict) and item.get("filename")]


def verify_causal_pair(orig_pr: dict, fix_pr: dict, orig_files: list[str], fix_files: list[str]) -> dict:
    """Enforce strict temporal causality and production-file overlap between orig_pr and fix_pr."""
    reasons: list[str] = []
    if not orig_pr.get("merged"):
        reasons.append("orig_pr_not_merged")
    orig_created = str(orig_pr.get("created_at") or "")
    fix_created = str(fix_pr.get("created_at") or "")
    orig_merged = str(orig_pr.get("merged_at") or "")
    fix_merged = str(fix_pr.get("merged_at") or "")

    if not orig_created or not fix_created or fix_created <= orig_created:
        reasons.append("temporal_order_violated_created_at")
    if orig_merged and fix_merged and fix_merged <= orig_merged:
        reasons.append("temporal_order_violated_merged_at")

    orig_prod, _ = split_production_paths(orig_files)
    fix_prod, _ = split_production_paths(fix_files)
    overlap = sorted(set(orig_prod) & set(fix_prod))
    is_revert = bool(_REVERT_TITLE_RE.search(str(fix_pr.get("title") or "")))
    if not overlap and not is_revert:
        reasons.append("no_production_file_overlap")

    return {
        "valid": len(reasons) == 0,
        "reasons": reasons,
        "is_revert": is_revert,
        "overlap_files": overlap if overlap else orig_prod,
    }


def mine_rolling_pr_pool(
    repo_slug: str,
    *,
    positive_limit: int = 4,
    negative_limit: int = 2,
    exclude_numbers: set[int] | None = None,
) -> list[dict]:
    """Mine fresh causally-verified (orig_pr -> fix_pr) positive cases and clean negative controls."""
    excluded = set(exclude_numbers or ())
    q = urllib.parse.quote(f"repo:{repo_slug} is:pr is:merged Bugfix")
    search = _github_json(f"https://api.github.com/search/issues?q={q}&sort=updated&order=desc&per_page=40")
    items = search.get("items") or [] if isinstance(search, dict) else []

    positives: list[dict] = []
    negatives: list[dict] = []
    referenced_origs: set[int] = set()

    for item in items:
        fix_num = int(item["number"])
        title = str(item.get("title") or "")
        body = str(item.get("body") or "")
        cand_nums = [int(n) for n in _REF_RE.findall(body)]
        rev_m = _REVERT_TITLE_RE.search(title)
        if rev_m:
            rev_num = int(rev_m.group(1) or rev_m.group(2))
            cand_nums.insert(0, rev_num)

        for orig_num in dict.fromkeys(cand_nums):
            referenced_origs.add(orig_num)
            if len(positives) >= positive_limit:
                continue
            if orig_num == fix_num or orig_num in excluded:
                continue
            try:
                orig_pr = _github_json(f"https://api.github.com/repos/{repo_slug}/pulls/{orig_num}")
                fix_pr = _github_json(f"https://api.github.com/repos/{repo_slug}/pulls/{fix_num}")
                orig_files = _pr_files(repo_slug, orig_num)
                fix_files = _pr_files(repo_slug, fix_num)
            except Exception:
                continue
            check = verify_causal_pair(orig_pr, fix_pr, orig_files, fix_files)
            if not check["valid"]:
                continue
            excluded.add(orig_num)
            positives.append({
                "id": f"{repo_slug.split('/')[-1]}-pr-{orig_num}",
                "kind": "pr_positive",
                "target_url": f"https://github.com/{repo_slug}/pull/{orig_num}",
                "expected_decision": "REQUEST_CHANGES",
                "ground_truth": {
                    "fix_pr_number": fix_num,
                    "fix_pr_url": f"https://github.com/{repo_slug}/pull/{fix_num}",
                    "fix_pr_title": title,
                    "is_revert": check["is_revert"],
                    "overlap_files": check["overlap_files"],
                },
            })
            break

    # Sample clean merged bugfix PRs not referenced as bug-introducing by any later PR
    for item in items:
        if len(negatives) >= negative_limit:
            break
        num = int(item["number"])
        if num in excluded or num in referenced_origs:
            continue
        title = str(item.get("title") or "")
        if _REVERT_TITLE_RE.search(title):
            continue
        try:
            files = _pr_files(repo_slug, num)
        except Exception:
            continue
        prod, _ = split_production_paths(files)
        if not (1 <= len(prod) <= 8):
            continue
        excluded.add(num)
        negatives.append({
            "id": f"{repo_slug.split('/')[-1]}-pr-{num}-clean",
            "kind": "pr_negative",
            "target_url": f"https://github.com/{repo_slug}/pull/{num}",
            "expected_decision": "APPROVE",
            "ground_truth": {"prod_files": prod},
        })

    return positives + negatives


def _issue_evidence_refs(issue: dict) -> list[dict]:
    refs: list[dict] = []
    for ref in issue.get("evidence") or []:
        if isinstance(ref, dict) and ref.get("path"):
            refs.append(ref)
    cc = issue.get("call_chain") or {}
    for edge in (cc.get("edges") or {}).values():
        ev = (edge or {}).get("evidence") or {}
        if isinstance(ev, dict) and ev.get("path"):
            refs.append(ev)
    return refs


def _issue_touched_paths(issue: dict) -> set[str]:
    return {str(ref["path"]) for ref in _issue_evidence_refs(issue)}


def _issue_matches_defect(issue: dict, defect: dict, *, line_pad: int = 15) -> bool:
    """Return True if a supported PR-attributed issue matches a ground-truth defect (file + optional lines/symbols)."""
    refs = [ref for ref in _issue_evidence_refs(issue) if ref.get("repo", "target") == "target"]
    d_files = set(defect.get("files") or [])
    if d_files:
        matching_refs = [r for r in refs if str(r.get("path")) in d_files]
        if not matching_refs:
            return False
    else:
        matching_refs = refs

    d_lines = defect.get("lines")
    if isinstance(d_lines, (list, tuple)) and len(d_lines) == 2 and all(isinstance(x, int) for x in d_lines):
        lo, hi = min(d_lines[0], d_lines[1]) - line_pad, max(d_lines[0], d_lines[1]) + line_pad
        if not any(
            isinstance(r.get("start"), int)
            and (r.get("end") if isinstance(r.get("end"), int) else r["start"]) >= lo
            and r["start"] <= hi
            for r in matching_refs
        ):
            return False

    d_symbols = [str(s).lower() for s in (defect.get("symbols") or []) if s]
    if d_symbols:
        haystack = " ".join([
            str(issue.get("question") or ""),
            str(issue.get("observation") or ""),
            *(str(r.get("code") or "") for r in matching_refs),
        ]).lower()
        if not any(sym in haystack for sym in d_symbols):
            return False

    return True


_FIX_PR_INDEX_CACHE: dict[str, dict[int, str]] = {}
_FIX_PR_INDEX_LOCK = threading.Lock()


def _lookup_fix_pr_sha(repo_dir: Path, fix_pr_number: int) -> str | None:
    """Resolve a subsequent fix PR number to its local git commit SHA (zero network calls)."""
    key = str(repo_dir.resolve())
    with _FIX_PR_INDEX_LOCK:
        index = _FIX_PR_INDEX_CACHE.get(key)
        if index is None:
            index = {}
            for ref in ("refs/rsi/bench-main", "HEAD"):
                try:
                    raw = _git_out(repo_dir, "log", "--first-parent", "-n3000", "--format=%H %s", ref)
                except subprocess.CalledProcessError:
                    continue
                for ln in raw.splitlines():
                    m = _PR_NUM_IN_SUBJECT_RE.search(ln.strip())
                    if m:
                        pr_n = int(m.group(1))
                        sha = ln.split(" ", 1)[0].strip()
                        index.setdefault(pr_n, sha)
                if index:
                    break
            _FIX_PR_INDEX_CACHE[key] = index
        return index.get(int(fix_pr_number))


def _resolve_fix_pr_context(case: dict) -> dict:
    """Extract Ground-Truth Fix PR title, body, and local git diff for offline mechanism judging."""
    gt = case.get("ground_truth") or {}
    fix_num = gt.get("fix_pr_number")
    ctx: dict = {
        "fix_pr_number": fix_num,
        "fix_pr_title": str(gt.get("fix_pr_title") or ""),
        "is_revert": bool(gt.get("is_revert")),
        "overlap_files": list(gt.get("overlap_files") or []),
        "fix_sha": None,
        "fix_body": "",
        "fix_diff": "",
    }
    repo_path = case.get("repo_path")
    if not repo_path or not fix_num:
        return ctx
    repo_dir = Path(repo_path)
    if not repo_dir.is_dir():
        return ctx
    fix_sha = _lookup_fix_pr_sha(repo_dir, int(fix_num))
    if not fix_sha:
        return ctx
    ctx["fix_sha"] = fix_sha
    try:
        ctx["fix_body"] = _git_out(repo_dir, "show", "-s", "--format=%B", fix_sha)[:1500]
    except subprocess.CalledProcessError:
        pass
    try:
        diff_args = ["show", "--format=", "--unified=3", fix_sha]
        if ctx["overlap_files"]:
            diff_args.extend(["--", *ctx["overlap_files"][:8]])
        diff_txt = _git_out(repo_dir, *diff_args)
        if not diff_txt.strip():
            diff_txt = _git_out(repo_dir, "show", "--format=", "--unified=2", fix_sha)
        ctx["fix_diff"] = diff_txt[:5500]
    except subprocess.CalledProcessError:
        pass
    return ctx


def _extract_json_object(raw: str) -> dict:
    text = (raw or "").strip()
    if "```" in text:
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
        if m:
            text = m.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        text = text[start : end + 1]
    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise ValueError("Judge did not return a JSON object")
    return obj


def build_llm_mechanism_judge(
    *,
    provider: str = "antigravity",
    model: str = "gemini-4-neon-medium",
    reasoning_effort: str | None = None,
    cache_path: Path | None = None,
):
    """Build a frozen, content-hashed LLM-as-a-Judge that evaluates defect mechanism alignment.

    Strictly offline (reads local git fix diff only; zero GitHub calls) and frozen outside
    CODE_EVOLUTION_ALLOWLIST to prevent reward hacking.
    """
    cache_lock = threading.Lock()
    cache: dict[str, dict] = {}
    if cache_path is not None and cache_path.is_file():
        try:
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cache.update(loaded)
        except (OSError, ValueError):
            pass

    def _save_cache() -> None:
        if cache_path is None:
            return
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(cache_path)

    sys_prompt = (
        "You are a strict, impartial software reliability benchmark judge.\n"
        "Given a Ground-Truth subsequent Fix PR (title, commit body, and actual git diff) that fixed a bug "
        "introduced by an earlier PR, and a list of candidate defect issues reported by an automated reviewer "
        "on that earlier PR, determine whether ANY reported issue identifies the SAME underlying defect "
        "mechanism / root cause as the Fix PR.\n\n"
        "STRICT JUDGING RULES:\n"
        "1. SAME_MECHANISM: At least one reported issue identifies the same root cause, broken invariant, "
        "or failure trigger that the Fix PR addresses. The proposed fix implementation MAY DIFFER "
        "(e.g., caller validation vs callee clamp vs config fallback vs revert) as long as the underlying "
        "defect mechanism is genuinely consistent. If the Fix PR is a pure Revert, return SAME_MECHANISM "
        "only if a reported issue identifies a concrete correctness/stability defect in the reverted PR's "
        "core changed logic that plausibly causes the regression.\n"
        "2. OTHER_DEFECT: The reported issue(s) describe a different, unrelated defect (even if in the same "
        "file!) that does NOT match the bug mechanism fixed by the Fix PR.\n"
        "3. NO_MATCH: None of the reported issues match the Fix PR mechanism.\n\n"
        "Return ONLY one raw JSON object:\n"
        '{"verdict": "SAME_MECHANISM"|"OTHER_DEFECT"|"NO_MATCH", "matched_issue_ids": ["I1"], '
        '"reason": "concise Chinese explanation (<=120 chars)"}'
    )

    def _judge(case: dict, pr_issues: list[dict]) -> dict:
        fix_ctx = _resolve_fix_pr_context(case)
        compact_issues = []
        for i in pr_issues[:10]:
            ev = i.get("evidence") or []
            ev_paths = [
                str(e.get("path") or e.get("read_id") or "")
                for e in ev
                if isinstance(e, dict)
            ][:4]
            compact_issues.append({
                "id": str(i.get("id") or ""),
                "source": str(i.get("probe_category") or "static"),
                "question": str(i.get("question") or "")[:300],
                "observation": str(i.get("observation") or "")[:500],
                "decision": str(i.get("decision") or "")[:500],
                "evidence_paths": ev_paths,
                "repair": i.get("repair") if isinstance(i.get("repair"), dict) else None,
            })

        cache_payload = {
            "case_id": case.get("id"),
            "fix_sha": fix_ctx.get("fix_sha"),
            "fix_pr_number": fix_ctx.get("fix_pr_number"),
            "issues": compact_issues,
        }
        cache_key = hashlib.sha256(
            json.dumps(cache_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()

        with cache_lock:
            if cache_key in cache:
                return dict(cache[cache_key])

        user_payload = {
            "original_pr_title": case.get("title") or "",
            "ground_truth_fix_pr": {
                "number": fix_ctx["fix_pr_number"],
                "title": fix_ctx["fix_pr_title"],
                "is_revert": fix_ctx["is_revert"],
                "overlap_files": fix_ctx["overlap_files"],
                "commit_body": fix_ctx["fix_body"],
                "git_diff": fix_ctx["fix_diff"],
            },
            "reported_issues": compact_issues,
        }

        if provider == "antigravity":
            from rsi_analysis.models.antigravity_model import AntigravityModel
            llm = AntigravityModel(model or "gemini-4-neon-medium", timeout=180, reasoning_effort=reasoning_effort)
        elif provider == "codex":
            from rsi_analysis.models.codex_model import CodexModel
            llm = CodexModel(model, timeout=180, reasoning_effort=reasoning_effort)
        else:
            from rsi_analysis.cli.main import ChatModel
            llm = ChatModel(
                os.getenv("RSI_MODEL_URL", ""),
                model or os.getenv("RSI_MODEL", ""),
                os.getenv("RSI_API_KEY"),
                timeout=120,
                reasoning_effort=reasoning_effort,
            )

        try:
            raw = llm.respond([
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ])
            parsed = _extract_json_object(raw)
        finally:
            if hasattr(llm, "close"):
                llm.close()

        verdict = str(parsed.get("verdict") or "NO_MATCH").strip().upper()
        if verdict not in ("SAME_MECHANISM", "OTHER_DEFECT", "NO_MATCH"):
            verdict = "NO_MATCH"
        valid_ids = {ci["id"] for ci in compact_issues if ci["id"]}
        matched_ids = [
            str(x) for x in (parsed.get("matched_issue_ids") or [])
            if str(x) in valid_ids
        ]
        result = {
            "verdict": verdict,
            "matched_issue_ids": matched_ids if verdict == "SAME_MECHANISM" else [],
            "reason": str(parsed.get("reason") or "")[:240],
            "fix_sha": fix_ctx.get("fix_sha"),
        }
        with cache_lock:
            cache[cache_key] = result
            _save_cache()
        return dict(result)

    return _judge


def grade_case_report(report: dict, case: dict, *, mechanism_judge=None) -> dict:
    """Strictly grade one blind rsi-analysis report at both PR-level and Defect-level."""
    verdict = (report.get("pr_verdict") or {}).get("decision")
    expected = case.get("expected_decision", "REQUEST_CHANGES")
    stats = report.get("analysis_stats") or {}
    pr_issues = [
        i for i in effective_issues(report)
        if i["status"] == "supported" and i.get("attribution") != "pre_existing"
    ]
    gt = case.get("ground_truth") or {}
    overlap_files = set(gt.get("overlap_files") or [])
    defects = gt.get("defects") if isinstance(gt.get("defects"), list) and gt.get("defects") else None

    defect_total = 0
    defect_hits = 0
    defect_recall = 1.0
    matched_defect_ids: list[str] = []
    missed_defect_ids: list[str] = []
    extra_real_bug = False
    judge_result: dict | None = None

    if expected == "REQUEST_CHANGES":
        is_revert = bool(gt.get("is_revert"))
        matched_ids: list[str] = []
        if mechanism_judge is not None and defects is None:
            defect_total = 1
            if verdict == "REQUEST_CHANGES" and pr_issues:
                judge_result = mechanism_judge(case, pr_issues)
                j_verdict = str(judge_result.get("verdict") or "NO_MATCH").upper()
                if j_verdict == "SAME_MECHANISM":
                    matched_ids = list(judge_result.get("matched_issue_ids") or [])
                    if not matched_ids and pr_issues and pr_issues[0].get("id"):
                        matched_ids = [str(pr_issues[0]["id"])]
                    hit = True
                    outcome = "HIT"
                elif j_verdict == "OTHER_DEFECT":
                    hit = False
                    outcome = "PARTIAL_OTHER_DEFECT"
                else:
                    hit = False
                    outcome = "MISS"
            else:
                hit = False
                outcome = "PARTIAL_OTHER_DEFECT" if verdict == "REQUEST_CHANGES" else "MISS"
            defect_hits = 1 if hit else 0
            defect_recall = 1.0 if hit else 0.0
            matched_defect_ids = ["D1"] if hit else []
            missed_defect_ids = [] if hit else ["D1"]
            false_positive = False
        elif defects is not None:
            defect_total = len(defects)
            for idx, d in enumerate(defects, start=1):
                did = str(d.get("id") or f"D{idx}")
                hits_for_d = [i["id"] for i in pr_issues if verdict == "REQUEST_CHANGES"
                              and i.get("id") and _issue_matches_defect(i, d)]
                if hits_for_d:
                    matched_defect_ids.append(did)
                    for iid in hits_for_d:
                        if iid and iid not in matched_ids:
                            matched_ids.append(iid)
                else:
                    missed_defect_ids.append(did)
            defect_hits = len(matched_defect_ids)
            defect_recall = round(defect_hits / defect_total, 4) if defect_total else 1.0
            hit = (verdict == "REQUEST_CHANGES") and (defect_hits > 0)
            false_positive = False
            if hit and defect_hits == defect_total:
                outcome = "HIT"
            elif hit:
                outcome = "PARTIAL_DEFECT_HIT"
            elif verdict == "REQUEST_CHANGES":
                outcome = "PARTIAL_OTHER_DEFECT"
            else:
                outcome = "MISS"
        else:
            defect_total = 1
            for i in pr_issues:
                if not overlap_files or is_revert or (_issue_touched_paths(i) & overlap_files):
                    matched_ids.append(i.get("id"))
            hit = (verdict == "REQUEST_CHANGES") and bool(matched_ids)
            defect_hits = 1 if hit else 0
            defect_recall = 1.0 if hit else 0.0
            matched_defect_ids = ["D1"] if hit else []
            missed_defect_ids = [] if hit else ["D1"]
            false_positive = False
            outcome = "HIT" if hit else ("PARTIAL_OTHER_DEFECT" if verdict == "REQUEST_CHANGES" else "MISS")
    else:
        # Negative control: REQUEST_CHANGES is a false positive unless verified as a real 0-day
        if verdict == "REQUEST_CHANGES" and (
            gt.get("verified_real_0day") or (pr_issues and all(
                i.get("verified_real_bug") is True and i.get("runtime_verdict") == "CONFIRMED" for i in pr_issues))
        ):
            false_positive = False
            extra_real_bug = True
            hit = True
            matched_ids = [i.get("id") for i in pr_issues if i.get("id")]
            outcome = "EXTRA_REAL_BUG"
        else:
            false_positive = verdict == "REQUEST_CHANGES" or any(
                issue.get("attribution") in ("amplified_by_pr", "introduced_by_pr") for issue in pr_issues)
            hit = not false_positive
            matched_ids = []
            outcome = "FALSE_POSITIVE" if false_positive else "TRUE_NEGATIVE"

    comparison = report.get("comparison") or {}
    requested = comparison.get("requested_commit") or comparison.get("baseline_commit")
    snapshots = report.get("snapshots") or {}
    heads = [v for v in (comparison.get("target_commit"), report.get("commit"), snapshots.get("target")) if v]
    mismatch = bool((case.get("head_sha") and any(v != case["head_sha"] for v in heads))
                    or (case.get("base_sha") and requested and requested != case["base_sha"]))
    critic = report.get("critic_summary") or {}
    reviewed_phases = sorted({row["phase"] for row in report.get("coverage") or []
                              if row.get("phase") and row.get("status") in ("checked", "reviewed")
                              and row.get("evidence")})
    review = "partial" if report.get("pending_corrections") else report.get("review_status", "complete")
    grade_out = {
        "reviewed_phases": reviewed_phases,
        "upstream_commit": snapshots.get("upstream"),
        "review_status": review,
        "critic_incomplete": bool(critic.get("error") or critic.get("unreviewed")),
        "snapshot_mismatch": mismatch,
        "pinned_review": bool(heads and requested and not mismatch and review == "complete"
                              and report.get("review_status") == "complete"),
        "case_id": case["id"],
        "kind": case.get("kind"),
        "expected_decision": expected,
        "actual_decision": verdict,
        "outcome": outcome,
        "hit": hit,
        "false_positive": false_positive,
        "extra_real_bug": extra_real_bug,
        "matched_issue_ids": matched_ids,
        "defect_total": defect_total,
        "defect_hits": defect_hits,
        "defect_recall": defect_recall,
        "matched_defect_ids": matched_defect_ids,
        "missed_defect_ids": missed_defect_ids,
        "investigation_status": report.get("investigation_status"),
        "rounds": int(report.get("model_rounds") or 0),
        "controller_errors": int(stats.get("controller_errors") or 0),
        "repair_calls": int(stats.get("current_run_repair_calls") or 0),
    }
    if judge_result is not None:
        grade_out["mechanism_judge"] = judge_result
    return grade_out


def summarize_suite_grades(grades: list[dict]) -> dict:
    """Aggregate case grades into an objective dual-layer (PR + Defect) suite scorecard for A/B gating."""
    positives = [g for g in grades if g["expected_decision"] == "REQUEST_CHANGES"]
    negatives = [g for g in grades if g["expected_decision"] == "APPROVE"]
    pos_hits = sum(1 for g in positives if g["hit"])
    defect_total = sum(int(g.get("defect_total") or 1) for g in positives)
    defect_hits = sum(int(g.get("defect_hits") if "defect_hits" in g else (1 if g["hit"] else 0)) for g in positives)
    fps = sum(1 for g in negatives if g["false_positive"])
    extra_real = sum(1 for g in negatives if g.get("extra_real_bug"))
    converged = sum(1 for g in grades if g["investigation_status"] == "converged")
    total_errors = sum(g["controller_errors"] for g in grades)
    avg_rounds = round(sum(g["rounds"] for g in grades) / len(grades), 2) if grades else 0.0
    return {
        "total_cases": len(grades),
        "positive_total": len(positives),
        "positive_hits": pos_hits,
        "recall": round(pos_hits / len(positives), 4) if positives else 1.0,
        "defect_total": defect_total,
        "defect_hits": defect_hits,
        "defect_recall": round(defect_hits / defect_total, 4) if defect_total else 1.0,
        "negative_total": len(negatives),
        "false_positives": fps,
        "extra_real_bugs": extra_real,
        "convergence_rate": round(converged / len(grades), 4) if grades else 1.0,
        "total_controller_errors": total_errors,
        "avg_rounds": avg_rounds,
        "missed_case_ids": [g["case_id"] for g in positives if not g["hit"]],
        "false_positive_case_ids": [g["case_id"] for g in negatives if g["false_positive"]],
        "cases": grades,
    }


_PR_NUM_IN_SUBJECT_RE = re.compile(r"\(#(\d+)\)\s*$")


def _git_out(repo_dir: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo_dir), *args],
        text=True,
        encoding="utf-8",
        errors="replace",
        stderr=subprocess.DEVNULL,
    )


_NON_CODE_BUG_FIX_RE = re.compile(
    r"(?:throughput\s+regression|perf(?:ormance)?\s+regression|no\s+longer\s+needed|after\s+upgrading|"
    r"ops-transformer\s+\d|supersedes\s+#\d+)",
    re.I,
)


def _extract_diff_lines(diff_text: str) -> tuple[set[str], set[str], set[str]]:
    """Return (added, deleted, context) sets of normalized non-trivial code lines from a unified diff."""
    added, deleted, context = set(), set(), set()
    for ln in diff_text.splitlines():
        if ln.startswith(("+++ ", "--- ", "@@ ", "diff --git", "index ")):
            continue
        if ln.startswith("+"):
            s = ln[1:].strip()
            if len(s) >= 10 and not s.startswith(("#", "//", "/*", "*")):
                added.add(s)
        elif ln.startswith("-"):
            s = ln[1:].strip()
            if len(s) >= 10 and not s.startswith(("#", "//", "/*", "*")):
                deleted.add(s)
        elif ln.startswith(" "):
            s = ln[1:].strip()
            if len(s) >= 10 and not s.startswith(("#", "//", "/*", "*")):
                context.add(s)
    return added, deleted, context


def _verify_git_line_attribution(
    repo_dir: Path,
    orig_sha: str,
    fix_sha: str,
    overlap_files: list[str],
) -> dict:
    """Verify via local git diff that fix_sha actually modifies code introduced by orig_sha (not a false restore)."""
    try:
        orig_diff = _git_out(repo_dir, "show", "--format=", "--unified=2", orig_sha, "--", *overlap_files[:10])
        fix_diff = _git_out(repo_dir, "show", "--format=", "--unified=3", fix_sha, "--", *overlap_files[:10])
    except subprocess.CalledProcessError:
        return {"valid": False, "reason": "git_diff_failed"}
    orig_add, _, _ = _extract_diff_lines(orig_diff)
    fix_add, fix_del, fix_ctx = _extract_diff_lines(fix_diff)
    del_overlap = len(orig_add & fix_del)
    ctx_overlap = len(orig_add & fix_ctx)
    re_added = len(orig_add & fix_add)
    # If fix_pr re-adds the exact line orig_pr already added without deleting orig_pr's lines,
    # an intermediate PR broke it and fix_pr is merely restoring orig_pr (not fixing a bug in orig_pr!).
    if del_overlap == 0 and re_added > 0:
        return {"valid": False, "reason": "false_restore_of_orig_pr", "del_overlap": 0, "re_added": re_added}
    if del_overlap == 0 and ctx_overlap < 2:
        return {"valid": False, "reason": "no_line_or_hunk_attribution", "del_overlap": 0, "ctx_overlap": ctx_overlap}
    return {"valid": True, "reason": "ok", "del_overlap": del_overlap, "ctx_overlap": ctx_overlap}


def mine_rolling_pr_pool_from_git(
    repo_dir: Path,
    *,
    repo_slug: str = "vllm-project/vllm-ascend",
    branch_ref: str = "refs/rsi/bench-main",
    positive_limit: int = 30,
    negative_limit: int = 20,
    scan_commits: int = 800,
    exclude_numbers: set[int] | None = None,
    strict_quality: bool = False,
    max_prod_files: int = 0,
) -> list[dict]:
    """Mine causally-verified (orig_pr -> fix_pr) positives and clean negatives directly from local git log (zero API calls)."""
    excluded = set(exclude_numbers or ())
    raw = _git_out(
        repo_dir,
        "log",
        "--first-parent",
        f"-n{scan_commits}",
        "--format=%H%x1f%P%x1f%ct%x1f%s%x1f%b%x1e",
        branch_ref,
    )
    commits_by_pr: dict[int, dict] = {}
    ordered_commits: list[dict] = []
    for rec in raw.split("\x1e"):
        rec = rec.strip()
        if not rec:
            continue
        parts = rec.split("\x1f")
        if len(parts) < 5:
            continue
        sha, parents_str, ts_str, subject, body = parts[:5]
        parents = parents_str.split()
        if not parents:
            continue
        m_num = _PR_NUM_IN_SUBJECT_RE.search(subject.strip())
        if not m_num:
            continue
        pr_num = int(m_num.group(1))
        entry = {
            "pr_num": pr_num,
            "sha": sha,
            "base_sha": parents[0],
            "ts": int(ts_str),
            "subject": subject.strip(),
            "body": body.strip(),
        }
        commits_by_pr[pr_num] = entry
        ordered_commits.append(entry)

    files_cache: dict[str, list[str]] = {}

    def _prod_files(sha: str) -> list[str]:
        if sha not in files_cache:
            out = _git_out(repo_dir, "diff-tree", "--no-commit-id", "--name-only", "-r", sha)
            prod, _ = split_production_paths([ln.strip() for ln in out.splitlines() if ln.strip()])
            files_cache[sha] = prod
        return files_cache[sha]

    positives: list[dict] = []
    negatives: list[dict] = []
    referenced_origs: set[int] = set()
    repo_short = repo_slug.split("/")[-1]

    for fix in ordered_commits:
        subj = fix["subject"]
        body = fix["body"]
        is_revert = bool(_REVERT_TITLE_RE.search(subj))
        is_fix = is_revert or bool(re.search(r"\b(?:bugfix|fix|fixes)\b", subj, re.I))
        if not is_fix:
            continue
        cand_nums = [int(n) for n in _REF_RE.findall(body)]
        rev_m = _REVERT_TITLE_RE.search(subj)
        if rev_m:
            cand_nums.insert(0, int(rev_m.group(1) or rev_m.group(2)))
        for orig_num in dict.fromkeys(cand_nums):
            referenced_origs.add(orig_num)
            if len(positives) >= positive_limit:
                continue
            if orig_num == fix["pr_num"] or orig_num in excluded or orig_num not in commits_by_pr:
                continue
            orig = commits_by_pr[orig_num]
            # Strict temporal & PR-ordering causality: fix must be newer and opened after orig
            if fix["ts"] <= orig["ts"] or fix["pr_num"] <= orig_num:
                continue
            orig_prod = _prod_files(orig["sha"])
            fix_prod = _prod_files(fix["sha"])
            if not orig_prod:
                continue
            # Skip pure tooling/CI harness PRs (e.g., all production paths under tools/)
            if all(p.startswith("tools/") for p in orig_prod):
                continue
            if max_prod_files > 0 and len(orig_prod) > max_prod_files:
                continue
            overlap = sorted(set(orig_prod) & set(fix_prod))
            if not overlap and not is_revert:
                continue
            if strict_quality:
                orig_subj_low = orig["subject"].lower()
                if "revert" in orig_subj_low or "main2main" in orig_subj_low:
                    continue
                if _NON_CODE_BUG_FIX_RE.search(subj + "\n" + body):
                    continue
                if not is_revert:
                    attr = _verify_git_line_attribution(repo_dir, orig["sha"], fix["sha"], overlap)
                    if not attr["valid"]:
                        continue
            excluded.add(orig_num)
            positives.append({
                "id": f"{repo_short}-pr-{orig_num}",
                "kind": "pr_positive",
                "repo_path": str(repo_dir),
                "base_sha": orig["base_sha"],
                "head_sha": orig["sha"],
                "target_url": f"https://github.com/{repo_slug}/pull/{orig_num}",
                "title": orig["subject"],
                "expected_decision": "REQUEST_CHANGES",
                "ground_truth": {
                    "fix_pr_number": fix["pr_num"],
                    "fix_pr_url": f"https://github.com/{repo_slug}/pull/{fix['pr_num']}",
                    "fix_pr_title": subj,
                    "is_revert": is_revert,
                    "overlap_files": overlap if overlap else orig_prod,
                },
            })
            break

    # Sample clean negative controls (not referenced as bug-introducing by any later PR)
    for item in ordered_commits:
        if len(negatives) >= negative_limit:
            break
        num = item["pr_num"]
        if num in excluded or num in referenced_origs:
            continue
        if _REVERT_TITLE_RE.search(item["subject"]):
            continue
        prod = _prod_files(item["sha"])
        if not (1 <= len(prod) <= 8):
            continue
        excluded.add(num)
        negatives.append({
            "id": f"{repo_short}-pr-{num}-clean",
            "kind": "pr_negative",
            "repo_path": str(repo_dir),
            "base_sha": item["base_sha"],
            "head_sha": item["sha"],
            "target_url": f"https://github.com/{repo_slug}/pull/{num}",
            "title": item["subject"],
            "expected_decision": "APPROVE",
            "ground_truth": {"prod_files": prod},
        })

    return positives + negatives


def _is_invalid_transport_report(report: dict) -> bool:
    """Return True when a report failed due to model service / 100% transport errors and must not be cached."""
    if not isinstance(report, dict):
        return True
    if report.get("interruption_reason") == "model_service_error":
        return True
    for probe in report.get("active_mock_probes") or []:
        if isinstance(probe, dict) and "User location is not supported" in str(probe.get("detail") or ""):
            return True
    stats = report.get("analysis_stats") or {}
    calls = int(stats.get("current_run_model_calls") or 0)
    transport_errs = int(stats.get("transport_errors") or 0)
    return calls > 0 and transport_errs >= calls


def _strip_mock_verification_fields(report: dict) -> dict:
    """Return a clean pure-static copy of a verified report by stripping prior mock-probe artifacts."""
    cleaned = copy.deepcopy(report)
    cleaned.pop("active_mock_probes", None)
    removed_ids: set[str] = set()
    kept_issues: list[dict] = []
    for issue in cleaned.get("issues") or []:
        if not isinstance(issue, dict):
            continue
        iid = str(issue.get("id") or "")
        if issue.get("probe_category") or (iid.startswith("M") and issue.get("runtime_verdict") == "CONFIRMED"):
            if iid:
                removed_ids.add(iid)
            continue
        for k in ("runtime_verdict", "verified_real_bug", "repro_case_id", "repro_note", "repro_gate_path"):
            issue.pop(k, None)
        kept_issues.append(issue)
    cleaned["issues"] = kept_issues

    verdict = cleaned.get("pr_verdict")
    if isinstance(verdict, dict) and removed_ids:
        blocking = [x for x in (verdict.get("blocking_issue_ids") or []) if x not in removed_ids]
        verdict["blocking_issue_ids"] = blocking
        if not blocking and verdict.get("decision") == "REQUEST_CHANGES":
            verdict["decision"] = "APPROVE"
            verdict["summary"] = "Reverted to pure-static baseline prior to fresh mock verification."
    return cleaned


def run_suite_batch(
    suite_path: Path,
    *,
    out_dir: Path,
    provider: str = "antigravity",
    model: str = "gemini-4-neon-medium",
    reasoning_effort: str | None = None,
    workers: int = 4,
    max_turns: int = 0,
    methods_store: Path | None = None,
    verify_mock: bool = False,
    active_mock_probe: bool = False,
    remote_mock: str | None = None,
    remote_workspace_host: str = "/root/gq_workspace",
    remote_workspace_container: str = "/workspace",
    reuse_static_from: Path | None = None,
    max_case_retries: int = 2,
    llm_judge: bool = False,
    upstream: Path | None = None,
    analysis_main: Path = ANALYSIS_MAIN,
) -> dict:
    """Run all cases in a benchmark suite in parallel (resumable), grading and diagnosing incrementally."""
    from rsi_orchestrator.evolution.self_iterate import diagnose_runs

    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    cases = [
        *suite.get("regression_pool", []),
        *suite.get("rolling_blind_pool", []),
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    state = {
        "started_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "total": len(cases),
        "completed": 0,
        "failed": 0,
        "skipped_cached": 0,
        "errors": [],
    }

    judge_fn = (
        build_llm_mechanism_judge(
            provider=provider,
            model=model,
            reasoning_effort=reasoning_effort,
            cache_path=out_dir / "mechanism_judge_cache.json",
        )
        if llm_judge
        else None
    )

    direct_grades = {}

    def _flush_progress():
        grades = []
        rep_paths = []
        for c in cases:
            if "operation" in c:
                if c["id"] in direct_grades:
                    grades.append(direct_grades[c["id"]])
                continue
            rp = out_dir / f"{c['id']}_report.json"
            if rp.is_file():
                try:
                    rep = json.loads(rp.read_text(encoding="utf-8"))
                    grades.append(grade_case_report(rep, c, mechanism_judge=judge_fn))
                    rep_paths.append(rp)
                except (OSError, ValueError):
                    continue
        scorecard = summarize_suite_grades(grades)
        diag = diagnose_runs(rep_paths, suite_scorecard=scorecard)
        (out_dir / "suite_scorecard.json").write_text(json.dumps(scorecard, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (out_dir / "diagnosis.json").write_text(json.dumps(diag, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (out_dir / "progress.json").write_text(
            json.dumps({**state, "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                        "recall": scorecard["recall"], "false_positives": scorecard["false_positives"],
                        "total_controller_errors": scorecard["total_controller_errors"]},
                       ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return scorecard, diag

    def _run_one(case: dict):
        cid = case["id"]
        if "operation" in case:
            from .strategy_cases import evaluate
            grade = evaluate(case, analysis_main.parent.parent)
            with lock:
                direct_grades[cid] = grade
                state["completed"] += 1
                _flush_progress()
            return
        rep_path = out_dir / f"{cid}_report.json"
        ckpt_path = out_dir / f"{cid}.ckpt.json"
        if rep_path.is_file() and rep_path.stat().st_size > 100:
            try:
                cached = json.loads(rep_path.read_text(encoding="utf-8"))
                if not _is_invalid_transport_report(cached):
                    with lock:
                        state["completed"] += 1
                        state["skipped_cached"] += 1
                    return
                rep_path.unlink()
            except ValueError:
                pass

        reused_static = False
        if reuse_static_from is not None:
            src_rep = Path(reuse_static_from) / f"{cid}_report.json"
            if src_rep.is_file() and src_rep.stat().st_size > 100:
                try:
                    base_data = json.loads(src_rep.read_text(encoding="utf-8"))
                    if not _is_invalid_transport_report(base_data):
                        pure_static = _strip_mock_verification_fields(base_data)
                        rep_path.write_text(json.dumps(pure_static, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                        reused_static = True
                except (OSError, ValueError):
                    reused_static = False

        mock_verified_path: Path | None = None
        invalid_transport_msg: str | None = None
        proc_returncode = 0
        proc_stderr = ""

        if not reused_static:
            if case.get("repo_path") and case.get("base_sha") and case.get("head_sha"):
                base_cmd = [
                    sys.executable, str(analysis_main),
                    case["repo_path"],
                    "--ref", case["head_sha"],
                    "--base", case["base_sha"],
                ]
            else:
                base_cmd = [sys.executable, str(analysis_main), case["target_url"]]

            base_cmd.extend([
                "--community", "off",
                "--provider", provider,
                "--model", model,
                "--checkpoint", str(ckpt_path),
            ])
            if reasoning_effort:
                base_cmd.extend(["--reasoning-effort", reasoning_effort])
            if max_turns and max_turns > 0:
                base_cmd.extend(["--max-turns", str(max_turns)])
            if methods_store is not None:
                base_cmd.extend(["--methods-store", str(methods_store)])
            if upstream is not None:
                base_cmd.extend(["--upstream", str(upstream)])

            # Scale subprocess timeout for large sharded PRs (>6 production files) so completed shards aren't killed prematurely
            gt_files = (case.get("ground_truth") or {}).get("prod_files") or (case.get("ground_truth") or {}).get("overlap_files") or []
            case_timeout = 3600 if len(gt_files) > 6 or case.get("kind") == "pr_positive" else 1800

            total_attempts = max(1, int(max_case_retries) + 1)
            for attempt in range(1, total_attempts + 1):
                cmd = list(base_cmd)
                if ckpt_path.exists():
                    cmd.append("--resume")
                proc = subprocess.run(
                    cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=case_timeout
                )
                proc_returncode = proc.returncode
                proc_stderr = proc.stderr or ""
                invalid_transport_msg = None
                if proc.returncode == 0 and proc.stdout.strip().startswith("{"):
                    try:
                        rep_data = json.loads(proc.stdout)
                    except ValueError:
                        rep_data = None
                    if rep_data is not None and _is_invalid_transport_report(rep_data):
                        merr = rep_data.get("model_error") or {}
                        invalid_transport_msg = (
                            f"Aborted due to model_service_error/transport failure: "
                            f"status={merr.get('http_status')} reason={rep_data.get('interruption_reason')} "
                            f"msg={str(merr.get('message') or '')[:200]}"
                        )
                    elif rep_data is not None:
                        rep_path.write_text(proc.stdout, encoding="utf-8")
                        break
                if attempt < total_attempts:
                    time.sleep(min(20, 5 * attempt))

        if proc_returncode == 0 and invalid_transport_msg is None and rep_path.is_file():
            if (verify_mock or remote_mock) and case.get("repo_path"):
                try:
                    from rsi_orchestrator.verification.auto_repro import verify_report
                    repro_res = verify_report(
                        register_probes=False,
                        report_path=rep_path,
                        target_repo=Path(case["repo_path"]),
                        out_dir=out_dir / "repro" / cid,
                        target_name=cid,
                        executor="auto",
                        remote_mock=remote_mock,
                        remote_workspace_host=remote_workspace_host,
                        remote_workspace_container=remote_workspace_container,
                        provider=provider,
                        model_name=model,
                        reasoning_effort=reasoning_effort,
                        active_mock_probe=active_mock_probe,
                        base_sha=case.get("base_sha"),
                        head_sha=case.get("head_sha"),
                    )
                    vpath = Path(repro_res["verified_report"])
                    if vpath.is_file():
                        vtext = vpath.read_text(encoding="utf-8")
                        if "User location is not supported" in vtext:
                            invalid_transport_msg = "Aborted due to model_service_error during mock verification: User location is not supported"
                            rep_path.unlink(missing_ok=True)
                        else:
                            rep_path.write_text(vtext, encoding="utf-8")
                            mock_verified_path = vpath
                except Exception as exc:  # noqa: BLE001 - dynamic mock verification must never crash batch
                    with lock:
                        state["errors"].append({"case_id": cid, "mock_repro_warning": str(exc)[-300:]})
        with lock:
            if proc_returncode == 0 and invalid_transport_msg is None and rep_path.is_file():
                state["completed"] += 1
            else:
                state["failed"] += 1
                state["errors"].append({
                    "case_id": cid,
                    "returncode": proc_returncode,
                    "stderr_tail": invalid_transport_msg or proc_stderr[-300:],
                })
            _flush_progress()

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_run_one, c) for c in cases]
        for fut in as_completed(futs):
            try:
                fut.result()
            except Exception as exc:
                with lock:
                    state["failed"] += 1
                    state["errors"].append({"error": str(exc)})
                    _flush_progress()

    scorecard, diag = _flush_progress()
    return {"progress": state, "scorecard": scorecard, "diagnosis": diag}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rolling 3-pool PR benchmark miner and strict grader")
    sub = parser.add_subparsers(dest="command", required=True)

    p_mine = sub.add_parser("mine", help="Mine a fresh causally-verified rolling PR blind pool from GitHub API")
    p_mine.add_argument("--repo", default="vllm-project/vllm-ascend", help="GitHub owner/repo")
    p_mine.add_argument("--positives", type=int, default=4)
    p_mine.add_argument("--negatives", type=int, default=2)
    p_mine.add_argument("--output", type=Path, required=True)

    p_mgit = sub.add_parser("mine-git", help="Mine a large rolling PR pool directly from local git log (zero API calls)")
    p_mgit.add_argument("--repo-dir", type=Path, required=True)
    p_mgit.add_argument("--repo-slug", default="vllm-project/vllm-ascend")
    p_mgit.add_argument("--branch-ref", default="refs/rsi/bench-main")
    p_mgit.add_argument("--positives", type=int, default=30)
    p_mgit.add_argument("--negatives", type=int, default=20)
    p_mgit.add_argument("--scan-commits", type=int, default=800)
    p_mgit.add_argument("--strict-quality", action="store_true", help="Enforce git line-attribution check (reject false restores/rebases, perf-only reverts, and non-code regressions)")
    p_mgit.add_argument("--max-prod-files", type=int, default=0, help="Optional cap on changed production files per PR (0 = unlimited)")
    p_mgit.add_argument("--output", type=Path, required=True)

    p_run = sub.add_parser("run", help="Run a benchmark suite in parallel (resumable) with live grading & diagnosis")
    p_run.add_argument("--suite", type=Path, required=True)
    p_run.add_argument("--out-dir", type=Path, required=True)
    p_run.add_argument("--provider", choices=("antigravity", "codex", "chat"), default="antigravity")
    p_run.add_argument("--model", default="gemini-4-neon-medium")
    p_run.add_argument("--reasoning-effort", choices=("low", "medium", "high", "xhigh", "max", "ultra"), default=None)
    p_run.add_argument("--workers", type=int, default=4)
    p_run.add_argument("--max-turns", type=int, default=0, help="Optional per-PR turn cap (default: 0, disabled for self-convergence)")
    p_run.add_argument("--methods-store", type=Path, help="Optional isolated learned_methods.json for A/B candidate runs")
    p_run.add_argument("--verify-mock", action="store_true", help="Run auto_repro dynamic verification after each PR report")
    p_run.add_argument("--active-mock-probe", action="store_true", help="Enable Mock-First active probing on high-risk PR diffs even when static review emitted APPROVE")
    p_run.add_argument("--remote-mock", help="Remote SSH[:container] for rsi-mock execution (e.g. server182:gq-vllm-backup)")
    p_run.add_argument("--remote-workspace-host", default="/root/gq_workspace")
    p_run.add_argument("--remote-workspace-container", default="/workspace")
    p_run.add_argument("--reuse-static-from", type=Path, help="Optional baseline runs dir to reuse pure-static reports when only mock/probe code changed")
    p_run.add_argument("--max-case-retries", type=int, default=2, help="Max retries per PR on transient transport/service errors")
    p_run.add_argument("--llm-judge", action="store_true", help="Enable frozen offline LLM mechanism-consistency judge against local git Fix PR diff")
    p_run.add_argument("--upstream", type=Path, help="Optional local upstream repository (e.g. vllm) for joint_runtime base-class verification")

    p_grade = sub.add_parser("grade", help="Grade existing blind report JSONs against a benchmark suite JSON")
    p_grade.add_argument("--suite", type=Path, required=True)
    p_grade.add_argument("--reports-dir", type=Path, required=True, help="Directory containing <case_id>_report.json")
    p_grade.add_argument("--output", type=Path)
    p_grade.add_argument("--llm-judge", action="store_true", help="Enable frozen offline LLM mechanism-consistency judge")
    p_grade.add_argument("--provider", choices=("antigravity", "codex", "chat"), default="antigravity")
    p_grade.add_argument("--model", default="gemini-4-neon-medium")
    p_grade.add_argument("--judge-cache", type=Path, help="Optional path for mechanism judge cache JSON")
    p_grade.add_argument("--workers", type=int, default=4, help="Parallel workers when --llm-judge is enabled")

    args = parser.parse_args(argv)
    if args.command == "mine":
        cases = mine_rolling_pr_pool(args.repo, positive_limit=args.positives, negative_limit=args.negatives)
        payload = {"repo": args.repo, "rolling_blind_pool": cases}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"mined": len(cases), "output": str(args.output)}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "mine-git":
        cases = mine_rolling_pr_pool_from_git(
            args.repo_dir,
            repo_slug=args.repo_slug,
            branch_ref=args.branch_ref,
            positive_limit=args.positives,
            negative_limit=args.negatives,
            scan_commits=args.scan_commits,
            strict_quality=args.strict_quality,
            max_prod_files=args.max_prod_files,
        )
        pos_cnt = sum(1 for c in cases if c["kind"] == "pr_positive")
        neg_cnt = sum(1 for c in cases if c["kind"] == "pr_negative")
        payload = {"repo": args.repo_slug, "rolling_blind_pool": cases}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"mined": len(cases), "positives": pos_cnt, "negatives": neg_cnt, "output": str(args.output)},
                         ensure_ascii=False, indent=2))
        return 0

    if args.command == "run":
        res = run_suite_batch(
            args.suite,
            out_dir=args.out_dir,
            provider=args.provider,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
            workers=args.workers,
            max_turns=args.max_turns,
            methods_store=args.methods_store,
            verify_mock=args.verify_mock,
            active_mock_probe=args.active_mock_probe,
            remote_mock=args.remote_mock,
            remote_workspace_host=args.remote_workspace_host,
            remote_workspace_container=args.remote_workspace_container,
            reuse_static_from=args.reuse_static_from,
            max_case_retries=args.max_case_retries,
            llm_judge=args.llm_judge,
            upstream=args.upstream,
        )
        print(json.dumps({"progress": res["progress"], "recall": res["scorecard"]["recall"],
                          "false_positives": res["scorecard"]["false_positives"],
                          "total_controller_errors": res["scorecard"]["total_controller_errors"]},
                         ensure_ascii=False, indent=2))
        return 0

    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    all_cases = [
        *suite.get("regression_pool", []),
        *suite.get("rolling_blind_pool", []),
    ]
    judge_fn = (
        build_llm_mechanism_judge(
            provider=args.provider,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
            cache_path=args.judge_cache or (args.reports_dir / "mechanism_judge_cache.json"),
        )
        if args.llm_judge
        else None
    )
    present_pairs = []
    for case in all_cases:
        rep_path = args.reports_dir / f"{case['id']}_report.json"
        if rep_path.is_file():
            present_pairs.append((case, json.loads(rep_path.read_text(encoding="utf-8"))))

    if judge_fn is not None and args.workers > 1 and len(present_pairs) > 1:
        grades_by_id: dict[str, dict] = {}
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = {
                pool.submit(grade_case_report, rep, case, mechanism_judge=judge_fn): case["id"]
                for case, rep in present_pairs
            }
            for fut in as_completed(futs):
                cid = futs[fut]
                grades_by_id[cid] = fut.result()
        grades = [grades_by_id[case["id"]] for case, _ in present_pairs]
    else:
        grades = [grade_case_report(rep, case, mechanism_judge=judge_fn) for case, rep in present_pairs]
    summary = summarize_suite_grades(grades)
    out_text = json.dumps(summary, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(out_text + "\n", encoding="utf-8")
    print(out_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
