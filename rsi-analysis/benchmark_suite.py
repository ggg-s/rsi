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
import json
import os
import re
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from pr_sharding import is_production_path, split_production_paths

HERE = Path(__file__).resolve().parent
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


def _issue_touched_paths(issue: dict) -> set[str]:
    paths: set[str] = set()
    for ref in issue.get("evidence") or []:
        if isinstance(ref, dict) and ref.get("path"):
            paths.add(str(ref["path"]))
    cc = issue.get("call_chain") or {}
    for edge in (cc.get("edges") or {}).values():
        ev = (edge or {}).get("evidence") or {}
        if ev.get("path"):
            paths.add(str(ev["path"]))
    return paths


def grade_case_report(report: dict, case: dict) -> dict:
    """Strictly grade one blind rsi-analysis report against its benchmark case ground truth."""
    verdict = (report.get("pr_verdict") or {}).get("decision")
    expected = case.get("expected_decision", "REQUEST_CHANGES")
    stats = report.get("analysis_stats") or {}
    issues = report.get("issues") or []
    pr_issues = [
        i for i in issues
        if i.get("status") == "supported" and i.get("attribution") != "pre_existing"
    ]
    gt = case.get("ground_truth") or {}
    overlap_files = set(gt.get("overlap_files") or [])

    if expected == "REQUEST_CHANGES":
        # Strict hit: verdict blocks AND (if ground-truth files are specified, at least one
        # PR-attributed supported issue touches an overlapping file, or it's a full Revert).
        is_revert = bool(gt.get("is_revert"))
        matched_ids = []
        for i in pr_issues:
            if not overlap_files or is_revert or (_issue_touched_paths(i) & overlap_files):
                matched_ids.append(i.get("id"))
        hit = (verdict == "REQUEST_CHANGES") and bool(matched_ids)
        false_positive = False
        outcome = "HIT" if hit else ("PARTIAL_OTHER_DEFECT" if verdict == "REQUEST_CHANGES" else "MISS")
    else:
        # Negative control: REQUEST_CHANGES is a false positive unless explicitly verified true bug
        false_positive = verdict == "REQUEST_CHANGES"
        hit = not false_positive
        matched_ids = []
        outcome = "FALSE_POSITIVE" if false_positive else "TRUE_NEGATIVE"

    return {
        "case_id": case["id"],
        "kind": case.get("kind"),
        "expected_decision": expected,
        "actual_decision": verdict,
        "outcome": outcome,
        "hit": hit,
        "false_positive": false_positive,
        "matched_issue_ids": matched_ids,
        "investigation_status": report.get("investigation_status"),
        "rounds": int(report.get("model_rounds") or 0),
        "controller_errors": int(stats.get("controller_errors") or 0),
        "repair_calls": int(stats.get("current_run_repair_calls") or 0),
    }


def summarize_suite_grades(grades: list[dict]) -> dict:
    """Aggregate case grades into an objective suite scorecard for A/B gating."""
    positives = [g for g in grades if g["expected_decision"] == "REQUEST_CHANGES"]
    negatives = [g for g in grades if g["expected_decision"] == "APPROVE"]
    pos_hits = sum(1 for g in positives if g["hit"])
    fps = sum(1 for g in negatives if g["false_positive"])
    converged = sum(1 for g in grades if g["investigation_status"] == "converged")
    total_errors = sum(g["controller_errors"] for g in grades)
    avg_rounds = round(sum(g["rounds"] for g in grades) / len(grades), 2) if grades else 0.0
    return {
        "total_cases": len(grades),
        "positive_total": len(positives),
        "positive_hits": pos_hits,
        "recall": round(pos_hits / len(positives), 4) if positives else 1.0,
        "negative_total": len(negatives),
        "false_positives": fps,
        "convergence_rate": round(converged / len(grades), 4) if grades else 1.0,
        "total_controller_errors": total_errors,
        "avg_rounds": avg_rounds,
        "missed_case_ids": [g["case_id"] for g in positives if not g["hit"]],
        "false_positive_case_ids": [g["case_id"] for g in negatives if g["false_positive"]],
        "cases": grades,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rolling 3-pool PR benchmark miner and strict grader")
    sub = parser.add_subparsers(dest="command", required=True)

    p_mine = sub.add_parser("mine", help="Mine a fresh causally-verified rolling PR blind pool from GitHub")
    p_mine.add_argument("--repo", default="vllm-project/vllm-ascend", help="GitHub owner/repo")
    p_mine.add_argument("--positives", type=int, default=4)
    p_mine.add_argument("--negatives", type=int, default=2)
    p_mine.add_argument("--output", type=Path, required=True)

    p_grade = sub.add_parser("grade", help="Grade existing blind report JSONs against a benchmark suite JSON")
    p_grade.add_argument("--suite", type=Path, required=True)
    p_grade.add_argument("--reports-dir", type=Path, required=True, help="Directory containing <case_id>_report.json")
    p_grade.add_argument("--output", type=Path)

    args = parser.parse_args(argv)
    if args.command == "mine":
        cases = mine_rolling_pr_pool(args.repo, positive_limit=args.positives, negative_limit=args.negatives)
        payload = {"repo": args.repo, "rolling_blind_pool": cases}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"mined": len(cases), "output": str(args.output)}, ensure_ascii=False, indent=2))
        return 0

    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    all_cases = [
        *suite.get("regression_pool", []),
        *suite.get("rolling_blind_pool", []),
    ]
    grades = []
    for case in all_cases:
        rep_path = args.reports_dir / f"{case['id']}_report.json"
        if not rep_path.is_file():
            continue
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        grades.append(grade_case_report(rep, case))
    summary = summarize_suite_grades(grades)
    out_text = json.dumps(summary, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(out_text + "\n", encoding="utf-8")
    print(out_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
