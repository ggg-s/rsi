"""Shared, protected grading predicates. Keep independent of proposal and analysis code."""
from __future__ import annotations

from pathlib import PurePosixPath

SOURCE_EXTENSIONS = ("py", "c", "cc", "cpp", "h", "hpp", "cu", "rs", "go")
_NON_PROD_DIRS = frozenset({
    "test", "tests", "docs", "doc", "benchmarks", "benchmark",
    "release_notes", "examples", "scripts", ".github", "recipes",
    "third_party", "vendor",
})
_NON_PROD_SUFFIXES = frozenset({".md", ".rst", ".txt", ".yaml", ".yml", ".json", ".toml", ".ini", ".cfg"})
_PATCH_SUFFIXES = frozenset({".patch", ".diff"})


def is_source_file(path):
    if {"test", "tests", "benchmarks", "third_party", "vendor"}.intersection(path.parts):
        return False
    return not path.name.startswith("test_")


def is_production_path(path: str) -> bool:
    """Return True if `path` is a production source file or upstream code patch (excluding tests, docs, configs, CI)."""
    p = PurePosixPath(path)
    if p.suffix.lower() in _NON_PROD_SUFFIXES:
        return False
    if _NON_PROD_DIRS.intersection(part.lower() for part in p.parts):
        return False
    if p.name.startswith("test_") or p.name.endswith("_test.py"):
        return False
    if p.suffix.lower() in _PATCH_SUFFIXES:
        return True
    if p.suffix.lstrip(".").lower() not in SOURCE_EXTENSIONS:
        return False
    return is_source_file(p)


def split_production_paths(changed_paths: list[str]) -> tuple[list[str], list[str]]:
    """Separate production source files from test/doc/config noise."""
    prod, non_prod = [], []
    for path in changed_paths:
        if is_production_path(path):
            prod.append(path)
        else:
            non_prod.append(path)
    return prod, non_prod


def effective_issue_status(row: dict) -> str:
    """Keep the original investigation result available for retries and verification."""
    verdict = (row.get("critic_review") or {}).get("verdict")
    if verdict == "DUPLICATE" or row.get("effective_status") == "duplicate":
        return "duplicate"
    status = row.get("status", "open")
    if status == "supported":
        if row.get("runtime_verdict") == "CONFIRMED" and row.get("verified_real_bug") is True:
            return status
        if (verdict == "DOWNGRADE_NEEDS_VERIFY" or (row.get("critic_review") or {}).get("incomplete")
                or (row.get("countercheck") or {}).get("outcome") in ("unresolved", "refutes")):
            return "open"
        if row.get("effective_status") in ("duplicate", "open", "blocked", "refuted"):
            return row["effective_status"]
    return status


def effective_issues(report):
    """Project accepted records into a decision view without changing the evidence ledger."""
    disputed = {(entry.get("shard_id"), entry.get("id"))
                for entry in report.get("pending_corrections") or []
                if entry.get("kind") == "issues" and entry.get("id")}
    for issue in report.get("issues") or []:
        status = effective_issue_status(issue)
        if status == "duplicate":
            continue
        origins = issue.get("contributors") or [issue]
        if any((r.get("shard_id"), r.get("original_id") or r.get("id")) in disputed for r in origins):
            status = "open"
        yield {**issue, "status": status, "effective_status": status}


def build_pr_verdict(report: dict) -> dict:
    """Derive an actionable PR stability verdict from an rsi-analysis pr_diff report."""
    issues = effective_issues(report)
    blocking_supported: list[str] = []
    pre_existing_supported: list[str] = []
    needs_verify: list[str] = []
    refuted: list[str] = []

    for row in issues:
        iid = str(row.get("id") or "")
        status = row["status"]
        attribution = row.get("attribution")
        if status == "supported":
            if attribution == "pre_existing":
                pre_existing_supported.append(iid)
            else:
                blocking_supported.append(iid)
        elif status == "refuted":
            refuted.append(iid)
        elif status == "open" or (
            status == "blocked" and (row.get("blocker") or {}).get("kind") == "runtime_evidence"
        ):
            if attribution != "pre_existing":
                needs_verify.append(iid)

    if blocking_supported:
        decision = "REQUEST_CHANGES"
        summary = (
            f"Found {len(blocking_supported)} source-verified stability defect(s) introduced or amplified by this PR "
            f"({', '.join(blocking_supported)})."
        )
    elif needs_verify:
        decision = "NEEDS_DYNAMIC_VERIFY"
        summary = (
            f"No confirmed blocking defect yet, but {len(needs_verify)} PR-scoped item(s) require dynamic/mock "
            f"verification ({', '.join(needs_verify)})."
        )
    elif (report.get("pending_corrections") or report.get("review_status") == "partial" or report.get("critic_status") == "partial"
          or report.get("investigation_status") in ("interrupted", "partial")):
        decision = "NEEDS_DYNAMIC_VERIFY"
        summary = "Review incomplete. Resolve outstanding coverage or review gaps before approval."
    else:
        decision = "APPROVE"
        summary = "No PR-introduced stability regression found across inspected changed paths and call chains."

    return {
        "decision": decision,
        "summary": summary,
        "blocking_issue_ids": blocking_supported,
        "needs_verify_issue_ids": needs_verify,
        "pre_existing_issue_ids": pre_existing_supported,
        "refuted_issue_ids": refuted,
    }
