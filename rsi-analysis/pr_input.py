"""Automatic PR input detection, GitHub PR checkout caching, and PR stability verdict."""

from __future__ import annotations

import json
import os
import re
import subprocess
import urllib.request
from pathlib import Path

_PR_URL_RE = re.compile(
    r"^https?://github\.com/(?P<owner>[A-Za-z0-9_.-]+)/(?P<repo>[A-Za-z0-9_.-]+)/pull/(?P<number>[0-9]+)(?:/.*)?$"
)
_PR_SHORTHAND_RE = re.compile(
    r"^(?P<owner>[A-Za-z0-9_.-]+)/(?P<repo>[A-Za-z0-9_.-]+)#(?P<number>[0-9]+)$"
)

PR_ATTRIBUTIONS = ("introduced_by_pr", "amplified_by_pr", "pre_existing")


def parse_pr_spec(value: str | Path) -> dict | None:
    """Return parsed GitHub PR coordinates if `value` is a PR URL or owner/repo#num, else None."""
    text = str(value or "").strip()
    if not text:
        return None
    match = _PR_URL_RE.match(text) or _PR_SHORTHAND_RE.match(text)
    if not match:
        return None
    owner = match.group("owner")
    repo = match.group("repo")
    number = int(match.group("number"))
    return {
        "owner": owner,
        "repo": repo,
        "number": number,
        "url": f"https://github.com/{owner}/{repo}/pull/{number}",
    }


def _github_json(url: str, timeout: int = 30) -> dict:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "rsi-analysis-pr-review",
    }
    token = os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _run_git(cwd: Path | None, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def fetch_pr_checkout(spec: dict, *, cache_root: Path | None = None) -> dict:
    """Fetch PR metadata and ensure both base and head commits exist in a local cached Git repo."""
    owner, repo, number = spec["owner"], spec["repo"], spec["number"]
    api_url = f"https://api.github.com/repos/{owner}/{repo}/pulls/{number}"
    meta = _github_json(api_url)
    base_info = meta.get("base") or {}
    head_info = meta.get("head") or {}
    base_sha = base_info.get("sha")
    head_sha = head_info.get("sha")
    if not base_sha or not head_sha:
        raise ValueError(f"GitHub PR {owner}/{repo}#{number} did not return base/head SHAs")

    root = cache_root or (Path.home() / ".cache" / "rsi-analysis" / "pr_repos")
    root.mkdir(parents=True, exist_ok=True)
    repo_dir = root / f"{owner}__{repo}"
    remote_url = f"https://github.com/{owner}/{repo}.git"

    if not (repo_dir / ".git").exists() and not (repo_dir / "HEAD").exists():
        # Bare clone keeps checkout fast and clean (Repository reads directly from Git objects).
        _run_git(None, "clone", "--bare", "--filter=blob:none", remote_url, str(repo_dir))

    # Fetch the exact PR head ref and base commit (or base branch ref)
    _run_git(repo_dir, "fetch", "--no-tags", "origin", f"refs/pull/{number}/head:refs/rsi/pr-{number}-head")
    base_ref = base_info.get("ref")
    try:
        _run_git(repo_dir, "rev-parse", "--verify", f"{base_sha}^{{commit}}")
    except subprocess.CalledProcessError:
        try:
            _run_git(repo_dir, "fetch", "--no-tags", "origin", base_sha)
        except subprocess.CalledProcessError:
            if base_ref:
                _run_git(repo_dir, "fetch", "--no-tags", "origin", f"refs/heads/{base_ref}:refs/rsi/pr-{number}-base")

    # Resolve head commit from the fetched PR ref (matches head_sha unless PR updated mid-flight)
    resolved_head = _run_git(repo_dir, "rev-parse", f"refs/rsi/pr-{number}-head")
    return {
        "repo_path": str(repo_dir),
        "base": base_sha,
        "ref": resolved_head,
        "pr_metadata": {
            "url": meta.get("html_url") or spec["url"],
            "owner": owner,
            "repo": repo,
            "number": number,
            "title": str(meta.get("title") or "").strip(),
            "body": str(meta.get("body") or "").strip()[:1500],
            "base_ref": base_ref,
            "head_ref": head_info.get("ref"),
            "base_sha": base_sha,
            "head_sha": resolved_head,
        },
    }


def build_pr_verdict(report: dict) -> dict:
    """Derive an actionable PR stability verdict from an rsi-analysis pr_diff report."""
    issues = report.get("issues") or []
    blocking_supported: list[str] = []
    pre_existing_supported: list[str] = []
    needs_verify: list[str] = []
    refuted: list[str] = []

    for row in issues:
        iid = str(row.get("id") or "")
        status = row.get("status")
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
