"""Automatic remote GitHub PR / branch / compare input detection and PR stability verdict."""

from __future__ import annotations

try:
    import fcntl
except ImportError:  # Windows compatibility
    fcntl = None
import json
import os
import re
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path

_PR_URL_RE = re.compile(
    r"^https?://github\.com/(?P<owner>[A-Za-z0-9_.-]+)/(?P<repo>[A-Za-z0-9_.-]+)/pull/(?P<number>[0-9]+)(?:/.*)?$"
)
_PR_SHORTHAND_RE = re.compile(
    r"^(?P<owner>[A-Za-z0-9_.-]+)/(?P<repo>[A-Za-z0-9_.-]+)#(?P<number>[0-9]+)$"
)
_COMPARE_URL_RE = re.compile(
    r"^https?://github\.com/(?P<owner>[A-Za-z0-9_.-]+)/(?P<repo>[A-Za-z0-9_.-]+)/compare/(?P<spec>.+?)/?$"
)
_TREE_URL_RE = re.compile(
    r"^https?://github\.com/(?P<owner>[A-Za-z0-9_.-]+)/(?P<repo>[A-Za-z0-9_.-]+)/tree/(?P<branch>.+?)/?$"
)

PR_ATTRIBUTIONS = ("introduced_by_pr", "amplified_by_pr", "pre_existing")


def parse_pr_spec(value: str | Path) -> dict | None:
    """Parse a remote GitHub PR, compare, or branch URL (or owner/repo#num); return None for local paths."""
    text = str(value or "").strip()
    if not text:
        return None

    match = _PR_URL_RE.match(text) or _PR_SHORTHAND_RE.match(text)
    if match:
        owner = match.group("owner")
        repo = match.group("repo")
        number = int(match.group("number"))
        return {
            "kind": "pr",
            "owner": owner,
            "repo": repo,
            "number": number,
            "url": f"https://github.com/{owner}/{repo}/pull/{number}",
        }

    cmp_match = _COMPARE_URL_RE.match(text)
    if cmp_match:
        owner = cmp_match.group("owner")
        repo = cmp_match.group("repo")
        raw_spec = urllib.parse.unquote(cmp_match.group("spec").split("?", 1)[0].split("#", 1)[0])
        if "..." in raw_spec:
            base_ref, head_ref = raw_spec.split("...", 1)
        elif ".." in raw_spec:
            base_ref, head_ref = raw_spec.split("..", 1)
        else:
            return None
        base_ref, head_ref = base_ref.strip(), head_ref.strip()
        if not base_ref or not head_ref:
            return None
        return {
            "kind": "compare",
            "owner": owner,
            "repo": repo,
            "base_ref": base_ref,
            "head_ref": head_ref,
            "url": f"https://github.com/{owner}/{repo}/compare/{base_ref}...{head_ref}",
        }

    tree_match = _TREE_URL_RE.match(text)
    if tree_match:
        owner = tree_match.group("owner")
        repo = tree_match.group("repo")
        branch = urllib.parse.unquote(tree_match.group("branch").split("?", 1)[0].split("#", 1)[0]).strip("/")
        if not branch:
            return None
        return {
            "kind": "branch",
            "owner": owner,
            "repo": repo,
            "branch": branch,
            "url": f"https://github.com/{owner}/{repo}/tree/{branch}",
        }

    return None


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
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return proc.stdout.strip()


def _ensure_cached_bare_repo(owner: str, repo: str, cache_root: Path | None = None) -> Path:
    root = cache_root or (Path.home() / ".cache" / "rsi-analysis" / "pr_repos")
    root.mkdir(parents=True, exist_ok=True)
    repo_dir = root / f"{owner}__{repo}"
    remote_url = f"https://github.com/{owner}/{repo}.git"
    if not (repo_dir / ".git").exists() and not (repo_dir / "HEAD").exists():
        # Bare init + shallow full-blob fetch: downloads only the PR/branch commits
        # in seconds while keeping all file blobs local so `git grep` runs in milliseconds.
        _run_git(None, "init", "--bare", str(repo_dir))
        _run_git(repo_dir, "remote", "add", "origin", remote_url)
    return repo_dir


def _fetch_ref_sha(repo_dir: Path, ref_name: str, local_tag: str) -> str:
    """Fetch a branch name, tag, or commit SHA from origin (full blobs, shallow depth) and return its commit SHA."""
    safe_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", local_tag)
    for refspec in (
        f"refs/heads/{ref_name}:refs/rsi/{safe_tag}",
        f"refs/tags/{ref_name}:refs/rsi/{safe_tag}",
        ref_name,
    ):
        try:
            _run_git(repo_dir, "fetch", "--no-tags", "--depth=20", "origin", refspec)
            target = f"refs/rsi/{safe_tag}" if ":" in refspec else "FETCH_HEAD"
            return _run_git(repo_dir, "rev-parse", f"{target}^{{commit}}")
        except subprocess.CalledProcessError:
            continue
    return _run_git(repo_dir, "rev-parse", "--verify", f"{ref_name}^{{commit}}")


def _detect_default_branch(owner: str, repo: str, repo_dir: Path) -> str:
    try:
        meta = _github_json(f"https://api.github.com/repos/{owner}/{repo}")
        if meta.get("default_branch"):
            return str(meta["default_branch"])
    except Exception:
        pass
    try:
        sym = _run_git(repo_dir, "symbolic-ref", "--short", "HEAD")
        if sym:
            return sym
    except subprocess.CalledProcessError:
        pass
    return "main"


def fetch_pr_checkout(spec: dict, *, cache_root: Path | None = None) -> dict:
    """Fetch a GitHub PR, compare range, or branch into a local cached bare Git repo."""
    owner, repo = spec["owner"], spec["repo"]
    kind = spec.get("kind", "pr")
    root = cache_root or (Path.home() / ".cache" / "rsi-analysis" / "pr_repos")
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / f"{owner}__{repo}.lock"
    with lock_path.open("a", encoding="utf-8") as lock_fh:
        if fcntl is not None:
            fcntl.flock(lock_fh, fcntl.LOCK_EX)
        return _fetch_pr_checkout_locked(spec, root, owner, repo, kind)


def _fetch_pr_checkout_locked(spec: dict, root: Path, owner: str, repo: str, kind: str) -> dict:
    repo_dir = _ensure_cached_bare_repo(owner, repo, root)

    if kind == "pr":
        number = spec["number"]
        meta = _github_json(f"https://api.github.com/repos/{owner}/{repo}/pulls/{number}")
        base_info = meta.get("base") or {}
        head_info = meta.get("head") or {}
        base_sha = base_info.get("sha")
        head_sha = head_info.get("sha")
        if not base_sha or not head_sha:
            raise ValueError(f"GitHub PR {owner}/{repo}#{number} did not return base/head SHAs")

        _run_git(repo_dir, "fetch", "--no-tags", "--depth=20", "origin", f"refs/pull/{number}/head:refs/rsi/pr-{number}-head")
        base_ref = base_info.get("ref")
        try:
            _run_git(repo_dir, "rev-parse", "--verify", f"{base_sha}^{{commit}}")
        except subprocess.CalledProcessError:
            try:
                _run_git(repo_dir, "fetch", "--no-tags", "--depth=20", "origin", base_sha)
            except subprocess.CalledProcessError:
                if base_ref:
                    _run_git(repo_dir, "fetch", "--no-tags", "--depth=20", "origin", f"refs/heads/{base_ref}:refs/rsi/pr-{number}-base")

        resolved_head = _run_git(repo_dir, "rev-parse", f"refs/rsi/pr-{number}-head")
        return {
            "repo_path": str(repo_dir),
            "base": base_sha,
            "ref": resolved_head,
            "pr_metadata": {
                "kind": "pr",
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

    if kind == "compare":
        base_ref, head_ref = spec["base_ref"], spec["head_ref"]
        base_sha = _fetch_ref_sha(repo_dir, base_ref, f"cmp-base-{base_ref}")
        head_sha = _fetch_ref_sha(repo_dir, head_ref, f"cmp-head-{head_ref}")
        return {
            "repo_path": str(repo_dir),
            "base": base_sha,
            "ref": head_sha,
            "pr_metadata": {
                "kind": "compare",
                "url": spec["url"],
                "owner": owner,
                "repo": repo,
                "base_ref": base_ref,
                "head_ref": head_ref,
                "base_sha": base_sha,
                "head_sha": head_sha,
            },
        }

    if kind == "branch":
        branch = spec["branch"]
        default_branch = _detect_default_branch(owner, repo, repo_dir)
        head_sha = _fetch_ref_sha(repo_dir, branch, f"branch-{branch}")
        if branch == default_branch:
            # Default branch -> full broad_blind (or targeted_scenario) scan, not pr_diff
            return {
                "repo_path": str(repo_dir),
                "base": None,
                "ref": head_sha,
                "pr_metadata": None,
            }
        base_sha = _fetch_ref_sha(repo_dir, default_branch, f"default-{default_branch}")
        return {
            "repo_path": str(repo_dir),
            "base": base_sha,
            "ref": head_sha,
            "pr_metadata": {
                "kind": "branch",
                "url": spec["url"],
                "owner": owner,
                "repo": repo,
                "base_ref": default_branch,
                "head_ref": branch,
                "base_sha": base_sha,
                "head_sha": head_sha,
            },
        }

    raise ValueError(f"Unsupported remote spec kind: {kind!r}")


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
