"""Automatic upstream vLLM version detection and read-only git worktree adapter.

Allows a single rsi-mock container/environment to automatically adapt across
vllm-ascend versions (e.g. 0.25.1, 0.26.x, 0.30.x, main) by:
1. Detecting the pinned upstream `vllm` commit/version and `torch` version from
   the target `vllm-ascend` repo (`pyproject.toml`, `setup.py`, `Dockerfile`, CI).
2. Resolving a matching read-only `git worktree` from a local `vllm` cache repo
   (when present) and returning its path for `PYTHONPATH` / `--upstream`.
3. Falling back gracefully to the default `vllm_src` with an explicit mismatch
   diagnostic when the pinned commit/tag is not cached locally.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

_VLLM_COMMIT_RE = re.compile(
    r"(?:VLLM_COMMIT|VLLM_SHA|vllm_commit)\s*[:=]\s*['\"]?([0-9a-f]{7,40})['\"]?",
    re.I,
)
_VLLM_TAG_RE = re.compile(
    r"(?:VLLM_TAG|VLLM_VERSION|vllm_version)\s*[:=]\s*['\"]?v?(\d+\.\d+\.\d+(?:[a-zA-Z0-9._-]*)?)['\"]?",
    re.I,
)
_VLLM_PEP_RE = re.compile(
    r"['\"]vllm\s*(?:==|>=|~=)\s*v?(\d+\.\d+\.\d+(?:[a-zA-Z0-9._-]*)?)",
    re.I,
)
_TORCH_PEP_RE = re.compile(
    r"['\"]torch\s*(?:==|>=|~=)\s*(\d+\.\d+(?:\.\d+)?)",
    re.I,
)


def detect_required_vllm_spec(pr_repo: Path) -> dict[str, Any]:
    """Detect upstream `vllm` commit/version and `torch` version pinned by a `vllm-ascend` repo."""
    pr_repo = Path(pr_repo)
    candidates = [
        pr_repo / "pyproject.toml",
        pr_repo / "setup.py",
        pr_repo / "requirements.txt",
        pr_repo / "Dockerfile",
        pr_repo / "docker" / "Dockerfile",
    ]
    wf_dir = pr_repo / ".github" / "workflows"
    if wf_dir.is_dir():
        candidates.extend(sorted(wf_dir.glob("*.y*ml"))[:8])

    vllm_commit: str | None = None
    vllm_version: str | None = None
    torch_version: str | None = None
    sources: list[str] = []

    for fpath in candidates:
        if not fpath.is_file():
            continue
        try:
            text = fpath.read_text(encoding="utf-8", errors="replace")[:40000]
        except OSError:
            continue
        rel = str(fpath.relative_to(pr_repo))
        matched = False
        if not vllm_commit:
            m = _VLLM_COMMIT_RE.search(text)
            if m:
                vllm_commit = m.group(1)
                matched = True
        if not vllm_version:
            m = _VLLM_TAG_RE.search(text) or _VLLM_PEP_RE.search(text)
            if m:
                vllm_version = m.group(1)
                matched = True
        if not torch_version:
            m = _TORCH_PEP_RE.search(text)
            if m:
                torch_version = m.group(1)
                matched = True
        if matched:
            sources.append(rel)
        if vllm_commit and vllm_version and torch_version:
            break

    if not vllm_version and (pr_repo / "patches").is_dir():
        for patch_file in sorted((pr_repo / "patches").glob("*.patch"))[:16]:
            m_patch = re.search(r"vllm-v?(\d+\.\d+\.\d+(?:rc\d+|a\d+|b\d+)?)", patch_file.name, re.I)
            if m_patch:
                vllm_version = m_patch.group(1)
                sources.append(str(patch_file.relative_to(pr_repo)))
                break

    return {
        "vllm_commit": vllm_commit,
        "vllm_version": vllm_version,
        "torch_version": torch_version,
        "sources": sources,
    }


def _git_rev_parse(repo: Path, ref: str) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--verify", f"{ref}^{{commit}}"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        if proc.returncode == 0:
            sha = proc.stdout.strip()
            if sha:
                return sha
    except Exception:
        pass
    return None


def resolve_vllm_worktree(
    spec: dict[str, Any],
    *,
    vllm_cache_repo: Path | None,
    worktrees_root: Path,
    fallback_vllm_src: Path,
) -> dict[str, Any]:
    """Resolve a matching upstream `vllm` checkout from `vllm_cache_repo` or fall back cleanly."""
    result: dict[str, Any] = {
        "required": spec,
        "resolved_path": str(fallback_vllm_src),
        "adapted": False,
        "resolved_sha": None,
        "note": "using default vllm_src",
    }
    if vllm_cache_repo is None or not Path(vllm_cache_repo).is_dir():
        return result

    cache = Path(vllm_cache_repo)
    ref_candidates: list[str] = []
    if spec.get("vllm_commit"):
        ref_candidates.append(str(spec["vllm_commit"]))
    if spec.get("vllm_version"):
        ver = str(spec["vllm_version"]).lstrip("v")
        ref_candidates.extend([f"v{ver}", ver, f"refs/tags/v{ver}"])

    if not ref_candidates:
        result["note"] = "no pinned vllm commit/version found in PR repo; using default vllm_src"
        return result

    resolved_sha: str | None = None
    matched_ref: str | None = None
    for ref in ref_candidates:
        sha = _git_rev_parse(cache, ref)
        if sha:
            resolved_sha = sha
            matched_ref = ref
            break

    if not resolved_sha:
        result["note"] = (
            f"pinned vllm ref(s) {ref_candidates[:3]} not found in cache {cache}; "
            f"falling back to {fallback_vllm_src}"
        )
        return result

    short = resolved_sha[:12]
    wt_dir = Path(worktrees_root) / f"vllm-{short}"
    wt_dir.parent.mkdir(parents=True, exist_ok=True)
    if (wt_dir / "vllm" / "__init__.py").is_file():
        result.update({
            "resolved_path": str(wt_dir),
            "adapted": True,
            "resolved_sha": resolved_sha,
            "note": f"reused cached vllm worktree for {matched_ref} ({short})",
        })
        return result

    try:
        proc = subprocess.run(
            ["git", "-C", str(cache), "worktree", "add", "--detach", "--force", str(wt_dir), resolved_sha],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        if proc.returncode == 0 and (wt_dir / "vllm" / "__init__.py").is_file():
            result.update({
                "resolved_path": str(wt_dir),
                "adapted": True,
                "resolved_sha": resolved_sha,
                "note": f"created vllm worktree for {matched_ref} ({short})",
            })
            return result
        result["note"] = f"git worktree add failed ({proc.returncode}): {proc.stderr.strip()[:160]}"
    except Exception as exc:
        result["note"] = f"git worktree add error: {exc}"
    return result
