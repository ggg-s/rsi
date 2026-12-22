"""Read-only tools over a pinned Git snapshot."""

from __future__ import annotations

import ast
import mmap
import os
import re
import shutil
import stat
import subprocess
import tempfile
from contextlib import contextmanager
from functools import cached_property
from pathlib import Path
from tempfile import TemporaryFile


def _resolve_git_default_rev(path):
    """Resolve a usable default commit for a working tree or bare repo (even when HEAD points to an unborn branch)."""
    p = Path(path)
    if not p.is_dir() or p.is_symlink():
        return None
    for candidate in (
        "HEAD",
        "refs/remotes/origin/HEAD",
        "refs/heads/main",
        "refs/heads/master",
        "refs/remotes/origin/main",
        "refs/remotes/origin/master",
        "FETCH_HEAD",
    ):
        try:
            probe = subprocess.run(
                ["git", "-C", str(p), "rev-parse", "--verify", f"{candidate}^{{commit}}"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
            )
            if probe.returncode == 0 and probe.stdout.strip():
                return probe.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    try:
        any_rev = subprocess.run(
            ["git", "-C", str(p), "rev-list", "-n", "1", "--all"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        if any_rev.returncode == 0 and any_rev.stdout.strip():
            return any_rev.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


_PINNED_UPSTREAM_PATTERNS = (
    re.compile(r"(?:VLLM_COMMIT|VLLM_VERSION|vllm_version|SGLANG_COMMIT|SGLANG_VERSION)\s*[:=?]+\s*['\"]?([0-9a-fA-F]{7,40}|v?\d+\.\d+\.\d+(?:rc\d+|a\d+|b\d+)?)['\"]?"),
    re.compile(r"(?:vllm|sglang)(?:\.git)?@([0-9a-fA-F]{7,40}|v?\d+\.\d+\.\d+(?:rc\d+|a\d+|b\d+)?)"),
)
_PIN_CANDIDATE_FILES = (
    "Dockerfile",
    "Dockerfile.a3",
    "Dockerfile.openEuler",
    "requirements.txt",
    "pyproject.toml",
    ".github/workflows/vllm_ascend_test.yaml",
    ".github/workflows/pr_test.yaml",
)


def is_shallow_git_repo(path) -> bool:
    """Return True when `path` is a shallow Git repository (e.g. `--depth=2` bare cache)."""
    p = Path(path)
    if (p / "shallow").is_file() or (p / ".git" / "shallow").is_file():
        return True
    try:
        probe = subprocess.run(
            ["git", "-C", str(p), "rev-parse", "--is-shallow-repository"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
        if probe.returncode == 0:
            return probe.stdout.strip().lower() == "true"
    except (OSError, subprocess.SubprocessError):
        pass
    return False


def _extract_pinned_upstream_refs(target_path, target_commit) -> list[str]:
    """Extract explicit upstream vllm/sglang commit SHAs or version tags pinned inside `target_path@target_commit`."""
    pins: list[str] = []
    for rel_file in _PIN_CANDIDATE_FILES:
        try:
            proc = subprocess.run(
                ["git", "-C", str(target_path), "show", f"{target_commit}:{rel_file}"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if proc.returncode != 0 or not proc.stdout:
            continue
        text = proc.stdout[:32000]
        for pat in _PINNED_UPSTREAM_PATTERNS:
            for m in pat.finditer(text):
                cand = m.group(1).strip()
                if cand and cand.lower() not in ("main", "master", "head") and cand not in pins:
                    pins.append(cand)
                    if not cand.startswith("v") and re.match(r"^\d+\.\d+\.\d+", cand):
                        pins.append("v" + cand)
    try:
        ls_proc = subprocess.run(
            ["git", "-C", str(target_path), "ls-tree", "--name-only", str(target_commit), "patches/"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
        if ls_proc.returncode == 0 and ls_proc.stdout:
            for line in ls_proc.stdout.splitlines():
                m_patch = re.search(r"(?:vllm|sglang)-v?(\d+\.\d+\.\d+(?:rc\d+|a\d+|b\d+)?)", line, re.I)
                if m_patch:
                    ver = m_patch.group(1)
                    for tag in (f"v{ver}", ver):
                        if tag not in pins:
                            pins.append(tag)
    except (OSError, subprocess.SubprocessError):
        pass
    return pins


def _verify_commit_in_repo(repo_path, ref_candidate: str) -> str | None:
    try:
        probe = subprocess.run(
            ["git", "-C", str(repo_path), "rev-parse", "--verify", f"{ref_candidate}^{{commit}}"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
        )
        if probe.returncode == 0 and probe.stdout.strip():
            return probe.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _commit_unix_timestamp(repo_path, commit_ref) -> int | None:
    if not repo_path or not commit_ref:
        return None
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_path), "show", "-s", "--format=%ct", str(commit_ref)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
        )
        raw = proc.stdout.strip() if proc.returncode == 0 else ""
        if raw.isdigit():
            return int(raw)
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def detect_upstream_version_skew(repo, upstream) -> dict:
    """Detect whether the loaded `upstream` snapshot diverges from `repo`'s pinned upstream version or commit era."""
    if repo is None or upstream is None:
        return {}
    t_info = getattr(repo, "source_info", None) or {}
    u_info = getattr(upstream, "source_info", None) or {}
    target_path = t_info.get("path")
    upstream_path = u_info.get("path")
    target_kind = t_info.get("kind")
    upstream_kind = u_info.get("kind")
    target_commit = getattr(repo, "commit", None)
    upstream_commit = getattr(upstream, "commit", None)

    repo_files = getattr(repo, "files", ()) or ()
    in_repo_patches = sorted(
        str(p) for p in repo_files
        if str(p).startswith("patches/") and str(p).endswith(".patch")
    )
    pinned_refs: list[str] = []
    if target_kind != "directory" and target_path and target_commit:
        pinned_refs = _extract_pinned_upstream_refs(target_path, target_commit)
    else:
        for p in in_repo_patches:
            m_patch = re.search(r"(?:vllm|sglang)-v?(\d+\.\d+\.\d+(?:rc\d+|a\d+|b\d+)?)", p, re.I)
            if m_patch:
                ver = m_patch.group(1)
                for tag in (f"v{ver}", ver):
                    if tag not in pinned_refs:
                        pinned_refs.append(tag)

    matched_pin = None
    if pinned_refs and upstream_kind != "directory" and upstream_path and upstream_commit:
        for pin in pinned_refs:
            verified = _verify_commit_in_repo(upstream_path, pin)
            if verified and (
                verified.startswith(upstream_commit[:12]) or upstream_commit.startswith(verified[:12])
            ):
                matched_pin = pin
                break

    delta_days = None
    if target_kind != "directory" and upstream_kind != "directory":
        t_ts = _commit_unix_timestamp(target_path, target_commit)
        u_ts = _commit_unix_timestamp(upstream_path, upstream_commit)
        if t_ts is not None and u_ts is not None:
            delta_days = round(abs(t_ts - u_ts) / 86400.0, 1)

    unmatched_pins = bool(pinned_refs and matched_pin is None and upstream_kind != "directory")
    timestamp_skew = bool(delta_days is not None and delta_days > 21.0 and matched_pin is None)
    skew_detected = unmatched_pins or timestamp_skew

    info = {
        "skew_detected": skew_detected,
        "pinned_upstream_refs": pinned_refs,
        "matched_pinned_ref": matched_pin,
        "upstream_commit": upstream_commit,
        "commit_age_delta_days": delta_days,
        "in_repo_patches": in_repo_patches,
    }
    if skew_detected or in_repo_patches:
        info["guidance"] = (
            "Local upstream snapshot does NOT match the exact pinned upstream version or target carries in-repo "
            "`patches/*.patch` overlays. Do NOT mark cross-repo symbol/signature differences (`ImportError`, "
            "`AttributeError`, `TypeError` between target and upstream) as `supported` unless verified against "
            "`patches/*.patch` and target callers; close unverified cross-repo version assumptions as `blocked` "
            "with `kind=\"missing_source\"`."
        )
    return info


def _is_git_repo_root(path) -> bool:
    p = Path(path)
    return (p / ".git").exists() or ((p / "HEAD").is_file() and (p / "objects").is_dir())


def _is_partial_clone_repo(path) -> bool:
    """Return True if `path` is a blobless/partial Git clone (remote.origin.promisor=true).

    Partial clones trigger on-demand network blob fetches during concurrent `git grep`,
    causing timeouts and commit-graph races across parallel shards.
    """
    if not _is_git_repo_root(path):
        return False
    try:
        proc = subprocess.run(
            ["git", "-C", str(path), "config", "--get", "remote.origin.promisor"],
            capture_output=True, text=True, timeout=5,
        )
        return proc.returncode == 0 and proc.stdout.strip().lower() == "true"
    except (OSError, subprocess.SubprocessError):
        return False


def _fetch_pinned_ref_if_needed(upstream_path, pin: str) -> str | None:
    """Attempt a bounded on-demand fetch of a pinned tag/commit from origin when absent locally."""
    if os.getenv("RSI_OFFLINE_UPSTREAM", "").strip() == "1" or os.getenv("RSI_AUTO_FETCH_UPSTREAM", "").strip() == "0":
        return None
    if not pin or not _is_git_repo_root(upstream_path):
        return None
    try:
        has_origin = subprocess.run(
            ["git", "-C", str(upstream_path), "remote", "get-url", "origin"],
            capture_output=True, text=True, timeout=5,
        )
        if has_origin.returncode != 0 or not has_origin.stdout.strip():
            return None
        is_sha = bool(re.fullmatch(r"[0-9a-fA-F]{12,40}", pin))
        refspecs = [[pin]] if is_sha else [["tag", pin], [pin]]
        remotes = ["origin"]
        up_name = Path(upstream_path).name.lower()
        if "vllm" in up_name and "vllm-project/vllm" not in has_origin.stdout:
            remotes.append("https://github.com/vllm-project/vllm.git")
        elif "sglang" in up_name and "sgl-project/sglang" not in has_origin.stdout:
            remotes.append("https://github.com/sgl-project/sglang.git")
        for remote in remotes:
            for spec in refspecs:
                proc = subprocess.run(
                    ["git", "-C", str(upstream_path), "fetch", "--depth", "1", remote, *spec],
                    capture_output=True, text=True, timeout=40,
                )
                if proc.returncode == 0:
                    verified = _verify_commit_in_repo(upstream_path, pin) or _verify_commit_in_repo(upstream_path, "FETCH_HEAD")
                    if verified:
                        return verified
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def resolve_matching_upstream_ref(target_path, target_commit, upstream_path):
    """Match upstream's pinned or parent-branch commit to target_commit when --upstream-ref is omitted."""
    if not target_commit:
        return _resolve_git_default_rev(upstream_path)
    default_up = _resolve_git_default_rev(upstream_path)
    if not default_up:
        return None
    # 1. Prefer an exact commit/tag pinned by the plugin repo itself (Dockerfile / CI workflow) when available locally.
    pinned_refs = _extract_pinned_upstream_refs(target_path, target_commit)
    for pin in pinned_refs:
        verified = _verify_commit_in_repo(upstream_path, pin)
        if verified:
            return verified
    # 1b. On-demand fetch of the pinned tag/commit from origin if missing in the local upstream Git repo.
    for pin in pinned_refs[:3]:
        fetched = _fetch_pinned_ref_if_needed(upstream_path, pin)
        if fetched:
            return fetched
    # 2. Match by commit timestamp on upstream default branch, then across `--all` refs (helps bare caches).
    try:
        ts_proc = subprocess.run(
            ["git", "-C", str(target_path), "show", "-s", "--format=%ct", str(target_commit)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        raw_ts = ts_proc.stdout.strip() if ts_proc.returncode == 0 else ""
        if raw_ts.isdigit():
            cutoff = int(raw_ts) + 60
            for rev_scope in (default_up, "--all"):
                matched = subprocess.run(
                    ["git", "-C", str(upstream_path), "rev-list", "-n", "1", f"--before={cutoff}", rev_scope],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=15,
                )
                if matched.returncode == 0 and matched.stdout.strip():
                    return matched.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return default_up


def default_upstream_search_roots() -> list[Path]:
    """Standard machine-local locations where full upstream `vllm`/`sglang` checkouts may reside."""
    rsi_workspace_parent = Path(__file__).resolve().parents[4]
    home_cache = Path.home() / ".cache" / "rsi-analysis"
    roots: list[Path] = []
    for env_key in ("RSI_UPSTREAM_VLLM", "RSI_UPSTREAM_SGLANG", "RSI_UPSTREAM_ROOT"):
        val = os.getenv(env_key, "").strip()
        if val:
            roots.append(Path(val))
    roots.extend([
        home_cache / "full_repos",
        home_cache / "upstream_repos",
        home_cache / "dev_corpus_repos",
        rsi_workspace_parent,
        Path("/vllm-workspace"),
        Path("/work/rsi-mock/mock-runtime"),
    ])
    out: list[Path] = []
    seen: set[str] = set()
    for r in roots:
        key = str(r)
        if key in seen:
            continue
        try:
            if r.exists():
                seen.add(key)
                out.append(r)
        except OSError:
            continue
    return out


def discover_vllm_sources(directory, *, search_roots=()):
    """Find the local upstream engine and plugin repo (working tree or bare repo) in a bundle, beside a plugin root, or in `search_roots`."""
    root = Path(directory).resolve()

    def contains_package(path, package):
        for base in (path, path / "python"):
            package_path = base / package
            marker = package_path / "__init__.py"
            if (
                not path.is_symlink()
                and not package_path.is_symlink()
                and not marker.is_symlink()
                and marker.is_file()
            ):
                return True
        return False

    def is_bare_repo_with_commits(path):
        if not path.is_dir() or path.is_symlink():
            return False
        if not (path.joinpath("HEAD").is_file() and path.joinpath("objects").is_dir()):
            return False
        return bool(_resolve_git_default_rev(path))

    def bare_repo_kind(path):
        if not is_bare_repo_with_commits(path):
            return None
        name = path.name.lower()
        if name.endswith(".git"):
            name = name[:-4]
        if "__" in name:
            name = name.split("__", 1)[1]
        if name in ("vllm-ascend", "vllm_ascend"):
            return ("vllm_ascend", "plugin")
        if name in ("vllm", "vllm_src"):
            return ("vllm", "engine")
        if name in ("sglang-npu", "sglang_npu"):
            return ("sglang_npu", "plugin")
        if name in ("sglang", "sglang_src"):
            return ("sglang", "engine")
        return None

    def is_engine_tree(path, engine_pkg):
        return path.is_dir() and (
            contains_package(path, engine_pkg) or bare_repo_kind(path) == (engine_pkg, "engine")
        )

    def find_best_fallback_engine(engine_pkg, exclude_path=None):
        best_shallow_git = None
        best_dir_export = None
        for sr in search_roots:
            sr_path = Path(sr)
            try:
                if not sr_path.exists():
                    continue
            except OSError:
                continue
            direct_candidates = [sr_path]
            try:
                if sr_path.is_dir():
                    for sub_name in (engine_pkg, f"{engine_pkg}_src", f"{engine_pkg}.git"):
                        sub = sr_path / sub_name
                        try:
                            if sub.is_dir():
                                direct_candidates.append(sub)
                        except OSError:
                            continue
            except OSError:
                continue
            for cand in direct_candidates:
                try:
                    resolved = cand.resolve()
                    if exclude_path is not None and resolved == exclude_path:
                        continue
                    if not is_engine_tree(resolved, engine_pkg):
                        continue
                except OSError:
                    continue
                if _is_git_repo_root(resolved):
                    if _is_partial_clone_repo(resolved):
                        continue
                    if not is_shallow_git_repo(resolved):
                        return resolved
                    if best_shallow_git is None:
                        best_shallow_git = resolved
                elif best_dir_export is None:
                    best_dir_export = resolved
        return best_shallow_git or best_dir_export

    # Support both vLLM-Ascend -> vLLM and SGLang-NPU -> SGLang plugin/engine pairs.
    pairs = (("vllm_ascend", "vllm"), ("sglang_npu", "sglang"))
    for plugin_pkg, engine_pkg in pairs:
        direct_plugin = contains_package(root, plugin_pkg) or bare_repo_kind(root) == (plugin_pkg, "plugin")
        if direct_plugin:
            plugins = [root]
            candidates = list(root.parent.iterdir()) if root.parent.is_dir() else []
        elif contains_package(root, engine_pkg) or bare_repo_kind(root) == (engine_pkg, "engine"):
            return None
        else:
            candidates = list(root.iterdir()) if root.is_dir() else []
            plugins = [
                path for path in candidates
                if contains_package(path, plugin_pkg) or bare_repo_kind(path) == (plugin_pkg, "plugin")
            ]
        if not plugins:
            continue
        engines = [
            path for path in candidates
            if is_engine_tree(path, engine_pkg)
        ]
        if not engines:
            if direct_plugin and search_roots:
                fb_engine = find_best_fallback_engine(engine_pkg, exclude_path=plugins[0])
                if fb_engine is not None:
                    return plugins[0], fb_engine
            continue
        if len(plugins) != 1 or len(engines) != 1 or plugins[0] == engines[0]:
            label = "vLLM" if engine_pkg == "vllm" else "SGLang"
            raise ValueError(
                f"Multiple {label} source trees match; choose the plugin path and pass its matching engine with --upstream"
            )
        chosen_engine = engines[0]
        # If the sibling engine is a shallow bare cache or non-git export, upgrade to a full local Git checkout if one exists.
        if direct_plugin and search_roots and (is_shallow_git_repo(chosen_engine) or not _is_git_repo_root(chosen_engine)):
            fb_full = find_best_fallback_engine(engine_pkg, exclude_path=plugins[0])
            if fb_full is not None and _is_git_repo_root(fb_full) and not is_shallow_git_repo(fb_full):
                chosen_engine = fb_full
        return plugins[0], chosen_engine
    return None


_DEFAULT_UPSTREAM_URLS = {
    "vllm": "https://github.com/vllm-project/vllm.git",
    "sglang": "https://github.com/sgl-project/sglang.git",
}


def ensure_git_upstream_for_target(
    target_path,
    target_commit,
    current_upstream,
    *,
    search_roots=(),
):
    """Upgrade a missing or non-Git upstream export to a version-matchable Git upstream repo when possible.

    1. Prefer an existing local Git checkout in `search_roots` (e.g. ~/.cache/rsi-analysis/full_repos/vllm).
    2. If none exists locally and the target pins an explicit upstream ref (e.g. `v0.30.0`),
       shallow-clone that tag/commit into `~/.cache/rsi-analysis/upstream_repos/<engine>` unless offline.
    3. Gracefully fall back to `current_upstream` on any failure.
    """
    if current_upstream and _is_git_repo_root(current_upstream) and not _is_partial_clone_repo(current_upstream):
        return current_upstream
    roots = list(search_roots) if search_roots else default_upstream_search_roots()
    pair = discover_vllm_sources(target_path, search_roots=roots)
    if pair is not None and _is_git_repo_root(pair[1]) and not _is_partial_clone_repo(pair[1]):
        return pair[1]

    if os.getenv("RSI_OFFLINE_UPSTREAM", "").strip() == "1" or os.getenv("RSI_AUTO_FETCH_UPSTREAM", "").strip() == "0":
        return current_upstream

    pinned_refs = _extract_pinned_upstream_refs(target_path, target_commit) if target_commit else []
    if not pinned_refs:
        return current_upstream

    root = Path(target_path).resolve()
    engine_pkg = None
    if (root / "vllm_ascend" / "__init__.py").is_file() or "vllm-ascend" in root.name.lower() or "vllm_ascend" in root.name.lower():
        engine_pkg = "vllm"
    elif (root / "sglang_npu" / "__init__.py").is_file() or "sglang-npu" in root.name.lower():
        engine_pkg = "sglang"
    clone_url = _DEFAULT_UPSTREAM_URLS.get(engine_pkg or "")
    if not engine_pkg or not clone_url:
        return current_upstream

    dest = Path.home() / ".cache" / "rsi-analysis" / "upstream_repos" / engine_pkg
    try:
        if _is_git_repo_root(dest):
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        for pin in pinned_refs[:2]:
            if re.fullmatch(r"[0-9a-fA-F]{12,40}", pin):
                continue
            proc = subprocess.run(
                ["git", "clone", "--depth", "1", "--branch", pin, clone_url, str(dest)],
                capture_output=True, text=True, timeout=45,
            )
            if proc.returncode == 0 and _is_git_repo_root(dest):
                return dest
    except (OSError, subprocess.SubprocessError):
        pass
    return current_upstream


@contextmanager
def open_repository(path, revision=None, name="target", kind="auto"):
    source = Path(path).resolve()
    if not source.is_dir():
        raise ValueError(f"Source directory does not exist: {source}")
    # Ask Git instead of assuming .git is a directory; linked worktrees use a file.
    probe = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "--show-prefix"], capture_output=True, timeout=20,
    )
    bare = source.joinpath("HEAD").is_file() and source.joinpath("objects").is_dir()
    is_git_root = (probe.returncode == 0 and probe.stdout.strip() == b"") or bare
    if kind != "directory" and is_git_root:
        effective_rev = revision or _resolve_git_default_rev(source) or "HEAD"
        repo = Repository(source, effective_rev, name)
        yield repo
        return
    if revision is not None:
        raise ValueError("A source export has no Git refs. Omit --ref/--upstream-ref and use its directory snapshot.")
    if kind != "directory" and source.joinpath(".git").exists():
        raise ValueError("Git metadata exists but cannot be read; restore it or pass a clean source export")

    skipped = []
    excluded_directories = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".venv", "venv", "node_modules"}
    directory = tempfile.mkdtemp(prefix="rsi-source-")

    def _force_remove_readonly(func, fpath, _excinfo):
        try:
            os.chmod(fpath, stat.S_IWRITE)
            func(fpath)
        except OSError:
            pass

    try:
        snapshot = Path(directory)
        for current, directories, files in os.walk(source, followlinks=False):
            parent = Path(current)
            for entry in list(directories):
                candidate = parent / entry
                if entry in excluded_directories or candidate.is_symlink() or candidate == snapshot:
                    skipped.append(str(candidate.relative_to(source)))
                    directories.remove(entry)
            relative = parent.relative_to(source)
            destination = snapshot / relative
            destination.mkdir(parents=True, exist_ok=True)
            for entry in files:
                candidate = parent / entry
                if entry == ".git" or not stat.S_ISREG(candidate.lstat().st_mode):
                    skipped.append(str(candidate.relative_to(source)))
                    continue
                shutil.copy2(candidate, destination / entry)

        environment = dict(os.environ, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
        for variable in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_CONFIG_COUNT"):
            environment.pop(variable, None)

        def git(*args, input=None):
            result = subprocess.run(
                ["git", "-C", directory, "-c", "core.hooksPath=" + os.devnull, *args],
                input=input, capture_output=True, env=environment, timeout=60,
            )
            if result.returncode:
                raise ValueError(result.stderr.decode("utf-8", errors="replace").strip())
            return result.stdout.decode("ascii").strip()

        git("init", "-q", "--template=")
        # Exported tracked files can match .gitignore; include their current contents.
        git("add", "--all", "--force", "--", ".")
        tree = git("write-tree")
        environment.update({
            "GIT_AUTHOR_NAME": "RSI Snapshot", "GIT_COMMITTER_NAME": "RSI Snapshot",
            "GIT_AUTHOR_EMAIL": "snapshot@rsi.invalid", "GIT_COMMITTER_EMAIL": "snapshot@rsi.invalid",
            "GIT_AUTHOR_DATE": "2000-01-01T00:00:00Z", "GIT_COMMITTER_DATE": "2000-01-01T00:00:00Z",
        })
        commit = git("commit-tree", tree, input=b"RSI source directory snapshot\n")
        repo = Repository(directory, commit, name)
        repo.source_info = {
            "kind": "directory", "path": str(source), "snapshot_commit": commit,
            "content_tree": tree, "excluded_paths": sorted(skipped),
        }
        yield repo
    finally:
        shutil.rmtree(directory, onerror=_force_remove_readonly)


def python_definitions(tree, *, stub):
    """Describe source ownership and executable bodies without importing the project."""
    typing_names = {"typing", "typing_extensions"}
    module_names = set(typing_names)
    overload_names = {"overload"}
    for node in tree.body:
        if isinstance(node, ast.Import):
            module_names.update(alias.asname for alias in node.names if alias.name in typing_names and alias.asname)
        elif isinstance(node, ast.ImportFrom) and node.module in typing_names:
            overload_names.update(alias.asname or alias.name for alias in node.names if alias.name == "overload")

    definitions = {}

    def visit(node, owners=()):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            owners = (*owners, node.name)
            kind = "class" if isinstance(node, ast.ClassDef) else "implementation"
            body = node.body[1:] if ast.get_docstring(node, clean=False) is not None else node.body
            if any(
                isinstance(decorator, ast.Name) and decorator.id in overload_names
                or isinstance(decorator, ast.Attribute) and decorator.attr == "overload"
                and isinstance(decorator.value, ast.Name) and decorator.value.id in module_names
                for decorator in node.decorator_list
            ):
                kind = "overload"
            elif stub or kind == "implementation" and all(
                isinstance(statement, ast.Pass)
                or isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)
                and statement.value.value is Ellipsis
                for statement in body
            ):
                kind = "declaration"
            definitions[node.lineno] = {
                "qualified_name": ".".join(owners), "kind": kind,
                "body_line": body[0].lineno if body else node.lineno,
                "end_line": node.end_lineno,
            }
        for child in ast.iter_child_nodes(node):
            visit(child, owners)

    visit(tree)
    return definitions


class Repository:
    def __init__(self, path, revision, name="target"):
        self.name = name
        self.path = str(Path(path).resolve())
        if self.git("rev-parse", "--is-bare-repository").strip() == b"false":
            root = self.git("rev-parse", "--show-toplevel").rstrip(b"\r\n")
            self.path = root.decode("utf-8", errors="surrogateescape")
        self.commit = self.git("rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}")
        self.commit = self.commit.decode("ascii").strip()
        self.source_info = {"kind": "git", "path": self.path, "ref": revision, "commit": self.commit}
        self.files = set()
        for entry in self.git("ls-tree", "-rz", "--full-tree", self.commit).split(b"\0"):
            metadata, _, name = entry.partition(b"\t")
            if metadata.startswith(b"100"):
                self.files.add(name.decode("utf-8", errors="surrogateescape"))
        self.reads = {}

    def git(self, *args, allowed=(0,), stdout=subprocess.PIPE):
        result = subprocess.run(
            ["git", "--no-pager", "--no-replace-objects", "-C", self.path, *args],
            stdout=stdout,
            stderr=subprocess.PIPE,
            timeout=90,
        )
        if result.returncode not in allowed:
            detail = result.stderr.decode("utf-8", errors="replace").strip()
            raise ValueError(detail or f"git {args[0]} failed ({result.returncode})")
        return result.stdout

    def list_files(self, contains=""):
        needle = contains.casefold()
        paths = sorted(path for path in self.files if needle in path.casefold())
        return {"paths": paths[:50], "total": len(paths)}

    def search_code(self, query, prefix="", *, whole_word=False):
        if not query.strip() or len(query) > 160 or "\n" in query or "\r" in query:
            raise ValueError("Query must be a non-empty single line of at most 160 characters")
        # Use a literal pathspec and literal search to keep source text from becoming Git options.
        paths = [f":(top,literal){prefix}"] if prefix else []
        match_options = ["-w"] if whole_word else []
        hits = self.grep(query, ["-F", *match_options], paths, per_file=3)
        return self._search_results(hits)

    def find_definitions(self, symbol, prefix=""):
        """Find Python definitions, ranking executable bodies before declarations."""
        if not isinstance(symbol, str) or not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", symbol, re.ASCII):
            raise ValueError("Use a Python function, method or class name, optionally qualified by its owner")
        name = symbol.rsplit(".", 1)[-1]
        pattern = rf"^[[:space:]]*((async[[:space:]]+)?def|class)[[:space:]]+{name}([[:space:]]|\(|:|\[)"
        paths = [f":(top,literal){prefix}"] if prefix else []
        candidates = self._search_results(self.grep(pattern, ["-E"], paths, per_file=30))
        indexed = {}
        matches = []
        for hit in candidates["matches"]:
            path = hit["path"]
            if path not in indexed:
                indexed[path] = self._python_definitions(path)
            definitions = indexed[path]
            definition = definitions.get(hit["line"]) if definitions is not None else {
                "qualified_name": name, "kind": "unclassified",
            }
            if definition is None:
                continue
            qualified = definition["qualified_name"]
            if qualified == symbol or qualified.endswith("." + symbol):
                matches.append({**hit, **definition})
        order = {"implementation": 0, "class": 0, "unclassified": 1, "declaration": 2, "overload": 3}
        matches.sort(key=lambda hit: order[hit["kind"]])
        return {"matches": matches, "truncated": candidates["truncated"]}

    def _python_definitions(self, path):
        if not path.endswith((".py", ".pyi")):
            return None
        try:
            tree = ast.parse(self._source_text(path), filename=path)
        except (SyntaxError, ValueError):
            return None
        return python_definitions(tree, stub=path.endswith(".pyi"))

    def read_definition_window(self, definition, query, *, length):
        """Read around a handoff within a concrete Python implementation."""
        path = definition["path"]
        body_start, body_end = definition["body_line"], definition["end_line"]
        if query:
            lines = self._source_text(path).split("\n")
            focus = next((number for number, line in enumerate(lines[body_start - 1:body_end], body_start)
                          if query in line and not line.lstrip().startswith("#")), None)
            if focus is not None:
                start = max(body_start, min(focus - 10, body_end - length + 1))
                read = self.read_file(path, start, min(body_end, start + length - 1))
                return read, {"line": focus, "landmark": query}
        read = self.read_file(path, body_start, min(body_end, body_start + length - 1))
        return read, {"line": body_start, "landmark": None}

    @staticmethod
    def _search_results(hits):
        matches = []
        for hit in hits:
            if len(matches) == 30:
                return {"matches": matches, "truncated": True}
            matches.append(hit)
        return {"matches": matches, "truncated": False}

    def find_references(self, symbol, prefix=""):
        return self.search_code(symbol, prefix, whole_word=True)

    @cached_property
    def _grep_has_max_count(self):
        return b"max-count" in self.git("grep", "-h", allowed=(0, 129))

    def grep(self, query, options, paths, *, per_file):
        args = ["grep", "-I", "-n", "-z", "--no-color", "--full-name", "--no-textconv"]
        search = [*options, "-e", query, self.commit, "--", *paths]
        if self._grep_has_max_count:
            output = self.git(*args, "-m", str(per_file), *search, allowed=(0, 1))
            yield from self._grep_matches(output, per_file)
            return

        # Older Git emits every matching line. Keep that output off the Python heap.
        with TemporaryFile() as spool:
            self.git(*args, *search, allowed=(0, 1), stdout=spool)
            if spool.tell():
                with mmap.mmap(spool.fileno(), 0, access=mmap.ACCESS_READ) as output:
                    yield from self._grep_matches(output, per_file)

    def _grep_matches(self, output, per_file):
        counts = {}
        for match in re.finditer(rb"([^\x00]+)\x00([0-9]+)\x00([^\n]*)\n", output):
            path = match[1].split(b":", 1)[1].decode("utf-8", errors="surrogateescape")
            count = counts.get(path, 0)
            if path not in self.files or count >= per_file:
                continue
            counts[path] = count + 1
            preview = output[match.start(3):min(match.start(3) + 240, match.end(3))].rstrip(b"\r")
            yield {"path": path, "line": int(match[2]), "preview": preview.decode("utf-8", errors="replace")}

    def read_file(self, path, start=None, end=None, *, center=None):
        if path not in self.files:
            raise ValueError("Path is not a regular tracked file in the selected commit")
        if center is not None:
            if start is not None or end is not None or type(center) is not int or center < 1:
                raise ValueError("Use either a positive center line or an inclusive start/end range")
            start, end = max(1, center - 20), center + 20
        if type(start) is not int or type(end) is not int or not 1 <= start <= end:
            raise ValueError("Specify a positive center line, or 1-based inclusive start/end")
        end = min(end, start + 79)
        lines = self._source_text(path).split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        if (center or start) > len(lines):
            raise ValueError(f"Requested line is past the last line ({len(lines)})")
        if center is not None:
            end = min(end, len(lines))
            while start < end and sum(map(len, lines[start - 1:end])) > 16000:
                if center - start >= end - center:
                    start += 1
                else:
                    end -= 1
        selected = lines[start - 1:end]
        if sum(len(line) for line in selected) > 16000:
            raise ValueError("Selected range is too long; read a smaller range")
        read_id = f"{self.name}:R{len(self.reads) + 1}"
        source = {
            "path": path,
            "start": start,
            "end": start + len(selected) - 1,
            "lines": selected,
        }
        self.reads[read_id] = source
        next_start = source["end"] + 1 if source["end"] < len(lines) else None
        return {"read_id": read_id, "repo": self.name, "file_lines": len(lines), "next_start": next_start, **source}

    def _source_text(self, path):
        ref = f"{self.commit}:{path}"
        if int(self.git("cat-file", "-s", ref)) > 2 * 1024 * 1024:
            raise ValueError("File exceeds the 2 MiB source read limit")
        blob = self.git("cat-file", "blob", ref)
        if b"\0" in blob:
            raise ValueError("Path contains binary data")
        return blob.decode("utf-8", errors="replace").replace("\r\n", "\n")

    def cite(self, reference):
        if not isinstance(reference, dict) or set(reference) != {"read_id", "start", "end"}:
            raise ValueError("Evidence must contain exactly read_id, start and end")
        read_id, start, end = reference["read_id"], reference["start"], reference["end"]
        if not isinstance(read_id, str) or read_id not in self.reads:
            raise ValueError("Evidence must use a read_id returned by read_file")
        source = self.reads[read_id]
        if type(start) is not int or type(end) is not int or not (source["start"] <= start <= end <= source["end"]):
            raise ValueError(f"Evidence range is outside {read_id}: {source['path']} has readable lines "
                             f"{source['start']}..{source['end']} in this read")
        offset = start - source["start"]
        lines = source["lines"][offset:offset + end - start + 1]
        return {
            "repo": self.name, "commit": self.commit, "path": source["path"],
            "start": start, "end": end, "code": "\n".join(lines),
        }


class Comparison:
    def __init__(self, target, revision, *, previous_release=False):
        if target.source_info["kind"] != "git":
            raise ValueError("Comparisons require a Git repository with history")
        self.target = target
        self.mode = "release_to_release" if previous_release else "branch_from_merge_base"
        requested = target.git("rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}").decode("ascii").strip()
        if previous_release:
            base = requested
        else:
            try:
                base = target.git("merge-base", requested, target.commit).decode("ascii").strip()
            except ValueError:
                # Shallow PR checkouts may not reach a common ancestor beyond fetch depth;
                # fall back directly to the pinned base commit.
                base = requested
        self.baseline = Repository(target.path, base, "baseline")
        self.description = {"mode": self.mode, "requested_ref": revision, "requested_commit": requested,
                            "baseline_commit": base, "target_commit": target.commit}
        if not previous_release:
            self.description["merge_base"] = base
        raw_status = target.git("diff", "--no-renames", "--name-status", "-z", base, target.commit, "--")
        tokens = [tok.decode("utf-8", errors="surrogateescape") for tok in raw_status.split(b"\0") if tok]
        status_map = {"A": "added", "M": "modified", "D": "deleted", "T": "typechange", "C": "copied"}
        self.paths = []
        self.path_statuses = {}
        idx = 0
        while idx + 1 < len(tokens):
            code = tokens[idx][:1]
            path = tokens[idx + 1]
            self.paths.append(path)
            self.path_statuses[path] = status_map.get(code, "modified")
            idx += 2
        self.deleted_paths = [p for p in self.paths if self.path_statuses.get(p) == "deleted"]

    def list_changes(self, contains="", offset=0):
        if not isinstance(contains, str) or type(offset) is not int or offset < 0:
            raise ValueError("Use a path substring and a non-negative offset")
        matches = [path for path in self.paths if contains.casefold() in path.casefold()]
        return {"changed_paths": matches[offset:offset + 40], "count": len(matches)}

    def read_change(self, path, offset=0):
        if path not in self.paths or type(offset) is not int or offset < 0:
            raise ValueError("Use a changed path and a non-negative diff line offset")
        if path not in self.target.files and path not in self.baseline.files:
            raise ValueError("No regular source file on either side")
        for repo in (self.baseline, self.target):
            if path in repo.files and int(repo.git("cat-file", "-s", f"{repo.commit}:{path}")) > 2 * 1024 * 1024:
                raise ValueError("File exceeds the 2 MiB diff limit")
        patch = self.target.git("diff", "--no-ext-diff", "--no-textconv", "--no-color", "--no-renames",
                                self.baseline.commit, self.target.commit, "--", f":(top,literal){path}")
        lines = patch.decode("utf-8", errors="replace").splitlines()
        window = lines[offset:offset + 60]
        return {"path": path, "offset": offset, "lines": [line[:400] for line in window],
                "total_lines": len(lines), "next_offset": offset + 60 if offset + 60 < len(lines) else None}


class Sources:
    def __init__(self, target, upstream=None, baseline=None):
        self.repositories = {target.name: target}
        if upstream is not None:
            self.repositories[upstream.name] = upstream
        if baseline is not None:
            self.repositories[baseline.name] = baseline

    def cite(self, reference):
        if not isinstance(reference, dict) or not isinstance(reference.get("read_id"), str):
            raise ValueError("Evidence must contain a valid read_id")
        repo_name, _, _ = reference["read_id"].partition(":")
        if repo_name not in self.repositories:
            raise ValueError("Evidence must reference a loaded repository")
        if repo_name == "baseline":
            raise ValueError("Current behavior requires target or matching upstream evidence")
        return self.repositories[repo_name].cite(reference)
