"""Deterministic PR diff preprocessing, untouched-consumer discovery, and auto Map-Reduce sharding."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import PurePosixPath
from threading import Lock

from rsi_analysis.core.method_library import merge_method_proposals
from rsi_analysis.core.investigation_progress import evidence_sites as _sites, open_claim
from rsi_analysis.core.lifecycle import ALL_PHASES
from rsi_analysis.inputs.paths import SOURCE_EXTENSIONS, SOURCE_GLOBS, is_source_file, site_score
from rsi_analysis.inputs.pr_input import build_pr_verdict

_NON_PROD_DIRS = frozenset({
    "test", "tests", "docs", "doc", "benchmarks", "benchmark",
    "release_notes", "examples", "scripts", ".github", "recipes",
    "third_party", "vendor",
})
_NON_PROD_SUFFIXES = frozenset({".md", ".rst", ".txt", ".yaml", ".yml", ".json", ".toml", ".ini", ".cfg"})
_PATCH_SUFFIXES = frozenset({".patch", ".diff"})

_GENERIC_SYMBOLS = frozenset({
    "__init__", "__repr__", "__str__", "__call__", "__enter__", "__exit__",
    "forward", "execute", "update", "reset", "clear", "close", "build", "create",
    "config", "vllm_config", "model_config", "cache_config", "parallel_config",
    "device", "tensor", "output", "inputs", "kwargs", "return", "result",
    "metadata", "request", "requests", "logger", "logging", "warning", "assert",
})

_DEF_RE = re.compile(r"^[+-]\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]{5,})\b")
_ATTR_ASSIGN_RE = re.compile(r"^[+-]\s*self\.([A-Za-z_][A-Za-z0-9_]{6,})\s*(?::[^=]+)?=")
_ATTR_ACCESS_RE = re.compile(r"\.([a-z][a-z0-9_]{7,})\b")
_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def extract_changed_line_ranges(comparison, paths: list[str], *, pad: int = 15) -> dict[str, list[tuple[int, int]]]:
    """Return modified target-side line ranges (padded by ±pad) per changed file."""
    ranges: dict[str, list[tuple[int, int]]] = {}
    for path in paths:
        if not is_production_path(path):
            continue
        file_ranges: list[tuple[int, int]] = []
        offset = 0
        while offset is not None and offset < 2400:
            try:
                chunk = comparison.read_change(path, offset=offset)
            except (ValueError, KeyError, OSError):
                break
            for line in chunk.get("lines") or ():
                m = _HUNK_RE.match(line)
                if m:
                    start = int(m.group(1))
                    count = int(m.group(2)) if m.group(2) is not None else 1
                    file_ranges.append((max(1, start - pad), start + max(count, 1) + pad))
            offset = chunk.get("next_offset")
        if file_ranges:
            ranges[path] = file_ranges
    return ranges


def _in_ranges(line: int, ranges: list[tuple[int, int]]) -> bool:
    return any(lo <= line <= hi for lo, hi in ranges)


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


def extract_changed_symbols(comparison, paths: list[str], *, max_symbols: int = 16) -> list[str]:
    """Deterministically extract modified/added/removed definitions and attributes from PR diffs."""
    scores: Counter[str] = Counter()
    for path in paths:
        try:
            chunk1 = comparison.read_change(path, offset=0)
            lines = list(chunk1.get("lines") or [])
            if chunk1.get("next_offset"):
                chunk2 = comparison.read_change(path, offset=chunk1["next_offset"])
                lines.extend(chunk2.get("lines") or [])
        except (ValueError, KeyError, OSError):
            continue
        for line in lines:
            if not line or line.startswith(("+++", "---", "@@")):
                continue
            if not line.startswith(("+", "-")):
                continue
            m_def = _DEF_RE.match(line)
            if m_def:
                sym = m_def.group(1)
                if sym.lower() not in _GENERIC_SYMBOLS:
                    scores[sym] += 5
            m_attr = _ATTR_ASSIGN_RE.match(line)
            if m_attr:
                sym = m_attr.group(1)
                if sym.lower() not in _GENERIC_SYMBOLS:
                    scores[sym] += 4
            for m_acc in _ATTR_ACCESS_RE.finditer(line):
                sym = m_acc.group(1)
                if sym.lower() not in _GENERIC_SYMBOLS and "_" in sym:
                    scores[sym] += 1
    ranked = sorted(scores.items(), key=lambda item: (-item[1], -len(item[0]), item[0]))
    return [sym for sym, _ in ranked[:max_symbols]]


def find_untouched_consumers(
    repo,
    changed_set: set[str],
    symbols: list[str],
    *,
    changed_ranges: dict[str, list[tuple[int, int]]] | None = None,
    limit: int = 16,
) -> list[dict]:
    """Find untouched production consumers referencing changed symbols (including untouched functions inside large changed files)."""
    if not symbols:
        return []
    pattern = "|".join(re.escape(sym) for sym in symbols)
    compiled = [(sym, re.compile(r"\b" + re.escape(sym) + r"\b")) for sym in symbols]
    by_region: dict[tuple[str, int], dict] = {}
    for hit in repo.grep(pattern, ["-E"], SOURCE_GLOBS, per_file=10):
        path = hit["path"]
        line_no = int(hit["line"])
        if not is_production_path(path):
            continue
        if path in changed_set:
            if changed_ranges is None or _in_ranges(line_no, changed_ranges.get(path, [])):
                continue
        preview = hit["preview"].strip()
        if preview.startswith(("#", "//", "*")):
            continue
        matched = [sym for sym, rx in compiled if rx.search(preview)]
        if not matched:
            continue
        region_key = (path, line_no // 60 if path in changed_set else 0)
        slot = by_region.get(region_key)
        if slot is None:
            by_region[region_key] = {
                "path": path,
                "line": line_no,
                "same_file_untouched_region": path in changed_set,
                "matched_symbols": list(matched),
                "preview": preview[:160],
                "_score": len(matched) * 4 + site_score(hit) + (2 if path in changed_set else 0),
            }
        else:
            for sym in matched:
                if sym not in slot["matched_symbols"]:
                    slot["matched_symbols"].append(sym)
                    slot["_score"] += 3
    ranked = sorted(by_region.values(), key=lambda row: (-row["_score"], row["path"], row["line"]))
    return [
        {k: row[k] for k in ("path", "line", "same_file_untouched_region", "matched_symbols", "preview")}
        for row in ranked[:limit]
    ]


_WRAPPER_DIR_NAMES = frozenset({"python", "src", "srt", "v1"})


def _subsystem_key(path: str, depth: int = 2) -> str:
    parts = PurePosixPath(path).parts
    dirs = list(parts[:-1])
    if not dirs:
        return "root"
    meaningful = [d for d in dirs if d.lower() not in _WRAPPER_DIR_NAMES]
    if len(meaningful) >= depth:
        return "/".join(meaningful[:depth])
    if meaningful:
        return "/".join(meaningful)
    if len(dirs) >= depth:
        return "/".join(dirs[:depth])
    return "/".join(dirs)


def prune_scenario_disabled_pr_paths(
    repo,
    active_prod_paths: list[str],
    comparison,
    scenario: str | None,
) -> tuple[list[str], list[str]]:
    """Prune newly-added PR files exclusively gated by env switches disabled (=0/false) in scenario.

    Modified existing files are NEVER pruned. Newly-added files that reference any
    enabled env var are NEVER pruned. Newly-added helper modules/subpackages only
    imported by already-disabled newly-added files (or unreferenced by any active
    PR file) are transitively pruned so PR shards focus on the active deployment path.
    """
    if not scenario or not active_prod_paths or comparison is None:
        return list(active_prod_paths), []

    from rsi_analysis.inputs.paths import (
        extract_disabled_scenario_envs,
        extract_enabled_scenario_envs,
    )

    disabled_envs = set(extract_disabled_scenario_envs(scenario))
    if not disabled_envs:
        return list(active_prod_paths), []
    enabled_envs = set(extract_enabled_scenario_envs(scenario))

    statuses = getattr(comparison, "path_statuses", None) or {}
    added_paths = [p for p in active_prod_paths if statuses.get(p) in ("A", "added")]
    if not added_paths:
        return list(active_prod_paths), []

    def _read_text(path: str) -> str:
        try:
            if hasattr(repo, "_source_text"):
                return repo._source_text(path) or ""
            read = repo.read_file(path, 1, 400)
            return "\n".join(str(ln.get("text", "")) for ln in (read.get("lines") or []))
        except Exception:
            return ""

    texts = {p: _read_text(p) for p in active_prod_paths}

    def _env_gate_matches(txt: str, env_set: set[str], *, ignore_asserts: bool = False) -> set[str]:
        found = set()
        for raw_line in txt.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if ignore_asserts and line.startswith("assert "):
                continue
            for env in env_set:
                if env not in line:
                    continue
                if (
                    f'"{env}"' in line
                    or f"'{env}'" in line
                    or f"envs.{env}" in line
                    or f"environ[{env}" in line
                ):
                    found.add(env)
        return found

    # Step 1: Identify newly-added files directly gated by disabled env var(s).
    # A file is considered disabled if it has a non-assert gate reading a disabled
    # env var AND (either reads no enabled env var outside asserts, or has a
    # module-level gate assigning a flag from a disabled env var).
    disabled_set: set[str] = set()
    enabled_added: set[str] = set()
    for p in added_paths:
        txt = texts[p]
        if not txt:
            continue
        read_disabled = _env_gate_matches(txt, disabled_envs, ignore_asserts=True)
        read_enabled = _env_gate_matches(txt, enabled_envs, ignore_asserts=True)
        has_module_disabled_gate = any(
            not ln.startswith((" ", "\t", "#"))
            and "=" in ln
            and any((f'"{e}"' in ln or f"'{e}'" in ln or f"envs.{e}" in ln) for e in disabled_envs)
            for ln in txt.splitlines()[:60]
        )
        has_module_enabled_gate = any(
            not ln.startswith((" ", "\t", "#"))
            and "=" in ln
            and any((f'"{e}"' in ln or f"'{e}'" in ln or f"envs.{e}" in ln) for e in enabled_envs)
            for ln in txt.splitlines()[:60]
        )
        if (has_module_disabled_gate and not has_module_enabled_gate) or (read_disabled and not read_enabled):
            disabled_set.add(p)
        elif read_enabled:
            enabled_added.add(p)

    if not disabled_set:
        return list(active_prod_paths), []

    # Step 2: AST-based import mark-and-sweep from live roots (all modified existing
    # files + newly-added files reading enabled envs). Any newly-added Python module
    # or vendored subpackage unreachable via actual imports from live roots without
    # crossing disabled_set is pruned as inactive under this deployment scenario.
    import ast as _ast

    added_set = set(added_paths)
    live: set[str] = {p for p in active_prod_paths if p not in added_set} | enabled_added

    # Map dotted suffixes -> file paths for fast, exact import resolution.
    # e.g. "python/sglang/srt/layers/dcp/q_multimem.py" ->
    #   "q_multimem", "dcp.q_multimem", "layers.dcp.q_multimem", ...
    suffix_to_paths: dict[str, set[str]] = defaultdict(set)
    pkg_dir_to_init: dict[str, str] = {}
    for p in added_paths:
        if p in disabled_set or not p.endswith(".py"):
            continue
        pp = PurePosixPath(p)
        parts = list(pp.with_suffix("").parts)
        if parts and parts[-1] == "__init__":
            parts = parts[:-1]
            if parts:
                pkg_dir_to_init["/".join(parts)] = p
        for i in range(len(parts)):
            suffix = ".".join(parts[i:])
            if suffix:
                suffix_to_paths[suffix].add(p)

    def _imported_added_targets(src_path: str, src_text: str) -> set[str]:
        targets: set[str] = set()
        if not src_path.endswith(".py") or not src_text:
            return targets
        try:
            tree = _ast.parse(src_text)
        except SyntaxError:
            return targets
        src_parts = list(PurePosixPath(src_path).parent.parts)
        for node in _ast.walk(tree):
            if isinstance(node, _ast.Import):
                for alias in node.names:
                    name = alias.name
                    if name in suffix_to_paths:
                        targets.update(suffix_to_paths[name])
                    # Also check sub-suffixes for roots like python/sglang/...
                    segs = name.split(".")
                    for i in range(len(segs)):
                        sub = ".".join(segs[i:])
                        if sub in suffix_to_paths and len(segs) - i >= 2:
                            targets.update(suffix_to_paths[sub])
            elif isinstance(node, _ast.ImportFrom):
                mod = node.module or ""
                if node.level and node.level > 0:
                    up = node.level - 1
                    base_parts = src_parts[:-up] if up > 0 else list(src_parts)
                    rel_parts = base_parts + ([p for p in mod.split(".") if p] if mod else [])
                    cand_bases = [".".join(rel_parts)]
                    for alias in node.names:
                        if alias.name != "*":
                            cand_bases.append(".".join(rel_parts + [alias.name]))
                    for cb in cand_bases:
                        if cb in suffix_to_paths:
                            targets.update(suffix_to_paths[cb])
                else:
                    cands = [mod] if mod else []
                    for alias in node.names:
                        if alias.name != "*" and mod:
                            cands.append(f"{mod}.{alias.name}")
                    for cand in cands:
                        segs = cand.split(".")
                        for i in range(len(segs)):
                            sub = ".".join(segs[i:])
                            if sub in suffix_to_paths and (len(segs) - i >= 2 or len(segs) == 1):
                                targets.update(suffix_to_paths[sub])
        return targets

    frontier = list(live)
    while frontier:
        cur = frontier.pop()
        for target_p in _imported_added_targets(cur, texts.get(cur, "")):
            if target_p not in live and target_p not in disabled_set:
                live.add(target_p)
                frontier.append(target_p)

    # Keep non-Python newly-added files (e.g. .json configs/artifacts) unless they
    # live inside a newly-added subpackage whose __init__.py was pruned.
    for p in added_paths:
        if p in live or p in disabled_set or p.endswith(".py"):
            continue
        pp = PurePosixPath(p)
        in_dead_pkg = any(
            "/".join(pp.parts[:i]) in pkg_dir_to_init and pkg_dir_to_init["/".join(pp.parts[:i])] not in live
            for i in range(1, len(pp.parts))
        )
        if not in_dead_pkg:
            live.add(p)

    kept = [p for p in active_prod_paths if p in live]
    if not kept:
        return list(active_prod_paths), []
    pruned = [p for p in active_prod_paths if p not in live]
    return kept, pruned


def cluster_pr_paths(
    prod_paths: list[str],
    *,
    max_clusters: int = 4,
    max_files_per_shard: int = 6,
    deleted_paths: set[str] | list[str] | None = None,
) -> list[dict]:
    """Group active (non-deleted) production changed paths into balanced, subsystem-cohesive shards."""
    deleted_set = set(deleted_paths or ())
    active_paths = [p for p in prod_paths if p not in deleted_set]
    if not active_paths:
        active_paths = list(prod_paths)
    grouped: dict[str, list[str]] = defaultdict(list)
    for path in sorted(active_paths):
        grouped[_subsystem_key(path, depth=2)].append(path)

    # Scale per-cluster split threshold by cognitive budget (~max_files_per_shard),
    # while allowing moderate, cohesive depth-2 subsystems (<=20 files and <=1/6 of
    # a large multi-subsystem PR, e.g. a transport or speculative package) to stay
    # unified in one shard rather than splintering base/subclass files across shards.
    target_avg = (len(active_paths) + max(1, int(max_clusters)) - 1) // max(1, int(max_clusters))
    cap = max(2, int(max_files_per_shard), min(14, max(int(max_files_per_shard), (target_avg * 2) // 3)))
    cohesive_pkg_cap = (
        min(20, max(cap, len(active_paths) // 8))
        if len(grouped) >= 6 and max_clusters >= 6
        else cap
    )

    clusters: list[dict] = []
    for key, paths in sorted(grouped.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if len(paths) <= cohesive_pkg_cap:
            clusters.append({"name": key, "paths": paths, "roots": {key}})
            continue
        subgrouped: dict[str, list[str]] = defaultdict(list)
        for p in paths:
            subgrouped[_subsystem_key(p, depth=3)].append(p)
        for sub_key, sub_paths in sorted(subgrouped.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            if len(sub_paths) <= cap:
                clusters.append({"name": sub_key, "paths": sub_paths, "roots": {key}})
            else:
                n_chunks = (len(sub_paths) + cap - 1) // cap
                chunk_size = (len(sub_paths) + n_chunks - 1) // n_chunks
                for idx in range(0, len(sub_paths), chunk_size):
                    part_idx = idx // chunk_size + 1
                    clusters.append({
                        "name": f"{sub_key}#{part_idx}",
                        "paths": sub_paths[idx:idx + chunk_size],
                        "roots": {key},
                    })

    clusters.sort(key=lambda item: (-len(item["paths"]), item["name"]))
    soft_cap = max(cap + 4, target_avg + 6)
    # Consolidate into max_clusters, preferring sibling clusters sharing the same
    # depth-2 subsystem root before falling back to the globally smallest cluster.
    while len(clusters) > max_clusters:
        smallest = clusters.pop()
        sibling_candidates = [
            c for c in clusters
            if (c["roots"] & smallest["roots"]) and len(c["paths"]) + len(smallest["paths"]) <= soft_cap
        ]
        if sibling_candidates:
            target = min(sibling_candidates, key=lambda c: (len(c["paths"]), c["name"]))
        else:
            target = clusters[-1]
        target["name"] = f"{target['name']}+{smallest['name']}"
        target["paths"] = sorted(target["paths"] + smallest["paths"])
        target["roots"] = target["roots"] | smallest["roots"]
        clusters.sort(key=lambda item: (-len(item["paths"]), item["name"]))

    return [
        {"shard_id": f"shard_{idx}", "subsystem": item["name"], "paths": item["paths"]}
        for idx, item in enumerate(clusters, start=1)
    ]


def issue_scope(row):
    return tuple(" ".join(str(row.get("initial_" + key) or row.get(key) or "").split())
                 for key in ("question", "resource", "configuration"))


class IssueClaims:
    """Per-analysis registry. Never share snapshot-local read IDs across workers."""
    def __init__(self):
        self._lock = Lock()
        self._rows = {}

    def publish(self, shard, row):
        key = (shard, row["id"])
        scope = issue_scope(row)
        sites = _sites(row)
        claim = open_claim(row)
        with self._lock:
            # Suppress only a new repeat with no additional evidence. Let
            # independent decisions reach the merger, especially contradictions.
            if key not in self._rows and claim and sites:
                for (owner, local_id), peer in self._rows.items():
                    if owner != shard and peer["claim"] == claim and sites == peer["sites"]:
                        return {"owner": owner, "id": local_id}
            self._rows[key] = {"scope": scope, "claim": claim, "sites": sites, "status": row["status"]}

    def peers(self, shard):
        with self._lock:
            return [{"owner": owner, "id": iid, "question": row["scope"][0][:240],
                     "status": row["status"], "sites": sorted(row["sites"])[:3]}
                    for (owner, iid), row in self._rows.items() if owner != shard][-24:]


def _related_dispute(left, right):
    """Route a paraphrased open question and counterexample to ONE pending review.

    Require two independent overlapping source locations and a distinctive
    common phrase. This never promotes, refutes or scores either assertion.
    """
    if {left["status"], right["status"]} != {"open", "refuted"}:
        return False
    if left.get("shard_id") == right.get("shard_id"):
        return False
    common = {(repo, path) for repo, path, lo, hi in _sites(left)
              for repo2, path2, start, end in _sites(right)
              if (repo, path) == (repo2, path2) and lo <= end and start <= hi}
    if len(common) < 2:
        return False
    def phrases(row):
        tokens = re.findall(r"[\u4e00-\u9fff]|[a-z0-9_]+", issue_scope(row)[0].casefold())
        return {tuple(tokens[i:i + 12]) for i in range(len(tokens) - 11)}
    return bool(phrases(left) & phrases(right))


def merge_shard_reports(shard_reports: list[dict], *, comparison, pr_metadata: dict | None = None) -> dict:
    """Merge parallel shard reports into a single unified pr_diff report and pr_verdict."""
    merged_issues: list[dict] = []
    by_scope = {}
    owners = {}
    next_id = 1

    # In reports from older workers, several shards can own the same phase.
    # A positive result cannot hide an unexamined or blocked branch.
    phase_rank = {"not_applicable": 0, "checked": 1, "open": 2, "unexamined": 3, "blocked": 4}
    merged_coverage: dict[str, dict] = {}
    inspected_target: set[str] = set()
    inspected_upstream: set[str] = set()
    total_rounds = 0
    total_errors = 0
    total_transport_errors = 0
    total_repairs = 0
    total_assessments = 0
    usage_totals: Counter[str] = Counter()
    shard_summaries: list[dict] = []

    corrections, recovery_log = [], []
    for shard in shard_reports:
        shard_id = shard.get("shard_id", "shard")
        rep = shard["report"]
        for field, target in (("pending_corrections", corrections), ("recovery_log", recovery_log)):
            target.extend({**entry, "shard_id": shard_id} for entry in rep.get(field, []))
        total_rounds += int(rep.get("model_rounds") or 0)
        stats = rep.get("analysis_stats") or {}
        total_errors += int(stats.get("controller_errors") or 0)
        total_transport_errors += int(stats.get("transport_errors") or 0)
        total_repairs += int(stats.get("current_run_repair_calls") or 0)
        total_assessments += int(stats.get("current_run_assessment_calls") or 0)
        for k, v in ((rep.get("model_usage") or {}).get("current_run") or {}).items():
            if isinstance(v, (int, float)):
                usage_totals[k] += int(v)
        inspected_target.update((rep.get("inspected_sources") or {}).get("target") or [])
        inspected_upstream.update((rep.get("inspected_sources") or {}).get("upstream") or [])

        assigned = shard.get("required_phases")
        cov_by_phase = {
            cov.get("phase"): cov
            for cov in (rep.get("coverage") or [])
            if isinstance(cov, dict) and cov.get("phase") in ALL_PHASES
        }
        if assigned is not None:
            for ph in assigned:
                if ph not in ALL_PHASES:
                    continue
                owners.setdefault(ph, shard_id)
                cov = cov_by_phase.get(ph, {"phase": ph, "status": "unexamined"})
                prev = merged_coverage.get(ph)
                if prev is None:
                    merged_coverage[ph] = {**cov, "owner": shard_id}
                else:
                    new_rank = phase_rank.get(cov.get("status"), 3)
                    prev_rank = phase_rank.get(prev.get("status"), 3)
                    if new_rank > prev_rank:
                        merged_coverage[ph] = {**cov, "owner": shard_id}
                    elif new_rank == prev_rank == 1:
                        merged_ev = list(prev.get("evidence") or [])
                        for ref in cov.get("evidence") or []:
                            if ref not in merged_ev:
                                merged_ev.append(ref)
                        if merged_ev:
                            prev["evidence"] = merged_ev
            # Also fold in any dynamically promoted cross-cutting coverage reported by this shard.
            for ph, cov in cov_by_phase.items():
                if ph in assigned:
                    continue
                owners.setdefault(ph, shard_id)
                prev = merged_coverage.get(ph)
                if prev is None or phase_rank.get(cov.get("status"), 3) > phase_rank.get(prev.get("status"), 3):
                    merged_coverage[ph] = {**cov, "owner": shard_id}
        else:
            for ph, cov in cov_by_phase.items():
                prev = merged_coverage.get(ph)
                if prev is None or phase_rank.get(cov.get("status"), 3) > phase_rank.get(prev.get("status"), 3):
                    merged_coverage[ph] = {**cov, "owner": shard_id}

        for issue in rep.get("issues") or []:
            row = {**issue, "original_id": issue.get("id"), "shard_id": shard_id}
            scope = issue_scope(row)
            previous = by_scope.get(scope) if scope[0] else None
            if previous is None:
                related = [i for i in merged_issues if _related_dispute(i, row)]
                if len(related) == 1:
                    previous = related[0]
            if previous is not None:
                previous["contributors"].append(row)
                if previous["status"] != row["status"]:
                    # Neither ordering nor a higher confidence label resolves
                    # conflicting evidence. Keep both local records for review.
                    if row["status"] == "open" and previous["status"] != "open":
                        merged_id, contributors = previous["id"], previous["contributors"]
                        previous.clear()
                        previous.update(row, id=merged_id, contributors=contributors)
                    previous.update(status="open", requires_reconciliation=True)
                continue
            cloned = {**row, "id": f"I{next_id}", "contributors": [row]}
            by_scope[scope] = cloned
            next_id += 1
            merged_issues.append(cloned)

        shard_summaries.append({
            "shard_id": shard_id,
            "subsystem": shard.get("subsystem"),
            "paths": shard.get("paths") or [],
            "required_phases": assigned or [],
            "interruption_reason": rep.get("interruption_reason"),
            "untouched_consumers_count": len(shard.get("untouched_consumers") or []),
            "investigation_status": rep.get("investigation_status"),
            "rounds": rep.get("model_rounds"),
            "controller_errors": stats.get("controller_errors", 0),
            "pr_verdict": (rep.get("pr_verdict") or {}).get("decision"),
            "issues_discovered": len(rep.get("issues") or []),
        })

    counts = Counter(row.get("status") for row in merged_issues)
    first_rep = next((s["report"] for s in shard_reports if s["report"].get("commit")),
                     shard_reports[0]["report"] if shard_reports else {})
    all_converged = bool(shard_summaries) and all(
        s["investigation_status"] == "converged" for s in shard_summaries)
    coverage_rows = [
        merged_coverage.get(phase, {"phase": phase, "owner": owners.get(phase), "status": "unexamined"})
        for phase in ALL_PHASES
    ]
    gaps = [r["phase"] for r in coverage_rows if r.get("status") not in ("checked", "not_applicable")]
    unread = sorted({path for shard in shard_reports for path in shard.get("paths", [])
                     if path not in ((shard["report"].get("inspected_sources") or {}).get("target") or [])})
    complete = (all_converged and not corrections and not gaps and not unread and not counts["open"] and not counts["blocked"]
                and all(s["report"].get("review_status") != "partial" for s in shard_reports))
    report = {
        "commit": first_rep.get("commit"),
        "scope": first_rep.get("scope", "request_and_data_lifecycle"),
        "scenario_supplied": first_rep.get("scenario_supplied", False),
        "snapshots": first_rep.get("snapshots", {}),
        "source_inputs": first_rep.get("source_inputs", {}),
        "inspected_paths": sorted(inspected_target),
        "inspected_sources": {
            "target": sorted(inspected_target),
            **({"upstream": sorted(inspected_upstream)} if inspected_upstream else {}),
        },
        "source_coverage": {
            "target": {
                "files_read": len(inspected_target),
                "reviewed_phases": [c["phase"] for c in coverage_rows if c.get("status") == "checked"
                                    and any(e.get("repo", "target") == "target" for e in c.get("evidence", []))],
            },
            **(
                {"upstream": {"files_read": len(inspected_upstream), "reviewed_phases": [
                    c["phase"] for c in coverage_rows if c.get("status") == "checked"
                    and any(e.get("repo") == "upstream" for e in c.get("evidence", []))
                ]}}
                if inspected_upstream
                else {}
            ),
        },
        "model_rounds": total_rounds,
        "model_usage": {"current_run": dict(usage_totals)},
        "analysis_stats": {
            "current_run_model_calls": total_rounds,
            "controller_errors": total_errors,
            "transport_errors": total_transport_errors,
            "current_run_repair_calls": total_repairs,
            "current_run_assessment_calls": total_assessments,
        },
        "investigation_status": "converged" if all_converged else "partial",
        "review_status": "complete" if complete else "partial",
        "pending_corrections": corrections,
        "recovery_log": recovery_log,
        "investigation_mode": "pr_diff",
        "analysis_mode": comparison.mode,
        "comparison": comparison.description,
        "changed_paths": comparison.paths,
        "pr_sharding": {
            "enabled": True,
            "shard_count": len(shard_summaries),
            "shards": shard_summaries,
            "phase_owners": owners,
            "coverage_gaps": gaps,
            "unread_changed_paths": unread,
        },
        "coverage": coverage_rows,
        "issues": merged_issues,
        "issue_summary": {
            "discovered": len(merged_issues),
            "decided": counts["supported"] + counts["refuted"],
            "open": counts["open"],
            "supported": counts["supported"],
            "refuted": counts["refuted"],
            "blocked": counts["blocked"],
        },
        "findings": [
            {**row, "title": row.get("question"), "status": "runtime_unverified"}
            for row in merged_issues
            if row.get("status") == "supported"
        ],
        "open_questions": [
            row.get("question") for row in merged_issues if row.get("status") in ("open", "blocked")
        ],
        "method_proposals": merge_method_proposals(shard_reports),
    }
    if pr_metadata:
        report["pr_metadata"] = pr_metadata
    report["pr_verdict"] = build_pr_verdict(report)
    return report
