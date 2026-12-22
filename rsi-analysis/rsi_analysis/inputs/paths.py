"""Locate source leads for request lifecycle and contract investigations."""

import re
from collections import defaultdict
from pathlib import PurePosixPath


SOURCE_EXTENSIONS = ("py", "c", "cc", "cpp", "h", "hpp", "cu", "rs", "go")
SOURCE_GLOBS = [f":(glob)**/*.{ext}" for ext in SOURCE_EXTENSIONS]
SIGNALS = {
    "submission": r"(enqueue|submit|launch|create_task|record_event|[a-z0-9_]+_async)[a-z0-9_]*[[:space:]]*\(",
    "release_or_reuse": r"(free|release|reclaim|recycle|reuse|evict|cancel|abort|preempt|put_back|deallocate)[a-z0-9_]*[[:space:]]*\(",
    "guard": r"wait_event|wait_stream|synchronize|is_set\(|ref_?count|refcnt|in_?flight|completion|fence|deferred_free",
}
RESOURCE = re.compile(r"block|slot|buffer|request|cache|handle|page", re.I)
DOMAIN = re.compile(r"schedul|engine|cache|connector|offload|transfer|allocator|worker", re.I)
LIFECYCLE_HINTS = {
    "entry": ("api_server", "entrypoint", "serving", "app.py", "main.py", "async_llm"),
    "configuration": ("platform", "config", "patch", "setup.py", "pyproject.toml"),
    "scheduling": ("scheduler", "engine/core.py", "request", "block_pool"),
    "execution": ("model_runner", "worker", "executor", "attention"),
    "data_transfer": ("connector", "kv_transfer", "kv_cache", "offload"),
    "completion_and_cleanup": ("output_processor", "stream", "finish", "abort", "cleanup", "block_pool"),
}

# These are navigation hints. The model must establish the actual contract and caller.
METHOD_SIGNALS = {
    "producer_consumer": r"valid_length|seq_len|block_table|slot_mapping|padding_mask|kv_layout",
    "ownership": r"ref_count|refcount|free_block|release_slot|evict_block",
    "event_ordering": r"wait_event|record_event|wait_stream|synchronize|in_flight",
    "state_transitions": r"preempt|abort_request|cancel_request|load_failed|retry_request|finish_reason",
    "participant_consistency": r"all_reduce|all_gather|broadcast|recv_tensor|send_tensor",
    "coordinate_and_scale_mapping": r"stride\(|storage_offset|data_ptr|ratio|scale_factor|chunk_size|group_size",
    "cursor_and_flow_conservation": r"watermark|hwm|num_computed|confirmed|partial|remaining|capacity",
    "symmetry_and_sibling_parity": r"headers\.get|raw_request|serialize|deserialize|acquire|release",
}

_GENERIC_STOP_TOKENS = frozenset({
    "host", "port", "model", "path", "true", "false", "none", "null", "auto",
    "export", "serve", "bash", "http", "https", "method", "policy", "size",
})


def extract_scenario_tokens(scenario):
    """Extract domain-agnostic config identifiers (CLI flags, ENV vars, JSON keys) from scenario text."""
    if not scenario:
        return []
    tokens = []
    seen = set()

    def _add(tok):
        norm = tok.strip().strip("-")
        if len(norm) < 4 or norm.lower() in _GENERIC_STOP_TOKENS or norm.isdigit():
            return
        if norm not in seen:
            seen.add(norm)
            tokens.append(norm)

    # 1. Environment variables: FOO_BAR=...
    for match in re.finditer(r"\b([A-Z][A-Z0-9_]{3,})\s*=", scenario):
        env_name = match.group(1)
        if not env_name.startswith(("OMP_", "LD_", "PATH")):
            _add(env_name)
    # 2. CLI long flags: --some-feature-flag -> some_feature_flag
    for match in re.finditer(r"--([a-zA-Z][a-zA-Z0-9_-]{3,})", scenario):
        flag = match.group(1)
        _add(flag.replace("-", "_"))
    # 3. Embedded JSON config keys: "enable_xyz": ...
    for match in re.finditer(r'"([a-zA-Z_][a-zA-Z0-9_]{3,})"\s*:', scenario):
        _add(match.group(1))
    return tokens[:32]


def scenario_leads(sources, scenario, limit=12):
    """Locate production source files handling explicit flags, env vars, or config keys in scenario."""
    from rsi_analysis.inputs.pr_sharding import is_production_path

    tokens = extract_scenario_tokens(scenario)
    if not tokens:
        return []
    escaped = [re.escape(tok) for tok in tokens]
    pattern = "|".join(escaped)
    compiled = [(tok, re.compile(re.escape(tok), re.I)) for tok in tokens]
    by_repo = {}
    seen_sites = set()
    for repo_name, repo in sources.repositories.items():
        if repo_name == "baseline":
            continue
        raw_hits = []
        token_files: dict[str, set[str]] = {}
        for hit in repo.grep(pattern, ["-E"], SOURCE_GLOBS, per_file=4):
            path = PurePosixPath(hit["path"])
            preview = hit["preview"].strip()
            if not is_source_file(path) or not is_production_path(hit["path"]) or preview.startswith(("#", "//", "*")):
                continue
            matched = [tok for tok, rx in compiled if rx.search(preview)]
            if not matched:
                continue
            for tok in matched:
                token_files.setdefault(tok, set()).add(hit["path"])
            raw_hits.append((hit, matched, preview))
        repo_scored = []
        for hit, matched, preview in raw_hits:
            # Prefer feature-specific tokens (low document frequency) over ubiquitous
            # identifiers like block_size/quantization that match hundreds of files.
            matched_sorted = sorted(matched, key=lambda t: (len(token_files.get(t, ())), t))
            site_key = (repo_name, hit["path"], matched_sorted[0])
            if site_key in seen_sites:
                continue
            seen_sites.add(site_key)
            specificity = sum(
                6 if len(token_files.get(t, ())) <= 12 else (3 if len(token_files.get(t, ())) <= 40 else 1)
                for t in matched_sorted
            )
            score = specificity + site_score(hit) + (2 if repo_name == "target" else 1)
            repo_scored.append((score, {
                "repo": repo_name,
                "path": hit["path"],
                "line": hit["line"],
                "matched_tokens": matched_sorted[:3],
                "preview": preview[:160],
            }))
        repo_scored.sort(key=lambda item: (-item[0], item[1]["repo"], item[1]["path"], item[1]["line"]))
        if repo_scored:
            by_repo[repo_name] = repo_scored
    if not by_repo:
        return []
    if len(by_repo) == 1:
        only = next(iter(by_repo.values()))
        return [entry for _, entry in only[:limit]]
    # Ensure both target and upstream get fair representation in joint-runtime audits.
    per_repo_min = max(1, limit // len(by_repo))
    selected = []
    remainder = []
    for repo_scored in by_repo.values():
        selected.extend(repo_scored[:per_repo_min])
        remainder.extend(repo_scored[per_repo_min:])
    remainder.sort(key=lambda item: (-item[0], item[1]["repo"], item[1]["path"], item[1]["line"]))
    selected.extend(remainder[:max(0, limit - len(selected))])
    selected.sort(key=lambda item: (-item[0], item[1]["repo"], item[1]["path"], item[1]["line"]))
    return [entry for _, entry in selected[:limit]]


_TOPOLOGY_LEAD_PATTERNS = {
    "cross_replica_sync": (
        r"def[[:space:]]+(dummy_run|_dummy_run|execute_dummy_batch|run_batch)|"
        r"all_reduce|all_gather|all_to_all|dp_metadata|data_parallel_size|dp_attention"
    ),
    "execution_mode_parity": (
        r"class[[:space:]]+(ACLGraphWrapper|CUDAGraphWrapper|CudaGraphRunner|NpuGraphRunner)|"
        r"FULL_DECODE_ONLY|@support_torch_compile|@triton\.jit"
    ),
    "async_step_handoff": (
        r"use_async_scheduling|enable_overlap_schedule|_skip_drafting|_prepare_input_ids|"
        r"handle_preemptions|_flush_and_sync_all|process_batch_result_decode"
    ),
}


def topology_leads(sources, active_cc_phases, limit=12):
    """Locate worker/model_runner/graph/collective anchor files for activated cross-cutting dimensions."""
    phases = [p for p in (active_cc_phases or ()) if p in _TOPOLOGY_LEAD_PATTERNS]
    if not phases:
        return {}
    out = {}
    per_dim = max(3, limit // len(phases))
    for dim in phases:
        pat = _TOPOLOGY_LEAD_PATTERNS[dim]
        scored = []
        seen = set()
        for repo_name, repo in sources.repositories.items():
            if repo_name == "baseline":
                continue
            for hit in repo.grep(pat, ["-E"], SOURCE_GLOBS, per_file=2):
                path = PurePosixPath(hit["path"])
                preview = hit["preview"].strip()
                if not is_source_file(path) or preview.startswith(("#", "//", "*")):
                    continue
                key = (repo_name, hit["path"])
                if key in seen:
                    continue
                seen.add(key)
                score = site_score(hit) + (3 if repo_name == "target" else 1)
                if any(k in hit["path"].lower() for k in ("model_runner", "acl_graph", "speculator", "worker")):
                    score += 4
                scored.append((score, {
                    "repo": repo_name,
                    "path": hit["path"],
                    "line": hit["line"],
                    "preview": preview[:160],
                }))
        scored.sort(key=lambda item: (-item[0], item[1]["repo"], item[1]["path"], item[1]["line"]))
        if scored:
            out[dim] = [entry for _, entry in scored[:per_dim]]
    return out


_LOG_PATH_LINE_RE = re.compile(
    r"(?:File\s+['\"]([^'\"]+\.(?:py|cpp|cc|cu|h|hpp))['\"](?:,\s*line\s+(\d+))?|"
    r"([A-Za-z0-9_./-]+\.(?:py|cpp|cc|cu|h|hpp))(?::(\d+))?)"
)


def symptom_leads(sources, symptom, limit=12):
    """Extract file/line anchors directly from runtime logs, tracebacks, or incident descriptions."""
    if not symptom:
        return []
    raw_hits = []
    for m in _LOG_PATH_LINE_RE.finditer(str(symptom)):
        raw_path = (m.group(1) or m.group(3) or "").replace("\\", "/")
        raw_line = m.group(2) or m.group(4)
        if not raw_path:
            continue
        line_no = int(raw_line) if raw_line and raw_line.isdigit() else None
        raw_hits.append((raw_path, line_no))

    leads = []
    seen = set()
    for raw_path, line_no in raw_hits:
        tail_parts = [p for p in raw_path.split("/") if p]
        for repo_name, repo in sources.repositories.items():
            if repo_name == "baseline":
                continue
            matched_path = None
            if raw_path in repo.files:
                matched_path = raw_path
            else:
                # Match longest suffix of a container/host path (e.g. /workspace/.../vllm_ascend/foo.py)
                for cut in range(len(tail_parts)):
                    cand = "/".join(tail_parts[cut:])
                    if cand in repo.files:
                        matched_path = cand
                        break
            if matched_path:
                key = (repo_name, matched_path, line_no)
                if key not in seen:
                    seen.add(key)
                    leads.append({
                        "repo": repo_name,
                        "path": matched_path,
                        **({"line": line_no} if line_no is not None else {}),
                        "source": "symptom_log",
                    })
                    if len(leads) >= limit:
                        return leads
    return leads


def contract_leads(repo, changed=()):
    patterns = {method: re.compile(pattern, re.I) for method, pattern in METHOD_SIGNALS.items()}
    best = {method: {} for method in patterns}
    for hit in repo.grep("|".join(METHOD_SIGNALS.values()), ["-E", "-i"], SOURCE_GLOBS, per_file=12):
        path = hit["path"]
        if not is_source_file(PurePosixPath(path)) or hit["preview"].lstrip().startswith(("#", "//", "*")):
            continue
        for method, pattern in patterns.items():
            if pattern.search(hit["preview"]):
                score = 4 * (path in changed) + site_score(hit)
                previous = best[method].get(path)
                if previous is None or score > previous[0]:
                    best[method][path] = (score, hit)
    return {
        method: [hit for _, hit in sorted(sites.values(), key=lambda entry: (-entry[0], entry[1]["path"]))[:3]]
        for method, sites in best.items() if sites
    }


def is_source_file(path):
    if {"test", "tests", "benchmarks", "third_party", "vendor"}.intersection(path.parts):
        return False
    return not path.name.startswith("test_")


def site_score(hit):
    return 2 * bool(RESOURCE.search(hit["preview"])) + bool(DOMAIN.search(hit["path"]))


def pair_score(submission, release, changed):
    both_names = [set(RESOURCE.findall(hit["preview"].lower())) for hit in (submission, release)]
    score = site_score(submission) + site_score(release) + 4 * bool(both_names[0] & both_names[1])
    score += 4 * sum(event["path"] in changed for event in (submission, release))
    if submission["path"] == release["path"]:
        score += 4
        if abs(submission["line"] - release["line"]) <= 160:
            score += 2
    return score


def lifecycle_hints(repo, changed=()):
    hints = {}
    paths = []
    for path in sorted(repo.files):
        name = PurePosixPath(path)
        if name.suffix[1:] in (*SOURCE_EXTENSIONS, "toml") and is_source_file(name):
            paths.append((path, path.lower(), name.name.lower()))
    for kind, terms in LIFECYCLE_HINTS.items():
        matches = []
        for path, lower_path, basename in paths:
            score = sum(2 if term in basename else 1 for term in terms if term in lower_path)
            if score:
                matches.append((score + 3 * (path in changed), path))
        matches.sort(key=lambda entry: (-entry[0], len(entry[1]), entry[1]))
        hints[kind] = [path for _, path in matches[:4]]
    return hints


def plan_paths(repo, changed=()):
    def branch_priority(hit):
        return site_score(hit) + 4 * (hit["path"] in changed)

    by_role = {}
    for role, pattern in SIGNALS.items():
        by_directory = defaultdict(list)
        for hit in repo.grep(pattern, ["-E", "-i"], SOURCE_GLOBS, per_file=8):
            path = PurePosixPath(hit["path"])
            if is_source_file(path) and not hit["preview"].lstrip().startswith(("#", "//", "*")):
                by_directory[str(path.parent)].append(hit)
        by_role[role] = by_directory

    pairs = []
    for directory, submissions in by_role["submission"].items():
        releases = by_role["release_or_reuse"].get(directory, [])
        if not releases:
            continue
        submissions = sorted(submissions, key=branch_priority, reverse=True)[:24]
        releases = sorted(releases, key=branch_priority, reverse=True)[:24]
        combinations = (
            (pair_score(submission, release, changed), submission, release)
            for submission in submissions for release in releases
            if (submission["path"], submission["line"]) != (release["path"], release["line"])
        )
        best = max(combinations, key=lambda pair: pair[0], default=None)
        if best:
            score, submission, release = best
            guards = [
                guard for guard in by_role["guard"].get(directory, [])
                if guard["path"] in (submission["path"], release["path"])
            ]
            guards.sort(key=lambda guard: min(
                abs(guard["line"] - event["line"])
                for event in (submission, release) if event["path"] == guard["path"]
            ))
            pairs.append((score, submission, release, guards[:3]))

    pairs.sort(key=lambda pair: pair[0], reverse=True)
    return [
        {"id": f"P{index}", "submission": submission, "release_or_reuse": release, "guard_leads": guards}
        for index, (_, submission, release, guards) in enumerate(pairs[:3], 1)
    ]


def initial_reads(repo, candidates, leads=None, changed=()):
    reads = []
    hits = [candidates[0][role] for role in ("submission", "release_or_reuse")] if candidates else []
    first_per_method = [sites[0] for sites in (leads or {}).values() if sites]
    hits.extend(sorted(first_per_method, key=lambda hit: hit["path"] not in changed))
    for hit in hits:
        if any(read["path"] == hit["path"] and read["start"] <= hit["line"] <= read["end"] for read in reads):
            continue
        start, end = max(1, hit["line"] - 10), hit["line"] + 14
        try:
            reads.append(repo.read_file(hit["path"], start, end))
        except ValueError:
            # The location remains a search lead if the source window is unavailable.
            continue
        if len(reads) == 3:
            break
    return reads
