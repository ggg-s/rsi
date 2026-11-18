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
}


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
