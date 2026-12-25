"""Full-Repo Multi-Agent Blind Audit (Stage 1 Scout -> Stage 2 Parallel Workers -> Stage 3 Merger & Critic).

Enables zero-scenario, zero-diff blind auditing of large repositories (2,000+ files) by:
1. Deterministically scouting production files into cohesive, risk-ranked subsystem task cards
   (no hardcoded repo names, no manual --scenario required).
2. Fanning out parallel short-context Worker agents reusing the core `analyze()` engine,
   `methods.json`, and strict source-evidence protocol.
3. Merging & deduplicating findings across subsystems, with an optional independent Critic pass
   to cross-check seams and guard against false positives.
"""

from __future__ import annotations

import copy
import json
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import PurePosixPath
from threading import Lock
from typing import Any, Callable

from rsi_analysis.core.method_library import merge_method_proposals
from rsi_analysis.core.lifecycle import (
    CROSS_CUTTING_PHASES, LIFECYCLE_PHASES, active_cross_cutting_phases, phase_guide,
)
from rsi_analysis.core.static_facts import extract_pr_static_facts
from rsi_analysis.inputs.paths import LIFECYCLE_HINTS, site_score
from rsi_analysis.inputs.pr_input import build_pr_verdict, effective_issue_status
from rsi_analysis.inputs.pr_sharding import IssueClaims, _subsystem_key, is_production_path, issue_scope

_HIGH_RISK_SUBSYSTEM_KEYWORDS: tuple[tuple[str, int, str], ...] = (
    ("schedul", 6, "request scheduling, preemption, and admission accounting"),
    ("cache", 6, "KV/host cache allocation, eviction, prefix matching, and ref-counting"),
    ("disaggregat", 6, "prefill/decode KV transfer handoff, async queues, and abort cleanup"),
    ("distributed", 6, "multi-rank collective sync (DP/TP/PP/EP) and IPC broadcast"),
    ("comm", 5, "collective communication and cross-rank synchronization"),
    ("worker", 5, "model runner execution, dummy_run parity, and graph capture/replay"),
    ("attention", 5, "attention metadata, sliding-window/MLA layout, and kernel dispatch"),
    ("spec_decode", 5, "speculative decoding token handoff, padding, and draft/target parity"),
    ("moe", 5, "MoE token dispatch/combine, EP routing, and capacity thresholds"),
    ("compil", 4, "torch.compile / CUDA/ACL graph capture, static buffers, and weak refs"),
    ("manager", 4, "engine/tokenizer/request lifecycle management and async cancellation"),
    ("core", 4, "core execution loop, state transitions, and resource lifecycle"),
)


_PERSPECTIVES: tuple[tuple[str, str], ...] = (
    ("mode_differential", "compare behavior across execution modes, parallel ranks, and configs"),
    ("invariant_check", "verify conservation of capacities, counts, offsets, and ownership invariants"),
    ("exception_cleanup", "trace cancellation, timeout, preemption, and partial-failure cleanup"),
    ("backward_sink", "trace backward from dangerous sinks (OOB, div-by-zero, free, collective) to callers"),
    ("forward_trace", "trace data and state transitions forward from ingress/producer to consumer"),
    ("open_exploration", "look for anomalous behavior outside standard method checklists"),
)


def _select_perspective(subsystem: str, phases: list[str], focus_files: list[str]) -> tuple[str, str]:
    """Deterministically assign a complementary investigation perspective to avoid homogeneous blind spots."""
    blob = (subsystem + " " + " ".join(phases) + " " + " ".join(focus_files[:6])).lower()
    if any(k in blob for k in ("cross_replica_sync", "execution_mode_parity", "distributed", "comm", "moe", "graph")):
        return _PERSPECTIVES[0]
    if any(k in blob for k in ("csrc", "kernel", "triton", "tiling", ".cpp", ".cu")):
        return _PERSPECTIVES[3]
    if any(k in blob for k in ("response_cleanup", "cancel", "abort", "disaggregat", "async")):
        return _PERSPECTIVES[2]
    if any(k in blob for k in ("cache", "block", "kv_transfer", "pool", "memory")):
        return _PERSPECTIVES[1]
    return _PERSPECTIVES[4]


def _path_risk_score(path: str) -> int:
    return int(site_score({"path": path, "preview": path}))


def _subsystem_risk_profile(subsystem: str, paths: list[str]) -> tuple[int, list[str]]:
    """Compute a deterministic stability risk score and focus themes for a subsystem."""
    blob = (subsystem + " " + " ".join(paths[:30])).lower()
    score = 0
    themes: list[str] = []
    for kw, weight, desc in _HIGH_RISK_SUBSYSTEM_KEYWORDS:
        if kw in blob:
            score += weight
            if desc not in themes:
                themes.append(desc)
    # Add path-level structural signals from existing site_score
    top_file_scores = sorted((_path_risk_score(p) for p in paths), reverse=True)[:8]
    score += sum(top_file_scores)
    if not themes:
        themes.append("state transitions, resource ownership, error/cleanup paths, and caller contracts")
    return score, themes[:3]


_PHASE_HINTS = {
    "ingress": ("tokenizer", "ingress", *LIFECYCLE_HINTS["entry"]),
    "scheduling": LIFECYCLE_HINTS["scheduling"],
    "prefill": ("prefill", "prompt", "attention", "model_runner", "kernel", "kernels", "quant", "activation"),
    "kv_transfer": ("disaggregat", "mooncake", "transfer", *LIFECYCLE_HINTS["data_transfer"]),
    "decode": ("decode", "sampler", "moe", "dispatcher", "speculative", *LIFECYCLE_HINTS["execution"]),
    "response_cleanup": ("cancel", "response", "parser", "metrics", "detokeniz", *LIFECYCLE_HINTS["completion_and_cleanup"]),
}


# The producer checks each outgoing edge. Consumers audit their own local
# handling; cancellation can enter cleanup before the normal path completes.
_OUTGOING = {
    "ingress": ("scheduling", "response_cleanup"),
    "scheduling": ("prefill", "decode", "response_cleanup"),
    "prefill": ("kv_transfer", "decode", "response_cleanup"),
    "kv_transfer": ("decode", "response_cleanup"),
    "decode": ("scheduling", "response_cleanup"),
    "response_cleanup": ("scheduling",),
}


_ENTRY_STEMS = {
    "ingress": ("api_server", "serving", "tokenizer", "input_processor", "async_llm", "platform"),
    "scheduling": ("scheduler", "recompute_scheduler", "async_scheduler"),
    "prefill": ("prefill", "prefill_worker", "prefill_scheduler", "attention"),
    "kv_transfer": ("kv_transfer", "mooncake_connector", "kv_connector", "kv_cache_manager", "transfer_engine", "conn"),
    "decode": ("decode", "gpu_model_runner", "model_runner", "model_runner_v1", "sampler"),
    "response_cleanup": ("output_processor", "cleanup", "abort", "block_pool", "output"),
}


def _affinity(phase, path):
    path = path.lower()
    source = PurePosixPath(path)
    if "config" in source.parts or "configs" in source.parts:
        return 0
    stem = source.stem
    if stem in _ENTRY_STEMS[phase]:
        return 20 - _ENTRY_STEMS[phase].index(stem)
    tokens = {tok for part in source.with_suffix("").parts for tok in part.split("_") if tok}
    stem_tokens = {tok for tok in stem.split("_") if tok}
    terms = _PHASE_HINTS[phase]
    score = 0
    for term in terms:
        if "_" in term:
            if term in stem:
                score += 3
            elif term in path:
                score += 2
        else:
            if any(tok == term or tok.startswith(term) and len(term) >= 5 for tok in stem_tokens):
                score += 3
            elif any(tok == term or tok.startswith(term) and len(term) >= 5 for tok in tokens):
                score += 2
    return score


def assign_pr_phases(clusters):
    """Assign every PR shard a nonempty phase lens without capping shard count at 9.

    - All 9 phases in ``ALL_PHASES`` receive a primary owner across ``clusters``
      (disjoint when ``len(clusters) <= 9``).
    - When ``len(clusters) > 9``, additional shards receive their highest-affinity
      lifecycle phase plus any cross-cutting invariant signaled by their own paths,
      so arbitrarily large PRs can split into fine-grained cohesive shards without
      starving or mislabeling trailing shards.
    """
    phases = [*LIFECYCLE_PHASES, *CROSS_CUTTING_PHASES]
    if len(clusters) < 1:
        raise ValueError("Expected at least one PR shard")
    owners = {}
    for card in clusters:
        card["required_phases"] = []
    scores = {}
    for card in clusters:
        signals = active_cross_cutting_phases(changed_paths=card["paths"])
        for phase in phases:
            if phase in LIFECYCLE_PHASES:
                affs = sorted((_affinity(phase, path) for path in card["paths"]), reverse=True)
                scores[phase, card["shard_id"]] = (affs[0] * 3 + sum(affs[1:4])) if affs else 0
            else:
                scores[phase, card["shard_id"]] = int(phase in signals)
    priority = sorted(phases, key=lambda p: -max(scores[p, c["shard_id"]] for c in clusters))
    for phase in priority:
        free = [c for c in clusters if not c["required_phases"]]
        if len(clusters) <= len(phases):
            choices = free if len(free) == len(phases) - len(owners) else clusters
        else:
            choices = free if free else clusters
        card = min(choices, key=lambda c: (
            -scores[phase, c["shard_id"]], len(c["required_phases"]), c["shard_id"]))
        card["required_phases"].append(phase)
        owners[phase] = card["shard_id"]

    # For large PRs with >9 shards, ensure every shard has a concrete lifecycle
    # lens matching its code (even if Pass 1 only gave it a cross-cutting phase),
    # plus up to one local cross-cutting signal from its own changed paths.
    lifecycle_order = list(LIFECYCLE_PHASES)
    default_compute_tiebreak = ["prefill", "decode", "scheduling", "kv_transfer", "response_cleanup", "ingress"]
    for card in clusters:
        sid = card["shard_id"]
        has_lifecycle = any(p in LIFECYCLE_PHASES for p in card["required_phases"])
        if not card["required_phases"] or (len(clusters) > len(phases) and not has_lifecycle):
            best_lp = max(
                lifecycle_order,
                key=lambda p: (scores[p, sid], -default_compute_tiebreak.index(p)),
            )
            if best_lp not in card["required_phases"]:
                card["required_phases"].insert(0, best_lp)
        if len(clusters) > len(phases):
            for cc in CROSS_CUTTING_PHASES:
                if scores[cc, sid] > 0 and cc not in card["required_phases"] and len(card["required_phases"]) < 2:
                    card["required_phases"].append(cc)

    for card in clusters:
        card["required_phases"].sort(key=phases.index)
        card["phase_owners"] = owners
        card["boundary_paths"] = {c["shard_id"]: c["paths"] for c in clusters if c is not card}


def plan_swarm_dispatch(
    repo,
    *,
    upstream=None,
    scenario: str | None = None,
    symptom: str | None = None,
    symptom_log: Any = None,
    lead_paths: tuple[str, ...] | list[str] = (),
    upstream_lead_paths: tuple[str, ...] | list[str] = (),
    mode: str = "auto",
    max_shards: int | None = None,
    workers: int | None = None,
) -> dict[str, Any]:
    """Deterministically decide single-agent vs multi-agent dispatch, shard limit, and worker concurrency."""
    prod_paths = [
        p for p in (getattr(repo, "files", ()) or ())
        if isinstance(p, str) and is_production_path(p)
    ]
    upstream_prod_paths = [
        p for p in (getattr(upstream, "files", ()) or ())
        if isinstance(p, str) and is_production_path(p)
    ] if upstream is not None else []
    subsystems = sorted({_subsystem_key(p) for p in prod_paths})
    upstream_subsystems = sorted({_subsystem_key(p) for p in upstream_prod_paths})
    lead_subsystems = sorted({
        _subsystem_key(p)
        for p in lead_paths
        if isinstance(p, str) and is_production_path(p)
    })
    upstream_lead_subsystems = sorted({
        f"upstream:{_subsystem_key(p)}"
        for p in upstream_lead_paths
        if isinstance(p, str) and is_production_path(p)
    })
    combined_lead_subsystems = lead_subsystems + upstream_lead_subsystems
    total_subsystems = len(subsystems) + len(upstream_subsystems)

    total_prod = len(prod_paths) + len(upstream_prod_paths)
    if max_shards and max_shards > 0:
        shard_limit = int(max_shards)
    elif len(prod_paths) <= 60:
        shard_limit = 3
    elif len(prod_paths) <= 250:
        shard_limit = 5
    elif len(prod_paths) <= 350:
        shard_limit = 8
    else:
        # Large repositories scale dynamically with subsystem breadth and file volume
        # instead of clamping at 8 shards; worker concurrency stays bounded separately.
        shard_limit = max(8, min(max(total_subsystems, total_prod // 35), (total_prod + 44) // 45))
    if upstream_subsystems and not (max_shards and max_shards > 0) and shard_limit < 6:
        shard_limit = max(shard_limit, min(6, shard_limit + 1))
    # Giant subsystems can sub-partition at depth 3 when shard budget exceeds depth-2 count.
    effective_capacity = max(total_subsystems, (total_prod + 9) // 10) if total_prod > 350 or (max_shards and max_shards > total_subsystems) else total_subsystems
    if effective_capacity:
        shard_limit = max(1, min(shard_limit, effective_capacity))

    if workers and workers > 0:
        worker_limit = int(workers)
    else:
        worker_limit = max(1, min(shard_limit, 4))

    norm_mode = (mode or "auto").strip().lower()
    if norm_mode == "off":
        use_swarm, reason = False, "disabled_by_flag"
    elif norm_mode == "on":
        use_swarm, reason = True, "forced_by_flag"
    elif symptom or symptom_log:
        if len(combined_lead_subsystems) >= 2:
            use_swarm, reason = True, "auto_incident_multi_subsystem"
        else:
            use_swarm, reason = False, "auto_incident_focused"
    elif scenario:
        if len(combined_lead_subsystems) >= 2:
            use_swarm, reason = True, "auto_scenario_multi_subsystem"
        else:
            use_swarm, reason = False, "auto_scenario_focused"
    else:
        if len(prod_paths) >= 15 and len(subsystems) >= 2:
            use_swarm, reason = True, "auto_full_repo_blind"
        else:
            use_swarm, reason = False, "auto_small_repo"

    return {
        "use_swarm": use_swarm,
        "reason": reason,
        "max_shards": shard_limit,
        "workers": worker_limit,
        "prod_files": len(prod_paths),
        "upstream_prod_files": len(upstream_prod_paths),
        "subsystems": len(subsystems),
        "upstream_subsystems": len(upstream_subsystems),
        "lead_subsystems": lead_subsystems,
        "upstream_lead_subsystems": upstream_lead_subsystems,
    }


def scout_repo_subsystems(
    repo,
    *,
    max_shards=5,
    max_files_per_shard=10,
    upstream=None,
    scenario: str | None = None,
    symptom: str | None = None,
    lead_paths: tuple[str, ...] | list[str] = (),
    upstream_lead_paths: tuple[str, ...] | list[str] = (),
):
    """Assign every lifecycle obligation once, even with fewer slots than stages.

    When an upstream engine repository is supplied alongside a plugin target repo,
    automatically allocates joint upstream engine shard(s) so active upstream
    subsystems (e.g. scheduler, KV offload/cache) and their plugin boundaries are
    audited as one unified runtime.
    """
    repo = _shared_snapshot(repo)
    upstream = _shared_snapshot(upstream)
    grouped = defaultdict(list)
    paths = getattr(repo, "files", ()) or ()
    sorted_prod_paths = [p for p in sorted({p for p in paths if isinstance(p, str)}) if is_production_path(p)]
    for path in sorted_prod_paths:
        grouped[_subsystem_key(path)].append(path)
    if not grouped:
        return []

    # When shard budget allows finer granularity (e.g. full-repo blind sweep on large repos),
    # split oversized depth-2 subsystems (> 2 * max_files_per_shard) into depth-3 subpackages
    # so giant directories (like layers/ or kernels/) are not truncated to focus_files[:10].
    if max_shards > len(LIFECYCLE_PHASES):
        split_threshold = max(12, int(max_files_per_shard) * 2)
        expanded = defaultdict(list)
        for sub_key, sub_paths in grouped.items():
            if len(sub_paths) > split_threshold:
                by_d3 = defaultdict(list)
                for p in sub_paths:
                    by_d3[_subsystem_key(p, depth=3)].append(p)
                if len(by_d3) > 1:
                    tiny_bucket: list[str] = []
                    for d3_key, d3_paths in sorted(by_d3.items()):
                        if len(d3_paths) < 4 and len(tiny_bucket) + len(d3_paths) <= int(max_files_per_shard):
                            tiny_bucket.extend(d3_paths)
                        else:
                            expanded[d3_key].extend(d3_paths)
                    if tiny_bucket:
                        expanded[sub_key].extend(tiny_bucket)
                    continue
            expanded[sub_key].extend(sub_paths)
        grouped = expanded

    lead_path_set = {p for p in lead_paths if isinstance(p, str)}
    lead_subsystems = {_subsystem_key(p) for p in lead_path_set if is_production_path(p)}

    profiles = {}
    for subsystem, sub_paths in grouped.items():
        sub_paths.sort(key=lambda p: (p not in lead_path_set, -_path_risk_score(p), len(PurePosixPath(p).parts), p))
        score, themes = _subsystem_risk_profile(subsystem, sub_paths)
        if subsystem in lead_subsystems:
            score += 40 if scenario else 20
        profiles[subsystem] = (score, themes)
    ranked = sorted(grouped, key=lambda k: (-profiles[k][0], -len(grouped[k]), k))

    upstream_paths = sorted({
        p for p in (getattr(upstream, "files", ()) or ())
        if isinstance(p, str) and is_production_path(p)
    }) if upstream else []
    upstream_lead_set = {p for p in upstream_lead_paths if isinstance(p, str)}
    upstream_lead_subsystems = {_subsystem_key(p) for p in upstream_lead_set if is_production_path(p)}
    upstream_grouped = defaultdict(list)
    for path in upstream_paths:
        upstream_grouped[_subsystem_key(path)].append(path)
    upstream_profiles = {}
    for subsystem, sub_paths in upstream_grouped.items():
        sub_paths.sort(key=lambda p: (p not in upstream_lead_set, -_path_risk_score(p), len(PurePosixPath(p).parts), p))
        score, themes = _subsystem_risk_profile(subsystem, sub_paths)
        if subsystem in upstream_lead_subsystems:
            score += 25
        upstream_profiles[subsystem] = (score, themes)
    upstream_ranked = sorted(upstream_grouped, key=lambda k: (-upstream_profiles[k][0], -len(upstream_grouped[k]), k))

    # Match the most specific entry points first in both target and upstream.
    target_anchors = {}
    for phase in LIFECYCLE_PHASES:
        target_anchors[phase] = max(
            ((_affinity(phase, path), path) for key in ranked for path in grouped[key]),
            key=lambda entry: (entry[0], entry[1] in lead_path_set, entry[1].endswith(".py"), -len(entry[1])),
        )
    upstream_anchors = {}
    if upstream_paths:
        for phase in LIFECYCLE_PHASES:
            upstream_anchors[phase] = max(
                ((_affinity(phase, path), path) for key in upstream_ranked for path in upstream_grouped[key]),
                key=lambda entry: (entry[0], entry[1] in upstream_lead_set, entry[1].endswith(".py"), -len(entry[1])),
            )

    total_candidates = len(ranked) + len(upstream_ranked)
    limit = min(max(1, max_shards), total_candidates)

    # Reserve dedicated upstream engine shards in joint-runtime mode proportionally
    # when shard budget allows, keeping target shards primary for small budgets.
    upstream_slots = 0
    if upstream_ranked and limit >= 2:
        if limit >= 3:
            base_desired = 2 if (limit >= 5 or len(upstream_lead_subsystems) >= 2) else 1
            scaled_desired = max(base_desired, limit // 4) if limit > 8 else base_desired
            upstream_slots = min(scaled_desired, len(upstream_ranked), limit - 1)
        elif upstream_lead_subsystems:
            upstream_slots = 1
    target_slots = min(len(ranked), max(1, limit - upstream_slots))
    upstream_slots = min(len(upstream_ranked), limit - target_slots)

    target_anchored = {_subsystem_key(path) for score, path in target_anchors.values() if score}
    selected_target = sorted(
        ranked,
        key=lambda k: (k not in lead_subsystems, k not in target_anchored and not any(k.startswith(a + "/") for a in target_anchored)),
    )[:target_slots]
    upstream_anchored = {_subsystem_key(path) for score, path in upstream_anchors.values() if score}
    selected_upstream = sorted(
        upstream_ranked,
        key=lambda k: (k not in upstream_lead_subsystems, k not in upstream_anchored),
    )[:upstream_slots]

    selected_specs: list[tuple[str, str]] = (
        [("target", k) for k in selected_target] + [("upstream", k) for k in selected_upstream]
    )
    assigned: dict[tuple[str, str], list[str]] = {spec: [] for spec in selected_specs}
    subsystem_owner: dict[tuple[str, str], tuple[str, str]] = {spec: spec for spec in selected_specs}
    primary_phase_spec: dict[str, tuple[str, str]] = {}

    def _phase_candidates(phase: str):
        cands = []
        for repo_name, subsys in selected_specs:
            sub_paths = grouped[subsys] if repo_name == "target" else upstream_grouped[subsys]
            best_score, best_path = max(
                ((_affinity(phase, p), p) for p in sub_paths),
                key=lambda e: (e[0], e[1] in (lead_path_set if repo_name == "target" else upstream_lead_set), e[1].endswith(".py"), -len(e[1])),
            )
            lead_bonus = 4 if (
                (repo_name == "target" and subsys in lead_subsystems)
                or (repo_name == "upstream" and subsys in upstream_lead_subsystems)
            ) else 0
            cands.append((best_score + lead_bonus, best_score, (repo_name, subsys), best_path))
        return cands

    # Pass 1: Assign every lifecycle phase a primary owner across the strongest shards.
    phase_order = sorted(
        LIFECYCLE_PHASES,
        key=lambda ph: -max(c[0] for c in _phase_candidates(ph)),
    )
    remaining_phases = len(phase_order)
    for phase in phase_order:
        free_specs = [spec for spec in selected_specs if not assigned[spec]]
        cands = _phase_candidates(phase)
        if free_specs and (len(selected_specs) <= len(LIFECYCLE_PHASES) and len(free_specs) >= remaining_phases or len(selected_specs) > len(LIFECYCLE_PHASES)):
            free_cands = [c for c in cands if c[2] in free_specs]
            if free_cands:
                cands = free_cands
        best = max(
            cands,
            key=lambda c: (
                c[0],
                -len(assigned[c[2]]),
                1 if c[2] in free_specs else 0,
                c[1],
                -len(c[3]),
            ),
        )
        owner = best[2]
        if best[1] == 0:
            t_score, t_path = target_anchors[phase]
            t_key = ("target", _subsystem_key(t_path)) if t_score else None
            if t_key and t_key in subsystem_owner and not (free_specs and len(selected_specs) <= len(LIFECYCLE_PHASES) and len(free_specs) >= remaining_phases):
                owner = subsystem_owner[t_key]
            else:
                pool = free_specs if (free_specs and len(selected_specs) > len(LIFECYCLE_PHASES)) else selected_specs
                owner = min(pool, key=lambda spec: len(assigned[spec]))
                if t_key and t_key not in subsystem_owner:
                    subsystem_owner[t_key] = owner
        assigned[owner].append(phase)
        primary_phase_spec[phase] = owner
        remaining_phases -= 1

    # Pass 2: When limit > 6, give every additional subsystem shard its natural lifecycle lens
    # so large repos can audit 10, 20, or 40 distinct subsystems without clamping at 6 shards.
    lifecycle_order = list(LIFECYCLE_PHASES)
    for spec in selected_specs:
        if assigned[spec]:
            continue
        repo_name, subsys = spec
        sub_paths = grouped[subsys] if repo_name == "target" else upstream_grouped[subsys]
        best_ph = max(
            lifecycle_order,
            key=lambda ph: (
                max((_affinity(ph, p) for p in sub_paths), default=0),
                -lifecycle_order.index(ph),
            ),
        )
        assigned[spec].append(best_ph)

    selected_target_set = set(selected_target)
    selected_upstream_set = set(selected_upstream)
    cards = []
    for repo_name, subsystem in selected_specs:
        phases = assigned[(repo_name, subsystem)]
        if not phases:
            continue
        is_upstream = repo_name == "upstream"
        local = upstream_grouped[subsystem] if is_upstream else grouped[subsystem]
        risk, themes = upstream_profiles[subsystem] if is_upstream else profiles[subsystem]
        anchors_for_repo = upstream_anchors if is_upstream else target_anchors
        selected_for_repo = selected_upstream_set if is_upstream else selected_target_set
        is_primary_spec = {ph: primary_phase_spec.get(ph) == (repo_name, subsystem) for ph in phases}
        entries = [
            anchors_for_repo[ph][1]
            for ph in phases
            if is_primary_spec.get(ph)
            and ph in anchors_for_repo and anchors_for_repo[ph][0]
            and (anchors_for_repo[ph][1] in local or _subsystem_key(anchors_for_repo[ph][1]) not in selected_for_repo)
        ]
        if not entries:
            for ph in phases:
                best_p = max(local, key=lambda p: (_affinity(ph, p), p in (upstream_lead_set if is_upstream else lead_path_set), p.endswith(".py"), -len(p)))
                if _affinity(ph, best_p):
                    entries.append(best_p)
        active_lead_set = upstream_lead_set if is_upstream else lead_path_set
        if scenario and any(p in active_lead_set for p in local):
            scenario_local = [p for p in local if p in active_lead_set]
            focus = list(dict.fromkeys(scenario_local + entries + local))[:max(1, max_files_per_shard)]
        else:
            focus = list(dict.fromkeys(entries + local))[:max(1, max_files_per_shard)]

        upstream_entries = {}
        target_entries = {}
        for ph in phases:
            if upstream_paths:
                best_up = max(
                    upstream_paths,
                    key=lambda path: (_affinity(ph, path), path in upstream_lead_set, path.endswith(".py"), -len(path)),
                )
                if _affinity(ph, best_up):
                    upstream_entries[ph] = best_up
            if is_upstream:
                t_score, t_path = target_anchors[ph]
                if t_score:
                    target_entries[ph] = t_path

        phase_entries = {}
        for ph in phases:
            best_local = max(
                local,
                key=lambda p: (_affinity(ph, p), p in (upstream_lead_set if is_upstream else lead_path_set), p.endswith(".py"), -len(p)),
            )
            if _affinity(ph, best_local) >= 10:
                phase_entries[ph] = best_local
            elif not is_upstream and target_anchors[ph][0] >= 10:
                phase_entries[ph] = target_anchors[ph][1]

        card_subsystem = f"upstream:{subsystem}" if is_upstream else subsystem
        card = {
            "primary_repo": repo_name,
            "has_user_scenario": bool(scenario),
            "upstream_entries": upstream_entries,
            "phase_entries": phase_entries,
            "shard_id": f"blind_shard_{len(cards) + 1}",
            "kind": "initial",
            "subsystem": card_subsystem,
            "risk_score": risk,
            "total_subsystem_files": len(local),
            "focus_files": focus,
            "themes": themes,
            "required_phases": [ph for ph in LIFECYCLE_PHASES if ph in phases],
            "_primary_phases": [ph for ph in LIFECYCLE_PHASES if is_primary_spec.get(ph)],
        }
        if is_upstream and target_entries:
            card["target_entries"] = target_entries
        cards.append(card)

    # A horizontal check may be suggested by multiple entry points. Assign it
    # once and give its owner the other locations as boundary leads.
    signals = defaultdict(list)
    locations = defaultdict(list)
    for key in ranked:
        for path in grouped[key]:
            for dim in active_cross_cutting_phases(changed_paths=[path]):
                if len(locations[dim]) < 4:
                    locations[dim].append(path)
    for card in cards:
        paths = card["focus_files"][:6] if len(cards) > 10 else card["focus_files"]
        facts_repo = upstream if card.get("primary_repo") == "upstream" and upstream is not None else repo
        facts = extract_pr_static_facts(facts_repo, None, paths)
        card["static_program_facts"] = facts
        dimensions = active_cross_cutting_phases(changed_paths=[*paths, *card["upstream_entries"].values()])
        for key, dim in (("collective_asymmetry_hazards", "cross_replica_sync"),
                         ("triton_kernel_hazards", "execution_mode_parity"),
                         ("attribute_type_splits", "async_step_handoff"),
                         ("thread_lock_asymmetry", "async_step_handoff")):
            if facts.get(key) and dim not in dimensions:
                dimensions.append(dim)
        for dim in dimensions:
            signals[dim].append(card)
    for dim in CROSS_CUTTING_PHASES:
        if not signals[dim] and not locations[dim]:
            continue
        owner = min(signals[dim] or cards, key=lambda c: len(c["required_phases"]))
        if dim not in owner["required_phases"]:
            owner["required_phases"].append(dim)
        owner.setdefault("_primary_phases", []).append(dim)
        owner.setdefault("boundary_leads", {})[dim] = locations[dim]
        if len(cards) > len(LIFECYCLE_PHASES):
            for extra_card in signals[dim]:
                if extra_card is not owner and dim not in extra_card["required_phases"] and len(extra_card["required_phases"]) < 2:
                    extra_card["required_phases"].append(dim)

    owners = {}
    for card in cards:
        for ph in card.get("_primary_phases", []):
            owners[ph] = card["shard_id"]
    for card in cards:
        card.pop("_primary_phases", None)
        for ph in card["required_phases"]:
            owners.setdefault(ph, card["shard_id"])
    for card in cards:
        phases = card["required_phases"]
        persp_id, persp_desc = _select_perspective(card["subsystem"], phases, card["focus_files"])
        card["perspective"] = persp_id
        card["phase_owners"] = owners
        card["outgoing_edges"] = {ph: _OUTGOING[ph] for ph in phases if ph in _OUTGOING}
        card["priority_methods"] = list(dict.fromkeys(
            method for ph in phases for method in phase_guide(ph)["suggested_method_ids"]
        ))
        user_ctx_parts = []
        if scenario:
            user_ctx_parts.append(f"Deployment/startup context: {scenario.strip()}")
        if symptom:
            user_ctx_parts.append(f"Observed symptom context: {symptom.strip()[:600]}")
        user_ctx = (" " + " | ".join(user_ctx_parts)) if user_ctx_parts else ""
        if card.get("primary_repo") == "upstream":
            raw_subsys = card["subsystem"].removeprefix("upstream:")
            target_hint = (
                f" Also cross-check plugin hooks in repo='target': {', '.join(dict.fromkeys(card['target_entries'].values()))}."
                if card.get("target_entries") else ""
            )
            card["scenario"] = (
                f"Audit upstream framework subsystem {raw_subsys} (repo='upstream') and its plugin boundary for {', '.join(phases)} "
                f"(perspective={persp_id}: {persp_desc}). "
                f"Start by reading repo='upstream' files: {', '.join(card['focus_files'])}.{target_hint}{user_ctx}"
            )
        else:
            card["scenario"] = (
                f"Audit subsystem {card['subsystem']} for {', '.join(phases)} "
                f"(perspective={persp_id}: {persp_desc}). "
                f"Start with {', '.join(card['focus_files'])}.{user_ctx}"
            )
    return cards


def merge_blind_swarm_reports(
    shard_results: list[dict[str, Any]],
    *,
    repo,
    upstream=None,
) -> dict[str, Any]:
    """Stage 3a (Merger): merge and deduplicate findings from parallel blind subsystem workers."""
    merged_issues: list[dict[str, Any]] = []
    by_key = {}
    by_id = {}
    owners = {}
    phase_rank = {"not_applicable": 0, "checked": 1, "open": 2, "unexamined": 3, "blocked": 4}
    phase_assignees: dict[str, list[str]] = defaultdict(list)
    for item in shard_results:
        card = item["card"]
        card_owners = card.get("phase_owners") or {}
        for phase in card.get("required_phases", []):
            phase_assignees[phase].append(card["shard_id"])
            if phase not in owners:
                owners[phase] = card_owners.get(phase, card["shard_id"])
    handoffs = []
    merged_coverage: dict[str, dict[str, Any]] = {}
    inspected_target: set[str] = set()
    inspected_upstream: set[str] = set()
    total_rounds = 0
    total_errors = 0
    total_transport_errors = 0
    total_repairs = 0
    total_assessments = 0
    usage_totals: Counter[str] = Counter()
    shard_summaries: list[dict[str, Any]] = []

    corrections, recovery_log = [], []
    for item in shard_results:
        card = item["card"]
        rep = item["report"]
        for field, target in (("pending_corrections", corrections), ("recovery_log", recovery_log)):
            target.extend({**entry, "shard_id": card["shard_id"]} for entry in rep.get(field, []))
        subsys = card["subsystem"]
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

        task_id = card["shard_id"]
        assigned_set = set(card.get("required_phases") or ())
        cov_by_phase = {
            c.get("phase"): c
            for c in (rep.get("coverage") or [])
            if isinstance(c, dict) and c.get("phase")
        }
        for phase in assigned_set:
            cov = cov_by_phase.get(phase)
            if cov is None or (cov.get("status") in ("checked", "not_applicable") and not cov.get("evidence") and rep.get("investigation_status") != "converged"):
                cov = {"phase": phase, "status": "unexamined"}
            prev = merged_coverage.get(phase)
            if prev is None:
                merged_coverage[phase] = {**cov, "owner": owners.get(phase, task_id)}
            else:
                new_rank = phase_rank.get(cov.get("status"), 3)
                prev_rank = phase_rank.get(prev.get("status"), 3)
                if new_rank > prev_rank or (
                    new_rank == prev_rank and not prev.get("evidence") and cov.get("evidence")
                ):
                    merged_coverage[phase] = {**cov, "owner": owners.get(phase, task_id)}
                elif new_rank == prev_rank == 1:
                    merged_ev = list(prev.get("evidence") or [])
                    for ref in cov.get("evidence") or []:
                        if ref not in merged_ev:
                            merged_ev.append(ref)
                    if merged_ev:
                        prev["evidence"] = merged_ev

        kept_in_shard = 0
        if card.get("kind") == "handoff":
            pending = {issue["id"] for issue in card["pending_issues"]}
            for row in rep.get("issues") or []:
                if row.get("id") not in pending:
                    continue
                original = by_id[row["id"]]
                if any(row.get(k) != original.get("initial_" + k, original.get(k))
                       for k in ("phase", "question", "resource", "configuration")):
                    continue
                if original["status"] != "open":
                    continue
                history = original.get("handoff_history", [])
                history.append({"task": task_id, "phase": original["handoff_phase"],
                                "observation": original.get("observation"), "evidence": original.get("evidence", [])})
                replacement = {**row, "handoff_history": history}
                for key in ("discovered_by_shard", "discovered_by_subsystem", "contributors"):
                    replacement[key] = original[key]
                original.clear()
                original.update(replacement)
                pending.remove(row["id"])
            handoffs.append({"task": task_id, "owner": card["owner"],
                             "issues": [issue["id"] for issue in card["pending_issues"]],
                             "unanswered": sorted(pending)})
        else:
            for issue in rep.get("issues") or []:
                key = (issue_scope(issue), issue.get("handoff_phase"))
                contributor = {"task": task_id, "local_id": issue.get("id"), "phase": issue.get("phase"),
                               "status": issue["status"], "decision": issue.get("decision")}
                previous = by_key.get(key)
                if previous:
                    previous["contributors"].append(contributor)
                    if previous["status"] != issue["status"]:
                        previous.update(status="open", requires_reconciliation=True)
                    for ref in issue.get("evidence", []):
                        if ref not in previous["evidence"]:
                            previous["evidence"].append(ref)
                    continue
                copied = {**issue, "id": f"I{len(merged_issues) + 1}",
                          "evidence": list(issue.get("evidence", [])), "contributors": [contributor],
                          "discovered_by_subsystem": subsys, "discovered_by_shard": task_id}
                by_key[key] = copied
                by_id[copied["id"]] = copied
                merged_issues.append(copied)
                kept_in_shard += 1

        shard_summaries.append({
            "shard_id": card["shard_id"],
            "kind": card.get("kind", "initial"),
            "required_phases": card.get("required_phases", []),
            "focus_files": card["focus_files"],
            "phase_entries": card.get("phase_entries", {}),
            "outgoing_edges": card.get("outgoing_edges", {}),
            "interruption_reason": rep.get("interruption_reason"),
            "subsystem": subsys,
            "risk_score": card["risk_score"],
            "focus_files_count": len(card["focus_files"]),
            "investigation_status": rep.get("investigation_status"),
            "model_rounds": rep.get("model_rounds"),
            "files_read": len(rep.get("inspected_paths") or []),
            "issues_kept": kept_in_shard,
            "supported_count": sum(
                1 for i in (rep.get("issues") or []) if str(i.get("status") or "").lower() == "supported"
            ),
        })

    counts = Counter(str(i.get("status") or "") for i in merged_issues)
    all_converged = bool(shard_summaries) and all(s.get("investigation_status") == "converged" for s in shard_summaries)
    required = [*LIFECYCLE_PHASES, *(ph for ph in CROSS_CUTTING_PHASES if ph in owners)]
    coverage_rows = [
        merged_coverage.get(ph, {"phase": ph, "owner": owners.get(ph), "status": "unexamined"})
        for ph in required
    ]
    gaps = [r["phase"] for r in coverage_rows
            if r["status"] not in ("checked", "not_applicable") or not r.get("evidence")]
    complete = all_converged and not corrections and not gaps and not counts["open"] and not counts["blocked"]
    sources = {"target": inspected_target}
    if upstream:
        sources["upstream"] = inspected_upstream

    metrics = {}
    for name, paths in sources.items():
        snapshot = repo if name == "target" else upstream
        production = {path for path in getattr(snapshot, "files", []) if is_production_path(path)}
        inspected = paths & production
        metrics[name] = {
            "files_read": len(paths), "production_files": len(production),
            "production_files_read": len(inspected),
            "production_read_ratio": round(len(inspected) / len(production), 4) if production else None,
            "reviewed_phases": [r["phase"] for r in coverage_rows if r["status"] == "checked"
                                and any(ref.get("repo") == name for ref in r.get("evidence", []))],
        }

    return {
        "commit": getattr(repo, "commit", None),
        "snapshots": {"target": getattr(repo, "commit", None), "upstream": getattr(upstream, "commit", None)},
        "method_proposals": merge_method_proposals(shard_results),
        "scope": "joint_runtime" if upstream else "target_snapshot",
        "scenario_supplied": False,
        "investigation_mode": "full_repo_swarm",
        "investigation_status": "converged" if all_converged and not counts["open"] else "partial",
        "review_status": "complete" if complete else "partial",
        "pending_corrections": corrections,
        "recovery_log": recovery_log,
        "full_repo_swarm": {
            "enabled": True,
            "shard_count": sum(s["kind"] == "initial" for s in shard_summaries),
            "phase_owners": owners,
            "coverage_gaps": gaps,
            "required_phase_count": len(required),
            "evidenced_phase_count": len(required) - len(gaps),
            "phase_coverage_ratio": round(1 - len(gaps) / len(required), 4),
            "handoffs": handoffs,
            "shards": shard_summaries,
        },
        "inspected_paths": sorted(inspected_target),
        "inspected_sources": {name: sorted(paths) for name, paths in sources.items()},
        "source_coverage": metrics,
        "model_rounds": total_rounds,
        "model_usage": {"current_run": dict(usage_totals)},
        "analysis_stats": {
            "current_run_model_calls": total_rounds,
            "controller_errors": total_errors,
            "transport_errors": total_transport_errors,
            "current_run_repair_calls": total_repairs,
            "current_run_assessment_calls": total_assessments,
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
    }


def _critic_context(supported):
    """Choose counterevidence and questions for the independent reviewer."""
    compact = [
        {
            "id": i.get("id"),
            "attribution": i.get("attribution"),
            "subsystem": i.get("discovered_by_subsystem"),
            "phase": i.get("phase"),
            "question": str(i.get("question") or "")[:240],
            "observation": str(i.get("observation") or "")[:360],
            "decision": str(i.get("decision") or "")[:360],
            "locations": [{k: ref.get(k) for k in ("repo", "path", "start", "end", "start_line")}
                          for ref in (i.get("evidence") or []) if isinstance(ref, dict)][:4],
            "evidence_paths": [
                str(e.get("path") or e.get("read_id") or "")
                for e in (i.get("evidence") or [])
                if isinstance(e, dict)
            ][:4],
        }
        for i in supported
    ]
    sys_prompt = (
        "You are an independent red-team Critic auditing merged findings from parallel subsystem auditors.\n"
        "For each issue ID, judge whether the claim is concrete & well-evidenced (`KEEP`), "
        "a likely duplicate of another listed issue (`DUPLICATE`), or speculative/unproven (`DOWNGRADE_NEEDS_VERIFY`).\n"
        "For DUPLICATE, set duplicate_of to a KEEP issue ID with the same mechanism and PR attribution.\n"
        "Also note any concrete cross-subsystem seam interactions.\n"
        "Return ONLY one raw JSON object:\n"
        '{"reviews": [{"id": "I1", "verdict": "KEEP"|"DUPLICATE"|"DOWNGRADE_NEEDS_VERIFY", "reason": "<=100 chars"}], '
        '"cross_subsystem_notes": ["<=120 chars"]}'
    )
    return {"system": sys_prompt, "issues": compact}


def _critic_recommendation(issue, review):
    """Interpret a review without changing findings or verification evidence."""
    return str(review.get("verdict") or "KEEP").upper()


def _extract_last_json_dict(text: str, preferred_keys: tuple[str, ...] = ()) -> dict:
    """Scan all `{` offsets with JSONDecoder.raw_decode so `{}` in prose or <think> never corrupts parsing."""
    cleaned = re.sub(r"^(?:\s*<think>.*?</think>\s*)+", "", text or "", flags=re.DOTALL | re.IGNORECASE).strip()
    decoder = json.JSONDecoder()
    dicts: list[dict] = []
    pos = 0
    while True:
        idx = cleaned.find("{", pos)
        if idx == -1:
            break
        try:
            obj, end_idx = decoder.raw_decode(cleaned, idx)
            if isinstance(obj, dict):
                dicts.append(obj)
            pos = max(idx + 1, end_idx)
        except ValueError:
            pos = idx + 1
    if preferred_keys:
        for obj in reversed(dicts):
            if any(k in obj for k in preferred_keys):
                return obj
    if dicts:
        return dicts[-1]
    raise ValueError("No valid JSON object found")


def _critic_response(model, messages, max_retries):
    for attempt in range(max_retries + 1):
        try:
            text = str(model.respond(messages) or "").strip()
            return _extract_last_json_dict(text, preferred_keys=("reviews", "calls"))
        except Exception:
            if attempt == max_retries:
                raise
            time.sleep(1.5 * (attempt + 1))


def _normalize_critic_read(call, repositories):
    if not isinstance(call, dict) or call.get("tool") != "read_file":
        return None, "Only tool='read_file' is supported"
    args = call.get("args")
    if not isinstance(args, dict):
        return None, "args must be an object"
    raw_path = args.get("path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None, "path must be a non-empty string"
    norm_path = raw_path.strip().replace("\\", "/")
    prefix_repo = None
    if norm_path.startswith(("target:", "upstream:")):
        prefix_repo, norm_path = norm_path.split(":", 1)
    if ".." in PurePosixPath(norm_path).parts:
        return None, "Relative parent ('..') paths are forbidden"
    norm_path = norm_path.lstrip("/")
    while norm_path.startswith("./"):
        norm_path = norm_path[2:]
    if not norm_path or ".." in PurePosixPath(norm_path).parts:
        return None, "Invalid repository path"

    raw_repo = str(args.get("repo") or prefix_repo or "target").strip().lower()
    repo_aliases = {
        "target": "target",
        "vllm-ascend": "target",
        "vllm_ascend": "target",
        "sglang-npu": "target",
        "sglang_npu": "target",
        "upstream": "upstream",
        "vllm": "upstream" if "upstream" in repositories else "target",
        "sglang": "upstream" if "upstream" in repositories else "target",
    }
    name = repo_aliases.get(raw_repo, raw_repo)
    if prefix_repo and name != prefix_repo:
        return None, "Conflicting repository and path prefix"
    repo = repositories.get(name)
    if repo is None:
        return None, f"Unknown repo '{raw_repo}'; available: {sorted(repositories)}"

    candidates = [norm_path]
    if norm_path.startswith(("a/", "b/")) and len(norm_path) > 2:
        candidates.append(norm_path[2:])

    chosen_repo_name = None
    chosen_repo = None
    chosen_path = None
    for cand in candidates:
        if cand in repo.files:
            chosen_repo_name, chosen_repo, chosen_path = name, repo, cand
            break
    if chosen_path is None and not (prefix_repo or args.get("repo")):
        for alt_name, alt_repo in repositories.items():
            if alt_repo is None or alt_name == name:
                continue
            for cand in candidates:
                if cand in alt_repo.files:
                    chosen_repo_name, chosen_repo, chosen_path = alt_name, alt_repo, cand
                    break
            if chosen_path is not None:
                break
    if chosen_path is None:
        return None, f"Path '{norm_path}' not found in snapshot"

    def _opt_int(val):
        if isinstance(val, int) and not isinstance(val, bool):
            return val
        if isinstance(val, str) and val.strip().isdigit():
            return int(val.strip())
        return None

    return (
        chosen_repo_name,
        chosen_repo,
        chosen_path,
        _opt_int(args.get("start")),
        _opt_int(args.get("end")),
        _opt_int(args.get("center")),
    ), None


def _validate_critic_batch_reviews(result, expected):
    if not isinstance(result.get("reviews"), list):
        return None, "Missing Critic reviews array"
    reviews = {}
    for review in result["reviews"]:
        if not isinstance(review, dict):
            return None, "Each review entry must be an object"
        iid = review.get("id")
        if iid not in expected or iid in reviews or review.get("verdict") not in (
                "KEEP", "DUPLICATE", "DOWNGRADE_NEEDS_VERIFY"):
            return None, "Invalid or duplicate Critic verdict"
        verdict = _critic_recommendation(copy.deepcopy(expected[iid]), copy.deepcopy(review))
        if verdict not in ("KEEP", "DUPLICATE", "DOWNGRADE_NEEDS_VERIFY"):
            return None, "Invalid Critic recommendation"
        reviews[iid] = {"verdict": verdict, "reason": str(review.get("reason") or "")[:160]}
        if verdict == "DUPLICATE":
            reviews[iid]["duplicate_of"] = str(review.get("duplicate_of") or "")
    if reviews.keys() != expected.keys():
        missing = sorted(set(expected) - set(reviews))
        return None, f"Incomplete Critic batch (missing IDs: {missing})"
    return reviews, None


def _salvage_partial_critic_reviews(result, expected):
    """Preserve uniquely valid reviews when a large batch has 1-2 missing/malformed entries."""
    if not isinstance(result, dict) or not isinstance(result.get("reviews"), list):
        return {}
    counts = Counter(
        r.get("id") for r in result["reviews"] if isinstance(r, dict) and isinstance(r.get("id"), str)
    )
    salvaged = {}
    for review in result["reviews"]:
        if not isinstance(review, dict):
            continue
        iid = review.get("id")
        if iid not in expected or counts.get(iid, 0) != 1:
            continue
        if review.get("verdict") not in ("KEEP", "DUPLICATE", "DOWNGRADE_NEEDS_VERIFY"):
            continue
        verdict = _critic_recommendation(copy.deepcopy(expected[iid]), copy.deepcopy(review))
        if verdict in ("KEEP", "DUPLICATE", "DOWNGRADE_NEEDS_VERIFY"):
            salvaged[iid] = {"verdict": verdict, "reason": str(review.get("reason") or "")[:160]}
            if verdict == "DUPLICATE":
                salvaged[iid]["duplicate_of"] = str(review.get("duplicate_of") or "")
    return salvaged


def _critic_batch(batch, model, repositories, max_retries, reads):
    expected = {issue["id"]: issue for issue in batch}
    max_calls_per_round = max(4, min(10, len(batch)))
    context = _critic_context(copy.deepcopy(batch))
    prompt = context["system"]
    if repositories:
        avail_repos = "|".join(sorted(k for k, v in repositories.items() if v is not None))
        prompt += (
            "\nBefore deciding, independently check guards and callers when relevant. "
            f'You may return {{"calls":[{{"tool":"read_file","args":{{"repo":"{avail_repos}",'
            '"path":"exact/repo/relative/path.py","start":1,"end":40}}}}]}}. '
            f"Paths must exist in the snapshot (no '..'). At most two rounds of {max_calls_per_round} reads each, "
            f"then return final {{\"reviews\": [...]}} covering every issue ID {list(expected)}."
        )
    messages = [{"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps({"issues": context["issues"]}, ensure_ascii=False)}]
    read_rounds = 0
    repairs_used = 0
    last_err = "Incomplete Critic batch"
    best_partial: dict = {}
    last_result: dict = {}
    for _turn in range(5):
        result = _critic_response(model, messages, max_retries)
        last_result = result
        calls = result.get("calls")
        if not calls:
            reviews, rev_err = _validate_critic_batch_reviews(result, expected)
            if reviews is not None:
                return result, reviews, None
            salvaged = _salvage_partial_critic_reviews(result, expected)
            if len(salvaged) > len(best_partial):
                best_partial = salvaged
            last_err = rev_err or "Invalid Critic reviews"
            if repairs_used >= 1:
                if best_partial:
                    return last_result, best_partial, last_err
                raise ValueError(last_err)
            repairs_used += 1
            messages.extend([
                {"role": "assistant", "content": json.dumps(result, ensure_ascii=False)},
                {"role": "user", "content": json.dumps({
                    "repair_required": last_err,
                    "expected_issue_ids": list(expected),
                    "instruction": "Return ONLY one JSON object with unique reviews (KEEP|DUPLICATE|DOWNGRADE_NEEDS_VERIFY) for every expected issue ID.",
                }, ensure_ascii=False)},
            ])
            continue

        if not repositories or read_rounds >= 2 or not isinstance(calls, list) or len(calls) > max_calls_per_round:
            last_err = "Invalid Critic read budget"
            if repairs_used >= 1:
                if best_partial:
                    return last_result, best_partial, last_err
                raise ValueError(last_err)
            repairs_used += 1
            messages.extend([
                {"role": "assistant", "content": json.dumps(result, ensure_ascii=False)},
                {"role": "user", "content": json.dumps({
                    "tool_error": f"Read budget exhausted or invalid calls list (max 2 read rounds, max {max_calls_per_round} calls per round).",
                    "expected_issue_ids": list(expected),
                    "instruction": "Do NOT send more calls. Return final {\"reviews\": [...]} covering every expected issue ID now.",
                }, ensure_ascii=False)},
            ])
            continue

        windows = []
        for call in calls:
            parsed_req, req_err = _normalize_critic_read(call, repositories)
            if req_err is not None:
                last_err = req_err
                args = call.get("args") if isinstance(call, dict) else None
                windows.append({
                    "tool": str(call.get("tool") if isinstance(call, dict) else ""),
                    "path": str(args.get("path") or "") if isinstance(args, dict) else "",
                    "tool_error": f"{req_err}. Use an exact repo-relative path from the snapshot or proceed to final reviews.",
                })
                continue
            r_name, r_obj, r_path, start, end, center = parsed_req
            try:
                if start is None and end is None and center is None:
                    start, end = 1, 60
                read = r_obj.read_file(r_path, start, end, center=center)
            except Exception as read_exc:
                last_err = str(read_exc)
                windows.append({"tool": "read_file", "repo": r_name, "path": r_path, "tool_error": str(read_exc)})
                continue
            reads.append({"repo": r_name, "commit": r_obj.commit, "path": r_path,
                          "start": read["start"], "end": read["end"]})
            windows.append(read)

        read_rounds += 1
        payload = {"source_windows": windows, "remaining_read_rounds": max(0, 2 - read_rounds)}
        if read_rounds >= 2:
            payload["instruction"] = f"0 read rounds remaining. Submit final {{\"reviews\": [...]}} for {list(expected)} now."
        messages.extend([
            {"role": "assistant", "content": json.dumps({"calls": calls}, ensure_ascii=False)},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ])
    if best_partial:
        return last_result, best_partial, last_err
    raise ValueError(last_err)


def run_critic_pass(
    merged_report: dict[str, Any],
    critic_model,
    *,
    max_retries: int = 2,
    repositories=None,
    batch_size: int = 20,
) -> dict[str, Any]:
    """Review every supported issue, isolating incomplete entries without wiping valid sibling verdicts."""
    supported = [i for i in merged_report.get("issues", []) if i.get("status") == "supported"]
    if not supported:
        merged_report["critic_status"] = "complete"
        return merged_report
    for name, repo in (repositories or {}).items():
        if repo is not None and repo.commit != merged_report["snapshots"][name]:
            raise ValueError("Critic snapshot mismatch")
    by_id, notes, reads, errors = {}, [], [], []
    step = max(1, int(batch_size))
    for offset in range(0, len(supported), step):
        batch = supported[offset:offset + step]
        try:
            result, reviews, partial_err = _critic_batch(batch, critic_model, repositories, max(0, int(max_retries)), reads)
            notes.extend(str(x)[:180] for x in result.get("cross_subsystem_notes") or [])
            by_id.update(reviews)
            if partial_err is not None:
                errors.append(str(partial_err)[:160])
                for issue in batch:
                    if issue["id"] not in reviews:
                        issue["critic_review"] = {
                            "verdict": "DOWNGRADE_NEEDS_VERIFY",
                            "reason": "Review incomplete",
                            "incomplete": True,
                        }
        except Exception as exc:
            errors.append(str(exc)[:160] or type(exc).__name__)
            for issue in batch:
                issue["critic_review"] = {
                    "verdict": "DOWNGRADE_NEEDS_VERIFY",
                    "reason": "Review incomplete",
                    "incomplete": True,
                }
    # A duplicate disappears from both the PR verdict and the verification queue.
    # Never discard the only representative, including after partial batch recovery.
    representatives = {i["id"]: i.get("attribution") for i in supported
                       if by_id.get(i["id"], {}).get("verdict") == "KEEP"}
    # Older, unscoped reports have no duplicate_of. Only infer an unambiguous peer.
    peers = [key for key, attr in representatives.items() if not attr]
    if not peers:
        peers = [i["id"] for i in supported if not i.get("attribution")
                 and by_id.get(i["id"], {}).get("verdict") == "DOWNGRADE_NEEDS_VERIFY"]
    for issue in supported:
        review = by_id.get(issue["id"])
        if not review or review["verdict"] != "DUPLICATE":
            continue
        primary = review["duplicate_of"]
        if not primary and not issue.get("attribution") and len(peers) == 1:
            review["duplicate_of"] = peers[0]
            continue
        if primary not in representatives or representatives[primary] != issue.get("attribution"):
            by_id[issue["id"]] = {"verdict": "DOWNGRADE_NEEDS_VERIFY",
                                  "reason": "Missing or inconsistent duplicate reference"}
    if errors:
        merged_report["review_status"] = "partial"
        merged_report["critic_status"] = "partial"
    else:
        merged_report["critic_status"] = "complete"
    kept = downgraded = dupes = 0
    for iss in merged_report.get("issues") or []:
        iid = str(iss.get("id") or "")
        if iid in by_id:
            iss["critic_review"] = by_id[iid]
            v = by_id[iid]["verdict"]
            if v == "KEEP":
                kept += 1
            elif v == "DUPLICATE":
                dupes += 1
            else:
                downgraded += 1

    # Preserve source status for recovery and Mock. Publish a consistent
    # post-review view for counts, pending work, findings, and PR blocking.
    rows = merged_report["issues"]
    for row in rows:
        # A fresh Critic pass replaces its own prior derived status.
        row.pop("effective_status", None)
        row["effective_status"] = effective_issue_status(row)
    counts = Counter(row["effective_status"] for row in rows)
    merged_report["issue_summary"] = {
        "discovered": len(rows), "decided": counts["supported"] + counts["refuted"],
        **{state: counts[state] for state in ("supported", "refuted", "open", "blocked", "duplicate")},
    }
    merged_report["open_questions"] = [
        row.get("question") for row in rows if row["effective_status"] in ("open", "blocked")
    ]
    if "pr_verdict" in merged_report or merged_report.get("investigation_mode") == "pr_diff":
        merged_report["pr_verdict"] = build_pr_verdict(merged_report)
    merged_report["findings"] = [
        {
            **row,
            "title": row.get("question"),
            "status": (
                "needs_verify"
                if row["effective_status"] == "open"
                else "runtime_unverified"
            ),
        }
        for row in (merged_report.get("issues") or [])
        if row.get("status") == "supported"
        and (row.get("critic_review") or {}).get("verdict") != "DUPLICATE"
    ]
    merged_report["critic_summary"] = {
        "enabled": True,
        "reviewed": len(by_id),
        "kept": kept,
        "downgraded": downgraded,
        "duplicates": dupes,
        "cross_subsystem_notes": notes[:5],
        "source_reads": reads,
        "unreviewed": len(supported) - len(by_id),
        **({"error": errors[0], "failed_batches": len(errors)} if errors else {}),
    }
    return merged_report


def _handoff_cards(report, cards, attempted, round_no, limit):
    """Batch unresolved edges by destination. A given owner sees an issue at most once."""
    owners = report["full_repo_swarm"]["phase_owners"]
    coverage = {row["phase"]: row for row in report["coverage"]}
    batches = {}
    for issue in report["issues"]:
        phase = issue.get("handoff_phase")
        owner = owners.get(phase)
        if (issue["status"] != "open" or not owner or (issue["id"], owner) in attempted
                or owner == issue["discovered_by_shard"]):
            continue
        if owner not in batches:
            if len(batches) >= limit:
                continue
            destination = next(c for c in cards if c["shard_id"] == owner)
            batches[owner] = {
                "kind": "handoff", "shard_id": f"followup_{round_no}_{owner}", "owner": owner,
                "primary_repo": destination.get("primary_repo", "target"),
                "subsystem": destination["subsystem"], "risk_score": destination["risk_score"],
                "required_phases": [], "phase_owners": owners, "focus_files": destination["focus_files"],
                "scenario": "Resolve only the outstanding cross-phase edges using the supplied evidence.",
                "pending_issues": [], "prior_coverage": {},
            }
        batch = batches[owner]
        batch["pending_issues"].append(issue)
        batch["prior_coverage"][phase] = coverage[phase]
        attempted.add((issue["id"], owner))
    return list(batches.values())


def _bind_handoff(card, repositories):
    """Rebind pinned locations to this worker's read IDs. Never trust another worker's R1."""
    rebound = {}

    def citations(refs):
        result = []
        for ref in refs:
            name = ref["repo"]
            repo = repositories.get(name)
            if repo is None:
                raise ValueError(f"Handoff evidence references unavailable repo: {name}")
            if repo.commit != ref["commit"]:
                raise ValueError("Handoff evidence snapshot mismatch")
            key = (name, ref["path"], ref["start"], ref["end"])
            if key not in rebound:
                read = repo.read_file(ref["path"], ref["start"], ref["end"])
                rebound[key] = {k: read[k] for k in ("read_id", "start", "end")}
            result.append(rebound[key])
        return result

    seeds = []
    for issue in card["pending_issues"]:
        seed = {k: issue[k] for k in ("id", "phase", "resource", "question", "configuration",
                                      "status", "observation", "next_read")}
        for key in ("question", "resource", "configuration"):
            seed[key] = issue.get("initial_" + key, issue[key])
        seed["evidence"] = citations(issue["evidence"][:8])
        if issue.get("countercheck"):
            counter = issue["countercheck"]
            seed["countercheck"] = {**counter, "evidence": citations(counter["evidence"])}
        seed["destination"] = issue["handoff_phase"]
        seeds.append(seed)
    prior = {
        ph: {"observation": row.get("observation"), "evidence": citations(row.get("evidence", []))}
        for ph, row in card["prior_coverage"].items()
    }
    return {**card, "pending_issues": seeds, "prior_coverage": prior}


def _shared_snapshot(snapshot):
    """Coalesce concurrent file loads within this audit, never across snapshots."""
    if snapshot is None or not hasattr(snapshot, "_source_text") or getattr(snapshot, "_is_shared_cached", False):
        return snapshot
    shared = copy.copy(snapshot)
    load = lru_cache(maxsize=512)(snapshot._source_text)
    lock = Lock()

    def cached_source(path):
        with lock:
            return load(path)

    shared._source_text = cached_source
    shared._is_shared_cached = True
    return shared


def run_full_repo_blind_audit(
    repo,
    *,
    analyze_fn: Callable[..., dict[str, Any]],
    model_factory: Callable[[], Any],
    max_shards: int = 5,
    max_files_per_shard: int = 10,
    workers: int = 0,
    max_turns_per_shard: int | None = None,
    max_seconds_per_shard: int | None = None,
    max_stagnant_rounds: int | None = None,
    max_followup_rounds: int = 1,
    max_handoffs_per_round: int = 3,
    enable_critic: bool = True,
    upstream=None,
    community=None,
    library=None,
    scenario: str | None = None,
    symptom: str | None = None,
    symptom_log=None,
    lead_paths: tuple[str, ...] | list[str] = (),
    upstream_lead_paths: tuple[str, ...] | list[str] = (),
) -> dict[str, Any]:
    """Execute the full 3-stage Multi-Agent Audit over a repository (blind, scenario, or incident-guided)."""
    if max_followup_rounds < 0 or max_handoffs_per_round < 0:
        raise ValueError("Follow-up limits must be non-negative")
    repo = _shared_snapshot(repo)
    upstream = _shared_snapshot(upstream)
    cards = scout_repo_subsystems(
        repo,
        upstream=upstream,
        max_shards=max_shards,
        max_files_per_shard=max_files_per_shard,
        scenario=scenario,
        symptom=symptom,
        lead_paths=lead_paths,
        upstream_lead_paths=upstream_lead_paths,
    )
    effective_workers = max(1, min(workers if workers and workers > 0 else min(len(cards) or 1, 4), len(cards) or 1))
    print(
        f"[full_repo_swarm] Stage 1 Scout: {len(cards)} subsystem shard(s) (workers={effective_workers}): "
        + ", ".join(f"{c['subsystem']}(score={c['risk_score']}, files={len(c['focus_files'])})" for c in cards),
        file=sys.stderr,
        flush=True,
    )
    if not cards:
        return analyze_fn(
            repo,
            model_factory(),
            max_turns_per_shard,
            upstream=upstream,
            scenario=scenario,
            symptom=symptom,
            symptom_log=symptom_log,
            community=community,
            library=library,
            max_seconds=max_seconds_per_shard,
            max_stagnant_rounds=max_stagnant_rounds,
        )

    def _clone_repo_handle(snapshot):
        # Share the immutable snapshot and file index, isolate local citation IDs.
        if snapshot is None:
            return None
        handle = copy.copy(snapshot)
        handle.reads = {}
        return handle

    claims = IssueClaims()

    def _run_worker(card: dict[str, Any]) -> dict[str, Any]:
        t0 = time.monotonic()
        worker_model = model_factory()
        worker_repo = _clone_repo_handle(repo)
        worker_upstream = _clone_repo_handle(upstream)
        task = card
        if card["kind"] == "handoff":
            task = _bind_handoff(card, {"target": worker_repo, "upstream": worker_upstream})
        worker_kwargs: dict[str, Any] = {
            "scenario": card["scenario"],
            "swarm_task": task,
            "_claims": claims if task["kind"] != "handoff" else None,
            "max_stagnant_rounds": max_stagnant_rounds,
            "upstream": worker_upstream,
            "community": community,
            "library": library,
            "max_seconds": max_seconds_per_shard,
        }
        if symptom is not None:
            worker_kwargs["symptom"] = symptom
        if symptom_log is not None:
            worker_kwargs["symptom_log"] = symptom_log
        rep = analyze_fn(
            worker_repo,
            worker_model,
            max_turns_per_shard,
            **worker_kwargs,
        )
        sup_cnt = sum(1 for i in (rep.get("issues") or []) if str(i.get("status") or "").lower() == "supported")
        inspected_srcs = rep.get("inspected_sources") or {}
        files_read_cnt = sum(len(v) for v in inspected_srcs.values()) if inspected_srcs else len(rep.get("inspected_paths") or [])
        print(
            f"[full_repo_swarm] {card['shard_id']} ({card['subsystem']}) DONE in {time.monotonic() - t0:.1f}s: "
            f"status={rep.get('investigation_status')}, files_read={files_read_cnt}, "
            f"supported={sup_cnt}",
            file=sys.stderr,
            flush=True,
        )
        return {"card": card, "report": rep}

    shard_results = []
    attempted = set()
    pending = cards
    with ThreadPoolExecutor(max_workers=effective_workers) as pool:
        for round_no in range(max_followup_rounds + 1):
            # Merge in assignment order, independently of thread completion order.
            futures = [(card, pool.submit(_run_worker, card)) for card in pending]
            for card, future in futures:
                try:
                    shard_results.append(future.result())
                except Exception as exc:
                    shard_results.append({"card": card, "report": {
                        "investigation_status": "interrupted",
                        "interruption_reason": f"{type(exc).__name__}: {str(exc)[:200]}",
                    }})
            merged = merge_blind_swarm_reports(shard_results, repo=repo, upstream=upstream)
            if round_no == max_followup_rounds:
                break
            pending = _handoff_cards(merged, cards, attempted, round_no + 1, max_handoffs_per_round)
            if not pending:
                break
    if enable_critic and merged["issue_summary"]["supported"]:
        print("[full_repo_swarm] Stage 3 Independent Critic starting...", file=sys.stderr, flush=True)
        critic = model_factory()
        try:
            merged = run_critic_pass(merged, critic, repositories={
                "target": _clone_repo_handle(repo), "upstream": _clone_repo_handle(upstream)})
        finally:
            if hasattr(critic, "close"):
                critic.close()
        print(f"[full_repo_swarm] Stage 3 Critic DONE: {merged.get('critic_summary')}", file=sys.stderr, flush=True)
    return merged
