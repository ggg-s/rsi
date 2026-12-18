"""Validate the lifecycle map and report which stages were actually reviewed."""

import re

LIFECYCLE_PHASES = {
    "ingress": "请求接入",
    "scheduling": "调度",
    "prefill": "Prefill",
    "kv_transfer": "KV 传输",
    "decode": "Decode",
    "response_cleanup": "响应与清理",
}

# Orthogonal cross-cutting system dimensions activated on demand by topology/scenario/symptom/diff.
CROSS_CUTTING_PHASES = {
    "cross_replica_sync": "跨副本与集合通信一致性",
    "execution_mode_parity": "执行态与图编译等价性",
    "async_step_handoff": "跨步异步与状态机交接",
}

ALL_PHASES = {**LIFECYCLE_PHASES, **CROSS_CUTTING_PHASES}

# Reading prompts for a handoff. The model chooses the route and can use any method.
PHASE_GUIDES = {
    "ingress": ("请求进入调度前，身份、长度和结束条件由谁转换或校验？", ["producer_consumer", "state_transitions"]),
    "scheduling": ("准入、抢占和恢复分别把哪些块和状态交给执行方？", ["state_transitions", "ownership"]),
    "prefill": ("真实写入的 KV、有效长度和完成信号如何交给下游？", ["producer_consumer", "event_ordering"]),
    "kv_transfer": ("谁把传输成功或部分失败映射回同一请求的块，何时允许消费？", ["participant_consistency", "producer_consumer", "event_ordering"]),
    "decode": ("首个或后续解码步实际读哪一代 KV、哪个有效位置？", ["producer_consumer", "ownership"]),
    "response_cleanup": ("最后输出、取消、迟到回调分别由谁收尾，何时允许资源复用？", ["state_transitions", "ownership", "event_ordering"]),
    "cross_replica_sync": (
        "同一 step 内不同并行副本（有活 rank vs dummy_run 空转、prefill vs decode、DP/EP/TP/PP）发起的集合通信"
        "（all_reduce/all_gather/reduce_scatter/all_to_all/broadcast）次数、顺序、形状与条件守卫是否严格对称？",
        ["participant_consistency", "event_ordering", "state_transitions"],
    ),
    "execution_mode_parity": (
        "eager、ACL/CUDA Graph capture/replay、torch.compile/piecewise 与 padding/dummy 路径在 ForwardContext、"
        "缓冲区形状、无效/负槽位（如 -1）与状态副作用上是否严格等价？",
        ["producer_consumer", "state_transitions", "ownership"],
    ),
    "async_step_handoff": (
        "跨步异步调度（Step t -> Step t+1）、抢占、跳过（skip/fallback）或早退时，持久化状态类型/形状、"
        "异步流事件同步与物理块复用时机是否一致？",
        ["state_transitions", "event_ordering", "ownership"],
    ),
}

_CROSS_REPLICA_TEXT_RE = re.compile(
    r"(?:--(?:data-parallel-size|dp-size|dp)\s+(?:[2-9]|\d{2,})|data_parallel_size\s*[=:]\s*(?:[2-9]|\d{2,})|"
    r"--enable-expert-parallel|--enable-dp-attention|--(?:ep-size|ep)\s+(?:[2-9]|\d{2,})|"
    r"expert_parallel|dp_size\s*[=:]\s*(?:[2-9]|\d{2,})|"
    r"--(?:tensor-parallel-size|tp-size|tp)\s+(?:[2-9]|\d{2,})|--(?:pipeline-parallel-size|pp-size|pp)\s+(?:[2-9]|\d{2,})|"
    r"\b(?:all_reduce|all_gather|reduce_scatter|all_to_all|hccl|nccl|dummy_run|deadlock|hang|挂死|卡死|多卡|跨\s*rank)\b)",
    re.I,
)
_EXEC_MODE_TEXT_RE = re.compile(
    r"(?:FULL_DECODE_ONLY|FULL_AND_PIECEWISE|PIECEWISE|cudagraph|cuda[-_]graph|aclgraph|acl_graph|"
    r"npugraph|npu_graph|torch\.compile|compilation|triton|enforce[-_]eager|dspark|dflash)",
    re.I,
)
_ASYNC_STEP_TEXT_RE = re.compile(
    r"(?:--async-scheduling|async_scheduling|overlap[-_]schedul|kv_offload|SIMPLE_KV_OFFLOAD|offload|"
    r"preempt|speculative|spec_decode|draft|dspark|dflash|\bmtp\b|eagle|radix|抢占|异步调度)",
    re.I,
)

_CROSS_REPLICA_PATH_CUES = ("distributed/", "parallel", "fused_moe", "eplb", "comm", "dummy_run", "model_runner", "tp_worker")
_EXEC_MODE_PATH_CUES = ("compilation/", "acl_graph", "cudagraph", "cuda_graph", "npu_graph", "triton/", "spec_decode/", "speculative/", "attention/")
_ASYNC_STEP_PATH_CUES = ("model_runner", "scheduler", "offload", "spec_decode/", "speculative/", "kv_cache", "radix_cache")


def active_cross_cutting_phases(*, scenario=None, symptom=None, changed_paths=()) -> list[str]:
    """Select orthogonal cross-cutting dimensions activated by topology, symptom, or changed paths."""
    blob = "\n".join(str(x) for x in (scenario or "", symptom or "") if x)
    paths_low = [str(p).lower() for p in (changed_paths or ())]
    active: list[str] = []

    if _CROSS_REPLICA_TEXT_RE.search(blob) or any(
        any(cue in p for cue in _CROSS_REPLICA_PATH_CUES) for p in paths_low
    ):
        active.append("cross_replica_sync")
    if _EXEC_MODE_TEXT_RE.search(blob) or any(
        any(cue in p for cue in _EXEC_MODE_PATH_CUES) for p in paths_low
    ):
        active.append("execution_mode_parity")
    if _ASYNC_STEP_TEXT_RE.search(blob) or any(
        any(cue in p for cue in _ASYNC_STEP_PATH_CUES) for p in paths_low
    ):
        active.append("async_step_handoff")
    return active


def phase_guide(phase):
    question, methods = PHASE_GUIDES[phase]
    return {"handoff_question": question, "suggested_method_ids": methods}


def text_field(value, name, max_length=4000):
    if not isinstance(value, str) or not value.strip() or len(value) > max_length:
        raise ValueError(f"{name} must be non-empty text up to {max_length} characters")
    return value.strip()


def items(value, name, minimum=0, maximum=8):
    if not isinstance(value, list) or not minimum <= len(value) <= maximum:
        raise ValueError(f"{name} must be an array with {minimum} to {maximum} entries")
    return value


CALL_CHAIN_EDGES = ("activation", "producer", "handoff", "consumer", "guard")


def call_chain(sources, value, *, require_closed=False, salvage=False):
    """Validate source anchors, leaving route/identity reasoning to the model."""
    if value is None:
        if require_closed:
            raise ValueError("A finding needs call_chain evidence for activation, producer, handoff, consumer and guard")
        return None
    if not isinstance(value, dict) or not isinstance(value.get("edges"), dict):
        raise ValueError("call_chain must contain resource, configuration and an edges object")
    result = {key: text_field(value.get(key), f"call_chain {key}") for key in ("resource", "configuration")}
    edges = {}
    for name in CALL_CHAIN_EDGES:
        edge = value["edges"].get(name, {"gap": "尚缺该调用链环节的源码证据"})
        if not isinstance(edge, dict):
            raise ValueError(f"call_chain {name} must be an object")
        if "gap" in edge:
            edges[name] = {"gap": text_field(edge["gap"], f"{name} gap")}
            continue
        try:
            raw_evidence = edge.get("evidence")
            if not isinstance(raw_evidence, dict):
                got_keys = sorted(edge.keys())
                raise ValueError(
                    f"call_chain.edges.{name}.evidence is missing (got edge keys {got_keys}); "
                    'expected {"evidence": {"read_id": "...", "start": 1, "end": 5}, '
                    '"anchor": "<exact whole behavior line>", "identity": "...", "observation": "..."}'
                )
            try:
                citation = sources.cite(raw_evidence)
            except (ValueError, TypeError, KeyError) as cite_err:
                raise ValueError(f"call_chain.edges.{name}.evidence: {cite_err}") from cite_err
            anchor = text_field(edge.get("anchor"), f"call_chain.edges.{name}.anchor")
            from rsi_analysis.core.evidence_protocol import align_anchor_line
            anchor = align_anchor_line(anchor, [citation])
            if anchor not in [line.strip() for line in citation["code"].splitlines()]:
                raise ValueError(f"call_chain.edges.{name}.anchor must quote a whole line within its evidence")
            if re.match(r"^(#|//|/\*|(?:async\s+)?def\s|class\s|import\s|from\s|fn\s|func\s)", anchor):
                raise ValueError(f"call_chain.edges.{name}.anchor needs behavior or dispatch, not a declaration/import/comment")
            identity_val = edge.get("identity") if edge.get("identity") not in (None, "") else result["resource"]
            edges[name] = {
                "evidence": citation,
                "anchor": anchor,
                "identity": text_field(identity_val, f"call_chain.edges.{name}.identity"),
                "observation": text_field(edge.get("observation"), f"call_chain.edges.{name}.observation"),
            }
        except (ValueError, TypeError, KeyError) as error:
            if not salvage:
                raise
            edges[name] = {"gap": "源码证据校验未通过：" + str(error)}
            result.setdefault("rejected_edges", []).append({"edge": name, "error": str(error)})
    missing = [name for name, edge in edges.items() if "gap" in edge]
    if require_closed and missing:
        raise ValueError("Finding call_chain is open at " + ", ".join(missing) + "; read the actual route or retain an open question")
    return {**result, "edges": edges, "missing": missing, "status": "open" if missing else "closed"}


def lifecycle_plan(sources, scenario, stages, focus, *, previous=None):
    by_phase = {s["phase"]: s for s in previous["stages"]} if previous else {}
    phases = set()
    for stage in items(stages, "stages", minimum=0 if previous else 1, maximum=6):
        identifier = text_field(stage["id"], "stage id")
        if not re.fullmatch(r"S[1-9][0-9]?", identifier):
            raise ValueError("Use stage IDs such as S1 or S2")
        kind, status = stage["kind"], stage["status"]
        phase = text_field(stage["phase"], "phase")
        if phase not in LIFECYCLE_PHASES or phase in phases:
            raise ValueError("Use distinct, known lifecycle phases")
        phases.add(phase)
        if kind not in ("entry", "handoff", "completion", "cleanup"):
            raise ValueError(f"Invalid stage kind for {identifier}")
        if (phase == "ingress" and kind != "entry") or (phase == "response_cleanup" and kind not in ("completion", "cleanup")):
            raise ValueError("Ingress must be an entry and response/cleanup must be a completion or cleanup")
        if status not in ("mapped", "external", "unresolved", "not_applicable"):
            raise ValueError(f"Invalid mapping status for {identifier}")
        minimum = 1 if status in ("mapped", "not_applicable") else 0
        evidence = items(stage["evidence"], "stage evidence", minimum=minimum, maximum=3)
        checks = items(stage["checks"], "checks", minimum=int(status == "mapped"), maximum=4)
        by_phase[phase] = {
            "id": identifier, "phase": phase, "kind": kind, "status": status,
            **{name: text_field(stage[name], name) for name in ("name", "input", "output", "condition")},
            "evidence": [sources.cite(reference) for reference in evidence],
            "checks": [text_field(check, "check") for check in checks],
        }
    ordered = [by_phase[p] for p in LIFECYCLE_PHASES if p in by_phase]
    mapped = {stage["id"]: stage for stage in ordered}
    if len(mapped) != len(ordered):
        raise ValueError("Stage IDs must be unique across the accumulated plan")

    priority = []
    for stage_id in items(focus, "focus", maximum=6):
        stage_id = text_field(stage_id, "focus stage")
        if stage_id not in mapped or mapped[stage_id]["status"] != "mapped" or stage_id in priority:
            raise ValueError("Focus must contain distinct mapped stage IDs")
        priority.append(stage_id)
    return {"scenario": text_field(scenario, "scenario"), "stages": ordered, "focus": priority}


def report_plan(plan):
    """Account for untouched phases without claiming evidence for them."""
    phases = {stage["phase"]: stage for stage in plan["stages"]}
    used = {stage["id"] for stage in phases.values()}
    unused = (f"S{i}" for i in range(1, 100) if f"S{i}" not in used)
    for phase, label in LIFECYCLE_PHASES.items():
        if phase not in phases:
            kind = {"ingress": "entry", "response_cleanup": "cleanup"}.get(phase, "handoff")
            phases[phase] = {
                "id": next(unused), "phase": phase, "kind": kind, "name": label,
                "status": "unresolved", "condition": "本轮未建立此环节的源码路径",
                "input": "未知", "output": "未知", "checks": [], "evidence": [],
            }
    return {**plan, "stages": [phases[p] for p in LIFECYCLE_PHASES]}


def stage_coverage(sources, lifecycle, stage_reviews, methods, patterns=()):
    by_method = {method["id"]: method for method in methods}
    by_pattern = {pattern["id"]: pattern for pattern in patterns}
    coverage = {}
    for stage in lifecycle["stages"]:
        status = "mapped_only" if stage["status"] == "mapped" else stage["status"]
        coverage[stage["id"]] = {
            "stage_id": stage["id"], "phase": stage["phase"], "status": status,
            "reason": stage["condition"] if status in ("external", "unresolved", "not_applicable") else "尚未提交详细检查证据",
        }
    for review in items(stage_reviews, "stage_reviews", maximum=len(coverage)):
        stage_id = text_field(review["stage_id"], "review stage ID")
        if stage_id not in coverage or coverage[stage_id]["status"] != "mapped_only":
            raise ValueError("A stage review requires a mapped stage and can appear only once")
        evidence = review["evidence"]
        if not isinstance(evidence, list) or not evidence:
            raise ValueError("review evidence must be a non-empty array")
        applications = []
        used = set()
        for application in items(review["methods"], "review methods", minimum=1, maximum=len(methods)):
            method_id = text_field(application["method_id"], "method ID")
            if method_id not in by_method or method_id in used:
                raise ValueError("Use distinct IDs from the provided analysis methods")
            used.add(method_id)
            outcome = application["outcome"]
            if outcome not in ("risk_supported", "risk_refuted", "unresolved"):
                raise ValueError("Method outcome must be risk_supported, risk_refuted or unresolved")
            applications.append({
                "method_id": method_id, "outcome": outcome,
                **{key: text_field(application[key], key) for key in ("question", "observation", "countercheck")},
            })
            if outcome == "unresolved" and "next_read" in application:
                applications[-1]["next_read"] = text_field(application["next_read"], "next decisive read")
            phase = coverage[stage_id]["phase"]
            references = []
            for identifier in items(application.get("pattern_ids", []), "community pattern IDs"):
                pattern = by_pattern.get(text_field(identifier, "pattern ID"))
                if not pattern or phase not in pattern["phases"] or method_id not in pattern["method_ids"]:
                    raise ValueError(f"Pattern {identifier} is unavailable for {phase}/{method_id}")
                references.append({"kind": "pattern", "id": identifier, "sources": pattern["sources"]})
            refinements = {r["id"]: r for r in by_method[method_id].get("refinements", []) if phase in r["phases"]}
            for identifier in items(application.get("refinement_ids", []), "learned refinement IDs"):
                refinement = refinements.get(text_field(identifier, "refinement ID"))
                if not refinement:
                    raise ValueError(f"Refinement {identifier} is unavailable for {phase}/{method_id}")
                references.append({"kind": "refinement", "id": identifier, "sources": refinement["sources"]})
            if references:
                applications[-1]["community_references"] = references
        coverage[stage_id] = {
            "stage_id": stage_id, "phase": coverage[stage_id]["phase"], "status": "reviewed",
            "summary": text_field(review["summary"], "review summary"),
            "methods": applications,
            "evidence": [sources.cite(reference) for reference in evidence],
        }
        if "call_chain" in review:
            coverage[stage_id]["call_chain"] = call_chain(sources, review["call_chain"])
    return coverage
