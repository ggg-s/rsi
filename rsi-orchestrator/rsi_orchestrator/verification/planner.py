"""Select verification tasks and execution routes before dispatch."""
from pathlib import Path


def verification_issues(report: dict) -> list:
    """Keep duplicate records for audit in the source report, never schedule them twice."""
    if report.get("analysis_schema", "rsi.analysis/v1") != "rsi.analysis/v1":
        raise ValueError("Unsupported analysis report schema")
    return [issue for issue in report.get("issues") or []
            if (issue.get("critic_review") or {}).get("verdict") != "DUPLICATE"]


HARDWARE_KEYWORDS = (
    "hccl",
    "deadlock",
    "死锁",
    "multistream",
    "多流",
    "npu_stream",
    "npu stream",
    "cuda_stream",
    "cuda stream",
    "aclrtstream",
    "current_stream",
    "record_stream",
    "aiv",
    "hbm",
    "oom",
    "显存",
    "npugraph",
    "cudagraph",
)
CONFIG_KEYWORDS = (
    "ascend_config",
    "config",
    "配置",
    "校验",
    "guard",
    "buffsize",
    "utilization",
    "预算",
    "budget",
)
OFFLOAD_KEYWORDS = ("offload", "卸载", "换出", "flush", "swap")
KV_KEYWORDS = ("kv", "prefix", "block", "cache", "缓存", "slot", "page")
ROUTER_KEYWORDS = ("vllm-router", "cache_aware", "data-parallel-rank", "单端口", "路由", "worker-urls", "router")


def _primary_path(issue: dict) -> str:
    for ref in issue.get("evidence") or []:
        if isinstance(ref, dict) and ref.get("path"):
            return Path(ref["path"]).name
    chain = issue.get("call_chain") or {}
    for edge in (chain.get("edges") or {}).values():
        ref = (edge or {}).get("evidence") or {}
        if ref.get("path"):
            return Path(ref["path"]).name
    return "config_check.py"


VALID_HINT_SURFACES = (
    "control_flow",
    "collective_symmetry",
    "config_budget",
    "kv_lifecycle",
    "http_routing",
    "real_hardware_timing",
)


def triage_issue(issue: dict) -> dict:
    """Classify an rsi-analysis issue into a concrete verification route and e2e metadata (hybrid hint + deterministic rules)."""
    blob = " ".join(
        str(issue.get(k) or "")
        for k in ("phase", "question", "resource", "configuration", "observation", "decision")
    ).lower()

    hint = issue.get("verification_hint") if isinstance(issue.get("verification_hint"), dict) else {}
    required = list(dict.fromkeys(hint.get("required_levels") or []))
    if any(item not in ("L1", "L2", "L3", "L4") for item in required):
        raise ValueError("Invalid verification_hint.required_levels")
    surface = str(hint.get("surface") or "").strip().lower()
    if surface and surface not in VALID_HINT_SURFACES:
        surface = ""
    hint_real_hw = hint.get("requires_real_hardware")
    if not isinstance(hint_real_hw, bool):
        hint_real_hw = None

    has_hw = any(k in blob for k in HARDWARE_KEYWORDS)
    has_cfg = any(k in blob for k in CONFIG_KEYWORDS)
    has_offload = any(k in blob for k in OFFLOAD_KEYWORDS)
    has_kv = any(k in blob for k in KV_KEYWORDS)
    has_router = any(k in blob for k in ROUTER_KEYWORDS)

    # Hybrid override: structured LLM verification_hint disambiguates control-plane / mock_hcom bugs
    # from true physical NPU multi-stream/HBM bugs, while deterministic guardrails enforce environment constraints.
    software_surface = surface in ("control_flow", "collective_symmetry", "kv_lifecycle", "config_budget", "http_routing")
    force_real_hw = (hint_real_hw is True) or (surface == "real_hardware_timing")
    allow_mock_for_hw_kw = (hint_real_hw is False) or software_surface

    if surface == "http_routing":
        route = "mock-e2e"
        level = "L1"
        entry = "http:/v1/completions"
        observe = "http;log;prefix_hit_rate;dp_rank_dispatch" if has_router else "http;log;ingress_contract"
        control = "dedicated_port_per_dp_rank_control" if has_router else "baseline_without_trigger_condition_control"
        notes = "mock-e2e: explicit HTTP/router ingress verification"
    elif force_real_hw:
        if has_cfg or "L4" in required:
            route = "l4-and-real-npu"
            level = "L4"
            entry = f"analysis:{_primary_path(issue)}"
            observe = "config_guard;budget_formula;comm_ledger"
            control = "safe_config_guard_enabled_control"
            notes = "L4 config/budget guard testable on CPU; real HBM OOM or HCCL deadlock requires 910B/910C hardware"
        else:
            route = "real-npu"
            level = "L4"
            entry = f"analysis:{_primary_path(issue)}"
            observe = "comm_ledger;runtime_pool;real_npu_trace"
            control = "NA:requires_real_910b_hardware_for_stream_or_hbm_repro"
            notes = "real-npu: physical NPU multi-stream timing or HBM fragmentation requires real hardware"
    elif surface == "collective_symmetry":
        route = "mock-e2e"
        level = "L2"
        entry = "http:/v1/completions"
        observe = "http;log;comm_ledger;engine_probe"
        control = "symmetric_rank_collective_participation_control"
        notes = "mock-e2e: rank/branch collective symmetry verifiable via mock_hcom ledger"
    elif surface == "config_budget" and not has_hw:
        route = "mock-e2e"
        level = "L4"
        entry = f"analysis:{_primary_path(issue)}"
        observe = "config_guard;budget_formula"
        control = "safe_config_guard_enabled_control"
        notes = "mock-e2e: deterministic config/budget invariant check"
    elif has_offload:
        route = "mock-e2e"
        level = "L2"
        entry = "http:/v1/completions"
        observe = "http;log;offload_hook;kv_contract"
        control = "disable_or_serialize_trigger_condition_control"
        notes = "mock-e2e: control-plane KV/offload path executable on mock-runtime"
    elif has_router and (not has_hw or allow_mock_for_hw_kw):
        route = "mock-e2e"
        level = "L2"
        entry = "http:/v1/completions"
        observe = "http;log;prefix_hit_rate;dp_rank_dispatch"
        control = "dedicated_port_per_dp_rank_control"
        notes = "mock-e2e: verify X-data-parallel-rank dispatch and prefix cache locality"
    elif has_hw and has_cfg and not (allow_mock_for_hw_kw and surface in ("control_flow", "kv_lifecycle")):
        route = "l4-and-real-npu"
        level = "L4"
        entry = f"analysis:{_primary_path(issue)}"
        observe = "config_guard;budget_formula;comm_ledger"
        control = "safe_config_guard_enabled_control"
        notes = "L4 config/budget guard testable on CPU; real HBM OOM or HCCL deadlock requires 910B hardware"
    elif has_hw and not allow_mock_for_hw_kw:
        route = "real-npu"
        level = "L4"
        entry = f"analysis:{_primary_path(issue)}"
        observe = "comm_ledger;runtime_pool;real_npu_trace"
        control = "NA:requires_real_910b_hardware_for_stream_or_hbm_repro"
        notes = "real-npu: mock_hcom/HBM accounting cannot reproduce real NPU stream deadlock or HBM fragmentation"
    elif has_kv or surface == "kv_lifecycle":
        route = "mock-e2e"
        level = "L2"
        entry = "http:/v1/completions"
        observe = "http;log;kv_contract"
        control = "disable_or_serialize_trigger_condition_control"
        notes = "mock-e2e: control-plane KV/prefix path executable on mock-runtime"
    else:
        route = "mock-e2e"
        level = "L2"
        entry = "http:/v1/completions"
        observe = "http;log;engine_probe"
        control = "baseline_without_trigger_condition_control"
        notes = "mock-e2e: verify state transition and error path under mock-runtime"

    if route == "mock-e2e":
        non_http_surface = surface in ("control_flow", "collective_symmetry", "kv_lifecycle", "config_budget")
        if has_router or (not non_http_surface and any(cue in blob for cue in _HTTP_CUES)):
            level = "L1"
        if "L1" in required or level == "L1":
            level = "L1"
        elif "L3" in required:
            level = "L3"
        elif required == ["L4"] or level == "L4":
            level = "L4"
            entry = f"analysis:{_primary_path(issue)}"
    return {
        "required_levels": list(dict.fromkeys([level, *required])),
        "required_evidence": list(hint.get("required_evidence") or []),
        "route": route,
        "level": level,
        "entry": entry,
        "observe": observe,
        "control": control,
        "notes": notes,
        **({"surface": surface} if surface else {}),
        **({"requires_real_hardware": hint_real_hw} if hint_real_hw is not None else {}),
    }


_HTTP_CUES = (
    "/v1/completions",
    "/v1/chat/completions",
    "vllm serve",
    "openai_serving",
    "api_server",
    "http",
    "ingress",
    "router",
    "x-data-parallel-rank",
)


def select_verification_level(
    issue: dict,
    triage: dict,
    resolved_executor: str,
    *,
    http_serve_available: bool = False,
) -> dict:
    """Use the hardening playbook levels. Never relabel a missing HTTP run as complete."""
    required = triage["required_levels"]
    level = triage["level"]
    mock = resolved_executor in ("rsimock", "remote_rsimock")
    evidence = list(triage["required_evidence"])
    if "L1" in required:
        evidence.append("http_status")
    if "L3" in required:
        evidence.append("content_comparison")
    if triage["route"] == "real-npu":
        mode, reason = "skip_hardware", "real_npu_hardware_only"
    elif "L1" in required:
        if mock and http_serve_available:
            mode, reason = "rsimock_http", "http_serving_or_router_lifecycle"
        else:
            mode, reason = "unavailable", "HTTP service required for request-level verification"
    elif not mock and any(lvl in ("L2", "L3") for lvl in
                          (issue.get("verification_hint") or {}).get("required_levels", [])):
        mode, reason = "unavailable", "Requested runtime evidence requires the Mock runtime"
    elif mock:
        mode, reason = "rsimock_module", "real_module_in_mock_runtime"
    else:
        level, mode, reason = "L4", "local_unit", "isolated_local_python_probe"
        required = ["L4"]
    plan = {**triage, "level": level, "execution_mode": mode, "reason": reason,
            "required_levels": required, "required_evidence": list(dict.fromkeys(evidence))}
    if mode == "local_unit" and triage["route"] == "mock-e2e":
        plan.update(route="local-unit", entry=f"analysis:{_primary_path(issue)}",
                    observe="observed;expected", notes="Local deterministic check only")
    return plan


def active_plan(category: str, executor: str) -> dict:
    return {"route": f"active_mock_probe:{category}", "level": "L4" if executor == "local" else "L2",
            "execution_mode": "active_mock_probe", "reason": f"Mock-First active probe ({category})"}



def manifest_entry(level: str, entry: str, fallback: str = "") -> str:
    if level == "L1":
        return entry if entry.startswith("http:") else fallback
    if level == "L4" and not entry.startswith("analysis:"):
        return "analysis:" + entry
    return entry
