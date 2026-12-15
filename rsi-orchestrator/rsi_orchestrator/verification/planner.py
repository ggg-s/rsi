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
    "aiv",
    "hbm",
    "oom",
    "显存",
    "npugraph",
    "cudagraph",
    "stream",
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


def triage_issue(issue: dict) -> dict:
    """Classify an rsi-analysis issue into a concrete verification route and e2e metadata."""
    blob = " ".join(
        str(issue.get(k) or "")
        for k in ("phase", "question", "resource", "configuration", "observation", "decision")
    ).lower()

    has_hw = any(k in blob for k in HARDWARE_KEYWORDS)
    has_cfg = any(k in blob for k in CONFIG_KEYWORDS)
    has_offload = any(k in blob for k in OFFLOAD_KEYWORDS)
    has_kv = any(k in blob for k in KV_KEYWORDS)
    has_router = any(k in blob for k in ROUTER_KEYWORDS)

    # Control-plane offload / router / pure KV issues are best verified in mock-runtime (L2/L1).
    if has_offload:
        route = "mock-e2e"
        level = "L2"
        entry = "http:/v1/completions"
        observe = "http;log;offload_hook;kv_contract"
        control = "disable_or_serialize_trigger_condition_control"
        notes = "mock-e2e: control-plane KV/offload path executable on mock-runtime"
    elif has_router and not has_hw:
        route = "mock-e2e"
        level = "L2"
        entry = "http:/v1/completions"
        observe = "http;log;prefix_hit_rate;dp_rank_dispatch"
        control = "dedicated_port_per_dp_rank_control"
        notes = "mock-e2e: verify X-data-parallel-rank dispatch and prefix cache locality"
    elif has_hw and has_cfg:
        route = "l4-and-real-npu"
        level = "L4"
        entry = f"analysis:{_primary_path(issue)}"
        observe = "config_guard;budget_formula;comm_ledger"
        control = "safe_config_guard_enabled_control"
        notes = "L4 config/budget guard testable on CPU; real HBM OOM or HCCL deadlock requires 910B hardware"
    elif has_hw:
        route = "real-npu"
        level = "L4"
        entry = f"analysis:{_primary_path(issue)}"
        observe = "comm_ledger;runtime_pool;real_npu_trace"
        control = "NA:requires_real_910b_hardware_for_stream_or_hbm_repro"
        notes = "real-npu: mock_hcom/HBM accounting cannot reproduce real NPU stream deadlock or HBM fragmentation"
    elif has_kv:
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

    hint = issue.get("verification_hint") or {}
    required = list(dict.fromkeys(hint.get("required_levels") or []))
    if any(item not in ("L1", "L2", "L3", "L4") for item in required):
        raise ValueError("Invalid verification_hint.required_levels")
    if route == "mock-e2e":
        if has_router or any(cue in blob for cue in _HTTP_CUES):
            level = "L1"
        if "L1" in required or level == "L1":
            level = "L1"
        elif "L3" in required:
            level = "L3"
        elif required == ["L4"]:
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
