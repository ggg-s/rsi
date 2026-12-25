"""Interpret experiment evidence independently of execution backends."""
from __future__ import annotations

import re

_HARNESS_NOISE_PATTERNS = (
    "pytorch is not linked with support for npu devices",
    "state must be an npu tensor",
    "libtorch_npu.so",
    "returned null without setting an exception",
    "rtgetsocversion failed",
    "_vllmmissingsubmodulefinder",
    "has non-string __file__",
    "type object '__file__'",
    "type object 'tensor' has no attribute 'is_npu'",
    "device properties not initialized",
    "init_device_properties_triton",
    "module 'vllm' has no attribute 'v1'",
    "module vllm has no attribute v1",
    "no module named 'vllm_ascend.vllm_ascend_c'",
    "no module named 'triton_kernels'",
    "internaltorchdynamoerror: attributeerror",
)


_GENUINE_CODE_ERROR_PATTERNS = (
    "unboundlocalerror",
    "nameerror",
    "zerodivisionerror",
    "indexerror",
    "keyerror",
    "valueerror",
    "typeerror",
    "assertionerror",
    "size does not match",
    "shape mismatch",
    "dimension out of range",
    "cannot be broadcast",
    "invalid shape",
    "invalid index",
)


def _is_harness_noise(detail: str) -> bool:
    low = str(detail or "").lower()
    if not any(pat in low for pat in _HARNESS_NOISE_PATTERNS):
        return False
    # If a multi-check probe reports multiple failures and at least one segment
    # contains a genuine code error without any harness/env noise marker, do not
    # discard the entire probe as pure environment noise.
    segments = [seg.strip() for seg in re.split(r"[;|\n]+", low) if seg.strip()]
    if len(segments) > 1:
        for seg in segments:
            if not any(pat in seg for pat in _HARNESS_NOISE_PATTERNS) and any(
                err in seg for err in _GENUINE_CODE_ERROR_PATTERNS
            ):
                return False
    return True


def _classify_verdict(exec_res: dict, *, require_closed_loop: bool = False, plan: dict | None = None) -> tuple[str, str]:
    """Map raw before/after execution results into objective manifest verdicts."""
    if exec_res.get("schema", "rsi.execution/v1") != "rsi.execution/v1":
        return "INCONCLUSIVE", "Unsupported execution evidence schema"
    # Also handle historical/remote runners that ran both phases on fallback.
    skew = (exec_res.get("vllm_env_adapter") or {}).get("in_repo_patch_skew")
    if skew:
        return "INCONCLUSIVE", f"ENV_MISMATCH: required upstream patch failed: {skew}"
    before = exec_res.get("before_fix") or {}
    after = exec_res.get("after_fix")
    b_status = str(before.get("status") or "").upper()
    b_detail = str(before.get("detail") or "")

    gate = exec_res.get("gate")
    if (gate is not None and gate.get("passed") is not True) or exec_res.get("closed_loop_passed") is False:
        return "INCONCLUSIVE", "Execution gate or closed-loop verification failed"
    for label, phase in (("before_fix", before), ("after_fix", after or {})):
        if label == "after_fix" and after is None:
            continue
        if str(phase.get("status")).upper() == "NOT_TRIGGERED":
            detail = str(phase.get("detail") or "")
            if _is_harness_noise(detail) or re.search(r"ModuleNotFoundError|No module named|target module not loadable", detail, re.I):
                return "INCONCLUSIVE", f"ENV_MISMATCH: {label} cannot establish non-trigger: {detail}"
        missing = [key for key in (plan or {}).get("required_evidence", []) if phase.get(key) in (None, "", [], {})]
        if missing:
            return "INCONCLUSIVE", f"{label} missing required evidence: {', '.join(missing)}"
        entry = phase.get("target_entry_checked")
        if entry and (not isinstance(phase.get("target_entry_hits"), int) or phase["target_entry_hits"] < 1):
            return "INCONCLUSIVE", f"TARGET_NOT_REACHED: {label} did not execute {entry} (hits=0)"
    if b_status == "CONFIRMED":
        if _is_harness_noise(b_detail):
            return "INCONCLUSIVE", f"ENV_MISMATCH: harness/env artifact ignored: {b_detail}"
        if after is not None:
            a_status = str(after.get("status") or "").upper()
            a_detail = str(after.get("detail") or "")
            if a_status == "NOT_TRIGGERED":
                return "CONFIRMED", f"before=CONFIRMED ({b_detail}); after_fix=NOT_TRIGGERED ({a_detail})"
            if require_closed_loop or (b_detail and b_detail == a_detail):
                return (
                    "INCONCLUSIVE",
                    f"before=CONFIRMED but after_fix did not clear error (after={a_status}: {a_detail})",
                )
            return "CONFIRMED", f"before=CONFIRMED ({b_detail}); fix_patch did not clear bug (after={a_status}: {a_detail})"
        if require_closed_loop:
            return "INCONCLUSIVE", f"before=CONFIRMED but missing after_fix closed-loop verification ({b_detail})"
        return "CONFIRMED", f"before=CONFIRMED ({b_detail})"
    if b_status == "NOT_TRIGGERED":
        return "REFUTED", f"before=NOT_TRIGGERED ({b_detail})"
    return "INCONCLUSIVE", f"before={b_status or 'UNKNOWN'} ({b_detail})"
