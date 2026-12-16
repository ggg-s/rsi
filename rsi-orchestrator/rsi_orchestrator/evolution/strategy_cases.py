"""Direct functional comparisons for policies that a static PR run cannot exercise."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from .code_policy import DIRECT


def identity(case):
    op = case["operation"]
    if op not in DIRECT or not isinstance(case.get("inputs"), dict) or "expected_output" not in case:
        raise ValueError("Unknown strategy operation, missing inputs or missing reference output")
    # Neither a changed label nor a new projection creates a fresh input.
    encoded = json.dumps([op, case["inputs"]], sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def evaluate(case, root):
    identity(case)
    operation = case["operation"]
    # Do not send the id, expected result, projection or score to candidate code.
    payload = {"operation": operation, "inputs": case["inputs"], "source": DIRECT[operation]}
    with tempfile.TemporaryDirectory() as tmp:
        proc = subprocess.run(
            [sys.executable, "-I", "-B", str(Path(__file__).with_name("strategy_worker.py")), str(root.resolve())],
            cwd=tmp, input=json.dumps(payload), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=15,
            env={"PYTHONUTF8": "1"}, check=True,
        )
    response = json.loads(proc.stdout)
    output = response["result"]
    for part in case.get("field", []):
        if isinstance(output, dict) and part in output:
            output = output[part]
        elif isinstance(output, list) and isinstance(part, int) and 0 <= part < len(output):
            output = output[part]
        else:
            output = None
            matched = False
            break
    else:
        matched = json.dumps(output, sort_keys=True, allow_nan=False) == json.dumps(
            case["expected_output"], sort_keys=True, allow_nan=False)
    expected = case["expected_decision"]
    positive = expected == "REQUEST_CHANGES"
    actual = "REQUEST_CHANGES" if matched == positive else "APPROVE"
    return {
        "case_id": case["id"], "kind": "strategy", "operation": operation,
        "expected_decision": expected, "actual_decision": actual, "hit": matched,
        "false_positive": not positive and not matched, "investigation_status": "converged",
        "outcome": ("HIT" if matched else "MISS") if positive else ("TRUE_NEGATIVE" if matched else "FALSE_POSITIVE"),
        "matched_defect_ids": ["D1"] if matched and positive else [],
        "defect_total": int(positive), "defect_hits": int(matched and positive),
        "rounds": 1, "controller_errors": 0, "executed_helpers": response["executed"],
        "comparison": {"inputs": case["inputs"], "field": case.get("field", []),
                       "observed": output, "expected": case["expected_output"]},
    }


def require_gain(operation, baseline, candidate, *, framework=False):
    if isinstance(operation, list):
        if not framework:
            for op in operation:
                require_gain(op, baseline, candidate)
            return
        # A refactor may preserve helper behavior. Every impacted entry point needs
        # positive and control coverage, and at least one must improve on this split.
        old = {r["case_id"]: r for r in baseline["cases"]}
        improved = False
        for op in operation:
            rows = [r for r in candidate["cases"] if r.get("operation") == op]
            if {r["expected_decision"] for r in rows} != {"APPROVE", "REQUEST_CHANGES"}:
                raise ValueError(f"Missing target or control coverage for {op}")
            if any(old[r["case_id"]].get("operation") != op for r in rows):
                raise ValueError("Operation changed across comparison")
            improved |= any(r["hit"] and not old[r["case_id"]]["hit"] for r in rows)
        if not improved:
            raise ValueError("No improvement on an affected framework entry point")
        return
    if not operation:
        return
    old = {r["case_id"]: r for r in baseline["cases"] if r.get("operation") == operation}
    if not any(r.get("operation") == operation and r.get("hit") and r["case_id"] in old
               and not old[r["case_id"]].get("hit") for r in candidate["cases"]):
        raise ValueError("Missing direct improvement for the edited strategy")
