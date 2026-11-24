#!/usr/bin/env python3
"""Mode-A batch bridge between rsi-analysis reports and rsi-mock e2e assets.

Forward path (`export`):
  Reads an rsi-analysis JSON report, triages issues into verification routes
  (mock-e2e L1/L2/L3, L4 deterministic check, or real-npu hardware check),
  generates lint-compliant CASE.md + run.sh + source_finding.json scaffolds,
  and merges rows into e2e/manifest.tsv.

Reverse path (`feedback`):
  Reads executed verdicts (CONFIRMED / UNREACHABLE / REFUTED) from
  e2e/manifest.tsv and emits a compact prior-verification summary that can be
  fed into the next rsi-analysis run via --scenario.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import re
import stat
import sys
from pathlib import Path

MANIFEST_COLUMNS = [
    "case_id",
    "target",
    "finding",
    "level",
    "entry",
    "trigger_conditions",
    "expected_symptom",
    "control",
    "observe",
    "verdict",
    "fingerprint",
    "rerun",
    "last_run",
    "notes",
]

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


def _slugify(text: str, max_len: int = 28) -> str:
    ascii_only = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    if not ascii_only:
        return "issue"
    return ascii_only[:max_len].strip("-") or "issue"


def _sanitize_tsv(text: str, max_len: int = 180) -> str:
    cleaned = re.sub(r"[\t\r\n]+", " ", str(text or "")).strip()
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    if len(cleaned) > max_len:
        return cleaned[: max_len - 3].rstrip() + "..."
    return cleaned or "TBD"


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

    return {
        "route": route,
        "level": level,
        "entry": entry,
        "observe": observe,
        "control": control,
        "notes": notes,
    }


def _default_fingerprint(report: dict) -> str:
    snaps = report.get("snapshots") or {}
    target_rev = str(snaps.get("target") or "TBD")[:12]
    upstream_rev = str(snaps.get("upstream") or "TBD")[:12]
    return f"img=TBD;target={target_rev};upstream={upstream_rev}"


def _build_trigger_conditions(issue: dict) -> str:
    cfg = _sanitize_tsv(issue.get("configuration") or "", max_len=140)
    parts = [p.strip() for p in re.split(r"[,;，；]+", cfg) if p.strip()]
    return ";".join(parts) if parts else "TBD_trigger_condition"


def _build_expected_symptom(issue: dict) -> str:
    text = issue.get("decision") or issue.get("question") or issue.get("observation") or "TBD_symptom"
    return _sanitize_tsv(text, max_len=140)


def _render_case_md(row: dict, issue: dict, triage: dict) -> str:
    conditions = [c.strip() for c in row["trigger_conditions"].split(";") if c.strip()]
    cond_lines = "\n".join(f"{idx}. {cond}" for idx, cond in enumerate(conditions, start=1)) or "1. TBD"
    repair = issue.get("repair")
    repair_section = ""
    if repair:
        repair_text = json.dumps(repair, ensure_ascii=False, indent=2) if isinstance(repair, dict) else str(repair)
        repair_section = f"\n## 静态分析修复建议（来自 rsi-analysis）\n\n```json\n{repair_text}\n```\n"

    return (
        f"# {row['case_id']}\n\n"
        f"| 字段 | 值 |\n"
        f"|---|---|\n"
        f"| target | {row['target']} |\n"
        f"| finding | {row['finding']} |\n"
        f"| level | {row['level']} |\n"
        f"| entry | {row['entry']} |\n"
        f"| route | {triage['route']} |\n"
        f"| fingerprint | {row['fingerprint']} |\n\n"
        f"## 问题描述（来自 rsi-analysis）\n\n"
        f"- **Phase**: `{issue.get('phase', '')}`\n"
        f"- **Static Status**: `{issue.get('status', '')}`\n"
        f"- **Question**: {issue.get('question', '')}\n"
        f"- **Resource**: {issue.get('resource', '')}\n"
        f"- **Observation**: {issue.get('observation', '')}\n"
        f"{repair_section}\n"
        f"## 进入条件（谓词）\n\n"
        f"{cond_lines}\n\n"
        f"## 控制组\n\n"
        f"- 做法：{row['control']}（请按实际被测代码补充精确对照组参数或对照补丁）\n"
        f"- 期望：对照组下异常症状消失，且正常请求无退化\n\n"
        f"## 观测点\n\n"
        f"| 观测点 | 期望症状 | 实测读数 |\n"
        f"|---|---|---|\n"
        f"| {row['observe']} | {row['expected_symptom']} | <运行后填写> |\n\n"
        f"## 结论\n\n"
        f"- verdict: {row['verdict']}\n"
        f"- impact: <运行后填写实际触发后果>\n"
        f"- 局限：{row['notes']}\n\n"
        f"## 复跑\n\n"
        f"```bash\n"
        f"{row['rerun']}\n"
        f"```\n"
    )


def _render_run_sh(row: dict, triage: dict) -> str:
    return (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n\n"
        f"# Auto-generated Mode-A E2E scaffold for {row['case_id']} (finding={row['finding']}, route={triage['route']})\n"
        "# Usage: bash run.sh [trigger|control]\n"
        "MODE=\"${1:-trigger}\"\n"
        "MOCK_RUNTIME_DIR=\"${MOCK_RUNTIME_DIR:-../mock-runtime}\"\n"
        "MOCK_HARDENING_DIR=\"${MOCK_HARDENING_DIR:-.}\"\n"
        "export MOCK_AUTOLOAD=\"${MOCK_AUTOLOAD:-1}\"\n"
        "export MOCK_HARDENING=\"${MOCK_HARDENING:-1}\"\n"
        "export PYTHONPATH=\"${MOCK_RUNTIME_DIR}/mock_packages:${MOCK_HARDENING_DIR}:${PYTHONPATH:-}\"\n\n"
        "cleanup() {\n"
        "  # Clean up background processes, temporary /dev/shm segments, or containers here.\n"
        "  true\n"
        "}\n"
        "trap cleanup EXIT\n\n"
        "echo \"[${MODE}] case_id=" + row["case_id"] + " finding=" + row["finding"] + " level=" + row["level"] + "\"\n"
        "echo \"Trigger conditions: " + row["trigger_conditions"].replace('"', '\\"') + "\"\n"
        "echo \"Observe: " + row["observe"] + "\"\n"
        "echo \"TODO: implement trigger/control execution against mock-runtime or L4 harness, then update manifest.tsv verdict.\"\n"
        "exit 2\n"
    )


def export_report(
    report_path: Path,
    e2e_root: Path,
    target: str,
    *,
    include_open: bool = True,
    fingerprint: str | None = None,
    manifest_path: Path | None = None,
    today: str | None = None,
) -> list[dict]:
    """Export rsi-analysis findings into rsi-mock e2e case scaffolds and manifest.tsv."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    allowed_statuses = {"supported", "open"} if include_open else {"supported"}
    issues = [
        i for i in (report.get("issues") or [])
        if i.get("status") in allowed_statuses
        or (i.get("status") == "blocked" and (i.get("blocker") or {}).get("kind") == "runtime_evidence")
    ]

    fp = fingerprint or _default_fingerprint(report)
    run_date = today or dt.date.today().isoformat()
    manifest_file = manifest_path or (e2e_root / "e2e" / "manifest.tsv")
    manifest_file.parent.mkdir(parents=True, exist_ok=True)

    existing_rows: list[dict[str, str]] = []
    existing_ids: set[str] = set()
    if manifest_file.is_file():
        with manifest_file.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            for row in reader:
                existing_rows.append(row)
                if row.get("case_id"):
                    existing_ids.add(row["case_id"].strip())

    exported: list[dict] = []
    target_slug = _slugify(target, max_len=16)

    for issue in issues:
        issue_id = str(issue.get("id") or "I0")
        triage = triage_issue(issue)
        phase_slug = _slugify(str(issue.get("phase") or "check"), max_len=16)
        case_id = f"{target_slug}-{issue_id.lower()}-{phase_slug}"
        case_dir = e2e_root / "e2e" / "cases" / target / case_id
        case_dir.mkdir(parents=True, exist_ok=True)

        rerun_cmd = f"bash e2e/cases/{target}/{case_id}/run.sh trigger"
        row = {
            "case_id": case_id,
            "target": target,
            "finding": issue_id,
            "level": triage["level"],
            "entry": triage["entry"],
            "trigger_conditions": _build_trigger_conditions(issue),
            "expected_symptom": _build_expected_symptom(issue),
            "control": triage["control"],
            "observe": triage["observe"],
            "verdict": "NOT_RUN",
            "fingerprint": fp,
            "rerun": rerun_cmd,
            "last_run": run_date,
            "notes": triage["notes"],
        }

        (case_dir / "CASE.md").write_text(_render_case_md(row, issue, triage), encoding="utf-8")
        run_sh = case_dir / "run.sh"
        run_sh.write_text(_render_run_sh(row, triage), encoding="utf-8")
        run_sh.chmod(run_sh.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        (case_dir / "source_finding.json").write_text(
            json.dumps(issue, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        if case_id in existing_ids:
            existing_rows = [row if r.get("case_id") == case_id else r for r in existing_rows]
        else:
            existing_rows.append(row)
            existing_ids.add(case_id)

        exported.append({"case_id": case_id, "finding": issue_id, "status": issue.get("status"),
                         "route": triage["route"], "level": triage["level"], "case_dir": str(case_dir)})

    with manifest_file.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in existing_rows:
            writer.writerow({col: row.get(col, "") for col in MANIFEST_COLUMNS})

    return exported


def build_feedback(manifest_path: Path, *, target: str | None = None) -> dict:
    """Summarize verified mock verdicts from manifest.tsv for the next rsi-analysis run."""
    confirmed, unreachable, refuted, pending = [], [], [], []
    with manifest_path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if target and row.get("target", "").strip() != target:
                continue
            verdict = (row.get("verdict") or "").strip().upper()
            summary = {
                "case_id": row.get("case_id", "").strip(),
                "target": row.get("target", "").strip(),
                "finding": row.get("finding", "").strip(),
                "level": row.get("level", "").strip(),
                "trigger_conditions": row.get("trigger_conditions", "").strip(),
                "expected_symptom": row.get("expected_symptom", "").strip(),
                "notes": row.get("notes", "").strip(),
            }
            if verdict == "CONFIRMED":
                confirmed.append(summary)
            elif verdict == "UNREACHABLE":
                unreachable.append(summary)
            elif verdict == "REFUTED":
                refuted.append(summary)
            else:
                pending.append({**summary, "verdict": verdict or "NOT_RUN"})
    return {
        "manifest": str(manifest_path),
        "target_filter": target,
        "confirmed": confirmed,
        "unreachable": unreachable,
        "refuted": refuted,
        "pending": pending,
    }


def format_feedback_scenario(feedback: dict) -> str:
    """Format verified verdicts as a concise Chinese scenario addendum for rsi-analysis --scenario."""
    lines = ["## 动态验证先验结论（来自 rsi-mock manifest.tsv）"]
    if feedback["unreachable"]:
        lines.append("\n### 已证伪为不可达（UNREACHABLE，无需在相同门控条件上重复深挖）")
        for item in feedback["unreachable"]:
            lines.append(f"- [{item['finding']} / {item['case_id']}] 条件: {item['trigger_conditions']} | 说明: {item['notes']}")
    if feedback["refuted"]:
        lines.append("\n### 已动态证伪（REFUTED，现有守卫已拦住）")
        for item in feedback["refuted"]:
            lines.append(f"- [{item['finding']} / {item['case_id']}] 条件: {item['trigger_conditions']} | 说明: {item['notes']}")
    if feedback["confirmed"]:
        lines.append("\n### 已动态坐实（CONFIRMED，重点关注修复补丁与同类扩散路径）")
        for item in feedback["confirmed"]:
            lines.append(f"- [{item['finding']} / {item['case_id']}] 现象: {item['expected_symptom']} | 条件: {item['trigger_conditions']}")
    if len(lines) == 1:
        lines.append("- 当前尚无已定案的动态验证记录。")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mode-A batch bridge between rsi-analysis and rsi-mock")
    sub = parser.add_subparsers(dest="command", required=True)

    p_exp = sub.add_parser("export", help="Export rsi-analysis report issues to rsi-mock e2e scaffolds")
    p_exp.add_argument("--report", type=Path, required=True, help="Path to rsi-analysis JSON report")
    p_exp.add_argument("--e2e-root", type=Path, required=True, help="Root directory containing e2e/ (e.g. rsi-mock/mock-hardening)")
    p_exp.add_argument("--target", required=True, help="Target identifier in manifest.tsv (e.g. dsv4_flash_ascend)")
    p_exp.add_argument("--supported-only", action="store_true", help="Export only supported issues (exclude open)")
    p_exp.add_argument("--fingerprint", help="Override environment fingerprint string")
    p_exp.add_argument("--manifest", type=Path, help="Optional explicit manifest.tsv path")

    p_fb = sub.add_parser("feedback", help="Export verified verdicts from manifest.tsv as rsi-analysis prior context")
    p_fb.add_argument("--manifest", type=Path, required=True, help="Path to rsi-mock e2e/manifest.tsv")
    p_fb.add_argument("--target", help="Optional target filter")
    p_fb.add_argument("--format", choices=("scenario", "json"), default="scenario", help="Output format")

    p_learn = sub.add_parser("learn", help="Persist a domain-agnostic refinement verified in mock into learned_methods.json")
    p_learn.add_argument("--method-id", required=True, help="Target method ID in methods.json")
    p_learn.add_argument("--refinement-json", type=Path, required=True, help="JSON file with id, phases, when, steps, countercheck, example")
    p_learn.add_argument("--case-id", action="append", required=True, help="Verified e2e case_id backing this refinement (repeatable)")
    p_learn.add_argument("--methods-base", type=Path, default=Path(__file__).with_name("methods.json"))
    p_learn.add_argument("--methods-store", type=Path, default=Path(__file__).with_name("learned_methods.json"))

    args = parser.parse_args(argv)
    if args.command == "export":
        exported = export_report(
            args.report,
            args.e2e_root,
            args.target,
            include_open=not args.supported_only,
            fingerprint=args.fingerprint,
            manifest_path=args.manifest,
        )
        print(json.dumps({"exported": exported, "count": len(exported)}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "learn":
        from method_library import MethodLibrary

        refinement = json.loads(args.refinement_json.read_text(encoding="utf-8"))
        lib = MethodLibrary(args.methods_base, args.methods_store)
        res = lib.record_local(args.method_id, refinement, args.case_id)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    fb = build_feedback(args.manifest, target=args.target)
    if args.format == "json":
        print(json.dumps(fb, ensure_ascii=False, indent=2))
    else:
        sys.stdout.write(format_feedback_scenario(fb))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
