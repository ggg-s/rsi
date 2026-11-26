#!/usr/bin/env python3
"""Enforce the v8.5 acceptance chain on every published audit run.

A run directory under ``audit-runs/`` must satisfy exactly one of:

1. it carries a machine-readable ``gate.json`` that mines clean (zero
   signals, protocol v8.5+) -- which means it also carries the v8.4
   scenario / threshold / claim ledgers, the v8.5 second risk registry, and
   the eight tables that ``assert_complete()`` validates (the v8.5 miner
   reports ``table_unserialized`` when any are absent from the artifact); or
2. it carries ``NO_GATE_REASON.md`` declaring, with all mandatory keys
   filled in, that the artifact predates ``gate.json`` and has not been
   re-run.

Silence fails.  There is no third path: an audit run without evidence is not
an audit run.

Exit code 0 = every run accounted for; 1 = at least one violation.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "audit-runs"
REQUIRED_KEYS = ("protocol", "frozen", "reason", "superseded-by")
GATE_NAMES = ("gate.json", "work/gate.json", "work/out/gate.json")
PROTOCOL_FLOOR = (8, 5)


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _parse_protocol(value: str) -> tuple[int, ...]:
    try:
        return tuple(int(x) for x in str(value).lstrip("v").split("."))
    except (TypeError, ValueError):
        return ()


def _declaration(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line.startswith("- ") or ":" not in line:
            continue
        key, _, value = line[2:].partition(":")
        out[key.strip().lower()] = value.strip()
    return out


def check_run(run: Path) -> list[str]:
    problems: list[str] = []
    gate = next((run / n for n in GATE_NAMES if (run / n).is_file()), None)
    if gate is not None:
        sys.path.insert(0, str(ROOT))
        from hardening.audit.mine import mine_file  # noqa: PLC0415
        res = mine_file(str(gate))
        proto = _parse_protocol(res.get("protocol"))
        if proto < PROTOCOL_FLOOR:
            problems.append(
                f"{_rel(gate)}: protocol {res.get('protocol')!r} "
                f"predates v8.5; re-run the audit")
        for sig in res["signals"]:
            problems.append(
                f"{_rel(gate)}: [{sig['severity']}] "
                f"{sig['id']} at {sig['where']}: {sig['detail']}")
        return problems

    decl = run / "NO_GATE_REASON.md"
    if not decl.is_file():
        problems.append(
            f"{_rel(run)}: no gate.json and no "
            "NO_GATE_REASON.md -- an unaccounted run is not evidence")
        return problems
    fields = _declaration(decl)
    for key in REQUIRED_KEYS:
        if not fields.get(key):
            problems.append(
                f"{_rel(decl)}: mandatory key {key!r} missing or "
                "empty")
    if fields.get("protocol"):
        if _parse_protocol(fields["protocol"]) >= PROTOCOL_FLOOR:
            problems.append(
                f"{_rel(decl)}: declares protocol "
                f"{fields['protocol']!r} but ships no gate.json")
    return problems


def main() -> int:
    if not RUNS.is_dir():
        print(f"FAIL: {RUNS} does not exist")
        return 1
    runs = sorted(p for p in RUNS.iterdir() if p.is_dir())
    if not runs:
        print("FAIL: audit-runs/ has no run directories")
        return 1
    bad: list[str] = []
    for run in runs:
        problems = check_run(run)
        status = "OK  " if not problems else "FAIL"
        print(f"[{status}] {run.name}")
        bad.extend(problems)
    for line in bad:
        print(f"  - {line}")
    print(f"\n{len(runs)} run(s), {len(bad)} violation(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
