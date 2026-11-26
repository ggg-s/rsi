#!/usr/bin/env python3
"""E2E case manifest lint.

Checks that every row in e2e/manifest.tsv declares what is needed to make the case
reviewable, and that executed cases have their case directory on disk.

Rules:
  R1 required columns present, non-empty.
  R2 level in {L1,L2,L3,L4}; L1 requires entry "http:", L4 requires "analysis:".
  R3 verdict in the allowed set.
  R4 verdict=CONFIRMED requires a real control (not empty, not "NA...").
  R5 verdict=UNREACHABLE requires a proof file in the case dir.
  R6 case dir with CASE.md must exist for every row whose verdict != NOT_RUN.
  R7 no duplicate case_id.

Usage:
  python3 e2e/lint.py [--manifest PATH] [--root PATH] [--selftest]
Exit code 0 = clean, 1 = violations.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import tempfile

REQUIRED = [
    "case_id", "target", "finding", "level", "entry", "trigger_conditions",
    "expected_symptom", "control", "observe", "verdict", "fingerprint",
    "rerun", "last_run", "notes",
]
LEVELS = {"L1", "L2", "L3", "L4"}
VERDICTS = {"CONFIRMED", "REFUTED", "NOT_TRIGGERED", "UNREACHABLE", "NA", "NOT_RUN"}


def check(manifest_path: str, root: str) -> list[str]:
    problems: list[str] = []
    with open(manifest_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
        header = list(rows[0].keys()) if rows else []

    missing_cols = [c for c in REQUIRED if c not in header]
    if missing_cols:
        return [f"manifest missing columns: {missing_cols}"]

    seen: set[str] = set()
    for i, row in enumerate(rows, start=2):  # line 1 is header
        cid = (row.get("case_id") or "").strip()
        where = f"{manifest_path}:{i} case_id={cid or '<empty>'}"

        for col in REQUIRED:
            if not (row.get(col) or "").strip():
                problems.append(f"{where}: empty column {col}")

        if cid:
            if cid in seen:
                problems.append(f"{where}: duplicate case_id")
            seen.add(cid)

        level = (row.get("level") or "").strip()
        verdict = (row.get("verdict") or "").strip()
        entry = (row.get("entry") or "").strip()
        control = (row.get("control") or "").strip()

        if level and level not in LEVELS:
            problems.append(f"{where}: bad level {level!r}")
        if level == "L1" and entry and not entry.startswith("http:"):
            problems.append(f"{where}: level=L1 requires http entry, got {entry!r}")
        if level == "L4" and entry and not entry.startswith("analysis:"):
            problems.append(f"{where}: level=L4 requires analysis entry, got {entry!r}")
        if verdict and verdict not in VERDICTS:
            problems.append(f"{where}: bad verdict {verdict!r}")
        if verdict == "CONFIRMED" and (not control or control.startswith("NA")):
            problems.append(f"{where}: CONFIRMED needs a real control, got {control!r}")

        case_dir = os.path.join(root, "e2e", "cases", row.get("target", ""), cid)
        case_md = os.path.join(case_dir, "CASE.md")
        if verdict != "NOT_RUN" and not os.path.isfile(case_md):
            problems.append(f"{where}: missing {case_md} for executed case")
        if verdict == "UNREACHABLE":
            proof = [p for p in ("PROOF.md", "CASE.md") if os.path.isfile(os.path.join(case_dir, p))]
            if not proof:
                problems.append(f"{where}: UNREACHABLE needs PROOF.md or CASE.md with proof")
    return problems


def selftest() -> int:
    root = tempfile.mkdtemp(prefix="e2e_lint_")
    mpath = os.path.join(root, "manifest.tsv")
    header = "\t".join(REQUIRED)

    def row(cid, level="L2", entry="engine", verdict="NOT_RUN", control="x"):
        return "\t".join([
            cid, "t1", "F1", level, entry, "c1;c2", "sym", control, "log",
            verdict, "fp", "bash run.sh", "2026-11-19", "n",
        ])

    body = [
        header,
        row("clean"),
        row("l1-bad", level="L1", entry="engine"),
        row("l4-bad", level="L4", entry="engine"),
        row("conf-no-control", verdict="CONFIRMED", control=""),
        row("clean"),                    # duplicate case_id
        row("bad-verdict", verdict="MAYBE"),
        row("unreach", verdict="UNREACHABLE"),
    ]
    with open(mpath, "w", encoding="utf-8") as fh:
        fh.write("\n".join(body) + "\n")

    problems = check(mpath, root)
    expect_substrings = [
        "level=L1 requires http entry",
        "level=L4 requires analysis entry",
        "CONFIRMED needs a real control",
        "bad verdict",
        "duplicate case_id",
        "UNREACHABLE needs PROOF.md",
    ]
    joined = "\n".join(problems)
    failed = [s for s in expect_substrings if s not in joined]
    clean_lines = [p for p in problems if "case_id=clean" in p]
    # only the duplicate complaint may mention the clean case
    if any("duplicate" not in p for p in clean_lines):
        failed.append(f"clean row incorrectly flagged: {clean_lines}")
    if failed:
        print("SELFTEST FAIL:", failed)
        print(joined)
        return 1
    print(f"SELFTEST OK ({len(problems)} expected violations detected)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=os.path.join(os.path.dirname(__file__), "manifest.tsv"))
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return selftest()

    problems = check(args.manifest, args.root)
    if problems:
        for p in problems:
            print("VIOLATION:", p)
        print(f"lint: {len(problems)} violation(s)")
        return 1
    print("lint: clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
