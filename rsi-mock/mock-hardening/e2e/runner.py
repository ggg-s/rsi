#!/usr/bin/env python3
"""E2E case runner.

Reads e2e/manifest.tsv, checks each case's environment fingerprint, then runs the
declared `rerun` command from the repository root.

Fingerprint handling:
  - Manifest fingerprint is a ';'-separated list of key=value tokens.
  - Local fingerprint comes from --fingerprint FILE (or e2e/fingerprint.local if present).
  - Tokens whose manifest value is 'TBD' or empty are treated as unknown and skipped.
  - If any known token differs, the case is reported STALE and the rerun is skipped.

A case is never reported PASS/GREEN by this runner: it only reports
  RUN (command exit 0/!=0), STALE, or SKIP (filtered out).

Usage:
  python3 e2e/runner.py                 # all cases
  python3 e2e/runner.py --case ID       # one case
  python3 e2e/runner.py --target 166_v7.2 --dry-run
  python3 e2e/runner.py --selftest
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def parse_fp(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for tok in (text or "").split(";"):
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def load_rows(manifest: str) -> list[dict[str, str]]:
    with open(manifest, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def fingerprint_status(want: dict[str, str], have: dict[str, str]) -> tuple[str, list[str]]:
    """Return (status, diffs). status in {MATCH, UNKNOWN, STALE}."""
    diffs: list[str] = []
    known = 0
    for k, v in want.items():
        local = have.get(k)
        if not local or v.upper() == "TBD" or not v:
            continue
        known += 1
        if local != v:
            diffs.append(f"{k}: manifest={v} local={local}")
    if diffs:
        return "STALE", diffs
    if known == 0:
        return "UNKNOWN", []
    return "MATCH", []


def run_one(row: dict[str, str], have: dict[str, str], dry: bool, timeout: int) -> tuple[str, str]:
    status, diffs = fingerprint_status(parse_fp(row.get("fingerprint", "")), have)
    if status == "STALE":
        return "STALE", "; ".join(diffs)
    cmd = row.get("rerun", "").strip()
    if not cmd:
        return "SKIP", "no rerun command"
    if dry:
        return "DRY", cmd
    try:
        proc = subprocess.run(cmd, shell=True, cwd=REPO, timeout=timeout)
        return ("RUN_OK" if proc.returncode == 0 else f"RUN_FAIL({proc.returncode})",
                f"fingerprint={status}")
    except subprocess.TimeoutExpired:
        return "RUN_TIMEOUT", f"timeout={timeout}s"


def selftest() -> int:
    want = parse_fp("img=x;vllm=0.25.1;asc=TBD")
    assert want == {"img": "x", "vllm": "0.25.1", "asc": "TBD"}
    assert fingerprint_status(want, {"img": "x", "vllm": "0.25.1"})[0] == "MATCH"
    assert fingerprint_status(want, {"img": "x", "vllm": "0.24.0"})[0] == "STALE"
    assert fingerprint_status(parse_fp("img=TBD;vllm="), {"img": "y"})[0] == "UNKNOWN"
    print("SELFTEST OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=os.path.join(HERE, "manifest.tsv"))
    ap.add_argument("--fingerprint", default=os.path.join(HERE, "fingerprint.local"))
    ap.add_argument("--case", default="")
    ap.add_argument("--target", default="")
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return selftest()

    have: dict[str, str] = {}
    if os.path.isfile(args.fingerprint):
        with open(args.fingerprint, encoding="utf-8") as fh:
            have = parse_fp(fh.read())

    rows = load_rows(args.manifest)
    rc = 0
    for row in rows:
        cid = row.get("case_id", "")
        if args.case and cid != args.case:
            continue
        if args.target and row.get("target") != args.target:
            continue
        verdict, detail = run_one(row, have, args.dry_run, args.timeout)
        print(f"{cid}\t{verdict}\t{detail}")
        if verdict.startswith("RUN_FAIL") or verdict == "RUN_TIMEOUT":
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
