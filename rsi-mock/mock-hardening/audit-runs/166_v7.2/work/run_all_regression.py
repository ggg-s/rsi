"""主代理亲验批跑器：逐个拉起 work/ 下的回归与 Stage 探针，落盘摘要。

跑法（在 /home/caofei/tmp/blind_v7 下）：
    bash sync_v71_run.sh
"""
from __future__ import annotations

import glob
import os
import subprocess
import sys
import time

ROOT = "/pkg/work"
os.chdir(ROOT)
OUT = "/tmp/REGRESSION_RERUN.txt"   # /pkg is mounted read-only

cases = [
    "stage4_sync.py",
    "stage4_lifecycle.py",
    "stage4_handles.py",
] + sorted(
    p for p in glob.glob("results/regression/*.py")
    if not os.path.basename(p).startswith("_"))

lines: list[str] = []
fail = 0
for rel in cases:
    if not os.path.exists(rel):
        lines.append(f"########## CASE {rel} MISSING")
        continue
    name = os.path.basename(rel)
    t0 = time.time()
    try:
        proc = subprocess.run([sys.executable, rel], capture_output=True,
                              text=True, timeout=2400)
        rc, out = proc.returncode, (proc.stdout + proc.stderr)
    except subprocess.TimeoutExpired as exc:
        rc, out = 124, f"TIMEOUT {exc}"
    dt = int(time.time() - t0)
    tail = "\n".join(out.strip().splitlines()[-60:])
    lines.append(f"########## CASE {name} EXIT={rc} DURATION={dt}s")
    lines.append(tail)
    lines.append(f"########## END {name}")
    if rc != 0:
        fail += 1
    print(f"########## CASE {name} EXIT={rc} DURATION={dt}s", flush=True)
    print(tail, flush=True)
    print(f"########## END {name}", flush=True)

lines.append(f"ALL_CASES_DONE cases={len(cases)} fail={fail}")
with open(OUT, "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
print(f"ALL_CASES_DONE cases={len(cases)} fail={fail}")
