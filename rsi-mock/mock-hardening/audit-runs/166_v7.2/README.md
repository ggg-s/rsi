# 166 baseline audit — v7.2 run artifacts

This directory is the **evidence + harness** of one complete blind audit run performed with
`mock-hardening` v7.2 against a real, known-buggy baseline. It is published so that the run can be
reproduced and inspected; it is **not** a defect list for the reader to trust without rerunning.

## Subject

| item | value |
|---|---|
| image | `sangfor-vllm-ascend:DeepSeekV4-flash-0731-w8a8-910b3` |
| vllm | 0.25.1 |
| vllm-ascend | 0.19.1rc2.dev1265+g50e0ce608 |
| deployment | DP2×TP4, `block_size=32`, `VLLM_USE_SIMPLE_KV_OFFLOAD=1`, `--kv-offloading-size 192`, `--enable-dsa-cp` |
| code | `git archive HEAD` of the worktree inside the image |

The audit ran inside the image, CPU-only, with `--network none`, source mounted read-only.

## What is here

```
work/
  stage2_load_audit.py      S1/S2 — target discovery + reachability
  stage3_probe.py           S3 — invariant probes
  stage3_surfaces.py        S3 — barrier surfaces
  stage3_trace.py           S3 — call-order evidence
  stage4_sync.py            S4 — six-hop, four-state sync surfaces
  stage4_lifecycle.py       S4 — 10 fixed phases × per-phase vertices
  stage4_handles.py         S4 — handle lifetime
  stage5_gate.py            S5 — assemble the AuditGate, render all seven tables
  run_all_regression.py     rerun every regression case
  lib/                      leaf adapters used by the probes (hardware side effects only)
  notes/                    working notes (phase map, geometry, load/store paths)
  results/                  REPORT.md, ROUNDS.md, AUDIT_GATE.md, the seven tables, regression/
REPORT_166_BASELINE.md      consolidated report (main-agent verified)
```

## Result of this run

- `AuditGate.assert_complete()` = **CLOSED** (every axis observed, every NA justified)
- `AuditGate.findings()` = **13** — 8 geometry, 4 sync-window, 1 conservation
- seven tables rendered with `?`=0, `SELF-CONSISTENT`=0, `UNWITNESSED`=0
- one surface (`producer`, `store_stream.wait_event`) is recorded **NA**: the leaf wait is a no-op,
  so no control exists that could separate a window from a dead flush. It is *not* reported as a defect.

Reproduced **from this published layout** (not from the original workspace) on 2026-11-19:
RC=0, `assert_complete()` CLOSED, same 13 findings.

See `REPORT_166_BASELINE.md` for the finding list and the corrections made during review
(a fabricated capacity law removed, a probe strong-reference false positive corrected,
a "producer window" downgraded to NA).

## Rerun

The probes import `hardening.audit`, so `mock-hardening/` must be a **sibling of `work/`** at the
mount root (this mirrors the layout used in the run, where the mount root was `/pkg`):

```
<pkg root>/
  mock-hardening/        # this repository's tree
  work/                  # copy of audit-runs/166_v7.2/work
  src_clean/workspace/   # clean vllm + vllm-ascend export, no .git
                         #   (or point WS=<that root> at it)
```

`run_in_image.sh` mounts `src_clean/workspace` read-only at `/vllm-workspace` and refuses to run if
any `.git` is present. Then, inside the image:

```bash
PKG=<pkg root> bash <pkg root>/mock-hardening/scripts/run_in_image.sh \
    python3 /pkg/work/stage5_gate.py
```

`/pkg` is mounted read-only in that runner, so the script prints its tables to stdout; capture them
instead of writing back into `/pkg`.

## Deliberately excluded

- The audit's ground-truth answer key and the scoring sheet. Publishing them would turn future
  blind runs into answer-copying. What is published is the **capability evidence**, not the exam answers.
- Upstream source trees and model weights.
