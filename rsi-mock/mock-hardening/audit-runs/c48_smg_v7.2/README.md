# C48-SMG audit — v7.2 run artifacts

This directory is the evidence + harness of one blind audit run performed with `mock-hardening`
v7.2 against **production** C48-SMG code (a vendor deployment image, not a known-buggy test
baseline). It is published so the run can be reproduced and the evidence ceiling inspected; it is
**not** a defect list to trust without rerunning.

## Subject

| item | value |
|---|---|
| image | `sangfor-vllm-ascend-glm5.2:v0.23.1` (id `6993d693d040`, 18.6 GB, 2026-10-22) |
| vllm / vllm-ascend | `0.23.0+empty` / `0.23.0` (mounted source has no `.git`; image id is the pin) |
| libs | CANN 9.1.0 / torch 2.10.0+cpu / torch_npu 2.10.0.post4 / mooncake 0.3.11.post1 |
| model | GLM-5.2-w4a8c8 (`glm_moe_dsa`, 78 layers + MTP) |
| deployment | 4P4D: P = DP4/TP2/PP4 (22,20,20,16); D = DP16/TP2 |
| KV path | `MultiConnector{ MooncakeConnectorV1 + AscendStoreConnector }`, `kv_load_failure_policy=recompute` |

The audit ran inside that image, CPU-only, `--network none`, source mounted read-only. Only the
hardware leaf (the mooncake store) is replaced; the AscendStore scheduler/worker queues, block
geometry, hash grouping and completion registry are the production objects. **Upstream unmodified**
(`find /root/c48_src -newermt <run date>` = 0 files).

## What is here

```
work/
  stage_gate.py             v7.2 gate: assembles the seven tables from executable probes
  results/                  REPORT.md (run-time draft), ROUNDS.md, AUDIT_GATE.md, seven tables
  results/regression/       three self-contained cases (one per finding)
REPORT_C48_SMG.md           authoritative report (main-agent verified)
```

## Result of this run

- `AuditGate.assert_complete()` = **CLOSED** (no table cell empty; every NA carries a reason)
- `AuditGate.findings()` = **2**
  - `CONSERVATION hybrid_load_failure_recovered`: 0 recovered vs 16 expected
  - `CONSERVATION store_ledger_short_hash_boundary`: ledger 8192 vs iterator 7168
- findings graded in `REPORT_C48_SMG.md`:
  - **C48-001** hybrid KV load failure silently not recovered — CONFIRMED (code + live rerun);
    deployment reachability UNRESOLVED (GLM-5.2's actual `kv_cache_groups` count is not observable
    in the runner; static evidence points to 1 group, which would not take the silent branch).
  - **C48-002** store-ledger boundary guard is dead + fallback mis-scaled — CONFIRMED, **latent**
    (`N % G == 0` implies `N % H == 0`, so the guard can never fire in normal operation).
  - **C48-003** SimpleCPUOffload flush window — `drain_submissions` has **zero callers** (real latent
    defect), but `wait_for_save` being `pass` is upstream **design**; the connector is not in this
    deployment's `--kv-transfer-config`, so the deployment verdict is **NA**.
  - `event_lock` "no reader" — **FALSE_POSITIVE**, withdrawn (see below).

## Coverage-fidelity limits (read before trusting the gate)

"Gate CLOSED" here means **no table cell is empty**, *not* "every vertex was observed":

1. `stage_gate.py` marks all 108 lifecycle `EXEC` vertices **unconditionally**; only a handful
   (`store`@8192, `load_submit/complete`@16, `finish`, …) are backed by a real production call.
2. `HopLedger` binds `object()` placeholders for `scheduler` / `producer` / `allocator`; the library
   checks that a binding exists, not that submit/register/complete are callable on the owner.
3. `SYNC_SURFACES`: five surfaces are declared NA with reasons; the sixth
   (`backend:completion_drain`) has a real measurement (`registered=1`, `completed=1`, `gap=True`)
   yet is still marked NA ("poll-based by design"). It should be read as **PARTIAL/UNRESOLVED**, not
   as "no window".

These are recorded as v7.2.3 artifact-improvement items in `REPORT_C48_SMG.md` §6
(`PhaseGate.mark()` should require a witness; `HopLedger.bind()` should validate owner operations;
`FlushWindowResult` should reject `na_reason` when `registered > 0`).

Reproduced **from this published layout** (not from the original working tree) on 2026-11-19:
`stage_gate.py` → RC=0, `assert_complete()` CLOSED, same 2 findings, 108 exec / 24 na; and the three
regression cases → `DETECTED=True` (001), single-group `true` / hybrid `false` (002),
`window_gap` true/true with control false and `CONFIRMED` (003).

## Corrections made during review

`work/results/REPORT.md` is the run-time draft. It carries a banner listing three corrections; in
short:

- C48-V72-001 source lines corrected to `pool_worker.py:850-859` / `:865-874`.
- The sub-claim "`event_lock` has no reader" is **false** — it is used at
  `vllm_ascend/simple_kv_offload/copy_backend.py:193`.
- The 108 `EXEC` marks / `object()` owner bindings mean the gate is a completeness check only.

## Rerun

Same runner contract as `audit-runs/166_v7.2` (`mock-hardening` a sibling of `work/` at the mount
root, source readable at `/vllm-workspace`, no `.git`):

```
<pkg root>/
  mock-hardening/        # this repository's tree
  mock-runtime/          # repoA tree (bootstrap + mock_packages)
  work/                  # copy of audit-runs/c48_smg_v7.2/work
  src_clean/workspace/   # clean vllm + vllm-ascend export, no .git
```

Then inside the C48 image:

```bash
PKG=<pkg root> WS=<pkg root>/src_clean/workspace IMG=sangfor-vllm-ascend-glm5.2:v0.23.1 \
  bash <pkg root>/mock-hardening/scripts/run_in_image.sh python3 /pkg/work/stage_gate.py
```

`/pkg` is mounted read-only, so the script prints the tables with `<<<FILE:NAME>>> … <<<END:NAME>>>`
markers; capture them on the host instead of writing into `/pkg`.

Single findings:

```bash
... python3 /pkg/work/results/regression/c48_v72_001_boundary_guard.py
... python3 /pkg/work/results/regression/c48_v72_002_hybrid_load_silent.py
... python3 /pkg/work/results/regression/c48_v72_003_offload_flush_gap.py
```

## Deliberately excluded

- Any answer key / expected-finding sheet for future blind runs.
- Vendor source trees, model weights, and deployment input files.
