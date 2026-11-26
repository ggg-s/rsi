# 166_v7.2 — HTTP-level E2E triggers for the 166 baseline findings

These are the reusable E2E assets produced while auditing the known-buggy
vLLM 0.25.1 + vLLM-Ascend baseline ("166 baseline").  They run a **real
`vllm serve`** and drive it over the **real OpenAI HTTP API**; the 910B device
layer is replaced by the mock runtime (CPU-only, no NPU, `--network none`).

| item | value |
|---|---|
| host | 166 (`192.168.7.185`, reached through the 199 jump host) |
| image | `sangfor-vllm-ascend:DeepSeekV4-flash-0731-w8a8-910b3` |
| image id | `sha256:08278eb1f656d6d052d1f8584a8ef9fa58c55558847d8d2a88595a00aa273b91` |
| vllm | `0.25.1` (clean source at `/vllm-workspace`) |
| vllm-ascend | `0.19.1rc2.dev1265+g50e0ce608` |
| torch | `2.10.0+cpu`; torch_npu replaced by the mock |
| model | `/mnt/sfs_turbo/DeepSeek-V4-Flash-0731-w8a8` (read-only) |
| geometry | G0 [32,4,128], G1 [32,128,4096], G2/G3 [32,1,32], G4 [2,1,2], G5 [8,1,8]; `hash_block_size=2` |

## Prerequisites (must be stated to anyone re-running)

1. The 166 image above, on an ARM64 host with Docker.
2. A **clean vLLM 0.25.1 + vllm-ascend source tree** mounted at `/vllm-workspace`
   (the baseline under test).  This tree is read-only in the container.
3. The **mock runtime repoA** (`rsi-mock` `mock-runtime`) mounted read-only at
   `/pkg`.  `prepare_all.sh` builds the fake device libraries (fake torch_npu /
   ascendcl / opapi / host-check `_C_ascend`) from it into `harness/mock_patch/`.
4. The DSV4 weights directory mounted read-only at `/model`.
   `MOCK_FAST_WEIGHT_LOAD=1` keeps loading at ~20 s (weights are not
   materialised; shapes/dtypes/call counts are unchanged).

Override the defaults with `VLLM_WS`, `MOCK_PKG`, `MODEL_DIR`, `IMG`,
`E2E_ROOT`.  Everything else stays inside the harness directory.

## Layout

```
166_v7.2/
├── harness/                 # the /work tree: scripts, probe, driver, logs/
│   ├── scripts/             # prepare, start/stop, wait, run_group/run_case
│   ├── cases/driver.py      # HTTP driver (modes r1/r1_ext/r2/r3/...)
│   ├── mock_patch/          # sitecustomize adapter + e2e_probe (read-only wrappers)
│   ├── R1.md R2.md R3.md    # original finding write-ups
│   ├── FEASIBILITY.md FIDELITY.md ITERATIONS.md
│   └── logs/                # run output (gitignored)
├── harness_r57/             # self-contained tree for R5/R7 (probe, driver, scripts)
├── harness_r11/             # self-contained tree for R11 (per-tensor digest probe)
├── harness_r9/              # self-contained tree for R9 (config-form probe)
├── 166-r1-prefix-hit/       # CASE.md + run.sh + evidence/
├── 166-r2-partial-page/
├── 166-r3-finish-page/
├── 166-r5-preempt-window/   # stock/force/control in one run.sh
├── 166-r7-handle-revive/    # same run as R5 (two views)
├── 166-r11-content/         # stock128/probe128b/win4096/chunk250/uniform
├── 166-r9-config-handoff/   # I1R (stock) / I2S (HTTP) / I3 (offload-off control)
└── refuted-guards/          # R6/R8/R10 guard refutations (L4, local gate runs)
```

## Running

```bash
cd <repo root>
E2E_ROOT=$PWD/e2e/cases/166_v7.2/harness \
  bash e2e/cases/166_v7.2/166-r2-partial-page/run.sh

# R5/R7 need the r57 harness (paths are derived; override E2E_W/VLLM_WS/MOCK_PKG/MODEL_DIR)
E2E_W=$PWD/e2e/cases/166_v7.2/harness_r57 \
  bash e2e/cases/166_v7.2/166-r5-preempt-window/run.sh force    # or stock|control

# R11 uses the r11 harness; sub-cases: stock128|probe128b|win4096|chunk250|uniform
E2E_W=$PWD/e2e/cases/166_v7.2/harness_r11 \
  bash e2e/cases/166_v7.2/166-r11-content/run.sh win4096

# R9 config-handoff: I2S (HTTP + flat metrics) | I1R (fully stock) | I3 (offload-off control)
E2E_W=$PWD/e2e/cases/166_v7.2/harness_r9 \
  bash e2e/cases/166_v7.2/166-r9-config-handoff/run.sh I2S
```

Each run writes to `harness/logs/` (`probe_group_*.jsonl`, `case_*.jsonl`,
`group_*.log`) and stops its own container (`e2e_srv`).  Do not reuse the name
for another service.

Every `run.sh` first calls its harness's `scripts/prepare_all.sh`, which rebuilds
the fake device libraries (fake torch_npu / ascendcl / opapi / host-check
`_C_ascend`) from the mounted mock runtime (`/pkg`) into `mock_patch/`.  Set
`E2E_SKIP_PREPARE=1` when they are already built.

## Verdicts

| case | finding | level | verdict |
|---|---|---|---|
| 166-r1-prefix-hit | R1 compressed-group virtual block indexing | L1 | CONFIRMED via `config_substitute=E2E_FORCE_HIT=4096` (stock consumer: 500 + `manager.py:388 IndexError`, ratio-aware control 200). **Production 6-group config is UNREACHABLE** — two independent gates keep the real CPU hit at 0 (documented in `CASE.md`). |
| 166-r2-partial-page | R2 partial page skipped at first scan | L2 | CONFIRMED (control stores 1 page, trigger stores 0 + `late_hashable_skipped=1`) |
| 166-r3-finish-page | R3 finish-step page not persisted | L2 | CONFIRMED (2/3 vs positive control 3/3) |
| 166-r5-preempt-window | R5 submitted-unregistered store not synced by preempt flush | L2 | CONFIRMED via forced `need_flush` + gated copy (stock preemption is 0/30 here): flush sees `registered_store=0`/8 in-flight, syncs 0, copy lands 2.0 s later. Drain control: `registered_store=1`, `store_hwm 3→4` inside the flush. Content consequence structurally unreachable (see boundary). |
| 166-r7-handle-revive | R7 completion lands after the event slot is released | L2 | CONFIRMED (same run): after `.clear()`, `registered_store_after=1`, `store_hwm` advances after release, report at `since_last_preempt_s=26.88`. |
| 166-r11-content | R11 KV content consistency (store D2H / load H2D) | L4 | **UNREACHABLE** for the load side: 8 rounds (128/224/250/512 tok, eviction, chunked, `sliding_window=4096`) all give `copy_done_load=0`, `computed=0`, `cpu_hit=0`. Store side is correct (`sha_src_pre == sha_dst_post`, 11/11 markers in R5). Four independent blockers documented in `CASE.md`. |
| 166-r9-config-handoff | R9 engine→consumer config handoff | L2 | **CONFIRMED**: raw wrapper capacity 15,713 tok / 7.6727× vs flattened 1,942 tok / 0.9485× exposed by `/metrics` (8.09×), same geometry, 3× HTTP 200; control with offload removed and fully-stock run give the identical pair. Config-ledger level only; `config/cache.py` documents the field as group-aware. |
| refuted-guards | R6 / R8 / R10 guard refutations | L4 | R6/R8/R10 guards hold on their own gates (OWNERSHIP / event table / refs-after-flush); L4 = local gate runs, not an HTTP E2E. |

## Honesty / fidelity notes

- The only behaviour patch is the slot-mapping ratio-aware workaround
  (`E2E_PROBE` adapter).  It is a **known upstream defect unrelated to offload**
  (`docs/50-16`, S12); without it the request dies before the offload path.
  It does not touch offload block ids, `num_stored_blocks`, or the store cursor.
- `R1` injection substitutes only the **producer** (`num_external_tokens`).
  The consumer under test remains stock; the control uses a source-copied
  ratio-aware consumer (`E2E_CONSUMER_RATIOAWARE=1`), with the only difference
  being `g_block_size * compress_ratio`.
- The control log contains an `EngineDeadError` at **shutdown**, after both
  POSTs returned 200; the engine was healthy during both requests.  This is
  called out in `166-r1-prefix-hit/evidence/injected_control_log.txt`.
- See `harness/FIDELITY.md` for the full adaptation ledger and configuration
  degradations (TP=1, enforce-eager, 2 GiB offload, shortened context).
