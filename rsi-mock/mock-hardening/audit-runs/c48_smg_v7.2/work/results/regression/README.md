# Regression cases — C48 v7.2 blind audit

Each case is self-contained and runs in the C48 production image via the v7.1 runner.
Verdicts are printed after the `====== RESULT ======` / `=====RESULT=====` banner.

| case | finding | level | expected verdict | rerun (one line) |
|---|---|---|---|---|
| `c48_v72_001_boundary_guard.py` | store-ledger boundary guard dead + fallback mis-scaled (latent) | L2 | `DETECTED=True` (bug RED, controls GREEN) | `bash sync_v71_run.sh work/results/regression/c48_v72_001_boundary_guard.py` |
| `c48_v72_002_hybrid_load_silent.py` | hybrid (n_groups>1) KV load failure silently not recovered | L3 | single-group `recompute_would_trigger=True` (control), hybrid `False` | `bash sync_v71_run.sh work/results/regression/c48_v72_002_hybrid_load_silent.py` |
| `c48_v72_003_offload_flush_gap.py` | SimpleCPUOffload flush window not synchronised (unreachable in deployment) | L2 | `wait_for_save`/`_flush_and_sync_all` `window_gap=True`, `drain_submissions` control `False` | `bash sync_v71_run.sh work/results/regression/c48_v72_003_offload_flush_gap.py` |

Gate (all seven tables): `bash sync_v71_run.sh work/stage_gate.py` → `assert_complete: CLOSED`, `findings: 2`.
