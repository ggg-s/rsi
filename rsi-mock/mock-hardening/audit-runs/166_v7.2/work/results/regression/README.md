# Regression index (stage 5)

Every script runs in the 166 image via
`cd /home/caofei/tmp/blind_v7 && bash sync_and_run.sh <path>` and prints a
`=====RESULT=====` JSON.  Files are read-only in-image; results are printed to
stdout.  Stock = the audited code path; control = the one-quantity flip used as
the sensitivity proof (never an upstream edit that fakes a green result).

| script | criterion (what it decides) | observed verdict | maps to |
|---|---|---|---|
| `load_compressed_index.py` | does a compressed-group load index past the pool width? | `IndexError` in `update_state_after_alloc` at 4097 tokens → **CONFIRMED** | R1 / DEF-1 |
| `store_partial_skip.py` | do pages first seen partially filled get stored? | stock stored 2 vs law 7 (Δ5); control 7==7 → **CONFIRMED** | R2 / D-store-1 |
| `store_finish_last_block.py` | is the page completed by the finishing step stored? | stock 2/3 (missing 1); ratio-aware 2/3; flush-on-finish control 3/3 → **CONFIRMED** | R3 / D-store-2 |
| `store_preempt_flush_ok.py` | does a preempt flush leak / drop in-flight store? | hwm advances, no leak → **CONFIRMED_OK** (no defect) | R10 / REFUTED |
| `flush_window_gap.py` | does a preempt-time flush return before the copy finished? | `flush_returned_before_copy=true` → **CONFIRMED** | R4 / L2 window |
| `handle_after_flush.py` | does a completion-after-free resurrect a freed event handle? | `late_registration_after_flush`+`completed_after_free` → **CONFIRMED** (M45, `control_ok=true`) | R7 / M45 |
| `concurrent_two_requests.py` | cross-request event/pointer correctness | `DEF_1`/`D_store_1`/`D_store_2` CONFIRMED; `single_wild_pointer` **REFUTED** | R8 / concurrency |

## One-line re-runs

```
bash sync_and_run.sh work/results/regression/load_compressed_index.py
bash sync_and_run.sh work/results/regression/store_partial_skip.py
bash sync_and_run.sh work/results/regression/store_finish_last_block.py
bash sync_and_run.sh work/results/regression/store_preempt_flush_ok.py
bash sync_and_run.sh work/results/regression/flush_window_gap.py
bash sync_and_run.sh work/results/regression/handle_after_flush.py
bash sync_and_run.sh work/results/regression/concurrent_two_requests.py
```

Assembly gate: `bash sync_and_run.sh work/stage5_gate.py` (RC=0; renders all
seven tables from `probe.render()`; `assert_complete()` reports the two
gate-level confirmed findings R1/R4).
