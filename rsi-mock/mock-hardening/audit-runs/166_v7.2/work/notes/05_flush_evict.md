# Stage 4 — flush windows, evict/reset phases, handle lifetime, concurrency

Scope: M39–M45.  Only the hardware byte move is a leaf (`delayleaf`,
N ms sleep before `memmove`); every queue, event table, hwm, refcount and
lock below is the real audited source.

Commands (all from `/home/caofei/tmp/blind_v7`):

```
bash sync_and_run.sh work/stage4_sync.py
bash sync_and_run.sh work/stage4_lifecycle.py
bash sync_and_run.sh work/stage4_handles.py
bash sync_and_run.sh work/results/regression/flush_window_gap.py
bash sync_and_run.sh work/results/regression/store_partial_skip.py
bash sync_and_run.sh work/results/regression/store_finish_last_block.py
bash sync_and_run.sh work/results/regression/load_compressed_index.py
bash sync_and_run.sh work/results/regression/concurrent_two_requests.py
```

## 1. Six-hop barrier surfaces (`results/SYNC_SURFACES.md`)

Each hop is bound to **its own** owner/event table; no upstream registration
is used to vouch for a downstream hop.  Four snapshots per hop:
`unsubmitted / submitted (unregistered) / registered (incomplete) /
completed`.  Delay leaf = 400 ms.

| hop | bound owner | submitted | registered | completed | control | verdict | level |
|---|---|---|---|---|---|---|---|
| scheduler | `SimpleCPUOffloadScheduler` (`_store_event_to_blocks`) | 0 | 1 | 1 | pass | WINDOW_GAP (completion-gated, blocks pinned → safe) | L2 |
| producer | `_DelayedEvent` (compute-done) | 0 | 0 | 1 | **fail** | WINDOW_GAP (L2 no-wait) | L2 |
| allocator | `BlockPool` cached map | 1 | 1 | 1 | pass | COVERED | L2 |
| worker | `SimpleCPUOffloadNPUWorker` (`_store_events`+hwm) | 0 | 1 | 1 | pass | **WINDOW_GAP → D-flush-1** | L2/L3 |
| executor | `NPUDmaCopyBackend` | 0 | 1 | 1 | pass | WINDOW_GAP (event recorded after copy; safe query) | L2 |
| backend | `FakeStream` sync barrier | 0 | 1 | 1 | pass | WINDOW_GAP (stream sync is a no-op) | L2 |

Key readings:

* `worker`: at the registered state `_flush_and_sync_all` sees the event and
  clears it, but at the submitted-unregistered state it sees **0** events and
  returns before the copy thread appends.  That is the D-flush-1 window.
* `producer`: the compute-done event is registered but still pending; the real
  `store_stream.wait_event` returns in **0.015 ms** while `query()==False`.
  Four-state state-3 completion is 0 by construction, hence the explicit
  override `window_gap=True, control=False`.  This is an L2 hardware-leaf
  fidelity gap (mock stream does not block), **not** scheduler bookkeeping.
* `scheduler`: its flush sees 0 until the worker reports completion, but
  `_in_flight_store_gpu_blocks` keeps a ref (`touch`) and
  `has_pending_stores()` is true, so the gap is compensated.  This is the
  per-hop distinction the protocol asks for — the worker's gap cannot be
  excused by the scheduler's bookkeeping.
* `allocator`: submit and registration are synchronous inside
  `prepare_store_specs`; the control (register then flush) sees the block.

`HopLedger.render()` is included in `SYNC_SURFACES.md`; all six hops bind a
live object and show non-empty submit/register/complete faces.

## 2. D-flush-1 (worker flush window) — CONFIRMED

Regression: `results/regression/flush_window_gap.py` (JSON after
`=====RESULT=====`).

| mode | events at flush | copy done at flush | dst after reuse |
|---|---|---|---|
| stock | 0 | no | **reused (corrupted)** |
| control: wait until `_store_events` registers | 1 | yes | original (intact) |

`reachability`: `launched_but_unregistered_at_flush=1`,
`cpu_copy_corrupted=1`.  Real DMA latency (400 ms leaf) makes the window
non-zero; the control changes exactly the suspicious quantity (wait for
registration) and the corruption disappears.  Level **L2** for the barrier,
**L3** for the content consequence (the reused GPU page overwrites the CPU
offload copy).

## 3. D-store-1 / D-store-2, also under 2 interleaved requests

`results/regression/concurrent_two_requests.py` — A and B decode interleaved
on one scheduler, one worker, one event table.  Group-0 span = 128, total
1024, decode step 4.

| run | committed G0 / req | completed G0 / req | law |
|---|---|---|---|
| stock, no flush | 8 | **2** | 7 (D-store-1) |
| control (ratio-aware), no flush | 7 | **7** | 7 |
| control + `flush_scan` before finish | 8 | **8** | 8 (D-store-2 recovered) |

Totals: stock completed 4 vs law 14; control 14; final-page law 16, control
no-flush 14 (missing 2 = one per request), control flush 16.
Verdicts: `D_store_1=CONFIRMED`, `D_store_2=CONFIRMED`, `DEF_1=CONFIRMED`.

DEF-1 under the same shared table: both A and B have a compressed CPU prefix
and both raise `IndexError: list index out of range` on stock.  With the
ratio-aware update both are ready and the real scheduler merges them into one
load event (`event 0`, 122 page pairs, `event_to_reqs={0:[A,B]}`).  One
request's failure does not mask the other.

Shared-table / single-wild-pointer check: every completion index is unique
(stock 2/2, control 12/12), `_store_hwm == _store_event_counter-1`, no event
left in the worker or scheduler table, no double processing →
`single_wild_pointer=REFUTED`.

## 4. M45 handle lifetime (`work/stage4_handles.py`)

| case | result | meaning |
|---|---|---|
| `reset_inflight_defer` | clean | `reset()` returns False, active table cleared, handle moved to `_abandoned_*`, refs stay pinned `[2,2]`; late completion releases exactly the transfer ref `[1,1]`, does not cache, hashes reset, no double free |
| control: drop `_abandoned_*` | detects | refs stay `[2,2]` after completion (leak) → the abandoned table is load-bearing |
| `table_free_then_complete` | clean | popped handle + stale completion is ignored, cache unchanged, refs untouched |
| `double_complete` | clean | idempotent, cache not duplicated, no double free |
| `flush_missed_submitted` | **violated** | flush sees 0 events, hwm=-1; after the copy thread appends, hwm=0 and the event is completed → handle resurrection after the flush |
| `flush_missed_submitted_control` | sees handle | registering before flush gives hwm=0 at flush and no late completion |
| `event_index_no_reuse` | clean | counter 0→1 across reset; no index reuse |
| `object_true_free` | clean | no `free` API; a true (refcount) free makes the Event unreachable (weakref dead), so read-after-true-free is unreachable |

Verdict: `M45_complete_after_free_resurrection=CONFIRMED` (the worker flush
window, same root cause as D-flush-1), `M45_read_after_true_free=REFUTED`.
The earlier `VIOLATED` was a **probe artifact**: it removed the Event from a
Python list but kept a strong reference and then called `record/query`; that
is not a free.  The real reset path is deliberately deferred and does not
resurrect data into the CPU cache.

## 5. Lifecycle gate closed (`results/LIFECYCLE_GATE.md`)

Driven: `remove_skipped_blocks`, block release, `reset()`, lazy store
(`update_state_after_alloc` hook) and the load event path.

* `evict_flush_reset`: every gate vertex executed with a 4096-block pool
  (G0 1/2/3/31/32/33, G1 1/2/3, G2 1/2/3/127/128/129,
  G3 1/2/3/2047/2048/2049, G4 1/2/3/511/512/513).  Each run drives a live
  request, `remove_skipped_blocks` (12 ids nulled by the sliding-window
  groups), `free_blocks(k)`, `reset_prefix_cache()` and `sched.reset()`; all
  EXEC with nonzero counters (k + nulled ids).
* `admit` / `compute_step`: closed as in stage 4 (EXEC or NA counter==0 with a
  reason; store-labeled group-2/3/4 NAs come from the sliding-window mask).
* `scan_and_stage`: step 1 EXEC (32/1/4/4/4/16 staged pairs per group);
  steps 2/3 **NA counter=0** — measured: `update_state_after_alloc` is a
  one-shot admit hook, hook calls at steps 1 / 2+3 = 1 / 0.
* `load_complete`: vertices 1/2/3 EXEC, three real events (ids 1,2,3), each
  completed with 61 page pairs.

No `?` cell remains in the gate; the only literal `?` characters are in the
legend/prose.

## 6. Defect cards (control + reachability + rerun)

| id | control changes | reachability count | rerun |
|---|---|---|---|
| D-flush-1 | wait until `_store_events` registers before flush → dst copy stays original | `launched_but_unregistered_at_flush=1`, `cpu_copy_corrupted=1` | `bash sync_and_run.sh work/results/regression/flush_window_gap.py` |
| D-store-1 | ratio-aware `_prepare_eager_store_specs` → committed/completed 7/req vs 2/req (single) and 14 vs 4 total (two requests) | `stock_completed=2` vs law 7 single; 4 vs 14 concurrent | `bash sync_and_run.sh work/results/regression/store_partial_skip.py` |
| D-store-2 | `flush_scan` before finish → 8/8 final pages | missing 1 page/req (2 total) | `bash sync_and_run.sh work/results/regression/store_finish_last_block.py` |
| M45 resurrection | register before `_flush_and_sync_all` → no late completion | `events_at_flush=0 → late hwm=0`; control `events=1, hwm=0` | `bash sync_and_run.sh work/results/regression/handle_after_flush.py` (full matrix: `work/stage4_handles.py`) |
| DEF-1 | ratio-aware `update_state_after_alloc` → both requests ready, merged event 122 pairs | stock 2/2 requests raise IndexError | `bash sync_and_run.sh work/results/regression/load_compressed_index.py` |

### L4 composition

The 2-request interleaving composes all three store defects with the shared
event table and with reset/deferred handles: D-store-1 still holds (4 vs 14),
D-store-2 still holds (2 missing, recovered by flush), the shared table
completes every index exactly once (`hwm == counter-1`), and the reset
deferral releases exactly one store ref per GPU block without resurrecting
data.  No new cross-request corruption appears, so the three defects are
independent of the single-request shape.

## 7. Residual `?` and open items

* `?` cells in `LIFECYCLE_GATE.md`: **0**.
* `SYNC_SURFACES.md`: six hops, all bound; producer/executor/backend windows
  are leaf-level (L2), worker is the product logic defect (D-flush-1).
* No source, remote service or `mock-runtime`/`mock-hardening` file was
  modified.  All controls are runtime patches or fixture mutations.
