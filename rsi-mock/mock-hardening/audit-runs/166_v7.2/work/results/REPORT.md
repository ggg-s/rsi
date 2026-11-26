# REPORT — Stage 5 assembly (blind v7)

Subject: the **SimpleCPUOffload** path of the audited tree in the 166 image
(`vllm 0.25.1` + `vllm-ascend 0.19.1rc2`), deployment
`max_model_len=133120`, `max_num_batched_tokens=8192`, `TP=4`, `DP=2`,
`enable_dsa_cp`, native simple-KV-offload.  Operator: leaf-level mock
(`copy_` / device event / stream) only; no upstream logic touched.

Gate: built in `work/stage5_gate.py`, `AuditGate.assert_complete()` invoked;
the script exits **0** (assembly + render succeed).  Seven tables are produced
verbatim by probe `render()` (`?`=0, `SELF-CONSISTENT`=0, `UNWITNESSED`=0).
`assert_complete()` is **CLOSED** (every axis observed, every NA justified) and
`findings()` reports **13** observed violations — 8 geometry rows (R1), 4
sync-window rows (R5) and 1 conservation row (R2).  Completeness and findings
are separate by design: a real defect must not prevent an audit from closing,
otherwise "the audit found something" would itself be an exit-code problem.

Level legend: **L1** structure/lifetime/ownership · **L2** sync/window/ordering
· **L3** functional/arithmetic/conservation · **L4** byte content.

| id | level | finding | control group | reachability | rerun (one line) | evidence | verdict |
|---|---|---|---|---|---|---|---|
| R1 | L3 | compressed-group index-unit mismatch: manager + worker block_table size by `block_size*compress_ratio` but step by raw `block_size` → IndexError / OOB | ratio-aware consumer step →`geometry_control` PASS | 8/48 geometry cells (g0,g1 × 2 tables × 2 scales); live: every CPU-prefix hit in G0/G1 | `bash sync_and_run.sh work/results/regression/load_compressed_index.py` | `results/GEOMETRY.md`, `results/regression/load_compressed_index.py` | **CONFIRMED** |
| R2 | L3 | D-store-1: compressed pages first seen partially filled are skipped forever (ready-window mixes raw `block_size`) | ratio-aware ready window → `store_partial_skip:control` 7==7 | 62/64 decode pages @8192 tok; 4/4 G3 checkpoints; 5 pages (2 vs 7) in the probe | `bash sync_and_run.sh work/results/regression/store_partial_skip.py` | `results/CONSERVATION.md` | **CONFIRMED** |
| R3 | L3 | D-store-2: the page completed by the finishing step is never stored | one extra scan/submit before `request_finished` → 3==3 | every request ending on a page boundary (prefill-only: all pages) | `bash sync_and_run.sh work/results/regression/store_finish_last_block.py` | `results/regression/store_finish_last_block.py` | **CONFIRMED** |
| R4 | L2 | producer hop (`store_stream.wait_event`): the surface has **no registered state**, so no control exists to separate a window from a dead flush | — (impossible by construction; recorded as NA with reason) | 0/1 registered-state items reachable on this hop | `bash sync_and_run.sh work/results/regression/flush_window_gap.py` | `results/SYNC_SURFACES.md` | **NA** (mock-leaf fidelity gap; explicitly not PASS) |
| R5 | L2 | per-hop four-state barrier: an item submitted but not yet registered is not synced by flush on scheduler/worker/executor/backend (allocator does cover it) | worker live control: register-before-flush → `synced=1`, `dst_is_original=true` | 4/6 hops show the window; allocator COVERED; producer NA | `bash sync_and_run.sh work/results/regression/flush_window_gap.py` | `results/SYNC_SURFACES.md` | **CONFIRMED** (window; live-reproduced on the worker hop) |
| R6 | L1 | CPU-block batch release writes an un-owned slot | free owned+neighbour → probe goes RED | every batch release | `bash sync_and_run.sh work/stage5_gate.py` (OWNERSHIP section, real `BlockPool.free_blocks_batch`); `handle_after_flush.py` belongs to M45/R7, not R6 (corrected 2026-11-19) | `results/OWNERSHIP.md` | **REFUTED** (isolation holds) |
| R7 | L1/L2 | completion-after-free resurrects a freed store handle (late registration after flush then completion) | register-before-flush → control sees the handle (`control_ok`=true) | every store completion that lands after its block is flushed/reused | `bash sync_and_run.sh work/results/regression/handle_after_flush.py` | `results/regression/handle_after_flush.py`, `results/SYNC_SURFACES.md` | **CONFIRMED** (M45) |
| R8 | L2 | cross-step accumulators lose a submitted item / double-process an event | drop one completion/pin release → ABNORMAL; concurrent: distinct sequential indices | event table + in-flight pin table, ≥2 boundaries | `bash sync_and_run.sh work/results/regression/concurrent_two_requests.py` | `results/AGGREGATION.md` | **REFUTED** (final balanced; `single_wild_pointer`=REFUTED) |
| R9 | L1 | engine→consumer config hand-off: producer form ≠ consumer form | raw wrapper vs flattened spec, both consumers run | 2 seams | `bash sync_and_run.sh work/stage5_gate.py` | `results/SEAMS.md` | **CONFIRMED** (seam witnessed; forms correct) |
| R10 | L3 | preempt flush drops a stored page | ratio-aware / flush-before-finish control | — | `bash sync_and_run.sh work/results/regression/store_preempt_flush_ok.py` | stage-3 detail | **REFUTED** (flush already OK) |
| R11 | L4 | KV byte content mismatch on transfer | — | not exercised in stage 5 | — | — | **NA** (no claim made) |

## R1 — compressed-group index unit (DEF-1), L3, CONFIRMED
`producer_span` (logical coverage per KV page) vs `consumer_step` (token index
step actually used):

- manager `manager.py:354` `g_block_size = spec.block_size * cp_world_size` → step = raw `block_size` (32), while the pool page covers `block_size*compress_ratio` (128 / 4096).
- worker `block_table.py:47` divides `max_num_blocks_per_req` by `compress_ratio`, but `vllm/v1/worker/block_table.py:357` `virtual_block_size = block_size*dcp` → slot-mapping step = raw `block_size`.

Two scales (as required) each produce a row per indexed table:
`max_num_batched_tokens`: g0 needs 256 > width 64; g1 needs 256 > width 2.
`max_model_len`: g0 needs 4160 > 1040; g1 needs 4160 > 33.
Total 8 VIOLATED cells.  The **control** (consumer step = logical span) is all
OK → the probe is sensitive to exactly this quantity.  Live reproduction:
`load_compressed_index.py` raises `IndexError` in `update_state_after_alloc`
for any request with a CPU-prefix hit in G0/G1.

## R2 — D-store-1, L3, CONFIRMED
`store_partial_skip` (P=256, T=1024, DEC=4): stock stores **2** pages where the
token law needs **7** (Δ=5).  Physical reachability from stage-3: 62/64 decode
pages lost in the 8192-token decode; 4/4 checkpoints in G3.  The control
(ratio-aware ready window) stores 7/7 → conservation `2≠7` stock vs `7==7`
control, sources independent (real ledger vs token arithmetic).

## R3 — D-store-2, L3, CONFIRMED
`store_finish_last_block` (prefill 380, total 384 = page end): stock stores
**2/3** (missing 1); ratio-aware also 2/3 (so it is not a ratio issue); the
control "one extra meta/submit before `request_finished`" stores **3/3**.
Reachability: every request ending on a page boundary loses that page; a
prefill-only stop loses every page.

## R4 — producer hop, L2, **NA** (fidelity gap, not a verdict)
`store_stream.wait_event` returns before the delayed copy completes, so the
four-state probe cannot reach `registered>0` on this hop: a bucketed flush
(0 synced unregistered) and a dead flush (0 synced registered) produce the same
reading.  The gate therefore records **NA with an explicit reason** rather than
turning a non-observation into a CONFIRMED window.  Closing this needs the leaf
to actually block; that is a harness fidelity item, not a statement about the
audited bookkeeping.

## R5–R8 — window / loss / lifetime
- R5 four-state per hop (real adapters, leaf = delayed copy): scheduler, worker,
  executor and backend show `submitted_synced=0 / registered_synced=1`, i.e. a
  flush does not cover an item that is submitted but not yet registered; the
  control (`registered>0` and `completed>0`) passes, so the reading is not a
  dead flush.  The allocator covers the unregistered submission (`COVERED`).
  Live reproduction on the worker hop (`flush_window_gap.py`): stock
  `events_at_flush=0`, `copy_done_at_flush=false`, CPU destination buffer
  already reused; control (register before flush) `events=1`,
  `dst_is_original=true`.
- R6 ownership: freeing owned+neighbour makes `assert_only(owned)` raise → RED;
  for the pure CPU-block byte-write isolation the result is **REFUTED** (no
  cross-slot write).  This is distinct from R7 (a *handle* resurrection).
- R8 aggregation: dropping one completion/pin leaves `submitted>completed` at the
  terminal boundary → control ABNORMAL; the real run ends `submitted==completed`
  on both the event table and the in-flight pin table across ≥2 boundaries;
  concurrent test: `single_wild_pointer`=REFUTED (no event processed twice).
- R7 lifetime: two handles must be separated.  The **BlockPool block object**
  (stage-5 `HandleLifetimeProbe`) is CLEAN.  The **store-event index handle**
  that the offload path actually frees is NOT: with a late registration after
  flush and a completion after free, `completed_after_free=true` →
  resurrection **CONFIRMED** (M45).  The control (register before flush) sees
  the handle (`control_ok=true`), so the probe distinguishes the cases.

## R9 — config seam, L1, CONFIRMED
Same hand-off reaches two consumers in two forms: the worker `BlockTable` reads
`UniformTypeKVCacheSpecs.values()[].compress_ratio` (raw), while the scheduler
consumes the flattened per-group concrete spec (`AscendMLAAttentionSpec`).  Both
production paths run; the flattened form fed to the worker (and the raw wrapper
queried for the scheduler field) does not fit → the seam is real and witnessed,
and each consumer is fed the form it expects.

## R11 — L4 content
Byte-content validation (`cv1_content`) is out of scope for this assembly slice;
no table here certifies content.  Verdict **NA**, explicitly not PASS.
