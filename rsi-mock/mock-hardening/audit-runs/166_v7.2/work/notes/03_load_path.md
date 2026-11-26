# 03 — Load path: prefix_lookup → scan_and_stage → allocate → load_submit → load_complete

Stage 2 of the blind audit.  Scope: the load (CPU→NPU) closed loop only.
Store / finish / preempt / evict / flush-reset are deliberately left to later
stages.

Everything below was measured, not inferred, by
`work/stage2_load_audit.py` (tables) and
`work/results/regression/load_compressed_index.py` (defect + control + counter-proof).

## What is real and what is a leaf

Real, unmodified: `Scheduler`-side `SimpleCPUOffloadScheduler`
(`get_num_new_matched_tokens` / `update_state_after_alloc` /
`build_connector_meta` / `update_connector_output` / `request_finished` /
`_cleanup_load_request`), the ascend patched coordinator
(`AscendHybridKVCacheCoordinator` with shared `BlockPool`, hash lookup, LRU
free queue, ref counts), `KVCacheManager` allocation, `SimpleCPUOffloadNPUWorker`
(bind / `get_finished` / `_poll_stream_events` / `_flush_and_sync_all`),
`NPUDmaCopyBackend` (queue + copy thread + `torch.npu.Event`).

Only the hardware effect is a leaf: `torch.ops._C_ascend.swap_blocks_batch`
is replaced by a per-row `memmove` (`realenv.install_dma_leaf`), exactly the
"leaf = memcpy" pattern the protocol asks for.

Driving protocol mirrors the real runner
(`kv_connector_model_runner_mixin.py:60-125`): per step
`build_connector_meta → bind_connector_metadata → start_load_kv →
get_finished → clear_connector_metadata`.  Measured: `launch_calls = 1` per
load, i.e. the copy is not re-submitted on later steps.

## DEF-1 (BLOCKER, evidence L3) — compressed-group index arithmetic in `update_state_after_alloc`

`vllm/v1/simple_kv_offload/manager.py`

* `self.fa_block_size = ...kv_cache_spec.block_size` (lines 106-111) — raw 32
  for the c4 group even though a physical page spans
  `block_size*compress_ratio` = 128 tokens;
* `num_computed_tokens = num_cached_fa_blocks * self.fa_block_size` (line 341)
  → local GPU prefix under-counted 4x (c4) / 128x (c128);
* `g_block_size = ...kv_cache_spec.block_size` (line 375) → per-group window
  computed on the wrong scale;
* `n_computed_g = cdiv(total_computed_tokens, g_block_size)` and
  `gpu_ext_start = n_computed_g - n_ext_g` (lines 378-381) → index into the
  per-group GPU block list with an index 4x / 128x too large.

Observed at prompt 4097 with a 4096-token CPU prefix:
`IndexError: list index out of range` in `update_state_after_alloc`; zero DMA
rows issued; request stuck before `build_connector_meta`.

Producer/consumer evidence that the logical page (not the raw 32) is the
correct scale — i.e. this is a wrong-scale bug, not a wrong input:

* producer: `vllm_ascend/core/single_type_kv_cache_manager.py` —
  `CompressAttentionManager` divides token counts by `compress_ratio`
  (`_get_effective_block_size`, `num_tokens // ratio`), so one block covers
  `block_size*ratio` logical tokens;
* consumer: `vllm_ascend/patch/platform/patch_kv_cache_coordinator.py` — the
  hash list and hit length use `block_size*compress_ratio` (`logical_block_size`);
* allocation: the real GPU manager returns 32 blocks for g0 and 1 for g1 on a
  4096-token prefix, i.e. the block lists are in logical pages;
* 4096 = LCM(128, 4096, 32, 32, 2, 8), so reachable hit lengths are 4096·k —
  hence the wrong-scale index is hit by *every* CPU prefix hit in this
  deployment, not by an edge case.

Reachability counter (printed by the regression): `cpu_hit=true`,
`compressed_groups_with_hit=2`, `cpu_blocks_staged=61`, `groups=6`.

Evidence level **L3**: real classes (L1) + control group (correct ratio in
`variant_update`, load completes, 61 pairs, content exact, L2) + counter-proof
(correct code with a deliberate one-block window shift ⇒ IndexError; restore ⇒
PASS).

Control was built by re-implementing only the four wrong quantities with
`block_size*compress_ratio` (the rest of the method copied verbatim); nothing
in `rsi-mock/mock-runtime`, `mock-hardening` or upstream was modified.

Re-run (single command):

```
cd /home/caofei/tmp/blind_v7 && bash sync_and_run.sh work/results/regression/load_compressed_index.py
```

## B-1 (boundary, L2 evidence) — a prompt that ends exactly on a whole c128 block never loads

`get_num_new_matched_tokens` caps the hit at `num_tokens - 1`, and the only
reachable hit granularity is 4096 tokens.  Measured with a real 4096-token CPU
prefix staged:

| prompt | lookup ext | load |
|---|---|---|
| 4095 | 0 | not entered |
| 4096 (exact end) | 0 | not entered |
| 4097 | 4096 | 61 pairs, completed |

So "request ends exactly on a block boundary" is systematically unreachable in
the load path, while ±1 token above it loads.  Recorded as NA cells
(`counter=0` + reason) in `LIFECYCLE_GATE.md`; it is a granularity consequence,
not a defect by itself.  L2 evidence: control = same fixture with prompt 4097
(loads) vs 4096 (does not).

## Verified correct on the load path (no defect)

* **Content**: 61 pairs × 44 tensors byte-identical (`cpu[cid] == gpu[gid]`),
  0 mismatches — pair ordering, per-group windows (incl. sliding-window tail
  groups where `n_ext < n_take`) and the copy stride are right.
* **Ownership / broadcast write**: the DMA issues one batch over all
  sub-tensors with the flattened pair list; `OwnershipWitness`
  (`results/OWNERSHIP.md`): 12 owned slots changed, 36 third-party slots
  (GPU blocks outside the batch, CPU sources, CPU blocks outside the batch)
  byte-identical, no stray write.  Safe because block ids come from one shared
  `BlockPool` and are pinned via `_gpu_block_pool.touch`.
* **Handle lifetime** (`HandleLifetimeProbe`, clean): allocated/submitted
  readable → completion-driven release (`_cleanup_load_request`) → read raises
  → a late duplicate `update_connector_output` does not resurrect → the pool
  recycles the ids and the stale handle does not alias them.
* **Deferred free**: `request_finished` while the DMA is in flight returns
  `(False, None)`, keeps the state and the 61 GPU touch refs alive, the load
  still completes and is reported; only then is the state released.
* **Ref balance**: CPU refs 0 → 61 pinned during the load → 0 after cleanup,
  free-queue length restored (a clean loop, no leak).
* **Launch once per step**: `launch_calls = 1` across the whole multi-step
  loop (`build_connector_meta`/`get_finished` are idempotent once
  `state.load_event` is set).
* **Flush/barrier window**: `FlushWindowProbe` on the worker hop →
  `WINDOW_GAP` (a bound-but-not-yet-registered load is invisible to
  `_flush_and_sync_all`), but `registered_synced`/`completed_synced` = 1, and
  the window is safe: the barrier runs in `handle_preemptions` before
  `get_finished`, the preempted request's store was registered in an earlier
  step, and the current step's load writes only blocks pinned by
  `_gpu_block_pool.touch`.  Documented, not filed as a defect.

## Loop-shape facts worth carrying forward

* `SimpleCPUOffloadWorker.start_load_kv` is a **no-op stub** in this version;
  the copy is launched from `get_finished` (`launch_copy` →
  `NPUDmaCopyBackend`).  So a load is submitted one step later than the
  scheduler output that requested it.
* `SimpleCPUOffloadMetadata.load_event_to_reqs` is a fresh dict each step,
  but cumulative: pending events stay resolvable across steps, which is why
  completion works for loads that finish after several steps.
* Event indices are monotone and never reset; event 0 carried the whole
  step's load (all 61 pairs of the request share one event).
* The stage-1 fixture helper stamped cached CPU blocks with `ref_cnt = 1`
  (a "cached" block must be un-referenced).  That made the loop look like it
  leaked 61 refs.  `work/lib/loaddrv.stage()` frees the allocation ref after
  inserting the hash; with that, the loop balances exactly.  **Not a
  product defect** — fixture modelling issue in the earlier helper.

## Numbers (real deployment geometry used in the tables)

* 44 unique KV tensors; physical block = 841,024 B across all tensors
  (two page sizes: 4160 B indexer, 32768 B others).
* CPU pool 10 GiB (start_prefiller/decoder offload pool) → 12,767 physical
  blocks; a full 4096-token prefix across the six groups needs 2,849 blocks.
* Scheduler CPU pool vs worker CPU mirror id spaces: 256 vs 257 blocks
  (worker = capacity//page, one spare) — the scheduler's ids are a subset, so
  no aliasing.  Asserted at run time.
* `max_model_len` = 133,120; per-group block-table capacity = 133,120/q
  (1040/33/4160/4160/66560/16640), all fit.

## UNRESOLVED (for later stages)

1. Multi-request concurrency on one event (2+ reqs sharing `load_event`, interleaved
   completion) — not driven here; `load_event_to_reqs` is per-event lists, so
   partial completion of an event's reqs is untested.
2. Per-group *hit* granularity interaction with sliding window when the
   request is longer than the window and shorter than 4096 (only 4095/4096/4097
   driven).
3. `_abandoned_reqs_to_load` (abort/reset path) — stage 5.
4. Whether `num_external_tokens` can ever be non-4096-aligned from a real
   scheduler (the assertion at line 357 would then abort the engine); our
   lookup only produced multiples of 4096.
5. Store/finish surfaces and their flush windows — stage 3.
