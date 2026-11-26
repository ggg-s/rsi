# 04 — Stage 3: store + finish / preempt

Scope: `SimpleCPUOffloadScheduler.prepare_store_specs` (`_prepare_eager_store_specs`, eager is the deployment default: `lazy_offload=False`, `start_vllm.sh` has no lazy key), `build_connector_meta`, `SimpleCPUOffloadWorker.bind/start_load_kv/wait_for_save/get_finished/build_connector_worker_meta`, `update_connector_output`, `request_finished[_all_groups]`, `handle_preemptions`.
Artifacts: `work/lib/storedrv.py` (driver), `work/stage3_trace.py` (sweeps), `work/stage3_surfaces.py` (witness + surfaces), `work/results/regression/*.py`.
Result tables: `results/LIFECYCLE_GATE.md` (stage-3 detail), `results/CONSERVATION.md`, `results/SYNC_SURFACES.md`, `results/GEOMETRY.md`, `results/OWNERSHIP.md`.

## M38 — real call order (grep, then witness)

Source order in this engine:
- `scheduler.py:1116` / `1132`: `_build_kv_connector_meta` (-> `build_connector_meta` -> `prepare_store_specs`) runs **before** `_update_after_schedule`, which advances `request.num_computed_tokens`.  So the scan sees exactly the tokens confirmed by previous steps.
- `async_scheduler.py:70-73`: after the step output, `kv_cache_manager.cache_blocks(request, num_computed_tokens - num_output_placeholders)` stamps hashes (`BlockPool.cache_full_blocks`).
- `kv_connector_model_runner_mixin.py:89-110`: `bind_connector_metadata` -> `start_load_kv` -> forward -> `wait_for_save` -> `get_finished` -> `build_connector_worker_meta`.
- `vllm_ascend/worker/model_runner_v1.py:1769`: `handle_preemptions(kv_connector_metadata)` before `_update_states`.

`CallOrderWitness` (`stage3_surfaces.py witness`), step-annotated events:
`... worker.get_finished@7, cache_full_blocks@7+4, prepare_store_specs@8, worker.get_finished@8, cache_full_blocks@8+...`
=> `order_ok = True`: a page stamped at step k is scannable only at k+1; scan precedes submit in a step.  No driver-invented ordering; the driver replays exactly these calls.

(Consequence of the source order, not a bug: a block that becomes full in the *finishing* step has no later scan — see D-store-2.  The upstream docstring itself says "blocks from the current step are NOT stored until the next step" and carries `FIXME/TODO: flush on finish`.)

## Store law and two defects

Expected source (driver, token arithmetic only): `floor(computed / (block_size * compress_ratio))`, the same page arithmetic the GPU manager uses (`vllm_ascend/core/single_type_kv_cache_manager.py:52` divides by `compress_ratio`).
Observed source: completed-store ledger (distinct GPU id -> group from `_process_store_completion`) + CPU pool census (hash present, discoverable via `cached_block_hash_to_block`).

**D-store-1 (CONFIRMED, L3).** `manager.py:607-610`:
```
g_block_size = kv_cache_groups[g].kv_cache_spec.block_size * self.cp_world_size
ready_blocks_g = aligned_tokens // g_block_size
scannable = group_gpu_ids[already_stored_g:ready_blocks_g]
```
Missing `* compress_ratio`.  For a compressed group the window is `ratio` times too large, so a page whose GPU block exists but is still partially filled is inside `scannable`; `block_hash is None` takes `advanced_per_group[g] += 1` (line 623) and `state.num_stored_blocks[g] += advanced_per_group[g]` (679) advances the cursor **past it forever**.  When the page later becomes full its hash is stamped, but the scan starts after it.

Repro: P=256, 4-token decode to 1024 (G0, page 128).  Law (pages full before the last step): 7.  Stock ledger: 2.  Ratio-aware control: 7.  `store_partial_skip.py` -> `=====RESULT===== CONFIRMED`.
Reachability: 8192-token decode -> stock 2 of 64 pages (62 lost); G1 `dec:k2` 0 of 2; G3 checkpoints `finv:k2048` 0 of 4.
Why this is the defect and not intended: under correct arithmetic the unhashed branch only fires for masked/null blocks (SWA), whose comment ("can never serve a prefix-cache hit") is then true; a partial tail is never in the window.

**D-store-2 (CONFIRMED, L2).** `_prepare_eager_store_specs` finishes the step's scan before the step computes; the last page is stamped in `cache_blocks` and `request_finished` (`manager.py:779` / `813` -> `_cleanup_store_request` at `863`) removes the state in the same update.  No scan ever runs with the last page hashed => the final fully-computed page never reaches the CPU pool (upstream TODO "flush on finish").
Repro: P=380, one 4-token step, computed=384 = 3 pages.  Stock 2/3; ratio-aware control 2/3 (isolates from D-store-1); one extra scan before `request_finished` (the missing flush) 3/3.  Negative shape T=383 (ends 1 token early): 2/2 passes -> the law discriminates.  Prefill-only stop (max_tokens=1 / immediate EOS) loses **all** pages (`fin2_pre_*`: stock 0, flush control all).
`store_finish_last_block.py` -> CONFIRMED.

## Preempt: suspected defect, refuted (FALSE_POSITIVE)

Hypothesis: `_flush_and_sync_all` syncs and clears `_store_events` without marking the indices complete; the scheduler's `_store_event_to_blocks` entries would leak CPU blocks and GPU touch refs.
Direct probe (`store_preempt_flush_ok.py`): before flush refs {2,2}, worker `_store_hwm=-1`, pending idx {0}; after `handle_preemptions` refs {1,1}, `_store_events=[]`; after the next poll refs {0,0}, pending 0, both CPU hashes discoverable (ledger 2).  Reason: flush sets `_store_hwm = last flushed idx`, and `get_finished` reports `pending <= wm`, so the flushed events complete on the next poll.  A copy still in the backend queue is protected by the submit-time `touch()` ref (block not reusable).  Control (preempt with no in-flight store): flush no-op, nothing pending.  No defect; surface recorded as EXEC.

## Store-side observations without a defect

- CPU-pool exhaustion path (`out_of_space`, `manager.py:637-638`): breaks out mid-group; the cursor is not advanced for the rejected block, and later groups are untouched -> retried next step.  Consistent, no loss.  Not driven to exhaustion here (CPU pool sized 512/1024).
- `_in_flight_store_gpu_blocks` is cleaned in `_process_store_event` (`difference_update`), so it is bounded; a reused id is not permanently "in flight".
- `get_block_ids_for_computed_tokens` (kv_cache_manager.py:600) clips with the raw `spec.block_size` (no `compress_ratio`) — the same quantity class, but this connector's `request_finished` ignores `block_ids` (`request_finished_all_groups` passes `[]`), so it is inert in the audited path.  Latent (`?` for a future connector that uses block_ids; not counted as a defect).
- SWA groups (q=32/2/8) hash only retention checkpoints (`reachable_block_mask` with the manager's `scheduler_block_size=4096`): measured first hash at 1024 tokens for G2, 4096 for G3/G4.  Store below those vertices is NA by design (hash counter 0), not a defect; above, they show D-store-1/2 (G3 loses all checkpoints at 4096; G2/G4/G5 lose 1 per alignment mostly to D-store-2).

## Evidence levels

- D-store-1: **L3** — real components; broken stock fails the law; one corrected quantity (ratio-aware `g_block_size`) passes the same law; not L1 because L1 only reproduces behavior, and here the differential proves which value is wrong.
- D-store-2: **L2** — real components + two controls (flush-before-finish passes; same-shape non-aligned end passes).  No L3: the source-level fix is a manager edit (out of audit bounds); the flush control is its behavioral equivalent.
- Preempt: **L2** — refutation with a direct probe + control.

## Open `?` (left for later stages)

- `LIFECYCLE_GATE`: `admit`, `compute_step`, `evict_flush_reset` remain `?` (evict = stage 4).
- Store scheduling with **multiple concurrent requests** and with `num_scheduled_tokens=0` steps (a cached request skipped that step): not swept; the `continue` at `manager.py:582-583` means pending pages wait for the next scheduled step (benign, but no multi-request matrix run).
- Lazy offload (`_prepare_lazy_store_specs`): not driven (deployment uses eager).
