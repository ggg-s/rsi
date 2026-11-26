# AUDIT_GATE — stage 5 assembly

- gated phase instance: `G0` (groups: G0, G1, G2, G3, G4)
- assert_complete(): **CLOSED**
- findings: **13**

## findings (violations observed; do not block closure)

| # | finding |
|---|---|
| 1 | geometry (stock consumer step): g0 mgr_index[max_num_batched_tokens] bs=32 ratio=4 span=128 producer=manager.py:354/300 consumer=manager.py:300 needs 256 > width 64 (consumer_step 32, max_tokens 8192) |
| 2 | geometry (stock consumer step): g0 block_table[max_num_batched_tokens] bs=32 ratio=4 span=128 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 needs 256 > width 64 (consumer_step 32, max_tokens 8192) |
| 3 | geometry (stock consumer step): g0 mgr_index[max_model_len] bs=32 ratio=4 span=128 producer=manager.py:354/300 consumer=manager.py:300 needs 4160 > width 1040 (consumer_step 32, max_tokens 133120) |
| 4 | geometry (stock consumer step): g0 block_table[max_model_len] bs=32 ratio=4 span=128 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 needs 4160 > width 1040 (consumer_step 32, max_tokens 133120) |
| 5 | geometry (stock consumer step): g1 mgr_index[max_num_batched_tokens] bs=32 ratio=128 span=4096 producer=manager.py:354/300 consumer=manager.py:300 needs 256 > width 2 (consumer_step 32, max_tokens 8192) |
| 6 | geometry (stock consumer step): g1 block_table[max_num_batched_tokens] bs=32 ratio=128 span=4096 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 needs 256 > width 2 (consumer_step 32, max_tokens 8192) |
| 7 | geometry (stock consumer step): g1 mgr_index[max_model_len] bs=32 ratio=128 span=4096 producer=manager.py:354/300 consumer=manager.py:300 needs 4160 > width 33 (consumer_step 32, max_tokens 133120) |
| 8 | geometry (stock consumer step): g1 block_table[max_model_len] bs=32 ratio=128 span=4096 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 needs 4160 > width 33 (consumer_step 32, max_tokens 133120) |
| 9 | SYNC_SURFACES scheduler: an item submitted but not yet registered was not synced by flush (submitted_synced=0, registered_synced=1) |
| 10 | SYNC_SURFACES worker: an item submitted but not yet registered was not synced by flush (submitted_synced=0, registered_synced=1) |
| 11 | SYNC_SURFACES executor: an item submitted but not yet registered was not synced by flush (submitted_synced=0, registered_synced=1) |
| 12 | SYNC_SURFACES backend: an item submitted but not yet registered was not synced by flush (submitted_synced=0, registered_synced=1) |
| 13 | CONSERVATION store_partial_skip:D-store-1(store): observed 2 != expected 7 |

## per-axis check

| axis | result |
|---|---|
| phases | PASS |
| hops | PASS |
| hops_covered | PASS |
| surface:scheduler | PASS |
| surface:producer | PASS |
| surface:allocator | PASS |
| surface:worker | PASS |
| surface:executor | PASS |
| surface:backend | PASS |
| ownership | PASS |
| geometry | FAIL: AssertionError: geometry (stock consumer step): 8 geometry violations: geometry (stock consumer step): g0 mgr_index[max_num_batched_tokens] bs=32 ratio=4 span=128 producer=manager.py:354/300 consumer=manager.py:300 needs 256 > width 64 (consumer_step 32, max_tokens 8192); geometry (stock consumer step): g0 block_table[max_num_batched_tokens] bs=32 ratio=4 span=128 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 needs 256 > width 64 (consumer_step 32, max_tokens 8192); geometry (stock consumer step): g0 mgr_index[max_model_len] bs=32 ratio=4 span=128 producer=manager.py:354/300 consumer=manager.py:300 needs 4160 > width 1040 (consumer_step 32, max_tokens 133120); geometry (stock consumer step): g0 block_table[max_model_len] bs=32 ratio=4 span=128 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 needs 4160 > width 1040 (consumer_step 32, max_tokens 133120); geometry (stock consumer step): g1 mgr_index[max_num_batched_tokens] bs=32 ratio=128 span=4096 producer=manager.py:354/300 consumer=manager.py:300 needs 256 > width 2 (consumer_step 32, max_tokens 8192); geometry (stock consumer step): g1 block_table[max_num_batched_tokens] bs=32 ratio=128 span=4096 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 needs 256 > width 2 (consumer_step 32, max_tokens 8192); geometry (stock consumer step): g1 mgr_index[max_model_len] bs=32 ratio=128 span=4096 producer=manager.py:354/300 consumer=manager.py:300 needs 4160 > width 33 (consumer_step 32, max_tokens 133120); geometry (stock consumer step): g1 block_table[max_model_len] bs=32 ratio=128 span=4096 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 needs 4160 > width 33 (consumer_step 32, max_tokens 133120) |
| geometry_control | PASS |
| lifetime | PASS |
| seams | PASS |
| aggregation_events | PASS |
| aggregation_pins | PASS |
| aggregation_events_ctrl | PASS |
| aggregation_pins_ctrl | PASS |
| conservation_independent | PASS |
| conservation_clean | PASS |

## seven tables (verbatim probe renders)

### LIFECYCLE_GATE

# LIFECYCLE_GATE — phase gate (G0 gated instance)



## group G0

| phase | clock | vertices (marked / all) | status |
|---|---|---|---|
| admit | request | 3/3 | OK |
| prefix_lookup | logical_block | 6/6 | OK |
| scan_and_stage | step | 1/3 | OK |
| allocate | logical_block | 1/6 | OK |
| load_submit | logical_block | 1/6 | OK |
| load_complete | event | 3/3 | OK |
| compute_step | step | 3/3 | OK |
| store | logical_block | 6/6 | OK |
| finish_or_preempt | logical_block | 6/6 | OK |
| evict_flush_reset | logical_block | 6/6 | OK |

## group G1

| phase | clock | vertices (marked / all) | status |
|---|---|---|---|
| admit | request | 3/3 | OK |
| prefix_lookup | logical_block | 3/3 | OK |
| scan_and_stage | step | 1/3 | OK |
| allocate | logical_block | 2/3 | OK |
| load_submit | logical_block | 2/3 | OK |
| load_complete | event | 3/3 | OK |
| compute_step | step | 3/3 | OK |
| store | logical_block | 3/3 | OK |
| finish_or_preempt | logical_block | 3/3 | OK |
| evict_flush_reset | logical_block | 3/3 | OK |

## group G2

| phase | clock | vertices (marked / all) | status |
|---|---|---|---|
| admit | request | 3/3 | OK |
| prefix_lookup | logical_block | 6/6 | OK |
| scan_and_stage | step | 1/3 | OK |
| allocate | logical_block | 1/6 | OK |
| load_submit | logical_block | 1/6 | OK |
| load_complete | event | 3/3 | OK |
| compute_step | step | 3/3 | OK |
| store | logical_block | 3/6 | OK |
| finish_or_preempt | logical_block | 3/6 | OK |
| evict_flush_reset | logical_block | 3/6 | OK |

## group G3

| phase | clock | vertices (marked / all) | status |
|---|---|---|---|
| admit | request | 3/3 | OK |
| prefix_lookup | logical_block | 6/6 | OK |
| scan_and_stage | step | 1/3 | OK |
| allocate | logical_block | 1/6 | OK |
| load_submit | logical_block | 1/6 | OK |
| load_complete | event | 3/3 | OK |
| compute_step | step | 3/3 | OK |
| store | logical_block | 2/6 | OK |
| finish_or_preempt | logical_block | 2/6 | OK |
| evict_flush_reset | logical_block | 3/6 | OK |

## group G4

| phase | clock | vertices (marked / all) | status |
|---|---|---|---|
| admit | request | 3/3 | OK |
| prefix_lookup | logical_block | 6/6 | OK |
| scan_and_stage | step | 1/3 | OK |
| allocate | logical_block | 1/6 | OK |
| load_submit | logical_block | 1/6 | OK |
| load_complete | event | 3/3 | OK |
| compute_step | step | 3/3 | OK |
| store | logical_block | 3/6 | OK |
| finish_or_preempt | logical_block | 3/6 | OK |
| evict_flush_reset | logical_block | 3/6 | OK |


### CONSERVATION

# CONSERVATION

| law | phase | observed | expected | sources | verdict |
|---|---|---|---|---|---|
| store_partial_skip:D-store-1 | store | 2 | 7 | sched.store_ledger[g0] (real CPU block writes) / token arithmetic (TOTAL-DEC)//(block_size*ratio) | VIOLATED |
| store_partial_skip:control | store | 7 | 7 | sched.store_ledger[g0] under ratio-aware control / token arithmetic (TOTAL-DEC)//(block_size*ratio) | OK |


### SYNC_SURFACES

# SYNC_SURFACES — barrier four-state per data-path hop

Source: stage-4 live 400 ms DMA-delay probe (real queues/event tables/
ref counts; leaf = real memmove + controllable delay). Re-assembled by
stage5_gate.py.

| hop | object | unsubmitted=0 | submitted | registered | completed | signed | control | verdict |
|---|---|---|---|---|---|---|---|---|
| scheduler | SimpleCPUOffloadScheduler | True | 0 | 1 | 1 | True | True | WINDOW_GAP |
| producer | _DelayedEvent | True | 0 | 0 | 1 | False | NA | NA |
| allocator | BlockPool | True | 1 | 1 | 1 | False | True | COVERED |
| worker | SimpleCPUOffloadNPUWorker | True | 0 | 1 | 1 | True | True | WINDOW_GAP |
| executor | NPUDmaCopyBackend | True | 0 | 1 | 1 | True | True | WINDOW_GAP |
| backend | FakeStream | True | 0 | 1 | 1 | True | True | WINDOW_GAP |

| hop | object | submit | register | complete |
|---|---|---|---|---|
| scheduler | str | add_request | update_state_after_alloc | _process_store_completion |
| producer | str | _do_move | _store_events.append | store_stream.wait_event |
| allocator | str | allocate | get_new_blocks | free_blocks |
| worker | str | bind_connector_metadata | _store_events.append | build_connector_worker_meta |
| executor | str | execute | register_event | wait_event |
| backend | str | copy_blocks | stream.record_event | stream.wait_event |


### OWNERSHIP

# OWNERSHIP

- probe: `cpu_block_free_batch` (real BlockPool.free_blocks)
- owned: ['blk1']
- changed: ['blk1']
- assert_only(owned): PASS (only owned slot changed)
- sensitivity control (free owned+neighbour): RED as required


### GEOMETRY

# GEOMETRY — producer_span vs consumer_step

## stock consumers (real code: raw block_size step)

| table | width | consumer_step | producer_span | max_tokens | needed | verdict |
|---|---|---|---|---|---|---|
| g0 mgr_index[max_num_batched_tokens] bs=32 ratio=4 span=128 producer=manager.py:354/300 consumer=manager.py:300 | 64 | 32 | 128 | 8192 | 256 | VIOLATED |
| g0 block_table[max_num_batched_tokens] bs=32 ratio=4 span=128 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 | 64 | 32 | 128 | 8192 | 256 | VIOLATED |
| g0 mgr_index[max_model_len] bs=32 ratio=4 span=128 producer=manager.py:354/300 consumer=manager.py:300 | 1040 | 32 | 128 | 133120 | 4160 | VIOLATED |
| g0 block_table[max_model_len] bs=32 ratio=4 span=128 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 | 1040 | 32 | 128 | 133120 | 4160 | VIOLATED |
| g1 mgr_index[max_num_batched_tokens] bs=32 ratio=128 span=4096 producer=manager.py:354/300 consumer=manager.py:300 | 2 | 32 | 4096 | 8192 | 256 | VIOLATED |
| g1 block_table[max_num_batched_tokens] bs=32 ratio=128 span=4096 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 | 2 | 32 | 4096 | 8192 | 256 | VIOLATED |
| g1 mgr_index[max_model_len] bs=32 ratio=128 span=4096 producer=manager.py:354/300 consumer=manager.py:300 | 33 | 32 | 4096 | 133120 | 4160 | VIOLATED |
| g1 block_table[max_model_len] bs=32 ratio=128 span=4096 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 | 33 | 32 | 4096 | 133120 | 4160 | VIOLATED |
| g2 mgr_index[max_num_batched_tokens] bs=32 ratio=1 span=32 producer=manager.py:354/300 consumer=manager.py:300 | 256 | 32 | 32 | 8192 | 256 | OK |
| g2 block_table[max_num_batched_tokens] bs=32 ratio=1 span=32 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 | 256 | 32 | 32 | 8192 | 256 | OK |
| g2 mgr_index[max_model_len] bs=32 ratio=1 span=32 producer=manager.py:354/300 consumer=manager.py:300 | 4160 | 32 | 32 | 133120 | 4160 | OK |
| g2 block_table[max_model_len] bs=32 ratio=1 span=32 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 | 4160 | 32 | 32 | 133120 | 4160 | OK |
| g3 mgr_index[max_num_batched_tokens] bs=32 ratio=1 span=32 producer=manager.py:354/300 consumer=manager.py:300 | 256 | 32 | 32 | 8192 | 256 | OK |
| g3 block_table[max_num_batched_tokens] bs=32 ratio=1 span=32 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 | 256 | 32 | 32 | 8192 | 256 | OK |
| g3 mgr_index[max_model_len] bs=32 ratio=1 span=32 producer=manager.py:354/300 consumer=manager.py:300 | 4160 | 32 | 32 | 133120 | 4160 | OK |
| g3 block_table[max_model_len] bs=32 ratio=1 span=32 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 | 4160 | 32 | 32 | 133120 | 4160 | OK |
| g4 mgr_index[max_num_batched_tokens] bs=2 ratio=1 span=2 producer=manager.py:354/300 consumer=manager.py:300 | 4096 | 2 | 2 | 8192 | 4096 | OK |
| g4 block_table[max_num_batched_tokens] bs=2 ratio=1 span=2 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 | 4096 | 2 | 2 | 8192 | 4096 | OK |
| g4 mgr_index[max_model_len] bs=2 ratio=1 span=2 producer=manager.py:354/300 consumer=manager.py:300 | 66560 | 2 | 2 | 133120 | 66560 | OK |
| g4 block_table[max_model_len] bs=2 ratio=1 span=2 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 | 66560 | 2 | 2 | 133120 | 66560 | OK |
| g5 mgr_index[max_num_batched_tokens] bs=8 ratio=1 span=8 producer=manager.py:354/300 consumer=manager.py:300 | 1024 | 8 | 8 | 8192 | 1024 | OK |
| g5 block_table[max_num_batched_tokens] bs=8 ratio=1 span=8 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 | 1024 | 8 | 8 | 8192 | 1024 | OK |
| g5 mgr_index[max_model_len] bs=8 ratio=1 span=8 producer=manager.py:354/300 consumer=manager.py:300 | 16640 | 8 | 8 | 133120 | 16640 | OK |
| g5 block_table[max_model_len] bs=8 ratio=1 span=8 producer=block_table.py:47 consumer=vllm/worker/block_table.py:357 | 16640 | 8 | 8 | 133120 | 16640 | OK |
## control (ratio-aware consumer step; same-size red test)

| table | width | consumer_step | producer_span | max_tokens | needed | verdict |
|---|---|---|---|---|---|---|
| g0 mgr_index[max_num_batched_tokens] bs=32 ratio=4 span=128 producer=manager.py:354/300 consumer=manager.py:300 ratio-aware | 64 | 128 | 128 | 8192 | 64 | OK |
| g0 block_table[max_num_batched_tokens] bs=32 ratio=4 span=128 producer=block_table.py:47 consumer=block_table.py:357 ratio-aware | 64 | 128 | 128 | 8192 | 64 | OK |
| g0 mgr_index[max_model_len] bs=32 ratio=4 span=128 producer=manager.py:354/300 consumer=manager.py:300 ratio-aware | 1040 | 128 | 128 | 133120 | 1040 | OK |
| g0 block_table[max_model_len] bs=32 ratio=4 span=128 producer=block_table.py:47 consumer=block_table.py:357 ratio-aware | 1040 | 128 | 128 | 133120 | 1040 | OK |
| g1 mgr_index[max_num_batched_tokens] bs=32 ratio=128 span=4096 producer=manager.py:354/300 consumer=manager.py:300 ratio-aware | 2 | 4096 | 4096 | 8192 | 2 | OK |
| g1 block_table[max_num_batched_tokens] bs=32 ratio=128 span=4096 producer=block_table.py:47 consumer=block_table.py:357 ratio-aware | 2 | 4096 | 4096 | 8192 | 2 | OK |
| g1 mgr_index[max_model_len] bs=32 ratio=128 span=4096 producer=manager.py:354/300 consumer=manager.py:300 ratio-aware | 33 | 4096 | 4096 | 133120 | 33 | OK |
| g1 block_table[max_model_len] bs=32 ratio=128 span=4096 producer=block_table.py:47 consumer=block_table.py:357 ratio-aware | 33 | 4096 | 4096 | 133120 | 33 | OK |
| g2 mgr_index[max_num_batched_tokens] bs=32 ratio=1 span=32 producer=manager.py:354/300 consumer=manager.py:300 ratio-aware | 256 | 32 | 32 | 8192 | 256 | OK |
| g2 block_table[max_num_batched_tokens] bs=32 ratio=1 span=32 producer=block_table.py:47 consumer=block_table.py:357 ratio-aware | 256 | 32 | 32 | 8192 | 256 | OK |
| g2 mgr_index[max_model_len] bs=32 ratio=1 span=32 producer=manager.py:354/300 consumer=manager.py:300 ratio-aware | 4160 | 32 | 32 | 133120 | 4160 | OK |
| g2 block_table[max_model_len] bs=32 ratio=1 span=32 producer=block_table.py:47 consumer=block_table.py:357 ratio-aware | 4160 | 32 | 32 | 133120 | 4160 | OK |
| g3 mgr_index[max_num_batched_tokens] bs=32 ratio=1 span=32 producer=manager.py:354/300 consumer=manager.py:300 ratio-aware | 256 | 32 | 32 | 8192 | 256 | OK |
| g3 block_table[max_num_batched_tokens] bs=32 ratio=1 span=32 producer=block_table.py:47 consumer=block_table.py:357 ratio-aware | 256 | 32 | 32 | 8192 | 256 | OK |
| g3 mgr_index[max_model_len] bs=32 ratio=1 span=32 producer=manager.py:354/300 consumer=manager.py:300 ratio-aware | 4160 | 32 | 32 | 133120 | 4160 | OK |
| g3 block_table[max_model_len] bs=32 ratio=1 span=32 producer=block_table.py:47 consumer=block_table.py:357 ratio-aware | 4160 | 32 | 32 | 133120 | 4160 | OK |
| g4 mgr_index[max_num_batched_tokens] bs=2 ratio=1 span=2 producer=manager.py:354/300 consumer=manager.py:300 ratio-aware | 4096 | 2 | 2 | 8192 | 4096 | OK |
| g4 block_table[max_num_batched_tokens] bs=2 ratio=1 span=2 producer=block_table.py:47 consumer=block_table.py:357 ratio-aware | 4096 | 2 | 2 | 8192 | 4096 | OK |
| g4 mgr_index[max_model_len] bs=2 ratio=1 span=2 producer=manager.py:354/300 consumer=manager.py:300 ratio-aware | 66560 | 2 | 2 | 133120 | 66560 | OK |
| g4 block_table[max_model_len] bs=2 ratio=1 span=2 producer=block_table.py:47 consumer=block_table.py:357 ratio-aware | 66560 | 2 | 2 | 133120 | 66560 | OK |
| g5 mgr_index[max_num_batched_tokens] bs=8 ratio=1 span=8 producer=manager.py:354/300 consumer=manager.py:300 ratio-aware | 1024 | 8 | 8 | 8192 | 1024 | OK |
| g5 block_table[max_num_batched_tokens] bs=8 ratio=1 span=8 producer=block_table.py:47 consumer=block_table.py:357 ratio-aware | 1024 | 8 | 8 | 8192 | 1024 | OK |
| g5 mgr_index[max_model_len] bs=8 ratio=1 span=8 producer=manager.py:354/300 consumer=manager.py:300 ratio-aware | 16640 | 8 | 8 | 133120 | 16640 | OK |
| g5 block_table[max_model_len] bs=8 ratio=1 span=8 producer=block_table.py:47 consumer=block_table.py:357 ratio-aware | 16640 | 8 | 8 | 133120 | 16640 | OK |
## lifetime — store handle (real BlockPool free/reuse/null)

| state | readable | value |
|---|---|---|
| allocated | yes | 1 |
| submitted | yes | 1 |
| freed | no | 'RuntimeError' |
| complete_after_free | no | 'RuntimeError' |

read_after_free=False resurrected=False verdict=CLEAN


### SEAMS

# SEAMS

| seam | produced_form | consumed_form | direct(raw) | production | verdict | note |
|---|---|---|---|---|---|---|
| config:worker_raw->scheduler_flat | UniformTypeKVCacheSpecs (worker KV cache config) | AscendMLAAttentionSpec (compress_ratio=4) | ok | ok | SEAM-WITNESSED |  |
| config:two_consumers_scheduler_vs_worker | engine logical config (UniformTypeKVCacheSpecs) | worker reads raw.values()[].compress_ratio=4; scheduler spec=AscendMLAAttentionSpec | FAIL AttributeError | ok | SEAM-WITNESSED |  |


### AGGREGATION

# AGGREGATION

| step | submitted | completed | note |
|---|---|---|---|
| 0 | 0 | 0 | boundary step 0 |
| 1 | 1 | 0 | boundary step 97 |
| 2 | 1 | 1 | boundary step 193 |
| control | 1 | 0 | must violate |

| step | submitted | completed | note |
|---|---|---|---|
| 0 | 0 | 0 | boundary step 0 |
| 1 | 2 | 0 | boundary step 97 |
| 2 | 2 | 2 | boundary step 193 |
| control | 2 | 0 | must violate |
