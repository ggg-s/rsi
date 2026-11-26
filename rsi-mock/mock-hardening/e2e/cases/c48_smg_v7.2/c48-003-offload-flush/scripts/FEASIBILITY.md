# C48-003 FEASIBILITY — can the SimpleCPUOffload flush race be exercised in this mock E2E?

## Question
Assemble `SimpleCPUOffloadConnector` in a real vLLM run (CPU-only mock, no NPU) and
create a window where a preemption flush (`handle_preemptions(need_flush=True)`)
happens while a D2H store copy is queued/in-flight, then observe whether the flush
waits for it and whether the CPU copy is affected.

## Assembly path (real entry, stock code)
`--kv-offloading-size <GiB> --kv-offloading-backend native` + `VLLM_USE_SIMPLE_KV_OFFLOAD=1`
+ `--enable-prefix-caching`. vllm `config/vllm.py` sets `kv_connector="SimpleCPUOffloadConnector"`;
vllm-ascend `register_connector()` overrides it to `AscendSimpleCPUOffloadConnector`
with `SimpleCPUOffloadNPUWorker`. Default mode is `eager` (`lazy_offload` default False),
so `_prepare_eager_store_specs` is the store scheduler.

## Environment feasibility
- CPU-only, `--network none`; mock bootstrap provides fake NPU streams/events and a
  real byte-moving memcpy behind `swap_blocks_batch` (see FIDELITY section 4), so the
  D2H store path is functional and content is observable.
- GLM fake weights give a single MLA KV group (simplest); block_size becomes 128 with
  prefix caching. Per-block KV ~= 78 layers x 576 x 2 B x 128 tok ~= 11 MiB, so a
  128 MiB GPU KV budget ~= 11 blocks - enough for one 1024-token request, forcing
  preemption once two requests grow together.
- Preemption reachable with `--max-num-seqs 2` and two requests whose prompt blocks
  both fit at admission but whose decode growth exceeds the budget.

## Instrumentation feasibility
A meta-path finder wraps the loaded modules read-only and emits JSONL: launch/copy
timeline, flush enter/exit with the published-event list and the in-flight-store set,
scheduler store specs, and `BlockPool` ref-count trace for store-source blocks.
A copy-leaf delay (`R57_DELAY_S`) amplifies the window; a copy hold
(`R57_HOLD_UNTIL_FLUSH`) makes the overlap deterministic. A drain-before-flush
(`R57_DRAIN_BEFORE_FLUSH`) is the constructed control.

## Expected ceiling
- L2 (flush returns while a store is in-flight / not in `_store_events`): expected
  reachable with the delay.
- L3 (actual wrong CPU bytes): depends on whether the store-source GPU block can be
  freed/reused before the copy reads it. `_prepare_eager_store_specs` calls
  `gpu_block_pool.touch(...)` and `_process_store_completion` frees only at completion;
  if that holds, the D2H source is pinned and L3 is structurally blocked (to be shown
  with the ref-count trace + src digest).
