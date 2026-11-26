# C48-003 ITERATIONS (w4)

Environment: 199, image `sangfor-vllm-ascend-glm5.2:v0.23.1`, CPU-only `--network none`.
Model: GLM fake weights (1 MLA KV group). Eager offload mode.

## It.0 — source anchor + assembly smoke
- `verify_src.sh`: loaded `vllm`=`/w/vllm_src`, `vllm_ascend`=`/w/vllm_ascend_src`
  (mock baseline). `drain_submissions` ABSENT in loaded code (most severe form).
- Probe meta-path finder installs in every process; `installed` logged.

## It.1 — first engine boot (FAILED, fixed)
- Error: `Flash Comm v1 is only supported when tp_size > 1`.
- Cause: `mock_additional_config p` set `enable_flashcomm1=true` with TP=1.
- Fix: `MOCK_FLASHCOMM1_ENABLE=false`, `MOCK_DSA_CP_ENABLE=false` in case env.

## It.2 — baseline (no delay, no hold) — CONTROL #1
- Attach OK: `SimpleCPUOffloadConnector: role=SCHEDULER, per_rank=2.00 GB,
  world_size=1, mode=eager`; `AscendSimpleCPUOffloadConnector: swapped CUDA worker
  for NPU worker (per_rank=2.00 GB)`; `SimpleCPUOffloadNPUWorker: 177 unique NPU KV
  tensors, allocating 176 CPU blocks (2.00 GB)`.
- GPU KV = 1,408 tokens = 11 blocks @ 128 tok/block (prefix caching forces 128).
- Workload NW=3, 250 words (~500 tok), max_tokens=300, max-num-seqs=2.
- 3/3 HTTP 200 (63s / 124s / 156s).
- Probe: 184 engine steps, 5 stores, 5 copies (all ~10 ms), 1 preemption flush.
  The flush had NO in-flight store (`store_events_pub=[]`, no store copy in window).
  Block 7 (a store source) was reallocated by get_new_blocks 1.3 s AFTER its own
  store completed -> normal, not a race.
- => control reading: with instant copies there is no overlap window.

## It.3 — hold-until-flush (deterministic overlap) — see C48-003.md for readings
