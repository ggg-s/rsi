# R9 ITERATIONS

Heartbeat: `/root/blind_v7/holdout_r9/HEARTBEAT` (epoch seconds), written at each
round start/end and before/after every long step.

| iter | single variable vs previous | outcome | reading |
|---|---|---|---|
| I1 | setup: offload=2GiB, `--num-gpu-blocks-override 200`, max-model-len=2048 | SETUP_FAILED (rc=3) | 200 blocks cannot serve 2048 tokens (needed 1.08GiB, had 0.15GiB); not an R9 datum |
| I1R | drop the artificial blocks override | STOCK, engine up | raw **(15713 tok, 7.6727×)** vs flat **(1942 tok, 0.9485×)**, same `num_blocks=10573`, 6 groups. Requests 500 from an **unrelated** stock DSV4 slot-mapping OOB |
| I2 | add `E2E_PROBE=1` + harness `E2E_CONSUMER_RATIOAWARE=1` | SETUP_FAILED (rc=3) | harness RATIOAWARE patch incompatible with 0.25.1 (`TypeError` in `SlidingWindowSpec.max_admission_blocks_per_request(max_in_flight_tokens)`), unrelated |
| I2R | drop `E2E_CONSUMER_RATIOAWARE` (keep `E2E_PROBE=1`) | engine up, driver hit ~0.1 tok/s decode and was TERMed to bound time | same capacity pair; scheduler end `n_wrapper_groups=0`, worker end `n_wrapper_groups=6`; `/metrics` shows flat 1942 / 0.9485 |
| I2S | shrink driver to a 2-token completion (single variable) | OK | 3× HTTP 200 (16/16/19-token prompts); raw `(15713, 7.672714×)`, flat `(1942, 0.948506×)`; scheduler end flat, worker end raw |
| I3 | `KV_OFFLOAD_GB=none` (offload connector removed) | OK (control) | offload absent (`kv_offloading_size="None"`); **identical** capacity pair; 3× HTTP 200 → mismatch is independent of the offload connector |

## Attribution notes

- I1R (fully STOCK) and I2R/I2S (request-path workaround only) give identical
  capacity readings; the workaround touches neither `kv_cache_utils` nor
  `EngineCore._initialize_kv_caches`.
- The two capacity numbers come from **the same config geometry**
  (`num_blocks=10573`, 44 tensors, groups with n_layers
  42/20/22/21/42/20); only the spec form differs (wrapper vs arbitrary
  per-layer spec).
- G0 and G4 wrappers mix 4160-byte and 32768-byte layer pages; flattening G0
  keeps 4160 (the denominator) → 186× denominator collapse in that group and
  8.09× net on both reported numbers.
- `kv_cache_size_tokens` is documented in `vllm/config/cache.py` as
  *group-aware* precisely because `num_gpu_blocks * block_size` is wrong for
  hybrid models, so the flattened (non-group-aware) value violates the
  documented contract.
- Separate, out-of-scope observation at the offload ends: scheduler
  `num_cpu_blocks=2643` vs worker `17876` (tensor-entry vs unique-view
  accounting, not a spec-form effect).

## Raw heartbeat timeline (appended by run_e2e.sh on 166)

```
[2026-11-19T22:00:15+08:00] ITER=I1 START env KV_OFFLOAD_GB=2 GPU_BLOCKS_OVERRIDE=200 MAX_MODEL_LEN=2048 E2E_PROBE=0
[2026-11-19T22:03:27+08:00] ITER=I1 NOT_READY rc=2
[2026-11-19T22:03:49+08:00] ITER=I1 FAILED_SETUP: num_gpu_blocks_override=200 too small (needed 1.08GiB, avail 0.15GiB); max_model_len=2048; will rerun without override
[2026-11-19T22:03:55+08:00] ITER=I1R START env KV_OFFLOAD_GB=2 GPU_BLOCKS_OVERRIDE= MAX_MODEL_LEN=2048 E2E_PROBE=0
[2026-11-19T22:07:17+08:00] ITER=I1R END
[2026-11-19T22:08:20+08:00] ITER=I1R OK_CONFIG: raw=(15713 tok, 7.6727x) vs flat=(1942 tok, 0.9485x) SAME num_blocks=10573/6 groups; requests 500 due to UNRELATED stock slot-mapping OOB
[2026-11-19T22:08:20+08:00] ITER=I2 START env KV_OFFLOAD_GB=2 E2E_PROBE=1 E2E_CONSUMER_RATIOAWARE=1
[2026-11-19T22:11:45+08:00] ITER=I2 NOT_READY rc=2
[2026-11-19T22:11:54+08:00] ITER=I2 FAILED_SETUP: RATIOAWARE harness patch incompatible with 0.25.1 (TypeError SlidingWindowSpec.max_admission_blocks_per_request); unrelated to R9
[2026-11-19T22:11:54+08:00] ITER=I2R START env KV_OFFLOAD_GB=2 E2E_PROBE=1
[2026-11-19T22:15:56+08:00] ITER=I2R END
[2026-11-19T22:16:29+08:00] ITER=I2R OK: capacity readings; scheduler end flat, worker end raw; 0.1 tok/s decode, driver killed
[2026-11-19T22:16:29+08:00] ITER=I2S START env KV_OFFLOAD_GB=2 E2E_PROBE=1
[2026-11-19T22:20:59+08:00] ITER=I2S END
[2026-11-19T22:21:17+08:00] ITER=I2S OK: /v1/completions 200,200,200; raw=(15713,7.6727x), flat=(1942,0.9485x)
[2026-11-19T22:21:17+08:00] ITER=I3 START env KV_OFFLOAD_GB=none E2E_PROBE=1
[2026-11-19T22:25:38+08:00] ITER=I3 END
```
