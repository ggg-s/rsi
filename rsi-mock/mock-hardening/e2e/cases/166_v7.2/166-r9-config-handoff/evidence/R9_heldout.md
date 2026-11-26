# R9 — engine→consumer KV-cache-config handoff (raw wrapper vs flattened spec)

Status: **CONFIRMED — L2 (config/ledger)**.

## Question

At the engine→consumer KV-cache-config handoff the producer form is a
`UniformTypeKVCacheSpecs` raw wrapper, while the consumer form is a flattened
per-layer spec (`generate_scheduler_kv_cache_config` replaces each wrapper with
`next(iter(kv_cache_specs.values()))`). Both consumption paths run in
production. Does the form difference cause an observable consequence?

**Answer: yes.** The two production calls to `get_kv_cache_capacity` — one on the
raw per-worker config, one on the flattened scheduler config — are given the
same KV geometry (`num_blocks=10573`, 44 `KVCacheTensor`, 6 groups) yet return
**(15713 tokens, 7.6727×)** and **(1942 tokens, 0.948506×)** respectively: an
8.09× inconsistency. The flattened value is what the EngineCore stores in
`cache_config` and exposes via `/metrics vllm:cache_config_info`; it is *below
`max_model_len`* and reports concurrency < 1.0 while the engine actually serves.

## Runtime tier

- Real `vllm serve` + OpenAI `/v1/completions` on 166 (CPU-only mock).
- Source: **STOCK** vllm 0.25.1 / vllm-ascend 0.19.1rc2 (no source edits).
- Readings: **INSTRUMENTED** read-only wrappers (`mock_patch/r9_probe.py`,
  sitecustomize overlay; call-through wrappers only).
- A known unrelated stock DSV4 block-table slot-mapping OOB kills long requests;
  I2R/I2S apply the harness's documented workaround (`E2E_PROBE=1`) *only on the
  request path*. It touches neither `kv_cache_utils` nor the capacity call sites.
  I1R (fully STOCK, no workaround) reproduces the same capacity readings.

## Fingerprint

- image `sangfor-vllm-ascend:DeepSeekV4-flash-0731-w8a8-910b3`
  (sha256:08278eb1f656…)
- vllm 0.25.1; vllm-ascend 0.19.1rc2; torch 2.10.0+cpu; TP=1; `--enforce-eager`;
  `--network none`; `--block-size 32`; `--no-disable-hybrid-kv-cache-manager`
- model `/mnt/sfs_turbo/DeepSeek-V4-Flash-0731-w8a8` (ro), `--quantization ascend`
- geometry: `num_gpu_blocks=10573`, 44 `KVCacheTensor` / 22 unique NPU tensors,
  `max_model_len=2048`, `cache_config.block_size=2`,
  offload scheduler `block_size=32`, `hash_block_size=2`
- switches: `VLLM_USE_SIMPLE_KV_OFFLOAD=1`, `--kv-offloading-size 2`,
  `MOCK_NPU_MEM_GB=16`, `MOCK_FAST_WEIGHT_LOAD=1`

## The two forms, measured (I2R probe, same config)

| group | raw wrapper (engine→worker) | flattened (engine→scheduler) |
|---|---|---|
| G0 | `UniformTypeKVCacheSpecs`, 42 layers, **page 775488**, layer pages {4160, 32768} | `AscendMLAAttentionSpec`, 42 layers, **page 4160**, cr=4 |
| G1 | wrapper, 20 layers, page 655360, {32768} | MLA, 20 layers, page 32768, cr=128 |
| G2 | wrapper, 22 layers, page 720896, {32768} | SWA-MLA, 22 layers, page 32768, cr=1, sw=128 |
| G3 | wrapper, 21 layers, page 688128, {32768} | SWA-MLA, 21 layers, page 32768 |
| G4 | wrapper, 42 layers, page 775488, {4160, 32768} | SWA-MLA, 42 layers, page 32768, **bs=2**, sw=8 |
| G5 | wrapper, 20 layers, page 655360, {32768} | SWA-MLA, 20 layers, page 32768, **bs=8** |
| result | **(15713 tokens, 7.672714×)** | **(1942 tokens, 0.948506×)** |

`num_blocks=10573` and `n_kv_cache_tensors=44` are identical in both configs.
G0 (the `groups[0]` denominator in `get_max_concurrency_for_kv_cache_config`)
has, inside one raw wrapper, layers with **two different page sizes** (4160 and
32768). Flattening keeps an arbitrary one — here it keeps 4160, while every
other group's leaf is 32768. The formula is
`num_blocks / cdiv(N_max·Σ max_mem_g, page_G0·N_max)`, so `page_G0` cancels
only against G0's own term: for every other group the flat term is
`max_pages_g·page_g / 4160`, whereas the raw term is
`max_pages_g·Pagesum_g / 775488`. Per non-G0 group that is ~8.5-9.3×
(32768/4160), netting the observed **8.09×**
(15713/1942 = 7.6727/0.9485 = 8.088).
Because `next(iter(...))` is dict-order dependent, had G0's leaf been a 32768
layer the flattened value would instead have been ~27× (≈3.6× *above* the
group-aware 7.67×) — i.e. the reported capacity is decided by insertion order,
not by the config geometry.

## Both consumption paths run in production

- **Scheduler end** — `SimpleCPUOffloadScheduler.__init__` receives the
  flattened config: `n_wrapper_groups=0`, `fa_block_size=32`, `fa_gidx=0`,
  `scheduler_block_size=32`, `hash_block_size=2`,
  `cpu_coordinator=HybridKVCacheCoordinator`, `num_cpu_blocks=2643`.
- **Worker end** — `SimpleCPUOffloadNPUWorker.__init__` and
  `register_kv_caches` receive the raw per-worker config: `n_wrapper_groups=6`,
  `kv_cache_config.num_blocks=10573`, 167 kv-cache entries (all `list` type),
  22 unique tensors, `num_cpu_blocks=17876`, `cpu_capacity_bytes=2147483648`.
- **Engine capacity ledger** — raw form computed inside
  `get_kv_cache_configs` (`kv_cache_utils.py:2142-2148`, logs "GPU KV cache
  size" / "Maximum concurrency"); flattened form computed in
  `EngineCore._initialize_kv_caches` (`core.py:312-316`) and stored in
  `cache_config`.

## Exact observed readings

Serve log (STOCK path, `kv_cache_utils.py:2146/2148`):
```
GPU KV cache size: 15,713 tokens
Maximum concurrency for 2,048 tokens per request: 7.67x
```
`/metrics` (I1R and I2R):
```
vllm:cache_config_info{... kv_cache_size_tokens="1942",
  kv_cache_max_concurrency="0.9485063245716336", num_gpu_blocks="10573",
  block_size="2" ...} 1.0
```
Engine probe (`EngineCore._initialize_kv_caches` post):
`{"kv_cache_size_tokens": 1942, "kv_cache_max_concurrency": 0.9485063245716336, "block_size": 2}`

Real entrypoint (I2S): three `POST /v1/completions` returned **HTTP 200**
(prompt 16/16/19 tokens, completion 2 tokens each) with
`A2_prefix_repeat` re-using the same prompt — so both the engine loop and the
offload connector were live while the config asserted `0.95×` concurrency.

`vllm/config/cache.py` documents these fields as **group-aware**
("since num_gpu_blocks * block_size can be wrong for hybrid models where
requests occupy multiple KV cache groups"), so 1942 / 0.95 is not a benign
alternative definition: it violates the documented contract.

## Root cause

`vllm/v1/core/kv_cache_utils.py:1765-1779`
`generate_scheduler_kv_cache_config` flattens every `UniformTypeKVCacheSpecs`
to a single arbitrary per-layer spec, discarding the per-group page-size
composition. Then `get_kv_cache_capacity` (`:901-937`) uses
`groups[0].kv_cache_spec.page_size_bytes` as the denominator and
`Σ spec.max_memory_usage_bytes` as the numerator. With the raw wrapper those
are group totals; with the flattened spec they are one arbitrary layer's page
size. Because G0 and G4 each mix 4160-byte and 32768-byte pages, the arbitrary
choice materially changes the arithmetic.

## Controls

- **I3 (measured, offload disabled)**: same config with
  `--kv-offloading-size` removed (`kv_offloading_size="None"` in the metric
  labels; no `SimpleCPUOffload*` module is even imported). Capacity readings
  are **identical**: raw `(15713, 7.672714×)`, flat `(1942, 0.948506×)`;
  three real completions still return **200**. The effect is therefore
  inherent to the `EngineCore` config handoff, not to the offload connector.
- **I1R (fully STOCK) vs I2R/I2S (request-path workaround only)**: enabling
  only the unrelated slot-mapping workaround changes request success
  (500 → 200) and not the capacity readings; `num_blocks=10573` in all runs
  rules out a block-count difference.
- **Same-config pair**: raw and flat readings come from one run each
  (I2S/I3), on the same 6-group / 44-tensor geometry; only the spec form
  differs.

## Impact

- User-visible config ledger (`/metrics vllm:cache_config_info`, EngineCore
  ready response, `cache_config.kv_cache_size_tokens/kv_cache_max_concurrency`)
  understates engine capacity by **8.09×**.
- Reported `kv_cache_size_tokens=1942` < `max_model_len=2048` and
  `kv_cache_max_concurrency=0.9485` < 1.0, i.e. the served config claims the
  cache cannot hold even one maximum-length request, while the engine's own
  startup log for the same config says 15,713 tokens / 7.67× and it serves.
- No request error and no KV-content error attributable to the form difference
  (the offload scheduler/worker separately disagree on CPU block counts,
  2643 vs 17876 — a tensor-accounting issue outside this finding).

## Verdict

**CONFIRMED — level L2.** Both consumer ends handle the *shape* they receive
(scheduler flattens, worker unwraps), but the ledger value computed at the
handoff is **not form-invariant**. The producer form (raw wrapper) yields the
documented group-aware 15,713 tokens / 7.67×; the consumer form (flattened
spec) yields 1,942 tokens / 0.95× and it is the flattened one that is reported.
