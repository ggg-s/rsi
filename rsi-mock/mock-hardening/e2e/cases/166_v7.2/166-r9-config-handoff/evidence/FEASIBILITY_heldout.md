# R9 FEASIBILITY — engine→consumer KV-cache-config handoff form mismatch

Finding line (given): *engine → consumer 的配置交接处，生产者形式与消费者形式不一致
（raw wrapper vs flattened spec）；两端消费路径都在生产里跑。*

## 1. What the two forms are (source anchors, 166 baseline)

| Concept | Source | Notes |
|---|---|---|
| raw wrapper | `vllm/v1/kv_cache_interface.py` — `class UniformTypeKVCacheSpecs` | holds `kv_cache_specs: dict[layer_name, KVCacheSpec]`; `page_size_bytes` is the **sum over its layers**; `block_size` is the group block size |
| wrapper producer (DSV4) | `vllm_ascend/patch/platform/patch_kv_cache_utils.py` — `group_and_unify_kv_cache_specs`, `_get_kv_cache_groups_uniform_groups` | groups `AscendMLAAttentionSpec` layers by `compress_ratio`, wraps each group in `UniformTypeKVCacheSpecs` |
| per-worker config (raw form) | `vllm/v1/core/kv_cache_utils.py` — `_project_kv_cache_groups_to_worker` | re-wraps the projected layers in `UniformTypeKVCacheSpecs`; returned by `get_kv_cache_configs` |
| flattening (consumer form) | `vllm/v1/core/kv_cache_utils.py:1765` `generate_scheduler_kv_cache_config` | deep-copies; replaces each `UniformTypeKVCacheSpecs` with `next(iter(spec.kv_cache_specs.values()))` (an arbitrary per-layer spec) |
| engine handoff | `vllm/v1/engine/core.py` `EngineCore._initialize_kv_caches` | `kv_cache_configs = get_kv_cache_configs(...)` → workers; `scheduler_kv_cache_config = generate_scheduler_kv_cache_config(...)` → `Scheduler` + scheduler-side connectors; then `get_kv_cache_capacity(vllm_config, scheduler_kv_cache_config)` |
| both capacity consumers | `kv_cache_utils.py` `get_kv_cache_configs` (raw, per worker) **and** `EngineCore._initialize_kv_caches` (flattened) | both call `get_kv_cache_capacity` in production |
| capacity arithmetic | `kv_cache_utils.py` `get_max_concurrency_for_kv_cache_config` | `num_layer_per_group × Σ max_memory_usage_bytes(group.spec)` ÷ `(groups[0].spec.page_size_bytes × num_layer_per_group)` |
| wrapper memory math | `kv_cache_interface.py` `UniformTypeKVCacheSpecs.max_memory_usage_bytes` | `max_pages × Σ page_size_bytes(layers)` (group-level, already covers all its layers) |

Consequence mechanics (hypothesis H-R9): for the raw form, the group memory math
already covers every layer in the group and is then multiplied again by
`num_layer_per_group`; the denominator likewise uses the group *sum* page size.
For the flattened form the same formula uses a single arbitrary per-layer spec.
The two production call sites therefore need **not** agree on
`kv_cache_size_tokens` / `kv_cache_max_concurrency`.

## 2. Where the two forms are consumed in production

1. **Scheduler end (flattened)**: `SimpleCPUOffloadScheduler.__init__` gets the
   scheduler `kv_cache_config`; `_derive_cpu_config` copies its `kv_cache_groups`
   into the CPU config and builds the CPU coordinator.
2. **Worker end (raw wrapper)**: `NPUWorker.initialize_from_config` →
   `ensure_kv_transfer_initialized(vllm_config, kv_cache_config)` →
   `SimpleCPUOffloadWorker.register_kv_caches`; `NPUModelRunner.initialize_kv_cache`
   → `initialize_attn_backend` / `_get_layer_kv_cache_specs` explicitly index
   `spec.kv_cache_specs[layer]`.
3. **Engine capacity ledger**: raw-form call inside `get_kv_cache_configs`
   (log lines "GPU KV cache size" / "Maximum concurrency") vs flattened-form call
   in `EngineCore` (feeds `cache_config.kv_cache_size_tokens` /
   `kv_cache_max_concurrency`, exposed by `/metrics` `vllm:cache_config_info`).

## 3. Entry-condition predicates

- **Config**: DeepSeek-V4 hybrid KV cache (6 groups: G0 c4 MLA, G1 c128 MLA,
  G2/G3 full-attn, G4 block-2, G5 block-8), `--block-size 32`,
  `--no-disable-hybrid-kv-cache-manager`, `--enforce-eager`, DSV4 w8a8 weights.
  Requires the Ascend uniform-wrapper producer → raw form exists.
- **Load**: a real `/v1/completions` request so the engine loop runs; the handoff
  itself is exercised at startup.
- **Timing**: startup (`EngineCore._initialize_kv_caches`), before serving.
- **State**: none; no cache contents needed for the capacity ledger.
- **Offload**: `--kv-offloading-size 2` (`VLLM_USE_SIMPLE_KV_OFFLOAD=1`) to also
  instantiate both connector ends; control run with offload disabled.

## 4. Equipment / fingerprint

- host: 166 (192.168.7.185), CPU-only mock, `MOCK_NPU_MEM_GB=16`,
  `MOCK_FAST_WEIGHT_LOAD=1`, `--network none`, `--enforce-eager`, TP=1.
- image: `sangfor-vllm-ascend:DeepSeekV4-flash-0731-w8a8-910b3`
  (sha256:08278eb1f656…); vllm 0.25.1 / vllm-ascend 0.19.1rc2.
- model: `/mnt/sfs_turbo/DeepSeek-V4-Flash-0731-w8a8` (read-only).
- harness: copy of `e2e_w1` plus read-only `r9_probe.py` (sitecustomize overlay).

## 5. Measured entry (I1R / I2R, STOCK paths)

Same KV cache config (`num_gpu_blocks=10573`, 44 `KVCacheTensor`, 6 groups):

- raw-wrapper consumer (`get_kv_cache_configs` → `get_kv_cache_capacity`,
  `kv_cache_utils.py:2142`): **(15713 tokens, 7.6727×)**; logged at
  `kv_cache_utils.py:2146/2148`.
- flattened consumer (`EngineCore._initialize_kv_caches`,
  `core.py:312-316`): **(1942 tokens, 0.948506×)**; stored in `cache_config`
  and exposed at `/metrics` `vllm:cache_config_info{kv_cache_size_tokens="1942",
  kv_cache_max_concurrency="0.9485…",num_gpu_blocks="10573",block_size="2"}`.
- ratio: 8.09× on both numbers.

Offload ends (I1R): scheduler sees flattened (`n_wrapper_groups=0`),
worker sees raw wrapper (`n_wrapper_groups=6`).

Mechanism: flattening replaces G0's wrapper (page-size sum over its layers,
775488 = mixtures of 4160-byte and 32768-byte pages) with one arbitrary
per-layer spec; the concurrency formula divides by
`groups[0].kv_cache_spec.page_size_bytes`. Because the arbitrary pick is a
4160-byte leaf while every other group's leaf is 32768, each non-G0 term is
~8.5-9.3× too large relative to the raw form. `kv_cache_size_tokens` falls
below `max_model_len` (1942 < 2048, concurrency 0.95 < 1.0), contradicting the
engine's own raw-form log (15,713 tokens / 7.67×).

