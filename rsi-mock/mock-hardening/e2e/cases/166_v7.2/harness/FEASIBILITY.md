# Feasibility: HTTP-level E2E on the 166 baseline (CPU-only, no NPU)

Status: **runtime_tier = mock-0.25.1** (real `vllm serve` + real OpenAI HTTP API,
910B mock runtime replacing torch_npu/CANN device calls on CPU).

## Fingerprint

- Host: 166 (`192.168.7.185`, via 199 jump host)
- Image: `sangfor-vllm-ascend:DeepSeekV4-flash-0731-w8a8-910b3`
- vLLM: `0.25.1+empty` (clean source `/root/blind/src_clean/workspace/vllm` -> `/vllm-workspace:ro`)
- vllm-ascend: `0.19.1rc2.dev1265+g50e0ce608` (clean source mounted read-only)
- torch `2.10.0+cpu`, torch_npu replaced by mock, CANN 9.0.1 present but no device
- Model: `/mnt/sfs_turbo/DeepSeek-V4-Flash-0731-w8a8` (294 GB, mounted `/model:ro`),
  loaded through `MOCK_FAST_WEIGHT_LOAD=1` (weights take 0.0 GB, ~20 s)

## Run shape

Every process runs inside `docker run --rm --network none --shm-size=16g`
(CPU only, loopback only). Source tree and `/pkg` (mock runtime) are read-only
mounts; all writes go to `/root/blind_v7/e2e_w1` (mounted `/work`).

## Startup command (effective)

```bash
docker run -d --rm --name e2e_srv --network none --shm-size=16g \
  --entrypoint bash \
  -v /root/blind/src_clean/workspace:/vllm-workspace:ro \
  -v /root/blind_v7/rsi-mock:/pkg:ro \
  -v /root/blind_v7/e2e_w1:/work \
  -v /mnt/sfs_turbo/DeepSeek-V4-Flash-0731-w8a8:/model:ro \
  -e PYTHONPATH=/work/mock_patch:/pkg/mock-runtime/mock_packages \
  -e MOCK_AUTOLOAD=1 -e MOCK_NPU_MEM_GB=16 -e MOCK_FAST_WEIGHT_LOAD=1 -e E2E_PROBE=1 \
  sangfor-vllm-ascend:DeepSeekV4-flash-0731-w8a8-910b3 \
  bash -lc 'bash /work/scripts/serve_foreground.sh'
```

`vllm serve /model --host 127.0.0.1 --port 18080 --served-model-name dsv4
--max-model-len 2048 --max-num-batched-tokens 2048 --max-num-seqs 8 --block-size 32
--gpu-memory-utilization 0.5 --no-disable-hybrid-kv-cache-manager --trust-remote-code
--tokenizer-mode deepseek_v4 --quantization ascend --enable-prefix-caching
--enable-chunked-prefill --enforce-eager --kv-offloading-size 2 --kv-offloading-backend native`

Deviations from production startup are implementation-level only (single DP/TP,
small context, no speculative decoding, no cudagraph); the defect-bearing code
(`vllm/v1/simple_kv_offload/manager.py`) and the DSV4 hybrid KV geometry are the
same real code path.

## Compatibility work (all in the writable dir, no source edits)

`/work/mock_patch/sitecustomize.py` (adapter) + built C artifacts:

1. **`vllm.__version__ = dev`** on the clean tree -> export `VLLM_VERSION=0.25.1`
   (`vllm_ascend.utils.vllm_version_is` raises otherwise).
2. **torch_npu pre-imported before mock install**: `mock_bootstrap.ensure_build_generated_modules`
   probes `import vllm_ascend` to find `_build_info.py`, which pulls the Ascend
   platform and the real torch_npu, making `install(strict=True)` fail. Adapter
   pre-seeds the same in-memory `vllm_ascend._build_info` stub so the probe short
   circuits, then installs the mock before any vllm import.
3. **triton ascend driver** needs `torch_npu.__file__` and `libtorch_npu.so`; adapter
   sets `torch_npu.__file__` to the real package path and preloads the mock's
   `fake_libtorch_npu/libtorch_npu.so`; `TRITON_ASCEND_ARCH=Ascend910B1`.
4. **`npu_hc_pre_v2` missing in C1 registry (45 ops)**: built the mock's C(host)
   `libvllm_ascend_C.so` (50 real host-check ops) from the clean `csrc`.
5. **`aclnnHcPre` resolved to CANN's real vendor custom op** (calls `rtGetAiCoreCount`
   -> 0x32898 without an NPU). Adapter rewrites `ASCEND_OPP_PATH` /
   `ASCEND_CUSTOM_OPP_PATH` (including the value vllm-ascend injects in child
   processes) to `/work/mock_patch/fake_opp`, whose `op_api/lib/libcust_opapi.so`
   is the generated aclnn stub library (2342 symbols incl. `aclnnHcPre`).

## Blockers encountered and resolved

| # | Blocker | Resolution |
|---|---|---|
| B1 | `vllm_version_is` ValueError (version dev) | `VLLM_VERSION=0.25.1` |
| B2 | mock install refused (torch_npu already imported) | adapter pre-seeds `_build_info`, installs first |
| B3 | triton `torch_npu.__file__` / missing `libtorch_npu.so` | set `__file__`, build+preload fake shim |
| B4 | `torch.ops._C_ascend.npu_hc_pre_v2` not registered | build C(host) `libvllm_ascend_C.so` |
| B5 | `aclnnHcPre` -> CANN -> `rtGetAiCoreCount` | fake OPP vendor tree for the stub opapi |

## Final E2E findings (2026-11-19)

Runtime tier used: **mock-0.25.1** (`vllm serve`, CPU-only, `--network none`, DSV4 flash w8a8 on 910b3 image). The offload manager under test is **stock**; all instrumentation is read-only wrappers in `mock_patch/e2e_probe.py` (installed via the adapter `sitecustomize`).

| defect | E2E verdict | level | key reading |
|---|---|---|---|
| R2 (partial compressed page skipped) | **CONFIRMED** | L2 (offload ledger) | control `r2_control` G0 store=1, no late skip; case `r2` G0 store=0, `late_hashable_skipped=1`, no `store_complete` |
| R3 (finish-step full page not persisted) | **CONFIRMED** | L2 (offload ledger) | `r3` (380+4=384) stores **2/3** pages; positive control `r3_prefill` (384+3) stores **3/3** |
| R1 (bare block_size compressed-group indexing) — production config | **UNREACHABLE with a real CPU hit** | (would be L1) | every same-prefix request: real `hit=0`, per-group CPU blocks all 0; two independent gates: G1 page 4096 > remainder (<4096), and SWA/state groups store only window-tail blocks (8/8/8/32 vs 256/256/4096/1024) |
| R1 — reduced/injected geometry (`config_substitute=E2E_FORCE_HIT`) | **CONFIRMED L1** | L1 | stock consumer: `manager.py:388 IndexError: list index out of range`, EngineCore fatal, B=500; ratio-aware control consumer: same hit -> B=200（详见 R1.md §8） |

Geometry (observed): groups `[bs, compress_ratio, eff]` =
G0 `[32, 4, 128]` (AscendMLAAttentionSpec), G1 `[32, 128, 4096]` (AscendMLAAttentionSpec),
G2/G3 `[32, 1, 32]`, G4 `[2, 1, 2]`, G5 `[8, 1, 8]` (AscendSlidingWindowMLASpec);
`scheduler_block_size=32`, `hash_block_size=2`; `SimpleCPUOffloadNPUWorker`, 2 GiB CPU offload.

All HTTP requests returned **200** with correct completion token counts; the two L2 defects affect the offload ledger/hit rate, not response correctness. `logs/` holds `fingerprint.txt`, per-group `probe_group_*.jsonl`, `case_*.jsonl`, `summary_*.txt`, `inspect.txt`.

Note: `run_e2e.sh`'s in-run `summarize.py` call originally pointed at the container path `/work/logs`; it is fixed to pass `LOGDIR`/`PROBE_LOG`. Per-group summaries were regenerated as `logs/summary_small.txt` and `logs/summary_r1.txt`.
