# C48-003 FIDELITY — which source is actually loaded, and which C48-003 form applies

Date: 2026-11-19 (run w4). Image: `sangfor-vllm-ascend-glm5.2:v0.23.1` (sha256 `6993d693d040...`).

## 1. Loaded packages (empirically, inside the same PYTHONPATH the engine uses)

`verify_src.sh` run in the container with
`PYTHONPATH=/w/mock_packages:/w/vllm_src:/w/vllm_ascend_src` produced:

```
VLLM_FILE      /w/vllm_src/vllm/__init__.py            (0.23.0)
ASCEND_FILE    /w/vllm_ascend_src/vllm_ascend/__init__.py (0.23.0)
```

`/w/vllm_src` and `/w/vllm_ascend_src` are symlinks to the mock archived baseline
`/home/mock_910b/vllm_src` and `/home/mock_910b/vllm_ascend_src`. These are put on
`PYTHONPATH` **ahead of** the image's site-packages, so the engine loads the mock
baseline, **not** `/root/c48_src`, and **not** the image site-packages.

## 2. drain_submissions status — the MOST SEVERE form

| source tree | `NPUDmaCopyBackend.drain_submissions` | `event_lock` |
|---|---|---|
| `/root/c48_src/vllm-ascend` (C48 hotfix) | **present** (copy_backend.py L107-125) | present |
| **loaded** `/home/mock_910b/vllm_ascend_src` | **ABSENT** | **ABSENT** |
| loaded `vllm` (native `DmaCopyBackend`) | ABSENT (CUDA class identical to C48 src) | — |

Container check:
```
BACKEND_HAS_drain_submissions False
BACKEND_HAS_event_lock         False
GREP_DRAIN_ASCEND=NONE
GREP_DRAIN_VLLM=NONE
```

So the loaded code is the **more severe form**: there is no host-side FIFO barrier at
all (neither a called one nor an uncalled hotfix). Even in `/root/c48_src`, `drain_submissions`
is defined but has **0 call sites** (the C48 and loaded `vllm/v1/simple_kv_offload/worker.py`
are byte-identical; `_flush_and_sync_all` only synchronizes already-published
`_load_events` / `_store_events`).

## 3. `_flush_and_sync_all` in the loaded code

Verified via `inspect.getsource` inside the container
(`FLUSH_CALLS_drain False`). It iterates `self._load_events` / `self._store_events`
(the **published** lists) and `clear()`s them; it never touches the backend
`SimpleQueue` nor a not-yet-recorded event. A job that is still queued or whose copy
thread has not yet `event.record(...)`+`append` has no entry here, so the flush does
not wait for it.

## 4. Byte-move fidelity (needed for any L3 content claim)

The mock **does move real bytes**: `NPUDmaCopyBackend` → `npu_mem_ops.copy_blocks`
→ `torch.ops._C_ascend.swap_blocks_batch` → the loaded C(host) product
(`/w/mock_packages/vllm_ascend_C_meta/libvllm_ascend_C.so`, 65 ops) → fake
`libascendcl` `aclrtMemcpyBatchAsync`, which performs a genuine same-host `memcpy`.
Therefore an L3 "dst content wrong" claim is observable in principle (not masked by
a no-op mock copy).

## 5. What is / is not stock

- Stock: all `vllm`/`vllm_ascend` business logic, `SimpleCPUOffload*`, scheduler,
  `BlockPool`, copy backend — unmodified (read-only mounts).
- Instrumented (read-only wrappers, JSONL only): `bind_connector_metadata`,
  `get_finished`, `handle_preemptions`, `_flush_and_sync_all`,
  `launch_copy`, `copy_blocks` leaf, `_prepare_eager_store_specs`,
  `_process_store_completion`, `BlockPool.touch/free_blocks/get_new_blocks`.
- Timing amplification (INSTRUMENTED): `R57_DELAY_S` sleep inside the copy leaf.
- Constructed control only (INSTRUMENTED-CONSTRUCTED): `R57_DRAIN_BEFORE_FLUSH=1`.

## 6. A mock limitation relevant to L3 content
The mock's KV-write op `npu_reshape_and_cache_bnsd` is a stubbed no-op
("写 KV cache（不写回 → 上层读旧值）"). Consequently all mock KV blocks hold a
constant value; every store block digest in the runs is the same (`5346a2d0`).
So a content-level `src_changed` / `dst_mismatch` test cannot discriminate a
"reused-and-rewritten" block in this mock. The copy itself does move bytes
(section 4, `dst_digest == src_digest`), but it copies constant data. The L3
question therefore has to be answered at the *address* level: was a store-source
GPU block handed out by `get_new_blocks` (or freed to ref_cnt 0) while its own
D2H copy was still in flight? That is adjudicated in C48-003.md section 4.
