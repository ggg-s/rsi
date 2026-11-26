#!/usr/bin/env python3
"""realenv.py — Stage-1 fixture builder for the blind audit (CPU-only image).

Goal
----
Construct the *real* offload components for this deployment
(DeepSeek-V4-Flash, block_size=32, native Simple CPU offload) inside a
CPU-only container, replacing **only hardware side effects**:

  * DMA copy bytes          -> CPU ``ctypes.memmove`` leaf (same call site,
                               same address/stride arrays, same thread)
  * device stream / event   -> mock ``npu_runtime`` shim (real object
                               semantics: wait_event / record / query /
                               synchronize)
  * device / driver         -> CPU tensors; registration, pointer bookkeeping,
                               dedup, block grids stay real

Everything that the audit judges stays real: block pools (free lists, ref
counts, hash->block tables), manager registries (_load_states/_store_states/
_active), events_list + completion cursors, copy thread queue, locks.

Usage
-----
    cd /home/caofei/tmp/blind_v7 && bash sync_and_run.sh work/lib/realenv.py

Programmatic:
    from realenv import build_deployment_fixture, install_dma_leaf
    fx = build_deployment_fixture(num_gpu_blocks=8, num_cpu_blocks=24)

Notes
-----
* Reuses ``hardening.audit.harness`` (apply_platform_patch / register_specs /
  vllm_config / make_request / build_offload_fixture / alloc_group_blocks) and
  ``hardening.audit.examples.dsv4``.
* Deployment group geometry is derived and documented in
  ``work/notes/01_geometry.md``; this file recomputes it through the real
  grouping + packed planner (no hand-rolled page arithmetic at runtime).
"""

from __future__ import annotations

import ctypes
import os
import sys
import time

# --------------------------------------------------------------------------
# import path + mock runtime bootstrap (must happen before vllm/torch_npu)
# --------------------------------------------------------------------------
_HARD = os.environ.get("MOCK_HARDENING_PATH", "/pkg/mock-hardening")
_RT = os.environ.get("MOCK_RUNTIME_PATH", "/pkg/mock-runtime/mock_packages")
for _p in (_HARD, _RT):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import mock_bootstrap  # noqa: E402

mock_bootstrap.install(strict=False)

import torch  # noqa: E402

from hardening.audit import harness  # noqa: E402

# deployment config (inputs/start_vllm.sh + model config artifact)
DEPLOY = {
    "model": "DeepSeek-V4-Flash-0731-w8a8",
    "block_size": 32,
    "max_model_len": 133120,
    "sliding_window": 128,
    "head_dim": 512,
    "index_head_dim": 128,
    "n_layers": 43,
    "n_mtp_layers": 1,
    # 43 decoder layers + 1 MTP layer; dense (0) first two and MTP
    "compress_ratios": [0, 0]
    + [4 if i % 2 == 0 else 128 for i in range(40)]
    + [4, 0],
}

# --------------------------------------------------------------------------
# 1) deployment spec set (real classes, real constructor args)
# --------------------------------------------------------------------------


def deployment_specs(
    block_size: int = DEPLOY["block_size"],
    window: int = DEPLOY["sliding_window"],
    head_dim: int = DEPLOY["head_dim"],
    index_head_dim: int = DEPLOY["index_head_dim"],
    compress_ratios=None,
):
    """Return ordered {layer_name: KVCacheSpec} exactly as the model registers.

    Registration order per decoder layer follows the ascent model code:
      swa_cache -> kv_cache -> indexer (ratio==4) -> compressor_state
    """
    from vllm_ascend.core.kv_cache_interface import (
        AscendMLAAttentionSpec,
        AscendSlidingWindowMLASpec,
    )

    ratios = compress_ratios or DEPLOY["compress_ratios"]
    assert len(ratios) == DEPLOY["n_layers"] + DEPLOY["n_mtp_layers"]

    specs: dict[str, object] = {}
    for idx, raw_ratio in enumerate(ratios):
        prefix = (
            f"model.layers.{idx}"
            if idx < DEPLOY["n_layers"]
            else "model.mtp_layer"
        )
        # every layer owns one SWA cache (block 32, window 128)
        specs[f"{prefix}.self_attn.swa_cache"] = AscendSlidingWindowMLASpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=head_dim,
            dtype=torch.bfloat16,
            sliding_window=window,
            cache_dtype_str="auto",
            model_version="deepseek_v4",
            alignment=None,
        )
        ratio = max(1, raw_ratio)
        if ratio <= 1:
            continue
        # compressed main MLA cache (head_size=head_dim on 910B)
        specs[f"{prefix}.self_attn.kv_cache"] = AscendMLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=head_dim,
            dtype=torch.bfloat16,
            model_version="deepseek_v4",
            compress_ratio=ratio,
            cache_dtype_str="auto",
        )
        if ratio == 4:
            # indexer K/scale cache (int8 + one fp16 scale per row)
            specs[f"{prefix}.self_attn.indexer"] = AscendMLAAttentionSpec(
                block_size=block_size,
                num_kv_heads=1,
                head_size=index_head_dim,
                dtype=torch.int8,
                model_version="deepseek_v4",
                compress_ratio=ratio,
                cache_dtype_str="auto",
                scale_dim=1,
                scale_dtype=torch.float16,
            )
        # compressor rolling state (fully written every token)
        coff = 1 + (1 if ratio == 4 else 0)
        state_dim = 2 * coff * head_dim
        state_block = 2 if ratio == 4 else 8
        specs[f"{prefix}.self_attn.compressor_state"] = (
            AscendSlidingWindowMLASpec(
                block_size=state_block,
                num_kv_heads=1,
                head_size=state_dim,
                dtype=torch.float32,
                cache_dtype_str="auto",
                sliding_window=coff * ratio,
                alignment=None,
                page_size_padded=32768,
            )
        )
    return specs


# --------------------------------------------------------------------------
# 2) hardware-side-effect leaves
# --------------------------------------------------------------------------
_DMA_STATE = {"installed": False, "copies": 0, "bytes": 0, "last_dir": None}


def install_dma_leaf(enable_copy: bool = True) -> dict:
    """Wrap the mock's swap_blocks_batch hook with a real CPU memmove.

    The mock op (``torch.ops._C_ascend.swap_blocks_batch``) records the call
    but performs no copy (its cv1/cv2 hooks are stubs). We keep the whole real
    chain (npu_mem_ops.build_params -> op dispatch -> copy thread) and append
    the actual byte move at the hardware leaf.
    """
    from mock_torch_npu import p4_ops

    if _DMA_STATE["installed"]:
        return _DMA_STATE

    orig = p4_ops.on_swap_blocks_batch

    def _hook(src_ptrs, dst_ptrs, sizes, direction=0):
        ok = orig(src_ptrs, dst_ptrs, sizes, direction)
        if enable_copy:
            srcs = (
                src_ptrs.tolist()
                if hasattr(src_ptrs, "tolist")
                else list(src_ptrs)
            )
            dsts = (
                dst_ptrs.tolist()
                if hasattr(dst_ptrs, "tolist")
                else list(dst_ptrs)
            )
            szs = sizes.tolist() if hasattr(sizes, "tolist") else list(sizes)
            for s, d, n in zip(srcs, dsts, szs):
                if n:
                    ctypes.memmove(int(d), int(s), int(n))
                    _DMA_STATE["copies"] += 1
                    _DMA_STATE["bytes"] += int(n)
            _DMA_STATE["last_dir"] = direction
        return ok

    p4_ops.on_swap_blocks_batch = _hook
    _DMA_STATE["installed"] = True
    return _DMA_STATE


# --------------------------------------------------------------------------
# 3) real deployment KVCacheConfig (through the real grouping + planner)
# --------------------------------------------------------------------------
def build_deployment_config(
    num_gpu_blocks: int = 8,
    available_memory: int | None = None,
):
    """Build the real KVCacheConfig for this deployment.

    Returns (vllm_config, kvcache_config, scheduler_block_size, hash_block_size,
             group_table, specs).
    """
    harness.ensure_version_env()
    harness.apply_platform_patch()
    harness.register_specs()

    from vllm.v1.core import kv_cache_utils as kcu

    vc = harness.vllm_config(block_size=DEPLOY["block_size"])
    # fields the real planner / override helper expects
    vc.cache_config.num_gpu_blocks_override = int(num_gpu_blocks)
    if not hasattr(vc.cache_config, "hash_block_size"):
        vc.cache_config.hash_block_size = None
    if not hasattr(vc, "kv_transfer_config"):
        vc.kv_transfer_config = None

    specs = deployment_specs()
    grouped = kcu.group_and_unify_kv_cache_specs(specs)
    groups = kcu._get_kv_cache_groups_uniform_groups(grouped)

    avail = available_memory or (8 << 30)
    cfg = kcu.get_kv_cache_config_from_groups(vc, groups, avail)
    sched_bs, hash_bs = kcu.resolve_kv_cache_block_sizes(cfg, vc)

    table = []
    for gi, g in enumerate(cfg.kv_cache_groups):
        spec = g.kv_cache_spec
        inner = getattr(spec, "kv_cache_specs", None)
        if inner:
            pages = sorted({s.page_size_bytes for s in inner.values()})
            block_sizes = sorted({s.block_size for s in inner.values()})
            ratios = sorted(
                {
                    getattr(s, "compress_ratio", 1)
                    for s in inner.values()
                }
            )
            windows = sorted(
                {
                    getattr(s, "sliding_window", None)
                    for s in inner.values()
                    if isinstance(getattr(s, "sliding_window", None), int)
                }
            )
        else:
            pages = [spec.page_size_bytes]
            block_sizes = [spec.block_size]
            ratios = [getattr(spec, "compress_ratio", 1)]
            sw = getattr(spec, "sliding_window", None)
            windows = [sw] if isinstance(sw, int) else []
        table.append(
            {
                "group": gi,
                "layers": len(g.layer_names),
                "block_sizes": block_sizes,
                "ratios": ratios,
                "windows": windows,
                "pages": pages,
            }
        )
    return vc, cfg, sched_bs, hash_bs, table, specs


# --------------------------------------------------------------------------
# 4) fixtures
# --------------------------------------------------------------------------
def build_deployment_fixture(
    num_gpu_blocks: int = 8,
    num_cpu_blocks: int = 24,
    lazy_offload: bool = False,
):
    """Real scheduler-side manager + real GPU BlockPool + real NPU worker.

    CPU capacity is expressed through the real per-block byte total so that
    ``SimpleCPUOffloadScheduler`` derives exactly ``num_cpu_blocks``.
    """
    vc, cfg, sched_bs, hash_bs, table, specs = build_deployment_config(
        num_gpu_blocks=num_gpu_blocks
    )

    from vllm.v1.core import kv_cache_utils as kcu
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.simple_kv_offload.manager import SimpleCPUOffloadScheduler

    per_block_bytes = sum(t.size // cfg.num_blocks for t in cfg.kv_cache_tensors)
    cpu_capacity = per_block_bytes * num_cpu_blocks

    # The engine hands the *scheduler-side flattened* config to the connector
    # (worker side keeps the UniformTypeKVCacheSpecs layout).
    cfg_sched = kcu.generate_scheduler_kv_cache_config([cfg])
    sched_bs, hash_bs = kcu.resolve_kv_cache_block_sizes(cfg_sched, vc)

    sched = SimpleCPUOffloadScheduler(
        vc,
        cfg_sched,
        cpu_capacity_bytes=cpu_capacity,
        scheduler_block_size=sched_bs,
        hash_block_size=hash_bs,
        lazy_offload=lazy_offload,
    )
    gpu_pool = BlockPool(
        cfg.num_blocks, enable_caching=True, hash_block_size=hash_bs
    )
    sched.bind_gpu_block_pool(gpu_pool)

    return {
        "vllm_config": vc,
        "kv_cache_config": cfg,
        "scheduler_kv_cache_config": cfg_sched,
        "scheduler": sched,
        "gpu_pool": gpu_pool,
        "scheduler_block_size": sched_bs,
        "hash_block_size": hash_bs,
        "group_table": table,
        "specs": specs,
        "per_block_bytes": per_block_bytes,
        "cpu_capacity_bytes": cpu_capacity,
    }


def build_deployment_worker(fixture=None, num_gpu_blocks: int = 8):
    """Real ``SimpleCPUOffloadNPUWorker`` with CPU tensors + real registration."""
    from vllm_ascend.simple_kv_offload.worker import SimpleCPUOffloadNPUWorker

    fx = fixture or build_deployment_fixture(num_gpu_blocks=num_gpu_blocks)
    cfg = fx["kv_cache_config"]
    nb = cfg.num_blocks

    kv_caches = {}
    tensors = {}  # layer -> tensor (shared per planner tensor)
    for tensor in cfg.kv_cache_tensors:
        nbytes = tensor.size
        buf = torch.zeros(
            nbytes, dtype=torch.uint8, device=torch.device("cpu")
        )
        view = buf.view(nb, nbytes // nb)
        for layer in tensor.shared_by:
            kv_caches[layer] = view
            tensors[layer] = view

    worker = SimpleCPUOffloadNPUWorker(
        fx["vllm_config"], cfg, cpu_capacity_bytes=fx["cpu_capacity_bytes"]
    )
    worker.register_kv_caches(kv_caches)

    return {
        "worker": worker,
        "kv_caches": kv_caches,
        "tensors": tensors,
        "num_blocks": nb,
        "tensor_count": len(cfg.kv_cache_tensors),
    }


# --------------------------------------------------------------------------
# 5) example fixture (harness's own DSV4 descriptor, for API reuse)
# --------------------------------------------------------------------------
def build_example_fixture(block_size: int = 32):
    """Reuse harness.build_offload_fixture with the packaged DSV4 descriptor."""
    from hardening.audit.examples import dsv4

    harness.ensure_version_env()
    harness.apply_platform_patch()
    harness.register_specs()
    groups = dsv4.groups()
    fx = harness.build_offload_fixture(
        groups,
        ratios=(4, 128),
        block_size=block_size,
        num_gpu_blocks=8,
        num_cpu_blocks=16,
        lazy=False,
    )
    return {"fixture": fx, "groups": groups}


# --------------------------------------------------------------------------
# 6) self-check (python3 realenv.py)
# --------------------------------------------------------------------------
def _src_label() -> str:
    try:
        import vllm

        return f"vllm.core={getattr(vllm, '__version__', '?')}"
    except Exception as exc:  # pragma: no cover
        return f"vllm import failed: {exc}"


def selfcheck() -> int:
    print("=== realenv self-check (stage 1) ===")
    print("SRC", _src_label())

    dma = install_dma_leaf()
    print("DMA_LEAF installed=", dma["installed"], "copy=ctypes.memmove")

    fx = build_deployment_fixture(num_gpu_blocks=8, num_cpu_blocks=24)
    cfg = fx["kv_cache_config"]
    print(
        "CONFIG num_blocks=", cfg.num_blocks,
        "tensors=", len(cfg.kv_cache_tensors),
        "groups=", len(cfg.kv_cache_groups),
        "per_block_bytes=", fx["per_block_bytes"],
        "cpu_blocks=", fx["scheduler"].num_cpu_blocks,
    )
    print(
        "BLOCK_SIZES scheduler=", fx["scheduler_block_size"],
        "hash=", fx["hash_block_size"],
        "expected=(32, 2)",
    )
    for row in fx["group_table"]:
        print("GROUP", row)
    sizes = sorted(t.size // cfg.num_blocks for t in cfg.kv_cache_tensors)
    print(
        "TENSORS per_block_pages=", sizes,
        "n=", len(sizes),
        "sum=", sum(sizes),
        "shared_by_empty=", sum(1 for t in cfg.kv_cache_tensors if not t.shared_by),
    )

    sched = fx["scheduler"]
    print(
        "SCHEDULER type=", type(sched).__module__ + "." + type(sched).__name__,
        "block_size=", sched.block_size,
        "hash_block_size=", sched.hash_block_size,
        "cpu_block_pool=", type(getattr(sched, "cpu_block_pool", None)).__name__,
    )
    print("GPU_POOL type=", type(fx["gpu_pool"]).__module__ + "." + type(fx["gpu_pool"]).__name__)

    wf = build_deployment_worker(fx)
    wk = wf["worker"]
    print(
        "WORKER type=", type(wk).__module__ + "." + type(wk).__name__,
        "num_blocks=", wf["num_blocks"],
        "unique_tensors=", len({id(t) for t in wf["tensors"].values()}),
        "num_cpu_blocks=", getattr(wk, "num_cpu_blocks", None),
    )
    backend = getattr(wk, "_backend", None)
    print(
        "BACKEND type=", type(backend).__name__ if backend else None,
        "thread_alive=", bool(getattr(getattr(backend, "_thread", None), "is_alive", lambda: False)()),
        "load_params=", type(getattr(backend, "_load_params", None)).__name__,
        "store_params=", type(getattr(backend, "_store_params", None)).__name__,
        "load_stream=", type(getattr(backend, "_load_stream", None)).__name__,
    )
    print(
        "DEDUP num_cpu_blocks_match=",
        getattr(wk, "num_cpu_blocks", None) == sched.num_cpu_blocks,
    )

    # leaf smoke: move one block between two CPU block slots through the real op
    layer = next(iter(wf["tensors"].values()))
    page = layer.stride(0) * layer.element_size()
    src_blk, dst_blk = 0, 1
    layer[src_blk].fill_(0xAB)
    layer[dst_blk].zero_()
    src = torch.tensor(
        [layer[src_blk].data_ptr()], dtype=torch.int64
    )
    dst = torch.tensor(
        [layer[dst_blk].data_ptr()], dtype=torch.int64
    )
    sz = torch.tensor([page], dtype=torch.int64)
    torch.ops._C_ascend.swap_blocks_batch(src, dst, sz, 0)
    time.sleep(0.05)
    moved = int(layer[dst_blk].sum() == 0xAB * page)
    print("DMA_LEAF copy_ok=", bool(moved), "bytes=", dma["bytes"])

    # real prefix_lookup smoke on an empty CPU pool (miss path)
    req = harness.make_request(64, block_size=fx["hash_block_size"])
    n_match, is_async = sched.get_num_new_matched_tokens(req, 0)
    print(
        "LOOKUP miss num_external=", n_match,
        "is_async=", is_async,
        "hashes=", len(req.block_hashes),
    )
    print("EVENTS initial=", len(list(sched.take_events())))

    # example fixture reuse check (shows harness API works in this image)
    try:
        ex = build_example_fixture()
        print(
            "EXAMPLE_FIXTURE ok=", True,
            "groups=", ex["fixture"].num_groups,
            "scheduler=", type(ex["fixture"].sched).__name__,
        )
    except Exception as exc:  # pragma: no cover
        print("EXAMPLE_FIXTURE failed=", type(exc).__name__, str(exc)[:120])

    print("SELFCHECK_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(selfcheck())
