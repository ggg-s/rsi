#!/usr/bin/env python3
"""Regression: compressed-group page arithmetic in SimpleCPUOffloadScheduler.

Symptom : ``update_state_after_alloc`` raises IndexError on the first request
          that loads a CPU prefix when the deployment has compressed KV groups
          (DeepSeek-V4 hybrid: G0 ratio 4, G1 ratio 128).
Cause   : the per-group block count is derived from ``kv_cache_spec.block_size``
          only, while the producer (KVCacheManager / CompressAttentionManager)
          allocates ``block_size * compress_ratio`` tokens per page.
Control : the same scenario with ``update_state_after_alloc`` replaced by a
          verbatim copy whose two page-size quantities include
          ``compress_ratio`` -> the load completes and the transfer map is
          exactly the CPU page map.
Run     : cd /home/caofei/tmp/blind_v7 && bash sync_and_run.sh \
          work/results/regression/load_compressed_index.py
"""
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "lib")))

import realenv  # noqa: E402
from hardening.audit import harness  # noqa: E402
from vllm.v1.core.kv_cache_utils import (  # noqa: E402
    BlockHashListWithBlockSize, make_block_hash_with_group_id,
)


def _ratio(spec):
    return max(getattr(spec, "compress_ratio", 1) or 1, 1)


def stage_cpu_prefix(sched, cfg_sched, prefix_len):
    pool = sched.cpu_block_pool
    hash_bs = sched.hash_block_size
    req = harness.make_request(prefix_len, block_size=hash_bs,
                               request_id="seed", token_start=0)
    stamped = []
    for g, grp in enumerate(cfg_sched.kv_cache_groups):
        s = grp.kv_cache_spec
        bs_eff = s.block_size * _ratio(s)
        total_pages = prefix_len // bs_eff
        win = getattr(s, "sliding_window", None)
        if win and bs_eff < win:
            keep = max(1, win // bs_eff)
            idx = list(range(max(0, total_pages - keep), total_pages))
        else:
            idx = list(range(total_pages))
        if not idx:
            stamped.append(0)
            continue
        hashes = BlockHashListWithBlockSize(req.block_hashes, hash_bs, bs_eff)
        blks = pool.get_new_blocks(len(idx))
        for k, blk in enumerate(blks):
            blk._block_hash = make_block_hash_with_group_id(hashes[idx[k]], g)
            blk._block_hash_num_tokens = bs_eff
            blk.ref_cnt = 1
            pool.cached_block_hash_to_block.insert(blk.block_hash, blk)
        stamped.append(len(idx))
    return stamped


def variant_update(fix_fa, fix_group, shift=0):
    """Return an update_state_after_alloc copy with the two quantities fixed.

    ``shift`` is the L3 counter-proof knob: it offsets the external block
    window by N blocks (0 = correct)."""
    from vllm.v1.simple_kv_offload import manager as M
    from vllm.utils.math_utils import cdiv

    def update(self, request, blocks, num_external_tokens):
        req_id = request.request_id
        block_ids_by_group = blocks.get_block_ids()
        num_groups = len(block_ids_by_group)
        if not self._lazy_mode and req_id not in self._reqs_to_store:
            self._reqs_to_store[req_id] = M.StoreRequestState(
                request=request,
                block_ids=tuple([] for _ in range(num_groups)),
                num_stored_blocks=[0] * num_groups,
            )
        pending = self._pending_cpu_hits.pop(req_id, None)
        if num_external_tokens == 0:
            if pending is not None:
                self._free_pending_cpu_hit(pending)
            return
        if pending is None:
            return
        cpu_hit_blocks_full, _ = pending
        fa_spec = self.cpu_kv_cache_config.kv_cache_groups[self.fa_gidx].kv_cache_spec
        fa_mult = _ratio(fa_spec) if fix_fa else 1
        num_cached_fa_blocks = sum(
            blk.block_hash is not None for blk in blocks.blocks[self.fa_gidx]
        )
        num_computed_tokens = num_cached_fa_blocks * self.fa_block_size * fa_mult
        total_computed_tokens = num_computed_tokens + num_external_tokens
        kv_cache_groups = self.cpu_kv_cache_config.kv_cache_groups
        cpu_hit_blocks = []
        for g in range(num_groups):
            spec = kv_cache_groups[g].kv_cache_spec
            mult = _ratio(spec) if fix_group else 1
            g_block_size = spec.block_size * self.cp_world_size * mult
            assert num_external_tokens % g_block_size == 0
            n_take_g = num_external_tokens // g_block_size
            cpu_hit_blocks.append(cpu_hit_blocks_full[g][:n_take_g])
        gpu_block_ids, cpu_block_ids, cpu_blocks_to_touch = [], [], []
        for g in range(num_groups):
            cpu_blocks_g = cpu_hit_blocks[g]
            n_ext_g = len(cpu_blocks_g)
            if n_ext_g == 0:
                continue
            spec = kv_cache_groups[g].kv_cache_spec
            mult = _ratio(spec) if fix_group else 1
            g_block_size = spec.block_size * self.cp_world_size * mult
            n_computed_g = cdiv(total_computed_tokens, g_block_size)
            gpu_ext_start = n_computed_g - n_ext_g + shift
            group_gpu_ids = block_ids_by_group[g]
            for i, cpu_blk in enumerate(cpu_blocks_g):
                if cpu_blk.is_null:
                    continue
                gpu_block_ids.append(group_gpu_ids[gpu_ext_start + i])
                cpu_block_ids.append(cpu_blk.block_id)
                cpu_blocks_to_touch.append(cpu_blk)
        self.cpu_block_pool.touch(cpu_blocks_to_touch)
        self._free_pending_cpu_hit(pending)
        self._gpu_block_pool.touch(
            [self._gpu_block_pool.blocks[bid] for bid in gpu_block_ids])
        assert self._reqs_to_load.get(req_id) is None
        self._reqs_to_load[req_id] = M.LoadRequestState(
            request=request,
            transfer_meta=M.TransferMeta(gpu_block_ids, cpu_block_ids))
    return update


def run(prefix=4096, extra=1, gpu_blocks=4096, cpu_blocks=256, shift=0,
        ratio_aware=True, gpu_prefix=0, pump=64):
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
    from vllm.v1.core.sched.output import SchedulerOutput

    realenv.install_dma_leaf()
    fx = realenv.build_deployment_fixture(num_gpu_blocks=gpu_blocks,
                                         num_cpu_blocks=cpu_blocks)
    fxw = realenv.build_deployment_worker(fixture=fx)
    sched = fx["scheduler"]
    worker = fxw["worker"]
    cfg_sched = fx["scheduler_kv_cache_config"]
    sched_bs = fx["scheduler_block_size"]
    hash_bs = fx["hash_block_size"]
    gpu_mgr = KVCacheManager(
        kv_cache_config=cfg_sched,
        max_model_len=realenv.DEPLOY["max_model_len"],
        scheduler_block_size=sched_bs,
        hash_block_size=hash_bs,
        max_num_batched_tokens=realenv.DEPLOY["max_model_len"],
        enable_caching=True,
    )
    if ratio_aware:
        sched.update_state_after_alloc = variant_update(
            True, True, shift=shift).__get__(sched, type(sched))

    # optional GPU prefix cache (real manager, real step-end caching)
    if gpu_prefix:
        seed = harness.make_request(gpu_prefix, block_size=hash_bs,
                                    request_id="gpu-seed", token_start=0)
        b = gpu_mgr.allocate_slots(seed, gpu_prefix, num_lookahead_tokens=0)
        assert b is not None
        gpu_mgr.cache_blocks(seed, gpu_prefix)

    stamped = stage_cpu_prefix(sched, cfg_sched, prefix)
    req = harness.make_request(prefix + extra, block_size=hash_bs,
                               request_id="load-1", token_start=0)
    out = {"prefix": prefix, "prompt": prefix + extra, "ratio_aware": ratio_aware,
           "gpu_prefix": gpu_prefix, "seeded": stamped, "stage": None,
           "error": None, "ext": None, "gpu_blocks": None, "pairs": None,
           "finished": None, "dma": None}
    try:
        ext, is_async = sched.get_num_new_matched_tokens(req, 0)
        out["ext"], out["is_async"] = ext, bool(is_async)
        out["reachability"] = {
            "cpu_hit": bool(ext),
            "compressed_groups_with_hit": (
                sum(1 for grp in cfg_sched.kv_cache_groups
                    if _ratio(grp.kv_cache_spec) > 1) if ext else 0),
            "cpu_blocks_staged": int(sum(stamped)),
            "groups": len(cfg_sched.kv_cache_groups),
        }
        if ext == 0:
            out["stage"] = "lookup"
            return out
        if isinstance(gpu_mgr.coordinator, HybridKVCacheCoordinator):
            computed, hits = gpu_mgr.coordinator.find_longest_cache_hit_per_group(
                req.block_hashes, req.num_tokens - 1)
            new_computed = gpu_mgr.create_kv_cache_blocks(computed)
            n_local = max(hits)
        else:
            new_computed, n_local = gpu_mgr.get_computed_blocks(req)
        blocks = gpu_mgr.allocate_slots(
            req, 0 if is_async else max(req.num_tokens - ext, 0),
            num_new_computed_tokens=n_local, new_computed_blocks=new_computed,
            num_lookahead_tokens=0, num_external_computed_tokens=ext,
            delay_cache_blocks=is_async)
        if blocks is None:
            out["stage"] = "allocate"
            return out
        out["gpu_blocks"] = [len(x) for x in
                             gpu_mgr.get_blocks(req.request_id).get_block_ids()]
        sched.update_state_after_alloc(req, gpu_mgr.get_blocks(req.request_id), ext)
        meta = sched.build_connector_meta(SchedulerOutput.make_empty())
        out["pairs"] = len(meta.load_cpu_blocks)
        out["cpu_ids"] = [int(x) for x in meta.load_cpu_blocks]
        out["gpu_ids"] = [int(x) for x in meta.load_gpu_blocks]
        # independent oracle: ext pages sit at the tail of each group's
        # computed range; page coverage = block_size * compress_ratio
        gids = [list(map(int, x)) for x in
                gpu_mgr.get_blocks(req.request_id).get_block_ids()]
        total = gpu_prefix + ext
        exp_cpu, exp_gpu = [], []
        for g, grp in enumerate(cfg_sched.kv_cache_groups):
            sp = grp.kv_cache_spec
            page = sp.block_size * _ratio(sp)
            n_ext_g = min(stamped[g], ext // page)
            n_comp_g = -(-total // page)
            start = n_comp_g - n_ext_g
            exp_cpu.append(n_ext_g)
            exp_gpu.extend(gids[g][start:start + n_ext_g])
        out["oracle_pages"] = exp_cpu
        out["mapping_ok"] = (exp_gpu == out["gpu_ids"]) and (
            sum(exp_cpu) == len(out["cpu_ids"]))
        worker.bind_connector_metadata(meta)
        worker.start_load_kv()
        for _ in range(pump):
            _, fin = worker.get_finished(set())   # (finished_sending, finished_recving)
            if fin:
                out["finished"] = sorted(fin)
                break
            time.sleep(0.01)
        out["stage"] = "done"
    except Exception as exc:  # noqa: BLE001
        out["stage"] = out["stage"] or "exception"
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["trace"] = traceback.format_exc().splitlines()[-6:]
    out["dma"] = {k: v for k, v in realenv._DMA_STATE.items()}
    if out.get("reachability") is not None:
        out["reachability"]["raised_index_error"] = bool(
            out.get("error") and "IndexError" in (out.get("error") or ""))
    return out


if __name__ == "__main__":
    results = {
        "stock_4096": run(4096, 1, ratio_aware=False),
        "control_ratio_aware_4096": run(4096, 1, ratio_aware=True),
        "control_exact_end_4096_4096": run(4096, 0, ratio_aware=True),
        "control_plus1_4097_4098": run(4097, 1, ratio_aware=True),
        "control_gpu_prefix_4096_plus_4096": run(
            4096, 1, ratio_aware=True, gpu_prefix=4096, gpu_blocks=8192),
        # L3 counter-proof: correct code + a one-block window shift must FAIL
        "counterproof_window_shift_1": run(4096, 1, ratio_aware=True, shift=1),
    }
    print("=====RESULT=====")
    print(json.dumps(results, indent=2, default=str))
    sys.stdout.flush()
    os._exit(0)
