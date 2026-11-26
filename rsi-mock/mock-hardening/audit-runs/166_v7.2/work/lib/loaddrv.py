"""Stage-2 load-path driver.

Drives the real closed loop with the real components:

    SimpleCPUOffloadScheduler.get_num_new_matched_tokens      (prefix_lookup)
      -> BlockPool scan/stamp (fixture side, real BlockPool)  (scan_and_stage)
      -> KVCacheManager.allocate_slots                        (allocate)
      -> SimpleCPUOffloadScheduler.update_state_after_alloc
      -> build_connector_meta / bind / start_load_kv          (load_submit)
      -> backend copy thread + FakeEvent                      (leaf = memmove)
      -> get_finished -> update_connector_output              (load_complete)

Only the hardware effect (the DMA itself) is a leaf: ``realenv.install_dma_leaf``
replaces ``torch.ops._C_ascend.swap_blocks_batch`` with a per-block memmove.
Every queue / registry / event / lock / cursor that is under audit runs for
real (BlockPool, free_block_queue, ref counts, copy queue+thread, event list,
_load_event_to_reqs, _pending_load_event_indices, _load_hwm).
"""
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(
    HERE, "..", "results", "regression")))

import realenv  # noqa: E402
import load_compressed_index as R  # noqa: E402
from hardening.audit import harness  # noqa: E402
from vllm.v1.core.kv_cache_manager import KVCacheManager  # noqa: E402
from vllm.v1.core.sched.output import SchedulerOutput  # noqa: E402
from vllm.distributed.kv_transfer.kv_connector.v1.base import (  # noqa: E402
    KVConnectorOutput,
)


def ratio(spec):
    return max(getattr(spec, "compress_ratio", 1) or 1, 1)


def fresh(ratio_aware=True, num_gpu=4096, num_cpu=256, worker=True):
    """Build a real deployment fixture (+worker) and a real GPU KVCacheManager."""
    realenv.install_dma_leaf()
    fx = realenv.build_deployment_fixture(num_gpu_blocks=num_gpu,
                                          num_cpu_blocks=num_cpu)
    fxw = realenv.build_deployment_worker(fixture=fx) if worker else None
    sched = fx["scheduler"]
    cfg = fx["scheduler_kv_cache_config"]
    gpu_mgr = KVCacheManager(
        kv_cache_config=cfg,
        max_model_len=realenv.DEPLOY["max_model_len"],
        scheduler_block_size=fx["scheduler_block_size"],
        hash_block_size=fx["hash_block_size"],
        max_num_batched_tokens=realenv.DEPLOY["max_model_len"],
        enable_caching=True,
    )
    if ratio_aware:
        sched.update_state_after_alloc = R.variant_update(True, True).__get__(
            sched, type(sched))
    return {
        "fx": fx,
        "fxw": fxw,
        "sched": sched,
        "worker": (fxw or {}).get("worker"),
        "cfg": cfg,
        "gpu_mgr": gpu_mgr,
        "page": [g.kv_cache_spec.block_size * ratio(g.kv_cache_spec)
                 for g in cfg.kv_cache_groups],
        "bsize": [g.kv_cache_spec.block_size for g in cfg.kv_cache_groups],
    }


def stage(ctx, prefix):
    """Same hash stamping as the stage-1 fixture, but a cached block keeps
    ref_cnt == 0 (a resident, un-referenced cached block).  stage-1's helper
    left ref_cnt == 1, which inflates post-cleanup ref counts."""
    sched, cfg = ctx["sched"], ctx["cfg"]
    pool = sched.cpu_block_pool
    hash_bs = sched.hash_block_size
    from vllm.v1.core.kv_cache_utils import (
        BlockHashListWithBlockSize, make_block_hash_with_group_id)
    req = harness.make_request(prefix, block_size=hash_bs,
                              request_id="seed", token_start=0)
    stamped = []
    for g, grp in enumerate(cfg.kv_cache_groups):
        s = grp.kv_cache_spec
        bs_eff = s.block_size * ratio(s)
        total_pages = prefix // bs_eff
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
            pool.cached_block_hash_to_block.insert(blk.block_hash, blk)
        # a resident cached block is un-referenced: drop the allocation ref
        pool.free_blocks(blks)
        stamped.append(len(idx))
    return stamped


def allocate(ctx, L, prefix, gpu_prefix=0, req_id="load-1", seed_gpu_only=False):
    """prefix_lookup + scan_and_stage (+ optional GPU prefix) + allocate."""
    sched, gpu_mgr = ctx["sched"], ctx["gpu_mgr"]
    hb = ctx["fx"]["hash_block_size"]
    if gpu_prefix:
        seed = harness.make_request(gpu_prefix, block_size=hb,
                                    request_id="gpu-seed", token_start=0)
        b = gpu_mgr.allocate_slots(seed, gpu_prefix, num_lookahead_tokens=0)
        assert b is not None
        gpu_mgr.cache_blocks(seed, gpu_prefix)
    stamped = stage(ctx, prefix) if prefix else [0] * len(ctx["cfg"].kv_cache_groups)
    req = harness.make_request(L, block_size=hb, request_id=req_id, token_start=0)
    ext, is_async = sched.get_num_new_matched_tokens(req, 0)
    out = {"req": req, "ext": ext, "is_async": bool(is_async), "stamped": stamped,
           "stage": "lookup"}
    if ext == 0:
        return out
    out["stage"] = "allocate"
    computed, hits = gpu_mgr.coordinator.find_longest_cache_hit_per_group(
        req.block_hashes, req.num_tokens - 1)
    new_computed = gpu_mgr.create_kv_cache_blocks(computed)
    n_local = max(hits)
    blocks = gpu_mgr.allocate_slots(
        req, 0 if is_async else max(req.num_tokens - ext, 0),
        num_new_computed_tokens=n_local, new_computed_blocks=new_computed,
        num_lookahead_tokens=0, num_external_computed_tokens=ext,
        delay_cache_blocks=is_async)
    assert blocks is not None, "allocate_slots returned None"
    out["gpu_pages"] = [len(x) for x in
                        gpu_mgr.get_blocks(req_id).get_block_ids()]
    sched.update_state_after_alloc(req, gpu_mgr.get_blocks(req_id), ext)
    out["stage"] = "ready"
    return out


def drive(ctx, req_id="load-1", timeout=120.0, settle=0.002, first_meta=None):
    """Real per-step loop: build meta -> bind -> start_load_kv -> get_finished -> clear.

    Returns (finished_recving, submitted_per_step, elapsed, err).
    """
    sched, worker = ctx["sched"], ctx["worker"]
    steps = []
    fin = None
    t0 = time.time()
    err = None
    try:
        meta = first_meta
        while time.time() - t0 < timeout:
            if meta is None:
                meta = sched.build_connector_meta(SchedulerOutput.make_empty())
            steps.append((int(meta.load_event), len(meta.load_cpu_blocks)))
            worker.bind_connector_metadata(meta)
            worker.start_load_kv()
            _, fs = worker.get_finished(set())
            worker.clear_connector_metadata()
            meta = None
            if fs:
                fin = fs
                break
            time.sleep(settle)
    except Exception as exc:  # noqa: BLE001
        err = "%s: %s" % (type(exc).__name__, exc)
        err_tb = traceback.format_exc().splitlines()[-6:]
        return None, steps, time.time() - t0, err + "\n" + "\n".join(err_tb)
    return fin, steps, time.time() - t0, err


def complete(ctx, fin):
    ctx["sched"].update_connector_output(KVConnectorOutput(finished_recving=fin))


# ---------------------------------------------------------------- byte helpers
def block_bytes(t):
    """Raw bytes of a contiguous tensor block view."""
    import torch
    if t.dtype != torch.uint8:
        t = t.view(torch.uint8)
    return t.numpy().tobytes()


def fill_block(t, value):
    import torch
    if t.dtype != torch.uint8:
        t = t.view(torch.uint8)
    t.numpy()[:] = value


def block_names(ctx):
    return list(ctx["worker"].cpu_kv_caches.keys())


def sample_names(ctx, k=3):
    names = block_names(ctx)
    if k >= len(names):
        return names
    pick = [0, len(names) // 2, len(names) - 1][:k]
    return [names[i] for i in pick]


class BufView:
    """Live byte view of a torch block (``bytes()`` always re-reads)."""

    def __init__(self, t):
        self.t = t

    def __bytes__(self):
        return block_bytes(self.t)

    def __repr__(self):
        return "<BufView>"


def pattern(name, bid):
    return (bid * 131 + (sum(name.encode()) % 251) + 7) & 0xFF


def seed_cpu_content(ctx, cpu_ids, names=None):
    """Write a distinguishable pattern into worker CPU mirror blocks."""
    for name in (names or block_names(ctx)):
        cache = ctx["worker"].cpu_kv_caches[name]
        for bid in cpu_ids:
            fill_block(cache[bid], pattern(name, bid))


def zero_gpu_content(ctx, gpu_ids, names=None):
    for name in (names or block_names(ctx)):
        cache = ctx["worker"].gpu_kv_caches[name]
        for bid in gpu_ids:
            fill_block(cache[bid], 0)


def content_check(ctx, meta, names=None):
    """Every tensor: gpu[gpu_id] must equal cpu[cpu_id] for each pair."""
    mism = []
    pairs = list(zip(meta.load_gpu_blocks, meta.load_cpu_blocks))
    for name in (names or block_names(ctx)):
        gc = ctx["worker"].gpu_kv_caches[name]
        cc = ctx["worker"].cpu_kv_caches[name]
        for gid, cid in pairs:
            if block_bytes(gc[gid]) != block_bytes(cc[cid]):
                mism.append([name, int(gid), int(cid)])
    return pairs, mism


def ownership_marks(ctx, meta, names=None, per_side=4):
    """Marker buffers on owned GPU slots (must change) and third-party slots
    (GPU blocks outside the batch, and CPU blocks) that must stay identical."""
    import torch
    gpu_ids = [int(x) for x in meta.load_gpu_blocks]
    cpu_ids = [int(x) for x in meta.load_cpu_blocks]
    gid_set, cid_set = set(gpu_ids), set(cpu_ids)
    gpu_pool = ctx["sched"]._gpu_block_pool
    free_gpu = [i for i in range(len(gpu_pool.blocks) - 1, -1, -1)
                if i not in gid_set][:per_side]
    free_cpu = [i for i in range(
        ctx["sched"].cpu_kv_cache_config.num_blocks - 1, -1, -1)
        if i not in cid_set][:per_side]
    owned_gpu = gpu_ids[:per_side]
    marks, owned = [], []
    for name in (names or sample_names(ctx, 3)):
        gc = ctx["worker"].gpu_kv_caches[name]
        cc = ctx["worker"].cpu_kv_caches[name]
        for bid in owned_gpu:
            fill_block(gc[bid], 0xC3)
            key = ("owned-gpu", name, bid)
            marks.append((key, BufView(gc[bid])))
            owned.append(key)
        for bid in free_gpu:
            fill_block(gc[bid], 0xE1)
            marks.append((("unowned-gpu", name, bid), BufView(gc[bid])))
        for bid in free_cpu:
            fill_block(cc[bid], 0xD2)
            marks.append((("unowned-cpu", name, bid), BufView(cc[bid])))
        for bid in cpu_ids[:per_side]:
            marks.append((("source-cpu", name, bid), BufView(cc[bid])))
    return marks, owned, free_gpu, free_cpu


def D_block0(ctx, key):
    kind, name, bid = key
    c = (ctx["worker"].gpu_kv_caches if kind == "owned-gpu"
         else ctx["worker"].cpu_kv_caches)[name]
    return int(block_bytes(c[bid])[0])


def run_full(name, L, prefix=4096, gpu_prefix=0, ratio_aware=True,
             num_gpu=4096, num_cpu=256, timeout=180.0, bytes_check=False):
    """Full closed loop; counters always, byte content/ownership on request."""
    rec = {"name": name, "L": L, "prefix": prefix, "gpu_prefix": gpu_prefix,
           "ratio_aware": ratio_aware}
    t0 = time.time()
    try:
        ctx = fresh(ratio_aware=ratio_aware, num_gpu=num_gpu, num_cpu=num_cpu)
        rec["cpu_block_space"] = [int(ctx["sched"].cpu_kv_cache_config.num_blocks),
                                  int(ctx["worker"].num_cpu_blocks)]
        alloc = allocate(ctx, L, prefix, gpu_prefix=gpu_prefix)
        rec.update({k: alloc[k] for k in ("ext", "is_async", "stamped")
                    if k in alloc})
        if alloc["ext"] == 0:
            rec["result"] = "no_hit"
            rec["secs"] = round(time.time() - t0, 3)
            return rec
        rec["gpu_pages"] = alloc["gpu_pages"]
        dma0 = {k: v for k, v in realenv._DMA_STATE.items()
                if isinstance(v, int)}
        # build the first metadata by hand so bytes can be seeded before launch
        sched, worker = ctx["sched"], ctx["worker"]
        meta0 = sched.build_connector_meta(SchedulerOutput.make_empty())
        rec["pairs"] = len(meta0.load_cpu_blocks)
        marks = []
        if bytes_check:
            names = block_names(ctx)
            seed_cpu_content(ctx, [int(x) for x in meta0.load_cpu_blocks], names)
            zero_gpu_content(ctx, [int(x) for x in meta0.load_gpu_blocks], names)
            marks, own_keys, free_gpu, free_cpu = ownership_marks(
                ctx, meta0, sample_names(ctx, 3))
            rec["unowned_sample"] = [free_gpu, free_cpu]
            from hardening.audit.gate import OwnershipWitness
            wit = OwnershipWitness("load_dma_broadcast")
            for (key, buf) in marks:
                wit.watch(key, buf)
        # real per-step loop, starting with meta0
        fin, steps, _el, err = drive(ctx, timeout=timeout, first_meta=meta0)
        rec["submit_steps"] = steps[:3]
        rec["launch_calls"] = sum(1 for (_, n) in steps if n)
        rec["elapsed"] = round(time.time() - t0, 3)
        if err:
            rec["result"] = "drive_error"
            rec["error"] = err
            rec["secs"] = round(time.time() - t0, 3)
            return rec
        rec["finished"] = sorted(fin) if fin else None
        if fin:
            complete(ctx, fin)
            rec["to_load_left"] = list(sched._reqs_to_load)
            rec["event_to_reqs_left"] = {k: list(v) for k, v in
                                         sched._load_event_to_reqs.items()}
            nz = [(i, b.ref_cnt) for i, b in
                  enumerate(sched.cpu_block_pool.blocks) if b.ref_cnt and i]
            rec["cpu_refs_left"] = len(nz)
            rec["cpu_refs_head"] = nz[:6]
            rec["dma_delta"] = {k: realenv._DMA_STATE[k] - dma0.get(k, 0)
                                for k in dma0}
            if bytes_check:
                pairs, mism = content_check(ctx, meta0)
                rec["content_pairs"] = len(pairs)
                rec["content_mismatch"] = len(mism)
                rec["content_mismatch_head"] = mism[:3]
                w = wit
                rec["w_changed"] = len(w.changed())
                rec["w_owned"] = len(own_keys)
                rec["w_owned_changed"] = len([k for k in w.changed()
                                              if k in set(own_keys)])
                rec["w_byte_after"] = [D_block0(ctx, k) for k in own_keys[:3]]
                w.assert_only(owned=own_keys)
                rec["ownership"] = {"watched": len(marks),
                                    "owned": len(own_keys),
                                    "stray_or_untouched": 0}
        rec["result"] = "done" if fin else "timeout"
    except Exception as exc:  # noqa: BLE001
        rec["result"] = "exception"
        rec["error"] = "%s: %s" % (type(exc).__name__, exc)
        rec["trace"] = traceback.format_exc().splitlines()[-6:]
    rec["secs"] = round(time.time() - t0, 3)
    return rec
