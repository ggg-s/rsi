"""D-flush-1: the preempt flush cannot see a launched-but-unregistered store.

Law: before preempted GPU blocks are reused, a store launched earlier must be
either waited on or otherwise made safe.  ``_flush_and_sync_all`` (called by
``handle_preemptions``) only iterates ``_store_events`` -- the backend appends
its completion Event *after* the copy thread finishes ``copy_blocks``.  A store
between ``launch_copy`` (queue.put) and that append is invisible, so the flush
returns while the device DMA is still reading the GPU block, and the block is
reused -> the CPU copy receives the overwritten bytes.

Control: wait until the transfer is registered in the hop's own event table
(``_store_events``) before the flush.  Registration implies the copy finished
(the Event is recorded after copy_blocks), so the flush covers it and the CPU
copy is intact.

The hardware side is a leaf with a controllable N ms delay; every queue, event
table, hwm, lock and ref count is the real component.

run: cd /home/caofei/tmp/blind_v7 && bash sync_and_run.sh work/results/regression/flush_window_gap.py
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "lib")))

import torch  # noqa: E402,F401
import storedrv  # noqa: E402,F401
from storedrv import StoreDriver  # noqa: E402
from vllm.v1.core.kv_cache_utils import (  # noqa: E402
    BlockHash, make_block_hash_with_group_id)

DELAY_MS = float(os.environ.get("DMA_DELAY_MS", "400"))
ORIG = 0xA5
NEW = 0x5A


def _as_list(x):
    return x.tolist() if hasattr(x, "tolist") else list(x)


class DelayedLeaf:
    """Hardware leaf: init the device block, sleep N ms, then memmove."""

    def __init__(self, delay_ms):
        self.delay = delay_ms / 1000.0
        self.started = threading.Event()
        self.done = threading.Event()
        self.src = self.dst = self.n = 0
        self.first = True

    def __call__(self, src_ptrs, dst_ptrs, sizes, direction=0):
        srcs, dsts, szs = _as_list(src_ptrs), _as_list(dst_ptrs), _as_list(sizes)
        for s, d, n in zip(srcs, dsts, szs):
            if not n:
                continue
            if self.first:
                self.src, self.dst, self.n = int(s), int(d), int(n)
                ctypes.memmove(self.src, bytes([ORIG]) * self.n, self.n)
                self.first = False
                self.started.set()
            break
        time.sleep(self.delay)          # device DMA latency
        for s, d, n in zip(srcs, dsts, szs):
            if n:
                ctypes.memmove(int(d), int(s), int(n))
        self.done.set()
        return True


def stamp(drv, rid):
    gp = drv.sched._gpu_block_pool
    for g, group in enumerate(drv._ids(rid)):
        for k, b in enumerate(group):
            blk = gp.blocks[int(b)]
            if blk.is_null or blk.block_hash is not None:
                continue
            raw = bytes([g & 0xFF, (k >> 8) & 0xFF, k & 0xFF]) + b"\x00" * 29
            blk._block_hash = make_block_hash_with_group_id(BlockHash(raw), g)


def prepare(drv):
    from vllm.v1.core.sched.output import (
        CachedRequestData, SchedulerOutput)
    sched, gpu = drv.sched, drv.gpu
    req = drv.new_request(64)
    rid = req.request_id
    drv.step(req, 64)
    stamp(drv, rid)
    before = drv._ids(rid)
    gpu.allocate_slots(req, 32, num_lookahead_tokens=0)
    after = drv._ids(rid)
    new_ids = [after[g][len(before[g]):] for g in range(drv.n_groups)]
    sout = SchedulerOutput(
        scheduled_new_reqs=[], scheduled_cached_reqs=CachedRequestData(
            req_ids=[rid], resumed_req_ids=set(), new_token_ids=[[]],
            all_token_ids={}, new_block_ids=[tuple(tuple(x) for x in new_ids)],
            num_computed_tokens=[req.num_computed_tokens],
            num_output_tokens=[req.num_output_tokens]),
        num_scheduled_tokens={rid: 32}, total_num_scheduled_tokens=32,
        scheduled_spec_decode_tokens={}, scheduled_encoder_inputs={},
        num_common_prefix_blocks=[0] * drv.n_groups, finished_req_ids=set(),
        free_encoder_mm_hashes=[], preempted_req_ids=None)
    meta = sched.build_connector_meta(sout)
    if not meta.store_gpu_blocks:
        raise RuntimeError("no store blocks")
    return rid, meta


def run(mode):
    drv = StoreDriver(num_gpu=64, num_cpu=32)
    worker = drv.worker
    backend = worker._backend
    _rid, meta = prepare(drv)
    leaf = DelayedLeaf(DELAY_MS)
    from mock_torch_npu import p4_ops
    p4_ops.on_swap_blocks_batch = leaf

    backend.launch_copy(meta.store_gpu_blocks, meta.store_cpu_blocks,
                        is_store=True, event_idx=meta.store_event,
                        events_list=worker._store_events)
    leaf.started.wait(3.0)

    if mode == "stock":
        # preempt barrier runs immediately; the Event is not registered yet
        n0 = len(worker._store_events)
        worker._flush_and_sync_all()
        unregistered_at_flush = (n0 == 0)
        done_at_flush = leaf.done.is_set()
    else:
        # control: wait for the hop's own event table to register the transfer
        t0 = time.time()
        while time.time() - t0 < 5.0 and not worker._store_events:
            time.sleep(0.001)
        registered = bool(worker._store_events)
        done_at_flush = leaf.done.is_set()   # registration follows copy_blocks
        worker._flush_and_sync_all()
        unregistered_at_flush = (not registered)

    # blocks are now reused by a later compute step (simulated overwrite)
    ctypes.memmove(leaf.src, bytes([NEW]) * leaf.n, leaf.n)
    leaf.done.wait(5.0)
    head = ctypes.string_at(leaf.dst, min(leaf.n, 32))
    def head_is(byte):
        return all(b == byte for b in head)
    out = {
        "mode": mode,
        "events_at_flush": 0 if unregistered_at_flush else 1,
        "unregistered_at_flush": unregistered_at_flush,
        "copy_done_at_flush": done_at_flush,
        "flush_returned_before_copy": (mode == "stock" and unregistered_at_flush
                                       and not done_at_flush),
        "dst_is_original": head_is(ORIG),
        "dst_is_reused": head_is(NEW),
        "n_bytes": leaf.n,
    }
    return out


def main():
    stock = run("stock")
    control = run("control")
    verdict = (stock["flush_returned_before_copy"]
               and stock["dst_is_reused"]
               and control["dst_is_original"]
               and not control["unregistered_at_flush"])
    out = {
        "case": "flush_window_gap",
        "defect": "D-flush-1",
        "levels": "L2 (mock barrier) / L3 (content corruption consequence)",
        "delay_ms": DELAY_MS,
        "stock": stock,
        "control_registered_before_flush": control,
        "control_desc": "wait until _store_events registers the transfer "
                        "(implies copy_blocks finished) before _flush_and_sync_all",
        "law": "before preempted GPU blocks are reused, a launched store must "
               "be waited on (or made safe); the reuse overwrite must not land "
               "in the CPU offload copy",
        "reachability": {
            "launched_but_unregistered_at_flush": int(
                stock["unregistered_at_flush"]),
            "cpu_copy_corrupted": int(stock["dst_is_reused"]),
            "note": "window is launch_copy -> _store_events.append on the copy "
                    "thread; real DMA latency makes the window non-zero",
        },
        "verdict": "CONFIRMED" if verdict else "UNRESOLVED",
    }
    print("=====RESULT=====")
    print(json.dumps(out, indent=1))
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
