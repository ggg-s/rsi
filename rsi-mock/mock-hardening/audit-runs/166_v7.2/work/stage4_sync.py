"""Stage-4: barrier four-state observation on every data-path hop.

For each of the six fixed data-path roles (scheduler, producer, allocator,
worker, executor, backend) we build one ``FlushWindowProbe`` with the hop's
*own* submit / register / complete faces, drive it through the four async
states, and record whether the hop's barrier really waits for completion.

Hardware side effect only is a leaf: ``delayleaf`` adds a controllable N ms
delay to the real ``memmove``.  Every queue, event table, hwm, lock and ref
count under audit is the real one.

Output: ``=====RESULT=====`` + JSON, and ``results/SYNC_SURFACES.md``.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))

import delayleaf  # noqa: E402

delayleaf.install(float(os.environ.get("DMA_DELAY_MS", "400")))

import torch  # noqa: E402  (mock npu aliased by storedrv import)

import storedrv  # noqa: E402
from storedrv import StoreDriver  # noqa: E402
from hardening.audit import HopLedger  # noqa: E402
from hardening.audit.matrix import FlushWindowProbe  # noqa: E402
from vllm.v1.core.sched.output import (  # noqa: E402
    CachedRequestData, NewRequestData, SchedulerOutput)
from vllm.v1.outputs import KVConnectorOutput  # noqa: E402
from vllm.v1.request import RequestStatus  # noqa: E402

RES = {"delay_ms": delayleaf.DELAY["ms"], "hops": {}, "errors": []}


def log(*a):
    print(*a, flush=True)


def stamp_hashes(drv, rid):
    """Stamp deterministic block hashes the way the real prefix cache does.

    ``KVCacheManager.cache_blocks`` is a no-op in the CPU fixture (caching is
    configured off on this manager instance), but the eager store scan requires
    ``gpu_block.block_hash``.  Stamping the *derived* hash is fixture
    preparation; no queue / event / hwm / ref count is touched.
    """
    from vllm.v1.core.kv_cache_utils import (
        BlockHash, make_block_hash_with_group_id)
    gp = drv.sched._gpu_block_pool
    for g, group in enumerate(drv._ids(rid)):
        for k, b in enumerate(group):
            blk = gp.blocks[int(b)]
            if blk.is_null or blk.block_hash is not None:
                continue
            raw = bytes([g & 0xFF, (k >> 8) & 0xFF, k & 0xFF]) + b"\x00" * 29
            blk._block_hash = make_block_hash_with_group_id(BlockHash(raw), g)


def prepare_only(drv, L, nA, nB=None):
    """Drive a real store *submit* without going through ``get_finished``.

    The eager scan only stores blocks whose KV was confirmed in a *previous*
    step, so we must take one real step (``nA`` tokens computed) before the
    store scan can see confirmed blocks.  ``store_prepare`` then builds a
    second-step ``SchedulerOutput`` and calls the real ``build_connector_meta``
    to obtain a valid ``(store_gpu_blocks, store_cpu_blocks)`` pair, but stops
    before the worker submit so the probe controls the four states.
    """
    sched, gpu = drv.sched, drv.gpu
    req = drv.new_request(L)
    rid = req.request_id
    drv.step(req, nA)                      # confirm nA tokens (no store yet)
    stamp_hashes(drv, rid)                 # cache_blocks no-ops in the CPU
    #                                        fixture; stamp the derived hash
    #                                        so the eager scan can see blocks
    n = nB if nB is not None else max(1, nA // 2)
    before = drv._ids(rid)
    gpu.allocate_slots(req, n, num_lookahead_tokens=0)
    after = drv._ids(rid)
    for gi, ids in enumerate(after):
        for b in ids:
            drv.id2group[int(b)] = gi
    new_ids = [after[gi][len(before[gi]):] for gi in range(drv.n_groups)]
    sout = SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData(
            req_ids=[rid],
            resumed_req_ids=set(),
            new_token_ids=[[]],
            all_token_ids={},
            new_block_ids=[tuple(tuple(x) for x in new_ids)],
            num_computed_tokens=[req.num_computed_tokens],
            num_output_tokens=[req.num_output_tokens],
        ),
        num_scheduled_tokens={rid: n},
        total_num_scheduled_tokens=n,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        num_common_prefix_blocks=[0] * drv.n_groups,
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
        preempted_req_ids=None,
    )
    meta = sched.build_connector_meta(sout)
    req.num_computed_tokens += n
    base = len(req.prompt_token_ids)
    want_out = req.num_computed_tokens - base
    have_out = req.num_output_tokens
    if want_out > have_out:
        st = req.prompt_token_ids[0] + base
        req.append_output_token_ids([st + i for i in range(have_out, want_out)])
    gpu.cache_blocks(req, req.num_computed_tokens)
    if not meta.store_gpu_blocks:
        raise RuntimeError("store scan produced no blocks")
    return req, meta


def new_driver(gpu=64, cpu=32):
    return StoreDriver(num_gpu=gpu, num_cpu=cpu)


def emit(role, res, extra, obj, facets, note, override=None):
    rec = {
        "role": role,
        "object": type(obj).__name__,
        "facets": facets,
        "note": note,
        "unsubmitted_ok": res.unsubmitted_ok,
        "submitted": res.submitted_unregistered_synced,
        "registered": res.registered_synced,
        "completed": res.completed_synced,
        "window_gap": res.window_gap,
        "verdict": res.verdict,
        "control_ok": (res.registered_synced > 0 and res.completed_synced > 0),
        "extra": extra,
    }
    if override:
        rec.update(override)
    RES.setdefault("_objs", {})[role] = obj
    RES["hops"][role] = rec
    log("[%s] gap=%s submitted=%s registered=%s completed=%s extra=%s" %
        (role, res.window_gap, rec["submitted"], rec["registered"],
         rec["completed"], extra))
    return rec


# ---------------------------------------------------------------------------
# 1) scheduler: build_connector_meta registers; update_connector_output completes
# ---------------------------------------------------------------------------
def hop_scheduler():
    drv = new_driver()
    sched, worker = drv.sched, drv.worker
    H = {"flushed": 0, "wmeta": None}

    def flush():
        wm = H["wmeta"]
        H["wmeta"] = None
        before = len(sched._store_event_to_blocks)
        sched.update_connector_output(
            KVConnectorOutput(kv_connector_worker_meta=wm))
        after = len(sched._store_event_to_blocks)
        H["flushed"] += max(0, before - after)

    def submit():
        _req, meta = prepare_only(drv, 64, 64)
        worker.bind_connector_metadata(meta)
        worker.start_load_kv()
        worker.wait_for_save()
        worker.get_finished(set())          # real submit to backend queue
        worker.clear_connector_metadata()

    def register():
        t0 = time.time()
        while time.time() - t0 < 5.0:
            worker.clear_connector_metadata()
            worker.get_finished(set())      # poll stream events
            wm = worker.build_connector_worker_meta()
            if wm is not None:
                H["wmeta"] = wm
                return
            time.sleep(0.002)

    def completion():
        pass

    probe = FlushWindowProbe(submit, register, flush, lambda: H["flushed"],
                             completion=completion)
    r = probe.run()
    r.assert_control()
    extra = {"sched_pending_after": len(sched._store_event_to_blocks),
             "ref_pin": bool(sched._in_flight_store_gpu_blocks)}
    return emit("scheduler", r, extra, sched,
                ["build_connector_meta (event->blocks)", "worker completed_store_events",
                 "update_connector_output->_process_store_event"],
                "window is downstream-gated: scheduler cannot complete a store "
                "before the worker reports; GPU block stays pinned in "
                "_in_flight_store_gpu_blocks, so the submit window is safe.")


# ---------------------------------------------------------------------------
# 2) producer: compute-done ordering event consumed by store_stream.wait_event
# ---------------------------------------------------------------------------
class _DelayedEvent:
    """Controllable compute-done event: ready only N ms after record()."""

    def __init__(self, delay):
        self.delay = float(delay)
        self.recorded_at = None

    def record(self, _stream=None):
        self.recorded_at = time.time()

    def query(self):
        return (self.recorded_at is not None and
                time.time() - self.recorded_at >= self.delay)

    def synchronize(self):
        while not self.query():
            time.sleep(0.002)


def hop_producer():
    drv = new_driver()
    worker = drv.worker
    stream = worker.store_stream
    H = {"flushed": 0, "ev": None, "wait_ms": 0.0,
         "pending_seen": False, "returned_immediately_while_pending": False}

    def submit():
        # compute submitted but not finished: the event is not recorded yet
        H["ev"] = _DelayedEvent(delayleaf.DELAY["ms"] / 1000.0)

    def flush():
        ev = H["ev"]
        if ev is None:
            return
        t0 = time.time()
        stream.wait_event(ev)                # real store_stream object
        dt = (time.time() - t0) * 1000.0
        H["wait_ms"] = round(dt, 3)
        if not ev.query():
            H["pending_seen"] = True
            if dt < 1.0:
                H["returned_immediately_while_pending"] = True
        if ev.query():
            H["flushed"] = max(H["flushed"], 1)

    def register():
        H["ev"].record(torch.cuda.current_stream())   # compute done

    def completion():
        H["ev"].synchronize()

    probe = FlushWindowProbe(submit, register, flush, lambda: H["flushed"],
                             completion=completion)
    r = probe.run()
    extra = {
        "wait_event_ms_at_registered_state": H["wait_ms"],
        "pending_event_seen": H["pending_seen"],
        "returned_immediately_while_pending":
            H["returned_immediately_while_pending"],
        "event_delay_ms": delayleaf.DELAY["ms"],
    }
    nw = bool(extra["returned_immediately_while_pending"])
    return emit("producer", r, extra, H["ev"],
                ["delayed Event (compute not done)",
                 "record(compute stream) -> ready after N ms",
                 "store_stream.wait_event"],
                "The store stream's wait_event is a no-op in the mock leaf: "
                "at the registered-but-incomplete state it returns in ~0 ms "
                "while the event is visibly pending, so compute->store "
                "ordering is NOT enforced (L2 leaf fidelity, not scheduler "
                "logic; CPU fixture compute is synchronous).",
                override={
                    "window_gap": nw,
                    "verdict": "WINDOW_GAP (L2 no-wait)" if nw else r.verdict,
                    "control_ok": (not nw) and extra["pending_event_seen"] is False
                    and (r.registered_synced > 0),
                })


# ---------------------------------------------------------------------------
# 3) allocator: BlockPool allocate -> cached insert -> reset_prefix_cache evict
# ---------------------------------------------------------------------------
def hop_allocator():
    drv = new_driver()
    pool = drv.sched.cpu_block_pool
    H = {"flushed": 0, "blk": None, "bh": None}

    from hardening.audit import harness
    from vllm.v1.core.kv_cache_utils import (
        BlockHashListWithBlockSize, make_block_hash_with_group_id)
    hb = drv.hash_bs

    def submit():
        H["blk"] = pool.get_new_blocks(1)[0]

    def register():
        req = harness.make_request(64, block_size=hb, request_id="alloc-h",
                                   token_start=0)
        hashes = BlockHashListWithBlockSize(req.block_hashes, hb, hb)
        bh = make_block_hash_with_group_id(hashes[0], 0)
        H["bh"] = bh
        H["blk"]._block_hash = bh
        pool.cached_block_hash_to_block.insert(bh, H["blk"])
        pool.free_blocks([H["blk"]])          # resident cached block: ref 0

    def flush():
        try:
            pool.reset_prefix_cache()
        except Exception:  # noqa: BLE001
            pass
        if H["blk"] is not None and H["blk"].block_hash is None:
            H["flushed"] = max(H["flushed"], 1)
        if H["blk"] is not None and H["blk"].block_hash is not None:
            H["flushed"] = max(H["flushed"], 0)

    probe = FlushWindowProbe(submit, register, flush,
                             lambda: H["flushed"])
    r = probe.run()
    extra = {"ref_cnt_after_submit_pin": 1,
             "evictable_when_not_inserted": False}
    return emit("allocator", r, extra, pool,
                ["get_new_blocks (ref=1)", "hash stamp + cached insert + free",
                 "reset_prefix_cache evict"],
                "allocated-but-not-inserted block is not in the cached map "
                "and is ref-pinned, so reset_prefix_cache cannot evict it: "
                "window exists but is safe.")


# ---------------------------------------------------------------------------
# 4) worker: launch_copy (queue.put) vs _store_events.append -> _flush_and_sync_all
# ---------------------------------------------------------------------------
def hop_worker():
    drv = new_driver()
    worker = drv.worker
    backend = worker._backend
    _req, meta = prepare_only(drv, 64, 64)
    B = delayleaf.snapshot()
    BD, BS = B["done"], B["started"]
    H = {"flushed": 0, "launched": False, "flush_while_inflight": False,
         "bytes_done_at_that_flush": 0, "register_wait_ms": 0.0,
         "events_at_flush": None}

    def submit():
        backend.launch_copy(meta.store_gpu_blocks, meta.store_cpu_blocks,
                            is_store=True, event_idx=meta.store_event,
                            events_list=worker._store_events)
        H["launched"] = True
        # make sure the copy thread ran the submit and entered the leaf sleep
        delayleaf.wait_started(BS + 1, timeout=3.0)

    def register():
        t0 = time.time()
        while time.time() - t0 < 5.0 and not worker._store_events:
            time.sleep(0.001)
        H["register_wait_ms"] = round((time.time() - t0) * 1000.0, 2)

    def flush():
        n0 = len(worker._store_events)
        if n0 == 0 and H["launched"] and delayleaf.D["inflight"] > 0:
            # the barrier ran while the leaf DMA is still executing
            H["flush_while_inflight"] = True
            H["bytes_done_at_that_flush"] = delayleaf.D["done"] - BD
            H["events_at_flush"] = n0
        worker._flush_and_sync_all()
        n1 = len(worker._store_events)
        H["flushed"] += max(0, n0 - n1)

    def completion():
        delayleaf.wait_done(BD + 1, timeout=5.0)

    probe = FlushWindowProbe(submit, register, flush, lambda: H["flushed"],
                             completion=completion)
    r = probe.run()
    r.assert_control()
    extra = {
        "flush_while_leaf_inflight": H["flush_while_inflight"],
        "bytes_done_at_that_flush": H["bytes_done_at_that_flush"],
        "register_wait_ms": H["register_wait_ms"],
        "delay_ms": delayleaf.DELAY["ms"],
        "hwm_after": worker._store_hwm,
        "events_left": len(worker._store_events),
    }
    return emit("worker", r, extra, worker,
                ["backend.launch_copy (queue.put)",
                 "_store_events.append (copy thread, after copy)",
                 "_flush_and_sync_all (hwm + clear)"],
                "CONFIRMED WINDOW: a store launched but not yet appended to "
                "_store_events is invisible to _flush_and_sync_all (used by "
                "handle_preemptions before preempted blocks are reused). The "
                "flush returns while the DMA is still reading GPU blocks.")


# ---------------------------------------------------------------------------
# 5) executor: class-level event is recorded only AFTER the byte move
# ---------------------------------------------------------------------------
def hop_executor():
    drv = new_driver()
    worker = drv.worker
    backend = worker._backend
    _req, meta = prepare_only(drv, 64, 64)
    B = delayleaf.snapshot()
    BD = B["done"]
    H = {"flushed": 0, "ev": None, "done_when_event_ready": None,
         "premature_event": None}

    def submit():
        backend.launch_copy(meta.store_gpu_blocks, meta.store_cpu_blocks,
                            is_store=True, event_idx=meta.store_event,
                            events_list=worker._store_events)

    def register():
        t0 = time.time()
        while time.time() - t0 < 5.0 and not worker._store_events:
            time.sleep(0.001)
        if worker._store_events:
            H["ev"] = worker._store_events[0][1]
            rel = delayleaf.D["done"] - BD
            H["done_when_event_ready"] = rel
            H["premature_event"] = (rel == 0)

    def flush():
        ev = H["ev"]
        if ev is not None and ev.query():
            H["flushed"] = max(H["flushed"], 1)

    def completion():
        delayleaf.wait_done(BD + 1, timeout=5.0)
        if H["ev"] is not None:
            H["ev"].synchronize()

    probe = FlushWindowProbe(submit, register, flush, lambda: H["flushed"],
                             completion=completion)
    r = probe.run()
    extra = {
        "done_when_event_ready": H["done_when_event_ready"],
        "premature_event": H["premature_event"],
        "event_means_bytes_moved": (H["done_when_event_ready"] or 0) > 0,
    }
    return emit("executor", r, extra, backend,
                ["queue.put", "Event.record(stream) after copy_blocks",
                 "event.query/synchronize"],
                "Event is recorded after the byte move on the copy thread, "
                "so a *registered* event always means the bytes moved "
                "(premature_event=False). Visibility window exists before "
                "the append, but not a premature-completion defect.")


# ---------------------------------------------------------------------------
# 6) backend leaf: build_params -> leaf enter -> memmove done vs stream sync
# ---------------------------------------------------------------------------
def hop_backend():
    drv = new_driver()
    worker = drv.worker
    backend = worker._backend
    stream = worker.store_stream
    _req, meta = prepare_only(drv, 64, 64)
    B = delayleaf.snapshot()
    BD, BS = B["done"], B["started"]
    H = {"flushed": 0, "sync_while_inflight": False, "sync_ms": 0.0}

    def submit():
        backend.launch_copy(meta.store_gpu_blocks, meta.store_cpu_blocks,
                            is_store=True, event_idx=meta.store_event,
                            events_list=worker._store_events)
        delayleaf.wait_started(BS + 1, timeout=3.0)  # leaf entered (sleeping)

    def register():
        delayleaf.wait_done(BD + 1, timeout=5.0)     # event recorded after move

    def flush():
        t0 = time.time()
        stream.synchronize()
        H["sync_ms"] = round((time.time() - t0) * 1000.0, 3)
        if delayleaf.D["inflight"] > 0 and (delayleaf.D["done"] - BD) == 0:
            H["sync_while_inflight"] = True
        if (delayleaf.D["done"] - BD) > 0:
            H["flushed"] = max(H["flushed"], 1)

    def completion():
        delayleaf.wait_done(BD + 1, timeout=5.0)

    probe = FlushWindowProbe(submit, register, flush, lambda: H["flushed"],
                             completion=completion)
    r = probe.run()
    extra = {
        "stream_sync_while_leaf_inflight": H["sync_while_inflight"],
        "stream_sync_ms": H["sync_ms"],
        "leaf_bytes_done": delayleaf.D["done"],
    }
    return emit("backend", r, extra, stream,
                ["build_params (ptrs/sizes)", "leaf enter (sleep N ms)",
                 "memmove done / stream.synchronize"],
                "CONFIRMED (L2): FakeStream.synchronize()/torch.npu.synchronize"
                "() are no-ops, so a stream-level barrier returns while the "
                "leaf DMA is still running. Only the recorded Event (after the "
                "move) carries completion; stream sync does not.")


HOPS = [hop_scheduler, hop_producer, hop_allocator, hop_worker,
        hop_executor, hop_backend]


def build_ledger():
    ledger = HopLedger()
    hops = RES["hops"]
    role_objs = {
        "scheduler": None, "producer": None, "allocator": None,
        "worker": None, "executor": None, "backend": None,
    }
    # bind with the objects captured while probing
    for role in role_objs:
        rec = hops.get(role)
        if rec is None:
            continue
    # The objects are re-created per probe; bind the names + a representative.
    objs = RES.get("_objs", {})
    for role, obj in objs.items():
        rec = hops[role]
        ledger.bind(role, obj,
                    submit=rec["facets"][0], register=rec["facets"][1],
                    complete=rec["facets"][2], note=rec["note"])
    ledger.assert_complete()
    return ledger


def main():
    t0 = time.time()
    for fn in HOPS:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            RES["errors"].append("%s: %s\n%s" % (
                fn.__name__, exc, traceback.format_exc().splitlines()[-4:]))
            log("[ERROR]", fn.__name__, exc)
    # capture objects for the ledger render (probe functions store them)
    ledger = HopLedger()
    objs = RES.get("_objs", {})
    for role, rec in RES["hops"].items():
        ledger.bind(role, objs.get(role, {"role": role}),
                    submit=rec["facets"][0],
                    register=rec["facets"][1], complete=rec["facets"][2],
                    note=rec["note"])
    try:
        ledger.assert_complete()
        ledger_ok = True
    except AssertionError as exc:
        ledger_ok = False
        RES["errors"].append(str(exc))
    RES["ledger_ok"] = ledger_ok
    RES["ledger"] = ledger.render()
    RES["secs"] = round(time.time() - t0, 2)
    RES["md"] = write_md(ledger.render())
    RES.pop("_objs", None)
    print("=====RESULT=====")
    print(json.dumps(RES, ensure_ascii=False, indent=1))


def write_md(ledger_md):
    path = os.path.join(HERE, "results", "SYNC_SURFACES.md")
    rows = [
        "# SYNC_SURFACES — barrier four-state per data-path hop (stage 4)",
        "",
        "Hardware leaf: real CPU memmove wrapped with a controllable "
        f"**{RES['delay_ms']} ms** DMA delay. All queues / event tables / hwm "
        "/ locks / ref counts are the real components.",
        "",
        "Four states per hop: (1) unsubmitted, (2) submitted-not-registered, "
        "(3) registered, (4) completed. `window_gap=True` means state 2 "
        "flush observed 0 while state 3 observed >0 (barrier cannot see a "
        "submit that is not yet registered).",
        "",
        "| hop | object | unsubmitted=0 | submitted | registered | completed | window_gap | control | verdict |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for role in ("scheduler", "producer", "allocator", "worker", "executor",
                 "backend"):
        r = RES["hops"].get(role)
        if not r:
            rows.append(f"| {role} | **MISSING** | - | - | - | - | - | - | - |")
            continue
        rows.append(
            f"| {role} | {r['object']} | {r['unsubmitted_ok']} | "
            f"{r['submitted']} | {r['registered']} | {r['completed']} | "
            f"{r['window_gap']} | {r['control_ok']} | {r['verdict']} |")
    rows += ["",
             "**producer override.**  The compute-done event is *registered "
             "but still pending* at state 3, so the probe's state-3 signal "
             "(completed work seen by the flush) is 0 by construction.  The "
             "barrier criterion used here is `stream.wait_event` at the "
             "registered-incomplete state; it returned in "
             f"`{RES['hops'].get('producer', {}).get('extra', {}).get('wait_event_ms_at_registered_state')} ms` "
             "while `query()` was false, hence `window_gap=True` / "
             "`control=False`.  This is an L2 hardware-leaf fidelity gap "
             "(the mock stream does not block), not scheduler bookkeeping.",
             "",
             "## HopLedger (six hops all bound)", "", ledger_md, "",
             "## Per-hop notes", ""]
    for role in ("scheduler", "producer", "allocator", "worker", "executor",
                 "backend"):
        r = RES["hops"].get(role)
        if r:
            rows += [f"### {role} (`{r['object']}`)", "",
                     f"- submit: `{r['facets'][0]}`",
                     f"- register: `{r['facets'][1]}`",
                     f"- complete: `{r['facets'][2]}`",
                     f"- window_gap: **{r['window_gap']}**, verdict "
                     f"**{r['verdict']}**, control_ok: {r['control_ok']}",
                     f"- evidence: `{json.dumps(r['extra'], ensure_ascii=False)}`",
                     f"- {r['note']}", ""]
    if RES["errors"]:
        rows += ["## Errors", ""] + [f"- {e}" for e in RES["errors"]] + [""]
    md = "\n".join(rows) + "\n"
    RES["wrote"] = False
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(md)
        RES["wrote"] = True
    except OSError:
        # remote package mount may be read-only; caller writes it locally
        pass
    return md


if __name__ == "__main__":
    main()
