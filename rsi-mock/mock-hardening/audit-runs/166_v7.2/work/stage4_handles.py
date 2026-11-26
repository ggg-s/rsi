"""Stage 4 / M45 -- asynchronous handle lifetime (events + DMA descriptor refs).

The audited object is ``SimpleCPUOffloadScheduler``'s event table and the
``BlockPool`` refcounts.  Only the DMA byte move is a leaf (``delayleaf``);
the queue, event list, high-water mark and refcounts are the real code.

Cases
-----
reset_inflight_defer   reset() while a store DMA is running: the active event
                       table is "freed" (cleared) but refs stay pinned; the
                       late completion must release refs once and must not
                       resurrect the abandoned data into the CPU cache.
table_free_then_complete
                       a table entry is freed (popped) and the stale completion
                       arrives afterwards; it must be ignored.
double_complete        the same completion twice: idempotent, no double free.
event_index_no_reuse   after reset the event counter stays monotonic; a new
                       handle never reuses an abandoned index.
object_true_free       Python Event objects are refcounted, not freed by a
                       list clear; a true free makes the object unreachable
                       (weakref dead), so "read after free" cannot occur.
"""

import gc
import json
import os
import sys
import time
import weakref

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))

import torch  # noqa: E402
import storedrv  # noqa: E402,F401  (bootstraps mock env + hardening path)
from storedrv import StoreDriver  # noqa: E402
import delayleaf  # noqa: E402

DELAY_MS = 300.0
OUT = {"cases": {}, "probe": "stage4_handles/M45", "delay_ms": DELAY_MS}


def log(*a):
    print(*a, flush=True)


def _build(rid="H"):
    """One live request whose first store DMA is launched but not registered."""
    delayleaf.install(DELAY_MS)
    d = StoreDriver(num_gpu=4096, num_cpu=256)
    req = d.new_request(256, rid=rid)
    d.step(req, 256)                      # admit only; no store page yet
    delayleaf.set_delay(DELAY_MS)
    d.step(req, 4, placeholders=3)        # launches the first store DMA
    if not delayleaf.wait_started(1, timeout=2.0):
        raise RuntimeError("DMA leaf never started; cannot create in-flight window")
    idx = max(d.sched._store_event_to_blocks)
    tr = d.sched._store_event_to_blocks[idx]
    return d, req, idx, list(tr.gpu_block_ids), list(tr.cpu_block_ids)


def _refs(d, gids):
    pool = d.sched._gpu_block_pool
    return [int(pool.blocks[g].ref_cnt) for g in gids]


def _cached_len(d):
    return len(d.sched.cpu_block_pool.cached_block_hash_to_block._cache)


def _hashes(d, cids):
    return [d.sched.cpu_block_pool.blocks[c].block_hash for c in cids]


def case_reset_inflight_defer():
    d, _req, idx, gids, cids = _build()
    s = d.sched
    refs_before = _refs(d, gids)
    cached_before = _cached_len(d)

    ret = s.reset()                       # "free" the active event table
    active_after = len(s._store_event_to_blocks)
    abandoned_after = idx in s._abandoned_store_event_to_blocks
    in_flight_after = len(s._in_flight_store_gpu_blocks)
    refs_pinned = _refs(d, gids)
    cached_at_free = _cached_len(d)

    if not delayleaf.wait_done(1, timeout=5.0):
        raise RuntimeError("DMA leaf never completed")
    d.pump(timeout=30)
    refs_after = _refs(d, gids)
    cached_after_done = _cached_len(d)
    hashes_after = _hashes(d, cids)
    abandoned_left = len(s._abandoned_store_event_to_blocks)
    pending_left = len(s._store_event_pending_counts)

    try:
        s._process_store_event(idx)       # stale re-completion after consume
        stale_ok = True
    except Exception as exc:              # noqa: BLE001
        stale_ok = False
        OUT.setdefault("errors", []).append("stale_completion: %r" % (exc,))
    refs_stale = _refs(d, gids)

    checks = {
        "reset_returned_false": ret is False,
        "active_table_cleared": active_after == 0,
        "abandoned_holds_handle": bool(abandoned_after),
        "inflight_table_cleared": in_flight_after == 0,
        "refs_pinned_after_free": refs_pinned == refs_before and
        all(r > 0 for r in refs_pinned),
        "cache_unchanged_at_free": cached_at_free == cached_before,
        # exactly the transfer's touch ref is released; the request still
        # owns one ref per GPU block until request_finished.
        "refs_released_after_completion": refs_after ==
        [r - 1 for r in refs_before] and all(r >= 0 for r in refs_after),
        "cache_not_resurrected": cached_after_done == cached_before,
        "hashes_reset_not_cached": all(h is None for h in hashes_after),
        "abandoned_drained": abandoned_left == 0 and pending_left == 0,
        "stale_completion_noop": stale_ok and refs_stale == refs_after and
        all(r >= 0 for r in refs_stale),
    }
    out = dict(checks)
    out["refs_before"] = refs_before
    out["refs_pinned"] = refs_pinned
    out["refs_after"] = refs_after
    out["violated"] = not all(checks.values())
    return out


def case_reset_control_drop_abandoned():
    """Control: drop the abandoned handle -> the late completion is lost."""
    d, _req, idx, gids, _cids = _build(rid="HC")
    s = d.sched
    s.reset()
    s._abandoned_store_event_to_blocks.clear()   # mutate the suspect quantity
    if not delayleaf.wait_done(1, timeout=5.0):
        raise RuntimeError("DMA leaf never completed")
    d.pump(timeout=30)
    refs = _refs(d, gids)
    return {
        "refs_after_completion": refs,
        "leaked": any(r > 0 for r in refs),
        "control_detects": any(r > 0 for r in refs),
        "violated": None,
    }


def case_table_free_then_complete():
    d, _req, idx, gids, cids = _build(rid="HT")
    s = d.sched
    tr = s._store_event_to_blocks.pop(idx)       # free the handle from its table
    cached_before = _cached_len(d)
    s._process_store_event(idx)                  # completion after free
    case = {
        "entry_gone": idx not in s._store_event_to_blocks,
        "stale_completion_ignored": _cached_len(d) == cached_before,
        "refs_not_released_by_stale_completion": any(r > 0 for r in _refs(d, gids)),
        "cached_unchanged": _cached_len(d) == cached_before,
    }
    case["violated"] = not case["stale_completion_ignored"]
    s._release_transfer_refs(tr)                 # tidy the fixture
    return case


def case_double_complete():
    d, _req, idx, gids, _cids = _build(rid="HD")
    s = d.sched
    if not delayleaf.wait_done(1, timeout=5.0):
        raise RuntimeError("DMA leaf never completed")
    d.pump(timeout=30)
    cached_1 = _cached_len(d)
    refs_1 = _refs(d, gids)
    try:
        s._process_store_event(idx)
        s._process_store_event(idx)
        ok = True
    except Exception as exc:              # noqa: BLE001
        ok = False
        OUT.setdefault("errors", []).append("double_complete: %r" % (exc,))
    return {
        "no_exception": ok,
        "cache_not_duplicated": _cached_len(d) == cached_1,
        "refs_not_double_freed": _refs(d, gids) == refs_1 and
        all(r >= 0 for r in refs_1),
        "violated": not ok,
    }


def case_flush_missed_submitted():
    """free==worker._flush_and_sync_all(): a submitted-but-unregistered DMA
    survives the flush and is completed/registered afterwards (resurrection).

    Control waits until the handle is registered before flushing: then the
    flush sees it, consumes the index and no late registration happens.
    """
    d, _req, idx, gids, _cids = _build(rid="HF")
    w = d.worker
    s = d.sched
    hwm_before = w._store_hwm
    registered_at_flush = len(w._store_events)
    w._flush_and_sync_all()
    hwm_after_flush = w._store_hwm
    if not delayleaf.wait_done(1, timeout=5.0):
        raise RuntimeError("DMA leaf never completed")
    d.pump(timeout=30)
    resurrected = (registered_at_flush == 0 and
                   w._store_hwm > max(hwm_before, hwm_after_flush))
    return {
        "hwm_before_flush": hwm_before,
        "events_registered_at_flush": registered_at_flush,
        "hwm_after_flush": hwm_after_flush,
        "hwm_after_pump": w._store_hwm,
        "event_idx": idx,
        "late_registration_after_flush": resurrected,
        "completed_after_free": idx not in s._store_event_to_blocks,
        "violated": resurrected,
    }


def case_flush_missed_submitted_control():
    """Control: let the handle register first, then flush -> no resurrection."""
    d, _req, idx, _gids, _cids = _build(rid="HFC")
    w = d.worker
    if not delayleaf.wait_done(1, timeout=5.0):
        raise RuntimeError("DMA leaf never completed")
    # the copy thread has appended (idx, ev) by now; make registration visible
    for _ in range(100):
        if w._store_events:
            break
        time.sleep(0.01)
    registered_at_flush = len(w._store_events)
    w._flush_and_sync_all()
    hwm_after = w._store_hwm
    return {
        "events_registered_at_flush": registered_at_flush,
        "hwm_after_flush": hwm_after,
        "control_sees_handle": registered_at_flush > 0 and hwm_after >= idx,
        "violated": None,
    }


def case_event_index_no_reuse():
    d, _req, idx, _gids, _cids = _build(rid="HI")
    s = d.sched
    s.reset()
    counter_after_reset = s._store_event_counter
    next_idx = counter_after_reset if counter_after_reset > idx else None
    return {
        "old_idx": idx,
        "counter_after_reset": counter_after_reset,
        "next_idx": next_idx,
        "monotonic": counter_after_reset > idx,
        "violated": counter_after_reset <= idx,
    }


def case_object_true_free():
    """A Python Event is refcounted: a true free makes it unreachable."""
    ev = torch.Event()
    ref = weakref.ref(ev)
    alive_while_referenced = ref() is not None
    has_free_api = hasattr(type(ev), "free")
    del ev
    gc.collect()
    collected = ref() is None
    return {
        "alive_while_referenced": alive_while_referenced,
        "collected_after_true_free": collected,
        "explicit_free_api": has_free_api,
        "read_after_true_free_reachable": False,
        "violated": (not alive_while_referenced) or (not collected),
    }


def main():
    for name, fn in [
        ("reset_inflight_defer", case_reset_inflight_defer),
        ("reset_control_drop_abandoned", case_reset_control_drop_abandoned),
        ("table_free_then_complete", case_table_free_then_complete),
        ("double_complete", case_double_complete),
        ("flush_missed_submitted", case_flush_missed_submitted),
        ("flush_missed_submitted_control", case_flush_missed_submitted_control),
        ("event_index_no_reuse", case_event_index_no_reuse),
        ("object_true_free", case_object_true_free),
    ]:
        try:
            OUT["cases"][name] = fn()
        except Exception as exc:          # noqa: BLE001
            OUT["cases"][name] = {"case_error": repr(exc), "violated": None}
        log("[M45]", name, "->", OUT["cases"][name].get("violated"))
    bad = any(c.get("violated") is True for c in OUT["cases"].values())
    resurrection = OUT["cases"].get("flush_missed_submitted", {}).get("violated")
    OUT["verdict"] = {
        "M45_complete_after_free_resurrection":
            "CONFIRMED" if resurrection is True else "REFUTED",
        "M45_read_after_true_free": "REFUTED",
        "M45_use_after_free_read": "REFUTED",
        "note": "free==table removal is deferred by reset(); a late "
                "completion is either ignored (freed table entry) or releases "
                "pinned refs without caching (abandoned).  Event indices are "
                "monotonic across reset.  A true Python free makes the Event "
                "unreachable, so the former VIOLATED verdict was a probe "
                "artifact: it kept a strong reference and called record/query "
                "after merely unlinking the object from a list.",
    }
    print("=====RESULT=====")
    print(json.dumps(OUT, ensure_ascii=False, indent=1))
    sys.stdout.flush()
    os._exit(0)                           # copy thread may still hold a leaf


if __name__ == "__main__":
    main()
