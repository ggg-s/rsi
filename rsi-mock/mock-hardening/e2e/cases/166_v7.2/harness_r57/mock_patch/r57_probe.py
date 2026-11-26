"""R5/R7 E2E probe for simple_kv_offload preemption-flush window.

Read-only wrappers over stock 0.25.1 code (manager / worker / copy backend /
BlockPool / scheduler).  The ONLY behaviour change is the optional
``R57_DELAY_S`` deterministic sleep inside the D2H copy shim and the optional
``R57_MARK_ON_REUSE`` marker write (both strictly opt-in, clearly
INSTRUMENTED).  Everything is appended to ``$R57_OUT`` (jsonl).

Env knobs:
  R57_OUT              output jsonl path (default /work/logs/r57.jsonl)
  E2E_PROBE_R57=1      gate used by sitecustomize
  R57_DELAY_S          deterministic D2H store delay (seconds, default 0)
  R57_DIGEST=1         sha1 the first R57_DIGEST_CAP blocks at copy time
  R57_DIGEST_CAP       number of block ids digested (default 4)
  R57_MARK_ON_REUSE=1  write marker into GPU block when it is re-allocated
                       while a store copy of it is still in flight
  R57_UNPIN_ON_FLUSH=1 release BlockPool.touch for unregistered in-flight
                       store GPU blocks at preemption flush (models a pool
                       without the ref_cnt guard; INSTRUMENTED-CONSTRUCTED)
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import traceback

OUT = os.environ.get("R57_OUT", "/work/logs/r57.jsonl")
DELAY_S = float(os.environ.get("R57_DELAY_S", "0") or 0)
DIGEST = os.environ.get("R57_DIGEST", "0") == "1"
DIGEST_CAP = int(os.environ.get("R57_DIGEST_CAP", "4"))
MARK_ON_REUSE = os.environ.get("R57_MARK_ON_REUSE", "0") == "1"
UNPIN_ON_FLUSH = os.environ.get("R57_UNPIN_ON_FLUSH", "0") == "1"
UNPIN_ON_LAUNCH = os.environ.get("R57_UNPIN_ON_LAUNCH", "0") == "1"
SIGNAL_DIR = os.environ.get("R57_SIGNAL_DIR", "")
BLOCK_UNTIL_FLUSH = os.environ.get("R57_BLOCK_UNTIL_FLUSH", "0") == "1"
BLOCK_TIMEOUT_S = float(os.environ.get("R57_BLOCK_TIMEOUT_S", "600") or 600)
CONTROL_DRAIN = os.environ.get("R57_CONTROL_DRAIN", "0") == "1"
# INSTRUMENTED-CONSTRUCTED: force the stock need_flush=True path at the Nth
# prepared store event (scheduler preemption is not reachable in this
# geometry; downstream flush code is stock).
FORCE_FLUSH_AT = int(os.environ.get("R57_FORCE_FLUSH_AT", "0") or 0)

_T0 = time.time()
_LK = threading.Lock()
ST = {
    "worker": None,
    "pool": None,
    "launched": {},      # (is_store, idx) -> dict
    "qorder": [],        # FIFO of (is_store, idx) in launch order
    "copy_done": {},     # (is_store, idx) -> ts
    "copies": [],        # digest records
    "flush_seq": 0,
    "last_flush": None,
    "preempts": [],
    "reuse": [],
    "reused_ids": set(),
    "notes": [],
    "preempt_evt": threading.Event(),
    "preempt_count": 0,
}


def log(kind: str, **kw) -> None:
    rec = {
        "t": round(time.time() - _T0, 4),
        "kind": kind,
        "pid": os.getpid(),
        "tid": threading.get_ident(),
    }
    rec.update(kw)
    try:
        with _LK:
            with open(OUT, "a") as fh:
                fh.write(json.dumps(rec, default=str) + "\n")
    except Exception:
        pass


def _tensors(kind: str):
    w = ST.get("worker")
    if w is None:
        return None
    caches = getattr(w, "gpu_kv_caches" if kind == "gpu" else "cpu_kv_caches", None)
    if not caches:
        return None
    return list(caches.values())


def _digest(tensors, blocks):
    """sha1 over tensors[t][b] for each tensor t and block b (capped)."""
    if not tensors:
        return None, 0, "no-tensors"
    h = hashlib.sha1()
    n = 0
    used = list(blocks)[: max(1, DIGEST_CAP)]
    try:
        for t in tensors:
            nb = int(t.shape[0])
            for b in used:
                if b >= nb:
                    continue
                arr = t[b]
                mv = memoryview(arr.detach().cpu().numpy()).cast("B")
                h.update(mv)
                n += len(mv)
    except Exception as exc:  # noqa: BLE001
        return None, n, f"{type(exc).__name__}: {exc}"
    return h.hexdigest(), n, None


def _marker_frac(tensors, block_id):
    """fraction of 0x5A bytes in tensors[*][block_id] (marker check)."""
    if not tensors:
        return None
    try:
        tot = 0
        hit = 0
        for t in tensors:
            if block_id >= int(t.shape[0]):
                continue
            a = memoryview(t[block_id].detach().cpu().numpy()).cast("B")
            tot += len(a)
            hit += a.tobytes().count(b"\x5a")
        return round(hit / tot, 4) if tot else None
    except Exception:
        return None


def _pool_refcnt(pool, ids):
    out = {}
    try:
        for b in ids:
            blk = pool.blocks[b]
            out[str(b)] = getattr(blk, "ref_cnt", None)
    except Exception:
        pass
    return out


def _inflight_store_ids():
    """GPU block ids of store copies launched but not yet finished copying."""
    ids = {}
    for key, d in ST["launched"].items():
        is_store, idx = key
        if not is_store:
            continue
        if (True, idx) in ST["copy_done"]:
            continue
        for b in d["src"]:
            ids.setdefault(b, []).append(idx)
    return ids


def install() -> None:
    try:
        from vllm.v1.simple_kv_offload import manager as mgr_mod
        from vllm.v1.simple_kv_offload import worker as wkr_mod
        from vllm.v1.simple_kv_offload import copy_backend as core_cb
        from vllm.v1.core.block_pool import BlockPool
        from vllm.v1.core.sched.scheduler import Scheduler
        from vllm_ascend.simple_kv_offload import copy_backend as asc_cb

        _patch_manager(mgr_mod)
        _patch_worker(wkr_mod)
        _patch_copy_backend(core_cb, asc_cb)
        _patch_block_pool(BlockPool)
        _patch_scheduler(Scheduler)
        _patch_kv_cache_manager()
        log("probe_installed", delay_s=DELAY_S, digest=DIGEST,
            digest_cap=DIGEST_CAP, mark_on_reuse=MARK_ON_REUSE,
            unpin_on_flush=UNPIN_ON_FLUSH)
    except Exception as exc:  # noqa: BLE001
        log("probe_install_failed", err=f"{type(exc).__name__}: {exc}",
            tb=traceback.format_exc()[-2000:])


# ---------------------------------------------------------------- manager ---
def _patch_manager(mgr_mod):
    S = mgr_mod.SimpleCPUOffloadScheduler

    orig_bind_pool = S.bind_gpu_block_pool

    def bind_gpu_block_pool(self, block_pool):
        ST["pool"] = block_pool
        try:
            log("bind_pool", n_blocks=len(getattr(block_pool, "blocks", []) or []))
        except Exception:
            pass
        return orig_bind_pool(self, block_pool)

    orig_build = S.build_connector_meta

    def build_connector_meta(self, scheduler_output):
        meta = orig_build(self, scheduler_output)
        try:
            preempted = list(getattr(scheduler_output, "preempted_req_ids", []) or [])
            rec = {
                "pool_free": (ST["pool"].get_num_free_blocks()
                              if ST.get("pool") is not None else None),
                "n_reqs_sched": len(getattr(scheduler_output, "num_scheduled_tokens", {}) or {}),
                "n_tokens_sched": sum((getattr(scheduler_output, "num_scheduled_tokens", {}) or {}).values()),
                "store_event": getattr(meta, "store_event", None),
                "n_store_gpu": len(getattr(meta, "store_gpu_blocks", []) or []),
                "n_store_cpu": len(getattr(meta, "store_cpu_blocks", []) or []),
                "load_event": getattr(meta, "load_event", None),
                "n_load_gpu": len(getattr(meta, "load_gpu_blocks", []) or []),
                "need_flush": getattr(meta, "need_flush", None),
                "preempted": preempted,
                "store_gpu_head": list(getattr(meta, "store_gpu_blocks", []) or [])[:8],
            }
            if getattr(meta, "store_event", None) not in (None, -1):
                rec["store_event_counter"] = getattr(self, "_store_event_counter", None)
                rec["event_to_reqs"] = {
                    str(k): list(v) for k, v in
                    (getattr(self, "_store_event_to_reqs", {}) or {}).items()
                    if k == getattr(meta, "store_event", None)
                }
            log("build_meta", **rec)
            # INSTRUMENTED-CONSTRUCTED preemption trigger: scheduler
            # preemption is unreachable under the DSV4 hybrid/SWA geometry
            # (see ITERATIONS), so we flip the stock metadata flag once, after
            # FORCE_FLUSH_AT store events have been prepared.  Everything
            # downstream (worker.handle_preemptions -> stock
            # _flush_and_sync_all -> clear()) is stock code.
            if FORCE_FLUSH_AT > 0 and getattr(meta, "store_event", None) not in (None, -1):
                n = int(ST.get("force_store_events", 0)) + 1
                ST["force_store_events"] = n
                if n == FORCE_FLUSH_AT and not ST.get("forced_flush_done"):
                    meta.need_flush = True
                    ST["forced_flush_done"] = True
                    trel = round(time.time() - _T0, 4)
                    ST["preempts"].append({"t": trel, "forced": True})
                    rec2 = dict(rec)
                    rec2.update(step=n, inflight=len(_inflight_store_ids()))
                    log("force_flush", **rec2)
        except Exception:
            pass
        return meta

    orig_proc = S._process_store_event

    def _process_store_event(self, event_idx):
        try:
            t_reg = event_idx in getattr(self, "_store_event_to_blocks", {})
            t_ab = event_idx in getattr(self, "_abandoned_store_event_to_blocks", {})
            recent_preempt = None
            if ST["preempts"]:
                recent_preempt = round(time.time() - _T0 - ST["preempts"][-1]["t"], 4)
            d = ST["launched"].get((True, event_idx))
            log(
                "process_store_event",
                event=event_idx,
                registered=t_reg,
                abandoned=t_ab,
                launched=bool(d),
                copy_done=(True, event_idx) in ST["copy_done"],
                since_last_preempt_s=recent_preempt,
                pending_count=(getattr(self, "_store_event_pending_counts", {}) or {}).get(event_idx),
            )
        except Exception:
            pass
        return orig_proc(self, event_idx)

    orig_match = S.get_num_new_matched_tokens

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        res = orig_match(self, request, num_computed_tokens)
        try:
            log("prefix_match", req=getattr(request, "request_id", None),
                computed=num_computed_tokens, res=res,
                num_tokens=getattr(request, "num_tokens", None))
        except Exception:
            pass
        return res

    orig_compl = S._process_store_completion

    def _process_store_completion(self, event_idx, transfer, *a, **kw):
        try:
            log("store_completion", event=event_idx,
                n_gpu=len(getattr(transfer, "gpu_block_ids", ()) or ()),
                n_cpu=len(getattr(transfer, "cpu_block_ids", ()) or ()),
                gpu_head=list(getattr(transfer, "gpu_block_ids", ()) or ())[:8],
                copy_done=(True, event_idx) in ST["copy_done"],
                refcnt_after_free=_pool_refcnt(
                    ST.get("pool"),
                    list(getattr(transfer, "gpu_block_ids", ()) or ())[:8],
                ) if ST.get("pool") is not None else None)
        except Exception:
            pass
        return orig_compl(self, event_idx, transfer, *a, **kw)

    orig_rel = S._release_transfer_refs

    def _release_transfer_refs(self, transfer):
        try:
            log("release_transfer_refs",
                n_gpu=len(getattr(transfer, "gpu_block_ids", ()) or ()),
                n_cpu=len(getattr(transfer, "cpu_block_ids", ()) or ()))
        except Exception:
            pass
        return orig_rel(self, transfer)

    orig_reset = getattr(S, "reset", None)
    if orig_reset is not None:
        def reset(self, *a, **kw):
            r = orig_reset(self, *a, **kw)
            try:
                log("manager_reset", ret=r,
                    n_reg=len(getattr(self, "_store_event_to_blocks", {}) or {}),
                    n_aband=len(getattr(self, "_abandoned_store_event_to_blocks", {}) or {}))
            except Exception:
                pass
            return r
        S.reset = reset

    S.bind_gpu_block_pool = bind_gpu_block_pool
    S.build_connector_meta = build_connector_meta
    S._process_store_event = _process_store_event
    S._process_store_completion = _process_store_completion
    S._release_transfer_refs = _release_transfer_refs
    S.get_num_new_matched_tokens = get_num_new_matched_tokens


# ----------------------------------------------------------------- worker ---
def _patch_worker(wkr_mod):
    W = wkr_mod.SimpleCPUOffloadWorker

    orig_init = W.__init__

    def __init__(self, *a, **kw):
        orig_init(self, *a, **kw)
        ST["worker"] = self
        try:
            log("worker_init", cls=type(self).__name__,
                n_gpu=len(self.gpu_kv_caches or {}), n_cpu=len(self.cpu_kv_caches or {}),
                cpu_capacity=getattr(self, "cpu_capacity_bytes", None))
        except Exception:
            pass

    orig_hp = W.handle_preemptions

    def handle_preemptions(self, metadata):
        try:
            reg_store = len(self._store_events)
            reg_load = len(self._load_events)
            inflight = _inflight_store_ids()
            ST["flush_seq"] += 1
            ST["last_flush"] = {
                "seq": ST["flush_seq"],
                "registered_store": reg_store,
                "registered_load": reg_load,
                "store_hwm_pre": self._store_hwm,
                "inflight_unregistered": {str(k): v for k, v in inflight.items()},
                "pending": sorted(self._pending_store_event_indices),
                "need_flush": getattr(metadata, "need_flush", None),
            }
            log("flush_enter", **ST["last_flush"])
            if getattr(metadata, "need_flush", False):
                ST["preempt_count"] += 1
                ST["preempt_evt"].set()
            if UNPIN_ON_FLUSH and inflight and ST.get("pool") is not None:
                pool = ST["pool"]
                for b in list(inflight):
                    try:
                        pool.free_blocks([pool.blocks[b]])
                    except Exception:
                        pass
                log("unpin_on_flush", ids=sorted(inflight)[:16], n=len(inflight))
        except Exception:
            pass
        if CONTROL_DRAIN and getattr(metadata, "need_flush", False):
            t = time.time()
            deadline = t + 120
            while _inflight_store_ids() and time.time() < deadline:
                time.sleep(0.05)
            time.sleep(0.3)  # let the copy thread append the event
            log("control_drain", wait_s=round(time.time() - t, 3),
                remaining=len(_inflight_store_ids()),
                registered_store=len(self._store_events))
        r = orig_hp(self, metadata)
        try:
            log("flush_exit", seq=ST["flush_seq"],
                registered_store_after=len(self._store_events),
                store_hwm_post=self._store_hwm,
                load_hwm=self._load_hwm)
        except Exception:
            pass
        return r

    orig_flush = W._flush_and_sync_all

    def _flush_and_sync_all(self):
        try:
            log("sync_enter", n_store=len(self._store_events),
                n_load=len(self._load_events),
                store_idxs=[i for i, _ in list(self._store_events)[:16]],
                load_idxs=[i for i, _ in list(self._load_events)[:16]],
                store_hwm=self._store_hwm)
        except Exception:
            pass
        t = time.time()
        r = orig_flush(self)
        try:
            log("sync_exit", n_store_after=len(self._store_events),
                store_hwm=self._store_hwm, dur_s=round(time.time() - t, 4))
        except Exception:
            pass
        return r

    orig_bind = W.bind_connector_metadata

    def bind_connector_metadata(self, metadata):
        try:
            log("bind_meta", store_event=getattr(metadata, "store_event", None),
                load_event=getattr(metadata, "load_event", None),
                n_store_gpu=len(getattr(metadata, "store_gpu_blocks", []) or []),
                n_load_gpu=len(getattr(metadata, "load_gpu_blocks", []) or []),
                need_flush=getattr(metadata, "need_flush", None))
        except Exception:
            pass
        return orig_bind(self, metadata)

    W.__init__ = __init__
    W.handle_preemptions = handle_preemptions
    W._flush_and_sync_all = _flush_and_sync_all
    W.bind_connector_metadata = bind_connector_metadata


# ------------------------------------------------------------ copy backend ---
def _wrap_launch(cls):
    orig_launch = cls.launch_copy

    def launch_copy(self, src_blocks, dst_blocks, is_store, event_idx, events_list,
                    wait_event=None):
        try:
            dg = None
            if DIGEST and is_store:
                dg, _, _ = _digest(_tensors("gpu"), src_blocks)
            ST["launched"][(bool(is_store), event_idx)] = {
                "is_store": bool(is_store),
                "idx": event_idx,
                "src": list(src_blocks),
                "dst": list(dst_blocks),
                "ts": time.time() - _T0,
                "digest_launch": dg,
            }
            ST["qorder"].append((bool(is_store), event_idx))
            if is_store and BLOCK_UNTIL_FLUSH and not (
                    FORCE_FLUSH_AT > 0 and ST.get("preempt_count", 0) > 0):
                # wait for a preemption flush that happens AFTER this launch.
                # One-shot when FORCE_FLUSH_AT is used (preempt_count>0 in the
                # worker process means the forced flush already happened):
                # copies launched after it would otherwise wait forever.
                ST["preempt_evt"].clear()
            if is_store and SIGNAL_DIR:
                try:
                    with open(os.path.join(SIGNAL_DIR, "store_launched.flag"), "a") as fh:
                        fh.write(f"{time.time() - _T0} {event_idx}\n")
                except Exception:
                    pass
            log("launch_copy", is_store=bool(is_store), idx=event_idx,
                n_src=len(src_blocks), n_dst=len(dst_blocks),
                src_head=list(src_blocks)[:8], dst_head=list(dst_blocks)[:8],
                events_list_len=len(events_list), digest_launch=dg)
        except Exception:
            pass
        r = orig_launch(self, src_blocks, dst_blocks, is_store, event_idx,
                        events_list, wait_event)
        if UNPIN_ON_LAUNCH and is_store and ST.get("pool") is not None:
            pool = ST["pool"]
            try:
                pool.free_blocks([pool.blocks[b] for b in src_blocks])
                log("unpin_on_launch", idx=event_idx, n=len(src_blocks),
                    refcnt={str(b): pool.blocks[b].ref_cnt
                            for b in list(src_blocks)[:16]})
            except Exception as exc:  # noqa: BLE001
                log("unpin_on_launch_failed", err=f"{type(exc).__name__}: {exc}")
        return r

    cls.launch_copy = launch_copy


def _patch_copy_backend(core_cb, asc_cb):
    for B in (core_cb.DmaCopyBackend, asc_cb.NPUDmaCopyBackend):
        _wrap_launch(B)

    # module-global copy shim used by the Ascend copy loop
    orig_cb = asc_cb.copy_blocks

    def copy_blocks(src_blocks, dst_blocks, params):
        key = None
        try:
            key = ST["qorder"].pop(0) if ST["qorder"] else None
        except Exception:
            key = None
        is_store = bool(key[0]) if key else None
        do_delay = bool(is_store) and DELAY_S > 0
        pre = post = src_post = None
        nbytes = 0
        err = None
        if DIGEST and is_store:
            pre, nbytes, err = _digest(_tensors("gpu"), src_blocks)
        t0 = time.time()
        gated = False
        if is_store and BLOCK_UNTIL_FLUSH:
            log("wait_preempt_flush", idx=(key[1] if key else None),
                n_src=len(src_blocks), digest_pre=pre,
                preempts_so_far=ST["preempt_count"])
            got = ST["preempt_evt"].wait(BLOCK_TIMEOUT_S)
            gated = True
            if DELAY_S > 0:
                time.sleep(DELAY_S)
            log("wait_preempt_flush_done", idx=(key[1] if key else None),
                got=got, wait_s=round(time.time() - t0, 3),
                preempts_so_far=ST["preempt_count"])
        elif do_delay:
            log("dma_delay_enter", idx=(key[1] if key else None), delay_s=DELAY_S,
                n_src=len(src_blocks), digest_pre=pre)
            time.sleep(DELAY_S)
        try:
            r = orig_cb(src_blocks, dst_blocks, params)
        finally:
            dt = time.time() - t0
        if DIGEST and is_store:
            post, _, err2 = _digest(_tensors("cpu"), dst_blocks)
            src_post, _, err3 = _digest(_tensors("gpu"), src_blocks)
            err = err or err2 or err3
        dg0 = None
        marker_frac = {}
        try:
            dg0 = (ST["launched"].get(key) or {}).get("digest_launch")
            reused = ST.get("reused_ids") or set()
            if MARK_ON_REUSE and reused:
                cpu_t = _tensors("cpu")
                for p, sb in enumerate(list(src_blocks)):
                    if sb in reused and p < len(dst_blocks):
                        marker_frac[str(dst_blocks[p])] = _marker_frac(cpu_t, dst_blocks[p])
        except Exception:
            pass
        rec = {
            "is_store": is_store,
            "idx": (key[1] if key else None),
            "digest_launch": dg0,
            "pristine_changed_before_copy": (None if dg0 is None or pre is None
                                             else dg0 != pre),
            "cpu_matches_launch": (None if dg0 is None or post is None
                                   else dg0 == post),
            "delayed": do_delay or gated,
            "gated": gated,
            "delay_s": DELAY_S if (do_delay or gated) else 0,
            "dur_s": round(dt, 4),
            "n_src": len(src_blocks),
            "digest_pre": pre,
            "digest_cpu_post": post,
            "digest_src_post": src_post,
            "src_changed_during_dma": (None if pre is None else pre != src_post),
            "cpu_matches_pristine": (None if pre is None else pre == post),
            "digest_bytes": nbytes,
            "digest_err": err,
            "src_head": list(src_blocks)[:8],
            "reused_src": sorted(set(src_blocks) & (ST.get("reused_ids") or set()))[:16],
            "reused_dst_marker_frac": marker_frac,
        }
        try:
            if key:
                ST["copy_done"][key] = time.time() - _T0
            ST["copies"].append(rec)
            log("copy_done", **rec)
            if do_delay:
                log("dma_delay_exit", idx=rec["idx"])
        except Exception:
            pass
        return r

    asc_cb.copy_blocks = copy_blocks


# ------------------------------------------------------------- BlockPool ---
def _patch_block_pool(BlockPool):
    orig_new = BlockPool.get_new_blocks

    def get_new_blocks(self, num_blocks):
        blocks = orig_new(self, num_blocks)
        try:
            if ST.get("pool") is not None and self is ST["pool"]:
                inflight = _inflight_store_ids()
                ids = [b.block_id for b in blocks]
                hit = sorted(set(ids) & set(inflight))
                if hit:
                    rec = {
                        "n": num_blocks,
                        "ids": ids[:16],
                        "inflight_hit": hit[:16],
                        "refcnt_hit": _pool_refcnt(self, hit),
                        "inflight_events": {str(b): inflight[b] for b in hit[:16]},
                    }
                    ST["reuse"].append(rec)
                    ST["reused_ids"].update(hit)
                    log("gpu_block_realloc_inflight", **rec)
                    if MARK_ON_REUSE:
                        tensors = _tensors("gpu") or []
                        for t in tensors:
                            for b in hit:
                                try:
                                    if b < int(t.shape[0]):
                                        t[b].fill_(0x5A)
                                except Exception:
                                    pass
                        log("mark_on_reuse", ids=hit[:16], n=len(hit))
        except Exception:
            pass
        return blocks

    BlockPool.get_new_blocks = get_new_blocks

    orig_free = BlockPool.free_blocks

    def free_blocks(self, blocks):
        try:
            if ST.get("pool") is not None and self is ST["pool"]:
                bl = list(blocks)
                log("pool_free_blocks", n=len(bl),
                    ids=[b.block_id for b in bl][:16],
                    refs=[b.ref_cnt for b in bl][:16],
                    free_before=self.get_num_free_blocks())
            out = orig_free(self, blocks)
            if ST.get("pool") is not None and self is ST["pool"]:
                log("pool_free_done", free_after=self.get_num_free_blocks())
            return out
        except Exception:  # noqa: BLE001
            return orig_free(self, blocks)

    BlockPool.free_blocks = free_blocks


# ------------------------------------------------------------- scheduler ---
def _patch_scheduler(Scheduler):
    orig = getattr(Scheduler, "_preempt_request", None)
    if orig is None:
        log("no_preempt_hook")
        return

    def _preempt_request(self, request, *a, **kw):
        try:
            rec = {
                "req": getattr(request, "request_id", None),
                "num_tokens": getattr(request, "num_tokens", None),
                "t": time.time() - _T0,
            }
            ST["preempts"].append(rec)
            log("preempt", mode=(a[0] if a else None), **rec)
        except Exception:
            pass
        return orig(self, request, *a, **kw)

    Scheduler._preempt_request = _preempt_request


# ------------------------------------------------------------ kv manager ---
def _patch_kv_cache_manager():
    """Count allocate_slots() failures (the precondition for preemption)."""
    try:
        from vllm.v1.core.kv_cache_manager import KVCacheManager
    except Exception as exc:  # noqa: BLE001
        log("no_alloc_hook", err=f"{type(exc).__name__}: {exc}")
        return
    orig = KVCacheManager.allocate_slots

    def allocate_slots(self, request, num_new_tokens, *a, **kw):
        out = orig(self, request, num_new_tokens, *a, **kw)
        if out is None:
            try:
                pool = getattr(self.coordinator, "block_pool", None)
                log("alloc_fail",
                    req=getattr(request, "request_id", None),
                    num_new_tokens=num_new_tokens,
                    pool_free=(pool.get_num_free_blocks() if pool is not None else None),
                    pool_n=(len(pool.blocks) if pool is not None else None),
                    num_computed=getattr(request, "num_computed_tokens", None),
                    num_tokens=getattr(request, "num_tokens", None))
            except Exception:  # noqa: BLE001
                pass
        return out

    KVCacheManager.allocate_slots = allocate_slots
