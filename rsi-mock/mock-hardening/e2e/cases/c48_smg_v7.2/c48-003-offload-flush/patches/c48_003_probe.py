"""C48-003 read-only probe: SimpleCPUOffload store-vs-preemption-flush race.

WHAT THIS DOES (read-only wrappers, emit JSONL):
  * worker.bind_connector_metadata / get_finished / handle_preemptions /
    _flush_and_sync_all  -> timeline of launches, preemption, flush window.
  * NPUDmaCopyBackend.launch_copy + module copy_blocks -> per-job
    launch/exec timeline; optional timing amplification (R57_DELAY_S) and
    a deterministic hold-until-flush (R57_HOLD_UNTIL_FLUSH) [INSTRUMENTED].
  * SimpleCPUOffloadScheduler._prepare_eager_store_specs -> which GPU blocks
    are scheduled for D2H store (tracked set).
  * BlockPool.touch / free_blocks / get_new_blocks -> ref_cnt trace of
    tracked (store-source) blocks, to see whether they are freed/reused.

ONE constructed non-read-only knob (control group only, marked
INSTRUMENTED-CONSTRUCTED): R57_DRAIN_BEFORE_FLUSH=1 makes the flush wait
until every launched store job has finished copying (a host-side FIFO
barrier equivalent), to prove the gap is exactly the missing barrier.

Env:
  MOCK_C48_003_PROBE=1        enable
  MOCK_C48_003_LOG=<path>     JSONL output (default /w/evidence/c48_003.jsonl)
  R57_DELAY_S=<float>         sleep inside copy leaf (timing amplifier)
  R57_HOLD_UNTIL_FLUSH=1      hold store copies until a flush happens (cap 60s)
  R57_DRAIN_BEFORE_FLUSH=1    INSTRUMENTED-CONSTRUCTED drain barrier
  R57_DIGEST=1                compute src/dst block digests (default on for stores)
"""
from __future__ import annotations

import functools
import importlib
import importlib.abc
import importlib.machinery
import json
import os
import sys
import threading
import time
import traceback
import zlib

_LOCK = threading.RLock()
_T0 = time.time()

# ---- registries ---------------------------------------------------------
_GPU_CACHES: dict = {}
_CPU_CACHES: dict = {}
_NUM_GPU_BLOCKS = None
_NUM_CPU_BLOCKS = None
_TRACKED: set[int] = set()           # store-source GPU block ids (scheduler side)
_LAUNCH_FIFO: list[dict] = []        # launch order == copy-exec order (single thread)
_JOBS: dict[int, dict] = {}          # event_idx -> job record
_FLUSH_EVENT = threading.Event()     # set after first flush returns
_COPY_DONE_EVENT = threading.Event()  # set when no store copy is executing

_LOG_PATH = os.environ.get("MOCK_C48_003_LOG", "/w/evidence/c48_003.jsonl")
_PID = os.getpid()


def _now() -> float:
    return round(time.time() - _T0, 6)


def _log(**kw) -> None:
    rec = {"t": _now(), "wall": round(time.time(), 6), "pid": _PID,
           "thread": threading.current_thread().name}
    rec.update(kw)
    try:
        with _LOCK:
            d = os.path.dirname(_LOG_PATH)
            if d:
                os.makedirs(d, exist_ok=True)
            with open(_LOG_PATH, "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
    except Exception:
        pass


def _digest_blocks(caches: dict, block_ids) -> str:
    """CRC32 over the block slice for every cache tensor (read-only)."""
    try:
        import torch  # noqa: F401
        h = 0
        ids = list(block_ids)[:1]  # first block only: bounds cost
        for b in ids:
            for _k, c in caches.items():
                try:
                    if b < c.shape[0]:
                        arr = c[b]
                        h = zlib.crc32(bytes(arr.detach().cpu().numpy().tobytes()), h)
                except Exception:
                    continue
        return "%08x" % (h & 0xFFFFFFFF)
    except Exception:
        return "na"


# ---- patchers -----------------------------------------------------------
def _patch_worker(mod) -> None:
    W = mod.SimpleCPUOffloadWorker
    if getattr(W, "_c48_003", False):
        return

    orig_register = W.register_kv_caches

    @functools.wraps(orig_register)
    def register_kv_caches(self, kv_caches):
        r = orig_register(self, kv_caches)
        global _NUM_GPU_BLOCKS, _NUM_CPU_BLOCKS
        try:
            _GPU_CACHES.clear(); _GPU_CACHES.update(dict(self.gpu_kv_caches))
            _CPU_CACHES.clear(); _CPU_CACHES.update(dict(self.cpu_kv_caches))
            _NUM_GPU_BLOCKS = int(self.kv_cache_config.num_blocks)
            _NUM_CPU_BLOCKS = int(self.num_cpu_blocks)
        except Exception:
            _log(ev="register_stash_err", err=traceback.format_exc(limit=2))
        keys = list(self.gpu_kv_caches.keys()) if hasattr(self, "gpu_kv_caches") else []
        _log(ev="register_kv_caches", n_gpu_caches=len(keys), gpu_keys=keys[:6],
             num_gpu_blocks=_NUM_GPU_BLOCKS, num_cpu_blocks=_NUM_CPU_BLOCKS)
        return r

    orig_bind = W.bind_connector_metadata

    @functools.wraps(orig_bind)
    def bind_connector_metadata(self, metadata):
        r = orig_bind(self, metadata)
        try:
            _log(ev="bind_meta",
                 need_flush=bool(getattr(metadata, "need_flush", False)),
                 n_pending_stores=len(getattr(self, "_pending_stores", {}) or {}),
                 pending_event_idx=sorted(getattr(self, "_pending_store_event_indices", set()) or set()),
                 n_pending_loads=len(getattr(self, "_pending_loads", {}) or {}))
        except Exception:
            pass
        return r

    orig_gf = W.get_finished

    @functools.wraps(orig_gf)
    def get_finished(self, finished_req_ids, *a, **kw):
        t0 = _now()
        # which jobs exist right before launch
        _log(ev="get_finished_enter", t=t0,
             n_pending_stores=len(getattr(self, "_pending_stores", {}) or {}),
             store_events_pub=len(getattr(self, "_store_events", []) or []))
        r = orig_gf(self, finished_req_ids, *a, **kw)
        _log(ev="get_finished_exit", ret=str(r)[:200],
             store_events_pub=len(getattr(self, "_store_events", []) or []))
        return r

    orig_hp = W.handle_preemptions

    @functools.wraps(orig_hp)
    def handle_preemptions(self, metadata):
        need_flush = bool(getattr(metadata, "need_flush", False))
        with _LOCK:
            inflight = [dict(ev=e, st=j.get("src_digest"), done=j.get("copy_end"),
                             is_store=j.get("is_store"))
                        for e, j in _JOBS.items()
                        if not j.get("copy_end") and j.get("launched")]
        backend = getattr(self, "_backend", None)
        q = None
        try:
            q = backend._queue.qsize()
        except Exception:
            pass
        _log(ev="preempt_enter", need_flush=need_flush,
             store_events_pub=[e for e, _ in (getattr(self, "_store_events", []) or [])],
             backend_qsize=q, in_flight_stores=inflight,
             n_in_flight_store=sum(1 for x in inflight if x["is_store"]))
        r = orig_hp(self, metadata)
        _log(ev="preempt_exit", need_flush=need_flush)
        return r

    orig_flush = W._flush_and_sync_all

    @functools.wraps(orig_flush)
    def _flush_and_sync_all(self):
        t0 = _now()
        pub = [e for e, _ in (getattr(self, "_store_events", []) or [])]
        with _LOCK:
            inflight = [e for e, j in _JOBS.items()
                        if j.get("launched") and j.get("is_store") and not j.get("copy_end")]
        _log(ev="flush_enter", t=t0, store_events_pub=pub,
             in_flight_stores=inflight)
        if os.environ.get("R57_DRAIN_BEFORE_FLUSH", "0") == "1":
            # INSTRUMENTED-CONSTRUCTED: host-side FIFO barrier equivalent.
            deadline = time.time() + 30.0
            while time.time() < deadline:
                with _LOCK:
                    pend = [e for e, j in _JOBS.items()
                            if j.get("launched") and j.get("is_store") and not j.get("copy_end")]
                if not pend:
                    break
                time.sleep(0.005)
            _log(ev="drain_constructed_done", remaining=pend if 'pend' in dir() else [])
        r = orig_flush(self)
        t1 = _now()
        _FLUSH_EVENT.set()
        _log(ev="flush_exit", t=t1, dur=round(t1 - t0, 6),
             store_events_pub_after=len(getattr(self, "_store_events", []) or []),
             in_flight_stores_at_exit=inflight,
             flush_returned_before_copy_done=len(inflight) > 0)
        return r

    W.register_kv_caches = register_kv_caches
    W.bind_connector_metadata = bind_connector_metadata
    W.get_finished = get_finished
    W.handle_preemptions = handle_preemptions
    W._flush_and_sync_all = _flush_and_sync_all
    W._c48_003 = True
    _log(ev="worker_patched")


def _patch_backend(mod) -> None:
    B = mod.NPUDmaCopyBackend
    if getattr(B, "_c48_003", False):
        return
    orig_launch = B.launch_copy

    @functools.wraps(orig_launch)
    def launch_copy(self, src_blocks, dst_blocks, is_store, event_idx,
                    events_list, wait_event=None):
        delay = float(os.environ.get("R57_DELAY_S", "0") or 0)
        rec = {"event_idx": int(event_idx), "is_store": bool(is_store),
               "n_blocks": len(src_blocks), "src": list(src_blocks)[:8],
               "dst": list(dst_blocks)[:8], "t_launch": _now(),
               "launched": True, "copy_start": None, "copy_end": None}
        if is_store and os.environ.get("R57_DIGEST", "1") != "0":
            rec["src_digest_launch"] = _digest_blocks(_GPU_CACHES, src_blocks)
        with _LOCK:
            _JOBS[rec["event_idx"]] = rec
            _LAUNCH_FIFO.append(rec)
        _log(ev="launch", **{k: rec[k] for k in
                             ("event_idx", "is_store", "n_blocks", "src", "dst",
                              "t_launch", "src_digest_launch") if k in rec})
        return orig_launch(self, src_blocks, dst_blocks, is_store, event_idx,
                           events_list, wait_event)

    # module-level leaf copy_blocks (used for BOTH loads and stores, FIFO order)
    orig_leaf = getattr(mod, "copy_blocks", None)

    def copy_blocks_leaf(src_blocks, dst_blocks, params):
        rec = None
        with _LOCK:
            if _LAUNCH_FIFO:
                rec = _LAUNCH_FIFO.pop(0)
        if rec is None:
            return orig_leaf(src_blocks, dst_blocks, params)
        t0 = _now()
        rec["copy_start"] = t0
        if rec.get("is_store") and os.environ.get("R57_DIGEST", "1") != "0":
            rec["src_digest_copy"] = _digest_blocks(_GPU_CACHES, src_blocks)
        _log(ev="copy_start", event_idx=rec["event_idx"], is_store=rec["is_store"],
             n_blocks=len(src_blocks), t=t0,
             src_digest=rec.get("src_digest_copy"),
             src_digest_launch=rec.get("src_digest_launch"))
        # ---- timing amplification / deterministic hold (INSTRUMENTED) ----
        delay = float(os.environ.get("R57_DELAY_S", "0") or 0)
        if delay > 0:
            time.sleep(delay)
        if rec.get("is_store") and os.environ.get("R57_HOLD_UNTIL_FLUSH", "0") == "1":
            _FLUSH_EVENT.wait(timeout=60.0)
        try:
            ret = orig_leaf(src_blocks, dst_blocks, params)
        finally:
            t1 = _now()
            rec["copy_end"] = t1
            if rec.get("is_store") and os.environ.get("R57_DIGEST", "1") != "0":
                rec["dst_digest_copy"] = _digest_blocks(_CPU_CACHES, dst_blocks)
                rec["src_digest_copy_end"] = _digest_blocks(_GPU_CACHES, src_blocks)
            _log(ev="copy_end", event_idx=rec["event_idx"], is_store=rec["is_store"],
                 t=t1, dur=round(t1 - t0, 6),
                 src_digest_copy=rec.get("src_digest_copy"),
                 src_digest_copy_end=rec.get("src_digest_copy_end"),
                 src_digest_launch=rec.get("src_digest_launch"),
                 dst_digest=rec.get("dst_digest_copy"))
            with _LOCK:
                if not any(j.get("is_store") and not j.get("copy_end") for j in _JOBS.values()):
                    _COPY_DONE_EVENT.set()
        return ret

    B.launch_copy = launch_copy
    if orig_leaf is not None:
        mod.copy_blocks = copy_blocks_leaf
    B._c48_003 = True
    _log(ev="backend_patched", has_leaf=orig_leaf is not None)


def _patch_manager(mod) -> None:
    M = getattr(mod, "SimpleCPUOffloadScheduler", None)
    if M is None or getattr(M, "_c48_003", False):
        return
    orig = getattr(M, "_prepare_eager_store_specs", None)
    if orig is None:
        return

    @functools.wraps(orig)
    def _prepare_eager_store_specs(self, *a, **kw):
        r = orig(self, *a, **kw)
        try:
            # returns (merged_gpu_block_ids, merged_cpu_block_ids, req_ids)
            if isinstance(r, tuple) and len(r) == 3:
                gpu_ids, cpu_ids, req_ids = r
                if gpu_ids:
                    _TRACKED.update(int(b) for b in gpu_ids)
                    _log(ev="store_scheduled", req_ids=list(req_ids)[:8],
                         n=len(gpu_ids), gpu=list(gpu_ids)[:16],
                         cpu=list(cpu_ids)[:16])
        except Exception:
            _log(ev="prepare_store_err", err=traceback.format_exc(limit=2))
        return r

    orig_comp = getattr(M, "_process_store_completion", None)

    def _process_store_completion(self, gpu_block_ids, cpu_block_ids):
        r = orig_comp(self, gpu_block_ids, cpu_block_ids)
        try:
            _log(ev="store_complete", gpu=list(gpu_block_ids)[:16],
                 cpu=list(cpu_block_ids)[:16])
        except Exception:
            pass
        return r

    _prepare_eager_store_specs.__wrapped_name__ = "_prepare_eager_store_specs"
    setattr(M, "_prepare_eager_store_specs", _prepare_eager_store_specs)
    if orig_comp is not None:
        setattr(M, "_process_store_completion", _process_store_completion)
    M._c48_003 = True
    _log(ev="manager_patched", has_completion=orig_comp is not None)


def _patch_blockpool(mod) -> None:
    BP = getattr(mod, "BlockPool", None)
    if BP is None or getattr(BP, "_c48_003", False):
        return
    for name in ("touch", "free_blocks", "get_new_blocks"):
        orig = getattr(BP, name, None)
        if orig is None:
            continue

        def make(orig, name):
            @functools.wraps(orig)
            def wrapper(self, blocks, *a, **kw):
                if name == "get_new_blocks":
                    r = orig(self, blocks, *a, **kw)
                    try:
                        hit = [b for b in r if getattr(b, "block_id", None) in _TRACKED]
                        if hit:
                            _log(ev="bp_get_new_tracked",
                                 blk=[(b.block_id, b.ref_cnt) for b in hit])
                    except Exception:
                        pass
                    return r
                r = orig(self, blocks, *a, **kw)
                try:
                    ids = [getattr(b, "block_id", None) for b in (blocks or [])]
                    hit = [b for b in (blocks or []) if getattr(b, "block_id", None) in _TRACKED]
                    if hit:
                        _log(ev=f"bp_{name}_tracked",
                             blk=[(b.block_id, b.ref_cnt) for b in hit])
                except Exception:
                    pass
                return r
            return wrapper
        setattr(BP, name, make(orig, name))
    BP._c48_003 = True
    _log(ev="blockpool_patched")


_TARGETS = {
    "vllm.v1.simple_kv_offload.worker": _patch_worker,
    "vllm_ascend.simple_kv_offload.copy_backend": _patch_backend,
    "vllm.v1.simple_kv_offload.manager": _patch_manager,
    "vllm.v1.core.block_pool": _patch_blockpool,
}


class _Loader(importlib.abc.Loader):
    def __init__(self, orig, patch):
        self.orig = orig
        self.patch = patch

    def create_module(self, spec):
        return self.orig.create_module(spec)

    def exec_module(self, module):
        self.orig.exec_module(module)
        try:
            self.patch(module)
        except Exception:
            _log(ev="patch_error", target=module.__name__,
                 err=traceback.format_exc())


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        patch = _TARGETS.get(fullname)
        if patch is None:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _Loader(spec.loader, patch)
        return spec


def install() -> None:
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
    _log(ev="installed", targets=list(_TARGETS),
         delay_s=os.environ.get("R57_DELAY_S"),
         hold=os.environ.get("R57_HOLD_UNTIL_FLUSH"),
         drain=os.environ.get("R57_DRAIN_BEFORE_FLUSH"))
    # patch any already-imported targets
    for name, patch in _TARGETS.items():
        mod = sys.modules.get(name)
        if mod is not None:
            try:
                patch(mod)
            except Exception:
                _log(ev="patch_live_error", target=name, err=traceback.format_exc())
