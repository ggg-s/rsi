"""R11 E2E probe: KV block-transfer *content* consistency, load side (H2D).

Read-only instrumentation placed at the IO leaf.  It wraps (does not edit):
  * ``vllm.v1.simple_kv_offload.worker.SimpleCPUOffloadWorker.__init__``
    (we need the live ``gpu_kv_caches`` / ``cpu_kv_caches`` int8 block views)
  * ``...simple_kv_offload.copy_backend.NPUDmaCopyBackend.launch_copy``
    (records the per-event src/dst pool-block-id lists, in launch order)
  * ``vllm_ascend.simple_kv_offload.copy_backend.copy_blocks``
    (the single batched-DMA leaf; this is where bytes actually move)
  * ``...simple_kv_offload.manager.SimpleCPUOffloadScheduler.get_num_new_matched_tokens``
    (the CPU-prefix-hit decision -> tells us whether a load can even happen)
  * ``...manager.SimpleCPUOffloadScheduler.build_connector_meta`` (load/store lists)

Nothing under /vllm-workspace is modified; the only writes are
``$R11_OUT`` (jsonl, under /work) plus the deliberate 0x5A marker bytes
written into the *CPU source block* of a load right before the DMA leaf
runs -- that marker is what makes content provenance observable at all
(the mock KV pool is all-zero, so pristine digests are not discriminative).

Record kinds
------------
probe_installed / worker_init / bind_meta / build_meta / prefix_match /
launch_copy / copy_done (dir=store|load) / finalize.

Env knobs (all optional):
  R11_OUT              jsonl path                        (default /work/logs/r11.jsonl)
  R11_DIGEST           0/1 sha1 over the moved bytes     (default 1)
  R11_DIGEST_CAP       per-event block cap for the extra
                       per-block map / first-diff work   (default 8)
  R11_DELAY_S          sleep inside the DMA leaf (ms-scale determinism) (default 0)
  R11_MARK_ON_LOAD     0/1 write marker into CPU src before H2D copy    (default 0)
  R11_MARK_BYTE        marker byte, int() accepts 0x..  (default 0x5A)
  R11_MARK_STORE       0/1 write marker into GPU src before D2H copy    (default 0)
  R11_FLIP_AFTER_LOAD  bytes to XOR (0x01) in GPU dst after the H2D copy (default 0)
  R11_FLIP_AT_OFFSET   byte offset (inside first compared block)        (default 0)
  R11_VERBOSE          0/1 one log line per launch                      (default 1)
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time

_OUT = os.environ.get("R11_OUT", "/work/logs/r11.jsonl")
_DIGEST = os.environ.get("R11_DIGEST", "1") == "1"
_DIGEST_CAP = int(os.environ.get("R11_DIGEST_CAP", "8"))
_DELAY_S = float(os.environ.get("R11_DELAY_S", "0"))
_MARK_ON_LOAD = os.environ.get("R11_MARK_ON_LOAD", "0") == "1"
_MARK_STORE = os.environ.get("R11_MARK_STORE", "0") == "1"
_MARK_BYTE = int(os.environ.get("R11_MARK_BYTE", "0x5A"), 0)
_FLIP_AFTER_LOAD = int(os.environ.get("R11_FLIP_AFTER_LOAD", "0"))
_FLIP_AT = int(os.environ.get("R11_FLIP_AT_OFFSET", "0"))
_VERBOSE = os.environ.get("R11_VERBOSE", "1") == "1"

_LOCK = threading.Lock()
ST: dict = {
    "pid": os.getpid(),
    "worker": None,
    "qorder": [],        # [(is_store, event_idx), ...] launch FIFO
    "launched": {},      # (is_store, event_idx) -> launch record
    "done": {},          # (is_store, event_idx) -> copy_done record
    "n_store": 0,
    "n_load": 0,
    "load_seen": threading.Event(),
    "store_done_seen": threading.Event(),
    "wrapped": [],
}


def rec(rec_dict: dict) -> None:
    try:
        rec_dict.setdefault("t", round(time.time(), 3))
        rec_dict.setdefault("pid", os.getpid())
        line = json.dumps(rec_dict, separators=(",", ":"), default=str)
        with _LOCK:
            with open(_OUT, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
    except Exception:  # noqa: BLE001 - instrumentation must never break the run
        pass


# ----------------------------------------------------------------------------
# byte helpers (all operate on the int8 [num_blocks, page_bytes] block views)
# ----------------------------------------------------------------------------
def _kv_pairs():
    """[(name, cpu_t, gpu_t)] in the worker's own key order."""
    w = ST.get("worker")
    if w is None:
        return None
    g = getattr(w, "gpu_kv_caches", None) or {}
    c = getattr(w, "cpu_kv_caches", None) or {}
    keys = [k for k in g.keys() if k in c]
    if not keys:
        return None
    return [(k, c[k], g[k]) for k in keys]


def _t(which: int, cpu_t, gpu_t):
    return cpu_t if which == 0 else gpu_t


def _block_view(t, b: int):
    """uint8 memoryview of block ``b`` of int8 tensor ``t`` (or None)."""
    try:
        nb = int(t.shape[0])
        if b < 0 or b >= nb:
            return None
        v = t[b]
        import numpy as np

        arr = v.detach().cpu().numpy()
        return memoryview(np.ascontiguousarray(arr)).cast("B")
    except Exception:  # noqa: BLE001
        return None


def _sha(which: int, blocks, cap: int | None = None):
    """Streaming sha1 over (all tensors) x (block ids).  Returns (hex, nbytes)."""
    pairs = _kv_pairs()
    if pairs is None:
        return None, 0
    if cap is not None:
        blocks = list(blocks)[:cap]
    h = hashlib.sha1()
    n = 0
    for _name, c, g in pairs:
        t = _t(which, c, g)
        for b in blocks:
            mv = _block_view(t, int(b))
            if mv is None:
                continue
            h.update(mv)
            n += mv.nbytes
    return h.hexdigest(), n


def _per_block_sha(which: int, blocks):
    pairs = _kv_pairs()
    if pairs is None:
        return []
    out = []
    for b in blocks:
        h = hashlib.sha1()
        n = 0
        for _name, c, g in pairs:
            mv = _block_view(_t(which, c, g), int(b))
            if mv is None:
                continue
            h.update(mv)
            n += mv.nbytes
        out.append({"blk": int(b), "sha": h.hexdigest(), "nbytes": n})
    return out


def _block_bytes(which: int, b: int) -> bytes:
    pairs = _kv_pairs()
    if pairs is None:
        return b""
    chunks = []
    for _name, c, g in pairs:
        mv = _block_view(_t(which, c, g), int(b))
        if mv is not None:
            chunks.append(bytes(mv))
    return b"".join(chunks)


def _count_byte(which: int, blocks, byte: int, cap: int | None = None):
    """Fraction (and per-block fracs) of ``byte`` across the given block set."""
    pairs = _kv_pairs()
    if pairs is None:
        return None, None
    if cap is not None:
        blocks = list(blocks)[:cap]
    per = []
    tot_c = tot_n = 0
    for b in blocks:
        cb = nb = 0
        for _name, c, g in pairs:
            mv = _block_view(_t(which, c, g), int(b))
            if mv is None:
                continue
            bs = bytes(mv)
            cb += bs.count(byte)
            nb += len(bs)
        if nb:
            per.append({"blk": int(b), "frac": round(cb / nb, 6), "nbytes": nb})
        tot_c += cb
        tot_n += nb
    return (round(tot_c / tot_n, 6) if tot_n else None), per


def _fill_blocks(which: int, blocks, byte: int) -> int:
    """Overwrite every byte of the given block set with ``byte``."""
    pairs = _kv_pairs()
    if pairs is None:
        return 0
    n = 0
    for _name, c, g in pairs:
        t = _t(which, c, g)
        nb = int(t.shape[0])
        for b in blocks:
            b = int(b)
            if 0 <= b < nb:
                t[b].fill_(byte)
                n += 1
    return n


def _flip_byte(which: int, b: int, off: int) -> bool:
    """XOR 0x01 into one byte of block ``b`` (first tensor that has it)."""
    pairs = _kv_pairs()
    if pairs is None:
        return False
    import numpy as np

    for _name, c, g in pairs:
        t = _t(which, c, g)
        nb = int(t.shape[0])
        if not (0 <= int(b) < nb):
            continue
        arr = t[int(b)].detach().cpu().numpy()
        u = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
        if off < 0 or off >= u.size:
            return False
        u[off] ^= 0x01
        return True
    return False


def _first_diff(a: bytes, b: bytes):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    if len(a) != len(b):
        return n
    return None


# ----------------------------------------------------------------------------
# wrappers
# ----------------------------------------------------------------------------
def _wrap_worker():
    import vllm.v1.simple_kv_offload.worker as W

    cls = W.SimpleCPUOffloadWorker
    orig = cls.__init__

    def patched(self, *a, **kw):
        orig(self, *a, **kw)
        try:
            ST["worker"] = self
            rec({
                "kind": "worker_init",
                "n_gpu_tensors": len(getattr(self, "gpu_kv_caches", {}) or {}),
                "num_cpu_blocks": int(getattr(self, "num_cpu_blocks", 0) or 0),
                "cpu_gb": round(float(getattr(self, "cpu_capacity_bytes", 0) or 0) / (1024 ** 3), 3),
            })
        except Exception as exc:  # noqa: BLE001
            rec({"kind": "worker_init_error", "err": repr(exc)})

    cls.__init__ = patched
    ST["wrapped"].append("worker.__init__")

    # bind_connector_metadata on the worker shows, per step, whether the engine
    # actually received load_gpu_blocks (the precondition for an H2D DMA).
    orig_bind = getattr(cls, "bind_connector_metadata", None)
    if orig_bind is not None:
        def bind_patched(self, metadata):
            try:
                rec({
                    "kind": "worker_bind_meta",
                    "n_store_gpu": len(getattr(metadata, "store_gpu_blocks", []) or []),
                    "n_load_gpu": len(getattr(metadata, "load_gpu_blocks", []) or []),
                    "store_event": getattr(metadata, "store_event", None),
                    "load_event": getattr(metadata, "load_event", None),
                    "need_flush": getattr(metadata, "need_flush", None),
                })
            except Exception as exc:  # noqa: BLE001
                rec({"kind": "worker_bind_error", "err": repr(exc)})
            return orig_bind(self, metadata)

        cls.bind_connector_metadata = bind_patched
        ST["wrapped"].append("worker.bind_connector_metadata")


def _wrap_launch():
    import vllm.v1.simple_kv_offload.copy_backend as C
    import vllm_ascend.simple_kv_offload.copy_backend as AC

    # The worker instantiates the *platform* backend (ascend NPU DMA), so wrap
    # that class; the core one is kept as a fallback for other platforms.
    cls = getattr(AC, "NPUDmaCopyBackend", None) \
        or getattr(C, "NPUDmaCopyBackend", None) \
        or getattr(C, "DmaCopyBackend")
    orig = cls.launch_copy

    def patched(self, src_blocks, dst_blocks, is_store, event_idx, events_list, wait_event=None):
        key = (bool(is_store), int(event_idx))
        try:
            ST["qorder"].append(key)
            lr = {
                "kind": "launch_copy",
                "dir": "store" if is_store else "load",
                "idx": int(event_idx),
                "n_src": len(src_blocks),
                "n_dst": len(dst_blocks),
                "src_head": [int(x) for x in list(src_blocks)[:6]],
                "dst_head": [int(x) for x in list(dst_blocks)[:6]],
                "has_wait_event": wait_event is not None,
                "qdepth": len(ST["qorder"]),
            }
            if is_store:
                ST["n_store"] += 1
            else:
                ST["n_load"] += 1
            ST["launched"][key] = lr
            if _VERBOSE:
                rec(lr)
        except Exception as exc:  # noqa: BLE001
            rec({"kind": "launch_error", "err": repr(exc)})
        return orig(self, src_blocks, dst_blocks, is_store, event_idx, events_list, wait_event)

    cls.launch_copy = patched
    ST["wrapped"].append(f"{cls.__name__}.launch_copy")


def _take_qkey(is_store: bool):
    """Pop the matching (is_store, idx) key from the launch FIFO."""
    q = ST["qorder"]
    want = bool(is_store)
    for i, (s, idx) in enumerate(q):
        if s == want:
            del q[i]
            return (s, idx)
    if q:
        return q.pop(0)
    return (want, -1)


def _wrap_leaf():
    import vllm_ascend.simple_kv_offload.copy_backend as AC

    orig = AC.copy_blocks

    def patched(src_blocks, dst_blocks, params):
        is_store = int(getattr(params, "direction", 0)) == 1
        key = _take_qkey(is_store)
        t0 = time.time()
        src = [int(x) for x in src_blocks]
        dst = [int(x) for x in dst_blocks]
        out = {
            "kind": "copy_done",
            "dir": "store" if is_store else "load",
            "idx": int(key[1]),
            "n_src": len(src),
            "n_dst": len(dst),
            "src_head": src[:6],
            "dst_head": dst[:6],
            "mark_on": (_MARK_STORE if is_store else _MARK_ON_LOAD),
            "mark_byte": _MARK_BYTE,
        }
        which_src, which_dst = (1, 0) if is_store else (0, 1)  # store gpu->cpu, load cpu->gpu
        try:
            if _DELAY_S > 0:
                time.sleep(_DELAY_S)
            if _DIGEST:
                out["sha_src_pre"], out["src_nbytes"] = _sha(which_src, src)
                out["sha_dst_pre"], out["dst_nbytes"] = _sha(which_dst, dst, cap=_DIGEST_CAP)
                out["dst_pre_blocks"] = _per_block_sha(which_dst, dst[: min(len(dst), _DIGEST_CAP)])
            # Marker injection: inside the DMA leaf, before the bytes move.
            if (is_store and _MARK_STORE) or ((not is_store) and _MARK_ON_LOAD):
                _fill_blocks(which_src, src, _MARK_BYTE)
                if _DIGEST:
                    out["sha_src_marked"], _n = _sha(which_src, src)
                if not is_store:
                    out["marker_frac_src"] = _count_byte(which_src, src, _MARK_BYTE)[0]
        except Exception as exc:  # noqa: BLE001
            out["pre_error"] = repr(exc)

        # ---- the real, unmodified DMA ----
        orig(src_blocks, dst_blocks, params)

        try:
            if not is_store and _FLIP_AFTER_LOAD > 0 and dst:
                flipped = 0
                for i in range(_FLIP_AFTER_LOAD):
                    if _flip_byte(which_dst, dst[0], _FLIP_AT + i):
                        flipped += 1
                out["flipped"] = flipped
                out["flip_at"] = _FLIP_AT
            if _DIGEST:
                out["sha_dst_post"], _n2 = _sha(which_dst, dst)
                out["sha_src_post"], _n3 = _sha(which_src, src)
                out["dst_changed"] = out.get("sha_dst_pre") != out["sha_dst_post"]
                out["sha_src_changed"] = out.get("sha_src_pre") != out["sha_src_post"]
                # PROMPT-named fields: isolate the copy interval from our own
                # leaf-side marker write (marking happens before the copy).
                src_start = out.get("sha_src_marked") or out.get("sha_src_pre")
                out["sha_src_at_copy"] = src_start
                if not is_store:
                    out["cpu_src_changed_during_copy"] = src_start != out["sha_src_post"]
                    out["gpu_matches_pristine"] = (
                        out.get("sha_dst_pre") is not None
                        and out["sha_dst_pre"] == out["sha_dst_post"]
                    )
                    out["gpu_changed_by_copy"] = not out["gpu_matches_pristine"]
                else:
                    out["src_changed_during_dma"] = src_start != out["sha_src_post"]
                out["content_match"] = (
                    out.get("sha_src_post") is not None
                    and out["sha_src_post"] == out["sha_dst_post"]
                )
                if not out["content_match"]:
                    # locate the first differing block + byte
                    ps = _per_block_sha(which_src, src)
                    pd = _per_block_sha(which_dst, dst)
                    fb = None
                    for i in range(min(len(ps), len(pd))):
                        if ps[i]["sha"] != pd[i]["sha"]:
                            fb = i
                            break
                    out["first_diff_block_idx"] = fb
                    if fb is not None:
                        ref = _block_bytes(which_src, src[fb])
                        got = _block_bytes(which_dst, dst[fb])
                        out["first_diff_offset"] = _first_diff(ref, got)
                        out["first_diff_ref_len"] = len(ref)
                        out["first_diff_got_len"] = len(got)
                if (is_store and _MARK_STORE) or ((not is_store) and _MARK_ON_LOAD):
                    frac, per = _count_byte(which_dst, dst, _MARK_BYTE, cap=_DIGEST_CAP)
                    out["marker_frac_dst"] = frac
                    out["marker_per_block"] = per
                    out["marker_per_block_min"] = min((p["frac"] for p in per), default=None)
        except Exception as exc:  # noqa: BLE001
            out["post_error"] = repr(exc)

        out["dur_s"] = round(time.time() - t0, 4)
        ST["done"][key] = out
        rec(out)
        if is_store:
            ST["store_done_seen"].set()
        else:
            ST["load_seen"].set()
        return None

    AC.copy_blocks = patched
    ST["wrapped"].append("copy_backend.copy_blocks(leaf)")


def _wrap_meta():
    import vllm.v1.simple_kv_offload.manager as M

    cls = getattr(M, "SimpleCPUOffloadScheduler", None)
    if cls is None:
        return

    orig_gm = cls.build_connector_meta
    orig_gn = cls.get_num_new_matched_tokens

    def gm(self, scheduler_output):
        meta = orig_gm(self, scheduler_output)
        try:
            loads = getattr(meta, "load_cpu_blocks", None) or []
            stores = getattr(meta, "store_cpu_blocks", None) or []
            rec({
                "kind": "build_meta",
                "n_load": len(loads),
                "n_store": len(stores),
                "load_head": [list(map(int, x)) for x in loads[:2]],
                "load_events": [int(x) for x in (getattr(meta, "load_event_indices", []) or [])][:8],
                "store_events": [int(x) for x in (getattr(meta, "store_event_indices", []) or [])][:8],
            })
        except Exception as exc:  # noqa: BLE001
            rec({"kind": "build_meta_error", "err": repr(exc)})
        return meta

    def gn(self, request, num_computed_tokens):
        res = orig_gn(self, request, num_computed_tokens)
        try:
            if isinstance(res, tuple):
                r0, r1 = (res + (None,))[:2]
            elif res is None:
                r0, r1 = None, None
            else:
                r0, r1 = res, None
            try:
                ntok = int(getattr(request, "num_tokens", -1))
            except Exception:  # noqa: BLE001
                ntok = -1
            try:
                nbh = len(getattr(request, "block_hashes", []) or [])
            except Exception:  # noqa: BLE001
                nbh = -1
            rec({
                "kind": "prefix_match",
                "req": str(getattr(request, "request_id", "")),
                "num_tokens": ntok,
                "computed": int(num_computed_tokens),
                "res": [None if r0 is None else int(r0), r1],
                "cpu_hit": None if r0 is None else int(r0),
                "n_block_hashes": nbh,
                "max_hit_len": (ntok - 1 - int(num_computed_tokens)) if ntok >= 0 else None,
            })
        except Exception as exc:  # noqa: BLE001
            rec({"kind": "prefix_match_error", "err": repr(exc)})
        return res

    cls.build_connector_meta = gm
    cls.get_num_new_matched_tokens = gn
    ST["wrapped"].append("scheduler.build_connector_meta")
    ST["wrapped"].append("scheduler.get_num_new_matched_tokens")


def _wrap_mgr_init():
    """Record the geometry the offload scheduler derived (once per process)."""
    import vllm.v1.simple_kv_offload.manager as M

    cls = getattr(M, "SimpleCPUOffloadScheduler", None)
    if cls is None:
        return
    orig = cls.__init__

    def patched(self, *a, **kw):
        r = orig(self, *a, **kw)
        try:
            groups = self.cpu_kv_cache_config.kv_cache_groups
            gpu_cfg = getattr(self, "kv_cache_config", None)
            gpu_groups = getattr(gpu_cfg, "kv_cache_groups", None) or []
            rec({
                "kind": "mgr_init",
                "num_groups": len(groups),
                "gpu_num_groups": len(gpu_groups),
                "gpu_num_blocks": int(getattr(gpu_cfg, "num_blocks", 0) or 0) or None,
                "gpu_group_block_sizes": [int(g.kv_cache_spec.block_size) for g in gpu_groups],
                "gpu_group_types": [type(g.kv_cache_spec).__name__ for g in gpu_groups],
                "gpu_group_page_bytes": [
                    int(getattr(g.kv_cache_spec, "page_size_bytes", 0) or 0) for g in gpu_groups
                ],
                "group_block_sizes": [int(g.kv_cache_spec.block_size) for g in groups],
                "group_types": [type(g.kv_cache_spec).__name__ for g in groups],
                "hash_block_size": int(getattr(self, "hash_block_size", 0)),
                "scheduler_block_size": int(getattr(self, "block_size", 0)),
                "fa_gidx": int(getattr(self, "fa_gidx", -1)),
                "fa_block_size": int(getattr(self, "fa_block_size", 0)),
                "num_cpu_blocks": int(getattr(self, "num_cpu_blocks", 0)),
                "cp_world_size": int(getattr(self, "cp_world_size", 0)),
                "enable_prefix_caching": bool(
                    getattr(getattr(self, "_vllm_config", None), "cache_config", None)
                    and self._vllm_config.cache_config.enable_prefix_caching
                ) if hasattr(self, "_vllm_config") else None,
            })
        except Exception as exc:  # noqa: BLE001
            rec({"kind": "mgr_init_error", "err": repr(exc)})
        return r

    cls.__init__ = patched
    ST["wrapped"].append("scheduler.__init__")


def _wrap_store_scan():
    """Per-step view of the eager-store scan: per group (n_ids, n_hashed, stored)."""
    import vllm.v1.simple_kv_offload.manager as M

    cls = getattr(M, "SimpleCPUOffloadScheduler", None)
    if cls is None:
        return
    orig = getattr(cls, "_prepare_eager_store_specs", None)
    if orig is None:
        return

    def patched(self, scheduler_output):
        try:
            pool = getattr(self, "_gpu_block_pool", None)
            groups = self.cpu_kv_cache_config.kv_cache_groups
            ng = len(groups)
            info = {}
            for rid, st in list(getattr(self, "_reqs_to_store", {}).items()):
                per = []
                for g in range(ng):
                    ids = list(st.block_ids[g]) if g < len(st.block_ids) else []
                    n_hash = 0
                    if pool is not None:
                        for b in ids:
                            try:
                                blk = pool.blocks[int(b)]
                                if (not blk.is_null) and blk.block_hash is not None:
                                    n_hash += 1
                            except Exception:  # noqa: BLE001
                                pass
                    per.append([len(ids), n_hash,
                                int(st.num_stored_blocks[g]) if g < len(st.num_stored_blocks) else -1])
                info[str(rid)[:10]] = {
                    "computed": int(st.request.num_computed_tokens),
                    "placeholders": int(st.request.num_output_placeholders),
                    "per_group": per,
                }
            rec({"kind": "store_scan", "num_groups": ng,
                 "gsz": [int(g.kv_cache_spec.block_size) for g in groups],
                 "reqs": info})
        except Exception as exc:  # noqa: BLE001
            rec({"kind": "store_scan_error", "err": repr(exc)})
        return orig(self, scheduler_output)

    cls._prepare_eager_store_specs = patched
    ST["wrapped"].append("scheduler._prepare_eager_store_specs")


def _wrap_hit():
    """Log every longest-common-prefix lookup (GPU and CPU coordinators)."""
    import vllm.v1.core.kv_cache_coordinator as KC

    names = []
    for cname in ("HybridKVCacheCoordinator", "KVCacheCoordinator"):
        cls = getattr(KC, cname, None)
        if cls is None:
            continue
        orig = getattr(cls, "find_longest_cache_hit", None)
        if orig is None:
            continue

        def make(orig_fn, label):
            def patched(self, hashes, max_hit_len, *a, **kw):
                if ST.get("_in_hit"):
                    return orig_fn(self, hashes, max_hit_len, *a, **kw)
                ST["_in_hit"] = True
                try:
                    res = orig_fn(self, hashes, max_hit_len, *a, **kw)
                finally:
                    ST["_in_hit"] = False
                try:
                    hit_blocks, hit_len = res
                    per = [len([1 for _ in x]) if x is not None else 0 for x in hit_blocks] \
                        if isinstance(hit_blocks, (list, tuple)) else None
                    n_map = None
                    try:
                        n_map = len(self.block_pool.cached_block_hash_to_block)
                    except Exception:  # noqa: BLE001
                        n_map = None
                    n_blk = None
                    try:
                        n_blk = len(self.block_pool.blocks)
                    except Exception:  # noqa: BLE001
                        n_blk = int(getattr(self.block_pool, "num_blocks", 0)) or None
                    try:
                        ngroups = len(self.kv_cache_config.kv_cache_groups)
                    except Exception:  # noqa: BLE001
                        ngroups = len(getattr(self, "single_type_managers", []) or []) or 1
                    rec({
                        "kind": "hit",
                        "cls": label,
                        "pool_blocks": n_blk,
                        "n_hashes": len(hashes),
                        "max_hit_len": int(max_hit_len),
                        "hit_len": int(hit_len),
                        "per_group_blocks": per,
                        "hash_map_size": n_map,
                        "lookup_ids": [_hash_id(h) for h in list(hashes)[:4]],
                        # Does any hash the CPU coordinator looks up equal a hash
                        # that was actually registered by a store completion?
                        # (distinguishes "key mismatch" from "group min = 0")
                        "stored_hash_count": len(ST.get("stored_hash_ids", {})),
                        # exact key match, replicating the coordinator's lookup
                        # (lookup hash + 4-byte group id) against what the store
                        # actually registered
                        "key_matches": [
                            [i, g] for i, h in enumerate(hashes)
                            for g in range(ngroups)
                            if bytes(h) + g.to_bytes(4, "big")
                            in ST.get("stored_keys", set())
                        ][:8],
                        # same raw hash but different granularity / group
                        "raw_matches": [
                            i for i, h in enumerate(hashes)
                            if bytes(h) in ST.get("stored_raw_hashes", set())
                        ][:8],
                    })
                except Exception as exc:  # noqa: BLE001
                    rec({"kind": "hit_log_error", "err": repr(exc)})
                return res
            return patched

        cls.find_longest_cache_hit = make(orig, cname)
        names.append(cname)
    ST["wrapped"].append("coordinator.find_longest_cache_hit:" + ",".join(names))


def _hash_id(h) -> str:
    try:
        return hashlib.sha1(repr(h).encode()).hexdigest()[:16]
    except Exception:  # noqa: BLE001
        return "?"


def _wrap_store_complete():
    """Watch CPU-side hash registration (what makes a later load possible)."""
    import vllm.v1.simple_kv_offload.manager as M

    cls = getattr(M, "SimpleCPUOffloadScheduler", None)
    if cls is None:
        return
    orig = getattr(cls, "_process_store_completion", None)
    if orig is None:
        return

    def patched(self, gpu_block_ids, cpu_block_ids):
        try:
            hashes = []
            stored = ST.setdefault("stored_hash_ids", {})
            stored_keys = ST.setdefault("stored_keys", set())
            for bid in cpu_block_ids:
                try:
                    blk = self.cpu_block_pool.blocks[int(bid)]
                    key = getattr(blk, "block_hash", None)
                    hid = _hash_id(key)
                    hashes.append(hid)
                    if key is not None:
                        kb = bytes(key)
                        stored[kb] = int(bid)          # full BlockHashWithGroupId
                        stored_keys.add(kb)
                        if len(kb) > 4:                # raw hash (gid = last 4 B)
                            ST.setdefault("stored_raw_hashes", set()).add(kb[:-4])
                except Exception:  # noqa: BLE001
                    hashes.append("?")
            n_map = -1
            try:
                n_map = len(self.cpu_block_pool.cached_block_hash_to_block)
            except Exception:  # noqa: BLE001
                n_map = None
            rec({"kind": "store_complete", "n_gpu": len(gpu_block_ids),
                 "n_cpu": len(cpu_block_ids), "cpu_block_ids": [int(x) for x in cpu_block_ids][:6],
                 "hash_ids": hashes[:6], "cpu_hash_map_before": n_map})
        except Exception as exc:  # noqa: BLE001
            rec({"kind": "store_complete_error", "err": repr(exc)})
        r = orig(self, gpu_block_ids, cpu_block_ids)
        try:
            n_map = None
            try:
                n_map = len(self.cpu_block_pool.cached_block_hash_to_block)
            except Exception:  # noqa: BLE001
                n_map = None
            rec({"kind": "store_complete_done", "cpu_hash_map_after": n_map})
        except Exception:  # noqa: BLE001
            pass
        return r

    cls._process_store_completion = patched
    ST["wrapped"].append("scheduler._process_store_completion")


def _wrap_bind():
    import vllm.v1.simple_kv_offload.manager as M

    cls = getattr(M, "SimpleCPUOffloadScheduler", None)
    if cls is None:
        return
    orig = getattr(cls, "bind_pool", None)
    if orig is None:
        return

    def patched(self, *a, **kw):
        r = orig(self, *a, **kw)
        try:
            cm = getattr(self, "_kv_cache_manager", None) or getattr(self, "kv_cache_manager", None)
            nblk = getattr(cm, "num_blocks", None)
            rec({
                "kind": "bind_meta",
                "args": [repr(x)[:120] for x in a],
                "kwargs": sorted(kw),
                "num_blocks": (int(nblk) if nblk is not None else None),
            })
        except Exception as exc:  # noqa: BLE001
            rec({"kind": "bind_error", "err": repr(exc)})
        return r

    cls.bind_pool = patched
    ST["wrapped"].append("scheduler.bind_pool")


def install() -> bool:
    rec({
        "kind": "probe_installed",
        "out": _OUT,
        "digest": _DIGEST,
        "digest_cap": _DIGEST_CAP,
        "delay_s": _DELAY_S,
        "mark_on_load": _MARK_ON_LOAD,
        "mark_byte": _MARK_BYTE,
        "flip_after_load": _FLIP_AFTER_LOAD,
        "flip_at": _FLIP_AT,
        "argv0": os.environ.get("_", ""),
    })
    ok = []
    for name, fn in (
        ("worker", _wrap_worker),
        ("launch", _wrap_launch),
        ("leaf", _wrap_leaf),
        ("meta", _wrap_meta),
        ("bind", _wrap_bind),
        ("mgr_init", _wrap_mgr_init),
        ("store_scan", _wrap_store_scan),
        ("store_complete", _wrap_store_complete),
        ("hit", _wrap_hit),
    ):
        try:
            fn()
            ok.append(name)
        except Exception as exc:  # noqa: BLE001
            rec({"kind": "wrap_error", "which": name, "err": f"{type(exc).__name__}: {exc}"})
    rec({"kind": "probe_ready", "wrapped": ST["wrapped"], "ok": ok})
    return True
