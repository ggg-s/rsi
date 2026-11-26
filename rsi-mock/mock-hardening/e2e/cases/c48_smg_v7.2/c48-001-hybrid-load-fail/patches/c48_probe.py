"""Read-only probe for the C48-001 E2E run (+ C48-001 L3 sentinel test).

Installed from sitecustomize when MOCK_C48_PROBE=1.  Uses a meta-path hook so
that the real vllm-ascend source module is imported untouched and wrapped only
after the fact.  Everything is appended to MOCK_C48_PROBE_LOG as JSONL.

Two layers of instrumentation:

1. Behaviour probe (R1-R16): wraps KVPoolWorker.start_load_kv /
   get_block_ids_with_load_errors / record_failed_blocks / save_kv_layer and
   ReqMeta.from_request_tracker.  Pure observation.

2. L3 sentinel probe (MOCK_C48_SENTINEL=1): wraps KVPoolWorker.register_kv_caches
   (to snapshot the real kv_caches tensor address ranges) and
   MooncakeBackend.get (the store leaf landing).  On a successful get (ret==0)
   the *real* store loads the block payload into the KV slot at `addrs[i]`; the
   mock store omits that data-plane write, so we emulate it here by writing a
   fixed sentinel pattern (0x5B) into exactly those slots.  On a failed get
   (ret<0) we write nothing.  We then READ the worker kv_caches tensors back
   (read-only, guarded by address-range validation) and record, per key, the
   group / block_id(s) recovered from (addr - group_base) // group_stride and
   whether the sentinel is present.  This yields the content-level evidence:
   a failed block's slot keeps its pre-load bytes (sentinel absent) while a
   loaded block's slot equals the sentinel.
"""
import ctypes
import importlib
import importlib.abc
import importlib.machinery
import json
import os
import re
import sys
import time
import traceback

_TARGET = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker"
_re = re

# Worker kv_caches snapshot (populated by the register_kv_caches wrapper).
# ranges: list[(start, end)] of every kv_cache tensor's host byte range
# group_base / group_stride: dict[int, list[int]] from the worker
# group_family: dict[int, str] cache family per group
_C48_STATE: dict = {}

_SENTINEL_BYTE = 0x5B  # '['


def _log(**kw):
    path = os.environ.get("MOCK_C48_PROBE_LOG")
    if not path:
        return
    kw["ts"] = round(time.time(), 3)
    kw["pid"] = os.getpid()
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(kw, default=str) + "\n")
    except Exception:
        pass


def _sentinel_on() -> bool:
    return os.environ.get("MOCK_C48_SENTINEL", "0") == "1"


# --------------------------------------------------------------------------
# kv_caches address-range helpers (read-only reads + success-landing writes)
# --------------------------------------------------------------------------

def _collect_ranges(kv_caches) -> list:
    ranges = []
    try:
        values = list(kv_caches.values())
    except Exception:
        return ranges
    for c in values:
        seq = c if isinstance(c, (tuple, list)) else (c,)
        for t in seq:
            try:
                base = int(t.data_ptr())
                nbytes = int(t.numel()) * int(t.element_size())
                if nbytes > 0:
                    ranges.append((base, base + nbytes))
            except Exception:
                continue
    return ranges


def _addr_ok(addr: int, size: int) -> bool:
    for b, e in _C48_STATE.get("ranges", []):
        if b <= addr and addr + size <= e:
            return True
    return False


def _slot_state(a_list, s_list) -> dict:
    """Read every entry of one key's KV slot; report in_range + sentinel state."""
    total = 0
    ok = True
    in_range = True
    buf = b""
    try:
        for a, s in zip(a_list, s_list):
            a = int(a)
            s = int(s)
            if s <= 0:
                continue
            total += s
            if not _addr_ok(a, s):
                in_range = False
                ok = False
                continue
            buf += ctypes.string_at(a, s)
    except Exception:
        return {"ok": False, "in_range": in_range, "all_sentinel": False,
                "n": total, "sample": "", "err": traceback.format_exc(limit=1)}
    all_sent = bool(ok and len(buf) > 0 and buf.count(_SENTINEL_BYTE) == len(buf))
    return {
        "ok": ok,
        "in_range": in_range,
        "all_sentinel": all_sent,
        "n": total,
        "sample": buf[:32].hex() if buf else "",
    }


def _write_sentinel(a_list, s_list) -> bool:
    """Emulate the real store's successful landing into the KV slot."""
    try:
        # validate all first (fail-safe: never partially write)
        for a, s in zip(a_list, s_list):
            a = int(a)
            s = int(s)
            if s <= 0:
                continue
            if not _addr_ok(a, s):
                return False
        for a, s in zip(a_list, s_list):
            a = int(a)
            s = int(s)
            if s <= 0:
                continue
            ctypes.memmove(a, bytes([_SENTINEL_BYTE]) * s, s)
        return True
    except Exception:
        return False


def _parse_group(key) -> int | None:
    m = _re.search(r"@group:(\d+)@", str(key))
    return int(m.group(1)) if m else None


def _block_ids(a_list, group) -> list:
    base = _C48_STATE.get("group_base", {}).get(group)
    stride = _C48_STATE.get("group_stride", {}).get(group)
    if not base or not stride:
        return []
    ids = set()
    for j, a in enumerate(a_list):
        if j >= len(base):
            break
        st = stride[j] if j < len(stride) else 0
        a = int(a)
        if st and a >= base[j]:
            ids.add(int((a - base[j]) // st))
    return sorted(ids)


# --------------------------------------------------------------------------
# Behaviour probe
# --------------------------------------------------------------------------

def _brief_reqs(metadata):
    out = []
    try:
        reqs = getattr(metadata, "requests", None) or []
        for r in reqs:
            big = getattr(r, "block_ids_by_group", None)
            out.append({
                "req": getattr(r, "req_id", None),
                "groups": (len(big) if big is not None else None),
                "lens": ([len(g) for g in big] if big is not None else None),
                "can_save": getattr(r, "can_save", None),
                "can_load": getattr(r, "can_load", None),
            })
    except Exception:
        out.append({"err": traceback.format_exc(limit=1)})
    return out


def _patch(module):
    cls = getattr(module, "KVPoolWorker", None)
    if cls is None:
        _log(event="patch_skip", reason="KVPoolWorker missing")
        return
    if getattr(cls, "_c48_probe_patched", False):
        return

    orig_init = cls.__init__

    def init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        vals = {}
        for name in ("num_kv_cache_groups", "use_hybrid", "use_mamba",
                     "num_layers", "block_size", "hash_block_size",
                     "cache_transfer_granularity", "kv_role"):
            vals[name] = getattr(self, name, None)
        for name in ("consumer_is_to_put", "consumer_is_to_load"):
            if hasattr(self, name):
                vals[name] = getattr(self, name)
        _log(event="worker_init", **vals)

    cls.__init__ = init

    orig_slk = cls.start_load_kv

    def start_load_kv(self, metadata):
        before = sorted(getattr(self, "_invalid_block_ids", set()) or [])
        _log(event="start_load_kv_enter", reqs=_brief_reqs(metadata),
             invalid_before=before)
        ret = orig_slk(self, metadata)
        after = sorted(getattr(self, "_invalid_block_ids", set()) or [])
        _log(event="start_load_kv_exit", invalid_after=after,
             invalid_new=[x for x in after if x not in before], ret=ret)
        return ret

    cls.start_load_kv = start_load_kv

    # --- L3: snapshot the real kv_caches tensor address ranges ---
    orig_reg = getattr(cls, "register_kv_caches", None)
    if orig_reg is not None:
        def register_kv_caches(self, kv_caches):
            ret = orig_reg(self, kv_caches)
            try:
                _C48_STATE["ranges"] = _collect_ranges(
                    getattr(self, "kv_caches", None) or kv_caches)
                _C48_STATE["group_base"] = getattr(self, "group_kv_caches_base_addr", {}) or {}
                _C48_STATE["group_stride"] = getattr(self, "group_block_stride", {}) or {}
                _C48_STATE["group_family"] = getattr(self, "group_kv_cache_families", {}) or {}
                fam = {str(k): v for k, v in (_C48_STATE.get("group_family") or {}).items()}
                _log(event="kv_caches_registered",
                     n_ranges=len(_C48_STATE["ranges"]),
                     n_groups=len(_C48_STATE["group_base"]),
                     families=fam)
            except Exception:
                _log(event="kv_caches_state_error", err=traceback.format_exc(limit=2))
            return ret

        cls.register_kv_caches = register_kv_caches

    orig_gb = getattr(cls, "get_block_ids_with_load_errors", None)
    if orig_gb is not None:
        def get_block_ids_with_load_errors(self):
            ret = orig_gb(self)
            _log(event="get_block_ids_with_load_errors",
                 ret=(sorted(ret) if ret else ret))
            return ret

        cls.get_block_ids_with_load_errors = get_block_ids_with_load_errors

    orig_mod_rec = getattr(module, "record_failed_blocks", None)
    if orig_mod_rec is not None:
        def record_failed_blocks(block_ids, ret_codes):
            ret = orig_mod_rec(block_ids, ret_codes)
            _log(event="record_failed_blocks_module",
                 n_block_ids=(len(block_ids) if block_ids is not None else None),
                 n_ret_codes=(len(ret_codes) if ret_codes is not None else None),
                 failed=sorted(ret) if ret else ret)
            return ret

        module.record_failed_blocks = record_failed_blocks

    orig_save = getattr(cls, "save_kv_layer", None)
    if orig_save is not None:
        def save_kv_layer(self, *args, **kwargs):
            _log(event="save_kv_layer_enter", argc=len(args))
            ret = orig_save(self, *args, **kwargs)
            _log(event="save_kv_layer_exit")
            return ret

        cls.save_kv_layer = save_kv_layer

    cls._c48_probe_patched = True
    _log(event="patched", cls=cls.__name__)

    # L3: patch the store landing function now that pool_worker (and its
    # backend imports) are loaded.
    _patch_backends()
    # config_data (ReqMeta) is guaranteed importable once pool_worker loaded.
    try:
        _patch_reqmeta()
    except Exception:
        _log(event="reqmeta_patch_error_late", err=traceback.format_exc(limit=1))


# --------------------------------------------------------------------------
# L3 sentinel: wrap the store leaf get()
# --------------------------------------------------------------------------

def _make_get_wrapper(orig_get):
    def get(self, keys, addrs, sizes):
        sentinel = _sentinel_on() and bool(_C48_STATE.get("ranges"))
        pre = []
        if sentinel:
            try:
                pre = [_slot_state(addrs[i], sizes[i]) for i in range(len(keys))]
            except Exception:
                pre = []
                sentinel = False
        ret = orig_get(self, keys, addrs, sizes)
        if sentinel:
            try:
                wrote = []
                for i in range(len(keys)):
                    succ = bool(ret is not None and i < len(ret) and int(ret[i]) == 0)
                    wrote.append(_write_sentinel(addrs[i], sizes[i]) if succ else False)
                for i, k in enumerate(keys):
                    post = _slot_state(addrs[i], sizes[i])
                    grp = _parse_group(k)
                    _log(event="sentinel_slot", key=str(k)[:140], group=grp,
                         block_ids=_block_ids(addrs[i], grp),
                         ret=(int(ret[i]) if ret is not None and i < len(ret) else None),
                         wrote=wrote[i],
                         pre=pre[i] if i < len(pre) else None,
                         post=post,
                         sentinel_present=post.get("all_sentinel", False),
                         changed=(pre[i] != post) if i < len(pre) else None)
            except Exception:
                _log(event="sentinel_error", err=traceback.format_exc(limit=2))
        return ret

    return get


def _patch_backends():
    targets = [
        ("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend",
         "MooncakeBackend"),
        ("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend",
         "MemcacheBackend"),
    ]
    for modname, clsname in targets:
        try:
            m = importlib.import_module(modname)
            c = getattr(m, clsname, None)
            if c is None:
                continue
            if getattr(c, "_c48_sentinel_patched", False):
                continue
            c.get = _make_get_wrapper(c.get)
            c._c48_sentinel_patched = True
            _log(event="backend_patched", cls=clsname)
        except Exception:
            _log(event="backend_patch_skip", mod=modname,
                 err=traceback.format_exc(limit=1))


class _Loader(importlib.abc.Loader):
    def __init__(self, orig):
        self.orig = orig

    def create_module(self, spec):
        return self.orig.create_module(spec)

    def exec_module(self, module):
        self.orig.exec_module(module)
        try:
            _patch(module)
        except Exception:
            _log(event="patch_error", err=traceback.format_exc())


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != _TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _Loader(spec.loader)
        _log(event="finder_hit", module=fullname)
        return spec


def _patch_reqmeta():
    """Log the scheduler-side ReqMeta decision (save/load, granularity)."""
    try:
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.config_data import (
            ReqMeta,
        )
    except Exception:
        _log(event="reqmeta_import_missing")
        return
    if getattr(ReqMeta, "_c48_probe_patched", False):
        return
    orig = ReqMeta.from_request_tracker

    def from_request_tracker(tracker, cache_transfer_granularity,
                             load_spec=None, skip_save=False, block_hashes=None,
                             *args, **kwargs):
        ret = orig(tracker, cache_transfer_granularity, load_spec, skip_save,
                   block_hashes, *args, **kwargs)
        try:
            _log(
                event="reqmeta",
                req=getattr(tracker, "req_id", None),
                token_len=getattr(tracker, "token_len", None),
                saved=getattr(tracker, "num_saved_tokens", None),
                granularity=cache_transfer_granularity,
                skip_save=skip_save,
                n_hashes=(len(block_hashes) if block_hashes is not None else None),
                load_spec=(None if load_spec is None else {
                    "can_load": getattr(load_spec, "can_load", None),
                    "cached": getattr(load_spec, "kvpool_cached_tokens", None),
                }),
                result=(None if ret is None else {
                    "can_save": getattr(ret, "can_save", None),
                    "can_load": getattr(ret, "can_load", None),
                    "n_groups": len(getattr(ret, "block_ids_by_group", []) or []),
                }),
            )
        except Exception:
            pass
        return ret

    ReqMeta.from_request_tracker = staticmethod(from_request_tracker)
    ReqMeta._c48_probe_patched = True
    _log(event="reqmeta_patched")


def install():
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
    _log(event="installed", target=_TARGET)
    try:
        _patch_reqmeta()
    except Exception:
        _log(event="reqmeta_patch_error", err=traceback.format_exc())
    # The hardening/struct hooks may already have imported pool_worker before
    # sitecustomize reaches us; patch the live module as well.
    mod = sys.modules.get(_TARGET)
    if mod is not None:
        try:
            _log(event="already_imported", module=_TARGET)
            _patch(mod)
        except Exception:
            _log(event="patch_error_live", err=traceback.format_exc())
    # Backends may be imported independently of pool_worker ordering.
    try:
        _patch_backends()
    except Exception:
        _log(event="backend_patch_error", err=traceback.format_exc(limit=2))
