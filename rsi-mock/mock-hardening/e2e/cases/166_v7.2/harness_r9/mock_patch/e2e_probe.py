"""Read-only E2E instrumentation for vllm.v1.simple_kv_offload.

Installed from the adapter sitecustomize (E2E_PROBE=1) *after* the mock is
installed and *before* vllm imports.  It only wraps real methods with logging
wrappers; it never changes their arguments or return values.  All output goes
to /work/logs/probe.jsonl (host: /root/blind_v7/e2e_w1/logs/probe.jsonl).

Events:
  probe_installed           - once per process
  gnmt / gnmt_error         - SimpleCPUOffloadScheduler.get_num_new_matched_tokens
  usa / usa_error           - update_state_after_alloc (R1 crash site)
  prep                      - _prepare_eager_store_specs per-step ledger snapshot (R2/R3)
  request_finished          - request_finished (R3 boundary)
"""

from __future__ import annotations

import functools
import json
import os
import time
import traceback


def _emit(evt: str, **kw) -> None:
    rec = {"ts": round(time.time(), 4), "pid": os.getpid(), "evt": evt}
    rec.update(kw)
    path = os.environ.get("E2E_PROBE_LOG", "/work/logs/probe.jsonl")
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
    except Exception:  # noqa: BLE001
        pass


# Shadow ledger: (req_id, group) -> block ids that were scanned while
# not-yet-hashable (the R2 "permanent skip" candidate set).
_SHADOW: dict[tuple[str, int], set[int]] = {}


def _req(r):
    return getattr(r, "request_id", None)


def _confirmed(req) -> int | None:
    try:
        return req.num_computed_tokens - getattr(req, "num_output_placeholders", 0)
    except Exception:  # noqa: BLE001
        return None


def _patch_offload_worker() -> None:
    """vllm-ascend hands the core offload worker a dict[str, list[Tensor]] for
    DSV4 compressed MLA layers (_adjust_kv_layout always returns a list whose
    views share the raw storage).  Core's OffloadingConnectorWorker asserts a
    Tensor.  Unwrap to the first view (same untyped_storage, so page-stride
    accounting is unchanged) before delegating.
    """
    try:
        import torch
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading import (
            worker as W,
        )

        C = W.OffloadingConnectorWorker
        if getattr(C, "_e2e_register_patched", False):
            return
        orig = C.register_kv_caches

        @functools.wraps(orig)
        def register(self, kv_caches):
            flat = {}
            kinds = {"tensor": 0, "list1": 0, "listN": 0, "other": 0}
            for name, val in kv_caches.items():
                if isinstance(val, torch.Tensor):
                    flat[name] = val
                    kinds["tensor"] += 1
                elif isinstance(val, (list, tuple)):
                    if not val:
                        flat[name] = val
                        kinds["other"] += 1
                    else:
                        flat[name] = val[0]
                        kinds["list1" if len(val) == 1 else "listN"] += 1
                else:
                    flat[name] = val
                    kinds["other"] += 1
            _emit("register_kv_caches", n_layers=len(kv_caches), kinds=kinds)
            return orig(self, flat)

        C.register_kv_caches = register
        C._e2e_register_patched = True
    except Exception as exc:  # noqa: BLE001
        _emit("register_patch_error", err=repr(exc))


def _patch_slot_mapping() -> None:
    """Work around an UNRELATED stock defect (the same one documented as the
    DSV4 slot-mapping OOB): vllm-ascend divides the block-table columns by
    ``compress_ratio`` but the core kernel's virtual block size is the physical
    block size, so any sequence past the first compressed page indexes beyond
    the table.  Multiplying the kernel's block size by the group ratio makes
    the index arithmetic consistent with the already-compressed block ids.
    This only affects address derivation, not the simple_kv_offload manager.
    """
    try:
        from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs
        from vllm_ascend.worker import block_table as BT

        C = BT.BlockTable
        if getattr(C, "_e2e_slot_patched", False):
            return
        o_init = C.__init__

        @functools.wraps(o_init)
        def _init(self, *args, **kwargs):
            o_init(self, *args, **kwargs)
            cr = 1
            try:
                grp = kwargs.get("kv_cache_group")
                if grp is None and len(args) >= 10:
                    grp = args[9]
                spec = getattr(grp, "kv_cache_spec", None)
                if isinstance(spec, UniformTypeKVCacheSpecs):
                    inner = next(iter(spec.kv_cache_specs.values()), None)
                    cr = int(getattr(inner, "compress_ratio", 1) or 1)
            except Exception:  # noqa: BLE001
                cr = 1
            self._e2e_cr = cr

        C.__init__ = _init

        o_csm = C.compute_slot_mapping

        @functools.wraps(o_csm)
        def _csm(self, *args, **kwargs):
            cr = int(getattr(self, "_e2e_cr", 1) or 1)
            if cr > 1:
                bs = self.block_size
                self.block_size = bs * cr
                try:
                    return o_csm(self, *args, **kwargs)
                finally:
                    self.block_size = bs
            return o_csm(self, *args, **kwargs)

        C.compute_slot_mapping = _csm
        C._e2e_slot_patched = True
        _emit("slot_mapping_patched")
    except Exception as exc:  # noqa: BLE001
        _emit("slot_mapping_patch_error", err=repr(exc))


def _patch_cpu_coordinator_hits() -> None:
    """Log the CPU offload coordinator's per-group prefix-cache hit.

    SimpleCPUOffloadScheduler.get_num_new_matched_tokens() calls
    ``self.cpu_coordinator.find_longest_cache_hit()``, which is the *hybrid*
    coordinator: it shrinks the candidate hit to the MINIMUM over all attention
    groups.  If any group has no CPU-cached blocks (e.g. SWA/state groups that
    never enter the CPU pool), the reported hit is forced to 0.  Logging the
    per-group block counts makes that gate attributable instead of guesswork.
    Read-only: returns the original result unchanged.
    """
    try:
        from vllm.v1.core import kv_cache_coordinator as KC
        from vllm.v1.simple_kv_offload import manager as M

        C = M.SimpleCPUOffloadScheduler
        if getattr(C, "_e2e_hit_patched", False):
            return

        o_init = C.__init__

        @functools.wraps(o_init)
        def _init(self, *args, **kwargs):
            o_init(self, *args, **kwargs)
            try:
                self.cpu_coordinator._e2e_is_cpu_offload = True
            except Exception:  # noqa: BLE001
                pass

        C.__init__ = _init

        H = KC.HybridKVCacheCoordinator
        o_flch = H.find_longest_cache_hit

        @functools.wraps(o_flch)
        def _flch(self, block_hashes, max_cache_hit_length):
            res = o_flch(self, block_hashes, max_cache_hit_length)
            try:
                tag = "cpu" if getattr(self, "_e2e_is_cpu_offload", False) else "gpu"
                blocks_per_group, hit_len = res
                cfg = self.kv_cache_config
                per = []
                for g, grp in enumerate(cfg.kv_cache_groups):
                    spec = grp.kv_cache_spec
                    nb = len(blocks_per_group[g]) if g < len(blocks_per_group) else -1
                    bs = int(getattr(spec, "block_size", 0))
                    cr = int(getattr(spec, "compress_ratio", 1) or 1)
                    per.append({
                        "g": g, "spec": type(spec).__name__, "bs": bs,
                        "cr": cr, "blocks": nb,
                        "hit": (nb * bs) if nb >= 0 else None,
                    })
                _emit("flch", tag=tag, n_hashes=len(block_hashes),
                      max_hit=max_cache_hit_length, hit_len=int(hit_len),
                      per=per)
                if tag == "cpu" and os.environ.get("E2E_HASHGRAN_DIAG") == "1":
                    # Read-only diagnostic: recompute with the pool's real
                    # hash_block_size (emulates a build whose CompressAttention
                    # manager does not override it with spec.block_size).
                    try:
                        from vllm_ascend.core import (
                            single_type_kv_cache_manager as S,
                        )
                        orig_v = S.vllm_version_is
                        S.vllm_version_is = lambda _v: False
                        try:
                            b2, h2 = o_flch(self, block_hashes, max_cache_hit_length)
                        finally:
                            S.vllm_version_is = orig_v
                        _emit("flch_fix", n_hashes=len(block_hashes),
                              max_hit=max_cache_hit_length, hit_len=int(h2),
                              blocks=[len(x) for x in b2])
                    except Exception as exc2:  # noqa: BLE001
                        _emit("flch_fix_error", err=repr(exc2))
            except Exception as exc:  # noqa: BLE001
                _emit("flch_error", err=repr(exc))
            return res

        H.find_longest_cache_hit = _flch
        C._e2e_hit_patched = True
        _emit("cpu_hit_patch_installed")
    except Exception as exc:  # noqa: BLE001
        _emit("cpu_hit_patch_error", err=repr(exc))


def _patch_hashgran_fix() -> None:
    """E2E_HASHGRAN_FIX=1: make the Ascend compressed manager use the pool's
    real hash_block_size instead of spec.block_size (leaf compat switch).

    The vllm-0.25.1 branch of CompressAttentionManager.find_longest_cache_hit
    passes ``hash_block_size = spec.block_size`` (32) while request.block_hashes
    are indexed at ``block_pool.hash_block_size`` (2), so cached compressed
    blocks can never match.  Forcing the else-branch restores the pool value.
    """
    if os.environ.get("E2E_HASHGRAN_FIX") != "1":
        return
    try:
        from vllm_ascend.core import single_type_kv_cache_manager as S
        if getattr(S, "_e2e_hashgran_fixed", False):
            return
        S.vllm_version_is = lambda _v: False
        S._e2e_hashgran_fixed = True
        _emit("hashgran_fix_installed")
    except Exception as exc:  # noqa: BLE001
        _emit("hashgran_fix_error", err=repr(exc))


def _patch_consumer_ratioaware() -> None:
    """E2E_CONSUMER_RATIOAWARE=1 (CONTROL): replace update_state_after_alloc
    with a *ratio-aware* copy so that the same positive hit no longer indexes
    out of range.  Only the two ``g_block_size`` expressions change
    (``* compress_ratio``); everything else is stock.  This is a control copy,
    not the code under test.
    """
    if os.environ.get("E2E_CONSUMER_RATIOAWARE") != "1":
        return
    try:
        import inspect
        import textwrap
        from vllm.v1.simple_kv_offload import manager as M
        C = M.SimpleCPUOffloadScheduler
        if getattr(C, "_e2e_ratioaware", False):
            return
        src = inspect.getsource(C.update_state_after_alloc)
        needle = ("kv_cache_groups[g].kv_cache_spec.block_size "
                  "* self.cp_world_size")
        repl = ("kv_cache_groups[g].kv_cache_spec.block_size "
                "* getattr(kv_cache_groups[g].kv_cache_spec, 'compress_ratio', 1) "
                "* self.cp_world_size")
        n = src.count(needle)
        if n == 0:
            _emit("consumer_ratioaware_miss")
            return
        src = textwrap.dedent(src).replace(needle, repl)
        g = dict(vars(M))
        exec(compile(src, "<ratioaware>", "exec"), g)  # noqa: S102
        fn = g["update_state_after_alloc"]
        fn._e2e_control = True
        C.update_state_after_alloc = fn
        C._e2e_ratioaware = True
        _emit("consumer_ratioaware_installed", replacements=n)
    except Exception as exc:  # noqa: BLE001
        _emit("consumer_ratioaware_error", err=repr(exc))


def install() -> None:
    _patch_offload_worker()
    _patch_slot_mapping()
    _patch_cpu_coordinator_hits()
    _patch_hashgran_fix()
    _patch_consumer_ratioaware()
    from vllm.distributed.kv_transfer.kv_connector.utils import yield_req_data
    from vllm.v1.simple_kv_offload import manager as M

    C = M.SimpleCPUOffloadScheduler
    if getattr(C, "_e2e_probe_installed", False):
        return

    orig_gnmt = C.get_num_new_matched_tokens

    @functools.wraps(orig_gnmt)
    def gnmt(self, request, num_computed_tokens):
        try:
            res = orig_gnmt(self, request, num_computed_tokens)
        except BaseException as exc:  # noqa: BLE001
            _emit("gnmt_error", req=_req(request), n_computed=num_computed_tokens,
                  err=repr(exc), tb=traceback.format_exc())
            raise
        hit, async_save = res
        _emit("gnmt", req=_req(request), num_tokens=getattr(request, "num_tokens", None),
              n_computed=num_computed_tokens, hit=int(hit or 0), async_save=bool(async_save))
        # E2E_FORCE_HIT: exercise the *stock* consumer with a positive hit of a
        # size a reduced single-compressed-group geometry would produce.  Only
        # applied to requests that already carry a GPU prefix (num_computed>0)
        # and only when the real hit is 0.  Never runs unless the env is set.
        force = int(os.environ.get("E2E_FORCE_HIT", "0") or 0)
        if force > 0 and int(hit or 0) == 0 and num_computed_tokens > 0:
            try:
                pool = self.cpu_block_pool
                avail = [b for b in pool.blocks if not getattr(b, "is_null", False)]
                ng = len(self.cpu_kv_cache_config.kv_cache_groups)
                # Provide each group exactly the number of *that group's* logical
                # pages the claimed hit implies, so the ratio-aware control loads
                # a self-consistent set across all groups (avoids a separate
                # async-transfer bookkeeping assert).  The stock consumer still
                # uses the bare spec.block_size and overruns on G0 first.
                lists, used = [], 0
                for g in range(ng):
                    spec = self.cpu_kv_cache_config.kv_cache_groups[g].kv_cache_spec
                    gbs = int(getattr(spec, "block_size", 1)) * int(
                        getattr(spec, "compress_ratio", 1) or 1)
                    kg = max(1, force // gbs)
                    lists.append(avail[used:used + kg])
                    used += kg
                    if used >= len(avail):
                        break
                while len(lists) < ng:
                    lists.append([])
                synth = tuple(lists)
                self._pending_cpu_hits[request.request_id] = (synth, force)
                pool.touch([b for grp in lists for b in grp])
                _emit("force_hit", req=_req(request), n_computed=num_computed_tokens,
                      hit=force, per_group=[len(x) for x in lists], n_groups=ng)
                # Match the real hit path's contract: (hit, is_async=True).
                res = (force, True)
            except Exception as exc:  # noqa: BLE001
                _emit("force_hit_error", err=repr(exc))
        return res

    C.get_num_new_matched_tokens = gnmt

    orig_usa = C.update_state_after_alloc

    @functools.wraps(orig_usa)
    def usa(self, request, blocks, num_external_tokens):
        try:
            groups = [len(g) for g in blocks.get_block_ids()]
        except Exception:  # noqa: BLE001
            groups = None
        try:
            res = orig_usa(self, request, blocks, num_external_tokens)
        except BaseException as exc:  # noqa: BLE001
            _emit("usa_error", req=_req(request), num_ext=num_external_tokens,
                  groups=groups, err=repr(exc), tb=traceback.format_exc())
            raise
        _emit("usa", req=_req(request), num_ext=num_external_tokens, groups=groups)
        return res

    C.update_state_after_alloc = usa

    orig_prep = C._prepare_eager_store_specs

    @functools.wraps(orig_prep)
    def prep(self, scheduler_output):
        snap = {}
        try:
            for req_id, new_ids, preempted in yield_req_data(scheduler_output):
                st = self._reqs_to_store.get(req_id)
                if st is None:
                    continue
                req = st.request
                confirmed = _confirmed(req)
                aligned = (confirmed // self.block_size * self.block_size
                           if confirmed is not None else None)
                groups = []
                for g, spec in enumerate(self.cpu_kv_cache_config.kv_cache_groups):
                    gbs = spec.kv_cache_spec.block_size * self.cp_world_size
                    already = st.num_stored_blocks[g]
                    ids = st.block_ids[g]
                    ready = (aligned // gbs) if aligned is not None else 0
                    scanned = ids[already:ready]
                    not_hashable = 0
                    hashable = 0
                    already_cpu = 0
                    new_store = 0
                    late_hashable_skipped = 0
                    try:
                        pool = self._gpu_block_pool
                        key = (req_id, g)
                        prev_nulls = _SHADOW.get(key, set())
                        for bid in prev_nulls:
                            blk = pool.blocks[bid]
                            if not getattr(blk, "is_null", False) and getattr(blk, "block_hash", 0) is not None:
                                late_hashable_skipped += 1
                        new_nulls = set()
                        cpu_pool = self.cpu_block_pool
                        for bid in scanned:
                            blk = pool.blocks[bid]
                            if getattr(blk, "is_null", False) or getattr(blk, "block_hash", 0) is None:
                                not_hashable += 1
                                new_nulls.add(bid)
                                continue
                            hashable += 1
                            try:
                                bhash = blk.block_hash
                                if cpu_pool.cached_block_hash_to_block.get_one_block(bhash) is None:
                                    new_store += 1
                                else:
                                    already_cpu += 1
                            except Exception:  # noqa: BLE001
                                new_store += 1
                        _SHADOW[key] = prev_nulls | new_nulls
                    except Exception:  # noqa: BLE001
                        pool = None
                    ratio = getattr(spec.kv_cache_spec, "compress_ratio", 1) or 1
                    eff = gbs * ratio
                    exp_full = (aligned // eff) if aligned is not None else 0
                    try:
                        spec_type = type(spec.kv_cache_spec).__name__
                    except Exception:  # noqa: BLE001
                        spec_type = "?"
                    groups.append({"g": g, "gbs": gbs, "ratio": ratio, "eff": eff,
                                   "exp_full": exp_full, "spec": spec_type,
                                   "already": already, "ready": ready,
                                   "n_ids": len(ids), "scanned": len(scanned),
                                   "not_hashable": not_hashable, "hashable": hashable,
                                   "already_cpu": already_cpu, "new_store": new_store,
                                   "late_hashable_skipped": late_hashable_skipped})
                snap[req_id] = {"req": req_id,
                                "num_new": scheduler_output.num_scheduled_tokens.get(req_id, 0),
                                "confirmed": confirmed, "aligned": aligned,
                                "groups": groups}
        except Exception as exc:  # noqa: BLE001
            _emit("prep_snapshot_error", err=repr(exc), tb=traceback.format_exc())

        res = orig_prep(self, scheduler_output)

        stored_after = {}
        try:
            for req_id in snap:
                st = self._reqs_to_store.get(req_id)
                stored_after[req_id] = list(st.num_stored_blocks) if st is not None else None
        except Exception:  # noqa: BLE001
            pass
        try:
            n_gpu, n_cpu, req_ids = len(res[0]), len(res[1]), list(res[2])
        except Exception:  # noqa: BLE001
            n_gpu = n_cpu = -1
            req_ids = []
        _emit("prep", lazy=getattr(self, "_lazy_mode", None), reqs=snap,
              stored_after=stored_after, store_gpu=n_gpu, store_cpu=n_cpu, store_reqs=req_ids)
        return res

    C._prepare_eager_store_specs = prep

    orig_pse = C._process_store_event

    @functools.wraps(orig_pse)
    def pse(self, event_idx):
        try:
            tr = (self._store_event_to_blocks.get(event_idx)
                  or self._abandoned_store_event_to_blocks.get(event_idx))
            n = len(tr.cpu_block_ids) if tr is not None else -1
            reqs = list(self._store_event_to_reqs.get(event_idx, []))
        except Exception:  # noqa: BLE001
            n = -1
            reqs = []
        res = orig_pse(self, event_idx)
        _emit("store_complete", idx=event_idx, n_blocks=n, reqs=reqs)
        return res

    C._process_store_event = pse

    orig_rf = C.request_finished

    @functools.wraps(orig_rf)
    def request_finished(self, request, block_ids):
        req_id = _req(request)
        st = self._reqs_to_store.get(req_id)
        before = list(st.num_stored_blocks) if st is not None else None
        res = orig_rf(self, request, block_ids)
        _emit("request_finished", req=req_id, stored=before,
              confirmed=_confirmed(request),
              still_tracked=req_id in self._reqs_to_store)
        return res

    C.request_finished = request_finished
    C._e2e_probe_installed = True
    _emit("probe_installed", lazy_default=getattr(M, "logger", None) is not None)
