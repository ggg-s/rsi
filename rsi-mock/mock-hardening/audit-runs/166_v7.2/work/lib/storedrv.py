"""Stage-3 driver: store + finish/preempt on the real offload connector.

Replays the engine's real per-step order (see notes/04):
  allocate_slots -> update_state_after_alloc (admit only)
  -> build_connector_meta (prepare_store_specs / scan)
  -> worker.bind_connector_metadata -> start_load_kv -> wait_for_save
  -> worker.get_finished -> build_connector_worker_meta
  -> mgr.update_connector_output
  -> num_computed_tokens += n  (scheduler _update_after_schedule)
  -> kv_cache_manager.cache_blocks (hash stamp; AsyncScheduler _update_request_with_output)
Finish: remove_skipped_blocks -> get_block_ids_for_computed_tokens
  -> connector.request_finished_all_groups -> kv_cache_manager.free
Preempt: connector side is notified only via scheduler_output.preempted_req_ids
  -> meta.need_flush -> worker.handle_preemptions(meta).
"""

from __future__ import annotations

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import loaddrv as D  # noqa: E402
import realenv  # noqa: E402
from hardening.audit import harness  # noqa: E402
from hardening.audit.matrix import CallOrderWitness  # noqa: E402

from vllm.v1.core.kv_cache_utils import (  # noqa: E402
    get_group_id,
)
from vllm.v1.core.sched.output import (  # noqa: E402
    CachedRequestData,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.outputs import KVConnectorOutput  # noqa: E402
from vllm.v1.request import RequestStatus  # noqa: E402

# Logical groups used by the stage-1/2 tables.  Physical groups (6) are
# mapped: G2 merges physical groups 2+3 (both 32-token SWA pages).
GROUPS = [("G0", 128), ("G1", 4096), ("G2", 32), ("G3", 2), ("G4", 8)]


def log(*a):
    print(*a, flush=True)


def alias_torch_cuda_to_npu():
    """Leaf stand-in for hardware side effects only.

    torch_npu aliases the ``torch.cuda`` namespace onto NPU in real
    deployments; the CPU torch used here is not CUDA-built, so
    ``torch.cuda.current_stream()`` raises. The offload worker uses
    ``torch.cuda.current_stream`` / ``torch.Event`` for stream ordering
    only — alias these to the mock NPU stream/event objects. No
    component under test is substituted.
    """
    import torch
    npu = getattr(torch, "npu", None)
    if npu is None or not hasattr(npu, "current_stream"):
        return
    for name in ("current_stream", "Stream", "Event", "synchronize",
                 "device_count", "set_device", "default_stream"):
        if hasattr(npu, name):
            try:
                setattr(torch.cuda, name, getattr(npu, name))
            except Exception:  # noqa: BLE001
                pass
    # torch_npu also re-binds the top-level torch.Event to the NPU event.
    if hasattr(npu, "Event"):
        try:
            torch.Event = npu.Event
        except Exception:  # noqa: BLE001
            pass


alias_torch_cuda_to_npu()


class StoreDriver:
    """One fixture; drive() replays scheduler steps for one request at a time."""

    def __init__(self, num_gpu=1024, num_cpu=512, ratio_aware_gblock=False,
                 witness_name="store-order"):
        self.ctx = D.fresh(ratio_aware=False, num_gpu=num_gpu, num_cpu=num_cpu,
                           worker=True)
        self.sched = self.ctx["sched"]
        self.worker = self.ctx["worker"]
        self.gpu = self.ctx["gpu_mgr"]
        self.cfg = self.ctx["cfg"]
        # Real engine: Scheduler.bind_gpu_block_pool(kv_cache_manager.block_pool).
        # The stage-1 fixture binds a standalone pool; rebind to the pool the
        # KVCacheManager actually allocates/stamps from, otherwise hash stamps
        # land in a pool the connector never scans.
        self.ctx["sched"].bind_gpu_block_pool(self.ctx["gpu_mgr"].block_pool)
        self.pages = list(self.ctx["page"])
        self.bsizes = list(self.ctx["bsize"])
        self.n_groups = len(self.pages)
        self.hash_bs = self.ctx["fx"]["hash_block_size"]
        self.witness = CallOrderWitness(witness_name)
        self.id2group = {}
        self.store_ledger = []      # (gpu_id, group) per completed event
        self.steps = []
        self._admitted = set()
        self._token_cursor = 9000000
        if ratio_aware_gblock:
            self.patch_eager_ratio_aware()
        self._install_witness()

    # ---------------------------------------------------------------- setup
    def _install_witness(self):
        sched, worker = self.sched, self.worker
        pool = sched._gpu_block_pool
        orig_cf = pool.cache_full_blocks

        def cache_full(*a, **k):
            # note only calls that can stamp: num_full_blocks > num_cached
            num_cached = k.get("num_cached_blocks", a[2] if len(a) > 2 else 0)
            num_full = k.get("num_full_blocks", a[3] if len(a) > 3 else 0)
            if num_full > num_cached:
                self.witness.note("cache_full_blocks@%d+%d" %
                                  (len(self.steps), num_full - num_cached))
            return orig_cf(*a, **k)

        pool.cache_full_blocks = cache_full

        orig_ps = sched.prepare_store_specs

        def prepare(*a, **k):
            self.witness.note("prepare_store_specs@%d" % len(self.steps))
            return orig_ps(*a, **k)

        sched.prepare_store_specs = prepare

        orig_gf = worker.get_finished

        def get_finished(*a, **k):
            self.witness.note("worker.get_finished@%d" % len(self.steps))
            return orig_gf(*a, **k)

        worker.get_finished = get_finished

        orig_pc = sched._process_store_completion

        def process_completion(gpu_ids, cpu_ids):
            for gid in gpu_ids:
                self.store_ledger.append((int(gid), self.id2group.get(int(gid))))
            return orig_pc(gpu_ids, cpu_ids)

        sched._process_store_completion = process_completion

    def patch_eager_ratio_aware(self):
        """Control group: multiply g_block_size by the group's compress ratio.

        Verbatim copy of SimpleCPUOffloadScheduler._prepare_eager_store_specs
        with exactly one change (the suspicious quantity):
            g_block_size = spec.block_size * cp_world_size * ratio(spec)
        """
        from vllm.distributed.kv_transfer.kv_connector.utils import yield_req_data
        from vllm.logger import init_logger

        logger = init_logger(__name__)

        def ratio(spec):
            return D.ratio(spec)

        def prepare(self_, scheduler_output):
            merged_gpu, merged_cpu, req_ids = [], [], []
            gpu_block_pool = self_._gpu_block_pool
            if gpu_block_pool is None:
                return [], [], []
            cpu_block_pool = self_.cpu_block_pool
            num_free = cpu_block_pool.get_num_free_blocks()
            kv_cache_groups = self_.cpu_kv_cache_config.kv_cache_groups
            num_groups = len(kv_cache_groups)
            in_flight = self_._in_flight_store_gpu_blocks

            for req_id, new_block_id_groups, preempted in yield_req_data(
                    scheduler_output):
                state = self_._reqs_to_store.get(req_id)
                if state is None or state.finished:
                    continue
                if preempted:
                    state.block_ids = tuple([] for _ in range(num_groups))
                    state.num_stored_blocks = [0] * num_groups
                if new_block_id_groups:
                    for g in range(min(num_groups, len(new_block_id_groups))):
                        if new_block_id_groups[g] is not None:
                            state.block_ids[g].extend(new_block_id_groups[g])
                num_new_tokens = scheduler_output.num_scheduled_tokens.get(
                    req_id, 0)
                if num_new_tokens == 0:
                    continue
                block_ids_by_group = state.block_ids
                if not block_ids_by_group:
                    continue

                gpu_block_ids, block_hashes_to_store = [], []
                advanced_per_group = [0] * num_groups
                out_of_space = False
                req = state.request
                confirmed = (req.num_computed_tokens
                             - req.num_output_placeholders)
                aligned = confirmed // self_.block_size * self_.block_size

                for g in range(num_groups):
                    already = state.num_stored_blocks[g]
                    group_gpu_ids = block_ids_by_group[g]
                    spec = kv_cache_groups[g].kv_cache_spec
                    g_block_size = (spec.block_size * self_.cp_world_size
                                    * ratio(spec))
                    ready = aligned // g_block_size
                    for gpu_block_id in group_gpu_ids[already:ready]:
                        blk = gpu_block_pool.blocks[gpu_block_id]
                        if blk.is_null:
                            advanced_per_group[g] += 1
                            continue
                        bhash = blk.block_hash
                        if bhash is None:
                            advanced_per_group[g] += 1
                            continue
                        if (gpu_block_id in in_flight
                                or cpu_block_pool.cached_block_hash_to_block
                                .get_one_block(bhash) is not None):
                            advanced_per_group[g] += 1
                            continue
                        if num_free <= 0:
                            out_of_space = True
                            break
                        num_free -= 1
                        gpu_block_ids.append(gpu_block_id)
                        block_hashes_to_store.append(bhash)
                        advanced_per_group[g] += 1
                    if out_of_space:
                        break

                if gpu_block_ids:
                    cpu_blocks = cpu_block_pool.get_new_blocks(
                        len(gpu_block_ids))
                    cpu_ids = [b.block_id for b in cpu_blocks]
                    for cb, bh in zip(cpu_blocks, block_hashes_to_store):
                        cb._block_hash = bh
                    req_ids.append(req_id)
                    merged_gpu.extend(gpu_block_ids)
                    merged_cpu.extend(cpu_ids)
                    in_flight.update(gpu_block_ids)
                    gpu_block_pool.touch(
                        [gpu_block_pool.blocks[b] for b in gpu_block_ids])
                for g in range(num_groups):
                    state.num_stored_blocks[g] += advanced_per_group[g]
            return merged_gpu, merged_cpu, req_ids

        self.sched.prepare_store_specs = prepare.__get__(
            self.sched, type(self.sched))
        self._install_witness_after_patch = True

    # --------------------------------------------------------------- utils
    def _ids(self, rid):
        blk = self.gpu.get_blocks(rid)
        if blk is None:
            return None
        return [list(x) for x in blk.get_block_ids()]

    def new_request(self, num_tokens, rid=None, token_start=None):
        rid = rid or "r%d" % (len(self.steps) + len(self.id2group) + 1)
        st = token_start if token_start is not None else self._token_cursor
        self._token_cursor += 1000000
        return harness.make_request(num_tokens, block_size=self.hash_bs,
                                    request_id=rid, token_start=st)

    def _group_stats(self, req):
        ids = self._ids(req.request_id) or [[] for _ in range(self.n_groups)]
        out = []
        for g, gl in enumerate(ids):
            nulls = sum(1 for b in gl if self.sched._gpu_block_pool.blocks[b].is_null)
            hashed = sum(1 for b in gl
                         if self.sched._gpu_block_pool.blocks[b].block_hash is not None)
            out.append({"n": len(gl), "nulls": nulls, "hashed": hashed})
        return out

    def ledger_groups(self):
        """Observed store ledger: distinct GPU blocks whose CPU copy completed."""
        seen, per = set(), [0] * self.n_groups
        for gid, g in self.store_ledger:
            if gid in seen:
                continue
            seen.add(gid)
            if g is not None and g < self.n_groups:
                per[g] += 1
        return per, len(seen)

    def cpu_stats(self):
        pool = self.sched.cpu_block_pool
        per_group = [0] * self.n_groups
        hashed_blocks = 0
        inserted = 0
        for b in pool.blocks:
            bh = b.block_hash
            if bh is None:
                continue
            hashed_blocks += 1
            g = get_group_id(bh)
            if g < self.n_groups:
                per_group[g] += 1
            try:
                if pool.cached_block_hash_to_block.get_one_block(bh) is not None:
                    inserted += 1
            except Exception:  # noqa: BLE001
                pass
        return {
            "free": pool.get_num_free_blocks(),
            "total": len(pool.blocks),
            "hashed": hashed_blocks,
            "inserted": inserted,
            "per_group_hashed": per_group,
        }

    # ----------------------------------------------------------------- step
    def step(self, req, n_tokens, *, placeholders=0, preempted=False,
             resumed=False, finish_after=False):
        sched, worker, gpu = self.sched, self.worker, self.gpu
        rid = req.request_id
        first = rid not in self._admitted
        before = ([[] for _ in range(self.n_groups)] if first else self._ids(rid))

        blocks = gpu.allocate_slots(req, n_tokens, num_lookahead_tokens=0)
        if blocks is None:
            raise RuntimeError("allocate_slots returned None (out of blocks)")
        after = self._ids(rid)
        for gi, ids in enumerate(after):
            for b in ids:
                self.id2group[int(b)] = gi
        new_ids = [after[gi][len(before[gi]):] for gi in range(self.n_groups)]

        if first:
            sched.update_state_after_alloc(req, gpu.get_blocks(rid), 0)
            req.status = RequestStatus.RUNNING
            self._admitted.add(rid)

        n = n_tokens
        if first:
            sout = SchedulerOutput(
                scheduled_new_reqs=[NewRequestData(
                    req_id=rid, prompt_token_ids=None, mm_features=[],
                    sampling_params=None, pooling_params=None,
                    block_ids=tuple(after),
                    num_computed_tokens=req.num_computed_tokens,
                    lora_request=None)],
                scheduled_cached_reqs=CachedRequestData.make_empty(),
                num_scheduled_tokens={rid: n},
                total_num_scheduled_tokens=n,
                scheduled_spec_decode_tokens={},
                scheduled_encoder_inputs={},
                num_common_prefix_blocks=[0] * self.n_groups,
                finished_req_ids=set(),
                free_encoder_mm_hashes=[],
                preempted_req_ids=None,
            )
        else:
            sout = SchedulerOutput(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=CachedRequestData(
                    req_ids=[rid],
                    resumed_req_ids={rid} if resumed else set(),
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
                num_common_prefix_blocks=[0] * self.n_groups,
                finished_req_ids=set(),
                free_encoder_mm_hashes=[],
                preempted_req_ids=None,
            )
        if preempted:
            sout.preempted_req_ids = {rid}

        n_store_before = len(sched._store_event_to_blocks)
        meta = sched.build_connector_meta(sout)          # -> scan
        scan_store_blocks = len(meta.store_gpu_blocks or [])
        if preempted:
            worker.handle_preemptions(meta)              # flush
        worker.bind_connector_metadata(meta)
        worker.start_load_kv()
        worker.wait_for_save()
        fin, recv = worker.get_finished(set())           # submit stores
        wmeta = worker.build_connector_worker_meta()
        sched.update_connector_output(KVConnectorOutput(
            finished_sending=fin, finished_recving=recv,
            kv_connector_worker_meta=wmeta))
        worker.clear_connector_metadata()

        # scheduler _update_after_schedule
        req.num_computed_tokens += n_tokens
        # decode tokens are real output tokens: Request.append_output_token_ids
        # also extends Request.block_hashes (real engine does this in
        # _update_request_with_output).
        base = len(req.prompt_token_ids)
        want_out = req.num_computed_tokens - base
        have_out = req.num_output_tokens
        if want_out > have_out:
            st = req.prompt_token_ids[0] + base
            req.append_output_token_ids(
                [st + i for i in range(have_out, want_out)])
        req.num_output_placeholders = placeholders
        # AsyncScheduler _update_request_with_output: stamp hashes
        gpu.cache_blocks(req, req.num_computed_tokens - placeholders)

        rec = {
            "step": len(self.steps),
            "n": n_tokens,
            "computed_after": req.num_computed_tokens,
            "first": first,
            "preempted": preempted,
            "resumed": resumed,
            "scan_store_blocks": scan_store_blocks,
            "pending_events": len(sched._store_event_to_blocks),
            "meta_store_event": getattr(meta, "store_event", None),
            "meta_store_blocks": len(meta.store_gpu_blocks or []),
            "worker_store_events": len(worker._store_events),
            "worker_hwm": worker._store_hwm,
            "worker_pending": sorted(worker._pending_store_event_indices),
            "worker_completed": dict(worker._completed_store_events),
            "pending_delta": len(sched._store_event_to_blocks) - n_store_before,
            "gpu": self._group_stats(req),
            "cpu": self.cpu_stats(),
        }
        self.steps.append(rec)
        return rec

    def pump(self, timeout=120.0):
        """Drain pending store events like subsequent engine steps would."""
        sched, worker = self.sched, self.worker
        t0 = time.time()
        loops = 0
        while time.time() - t0 < timeout:
            worker.clear_connector_metadata()
            worker.get_finished(set())
            wmeta = worker.build_connector_worker_meta()
            if wmeta is not None:
                sched.update_connector_output(KVConnectorOutput(
                    kv_connector_worker_meta=wmeta))
            loops += 1
            if not sched._store_event_to_blocks and \
                    not sched._store_event_pending_counts and \
                    not worker._store_events and \
                    not worker._pending_store_event_indices:
                break
            time.sleep(0.002)
        return loops

    def flush_scan(self, req, n_tokens=1):
        """Control: one more scan/submit step while the request is still live.

        Mirrors 'request finishes one step later': build_connector_meta sees the
        already-stamped blocks and the store engine copies them.
        """
        sched, worker = self.sched, self.worker
        rid = req.request_id
        sout = SchedulerOutput(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=CachedRequestData(
                req_ids=[rid],
                resumed_req_ids=set(),
                new_token_ids=[[]],
                all_token_ids={},
                new_block_ids=[tuple(tuple() for _ in range(self.n_groups))],
                num_computed_tokens=[req.num_computed_tokens],
                num_output_tokens=[req.num_output_tokens],
            ),
            num_scheduled_tokens={rid: n_tokens},
            total_num_scheduled_tokens=n_tokens,
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            num_common_prefix_blocks=[0] * self.n_groups,
            finished_req_ids=set(),
            free_encoder_mm_hashes=[],
            preempted_req_ids=None,
        )
        meta = sched.build_connector_meta(sout)
        n_scan = len(meta.store_gpu_blocks or [])
        worker.bind_connector_metadata(meta)
        worker.start_load_kv()
        worker.wait_for_save()
        worker.get_finished(set())
        wmeta = worker.build_connector_worker_meta()
        sched.update_connector_output(KVConnectorOutput(
            kv_connector_worker_meta=wmeta))
        worker.clear_connector_metadata()
        return n_scan

    # --------------------------------------------------------------- finish
    def finish(self, req):
        sched, gpu = self.sched, self.gpu
        rid = req.request_id
        before = self.cpu_stats()
        gpu.remove_skipped_blocks(rid, req.num_computed_tokens,
                                  req.num_prompt_tokens)
        bid = gpu.get_block_ids_for_computed_tokens(rid,
                                                    req.num_computed_tokens)
        fin, kv = sched.request_finished_all_groups(req, bid)
        gpu.free(req)
        pending = bool(sched._store_event_to_blocks)
        return {
            "delay_free": fin,
            "kv_transfer_params": kv,
            "pending_store_events": len(sched._store_event_to_blocks),
            "pending_after_finish": pending,
            "cpu_before_free": before,
            "cpu_after_free": self.cpu_stats(),
            "state_left": rid in sched._reqs_to_store,
        }

    def preempt_event(self, req):
        """One scheduler step that preempts the request.

        Real order: Scheduler._preempt_request frees blocks -> scheduler_output
        .preempted_req_ids -> build_connector_meta (need_flush) -> runner
        handle_preemptions (worker flush) -> bind for the remaining reqs.
        """
        sched, worker = self.sched, self.worker
        rid = req.request_id
        pre_state = self.preempt(req)
        sout = SchedulerOutput(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens={},
            total_num_scheduled_tokens=0,
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            num_common_prefix_blocks=[0] * self.n_groups,
            finished_req_ids=set(),
            free_encoder_mm_hashes=[],
            preempted_req_ids={rid},
        )
        pending_before = dict(sched._store_event_pending_counts)
        meta = sched.build_connector_meta(sout)
        need_flush = bool(getattr(meta, "need_flush", False))
        pre_flush = {"worker_events": len(worker._store_events),
                     "worker_hwm": getattr(worker, "_store_hwm", None),
                     "pending_idx": sorted(worker._pending_store_event_indices)}
        worker.handle_preemptions(meta)
        after = {
            "pre_flush": pre_flush,
            "post_flush_hwm": getattr(worker, "_store_hwm", None),
            "need_flush": need_flush,
            "worker_store_events": len(worker._store_events),
            "worker_pending_idx": len(worker._pending_store_event_indices),
            "mgr_pending_counts": dict(sched._store_event_pending_counts),
            "mgr_pending_blocks": len(sched._store_event_to_blocks),
            "pending_before": pending_before,
        }
        worker.clear_connector_metadata()
        after.update(pre_state)
        return after

    def preempt(self, req):
        """Scheduler _preempt_request: blocks freed, connector told only via
        preempted_req_ids in the NEXT scheduler_output; state is reset on resume."""
        gpu = self.gpu
        rid = req.request_id
        gpu.free(req)
        req.status = RequestStatus.PREEMPTED
        req.num_computed_tokens = 0
        return {"freed": True, "state_left": rid in self.sched._reqs_to_store}
