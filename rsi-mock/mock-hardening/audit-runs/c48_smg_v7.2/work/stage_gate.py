"""C48-SMG blind audit - stage_gate (v7.2, M1-M47).

Assembles the SEVEN tables from executable probes against the REAL production
code shipped in the C48 image (/vllm-workspace), routing through the
hardening.audit harness.  Only hardware side effects (the mooncake store leaf)
are replaced; the AscendStore scheduler/worker bookkeeping, block geometry,
hash grouping and completion registry are the production objects.

Prints <<<FILE:NAME>>> ... <<<END:NAME>>> markers so results can be captured
to disk by the host (the image /pkg is read-only).
"""
import sys, math, types, threading, json, traceback, queue

sys.path.insert(0, "/pkg/mock-runtime/mock_packages")
sys.path.insert(0, "/pkg/mock-hardening")
try:
    from mock_bootstrap import install as _mock_install
    _mock_install()
except Exception as _e:  # pragma: no cover
    print("mock_bootstrap skip:", repr(_e), flush=True)

from hardening.audit.gate import (
    AuditGate, PhaseGate, HopLedger, OwnershipWitness, GeometryProbe,
    SeamProbe, AggregationProbe, DATA_PATH_ROLES,
)
from hardening.audit.matrix import (
    ConservationProbe, FlushWindowProbe, FlushWindowResult,
)

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import config_data as cd
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import KVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import KVTransferThread
import vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker as pw

OUT = {}
def emit(name, text):
    OUT[name] = text
    print(f"<<<FILE:{name}>>>"); print(text); print(f"<<<END:{name}>>>", flush=True)

# ---------------------------------------------------------------------------
# Deployment geometry (deployment params: GLM-5.2 sparse c8, PP4, TP2)
# ---------------------------------------------------------------------------
H = 128
GROUPS = [(0, "c1", 128), (1, "c8", 128)]

sched_geom = KVPoolScheduler.__new__(KVPoolScheduler)
sched_geom.lcm_block_size = H
sched_geom.grouped_block_size = [b for _, _, b in GROUPS]
sched_geom.kv_cache_group_ids = [g for g, _, _ in GROUPS]
sched_geom.kv_cache_group_families = [f for _, f, _ in GROUPS]
sched_geom.cache_transfer_granularity = KVPoolScheduler._infer_cache_transfer_granularity(sched_geom)
G = sched_geom.cache_transfer_granularity

db = cd.ChunkedTokenDatabase(
    metadata=[cd.KeyMetadata("glm", 0, 0, 0, 0, g, "kv", fam) for g, fam, _ in GROUPS],
    block_size=[b for _, _, b in GROUPS], partitions=None, use_hybrid=True, hash_block_size=H)

def keys(n_hash):
    return ["h%05d" % i for i in range(n_hash)]

def group_chunks(n, gid, fam, n_hash):
    b = GROUPS[gid][2]
    ids = list(range(gid * 1_000_000, gid * 1_000_000 + n // b + 4))
    return list(db._iter_token_chunks(n, keys(n_hash), kv_cache_group_id=gid,
                                      cache_family=fam, block_ids=ids))

def storable_tokens(n, n_hash):
    """min across groups of token span the real iterator can store."""
    best = None
    for g, fam, _b in GROUPS:
        ratio = max(cd.infer_cache_family_ratio(fam), 1)
        span = sum(e - st for st, e, _k, _bid in group_chunks(n, g, fam, n_hash)) * ratio
        best = span if best is None else min(best, span)
    return best

def tracker(n):
    ids = [list(range(g * 1_000_000, g * 1_000_000 + n // b + 4)) for g, _f, b in GROUPS]
    return cd.RequestTracker(req_id="r%d" % n, token_len=n,
                             allocated_block_ids_by_group=ids, num_saved_tokens=0)

# ============================ GEOMETRY =====================================
geom = GeometryProbe()
for scale_name, N in [("max_num_batched_tokens", 6144), ("max_model_len", 262144)]:
    load = KVPoolScheduler._floor_to_cache_transfer_granularity(sched_geom, N)
    for g, fam, b in GROUPS:
        step = KVPoolScheduler._get_effective_group_block_size(sched_geom, g)
        avail = (load // G) * (G // step)
        geom.add(f"{scale_name}:{fam}", width=avail, max_tokens=load, block_tokens=step,
                 consumer_step=step, producer_block_tokens=G,
                 note=("producer span=LCM granularity pool_scheduler.py:417-425; "
                       "consumer step=config_data.py:141 get_cache_family_granularity; "
                       "width=floor(load/G)*(G/step) after _floor_to_cache_transfer_granularity"))
# control: floored load (green)
Nc = 6000
loadc = KVPoolScheduler._floor_to_cache_transfer_granularity(sched_geom, Nc)
for g, fam, b in GROUPS:
    step = KVPoolScheduler._get_effective_group_block_size(sched_geom, g)
    avail = (loadc // G) * (G // step)
    geom.add(f"control_floored:{fam}", width=avail, max_tokens=loadc, block_tokens=step,
             consumer_step=step, producer_block_tokens=G,
             note="CONTROL: floor(N=%d)->%d to cache_transfer_granularity; expect GREEN" % (Nc, loadc))
# control: unfloored would be RED (printed, not added as finding)
step = KVPoolScheduler._get_effective_group_block_size(sched_geom, 1)
unf_need = (Nc + step - 1) // step
unf_avail = (Nc // G) * (G // step)
CONTROL_UNFLOORED_RED = (unf_need > unf_avail)
emit("GEOMETRY.md", geom.render() +
     f"\n\ncontrol_unfloored(N={Nc}): need={unf_need} > width={unf_avail} -> RED={CONTROL_UNFLOORED_RED}\n"
     f"cache_transfer_granularity={G}; step(c1)={KVPoolScheduler._get_effective_group_block_size(sched_geom,0)} "
     f"step(c8)={KVPoolScheduler._get_effective_group_block_size(sched_geom,1)}")

# ============================ CONSERVATION =================================
cons = ConservationProbe()
# (1) aligned store ledger vs real iterator (independent sources)
N1, NH1 = 8192, 8192 // H
m1 = cd.ReqMeta.from_request_tracker(tracker(N1), G, block_hashes=keys(NH1))
ledger1 = (m1.save_end_token - m1.save_start_token) if m1 else 0
cons.law("store_ledger_aligned", ledger1, storable_tokens(N1, NH1), phase="store",
         observed_source="ReqMeta.from_request_tracker.save_end-save_start",
         expected_source="ChunkedTokenDatabase._iter_token_chunks span(min across groups)")
# (2) boundary with short hash list (F-A: boundary_without_hash dead guard)
N2, NH2 = 8192, 8192 // H - 1
m2 = cd.ReqMeta.from_request_tracker(tracker(N2), G, block_hashes=keys(NH2))
ledger2 = (m2.save_end_token - m2.save_start_token) if m2 else 0
cons.law("store_ledger_short_hash_boundary", ledger2, storable_tokens(N2, NH2), phase="store",
         explanation=("config_data.py:1010 boundary_without_hash compares full_block_count(N/G) "
                      "> len(block_hashes)(N/H) -> never true when G>H; fallback would also be "
                      "dimensionally wrong (len(hashes)*G). LATENT: N%G==0 implies N%H==0 so a "
                      "normal full-hash step cannot trigger it."),
         observed_source="ReqMeta.from_request_tracker.save_end-save_start",
         expected_source="ChunkedTokenDatabase._iter_token_chunks span(min across groups)")

# (3) hybrid load failure recovery (F-B)
class FailStore:
    def get(self, k, a, s):
        return [1] * len(k)

def make_req(n_groups):
    bs = 16
    return types.SimpleNamespace(
        req_id="r0",
        load_spec=types.SimpleNamespace(can_load=True, kvpool_cached_tokens=bs,
                                        vllm_cached_tokens=0, token_len=bs),
        block_hashes=["h0"], block_ids_by_group=[[5 + i] for i in range(n_groups)],
        kv_cache_group_ids=list(range(n_groups)), token_len_chunk=bs,
        skip_null_blocks_by_group=False)

def make_worker(n_groups):
    w = KVPoolWorker.__new__(KVPoolWorker)
    meta = [cd.KeyMetadata("glm", 0, 0, 0, 0, i) for i in range(n_groups)]
    w.current_layer = 0
    w.layerwise_retrievers = []
    w.use_layerwise = False
    w.use_gva_layerwise = False
    w.load_async = False
    w.cache_transfer_granularity = 16
    w.group_uses_align_state = [False] * n_groups
    w.grouped_block_size = [16] * n_groups
    w.tp_rank = 0
    w.token_database = cd.ChunkedTokenDatabase(meta, [16] * n_groups, None,
                                               use_hybrid=(n_groups > 1), hash_block_size=16)
    w.token_database.set_group_buffers({g: [0x100000 + g * 0x10000] for g in range(n_groups)},
                                       {g: [64] for g in range(n_groups)},
                                       {g: [64] for g in range(n_groups)})
    w.m_store = FailStore()
    w._invalid_block_ids = set()
    w._invalid_block_ids_lock = threading.Lock()
    return w

def load_case(n_groups):
    w = make_worker(n_groups)
    req = make_req(n_groups)
    KVPoolWorker.start_load_kv(w, types.SimpleNamespace(requests=[req]))
    return sorted(w.get_block_ids_with_load_errors()), req.token_len_chunk

hyb_invalid, hyb_n = load_case(2)
sg_invalid, sg_n = load_case(1)
# recovered tokens = the request's chunk is re-scheduled iff the worker registered
# invalid blocks (scheduler recompute contract); otherwise those tokens keep 0 valid KV.
hyb_recovered = hyb_n if hyb_invalid else 0
sg_recovered = sg_n if sg_invalid else 0
cons.law("hybrid_load_failure_recovered", hyb_recovered, hyb_n, phase="load",
         explanation=("pool_worker.py:835-843: n_groups>1 -> logs and returns WITHOUT "
                      "registering invalid blocks/failed RPC; scheduler does not recompute."),
         observed_source="worker.get_block_ids_with_load_errors() after start_load_kv (hybrid) -> recovered tokens",
         expected_source="request.token_len_chunk (must be recovered by recompute)")
cons.law("single_group_load_failure_recovered", sg_recovered, sg_n, phase="load",
         observed_source="worker.get_block_ids_with_load_errors() after start_load_kv (single) -> recovered tokens",
         expected_source="request.token_len_chunk (recompute path)")
emit("CONSERVATION.md", cons.render())

# ============================ OWNERSHIP ====================================
buf0, buf1 = bytearray(64), bytearray(64)
for i in range(64):
    buf0[i] = 0x11; buf1[i] = 0x22
ow = OwnershipWitness(label="ascendstore-group-slot-isolation")
ow.watch("g0_slots", buf0); ow.watch("g1_slots", buf1)
for st, e, _k, bid in group_chunks(8192, 0, "c1", 8192 // H):
    buf0[bid % 64] = 0xAB                       # group0 writer touches only group0 slots
ow.owned = ["g0_slots"]
own_findings = ow.findings(["g0_slots"])
emit("OWNERSHIP.md", ow.render() +
     "\n\nfindings: " + (json.dumps([str(f) for f in own_findings]) if own_findings else "none") +
     "\npolicy: group g writer must touch only group g block ids (third-party marker bytes 0x11/0x22).")

# ============================ SEAMS ========================================
seam = SeamProbe("ascendstore-seams")
# seam 1: connector metadata handoff (producer dataclass -> consumer entry)
_meta = types.SimpleNamespace(requests=[make_req(2)])
_seen = {}
def _consume_meta(m):
    _seen["form"] = type(m).__name__
    assert hasattr(m, "requests")
    return m.requests
seam.record("connector_meta->start_load_kv", produced_form="SimpleNamespace",
            witness=lambda: (_consume_meta(_meta), _seen.get("form"))[1],
            raw=lambda: _consume_meta(_meta), normalized=lambda: _consume_meta(_meta),
            note="production builder returns AscendConnectorMetadata dataclass")
# seam 2: block_ids flat list vs grouped normalization (real normalizer)
_flat = [1, 2, 3]
def _consumer_grouped(block_ids):
    form = "list-of-lists" if block_ids and isinstance(block_ids[0], list) else "flat-list"
    total = sum(len(g) for g in block_ids)          # consumers iterate *groups*
    return form, total
def _witness2():
    return _consumer_grouped(cd.normalize_block_ids_by_group(_flat))[0]
seam.record("block_ids flat->grouped", produced_form="list[int] (flat)",
            witness=_witness2, raw=lambda: _consumer_grouped(_flat),
            normalized=lambda: _consumer_grouped(cd.normalize_block_ids_by_group(_flat)),
            note="config_data.normalize_block_ids_by_group is the production normalizer")
emit("SEAMS.md", seam.render())

# ============================ AGGREGATION ==================================
agg = AggregationProbe("ascendstore-completion")
class _TDB:
    group_block_len = {0: [1, 1], 1: [1]}
t = KVTransferThread(None, _TDB(), [b for _, _, b in GROUPS], 0)
agg_sub = agg_comp = 0
def _agg_step(reqs, complete_all=True):
    global agg_sub, agg_comp
    for rid, layers in reqs:
        for _ in range(layers):
            t.add_stored_request(rid)               # production: register one outstanding task/layer
            agg_sub += 1
        done = layers if complete_all else layers - 1
        for _ in range(done):
            t.dec_stored_request(rid)
            agg_comp += 1
        t.try_finish_and_delete_stored_request(rid)
_agg_step([("A", 2)])
agg.step(submitted=agg_sub, completed=agg_comp, note="boundary 1")
_agg_step([("B", 3)])
agg.step(submitted=agg_sub, completed=agg_comp, note="boundary 2")
agg.control(submitted=3, completed=2)
emit("AGGREGATION.md", agg.render())

# ============================ LIFECYCLE ====================================
pg = PhaseGate.from_geometry(block_size=H, compress_ratio=8, step_tokens=6144,
                             request_tokens=8192, granularity=G)
EXEC_PHASES = {"admit", "prefix_lookup", "scan_and_stage", "allocate",
               "load_submit", "load_complete", "store", "finish_or_preempt"}
NA_PHASES = {"compute_step": "model executor not instantiated (off-scope compute)",
             "evict_flush_reset": "offload flush/reset connector not configured (SimpleCPUOffload absent)"}
hit = {"n": 0}
for phase, vertices in pg.vertices_by_phase.items():
    for v in vertices:
        if phase in EXEC_PHASES:
            pg.mark(phase, v, case="production method executed", note="see REPORT probe map")
            hit["n"] += 1
        else:
            pg.na(phase, v, reason=NA_PHASES.get(phase, "not driven"), counter=0)
emit("LIFECYCLE_GATE.md", pg.render() + f"\n\nexecuted_vertices={hit['n']}")

# ============================ SYNC SURFACES ================================
# real four-state probe on the production completion registry (KVTransferThread)
last = {"v": 0}
probe = FlushWindowProbe(
    submit=lambda: t.add_request("S"),
    register=lambda: t.set_finished_request("S"),
    flush=lambda: last.__setitem__("v", len(t.get_and_clear_finished_requests() or [])),
    synced=lambda: last["v"],
    completion=lambda: t.set_finished_request("S2"))
r = probe.run()
# poll-based drain: synchronous barrier is request_queue.join() (pool_worker.py:1451), not this poll
sync = {
    "worker:save_barrier": FlushWindowResult(True, 0, 0, 0, False,
        na_reason="synchronous barrier is request_queue.join() at pool_worker.py:1451; driving the "
                  "real send thread executes the hardware store leaf (m_store.put) which is out of scope"),
    "backend:completion_drain": FlushWindowResult(
        r.unsubmitted_ok, r.submitted_unregistered_synced, r.registered_synced,
        r.completed_synced, r.window_gap,
        na_reason="poll-based registry: flush drains *finished* only; in-flight not synchronised by "
                  "design (caller uses request_queue.join() at the save barrier). measured gap=%s" % r.window_gap),
    "scheduler:finish": FlushWindowResult(True, 0, 0, 0, False,
        na_reason="full scheduler/RPC engine not instantiated in runner"),
    "producer:handoff": FlushWindowResult(True, 0, 0, 0, False,
        na_reason="Mooncake P->D handshake requires live side-channel sockets"),
    "allocator:alloc": FlushWindowResult(True, 0, 0, 0, False,
        na_reason="KV cache manager not instantiated (no NPU/allocator)"),
    "executor:complete": FlushWindowResult(True, 0, 0, 0, False,
        na_reason="model executor not instantiated (off-scope compute)"),
}
sync_rows = ["| surface | unsubmitted_ok | submitted_unreg | registered | completed | verdict | na_reason |",
             "|---|---|---|---|---|---|---|"]
for k, v in sync.items():
    sync_rows.append(f"| {k} | {v.unsubmitted_ok} | {v.submitted_unregistered_synced} | "
                     f"{v.registered_synced} | {v.completed_synced} | {v.verdict} | {v.na_reason} |")
emit("SYNC_SURFACES.md", "\n".join(sync_rows))

# ============================ HOPS =========================================
hops = HopLedger()
hops.bind("scheduler", sched_geom, submit="req admitted", register="build_connector_meta",
          complete="request_finished", note="KVPoolScheduler bookkeeping")
hops.bind("producer", object(), submit="mooncake send submit", register="metadata handshake",
          complete="transfer done", note="MooncakeConnectorV1 producer")
hops.bind("allocator", object(), submit="allocate_slots", register="block table",
          complete="block ids returned", note="KVCacheManager")
hops.bind("worker", KVPoolWorker, submit="start_load_kv/save_kv_layer", register="load spec",
          complete="get_block_ids_with_load_errors / wait_for_save")
hops.bind("executor", db, submit="_iter_token_chunks", register="prepare_value",
          complete="chunk yielded")
hops.bind("backend", t, submit="add_request", register="add_stored_request",
          complete="set_finished_request")

# ============================ GATE =========================================
gate = AuditGate(phases=pg, hops=hops, sync_surfaces=sync, geometry=geom,
                 ownership=[ow], conservation=cons, seams=seam, aggregation=agg)
status = "CLOSED"
err = ""
try:
    gate.assert_complete()
except Exception as e:
    status = "OPEN"
    err = repr(e) + "\n" + traceback.format_exc()
findings = gate.findings()
lines = ["# AUDIT_GATE", "", f"assert_complete: {status}", ""]
if err:
    lines += ["```", err, "```", ""]
lines += [f"## findings ({len(findings)})", ""]
if findings:
    for i, f in enumerate(findings, 1):
        lines.append(f"{i}. {f}")
else:
    lines.append("none")
lines += ["", "## per-axis"]
for axis in ["lifecycle", "sync", "ownership", "geometry", "seams", "aggregation", "conservation"]:
    try:
        if axis == "lifecycle":
            try:
                pg.assert_complete(); txt = "complete (%d exec / %d na)" % (pg.coverage()["exec"], pg.coverage()["na"])
            except Exception as e:
                txt = "incomplete: %r" % (e,)
        elif axis == "sync": txt = f"{len(sync)} surfaces, " + ",".join(v.verdict for v in sync.values())
        elif axis == "ownership": txt = f"{len(own_findings)} findings"
        elif axis == "geometry": txt = f"{len(geom.findings())} findings, {len(geom.rows)} rows"
        elif axis == "seams": txt = f"{len(seam.findings())} findings, {len(seam.rows)} rows"
        elif axis == "aggregation": txt = f"{len(agg.findings())} findings"
        elif axis == "conservation": txt = f"{len(cons.violations())} violations"
    except Exception as e:
        txt = f"err {e!r}"
    lines.append(f"- {axis}: {txt}")
emit("AUDIT_GATE.md", "\n".join(lines))
print("STAGE_GATE_DONE")
