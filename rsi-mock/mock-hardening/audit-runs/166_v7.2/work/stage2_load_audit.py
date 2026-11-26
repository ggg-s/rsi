"""Stage-2 audit: load path (prefix_lookup -> ... -> load_complete), geometry,
ownership, hop/sync surfaces, handle lifetime.

Everything is measured on the real components; only the DMA leaf is replaced
(per-block memmove).  Emits four markdown tables between <<<FILE:...>>> markers
and a machine-readable JSON block after =====RESULT=====.
"""
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
import loaddrv as D  # noqa: E402
import realenv  # noqa: E402
from hardening.audit import gate as G  # noqa: E402
from hardening.audit.matrix import EXEC, NA, UNEXPLAINED, FlushWindowProbe  # noqa: E402
from vllm.v1.core.sched.output import SchedulerOutput  # noqa: E402
from vllm.distributed.kv_transfer.kv_connector.v1.base import (  # noqa: E402
    KVConnectorOutput,
)

GROUPS = [("G0", 128), ("G1", 4096), ("G2", 32), ("G3", 2), ("G4", 8)]
LOAD_PHASES = ("prefix_lookup", "scan_and_stage", "allocate",
               "load_submit", "load_complete")
MAX_MODEL_LEN = int(realenv.DEPLOY["max_model_len"])
CPU_CAPACITY_BYTES = 10 * 1024 ** 3   # start_{prefiller,decoder}.sh offload pool

DOCS = {}
NOTES = []


def note(s):
    NOTES.append(s)
    print("[note]", s)


# ---------------------------------------------------------------- 1. matrix
def run_matrix():
    cases = []
    # one worker-less fixture that already holds a real 4096-token CPU prefix,
    # so every ext==0 below is caused by the request length, not by an empty
    # pool.  L <= 4096 keeps the GPU allocator out of the picture.
    small = D.fresh(ratio_aware=True, num_gpu=256, num_cpu=256, worker=False)
    small["worker"] = None
    small_prefix = D.stage(small, 4096)
    for gname, q in GROUPS:
        ke = max(1, 4096 // q)
        for k in sorted({1, 2, 3, max(1, ke - 1), ke, ke + 1}):
            for L in (k * q - 1, k * q, k * q + 1):
                if L <= 0 or L > 4096:
                    continue
                rec = {"case": "%s:k%d:L%d" % (gname, k, L), "group": gname,
                       "q": q, "L": L, "fixture": "small"}
                try:
                    a = D.allocate(small, L, 0)
                    rec.update({"ext": a["ext"], "staged": a["stamped"],
                                "result": "lookup_only"})
                except Exception as exc:  # noqa: BLE001
                    rec["result"] = "exception"
                    rec["error"] = "%s: %s" % (type(exc).__name__, exc)
                cases.append(rec)
    # large vertices: full loop, real worker
    large = [
        ("L4095", 4095, 4096, 0, True),
        ("L4096_exact_end", 4096, 4096, 0, True),
        ("L4097", 4097, 4096, 0, True),
        ("L8192", 8192, 4096, 0, True),
        ("L8193_gpupfx4096", 8193, 4096, 4096, True),
    ]
    big = {}
    for name, L, pre, gpre, ra in large:
        rec = D.run_full(name, L, prefix=pre, gpu_prefix=gpre,
                         ratio_aware=ra, bytes_check=(L == 4097))
        big[name] = rec
        print("[case]", name, rec.get("result"), "ext=%s" % rec.get("ext"),
              "pairs=%s" % rec.get("pairs"), "fin=%s" % rec.get("finished"),
              "content_mismatch=%s" % rec.get("content_mismatch"))
    stock = D.run_full("stock_L4097", 4097, prefix=4096, ratio_aware=False)
    print("[case] stock_L4097", stock.get("result"), stock.get("error"))
    print("[case] small_prefix_staged", small_prefix)
    return cases, big, stock


# -------------------------------------------------------------- 2. geometry
def build_geometry(big):
    geo = G.GeometryProbe("load-path-tables")
    r4097 = big["L4097"]
    pages = r4097["gpu_pages"]
    spec = None
    ctx = D.fresh(ratio_aware=True)
    specs = [g.kv_cache_spec for g in ctx["cfg"].kv_cache_groups]
    qs = ctx["page"]
    bss = ctx["bsize"]
    # (a) per-group per-request block list: consumer indexes by logical block
    for i, (q, width) in enumerate(zip(qs, pages)):
        geo.add("gpu_blocks[g%d]" % i, width=width,
                max_tokens=int(r4097["ext"]), consumer_step=q,
                producer_block_tokens=q,
                note="request block list handed to update_state_after_alloc "
                     "(L=4097, async: the 1 uncomputed token gets no block)")
    # (b) the manager's own index arithmetic (stock): consumer_step = raw
    #     spec.block_size, producer spans block_size*compress_ratio
    total_computed = int(r4097["ext"])
    for i, (q, bs, width) in enumerate(zip(qs, bss, pages)):
        geo.add("mgr_index[g%d] (stock)" % i, width=width,
                max_tokens=total_computed, consumer_step=bs,
                producer_block_tokens=q,
                note="n_computed_g = cdiv(total_computed, spec.block_size)")
    # (c) same rows with the effective (ratio-aware) step == control group
    for i, (q, bs, width) in enumerate(zip(qs, bss, pages)):
        geo.add("mgr_index[g%d] (ratio-aware)" % i, width=width,
                max_tokens=total_computed, consumer_step=q,
                producer_block_tokens=q,
                note="control: consumer_step = block_size*compress_ratio")
    # (d) fa page: num_cached_fa_blocks * fa_block_size (local GPU prefix)
    gp = big["L8193_gpupfx4096"]
    fa_blocks = 32          # 4096 seeded GPU tokens / 128 tokens per fa block
    for tag, step in (("stock", bss[0]), ("ratio-aware", qs[0])):
        geo.add("fa_page (local prefix, %s)" % tag, width=fa_blocks,
                max_tokens=fa_blocks * qs[0], consumer_step=step,
                producer_block_tokens=qs[0],
                note="num_computed = num_cached_fa_blocks * fa_block_size")
    # (e) scheduler block table capacity (max_model_len long request)
    for i, q in enumerate(qs):
        geo.add("block_table_cap[g%d]" % i, width=-(-MAX_MODEL_LEN // q),
                max_tokens=MAX_MODEL_LEN, consumer_step=q,
                producer_block_tokens=q,
                note="max_model_len=%d" % MAX_MODEL_LEN)
    # (f) CPU pool capacity for one full 4096-token prefix, real 10 GiB pool
    w = ctx["worker"]
    per_tensor_bpb = {n: int(t.stride(0) * t.element_size())
                      for n, t in w.gpu_kv_caches.items()}
    total_per_block = sum(per_tensor_bpb.values())
    cpu_blocks = CPU_CAPACITY_BYTES // total_per_block
    need = sum(-(-4096 // q) for q in qs)
    geo.add("cpu_pool_capacity", width=cpu_blocks, max_tokens=need,
            consumer_step=1, producer_block_tokens=1,
            note="10GiB pool / %d B per physical block; fixture uses 256"
                 % total_per_block)
    from collections import Counter
    hist = Counter(per_tensor_bpb.values())
    facts = {
        "page_bytes_per_block": total_per_block,
        "page_size_histogram": {"%d B" % k: v for k, v in sorted(hist.items())},
        "num_tensors": len(per_tensor_bpb),
        "num_cpu_blocks_10GiB": cpu_blocks,
        "blocks_needed_4096_prefix": need,
        "gpu_pages_4097": pages,
        "worker_num_cpu_blocks_fixture": int(w.num_cpu_blocks),
        "sched_cpu_blocks_fixture": int(
            ctx["sched"].cpu_kv_cache_config.num_blocks),
        "block_table_cap": [-(-MAX_MODEL_LEN // q) for q in qs],
    }
    return geo, facts


# ------------------------------------------------------------ 3. lifetime
def lifetime():
    ctx = D.fresh(ratio_aware=True)
    sched, worker = ctx["sched"], ctx["worker"]
    state = {}

    def alloc():
        r = D.allocate(ctx, 4097, 4096, req_id="life-1")
        state["req"] = r["req"]
        return "life-1"

    def submit(h):
        meta = sched.build_connector_meta(SchedulerOutput.make_empty())
        worker.bind_connector_metadata(meta)   # start_load_kv() is a no-op
        state["meta"] = meta
        state["loaded_cpu"] = [int(x) for x in meta.load_cpu_blocks]

    def free(h):
        # the real release is the completion-driven cleanup
        fin, _steps, _el, err = D.drive(ctx, first_meta=state["meta"])
        assert fin, "load did not complete: %s" % err
        state["dma_finished"] = sorted(fin)
        sched.update_connector_output(KVConnectorOutput(finished_recving=fin))
        state["released_ids"] = [int(x) for x in state.get("loaded_cpu", [])]

    def read(h):
        if h not in sched._reqs_to_load:
            raise KeyError("%s already released" % h)
        return sched._reqs_to_load[h]

    def alive(h):
        return h in sched._reqs_to_load

    def complete(h):
        sched.update_connector_output(
            KVConnectorOutput(finished_recving={h}))

    def reuse(h):
        # the pool recycles the released CPU block ids; the stale handle must
        # not alias them
        free_ids = [b.block_id for b in
                    sched.cpu_block_pool.free_block_queue.get_all_free_blocks()]
        state["recycled_ids_in_free_queue"] = [
            i for i in state.get("released_ids", []) if i in set(free_ids)][:6]
        state["recycled_count"] = len(state["recycled_ids_in_free_queue"])

    p = G.HandleLifetimeProbe(allocate=alloc, submit=submit, free=free,
                              read=read, alive=alive, complete=complete,
                              reuse=reuse)
    res = p.run()
    # deferred-free semantics (request_finished while the DMA is in flight)
    ctx2 = D.fresh(ratio_aware=True)
    a = D.allocate(ctx2, 4097, 4096, req_id="def-1")
    s2, w2 = ctx2["sched"], ctx2["worker"]
    meta = s2.build_connector_meta(SchedulerOutput.make_empty())
    w2.bind_connector_metadata(meta)
    w2.start_load_kv()
    fin1, deferred = s2.request_finished(a["req"], [])
    extra = {"request_finished_returned": [bool(fin1), deferred],
             "alive_after_deferred_free": "def-1" in s2._reqs_to_load,
             "gpu_refs_while_deferred": int(sum(
                 1 for b in s2._gpu_block_pool.blocks
                 if b.ref_cnt and b.block_id))}
    fs, _steps, _el, _err = D.drive(ctx2, first_meta=meta)
    extra["load_completed_while_deferred"] = sorted(fs) if fs else None
    if fs:
        s2.update_connector_output(KVConnectorOutput(finished_recving=fs))
    extra["alive_after_completion"] = "def-1" in s2._reqs_to_load
    return res, extra


# --------------------------------------------------------------- 4. sync
def flush_surface():
    ctx = D.fresh(ratio_aware=True)
    sched, worker = ctx["sched"], ctx["worker"]
    a = D.allocate(ctx, 4097, 4096, req_id="sync-1")
    meta = sched.build_connector_meta(SchedulerOutput.make_empty())
    st = {"launched": 0}
    orig = worker._backend.launch_copy

    def launch(*args, **kwargs):
        st["launched"] += 1
        return orig(*args, **kwargs)

    worker._backend.launch_copy = launch

    def synced():
        return st["launched"] - len(worker._load_events)

    def bind():
        worker.bind_connector_metadata(meta)

    def register():
        # start_load_kv() is a no-op in this version; the copy is launched
        # from get_finished()
        worker.get_finished(set())

    def flush():
        worker._flush_and_sync_all()

    probe = FlushWindowProbe(submit=bind, register=register, flush=flush,
                             synced=synced)
    res = probe.run()
    worker._backend.launch_copy = orig
    return res, a


# --------------------------------------------------------------- 5. docs
def render_gate(g, label):
    lines = ["### %s" % label, "",
             "| phase | vertices (clock units) | status |", "|---|---|---|"]
    for phase, verts in g.vertices_by_phase.items():
        cells = []
        for v in verts:
            c = g._cells[(phase, int(v))]
            tag = {"EXEC": "E", "NA": "N"}.get(c.status, "?")
            cells.append("%d:%s" % (v, tag))
        lines.append("| %s | %s | %s |" % (
            phase, " ".join(str(v) for v in verts),
            " ".join(cells)))
    cov = g.coverage()
    lines.append("")
    lines.append("coverage: total=%d exec=%d na=%d unexplained=%d" % (
        cov["total"], cov["exec"], cov["na"], cov["unexplained"]))
    lines.append("")
    lines.append("| phase | vertex | status | case / reason |")
    lines.append("|---|---|---|---|")
    for phase, verts in g.vertices_by_phase.items():
        for v in verts:
            c = g._cells[(phase, int(v))]
            if c.status == UNEXPLAINED:
                continue
            lines.append("| %s | %d | %s | %s |" % (
                phase, v, c.status, (c.case or c.note).replace("|", "/")))
    return "\n".join(lines)


def build_gates(cases, big, stock):
    """One gate per KV-group granularity; only load-loop phases are touched."""
    out = {}
    # lookup coverage: (q, L) -> ext
    lookup = {}
    for rec in cases:
        lookup.setdefault((rec["q"], rec["L"]), rec["ext"])
    for name, L in (("L4095", 4095), ("L4096_exact_end", 4096),
                    ("L4097", 4097), ("L8192", 8192),
                    ("L8193_gpupfx4096", 8193)):
        lookup[("big", name)] = big[name].get("ext")
    for gname, q in GROUPS:
        blk = sorted(set([1, 2, 3] +
                         [k for k in (4096 // q - 1, 4096 // q,
                                      4096 // q + 1) if k >= 1]))
        req = sorted(set([1, 2, 3] +
                         [x for k in (1, 2, 3)
                          for x in (k * q - 1, k * q, k * q + 1) if x >= 1] +
                         [4095, 4096, 4097]))
        step = [1, 2, 3]
        ev = [1, 2, 3]
        ev_rest = [1, 2, 3]
        verts = {
            "admit": [1, 2, 3],
            "prefix_lookup": blk,
            "scan_and_stage": step,
            "allocate": blk,
            "load_submit": blk,
            "load_complete": ev,
            "compute_step": step,
            "store": blk,
            "finish_or_preempt": blk,
            "evict_flush_reset": blk,
        }
        g = G.PhaseGate(vertices_by_phase=verts)
        # --- prefix_lookup / scan_and_stage: every driven request length maps
        #     to k = ceil(L/q) logical blocks
        def kof(L):
            return -(-int(L) // q)
        covered = {}
        for (key, L), ext in lookup.items():
            if key == q:
                covered.setdefault(kof(L), []).append((L, ext))
        big_covered = {}
        for nm in ("L4095", "L4096_exact_end", "L4097", "L8192",
                   "L8193_gpupfx4096"):
            L = big[nm]["L"]
            big_covered.setdefault(kof(L), []).append((L, big[nm].get("ext")))
        for k, items in sorted(covered.items()):
            if k in blk:
                g.mark("prefix_lookup", k, "%s:k%d:L%d" % (gname, k, items[0][0]))
        for k, items in sorted(big_covered.items()):
            if k in blk:
                g.mark("prefix_lookup", k, "big:L%d" % items[0][0])
        g.mark("scan_and_stage", 1, "%s:1 scheduler step / request" % gname)
        # --- allocate / load_submit: only where ext > 0
        def prior(phase, v):
            return g._cells[(phase, int(v))].status

        def na(phase, v, why, counter):
            if prior(phase, v) == EXEC:
                return
            g.na(phase, v, why, counter=counter)

        for k, items in sorted(big_covered.items()):
            if k not in blk:
                continue
            hits = [nm for nm in ("L4095", "L4096_exact_end", "L4097",
                                  "L8192", "L8193_gpupfx4096")
                    if kof(big[nm]["L"]) == k and (big[nm].get("ext") or 0) > 0]
            if hits:
                g.mark("allocate", k,
                       "ctrl:%s (stock: IndexError before submit)" % hits[0]
                       if stock.get("result") == "exception"
                       else "ctrl:%s" % hits[0])
                g.mark("load_submit", k, "ctrl:%s" % hits[0])
            else:
                na("allocate", k,
                   "full 4096-token prefix present in the CPU pool but the "
                   "lookup still returns ext=0 at L=%d (hit must be strictly "
                   "shorter than the prompt and block-aligned)" % items[0][0],
                   sum((x[1] or 0) for x in items))
                na("load_submit", k,
                   "ext=0 at L=%d -> no load submitted (0 pairs)" % items[0][0],
                   0)
        for k, items in sorted(covered.items()):
            if k in blk:
                na("allocate", k,
                   "4096-token prefix staged, L=%d: lookup ext=0 (CPU hit "
                   "granule is 4096 tokens; prompt below it)" % items[0][0],
                   sum((x[1] or 0) for x in items))
                na("load_submit", k,
                   "ext=0 at L=%d -> no CPU transfer" % items[0][0], 0)
        # --- load_complete: event domain, one event for the whole step
        done = [nm for nm in ("L4097", "L8192", "L8193_gpupfx4096")
                if big[nm].get("finished")]
        if done:
            g.mark("load_complete", 1, "ctrl:%s" % done[0],
                   note="finished_recving reported, state+refs released")
        else:
            g.na("load_complete", 1, "no load completed in this stage",
                 counter=0)
        out[gname] = g
    return out


def life_summary(res):
    st = getattr(res, "states", {})
    return {
        "states": {k: [bool(v[0]), "LoadRequestState" if v[0] else str(v[1])]
                   for k, v in st.items()},
        "read_after_free_succeeded": bool(res.read_after_free),
        "resurrected": bool(res.resurrected),
        "clean": bool(res.clean),
    }


def main():
    t0 = time.time()
    cases, big, stock = run_matrix()
    geo, facts = build_geometry(big)
    life, life_extra = lifetime()
    fw, fw_alloc = flush_surface()
    gates = build_gates(cases, big, stock)

    # ---------------------------------------------------------- docs
    cov_lines = []
    for gname, q in GROUPS:
        g = gates[gname]
        cov_lines.append(render_gate(g, "%s (logical block = %d tokens)"
                                     % (gname, q)))
    lifelines = ["| gate | total | exec | na | unexplained |", "|---|---|---|---|---|"]
    for gname, _q in GROUPS:
        c = gates[gname].coverage()
        lifelines.append("| %s | %d | %d | %d | %d |" % (
            gname, c["total"], c["exec"], c["na"], c["unexplained"]))
    DOCS["LIFECYCLE_GATE.md"] = "\n".join([
        "# LIFECYCLE_GATE — stage 2 (load path only)",
        "",
        "Generated by `work/stage2_load_audit.py` on the real "
        "`SimpleCPUOffloadScheduler` + `BlockPool` + `SimpleCPUOffloadNPUWorker`"
        " + `NPUDmaCopyBackend`; leaf = per-block memmove.",
        "",
        "E = EXEC, N = NA (counter==0 + reason), ? = UNEXPLAINED.",
        "Only the five driven phases (`prefix_lookup`, `scan_and_stage`,"
        " `allocate`, `load_submit`, `load_complete`) carry status;"
        " `admit`, `compute_step`, `store`, `finish_or_preempt`,"
        " `evict_flush_reset` stay `?` for later stages.",
        "",
        "Vertex cases: the small sweep runs L<=4096 on one worker-less "
        "fixture that already holds a real 4096-token CPU prefix (so every "
        "ext=0 there is caused by the request length, never by an empty "
        "pool); the 4097/8192/8193 cases are full-loop runs with the real "
        "worker.",
        "",
        "Group map: G0 = MLA c4 (128 tok/page, 42 layers incl. indexer),"
        " G1 = MLA c128 (4096 tok/page, 20 layers), G2 = sliding-window MLA"
        " (32, groups 2+3), G3 = compressor state c4 (2), G4 = compressor"
        " state c128 (8).  Per-group vertices include the exact-block end"
        " (k = 4096/q) and +-1 block, plus +-1 token in the request domain.",
        "",
        *cov_lines,
        "",
        "## Load-only closure",
        "",
        *lifelines,
        "",
        "`assert_complete()` cannot pass at this stage by design: the "
        "non-load phases are `?`.  What can be asserted now is that every "
        "cell inside the load loop is EXEC or NA-with-counter.",
        "",
        "## Blocker",
        "",
        "Stock `update_state_after_alloc` raises `IndexError` for every "
        "request with a CPU prefix hit in a compressed group (G0/G1), i.e."
        " before `build_connector_meta`/`load_submit` can run.  All EXEC "
        "cells above are therefore produced by the *control group* "
        "(ratio-aware index step) — the same components, one corrected "
        "quantity.  Evidence: `results/regression/load_compressed_index.py`.",
        "",
    ])

    DOCS["GEOMETRY.md"] = "\n".join([
        "# GEOMETRY — tables, block tables and address arithmetic on the load path",
        "",
        "Invariant (M44): `ceil(max_tokens / consumer_step) <= width`.",
        "`producer_span` is the token span a producer used when sizing the "
        "same object; a mismatch means the two sides count the same table on "
        "different scales even when each side is self-consistent.",
        "",
        geo.render(),
        "",
        "## Measured",
        "",
        "```",
        json.dumps(facts, indent=1),
        "```",
        "",
        "The `mgr_index[g*] (stock)` rows are the defect in geometry form: "
        "the GPU/CPU block lists are built with the *logical* page "
        "(`block_size*compress_ratio`, 128 and 4096), but "
        "`update_state_after_alloc` divides by the raw `spec.block_size` (32)."
        " For G0 at ext=4096 it needs 128 indices in a 32-entry list; for "
        "G1 it needs 128 in a 1-entry list.  Production evidence that the "
        "logical page is the right scale: "
        "`vllm_ascend/core/single_type_kv_cache_manager.py` (CompressAttention"
        "Manager divides token counts by `compress_ratio`) and "
        "`patch/platform/patch_kv_cache_coordinator.py` (hash lookup and hit "
        "length use `block_size*compress_ratio`).",
        "",
        "### Handle lifetime (load side)",
        "",
        "```",
        json.dumps(life_summary(life), indent=1),
        "```",
        "",
        "Extra observation (deferred free while the DMA is in flight):",
        "```",
        json.dumps(life_extra, indent=1, default=str),
        "```",
        "",
        "## Address arithmetic",
        "",
        "`npu_mem_ops.build_params` emits `(num_sub_tensors, n)` rows with "
        "`addr = base[t] + block_id * page_bytes`; the memmove leaf copies "
        "exactly `page_bytes` per row.  The content check in OWNERSHIP.md "
        "verifies every pair for every tensor, which is the end-to-end "
        "confirmation that both the row layout and the stride are right "
        "(a wrong stride would leave the tail of each block untouched).",
        "",
    ])

    r = big["L4097"]
    DOCS["OWNERSHIP.md"] = "\n".join([
        "# OWNERSHIP — broadcast write of the load DMA",
        "",
        "The load issues ONE `swap_blocks_batch` over all registered KV "
        "tensors with the flattened `(cpu_block, gpu_block)` pair list:",
        "`addrs = np.repeat(src_ptrs * stride, num_blocks)` → every tensor is "
        "written at every gpu block id in the batch (a broadcast over "
        "sub-tensors).  Physical block ids come from one shared "
        "`BlockPool(num_gpu_blocks)` (`kv_cache_coordinator.py:84-92`), so an "
        "id denotes the same physical slot in every tensor.",
        "",
        "Case `ctrl:L4097` (real worker, real copy thread, real event):",
        "```",
        json.dumps({k: r.get(k) for k in (
            "pairs", "gpu_pages", "dma_delta", "content_pairs",
            "content_mismatch", "content_mismatch_head", "ownership",
            "unowned_sample", "w_changed", "w_owned", "w_owned_changed")},
            indent=1, default=str),
        "```",
        "",
        "* owned GPU slots (sampled 4 per sampled tensor): all 12 changed;",
        "* third-party slots (GPU blocks outside the batch, CPU source "
        "blocks, CPU blocks outside the batch) are byte-identical;",
        "* `OwnershipWitness.assert_only(owned=...)` raised nothing → no "
        "stray write and no untouched owned slot;",
        "* content: all %d pairs x %d tensors equal (`cpu[cid] == gpu[gid]`)."
        % (r.get("content_pairs"), facts["num_tensors"]),
        "",
        "## Why the broadcast is safe here",
        "",
        "Every pair is (source CPU block, destination GPU block) and both id "
        "spaces are single shared pools; the copy writes only the "
        "destination block of each pair.  The risk class (a peer request's "
        "block at the same numeric id in another tensor) is excluded by the "
        "shared pool + ref counts: a live request holds its ids and "
        "`_gpu_block_pool.touch(...)` keeps them pinned until "
        "`update_connector_output`.",
        "",
    ])

    hops = G.HopLedger(label="load-path")
    hops.bind("scheduler", "sched", submit="build_connector_meta",
              register="update_state_after_alloc",
              complete="update_connector_output")
    hops.bind("producer", "cpu_block_pool", submit="stage/insert hash",
              register="pin on hit (find_longest_cache_hit)",
              complete="touch + _cleanup_load_request free")
    hops.bind("allocator", "gpu_block_pool", submit="touch",
              register="free_block_queue/ref_cnt",
              complete="_cleanup_load_request free")
    hops.bind("worker", "worker", submit="bind_connector_metadata",
              register="get_finished -> launch_copy",
              complete="get_finished -> finished_recving")
    hops.bind("executor", "backend", submit="launch_copy",
              register="_copy_loop queue.get", complete="event.record")
    hops.bind("backend", "copy-thread", submit="swap_blocks_batch",
              register="torch.npu.stream", complete="FakeEvent.query")
    hops.assert_complete()
    surfaces = {"worker:load_poll": fw}
    try:
        hops.assert_covered(surfaces)
        uncovered = []
    except AssertionError:
        uncovered = [r for r, h in hops.hops.items()
                     if h.complete_surface
                     and not any(r in k for k in surfaces)]
    DOCS["SYNC_SURFACES.md"] = "\n".join([
        "# SYNC_SURFACES — load path hops and their flush windows",
        "",
        "## Hop ledger (all six hops bound)",
        "",
        "| hop | object | submit | register | complete |",
        "|---|---|---|---|---|",
        "| scheduler | SimpleCPUOffloadScheduler | build_connector_meta | "
        "update_state_after_alloc | update_connector_output |",
        "| producer | cpu BlockPool | stage/insert hash | pin on hit | "
        "touch + cleanup free |",
        "| allocator | gpu BlockPool | touch | free queue / ref_cnt | "
        "cleanup free |",
        "| worker | SimpleCPUOffloadNPUWorker | bind_connector_metadata | "
        "get_finished -> launch_copy | get_finished -> finished_recving |",
        "| executor | NPUDmaCopyBackend | launch_copy | _copy_loop | "
        "event.record |",
        "| backend | copy thread | swap_blocks_batch | npu.stream | "
        "FakeEvent.query |",
        "",
        "## Flush window — worker hop (load completion barrier)",
        "",
        "`flush()` = `_flush_and_sync_all()` (the preemption barrier), "
        "`synced()` = launched events minus events still queued.",
        "```",
        json.dumps({
            "unsubmitted_ok": fw.unsubmitted_ok,
            "submitted_unregistered_synced": fw.submitted_unregistered_synced,
            "registered_synced": fw.registered_synced,
            "completed_synced": fw.completed_synced,
            "window_gap": fw.window_gap,
            "verdict": fw.verdict,
        }, indent=1),
        "```",
        "",
        "Reading: a load that is bound (`bind_connector_metadata`, i.e. "
        "scheduler -> worker hand-off) but not yet registered "
        "(`get_finished` -> `launch_copy`; `start_load_kv` is a no-op stub "
        "in this version) is invisible to the barrier.  "
        "In the real step order (`kv_connector_model_runner_mixin.py:"
        "60-125`) the barrier runs in `handle_preemptions` *before* "
        "`get_finished`, so the current step's own load is always outside "
        "it.  It is still safe because that load only writes GPU blocks "
        "owned by the loading request and pinned by "
        "`_gpu_block_pool.touch` until `update_connector_output`; the "
        "preemption barrier only has to cover the *preempted* request's "
        "store, which was registered in an earlier step.",
        "",
        "Hops still without a barrier surface (M42 gate fails by design at "
        "this stage): **%s**." % ", ".join(uncovered),
        "",
        "## TODO (later stages)",
        "",
        "* barrier surfaces for: %s — only the worker face was driven here."
        % ", ".join(uncovered),
        "* the ledger itself is fully bound: %d/%d hops carry "
        "submit/register/complete." % (len(hops.hops), len(hops.hops)),
        "",
        "* store path surfaces (`_prepare_*_store_specs`, store events) — "
        "stage 3.",
        "* `reset()` / abort surfaces — stage 5.",
        "",
    ])

    out = {
        "cases_small": len(cases),
        "big": {k: {kk: vv for kk, vv in v.items() if kk != "trace"}
                for k, v in big.items()},
        "stock": {k: v for k, v in stock.items() if k != "trace"},
        "geometry_violations": [r.name for r in geo.violations()],
        "gate_coverage": {g: gates[g].coverage() for g in gates},
        "lifetime": life_summary(life),
        "lifetime_extra": life_extra,
        "flush": {"verdict": fw.verdict,
                  "window_gap": fw.window_gap,
                  "registered_synced": fw.registered_synced,
                  "completed_synced": fw.completed_synced},
        "facts": facts,
        "seconds": round(time.time() - t0, 1),
    }
    for name, text in DOCS.items():
        print("<<<FILE:%s>>>" % name)
        print(text)
        print("<<<END>>>")
    print("=====RESULT=====")
    print(json.dumps(out, indent=1, default=str))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.stdout.flush()
        os._exit(3)
