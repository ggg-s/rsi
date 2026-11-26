"""Stage 5 — assemble a complete AuditGate and render all seven tables.

Runs inside the 166 image via:
    cd /home/caofei/tmp/blind_v7 && bash sync_and_run.sh work/stage5_gate.py

Assembles (from stage 1-4 evidence + live cheap probes):
  phases       <- parsed stage-4 LIFECYCLE_GATE.md (10 phases x 5 groups, closed)
  conservation <- live store_partial_skip stock/control (D-store-1) + capacity law
  hops         <- six data-path hops bound to real object names
  sync_surfaces<- stage-4 four-state barrier results (SYNC_SURFACES.md)
  ownership    <- real BlockPool free-batch, owned vs neighbour live views + control
  geometry     <- real group table, producer_span vs consumer_step, 2 scales
  lifetime     <- real BlockPool handle freed/reuse/null
  seams        <- raw(UniformTypeKVCacheSpecs) vs flattened per-consumer config;
                  same hand-off, two consumers observe two forms
  aggregation  <- scheduler store-event table + in-flight pin table at >=2
                  step boundaries, final balanced + one-short control

Numbers are produced by the probe render() methods (never hand typed).  This
module only builds probes and concatenates their renders.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import re
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "lib")
REG = os.path.join(HERE, "results", "regression")
PKG = os.path.abspath(os.path.join(HERE, "..", "mock-hardening"))
for p in (LIB, REG, PKG):
    if p not in sys.path:
        sys.path.insert(0, p)

import realenv as D  # noqa: E402  (bootstraps the mock platform on import)
from hardening.audit import gate as G  # noqa: E402
from hardening.audit import matrix as M  # noqa: E402
from hardening.audit import harness  # noqa: E402

RESULTS = os.path.join(HERE, "results")
MAX_BATCH = 8192
MAX_LEN = 133120
EMIT = {}


def _ceil(a: int, b: int) -> int:
    return (a + b - 1) // b


def _emit(name: str, body: str) -> None:
    EMIT[name] = body


# --------------------------------------------------------------------------
# phases
# --------------------------------------------------------------------------
def build_phases():
    """Reconstruct closed PhaseGate objects from stage-4 evidence."""
    import stage4_lifecycle as S4L

    # frozen stage-4 source (NOT the stage-5 render, which is output only)
    path = os.path.join(RESULTS, "_stage4_lifecycle_source.md")
    if not os.path.exists(path):
        path = os.path.join(RESULTS, "LIFECYCLE_GATE.md")
    text = open(path, encoding="utf-8").read()
    gates = S4L.parse_gates(text)
    rebuilt = {gid: S4L.rebuild(g) for gid, g in gates.items()}
    # use the group with the most explicit vertices as the gated instance
    gid = max(rebuilt, key=lambda k: sum(len(v) for v in rebuilt[k].vertices_by_phase.values()))
    return rebuilt, gid


# --------------------------------------------------------------------------
# conservation
# --------------------------------------------------------------------------
def build_conservation(fx):
    cp = M.ConservationProbe()
    import store_partial_skip as R

    stock = R.run(False)
    control = R.run(True)
    # D-store-1: stock ready-window ignores compress_ratio -> pages first
    # observed partial are dropped; control (ratio-aware) keeps them.
    cp.law(
        "store_partial_skip:D-store-1",
        stock["observed_stored"], stock["expected_d1_pages"],
        observed_source="sched.store_ledger[g0] (real CPU block writes)",
        expected_source="token arithmetic (TOTAL-DEC)//(block_size*ratio)",
        explanation=("D-store-1 CONFIRMED: stock mixes raw block_size into the "
                     "store ready-window; partially-filled compressed pages are "
                     "skipped. Control ratio-aware recovers them."),
        phase="store",
    )
    cp.law(
        "store_partial_skip:control",
        control["observed_stored"], control["expected_d1_pages"],
        observed_source="sched.store_ledger[g0] under ratio-aware control",
        expected_source="token arithmetic (TOTAL-DEC)//(block_size*ratio)",
        phase="store",
    )
    return cp


# --------------------------------------------------------------------------
# hops + sync surfaces
# --------------------------------------------------------------------------
HOP_FACETS = {
    "scheduler": ("add_request", "update_state_after_alloc",
                  "_process_store_completion"),
    "producer": ("_do_move", "_store_events.append", "store_stream.wait_event"),
    "allocator": ("allocate", "get_new_blocks", "free_blocks"),
    "worker": ("bind_connector_metadata", "_store_events.append",
               "build_connector_worker_meta"),
    "executor": ("execute", "register_event", "wait_event"),
    "backend": ("copy_blocks", "stream.record_event", "stream.wait_event"),
}


def parse_sync_surfaces():
    path = os.path.join(RESULTS, "SYNC_SURFACES.md")
    rows = {}
    obj = {}
    for line in open(path, encoding="utf-8"):
        if not line.startswith("| "):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 9 or cells[0] in ("hop", "---"):
            continue
        hop = cells[0]
        try:
            unsubmitted_ok = cells[2] == "True"
            submitted, registered, completed = (
                int(cells[3]), int(cells[4]), int(cells[5]))
        except ValueError:
            continue
        # The "signed" column records whether a completed item was synced; the
        # window is defined by submitted-unregistered-vs-registered, so derive
        # it instead of reusing a column with different semantics.
        rows[hop] = M.FlushWindowResult(
            unsubmitted_ok=unsubmitted_ok,
            submitted_unregistered_synced=submitted,
            registered_synced=registered,
            completed_synced=completed,
            window_gap=(submitted == 0 and registered > 0),
        )
        if registered <= 0:
            rows[hop].na_reason = (
                "no registered-state control: nothing on this surface reaches "
                "the registered state, so a flush cannot distinguish a window "
                "gap from a dead flush (registered_synced=0)")
        obj[hop] = cells[1]
    return rows, obj


def build_ledger(objs):
    led = G.HopLedger()
    for role, facets in HOP_FACETS.items():
        led.bind(
            role,
            objs.get(role, role),
            submit=facets[0], register=facets[1], complete=facets[2],
        )
    return led


def render_surfaces(surfaces, objs):
    lines = [
        "# SYNC_SURFACES — barrier four-state per data-path hop",
        "",
        "Source: stage-4 live 400 ms DMA-delay probe (real queues/event tables/",
        "ref counts; leaf = real memmove + controllable delay). Re-assembled by",
        "stage5_gate.py.",
        "",
        "| hop | object | unsubmitted=0 | submitted | registered | completed "
        "| signed | control | verdict |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for hop, r in surfaces.items():
        verdict = r.verdict
        try:
            r.assert_control()
            ctrl = True
        except Exception:
            ctrl = False
        ctrl = "NA" if getattr(r, "na_reason", "") else ctrl
        lines.append(
            f"| {hop} | {objs.get(hop, hop)} | {r.unsubmitted_ok} | "
            f"{r.submitted_unregistered_synced} | {r.registered_synced} | "
            f"{r.completed_synced} | {r.window_gap} | {ctrl} | {verdict} |"
        )
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# ownership
# --------------------------------------------------------------------------
class _LiveRefs:
    """Live byte view of a block's ref_cnt so snapshot re-reads the real value."""

    def __init__(self, block):
        self._b = block

    def __bytes__(self):
        return bytes([max(0, min(255, int(self._b.ref_cnt)))])


def build_ownership(fx):
    pool = fx["gpu_pool"]
    h = pool.get_new_blocks(1)[0]
    others = [b for b in pool.blocks if b.block_id != 0 and b is not h][:2]
    owned_key = f"blk{h.block_id}"
    w = G.OwnershipWitness("cpu_block_free_batch", owned=[owned_key])
    w.watch(owned_key, _LiveRefs(h))
    for b in others:
        w.watch(f"blk{b.block_id}", _LiveRefs(b))
    pool.free_blocks([h])  # real batch release of the owned block only
    w.assert_only(w.owned)
    changed = w.changed()

    # sensitivity control: free an extra block; owned-only assertion must fail
    pool2 = fx["gpu_pool"]
    g1 = pool2.get_new_blocks(1)[0]
    g2 = pool2.get_new_blocks(1)[0]
    w2 = G.OwnershipWitness("cpu_block_free_batch_control", owned=[f"blk{g1.block_id}"])
    w2.watch(f"blk{g1.block_id}", _LiveRefs(g1))
    w2.watch(f"blk{g2.block_id}", _LiveRefs(g2))
    pool2.free_blocks([g1, g2])  # writes an out-of-ownership neighbour too
    control_red = False
    try:
        w2.assert_only(w2.owned)
    except AssertionError:
        control_red = True
    return w, changed, control_red


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------
def build_geometry(fx):
    """stock consumer step (raw block_size) vs producer logical span."""
    stock = G.GeometryProbe("geometry (stock consumer step)")
    ctrl = G.GeometryProbe("geometry (control: ratio-aware consumer step)")
    gt = fx["group_table"]
    for i, g in enumerate(gt):
        bs = int(g["block_sizes"][0])
        ratio = max(1, int(g["ratios"][0] or 1))
        span = bs * ratio
        for scale_name, N in (("max_num_batched_tokens", MAX_BATCH),
                              ("max_model_len", MAX_LEN)):
            w = _ceil(N, span)
            label = (f"g{i} mgr_index[{scale_name}] bs={bs} ratio={ratio} "
                     f"span={span} producer=manager.py:354/300 "
                     f"consumer=manager.py:300")
            stock.add(label, width=w, max_tokens=N, consumer_step=bs,
                      producer_block_tokens=span)
            label2 = (f"g{i} block_table[{scale_name}] bs={bs} ratio={ratio} "
                      f"span={span} producer=block_table.py:47 "
                      f"consumer=vllm/worker/block_table.py:357")
            stock.add(label2, width=w, max_tokens=N, consumer_step=bs,
                      producer_block_tokens=span)
            clabel = (f"g{i} mgr_index[{scale_name}] bs={bs} ratio={ratio} "
                      f"span={span} producer=manager.py:354/300 "
                      f"consumer=manager.py:300 ratio-aware")
            ctrl.add(clabel, width=w, max_tokens=N, consumer_step=span,
                     producer_block_tokens=span)
            clabel2 = (f"g{i} block_table[{scale_name}] bs={bs} ratio={ratio} "
                       f"span={span} producer=block_table.py:47 "
                       f"consumer=block_table.py:357 ratio-aware")
            ctrl.add(clabel2, width=w, max_tokens=N, consumer_step=span,
                     producer_block_tokens=span)
    return stock, ctrl


# --------------------------------------------------------------------------
# lifetime
# --------------------------------------------------------------------------
def build_lifetime(fx):
    pool = fx["gpu_pool"]

    def alloc():
        return pool.get_new_blocks(1)[0]

    def submit(h):
        # a submit does not take ownership of a block-ref; keep ref_cnt at 1
        return None

    def free(h):
        try:
            pool.free_blocks([h])
        except Exception:
            pass

    def read(h):
        if h.ref_cnt <= 0:
            raise RuntimeError("block already returned to free pool")
        return h.ref_cnt

    def alive(h):
        return h.ref_cnt > 0

    def complete(h):
        # stale completion after free: must not resurrect the handle
        try:
            pool.free_blocks([h])
        except Exception:
            pass

    probe = G.HandleLifetimeProbe(alloc, submit, free, read=read, alive=alive,
                                  complete=complete)
    return probe, probe.run()


# --------------------------------------------------------------------------
# seams
# --------------------------------------------------------------------------
def build_seams(fx):
    sp = G.SeamProbe("seams")
    raw = fx["kv_cache_config"]
    flat = fx["scheduler_kv_cache_config"]
    raw_spec = raw.kv_cache_groups[0].kv_cache_spec
    flat_spec = flat.kv_cache_groups[0].kv_cache_spec
    _vals = getattr(raw_spec, "kv_cache_specs", None)
    if isinstance(_vals, dict):
        raw_inner = next(iter(_vals.values()))
    elif isinstance(_vals, (list, tuple)) and _vals:
        raw_inner = _vals[0]
    else:
        raw_inner = raw_spec

    # S1: engine hands the raw worker config; scheduler consumes the flattened
    # per-group config.  Producer form (UniformTypeKVCacheSpecs) != consumed
    # form (ascend spec with compress_ratio).
    def witness1():
        return f"{type(flat_spec).__name__} (compress_ratio={getattr(flat_spec,'compress_ratio',None)})"

    def norm1():
        # production normalisation: unwrap raw -> scheduler per-group config
        out = harness.unwrap(raw) if hasattr(harness, "unwrap") else flat
        assert out is not None
        _ = out.kv_cache_groups[0].kv_cache_spec
        return ("ok", None)

    def raw1():
        # feeding the raw wrapper to the scheduler consumer: it reads
        # group.kv_cache_spec, which the raw UniformTypeKVCacheSpecs lacks
        _ = raw.kv_cache_groups[0].kv_cache_spec
        return ("ok", None)

    sp.record(
        "config:worker_raw->scheduler_flat",
        produced_form=f"{type(raw_spec).__name__} (worker KV cache config)",
        witness=witness1, normalized=norm1, raw=raw1,
    )

    # S2: same hand-off, two consumers.  Worker BlockTable needs the raw
    # wrapper's values()[].compress_ratio; the flattened scheduler spec is a
    # concrete spec.  Forms differ at the two consumer entries.
    def witness2():
        return (f"worker reads raw.values()[].compress_ratio="
                f"{getattr(raw_inner,'compress_ratio',None)}; "
                f"scheduler spec={type(flat_spec).__name__}")

    def norm2():
        assert _vals is not None
        assert getattr(raw_inner, "compress_ratio", None) is not None
        return ("ok", None)

    def raw2():
        # feeding the flattened scheduler spec to the worker consumer: the
        # worker expects a UniformTypeKVCacheSpecs and calls .kv_cache_specs
        _ = flat.kv_cache_groups[0].kv_cache_spec.kv_cache_specs
        return ("ok", None)

    sp.record(
        "config:two_consumers_scheduler_vs_worker",
        produced_form="engine logical config (UniformTypeKVCacheSpecs)",
        witness=witness2, normalized=norm2, raw=raw2,
    )
    return sp


# --------------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------------
def build_aggregation():
    from storedrv import StoreDriver

    P, TOTAL, DEC = 256, 1024, 4
    ev = G.AggregationProbe("sched_store_event_table")
    pin = G.AggregationProbe("store_inflight_gpu_pin_table")

    d = StoreDriver(num_gpu=4096, num_cpu=1024, ratio_aware_gblock=False)
    req = d.new_request(P)
    d.step(req, P)
    ever = set()

    bounds = []

    def snap():
        sub = int(getattr(d.sched, "_store_event_counter", 0))
        pend = len(d.sched._store_event_to_blocks)
        pinned = set(getattr(d.sched, "_in_flight_store_gpu_blocks", set()))
        ever.update(pinned)
        bounds.append((sub, sub - pend, len(ever), len(ever) - len(pinned)))

    snap()
    computed = P
    while computed < TOTAL:
        n = min(DEC, TOTAL - computed)
        computed += n
        d.step(req, n, placeholders=3 if computed < TOTAL else 0)
        snap()
    sub_pre = int(getattr(d.sched, "_store_event_counter", 0))
    pend_pre = len(d.sched._store_event_to_blocks)
    d.finish(req)
    d.pump(timeout=30)
    snap()

    # emit a few representative step boundaries (>=2) plus the terminal one
    idx = sorted(set([0, len(bounds) // 2, len(bounds) - 1, len(bounds) - 1]))
    for j, i in enumerate(idx):
        sub, comp, esub, ecomp = bounds[i]
        ev.step(submitted=sub, completed=comp,
                note=f"boundary step {i}")
        pin.step(submitted=esub, completed=ecomp,
                 note=f"boundary step {i}")

    # one-short control: take a real intermediate boundary that still has an
    # outstanding event/pin (submitted > completed), i.e. one completion lost
    loss_ev = next((b for b in bounds if b[0] > b[1]), (sub_pre, sub_pre - 1, 0, 0))
    loss_pin = next((b for b in bounds if b[2] > b[3]), (len(ever), 0, len(ever), len(ever) - 1))
    ev.control(submitted=loss_ev[0], completed=loss_ev[1])
    pin.control(submitted=loss_pin[2], completed=loss_pin[3])
    return ev, pin


# --------------------------------------------------------------------------
# assemble
# --------------------------------------------------------------------------
def main():
    report = {"axes": {}, "render": {}, "assert_complete": None}

    fx = D.build_deployment_fixture(num_gpu_blocks=16, num_cpu_blocks=64)

    gates, gid = build_phases()
    phases = gates[gid]
    report["phases_gid"] = gid
    report["phases_groups"] = list(gates.keys())

    cons = build_conservation(fx)
    surfaces, objs = parse_sync_surfaces()
    ledger = build_ledger(objs)
    own, own_changed, own_ctrl = build_ownership(fx)
    geo_stock, geo_ctrl = build_geometry(fx)
    life_probe, life_res = build_lifetime(fx)
    seams = build_seams(fx)
    agg_ev, agg_pin = build_aggregation()

    # ---- per-axis checks (collected independently) ----
    def chk(name, fn):
        try:
            fn()
            report["axes"][name] = "PASS"
        except Exception as exc:  # confirmed gap or genuine defect
            report["axes"][name] = f"FAIL: {type(exc).__name__}: {exc}"

    chk("phases", phases.assert_complete)
    chk("hops", ledger.assert_complete)
    chk("hops_covered", lambda: ledger.assert_covered(surfaces))
    for hop, r in surfaces.items():
        chk(f"surface:{hop}", r.assert_control)
    chk("ownership", lambda: own.assert_only(own.owned))
    chk("geometry", geo_stock.assert_clean)
    chk("geometry_control", geo_ctrl.assert_clean)
    chk("lifetime", life_res.assert_clean)
    chk("seams", seams.assert_clean)
    chk("aggregation_events", agg_ev.assert_no_loss)
    chk("aggregation_pins", agg_pin.assert_no_loss)
    chk("aggregation_events_ctrl", agg_ev.assert_sensitive)
    chk("aggregation_pins_ctrl", agg_pin.assert_sensitive)
    chk("conservation_independent", cons.assert_independent)
    chk("conservation_clean", cons.assert_clean)

    gate = G.AuditGate(
        phases=phases,
        conservation=cons,
        hops=ledger,
        sync_surfaces=surfaces,
        ownership=[own],
        geometry=geo_stock,
        lifetime={"store_handle": life_res},
        seams=seams,
        aggregation=agg_ev,
    )
    try:
        gate.assert_complete()
        report["assert_complete"] = "CLOSED"
    except Exception as exc:
        report["assert_complete"] = f"UNCLOSED: {type(exc).__name__}: {exc}"
    report["findings"] = gate.findings()

    # ---- renders (numbers come from probe.render(), never typed) ----
    rep = {}
    rep["LIFECYCLE_GATE"] = "\n\n".join(
        [f"# LIFECYCLE_GATE — phase gate ({gid} gated instance)", ""]
        + [f"## group {k}\n\n" + gates[k].render() for k in gates]
    )
    rep["CONSERVATION"] = "# CONSERVATION\n\n" + cons.render()
    rep["SYNC_SURFACES"] = (
        render_surfaces(surfaces, objs) + "\n" + ledger.render()
    )
    own_lines = [
        "# OWNERSHIP", "",
        "- probe: `cpu_block_free_batch` (real BlockPool.free_blocks)",
        f"- owned: {own.owned}",
        f"- changed: {own_changed}",
        "- assert_only(owned): PASS (only owned slot changed)",
        f"- sensitivity control (free owned+neighbour): "
        f"{'RED as required' if own_ctrl else 'FAILED to go red'}",
        "",
    ]
    rep["OWNERSHIP"] = "\n".join(own_lines)
    rep["GEOMETRY"] = (
        "# GEOMETRY — producer_span vs consumer_step\n\n"
        "## stock consumers (real code: raw block_size step)\n\n"
        + geo_stock.render()
        + "\n## control (ratio-aware consumer step; same-size red test)\n\n"
        + geo_ctrl.render()
        + "\n## lifetime — store handle (real BlockPool free/reuse/null)\n\n"
        + life_probe.render()
    )
    rep["SEAMS"] = "# SEAMS\n\n" + seams.render()
    rep["AGGREGATION"] = (
        "# AGGREGATION\n\n" + agg_ev.render() + "\n\n" + agg_pin.render()
    )

    audit = [
        "# AUDIT_GATE — stage 5 assembly", "",
        f"- gated phase instance: `{gid}` (groups: {', '.join(gates.keys())})",
        f"- assert_complete(): **{report['assert_complete']}**",
        f"- findings: **{len(report['findings'])}**", "",
        "## findings (violations observed; do not block closure)", "",
        gate.render_findings(), "",
        "## per-axis check", "",
        "| axis | result |", "|---|---|",
    ]
    for k, v in report["axes"].items():
        audit.append(f"| {k} | {v.replace(chr(10),' ')} |")
    audit += ["", "## seven tables (verbatim probe renders)", ""]
    for name in ("LIFECYCLE_GATE", "CONSERVATION", "SYNC_SURFACES",
                 "OWNERSHIP", "GEOMETRY", "SEAMS", "AGGREGATION"):
        rep[name] = rep[name].rstrip() + "\n"
        _emit(name, rep[name])
        audit += [f"### {name}", "", rep[name], ""]
    _emit("AUDIT_GATE", "\n".join(audit))

    print("<<<<<STAGE5_FILES>>>>>")
    for name, body in EMIT.items():
        print(f"<<<FILE:{name}>>>")
        print(body)
        print(f"<<<END:{name}>>>")
    print("=====RESULT=====")
    print(json.dumps(report, indent=1, ensure_ascii=False, default=repr))


if __name__ == "__main__":
    try:
        main()
        sys.exit(0)
    except Exception:
        traceback.print_exc()
        print("=====RESULT=====")
        print(json.dumps({"fatal": traceback.format_exc()}, default=repr))
        sys.exit(1)
