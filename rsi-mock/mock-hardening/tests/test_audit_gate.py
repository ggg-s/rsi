"""Tests for the v7 data-flow coverage gate (hardening.audit.gate)."""

import json

import pytest

from hardening.audit import entries, mine
from hardening.audit.gate import (
    NUMERIC_DOMAIN_VERTICES,
    STATE_OWNERS,
    AggregationProbe,
    AllocatorWitness,
    AuditGate,
    ClaimLedger,
    GeometryProbe,
    HandleLifetimeProbe,
    HopLedger,
    LatentLedger,
    OwnershipWitness,
    PhaseGate,
    RiskLedger,
    RiskSpec,
    ScenarioLedger,
    SeamProbe,
    StateOwnerLedger,
    ThresholdLedger,
    ThresholdSpec,
    Witness,
    lifecycle_phases,
    numeric_domain_vertices,
    phase_domain,
    phase_quantum,
    phase_vertices,
)
from hardening.audit.matrix import (
    EXEC,
    ConservationProbe,
    FlushWindowProbe,
    FlushWindowResult,
)


def _probe(name="probe"):
    """A tracked stand-in entry so M51 has a real call count to check."""
    def impl(v=None):
        return v
    wrapped = entries.track(impl, name=name)
    wrapped()
    return name


def _latent():
    return LatentLedger().declare_none("fixture records no unreachable mechanism")


# --------------------------------------------------------------------------
# M39 / M40
# --------------------------------------------------------------------------

def test_lifecycle_phase_set_is_fixed():
    assert lifecycle_phases() == (
        "admit", "prefix_lookup", "scan_and_stage", "allocate",
        "load_submit", "load_complete", "compute_step", "store",
        "finish_or_preempt", "evict_flush_reset",
    )
    assert phase_domain("scan_and_stage") == "step"
    assert phase_domain("store") == "logical_block"
    assert phase_domain("load_complete") == "event"


def test_phase_quantum_uses_each_phase_clock():
    assert phase_quantum("scan_and_stage", block_size=32, step_tokens=8) == 8
    assert phase_quantum("allocate", block_size=32, compress_ratio=4) == 128
    assert phase_quantum("store", block_size=32, compress_ratio=4) == 128
    assert phase_quantum("load_complete", block_size=32) == 1
    assert phase_quantum("admit", block_size=32) == 32


def test_phase_vertices_include_request_end_on_block_edge():
    verts = phase_vertices(32, request_tokens=1024)
    # the request ends exactly on the 32nd block: 1023 / 1024 / 1025
    assert {1023, 1024, 1025}.issubset(set(verts))
    assert 31 in verts and 32 in verts and 33 in verts


def test_phase_gate_refuses_to_drop_a_phase():
    with pytest.raises(AssertionError, match="lifecycle phases missing"):
        PhaseGate(vertices_by_phase={"admit": [1], "compute_step": [1]})


def test_phase_gate_completion_and_na_rules():
    gate = PhaseGate.from_geometry(
        block_size=32, compress_ratio=4, step_tokens=8, request_tokens=1024,
        required_entries={p: ("probe",) for p in lifecycle_phases()})
    assert gate.coverage()["unexplained"] > 0
    with pytest.raises(AssertionError, match="unexplained cells"):
        gate.assert_complete()

    entry = _probe()
    for phase, verts in gate.vertices_by_phase.items():
        for v in verts:
            gate.mark(phase, v, case="t", entry=entry, witness=(v, v))
    gate.assert_complete()
    cov = gate.coverage()
    assert cov["unexplained"] == 0

    with pytest.raises(AssertionError, match="counter==0"):
        gate.na("admit", gate.vertices_by_phase["admit"][0], "no events", 3,
                executor_attempt="DelayLeaf")
    gate.na("admit", gate.vertices_by_phase["admit"][0], "no events", 0,
            executor_attempt="DelayLeaf")
    assert "NA"  # sanity: did not raise

    with pytest.raises(KeyError):
        gate.mark("not_a_phase", 1, case="x", entry=_probe(), witness=(1, 1))


def test_phase_gate_render_shows_domain():
    gate = PhaseGate.from_geometry(block_size=32, step_tokens=8,
                                   request_tokens=256)
    text = gate.render()
    assert "scan_and_stage | step" in text
    assert "load_complete | event" in text


# --------------------------------------------------------------------------
# M42
# --------------------------------------------------------------------------

class _Obj:
    def __init__(self, name):
        self.name = name

    def submit(self):
        return 1

    def register(self):
        return 2

    def complete(self):
        return 3


def test_hop_ledger_refuses_to_shrink_the_hop_list():
    from hardening.audit.gate import DATA_PATH_ROLES
    with pytest.raises(AssertionError, match="fixed data-path roles missing"):
        HopLedger(["scheduler", "worker"])
    assert len(DATA_PATH_ROLES) == 6


def test_hop_ledger_requires_every_hop():
    ledger = HopLedger()
    ledger.bind("scheduler", _Obj("s"), submit="submit", register="register",
                complete="complete")
    with pytest.raises(AssertionError, match="unbound hops"):
        ledger.assert_complete()
    for role in ("producer", "allocator", "worker", "executor", "backend"):
        ledger.bind(role, _Obj(role), submit="submit", register="register",
                    complete="complete")
    ledger.assert_complete()
    assert "MISSING" not in ledger.render()


def test_hop_ledger_requires_surface_per_hop():
    ledger = HopLedger()
    for role in ("scheduler", "producer", "allocator", "worker", "executor",
                 "backend"):
        ledger.bind(role, _Obj(role), submit="submit", register="register",
                    complete="complete")
    with pytest.raises(AssertionError, match="without a barrier surface"):
        ledger.assert_covered({"scheduler:meta": _Sync()})
    ledger.assert_covered({"scheduler:meta": _Sync(), "worker:flush": _Sync(),
                           "backend:flush": _Sync(), "producer:scan": _Sync(),
                           "allocator:evict": _Sync(),
                           "executor:step": _Sync()})


def test_hop_ledger_unknown_role():
    ledger = HopLedger()
    with pytest.raises(KeyError):
        ledger.bind("gpu", _Obj("g"))


# --------------------------------------------------------------------------
# M43
# --------------------------------------------------------------------------

def test_ownership_witness_only_owned_changes():
    w = OwnershipWitness(owned=["owned"])
    owned = bytearray(b"AAAA")
    other = bytearray(b"BBBB")
    w.watch("owned", owned)
    w.watch("other", other)
    owned[:2] = b"ZZ"
    w.assert_only(["owned"])
    assert w.unchanged() == ["other"]


def test_ownership_witness_detects_stray_write():
    w = OwnershipWitness(owned=["owned"])
    owned = bytearray(b"AAAA")
    other = bytearray(b"BBBB")
    w.watch("owned", owned)
    w.watch("other", other)
    owned[0:1] = b"Z"
    other[0:1] = b"X"          # stray broadcast
    with pytest.raises(AssertionError, match="does not own"):
        w.assert_only(["owned"])


def test_ownership_witness_detects_missing_write():
    w = OwnershipWitness(owned=["a", "b"])
    w.watch("a", bytearray(b"1"))
    w.watch("b", bytearray(b"2"))
    w._snap["a"][0][0:1] = b"9"
    with pytest.raises(AssertionError, match="not written"):
        w.assert_only(["a", "b"])


def test_ownership_requires_owned_declaration():
    w = OwnershipWitness()
    w.watch("a", bytearray(b"1"))
    with pytest.raises(AssertionError, match="declare the slots"):
        w.assert_only()


# --------------------------------------------------------------------------
# M44
# --------------------------------------------------------------------------

def test_geometry_holds_and_violates():
    g = GeometryProbe()
    g.add("ok", width=33, block_tokens=32, max_tokens=1024)
    g.add("bad", width=1, block_tokens=32, max_tokens=128)
    assert [r.name for r in g.violations()] == ["bad"]
    with pytest.raises(AssertionError, match="geometry violations"):
        g.assert_clean()
    g2 = GeometryProbe()
    g2.add("ok", width=33, block_tokens=32, max_tokens=1024)
    g2.assert_clean()


# --------------------------------------------------------------------------
# M45
# --------------------------------------------------------------------------

class _Handle:
    def __init__(self):
        self.freed = False
        self.alive_flag = True


def _make_probe(strict_free: bool):
    h = _Handle()

    def allocate():
        return h

    def submit(_h):
        return None

    def free(x):
        x.freed = True
        x.alive_flag = False

    def read(x):
        if x.freed and strict_free:
            raise RuntimeError("use after free")
        return "data"

    def alive(x):
        return x.alive_flag

    return HandleLifetimeProbe(allocate, submit, free, read=read, alive=alive)


def test_handle_lifetime_clean_when_read_raises_after_free():
    res = _make_probe(strict_free=True).run()
    assert res.clean
    res.assert_clean()


def test_handle_lifetime_detects_read_after_free():
    res = _make_probe(strict_free=False).run()
    assert res.read_after_free
    with pytest.raises(AssertionError, match="readable after free"):
        res.assert_clean()


def test_handle_lifetime_run_is_idempotent():
    calls = {"alloc": 0}
    h = _Handle()

    def allocate():
        calls["alloc"] += 1
        return h

    probe = HandleLifetimeProbe(allocate, lambda _h: None,
                                lambda x: setattr(x, "freed", True),
                                read=lambda x: None, alive=lambda x: True)
    probe.run()
    probe.render()
    probe.run()
    assert calls["alloc"] == 1


# --------------------------------------------------------------------------
# M41
# --------------------------------------------------------------------------

def test_conservation_requires_independent_sources():
    probe = ConservationProbe()
    probe.law("same", 117, 117, phase="store",
              observed_source="ledger", expected_source="ledger")
    probe.assert_clean()               # numerically fine
    with pytest.raises(AssertionError, match="independent expected source"):
        probe.assert_independent()
    assert "SELF-CONSISTENT" in probe.render()

    probe2 = ConservationProbe()
    probe2.law("real", 117, 117, phase="store",
               observed_source="store_ledger",
               expected_source="token_progress/span")
    probe2.assert_independent()


def test_conservation_violation_at_independent_source():
    probe = ConservationProbe()
    probe.law("compress_stored", 0, 2, phase="store",
              observed_source="cpu_store_ledger",
              expected_source="fully_computed_blocks")
    assert [r.name for r in probe.violations()] == ["compress_stored"]


# --------------------------------------------------------------------------
# AuditGate bundle
# --------------------------------------------------------------------------

class _Sync:
    def assert_control(self):
        return self


def _declared(entry="probe"):
    """v8.3: every executed phase must declare the entries it exercises."""
    return {p: (entry,) for p in lifecycle_phases()}


def _allocator_na(reason="fixture binds no allocator"):
    return AllocatorWitness().not_applicable(reason)


#: Alias so the mechanical ``_gate(`` -> ``_gate(`` rewrite below does not
#: rewrite this helper into infinite recursion.
_Gate = AuditGate


def _gate(**kwargs):
    """v8.4: default the three between-run ledgers to a reasoned excuse.

    Tests that exercise those axes pass explicit ledgers instead.
    """
    kwargs.setdefault(
        "scenarios", ScenarioLedger().declare_none("fixture has no registry"))
    kwargs.setdefault(
        "thresholds", ThresholdLedger().declare_none("fixture has no caps"))
    kwargs.setdefault(
        "claims", ClaimLedger().declare_none("fixture carries no claims"))
    kwargs.setdefault(
        "risks", RiskLedger().declare_none("fixture has no risk registry"))
    return _Gate(**kwargs)


def _closed_phases():
    entry = _probe()
    g = PhaseGate.from_geometry(block_size=32, step_tokens=8,
                                request_tokens=64,
                                required_entries=_declared(entry))
    for p, verts in g.vertices_by_phase.items():
        for v in verts:
            g.mark(p, v, case="t", entry=entry, witness=(v, v))
    return g


def _closed_hops():
    l = HopLedger()
    for role in ("scheduler", "producer", "allocator", "worker", "executor",
                 "backend"):
        l.bind(role, _Obj(role), submit="submit", register="register",
               complete="complete")
    return l


def _surfaces():
    return {f"{role}:surface": _Sync()
            for role in ("scheduler", "producer", "allocator", "worker",
                         "executor", "backend")}


def _seams():
    p = SeamProbe()
    p.record("sched<-cfg", produced_form="RawConfig",
             witness=lambda: "OffloadConfig",
             raw=lambda: (_ for _ in ()).throw(AssertionError("raw form")),
             normalized=lambda: None)
    return p


def _aggregation():
    p = AggregationProbe()
    p.step(submitted=2, completed=1).step(submitted=4, completed=4)
    p.control(submitted=4, completed=3)
    return p


def _closed_owners():
    """M48: every state owner answered -- law, or a counted NA.

    These fixtures have no allocator, so the allocator owners are a counted
    NA (which also means M50 does not demand the CV14 witness here).
    """
    led = StateOwnerLedger()
    for role, _desc in STATE_OWNERS:
        if role in ("block_pool", "free_queue"):
            led.na(role, "no allocator on this fixture", trigger_count=0)
            continue
        led.bind(role, _Obj(role))
        led.law(role, f"{role}.internal")
    return led


def test_audit_gate_closes_only_when_every_table_is_filled():
    cons = ConservationProbe()
    cons.law("n", 1, 1, phase="allocate", observed_source="a",
             expected_source="b")
    gate = _gate(phases=_closed_phases(), conservation=cons,
                     hops=_closed_hops(), sync_surfaces=_surfaces(),
                     ownership=[OwnershipWitness(owned=["x"])],
                     geometry=GeometryProbe(), seams=_seams(),
                     aggregation=_aggregation(),
                     state_owners=_closed_owners(),
                     allocator=_allocator_na(), latent=_latent())
    gate.ownership[0].watch("x", bytearray(b"1"))
    gate.ownership[0]._snap["x"][0][0:1] = b"2"
    gate.assert_complete()

    empty = _gate(phases=_closed_phases(), conservation=cons,
                      hops=_closed_hops(), sync_surfaces={}, ownership=[],
                      state_owners=_closed_owners(),
                      allocator=_allocator_na(), latent=_latent())
    with pytest.raises(AssertionError, match="SYNC_SURFACES empty"):
        empty.assert_complete()


def test_audit_gate_requires_seam_and_aggregation_tables():
    cons = ConservationProbe()
    cons.law("n", 1, 1, phase="allocate", observed_source="a",
             expected_source="b")
    kwargs = dict(phases=_closed_phases(), conservation=cons,
                  hops=_closed_hops(), sync_surfaces=_surfaces(),
                  ownership=[OwnershipWitness(owned=["x"])],
                  geometry=GeometryProbe(), state_owners=_closed_owners(),
                  allocator=_allocator_na(), latent=_latent())
    kwargs["ownership"][0].watch("x", bytearray(b"1"))
    kwargs["ownership"][0]._snap["x"][0][0:1] = b"2"
    with pytest.raises(AssertionError, match="SEAMS missing"):
        _gate(seams=None, aggregation=_aggregation(), **kwargs
                  ).assert_complete()
    with pytest.raises(AssertionError, match="AGGREGATION missing"):
        _gate(seams=_seams(), aggregation=None, **kwargs
                  ).assert_complete()


def test_gate_reports_window_gap_but_skips_na_surfaces():
    """A sync window gap is a finding; a surface with no control is not."""
    cons = ConservationProbe()
    cons.law("n", 1, 1, phase="allocate", observed_source="a",
             expected_source="b")
    surfaces = {f"{role}:surface": _Sync()
                for role in ("scheduler", "producer", "allocator", "worker",
                             "executor", "backend")}
    surfaces["worker:surface"] = FlushWindowResult(
        unsubmitted_ok=True, submitted_unregistered_synced=0,
        registered_synced=1, completed_synced=1, window_gap=True)
    na = FlushWindowResult(unsubmitted_ok=True,
                           submitted_unregistered_synced=0,
                           registered_synced=0, completed_synced=1,
                           window_gap=False)
    na.na_reason = "no registered-state control"
    surfaces["producer:surface"] = na

    own = OwnershipWitness(owned=["x"])
    own.watch("x", bytearray(b"1"))
    own._snap["x"][0][0:1] = b"2"
    gate = _gate(phases=_closed_phases(), conservation=cons,
                     hops=_closed_hops(), sync_surfaces=surfaces,
                     ownership=[own], geometry=GeometryProbe(),
                     seams=_seams(), aggregation=_aggregation(),
                     state_owners=_closed_owners(),
                     allocator=_allocator_na(), latent=_latent())
    gate.assert_complete()
    found = "\n".join(gate.findings())
    assert "SYNC_SURFACES worker:surface" in found
    assert "producer:surface" not in found


def test_gate_separates_findings_from_completeness():
    """A real defect must not stop the gate; it belongs in findings()."""

    class FakeLifetime:
        def run(self):
            return self

        def findings(self):
            return ["handle read after free"]

    cons = ConservationProbe()
    cons.law("m", 1, 2, phase="store", observed_source="a",
             expected_source="b")
    geo = GeometryProbe()
    geo.add("narrow", width=1, block_tokens=32, max_tokens=64)
    own = OwnershipWitness(owned=["a"])
    own.watch("b", bytearray(b"1"))
    own.watch("a", bytearray(b"1"))
    own._snap["b"][0][0:1] = b"9"          # stray write
    agg = AggregationProbe()
    agg.step(submitted=2, completed=1).step(submitted=4, completed=3)
    agg.control(submitted=4, completed=3)

    gate = _gate(phases=_closed_phases(), conservation=cons,
                     hops=_closed_hops(), sync_surfaces=_surfaces(),
                     ownership=[own], geometry=geo, seams=_seams(),
                     aggregation=agg, lifetime={"h": FakeLifetime()},
                     state_owners=_closed_owners(),
                     allocator=_allocator_na(), latent=_latent())
    gate.assert_complete()                 # completeness is satisfied
    found = "\n".join(gate.findings())
    assert "needs 2 > width 1" in found
    assert "does not own" in found
    assert "observed 1 != expected 2" in found
    assert "final submitted 4 != completed 3" in found
    assert "handle read after free" in found
    with pytest.raises(AssertionError):
        gate.assert_no_findings()
    assert "narrow" in gate.render_findings()


# --------------------------------------------------------------------------
# M46 seam witness
# --------------------------------------------------------------------------

def test_seam_witnesses_normalization():
    p = SeamProbe()
    row = p.record(
        "consumer<-config", produced_form="RawConfig",
        witness=lambda: "GenerationConfig",
        raw=lambda: (_ for _ in ()).throw(ValueError("raw rejected")),
        normalized=lambda: None)
    assert row.verdict == "SEAM-WITNESSED"
    assert row.consumed_form == "GenerationConfig"
    p.assert_clean()
    assert "SEAM-WITNESSED" in p.render()


def test_seam_without_witness_is_rejected():
    p = SeamProbe()
    p.record("s", produced_form="X", witness=lambda: "", raw=lambda: None,
             normalized=lambda: None)
    with pytest.raises(AssertionError, match="UNWITNESSED"):
        p.assert_clean()


def test_seam_production_failure_is_rejected():
    p = SeamProbe()
    p.record("s", produced_form="X", witness=lambda: "Y", raw=lambda: None,
             normalized=lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(AssertionError, match="PRODUCTION-FAILS"):
        p.assert_clean()


def test_seam_form_contradiction_is_rejected():
    p = SeamProbe()
    p.record("s", produced_form="X", witness=lambda: "X",
             raw=lambda: (_ for _ in ()).throw(AssertionError("bad")),
             normalized=lambda: None)
    with pytest.raises(AssertionError, match="FORM-CONTRADICTION"):
        p.assert_clean()


def test_seam_empty_probe_is_rejected():
    with pytest.raises(AssertionError, match="no seam observed"):
        SeamProbe().assert_clean()


# --------------------------------------------------------------------------
# M47 cross-step aggregation
# --------------------------------------------------------------------------

def test_aggregation_detects_cross_step_loss():
    p = AggregationProbe()
    p.step(submitted=3, completed=1).step(submitted=5, completed=3)
    p.control(submitted=5, completed=4)
    with pytest.raises(AssertionError, match="final submitted 5 != completed 3"):
        p.assert_no_loss()


def test_aggregation_needs_two_boundaries():
    p = AggregationProbe()
    p.step(submitted=2, completed=2)
    p.control(submitted=2, completed=1)
    with pytest.raises(AssertionError, match="at least 2"):
        p.assert_observed()
    p.assert_no_loss()          # one balanced sample is not a loss finding


def test_aggregation_requires_sensitivity_control():
    p = AggregationProbe()
    p.step(submitted=1, completed=1).step(submitted=2, completed=2)
    with pytest.raises(AssertionError, match="no sensitivity control"):
        p.assert_sensitive()


def test_aggregation_control_must_actually_violate():
    p = AggregationProbe()
    p.step(submitted=1, completed=1).step(submitted=2, completed=2)
    p.control(submitted=2, completed=2)
    with pytest.raises(AssertionError, match="cannot detect a loss"):
        p.assert_sensitive()


def test_aggregation_rejects_completed_above_submitted():
    p = AggregationProbe()
    p.step(submitted=1, completed=2).step(submitted=2, completed=2)
    p.control(submitted=2, completed=1)
    with pytest.raises(AssertionError, match="completed 2 > submitted 1"):
        p.assert_no_loss()


# --------------------------------------------------------------------------
# M48 state-owner inventory + M40 numeric-domain vertices
# --------------------------------------------------------------------------

def test_state_owner_ledger_refuses_unbound_and_lawless_owners():
    led = StateOwnerLedger()
    with pytest.raises(AssertionError, match="state owners not instantiated"):
        led.assert_complete()

    for role, _desc in STATE_OWNERS:
        led.bind(role, _Obj(role))
    with pytest.raises(AssertionError, match="without an internal law"):
        led.assert_complete()

    with pytest.raises(AssertionError, match="bind the object"):
        StateOwnerLedger().law("block_pool", "free == len(queue)")


def test_state_owner_na_requires_zero_trigger_count():
    led = StateOwnerLedger()
    for role, _desc in STATE_OWNERS:
        led.bind(role, _Obj(role))
        led.law(role, f"{role}.internal")
    led.na("cpu_block_pool", "offload connector not instantiated",
           trigger_count=0)
    with pytest.raises(AssertionError, match="NA requires trigger_count==0"):
        led.na("worker", "no events", trigger_count=3)
    led.assert_complete()


def test_audit_gate_requires_state_owner_table():
    cons = ConservationProbe()
    cons.law("n", 1, 1, phase="allocate", observed_source="a",
             expected_source="b")
    kwargs = dict(phases=_closed_phases(), conservation=cons,
                  hops=_closed_hops(), sync_surfaces=_surfaces(),
                  ownership=[OwnershipWitness(owned=["x"])],
                  geometry=GeometryProbe(), seams=_seams(),
                  aggregation=_aggregation())
    kwargs["ownership"][0].watch("x", bytearray(b"1"))
    kwargs["ownership"][0]._snap["x"][0][0:1] = b"2"
    with pytest.raises(TypeError, match="state_owners"):
        _gate(**kwargs)


def test_numeric_domain_vertices_cover_nonpositive_requests():
    assert NUMERIC_DOMAIN_VERTICES == (-1, 0, 1)
    assert numeric_domain_vertices() == [-1, 0, 1]
    assert numeric_domain_vertices(8) == [-1, 0, 1, 8, 9]

    gate = PhaseGate.from_geometry(block_size=32, compress_ratio=4,
                                   step_tokens=8, request_tokens=1024)
    assert {-1, 0, 1}.issubset(set(gate.vertices_by_phase["allocate"]))
    assert {-1, 0, 1}.issubset(set(gate.vertices_by_phase["evict_flush_reset"]))
    # token-unit phases keep their own quantum; no synthetic numeric domain
    assert -1 not in gate.vertices_by_phase["compute_step"]


# ---------------------------------------------------------------- v8.1 rules

def test_mark_requires_witness_and_rejects_false_one():
    g = PhaseGate.from_geometry(block_size=32, compress_ratio=4,
                                step_tokens=8, request_tokens=256)
    entry = _probe()
    with pytest.raises(TypeError):
        g.mark("allocate", -1, "no witness")
    with pytest.raises(AssertionError, match="witness is false"):
        g.mark("allocate", -1, "bad", entry=entry,
               witness=Witness("delta", 9, 7))
    with pytest.raises(AssertionError, match="callable returned false"):
        g.mark("allocate", -1, "bad", entry=entry, witness=lambda: False)
    g.mark("allocate", -1, "ok", entry=entry, witness=Witness("delta", 7, 7))
    assert g._cells[("allocate", -1)].status == EXEC
    assert "delta" in g._cells[("allocate", -1)].witness


def test_na_requires_named_executor_attempt():
    g = PhaseGate.from_geometry(block_size=32, compress_ratio=4,
                                step_tokens=8, request_tokens=256)
    with pytest.raises(TypeError):
        g.na("admit", g.vertices_by_phase["admit"][0], "no events", 0)
    with pytest.raises(AssertionError, match="executor facility"):
        g.na("admit", g.vertices_by_phase["admit"][0], "no events", 0,
             executor_attempt="")
    g.na("admit", g.vertices_by_phase["admit"][0], "no events", 0,
         executor_attempt="DelayLeaf")
    assert "DelayLeaf" in g._cells[("admit", g.vertices_by_phase["admit"][0])].note


def test_block_pool_owner_forces_allocator_witness():
    led = StateOwnerLedger()
    for role, _desc in STATE_OWNERS:
        led.bind(role, _Obj(role)).law(f"{role}.internal")
    cons = ConservationProbe()
    cons.law("n", 1, 1, phase="allocate", observed_source="a",
             expected_source="b")
    own = OwnershipWitness(owned=["x"])
    own.watch("x", bytearray(b"1"))
    own._snap["x"][0][0:1] = b"2"
    gate = _gate(phases=_closed_phases(), conservation=cons,
                     hops=_closed_hops(), sync_surfaces=_surfaces(),
                     ownership=[own], geometry=GeometryProbe(), seams=_seams(),
                     aggregation=_aggregation(), state_owners=led,
                     allocator=None, latent=_latent())
    with pytest.raises(AssertionError, match="ALLOCATOR witness missing"):
        gate.assert_complete()


def test_allocator_witness_needs_vertices_and_clean_judge():
    from hardening import reset_cv14_ledger
    reset_cv14_ledger()
    w = AllocatorWitness()
    with pytest.raises(AssertionError, match="never installed"):
        w.assert_complete()
    w.install()
    with pytest.raises(AssertionError, match="ledger empty"):
        w.assert_complete()


def test_finalize_writes_machine_readable_artifact(tmp_path):
    cons = ConservationProbe()
    cons.law("n", 1, 1, phase="allocate", observed_source="a",
             expected_source="b")
    own = OwnershipWitness(owned=["x"])
    own.watch("x", bytearray(b"1"))
    own._snap["x"][0][0:1] = b"2"
    gate = _gate(phases=_closed_phases(), conservation=cons,
                     hops=_closed_hops(), sync_surfaces=_surfaces(),
                     ownership=[own], geometry=GeometryProbe(), seams=_seams(),
                     aggregation=_aggregation(), state_owners=_closed_owners(),
                     allocator=_allocator_na(), latent=_latent())
    out = tmp_path / "gate.json"
    gate.finalize(str(out))
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["protocol"] == "v8.5"
    assert "scenarios" in data and "thresholds" in data and "claims" in data
    assert "risks" in data
    # v8.5: the eight tables assert_complete() validates must be re-minable.
    for key in ("conservation", "hops", "sync_surfaces", "ownership",
                "geometry", "lifetime", "seams", "aggregation"):
        assert key in data, f"gate.json omits {key}"
    assert data["latent"]["none_reason"]
    assert data["run_id"]
    assert data["phases"]["coverage"]["unexplained"] == 0
    assert data["state_owners"]["block_pool"]["na_reason"]
    # v8.5: the artifact the gate writes must not raise the re-minability or
    # second-registry signals (the fixture itself may still be thin).
    ids = {s["id"] for s in mine.mine(data)}
    assert not (ids & {"table_unserialized", "risk_axis_silent",
                       "risk_unanswered", "risk_all_na"}), ids


# ---------------------------------------------------------------- v8.2 rules

def test_m51_mark_requires_a_counted_entry():
    g = PhaseGate.from_geometry(block_size=32, step_tokens=8,
                                request_tokens=64)
    with pytest.raises(TypeError):
        g.mark("allocate", -1, "no entry", witness=(1, 1))
    with pytest.raises(AssertionError, match="never called"):
        g.mark("allocate", -1, "ghost", entry="never_tracked",
               witness=(1, 1))
    entry = _probe("alloc_probe")
    g.mark("allocate", -1, "real", entry=entry, witness=(1, 1))
    assert g._cells[("allocate", -1)].entry == entry


def test_m51_phase_entry_must_actually_execute():
    decl = _declared("reset")
    decl["evict_flush_reset"] = ("evict_blocks", "reset")
    g = PhaseGate.from_geometry(block_size=32, step_tokens=8,
                                request_tokens=64,
                                required_entries=decl)
    reset_entry = _probe("reset")
    for p, verts in g.vertices_by_phase.items():
        for v in verts:
            g.mark(p, v, case="reset-clean", entry=reset_entry,
                   witness=(v, v))
    with pytest.raises(AssertionError, match="declared entry 'evict_blocks'"):
        g.assert_complete()

    with pytest.raises(AssertionError, match="not one of the phase's"):
        g.mark("evict_flush_reset", -1, "x", entry="get_new_blocks",
               witness=(1, 1))


def test_m52_rejects_a_witness_stamped_across_vertices():
    g = PhaseGate.from_geometry(block_size=32, step_tokens=8,
                                request_tokens=64,
                                required_entries=_declared("stamp"))
    entry = _probe("stamp")
    for p, verts in g.vertices_by_phase.items():
        for v in verts:
            g.mark(p, v, case="reset-clean", entry=entry,
                   witness=Witness("reset-clean", True, True))
    with pytest.raises(AssertionError, match="stamped on"):
        g.assert_complete()

    g2 = PhaseGate.from_geometry(block_size=32, step_tokens=8,
                                 request_tokens=64,
                                 required_entries=_declared("stamp"))
    for p, verts in g2.vertices_by_phase.items():
        for v in verts:
            g2.mark(p, v, case="reset-clean", entry=entry,
                    witness=Witness("reset-clean", True, True),
                    vertex_invariant=True)
    g2.assert_complete()


def test_latent_ledger_requires_records_or_a_reason():
    with pytest.raises(AssertionError, match="LATENT ledger empty"):
        LatentLedger().assert_recorded()
    with pytest.raises(AssertionError, match="requires a reason"):
        LatentLedger().declare_none("")
    led = LatentLedger()
    with pytest.raises(AssertionError, match="blank"):
        led.record("popleft_n", where="kv_cache_utils", mechanism="counter",
                   unreachable_because="", evidence="e", next_check="n")
    led.record("popleft_n", where="kv_cache_utils.popleft_n",
               mechanism="counter -= n inflates for n<0; tail sentinel leaks",
               unreachable_because="get_new_blocks guards n<=0",
               evidence="real queue: counter 512->513, then popleft_n(3) -> "
                        "[0,1,-1]",
               next_check="re-run when a new caller reaches popleft_n")
    led.assert_recorded()
    with pytest.raises(AssertionError, match="recorded twice"):
        led.record("popleft_n", where="w", mechanism="m",
                   unreachable_because="u", evidence="e", next_check="n")


def test_miner_flags_the_pathologies_that_hid_defects():
    payload = {
        "protocol": "v8.2", "_finalized": False,
        "_finalize_error": "3 unexplained cells",
        "phases": {
            "coverage": {"total": 3, "exec": 2, "na": 1,
                         "unexplained": 1},
            "required_entries": {"evict_flush_reset": ["evict_blocks"]},
            "cells": [
                {"phase": "evict_flush_reset", "vertex": 1, "status": "EXEC",
                 "case": "reset-clean", "witness": "same", "entry": "reset",
                 "vertex_invariant": False},
                {"phase": "evict_flush_reset", "vertex": -1, "status": "EXEC",
                 "case": "reset-clean", "witness": "same", "entry": "reset",
                 "vertex_invariant": False},
                {"phase": "admit", "vertex": 1, "status": "NA", "case": "",
                 "witness": "", "entry": "", "vertex_invariant": False},
            ],
        },
        "allocator": {"installed": True, "ledger": [
            {"n_requested": -1, "counter_before": 254, "counter_after": 255,
             "list_len_before": 254, "list_len_after": 254},
            {"n_requested": 0}, {"n_requested": 1}]},
        "state_owners": {"block_pool": {"bound": False, "na_reason": None}},
        "latent": {},
    }
    ids = {s["id"] for s in mine.mine(payload)}
    assert {"unclosed_gate", "unexplained_cells", "phase_entry_gap",
            "stamped_witness", "na_only_phase", "allocator_counter_drift",
            "owners_missing", "latent_axis_silent"}.issubset(ids)


def _v85_tables():
    """The eight tables + second registry a v8.5 artifact must serialise."""
    return {
        "conservation": {"records": []},
        "hops": {"label": "data-path", "hops": {}},
        "sync_surfaces": {},
        "ownership": [],
        "geometry": {"label": "geometry", "rows": []},
        "lifetime": {},
        "seams": {"label": "seams", "rows": []},
        "aggregation": {"label": "aggregation", "samples": []},
        "risks": {"rows": [{"id": "R-F1", "verdict": "EXEC",
                            "evidence": "case c1"}],
                  "unanswered": [], "none_reason": ""},
    }


def test_miner_is_clean_on_a_well_formed_artifact(tmp_path):
    good = {
        **_v85_tables(),
        "protocol": "v8.5", "_finalized": True,
        "phases": {"coverage": {"total": 2, "exec": 2, "na": 0,
                                "unexplained": 0},
                   "required_entries": {"evict_flush_reset": ["evict_blocks"]},
                   "cells": [
                       {"phase": "evict_flush_reset", "vertex": -1,
                        "status": "EXEC", "case": "evict-neg",
                        "witness": "(-1, 0, True)", "entry": "evict_blocks",
                        "vertex_invariant": False},
                       {"phase": "evict_flush_reset", "vertex": 1,
                        "status": "EXEC", "case": "evict-one",
                        "witness": "(1, 1, False)", "entry": "evict_blocks",
                        "vertex_invariant": False}]},
        "allocator": {"installed": True, "ledger": [
            {"n_requested": -1, "counter_before": 8, "counter_after": 8,
             "list_len_before": 8, "list_len_after": 8},
            {"n_requested": 0}, {"n_requested": 1}]},
        "state_owners": {"block_pool": {"bound": True,
                                        "laws": ["free==len(queue)"]}},
        "latent": {"records": [], "none_reason": "no unreachable mechanism"},
        "scenarios": {"rows": [{"id": "s1", "status": "EXEC",
                                "cases": ["c1", "c2"],
                                "evidence": "req=64"}],
                      "uncovered": [], "none_reason": ""},
        "thresholds": {"rows": [{"id": "t1", "side": "at", "status": "EXEC",
                                 "observed": "64", "evidence": "c1"},
                                {"id": "t1", "side": "above", "status": "EXEC",
                                 "observed": "65", "evidence": "c2"}],
                       "missing_sides": [], "none_reason": ""},
        "claims": {"rows": [{"id": "c1", "kind": "OPEN",
                             "evidence": "awaiting rerun"}],
                   "none_reason": ""},
    }
    path = tmp_path / "gate.json"
    path.write_text(json.dumps(good), encoding="utf-8")
    res = mine.mine_file(str(path))
    assert res["counts"]["BLOCKER"] == 0
    assert res["signals"] == []


def _conforming_artifact():
    return {
        **_v85_tables(),
        "protocol": "v8.5", "_finalized": True,
        "phases": {"coverage": {"total": 2, "exec": 2, "na": 0,
                                "unexplained": 0},
                   "required_entries": {"evict_flush_reset": ["evict_blocks"]},
                   "cells": [
                       {"phase": "evict_flush_reset", "vertex": -1,
                        "status": "EXEC", "case": "evict-neg",
                        "witness": "(-1, 0, True)", "entry": "evict_blocks",
                        "vertex_invariant": False},
                       {"phase": "evict_flush_reset", "vertex": 1,
                        "status": "EXEC", "case": "evict-one",
                        "witness": "(1, 1, False)", "entry": "evict_blocks",
                        "vertex_invariant": False}]},
        "allocator": {"installed": True, "ledger": [
            {"n_requested": -1, "counter_before": 8, "counter_after": 8,
             "list_len_before": 8, "list_len_after": 8},
            {"n_requested": 0}, {"n_requested": 1}]},
        "state_owners": {"block_pool": {"bound": True,
                                        "laws": ["free==len(queue)"]}},
        "latent": {"records": [], "none_reason": "no unreachable mechanism"},
        "scenarios": {"rows": [{"id": "s1", "status": "EXEC",
                                "cases": ["c1", "c2"],
                                "evidence": "req=64"}],
                      "uncovered": [], "none_reason": ""},
        "thresholds": {"rows": [{"id": "t1", "side": "at", "status": "EXEC",
                                 "observed": "64", "evidence": "c1"},
                                {"id": "t1", "side": "above", "status": "EXEC",
                                 "observed": "65", "evidence": "c2"}],
                       "missing_sides": [], "none_reason": ""},
        "claims": {"rows": [{"id": "c1", "kind": "OPEN",
                             "evidence": "awaiting rerun"}],
                   "none_reason": ""},
    }


def test_miner_cli_fails_on_any_signal(tmp_path):
    bad = {"_finalized": False, "phases": {"coverage": {"unexplained": 1},
                                           "cells": []}}
    badp = tmp_path / "bad.json"
    badp.write_text(json.dumps(bad), encoding="utf-8")
    assert mine.main([str(badp), "--json"]) == 1

    good = _conforming_artifact()
    goodp = tmp_path / "good.json"
    goodp.write_text(json.dumps(good), encoding="utf-8")
    assert mine.main([str(goodp), "--json"]) == 0

    # v8.3: WEAK is not advisory -- a single WEAK signal fails the round.
    weak = _conforming_artifact()
    weak["latent"] = {}
    weakp = tmp_path / "weak.json"
    weakp.write_text(json.dumps(weak), encoding="utf-8")
    assert {s["severity"] for s in mine.mine(weak)} == {mine.WEAK}
    assert mine.main([str(weakp), "--json"]) == 1


# ---------------------------------------------------------------- v8.3 rules

def test_v83_executed_phase_must_declare_its_entries():
    g = PhaseGate.from_geometry(block_size=32, step_tokens=8,
                                request_tokens=64,
                                required_entries={"admit": ("probe",)})
    entry = _probe()
    for p, verts in g.vertices_by_phase.items():
        for v in verts:
            g.mark(p, v, case="t", entry=entry, witness=(v, v))
    with pytest.raises(AssertionError, match="no required_entries"):
        g.assert_complete()


def test_v83_allocator_witness_is_a_required_argument():
    with pytest.raises(TypeError, match="allocator"):
        _gate(phases=_closed_phases(), conservation=ConservationProbe(),
                  hops=_closed_hops(), sync_surfaces=_surfaces(),
                  ownership=[], state_owners=_closed_owners(),
                  latent=_latent())


def test_v83_allocator_na_is_rejected_when_the_pool_is_bound():
    led = StateOwnerLedger()
    for role, _desc in STATE_OWNERS:
        led.bind(role, _Obj(role)).law(f"{role}.internal")
    cons = ConservationProbe()
    cons.law("n", 1, 1, phase="allocate", observed_source="a",
             expected_source="b")
    own = OwnershipWitness(owned=["x"])
    own.watch("x", bytearray(b"1"))
    own._snap["x"][0][0:1] = b"2"
    gate = _gate(phases=_closed_phases(), conservation=cons,
                     hops=_closed_hops(), sync_surfaces=_surfaces(),
                     ownership=[own], geometry=GeometryProbe(), seams=_seams(),
                     aggregation=_aggregation(), state_owners=led,
                     allocator=_allocator_na(), latent=_latent())
    with pytest.raises(AssertionError, match="declared not applicable"):
        gate.assert_complete()


def test_v83_allocator_na_requires_a_reason_and_is_exclusive():
    with pytest.raises(AssertionError, match="requires a checkable reason"):
        AllocatorWitness().not_applicable("")
    with pytest.raises(AssertionError, match="cannot be both"):
        AllocatorWitness().not_applicable("no pool").install()
    assert AllocatorWitness().not_applicable("no pool").is_not_applicable


def test_v83_all_na_phase_may_declare_entries_without_exec_cells():
    g = PhaseGate.from_geometry(block_size=32, step_tokens=8,
                                request_tokens=64,
                                required_entries=_declared())
    entry = _probe()
    for p, verts in g.vertices_by_phase.items():
        for v in verts:
            if p == "compute_step":
                g.na(p, v, "no executor probe", counter=0,
                     executor_attempt="DelayLeaf")
            else:
                g.mark(p, v, case="t", entry=entry, witness=(v, v))
    g.assert_complete()   # NA documents unreachability; no EXEC cell to check


def test_v83_miner_ignores_declared_all_na_phases():
    art = _conforming_artifact()
    art["phases"]["required_entries"]["compute_step"] = ["execute_model"]
    art["phases"]["cells"].append(
        {"phase": "compute_step", "vertex": 0, "status": "NA",
         "case": "na", "witness": "na", "entry": "",
         "vertex_invariant": False})
    ids = {s["id"] for s in mine.mine(art)}
    assert "phase_entry_gap" not in ids


def test_v83_miner_flags_an_undeclared_allocator():
    payload = _conforming_artifact()
    payload.pop("allocator")
    ids = {s["id"] for s in mine.mine(payload)}
    assert "allocator_undeclared" in ids

    payload = _conforming_artifact()
    payload["allocator"] = {"installed": False,
                            "not_applicable_reason": "no pool",
                            "ledger": []}
    ids = {s["id"] for s in mine.mine(payload)}
    assert "allocator_excused_but_bound" in ids


# ---------------------------------------------------------------- v8.4 rules

def test_v84_the_three_between_run_ledgers_are_required_arguments():
    import inspect
    params = inspect.signature(AuditGate.__init__).parameters
    for name in ("scenarios", "thresholds", "claims"):
        assert name in params, f"{name} is not an AuditGate argument"
        assert params[name].default is inspect.Parameter.empty, (
            f"{name} has a default; a table that may be omitted will be "
            "omitted")


def test_v84_scenario_ledger_answers_every_registered_scenario():
    led = ScenarioLedger(required=("r1", "r2"))
    led.record("r1", evidence="prompt=380", cases=("c1", "c2"))
    with pytest.raises(AssertionError, match="neither executed nor excused"):
        led.assert_complete()
    led.na("r2", reason="no offload in PD-unified form; 0 stores observed")
    led.assert_complete()
    assert led.uncovered == []


def test_v84_scenario_record_needs_a_case_and_evidence():
    led = ScenarioLedger(required=("r1",))
    with pytest.raises(AssertionError, match="at least one case"):
        led.record("r1", evidence="e")
    with pytest.raises(AssertionError, match="evidence is blank"):
        led.record("r1", evidence="  ", cases=("c1",))


def test_v84_scenario_rejects_unregistered_ids_and_silence():
    led = ScenarioLedger(required=("r1",))
    with pytest.raises(AssertionError, match="not in the registry"):
        led.record("typo", evidence="e", cases=("c1",))
    with pytest.raises(AssertionError, match="SCENARIO ledger silent"):
        ScenarioLedger().assert_complete()


def test_v84_scenario_ledger_reads_the_manifest():
    led = ScenarioLedger.load_required(profile="166_v7.2")
    assert "166-r2-partial-page" in led.required
    assert "166-r5-preempt-window" in led.required
    assert "c48-001-hybrid-load-fail" not in led.required


def test_v84_single_case_scenario_is_a_weak_signal():
    art = _conforming_artifact()
    art["scenarios"]["rows"] = [{"id": "s1", "status": "EXEC",
                                 "cases": ["only-one"], "evidence": "e"}]
    ids = {s["id"] for s in mine.mine(art)}
    assert "scenario_single_case" in ids


def test_v84_threshold_ledger_answers_both_sides():
    spec = ThresholdSpec("keep-alive-cap",
                         "copy_backend.py::len(self._keep_alive) > 64", "64")
    led = ThresholdLedger(required=(spec,))
    led.record("keep-alive-cap", side="at", observed=64, evidence="case-a")
    with pytest.raises(AssertionError, match="side\\(s\\) never answered"):
        led.assert_complete()
    led.record("keep-alive-cap", side="below", observed=63, evidence="case-b")
    led.assert_complete()


def test_v84_threshold_records_need_an_observed_value():
    spec = ThresholdSpec("cap", "src.py::cap", "8")
    led = ThresholdLedger(required=(spec,))
    with pytest.raises(AssertionError, match="observed value is blank"):
        led.record("cap", side="at", observed="", evidence="c1")
    with pytest.raises(AssertionError, match="is not one of"):
        led.record("cap", side="unknown", observed=8, evidence="c1")


def test_v84_missing_threshold_side_is_mined():
    art = _conforming_artifact()
    art["thresholds"] = {
        "rows": [{"id": "t1", "side": "at", "status": "EXEC",
                  "observed": "64", "evidence": "c1"}],
        "missing_sides": ["t1@above"], "none_reason": ""}
    ids = {s["id"] for s in mine.mine(art)}
    assert "threshold_side_missing" in ids


def test_v84_claim_fixed_needs_control_and_rerun():
    led = ClaimLedger()
    with pytest.raises(AssertionError, match="needs control"):
        led.record("popleft", subject="counter inflation", kind="FIXED",
                   evidence="block_pool.py:553", rerun="166-fix/2026-11-24")
    with pytest.raises(AssertionError, match="needs rerun"):
        led.record("popleft", subject="counter inflation", kind="REFUTED",
                   evidence="x", control="undo guard -> red")
    led.record("popleft", subject="counter inflation", kind="FIXED",
               evidence="block_pool.py:553", control="undo guard -> red",
               rerun="166-fix/2026-11-24")
    led.assert_complete()


def test_v84_claim_axis_silent_is_a_blocker():
    art = _conforming_artifact()
    art.pop("claims")
    sigs = {s["id"]: s["severity"] for s in mine.mine(art)}
    assert sigs.get("claim_axis_silent") == "BLOCKER"


def test_v84_unverified_claim_is_mined():
    art = _conforming_artifact()
    art["claims"] = {"rows": [{"id": "c1", "kind": "FIXED",
                               "evidence": "diff only", "control": "",
                               "rerun": ""}], "none_reason": ""}
    ids = {s["id"] for s in mine.mine(art)}
    assert "claim_unverified" in ids


# ---------------------------------------------------------------- v8.5 rules

def test_v85_risk_ledger_answers_every_registered_risk():
    led = RiskLedger(required=(RiskSpec("R-F1", "coordinator.py:find_hit"),))
    with pytest.raises(AssertionError, match="unanswered"):
        led.assert_complete()
    led.record("R-F1", verdict="EXEC", evidence="case c1, coordinator.py:496")
    led.assert_complete()
    assert led.to_json()["rows"][0]["verdict"] == "EXEC"


def test_v85_risk_na_must_go_through_reason_form():
    led = RiskLedger(required=(RiskSpec("R-F2", "manager.py:355"),))
    with pytest.raises(AssertionError, match="go through na"):
        led.record("R-F2", verdict="NA", evidence="x")
    with pytest.raises(AssertionError, match="reason"):
        led.na("R-F2", reason="  ")
    led.na("R-F2", reason="cp_world_size==1 on this build")
    assert led.to_json()["rows"][0]["verdict"] == "NA"


def test_v85_risk_declare_none_refused_while_registered():
    led = RiskLedger(required=(RiskSpec("R-F4", "block_pool.py:637"),))
    with pytest.raises(AssertionError, match="refused"):
        led.declare_none("nothing here")


def test_v85_risk_ledger_silent_is_refused():
    with pytest.raises(AssertionError, match="RISK ledger silent"):
        RiskLedger().assert_complete()
    RiskLedger().declare_none("site has no risk registry").assert_complete()


def test_v85_gate_makes_the_risk_ledger_mandatory():
    import inspect
    sig = inspect.signature(AuditGate.__init__)
    assert "risks" in sig.parameters
    assert sig.parameters["risks"].default is inspect.Parameter.empty


def test_v85_risk_axis_silent_and_unanswered_are_blockers():
    art = _conforming_artifact()
    art.pop("risks")
    sev = {s["id"]: s["severity"] for s in mine.mine(art)}
    assert sev.get("risk_axis_silent") == "BLOCKER"

    art = _conforming_artifact()
    art["risks"] = {"rows": [], "unanswered": ["R-F1", "R-F2"],
                    "none_reason": ""}
    sev = {s["id"]: s["severity"] for s in mine.mine(art)}
    assert sev.get("risk_unanswered") == "BLOCKER"


def test_v85_all_na_risk_axis_is_watched():
    art = _conforming_artifact()
    art["risks"] = {"rows": [{"id": "R-F1", "verdict": "NA",
                              "evidence": "n/a"}],
                    "unanswered": [], "none_reason": ""}
    sev = {s["id"]: s["severity"] for s in mine.mine(art)}
    assert sev.get("risk_all_na") == "WEAK"


def test_v85_unserialised_table_is_a_blocker():
    art = _conforming_artifact()
    art.pop("hops")
    sev = {s["id"]: s["severity"] for s in mine.mine(art)}
    assert sev.get("table_unserialized") == "BLOCKER"


def test_v85_audit_package_reexports_witness_and_risk():
    import hardening.audit as A
    assert A.Witness is Witness
    assert A.AllocatorWitness is AllocatorWitness
    assert A.RiskLedger is RiskLedger
    assert A.RiskSpec is RiskSpec
    assert A.RISK_CONFIRMED == "CONFIRMED"
