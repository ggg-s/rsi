"""Unit tests for the structural coverage primitives (no vllm required)."""

from types import SimpleNamespace

import pytest

from hardening.audit.matrix import (
    CallOrderWitness, ConservationProbe, FlushWindowProbe, PhaseMatrix,
    barrier_surfaces, granularity_vertices, logical_block_tokens,
    public_lifecycle,
)


def test_logical_block_tokens_reads_present_factors_only():
    assert logical_block_tokens(SimpleNamespace(block_size=32)) == 32
    assert logical_block_tokens(
        SimpleNamespace(block_size=32, compress_ratio=None)) == 32
    assert logical_block_tokens(
        SimpleNamespace(block_size=32, compress_ratio=4)) == 128
    assert logical_block_tokens(
        SimpleNamespace(block_size=32, compress_ratio=128)) == 4096
    # a group spec is accepted transparently
    grp = SimpleNamespace(kv_cache_spec=SimpleNamespace(
        block_size=32, compress_ratio=4))
    assert logical_block_tokens(grp) == 128
    # extra runtime factors multiply in
    assert logical_block_tokens(
        SimpleNamespace(block_size=32, compress_ratio=4), cp_world_size=2) == 256


def test_granularity_vertices_are_k_minus_1_k_plus_1():
    assert granularity_vertices(32, ks=(1, 2)) == [31, 32, 33, 63, 64, 65]
    with pytest.raises(ValueError):
        granularity_vertices(0)


def test_phase_matrix_requires_full_coverage():
    m = PhaseMatrix(phases=["admit", "compute", "finish"], vertices=[31, 32, 33])
    assert len(m.unexplained) == 9
    m.mark("admit", 32, case="case_admit")
    m.na("compute", 31, reason="path not reachable", counter=0)
    assert m.coverage()["exec"] == 1
    assert m.coverage()["na"] == 1
    assert m.coverage()["unexplained"] == 7
    with pytest.raises(AssertionError):
        m.assert_complete()
    with pytest.raises(AssertionError):
        m.na("compute", 32, reason="x", counter=3)  # counter must be 0
    with pytest.raises(KeyError):
        m.mark("bogus", 32, case="c")
    for p in ("admit", "compute", "finish"):
        for v in (31, 32, 33):
            if (p, v) not in m.unexplained:
                continue
            m.mark(p, v, case="c")
    m.assert_complete()
    assert m.coverage()["unexplained"] == 0
    assert "| admit |" in m.render()


def test_conservation_probe_flags_unexplained_violations():
    p = ConservationProbe()
    assert p.holds("stored", 2, 2)
    p.law("stored_at_scan", 0, 2, phase="store")
    with pytest.raises(AssertionError):
        p.assert_clean()
    assert p.violations()
    assert p.unexplained_violations()
    p.records.clear()
    p.law("cursor_clamp", 2, 3, phase="scan",
          explanation="implementation clamps to len(list)")
    p.assert_clean()  # explained violations are allowed but recorded
    assert "VIOLATED" in p.render()


def test_flush_window_probe_detects_unregistered_window():
    state = {"submitted": 0, "registered": 0, "completed": 0, "flushed": 0}

    probe = FlushWindowProbe(
        submit=lambda: state.__setitem__("submitted", 1),
        register=lambda: state.__setitem__("registered", 1),
        flush=lambda: state.__setitem__(
            "flushed", state["registered"] + state["completed"]),
        synced=lambda: state["flushed"],
        completion=lambda: state.__setitem__("completed", 1),
    )
    res = probe.run()
    assert res.unsubmitted_ok is True
    assert res.submitted_unregistered_synced == 0
    assert res.window_gap is True
    assert res.verdict == "WINDOW_GAP"
    res.assert_control()


def test_flush_window_probe_covered_implementation():
    state = {"submitted": 0, "registered": 0, "flushed": 0}

    def flush():
        state["flushed"] = state["submitted"] + state["registered"]

    probe = FlushWindowProbe(
        submit=lambda: state.__setitem__("submitted", 1),
        register=lambda: state.__setitem__("registered", 1),
        flush=flush,
        synced=lambda: state["flushed"],
    )
    res = probe.run()
    assert res.window_gap is False
    assert res.verdict == "COVERED"


def test_flush_window_probe_requires_control():
    probe = FlushWindowProbe(
        submit=lambda: None, register=lambda: None, flush=lambda: None,
        synced=lambda: 0)
    with pytest.raises(AssertionError):
        probe.run().assert_control()


def test_flush_window_na_when_flush_cannot_sync_by_construction():
    """A dead-flush surface has no control; NA is not a CONFIRMED window."""
    probe = FlushWindowProbe(
        submit=lambda: None, register=lambda: None, flush=lambda: None,
        synced=lambda: 0)
    res = probe.run()
    res.na_reason = "hardware leaf turns stream wait into a no-op"
    assert res.verdict == "NA"
    res.assert_control()          # must not raise: nothing to control
    res.window_gap = True
    assert res.verdict == "NA"    # NA outranks a spurious gap reading


def test_call_order_witness_makes_ordering_executable():
    w = CallOrderWitness("store")
    w.note("schedule")
    w.note("scan")
    w.note("update_output")
    w.note("hash_staged")
    w.assert_order("scan", "hash_staged")
    with pytest.raises(AssertionError):
        w.assert_order("hash_staged", "scan")
    with pytest.raises(AssertionError):
        w.assert_order("missing", "scan")
    assert w.describe().startswith("schedule -> scan")


class _Surface:
    def flush(self):
        ...

    def sync_events(self):
        ...

    def wait_done(self):
        ...

    def admit(self):
        ...

    @property
    def private_attr(self):
        return 1

    def _hidden(self):
        ...


def test_public_surface_and_barrier_enumeration_are_structural():
    names = public_lifecycle(_Surface())
    assert "flush" in names and "admit" in names
    assert "_hidden" not in names
    barriers = barrier_surfaces([_Surface()])
    assert "_Surface.flush" in barriers
    assert "_Surface.wait_done" in barriers
    assert "_Surface.admit" not in barriers
