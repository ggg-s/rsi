"""Data-flow coverage gate (v7).

The v6 matrix forced a *component* to be swept phase by phase.  That still
lets an auditor shrink the object of study: whatever phase does not live on
the chosen object is quietly dropped (store scanning, request finish, the
worker's flush, ownership of broadcast writes, table geometry, handle
lifetimes).  The primitives here make those omissions *structural failures*
instead of judgement calls.

Nothing in this module knows a module name, a function name or a defect.  The
caller supplies geometry, objects and adapters; the gate refuses to close
while any of the following is missing:

  M39  the fixed request-lifecycle phase set
  M40  per-phase clock-domain vertices (incl. the finish/evict edges)
  M41  conservation laws whose expected value comes from an independent source
  M42  every hop of the data path, with its submit / register / complete facets
  M43  an ownership witness for every broadcast / batch write
  M44  table geometry invariants (width x block span vs the longest request)
  M45  handle lifetime through allocate / submit / free / complete-after-free
  M46  the producer->consumer normalization seam, witnessed at the entry
  M47  cross-step no-loss over accumulating tables, with sensitivity control
  M48  every state owner instantiated, each carrying an internal law or a
       counted NA -- a missing *row* is a failure, not just a blank cell
  M49  every marked cell carries an executed invariant (observed == expected);
       "the call returned" is not a witness.  A cell marked without one is
       rejected, and a witness that evaluates false is rejected too.
  M50  an allocator audit must attach the CV14 allocator-conservation
       witness: the numeric-domain vertices (-1 / 0 / 1) must appear in the
       ledger and judging must come back clean.
  M51  every executed cell names the public entry it exercised, and that
       entry was actually called (``hardening.audit.entries.track``).  A phase
       whose declared entries include ``evict_blocks`` cannot be closed by a
       case that only ran ``reset`` -- that is how the first v8.1 fix-site
       report marked 18 evict cells green while ``evict_blocks(-1)`` was
       never executed.
  M52  a witness may not be stamped verbatim across vertices: if the same
       witness text is recorded for two or more vertices, every such cell
       must declare ``vertex_invariant=True`` (only legitimate for an entry
       with no vertex parameter, e.g. ``reset()``).  Otherwise the observed
       value must include the vertex so the report proves the vertex was
       parameterized.

M40 additionally sweeps the numeric domain of every cross-boundary integer
parameter (0 / +-1 / max), because a boundary in token units is not a
boundary in allocation-request units.

Deliberately dependency-free.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import entries
from .matrix import (
    EXEC,
    NA,
    UNEXPLAINED,
    Cell,
    ConservationProbe,
    granularity_vertices,
    jsonable,
)
from .obligations import (
    ClaimLedger,
    RiskLedger,
    RiskSpec,
    ScenarioLedger,
    ThresholdLedger,
    ThresholdSpec,
)

__all__ = [
    "LIFECYCLE_PHASES",
    "DATA_PATH_ROLES",
    "STATE_OWNERS",
    "NUMERIC_DOMAIN_VERTICES",
    "lifecycle_phases",
    "phase_domain",
    "phase_quantum",
    "phase_vertices",
    "numeric_domain_vertices",
    "Witness",
    "PhaseGate",
    "AllocatorWitness",
    "LatentHazard",
    "LatentLedger",
    "ScenarioLedger",
    "ThresholdLedger",
    "ThresholdSpec",
    "ClaimLedger",
    "RiskLedger",
    "RiskSpec",
    "clone",
    "HopLedger",
    "OwnershipWitness",
    "GeometryRow",
    "GeometryProbe",
    "HandleLifetimeProbe",
    "LifetimeResult",
    "SeamProbe",
    "SeamRow",
    "AggregationProbe",
    "AuditGate",
]


# --------------------------------------------------------------------------
# M39 / M40: lifecycle phases and their clocks
# --------------------------------------------------------------------------

# (phase, owner role, clock domain)
LIFECYCLE_PHASES: tuple[tuple[str, str, str], ...] = (
    ("admit", "scheduler", "request"),
    ("prefix_lookup", "scheduler", "logical_block"),
    ("scan_and_stage", "producer", "step"),
    ("allocate", "allocator", "logical_block"),
    ("load_submit", "worker", "logical_block"),
    ("load_complete", "worker", "event"),
    ("compute_step", "executor", "step"),
    ("store", "worker", "logical_block"),
    ("finish_or_preempt", "scheduler", "logical_block"),
    ("evict_flush_reset", "allocator", "logical_block"),
)


def lifecycle_phases() -> tuple[str, ...]:
    """The fixed phase taxonomy.  Audits must cover *these*, not a subset."""
    return tuple(p for p, _role, _dom in LIFECYCLE_PHASES)


def phase_domain(phase: str) -> str:
    for p, _role, dom in LIFECYCLE_PHASES:
        if p == phase:
            return dom
    raise KeyError(f"unknown lifecycle phase {phase!r}")


def phase_role(phase: str) -> str:
    for p, role, _dom in LIFECYCLE_PHASES:
        if p == phase:
            return role
    raise KeyError(f"unknown lifecycle phase {phase!r}")


def phase_quantum(phase: str, *, block_size: int = 1,
                  compress_ratio: int = 1, step_tokens: int | None = None,
                  granularity: int | None = None) -> int:
    """Smallest token/event unit in which ``phase`` advances.

    The point of the taxonomy is that different phases count in different
    units: a scan advances per scheduling step, a finish per KV block, a load
    per *logical* block (block_size * compression), an event per entry.  Using
    one unit for all phases hides exactly the boundary bugs this gate exists
    to expose.
    """
    dom = phase_domain(phase)
    if dom == "request":
        return int(granularity or max(1, block_size))
    if dom == "step":
        return int(step_tokens or block_size or 1)
    if dom == "logical_block":
        return int(granularity or (block_size * max(1, compress_ratio)))
    if dom == "event":
        return 1
    raise KeyError(f"unknown clock domain {dom!r}")


def phase_vertices(quantum: int, *, request_tokens: int | None = None,
                   ks=(1, 2, 3)) -> list[int]:
    """Boundary vertices in ``quantum`` units.

    ``request_tokens`` adds the vertices at which the request *ends* on a
    whole quantum (and one quantum either side).  Without them the finish and
    evict phases are never executed on a block edge - the single most common
    way an audit "covers finish" without ever testing it.
    """
    q = int(quantum)
    if q <= 0:
        raise ValueError("quantum must be positive")
    ks = set(int(k) for k in ks)
    if request_tokens:
        kmax = max(1, (int(request_tokens) + q - 1) // q)
        ks.update((kmax, kmax + 1))
    return granularity_vertices(q, ks=sorted(ks))


# M40 extension: the domain of a *cross-boundary integer* is not the token
# axis.  A request for "n allocate() units" has its own boundary at 0 and,
# because the caller may compute n by subtraction, at -1.  Sweeping only
# kQ-1/kQ/kQ+1 in tokens leaves exactly the n<=0 contract untested -- which
# is how a counter that silently *grows* on a negative request survives an
# audit whose allocator phase "was covered".
NUMERIC_DOMAIN_VERTICES: tuple[int, ...] = (-1, 0, 1)

# Phases whose public surface takes a *count* (how many blocks to allocate,
# how many entries to flush).  These get the numeric-domain vertices by
# default; token-unit phases do not.
NUMERIC_DOMAIN_PHASES: tuple[str, ...] = ("allocate", "evict_flush_reset")


def numeric_domain_vertices(max_value: int | None = None) -> list[int]:
    """Vertices for a cross-boundary integer parameter: -1, 0, 1 (+ max)."""
    vals = list(NUMERIC_DOMAIN_VERTICES)
    if max_value is not None:
        m = int(max_value)
        vals.extend((m, m + 1))
    return sorted(set(vals))


@dataclass
class Witness:
    """An executed invariant: what was compared, and what it actually showed.

    v8.1 (M49): marking a cell with "the call returned []" is what let a
    counter-inflating allocation request pass as exercised.  A witness has to
    name the invariant and be evaluated at mark time; if it is false the gate
    refuses the cell instead of turning a real defect into a green tick.
    """

    name: str
    observed: object
    expected: object
    note: str = ""

    def ok(self) -> bool:
        return self.observed == self.expected

    def render(self) -> str:
        flag = "ok" if self.ok() else "FAILED"
        return f"{self.name}: observed={self.observed!r} expected=" \
               f"{self.expected!r} ({flag})"

    def as_dict(self) -> dict:
        return {"name": self.name, "observed": repr(self.observed),
                "expected": repr(self.expected), "ok": self.ok(),
                "note": self.note}


@dataclass
class PhaseGate:
    """Lifecycle coverage gate: fixed phases, per-phase vertices.

    Unlike :class:`~.matrix.PhaseMatrix`, the phase list may not be shrunk:
    every phase of :data:`LIFECYCLE_PHASES` must appear.  A phase whose owner
    object was not instantiated stays UNEXPLAINED; the audit cannot close.
    """
    vertices_by_phase: dict[str, list[int]]
    phases: list[str] = field(default_factory=list)
    _cells: dict = field(default_factory=dict)
    #: M51: public entries a phase must actually execute, e.g.
    #: ``{"evict_flush_reset": ("evict_blocks", "flush", "reset")}``.
    #: A phase listed here may not close until each entry has an executed
    #: cell *and* a positive call count from ``entries.track``.
    #:
    #: Mandatory (v8.3): every phase that has at least one EXEC cell must
    #: appear here.  An undeclared phase would let an auditor declare only the
    #: operation it happened to run, which is exactly the v8.1 fix-site hole
    #: (18 ``evict`` cells, zero ``evict_blocks`` calls, nothing declared).
    #: A phase whose cells are all NA is exempt because NA already requires a
    #: named executor attempt.
    required_entries: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self):
        if not self.vertices_by_phase:
            raise ValueError("no phase vertices supplied")
        self.phases = list(self.vertices_by_phase)
        missing = [p for p in lifecycle_phases() if p not in self.phases]
        if missing:
            raise AssertionError(
                "lifecycle phases missing from the gate: "
                f"{missing}; a phase is not optional just because its owner "
                "object was not instantiated")
        for p, verts in self.vertices_by_phase.items():
            if not verts:
                raise ValueError(f"phase {p!r} has no vertices")
            for v in verts:
                self._cells[(p, int(v))] = Cell()
        for p, ents in self.required_entries.items():
            if p not in self.vertices_by_phase:
                raise KeyError(
                    f"required_entries names unknown phase {p!r}")
            if not ents:
                raise ValueError(f"phase {p!r}: required_entries is empty")
            for e in ents:
                if not str(e).strip():
                    raise ValueError(
                        f"phase {p!r}: an entry name cannot be blank")

    # -- construction -----------------------------------------------------
    @classmethod
    def from_geometry(cls, *, block_size: int, compress_ratio: int = 1,
                      step_tokens: int | None = None,
                      request_tokens: int | None = None,
                      ks=(1, 2, 3),
                      granularity: int | None = None,
                      numeric_domains: bool = True,
                      required_entries: dict | None = None) -> "PhaseGate":
        out = {}
        for phase in lifecycle_phases():
            q = phase_quantum(phase, block_size=block_size,
                              compress_ratio=compress_ratio,
                              step_tokens=step_tokens,
                              granularity=granularity)
            verts = set(phase_vertices(q, request_tokens=request_tokens,
                                       ks=ks))
            if numeric_domains and phase in NUMERIC_DOMAIN_PHASES:
                verts.update(NUMERIC_DOMAIN_VERTICES)
            out[phase] = sorted(verts)
        return cls(vertices_by_phase=out,
                   required_entries=dict(required_entries or {}))

    # -- observation ------------------------------------------------------
    def mark(self, phase: str, vertex: int, case: str,
             note: str = "", *, entry: str, witness,
             vertex_invariant: bool = False) -> None:
        """Record an executed cell.

        ``witness`` is mandatory (M49) and is evaluated **here**; a false
        witness means the invariant did not hold, which is a finding -- not a
        green cell.

        ``entry`` is mandatory (M51): the public callable this cell actually
        exercised.  It must have been wrapped with
        :func:`hardening.audit.entries.track` and must have been called at
        least once, so "the phase ran" cannot stand in for "the operation
        ran".  ``vertex_invariant`` (M52) declares that the entry has no
        vertex parameter (e.g. ``reset()``), which is the only case in which
        the same witness text may be reused across several vertices.
        """
        self._check(phase, vertex)
        if not str(entry or "").strip():
            raise AssertionError(
                f"cell {phase}@{vertex}: mark() requires entry=<public "
                "callable>; a phase name is not evidence that its operation "
                "ran (M51)")
        allowed = self.required_entries.get(phase)
        if allowed:
            if not any(entries.matches(str(entry), a) for a in allowed):
                raise AssertionError(
                    f"cell {phase}@{vertex}: entry {entry!r} is not one of the "
                    f"phase's declared entries {list(allowed)}; the phase name "
                    "does not license a different operation")
        called = entries.count(str(entry))
        if called < 1:
            raise AssertionError(
                f"cell {phase}@{vertex}: entry {entry!r} was never called "
                "(count=0); wrap the real callable with "
                "hardening.audit.entries.track() -- an unexecuted entry is an "
                "unexecuted cell (M51)")
        w = self._normalize_witness(witness)
        text = w.render() if isinstance(w, Witness) else str(witness)
        if isinstance(w, Witness) and not w.ok():
            raise AssertionError(
                f"cell {phase}@{vertex}: witness is false -- this is a "
                f"finding, report it instead of marking the cell green: {text}")
        self._cells[(phase, int(vertex))] = Cell(
            status=EXEC, case=case, note=note, witness=text,
            entry=str(entry), vertex_invariant=bool(vertex_invariant))

    def na(self, phase: str, vertex: int, reason: str, counter: int, *,
           executor_attempt: str) -> None:
        """Record a cell as unreachable, with a counted proof (v8.1).

        ``executor_attempt`` must say which executor facility was tried and
        failed to reach the cell (e.g. ``DelayLeaf`` / ``FlushWindowProbe``).
        "CPU-only" is not an attempt: the executor exists precisely to build
        deterministic windows without hardware.
        """
        self._check(phase, vertex)
        if counter != 0:
            raise AssertionError(
                f"NA requires counter==0 for {phase}@{vertex}, got {counter}")
        if not reason:
            raise AssertionError("NA requires a checkable reason")
        if not executor_attempt:
            raise AssertionError(
                f"NA for {phase}@{vertex} must name the executor facility that "
                "was tried (e.g. 'DelayLeaf'); a bare NA hides an unexecuted "
                "phase behind a judgement call")
        self._cells[(phase, int(vertex))] = Cell(
            status=NA, note=f"{reason} [executor: {executor_attempt}]",
            witness=f"trigger_count={counter}")

    @staticmethod
    def _normalize_witness(witness):
        if witness is None:
            raise AssertionError(
                "mark() requires a witness: 'the call returned' is not "
                "evidence -- assert the invariant, e.g. "
                "Witness('counter_delta==len(ret)', after-before, len(ret))")
        if isinstance(witness, Witness):
            return witness
        if isinstance(witness, tuple) and len(witness) == 2:
            return Witness("observed==expected", witness[0], witness[1])
        if callable(witness):
            got = witness()
            if not got:
                raise AssertionError(
                    "witness callable returned false: the invariant does not "
                    "hold -- report the finding, do not mark the cell green")
            return Witness("predicate", True, True, note=getattr(witness, "__name__", ""))
        raise AssertionError(
            f"unsupported witness {witness!r}: pass Witness, (observed, "
            "expected), or a callable")

    def _check(self, phase, vertex):
        if phase not in self.vertices_by_phase:
            raise KeyError(
                f"phase {phase!r} is not in the gate (fixed set: "
                f"{list(lifecycle_phases())})")
        if (phase, int(vertex)) not in self._cells:
            raise KeyError(
                f"unregistered cell {phase}@{vertex}; vertices="
                f"{self.vertices_by_phase[phase]}")

    # -- gate -------------------------------------------------------------
    @property
    def unexplained(self) -> list[tuple[str, int]]:
        return sorted(k for k, c in self._cells.items()
                      if c.status == UNEXPLAINED)

    def assert_complete(self) -> "PhaseGate":
        bad = self.unexplained
        if bad:
            by_phase: dict[str, int] = {}
            for p, _v in bad:
                by_phase[p] = by_phase.get(p, 0) + 1
            raise AssertionError(
                f"{len(bad)} unexplained cells: {by_phase}; cannot close "
                "while a lifecycle phase is unexecuted")
        self._assert_entries_executed()
        self._assert_witness_parameterized()
        return self

    # -- M51 / M52 --------------------------------------------------------
    def _assert_entries_executed(self) -> None:
        """Every declared entry of a phase must have an executed cell.

        This is the rule the v8.1 fix-site report violated: it declared the
        ``evict_flush_reset`` phase green with 18 ``reset`` cells and no
        ``evict_blocks`` cell at all.

        Declaration is itself mandatory: a phase with any EXEC cell must name
        the entries it is supposed to exercise.  Otherwise "declare what you
        ran" would replace "run what the phase means", and the hole returns.
        """
        executed_phases = sorted({p for (p, _v), c in self._cells.items()
                                  if c.status == EXEC})
        undeclared = [p for p in executed_phases
                      if not self.required_entries.get(p)]
        if undeclared:
            raise AssertionError(
                f"phases {undeclared} have EXEC cells but no "
                "required_entries declaration; name the public entries each "
                "phase must exercise (M51) -- a phase that declares nothing "
                "can always look covered by whatever was run")
        for phase, required in self.required_entries.items():
            if phase not in executed_phases:
                # All-NA phase: reachability is what NA documents, so there is
                # no EXEC cell to check.  Declaring entries here is allowed and
                # ignored rather than punished.
                continue
            for entry in required:
                hit = [c for (p, _v), c in self._cells.items()
                       if p == phase and c.status == EXEC
                       and entries.matches(c.entry, str(entry))]
                if not hit:
                    done = [c.entry for (p, _v), c in self._cells.items()
                            if p == phase and c.status == EXEC]
                    raise AssertionError(
                        f"phase {phase!r}: declared entry {entry!r} has no "
                        f"executed cell (this phase's executed entries: "
                        f"{sorted(set(done)) or 'none'}); a phase is not "
                        "covered by a different operation of the same phase "
                        "(M51)")
                if entries.count(str(entry)) < 1:
                    raise AssertionError(
                        f"phase {phase!r}: entry {entry!r} has cells but a "
                        "zero call count; the cells did not come from the "
                        "instrumented callable (M51)")

    def _assert_witness_parameterized(self) -> None:
        """Identical witness text across vertices must be declared invariant.

        Otherwise the report proves nothing about the vertices it claims to
        have swept -- the classic "one test, eighteen ticks" pattern.
        """
        groups: dict[tuple[str, str, str], list[tuple[int, Cell]]] = {}
        for (phase, vertex), cell in self._cells.items():
            if cell.status != EXEC:
                continue
            groups.setdefault((phase, cell.case, cell.witness), []).append(
                (vertex, cell))
        for (phase, case, witness), rows in groups.items():
            vertices = {v for v, _c in rows}
            if len(vertices) < 2:
                continue
            if all(c.vertex_invariant for _v, c in rows):
                continue
            raise AssertionError(
                f"phase {phase!r} case {case!r}: the same witness was stamped "
                f"on {len(vertices)} vertices ({sorted(vertices)}) without "
                "vertex_invariant=True; include the vertex in the observed "
                "value, or declare the entry vertex-invariant if it has no "
                f"vertex parameter (M52): {witness}")

    def coverage(self) -> dict:
        total = len(self._cells)
        ex = sum(1 for c in self._cells.values() if c.status == EXEC)
        na = sum(1 for c in self._cells.values() if c.status == NA)
        return {"total": total, "exec": ex, "na": na,
                "unexplained": total - ex - na,
                "phases": len(self.phases)}

    def render(self) -> str:
        rows = ["| phase | clock | vertices (marked / all) | status |",
                "|---|---|---|---|"]
        for p in self.phases:
            verts = self.vertices_by_phase[p]
            done = sum(1 for v in verts
                       if self._cells[(p, int(v))].status != UNEXPLAINED)
            ex = sum(1 for v in verts
                     if self._cells[(p, int(v))].status == EXEC)
            status = "OK" if done == len(verts) else f"{len(verts)-done} ?"
            rows.append(f"| {p} | {phase_domain(p)} | {ex}/{len(verts)} | "
                        f"{status} |")
        return "\n".join(rows)

    def cells(self) -> list[dict]:
        out = []
        for (phase, vertex), cell in sorted(self._cells.items()):
            out.append({"phase": phase, "vertex": vertex,
                        "status": cell.status, "case": cell.case,
                        "note": cell.note, "witness": cell.witness,
                        "entry": cell.entry,
                        "vertex_invariant": cell.vertex_invariant})
        return out

    def to_json(self) -> dict:
        return {"coverage": self.coverage(), "cells": self.cells(),
                "required_entries": {p: list(e) for p, e
                                     in self.required_entries.items()}}


def clone(probe: ConservationProbe) -> ConservationProbe:
    """Copy a probe (useful when the same law set is replayed per phase)."""
    new = ConservationProbe()
    new.records = list(probe.records)
    return new


# --------------------------------------------------------------------------
# M42: data-path hop ledger
# --------------------------------------------------------------------------

# The hops of a request path, fixed for the same reason the phases are: an
# auditor who may choose the hop list will choose the one hop they already
# understand.
DATA_PATH_ROLES: tuple[str, ...] = (
    "scheduler", "producer", "allocator", "worker", "executor", "backend",
)


@dataclass
class Hop:
    role: str
    obj: object = None
    submit: str = ""
    register: str = ""
    complete: str = ""
    note: str = ""

    @property
    def bound(self) -> bool:
        return self.obj is not None

    @property
    def facets(self) -> tuple[str, str, str]:
        return (self.submit, self.register, self.complete)

    @property
    def complete_surface(self) -> bool:
        return all(self.facets)


class HopLedger:
    """Every hop from entry to hardware leaf must be instantiated.

    A downstream hop is not "atomic because the upstream one is": the submit
    / register / complete window lives on *its* object.  An unbound hop is a
    coverage hole, never an NA.
    """

    def __init__(self, roles=None, label: str = "data-path"):
        wanted = list(roles) if roles else list(DATA_PATH_ROLES)
        missing = [r for r in DATA_PATH_ROLES if r not in wanted]
        if missing:
            raise AssertionError(
                f"{label}: fixed data-path roles missing {missing}; a hop is "
                "not optional because the auditor did not pick that object "
                f"(fixed set: {list(DATA_PATH_ROLES)})")
        self.label = label
        self.hops: dict[str, Hop] = {r: Hop(role=r) for r in wanted}

    def bind(self, role: str, obj, *, submit: str = "", register: str = "",
             complete: str = "", note: str = "") -> Hop:
        if role not in self.hops:
            raise KeyError(f"unknown hop {role!r}; declared {list(self.hops)}")
        hop = Hop(role=role, obj=obj, submit=submit, register=register,
                  complete=complete, note=note)
        self.hops[role] = hop
        return hop

    def missing(self) -> list[str]:
        return [r for r, h in self.hops.items() if not h.bound]

    def assert_complete(self) -> "HopLedger":
        bad = self.missing()
        if bad:
            raise AssertionError(
                f"{self.label}: unbound hops {bad}; instantiate the owner "
                "object for every hop (an upstream window does not cover a "
                "downstream window)")
        for role, hop in self.hops.items():
            if hop.complete and not hop.complete_surface:
                raise AssertionError(
                    f"{self.label}: hop {role!r} bound without a complete "
                    "submit/register/complete facet triple")
        return self

    def assert_covered(self, surfaces) -> "HopLedger":
        """Every hop with a completion facet must appear in the surfaces.

        Key convention: a surface key names its hop, e.g. ``worker:drain``.
        A surface that belongs to no hop is fine; a hop without a surface is
        the omission this gate exists to stop.
        """
        keys = [str(k) for k in surfaces]
        uncovered = [role for role, hop in self.hops.items()
                     if hop.complete_surface
                     and not any(role in k for k in keys)]
        if uncovered:
            raise AssertionError(
                f"{self.label}: hops without a barrier surface: {uncovered}; "
                "discover the submit/register/complete faces on each hop's "
                "own object")
        return self

    def render(self) -> str:
        rows = ["| hop | object | submit | register | complete |",
                "|---|---|---|---|---|"]
        for r, h in self.hops.items():
            obj = type(h.obj).__name__ if h.bound else "**MISSING**"
            rows.append(f"| {r} | {obj} | {h.submit or '-'} | "
                        f"{h.register or '-'} | {h.complete or '-'} |")
        return "\n".join(rows)

    def to_json(self) -> dict:
        return {"label": self.label, "missing": self.missing(), "hops": {
            role: {"bound": h.bound,
                   "object": type(h.obj).__name__ if h.bound else None,
                   "submit": h.submit, "register": h.register,
                   "complete": h.complete, "note": h.note}
            for role, h in self.hops.items()}}


# --------------------------------------------------------------------------
# M43: ownership witness for broadcast / batch writes
# --------------------------------------------------------------------------

class OwnershipWitness:
    """Prove that a broadcast/batch write touches only the intended slots.

    Watch the buffers first (snapshot), run the write, then assert that the
    slots the caller does *not* own are byte-identical.  A third-party marker
    in every unwatched slot makes a stray write visible.
    """

    def __init__(self, label: str = "ownership", owned=None):
        self.label = label
        self.owned = list(owned) if owned is not None else None
        self._snap: dict = {}

    def watch(self, key, buf):
        """Snapshot ``buf`` (bytes-like or sequence of ints) under ``key``."""
        self._snap[key] = (buf, _freeze(buf))
        return buf

    def changed(self) -> list:
        return [k for k, (buf, snap) in self._snap.items()
                if _freeze(buf) != snap]

    def unchanged(self) -> list:
        return [k for k in self._snap if k not in set(self.changed())]

    def findings(self, owned=None) -> list:
        """Violations, reported rather than raised (see ``AuditGate``)."""
        owned = self.owned if owned is None else owned
        if owned is None:
            raise AssertionError(
                f"{self.label}: declare the slots this write owns before "
                "asserting (owned=None means the witness cannot say what "
                "should have changed)")
        owned = set(owned)
        changed = set(self.changed())
        out = []
        stray = sorted(changed - owned)
        untouched = sorted(owned - changed)
        if stray:
            out.append(f"{self.label}: write touched slots it does not own: "
                       f"{stray}")
        if untouched:
            out.append(f"{self.label}: owned slots were not written: "
                       f"{untouched}")
        return out

    def assert_only(self, owned=None) -> "OwnershipWitness":
        bad = self.findings(owned)
        if bad:
            raise AssertionError("; ".join(bad))
        return self

    def render(self) -> str:
        changed = set(self.changed())
        rows = ["| slot | changed |", "|---|---|"]
        for k in self._snap:
            rows.append(f"| {k} | {'yes' if k in changed else 'no'} |")
        return "\n".join(rows)

    def to_json(self) -> dict:
        return {"label": self.label,
                "owned": None if self.owned is None else list(self.owned),
                "watched": [str(k) for k in self._snap],
                "changed": [str(k) for k in self.changed()],
                "unchanged": [str(k) for k in self.unchanged()]}


def _freeze(buf):
    try:
        return bytes(buf)
    except Exception:
        pass
    try:
        return tuple(int(x) for x in buf)
    except Exception:
        return repr(buf)


# --------------------------------------------------------------------------
# M44: table / buffer geometry invariants
# --------------------------------------------------------------------------

def _cdiv(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // int(b)


@dataclass
class GeometryRow:
    """One table/buffer: does its width cover how the *consumer* indexes it?

    ``block_tokens`` (a.k.a. ``consumer_step``) is how many tokens one
    consumer index step covers; ``producer_block_tokens`` is what one column
    spans when the producer sized the table.  The invariant is
    ``ceil(max_tokens / consumer_step) <= width``.  If the consumer steps by a
    different scale than the producer sized with (the compressed-table class
    of bug), ``needed > width`` shows up at the compression vertex even though
    each side is internally consistent.
    """
    name: str
    width: int
    block_tokens: int
    max_tokens: int
    note: str = ""
    producer_block_tokens: int | None = None

    @property
    def mismatched_scale(self) -> bool:
        return (self.producer_block_tokens is not None
                and int(self.producer_block_tokens) != int(self.block_tokens))

    @property
    def needed(self) -> int:
        return _cdiv(self.max_tokens, max(1, self.block_tokens))

    @property
    def holds(self) -> bool:
        return self.needed <= int(self.width)

    @property
    def ratio(self) -> float:
        return self.needed / float(self.width) if self.width else float("inf")


class GeometryProbe:
    def __init__(self, label: str = "geometry"):
        self.label = label
        self.rows: list[GeometryRow] = []

    def add(self, name: str, *, width: int, max_tokens: int,
            block_tokens: int | None = None, consumer_step: int | None = None,
            producer_block_tokens: int | None = None,
            note: str = "") -> GeometryRow:
        step = consumer_step if consumer_step is not None else block_tokens
        if step is None:
            raise ValueError(
                f"{name}: pass the consumer's index step (consumer_step or "
                "block_tokens); without it the invariant is untestable")
        row = GeometryRow(name=name, width=int(width),
                          block_tokens=int(step),
                          max_tokens=int(max_tokens),
                          note=note,
                          producer_block_tokens=(
                              int(producer_block_tokens)
                              if producer_block_tokens is not None else None))
        self.rows.append(row)
        return row

    def violations(self) -> list[GeometryRow]:
        return [r for r in self.rows if not r.holds]

    def findings(self) -> list:
        return [f"{self.label}: {r.name} needs {r.needed} > width {r.width} "
                f"(consumer_step {r.block_tokens}, max_tokens {r.max_tokens})"
                for r in self.violations()]

    def assert_clean(self) -> "GeometryProbe":
        bad = self.findings()
        if bad:
            raise AssertionError(
                f"{self.label}: {len(bad)} geometry violations: "
                + "; ".join(bad))
        return self

    def render(self) -> str:
        rows = ["| table | width | consumer_step | producer_span | "
                "max_tokens | needed | verdict |",
                "|---|---|---|---|---|---|---|"]
        for r in self.rows:
            prod = ("-" if r.producer_block_tokens is None
                    else str(r.producer_block_tokens))
            rows.append(f"| {r.name} | {r.width} | {r.block_tokens} | {prod} | "
                        f"{r.max_tokens} | {r.needed} | "
                        f"{'OK' if r.holds else 'VIOLATED'} |")
        return "\n".join(rows)

    def to_json(self) -> dict:
        return {"label": self.label, "rows": [
            {"name": r.name, "width": r.width,
             "consumer_step": r.block_tokens,
             "producer_span": r.producer_block_tokens,
             "max_tokens": r.max_tokens, "needed": r.needed,
             "holds": r.holds,
             "mismatched_scale": r.mismatched_scale, "note": r.note}
            for r in self.rows]}


# --------------------------------------------------------------------------
# M45: handle lifetime
# --------------------------------------------------------------------------

@dataclass
class LifetimeResult:
    states: dict
    read_after_free: bool
    resurrected: bool

    @property
    def clean(self) -> bool:
        return not self.read_after_free and not self.resurrected

    def findings(self) -> list:
        out = []
        if self.read_after_free:
            out.append("handle is still readable after free: a delayed "
                       "hardware completion can read freed/reused memory")
        if self.resurrected:
            out.append("handle became alive again after free "
                       "(completion-after-free)")
        return out

    def assert_clean(self) -> "LifetimeResult":
        bad = self.findings()
        if bad:
            raise AssertionError("; ".join(bad))
        return self


class HandleLifetimeProbe:
    """Drive a handle through allocate / submit / free / complete-after-free.

    ``read(h)`` must raise once the handle is freed; if it returns data the
    delayed leaf is reading memory that has been released or reused.  The
    probe reports it instead of assuming the caller will notice.
    """

    def __init__(self, allocate, submit, free, *, read, alive,
                 complete=None, reuse=None):
        self.allocate = allocate
        self.submit = submit
        self.free = free
        self.read = read
        self.alive = alive
        self.complete = complete
        self.reuse = reuse
        self._result: LifetimeResult | None = None

    @staticmethod
    def _probe(fn, h):
        try:
            return True, fn(h)
        except Exception as exc:  # freed handle: expected
            return False, type(exc).__name__

    def run(self) -> LifetimeResult:
        if self._result is not None:
            return self._result
        states: dict = {}
        h = self.allocate()
        states["allocated"] = self._probe(self.read, h)
        self.submit(h)
        states["submitted"] = self._probe(self.read, h)
        self.free(h)
        states["freed"] = self._probe(self.read, h)
        read_after_free = bool(states["freed"][0])
        if self.complete is not None:
            self.complete(h)
            states["complete_after_free"] = self._probe(self.read, h)
        resurrected = bool(self._probe(self.alive, h)[1]) if self.alive else False
        if self.reuse is not None:
            self.reuse(h)
            states["reused"] = self._probe(self.read, h)
            if states["reused"][0]:
                read_after_free = True
        self._result = LifetimeResult(states=states,
                                      read_after_free=read_after_free,
                                      resurrected=resurrected)
        return self._result

    def render(self) -> str:
        res = self.run()
        rows = ["| state | readable | value |", "|---|---|---|"]
        for name, (ok, val) in res.states.items():
            rows.append(f"| {name} | {'yes' if ok else 'no'} | {val!r} |")
        rows.append("")
        rows.append(f"read_after_free={res.read_after_free} "
                    f"resurrected={res.resurrected} "
                    f"verdict={'CLEAN' if res.clean else 'VIOLATED'}")
        return "\n".join(rows)

    def to_json(self) -> dict:
        res = self.run()
        return {"states": {name: {"readable": ok, "value": jsonable(val)}
                           for name, (ok, val) in res.states.items()},
                "read_after_free": res.read_after_free,
                "resurrected": res.resurrected,
                "clean": res.clean}


# --------------------------------------------------------------------------
# M46: normalization seam between what a producer hands over and what the
#      consumer entry actually receives
# --------------------------------------------------------------------------

@dataclass
class SeamRow:
    seam: str
    produced_form: str
    consumed_form: str
    raw_ok: bool
    raw_error: str
    normalized_ok: bool
    normalized_error: str
    note: str = ""

    @property
    def verdict(self) -> str:
        if not self.produced_form or not self.consumed_form:
            return "UNWITNESSED"
        if not self.normalized_ok:
            return "PRODUCTION-FAILS"
        if self.consumed_form == self.produced_form:
            return "NO-SEAM" if self.raw_ok else "FORM-CONTRADICTION"
        return "SEAM-WITNESSED"


class SeamProbe:
    """Observe the producer -> consumer normalization seam instead of trusting it.

    Many argument classes are *normalized* between production and consumption
    (a config object is unwrapped, a dict becomes a dataclass, a "raw" carrier
    is rebuilt).  Reasoning of the form "the consumer signature expects X, so
    the producer must hand over X" is not evidence: the seam itself has to be
    observed.  ``record()`` takes three callables:

    - ``witness()``      returns the form observed **inside the consumer entry**
      (e.g. ``type(arg).__name__`` captured by a wrapper the auditor installs);
    - ``raw()``          invokes the consumer with the produced form directly;
    - ``normalized()``   invokes it through the production normalization path.

    Each callable's success/failure is recorded.  A row where the production
    path fails is a defect; a row where the raw form fails but the consumed
    form differs and works is *witnessed normalization*, i.e. the raw form
    never reaches the consumer.
    """

    def __init__(self, label: str = "seams"):
        self.label = label
        self.rows: list[SeamRow] = []

    @staticmethod
    def _outcome(fn):
        try:
            fn()
            return True, ""
        except Exception as exc:  # noqa: BLE001 - the failure itself is data
            return False, type(exc).__name__

    def record(self, seam: str, *, produced_form: str, witness, raw,
               normalized, note: str = "") -> SeamRow:
        consumed = witness()
        raw_ok, raw_err = self._outcome(raw)
        norm_ok, norm_err = self._outcome(normalized)
        row = SeamRow(seam=seam, produced_form=str(produced_form),
                      consumed_form=str(consumed), raw_ok=raw_ok,
                      raw_error=raw_err, normalized_ok=norm_ok,
                      normalized_error=norm_err, note=note)
        self.rows.append(row)
        return row

    _COMPLETENESS = ("UNWITNESSED", "UNOBSERVED")

    def assert_observed(self) -> "SeamProbe":
        """Completeness only: every seam witnessed and both paths exercised."""
        if not self.rows:
            raise AssertionError(
                f"{self.label}: no seam observed; every producer->consumer "
                "argument hand-off must be witnessed at the consumer entry")
        bad = [r for r in self.rows if r.verdict in self._COMPLETENESS]
        if bad:
            raise AssertionError(
                f"{self.label}: " + ", ".join(
                    f"{r.seam}({r.verdict})" for r in bad))
        return self

    def findings(self) -> list:
        bad = [r for r in self.rows if r.verdict in
               ("PRODUCTION-FAILS", "FORM-CONTRADICTION")]
        return [f"{self.label}: {r.seam}({r.verdict}: consumed="
                f"{r.consumed_form} produced={r.produced_form} "
                f"err={r.normalized_error or r.raw_error})" for r in bad]

    def assert_clean(self) -> "SeamProbe":
        self.assert_observed()
        bad = self.findings()
        if bad:
            raise AssertionError("; ".join(bad))
        return self

    def render(self) -> str:
        rows = ["| seam | produced_form | consumed_form | direct(raw) | "
                "production | verdict | note |",
                "|---|---|---|---|---|---|---|"]
        for r in self.rows:
            rows.append(
                f"| {r.seam} | {r.produced_form} | {r.consumed_form} | "
                f"{'ok' if r.raw_ok else 'FAIL ' + r.raw_error} | "
                f"{'ok' if r.normalized_ok else 'FAIL ' + r.normalized_error} | "
                f"{r.verdict} | {r.note} |")
        return "\n".join(rows)

    def to_json(self) -> dict:
        return {"label": self.label, "rows": [
            {"seam": r.seam, "produced_form": r.produced_form,
             "consumed_form": r.consumed_form, "raw_ok": r.raw_ok,
             "raw_error": r.raw_error, "normalized_ok": r.normalized_ok,
             "normalized_error": r.normalized_error, "verdict": r.verdict,
             "note": r.note}
            for r in self.rows]}


# --------------------------------------------------------------------------
# M47: cross-step aggregation (no-loss over an accumulating table)
# --------------------------------------------------------------------------

class AggregationProbe:
    """No-loss law for a structure that accumulates across steps.

    Pending maps, event tables and cumulative counters are only correct if
    every submission eventually resolves **across** step boundaries; sampling
    one step cannot see a loss.  Record ``(submitted, completed)`` totals at
    each step boundary, then require:

    - at least two boundaries (a single sample is not a cross-step law);
    - both totals monotone non-decreasing, ``completed <= submitted``;
    - the final totals equal;
    - a *sensitivity control*: a same-shape series where one completion is
      dropped must make the same check fail.
    """

    def __init__(self, label: str = "aggregation"):
        self.label = label
        self.samples: list[tuple[int, int, str]] = []
        self._control: tuple[int, int] | None = None

    def step(self, *, submitted: int, completed: int, note: str = ""):
        self.samples.append((int(submitted), int(completed), note))
        return self

    def control(self, *, submitted: int, completed: int):
        """A deliberately lossy series; ``assert_sensitive`` requires it to fail."""
        self._control = (int(submitted), int(completed))
        return self

    @staticmethod
    def _violations(samples) -> list[str]:
        bad = []
        prev_s = prev_c = -1
        for i, (s, c, _n) in enumerate(samples):
            if s < prev_s or c < prev_c:
                bad.append(f"step {i}: totals went backwards ({s},{c})")
            if c > s:
                bad.append(f"step {i}: completed {c} > submitted {s}")
            prev_s, prev_c = s, c
        if samples and samples[-1][0] != samples[-1][1]:
            bad.append(f"final submitted {samples[-1][0]} != completed "
                       f"{samples[-1][1]}")
        return bad

    def assert_observed(self) -> "AggregationProbe":
        """Completeness only: enough boundaries and a usable control."""
        if len(self.samples) < 2:
            raise AssertionError(
                f"{self.label}: {len(self.samples)} step boundary sampled; a "
                "cross-step law needs at least 2")
        self.assert_sensitive()
        return self

    def findings(self) -> list:
        return [f"{self.label}: {x}" for x in self._violations(self.samples)]

    def assert_no_loss(self) -> "AggregationProbe":
        bad = self.findings()
        if bad:
            raise AssertionError("; ".join(bad))
        return self

    def assert_sensitive(self) -> "AggregationProbe":
        if self._control is None:
            raise AssertionError(
                f"{self.label}: no sensitivity control; a law that cannot fail "
                "is not evidence")
        s, c = self._control
        if not self._violations([(s, c, "control")]):
            raise AssertionError(
                f"{self.label}: the control series ({s},{c}) passes the law, "
                "so the law cannot detect a loss")
        return self

    def render(self) -> str:
        rows = ["| step | submitted | completed | note |", "|---|---|---|---|"]
        for i, (s, c, n) in enumerate(self.samples):
            rows.append(f"| {i} | {s} | {c} | {n} |")
        if self._control is not None:
            rows.append(f"| control | {self._control[0]} | "
                        f"{self._control[1]} | must violate |")
        return "\n".join(rows)

    def to_json(self) -> dict:
        return {"label": self.label,
                "samples": [{"submitted": s, "completed": c, "note": n}
                            for s, c, n in self.samples],
                "control": (None if self._control is None
                            else {"submitted": self._control[0],
                                  "completed": self._control[1]}),
                "violations": self.findings()}


# --------------------------------------------------------------------------
# M48: state-owner inventory
# --------------------------------------------------------------------------

# The owners whose *internal* counters/queues an audit must reconcile.  Fixed
# for the same reason the phases are: an auditor who may choose the inventory
# will choose the object they already understand, and the counter that drifts
# lives on the one they did not pick.  The M39 phase table says *when* a
# phase runs; this table says *whose bookkeeping* must be reconciled while it
# runs.  They are orthogonal: an allocator phase can be marked EXEC while the
# block pool's free counter was never compared to its own free list.
STATE_OWNERS: tuple[tuple[str, str], ...] = (
    ("scheduler", "request queue / admit ledger"),
    ("block_pool", "GPU block pool: free counter vs free list"),
    ("cpu_block_pool", "CPU block pool (offload target)"),
    ("free_queue", "free-list length and sentinel identity"),
    ("kv_manager", "per-group block table and allocated count"),
    ("event_table", "in-flight events and their registration"),
    ("worker", "submit / complete queues"),
)


@dataclass
class StateOwner:
    role: str
    obj: object = None
    laws: list[str] = field(default_factory=list)
    na_reason: str = ""
    trigger_count: int | None = None
    note: str = ""

    @property
    def bound(self) -> bool:
        return self.obj is not None

    def law(self, name: str) -> "StateOwner":
        """Attach one internal law to this owner (chainable from ``bind``)."""
        if not name:
            raise AssertionError("a law needs a name")
        if not self.bound:
            raise AssertionError(
                f"state owner {self.role!r}: bind the object before naming a "
                "law on it (an unbound owner is a coverage hole, not an NA)")
        self.laws.append(name)
        return self


@dataclass
class StateOwnerLedger:
    """Every state owner instantiated, each carrying an internal law.

    A law name is a free string, but it must name the counter that was
    reconciled and the ``ConservationProbe`` row that observed it, e.g.
    ``free_count == len(free_list)``.  "I looked at the allocator" is not a
    law: it is the sentence that let a counter grow on a negative request
    while the allocator phase was marked covered.
    """

    owners: dict[str, StateOwner] = field(default_factory=dict)

    def __post_init__(self):
        self.owners = {r: StateOwner(role=r) for r, _d in STATE_OWNERS}

    def _owner(self, role: str) -> StateOwner:
        if role not in self.owners:
            raise KeyError(
                f"unknown state owner {role!r}; declared "
                f"{[r for r, _d in STATE_OWNERS]}")
        return self.owners[role]

    def bind(self, role: str, obj, *, note: str = "") -> StateOwner:
        owner = StateOwner(role=role, obj=obj, note=note)
        self.owners[role] = owner
        return owner

    def law(self, role: str, name: str) -> "StateOwnerLedger":
        self._owner(role).law(name)
        return self

    def na(self, role: str, reason: str, *,
           trigger_count: int) -> "StateOwnerLedger":
        owner = self._owner(role)
        if trigger_count != 0:
            raise AssertionError(
                f"state owner {role!r}: NA requires trigger_count==0, got "
                f"{trigger_count}; a reachable owner is not an NA")
        if not reason:
            raise AssertionError("NA requires a checkable reason")
        owner.na_reason = reason
        owner.trigger_count = int(trigger_count)
        return self

    def missing(self) -> list[str]:
        # A counted NA is a legitimate row (v8.1): the owner does not exist on
        # this target, but the auditor had to prove the trigger never fires.
        return [r for r, o in self.owners.items()
                if not o.bound and not o.na_reason]

    def bound_roles(self) -> set[str]:
        return {r for r, o in self.owners.items() if o.bound}

    def lawless(self) -> list[str]:
        return [r for r, o in self.owners.items()
                if o.bound and not o.laws and not o.na_reason]

    def to_json(self) -> dict:
        return {role: {"bound": o.bound, "laws": list(o.laws),
                       "na_reason": o.na_reason,
                       "trigger_count": o.trigger_count}
                for role, o in self.owners.items()}

    def assert_complete(self) -> "StateOwnerLedger":
        bad = self.missing()
        if bad:
            raise AssertionError(
                f"state owners not instantiated: {bad}; the counter that "
                "drifts lives on the object you did not pick")
        bad = self.lawless()
        if bad:
            raise AssertionError(
                f"state owners without an internal law or counted NA: {bad}; "
                "name the counter you reconciled, e.g. "
                "'free_count == len(free_list)'")
        return self

    def render(self) -> str:
        rows = ["| owner | bound | laws / NA | note |", "|---|---|---|---|"]
        for role, desc in STATE_OWNERS:
            o = self.owners[role]
            if o.laws:
                evidence = ", ".join(o.laws)
            elif o.na_reason:
                evidence = f"NA({o.na_reason}, n={o.trigger_count})"
            else:
                evidence = "-"
            rows.append(f"| {role} | {'yes' if o.bound else 'NO'} | "
                        f"{evidence} | {o.note or desc} |")
        return "\n".join(rows)


# --------------------------------------------------------------------------
# Latent hazards: mechanism confirmed, reachability refuted (M52b / v8.2)
# --------------------------------------------------------------------------

@dataclass
class LatentHazard:
    """A real contract gap that today's callers cannot reach.

    The v8.1 fix-site report confirmed that ``popleft_n`` still inflates the
    counter for ``n < 0`` and then closed the gate: reachability was refuted
    by the ``get_new_blocks`` guard, so it was not a finding.  Correct -- but
    the mechanism must not evaporate either, because the guard is at the
    caller and the queue API is public.  Recording it keeps "not reachable
    today" from decaying into "never existed".

    This is deliberately **not** a finding: it does not block closure.  It is
    an artifact axis, like the eight tables.
    """

    hid: str
    where: str
    mechanism: str
    unreachable_because: str
    evidence: str
    next_check: str

    def as_dict(self) -> dict:
        return {"id": self.hid, "where": self.where,
                "mechanism": self.mechanism,
                "unreachable_because": self.unreachable_because,
                "evidence": self.evidence, "next_check": self.next_check}


@dataclass
class LatentLedger:
    """Require an explicit answer to "what did you confirm but not reach?".

    Either the records, or a reasoned ``declare_none``.  Silence is the one
    option that is refused, because silence is what the earlier rounds did
    with ``popleft_n`` (judged "unreachable", never written down).
    """

    records: list[LatentHazard] = field(default_factory=list)
    none_reason: str = ""

    def record(self, hid: str, *, where: str, mechanism: str,
               unreachable_because: str, evidence: str,
               next_check: str) -> "LatentLedger":
        for name, val in (("hid", hid), ("where", where),
                          ("mechanism", mechanism),
                          ("unreachable_because", unreachable_because),
                          ("evidence", evidence), ("next_check", next_check)):
            if not str(val or "").strip():
                raise AssertionError(
                    f"latent hazard {hid!r}: {name} is blank; a latent entry "
                    "without where/why/how-to-recheck is a rumour, not a row")
        if any(r.hid == hid for r in self.records):
            raise AssertionError(f"latent hazard {hid!r} recorded twice")
        self.records.append(LatentHazard(hid, where, mechanism,
                                         unreachable_because, evidence,
                                         next_check))
        return self

    def declare_none(self, reason: str) -> "LatentLedger":
        if not str(reason or "").strip():
            raise AssertionError(
                "declare_none requires a reason; 'none' without a reason is "
                "indistinguishable from 'did not look'")
        if self.records:
            raise AssertionError(
                "declare_none cannot coexist with recorded latent hazards")
        self.none_reason = reason
        return self

    def assert_recorded(self) -> "LatentLedger":
        if not self.records and not self.none_reason:
            raise AssertionError(
                "LATENT ledger empty: state the hazards you confirmed but "
                "could not reach (LatentLedger().record(...)), or call "
                "declare_none(reason=...) -- 'unreachable' must not mean "
                "'unwritten'")
        return self

    def to_json(self) -> dict:
        return {"records": [r.as_dict() for r in self.records],
                "none_reason": self.none_reason}


# --------------------------------------------------------------------------
# Bundle: the tables a report must ship
# --------------------------------------------------------------------------

@dataclass
class AllocatorWitness:
    """M50: allocator conservation has to be *judged*, not assumed.

    A cell marked ``allocate@-1 -> 0 blocks`` is compatible with a free-list
    counter that silently inflated: both the healthy and the broken pool
    return an empty list.  The only way to tell them apart is an independent
    invariant (counter delta == len(ret), cached count == traversed list), so
    an audit that binds ``block_pool`` must attach this witness -- and the
    gate checks that the numeric-domain vertices actually appear in the
    ledger before it lets the audit close.
    """

    required_vertices: tuple = NUMERIC_DOMAIN_VERTICES
    label: str = "allocator"
    _installed: bool = False
    #: Mandatory declaration when the target genuinely has no allocation
    #: machinery.  Silence is not a declaration: the audit gate rejects an
    #: allocator witness that is neither installed nor explicitly excused, and
    #: rejects the excuse when block_pool/free_queue is bound.
    _na_reason: str = ""

    def install(self) -> "AllocatorWitness":
        from .. import install_allocator_conservation_hook
        if self._na_reason:
            raise AssertionError(
                f"{self.label}: not_applicable({self._na_reason!r}) was "
                "declared; a witness cannot be both excused and installed")
        install_allocator_conservation_hook()
        self._installed = True
        return self

    def not_applicable(self, reason: str) -> "AllocatorWitness":
        """Declare that the target has no allocator to judge (mandatory form)."""
        if self._installed:
            raise AssertionError(
                f"{self.label}: the witness was already installed; it cannot "
                "be declared not applicable after running")
        if not str(reason or "").strip():
            raise AssertionError(
                f"{self.label}: not_applicable() requires a checkable reason")
        self._na_reason = str(reason)
        return self

    @property
    def is_not_applicable(self) -> bool:
        return bool(self._na_reason)

    def assert_complete(self) -> "AllocatorWitness":
        from .. import get_cv14_ledger, judge_allocator_conservation
        if self._na_reason:
            return self
        if not self._installed:
            raise AssertionError(
                f"{self.label}: allocator witness was never installed; the "
                "ledger is empty, so no conservation law was ever judged")
        ledger = get_cv14_ledger()
        if not ledger:
            raise AssertionError(
                f"{self.label}: CV14 ledger empty -- no allocation request was "
                "recorded, so the numeric-domain vertices were never exercised")
        seen = {rec.get("n_requested") for rec in ledger}
        missing = [v for v in self.required_vertices if v not in seen]
        if missing:
            raise AssertionError(
                f"{self.label}: CV14 ledger never saw vertices {missing}; "
                f"exercise n in {list(self.required_vertices)} on the real "
                "pool and assert the counter/list deltas")
        n = judge_allocator_conservation()
        if n:
            raise AssertionError(
                f"{self.label}: {n} allocator-conservation violation(s); run "
                "judge_allocator_conservation() for the ledger rows -- this is "
                "a finding, attach it to the report")
        return self

    def to_json(self) -> dict:
        from .. import get_cv14_ledger
        return {"label": self.label, "installed": self._installed,
                "not_applicable_reason": self._na_reason or None,
                "ledger": get_cv14_ledger()}


class AuditGate:
    """Holds every v7 table and refuses to close on any unfilled one.

    This is what an audit report attaches.  Missing a table is a failure, not
    a stylistic choice: each table covers an axis that verbal reasoning has
    historically skipped.
    """

    def __init__(self, *, phases: PhaseGate, conservation: ConservationProbe,
                 hops: HopLedger, sync_surfaces: dict,
                 ownership: list | None = None,
                 geometry: GeometryProbe | None = None,
                 lifetime: dict | None = None,
                 seams: SeamProbe | None = None,
                 aggregation: AggregationProbe | None = None,
                 state_owners: StateOwnerLedger,
                 allocator: AllocatorWitness,
                 latent: LatentLedger,
                 scenarios: ScenarioLedger,
                 thresholds: ThresholdLedger,
                 claims: ClaimLedger,
                 risks: RiskLedger):
        self.phases = phases
        self.conservation = conservation
        self.hops = hops
        self.sync_surfaces = sync_surfaces
        self.ownership = ownership or []
        self.geometry = geometry
        self.lifetime = lifetime or {}
        self.seams = seams
        self.aggregation = aggregation
        self.state_owners = state_owners
        self.allocator = allocator
        self.latent = latent
        # v8.4: the three between-run obligations.  Required keyword
        # arguments for the same reason the allocator is: a table that may be
        # omitted is a table that will be omitted.
        self.scenarios = scenarios
        self.thresholds = thresholds
        self.claims = claims
        # v8.5: the second registry is supplied by the framework, so a round
        # cannot shrink the list it answers for by editing its own manifest.
        self.risks = risks

    def assert_complete(self) -> "AuditGate":
        """Completeness only: every axis observed, every NA justified.

        A real defect must **not** stop this gate -- otherwise the gate is
        unusable (an audit that finds something could never close) and it
        invites exit-code workarounds.  Violations are returned by
        ``findings()`` and raise only under ``assert_no_findings()``.
        """
        self.phases.assert_complete()
        self.hops.assert_complete()
        if not self.sync_surfaces:
            raise AssertionError(
                "SYNC_SURFACES empty: enumerate every barrier surface")
        self.hops.assert_covered(self.sync_surfaces)
        if self.geometry is None:
            raise AssertionError(
                "GEOMETRY missing: every table/buffer must be checked for "
                "ceil(max_tokens/consumer_step) <= width")
        for name, result in self.sync_surfaces.items():
            control = getattr(result, "assert_control", None)
            if control:
                control()
        if not self.ownership:
            raise AssertionError(
                "OWNERSHIP empty: enumerate every broadcast / batch write "
                "and prove the non-owned slots are byte-identical")
        for probe in self.ownership:
            if probe.owned is None:
                raise AssertionError(
                    f"OWNERSHIP {probe.label}: the owned-slot set was never "
                    "declared, so the witness cannot be interpreted")
        for probe in self.lifetime.values():
            if isinstance(probe, HandleLifetimeProbe):
                probe.run()
        if self.seams is None:
            raise AssertionError(
                "SEAMS missing: witness every producer->consumer argument "
                "hand-off at the consumer entry (normalization seam)")
        self.seams.assert_observed()
        if self.aggregation is None:
            raise AssertionError(
                "AGGREGATION missing: cross-step no-loss law over accumulating "
                "tables/queues/counters, with sensitivity control")
        self.aggregation.assert_observed()
        if self.state_owners is None:
            raise AssertionError(
                "STATE_OWNERS missing: instantiate every state owner and give "
                "each an internal law; a row that was never registered is "
                "invisible to the other tables")
        self.state_owners.assert_complete()
        # M50: the allocation judgement is mandatory, never implicit.  Either
        # the audit installs the CV14 witness, or it declares -- in writing --
        # that the target has no allocator.  Silence is a failure, and the
        # excuse is rejected when block_pool/free_queue is actually bound.
        # A marked allocate@-1 cell alone cannot distinguish an inflated free
        # counter from a healthy one.
        allocator_bound = bool(
            self.state_owners.bound_roles() & {"block_pool", "free_queue"})
        if self.allocator is None:
            raise AssertionError(
                "ALLOCATOR witness missing: pass allocator=AllocatorWitness() "
                "(installed and judged by CV14) or "
                "AllocatorWitness().not_applicable(reason=...); omitting the "
                "argument is not a declaration")
        if self.allocator.is_not_applicable and allocator_bound:
            raise AssertionError(
                "allocator declared not applicable, but block_pool/free_queue "
                "is bound: a target that owns an allocator must be judged by "
                "CV14 (install_allocator_conservation_hook + "
                "judge_allocator_conservation)")
        self.allocator.assert_complete()
        self.latent.assert_recorded()
        # v8.4: inside-run honesty (M49-M52) does not cover between-run
        # breadth.  A round must answer for the scenarios earlier rounds ran,
        # examine both sides of every registered cap, and prove each claim it
        # carries -- or excuse the axis in writing.
        self.scenarios.assert_complete()
        self.thresholds.assert_complete()
        self.claims.assert_complete()
        self.risks.assert_complete()
        self.conservation.assert_independent()
        return self

    def to_json(self) -> dict:
        import uuid
        # v8.5: ``gate.json`` is the only acceptance artifact, so every table
        # ``assert_complete()`` validates must also be readable from it.  The
        # v8.4 artifact omitted hops/geometry/ownership/seams/aggregation/
        # conservation -- they passed the gate yet could not be re-mined.
        out = {
            "protocol": "v8.5",
            "run_id": str(uuid.uuid4()),
            "phases": self.phases.to_json(),
            "conservation": self.conservation.to_json(),
            "hops": self.hops.to_json(),
            "sync_surfaces": {str(k): jsonable(v)
                              for k, v in self.sync_surfaces.items()},
            "ownership": [p.to_json() for p in self.ownership],
            "geometry": (self.geometry.to_json()
                         if self.geometry is not None else None),
            "lifetime": {str(k): (p.to_json()
                                  if hasattr(p, "to_json") else jsonable(p))
                         for k, p in self.lifetime.items()},
            "seams": (self.seams.to_json()
                      if self.seams is not None else None),
            "aggregation": (self.aggregation.to_json()
                            if self.aggregation is not None else None),
            "state_owners": self.state_owners.to_json(),
            "allocator": self.allocator.to_json() if self.allocator else None,
            "latent": self.latent.to_json(),
            "scenarios": self.scenarios.to_json(),
            "thresholds": self.thresholds.to_json(),
            "claims": self.claims.to_json(),
            "risks": self.risks.to_json(),
            "entries": entries.ledger(),
            "findings": [str(x) for x in self.findings()],
        }
        return out

    def finalize(self, path: str) -> "AuditGate":
        """Close the gate and write the machine-readable artifact (v8.3).

        The markdown tables are presentation only; acceptance reads this JSON.
        v8.3 made every measure mandatory: a phase with EXEC cells must
        declare its entries, and the allocator witness must be installed or
        explicitly excused.
        """
        import json
        self.assert_complete()
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_json(), fh, ensure_ascii=False, indent=2,
                      default=repr)
        return self

    def findings(self) -> list:
        """Every observed violation, independent of table completeness."""
        out: list = []
        if self.geometry is not None:
            out += self.geometry.findings()
        for probe in self.ownership:
            out += probe.findings(probe.owned)
        for name, probe in self.lifetime.items():
            res = probe.run() if isinstance(probe, HandleLifetimeProbe) else probe
            out += [f"LIFETIME {name}: {x}" for x in res.findings()]
        if self.seams is not None:
            out += self.seams.findings()
        if self.aggregation is not None:
            out += self.aggregation.findings()
        for name, result in self.sync_surfaces.items():
            if getattr(result, "na_reason", ""):
                continue
            if getattr(result, "window_gap", False):
                out.append(
                    f"SYNC_SURFACES {name}: an item submitted but not yet "
                    f"registered was not synced by flush "
                    f"(submitted_synced="
                    f"{result.submitted_unregistered_synced}, "
                    f"registered_synced={result.registered_synced})")
        for row in self.conservation.records:
            if not row.holds:
                out.append(
                    f"CONSERVATION {row.name}({row.phase}): observed "
                    f"{row.observed} != expected {row.expected}")
            if not row.independent:
                out.append(
                    f"CONSERVATION {row.name}({row.phase}) is SELF-CONSISTENT "
                    f"({row.observed_source!r} vs {row.expected_source!r})")
        return out

    def assert_no_findings(self) -> "AuditGate":
        bad = self.findings()
        if bad:
            raise AssertionError("; ".join(bad))
        return self

    def render_findings(self) -> str:
        rows = ["| # | finding |", "|---|---|"]
        for i, x in enumerate(self.findings(), 1):
            rows.append(f"| {i} | {x} |")
        if len(rows) == 2:
            rows.append("| - | none |")
        return "\n".join(rows)
