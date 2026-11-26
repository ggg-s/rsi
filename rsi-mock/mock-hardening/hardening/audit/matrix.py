"""Phase x vertex coverage, conservation laws, sync-surface windows.

These are *structural* primitives.  They know nothing about any particular
defect: a caller supplies the component's public phases, its logical
granularity, the quantities that cross a boundary, and the callables that
submit / register / flush.  The value they add is forcing the audit to be
complete along three axes that a "one suspicious module" sweep skips:

  * every lifecycle phase (admit / compute / finish / preempt / evict /
    broadcast / construct / load-complete / flush / reset),
  * every boundary vertex of the component's logical granularity
    (k*G-1, k*G, k*G+1),
  * every barrier surface and its four asynchronous states.

Deliberately import-lazy / dependency-free.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

EXEC = "EXEC"
NA = "NA"
UNEXPLAINED = "UNEXPLAINED"


# --------------------------------------------------------------------------
# Geometry (structural, no module names)
# --------------------------------------------------------------------------

def _coverage_factors(spec) -> list[tuple[str, int]]:
    """Coverage multipliers carried by a KV-cache spec-like object.

    A block's *logical* token coverage can be larger than ``block_size`` when
    the spec declares compression or a parallel-context factor.  We derive the
    factor set from attributes actually present; callers can extend it.
    """
    out = [("block_size", int(getattr(spec, "block_size", 1) or 1))]
    for name in ("compress_ratio", "cp_world_size", "dcp_world_size",
                 "context_parallel_size"):
        val = getattr(spec, name, None)
        if val is None:
            continue
        try:
            val = int(val)
        except Exception:
            continue
        if val > 0 and val != 1:
            out.append((name, val))
    return out


def logical_block_tokens(spec, **factors) -> int:
    """Token coverage of one logical block for ``spec``.

    ``spec`` may be a group spec (has ``kv_cache_spec``) or the spec itself.
    Extra multipliers (e.g. runtime cp) can be passed as keyword factors.
    """
    inner = getattr(spec, "kv_cache_spec", spec)
    total = 1
    for _, val in _coverage_factors(inner):
        total *= val
    for val in factors.values():
        try:
            val = int(val)
        except Exception:
            continue
        if val > 0:
            total *= val
    return total


def granularity_vertices(granularity: int, ks=(1, 2, 3)) -> list[int]:
    """Boundary token counts ``k*G-1, k*G, k*G+1`` for k in ``ks``."""
    g = int(granularity)
    if g <= 0:
        raise ValueError("granularity must be positive")
    vals = set()
    for k in ks:
        base = int(k) * g
        vals.update((max(base - 1, 0), base, base + 1))
    return sorted(vals)


# --------------------------------------------------------------------------
# Phase x vertex matrix
# --------------------------------------------------------------------------

@dataclass
class Cell:
    status: str = UNEXPLAINED
    case: str = ""
    note: str = ""
    #: the invariant that was asserted for this cell (v8.1: "the call ran" is
    #: not evidence; the cell must name what was compared and what it showed)
    witness: str = ""
    #: the public entry this cell actually exercised (v8.2/M51): a phase name
    #: is not evidence the named operation ran
    entry: str = ""
    #: declared when the exercised entry provably has no vertex parameter
    #: (v8.2/M52), so an identical witness across vertices is legitimate
    vertex_invariant: bool = False


@dataclass
class PhaseMatrix:
    """Coverage matrix that gates termination.

    ``phases`` must be enumerated from the component's *public* surface
    (see :func:`public_lifecycle`), not from a list of known bug areas.
    A run is only complete when every cell is EXEC or NA-with-proof.
    """
    phases: list[str]
    vertices: list[int]
    _cells: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.phases:
            raise ValueError("phase list is empty: enumerate the public surface")
        if not self.vertices:
            raise ValueError("vertex list is empty: pass granularity vertices")
        for p in self.phases:
            for v in self.vertices:
                self._cells[(p, int(v))] = Cell()

    def mark(self, phase: str, vertex: int, case: str, note: str = "") -> None:
        self._check(phase, vertex)
        self._cells[(phase, int(vertex))] = Cell(status=EXEC, case=case,
                                                 note=note)

    def na(self, phase: str, vertex: int, reason: str, counter) -> None:
        """Mark NA; requires a reachability counter that is exactly 0."""
        self._check(phase, vertex)
        if counter != 0:
            raise AssertionError(
                f"NA requires counter==0 for {phase}@{vertex}, got {counter}")
        if not reason:
            raise AssertionError("NA requires a checkable reason")
        self._cells[(phase, int(vertex))] = Cell(status=NA, note=reason)

    def _check(self, phase, vertex):
        if (phase, int(vertex)) not in self._cells:
            raise KeyError(
                f"unregistered cell {phase}@{vertex}; phases={self.phases} "
                f"vertices={self.vertices}")

    @property
    def unexplained(self) -> list[tuple[str, int]]:
        return sorted(k for k, c in self._cells.items()
                      if c.status == UNEXPLAINED)

    def assert_complete(self) -> "PhaseMatrix":
        bad = self.unexplained
        if bad:
            raise AssertionError(
                f"{len(bad)} unexplained cells (phase@vertex): {bad[:12]}"
                f"{'...' if len(bad) > 12 else ''}")
        return self

    def coverage(self) -> dict:
        total = len(self._cells)
        ex = sum(1 for c in self._cells.values() if c.status == EXEC)
        na = sum(1 for c in self._cells.values() if c.status == NA)
        return {"total": total, "exec": ex, "na": na,
                "unexplained": total - ex - na}

    def render(self) -> str:
        head = "| phase | " + " | ".join(str(v) for v in self.vertices) + " |"
        sep = "|---|" + "---|" * len(self.vertices)
        rows = [head, sep]
        for p in self.phases:
            cells = []
            for v in self.vertices:
                c = self._cells[(p, int(v))]
                if c.status == EXEC:
                    cells.append(f"E:{c.case}" if c.case else "E")
                elif c.status == NA:
                    cells.append("NA")
                else:
                    cells.append("?")
            rows.append(f"| {p} | " + " | ".join(cells) + " |")
        return "\n".join(rows)


# --------------------------------------------------------------------------
# Conservation laws at boundaries
# --------------------------------------------------------------------------

@dataclass
class LawRecord:
    name: str
    observed: object
    expected: object
    holds: bool
    explanation: str = ""
    phase: str = ""
    observed_source: str = ""
    expected_source: str = ""

    @property
    def independent(self) -> bool:
        """Expected and observed must come from *different* producers.

        Comparing two ends of one ledger ("I submitted 117, I stored 117") is
        self-consistency, not a conservation law: a producer that drops every
        item still satisfies it.
        """
        return (bool(self.observed_source) and bool(self.expected_source)
                and self.observed_source != self.expected_source)


def jsonable(value, depth: int = 0):
    """Best-effort JSON-safe snapshot for ``gate.json`` evidence.

    ``gate.json`` is the only acceptance artifact, so every table that
    ``assert_complete()`` validates must also be readable from it.  Arbitrary
    witness values (tensors, buffers, closures) cannot be serialised, so they
    become a bounded ``repr``/placeholder -- enough to prove the cell was
    filled, without turning the artifact into a data dump.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<{type(value).__name__} len={len(value)}>"
    if depth >= 3:
        return repr(value)[:200]
    if isinstance(value, (list, tuple)):
        return [jsonable(v, depth + 1) for v in list(value)[:64]]
    if isinstance(value, (set, frozenset)):
        return [jsonable(v, depth + 1) for v in sorted(value, key=repr)[:64]]
    if isinstance(value, dict):
        return {str(k): jsonable(v, depth + 1)
                for k, v in list(value.items())[:64]}
    if callable(value):
        return f"<callable {getattr(value, '__name__', '?')}>"
    if hasattr(value, "__dict__"):
        return {k: jsonable(v, depth + 1) for k, v in vars(value).items()}
    return repr(value)[:200]


class ConservationProbe:
    """Record boundary laws and refuse unexplained violations.

    A ``clamp``/``slice`` behaviour is an implementation detail, not an
    explanation for a violated counter law; callers must state a rule
    (e.g. ``min(x, cap)``) that the code actually implements.
    """

    def __init__(self):
        self.records: list[LawRecord] = []

    def law(self, name: str, observed, expected, *, phase: str = "",
            explanation: str = "", observed_source: str = "",
            expected_source: str = "") -> LawRecord:
        rec = LawRecord(name=name, observed=observed, expected=expected,
                        holds=(observed == expected),
                        explanation=explanation, phase=phase,
                        observed_source=observed_source,
                        expected_source=expected_source)
        self.records.append(rec)
        return rec

    def holds(self, name: str, observed, expected, **kw) -> bool:
        return self.law(name, observed, expected, **kw).holds

    def violations(self) -> list[LawRecord]:
        return [r for r in self.records if not r.holds]

    def unexplained_violations(self) -> list[LawRecord]:
        return [r for r in self.records if not r.holds and not r.explanation]

    def assert_clean(self) -> "ConservationProbe":
        bad = self.unexplained_violations()
        if bad:
            raise AssertionError("unexplained law violations: " + ", ".join(
                f"{r.name}({r.phase}) {r.observed!r}!={r.expected!r}"
                for r in bad))
        return self

    def self_consistent(self) -> list[LawRecord]:
        """Laws whose two sides share a source (not a real boundary law)."""
        return [r for r in self.records if not r.independent]

    def assert_independent(self) -> "ConservationProbe":
        """Every law must compare two independently produced quantities."""
        bad = self.self_consistent()
        if bad:
            raise AssertionError(
                "laws without an independent expected source: " + ", ".join(
                    f"{r.name}({r.phase or '-'})"
                    f"[{r.observed_source or '?'} vs "
                    f"{r.expected_source or '?'}]" for r in bad))
        return self

    def to_json(self) -> dict:
        return {"records": [
            {"name": r.name, "phase": r.phase,
             "observed": jsonable(r.observed),
             "expected": jsonable(r.expected),
             "holds": r.holds, "independent": r.independent,
             "explanation": r.explanation,
             "observed_source": r.observed_source,
             "expected_source": r.expected_source}
            for r in self.records]}

    def render(self) -> str:
        rows = ["| law | phase | observed | expected | sources | verdict |",
                "|---|---|---|---|---|---|"]
        for r in self.records:
            src = (f"{r.observed_source or '?'} / "
                   f"{r.expected_source or '?'}")
            if not r.holds:
                verdict = "VIOLATED"
            elif not r.independent:
                verdict = "SELF-CONSISTENT"
            else:
                verdict = "OK"
            rows.append(f"| {r.name} | {r.phase} | {r.observed!r} | "
                        f"{r.expected!r} | {src} | {verdict} |")
        return "\n".join(rows)


# --------------------------------------------------------------------------
# Sync surfaces: four asynchronous states
# --------------------------------------------------------------------------

@dataclass
class FlushWindowResult:
    unsubmitted_ok: bool
    submitted_unregistered_synced: int
    registered_synced: int
    completed_synced: int
    window_gap: bool
    # A surface whose flush *cannot* ever sync anything (e.g. the underlying
    # hardware leaf turns the stream wait into a no-op) has no control by
    # construction.  That is a fidelity gap in the harness, not evidence for
    # or against a window: say so instead of recording a false CONFIRMED.
    na_reason: str = ""

    def assert_control(self) -> "FlushWindowResult":
        if self.na_reason:
            return self
        if self.registered_synced <= 0:
            raise AssertionError(
                "control failed: a registered item was not synced by flush; "
                "the probe cannot distinguish a window gap from a dead flush")
        if self.completed_synced <= 0:
            raise AssertionError(
                "control failed: a completed item was not synced by flush")
        return self

    @property
    def verdict(self) -> str:
        if self.na_reason:
            return "NA"
        return "WINDOW_GAP" if self.window_gap else "COVERED"


class FlushWindowProbe:
    """Drive one barrier surface through the four async states.

    Caller supplies the four adapters; the probe never assumes a transfer
    object or a library.  ``synced`` must return a *count* (or a set), so the
    probe can report 0 vs >0 without knowing what is being counted.

    States:
      1. nothing submitted        -> synced must be 0
      2. submitted, not registered-> flush -> observe (the window)
      3. registered, incomplete   -> flush -> must be > 0   (control)
      4. complete                 -> flush -> must be > 0
    """

    def __init__(self, submit, register, flush, synced, *,
                 completion=None):
        self.submit = submit
        self.register = register
        self.flush = flush
        self.synced = synced
        self.completion = completion

    @staticmethod
    def _as_int(v) -> int:
        try:
            return int(v)
        except Exception:
            try:
                return len(v)
            except Exception:
                return 0 if not v else 1

    def run(self) -> FlushWindowResult:
        self.flush()
        unsubmitted = self._as_int(self.synced())
        self.submit()
        self.flush()
        submitted = self._as_int(self.synced())
        self.register()
        self.flush()
        registered = self._as_int(self.synced())
        if self.completion is not None:
            self.completion()
            self.flush()
        completed = self._as_int(self.synced())
        res = FlushWindowResult(
            unsubmitted_ok=(unsubmitted == 0),
            submitted_unregistered_synced=submitted,
            registered_synced=registered,
            completed_synced=completed,
            window_gap=(submitted == 0 and registered > 0),
        )
        return res


# --------------------------------------------------------------------------
# Call-order witness
# --------------------------------------------------------------------------

@dataclass
class CallOrderWitness:
    """Record the order of named events inside a real call chain.

    Callers wrap production methods with :func:`witness.patched` and call
    ``note("scan")`` / ``note("hash_staged")``; then ``assert_order`` turns
    "A runs before B" into an executable claim.
    """
    label: str = "call-order"
    events: list[str] = field(default_factory=list)

    def note(self, name: str) -> None:
        self.events.append(str(name))

    def first(self, name: str) -> int:
        try:
            return self.events.index(name)
        except ValueError:
            return -1

    def assert_order(self, earlier: str, later: str) -> "CallOrderWitness":
        i, j = self.first(earlier), self.first(later)
        if i < 0 or j < 0:
            raise AssertionError(
                f"{self.label}: event missing ({earlier}={i}, {later}={j}) in "
                f"{self.events}")
        if not i < j:
            raise AssertionError(
                f"{self.label}: expected {earlier!r} before {later!r}, got "
                f"{self.events}")
        return self

    def describe(self) -> str:
        return " -> ".join(self.events)


# --------------------------------------------------------------------------
# Surface enumeration (helps fill the matrix, still structural)
# --------------------------------------------------------------------------

_BARRIER_RE = re.compile(
    r"(flush|sync|wait|drain|join|barrier|complete|finish|settle|commit)",
    re.IGNORECASE)


def public_lifecycle(obj, *, min_len: int = 1) -> list[str]:
    """Sorted public method/attribute names of ``obj`` (phase candidates)."""
    names = []
    for name in dir(obj):
        if name.startswith("_"):
            continue
        if len(name) < min_len:
            continue
        try:
            attr = getattr(obj, name)
        except Exception:
            continue
        if callable(attr):
            names.append(name)
    return sorted(names)


def barrier_surfaces(objs, *, limit: int = 40) -> list[str]:
    """Barrier-like public methods across ``objs`` ("Class.method" strings)."""
    out = []
    if not isinstance(objs, (list, tuple)):
        objs = [objs]
    for obj in objs:
        cls = type(obj).__name__
        for name in public_lifecycle(obj):
            if _BARRIER_RE.search(name):
                out.append(f"{cls}.{name}")
                if len(out) >= limit:
                    return out
    return out
