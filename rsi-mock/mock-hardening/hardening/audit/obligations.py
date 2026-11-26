"""v8.4 obligations: scenario breadth, threshold vertices, claim evidence.

v8.3 closed the honesty holes *inside* one run: every executed phase names its
entries (M51), the allocator is judged rather than assumed (M50), and low
coverage is a signal instead of a silent ratio.  A round could still be
internally immaculate and yet:

  * drop whole scenarios that earlier rounds executed (v8.1 fix site: the six
    phases were each driven by one case, so the five residuals shared with the
    baseline never showed up; R2 was simply gone);
  * exercise a policy threshold on one side only (``keep_alive`` capped at 64,
    ``max_hit_len`` capped at 127 -- a cap is only observable at the cap and
    one step below it);
  * re-declare a defect "fixed" from reading the diff, without re-running the
    trigger and without a control group that goes red when the fix is undone.

The three ledgers below are mandatory ``AuditGate`` arguments, exactly like
the LATENT ledger.  A round either populates them or declares -- in writing,
with a reason -- that the axis does not apply.  Silence is refused.

Deliberately dependency-free (stdlib only), so the published gate rules can be
checked by CI without torch/vllm.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

EXEC = "EXEC"
NA = "NA"

FIXED = "FIXED"
REFUTED = "REFUTED"
OPEN = "OPEN"
CLAIM_KINDS = (FIXED, REFUTED, OPEN)


def _blank(value) -> bool:
    return not str(value or "").strip()


# --------------------------------------------------------------------------
# Scenario breadth: every registered scenario is run or excused (M54)
# --------------------------------------------------------------------------

@dataclass
class ScenarioRow:
    sid: str
    axis: str
    status: str
    evidence: str
    cases: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"id": self.sid, "axis": self.axis, "status": self.status,
                "evidence": self.evidence, "cases": list(self.cases)}


@dataclass
class ScenarioLedger:
    """A round answers for the scenarios earlier rounds ran (M54).

    ``required`` is a registry of scenario ids -- by default the
    ``target`` column of ``e2e/manifest.tsv``, which is already the single
    source of truth for "which scenarios exist".  Each registered scenario
    must be either executed (>=1 case id + trigger evidence) or excluded with
    a reason.  A round that registers nothing is not "narrow", it is
    unanswered: that is precisely how R2/R5 disappeared between rounds.
    """

    required: tuple = ()
    profile: str = ""
    rows: dict = field(default_factory=dict)
    none_reason: str = ""

    def __post_init__(self) -> None:
        kept = []
        for sid in self.required:
            sid = str(sid or "").strip()
            if not sid:
                raise AssertionError(
                    "scenario registry contains a blank id; a blank row "
                    "silently drops one scenario from the requirement")
            if sid not in kept:
                kept.append(sid)
        self.required = tuple(kept)

    # -- registry ---------------------------------------------------------
    @classmethod
    def load_required(cls, path=None, profile: str = "166_v7.2",
                      id_column: str = "case_id",
                      profile_column: str = "target") -> "ScenarioLedger":
        """Load a registry from a manifest TSV.

        Missing file raises: an empty registry that *looks* loaded is the
        failure this ledger exists to prevent.
        """
        if path is None:
            path = (Path(__file__).resolve().parents[2]
                    / "e2e" / "manifest.tsv")
        path = Path(path)
        if not path.is_file():
            raise AssertionError(
                f"scenario registry {path} does not exist; refusing to "
                "treat a missing registry as 'no scenarios to answer for'")
        ids = []
        with path.open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                sid = str(row.get(id_column) or "").strip()
                target = str(row.get(profile_column) or "").strip()
                if not sid:
                    continue
                if profile and target != profile:
                    continue
                ids.append(sid)
        return cls(required=tuple(ids), profile=profile)

    # -- answers ----------------------------------------------------------
    def _check_registered(self, sid: str) -> str:
        sid = str(sid or "").strip()
        if not sid:
            raise AssertionError("scenario id is blank")
        if self.required and sid not in self.required:
            raise AssertionError(
                f"scenario {sid!r} is not in the registry "
                f"({list(self.required)[:8]}...); an unregistered id is a "
                "typo that hides a dropped scenario")
        return sid

    def record(self, sid: str, *, evidence: str, axis: str = "",
               cases=()) -> "ScenarioLedger":
        sid = self._check_registered(sid)
        if sid in self.rows:
            raise AssertionError(f"scenario {sid!r} answered twice")
        cases = [str(c).strip() for c in cases if str(c or "").strip()]
        if not cases:
            raise AssertionError(
                f"scenario {sid!r}: record() needs at least one case id; a "
                "scenario without a case is a claim, not an execution")
        if _blank(evidence):
            raise AssertionError(
                f"scenario {sid!r}: evidence is blank; name the request "
                "parameters / log anchors that prove the scenario ran")
        self.rows[sid] = ScenarioRow(sid, axis, EXEC, evidence, cases)
        return self

    def na(self, sid: str, *, reason: str, axis: str = "") -> "ScenarioLedger":
        sid = self._check_registered(sid)
        if sid in self.rows:
            raise AssertionError(f"scenario {sid!r} answered twice")
        if _blank(reason):
            raise AssertionError(
                f"scenario {sid!r}: NA needs a reason *and* the executor "
                "attempt; 'unreachable' without why is the v7.2 pattern")
        self.rows[sid] = ScenarioRow(sid, axis, NA, reason, [])
        return self

    def declare_none(self, reason: str) -> "ScenarioLedger":
        if _blank(reason):
            raise AssertionError(
                "declare_none requires a reason; 'none' without a reason is "
                "indistinguishable from 'did not look'")
        if self.required:
            raise AssertionError(
                f"declare_none is refused while {len(self.required)} "
                "scenario(s) are registered; execute or NA each one")
        if self.rows:
            raise AssertionError(
                "declare_none cannot coexist with recorded scenarios")
        self.none_reason = reason
        return self

    # -- judgement --------------------------------------------------------
    @property
    def uncovered(self) -> list:
        return [s for s in self.required if s not in self.rows]

    @property
    def executed(self) -> list:
        return [s for s, r in self.rows.items() if r.status == EXEC]

    def assert_complete(self) -> "ScenarioLedger":
        if not self.required and not self.rows and not self.none_reason:
            raise AssertionError(
                "SCENARIO ledger silent: register the scenarios earlier "
                "rounds ran (ScenarioLedger.load_required(profile=...)), or "
                "call declare_none(reason=...) when the site has none")
        if self.uncovered:
            raise AssertionError(
                f"SCENARIO ledger: {len(self.uncovered)} registered "
                f"scenario(s) neither executed nor excused: "
                f"{self.uncovered[:8]} -- a scenario that is neither run nor "
                "excused is how R2/R5 disappeared between rounds")
        return self

    def to_json(self) -> dict:
        return {"profile": self.profile,
                "required": list(self.required),
                "rows": [r.as_dict() for r in self.rows.values()],
                "uncovered": self.uncovered,
                "none_reason": self.none_reason}


# --------------------------------------------------------------------------
# Threshold vertices: a cap is observable at the cap and one step below (M55)
# --------------------------------------------------------------------------

@dataclass
class ThresholdSpec:
    """A policy threshold lifted from real source, with both sides named.

    ``policy`` must point at the upstream contract (file:line or symbol); a
    threshold invented here would manufacture findings.
    """

    tid: str
    policy: str
    threshold: str
    sides: tuple = ("at", "below")
    note: str = ""

    def __post_init__(self) -> None:
        for name in ("tid", "policy", "threshold"):
            if _blank(getattr(self, name)):
                raise AssertionError(
                    f"threshold spec {self.tid!r}: {name} is blank; a "
                    "threshold without its policy anchor cannot be trusted")
        if not self.sides:
            raise AssertionError(
                f"threshold spec {self.tid!r}: no sides named; a "
                "single-sided cap is exactly the v8.1 blind spot")

    def as_dict(self) -> dict:
        return {"id": self.tid, "policy": self.policy,
                "threshold": self.threshold, "sides": list(self.sides),
                "note": self.note}


@dataclass
class ThresholdRow:
    tid: str
    side: str
    status: str
    observed: str
    evidence: str

    def as_dict(self) -> dict:
        return {"id": self.tid, "side": self.side, "status": self.status,
                "observed": self.observed, "evidence": self.evidence}


@dataclass
class ThresholdLedger:
    """Every registered cap is examined on both sides (M55).

    ``keep_alive`` capped at 64 and ``max_hit_len`` capped at 127 are only
    observable when a case lands *on* the cap and another lands one step
    below it.  A run that only ever sees 3 live handles (or a 3-token hit)
    has said nothing about either cap, however green it looks.
    """

    required: tuple = ()
    rows: dict = field(default_factory=dict)
    none_reason: str = ""

    def __post_init__(self) -> None:
        seen = []
        for spec in self.required:
            if not isinstance(spec, ThresholdSpec):
                raise AssertionError(
                    f"threshold registry entries must be ThresholdSpec, got "
                    f"{type(spec).__name__}")
            if spec.tid in [s.tid for s in seen]:
                raise AssertionError(f"threshold {spec.tid!r} declared twice")
            seen.append(spec)
        self.required = tuple(seen)

    @classmethod
    def load_required(cls, path=None) -> "ThresholdLedger":
        """Load ``tid/policy/threshold/sides`` rows from a TSV.

        ``sides`` is comma-separated.  Missing file raises, for the same
        reason ``ScenarioLedger.load_required`` does.
        """
        if path is None:
            path = Path(__file__).resolve().parent / "thresholds.tsv"
        path = Path(path)
        if not path.is_file():
            raise AssertionError(
                f"threshold registry {path} does not exist; refusing to "
                "treat a missing registry as 'no thresholds to answer for'")
        specs = []
        with path.open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                tid = str(row.get("tid") or "").strip()
                if not tid:
                    continue
                sides = tuple(s.strip() for s in
                              str(row.get("sides") or "at,below").split(",")
                              if s.strip())
                specs.append(ThresholdSpec(
                    tid=tid,
                    policy=str(row.get("policy") or "").strip(),
                    threshold=str(row.get("threshold") or "").strip(),
                    sides=sides,
                    note=str(row.get("note") or "").strip()))
        return cls(required=tuple(specs))

    # -- answers ----------------------------------------------------------
    def _spec(self, tid: str) -> ThresholdSpec:
        for spec in self.required:
            if spec.tid == tid:
                return spec
        raise AssertionError(
            f"threshold {tid!r} is not registered "
            f"({[s.tid for s in self.required][:8]}); an unregistered id "
            "means the cap this round examined is not in the registry")

    def _check_side(self, tid: str, side: str):
        spec = self._spec(tid)
        side = str(side or "").strip()
        if side not in spec.sides:
            raise AssertionError(
                f"threshold {tid!r}: side {side!r} is not one of "
                f"{list(spec.sides)}")
        key = (tid, side)
        if key in self.rows:
            raise AssertionError(f"threshold {tid!r}@{side} answered twice")
        return key

    def record(self, tid: str, *, side: str, observed,
               evidence: str) -> "ThresholdLedger":
        key = self._check_side(tid, side)
        if _blank(observed):
            raise AssertionError(
                f"threshold {tid!r}@{side}: observed value is blank; the "
                "point of the vertex is the number that landed there")
        if _blank(evidence):
            raise AssertionError(
                f"threshold {tid!r}@{side}: evidence is blank; name the case "
                "and the log/source anchor that prove this side was reached")
        self.rows[key] = ThresholdRow(tid, side, EXEC, str(observed),
                                      str(evidence))
        return self

    def na(self, tid: str, *, side: str, reason: str) -> "ThresholdLedger":
        key = self._check_side(tid, side)
        if _blank(reason):
            raise AssertionError(
                f"threshold {tid!r}@{side}: NA needs a reason and the "
                "executor attempt")
        self.rows[key] = ThresholdRow(tid, side, NA, reason, "")
        return self

    def declare_none(self, reason: str) -> "ThresholdLedger":
        if _blank(reason):
            raise AssertionError(
                "declare_none requires a reason; 'none' without a reason is "
                "indistinguishable from 'did not look'")
        if self.required:
            raise AssertionError(
                f"declare_none is refused while {len(self.required)} "
                "threshold(s) are registered; answer both sides of each")
        if self.rows:
            raise AssertionError(
                "declare_none cannot coexist with recorded threshold sides")
        self.none_reason = reason
        return self

    # -- judgement --------------------------------------------------------
    @property
    def missing_sides(self) -> list:
        out = []
        for spec in self.required:
            for side in spec.sides:
                if (spec.tid, side) not in self.rows:
                    out.append(f"{spec.tid}@{side}")
        return out

    def assert_complete(self) -> "ThresholdLedger":
        if not self.required and not self.rows and not self.none_reason:
            raise AssertionError(
                "THRESHOLD ledger silent: register every policy cap "
                "(ThresholdLedger(required=(ThresholdSpec(...),))) or call "
                "declare_none(reason=...) when the site has none")
        if self.missing_sides:
            raise AssertionError(
                f"THRESHOLD ledger: {len(self.missing_sides)} side(s) never "
                f"answered: {self.missing_sides[:8]}; testing only one side "
                "of a cap is how a keep_alive=64 boundary stays invisible")
        return self

    def to_json(self) -> dict:
        return {"required": [s.as_dict() for s in self.required],
                "rows": [r.as_dict() for r in self.rows.values()],
                "missing_sides": self.missing_sides,
                "none_reason": self.none_reason}


# --------------------------------------------------------------------------
# Claims: "fixed"/"refuted" needs a re-run and a control group (M56)
# --------------------------------------------------------------------------

@dataclass
class ClaimRow:
    cid: str
    subject: str
    kind: str
    evidence: str
    control: str
    rerun: str

    def as_dict(self) -> dict:
        return {"id": self.cid, "subject": self.subject, "kind": self.kind,
                "evidence": self.evidence, "control": self.control,
                "rerun": self.rerun}


@dataclass
class ClaimLedger:
    """Every carried claim is either proven or still open (M56).

    The v8.1 fix-site report marked ``popleft_n`` "fixed" from the diff and
    closed; the guard was real, but nobody re-ran the trigger, so the next
    round could not tell "fixed" from "not looked at".  A FIXED/REFUTED claim
    therefore needs three strings: the code anchor (evidence), the control
    group that goes red when the code is put back (control), and the re-run
    that reproduced it (rerun).  An OPEN claim needs only evidence of why it
    is still open.
    """

    rows: dict = field(default_factory=dict)
    none_reason: str = ""

    def record(self, cid: str, *, subject: str, kind: str,
               evidence: str = "", control: str = "",
               rerun: str = "") -> "ClaimLedger":
        cid = str(cid or "").strip()
        if not cid:
            raise AssertionError("claim id is blank")
        if cid in self.rows:
            raise AssertionError(f"claim {cid!r} recorded twice")
        kind = str(kind or "").strip().upper()
        if kind not in CLAIM_KINDS:
            raise AssertionError(
                f"claim {cid!r}: kind {kind!r} is not one of "
                f"{list(CLAIM_KINDS)}")
        if _blank(subject):
            raise AssertionError(f"claim {cid!r}: subject is blank")
        if kind in (FIXED, REFUTED):
            for name, value in (("evidence", evidence),
                                ("control", control), ("rerun", rerun)):
                if _blank(value):
                    raise AssertionError(
                        f"claim {cid!r} ({kind}) needs {name}: a fixed/refuted "
                        "claim must carry the code anchor, the control group "
                        "that goes red when the code is put back, and the "
                        "re-run that reproduced it")
        elif _blank(evidence):
            raise AssertionError(
                f"claim {cid!r} (OPEN) needs evidence of why it is still open")
        self.rows[cid] = ClaimRow(cid, str(subject), kind, str(evidence),
                                  str(control), str(rerun))
        return self

    def declare_none(self, reason: str) -> "ClaimLedger":
        if _blank(reason):
            raise AssertionError(
                "declare_none requires a reason; 'none' without a reason is "
                "indistinguishable from 'did not look'")
        if self.rows:
            raise AssertionError(
                "declare_none cannot coexist with recorded claims")
        self.none_reason = reason
        return self

    def assert_complete(self) -> "ClaimLedger":
        if not self.rows and not self.none_reason:
            raise AssertionError(
                "CLAIM ledger silent: every 'fixed'/'refuted'/'open' the "
                "round carries must be record(...)ed with evidence; call "
                "declare_none(reason=...) when the round claims nothing")
        return self

    def to_json(self) -> dict:
        return {"rows": [r.as_dict() for r in self.rows.values()],
                "none_reason": self.none_reason}


# --------------------------------------------------------------------------
# Second registry: a risk the first registry cannot quietly drop (M57)
# --------------------------------------------------------------------------

RISK_EXEC = "EXEC"
RISK_CONFIRMED = "CONFIRMED"
RISK_REFUTED = "REFUTED"
RISK_NA = "NA"
RISK_VERDICTS = (RISK_EXEC, RISK_CONFIRMED, RISK_REFUTED, RISK_NA)


@dataclass
class RiskSpec:
    """A known risk that the round must answer for, by id and anchor."""

    rid: str
    anchor: str
    note: str = ""

    def __post_init__(self) -> None:
        for name in ("rid", "anchor"):
            if _blank(getattr(self, name)):
                raise AssertionError(
                    f"risk spec {self.rid!r}: {name} is blank; a risk without "
                    "an anchor cannot be audited")

    def as_dict(self) -> dict:
        return {"id": self.rid, "anchor": self.anchor, "note": self.note}


@dataclass
class RiskRow:
    rid: str
    anchor: str
    verdict: str
    evidence: str

    def as_dict(self) -> dict:
        return {"id": self.rid, "anchor": self.anchor,
                "verdict": self.verdict, "evidence": self.evidence}


@dataclass
class RiskLedger:
    """v8.5: the list the round does not get to shrink (M57).

    v8.4 made the *registered* scenarios mandatory, and v8.4's own rerun then
    exposed the flaw: F1/F2/F4 -- three findings v8.1 had CONFIRMED -- were
    not in ``e2e/manifest.tsv`` and were therefore never asked.  A gate that
    only enforces the list it is handed rewards shrinking the list.

    This second registry is supplied by the framework (``risk_registry.tsv``),
    not by the round.  Every risk is either EXEC (driven and observed),
    CONFIRMED (defect reproduced), REFUTED (guard verified by mutation), or
    NA with a reason.
    """

    required: tuple = ()
    rows: dict = field(default_factory=dict)
    none_reason: str = ""

    def __post_init__(self) -> None:
        kept, seen = [], set()
        for spec in self.required:
            if not isinstance(spec, RiskSpec):
                raise AssertionError(
                    f"risk registry entries must be RiskSpec, got "
                    f"{type(spec).__name__}")
            if spec.rid in seen:
                raise AssertionError(f"risk {spec.rid!r} declared twice")
            seen.add(spec.rid)
            kept.append(spec)
        self.required = tuple(kept)

    @classmethod
    def load_required(cls, path=None) -> "RiskLedger":
        if path is None:
            path = Path(__file__).resolve().parent / "risk_registry.tsv"
        path = Path(path)
        if not path.is_file():
            raise AssertionError(
                f"risk registry {path} does not exist; refusing to treat a "
                "missing registry as 'no risks to answer for'")
        specs = []
        with path.open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                rid = str(row.get("risk_id") or "").strip()
                if not rid:
                    continue
                specs.append(RiskSpec(
                    rid=rid,
                    anchor=str(row.get("anchor") or "").strip(),
                    note=str(row.get("note") or "").strip()))
        return cls(required=tuple(specs))

    def _spec(self, rid: str) -> RiskSpec:
        for spec in self.required:
            if spec.rid == rid:
                return spec
        raise AssertionError(
            f"risk {rid!r} is not registered "
            f"({[s.rid for s in self.required][:8]}); an unregistered id "
            "means this round answered a risk nobody asked about")

    def record(self, rid: str, *, verdict: str,
               evidence: str = "") -> "RiskLedger":
        spec = self._spec(rid)
        if rid in self.rows:
            raise AssertionError(f"risk {rid!r} answered twice")
        verdict = str(verdict or "").strip().upper()
        if verdict not in RISK_VERDICTS:
            raise AssertionError(
                f"risk {rid!r}: verdict {verdict!r} is not one of "
                f"{list(RISK_VERDICTS)}")
        if verdict == RISK_NA:
            raise AssertionError(
                f"risk {rid!r}: NA must go through na(reason=...), so that "
                "the excuse cannot be blank")
        if _blank(evidence):
            raise AssertionError(
                f"risk {rid!r} ({verdict}) needs evidence: the case id and "
                "the file:line that decide the verdict")
        self.rows[rid] = RiskRow(rid, spec.anchor, verdict, str(evidence))
        return self

    def na(self, rid: str, *, reason: str) -> "RiskLedger":
        spec = self._spec(rid)
        if rid in self.rows:
            raise AssertionError(f"risk {rid!r} answered twice")
        if _blank(reason):
            raise AssertionError(
                f"risk {rid!r}: NA needs a reason and the executor attempt; "
                "'not audited' without why is the pattern this ledger forbids")
        self.rows[rid] = RiskRow(rid, spec.anchor, RISK_NA, str(reason))
        return self

    def declare_none(self, reason: str) -> "RiskLedger":
        if _blank(reason):
            raise AssertionError(
                "declare_none requires a reason; 'none' without a reason is "
                "indistinguishable from 'did not look'")
        if self.required:
            raise AssertionError(
                f"declare_none is refused while {len(self.required)} risk(s) "
                "are registered; answer each one")
        if self.rows:
            raise AssertionError(
                "declare_none cannot coexist with answered risks")
        self.none_reason = reason
        return self

    @property
    def unanswered(self) -> list:
        return [s.rid for s in self.required if s.rid not in self.rows]

    def assert_complete(self) -> "RiskLedger":
        if not self.required and not self.rows and not self.none_reason:
            raise AssertionError(
                "RISK ledger silent: register the known risks "
                "(RiskLedger.load_required()), or call declare_none(reason=...) "
                "when the site has none")
        if self.unanswered:
            raise AssertionError(
                f"RISK ledger: {len(self.unanswered)} registered risk(s) "
                f"unanswered: {self.unanswered[:8]} -- v8.4 missed F1/F2/F4 "
                "because the scenario registry did not list them, and a "
                "registry that can shrink is the defect")
        return self

    def to_json(self) -> dict:
        return {"required": [s.as_dict() for s in self.required],
                "rows": [r.as_dict() for r in self.rows.values()],
                "unanswered": self.unanswered,
                "none_reason": self.none_reason}


__all__ = [
    "EXEC", "NA", "FIXED", "REFUTED", "OPEN", "CLAIM_KINDS",
    "ScenarioRow", "ScenarioLedger",
    "ThresholdSpec", "ThresholdRow", "ThresholdLedger",
    "ClaimRow", "ClaimLedger",
    "RISK_EXEC", "RISK_CONFIRMED", "RISK_REFUTED", "RISK_NA",
    "RISK_VERDICTS", "RiskSpec", "RiskRow", "RiskLedger",
]
