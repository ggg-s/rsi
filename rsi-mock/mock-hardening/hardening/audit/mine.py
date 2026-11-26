"""Gate-weakness miner (v8.4 / M53).

Run this on every round's ``gate.json`` before accepting the report.  The
question it answers is not "did the target break?" but **"what did this
artifact let slide?"** -- the pathologies below each preceded a missed defect
at least once in the v1..v8.1 history:

Severity is not advice: v8.3 has no advisory tier, so *any* signal makes the
CLI exit non-zero and blocks the round.  BLOCKER = the artifact cannot be
accepted as evidence; WEAK = the artifact is shaped in a way that has hidden
a defect before and must be reshaped or explicitly answered.

  * a phase closed without executing its namesake entry (v8.1 fix site:
    18 ``evict`` cells, zero ``evict_blocks`` calls);
  * one witness stamped across many vertices (v8 fix site: ``n=-1 -> 0``);
  * an allocator ledger that never saw the negative vertex (v7.2);
  * a confirmed mechanism whose reachability was refuted, then forgotten
    (``popleft_n`` across v1..v7.2);
  * a round that never answered for the scenarios earlier rounds ran, or
    drove every phase with a single case (v8.1 fix site: 5 shared residuals
    invisible);
  * a cap examined on one side only (``keep_alive`` at 64 / ``max_hit_len``
    at 0);
  * a "fixed"/"refuted" claim carried without a re-run and a control group
    (v8.1 fix site: ``popleft_n``).

Each signal names severity, the artifact location, and which rule class would
prevent the next miss (M-rule / CV-rule / probe).  This is the automated half
of the self-iteration loop; ``docs/07_GATE_WEAKNESS_MINING.md`` is the human
half.
"""

from __future__ import annotations

import json

BLOCKER = "BLOCKER"
WEAK = "WEAK"
#: Kept only so old artifacts (which used an advisory tier) still sort and
#: count; v8.3 emits no INFO signal.
INFO = "INFO"


def _sig(sid, severity, where, detail, suggested):
    return {"id": sid, "severity": severity, "where": where,
            "detail": detail, "suggested": suggested}


def _leaf(name: str) -> str:
    return str(name or "").rsplit(".", 1)[-1].split("<")[0].strip()


def _entry_matches(tracked: str, queried: str) -> bool:
    return tracked == queried or (tracked and _leaf(tracked) == _leaf(queried))


def mine(gate: dict) -> list[dict]:
    """Scan one gate artifact and return weakness signals (never raises)."""
    out: list[dict] = []
    phases = gate.get("phases") or {}
    cells = phases.get("cells") or []
    cov = phases.get("coverage") or {}
    req = phases.get("required_entries") or {}

    exec_cells = [c for c in cells if c.get("status") == "EXEC"]
    na_cells = [c for c in cells if c.get("status") == "NA"]

    # 1. artifact cannot be accepted at all ------------------------------
    if gate.get("_finalized") is False:
        out.append(_sig(
            "unclosed_gate", BLOCKER, "gate._finalized",
            f"gate refused to close: {gate.get('_finalize_error', '')}",
            "fix the red cells / missing tables; do not accept a partial gate"))
    if cov.get("unexplained"):
        out.append(_sig(
            "unexplained_cells", BLOCKER, "phases.coverage.unexplained",
            f"{cov['unexplained']} unexplained cell(s) of {cov.get('total')}",
            "execute or NA-with-executor-attempt each cell"))

    # 2. phase renamed its operation -------------------------------------
    by_phase = {}
    for c in exec_cells:
        by_phase.setdefault(c.get("phase"), []).append(c)
    undeclared = sorted(p for p in by_phase if not req.get(p))
    if undeclared:
        out.append(_sig(
            "phase_entries_undeclared", BLOCKER, "phases.required_entries",
            f"phases with EXEC cells but no declared entries: {undeclared}",
            "M51: declare the public entries each executed phase must "
            "exercise; declaring nothing lets any operation stand in for the "
            "phase"))
    for phase, required in req.items():
        if phase not in by_phase:
            # All-NA phase: NA documents unreachability; nothing to execute.
            continue
        done = by_phase[phase]
        for entry in required:
            hit = [c for c in done if _entry_matches(c.get("entry", ""), entry)]
            if not hit:
                out.append(_sig(
                    "phase_entry_gap", BLOCKER, f"phases.{phase}",
                    f"declared entry {entry!r} has no EXEC cell; executed "
                    f"entries={sorted({c.get('entry') for c in done})}",
                    "M51: wrap the real callable with entries.track and mark a "
                    "cell for that entry"))

    entryless = [c for c in exec_cells if not str(c.get("entry", "")).strip()]
    if entryless:
        by = {}
        for c in entryless:
            by[c.get("phase")] = by.get(c.get("phase"), 0) + 1
        out.append(_sig(
            "entryless_cells", BLOCKER, "phases.cells",
            f"{len(entryless)} EXEC cell(s) name no entry: {by}",
            "M51: a cell must name the public entry it exercised"))

    # 3. coverage inflation ----------------------------------------------
    groups = {}
    for c in exec_cells:
        key = (c.get("phase"), c.get("case"), c.get("witness"))
        groups.setdefault(key, []).append(c)
    stamped = []
    for (phase, case, _w), cs in groups.items():
        verts = {c.get("vertex") for c in cs}
        if len(verts) >= 2 and not all(c.get("vertex_invariant") for c in cs):
            stamped.append((phase, case, sorted(verts)))
    if stamped:
        out.append(_sig(
            "stamped_witness", WEAK, "phases.cells",
            f"{len(stamped)} witness group(s) reused verbatim across "
            f"vertices: {[(p, len(v)) for p, _c, v in stamped][:6]}",
            "M52: include the vertex in the observed value, or declare "
            "vertex_invariant for entries with no vertex parameter"))

    for phase, cs in by_phase.items():
        cases = {c.get("case") for c in cs}
        wits = {c.get("witness") for c in cs}
        if len(cs) >= 5 and len(cases) == 1:
            out.append(_sig(
                "single_case_axis", WEAK, f"phases.{phase}",
                f"{len(cs)} cells share one case {sorted(cases)[0]!r}",
                "probe: one case per vertex, or declare the axis invariant"))
        if len(cs) >= 5 and len(wits) == 1:
            out.append(_sig(
                "single_witness_axis", WEAK, f"phases.{phase}",
                f"{len(cs)} cells share one witness {sorted(wits)[0]!r}",
                "M52"))

    # 4. phases that only produced NAs -----------------------------------
    na_by_phase = {}
    for c in na_cells:
        na_by_phase[c.get("phase")] = na_by_phase.get(c.get("phase"), 0) + 1
    for phase, n in na_by_phase.items():
        if not by_phase.get(phase):
            out.append(_sig(
                "na_only_phase", WEAK, f"phases.{phase}",
                f"all {n} cell(s) are NA; no EXEC cell in this phase",
                "probe: find an executor path that reaches this phase, or "
                "explain why the whole phase is unreachable"))

    # 5. allocator ledger -------------------------------------------------
    alloc = gate.get("allocator") or {}
    ledger = alloc.get("ledger") or []
    excused = bool(str(alloc.get("not_applicable_reason") or "").strip())
    owners = gate.get("state_owners") or {}
    if not alloc or (not alloc.get("installed") and not excused):
        out.append(_sig(
            "allocator_undeclared", BLOCKER, "allocator",
            "allocator witness is neither installed nor explicitly excused",
            "M50: install AllocatorWitness() and judge n in (-1, 0, 1), or "
            "call not_applicable(reason=...); omission is not a declaration"))
    if excused and any(
            isinstance(rec, dict) and rec.get("bound")
            for role, rec in owners.items()
            if role in ("block_pool", "free_queue")):
        out.append(_sig(
            "allocator_excused_but_bound", BLOCKER, "allocator",
            "allocator declared not applicable while block_pool/free_queue "
            "is bound",
            "M50: a target that owns an allocator must be judged by CV14"))
    if alloc.get("installed") and not ledger:
        out.append(_sig(
            "allocator_empty_ledger", BLOCKER, "allocator.ledger",
            "hook installed but no allocation was recorded",
            "M50: exercise the real pool at n in (-1, 0, 1)"))
    verts = {r.get("n_requested") for r in ledger}
    for v in (-1, 0, 1):
        if alloc.get("installed") and ledger and v not in verts:
            out.append(_sig(
                "allocator_missing_vertex", BLOCKER, "allocator.ledger",
                f"n={v} never recorded (seen: {sorted(x for x in verts if x is not None)})",
                "M50: numeric-domain vertices must appear in the CV14 ledger"))
            break
    for r in ledger:
        cb, ca = r.get("counter_before"), r.get("counter_after")
        lb, la = r.get("list_len_before"), r.get("list_len_after")
        if ca is not None and la is not None and ca != la:
            out.append(_sig(
                "allocator_counter_drift", BLOCKER, "allocator.ledger",
                f"n={r.get('n_requested')}: counter {cb}->{ca} but free list "
                f"{lb}->{la}",
                "CV14: counter delta must equal returned count and both must "
                "match the traversed list"))

    # 6. state owners -----------------------------------------------------
    missing = [role for role, rec in owners.items()
               if isinstance(rec, dict) and not rec.get("bound")
               and not rec.get("na_reason")]
    if missing:
        out.append(_sig(
            "owners_missing", BLOCKER, "state_owners",
            f"unbound owners without a counted NA: {missing}",
            "M48: bind the owner and name its internal law, or NA with "
            "trigger_count=0"))

    # 7. latent ledger ----------------------------------------------------
    latent = gate.get("latent") or {}
    if not latent.get("records") and not latent.get("none_reason"):
        out.append(_sig(
            "latent_axis_silent", WEAK, "latent",
            "neither records nor a reasoned declare_none()",
            "LATENT: state what you confirmed but could not reach, or why "
            "nothing qualifies"))

    # 8. coverage ratio ---------------------------------------------------
    total = cov.get("total") or 0
    if total and (cov.get("exec", 0) / total) < 0.5:
        out.append(_sig(
            "low_exec_ratio", WEAK, "phases.coverage",
            f"exec={cov.get('exec')} of total={total}",
            "probe: the phase set may be over-declared or under-executed"))

    # 9. v8.4 between-run obligations -------------------------------------
    # Scenario breadth: every registered scenario answered, and no axis
    # driven by a single case.
    scen = gate.get("scenarios")
    if not isinstance(scen, dict):
        out.append(_sig(
            "scenario_axis_silent", BLOCKER, "scenarios",
            "gate carries no scenario ledger",
            "M54: ScenarioLedger.load_required(profile=...) and record/na "
            "every scenario; a missing ledger is 'did not answer', not "
            "'no scenarios exist'"))
    else:
        rows = scen.get("rows") or []
        uncovered = scen.get("uncovered") or []
        if not rows and not str(scen.get("none_reason") or "").strip():
            out.append(_sig(
                "scenario_axis_silent", BLOCKER, "scenarios",
                "neither rows nor a reasoned declare_none()",
                "M54: execute or NA every registered scenario"))
        if uncovered:
            out.append(_sig(
                "scenario_uncovered", BLOCKER, "scenarios.uncovered",
                f"{len(uncovered)} registered scenario(s) unanswered: "
                f"{uncovered[:8]}",
                "M54: a scenario neither run nor excused is how R2/R5 "
                "disappeared between rounds"))
        single = [r.get("id") for r in rows
                  if r.get("status") == "EXEC"
                  and len(r.get("cases") or []) <= 1]
        if single:
            out.append(_sig(
                "scenario_single_case", WEAK, "scenarios.rows",
                f"{len(single)} scenario(s) answered by a single case: "
                f"{single[:8]}",
                "probe: one case per boundary vertex, or record the second "
                "case that rules out the single-case artefact"))
        if rows and all(r.get("status") == "NA" for r in rows):
            out.append(_sig(
                "scenario_all_na", WEAK, "scenarios.rows",
                "every registered scenario was excused",
                "probe: an all-NA scenario axis is indistinguishable from a "
                "round that did not run"))

    # Threshold vertices: both sides of every registered cap.
    thr = gate.get("thresholds")
    if not isinstance(thr, dict):
        out.append(_sig(
            "threshold_axis_silent", BLOCKER, "thresholds",
            "gate carries no threshold ledger",
            "M55: ThresholdLedger.load_required() and record/na both sides "
            "of every cap"))
    else:
        trows = thr.get("rows") or []
        if not trows and not str(thr.get("none_reason") or "").strip():
            out.append(_sig(
                "threshold_axis_silent", BLOCKER, "thresholds",
                "neither sides nor a reasoned declare_none()",
                "M55: examine every cap at the boundary and one step off"))
        missing_sides = thr.get("missing_sides") or []
        if missing_sides:
            out.append(_sig(
                "threshold_side_missing", BLOCKER, "thresholds.missing_sides",
                f"{len(missing_sides)} side(s) unanswered: {missing_sides[:8]}",
                "M55: a one-sided cap cannot see a boundary defect"))
        if trows and all(r.get("status") == "NA" for r in trows):
            out.append(_sig(
                "threshold_all_na", WEAK, "thresholds.rows",
                "every threshold side was excused",
                "probe: a cap that was never reached is not evidence that "
                "the cap is correct"))
        unobserved = [f"{r.get('id')}@{r.get('side')}" for r in trows
                      if r.get("status") == "EXEC"
                      and not str(r.get("observed") or "").strip()]
        if unobserved:
            out.append(_sig(
                "threshold_unobserved", BLOCKER, "thresholds.rows",
                f"EXEC sides without an observed value: {unobserved[:8]}",
                "M55: the observed number is the proof the vertex landed"))

    # Claims: FIXED/REFUTED needs evidence + control + re-run.
    claims = gate.get("claims")
    if not isinstance(claims, dict):
        out.append(_sig(
            "claim_axis_silent", BLOCKER, "claims",
            "gate carries no claim ledger",
            "M56: record every fixed/refuted/open claim, or "
            "declare_none(reason=...)"))
    else:
        crows = claims.get("rows") or []
        if not crows and not str(claims.get("none_reason") or "").strip():
            out.append(_sig(
                "claim_axis_silent", BLOCKER, "claims",
                "neither claims nor a reasoned declare_none()",
                "M56: silence about prior claims is how 'fixed' decayed "
                "into 'not re-tested'"))
        unverified = [r.get("id") for r in crows
                      if r.get("kind") in ("FIXED", "REFUTED")
                      and not all(str(r.get(k) or "").strip()
                                  for k in ("evidence", "control", "rerun"))]
        if unverified:
            out.append(_sig(
                "claim_unverified", BLOCKER, "claims.rows",
                f"{len(unverified)} fixed/refuted claim(s) lack "
                f"evidence+control+rerun: {unverified[:8]}",
                "M56: a claim is proven by the control group that goes red "
                "when the code is put back, plus the re-run that reproduced "
                "it -- not by reading the diff"))

    # 10. v8.5 artifact re-minability + second registry --------------------
    # gate.json is the only acceptance artifact, so any table the gate
    # validated but did not serialise is invisible downstream.  v8.4 shipped
    # 65 phase cells but omitted conservation/hops/geometry/ownership/seams/
    # aggregation -- they passed assert_complete() and then could not be
    # re-mined.
    required_tables = ("conservation", "hops", "sync_surfaces", "ownership",
                       "geometry", "lifetime", "seams", "aggregation",
                       "risks")
    missing_tables = [k for k in required_tables if k not in gate]
    if missing_tables:
        out.append(_sig(
            "table_unserialized", BLOCKER, "gate",
            f"gate.json omits table(s) this protocol validates: "
            f"{missing_tables}",
            "v8.5: every table assert_complete() checks must also appear in "
            "to_json(); otherwise the artifact cannot be re-mined"))

    # Second registry: the risk list the round does not get to edit.  v8.4
    # made the registered scenarios mandatory, and its rerun then showed that
    # F1/F2/F4 -- confirmed by v8.1 -- were absent from the manifest and so
    # never asked.  A gate that only enforces the list it is handed rewards
    # shrinking the list.
    risks = gate.get("risks")
    if not isinstance(risks, dict):
        out.append(_sig(
            "risk_axis_silent", BLOCKER, "risks",
            "gate carries no risk ledger",
            "M57: RiskLedger.load_required() and record/na every known risk; "
            "a missing ledger is 'did not answer', not 'no risks exist'"))
    else:
        rrows = risks.get("rows") or []
        unanswered = risks.get("unanswered") or []
        if not rrows and not str(risks.get("none_reason") or "").strip():
            out.append(_sig(
                "risk_axis_silent", BLOCKER, "risks",
                "neither rows nor a reasoned declare_none()",
                "M57: answer every risk in risk_registry.tsv as "
                "EXEC/CONFIRMED/REFUTED/NA(reason)"))
        if unanswered:
            out.append(_sig(
                "risk_unanswered", BLOCKER, "risks.unanswered",
                f"{len(unanswered)} registered risk(s) unanswered: "
                f"{unanswered[:8]}",
                "M57: v8.4 missed F1/F2/F4 because the scenario registry did "
                "not list them; the framework registry is the backstop"))
        if rrows and all(r.get("verdict") == "NA" for r in rrows):
            out.append(_sig(
                "risk_all_na", WEAK, "risks.rows",
                "every registered risk was excused",
                "probe: an all-NA risk axis is indistinguishable from a round "
                "that did not look"))

    return out


def mine_file(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        gate = json.load(fh)
    sigs = mine(gate)
    order = {BLOCKER: 0, WEAK: 1, INFO: 2}
    sigs.sort(key=lambda s: order.get(s["severity"], 9))
    return {"artifact": path, "protocol": gate.get("protocol"),
            "signals": sigs,
            "counts": {sev: sum(1 for s in sigs if s["severity"] == sev)
                       for sev in (BLOCKER, WEAK, INFO)}}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(
        description="Mine a gate.json for weaknesses (M53)")
    ap.add_argument("artifact", help="path to gate.json")
    ap.add_argument("--json", action="store_true", help="emit JSON")
    args = ap.parse_args(argv)
    res = mine_file(args.artifact)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(f"{res['artifact']}  protocol={res['protocol']}  "
              f"{res['counts']}")
        for s in res["signals"]:
            print(f"  [{s['severity']:7s}] {s['id']:26s} {s['where']}: "
                  f"{s['detail']}")
            print(f"            -> {s['suggested']}")
    # v8.3: no severity is advisory.  Every signal is a mandatory answer, so
    # any signal fails the round.
    return 1 if res["signals"] else 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["mine", "mine_file", "main", "BLOCKER", "WEAK", "INFO"]
