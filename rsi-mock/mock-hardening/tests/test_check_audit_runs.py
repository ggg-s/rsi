"""Tests for scripts/check_audit_runs.py (v8.5 mandatory acceptance chain)."""

import importlib.util
import json
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_audit_runs.py"
_spec = importlib.util.spec_from_file_location("check_audit_runs", _SCRIPT)
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)


def _write_decl(run: Path, **over):
    fields = {"protocol": "v7.2", "frozen": "2026-11-19",
              "reason": "frozen legacy artifact",
              "superseded-by": "re-run required under v8.5"}
    fields.update(over)
    body = "\n".join(f"- {k}: {v}" for k, v in fields.items())
    (run / "NO_GATE_REASON.md").write_text(body, encoding="utf-8")


def _clean_gate():
    return {
        "protocol": "v8.5", "_finalized": True,
        # v8.5: every table the gate validates must be in the artifact.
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
        "phases": {"coverage": {"total": 1, "exec": 1, "na": 0,
                                "unexplained": 0},
                   "required_entries": {"allocate": ["get_new_blocks"]},
                   "cells": [{"phase": "allocate", "vertex": -1,
                              "status": "EXEC", "case": "neg",
                              "witness": "(-1, 0, True)",
                              "entry": "get_new_blocks",
                              "vertex_invariant": False}]},
        "allocator": {"installed": True, "ledger": [
            {"n_requested": -1, "counter_before": 4, "counter_after": 4,
             "list_len_before": 4, "list_len_after": 4},
            {"n_requested": 0}, {"n_requested": 1}]},
        "state_owners": {"block_pool": {"bound": True,
                                        "laws": ["free==len(queue)"]}},
        "latent": {"records": [], "none_reason": "nothing unreachable"},
        "scenarios": {"rows": [{"id": "s1", "status": "EXEC",
                                "cases": ["c1", "c2"],
                                "evidence": "req=32"}],
                      "uncovered": [], "none_reason": ""},
        "thresholds": {"rows": [{"id": "t1", "side": "at", "status": "EXEC",
                                 "observed": "4", "evidence": "c1"},
                                {"id": "t1", "side": "below", "status": "EXEC",
                                 "observed": "3", "evidence": "c2"}],
                       "missing_sides": [], "none_reason": ""},
        "claims": {"rows": [{"id": "c1", "kind": "OPEN",
                             "evidence": "awaiting rerun"}],
                   "none_reason": ""},
    }


def test_unaccounted_run_fails(tmp_path):
    (tmp_path / "empty_run").mkdir()
    problems = check.check_run(tmp_path / "empty_run")
    assert any("no gate.json and no NO_GATE_REASON.md" in p for p in problems)


def test_declaration_must_fill_every_key(tmp_path):
    run = tmp_path / "legacy"
    run.mkdir()
    _write_decl(run, reason="")
    problems = check.check_run(run)
    assert any("'reason' missing or empty" in p for p in problems)


def test_declaration_cannot_claim_v85_without_a_gate(tmp_path):
    run = tmp_path / "liar"
    run.mkdir()
    _write_decl(run, protocol="v8.5")
    problems = check.check_run(run)
    assert any("declares protocol 'v8.5' but ships no gate.json" in p
               for p in problems)


def test_legacy_declaration_passes(tmp_path):
    run = tmp_path / "legacy"
    run.mkdir()
    _write_decl(run)
    assert check.check_run(run) == []


def test_clean_v85_gate_passes(tmp_path):
    run = tmp_path / "fresh"
    run.mkdir()
    (run / "gate.json").write_text(json.dumps(_clean_gate()), encoding="utf-8")
    assert check.check_run(run) == []


def test_v82_gate_is_rejected_even_if_mine_clean(tmp_path):
    run = tmp_path / "old"
    run.mkdir()
    gate = _clean_gate()
    gate["protocol"] = "v8.2"
    (run / "gate.json").write_text(json.dumps(gate), encoding="utf-8")
    problems = check.check_run(run)
    assert any("predates v8.5" in p for p in problems)


def test_weak_signal_fails_the_run(tmp_path):
    run = tmp_path / "weak"
    run.mkdir()
    gate = _clean_gate()
    gate["latent"] = {}
    (run / "gate.json").write_text(json.dumps(gate), encoding="utf-8")
    problems = check.check_run(run)
    assert any("[WEAK] latent_axis_silent" in p for p in problems)


def test_committed_runs_are_accounted_for():
    assert check.main() == 0
