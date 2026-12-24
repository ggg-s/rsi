"""Regression tests for multiple issues, evidence-based completion and resume."""

import sys
from pathlib import Path
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import tempfile
import unittest
from pathlib import Path

from rsi_analysis.inputs.community import Community
from rsi_analysis.core.convergence import ModelServiceError, WorkRotation, decode_action
from rsi_analysis.core.lifecycle import LIFECYCLE_PHASES
from rsi_analysis.cli.main import analyze
from rsi_analysis.inputs.repository import open_repository


class ConvergenceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "source"
        self.source.mkdir()
        (self.source / "engine.py").write_text(
            "def process(request):\n"
            "    if request.cancelled:\n"
            "        return reject(request.key)\n"
            "    submit(request.key)\n",
            encoding="utf-8",
        )
        self.community = Community(enabled=False)
        self.citation = {"read_id": "target:R1", "start": 2, "end": 4}

    def run_agent(self, replies, limit=None, **kwargs):
        prompts = []

        class Replay:
            def respond(self, messages):
                prompts.append(json.loads(messages[-1]["content"]))
                reply = next(replies)
                return reply if isinstance(reply, str) else json.dumps(reply)

        with open_repository(self.source, kind="directory") as repo:
            report = analyze(repo, Replay(), limit, community=self.community, **kwargs)
        return report, prompts

    def issue(self, key, phase, status):
        issue = dict(id=key, phase=phase, status=status, question=f"What happens in {phase}?",
                     resource="request.key", configuration="default",
                     observation="Read actual submit and cancel", evidence=[self.citation])
        if status == "open":
            issue.update(next_read="Read downstream callback for this request")
        if status == "refuted":
            issue.update(decision="The cancelled branch returns before submission",
                         anchor="return reject(request.key)")
        return issue

    def coverage(self, phase):
        return {"phase": phase, "status": "checked", "boundaries": ["fixture route"],
                "observation": "Read normal and cancelled fixture paths", "evidence": [self.citation]}

    read = {"calls": [{"tool": "read_file", "args": {"path": "engine.py", "start": 1, "end": 4}}]}
    discovery = {"hypothesis": "Can request.key be submitted after cancellation?",
                 "trigger": "request.cancelled", "evidence": "target:R1:2-4", "impact": "stale submission"}

    def test_compact_discovery_preserves_scope_across_resume(self):
        checkpoint = self.root / "discovery.json"
        first, _ = self.run_agent(iter([self.read, self.discovery]), 2, checkpoint=checkpoint)
        row, = first["issues"]
        self.assertEqual((row["phase"], row["status"]), ("ingress", "open"))
        self.assertEqual(first["analysis_stats"]["controller_errors"], 0)
        self.assertEqual(first["findings"], [])
        self.assertTrue(row["resource_pending"])
        self.assertEqual(row["evidence"][0]["start"], 2)
        verdict = {"id": row["id"], "status": "refuted", "observation": "Cancelled branch returns",
                   "decision": "Returns before submit", "anchor": "return reject(request.key)",
                   "resource": "request.key", "evidence": self.citation}
        result, _ = self.run_agent(iter([{"issues": verdict}]), 1, checkpoint=checkpoint, resume=True)
        decided, = result["issues"]
        self.assertEqual(decided["status"], "refuted")
        self.assertEqual(decided["initial_question"], self.discovery["hypothesis"])
        self.assertEqual(decided["initial_configuration"], self.discovery["trigger"])
        self.assertEqual(decided["initial_resource"], "request.key")

    def test_discovery_requires_a_closed_chain_and_preserves_the_trigger(self):
        discovery = dict(self.discovery, id="D1")
        edge = {"identity": "request.key", "observation": "Tracked submit",
                "evidence": self.citation, "anchor": "submit(request.key)"}
        verdict = {"id": "D1", "status": "supported", "observation": "Tracked submit",
                   "decision": "The submit consumes this key", "evidence": self.citation,
                   "call_chain": {"resource": "request.key", "edges": {
                       name: edge for name in ("activation", "producer", "handoff", "consumer", "guard")}}}
        missing = {**verdict, "call_chain": {"resource": "request.key", "edges": {}}}
        drift = {**verdict, "configuration": "different trigger"}
        report, _ = self.run_agent(iter([self.read, discovery, {"issues": missing},
                                         {"issues": drift}, {"issues": verdict}]), 5)
        self.assertEqual(len(report["recovery_log"]), 2)
        self.assertIn("original scope", report["recovery_log"][1]["error"])
        finding, = report["findings"]
        self.assertEqual(finding["call_chain"]["configuration"], discovery["trigger"])
        self.assertEqual(finding["initial_resource"], "request.key")
        self.assertFalse(report["pending_corrections"])

    def test_bad_calls_preserve_issues_without_running_tools_or_finishing(self):
        result, _ = self.run_agent(iter([self.read, {"issues": self.discovery,
                                   "calls": "read the source", "finish": {}}, self.discovery]), 3)
        self.assertEqual(len(result["issues"]), 1)
        self.assertEqual(result["issues"][0]["status"], "open")
        self.assertFalse(result["pending_corrections"])
        self.assertEqual(result["analysis_stats"]["controller_errors"], 1)
        self.assertEqual(result["work_history"][1]["calls"], [])
        self.assertNotIn("final_coverage_review", result)

    def test_bad_siblings_do_not_erase_a_discovery_or_gain_support(self):
        bad = {**self.discovery, "evidence": "target:R1:1-5"}
        fake = {**self.discovery, "status": "supported", "decision": "trust me"}
        report, _ = self.run_agent(iter([self.read, {"issues": [bad, self.discovery, fake]}]), 2)
        self.assertEqual([r["status"] for r in report["issues"]], ["open"])
        self.assertEqual(report["findings"], [])
        self.assertEqual([e["record"] for e in report["recovery_log"]], [bad, fake])
        self.assertEqual(len({e["id"] for e in report["pending_corrections"]}), 2)

    def test_natural_convergence_restores_finished_checkpoint_without_new_calls(self):
        checkpoint = self.root / "finished.json"
        finish = {"coverage_review": [{"phase": ph, "observation": "Reviewed"} for ph in LIFECYCLE_PHASES]}
        checked = [self.coverage(ph) for ph in LIFECYCLE_PHASES]
        initial, _ = self.run_agent(iter([self.read, {"coverage": checked, "finish": finish}]),
                                    checkpoint=checkpoint)
        self.assertEqual(initial["run_limits"]["seconds"], None)
        self.assertEqual(initial["run_limits"]["model_calls"], None)
        result, prompts = self.run_agent(iter([]), checkpoint=checkpoint, resume=True)
        self.assertEqual(result["investigation_status"], "converged")
        self.assertEqual(result["model_rounds"], initial["model_rounds"])
        self.assertEqual(prompts, [])

    def test_alternating_old_citations_is_not_progress(self):
        rows = []
        for index in range(30):
            evidence = dict(self.citation, start=2 + index % 2)
            rows.append({"coverage": [dict(self.coverage("ingress"), evidence=[evidence])]})
        result, prompts = self.run_agent(iter([self.read, *rows]))
        self.assertEqual(result["interruption_reason"], "no_new_state_or_tool_requests")
        self.assertLess(len(prompts), len(rows))
        self.assertEqual(result["analysis_stats"]["controller_errors"], 0)

    def test_repeated_empty_search_stops_even_without_a_turn_limit(self):
        replies = iter([{"calls": [{"tool": "search_code", "args": {"query": "missing_symbol"}}]}] * 40)
        result, prompts = self.run_agent(replies)
        self.assertEqual(result["interruption_reason"], "no_new_state_or_tool_requests")
        self.assertLess(len(prompts), 40)

    def test_noise_cannot_hold_a_complete_ledger_in_a_repair_loop(self):
        checked = [self.coverage(phase) for phase in LIFECYCLE_PHASES]
        finish = {"coverage_review": [{"phase": ph, "observation": "Reviewed"} for ph in LIFECYCLE_PHASES]}
        report, _ = self.run_agent(iter([self.read, {
            "issues": [self.issue("I1", "ingress", "refuted"), {"question": "", "decision": "incomplete"}],
            "coverage": checked, "finish": finish}]), 2)
        self.assertEqual(report["investigation_status"], "converged")
        self.assertEqual(report["review_status"], "partial")
        self.assertEqual(report["issue_summary"]["refuted"], 1)
        self.assertEqual(report["pending_corrections"][0]["record"]["question"], "")

    def test_pr_shard_can_follow_a_foreign_issue_but_cannot_claim_coverage(self):
        from rsi_analysis.core.convergence import investigate
        from rsi_analysis.inputs.repository import Sources
        phase = "decode"
        issue = self.issue("I1", phase, "refuted")
        class Model:
            def respond(self, messages):
                return json.dumps({"issues": [issue], "coverage": [self_coverage]})
        self_coverage = self.coverage(phase)
        with open_repository(self.source, kind="directory") as repo:
            repo.read_file("engine.py", 1, 4)
            report = investigate(Sources(repo), Model(), "", {
                "scenario": None, "investigation_mode": "pr_diff", "active_phases": ["ingress"],
                "shard_scope": {"shard_id": "A", "phase_owners": {"ingress": "A", phase: "B"}}},
                lambda call: {}, call_limit=1)
        self.assertEqual([i["phase"] for i in report["issues"]], [phase])
        self.assertEqual(report["coverage"], [{"phase": "ingress", "status": "unexamined"}])
        self.assertEqual([c["kind"] for c in report["pending_corrections"]], ["coverage"])

    def test_broken_envelope_survives_retry_and_prevents_approval_until_recovered(self):
        checkpoint = self.root / "broken.json"
        broken = '{"issues":[{"hypothesis":"cancellation drops pending work","trigger":"cancel"'
        checked = [self.coverage(phase) for phase in LIFECYCLE_PHASES]
        finish = {"coverage_review": [{"phase": ph, "observation": "Reviewed"} for ph in LIFECYCLE_PHASES]}
        first, _ = self.run_agent(iter([self.read, broken, {"coverage": checked}]), 3, checkpoint=checkpoint)
        correction, = first["pending_corrections"]
        self.assertEqual(correction["record"], broken)
        other = self.issue("other", "ingress", "refuted")
        second, _ = self.run_agent(iter([{"issues": other, "finish": finish}]), 1,
                                   checkpoint=checkpoint, resume=True)
        self.assertEqual(second["review_status"], "partial")
        self.assertEqual(second["pending_corrections"][0]["record"], broken)
        fixed = dict(other, id=correction["id"], question="cancellation drops pending work", configuration="cancel")
        last, _ = self.run_agent(iter([{"issues": fixed, "finish": finish}]), 1,
                                 checkpoint=checkpoint, resume=True)
        self.assertFalse(last["pending_corrections"])
        self.assertEqual(last["review_status"], "complete")
        self.assertEqual(last["recovery_log"][0]["record"], broken)

    def test_unresolved_countercheck_cannot_be_inherited_or_used_to_decide(self):
        check = {"outcome": "unresolved", "reason": "Need a guard", "evidence": self.citation}
        opened = dict(self.issue("I1", "ingress", "open"), countercheck=check)
        for status, explicit in (("refuted", False), ("refuted", True), ("supported", True)):
            with self.subTest(status=status, explicit=explicit):
                decision = self.issue("I1", "ingress", status)
                if explicit:
                    decision["countercheck"] = check
                result, _ = self.run_agent(iter([self.read, {"issues": opened}, {"issues": decision}]), 3)
                self.assertEqual(result["issues"][0]["status"], "open")
                self.assertIn("countercheck unresolved", result["pending_corrections"][0]["error"])
                self.assertEqual(result["issue_summary"]["decided"], 0)

    def test_finish_waits_for_each_issue_and_the_coverage_review(self):
        open_issue = self.issue("I2", "response_cleanup", "open")
        checked = [{"phase": phase, "status": "checked", "boundaries": ["fixture route"],
                    "observation": "Read normal and cancelled paths", "evidence": [self.citation]}
                   for phase in LIFECYCLE_PHASES]
        finish = {"coverage_review": [{"phase": phase, "observation": "Rechecked fixture"}
                                      for phase in LIFECYCLE_PHASES]}
        report, prompts = self.run_agent(iter([
            {"calls": [{"tool": "read_file", "args": {"path": "engine.py", "start": 1, "end": 4}}]},
            {"updates": {"issues": [self.issue("I1", "ingress", "refuted"), open_issue], "coverage": checked},
             "finish": finish},
            {"updates": {"issues": [{**open_issue, "status": "blocked", "next_read": None, "blocker": {
                "kind": "missing_source", "missing": "Callback implementation",
                "why_unavailable": "Callback is implemented in an external package",
                "attempted": "Traced submission to external callback registration",
                "next_action": "Supply the deployed callback package",
             }}]}, "finish": finish},
        ]))
        self.assertIn("I2", prompts[-1]["feedback"]["error"])
        self.assertEqual(report["investigation_status"], "converged")
        self.assertEqual(report["review_status"], "partial")
        self.assertEqual(report["issue_summary"], {"discovered": 2, "decided": 1, "open": 0,
                                                  "supported": 0, "refuted": 1, "blocked": 1})

    def test_interruption_reopens_pinned_evidence_and_preserves_open_work(self):
        checkpoint = self.root / "checkpoint.json"
        report, _ = self.run_agent(iter([
            {"calls": [{"tool": "read_file", "args": {"path": "engine.py", "start": 1, "end": 4}}]},
            {"updates": {"issues": [self.issue("I1", "ingress", "open")]}},
        ]), 2, checkpoint=checkpoint)
        self.assertEqual(report["investigation_status"], "interrupted")
        self.assertEqual(report["interruption_reason"], "model_call_limit")
        self.assertEqual(report["issue_summary"]["open"], 1)

        resumed, prompts = self.run_agent(iter([
            {"updates": {"issues": [self.issue("I1", "ingress", "refuted")]}},
        ]), 1, checkpoint=checkpoint, resume=True)
        self.assertTrue(prompts[0]["feedback"]["resumed"])
        self.assertEqual(prompts[0]["issues"][0]["evidence"][0]["read_id"], "target:R1")
        self.assertEqual(resumed["issue_summary"]["refuted"], 1)
        self.assertEqual(resumed["model_rounds"], 3)
        with (self.source / "engine.py").open("a", encoding="utf-8") as file:
            file.write("# Changed after checkpoint\n")
        with self.assertRaisesRegex(ValueError, "same source commits"):
            self.run_agent(iter([]), 1, checkpoint=checkpoint, resume=True)

    def test_rotation_serves_all_phases_and_open_issues_and_resumes_its_position(self):
        rotation = WorkRotation()
        issues = {key: {"status": "open"} for key in ("I1", "I2", "I3")}
        coverage = {}
        selected = [rotation.choose(issues, coverage) for _ in range(12)]
        self.assertEqual({row["id"] for row in selected if row["kind"] == "phase"}, set(LIFECYCLE_PHASES))
        self.assertEqual({row["id"] for row in selected if row["kind"] == "issue"}, set(issues))
        self.assertTrue(all(a["kind"] != b["kind"] for a, b in zip(selected, selected[1:])))
        restored = WorkRotation(rotation.snapshot())
        self.assertEqual(restored.choose(issues, coverage), rotation.choose(issues, coverage))
        issues["I1"]["status"] = "refuted"
        coverage["ingress"] = {"status": "checked"}
        following = [restored.choose(issues, coverage) for _ in range(12)]
        self.assertNotIn("I1", [row["id"] for row in following])
        self.assertNotIn("ingress", [row["id"] for row in following])

    def test_backlog_gets_proportional_service_without_starving_phases_on_resume(self):
        rotation = WorkRotation(phases=["ingress", "scheduling"])
        self.assertEqual(rotation.choose({}, {})["id"], "ingress")
        issues = {f"I{i}": {"status": "open"} for i in range(9)}
        issues["delegated"] = {"status": "open", "handoff_phase": "prefill"}
        self.assertEqual(rotation.choose(issues, {})["id"], "I0")
        rotation = WorkRotation(rotation.snapshot())
        issues["fresh1"] = {"status": "open"}
        self.assertEqual(rotation.choose(issues, {})["id"], "scheduling")
        self.assertEqual(rotation.choose(issues, {})["id"], "I1")
        self.assertEqual(rotation.choose(issues, {})["id"], "ingress")
        self.assertEqual(rotation.choose(issues, {})["id"], "I2")

    def test_closing_siblings_early_returns_to_phase_without_repeating_the_survivor(self):
        rotation = WorkRotation(phases=["ingress"])
        issues = {k: {"status": "open"} for k in ("A", "B", "C")}
        self.assertEqual(rotation.choose(issues, {})["kind"], "phase")
        self.assertEqual(rotation.choose(issues, {})["id"], "A")
        issues["B"]["status"] = "refuted"
        issues["C"]["status"] = "blocked"
        issues["D"] = {"status": "open"}
        self.assertEqual(rotation.choose(issues, {})["kind"], "phase")
        coverage = {"ingress": {"status": "checked"}}
        self.assertEqual(rotation.choose(issues, coverage)["id"], "A")
        self.assertEqual(rotation.choose(issues, coverage)["id"], "D")

    def test_resume_reuses_only_regenerated_pinned_reads(self):
        checkpoint = self.root / "reuse.json"
        self.run_agent(iter([self.read]), 1, checkpoint=checkpoint)
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        saved["observations"]["phase:ingress"][0][0]["result"]["lines"] = ["forged"]
        checkpoint.write_text(json.dumps(saved), encoding="utf-8")
        result, prompts = self.run_agent(iter([{"coverage": [self.coverage("ingress")]}, self.read,
                                               {"coverage": [self.coverage("scheduling")]}]),
                                         3, checkpoint=checkpoint, resume=True)
        self.assertEqual(result["work_history"][-2]["cache_hits"], 1)
        self.assertEqual(result["work_history"][-2]["new_windows"], 0)
        self.assertIn("return reject(request.key)", json.dumps(prompts[-1]["work_reads"]))
        self.assertNotIn("forged", json.dumps(prompts))

    def test_duplicate_discovery_keeps_owner_and_distinct_triggers_and_sites(self):
        original = dict(self.discovery, id="I1")
        again = dict(original, id="I2", hypothesis=original["hypothesis"].rstrip("?") + "？")
        other = dict(again, id="I3", trigger="request.closed")
        site = dict(again, id="I4", evidence="target:R1:1-2")
        other_impact = dict(again, id="I5", impact="lost cleanup")
        result, prompts = self.run_agent(iter([self.read, {"issues": [original, again, other, site, other_impact]},
                                              {"issues": [again]}]), 3)
        self.assertEqual([i["id"] for i in result["issues"]], ["I1", "I3", "I4", "I5"])
        self.assertEqual(result["work_history"][-1]["duplicate_issues"], [{"submitted": "I2", "reuse": "I1"}])
        self.assertEqual(prompts[2]["resolution_check"]["open_count"], 4)
        self.assertCountEqual(prompts[2]["resolution_check"]["overlapping_issues"], ["I3", "I4", "I5"])
        self.assertEqual(result["analysis_stats"]["controller_errors"], 0)

    def test_new_ids_on_recycled_evidence_cannot_sustain_a_loop(self):
        cases = [dict(self.discovery, id=f"I{i}", hypothesis=f"New wording {i}") for i in range(40)]
        result, prompts = self.run_agent(iter([self.read, *cases]))
        self.assertEqual(result["interruption_reason"], "no_new_state_or_tool_requests")
        self.assertLess(len(prompts), len(cases))
        self.assertEqual(result["issue_summary"]["open"], len(prompts) - 1)
        self.assertEqual(result["review_status"], "partial")
        self.assertFalse(result["findings"])

    def test_equivalent_read_reuses_window_without_recursive_assessment(self):
        alias = {"calls": [{"tool": "read_file", "args": {"path": "engine.py", "repo": "target",
                                                          "start": "1", "end": "4"}}]}
        checked = [self.coverage(ph) for ph in LIFECYCLE_PHASES]
        replies = [self.read, {"issues": [dict(self.discovery, id="I1")], "coverage": checked},
                   alias, {"issues": [self.issue("I1", "ingress", "open") | {
                       "question": self.discovery["hypothesis"], "configuration": self.discovery["trigger"],
                       "countercheck": {"outcome": "unresolved", "reason": "Missing runtime condition",
                                        "evidence": [self.citation]}}]}, alias, alias]
        result, prompts = self.run_agent(iter(replies), len(replies))
        self.assertEqual(result["analysis_stats"]["controller_errors"], 0)
        self.assertEqual(result["analysis_stats"]["current_run_assessment_calls"], 2)
        self.assertEqual(sum(w["new_windows"] for w in result["work_history"]), 1)
        self.assertEqual(sum(w.get("cache_hits", 0) for w in result["work_history"]), 3)
        self.assertEqual(prompts[-1]["recent_inspections"][0]["reads"], ["target:R1"])
        self.assertTrue(prompts[-1]["resolution_check"]["no_new_evidence"])
        self.assertEqual(len(prompts[-1]["work_observations"]), 1)

    def test_cache_keys_distinguish_repository_query_and_diff_page(self):
        from rsi_analysis.core.investigation_progress import failed_inspection, inspection_key

        def key(name, **args):
            return inspection_key({"tool": name, "args": args})

        self.assertEqual(key("read_change", path="x"), key("read_change", path="x", offset=0))
        self.assertNotEqual(key("read_change", path="x"), key("read_change", path="x", offset=10))
        self.assertEqual(key("search_code", query="X"), key("search_code", query="X", repo="target", prefix=""))
        self.assertNotEqual(key("search_code", query="X"), key("search_code", query="x"))
        self.assertNotEqual(key("search_code", query="X"), key("search_code", query="X", repo="baseline"))
        self.assertTrue(failed_inspection({"repo": "both", "result": {
            "target": {"result": {}}, "upstream": {"tool_error": "temporary failure"}}}))
        self.assertIsNone(key("external_request", query="X"))

    def test_stalled_issue_survives_resume_and_requires_an_explicit_runtime_blocker(self):
        checkpoint = self.root / "runtime.json"
        checked = [self.coverage(ph) for ph in LIFECYCLE_PHASES]
        original = self.issue("I1", "ingress", "open")
        first, _ = self.run_agent(iter([self.read, {"issues": [original], "coverage": checked},
                                        {"issues": [original]}]), 3, checkpoint=checkpoint)
        self.assertEqual(first["issue_summary"]["open"], 1)
        finish = {"coverage_review": [{"phase": p, "observation": "Reviewed"} for p in LIFECYCLE_PHASES]}
        blocked = dict(original, status="blocked", next_read=None, blocker={
            "kind": "runtime_evidence", "missing": "Event ordering",
            "why_unavailable": "Scheduling depends on driver", "attempted": "Checked call order",
            "next_action": "Inject cancellation during submission and capture the event sequence"})
        result, prompts = self.run_agent(iter([{"issues": [blocked], "finish": finish}]),
                                         checkpoint=checkpoint, resume=True)
        self.assertTrue(prompts[0]["resolution_check"]["no_new_evidence"])
        self.assertEqual(result["investigation_status"], "converged")
        self.assertEqual(result["issue_summary"]["blocked"], 1)
        self.assertEqual(result["review_status"], "partial")
        self.assertFalse(result["findings"])

    def test_novel_evidence_can_continue_until_the_model_finishes(self):
        (self.source / "trace.py").write_text("".join(f"edge_{i}()\n" for i in range(48)), encoding="utf-8")
        other_phases = [self.coverage(p) for p in LIFECYCLE_PHASES if p != "ingress"]
        active = dict(self.coverage("ingress"), status="open", next_read="Follow the edge")
        replies = [self.read, {"coverage": [*other_phases, active]}]
        for i in range(1, 41):
            replies.append({"calls": [{"tool": "read_file", "args": {"path": "trace.py", "start": i, "end": i}}],
                            "coverage": [dict(self.coverage("ingress"), status="open", next_read="Follow the edge",
                                              evidence=[{"read_id": f"target:R{i}", "start": i-1, "end": i-1}]
                                              if i > 1 else [self.citation])]})
        replies.append({"coverage": [self.coverage(p) for p in LIFECYCLE_PHASES],
                        "finish": {"coverage_review": [{"phase": p, "observation": "Checked"}
                                                       for p in LIFECYCLE_PHASES]}})
        result, prompts = self.run_agent(iter(replies))
        self.assertEqual(len(prompts), len(replies))
        self.assertEqual(result["investigation_status"], "converged")
        self.assertEqual(result["analysis_stats"]["controller_errors"], 0)

    def test_concatenated_updates_and_calls_are_kept_together(self):
        action = decode_action(json.dumps({"updates": {"issues": [{"id": "I1"}]}}) +
                               json.dumps({"calls": [{"tool": "read_file", "args": {"path": "engine.py", "center": 2}}]}))
        self.assertEqual(action["updates"]["issues"], [{"id": "I1"}])
        self.assertEqual(len(action["calls"]), 1)
        with self.assertRaises(ValueError):
            decode_action('{"calls":[]} trailing prose')

    def test_each_new_phase_receives_its_own_dialogue_context(self):
        captured = []
        class Replay:
            def respond(self, messages):
                captured.append(messages)
                return json.dumps({"calls": [{"tool": "list_files", "args": {}}]})
        with open_repository(self.source, kind="directory") as repo:
            result = analyze(repo, Replay(), 6, community=self.community)
        self.assertEqual([json.loads(messages[-1]["content"])["work_item"]["id"]
                          for messages in captured], list(LIFECYCLE_PHASES))
        self.assertTrue(all(not any(message["role"] == "assistant" for message in messages)
                            for messages in captured))
        self.assertTrue(all("Current controller assignment" in messages[0]["content"] for messages in captured))
        self.assertEqual(len({messages[0]["content"] for messages in captured}), 1)
        self.assertEqual(result["investigation_status"], "interrupted")

    def test_shared_guard_and_initial_hypothesis_reach_another_work_item(self):
        guard = {"phase": "response_cleanup", "status": "checked", "boundaries": ["cancel"],
                 "observation": "Cancellation returns before submit", "evidence": [self.citation]}
        issue = self.issue("I1", "ingress", "open")
        report, prompts = self.run_agent(iter([
            {"calls": [{"tool": "read_file", "args": {"path": "engine.py", "start": 1, "end": 4}}]},
            {"updates": {"issues": [issue], "coverage": [guard, self.coverage("ingress")]}},
            {"updates": {"issues": [self.issue("I1", "ingress", "refuted")],
                         "coverage": [self.coverage("ingress")]}},
        ]), 3)
        payload = prompts[2]
        self.assertEqual(payload["work_item"]["id"], "I1")
        self.assertEqual(payload["resolution_check"]["initial_question"], issue["question"])
        self.assertIn("initial_question", payload["issues"][0])
        shared = payload["shared_evidence"][0]
        self.assertIn({"kind": "phase", "id": "response_cleanup"}, shared["used_by"])
        self.assertIn("        return reject(request.key)", "\n".join(shared["lines"]))
        self.assertEqual(payload["read_index"][0]["windows"][0],
                         {"read_id": "target:R1", "start": 1, "end": 4})
        self.assertEqual(report["issue_summary"]["refuted"], 1)

    def test_failed_refutation_is_corrected_in_place_and_does_not_leak(self):
        bad = {**self.issue("I1", "ingress", "refuted"),
               "evidence": [{**self.citation, "start": 1}], "anchor": "def process(request):"}
        report, prompts = self.run_agent(iter([
            {"calls": [{"tool": "read_file", "args": {"path": "engine.py", "start": 1, "end": 4}}]},
            {"updates": {"issues": [bad]}},
            {"updates": {"issues": [self.issue("I1", "ingress", "refuted")],
                         "coverage": [self.coverage("ingress")]}},
            {"calls": [{"tool": "list_files", "args": {}}]},
        ]), 4)
        correction = prompts[2]
        self.assertEqual(correction["work_item"]["id"], prompts[1]["work_item"]["id"])
        self.assertEqual(correction["work_item"]["mode"], "repair")
        rejected = correction["feedback"]["update_errors"][0]
        self.assertEqual(rejected["record"], bad)
        self.assertTrue(any(x["anchor"] == "return reject(request.key)"
                            for x in rejected["available_behavior_lines"]))
        self.assertNotIn("update_errors", prompts[3]["feedback"])
        self.assertEqual(prompts[3]["work_item"]["id"], "scheduling")
        self.assertEqual(report["issue_summary"]["refuted"], 1)

    def test_repair_retries_yield_without_erasing_pending_records_or_source(self):
        bad = {**self.issue("I1", "ingress", "open"), "status": "undecided"}
        checkpoint = self.root / "repair.json"
        report, prompts = self.run_agent(iter([
            {"calls": [{"tool": "read_file", "args": {"path": "engine.py", "start": 1, "end": 4}}],
             "updates": {"issues": [bad]}},
            {"calls": [{"tool": "list_files", "args": {}}]},
            {"calls": [{"tool": "list_files", "args": {}}]},
            {"calls": [{"tool": "list_files", "args": {}}]},
        ]), 4, checkpoint=checkpoint)
        self.assertEqual([x["work_item"]["id"] for x in prompts],
                         ["ingress", "ingress", "ingress", "scheduling"])
        self.assertEqual(prompts[2]["feedback"]["update_errors"][0]["record"], bad)
        self.assertIn("return reject(request.key)", json.dumps(prompts[2]["work_observations"]))
        self.assertEqual(report["analysis_stats"]["current_run_repair_calls"], 2)

    def test_resume_restores_correction_and_rereads_saved_tool_source(self):
        checkpoint = self.root / "repair.json"
        bad = {**self.issue("I1", "ingress", "open"), "status": "undecided"}
        self.run_agent(iter([{
            "calls": [{"tool": "read_file", "args": {"path": "engine.py", "start": 1, "end": 4}}],
            "updates": {"issues": [bad]},
        }]), 1, checkpoint=checkpoint)
        saved = json.loads(checkpoint.read_text())
        saved["observations"]["phase:ingress"][0][0]["result"]["lines"] = ["forged saved source"]
        checkpoint.write_text(json.dumps(saved))
        report, resumed = self.run_agent(iter([{"updates": {"issues": [self.issue("I1", "ingress", "refuted")]}}]),
                                    1, checkpoint=checkpoint, resume=True)
        self.assertEqual(resumed[0]["work_item"]["mode"], "repair")
        self.assertEqual(resumed[0]["feedback"]["update_errors"][0]["record"], bad)
        self.assertNotIn("forged saved source", json.dumps(resumed))
        self.assertIn("return reject(request.key)", json.dumps(resumed[0]["work_observations"]))
        self.assertIn("return reject(request.key)", json.dumps(resumed[0]["work_reads"]))
        self.assertEqual(report["issue_summary"]["refuted"], 1)

    def test_protocol_formatting_is_normalized_without_guessing_decisions(self):
        tool = {"tool": "read_file", "args": {"path": "engine.py", "center": 2}}
        self.assertEqual(decode_action(json.dumps(tool))["calls"], [tool])
        self.assertEqual(decode_action('```json\n{"issues":[]}\n```')["updates"], {"issues": []})
        with self.assertRaises(ValueError):
            decode_action('{"status":"refuted","reasoning":"there is a guard"}')

    def test_historical_counterevidence_survives_a_record_rewrite(self):
        original = {**self.issue("I1", "ingress", "open"), "evidence": [self.citation]}
        rewritten = {**original, "question": "A newly narrowed question", "evidence": [
            {"read_id": "target:R1", "start": 4, "end": 4}]}
        report, prompts = self.run_agent(iter([
            {"calls": [{"tool": "read_file", "args": {"path": "engine.py", "start": 1, "end": 4}}]},
            {"updates": {"issues": [original]}},
            {"updates": {"issues": [rewritten]}},
            {"calls": [{"tool": "list_files", "args": {}}]},
        ]), 4)
        self.assertEqual(prompts[3]["issues"][0]["initial_question"], original["question"])
        self.assertIn("return reject(request.key)", json.dumps(prompts[3]["shared_evidence"]))
        self.assertEqual(report["issue_summary"]["open"], 1)

    def test_tool_parameter_error_is_repaired_on_its_original_phase(self):
        _, prompts = self.run_agent(iter([
            {"calls": [{"tool": "read_file", "args": {"path": "engine.py", "start": 0, "end": 4}}]},
            {"calls": [{"tool": "read_file", "args": {"path": "engine.py", "start": 1, "end": 4}}]},
            {"calls": [{"tool": "list_files", "args": {}}]},
        ]), 3)
        self.assertEqual(prompts[1]["work_item"]["id"], "ingress")
        self.assertEqual(prompts[1]["work_item"]["mode"], "repair")
        self.assertEqual(prompts[1]["feedback"]["tool_errors"][0]["call"]["args"]["start"], 0)
        self.assertEqual(prompts[2]["work_item"]["id"], "ingress")
        self.assertEqual(prompts[2]["work_item"]["mode"], "assess")
        self.assertNotIn("tool_errors", prompts[2]["feedback"])

    def test_correction_from_another_phase_removes_obsolete_rejected_record(self):
        bad = {**self.issue("I1", "ingress", "open"), "status": "undecided"}
        report, prompts = self.run_agent(iter([
            {"calls": [{"tool": "read_file", "args": {"path": "engine.py", "start": 1, "end": 4}}],
             "updates": {"issues": [bad]}},
            {"calls": [{"tool": "list_files", "args": {}}]},
            {"calls": [{"tool": "list_files", "args": {}}]},
            {"updates": {"issues": [self.issue("I1", "ingress", "refuted")]}},
            *[{"calls": [{"tool": "list_files", "args": {}}]} for _ in range(5)],
        ]), 9)
        self.assertEqual(prompts[3]["work_item"]["id"], "scheduling")
        self.assertEqual(prompts[-1]["work_item"]["id"], "ingress")
        self.assertEqual(prompts[-1]["feedback"].get("update_errors", []), [])
        self.assertEqual(report["issue_summary"]["refuted"], 1)

    def test_uncited_source_is_assessed_then_shared_with_next_phase(self):
        checked = {"phase": "ingress", "status": "checked", "boundaries": ["cancel before submit"],
                   "observation": "Cancelled requests return before submit", "evidence": [self.citation]}
        report, prompts = self.run_agent(iter([
            {"calls": [{"tool": "read_file", "args": {"path": "engine.py", "start": 1, "end": 4}}]},
            {"updates": {"coverage": [checked]}},
            {"calls": [{"tool": "list_files", "args": {}}]},
        ]), 3)
        self.assertEqual(prompts[1]["work_item"]["mode"], "assess")
        self.assertEqual(prompts[1]["work_item"]["id"], "ingress")
        self.assertEqual(prompts[1]["shared_evidence"], [])
        self.assertIn("return reject(request.key)", json.dumps(prompts[1]["recent_source"]))
        self.assertEqual(prompts[2]["work_item"]["id"], "scheduling")
        self.assertIn("return reject(request.key)", json.dumps(prompts[2]["recent_source"]))
        self.assertEqual(report["analysis_stats"]["current_run_assessment_calls"], 1)

    def test_recovered_source_enters_requesting_item_without_recursive_assessments(self):
        get = {"tool": "get_evidence", "args": self.citation}
        _, prompts = self.run_agent(iter([
            {"calls": [{"tool": "read_file", "args": {"path": "engine.py", "start": 1, "end": 4}}]},
            {"calls": [get], "updates": {"coverage": [self.coverage("ingress")]}},
            {"calls": [get]},
            {"calls": [get], "updates": {"coverage": [self.coverage("scheduling")]}},
            {"calls": [{"tool": "list_files", "args": {}}]},
        ]), 5)
        self.assertEqual([(p["work_item"]["id"], p["work_item"].get("mode")) for p in prompts],
                         [("ingress", None), ("ingress", "assess"), ("scheduling", None),
                          ("scheduling", "assess"), ("prefill", None)])
        self.assertEqual(prompts[3]["work_reads"][0]["read_id"], "target:R1")
        self.assertIn("return reject(request.key)", json.dumps(prompts[3]["work_reads"]))

    def test_assessment_and_uncited_source_survive_checkpoint_resume(self):
        checkpoint = self.root / "assess.json"
        self.run_agent(iter([{
            "calls": [{"tool": "read_file", "args": {"path": "engine.py", "start": 1, "end": 4}}],
        }]), 1, checkpoint=checkpoint)
        _, prompts = self.run_agent(iter([{"updates": {"issues": [self.issue("I1", "ingress", "refuted")]}}]),
                                    1, checkpoint=checkpoint, resume=True)
        self.assertEqual(prompts[0]["work_item"]["mode"], "assess")
        self.assertIn("return reject(request.key)", json.dumps(prompts[0]["recent_source"]))

    def test_model_service_rejection_preserves_state_and_reports_actual_cause(self):
        class Unfunded:
            def respond(self, messages):
                raise ModelServiceError(402)
        checkpoint = self.root / "unfunded.json"
        with open_repository(self.source, kind="directory") as repo:
            report = analyze(repo, Unfunded(), community=self.community, checkpoint=checkpoint)
        self.assertEqual(report["model_rounds"], 1)
        self.assertEqual(report["interruption_reason"], "model_service_error")
        self.assertEqual(report["model_error"]["http_status"], 402)
        self.assertTrue(checkpoint.is_file())

    def test_rate_limit_429_stops_immediately_instead_of_looping(self):
        class RateLimited:
            def respond(self, messages):
                raise ModelServiceError(429, "RESOURCE_EXHAUSTED")
        checkpoint = self.root / "ratelimit.json"
        with open_repository(self.source, kind="directory") as repo:
            report = analyze(repo, RateLimited(), community=self.community, checkpoint=checkpoint)
        self.assertEqual(report["model_rounds"], 1)
        self.assertEqual(report["interruption_reason"], "model_service_error")
        self.assertEqual(report["model_error"]["http_status"], 429)
        self.assertTrue(checkpoint.is_file())

    def test_corrected_record_is_not_replayed_through_old_assistant_dialogue(self):
        captured = []
        bad = {**self.issue("I1", "ingress", "open"), "status": "undecided"}
        listing = {"calls": [{"tool": "list_files", "args": {}}]}
        replies = iter([
            {"calls": [{"tool": "read_file", "args": {"path": "engine.py", "start": 1, "end": 4}}],
             "updates": {"issues": [bad]}},
            listing, listing,
            {"updates": {"issues": [self.issue("I1", "ingress", "refuted")]}},
            *[listing for _ in range(5)],
        ])
        class Replay:
            def respond(self, messages):
                captured.append(messages)
                return json.dumps(next(replies))
        with open_repository(self.source, kind="directory") as repo:
            analyze(repo, Replay(), 9, community=self.community)
        self.assertIn("undecided", captured[1][-1]["content"])
        self.assertEqual(json.loads(captured[-1][-1]["content"])["work_item"]["id"], "ingress")
        self.assertFalse(any("undecided" in message["content"] for message in captured[-1]))

    def test_issue_assessment_cannot_skip_its_record_and_continue_searching(self):
        report, prompts = self.run_agent(iter([
            {"calls": [{"tool": "read_file", "args": {"path": "engine.py", "start": 1, "end": 4}}]},
            {"updates": {"issues": [self.issue("I1", "ingress", "open")],
                         "coverage": [self.coverage("ingress")]}},
            {"calls": [{"tool": "get_evidence", "args": self.citation}]},
            {"calls": [{"tool": "read_file", "args": {"path": "engine.py", "start": 1, "end": 2}}]},
            {"updates": {"issues": [self.issue("I1", "ingress", "refuted")]}},
        ]), 5)
        self.assertEqual(prompts[3]["work_item"]["mode"], "assess")
        self.assertEqual(prompts[4]["work_item"]["mode"], "repair")
        self.assertIn("must submit a complete update", prompts[4]["feedback"]["error"])
        self.assertEqual(report["work_history"][3]["new_windows"], 0)
        self.assertEqual(report["issue_summary"]["refuted"], 1)

    def test_reported_usage_does_not_stop_the_investigation(self):
        checkpoint = self.root / "usage.json"
        complete = {"updates": {"coverage": [self.coverage(phase) for phase in LIFECYCLE_PHASES]},
                    "finish": {"coverage_review": [{"phase": phase, "observation": "Fixture reviewed"}
                                                   for phase in LIFECYCLE_PHASES]}}
        class Metered:
            usage_totals = {}
            calls = 0
            def respond(self, messages):
                self.calls += 1
                self.usage_totals = {"total_tokens": self.calls * 1000000}
                if self.calls == 1:
                    return json.dumps({"calls": [{"tool": "read_file", "args": {
                        "path": "engine.py", "start": 1, "end": 4}}]})
                return json.dumps(complete)
        with open_repository(self.source, kind="directory") as repo:
            report = analyze(repo, Metered(), community=self.community, checkpoint=checkpoint)
        self.assertEqual(report["model_rounds"], 2)
        self.assertEqual(report["investigation_status"], "converged")
        self.assertEqual(report["model_usage"]["current_run"]["total_tokens"], 2000000)
        self.assertTrue(all(value is None for value in report["run_limits"].values()))
        self.assertTrue(checkpoint.is_file())

    def test_scenario_injects_framework_accommodation_directive(self):
        captured = []
        complete = {"updates": {"coverage": [self.coverage(phase) for phase in LIFECYCLE_PHASES]},
                    "finish": {"coverage_review": [{"phase": phase, "observation": "Fixture reviewed"}
                                                   for phase in LIFECYCLE_PHASES]}}
        class Capture:
            calls = 0
            def respond(self, messages):
                captured.append(messages)
                self.calls += 1
                if self.calls == 1:
                    return json.dumps({"calls": [{"tool": "read_file", "args": {
                        "path": "engine.py", "start": 1, "end": 4}}]})
                return json.dumps(complete)
        with open_repository(self.source, kind="directory") as repo:
            report = analyze(repo, Capture(), scenario="TP4 + multistream_overlap_shared_expert", community=self.community)
        self.assertEqual(report["investigation_status"], "converged")
        self.assertIn("Framework-First Accommodation Principle", captured[0][0]["content"])
        self.assertIn("Scenario Remediation Directive", captured[0][0]["content"])

    def test_supported_issue_preserves_optional_repair(self):
        edge = lambda obs: {"identity": "request.key", "observation": obs,
                            "evidence": self.citation, "anchor": "submit(request.key)"}
        supported = self.issue("I1", "ingress", "supported")
        supported["decision"] = "Framework submits without guard; add config-time auto-adaptation"
        supported["call_chain"] = {
            "resource": "request.key",
            "configuration": "default",
            "edges": {
                "activation": edge("default route active"),
                "producer": edge("request created"),
                "handoff": edge("passed to submit"),
                "consumer": edge("submit consumes request"),
                "guard": edge("guard does not block this path"),
            },
        }
        supported["repair"] = {
            "category": "framework_adaptation_defect",
            "change": "Auto-enable enable_shared_expert_dp when TP > 1",
            "rationale": "Eliminates cross-stream AllReduce deadlock",
            "preserve": "Retains multistream overlap performance",
        }
        report, _ = self.run_agent(iter([
            {"calls": [{"tool": "read_file", "args": {"path": "engine.py", "start": 1, "end": 4}}]},
            {"updates": {"issues": [supported],
                         "coverage": [self.coverage(phase) for phase in LIFECYCLE_PHASES]},
             "finish": {"coverage_review": [{"phase": phase, "observation": "Fixture reviewed"}
                                            for phase in LIFECYCLE_PHASES]}},
        ]), 4)
        self.assertEqual(report["issue_summary"]["supported"], 1)
        self.assertEqual(report["issues"][0]["repair"]["category"], "framework_adaptation_defect")
        self.assertIn("enable_shared_expert_dp", report["issues"][0]["repair"]["change"])

    def test_directory_source_kind_applies_to_nested_upstream_export(self):
        import subprocess
        from unittest.mock import patch
        import rsi_analysis.cli.main as rsi_main

        parent_git = self.root / "parent_git"
        parent_git.mkdir()
        subprocess.run(["git", "init", str(parent_git)], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(parent_git), "config", "user.email", "test@example.com"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(parent_git), "config", "user.name", "Test"], check=True, capture_output=True)
        (parent_git / "README.md").write_text("parent\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(parent_git), "add", "README.md"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(parent_git), "commit", "-m", "init"], check=True, capture_output=True)

        nested_target = parent_git / "target_export"
        nested_upstream = parent_git / "upstream_export"
        nested_target.mkdir()
        nested_upstream.mkdir()
        (nested_target / "plugin.py").write_text("def run():\n    return 1\n", encoding="utf-8")
        (nested_upstream / "engine.py").write_text("def serve():\n    return 2\n", encoding="utf-8")

        seen = {}
        def fake_run_analysis(args, repo, upstream):
            seen["target_kind"] = repo.source_info["kind"]
            seen["upstream_kind"] = upstream.source_info["kind"] if upstream else None
            seen["upstream_files"] = list(upstream.files) if upstream else []
            return 0

        argv = ["main.py", str(nested_target), "--source-kind", "directory", "--upstream", str(nested_upstream)]
        with patch.object(rsi_main.sys, "argv", argv), patch.object(rsi_main, "run_analysis", fake_run_analysis):
            rc = rsi_main.main()
        self.assertEqual(rc, 0)
        self.assertEqual(seen["target_kind"], "directory")
        self.assertEqual(seen["upstream_kind"], "directory")
        self.assertIn("engine.py", seen["upstream_files"])

    def test_decode_action_tolerates_cross_model_fences_and_commentary_keys(self):
        # Unlabeled and uppercase fences
        self.assertEqual(decode_action('```\n{"calls": []}\n```')["calls"], [])
        self.assertEqual(decode_action('```JSON\n{"updates": {"issues": []}}\n```')["updates"], {"issues": []})
        # Brief preamble + unique fenced JSON block
        wrapped = '我先读取调度器文件：\n```json\n{"calls": [{"tool": "list_files", "args": {}}]}\n```\n请查收。'
        self.assertEqual(decode_action(wrapped)["calls"], [{"tool": "list_files", "args": {}}])
        # Harmless top-level commentary keys alongside valid protocol keys
        with_thought = json.dumps({"thought": "inspect scheduler", "reasoning": "check guard",
                                   "calls": [{"tool": "list_files", "args": {}}]})
        self.assertEqual(decode_action(with_thought)["calls"], [{"tool": "list_files", "args": {}}])
        # Multiple fenced JSON blocks remain ambiguous and rejected
        ambiguous = '说明：\n```json\n{"calls": []}\n```\n```json\n{"calls": []}\n```'
        with self.assertRaises(ValueError):
            decode_action(ambiguous)
        # Bare JSON with trailing prose and commentary-only dicts remain rejected
        with self.assertRaises(ValueError):
            decode_action('{"calls": []} extra text')
        with self.assertRaises(ValueError):
            decode_action('{"reasoning": "only commentary"}')

    def test_marginal_gain_stagnation_stops_varied_search_spinning(self):
        # Different search queries each turn would previously reset repeated_rounds forever;
        # max_stagnant_rounds cuts off consecutive rounds with zero state/evidence progress.
        replies = iter([
            {"calls": [{"tool": "search_code", "args": {"query": f"process_{idx}"}}]}
            for idx in range(10)
        ])
        report, _ = self.run_agent(replies, max_stagnant_rounds=4)
        self.assertEqual(report["investigation_status"], "interrupted")
        self.assertEqual(report["interruption_reason"], "marginal_gain_stagnation")
        self.assertEqual(report["model_rounds"], 4)

    def test_scenario_leads_extracts_generic_flags_env_and_json_keys(self):
        (self.source / "config_loader.py").write_text(
            "import os\n"
            "ENABLE_CUSTOM_STREAM = os.getenv('CUSTOM_STREAM_FLAG')\n"
            "def configure(custom_batch_limit=32, overlap_worker=False):\n"
            "    return custom_batch_limit, overlap_worker\n",
            encoding="utf-8",
        )
        captured = []
        class CaptureFirst:
            def respond(self, messages):
                captured.append(json.loads(messages[1]["content"]))
                return json.dumps({"calls": [{"tool": "list_files", "args": {}}]})
        scenario = 'CUSTOM_STREAM_FLAG=1 app --custom-batch-limit 64 --extra \'{"overlap_worker": true}\''
        with open_repository(self.source, kind="directory") as repo:
            analyze(repo, CaptureFirst(), 1, scenario=scenario, community=self.community)
        leads = captured[0].get("scenario_leads", [])
        self.assertTrue(any(lead["path"] == "config_loader.py" for lead in leads))
        matched = {tok for lead in leads for tok in lead["matched_tokens"]}
        self.assertIn("CUSTOM_STREAM_FLAG", matched)
        self.assertIn("custom_batch_limit", matched)
        self.assertIn("overlap_worker", matched)

    def test_broad_blind_mode_carries_observed_modes_across_phases_unlike_targeted_scenario(self):
        from rsi_analysis.core.convergence import collect_observed_modes

        (self.source / "sched.py").write_text(
            "def schedule(req, async_scheduling=False):\n"
            "    if async_scheduling:\n"
            "        return 'overlap'\n"
            "    return 'sync'\n",
            encoding="utf-8",
        )

        # 1. Broad blind mode (no scenario): observed_modes recorded in ingress carry over to scheduling
        blind_payloads = []
        replies = iter([
            {"calls": [{"tool": "read_file", "args": {"repo": "target", "path": "sched.py", "start": 1, "end": 4}}]},
            {
                "updates": {
                    "coverage": [{
                        "phase": "ingress",
                        "status": "checked",
                        "boundaries": ["entry dispatch"],
                        "observed_modes": [
                            {"mode": "async_scheduling", "trigger": "async_scheduling", "status": "checked", "note": "branch seen"},
                            "speculative_decoding",
                        ],
                        "observation": "ingress inspected",
                        "evidence": [{"read_id": "target:R1", "start": 1, "end": 4}],
                    }],
                },
            },
            {"calls": [{"tool": "list_files", "args": {}}]},
        ])

        class RecordingModel:
            def respond(self, messages):
                blind_payloads.append((json.loads(messages[1]["content"]), json.loads(messages[-1]["content"])))
                return json.dumps(next(replies))

        with open_repository(self.source, kind="directory") as repo:
            report = analyze(repo, RecordingModel(), 3, scenario=None, community=self.community)

        self.assertEqual(report["investigation_mode"], "broad_blind")
        self.assertEqual(blind_payloads[0][0]["investigation_mode"], "broad_blind")
        # Third turn targets next phase (scheduling) and must carry over observed_modes from ingress
        third_state = blind_payloads[2][1]
        self.assertIn("mode_carryover", third_state)
        self.assertIn("async_scheduling", third_state["mode_carryover"]["carryover_modes"])
        self.assertIn("speculative_decoding", third_state["mode_carryover"]["carryover_modes"])
        self.assertEqual(len(report["observed_modes_ledger"]), 2)
        self.assertEqual(len(collect_observed_modes({c["phase"]: c for c in report["coverage"]})), 2)

        # 2. Targeted scenario mode: investigation_mode=targeted_scenario and no broad mode_carryover
        targeted_payloads = []
        replies_t = iter([
            {"calls": [{"tool": "read_file", "args": {"repo": "target", "path": "sched.py", "start": 1, "end": 4}}]},
            {
                "updates": {
                    "coverage": [{
                        "phase": "ingress",
                        "status": "checked",
                        "boundaries": ["entry dispatch"],
                        "observed_modes": [{"mode": "async_scheduling", "status": "checked"}],
                        "observation": "ingress inspected",
                        "evidence": [{"read_id": "target:R1", "start": 1, "end": 4}],
                    }],
                },
            },
            {"calls": [{"tool": "list_files", "args": {}}]},
        ])

        class RecordingTargeted:
            def respond(self, messages):
                targeted_payloads.append((json.loads(messages[1]["content"]), json.loads(messages[-1]["content"])))
                return json.dumps(next(replies_t))

        with open_repository(self.source, kind="directory") as repo:
            report_t = analyze(repo, RecordingTargeted(), 3, scenario="vllm serve --async-scheduling", community=self.community)

        self.assertEqual(report_t["investigation_mode"], "targeted_scenario")
        self.assertNotIn("mode_carryover", targeted_payloads[2][1])

    def test_lossless_edge_normalization_and_field_path_validation_errors(self):
        from rsi_analysis.core.convergence import checked_record, correction_record
        from rsi_analysis.inputs.repository import Sources

        (self.source / "worker.py").write_text(
            "def flush(queue, events):\n"
            "    if not queue:\n"
            "        return\n"
            "    events.clear()\n"
            "    return True\n",
            encoding="utf-8",
        )
        with open_repository(self.source, kind="directory") as repo:
            sources = Sources(repo)
            repo.read_file("worker.py", 1, 5)

            # 1. Flat {read_id, start, end} WITH anchor/identity/observation is losslessly lifted
            flat_complete = {
                "id": "I1",
                "phase": "response_cleanup",
                "question": "Does flush clear events early?",
                "resource": "events",
                "configuration": "async_queue",
                "status": "supported",
                "observation": "events.clear() runs before draining queue",
                "decision": "flush clears events prematurely",
                "evidence": [{"read_id": "target:R1", "start": 1, "end": 5}],
                "call_chain": {
                    "resource": "events",
                    "configuration": "async_queue",
                    "edges": {
                        name: {
                            "read_id": "target:R1",
                            "start": 1,
                            "end": 5,
                            "anchor": "events.clear()",
                            "identity": "events",
                            "observation": f"{name} behavior",
                        }
                        for name in ("activation", "producer", "handoff", "consumer", "guard")
                    },
                },
            }
            checked = checked_record(sources, flat_complete, issue=True)
            self.assertEqual(checked["status"], "supported")
            self.assertTrue(any(r["kind"] == "lifted_flat_edge_evidence" for r in checked["protocol_repairs"]))

            # 2. Missing anchor on an edge reports exact field path + expected_edge_shape in correction_record
            flat_incomplete = {
                **flat_complete,
                "call_chain": {
                    "resource": "events",
                    "configuration": "async_queue",
                    "edges": {
                        name: {"read_id": "target:R1", "start": 1, "end": 5}
                        for name in ("activation", "producer", "handoff", "consumer", "guard")
                    },
                },
            }
            with self.assertRaises(ValueError) as ctx:
                checked_record(sources, flat_incomplete, issue=True)
            self.assertIn("call_chain.edges.activation.anchor", str(ctx.exception))
            corr = correction_record(sources, flat_incomplete, ctx.exception)
            self.assertIn("expected_edge_shape", corr)

            # 3. Fabricated read_id is still strictly rejected with exact field path
            bad_id = {
                **flat_complete,
                "call_chain": {
                    "resource": "events",
                    "configuration": "async_queue",
                    "edges": {
                        "activation": {
                            "evidence": {"read_id": "target:R999", "start": 1, "end": 5},
                            "anchor": "events.clear()",
                            "identity": "events",
                            "observation": "bad",
                        },
                    },
                },
            }
            with self.assertRaises(ValueError) as bad_ctx:
                checked_record(sources, bad_id, issue=True)
            self.assertIn("call_chain.edges.activation.evidence", str(bad_ctx.exception))

    def test_pr_diff_allows_batch_not_applicable_without_extra_evidence_reads(self):
        from rsi_analysis.core.convergence import checked_record
        from rsi_analysis.inputs.repository import Sources
        with open_repository(self.source, kind="directory") as repo:
            sources = Sources(repo)
            # In pr_diff mode, not_applicable does not require fabricating read_id evidence
            na_rec = {"phase": "ingress", "status": "not_applicable", "observation": "PR only modifies ops kernel", "evidence": []}
            row = checked_record(sources, na_rec, issue=False, allow_unreferenced_na=True)
            self.assertEqual(row["status"], "not_applicable")
            self.assertEqual(row["evidence"], [])
            # Non-pr_diff mode still requires evidence for not_applicable
            with self.assertRaises(ValueError):
                checked_record(sources, na_rec, issue=False, allow_unreferenced_na=False)
            # Even in pr_diff mode, checked coverage still strictly requires evidence
            chk_rec = {"phase": "prefill", "status": "checked", "boundaries": ["op"], "observation": "ok", "evidence": []}
            with self.assertRaises(ValueError):
                checked_record(sources, chk_rec, issue=False, allow_unreferenced_na=True)

    def test_simplified_flat_protocol_converges_without_manual_call_chain_or_redundant_fields(self):
        # 1. Open discovery -> flat supported update (no 20-key call_chain, compact string citation, alias fields)
        # 2. Slim 2-field blocker (kind + missing)
        # 3. Slim checked coverage (no explicit boundaries) + empty finish object {}
        slim_cov = [
            {"phase": ph, "status": "checked", "observation": f"checked {ph}", "evidence": "target:R1:2-4"}
            for ph in LIFECYCLE_PHASES
        ]
        replies = iter([
            self.read,
            {
                "updates": {
                    "issues": [
                        dict(self.discovery, id="S1"),
                        {
                            "id": "B1",
                            "phase": "decode",
                            "status": "blocked",
                            "title": "driver stream timing",
                            "impact": "needs runtime trace",
                            "evidence": "target:R1:2-4",
                            "blocker": {"kind": "runtime_evidence", "missing": "ACL stream ordering"},
                        },
                    ],
                    "coverage": slim_cov,
                }
            },
            {
                "updates": {
                    "issues": [
                        {
                            "id": "S1",
                            "resource": "request.key",
                            "status": "supported",
                            "attribution": "introduced_by_pr",
                            "conclusion": "submit(request.key) executes without draining prior state",
                            "evidence": ["target:R1:2-4"],
                        }
                    ]
                },
                "finish": {},
            },
        ])
        report, _ = self.run_agent(replies)
        self.assertEqual(report["investigation_status"], "converged")
        self.assertEqual(report["analysis_stats"]["controller_errors"], 0)
        self.assertEqual(report["issue_summary"]["supported"], 1)
        self.assertEqual(report["issue_summary"]["blocked"], 1)
        s1 = next(i for i in report["issues"] if i["id"] == "S1")
        self.assertEqual(s1["call_chain"]["status"], "closed")
        self.assertEqual(s1["call_chain"]["edges"]["activation"]["anchor"], "if request.cancelled:")
        self.assertEqual(s1["call_chain"]["edges"]["guard"]["anchor"], "submit(request.key)")
        self.assertEqual(len(report["final_coverage_review"]), len(LIFECYCLE_PHASES))

    def test_fresh_search_observation_on_issue_turn_does_not_falsely_mark_issue_stalled(self):
        checked = [self.coverage(ph) for ph in LIFECYCLE_PHASES]
        replies = [
            self.read,
            {"issues": [dict(self.discovery, id="I1")], "coverage": checked},
            {"calls": [{"tool": "search_code", "args": {"query": "submit"}}]},
            {"calls": [{"tool": "read_file", "args": {"path": "engine.py", "start": 1, "end": 4}}]},
        ]
        _, prompts = self.run_agent(iter(replies), len(replies))
        # Turn 4 schedules I1 again after a productive search_code: must NOT falsely claim no_new_evidence=True
        self.assertFalse(prompts[-1]["resolution_check"]["no_new_evidence"])

    def test_existing_issue_update_inherits_evidence_derives_decision_and_recovers_anchor(self):
        checked = [self.coverage(ph) for ph in LIFECYCLE_PHASES]
        replies = [
            self.read,
            {
                "updates": {
                    "issues": [dict(self.discovery, id="I1"), dict(self.discovery, id="I2", trigger="active")],
                    "coverage": checked,
                }
            },
            {
                "updates": {
                    "issues": [
                        {
                            "id": "I1",
                            "status": "refuted",
                            "observation": "取消分支直接执行 return reject(request.key)，不会继续提交",
                        },
                        {
                            "id": "I2",
                            "resource": "request.key",
                            "status": "supported",
                            "observation": "正常分支直接调用 submit(request.key)，未清理前置状态",
                        },
                    ]
                },
                "finish": {"coverage_review": [{"phase": ph, "observation": "ok"} for ph in LIFECYCLE_PHASES]},
            },
        ]
        report, _ = self.run_agent(iter(replies))
        self.assertEqual(report["investigation_status"], "converged")
        self.assertEqual(report["analysis_stats"]["controller_errors"], 0)
        by_id = {row["id"]: row for row in report["issues"]}
        self.assertEqual(by_id["I1"]["status"], "refuted")
        self.assertEqual(by_id["I1"]["anchor"], "return reject(request.key)")
        self.assertTrue(by_id["I1"]["decision"])
        self.assertEqual(by_id["I2"]["status"], "supported")
        self.assertTrue(by_id["I2"]["decision"])

    def test_rejected_refutation_without_quoted_line_populates_behavior_lines_from_inherited_evidence(self):
        checked = [self.coverage(ph) for ph in LIFECYCLE_PHASES]
        replies = [
            self.read,
            {"updates": {"issues": [dict(self.discovery, id="I1")], "coverage": checked}},
            {"updates": {"issues": [{"id": "I1", "status": "refuted", "observation": "入口已有守卫拦截"}]}},
            {
                "updates": {
                    "issues": [
                        {
                            "id": "I1",
                            "status": "refuted",
                            "observation": "入口已有守卫拦截",
                            "anchor": "return reject(request.key)",
                        }
                    ]
                },
                "finish": {"coverage_review": [{"phase": ph, "observation": "ok"} for ph in LIFECYCLE_PHASES]},
            },
        ]
        report, prompts = self.run_agent(iter(replies))
        err_entry = prompts[3]["feedback"]["update_errors"][0]
        self.assertIn("available_behavior_lines", err_entry)
        self.assertIn("return reject(request.key)", [c["anchor"] for c in err_entry["available_behavior_lines"]])
        self.assertEqual(report["investigation_status"], "converged")
        self.assertEqual(report["issue_summary"]["refuted"], 1)

    def test_discovery_accepts_benign_open_fields_and_coverage_review_prompts_pending_reply_ids(self):
        checked = [self.coverage(ph) for ph in LIFECYCLE_PHASES]
        broken_json = '{"updates": {"issues": [{"hypothesis": "broken" "trigger": "x"}]}}'
        replies = [
            self.read,
            broken_json,
            {"updates": {"issues": [{**self.discovery, "id": "I1", "status": "open", "next_read": "check caller"}],
                         "coverage": checked}},
            {"updates": {"issues": [{"id": "I1", "status": "refuted",
                                     "observation": "入口直接执行 return reject(request.key)"}]}},
            {
                "updates": {
                    "issues": [
                        {
                            "id": "D2_reply",
                            "phase": "ingress",
                            "question": "broken",
                            "resource": "request.key",
                            "configuration": "x",
                            "status": "refuted",
                            "observation": "入口直接执行 return reject(request.key)",
                            "evidence": [self.citation],
                        }
                    ]
                },
                "finish": {"coverage_review": [{"phase": ph, "observation": "ok"} for ph in LIFECYCLE_PHASES]},
            },
        ]
        report, prompts = self.run_agent(iter(replies))
        self.assertEqual(prompts[4]["work_item"]["kind"], "coverage_review")
        self.assertIn("D2_reply", prompts[4]["work_item"]["instruction"])
        self.assertEqual(report["investigation_status"], "converged")
        self.assertEqual(report["review_status"], "complete")
        self.assertEqual(report["pending_corrections"], [])
        self.assertEqual(report["issue_summary"]["refuted"], 2)

    def test_resolution_check_surfaces_unresolved_countercheck_reminder(self):
        checked = [self.coverage(ph) for ph in LIFECYCLE_PHASES]
        opened = {
            **self.issue("I1", "ingress", "open"),
            "countercheck": {"outcome": "unresolved", "reason": "Need caller check", "evidence": [self.citation]},
        }
        replies = [
            self.read,
            {"updates": {"issues": [opened], "coverage": checked}},
            {"calls": [{"tool": "search_code", "args": {"query": "submit"}}]},
        ]
        _, prompts = self.run_agent(iter(replies), len(replies))
        self.assertEqual(prompts[2]["resolution_check"].get("pending_countercheck_outcome"), "unresolved")
        self.assertIn("does_not_refute", prompts[2]["resolution_check"]["instruction"])

    def test_decode_action_parses_dsml_and_xml_tool_calls_and_list_updates(self):
        dsml = (
            '<｜DSML｜ calls>\n'
            '<｜DSML｜ invoke name="read_file">\n'
            '<｜DSML｜ parameter name="args" string="false">{"repo": "target", "path": "engine.py", "start": 1, "end": 4}</｜DSML｜ parameter>\n'
            '</｜DSML｜ invoke>\n'
            '</｜DSML｜ calls>'
        )
        decoded = decode_action(dsml)
        self.assertEqual(decoded["calls"], [{"tool": "read_file", "args": {"repo": "target", "path": "engine.py", "start": 1, "end": 4}}])
        xml = (
            '<tool_calls>\n'
            '<invoke name="read_file">\n'
            '<parameter name="repo">target</parameter>\n'
            '<parameter name="path">engine.py</parameter>\n'
            '<parameter name="start">1</parameter>\n'
            '<parameter name="end">4</parameter>\n'
            '</invoke>\n'
            '</tool_calls>'
        )
        decoded_xml = decode_action(xml)
        self.assertEqual(decoded_xml["calls"], [{"tool": "read_file", "args": {"repo": "target", "path": "engine.py", "start": 1, "end": 4}}])
        list_upd = decode_action(json.dumps({"updates": [{"id": "I1", "status": "open"}, {"phase": "ingress", "status": "checked"}]}))
        self.assertEqual(len(list_upd["updates"]["issues"]), 1)
        self.assertEqual(len(list_upd["updates"]["coverage"]), 1)
        bare_calls = decode_action(json.dumps([{"tool": "read_file", "args": {"repo": "target", "path": "engine.py", "start": 1, "end": 4}}]))
        self.assertEqual(len(bare_calls["calls"]), 1)
        leading_json_dsml = (
            '{"repo":"target","path":"engine.py","start":1,"end":4}</｜DSML｜ parameter>\n'
            '</｜DSML｜ invoke>\n'
            '<｜DSML｜ invoke name="search_code">\n'
            '<｜DSML｜ parameter name="args">{"repo":"target","query":"submit"}</｜DSML｜ parameter>\n'
            '</｜DSML｜ invoke>'
        )
        decoded_tail = decode_action(leading_json_dsml)
        self.assertEqual(decoded_tail["calls"][0]["tool"], "search_code")

    def test_canonical_reference_rebinds_to_matching_window_on_same_file_and_accepts_short_compact_ref(self):
        from rsi_analysis.core.convergence import citations
        from rsi_analysis.core.evidence_protocol import normalize_record
        from rsi_analysis.inputs.repository import Sources
        with open_repository(self.source, kind="directory") as repo:
            repo.read_file("engine.py", 1, 2)
            repo.read_file("engine.py", 1, 4)
            sources = Sources(repo)
            raw = {"evidence": ["R1:2-4"]}
            norm, _ = normalize_record(sources, raw)
            self.assertEqual(norm["evidence"], [{"read_id": "target:R2", "start": 2, "end": 4}])
            cited = citations(sources, [{"read_id": "target:R1", "start": 2, "end": 4}], required=True)
            self.assertEqual(cited[0]["read_id"], "target:R2")

    def test_pr_diff_cross_boundary_gate_requires_exact_line_and_keeps_investigate_mode(self):
        from rsi_analysis.core.convergence import investigate
        from rsi_analysis.inputs.repository import Sources

        checked = [
            {
                "phase": phase,
                "status": "checked",
                "boundaries": ["fixture route"],
                "observation": "Read normal and cancelled paths",
                "evidence": [{"read_id": "target:R1", "start": 1, "end": 2}],
            }
            for phase in LIFECYCLE_PHASES
        ]
        finish = {
            "coverage_review": [{"phase": phase, "observation": "Rechecked fixture"} for phase in LIFECYCLE_PHASES]
        }
        ctx = {
            "scenario": None,
            "scope": "target_snapshot",
            "investigation_mode": "pr_diff",
            "comparison": "base..head",
            "changed_paths": ["engine.py"],
            "static_program_facts": {
                "changed_attribute_consumers": [
                    {
                        "path": "engine.py",
                        "class": "Engine",
                        "attribute": "self.page_size",
                        "cross_boundary_targets": [
                            {"kind": "callee", "symbol": "transfer_direct", "path": "engine.py", "line": 4}
                        ],
                    }
                ]
            },
        }
        replies = iter([
            # Turn 1: read lines 1..2 only (within 50 lines of line 4, but does NOT cover line 4!)
            {"calls": [{"tool": "read_file", "args": {"path": "engine.py", "start": 1, "end": 2}}]},
            {"updates": {"coverage": checked}},
            # Turn 3 (coverage_review): try premature finish -> must be blocked by cross_boundary_targets!
            {"finish": finish},
            # Turn 4: must NOT be mode='repair'! Now read lines 1..4 covering line 4 and converge.
            {"calls": [{"tool": "read_file", "args": {"path": "engine.py", "start": 1, "end": 4}}]},
            {"finish": finish},
        ])
        prompts = []

        class Replay:
            def respond(self, messages):
                prompts.append(json.loads(messages[-1]["content"]))
                return json.dumps(next(replies))

        with open_repository(self.source, kind="directory") as repo:
            sources = Sources(repo)
            report = investigate(
                sources,
                Replay(),
                "test prompt",
                ctx,
                lambda call: repo.read_file(call["args"]["path"], call["args"]["start"], call["args"]["end"]),
                call_limit=8,
            )
        self.assertIn("Uninspected cross-boundary", prompts[3]["feedback"]["error"])
        self.assertNotEqual(prompts[3]["work_item"].get("mode"), "repair")
        self.assertNotIn("do not replace a failed decision with a new suspicion", prompts[3]["work_item"]["instruction"])
        self.assertEqual(report["investigation_status"], "converged")

    def test_malformed_long_json_quotes_newlines_brackets_and_tool_envelopes_self_heal(self):
        # 1. PRDIFF-04 / PRDIFF-05: 4KB+ Chinese observation with unescaped quotes, raw newline/tab,
        #    trailing comma, and extra `}` inside issues array (`}}}}},{"id":...`).
        long_prose = "长文本分析：" + ("代码路径核对；" * 260)
        malformed_mega = (
            '{"updates":{"coverage_note":"benign note","discoveries":[{"hypothesis":"h1","trigger":"t1","impact":"i1","evidence":["target:R1:1-2"]}],'
            '"issues":[{"id":"I1","status":"open","observation":"' + long_prose + ' 源码注释 "todo: need cann update in 8.5.0" 以及 d["k"], "v" 两个字段\n\t下一行",}'
            '}},{"id":"I2","status":"refuted","observation":"ok",}]}}'
        )
        act = decode_action(malformed_mega)
        self.assertEqual([x.get("id") or x.get("hypothesis") for x in act["updates"]["issues"]], ["I1", "I2", "h1"])
        self.assertIn('todo: need cann update in 8.5.0', act["updates"]["issues"][0]["observation"])

        # 2. Premature `}` closing array-element before `,"evidence":` and missing `]` before `,"calls":`
        premature_close = (
            '{"updates":{"coverage":[{"phase":"ingress","status":"open","observation":"obs","next_read":"a.py"}'
            ',"evidence":["target:R1:1-2"]},"calls":[{"tool":"read_file","args":{"repo":"target","path":"a.py","start":1,"end":10}}]}'
        )
        act2 = decode_action(premature_close)
        self.assertEqual(act2["updates"]["coverage"][0]["evidence"], ["target:R1:1-2"])
        self.assertEqual(len(act2["calls"]), 1)

        # 3. PRDIFF-20 / RL-23: Top-level `issue`, `finish_review`, and misplaced issue inside `coverage`
        act3 = decode_action('{"issue":{"id":"I9","status":"open","observation":"top"}}')
        self.assertEqual(act3["updates"]["issues"][0]["id"], "I9")
        act4 = decode_action('{"finish_review":{"coverage_review":[{"phase":"ingress","observation":"done"}]}}')
        self.assertIn("finish", act4)
        act5 = decode_action('{"updates":{"coverage":[{"id":"I7","phase":"bad_phase","status":"refuted","observation":"misplaced"}]}}')
        self.assertEqual(act5["updates"]["issues"][0]["id"], "I7")

    def test_schema_alignment_omitted_status_question_phase_and_real_id_pending_flush(self):
        checked = [
            {
                "phase": phase,
                "status": "checked",
                "boundaries": ["fixture route"],
                "observation": "Read normal and cancelled paths",
                "evidence": [self.citation],
            }
            for phase in LIFECYCLE_PHASES
        ]
        finish = {"coverage_review": [{"phase": ph, "observation": "ok"} for ph in LIFECYCLE_PHASES]}
        # Truncated JSON for EXISTING issue I1 must bind pending error to "I1" (not zombie D3_reply),
        # while a separate truncated discovery without ID mints D4_reply and finish gates once to flush it!
        truncated_i1 = '{"updates":{"issues":[{"id":"I1","status":"refuted","observation":"cut off'
        truncated_no_id = '{"updates":{"issues":[{"hypothesis":"unclosed new finding","trigger":"cancel"'
        replies = [
            {"calls": [{"tool": "read_file", "args": {"path": "engine.py", "start": 1, "end": 4}}]},
            # Register I1
            {"updates": {"issues": [self.issue("I1", "ingress", "open")], "coverage": checked}},
            # Turn 3: PRDIFF-05 D88 — omit `status` on existing open issue I1 + stray DSML key `"false"` on citation!
            {
                "updates": {
                    "issues": [{
                        "id": "I1",
                        "observation": "Progress update omitting status",
                        "evidence": [{"read_id": "target:R1", "start": 2, "end": 4, "false": ""}],
                        "next_read": "check caller",
                    }]
                }
            },
            # Turn 4: truncated update to existing I1 -> binds to I1, NOT D4_reply!
            truncated_i1,
            # Turn 5: valid refutation of I1 -> clears I1 pending error! Also emit truncated_no_id -> Wait, separate turn:
            {"updates": {"issues": [self.issue("I1", "ingress", "refuted")]}},
            # Turn 6 (coverage_review): truncated discovery with no ID -> creates D6_reply
            truncated_no_id,
            # Turn 7 (coverage_review): attempt premature finish without flushing D6_reply -> gated once!
            {"finish": finish},
            # Turn 8 (coverage_review): flush D6_reply via update_issue OMITTING `question` and `phase` (PRDIFF-20 / RL-62/63)!
            {
                "updates": {
                    "issues": [{
                        "id": "D6_reply",
                        "status": "refuted",
                        "resource": "request.key cancellation guard",
                        "observation": "入口直接执行 return reject(request.key)",
                        "evidence": [self.citation],
                    }]
                },
                "finish": finish,
            },
        ]
        report, prompts = self.run_agent(iter(replies), 12)
        self.assertEqual(report["investigation_status"], "converged")
        self.assertEqual(report["review_status"], "complete")
        self.assertEqual(report["pending_corrections"], [])
        by_id = {row["id"]: row for row in report["issues"]}
        self.assertEqual(by_id["I1"]["status"], "refuted")
        self.assertEqual(by_id["D6_reply"]["status"], "refuted")
        self.assertEqual(by_id["D6_reply"]["question"], "request.key cancellation guard")

    def test_prdiff03_stale_null_coverage_error_and_omitted_context_ids_never_leave_partial_pending(self):
        # Also verify orphan </think> + missing comma between adjacent containers (`}{` and `]"calls":`)
        orphan_think_and_missing_commas = (
            '推理结束，开始提交。</think>\n'
            '{"updates":{"coverage":[{"phase":"ingress","status":"checked","observation":"ok","evidence":["target:R1:1-2"]}'
            '{"phase":"scheduling","status":"checked","observation":"ok","evidence":["target:R1:1-2"]}]}"calls":[]}'
        )
        decoded = decode_action(orphan_think_and_missing_commas)
        self.assertEqual([c["phase"] for c in decoded["updates"]["coverage"]], ["ingress", "scheduling"])

        # End-to-end PRDIFF-03 scenario:
        # 1) Focused on phase:ingress -> omit `phase` field -> auto-inherits `ingress` and succeeds immediately!
        # 2) Focused on phase:scheduling -> first submit a bad phase typo `{"phase": "sched_typo", ...}` (creates a
        #    coverage error under `phase:scheduling`), then submit valid `scheduling` coverage -> clears stale error!
        # 3) Focused on issue:I1 -> omit `id` field -> auto-inherits `I1` (no zombie D<round>_1) and refutes cleanly!
        # 4) Inject a legacy `id: None, kind: "coverage"` error into checkpoint under `phase:scheduling` and resume ->
        #    `_prune_superseded_update_errors` purges it so `pending_corrections == []` and `review_status == "complete"`!
        ckpt = self.root / "prdiff03.ckpt.json"
        rest_checked = [
            {
                "phase": ph,
                "status": "checked",
                "boundaries": ["fixture route"],
                "observation": "Read normal and cancelled paths",
                "evidence": [self.citation],
            }
            for ph in LIFECYCLE_PHASES if ph not in ("ingress", "scheduling")
        ]
        finish = {"coverage_review": [{"phase": ph, "observation": "ok"} for ph in LIFECYCLE_PHASES]}
        replies = [
            {"calls": [{"tool": "read_file", "args": {"path": "engine.py", "start": 1, "end": 4}}]},
            # Focused on phase:ingress (assess): omit `phase` key completely! Also open I1.
            {
                "updates": {
                    "coverage": [{"status": "checked", "observation": "ingress ok", "evidence": [self.citation]}],
                    "issues": [self.issue("I1", "ingress", "open")],
                }
            },
            # Focused on issue:I1: omit `id` key completely while refuting!
            {
                "updates": {
                    "issues": [{
                        "status": "refuted",
                        "observation": "入口直接执行 return reject(request.key)",
                        "evidence": [self.citation],
                    }]
                }
            },
            # Focused on phase:scheduling: first emit invalid phase typo (`Use a known lifecycle phase`)
            {"updates": {"coverage": [{"phase": "bad_sched_name", "status": "checked", "observation": "typo", "evidence": [self.citation]}]}},
            # Repair turn on phase:scheduling: submit valid scheduling + rest of phases
            {
                "updates": {
                    "coverage": [
                        {"phase": "scheduling", "status": "checked", "observation": "sched ok", "evidence": [self.citation]},
                        *rest_checked,
                    ]
                }
            },
        ]
        partial_rep, _ = self.run_agent(iter(replies), 5, checkpoint=ckpt)
        self.assertEqual(partial_rep["pending_corrections"], [])
        # Simulate a legacy PRDIFF-03 checkpoint that already persisted `id: null, kind: "coverage"` under `phase:scheduling`
        saved_ckpt = json.loads(ckpt.read_text(encoding="utf-8"))
        saved_ckpt.setdefault("item_feedback", {}).setdefault("phase:scheduling", {})["update_errors"] = [
            {"id": None, "kind": "coverage", "record": {"status": "checked"}, "error": "Use a known lifecycle phase"}
        ]
        ckpt.write_text(json.dumps(saved_ckpt), encoding="utf-8")
        final_rep, _ = self.run_agent(iter([{"finish": finish}]), 2, checkpoint=ckpt, resume=True)
        self.assertEqual(final_rep["investigation_status"], "converged")
        self.assertEqual(final_rep["review_status"], "complete")
        self.assertEqual(final_rep["pending_corrections"], [])

    def test_flat_anchor_line_flat_countercheck_blocker_auto_call_chain_and_superseded_draft_gc(self):
        checked = [
            {"phase": ph, "status": "checked", "observation": "phase ok", "evidence": ["target:R1:1-4"]}
            for ph in LIFECYCLE_PHASES
        ]
        # Truncated discovery draft on Turn 2 (`D2_reply`) whose hypothesis is cleanly registered on Turn 3
        # via `report_discovery` and refuted via integer `anchor_line=3` (no raw code quote!), plus a supported
        # issue without `call_chain`, a blocked issue via flat `blocker_kind`, and empty `finish_review: {}`!
        truncated_draft = '{"updates":{"issues":[{"hypothesis":"cancelled request still reaches submit","trigger":"cancel"'
        unrelated_draft = '{"updates":{"issues":[{"hypothesis":"completely unrelated transient draft","trigger":"x"'
        replies = [
            {"calls": [{"tool": "read_file", "args": {"path": "engine.py", "start": 1, "end": 4}}]},
            truncated_draft,
            {
                "report_discovery": [
                    {
                        "id": "I_ref",
                        "hypothesis": "cancelled request still reaches submit",
                        "trigger": "cancel",
                        "impact": "double submit",
                        "evidence": ["target:R1:1-4"],
                    },
                    {
                        "id": "I_sup",
                        "hypothesis": "uncancelled request calls submit without quota check",
                        "trigger": "normal",
                        "impact": "unbounded submit",
                        "resource": "request.key",
                        "evidence": ["target:R1:1-4"],
                    },
                    {
                        "id": "I_blk",
                        "hypothesis": "external reject callback timing",
                        "trigger": "cancel",
                        "impact": "latency",
                        "evidence": ["target:R1:1-4"],
                    },
                ],
                "updates": {"coverage": checked},
            },
            {
                "update_issue": [
                    # 1) Refuted using pure integer `anchor_line=3` + flat `countercheck_*` (zero nested objects or code quotes!)
                    {
                        "id": "I_ref",
                        "status": "refuted",
                        "decision": "Line 3 returns early on cancelled requests.",
                        "anchor_line": 3,
                        "countercheck_outcome": "refutes",
                        "countercheck_reason": "Early return guards submit",
                        "evidence": ["target:R1:2-4"],
                    },
                    # 2) Supported without `call_chain` -> auto-assembled 5-edge closed call_chain!
                    {
                        "id": "I_sup",
                        "status": "supported",
                        "decision": "Line 4 invokes submit(request.key) unconditionally.",
                        "evidence": ["target:R1:1-4"],
                    },
                    # 3) Blocked using flat `blocker_kind` + `blocker_missing` (status omitted -> inferred `blocked`!)
                    {
                        "id": "I_blk",
                        "blocker_kind": "missing_source",
                        "blocker_missing": "External reject() implementation",
                        "blocker_next_action": "Inspect external package",
                        "evidence": ["target:R1:2-3"],
                    },
                ]
            },
            unrelated_draft,
            # Empty finish_review + dismiss_pending_ids for the obsolete `D5_reply` draft!
            {"finish_review": {"dismiss_pending_ids": ["D5_reply"]}},
        ]
        rep, _ = self.run_agent(iter(replies), 10)
        self.assertEqual(rep["investigation_status"], "converged")
        self.assertEqual(rep["pending_corrections"], [])
        self.assertEqual(len(rep["final_coverage_review"]), len(LIFECYCLE_PHASES))
        by_id = {r["id"]: r for r in rep["issues"]}
        self.assertEqual(by_id["I_ref"]["status"], "refuted")
        self.assertEqual(by_id["I_ref"]["anchor"], "return reject(request.key)")
        self.assertEqual(by_id["I_sup"]["status"], "supported")
        self.assertEqual(by_id["I_sup"]["call_chain"]["status"], "closed")
        self.assertEqual(len(by_id["I_sup"]["call_chain"]["edges"]), 5)
        self.assertEqual(by_id["I_blk"]["status"], "blocked")
        self.assertEqual(by_id["I_blk"]["blocker"]["kind"], "missing_source")
