"""Regression tests for multiple issues, evidence-based completion and resume."""

import json
import tempfile
import unittest
from pathlib import Path

from community import Community
from convergence import WorkRotation, decode_action
from lifecycle import LIFECYCLE_PHASES
from main import analyze
from repository import open_repository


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
                return json.dumps(next(replies))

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
        self.assertEqual(result["investigation_status"], "interrupted")
