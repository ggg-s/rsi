"""Regression tests for multiple issues, evidence-based completion and resume."""

import json
import tempfile
import unittest
from pathlib import Path

from community import Community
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
