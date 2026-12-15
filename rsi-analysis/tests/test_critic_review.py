import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from rsi_analysis.core.repo_swarm import run_critic_pass
from rsi_analysis.inputs.repository import open_repository


def report_for(commit, count=1):
    return dict(snapshots={"target": commit}, investigation_status="converged", review_status="complete",
                issues=[dict(id=str(n), status="supported", question="unsafe reuse?") for n in range(count)])


class CriticReviewTest(unittest.TestCase):
    def test_all_batches_and_independent_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "cache.py").write_text("def guarded(): return True\n")
            with open_repository(tmp) as repo:
                model = Mock()
                def keep(ids):
                    return json.dumps({"reviews": [dict(id=str(n), verdict="KEEP") for n in ids]})
                model.respond.side_effect = [
                    json.dumps({"calls": [{"tool": "read_file", "args": {"path": "cache.py", "center": 1}}]}),
                    keep(range(20)), keep([20])]
                report = run_critic_pass(report_for(repo.commit, 21), model, repositories={"target": repo})
                summary = report["critic_summary"]
                self.assertEqual(summary["kept"], 21)
                self.assertEqual(summary["source_reads"][0]["commit"], repo.commit)
                self.assertIn("def guarded()", model.respond.call_args_list[1].args[0][-1]["content"])
                self.assertEqual(summary["unreviewed"], 0)

    def test_failures_cannot_become_clean_reviews(self):
        for result in ({"reviews": []}, {"reviews": [{"id": "0"}]},
                       {"calls": [{"tool": "read_file", "args": {"path": "../secret"}}]},
                       {"reviews": [{"id": "0", "verdict": "KEEP"}] * 2}):
            model, repo = Mock(), Mock(commit="a", files={"cache.py"})
            model.respond.return_value = json.dumps(result)
            report = run_critic_pass(report_for("a"), model, repositories={"target": repo})
            self.assertEqual(report["review_status"], "partial")
            self.assertEqual(report["critic_summary"]["unreviewed"], 1)
            self.assertEqual(report["findings"][0]["status"], "needs_verify")
            repo.read_file.assert_not_called()
