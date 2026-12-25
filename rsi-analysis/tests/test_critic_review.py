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
    def test_pr_duplicates_need_a_retained_issue_with_matching_attribution(self):
        for primary, attr, expected in [
            ("0", "introduced_by_pr", "duplicate"),
            ("0", "pre_existing", "open"),
            ("1", "introduced_by_pr", "open"),
            ("missing", "introduced_by_pr", "open"),
        ]:
            report = report_for("a", 2)
            report["issues"][0]["attribution"] = attr
            report["issues"][1]["attribution"] = "introduced_by_pr"
            model = Mock()
            model.respond.return_value = json.dumps({"reviews": [
                {"id": "0", "verdict": "KEEP"},
                {"id": "1", "verdict": "DUPLICATE", "duplicate_of": primary},
            ]})
            run_critic_pass(report, model)
            self.assertEqual(report["issues"][1]["effective_status"], expected)

        report = report_for("a")
        report["investigation_mode"] = "pr_diff"
        model.respond.return_value = '{"reviews":[{"id":"0","verdict":"DUPLICATE"}]}'
        run_critic_pass(report, model)
        self.assertEqual(report["pr_verdict"]["decision"], "NEEDS_DYNAMIC_VERIFY")
        self.assertEqual(report["pr_verdict"]["needs_verify_issue_ids"], ["0"])

    def test_critic_and_pr_decision_agree_even_after_rebuild(self):
        from rsi_analysis.inputs.pr_input import build_pr_verdict

        report = report_for("a", 2)
        report["pr_verdict"] = build_pr_verdict(report)
        self.assertEqual(report["pr_verdict"]["decision"], "REQUEST_CHANGES")
        model = Mock()
        model.respond.return_value = json.dumps({"reviews": [
            {"id": "0", "verdict": "DOWNGRADE_NEEDS_VERIFY"},
            {"id": "1", "verdict": "DUPLICATE"},
        ]})
        run_critic_pass(report, model)
        self.assertEqual(report["issue_summary"]["supported"], 0)
        self.assertEqual(report["issue_summary"]["open"], 1)
        self.assertEqual(report["issue_summary"]["duplicate"], 1)
        self.assertEqual(report["pr_verdict"], build_pr_verdict(report))
        self.assertEqual(report["pr_verdict"]["decision"], "NEEDS_DYNAMIC_VERIFY")
        self.assertEqual(report["pr_verdict"]["blocking_issue_ids"], [])
        self.assertEqual(report["pr_verdict"]["needs_verify_issue_ids"], ["0"])
        self.assertEqual([f["id"] for f in report["findings"]], ["0"])
        # Re-review the original findings, without losing them to destructive filtering.
        model.respond.return_value = json.dumps({"reviews": [
            {"id": "0", "verdict": "KEEP"}, {"id": "1", "verdict": "DUPLICATE"}]})
        run_critic_pass(report, model)
        self.assertEqual(report["pr_verdict"]["blocking_issue_ids"], ["0"])
        self.assertEqual(report["issue_summary"]["supported"], 1)

    def test_explicit_source_never_switches_to_same_named_target(self):
        from rsi_analysis.core.repo_swarm import _normalize_critic_read
        repos = {"target": Mock(files={"common.py", "plugin.py"}), "upstream": Mock(files={"common.py"})}
        parsed, err = _normalize_critic_read({"tool": "read_file", "args": {"path": "upstream:common.py"}}, repos)
        self.assertIsNone(err)
        self.assertEqual(parsed[0], "upstream")
        for args in ({"path": "plugin.py", "repo": "upstream"}, {"path": "upstream:common.py", "repo": "target"}):
            parsed, err = _normalize_critic_read({"tool": "read_file", "args": args}, repos)
            self.assertIsNone(parsed)
            self.assertTrue(err)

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
            self.assertEqual(report["investigation_status"], "converged")
            self.assertEqual(report["critic_status"], "partial")
            self.assertEqual(report["review_status"], "partial")
            self.assertEqual(report["critic_summary"]["unreviewed"], 1)
            self.assertTrue(report["issues"][0]["critic_review"]["incomplete"])
            self.assertEqual(report["findings"][0]["status"], "needs_verify")
            repo.read_file.assert_not_called()

    def test_recoverable_read_normalization_and_tool_error_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "cache.py").write_text("def guarded(): return True\n", encoding="utf-8")
            Path(tmp, "tests").mkdir()
            Path(tmp, "tests", "test_cache.py").write_text("def test_guarded(): assert True\n", encoding="utf-8")
            with open_repository(tmp) as repo:
                model = Mock()
                model.respond.side_effect = [
                    json.dumps({"calls": [
                        {"tool": "read_file", "args": {"repo": "target", "path": "./cache.py", "center": 1}},
                        {"tool": "read_file", "args": {"path": "tests/test_cache.py", "start": 1, "end": 1}},
                        {"tool": "read_file", "args": {"path": "nonexistent.py", "center": 1}},
                    ]}),
                    json.dumps({"reviews": [{"id": "0", "verdict": "KEEP", "reason": "verified"}]}),
                ]
                report = run_critic_pass(report_for(repo.commit, 1), model, repositories={"target": repo})
                self.assertEqual(report["investigation_status"], "converged")
                self.assertEqual(report["critic_status"], "complete")
                self.assertEqual(report["review_status"], "complete")
                self.assertEqual(report["critic_summary"]["kept"], 1)
                self.assertEqual(report["critic_summary"]["unreviewed"], 0)
                self.assertEqual(len(report["critic_summary"]["source_reads"]), 2)
                second_turn = json.loads(model.respond.call_args_list[1].args[0][-1]["content"])
                self.assertEqual(len(second_turn["source_windows"]), 3)
                self.assertIn("not found in snapshot", second_turn["source_windows"][2]["tool_error"])


if __name__ == "__main__":
    unittest.main()
