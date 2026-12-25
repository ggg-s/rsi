"""Offline adversarial cases for self-iteration. All writes stay in temporary trees."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rsi_orchestrator.evolution import release, benchmark_suite, inner_loop, outer_loop, safeguards, self_iterate
from rsi_orchestrator.paths_util import METHODS_BASE


def case(cid, head, positive=True):
    return dict(id=cid, split_group="family-" + head, head_sha=head * 40, base_sha="0" * 40, repo_path="example",
                expected_decision="REQUEST_CHANGES" if positive else "APPROVE",
                ground_truth={"defects": [{"id": "D1", "files": ["a.py"], "lines": [30, 40]}]} if positive else {})


def score(*rows):
    return dict(total_cases=len(rows), cases=list(rows))


def row(cid, *defects):
    return dict(case_id=cid, hit=bool(defects), matched_defect_ids=list(defects), defect_total=3,
                investigation_status="converged", expected_decision="REQUEST_CHANGES",
                actual_decision="REQUEST_CHANGES" if defects else "APPROVE")


class EvolutionSafetyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.live = self.root / "live.json"
        self.live.write_text("[]")
        self.prompt = self.root / safeguards.PROMPTS
        self.prompt.parent.mkdir(parents=True)
        self.prompt.write_text("RULE = 'old'\n")
        self.training = self.root / "development.json"
        self.training.write_text(json.dumps({"regression_pool": [case("development", "1")]}))
        self.holdout = self.root / "sealed.json"
        self.holdout.write_text(json.dumps({"rolling_blind_pool": [case("sealed_qa_002", "2"), case("negative", "3", False)]}))

    def review(self):
        return safeguards.IndependentReview(self.training, self.holdout, self.root, self.live,
                                            provider="chat", model="offline", workers=1)

    def test_disallow_case_and_defect_swaps_even_with_better_aggregate(self):
        for before, after in (
            (score(row("a", "1"), row("b")), score(row("a"), row("b", "2", "3"))),
            (score(row("a", "1")), score(row("a", "2", "3"))),
            (score(row("a")), score(row("other", "1"))),
            (score(row("a")), score(row("a"), row("a", "1"))),
            (score(row("a")), score(row("a"))),
            (score(row("a")), score(dict(row("a", "1"), investigation_status="aborted"))),
        ):
            with self.subTest(before=before, after=after), self.assertRaises(ValueError):
                safeguards.check_retention(before, after, require_gain=True)
        safeguards.check_retention(score(row("a", "1")), score(row("a", "1", "2")), require_gain=True)

    def test_summary_metrics_cannot_override_per_defect_release_checks(self):
        baseline = score(row("a", "1"))
        for item in (row("a", "2", "3"), dict(row("a", "1", "2"), review_status="partial"),
                     dict(row("a", "1", "2"), critic_incomplete=True),
                     dict(row("a", "1", "2"), false_positive=True)):
            candidate = score(item)
            candidate["core_metrics"] = dict(strict_recall=1, retention_rate=1, completion_rate=1, false_positives=0)
            with self.subTest(item=item), self.assertRaises(ValueError):
                safeguards.check_retention(baseline, candidate, require_gain=True)

    def test_renumbering_ambiguity_and_unrelated_reuse(self):
        issue = dict(id="I1", question="cleanup race", phase="decode", evidence=[dict(path="a", start=4)])
        other = dict(issue, question="different cause")
        moved = dict(issue, id="I9")
        self.assertEqual(safeguards.align_issues([issue], [other, moved]), {"I1": moved})
        self.assertEqual(safeguards.align_issues([issue], [other]), {})
        self.assertEqual(safeguards.align_issues([issue], [issue, moved]), {})

    def test_no_location_credit_without_line_coordinates(self):
        self.assertFalse(benchmark_suite._issue_matches_defect(
            {"evidence": [{"path": "a.py"}]}, {"files": ["a.py"], "lines": [20, 40]}))

    def test_forbid_gate_edits_and_executable_prompt_edits(self):
        original = self.prompt.read_text()
        for new in ("RULE = 'new'\nimport sys\n", "RULE = str(1)\n", "RULE = 'PR #1234'\n", "RULE = ''\n"):
            with self.assertRaises(ValueError):
                safeguards.prompt_diff(original, new)
        protected = "rsi-orchestrator/rsi_orchestrator/evolution/benchmark_suite.py"
        forged = f"--- a/{protected}\n+++ b/{protected}\n@@ -1 +1 @@\n-a\n+b\n"
        self.assertFalse(safeguards.check_patch_allowlist(forged, allowlist={protected})["allowed"])
        p = self.root / "edit.patch"
        p.write_text(safeguards.prompt_diff(original, "RULE = 'new'\n") + forged)
        self.assertFalse(self_iterate.validate_worktree_patch(
            self.root, p, enforce_allowlist=False, run_tests=False)["passed"])

    def test_no_unverified_sources_or_loss_of_existing_methods(self):
        proposal = {"method_id": "event_ordering", "refinement": {"id": "track"}}
        for sources in ([], ["verified-run"], ["other"]):
            result = self_iterate.evolve_candidate([dict(proposal, case_ids=sources)], METHODS_BASE,
                                                  self.live, self.root / "candidate", valid_sources={"known"})
            self.assertTrue(result["rejected"])
        original = dict(method_id="m", id="r", steps=["retain"], sources=[{"case_id": "s"}])
        for changes in ([], [dict(original, steps=["discard"])], [dict(original, sources=[])]):
            with self.assertRaises(ValueError):
                safeguards.validate_rules([original], changes)

    def test_renamed_overlap_and_reused_holdout_rejected(self):
        review = self.review()
        review._consume()
        with self.assertRaises(ValueError):
            self.review()._consume()
        self.training.write_text(json.dumps({"regression_pool": [case("renamed", "2")]}))
        with self.assertRaises(ValueError):
            self.review()

    def test_next_release_requires_historical_coverage_even_if_baseline_fluctuates(self):
        review = self.review()
        released = score(row("development", "D1"))
        path, _, data = review.regression_history(released)
        path.write_bytes(data)
        self.review().regression_history(released)
        for candidate in (score(), score(row("development")), score(row("development", "D2"))):
            with self.assertRaises(ValueError):
                self.review().regression_history(candidate)
        self.training.write_text(json.dumps({"regression_pool": [case("development", "4")]}))
        with self.assertRaises(ValueError):
            self.review().regression_history(released)

    def test_modified_suite_and_cached_grades_fail_closed(self):
        reviewer = self.review()
        self.holdout.write_text(self.holdout.read_text() + " ")
        with self.assertRaises(ValueError):
            reviewer.assess(self.root, self.live, self.live, None)
        result = {"scorecard": {}, "progress": {"failed": 0, "skipped_cached": 1}}
        with patch.object(benchmark_suite, "run_suite_batch", return_value=result), self.assertRaises(ValueError):
            self.review().assess(self.root, self.live, self.live, None)

    def test_rollback_if_log_write_fails_or_candidate_changes(self):
        edit = self.root / "change.patch"
        edit.write_text(safeguards.prompt_diff(self.prompt.read_text(), "RULE = 'new'\n"))
        candidate = self.root / "candidate.json"
        candidate.write_text("[1]")
        expected = tuple(map(safeguards.digest, (self.live, candidate, self.prompt, edit)))
        with self.assertRaises(OSError):
            release._commit({self.live: candidate.read_bytes(), self.prompt: b"changed"}, self.root, {})
        self.assertEqual(self.prompt.read_text(), "RULE = 'old'\n")
        self.assertEqual(self.live.read_text(), "[]")
        candidate.write_text("[2]")
        with self.assertRaises(ValueError):
            release.publish(self.root, self.live, candidate, edit, expected, None,
                            {"tests_ok": True, "decision": "promoted"}, review=self.review(), retention=None)

    def test_unavailable_or_inconclusive_verification_never_converges(self):
        report = self.root / "report.json"
        report.write_text('{"investigation_status":"converged"}')
        manifest = self.root / "manifest.tsv"
        manifest.write_text("finding\tverdict\nI1\tUNREACHABLE\n")
        repro = dict(manifest=str(manifest), verified_report=str(report), confirmed_ids=[], refuted_ids=[],
                     unreachable_ids=["I1"], inconclusive_ids=[], results=[])
        for outcome, reason in (({"env_down": True}, "verification_environment_down"),
                                (repro, "verification_inconclusive")):
            with patch.object(inner_loop, "verify_report", return_value=outcome) as verify:
                result = inner_loop.run_inner_loop(target_repo=self.root, work_dir=self.root / reason,
                                                    analyzer=lambda *_: report, methods_store=self.live)
                self.assertFalse(result["converged"])
                self.assertEqual(result["stop_reason"], reason)
                self.assertFalse(verify.call_args.kwargs["register_probes"])

    def run_outer(self, *, generalizes, working_store=None):
        # Real CLI subprocesses, fresh copies, real grading, publication and log.
        # Only the analyzer's response and expensive recursive component tests are simulated.
        entry = self.root / "rsi-analysis/main.py"
        entry.write_text("""
import json, sys
from pathlib import Path
methods = json.loads(Path(sys.argv[sys.argv.index('--methods-store') + 1]).read_text())
ref = sys.argv[sys.argv.index('--ref') + 1][0]
found = bool(methods) and ref in %r
print(json.dumps(dict(investigation_status='converged', review_status='complete',
    comparison=dict(target_commit=ref * 40, requested_commit='0' * 40),
    pr_verdict=dict(decision='REQUEST_CHANGES' if found else 'APPROVE'),
    issues=[dict(id='I1', status='supported', evidence=[dict(path='a.py', start=30)])] if found else [])))
""" % ("12" if generalizes else "1"))
        def propose(packet, previous):
            self.assertNotIn("sealed_qa_002", json.dumps(packet))
            return [dict(method_id="event_ordering", case_ids=["development"], refinement=dict(
                id="retain_queue_owner", phases=["decode"], when="Queued work outlives its owner",
                steps=["Trace ownership until completion"], countercheck="Check for a fence",
                example="The queue releases a buffer before a callback completes"))]
        with patch.object(self_iterate, "_run_component_tests", return_value=subprocess.CompletedProcess([], 0)):
            return outer_loop.run_goal_driven_outer_loop(
                suite_path=self.training, holdout_suite=self.holdout, work_dir=self.root / "run",
                repo_root=self.root, methods_store=self.live, log_path=self.root / "log.jsonl",
                decider=lambda _: dict(strategy="RULE_EVOLVE", promotion_mode="IMMEDIATE"),
                provider="chat", rule_proposer=propose, workers=1, working_store=working_store)

    def daily_pool(self):
        pool = self.root / "working.json"
        pool.write_text(json.dumps([dict(
            method_id="event_ordering", id="daily", phases=["decode"], when="Work is queued",
            steps=["Trace callbacks"], countercheck="Check for a fence", example="Pending read",
            sources=[{"case_id": "development"}])]))
        return pool

    def test_working_pool_consumes_one_review_and_clears_only_after_publication(self):
        pool = self.daily_pool()
        result = self.run_outer(generalizes=True, working_store=pool)
        self.assertEqual(result["working_pool_audit"]["status"], "promoted_to_official", result)
        self.assertEqual(result["promoted_generations"], [1])
        self.assertEqual(result["generations_attempted"], 0)
        self.assertTrue(result["goal_achieved"])
        self.assertEqual(json.loads(pool.read_text()), [])
        self.assertEqual(json.loads(self.live.read_text())[0]["id"], "daily")

    def test_working_pool_rejects_swaps_but_preserves_incomplete_evaluations(self):
        pool = self.root / "working.json"
        for complete in (False, True):
            pool.write_text('[{"id":"daily","method_id":"event_ordering"}]')
            def run(store, out, edit):
                rows = [row("a", "x"), row("b")] if store == self.live else [row("a"), row("b", "x")]
                return {"scorecard": dict(score(*rows), recall=0.5, false_positives=0,
                                          complete_selection=complete)}
            result = outer_loop.run_goal_driven_outer_loop(
                suite_path=self.training, work_dir=self.root / str(complete), repo_root=self.root,
                methods_store=self.live, working_store=pool, suite_runner=run, provider="chat",
                decider=lambda _: {"strategy": "NO_OP"})
            self.assertEqual(result["working_pool_audit"]["status"],
                             "pruned_on_regression" if complete else "deferred")
            self.assertEqual(bool(json.loads(pool.read_text())), not complete)

    def test_working_pool_failed_holdout_preserves_candidate_and_stops(self):
        pool = self.daily_pool()
        result = self.run_outer(generalizes=False, working_store=pool)
        self.assertEqual(result["stop_reason"], "holdout_rejected")
        self.assertEqual(result["generations_attempted"], 0)
        self.assertFalse(result["promoted_generations"])
        self.assertEqual(json.loads(pool.read_text())[0]["id"], "daily")
        self.assertEqual(self.live.read_text(), "[]")

    def test_rules_are_regraded_before_sealed_cases_and_must_reproduce(self):
        original = benchmark_suite.run_suite_batch
        def unstable(suite, **kwargs):
            result = original(suite, **kwargs)
            if suite == self.training and kwargs["out_dir"].name == "candidate":
                result["scorecard"]["cases"][0].update(hit=False, matched_defect_ids=[])
            return result
        with patch.object(benchmark_suite, "run_suite_batch", side_effect=unstable) as replay:
            result = self.run_outer(generalizes=True)
        self.assertEqual(replay.call_count, 2)
        self.assertFalse(result["promoted_generations"])
        self.assertEqual(self.live.read_text(), "[]")
        self.assertEqual((self.root / "holdout_consumed.jsonl").read_text(), "")

    def test_missing_pr_family_is_not_an_independent_split(self):
        training = case("development", "1")
        training.pop("split_group")
        self.training.write_text(json.dumps({"regression_pool": [training]}))
        with self.assertRaisesRegex(ValueError, "split group"):
            self.review()

    def test_heldout_gain_publishes_once(self):
        result = self.run_outer(generalizes=True)
        self.assertEqual(result["promoted_generations"], [1], result)
        self.assertEqual(json.loads(self.live.read_text())[0]["id"], "retain_queue_owner")
        history = json.loads(self.review().history.read_text())
        self.assertEqual(history["development"]["defects"], ["D1"])
        self.assertNotIn("sealed_qa_002", (self.root / "log.jsonl").read_text())

    def test_training_only_gain_rejected_without_second_attempt(self):
        result = self.run_outer(generalizes=False)
        self.assertEqual(result["stop_reason"], "holdout_rejected")
        self.assertEqual(result["generations_attempted"], 1)
        self.assertEqual(self.live.read_text(), "[]")
        self.assertNotIn("sealed_qa_002", json.dumps(result))
