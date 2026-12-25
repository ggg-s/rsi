import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rsi_orchestrator.evolution import pr_diff_eval as exam
from rsi_orchestrator.evolution import safeguards as guard, benchmark_suite as bench
from rsi_orchestrator.verification import auto_repro


class ReleaseRegressionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_pinned_blind_snapshot_never_runs_current_tree(self):
        repo = self.root / "repo"
        repo.mkdir()
        def git(*args):
            return subprocess.check_output(["git", "-C", str(repo), "-c", "user.name=Test",
                    "-c", "user.email=test@example.org", *args], text=True).strip()
        git("init", "-q")
        file = repo / "cache.py"
        file.write_text("n=1")
        git("add", ".")
        git("commit", "-qm", "original")
        first = git("rev-parse", "HEAD")
        file.write_text("n=2")
        git("commit", "-qam", "second")
        second = git("rev-parse", "HEAD")
        file.write_text("n=3")
        report = self.root / "report.json"
        report.write_text(json.dumps(dict(commit=first, issues=[])))
        out = self.root / "run"
        summary = auto_repro.verify_report(report_path=report, target_repo=repo, out_dir=out, executor="local")
        self.assertEqual(summary["verification_commit"], first)
        self.assertEqual(next(out.glob("_pr_snapshot_*/cache.py")).read_text(), "n=1")
        self.assertEqual(file.read_text(), "n=3")
        for head in (second, "0" * 40):
            with self.assertRaises(ValueError):
                auto_repro._verification_snapshot(dict(commit=first), repo, out, head)
        real = subprocess.run
        with patch.object(auto_repro.subprocess, "run") as run:
            def archive_fails(cmd, **kwargs):
                if "archive" in cmd:
                    raise subprocess.CalledProcessError(1, cmd)
                return real(cmd, **kwargs)
            run.side_effect = archive_fails
            with self.assertRaises(subprocess.CalledProcessError):
                auto_repro._verification_snapshot(dict(commit=first), repo, out, None)

    def test_holdout_rejects_previous_development_in_both_directions(self):
        store = self.root / "live.json"
        case = dict(id="old", head_sha="a"*40, split_group="Cache")
        guard.record_development(store, [case])
        for changed in (dict(case, id="other"), dict(case, id="third", head_sha="b"*40, split_group=" CACHE ")):
            with self.assertRaisesRegex(ValueError, "development"):
                guard._record_exposure(store, guard._exposures([changed]), sealed=True)
        fresh = dict(id="new", head_sha="c"*40, split_group="API")
        guard._record_exposure(store, guard._exposures([fresh]), sealed=True)
        with self.assertRaisesRegex(ValueError, "consumed"):
            guard.record_development(store, [fresh])

    def test_partial_duplicate_downgrade_and_wrong_revision_do_not_earn_credit(self):
        case = dict(id="p", head_sha="a"*40, base_sha="b"*40, ground_truth={"overlap_files": ["cache.py"]})
        issue = dict(id="I", status="supported", evidence=[dict(path="cache.py")])
        report = dict(issues=[issue], investigation_status="converged", review_status="complete",
                      comparison=dict(target_commit=case["head_sha"], requested_commit=case["base_sha"]),
                      pr_verdict={"decision": "REQUEST_CHANGES"})
        grade = bench.grade_case_report(report, case)
        self.assertTrue(grade["pinned_review"])
        for change in (dict(review_status="partial"), dict(commit="c"*40),
                       dict(critic_summary={"unreviewed": 1}), dict(analysis_stats={"controller_errors": 1})):
            with self.assertRaises(ValueError):
                guard.check_retention(dict(total_cases=1, cases=[grade]),
                                      dict(total_cases=1, cases=[bench.grade_case_report(dict(report, **change), case)]))
        for status in ("DUPLICATE", "DOWNGRADE_NEEDS_VERIFY"):
            issue["critic_review"] = {"verdict": status}
            self.assertFalse(bench.grade_case_report(report, case)["hit"])

    def test_strict_evidence_cannot_mix_issues_or_basenames(self):
        case = {"target_file": "src/cache.py"}
        report = {"pr_verdict": {"decision": "REQUEST_CHANGES"}}
        def issue(i, path, attr):
            return dict(id=i, evidence=[dict(path=path)], attribution=attr, status="supported")
        findings = [issue("A", "src/cache.py", "pre_existing"), issue("B", "other/cache.py", "introduced_by_pr")]
        self.assertFalse(exam._check_strict_gates(case, report, findings, ["A", "B"])["strict_hit"])
        findings[0]["attribution"] = "introduced_by_pr"
        self.assertTrue(exam._check_strict_gates(case, report, findings, ["A"])["strict_hit"])

    def test_single_run_accounting_is_separate_from_retries_and_audits(self):
        import contextlib
        import io
        import sys

        cases = [dict(id="case-" + k, repo="vllm", label=label, intro_sha=k * 40, base_sha=k * 40 + "~1")
                 for k, label in (("1", "positive"), ("2", "negative"))]
        suite = self.root / "suite.json"
        suite.write_text(json.dumps({"cases": cases}))
        store = self.root / "learned.json"
        store.write_text("[]")
        def run(case, **options):
            if case["label"] == "positive":
                return dict(case, failure_mode="TEST", outcome="STRICT_HIT", strict_hit=True,
                            semantic_hit=True, extra_audits=[], duration_s=0)
            return dict(case, failure_mode="TEST", outcome="FP", extra_audits=[], duration_s=0)
        def main(name, *more):
            args = ["exam", "--suite", str(suite), "--out-dir", str(self.root / name),
                    "--methods-store", str(store), *more]
            with patch.object(sys, "argv", args), contextlib.redirect_stdout(io.StringIO()):
                code = exam.main()
            return code, json.loads((self.root / name / "scorecard.json").read_text())
        with patch.object(exam, "_run_one_case", side_effect=run):
            code, card = main("all")
            self.assertEqual(code, 0)
            self.assertTrue(card["complete_full_run"])
            self.assertEqual(card["core_metrics"], dict(strict_recall=1.0, false_positives=1,
                                                        retention_rate=None, completion_rate=1.0))
            _, second = main("second", "--baseline-scorecard", str(self.root / "all" / "scorecard.json"))
            self.assertEqual(second["core_metrics"]["retention_rate"], 1.0)
            self.assertEqual(card["negative"]["fp"], 1)
            self.assertEqual(card["extra_issues"]["false_positives"], 0)
            with self.assertRaisesRegex(ValueError, "fresh"):
                main("all")
            self.assertEqual(main("all", "--resume")[0], 0)
            with self.assertRaisesRegex(ValueError, "identical"):
                main("all", "--resume", "--case-ids", "case-1")
            with self.assertRaisesRegex(ValueError, "identical"):
                main("all", "--resume", "--model", "different")
            _, subset = main("part", "--case-ids", "case-1")
            self.assertFalse(subset["complete_full_run"])
            self.assertIsNone(subset["core_metrics"]["false_positives"])
            self.assertIsNone(exam._retention_rate(subset, card))
        def partial(case, **options):
            return dict(run(case), review_status="partial" if case["label"] == "positive" else "complete")
        with patch.object(exam, "_run_one_case", side_effect=partial):
            code, incomplete = main("partial")
            self.assertNotEqual(code, 0)
            self.assertFalse(incomplete["complete_full_run"])
            self.assertEqual(incomplete["core_metrics"]["completion_rate"], 0.5)
            self.assertIsNone(exam._retention_rate(incomplete, card))
        with patch.object(exam, "_run_one_case", side_effect=ValueError("offline")):
            code, card = main("bad")
            self.assertNotEqual(code, 0)
            self.assertFalse(card["complete_full_run"])

    def test_outer_eval_does_not_claim_a_partial_pr_diff_run_met_the_goal(self):
        from contextlib import nullcontext
        from rsi_orchestrator.evolution import outer_loop
        suite = self.root / "suite.json"
        suite.write_text(json.dumps({"cases": [{"id": "A", "intro_sha": "1" * 40}]}))
        for selected in (True, False):
            card = dict(complete_selection=selected, complete_full_run=False, recall=1, false_positives=0,
                        core_metrics={"completion_rate": float(selected)})
            with patch.object(guard, "analysis_copy", return_value=nullcontext(self.root)), \
                 patch.object(exam, "run_pr_diff_suite", return_value=card) as run:
                summary = outer_loop.run_goal_driven_outer_loop(
                    suite_path=suite, work_dir=self.root / str(selected), eval_only=True,
                    baseline_scorecard=self.root / "before.json")
                self.assertEqual(run.call_args.kwargs["baseline_scorecard"], self.root / "before.json")
                self.assertFalse(summary["goal_achieved"])
                self.assertEqual(summary["core_metrics"], card["core_metrics"])
                self.assertEqual(summary["stop_reason"], "eval_only_completed" if selected else "eval_only_incomplete")

            card["cases"] = [dict(id="A", label="positive", outcome="STRICT_HIT",
                                  runtime_only=True, review_status="partial", mock_verify_status="env_down")]
            with patch.object(guard, "analysis_copy", return_value=nullcontext(self.root)), \
                 patch.object(exam, "run_pr_diff_suite", return_value=card):
                evolution = outer_loop.run_goal_driven_outer_loop(
                    suite_path=suite, work_dir=self.root / f"evolve-{selected}", provider="chat",
                    decider=lambda _: {"strategy": "NO_OP"})
            self.assertFalse(evolution["goal_achieved"])
            self.assertEqual(evolution["stop_reason"], "llm_decided_no_op")

    def test_retention_uses_strict_identities_and_comparable_runs_only(self):
        inputs = dict(suite_sha256="suite", grader_sha256="grader", judge="judge", verify_mock=False,
                      model="codex:model", reasoning_effort="medium", upstream="up", upstream_head="a"*40,
                      max_turns=0, audit_extras=True, methods_sha256="methods", workers=2,
                      executor="auto", remote_mock=None)
        def score(hits):
            return dict(complete_selection=True, inputs=inputs, cases=[
                dict(id=k, repo="vllm", label="positive", strict_hit=k in hits, semantic_hit=True,
                     outcome="STRICT_HIT" if k in hits else "SEMANTIC_ONLY") for k in "ABC"])
        base, candidate = score("AB"), score("BC")
        self.assertEqual(exam._retention_rate(candidate, base), 0.5)
        self.assertIsNone(exam._retention_rate(candidate, score("")))
        for key, value in (("judge", "other"), ("model", "other"), ("reasoning_effort", "high"),
                           ("max_turns", 100), ("upstream", "other"), ("upstream_head", "b"*40),
                           ("verify_mock", True), ("methods_sha256", "other"), ("workers", 5)):
            with self.subTest(key=key):
                self.assertIsNone(exam._retention_rate(candidate, dict(base, inputs={**inputs, key: value})))
        candidate["cases"][0]["critic_status"] = "partial"
        self.assertIsNone(exam._retention_rate(candidate, base))

    def test_untrusted_static_flag_and_mixed_evidence_do_not_excuse_false_positive(self):
        case = dict(id="neg", expected_decision="APPROVE")
        issue = dict(id="I", status="supported", verified_real_bug=True)
        report = dict(pr_verdict={"decision": "REQUEST_CHANGES"}, issues=[issue])
        self.assertTrue(bench.grade_case_report(report, case)["false_positive"])
        issue["runtime_verdict"] = "CONFIRMED"
        report["issues"].append(dict(id="J", status="supported"))
        self.assertTrue(bench.grade_case_report(report, case)["false_positive"])

    def test_rule_cannot_embed_pr_answers(self):
        for token in ("PRDIFF-16", "PR #123", "f" * 40):
            with self.assertRaisesRegex(ValueError, "Case-specific"):
                guard.validate_rules([], [dict(method_id="event_ordering", id="foo", when=token,
                                               sources=[dict(case_id="dev")])])

    def test_phase_and_upstream_regression_cannot_be_offset_by_gain(self):
        row = dict(case_id="p", investigation_status="converged", hit=False, actual_decision="APPROVE",
                   expected_decision="REQUEST_CHANGES", matched_defect_ids=[], defect_total=1,
                   upstream_commit="a", reviewed_phases=["decode", "prefill"])
        improved = dict(row, hit=True, actual_decision="REQUEST_CHANGES", matched_defect_ids=["D1"])
        for change in (dict(upstream_commit="b"), dict(reviewed_phases=["prefill"])):
            with self.assertRaises(ValueError):
                guard.check_retention(dict(total_cases=1, cases=[row]),
                                      dict(total_cases=1, cases=[dict(improved, **change)]), require_gain=True)

    def _grade_fixture(self, *, label="positive", changes=None, issue_changes=None, verify=False):
        sha = "a" * 40
        case = dict(id="sample", intro_sha=sha, base_sha=sha+"~1", repo="sglang", label=label, target_file="op.py")
        issue = dict(id="A", status="supported", attribution="introduced_by_pr", question="consumer budget",
                     evidence=[dict(path="op.py", repo="target", start=1, end=2)])
        issue.update(issue_changes or {})
        report = dict(commit=sha, snapshots={"target": sha}, investigation_status="converged",
                      review_status="complete", comparison=dict(target_commit=sha, requested_ref=sha+"~1"),
                      pr_verdict=dict(decision="REQUEST_CHANGES", blocking_issue_ids=["A"]),
                      coverage=[dict(phase="decode", status="checked")], issues=[issue])
        report.update(changes or {})
        proc = subprocess.CompletedProcess([], 0, stdout=json.dumps(report), stderr="")
        with patch.object(exam, "_ensure_clean_intro_commit"), patch.object(exam.subprocess, "run", return_value=proc), \
             patch.object(auto_repro, "verify_report", return_value={"confirmed_ids": []}) as mock:
            result = exam._run_one_case(case, clean_cache_root=self.root, full_cache_root=self.root,
                out_dir=self.root/"out", provider="chat", model_name="fixture", max_turns=0,
                upstream_vllm=None, judge_gt=lambda c,r,a: {"verdict":"SAME_MECHANISM","matched_issue_ids":["A"]},
                audit_extra=None, audit_extras_enabled=False, methods_store=self.root/"m.json", verify_mock=verify)
            if verify:
                mock.assert_called_once()
        return result

    def test_pr_diff_default_has_no_fixed_deadline_and_resumes_checkpoint(self):
        def run(resume):
            proc = subprocess.CompletedProcess([], 1, "", "test")
            with patch.object(exam, "_ensure_clean_intro_commit"), patch.object(
                    exam.subprocess, "run", return_value=proc) as launch:
                exam._run_one_case(dict(id="p", repo="vllm", label="positive", intro_sha="a"*40, base_sha="x"),
                    clean_cache_root=self.root, full_cache_root=self.root, out_dir=self.root,
                    provider="codex", model_name="fixture", max_turns=0, upstream_vllm=None,
                    judge_gt=None, audit_extra=None, audit_extras_enabled=False, methods_store=self.root/"m.json",
                    resume=resume)
                self.assertIsNone(launch.call_args.kwargs.get("timeout"))
                return launch.call_args.args[0]
        cmd = run(False)
        for flag in ("--max-turns", "--max-seconds", "--resume"):
            self.assertNotIn(flag, cmd)
        Path(cmd[cmd.index("--checkpoint") + 1]).touch()
        self.assertIn("--resume", run(True))

    def test_partial_sibling_or_unrelated_format_error_keeps_hit_but_not_completion(self):
        for status in ("converged", "interrupted", "partial"):
            with self.subTest(status=status):
                result = self._grade_fixture(changes=dict(investigation_status=status, review_status="partial",
                    pending_corrections=[dict(id="B", kind="issues", record="truncated")]), verify=True)
                self.assertEqual(result["outcome"], "STRICT_HIT")
                self.assertEqual(result["mock_verify_status"], "ok")
                self.assertFalse(exam._case_complete(result))
        disputed = self._grade_fixture(changes=dict(pending_corrections=[dict(id="A", kind="issues")]))
        self.assertNotEqual(disputed["outcome"], "STRICT_HIT")
        self.assertEqual(self._grade_fixture(changes=dict(commit="b"*40))["outcome"], "ERROR")

    def test_transport_interruption_preserves_independent_evidence_only(self):
        failure = dict(investigation_status="interrupted", analysis_stats=dict(transport_errors=4))
        partial = self._grade_fixture(changes=failure)
        self.assertEqual(partial["outcome"], "STRICT_HIT")
        self.assertFalse(exam._case_complete(partial))
        empty = self._grade_fixture(changes=dict(failure, issues=[]))
        self.assertEqual(empty["outcome"], "ERROR")
        disputed = self._grade_fixture(issue_changes={"countercheck": {"outcome": "unresolved"}})
        self.assertNotEqual(disputed["outcome"], "STRICT_HIT")

    def test_critic_status_applies_to_same_issue_and_negative_even_with_stale_verdict(self):
        downgraded = dict(critic_review={"verdict":"DOWNGRADE_NEEDS_VERIFY"}, effective_status="open")
        result = self._grade_fixture(label="negative", issue_changes=downgraded, verify=True)
        self.assertEqual(result["fp_issue_ids"], [])
        self.assertEqual(result["outcome"], "NEEDS_VERIFY")
        self.assertEqual(self._grade_fixture(issue_changes=downgraded)["outcome"], "SEMANTIC_ONLY")
        self.assertEqual(self._grade_fixture(issue_changes={"effective_status":"open"})["outcome"], "SEMANTIC_ONLY")
        case = {"target_file":"op.py"}
        issue = dict(id="A", status="supported", evidence=[{"path":"op.py"}], attribution="introduced_by_pr",
                     runtime_verdict="CONFIRMED", **downgraded)
        other = dict(id="B", status="supported", attribution="introduced_by_pr", evidence=[{"path":"op.py"}])
        report = {"pr_verdict":{"decision":"REQUEST_CHANGES"}}
        self.assertFalse(exam._check_strict_gates(case, report, [issue,other], ["A"])["strict_hit"])
        issue["verified_real_bug"] = True
        self.assertTrue(exam._check_strict_gates(case, report, [issue], ["A"])["strict_hit"])
        issue["effective_status"] = "duplicate"
        self.assertFalse(exam._check_strict_gates(case, report, [issue], ["A"])["strict_hit"])

    def test_runtime_only_counts_as_executed_not_as_fully_reviewed(self):
        runtime = dict(status="blocked", blocker=dict(kind="runtime_evidence"))
        result = self._grade_fixture(label="negative", changes=dict(review_status="partial"), issue_changes=runtime)
        self.assertTrue(exam._case_complete(result))
        self.assertEqual(result["review_status"], "partial")
        self.assertEqual(result["outcome"], "NEEDS_VERIFY")
        for key, value in (("coverage", [{"status":"unexamined"}]), ("pr_sharding", {"unread_changed_paths":["x"]}),
                           ("pending_corrections", [{"kind":"issues", "id":"B"}])):
            bad = self._grade_fixture(changes={"review_status":"partial", key:value}, issue_changes=runtime)
            self.assertFalse(exam._case_complete(bad))
        self.assertFalse(exam._case_complete(dict(result, mock_verify_status="error")))

    def test_long_snapshot_names_and_unc_prefix_preserve_containment(self):
        import io, tarfile
        import shutil
        from rsi_mock.pr_mock_e2e import _extended_windows_path as prefix, snapshot_path
        self.assertEqual(prefix(r"C:\tmp\snapshot"), "\\\\?\\C:\\tmp\\snapshot")
        self.assertEqual(prefix(r"\\server\share\snapshot"), "\\\\?\\UNC\\server\\share\\snapshot")
        self.assertEqual(prefix(prefix(r"C:\tmp")), prefix(r"C:\tmp"))
        def archive(name):
            stream = io.BytesIO()
            with tarfile.open(fileobj=stream, mode="w") as tf:
                info = tarfile.TarInfo(name)
                info.size = 2
                tf.addfile(info,io.BytesIO(b"{}"))
            stream.seek(0)
            return stream
        dest = self.root/"snapshot"
        dest.mkdir()
        dest = snapshot_path(dest)
        self.addCleanup(shutil.rmtree, dest)
        name = "python/sglang/" + "triton-configs/"*10 + "x"*150 + ".json"
        auto_repro._extract_git_tar_archive(archive(name), dest)
        self.assertEqual((dest/name).read_bytes(), b"{}")
        with self.assertRaises(ValueError):
            auto_repro._extract_git_tar_archive(archive("../escape"), dest)

    def test_converged_partial_report_with_blocked_issue_is_graded_not_errored(self):
        sha = "a" * 40
        base = sha + "~1"
        case = {"id": "PRDIFF-03", "repo": "vllm-ascend", "label": "positive", "failure_mode": "CRASH",
                "intro_sha": sha, "base_sha": base, "target_file": "vllm_ascend/runner.py"}
        fake_report = {
            "commit": sha,
            "snapshots": {"target": sha},
            "investigation_status": "converged",
            "review_status": "partial",
            "comparison": {"target_commit": sha, "requested_ref": base},
            "pr_verdict": {"decision": "NEEDS_DYNAMIC_VERIFY"},
            "issues": [
                {"id": "B1", "status": "blocked", "question": "missing upstream GPUModelRunner",
                 "blocker": {"kind": "missing_source"}}
            ],
        }
        proc = subprocess.CompletedProcess(args=["main.py"], returncode=0, stdout=json.dumps(fake_report), stderr="")
        with patch.object(exam, "_ensure_clean_intro_commit"), \
                patch.object(exam.subprocess, "run", return_value=proc):
            res = exam._run_one_case(
                case, clean_cache_root=self.root, full_cache_root=self.root, out_dir=self.root / "out1",
                provider="chat", model_name="m", max_turns=5, upstream_vllm=None,
                judge_gt=lambda c, r, act: {"verdict": "OTHER_DEFECT", "matched_issue_ids": []},
                audit_extra=lambda c, r, i: {"verdict": "PLAUSIBLE_EDGE_CASE"},
                audit_extras_enabled=False, methods_store=self.root / "m.json",
            )
        self.assertEqual(res["outcome"], "NEEDS_VERIFY")
        self.assertEqual(res["blocked_count"], 1)

    def test_verify_mock_error_is_surfaced_and_reasoning_effort_is_forwarded(self):
        sha = "b" * 40
        base = sha + "~1"
        case = {"id": "PRDIFF-09", "repo": "vllm", "label": "positive", "failure_mode": "CRASH",
                "intro_sha": sha, "base_sha": base, "target_file": "vllm/runner.py"}
        fake_report = {
            "commit": sha,
            "snapshots": {"target": sha},
            "investigation_status": "converged",
            "review_status": "partial",
            "comparison": {"target_commit": sha, "requested_ref": base},
            "pr_verdict": {"decision": "NEEDS_DYNAMIC_VERIFY"},
            "issues": [
                {"id": "B1", "status": "blocked", "question": "runtime check needed",
                 "blocker": {"kind": "runtime_evidence"}}
            ],
        }
        proc = subprocess.CompletedProcess(args=["main.py"], returncode=0, stdout=json.dumps(fake_report), stderr="")
        captured_kwargs = {}

        def failing_verify_report(**kwargs):
            captured_kwargs.update(kwargs)
            raise RuntimeError("mock container unreachable")

        with patch.object(exam, "_ensure_clean_intro_commit"), \
                patch.object(exam.subprocess, "run", return_value=proc), \
                patch("rsi_orchestrator.verification.auto_repro.verify_report", side_effect=failing_verify_report):
            res = exam._run_one_case(
                case, clean_cache_root=self.root, full_cache_root=self.root, out_dir=self.root / "out_mock_err",
                provider="chat", model_name="deepseek-flash", max_turns=5, upstream_vllm=None,
                judge_gt=lambda c, r, act: {"verdict": "OTHER_DEFECT", "matched_issue_ids": []},
                audit_extra=lambda c, r, i: {"verdict": "PLAUSIBLE_EDGE_CASE"},
                audit_extras_enabled=False, methods_store=self.root / "m.json",
                verify_mock=True, reasoning_effort="high",
            )
        self.assertEqual(captured_kwargs.get("reasoning_effort"), "high")
        self.assertEqual(res["mock_verify_status"], "error")
        self.assertIn("mock container unreachable", res["mock_verify_error"])

        # Missing attribution in verified_report must NOT be auto-backfilled to introduced_by_pr
        v_rep_path = self.root / "unattributed_verified.json"
        v_rep_path.write_text(json.dumps({
            **fake_report,
            "review_status": "complete",
            "issues": [
                {"id": "B1", "status": "supported", "question": "runtime check needed",
                 "evidence": [{"path": "vllm/runner.py", "repo": "target"}]}
            ],
        }), encoding="utf-8")

        def unattributed_verify_report(**kwargs):
            return {
                "verified_report": str(v_rep_path),
                "confirmed_ids": ["B1"],
                "refuted_ids": [],
                "unreachable_ids": [],
                "inconclusive_ids": [],
            }

        with patch.object(exam, "_ensure_clean_intro_commit"), \
                patch.object(exam.subprocess, "run", return_value=proc), \
                patch("rsi_orchestrator.verification.auto_repro.verify_report", side_effect=unattributed_verify_report):
            res2 = exam._run_one_case(
                case, clean_cache_root=self.root, full_cache_root=self.root, out_dir=self.root / "out_no_backfill",
                provider="chat", model_name="deepseek-flash", max_turns=5, upstream_vllm=None,
                judge_gt=lambda c, r, act: {"verdict": "SAME_MECHANISM", "matched_issue_ids": ["B1"]},
                audit_extra=lambda c, r, i: {"verdict": "PLAUSIBLE_EDGE_CASE"},
                audit_extras_enabled=False, methods_store=self.root / "m.json",
                verify_mock=True,
            )
        self.assertTrue(res2["semantic_hit"])
        self.assertFalse(res2["strict_hit"])
        self.assertFalse(res2["strict_gates"]["attribution_ok"])
        self.assertEqual(res2["mock_repro_summary"].get("missing_attribution_ids"), ["B1"])

    def test_incomplete_critic_does_not_discard_converged_pr_diff_case_as_error(self):
        sha = "d" * 40
        base = sha + "~1"
        case = {"id": "PRDIFF-10", "repo": "vllm", "label": "positive", "failure_mode": "CRASH",
                "intro_sha": sha, "base_sha": base, "target_file": "vllm/runner.py"}
        fake_report = {
            "commit": sha,
            "snapshots": {"target": sha},
            "investigation_status": "converged",
            "critic_status": "partial",
            "review_status": "partial",
            "critic_summary": {"error": "Invalid Critic source request", "unreviewed": 1},
            "comparison": {"target_commit": sha, "requested_ref": base},
            "pr_verdict": {"decision": "REQUEST_CHANGES", "blocking_issue_ids": ["I1"]},
            "issues": [
                {"id": "I1", "status": "supported", "attribution": "introduced_by_pr",
                 "question": "crash on unmasked slot",
                 "critic_review": {"verdict": "DOWNGRADE_NEEDS_VERIFY", "reason": "Review incomplete", "incomplete": True},
                 "evidence": [{"path": "vllm/runner.py", "repo": "target", "start": 10, "end": 18}]},
            ],
        }
        proc = subprocess.CompletedProcess(args=["main.py"], returncode=0, stdout=json.dumps(fake_report), stderr="")
        with patch.object(exam, "_ensure_clean_intro_commit"), \
                patch.object(exam.subprocess, "run", return_value=proc):
            res = exam._run_one_case(
                case, clean_cache_root=self.root, full_cache_root=self.root, out_dir=self.root / "out_critic_inc",
                provider="chat", model_name="deepseek-flash", max_turns=5, upstream_vllm=None,
                judge_gt=lambda c, r, act: {"verdict": "SAME_MECHANISM", "matched_issue_ids": ["I1"]},
                audit_extra=lambda c, r, i: {"verdict": "PLAUSIBLE_EDGE_CASE"},
                audit_extras_enabled=False, methods_store=self.root / "m.json",
            )
        # A matched mechanism survives, but the incomplete Critic did not approve it.
        self.assertEqual(res["outcome"], "SEMANTIC_ONLY")
        self.assertFalse(res["strict_hit"])
        self.assertFalse(exam._case_complete(res))
        self.assertEqual(res["critic_status"], "partial")
        self.assertIn("Invalid Critic source request", res["critic_error"])


