"""Unit tests for the complete RSI outer loop (benchmark_suite.py + self_iterate.py)."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from benchmark_suite import grade_case_report, summarize_suite_grades, verify_causal_pair
from self_iterate import diagnose_runs, evaluate_gate, validate_worktree_patch


class RSIClosedLoopTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.methods_base = Path(__file__).with_name("methods.json")

    def test_verify_causal_pair_rejects_inverted_timeline_and_no_overlap(self):
        # Inverted timeline (like #20856 created 12 days BEFORE #21949) must be rejected
        bad_time = verify_causal_pair(
            {"merged": True, "created_at": "2026-11-16T04:00:00Z", "merged_at": "2026-11-17T13:00:00Z"},
            {"title": "[BugFix] old fix", "created_at": "2026-11-04T03:00:00Z", "merged_at": "2026-11-24T03:00:00Z"},
            ["pkg/a.py"],
            ["pkg/a.py"],
        )
        self.assertFalse(bad_time["valid"])
        self.assertIn("temporal_order_violated_created_at", bad_time["reasons"])

        # No production file overlap (only tests overlap) must be rejected
        no_overlap = verify_causal_pair(
            {"merged": True, "created_at": "2026-11-01T00:00:00Z", "merged_at": "2026-11-02T00:00:00Z"},
            {"title": "[BugFix] unrelated", "created_at": "2026-11-05T00:00:00Z", "merged_at": "2026-11-06T00:00:00Z"},
            ["pkg/a.py", "tests/test_a.py"],
            ["pkg/b.py", "tests/test_a.py"],
        )
        self.assertFalse(no_overlap["valid"])
        self.assertIn("no_production_file_overlap", no_overlap["reasons"])

        # True causal pair passes
        good = verify_causal_pair(
            {"merged": True, "created_at": "2026-11-01T00:00:00Z", "merged_at": "2026-11-02T00:00:00Z"},
            {"title": "[BugFix] fix a", "created_at": "2026-11-05T00:00:00Z", "merged_at": "2026-11-06T00:00:00Z"},
            ["pkg/a.py", "tests/test_a.py"],
            ["pkg/a.py"],
        )
        self.assertTrue(good["valid"])
        self.assertEqual(good["overlap_files"], ["pkg/a.py"])

    def test_strict_grading_and_diagnose_runs_clusters_protocol_flow_and_method_gaps(self):
        pos_case = {
            "id": "pr-100",
            "kind": "pr_positive",
            "expected_decision": "REQUEST_CHANGES",
            "ground_truth": {"overlap_files": ["pkg/sched.py"], "is_revert": False},
        }
        neg_case = {
            "id": "pr-200-clean",
            "kind": "pr_negative",
            "expected_decision": "APPROVE",
            "ground_truth": {"prod_files": ["pkg/clean.py"]},
        }

        rep_miss = {
            "investigation_status": "interrupted",
            "interruption_reason": "no_new_state_or_tool_requests",
            "model_rounds": 21,
            "analysis_stats": {"controller_errors": 6, "current_run_repair_calls": 2},
            "issue_summary": {"open": 1, "supported": 0, "refuted": 0, "blocked": 0},
            "pr_verdict": {"decision": "APPROVE"},
            "issues": [],
            "pending_corrections": [
                {"error": "Evidence must contain a valid read_id"},
                {"error": "Evidence must contain a valid read_id"},
                {"error": "Evidence must contain a valid read_id"},
            ],
        }
        rep_clean = {
            "investigation_status": "converged",
            "model_rounds": 12,
            "analysis_stats": {"controller_errors": 0, "current_run_repair_calls": 0},
            "pr_verdict": {"decision": "APPROVE"},
            "issues": [],
            "pending_corrections": [],
        }

        p1 = self.root / "pr-100_report.json"
        p2 = self.root / "pr-200-clean_report.json"
        p1.write_text(json.dumps(rep_miss), encoding="utf-8")
        p2.write_text(json.dumps(rep_clean), encoding="utf-8")

        suite_sc = summarize_suite_grades([
            grade_case_report(rep_miss, pos_case),
            grade_case_report(rep_clean, neg_case),
        ])
        self.assertEqual(suite_sc["recall"], 0.0)
        self.assertEqual(suite_sc["false_positives"], 0)
        self.assertEqual(suite_sc["missed_case_ids"], ["pr-100"])

        diag = diagnose_runs([p1, p2], suite_scorecard=suite_sc)
        self.assertEqual(diag["reports_analyzed"], 2)
        self.assertEqual(diag["protocol_error_signatures"][0]["count"], 3)
        self.assertEqual(len(diag["flow_issues"]), 1)
        self.assertEqual(len(diag["method_issues"]), 1)
        layers = {item["layer"] for item in diag["action_items"]}
        self.assertEqual(layers, {"protocol", "flow", "method"})

    def test_ab_suite_gate_and_isolated_worktree_patch_validation(self):
        # Create a mini git repo to test isolated git worktree patch verification
        repo_dir = self.root / "mini_repo"
        repo_dir.mkdir()
        def git(*args):
            subprocess.run(["git", *args], cwd=str(repo_dir), check=True, capture_output=True)

        git("init", "-b", "main")
        git("config", "user.email", "test@example.com")
        git("config", "user.name", "Test")
        (repo_dir / "mod.py").write_text("def val():\n    return 1\n", encoding="utf-8")
        (repo_dir / "test_mod.py").write_text(
            "import unittest\nfrom mod import val\n"
            "class T(unittest.TestCase):\n    def test_v(self): self.assertEqual(val(), 2)\n",
            encoding="utf-8",
        )
        git("add", ".")
        git("commit", "-m", "base")

        patch_file = self.root / "fix.patch"
        patch_file.write_text(
            "diff --git a/mod.py b/mod.py\n"
            "--- a/mod.py\n"
            "+++ b/mod.py\n"
            "@@ -1,2 +1,2 @@\n"
            " def val():\n"
            "-    return 1\n"
            "+    return 2\n",
            encoding="utf-8",
        )

        wt_res = validate_worktree_patch(repo_dir, patch_file, run_tests=True)
        self.assertTrue(wt_res["passed"])
        # Original working tree must remain completely untouched
        self.assertIn("return 1", (repo_dir / "mod.py").read_text(encoding="utf-8"))

        # Test A/B suite gate rejects recall regression or controller_errors increase
        live_store = self.root / "live.json"
        cand_store = self.root / "cand.json"
        cand_store.write_text("[]\n", encoding="utf-8")

        bad = evaluate_gate(
            self.methods_base, live_store, cand_store,
            baseline_suite={"recall": 0.8, "false_positives": 0, "total_controller_errors": 2},
            candidate_suite={"recall": 0.6, "false_positives": 0, "total_controller_errors": 5},
            run_tests=False, promote=True,
        )
        self.assertFalse(bad["passed"])
        self.assertFalse(live_store.exists())

        good = evaluate_gate(
            self.methods_base, live_store, cand_store,
            baseline_suite={"recall": 0.8, "false_positives": 0, "total_controller_errors": 2},
            candidate_suite={"recall": 1.0, "false_positives": 0, "total_controller_errors": 0},
            worktree_patch=patch_file, repo_root=repo_dir,
            run_tests=False, promote=True,
        )
        self.assertTrue(good["passed"])
        self.assertTrue(good["worktree_gate"]["passed"])
        self.assertTrue(live_store.is_file())

    def test_gen3_eof_clamp_deleted_paths_and_soft_navigation(self):
        import subprocess
        from main import run_tool
        from pr_sharding import cluster_pr_paths
        from repository import Comparison, Repository, Sources

        repo_dir = self.root / "gen3_repo"
        repo_dir.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
        subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo_dir, check=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=repo_dir, check=True)
        (repo_dir / "pkg").mkdir()
        (repo_dir / "pkg" / "keep.py").write_text("a = 1\nb = 2\nc = 3\n", encoding="utf-8")
        (repo_dir / "pkg" / "old.py").write_text("legacy = True\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=repo_dir, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=repo_dir, check=True)
        base_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()

        (repo_dir / "pkg" / "keep.py").write_text("a = 10\nb = 2\nc = 3\n", encoding="utf-8")
        (repo_dir / "pkg" / "old.py").unlink()
        (repo_dir / "pkg" / "added.py").write_text("new_val = 42\n", encoding="utf-8")
        subprocess.run(["git", "add", "-A"], cwd=repo_dir, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "head"], cwd=repo_dir, check=True)
        head_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()

        target = Repository(str(repo_dir), head_sha, "target")
        comp = Comparison(target, base_sha)
        self.assertEqual(comp.path_statuses["pkg/old.py"], "deleted")
        self.assertEqual(comp.path_statuses["pkg/added.py"], "added")
        self.assertEqual(comp.path_statuses["pkg/keep.py"], "modified")
        self.assertEqual(comp.deleted_paths, ["pkg/old.py"])

        # 1. EOF clamping via run_tool returns a valid read with soft note instead of tool_error
        sources = Sources(target, baseline=comp.baseline)
        clamped_resp = run_tool({"tool": "read_file", "args": {"repo": "target", "path": "pkg/keep.py", "start": 100, "end": 120}}, sources)
        self.assertNotIn("tool_error", clamped_resp)
        self.assertEqual(clamped_resp["result"]["end"], 3)
        self.assertIn("clamped to file tail", clamped_resp["result"].get("note", ""))

        # 2. Reading a deleted path in target via run_tool returns soft path_absent_in_snapshot (no tool_error)
        resp = run_tool({"tool": "read_file", "args": {"repo": "target", "path": "pkg/old.py", "start": 1, "end": 5}}, sources)
        self.assertNotIn("tool_error", resp)
        self.assertEqual(resp["result"]["status"], "path_absent_in_snapshot")
        self.assertEqual(resp["result"]["present_in"], ["baseline"])

        # 3. cluster_pr_paths excludes deleted-only paths from creating standalone shards
        clusters = cluster_pr_paths(
            ["pkg/keep.py", "pkg/added.py", "csrc/deleted_a.cpp", "csrc/deleted_b.cpp"],
            deleted_paths={"csrc/deleted_a.cpp", "csrc/deleted_b.cpp"},
        )
        all_clustered = [p for c in clusters for p in c["paths"]]
        self.assertEqual(sorted(all_clustered), ["pkg/added.py", "pkg/keep.py"])

    def test_dual_layer_multi_defect_scoring_and_extra_real_bug(self):
        multi_case = {
            "id": "pr-multi-3defects",
            "kind": "pr_positive",
            "expected_decision": "REQUEST_CHANGES",
            "ground_truth": {
                "defects": [
                    {"id": "D1", "files": ["a.py"], "lines": [100, 120], "symbols": ["foo_bar"]},
                    {"id": "D2", "files": ["b.py"], "lines": [40, 55], "symbols": ["baz_qux"]},
                    {"id": "D3", "files": ["c.py"], "lines": [10, 20]},
                ]
            },
        }
        # Report catches only D1 (out of 3) -> PARTIAL_DEFECT_HIT, defect_recall=0.3333
        partial_rep = {
            "investigation_status": "converged",
            "model_rounds": 12,
            "analysis_stats": {"controller_errors": 0, "current_run_repair_calls": 0},
            "pr_verdict": {"decision": "REQUEST_CHANGES"},
            "issues": [
                {
                    "id": "I1", "status": "supported", "attribution": "introduced_by_pr",
                    "question": "foo_bar crashes on boundary",
                    "evidence": [{"path": "a.py", "start": 105, "end": 115}],
                },
                # Wrong line range for D2 -> must NOT match D2
                {
                    "id": "I2", "status": "supported", "attribution": "introduced_by_pr",
                    "question": "baz_qux unrelated line",
                    "evidence": [{"path": "b.py", "start": 400, "end": 410}],
                },
            ],
        }
        g_partial = grade_case_report(partial_rep, multi_case)
        self.assertEqual(g_partial["outcome"], "PARTIAL_DEFECT_HIT")
        self.assertEqual(g_partial["defect_total"], 3)
        self.assertEqual(g_partial["defect_hits"], 1)
        self.assertEqual(g_partial["defect_recall"], 0.3333)
        self.assertEqual(g_partial["matched_defect_ids"], ["D1"])
        self.assertEqual(g_partial["missed_defect_ids"], ["D2", "D3"])

        # Negative control that actually contains a verified real 0-day -> EXTRA_REAL_BUG (not FALSE_POSITIVE)
        zero_day_neg = {
            "id": "pr-clean-0day",
            "kind": "pr_negative",
            "expected_decision": "APPROVE",
            "ground_truth": {"verified_real_0day": True},
        }
        g_0day = grade_case_report(partial_rep, zero_day_neg)
        self.assertEqual(g_0day["outcome"], "EXTRA_REAL_BUG")
        self.assertFalse(g_0day["false_positive"])
        self.assertTrue(g_0day["extra_real_bug"])

        sc = summarize_suite_grades([g_partial, g_0day])
        self.assertEqual(sc["recall"], 1.0)
        self.assertEqual(sc["defect_recall"], 0.3333)
        self.assertEqual(sc["false_positives"], 0)
        self.assertEqual(sc["extra_real_bugs"], 1)

        # Gate must reject defect_recall regression even if PR-level recall stayed 1.0
        live_store = self.root / "live_d.json"
        cand_store = self.root / "cand_d.json"
        cand_store.write_text("[]\n", encoding="utf-8")
        reg = evaluate_gate(
            self.methods_base, live_store, cand_store,
            baseline_suite={"recall": 1.0, "defect_recall": 0.6667, "false_positives": 0, "total_controller_errors": 0},
            candidate_suite={"recall": 1.0, "defect_recall": 0.3333, "false_positives": 0, "total_controller_errors": 0},
            run_tests=False, promote=False,
        )
        self.assertFalse(reg["passed"])
        self.assertTrue(any("defect_recall regressed" in r for r in reg["reasons"]))


if __name__ == "__main__":
    unittest.main()
