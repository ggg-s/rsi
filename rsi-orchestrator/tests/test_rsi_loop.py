"""Unit tests for the complete RSI outer loop (benchmark_suite.py + self_iterate.py)."""

import sys
from pathlib import Path
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from rsi_orchestrator.evolution.benchmark_suite import grade_case_report, summarize_suite_grades, verify_causal_pair
from rsi_orchestrator.evolution.self_iterate import diagnose_runs, evaluate_gate, validate_worktree_patch


class RSIClosedLoopTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.methods_base = Path(__file__).resolve().parent.parent.parent / "rsi-analysis" / "rsi_analysis" / "resources" / "methods.json"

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
        for item in diag["action_items"]:
            self.assertNotIn("suggested_action", item)
            self.assertNotIn("priority", item)
        layers = {item["layer"] for item in diag["action_items"]}
        self.assertEqual(layers, {"protocol", "flow", "method", "mock_probe"})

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
        self.assertFalse(wt_res["passed"])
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
        self.assertFalse(good["passed"])
        self.assertTrue(any("independent holdout" in r for r in good["reasons"]))
        self.assertFalse(live_store.exists())

    def test_gen3_eof_clamp_deleted_paths_and_soft_navigation(self):
        import subprocess
        from rsi_analysis.cli.main import run_tool
        from rsi_analysis.inputs.pr_sharding import cluster_pr_paths
        from rsi_analysis.inputs.repository import Comparison, Repository, Sources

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

    def test_reflect_and_evolve_with_confirmed_refuted_and_retry(self) -> None:
        from rsi_orchestrator.evolution.self_iterate import build_reflection_packet, reflect_and_evolve

        report_path = self.root / "reflect_report.json"
        report_path.write_text(
            json.dumps({
                "model_rounds": 12,
                "investigation_status": "converged",
                "analysis_stats": {"controller_errors": 0},
                "issues": [
                    {
                        "id": "I1",
                        "phase": "kv_transfer",
                        "status": "supported",
                        "question": "buffer append exceeds capacity when already full",
                        "decision": "overflow on boundary",
                    },
                    {
                        "id": "I2",
                        "phase": "prefill",
                        "status": "supported",
                        "question": "denominator could be zero",
                        "decision": "zero division",
                    },
                ],
            }),
            encoding="utf-8",
        )
        manifest_path = self.root / "reflect_manifest.tsv"
        manifest_path.write_text(
            "case_id\ttarget\tfinding\tlevel\tentry\ttrigger_conditions\texpected_symptom\tcontrol\tobserve\tverdict\tfingerprint\trerun\tlast_run\tnotes\n"
            "c1\tdemo\tI1\tL2\tcache.append\tfull\toverflow\tctrl\tobs\tCONFIRMED\tfp\trerun\t2026-11-26\tbefore=CONFIRMED; after_fix=NOT_TRIGGERED\n"
            "c2\tdemo\tI2\tL2\tmath.div\tb==0\tcrash\tctrl\tobs\tREFUTED\tfp\trerun\t2026-11-26\tbefore=NOT_TRIGGERED (zero guard present)\n",
            encoding="utf-8",
        )
        live_store = self.root / "reflect_live.json"
        live_store.write_text("[]\n", encoding="utf-8")
        cand_store = self.root / "reflect_cand.json"

        packet = build_reflection_packet(
            report_path, manifest_path, target="demo",
            methods_base=self.methods_base, current_store=live_store,
        )
        self.assertEqual([i["id"] for i in packet["confirmed_issues"]], ["I1"])
        self.assertEqual([i["id"] for i in packet["refuted_false_positives"]], ["I2"])
        self.assertIn("zero guard present", packet["refuted_false_positives"][0]["runtime_notes"])

        seen_feedback: list[object] = []

        def fake_proposer(pkt, feedback):
            self.assertNotIn("evolution_necessity", pkt)
            self.assertEqual(pkt["meta_decision_guidance"], "Review the observed boundary")
            seen_feedback.append(feedback)
            if feedback is None:
                # Attempt 1: violates anti-overfitting (CamelCase class name)
                return [{
                    "method_id": "cursor_and_flow_conservation",
                    "case_ids": ["c1"],
                    "refinement": {
                        "id": "bad_camel_rule",
                        "phases": ["kv_transfer"],
                        "when": "When SlotBufferManager appends a dummy item.",
                        "steps": ["Check capacity before append."],
                        "countercheck": "Verify upper bound guard.",
                        "example": "Overflow when full.",
                    },
                }]
            # Attempt 2: clean domain-agnostic rules for BOTH confirmed bug + refuted FP countercheck
            return [
                {
                    "method_id": "cursor_and_flow_conservation",
                    "case_ids": ["c1"],
                    "refinement": {
                        "id": "guard_append_before_capacity_limit",
                        "phases": ["kv_transfer"],
                        "when": "A fixed-capacity buffer appends a sentinel or padding entry.",
                        "steps": ["Check that current length is strictly below max capacity before appending."],
                        "countercheck": "Verify caller already enforces strict slack before invoking append.",
                        "example": "Appending a dummy entry when buffer is already at capacity overflows downstream arrays.",
                    },
                },
                {
                    "method_id": "coordinate_and_scale_mapping",
                    "case_ids": ["c2"],
                    "refinement": {
                        "id": "verify_inline_zero_denominator_guard",
                        "phases": ["prefill"],
                        "when": "Flagging a potential division by zero in scaling or indexing helpers.",
                        "steps": ["Inspect all early-return branches in the helper before reporting a zero-division defect."],
                        "countercheck": "Do not report division-by-zero when an explicit zero guard returns a safe default.",
                        "example": "Static review missed an early zero check directly above the division expression.",
                    },
                },
            ]

        res = reflect_and_evolve(
            report_path=report_path,
            manifest_path=manifest_path,
            methods_base=self.methods_base,
            current_store=live_store,
            candidate_store=cand_store,
            target="demo",
            proposer=fake_proposer,
            focus_guidance="Review the observed boundary",
            max_attempts=2,
        )
        self.assertFalse(res["skipped"])
        self.assertEqual(res["attempts"], 2)
        self.assertEqual(len(res["accepted"]), 2)
        self.assertEqual(res["rejected"], [])
        self.assertIsNone(seen_feedback[0])
        self.assertTrue(any("SlotBufferManager" in r["error"] for r in seen_feedback[1]))
        # Live store remains untouched while candidate store holds both rules
        self.assertEqual(json.loads(live_store.read_text(encoding="utf-8")), [])
        self.assertEqual(len(json.loads(cand_store.read_text(encoding="utf-8"))), 2)

    def test_necessity_gate_and_skip_merge_add_dedup(self) -> None:
        from rsi_orchestrator.evolution.self_iterate import assess_evolution_necessity, evolve_candidate

        existing_rule = {
            "method_id": "symmetry_and_sibling_parity",
            "id": "sibling_backend_stream_sync_parity",
            "phases": ["kv_transfer", "prefill"],
            "when": "当统一调度层封装多个同级存储后端，且流同步屏障被限定在单一后端名称分支内时。",
            "countercheck": "若同级后端已自行执行等价流同步，则不构成竞态。",
            "example": "同步拉取前仅对单一后端同步计算流，遗漏同级后端导致块清零覆盖。",
            "steps": ["定位按后端名称分支执行计算流同步的调用点。", "枚举同级后端检查是否遗漏流同步。"],
            "sources": [{"case_id": "pr-22488"}],
            "validation": "mock_verified",
        }

        # 1. Necessity gate: already covered + 0 FP + clean flow -> SKIP
        covered_packet = {
            "confirmed_issues": [{
                "id": "I1",
                "phase": "kv_transfer",
                "question": "统一调度层封装多个同级存储后端时，流同步屏障限定在单一后端名称分支内导致遗漏流同步",
                "decision": "同步拉取前仅对单一后端同步计算流，遗漏同级后端",
            }],
            "refuted_false_positives": [],
            "missed_confirmed_ids": [],
            "diagnosis": {"flow_issues": []},
            "existing_refinements": [existing_rule],
        }
        nec_skip = assess_evolution_necessity(covered_packet)
        self.assertFalse(nec_skip["needed"])
        self.assertEqual(nec_skip["recommended_action"], "SKIP")

        # 2. Necessity gate: any refuted FP or missed bug -> EVOLVE
        fp_packet = {**covered_packet, "refuted_false_positives": [{"id": "I2", "phase": "prefill"}]}
        nec_evolve = assess_evolution_necessity(fp_packet)
        self.assertTrue(nec_evolve["needed"])
        self.assertEqual(nec_evolve["recommended_action"], "EVOLVE")

        # 3. SKIP / MERGE / ADD semantic dedup in evolve_candidate
        live_store = self.root / "dedup_live.json"
        live_store.write_text(json.dumps([existing_rule], ensure_ascii=False, indent=2), encoding="utf-8")
        cand_store = self.root / "dedup_cand.json"

        proposals = [
            # Near-duplicate under a different ID -> auto SKIP (no rule bloat)
            {
                "method_id": "symmetry_and_sibling_parity",
                "case_ids": ["pr-dup"],
                "refinement": {
                    "id": "duplicate_backend_sync_rule",
                    "phases": ["kv_transfer", "prefill"],
                    "when": "当统一调度层封装多个同级存储后端，且流同步屏障被限定在单一后端名称分支内时。",
                    "countercheck": "若同级后端已自行执行等价流同步，则不构成竞态。",
                    "example": "同步拉取前仅对单一后端同步计算流，遗漏同级后端。",
                    "steps": ["定位按后端名称分支执行计算流同步的调用点。", "枚举同级后端检查是否遗漏流同步。"],
                },
            },
            # Explicit MERGE strengthening existing rule with a new step -> merges into existing ID
            {
                "action": "MERGE",
                "target_id": "sibling_backend_stream_sync_parity",
                "method_id": "symmetry_and_sibling_parity",
                "case_ids": ["pr-23195"],
                "refinement": {
                    "id": "sibling_backend_stream_sync_parity",
                    "phases": ["kv_transfer", "decode"],
                    "when": "同级存储后端流同步屏障一致性检查。",
                    "countercheck": "若目标块未参与异步清零则无竞态。",
                    "example": "补充 decode 阶段核对。",
                    "steps": ["核对异步加载线程是否跨线程持有独立计算流上下文。"],
                },
            },
            # Brand-new orthogonal pattern -> ADD
            {
                "action": "ADD",
                "method_id": "cursor_and_flow_conservation",
                "case_ids": ["pr-new"],
                "refinement": {
                    "id": "scale_compressed_block_stride",
                    "phases": ["prefill"],
                    "when": "Writing token-to-block mappings into a compressed cache table.",
                    "countercheck": "Skip if table stride is already normalized to uncompressed block size.",
                    "example": "Unscaled slot index overflows compressed block table.",
                    "steps": ["Verify slot stride divides by compression ratio before indexing."],
                },
            },
        ]

        evo = evolve_candidate(proposals, self.methods_base, live_store, cand_store)
        self.assertEqual(evo["rejected"], [])
        self.assertEqual(len(evo["skipped_duplicates"]), 1)
        self.assertEqual(evo["skipped_duplicates"][0]["matched_existing_id"], "sibling_backend_stream_sync_parity")
        actions = {(a["id"], a["action"]) for a in evo["accepted"]}
        self.assertIn(("sibling_backend_stream_sync_parity", "MERGE"), actions)
        self.assertIn(("scale_compressed_block_stride", "ADD"), actions)

        # Final candidate store has 2 rules (1 merged + 1 added, NOT 3!)
        final_rules = json.loads(cand_store.read_text(encoding="utf-8"))
        self.assertEqual(len(final_rules), 2)
        merged = next(r for r in final_rules if r["id"] == "sibling_backend_stream_sync_parity")
        self.assertEqual(len(merged["steps"]), 3)
        self.assertIn("decode", merged["phases"])

        # A deliberate ADD is not overruled by the legacy similarity fallback.
        explicit = evolve_candidate([{**proposals[0], "action": "ADD"}],
                                    self.methods_base, live_store, cand_store)
        self.assertEqual([row["action"] for row in explicit["accepted"]], ["ADD"], explicit)
        missing = evolve_candidate([{**proposals[1], "target_id": "missing"}],
                                   self.methods_base, live_store, cand_store)
        self.assertTrue(missing["rejected"])
        self.assertFalse(missing["accepted"])

    def test_code_evolution_allowlist_and_worktree_synthesis(self) -> None:
        import subprocess
        from rsi_orchestrator.evolution.self_iterate import check_patch_allowlist, evolve_code_patch

        # 1. Anti-reward-hacking guard MUST reject edits to grader/gate/test files
        bad_patch = (
            "diff --git a/rsi-orchestrator/rsi_orchestrator/evolution/self_iterate.py b/rsi-orchestrator/rsi_orchestrator/evolution/self_iterate.py\n"
            "--- a/rsi-orchestrator/rsi_orchestrator/evolution/self_iterate.py\n"
            "+++ b/rsi-orchestrator/rsi_orchestrator/evolution/self_iterate.py\n"
            "@@ -1 +1 @@\n-old\n+new\n"
        )
        al_bad = check_patch_allowlist(bad_patch)
        self.assertFalse(al_bad["allowed"])
        self.assertIn("rsi-orchestrator/rsi_orchestrator/evolution/self_iterate.py", al_bad["disallowed_files"])

        good_patch = (
            "diff --git a/rsi-analysis/rsi_analysis/core/prompts.py b/rsi-analysis/rsi_analysis/core/prompts.py\n"
            "--- a/rsi-analysis/rsi_analysis/core/prompts.py\n"
            "+++ b/rsi-analysis/rsi_analysis/core/prompts.py\n"
            "@@ -1 +1 @@\n-old\n+new\n"
        )
        al_good = check_patch_allowlist(good_patch)
        self.assertTrue(al_good["allowed"])

        # 2. Isolated git worktree synthesis + bounded self-repair on a temp git repo
        repo = self.root / "mini_repo"
        (repo / "rsi-analysis" / "rsi_analysis" / "core").mkdir(parents=True)
        conv = repo / "rsi-analysis" / "rsi_analysis" / "core" / "prompts.py"
        conv.write_text("RULE = 'strict_pre_existing'\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@rsi.local"], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.name", "RSI Test"], check=True)
        subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)

        # Attempt 1 targets non-allowlisted file -> rejected & retried; Attempt 2 edits allowlisted file -> passes
        calls = []

        def fake_code_proposer(ctx, prev_err):
            calls.append(prev_err)
            if prev_err is None:
                return {
                    "rationale": "bad attempt",
                    "edits": [{"path": "rsi-orchestrator/rsi_orchestrator/evolution/benchmark_suite.py", "target": "x", "replacement": "y"}],
                }
            return {
                "rationale": "refine asymmetric attribution rule",
                "edits": [{
                    "path": "rsi-analysis/rsi_analysis/core/prompts.py",
                    "target": "RULE = 'strict_pre_existing'",
                    "replacement": "RULE = 'asymmetric_update_is_introduced_by_pr'",
                }],
            }

        out_patch = self.root / "cand_code.patch"
        res = evolve_code_patch(
            repo_root=repo,
            target_files=["rsi-analysis/rsi_analysis/core/prompts.py"],
            out_patch_path=out_patch,
            proposer=fake_code_proposer,
            max_attempts=2,
            run_tests=False,
        )
        self.assertTrue(res["passed"])
        self.assertEqual(res["attempts"], 2)
        self.assertIn("Anti-reward-hacking", calls[1] or "")
        self.assertTrue(out_patch.is_file())
        self.assertIn("asymmetric_update_is_introduced_by_pr", out_patch.read_text(encoding="utf-8"))
        # Original working tree MUST remain untouched!
        self.assertEqual(conv.read_text(encoding="utf-8"), "RULE = 'strict_pre_existing'\n")

    def test_gate_jitter_tolerance_and_auto_escalation(self) -> None:
        import subprocess
        from rsi_orchestrator.evolution.self_iterate import auto_escalate_evolution

        live_store = self.root / "esc_live.json"
        live_store.write_text("[]\n", encoding="utf-8")

        from rsi_orchestrator.evolution.safeguards import PROMPTS, prompt_diff
        original = "RULE = 'old'\n"
        path = self.root / PROMPTS
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(original)
        edit = self.root / "jitter.patch"
        edit.write_text(prompt_diff(original, "RULE = 'new'\n"))
        base_suite = {"total_cases": 5, "recall": 0.0, "defect_recall": 0.0, "false_positives": 0, "total_controller_errors": 4}
        # 1. Recall strictly improved with 0 FP and +3 jitter (<= 4 + 5) -> PASSES
        win_suite = {"total_cases": 5, "recall": 0.3333, "defect_recall": 0.3333, "false_positives": 0, "total_controller_errors": 7}
        ok = evaluate_gate(
            self.methods_base, live_store, live_store,
            baseline_suite=base_suite, candidate_suite=win_suite, worktree_patch=edit, repo_root=self.root,
            run_tests=False, promote=False,
        )
        self.assertTrue(ok["passed"])

        # 2. Recall flat with +3 errors -> REJECTED
        flat_suite = {"total_cases": 5, "recall": 0.0, "defect_recall": 0.0, "false_positives": 0, "total_controller_errors": 7}
        rej_flat = evaluate_gate(
            self.methods_base, live_store, live_store,
            baseline_suite=base_suite, candidate_suite=flat_suite, worktree_patch=edit, repo_root=self.root,
            run_tests=False, promote=False,
        )
        self.assertFalse(rej_flat["passed"])

        # 3. Rule-layer rejected -> auto_escalate_evolution escalates to code-layer & requires a release review
        repo = self.root / "esc_repo"
        (repo / "rsi-analysis" / "rsi_analysis" / "core").mkdir(parents=True)
        pr_file = repo / "rsi-analysis" / "rsi_analysis" / "core" / "prompts.py"
        pr_file.write_text("POLICY = 'v3'\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@rsi.local"], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.name", "RSI Test"], check=True)
        subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)

        esc = auto_escalate_evolution(
            repo_root=repo,
            methods_base=self.methods_base,
            current_store=live_store,
            work_dir=self.root / "esc_work",
            baseline_suite=base_suite,
            rule_gate_result={"passed": False, "decision": "rejected"},
            target_files=["rsi-analysis/rsi_analysis/core/prompts.py"],
            code_proposer=lambda ctx, err: {
                "rationale": "upgrade policy to v4",
                "edits": [{"path": "rsi-analysis/rsi_analysis/core/prompts.py", "target": "POLICY = 'v3'", "replacement": "POLICY = 'v4'"}],
            },
            suite_evaluator=lambda patch_p: win_suite,
            run_tests=False,
            promote=True,
            log_path=self.root / "esc_log.jsonl",
        )
        self.assertTrue(esc["escalated"])
        self.assertEqual(esc["layer"], "code")
        self.assertFalse(esc["gate"]["passed"])
        self.assertEqual(esc["gate"]["decision"], "rejected")
        self.assertIn("POLICY = 'v3'", pr_file.read_text(encoding="utf-8"))

    def test_llm_strategy_decision_and_autonomous_evolution(self) -> None:
        import subprocess
        from rsi_orchestrator.evolution.self_iterate import decide_evolution_strategy, run_autonomous_evolution

        # 1. Decider tries to touch disallowed grader file -> deterministic sanitizer strips it!
        dec = decide_evolution_strategy(
            scorecard={"recall": 0.6, "false_positives": 1},
            decider=lambda ctx: {
                "strategy": "CODE_EVOLVE",
                "rationale": "Fix attribution policy in prompts.py",
                "target_files": ["rsi-orchestrator/rsi_orchestrator/evolution/self_iterate.py", "rsi-analysis/rsi_analysis/core/prompts.py"],
                "focus_guidance": "Tighten amplified_by_pr evidence requirement.",
            },
        )
        self.assertEqual(dec["strategy"], "CODE_EVOLVE")
        self.assertEqual(dec["target_files"], ["rsi-analysis/rsi_analysis/core/prompts.py"])

        # 2. Full autonomous evolution (outer-loop style) -> LLM decides CODE_EVOLVE -> gate stages for review
        repo = self.root / "auto_evo_repo"
        (repo / "rsi-analysis" / "rsi_analysis" / "core").mkdir(parents=True)
        pr_file = repo / "rsi-analysis" / "rsi_analysis" / "core" / "prompts.py"
        pr_file.write_text("POLICY = 'old'\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@rsi.local"], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.name", "RSI Test"], check=True)
        subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)

        live_store = self.root / "auto_evo_live.json"
        live_store.write_text("[]\n", encoding="utf-8")
        base_suite = {"total_cases": 5, "recall": 0.2, "defect_recall": 0.2, "false_positives": 0, "total_controller_errors": 4}
        cand_suite = {"total_cases": 5, "recall": 0.6, "defect_recall": 0.6, "false_positives": 0, "total_controller_errors": 5}

        res = run_autonomous_evolution(
            repo_root=repo,
            methods_base=self.methods_base,
            current_store=live_store,
            work_dir=self.root / "auto_evo_work",
            baseline_suite=base_suite,
            decider=lambda ctx: {
                "strategy": "CODE_EVOLVE",
                "rationale": "Prompt attribution fix needed",
                "target_files": ["rsi-analysis/rsi_analysis/core/prompts.py"],
                "focus_guidance": "Upgrade policy to new.",
            },
            code_proposer=lambda ctx, err: {
                "rationale": "upgrade prompts policy",
                "edits": [{"path": "rsi-analysis/rsi_analysis/core/prompts.py", "target": "POLICY = 'old'", "replacement": "POLICY = 'new'"}],
            },
            candidate_evaluator=lambda store, patch: cand_suite,
            run_tests=False,
            promote=True,
            log_path=self.root / "auto_evo_log.jsonl",
        )
        self.assertFalse(res["promoted"])
        self.assertTrue(res["staged"])
        self.assertEqual(res["decision"]["strategy"], "CODE_EVOLVE")
        self.assertIn("POLICY = 'old'", pr_file.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
