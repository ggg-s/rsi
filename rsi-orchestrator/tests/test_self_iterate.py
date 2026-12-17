"""Unit tests for the outer-loop RSI self-iteration driver (self_iterate.py)."""

import sys
from pathlib import Path
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import tempfile
import unittest
from pathlib import Path

from rsi_orchestrator.evolution.self_iterate import evaluate_gate, evolve_candidate, read_history, score_run


class SelfIterateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.methods_base = Path(__file__).resolve().parent.parent.parent / "rsi-analysis" / "rsi_analysis" / "resources" / "methods.json"

    def test_score_computes_hits_misses_false_positives_and_cache_rate(self):
        report = self.root / "report.json"
        report.write_text(json.dumps({
            "investigation_status": "converged",
            "model_rounds": 40,
            "model_usage": {"current_run": {"prompt_tokens": 10000, "prompt_cache_hit_tokens": 7500}},
            "analysis_stats": {"controller_errors": 1},
            "issue_summary": {"discovered": 3, "supported": 2, "open": 0, "refuted": 0, "blocked": 1},
            "issues": [
                {"id": "I1", "status": "supported"},
                {"id": "I2", "status": "blocked", "blocker": {"kind": "runtime_evidence"}},
                {"id": "I3", "status": "supported"},
            ],
        }), encoding="utf-8")
        manifest = self.root / "manifest.tsv"
        manifest.write_text(
            "case_id\ttarget\tfinding\tlevel\tentry\ttrigger_conditions\texpected_symptom\tcontrol\tobserve\tverdict\tfingerprint\trerun\tlast_run\tnotes\n"
            "c1\tt1\tI1\tL2\thttp:/v1\tc\ts\tctrl\tlog\tCONFIRMED\tfp\tcmd\t2026-11-24\tn\n"
            "c2\tt1\tI2\tL2\thttp:/v1\tc\ts\tctrl\tlog\tCONFIRMED\tfp\tcmd\t2026-11-24\tn\n"
            "c3\tt1\tI9\tL2\thttp:/v1\tc\ts\tctrl\tlog\tCONFIRMED\tfp\tcmd\t2026-11-24\tn\n"
            "c4\tt1\tI3\tL4\tanalysis:a.py\tc\ts\tctrl\tlog\tREFUTED\tfp\tcmd\t2026-11-24\tn\n",
            encoding="utf-8",
        )
        sc = score_run(report, manifest, target="t1")
        self.assertEqual(sc["confirmed_total"], 3)
        self.assertEqual(sc["confirmed_hits"], 1)
        self.assertEqual(sc["missed_confirmed"], ["I2", "I9"])
        self.assertEqual(sc["false_positives"], 1)
        self.assertEqual(sc["false_positive_ids"], ["I3"])
        self.assertEqual(sc["cache_hit_rate"], 0.75)

    def test_general_refinement_requires_independent_release_review(self):
        current_store = self.root / "learned_methods.json"
        candidate_store = self.root / "candidate_learned_methods.json"
        log_path = self.root / "iteration_log.jsonl"

        proposals = [
            {
                "method_id": "event_ordering",
                "case_ids": ["dsv4-neon-joint-i5-response-cleanup"],
                "refinement": {
                    "id": "drain_worker_queue_before_event_sync",
                    "phases": ["kv_transfer", "response_cleanup"],
                    "when": "异步拷贝先进入后台工作队列，再由工作线程把完成事件追加到共享列表时。",
                    "steps": [
                        "检查抢占或清理路径是否只同步事件列表而未先向工作队列投递屏障。",
                        "验证清空事件列表后后台线程是否仍会追加迟到完成事件。",
                    ],
                    "countercheck": "核对同步前是否已通过队列屏障或线程汇合排空全部在途任务。",
                    "example": "清理函数清空事件表后直接返回，排队任务随后完成并把旧事件重新写入列表。",
                },
            },
            {
                "method_id": "event_ordering",
                "case_ids": ["bad-overfit"],
                "refinement": {
                    "id": "overfit_rule",
                    "phases": ["kv_transfer"],
                    "when": "当使用 DeepSeek 模型时",
                    "steps": ["检查特定模型"],
                    "countercheck": "无",
                    "example": "特例",
                },
            },
        ]

        evo = evolve_candidate(proposals, self.methods_base, current_store, candidate_store)
        self.assertEqual(len(evo["accepted"]), 1)
        self.assertEqual(len(evo["rejected"]), 1)
        self.assertFalse(current_store.exists())  # Live store untouched before gate

        # Gate rejects if candidate introduces a false positive
        bad_gate = evaluate_gate(
            self.methods_base, current_store, candidate_store,
            baseline_score={"confirmed_hits": 2, "false_positives": 0},
            candidate_score={"confirmed_hits": 3, "false_positives": 1},
            run_tests=False, promote=True, log_path=log_path,
        )
        self.assertFalse(bad_gate["passed"])
        self.assertEqual(bad_gate["decision"], "rejected")
        self.assertFalse(current_store.exists())

        # Gate promotes cleanly when false_positives == 0 and hits do not regress
        good_gate = evaluate_gate(
            self.methods_base, current_store, candidate_store,
            baseline_score={"confirmed_hits": 2, "false_positives": 0},
            candidate_score={"confirmed_hits": 3, "false_positives": 0},
            run_tests=False, promote=True, log_path=log_path,
        )
        self.assertFalse(good_gate["passed"])
        self.assertEqual(good_gate["decision"], "rejected")
        self.assertIsNone(good_gate["generation"])
        self.assertFalse(current_store.exists())
        self.assertEqual(len(read_history(log_path)), 2)

    def test_gate_rejects_case_swaps_missing_controls_and_unfinished_review(self):
        current = self.root / "current.json"
        candidate = self.root / "candidate.json"
        baseline = dict(confirmed_hits=1, hit_ids=["old"], confirmed_ids=["old", "new", "other"],
                        negative_ids=["control"], investigation_status="converged")
        evo = evolve_candidate([{
            "method_id": "participant_consistency", "case_ids": ["training"],
            "refinement": {"id": "check_async_completion", "phases": ["async_step_handoff"],
                           "when": "Work continues across the next scheduler step.",
                           "steps": ["Track the original completion event through all consumers."],
                           "countercheck": "Verify whether the producer already synchronizes.",
                           "example": "A previous step still owns the page when the scheduler reuses it."},
        }], self.methods_base, current, candidate)
        self.assertTrue(evo["accepted"])

        def gate(**changes):
            return evaluate_gate(self.methods_base, current, candidate, run_tests=False, promote=False,
                                 baseline_score=baseline, candidate_score={**baseline, **changes},
                                 log_path=self.root / "checks.jsonl")

        self.assertTrue(gate(confirmed_hits=2, hit_ids=["old", "new"])["passed"])
        for change in (dict(confirmed_hits=2, hit_ids=["new", "other"]),
                       dict(confirmed_hits=2, hit_ids=["old", "old"]),
                       dict(confirmed_hits=2, hit_ids=["old", "invented"]),
                       dict(negative_ids=[]), dict(review_status="partial")):
            with self.subTest(change=change):
                self.assertFalse(gate(**change)["passed"])
        self.assertFalse(current.exists())

    def test_gate_blocks_promotion_when_mock_gate_json_fails(self):
        current_store = self.root / "live_learned.json"
        candidate_store = self.root / "cand_learned.json"
        log_path = self.root / "iter_log.jsonl"
        candidate_store.write_text("[]\n", encoding="utf-8")

        bad_mock_gate = self.root / "gate_bad.json"
        bad_mock_gate.write_text(json.dumps({
            "protocol": "v8.4",
            "phases": {"coverage": {"unexplained": 1}},
            "risks": {"rows": [], "unanswered": ["R-F2"]},
        }), encoding="utf-8")

        rejected = evaluate_gate(
            self.methods_base, current_store, candidate_store,
            mock_gate_path=bad_mock_gate,
            run_tests=False, promote=True, log_path=log_path,
        )
        self.assertFalse(rejected["passed"])
        self.assertEqual(rejected["decision"], "rejected")
        self.assertFalse(rejected["mock_gate"]["passed"])
        self.assertFalse(current_store.exists())

        good_mock_gate = self.root / "gate_good.json"
        good_mock_gate.write_text(json.dumps({
            "protocol": "v8.5",
            "phases": {"coverage": {"unexplained": 0}},
            "risks": {"rows": [{"risk_id": "R-F2", "verdict": "CONFIRMED"}], "unanswered": []},
            "findings": ["CONSERVATION page_count: observed 1 != expected 2"],
        }), encoding="utf-8")

        promoted = evaluate_gate(
            self.methods_base, current_store, candidate_store,
            mock_gate_path=good_mock_gate,
            mock_hardening_root=self.root / "no_mock_dir",
            run_tests=False, promote=True, log_path=log_path,
        )
        self.assertFalse(promoted["passed"])
        self.assertEqual(promoted["decision"], "rejected")
        self.assertTrue(promoted["mock_gate"]["passed"])
        self.assertFalse(current_store.exists())

    def test_orthogonal_phases_and_active_probe_code_anchor_alignment(self):
        current_store = self.root / "live_orth.json"
        candidate_store = self.root / "cand_orth.json"
        evo = evolve_candidate(
            [
                {
                    "method_id": "participant_consistency",
                    "case_ids": ["t1-m1"],
                    "refinement": {
                        "id": "verify_padded_slot_mask_across_modes",
                        "phases": ["cross_replica_sync", "execution_mode_parity", "async_step_handoff"],
                        "when": "Padding negative slot markers enter gather or index select helpers.",
                        "steps": ["Check negative slot indices are clamped and masked before gather."],
                        "countercheck": "Verify upstream masks negative slots before indexing.",
                        "example": "Unmasked -1 slot causes out-of-bounds gather under graph padding.",
                    },
                }
            ],
            self.methods_base,
            current_store,
            candidate_store,
        )
        self.assertEqual(len(evo["accepted"]), 1)
        self.assertEqual(evo["rejected"], [])

        base_rep = self.root / "baseline.json"
        base_rep.write_text(json.dumps({
            "commit": "a" * 40,
            "investigation_status": "converged",
            "issues": [],
        }), encoding="utf-8")
        ver_rep = self.root / "verified.json"
        ver_rep.write_text(json.dumps({
            "commit": "a" * 40,
            "investigation_status": "converged",
            "issues": [{
                "id": "M1",
                "status": "supported",
                "question": "Active rsi-mock probe (spec_decode) on vllm_ascend/proposer.py:propose",
                "observation": "propose negative slot index",
                "probe_category": "spec_decode",
                "runtime_verdict": "CONFIRMED",
                "evidence": [{"path": "vllm_ascend/proposer.py"}],
            }],
        }), encoding="utf-8")
        case_dir = self.root / "cases" / "t1-m1"
        case_dir.mkdir(parents=True)
        (case_dir / "fix.patch").write_text(
            "--- a/vllm_ascend/proposer.py\n"
            "+++ b/vllm_ascend/proposer.py\n"
            "@@ -165,4 +165,5 @@\n"
            " def propose():\n"
            "-    idx = slots\n"
            "+    idx = slots.clamp_min(0)\n",
            encoding="utf-8",
        )
        manifest = self.root / "manifest_m1.tsv"
        manifest.write_text(
            "case_id\ttarget\tfinding\tlevel\tentry\ttrigger_conditions\texpected_symptom\tcontrol\tobserve\tverdict\tfingerprint\trerun\tlast_run\tnotes\n"
            "t1-m1\tt1\tM1\tL1\tL1:vllm_ascend/proposer.py:propose\tc\ts\tctrl\tlog\tCONFIRMED\tfp\tcmd\t2026-12-16\tn\n",
            encoding="utf-8",
        )

        # 1. Line-less candidate citation must NOT earn code-anchor credit
        lineless_cand = self.root / "cand_lineless.json"
        lineless_cand.write_text(json.dumps({
            "commit": "a" * 40,
            "investigation_status": "converged",
            "issues": [{
                "id": "I1",
                "status": "supported",
                "question": "propose negative slot index",
                "evidence": [{"path": "vllm_ascend/proposer.py"}],
            }],
        }), encoding="utf-8")
        sc_no_line = score_run(lineless_cand, manifest, target="t1", reference_report=base_rep, verified_report=ver_rep)
        self.assertEqual(sc_no_line["confirmed_hits"], 0)

        # 2. Grounded integer line-range overlap aligns static I1 -> M1 (and incomplete Critic does not wipe it out)
        grounded_cand = self.root / "cand_grounded.json"
        grounded_cand.write_text(json.dumps({
            "commit": "a" * 40,
            "investigation_status": "converged",
            "issues": [{
                "id": "I1",
                "status": "supported",
                "question": "propose negative slot index",
                "critic_review": {"verdict": "DOWNGRADE_NEEDS_VERIFY", "incomplete": True},
                "evidence": [{"path": "vllm_ascend/proposer.py", "start": 160, "end": 175}],
            }],
        }), encoding="utf-8")
        sc_hit = score_run(grounded_cand, manifest, target="t1", reference_report=base_rep, verified_report=ver_rep)
        self.assertEqual(sc_hit["confirmed_hits"], 1)
        self.assertEqual(sc_hit["recall"], 1.0)
        self.assertEqual(sc_hit["hit_ids"], ["M1"])
        self.assertEqual(sc_hit["review_status"], "partial")  # cannot pass the release gate
        candidate = json.loads(grounded_cand.read_text())
        issue = candidate["issues"][0]
        issue.pop("critic_review")
        issue["question"] = "propose leaks log handles on cancellation"
        grounded_cand.write_text(json.dumps(candidate))
        self.assertEqual(score_run(grounded_cand, manifest, reference_report=base_rep,
                                   verified_report=ver_rep)["hit_ids"], [])
        issue["question"] = "propose negative slot index"
        grounded_cand.write_text(json.dumps(candidate))
        verified = json.loads(ver_rep.read_text())
        verified["commit"] = "b" * 40
        ver_rep.write_text(json.dumps(verified))
        mismatch = score_run(grounded_cand, manifest, reference_report=base_rep, verified_report=ver_rep)
        self.assertEqual(mismatch["hit_ids"], [])
        self.assertTrue(mismatch["snapshot_mismatch"])

    def test_anchor_credit_requires_same_failure_unique_target_and_scope(self):
        def report(name, issues):
            path = self.root / name
            path.write_text(json.dumps({"commit": "a" * 40, "investigation_status": "converged",
                                        "issues": issues}))
            return path

        manifest = self.root / "cases.tsv"
        manifest.write_text("case_id\ttarget\tfinding\tverdict\nx\tt1\tA\tCONFIRMED\n")
        def issue(iid, path="pkg/worker.py", repo="target", question="negative slot index", start=165):
            return {"id": iid, "status": "supported", "question": question, "resource": "slot",
                    "phase": "decode", "configuration": "async",
                    "evidence": [{"repo": repo, "path": path, "start": start, "end": 170}]}
        base = report("base.json", [issue("A")])
        for rows in ([issue("I", question="log handle leak")], [issue("I", path="worker.py")],
                     [issue("I", repo="upstream")], [dict(issue("I"), configuration="sync")],
                     [issue("I", start=164), issue("J", start=166)]):
            with self.subTest(rows=rows):
                score = score_run(report("cand.json", rows), manifest, reference_report=base)
                self.assertEqual(score["missed_confirmed"], ["A"])
        score = score_run(report("cand.json", [issue("I", start=164)]), manifest, reference_report=base)
        self.assertEqual(score["hit_ids"], ["A"])
        # Paraphrased question on the same phase/resource/config + overlapping line range still aligns cleanly
        paraphrased = dict(issue("I", start=164), question="unmasked negative slot index out-of-bounds")
        score_para = score_run(report("cand_para.json", [paraphrased]), manifest, reference_report=base)
        self.assertEqual(score_para["hit_ids"], ["A"])

    def test_pr_diff_retention_gate_and_robust_json_decoders(self):
        from rsi_orchestrator.evolution import safeguards
        from rsi_orchestrator.verification.auto_repro import _decode_synthesizer_reply, _extract_json_object

        base_pr = {
            "total_cases": 2,
            "cases": [
                {"id": "PRDIFF-01", "repo": "vllm", "label": "positive", "outcome": "SEMANTIC_ONLY",
                 "strict_hit": False, "semantic_hit": True, "investigation_status": "converged", "review_status": "complete"},
                {"id": "PRDIFF-02", "repo": "vllm", "label": "negative", "outcome": "TN",
                 "fp_issue_ids": [], "investigation_status": "converged", "review_status": "complete"},
            ],
        }
        cand_pr = {
            "total_cases": 2,
            "cases": [
                {"id": "PRDIFF-01", "repo": "vllm", "label": "positive", "outcome": "STRICT_HIT",
                 "strict_hit": True, "semantic_hit": True, "investigation_status": "converged", "review_status": "complete"},
                {"id": "PRDIFF-02", "repo": "vllm", "label": "negative", "outcome": "TN",
                 "fp_issue_ids": [], "investigation_status": "converged", "review_status": "complete"},
            ],
        }
        safeguards.check_retention(base_pr, cand_pr, require_gain=True)

        # Remote stdout containing `{}` in log banner before trailing execution JSON
        noisy_stdout = 'Failed core proc(s): {}\n{"schema": "rsi.execution/v1", "pr_id": "c1"}\n'
        self.assertEqual(_extract_json_object(noisy_stdout)["pr_id"], "c1")

        # Synthesizer reply with broken JSON string escaping rescued via fenced ```python block
        fenced_reply = (
            'Here is the probe with config \'{"mode": 1}\':\n'
            "```python\n"
            "def run_e2e(phase: str) -> dict:\n"
            "    return {'status': 'CONFIRMED'}\n"
            "```\n"
        )
        decoded = _decode_synthesizer_reply(fenced_reply, {})
        self.assertIn("def run_e2e", decoded["case_script"])



if __name__ == "__main__":
    unittest.main()
