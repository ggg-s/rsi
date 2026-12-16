"""End-to-end unit tests for autonomous goal-driven outer_loop.py and STAGE_CANDIDATE dual-sign mode."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rsi_orchestrator.evolution.outer_loop as outer_loop
from rsi_orchestrator.evolution.self_iterate import run_autonomous_evolution

HERE = Path(__file__).resolve().parent.parent


def _init_mini_rsi_repo(root: Path, initial_policy: str = "v1") -> tuple[Path, Path]:
    repo = root / "rsi_repo"
    (repo / "rsi-analysis" / "rsi_analysis" / "core").mkdir(parents=True)
    pr_file = repo / "rsi-analysis" / "rsi_analysis" / "core" / "prompts.py"
    pr_file.write_text(f"POLICY = '{initial_policy}'\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@rsi.local"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "RSI Test"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)
    return repo, pr_file


class OuterLoopAutonomousTests(unittest.TestCase):
    def test_outer_loop_retries_rejection_and_stages_without_release_review(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo, pr_file = _init_mini_rsi_repo(root, "v1")
            live_store = root / "learned_methods.json"
            live_store.write_text("[]\n", encoding="utf-8")
            log_path = root / "iteration_log.jsonl"
            suite_path = root / "suite.json"
            suite_path.write_text(json.dumps({"repo": "demo", "rolling_blind_pool": []}), encoding="utf-8")

            code_attempts = [0]
            seen_prior_rejections: list[bool] = []

            def fake_suite_runner(store: Path, out_d: Path, patch_p: Path | None) -> dict:
                if patch_p is None:
                    return {
                        "scorecard": {
                            "total_cases": 20, "recall": 0.70, "defect_recall": 0.70,
                            "false_positives": 0, "total_controller_errors": 5, "cases": [],
                        },
                        "diagnosis": {},
                    }
                diff_text = patch_p.read_text(encoding="utf-8")
                if "+POLICY = 'v2_bad'" in diff_text:
                    return {
                        "scorecard": {
                            "total_cases": 20, "recall": 0.85, "defect_recall": 0.85,
                            "false_positives": 1, "total_controller_errors": 5, "cases": [],
                        },
                        "diagnosis": {},
                    }
                if "+POLICY = 'v3'" in diff_text:
                    return {
                        "scorecard": {
                            "total_cases": 20, "recall": 0.96, "defect_recall": 0.96,
                            "false_positives": 0, "total_controller_errors": 4, "cases": [],
                        },
                        "diagnosis": {},
                    }
                if "+POLICY = 'v2'" in diff_text:
                    return {
                        "scorecard": {
                            "total_cases": 20, "recall": 0.85, "defect_recall": 0.85,
                            "false_positives": 0, "total_controller_errors": 6, "cases": [],
                        },
                        "diagnosis": {},
                    }
                raise AssertionError(f"Unexpected patch: {diff_text}")

            def fake_decider(ctx: dict) -> dict:
                has_rej = any("prior_gate_rejections" in c for c in (ctx.get("failure_cases") or []))
                seen_prior_rejections.append(has_rej)
                return {
                    "strategy": "CODE_EVOLVE",
                    "promotion_mode": "IMMEDIATE",
                    "rationale": "Improve prompt strategy toward 95% target recall",
                    "target_files": ["rsi-analysis/rsi_analysis/core/prompts.py"],
                    "focus_guidance": "Close remaining recall gap with 0 FP.",
                }

            def fake_code_proposer(ctx: dict, prev_err: str | None) -> dict:
                code_attempts[0] += 1
                if code_attempts[0] == 1:
                    return {
                        "rationale": "gen 1 bad FP attempt",
                        "edits": [{"path": "rsi-analysis/rsi_analysis/core/prompts.py", "target": "POLICY = 'v1'", "replacement": "POLICY = 'v2_bad'"}],
                    }
                return {
                    "rationale": "gen 2 clean breakthrough to 96%",
                    "edits": [{"path": "rsi-analysis/rsi_analysis/core/prompts.py", "target": "POLICY = 'v1'", "replacement": "POLICY = 'v3'"}],
                }

            summary = outer_loop.run_goal_driven_outer_loop(
                suite_path=suite_path,
                work_dir=root / "outer_work",
                target_recall=0.95,
                max_generations=5,
                max_consecutive_rejects=3,
                repo_root=repo,
                methods_base=HERE.parent / "rsi-analysis" / "rsi_analysis" / "resources" / "methods.json",
                methods_store=live_store,
                log_path=log_path,
                run_tests=False,
                suite_runner=fake_suite_runner,
                decider=fake_decider,
                code_proposer=fake_code_proposer,
            )

            self.assertFalse(summary["goal_achieved"])
            self.assertEqual(summary["stop_reason"], "staged_candidate_for_holdout")
            self.assertEqual(summary["final_recall"], 0.70)
            self.assertEqual(summary["promoted_generations"], [])
            self.assertTrue(seen_prior_rejections[-1])
            self.assertIn("POLICY = 'v1'", pr_file.read_text(encoding="utf-8"))
            staged = Path(summary["generations"][-1]["evolution"]["staged_dir"])
            self.assertIn("POLICY = 'v3'", (staged / "code.patch").read_text())

    def test_stage_candidate_promotion_mode_does_not_mutate_live_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo, pr_file = _init_mini_rsi_repo(root, "v1")
            live_store = root / "live.json"
            live_store.write_text("[]\n", encoding="utf-8")

            res = run_autonomous_evolution(
                repo_root=repo,
                methods_base=HERE.parent / "rsi-analysis" / "rsi_analysis" / "resources" / "methods.json",
                current_store=live_store,
                work_dir=root / "stage_work",
                baseline_suite={"total_cases": 5, "recall": 0.4, "defect_recall": 0.4, "false_positives": 0, "total_controller_errors": 2},
                decider=lambda ctx: {
                    "strategy": "CODE_EVOLVE",
                    "promotion_mode": "STAGE_CANDIDATE",
                    "rationale": "Small sample size; stage for batch regression",
                    "target_files": ["rsi-analysis/rsi_analysis/core/prompts.py"],
                    "focus_guidance": "Stage candidate patch.",
                },
                code_proposer=lambda ctx, err: {
                    "rationale": "stage v2",
                    "edits": [{"path": "rsi-analysis/rsi_analysis/core/prompts.py", "target": "POLICY = 'v1'", "replacement": "POLICY = 'v2'"}],
                },
                candidate_evaluator=lambda store, patch: {
                    "total_cases": 5, "recall": 0.8, "defect_recall": 0.8, "false_positives": 0, "total_controller_errors": 2,
                },
                run_tests=False,
                promote=True,
                log_path=root / "stage_log.jsonl",
            )
            self.assertFalse(res["promoted"])
            self.assertTrue(res["staged"])
            self.assertTrue((Path(res["staged_dir"]) / "code.patch").is_file())
            # Live repo must remain completely untouched when LLM chose STAGE_CANDIDATE!
            self.assertEqual(pr_file.read_text(encoding="utf-8"), "POLICY = 'v1'\n")

    def test_strip_mock_verification_fields_and_mock_only_detector(self) -> None:
        from rsi_orchestrator.evolution.benchmark_suite import _strip_mock_verification_fields
        from rsi_orchestrator.evolution.safeguards import check_patch_allowlist

        rep_mock_only = {
            "issues": [
                {"id": "I1", "status": "refuted", "runtime_verdict": "REFUTED"},
                {"id": "M1", "status": "supported", "probe_category": "cann_op_contract", "runtime_verdict": "CONFIRMED"},
            ],
            "active_mock_probes": [{"issue_id": "M1", "status": "CONFIRMED"}],
            "pr_verdict": {"decision": "REQUEST_CHANGES", "blocking_issue_ids": ["M1"]},
        }
        cleaned = _strip_mock_verification_fields(rep_mock_only)
        self.assertNotIn("active_mock_probes", cleaned)
        self.assertEqual([i["id"] for i in cleaned["issues"]], ["I1"])
        self.assertNotIn("runtime_verdict", cleaned["issues"][0])
        self.assertEqual(cleaned["pr_verdict"]["decision"], "APPROVE")
        self.assertEqual(cleaned["pr_verdict"]["blocking_issue_ids"], [])

        rep_static_plus_mock = {
            "issues": [
                {"id": "I1", "status": "supported", "runtime_verdict": "CONFIRMED"},
                {"id": "M1", "status": "supported", "probe_category": "torch_compile", "runtime_verdict": "CONFIRMED"},
            ],
            "pr_verdict": {"decision": "REQUEST_CHANGES", "blocking_issue_ids": ["I1", "M1"]},
        }
        cleaned2 = _strip_mock_verification_fields(rep_static_plus_mock)
        self.assertEqual(cleaned2["pr_verdict"]["decision"], "REQUEST_CHANGES")
        self.assertEqual(cleaned2["pr_verdict"]["blocking_issue_ids"], ["I1"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mock_patch = root / "mock.patch"
            mock_patch.write_text(
                "--- a/rsi-orchestrator/rsi_orchestrator/verification/active_mock_probe.py\n"
                "+++ b/rsi-orchestrator/rsi_orchestrator/verification/active_mock_probe.py\n"
                "@@ -1 +1 @@\n-a\n+b\n",
                encoding="utf-8",
            )
            mixed_patch = root / "mixed.patch"
            mixed_patch.write_text(
                mock_patch.read_text() +
                "--- a/rsi-analysis/rsi_analysis/core/prompts.py\n"
                "+++ b/rsi-analysis/rsi_analysis/core/prompts.py\n"
                "@@ -1 +1 @@\n-a\n+b\n",
                encoding="utf-8",
            )
            for patch in (mock_patch, mixed_patch):
                self.assertFalse(check_patch_allowlist(patch.read_text())["allowed"])

    def test_mechanism_judge_and_precise_probe_evidence(self) -> None:
        from rsi_orchestrator.verification.active_mock_probe import inject_confirmed_probes_into_report
        from rsi_orchestrator.evolution.benchmark_suite import grade_case_report

        rep = inject_confirmed_probes_into_report(
            {"issues": [], "pr_verdict": {"decision": "APPROVE"}},
            [{
                "issue_id": "M1",
                "category": "tensor_shape_boundary",
                "status": "CONFIRMED",
                "entry": "vllm_ascend.quantization.w4a8.AscendW4A8",
                "files": ["vllm_ascend/quantization/w4a8.py", "vllm_ascend/worker/v2/model_runner.py"],
                "detail": "shape mismatch in w4a8",
            }],
        )
        ev_paths = [e["path"] for e in rep["issues"][0]["evidence"]]
        self.assertEqual(ev_paths, ["vllm_ascend/quantization/w4a8.py"])

        case = {
            "id": "demo-pr-1",
            "kind": "pr_positive",
            "expected_decision": "REQUEST_CHANGES",
            "ground_truth": {"fix_pr_number": 2, "overlap_files": ["vllm_ascend/worker/v2/model_runner.py"]},
        }
        g_same = grade_case_report(
            rep, case,
            mechanism_judge=lambda c, iss: {"verdict": "SAME_MECHANISM", "matched_issue_ids": ["M1"], "reason": "same root cause"},
        )
        self.assertTrue(g_same["hit"])
        self.assertEqual(g_same["outcome"], "HIT")
        self.assertEqual(g_same["mechanism_judge"]["verdict"], "SAME_MECHANISM")

        g_other = grade_case_report(
            rep, case,
            mechanism_judge=lambda c, iss: {"verdict": "OTHER_DEFECT", "matched_issue_ids": [], "reason": "different bug in w4a8"},
        )
        self.assertFalse(g_other["hit"])
        self.assertEqual(g_other["outcome"], "PARTIAL_OTHER_DEFECT")

    def test_outer_loop_eval_only_and_working_pool_pruning_on_regression(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo, _ = _init_mini_rsi_repo(root, "v1")
            live_store = root / "learned_methods.json"
            live_store.write_text("[]\n", encoding="utf-8")
            working_store = root / "working_methods.json"
            working_store.write_text(
                json.dumps([{"method_id": "ownership", "id": "bad_daily_rule", "steps": ["x"], "sources": [{"case_id": "d1"}]}]),
                encoding="utf-8",
            )
            suite_path = root / "suite.json"
            suite_path.write_text(json.dumps({"repo": "demo", "rolling_blind_pool": []}), encoding="utf-8")

            def fake_runner(store: Path, out_d: Path, patch_p: Path | None) -> dict:
                entries = json.loads(store.read_text(encoding="utf-8")) if store.is_file() else []
                is_bad = any(e.get("id") == "bad_daily_rule" for e in entries)
                return {
                    "scorecard": {
                        "total_cases": 10,
                        "recall": 0.60 if is_bad else 0.96,
                        "defect_recall": 0.60 if is_bad else 0.96,
                        "false_positives": 1 if is_bad else 0,
                        "total_controller_errors": 0,
                        "cases": [],
                    },
                    "diagnosis": {},
                }

            # 1. Working pool causes FP/regression -> outer_loop automatically prunes working_store
            s_audit = outer_loop.run_goal_driven_outer_loop(
                suite_path=suite_path,
                work_dir=root / "audit_work",
                target_recall=0.95,
                max_generations=1,
                repo_root=repo,
                methods_base=HERE.parent / "rsi-analysis" / "rsi_analysis" / "resources" / "methods.json",
                methods_store=live_store,
                working_store=working_store,
                log_path=root / "log.jsonl",
                run_tests=False,
                suite_runner=fake_runner,
            )
            self.assertEqual(s_audit["working_pool_audit"]["status"], "pruned_on_regression")
            self.assertEqual(json.loads(working_store.read_text()), [])
            self.assertTrue(s_audit["goal_achieved"])

            # 2. --eval-only runs single batch pass without generations
            s_eval = outer_loop.run_goal_driven_outer_loop(
                suite_path=suite_path,
                work_dir=root / "eval_work",
                eval_only=True,
                verify_mock=True,
                repo_root=repo,
                methods_store=live_store,
                suite_runner=fake_runner,
            )
            self.assertEqual(s_eval["stop_reason"], "eval_only_completed")
            self.assertTrue(s_eval["verify_mock"])
            self.assertEqual(s_eval["generations_attempted"], 0)


if __name__ == "__main__":
    unittest.main()
