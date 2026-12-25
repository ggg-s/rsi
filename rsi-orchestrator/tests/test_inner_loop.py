"""End-to-end unit tests for Module 3 (`inner_loop.py`)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rsi_orchestrator.evolution.inner_loop as inner_loop

HERE = Path(__file__).resolve().parent.parent


def _make_sample_repo(root: Path) -> Path:
    repo = root / "target_repo"
    pkg = repo / "engine"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "cache.py").write_text(
        "def append_slot(slots, max_slots, used):\n"
        "    slots.append(0)\n"
        "    return len(slots)\n"
        "\n"
        "def safe_divide(a, b):\n"
        "    if b == 0:\n"
        "        return 0\n"
        "    return a / b\n",
        encoding="utf-8",
    )
    return repo


def _sample_repro_synth(issue: dict, snippets: list[dict], prev_err: str | None) -> dict:
    if issue["id"] == "I1":
        return {
            "entry": "engine.cache.append_slot",
            "case_script": (
                "from engine.cache import append_slot\n"
                "def run_e2e(phase: str) -> dict:\n"
                "    slots = [1, 2]\n"
                "    n = append_slot(slots, max_slots=2, used=2)\n"
                "    if n > 2:\n"
                "        return {'status': 'CONFIRMED', 'detail': f'len={n}>2', 'entry': 'engine.cache.append_slot'}\n"
                "    return {'status': 'NOT_TRIGGERED', 'detail': f'len={n}<=2', 'entry': 'engine.cache.append_slot'}\n"
            ),
            "fix_patch": (
                "--- a/engine/cache.py\n"
                "+++ b/engine/cache.py\n"
                "@@ -1,3 +1,4 @@\n"
                " def append_slot(slots, max_slots, used):\n"
                "-    slots.append(0)\n"
                "+    if used < max_slots:\n"
                "+        slots.append(0)\n"
                "     return len(slots)\n"
            ),
        }
    return {
        "entry": "engine.cache.safe_divide",
        "case_script": (
            "from engine.cache import safe_divide\n"
            "def run_e2e(phase: str) -> dict:\n"
            "    if safe_divide(10, 0) == 0:\n"
            "        return {'status': 'NOT_TRIGGERED', 'detail': 'guarded', 'entry': 'engine.cache.safe_divide'}\n"
            "    return {'status': 'CONFIRMED', 'detail': 'crashed', 'entry': 'engine.cache.safe_divide'}\n"
        ),
        "fix_patch": "",
    }


def _sample_reflect_proposer(pkt: dict, feedback: list[dict] | None) -> list[dict]:
    return [
        {
            "method_id": "cursor_and_flow_conservation",
            "case_ids": ["target_repo-i1"],
            "refinement": {
                "id": "guard_append_before_capacity_limit",
                "phases": ["kv_transfer"],
                "when": "A fixed-capacity buffer appends a dummy entry.",
                "steps": ["Verify current length is strictly below max capacity before appending."],
                "countercheck": "Check caller enforces slack before calling append.",
                "example": "Unconditional append overflows max capacity.",
            },
        },
        {
            "method_id": "coordinate_and_scale_mapping",
            "case_ids": ["target_repo-i2"],
            "refinement": {
                "id": "verify_inline_zero_denominator_guard",
                "phases": ["prefill"],
                "when": "Checking a potential zero-division in scaling helpers.",
                "steps": ["Check all early-return zero guards before reporting division by zero."],
                "countercheck": "Refute zero-division if an explicit zero guard returns a safe default.",
                "example": "Early zero check prevents division by zero.",
            },
        },
    ]


class InnerLoopTests(unittest.TestCase):
    def test_inner_loop_end_to_end_stages_without_promotion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = _make_sample_repo(root)
            live_store = root / "learned_methods.json"
            live_store.write_text("[]\n", encoding="utf-8")
            log_path = root / "iteration_log.jsonl"

            def fake_analyzer(target_repo: Path, store_path: Path, out_file: Path) -> Path:
                entries = json.loads(store_path.read_text(encoding="utf-8")) if store_path.is_file() else []
                has_fp_guard = any(e.get("id") == "verify_inline_zero_denominator_guard" for e in entries)
                report = {
                    "model_rounds": 6,
                    "investigation_status": "converged",
                    "analysis_stats": {"controller_errors": 0},
                    "issues": [
                        {
                            "id": "I1",
                            "phase": "kv_transfer",
                            "status": "supported",
                            "question": "append_slot overflows max_slots",
                            "configuration": "used == max_slots",
                            "decision": "overflow",
                            "evidence": [{"path": "engine/cache.py", "start_line": 1, "end_line": 3}],
                        },
                        {
                            "id": "I2",
                            "phase": "prefill",
                            "status": "refuted" if has_fp_guard else "supported",
                            "question": "safe_divide zero denominator",
                            "configuration": "b == 0",
                            "decision": "zero guard verified" if has_fp_guard else "crash",
                            "evidence": [{"path": "engine/cache.py", "start_line": 5, "end_line": 8}],
                        },
                    ],
                }
                out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
                return out_file

            summary = inner_loop.run_inner_loop(
                target_repo=repo,
                work_dir=root / "work",
                methods_base=HERE.parent / "rsi-analysis" / "rsi_analysis" / "resources" / "methods.json",
                methods_store=live_store,
                log_path=log_path,
                max_iterations=3,
                run_tests=False,
                analyzer=fake_analyzer,
                repro_synthesizer=_sample_repro_synth,
                reflect_proposer=_sample_reflect_proposer,
            )

            self.assertFalse(summary["converged"])
            self.assertEqual(summary["stop_reason"], "staged_candidate_for_batch_regression")
            self.assertEqual(summary["iterations_run"], 1)
            self.assertEqual(summary["promoted_generations"], [])

            r1 = summary["rounds"][0]
            self.assertEqual(r1["baseline_score"]["false_positives"], 1)
            self.assertEqual(r1["candidate_score"]["false_positives"], 0)
            self.assertEqual(r1["candidate_score"]["recall"], 1.0)
            self.assertTrue(r1["gate"]["passed"])

            self.assertEqual(json.loads(live_store.read_text()), [])
            promoted = json.loads((Path(r1["staged_dir"]) / "learned_methods.json").read_text())
            self.assertEqual(len(promoted), 2)
            # Ledger recorded promotion
            ledger = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(ledger[0]["decision"], "passed_dry_run")
            self.assertIsNone(ledger[0]["generation"])

    def test_inner_loop_rejects_and_rolls_back_when_fp_persists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = _make_sample_repo(root)
            live_store = root / "learned_methods.json"
            live_store.write_text("[]\n", encoding="utf-8")
            log_path = root / "iteration_log.jsonl"

            def stubborn_analyzer(target_repo: Path, store_path: Path, out_file: Path) -> Path:
                # Always emits FP I2 even with candidate store -> gate MUST reject & roll back
                report = {
                    "model_rounds": 6,
                    "investigation_status": "converged",
                    "analysis_stats": {"controller_errors": 0},
                    "issues": [
                        {
                            "id": "I1",
                            "phase": "kv_transfer",
                            "status": "supported",
                            "question": "append_slot overflows max_slots",
                            "decision": "overflow",
                            "evidence": [{"path": "engine/cache.py", "start_line": 1, "end_line": 3}],
                        },
                        {
                            "id": "I2",
                            "phase": "prefill",
                            "status": "supported",
                            "question": "safe_divide zero denominator",
                            "decision": "crash",
                            "evidence": [{"path": "engine/cache.py", "start_line": 5, "end_line": 8}],
                        },
                    ],
                }
                out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
                return out_file

            summary = inner_loop.run_inner_loop(
                target_repo=repo,
                work_dir=root / "work",
                methods_base=HERE.parent / "rsi-analysis" / "rsi_analysis" / "resources" / "methods.json",
                methods_store=live_store,
                log_path=log_path,
                max_iterations=3,
                run_tests=False,
                analyzer=stubborn_analyzer,
                repro_synthesizer=_sample_repro_synth,
                reflect_proposer=_sample_reflect_proposer,
            )

            self.assertFalse(summary["converged"])
            self.assertEqual(summary["stop_reason"], "gate_rejected_rolled_back")
            self.assertEqual(summary["promoted_generations"], [])
            # Live store remained completely untouched
            self.assertEqual(json.loads(live_store.read_text(encoding="utf-8")), [])
            ledger = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(ledger[0]["decision"], "rejected")

    def test_inner_loop_llm_decides_code_evolve_and_stages(self) -> None:
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target_repo = _make_sample_repo(root)
            rsi_repo = root / "rsi_repo"
            (rsi_repo / "rsi-analysis" / "rsi_analysis" / "core").mkdir(parents=True)
            pr_file = rsi_repo / "rsi-analysis" / "rsi_analysis" / "core" / "prompts.py"
            pr_file.write_text("POLICY = 'gen3'\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(rsi_repo), "init", "-q"], check=True)
            subprocess.run(["git", "-C", str(rsi_repo), "config", "user.email", "test@rsi.local"], check=True)
            subprocess.run(["git", "-C", str(rsi_repo), "config", "user.name", "RSI Test"], check=True)
            subprocess.run(["git", "-C", str(rsi_repo), "add", "."], check=True)
            subprocess.run(["git", "-C", str(rsi_repo), "commit", "-q", "-m", "init"], check=True)

            live_store = root / "learned_methods.json"
            live_store.write_text("[]\n", encoding="utf-8")
            log_path = root / "iteration_log.jsonl"
            call_count = [0]

            def two_step_analyzer(repo_p: Path, store_p: Path, out_file: Path) -> Path:
                call_count[0] += 1
                is_candidate = call_count[0] >= 2
                report = {
                    "model_rounds": 6,
                    "investigation_status": "converged",
                    "analysis_stats": {"controller_errors": 0},
                    "issues": [
                        {
                            "id": "I1",
                            "phase": "kv_transfer",
                            "status": "supported",
                            "question": "append_slot overflows max_slots",
                            "decision": "overflow",
                            "evidence": [{"path": "engine/cache.py", "start_line": 1, "end_line": 3}],
                        },
                        {
                            "id": "I2",
                            "phase": "prefill",
                            "status": "refuted" if is_candidate else "supported",
                            "question": "safe_divide zero denominator",
                            "decision": "guarded" if is_candidate else "crash",
                            "evidence": [{"path": "engine/cache.py", "start_line": 5, "end_line": 8}],
                        },
                    ],
                }
                out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
                return out_file

            summary = inner_loop.run_inner_loop(
                target_repo=target_repo,
                work_dir=root / "work",
                methods_base=HERE.parent / "rsi-analysis" / "rsi_analysis" / "resources" / "methods.json",
                methods_store=live_store,
                log_path=log_path,
                repo_root=rsi_repo,
                max_iterations=2,
                run_tests=False,
                analyzer=two_step_analyzer,
                repro_synthesizer=_sample_repro_synth,
                strategy_decider=lambda ctx: {
                    "strategy": "CODE_EVOLVE",
                    "rationale": "FP caused by prompt directive",
                    "target_files": ["rsi-analysis/rsi_analysis/core/prompts.py"],
                    "focus_guidance": "Upgrade policy to gen4.",
                },
                code_proposer=lambda ctx, err: {
                    "rationale": "upgrade prompt policy",
                    "edits": [{"path": "rsi-analysis/rsi_analysis/core/prompts.py", "target": "POLICY = 'gen3'", "replacement": "POLICY = 'gen4'"}],
                },
            )
            self.assertFalse(summary["converged"])
            self.assertEqual(summary["rounds"][0]["strategy_decision"]["strategy"], "CODE_EVOLVE")
            self.assertEqual(summary["promoted_generations"], [])
            self.assertIn("POLICY = 'gen3'", pr_file.read_text(encoding="utf-8"))
            staged = Path(summary["rounds"][0]["staged_dir"]) / "code.patch"
            self.assertIn("POLICY = 'gen4'", staged.read_text())

    def test_daily_working_pool_accumulates_across_runs_and_eval_only_uses_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = _make_sample_repo(root)
            official_store = root / "learned_methods.json"
            official_store.write_text("[]\n", encoding="utf-8")
            working_store = root / "working_methods.json"
            staged_queue = root / "staged_queue.jsonl"
            log_path = root / "iteration_log.jsonl"

            seen_has_fp_guard: list[bool] = []

            def fake_analyzer(target_repo: Path, store_path: Path, out_file: Path) -> Path:
                entries = json.loads(store_path.read_text(encoding="utf-8")) if store_path.is_file() else []
                has_fp_guard = any(e.get("id") == "verify_inline_zero_denominator_guard" for e in entries)
                seen_has_fp_guard.append(has_fp_guard)
                report = {
                    "model_rounds": 5,
                    "investigation_status": "converged",
                    "analysis_stats": {"controller_errors": 0},
                    "issues": [
                        {
                            "id": "I1", "phase": "kv_transfer", "status": "supported",
                            "question": "append_slot overflows max_slots", "configuration": "used == max_slots",
                            "decision": "overflow",
                            "evidence": [{"path": "engine/cache.py", "start_line": 1, "end_line": 3}],
                        },
                        {
                            "id": "I2", "phase": "prefill",
                            "status": "refuted" if has_fp_guard else "supported",
                            "question": "safe_divide zero denominator", "configuration": "b == 0",
                            "decision": "zero guard verified" if has_fp_guard else "crash",
                            "evidence": [{"path": "engine/cache.py", "start_line": 5, "end_line": 8}],
                        },
                    ],
                }
                out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
                return out_file

            # Run 1: daily inner loop learns into working_store without mutating official_store
            s1 = inner_loop.run_inner_loop(
                target_repo=repo,
                work_dir=root / "run1",
                methods_base=HERE.parent / "rsi-analysis" / "rsi_analysis" / "resources" / "methods.json",
                methods_store=official_store,
                working_store=working_store,
                staged_queue=staged_queue,
                log_path=log_path,
                max_iterations=1,
                run_tests=False,
                analyzer=fake_analyzer,
                repro_synthesizer=_sample_repro_synth,
                reflect_proposer=_sample_reflect_proposer,
            )
            self.assertEqual(s1["stop_reason"], "working_pool_updated")
            self.assertEqual(json.loads(official_store.read_text()), [])
            self.assertEqual(len(json.loads(working_store.read_text())), 2)
            self.assertTrue(staged_queue.is_file())

            # Run 2 (--eval-only): immediately loads working_store on Stage 1 (0 FP!) + runs rsi-mock
            seen_has_fp_guard.clear()
            s2 = inner_loop.run_inner_loop(
                target_repo=repo,
                work_dir=root / "run2",
                methods_base=HERE.parent / "rsi-analysis" / "rsi_analysis" / "resources" / "methods.json",
                methods_store=official_store,
                working_store=working_store,
                eval_only=True,
                run_tests=False,
                analyzer=fake_analyzer,
                repro_synthesizer=_sample_repro_synth,
            )
            self.assertEqual(s2["stop_reason"], "eval_only_completed")
            self.assertTrue(s2["converged"])
            self.assertEqual(seen_has_fp_guard, [True])
            self.assertEqual(s2["rounds"][0]["baseline_score"]["false_positives"], 0)

            def neutral_proposal(packet, feedback):
                proposal = _sample_reflect_proposer(packet, feedback)[0]
                proposal["method_id"] = "event_ordering"
                proposal["refinement"]["id"] = "additional_capacity_check"
                return [proposal]

            previous = working_store.read_bytes()
            neutral = inner_loop.run_inner_loop(
                target_repo=repo, work_dir=root / "neutral", methods_store=official_store,
                working_store=working_store, log_path=log_path, max_iterations=2, run_tests=False,
                analyzer=fake_analyzer, repro_synthesizer=_sample_repro_synth,
                reflect_proposer=neutral_proposal,
            )
            self.assertEqual(neutral["stop_reason"], "staged_candidate_for_batch_regression")
            self.assertEqual(neutral["iterations_run"], 1)
            self.assertEqual(working_store.read_bytes(), previous)


if __name__ == "__main__":
    unittest.main()
