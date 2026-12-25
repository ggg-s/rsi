"""Exercise strategy edits against real package copies without changing the checkout."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from rsi_orchestrator.evolution import code_policy as policy, outer_loop, safeguards, self_iterate, strategy_cases

ROOT = Path(__file__).resolve().parents[2]


def direct(cid, operation, inputs, output, field=(), control=False):
    return dict(id=cid, operation=operation, inputs=inputs, expected_output=output,
                field=list(field), expected_decision="APPROVE" if control else "REQUEST_CHANGES")


class StrategyEvolutionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_missing_target_is_returned_to_the_decider(self):
        def decide(ctx):
            if "previous_attempt_error" not in ctx:
                return {"strategy": "CODE_EVOLVE"}
            self.assertIn(policy.DECISION_PROMPTS, ctx["allowed_code_files"])
            return {"strategy": "CODE_EVOLVE", "target_files": [policy.RUNTIME]}

        result = self_iterate.decide_evolution_strategy(decider=decide)
        self.assertEqual(result["target_files"], [policy.RUNTIME])
        result = self_iterate.decide_evolution_strategy(decider=lambda ctx: {"strategy": "JOINT_EVOLVE"})
        self.assertEqual(result["strategy"], "NO_OP")
        self.assertEqual(result["target_files"], [])

    def test_direct_cases_still_resolve_after_source_discovery(self):
        for path, names in policy.BODIES.items():
            text = (ROOT / path).read_text()
            _, entries = policy._extract(text, names)
            self.assertEqual(set(entries), set(names))
            self.assertEqual(policy.validate_source(path, text, text), [])

    def test_combined_decision_prompt_and_analysis_edit(self):
        prompt = policy.DECISION_PROMPTS
        original = 'STRATEGY = "Review the evidence."\n'
        updated = 'STRATEGY = "Compare alternatives."\n'
        before = 'def _path_to_module(path):\n    return path\n'
        after = before.replace("return path", 'return path.removesuffix(".py")')
        for path, text in [(prompt, original), (policy.STATIC, before)]:
            (self.root / path).parent.mkdir(parents=True)
            (self.root / path).write_text(text)
        edit = self.root / "proposal.json"
        result = self_iterate.evolve_code_patch(
            repo_root=self.root, target_files=[prompt, policy.STATIC], out_patch_path=edit, run_tests=False,
            proposer=lambda ctx, err: {"edits": [
                {"path": prompt, "target": original, "replacement": updated},
                {"path": policy.STATIC, "target": before, "replacement": after},
            ]})
        self.assertTrue(result["passed"], result)
        case = direct("path", "_path_to_module", {"path": "a.py"}, "a")
        self.assertFalse(strategy_cases.evaluate(case, self.root)["hit"])
        with safeguards.analysis_copy(self.root, edit) as source:
            self.assertEqual((source.parent / prompt).read_text(), updated)
            self.assertTrue(strategy_cases.evaluate(case, source.parent)["hit"])
        self.assertEqual((self.root / prompt).read_text(), original)
        with self.assertRaises(ValueError):
            safeguards.framework.encode(self.root, {prompt: updated + "import os\n", policy.STATIC: after})

    def test_probe_policy_and_source_fixtures_are_directly_testable(self):
        cases = [
            direct("probe", "rank_probe_targets", dict(prod_py=["x.py"], lower_diff="sync",
                   modified_funcs=[], modified_classes=[], rules=[["dist", [], ["sync"]]]),
                   "dist", [0, "category"]),
            direct("cycle", "_detect_import_cycles", {"sources": {"x.py": "pass"}, "changed_py": ["x.py"]}, []),
        ]
        with safeguards.analysis_copy(ROOT, None) as source:
            for case in cases:
                self.assertTrue(strategy_cases.evaluate(case, source.parent)["hit"])

    def test_real_function_changes_reach_worker_only_in_candidate(self):
        fixtures = [
            (policy.ROTATION, '("phase", "issue") if self.last_kind', '("issue", "phase") if self.last_kind',
             direct("rotation", "WorkRotation.choose", {"issues": {"I1": {}}, "coverage": {}}, "issue", ["kind"])),
            (policy.SWARM, 'review.get("verdict") or "KEEP"', 'review.get("verdict") or "DOWNGRADE_NEEDS_VERIFY"',
             direct("critic", "_critic_recommendation", {"issue": {}, "review": {}}, "DOWNGRADE_NEEDS_VERIFY")),
            (policy.DISTRIBUTED, "return tensor\n\n    def all_gather", "return tensor * self.world_size\n\n    def all_gather",
             direct("mock", "FakeProcessGroup.all_reduce", {"init": {"world_size": 4}, "tensor": 5}, 20)),
            (policy.STREAM, "return True  # FI-L3 CP54", "return False  # FI-L3 CP54",
             direct("stream", "FakeStream.query", {}, False)),
        ]
        for path, before, after, case in fixtures:
            with self.subTest(case=case["id"]):
                edit = self.root / "proposal.patch"
                original = (ROOT / path).read_bytes()
                result = self_iterate.evolve_code_patch(
                    repo_root=ROOT, target_files=[path], out_patch_path=edit, run_tests=False,
                    proposer=lambda context, error: {"edits": [{"path": path, "target": before, "replacement": after}]})
                self.assertTrue(result["passed"], result)
                self.assertEqual(safeguards.strategy_name(ROOT, edit), case["operation"])
                self.assertFalse(strategy_cases.evaluate(case, ROOT)["hit"])
                with safeguards.analysis_copy(ROOT, edit) as source:
                    self.assertTrue(strategy_cases.evaluate(case, source.parent)["hit"])
                self.assertEqual(original, (ROOT / path).read_bytes())

    def test_protected_code_in_same_file_and_runtime_access_blocked(self):
        for path, old, new in [
            (policy.ROTATION, "def complete(arguments):", "def complete(arguments):\n        return True"),
            (policy.SWARM, 'if verdict not in ("KEEP"', 'if False and verdict not in ("KEEP"'),
            (policy.STREAM, '_hook_call("wait_event", ev, self)', 'return None'),
            (policy.DISTRIBUTED, "return tensor", 'return open("file")'),
            (policy.SWARM, "return 20 -", "import os\n        return 20 -"),
            (policy.SWARM, "def _critic_context(supported):", "def _critic_context(supported, extra=None):"),
        ]:
            original = (ROOT / path).read_text()
            self.assertIn(old, original)
            with self.subTest(old=old), self.assertRaises(ValueError):
                policy.strategy_diff(path, original, original.replace(old, new, 1))

    def test_unrelated_gain_and_relabelled_inputs_do_not_count(self):
        candidate = {"cases": [{"case_id": "other", "hit": True}]}
        with self.assertRaises(ValueError):
            strategy_cases.require_gain("_critic_context", {"cases": []}, candidate)
        case = direct("first", "_critic_context", {"supported": []}, [])
        with self.assertRaises(ValueError):
            safeguards._identities([case, dict(case, id="changed", field=["issues"], expected_output=None)])

    def test_mock_release_uses_real_development_and_sealed_comparisons(self):
        import os

        for name in ("rsi-analysis", "rsi-mock"):
            shutil.copytree(ROOT / name, self.root / name, symlinks=(os.name != "nt"),
                            ignore_dangling_symlinks=True,
                            ignore=shutil.ignore_patterns("mock-runtime", "mock-hardening", "__pycache__", ".venv"))
        target = self.root / policy.DISTRIBUTED
        correct = "world_size_across_dp = world_size * dp_size"
        broken = "world_size_across_dp = world_size"
        target.write_text(target.read_text().replace(correct, broken))
        def example(cid, tp, dp, control=False):
            return direct(cid, "make_vllm_config", {"tp_size": tp, "dp_size": dp}, tp * dp,
                          ["parallel_config", "world_size_across_dp"], control=control)
        store = self.root / "live.json"
        store.write_text("[]")
        train = self.root / "development.json"
        test = self.root / "sealed.json"
        train.write_text(json.dumps({"regression_pool": [example("dev", 2, 3)]}))
        test.write_text(json.dumps({"rolling_blind_pool": [example("sealed_target", 4, 5),
                                                             example("sealed_control", 2, 1, True)]}))
        def proposer(ctx, err):
            self.assertNotIn("sealed_target", json.dumps(ctx))
            return {"edits": [{"path": policy.DISTRIBUTED, "target": broken, "replacement": correct}]}
        # Suppress recursive discovery of this very test. Evaluation still invokes real subprocesses.
        with patch.object(self_iterate, "_run_component_tests", return_value=subprocess.CompletedProcess([], 0)):
            summary = outer_loop.run_goal_driven_outer_loop(
                repo_root=self.root, suite_path=train, holdout_suite=test, methods_store=store,
                work_dir=self.root / "runs", log_path=self.root / "log", provider="chat",
                decider=lambda ctx: {"strategy": "CODE_EVOLVE", "target_files": [policy.DISTRIBUTED]},
                code_proposer=proposer)
        self.assertEqual(summary["promoted_generations"], [1], summary)
        self.assertIn(correct, target.read_text())
        self.assertNotIn("sealed_target", (self.root / "log").read_text())
