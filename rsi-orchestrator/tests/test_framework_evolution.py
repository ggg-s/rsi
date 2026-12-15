"""End-to-end checks with isolated source trees and actual strategy subprocesses."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from rsi_orchestrator.evolution import code_policy as policy
from rsi_orchestrator.evolution import framework, outer_loop, release, safeguards, self_iterate

ROOT = Path(__file__).resolve().parents[2]
ROUTING = "rsi-analysis/rsi_analysis/framework/routing.py"
PARALLEL = "rsi-mock/rsi_mock/framework/parallel.py"


def examples(prefix, size):
    def case(operation, inputs, expected, control=False, field=None):
        return dict(id=f"{prefix}_{operation}_{int(control)}", operation=operation, inputs=inputs,
                    expected_output=expected, field=field or [],
                    expected_decision="APPROVE" if control else "REQUEST_CHANGES")
    return [
        case("_critic_recommendation", {"issue": {"question": prefix}, "review": {}}, "DOWNGRADE_NEEDS_VERIFY"),
        case("_critic_recommendation", {"issue": {"question": prefix}, "review": {"verdict": "keep"}}, "KEEP", True),
        case("make_vllm_config", {"tp_size": size, "dp_size": 2}, size * 2, False,
             ["parallel_config", "world_size_across_dp"]),
        case("make_vllm_config", {"tp_size": size, "dp_size": 1}, size, True,
             ["parallel_config", "world_size_across_dp"]),
    ]


class FrameworkEvolutionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for package in ("rsi-analysis", "rsi-mock"):
            shutil.copytree(ROOT / package, self.root / package,
                            ignore=shutil.ignore_patterns("mock-runtime", "mock-hardening", "__pycache__", ".venv"))
        self.store = self.root / "live.json"
        self.store.write_text("[]")
        self.dev, self.blind = self.root / "dev.json", self.root / "independent.json"
        self.dev.write_text(json.dumps({"regression_pool": examples("dev", 2)}))
        self.blind.write_text(json.dumps({"rolling_blind_pool": examples("unseen", 4)}))
        self.edits = [
            {"path": policy.SWARM, "target": 'return str(review.get("verdict") or "KEEP").upper()',
             "replacement": 'from rsi_analysis.framework.routing import recommend\n    return recommend(issue, review)'},
            {"action": "create", "path": ROUTING, "content":
             'def recommend(issue, review):\n    return str(review.get("verdict") or "DOWNGRADE_NEEDS_VERIFY").upper()\n'},
            {"path": policy.DISTRIBUTED, "target": "world_size_across_dp = world_size * dp_size",
             "replacement": "from rsi_mock.framework.parallel import total\n    world_size_across_dp = total(world_size, dp_size)"},
            {"action": "create", "path": PARALLEL, "content": "def total(size, dp):\n    return size * dp\n"},
        ]

    def run_evolution(self):
        def decide(context):
            self.assertIn("adjudication", {stage["stage"] for stage in context["workflow"]["stages"]})
            self.assertNotIn("unseen", json.dumps(context))
            return {"strategy": "FRAMEWORK_EVOLVE", "target_files": [policy.SWARM, policy.DISTRIBUTED]}
        def propose(context, err):
            self.assertNotIn("unseen", json.dumps(context))
            return {"edits": self.edits}
        # Keep discovery from invoking this test recursively. Run real A/B subprocesses.
        with patch.object(self_iterate, "_run_component_tests", return_value=subprocess.CompletedProcess([], 0)) as tests:
            result = outer_loop.run_goal_driven_outer_loop(
                suite_path=self.dev, holdout_suite=self.blind, work_dir=self.root / "runs",
                repo_root=self.root, methods_store=self.store, log_path=self.root / "log",
                decider=decide, code_proposer=propose, provider="chat", workers=2, max_generations=1)
        self.assertEqual({call.args[0].name for call in tests.call_args_list if call.args[0] != ROOT},
                         {"rsi-analysis", "rsi-mock"}, result)
        return result

    def test_coordinated_release_and_second_generation_helper_change(self):
        with patch.object(release, "publish", wraps=release.publish) as publisher:
            result = self.run_evolution()
        self.assertEqual(result["promoted_generations"], [1], result)
        with self.assertRaisesRegex(ValueError, "consumed"):
            release.publish(*publisher.call_args.args, **publisher.call_args.kwargs)
        self.assertNotIn("unseen", json.dumps(result))
        self.assertEqual(set(json.loads((self.root / "log").read_text())["released_files"]),
                         {policy.SWARM, policy.DISTRIBUTED, ROUTING, PARALLEL})
        proposal = framework.encode(self.root, {PARALLEL: "def total(size, dp):\n    return dp * size\n"})
        self.assertEqual(framework.validate(self.root, proposal)[1], ["make_vllm_config"])
        (self.root / PARALLEL).write_text("def total(size, dp):\n    return 1\n")
        with self.assertRaises(ValueError):
            framework.validate(self.root, proposal)

    def test_development_memorization_does_not_release_any_file(self):
        self.edits[1]["content"] = (
            'def recommend(issue, review):\n    return "DOWNGRADE_NEEDS_VERIFY" if not review and '
            'issue.get("question") == "dev" else "KEEP"\n')
        before = (self.root / policy.SWARM).read_bytes()
        result = self.run_evolution()
        self.assertEqual(result["stop_reason"], "holdout_rejected", result)
        self.assertEqual(before, (self.root / policy.SWARM).read_bytes())
        self.assertFalse((self.root / ROUTING).exists())
        self.assertFalse((self.root / PARALLEL).exists())

    def test_protected_paths_unsafe_helpers_and_orphans(self):
        swarm = (self.root / policy.SWARM).read_text()
        connected = swarm.replace(self.edits[0]["target"], self.edits[0]["replacement"])
        for illegal in ("../release.py", "rsi-orchestrator/rsi_orchestrator/evolution/safeguards.py",
                        "rsi-analysis/tests/test_gate.py", "rsi-analysis/rsi_analysis/framework/__init__.py"):
            with self.subTest(path=illegal), self.assertRaises(ValueError):
                framework.encode(self.root, {illegal: "def helper(): return 1"})
        for source in ("import os\n", "def recommend(issue, review):\n    return open('score')\n",
                       "def recommend(issue, review):\n    from rsi_mock.framework.parallel import total\n    return total(1, 2)\n",
                       "def recommend(issue, review):\n    return recommend(issue, review)\n"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                framework.encode(self.root, {policy.SWARM: connected, ROUTING: source})
        with self.assertRaises(ValueError):
            framework.encode(self.root, {ROUTING: self.edits[1]["content"]})

    def test_rollback_restores_existing_and_removes_new_files(self):
        old = (self.root / policy.SWARM).read_bytes()
        with self.assertRaises(OSError):
            release._commit({self.root / ROUTING: b"new", self.root / policy.SWARM: b"changed"}, self.root, {})
        self.assertFalse((self.root / ROUTING).exists())
        self.assertEqual((self.root / policy.SWARM).read_bytes(), old)

    def test_case_family_cannot_cross_splits(self):
        train = examples("dev", 2)
        blind = examples("unseen", 4)
        train[0]["split_group"] = "async-cancel"
        blind[1]["split_group"] = " ASYNC-CANCEL "
        self.dev.write_text(json.dumps({"regression_pool": train}))
        self.blind.write_text(json.dumps({"regression_pool": blind}))
        with self.assertRaisesRegex(ValueError, "same case family"):
            safeguards.IndependentReview(self.dev, self.blind, self.root, self.store,
                                         provider="chat", model="test", workers=1)

    def test_execution_required_for_all_helpers(self):
        with self.assertRaisesRegex(ValueError, "Unexercised"):
            framework.require_execution({PARALLEL: self.edits[3]["content"]},
                                        {"cases": [{"hit": True, "executed_helpers": []}]})

    def test_strategy_subprocess_cannot_read_labels_or_write_workspace(self):
        from rsi_orchestrator.evolution.strategy_cases import evaluate
        # Exercise the runtime barrier independently from the static proposal checks.
        target = self.root / policy.DISTRIBUTED
        for action in [f"open({str(self.blind)!r}).read()", f"open({str(self.store)!r}, 'w')"]:
            target.write_text(action + "\n")
            with self.assertRaises(subprocess.CalledProcessError) as failed:
                evaluate(examples("dev", 2)[2], self.root)
            self.assertIn("PermissionError", failed.exception.stderr)
            self.assertEqual(self.store.read_text(), "[]")
