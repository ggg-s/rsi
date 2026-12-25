"""Repository-level proposals are independent of the direct-operation fixture index."""
from pathlib import Path
import tempfile
import unittest

from rsi_orchestrator.evolution import code_policy as policy, framework, release, safeguards, self_iterate


class SourcePolicyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.old = policy.ANALYSIS + "core/previous.py"
        self.new = policy.ANALYSIS + "tools/new_routing.py"
        self.entry = policy.ANALYSIS + "inputs/source_selection.py"
        self.patch = self.root / "change.json"
        self.write(self.old, "def route(x): return x\n")
        self.write(self.entry, "from ..core.previous import route\n")

    def write(self, rel, text):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def test_unregistered_refactor_create_delete_and_next_generation(self):
        def decide(ctx):
            self.assertIn(self.entry, ctx["allowed_code_files"])
            self.assertNotIn(self.new, ctx["allowed_code_files"])
            return {"strategy": "CODE_EVOLVE", "target_files": [self.entry, self.new, self.old]}

        decision = self_iterate.decide_evolution_strategy(repo_root=self.root, decider=decide)
        self.assertEqual(decision["target_files"], [self.entry, self.new, self.old])
        result = self_iterate.evolve_code_patch(
            repo_root=self.root, target_files=decision["target_files"], out_patch_path=self.patch,
            run_tests=False, proposer=lambda ctx, err: {"edits": [
                {"path": self.entry, "target": "..core.previous", "replacement": "..tools.new_routing"},
                {"path": self.new, "action": "create", "content": "def route(x, bias=1): return x + bias\n"},
                {"path": self.old, "action": "delete"},
            ]})
        self.assertTrue(result["passed"], result)
        self.assertIsNone(result["operation"])
        with safeguards.analysis_copy(self.root, self.patch) as src:
            self.assertFalse((src.parent / self.old).exists())
            self.assertIn("bias=1", (src.parent / self.new).read_text())
            self.assertIn(self.new, policy.inventory(src.parent))
            self.assertNotIn(self.old, policy.inventory(src.parent))
            self.assertIn("..tools.new_routing", (src.parent / self.entry).read_text())
        self.assertTrue((self.root / self.old).exists())
        self.assertFalse((self.root / self.new).exists())
        (self.root / self.old).write_text("changed = True\n")
        with self.assertRaisesRegex(ValueError, "changed since proposal"):
            safeguards.changes(self.root, self.patch)

    def test_ordinary_function_in_mixed_module_and_protected_definition(self):
        base = 'def complete(arguments): return False\n\ndef route(x): return x\n'
        self.write(policy.ROTATION, base)
        valid = base.replace("route(x): return x", "route(x, bias=1): return x + bias")
        doc = framework.encode(self.root, {policy.ROTATION: valid})
        self.assertEqual(framework.validate(self.root, doc)[1], [])
        for invalid in (base.replace("False", "True"), base + "complete = route\n", None):
            with self.assertRaises(ValueError):
                framework.encode(self.root, {policy.ROTATION: invalid})

    def test_decision_and_loop_sources_are_available_but_grading_is_frozen(self):
        root = Path(__file__).resolve().parents[2]
        available = policy.inventory(root)
        for name in ("proposals", "inner_loop", "outer_loop"):
            self.assertIn(policy.EVOLUTION + name + ".py", available)
        blocked = [policy.ANALYSIS + "core/assessment.py", policy.EVOLUTION + "safeguards.py",
                   policy.EVOLUTION + "benchmark_suite.py", policy.EVOLUTION + "release.py",
                   policy.EVOLUTION + "self_iterate.py", policy.EVOLUTION + "code_policy.py",
                   policy.EVOLUTION + "ReLease.py", "rsi-mock/mock-hardening/check.py",
                   "rsi-analysis/tests/test_x.py", "rsi-analysis/../outside.py",
                   "rsi-orchestrator/rsi_orchestrator/evolution/__init__.py"]
        for target in blocked:
            with self.subTest(target=target):
                self.assertFalse(framework.permitted(root, target, {target}))
                with self.assertRaises(ValueError):
                    framework.encode(self.root, {self.new: "x = 1\n", target: "x = 2\n"})

    def test_publication_rolls_back_deletions_and_new_files(self):
        old, new = self.root / self.old, self.root / self.new
        original = old.read_bytes()
        with self.assertRaises(OSError):
            release._commit({old: None, new: b"x = 1\n"}, self.root, {})
        self.assertEqual(old.read_bytes(), original)
        self.assertFalse(new.exists())

    def test_bad_paths_or_executable_access_rejected_before_copy(self):
        (self.root / self.new).parent.symlink_to((self.root / self.old).parent, target_is_directory=True)
        self.assertFalse(framework.permitted(self.root, self.new))
        for candidate in ("import subprocess\n", "open('anything', 'w')\n", "from . import safeguards\n"):
            with self.assertRaises(ValueError):
                framework.encode(self.root, {self.entry: candidate})

    def test_unregistered_edit_needs_real_gain(self):
        self.patch.write_text(framework.encode(self.root, {self.entry: "def choose(x): return x\n"}))
        store = self.write("live.json", "[]\n")
        candidate = self.write("candidate.json", "[]\n")
        def evaluate(old, new):
            return self_iterate.evaluate_gate(
                self_iterate.METHODS_BASE, store, candidate, repo_root=self.root, worktree_patch=self.patch,
                baseline_suite={"cases": old, "total_cases": len(old)},
                candidate_suite={"cases": new, "total_cases": len(new)}, run_tests=False)

        miss = dict(case_id="C", hit=False, investigation_status="converged",
                    expected_decision="REQUEST_CHANGES", actual_decision="APPROVE")
        hit = dict(miss, hit=True, actual_decision="REQUEST_CHANGES")
        for old, new in [([], []), ([miss], [miss]), ([hit], [miss])]:
            self.assertFalse(evaluate(old, new)["passed"])
        self.assertEqual(evaluate([miss], [hit])["decision"], "passed_dry_run")
