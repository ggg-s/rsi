"""Tests that use only the standalone Mock package and Python's standard library."""

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from rsi_mock.mock_dist_fixtures import patch_parallel_groups
from rsi_mock.pr_mock_e2e import run_experiment


class ExecutionTests(unittest.TestCase):
    def test_local_before_after_records_hits_without_modifying_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "source"
            repo.mkdir()
            source = repo / "cache.py"
            source.write_text("def released(): return False\n")
            script = root / "case.py"
            script.write_text(
                "from cache import released\n"
                "def run_e2e(phase):\n"
                "    return {'status': 'NOT_TRIGGERED' if released() else 'CONFIRMED'}\n"
            )
            patch = root / "fix.patch"
            patch.write_text("--- a/cache.py\n+++ b/cache.py\n@@ -1 +1 @@\n"
                             "-def released(): return False\n+def released(): return True\n")
            output = root / "evidence.json"
            result = run_experiment(pr_id="test", pr_repo=repo, case_script=script, fix_patch=patch,
                                    executor="local", evidence_out=output, target_entry="cache.released")
            self.assertEqual(json.loads(output.read_text()), result)
            self.assertEqual(result["schema"], "rsi.execution/v1")
            self.assertEqual(result["before_fix"]["status"], "CONFIRMED")
            self.assertEqual(result["after_fix"]["status"], "NOT_TRIGGERED")
            self.assertEqual(result["before_fix"]["target_entry_hits"], 1)
            self.assertEqual(result["after_fix"]["target_entry_hits"], 1)
            self.assertNotIn("verdict", result)
            self.assertNotIn("gate", result)
            self.assertEqual(source.read_text(), "def released(): return False\n")

    def test_patch_parallel_groups_stubs_and_restores(self) -> None:
        fake_mod = types.ModuleType("vllm.distributed.parallel_state")
        fake_mod.get_ep_group = lambda: "orig_ep"
        with mock.patch.dict(sys.modules, {"vllm.distributed.parallel_state": fake_mod}):
            with patch_parallel_groups(dp_size=8, ep_size=16, tp_size=2) as groups:
                self.assertEqual(fake_mod.get_ep_group().world_size, 16)
                self.assertEqual(fake_mod.get_dp_group().world_size, 8)
                self.assertEqual(groups["tp"].world_size, 2)
            self.assertEqual(fake_mod.get_ep_group(), "orig_ep")
            self.assertFalse(hasattr(fake_mod, "get_dp_group"))

    def test_sglang_parallel_groups(self):
        fake_sg = types.ModuleType("sglang.srt.distributed.parallel_state")
        with mock.patch.dict(sys.modules, {"sglang.srt.distributed.parallel_state": fake_sg}):
            with patch_parallel_groups(ep_size=16, tp_size=4):
                self.assertEqual(fake_sg.get_moe_expert_parallel_group().world_size, 16)
                self.assertEqual(fake_sg.get_tensor_model_parallel_group().world_size, 4)

    def test_top_level_pr_mock_e2e_wrapper_exists(self) -> None:
        wrapper = Path(__file__).resolve().parents[1] / "pr_mock_e2e.py"
        self.assertTrue(wrapper.is_file())


class SglangRuntimeTests(unittest.TestCase):
    def test_sglang_patch_and_target_hits_in_both_layouts(self):
        for prefix in ("python/", ""):
            with self.subTest(prefix=prefix), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                repo = root / "repo"
                pkg = repo / prefix / "sglang"
                (pkg / "srt").mkdir(parents=True)
                (pkg / "__init__.py").touch()
                (pkg / "srt/__init__.py").touch()
                path = prefix + "sglang/srt/cache.py"
                (repo / path).write_text("def capacity(): return -1\n")
                script = root / "probe.py"
                script.write_text("from sglang.srt.cache import capacity\n"
                                  "def run_e2e(phase): return {'observed': capacity(), 'status': 'MEASURED'}\n")
                fix = root / "fix.patch"
                fix.write_text(f"--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n"
                               "-def capacity(): return -1\n+def capacity(): return 0\n")
                evidence = run_experiment(pr_id="sg", pr_repo=repo, case_script=script, fix_patch=fix,
                                          executor="local", target_entry="sglang.srt.cache.capacity")
                self.assertIsNone(evidence["vllm_env_adapter"])
                self.assertEqual(evidence["sglang_env_adapter"]["source_root"], prefix.rstrip("/") or ".")
                for phase, value in (("before_fix", -1), ("after_fix", 0)):
                    self.assertEqual(evidence[phase]["observed"], value)
                    self.assertEqual(evidence[phase]["target_entry_hits"], 1)
