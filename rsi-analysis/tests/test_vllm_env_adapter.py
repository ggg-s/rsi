"""Unit tests for automatic vLLM version adapter and ENV_MISMATCH classification."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from rsi_analysis.verification.auto_repro import _classify_verdict
from rsi_analysis.verification.vllm_env_adapter import (
    detect_required_vllm_spec,
    resolve_vllm_worktree,
)


class VllmEnvAdapterTest(unittest.TestCase):
    def test_detect_required_vllm_spec_from_pyproject_and_dockerfile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "pyproject.toml").write_text(
                'dependencies = ["vllm==0.30.0", "torch==2.11.0"]\n',
                encoding="utf-8",
            )
            (repo / "Dockerfile").write_text(
                "ARG VLLM_COMMIT=deadbeef1234\n",
                encoding="utf-8",
            )
            spec = detect_required_vllm_spec(repo)
            self.assertEqual(spec["vllm_version"], "0.30.0")
            self.assertEqual(spec["torch_version"], "2.11.0")
            self.assertEqual(spec["vllm_commit"], "deadbeef1234")
            self.assertIn("pyproject.toml", spec["sources"])
            self.assertIn("Dockerfile", spec["sources"])

    def test_resolve_vllm_worktree_creates_and_reuses_tag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "vllm_cache"
            (cache / "vllm").mkdir(parents=True)
            (cache / "vllm" / "__init__.py").write_text('__version__ = "0.30.0"\n', encoding="utf-8")
            subprocess.run(["git", "-C", str(cache), "init"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(cache), "config", "user.email", "t@t.local"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(cache), "config", "user.name", "t"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(cache), "add", "."], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(cache), "commit", "-m", "init"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(cache), "tag", "v0.30.0"], check=True, capture_output=True)

            wt_root = root / "worktrees"
            fallback = root / "default_vllm"
            spec = {"vllm_commit": None, "vllm_version": "0.30.0", "torch_version": None, "sources": []}
            res1 = resolve_vllm_worktree(spec, vllm_cache_repo=cache, worktrees_root=wt_root, fallback_vllm_src=fallback)
            self.assertTrue(res1["adapted"])
            self.assertTrue((Path(res1["resolved_path"]) / "vllm" / "__init__.py").is_file())

            # Second call reuses existing worktree cleanly
            res2 = resolve_vllm_worktree(spec, vllm_cache_repo=cache, worktrees_root=wt_root, fallback_vllm_src=fallback)
            self.assertTrue(res2["adapted"])
            self.assertEqual(res1["resolved_path"], res2["resolved_path"])
            self.assertIn("reused", res2["note"])

            # Missing version falls back cleanly without crashing
            miss = resolve_vllm_worktree(
                {"vllm_commit": None, "vllm_version": "9.99.0", "torch_version": None, "sources": []},
                vllm_cache_repo=cache,
                worktrees_root=wt_root,
                fallback_vllm_src=fallback,
            )
            self.assertFalse(miss["adapted"])
            self.assertEqual(miss["resolved_path"], str(fallback))

    def test_env_mismatch_classified_as_inconclusive_not_confirmed(self) -> None:
        for detail in (
            "InternalTorchDynamoError: AttributeError: type object 'Tensor' has no attribute 'is_npu'",
            "AssertionError: Device properties not initialized. Please call init_device_properties_triton() first.",
            "patch_kv_cache_utils import failed with AttributeError: module vllm has no attribute v1",
        ):
            verdict, note = _classify_verdict({"before_fix": {"status": "CONFIRMED", "detail": detail}})
            self.assertEqual(verdict, "INCONCLUSIVE")
            self.assertIn("ENV_MISMATCH", note)


if __name__ == "__main__":
    unittest.main()
