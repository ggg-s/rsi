"""Unit tests for v0.30/910c adaptations and rsi_mock.version_doctor multi-version compatibility."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

MOCK_PKGS = Path(__file__).resolve().parent.parent / "mock-runtime" / "mock_packages"
HARDENING_ROOT = Path(__file__).resolve().parent.parent / "mock-hardening"
for _p in (str(MOCK_PKGS), str(HARDENING_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rsi_mock.version_doctor import EXPECTED_FAKE_SOS, check_environment, compute_csrc_fingerprint, import_non_git_assets


class VersionDoctorAndV030Tests(unittest.TestCase):
    def test_generated_modules_handles_a3_9363_without_importing_package(self) -> None:
        from mock_bootstrap._generated_modules import _device_type, _module_file_present

        self.assertEqual(_device_type("ascend910_9363"), "A3")
        self.assertEqual(_device_type("ascend910_9399"), "A3")
        self.assertEqual(_device_type("ascend910b4"), "A2")
        self.assertFalse(_module_file_present("nonexistent_vllm_ascend_pkg_xyz", "_build_info.py"))

    def test_module_stub_sets_mock_stub_flag_and_stream_proxy_fields(self) -> None:
        from mock_torch_npu import module_stub, npu_runtime

        with patch.dict(sys.modules, {}, clear=False):
            module_stub.install(64.0)
            tn = sys.modules["torch_npu"]
            self.assertTrue(getattr(tn, "_mock_stub", False))

        s = npu_runtime.FakeStream()
        self.assertIsInstance(s.npu_stream, int)
        self.assertEqual(s.npu_stream, s.cuda_stream)
        self.assertEqual(s._as_parameter_, s.npu_stream)

    def test_import_non_git_assets_preserves_python_files_and_copies_sos(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old_dir = root / "old_910c" / "mock-runtime"
            new_dir = root / "new_checkout" / "mock-runtime"

            # Populate fake .so and fake_weights in old_dir, plus an outdated .py file that MUST NOT overwrite new_dir
            for rel in EXPECTED_FAKE_SOS[:3]:
                p = old_dir / "mock_packages" / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"\x7fELF_FAKE")
            (old_dir / "fake_weights" / "dsv4-w8a8").mkdir(parents=True)
            (old_dir / "fake_weights" / "dsv4-w8a8" / "config.json").write_text("{}", encoding="utf-8")
            old_py = old_dir / "mock_packages" / "mock_torch_npu" / "kernel_hostcheck_contracts.py"
            old_py.parent.mkdir(parents=True, exist_ok=True)
            old_py.write_text("# OLD 910c VERSION\n", encoding="utf-8")

            new_py = new_dir / "mock_packages" / "mock_torch_npu" / "kernel_hostcheck_contracts.py"
            new_py.parent.mkdir(parents=True, exist_ok=True)
            new_py.write_text("# NEWER BRANCH VERSION (+195 lines)\n", encoding="utf-8")

            res = import_non_git_assets(from_dir=old_dir.parent, to_dir=new_dir.parent)
            self.assertEqual(res["copied_so_count"], 3)
            self.assertIn("fake_weights", res["copied_dirs"])
            self.assertEqual(res["python_files_overwritten"], 0)
            self.assertIn("NEWER BRANCH VERSION", new_py.read_text(encoding="utf-8"))

    def test_version_doctor_check_detects_v030_hooks_and_csrc_symbols(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            asc = Path(tmp) / "vllm-ascend"
            (asc / "csrc").mkdir(parents=True)
            (asc / "vllm_ascend").mkdir(parents=True)
            (asc / "pyproject.toml").write_text('dependencies = ["vllm==0.30.0rc2"]\n', encoding="utf-8")
            (asc / "csrc" / "torch_binding.cpp").write_text(
                'EXEC_NPU_CMD(aclnnNewV030Op, ws, out);\n'
                'ops.impl("npu_new_op", torch::kPrivateUse1, &npu_new_op_impl);\n',
                encoding="utf-8",
            )
            (asc / "vllm_ascend" / "hooks_sample.py").write_text(
                "direct_register_custom_op\nload_weights\nkv_role\nget_soc_version\nHCCL_SO_PATH\n"
                "NPUIPCTrainerWeightTransferEngine\nascend910_9363\n",
                encoding="utf-8",
            )
            fp = compute_csrc_fingerprint(asc)
            self.assertIsNotNone(fp)
            rep = check_environment(ascend_repo=asc)
            sa = rep["source_audit"]
            self.assertTrue(sa["recommend_mock_vllm_030_compat"])
            self.assertEqual(sa["c_ascend_op_count"], 1)
            self.assertEqual(sa["required_aclnn_symbol_count"], 2)
            self.assertEqual(sa["drifted_hooks"], [])
            self.assertTrue(sa["ready_for_runtime"])

    def test_failed_overlay_skips_both_phases_and_persists_environment_error(self):
        import json
        from rsi_mock.pr_mock_e2e import run_experiment

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo, engine = root / "plugin", root / "engine"
            (repo / "patches").mkdir(parents=True)
            (engine / "vllm").mkdir(parents=True)
            original = engine / "vllm/api.py"
            original.write_text("value = 3\n", encoding="utf-8")
            overlay = repo / "patches/vllm-test.patch"
            overlay.write_text("--- a/vllm/api.py\n+++ b/vllm/api.py\n@@ -1 +1 @@\n-value = 1\n+value = 2\n")
            case = repo / "case.py"
            case.write_text("raise AssertionError('must not run')\n")
            evidence = root / "evidence.json"
            with patch("rsi_mock.vllm_env_adapter.resolve_vllm_worktree",
                       return_value={"resolved_path": str(engine)}), \
                    patch("rsi_mock.pr_mock_e2e._run_e2e_phase") as phase:
                result = run_experiment(pr_id="test", pr_repo=repo, case_script=case,
                                        fix_patch=overlay, evidence_out=evidence)
                phase.assert_not_called()
            self.assertEqual(json.loads(evidence.read_text()), result)
            self.assertEqual(result["before_fix"]["status"], "INCONCLUSIVE")
            self.assertTrue(result["before_fix"]["skipped"])
            self.assertIsNone(result["after_fix"])
            self.assertFalse(result["patch_applied"])
            self.assertEqual(result["vllm_env_adapter"]["in_repo_patch_skew"]["failed_patch"], overlay.name)
            self.assertEqual(original.read_text(), "value = 3\n")

    def test_prepare_vllm_patch_overlay_isolates_base_vllm_inodes(self) -> None:
        from rsi_mock.pr_mock_e2e import _prepare_vllm_patch_overlay

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_vllm = root / "vllm_src"
            (base_vllm / "vllm").mkdir(parents=True)
            orig_file = base_vllm / "vllm" / "spec.py"
            orig_file.write_text("METHODS = ['eagle']\n", encoding="utf-8")
            untouched_file = base_vllm / "vllm" / "keep.py"
            untouched_file.write_text("KEEP = True\n", encoding="utf-8")

            good_patch = root / "vllm-v0.30.0.patch"
            good_patch.write_text(
                "--- a/vllm/spec.py\n"
                "+++ b/vllm/spec.py\n"
                "@@ -1 +1 @@\n"
                "-METHODS = ['eagle']\n"
                "+METHODS = ['eagle', 'dspark']\n",
                encoding="utf-8",
            )
            overlay_dir, meta = _prepare_vllm_patch_overlay(base_vllm, [good_patch], root / "exp1")
            self.assertNotEqual(overlay_dir, base_vllm)
            self.assertEqual(meta["in_repo_patches_applied"], ["vllm-v0.30.0.patch"])
            self.assertEqual((overlay_dir / "vllm" / "spec.py").read_text(encoding="utf-8"), "METHODS = ['eagle', 'dspark']\n")
            self.assertEqual((overlay_dir / "vllm" / "keep.py").read_text(encoding="utf-8"), "KEEP = True\n")
            # Original base_vllm file MUST remain completely untouched
            self.assertEqual(orig_file.read_text(encoding="utf-8"), "METHODS = ['eagle']\n")

            bad_patch = root / "vllm-mismatch.patch"
            bad_patch.write_text(
                "--- a/vllm/spec.py\n"
                "+++ b/vllm/spec.py\n"
                "@@ -1 +1 @@\n"
                "-NONEXISTENT_LINE = 1\n"
                "+NONEXISTENT_LINE = 2\n",
                encoding="utf-8",
            )
            fb_dir, fb_meta = _prepare_vllm_patch_overlay(base_vllm, [bad_patch], root / "exp2")
            self.assertEqual(fb_dir, base_vllm)
            self.assertEqual(fb_meta["in_repo_patches_applied"], [])
            self.assertEqual(fb_meta["in_repo_patch_skew"]["failed_patch"], "vllm-mismatch.patch")


if __name__ == "__main__":
    unittest.main()
