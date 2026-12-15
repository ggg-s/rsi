"""Unit tests for Triton launch contract guard, CANN host-check contracts, and Mock-First active probing."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

_ANALYSIS_DIR = Path(__file__).resolve().parent.parent
_MOCK_PKGS = _ANALYSIS_DIR.parent / "rsi-mock" / "mock-runtime" / "mock_packages"
for _p in (str(_ANALYSIS_DIR), str(_MOCK_PKGS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rsi_orchestrator.verification.active_mock_probe import (
    build_active_probe_prompt,
    classify_probe_targets,
    inject_confirmed_probes_into_report,
    run_active_probes_with_runner,
)
from mock_torch_npu.kernel_hostcheck_contracts import (
    BufferHandleLedger,
    KernelContractError,
    validate_npu_op_inputs,
)
from mock_torch_npu.triton_contract_guard import (
    TritonContractError,
    validate_triton_launch,
)


class _FakeTensor:
    def __init__(self, shape, dtype="float16"):
        self.shape = tuple(shape)
        self.dtype = dtype

    def dim(self):
        return len(self.shape)

    def numel(self):
        n = 1
        for d in self.shape:
            n *= d
        return n

    def data_ptr(self):
        return id(self)


class MockKernelContractTests(unittest.TestCase):
    def test_triton_launch_catches_signature_mismatch_and_allows_meta_kwargs(self):
        def kda_copy_kernel(src_ptr, dst_ptr, numel, BLOCK_SIZE: "tl.constexpr" = 128):
            pass

        t1, t2 = _FakeTensor((16,)), _FakeTensor((16,))
        # Valid launch with Triton runtime meta kwargs succeeds
        bound = validate_triton_launch(
            kda_copy_kernel, (t1, t2, 16), {"BLOCK_SIZE": 64, "num_warps": 4, "multibuffer": True}, grid=(1,)
        )
        self.assertEqual(bound["BLOCK_SIZE"], 64)

        # Missing required arg or extra unexpected arg raises TritonContractError (#17614 class)
        with self.assertRaises(TritonContractError):
            validate_triton_launch(kda_copy_kernel, (t1, t2), {}, grid=(1,))
        with self.assertRaises(TritonContractError):
            validate_triton_launch(kda_copy_kernel, (t1, t2, 16), {"unknown_arg": 1}, grid=(1,))

        # Passing Tensor to tl.constexpr raises TritonContractError
        with self.assertRaises(TritonContractError):
            validate_triton_launch(kda_copy_kernel, (t1, t2, 16, t1), {}, grid=(1,))

        # Passing non-Tensor/non-int to *_ptr raises TritonContractError
        with self.assertRaises(TritonContractError):
            validate_triton_launch(kda_copy_kernel, (["not_a_tensor"], t2, 16), {}, grid=(1,))

        # Invalid static grid raises TritonContractError
        with self.assertRaises(TritonContractError):
            validate_triton_launch(kda_copy_kernel, (t1, t2, 16), {}, grid=(-1,))

    def test_cann_hostcheck_and_buffer_handle_ledger(self):
        # Valid rms_norm passes
        validate_npu_op_inputs("npu_rms_norm", _FakeTensor((4, 64)), _FakeTensor((64,)))
        # Mismatched gamma raises KernelContractError
        with self.assertRaises(KernelContractError):
            validate_npu_op_inputs("npu_rms_norm", _FakeTensor((4, 64)), _FakeTensor((32,)))

        # FRACTAL_NZ (format=29) rejects 1D or zero-sized tensor
        validate_npu_op_inputs("npu_format_cast", _FakeTensor((16, 32)), 29)
        with self.assertRaises(KernelContractError):
            validate_npu_op_inputs("npu_format_cast", _FakeTensor((32,)), 29)
        with self.assertRaises(KernelContractError):
            validate_npu_op_inputs("npu_format_cast", _FakeTensor((0, 32)), 29)

        # BufferHandleLedger catches duplicate-acquire, overflow, use-after-release, double-release
        ledger = BufferHandleLedger()
        ledger.acquire(101, owner="mega_moe_ctx", nbytes=1024)
        ledger.share(101, consumer="comm_method", expected_nbytes=512)
        with self.assertRaises(KernelContractError):
            ledger.acquire(101, owner="other")
        with self.assertRaises(KernelContractError):
            ledger.share(101, consumer="big_consumer", expected_nbytes=2048)
        ledger.release(101, caller="mega_moe_ctx")
        with self.assertRaises(KernelContractError):
            ledger.share(101, consumer="late_consumer")
        with self.assertRaises(KernelContractError):
            ledger.release(101, caller="double_free")

    def test_active_mock_probe_classification_and_report_injection(self):
        targets = classify_probe_targets(
            [
                "vllm_ascend/ops/triton/kda_state_copy_kernel.py",
                "vllm_ascend/ops/vocab_parallel_embedding.py",
                "tests/test_dummy.py",
            ],
            "+@triton.jit\n+def kda_copy(src_ptr, dst_ptr):\n+    pass\n+torch.compile(fn)\n",
        )
        cats = {t["category"] for t in targets}
        self.assertIn("triton_kernel", cats)
        self.assertIn("torch_compile", cats)
        # Prompt builder works cleanly and includes defensive module-isolation guidance
        prompt = build_active_probe_prompt({"diff_excerpt": "+def f(): pass"}, targets[0])
        self.assertIn("run_e2e", prompt)
        self.assertIn("importlib.util.spec_from_file_location", prompt)

        # Specificity ranking: dual-matched (path + diff) category ranks ahead of diff-only match
        ranked = classify_probe_targets(
            ["vllm_ascend/device/hardware_profile.py", "vllm_ascend/platform.py"],
            "+def validate_tp(tensor_parallel, hardware_profile):\n+    # torch.compile note\n+    return True\n",
        )
        self.assertEqual(ranked[0]["category"], "hardware_config")

        # Triton boost: ops/triton/ files rank #1 ahead of torch_compile / cann_op_contract
        triton_ranked = classify_probe_targets(
            ["vllm_ascend/ops/kda_state_copy_plan.py", "vllm_ascend/ops/triton/kda_state_copy_kernel.py"],
            "+@triton.jit\n+def kda_kernel(x_ptr):\n+    pass\n+torch.compile(fn)\n+torch.ops.vllm.foo()\n",
        )
        self.assertEqual(triton_ranked[0]["category"], "triton_kernel")

        # Specialized guidance for dist_sync (asymmetric multi-rank) and hardware_config (cross-profile)
        dist_prompt = build_active_probe_prompt({"diff_excerpt": "+dist.barrier()"}, {"category": "dist_sync", "files": ["a.py"]})
        self.assertIn("ASYMMETRIC", dist_prompt)
        hw_prompt = build_active_probe_prompt({"diff_excerpt": "+tensor_parallel"}, {"category": "hardware_config", "files": ["b.py"]})
        self.assertIn("cross-file policy consistency", hw_prompt)

        # Injection: NOT_TRIGGERED preserves APPROVE (zero FP)
        base_report = {
            "issues": [],
            "pr_verdict": {"decision": "APPROVE", "blocking_issue_ids": [], "summary": "ok"},
        }
        r_clean = inject_confirmed_probes_into_report(
            base_report, [{"status": "NOT_TRIGGERED", "category": "triton_kernel", "detail": "all passed"}]
        )
        self.assertEqual(r_clean["pr_verdict"]["decision"], "APPROVE")
        self.assertEqual(r_clean["issues"], [])

        # Injection: CONFIRMED flips APPROVE -> REQUEST_CHANGES with verified_real_bug=True
        plan = {"targets": [targets[0]]}
        probe_out = run_active_probes_with_runner(
            plan,
            synthesizer=lambda p, t: "def run_e2e(phase): return {'status': 'CONFIRMED'}",
            executor=lambda s, t: {
                "status": "CONFIRMED",
                "detail": "TritonContractError: missing arg",
                "entry": "kda_copy",
            },
        )
        r_bug = inject_confirmed_probes_into_report(base_report, probe_out)
        self.assertEqual(r_bug["pr_verdict"]["decision"], "REQUEST_CHANGES")
        self.assertEqual(len(r_bug["issues"]), 1)
        self.assertTrue(r_bug["issues"][0]["verified_real_bug"])
        self.assertEqual(r_bug["issues"][0]["runtime_verdict"], "CONFIRMED")
        self.assertTrue(any(e.get("path") == "vllm_ascend/ops/triton/kda_state_copy_kernel.py" for e in r_bug["issues"][0]["evidence"]))

    def test_rsi_allowlist_and_diagnosis_protect_mock_contracts_from_autonomous_changes(self):
        from rsi_orchestrator.evolution.benchmark_suite import grade_case_report
        from rsi_orchestrator.evolution.self_iterate import CODE_EVOLUTION_ALLOWLIST, check_patch_allowlist, diagnose_runs

        # 1. Mock contracts and active probes must remain locked alongside graders
        for allowed_path in (
            "rsi-orchestrator/rsi_orchestrator/verification/active_mock_probe.py",
            "rsi-mock/mock-runtime/mock_packages/mock_torch_npu/kernel_hostcheck_contracts.py",
            "rsi-mock/mock-runtime/mock_packages/mock_torch_npu/triton_contract_guard.py",
        ):
            self.assertNotIn(allowed_path, CODE_EVOLUTION_ALLOWLIST)
            patch_ok = f"--- a/{allowed_path}\n+++ b/{allowed_path}\n@@ -1 +1 @@\n-a\n+b\n"
            self.assertFalse(check_patch_allowlist(patch_ok)["allowed"])
        for forbidden_path in ("rsi-orchestrator/rsi_orchestrator/evolution/benchmark_suite.py", "rsi-orchestrator/rsi_orchestrator/evolution/self_iterate.py"):
            patch_bad = f"--- a/{forbidden_path}\n+++ b/{forbidden_path}\n@@ -1 +1 @@\n-a\n+b\n"
            self.assertFalse(check_patch_allowlist(patch_bad)["allowed"])

        # 2. diagnose_runs surfaces active_probe_gaps + mock_probe action_item on silent APPROVE misses
        sc = {
            "cases": [
                {
                    "case_id": "vllm-ascend-pr-18931",
                    "outcome": "MISS",
                    "expected_decision": "REQUEST_CHANGES",
                    "actual_decision": "APPROVE",
                    "rounds": 9,
                    "controller_errors": 0,
                }
            ]
        }
        diag = diagnose_runs([], suite_scorecard=sc)
        self.assertEqual(diag["active_probe_gaps"], ["vllm-ascend-pr-18931"])
        self.assertTrue(any(a["layer"] == "mock_probe" for a in diag["action_items"]))

        # 3. Confirmed active probe with file path scores as exact HIT in grade_case_report
        base_rep = {"issues": [], "pr_verdict": {"decision": "APPROVE", "blocking_issue_ids": []}}
        merged = inject_confirmed_probes_into_report(
            base_rep,
            [{
                "issue_id": "M1",
                "status": "CONFIRMED",
                "category": "kv_cache_boundary",
                "entry": "vllm_ascend/worker/v2/utils.py:AscendV2KVBlockZeroer.__init__",
                "detail": "AttributeError on non-Tensor component",
            }],
        )
        case = {
            "id": "vllm-ascend-pr-18931",
            "kind": "pr_positive",
            "expected_decision": "REQUEST_CHANGES",
            "ground_truth": {"overlap_files": ["vllm_ascend/worker/v2/utils.py"]},
        }
        graded = grade_case_report(merged, case)
        self.assertEqual(graded["outcome"], "HIT")
        self.assertTrue(graded["hit"])

    def test_standard_mock_fixtures_and_mandatory_checklists(self):
        from rsi_orchestrator.verification.active_mock_probe import CATEGORY_CHECKLISTS
        from mock_torch_npu.test_fixtures import (
            MockGroupCoordinator,
            make_mock_vllm_config,
            mock_forward_context,
            mock_parallel_env,
            run_asymmetric_rank_check,
        )

        # 1. All 7 probe categories have non-empty deterministic checklists and fixture references
        for cat in (
            "triton_kernel",
            "torch_compile",
            "kv_cache_boundary",
            "dist_sync",
            "hardware_config",
            "cann_op_contract",
            "tensor_shape_boundary",
        ):
            self.assertGreaterEqual(len(CATEGORY_CHECKLISTS.get(cat, ())), 3)
            prompt = build_active_probe_prompt({"diff_excerpt": "+x = 1"}, {"category": cat, "files": ["a.py"]})
            self.assertIn("PRIMARY OBJECTIVE (Diff-First)", prompt)
            self.assertIn("Secondary General Checks", prompt)
            self.assertIn("mock_torch_npu.test_fixtures", prompt)

        # 2. run_asymmetric_rank_check distinguishes symmetric vs deadlocking rank paths
        sym = run_asymmetric_rank_check([lambda g: g.barrier(), lambda g: g.barrier()])
        self.assertFalse(sym["diverged"])
        asym = run_asymmetric_rank_check([
            lambda g: g.barrier(),
            lambda g: (_ for _ in ()).throw(RuntimeError("init failed before barrier")),
        ])
        self.assertTrue(asym["diverged"])
        self.assertEqual(asym["per_rank"][0]["calls"]["barrier"], 1)
        self.assertEqual(asym["per_rank"][1]["calls"]["barrier"], 0)

        # 3. make_mock_vllm_config supports flat and nested multimodal text_config
        flat = make_mock_vllm_config(tp_size=8, model_type="m_v4", nested_text_config=False)
        nested = make_mock_vllm_config(tp_size=9, model_type="m_v4", nested_text_config=True)
        self.assertEqual(flat.model_config.hf_config.model_type, "m_v4")
        self.assertEqual(nested.model_config.hf_config.text_config.model_type, "m_v4")
        self.assertEqual(nested.parallel_config.tensor_parallel_size, 9)

        # 4. mock_parallel_env and mock_forward_context work cleanly as context managers
        with mock_parallel_env(tp_size=2, dp_size=2, pcp_size=2) as groups, mock_forward_context(
            num_tokens=7, pcp_size=2
        ) as ctx:
            self.assertIsInstance(groups["tp"], MockGroupCoordinator)
            self.assertEqual(groups["pcp"].world_size, 2)
            self.assertEqual(ctx.pcp_metadata.num_actual_tokens_pcp_padded, 7)

    def test_mock_soc_version_switching_910b_and_910c(self):
        import os
        from unittest.mock import patch
        from mock_torch_npu import npu_namespace, npu_runtime

        # Default (unset) -> 910B (backward compatible)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MOCK_SOC_VERSION", None)
            os.environ.pop("ASCEND_RT_VISIBLE_DEVICES", None)
            os.environ.pop("MOCK_NPU_COUNT", None)
            self.assertEqual(npu_runtime.get_device_name(), "Mock-910B")
            self.assertEqual(npu_runtime.get_soc_version(), 220)
            self.assertEqual(npu_namespace.device_count(), 8)

        # 910C / A3 via shorthand or explicit Ascend910_93*
        with patch.dict(os.environ, {"MOCK_SOC_VERSION": "910c"}, clear=False):
            os.environ.pop("ASCEND_RT_VISIBLE_DEVICES", None)
            os.environ.pop("MOCK_NPU_COUNT", None)
            self.assertEqual(npu_runtime.get_device_name(), "Ascend910_9391")
            self.assertEqual(npu_runtime.DeviceProperties().name, "Ascend910_9391")
            self.assertEqual(npu_runtime.get_soc_version(), 250)
            self.assertEqual(npu_namespace.device_count(), 16)

        with patch.dict(os.environ, {"MOCK_SOC_VERSION": "Ascend910_9382"}, clear=False):
            self.assertEqual(npu_runtime.get_device_name(), "Ascend910_9382")
            self.assertEqual(npu_runtime.get_soc_version(), 250)


if __name__ == "__main__":
    unittest.main()
