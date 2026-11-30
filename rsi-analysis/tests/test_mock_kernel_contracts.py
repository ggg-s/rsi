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

from active_mock_probe import (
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
        # Prompt builder works cleanly
        prompt = build_active_probe_prompt({"diff_excerpt": "+def f(): pass"}, targets[0])
        self.assertIn("run_e2e", prompt)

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


if __name__ == "__main__":
    unittest.main()
