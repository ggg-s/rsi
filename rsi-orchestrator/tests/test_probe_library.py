"""Unit tests for self-accumulating probe_library and reusable mock_dist_fixtures config kit."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from rsi_orchestrator.verification import auto_repro
from rsi_mock.mock_dist_fixtures import (
    make_ascend_config,
    make_vllm_config,
    patch_attrs,
)
from rsi_orchestrator.verification.probe_library import match_probe, register_probe


class ProbeLibraryTest(unittest.TestCase):
    def test_seed_ep_moe_selection_probe_matches_issue(self) -> None:
        a1 = {
            "id": "A1",
            "question": "skip_dp_coordination 导致 select_moe_comm_method 与 set_mc2_tokens_capacity 选型分道",
            "observation": "mc2_tokens_capacity=384 < max_num_batched_tokens=400",
        }
        d3 = {
            "id": "D3",
            "question": "select_moe_comm_method 分道后阻塞 worker_response_mq",
            "observation": "set_mc2_tokens_capacity=384",
        }
        s4 = {
            "id": "S4",
            "question": "shm_broadcast MessageQueue.acquire_read 在 worker_response_mq dequeue 阻塞时只输出通用告警",
            "observation": "No available shared memory broadcast block",
        }
        self.assertEqual(match_probe(a1)["id"], "ep_moe_selection_probe")
        self.assertEqual(match_probe(d3)["id"], "ep_moe_selection_probe")
        self.assertEqual(match_probe(s4)["id"], "shm_ring_buffer_stall_probe")

    def test_register_and_match_roundtrip_and_zero_llm_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lib_dir = root / "probes"
            (root / "pkg").mkdir()
            (root / "pkg/mod.py").write_text("def fn(): return 'library probe hit'\n")
            probe_code = (
                "from pkg.mod import fn\n"
                "def run_e2e(phase='before_fix'):\n"
                "    return {'status': 'CONFIRMED', 'detail': fn(), 'entry': 'pkg.mod.fn'}\n"
            )
            reg = register_probe(
                entry="pkg.mod.fn",
                script_text=probe_code,
                triggers=["my_special_bug"],
                description="Reusable probe for pkg.mod.fn",
                probe_lib_dir=lib_dir,
            )
            self.assertEqual(reg["entry"], "pkg.mod.fn")

            # Now run verify_report with a synthesizer that MUST NOT be called because library matches
            rep = root / "report.json"
            rep.write_text(
                json.dumps({
                    "issues": [
                        {
                            "id": "I1",
                            "status": "supported",
                            "phase": "decode",
                            "question": "pkg.mod.fn triggers my_special_bug",
                        }
                    ]
                }),
                encoding="utf-8",
            )
            synth_called = []

            def _fail_synth(*args, **kwargs):
                synth_called.append(True)
                raise AssertionError("Synthesizer should not be called when library probe succeeds")

            summary = auto_repro.verify_report(
                report_path=rep,
                target_repo=root,
                out_dir=root / "out",
                executor="local",
                synthesizer=_fail_synth,
                probe_lib_dir=lib_dir,
            )
            self.assertEqual(synth_called, [])
            self.assertEqual(summary["confirmed_ids"], ["I1"])
            self.assertTrue(str(summary["results"][0].get("probe_source", "")).startswith("library:"))

    def test_config_kit_helpers(self) -> None:
        cfg = make_vllm_config(dp_size=8, tp_size=2, enable_expert_parallel=True, capture_sizes=[1, 384])
        self.assertEqual(cfg.parallel_config.world_size_across_dp, 16)
        self.assertEqual(cfg.compilation_config.max_cudagraph_capture_size, 384)
        acfg = make_ascend_config(enable_fused_mc2=1)
        self.assertEqual(acfg.enable_fused_mc2, 1)
        obj = SimpleNamespace(a=1)
        with patch_attrs(obj, a=2, b=3):
            self.assertEqual(obj.a, 2)
            self.assertEqual(obj.b, 3)
        self.assertEqual(obj.a, 1)
        self.assertFalse(hasattr(obj, "b"))


if __name__ == "__main__":
    unittest.main()
