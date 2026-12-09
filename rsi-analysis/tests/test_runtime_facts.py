"""Unit tests for runtime_facts log forensics, ENV_DOWN healthcheck, and mock_dist_fixtures."""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from rsi_analysis.core.runtime_facts import extract_runtime_facts, format_runtime_facts_block
from rsi_analysis.verification import auto_repro
from rsi_analysis.verification.mock_dist_fixtures import patch_parallel_groups


SAMPLE_INCIDENT_LOG = """\
2026-12-07 07:30:01 WARNING [startup] Cache warmup slow
2026-12-07 07:30:05 WARNING [startup] Cache warmup slow
2026-12-07 07:38:53 WARNING [watchdog] No progress in 60 seconds on EngineCore_DP0
2026-12-07 07:41:26 ERROR (EngineCore_DP0) errCode=507011 HCCL timeout after 213 seconds
  File "/workspace/vllm_ascend/worker/model_runner_v1.py", line 1200, in execute_model
  File "/workspace/vllm_ascend/ops/fused_moe/fused_moe.py", line 210, in _moe_forward_shared
2026-12-07 07:41:26 ERROR (EngineCore_DP1) errCode=507001 copy_stream error
  File "/workspace/vllm_ascend/worker/model_runner_v1.py", line 1500, in execute_dummy_batch
  File "/workspace/vllm_ascend/worker/model_runner_v1.py", line 1520, in _dummy_run
2026-12-07 07:41:26 ERROR (EngineCore_DP2) errCode=507001 copy_stream error
  File "/workspace/vllm_ascend/worker/model_runner_v1.py", line 1500, in execute_dummy_batch
  File "/workspace/vllm_ascend/worker/model_runner_v1.py", line 1520, in _dummy_run
"""


class RuntimeFactsAndHardeningTest(unittest.TestCase):
    def test_extract_runtime_facts_all_four_families(self) -> None:
        facts = extract_runtime_facts(
            SAMPLE_INCIDENT_LOG,
            scenario="HCCL_EXEC_TIMEOUT=204 vllm serve /model --data-parallel-size 8",
            log_path="crash.log",
        )
        # 1. Warning bursts
        self.assertIn("warning_bursts", facts)
        self.assertEqual(facts["warning_bursts"][0]["bursts"][0]["phase_hint"], "startup_burst")
        # 2. Stall origin back-calculation: 07:38:53 - 60s = 07:37:53
        self.assertIn("stall_origins", facts)
        starts = [s["inferred_start"] for s in facts["stall_origins"]]
        self.assertIn("07:37:53", starts)
        # 3. Rank path divergence: DP1/DP2 (dummy_batch) vs DP0 (execute_model)
        rd = facts.get("rank_path_divergence") or {}
        self.assertTrue(rd.get("divergent"))
        self.assertEqual(rd.get("cluster_count"), 2)
        fdiff = rd.get("frame_diff") or {}
        self.assertIn("model_runner_v1.py:execute_dummy_batch", fdiff.get("majority_only_frames", []))
        self.assertIn("model_runner_v1.py:execute_model", fdiff.get("minority_only_frames", []))
        # 4. Timeout alignment: 213s vs HCCL_EXEC_TIMEOUT=204s (delta=+9.0s)
        aligns = facts.get("timeout_alignments") or []
        self.assertTrue(any(a["timeout_name"] == "HCCL_EXEC_TIMEOUT" and a["delta_s"] == 9.0 for a in aligns))

        block = format_runtime_facts_block(facts)
        self.assertIn("07:37:53", block)
        self.assertIn("execute_dummy_batch", block)
        self.assertIn("HCCL_EXEC_TIMEOUT", block)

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

    def test_verify_report_returns_env_down_when_container_killed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rep = root / "report.json"
            rep.write_text(
                json.dumps({
                    "issues": [
                        {
                            "id": "A1",
                            "status": "supported",
                            "phase": "decode",
                            "question": "MC2 vs All2Allv divergence",
                        }
                    ]
                }),
                encoding="utf-8",
            )
            out_dir = root / "out"
            with mock.patch.object(
                auto_repro,
                "_check_remote_container_health",
                return_value={
                    "healthy": False,
                    "ssh_host": "server182",
                    "container": "gq-vllm-backup",
                    "detail": "container is not running (status=exited, exit_code=137)",
                },
            ):
                summary = auto_repro.verify_report(
                    report_path=rep,
                    target_repo=root,
                    out_dir=out_dir,
                    executor="remote_rsimock",
                    remote_mock="server182:gq-vllm-backup",
                )
            self.assertTrue(summary.get("env_down"))
            self.assertEqual(summary.get("env_down_ids"), ["A1"])
            self.assertEqual(summary.get("inconclusive_ids"), [])
            self.assertEqual(summary["results"][0]["verdict"], "ENV_DOWN")

    def test_top_level_pr_mock_e2e_wrapper_exists(self) -> None:
        wrapper = Path(__file__).resolve().parents[1] / "pr_mock_e2e.py"
        self.assertTrue(wrapper.is_file())

    def test_sglang_engine_compatibility(self) -> None:
        from rsi_analysis.core.lifecycle import active_cross_cutting_phases

        sglang_scenario = (
            "python3 -m sglang.launch_server --model /model --dp-size 8 --tp-size 2 "
            "--enable-dp-attention --enable-overlap-scheduler --watchdog-timeout 180"
        )
        dims = active_cross_cutting_phases(scenario=sglang_scenario)
        self.assertEqual(dims, ["cross_replica_sync", "async_step_handoff"])

        sglang_log = (
            "2026-12-08 09:05:00 ERROR [TP0] TimeoutError after 185 seconds\n"
            '  File "/workspace/sglang/srt/model_executor/model_runner.py", line 800, in forward_decode\n'
            "2026-12-08 09:05:00 ERROR [TP1] TimeoutError after 185 seconds\n"
            '  File "/workspace/sglang/srt/model_executor/model_runner.py", line 910, in forward_idle\n'
        )
        facts = extract_runtime_facts(sglang_log, scenario=sglang_scenario)
        self.assertTrue(facts["rank_path_divergence"]["divergent"])
        self.assertTrue(any(a["timeout_name"] == "WATCHDOG-TIMEOUT" and a["delta_s"] == 5.0 for a in facts["timeout_alignments"]))

        fake_sg = types.ModuleType("sglang.srt.distributed.parallel_state")
        with mock.patch.dict(sys.modules, {"sglang.srt.distributed.parallel_state": fake_sg}):
            with patch_parallel_groups(ep_size=16, tp_size=4):
                self.assertEqual(fake_sg.get_moe_expert_parallel_group().world_size, 16)
                self.assertEqual(fake_sg.get_tensor_model_parallel_group().world_size, 4)

    def test_extract_deployment_config_non_literal_dump_and_topology(self) -> None:
        log = (
            "2026-12-09 01:00:00 INFO [cli] non-default args: "
            "{'model': '/models/dsv4', 'data_parallel_size': 8, 'tensor_parallel_size': 2, "
            "'enable_expert_parallel': True, 'async_scheduling': True, 'max_num_batched_tokens': 400, "
            "'compilation_config': {'cudagraph_mode': <CUDAGraphMode.FULL_DECODE_ONLY: (2, 0)>}, "
            "'kv_transfer_config': KVTransferConfig(kv_role='kv_consumer', kv_connector='MooncakeConnector')}\n"
        )
        facts = extract_runtime_facts(log)
        dep = facts.get("deployment_config") or {}
        cfg = dep.get("config") or {}
        self.assertEqual(cfg.get("data_parallel_size"), 8)
        self.assertEqual(cfg.get("tensor_parallel_size"), 2)
        self.assertEqual(cfg.get("enable_expert_parallel"), True)
        self.assertEqual(cfg.get("async_scheduling"), True)
        self.assertEqual(cfg.get("max_num_batched_tokens"), 400)
        self.assertEqual(cfg.get("cudagraph_mode"), "FULL_DECODE_ONLY")
        self.assertEqual(cfg.get("kv_role"), "kv_consumer")
        self.assertEqual(cfg.get("kv_connector"), "MooncakeConnector")
        derived = dep.get("derived") or {}
        self.assertEqual(derived.get("dp_x_tp"), 16)
        self.assertEqual(derived.get("ep_world_size"), 16)
        self.assertTrue(derived.get("cudagraph_capture_sizes_unset"))
        block = format_runtime_facts_block(facts)
        self.assertIn("Extracted Deployment Config", block)
        self.assertIn("FULL_DECODE_ONLY", block)
        self.assertIn("ep_world_size=16", block)

    def test_extract_deployment_config_sglang_and_empty_noop(self) -> None:
        sg_log = (
            "2026-12-09 01:00:00 INFO ServerArgs(dp_size=4, tp_size=2, "
            "enable_dp_attention=True, enable_overlap_scheduler=True)\n"
        )
        facts = extract_runtime_facts(sg_log)
        dep = facts.get("deployment_config") or {}
        self.assertEqual(dep["config"].get("dp_size"), 4)
        self.assertEqual(dep["config"].get("enable_overlap_scheduler"), True)
        self.assertEqual(dep["derived"].get("dp_x_tp"), 8)

        plain_facts = extract_runtime_facts("2026-12-09 01:00:00 INFO Server ready\n")
        self.assertNotIn("deployment_config", plain_facts)


if __name__ == "__main__":
    unittest.main()
