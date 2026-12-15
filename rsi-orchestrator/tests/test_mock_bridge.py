"""Unit tests for the Mode-A rsi-analysis <-> rsi-mock bridge."""

import sys
from pathlib import Path
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from rsi_orchestrator.verification.mock_bridge import (
    build_feedback,
    export_report,
    format_feedback_scenario,
    main as bridge_main,
    triage_issue,
    validate_mock_gate,
)


class MockBridgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _sample_report(self) -> Path:
        report = {
            "snapshots": {"target": "30b0daf65be5432b", "upstream": "6bec981f00001111"},
            "issues": [
                {
                    "id": "I1",
                    "phase": "decode",
                    "status": "refuted",
                    "question": "Refuted issue should be skipped",
                    "resource": "graph",
                    "configuration": "FULL_DECODE_ONLY",
                    "observation": "Already refuted",
                },
                {
                    "id": "I2",
                    "phase": "ingress",
                    "status": "open",
                    "question": "单端口双 DP 下 router cache_aware 路由失效",
                    "resource": "DP prefix cache",
                    "configuration": "data-parallel-size 2, port 8900, policy cache_aware",
                    "observation": "BalanceScheduler 忽略 X-data-parallel-rank",
                    "evidence": [{"path": "vllm_ascend/patch/platform/patch_balance_schedule.py"}],
                },
                {
                    "id": "I3",
                    "phase": "prefill",
                    "status": "supported",
                    "question": "0.95 显存水线与 HCCL_BUFFSIZE=1024 并存引发 OOM",
                    "resource": "NPU HBM",
                    "configuration": "gpu-memory-utilization 0.95, HCCL_BUFFSIZE=1024",
                    "observation": "worker.py 未扣除通信缓冲预算",
                    "decision": "启动时动态扣除 HCCL 与激活峰值预算",
                    "evidence": [{"path": "vllm_ascend/worker/worker.py"}],
                    "repair": {"category": "framework_adaptation_defect", "change": "deduct hccl buffer"},
                },
                {
                    "id": "I4",
                    "phase": "kv_transfer",
                    "status": "open",
                    "question": "KV Offload 与 Prefix Caching 状态机竞态",
                    "resource": "offload block",
                    "configuration": "kv-offloading-backend native, enable-prefix-caching",
                    "observation": "换出块仍留在 prefix hash 表中",
                    "evidence": [{"path": "vllm_ascend/simple_kv_offload/worker.py"}],
                },
            ],
        }
        path = self.root / "report.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def test_triage_routes_issues_by_capability_boundary(self):
        report = json.loads(self._sample_report().read_text(encoding="utf-8"))
        by_id = {row["id"]: triage_issue(row) for row in report["issues"]}
        self.assertEqual(by_id["I2"]["route"], "mock-e2e")
        self.assertEqual(by_id["I2"]["level"], "L1")
        self.assertEqual(by_id["I3"]["route"], "l4-and-real-npu")
        self.assertEqual(by_id["I3"]["level"], "L4")
        self.assertTrue(by_id["I3"]["entry"].startswith("analysis:"))
        self.assertEqual(by_id["I4"]["route"], "mock-e2e")
        self.assertIn("offload_hook", by_id["I4"]["observe"])

    def test_export_generates_lint_compliant_e2e_scaffolds_and_deduplicates(self):
        report_path = self._sample_report()
        e2e_root = self.root / "mock-hardening"

        exported = export_report(report_path, e2e_root, "dsv4_flash", today="2026-11-23")
        # Refuted I1 is excluded; I2, I3, I4 are exported.
        self.assertEqual(len(exported), 3)
        self.assertEqual([e["finding"] for e in exported], ["I2", "I3", "I4"])

        # Re-exporting the same report must update in place without duplicate manifest rows.
        export_report(report_path, e2e_root, "dsv4_flash", today="2026-11-23")
        manifest = e2e_root / "e2e" / "manifest.tsv"
        with manifest.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        self.assertEqual(len(rows), 3)
        for row in rows:
            case_dir = e2e_root / "e2e" / "cases" / "dsv4_flash" / row["case_id"]
            self.assertTrue((case_dir / "CASE.md").is_file())
            self.assertTrue((case_dir / "run.sh").is_file())
            self.assertTrue((case_dir / "source_finding.json").is_file())

        # If rsi-mock's real lint.py exists in the workspace, validate our output against it!
        real_lint = Path(__file__).resolve().parent.parent.parent / "rsi-mock" / "mock-hardening" / "e2e" / "lint.py"
        if real_lint.is_file():
            proc = subprocess.run(
                [sys.executable, str(real_lint), "--manifest", str(manifest), "--root", str(e2e_root)],
                capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)

    def test_feedback_summarizes_verified_verdicts_for_next_analysis(self):
        manifest = self.root / "manifest.tsv"
        manifest.write_text(
            "case_id\ttarget\tfinding\tlevel\tentry\ttrigger_conditions\texpected_symptom\tcontrol\tobserve\tverdict\tfingerprint\trerun\tlast_run\tnotes\n"
            "c1\tt1\tR1\tL2\thttp:/v1/completions\tcondA\tsymA\tctrlA\tlog\tCONFIRMED\tfp\tbash run.sh\t2026-11-23\tconfirmed note\n"
            "c2\tt1\tR2\tL4\tanalysis:cfg.py\tcondB\tsymB\tctrlB\tlog\tUNREACHABLE\tfp\tbash run.sh\t2026-11-23\tgate blocks it\n"
            "c3\tt1\tR3\tL4\tanalysis:guard.py\tcondC\tsymC\tctrlC\tlog\tREFUTED\tfp\tbash run.sh\t2026-11-23\tguard holds\n",
            encoding="utf-8",
        )
        fb = build_feedback(manifest, target="t1")
        self.assertEqual(len(fb["confirmed"]), 1)
        self.assertEqual(len(fb["unreachable"]), 1)
        self.assertEqual(len(fb["refuted"]), 1)
        text = format_feedback_scenario(fb)
        self.assertIn("UNREACHABLE", text)
        self.assertIn("REFUTED", text)
        self.assertIn("CONFIRMED", text)
        self.assertIn("R2", text)

    def test_local_method_learning_enforces_domain_agnostic_abstraction(self):
        from rsi_orchestrator.knowledge.method_library import MethodLibrary

        base = Path(__file__).resolve().parent.parent.parent / "rsi-analysis" / "rsi_analysis" / "resources" / "methods.json"
        store = self.root / "learned_methods.json"
        lib = MethodLibrary(base, store)

        # Generic, mechanism-based refinement succeeds across any system
        good_refinement = {
            "id": "drain_worker_queue_before_event_list_sync",
            "phases": ["kv_transfer", "response_cleanup"],
            "when": "异步任务先入后台队列、再由工作线程追加完成事件到共享列表时。",
            "steps": [
                "检查抢占或清理路径是否仅遍历同步事件列表而未先向工作队列投递屏障。",
                "验证清空事件列表后后台线程是否仍会追加迟到事件。",
            ],
            "countercheck": "核对同步前是否已通过队列栅栏或线程 join 排空全部在途任务。",
            "example": "清理函数清空事件表后立即返回，排队中的后台拷贝随后完成并把旧事件重新塞回列表。",
        }
        res = lib.record_local("event_ordering", good_refinement, ["case-001"])
        self.assertTrue(res["saved"])
        self.assertEqual(res["method"]["refinements"][0]["validation"], "candidate")

        # Overfitted model name is rejected
        bad_model = {**good_refinement, "id": "deepseek_specific_rule", "when": "当使用 DeepSeek 模型时"}
        with self.assertRaisesRegex(ValueError, "domain-agnostic"):
            lib.record_local("event_ordering", bad_model, ["case-001"])

        # Overfitted CamelCase class name is rejected
        bad_class = {**good_refinement, "id": "class_specific_rule", "when": "当调用 NPUDmaCopyBackend 时"}
        with self.assertRaisesRegex(ValueError, "general structure"):
            lib.record_local("event_ordering", bad_class, ["case-001"])

    def test_validate_mock_gate_blocks_weak_or_stale_gate_and_accepts_clean_v85(self):
        # 1. Pre-v8.5 or unanswered risks must fail (both real rsi-mock miner and builtin)
        bad_gate = self.root / "bad_gate.json"
        bad_gate.write_text(json.dumps({
            "protocol": "v8.4",
            "_finalized": False,
            "phases": {"coverage": {"unexplained": 2}},
            "risks": {"rows": [], "unanswered": ["R-F1"]},
        }), encoding="utf-8")
        res_bad = validate_mock_gate(bad_gate)
        self.assertFalse(res_bad["passed"])
        self.assertGreater(len(res_bad["reasons"]), 0)

        # 2. Feedback surfaces GATE_FAILED warning banner when gate fails
        manifest = self.root / "manifest.tsv"
        manifest.write_text(
            "case_id\ttarget\tfinding\tlevel\tentry\ttrigger_conditions\texpected_symptom\tcontrol\tobserve\tverdict\tfingerprint\trerun\tlast_run\tnotes\n"
            "c1\tt1\tR1\tL2\thttp:/v1/completions\tcondA\tsymA\tctrlA\tlog\tCONFIRMED\tfp\tbash run.sh\t2026-11-24\tconfirmed\n",
            encoding="utf-8",
        )
        fb = build_feedback(manifest, target="t1", gate_path=bad_gate)
        self.assertEqual(fb["gate_status"], "GATE_FAILED")
        self.assertIn("GATE_FAILED", format_feedback_scenario(fb))

        # 3. `mock_bridge.py learn --gate-json` refuses to save when gate fails
        ref_file = self.root / "ref.json"
        ref_file.write_text(json.dumps({
            "id": "generic_queue_drain_rule",
            "phases": ["kv_transfer"],
            "when": "异步任务写入后台队列后等待事件列表同步时。",
            "steps": ["检查清理路径是否先排空后台队列。"],
            "countercheck": "确认同步前已投递队列屏障。",
            "example": "事件列表清空后迟到任务重新追加旧事件。",
        }), encoding="utf-8")
        store = self.root / "learned.json"
        rc = bridge_main([
            "learn",
            "--method-id", "event_ordering",
            "--refinement-json", str(ref_file),
            "--case-id", "c1",
            "--gate-json", str(bad_gate),
            "--methods-store", str(store),
        ])
        self.assertEqual(rc, 1)
        self.assertFalse(store.exists())

        # 4. Clean v8.5 gate with non-empty target findings passes builtin validator
        good_gate = self.root / "good_gate.json"
        good_gate.write_text(json.dumps({
            "protocol": "v8.5",
            "phases": {"coverage": {"unexplained": 0}},
            "risks": {"rows": [{"risk_id": "R-F1", "verdict": "CONFIRMED"}], "unanswered": []},
            "findings": ["SYNC_SURFACES flush: submitted_synced=False"],
        }), encoding="utf-8")
        res_good = validate_mock_gate(good_gate, mock_hardening_root=self.root / "no_mock_here")
        self.assertTrue(res_good["passed"])
        self.assertEqual(res_good["miner"], "builtin")
        self.assertEqual(res_good["findings_count"], 1)


if __name__ == "__main__":
    unittest.main()
