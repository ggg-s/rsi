"""Integration checks on the boundaries between the three packages."""
import json
import tempfile
import unittest
from pathlib import Path

from rsi_orchestrator.adjudication import _classify_verdict
from rsi_orchestrator.verification.auto_repro import verify_report
from rsi_orchestrator.verification.mock_bridge import export_report
from rsi_orchestrator.verification.planner import select_verification_level, triage_issue


class ContractTests(unittest.TestCase):
    def test_evidence_requirements_and_target_hits_apply_to_both_phases(self):
        issue = {"phase": "kv_transfer", "verification_hint": {"required_levels": ["L2", "L3"]}}
        plan = select_verification_level(issue, triage_issue(issue), "rsimock")
        self.assertIn("content_comparison", plan["required_evidence"])
        execution = {"schema": "rsi.execution/v1",
                     "before_fix": {"status": "CONFIRMED"},
                     "after_fix": {"status": "NOT_TRIGGERED"}}
        for key in ("before_fix", "after_fix"):
            self.assertEqual(_classify_verdict(execution, plan=plan)[0], "INCONCLUSIVE")
            execution[key]["content_comparison"] = {"mismatches": int(key == "before_fix")}
        self.assertEqual(_classify_verdict(execution, plan=plan)[0], "CONFIRMED")
        execution["after_fix"].update(target_entry_checked="cache.read", target_entry_hits=0)
        self.assertEqual(_classify_verdict(execution, plan=plan)[0], "INCONCLUSIVE")
        execution["after_fix"]["target_entry_hits"] = 1
        execution["gate"] = {"passed": False}
        self.assertEqual(_classify_verdict(execution, plan=plan)[0], "INCONCLUSIVE")

    def test_duplicate_filtered_and_http_requirement_preserved_without_service(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = root / "report.json"
            issue = {"id": "I1", "phase": "ingress", "status": "open", "question": "HTTP request"}
            duplicate = dict(issue, id="I2", critic_review={"verdict": "DUPLICATE"})
            report.write_text(json.dumps({"analysis_schema": "rsi.analysis/v1", "issues": [issue, duplicate]}))
            self.assertEqual(len(export_report(report, root / "export", "target")), 1)
            summary = verify_report(report_path=report, target_repo=root, out_dir=root / "out", executor="local")
            self.assertEqual(summary["total_triaged"], 1)
            self.assertEqual(summary["inconclusive_ids"], ["I1"])
            row = summary["results"][0]
            self.assertIsNone(row["evidence_path"])
            self.assertEqual(json.loads(Path(row["plan_path"]).read_text())["required_levels"], ["L1"])
            self.assertEqual(len(json.loads(report.read_text())["issues"]), 2)

    def test_env_mismatch_classified_as_inconclusive_not_confirmed(self) -> None:
        for detail in (
            "InternalTorchDynamoError: AttributeError: type object 'Tensor' has no attribute 'is_npu'",
            "AssertionError: Device properties not initialized. Please call init_device_properties_triton() first.",
            "patch_kv_cache_utils import failed with AttributeError: module vllm has no attribute v1",
        ):
            verdict, note = _classify_verdict({"before_fix": {"status": "CONFIRMED", "detail": detail}})
            self.assertEqual(verdict, "INCONCLUSIVE")
            self.assertIn("ENV_MISMATCH", note)
