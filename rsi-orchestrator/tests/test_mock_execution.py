import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from rsi_orchestrator.verification import auto_repro


class MockExecutionTests(unittest.TestCase):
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
