from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rsi_orchestrator.verification.auto_repro import _classify_verdict, verify_report
from rsi_orchestrator.verification.probe_introspect import (
    introspect_issue_targets,
    parse_trackable_entry,
    rel_path_to_module,
)


class ProbeSynthesisHardeningTests(unittest.TestCase):
    def test_introspect_extracts_signatures_import_time_consts_and_fixture_hints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            pkg = repo / "demo_pkg"
            pkg.mkdir(parents=True)
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            (pkg / "comm_selector.py").write_text(
                "import os\n"
                "WARNING_INTERVAL = os.getenv('DEMO_WARN_INTERVAL', '5')\n"
                "STATIC_LIMIT = 128\n\n"
                "def select_comm(num_tokens: int, cfg=None) -> str:\n"
                "    ep = get_ep_group()\n"
                "    asc = get_ascend_config()\n"
                "    if num_tokens > STATIC_LIMIT and WARNING_INTERVAL:\n"
                "        return 'ALLTOALL'\n"
                "    return 'MC2'\n",
                encoding="utf-8",
            )
            issue = {
                "id": "I1",
                "question": "Does select_comm diverge across ranks?",
                "evidence": [{"path": "demo_pkg/comm_selector.py", "start_line": 7, "end_line": 10}],
            }
            info = introspect_issue_targets(repo, issue)
            self.assertEqual(info["primary_entry"], "demo_pkg.comm_selector.select_comm")
            self.assertEqual(len(info["symbols"]), 1)
            sym = info["symbols"][0]
            self.assertIn("def select_comm(num_tokens: int, cfg=None) -> str", sym["signature"])
            self.assertIn("get_ep_group", sym["global_helpers_called"])
            self.assertIn("get_ascend_config", sym["global_helpers_called"])
            consts = {c["name"]: c for c in sym["module_constants_read"]}
            self.assertTrue(consts["WARNING_INTERVAL"]["import_time_bound"])
            self.assertFalse(consts["STATIC_LIMIT"]["import_time_bound"])
            hints_blob = "\n".join(info["fixture_hints"])
            self.assertIn("patch_parallel_groups", hints_blob)
            self.assertIn("make_ascend_config", hints_blob)
            self.assertIn("patch the module attribute directly", hints_blob)

    def test_path_and_entry_parsers(self) -> None:
        self.assertEqual(rel_path_to_module("src/vllm_ascend/foo/bar.py"), "vllm_ascend.foo.bar")
        self.assertEqual(rel_path_to_module("vllm_ascend/foo/__init__.py"), "vllm_ascend.foo")
        self.assertEqual(
            parse_trackable_entry("vllm.distributed.shm_broadcast.MessageQueue.acquire_read"),
            ("vllm.distributed.shm_broadcast.MessageQueue", "acquire_read"),
        )
        self.assertIsNone(parse_trackable_entry("vllm_ascend/foo.py"))
        self.assertIsNone(parse_trackable_entry("unknown"))

    def test_classify_verdict_blocks_false_refutation_when_target_not_reached(self) -> None:
        verdict, note = _classify_verdict(
            {
                "before_fix": {
                    "status": "NOT_TRIGGERED",
                    "detail": "writer finished without warning",
                    "target_entry_checked": "demo_pkg.queue.MessageQueue.acquire_read",
                    "target_entry_hits": 0,
                },
                "after_fix": None,
            }
        )
        self.assertEqual(verdict, "INCONCLUSIVE")
        self.assertIn("TARGET_NOT_REACHED", note)

        verdict_ok, _ = _classify_verdict(
            {
                "before_fix": {
                    "status": "NOT_TRIGGERED",
                    "detail": "reader ran cleanly",
                    "target_entry_checked": "demo_pkg.queue.MessageQueue.acquire_read",
                    "target_entry_hits": 2,
                },
                "after_fix": None,
            }
        )
        self.assertEqual(verdict_ok, "REFUTED")

    def test_iterative_repair_loop_recovers_from_target_not_reached_and_exception(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            pkg = repo / "demo_pkg"
            pkg.mkdir(parents=True)
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            (pkg / "worker.py").write_text(
                "def check_budget(limit: int, used: int) -> bool:\n"
                "    # Bug: uses > instead of >=\n"
                "    return used > limit\n",
                encoding="utf-8",
            )
            report = {
                "issues": [
                    {
                        "id": "I1",
                        "status": "supported",
                        "phase": "prefill",
                        "question": "check_budget off-by-one at boundary",
                        "evidence": [{"path": "demo_pkg/worker.py", "start_line": 1, "end_line": 3}],
                    }
                ]
            }
            report_path = root / "report.json"
            report_path.write_text(json.dumps(report), encoding="utf-8")
            out_dir = root / "out"

            seen_calls: list[dict] = []

            def fake_synth(issue: dict, snippets: list[dict], prev_err: str | None) -> dict:
                attempt = len(seen_calls) + 1
                seen_calls.append(
                    {
                        "attempt": attempt,
                        "introspection": issue.get("_target_introspection"),
                        "repair_context": issue.get("_repair_context"),
                        "prev_err": prev_err,
                    }
                )
                if attempt == 1:
                    # Broken probe: never calls demo_pkg.worker.check_budget, falsely claims NOT_TRIGGERED
                    return {
                        "entry": "demo_pkg.worker.check_budget",
                        "case_script": (
                            "def run_e2e(phase):\n"
                            "    return {'status': 'NOT_TRIGGERED', 'detail': 'did not call target'}\n"
                        ),
                    }
                if attempt == 2:
                    # Broken probe: raises a runtime exception
                    return {
                        "entry": "demo_pkg.worker.check_budget",
                        "case_script": (
                            "def run_e2e(phase):\n"
                            "    raise ValueError('wrong fixture argument')\n"
                        ),
                    }
                # Attempt 3: actually calls target (from a worker thread too, verifying threading.setprofile!)
                return {
                    "entry": "demo_pkg.worker.check_budget",
                    "case_script": (
                        "import threading\n"
                        "from demo_pkg.worker import check_budget\n"
                        "def run_e2e(phase):\n"
                        "    box = []\n"
                        "    t = threading.Thread(target=lambda: box.append(check_budget(10, 10)))\n"
                        "    t.start(); t.join()\n"
                        "    if box[0] is False:\n"
                        "        return {'status': 'CONFIRMED', 'detail': 'boundary 10==10 returned False'}\n"
                        "    return {'status': 'NOT_TRIGGERED', 'detail': 'boundary handled'}\n"
                    ),
                }

            summary = verify_report(
                report_path=report_path,
                target_repo=repo,
                out_dir=out_dir,
                executor="local",
                synthesizer=fake_synth,
                max_attempts=3,
                probe_lib_dir=root / "empty_probes",
            )
            self.assertEqual(summary["confirmed_ids"], ["I1"])
            self.assertEqual(len(seen_calls), 3)
            # Introspection populated on attempt 1
            self.assertEqual(
                seen_calls[0]["introspection"]["primary_entry"],
                "demo_pkg.worker.check_budget",
            )
            # Attempt 2 received target_not_reached repair context
            self.assertEqual(seen_calls[1]["repair_context"]["failure_kind"], "target_not_reached")
            self.assertIn("did not call target", seen_calls[1]["repair_context"]["previous_case_script"])
            # Attempt 3 received execution_exception repair context
            self.assertEqual(seen_calls[2]["repair_context"]["failure_kind"], "execution_exception")
            self.assertIn("wrong fixture argument", seen_calls[2]["repair_context"]["error_detail"])
            # Verify threaded call was counted by hit gate
            before_fix = summary["results"][0]["before_fix"]
            self.assertEqual(before_fix["target_entry_checked"], "demo_pkg.worker.check_budget")
            self.assertGreaterEqual(before_fix["target_entry_hits"], 1)


if __name__ == "__main__":
    unittest.main()
