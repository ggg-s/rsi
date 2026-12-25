"""Unit tests for inner-loop Stage 2 (`auto_repro.py`)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rsi_orchestrator.verification.auto_repro as auto_repro
import rsi_orchestrator.evolution.benchmark_suite as benchmark_suite
import rsi_orchestrator.evolution.self_iterate as self_iterate


class AutoReproTests(unittest.TestCase):
    def test_verify_report_end_to_end_confirmed_refuted_retry_and_unreachable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            repo = tmp_dir / "sample_repo"
            pkg = repo / "engine"
            pkg.mkdir(parents=True)
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            cache_py = pkg / "cache.py"
            original_code = (
                "def append_slot(slots, max_slots, used):\n"
                "    # Buggy: appends dummy slot even when used == max_slots\n"
                "    slots.append(0)\n"
                "    return len(slots)\n"
                "\n"
                "def safe_divide(a, b):\n"
                "    if b == 0:\n"
                "        return 0\n"
                "    return a / b\n"
            )
            cache_py.write_text(original_code, encoding="utf-8")

            from rsi_analysis.inputs.repository import open_repository
            with open_repository(repo) as source:
                commit = source.commit
            report = {
                "snapshots": {"target": commit, "upstream": "def67890"},
                "model_rounds": 8,
                "analysis_stats": {"controller_errors": 0},
                "issue_summary": {"discovered": 4, "supported": 4},
                "issues": [
                    {
                        "id": "I1",
                        "phase": "kv_transfer",
                        "status": "supported",
                        "question": "append_slot overflows max_slots when buffer is already full",
                        "configuration": "used == max_slots",
                        "decision": "Unconditional append exceeds max_slots",
                        "evidence": [{"path": "engine/cache.py", "start_line": 1, "end_line": 4}],
                    },
                    {
                        "id": "I2",
                        "phase": "prefill",
                        "status": "supported",
                        "question": "safe_divide crashes on zero denominator",
                        "configuration": "b == 0",
                        "decision": "Division by zero crash",
                        "evidence": [{"path": "engine/cache.py", "start_line": 6, "end_line": 9}],
                    },
                    {
                        "id": "I3",
                        "phase": "decode",
                        "status": "open",
                        "question": "append_slot second check exercising bounded retry",
                        "configuration": "used == max_slots",
                        "decision": "Overflow on boundary",
                        "evidence": [{"path": "engine/cache.py", "start_line": 1, "end_line": 4}],
                    },
                    {
                        "id": "I4",
                        "phase": "kv_transfer",
                        "status": "supported",
                        "question": "hccl multistream deadlock under real NPU stress",
                        "configuration": "npugraph enabled",
                        "decision": "HCCL deadlock",
                        "evidence": [{"path": "engine/cache.py", "start_line": 1, "end_line": 4}],
                    },
                ],
            }
            report_path = tmp_dir / "report.json"
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

            probe_i1 = (
                "from engine.cache import append_slot\n"
                "def run_e2e(phase: str) -> dict:\n"
                "    slots = [1, 2]\n"
                "    n = append_slot(slots, max_slots=2, used=2)\n"
                "    if n > 2:\n"
                "        return {'status': 'CONFIRMED', 'detail': f'len={n} > 2', 'entry': 'engine.cache.append_slot', 'observed': n, 'expected': 2}\n"
                "    return {'status': 'NOT_TRIGGERED', 'detail': f'len={n} <= 2', 'entry': 'engine.cache.append_slot', 'observed': n, 'expected': 2}\n"
            )
            fix_patch_i1 = (
                "--- a/engine/cache.py\n"
                "+++ b/engine/cache.py\n"
                "@@ -1,4 +1,5 @@\n"
                " def append_slot(slots, max_slots, used):\n"
                "     # Buggy: appends dummy slot even when used == max_slots\n"
                "-    slots.append(0)\n"
                "+    if used < max_slots:\n"
                "+        slots.append(0)\n"
                "     return len(slots)\n"
            )
            probe_i2 = (
                "from engine.cache import safe_divide\n"
                "def run_e2e(phase: str) -> dict:\n"
                "    val = safe_divide(10, 0)\n"
                "    if val == 0:\n"
                "        return {'status': 'NOT_TRIGGERED', 'detail': 'zero guard present', 'entry': 'engine.cache.safe_divide', 'observed': val, 'expected': 0}\n"
                "    return {'status': 'CONFIRMED', 'detail': 'unexpected result', 'entry': 'engine.cache.safe_divide'}\n"
            )

            retry_calls: list[tuple[str, str | None]] = []

            def fake_synth(issue: dict, snippets: list[dict], prev_err: str | None) -> dict:
                iid = issue["id"]
                retry_calls.append((iid, prev_err))
                self.assertTrue(len(snippets) >= 1)
                if iid == "I1":
                    return {"case_script": probe_i1, "fix_patch": fix_patch_i1, "entry": "engine.cache.append_slot"}
                if iid == "I2":
                    return {"case_script": probe_i2, "fix_patch": "", "entry": "engine.cache.safe_divide"}
                if iid == "I3":
                    if prev_err is None:
                        return {"case_script": "def run_e2e(phase):\n    return 1 / 0\n", "fix_patch": ""}
                    return {"case_script": probe_i1, "fix_patch": fix_patch_i1, "entry": "engine.cache.append_slot"}
                raise AssertionError(f"Synthesizer should not be called for hardware-only issue {iid}")

            out_dir = tmp_dir / "repro_out"
            summary = auto_repro.verify_report(
                report_path=report_path,
                target_repo=repo,
                out_dir=out_dir,
                target_name="sample_repo",
                executor="local",
                synthesizer=fake_synth,
                max_attempts=2,
            )

            # Original repo must NEVER be mutated
            self.assertEqual(cache_py.read_text(encoding="utf-8"), original_code)

            # Verdicts
            self.assertEqual(summary["confirmed_ids"], ["I1", "I3"])
            self.assertEqual(summary["refuted_ids"], ["I2"])
            self.assertEqual(summary["unreachable_ids"], ["I4"])
            self.assertEqual(summary["inconclusive_ids"], [])

            # I3 retried once after harness failure
            i3_calls = [c for c in retry_calls if c[0] == "I3"]
            self.assertEqual(len(i3_calls), 2)
            self.assertIsNone(i3_calls[0][1])
            self.assertIn("ZeroDivisionError", i3_calls[1][1] or "")

            # manifest.tsv plugs directly into self_iterate.score_run
            score = self_iterate.score_run(
                Path(summary["verified_report"]),
                Path(summary["manifest"]),
                target="sample_repo",
            )
            self.assertEqual(score["confirmed_total"], 2)
            self.assertEqual(score["confirmed_hits"], 2)
            self.assertEqual(score["recall"], 1.0)
            self.assertEqual(score["false_positives"], 1)  # UNREACHABLE is inconclusive

            # Verified report stamps verified_real_bug=True on CONFIRMED issues -> EXTRA_REAL_BUG in dual-layer grader
            verified_doc = json.loads(Path(summary["verified_report"]).read_text(encoding="utf-8"))
            by_id = {row["id"]: row for row in verified_doc["issues"]}
            self.assertTrue(by_id["I1"].get("verified_real_bug"))
            self.assertFalse(by_id["I2"].get("verified_real_bug", False))

            # Clean PR containing only verified I1 should be graded EXTRA_REAL_BUG, NOT FALSE_POSITIVE
            clean_case = {
                "id": "sample-clean",
                "kind": "pr_negative",
                "expected_decision": "APPROVE",
            }
            only_i1_report = {
                "pr_verdict": {"decision": "REQUEST_CHANGES"},
                "issues": [{**by_id["I1"], "pr_relation": "introduced_by_pr"}],
                "investigation_status": "converged",
            }
            graded = benchmark_suite.grade_case_report(only_i1_report, clean_case)
            self.assertEqual(graded["outcome"], "EXTRA_REAL_BUG")
            self.assertFalse(graded["false_positive"])
            self.assertTrue(graded["extra_real_bug"])
            self.assertEqual(graded["matched_issue_ids"], ["I1"])

    def test_resolve_executor_auto(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plain_repo = root / "plain_repo"
            plain_repo.mkdir()
            va_repo = root / "va_repo"
            (va_repo / "vllm_ascend").mkdir(parents=True)

            mock_pkgs = root / "mock_packages"
            (mock_pkgs / "mock_bootstrap").mkdir(parents=True)
            hardening = root / "mock_hardening"
            (hardening / "hardening").mkdir(parents=True)
            vllm_src = root / "vllm"
            vllm_src.mkdir()

            # Without compiled .so -> falls back to local even for vllm_ascend
            self.assertEqual(
                auto_repro.resolve_executor(
                    "auto", va_repo,
                    mock_runtime_pkgs=mock_pkgs, mock_hardening_root=hardening, vllm_src=vllm_src,
                ),
                "local",
            )
            # With compiled .so present -> auto selects rsimock for vllm_ascend, local for plain repo
            (mock_pkgs / "libvllm_ascend_C.so").write_bytes(b"fake")
            self.assertEqual(
                auto_repro.resolve_executor(
                    "auto", va_repo,
                    mock_runtime_pkgs=mock_pkgs, mock_hardening_root=hardening, vllm_src=vllm_src,
                ),
                "rsimock",
            )
            self.assertEqual(
                auto_repro.resolve_executor(
                    "auto", plain_repo,
                    mock_runtime_pkgs=mock_pkgs, mock_hardening_root=hardening, vllm_src=vllm_src,
                ),
                "local",
            )

    def test_select_verification_level_routing(self) -> None:
        from rsi_orchestrator.verification.mock_bridge import triage_issue

        # 1. Hardware-only -> L4 skip_hardware
        hw_issue = {"phase": "kv_transfer", "question": "hccl multistream deadlock on 910B"}
        p_hw = auto_repro.select_verification_level(hw_issue, triage_issue(hw_issue), "rsimock")
        self.assertEqual((p_hw["level"], p_hw["execution_mode"]), ("L4", "skip_hardware"))

        # 2. HTTP / ingress with live serve -> L1; without live serve -> unavailable
        http_issue = {"phase": "ingress", "question": "router X-data-parallel-rank header dropped on /v1/completions"}
        p_http = auto_repro.select_verification_level(
            http_issue, triage_issue(http_issue), "rsimock", http_serve_available=True
        )
        self.assertEqual((p_http["level"], p_http["execution_mode"]), ("L1", "rsimock_http"))
        p_missing = auto_repro.select_verification_level(
            http_issue, triage_issue(http_issue), "rsimock", http_serve_available=False
        )
        self.assertEqual((p_missing["level"], p_missing["execution_mode"]), ("L1", "unavailable"))

        # 3. KV offload under rsimock -> L2; under local -> L4
        kv_issue = {"phase": "kv_transfer", "question": "kv offload block sync race"}
        p_kv_mock = auto_repro.select_verification_level(kv_issue, triage_issue(kv_issue), "rsimock")
        self.assertEqual((p_kv_mock["level"], p_kv_mock["execution_mode"]), ("L2", "rsimock_module"))
        p_kv_local = auto_repro.select_verification_level(kv_issue, triage_issue(kv_issue), "local")
        self.assertEqual((p_kv_local["level"], p_kv_local["execution_mode"]), ("L4", "local_unit"))

        # 4. Hybrid verification_hint: rank/branch collective asymmetry mentioning "hccl deadlock" & "vllm serve"
        # runs in mock-e2e (L2 rsimock_module) instead of being skipped as real-npu or blocked on L1 HTTP
        coll_issue = {
            "phase": "decode",
            "question": "rank 1 early return skips hccl all_reduce causing deadlock under vllm serve",
            "verification_hint": {"surface": "collective_symmetry", "requires_real_hardware": False},
        }
        t_coll = triage_issue(coll_issue)
        self.assertEqual((t_coll["route"], t_coll["level"]), ("mock-e2e", "L2"))
        self.assertIn("comm_ledger", t_coll["observe"])
        p_coll = auto_repro.select_verification_level(coll_issue, t_coll, "rsimock", http_serve_available=False)
        self.assertEqual((p_coll["level"], p_coll["execution_mode"]), ("L2", "rsimock_module"))

        # 5. Python AsyncStream / stream=True lifecycle bug is not misclassified as NPU physical stream hardware
        py_stream_issue = {"phase": "cleanup", "question": "AsyncStream stream=True client disconnect leaks request state"}
        p_stream = auto_repro.select_verification_level(py_stream_issue, triage_issue(py_stream_issue), "rsimock")
        self.assertEqual((p_stream["level"], p_stream["execution_mode"]), ("L2", "rsimock_module"))

        # 6. Explicit real_hardware_timing hint still enforces skip_hardware
        real_hw_hint = {
            "phase": "decode",
            "question": "kernel race under concurrent dispatch",
            "verification_hint": {"surface": "real_hardware_timing", "requires_real_hardware": True},
        }
        p_real = auto_repro.select_verification_level(real_hw_hint, triage_issue(real_hw_hint), "rsimock")
        self.assertEqual((p_real["level"], p_real["execution_mode"]), ("L4", "skip_hardware"))

    def test_remote_mock_parsing_and_executor_resolution(self) -> None:
        from rsi_orchestrator.verification.mock_bridge import triage_issue

        self.assertEqual(auto_repro.parse_remote_mock("server182:gq-vllm-backup"), ("server182", "gq-vllm-backup"))
        self.assertEqual(auto_repro.parse_remote_mock("server182"), ("server182", None))
        with self.assertRaises(ValueError):
            auto_repro.parse_remote_mock("server182:")

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "any_repo"
            repo.mkdir()
            self.assertEqual(
                auto_repro.resolve_executor("auto", repo, remote_mock="server182:gq-vllm-backup"),
                "remote_rsimock",
            )

        kv_issue = {"phase": "kv_transfer", "question": "kv offload block sync race"}
        plan = auto_repro.select_verification_level(kv_issue, triage_issue(kv_issue), "remote_rsimock")
        self.assertEqual((plan["level"], plan["execution_mode"]), ("L2", "rsimock_module"))

        banner_output = "Authorized users only.\n{\"closed_loop_passed\": true, \"before_fix\": {\"status\": \"CONFIRMED\"}}\n"
        parsed = auto_repro._extract_json_object(banner_output)
        self.assertTrue(parsed["closed_loop_passed"])

    def test_active_mock_probe_flips_static_approve_miss_to_confirmed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            (repo / "worker" / "v2").mkdir(parents=True)
            (repo / "worker" / "v2" / "utils.py").write_text(
                "def check_component(c):\n    return c is not None and c.numel() > 0\n",
                encoding="utf-8",
            )
            rep_path = root / "static_report.json"
            rep_path.write_text(
                json.dumps({
                    "issues": [],
                    "changed_paths": ["worker/v2/utils.py"],
                    "pr_verdict": {"decision": "APPROVE", "blocking_issue_ids": [], "summary": "clean"},
                }),
                encoding="utf-8",
            )

            def fake_synth(issue, snippets, prev_err):
                return {
                    "entry": "worker/v2/utils.py:check_component",
                    "case_script": (
                        "def run_e2e(phase='before'):\n"
                        "    from worker.v2.utils import check_component\n"
                        "    try:\n"
                        "        check_component({'non_tensor': 1})\n"
                        "    except AttributeError as e:\n"
                        "        return {'status': 'CONFIRMED', 'detail': str(e), 'entry': 'worker/v2/utils.py:check_component'}\n"
                        "    return {'status': 'NOT_TRIGGERED', 'detail': 'ok', 'entry': 'worker/v2/utils.py:check_component'}\n"
                    ),
                    "fix_patch": (
                        "--- a/worker/v2/utils.py\n"
                        "+++ b/worker/v2/utils.py\n"
                        "@@ -1,2 +1,2 @@\n"
                        " def check_component(c):\n"
                        "-    return c is not None and c.numel() > 0\n"
                        "+    return hasattr(c, 'numel') and c.numel() > 0\n"
                    ),
                }

            summary = auto_repro.verify_report(
                report_path=rep_path,
                target_repo=repo,
                out_dir=root / "repro_out",
                executor="local",
                synthesizer=fake_synth,
                active_mock_probe=True,
                max_active_probes=1,
            )
            self.assertEqual(summary["confirmed_ids"], ["M1"])
            verified = json.loads((root / "repro_out" / "report_verified.json").read_text(encoding="utf-8"))
            self.assertEqual(verified["pr_verdict"]["decision"], "REQUEST_CHANGES")
            self.assertEqual(len(verified["issues"]), 1)
            self.assertTrue(verified["issues"][0]["verified_real_bug"])

    def test_patch_skew_invalidates_legacy_positive_and_negative_evidence(self):
        for status in ("CONFIRMED", "NOT_TRIGGERED"):
            evidence = {
                "vllm_env_adapter": {"in_repo_patch_skew": {"failed_patch": "vllm.patch"}},
                "before_fix": {"status": status}, "after_fix": {"status": "NOT_TRIGGERED"},
            }
            verdict, detail = auto_repro._classify_verdict(evidence, require_closed_loop=True)
            self.assertEqual(verdict, "INCONCLUSIVE")
            self.assertIn("ENV_MISMATCH", detail)

    def test_missing_dependency_is_neither_refutation_nor_a_successful_fix(self):
        missing = {"status": "NOT_TRIGGERED", "detail": "torch unavailable: No module named 'torch'"}
        for result in ({"before_fix": missing},
                       {"before_fix": {"status": "CONFIRMED"}, "after_fix": missing}):
            verdict, _ = auto_repro._classify_verdict(result, require_closed_loop=True)
            self.assertEqual(verdict, "INCONCLUSIVE")

    def test_classify_verdict_rejects_harness_noise_and_unclosed_active_probes(self) -> None:
        # 1. Identical error in before_fix and after_fix must be INCONCLUSIVE (not fake CONFIRMED)
        v1, _ = auto_repro._classify_verdict(
            {
                "before_fix": {"status": "CONFIRMED", "detail": "AttributeError: type object '__file__' has no attribute 'endswith'"},
                "after_fix": {"status": "CONFIRMED", "detail": "AttributeError: type object '__file__' has no attribute 'endswith'"},
            },
            require_closed_loop=True,
        )
        self.assertEqual(v1, "INCONCLUSIVE")

        # 2. Unclosed before_fix without after_fix (or NPU tensor assertion) must be INCONCLUSIVE
        v2, _ = auto_repro._classify_verdict(
            {"before_fix": {"status": "CONFIRMED", "detail": "RuntimeError: state must be an NPU tensor"}},
            require_closed_loop=True,
        )
        self.assertEqual(v2, "INCONCLUSIVE")
        v2b, _ = auto_repro._classify_verdict(
            {"before_fix": {"status": "CONFIRMED", "detail": "TypeError: 'NoneType' object is not subscriptable"}, "after_fix": None},
            require_closed_loop=True,
        )
        self.assertEqual(v2b, "INCONCLUSIVE")
        v2c, _ = auto_repro._classify_verdict(
            {
                "before_fix": {"status": "CONFIRMED", "detail": "SystemError: <built-in function get_arch> returned NULL without setting an exception"},
                "after_fix": {"status": "NOT_TRIGGERED", "detail": "ok"},
            },
            require_closed_loop=True,
        )
        self.assertEqual(v2c, "INCONCLUSIVE")

        # 3. True closed loop (before=CONFIRMED -> after=NOT_TRIGGERED) is accepted as CONFIRMED
        v3, _ = auto_repro._classify_verdict(
            {
                "before_fix": {"status": "CONFIRMED", "detail": "AttributeError: 'dict' object has no attribute 'numel'"},
                "after_fix": {"status": "NOT_TRIGGERED", "detail": "clean"},
            },
            require_closed_loop=True,
        )
        self.assertEqual(v3, "CONFIRMED")

    def test_two_stage_active_probe_and_ssh_retry(self) -> None:
        import subprocess
        from unittest.mock import patch

        # 1. _run_ssh_with_retry retries transient rc=255 / Connection closed and succeeds
        fail_proc = subprocess.CompletedProcess(["ssh"], 255, "", "Connection closed by 1.2.3.4 port 22")
        ok_proc = subprocess.CompletedProcess(["ssh"], 0, "ok", "")
        with patch("rsi_orchestrator.verification.auto_repro.subprocess.run", side_effect=[fail_proc, ok_proc]) as run_mock, \
             patch("rsi_orchestrator.verification.auto_repro.time.sleep") as sleep_mock:
            res = auto_repro._run_ssh_with_retry(["ssh", "host", "true"], max_retries=3, backoff_base=0.1)
            self.assertEqual(res.returncode, 0)
            self.assertEqual(run_mock.call_count, 2)
            sleep_mock.assert_called_once()

        # 2. Two-stage active probe: Stage 1 omits fix_patch, confirms failure on before_fix,
        #    Stage 2 receives exact failure detail and emits fix_patch for full closed loop
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "target_repo"
            (repo / "vllm_ascend" / "worker" / "v2").mkdir(parents=True)
            (repo / "vllm_ascend" / "worker" / "v2" / "utils.py").write_text(
                "def zero_kv(items):\n    return [x.numel() for x in items]\n",
                encoding="utf-8",
            )
            report = {
                "pr_verdict": {"decision": "APPROVE", "blocking_issue_ids": [], "summary": "ok"},
                "issues": [],
                "changed_paths": ["vllm_ascend/worker/v2/utils.py"],
            }
            report_path = root / "report.json"
            report_path.write_text(json.dumps(report), encoding="utf-8")

            synth_calls: list[str | None] = []
            probe_script = (
                "from vllm_ascend.worker.v2.utils import zero_kv\n"
                "def run_e2e(phase):\n"
                "    try:\n"
                "        zero_kv([{'meta': 1}])\n"
                "        return {'status': 'NOT_TRIGGERED', 'detail': 'handled', 'entry': 'zero_kv'}\n"
                "    except AttributeError as e:\n"
                "        return {'status': 'CONFIRMED', 'detail': f'AttributeError: {e}', 'entry': 'zero_kv'}\n"
            )
            fix_patch = (
                "--- a/vllm_ascend/worker/v2/utils.py\n"
                "+++ b/vllm_ascend/worker/v2/utils.py\n"
                "@@ -1,2 +1,2 @@\n"
                " def zero_kv(items):\n"
                "-    return [x.numel() for x in items]\n"
                "+    return [x.numel() for x in items if hasattr(x, 'numel')]\n"
            )

            def two_stage_synth(issue, snippets, prev_err):
                synth_calls.append(prev_err)
                if prev_err and "STAGE-2 CLOSED-LOOP FIX SYNTHESIS" in prev_err:
                    return {"case_script": probe_script, "fix_patch": fix_patch, "entry": "zero_kv"}
                # Stage 1 intentionally omits fix_patch!
                return {"case_script": probe_script, "fix_patch": "", "entry": "zero_kv"}

            summary = auto_repro.verify_report(
                report_path=report_path,
                target_repo=repo,
                out_dir=root / "repro_out",
                executor="local",
                synthesizer=two_stage_synth,
                active_mock_probe=True,
                max_active_probes=1,
            )
            self.assertEqual(len(synth_calls), 2)
            self.assertIn("STAGE-2 CLOSED-LOOP FIX SYNTHESIS", synth_calls[1] or "")
            self.assertEqual(summary["confirmed_ids"], ["M1"])

        # 3. _extract_diff_hunk_windows captures deep hunk line numbers (e.g. line 1200)
        sample_diff = (
            "--- a/vllm_ascend/platform.py\n"
            "+++ b/vllm_ascend/platform.py\n"
            "@@ -1198,5 +1200,6 @@ def _get_variant():\n"
            "+    return 'v4'\n"
        )
        windows = auto_repro._extract_diff_hunk_windows(sample_diff, "vllm_ascend/platform.py", 1500, pad=20)
        self.assertEqual(windows, [(1180, 1226)])
        # Unmatched file falls back to top 160 lines
        self.assertEqual(auto_repro._extract_diff_hunk_windows(sample_diff, "other.py", 500), [(1, 160)])

    def test_windows_snapshot_extraction_and_patchless_apply(self) -> None:
        import subprocess
        from unittest.mock import patch
        from rsi_mock import pr_mock_e2e

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "git_repo"
            repo.mkdir()
            subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@t.com"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "t"], check=True, capture_output=True)
            (repo / "pkg").mkdir()
            (repo / "pkg" / "calc.py").write_text("def div(a, b):\n    return a / b\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)
            sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()

            # 1. Pure-Python snapshot extraction works without invoking any external `tar` binary
            snap_dir, resolved_sha = auto_repro._verification_snapshot(
                {"commit": sha, "snapshots": {"target": sha}}, repo, root / "snaps", sha
            )
            self.assertEqual(resolved_sha, sha)
            self.assertTrue((snap_dir / "pkg" / "calc.py").is_file())

            # 2. Pure-Python fallback applies CRLF unified diff even when neither `patch` nor `git` is in PATH
            work = root / "work"
            (work / "pkg").mkdir(parents=True)
            (work / "pkg" / "calc.py").write_bytes(b"# header\r\ndef div(a, b):\r\n    return a / b\r\n")
            patch_file = root / "fix.patch"
            patch_file.write_bytes(
                b"--- a/pkg/calc.py\r\n"
                b"+++ b/pkg/calc.py\r\n"
                b"@@ -1,2 +1,4 @@\r\n"
                b" def div(a, b):\r\n"
                b"+    if b == 0:\r\n"
                b"+        return 0\r\n"
                b"     return a / b\r\n"
            )
            with patch.object(pr_mock_e2e.shutil, "which", return_value=None), \
                    patch.object(pr_mock_e2e, "_find_patch_executable", return_value=None):
                ok, err = pr_mock_e2e._apply_fix_patch(work, patch_file)
            self.assertTrue(ok, msg=err)
            self.assertIn("if b == 0:", (work / "pkg" / "calc.py").read_text(encoding="utf-8"))

            # 3. Synthesizer forwards reasoning_effort to ChatModel
            with patch.dict("os.environ", {"RSI_MODEL_URL": "http://newapi.internal/v1/chat/completions"}):
                with patch("rsi_analysis.cli.main.ChatModel") as mock_chat:
                    auto_repro._build_synthesizer("chat", "deepseek-flash", reasoning_effort="high")
                    self.assertEqual(mock_chat.call_args.kwargs.get("reasoning_effort"), "high")

    def test_l1_service_http_smoke_and_l2_escalation_mitigation(self) -> None:
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "vllm_ascend_repo"
            (repo / "vllm_ascend" / "models" / "deepseek_v4").mkdir(parents=True)
            (repo / "vllm_ascend" / "models" / "deepseek_v4" / "indexer.py").write_text(
                "def get_spec(bs):\n    return {32: 32}[bs]\n", encoding="utf-8"
            )
            (repo / "vllm_ascend" / "core").mkdir(parents=True)
            (repo / "vllm_ascend" / "core" / "sched.py").write_text(
                "def step(x):\n    return x\n", encoding="utf-8"
            )

            report_path = root / "report.json"
            report_path.write_text(
                json.dumps(
                    {
                        "commit": None,
                        "pr_verdict": {"decision": "REQUEST_CHANGES", "blocking_issue_ids": ["I1", "I2"]},
                        "issues": [
                            {
                                "id": "I1",
                                "phase": "kv_transfer",
                                "status": "supported",
                                "attribution": "introduced_by_pr",
                                "question": "kv offload shutdown skips NPUDmaCopyBackend.shutdown",
                                "evidence": [{"repo": "target", "path": "vllm_ascend/core/sched.py"}],
                            },
                            {
                                "id": "I2",
                                "phase": "decode",
                                "status": "supported",
                                "attribution": "introduced_by_pr",
                                "question": "empty speculative output omits finished_requests",
                                "evidence": [{"repo": "target", "path": "vllm_ascend/core/sched.py"}],
                            },
                            {
                                "id": "I3",
                                "phase": "ingress",
                                "status": "supported",
                                "attribution": "introduced_by_pr",
                                "question": "router X-data-parallel-rank header causes 500 on /v1/completions",
                                "verification_hint": {"surface": "http_routing", "required_levels": ["L1"]},
                                "evidence": [{"repo": "target", "path": "vllm_ascend/core/sched.py"}],
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            def fake_synth(issue: dict, _snippets: list[dict], _prev_err: str | None) -> dict:
                return {
                    "case_script": "def run_e2e(phase):\n    return {'status': 'NOT_TRIGGERED', 'http_status': 200}\n",
                    "fix_edits": [
                        {"path": "vllm_ascend/core/sched.py", "target": "return x", "replacement": "return x + 0"}
                    ],
                    "entry": "vllm_ascend.core.sched.step",
                }

            def fake_remote_exec(*, case_id: str, target_entry: str | None = None, **_kw) -> dict:
                # Child-process L1 HTTP probes MUST NOT pass parent-process sys.setprofile target_entry
                if "s1-http-smoke" in case_id or "l1-http" in case_id or case_id.endswith("-i3"):
                    self.assertIsNone(target_entry)
                if "s1-http-smoke" in case_id:
                    return {
                        "schema": "rsi.execution/v1",
                        "pr_id": case_id,
                        "before_fix": {
                            "status": "CONFIRMED",
                            "http_status": 503,
                            "detail": "vllm serve failed to start before /health=200: KeyError: 2",
                            "observed": {
                                "log_tail": 'File "/workspace/repo/vllm_ascend/models/deepseek_v4/indexer.py", line 2\nKeyError: 2'
                            },
                        },
                        "after_fix": None,
                    }
                if case_id.endswith("-i1-l1-http"):
                    return {
                        "schema": "rsi.execution/v1",
                        "pr_id": case_id,
                        "before_fix": {"status": "CONFIRMED", "http_status": 500, "detail": "EngineDeadError HTTP 500"},
                        "after_fix": {"status": "NOT_TRIGGERED", "http_status": 200, "detail": "all 200"},
                    }
                if case_id.endswith("-i2-l1-http"):
                    # Outer DP wave loop self-healed I2 under live HTTP traffic!
                    return {
                        "schema": "rsi.execution/v1",
                        "pr_id": case_id,
                        "before_fix": {"status": "NOT_TRIGGERED", "http_status": 200, "detail": "3:3 balanced in DP wave"},
                        "after_fix": {"status": "NOT_TRIGGERED", "http_status": 200, "detail": "3:3 balanced"},
                    }
                return {
                    "schema": "rsi.execution/v1",
                    "pr_id": case_id,
                    "before_fix": {
                        "status": "CONFIRMED",
                        "http_status": 500,
                        "detail": "reproduced",
                        **({"target_entry_checked": target_entry, "target_entry_hits": 1} if target_entry else {}),
                    },
                    "after_fix": {
                        "status": "NOT_TRIGGERED",
                        "http_status": 200,
                        "detail": "cleared",
                        **({"target_entry_checked": target_entry, "target_entry_hits": 1} if target_entry else {}),
                    },
                }

            with patch.object(auto_repro, "_check_remote_container_health", return_value={"healthy": True}), \
                    patch.object(auto_repro, "_sync_repo_to_remote"), \
                    patch.object(auto_repro, "_execute_remote_rsimock", side_effect=fake_remote_exec):
                summary = auto_repro.verify_report(
                    report_path=report_path,
                    target_repo=repo,
                    out_dir=root / "out",
                    target_name="pr3",
                    executor="remote_rsimock",
                    remote_mock="server182:gq-vllm-backup",
                    synthesizer=fake_synth,
                    scenario="export VLLM_USE_SIMPLE_KV_OFFLOAD=1\nvllm serve /mnt/dsv4 --block-size 32 --kv-offloading-backend native",
                    service_http_smoke=True,
                    escalate_service_http=True,
                    probe_lib_dir=root / "empty_probes",
                    register_probes=False,
                )

            # 1. Stage-0 S1 L1 HTTP smoke gate ran and confirmed startup crash
            self.assertEqual(summary["service_smoke"]["verdict"], "CONFIRMED")
            self.assertIn("S1", summary["confirmed_ids"])
            # 2. Direct L1 issue I3 ran via self-managed rsimock_http WITHOUT RSI_MOCK_SERVE_URL env var!
            self.assertIn("I3", summary["confirmed_ids"])
            # 3. Verify L2->L1 escalation verdicts in report_verified.json
            verified = json.loads(Path(summary["verified_report"]).read_text(encoding="utf-8"))
            by_id = {row["id"]: row for row in verified["issues"]}
            self.assertEqual(by_id["I1"]["service_level_verdict"], "L1_HTTP_CONFIRMED")
            self.assertEqual(by_id["I2"]["service_level_verdict"], "MITIGATED_AT_SERVICE_LEVEL")
            self.assertTrue(by_id["I2"]["service_mitigated"])
            # I2 was mitigated at service level -> removed from blocking_issue_ids, while I1, I3, S1 remain blocking!
            blocking = verified["pr_verdict"]["blocking_issue_ids"]
            self.assertNotIn("I2", blocking)
            self.assertIn("I1", blocking)
            self.assertIn("I3", blocking)
            self.assertIn("S1", blocking)
            self.assertEqual(by_id["S1"]["evidence"][0]["path"], "vllm_ascend/models/deepseek_v4/indexer.py")


if __name__ == "__main__":
    unittest.main()
