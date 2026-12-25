"""Unit tests for Full-Repo Multi-Agent Blind Audit (repo_swarm.py)."""

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rsi_analysis.cli.main import analyze, main
from rsi_analysis.core.lifecycle import LIFECYCLE_PHASES
from rsi_analysis.inputs.repository import open_repository
from rsi_analysis.core.repo_swarm import (
    _bind_handoff,
    merge_blind_swarm_reports,
    plan_swarm_dispatch,
    run_critic_pass,
    run_full_repo_blind_audit,
    scout_repo_subsystems,
)


class RepoSwarmTests(unittest.TestCase):
    def test_scout_repo_subsystems_partitions_and_ranks_without_scenario(self):
        fake_repo = SimpleNamespace(
            commit="abc123",
            files=[
                "README.md",
                "docs/guide.md",
                "tests/test_scheduler.py",
                "python/sglang/srt/disaggregation/decode.py",
                "python/sglang/srt/disaggregation/prefill.py",
                "python/sglang/srt/mem_cache/hiradix_cache.py",
                "python/sglang/srt/mem_cache/radix_cache.py",
                "python/sglang/srt/managers/scheduler.py",
                "python/sglang/srt/distributed/parallel_state.py",
                "python/sglang/srt/utils/misc.py",
            ],
        )
        cards = scout_repo_subsystems(fake_repo, max_shards=3, max_files_per_shard=4)
        self.assertEqual(len(cards), 3)
        subsystems = [c["subsystem"] for c in cards]
        # Tests/docs must never be scouted
        for card in cards:
            for f in card["focus_files"]:
                self.assertFalse(f.startswith(("tests/", "docs/", "README")))
            self.assertIn(card["subsystem"], card["scenario"])
            self.assertTrue(card.get("perspective"))
            self.assertIn(f"perspective={card['perspective']}", card["scenario"])
        # High-risk core subsystems must rank ahead of misc utils
        self.assertNotIn("sglang/utils", subsystems)

    def test_unique_stage_and_source_ownership_at_any_parallelism(self):
        files = ["engine/http/api_server.py", "engine/sched/scheduler.py",
                 "engine/a/prefill.py", "engine/b/kv_transfer.py",
                 "engine/c/model_runner.py", "engine/d/cleanup.py",
                 "engine/config/scheduler.py", "engine/distributed/parallel.py"]
        for limit in (1, 2, 3, 5, 9):
            with self.subTest(limit=limit):
                cards = scout_repo_subsystems(SimpleNamespace(files=files), max_shards=limit)
                self.assertLessEqual(len(cards), limit)
                phases = [p for c in cards for p in c["required_phases"]]
                paths = [p for c in cards for p in c["focus_files"]]
                if limit <= len(LIFECYCLE_PHASES):
                    self.assertEqual(len(phases), len(set(phases)))
                self.assertTrue(all(c["required_phases"] for c in cards))
                self.assertEqual(len(paths), len(set(paths)))
                self.assertTrue(set(LIFECYCLE_PHASES).issubset(phases))
                edges = {ph: targets for c in cards for ph, targets in c["outgoing_edges"].items()}
                self.assertEqual(set(edges), set(LIFECYCLE_PHASES))
                self.assertIn("decode", edges["prefill"])
                self.assertIn("scheduling", edges["decode"])
                self.assertIn("response_cleanup", edges["kv_transfer"])
                self.assertTrue(set(files[:6]).issubset(paths))
                self.assertIn("async_step_handoff", phases)
                self.assertEqual(cards, scout_repo_subsystems(SimpleNamespace(files=files[::-1]), max_shards=limit))

    def test_horizontal_check_outside_top_subsystems_has_one_owner(self):
        repo = SimpleNamespace(files=["api/api_server.py", "other/distributed/parallel.py",
                                      "other/compilation/triton/kernel.py"])
        upstream = SimpleNamespace(files=["src/sched/scheduler.py", "src/out/output_processor.py"])
        card, = scout_repo_subsystems(repo, upstream=upstream, max_shards=1, max_files_per_shard=1)
        self.assertIn("cross_replica_sync", card["required_phases"])
        self.assertIn("execution_mode_parity", card["required_phases"])
        self.assertEqual(card["upstream_entries"]["response_cleanup"], "src/out/output_processor.py")
        self.assertEqual(card["upstream_entries"]["scheduling"], "src/sched/scheduler.py")
        self.assertEqual(len(card["focus_files"]), 1)

    def test_unresolved_corrections_keep_their_worker_identity(self):
        repo = SimpleNamespace(files=["engine/api_server.py", "gpu/model_runner.py"])
        cards = scout_repo_subsystems(repo, max_shards=2)
        pending = {"kind": "issues", "id": "D1", "record": "broken"}
        workers = [{"card": c, "report": {"investigation_status": "converged",
                    "pending_corrections": [pending], "recovery_log": [pending],
                    "coverage": [{"phase": ph, "status": "checked", "evidence": [{"path": "a.py"}]}
                                 for ph in c["required_phases"]]}} for c in cards]
        report = merge_blind_swarm_reports(workers, repo=repo)
        self.assertEqual(report["review_status"], "partial")
        self.assertEqual({p["shard_id"] for p in report["pending_corrections"]}, {c["shard_id"] for c in cards})
        self.assertEqual(report["pending_corrections"], report["recovery_log"])

    def test_owner_gap_survives_other_workers_success(self):
        repo = SimpleNamespace(files=["engine/api_server.py", "gpu/model_runner.py"])
        cards = scout_repo_subsystems(repo, max_shards=2)
        def worker_report(card):
            return {"investigation_status": "converged", "coverage": [
                {"phase": phase, "status": "checked", "evidence": [{"path": "a.py"}]}
                for phase in card["phase_owners"] if phase not in card["required_phases"]
            ]}
        report = merge_blind_swarm_reports(
            [{"card": c, "report": worker_report(c)} for c in cards], repo=repo)
        self.assertEqual(report["review_status"], "partial")
        self.assertTrue(set(LIFECYCLE_PHASES).issubset(report["full_repo_swarm"]["coverage_gaps"]))
        self.assertTrue(all(row["status"] == "unexamined" for row in report["coverage"]))

    def test_worker_failure_does_not_hide_missing_stage_or_discard_other_results(self):
        def worker(repo, model, turns, *, swarm_task, **kwargs):
            if "ingress" in swarm_task["required_phases"]:
                raise RuntimeError("worker failed")
            return {"investigation_status": "converged", "coverage": [
                {"phase": ph, "status": "checked", "evidence": [{"path": "b.py"}]}
                for ph in swarm_task["required_phases"]]}
        report = run_full_repo_blind_audit(
            SimpleNamespace(files=["api/api_server.py", "gpu/decode.py"]),
            analyze_fn=worker, model_factory=object, enable_critic=False)
        self.assertEqual(report["review_status"], "partial")
        self.assertIn("ingress", report["full_repo_swarm"]["coverage_gaps"])
        self.assertNotIn("decode", report["full_repo_swarm"]["coverage_gaps"])

    def test_real_controller_exchanges_pinned_evidence_without_repeating_phase_review(self):
        calls = []
        class Replay:
            def respond(self, messages):
                context = json.loads(messages[1]["content"])
                state = json.loads(messages[-1]["content"])
                task = context["swarm_task"]
                phases = task["required_phases"]
                calls.append((task["kind"], state, task))
                if task["kind"] == "handoff":
                    issue = task["pending_issues"][0]
                    evidence = task["prior_coverage"]["response_cleanup"]["evidence"]
                    return json.dumps({"updates": {"issues": [{
                        **issue, "status": "refuted", "decision": "wait before releasing",
                        "anchor": "wait_for_transfer(block)", "evidence": evidence,
                    }]}, "finish": {"coverage_review": []}})
                if not state["recent_source"]:
                    return json.dumps({"calls": [{"tool": "read_file", "args": {
                        "path": task["focus_files"][0], "start": 1, "end": 2}}]})
                ref = {"read_id": "target:R1", "start": 1, "end": 2}
                updates = {"coverage": [
                    {"phase": ph, "status": "checked", "observation": "checked boundary",
                     "boundaries": ["block reuse"], "evidence": [ref]} for ph in phases]}
                if "scheduling" in phases:
                    issue = {"id": "local1", "phase": "scheduling", "status": "open",
                             "question": "Reuse before transfer?", "resource": "block",
                             "configuration": "async", "observation": "cancel releases block",
                             "next_read": "check wait in cleanup", "handoff_phase": "response_cleanup",
                             "evidence": [ref]}
                    updates["issues"] = [issue, {**issue, "id": "local2"}]
                return json.dumps({"updates": updates, "finish": {"coverage_review": [
                    {"phase": ph, "observation": "done"} for ph in phases]}})

        with tempfile.TemporaryDirectory() as root:
            for path, code in (("sched/scheduler.py", "cancel(block)"),
                               ("out/cleanup.py", "wait_for_transfer(block)")):
                source = Path(root) / path
                source.parent.mkdir()
                source.write_text("def run(block):\n    " + code + "\n")
            with open_repository(root, kind="directory") as repo:
                load = Mock(wraps=repo._source_text)
                repo._source_text = load
                for rounds in (0, 3):
                    calls.clear()
                    load.reset_mock()
                    report = run_full_repo_blind_audit(
                        repo, analyze_fn=analyze, model_factory=Replay, workers=2,
                        max_turns_per_shard=4, max_followup_rounds=rounds, enable_critic=False)
                    self.assertFalse(repo.reads)
                    self.assertEqual(load.call_count, 2)
                    self.assertEqual(report["full_repo_swarm"]["coverage_gaps"], [], report)
                    self.assertEqual(len(report["issues"]), 1)
                    for _, state, task in calls:
                        self.assertEqual([r["phase"] for r in state["coverage"]], task["required_phases"])
                    followups = [c for c in calls if c[0] == "handoff"]
                    if not rounds:
                        self.assertFalse(followups)
                        self.assertEqual(report["investigation_status"], "partial")
                        self.assertEqual(report["review_status"], "partial")
                        self.assertEqual(report["issue_summary"]["open"], 1)
                        continue
                    self.assertEqual(len(followups), 1, report)
                    self.assertEqual(followups[0][1]["work_item"]["kind"], "issue")
                    self.assertEqual(len(followups[0][1]["recent_source"]), 2)
                    self.assertEqual(report["review_status"], "complete", report)
                    self.assertEqual(report["issue_summary"]["refuted"], 1)
                    self.assertEqual(len(report["issues"][0]["contributors"]), 2)
                    self.assertEqual(report["issues"][0]["evidence"][0]["path"], "out/cleanup.py")
                    self.assertEqual(report["analysis_stats"]["controller_errors"], 0)

    def test_followup_does_not_bounce_back_or_repeat_a_completed_audit(self):
        seen = []

        def worker(repo, model, turns, *, swarm_task, **kwargs):
            phases = swarm_task["required_phases"]
            issues = []
            if "scheduling" in phases:
                issues = [{"id": "X", "phase": "scheduling", "question": "Guard?",
                           "status": "open", "resource": "KV", "configuration": "async",
                           "next_read": "read cleanup", "observation": "reuse",
                           "evidence": [], "handoff_phase": "response_cleanup"}]
            elif swarm_task["kind"] == "handoff":
                seen.append(swarm_task["owner"])
                self.assertEqual(phases, [])
                issues = [{**swarm_task["pending_issues"][0], "handoff_phase": "scheduling"}]
            return {"investigation_status": "converged", "issues": issues}

        report = run_full_repo_blind_audit(
            SimpleNamespace(files=["core/scheduler.py", "out/cleanup.py"]),
            analyze_fn=worker, model_factory=object, max_followup_rounds=5, enable_critic=False)
        self.assertEqual(seen, [report["full_repo_swarm"]["phase_owners"]["response_cleanup"]])
        self.assertEqual(len(report["issues"][0]["handoff_history"]), 1)
        self.assertEqual(report["review_status"], "partial")
        self.assertEqual(report["issue_summary"]["open"], 1)

    def test_cli_rejects_unread_entries_and_accepts_distinct_phase_reads(self):
        class Replay:
            model = "offline"

            def respond(self, messages):
                task = json.loads(messages[1]["content"])["swarm_task"]
                state = json.loads(messages[-1]["content"])
                if not state["recent_source"]:
                    paths = list(task["phase_entries"].values())
                    return json.dumps({"calls": [
                        {"tool": "read_file", "args": {"path": path, "start": 1, "end": 2}}
                        for path in (paths if read_all else paths[:1])]})
                reads = {r["path"]: r["read_id"] for r in state["recent_source"]}
                rows = [{"phase": ph, "status": "checked", "boundaries": ["route"],
                         "observation": "checked entry", "evidence": [{
                             "read_id": reads.get(task["phase_entries"].get(ph), "target:R1"),
                             "start": 1, "end": 2}]} for ph in task["required_phases"]]
                return json.dumps({"updates": {"coverage": rows}, "finish": {"coverage_review": rows}})

        with tempfile.TemporaryDirectory() as root:
            for stem in ("api_server", "scheduler", "prefill", "kv_transfer", "decode", "cleanup"):
                directory = Path(root) / stem
                directory.mkdir()
                (directory / (stem + ".py")).write_text("def run(x):\n    return submit(x)\n")
            argv = ["rsi-analyze", root, "--full-repo-swarm", "--swarm-shards", "3",
                    "--swarm-workers", "2", "--max-turns", "2", "--community", "off"]
            for read_all in (False, True):
                output = io.TextIOWrapper(io.BytesIO())
                with patch("rsi_analysis.cli.main.ChatModel", return_value=Replay()), \
                        patch.object(sys, "argv", argv), patch.object(sys, "stdout", output):
                    result = main()
                self.assertEqual(result, 0)
                report = json.loads(output.buffer.getvalue())
                self.assertEqual(report["review_status"], "complete" if read_all else "partial")
                self.assertEqual(len(report["inspected_paths"]), 6 if read_all else 3)
                self.assertEqual(len(report["full_repo_swarm"]["coverage_gaps"]), 0 if read_all else 3)

    def test_run_full_repo_blind_audit_parallel_merge_dedup_and_critic(self):
        fake_repo = SimpleNamespace(
            commit="deadbeef",
            files=[
                "vllm_ascend/worker/model_runner_v1.py",
                "vllm_ascend/core/recompute_scheduler.py",
                "vllm_ascend/distributed/kv_transfer/mooncake.py",
            ],
        )
        seen_scenarios = []

        def fake_analyze(repo, model, max_turns, *, scenario=None, **kwargs):
            seen_scenarios.append(scenario)
            if "worker" in (scenario or ""):
                return {
                    "investigation_status": "converged",
                    "model_rounds": 4,
                    "inspected_paths": ["vllm_ascend/worker/model_runner_v1.py"],
                    "inspected_sources": {"target": ["vllm_ascend/worker/model_runner_v1.py"]},
                    "coverage": [{"phase": "decode", "status": "checked", "observation": "ok"}],
                    "issues": [
                        {
                            "id": "I1",
                            "phase": "decode",
                            "status": "supported",
                            "question": "Dummy run skips DP all_reduce causing deadlock",
                            "observation": "obs1",
                            "decision": "dec1",
                            "evidence": [{"path": "vllm_ascend/worker/model_runner_v1.py"}],
                        }
                    ],
                }
            return {
                "investigation_status": "converged",
                "model_rounds": 3,
                "inspected_paths": ["vllm_ascend/core/recompute_scheduler.py"],
                "inspected_sources": {"target": ["vllm_ascend/core/recompute_scheduler.py"]},
                "coverage": [{"phase": "scheduling", "status": "checked", "observation": "ok"}],
                "issues": [
                    {
                        "id": "I1",
                        "phase": "decode",
                        "status": "supported",
                        "question": "Dummy run skips DP all_reduce causing deadlock",  # exact dup across shard
                        "observation": "obs_dup",
                        "decision": "dec_dup",
                        "evidence": [{"path": "vllm_ascend/core/recompute_scheduler.py"}],
                    },
                    {
                        "id": "I2",
                        "phase": "scheduling",
                        "status": "supported",
                        "question": "Preemption leaks KV cache block reference",
                        "observation": "obs2",
                        "decision": "dec2",
                        "evidence": [{"path": "vllm_ascend/core/recompute_scheduler.py"}],
                    },
                ],
            }

        class FakeCriticModel:
            def respond(self, messages):
                return json.dumps({
                    "reviews": [
                        {"id": "I1", "verdict": "KEEP", "reason": "verified DP deadlock"},
                        {"id": "I2", "verdict": "DOWNGRADE_NEEDS_VERIFY", "reason": "check caller guard"},
                    ],
                    "cross_subsystem_notes": ["scheduler preemption interacts with worker dummy_run"],
                })

        report = run_full_repo_blind_audit(
            fake_repo,
            analyze_fn=fake_analyze,
            model_factory=FakeCriticModel,
            max_shards=2,
            workers=2,
            enable_critic=True,
        )
        self.assertEqual(report["investigation_mode"], "full_repo_swarm")
        self.assertEqual(report["investigation_status"], "converged")
        self.assertEqual(report["full_repo_swarm"]["shard_count"], 2)
        self.assertEqual(len(seen_scenarios), 2)
        # Duplicate issue across shards must be merged down to 2 unique issues
        self.assertEqual(len(report["issues"]), 2)
        self.assertEqual(report["critic_summary"]["kept"], 1)
        self.assertEqual(report["critic_summary"]["downgraded"], 1)
        self.assertEqual(len(report["critic_summary"]["cross_subsystem_notes"]), 1)
        findings_by_id = {f["id"]: f for f in report["findings"]}
        self.assertEqual(set(findings_by_id), {"I1", "I2"})
        self.assertEqual(findings_by_id["I1"]["status"], "runtime_unverified")
        self.assertEqual(findings_by_id["I1"]["critic_review"]["verdict"], "KEEP")
        self.assertEqual(findings_by_id["I2"]["status"], "needs_verify")
        self.assertEqual(findings_by_id["I2"]["critic_review"]["verdict"], "DOWNGRADE_NEEDS_VERIFY")

    def test_critic_duplicate_excluded_from_findings_and_bind_handoff_guard(self):
        merged = {
            "issues": [
                {"id": "I1", "status": "supported", "question": "Deadlock A", "evidence": []},
                {"id": "I2", "status": "supported", "question": "Deadlock A dup", "evidence": []},
                {"id": "I3", "status": "supported", "question": "Speculative leak", "evidence": []},
            ],
            "findings": [],
        }

        class CriticModel:
            def respond(self, messages):
                return json.dumps({
                    "reviews": [
                        {"id": "I1", "verdict": "KEEP", "reason": "solid"},
                        {"id": "I2", "verdict": "DUPLICATE", "reason": "same as I1"},
                        {"id": "I3", "verdict": "DOWNGRADE_NEEDS_VERIFY", "reason": "unproven"},
                    ],
                    "cross_subsystem_notes": [],
                })

        out = run_critic_pass(merged, CriticModel())
        self.assertEqual(len(out["issues"]), 3)
        self.assertEqual(out["critic_summary"]["duplicates"], 1)
        self.assertEqual([f["id"] for f in out["findings"]], ["I1", "I3"])
        self.assertEqual(out["findings"][0]["status"], "runtime_unverified")
        self.assertEqual(out["findings"][1]["status"], "needs_verify")

        card = {
            "pending_issues": [
                {
                    "id": "I1", "phase": "scheduling", "resource": "kv", "question": "q",
                    "configuration": "c", "status": "open", "observation": "o", "next_read": "n",
                    "handoff_phase": "decode",
                    "evidence": [{"repo": "upstream", "commit": "abc", "path": "a.py", "start": 1, "end": 2}],
                }
            ],
            "prior_coverage": {},
        }
        with self.assertRaisesRegex(ValueError, "unavailable repo: upstream"):
            _bind_handoff(card, {"target": SimpleNamespace(commit="abc"), "upstream": None})

    def test_plan_swarm_dispatch_auto_across_all_input_modes(self):
        small_repo = SimpleNamespace(files=[f"pkg/a/f{i}.py" for i in range(6)] + [f"pkg/b/f{i}.py" for i in range(4)])
        d_small = plan_swarm_dispatch(small_repo, mode="auto")
        self.assertFalse(d_small["use_swarm"])
        self.assertEqual(d_small["reason"], "auto_small_repo")

        med_repo = SimpleNamespace(
            files=[f"vllm/sub{s}/file{i}.py" for s in range(6) for i in range(12)]
        )
        d_med = plan_swarm_dispatch(med_repo, mode="auto")
        self.assertTrue(d_med["use_swarm"])
        self.assertEqual(d_med["reason"], "auto_full_repo_blind")
        self.assertEqual(d_med["max_shards"], 5)
        self.assertEqual(d_med["workers"], 4)

        big_repo = SimpleNamespace(
            files=[f"vllm/sub{s}/file{i}.py" for s in range(10) for i in range(30)]
        )
        d_big = plan_swarm_dispatch(big_repo, mode="auto")
        self.assertTrue(d_big["use_swarm"])
        self.assertEqual(d_big["max_shards"], 8)
        self.assertEqual(d_big["workers"], 4)

        mega_repo = SimpleNamespace(
            files=[f"sglang/sub{s}/mod{m}/file{i}.py" for s in range(18) for m in range(3) for i in range(15)]
        )
        d_mega = plan_swarm_dispatch(mega_repo, mode="auto")
        self.assertTrue(d_mega["use_swarm"])
        self.assertGreater(d_mega["max_shards"], 12)
        self.assertEqual(d_mega["workers"], 4)
        mega_cards = scout_repo_subsystems(mega_repo, max_shards=d_mega["max_shards"], max_files_per_shard=10)
        self.assertGreater(len(mega_cards), 12)
        self.assertTrue(all(c["required_phases"] for c in mega_cards))

        # Scenario mode: 1 subsystem -> focused single agent; >=2 subsystems -> multi-agent
        d_scen1 = plan_swarm_dispatch(
            med_repo, scenario="vllm serve --tp 8", lead_paths=["vllm/sub0/file0.py"], mode="auto"
        )
        self.assertFalse(d_scen1["use_swarm"])
        self.assertEqual(d_scen1["reason"], "auto_scenario_focused")

        d_scen2 = plan_swarm_dispatch(
            med_repo, scenario="vllm serve --tp 8 --kv-transfer",
            lead_paths=["vllm/sub0/file0.py", "vllm/sub1/file0.py"], mode="auto",
        )
        self.assertTrue(d_scen2["use_swarm"])
        self.assertEqual(d_scen2["reason"], "auto_scenario_multi_subsystem")

        # Incident mode: 1 subsystem -> focused; >=2 subsystems -> multi-agent
        d_inc1 = plan_swarm_dispatch(
            med_repo, symptom="OOM", lead_paths=["vllm/sub0/file0.py"], mode="auto"
        )
        self.assertFalse(d_inc1["use_swarm"])
        self.assertEqual(d_inc1["reason"], "auto_incident_focused")

        d_inc2 = plan_swarm_dispatch(
            med_repo, symptom="rank hang",
            lead_paths=["vllm/sub0/file0.py", "vllm/sub2/file0.py"], mode="auto",
        )
        self.assertTrue(d_inc2["use_swarm"])
        self.assertEqual(d_inc2["reason"], "auto_incident_multi_subsystem")

        # Explicit overrides
        self.assertFalse(plan_swarm_dispatch(big_repo, mode="off")["use_swarm"])
        self.assertTrue(plan_swarm_dispatch(small_repo, mode="on")["use_swarm"])

    def test_scout_scenario_leads_and_critic_transient_retry(self):
        fake_repo = SimpleNamespace(
            files=[
                "vllm/core/scheduler.py",
                "vllm/distributed/parallel.py",
                "vllm/custom_target/special_feature.py",
            ]
        )
        cards = scout_repo_subsystems(
            fake_repo,
            max_shards=2,
            scenario="vllm serve --enable-special-feature",
            lead_paths=["vllm/custom_target/special_feature.py"],
        )
        self.assertTrue(any(c["subsystem"] == "vllm/custom_target" for c in cards))
        self.assertTrue(all("Deployment/startup context: vllm serve --enable-special-feature" in c["scenario"] for c in cards))

        attempts = {"n": 0}

        class FlakyCritic:
            def respond(self, messages):
                attempts["n"] += 1
                if attempts["n"] == 1:
                    raise RuntimeError("Post loadCodeAssist: EOF")
                return json.dumps({
                    "reviews": [{"id": "I1", "verdict": "KEEP", "reason": "ok after retry"}],
                    "cross_subsystem_notes": [],
                })

        merged = {"issues": [{"id": "I1", "status": "supported", "question": "q", "evidence": []}], "findings": []}
        with patch("rsi_analysis.core.repo_swarm.time.sleep"):
            out = run_critic_pass(merged, FlakyCritic(), max_retries=2)
        self.assertEqual(attempts["n"], 2)
        self.assertEqual(out["critic_summary"]["kept"], 1)

    def test_joint_plugin_and_upstream_shards_and_validation(self):
        from rsi_analysis.core.convergence import _validate_swarm_update

        plugin_repo = SimpleNamespace(
            files=[
                "vllm_ascend/worker/model_runner_v1.py",
                "vllm_ascend/worker/worker_v1.py",
                "vllm_ascend/distributed/parallel_state.py",
                "vllm_ascend/attention/mla_v1.py",
                "vllm_ascend/platform.py",
                "vllm_ascend/kv_offload/npu_dma.py",
            ]
        )
        upstream_repo = SimpleNamespace(
            files=[
                "vllm/v1/core/sched/scheduler.py",
                "vllm/v1/core/kv_cache_manager.py",
                "vllm/v1/simple_kv_offload/scheduler.py",
                "vllm/v1/simple_kv_offload/worker.py",
                "vllm/v1/engine/output_processor.py",
            ]
        )
        dispatch = plan_swarm_dispatch(
            plugin_repo,
            upstream=upstream_repo,
            scenario="vllm serve --async-scheduling --kv-offloading-size 192",
            lead_paths=["vllm_ascend/worker/model_runner_v1.py"],
            upstream_lead_paths=["vllm/v1/core/sched/scheduler.py", "vllm/v1/simple_kv_offload/scheduler.py"],
            mode="auto",
        )
        self.assertTrue(dispatch["use_swarm"])
        self.assertEqual(dispatch["reason"], "auto_scenario_multi_subsystem")
        self.assertGreaterEqual(len(dispatch["upstream_lead_subsystems"]), 2)

        cards = scout_repo_subsystems(
            plugin_repo,
            upstream=upstream_repo,
            max_shards=5,
            max_files_per_shard=4,
            scenario="vllm serve --async-scheduling --kv-offloading-size 192",
            lead_paths=["vllm_ascend/worker/model_runner_v1.py"],
            upstream_lead_paths=["vllm/v1/core/sched/scheduler.py", "vllm/v1/simple_kv_offload/scheduler.py"],
        )
        self.assertEqual(len(cards), 5)
        upstream_cards = [c for c in cards if c.get("primary_repo") == "upstream"]
        target_cards = [c for c in cards if c.get("primary_repo") == "target"]
        self.assertEqual(len(upstream_cards), 2)
        self.assertEqual(len(target_cards), 3)
        # All 6 lifecycle phases must be uniquely owned across target + upstream shards
        all_phases = [ph for c in cards for ph in c["required_phases"]]
        self.assertEqual(len(all_phases), len(set(all_phases)))
        self.assertTrue(set(LIFECYCLE_PHASES).issubset(all_phases))
        # Upstream scheduler must be a first-class focus_file on an upstream shard
        upstream_focus = [p for c in upstream_cards for p in c["focus_files"]]
        self.assertIn("vllm/v1/core/sched/scheduler.py", upstream_focus)
        self.assertTrue(all(c["subsystem"].startswith("upstream:") for c in upstream_cards))
        self.assertTrue(all("repo='upstream'" in c["scenario"] for c in upstream_cards))

        # _validate_swarm_update must enforce phase_entries against upstream.reads for upstream shards
        sched_card = next(c for c in upstream_cards if "scheduling" in c["required_phases"])
        self.assertEqual(sched_card["phase_entries"].get("scheduling"), "vllm/v1/core/sched/scheduler.py")
        empty_target = SimpleNamespace(reads={})
        empty_upstream = SimpleNamespace(reads={})
        with self.assertRaisesRegex(ValueError, "Inspect the assigned upstream entry"):
            _validate_swarm_update(
                sched_card,
                "coverage",
                {"phase": "scheduling", "status": "checked"},
                {},
                None,
                empty_target,
                empty_upstream,
            )
        read_upstream = SimpleNamespace(reads={"R1": {"path": "vllm/v1/core/sched/scheduler.py"}})
        _validate_swarm_update(
            sched_card,
            "coverage",
            {"phase": "scheduling", "status": "checked"},
            {},
            None,
            empty_target,
            read_upstream,
        )

    def test_extract_scenario_tokens_keeps_mode_values_and_drops_disabled_envs(self):
        from rsi_analysis.inputs.paths import extract_scenario_tokens

        cmd = (
            "export ENABLE_FAST_PATH=1\n"
            "export DISABLED_DIAG_HOOK=0\n"
            "export OTHER_OFF=false\n"
            "sglang serve --hicache-io-backend direct --hicache-mem-layout page_first_direct "
            "--hicache-write-policy write_through --speculative-algorithm DFLASH "
            "--port 30000 --host 0.0.0.0\n"
        )
        tokens = extract_scenario_tokens(cmd)
        self.assertIn("page_first_direct", tokens)
        self.assertIn("write_through", tokens)
        self.assertIn("direct", tokens)
        self.assertIn("DFLASH", tokens)
        self.assertIn("ENABLE_FAST_PATH", tokens)
        self.assertNotIn("DISABLED_DIAG_HOOK", tokens)
        self.assertNotIn("OTHER_OFF", tokens)
        # Mode values must rank ahead of flag/env names
        self.assertLess(tokens.index("page_first_direct"), tokens.index("ENABLE_FAST_PATH"))

    def test_prune_scenario_disabled_pr_paths_prunes_dead_subpackage_only(self):
        from rsi_analysis.inputs.pr_sharding import prune_scenario_disabled_pr_paths

        files_content = {
            "pkg/core/active_mod.py": "from pkg.extra.live_helper import run\n",
            "pkg/extra/live_helper.py": "import os\ndef run(): return os.environ.get('ENABLE_LIVE', '0')\n",
            "pkg/extra/live_with_profile_off.py": (
                "ENV_MAIN = 'ENABLE_LIVE'\n"
                "ENV_PROFILE = 'ENABLE_LIVE_PROFILE'\n"
                "def run(): return 1\n"
            ),
            "pkg/diag/shadow_gate.py": (
                "import os\n"
                "ENABLED = os.environ.get('ENABLE_DIAG_SHADOW', '0') == '1'\n"
                "from pkg.diag.vendored import kernel\n"
            ),
            "pkg/diag/vendored/__init__.py": "from pkg.diag.vendored.kernel import run\n",
            "pkg/diag/vendored/kernel.py": "def run(): return 1\n",
        }
        fake_repo = SimpleNamespace(
            files=sorted(files_content),
            _source_text=lambda p: files_content[p],
        )
        comp = SimpleNamespace(
            path_statuses={
                "pkg/core/active_mod.py": "modified",
                "pkg/extra/live_helper.py": "added",
                "pkg/extra/live_with_profile_off.py": "added",
                "pkg/diag/shadow_gate.py": "added",
                "pkg/diag/vendored/__init__.py": "added",
                "pkg/diag/vendored/kernel.py": "added",
            }
        )
        scenario = "export ENABLE_LIVE=1\nexport ENABLE_LIVE_PROFILE=0\nexport ENABLE_DIAG_SHADOW=0\nserve --port 8000\n"
        kept, pruned = prune_scenario_disabled_pr_paths(
            fake_repo, sorted(files_content), comp, scenario
        )
        self.assertEqual(
            kept,
            [
                "pkg/core/active_mod.py",
                "pkg/extra/live_helper.py",
                "pkg/extra/live_with_profile_off.py",
            ],
        )
        self.assertEqual(
            pruned,
            [
                "pkg/diag/shadow_gate.py",
                "pkg/diag/vendored/__init__.py",
                "pkg/diag/vendored/kernel.py",
            ],
        )


if __name__ == "__main__":
    unittest.main()
