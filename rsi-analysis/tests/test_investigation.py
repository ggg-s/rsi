"""Exercise investigation decisions with scripted JSON and local Git fixtures only."""

import sys
from pathlib import Path
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import io
import json
import tempfile
import unittest
from functools import partial
from pathlib import Path
from unittest.mock import patch

from rsi_analysis.inputs.community import Community
from rsi_analysis.core.lifecycle import LIFECYCLE_PHASES, lifecycle_plan, report_plan
from rsi_analysis.core.lifecycle_survey import source_windows, survey_lifecycle
from rsi_analysis.cli.main import ChatModel, analyze as analyze_current, finish_last_submission, main, run_tool
from rsi_analysis.inputs.repository import Sources, discover_vllm_sources, open_repository


analyze = partial(analyze_current, legacy_fixed_rounds=True)


def action(name, **args):
    return json.dumps({"tool": name, "args": args})


class InvestigationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name)
        # Earlier call sites can hide a definition in reference search samples.
        (path / "worker.py").write_text("callback()\n" * 90 + "async def callback():\n    pass\n")
        opened = open_repository(path, kind="directory")
        self.repo = opened.__enter__()
        self.addCleanup(opened.__exit__, None, None, None)
        self.sources = Sources(self.repo)

    def test_definition_and_read_windows_share_real_citations(self):
        hits = run_tool({"tool": "find_definitions", "args": {"symbol": "callback", "read_matches": 1}}, self.sources)
        self.assertEqual([h["line"] for h in hits["result"]["matches"]], [91])
        self.assertFalse(self.repo.find_definitions("call")["matches"])
        first = self.repo.read_file("worker.py", 1, 1000)
        self.assertEqual((first["end"], first["next_start"]), (80, 81))
        read = hits["result"]["reads"][0]
        self.assertEqual((read["start"], read["end"], read["next_start"]), (71, 92, None))
        cite = {"read_id": read["read_id"], "start": 91, "end": 91}
        self.assertEqual(self.sources.cite(cite)["code"], "async def callback():")
        with self.assertRaises(ValueError):
            self.sources.cite({**cite, "start": 2})
        with self.assertRaises(ValueError):
            self.repo.read_file("worker.py", center=93)

    def test_qualified_methods_skip_overloads_and_read_the_concrete_body(self):
        with tempfile.TemporaryDirectory() as base:
            path = Path(base) / "cache.py"
            path.write_text(
                "from typing import overload as signature\n"
                "class Blocks:\n"
                "    @signature\n    def get_ids(self, tag: int) -> list: ...\n"
                "    @signature\n    def get_ids(self, tag: str) -> tuple: ...\n"
                "    def get_ids(self, tag):\n        return self.ids[tag]\n\n"
                "class Manager:\n"
                "    def get_ids(self, request_id):\n        return self.blocks[request_id].get_ids(0)\n"
            )
            with open_repository(path.parent, kind="directory") as repo:
                sources = Sources(repo)
                args = {"symbol": "get_ids", "read_matches": 2}
                result = run_tool({"tool": "find_definitions", "args": args}, sources)["result"]
                self.assertEqual([row["kind"] for row in result["matches"]],
                                 ["implementation", "implementation", "overload", "overload"])
                self.assertEqual([row["definition"]["qualified_name"] for row in result["reads"]],
                                 ["Blocks.get_ids", "Manager.get_ids"])
                result = run_tool({"tool": "find_definitions", "args": {**args, "symbol": "Manager.get_ids"}}, sources)["result"]
                selected = result["reads"][0]
                self.assertEqual(len(result["reads"]), 1)
                self.assertIn("return self.blocks[request_id].get_ids(0)",
                              sources.cite({key: selected[key] for key in ("read_id", "start", "end")})["code"])

    def test_survey_window_centers_on_handoff_in_selected_implementation(self):
        with tempfile.TemporaryDirectory() as base:
            root = Path(base)
            path = root / "runner.py"
            path.write_text(
                "class TestScheduler:\n"
                "    def schedule(self):\n"
                "        scheduler_output = SchedulerOutput(fake=True)\n"
                "        return scheduler_output\n"
                "class Scheduler:\n"
                "    def schedule(self):\n"
                "        # scheduler_output = SchedulerOutput(comment=True)\n"
                + "        request.advance()\n" * 60
                + "        if request.ready:\n"
                "            scheduler_output = SchedulerOutput(request=request)\n"
                "            return scheduler_output\n"
            )
            (root / "runtime.rs").write_text("fn start(request: Request) {\n    worker.submit(request);\n}\n")
            with open_repository(root, name="upstream", kind="directory") as upstream:
                windows, errors = source_windows(Sources(self.repo, upstream), [
                    {"repo": "unknown", "path": "runner.py"},
                    {"repo": "upstream", "path": "runner.py", "symbol": "Scheduler.schedule",
                     "query": "scheduler_output = SchedulerOutput("},
                    {"repo": "upstream", "path": "runtime.rs", "query": "worker.submit(request);"},
                ])
                window, rust = windows
                self.assertEqual(len(errors), 1)
                self.assertEqual(rust["anchor"]["line"], 2)
                self.assertEqual(window["anchor"]["symbol"], "Scheduler.schedule")
                self.assertEqual(window["anchor"]["line"], 69)
                self.assertLessEqual(len(window["lines"]), 28)
                evidence = {key: window[key] for key in ("read_id", "start", "end")}
                excerpt = upstream.cite(evidence)["code"]
                self.assertIn("if request.ready", excerpt)
                self.assertIn("SchedulerOutput(request=request)", excerpt)
                self.assertNotIn("fake=True", excerpt)
                self.assertNotIn("comment=True", excerpt)

    def test_survey_follows_missing_handoffs_across_repositories_with_a_shared_budget(self):
        with tempfile.TemporaryDirectory() as base:
            root = Path(base)
            (root / "connector.py").write_text(
                "class Connector:\n    def __init__(self):\n        self.pending = {}\n"
                + "\n" * 40
                + "def select(config):\n    if config.remote:\n        return RemoteConnector()\n"
            )
            (root / "engine").mkdir()
            (root / "engine" / "scheduler.py").write_text(
                "class Scheduler:\n    def schedule(self, request):\n"
                + "        request.advance()\n" * 40
                + "        if request.ready:\n            worker.submit(request.blocks)\n"
            )
            methods = json.loads((Path(__file__).resolve().parent.parent / "rsi_analysis" / "resources" / "methods.json").read_text(encoding="utf-8"))
            seen = []
            outer = self

            class Replay:
                def respond(self, messages):
                    payload = json.loads(messages[-1]["content"])
                    if "phase_guides" in payload:
                        return json.dumps({"phase_reads": {phase: [
                            {"repo": "target", "path": "connector.py", "symbol": "Connector.__init__"}
                        ] for phase in LIFECYCLE_PHASES}})
                    phase = payload["phase"]
                    seen.append(phase)
                    result = dict(status="mapped", name="候选交接", input="请求块", output="执行方",
                                  condition="部署配置尚未提供", check="是否放行同一请求的有效块？",
                                  method_id=payload["suggested_method_ids"][0], observation="入口未证明当前分支启用",
                                  countercheck="检查注册和调用方", outcome="unresolved", evidence=[1])
                    if "previous_assessment" not in payload:
                        outer.assertTrue(payload["can_request_reads"])
                        if phase == "scheduling":
                            return json.dumps(dict(status="needs_evidence", reason="缺少实际调度交接", next_reads=[
                                {"repo": "missing", "path": "bad.py"},
                                {"repo": "upstream", "symbol": "Scheduler.schedule", "query": "worker.submit("},
                                {"repo": "target", "query": "return RemoteConnector()"},
                            ]))
                        if phase in ("kv_transfer", "response_cleanup"):
                            result.update(next_read_reason="确认具体启用条件", next_reads=[
                                {"repo": "target", "query": "return RemoteConnector()"},
                            ])
                    else:
                        outer.assertEqual(seen[:6], list(LIFECYCLE_PHASES))
                        outer.assertFalse(payload["can_request_reads"])
                        windows = payload["windows"]
                        outer.assertEqual([row["number"] for row in windows], list(range(1, len(windows) + 1)))
                        if phase == "scheduling":
                            outer.assertEqual(len(payload["read_errors"]), 1)
                            outer.assertIn("worker.submit(request.blocks)", "\n".join(windows[1]["lines"]))
                            outer.assertNotEqual(windows[1]["anchor"]["kind"], "function_entry")
                            result.update(evidence=[2, 3], observation="ready 守卫后交接请求块，remote 配置选择远端实现")
                        else:
                            result.update(evidence=[2], observation="注册选择 RemoteConnector，构造函数不是这条路径的实现")
                    return json.dumps(result)

            with open_repository(root, kind="directory") as target, \
                    open_repository(root / "engine", name="upstream", kind="directory") as upstream:
                plan, reviews, progress, reads, calls = survey_lifecycle(
                    Sources(target, upstream), Replay(), methods, [],
                    {"target": {"label": "plugin", "lifecycle_hints": {}},
                     "upstream": {"label": "engine", "lifecycle_hints": {}}}, max_calls=9,
                )
                self.assertEqual(calls, 9)
                self.assertEqual(seen, [*LIFECYCLE_PHASES, "scheduling", "kv_transfer"])
                self.assertEqual(progress["scheduling"]["followup"]["status"], "assessed")
                self.assertEqual(progress["response_cleanup"]["followup"]["status"], "deferred_budget")
                self.assertEqual({row["repo"] for row in progress["scheduling"]["check"]["evidence"]},
                                 {"target", "upstream"})
                self.assertEqual(reviews["S2"]["evidence"][0]["read_id"], reads[6]["read_id"])
                self.assertIn("远端实现", reviews["S2"]["summary"])
                self.assertEqual(len(plan["stages"]), 6)

    def test_survey_followup_preserves_valid_reviews_but_accepts_explicit_retractions(self):
        methods = json.loads((Path(__file__).resolve().parent.parent / "rsi_analysis" / "resources" / "methods.json").read_text(encoding="utf-8"))
        for mode in ("invalid_citation", "retracted", "duplicate", "read_error", "budget"):
            with self.subTest(mode=mode):
                attempts = []
                class Replay:
                    def respond(self, messages):
                        payload = json.loads(messages[-1]["content"])
                        if "candidate_selection" in payload:
                            return json.dumps({"phase_reads": {}, "priority": []})
                        if "phase_guides" in payload:
                            return json.dumps({"phase_reads": {"kv_transfer": [
                                {"repo": "target", "path": "worker.py", "query": "async def callback():"},
                            ]}})
                        attempts.append(payload)
                        if "previous_assessment" in payload:
                            if mode == "retracted":
                                return json.dumps({"status": "unresolved", "reason": "调用属于另一条路径"})
                            return json.dumps({"status": "mapped", "evidence": [99]})
                        request = {"repo": "target", "path": "worker.py", "center": 1}
                        if mode == "duplicate":
                            request = {"repo": "target", "path": "worker.py", "query": "async def callback():"}
                        if mode == "read_error":
                            request = {"repo": "unknown", "symbol": "missing"}
                        return json.dumps(dict(status="mapped", name="候选", input="请求", output="回调",
                                               condition="待确认", check="由谁调用？", method_id="ownership",
                                               observation="读到实现", countercheck="检查真实调用方", outcome="unresolved",
                                               evidence=[1], next_reads=[request]))
                plan, reviews, progress, reads, calls = survey_lifecycle(
                    self.sources, Replay(), methods, [], {"target": {"label": "fixture", "lifecycle_hints": {}}},
                    max_calls=7 if mode == "budget" else 8,
                )
                row = progress["kv_transfer"]
                expected = dict(invalid_citation="rejected", retracted="assessed", duplicate="no_new_evidence",
                                read_error="no_new_evidence", budget="deferred_budget")
                if mode == "budget":
                    self.assertFalse(attempts[0]["can_request_reads"])
                    # A model ignoring can_request_reads must not trigger an unsolicited follow-up.
                    self.assertEqual(row["followup"]["status"], "deferred_budget")
                else:
                    self.assertEqual(row["followup"]["status"], expected[mode])
                if mode == "retracted":
                    self.assertIsNone(plan)
                    self.assertEqual(reviews, {})
                    self.assertNotIn("check", row)
                else:
                    self.assertEqual(row["status"], "reviewed")
                    self.assertIn("S4", reviews)
                self.assertEqual(len(attempts), 2 if mode in ("invalid_citation", "retracted") else 1)

    def test_survey_followups_leave_four_main_rounds_before_optional_community_work(self):
        outer = self
        for limit in (12, 16):
            with self.subTest(max_turns=limit):
                followed = []
                class Replay:
                    def respond(self, messages):
                        payload = json.loads(messages[-1]["content"])
                        if "phase_guides" in payload:
                            return json.dumps({"phase_reads": {phase: [
                                {"repo": "target", "path": "worker.py", "query": "async def callback():"},
                            ] for phase in LIFECYCLE_PHASES}})
                        if "phase" in payload:
                            request = {"repo": "target", "path": "worker.py", "center": 1}
                            phase = payload["phase"]
                            if "previous_assessment" in payload:
                                followed.append(phase)
                            elif phase == "scheduling":
                                return json.dumps(dict(status="needs_evidence", reason="缺少调用方", next_reads=[request]))
                            return json.dumps(dict(status="mapped", name="候选路径", input="请求", output="回调",
                                                   condition="待确认", check="调用顺序是否有保护？", method_id="ownership",
                                                   observation="读到调用或入口", countercheck="还需查调用条件",
                                                   outcome="unresolved", evidence=[2 if "previous_assessment" in payload else 1],
                                                   next_reads=[] if "previous_assessment" in payload else [request]))
                        outer.assertEqual(payload["rounds_remaining"], 4)
                        return action("submit_report", findings=[], open_questions=[])
                community = Community(enabled=True)
                with patch.object(community, "search", side_effect=AssertionError("No fixed community budget")):
                    report = analyze(self.repo, Replay(), limit, community=community)
                self.assertEqual(followed[0], "scheduling")
                self.assertEqual(len(followed), limit - 11)
                self.assertEqual(report["lifecycle_survey"]["model_calls"], limit - 4)
                self.assertEqual(report["model_rounds"], limit - 3)
                self.assertEqual(report["analysis_stats"]["first_plan_round"], 2)
                self.assertNotIn("community_followup", report)
                self.assertEqual(report["coverage"][1]["status"], "reviewed")

    def test_checkpoints_survive_invalid_final_replacement_and_expire_on_scenario_change(self):
        read = self.repo.read_file("worker.py", center=1)
        citation = {"read_id": read["read_id"], "start": 1, "end": 1}
        stage = dict(id="S1", phase="scheduling", kind="handoff", status="mapped", name="scheduler",
                     input="request", output="event", condition="enabled", checks=["queued?"], evidence=[citation])
        review = dict(stage_id="S1", summary="fixture", evidence=[citation], methods=[
            dict(method_id="ownership", question="held?", observation="found", countercheck="looked", outcome="risk_refuted")])
        bad = dict(review, evidence=[dict(citation, end=80)])
        final = action("submit_report", stage_reviews=[bad], findings=[], open_questions=[])
        for scenario_changed in (False, True):
            with self.subTest(scenario_changed=scenario_changed):
                plan = action("submit_plan", scenario="fixture", stages=[stage], focus=["S1"])
                replies = [plan, action("save_stage_review", **review)]
                if scenario_changed:
                    replies += [action("submit_plan", scenario="new fixture", stages=[stage], focus=["S1"])]
                replies += [final]
                actions = iter([*replies, final])
                class Replay:
                    def respond(self, messages):
                        return next(actions)
                report = analyze(self.repo, Replay(), len(replies), community=Community(enabled=False))
                check = report["coverage"][1]
                self.assertEqual(check["status"], "mapped_only" if scenario_changed else "reviewed")
                self.assertIn("1..21", report["rejected_entries"][0]["reason"])

    def test_json_mode_on_the_wire(self):
        for endpoint, mode, expected in [
            ("https://api.deepseek.com/chat/completions", "auto", True),
            ("http://local.test/v1/chat/completions", "auto", False),
            ("http://local.test/v1/chat/completions", "on", True),
            ("https://api.deepseek.com/chat/completions", "off", False),
        ]:
            with self.subTest(endpoint=endpoint, mode=mode):
                client = ChatModel(endpoint, "fixture", None, json_mode=mode)
                response = io.BytesIO(b'{"choices":[{"message":{"content":"{}"}}]}')
                with patch.object(client.opener, "open", return_value=response) as send:
                    self.assertEqual(client.respond([]), "{}")
                payload = json.loads(send.call_args.args[0].data)
                self.assertEqual(payload.get("response_format"), {"type": "json_object"} if expected else None)

    def test_singleton_submission_and_omitted_empty_report_fields_do_not_waste_rounds(self):
        read = self.repo.read_file("worker.py", center=1)
        citation = {"read_id": read["read_id"], "start": 1, "end": 1}
        stage = dict(id="S1", phase="ingress", kind="entry", status="mapped", name="caller",
                     input="request", output="callback", condition="fixture", checks=["selected?"], evidence=[citation])
        replies = iter([
            json.dumps({"calls": [{"tool": "submit_plan", "args": {"scenario": "fixture", "stages": [stage], "focus": []}}]}),
            json.dumps({"calls": [{"tool": "submit_report", "args": {"stage_reviews": []}}]}),
        ])
        class Replay:
            def respond(self, messages):
                return next(replies)
        report = analyze(self.repo, Replay(), 2, community=Community(enabled=False))
        self.assertEqual(report["model_rounds"], 2)
        self.assertEqual(report["analysis_stats"]["protocol_errors"], 0)
        self.assertEqual(report["defaulted_submission_fields"], ["findings", "open_questions"])
        self.assertEqual(report["findings"], [])

    def test_bad_protocol_has_a_hard_cap(self):
        class Invalid:
            calls = 0

            def respond(self, messages):
                self.calls += 1
                return '{"calls":[{}]}'

        model = Invalid()
        with self.assertRaisesRegex(ValueError, "4 protocol errors"):
            analyze(self.repo, model, 2, community=Community(enabled=False))
        self.assertEqual(model.calls, 4)

    def test_blank_provider_responses_reach_bounded_protocol_recovery(self):
        client = ChatModel("https://api.deepseek.com/chat/completions", "fixture", None)
        responses = [io.BytesIO(json.dumps({"choices": [{"message": {"content": c}}]}).encode())
                     for c in [None, "", "  ", "\n"]]
        with patch.object(client.opener, "open", side_effect=responses) as send:
            with self.assertRaisesRegex(ValueError, "4 protocol errors"):
                analyze(self.repo, client, 2, community=Community(enabled=False))
        self.assertEqual(send.call_count, 4)

    def test_offline_focus_offers_patterns_and_checks_method_attribution(self):
        read = self.repo.read_file("worker.py", center=1)
        evidence = [{"read_id": read["read_id"], "start": 1, "end": 1}]
        stage = dict(id="S4", phase="kv_transfer", kind="handoff", status="mapped", name="load",
                     input="blocks", output="ready", condition="enabled", checks=["Which blocks completed?"], evidence=evidence)
        responses = []
        def script():
            yield action("submit_plan", scenario="fixture", stages=[stage], focus=["S4"])
            guidance = responses[-1]["focus_guidance"]
            self.assertIn("kv_load_partial_failure", [p["id"] for p in guidance["community_patterns"]])
            self.assertEqual(responses[-1]["phase_status"]["decode"], "unresolved")
            check = dict(method_id="producer_consumer", question="ready?", observation="status read",
                         countercheck="checked IDs", outcome="risk_refuted", pattern_ids=["resume_epoch_metadata"])
            review = dict(stage_id="S4", summary="fixture", evidence=evidence, methods=[check])
            yield action("submit_report", stage_reviews=[review], findings=[], open_questions=[])
            self.assertIn("unavailable for kv_transfer/producer_consumer", responses[-1]["tool_error"])
            check["pattern_ids"] = ["kv_load_partial_failure"]
            yield action("submit_report", stage_reviews=[review], findings=[], open_questions=[])
        actions = script()
        class Replay:
            def respond(self, messages):
                responses.append(json.loads(messages[-1]["content"]))
                return next(actions)
        report = analyze(self.repo, Replay(), 3, community=Community(enabled=False))
        self.assertEqual(report["community_lookup"]["requests"], 0)
        self.assertEqual(report["community_lookup"]["fixes_read"], [])
        self.assertEqual([p["id"] for p in report["coverage"][3]["methods"][0]["community_references"]],
                         ["kv_load_partial_failure"])

    def test_partial_plan_preserves_previous_phases(self):
        read = self.repo.read_file("worker.py", center=91)
        evidence = [{"read_id": read["read_id"], "start": 91, "end": 91}]
        stage = dict(id="S1", phase="decode", kind="handoff", status="mapped", name="decoder",
                     input="request", output="token", condition="callback enabled", evidence=evidence, checks=["Who calls it?"])
        plan = lifecycle_plan(self.sources, "example", [stage], ["S1"])
        second = dict(stage, id="S2", phase="response_cleanup", kind="cleanup")
        revised = lifecycle_plan(self.sources, "example", [second], ["S2", "S1"], previous=plan)
        final = report_plan(revised)
        self.assertEqual([s["id"] for s in final["stages"] if s["status"] == "mapped"], ["S1", "S2"])
        self.assertEqual(len(set(s["id"] for s in final["stages"])), 6)
        with self.assertRaisesRegex(ValueError, "unique"):
            lifecycle_plan(self.sources, "example", [dict(second, id="S1")], [], previous=plan)

    def test_unspecified_scenario_checks_joint_source_coverage(self):
        read = self.repo.read_file("worker.py", center=1)
        evidence = [{"read_id": read["read_id"], "start": 1, "end": 1}]
        stage = dict(id="S1", phase="scheduling", kind="handoff", status="mapped", name="scheduler",
                     input="request", output="event", condition="enabled", checks=["queued?"], evidence=evidence)
        review = dict(stage_id="S1", summary="fixture", evidence=evidence, methods=[
            dict(method_id="ownership", question="held?", observation="found", countercheck="looked", outcome="risk_refuted")])
        responses = []
        def script():
            self.assertIsNone(responses[-1]["scenario"])
            self.assertEqual(responses[-1]["scope"], "joint_runtime")
            yield action("submit_plan", scenario="model-generated scope", stages=[stage], focus=["S1"])
            yield action("submit_report", stage_reviews=[review], findings=[], open_questions=[])
            self.assertEqual(responses[-1]["source_gap"], ["upstream"])
            yield action("read_file", repo="upstream", path="server.py", center=1)
            read_id = responses[-1]["results"][0]["result"]["read_id"]
            review["evidence"] = [*evidence, {"read_id": read_id, "start": 1, "end": 1}]
            self.assertNotIn("source_gap", responses[-1])
            self.assertIn("decode", responses[-1]["unmapped_phases"])
            yield action("submit_report", stage_reviews=[review], findings=[], open_questions=[])
        actions = script()
        class Replay:
            def respond(self, messages):
                responses.append(json.loads(messages[-1]["content"]))
                return next(actions)
        with tempfile.TemporaryDirectory() as base:
            (Path(base) / "server.py").write_text("callback()\n")
            with open_repository(base, name="upstream", kind="directory") as upstream:
                report = analyze(self.repo, Replay(), 4, upstream=upstream, community=Community(enabled=False))
        self.assertFalse(report["scenario_supplied"])
        self.assertEqual(report["source_coverage"]["upstream"], {"files_read": 1, "reviewed_phases": ["scheduling"]})
        self.assertEqual(report["review_status"], "partial")

    def test_cli_discovers_vllm_pair_from_a_single_bundle_argument(self):
        with tempfile.TemporaryDirectory() as base:
            root = Path(base)
            for checkout, package in (("engine", "vllm"), ("plugin", "vllm_ascend")):
                package_dir = root / checkout / package
                package_dir.mkdir(parents=True)
                (package_dir / "__init__.py").write_text("def step():\n    pass\n")
            with patch("sys.argv", ["rsi-analysis", base]), patch("rsi_analysis.cli.main.run_analysis") as runner:
                def inspect(args, target, upstream):
                    self.assertIsNone(args.scenario)
                    self.assertIsNone(args.upstream)
                    self.assertEqual(Path(target.source_info["path"]), (root / "plugin").resolve())
                    self.assertEqual(Path(upstream.source_info["path"]), (root / "engine").resolve())
                    result = run_tool({"tool": "find_definitions", "args": {
                        "repo": "both", "symbol": "step", "read_matches": 1,
                    }}, Sources(target, upstream))["result"]
                    self.assertEqual({name: entry["result"]["reads"][0]["read_id"].split(":")[0]
                                      for name, entry in result.items()}, {"target": "target", "upstream": "upstream"})
                    return 0
                runner.side_effect = inspect
                self.assertEqual(main(), 0)
            another = root / "old-engine" / "vllm"
            another.mkdir(parents=True)
            (another / "__init__.py").touch()
            with self.assertRaisesRegex(ValueError, "Multiple vLLM source trees"):
                discover_vllm_sources(root)

    def test_blind_pair_reserves_each_phase_and_reuses_valid_survey_reviews(self):
        with tempfile.TemporaryDirectory() as base:
            root = Path(base)
            files = dict(zip(LIFECYCLE_PHASES, ("http_server.py", "scheduler.py", "prefill.py",
                                               "transfer.py", "decode.py", "cleanup.py")))
            for directory in ("sglang", "companion"):
                (root / directory).mkdir()
                for path in files.values():
                    (root / directory / path).write_text("def handoff(request):\n    return forward(request)\n")
            seen = []

            def navigation(payload):
                available = payload["snapshots"]
                self.assertEqual(available["target"]["label"], "sglang")
                self.assertIn("decode.py", available["target"]["file_sample"])
                return json.dumps({"phase_reads": {
                    phase: [{"repo": "upstream" if "upstream" in available and phase == "ingress" else "target",
                             "path": path, "symbol": "handoff", "query": "return forward(request)"}]
                    for phase, path in files.items()
                }})

            class Replay:
                def respond(self, messages):
                    payload = json.loads(messages[-1]["content"])
                    if "phase_guides" in payload:
                        return navigation(payload)
                    if "phase" in payload:
                        seen.append(payload["phase"])
                        self_outer.assertEqual(payload["windows"][0]["path"], files[payload["phase"]])
                        self_outer.assertEqual(payload["windows"][0]["anchor"]["kind"], "statement")
                        if payload["phase"] == "kv_transfer":
                            return '{"status":"mapped","evidence":[99]}'
                        return json.dumps(dict(status="mapped", name="handoff", input="request", output="event",
                                               condition="fixture", check="preserved?", outcome="unresolved",
                                               method_id=payload["suggested_method_ids"][0], observation="read source",
                                               countercheck="inspect caller", evidence=[1]))
                    self_outer.assertIsNone(payload["scenario"])
                    self_outer.assertEqual(payload["rounds_remaining"], 5)
                    return action("submit_report", findings=[], open_questions=[])
            self_outer = self
            with open_repository(root / "sglang", kind="directory") as target:
                single = analyze(target, Replay(), 12, community=Community(enabled=False))
                self.assertEqual(seen, list(LIFECYCLE_PHASES))
                self.assertEqual(single["lifecycle_survey"]["model_calls"], 7)
                self.assertEqual(single["source_coverage"]["target"]["reviewed_phases"],
                                 [phase for phase in LIFECYCLE_PHASES if phase != "kv_transfer"])
                seen.clear()
                with open_repository(root / "companion", name="upstream", kind="directory") as upstream:
                    report = analyze(target, Replay(), 12, upstream=upstream, community=Community(enabled=False))
                    survey_order = seen.copy()
                    community_review = {}

                    def recheck(model, community, phases, run_tool, cite, *, snapshots):
                        evidence = []
                        for snapshot in (target, upstream):
                            path = next(path for path in snapshot.files if not path.endswith("__init__.py"))
                            read = snapshot.read_file(path, 1, 1)
                            evidence.append(cite({key: read[key] for key in ("read_id", "start", "end")}))
                        community_review.update(status="verified", verification={"outcome": "unresolved", "evidence": evidence})
                        return community_review, [], 1

                    class MissingEnvelope(Replay):
                        def respond(self, messages):
                            payload = json.loads(messages[-1]["content"])
                            if "phase" in payload or "phase_guides" in payload:
                                return super().respond(messages)
                            return json.dumps({"findings": [], "stage_reviews": [], "open_questions": []})

                    with patch("rsi_analysis.cli.main.investigate_community", side_effect=recheck):
                        recovered = analyze(target, MissingEnvelope(), 16, upstream=upstream, community=Community(enabled=True))
        self.assertEqual(survey_order, list(LIFECYCLE_PHASES))
        self.assertEqual(report["lifecycle_survey"]["model_calls"], 7)
        self.assertEqual(report["model_rounds"], 8)
        self.assertEqual(report["lifecycle_survey"]["phases"]["kv_transfer"]["status"], "rejected")
        initial_decode = report["lifecycle_survey"]["phases"]["decode"]
        self.assertEqual(initial_decode["path"]["phase"], "decode")
        self.assertTrue(initial_decode["check"]["evidence"])
        self.assertEqual(initial_decode["check"]["methods"][0]["outcome"], "unresolved")
        self.assertEqual(sum(row["status"] == "reviewed" for row in report["coverage"]), 5)
        self.assertEqual(report["review_status"], "partial")
        self.assertEqual(recovered["coverage"], report["coverage"])
        self.assertEqual(recovered["lifecycle_survey"], report["lifecycle_survey"])
        self.assertEqual(recovered["community_followup"], {**community_review, "model_calls": 1})
        self.assertEqual({item["repo"] for item in community_review["verification"]["evidence"]}, {"target", "upstream"})
        self.assertEqual(recovered["review_status"], "partial")
        self.assertEqual(recovered["findings"], [])
        self.assertEqual(recovered["final_submission"]["status"], "recovered")
        self.assertIn("Each action needs a tool name", recovered["final_submission"]["error"])

    def test_last_report_has_one_correction_using_existing_reads(self):
        read = self.repo.read_file("worker.py", center=1)
        evidence = [{"read_id": read["read_id"], "start": 1, "end": 1}]
        stage = dict(id="S1", phase="decode", kind="handoff", status="mapped", name="worker",
                     input="request", output="event", condition="enabled", checks=["callback?"], evidence=evidence)
        plan = action("submit_plan", scenario="fixture", stages=[stage], focus=["S1"])
        invalid = action("submit_report", stage_reviews=[], findings=[], open_questions=[None])
        review = dict(stage_id="S1", summary="Long source chain",
                      evidence=[dict(evidence[0], start=line, end=line) for line in range(1, 7)],
                      methods=[dict(method_id="ownership", question="held?", observation="found",
                                    countercheck="looked", outcome="risk_supported")])
        finding = dict(stage_id="S1", method_ids=["ownership"], title="candidate", resource="fixture",
                       invariant="held", configuration="enabled", impact="stale",
                       trigger=dict(entrypoint="worker", evidence=evidence[0]),
                       events=[dict(actor="worker", action=name, evidence=ref)
                               for name, ref in zip(("start", "complete"), review["evidence"])],
                       guard_checks=[dict(observation="checked wait", evidence=evidence[0])],
                       repair=dict(site=evidence[0], anchor="callback()", change="wait",
                                   rationale="preserve ownership", preserve="continue on completion"),
                       validation=dict(scenario="late callback", observation="completion", expected="wait"))
        for final in (action("submit_report", stage_reviews=[review], findings=[finding],
                             open_questions=["unknown caller"], stage_reviews_note="extra"),
                      action("read_file", path="worker.py", center=1)):
            with self.subTest(final=final):
                replies = iter([plan, invalid, final])
                feedback = []
                class Replay:
                    def respond(self, messages):
                        feedback.append(json.loads(messages[-1]["content"]))
                        return next(replies)
                report = analyze(self.repo, Replay(), 2, community=Community(enabled=False))
                self.assertTrue(report["analysis_stats"]["extra_report_call"])
                self.assertEqual(report["model_rounds"], 3)
                if "submit_report" in final:
                    self.assertNotIn("final_submission", report)
                    self.assertEqual(report["ignored_submission_fields"], ["stage_reviews_note"])
                    self.assertEqual(len(report["coverage"][4]["evidence"]), 6)
                    self.assertEqual(report["findings"], [])
                    self.assertIn("call_chain", report["rejected_entries"][0]["reason"])
                else:
                    self.assertEqual(report["final_submission"]["status"], "recovered")
                    self.assertIn("must be submit_report", report["final_submission"]["error"])
                self.assertIn("tool_error", feedback[-1])
                self.assertIn(read["read_id"], feedback[-1]["read_ranges"])

    def test_last_submission_isolates_invalid_citations_and_dependent_findings(self):
        read = self.repo.read_file("worker.py", center=1)
        citation = {"read_id": read["read_id"], "start": 1, "end": 1}
        stage = dict(id="S1", phase="scheduling", kind="handoff", status="mapped", name="scheduler",
                     input="request", output="event", condition="enabled", checks=["queued?"], evidence=[citation])
        plan = report_plan(lifecycle_plan(self.sources, "fixture", [stage, dict(stage, id="S2", phase="decode")], ["S1"]))
        review = dict(stage_id="S1", summary="fixture", evidence=[citation], methods=[
            dict(method_id="ownership", question="held?", observation="found", countercheck="looked", outcome="risk_refuted")])
        bad = dict(review, stage_id="S2", evidence=[dict(citation, end=80)])
        finding = dict(stage_id="S2", title="suspect", resource="r", invariant="held", configuration="enabled", impact="stale")
        result = finish_last_submission(self.sources, plan, [], [{"id":"ownership"}], [bad, review], [finding], ["pending"])
        self.assertEqual(result["review_status"], "partial")
        self.assertEqual(result["findings"], [])
        self.assertEqual([r["stage_id"] for r in result["coverage"] if r["status"]=="reviewed"], ["S1"])
        self.assertEqual([r["field"] for r in result["rejected_entries"]], ["stage_reviews","findings"])
        self.assertIn("1..21", result["rejected_entries"][0]["reason"])
        result = finish_last_submission(self.sources, plan, [], [{"id":"ownership"}], [review], None, ["pending"])
        self.assertEqual([r["stage_id"] for r in result["coverage"] if r["status"] == "reviewed"], ["S1"])
        self.assertEqual(result["rejected_entries"][0]["field"], "findings")
        self.assertEqual(result["open_questions"], ["pending"])

    def test_structured_open_questions_keep_the_model_text_next_read_and_source(self):
        read = self.repo.read_file("worker.py", center=1)
        citation = {"read_id": read["read_id"], "start": 1, "end": 1}
        stage = dict(id="S1", phase="ingress", kind="entry", status="mapped", name="caller",
                     input="request", output="callback", condition="fixture", checks=["selected?"], evidence=[citation])
        plan = report_plan(lifecycle_plan(self.sources, "fixture", [stage], []))
        result = finish_last_submission(self.sources, plan, [], [], [], [], [
            {"question": "谁选择回调？", "detail": "仅看到调用，缺注册条件", "next_read": "查注册函数",
             "evidence": [citation]}, "还缺消费者实现",
        ])
        self.assertEqual(result["open_questions"], ["谁选择回调？", "还缺消费者实现"])
        self.assertEqual(result["open_question_details"][0]["next_read"], "查注册函数")
        self.assertEqual(result["open_question_details"][0]["evidence"][0]["code"], "callback()")
        self.assertNotIn("rejected_entries", result)

    def test_focus_survives_protocol_retry_and_drives_one_decisive_read(self):
        responses = []
        def replay():
            yield "bad JSON"
            yield action("read_file", path="worker.py", center=1)
            read = responses[-1]["results"][0]["result"]
            citation = {"read_id": read["read_id"], "start": 1, "end": 1}
            stage = dict(id="S2", phase="scheduling", kind="handoff", status="mapped", name="callback",
                         input="request", output="notification", condition="pending", checks=["Who handles completion?"], evidence=[citation])
            yield action("submit_plan", scenario="offline fixture", stages=[stage], focus=["S2"])
            review = dict(stage_id="S2", summary="Call site inspected", evidence=[citation], methods=[
                dict(method_id="event_ordering", question="Who handles completion?", observation="Call site found",
                     countercheck="Look for completion handler", outcome="unresolved", next_read="callback declaration in worker.py")])
            yield action("submit_report", stage_reviews=[review], findings=[], open_questions=["Which handler runs?"])
            self.assertEqual(responses[-1]["follow_up"], "callback declaration in worker.py")
            yield action("find_definitions", symbol="callback")
            line = responses[-1]["results"][0]["result"]["matches"][0]["line"]
            yield action("read_file", path="worker.py", center=line)
            result = responses[-1]["results"][0]["result"]
            review["evidence"].append({"read_id": result["read_id"], "start": line, "end": line+1})
            review["methods"][0]["next_read"] = "Deployment registration is outside the snapshot"
            yield action("submit_report", stage_reviews=[review], findings=[], open_questions=["Which registration is active?"])

        actions = replay()
        class Script:
            def respond(self, messages):
                responses.append(json.loads(messages[-1]["content"]))
                return next(actions)

        report = analyze(self.repo, Script(), 6, community=Community(enabled=False))
        self.assertEqual((report["model_rounds"], report["analysis_stats"]["analysis_rounds"]), (7, 6))
        self.assertEqual(report["analysis_stats"]["first_plan_round"], 2)
        self.assertEqual(report["analysis_stats"]["protocol_errors"], 1)
        self.assertTrue(report["analysis_stats"]["followup_requested"])
        self.assertEqual(report["review_status"], "partial")
        self.assertEqual(len(report["coverage"]), 6)
        self.assertEqual(report["findings"], [])
