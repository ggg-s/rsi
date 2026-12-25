"""Verify model selection without contacting a model provider."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, call, patch

from rsi_orchestrator.evolution import code_policy, inner_loop, outer_loop, proposals, self_iterate


class StrategyModelTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.work = self.root / "run"
        self.model = Mock()
        self.model.respond.return_value = '{"strategy":"NO_OP"}'
        factory = patch.object(proposals, "_build_evolution_model", return_value=self.model)
        self.factory = factory.start()
        self.addCleanup(factory.stop)

    def test_model_fallback_and_explicit_decider(self):
        default = dict(provider="chat", model_name="base", reasoning_effort="low", repo_root=self.root)
        for options, expected in [
            ({}, call("chat", "base", reasoning_effort="low")),
            ({"strategy_model": "advisor"}, call("chat", "advisor", reasoning_effort="low")),
            ({"strategy_reasoning_effort": "high"}, call("chat", "base", reasoning_effort="high")),
            ({"strategy_provider": "codex"}, call("codex", None, reasoning_effort=None)),
        ]:
            with self.subTest(options=options):
                proposals.decide_evolution_strategy(**default, **options)
                self.factory.assert_called_once_with(*expected.args, **expected.kwargs)
                self.factory.reset_mock()
        proposals.decide_evolution_strategy(**default, strategy_model="advisor",
                                            decider=lambda ctx: {"strategy": "NO_OP"})
        self.factory.assert_not_called()

    def test_inner_loop_cli_uses_advisor_only_for_decision(self):
        repro = dict(manifest="manifest", verified_report="report", confirmed_ids=["F1"],
                     refuted_ids=[], unreachable_ids=[], inconclusive_ids=[])
        with patch.object(inner_loop, "_default_run_analysis", return_value=self.root / "report") as analyze, \
             patch.object(inner_loop, "verify_report", return_value=repro) as verify, \
             patch.object(inner_loop, "score_run", return_value={}), \
             patch.object(inner_loop, "build_reflection_packet", return_value={}), patch("builtins.print"):
            inner_loop.main([str(self.root), "--work-dir", str(self.work), "--stage-only",
                             "--methods-store", str(self.root / "live.json"),
                             "--provider", "chat", "--model", "worker", "--reasoning-effort", "low",
                             "--strategy-provider", "codex", "--strategy-model", "advisor",
                             "--strategy-reasoning-effort", "high"])
        self.factory.assert_called_once_with("codex", "advisor", reasoning_effort="high")
        for fn in (analyze, verify):
            self.assertEqual(fn.call_args.kwargs["provider"], "chat")
            self.assertEqual(fn.call_args.kwargs["model_name"], "worker")
            self.assertEqual(fn.call_args.kwargs["reasoning_effort"], "low")
        summary = json.loads((self.work / "inner_loop_summary.json").read_text())
        self.assertEqual(summary["rounds"][0]["strategy_decision"]["strategy_config"]["model"], "advisor")

    def test_outer_loop_passes_advice_to_worker_and_reuses_analysis_model(self):
        prompt = code_policy.PROMPTS
        (self.root / prompt).parent.mkdir(parents=True)
        (self.root / prompt).write_text("RULE = 'before'\n")
        suite = self.root / "suite.json"
        suite.write_text(json.dumps({"regression_pool": [{"id": "C", "head_sha": "a"*40}]}))
        self.model.respond.side_effect = [
            json.dumps(dict(strategy="CODE_EVOLVE", target_files=[prompt], focus_guidance="Check both paths")),
            json.dumps(dict(edits=[dict(path=prompt, target="before", replacement="after")])),
        ]
        def result(hit):
            row = dict(case_id="C", hit=hit, expected_decision="REQUEST_CHANGES",
                       actual_decision="REQUEST_CHANGES" if hit else "APPROVE",
                       investigation_status="converged", outcome="HIT" if hit else "MISS")
            return dict(scorecard=dict(cases=[row], total_cases=1, recall=float(hit)), diagnosis={},
                        progress=dict(failed=0, skipped_cached=0, completed=1))
        with patch.object(outer_loop, "run_suite_batch", side_effect=[result(False), result(True)]) as evaluate, \
             patch("builtins.print"):
            outer_loop.main(["--suite", str(suite), "--work-dir", str(self.work), "--repo-root", str(self.root),
                             "--methods-store", str(self.root / "live.json"), "--no-working-store", "--skip-tests",
                             "--log", str(self.root / "history"), "--max-generations", "1",
                             "--provider", "chat", "--model", "worker", "--reasoning-effort", "low",
                             "--strategy-provider", "codex", "--strategy-model", "advisor",
                             "--strategy-reasoning-effort", "high"])
        self.assertEqual(self.factory.call_args_list, [call("codex", "advisor", reasoning_effort="high"),
                                                       call("chat", "worker", reasoning_effort="low")])
        self.assertEqual(evaluate.call_count, 2)
        for ev in evaluate.call_args_list:
            self.assertEqual((ev.kwargs["provider"], ev.kwargs["model"], ev.kwargs["reasoning_effort"]),
                             ("chat", "worker", "low"))
        decision, execution = [json.loads(c.args[0][1]["content"]) for c in self.model.respond.call_args_list]
        self.assertEqual(decision["execution_model"]["model"], "worker")
        self.assertIn({"meta_decision_guidance": "Check both paths"}, execution["failure_cases"])

    def test_autonomous_cli_uses_strategy_model(self):
        with patch("builtins.print"):
            self_iterate.main(["autonomous", "--work-dir", str(self.work), "--repo-root", str(self.root),
                               "--methods-store", str(self.root / "live.json"), "--provider", "chat",
                               "--model", "worker", "--strategy-model", "advisor"])
        self.factory.assert_called_once_with("chat", "advisor", reasoning_effort=None)
