"""Generic source fixtures exercise model choices, correction and call-chain evidence."""

import sys
from pathlib import Path
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import tempfile
import unittest
from pathlib import Path

from rsi_analysis.core.lifecycle import call_chain
from rsi_analysis.core.lifecycle_survey import source_windows, survey_lifecycle
from rsi_analysis.inputs.repository import Sources, open_repository


class SurveyDecisionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        (root / "gateway.py").write_text(
            "def submit(req, config):\n"
            "    if config.backend == 'remote':\n"
            "        req.blocks = allocate(req.key)\n"
            "        packet = Packet(req.key, req.blocks)\n"
            "        return remote.consume(packet)\n"
            "    return local.consume(req)\n"
        )
        (root / "remote.py").write_text(
            "class Remote:\n"
            "    def consume(self, packet):\n"
            "        if packet.generation != self.generation:\n"
            "            return reject(packet.key)\n"
            "        return launch(packet.blocks)\n"
        )
        (root / "other.py").write_text(
            "class Other:\n"
            "    def consume(self, packet):\n"
            "        return launch(packet.other_blocks)\n"
        )
        opened = open_repository(root, kind="directory")
        self.repo = opened.__enter__()
        self.addCleanup(opened.__exit__, None, None, None)
        self.sources = Sources(self.repo)
        self.methods = json.loads((Path(__file__).resolve().parent.parent / "rsi_analysis" / "resources" / "methods.json").read_text(encoding="utf-8"))
        self.snapshots = {"target": {"label": "generic-engine", "lifecycle_hints": {}}}

    def mapped(self, *, evidence=None):
        return dict(status="mapped", name="远端请求块交接", input="req.key/blocks", output="packet -> remote",
                    condition="config.backend=remote", check="旧代次的数据是否会被消费？", method_id="producer_consumer",
                    observation="同一请求的块进入 packet，远端核对代次后使用", countercheck="核对实际消费者和代次守卫",
                    outcome="unresolved", evidence=evidence or [1])

    def chain(self, *, windows=False):
        anchors = {
            "activation": (1, "if config.backend == 'remote':"),
            "producer": (1, "req.blocks = allocate(req.key)"),
            "handoff": (1, "return remote.consume(packet)"),
            "consumer": (2, "return launch(packet.blocks)"),
            "guard": (2, "if packet.generation != self.generation:"),
        }
        result = {"resource": "req.key / packet.key and blocks", "configuration": "remote backend", "edges": {}}
        for name, (number, anchor) in anchors.items():
            edge = {"anchor": anchor, "identity": "req.key -> packet.key; req.blocks -> packet.blocks",
                    "observation": f"{name} on the selected remote route"}
            if windows:
                edge["window"] = number
            else:
                read = self.repo.read_file("gateway.py" if number == 1 else "remote.py", 1, 28)
                edge["evidence"] = {key: read[key] for key in ("read_id", "start", "end")}
            result["edges"][name] = edge
        return result

    def test_ambiguous_reads_are_navigation_until_model_selects_an_observed_candidate(self):
        catalog = {}
        windows, errors = source_windows(self.sources, [{"repo": "target", "query": "return launch("}], catalog)
        self.assertFalse(windows)
        self.assertEqual(len(self.repo.reads), 0)
        candidates = errors[0]["candidates"]
        self.assertEqual({c["path"] for c in candidates}, {"remote.py", "other.py"})
        chosen = next(c["candidate_id"] for c in candidates if c["path"] == "remote.py")
        windows, errors = source_windows(self.sources, [{"candidate_id": "forged"}, {"candidate_id": chosen}], catalog)
        self.assertEqual(len(errors), 1)
        self.assertEqual(windows[0]["path"], "remote.py")
        self.assertIn("return launch(packet.blocks)", "\n".join(windows[0]["lines"]))
        self.assertEqual(len(self.repo.reads), 1)

    def test_model_resolves_ambiguity_then_closes_one_compatible_route(self):
        owner = self
        selections = []
        class Replay:
            def respond(self, messages):
                payload = json.loads(messages[-1]["content"])
                if "phase_guides" in payload:
                    return json.dumps({"phase_reads": {"kv_transfer": [{"repo": "target", "path": "gateway.py"}]}})
                if "candidate_selection" in payload:
                    owner.assertEqual(len(owner.repo.reads), 1)
                    issues = payload["candidate_selection"]["kv_transfer"]["read_errors"]
                    candidates = [c for e in issues for c in e.get("candidates", [])]
                    chosen = next(c for c in candidates if c["path"] == "remote.py")
                    selections.append(chosen)
                    return json.dumps({"phase_reads": {"kv_transfer": [{"candidate_id": chosen["candidate_id"]}]},
                                       "priority": ["kv_transfer"], "reasons": {"kv_transfer": "沿 gateway 的 remote 调用核对消费者"}})
                if "previous_assessment" not in payload:
                    return json.dumps(dict(status="needs_evidence", reason="缺少 remote 消费者",
                                           next_reads=[{"repo": "target", "query": "return launch("}]))
                owner.assertEqual([w["path"] for w in payload["windows"]], ["gateway.py", "remote.py"])
                answer = owner.mapped(evidence=[1, 2])
                answer.update(outcome="risk_supported", call_chain=owner.chain(windows=True))
                return json.dumps(answer)
        plan, reviews, progress, reads, calls = survey_lifecycle(
            self.sources, Replay(), self.methods, [], self.snapshots, max_calls=9)
        self.assertEqual(calls, 4)
        self.assertEqual(len(selections), 1)
        self.assertEqual(progress["kv_transfer"]["call_chain"]["status"], "closed")
        self.assertEqual(progress["kv_transfer"]["followup"]["selected_reads"][0]["candidate_id"], selections[0]["candidate_id"])
        self.assertEqual(reviews["S4"]["methods"][0]["outcome"], "risk_supported")
        self.assertEqual(len(reads), 2)
        self.assertEqual(plan["stages"][0]["phase"], "kv_transfer")

    def test_ambiguous_initial_read_can_be_selected_without_an_initial_window(self):
        owner = self
        class Replay:
            def respond(self, messages):
                payload = json.loads(messages[-1]["content"])
                if "phase_guides" in payload:
                    return json.dumps({"phase_reads": {"decode": [{"repo": "target", "symbol": "consume"}]}})
                if "candidate_selection" in payload:
                    candidates = payload["candidate_selection"]["decode"]["read_errors"][0]["candidates"]
                    chosen = next(c for c in candidates if c["path"] == "remote.py")
                    return json.dumps({"phase_reads": {"decode": [{"candidate_id": chosen["candidate_id"]}]},
                                       "priority": ["decode"]})
                owner.assertIn("previous_assessment", payload)
                owner.assertEqual(payload["windows"][0]["path"], "remote.py")
                return json.dumps(owner.mapped())
        plan, reviews, progress, reads, calls = survey_lifecycle(
            self.sources, Replay(), self.methods, [], self.snapshots, max_calls=9)
        self.assertEqual(calls, 3)
        self.assertEqual(progress["decode"]["followup"]["status"], "assessed")
        self.assertEqual(reviews["S5"]["evidence"][0]["read_id"], reads[0]["read_id"])

    def test_bad_followup_is_corrected_with_same_windows_and_missing_reason_is_normalized(self):
        owner = self
        corrections = []
        class Replay:
            def respond(self, messages):
                payload = json.loads(messages[-1]["content"])
                if "phase_guides" in payload:
                    return json.dumps({"phase_reads": {"prefill": [{"repo": "target", "path": "gateway.py"}]}})
                if "previous_assessment" not in payload:
                    answer = owner.mapped()
                    answer["next_reads"] = [{"repo": "target", "path": "remote.py"}]
                    return json.dumps(answer)
                if "correction" not in payload:
                    return json.dumps({"status": "mapped", "evidence": [99]})
                corrections.append(payload)
                return json.dumps({"status": "unresolved", "countercheck": "发现原入口与消费者不属于同一路径"})
        plan, reviews, progress, reads, calls = survey_lifecycle(
            self.sources, Replay(), self.methods, [], self.snapshots, max_calls=10)
        self.assertEqual(calls, 4)
        self.assertIsNone(plan)
        self.assertFalse(reviews)
        self.assertEqual(len(reads), 2)
        self.assertEqual(len(corrections[0]["windows"]), 2)
        self.assertIn("numbered source window", corrections[0]["correction"]["error"])
        row = progress["prefill"]
        self.assertEqual(row["normalizations"], ["reason <- countercheck"])
        self.assertEqual(row["followup"]["correction_attempts"], 1)
        self.assertEqual(row["followup"]["status"], "assessed")

    def test_candidate_selection_reply_can_be_corrected_without_changing_the_source(self):
        owner = self
        attempts = []
        class Replay:
            def respond(self, messages):
                payload = json.loads(messages[-1]["content"])
                if "phase_guides" in payload:
                    return json.dumps({"phase_reads": {"decode": [{"repo": "target", "query": "return launch("}]}})
                if "candidate_selection" in payload:
                    attempts.append(payload)
                    if len(attempts) == 1:
                        return json.dumps({"phase_reads": {"unknown_phase": []}})
                    owner.assertIn("correction", payload)
                    candidates = payload["candidate_selection"]["decode"]["read_errors"][0]["candidates"]
                    chosen = next(c for c in candidates if c["path"] == "remote.py")
                    return json.dumps({"phase_reads": {"decode": [{"candidate_id": chosen["candidate_id"]}]}})
                return json.dumps(owner.mapped())
        _, _, progress, _, calls = survey_lifecycle(
            self.sources, Replay(), self.methods, [], self.snapshots, max_calls=10)
        self.assertEqual(calls, 4)
        self.assertEqual(progress["decode"]["followup"]["status"], "assessed")
        self.assertEqual(len(attempts), 2)

    def test_call_chain_requires_actual_anchors_and_keeps_missing_consumer_open(self):
        complete = self.chain()
        self.assertEqual(call_chain(self.sources, complete, require_closed=True)["status"], "closed")
        complete["edges"]["consumer"] = {"gap": "只见到调用，消费者主体未读取"}
        self.assertEqual(call_chain(self.sources, complete)["missing"], ["consumer"])
        with self.assertRaisesRegex(ValueError, "open at consumer"):
            call_chain(self.sources, complete, require_closed=True)
        complete = self.chain()
        complete["edges"]["guard"]["anchor"] = "if packet.valid:"
        with self.assertRaisesRegex(ValueError, "whole line"):
            call_chain(self.sources, complete)
        complete["edges"]["guard"]["anchor"] = "def consume(self, packet):"
        with self.assertRaisesRegex(ValueError, "declaration"):
            call_chain(self.sources, complete)

    def test_open_survey_chain_does_not_support_a_finding(self):
        owner = self
        class Replay:
            def respond(self, messages):
                payload = json.loads(messages[-1]["content"])
                if "phase_guides" in payload:
                    return json.dumps({"phase_reads": {"decode": [
                        {"repo": "target", "path": "gateway.py"}, {"repo": "target", "path": "remote.py"}]}})
                answer = owner.mapped(evidence=[1, 2])
                chain = owner.chain(windows=True)
                chain["edges"]["consumer"] = {"gap": "未确认最终消费者调用"}
                answer.update(outcome="risk_supported", call_chain=chain)
                return json.dumps(answer)
        _, reviews, progress, _, calls = survey_lifecycle(
            self.sources, Replay(), self.methods, [], self.snapshots, max_calls=7)
        self.assertEqual(calls, 2)
        self.assertEqual(reviews["S5"]["methods"][0]["outcome"], "unresolved")
        self.assertEqual(progress["decode"]["call_chain"]["missing"], ["consumer"])

    def test_displayed_line_prefix_is_removed_only_when_the_exact_observed_line_matches(self):
        chain = self.chain()
        chain["edges"]["guard"]["anchor"] = "3 | if packet.generation != self.generation:"
        checked = call_chain(self.sources, chain, require_closed=True)
        self.assertEqual(checked["edges"]["guard"]["anchor"], "if packet.generation != self.generation:")
        chain["edges"]["guard"]["anchor"] = "4 | if packet.generation != self.generation:"
        with self.assertRaisesRegex(ValueError, "whole line"):
            call_chain(self.sources, chain)

    def test_invalid_chain_edge_after_correction_keeps_other_evidence_as_unresolved(self):
        owner = self
        class Replay:
            def respond(self, messages):
                payload = json.loads(messages[-1]["content"])
                if "phase_guides" in payload:
                    return json.dumps({"phase_reads": {"kv_transfer": [{"repo": "target", "path": "gateway.py"}]}})
                answer = owner.mapped()
                if "previous_assessment" not in payload:
                    answer["next_reads"] = [{"repo": "target", "path": "remote.py"}]
                else:
                    chain = owner.chain(windows=True)
                    chain["edges"]["guard"]["anchor"] = "if packet.always_safe:"
                    answer.update(call_chain=chain, evidence=[1, 2], outcome="risk_supported")
                return json.dumps(answer)
        _, reviews, progress, _, calls = survey_lifecycle(
            self.sources, Replay(), self.methods, [], self.snapshots, max_calls=9)
        self.assertEqual(calls, 4)
        row = progress["kv_transfer"]
        self.assertEqual(row["followup"]["status"], "assessed_partial")
        self.assertEqual(row["call_chain"]["missing"], ["guard"])
        self.assertEqual(row["rejected_chain_edges"][0]["edge"], "guard")
        self.assertEqual(reviews["S4"]["methods"][0]["outcome"], "unresolved")
        self.assertIn("packet.blocks", row["call_chain"]["edges"]["consumer"]["anchor"])


if __name__ == "__main__":
    unittest.main()
