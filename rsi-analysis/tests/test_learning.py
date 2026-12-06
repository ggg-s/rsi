"""Regression checks for source-backed, concurrent methodology learning."""

import sys
from pathlib import Path
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

from rsi_analysis.evolution.community import Community, VLLM_REPOSITORIES
from rsi_analysis.evolution.community_followup import investigate_community
from rsi_analysis.core.lifecycle import LIFECYCLE_PHASES
from rsi_analysis.cli.main import analyze, run_tool
from rsi_analysis.evolution.method_library import MethodLibrary
from rsi_analysis.inputs.repository import Sources, open_repository


PATCH = "@@ -1,2 +1,2 @@\n-release(block)\n+defer_release(block, done)"
REPOSITORY = "vllm-project/vllm"


def github_response(request, timeout):
    location = urlparse(request.full_url)
    if location.path == "/search/issues":
        query = parse_qs(location.query)["q"][0]
        repo = next((repo for repo in VLLM_REPOSITORIES if f"repo:{repo}" in query.split()), None)
        if "is:merged" not in query or not repo:
            raise AssertionError("Search omitted its repository or merge scope")
        body = {"total_count": 1, "items": [{
            "number": 123, "title": "Retain pending writes", "body": "Fix async release",
            "repository_url": "https://api.github.com/repos/" + repo,
            "html_url": "https://github.com/" + repo + "/pull/123",
        }]}
    elif location.path.endswith("/files"):
        body = [{"filename": "cache.py", "status": "modified", "patch": PATCH}]
    else:
        body = {
            "title": "Retain pending writes", "body": "Defer release while a write is pending",
            "merged_at": "2026-01-01T00:00:00Z", "merge_commit_sha": "a" * 40,
            "base": {"sha": "b" * 40}, "head": {"sha": "c" * 40}, "changed_files": 1,
        }
    return io.BytesIO(json.dumps(body).encode())


def refinement(identifier="retain_pending_write"):
    return {
        "id": identifier, "phases": ["kv_transfer", "response_cleanup"],
        "when": "后台写入和回收会交叠",
        "steps": ["追写入的完成通知", "检查完成前能否进入可分配列表"],
        "countercheck": "延迟回收或引用计数可阻断提前复用",
        "example": "旧写入完成前，新的请求不能取得同一块存储",
    }


class LearningTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="rsi-learning-test-")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name).resolve()
        self.library = MethodLibrary(Path(__file__).resolve().parent.parent / "rsi_analysis" / "resources" / "methods.json", self.root / "learned.json")
        self.community = Community([REPOSITORY], budget=20)
        self.transport = patch.object(self.community.opener, "open", side_effect=github_response)
        self.transport.start()
        self.addCleanup(self.transport.stop)
        self.evidence = [{"fix_id": REPOSITORY + "#123", "path": "cache.py", "quote": PATCH}]

    def method(self, identifier="ownership"):
        return next(method for method in self.library.methods() if method["id"] == identifier)

    def test_merged_patch_required_and_only_method_is_persisted(self):
        arguments = dict(
            method_id="ownership", expected_revision=self.method()["revision"],
            refinement=refinement(), evidence=self.evidence,
        )
        with self.assertRaisesRegex(ValueError, "patch returned"):
            self.library.update(self.community, **arguments)
        self.assertFalse(self.library.store.exists())
        result = self.community.search("kv_transfer", "async release", REPOSITORY)
        self.assertEqual(result["fixes"][0]["number"], 123)
        self.community.read_fix(REPOSITORY, 123, ["cache.py"])
        with self.assertRaisesRegex(ValueError, "patch returned"):
            self.community.cite({"fix_id": REPOSITORY + "#123", "path": "cache.py", "quote": "+defer"})
        saved = self.library.update(self.community, **arguments)
        self.assertTrue(saved["changed"])
        self.assertFalse(self.library.update(self.community, **arguments)["changed"])
        text = self.library.store.read_text()
        self.assertNotIn(PATCH, text)
        self.assertNotIn("Fix async release", text)
        self.assertIn("source_reviewed", text)
        self.assertEqual(self.library.load()[0]["sources"][0]["merge_commit"], "a" * 40)
        self.assertEqual(list(self.root.glob("*.json")), [self.library.store])
        self.assertTrue(self.library.get("kv_transfer")["methods"][1]["refinements"])
        self.assertFalse(self.library.get("prefill")["methods"][1]["refinements"])

    def test_concurrent_updates_preserve_both_methods_and_stale_writes_fail(self):
        self.community.read_fix(REPOSITORY, 123)
        revisions = {name: self.method(name)["revision"] for name in ("ownership", "event_ordering")}

        def update(name):
            return self.library.update(
                self.community, name, revisions[name], refinement(name + "_pending_write"), self.evidence,
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(update, revisions))
        self.assertTrue(all(result["saved"] for result in results))
        self.assertEqual(len(self.library.load()), 2)
        with self.assertRaisesRegex(ValueError, "changed since"):
            self.library.update(self.community, "ownership", revisions["ownership"], refinement("another_mechanism"), self.evidence)
        changed = refinement("ownership_pending_write")
        changed["countercheck"] = "检查实际的回收事件和引用计数"
        self.library.update(self.community, "ownership", self.method()["revision"], changed, self.evidence)
        self.assertEqual(len(self.library.load()), 2)

    def test_budget_offline_and_unmerged_fix(self):
        self.community.budget = 1
        self.community.search("kv_transfer", "release")
        with self.assertRaisesRegex(ValueError, "budget exhausted"):
            self.community.read_fix(REPOSITORY, 123)
        self.community.enabled = False
        with self.assertRaisesRegex(ValueError, "disabled"):
            self.community.search("kv_transfer", "release")
        self.community.enabled = True
        self.community.budget = 20
        with patch.object(self.community, "get", return_value={"merged_at": None}):
            with self.assertRaisesRegex(ValueError, "not merged"):
                self.community.read_fix(REPOSITORY, 123)
        with self.assertRaisesRegex(ValueError, "technical keywords"):
            self.community.search("kv_transfer", "repo:other/project release")

    def test_public_query_mode_only_sends_predefined_search_terms(self):
        self.community.public_queries = True
        with patch.object(self.community, "get", return_value={"total_count": 0}) as get:
            result = self.community.search("kv_transfer", "private_source_identifier")
        query = get.call_args.args[1]["q"]
        self.assertNotIn("private_source_identifier", query)
        self.assertIn("KV load failure", query)
        self.assertFalse(result["fixes"])
        self.assertEqual(self.community.searches[0]["status"], "returned")

    def test_community_followup_compares_a_merged_patch_with_fresh_source(self):
        source = self.root / "source"
        source.mkdir()
        (source / "cache.py").write_text("def release(block):\n    return block\n\ndef finish(req):\n    return release(req.block)\n")
        (source / "aaa_test_double.py").write_text("def fixture(req):\n    return release(req.block)\n")
        self.community.repositories = VLLM_REPOSITORIES
        public = "https://github.com/vllm-project/vllm/pull/123"
        survey = {"kv_transfer": {
            "path": {"condition": "async completion"},
            "check": {"methods": [{"outcome": "unresolved", "question": "Is the buffer still owned?"}],
                      "evidence": [{"repo": "target", "path": "cache.py", "start": 1, "end": 5}]},
        }}
        replies = iter([
            {"doubt": 1, "topic": "async_completion", "repositories": VLLM_REPOSITORIES},
            {"choices": [1], "reason": "Compares completion with release"},
            {"condition": "asynchronous write", "handoff": "same buffer", "sequence": "completion after cancel",
             "guard": "hold ownership until completion",
             "patch": {"fix_id": REPOSITORY + "#123", "path": "cache.py", "quote": "+defer_release(block, done)"},
             "reads": [{"repo": "target", "symbol": "release", "prefix": "old_cache.py"},
                       *[{"repo": "target", "symbol": f"missing_{n}"} for n in range(4)],
                       {"repo": "upstream", "symbol": "release"}]},
        ])
        class Replay:
            def respond(self, messages):
                payload = json.loads(messages[-1]["content"])
                if "current_windows" in payload:
                    upstream_id = next(w["read_id"] for w in payload["current_windows"] if w["repo"] == "upstream")
                    target_id = next(w["read_id"] for w in payload["current_windows"] if w["repo"] == "target")
                    if payload["previous_verification"] is None:
                        return json.dumps({"outcome": "supported", "missing_evidence": "Missing async caller",
                                           "observation": "Ownership implementations are available",
                                           "chain": {
                                               "state_update": {"observation": "Read upstream", "read_ids": [upstream_id]},
                                               "handoff": {"observation": "Read boundary", "read_ids": [upstream_id, target_id]},
                                               "consumer": {"observation": "Read consumer", "read_ids": [target_id]},
                                               "guard": {"observation": "Guard assumed", "read_ids": ["historical:R1"]},
                                           },
                                           "next_reads": [
                                               {"repo": "both", "center": 5, "path": "cache.py"},
                                               {"repo": "target", "symbol": []},
                                               {"repo": "vllm-project/vllm-ascend", "query": "return release(req.block)", "path": "cache.py"},
                                               {"repo": "target", "query": "return block", "prefix": "old_cache.py"},
                                           ]})
                    self_outer.assertEqual(payload["previous_verification"]["outcome"], "conditional")
                    self_outer.assertIn("gap", payload["previous_verification"]["chain"]["guard"])
                    return json.dumps({"outcome": "refuted", "missing_evidence": "none",
                                       "observation": "Both current sides use the same ownership guard",
                                       "chain": {
                                           "handoff": {"observation": "Same buffer", "read_ids": [upstream_id, target_id]},
                                           "guard": {"observation": "Guard checked", "read_ids": [target_id]},
                                       }})
                return json.dumps(next(replies))
        self_outer = self
        with open_repository(source, kind="directory") as target:
            with open_repository(source, kind="directory", name="upstream") as upstream:
                sources = Sources(target, upstream)
                record, windows, calls = investigate_community(
                    Replay(), self.community, survey, lambda call: run_tool(call, sources), sources.cite,
                    snapshots={"target": {"label": "vllm-ascend"}, "upstream": {"label": "vllm"}},
                )
        self.assertEqual(calls, 5)
        self.assertEqual(len(windows), 4)
        self.assertTrue(all(window["path"] == "cache.py" for window in windows))
        self.assertEqual(record["verification_attempts"], 2)
        self.assertEqual(record["deferred_source_requests"], 2)
        self.assertTrue(record["source_reads"][0]["searched_outside_prefix"])
        self.assertTrue(record["source_reads"][-1]["searched_outside_prefix"])
        self.assertEqual(record["status"], "compared")
        self.assertEqual([row["repository"] for row in record["search_results"]], VLLM_REPOSITORIES)
        self.assertEqual(record["lesson"]["source"]["url"], public)
        self.assertEqual(record["verification"]["outcome"], "refuted")
        self.assertEqual(sum(bool(row["error"]) for row in record["source_reads"]), 2)
        self.assertEqual({e["repo"] for e in record["verification"]["evidence"]}, {"target", "upstream"})

    def test_analysis_can_learn_then_apply_and_reuse_a_method(self):
        source = self.root / "source"
        source.mkdir()
        (source / "app.py").write_text("def release(block):\n    return block\n")
        library = self.library

        class Model:
            def respond(model, messages):
                seed = json.loads(messages[1]["content"])
                turn = (len(messages) - 2) // 2
                if turn == 0:
                    model.old_revision = next(method["revision"] for method in seed["analysis_methods"] if method["id"] == "ownership")
                    return json.dumps({"calls": [
                        {"tool": "read_file", "args": {"path": "app.py", "start": 1, "end": 2}},
                        {"tool": "search_community_fixes", "args": {"phase": "kv_transfer", "query": "async release"}},
                    ]})
                if turn == 1:
                    response = json.loads(messages[-1]["content"])["results"]
                    model.citation = {"read_id": response[0]["result"]["read_id"], "start": 1, "end": 2}
                    return json.dumps({"tool": "read_community_fix", "args": {"repository": REPOSITORY, "number": 123}})
                if turn == 2:
                    return json.dumps({"tool": "update_analysis_method", "args": {
                        "method_id": "ownership", "expected_revision": model.old_revision,
                        "refinement": refinement(), "evidence": [{"fix_id": REPOSITORY + "#123", "path": "cache.py", "quote": PATCH}],
                    }})
                if turn == 3:
                    if not json.loads(messages[-1]["content"])["results"][0]["result"]["saved"]:
                        raise AssertionError("Method not saved")
                    model.stages = [{
                        "id": f"S{i}", "phase": phase, "name": label,
                        "kind": "entry" if i == 1 else "completion" if i == 6 else "handoff",
                        "status": "mapped", "input": "fixture", "output": "fixture", "condition": "fixture",
                        "checks": ["核对资源身份"], "evidence": [model.citation],
                    } for i, (phase, label) in enumerate(LIFECYCLE_PHASES.items(), 1)]
                    return json.dumps({"tool": "submit_plan", "args": {"scenario": "fixture", "stages": model.stages, "focus": ["S4"]}})
                reviews = [{
                    "stage_id": stage["id"], "summary": "检查当前分支的资源交接", "evidence": [model.citation],
                    "methods": [{"method_id": "ownership", "question": "何时回收", "observation": "fixture",
                                 "countercheck": "fixture", "outcome": "risk_refuted"}],
                } for stage in model.stages]
                reviews[3]["methods"][0]["refinement_ids"] = ["retain_pending_write"]
                return json.dumps({"tool": "submit_report", "args": {"stage_reviews": reviews, "findings": [], "open_questions": []}})

        with open_repository(source, kind="directory") as repo:
            report = analyze(repo, Model(), 5, community=self.community, library=library, legacy_fixed_rounds=True)
        self.assertEqual(report["review_status"], "complete")
        self.assertEqual(report["community_lookup"]["requests"], 3)
        self.assertEqual(report["coverage"][3]["methods"][0]["community_references"][0]["id"], "retain_pending_write")
        self.assertEqual(report["method_updates"][0]["refinement_id"], "retain_pending_write")
        restarted = MethodLibrary(Path(__file__).resolve().parent.parent / "rsi_analysis" / "resources" / "methods.json", self.library.store)
        self.assertEqual(restarted.get("kv_transfer")["methods"][1]["refinements"][0]["id"], "retain_pending_write")


if __name__ == "__main__":
    unittest.main()
