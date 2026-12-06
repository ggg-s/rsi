"""Unit tests for auto-detected PR/diff stability analysis (pr_input.py + main.py)."""

import sys
from pathlib import Path
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from rsi_analysis.evolution.community import Community
from rsi_analysis.cli.main import analyze
from rsi_analysis.inputs.pr_input import build_pr_verdict, parse_pr_spec
from rsi_analysis.inputs.repository import open_repository


class PRReviewTests(unittest.TestCase):
    def test_parse_pr_spec_recognizes_github_urls_and_shorthand(self):
        url_spec = parse_pr_spec("https://github.com/vllm-project/vllm-ascend/pull/13314/files")
        self.assertEqual(url_spec["owner"], "vllm-project")
        self.assertEqual(url_spec["repo"], "vllm-ascend")
        self.assertEqual(url_spec["number"], 13314)
        self.assertEqual(url_spec["url"], "https://github.com/vllm-project/vllm-ascend/pull/13314")

        short_spec = parse_pr_spec("vllm-project/vllm#48330")
        self.assertEqual(short_spec["kind"], "pr")
        self.assertEqual(short_spec["owner"], "vllm-project")
        self.assertEqual(short_spec["repo"], "vllm")
        self.assertEqual(short_spec["number"], 48330)

        cmp_spec = parse_pr_spec("https://github.com/vllm-project/vllm-ascend/compare/main...feat/kv-fix")
        self.assertEqual(cmp_spec["kind"], "compare")
        self.assertEqual(cmp_spec["base_ref"], "main")
        self.assertEqual(cmp_spec["head_ref"], "feat/kv-fix")

        branch_spec = parse_pr_spec("https://github.com/vllm-project/vllm-ascend/tree/release/v0.25.1")
        self.assertEqual(branch_spec["kind"], "branch")
        self.assertEqual(branch_spec["branch"], "release/v0.25.1")

        self.assertIsNone(parse_pr_spec("/Users/guoqing/Desktop/workspaces/rsi"))
        self.assertIsNone(parse_pr_spec("./vllm-ascend"))

    def test_build_pr_verdict_classifies_request_changes_verify_and_approve(self):
        v_req = build_pr_verdict({
            "issues": [
                {"id": "I1", "status": "supported", "attribution": "introduced_by_pr"},
                {"id": "I2", "status": "supported", "attribution": "pre_existing"},
            ]
        })
        self.assertEqual(v_req["decision"], "REQUEST_CHANGES")
        self.assertEqual(v_req["blocking_issue_ids"], ["I1"])
        self.assertEqual(v_req["pre_existing_issue_ids"], ["I2"])

        v_dyn = build_pr_verdict({
            "issues": [
                {"id": "I1", "status": "blocked", "attribution": "introduced_by_pr",
                 "blocker": {"kind": "runtime_evidence"}},
            ]
        })
        self.assertEqual(v_dyn["decision"], "NEEDS_DYNAMIC_VERIFY")
        self.assertEqual(v_dyn["needs_verify_issue_ids"], ["I1"])

        v_ok = build_pr_verdict({
            "issues": [
                {"id": "I1", "status": "refuted", "attribution": "introduced_by_pr"},
                {"id": "I2", "status": "supported", "attribution": "pre_existing"},
            ]
        })
        self.assertEqual(v_ok["decision"], "APPROVE")

    def test_analyze_auto_detects_pr_diff_mode_and_attaches_pr_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo_dir = Path(tmp) / "repo"
            repo_dir.mkdir()
            def git(*args):
                subprocess.run(["git", *args], cwd=str(repo_dir), check=True, capture_output=True)

            git("init", "-b", "main")
            git("config", "user.email", "test@example.com")
            git("config", "user.name", "Test")
            (repo_dir / "scheduler.py").write_text(
                "def finish_all_groups(tracker):\n"
                "    if tracker is None:\n"
                "        return False\n"
                "    return True\n",
                encoding="utf-8",
            )
            git("add", "scheduler.py")
            git("commit", "-m", "base")
            base_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo_dir), text=True).strip()

            # PR introduces inverted null check
            (repo_dir / "scheduler.py").write_text(
                "def finish_all_groups(tracker):\n"
                "    if tracker is not None and tracker == 0:\n"
                "        return False\n"
                "    return True\n",
                encoding="utf-8",
            )
            git("add", "scheduler.py")
            git("commit", "-m", "pr change")

            captured_contexts = []
            replies = iter([
                {"calls": [{"tool": "read_file", "args": {"repo": "target", "path": "scheduler.py", "start": 1, "end": 4}}]},
                {
                    "updates": {
                        "issues": [{
                            "id": "I1",
                            "phase": "response_cleanup",
                            "attribution": "introduced_by_pr",
                            "question": "Inverted null check leaks blocks",
                            "resource": "blocks",
                            "configuration": "hma",
                            "status": "open",
                            "observation": "tracker is None falls through to return True",
                            "next_read": "check callers",
                            "evidence": [{"read_id": "target:R1", "start": 1, "end": 4}],
                        }]
                    }
                },
            ])

            class FakeModel:
                def respond(self, messages):
                    captured_contexts.append(json.loads(messages[1]["content"]))
                    return json.dumps(next(replies))

            community = Community(enabled=False)
            with open_repository(repo_dir) as repo:
                report = analyze(
                    repo, FakeModel(), 2, base=base_sha, community=community,
                    pr_metadata={"number": 42, "title": "Fix HMA finish"},
                )

            self.assertEqual(report["investigation_mode"], "pr_diff")
            self.assertEqual(captured_contexts[0]["investigation_mode"], "pr_diff")
            self.assertEqual(captured_contexts[0]["changed_paths"], ["scheduler.py"])
            self.assertEqual(report["pr_metadata"]["number"], 42)
            self.assertEqual(report["issues"][0]["attribution"], "introduced_by_pr")
            self.assertEqual(report["pr_verdict"]["decision"], "NEEDS_DYNAMIC_VERIFY")

    def test_large_pr_auto_extracts_untouched_consumers_and_shards_map_reduce(self):
        from rsi_analysis.inputs.pr_sharding import cluster_pr_paths, split_production_paths

        with tempfile.TemporaryDirectory() as tmp:
            repo_dir = Path(tmp) / "repo"
            repo_dir.mkdir()

            def git(*args):
                subprocess.run(["git", *args], cwd=str(repo_dir), check=True, capture_output=True)

            git("init", "-b", "main")
            git("config", "user.email", "test@example.com")
            git("config", "user.name", "Test")

            # Create 8 production files across 2 subsystems + 1 untouched external consumer + 1 test file
            for rel, content in [
                ("pkg/attn/a1.py", "def build_cache_spec(cfg):\n    return cfg.global_cache_dtype\n"),
                ("pkg/attn/a2.py", "def helper_a2():\n    return 1\n"),
                ("pkg/attn/a3.py", "def helper_a3():\n    return 2\n"),
                ("pkg/attn/a4.py", "def helper_a4():\n    return 3\n"),
                ("pkg/worker/w1.py", "def run_worker():\n    return 1\n"),
                ("pkg/worker/w2.py", "def run_worker2():\n    return 2\n"),
                ("pkg/worker/w3.py", "def run_worker3():\n    return 3\n"),
                ("pkg/consumer/reshape.py", "def reshape_cache(cfg, spec):\n    return cfg.global_cache_dtype, build_cache_spec(cfg)\n"),
                ("tests/test_attn.py", "def test_dummy():\n    assert True\n"),
            ]:
                p = repo_dir / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")
            git("add", ".")
            git("commit", "-m", "base")
            base_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo_dir), text=True).strip()

            # PR modifies 7 production files across 2 subsystems + 1 test file (leaving pkg/consumer/reshape.py untouched!)
            for rel, content in [
                ("pkg/attn/a1.py", "def build_cache_spec(cfg, layer_dtype):\n    return layer_dtype\n"),
                ("pkg/attn/a2.py", "def helper_a2():\n    return 11\n"),
                ("pkg/attn/a3.py", "def helper_a3():\n    return 22\n"),
                ("pkg/attn/a4.py", "def helper_a4():\n    return 33\n"),
                ("pkg/worker/w1.py", "def run_worker():\n    return 11\n"),
                ("pkg/worker/w2.py", "def run_worker2():\n    return 22\n"),
                ("pkg/worker/w3.py", "def run_worker3():\n    return 33\n"),
                ("tests/test_attn.py", "def test_dummy():\n    assert 1 == 1\n"),
            ]:
                (repo_dir / rel).write_text(content, encoding="utf-8")
            git("add", ".")
            git("commit", "-m", "large refactor")

            prod, non_prod = split_production_paths([
                "pkg/attn/a1.py", "pkg/attn/a2.py", "pkg/attn/a3.py", "pkg/attn/a4.py",
                "pkg/worker/w1.py", "pkg/worker/w2.py", "pkg/worker/w3.py", "tests/test_attn.py",
            ])
            self.assertEqual(len(prod), 7)
            self.assertEqual(non_prod, ["tests/test_attn.py"])
            self.assertEqual(len(cluster_pr_paths(prod)), 2)

            seen_shards = []

            def make_fake_model():
                class ShardModel:
                    def respond(self, messages):
                        ctx = json.loads(messages[1]["content"])
                        seen_shards.append(ctx)
                        return json.dumps({"calls": [{"tool": "list_files", "args": {}}]})
                return ShardModel()

            community = Community(enabled=False)
            with open_repository(repo_dir) as repo:
                report = analyze(
                    repo, make_fake_model(), 10, base=base_sha, community=community,
                    model_factory=make_fake_model,
                )

            self.assertTrue(report["pr_sharding"]["enabled"])
            self.assertEqual(report["pr_sharding"]["shard_count"], 2)
            # Each shard receives only its own subsystem's changed paths without pre-anchored consumer lists
            attn_ctx = next(c for c in seen_shards if c.get("shard_scope", {}).get("subsystem") == "pkg/attn")
            self.assertEqual(len(attn_ctx["changed_paths"]), 4)
            self.assertNotIn("untouched_external_consumers", attn_ctx)


if __name__ == "__main__":
    unittest.main()
