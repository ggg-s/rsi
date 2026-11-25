"""Unit tests for auto-detected PR/diff stability analysis (pr_input.py + main.py)."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from community import Community
from main import analyze
from pr_input import build_pr_verdict, parse_pr_spec
from repository import open_repository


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


if __name__ == "__main__":
    unittest.main()
