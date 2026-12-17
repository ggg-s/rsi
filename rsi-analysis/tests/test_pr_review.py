"""Unit tests for auto-detected PR/diff stability analysis (pr_input.py + main.py)."""

import sys
from pathlib import Path
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from rsi_analysis.inputs.community import Community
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
            from rsi_analysis.core.lifecycle import ALL_PHASES
            owners = report["pr_sharding"]["phase_owners"]
            self.assertEqual(set(owners), set(ALL_PHASES))
            self.assertEqual(len(set(owners.values())), 2)
            for ctx in seen_shards:
                scope = ctx["shard_scope"]
                self.assertEqual(scope["phase_owners"], owners)
                self.assertEqual(set(ctx["active_phases"]),
                                 {ph for ph, owner in owners.items() if owner == scope["shard_id"]})
                self.assertTrue(scope["boundary_paths"])
            self.assertEqual(len(report["coverage"]), 9)
            self.assertEqual(report["review_status"], "partial")
            self.assertNotEqual(report["pr_verdict"]["decision"], "APPROVE")

    def test_five_subsystems_share_four_workers_without_a_half_budget_wave(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def git(*args):
                return subprocess.check_output(["git", "-C", str(root), "-c", "user.name=Test",
                    "-c", "user.email=test@example.com", *args], text=True).strip()
            git("init", "-q")
            git("commit", "--allow-empty", "-qm", "base")
            for n in range(5):
                directory = root / "pkg" / f"sub{n}"
                directory.mkdir(parents=True)
                (directory / "run.py").write_text("def run(): return 1\n", encoding="utf-8")
            git("add", ".")
            git("commit", "-qm", "five subsystems")
            budgets = []
            def inspect_budget(sources, model, prompt, context, inspect, **kw):
                budgets.append((kw["max_seconds"], context["changed_paths"]))
                return dict(issues=[], coverage=[], investigation_status="interrupted", review_status="partial")
            with open_repository(root) as repo, patch("rsi_analysis.cli.main.investigate", side_effect=inspect_budget):
                analyze(repo, object(), base="HEAD~1", max_seconds=1100, workers=4, enable_critic=True,
                        model_factory=object, community=Community(enabled=False))
            self.assertEqual(sorted(b for b,_ in budgets), [920]*4)
            self.assertCountEqual([p for _,paths in budgets for p in paths], [f"pkg/sub{i}/run.py" for i in range(5)])

            class Model:
                def respond(self, messages):
                    raise KeyboardInterrupt

            checkpoint = root / "run.json"
            def run(workers=4, resume=False):
                with open_repository(root) as repo:
                    return analyze(repo, Model(), base="HEAD~1", workers=workers, enable_critic=False,
                                   model_factory=Model, community=Community(enabled=False),
                                   checkpoint=checkpoint, resume=resume)
            first = run()
            self.assertTrue(checkpoint.exists())
            self.assertEqual(first["model_rounds"], 4)
            (root / "run_shard_2.json").unlink()
            resumed = run(resume=True)
            self.assertEqual(sorted(s["rounds"] for s in resumed["pr_sharding"]["shards"]), [1, 2, 2, 2])
            with self.assertRaisesRegex(ValueError, "shard plan"):
                run(workers=3, resume=True)

    def test_pr_diff_unread_changed_runtime_file_gate_and_status(self):
        from rsi_analysis.core.convergence import _is_runtime_changed_path, investigate
        from rsi_analysis.core.lifecycle import LIFECYCLE_PHASES
        from rsi_analysis.inputs.repository import Sources, open_repository

        self.assertTrue(_is_runtime_changed_path("vllm_ascend/worker/worker.py"))
        self.assertTrue(_is_runtime_changed_path("csrc/moe_kernel.cu"))
        self.assertFalse(_is_runtime_changed_path("tests/ut/test_worker.py"))
        self.assertFalse(_is_runtime_changed_path("docs/guide.md"))
        self.assertFalse(_is_runtime_changed_path(".github/workflows/ci.yaml"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.py").write_text("def fa():\n    return 1\n", encoding="utf-8")
            (root / "b.py").write_text("def fb():\n    return 2\n", encoding="utf-8")
            with open_repository(root) as repo:
                sources = Sources(repo)
                seen_payloads = []
                step = {"n": 0}

                class FakeModel:
                    def respond(self, messages):
                        payload = json.loads(messages[-1]["content"])
                        seen_payloads.append(payload)
                        step["n"] += 1
                        n = step["n"]
                        if n == 1:
                            return json.dumps({
                                "calls": [{"tool": "read_file", "args": {"repo": "target", "path": "a.py", "start": 1, "end": 2}}],
                                "updates": {"coverage": [], "issues": []},
                            })
                        if n == 2:
                            # Premature finish while b.py is still unread -> must be rejected by controller
                            return json.dumps({
                                "updates": {
                                    "coverage": [
                                        {"phase": p, "status": "not_applicable", "observation": "unaffected", "evidence": []}
                                        for p in LIFECYCLE_PHASES
                                    ],
                                    "issues": [],
                                },
                                "finish": {
                                    "coverage_review": [
                                        {"phase": p, "observation": "unaffected"} for p in LIFECYCLE_PHASES
                                    ]
                                },
                            })
                        if n == 3:
                            # Now read b.py
                            return json.dumps({
                                "calls": [{"tool": "read_file", "args": {"repo": "target", "path": "b.py", "start": 1, "end": 2}}],
                                "updates": {"coverage": [], "issues": []},
                            })
                        return json.dumps({
                            "updates": {"coverage": [], "issues": []},
                            "finish": {
                                "coverage_review": [
                                    {"phase": p, "observation": "audited"} for p in LIFECYCLE_PHASES
                                ]
                            },
                        })

                ctx = {
                    "scenario": None,
                    "scope": "request_and_data_lifecycle",
                    "comparison": None,
                    "investigation_mode": "pr_diff",
                    "changed_paths": ["a.py", "b.py", "tests/test_ab.py"],
                }
                def _inspect(call):
                    args = call["args"]
                    return repo.read_file(args["path"], args["start"], args["end"])

                report = investigate(sources, FakeModel(), "sys", ctx, _inspect, call_limit=8)
                self.assertEqual(report["investigation_status"], "converged")
                # Turn 1 must report both a.py and b.py (and NOT tests/test_ab.py) as unread
                cov1 = seen_payloads[0].get("pr_diff_coverage_status") or {}
                self.assertEqual(cov1.get("unread_changed_runtime_paths"), ["a.py", "b.py"])
                # Turn 3 (after premature finish on turn 2) must carry the unread-file rejection error
                fb3 = seen_payloads[2].get("feedback") or {}
                self.assertIn("b.py", str(fb3))

    def test_diff_cross_cutting_promotion_and_hunk_coverage_gate(self):
        from rsi_analysis.cli.main import _detect_diff_cross_cutting_phases, _extract_changed_hunks
        from rsi_analysis.core.convergence import investigate
        from rsi_analysis.core.lifecycle import LIFECYCLE_PHASES
        from rsi_analysis.inputs.repository import Sources, open_repository

        dp_diff = (
            "@@ -10,2 +10,5 @@ def propose(self):\n"
            "+    num_tokens_across_dp[self.dp_rank] = num_tokens\n"
            "@@ -80,2 +83,4 @@ def dummy_run(self):\n"
            "+    all_reduce(x)\n"
        )
        self.assertIn("cross_replica_sync", _detect_diff_cross_cutting_phases(dp_diff))
        self.assertNotIn("execution_mode_parity", _detect_diff_cross_cutting_phases(dp_diff))
        cg_diff = "+if cudagraph_mode != NONE and is_profiling:\n+    profile_cudagraph()\n"
        self.assertIn("execution_mode_parity", _detect_diff_cross_cutting_phases(cg_diff))
        hunks = _extract_changed_hunks("pkg/proposer.py", dp_diff)
        self.assertEqual(len(hunks), 2)
        self.assertEqual(hunks[0]["start"], 10)
        self.assertIn("propose", hunks[0]["func"])
        self.assertEqual(hunks[1]["start"], 83)
        self.assertIn("dummy_run", hunks[1]["func"])

        # Hunk-level gate: reading lines 1-3 does NOT cover hunk at lines 40-44 of the same file
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            body = ["def load_back():\n", "    return 1\n"] + ["\n"] * 37 + [
                "def _storage_hit_query():\n",
                "    return 2\n",
                "    # end\n",
            ]
            (root / "cache.py").write_text("".join(body), encoding="utf-8")
            with open_repository(root) as repo:
                sources = Sources(repo)
                seen = []
                step = {"n": 0}

                class FakeModel:
                    def respond(self, messages):
                        seen.append(json.loads(messages[-1]["content"]))
                        step["n"] += 1
                        n = step["n"]
                        if n == 1:
                            return json.dumps({
                                "calls": [{"tool": "read_file", "args": {"repo": "target", "path": "cache.py", "start": 1, "end": 3}}],
                                "updates": {"coverage": [], "issues": []},
                            })
                        if n == 2:
                            # Premature finish after only reading lines 1-3 -> must fail hunk gate for lines 40-42
                            return json.dumps({
                                "updates": {
                                    "coverage": [
                                        {"phase": p, "status": "not_applicable", "observation": "ok", "evidence": []}
                                        for p in LIFECYCLE_PHASES
                                    ],
                                    "issues": [],
                                },
                                "finish": {"coverage_review": [{"phase": p, "observation": "ok"} for p in LIFECYCLE_PHASES]},
                            })
                        if n == 3:
                            return json.dumps({
                                "calls": [{"tool": "read_file", "args": {"repo": "target", "path": "cache.py", "start": 39, "end": 42}}],
                                "updates": {"coverage": [], "issues": []},
                            })
                        return json.dumps({
                            "updates": {"coverage": [], "issues": []},
                            "finish": {"coverage_review": [{"phase": p, "observation": "ok"} for p in LIFECYCLE_PHASES]},
                        })

                ctx = {
                    "scenario": None,
                    "scope": "request_and_data_lifecycle",
                    "comparison": None,
                    "investigation_mode": "pr_diff",
                    "changed_paths": ["cache.py"],
                    "changed_hunks": [
                        {"path": "cache.py", "start": 1, "end": 2, "func": "def load_back():"},
                        {"path": "cache.py", "start": 40, "end": 42, "func": "def _storage_hit_query():"},
                    ],
                }
                report = investigate(
                    sources,
                    FakeModel(),
                    "sys",
                    ctx,
                    lambda call: repo.read_file(call["args"]["path"], call["args"]["start"], call["args"]["end"]),
                    call_limit=8,
                )
                self.assertEqual(report["investigation_status"], "converged")
                fb3 = seen[2].get("feedback") or {}
                self.assertIn("_storage_hit_query", str(fb3))

    def test_general_methods_schema_and_when_based_triage_directive(self):
        from rsi_analysis.core.prompts import PR_DIFF_DIRECTIVE
        from rsi_analysis.paths_util import RESOURCES_DIR

        methods = json.loads((RESOURCES_DIR / "methods.json").read_text(encoding="utf-8"))
        ids = {m["id"] for m in methods}
        self.assertGreaterEqual(len(methods), 10)
        self.assertIn("parameter_and_truthiness_contract", ids)
        self.assertIn("fast_path_precondition_parity", ids)
        self.assertIn("polymorphic_payload_contract", ids)
        for m in methods:
            for field in ("id", "name", "when", "steps", "countercheck"):
                self.assertTrue(m.get(field), f"method {m.get('id')} missing {field}")
        self.assertIn("whose `when` condition matches", PR_DIFF_DIRECTIVE)

    def test_upstream_discovery_supports_sglang_npu_and_bare_repos(self):
        from rsi_analysis.inputs.repository import discover_vllm_sources

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Working tree sglang-npu -> sglang (nested under python/)
            (root / "sglang-npu" / "python" / "sglang_npu").mkdir(parents=True)
            (root / "sglang-npu" / "python" / "sglang_npu" / "__init__.py").write_text("", encoding="utf-8")
            (root / "sglang" / "python" / "sglang").mkdir(parents=True)
            (root / "sglang" / "python" / "sglang" / "__init__.py").write_text("", encoding="utf-8")
            pair = discover_vllm_sources(root / "sglang-npu")
            self.assertEqual(pair, ((root / "sglang-npu").resolve(), (root / "sglang").resolve()))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 2. Bare repo vllm-ascend -> vllm (with valid HEAD commit)
            for name in ("vllm-ascend", "vllm"):
                src = root / f"src_{name}"
                src.mkdir()
                subprocess.run(["git", "init", str(src)], check=True, capture_output=True)
                subprocess.run(["git", "-C", str(src), "config", "user.email", "t@t.com"], check=True, capture_output=True)
                subprocess.run(["git", "-C", str(src), "config", "user.name", "t"], check=True, capture_output=True)
                (src / "f.py").write_text("x = 1\n", encoding="utf-8")
                subprocess.run(["git", "-C", str(src), "add", "f.py"], check=True, capture_output=True)
                subprocess.run(["git", "-C", str(src), "commit", "-m", "init"], check=True, capture_output=True)
                subprocess.run(["git", "clone", "--bare", str(src), str(root / name)], check=True, capture_output=True)
            pair = discover_vllm_sources(root / "vllm-ascend")
            self.assertEqual(pair, ((root / "vllm-ascend").resolve(), (root / "vllm").resolve()))

    def test_pr_sharding_separates_sglang_and_vllm_v1_subsystems(self):
        from rsi_analysis.inputs.pr_sharding import cluster_pr_paths

        clusters = cluster_pr_paths([
            "python/sglang/srt/disaggregation/decode.py",
            "python/sglang/srt/disaggregation/decode_hicache_mixin.py",
            "python/sglang/srt/mem_cache/hiradix_cache.py",
            "python/sglang/srt/managers/scheduler.py",
        ])
        subsystems = {c["subsystem"] for c in clusters}
        self.assertEqual(subsystems, {"sglang/disaggregation", "sglang/mem_cache", "sglang/managers"})

        v1_clusters = cluster_pr_paths([
            "vllm/v1/attention/backends/rocm_aiter_fa.py",
            "vllm/v1/worker/gpu_model_runner.py",
        ])
        self.assertEqual({c["subsystem"] for c in v1_clusters}, {"vllm/attention", "vllm/worker"})

    def test_pr_diff_requires_attribution_and_tolerates_deepseek_json_quirks(self):
        from rsi_analysis.core.convergence import checked_record, decode_action, investigate
        from rsi_analysis.core.lifecycle import CALL_CHAIN_EDGES, LIFECYCLE_PHASES
        from rsi_analysis.core.model_context import ISSUE_SCHEMA
        from rsi_analysis.inputs.repository import Sources, open_repository

        self.assertIn("attribution", ISSUE_SCHEMA["properties"])
        self.assertIn("explains_symptom", ISSUE_SCHEMA["properties"])
        self.assertIn("repair", ISSUE_SCHEMA["properties"])

        # <think> block + singleton dict coercions
        act = decode_action(
            '<think>reasoning about call...</think>\n'
            '{"updates": {"issues": {"id": "I1"}}, "calls": {"tool": "list_files", "args": {}}}'
        )
        self.assertEqual(act["updates"]["issues"], [{"id": "I1"}])
        self.assertEqual(len(act["calls"]), 1)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.py").write_text(
                "def run(x):\n"
                "    y = compute(x)  # inline comment\n"
                "    return y\n",
                encoding="utf-8",
            )
            with open_repository(root) as repo:
                sources = Sources(repo)
                # Singleton evidence dict + stringified line numbers + inline-comment-stripped anchor
                repo.read_file("a.py", 1, 3)
                refuted_row = checked_record(
                    sources,
                    {
                        "id": "R1",
                        "phase": "decode",
                        "status": "refuted",
                        "question": "q",
                        "resource": "x",
                        "configuration": "default",
                        "observation": "obs",
                        "evidence": {"read_id": "target:R1", "start": "1", "end": "3"},
                        "decision": "guarded",
                        "anchor": "`2 | y = compute(x)`",
                    },
                    issue=True,
                )
                self.assertEqual(refuted_row["anchor"], "y = compute(x)  # inline comment")

            # PR diff mode: supported without attribution is rejected, then accepted with attribution + omitted scope auto-fill
            with open_repository(root) as repo:
                sources = Sources(repo)
                step = {"n": 0}
                seen = []

                def make_cc():
                    return {
                        "edges": {
                            e: {
                                "evidence": {"read_id": "target:R1", "start": "1", "end": "3"},
                                "anchor": "y = compute(x)",
                                "identity": "x",
                                "observation": "flows",
                            }
                            for e in CALL_CHAIN_EDGES
                        }
                    }

                class Model:
                    def respond(self, messages):
                        seen.append(json.loads(messages[-1]["content"]))
                        step["n"] += 1
                        n = step["n"]
                        if n == 1:
                            return json.dumps({
                                "calls": {"tool": "read_file", "args": {"path": "a.py", "start": 1, "end": 3}},
                            })
                        if n == 2:
                            return json.dumps({
                                "updates": {
                                    "issues": {
                                        "id": "I1", "phase": "decode", "status": "open",
                                        "question": "Does run break?", "resource": "x", "configuration": "tp=2",
                                        "observation": "obs", "next_read": "close it",
                                        "evidence": {"read_id": "target:R1", "start": 1, "end": 3},
                                    },
                                    "coverage": [
                                        {
                                            "phase": p, "status": "checked", "boundaries": "entry",
                                            "observation": "ok", "evidence": {"read_id": "target:R1", "start": 1, "end": 3},
                                        }
                                        for p in LIFECYCLE_PHASES
                                    ],
                                }
                            })
                        if n == 3:
                            # Omitted attribution in pr_diff -> must trigger update_error
                            # Also omits question/resource/configuration to test auto-fill from open I1
                            return json.dumps({
                                "updates": {
                                    "issues": [{
                                        "id": "I1", "phase": "decode", "status": "supported",
                                        "observation": "confirmed", "decision": "breaks",
                                        "evidence": [{"read_id": "target:R1", "start": 1, "end": 3}],
                                        "call_chain": make_cc(),
                                    }]
                                }
                            })
                        return json.dumps({
                            "updates": {
                                "issues": [{
                                    "id": "I1", "phase": "decode", "status": "supported",
                                    "attribution": "introduced_by_pr",
                                    "observation": "confirmed", "decision": "breaks",
                                    "evidence": [{"read_id": "target:R1", "start": 1, "end": 3}],
                                    "call_chain": make_cc(),
                                }]
                            },
                            "finish": {
                                "coverage_review": [{"phase": p, "observation": "done"} for p in LIFECYCLE_PHASES]
                            },
                        })

                ctx = {"scenario": None, "scope": "pr", "comparison": None, "investigation_mode": "pr_diff", "changed_paths": ["a.py"]}
                rep = investigate(sources, Model(), "sys", ctx, lambda c: repo.read_file(c["args"]["path"], c["args"]["start"], c["args"]["end"]), call_limit=6)
                self.assertIn("must specify attribution", str(seen[3].get("feedback")))
                self.assertEqual(rep["investigation_status"], "converged")
                self.assertEqual(rep["issues"][0]["attribution"], "introduced_by_pr")

    def test_unborn_bare_head_discovery_and_timestamp_matched_upstream_ref(self):
        from rsi_analysis.inputs.repository import discover_vllm_sources, open_repository, resolve_matching_upstream_ref

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Create upstream vllm with an older commit (2024) and a newer commit (2026)
            up_src = root / "src_vllm"
            up_src.mkdir()
            subprocess.run(["git", "init", str(up_src)], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(up_src), "config", "user.email", "t@t.com"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(up_src), "config", "user.name", "t"], check=True, capture_output=True)
            (up_src / "runner.py").write_text("v = 1\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(up_src), "add", "."], check=True, capture_output=True)
            env_old = {**os.environ, "GIT_AUTHOR_DATE": "2024-06-01T00:00:00Z", "GIT_COMMITTER_DATE": "2024-06-01T00:00:00Z"}
            subprocess.run(["git", "-C", str(up_src), "commit", "-m", "old"], check=True, capture_output=True, env=env_old)
            old_up_sha = subprocess.check_output(["git", "-C", str(up_src), "rev-parse", "HEAD"], text=True).strip()

            (up_src / "runner.py").write_text("v = 2\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(up_src), "add", "."], check=True, capture_output=True)
            env_new = {**os.environ, "GIT_AUTHOR_DATE": "2026-06-01T00:00:00Z", "GIT_COMMITTER_DATE": "2026-06-01T00:00:00Z"}
            subprocess.run(["git", "-C", str(up_src), "commit", "-m", "new"], check=True, capture_output=True, env=env_new)

            # Create plugin vllm-ascend commit dated 2024-06-15
            pl_src = root / "src_ascend"
            pl_src.mkdir()
            subprocess.run(["git", "init", str(pl_src)], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(pl_src), "config", "user.email", "t@t.com"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(pl_src), "config", "user.name", "t"], check=True, capture_output=True)
            (pl_src / "plugin.py").write_text("p = 1\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(pl_src), "add", "."], check=True, capture_output=True)
            env_mid = {**os.environ, "GIT_AUTHOR_DATE": "2024-06-15T00:00:00Z", "GIT_COMMITTER_DATE": "2024-06-15T00:00:00Z"}
            subprocess.run(["git", "-C", str(pl_src), "commit", "-m", "mid"], check=True, capture_output=True, env=env_mid)
            pl_sha = subprocess.check_output(["git", "-C", str(pl_src), "rev-parse", "HEAD"], text=True).strip()

            # Bare cache repos initialized via `git init --bare` + `git fetch <sha>` (unborn HEAD!)
            bare_bundle = root / "cache"
            for bare_name, origin_src, sha in (("vllm-ascend", pl_src, pl_sha), ("vllm", up_src, "HEAD")):
                bp = bare_bundle / bare_name
                subprocess.run(["git", "init", "--bare", str(bp)], check=True, capture_output=True)
                subprocess.run(["git", "-C", str(bp), "fetch", str(origin_src), sha], check=True, capture_output=True)
                # Point HEAD to unborn branch to simulate fresh bare cache
                (bp / "HEAD").write_text("ref: refs/heads/unborn_branch\n", encoding="utf-8")

            pair = discover_vllm_sources(bare_bundle / "vllm-ascend")
            self.assertEqual(pair, ((bare_bundle / "vllm-ascend").resolve(), (bare_bundle / "vllm").resolve()))
            with open_repository(bare_bundle / "vllm") as opened_up:
                self.assertTrue(opened_up.commit)
            matched = resolve_matching_upstream_ref(bare_bundle / "vllm-ascend", pl_sha, bare_bundle / "vllm")
            self.assertEqual(matched, old_up_sha)

    def test_pinned_upstream_ref_and_shallow_cache_upgrade_and_windows_nolock(self):
        from unittest.mock import patch
        from rsi_analysis.inputs import pr_input
        from rsi_analysis.inputs.repository import discover_vllm_sources, resolve_matching_upstream_ref

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Full upstream checkout with 2 commits
            full_up = root / "workspaces" / "vllm"
            (full_up / "vllm").mkdir(parents=True)
            subprocess.run(["git", "init", str(full_up)], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(full_up), "config", "user.email", "t@t.com"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(full_up), "config", "user.name", "t"], check=True, capture_output=True)
            (full_up / "vllm" / "__init__.py").write_text("v = 1\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(full_up), "add", "."], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(full_up), "commit", "-m", "c1"], check=True, capture_output=True)
            pinned_sha = subprocess.check_output(["git", "-C", str(full_up), "rev-parse", "HEAD"], text=True).strip()

            (full_up / "vllm" / "__init__.py").write_text("v = 2\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(full_up), "add", "."], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(full_up), "commit", "-m", "c2"], check=True, capture_output=True)

            # 2. Plugin repo explicitly pinning `VLLM_COMMIT: <pinned_sha>` even though commit timestamp is newer
            pl_src = root / "src_ascend"
            pl_src.mkdir()
            subprocess.run(["git", "init", str(pl_src)], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(pl_src), "config", "user.email", "t@t.com"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(pl_src), "config", "user.name", "t"], check=True, capture_output=True)
            (pl_src / "Dockerfile").write_text(f"ARG VLLM_COMMIT={pinned_sha}\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(pl_src), "add", "."], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(pl_src), "commit", "-m", "pin"], check=True, capture_output=True)
            pl_sha = subprocess.check_output(["git", "-C", str(pl_src), "rev-parse", "HEAD"], text=True).strip()
            self.assertEqual(resolve_matching_upstream_ref(pl_src, pl_sha, full_up), pinned_sha)

            # 3. Shallow bare cache sibling is upgraded to full_up via search_roots; PR-cache owner__repo name also resolves
            cache_dir = root / "cache"
            for name, src, sha in (("vllm-ascend", pl_src, pl_sha), ("vllm", full_up, "HEAD")):
                bp = cache_dir / name
                subprocess.run(["git", "init", "--bare", str(bp)], check=True, capture_output=True)
                subprocess.run(["git", "-C", str(bp), "fetch", "--depth=1", src.as_uri(), sha], check=True, capture_output=True)
            pair = discover_vllm_sources(cache_dir / "vllm-ascend", search_roots=[root / "workspaces"])
            self.assertEqual(pair, ((cache_dir / "vllm-ascend").resolve(), full_up.resolve()))

            pr_cache = root / "pr_cache" / "vllm-project__vllm-ascend.git"
            subprocess.run(["git", "init", "--bare", str(pr_cache)], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(pr_cache), "fetch", str(pl_src), pl_sha], check=True, capture_output=True)
            pr_pair = discover_vllm_sources(pr_cache, search_roots=[root / "workspaces"])
            self.assertEqual(pr_pair, (pr_cache.resolve(), full_up.resolve()))

            # 4. Windows fcntl=None fallback runs cleanly without ImportError/AttributeError
            with patch.object(pr_input, "fcntl", None), \
                    patch.object(pr_input, "_fetch_pr_checkout_locked", return_value={"ok": True}):
                res = pr_input.fetch_pr_checkout({"owner": "o", "repo": "r", "kind": "pr"}, cache_root=root / "locks")
                self.assertEqual(res, {"ok": True})

            # 5. Windows CRLF git blob normalization & write_checkpoint closed-handle replacement
            from rsi_analysis.core import convergence
            from rsi_analysis.inputs.repository import Repository, Sources

            crlf_repo = root / "crlf_repo"
            crlf_repo.mkdir()
            subprocess.run(["git", "init", str(crlf_repo)], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(crlf_repo), "config", "user.email", "t@t.com"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(crlf_repo), "config", "user.name", "t"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(crlf_repo), "config", "core.autocrlf", "false"], check=True, capture_output=True)
            (crlf_repo / "worker.py").write_bytes(b"callback()\r\nasync def callback():\r\n    pass\r\n")
            subprocess.run(["git", "-C", str(crlf_repo), "add", "worker.py"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(crlf_repo), "commit", "-m", "crlf"], check=True, capture_output=True)
            r_obj = Repository(crlf_repo, "HEAD")
            rd = r_obj.read_file("worker.py", 1, 2)
            self.assertEqual(rd["lines"], ["callback()", "async def callback():"])
            self.assertEqual(Sources(r_obj).cite({"read_id": rd["read_id"], "start": 1, "end": 1})["code"], "callback()")

            open_handles: set[str] = set()
            real_ntf = convergence.tempfile.NamedTemporaryFile

            class TrackingTmp:
                def __init__(self, *a, **kw):
                    self._f = real_ntf(*a, **kw)
                    open_handles.add(self._f.name)

                def __enter__(self):
                    self._f.__enter__()
                    return self._f

                def __exit__(self, *exc):
                    open_handles.discard(self._f.name)
                    return self._f.__exit__(*exc)

            real_replace = convergence.os.replace

            def win_strict_replace(src, dst):
                if src in open_handles:
                    raise PermissionError("[WinError 32] file is still open during os.replace")
                return real_replace(src, dst)

            ckpt_file = root / "ckpts" / "state.json"
            with patch.object(convergence.tempfile, "NamedTemporaryFile", TrackingTmp), \
                    patch.object(convergence.os, "replace", side_effect=win_strict_replace):
                convergence.write_checkpoint(ckpt_file, {"ok": 1})
            self.assertEqual(json.loads(ckpt_file.read_text(encoding="utf-8")), {"ok": 1})

            # 6. Upstream version skew detection & in-repo patches/vllm*.patch guidance
            from rsi_analysis.inputs.repository import detect_upstream_version_skew

            skew_plugin = root / "skew_plugin"
            (skew_plugin / "patches").mkdir(parents=True)
            subprocess.run(["git", "init", str(skew_plugin)], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(skew_plugin), "config", "user.email", "t@t.com"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(skew_plugin), "config", "user.name", "t"], check=True, capture_output=True)
            (skew_plugin / "Dockerfile").write_text("ARG VLLM_VERSION=v0.30.0\n", encoding="utf-8")
            (skew_plugin / "patches" / "vllm-v0.30.0.patch").write_text("--- a/vllm/__init__.py\n+++ b/vllm/__init__.py\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(skew_plugin), "add", "."], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(skew_plugin), "commit", "-m", "v030"], check=True, capture_output=True)

            with open_repository(skew_plugin) as p_repo, open_repository(full_up) as u_repo:
                skew = detect_upstream_version_skew(p_repo, u_repo)
                self.assertTrue(skew["skew_detected"])
                self.assertIn("v0.30.0", skew["pinned_upstream_refs"])
                self.assertEqual(skew["in_repo_patches"], ["patches/vllm-v0.30.0.patch"])
                self.assertIn("missing_source", skew["guidance"])

            subprocess.run(["git", "-C", str(full_up), "tag", "v0.30.0"], check=True, capture_output=True)
            with open_repository(skew_plugin) as p_repo, open_repository(full_up, "v0.30.0") as u_repo:
                aligned = detect_upstream_version_skew(p_repo, u_repo)
                self.assertFalse(aligned["skew_detected"])
                self.assertEqual(aligned["matched_pinned_ref"], "v0.30.0")


if __name__ == "__main__":
    unittest.main()
