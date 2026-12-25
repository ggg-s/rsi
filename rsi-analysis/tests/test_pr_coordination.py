"""PR coordination invariants, independent of a model provider."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from rsi_analysis.core.lifecycle import ALL_PHASES
from rsi_analysis.core.repo_swarm import assign_pr_phases
from rsi_analysis.inputs.pr_sharding import IssueClaims, cluster_pr_paths, merge_shard_reports


def merge(*reports):
    return merge_shard_reports(
        [{"shard_id": str(n), "report": {"investigation_status": "converged", **rep}}
         for n, rep in enumerate(reports)],
        comparison=SimpleNamespace(mode="branch", description={}, paths=[]),
    )


def issue(status="open", **kw):
    return {"id": "A", "question": "Can an incomplete copy lose its completion notification?",
            "resource": "copy", "configuration": "async", "phase": "kv_transfer", "status": status,
            "evidence": [{"repo": "target", "path": "worker.py", "start": 50, "end": 55}], **kw}


class CoordinationTest(unittest.TestCase):
    def test_no_empty_or_overlapping_rotations(self):
        for n in range(2, 10):
            clusters = cluster_pr_paths([f"pkg/part{i}/worker.py" for i in range(n)], max_clusters=9)
            assign_pr_phases(clusters)
            self.assertTrue(all(card["required_phases"] for card in clusters))
            self.assertCountEqual([p for c in clusters for p in c["required_phases"]], list(ALL_PHASES))
            self.assertTrue(all(c["phase_owners"] == clusters[0]["phase_owners"] for c in clusters))

    def test_sibling_subpackages_stay_colocated_on_large_pr(self):
        paths = (
            [f"python/engine/kernels/ops/op_{i}.py" for i in range(60)]
            + [
                "python/engine/srt/disaggregation/base/conn.py",
                "python/engine/srt/disaggregation/common/conn.py",
                "python/engine/srt/disaggregation/mooncake/conn.py",
                "python/engine/srt/disaggregation/prefill.py",
                "python/engine/srt/disaggregation/decode.py",
            ]
            + [f"python/engine/srt/layers/layer_{i}.py" for i in range(30)]
        )
        clusters = cluster_pr_paths(paths, max_clusters=9)
        assign_pr_phases(clusters)
        disagg_shards = [
            c for c in clusters
            if any("disaggregation/" in p for p in c["paths"])
        ]
        self.assertEqual(len(disagg_shards), 1)
        self.assertIn("kv_transfer", disagg_shards[0]["required_phases"])

    def test_unbounded_mega_pr_sharding_beyond_nine_phases_and_merge(self):
        paths = (
            [f"python/engine/kernels/ops/act_{i}.py" for i in range(45)]
            + [f"python/engine/kernels/ops/attn_{i}.py" for i in range(45)]
            + [f"python/engine/srt/layers/moe/dispatcher_{i}.py" for i in range(12)]
            + [f"python/engine/srt/layers/cp/interleave_{i}.py" for i in range(10)]
            + [
                "python/engine/srt/disaggregation/base/conn.py",
                "python/engine/srt/disaggregation/common/conn.py",
                "python/engine/srt/disaggregation/mooncake/conn.py",
                "python/engine/srt/disaggregation/prefill.py",
                "python/engine/srt/disaggregation/decode.py",
            ]
            + [f"python/engine/srt/managers/scheduler_{i}.py" for i in range(10)]
            + [f"python/engine/srt/entrypoints/api_{i}.py" for i in range(8)]
            + [f"python/engine/srt/parser/output_{i}.py" for i in range(8)]
        )
        clusters = cluster_pr_paths(paths, max_clusters=16, max_files_per_shard=10)
        self.assertGreater(len(clusters), 9)
        assign_pr_phases(clusters)
        self.assertTrue(all(c["required_phases"] for c in clusters))
        covered_phases = {p for c in clusters for p in c["required_phases"]}
        self.assertEqual(covered_phases, set(ALL_PHASES))

        # Merging >9 shards sharing phases must succeed and propagate any failed shard gap.
        shard_reports = [
            {
                **c,
                "report": {
                    "investigation_status": "converged",
                    "commit": "abc",
                    "inspected_sources": {"target": list(c["paths"])},
                    "coverage": [{"phase": ph, "status": "checked"} for ph in c["required_phases"]],
                },
            }
            for c in clusters
        ]
        merged_ok = merge_shard_reports(
            shard_reports,
            comparison=SimpleNamespace(mode="branch", paths=paths, description={}),
        )
        self.assertEqual(merged_ok["review_status"], "complete")
        self.assertEqual(merged_ok["pr_sharding"]["coverage_gaps"], [])

        # If one of two shards sharing a phase fails/omits coverage, the gap MUST surface.
        dup_phase = clusters[-1]["required_phases"][0]
        shard_reports[-1]["report"] = {"investigation_status": "interrupted", "interruption_reason": "timeout"}
        merged_gap = merge_shard_reports(
            shard_reports,
            comparison=SimpleNamespace(mode="branch", paths=paths, description={}),
        )
        self.assertIn(dup_phase, merged_gap["pr_sharding"]["coverage_gaps"])
        self.assertEqual(merged_gap["review_status"], "partial")

    def test_parallel_claims_are_run_local_and_preserve_new_evidence(self):
        claims = IssueClaims()
        with ThreadPoolExecutor(max_workers=4) as pool:
            outcomes = list(pool.map(lambda n: claims.publish(str(n), issue()), range(10)))
        self.assertEqual(outcomes.count(None), 1)
        self.assertEqual(len(claims.peers("observer")), 1)
        self.assertIsNone(claims.publish("other", issue("refuted")))
        self.assertIsNone(claims.publish("new", issue(configuration="sync")))
        self.assertIsNone(IssueClaims().publish("next_run", issue()))

    def test_peer_question_variants_share_only_identical_open_claims(self):
        claims = IssueClaims()
        self.assertIsNone(claims.publish("a", issue(question="是否丢失完成通知？")))
        same = issue(question="丢失完成通知吗？")
        self.assertEqual(claims.publish("b", same), {"owner": "a", "id": "A"})
        for change in ({"evidence": [dict(same["evidence"][0], start=12)]},
                       {"countercheck": {"outcome": "unresolved"}}, {"configuration": "other"},
                       {"question": "是否不会丢失完成通知？"}, {"status": "refuted"}):
            self.assertIsNone(claims.publish(str(change), {**same, **change}))

    def test_unrecovered_issues_survive_merging_and_prevent_approval(self):
        checked = [{"phase": ph, "status": "checked"} for ph in ALL_PHASES]
        rejected = {"id": "D1", "kind": "issues", "record": "truncated"}
        report = merge({"coverage": checked}, {"pending_corrections": [rejected], "recovery_log": [rejected]})
        self.assertEqual(report["pending_corrections"], [{**rejected, "shard_id": "1"}])
        self.assertEqual(report["recovery_log"], report["pending_corrections"])
        self.assertEqual(report["review_status"], "partial")
        self.assertNotEqual(report["pr_verdict"]["decision"], "APPROVE")

    def test_incomplete_branches_and_missing_dimensions_survive(self):
        checked = [{"phase": ph, "status": "checked"} for ph in ALL_PHASES]
        for status in ("blocked", "open", "unexamined"):
            other = [{"phase": "async_step_handoff", "status": status}]
            for a, b in ((checked, other), (other, checked)):
                report = merge({"coverage": a}, {"coverage": b})
                self.assertEqual(report["pr_sharding"]["coverage_gaps"], ["async_step_handoff"])
                self.assertEqual(report["review_status"], "partial")
                self.assertEqual(report["pr_verdict"]["decision"], "NEEDS_DYNAMIC_VERIFY")
        report = merge({"coverage": checked[:6]})
        self.assertEqual(len(report["pr_sharding"]["coverage_gaps"]), 3)
        self.assertEqual(merge({"coverage": checked})["review_status"], "complete")

    def test_failed_owner_and_unread_paths_cannot_be_covered_by_a_sibling(self):
        first, *remaining = list(ALL_PHASES)
        reports = [
            {"shard_id": "first", "required_phases": [first], "paths": ["entry.py"],
             "report": {"investigation_status": "interrupted", "interruption_reason": "timeout"}},
            {"shard_id": "second", "required_phases": remaining, "paths": ["worker.py"],
             "report": {"investigation_status": "converged", "commit": "a",
                        "inspected_sources": {"target": ["entry.py", "worker.py"]},
                        "coverage": [{"phase": ph, "status": "checked"} for ph in ALL_PHASES]}},
        ]
        result = merge_shard_reports(reports, comparison=SimpleNamespace(mode="branch", paths=[], description={}))
        self.assertEqual(result["pr_sharding"]["unread_changed_paths"], ["entry.py"])
        self.assertEqual(result["pr_sharding"]["coverage_gaps"], [first])
        self.assertEqual(result["pr_sharding"]["shards"][0]["interruption_reason"], "timeout")
        self.assertEqual(result["pr_verdict"]["decision"], "NEEDS_DYNAMIC_VERIFY")
        self.assertEqual(result["investigation_status"], "partial")

    def test_counterevidence_and_distinct_configurations(self):
        a = issue()
        b = issue("refuted", phase="response_cleanup")
        c = issue(configuration="sync")
        for first, second in ((a, b), (b, a)):
            report = merge({"issues": [first]}, {"issues": [second, c]})
            self.assertEqual(len(report["issues"]), 2)
            pending = report["issues"][0]
            self.assertTrue(pending["requires_reconciliation"])
            self.assertEqual(pending["status"], "open")
            self.assertCountEqual([r["status"] for r in pending["contributors"]], ["open", "refuted"])

    def test_paraphrase_requires_independent_overlapping_locations(self):
        a = issue(question="若当前元数据缺少旧事件的请求映射，会丢弃完成通知吗？")
        b = issue("refuted", question="是否会因当前元数据缺少旧事件的请求映射而丢失通知？")
        self.assertEqual(len(merge({"issues": [a]}, {"issues": [b]})["issues"]), 2)
        for row in (a, b):
            row["evidence"].append({"repo": "upstream", "path": "manager.py", "start": 10, "end": 15})
        report = merge({"issues": [a]}, {"issues": [b]})
        self.assertEqual(report["issue_summary"]["open"], 1)
        self.assertEqual(len(report["issues"]), 1)
        self.assertTrue(report["issues"][0]["requires_reconciliation"])
