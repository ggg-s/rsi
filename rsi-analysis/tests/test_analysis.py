"""Exercise snapshot navigation, version comparison and source-backed repair output."""

import sys
from pathlib import Path
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from rsi_analysis.cli.main import finish, run_tool
from rsi_analysis.inputs.paths import contract_leads, initial_reads
from rsi_analysis.inputs.repository import Comparison, Repository, Sources


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.git("init", "-q")
        self.git("config", "user.email", "test@localhost")
        self.git("config", "user.name", "Test")
        self.write_version("return rows[seq_len - 1]", "shared")
        self.git("checkout", "-q", "-b", "older")
        self.write_version("return rows[:seq_len][-1]", "old-release")
        self.git("checkout", "-q", "--detach", "shared")
        self.write_version("return rows[-1]", "new-release")
        self.target = Repository(self.path, "new-release")

    def git(self, *args):
        return subprocess.check_output(["git", "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgSign=false",
                                        "-C", str(self.path), *args]).decode().strip()

    def write_version(self, body, tag):
        (self.path / "decode.py").write_text("def decode(rows, seq_len):\n    " + body + "\n")
        self.git("add", "decode.py")
        self.git("commit", "-qm", tag)
        self.git("tag", tag)

    def test_single_snapshot_has_contract_leads_without_async_code(self):
        leads = contract_leads(self.target)
        hits = leads["producer_consumer"]
        self.assertEqual((hits[0]["path"], hits[0]["line"]), ("decode.py", 1))
        self.assertEqual(initial_reads(self.target, [], leads)[0]["lines"][-1], "    return rows[-1]")
        result = run_tool({"tool": "read_file", "args": {"repo": "baseline", "path": "decode.py", "start": 1, "end": 2}},
                          Sources(self.target))
        self.assertIn("tool_error", result)

    def test_search_limits_without_git_grep_max_count(self):
        special_name = "part (special) [10].py" if os.name == "nt" else "part:new\nname.py"
        paths = [f"part-{i:02}.py" for i in range(10)] + [special_name]
        for path in paths:
            (self.path / path).write_text("tokenizer\ntoken = 1\ntoken = 2\ntoken = 3\ntoken = 4\n")
        self.git("add", "--", *paths)
        self.git("commit", "-qm", "Repeated search hits")
        repo = Repository(self.path, "HEAD")
        repo._grep_has_max_count = False

        found = repo.search_code("token")
        self.assertTrue(found["truncated"])
        self.assertEqual([(hit["path"], hit["line"]) for hit in found["matches"]],
                         [(path, line) for path in sorted(paths)[:10] for line in (1, 2, 3)])
        scoped = repo.find_references("token", prefix=paths[-1])
        self.assertFalse(scoped["truncated"])
        self.assertEqual([hit["line"] for hit in scoped["matches"]], [2, 3, 4])
        self.assertEqual(repo.search_code("absent"), {"matches": [], "truncated": False})

    def test_divergent_release_and_branch_compare_different_versions(self):
        for direct, label, removed in ((True, "old-release", "rows[:seq_len][-1]"), (False, "shared", "rows[seq_len - 1]")):
            with self.subTest(direct=direct):
                comparison = Comparison(self.target, "old-release", previous_release=direct)
                self.assertEqual(comparison.baseline.commit, self.git("rev-parse", label))
                self.assertEqual(comparison.list_changes("decode")["changed_paths"], ["decode.py"])
                self.assertEqual(comparison.list_changes("decode", offset=40)["changed_paths"], [])
                lines = comparison.read_change("decode.py")["lines"]
                self.assertIn("-    return " + removed, lines)
                self.assertIn("+    return rows[-1]", lines)

    def test_report_requires_supported_risk_and_current_repair_site(self):
        comparison = Comparison(self.target, "old-release", previous_release=True)
        sources = Sources(self.target, baseline=comparison.baseline)
        def cite(repo):
            read = repo.read_file("decode.py", 1, 2)
            return {"read_id": read["read_id"], "start": 2, "end": 2}
        head, old = cite(self.target), cite(comparison.baseline)
        lifecycle = {"stages": [{"id": "S5", "status": "mapped", "phase": "decode"}]}
        method = {"method_id": "producer_consumer", "outcome": "risk_supported", "question": "Which row?",
                  "observation": "Reads last physical row", "countercheck": "No length adjustment"}
        review = {"stage_id": "S5", "methods": [method], "summary": "Read padded decode", "evidence": [head]}
        finding = {
            "stage_id": "S5", "method_ids": ["producer_consumer"], "title": "Padding read",
            "resource": "rows", "invariant": "read last valid row", "configuration": "padded batch",
            "impact": "wrong output", "trigger": {"entrypoint": "decode", "evidence": head},
            "events": [{"actor": "runner", "action": step, "evidence": head} for step in ("receive rows", "index rows")],
            "guard_checks": [{"observation": "length unused", "evidence": head}],
            "repair": {"site": head, "anchor": "return rows[-1]", "change": "index by valid length", "rationale": "skip padding", "preserve": "keep shape"},
            "baseline_evidence": old,
            "validation": {"scenario": "padded input", "observation": "row index", "expected": "last valid row"},
            "call_chain": {"resource": "rows", "configuration": "padded decode", "edges": {
                edge: {"identity": "rows and seq_len", "observation": "local expression uses physical last row",
                       "evidence": head, "anchor": "return rows[-1]"}
                for edge in ("activation", "producer", "handoff", "consumer", "guard")
            }},
        }
        def report():
            return finish(sources, lifecycle, [], [{"id": "producer_consumer"}], [finding], [], [review])
        actual = report()["findings"][0]
        self.assertEqual(actual["repair"]["site"]["code"].strip(), "return rows[-1]")
        self.assertEqual(actual["baseline_evidence"]["commit"], comparison.baseline.commit)
        self.assertEqual(actual["status"], "runtime_unverified")
        finding["repair"]["site"] = old
        with self.assertRaisesRegex(ValueError, "Current behavior"):
            report()
        finding["repair"]["site"] = head
        finding["repair"]["anchor"] = "return rows[0]"
        with self.assertRaisesRegex(ValueError, "Repair anchor"):
            report()
        finding["repair"]["anchor"] = "return rows[-1]"
        method["outcome"] = "risk_refuted"
        with self.assertRaisesRegex(ValueError, "supporting method"):
            report()
