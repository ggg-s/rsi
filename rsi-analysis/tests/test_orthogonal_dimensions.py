"""Unit tests for orthogonal cross-cutting dimensions, collective asymmetry AST, and --symptom attribution gate."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from rsi_analysis.core.convergence import investigate
from rsi_analysis.core.lifecycle import ALL_PHASES, LIFECYCLE_PHASES, active_cross_cutting_phases
from rsi_analysis.core.prompts import build_investigation_prompt
from rsi_analysis.core.static_facts import extract_pr_static_facts
from rsi_analysis.inputs.paths import symptom_leads
from rsi_analysis.inputs.repository import Sources, open_repository


class _FakeRepo:
    def __init__(self, files: dict[str, str]):
        self._files = files
        self.files = tuple(files.keys())

    def _source_text(self, path: str) -> str:
        return self._files.get(path, "")


class _FakeComparison:
    def __init__(self, diffs: dict[str, list[str]]):
        self._diffs = diffs

    def read_change(self, path: str, offset: int = 0) -> dict:
        lines = self._diffs.get(path, [])
        return {"path": path, "offset": offset, "lines": lines, "total_lines": len(lines), "next_offset": None}


class _ScriptedModel:
    def __init__(self, replies: list[dict]):
        self._replies = list(replies)
        self.usage_totals = {}

    def respond(self, messages):
        if not self._replies:
            return json.dumps({"tool_calls": [], "updates": {}, "finish": None})
        return json.dumps(self._replies.pop(0), ensure_ascii=False)


class OrthogonalDimensionsTest(unittest.TestCase):
    def test_active_cross_cutting_phases_for_dp_graph_async_scenario(self) -> None:
        scenario = (
            "vllm serve /model --data-parallel-size 8 --async-scheduling "
            "--compilation-config '{\"cudagraph_mode\": \"FULL_DECODE_ONLY\"}' --speculative-config dspark"
        )
        dims = active_cross_cutting_phases(scenario=scenario)
        self.assertEqual(dims, ["cross_replica_sync", "execution_mode_parity", "async_step_handoff"])

    def test_active_cross_cutting_phases_empty_for_plain_single_card_scenario(self) -> None:
        dims = active_cross_cutting_phases(scenario="vllm serve /model --port 8000")
        self.assertEqual(dims, [])

    def test_collective_asymmetry_ast_detects_dynamic_branch_and_ignores_world_size_guard(self) -> None:
        src = (
            "def bad_step(num_tokens, x):\n"
            "    if num_tokens > 0:\n"
            "        dist.all_reduce(x)\n"
            "    return x\n"
            "def good_step(world_size, x):\n"
            "    if world_size > 1:\n"
            "        dist.all_reduce(x)\n"
            "    return x\n"
        )
        repo = _FakeRepo({"pkg/runner.py": src})
        comp = _FakeComparison({"pkg/runner.py": ["@@ -1,8 +1,8 @@", "+    if num_tokens > 0:"]})
        facts = extract_pr_static_facts(repo, comp, ["pkg/runner.py"])
        self.assertIn("collective_asymmetry_hazards", facts)
        funcs = [h["function"] for h in facts["collective_asymmetry_hazards"]]
        self.assertIn("bad_step", funcs)
        self.assertNotIn("good_step", funcs)

    def test_prompt_injects_cross_cutting_and_incident_directives(self) -> None:
        p = build_investigation_prompt(
            "BASE",
            investigation_mode="incident_attribution",
            scenario="--data-parallel-size 8",
            symptom="Rank 7 hangs in all_reduce",
            active_cross_cutting=["cross_replica_sync"],
        )
        self.assertIn("Orthogonal Cross-Cutting System Invariants Directive", p)
        self.assertIn("Incident Attribution Directive", p)

    def test_convergence_rejects_unexplained_symptom_and_empty_required_cc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "runner.py").write_text(
                "def step(num_tokens):\n"
                "    if num_tokens > 0:\n"
                "        all_reduce(num_tokens)\n"
                "    return num_tokens\n",
                encoding="utf-8",
            )
            with open_repository(root, kind="directory") as repo:
                sources = Sources(repo)
                read = repo.read_file("runner.py", 1, 4)
                rid = read["read_id"]
                ev = [{"read_id": rid, "start": 2, "end": 3}]
                active_phases = list(LIFECYCLE_PHASES) + ["cross_replica_sync"]
                cov_updates = [
                    {
                        "phase": p,
                        "status": "not_applicable",
                        "evidence": [] if p == "cross_replica_sync" else ev,
                        "observation": f"{p} checked",
                    }
                    for p in active_phases
                ]
                final_review = [{"phase": p, "observation": f"{p} done"} for p in active_phases]

                # Attempt 1: tries to finish with empty-evidence not_applicable on required cross_replica_sync
                # Attempt 2: fixes cross_replica_sync to checked, still missing explains_symptom
                # Attempt 3: finishes with symptom_resolution
                model = _ScriptedModel([
                    {
                        "updates": {"coverage": cov_updates, "issues": []},
                        "finish": {"coverage_review": final_review},
                    },
                    {
                        "updates": {
                            "coverage": [
                                {
                                    "phase": "cross_replica_sync",
                                    "status": "checked",
                                    "evidence": ev,
                                    "boundaries": ["active rank vs dummy_run"],
                                    "observation": "verified all_reduce parity",
                                }
                            ],
                            "issues": [],
                        },
                        "finish": {"coverage_review": final_review},
                    },
                    {
                        "updates": {},
                        "finish": {
                            "coverage_review": final_review,
                            "symptom_resolution": "Verified all_reduce path and confirmed no divergence in this toy fixture.",
                        },
                    },
                ])
                context = {
                    "scenario": "--data-parallel-size 8",
                    "symptom": "7 ranks run, 1 rank hangs in all_reduce",
                    "investigation_mode": "incident_attribution",
                    "scope": "target_snapshot",
                    "active_phases": active_phases,
                    "required_cross_cutting_phases": ["cross_replica_sync"],
                    "lifecycle_phases": {p: ALL_PHASES[p] for p in active_phases},
                    "changed_paths": ["runner.py"],
                }
                report = investigate(
                    sources,
                    model,
                    "SYS",
                    context,
                    lambda call: {"tool": call["tool"], "result": {}},
                    call_limit=5,
                )
                self.assertEqual(report["investigation_status"], "converged")
                # Should have taken all 3 calls because attempts 1 & 2 were rejected by the new hard gates
                self.assertEqual(report["model_rounds"], 3)
                self.assertEqual(len(report["coverage"]), len(active_phases))

    def test_symptom_leads_extracts_container_traceback_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "vllm_ascend" / "worker").mkdir(parents=True)
            (root / "vllm_ascend" / "worker" / "model_runner.py").write_text("x = 1\n", encoding="utf-8")
            with open_repository(root, kind="directory") as repo:
                sources = Sources(repo)
                log = (
                    'Traceback (most recent call last):\n'
                    '  File "/workspace/vllm_ascend/worker/model_runner.py", line 42, in execute_model\n'
                    'RuntimeError: HCCL timeout\n'
                )
                leads = symptom_leads(sources, log)
                self.assertEqual(len(leads), 1)
                self.assertEqual(leads[0]["path"], "vllm_ascend/worker/model_runner.py")
                self.assertEqual(leads[0]["line"], 42)


if __name__ == "__main__":
    unittest.main()
