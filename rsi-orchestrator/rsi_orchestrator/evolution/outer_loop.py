#!/usr/bin/env python3
"""Evaluate development candidates, then stage or conduct one independent release review."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from rsi_orchestrator.paths_util import METHODS_BASE, PROJECT_DIR, RESOURCES_DIR
from typing import Callable

from . import framework, safeguards as guard
from rsi_orchestrator.evolution.benchmark_suite import run_suite_batch
from rsi_orchestrator.evolution.self_iterate import run_autonomous_evolution

HERE = PROJECT_DIR


def _check_antigravity_quota() -> dict | None:
    """Query `agy usage` and return remaining percentages for Gemini models, or None if unavailable."""
    gemini_bin = os.path.expanduser("~/.gemini/bin/agy")
    exe = shutil.which("agy") or shutil.which("antigravity") or (gemini_bin if os.path.exists(gemini_bin) else None)
    if not exe:
        return None
    try:
        proc = subprocess.run([exe, "usage"], capture_output=True, text=True, timeout=30)
        if proc.returncode != 0:
            return None
        text = (proc.stdout or "") + "\n" + (proc.stderr or "")
        m_week = re.search(r"Gemini Models\s+Weekly Limit Remaining\s+(\d+)%", text)
        m_5h = re.search(r"Gemini Models\s+Five Hour Limit Remaining\s+(\d+)%", text)
        if not m_week and not m_5h:
            return None
        return {
            "weekly_remaining_pct": int(m_week.group(1)) if m_week else None,
            "five_hour_remaining_pct": int(m_5h.group(1)) if m_5h else None,
        }
    except (OSError, subprocess.SubprocessError):
        return None


def _build_failure_cases(
    scorecard: dict,
    *,
    target_recall: float,
    prior_rejections: list[dict],
    runs_dir: Path | None = None,
) -> list[dict]:
    cases: list[dict] = []
    for c in scorecard.get("cases") or []:
        outcome = c.get("outcome")
        if outcome in ("MISS", "PARTIAL_OTHER_DEFECT", "PARTIAL_DEFECT_HIT", "FALSE_POSITIVE"):
            cid = str(c.get("case_id") or "")
            entry: dict = {
                "case_id": cid,
                "kind": c.get("kind"),
                "outcome": outcome,
                "expected": c.get("expected_decision"),
                "actual": c.get("actual_decision"),
                "rounds": c.get("rounds"),
                "controller_errors": c.get("controller_errors"),
            }
            if c.get("operation"):
                entry.update(operation=c["operation"], comparison=c["comparison"])
            mj = c.get("mechanism_judge")
            if isinstance(mj, dict) and mj:
                entry["mechanism_judge"] = {
                    "verdict": mj.get("verdict"),
                    "reason": str(mj.get("reason") or "")[:240],
                }
            if runs_dir is not None and cid:
                rep_p = runs_dir / f"{cid}_report.json"
                if rep_p.is_file():
                    try:
                        rep = json.loads(rep_p.read_text(encoding="utf-8"))
                        issues = rep.get("issues") or []
                        entry["static_supported_count"] = sum(
                            1 for i in issues if isinstance(i, dict) and i.get("status") == "supported" and not i.get("probe_category")
                        )
                        entry["static_blocked_count"] = sum(
                            1 for i in issues if isinstance(i, dict) and i.get("status") == "blocked"
                        )
                    except (OSError, ValueError):
                        pass
                rs_p = runs_dir / "repro" / cid / "repro_summary.json"
                if rs_p.is_file():
                    try:
                        rs = json.loads(rs_p.read_text(encoding="utf-8"))
                        entry["repro_diagnostics"] = [
                            {
                                "issue_id": r.get("issue_id"),
                                "route": r.get("route"),
                                "verdict": r.get("verdict"),
                                "note": str(r.get("note") or "")[:180],
                            }
                            for r in (rs.get("results") or [])[:6]
                        ]
                    except (OSError, ValueError):
                        pass
            cases.append(entry)
    cases.append({
        "goal_status": {
            "target_recall": target_recall,
            "current_recall": float(scorecard.get("recall") or 0.0),
            "recall_gap": round(max(0.0, target_recall - float(scorecard.get("recall") or 0.0)), 4),
            "false_positives": int(scorecard.get("false_positives") or 0),
        }
    })
    if prior_rejections:
        cases.append({"prior_gate_rejections": prior_rejections[-3:]})
    return cases


def run_goal_driven_outer_loop(
    *,
    suite_path: Path,
    holdout_suite: Path | None = None,
    work_dir: Path,
    target_recall: float = 0.95,
    max_generations: int = 8,
    max_consecutive_rejects: int = 3,
    repo_root: Path = HERE.parent,
    methods_base: Path = METHODS_BASE,
    methods_store: Path = RESOURCES_DIR / "learned_methods.json",
    log_path: Path = RESOURCES_DIR / "iteration_log.jsonl",
    provider: str = "antigravity",
    model: str = "gemini-4-neon-medium",
    reasoning_effort: str | None = None,
    workers: int = 4,
    verify_mock: bool = False,
    active_mock_probe: bool = False,
    remote_mock: str | None = None,
    remote_workspace_host: str = "/root/gq_workspace",
    remote_workspace_container: str = "/workspace",
    run_tests: bool = True,
    llm_judge: bool = False,
    upstream: Path | None = None,
    min_weekly_quota_pct: int = 0,
    min_5h_quota_pct: int = 0,
    # Injectable hooks for deterministic unit testing
    suite_runner: Callable[[Path, Path, Path | None], dict] | None = None,
    decider=None,
    rule_proposer=None,
    code_proposer=None,
) -> dict:
    """Autonomously iterate across generations until recall >= target_recall with 0 FP or safety cap."""
    work_dir.mkdir(parents=True, exist_ok=True)
    workflow = framework.flow_context(repo_root)
    (work_dir / "workflow.json").write_text(json.dumps(workflow, indent=2) + "\n", encoding="utf-8")
    generations: list[dict] = []
    prior_rejections: list[dict] = []
    consecutive_rejects = 0
    promoted_generations: list[int] = []
    goal_achieved = False
    stop_reason = "max_generations_reached"
    current_eval: dict | None = None
    current_baseline_runs_dir: Path | None = None

    review = None
    if holdout_suite and suite_runner is None and run_tests and not (remote_mock or verify_mock or active_mock_probe or llm_judge):
        review = guard.IndependentReview(suite_path, holdout_suite, repo_root, methods_store,
                                         provider=provider, model=model, workers=workers,
                                         upstream=upstream, reasoning_effort=reasoning_effort)
    expected_case_ids: list[str] = []
    if suite_runner is None:
        suite = json.loads(suite_path.read_text(encoding="utf-8"))
        expected_case_ids = sorted(
            case["id"]
            for pool in ("regression_pool", "rolling_blind_pool")
            for case in suite.get(pool, [])
        )
        if not expected_case_ids or len(set(expected_case_ids)) != len(expected_case_ids):
            raise ValueError("Benchmark suite must have non-empty, unique case IDs")

        guard.record_development(methods_store, guard.suite_cases(suite))

    def _eval(store: Path, out_d: Path, patch_p: Path | None) -> dict:
        if suite_runner is not None:
            return suite_runner(store, out_d, patch_p)
        if out_d.exists() and any(out_d.iterdir()):
            raise ValueError("Use a fresh outer-loop work directory for independent evaluation")
        with guard.analysis_copy(repo_root, patch_p) as source:
            result = run_suite_batch(
                suite_path,
                out_dir=out_d,
                provider=provider,
                model=model,
                reasoning_effort=reasoning_effort,
                workers=workers,
                methods_store=store,
                verify_mock=verify_mock,
                active_mock_probe=active_mock_probe,
                remote_mock=remote_mock,
                remote_workspace_host=remote_workspace_host,
                remote_workspace_container=remote_workspace_container,
                analysis_main=source / "main.py",
                llm_judge=llm_judge,
                upstream=upstream,
            )
        progress = result["progress"]
        if progress["failed"] or progress["skipped_cached"] or progress["completed"] != len(expected_case_ids):
            raise RuntimeError("Incomplete or cached development benchmark")

        graded_case_ids = sorted(case["case_id"] for case in result["scorecard"]["cases"])
        if graded_case_ids != expected_case_ids:
            raise RuntimeError(
                f"Incomplete benchmark in {out_d}: expected {len(expected_case_ids)} "
                f"distinct cases, graded {len(graded_case_ids)} entries"
            )
        return {"scorecard": result["scorecard"], "diagnosis": result["diagnosis"]}

    for gen_idx in range(1, max(1, max_generations) + 1):
        if provider == "antigravity" and suite_runner is None and (min_weekly_quota_pct > 0 or min_5h_quota_pct > 0):
            quota = _check_antigravity_quota()
            if quota is not None:
                wk = quota.get("weekly_remaining_pct")
                fh = quota.get("five_hour_remaining_pct")
                print(f"[outer_loop] quota check before gen {gen_idx}: weekly={wk}% 5h={fh}% (floors: weekly>={min_weekly_quota_pct}%, 5h>={min_5h_quota_pct}%)", file=sys.stderr, flush=True)
                if wk is not None and min_weekly_quota_pct > 0 and wk < min_weekly_quota_pct:
                    stop_reason = f"quota_safety_floor_weekly_{wk}pct"
                    break
                if fh is not None and min_5h_quota_pct > 0 and fh < min_5h_quota_pct:
                    stop_reason = f"quota_safety_floor_5h_{fh}pct"
                    break

        gen_dir = work_dir / f"gen_{gen_idx}"
        gen_dir.mkdir(parents=True, exist_ok=True)

        if current_eval is None:
            print(f"[outer_loop] gen {gen_idx}/{max_generations}: evaluating current baseline", file=sys.stderr, flush=True)
            current_baseline_runs_dir = gen_dir / "baseline_runs"
            current_eval = _eval(methods_store, current_baseline_runs_dir, None)

        base_sc = current_eval["scorecard"]
        base_diag = current_eval.get("diagnosis") or {}
        cur_recall = float(base_sc.get("recall") or 0.0)
        cur_fp = int(base_sc.get("false_positives") or 0)

        gen_rec: dict = {
            "generation_attempt": gen_idx,
            "baseline_recall": cur_recall,
            "baseline_false_positives": cur_fp,
            "evolution": None,
        }

        if cur_recall >= target_recall and cur_fp == 0 and all(
                (not c.get("operation") or c.get("hit")) and
                c.get("investigation_status") == "converged" and c.get("review_status", "complete") == "complete" and
                not c.get("critic_incomplete") and not c.get("snapshot_mismatch") and
                c.get("actual_decision") in ("APPROVE", "REQUEST_CHANGES") for c in base_sc.get("cases", [])):
            goal_achieved = True
            stop_reason = "target_recall_achieved"
            generations.append(gen_rec)
            break

        failure_cases = _build_failure_cases(
            base_sc,
            target_recall=target_recall,
            prior_rejections=prior_rejections,
            runs_dir=current_baseline_runs_dir,
        )

        cand_eval_holder: dict[str, dict] = {}

        def _candidate_evaluator(cand_store: Path, patch_p: Path | None) -> dict:
            ev = _eval(cand_store, gen_dir / "candidate_runs", patch_p)
            cand_eval_holder["eval"] = ev
            return ev["scorecard"]

        evo = run_autonomous_evolution(
            repo_root=repo_root,
            methods_base=methods_base,
            current_store=methods_store,
            work_dir=gen_dir / "evo",
            baseline_suite=base_sc,
            diagnosis=base_diag,
            failure_cases=failure_cases,
            decider=decider,
            rule_proposer=rule_proposer,
            code_proposer=code_proposer,
            candidate_evaluator=_candidate_evaluator,
            provider=provider,
            model_name=model,
            run_tests=run_tests,
            promote=True,
            review=review,
            log_path=log_path,
        )
        gen_rec["evolution"] = evo
        generations.append(gen_rec)

        strategy = (evo.get("decision") or {}).get("strategy")
        if strategy in ("NO_OP", "DYNAMIC_VERIFY_FIRST"):
            stop_reason = f"llm_decided_{str(strategy).lower()}"
            break

        if evo.get("promoted"):
            consecutive_rejects = 0
            gate_gen = (evo.get("gate") or {}).get("generation")
            if gate_gen is not None:
                promoted_generations.append(int(gate_gen))
            current_eval = cand_eval_holder["eval"]
            new_sc = current_eval["scorecard"]
            goal_achieved = float(new_sc.get("recall") or 0.0) >= target_recall and not new_sc["false_positives"]
            stop_reason = "target_recall_achieved" if goal_achieved else "promoted_after_holdout"
            break
        elif review and review.used:
            stop_reason = "holdout_rejected"
            break
        elif evo.get("staged"):
            stop_reason = "staged_candidate_for_holdout"
            break
        else:
            consecutive_rejects += 1
            prior_rejections.append({
                "attempt": gen_idx,
                "strategy": strategy,
                "reasons": evo.get("reasons") or (evo.get("gate") or {}).get("reasons") or (evo.get("code_evolution") or {}).get("reasons") or ["not_promoted"],
            })
            if consecutive_rejects >= max(1, max_consecutive_rejects):
                stop_reason = "max_consecutive_rejects_reached"
                break

        # Persist rolling summary after every generation
        (work_dir / "outer_loop_summary.json").write_text(
            json.dumps({
                "target_recall": target_recall,
                "goal_achieved": goal_achieved,
                "stop_reason": stop_reason,
                "generations_attempted": len(generations),
                "promoted_generations": promoted_generations,
                "generations": generations,
            }, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    final_sc = (current_eval or {}).get("scorecard") or {}
    summary = {
        "suite": str(suite_path),
        "target_recall": target_recall,
        "final_recall": float(final_sc.get("recall") or 0.0),
        "final_false_positives": int(final_sc.get("false_positives") or 0),
        "goal_achieved": goal_achieved,
        "stop_reason": stop_reason,
        "generations_attempted": len(generations),
        "promoted_generations": promoted_generations,
        "generations": generations,
    }
    (work_dir / "outer_loop_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Autonomous goal-driven outer-loop RSI driver (target recall -> 95%+)")
    parser.add_argument("--suite", type=Path, required=True, help="Benchmark suite JSON (e.g. suite_100pr.json)")
    parser.add_argument("--holdout-suite", type=Path, help="Independent pinned release suite. Without it only stage candidates.")
    parser.add_argument("--work-dir", type=Path, required=True, help="Output workspace for generation artifacts")
    parser.add_argument("--target-recall", type=float, default=0.95, help="Target recall goal (default: 0.95)")
    parser.add_argument("--max-generations", type=int, default=8)
    parser.add_argument("--max-consecutive-rejects", type=int, default=3)
    parser.add_argument("--repo-root", type=Path, default=HERE.parent)
    parser.add_argument("--methods-base", type=Path, default=METHODS_BASE)
    parser.add_argument("--methods-store", type=Path, default=RESOURCES_DIR / "learned_methods.json")
    parser.add_argument("--log", type=Path, default=RESOURCES_DIR / "iteration_log.jsonl")
    parser.add_argument("--provider", choices=("antigravity", "codex", "chat"), default="antigravity")
    parser.add_argument("--model", default="gemini-4-neon-medium")
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high", "xhigh", "max", "ultra"), default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify-mock", action="store_true", help="Enable auto_repro dynamic mock verification per PR")
    parser.add_argument("--active-mock-probe", action="store_true", help="Enable Mock-First active probing on high-risk PR diffs even when static review emitted APPROVE")
    parser.add_argument("--remote-mock", help="Remote SSH[:container] for rsi-mock (e.g. server182:gq-vllm-backup)")
    parser.add_argument("--remote-workspace-host", default="/root/gq_workspace")
    parser.add_argument("--remote-workspace-container", default="/workspace")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--llm-judge", action="store_true", help="Enable frozen offline LLM mechanism-consistency judge against local git Fix PR diff")
    parser.add_argument("--upstream", type=Path, help="Optional local upstream repository (e.g. sources/vllm) for joint_runtime base-class verification")
    parser.add_argument("--min-weekly-quota", type=int, default=20, help="Stop cleanly before starting a new generation if Antigravity weekly quota falls below this %% (0 to disable, default: 20)")
    parser.add_argument("--min-5h-quota", type=int, default=10, help="Stop cleanly before starting a new generation if Antigravity 5h quota falls below this %% (0 to disable, default: 10)")
    args = parser.parse_args(argv)

    summary = run_goal_driven_outer_loop(
        suite_path=args.suite,
        holdout_suite=args.holdout_suite,
        work_dir=args.work_dir,
        target_recall=args.target_recall,
        max_generations=args.max_generations,
        max_consecutive_rejects=args.max_consecutive_rejects,
        repo_root=args.repo_root,
        methods_base=args.methods_base,
        methods_store=args.methods_store,
        log_path=args.log,
        provider=args.provider,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        workers=args.workers,
        verify_mock=args.verify_mock,
        active_mock_probe=args.active_mock_probe,
        remote_mock=args.remote_mock,
        remote_workspace_host=args.remote_workspace_host,
        remote_workspace_container=args.remote_workspace_container,
        run_tests=not args.skip_tests,
        llm_judge=args.llm_judge,
        upstream=args.upstream,
        min_weekly_quota_pct=args.min_weekly_quota,
        min_5h_quota_pct=args.min_5h_quota,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["goal_achieved"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
