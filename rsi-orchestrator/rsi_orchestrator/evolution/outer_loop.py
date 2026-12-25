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

from .proposals import add_strategy_arguments

from . import framework, pr_diff_eval, safeguards as guard
from .inner_loop import WORKING_METHODS_DEFAULT, merge_official_and_working_stores
from rsi_orchestrator.evolution.benchmark_suite import run_suite_batch
from rsi_orchestrator.evolution.self_iterate import diagnose_runs, evaluate_gate, run_autonomous_evolution

HERE = PROJECT_DIR


def _check_antigravity_quota() -> dict | None:
    """Query `agy usage` and return remaining percentages for Gemini models, or None if unavailable."""
    gemini_bin = os.path.expanduser("~/.gemini/bin/agy")
    exe = shutil.which("agy") or shutil.which("antigravity") or (gemini_bin if os.path.exists(gemini_bin) else None)
    if not exe:
        return None
    try:
        proc = subprocess.run(
            [exe, "usage"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30
        )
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
        if outcome in (
            "MISS",
            "PARTIAL_OTHER_DEFECT",
            "PARTIAL_DEFECT_HIT",
            "FALSE_POSITIVE",
            "SEMANTIC_ONLY",
            "NEEDS_VERIFY",
            "FP",
            "ERROR",
        ):
            cid = str(c.get("case_id") or c.get("id") or "")
            label = c.get("label")
            expected_dec = c.get("expected_decision") or (
                "REQUEST_CHANGES" if label == "positive" else ("APPROVE" if label == "negative" else None)
            )
            entry: dict = {
                "case_id": cid,
                "kind": c.get("kind") or label,
                "outcome": outcome,
                "expected": expected_dec,
                "actual": c.get("actual_decision"),
                "rounds": c.get("rounds"),
                "controller_errors": c.get("controller_errors"),
            }
            if c.get("strict_gates"):
                entry["strict_gates"] = c["strict_gates"]
            if c.get("operation"):
                entry.update(operation=c["operation"], comparison=c["comparison"])
            mj = c.get("mechanism_judge") or c.get("judge")
            if isinstance(mj, dict) and mj:
                entry["mechanism_judge"] = {
                    "verdict": mj.get("verdict"),
                    "reason": str(mj.get("reason") or "")[:240],
                }
            if runs_dir is not None and cid:
                rep_candidates = [
                    runs_dir / f"{cid}_report.json",
                    runs_dir / "cases" / cid / "report.json",
                ]
                rep_p = next((p for p in rep_candidates if p.is_file()), None)
                if rep_p is not None:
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
                rs_candidates = [
                    runs_dir / "repro" / cid / "repro_summary.json",
                    runs_dir / "cases" / cid / "repro" / "repro_summary.json",
                ]
                rs_p = next((p for p in rs_candidates if p.is_file()), None)
                if rs_p is not None:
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
    strategy_provider: str | None = None,
    strategy_model: str | None = None,
    strategy_reasoning_effort: str | None = None,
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
    working_store: Path | None = None,
    eval_only: bool = False,
    executor: str = "auto",
    judge_provider: str | None = None,
    judge_model: str | None = None,
    clean_cache_root: Path = pr_diff_eval.DEFAULT_CLEAN_CACHE,
    full_cache_root: Path = pr_diff_eval.DEFAULT_FULL_CACHE,
    no_extra_audit: bool = False,
    case_ids: str = "",
    baseline_scorecard: Path | None = None,
    max_turns: int = 0,
    screen_failures_first: bool = False,
    screen_max_cases: int = 8,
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

    is_eval_only = eval_only or max_generations == 0
    is_pr_diff_suite = False
    expected_case_ids: list[str] = []
    if suite_runner is None:
        suite = json.loads(suite_path.read_text(encoding="utf-8"))
        if isinstance(suite.get("cases"), list) and suite["cases"] and "intro_sha" in suite["cases"][0]:
            is_pr_diff_suite = True
            expected_case_ids = sorted(c["id"] for c in suite["cases"])
        else:
            expected_case_ids = sorted(
                case["id"]
                for pool in ("regression_pool", "rolling_blind_pool")
                for case in suite.get(pool, [])
            )
            if not expected_case_ids or len(set(expected_case_ids)) != len(expected_case_ids):
                raise ValueError("Benchmark suite must have non-empty, unique case IDs")
            if not is_eval_only:
                guard.record_development(methods_store, guard.suite_cases(suite))

    review = None
    if (
        not is_eval_only
        and not is_pr_diff_suite
        and holdout_suite
        and suite_runner is None
        and run_tests
        and not (remote_mock or verify_mock or active_mock_probe or llm_judge)
    ):
        review = guard.IndependentReview(suite_path, holdout_suite, repo_root, methods_store,
                                         provider=provider, model=model, workers=workers,
                                         upstream=upstream, reasoning_effort=reasoning_effort)

    def _eval(store: Path, out_d: Path, patch_p: Path | None, *, case_ids_override: str | None = None) -> dict:
        if suite_runner is not None:
            return suite_runner(store, out_d, patch_p)
        if out_d.exists() and any(out_d.iterdir()):
            raise ValueError("Use a fresh outer-loop work directory for independent evaluation")
        eff_case_ids = case_ids_override if case_ids_override is not None else case_ids
        with guard.analysis_copy(repo_root, patch_p) as source:
            if is_pr_diff_suite:
                sc = pr_diff_eval.run_pr_diff_suite(
                    suite_path=suite_path,
                    out_dir=out_d,
                    provider=provider,
                    model=model,
                    reasoning_effort=reasoning_effort,
                    methods_store=store,
                    judge_provider=judge_provider,
                    judge_model=judge_model,
                    workers=workers,
                    max_turns=max_turns,
                    clean_cache_root=clean_cache_root,
                    full_cache_root=full_cache_root,
                    upstream_vllm=upstream,
                    no_extra_audit=no_extra_audit,
                    case_ids=eff_case_ids,
                    baseline_scorecard=baseline_scorecard,
                    verify_mock=verify_mock,
                    executor=executor,
                    remote_mock=remote_mock,
                    analysis_main=source / "main.py",
                )
                pr_reports = sorted((out_d / "cases").glob("*/report.json")) if (out_d / "cases").is_dir() else []
                diag = diagnose_runs(pr_reports, suite_scorecard=sc) if pr_reports else {}
                return {"scorecard": sc, "diagnosis": diag}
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

    def _goal_met(card: dict) -> bool:
        if float(card.get("recall") or 0) < target_recall or card.get("false_positives"):
            return False
        if is_pr_diff_suite:
            return all(card.get(k) is True for k in ("complete_selection", "complete_full_run", "reviews_complete"))
        return all(
            (not c.get("operation") or c.get("hit"))
            and c.get("investigation_status") == "converged"
            and c.get("review_status", "complete") == "complete"
            and not c.get("critic_incomplete")
            and not c.get("snapshot_mismatch")
            and c.get("actual_decision") in ("APPROVE", "REQUEST_CHANGES")
            for c in card.get("cases", [])
        )

    if is_eval_only:
        eval_store = methods_store
        if working_store is not None and working_store.is_file():
            _, eval_store = merge_official_and_working_stores(
                methods_store, working_store, work_dir / "active_methods.json"
            )
        eval_out = work_dir / "eval_runs"
        current_eval = _eval(eval_store, eval_out, None)
        final_sc = current_eval["scorecard"]
        complete = not is_pr_diff_suite or final_sc.get("complete_selection") is True
        summary = {
            "suite": str(suite_path),
            "eval_only": True,
            "verify_mock": verify_mock,
            "target_recall": target_recall,
            "final_recall": float(final_sc.get("recall") or 0.0),
            "final_false_positives": int(final_sc.get("false_positives") or 0),
            **({"core_metrics": final_sc["core_metrics"]} if "core_metrics" in final_sc else {}),
            "goal_achieved": _goal_met(final_sc),
            "stop_reason": "eval_only_completed" if complete else "eval_only_incomplete",
            "scorecard_path": str(eval_out / "scorecard.json"),
            "generations_attempted": 0,
            "promoted_generations": [],
            "generations": [],
        }
        (work_dir / "outer_loop_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return summary

    working_pool_audit: dict | None = None
    if working_store is not None and working_store.is_file():
        working_entries = json.loads(working_store.read_text(encoding="utf-8"))
        if isinstance(working_entries, list) and working_entries:
            audit_dir = work_dir / "working_pool_audit"
            audit_dir.mkdir(parents=True, exist_ok=True)
            _, merged_working_path = merge_official_and_working_stores(
                methods_store, working_store, audit_dir / "merged_working_methods.json"
            )
            current_baseline_runs_dir = audit_dir / "official_baseline_runs"
            current_eval = _eval(methods_store, current_baseline_runs_dir, None)
            working_eval = _eval(merged_working_path, audit_dir / "working_candidate_runs", None)
            off_sc = current_eval["scorecard"]
            wrk_sc = working_eval["scorecard"]
            off_rec, wrk_rec = float(off_sc.get("recall") or 0.0), float(wrk_sc.get("recall") or 0.0)
            off_fp, wrk_fp = int(off_sc.get("false_positives") or 0), int(wrk_sc.get("false_positives") or 0)

            # Don't clear a pool that changed while its snapshot was being evaluated.
            def clear_audited_pool():
                if json.loads(working_store.read_text(encoding="utf-8")) == working_entries:
                    working_store.write_text("[]\n", encoding="utf-8")

            try:
                if any(sc.get("complete_selection") is False or sc.get("reviews_complete") is False
                       for sc in (off_sc, wrk_sc)):
                    raise ValueError("Incomplete working pool evaluation")
                if off_sc.get("cases") or wrk_sc.get("cases"):
                    gain = guard.check_retention(off_sc, wrk_sc)
                else:
                    gain = wrk_rec > off_rec
                if wrk_fp > off_fp or wrk_rec < off_rec:
                    raise guard.CapabilityRegression("Recall or false positives regressed")
            except guard.CapabilityRegression as exc:
                clear_audited_pool()
                working_pool_audit = {
                    "status": "pruned_on_regression", "reasons": [str(exc)],
                    "official_recall": off_rec, "working_recall": wrk_rec,
                    "official_fp": off_fp, "working_fp": wrk_fp,
                }
            except ValueError as exc:
                working_pool_audit = {"status": "deferred", "reasons": [str(exc)]}
            else:
                if not gain or wrk_fp:
                    working_pool_audit = {"status": "neutral_retained", "recall": wrk_rec}

            if working_pool_audit is None:
                gate_res = evaluate_gate(
                    methods_base,
                    methods_store,
                    merged_working_path,
                    baseline_suite=off_sc,
                    candidate_suite=wrk_sc,
                    repo_root=repo_root,
                    run_tests=run_tests,
                    promote=bool(review is not None),
                    review=review,
                    log_path=log_path,
                )
                if gate_res["decision"] == "promoted":
                    clear_audited_pool()
                    current_eval = working_eval
                    if gate_res.get("generation") is not None:
                        promoted_generations.append(int(gate_res["generation"]))
                    working_pool_audit = {"status": "promoted_to_official", "recall": wrk_rec}
                elif gate_res.get("passed"):
                    staged_w = audit_dir / "staged_candidate"
                    staged_w.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(merged_working_path, staged_w / "learned_methods.json")
                    working_pool_audit = {
                        "status": "staged_for_holdout",
                        "recall": wrk_rec,
                        "staged_dir": str(staged_w),
                    }
                else:
                    working_pool_audit = {"status": "deferred", "reasons": gate_res["reasons"]}

    uses_antigravity = provider == "antigravity" or (strategy_provider == "antigravity" and decider is None)
    for gen_idx in range(1, max(1, max_generations) + 1):
        # The working pool may already have spent this run's one independent review.
        if review is not None and review.used:
            goal_achieved = bool(promoted_generations) and _goal_met(current_eval["scorecard"])
            stop_reason = "promoted_after_holdout" if promoted_generations else "holdout_rejected"
            break
        if uses_antigravity and suite_runner is None and (min_weekly_quota_pct > 0 or min_5h_quota_pct > 0):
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

        if _goal_met(base_sc):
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
            if (
                screen_failures_first
                and is_pr_diff_suite
                and suite_runner is None
                and failure_cases
                and screen_max_cases > 0
            ):
                screen_ids = [
                    str(c["case_id"])
                    for c in failure_cases
                    if c.get("case_id") and c.get("outcome") in ("MISS", "NEEDS_VERIFY", "SEMANTIC_ONLY", "ERROR")
                ][:screen_max_cases]
                if 0 < len(screen_ids) < len(expected_case_ids):
                    print(
                        f"[outer_loop] gen {gen_idx}: fast-screening {len(screen_ids)} failed cases first: {screen_ids}",
                        flush=True,
                    )
                    scr_ev = _eval(
                        cand_store,
                        gen_dir / "screen_runs",
                        patch_p,
                        case_ids_override=",".join(screen_ids),
                    )
                    scr_sc = scr_ev["scorecard"]
                    scr_hits = sum(
                        1 for c in (scr_sc.get("cases") or []) if c.get("outcome") == "STRICT_HIT"
                    )
                    if scr_hits == 0:
                        print(
                            f"[outer_loop] gen {gen_idx}: fast-screen recovered 0/{len(screen_ids)} failed cases; skipping full suite.",
                            flush=True,
                        )
                        rejected_sc = {
                            **scr_sc,
                            "recall": 0.0,
                            "fast_screen_rejected": True,
                            "screen_case_ids": screen_ids,
                        }
                        cand_eval_holder["eval"] = {"scorecard": rejected_sc, "diagnosis": scr_ev.get("diagnosis") or {}}
                        return rejected_sc
                    print(
                        f"[outer_loop] gen {gen_idx}: fast-screen recovered {scr_hits}/{len(screen_ids)} failed cases; running full suite.",
                        flush=True,
                    )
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
            reasoning_effort=reasoning_effort,
            strategy_provider=strategy_provider,
            strategy_model=strategy_model,
            strategy_reasoning_effort=strategy_reasoning_effort,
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
            goal_achieved = _goal_met(new_sc)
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
        "verify_mock": verify_mock,
        "target_recall": target_recall,
        "final_recall": float(final_sc.get("recall") or 0.0),
        "final_false_positives": int(final_sc.get("false_positives") or 0),
        "goal_achieved": goal_achieved,
        "stop_reason": stop_reason,
        "working_pool_audit": working_pool_audit,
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
    parser.add_argument("--working-store", type=Path, default=WORKING_METHODS_DEFAULT,
                        help="Daily working methods pool accumulated by inner_loop (audited/promoted/pruned here)")
    parser.add_argument("--no-working-store", action="store_true",
                        help="Ignore daily working_methods.json pool")
    parser.add_argument("--eval-only", action="store_true",
                        help="Evaluate the suite once (with rsi-mock enabled by default) without running evolution generations")
    parser.add_argument("--log", type=Path, default=RESOURCES_DIR / "iteration_log.jsonl")
    parser.add_argument("--provider", choices=("antigravity", "codex", "chat"), default="antigravity")
    parser.add_argument("--model", default="gemini-4-neon-medium")
    add_strategy_arguments(parser)
    parser.add_argument("--judge-provider", default=None)
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high", "xhigh", "max", "ultra"), default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-turns", type=int, default=0)
    parser.add_argument("--case-ids", default="")
    parser.add_argument("--baseline-scorecard", type=Path, help="PR-Diff retention comparison for reporting only")
    parser.add_argument("--screen-failures-first", action="store_true",
                        help="Two-stage candidate eval: fast-screen failed cases first and skip full suite if 0 recovered")
    parser.add_argument("--screen-max-cases", type=int, default=8,
                        help="Maximum failed cases to run in fast-screen stage (default: 8)")
    parser.add_argument("--no-extra-audit", action="store_true")
    parser.add_argument("--clean-cache-root", type=Path, default=pr_diff_eval.DEFAULT_CLEAN_CACHE)
    parser.add_argument("--full-cache-root", type=Path, default=pr_diff_eval.DEFAULT_FULL_CACHE)
    parser.add_argument("--executor", choices=("auto", "local", "rsimock", "remote_rsimock"), default="auto")
    parser.add_argument("--verify-mock", dest="verify_mock", action="store_true", default=True,
                        help="Enable auto_repro dynamic rsi-mock verification per PR (default: enabled)")
    parser.add_argument("--no-verify-mock", dest="verify_mock", action="store_false",
                        help="Disable rsi-mock dynamic verification (pure static mode)")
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
        strategy_provider=args.strategy_provider,
        strategy_model=args.strategy_model,
        strategy_reasoning_effort=args.strategy_reasoning_effort,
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
        working_store=None if args.no_working_store else args.working_store,
        eval_only=args.eval_only,
        executor=args.executor,
        judge_provider=args.judge_provider,
        judge_model=args.judge_model,
        clean_cache_root=args.clean_cache_root,
        full_cache_root=args.full_cache_root,
        no_extra_audit=args.no_extra_audit,
        case_ids=args.case_ids,
        baseline_scorecard=args.baseline_scorecard,
        max_turns=args.max_turns,
        screen_failures_first=args.screen_failures_first,
        screen_max_cases=args.screen_max_cases,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if (summary["goal_achieved"] or summary["stop_reason"] == "eval_only_completed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
