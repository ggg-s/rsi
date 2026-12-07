#!/usr/bin/env python3
"""Fully Autonomous, Goal-Driven Outer-Loop RSI Driver (Zero Human Intervention).

Given a benchmark suite and an objective target (e.g. `--target-recall 0.95`, `false_positives == 0`):
  1. Evaluates the current generation on the suite (with optional `--remote-mock` / `rsi-mock` dynamic verification).
  2. Checks whether `recall >= target_recall` and `false_positives == 0`; if achieved, stops cleanly.
  3. Extracts missed/partial/FP failure cases, remaining gap to `target_recall`, and any prior gate rejections.
  4. Invokes `self_iterate.run_autonomous_evolution` so the LLM meta-decision agent autonomously chooses
     `NO_OP` / `DYNAMIC_VERIFY_FIRST` / `RULE_EVOLVE` / `CODE_EVOLVE` / `JOINT_EVOLVE` + `promotion_mode`
     + allowlisted `target_files`, synthesizes candidate rules/patches, evaluates them in an isolated
     `git worktree`, and passes them through the deterministic `evaluate_gate` (anti-reward-hacking allowlist,
     unit tests, zero-FP hard gate, recall non-regression, optional v8.5 mock gate).
  5. Repeats autonomously across generations until the target recall is achieved or bounded safety caps stop it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from rsi_analysis.paths_util import PROJECT_DIR, REPO_ROOT, RESOURCES_DIR
from tempfile import TemporaryDirectory
from typing import Callable

from rsi_analysis.evolution.benchmark_suite import run_suite_batch
from rsi_analysis.evolution.self_iterate import check_patch_allowlist, run_autonomous_evolution

HERE = PROJECT_DIR

MOCK_LAYER_ONLY_FILES: frozenset[str] = frozenset({
    "rsi-analysis/rsi_analysis/verification/active_mock_probe.py",
    "rsi-analysis/rsi_analysis/verification/auto_repro.py",
    "rsi-analysis/rsi_analysis/verification/pr_mock_e2e.py",
    "rsi-analysis/rsi_analysis/verification/vllm_env_adapter.py",
    "rsi-mock/mock-runtime/mock_packages/mock_torch_npu/kernel_hostcheck_contracts.py",
    "rsi-mock/mock-runtime/mock_packages/mock_torch_npu/triton_contract_guard.py",
})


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


def _is_mock_only_candidate(patch_path: Path | None, base_store: Path, cand_store: Path) -> bool:
    """Return True when candidate only mutates mock/probe verification files and leaves static code + rules untouched."""
    if patch_path is None or not patch_path.is_file():
        return False
    try:
        if base_store.is_file() and cand_store.is_file():
            if base_store.read_text(encoding="utf-8") != cand_store.read_text(encoding="utf-8"):
                return False
        elif base_store.is_file() != cand_store.is_file():
            return False
        patch_text = patch_path.read_text(encoding="utf-8")
    except OSError:
        return False
    info = check_patch_allowlist(patch_text)
    touched = info.get("touched_files") or []
    return bool(touched) and all(f in MOCK_LAYER_ONLY_FILES for f in touched)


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
        if outcome in ("MISS", "PARTIAL_OTHER_DEFECT", "FALSE_POSITIVE"):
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


def _run_suite_in_isolated_worktree(
    *,
    repo_root: Path,
    patch_path: Path | None,
    suite_path: Path,
    out_dir: Path,
    methods_store: Path,
    provider: str,
    model: str,
    reasoning_effort: str | None = None,
    workers: int = 4,
    verify_mock: bool = False,
    active_mock_probe: bool = False,
    remote_mock: str | None = None,
    remote_workspace_host: str = "/root/gq_workspace",
    remote_workspace_container: str = "/workspace",
    reuse_static_from: Path | None = None,
    llm_judge: bool = False,
    upstream: Path | None = None,
) -> dict:
    """Evaluate a candidate methods_store (+ optional worktree code patch) without touching live repo."""
    if patch_path is None:
        return run_suite_batch(
            suite_path,
            out_dir=out_dir,
            provider=provider,
            model=model,
            reasoning_effort=reasoning_effort,
            workers=workers,
            methods_store=methods_store,
            verify_mock=verify_mock,
            active_mock_probe=active_mock_probe,
            remote_mock=remote_mock,
            remote_workspace_host=remote_workspace_host,
            remote_workspace_container=remote_workspace_container,
            reuse_static_from=reuse_static_from,
            llm_judge=llm_judge,
            upstream=upstream,
        )["scorecard"]

    with TemporaryDirectory(prefix="rsi_outer_wt_") as tmp_dir:
        wt_path = Path(tmp_dir) / "worktree"
        added = False
        try:
            subprocess.run(
                ["git", "-C", str(repo_root), "worktree", "add", "--detach", str(wt_path), "HEAD"],
                check=True, capture_output=True, text=True, timeout=60,
            )
            added = True
            subprocess.run(
                ["git", "-C", str(wt_path), "apply", str(patch_path.resolve())],
                check=True, capture_output=True, text=True, timeout=30,
            )
            cmd = [
                sys.executable, str(wt_path / "rsi-analysis" / "benchmark_suite.py"), "run",
                "--suite", str(suite_path),
                "--out-dir", str(out_dir),
                "--methods-store", str(methods_store),
                "--provider", provider,
                "--model", model,
                "--workers", str(workers),
            ]
            if reasoning_effort and provider in ("antigravity", "codex"):
                cmd.extend(["--reasoning-effort", reasoning_effort])
            if verify_mock:
                cmd.append("--verify-mock")
            if active_mock_probe:
                cmd.append("--active-mock-probe")
            if remote_mock:
                cmd.extend([
                    "--remote-mock", remote_mock,
                    "--remote-workspace-host", remote_workspace_host,
                    "--remote-workspace-container", remote_workspace_container,
                ])
            if reuse_static_from is not None:
                cmd.extend(["--reuse-static-from", str(reuse_static_from)])
            if llm_judge:
                cmd.append("--llm-judge")
            if upstream is not None:
                cmd.extend(["--upstream", str(upstream)])
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=21600)
            if proc.returncode != 0:
                raise RuntimeError(f"Worktree suite run failed: {proc.stderr[-1000:]}")
            # Grade directly from out_dir
            grade_out = out_dir / "scorecard.json"
            grade_cmd = [
                sys.executable, str(wt_path / "rsi-analysis" / "benchmark_suite.py"), "grade",
                "--suite", str(suite_path),
                "--reports-dir", str(out_dir),
                "--output", str(grade_out),
            ]
            if llm_judge:
                grade_cmd.extend(["--llm-judge", "--provider", provider, "--model", model])
            subprocess.run(
                grade_cmd,
                check=True, capture_output=True, text=True, timeout=600,
            )
            return json.loads(grade_out.read_text(encoding="utf-8"))
        finally:
            if added:
                subprocess.run(
                    ["git", "-C", str(repo_root), "worktree", "remove", "--force", str(wt_path)],
                    capture_output=True, text=True, timeout=60,
                )


def run_goal_driven_outer_loop(
    *,
    suite_path: Path,
    work_dir: Path,
    target_recall: float = 0.95,
    max_generations: int = 8,
    max_consecutive_rejects: int = 3,
    repo_root: Path = HERE.parent,
    methods_base: Path = RESOURCES_DIR / "methods.json",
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
    generations: list[dict] = []
    prior_rejections: list[dict] = []
    consecutive_rejects = 0
    promoted_generations: list[int] = []
    goal_achieved = False
    stop_reason = "max_generations_reached"
    current_eval: dict | None = None
    current_baseline_runs_dir: Path | None = None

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

    def _eval(store: Path, out_d: Path, patch_p: Path | None, *, reuse_static_from: Path | None = None) -> dict:
        if suite_runner is not None:
            return suite_runner(store, out_d, patch_p)
        if patch_p is None:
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
                reuse_static_from=reuse_static_from,
                llm_judge=llm_judge,
                upstream=upstream,
            )
        else:
            scorecard = _run_suite_in_isolated_worktree(
                repo_root=repo_root,
                patch_path=patch_p,
                suite_path=suite_path,
                out_dir=out_d,
                methods_store=store,
                provider=provider,
                model=model,
                reasoning_effort=reasoning_effort,
                workers=workers,
                verify_mock=verify_mock,
                active_mock_probe=active_mock_probe,
                remote_mock=remote_mock,
                remote_workspace_host=remote_workspace_host,
                remote_workspace_container=remote_workspace_container,
                reuse_static_from=reuse_static_from,
                llm_judge=llm_judge,
                upstream=upstream,
            )
            result = {"scorecard": scorecard, "diagnosis": {}}
            diag_path = out_d / "diagnosis.json"
            if diag_path.is_file():
                try:
                    result["diagnosis"] = json.loads(diag_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    pass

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

        if cur_recall >= target_recall and cur_fp == 0:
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
            reuse_dir: Path | None = None
            if (
                (verify_mock or remote_mock)
                and current_baseline_runs_dir is not None
                and current_baseline_runs_dir.is_dir()
                and _is_mock_only_candidate(patch_p, methods_store, cand_store)
            ):
                reuse_dir = current_baseline_runs_dir
                print(
                    f"[outer_loop] gen {gen_idx}/{max_generations}: evaluating mock-only candidate "
                    f"(reusing static baseline from {reuse_dir})",
                    file=sys.stderr, flush=True,
                )
            else:
                print(f"[outer_loop] gen {gen_idx}/{max_generations}: evaluating candidate (patch={bool(patch_p)})", file=sys.stderr, flush=True)
            ev = _eval(cand_store, gen_dir / "candidate_runs", patch_p, reuse_static_from=reuse_dir)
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
            # If a verified allowlisted code patch was promoted, commit those allowlisted files so the
            # next generation's isolated git worktree branches cleanly from the newly promoted HEAD.
            touched = (evo.get("code_evolution") or {}).get("touched_files") or []
            if (evo.get("gate") or {}).get("worktree_patch_applied") and touched:
                subprocess.run(
                    ["git", "-C", str(repo_root), "add", *touched],
                    capture_output=True, text=True, timeout=30,
                )
                subprocess.run(
                    ["git", "-C", str(repo_root), "commit", "-q", "-m", f"chore(rsi): autonomous promotion gen {gate_gen or gen_idx}"],
                    capture_output=True, text=True, timeout=30,
                )
            # Carry candidate evaluation forward as the new baseline for the next generation!
            if "eval" in cand_eval_holder:
                current_eval = cand_eval_holder["eval"]
                current_baseline_runs_dir = gen_dir / "candidate_runs"
                new_sc = current_eval["scorecard"]
                if float(new_sc.get("recall") or 0.0) >= target_recall and int(new_sc.get("false_positives") or 0) == 0:
                    goal_achieved = True
                    stop_reason = "target_recall_achieved"
                    break
            else:
                current_eval = None
        else:
            consecutive_rejects += 1
            prior_rejections.append({
                "attempt": gen_idx,
                "strategy": strategy,
                "reasons": (evo.get("gate") or {}).get("reasons") or (evo.get("code_evolution") or {}).get("reasons") or ["not_promoted"],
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
    parser.add_argument("--work-dir", type=Path, required=True, help="Output workspace for generation artifacts")
    parser.add_argument("--target-recall", type=float, default=0.95, help="Target recall goal (default: 0.95)")
    parser.add_argument("--max-generations", type=int, default=8)
    parser.add_argument("--max-consecutive-rejects", type=int, default=3)
    parser.add_argument("--repo-root", type=Path, default=HERE.parent)
    parser.add_argument("--methods-base", type=Path, default=RESOURCES_DIR / "methods.json")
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
