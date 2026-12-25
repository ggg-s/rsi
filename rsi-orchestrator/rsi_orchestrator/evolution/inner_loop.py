#!/usr/bin/env python3
"""Verify one target, reflect on the evidence, and stage candidates for batch review."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys
from pathlib import Path
from rsi_orchestrator.paths_util import ANALYSIS_MAIN
from rsi_orchestrator.paths_util import METHODS_BASE, PROJECT_DIR, RESOURCES_DIR
from typing import Callable

from .proposals import add_strategy_arguments

from . import safeguards as guard
from rsi_orchestrator.verification.auto_repro import verify_report
from rsi_orchestrator.knowledge.method_library import MethodLibrary
from rsi_orchestrator.evolution.self_iterate import (
    build_reflection_packet,
    decide_evolution_strategy,
    evaluate_gate,
    evolve_code_patch,
    reflect_and_evolve,
    score_run,
)

HERE = PROJECT_DIR
WORKING_METHODS_DEFAULT = RESOURCES_DIR / "working_methods.json"
STAGED_QUEUE_DEFAULT = RESOURCES_DIR / "staged_queue.jsonl"


def merge_official_and_working_stores(
    official_store: Path,
    working_store: Path | None,
    out_file: Path | None = None,
) -> tuple[list[dict], Path]:
    """Merge official (read-only) learned methods with daily hot-pool working methods without mutating official_store."""
    official = json.loads(official_store.read_text(encoding="utf-8")) if official_store.is_file() else []
    if not isinstance(official, list):
        official = []
    if working_store is None or not working_store.is_file():
        if out_file is not None and official_store.is_file():
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(json.dumps(official, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            return official, out_file
        return official, official_store
    working = json.loads(working_store.read_text(encoding="utf-8"))
    if not isinstance(working, list):
        working = []
    seen = {(str(e.get("method_id") or ""), str(e.get("id") or "")) for e in official if isinstance(e, dict)}
    merged = list(official)
    for entry in working:
        if not isinstance(entry, dict):
            continue
        key = (str(entry.get("method_id") or ""), str(entry.get("id") or ""))
        if key not in seen:
            seen.add(key)
            merged.append(entry)
    target_out = out_file or working_store
    target_out.parent.mkdir(parents=True, exist_ok=True)
    target_out.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return merged, target_out


def _default_run_analysis(
    *,
    target_repo: Path,
    methods_store: Path,
    report_out: Path,
    analysis_main: Path = ANALYSIS_MAIN,
    provider: str = "antigravity",
    model_name: str | None = None,
    reasoning_effort: str | None = None,
    base_ref: str | None = None,
    previous_release: str | None = None,
    target_ref: str | None = None,
    upstream: Path | None = None,
    scenario: str | None = None,
    symptom: str | None = None,
    symptom_log: Path | None = None,
    community: str = "off",
    max_seconds: int = 0,
    timeout: int | None = None,
) -> Path:
    """Invoke `main.py` as a subprocess and write its JSON report to `report_out`."""
    ckpt_path = report_out.with_suffix(".ckpt.json")
    if ckpt_path.exists():
        ckpt_path.unlink()
    eff_max_seconds = int(max_seconds) if max_seconds and int(max_seconds) > 0 else 0
    eff_timeout = max(int(timeout), eff_max_seconds + 600) if timeout is not None else (eff_max_seconds + 600 if eff_max_seconds > 0 else None)
    cmd = [
        sys.executable,
        str(analysis_main),
        str(target_repo),
        "--methods-store",
        str(methods_store),
        "--provider",
        provider,
        "--community",
        community,
        "--checkpoint",
        str(ckpt_path),
    ]
    if eff_max_seconds > 0:
        cmd.extend(["--max-seconds", str(eff_max_seconds)])
    if model_name:
        cmd.extend(["--model", model_name])
    if reasoning_effort:
        cmd.extend(["--reasoning-effort", reasoning_effort])
    if base_ref:
        cmd.extend(["--base", base_ref])
    elif previous_release:
        cmd.extend(["--previous-release", previous_release])
    if target_ref:
        cmd.extend(["--ref", target_ref])
    if upstream:
        cmd.extend(["--upstream", str(upstream)])
    if scenario:
        cmd.extend(["--scenario", scenario])
    if symptom:
        cmd.extend(["--symptom", symptom])
    if symptom_log:
        cmd.extend(["--symptom-log", str(symptom_log)])

    print(f"[inner_loop] running main.py -> {report_out.name} (ckpt={ckpt_path.name})", file=sys.stderr, flush=True)
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=eff_timeout
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"main.py failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-1200:]}\nSTDERR:\n{proc.stderr[-1200:]}"
        )
    # Validate JSON before writing
    parsed = json.loads(proc.stdout)
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(parsed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report_out


def run_inner_loop(
    *,
    target_repo: Path | str,
    work_dir: Path,
    target_name: str | None = None,
    methods_base: Path = METHODS_BASE,
    methods_store: Path = RESOURCES_DIR / "learned_methods.json",
    log_path: Path = RESOURCES_DIR / "iteration_log.jsonl",
    max_iterations: int = 3,
    executor: str = "auto",
    remote_mock: str | None = None,
    remote_workspace_host: str = "/root/gq_workspace",
    remote_workspace_container: str = "/workspace",
    provider: str = "antigravity",
    model_name: str | None = None,
    reasoning_effort: str | None = None,
    strategy_provider: str | None = None,
    strategy_model: str | None = None,
    strategy_reasoning_effort: str | None = None,
    base_ref: str | None = None,
    previous_release: str | None = None,
    target_ref: str | None = None,
    upstream: Path | None = None,
    scenario: str | None = None,
    symptom: str | None = None,
    symptom_log: Path | None = None,
    community: str = "off",
    run_tests: bool = True,
    max_repro_attempts: int = 2,
    max_reflect_attempts: int = 2,
    mock_runtime_pkgs: Path | None = None,
    mock_hardening_root: Path | None = None,
    vllm_src: Path | None = None,
    working_store: Path | None = None,
    staged_queue: Path | None = None,
    eval_only: bool = False,
    verify_mock: bool = True,
    # Injectable hooks for deterministic testing or custom backends
    analyzer: Callable[[Path, Path, Path], Path] | None = None,
    repro_synthesizer=None,
    reflect_proposer=None,
    strategy_decider=None,
    code_proposer=None,
    repo_root: Path | None = None,
) -> dict:
    """Execute the full inner-loop self-iteration cycle on a local codebase or remote GitHub PR URL."""
    work_dir.mkdir(parents=True, exist_ok=True)
    from rsi_analysis.inputs.pr_input import fetch_pr_checkout, parse_pr_spec

    pr_spec = parse_pr_spec(target_repo)
    if pr_spec is not None:
        print(f"[inner_loop] fetching remote PR/diff target: {target_repo}", file=sys.stderr, flush=True)
        fetched = fetch_pr_checkout(pr_spec)
        resolved_repo = Path(fetched["repo_path"])
        base_ref = base_ref or fetched["base"]
        target_ref = target_ref or fetched["ref"]
        default_label = (
            f"{pr_spec['repo']}-pr-{pr_spec['number']}"
            if pr_spec.get("number") is not None
            else pr_spec["repo"]
        )
        target_label = target_name or default_label
    else:
        resolved_repo = Path(target_repo)
        target_label = target_name or resolved_repo.name

    def _run_analyzer(store: Path, out_file: Path, analysis_main: Path = ANALYSIS_MAIN) -> Path:
        if analyzer is not None:
            return analyzer(resolved_repo, store, out_file)
        return _default_run_analysis(
            target_repo=resolved_repo,
            methods_store=store,
            report_out=out_file,
            analysis_main=analysis_main,
            provider=provider,
            model_name=model_name,
            reasoning_effort=reasoning_effort,
            base_ref=base_ref,
            previous_release=previous_release,
            target_ref=target_ref,
            upstream=upstream,
            scenario=scenario,
            symptom=symptom,
            symptom_log=symptom_log,
            community=community,
        )

    rounds: list[dict] = []
    promoted_generations: list[int] = []
    working_promoted_rounds: list[int] = []
    stop_reason = "max_iterations_reached"
    is_eval_only = eval_only or max_iterations == 0
    total_iters = 1 if is_eval_only else max(1, max_iterations)

    for iteration in range(1, total_iters + 1):
        round_dir = work_dir / f"round_{iteration}"
        round_dir.mkdir(parents=True, exist_ok=True)

        active_store = methods_store
        if working_store is not None and working_store.is_file():
            _, active_store = merge_official_and_working_stores(
                methods_store, working_store, round_dir / "active_methods.json"
            )

        # Stage 1: Static analysis with active methods_store (official + working hot-pool)
        print(f"[inner_loop] round {iteration}/{total_iters} stage 1/5: static analysis", file=sys.stderr, flush=True)
        baseline_report = _run_analyzer(active_store, round_dir / "baseline_report.json")

        if not verify_mock:
            rounds.append({
                "iteration": iteration,
                "baseline_report": str(baseline_report),
                "verified_report": str(baseline_report),
                "repro_summary": {"verify_mock": False},
                "gate": None,
            })
            stop_reason = "eval_only_completed"
            break

        # Stage 2: Dynamic reproduction & verification in isolated repo copy
        print(f"[inner_loop] round {iteration}/{total_iters} stage 2/5: auto_repro verification", file=sys.stderr, flush=True)
        repro = verify_report(
            register_probes=bool(working_store is not None and not is_eval_only),
            report_path=baseline_report,
            target_repo=resolved_repo,
            out_dir=round_dir / "repro",
            target_name=target_label,
            executor=executor,
            remote_mock=remote_mock,
            remote_workspace_host=remote_workspace_host,
            remote_workspace_container=remote_workspace_container,
            synthesizer=repro_synthesizer,
            provider=provider,
            model_name=model_name,
            reasoning_effort=reasoning_effort,
            max_attempts=max_repro_attempts,
            active_mock_probe=bool(base_ref or previous_release),
            base_sha=base_ref or previous_release,
            head_sha=target_ref,
            mock_runtime_pkgs=mock_runtime_pkgs,
            mock_hardening_root=mock_hardening_root,
            vllm_src=vllm_src,
            scenario=scenario,
        )
        if repro.get("env_down"):
            rounds.append({"iteration": iteration, "baseline_report": str(baseline_report),
                           "repro_summary": {"env_down": True}, "gate": None})
            stop_reason = "verification_environment_down"
            break
        manifest_path = Path(repro["manifest"])
        verified_report_path = Path(repro["verified_report"])
        baseline_score = score_run(baseline_report, manifest_path, target=target_label)

        # Only independently collected hardening gates can constrain promotion.
        mock_gate_paths = [Path(row["gate_path"]) for row in repro.get("results", []) if row.get("gate_path")]

        round_record: dict = {
            "iteration": iteration,
            "baseline_report": str(baseline_report),
            "verified_report": str(verified_report_path),
            "manifest": str(manifest_path),
            "repro_summary": {
                "confirmed_ids": repro["confirmed_ids"],
                "refuted_ids": repro["refuted_ids"],
                "unreachable_ids": repro["unreachable_ids"],
                "inconclusive_ids": repro["inconclusive_ids"],
            },
            "baseline_score": baseline_score,
            "strategy_decision": None,
            "reflection": None,
            "code_evolution": None,
            "candidate_report": None,
            "candidate_score": None,
            "gate": None,
        }

        if is_eval_only:
            rounds.append(round_record)
            stop_reason = "eval_only_completed"
            break

        # Stop if dynamic verification yielded no actionable signal
        if not repro["confirmed_ids"] and not repro["refuted_ids"]:
            unresolved = (repro["unreachable_ids"] or repro["inconclusive_ids"] or
                          baseline_score["investigation_status"] != "converged" or baseline_score["review_status"] != "complete")
            stop_reason = "verification_inconclusive" if unresolved else "no_actionable_verified_feedback"
            rounds.append(round_record)
            break

        # Stage 3: LLM Meta-Decision -> RULE_EVOLVE / CODE_EVOLVE / JOINT_EVOLVE / NO_OP
        print(f"[inner_loop] round {iteration}/{max_iterations} stage 3/5: LLM evolution decision & synthesis", file=sys.stderr, flush=True)
        packet = build_reflection_packet(
            verified_report_path,
            manifest_path,
            target=target_label,
            methods_base=methods_base,
            current_store=active_store,
        )
        if (strategy_decider is None and reflect_proposer is not None and code_proposer is None
                and not (strategy_provider or strategy_model or strategy_reasoning_effort)):
            # Backward-compatible test harness default when only a rule proposer is injected
            strategy_decision = {
                "strategy": "RULE_EVOLVE",
                "rationale": "rule_proposer_injected",
                "target_files": [],
                "focus_guidance": "",
            }
        else:
            strategy_decision = decide_evolution_strategy(
                repo_root=repo_root or HERE.parent,
                scorecard=baseline_score,
                diagnosis=packet.get("diagnosis"),
                failure_cases=[
                    *(packet.get("refuted_false_positives") or []),
                    *(packet.get("confirmed_issues") or []),
                ],
                existing_refinements=MethodLibrary(methods_base, active_store).load() if active_store.is_file() else [],
                decider=strategy_decider,
                provider=provider,
                model_name=model_name,
                reasoning_effort=reasoning_effort,
                strategy_provider=strategy_provider,
                strategy_model=strategy_model,
                strategy_reasoning_effort=strategy_reasoning_effort,
            )
        round_record["strategy_decision"] = strategy_decision
        strategy = strategy_decision["strategy"]

        if strategy in ("NO_OP", "DYNAMIC_VERIFY_FIRST"):
            stop_reason = f"llm_decided_{strategy.lower()}"
            rounds.append(round_record)
            break

        candidate_store = round_dir / "candidate_learned_methods.json"
        if active_store.is_file():
            shutil.copy2(active_store, candidate_store)
        else:
            candidate_store.write_text("[]\n", encoding="utf-8")

        reflection: dict | None = None
        code_evo: dict | None = None
        patch_path: Path | None = None

        if strategy in ("RULE_EVOLVE", "JOINT_EVOLVE"):
            reflection = reflect_and_evolve(
                report_path=verified_report_path,
                manifest_path=manifest_path,
                methods_base=methods_base,
                current_store=active_store,
                candidate_store=candidate_store,
                target=target_label,
                proposer=reflect_proposer,
                focus_guidance=strategy_decision.get("focus_guidance", ""),
                provider=provider,
                model_name=model_name,
                reasoning_effort=reasoning_effort,
                max_attempts=max_reflect_attempts,
            )
            round_record["reflection"] = reflection
            if (reflection.get("skipped") or not reflection.get("accepted")):
                stop_reason = "no_new_refinements_accepted"
                rounds.append(round_record)
                break

        if strategy in ("CODE_EVOLVE", "FRAMEWORK_EVOLVE", "JOINT_EVOLVE"):
            eff_repo_root = repo_root or HERE.parent
            patch_out = round_dir / ("framework.json" if strategy == "FRAMEWORK_EVOLVE" else "candidate_code.patch")
            guided_failures = [
                *(packet.get("refuted_false_positives") or []),
                *(packet.get("confirmed_issues") or []),
            ]
            if strategy_decision.get("focus_guidance"):
                guided_failures.append({"meta_decision_guidance": strategy_decision["focus_guidance"]})
            code_evo = evolve_code_patch(
                repo_root=eff_repo_root,
                target_files=strategy_decision["target_files"],
                framework_mode=strategy == "FRAMEWORK_EVOLVE",
                out_patch_path=patch_out,
                diagnosis=packet.get("diagnosis"),
                failure_cases=guided_failures,
                proposer=code_proposer,
                provider=provider,
                model_name=model_name,
                reasoning_effort=reasoning_effort,
                run_tests=run_tests,
            )
            round_record["code_evolution"] = code_evo
            if code_evo["passed"] and code_evo.get("patch_path"):
                patch_path = Path(code_evo["patch_path"])
            else:
                stop_reason = "code_evolution_failed"
                rounds.append(round_record)
                break

        # A single static report cannot verify changes to a strategy function.
        if patch_path and code_evo.get("operation"):
            staged_dir = round_dir / "staged_candidate"
            staged_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(candidate_store, staged_dir / "learned_methods.json")
            shutil.copy2(patch_path, staged_dir / ("framework.json" if code_evo.get("format") == "rsi.framework/v1" else "code.patch"))
            round_record["staged_dir"] = str(staged_dir)
            round_record["pending_operation"] = code_evo["operation"]
            rounds.append(round_record)
            stop_reason = "staged_candidate_for_direct_evaluation"
            break

        # Stage 4: Re-run static analysis with candidate methods and prompt.
        print(f"[inner_loop] round {iteration}/{max_iterations} stage 4/5: candidate re-analysis", file=sys.stderr, flush=True)
        if patch_path is not None and analyzer is None:
            with guard.analysis_copy(eff_repo_root, patch_path) as source:
                candidate_report = _run_analyzer(candidate_store, round_dir / "candidate_report.json", source / "main.py")
        else:
            candidate_report = _run_analyzer(candidate_store, round_dir / "candidate_report.json")
        candidate_score = score_run(
            candidate_report,
            manifest_path,
            target=target_label,
            reference_report=baseline_report,
            verified_report=verified_report_path,
        )
        round_record["candidate_report"] = str(candidate_report)
        round_record["candidate_score"] = candidate_score

        # Stage 5: Strict promotion / rollback gate
        effective_hardening_root = mock_hardening_root or (
            HERE.parent / "rsi-mock/mock-hardening"
            if (HERE.parent / "rsi-mock/mock-hardening").is_dir()
            else None
        )
        gate_res = evaluate_gate(
            methods_base,
            active_store,
            candidate_store,
            baseline_score=baseline_score,
            candidate_score=candidate_score,
            worktree_patch=patch_path,
            repo_root=repo_root or HERE.parent,
            mock_gate_paths=mock_gate_paths,
            mock_hardening_root=effective_hardening_root,
            run_tests=run_tests,
            promote=False,
            log_path=log_path,
        )
        round_record["gate"] = gate_res
        if gate_res["passed"]:
            staged_dir = round_dir / "staged_candidate"
            staged_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(candidate_store, staged_dir / "learned_methods.json")
            if patch_path is not None and patch_path.is_file():
                shutil.copy2(patch_path, staged_dir / "code.patch")
            round_record["staged_dir"] = str(staged_dir)
            # An unchanged score can be staged for batch review, but should not feed itself.
            improved = (candidate_score["confirmed_hits"] > baseline_score["confirmed_hits"]
                        or candidate_score["false_positives"] < baseline_score["false_positives"])
            if working_store is not None and patch_path is None and improved:
                # Hot-update daily working pool (keeping official methods_store untouched for outer_loop audit)
                official_entries = json.loads(methods_store.read_text(encoding="utf-8")) if methods_store.is_file() else []
                official_keys = {
                    (str(e.get("method_id") or ""), str(e.get("id") or ""))
                    for e in official_entries if isinstance(e, dict)
                }
                cand_entries = json.loads(candidate_store.read_text(encoding="utf-8"))
                working_only = [
                    e for e in cand_entries
                    if isinstance(e, dict) and (str(e.get("method_id") or ""), str(e.get("id") or "")) not in official_keys
                ]
                working_store.parent.mkdir(parents=True, exist_ok=True)
                working_store.write_text(json.dumps(working_only, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                working_promoted_rounds.append(iteration)
                round_record["working_store_updated"] = str(working_store)
                round_record["working_rules_count"] = len(working_only)
            if staged_queue is not None:
                staged_queue.parent.mkdir(parents=True, exist_ok=True)
                queue_entry = {
                    "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "target": target_label,
                    "target_repo": str(target_repo),
                    "strategy": strategy,
                    "staged_dir": str(staged_dir),
                    "working_store": str(working_store) if working_store is not None else None,
                    "has_code_patch": bool(patch_path is not None and patch_path.is_file()),
                }
                with staged_queue.open("a", encoding="utf-8") as qf:
                    qf.write(json.dumps(queue_entry, ensure_ascii=False) + "\n")
        rounds.append(round_record)

        if round_record.get("working_store_updated") and iteration < total_iters:
            stop_reason = "working_pool_updated"
            continue

        stop_reason = (
            "working_pool_updated"
            if round_record.get("working_store_updated")
            else ("staged_candidate_for_batch_regression" if gate_res["passed"] else "gate_rejected_rolled_back")
        )
        break

    summary = {
        "target": target_label,
        "target_repo": str(target_repo),
        "methods_store": str(methods_store),
        "working_store": str(working_store) if working_store is not None else None,
        "working_promoted_rounds": working_promoted_rounds,
        "iterations_run": len(rounds),
        "promoted_generations": promoted_generations,
        "stop_reason": stop_reason,
        "converged": stop_reason in ("no_actionable_verified_feedback", "eval_only_completed", "working_pool_updated", "llm_decided_no_op"),
        "rounds": rounds,
    }
    summary_path = work_dir / "inner_loop_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inner-loop RSI self-iteration orchestrator for a single local codebase")
    parser.add_argument("target_repo", help="Local codebase/git repository OR GitHub PR/compare/branch URL")
    parser.add_argument("--work-dir", type=Path, required=True, help="Workspace directory for round artifacts and summary")
    parser.add_argument("--target", help="Optional target label in manifest.tsv (defaults to target_repo basename)")
    parser.add_argument("--methods-base", type=Path, default=METHODS_BASE)
    parser.add_argument("--methods-store", type=Path, default=RESOURCES_DIR / "learned_methods.json")
    parser.add_argument("--working-store", type=Path, default=WORKING_METHODS_DEFAULT,
                        help="Daily hot-loaded working methods store (auto-updated on verified inner-loop gains)")
    parser.add_argument("--staged-queue", type=Path, default=STAGED_QUEUE_DEFAULT,
                        help="Append staged candidate locations to this JSONL file")
    parser.add_argument("--stage-only", action="store_true",
                        help="Only stage candidates in --work-dir without updating --working-store")
    parser.add_argument("--eval-only", action="store_true",
                        help="Run static analysis + rsi-mock dynamic verification only (no self-iteration)")
    parser.add_argument("--no-verify-mock", action="store_true",
                        help="Disable rsi-mock dynamic verification (enabled by default)")
    parser.add_argument("--log", type=Path, default=RESOURCES_DIR / "iteration_log.jsonl")
    parser.add_argument("--max-iterations", type=int, default=3)
    parser.add_argument("--executor", choices=("auto", "local", "rsimock", "remote_rsimock"), default="auto")
    parser.add_argument("--remote-mock", help="Remote SSH[:container] for rsi-mock execution (e.g. server182:gq-vllm-backup)")
    parser.add_argument("--remote-workspace-host", default="/root/gq_workspace")
    parser.add_argument("--remote-workspace-container", default="/workspace")
    parser.add_argument("--provider", choices=("antigravity", "codex", "chat"), default="antigravity")
    parser.add_argument("--model", help="Model name for analysis, probe synthesis, and reflection")
    add_strategy_arguments(parser)
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high", "xhigh", "max", "ultra"),
                        help="Explicit reasoning effort for analysis and synthesis models")
    parser.add_argument("--base", dest="base_ref", help="Optional git base ref for PR/branch diff analysis")
    parser.add_argument("--previous-release", dest="previous_release", help="Optional git ref for direct diff without merge-base")
    parser.add_argument("--ref", dest="target_ref", help="Optional git target ref")
    parser.add_argument("--upstream", type=Path, help="Optional upstream repository path")
    parser.add_argument("--scenario", help="Optional deployment scenario hint")
    parser.add_argument("--symptom", help="Optional runtime symptom description or @file")
    parser.add_argument("--symptom-log", type=Path, help="Optional crash/hang log file")
    parser.add_argument("--community", choices=("online", "off"), default="off")
    parser.add_argument("--skip-tests", action="store_true", help="Skip unittest discovery in gate")
    parser.add_argument("--max-repro-attempts", type=int, default=2)
    parser.add_argument("--max-reflect-attempts", type=int, default=2)
    parser.add_argument("--mock-runtime-pkgs", type=Path)
    parser.add_argument("--mock-hardening-root", type=Path)
    parser.add_argument("--vllm-src", type=Path)
    args = parser.parse_args(argv)

    summary = run_inner_loop(
        target_repo=args.target_repo,
        work_dir=args.work_dir,
        target_name=args.target,
        methods_base=args.methods_base,
        methods_store=args.methods_store,
        log_path=args.log,
        max_iterations=args.max_iterations,
        executor=args.executor,
        remote_mock=args.remote_mock,
        remote_workspace_host=args.remote_workspace_host,
        remote_workspace_container=args.remote_workspace_container,
        provider=args.provider,
        model_name=args.model,
        strategy_provider=args.strategy_provider,
        strategy_model=args.strategy_model,
        strategy_reasoning_effort=args.strategy_reasoning_effort,
        reasoning_effort=args.reasoning_effort,
        base_ref=args.base_ref,
        previous_release=args.previous_release,
        target_ref=args.target_ref,
        upstream=args.upstream,
        scenario=args.scenario,
        symptom=args.symptom,
        symptom_log=args.symptom_log,
        community=args.community,
        run_tests=not args.skip_tests,
        max_repro_attempts=args.max_repro_attempts,
        max_reflect_attempts=args.max_reflect_attempts,
        mock_runtime_pkgs=args.mock_runtime_pkgs,
        mock_hardening_root=args.mock_hardening_root,
        vllm_src=args.vllm_src,
        working_store=None if (args.stage_only or args.eval_only) else args.working_store,
        staged_queue=None if args.eval_only else args.staged_queue,
        eval_only=args.eval_only,
        verify_mock=not args.no_verify_mock,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["converged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
