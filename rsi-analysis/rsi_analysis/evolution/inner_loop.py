#!/usr/bin/env python3
"""Module 3: End-to-end Inner-Loop RSI Self-Iteration Orchestrator.

Given a single local codebase (`--target-repo`), runs a fully self-contained inner loop
without requiring any outer-loop PR pulling:
  1. Static analysis (`main.py`) using the current `learned_methods.json`
  2. Dynamic reproduction & verification (`auto_repro.py`) in an isolated repo copy
     -> produces `manifest.tsv`, `report_verified.json`, and optional v8.5 `gate.json`
  3. Reflection & method tuning (`self_iterate.reflect_and_evolve`)
     -> distills CONFIRMED bugs + REFUTED false positives into an isolated candidate store
        with bounded anti-overfitting retries
  4. Candidate verification: re-runs static analysis with the candidate store and scores
     against the verified `manifest.tsv`
  5. Strict gate (`self_iterate.evaluate_gate`): enforces unit tests, zero false positives,
     non-regression on confirmed hits, and optional v8.5 mock gate; atomically promotes to
     `learned_methods.json` or rejects & rolls back, logging every decision to `iteration_log.jsonl`.
  6. Repeats up to `--max-iterations` until converged (clean zero-FP / full recall) or no
     further accepted refinements.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from rsi_analysis.paths_util import PROJECT_DIR, REPO_ROOT, RESOURCES_DIR
from tempfile import TemporaryDirectory
from typing import Callable

from rsi_analysis.verification.auto_repro import verify_report
from rsi_analysis.evolution.method_library import MethodLibrary
from rsi_analysis.evolution.self_iterate import (
    build_reflection_packet,
    decide_evolution_strategy,
    evaluate_gate,
    evolve_code_patch,
    reflect_and_evolve,
    score_run,
)

HERE = PROJECT_DIR


def _default_run_analysis(
    *,
    target_repo: Path,
    methods_store: Path,
    report_out: Path,
    provider: str = "antigravity",
    model_name: str | None = None,
    base_ref: str | None = None,
    previous_release: str | None = None,
    target_ref: str | None = None,
    upstream: Path | None = None,
    scenario: str | None = None,
    community: str = "off",
    timeout: int = 1800,
) -> Path:
    """Invoke `main.py` as a subprocess and write its JSON report to `report_out`."""
    ckpt_path = report_out.with_suffix(".ckpt.json")
    if ckpt_path.exists():
        ckpt_path.unlink()
    cmd = [
        sys.executable,
        str(HERE / "main.py"),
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
    if model_name:
        cmd.extend(["--model", model_name])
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

    print(f"[inner_loop] running main.py -> {report_out.name} (ckpt={ckpt_path.name})", file=sys.stderr, flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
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
    target_repo: Path,
    work_dir: Path,
    target_name: str | None = None,
    methods_base: Path = RESOURCES_DIR / "methods.json",
    methods_store: Path = RESOURCES_DIR / "learned_methods.json",
    log_path: Path = RESOURCES_DIR / "iteration_log.jsonl",
    max_iterations: int = 3,
    executor: str = "auto",
    remote_mock: str | None = None,
    remote_workspace_host: str = "/root/gq_workspace",
    remote_workspace_container: str = "/workspace",
    provider: str = "antigravity",
    model_name: str | None = None,
    base_ref: str | None = None,
    previous_release: str | None = None,
    target_ref: str | None = None,
    upstream: Path | None = None,
    scenario: str | None = None,
    community: str = "off",
    run_tests: bool = True,
    max_repro_attempts: int = 2,
    max_reflect_attempts: int = 2,
    mock_runtime_pkgs: Path | None = None,
    mock_hardening_root: Path | None = None,
    vllm_src: Path | None = None,
    # Injectable hooks for deterministic testing or custom backends
    analyzer: Callable[[Path, Path, Path], Path] | None = None,
    repro_synthesizer=None,
    reflect_proposer=None,
    strategy_decider=None,
    code_proposer=None,
    repo_root: Path | None = None,
) -> dict:
    """Execute the full inner-loop self-iteration cycle on a single local codebase."""
    work_dir.mkdir(parents=True, exist_ok=True)
    target_label = target_name or target_repo.name

    def _run_analyzer(store: Path, out_file: Path) -> Path:
        if analyzer is not None:
            return analyzer(target_repo, store, out_file)
        return _default_run_analysis(
            target_repo=target_repo,
            methods_store=store,
            report_out=out_file,
            provider=provider,
            model_name=model_name,
            base_ref=base_ref,
            previous_release=previous_release,
            target_ref=target_ref,
            upstream=upstream,
            scenario=scenario,
            community=community,
        )

    rounds: list[dict] = []
    promoted_generations: list[int] = []
    stop_reason = "max_iterations_reached"

    for iteration in range(1, max(1, max_iterations) + 1):
        round_dir = work_dir / f"round_{iteration}"
        round_dir.mkdir(parents=True, exist_ok=True)

        # Stage 1: Static analysis with current live methods_store
        print(f"[inner_loop] round {iteration}/{max_iterations} stage 1/5: static analysis", file=sys.stderr, flush=True)
        baseline_report = _run_analyzer(methods_store, round_dir / "baseline_report.json")

        # Stage 2: Dynamic reproduction & verification in isolated repo copy
        print(f"[inner_loop] round {iteration}/{max_iterations} stage 2/5: auto_repro verification", file=sys.stderr, flush=True)
        repro = verify_report(
            report_path=baseline_report,
            target_repo=target_repo,
            out_dir=round_dir / "repro",
            target_name=target_label,
            executor=executor,
            remote_mock=remote_mock,
            remote_workspace_host=remote_workspace_host,
            remote_workspace_container=remote_workspace_container,
            synthesizer=repro_synthesizer,
            provider=provider,
            model_name=model_name,
            max_attempts=max_repro_attempts,
            mock_runtime_pkgs=mock_runtime_pkgs,
            mock_hardening_root=mock_hardening_root,
            vllm_src=vllm_src,
        )
        manifest_path = Path(repro["manifest"])
        verified_report_path = Path(repro["verified_report"])
        baseline_score = score_run(verified_report_path, manifest_path, target=target_label)

        # Pick first emitted v8.5 gate.json (if rsimock executor produced one)
        mock_gate_path: Path | None = None
        for r in repro.get("results") or []:
            if r.get("gate_path") and Path(r["gate_path"]).is_file():
                mock_gate_path = Path(r["gate_path"])
                break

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

        # Stop if dynamic verification yielded no actionable signal
        if not repro["confirmed_ids"] and not repro["refuted_ids"]:
            stop_reason = "no_actionable_verified_feedback"
            rounds.append(round_record)
            break

        # Stage 3: LLM Meta-Decision -> RULE_EVOLVE / CODE_EVOLVE / JOINT_EVOLVE / NO_OP
        print(f"[inner_loop] round {iteration}/{max_iterations} stage 3/5: LLM evolution decision & synthesis", file=sys.stderr, flush=True)
        packet = build_reflection_packet(
            verified_report_path,
            manifest_path,
            target=target_label,
            methods_base=methods_base,
            current_store=methods_store,
        )
        if strategy_decider is None and reflect_proposer is not None and code_proposer is None:
            # Backward-compatible test harness default when only a rule proposer is injected
            strategy_decision = {
                "strategy": "RULE_EVOLVE",
                "rationale": "rule_proposer_injected",
                "target_files": [],
                "focus_guidance": "",
            }
        else:
            strategy_decision = decide_evolution_strategy(
                scorecard=baseline_score,
                diagnosis=packet.get("diagnosis"),
                failure_cases=[
                    *(packet.get("refuted_false_positives") or []),
                    *(packet.get("confirmed_issues") or []),
                ],
                existing_refinements=MethodLibrary(methods_base, methods_store).load() if methods_store.is_file() else [],
                decider=strategy_decider,
                provider=provider,
                model_name=model_name,
            )
        round_record["strategy_decision"] = strategy_decision
        strategy = strategy_decision["strategy"]

        if strategy in ("NO_OP", "DYNAMIC_VERIFY_FIRST"):
            stop_reason = f"llm_decided_{strategy.lower()}"
            rounds.append(round_record)
            break

        candidate_store = round_dir / "candidate_learned_methods.json"
        if methods_store.is_file():
            shutil.copy2(methods_store, candidate_store)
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
                current_store=methods_store,
                candidate_store=candidate_store,
                target=target_label,
                proposer=reflect_proposer,
                provider=provider,
                model_name=model_name,
                max_attempts=max_reflect_attempts,
            )
            round_record["reflection"] = reflection
            if strategy == "RULE_EVOLVE" and (reflection.get("skipped") or not reflection.get("accepted")):
                stop_reason = "no_new_refinements_accepted"
                rounds.append(round_record)
                break

        if strategy in ("CODE_EVOLVE", "JOINT_EVOLVE"):
            eff_repo_root = repo_root or HERE.parent
            patch_out = round_dir / "candidate_code.patch"
            guided_failures = [
                *(packet.get("refuted_false_positives") or []),
                *(packet.get("confirmed_issues") or []),
            ]
            if strategy_decision.get("focus_guidance"):
                guided_failures.append({"meta_decision_guidance": strategy_decision["focus_guidance"]})
            code_evo = evolve_code_patch(
                repo_root=eff_repo_root,
                target_files=strategy_decision["target_files"],
                out_patch_path=patch_out,
                diagnosis=packet.get("diagnosis"),
                failure_cases=guided_failures,
                proposer=code_proposer,
                provider=provider,
                model_name=model_name,
                run_tests=run_tests,
            )
            round_record["code_evolution"] = code_evo
            if code_evo["passed"] and code_evo.get("patch_path"):
                patch_path = Path(code_evo["patch_path"])
            elif strategy == "CODE_EVOLVE":
                stop_reason = "code_evolution_failed"
                rounds.append(round_record)
                break

        # Stage 4: Re-run static analysis with candidate_store (and isolated worktree if code patch present)
        print(f"[inner_loop] round {iteration}/{max_iterations} stage 4/5: candidate re-analysis", file=sys.stderr, flush=True)
        if patch_path is not None and analyzer is None:
            eff_repo_root = repo_root or HERE.parent
            with TemporaryDirectory(prefix="rsi_inner_wt_") as tmp_wt:
                wt_dir = Path(tmp_wt) / "worktree"
                added = False
                try:
                    subprocess.run(
                        ["git", "-C", str(eff_repo_root), "worktree", "add", "--detach", str(wt_dir), "HEAD"],
                        check=True, capture_output=True, text=True, timeout=60,
                    )
                    added = True
                    subprocess.run(
                        ["git", "-C", str(wt_dir), "apply", str(patch_path.resolve())],
                        check=True, capture_output=True, text=True, timeout=30,
                    )
                    cmd = [
                        sys.executable, str(wt_dir / "rsi-analysis" / "main.py"),
                        str(target_repo), "--methods-store", str(candidate_store),
                        "--provider", provider, "--community", community,
                    ]
                    if model_name:
                        cmd.extend(["--model", model_name])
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
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
                    if proc.returncode != 0:
                        raise RuntimeError(f"Worktree candidate main.py failed: {proc.stderr[-800:]}")
                    candidate_report = round_dir / "candidate_report.json"
                    candidate_report.write_text(
                        json.dumps(json.loads(proc.stdout), ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
                finally:
                    if added:
                        subprocess.run(
                            ["git", "-C", str(eff_repo_root), "worktree", "remove", "--force", str(wt_dir)],
                            capture_output=True, text=True, timeout=60,
                        )
        else:
            candidate_report = _run_analyzer(candidate_store, round_dir / "candidate_report.json")
        candidate_score = score_run(candidate_report, manifest_path, target=target_label)
        round_record["candidate_report"] = str(candidate_report)
        round_record["candidate_score"] = candidate_score

        # Stage 5: Strict promotion / rollback gate
        effective_hardening_root = mock_hardening_root or (
            HERE.parent / "rsi-mock/mock-hardening"
            if (HERE.parent / "rsi-mock/mock-hardening").is_dir()
            else None
        )
        effective_promote = strategy_decision.get("promotion_mode", "IMMEDIATE") == "IMMEDIATE"
        gate_res = evaluate_gate(
            methods_base,
            methods_store,
            candidate_store,
            baseline_score=baseline_score,
            candidate_score=candidate_score,
            worktree_patch=patch_path,
            repo_root=repo_root or HERE.parent,
            mock_gate_path=mock_gate_path,
            mock_hardening_root=effective_hardening_root,
            run_tests=run_tests,
            promote=effective_promote,
            log_path=log_path,
        )
        round_record["gate"] = gate_res
        if gate_res["passed"] and not effective_promote:
            staged_dir = round_dir / "staged_candidate"
            staged_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(candidate_store, staged_dir / "learned_methods.json")
            if patch_path is not None and patch_path.is_file():
                shutil.copy2(patch_path, staged_dir / "code.patch")
            round_record["staged_dir"] = str(staged_dir)
        rounds.append(round_record)

        if gate_res["passed"]:
            if not effective_promote:
                stop_reason = "staged_candidate_for_batch_regression"
                break
            if gate_res.get("generation") is not None:
                promoted_generations.append(int(gate_res["generation"]))
            if candidate_score["false_positives"] == 0 and not candidate_score["missed_confirmed"]:
                stop_reason = "promoted_and_converged"
                break
        else:
            stop_reason = "gate_rejected_rolled_back"
            break

    summary = {
        "target": target_label,
        "target_repo": str(target_repo),
        "methods_store": str(methods_store),
        "iterations_run": len(rounds),
        "promoted_generations": promoted_generations,
        "stop_reason": stop_reason,
        "converged": stop_reason in ("promoted_and_converged", "no_actionable_verified_feedback"),
        "rounds": rounds,
    }
    summary_path = work_dir / "inner_loop_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inner-loop RSI self-iteration orchestrator for a single local codebase")
    parser.add_argument("target_repo", type=Path, help="Local codebase or git repository to analyze and self-iterate on")
    parser.add_argument("--work-dir", type=Path, required=True, help="Workspace directory for round artifacts and summary")
    parser.add_argument("--target", help="Optional target label in manifest.tsv (defaults to target_repo basename)")
    parser.add_argument("--methods-base", type=Path, default=RESOURCES_DIR / "methods.json")
    parser.add_argument("--methods-store", type=Path, default=RESOURCES_DIR / "learned_methods.json")
    parser.add_argument("--log", type=Path, default=RESOURCES_DIR / "iteration_log.jsonl")
    parser.add_argument("--max-iterations", type=int, default=3)
    parser.add_argument("--executor", choices=("auto", "local", "rsimock", "remote_rsimock"), default="auto")
    parser.add_argument("--remote-mock", help="Remote SSH[:container] for rsi-mock execution (e.g. server182:gq-vllm-backup)")
    parser.add_argument("--remote-workspace-host", default="/root/gq_workspace")
    parser.add_argument("--remote-workspace-container", default="/workspace")
    parser.add_argument("--provider", choices=("antigravity", "codex", "chat"), default="antigravity")
    parser.add_argument("--model", help="Model name for analysis, probe synthesis, and reflection")
    parser.add_argument("--base", dest="base_ref", help="Optional git base ref for PR/branch diff analysis")
    parser.add_argument("--previous-release", dest="previous_release", help="Optional git ref for direct diff without merge-base")
    parser.add_argument("--ref", dest="target_ref", help="Optional git target ref")
    parser.add_argument("--upstream", type=Path, help="Optional upstream repository path")
    parser.add_argument("--scenario", help="Optional deployment scenario hint")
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
        base_ref=args.base_ref,
        previous_release=args.previous_release,
        target_ref=args.target_ref,
        upstream=args.upstream,
        scenario=args.scenario,
        community=args.community,
        run_tests=not args.skip_tests,
        max_repro_attempts=args.max_repro_attempts,
        max_reflect_attempts=args.max_reflect_attempts,
        mock_runtime_pkgs=args.mock_runtime_pkgs,
        mock_hardening_root=args.mock_hardening_root,
        vllm_src=args.vllm_src,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["converged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
