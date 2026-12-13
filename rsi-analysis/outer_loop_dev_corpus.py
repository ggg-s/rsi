#!/usr/bin/env python3
"""Outer-loop RSI self-evolution runner over disjoint dev_corpus_v1 training suites.

Connects `eval_dev_corpus.py` directly into `rsi_analysis.evolution.outer_loop.run_goal_driven_outer_loop`
so the exact same `self_iterate.py` engine (strategy decision, method evolution, allowlisted code
evolution, isolated git worktree A/B regression gate, and quota guard) autonomously evolves RSI
on a disjoint training set without ever seeing the frozen `exam_50_suite.json`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from rsi_analysis.evolution.outer_loop import run_goal_driven_outer_loop
from rsi_analysis.paths_util import RESOURCES_DIR


def _adapt_scorecard(raw: dict[str, Any]) -> dict[str, Any]:
    """Convert eval_dev_corpus scorecard into outer_loop/self_iterate scorecard format."""
    cases: list[dict[str, Any]] = []
    for r in raw.get("results") or []:
        label = r.get("label") or "positive"
        out_raw = str(r.get("outcome") or "MISS").upper()
        if out_raw == "FP":
            outcome = "FALSE_POSITIVE"
        elif out_raw == "ERROR":
            outcome = "MISS" if label == "positive" else "TN"
        else:
            outcome = out_raw
        mj = r.get("judge") if isinstance(r.get("judge"), dict) else {}
        cases.append({
            "case_id": r["id"],
            "kind": label,
            "repo": r.get("repo"),
            "failure_mode": r.get("failure_mode"),
            "outcome": outcome,
            "expected_decision": "REQUEST_CHANGES" if label == "positive" else "APPROVE",
            "actual_decision": (
                "REQUEST_CHANGES"
                if (outcome in ("HIT", "FALSE_POSITIVE") or (r.get("supported_count") or 0) > 0)
                else "APPROVE"
            ),
            "rounds": None,
            "controller_errors": 0,
            "mechanism_judge": mj,
        })
    return {
        "suite": raw.get("suite"),
        "total_cases": len(cases),
        "positives": int(raw.get("positives") or 0),
        "hits": int(raw.get("hits") or 0),
        "recall": float(raw.get("recall") or 0.0),
        "negatives": int(raw.get("negatives") or 0),
        "false_positives": int(raw.get("false_positives") or 0),
        "fp_rate": float(raw.get("fp_rate") or 0.0),
        "errors": int(raw.get("errors") or 0),
        "by_repo": raw.get("by_repo") or {},
        "by_failure_mode": raw.get("by_failure_mode") or {},
        "cases": cases,
    }


def _make_dev_corpus_runner(
    *,
    suite_path: Path,
    provider: str,
    model: str,
    workers: int,
    upstream_vllm: Path | None,
    repo_root: Path,
):
    def _runner(store: Path, out_d: Path, patch_p: Path | None) -> dict[str, Any]:
        out_d.mkdir(parents=True, exist_ok=True)

        def _invoke(main_script: Path) -> dict[str, Any]:
            cmd = [
                sys.executable,
                str(HERE / "eval_dev_corpus.py"),
                "--suite",
                str(suite_path.resolve()),
                "--out-dir",
                str(out_d.resolve()),
                "--provider",
                provider,
                "--model",
                model,
                "--workers",
                str(workers),
                "--max-turns",
                "0",
                "--methods-store",
                str(store.resolve()),
                "--main-script",
                str(main_script.resolve()),
            ]
            if upstream_vllm and upstream_vllm.is_dir():
                cmd.extend(["--upstream-vllm", str(upstream_vllm.resolve())])
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=14400)
            sc_file = out_d / "scorecard.json"
            if proc.returncode != 0 or not sc_file.is_file():
                raise RuntimeError(
                    f"eval_dev_corpus failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-800:]}"
                )
            raw_sc = json.loads(sc_file.read_text(encoding="utf-8"))
            adapted = _adapt_scorecard(raw_sc)
            return {
                "scorecard": adapted,
                "diagnosis": {
                    "by_repo": adapted["by_repo"],
                    "by_failure_mode": adapted["by_failure_mode"],
                },
            }

        if patch_p is None:
            return _invoke(HERE / "main.py")

        # Evaluate candidate code patch in an isolated git worktree
        with tempfile.TemporaryDirectory(prefix="rsi_dev_corpus_wt_") as tmp:
            wt = Path(tmp) / "wt"
            subprocess.run(
                ["git", "-C", str(repo_root), "worktree", "add", "--detach", str(wt), "HEAD"],
                check=True,
                capture_output=True,
            )
            try:
                apply_p = subprocess.run(
                    ["git", "-C", str(wt), "apply", str(patch_p.resolve())],
                    capture_output=True,
                    text=True,
                )
                if apply_p.returncode != 0:
                    raise RuntimeError(f"Failed to apply candidate patch: {apply_p.stderr[-600:]}")
                return _invoke(wt / "rsi-analysis" / "main.py")
            finally:
                subprocess.run(
                    ["git", "-C", str(repo_root), "worktree", "remove", "--force", str(wt)],
                    capture_output=True,
                )

    return _runner


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run automated RSI outer-loop evolution on dev_corpus training suite")
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--target-recall", type=float, default=0.80)
    parser.add_argument("--max-generations", type=int, default=2)
    parser.add_argument("--provider", choices=("antigravity", "codex", "chat"), default="antigravity")
    parser.add_argument("--model", default="gemini-4-neon-medium")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--upstream-vllm", type=Path, default=None)
    parser.add_argument("--min-weekly-quota", type=int, default=20)
    parser.add_argument("--min-5h-quota", type=int, default=10)
    args = parser.parse_args(argv)

    runner = _make_dev_corpus_runner(
        suite_path=args.suite,
        provider=args.provider,
        model=args.model,
        workers=args.workers,
        upstream_vllm=args.upstream_vllm,
        repo_root=REPO_ROOT,
    )
    summary = run_goal_driven_outer_loop(
        suite_path=args.suite,
        work_dir=args.work_dir,
        target_recall=args.target_recall,
        max_generations=args.max_generations,
        repo_root=REPO_ROOT,
        methods_base=RESOURCES_DIR / "methods.json",
        methods_store=RESOURCES_DIR / "learned_methods.json",
        log_path=RESOURCES_DIR / "iteration_log.jsonl",
        provider=args.provider,
        model=args.model,
        workers=args.workers,
        run_tests=True,
        min_weekly_quota_pct=args.min_weekly_quota,
        min_5h_quota_pct=args.min_5h_quota,
        suite_runner=runner,
    )
    out_summary = args.work_dir / "outer_loop_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
