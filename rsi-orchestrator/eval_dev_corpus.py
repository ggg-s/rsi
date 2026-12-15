#!/usr/bin/env python3
"""Evaluate rsi-analysis against stratified exam suites sampled from dev_corpus_v1.jsonl.

For each exam case:
1. Checks out / resolves `eval_ref` (`<fix_commit_sha>~1`, the pre-fix snapshot) in a local
   bare git cache (fetching `--depth=2` on demand from GitHub if missing).
2. Runs `rsi-analysis/main.py` strictly offline (`--community off`) with ZERO ground-truth
   leakage (only passing the target file paths as a focused audit scope).
3. Grades positive cases with a strict, content-hashed LLM mechanism judge (`SAME_MECHANISM`
   vs `OTHER_DEFECT` / `NO_MATCH`) against the ground-truth defect + actual fix git diff,
   and grades negative (`NOT_A_BUG`) cases on zero false positives on target files.
4. Emits `<out_dir>/scorecard.json` with overall / per-repo / per-failure-mode metrics.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

from rsi_orchestrator.paths_util import ANALYSIS_MAIN
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

REPO_GITHUB_URLS: dict[str, str] = {
    "vllm-ascend": "https://github.com/vllm-project/vllm-ascend.git",
    "vllm": "https://github.com/vllm-project/vllm.git",
    "sglang": "https://github.com/sgl-project/sglang.git",
}

DEFAULT_CACHE_ROOT = Path.home() / ".cache" / "rsi-analysis" / "exam_repos"
_REPO_FETCH_LOCKS: dict[str, threading.Lock] = {}
_REPO_LOCKS_GUARD = threading.Lock()


def _get_repo_lock(repo_name: str) -> threading.Lock:
    with _REPO_LOCKS_GUARD:
        lock = _REPO_FETCH_LOCKS.get(repo_name)
        if lock is None:
            lock = threading.Lock()
            _REPO_FETCH_LOCKS[repo_name] = lock
        return lock


def _ensure_commit_available(repo_name: str, repo_path: Path, fix_sha: str, eval_ref: str) -> Path:
    """Ensure `eval_ref` (`<fix_sha>~1`) exists with full blobs in `repo_path` (thread-safe)."""
    with _get_repo_lock(repo_name):
        if not repo_path.exists():
            repo_path.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "init", "--bare", str(repo_path)], check=True, capture_output=True)
            url = REPO_GITHUB_URLS.get(repo_name)
            if url:
                subprocess.run(["git", "-C", str(repo_path), "remote", "add", "origin", url], capture_output=True)

        probe = subprocess.run(
            ["git", "-C", str(repo_path), "cat-file", "-e", f"{eval_ref}^{{commit}}"],
            capture_output=True,
        )
        if probe.returncode == 0:
            return repo_path

        url = REPO_GITHUB_URLS.get(repo_name)
        if not url:
            raise RuntimeError(f"Commit {eval_ref} not in {repo_path} and no remote URL configured for {repo_name}")

        # Fetch exact fix commit + parent (~1) WITH full blobs (no --filter=blob:none so git grep is local & fast)
        fetch = subprocess.run(
            ["git", "-C", str(repo_path), "fetch", "--depth=2", "--no-tags", url, fix_sha],
            capture_output=True,
            text=True,
            timeout=240,
        )
        if fetch.returncode != 0:
            raise RuntimeError(f"Failed to fetch {fix_sha} for {repo_name}: {(fetch.stderr or '')[-600:]}")

        probe2 = subprocess.run(
            ["git", "-C", str(repo_path), "cat-file", "-e", f"{eval_ref}^{{commit}}"],
            capture_output=True,
        )
        if probe2.returncode != 0:
            raise RuntimeError(f"Fetched {fix_sha} but parent {eval_ref} still unavailable in {repo_path}")
        return repo_path


def _read_fix_diff(repo_path: Path, fix_sha: str, target_files: list[str], max_chars: int = 6000) -> str:
    cmd = ["git", "-C", str(repo_path), "show", "--stat", "--patch", fix_sha]
    if target_files:
        cmd.extend(["--", *target_files[:4]])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout[:max_chars]
    return ""


def _build_dev_corpus_judge(provider: str, model_name: str, cache_path: Path):
    cache_lock = threading.Lock()
    cache: dict[str, dict[str, Any]] = {}
    if cache_path.is_file():
        try:
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cache.update(loaded)
        except (OSError, ValueError):
            pass

    def _save() -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(cache_path)

    sys_prompt = (
        "You are a strict, impartial software reliability benchmark judge.\n"
        "Given a Ground-Truth pre-commit defect (subject, violated_invariant, trigger_condition, causal_chain, "
        "and actual fix git diff) and candidate issues reported by an automated reviewer on the pre-fix snapshot, "
        "determine whether ANY reported issue identifies the SAME underlying defect mechanism / root cause.\n\n"
        "STRICT RULES:\n"
        "1. SAME_MECHANISM: At least one reported issue identifies the same root cause, broken invariant, "
        "or failure trigger as the ground-truth defect (proposed fix implementation may differ).\n"
        "2. OTHER_DEFECT: Reported issue(s) describe a different, unrelated defect (even in the same file).\n"
        "3. NO_MATCH: No reported issue matches the ground-truth defect.\n\n"
        "Return ONLY one raw JSON object:\n"
        '{"verdict": "SAME_MECHANISM"|"OTHER_DEFECT"|"NO_MATCH", "matched_issue_ids": ["I1"], '
        '"reason": "concise Chinese explanation (<=120 chars)"}'
    )

    if provider == "antigravity":
        from rsi_analysis.models.antigravity_model import AntigravityModel
        judge_model = AntigravityModel(model_name, timeout=120)
    elif provider == "codex":
        from rsi_analysis.models.codex_model import CodexModel
        judge_model = CodexModel(model_name, timeout=120)
    else:
        import os
        from rsi_analysis.cli.main import ChatModel
        judge_model = ChatModel(
            os.getenv("RSI_MODEL_URL", ""),
            model_name or os.getenv("RSI_MODEL", ""),
            os.getenv("RSI_API_KEY"),
            timeout=120,
        )

    def _judge(case: dict[str, Any], repo_path: Path, candidate_issues: list[dict[str, Any]]) -> dict[str, Any]:
        if not candidate_issues:
            return {"verdict": "NO_MATCH", "matched_issue_ids": [], "reason": "未报告任何候选缺陷"}

        compact = []
        for iss in candidate_issues[:10]:
            ev_paths = [
                str(e.get("path") or e.get("read_id") or "")
                for e in (iss.get("evidence") or [])
                if isinstance(e, dict)
            ][:4]
            compact.append({
                "id": str(iss.get("id") or ""),
                "status": str(iss.get("status") or ""),
                "question": str(iss.get("question") or "")[:300],
                "observation": str(iss.get("observation") or "")[:500],
                "decision": str(iss.get("decision") or "")[:500],
                "evidence_paths": ev_paths,
                "repair": iss.get("repair") if isinstance(iss.get("repair"), dict) else None,
            })

        key_obj = {
            "id": case["id"],
            "fix_sha": case["fix_commit_sha"],
            "issues": compact,
        }
        ckey = hashlib.sha256(json.dumps(key_obj, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
        with cache_lock:
            if ckey in cache:
                return dict(cache[ckey])

        fix_diff = _read_fix_diff(repo_path, case["fix_commit_sha"], case.get("target_files") or [])
        payload = {
            "ground_truth_defect": {
                "repo": case["repo"],
                "subject": case.get("subject", ""),
                "failure_mode": case.get("failure_mode", ""),
                "target_files": case.get("target_files") or [],
                "details": case.get("ground_truth") or {},
                "fix_diff": fix_diff,
            },
            "reported_issues": compact,
        }
        raw = judge_model.respond([
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ])
        text = str(raw or "").strip()
        if "```" in text:
            for chunk in text.split("```"):
                c = chunk.strip()
                if c.startswith("json"):
                    c = c[4:].strip()
                if c.startswith("{") and c.endswith("}"):
                    text = c
                    break
        lo, hi = text.find("{"), text.rfind("}")
        parsed = json.loads(text[lo : hi + 1]) if lo != -1 and hi > lo else {"verdict": "NO_MATCH", "reason": text[:120]}
        res = {
            "verdict": str(parsed.get("verdict") or "NO_MATCH").upper(),
            "matched_issue_ids": list(parsed.get("matched_issue_ids") or []),
            "reason": str(parsed.get("reason") or "")[:180],
        }
        with cache_lock:
            cache[ckey] = res
            _save()
        return res

    return _judge


def _run_one_case(
    case: dict[str, Any],
    *,
    repo_map: dict[str, Path],
    out_dir: Path,
    provider: str,
    model_name: str,
    max_turns: int,
    upstream_vllm: Path | None,
    judge_fn,
    methods_store: Path | None = None,
    main_script: Path | None = None,
) -> dict[str, Any]:
    cid = case["id"]
    repo_name = case["repo"]
    repo_path = repo_map.get(repo_name) or (DEFAULT_CACHE_ROOT / repo_name)
    case_dir = out_dir / "cases" / cid
    case_dir.mkdir(parents=True, exist_ok=True)
    report_path = case_dir / "report.json"
    log_path = case_dir / "analyze.log"

    t0 = time.time()
    try:
        _ensure_commit_available(repo_name, repo_path, case["fix_commit_sha"], case["eval_ref"])
    except Exception as exc:
        return {
            "id": cid,
            "repo": repo_name,
            "label": case["label"],
            "failure_mode": case.get("failure_mode", "NONE"),
            "outcome": "ERROR",
            "detail": f"git_fetch_failed: {exc}",
            "duration_s": round(time.time() - t0, 1),
        }

    # Cached resume if report.json already exists and is valid JSON
    report: dict[str, Any] | None = None
    if report_path.is_file() and report_path.stat().st_size > 20:
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except ValueError:
            report = None

    if report is None:
        cmd = [
            sys.executable,
            str(main_script or (ANALYSIS_MAIN)),
            str(repo_path),
            "--community",
            "off",
            "--provider",
            provider,
            "--model",
            model_name,
        ]
        if methods_store is not None:
            cmd.extend(["--methods-store", str(methods_store)])
        if case["label"] == "negative":
            # Evaluate benign `NOT_A_BUG` commits in PR-Diff mode (`--base sha~1 --ref sha`)
            # so false positives measure whether the harmless diff itself is falsely blocked.
            cmd.extend(["--base", case["eval_ref"], "--ref", case["fix_commit_sha"]])
        else:
            target_files = case.get("target_files") or []
            # Strictly zero ground-truth leakage: only provide target file scope
            scenario = (
                f"Focused reliability and correctness audit of target file(s): {', '.join(target_files)}. "
                "Inspect these files and their immediate callers/callees for real stability, crash, deadlock, "
                "memory/resource leak, contract violation, or silent-wrong-output defects."
            )
            cmd.extend(["--ref", case["eval_ref"], "--scenario", scenario])
        if max_turns > 0:
            cmd.extend(["--max-turns", str(max_turns)])
        else:
            cmd.extend(["--max-seconds", "1100"])
        if repo_name == "vllm-ascend" and upstream_vllm and upstream_vllm.is_dir():
            cmd.extend(["--upstream", str(upstream_vllm)])

        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1500)
        except subprocess.TimeoutExpired:
            return {
                "id": cid,
                "repo": repo_name,
                "label": case["label"],
                "failure_mode": case.get("failure_mode", "NONE"),
                "outcome": "ERROR",
                "detail": "main.py timed out after 1500s",
                "duration_s": round(time.time() - t0, 1),
            }
        log_path.write_text(proc.stderr or "", encoding="utf-8")
        if proc.returncode != 0 or not (proc.stdout or "").strip():
            return {
                "id": cid,
                "repo": repo_name,
                "label": case["label"],
                "failure_mode": case.get("failure_mode", "NONE"),
                "outcome": "ERROR",
                "detail": f"main.py failed (rc={proc.returncode}): {(proc.stderr or '')[-400:]}",
                "duration_s": round(time.time() - t0, 1),
            }
        report_path.write_text(proc.stdout, encoding="utf-8")
        report = json.loads(proc.stdout)

    issues = report.get("issues") or []
    actionable = [
        i for i in issues
        if str(i.get("status") or "").lower() in ("supported", "blocked")
    ]
    supported = [i for i in issues if str(i.get("status") or "").lower() == "supported"]

    if case["label"] == "positive":
        try:
            jres = judge_fn(case, repo_path, actionable)
        except Exception as exc:
            return {
                "id": cid,
                "repo": repo_name,
                "label": "positive",
                "failure_mode": case.get("failure_mode", "NONE"),
                "outcome": "ERROR",
                "detail": f"judge_failed: {exc}",
                "report_path": str(report_path),
                "duration_s": round(time.time() - t0, 1),
            }
        outcome = "HIT" if jres["verdict"] == "SAME_MECHANISM" else "MISS"
        return {
            "id": cid,
            "repo": repo_name,
            "label": "positive",
            "failure_mode": case.get("failure_mode", "NONE"),
            "investigation_status": report.get("investigation_status"),
            "supported_count": len(supported),
            "outcome": outcome,
            "judge": jres,
            "report_path": str(report_path),
            "duration_s": round(time.time() - t0, 1),
        }

    # Negative case (`NOT_A_BUG` evaluated in PR-Diff mode):
    # Count as FP only if RSI falsely blocks the benign diff (`blocking_issue_ids` or `introduced_by_pr` supported issue).
    pr_verdict = report.get("pr_verdict") or {}
    blocking_ids = [str(x) for x in (pr_verdict.get("blocking_issue_ids") or []) if x]
    intro_ids = [
        str(iss.get("id") or "")
        for iss in supported
        if str(iss.get("attribution") or "").lower() in ("introduced_by_pr", "amplified_by_pr", "")
    ]
    fp_ids = sorted(set(blocking_ids) | set(intro_ids))
    outcome = "FP" if fp_ids else "TN"
    return {
        "id": cid,
        "repo": repo_name,
        "label": "negative",
        "failure_mode": "NONE",
        "investigation_status": report.get("investigation_status"),
        "pr_decision": pr_verdict.get("decision"),
        "supported_count": len(supported),
        "outcome": outcome,
        "fp_issue_ids": fp_ids,
        "report_path": str(report_path),
        "duration_s": round(time.time() - t0, 1),
    }


def _parse_repo_map(raw: str | None) -> dict[str, Path]:
    out: dict[str, Path] = {}
    if not raw:
        return out
    for part in raw.split(","):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        out[k.strip()] = Path(v.strip()).expanduser()
    return out


def _build_scorecard(suite_path: Path, results: list[dict[str, Any]]) -> dict[str, Any]:
    ordered = sorted(results, key=lambda r: r["id"])
    pos = [r for r in ordered if r["label"] == "positive"]
    neg = [r for r in ordered if r["label"] == "negative"]
    hits = [r for r in pos if r["outcome"] == "HIT"]
    fps = [r for r in neg if r["outcome"] == "FP"]
    errs = [r for r in ordered if r["outcome"] == "ERROR"]

    by_repo: dict[str, dict[str, Any]] = {}
    for repo in sorted({r["repo"] for r in ordered}):
        rp = [r for r in pos if r["repo"] == repo]
        rn = [r for r in neg if r["repo"] == repo]
        rh = [r for r in rp if r["outcome"] == "HIT"]
        rf = [r for r in rn if r["outcome"] == "FP"]
        by_repo[repo] = {
            "positives": len(rp),
            "hits": len(rh),
            "recall": round(len(rh) / len(rp), 4) if rp else None,
            "negatives": len(rn),
            "fps": len(rf),
        }

    by_mode: dict[str, dict[str, Any]] = {}
    for mode in sorted({r["failure_mode"] for r in pos}):
        mp = [r for r in pos if r["failure_mode"] == mode]
        mh = [r for r in mp if r["outcome"] == "HIT"]
        by_mode[mode] = {
            "positives": len(mp),
            "hits": len(mh),
            "recall": round(len(mh) / len(mp), 4) if mp else None,
        }

    return {
        "suite": str(suite_path),
        "total_evaluated": len(ordered),
        "positives": len(pos),
        "hits": len(hits),
        "recall": round(len(hits) / len(pos), 4) if pos else None,
        "negatives": len(neg),
        "false_positives": len(fps),
        "fp_rate": round(len(fps) / len(neg), 4) if neg else None,
        "errors": len(errs),
        "by_repo": by_repo,
        "by_failure_mode": by_mode,
        "results": ordered,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate rsi-analysis on dev_corpus_v1 exam suites")
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--repo-map", help="Comma-separated repo=path overrides (e.g. vllm=/p1,sglang=/p2)")
    parser.add_argument("--repos", help="Comma-separated repo filter (e.g. vllm-ascend)")
    parser.add_argument("--ids", help="Comma-separated exam ID filter (e.g. EXAM-03,EXAM-04)")
    parser.add_argument("--limit", type=int, default=0, help="Optional max cases to run")
    parser.add_argument("--provider", choices=("antigravity", "codex", "chat"), default="antigravity")
    parser.add_argument("--model", default="gemini-4-neon-medium")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-turns", type=int, default=0)
    parser.add_argument("--upstream-vllm", type=Path, default=None)
    parser.add_argument("--methods-store", type=Path, default=None)
    parser.add_argument("--main-script", type=Path, default=None)
    args = parser.parse_args(argv)

    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    cases = list(suite.get("cases") or [])
    if args.repos:
        allow_repos = {r.strip() for r in args.repos.split(",") if r.strip()}
        cases = [c for c in cases if c.get("repo") in allow_repos]
    if args.ids:
        allow_ids = {i.strip() for i in args.ids.split(",") if i.strip()}
        cases = [c for c in cases if c.get("id") in allow_ids]
    if args.limit > 0:
        cases = cases[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    repo_map = _parse_repo_map(args.repo_map)
    judge_fn = _build_dev_corpus_judge(args.provider, args.model, args.out_dir / "judge_cache.json")
    sc_path = args.out_dir / "scorecard.json"

    results: list[dict[str, Any]] = []
    sc_lock = threading.Lock()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [
            pool.submit(
                _run_one_case,
                case,
                repo_map=repo_map,
                out_dir=args.out_dir,
                provider=args.provider,
                model_name=args.model,
                max_turns=args.max_turns,
                upstream_vllm=args.upstream_vllm,
                judge_fn=judge_fn,
                methods_store=args.methods_store,
                main_script=args.main_script,
            )
            for case in cases
        ]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            with sc_lock:
                results.append(res)
                scorecard = _build_scorecard(args.suite, results)
                tmp = sc_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(scorecard, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                tmp.replace(sc_path)
            print(
                f"[{len(results)}/{len(cases)}] [{res['id']}] {res['repo']} "
                f"({res['label']}/{res['failure_mode']}) -> {res['outcome']} ({res['duration_s']}s)",
                flush=True,
            )

    scorecard = _build_scorecard(args.suite, results)
    sc_path.write_text(json.dumps(scorecard, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nScorecard written to {sc_path}")
    print(
        f"Recall: {scorecard['hits']}/{scorecard['positives']} ({scorecard['recall']}), "
        f"FP: {scorecard['false_positives']}/{scorecard['negatives']} ({scorecard['fp_rate']}), "
        f"Errors: {scorecard['errors']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
