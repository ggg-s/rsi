#!/usr/bin/env python3
"""Evaluate RSI on a blame-verified Original Introducing PR-Diff suite.

Measures BOTH:
1. Strict Recall (and Semantic Recall) against the known ground-truth defect:
   - `semantic_hit`: frozen LLM-as-a-Judge verifies `SAME_MECHANISM` against `fix_diff` + `ground_truth`.
   - `strict_hit`: `semantic_hit` AND deterministic hard gates:
       (a) supported issue has evidence on the exact target path
       (b) same issue is introduced or amplified by a PR marked REQUEST_CHANGES
2. Extra / Bonus Issues Discovery:
   - Collects every non-GT `supported`/`blocked` issue reported across all PRs.
   - Runs a frozen Extra-Bug Auditor against the actual `intro_sha` PR diff to classify each
     extra finding as `REAL_EXTRA_BUG`, `PLAUSIBLE_EDGE_CASE`, or `FALSE_POSITIVE`, and
     exports a standalone `extra_bugs.md` list for manual review.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from rsi_analysis.core.assessment import build_pr_verdict, effective_issue_status, effective_issues
from rsi_orchestrator.paths_util import ANALYSIS_MAIN, RESOURCES_DIR
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

REPO_URLS: dict[str, str] = {
    "vllm-ascend": "https://github.com/vllm-project/vllm-ascend.git",
    "vllm": "https://github.com/vllm-project/vllm.git",
    "sglang": "https://github.com/sgl-project/sglang.git",
}


def _repo_origin_url(repo_name: str) -> str:
    env_key = f"RSI_{repo_name.upper().replace('-', '_')}_GIT_URL"
    if os.getenv(env_key, "").strip():
        return os.getenv(env_key, "").strip()
    mirror = os.getenv("RSI_GIT_MIRROR", "").strip().rstrip("/")
    default_url = REPO_URLS[repo_name]
    if mirror and default_url.startswith("https://github.com/"):
        return f"{mirror}/{default_url[len('https://github.com/'):]}"
    return default_url
DEFAULT_CLEAN_CACHE = Path.home() / ".cache" / "rsi-analysis" / "dev_corpus_repos"
DEFAULT_FULL_CACHE = Path.home() / ".cache" / "rsi-analysis" / "full_repos"

_REPO_LOCKS: dict[str, threading.Lock] = defaultdict(threading.Lock)


def _git(repo: Path, *args: str, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(args=["git", *args], returncode=124, stdout="", stderr="timeout")


def _ensure_clean_intro_commit(repo_name: str, clean_repo: Path, intro_sha: str) -> None:
    """Ensure `intro_sha` and `intro_sha~1` exist with FULL local trees (no promisor)."""
    with _REPO_LOCKS[repo_name]:
        if not (clean_repo / "HEAD").is_file() and not (clean_repo / ".git").exists():
            clean_repo.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "init", "--bare", str(clean_repo)],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            subprocess.run(
                ["git", "-C", str(clean_repo), "remote", "add", "origin", _repo_origin_url(repo_name)],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )

        def _has(rev: str) -> bool:
            return _git(clean_repo, "cat-file", "-e", f"{rev}^{{commit}}", timeout=15).returncode == 0

        if _has(intro_sha) and _has(f"{intro_sha}~1"):
            if _git(clean_repo, "rev-parse", "--verify", "HEAD^{commit}", timeout=10).returncode != 0:
                _git(clean_repo, "update-ref", "HEAD", intro_sha, timeout=10)
            return

        # Clean stale shallow.lock left behind if an earlier git fetch timed out
        for lock_name in ("shallow.lock", "FETCH_HEAD.lock"):
            lp = clean_repo / lock_name
            if lp.is_file():
                try:
                    lp.unlink()
                except OSError:
                    pass

        # Fetch depth=2 directly from origin into the non-promisor bare cache (with 1 retry)
        last_err = ""
        for attempt in range(2):
            p = _git(clean_repo, "fetch", "--depth=2", "origin", intro_sha, timeout=360)
            if p.returncode == 0 and _has(intro_sha) and _has(f"{intro_sha}~1"):
                if _git(clean_repo, "rev-parse", "--verify", "HEAD^{commit}", timeout=10).returncode != 0:
                    _git(clean_repo, "update-ref", "HEAD", intro_sha, timeout=10)
                return
            last_err = p.stderr.strip()[:200]
            for lock_name in ("shallow.lock", "FETCH_HEAD.lock"):
                lp = clean_repo / lock_name
                if lp.is_file():
                    try:
                        lp.unlink()
                    except OSError:
                        pass
            time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"git fetch {repo_name} {intro_sha[:10]} failed: {last_err}")


def _read_diff(repo: Path, base_ref: str, head_ref: str, files: list[str] | None = None, max_chars: int = 12000) -> str:
    cmd = ["diff", "-U3", base_ref, head_ref]
    if files:
        cmd.append("--")
        cmd.extend(files[:6])
    p = _git(repo, *cmd, timeout=60)
    if p.returncode == 0 and p.stdout:
        return p.stdout[:max_chars]
    return ""


def _make_model(provider: str, model_name: str, reasoning_effort: str | None = None):
    from rsi_analysis.cli.main import ChatModel, resolve_model_timeout
    call_timeout = resolve_model_timeout(None)
    if provider == "antigravity":
        from rsi_analysis.models.antigravity_model import AntigravityModel
        return AntigravityModel(model_name, timeout=call_timeout, reasoning_effort=reasoning_effort)
    if provider == "codex":
        from rsi_analysis.models.codex_model import CodexModel
        return CodexModel(model_name, timeout=call_timeout, reasoning_effort=reasoning_effort)
    return ChatModel(
        os.getenv("RSI_MODEL_URL", ""),
        model_name or os.getenv("RSI_MODEL", ""),
        os.getenv("RSI_API_KEY"),
        timeout=call_timeout,
        reasoning_effort=reasoning_effort,
    )


def _parse_json_response(raw: Any, fallback: dict[str, Any]) -> dict[str, Any]:
    text = re.sub(r"^(?:\s*<think>.*?</think>\s*)+", "", str(raw or ""), flags=re.DOTALL | re.IGNORECASE).strip()
    decoder = json.JSONDecoder()
    dicts: list[dict[str, Any]] = []
    pos = 0
    while True:
        idx = text.find("{", pos)
        if idx == -1:
            break
        try:
            obj, end_idx = decoder.raw_decode(text, idx)
            if isinstance(obj, dict):
                dicts.append(obj)
            pos = max(idx + 1, end_idx)
        except ValueError:
            pos = idx + 1
    for obj in reversed(dicts):
        if "verdict" in obj:
            return obj
    if dicts:
        return dicts[-1]
    out = dict(fallback)
    out["reason"] = text[:160]
    return out


def _compact_issue(iss: dict[str, Any]) -> dict[str, Any]:
    ev_paths = [
        str(e.get("path") or e.get("read_id") or "")
        for e in (iss.get("evidence") or [])
        if isinstance(e, dict)
    ][:6]
    return {
        "id": str(iss.get("id") or ""),
        "status": effective_issue_status(iss),
        "attribution": str(iss.get("attribution") or ""),
        "question": str(iss.get("question") or "")[:300],
        "observation": str(iss.get("observation") or "")[:500],
        "decision": str(iss.get("decision") or "")[:500],
        "evidence_paths": ev_paths,
        "repair": iss.get("repair") if isinstance(iss.get("repair"), dict) else None,
    }


def _build_judges(provider: str, model_name: str, cache_path: Path, reasoning_effort: str | None = None):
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

    def ask(messages):
        # Never share a stateful judge conversation across cases or worker threads.
        model = _make_model(provider, model_name, reasoning_effort=reasoning_effort)
        try:
            return model.respond(messages)
        finally:
            if hasattr(model, "close"):
                model.close()

    gt_sys = (
        "You are a strict, impartial software reliability benchmark judge.\n"
        "Given a Ground-Truth defect (original introducing PR, violated_invariant, trigger_condition, "
        "causal_chain, and actual later fix git diff) and candidate issues reported by an automated "
        "PR reviewer on the introducing PR diff, determine whether ANY reported issue identifies "
        "the SAME underlying defect mechanism / root cause.\n\n"
        "STRICT RULES:\n"
        "1. SAME_MECHANISM: At least one reported issue identifies the same root cause, broken invariant, "
        "or failure trigger as the ground-truth defect (proposed fix implementation may differ).\n"
        "2. OTHER_DEFECT: Reported issue(s) describe a different, unrelated defect (even in the same file).\n"
        "3. NO_MATCH: No reported issue matches the ground-truth defect.\n\n"
        "Return ONLY one raw JSON object:\n"
        '{"verdict": "SAME_MECHANISM"|"OTHER_DEFECT"|"NO_MATCH", "matched_issue_ids": ["I1"], '
        '"reason": "concise Chinese explanation (<=120 chars)"}'
    )

    extra_sys = (
        "You are a strict senior systems engineer auditing EXTRA defects reported by an automated PR reviewer.\n"
        "Given a PR's git diff (`intro_sha~1..intro_sha`) and ONE extra reported issue (which is NOT the "
        "labeled ground-truth bug), determine whether this extra finding is a genuine defect in the PR or a false positive.\n\n"
        "STRICT CATEGORIES:\n"
        "1. REAL_EXTRA_BUG: Clear, concrete defect (crash, hang/deadlock, resource leak, wrong output, or contract bug) "
        "directly supported by the PR diff with a realistic trigger path.\n"
        "2. PLAUSIBLE_EDGE_CASE: Technically valid risk or missing guard, but requires an uncommon/narrow condition "
        "or depends on unshown caller behavior.\n"
        "3. FALSE_POSITIVE: Misreads the code, impossible/unreachable condition, already handled by existing guards, "
        "or pure style/nitpick.\n\n"
        "Return ONLY one raw JSON object:\n"
        '{"verdict": "REAL_EXTRA_BUG"|"PLAUSIBLE_EDGE_CASE"|"FALSE_POSITIVE", '
        '"severity": "high"|"medium"|"low", "reason": "concise Chinese explanation (<=120 chars)"}'
    )

    def judge_gt(case: dict[str, Any], full_repo: Path, actionable: list[dict[str, Any]]) -> dict[str, Any]:
        if not actionable:
            return {"verdict": "NO_MATCH", "matched_issue_ids": [], "reason": "未报告任何候选缺陷"}
        compact = [_compact_issue(x) for x in actionable[:10]]
        ckey = "gt:" + hashlib.sha256(
            json.dumps({"id": case["id"], "fix": case["fix_sha"], "issues": compact}, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        with cache_lock:
            if ckey in cache:
                return dict(cache[ckey])

        target_files = [case["target_file"]] if case.get("target_file") else []
        fix_diff = _read_diff(full_repo, f"{case['fix_sha']}~1", case["fix_sha"], target_files, max_chars=9000)
        if not fix_diff and case.get("fix_sha"):
            try:
                _ensure_clean_intro_commit(case["repo"], full_repo, case["fix_sha"])
                fix_diff = _read_diff(full_repo, f"{case['fix_sha']}~1", case["fix_sha"], target_files, max_chars=9000)
                if not fix_diff and target_files:
                    fix_diff = _read_diff(full_repo, f"{case['fix_sha']}~1", case["fix_sha"], [], max_chars=9000)
            except Exception:
                pass
        if not fix_diff:
            raise ValueError("Missing reference fix diff")
        payload = {
            "ground_truth_defect": {
                "repo": case["repo"],
                "intro_subject": case.get("intro_subject", ""),
                "fix_subject": case.get("fix_subject", ""),
                "failure_mode": case.get("failure_mode", ""),
                "target_file": case.get("target_file", ""),
                "matched_buggy_line": case.get("matched_buggy_line", ""),
                "details": case.get("ground_truth") or {},
                "fix_diff": fix_diff,
            },
            "reported_issues": compact,
        }
        valid_ids = {i["id"] for i in compact}
        messages = [
            {"role": "system", "content": gt_sys},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        parsed: dict[str, Any] = {}
        last_err = "Invalid mechanism verdict"
        for attempt in range(3):
            raw = ask(messages)
            parsed = _parse_json_response(raw, {})
            verdict = str(parsed.get("verdict") or "").strip().upper()
            matched = [str(x) for x in (parsed.get("matched_issue_ids") or []) if str(x) in valid_ids]
            if verdict in ("SAME_MECHANISM", "OTHER_DEFECT", "NO_MATCH"):
                if verdict != "SAME_MECHANISM" or matched:
                    parsed["verdict"] = verdict
                    parsed["matched_issue_ids"] = matched
                    last_err = ""
                    break
                last_err = f"Unknown or missing matched_issue_ids (valid: {sorted(valid_ids)})"
            else:
                last_err = "verdict must be SAME_MECHANISM, OTHER_DEFECT, or NO_MATCH"
            if attempt < 2:
                messages = [
                    *messages,
                    {"role": "assistant", "content": str(raw or "")[:600]},
                    {"role": "user", "content": f"Format error: {last_err}. Return ONLY one valid JSON object."},
                ]
        if last_err:
            raise ValueError(last_err)
        res = {
            "verdict": parsed["verdict"],
            "matched_issue_ids": parsed["matched_issue_ids"],
            "reason": str(parsed.get("reason") or "")[:180],
        }
        with cache_lock:
            cache[ckey] = res
            _save()
        return res

    def audit_extra(case: dict[str, Any], clean_repo: Path, iss: dict[str, Any]) -> dict[str, Any]:
        compact = _compact_issue(iss)
        ckey = "extra:" + hashlib.sha256(
            json.dumps({"id": case["id"], "intro": case["intro_sha"], "issue": compact}, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        with cache_lock:
            if ckey in cache:
                return dict(cache[ckey])

        pr_diff = _read_diff(clean_repo, case["base_sha"], case["intro_sha"], max_chars=12000)
        payload = {
            "pr": {
                "repo": case["repo"],
                "intro_sha": case["intro_sha"][:10],
                "subject": case.get("intro_subject", ""),
                "pr_number": case.get("intro_pr_number"),
                "diff": pr_diff,
            },
            "reported_issue": compact,
        }
        if not pr_diff:
            raise ValueError("Missing PR diff or invalid extra audit")
        messages = [
            {"role": "system", "content": extra_sys},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        parsed: dict[str, Any] = {}
        last_err = "Invalid extra audit"
        for attempt in range(3):
            raw = ask(messages)
            parsed = _parse_json_response(raw, {})
            verdict = str(parsed.get("verdict") or "").strip().upper()
            if verdict in ("REAL_EXTRA_BUG", "PLAUSIBLE_EDGE_CASE", "FALSE_POSITIVE"):
                parsed["verdict"] = verdict
                last_err = ""
                break
            last_err = "verdict must be REAL_EXTRA_BUG, PLAUSIBLE_EDGE_CASE, or FALSE_POSITIVE"
            if attempt < 2:
                messages = [
                    *messages,
                    {"role": "assistant", "content": str(raw or "")[:600]},
                    {"role": "user", "content": f"Format error: {last_err}. Return ONLY one valid JSON object."},
                ]
        if last_err:
            raise ValueError("Missing PR diff or invalid extra audit")
        res = {
            "verdict": parsed["verdict"],
            "severity": str(parsed.get("severity") or "low").lower(),
            "reason": str(parsed.get("reason") or "")[:180],
        }
        with cache_lock:
            cache[ckey] = res
            _save()
        return res

    return judge_gt, audit_extra


def _runtime_only(report):
    """All static obligations were met. Only runtime evidence is outstanding."""
    shard = report.get("pr_sharding") or {}
    coverage = report.get("coverage") or []
    if (report.get("investigation_status") != "converged" or report.get("pending_corrections")
            or shard.get("coverage_gaps") or shard.get("unread_changed_paths")
            or not coverage or any(c.get("status") not in ("checked", "not_applicable") for c in coverage)):
        return False
    remaining = [i for i in effective_issues(report) if i["status"] in ("open", "blocked")]
    return bool(remaining) and all(
        (i["status"] == "blocked" and (i.get("blocker") or {}).get("kind") == "runtime_evidence")
        or (i["status"] == "open" and (i.get("critic_review") or {}).get("verdict") == "DOWNGRADE_NEEDS_VERIFY"
            and not (i.get("critic_review") or {}).get("incomplete"))
        for i in remaining)


def _check_strict_gates(
    case: dict[str, Any],
    report: dict[str, Any],
    actionable: list[dict[str, Any]],
    matched_ids: list[str],
) -> dict[str, Any]:
    """Deterministic hard gates on matched issue(s): file-path anchor + PR attribution."""
    target_file = str(case.get("target_file") or "")
    matches = [i for i in actionable if i.get("id") in matched_ids
               and effective_issue_status(i) == "supported"]
    anchored = [i for i in matches if target_file and any(
        isinstance(ref, dict) and ref.get("path") == target_file and ref.get("repo", "target") == "target"
        for ref in i.get("evidence") or [])]
    attributed = [i for i in anchored if i.get("attribution") in ("introduced_by_pr", "amplified_by_pr")]
    return {
        "strict_hit": bool(attributed and (report.get("pr_verdict") or {}).get("decision") == "REQUEST_CHANGES"),
        "path_ok": bool(anchored),
        "attribution_ok": bool(attributed),
    }


def _validate_inventory(cases):
    ids, heads = set(), set()
    for case in cases:
        cid, sha = case["id"], case["intro_sha"]
        if (not re.fullmatch(r"[A-Za-z0-9_-]+", cid) or cid in ids or sha in heads
                or not re.fullmatch(r"[0-9a-f]{40}", sha)
                or case["repo"] not in REPO_URLS or case["label"] not in ("positive", "negative")):
            raise ValueError("Duplicate or invalid PR-Diff case")
        ids.add(cid)
        heads.add(sha)
    if not ids:
        raise ValueError("Empty PR-Diff suite")
    return ids


def _run_inputs(args):
    entrypoint = getattr(args, "analysis_main", ANALYSIS_MAIN)
    root = entrypoint.parent
    package = root / "rsi_analysis" if (root / "rsi_analysis").exists() else root.parent
    files = [entrypoint] + sorted(p for p in package.rglob("*") if p.is_file() and p.suffix in (".py", ".md", ".json")
                   and not set(p.relative_to(package).parts).intersection({".venv", ".git", "tests", "build", "dist"}))
    code = hashlib.sha256()
    for path in files:
        code.update(str(path.relative_to(package.parent)).encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    upstream = _git(args.upstream_vllm, "rev-parse", "HEAD") if args.upstream_vllm else None
    return {"suite_sha256": hashlib.sha256(args.suite.read_bytes()).hexdigest(),
            "upstream_head": upstream.stdout.strip() if upstream and not upstream.returncode else None,
            "analyzer_sha256": code.hexdigest(), "grader_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "methods_sha256": hashlib.sha256(args.methods_store.read_bytes()).hexdigest(),
            "model": f"{args.provider}:{args.model}",
            "reasoning_effort": getattr(args, "reasoning_effort", None),
            "judge": f"{args.judge_provider or args.provider}:{args.judge_model or args.model}",
            "max_turns": args.max_turns, "audit_extras": not args.no_extra_audit,
            "upstream": str(args.upstream_vllm) if args.upstream_vllm else None}


def _run_one_case(
    case: dict[str, Any],
    *,
    clean_cache_root: Path,
    full_cache_root: Path,
    out_dir: Path,
    provider: str,
    model_name: str,
    max_turns: int,
    upstream_vllm: Path | None,
    judge_gt,
    audit_extra,
    audit_extras_enabled: bool,
    methods_store: Path,
    verify_mock: bool = False,
    executor: str = "auto",
    remote_mock: str | None = None,
    analysis_main: Path = ANALYSIS_MAIN,
    resume: bool = False,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    cid = case["id"]
    repo_name = case["repo"]
    clean_repo = clean_cache_root / repo_name
    full_repo = full_cache_root / repo_name
    case_dir = out_dir / "cases" / cid
    case_dir.mkdir(parents=True, exist_ok=True)
    report_path = case_dir / "report.json"
    log_path = case_dir / "analyze.log"

    t0 = time.time()
    try:
        _ensure_clean_intro_commit(repo_name, clean_repo, case["intro_sha"])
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

    cmd = [
        sys.executable,
        str(analysis_main),
        str(clean_repo),
        "--methods-store", str(methods_store),
        "--community",
        "off",
        "--provider",
        provider,
        "--model",
        model_name,
        "--base",
        case["base_sha"],
        "--ref",
        case["intro_sha"],
    ]
    if reasoning_effort:
        cmd.extend(["--reasoning-effort", reasoning_effort])
    if max_turns > 0:
        cmd.extend(["--max-turns", str(max_turns)])
    checkpoint = case_dir / "analysis.checkpoint.json"
    cmd.extend(["--checkpoint", str(checkpoint)])
    if resume and checkpoint.is_file():
        cmd.append("--resume")
    if repo_name == "vllm-ascend" and upstream_vllm and upstream_vllm.is_dir():
        cmd.extend(["--upstream", str(upstream_vllm)])

    # A whole-process deadline would discard the report of a progressing
    # investigation, including work done by already converged shards.
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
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
    report = json.loads(proc.stdout)
    report_path.write_text(proc.stdout, encoding="utf-8")
    usage = (report.get("model_usage") or {}).get("current_run") or {}
    stats = report.get("analysis_stats") or {}
    t_errs = int(stats.get("transport_errors") or 0)
    m_rounds = int(report.get("model_rounds") or 0)
    transport_failed = (int(usage.get("total_tokens") or 0) == 0 and t_errs > 0) or (
        report.get("investigation_status") == "interrupted" and t_errs >= max(3, m_rounds // 2)
    )
    if transport_failed and not any(i["status"] in ("supported", "blocked") for i in effective_issues(report)):
        return {
            "id": cid,
            "repo": repo_name,
            "label": case["label"],
            "failure_mode": case.get("failure_mode", "NONE"),
            "outcome": "ERROR",
            "detail": f"transport_error_interrupted (transport_errors={t_errs}/{m_rounds})",
            "duration_s": round(time.time() - t0, 1),
        }
    comparison = report.get("comparison") or {}
    critic = report.get("critic_summary") or {}
    decision = (report.get("pr_verdict") or {}).get("decision")
    if (report.get("commit", case["intro_sha"]) != case["intro_sha"]
            or (report.get("snapshots") or {}).get("target", case["intro_sha"]) != case["intro_sha"]
            or report.get("investigation_status") not in ("converged", "partial", "interrupted")
            or report.get("review_status") not in ("complete", "partial")
            or comparison.get("target_commit") != case["intro_sha"]
            or comparison.get("requested_ref") != case["base_sha"]
            or decision not in ("APPROVE", "REQUEST_CHANGES", "NEEDS_DYNAMIC_VERIFY")):
        return {"id": cid, "repo": repo_name, "label": case["label"],
                "failure_mode": case.get("failure_mode", "NONE"), "outcome": "ERROR",
                "detail": "Incomplete review or mismatched revision", "duration_s": round(time.time() - t0, 1)}

    # A partial review can contain independently decidable findings. It cannot
    # prove absence, count as complete or be used to release an evolution.
    if transport_failed:
        report["investigation_status"] = "interrupted"
    if report.get("investigation_status") != "converged" or report.get("pending_corrections"):
        report["review_status"] = "partial"
        if report.get("investigation_status") != "converged" and not any(
                i["status"] in ("supported", "blocked") for i in effective_issues(report)):
            return {"id": cid, "repo": repo_name, "label": case["label"],
                    "failure_mode": case.get("failure_mode", "NONE"), "outcome": "ERROR",
                    "detail": "Incomplete review without a decidable finding", "report_path": str(report_path),
                    "duration_s": round(time.time() - t0, 1)}

    # If investigation converged cleanly but Stage-3 Critic had a batch error/unreviewed items,
    # attempt one standalone Critic recovery pass instead of discarding the converged static report.
    if critic.get("error") or critic.get("unreviewed"):
        try:
            from contextlib import ExitStack
            from rsi_analysis.core.repo_swarm import run_critic_pass
            from rsi_analysis.inputs.repository import open_repository

            with ExitStack() as c_stack:
                c_repos = {"target": c_stack.enter_context(open_repository(clean_repo, case["intro_sha"]))}
                up_sha = (report.get("snapshots") or {}).get("upstream")
                if repo_name == "vllm-ascend" and upstream_vllm and upstream_vllm.is_dir() and up_sha:
                    c_repos["upstream"] = c_stack.enter_context(
                        open_repository(upstream_vllm, up_sha, name="upstream")
                    )
                c_model = _make_model(provider, model_name, reasoning_effort=reasoning_effort)
                try:
                    report = run_critic_pass(report, c_model, repositories=c_repos)
                finally:
                    if hasattr(c_model, "close"):
                        c_model.close()
            critic = report.get("critic_summary") or {}
            if not critic.get("error") and not critic.get("unreviewed"):
                sharding = report.get("pr_sharding") or {}
                if (report.get("investigation_status") == "converged" and not report.get("pending_corrections")
                        and not sharding.get("coverage_gaps") and not sharding.get("unread_changed_paths")
                        and not any(i["status"] in ("blocked", "open") for i in effective_issues(report))
                        and all(c.get("status") in ("checked", "not_applicable") for c in report.get("coverage") or [])):
                    report["review_status"] = "complete"
                report["pr_verdict"] = build_pr_verdict(report)
                report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except Exception as c_exc:
            print(f"[WARN] {cid}: standalone Critic recovery failed: {c_exc}", file=sys.stderr, flush=True)
            critic = report.get("critic_summary") or {}

    critic_incomplete = bool(critic.get("error") or critic.get("unreviewed") or report.get("critic_status") == "partial")
    critic_meta: dict[str, Any] = {
        "critic_status": "partial" if critic_incomplete else "complete",
        **({"critic_error": str(critic.get("error") or f"unreviewed={critic.get('unreviewed')}")[:240]}
           if critic_incomplete else {}),
    }

    issues = list(effective_issues(report))
    runtime_only = _runtime_only(report)
    if runtime_only:
        report["review_status"] = "partial"
    mock_verify_status = "not_requested"
    mock_verify_error: str | None = None
    mock_repro_summary: dict[str, Any] | None = None
    if verify_mock:
        if any(i["status"] in ("supported", "blocked", "open") for i in issues):
            try:
                from rsi_orchestrator.verification.auto_repro import verify_report
                repro = verify_report(
                    register_probes=False,
                    report_path=report_path,
                    target_repo=clean_repo,
                    out_dir=case_dir / "repro",
                    target_name=cid,
                    head_sha=case["intro_sha"],
                    executor=executor,
                    remote_mock=remote_mock,
                    provider=provider,
                    model_name=model_name,
                    reasoning_effort=reasoning_effort,
                )
                if repro.get("env_down"):
                    mock_verify_status = "env_down"
                    mock_verify_error = str(
                        (repro.get("remote_health") or {}).get("detail") or "verification_environment_down"
                    )[:400]
                    print(f"[WARN] {cid}: mock verification env_down: {mock_verify_error}", file=sys.stderr, flush=True)
                else:
                    mock_verify_status = "ok"
                    mock_repro_summary = {
                        "confirmed_ids": list(repro.get("confirmed_ids") or []),
                        "refuted_ids": list(repro.get("refuted_ids") or []),
                        "unreachable_ids": list(repro.get("unreachable_ids") or []),
                        "inconclusive_ids": list(repro.get("inconclusive_ids") or []),
                    }
                    vp = repro.get("verified_report")
                    if vp and Path(vp).is_file():
                        v_rep = json.loads(Path(vp).read_text(encoding="utf-8"))
                        missing_attr_ids = [
                            str(row.get("id") or "")
                            for row in (v_rep.get("issues") or [])
                            if effective_issue_status(row) == "supported" and not row.get("attribution")
                        ]
                        if missing_attr_ids:
                            print(
                                f"[WARN] {cid}: verified report has supported issue(s) missing attribution "
                                f"(not auto-filled): {missing_attr_ids}",
                                file=sys.stderr,
                                flush=True,
                            )
                            mock_repro_summary["missing_attribution_ids"] = missing_attr_ids
                        # Mock can update issues but cannot erase a partial static review.
                        report = {**report, "issues": v_rep.get("issues", [])}
                        issues = list(effective_issues(report))
            except Exception as exc:
                mock_verify_status = "error"
                mock_verify_error = f"{type(exc).__name__}: {exc}"[:400]
                print(f"[WARN] {cid}: verify_report failed: {mock_verify_error}", file=sys.stderr, flush=True)
        else:
            mock_verify_status = "skipped_no_actionable"

    mock_meta: dict[str, Any] = {**critic_meta, "mock_verify_status": mock_verify_status}
    if mock_verify_error is not None:
        mock_meta["mock_verify_error"] = mock_verify_error
    if mock_repro_summary is not None:
        mock_meta["mock_repro_summary"] = mock_repro_summary
    mock_meta["runtime_only"] = runtime_only
    mock_meta["pending_corrections_count"] = len(report.get("pending_corrections") or [])
    actionable = [i for i in issues if i["status"] in ("supported", "blocked", "open")]
    supported = [i for i in actionable if i["status"] == "supported"]
    blocked = [i for i in actionable if i["status"] in ("blocked", "open")]
    # Recompute blocking IDs so a stale pre-Critic REQUEST_CHANGES cannot
    # transfer support (or a negative FP) to another finding.
    valid = [i for i in issues if i["status"] != "supported" or
             i.get("attribution") in ("introduced_by_pr", "amplified_by_pr", "pre_existing")]
    pr_verdict = build_pr_verdict({**report, "issues": valid})
    report["pr_verdict"] = pr_verdict

    if case["label"] == "positive":
        try:
            jres = judge_gt(case, full_repo, actionable)
        except Exception as exc:
            return {
                "id": cid,
                "repo": repo_name,
                "label": "positive",
                "failure_mode": case.get("failure_mode", "NONE"),
                "outcome": "ERROR",
                "detail": f"judge_failed: {exc}",
                **mock_meta,
                "report_path": str(report_path),
                "duration_s": round(time.time() - t0, 1),
            }
        semantic_hit = jres["verdict"] == "SAME_MECHANISM"
        matched_ids = set(jres.get("matched_issue_ids") or [])
        strict_info = _check_strict_gates(case, report, actionable, list(matched_ids)) if semantic_hit else {
            "strict_hit": False,
            "path_ok": False,
            "attribution_ok": False,
        }
        strict_hit = bool(semantic_hit and strict_info["strict_hit"])

        extra_audits: list[dict[str, Any]] = []
        if audit_extras_enabled:
            for iss in supported:
                iid = str(iss.get("id") or "")
                if iid in matched_ids:
                    continue
                try:
                    ares = audit_extra(case, clean_repo, iss)
                except Exception as exc:
                    ares = {"verdict": "AUDIT_ERROR", "severity": "low", "reason": str(exc)[:120]}
                extra_audits.append({
                    "issue_id": iid,
                    "attribution": str(iss.get("attribution") or ""),
                    "question": str(iss.get("question") or "")[:160],
                    "decision": str(iss.get("decision") or "")[:200],
                    "evidence_paths": [
                        str(e.get("path") or "") for e in (iss.get("evidence") or []) if isinstance(e, dict)
                    ][:3],
                    "audit": ares,
                })

        pos_outcome = (
            "STRICT_HIT"
            if strict_hit
            else ("SEMANTIC_ONLY" if semantic_hit else ("NEEDS_VERIFY" if blocked else "MISS"))
        )
        return {
            "id": cid,
            "case_id": cid,
            "repo": repo_name,
            "label": "positive",
            "failure_mode": case.get("failure_mode", "NONE"),
            "intro_pr_number": case.get("intro_pr_number"),
            "intro_subject": case.get("intro_subject", ""),
            "investigation_status": report.get("investigation_status"),
            "review_status": report.get("review_status"),
            "expected_decision": "REQUEST_CHANGES",
            "actual_decision": pr_verdict.get("decision"),
            "hit": strict_hit,
            "false_positive": False,
            "rounds": int(report.get("model_rounds") or 0),
            "controller_errors": int((report.get("analysis_stats") or {}).get("controller_errors") or 0),
            "supported_count": len(supported),
            "blocked_count": len(blocked),
            "outcome": pos_outcome,
            "semantic_hit": semantic_hit,
            "strict_hit": strict_hit,
            "strict_gates": strict_info,
            "judge": jres,
            "extra_audits": extra_audits,
            **mock_meta,
            "report_path": str(report_path),
            "duration_s": round(time.time() - t0, 1),
        }

    # Negative case
    blocking_ids = [str(x) for x in (pr_verdict.get("blocking_issue_ids") or []) if x]
    intro_ids = [
        str(iss.get("id") or "")
        for iss in supported
        if str(iss.get("attribution") or "").lower() in ("introduced_by_pr", "amplified_by_pr", "")
    ]
    fp_ids = sorted(set(blocking_ids) | set(intro_ids))
    extra_audits = []
    if audit_extras_enabled and fp_ids:
        by_id = {str(i.get("id") or ""): i for i in actionable}
        for fid in fp_ids:
            iss = by_id.get(fid)
            if not iss:
                continue
            try:
                ares = audit_extra(case, clean_repo, iss)
            except Exception as exc:
                ares = {"verdict": "AUDIT_ERROR", "severity": "low", "reason": str(exc)[:120]}
            extra_audits.append({
                "issue_id": fid,
                "attribution": str(iss.get("attribution") or ""),
                "question": str(iss.get("question") or "")[:160],
                "decision": str(iss.get("decision") or "")[:200],
                "evidence_paths": [
                    str(e.get("path") or "") for e in (iss.get("evidence") or []) if isinstance(e, dict)
                ][:3],
                "audit": ares,
            })

    neg_outcome = (
        "FP"
        if fp_ids or pr_verdict.get("decision") == "REQUEST_CHANGES"
        else ("NEEDS_VERIFY" if pr_verdict.get("decision") == "NEEDS_DYNAMIC_VERIFY" else "TN")
    )
    return {
        "id": cid,
        "case_id": cid,
        "repo": repo_name,
        "label": "negative",
        "failure_mode": "NONE",
        "intro_pr_number": case.get("intro_pr_number"),
        "intro_subject": case.get("intro_subject", ""),
        "investigation_status": report.get("investigation_status"),
        "review_status": report.get("review_status"),
        "expected_decision": "APPROVE",
        "actual_decision": pr_verdict.get("decision"),
        "hit": neg_outcome == "TN",
        "false_positive": neg_outcome == "FP",
        "rounds": int(report.get("model_rounds") or 0),
        "controller_errors": int((report.get("analysis_stats") or {}).get("controller_errors") or 0),
        "supported_count": len(supported),
        "blocked_count": len(blocked),
        "fp_issue_ids": fp_ids,
        "outcome": neg_outcome,
        "extra_audits": extra_audits,
        **mock_meta,
        "report_path": str(report_path),
        "duration_s": round(time.time() - t0, 1),
    }


def _case_complete(row):
    return (row.get("outcome") != "ERROR"
            and row.get("investigation_status", "converged") == "converged"
            and not row.get("pending_corrections_count")
            and (row.get("review_status", "complete") == "complete" or row.get("runtime_only") is True)
            and row.get("critic_status", "complete") == "complete"
            and row.get("mock_verify_status") not in ("error", "env_down"))


def _retention_rate(card, baseline):
    """Compare identities, never aggregate gains. Display only, never a release credential."""
    if not baseline or not all(c.get("complete_selection") for c in (baseline, card)):
        return None
    current, prior = card.get("inputs") or {}, baseline.get("inputs") or {}
    for name in ("suite_sha256", "grader_sha256", "judge", "verify_mock", "model", "reasoning_effort",
                 "upstream", "max_turns", "audit_extras", "methods_sha256", "upstream_head", "executor",
                 "remote_mock", "workers"):
        if name not in current or name not in prior or current[name] != prior[name]:
            return None
    if not all(current[name] for name in ("suite_sha256", "grader_sha256", "judge", "model", "methods_sha256")):
        return None
    if current["upstream"] and not current["upstream_head"]:
        return None
    identities = []
    hits = []
    for run in (baseline, card):
        rows = run.get("cases", [])
        if not all(_case_complete(r) and r.get("review_status", "complete") == "complete" for r in rows):
            return None
        identities.append({r["id"]: (r["repo"], r["label"]) for r in rows})
        if len(identities[-1]) != len(rows):
            return None
        hits.append({r["id"] for r in rows if r["label"] == "positive"
                     and r.get("strict_hit") is True and r.get("outcome") == "STRICT_HIT"})
    if identities[0] != identities[1] or not hits[0]:
        return None
    return round(len(hits[0] & hits[1]) / len(hits[0]), 4)


def run_pr_diff_suite(
    *,
    suite_path: Path,
    out_dir: Path,
    provider: str = "antigravity",
    model: str = "gemini-4-neon-medium",
    reasoning_effort: str | None = None,
    methods_store: Path = RESOURCES_DIR / "learned_methods.json",
    judge_provider: str | None = None,
    judge_model: str | None = None,
    workers: int = 2,
    max_turns: int = 0,
    clean_cache_root: Path = DEFAULT_CLEAN_CACHE,
    full_cache_root: Path = DEFAULT_FULL_CACHE,
    upstream_vllm: Path | None = None,
    no_extra_audit: bool = False,
    case_ids: str = "",
    verify_mock: bool = False,
    executor: str = "auto",
    remote_mock: str | None = None,
    analysis_main: Path = ANALYSIS_MAIN,
    baseline_scorecard: Path | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    baseline = json.loads(baseline_scorecard.read_text(encoding="utf-8")) if baseline_scorecard else None
    args = argparse.Namespace(
        suite=suite_path,
        out_dir=out_dir,
        provider=provider,
        model=model,
        reasoning_effort=reasoning_effort,
        methods_store=methods_store,
        judge_provider=judge_provider,
        judge_model=judge_model,
        workers=workers,
        max_turns=max_turns,
        clean_cache_root=clean_cache_root,
        full_cache_root=full_cache_root,
        upstream_vllm=upstream_vllm,
        no_extra_audit=no_extra_audit,
        case_ids=case_ids,
        analysis_main=analysis_main,
    )
    if args.upstream_vllm and not args.upstream_vllm.is_dir():
        raise ValueError("Missing requested upstream checkout")
    if args.upstream_vllm is None:
        env_up = os.getenv("RSI_UPSTREAM_VLLM", "").strip()
        workspace_sibling = ANALYSIS_MAIN.resolve().parents[2] / "vllm"
        cand_list = [
            *([Path(env_up)] if env_up else []),
            workspace_sibling,
            Path("/vllm-workspace/vllm"),
            Path("/work/rsi-mock/mock-runtime/vllm_src"),
            args.full_cache_root / "vllm",
            args.clean_cache_root / "vllm",
        ]
        shallow_fallback: Path | None = None
        for cand_up in cand_list:
            try:
                if not cand_up.is_dir():
                    continue
                is_git = (cand_up / ".git").exists() or ((cand_up / "HEAD").is_file() and (cand_up / "objects").is_dir())
            except OSError:
                continue
            if not is_git:
                continue
            if _git(cand_up, "rev-list", "-n", "1", "--all", timeout=10).returncode != 0:
                continue
            try:
                is_shallow = (cand_up / "shallow").is_file() or (cand_up / ".git" / "shallow").is_file()
            except OSError:
                is_shallow = False
            if not is_shallow:
                sh_probe = _git(cand_up, "rev-parse", "--is-shallow-repository", timeout=5)
                is_shallow = sh_probe.returncode == 0 and sh_probe.stdout.strip().lower() == "true"
            if not is_shallow:
                args.upstream_vllm = cand_up
                break
            if shallow_fallback is None:
                shallow_fallback = cand_up
        if args.upstream_vllm is None and shallow_fallback is not None:
            args.upstream_vllm = shallow_fallback
            print(
                f"[WARN] Auto-discovered upstream vllm at {shallow_fallback} is a shallow repository; "
                f"clone a full vllm repo to {workspace_sibling} (or pass --upstream) for complete historical baseline resolution.",
                file=sys.stderr,
                flush=True,
            )
    inputs = _run_inputs(args)
    inputs.update(verify_mock=bool(verify_mock), executor=executor, remote_mock=remote_mock, workers=workers)
    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    cases = list(suite["cases"])
    inventory = _validate_inventory(cases)
    if (suite.get("total", len(cases)) != len(cases)
            or any(suite.get(key, count) != count for key, count in (
                ("positives", sum(c["label"] == "positive" for c in cases)),
                ("negatives", sum(c["label"] == "negative" for c in cases))))):
        raise ValueError("Suite inventory is incomplete")
    if args.case_ids.strip():
        wanted = {x.strip() for x in args.case_ids.split(",") if x.strip()}
        if not wanted or not wanted <= inventory:
            raise ValueError("Unknown or empty case selection")
        cases = [c for c in cases if c["id"] in wanted]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.out_dir / "run_inputs.json"
    identity = {**inputs, "selected_ids": sorted(case["id"] for case in cases)}
    if resume:
        if not manifest.is_file() or json.loads(manifest.read_text(encoding="utf-8")) != identity:
            raise ValueError("Resume requires identical PR-Diff inputs, analyzer and case selection")
    else:
        if any(args.out_dir.iterdir()):
            raise ValueError("Use a fresh PR-Diff output directory to avoid mixing runs")
        with manifest.open("x", encoding="utf-8") as fh:
            json.dump(identity, fh, indent=2)
    judge_gt, audit_extra = _build_judges(
        args.judge_provider or args.provider,
        args.judge_model or args.model,
        args.out_dir / "judge_cache.json",
        reasoning_effort=args.reasoning_effort,
    )

    results: list[dict[str, Any]] = []
    t_start = time.time()
    print(
        f"Starting PR-Diff eval: {len(cases)} cases, workers={args.workers}, "
        f"model={args.provider}:{args.model}, verify_mock={verify_mock}",
        flush=True,
    )

    case_kwargs: dict[str, Any] = dict(
        clean_cache_root=args.clean_cache_root,
        full_cache_root=args.full_cache_root,
        out_dir=args.out_dir,
        provider=args.provider,
        model_name=args.model,
        max_turns=args.max_turns,
        upstream_vllm=args.upstream_vllm,
        judge_gt=judge_gt,
        audit_extra=audit_extra,
        audit_extras_enabled=not args.no_extra_audit,
        methods_store=args.methods_store.resolve(),
    )
    if verify_mock:
        case_kwargs.update(verify_mock=True, executor=executor, remote_mock=remote_mock)
    if resume:
        case_kwargs["resume"] = True
    if analysis_main != ANALYSIS_MAIN:
        case_kwargs["analysis_main"] = analysis_main
    if args.reasoning_effort:
        case_kwargs["reasoning_effort"] = args.reasoning_effort

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {
            pool.submit(_run_one_case, c, **case_kwargs): c
            for c in cases
        }
        for fut in as_completed(futs):
            try:
                res = fut.result()
            except Exception as exc:
                case = futs[fut]
                res = {"id": case["id"], "label": case["label"], "repo": case["repo"],
                       "failure_mode": case.get("failure_mode", "NONE"), "duration_s": 0,
                       "outcome": "ERROR", "detail": str(exc)[:200]}
            results.append(res)
            print(
                f"[{len(results):02d}/{len(cases):02d}] {res['id']} ({res['repo']}/{res['label']}/{res['failure_mode']}) "
                f"-> {res['outcome']} | {res['duration_s']}s",
                flush=True,
            )

    results.sort(key=lambda r: r["id"])
    pos = [r for r in results if r["label"] == "positive"]
    neg = [r for r in results if r["label"] == "negative"]
    strict_hits = sum(1 for r in pos if r.get("strict_hit"))
    semantic_hits = sum(1 for r in pos if r.get("semantic_hit"))
    pos_err = sum(1 for r in pos if r["outcome"] == "ERROR")
    neg_fp = sum(1 for r in neg if r["outcome"] == "FP")
    neg_tn = sum(1 for r in neg if r["outcome"] == "TN")
    neg_err = sum(1 for r in neg if r["outcome"] == "ERROR")

    all_extras: list[dict[str, Any]] = []
    for r in results:
        for ex in r.get("extra_audits") or []:
            all_extras.append({
                "case_id": r["id"],
                "repo": r["repo"],
                "label": r["label"],
                "pr_number": r.get("intro_pr_number"),
                "pr_subject": r.get("intro_subject", ""),
                **ex,
            })

    extra_counts = Counter(x["audit"]["verdict"] for x in all_extras)
    by_repo: dict[str, dict[str, int]] = {}
    for repo_name in ("vllm-ascend", "vllm", "sglang"):
        rp = [r for r in pos if r["repo"] == repo_name]
        rn = [r for r in neg if r["repo"] == repo_name]
        rex = [x for x in all_extras if x["repo"] == repo_name]
        by_repo[repo_name] = {
            "pos_total": len(rp),
            "strict_hits": sum(1 for r in rp if r.get("strict_hit")),
            "semantic_hits": sum(1 for r in rp if r.get("semantic_hit")),
            "neg_total": len(rn),
            "neg_fp": sum(1 for r in rn if r["outcome"] == "FP"),
            "extra_real_bugs": sum(1 for x in rex if x["audit"]["verdict"] == "REAL_EXTRA_BUG"),
            "extra_edge_cases": sum(1 for x in rex if x["audit"]["verdict"] == "PLAUSIBLE_EDGE_CASE"),
            "extra_fp": sum(1 for x in rex if x["audit"]["verdict"] == "FALSE_POSITIVE"),
        }

    check_inputs = _run_inputs(args)
    check_inputs.update(verify_mock=bool(verify_mock), executor=executor, remote_mock=remote_mock, workers=workers)
    unchanged = inputs == check_inputs
    mock_errors = [
        {"case_id": r["id"], "status": r.get("mock_verify_status"), "error": r.get("mock_verify_error")}
        for r in results
        if r.get("mock_verify_status") in ("error", "env_down")
    ]
    mock_ok = (not verify_mock) or (len(mock_errors) == 0)
    critic_incomplete_cases = sum(1 for r in results if r.get("critic_status") == "partial")
    completed = sum(_case_complete(row) for row in results)
    complete = (unchanged and mock_ok and critic_incomplete_cases == 0 and not (pos_err or neg_err)
                and completed == len(results) == len(cases)
                and {row["id"] for row in results} == {case["id"] for case in cases})
    strict_recall = round(strict_hits / len(pos), 4) if pos else 0.0
    semantic_recall = round(semantic_hits / len(pos), 4) if pos else 0.0
    scorecard = {
        "inputs": inputs, "inputs_unchanged": unchanged, "expected_cases": len(inventory),
        "complete_selection": complete,
        "reviews_complete": complete and all(r.get("review_status", "complete") == "complete" for r in results),
        "complete_full_run": complete and bool(pos and neg) and {r["id"] for r in results} == inventory,
        "suite": str(args.suite),
        "model": f"{args.provider}:{args.model}",
        "total_cases": len(results),
        "recall": strict_recall,
        "defect_recall": semantic_recall,
        "false_positives": neg_fp,
        "total_controller_errors": sum(int(r.get("controller_errors") or 0) for r in results),
        "elapsed_s": round(time.time() - t_start, 1),
        "critic_incomplete_cases": critic_incomplete_cases,
        "mock_verification": {
            "enabled": bool(verify_mock),
            "verified_cases": sum(1 for r in results if r.get("mock_verify_status") == "ok"),
            "skipped_cases": sum(1 for r in results if r.get("mock_verify_status") == "skipped_no_actionable"),
            "error_cases": sum(1 for r in results if r.get("mock_verify_status") == "error"),
            "env_down_cases": sum(1 for r in results if r.get("mock_verify_status") == "env_down"),
            "errors": mock_errors,
        },
        "positive": {
            "total": len(pos),
            "strict_hits": strict_hits,
            "strict_recall": strict_recall,
            "semantic_hits": semantic_hits,
            "semantic_recall": semantic_recall,
            "needs_verify": sum(1 for r in pos if r.get("outcome") == "NEEDS_VERIFY"),
            "partial_reviews": sum(1 for r in pos if r.get("review_status") == "partial"),
            "errors": pos_err,
        },
        "negative": {
            "total": len(neg),
            "tn": neg_tn,
            "fp": neg_fp,
            "fp_rate": round(neg_fp / len(neg), 4) if neg else 0.0,
            "needs_verify": sum(1 for r in neg if r.get("outcome") == "NEEDS_VERIFY"),
            "partial_reviews": sum(1 for r in neg if r.get("review_status") == "partial"),
            "errors": neg_err,
        },
        "extra_issues": {
            "evidence": "llm_audit_only", "audit_errors": extra_counts.get("AUDIT_ERROR", 0),
            "total_audited": len(all_extras),
            "real_extra_bugs": extra_counts.get("REAL_EXTRA_BUG", 0),
            "plausible_edge_cases": extra_counts.get("PLAUSIBLE_EDGE_CASE", 0),
            "false_positives": extra_counts.get("FALSE_POSITIVE", 0),
        },
        "by_repo": by_repo,
        "cases": results,
    }
    # Keep legacy scorecard detail available to diagnostics and independent gates.
    retention = _retention_rate(scorecard, baseline)
    scorecard["core_metrics"] = {
        "strict_recall": strict_recall if pos else None,
        "false_positives": neg_fp if neg else None,
        "retention_rate": retention,
        "completion_rate": round(completed / len(cases), 4) if cases else None,
    }
    sc_path = args.out_dir / "scorecard.json"
    sc_path.write_text(json.dumps(scorecard, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    eb_lines = [
        "# RSI PR-Diff 额外发现新问题审计清单",
        "",
        f"- **审计额外缺陷总数**：{len(all_extras)}",
        f"- **模型判为真实、待独立复现（`REAL_EXTRA_BUG`）**：**{extra_counts.get('REAL_EXTRA_BUG', 0)}**",
        f"- **合理边缘隐患（`PLAUSIBLE_EDGE_CASE`）**：**{extra_counts.get('PLAUSIBLE_EDGE_CASE', 0)}**",
        f"- **误报（`FALSE_POSITIVE`）**：**{extra_counts.get('FALSE_POSITIVE', 0)}**",
        "",
        "| Case | 仓库 | PR | Issue | 审计结论 | 严重度 | 证据文件 | 结论摘要 | 审计理由 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for x in all_extras:
        if x["audit"]["verdict"] not in ("REAL_EXTRA_BUG", "PLAUSIBLE_EDGE_CASE"):
            continue
        pr_tag = f"#{x['pr_number']}" if x.get("pr_number") else "-"
        ev = ", ".join(x.get("evidence_paths") or [])[:50].replace("|", " ")
        dec = (x.get("decision") or x.get("question") or "")[:65].replace("|", " ").replace("\n", " ")
        rea = (x["audit"].get("reason") or "")[:70].replace("|", " ").replace("\n", " ")
        eb_lines.append(
            f"| {x['case_id']} | `{x['repo']}` | `{pr_tag}` | `{x['issue_id']}` | "
            f"`{x['audit']['verdict']}` | `{x['audit'].get('severity', '-')}` | `{ev}` | {dec} | {rea} |"
        )
    eb_path = args.out_dir / "extra_bugs.md"
    eb_path.write_text("\n".join(eb_lines) + "\n", encoding="utf-8")

    recall_text = f"{strict_hits}/{len(pos)} ({strict_recall:.1%})" if pos else "n/a"
    fp_text = f"{neg_fp}/{len(neg)}" if neg else "n/a"
    retention_text = f"{retention:.1%}" if retention is not None else "n/a"
    print(f"Strict Recall {recall_text} | Neg FP {fp_text} | Retention {retention_text} | "
          f"Completion {completed}/{len(cases)}", flush=True)
    print(f"WROTE: {sc_path} and {eb_path}", flush=True)
    return scorecard


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate RSI on verified Original Introducing PR-Diff suite")
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--baseline-scorecard", type=Path,
                        help="Optional comparable PR-Diff scorecard for reporting retention only")
    parser.add_argument("--provider", default="antigravity")
    parser.add_argument("--model", default="gemini-4-neon-high")
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high", "xhigh", "max", "ultra"), default=None)
    parser.add_argument("--methods-store", type=Path, default=RESOURCES_DIR / "learned_methods.json")
    parser.add_argument("--judge-provider", default=None)
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-turns", type=int, default=0,
                        help="Optional analysis call limit. Zero uses natural convergence without a deadline.")
    parser.add_argument("--resume", action="store_true",
                        help="Resume the same run from validated per-case and per-shard checkpoints")
    parser.add_argument("--clean-cache-root", type=Path, default=DEFAULT_CLEAN_CACHE)
    parser.add_argument("--full-cache-root", type=Path, default=DEFAULT_FULL_CACHE)
    parser.add_argument("--upstream-vllm", type=Path, default=None)
    parser.add_argument("--no-extra-audit", action="store_true")
    parser.add_argument("--case-ids", default="")
    parser.add_argument("--verify-mock", action="store_true")
    parser.add_argument("--executor", default="auto")
    parser.add_argument("--remote-mock", default=None)
    args = parser.parse_args(argv)
    scorecard = run_pr_diff_suite(
        suite_path=args.suite,
        baseline_scorecard=args.baseline_scorecard,
        out_dir=args.out_dir,
        provider=args.provider,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        methods_store=args.methods_store,
        judge_provider=args.judge_provider,
        judge_model=args.judge_model,
        workers=args.workers,
        max_turns=args.max_turns,
        clean_cache_root=args.clean_cache_root,
        full_cache_root=args.full_cache_root,
        upstream_vllm=args.upstream_vllm,
        no_extra_audit=args.no_extra_audit,
        case_ids=args.case_ids,
        resume=args.resume,
        verify_mock=args.verify_mock,
        executor=args.executor,
        remote_mock=args.remote_mock,
    )
    return 0 if scorecard.get("complete_selection") else 1


if __name__ == "__main__":
    raise SystemExit(main())
