#!/usr/bin/env python3
"""Strictly line-attributed introducing-PR miner from dev_corpus_v1.jsonl.

For each high-confidence `REAL_BUG` fix commit in `dev_corpus_v1.jsonl`, traces the exact
deleted/modified buggy lines on `<fix_sha>~1` via `git blame --porcelain` on full-history
local git repositories to find the exact original bug-introducing PR commit (`intro_sha`).

Strict 4-point verification guarantees every positive case is an authentic introducing PR:
1. Non-trivial deleted/modified lines exist in `git diff <fix_sha>~1 <fix_sha> -- <file>`.
2. Dominant `intro_sha` owns >= 70% of the blamed buggy lines (100% if <= 3 lines).
3. `intro_sha` is a single-parent, non-revert, focused commit (1..20 files, <=1200 diff lines)
   that is a strict ancestor of `<fix_sha>~1`.
4. `git diff <intro_sha>~1 <intro_sha> -- <file>` literally ADDED (`+`) at least one of the
   exact blamed buggy lines or `old_code_evidence` snippets.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import rsi_orchestrator  # Resolve sibling sources when running from a checkout.

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_PR_NUM_RE = re.compile(r"\(#(\d+)\)")
_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")


def _structure_skeleton(line: str) -> str:
    """Replace identifiers with placeholder tokens to detect pure variable-rename edits."""
    return re.sub(r"\s+", " ", _IDENT_RE.sub("ID", line.strip()))


def _build_intro_verifier(provider: str, model_name: str):
    if provider == "antigravity":
        from rsi_analysis.models.antigravity_model import AntigravityModel
        model = AntigravityModel(model_name, timeout=90)
    elif provider == "codex":
        from rsi_analysis.models.codex_model import CodexModel
        model = CodexModel(model_name, timeout=90)
    else:
        from rsi_analysis.cli.main import ChatModel
        model = ChatModel(
            os.getenv("RSI_MODEL_URL", ""),
            model_name or os.getenv("RSI_MODEL", ""),
            os.getenv("RSI_API_KEY"),
            timeout=90,
        )

    sys_prompt = (
        "You are a strict git-forensics auditor verifying whether a candidate introducing commit (`intro_sha`) "
        "ACTUALLY introduced a known bug that was later fixed by `fix_sha`.\n\n"
        "STRICT RULES:\n"
        "1. Return INTRODUCED ONLY if `intro_sha`'s diff genuinely introduced or created the buggy behavior "
        "compared to `intro_sha~1` (a code reviewer inspecting ONLY `intro_sha`'s diff + target repo could "
        "legitimately attribute this defect as introduced/amplified by `intro_sha`).\n"
        "2. Return NOT_INTRODUCED if `intro_sha` merely:\n"
        "   - renamed variables or refactored without changing the buggy runtime behavior (behaviorally equivalent to `intro_sha~1`),\n"
        "   - re-indented or moved pre-existing buggy code into an if/else branch,\n"
        "   - was an unrelated older commit whose line happened to be edited when `fix_sha` later fixed a newer feature.\n\n"
        "Return ONLY one raw JSON object:\n"
        '{"verdict": "INTRODUCED"|"NOT_INTRODUCED", "reason": "concise Chinese explanation (<=100 chars)"}'
    )

    def _verify(repo: Path, intro_sha: str, fix_sha: str, rel_file: str, intro_subject: str, fix_subject: str, gt: dict) -> dict[str, Any]:
        idiff = _git(repo, "diff", "-U3", f"{intro_sha}~1", intro_sha, "--", rel_file, timeout=45)
        fdiff = _git(repo, "diff", "-U3", f"{fix_sha}~1", fix_sha, "--", rel_file, timeout=45)
        payload = {
            "target_file": rel_file,
            "intro_subject": intro_subject,
            "intro_diff": (idiff.stdout or "")[:8000],
            "fix_subject": fix_subject,
            "fix_diff": (fdiff.stdout or "")[:5000],
            "ground_truth": {
                "violated_invariant": gt.get("violated_invariant", ""),
                "trigger_condition": gt.get("trigger_condition", ""),
                "old_code_evidence": gt.get("old_code_evidence", []),
            },
        }
        raw = model.respond([
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ])
        text = str(raw or "").strip()
        lo, hi = text.find("{"), text.rfind("}")
        if lo != -1 and hi > lo:
            try:
                parsed = json.loads(text[lo : hi + 1])
                return {
                    "verdict": str(parsed.get("verdict") or "NOT_INTRODUCED").upper(),
                    "reason": str(parsed.get("reason") or "")[:140],
                }
            except ValueError:
                pass
        return {"verdict": "NOT_INTRODUCED", "reason": f"parse_failed: {text[:80]}"}

    return _verify

MODES = (
    "HANG_DEADLOCK",
    "MEM_OR_RESOURCE_LEAK",
    "CRASH",
    "SILENT_WRONG_OUTPUT",
    "CONTRACT_VIOLATION",
)


def _is_runtime_src(path: str) -> bool:
    p = path.lower()
    if not p.endswith((".py", ".cpp", ".cu", ".h", ".hpp")):
        return False
    bad = ("test/", "tests/", "benchmark/", "benchmarks/", "examples/", "docs/", "setup.py")
    return not any(b in p for b in bad)


def _is_meaningful_code_line(text: str) -> bool:
    s = text.strip()
    if not s or len(s) < 6:
        return False
    if s.startswith(("#", "//", "/*", "*", '"""', "'''")):
        return False
    if s.startswith(("import ", "from ", "pass", "return None")):
        return False
    return True


def _git(repo: Path, *args: str, timeout: int = 30) -> subprocess.CompletedProcess[str]:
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


def _extract_deleted_old_lines(repo: Path, fix_sha: str, rel_file: str) -> list[tuple[int, str]]:
    """Return `(old_line_no, code_text)` for meaningful lines deleted/modified by `fix_sha`."""
    p = _git(repo, "diff", "-U0", f"{fix_sha}~1", fix_sha, "--", rel_file)
    if p.returncode != 0 or not p.stdout:
        return []
    out: list[tuple[int, str]] = []
    cur_old = 0
    for ln in p.stdout.splitlines():
        m = _HUNK_RE.match(ln)
        if m:
            cur_old = int(m.group(1))
            continue
        if ln.startswith("---") or ln.startswith("+++"):
            continue
        if ln.startswith("-"):
            code = ln[1:]
            if _is_meaningful_code_line(code):
                out.append((cur_old, code.strip()))
            cur_old += 1
        elif not ln.startswith("+"):
            cur_old += 1
    return out


def _blame_lines(repo: Path, rev: str, rel_file: str, line_nos: list[int]) -> Counter[str]:
    counts: Counter[str] = Counter()
    if not line_nos:
        return counts
    # `-w` ignores pure whitespace/re-indentation commits (e.g. re-indenting existing code into an else branch).
    cmd = ["blame", "-w", "--first-parent", "--porcelain"]
    for ln in line_nos[:6]:
        cmd.extend(["-L", f"{ln},{ln}"])
    cmd.extend([rev, "--", rel_file])
    p = _git(repo, *cmd, timeout=45)
    if p.returncode != 0:
        return counts
    for raw in p.stdout.splitlines():
        if re.match(r"^[0-9a-f]{40} \d+ \d+", raw):
            sha = raw.split()[0]
            counts[sha] += 1
    return counts


def _select_blame_lines(
    del_lines: list[tuple[int, str]],
    old_evidence: list[str],
    limit: int = 6,
) -> list[tuple[int, str]]:
    """Prioritize deleted lines matching `old_code_evidence`, then longest specific lines."""
    ev_strs = [str(e).strip() for e in old_evidence if len(str(e).strip()) >= 8]
    matched = [item for item in del_lines if any(ev in item[1] or item[1] in ev for ev in ev_strs)]
    if matched:
        rest = [item for item in del_lines if item not in matched]
        rest.sort(key=lambda x: len(x[1]), reverse=True)
        return (matched + rest)[:limit]
    ordered = sorted(del_lines, key=lambda x: len(x[1]), reverse=True)
    return ordered[:limit]


def _verify_intro_commit(
    repo: Path,
    intro_sha: str,
    fix_sha: str,
    rel_file: str,
    blamed_texts: list[str],
    old_evidence: list[str],
) -> dict[str, Any] | None:
    if intro_sha == fix_sha:
        return None
    # Single parent & subject check
    meta = _git(repo, "show", "-s", "--format=%P%n%s", intro_sha)
    if meta.returncode != 0:
        return None
    meta_lines = meta.stdout.splitlines()
    if len(meta_lines) < 2:
        return None
    parents = meta_lines[0].strip().split()
    subject = meta_lines[1].strip()
    if len(parents) != 1:
        return None
    if subject.lower().startswith(("revert ", "merge ")):
        return None

    # Strict ancestor check
    anc = _git(repo, "merge-base", "--is-ancestor", intro_sha, f"{fix_sha}~1")
    if anc.returncode != 0:
        return None

    # Focused PR size check (avoid massive repo-wide reformats / initial imports)
    ns = _git(repo, "diff", "--numstat", f"{intro_sha}~1", intro_sha)
    if ns.returncode != 0:
        return None
    files: list[str] = []
    total_churn = 0
    for row in ns.stdout.splitlines():
        parts = row.split("\t")
        if len(parts) < 3:
            continue
        files.append(parts[2])
        if parts[0].isdigit():
            total_churn += int(parts[0])
        if parts[1].isdigit():
            total_churn += int(parts[1])
    if not (1 <= len(files) <= 20) or not (3 <= total_churn <= 1200):
        return None
    if rel_file not in files:
        return None

    # Direct evidence check: `intro_sha` MUST literally add (`+`) at least one blamed buggy line
    # that was NOT merely re-indented/moved from an identical `-` line in the same file diff.
    idiff = _git(repo, "diff", "-U0", f"{intro_sha}~1", intro_sha, "--", rel_file)
    if idiff.returncode != 0 or not idiff.stdout:
        return None
    removed_lines = [
        ln[1:].strip()
        for ln in idiff.stdout.splitlines()
        if ln.startswith("-") and not ln.startswith("---") and len(ln[1:].strip()) >= 6
    ]
    removed_set = set(removed_lines)
    removed_skeletons = {_structure_skeleton(x) for x in removed_lines}
    added_lines = [
        ln[1:].strip()
        for ln in idiff.stdout.splitlines()
        if ln.startswith("+")
        and not ln.startswith("+++")
        and len(ln[1:].strip()) >= 6
        and ln[1:].strip() not in removed_set
        and _structure_skeleton(ln[1:].strip()) not in removed_skeletons
    ]
    added_set = set(added_lines)

    matched_line: str | None = None
    for bt in blamed_texts:
        if bt in added_set or any(bt in al for al in added_lines):
            matched_line = bt
            break
    if matched_line is None:
        for ev in old_evidence:
            evs = str(ev).strip()
            if len(evs) >= 8 and any(evs in al for al in added_lines):
                matched_line = evs
                break
    if matched_line is None:
        return None

    m_pr = _PR_NUM_RE.search(subject)
    return {
        "intro_sha": intro_sha,
        "base_sha": f"{intro_sha}~1",
        "intro_subject": subject,
        "intro_pr_number": int(m_pr.group(1)) if m_pr else None,
        "intro_files_count": len(files),
        "intro_total_churn": total_churn,
        "intro_changed_files": files,
        "matched_buggy_line": matched_line[:160],
    }


def _verify_negative_commit(repo: Path, sha: str, target_files: list[str]) -> dict[str, Any] | None:
    meta = _git(repo, "show", "-s", "--format=%P%n%s", sha)
    if meta.returncode != 0:
        return None
    lines = meta.stdout.splitlines()
    if len(lines) < 2:
        return None
    parents = lines[0].strip().split()
    subject = lines[1].strip()
    if len(parents) != 1 or subject.lower().startswith(("revert ", "merge ")):
        return None
    ns = _git(repo, "diff", "--numstat", f"{sha}~1", sha)
    if ns.returncode != 0:
        return None
    files = [r.split("\t")[2] for r in ns.stdout.splitlines() if len(r.split("\t")) >= 3]
    if not (1 <= len(files) <= 15):
        return None
    if not any(f in files for f in target_files):
        return None
    m_pr = _PR_NUM_RE.search(subject)
    return {
        "intro_sha": sha,
        "base_sha": f"{sha}~1",
        "intro_subject": subject,
        "intro_pr_number": int(m_pr.group(1)) if m_pr else None,
        "intro_files_count": len(files),
        "intro_changed_files": files,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Mine strictly blame-verified introducing PRs from dev_corpus_v1.jsonl")
    parser.add_argument("--corpus", type=Path, default=None)
    parser.add_argument("--audit-suite", type=Path, default=None, help="Audit an existing pr_diff_suite.json for blame drift")
    parser.add_argument("--repos-root", type=Path, default=Path.home() / ".cache/rsi-analysis/full_repos")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pos-per-repo", type=int, default=14)
    parser.add_argument("--neg-per-repo", type=int, default=3)
    parser.add_argument("--verify-with-llm", action="store_true")
    parser.add_argument("--provider", default="antigravity")
    parser.add_argument("--model", default="gemini-4-neon-low")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    if args.audit_suite is not None:
        suite = json.loads(args.audit_suite.read_text(encoding="utf-8"))
        verifier = _build_intro_verifier(args.provider, args.model)
        pos_cases = [c for c in suite["cases"] if c["label"] == "positive"]
        neg_cases = [c for c in suite["cases"] if c["label"] == "negative"]
        audit_results: dict[str, dict[str, Any]] = {}

        def _audit_one(c: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            repo = Path(c.get("repo_path") or (args.repos_root / c["repo"]))
            try:
                res = verifier(
                    repo,
                    c["intro_sha"],
                    c["fix_sha"],
                    c["target_file"],
                    c.get("intro_subject", ""),
                    c.get("fix_subject", ""),
                    c.get("ground_truth") or {},
                )
            except Exception as exc:
                res = {"verdict": "ERROR", "reason": str(exc)[:120]}
            return c["id"], res

        print(f"Auditing {len(pos_cases)} positive cases with {args.provider}:{args.model}...", flush=True)
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = [pool.submit(_audit_one, c) for c in pos_cases]
            for fut in as_completed(futs):
                cid, res = fut.result()
                audit_results[cid] = res
                print(f"  {cid} -> {res['verdict']} | {res['reason']}", flush=True)

        clean_cases: list[dict[str, Any]] = []
        rejected: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for c in suite["cases"]:
            if c["label"] != "positive":
                clean_cases.append(c)
                continue
            ares = audit_results.get(c["id"], {"verdict": "NOT_INTRODUCED", "reason": "missing"})
            c2 = {**c, "intro_audit": ares}
            if ares["verdict"] == "INTRODUCED":
                clean_cases.append(c2)
            else:
                rejected.append((c2, ares))

        args.out_dir.mkdir(parents=True, exist_ok=True)
        verified_suite = {
            **suite,
            "name": suite.get("name", "pr_diff_suite") + "_verified",
            "total": len(clean_cases),
            "positives": sum(1 for x in clean_cases if x["label"] == "positive"),
            "negatives": len(neg_cases),
            "rejected_count": len(rejected),
            "cases": clean_cases,
        }
        vjson = args.out_dir / "pr_diff_suite_verified.json"
        vjson.write_text(json.dumps(verified_suite, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        md = [
            "# 原始引入 PR-Diff 考卷二次入卷审计报告",
            "",
            f"- **审计正样本总数**：{len(pos_cases)}",
            f"- **确认为真实引入 PR（`INTRODUCED`）**：**{verified_suite['positives']}**",
            f"- **识别为 `git blame` 追偏/非引入（`NOT_INTRODUCED`）**：**{len(rejected)}**",
            "",
            "| ID | 仓库 | 故障模式 | 原始 PR | 审计判定 | 理由 |",
            "|---|---|---|---|---|---|",
        ]
        for c in pos_cases:
            ares = audit_results.get(c["id"], {})
            pr_tag = f"#{c['intro_pr_number']}" if c.get("intro_pr_number") else c["intro_sha"][:10]
            md.append(
                f"| {c['id']} | `{c['repo']}` | `{c['failure_mode']}` | `{pr_tag}` | "
                f"`{ares.get('verdict', '-')}` | {str(ares.get('reason', '')).replace('|', ' ')} |"
            )
        amd = args.out_dir / "audit_report.md"
        amd.write_text("\n".join(md) + "\n", encoding="utf-8")
        print(f"WROTE: {vjson} ({verified_suite['positives']} verified pos, {len(rejected)} rejected) and {amd}", flush=True)
        return 0

    if args.corpus is None:
        raise ValueError("--corpus is required unless --audit-suite is specified")
    verifier = _build_intro_verifier(args.provider, args.model) if args.verify_with_llm else None

    pos_candidates: dict[str, dict[str, list[tuple[dict, dict]]]] = defaultdict(lambda: defaultdict(list))
    neg_candidates: dict[str, list[tuple[dict, list[dict]]]] = defaultdict(list)

    with args.corpus.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            repo = d.get("repo")
            if repo not in ("vllm-ascend", "vllm", "sglang"):
                continue
            if not d.get("pre_sha_checked") or d.get("diff_truncated"):
                continue
            fvs = d.get("file_verdicts") or []
            if not fvs:
                continue

            real_fvs = [
                fv for fv in fvs
                if fv.get("verdict") == "REAL_BUG"
                and fv.get("confidence") == "high"
                and not (fv.get("needed_context") or [])
                and _is_runtime_src(fv.get("file") or "")
                and fv.get("failure_mode") in MODES
                and isinstance(fv.get("pre_commit_defect"), dict)
                and len(fv["pre_commit_defect"].get("causal_chain") or []) >= 2
                and bool(fv["pre_commit_defect"].get("violated_invariant"))
            ]
            if real_fvs and len(real_fvs) <= 3:
                pos_candidates[repo][real_fvs[0]["failure_mode"]].append((d, real_fvs[0]))
                continue

            if all(fv.get("verdict") == "NOT_A_BUG" and fv.get("confidence") == "high" for fv in fvs):
                rt = [fv for fv in fvs if _is_runtime_src(fv.get("file") or "")]
                if 1 <= len(rt) <= 3:
                    neg_candidates[repo].append((d, rt))

    def _mine_one_repo(repo_idx: int, repo_name: str) -> tuple[str, list[dict[str, Any]], dict[str, int]]:
        repo_path = args.repos_root / repo_name
        if not repo_path.is_dir():
            raise RuntimeError(f"Full bare repo not found: {repo_path}")

        local_rng = random.Random(args.seed + repo_idx)
        local_seen: set[str] = set()
        mode_buckets = {}
        for m in MODES:
            b = list(pos_candidates[repo_name][m])
            local_rng.shuffle(b)
            mode_buckets[m] = b

        chosen_pos: list[dict[str, Any]] = []
        tried = 0
        print(f"[{repo_name}] start mining (target {args.pos_per_repo} pos + {args.neg_per_repo} neg)", flush=True)
        while len(chosen_pos) < args.pos_per_repo:
            progressed = False
            for m in MODES:
                if len(chosen_pos) >= args.pos_per_repo:
                    break
                bucket = mode_buckets[m]
                while bucket:
                    d, fv = bucket.pop()
                    tried += 1
                    if tried % 10 == 0:
                        print(
                            f"[{repo_name}] scanned={tried} found_pos={len(chosen_pos)}/{args.pos_per_repo}",
                            flush=True,
                        )
                    fix_sha = d["commit_sha"]
                    rel_file = fv["file"]
                    if _git(repo_path, "cat-file", "-e", f"{fix_sha}~1^{{commit}}").returncode != 0:
                        continue
                    del_lines = _extract_deleted_old_lines(repo_path, fix_sha, rel_file)
                    if not del_lines:
                        continue
                    defect = fv["pre_commit_defect"]
                    old_ev = defect.get("old_code_evidence") or []
                    picked_lines = _select_blame_lines(del_lines, old_ev, limit=6)
                    blame_counts = _blame_lines(repo_path, f"{fix_sha}~1", rel_file, [ln for ln, _ in picked_lines])
                    if not blame_counts:
                        continue
                    intro_sha, top_cnt = blame_counts.most_common(1)[0]
                    total_blamed = sum(blame_counts.values())
                    ratio = top_cnt / total_blamed
                    min_ratio = 1.0 if total_blamed <= 3 else 0.70
                    if ratio < min_ratio or intro_sha in local_seen:
                        continue
                    verified = _verify_intro_commit(
                        repo_path,
                        intro_sha,
                        fix_sha,
                        rel_file,
                        [txt for _, txt in picked_lines],
                        old_ev,
                    )
                    if verified is None:
                        continue
                    if verifier is not None:
                        v_res = verifier(
                            repo_path,
                            intro_sha,
                            fix_sha,
                            rel_file,
                            verified["intro_subject"],
                            d.get("subject", ""),
                            defect,
                        )
                        if v_res.get("verdict") != "INTRODUCED":
                            continue
                    local_seen.add(intro_sha)
                    chosen_pos.append({
                        "repo": repo_name,
                        "repo_path": str(repo_path),
                        "label": "positive",
                        "failure_mode": fv["failure_mode"],
                        "domain": fv.get("domain", "NONE"),
                        "target_file": rel_file,
                        "intro_sha": verified["intro_sha"],
                        "base_sha": verified["base_sha"],
                        "intro_subject": verified["intro_subject"],
                        "intro_pr_number": verified["intro_pr_number"],
                        "intro_files_count": verified["intro_files_count"],
                        "intro_total_churn": verified["intro_total_churn"],
                        "blame_ratio": round(ratio, 3),
                        "blamed_lines_count": total_blamed,
                        "matched_buggy_line": verified["matched_buggy_line"],
                        "fix_sha": fix_sha,
                        "fix_subject": d.get("subject", ""),
                        "ground_truth": {
                            "verdict": "REAL_BUG",
                            "old_code_evidence": old_ev,
                            "trigger_condition": defect.get("trigger_condition") or "",
                            "causal_chain": defect.get("causal_chain") or [],
                            "violated_invariant": defect.get("violated_invariant") or "",
                        },
                    })
                    pr_tag = f"#{verified['intro_pr_number']}" if verified.get("intro_pr_number") else intro_sha[:8]
                    print(
                        f"[{repo_name}] +POS {len(chosen_pos)}/{args.pos_per_repo} [{m}] "
                        f"intro={pr_tag} blame={int(ratio*100)}% ({total_blamed}L) files={verified['intro_files_count']}",
                        flush=True,
                    )
                    progressed = True
                    break
            if not progressed:
                break

        # Negatives
        neg_b = list(neg_candidates[repo_name])
        local_rng.shuffle(neg_b)
        chosen_neg: list[dict[str, Any]] = []
        for d, rt in neg_b:
            if len(chosen_neg) >= args.neg_per_repo:
                break
            sha = d["commit_sha"]
            if sha in local_seen:
                continue
            if _git(repo_path, "cat-file", "-e", f"{sha}~1^{{commit}}").returncode != 0:
                continue
            ver = _verify_negative_commit(repo_path, sha, [x["file"] for x in rt])
            if ver is None:
                continue
            local_seen.add(sha)
            chosen_neg.append({
                "repo": repo_name,
                "repo_path": str(repo_path),
                "label": "negative",
                "failure_mode": "NONE",
                "domain": rt[0].get("domain", "NONE"),
                "target_file": rt[0]["file"],
                "intro_sha": ver["intro_sha"],
                "base_sha": ver["base_sha"],
                "intro_subject": ver["intro_subject"],
                "intro_pr_number": ver["intro_pr_number"],
                "intro_files_count": ver["intro_files_count"],
                "ground_truth": {
                    "verdict": "NOT_A_BUG",
                    "reject_reason": rt[0].get("reject_reason") or "",
                },
            })

        repo_stat = {"positives": len(chosen_pos), "negatives": len(chosen_neg), "candidates_scanned": tried}
        print(f"[{repo_name}] DONE: {len(chosen_pos)} pos + {len(chosen_neg)} neg (scanned {tried})", flush=True)
        return repo_name, chosen_pos + chosen_neg, repo_stat

    repo_order = ("vllm-ascend", "vllm", "sglang")
    mined_items: list[dict[str, Any]] = []
    stats: dict[str, dict[str, int]] = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(_mine_one_repo, idx, r) for idx, r in enumerate(repo_order)]
        for fut in futs:
            rname, ritems, rstat = fut.result()
            mined_items.extend(ritems)
            stats[rname] = rstat

    for idx, it in enumerate(mined_items, start=1):
        it["id"] = f"PRDIFF-{idx:02d}"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    suite = {
        "name": "dev_corpus_verified_intro_pr_diff_suite",
        "source": str(args.corpus),
        "seed": args.seed,
        "total": len(mined_items),
        "positives": sum(1 for x in mined_items if x["label"] == "positive"),
        "negatives": sum(1 for x in mined_items if x["label"] == "negative"),
        "by_repo": stats,
        "by_failure_mode": dict(Counter(x["failure_mode"] for x in mined_items if x["label"] == "positive")),
        "cases": mined_items,
    }
    out_json = args.out_dir / "pr_diff_suite.json"
    out_json.write_text(json.dumps(suite, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = [
        "# 跨三仓严格 Blame 校验原始引入 PR-Diff 考卷",
        "",
        f"- **总计**：{suite['total']} 题（正样本 `{suite['positives']}` + 负样本 `{suite['negatives']}`）",
        f"- **分仓库**：`{suite['by_repo']}`",
        f"- **正样本故障模式**：`{suite['by_failure_mode']}`",
        "",
        "| ID | 仓库 | 类型 | 故障模式 | 原始引入 PR | Blame 占比 | 改动文件数 | 后续 Fix PR |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for it in mined_items:
        pr_tag = f"#{it['intro_pr_number']}" if it.get("intro_pr_number") else it["intro_sha"][:10]
        br = f"{int(it['blame_ratio'] * 100)}%" if it["label"] == "positive" else "-"
        fix_s = (it.get("fix_subject") or "-")[:55].replace("|", "\\|")
        md.append(
            f"| {it['id']} | `{it['repo']}` | {it['label']} | `{it['failure_mode']}` | "
            f"`{pr_tag}` {it['intro_subject'][:45].replace('|', ' ')} | {br} | {it['intro_files_count']} | {fix_s} |"
        )
    out_md = args.out_dir / "pr_diff_suite_summary.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"WROTE: {out_json} and {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
