#!/usr/bin/env python3
"""Inner-loop Stage 2: Automatic reproduction probe synthesis and isolated verification.

Given an `rsi-analysis` JSON report and the target local repository:
1. Triages supported/open/runtime_unverified issues using `mock_bridge.triage_issue`.
   - Hardware-only routes (`real-npu`) are recorded as `UNREACHABLE` without CPU execution.
2. For each executable issue, extracts grounded source context from the target repo and
   asks a synthesizer (LLM or pluggable callable) to emit:
   - `case_script.py`: defines `run_e2e(phase: str) -> dict` returning
     `{"status": "CONFIRMED" | "NOT_TRIGGERED" | "ERROR", "detail": str, "entry": str, ...}`
   - optional `fix.patch`: unified diff (`patch -p1`) to verify `after_fix == NOT_TRIGGERED`
3. Executes in an isolated temporary copy of `target_repo` (never mutating the original):
   - `--executor local`: clean subprocess with `target_repo` on `sys.path`
   - `--executor rsimock`: delegates to `pr_mock_e2e.run_closed_loop` with full `rsi-mock`
     bootstrap + v8.5 `gate.json` auditing
   Includes bounded retry (`--max-attempts`) when a probe fails with a harness/syntax error.
4. Writes:
   - `manifest.tsv` (standard `mock_bridge.MANIFEST_COLUMNS`, directly consumable by `self_iterate.py`)
   - `repro_summary.json` (structured per-issue verdicts and artifact paths)
   - `report_verified.json` (copy of input report annotated with `runtime_verdict` and
     `verified_real_bug: true` on `CONFIRMED` issues for dual-layer `benchmark_suite.py` grading)
"""

from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import difflib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import tempfile
from pathlib import Path
from rsi_analysis.paths_util import PROJECT_DIR, REPO_ROOT, RESOURCES_DIR
from typing import Callable

from rsi_analysis.verification.active_mock_probe import (
    build_active_probe_plan,
    build_active_probe_prompt,
    classify_probe_targets,
    inject_confirmed_probes_into_report,
)
from rsi_analysis.core.convergence import _unwrap_json_envelope
from rsi_analysis.verification.mock_bridge import MANIFEST_COLUMNS, _default_fingerprint, _sanitize_tsv, triage_issue
from rsi_analysis.verification.pr_mock_e2e import run_closed_loop as run_rsimock_closed_loop

HERE = PROJECT_DIR


def parse_remote_mock(spec: str) -> tuple[str, str | None]:
    """Parse 'ssh_host[:docker_container]' into (ssh_host, container_or_none)."""
    cleaned = str(spec or "").strip()
    if not cleaned:
        raise ValueError("remote_mock spec must not be empty")
    if ":" in cleaned:
        host, container = cleaned.split(":", 1)
        host, container = host.strip(), container.strip()
        if not host or not container:
            raise ValueError(f"Invalid remote_mock spec '{spec}'; expected 'ssh_host:container'")
        return host, container
    return cleaned, None


def resolve_executor(
    executor: str,
    target_repo: Path,
    *,
    remote_mock: str | None = None,
    mock_runtime_pkgs: Path | None = None,
    mock_hardening_root: Path | None = None,
    vllm_src: Path | None = None,
) -> str:
    """Resolve 'auto' to 'remote_rsimock' (when --remote-mock is set), 'rsimock' (when local rsi-mock is present), or 'local'."""
    if executor in ("local", "rsimock", "remote_rsimock"):
        return executor
    if executor != "auto":
        raise ValueError(f"Unsupported executor: {executor}")

    if remote_mock:
        parse_remote_mock(remote_mock)
        return "remote_rsimock"

    pkgs = mock_runtime_pkgs or (
        Path("/workspace/rsi-mock/mock-runtime/mock_packages")
        if Path("/workspace/rsi-mock/mock-runtime/mock_packages").is_dir()
        else HERE.parent / "rsi-mock/mock-runtime/mock_packages"
    )
    hardening = mock_hardening_root or (
        Path("/workspace/rsi-mock/mock-hardening")
        if Path("/workspace/rsi-mock/mock-hardening").is_dir()
        else HERE.parent / "rsi-mock/mock-hardening"
    )
    vllm = vllm_src or Path("/vllm-workspace/vllm")

    is_vllm_ascend = (target_repo / "vllm_ascend").is_dir()
    has_mock_runtime = (pkgs / "mock_bootstrap").is_dir() and any(pkgs.rglob("*.so"))
    has_hardening = (hardening / "hardening").is_dir()
    has_vllm = vllm.is_dir()

    if is_vllm_ascend and has_mock_runtime and has_hardening and has_vllm:
        return "rsimock"
    return "local"


_L3_HTTP_CUES = (
    "/v1/completions",
    "/v1/chat/completions",
    "vllm serve",
    "openai_serving",
    "api_server",
    "http",
    "ingress",
    "router",
    "x-data-parallel-rank",
)


def select_verification_level(
    issue: dict,
    triage: dict,
    resolved_executor: str,
    *,
    http_serve_available: bool = False,
) -> dict:
    """Automatically choose L1/L2/L3/L4 verification level based on issue semantics and runtime capabilities."""
    route = str(triage.get("route") or "")
    if route == "real-npu":
        return {
            "level": "L4",
            "execution_mode": "skip_hardware",
            "reason": "real_npu_hardware_only",
        }

    phase = str(issue.get("phase") or "").lower()
    blob = " ".join(
        str(issue.get(k) or "")
        for k in ("phase", "question", "resource", "configuration", "observation", "decision")
    ).lower()
    needs_http_l3 = phase == "ingress" or any(cue in blob for cue in _L3_HTTP_CUES)

    if resolved_executor in ("rsimock", "remote_rsimock"):
        if needs_http_l3:
            if http_serve_available:
                return {
                    "level": "L3",
                    "execution_mode": "rsimock_http",
                    "reason": "http_serving_or_router_lifecycle",
                }
            return {
                "level": "L2",
                "execution_mode": "rsimock_module",
                "reason": "http_cues_fallback_to_L2_without_live_serve",
            }
        if route == "l4-and-real-npu":
            return {
                "level": "L1",
                "execution_mode": "rsimock_module",
                "reason": "deterministic_config_or_budget_guard_in_rsimock",
            }
        return {
            "level": "L2",
            "execution_mode": "rsimock_module",
            "reason": "full_pr_repo_rsimock_closed_loop",
        }

    return {
        "level": "L1",
        "execution_mode": "local_unit",
        "reason": "isolated_local_python_probe",
    }


def _extract_issue_snippets(target_repo: Path, issue: dict, max_files: int = 4, max_chars: int = 8000) -> list[dict]:
    """Read bounded source excerpts around files referenced in an issue's evidence/repair/call_chain."""
    paths_with_lines: dict[str, list[tuple[int, int]]] = {}

    def _add_ref(ref: object) -> None:
        if not isinstance(ref, dict):
            return
        raw_path = str(ref.get("path") or "").strip()
        if not raw_path:
            return
        start = int(ref.get("start_line") or ref.get("line") or 1)
        end = int(ref.get("end_line") or start + 30)
        paths_with_lines.setdefault(raw_path, []).append((max(1, start - 15), end + 20))

    for ev in issue.get("evidence") or []:
        _add_ref(ev)
    repair = issue.get("repair")
    if isinstance(repair, dict):
        _add_ref(repair.get("site"))
    chain = issue.get("call_chain")
    if isinstance(chain, dict):
        for edge in (chain.get("edges") or {}).values():
            if isinstance(edge, dict):
                _add_ref(edge.get("evidence"))

    snippets: list[dict] = []
    used_chars = 0
    for rel_path, ranges in list(paths_with_lines.items())[:max_files]:
        candidate = (target_repo / rel_path).resolve()
        try:
            candidate.relative_to(target_repo.resolve())
        except ValueError:
            continue
        if not candidate.is_file():
            continue
        lines = candidate.read_text(encoding="utf-8", errors="replace").splitlines()
        lo = max(1, min(r[0] for r in ranges))
        hi = min(len(lines), max(r[1] for r in ranges))
        excerpt = "\n".join(f"{idx}: {lines[idx - 1]}" for idx in range(lo, hi + 1))
        if used_chars + len(excerpt) > max_chars:
            excerpt = excerpt[: max(0, max_chars - used_chars)]
        used_chars += len(excerpt)
        snippets.append({
            "path": rel_path,
            "start_line": lo,
            "end_line": hi,
            "code": excerpt,
        })
        if used_chars >= max_chars:
            break
    return snippets


_UNIFIED_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")
_TB_FILE_LINE_RE = re.compile(r'File "([^"]+\.py)", line (\d+)')
_REL_FILE_LINE_RE = re.compile(r"([A-Za-z0-9_./-]+\.py):(\d+)")


def _normalize_unified_diff(raw_patch: str) -> str:
    """Normalize LLM-emitted unified diffs (strip fences, ensure a/b prefixes, fix hunk line counts)."""
    text = str(raw_patch or "").strip()
    if not text:
        return ""
    if text.startswith("```"):
        lines_f = text.splitlines()
        if lines_f and lines_f[0].startswith("```"):
            lines_f = lines_f[1:]
        if lines_f and lines_f[-1].strip() == "```":
            lines_f = lines_f[:-1]
        text = "\n".join(lines_f).strip()
    if not text:
        return ""

    lines = text.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("--- "):
            path_part = ln[4:].strip()
            if path_part != "/dev/null" and not path_part.startswith("a/"):
                ln = f"--- a/{path_part.lstrip('./')}"
            out.append(ln)
            i += 1
            continue
        if ln.startswith("+++ "):
            path_part = ln[4:].strip()
            if path_part != "/dev/null" and not path_part.startswith("b/"):
                ln = f"+++ b/{path_part.lstrip('./')}"
            out.append(ln)
            i += 1
            continue
        m = _UNIFIED_HUNK_RE.match(ln)
        if m:
            old_start = int(m.group(1))
            new_start = int(m.group(3))
            suffix = m.group(5) or ""
            i += 1
            body: list[str] = []
            while i < len(lines):
                cur = lines[i]
                if (
                    cur.startswith("@@ ")
                    or cur.startswith("diff --git ")
                    or cur.startswith("--- ")
                    or cur.startswith("+++ ")
                ):
                    break
                body.append(cur)
                i += 1
            while body and body[-1] == "":
                body.pop()
            norm_body: list[str] = []
            old_cnt = 0
            new_cnt = 0
            for b_ln in body:
                if b_ln.startswith("\\"):
                    norm_body.append(b_ln)
                elif b_ln.startswith("+"):
                    new_cnt += 1
                    norm_body.append(b_ln)
                elif b_ln.startswith("-"):
                    old_cnt += 1
                    norm_body.append(b_ln)
                elif b_ln.startswith(" "):
                    old_cnt += 1
                    new_cnt += 1
                    norm_body.append(b_ln)
                else:
                    old_cnt += 1
                    new_cnt += 1
                    norm_body.append(" " + b_ln)
            out.append(f"@@ -{old_start},{old_cnt} +{new_start},{new_cnt} @@{suffix}")
            out.extend(norm_body)
            continue
        out.append(ln)
        i += 1
    return "\n".join(out).rstrip("\n") + "\n"


def _build_patch_from_edits(target_repo: Path, fix_edits: list[dict]) -> tuple[str, str | None]:
    """Compile exact-substring `fix_edits` into a guaranteed-clean unified diff against `target_repo`."""
    by_path: dict[str, list[dict]] = {}
    for idx, edit in enumerate(fix_edits):
        if not isinstance(edit, dict):
            return "", f"fix_edits[{idx}] must be an object with path/target/replacement"
        rel_path = str(edit.get("path") or "").strip().lstrip("./")
        if not rel_path:
            return "", f"fix_edits[{idx}] is missing 'path'"
        by_path.setdefault(rel_path, []).append(edit)

    repo_root = target_repo.resolve()
    diff_chunks: list[str] = []
    for rel_path, edits in by_path.items():
        fpath = (repo_root / rel_path).resolve()
        try:
            fpath.relative_to(repo_root)
        except ValueError:
            return "", f"fix_edits path escapes repo root: {rel_path}"
        if not fpath.is_file():
            return "", f"fix_edits file not found: {rel_path}"
        orig_text = fpath.read_text(encoding="utf-8", errors="replace")
        new_text = orig_text
        for edit in edits:
            target = edit.get("target")
            replacement = edit.get("replacement")
            if not isinstance(target, str) or not target:
                return "", f"fix_edits for {rel_path} requires a non-empty string 'target'"
            if not isinstance(replacement, str):
                return "", f"fix_edits for {rel_path} requires a string 'replacement'"
            if target not in new_text:
                return "", f"fix_edits target not found verbatim in {rel_path}: {target[:160]!r}"
            if edit.get("replace_all"):
                new_text = new_text.replace(target, replacement)
            else:
                new_text = new_text.replace(target, replacement, 1)
        if new_text == orig_text:
            return "", f"fix_edits produced no changes in {rel_path}"
        chunk = "".join(
            difflib.unified_diff(
                orig_text.splitlines(keepends=True),
                new_text.splitlines(keepends=True),
                fromfile=f"a/{rel_path}",
                tofile=f"b/{rel_path}",
                n=3,
            )
        )
        if chunk.strip():
            if not chunk.endswith("\n"):
                chunk += "\n"
            diff_chunks.append(chunk)
    if not diff_chunks:
        return "", "fix_edits produced an empty diff"
    return "".join(diff_chunks), None


def _materialize_fix_patch(target_repo: Path, artifact: dict) -> tuple[str, str | None]:
    """Resolve either structured `fix_edits` or raw `fix_patch` into a clean unified diff."""
    fix_edits = artifact.get("fix_edits")
    raw_patch = str(artifact.get("fix_patch") or "").strip()
    if isinstance(fix_edits, list) and fix_edits:
        built_patch, build_err = _build_patch_from_edits(target_repo, fix_edits)
        if built_patch:
            return built_patch, None
        if raw_patch:
            return _normalize_unified_diff(raw_patch), None
        return "", build_err
    if raw_patch:
        return _normalize_unified_diff(raw_patch), None
    return "", None


def _extract_traceback_snippets(
    repo_root: Path,
    text: str,
    existing_snippets: list[dict],
    *,
    pad: int = 30,
    max_extra: int = 3,
    max_chars: int = 4000,
) -> list[dict]:
    """Extract bounded source excerpts around repo file:line locations mentioned in runtime tracebacks."""
    if not text:
        return []
    resolved_root = repo_root.resolve()
    covered: list[tuple[str, int, int]] = []
    for sn in existing_snippets:
        p = str(sn.get("path") or "").strip()
        lo = int(sn.get("start_line") or sn.get("start") or 1)
        hi = int(sn.get("end_line") or sn.get("end") or lo)
        if p:
            covered.append((p, lo, hi))

    candidates: list[tuple[str, int]] = []
    for rx in (_TB_FILE_LINE_RE, _REL_FILE_LINE_RE):
        for m in rx.finditer(text):
            raw_p = m.group(1).replace("\\", "/")
            try:
                ln = int(m.group(2))
            except ValueError:
                continue
            parts = [pt for pt in raw_p.split("/") if pt]
            matched_rel: str | None = None
            for idx in range(len(parts)):
                rel_try = "/".join(parts[idx:])
                cand = (resolved_root / rel_try).resolve()
                try:
                    cand.relative_to(resolved_root)
                except ValueError:
                    continue
                if cand.is_file():
                    matched_rel = rel_try
                    break
            if matched_rel is not None:
                candidates.append((matched_rel, ln))

    extra: list[dict] = []
    used_chars = 0
    for rel_p, ln in candidates:
        if len(extra) >= max_extra or used_chars >= max_chars:
            break
        if any(cp == rel_p and clo <= ln <= chi for cp, clo, chi in covered):
            continue
        fpath = resolved_root / rel_p
        try:
            raw_lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        if not raw_lines:
            continue
        lo = max(1, ln - pad)
        hi = min(len(raw_lines), ln + pad)
        excerpt = "\n".join(f"{idx}: {raw_lines[idx - 1]}" for idx in range(lo, hi + 1))
        if used_chars + len(excerpt) > max_chars:
            excerpt = excerpt[: max(0, max_chars - used_chars)]
        if not excerpt:
            continue
        used_chars += len(excerpt)
        covered.append((rel_p, lo, hi))
        extra.append({
            "path": rel_p,
            "start": lo,
            "end": hi,
            "code": excerpt,
        })
    return extra


def _build_synthesizer(provider: str, model_name: str | None) -> Callable[[dict, list[dict], str | None], dict]:
    """Build an LLM-backed probe + patch synthesizer."""
    if provider == "antigravity":
        from rsi_analysis.models.antigravity_model import AntigravityModel
        model = AntigravityModel(model_name or "gemini-4-neon-medium", timeout=180)
    elif provider == "codex":
        from rsi_analysis.models.codex_model import CodexModel
        model = CodexModel(model_name, timeout=180)
    else:
        from rsi_analysis.cli.main import ChatModel
        model = ChatModel(
            os.getenv("RSI_MODEL_URL", ""),
            model_name or os.getenv("RSI_MODEL", ""),
            os.getenv("RSI_API_KEY"),
            timeout=120,
        )

    sys_prompt = (
        "You are an automated reliability verification engineer. "
        "Given a static-analysis issue and grounded source excerpts from the target repository, "
        "produce a minimal, deterministic, self-contained Python reproduction probe (`case_script`) "
        "and an optional minimal fix (`fix_edits` or `fix_patch` applicable via `patch -p1`).\n"
        "STRICT CONTRACT:\n"
        "1. `case_script` MUST define `def run_e2e(phase: str) -> dict:`.\n"
        "2. `run_e2e(phase)` MUST execute the REAL target code imported from the repository (never fake the bug).\n"
        "3. Return dict keys: `status` ('CONFIRMED' if the claimed bug reproduces, 'NOT_TRIGGERED' if the real code "
        "handles the scenario cleanly without the bug, 'ERROR' only on unexpected harness failure), "
        "`detail` (concise observed evidence), `entry` (module.symbol), `observed`, `expected`.\n"
        "4. If the target code genuinely does NOT have the bug, `run_e2e('before_fix')` MUST honestly return "
        "`status='NOT_TRIGGERED'`.\n"
        "5. Respect `verification_plan`: for L2/L3 `rsimock_*` runs, `torch`, `torch.npu`, `vllm`, and `vllm_ascend` "
        "are ALREADY booted by `rsi-mock` — import them directly without installing global sys.meta_path stub finders.\n"
        "5b. For pure-function distributed selection/capacity/routing bugs (e.g. DP/EP/TP comm-method selection or "
        "capacity derivation that only depends on local token counts or group sizes), you do NOT need multi-process "
        "ranks: import reusable fixtures from `rsi_analysis.verification.mock_dist_fixtures` (`patch_parallel_groups`, "
        "`make_vllm_config`, `make_ascend_config`, `patch_attrs`) instead of hand-building empty mocks, and include "
        "BOTH the diverging trigger case AND a causal control check showing divergence disappears when the causal "
        "parameter is restored.\n"
        "5c. When `target_introspection` is provided, ALWAYS use its verified module paths, exact function/method "
        "signatures, and `fixture_hints` rather than guessing imports or parameters. If a constant is flagged "
        "`import_time_bound=true`, patch the module attribute directly after import instead of setting `os.environ`.\n"
        "5d. When `repair_context` is present, a previous probe attempt failed (`failure_kind` + `error_detail`). "
        "Fix the specific defect in `previous_case_script` (e.g. missing fixture, wrong argument, or "
        "`target_not_reached` meaning the target entry symbol was never actually invoked) while still executing "
        "the real target code.\n"
        "6. When `stage2_context` is present, you are in Stage-2 closed-loop repair: a real defect was already "
        "CONFIRMED on `before_fix`. You MUST provide a surgical fix via `fix_edits` (preferred: list of "
        '{"path": "<repo-relative path>", "target": "<exact verbatim substring without line numbers>", "replacement": "<fixed substring>"}' 
        ") or a valid unified diff `fix_patch` (`--- a/...`, `+++ b/...`) so `before_fix=CONFIRMED` and "
        "`after_fix=NOT_TRIGGERED`. Use `stage2_context.stage1_case_script` as the baseline probe; if `after_fix` "
        "fails due to a probe-side mock fixture gap or unrelated multi-check noise, refine `case_script` to isolate "
        "the confirmed defect cleanly while preserving real target execution.\n"
        "7. Return ONLY a raw JSON object: "
        '{"case_script": "<python source>", "fix_edits": [...], "fix_patch": "<unified diff or empty string>", "entry": "<module.symbol>"}.'
    )

    def _synthesize(issue: dict, snippets: list[dict], previous_error: str | None) -> dict:
        payload: dict = {
            "issue": {
                k: issue.get(k)
                for k in ("id", "phase", "status", "question", "resource", "configuration",
                          "observation", "decision", "repair")
                if k in issue
            },
            "verification_plan": issue.get("_verification_plan") or {},
            "source_snippets": snippets,
        }
        if issue.get("_target_introspection"):
            payload["target_introspection"] = issue["_target_introspection"]
        if issue.get("_repair_context"):
            payload["repair_context"] = issue["_repair_context"]
        if issue.get("_stage2_context"):
            payload["stage2_context"] = issue["_stage2_context"]
        if previous_error:
            payload["previous_harness_error"] = previous_error[-2500:]
        raw = model.respond([
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ])
        parsed = json.loads(_unwrap_json_envelope(raw))
        if not isinstance(parsed, dict):
            raise ValueError("Synthesizer must return a JSON object")
        if not isinstance(parsed.get("case_script"), str) or not parsed.get("case_script", "").strip():
            s2_ctx = issue.get("_stage2_context") or {}
            fallback_script = s2_ctx.get("stage1_case_script")
            if isinstance(fallback_script, str) and fallback_script.strip():
                parsed["case_script"] = fallback_script
            else:
                raise ValueError("Synthesizer must return a JSON object with a string 'case_script'")
        return parsed

    return _synthesize


def _run_local_phase(
    *,
    work_repo: Path,
    case_script: Path,
    phase_label: str,
    result_file: Path,
    timeout: int = 120,
    target_entry: str | None = None,
) -> dict:
    """Run `case_script.run_e2e(phase=phase_label)` in a clean local Python subprocess."""
    runner = f"""
import json, runpy, sys, threading
sys.path.insert(0, {str(work_repo)!r})
ns = runpy.run_path({str(case_script)!r}, run_name="__auto_repro__")
if "run_e2e" not in ns or not callable(ns["run_e2e"]):
    raise RuntimeError("case_script must define callable run_e2e(phase)")
_tracked_entry = {str(target_entry or "").strip()!r}
if not _tracked_entry and isinstance(ns.get("ENTRY"), str):
    _tracked_entry = ns["ENTRY"].strip()
_target_hits = [0]
_target_checked = ""
if (
    _tracked_entry
    and _tracked_entry.lower() != "unknown"
    and "/" not in _tracked_entry
    and "\\\\" not in _tracked_entry
    and not _tracked_entry.endswith(".py")
    and ":" not in _tracked_entry
):
    _eparts = [p for p in _tracked_entry.split(".") if p]
    if len(_eparts) >= 2 and all(p.isidentifier() for p in _eparts):
        _target_mod_hint = ".".join(_eparts[:-1])
        _target_fn = _eparts[-1]
        _target_checked = _tracked_entry
        def _entry_profiler(frame, event, arg):
            if event == "call" and frame.f_code.co_name == _target_fn:
                _gmod = frame.f_globals.get("__name__", "")
                if (
                    _gmod == _target_mod_hint
                    or _gmod.endswith("." + _target_mod_hint)
                    or _target_mod_hint.startswith(_gmod + ".")
                ):
                    _target_hits[0] += 1
        sys.setprofile(_entry_profiler)
        threading.setprofile(_entry_profiler)
try:
    res = ns["run_e2e"](phase={phase_label!r})
finally:
    if _target_checked:
        sys.setprofile(None)
        threading.setprofile(None)
if not isinstance(res, dict) or "status" not in res:
    raise RuntimeError("run_e2e must return a dict containing 'status'")
if _target_checked:
    res["target_entry_checked"] = _target_checked
    res["target_entry_hits"] = _target_hits[0]
with open({str(result_file)!r}, "w", encoding="utf-8") as _f:
    json.dump(res, _f, indent=2, ensure_ascii=False)
"""
    proc = subprocess.run(
        [sys.executable, "-c", runner],
        cwd=work_repo,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0 or not result_file.is_file():
        raise RuntimeError(
            f"Local phase '{phase_label}' failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-1000:]}\nSTDERR:\n{proc.stderr[-1000:]}"
        )
    data = json.loads(result_file.read_text(encoding="utf-8"))
    data["stdout_tail"] = proc.stdout.strip().splitlines()[-5:]
    return data


def _execute_local_closed_loop(
    *,
    target_repo: Path,
    case_script: Path,
    fix_patch: Path | None,
    timeout: int = 120,
    target_entry: str | None = None,
) -> dict:
    """Copy target_repo to a temp dir, run before_fix, optionally patch -p1, and run after_fix."""
    with tempfile.TemporaryDirectory(prefix="auto_repro_") as tmp:
        tmp_dir = Path(tmp)
        work_repo = tmp_dir / "repo"
        shutil.copytree(
            target_repo,
            work_repo,
            ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", ".venv", "venv"),
        )
        before = _run_local_phase(
            work_repo=work_repo,
            case_script=case_script,
            phase_label="before_fix",
            result_file=tmp_dir / "before.json",
            timeout=timeout,
            target_entry=target_entry,
        )
        after: dict | None = None
        patch_applied = False
        patch_error: str | None = None
        if before.get("status") == "CONFIRMED" and fix_patch is not None and fix_patch.is_file():
            patch_text = fix_patch.read_text(encoding="utf-8").strip()
            if patch_text:
                p_res = subprocess.run(
                    ["patch", "-p1", "-i", str(fix_patch)],
                    cwd=work_repo,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if p_res.returncode == 0:
                    patch_applied = True
                    after = _run_local_phase(
                        work_repo=work_repo,
                        case_script=case_script,
                        phase_label="after_fix",
                        result_file=tmp_dir / "after.json",
                        timeout=timeout,
                        target_entry=target_entry,
                    )
                else:
                    patch_error = (p_res.stdout + "\n" + p_res.stderr).strip()[-800:]

    return {
        "before_fix": before,
        "after_fix": after,
        "patch_applied": patch_applied,
        "patch_error": patch_error,
        "gate": None,
        "gate_path": None,
    }


def _extract_json_object(raw: str) -> dict:
    """Extract the trailing JSON object from stdout that may include SSH login banners."""
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"No JSON object found in remote output: {raw[-600:]}")
    return json.loads(raw[start : end + 1])


_TRANSIENT_SSH_MARKERS = (
    "connection closed",
    "connection reset",
    "broken pipe",
    "kex_exchange_identification",
    "connection timed out",
    "operation timed out",
    "temporarily unavailable",
)


def _is_transient_ssh_failure(proc: subprocess.CompletedProcess) -> bool:
    if proc.returncode == 0:
        return False
    low = f"{proc.stdout or ''}\n{proc.stderr or ''}".lower()
    return proc.returncode == 255 or any(m in low for m in _TRANSIENT_SSH_MARKERS)


def _run_ssh_with_retry(
    cmd: list[str],
    *,
    timeout: int = 60,
    max_retries: int = 3,
    backoff_base: float = 1.5,
) -> subprocess.CompletedProcess:
    """Run an ssh/scp/rsync command with short backoff on transient connection drops."""
    last_proc: subprocess.CompletedProcess | None = None
    for attempt in range(1, max(1, max_retries) + 1):
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        last_proc = proc
        if proc.returncode == 0 or not _is_transient_ssh_failure(proc) or attempt >= max_retries:
            return proc
        time.sleep(backoff_base * attempt)
    assert last_proc is not None
    return last_proc


def _check_remote_container_health(remote_mock: str, *, timeout: int = 15) -> dict:
    """Verify the remote Docker container is running before executing probes (detects SIGKILL/137/stopped)."""
    ssh_host, container = parse_remote_mock(remote_mock)
    if not container:
        return {"healthy": True, "ssh_host": ssh_host, "container": None, "detail": "direct SSH host"}
    proc = _run_ssh_with_retry(
        [
            "ssh",
            ssh_host,
            f"docker inspect -f '{{{{.State.Running}}}}|{{{{.State.Status}}}}|{{{{.State.ExitCode}}}}' {shlex.quote(container)}",
        ],
        timeout=timeout,
        max_retries=1,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()[-300:]
        return {
            "healthy": False,
            "ssh_host": ssh_host,
            "container": container,
            "detail": f"container inspect failed ({proc.returncode}): {err}",
        }
    parts = (proc.stdout or "").strip().split("|")
    running = len(parts) >= 1 and parts[0].strip().lower() == "true"
    st = parts[1].strip() if len(parts) >= 2 else "unknown"
    exit_code = parts[2].strip() if len(parts) >= 3 else "?"
    if not running:
        return {
            "healthy": False,
            "ssh_host": ssh_host,
            "container": container,
            "detail": f"container `{container}` on `{ssh_host}` is not running (status={st}, exit_code={exit_code}); restart container before verifying",
        }
    return {"healthy": True, "ssh_host": ssh_host, "container": container, "detail": f"running (status={st})"}


def _sync_repo_to_remote(
    *,
    ssh_host: str,
    target_repo: Path,
    remote_host_repo_dir: str,
    timeout: int = 300,
) -> None:
    """Incrementally sync target_repo to the remote host workspace (excluding .git and caches).

    Uses rsync on POSIX when available, with a portable Python tar-over-ssh fallback for Windows
    (where rsync misinterprets drive letters like D:/path as remote hosts) or missing rsync.
    """
    mk = _run_ssh_with_retry(
        ["ssh", ssh_host, f"mkdir -p {shlex.quote(remote_host_repo_dir)}"],
        timeout=60,
    )
    if mk.returncode != 0:
        raise RuntimeError(f"Failed to mkdir remote repo dir on {ssh_host}: {mk.stderr[-600:]}")

    use_rsync = os.name != "nt" and shutil.which("rsync") is not None
    if use_rsync:
        proc = _run_ssh_with_retry(
            [
                "rsync", "-az", "--delete",
                "--exclude=.git", "--exclude=__pycache__", "--exclude=*.pyc", "--exclude=.venv",
                f"{str(target_repo).rstrip('/')}/",
                f"{ssh_host}:{remote_host_repo_dir.rstrip('/')}/",
            ],
            timeout=timeout,
        )
        if proc.returncode == 0:
            return
        # Fall through to tar-over-ssh if rsync fails (e.g. path format or remote rsync missing)

    import io
    import tarfile

    exclude_dirs = {".git", "__pycache__", ".venv", "venv", "node_modules"}
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for root, dirs, files in os.walk(target_repo):
            dirs[:] = [d for d in dirs if d not in exclude_dirs]
            for fname in files:
                if fname.endswith(".pyc"):
                    continue
                fpath = Path(root) / fname
                if fpath.is_symlink() and not fpath.exists():
                    continue
                rel = fpath.relative_to(target_repo).as_posix()
                try:
                    tf.add(fpath, arcname=rel, recursive=False)
                except OSError:
                    continue
    remote_cmd = (
        f"rm -rf {shlex.quote(remote_host_repo_dir)} && "
        f"mkdir -p {shlex.quote(remote_host_repo_dir)} && "
        f"tar -xzf - -C {shlex.quote(remote_host_repo_dir)}"
    )
    t_proc = subprocess.run(
        ["ssh", ssh_host, remote_cmd],
        input=buf.getvalue(),
        capture_output=True,
        timeout=timeout,
    )
    if t_proc.returncode != 0:
        err = (t_proc.stderr or b"").decode("utf-8", errors="replace")[-800:]
        raise RuntimeError(f"Failed to tar-over-ssh target_repo to {ssh_host}: {err}")


def _execute_remote_rsimock(
    *,
    remote_mock: str,
    target_label: str,
    case_id: str,
    case_script: Path,
    fix_patch: Path | None,
    local_gate_out: Path,
    remote_workspace_host: str = "/root/gq_workspace",
    remote_workspace_container: str = "/workspace",
    timeout: int = 360,
    target_entry: str | None = None,
) -> dict:
    """Execute pr_mock_e2e.py inside a remote SSH host/Docker rsi-mock container and pull gate.json back."""
    ssh_host, container = parse_remote_mock(remote_mock)
    rel_base = f"remote_repro/{target_label}"
    host_case_dir = f"{remote_workspace_host.rstrip('/')}/{rel_base}/cases/{case_id}"
    exec_root = remote_workspace_container.rstrip("/") if container else remote_workspace_host.rstrip("/")
    exec_repo_dir = f"{exec_root}/{rel_base}/repo"
    exec_case_dir = f"{exec_root}/{rel_base}/cases/{case_id}"
    exec_script = f"{exec_case_dir}/case_script.py"
    exec_patch = f"{exec_case_dir}/fix.patch"
    exec_gate = f"{exec_case_dir}/gate.json"
    host_gate = f"{host_case_dir}/gate.json"

    mk = _run_ssh_with_retry(
        ["ssh", ssh_host, f"mkdir -p {shlex.quote(host_case_dir)}"],
        timeout=60,
    )
    if mk.returncode != 0:
        raise RuntimeError(f"Failed to mkdir remote case dir on {ssh_host}: {mk.stderr[-600:]}")
    files_to_send = [str(case_script)]
    has_patch = fix_patch is not None and fix_patch.is_file() and bool(fix_patch.read_text(encoding="utf-8").strip())
    if has_patch:
        files_to_send.append(str(fix_patch))
    scp_put = _run_ssh_with_retry(
        ["scp", "-q", *files_to_send, f"{ssh_host}:{host_case_dir}/"],
        timeout=60,
    )
    if scp_put.returncode != 0:
        raise RuntimeError(f"Failed to scp probe artifacts to {ssh_host}: {scp_put.stderr[-600:]}")

    entry_flag = f" --target-entry {shlex.quote(target_entry)}" if target_entry else ""
    if has_patch:
        inner_cmd = (
            f"python3 {shlex.quote(exec_root + '/rsi/rsi-analysis/pr_mock_e2e.py')} "
            f"--pr-id {shlex.quote(case_id)} "
            f"--pr-repo {shlex.quote(exec_repo_dir)} "
            f"--case-script {shlex.quote(exec_script)} "
            f"--fix-patch {shlex.quote(exec_patch)} "
            f"--gate-out {shlex.quote(exec_gate)}"
            f"{entry_flag}"
        )
    else:
        inner_cmd = (
            f"python3 {shlex.quote(exec_root + '/rsi/rsi-analysis/pr_mock_e2e.py')} "
            f"--pr-id {shlex.quote(case_id)} "
            f"--pr-repo {shlex.quote(exec_repo_dir)} "
            f"--case-script {shlex.quote(exec_script)} "
            f"--before-only"
            f"{entry_flag}"
        )
    remote_cmd = f"docker exec {shlex.quote(container)} bash -lc {shlex.quote(inner_cmd)}" if container else inner_cmd
    proc = _run_ssh_with_retry(
        ["ssh", ssh_host, remote_cmd],
        timeout=timeout,
    )
    if proc.returncode != 0 and "{" not in proc.stdout:
        raise RuntimeError(
            f"Remote rsimock execution failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-1200:]}\nSTDERR:\n{proc.stderr[-1200:]}"
        )
    summary = _extract_json_object(proc.stdout)

    if not has_patch:
        summary["gate_path"] = None
        return summary

    # Pull back v8.5 gate.json so local self_iterate.evaluate_gate can audit it directly
    local_gate_out.parent.mkdir(parents=True, exist_ok=True)
    scp_get = _run_ssh_with_retry(
        ["scp", "-q", f"{ssh_host}:{host_gate}", str(local_gate_out)],
        timeout=60,
    )
    if scp_get.returncode == 0 and local_gate_out.is_file():
        summary["gate_path"] = str(local_gate_out)
    else:
        summary["gate_path"] = None
    return summary


_HARNESS_NOISE_PATTERNS = (
    "pytorch is not linked with support for npu devices",
    "state must be an npu tensor",
    "libtorch_npu.so",
    "returned null without setting an exception",
    "rtgetsocversion failed",
    "_vllmmissingsubmodulefinder",
    "has non-string __file__",
    "type object '__file__'",
    "type object 'tensor' has no attribute 'is_npu'",
    "device properties not initialized",
    "init_device_properties_triton",
    "module 'vllm' has no attribute 'v1'",
    "module vllm has no attribute v1",
    "no module named 'vllm_ascend.vllm_ascend_c'",
    "no module named 'triton_kernels'",
    "internaltorchdynamoerror: attributeerror",
)


_HUNK_RANGE_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def _extract_diff_hunk_windows(
    diff_text: str,
    rel_path: str,
    total_lines: int,
    *,
    pad: int = 35,
    max_lines: int = 220,
) -> list[tuple[int, int]]:
    """Return merged 1-based line windows around modified diff hunks for `rel_path`."""
    if total_lines <= 0:
        return []
    raw_windows: list[tuple[int, int]] = []
    in_file = False
    target_header = f"+++ b/{rel_path}"
    for line in (diff_text or "").splitlines():
        if line.startswith("+++ "):
            in_file = line.strip() == target_header
            continue
        if in_file:
            m = _HUNK_RANGE_RE.match(line)
            if m:
                start_ln = int(m.group(1))
                count = int(m.group(2)) if m.group(2) is not None else 1
                lo = max(1, start_ln - pad)
                hi = min(total_lines, start_ln + max(count, 1) + pad)
                raw_windows.append((lo, hi))
    if not raw_windows:
        return [(1, min(total_lines, 160))]
    raw_windows.sort()
    merged: list[tuple[int, int]] = [raw_windows[0]]
    for lo, hi in raw_windows[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi + 1:
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))
    capped: list[tuple[int, int]] = []
    budget = max_lines
    for lo, hi in merged:
        if budget <= 0:
            break
        span = hi - lo + 1
        if span > budget:
            hi = lo + budget - 1
            span = budget
        capped.append((lo, hi))
        budget -= span
    return capped


def _file_diff_for_hunks(target_repo: Path, base_sha: str | None, head_sha: str | None, rel_path: str, fallback_diff: str) -> str:
    if base_sha and head_sha:
        try:
            out = subprocess.check_output(
                ["git", "-C", str(target_repo), "diff", "-U0", f"{base_sha}..{head_sha}", "--", rel_path],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=30,
            )
            if out.strip():
                return out
        except Exception:
            pass
    return fallback_diff


_GENUINE_CODE_ERROR_PATTERNS = (
    "unboundlocalerror",
    "nameerror",
    "zerodivisionerror",
    "indexerror",
    "keyerror",
    "valueerror",
    "typeerror",
    "assertionerror",
    "size does not match",
    "shape mismatch",
    "dimension out of range",
    "cannot be broadcast",
    "invalid shape",
    "invalid index",
)


def _is_harness_noise(detail: str) -> bool:
    low = str(detail or "").lower()
    if not any(pat in low for pat in _HARNESS_NOISE_PATTERNS):
        return False
    # If a multi-check probe reports multiple failures and at least one segment
    # contains a genuine code error without any harness/env noise marker, do not
    # discard the entire probe as pure environment noise.
    segments = [seg.strip() for seg in re.split(r"[;|\n]+", low) if seg.strip()]
    if len(segments) > 1:
        for seg in segments:
            if not any(pat in seg for pat in _HARNESS_NOISE_PATTERNS) and any(
                err in seg for err in _GENUINE_CODE_ERROR_PATTERNS
            ):
                return False
    return True


def _classify_verdict(exec_res: dict, *, require_closed_loop: bool = False) -> tuple[str, str]:
    """Map raw before/after execution results into objective manifest verdicts."""
    before = exec_res.get("before_fix") or {}
    after = exec_res.get("after_fix")
    b_status = str(before.get("status") or "").upper()
    b_detail = str(before.get("detail") or "")

    if b_status == "CONFIRMED":
        if _is_harness_noise(b_detail):
            return "INCONCLUSIVE", f"ENV_MISMATCH: harness/env artifact ignored: {b_detail}"
        if after is not None:
            a_status = str(after.get("status") or "").upper()
            a_detail = str(after.get("detail") or "")
            if a_status == "NOT_TRIGGERED":
                return "CONFIRMED", f"before=CONFIRMED ({b_detail}); after_fix=NOT_TRIGGERED ({a_detail})"
            if require_closed_loop or (b_detail and b_detail == a_detail):
                return (
                    "INCONCLUSIVE",
                    f"before=CONFIRMED but after_fix did not clear error (after={a_status}: {a_detail})",
                )
            return "CONFIRMED", f"before=CONFIRMED ({b_detail}); fix_patch did not clear bug (after={a_status}: {a_detail})"
        if require_closed_loop:
            return "INCONCLUSIVE", f"before=CONFIRMED but missing after_fix closed-loop verification ({b_detail})"
        return "CONFIRMED", f"before=CONFIRMED ({b_detail})"
    if b_status == "NOT_TRIGGERED":
        checked_entry = str(before.get("target_entry_checked") or "").strip()
        entry_hits = before.get("target_entry_hits")
        if checked_entry and isinstance(entry_hits, int) and entry_hits == 0:
            return (
                "INCONCLUSIVE",
                f"TARGET_NOT_REACHED: probe returned NOT_TRIGGERED without executing {checked_entry} (hits=0); {b_detail}",
            )
        return "REFUTED", f"before=NOT_TRIGGERED ({b_detail})"
    return "INCONCLUSIVE", f"before={b_status or 'UNKNOWN'} ({b_detail})"


def verify_report(
    *,
    report_path: Path,
    target_repo: Path,
    out_dir: Path,
    target_name: str | None = None,
    executor: str = "auto",
    remote_mock: str | None = None,
    remote_workspace_host: str = "/root/gq_workspace",
    remote_workspace_container: str = "/workspace",
    synthesizer: Callable[[dict, list[dict], str | None], dict] | None = None,
    provider: str = "antigravity",
    model_name: str | None = None,
    max_attempts: int = 3,
    active_mock_probe: bool = False,
    max_active_probes: int = 3,
    base_sha: str | None = None,
    head_sha: str | None = None,
    probe_lib_dir: Path | None = None,
    mock_runtime_pkgs: Path | None = None,
    mock_hardening_root: Path | None = None,
    vllm_src: Path | None = None,
) -> dict:
    """Verify actionable issues in `report_path` against `target_repo` and emit manifest + verified report."""
    resolved_executor = resolve_executor(
        executor,
        target_repo,
        remote_mock=remote_mock,
        mock_runtime_pkgs=mock_runtime_pkgs,
        mock_hardening_root=mock_hardening_root,
        vllm_src=vllm_src,
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    issues = report.get("issues") or []
    target_label = target_name or target_repo.name
    out_dir.mkdir(parents=True, exist_ok=True)
    cases_dir = out_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    # When verifying a specific git PR commit (`head_sha`), materialize an isolated snapshot
    # of that exact commit so parallel workers never collide on the shared git working tree.
    comp_meta = report.get("comparison") or {}
    eff_head_for_snap = head_sha or comp_meta.get("target_commit")
    exec_repo = target_repo
    is_git_repo = (target_repo / ".git").exists() or (
        (target_repo / "HEAD").is_file() and (target_repo / "objects").is_dir()
    )
    if eff_head_for_snap and is_git_repo:
        snap_dir = out_dir / "_pr_snapshot"
        if snap_dir.exists():
            shutil.rmtree(snap_dir)
        snap_dir.mkdir(parents=True, exist_ok=True)
        arch = subprocess.run(
            ["git", "-C", str(target_repo), "archive", str(eff_head_for_snap)],
            capture_output=True,
            timeout=60,
        )
        if arch.returncode == 0 and arch.stdout:
            untar = subprocess.run(
                ["tar", "-x", "-C", str(snap_dir)],
                input=arch.stdout,
                capture_output=True,
                timeout=60,
            )
            if untar.returncode == 0:
                exec_repo = snap_dir

    remote_repo_synced = False
    if resolved_executor == "remote_rsimock" and remote_mock:
        health = _check_remote_container_health(remote_mock)
        if not health.get("healthy"):
            env_note = _sanitize_tsv(f"ENV_DOWN: {health.get('detail')}", max_len=200)
            down_results = [
                {
                    "issue_id": str(iss.get("id") or f"I{idx}"),
                    "case_id": f"{target_label}-{str(iss.get('id') or f'I{idx}').lower()}",
                    "route": "mock-e2e",
                    "level": "L2",
                    "execution_mode": "remote_rsimock",
                    "level_reason": "container_health_preflight_failed",
                    "verdict": "ENV_DOWN",
                    "note": env_note,
                    "before_fix": None,
                    "after_fix": None,
                    "gate_path": None,
                }
                for idx, iss in enumerate(issues, start=1)
                if str(iss.get("status") or "").strip().lower() in ("supported", "open", "runtime_unverified", "blocked")
            ]
            summary = {
                "target": target_label,
                "requested_executor": executor,
                "executor": resolved_executor,
                "env_down": True,
                "env_health": health,
                "report": str(report_path),
                "verified_report": str(report_path),
                "manifest": str(out_dir / "manifest.tsv"),
                "total_triaged": len(down_results),
                "confirmed_ids": [],
                "refuted_ids": [],
                "unreachable_ids": [],
                "inconclusive_ids": [],
                "env_down_ids": [r["issue_id"] for r in down_results],
                "results": down_results,
            }
            (out_dir / "repro_summary.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            return summary

    synth_fn = synthesizer
    manifest_rows: list[dict] = []
    results: list[dict] = []
    verified_report = copy.deepcopy(report)
    verified_by_id = {
        str(row.get("id") or "").strip(): row
        for row in (verified_report.get("issues") or [])
        if row.get("id")
    }
    today = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    fingerprint = _default_fingerprint(report)

    for idx, issue in enumerate(issues, start=1):
        status = str(issue.get("status") or "").strip().lower()
        if status not in ("supported", "open", "runtime_unverified", "blocked"):
            continue
        if status == "blocked" and (issue.get("blocker") or {}).get("kind") not in (
            "runtime_evidence",
            "missing_configuration",
            "missing_source",
        ):
            continue

        issue_id = str(issue.get("id") or f"I{idx}").strip()
        triage = triage_issue(issue)
        http_serve_available = bool(os.getenv("RSI_MOCK_SERVE_URL"))
        level_plan = select_verification_level(
            issue, triage, resolved_executor, http_serve_available=http_serve_available
        )
        case_id = f"{target_label}-{issue_id.lower()}"
        case_dir = cases_dir / case_id
        case_dir.mkdir(parents=True, exist_ok=True)

        # Route hardware-only issues directly to UNREACHABLE without wasting CPU cycles
        if level_plan["execution_mode"] == "skip_hardware":
            verdict = "UNREACHABLE"
            note = triage["notes"]
            entry_point = triage["entry"]
            gate_path = None
            before_res = None
            after_res = None
            probe_source = "skipped_hardware"
        else:
            from rsi_analysis.verification.probe_introspect import (
                introspect_issue_targets,
                parse_trackable_entry,
            )
            from rsi_analysis.verification.probe_library import match_probe, register_probe

            snippets = _extract_issue_snippets(exec_repo, issue)
            extra_roots = [vllm_src] if vllm_src and Path(vllm_src).is_dir() else None
            introspection = introspect_issue_targets(exec_repo, issue, snippets, extra_roots=extra_roots)
            issue_for_synth = {
                **issue,
                "_verification_plan": level_plan,
                "_target_introspection": introspection,
            }
            last_err: str | None = None
            exec_res: dict | None = None
            entry_point = triage["entry"]
            if parse_trackable_entry(entry_point) is None and introspection.get("primary_entry"):
                entry_point = str(introspection["primary_entry"])
            script_path = case_dir / "case_script.py"
            patch_path = case_dir / "fix.patch"
            probe_source = "synthesized"

            def _run_probe_once(use_patch: bool, target_entry_arg: str | None = None) -> dict:
                nonlocal remote_repo_synced
                track_entry = target_entry_arg if parse_trackable_entry(target_entry_arg) else None
                if resolved_executor == "remote_rsimock":
                    if not remote_mock:
                        raise RuntimeError("remote_rsimock executor requires --remote-mock")
                    if not remote_repo_synced:
                        ssh_host, _ = parse_remote_mock(remote_mock)
                        _sync_repo_to_remote(
                            ssh_host=ssh_host,
                            target_repo=exec_repo,
                            remote_host_repo_dir=f"{remote_workspace_host.rstrip('/')}/remote_repro/{target_label}/repo",
                        )
                        remote_repo_synced = True
                    return _execute_remote_rsimock(
                        remote_mock=remote_mock,
                        target_label=target_label,
                        case_id=case_id,
                        case_script=script_path,
                        fix_patch=patch_path if use_patch else None,
                        local_gate_out=case_dir / "gate.json",
                        remote_workspace_host=remote_workspace_host,
                        remote_workspace_container=remote_workspace_container,
                        target_entry=track_entry,
                    )
                if resolved_executor == "rsimock":
                    gate_out = case_dir / "gate.json"
                    default_pkgs = (
                        Path("/workspace/rsi-mock/mock-runtime/mock_packages")
                        if Path("/workspace/rsi-mock/mock-runtime/mock_packages").is_dir()
                        else HERE.parent / "rsi-mock/mock-runtime/mock_packages"
                    )
                    default_hard = (
                        Path("/workspace/rsi-mock/mock-hardening")
                        if Path("/workspace/rsi-mock/mock-hardening").is_dir()
                        else HERE.parent / "rsi-mock/mock-hardening"
                    )
                    return run_rsimock_closed_loop(
                        pr_id=case_id,
                        pr_repo=exec_repo,
                        case_script=script_path,
                        fix_patch=patch_path if use_patch else None,
                        gate_out=gate_out if use_patch else None,
                        mock_runtime_pkgs=mock_runtime_pkgs or default_pkgs,
                        mock_hardening_root=mock_hardening_root or default_hard,
                        vllm_src=vllm_src or Path("/vllm-workspace/vllm"),
                        before_only=not use_patch,
                        target_entry=track_entry,
                    )
                return _execute_local_closed_loop(
                    target_repo=exec_repo,
                    case_script=script_path,
                    fix_patch=patch_path if use_patch else None,
                    target_entry=track_entry,
                )

            # Tier 1: Probe-Library-First — reuse a verified probe before asking LLM to synthesize
            matched_probe = match_probe(issue, probe_lib_dir=probe_lib_dir)
            if matched_probe is not None:
                try:
                    script_path.write_text(matched_probe["script_text"], encoding="utf-8")
                    if matched_probe.get("entry"):
                        entry_point = str(matched_probe["entry"])
                    lib_res = _run_probe_once(use_patch=False, target_entry_arg=entry_point)
                    lib_before = lib_res.get("before_fix") or {}
                    lib_st = str(lib_before.get("status") or "").upper()
                    lib_missed_target = (
                        lib_st == "NOT_TRIGGERED"
                        and bool(lib_before.get("target_entry_checked"))
                        and lib_before.get("target_entry_hits") == 0
                    )
                    if lib_st in ("CONFIRMED", "NOT_TRIGGERED") and not lib_missed_target:
                        exec_res = lib_res
                        probe_source = f"library:{matched_probe['id']}"
                    elif lib_missed_target:
                        last_err = (
                            f"library probe `{matched_probe['id']}` did not execute target "
                            f"{lib_before.get('target_entry_checked')} (hits=0)"
                        )
                except Exception as exc:  # noqa: BLE001 - fall back to LLM synthesis if library probe errors
                    last_err = f"library probe `{matched_probe['id']}` fallback: {exc}"

            if exec_res is None:
                if synth_fn is None:
                    synth_fn = _build_synthesizer(provider, model_name)
                attempt_snippets = list(snippets)
                last_script_text = ""
                total_attempts = max(1, max_attempts)
                for attempt in range(1, total_attempts + 1):
                    try:
                        artifact = synth_fn(issue_for_synth, attempt_snippets, last_err)
                        last_script_text = str(artifact["case_script"])
                        script_path.write_text(last_script_text, encoding="utf-8")
                        raw_patch, patch_build_err = _materialize_fix_patch(exec_repo, artifact)
                        if patch_build_err:
                            raise RuntimeError(f"Invalid fix_edits: {patch_build_err}")
                        has_patch = bool(raw_patch.strip())
                        if has_patch:
                            patch_path.write_text(raw_patch.rstrip() + "\n", encoding="utf-8")
                        elif patch_path.exists():
                            patch_path.unlink()
                        if artifact.get("entry"):
                            entry_point = str(artifact["entry"])

                        if resolved_executor == "rsimock" and not has_patch:
                            raise RuntimeError("rsimock executor requires a non-empty fix_patch")
                        exec_res = _run_probe_once(use_patch=has_patch, target_entry_arg=entry_point)
                        before_obj = exec_res.get("before_fix") or {}
                        before_st = str(before_obj.get("status") or "").upper()
                        before_detail = str(before_obj.get("detail") or "")
                        missed_target = (
                            before_st == "NOT_TRIGGERED"
                            and bool(before_obj.get("target_entry_checked"))
                            and before_obj.get("target_entry_hits") == 0
                        )
                        retry_reason: tuple[str, str] | None = None
                        if before_st == "ERROR":
                            retry_reason = ("probe_error", f"Probe returned status=ERROR: {before_detail}")
                        elif missed_target:
                            retry_reason = (
                                "target_not_reached",
                                f"TARGET_NOT_REACHED: probe returned NOT_TRIGGERED without ever calling "
                                f"{before_obj.get('target_entry_checked')} (hits=0). "
                                f"Ensure run_e2e actually invokes the target symbol before concluding NOT_TRIGGERED. "
                                f"Detail: {before_detail}",
                            )
                        elif before_st == "CONFIRMED" and _is_harness_noise(before_detail):
                            retry_reason = (
                                "harness_noise",
                                f"Probe hit mock/harness artifact instead of real defect: {before_detail}",
                            )

                        if retry_reason is not None and attempt < total_attempts:
                            failure_kind, diag_msg = retry_reason
                            exec_res = None
                            attempt_snippets.extend(
                                _extract_traceback_snippets(exec_repo, diag_msg, attempt_snippets)
                            )
                            issue_for_synth["_repair_context"] = {
                                "attempt": attempt,
                                "failure_kind": failure_kind,
                                "error_detail": diag_msg[-2000:],
                                "previous_case_script": last_script_text[-6000:],
                            }
                            last_err = f"attempt {attempt} ({failure_kind}): {diag_msg}"
                            continue
                        last_err = None
                        break
                    except Exception as exc:  # noqa: BLE001 - bounded probe synthesis/harness retry
                        err_text = str(exc)
                        exec_res = None
                        attempt_snippets.extend(
                            _extract_traceback_snippets(exec_repo, err_text, attempt_snippets)
                        )
                        issue_for_synth["_repair_context"] = {
                            "attempt": attempt,
                            "failure_kind": "execution_exception",
                            "error_detail": err_text[-2000:],
                            "previous_case_script": last_script_text[-6000:],
                        }
                        last_err = f"attempt {attempt}: {err_text}"

            if exec_res is None:
                verdict = "INCONCLUSIVE"
                note = _sanitize_tsv(f"probe_failed: {last_err}", max_len=180)
                gate_path = None
                before_res = None
                after_res = None
            else:
                verdict, detail_note = _classify_verdict(exec_res)
                note = _sanitize_tsv(detail_note, max_len=180)
                gate_path = exec_res.get("gate_path")
                before_res = exec_res.get("before_fix")
                after_res = exec_res.get("after_fix")
                # Tier 3: Auto-register newly synthesized probes that pass closed-loop verification
                # (skip writing to default global library during unit tests injecting a custom synthesizer)
                if (
                    probe_source == "synthesized"
                    and (synthesizer is None or probe_lib_dir is not None)
                    and verdict == "CONFIRMED"
                    and isinstance(after_res, dict)
                    and str(after_res.get("status") or "").upper() == "NOT_TRIGGERED"
                    and script_path.is_file()
                    and entry_point
                ):
                    try:
                        register_probe(
                            entry=entry_point,
                            script_text=script_path.read_text(encoding="utf-8"),
                            triggers=[entry_point.split(".")[-1]],
                            description=str(issue.get("question") or "")[:200],
                            probe_lib_dir=probe_lib_dir,
                        )
                    except Exception:
                        pass

        # Annotate copy of report so benchmark_suite.py can distinguish EXTRA_REAL_BUG vs FALSE_POSITIVE
        v_issue = verified_by_id.get(issue_id)
        if v_issue is not None:
            v_issue["runtime_verdict"] = verdict
            v_issue["runtime_note"] = note
            if verdict == "CONFIRMED":
                v_issue["verified_real_bug"] = True
                if str(v_issue.get("status") or "").lower() != "supported":
                    v_issue["status"] = "supported"
                    if not v_issue.get("attribution"):
                        v_issue["attribution"] = "introduced_by_pr"
                    verdict_obj = verified_report.get("pr_verdict")
                    if not isinstance(verdict_obj, dict):
                        verdict_obj = {}
                        verified_report["pr_verdict"] = verdict_obj
                    verdict_obj["decision"] = "REQUEST_CHANGES"
                    blocking = list(verdict_obj.get("blocking_issue_ids") or [])
                    if issue_id not in blocking:
                        blocking.append(issue_id)
                    verdict_obj["blocking_issue_ids"] = blocking

        manifest_rows.append({
            "case_id": case_id,
            "target": target_label,
            "finding": issue_id,
            "level": level_plan["level"],
            "entry": _sanitize_tsv(entry_point, max_len=120),
            "trigger_conditions": _sanitize_tsv(issue.get("configuration") or "default", max_len=140),
            "expected_symptom": _sanitize_tsv(issue.get("decision") or issue.get("question") or "defect", max_len=140),
            "control": triage["control"],
            "observe": triage["observe"],
            "verdict": verdict,
            "fingerprint": fingerprint,
            "rerun": f"python3 {HERE / 'auto_repro.py'} --report {report_path} --target-repo {target_repo} --out-dir {out_dir}",
            "last_run": today,
            "notes": note,
        })
        results.append({
            "issue_id": issue_id,
            "case_id": case_id,
            "route": triage["route"],
            "level": level_plan["level"],
            "execution_mode": level_plan["execution_mode"],
            "probe_source": probe_source,
            "level_reason": level_plan["reason"],
            "verdict": verdict,
            "note": note,
            "before_fix": before_res,
            "after_fix": after_res,
            "gate_path": gate_path,
        })

    # Mock-First active probing: when enabled and passive triage yielded 0 CONFIRMED issues
    # (e.g. static review gave APPROVE with issues=0), actively probe high-risk changed files.
    active_probe_results: list[dict] = []
    if active_mock_probe and not any(r["verdict"] == "CONFIRMED" for r in results):
        comp = report.get("comparison") or {}
        eff_base = base_sha or comp.get("baseline_commit") or comp.get("merge_base")
        eff_head = head_sha or comp.get("target_commit")
        plan: dict | None = None
        if eff_base and eff_head:
            try:
                plan = build_active_probe_plan(
                    target_repo, str(eff_base), str(eff_head), max_targets=max(1, max_active_probes)
                )
            except Exception:
                plan = None
        if plan is None:
            changed_paths = [str(p) for p in (report.get("changed_paths") or []) if p]
            if not changed_paths:
                changed_paths = [str(p) for p in (report.get("inspected_paths") or []) if p][:20]
            plan = {
                "repo_path": str(target_repo),
                "base_sha": eff_base or "",
                "head_sha": eff_head or "",
                "changed_paths": changed_paths,
                "targets": classify_probe_targets(changed_paths, "")[: max(1, max_active_probes)],
                "diff_excerpt": "",
            }

        for p_idx, p_target in enumerate(plan.get("targets") or [], start=1):
            issue_id = f"M{p_idx}"
            cat = str(p_target.get("category") or "active_mock_probe")
            case_id = f"{target_label}-{issue_id.lower()}"
            case_dir = cases_dir / case_id
            case_dir.mkdir(parents=True, exist_ok=True)
            if synth_fn is None:
                synth_fn = _build_synthesizer(provider, model_name)

            snippets: list[dict] = []
            for rel_f in (p_target.get("files") or [])[:4]:
                fpath = exec_repo / rel_f
                if fpath.is_file():
                    try:
                        raw_lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
                        f_diff = _file_diff_for_hunks(
                            target_repo, eff_base, eff_head, rel_f, str(plan.get("diff_excerpt") or "")
                        )
                        windows = _extract_diff_hunk_windows(f_diff, rel_f, len(raw_lines))
                        for lo, hi in windows:
                            snippets.append({
                                "path": rel_f,
                                "start": lo,
                                "end": hi,
                                "code": "\n".join(
                                    f"{ln}: {raw_lines[ln - 1]}" for ln in range(lo, hi + 1)
                                ),
                            })
                    except OSError:
                        pass

            probe_issue = {
                "id": issue_id,
                "phase": "prefill",
                "status": "open",
                "question": f"Mock-First active probe ({cat}) on {', '.join(p_target.get('files') or [])}",
                "observation": build_active_probe_prompt(plan, p_target),
                "probe_category": cat,
                "_verification_plan": {
                    "level": "L2" if resolved_executor in ("rsimock", "remote_rsimock") else "L1",
                    "execution_mode": "active_mock_probe",
                    "reason": f"Mock-First active probe for category={cat}",
                },
            }
            last_err = None
            exec_res = None
            entry_point = (p_target.get("files") or ["unknown"])[0]
            script_path = case_dir / "case_script.py"
            patch_path = case_dir / "fix.patch"

            def _exec_active_probe(use_patch: bool) -> dict:
                nonlocal remote_repo_synced
                if resolved_executor == "remote_rsimock":
                    if not remote_mock:
                        raise RuntimeError("remote_rsimock executor requires --remote-mock")
                    if not remote_repo_synced:
                        ssh_host, _ = parse_remote_mock(remote_mock)
                        _sync_repo_to_remote(
                            ssh_host=ssh_host,
                            target_repo=exec_repo,
                            remote_host_repo_dir=f"{remote_workspace_host.rstrip('/')}/remote_repro/{target_label}/repo",
                        )
                        remote_repo_synced = True
                    return _execute_remote_rsimock(
                        remote_mock=remote_mock,
                        target_label=target_label,
                        case_id=case_id,
                        case_script=script_path,
                        fix_patch=patch_path if use_patch else None,
                        local_gate_out=case_dir / "gate.json",
                        remote_workspace_host=remote_workspace_host,
                        remote_workspace_container=remote_workspace_container,
                    )
                if resolved_executor == "rsimock":
                    gate_out = case_dir / "gate.json"
                    default_pkgs = (
                        Path("/workspace/rsi-mock/mock-runtime/mock_packages")
                        if Path("/workspace/rsi-mock/mock-runtime/mock_packages").is_dir()
                        else HERE.parent / "rsi-mock/mock-runtime/mock_packages"
                    )
                    default_hard = (
                        Path("/workspace/rsi-mock/mock-hardening")
                        if Path("/workspace/rsi-mock/mock-hardening").is_dir()
                        else HERE.parent / "rsi-mock/mock-hardening"
                    )
                    return run_rsimock_closed_loop(
                        pr_id=case_id,
                        pr_repo=exec_repo,
                        case_script=script_path,
                        fix_patch=patch_path if use_patch else None,
                        gate_out=gate_out if use_patch else None,
                        mock_runtime_pkgs=mock_runtime_pkgs or default_pkgs,
                        mock_hardening_root=mock_hardening_root or default_hard,
                        vllm_src=vllm_src or Path("/vllm-workspace/vllm"),
                        before_only=not use_patch,
                    )
                return _execute_local_closed_loop(
                    target_repo=exec_repo,
                    case_script=script_path,
                    fix_patch=patch_path if use_patch else None,
                )

            for attempt in range(1, max(1, max_attempts) + 1):
                try:
                    artifact = synth_fn(probe_issue, snippets, last_err)
                    script_path.write_text(artifact["case_script"], encoding="utf-8")
                    raw_patch, s1_patch_err = _materialize_fix_patch(exec_repo, artifact)
                    has_patch = bool(raw_patch.strip())
                    if has_patch:
                        patch_path.write_text(raw_patch.rstrip() + "\n", encoding="utf-8")
                    elif patch_path.exists():
                        patch_path.unlink()
                    if artifact.get("entry"):
                        entry_point = str(artifact["entry"])

                    # Stage 1: Execute probe (before-only when fix_patch is omitted)
                    exec_res = _exec_active_probe(has_patch)
                    before_obj = exec_res.get("before_fix") or {}
                    before_st = str(before_obj.get("status") or "").upper()
                    before_detail = str(before_obj.get("detail") or "")
                    after_obj = exec_res.get("after_fix") or {}
                    after_st = str(after_obj.get("status") or "").upper()

                    # Stage 2 (Two-Stage Closed-Loop Verification & Error-Feedback Repair):
                    # Whenever Stage 1 confirms a real non-noise failure but closed-loop verification
                    # has not yet cleared the error (either fix_patch was omitted, patch failed to apply,
                    # or after_fix did not return NOT_TRIGGERED), feed the exact runtime failure, Stage-1
                    # probe script, traceback-expanded source context, and after_fix traceback back into
                    # a bounded patch repair loop.
                    if (
                        before_st == "CONFIRMED"
                        and after_st != "NOT_TRIGGERED"
                        and not _is_harness_noise(before_detail)
                    ):
                        stage1_script = script_path.read_text(encoding="utf-8")
                        best_exec_res = exec_res
                        s2_snippets = list(snippets)
                        s2_snippets.extend(
                            _extract_traceback_snippets(
                                exec_repo,
                                before_detail + "\n" + str(after_obj.get("detail") or ""),
                                s2_snippets,
                            )
                        )
                        stage2_ctx: dict = {
                            "stage1_case_script": stage1_script[-6000:],
                            "stage1_before_fix": {
                                "status": before_st,
                                "entry": before_obj.get("entry") or entry_point,
                                "detail": before_detail[:1500],
                            },
                            "last_after_fix": (
                                {
                                    "status": after_st,
                                    "detail": str(after_obj.get("detail") or "")[:1200],
                                    "stdout_tail": list(after_obj.get("stdout_tail") or [])[-5:],
                                }
                                if after_obj
                                else None
                            ),
                            "last_patch_error": str(exec_res.get("patch_error") or s1_patch_err or "")[:900] or None,
                            "last_fix_patch": raw_patch[:800] if raw_patch else None,
                        }
                        stage2_issue = dict(probe_issue)
                        stage2_issue["_stage2_context"] = stage2_ctx
                        stage2_issue["observation"] = (
                            "STAGE-2 CLOSED-LOOP FIX SYNTHESIS (fix_edits or fix_patch is MANDATORY, NOT optional): "
                            "Your Stage-1 active probe CONFIRMED a real runtime failure on before_fix at "
                            f"{before_obj.get('entry') or entry_point}: {before_detail[:1200]}.\n"
                            "You MUST return a non-empty, minimal, surgical fix via `fix_edits` (preferred: "
                            "exact verbatim `target`/`replacement` substrings copied from `source_snippets` without "
                            "line-number prefixes) or a valid unified diff `fix_patch` (`--- a/...`, `+++ b/...`) "
                            "that fixes this exact defect in the target repo so `after_fix` returns `NOT_TRIGGERED`.\n"
                            "Base `case_script` on `stage2_context.stage1_case_script` so `before_fix` still returns "
                            "`CONFIRMED` (you may isolate the confirmed failing check or fix a probe-side mock attribute "
                            "gap if `after_fix` fails on an unrelated mock fixture issue)."
                        )
                        if after_obj:
                            a_detail = str(after_obj.get("detail") or "")
                            a_tail = " | ".join(str(x) for x in (after_obj.get("stdout_tail") or []))
                            stage2_err: str | None = (
                                f"Stage-1 after_fix did NOT clear the failure (after_fix={after_st}): "
                                f"{a_detail[:1200]}"
                                + (f"\nstdout_tail: {a_tail[:400]}" if a_tail else "")
                                + "\nInspect the exact exception/assertion above and emit corrected `fix_edits` "
                                "or `fix_patch` (and fix any probe-side mock gap if needed) so "
                                "`before_fix=CONFIRMED` and `after_fix=NOT_TRIGGERED`."
                            )
                        elif exec_res.get("patch_error") or s1_patch_err:
                            stage2_err = (
                                "Stage-1 patch failed to apply cleanly: "
                                f"{str(exec_res.get('patch_error') or s1_patch_err)[:1000]}\n"
                                "Use `fix_edits` with exact verbatim substrings from `source_snippets` (no line numbers)."
                            )
                        else:
                            stage2_err = (
                                "STAGE-2 CLOSED-LOOP FIX SYNTHESIS: Provide REQUIRED `fix_edits` or non-empty "
                                f"`fix_patch` fixing: {before_detail[:1000]}"
                            )
                        for _s2_try in range(4):
                            try:
                                stage2_art = synth_fn(stage2_issue, s2_snippets, stage2_err)
                            except Exception as s2_synth_exc:  # noqa: BLE001
                                stage2_err = f"Stage-2 synthesis failed: {s2_synth_exc}"
                                continue
                            stage2_patch, s2_patch_err = _materialize_fix_patch(exec_repo, stage2_art)
                            if s2_patch_err:
                                stage2_ctx["last_patch_error"] = s2_patch_err[:900]
                                stage2_err = (
                                    f"Stage-2 `fix_edits` failed to compile into a patch: {s2_patch_err}\n"
                                    "Ensure each `target` matches an exact contiguous substring in `source_snippets` "
                                    "without line-number prefixes (or emit a clean unified diff `fix_patch`)."
                                )
                                continue
                            if not stage2_patch:
                                stage2_err = (
                                    "Stage-2 error: both `fix_edits` and `fix_patch` were empty. You MUST return "
                                    "non-empty `fix_edits` or a unified diff `fix_patch` fixing the confirmed failure."
                                )
                                continue
                            s2_script = str(stage2_art.get("case_script") or "")
                            if s2_script.strip():
                                script_path.write_text(s2_script, encoding="utf-8")
                            else:
                                script_path.write_text(stage1_script, encoding="utf-8")
                            patch_path.write_text(stage2_patch.rstrip() + "\n", encoding="utf-8")
                            try:
                                s2_res = _exec_active_probe(True)
                            except Exception as s2_exc:  # noqa: BLE001
                                script_path.write_text(stage1_script, encoding="utf-8")
                                exc_text = str(s2_exc)
                                s2_snippets.extend(_extract_traceback_snippets(exec_repo, exc_text, s2_snippets))
                                stage2_ctx["last_patch_error"] = exc_text[-1000:]
                                stage2_ctx["last_fix_patch"] = stage2_patch[:800]
                                stage2_err = (
                                    f"Stage-2 patch/execution failed: {exc_text[-1400:]}\n"
                                    "Use `fix_edits` with exact verbatim lines from `source_snippets` and ensure "
                                    "`after_fix` completes cleanly."
                                )
                                continue
                            s2_before = s2_res.get("before_fix") or {}
                            s2_before_st = str(s2_before.get("status") or "").upper()
                            s2_after = s2_res.get("after_fix") or {}
                            s2_after_st = str(s2_after.get("status") or "").upper()
                            stage2_ctx["last_fix_patch"] = stage2_patch[:800]
                            stage2_ctx["last_patch_error"] = str(s2_res.get("patch_error") or "")[:900] or None
                            stage2_ctx["last_after_fix"] = (
                                {
                                    "status": s2_after_st,
                                    "detail": str(s2_after.get("detail") or "")[:1200],
                                    "stdout_tail": list(s2_after.get("stdout_tail") or [])[-5:],
                                }
                                if s2_after
                                else None
                            )
                            if s2_before_st == "CONFIRMED" and s2_after_st == "NOT_TRIGGERED":
                                best_exec_res = s2_res
                                break
                            if s2_before_st == "CONFIRMED" and (
                                s2_res.get("after_fix") is not None or best_exec_res.get("after_fix") is None
                            ):
                                best_exec_res = s2_res
                            s2_snippets.extend(
                                _extract_traceback_snippets(
                                    exec_repo,
                                    str(s2_after.get("detail") or "") + "\n" + str(s2_before.get("detail") or ""),
                                    s2_snippets,
                                )
                            )
                            if s2_res.get("patch_error"):
                                stage2_err = (
                                    f"Stage-2 `patch -p1` failed: {str(s2_res.get('patch_error'))[:1000]}\n"
                                    "Prefer `fix_edits` with exact verbatim substrings from `source_snippets`."
                                )
                            elif s2_before_st != "CONFIRMED":
                                script_path.write_text(stage1_script, encoding="utf-8")
                                stage2_err = (
                                    f"Stage-2 regression: `before_fix` changed to {s2_before_st} "
                                    f"({str(s2_before.get('detail') or '')[:800]}). "
                                    "Preserve the Stage-1 reproduction from `stage2_context.stage1_case_script` so "
                                    "`before_fix` returns `CONFIRMED`."
                                )
                            else:
                                s2_a_detail = str(s2_after.get("detail") or "")
                                s2_a_tail = " | ".join(str(x) for x in (s2_after.get("stdout_tail") or []))
                                stage2_err = (
                                    f"Stage-2 after_fix still did NOT clear the failure (after_fix={s2_after_st}): "
                                    f"{s2_a_detail[:1200]}"
                                    + (f"\nstdout_tail: {s2_a_tail[:400]}" if s2_a_tail else "")
                                    + f"\nPrevious patch did not resolve it:\n{stage2_patch[:500]}\n"
                                    "Revise `fix_edits`/`fix_patch` (and fix any probe-side mock attribute gap or "
                                    "isolate the confirmed defect check in `case_script`) so `before_fix=CONFIRMED` "
                                    "and `after_fix=NOT_TRIGGERED`."
                                )
                        exec_res = best_exec_res
                        before_obj = exec_res.get("before_fix") or {}
                        before_st = str(before_obj.get("status") or "").upper()
                        after_obj = exec_res.get("after_fix") or {}
                        after_st = str(after_obj.get("status") or "").upper()

                    if before_st == "ERROR" and attempt < max(1, max_attempts):
                        raise RuntimeError(
                            f"Active probe returned status=ERROR: {(exec_res.get('before_fix') or {}).get('detail', '')}"
                        )
                    last_err = None
                    break
                except Exception as exc:  # noqa: BLE001
                    last_err = f"attempt {attempt}: {exc}"

            if exec_res is None:
                verdict = "INCONCLUSIVE"
                note = _sanitize_tsv(f"active_probe_failed: {last_err}", max_len=180)
                gate_path = None
                before_res = None
                after_res = None
            else:
                verdict, detail_note = _classify_verdict(exec_res, require_closed_loop=True)
                note = _sanitize_tsv(detail_note, max_len=180)
                gate_path = exec_res.get("gate_path")
                before_res = exec_res.get("before_fix")
                after_res = exec_res.get("after_fix")

            active_probe_results.append({
                "issue_id": issue_id,
                "category": cat,
                "files": list(p_target.get("files") or []),
                "status": "CONFIRMED" if verdict == "CONFIRMED" else "NOT_TRIGGERED",
                "detail": (before_res or {}).get("detail") or note,
                "entry": (before_res or {}).get("entry") or entry_point,
                "phase": "prefill",
            })
            manifest_rows.append({
                "case_id": case_id,
                "target": target_label,
                "finding": issue_id,
                "level": "L2" if resolved_executor in ("rsimock", "remote_rsimock") else "L1",
                "entry": _sanitize_tsv(entry_point, max_len=120),
                "trigger_conditions": _sanitize_tsv(f"active_mock_probe:{cat}", max_len=140),
                "expected_symptom": _sanitize_tsv(note, max_len=140),
                "control": "active_mock_probe",
                "observe": cat,
                "verdict": verdict,
                "fingerprint": fingerprint,
                "rerun": f"python3 {HERE / 'auto_repro.py'} --report {report_path} --target-repo {target_repo} --out-dir {out_dir} --active-mock-probe",
                "last_run": today,
                "notes": note,
            })
            results.append({
                "issue_id": issue_id,
                "case_id": case_id,
                "route": f"active_mock_probe:{cat}",
                "level": "L2" if resolved_executor in ("rsimock", "remote_rsimock") else "L1",
                "execution_mode": "active_mock_probe",
                "level_reason": f"Mock-First active probe ({cat})",
                "verdict": verdict,
                "note": note,
                "before_fix": before_res,
                "after_fix": after_res,
                "gate_path": gate_path,
            })

        if active_probe_results:
            verified_report = inject_confirmed_probes_into_report(verified_report, active_probe_results)

    manifest_path = out_dir / "manifest.tsv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS, delimiter="\t")
        writer.writeheader()
        writer.writerows(manifest_rows)

    verified_report_path = out_dir / "report_verified.json"
    verified_report_path.write_text(json.dumps(verified_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    confirmed_ids = [r["issue_id"] for r in results if r["verdict"] == "CONFIRMED"]
    refuted_ids = [r["issue_id"] for r in results if r["verdict"] == "REFUTED"]
    unreachable_ids = [r["issue_id"] for r in results if r["verdict"] == "UNREACHABLE"]
    inconclusive_ids = [r["issue_id"] for r in results if r["verdict"] == "INCONCLUSIVE"]

    summary = {
        "target": target_label,
        "requested_executor": executor,
        "executor": resolved_executor,
        "report": str(report_path),
        "verified_report": str(verified_report_path),
        "manifest": str(manifest_path),
        "total_triaged": len(results),
        "confirmed_ids": confirmed_ids,
        "refuted_ids": refuted_ids,
        "unreachable_ids": unreachable_ids,
        "inconclusive_ids": inconclusive_ids,
        "results": results,
    }
    summary_path = out_dir / "repro_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Auto-synthesize and execute isolated reproduction probes for an rsi-analysis report")
    parser.add_argument("--report", type=Path, required=True, help="Input rsi-analysis report JSON")
    parser.add_argument("--target-repo", type=Path, required=True, help="Target local repository")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for probes, manifest.tsv, and verified report")
    parser.add_argument("--target", help="Target label in manifest.tsv (defaults to target-repo basename)")
    parser.add_argument("--executor", choices=("auto", "local", "rsimock", "remote_rsimock"), default="auto")
    parser.add_argument("--remote-mock", help="Remote SSH[:container] for rsi-mock execution (e.g. server182:gq-vllm-backup)")
    parser.add_argument("--remote-workspace-host", default="/root/gq_workspace", help="Remote host workspace mount path")
    parser.add_argument("--remote-workspace-container", default="/workspace", help="Remote container workspace path")
    parser.add_argument("--provider", choices=("antigravity", "codex", "chat"), default="antigravity")
    parser.add_argument("--model", help="Synthesizer model name")
    parser.add_argument("--max-attempts", type=int, default=3, help="Max probe synthesis/repair attempts per issue")
    parser.add_argument("--active-mock-probe", action="store_true", help="Run Mock-First active probing on high-risk PR diffs even when static review emitted APPROVE")
    parser.add_argument("--max-active-probes", type=int, default=3, help="Max active probe categories to execute per PR")
    parser.add_argument("--base-sha", help="Optional git base SHA for active probe diff extraction")
    parser.add_argument("--head-sha", help="Optional git head SHA for active probe diff extraction")
    parser.add_argument("--mock-runtime-pkgs", type=Path)
    parser.add_argument("--mock-hardening-root", type=Path)
    parser.add_argument("--vllm-src", type=Path)
    args = parser.parse_args(argv)

    summary = verify_report(
        report_path=args.report,
        target_repo=args.target_repo,
        out_dir=args.out_dir,
        target_name=args.target,
        executor=args.executor,
        remote_mock=args.remote_mock,
        remote_workspace_host=args.remote_workspace_host,
        remote_workspace_container=args.remote_workspace_container,
        provider=args.provider,
        model_name=args.model,
        max_attempts=args.max_attempts,
        active_mock_probe=args.active_mock_probe,
        max_active_probes=args.max_active_probes,
        base_sha=args.base_sha,
        head_sha=args.head_sha,
        mock_runtime_pkgs=args.mock_runtime_pkgs,
        mock_hardening_root=args.mock_hardening_root,
        vllm_src=args.vllm_src,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
