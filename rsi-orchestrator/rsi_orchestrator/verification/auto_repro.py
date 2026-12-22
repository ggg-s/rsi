#!/usr/bin/env python3
"""Inner-loop Stage 2: Automatic reproduction probe synthesis and isolated verification.

Given an `rsi-analysis` JSON report and the target local repository:
1. Triages supported/open/runtime_unverified issues using `planner.triage_issue`.
   - Hardware-only routes (`real-npu`) are recorded as `UNREACHABLE` without CPU execution.
2. For each executable issue, extracts grounded source context from the target repo and
   asks a synthesizer (LLM or pluggable callable) to emit:
   - `case_script.py`: defines `run_e2e(phase: str) -> dict` returning
     `{"status": "CONFIRMED" | "NOT_TRIGGERED" | "ERROR", "detail": str, "entry": str, ...}`
   - optional `fix.patch`: unified diff (`patch -p1`) to verify `after_fix == NOT_TRIGGERED`
3. Executes in an isolated temporary copy of `target_repo` (never mutating the original):
   - `--executor local`: clean subprocess with `target_repo` on `sys.path`
   - `--executor rsimock`: delegates to `pr_mock_e2e.run_experiment` with full `rsi-mock`
     bootstrap and targeted execution evidence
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
from rsi_orchestrator.paths_util import PROJECT_DIR
from typing import Callable

from rsi_orchestrator.verification.active_mock_probe import (
    build_active_probe_plan,
    build_active_probe_prompt,
    classify_probe_targets,
    inject_confirmed_probes_into_report,
)
from rsi_analysis.core.convergence import _unwrap_json_envelope
from rsi_analysis.inputs.pr_input import effective_issue_status
from rsi_orchestrator.verification.mock_bridge import MANIFEST_COLUMNS, _default_fingerprint, _sanitize_tsv
from rsi_mock.pr_mock_e2e import run_experiment, snapshot_path
from rsi_mock.sglang_env_adapter import sglang_source_root
from rsi_orchestrator.adjudication import _classify_verdict, _is_harness_noise
from rsi_orchestrator.verification.planner import active_plan, manifest_entry, select_verification_level, triage_issue, verification_issues

HERE = PROJECT_DIR


_BANNER_NOISE_RE = re.compile(
    r"^(?:\[?(?:INFO|WARNING|WARN|DEBUG)\]?\b|\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}|STDOUT:$|STDERR:$|Traceback \(most recent call last\):$)",
    re.I,
)


def _compact_probe_failure_note(prefix: str, err: object, max_len: int = 180) -> str:
    """Keep the tail Python exception / actionable failure line instead of leading INFO/WARNING banners."""
    raw = str(err or "").strip()
    if not raw:
        return _sanitize_tsv(prefix, max_len=max_len)
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if len(lines) <= 1:
        return _sanitize_tsv(f"{prefix}: {raw}", max_len=max_len)
    head = lines[0]
    m_att = re.match(r"^(attempt\s+\d+(?:\s*\([^)]+\))?:)\s*(.*)$", head)
    att_tag = m_att.group(1) if m_att else ""
    meaningful = [ln for ln in lines if not _BANNER_NOISE_RE.match(ln)]
    tail_lines = meaningful[-2:] if meaningful else lines[-2:]
    tail_summary = " | ".join(tail_lines)
    if att_tag and not tail_summary.startswith(att_tag):
        combined = f"{prefix}: {att_tag} {tail_summary}"
    else:
        combined = f"{prefix}: {tail_summary}"
    return _sanitize_tsv(combined, max_len=max_len)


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

    if has_mock_runtime and has_hardening and ((is_vllm_ascend and has_vllm) or sglang_source_root(target_repo)):
        return "rsimock"
    return "local"


def _extract_issue_snippets(target_repo: Path, issue: dict, max_files: int = 4, max_chars: int = 8000) -> list[dict]:
    """Read bounded source excerpts around files referenced in an issue's evidence/repair/call_chain."""
    paths_with_lines: dict[str, list[tuple[int, int]]] = {}

    def _add_ref(ref: object) -> None:
        if not isinstance(ref, dict) or ref.get("repo") not in (None, "target"):
            return
        raw_path = str(ref.get("path") or "").strip()
        if not raw_path:
            return
        start = int(ref.get("start") or ref.get("start_line") or ref.get("line") or 1)
        end = int(ref.get("end") or ref.get("end_line") or start + 30)
        paths_with_lines.setdefault(raw_path, []).append((max(1, start - 15), end + 20))

    for ev in issue.get("evidence") or []:
        _add_ref(ev)
    for origin in issue.get("handoff_history") or []:
        for ref in origin.get("evidence") or []:
            _add_ref(ref)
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


def _build_synthesizer(
    provider: str,
    model_name: str | None,
    reasoning_effort: str | None = None,
) -> Callable[[dict, list[dict], str | None], dict]:
    """Build an LLM-backed probe + patch synthesizer."""
    from rsi_analysis.cli.main import ChatModel, resolve_model_timeout
    call_timeout = resolve_model_timeout(None)
    if provider == "antigravity":
        from rsi_analysis.models.antigravity_model import AntigravityModel
        model = AntigravityModel(model_name or "gemini-4-neon-medium", timeout=call_timeout, reasoning_effort=reasoning_effort)
    elif provider == "codex":
        from rsi_analysis.models.codex_model import CodexModel
        model = CodexModel(model_name, timeout=call_timeout, reasoning_effort=reasoning_effort)
    else:
        model = ChatModel(
            os.getenv("RSI_MODEL_URL", ""),
            model_name or os.getenv("RSI_MODEL", ""),
            os.getenv("RSI_API_KEY"),
            timeout=call_timeout,
            reasoning_effort=reasoning_effort,
            max_retries=3,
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
        "5. Return all required_evidence fields from verification_plan using actual observations. For `rsimock_*` runs, `torch`, `torch.npu`, `vllm`, and `vllm_ascend` "
        "are ALREADY booted by `rsi-mock` — import them directly without installing global sys.meta_path stub finders.\n"
        "5b. For pure-function distributed selection/capacity/routing bugs (e.g. DP/EP/TP comm-method selection or "
        "capacity derivation that only depends on local token counts or group sizes), you do NOT need multi-process "
        "ranks: import reusable fixtures from `rsi_mock.mock_dist_fixtures` (`patch_parallel_groups`, "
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
        "5e. When `verification_plan.execution_mode == 'rsimock_http'` or `l1_service_escalation` is present, "
        "verify at the REAL HTTP service level (`L1`) using `from rsi_mock.http_traffic_harness import "
        "ensure_tiny_qwen2_model, post_http_completion, serve_and_drive_traffic`. Boot a real `vllm serve` "
        "process via `res = serve_and_drive_traffic(serve_argv, model_name='tiny-qwen2', site_hook_code=..., "
        "traffic_fn=...)` (use `ensure_tiny_qwen2_model()` as `serve_argv[0]` with `--block-size 128 --max-model-len 1024 "
        "--max-num-seqs 4 --enforce-eager` for fast ~60ms HTTP requests unless testing a specific checkpoint under "
        "`/workspace/fake_weights`). Always include `'http_status': res['http_status']` in the returned dict. "
        "If the outer live `vllm serve` engine loop self-heals or prevents the symptom, honestly return "
        "`status='NOT_TRIGGERED'`.\n"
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
        if issue.get("_l1_service_escalation"):
            payload["l1_service_escalation"] = issue["_l1_service_escalation"]
        if previous_error:
            payload["previous_harness_error"] = previous_error[-2500:]
        raw = model.respond([
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ])
        return _decode_synthesizer_reply(raw, issue)

    return _synthesize


_FENCED_PY_RE = re.compile(r"```(?:python|py)[ \t]*\r?\n(.*?)\r?\n?```", re.DOTALL | re.IGNORECASE)
_FENCED_DIFF_RE = re.compile(r"```(?:diff|patch)[ \t]*\r?\n(.*?)\r?\n?```", re.DOTALL | re.IGNORECASE)


def _decode_synthesizer_reply(raw: str, issue: dict) -> dict:
    """Parse synthesizer output robustly: scan valid JSON objects first, falling back to fenced Python blocks."""
    parsed: dict = {}
    try:
        parsed = _extract_json_object(
            _unwrap_json_envelope(raw),
            preferred_keys=("case_script", "fix_edits", "fix_patch", "entry"),
        )
    except ValueError:
        parsed = {}
    if not isinstance(parsed, dict):
        parsed = {}
    script = parsed.get("case_script")
    if not isinstance(script, str) or not script.strip():
        for m in _FENCED_PY_RE.finditer(raw or ""):
            code = m.group(1).strip()
            if "def run_e2e" in code:
                parsed["case_script"] = code + "\n"
                break
    if (not isinstance(parsed.get("fix_patch"), str) or not parsed.get("fix_patch", "").strip()) and not parsed.get("fix_edits"):
        for m in _FENCED_DIFF_RE.finditer(raw or ""):
            diff_txt = m.group(1).strip()
            if "--- " in diff_txt and "+++ " in diff_txt:
                parsed["fix_patch"] = diff_txt + "\n"
                break
    if not isinstance(parsed.get("case_script"), str) or not parsed.get("case_script", "").strip():
        s2_ctx = issue.get("_stage2_context") or {}
        fallback_script = s2_ctx.get("stage1_case_script")
        if isinstance(fallback_script, str) and fallback_script.strip():
            parsed["case_script"] = fallback_script
        else:
            raise ValueError("Synthesizer must return a JSON object (or ```python block) with 'case_script'")
    return parsed


def _extract_json_object(raw: str, preferred_keys: tuple[str, ...] = ("schema",)) -> dict:
    """Extract the last valid JSON dict from output that may contain SSH banners, logs (`{}`), or prose."""
    decoder = json.JSONDecoder()
    dicts: list[dict] = []
    text = raw or ""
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
    if preferred_keys:
        for obj in reversed(dicts):
            if any(k in obj for k in preferred_keys):
                return obj
    if dicts:
        return dicts[-1]
    raise ValueError(f"No JSON object found in output: {text[-600:]}")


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
        proc = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout
        )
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
            (
                f"CRT=$(command -v docker >/dev/null 2>&1 && echo docker || echo nerdctl); "
                f"$CRT inspect -f '{{{{.State.Running}}}}|{{{{.State.Status}}}}|{{{{.State.ExitCode}}}}' {shlex.quote(container)}"
            ),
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
    remote_workspace_host: str = "/root/gq_workspace",
    remote_workspace_container: str = "/workspace",
    timeout: int = 600,
    target_entry: str | None = None,
) -> dict:
    """Execute pr_mock_e2e.py inside a remote SSH host/Docker rsi-mock container and store the returned execution evidence."""
    ssh_host, container = parse_remote_mock(remote_mock)
    rel_base = f"remote_repro/{target_label}"
    host_case_dir = f"{remote_workspace_host.rstrip('/')}/{rel_base}/cases/{case_id}"
    exec_root = remote_workspace_container.rstrip("/") if container else remote_workspace_host.rstrip("/")
    exec_repo_dir = f"{exec_root}/{rel_base}/repo"
    exec_case_dir = f"{exec_root}/{rel_base}/cases/{case_id}"
    exec_script = f"{exec_case_dir}/case_script.py"
    exec_patch = f"{exec_case_dir}/fix.patch"

    files_to_send = [case_script]
    has_patch = fix_patch is not None and fix_patch.is_file() and bool(fix_patch.read_text(encoding="utf-8").strip())
    if has_patch and fix_patch is not None:
        files_to_send.append(fix_patch)

    uploaded = False
    if os.name != "nt" and shutil.which("scp") is not None:
        mk = _run_ssh_with_retry(
            ["ssh", ssh_host, f"mkdir -p {shlex.quote(host_case_dir)}"],
            timeout=60,
        )
        if mk.returncode != 0:
            raise RuntimeError(f"Failed to mkdir remote case dir on {ssh_host}: {mk.stderr[-600:]}")
        scp_put = _run_ssh_with_retry(
            ["scp", "-q", *(str(f) for f in files_to_send), f"{ssh_host}:{host_case_dir}/"],
            timeout=60,
        )
        uploaded = scp_put.returncode == 0

    if not uploaded:
        import io
        import tarfile

        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for fpath in files_to_send:
                raw_bytes = fpath.read_bytes().replace(b"\r\n", b"\n")
                info = tarfile.TarInfo(name=fpath.name)
                info.size = len(raw_bytes)
                info.mode = 0o644
                tf.addfile(info, io.BytesIO(raw_bytes))
        up_cmd = f"mkdir -p {shlex.quote(host_case_dir)} && tar -xzf - -C {shlex.quote(host_case_dir)}"
        up_proc = subprocess.run(
            ["ssh", ssh_host, up_cmd],
            input=buf.getvalue(),
            capture_output=True,
            timeout=60,
        )
        if up_proc.returncode != 0:
            err = (up_proc.stderr or b"").decode("utf-8", errors="replace")[-600:]
            raise RuntimeError(f"Failed to upload probe artifacts to {ssh_host}: {err}")

    entry_flag = f" --target-entry {shlex.quote(target_entry)}" if target_entry else ""
    e2e_finder = (
        f'for _p in '
        f'{shlex.quote(exec_root + "/rsi/rsi-mock/pr_mock_e2e.py")} '
        f'{shlex.quote(exec_root + "/rsi-mock/pr_mock_e2e.py")} '
        f'{shlex.quote(exec_root + "/pr_mock_e2e.py")}; '
        f'do [ -f "$_p" ] && _E2E="$_p" && break; done; '
        f'[ -n "${{_E2E:-}}" ] || {{ echo "Missing pr_mock_e2e.py under {exec_root}" >&2; exit 2; }}; '
    )
    compat_probe = (
        'if [ -z "${MOCK_VLLM_030_COMPAT+x}" ]; then '
        f'if grep -rq "NPUIPCTrainerWeightTransferEngine\\|ascend910_9363\\|0\\.30" {shlex.quote(exec_repo_dir + "/pyproject.toml")} {shlex.quote(exec_repo_dir + "/setup.py")} /vllm-workspace/vllm-ascend/setup.py 2>/dev/null; '
        'then export MOCK_VLLM_030_COMPAT=1; fi; fi; '
    )
    if has_patch:
        inner_cmd = (
            e2e_finder
            + compat_probe
            + 'python3 "$_E2E" '
            f"--pr-id {shlex.quote(case_id)} "
            f"--pr-repo {shlex.quote(exec_repo_dir)} "
            f"--case-script {shlex.quote(exec_script)} "
            f"--fix-patch {shlex.quote(exec_patch)} "
            f"{entry_flag}"
        )
    else:
        inner_cmd = (
            e2e_finder
            + compat_probe
            + 'python3 "$_E2E" '
            f"--pr-id {shlex.quote(case_id)} "
            f"--pr-repo {shlex.quote(exec_repo_dir)} "
            f"--case-script {shlex.quote(exec_script)} "
            f"--before-only"
            f"{entry_flag}"
        )
    remote_cmd = (
        f"CRT=$(command -v docker >/dev/null 2>&1 && echo docker || echo nerdctl); "
        f"$CRT exec {shlex.quote(container)} bash -lc {shlex.quote(inner_cmd)}"
        if container
        else inner_cmd
    )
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

    if summary.get("schema") != "rsi.execution/v1" or summary.get("pr_id") != case_id:
        raise ValueError("Remote Mock returned incompatible execution evidence")
    return summary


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
                encoding="utf-8",
                errors="replace",
                stderr=subprocess.DEVNULL,
                timeout=30,
            )
            if out.strip():
                return out
        except Exception:
            pass
    return fallback_diff


def _extract_git_tar_archive(archive_fh, dest_dir: Path) -> None:
    """Extract a `git archive` tar stream in pure Python (cross-platform; avoids Windows `tar` `\\\\.\\tape0` error)."""
    import tarfile

    dest_root = dest_dir.resolve()
    with tarfile.open(fileobj=archive_fh, mode="r:*") as tf:
        for member in tf.getmembers():
            rel_name = member.name.lstrip("/")
            if not rel_name or rel_name == "." or rel_name == "pax_global_header":
                continue
            target_path = (dest_root / rel_name).resolve()
            if os.path.commonpath([str(dest_root), str(target_path)]) != str(dest_root):
                raise ValueError(f"Archive entry escapes snapshot directory: {member.name}")
            if member.isdir():
                target_path.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target_path.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is not None:
                    with src, target_path.open("wb") as out_fh:
                        shutil.copyfileobj(src, out_fh)
                if os.name != "nt" and (member.mode & 0o111):
                    try:
                        target_path.chmod(target_path.stat().st_mode | 0o111)
                    except OSError:
                        pass
            elif member.issym():
                link_target = (target_path.parent / member.linkname).resolve()
                if os.path.commonpath([str(dest_root), str(link_target)]) != str(dest_root):
                    continue
                target_path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    if target_path.exists() or target_path.is_symlink():
                        target_path.unlink()
                    os.symlink(member.linkname, target_path)
                except OSError:
                    if link_target.is_file():
                        shutil.copy2(link_target, target_path)


def _verification_snapshot(report, target_repo, out_dir, head_sha):
    """Bind every probe (including active probes) to the analyzed tree."""
    from rsi_analysis.inputs.repository import open_repository

    target = (report.get("snapshots") or {}).get("target")
    refs = [ref for ref in (head_sha, (report.get("comparison") or {}).get("target_commit"),
                            report.get("commit"), target) if ref]
    git_root = (target_repo / ".git").exists() or (
        (target_repo / "objects").is_dir() and (target_repo / "HEAD").is_file())
    if not refs:
        return target_repo, None
    if not all(isinstance(ref, str) and re.fullmatch(r"[0-9a-fA-F]{7,64}", ref) for ref in refs):
        raise ValueError("Verification requires a pinned commit hash")
    with open_repository(target_repo, max(refs, key=len) if git_root else None) as repo:
        if any(not repo.commit.startswith(ref.lower()) for ref in refs):
            raise ValueError("Analysis and verification commits differ")
        # Unique destination avoids stale data and concurrent replacement of a running probe.
        snapshot_parent = snapshot_path(out_dir)
        snapshot_parent.mkdir(parents=True, exist_ok=True)
        snap = Path(tempfile.mkdtemp(prefix="_pr_snapshot_", dir=snapshot_parent))
        try:
            with tempfile.TemporaryFile() as archive:
                subprocess.run(["git", "--no-replace-objects", "-C", repo.path, "archive", "--format=tar", repo.commit],
                               stdout=archive, stderr=subprocess.PIPE, timeout=120, check=True)
                archive.seek(0)
                _extract_git_tar_archive(archive, snap)
        except BaseException:
            shutil.rmtree(snap, ignore_errors=True)
            raise
        return snap, repo.commit


_FILE_TRACE_RE = re.compile(r'File \\?["\']([^"\'\\]+\.py)\\?["\']')
_DIRECT_PY_PATH_RE = re.compile(r'((?:vllm_ascend|vllm)/[A-Za-z0-9_./-]+\.py)')


def _extract_repo_paths_from_text(target_repo: Path, text: str) -> list[str]:
    """Extract repo-relative `.py` file paths appearing in a server crash log or traceback."""
    found: list[str] = []
    candidates = list(_FILE_TRACE_RE.findall(text or "")) + list(_DIRECT_PY_PATH_RE.findall(text or ""))
    for raw in candidates:
        norm = raw.replace("\\", "/")
        for marker in ("/repo/", "/vllm_ascend/", "vllm_ascend/"):
            if marker in norm:
                rel = norm.split("/repo/", 1)[1] if "/repo/" in norm else "vllm_ascend/" + norm.split("vllm_ascend/", 1)[1]
                if (target_repo / rel).is_file() and rel not in found:
                    found.append(rel)
                break
    return found


def _build_service_smoke_probe_script(scenario_text: str) -> str:
    """Generate a deterministic L1 service-level HTTP traffic & SIGTERM teardown probe for a launch command."""
    return (
        "from rsi_mock.http_traffic_harness import adapt_launch_command_for_mock, serve_and_drive_traffic\n\n"
        f"_SCENARIO = {scenario_text!r}\n\n"
        "def run_e2e(phase: str) -> dict:\n"
        "    adapted = adapt_launch_command_for_mock(_SCENARIO)\n"
        "    if not adapted.get('found'):\n"
        "        return {\n"
        "            'status': 'NOT_TRIGGERED',\n"
        "            'http_status': 200,\n"
        "            'detail': 'no vllm serve command in scenario',\n"
        "            'entry': 'http:/v1/completions',\n"
        "            'observed': adapted,\n"
        "            'expected': {'http_status': 200},\n"
        "        }\n"
        "    res = serve_and_drive_traffic(\n"
        "        adapted['argv'],\n"
        "        model_name=adapted['model_name'],\n"
        "        extra_env=adapted.get('env') or {},\n"
        "        enable_shutdown_audit=True,\n"
        "    )\n"
        "    sd = res.get('shutdown_audit') or {}\n"
        "    errs = res.get('error_signatures') or []\n"
        "    root_sig = res.get('root_error_signature') or (errs[-1] if errs else '')\n"
        "    if not res.get('http_server_ready'):\n"
        "        sig = root_sig or f\"exit_code={res.get('exit_code')}\"\n"
        "        return {\n"
        "            'status': 'CONFIRMED',\n"
        "            'http_status': res['http_status'],\n"
        "            'detail': f'vllm serve failed to start before /health=200: {sig}',\n"
        "            'entry': 'http:/v1/completions',\n"
        "            'observed': {'http_server_ready': False, 'root_error_signature': root_sig, 'traceback_files': res.get('traceback_files'), 'error_signatures': errs, 'log_tail': res.get('log_tail', '')[-1500:]},\n"
        "            'expected': {'http_server_ready': True, 'http_status': 200},\n"
        "        }\n"
        "    if res.get('http_status') != 200:\n"
        "        sig = root_sig or f\"statuses={res.get('http_statuses')}\"\n"
        "        return {\n"
        "            'status': 'CONFIRMED',\n"
        "            'http_status': res['http_status'],\n"
        "            'detail': f'vllm serve returned non-200 under live HTTP traffic: {sig}',\n"
        "            'entry': 'http:/v1/completions',\n"
        "            'observed': {'http_statuses': res.get('http_statuses'), 'root_error_signature': root_sig, 'traceback_files': res.get('traceback_files'), 'error_signatures': errs, 'log_tail': res.get('log_tail', '')[-1500:]},\n"
        "            'expected': {'http_status': 200},\n"
        "        }\n"
        "    if sd.get('missing_dma_backend_shutdown'):\n"
        "        return {\n"
        "            'status': 'CONFIRMED',\n"
        "            'http_status': res['http_status'],\n"
        "            'detail': 'Graceful SIGTERM ran NPUWorker.shutdown() without invoking NPUDmaCopyBackend.shutdown()',\n"
        "            'entry': 'http:/v1/completions',\n"
        "            'observed': {**sd, 'http_statuses': res.get('http_statuses'), 'event_counts': res.get('event_counts'), 'offload_connector_path': 'vllm_ascend/distributed/kv_transfer/kv_pool/kv_offload/simple/simple_cpu_offload_connector.py'},\n"
        "            'expected': {'npu_dma_backend_shutdown_calls': 1},\n"
        "        }\n"
        "    return {\n"
        "        'status': 'NOT_TRIGGERED',\n"
        "        'http_status': 200,\n"
        "        'detail': f\"vllm serve passed HTTP traffic ({len(res.get('http_statuses') or [])} requests 200 OK) and SIGTERM audit\",\n"
        "        'entry': 'http:/v1/completions',\n"
        "        'observed': {'http_statuses': res.get('http_statuses'), 'event_counts': res.get('event_counts'), 'shutdown_audit': sd},\n"
        "        'expected': {'http_status': 200},\n"
        "    }\n"
    )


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
    reasoning_effort: str | None = None,
    max_attempts: int = 3,
    active_mock_probe: bool = False,
    max_active_probes: int = 3,
    base_sha: str | None = None,
    head_sha: str | None = None,
    probe_lib_dir: Path | None = None,
    register_probes: bool = True,
    mock_runtime_pkgs: Path | None = None,
    mock_hardening_root: Path | None = None,
    vllm_src: Path | None = None,
    scenario: str | None = None,
    service_http_smoke: bool = True,
    escalate_service_http: bool | None = None,
    max_issues: int | None = None,
    max_verify_seconds: int | None = None,
) -> dict:
    """Verify actionable issues in `report_path` against `target_repo` and emit manifest + verified report."""
    verify_started = time.monotonic()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    issues = verification_issues(report)
    exec_repo, verified_commit = _verification_snapshot(report, target_repo, out_dir, head_sha)
    resolved_executor = resolve_executor(
        executor, exec_repo, remote_mock=remote_mock, mock_runtime_pkgs=mock_runtime_pkgs,
        mock_hardening_root=mock_hardening_root, vllm_src=vllm_src,
    )
    target_label = target_name or target_repo.name
    out_dir.mkdir(parents=True, exist_ok=True)
    cases_dir = out_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    remote_label = f"{target_label}-{exec_repo.name}" if verified_commit else target_label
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
                "schema": "rsi.verdicts/v1",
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
    verified_report["verification_commit"] = verified_commit
    for row in verified_report.get("issues") or []:
        for key in ("runtime_verdict", "verified_real_bug", "repro_case_id", "repro_note", "repro_gate_path"):
            row.pop(key, None)
    verified_by_id = {
        str(row.get("id") or "").strip(): row
        for row in (verified_report.get("issues") or [])
        if row.get("id")
    }
    today = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    fingerprint = _default_fingerprint({**report, "commit": verified_commit})
    effective_scenario = (scenario if scenario is not None else str(report.get("scenario") or "")).strip()
    is_mock_exec = resolved_executor in ("rsimock", "remote_rsimock")
    do_l1_escalate = (
        bool(escalate_service_http)
        if escalate_service_http is not None
        else (
            is_mock_exec
            and synthesizer is None
            and os.getenv("RSI_MOCK_HTTP_ESCALATE", "1") != "0"
        )
    )

    def _dispatch_mock_or_local(
        c_id: str,
        s_path: Path,
        p_path: Path | None,
        track_sym: str | None = None,
    ) -> dict:
        nonlocal remote_repo_synced
        if resolved_executor == "remote_rsimock":
            if not remote_mock:
                raise RuntimeError("remote_rsimock executor requires --remote-mock")
            if not remote_repo_synced:
                ssh_host, _ = parse_remote_mock(remote_mock)
                _sync_repo_to_remote(
                    ssh_host=ssh_host,
                    target_repo=exec_repo,
                    remote_host_repo_dir=f"{remote_workspace_host.rstrip('/')}/remote_repro/{remote_label}/repo",
                )
                remote_repo_synced = True
            return _execute_remote_rsimock(
                remote_mock=remote_mock,
                target_label=remote_label,
                case_id=c_id,
                case_script=s_path,
                fix_patch=p_path,
                remote_workspace_host=remote_workspace_host,
                remote_workspace_container=remote_workspace_container,
                target_entry=track_sym,
            )
        if resolved_executor == "rsimock":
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
            return run_experiment(
                pr_id=c_id,
                pr_repo=exec_repo,
                case_script=s_path,
                fix_patch=p_path,
                mock_runtime_pkgs=mock_runtime_pkgs or default_pkgs,
                mock_hardening_root=mock_hardening_root or default_hard,
                vllm_src=vllm_src or Path("/vllm-workspace/vllm"),
                target_entry=track_sym,
            )
        return run_experiment(
            executor="local",
            pr_id=c_id,
            pr_repo=exec_repo,
            case_script=s_path,
            fix_patch=p_path,
            target_entry=track_sym,
        )

    # Stage 0 (L1 Service-Level HTTP Smoke & Teardown Gate): when a `vllm serve` launch command
    # is supplied and mock runtime is active, boot the actual server once, drive HTTP traffic, and audit SIGTERM.
    service_smoke_summary: dict | None = None
    if (
        service_http_smoke
        and is_mock_exec
        and os.getenv("RSI_MOCK_HTTP_SERVE", "1") != "0"
        and "vllm" in effective_scenario
        and "serve" in effective_scenario
    ):
        smoke_id = "S1"
        smoke_case_id = f"{target_label}-s1-http-smoke"
        smoke_dir = cases_dir / smoke_case_id
        smoke_dir.mkdir(parents=True, exist_ok=True)
        smoke_plan = {
            "required_levels": ["L1"],
            "required_evidence": ["http_status"],
            "route": "mock-e2e",
            "level": "L1",
            "entry": "http:/v1/completions",
            "observe": "http;log;shutdown_audit",
            "control": "user_launch_command_http_smoke_and_sigterm_gate",
            "notes": "L1 service-level vllm serve HTTP traffic & SIGTERM teardown smoke gate",
            "execution_mode": "rsimock_http",
            "reason": "http_serving_or_router_lifecycle",
        }
        (smoke_dir / "plan.json").write_text(
            json.dumps(
                {"schema": "rsi.verification-plan/v1", "issue_id": smoke_id, "case_id": smoke_case_id, "executor": resolved_executor, **smoke_plan},
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        smoke_script = smoke_dir / "case_script.py"
        smoke_script.write_bytes(_build_service_smoke_probe_script(effective_scenario).encode("utf-8"))
        try:
            smoke_exec = _dispatch_mock_or_local(smoke_case_id, smoke_script, None, None)
            (smoke_dir / "execution.json").write_text(
                json.dumps(smoke_exec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            s_verdict, s_detail = _classify_verdict(smoke_exec, require_closed_loop=False, plan=smoke_plan)
            s_before = smoke_exec.get("before_fix") or {}
            service_smoke_summary = {
                "case_id": smoke_case_id,
                "level": "L1",
                "verdict": s_verdict,
                "http_status": s_before.get("http_status"),
                "detail": s_before.get("detail") or s_detail,
                "evidence_path": str(smoke_dir / "execution.json"),
            }
            if s_verdict == "CONFIRMED":
                obs_blob = json.dumps(s_before.get("observed") or {}, ensure_ascii=False)
                smoke_files = _extract_repo_paths_from_text(exec_repo, obs_blob)
                if not smoke_files:
                    smoke_files = [str(p) for p in (report.get("inspected_paths") or []) if str(p).endswith(".py")][:2]
                s_note = _sanitize_tsv(s_detail, max_len=180)
                manifest_rows.append({
                    "case_id": smoke_case_id,
                    "target": target_label,
                    "finding": smoke_id,
                    "level": "L1",
                    "entry": "http:/v1/completions",
                    "trigger_conditions": "user_launch_command_http_smoke",
                    "expected_symptom": _sanitize_tsv(str(s_before.get("detail") or "L1 service failure"), max_len=140),
                    "control": smoke_plan["control"],
                    "observe": smoke_plan["observe"],
                    "verdict": "CONFIRMED",
                    "fingerprint": fingerprint,
                    "rerun": f"python3 {HERE / 'auto_repro.py'} --report {report_path} --target-repo {target_repo} --out-dir {out_dir}",
                    "last_run": today,
                    "notes": s_note,
                })
                results.append({
                    "issue_id": smoke_id,
                    "case_id": smoke_case_id,
                    "route": "mock-e2e",
                    "level": "L1",
                    "execution_mode": "rsimock_http",
                    "probe_source": "service_http_smoke",
                    "level_reason": smoke_plan["reason"],
                    "plan_path": str(smoke_dir / "plan.json"),
                    "verdict": "CONFIRMED",
                    "note": s_note,
                    "before_fix": s_before,
                    "after_fix": None,
                    "gate_path": None,
                    "evidence_path": str(smoke_dir / "execution.json"),
                })
                verified_report = inject_confirmed_probes_into_report(
                    verified_report,
                    [
                        {
                            "issue_id": smoke_id,
                            "category": "l1_service_http_smoke",
                            "files": smoke_files,
                            "status": "CONFIRMED",
                            "detail": str(s_before.get("detail") or s_detail),
                            "entry": smoke_files[0] if smoke_files else "http:/v1/completions",
                            "phase": "ingress",
                        }
                    ],
                )
                verified_by_id = {
                    str(row.get("id") or "").strip(): row
                    for row in (verified_report.get("issues") or [])
                    if row.get("id")
                }
        except Exception as exc:  # noqa: BLE001
            service_smoke_summary = {
                "case_id": smoke_case_id,
                "level": "L1",
                "verdict": "ERROR",
                "detail": str(exc)[-500:],
            }

    eff_max_issues = (
        int(max_issues)
        if max_issues is not None
        else int(os.getenv("RSI_AUTO_REPRO_MAX_ISSUES", "8") or "8")
    )
    eff_max_seconds = (
        int(max_verify_seconds)
        if max_verify_seconds is not None
        else int(os.getenv("RSI_AUTO_REPRO_MAX_SECONDS", "600") or "600")
    )
    pr_changed_paths = set(
        str(p).strip()
        for p in ((report.get("pr_metadata") or {}).get("changed_paths") or [])
        if str(p).strip()
    )
    eligible_issues: list[tuple[int, dict]] = []
    for orig_idx, issue in enumerate(issues, start=1):
        status = str(issue.get("status") or "").strip().lower()
        if status not in ("supported", "open", "runtime_unverified", "blocked"):
            continue
        if status == "blocked" and (issue.get("blocker") or {}).get("kind") not in (
            "runtime_evidence",
            "missing_configuration",
            "missing_source",
        ):
            continue
        eligible_issues.append((orig_idx, issue))

    def _issue_priority(pair: tuple[int, dict]) -> tuple[int, int, int, int]:
        orig_idx, iss = pair
        attr = str(iss.get("attribution") or "").strip()
        st = str(iss.get("status") or "").strip().lower()
        blk_kind = str((iss.get("blocker") or {}).get("kind") or "").strip()
        ev_paths = {
            str(ref.get("path") or "").strip()
            for ref in (iss.get("evidence") or [])
            if isinstance(ref, dict) and ref.get("path")
        }
        return (
            0 if attr in ("introduced_by_pr", "amplified_by_pr") else 1,
            0 if (st == "supported" or (st == "blocked" and blk_kind == "runtime_evidence")) else 1,
            0 if (pr_changed_paths and bool(ev_paths & pr_changed_paths)) else 1,
            orig_idx,
        )

    eligible_issues.sort(key=_issue_priority)
    if eff_max_issues > 0 and len(eligible_issues) > eff_max_issues:
        eligible_issues = eligible_issues[:eff_max_issues]

    for idx, issue in eligible_issues:
        if eff_max_seconds > 0 and results and (time.monotonic() - verify_started) >= eff_max_seconds:
            break
        status = str(issue.get("status") or "").strip().lower()

        issue_id = str(issue.get("id") or f"I{idx}").strip()
        http_serve_available = bool(os.getenv("RSI_MOCK_SERVE_URL")) or (
            is_mock_exec and os.getenv("RSI_MOCK_HTTP_SERVE", "1") != "0"
        )
        level_plan = select_verification_level(
            issue, triage_issue(issue), resolved_executor, http_serve_available=http_serve_available
        )
        case_id = f"{target_label}-{issue_id.lower()}"
        case_dir = cases_dir / case_id
        case_dir.mkdir(parents=True, exist_ok=True)

        (case_dir / "plan.json").write_text(json.dumps({
            "schema": "rsi.verification-plan/v1", "issue_id": issue_id, "case_id": case_id,
            "executor": resolved_executor, **level_plan,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if level_plan["execution_mode"] in ("skip_hardware", "unavailable"):
            hardware = level_plan["execution_mode"] == "skip_hardware"
            verdict = "UNREACHABLE" if hardware else "INCONCLUSIVE"
            note = level_plan["notes"] if hardware else level_plan["reason"]
            entry_point = level_plan["entry"]
            gate_path = None
            before_res = None
            after_res = None
            probe_source = "skipped_hardware" if hardware else "unavailable"
        else:
            from rsi_orchestrator.verification.probe_introspect import (
                introspect_issue_targets,
                parse_trackable_entry,
            )
            from rsi_orchestrator.verification.probe_library import match_probe, register_probe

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
            entry_point = level_plan["entry"]
            if parse_trackable_entry(entry_point) is None and introspection.get("primary_entry"):
                entry_point = str(introspection["primary_entry"])
            script_path = case_dir / "case_script.py"
            patch_path = case_dir / "fix.patch"
            probe_source = "synthesized"

            def _run_probe_once(use_patch: bool, target_entry_arg: str | None = None) -> dict:
                is_http_mode = level_plan.get("execution_mode") == "rsimock_http"
                track_entry = (
                    None
                    if is_http_mode
                    else (target_entry_arg if parse_trackable_entry(target_entry_arg) else None)
                )
                return _dispatch_mock_or_local(
                    case_id,
                    script_path,
                    patch_path if use_patch else None,
                    track_entry,
                )

            # Tier 1: Probe-Library-First — reuse a verified probe before asking LLM to synthesize
            matched_probe = match_probe(issue, probe_lib_dir=probe_lib_dir)
            if matched_probe is not None:
                try:
                    script_path.write_bytes(str(matched_probe["script_text"]).replace("\r\n", "\n").encode("utf-8"))
                    if matched_probe.get("entry"):
                        entry_point = str(matched_probe["entry"])
                    lib_res = _run_probe_once(use_patch=False, target_entry_arg=entry_point)
                    lib_before = lib_res.get("before_fix") or {}
                    lib_st = str(lib_before.get("status") or "").upper()
                    lib_missed_target = (
                        lib_st in ("CONFIRMED", "NOT_TRIGGERED")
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
                    synth_fn = _build_synthesizer(provider, model_name, reasoning_effort=reasoning_effort)
                attempt_snippets = list(snippets)
                last_script_text = ""
                total_attempts = max(1, max_attempts)
                for attempt in range(1, total_attempts + 1):
                    try:
                        artifact = synth_fn(issue_for_synth, attempt_snippets, last_err)
                        last_script_text = str(artifact["case_script"])
                        script_path.write_bytes(last_script_text.replace("\r\n", "\n").encode("utf-8"))
                        raw_patch, patch_build_err = _materialize_fix_patch(exec_repo, artifact)
                        if patch_build_err:
                            raise RuntimeError(f"Invalid fix_edits: {patch_build_err}")
                        has_patch = bool(raw_patch.strip())
                        if has_patch:
                            patch_path.write_bytes((raw_patch.replace("\r\n", "\n").rstrip() + "\n").encode("utf-8"))
                        elif patch_path.exists():
                            patch_path.unlink()
                        if artifact.get("entry"):
                            entry_point = str(artifact["entry"])

                        exec_res = _run_probe_once(use_patch=has_patch, target_entry_arg=entry_point)
                        before_obj = exec_res.get("before_fix") or {}
                        before_st = str(before_obj.get("status") or "").upper()
                        before_detail = str(before_obj.get("detail") or "")
                        missed_target = (
                            before_st in ("CONFIRMED", "NOT_TRIGGERED")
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
                note = _compact_probe_failure_note("probe_failed", last_err, max_len=180)
                gate_path = None
                before_res = None
                after_res = None
            else:
                # A repair attempt may have failed after a better experiment. Persist exactly what we judge.
                (case_dir / "execution.json").write_text(json.dumps(exec_res, ensure_ascii=False, indent=2) + "\n",
                                                         encoding="utf-8")
                verdict, detail_note = _classify_verdict(
                    exec_res, plan=level_plan, require_closed_loop=bool(
                        exec_res.get("patch_error") or exec_res.get("after_fix") is not None
                        or (issue.get("critic_review") or {}).get("verdict") == "DOWNGRADE_NEEDS_VERIFY"))
                note = _sanitize_tsv(detail_note, max_len=180)
                gate_path = exec_res.get("gate_path")
                before_res = exec_res.get("before_fix")
                after_res = exec_res.get("after_fix")
                # Tier 3: Auto-register newly synthesized probes that pass closed-loop verification
                # (skip writing to default global library during unit tests injecting a custom synthesizer)
                if (
                    probe_source == "synthesized"
                    and register_probes and (synthesizer is None or probe_lib_dir is not None)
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

        # Optional Stage-3 (L2 -> L1 Service-Level HTTP Traffic Escalation & Self-Healing Audit):
        # When an L2 component probe CONFIRMS a defect in a runtime serving/scheduling/offload path,
        # escalate once to a real `vllm serve` HTTP traffic probe to distinguish true service-level
        # crashes/leaks (`L1_HTTP_CONFIRMED`) from local quirks self-healed by the outer engine loop
        # (`MITIGATED_AT_SERVICE_LEVEL`).
        service_http_check: dict | None = None
        if (
            do_l1_escalate
            and verdict == "CONFIRMED"
            and (after_res is None or str((after_res or {}).get("status") or "").upper() == "NOT_TRIGGERED")
            and level_plan.get("level") == "L2"
            and level_plan.get("surface") != "config_budget"
            and str(issue.get("phase") or "").strip().lower()
            in ("ingress", "prefill", "decode", "kv_transfer", "cleanup", "cross_replica_sync", "async_step_handoff", "execution_mode_parity")
        ):
            if synth_fn is None:
                synth_fn = _build_synthesizer(provider, model_name, reasoning_effort=reasoning_effort)
            l1_case_id = f"{case_id}-l1-http"
            l1_dir = cases_dir / l1_case_id
            l1_dir.mkdir(parents=True, exist_ok=True)
            l1_plan = {
                **level_plan,
                "level": "L1",
                "required_levels": ["L1"],
                "required_evidence": ["http_status"],
                "entry": "http:/v1/completions",
                "execution_mode": "rsimock_http",
                "reason": "l2_confirmed_service_http_escalation",
            }
            l1_issue = {
                **issue,
                "_verification_plan": l1_plan,
                "_l1_service_escalation": {
                    "l2_confirmed_detail": str((before_res or {}).get("detail") or note)[:1000],
                    "l2_case_script": script_path.read_text(encoding="utf-8")[-4000:] if script_path.is_file() else "",
                    "instruction": (
                        "Verify whether this L2-confirmed defect actually manifests at the live `vllm serve` "
                        "HTTP `/v1/completions` service level (or graceful SIGTERM shutdown) using "
                        "`rsi_mock.http_traffic_harness.serve_and_drive_traffic`. Return `status='NOT_TRIGGERED'` "
                        "if the outer live `vllm serve` engine loop self-heals or prevents the symptom."
                    ),
                },
            }
            try:
                l1_art = synth_fn(l1_issue, _extract_issue_snippets(exec_repo, issue), None)
                l1_script = l1_dir / "case_script.py"
                l1_script.write_bytes(str(l1_art["case_script"]).replace("\r\n", "\n").encode("utf-8"))
                use_existing_patch = patch_path if (patch_path.is_file() and patch_path.stat().st_size > 0) else None
                l1_exec = _dispatch_mock_or_local(l1_case_id, l1_script, use_existing_patch, None)
                (l1_dir / "execution.json").write_text(
                    json.dumps(l1_exec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
                l1_b = l1_exec.get("before_fix") or {}
                l1_b_st = str(l1_b.get("status") or "").upper()
                if l1_b_st == "CONFIRMED" and l1_b.get("http_status") is not None:
                    service_http_check = {
                        "case_id": l1_case_id,
                        "service_level_verdict": "L1_HTTP_CONFIRMED",
                        "http_status": l1_b.get("http_status"),
                        "detail": l1_b.get("detail"),
                    }
                elif l1_b_st == "NOT_TRIGGERED" and l1_b.get("http_status") is not None:
                    service_http_check = {
                        "case_id": l1_case_id,
                        "service_level_verdict": "MITIGATED_AT_SERVICE_LEVEL",
                        "http_status": l1_b.get("http_status"),
                        "detail": l1_b.get("detail"),
                    }
            except Exception as exc:  # noqa: BLE001
                service_http_check = {
                    "case_id": l1_case_id,
                    "service_level_verdict": "L1_HTTP_INCONCLUSIVE",
                    "detail": str(exc)[-400:],
                }

        # Annotate copy of report so benchmark_suite.py can distinguish EXTRA_REAL_BUG vs FALSE_POSITIVE
        v_issue = verified_by_id.get(issue_id)
        if v_issue is not None:
            v_issue.pop("verified_real_bug", None)
            v_issue.pop("service_level_verdict", None)
            v_issue.pop("service_mitigated", None)
            v_issue["runtime_verdict"] = verdict
            v_issue["runtime_note"] = note
            if service_http_check is not None:
                sv = service_http_check.get("service_level_verdict")
                v_issue["service_level_verdict"] = sv
                if sv == "MITIGATED_AT_SERVICE_LEVEL":
                    v_issue["service_mitigated"] = True
                    v_issue["runtime_note"] = _sanitize_tsv(
                        f"{note} [L1 HTTP service check: mitigated/self-healed under live vllm serve traffic]",
                        max_len=240,
                    )
            if verdict == "CONFIRMED" and (after_res or {}).get("status") == "NOT_TRIGGERED":
                v_issue["verified_real_bug"] = True
            if verdict == "CONFIRMED":
                is_pr_report = bool(verified_report.get("pr_metadata") or "pr_verdict" in verified_report)
                is_mitigated = bool(v_issue.get("service_mitigated"))
                was_blocked_rt = (
                    str(v_issue.get("status") or "").lower() == "blocked"
                    and (v_issue.get("blocker") or {}).get("kind") == "runtime_evidence"
                )
                has_after_pass = (after_res or {}).get("status") == "NOT_TRIGGERED"
                if is_pr_report and (has_after_pass or was_blocked_rt):
                    attr = v_issue.get("attribution")
                    if attr in ("introduced_by_pr", "amplified_by_pr"):
                        if str(v_issue.get("status") or "").lower() != "supported":
                            v_issue["status"] = "supported"
                        verdict_obj = verified_report.get("pr_verdict")
                        if not isinstance(verdict_obj, dict):
                            verdict_obj = {}
                            verified_report["pr_verdict"] = verdict_obj
                        blocking = list(verdict_obj.get("blocking_issue_ids") or [])
                        if is_mitigated:
                            if issue_id in blocking:
                                blocking.remove(issue_id)
                            verdict_obj["blocking_issue_ids"] = blocking
                            if not blocking:
                                verdict_obj["decision"] = "APPROVE"
                        else:
                            verdict_obj["decision"] = "REQUEST_CHANGES"
                            if issue_id not in blocking:
                                blocking.append(issue_id)
                            verdict_obj["blocking_issue_ids"] = blocking
                    elif attr == "pre_existing":
                        if str(v_issue.get("status") or "").lower() != "supported":
                            v_issue["status"] = "supported"
                    else:
                        v_issue["attribution_error"] = "missing_pr_attribution"
                else:
                    if str(v_issue.get("status") or "").lower() != "supported":
                        v_issue["status"] = "supported"

            v_issue["effective_status"] = effective_issue_status(v_issue)

        manifest_rows.append({
            "case_id": case_id,
            "target": target_label,
            "finding": issue_id,
            "level": level_plan["level"],
            "entry": _sanitize_tsv(manifest_entry(level_plan["level"], entry_point, level_plan["entry"]), max_len=120),
            "trigger_conditions": _sanitize_tsv(issue.get("configuration") or "default", max_len=140),
            "expected_symptom": _sanitize_tsv(issue.get("decision") or issue.get("question") or "defect", max_len=140),
            "control": level_plan["control"],
            "observe": level_plan["observe"],
            "verdict": verdict,
            "fingerprint": fingerprint,
            "rerun": f"python3 {HERE / 'auto_repro.py'} --report {report_path} --target-repo {target_repo} --out-dir {out_dir}",
            "last_run": today,
            "notes": note,
        })
        results.append({
            "issue_id": issue_id,
            "case_id": case_id,
            "route": level_plan["route"],
            "level": level_plan["level"],
            "execution_mode": level_plan["execution_mode"],
            "probe_source": probe_source,
            "level_reason": level_plan["reason"],
            "plan_path": str(case_dir / "plan.json"),
            "verdict": verdict,
            "note": note,
            "before_fix": before_res,
            "after_fix": after_res,
            "gate_path": gate_path,
            "evidence_path": str(case_dir / "execution.json") if before_res is not None else None,
            **({"service_http_check": service_http_check} if service_http_check is not None else {}),
        })

    # Mock-First active probing: when enabled and passive triage yielded 0 CONFIRMED issues
    # (e.g. static review gave APPROVE with issues=0), actively probe high-risk changed files.
    active_probe_results: list[dict] = []
    if active_mock_probe and not any(r["verdict"] == "CONFIRMED" for r in results):
        comp = report.get("comparison") or {}
        eff_base = base_sha or comp.get("baseline_commit") or comp.get("merge_base")
        eff_head = verified_commit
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
                synth_fn = _build_synthesizer(provider, model_name, reasoning_effort=reasoning_effort)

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

            active_level = active_plan(cat, resolved_executor)
            (case_dir / "plan.json").write_text(json.dumps({
                "schema": "rsi.verification-plan/v1", "issue_id": issue_id, "case_id": case_id,
                "executor": resolved_executor, **active_level,
            }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            probe_issue = {
                "id": issue_id,
                "phase": "prefill",
                "status": "open",
                "question": f"Mock-First active probe ({cat}) on {', '.join(p_target.get('files') or [])}",
                "observation": build_active_probe_prompt(plan, p_target),
                "probe_category": cat,
                "_verification_plan": active_level,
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
                            remote_host_repo_dir=f"{remote_workspace_host.rstrip('/')}/remote_repro/{remote_label}/repo",
                        )
                        remote_repo_synced = True
                    return _execute_remote_rsimock(
                        remote_mock=remote_mock,
                        target_label=remote_label,
                        case_id=case_id,
                        case_script=script_path,
                        fix_patch=patch_path if use_patch else None,
                        remote_workspace_host=remote_workspace_host,
                        remote_workspace_container=remote_workspace_container,
                    )
                if resolved_executor == "rsimock":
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
                    return run_experiment(
                        pr_id=case_id,
                        pr_repo=exec_repo,
                        case_script=script_path,
                        fix_patch=patch_path if use_patch else None,
                        mock_runtime_pkgs=mock_runtime_pkgs or default_pkgs,
                        mock_hardening_root=mock_hardening_root or default_hard,
                        vllm_src=vllm_src or Path("/vllm-workspace/vllm"),
                    )
                return run_experiment(
                    executor="local", pr_id=case_id, pr_repo=exec_repo,
                    case_script=script_path,
                    fix_patch=patch_path if use_patch else None,
                )

            for attempt in range(1, max(1, max_attempts) + 1):
                try:
                    artifact = synth_fn(probe_issue, snippets, last_err)
                    script_path.write_bytes(str(artifact["case_script"]).replace("\r\n", "\n").encode("utf-8"))
                    raw_patch, s1_patch_err = _materialize_fix_patch(exec_repo, artifact)
                    has_patch = bool(raw_patch.strip())
                    if has_patch:
                        patch_path.write_bytes((raw_patch.replace("\r\n", "\n").rstrip() + "\n").encode("utf-8"))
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
                                script_path.write_bytes(s2_script.replace("\r\n", "\n").encode("utf-8"))
                            else:
                                script_path.write_bytes(stage1_script.replace("\r\n", "\n").encode("utf-8"))
                            patch_path.write_bytes((stage2_patch.replace("\r\n", "\n").rstrip() + "\n").encode("utf-8"))
                            try:
                                s2_res = _exec_active_probe(True)
                            except Exception as s2_exc:  # noqa: BLE001
                                script_path.write_bytes(stage1_script.replace("\r\n", "\n").encode("utf-8"))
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
                note = _compact_probe_failure_note("active_probe_failed", last_err, max_len=180)
                gate_path = None
                before_res = None
                after_res = None
            else:
                # A repair attempt may have failed after a better experiment. Persist exactly what we judge.
                (case_dir / "execution.json").write_text(json.dumps(exec_res, ensure_ascii=False, indent=2) + "\n",
                                                         encoding="utf-8")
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
                "level": active_level["level"],
                "entry": _sanitize_tsv(manifest_entry(probe_issue["_verification_plan"]["level"], entry_point), max_len=120),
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
                "level": active_level["level"],
                "execution_mode": "active_mock_probe",
                "level_reason": active_level["reason"],
                "plan_path": str(case_dir / "plan.json"),
                "verdict": verdict,
                "note": note,
                "before_fix": before_res,
                "after_fix": after_res,
                "gate_path": gate_path,
                "evidence_path": str(case_dir / "execution.json") if before_res is not None else None,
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
        "schema": "rsi.verdicts/v1",
        "verification_commit": verified_commit,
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
        **({"service_smoke": service_smoke_summary} if service_smoke_summary is not None else {}),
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
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high", "xhigh", "max", "ultra"), default=None)
    parser.add_argument("--max-attempts", type=int, default=3, help="Max probe synthesis/repair attempts per issue")
    parser.add_argument("--active-mock-probe", action="store_true", help="Run Mock-First active probing on high-risk PR diffs even when static review emitted APPROVE")
    parser.add_argument("--max-active-probes", type=int, default=3, help="Max active probe categories to execute per PR")
    parser.add_argument("--base-sha", help="Optional git base SHA for active probe diff extraction")
    parser.add_argument("--head-sha", help="Optional git head SHA for active probe diff extraction")
    parser.add_argument("--probe-lib-dir", type=Path, help="Use an isolated probe registry")
    parser.add_argument("--mock-runtime-pkgs", type=Path)
    parser.add_argument("--mock-hardening-root", type=Path)
    parser.add_argument("--vllm-src", type=Path)
    parser.add_argument("--scenario", help="Optional deployment/launch command text (e.g. `vllm serve ...`) for L1 service smoke verification")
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
        reasoning_effort=args.reasoning_effort,
        max_attempts=args.max_attempts,
        active_mock_probe=args.active_mock_probe,
        max_active_probes=args.max_active_probes,
        base_sha=args.base_sha,
        head_sha=args.head_sha,
        probe_lib_dir=args.probe_lib_dir,
        mock_runtime_pkgs=args.mock_runtime_pkgs,
        mock_hardening_root=args.mock_hardening_root,
        vllm_src=args.vllm_src,
        scenario=args.scenario,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
