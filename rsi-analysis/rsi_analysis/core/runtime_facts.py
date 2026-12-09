"""Deterministic, zero-LLM-cost runtime log forensics extractor (symmetric with static_facts.py).

Extracts 4 general, high-signal runtime fact families from arbitrarily large crash/hang logs:
1. `warning_bursts`: Periodic/repeated warning burst grouping (distinguishing startup bursts from
   sustained runtime warnings).
2. `stall_origins`: Back-calculated stall/hang start timestamps from elapsed-duration messages
   (e.g., "for 60 seconds", "in 60s", "waited 213s").
3. `rank_path_divergence`: Per-rank/per-worker error codes & Python/C++ stack frame-set divergence
   (surfacing minority vs majority execution path splits such as `execute_dummy_batch` vs `execute_model`).
4. `timeout_alignments`: Observed hang/failure durations aligned against configured/known timeouts
   (e.g., `HCCL_EXEC_TIMEOUT`, `NCCL_TIMEOUT`, or explicit timeout flags in `--scenario`).
"""

from __future__ import annotations

import ast
import datetime as dt
import re
from collections import Counter, defaultdict
from typing import Any

# Common log timestamp formats:
#   2026-12-07 07:38:53,123  |  2026-12-07T07:38:53.123Z  |  12-07 07:38:53  |  07:38:53
_TS_FULL_RE = re.compile(
    r"(?:(\d{4}-\d{2}-\d{2})[T\s])?(\d{2}:\d{2}:\d{2})(?:[.,](\d{1,6}))?"
)
_WARN_LINE_RE = re.compile(r"\b(?:WARNING|WARN)\b", re.I)
_ELAPSED_SEC_RE = re.compile(
    r"(?:(?:in|for|after|waited|elapsed|stalled(?:\s+for)?|blocked(?:\s+for)?|timeout(?:\s+after)?)\s+"
    r"(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)\b|"
    r"(\d+(?:\.\d+)?)\s*(?:s|sec|seconds)\s+(?:elapsed|timeout|without\s+progress))",
    re.I,
)
_RANK_TAG_RE = re.compile(
    r"(?:\b(?:DP|TP|EP|PP)?_?(?:Rank|rank|Worker|worker|pid|PID)[=:\s_-]*(\d+)\b|"
    r"\((?:EngineCore|Scheduler|Worker)_(?:DP|TP|EP|PP)?(\d+)[^)]*\)|"
    r"\[(?:Rank|rank|Worker|worker|TP|DP|EP|PP)\s*[=:]?\s*(\d+)(?:\s+(?:TP|DP|EP|PP)\s*\d+)?\])"
)
_PY_FRAME_RE = re.compile(
    r'File\s+"([^"]+)",\s+line\s+(\d+),\s+in\s+([A-Za-z0-9_<>.]+)'
)
_ERR_CODE_RE = re.compile(
    r"(?:errCode[=:\s]*(\d{5,6})|\b(507\d{3}|107\d{3}|207\d{3}|E\d{4,6})\b|"
    r"\b([A-Za-z]+Error|TimeoutError|RuntimeError|AssertionError)\b)"
)
_ENV_TIMEOUT_RE = re.compile(
    r"(?:\b([A-Z][A-Z0-9_]*TIMEOUT[A-Z0-9_]*)\s*[=:]\s*(\d+(?:\.\d+)?)|"
    r"--(watchdog-timeout|dist-timeout|rpc-timeout|timeout)\s+[=:]?\s*(\d+(?:\.\d+)?))",
    re.I,
)


def _parse_ts_seconds(line: str) -> tuple[str | None, float | None]:
    """Extract HH:MM:SS display string and seconds-since-midnight from a log line."""
    m = _TS_FULL_RE.search(line)
    if not m:
        return None, None
    hms = m.group(2)
    h, mi, s = (int(p) for p in hms.split(":"))
    if h > 23 or mi > 59 or s > 59:
        return None, None
    frac = float(f"0.{m.group(3)}") if m.group(3) else 0.0
    total = h * 3600 + mi * 60 + s + frac
    return hms, total


def _fmt_hms(seconds: float) -> str:
    sec = int(round(seconds)) % 86400
    h = sec // 3600
    m = (sec % 3600) // 60
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def _normalize_warning_sig(line: str) -> str:
    s = _TS_FULL_RE.sub("", line)
    s = re.sub(r"0x[0-9a-fA-F]+", "<HEX>", s)
    s = re.sub(r"\b\d+(?:\.\d+)?\b", "<N>", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s[:120]


def _extract_warning_bursts(lines: list[str], *, gap_seconds: float = 30.0) -> list[dict[str, Any]]:
    """Group repeated/periodic warnings into contiguous temporal bursts."""
    by_sig: dict[str, list[tuple[float, str]]] = defaultdict(list)
    first_ts: float | None = None
    for ln in lines:
        _, ts = _parse_ts_seconds(ln)
        if ts is not None and first_ts is None:
            first_ts = ts
        if not _WARN_LINE_RE.search(ln):
            continue
        if ts is None:
            continue
        sig = _normalize_warning_sig(ln)
        if sig:
            by_sig[sig].append((ts, ln.strip()[:180]))

    bursts: list[dict[str, Any]] = []
    for sig, events in by_sig.items():
        if len(events) < 2:
            continue
        events.sort(key=lambda x: x[0])
        groups: list[list[tuple[float, str]]] = [[events[0]]]
        for ev in events[1:]:
            if abs(ev[0] - groups[-1][-1][0]) <= gap_seconds:
                groups[-1].append(ev)
            else:
                groups.append([ev])
        burst_summaries = []
        for grp in groups[:6]:
            t0, t1 = grp[0][0], grp[-1][0]
            phase_hint = (
                "startup_burst"
                if first_ts is not None and (t0 - first_ts) <= 120.0 and (t1 - t0) <= 60.0
                else "runtime_sustained"
            )
            burst_summaries.append({
                "start": _fmt_hms(t0),
                "end": _fmt_hms(t1),
                "count": len(grp),
                "duration_s": round(max(0.0, t1 - t0), 1),
                "phase_hint": phase_hint,
            })
        bursts.append({
            "signature": sig,
            "total_count": len(events),
            "burst_count": len(groups),
            "bursts": burst_summaries,
        })
    bursts.sort(key=lambda b: (-b["total_count"], b["signature"]))
    return bursts[:8]


def _extract_stall_origins(lines: list[str]) -> list[dict[str, Any]]:
    """Back-calculate stall/hang origin timestamps from elapsed-duration log lines."""
    origins: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for idx, ln in enumerate(lines, start=1):
        m_dur = _ELAPSED_SEC_RE.search(ln)
        if not m_dur:
            continue
        dur_str = m_dur.group(1) or m_dur.group(2)
        if not dur_str:
            continue
        dur = float(dur_str)
        if dur < 5.0:
            continue
        hms, ts = _parse_ts_seconds(ln)
        inferred = _fmt_hms(ts - dur) if ts is not None else None
        key = (inferred or hms or "", int(round(dur)))
        if key in seen:
            continue
        seen.add(key)
        origins.append({
            "line": idx,
            "observed_at": hms,
            "elapsed_s": dur,
            "inferred_start": inferred,
            "excerpt": ln.strip()[:200],
        })
        if len(origins) >= 12:
            break
    return origins


def _extract_rank_path_divergence(lines: list[str]) -> dict[str, Any]:
    """Group stack frames and error codes per rank/worker and compute frame-set divergence."""
    rank_frames: dict[str, list[str]] = defaultdict(list)
    rank_errors: dict[str, list[str]] = defaultdict(list)
    cur_rank: str | None = None

    for ln in lines:
        rm = _RANK_TAG_RE.search(ln)
        if rm:
            rid = rm.group(1) or rm.group(2) or rm.group(3)
            if rid is not None:
                cur_rank = f"rank_{rid}"
        fm = _PY_FRAME_RE.search(ln)
        if fm and cur_rank is not None:
            path_tail = fm.group(1).replace("\\", "/").split("/")[-1]
            fn = fm.group(3)
            frame_sig = f"{path_tail}:{fn}"
            if frame_sig not in rank_frames[cur_rank]:
                rank_frames[cur_rank].append(frame_sig)
        em = _ERR_CODE_RE.search(ln)
        if em and cur_rank is not None:
            code = em.group(1) or em.group(2) or em.group(3)
            if code and code not in rank_errors[cur_rank]:
                rank_errors[cur_rank].append(code)

    if not rank_frames and not rank_errors:
        return {}

    # Cluster ranks by their (error_codes, frame_set) signature to surface minority vs majority splits
    sig_groups: dict[tuple[tuple[str, ...], tuple[str, ...]], list[str]] = defaultdict(list)
    all_ranks = sorted(set(rank_frames) | set(rank_errors))
    for r in all_ranks:
        key = (tuple(sorted(rank_errors.get(r, ()))), tuple(sorted(rank_frames.get(r, ()))))
        sig_groups[key].append(r)

    clusters = []
    for (errs, frames), members in sorted(sig_groups.items(), key=lambda item: -len(item[1])):
        clusters.append({
            "count": len(members),
            "ranks": members[:16],
            "error_codes": list(errs)[:8],
            "frames": list(frames)[:16],
        })

    # Compute symmetric frame differences between top-2 divergent clusters if >=2 clusters exist
    frame_diff: dict[str, list[str]] = {}
    if len(clusters) >= 2:
        f0 = set(clusters[0]["frames"])
        f1 = set(clusters[1]["frames"])
        only_maj = sorted(f0 - f1)[:12]
        only_min = sorted(f1 - f0)[:12]
        if only_maj or only_min:
            frame_diff = {
                "majority_only_frames": only_maj,
                "minority_only_frames": only_min,
            }

    return {
        "total_ranks_observed": len(all_ranks),
        "cluster_count": len(clusters),
        "divergent": len(clusters) >= 2,
        "clusters": clusters[:6],
        **({"frame_diff": frame_diff} if frame_diff else {}),
    }


def _extract_timeout_alignments(
    lines: list[str],
    stall_origins: list[dict[str, Any]],
    *,
    scenario: str | None = None,
) -> list[dict[str, Any]]:
    """Align observed hang/error durations against configured or known timeout thresholds."""
    known_timeouts: dict[str, float] = {}
    for blob in (scenario or "", "\n".join(lines[:400])):
        for m in _ENV_TIMEOUT_RE.finditer(blob):
            name = (m.group(1) or m.group(3) or "").upper()
            val_s = m.group(2) or m.group(4)
            if name and val_s:
                known_timeouts[name] = float(val_s)

    # Also detect explicit elapsed durations from stall_origins and total span from stall start to crash
    observed_durations: list[tuple[float, str]] = []
    for st in stall_origins:
        observed_durations.append((float(st["elapsed_s"]), f"line {st['line']} ({st.get('observed_at') or '?'})"))

    # Compute span between earliest inferred stall start and latest error line timestamp
    inferred_starts = []
    for st in stall_origins:
        if st.get("inferred_start"):
            _, ts = _parse_ts_seconds(st["inferred_start"])
            if ts is not None:
                inferred_starts.append((ts, st["inferred_start"]))
    err_times = []
    for ln in lines:
        if _ERR_CODE_RE.search(ln):
            hms, ts = _parse_ts_seconds(ln)
            if ts is not None:
                err_times.append((ts, hms))
    if inferred_starts and err_times:
        t_start, s_start = min(inferred_starts, key=lambda x: x[0])
        t_err, s_err = max(err_times, key=lambda x: x[0])
        span = round(t_err - t_start, 1)
        if span >= 10.0:
            observed_durations.append((span, f"stall_start({s_start})->error({s_err})"))

    alignments: list[dict[str, Any]] = []
    for obs_s, obs_src in observed_durations[:8]:
        for tname, tval in known_timeouts.items():
            delta = round(obs_s - tval, 1)
            if abs(delta) <= max(30.0, tval * 0.25):
                alignments.append({
                    "observed_s": obs_s,
                    "observed_source": obs_src,
                    "timeout_name": tname,
                    "timeout_s": tval,
                    "delta_s": delta,
                    "detail": f"Observed {obs_s}s ({obs_src}) aligns with {tname}={tval}s (delta={delta:+.1f}s)",
                })
    return alignments[:8]


_NON_DEFAULT_ARGS_RE = re.compile(
    r"(?:non-default\s+args\s*[:=]\s*(\{.*\})|(?:ServerArgs|Namespace)\s*(\(.*\)))",
    re.I,
)
_ENUM_REPR_RE = re.compile(r"<([A-Za-z_][A-Za-z0-9_.]*):[^>]*>")
_KEY_VAL_PAIR_RE = re.compile(
    r"(?:['\"]([A-Za-z_][A-Za-z0-9_.]*)['\"]\s*:\s*|\b([A-Za-z_][A-Za-z0-9_]*)\s*=\s*)"
    r"('[^']*'|\"[^\"]*\"|<[^>]+>|[+-]?\d+(?:\.\d+)?|\bTrue\b|\bFalse\b|\bNone\b|\[[^\]]*\])"
)

_INTERESTING_CONFIG_KEYS = (
    "model",
    "tensor_parallel_size",
    "tp_size",
    "data_parallel_size",
    "dp_size",
    "pipeline_parallel_size",
    "pp_size",
    "enable_expert_parallel",
    "enable_dp_attention",
    "async_scheduling",
    "enable_overlap_scheduler",
    "enforce_eager",
    "max_num_batched_tokens",
    "max_num_seqs",
    "max_model_len",
    "gpu_memory_utilization",
    "kv_role",
    "kv_connector",
    "cudagraph_mode",
    "cudagraph_capture_sizes",
    "max_cudagraph_capture_size",
    "num_speculative_tokens",
    "speculative_method",
    "recompute_scheduler_enable",
)


def _sanitize_py_literal(raw: str) -> str:
    """Replace non-literal enum reprs like `<CUDAGraphMode.FULL_DECODE_ONLY: (2, 0)>` with quoted names."""
    def _enum_sub(m: re.Match[str]) -> str:
        name = m.group(1).rsplit(".", 1)[-1]
        return repr(name)

    return _ENUM_REPR_RE.sub(_enum_sub, raw)


def _coerce_scalar(raw: str) -> Any:
    s = raw.strip()
    if s.startswith("<") and s.endswith(">"):
        m = _ENUM_REPR_RE.match(s)
        if m:
            return m.group(1).rsplit(".", 1)[-1]
        return s
    try:
        return ast.literal_eval(s)
    except Exception:
        if s.lower() == "true":
            return True
        if s.lower() == "false":
            return False
        if s.lower() == "none":
            return None
        try:
            return int(s)
        except ValueError:
            try:
                return float(s)
            except ValueError:
                return s.strip("'\"")


def _flatten_config(obj: Any, prefix: str = "", out: dict[str, Any] | None = None) -> dict[str, Any]:
    if out is None:
        out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict):
                _flatten_config(v, key, out)
            else:
                out[key] = v
    return out


def _parse_log_config_blob(blob: str) -> dict[str, Any]:
    """Parse a Python dict / constructor dump from startup logs into flat key-value pairs."""
    sanitized = _sanitize_py_literal(blob)
    if sanitized.startswith("{") and sanitized.endswith("}"):
        try:
            parsed = ast.literal_eval(sanitized)
            if isinstance(parsed, dict):
                return _flatten_config(parsed)
        except Exception:
            pass
    # Fallback regex extraction handles mixed dict + constructor calls like KVTransferConfig(kv_role='kv_consumer')
    extracted: dict[str, Any] = {}
    for m in _KEY_VAL_PAIR_RE.finditer(sanitized):
        key = m.group(1) or m.group(2)
        val_raw = m.group(3)
        if not key or val_raw is None:
            continue
        if key not in extracted:
            extracted[key] = _coerce_scalar(val_raw)
    return extracted


def _extract_deployment_config(lines: list[str]) -> dict[str, Any]:
    """Extract deployment configuration and general topology facts from startup args dumps in logs."""
    raw_cfg: dict[str, Any] = {}
    source_line: int | None = None
    for idx, ln in enumerate(lines[:600], start=1):
        m = _NON_DEFAULT_ARGS_RE.search(ln)
        if not m:
            continue
        blob = m.group(1) or m.group(2) or ""
        parsed = _parse_log_config_blob(blob)
        if parsed:
            if source_line is None:
                source_line = idx
            for k, v in parsed.items():
                raw_cfg.setdefault(k, v)

    if not raw_cfg:
        return {}

    selected: dict[str, Any] = {}
    for full_k, val in raw_cfg.items():
        leaf = full_k.rsplit(".", 1)[-1]
        if leaf in _INTERESTING_CONFIG_KEYS or full_k in _INTERESTING_CONFIG_KEYS:
            selected[full_k] = val
    if not selected:
        selected = dict(list(raw_cfg.items())[:20])

    # General topology derivations only (no incident-specific heuristics)
    def _int_opt(*keys: str) -> int | None:
        for k in keys:
            for fk, v in raw_cfg.items():
                if fk == k or fk.rsplit(".", 1)[-1] == k:
                    if isinstance(v, int) and not isinstance(v, bool) and v > 0:
                        return v
        return None

    def _bool_opt(*keys: str) -> bool | None:
        for k in keys:
            for fk, v in raw_cfg.items():
                if fk == k or fk.rsplit(".", 1)[-1] == k:
                    if isinstance(v, bool):
                        return v
        return None

    derived: dict[str, Any] = {}
    dp = _int_opt("data_parallel_size", "dp_size") or 1
    tp = _int_opt("tensor_parallel_size", "tp_size") or 1
    if dp > 1 or tp > 1:
        derived["dp_x_tp"] = dp * tp
    ep_enabled = _bool_opt("enable_expert_parallel")
    if ep_enabled:
        derived["ep_world_size"] = dp * tp
    has_capture_sizes = any(
        fk.rsplit(".", 1)[-1] in ("cudagraph_capture_sizes", "max_cudagraph_capture_size") and v
        for fk, v in raw_cfg.items()
    )
    has_cg_mode = any(fk.rsplit(".", 1)[-1] == "cudagraph_mode" for fk in raw_cfg)
    if has_cg_mode and not has_capture_sizes:
        derived["cudagraph_capture_sizes_unset"] = True

    out: dict[str, Any] = {
        "source_line": source_line,
        "config": selected,
    }
    if derived:
        out["derived"] = derived
    return out


def extract_runtime_facts(
    log_text: str,
    *,
    scenario: str | None = None,
    log_path: str | None = None,
) -> dict[str, Any]:
    """Extract deterministic runtime forensics facts from an arbitrarily large incident log."""
    if not log_text or not log_text.strip():
        return {}
    lines = log_text.splitlines()
    deploy_cfg = _extract_deployment_config(lines)
    warning_bursts = _extract_warning_bursts(lines)
    stall_origins = _extract_stall_origins(lines)
    rank_div = _extract_rank_path_divergence(lines)
    timeout_align = _extract_timeout_alignments(lines, stall_origins, scenario=scenario)

    facts: dict[str, Any] = {
        "log_summary": {
            "path": log_path,
            "total_lines": len(lines),
            "total_bytes": len(log_text.encode("utf-8", errors="replace")),
        }
    }
    if deploy_cfg:
        facts["deployment_config"] = deploy_cfg
    if warning_bursts:
        facts["warning_bursts"] = warning_bursts
    if stall_origins:
        facts["stall_origins"] = stall_origins
    if rank_div:
        facts["rank_path_divergence"] = rank_div
    if timeout_align:
        facts["timeout_alignments"] = timeout_align
    return facts


def format_runtime_facts_block(facts: dict[str, Any]) -> str:
    """Format extracted runtime_facts into a concise prompt block injected before reasoning."""
    if not facts:
        return ""
    parts = ["\n\n## Deterministic Runtime Log Forensics (`runtime_facts` — pre-extracted before reasoning)"]
    summary = facts.get("log_summary") or {}
    if summary:
        parts.append(
            f"- Log source: `{summary.get('path') or 'inline'}` "
            f"({summary.get('total_lines', 0)} lines, {summary.get('total_bytes', 0)} bytes)."
        )
    dep = facts.get("deployment_config") or {}
    if dep.get("config"):
        cfg_items = ", ".join(f"{k}={v!r}" for k, v in list(dep["config"].items())[:20])
        parts.append(f"- **Extracted Deployment Config** (line {dep.get('source_line') or '?'}): {cfg_items}")
        if dep.get("derived"):
            der_items = ", ".join(f"{k}={v!r}" for k, v in dep["derived"].items())
            parts.append(f"  - Derived topology: {der_items}")
    if facts.get("stall_origins"):
        st_lines = [
            f"  - observed={s.get('observed_at') or '?'} elapsed={s.get('elapsed_s')}s -> "
            f"inferred_start={s.get('inferred_start') or '?'} (line {s.get('line')})"
            for s in facts["stall_origins"][:5]
        ]
        parts.append("- **Inferred Stall/Hang Origins**:\n" + "\n".join(st_lines))
    rd = facts.get("rank_path_divergence") or {}
    if rd:
        parts.append(
            f"- **Per-Rank Path Divergence** (observed={rd.get('total_ranks_observed')}, "
            f"clusters={rd.get('cluster_count')}, divergent={rd.get('divergent')}):"
        )
        for idx, cl in enumerate(rd.get("clusters") or [], start=1):
            parts.append(
                f"  - Cluster {idx} ({cl['count']} rank(s): {cl['ranks'][:6]}): "
                f"errors={cl['error_codes'][:4]}, frames={cl['frames'][:8]}"
            )
        fdiff = rd.get("frame_diff") or {}
        if fdiff:
            parts.append(f"  - Majority-only frames: {fdiff.get('majority_only_frames', [])}")
            parts.append(f"  - Minority-only frames: {fdiff.get('minority_only_frames', [])}")
    if facts.get("timeout_alignments"):
        parts.append("- **Timeout Alignments**:")
        for ta in facts["timeout_alignments"][:4]:
            parts.append(f"  - {ta['detail']}")
    if facts.get("warning_bursts"):
        parts.append("- **Warning Bursts (startup vs runtime)**:")
        for wb in facts["warning_bursts"][:4]:
            b0 = wb["bursts"][0] if wb["bursts"] else {}
            parts.append(
                f"  - count={wb['total_count']} bursts={wb['burst_count']} "
                f"({b0.get('phase_hint', '?')} {b0.get('start', '?')}..{b0.get('end', '?')}): {wb['signature'][:90]}"
            )
    parts.append(
        "Anchor your root-cause attribution on these verified runtime facts (exact stall origin, "
        "divergent rank frame sets, and timeout alignment) before refuting any cross-rank hypothesis."
    )
    return "\n".join(parts) + "\n"
