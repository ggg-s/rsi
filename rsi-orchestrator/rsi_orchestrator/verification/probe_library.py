"""Self-accumulating reusable probe library ("probe-library-first" for auto_repro).

Symmetric with `learned_methods.json` on the static analysis side:
1. Before asking the LLM to synthesize a probe from scratch, `match_probe(issue)` searches
   the library for a verified probe matching the issue's target `entry` symbol / trigger cues.
2. When matched, `auto_repro` executes the proven probe directly (zero LLM synthesis cost,
   zero missing-fixture regressions, built-in causal control checks).
3. When no library probe matches and an LLM-synthesized probe passes closed-loop verification
   (`before_fix=CONFIRMED` and `after_fix=NOT_TRIGGERED`), `register_probe(...)` saves it as
   a reusable asset for future runs.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from rsi_orchestrator.paths_util import RESOURCES_DIR

DEFAULT_PROBE_LIB_DIR = RESOURCES_DIR / "probes"


def _registry_path(probe_lib_dir: Path | None = None) -> Path:
    base = Path(probe_lib_dir) if probe_lib_dir is not None else DEFAULT_PROBE_LIB_DIR
    return base / "probe_registry.json"


def _load_registry(probe_lib_dir: Path | None = None) -> list[dict[str, Any]]:
    reg_p = _registry_path(probe_lib_dir)
    if not reg_p.is_file():
        return []
    try:
        data = json.loads(reg_p.read_text(encoding="utf-8"))
        return data.get("probes", []) if isinstance(data, dict) else []
    except (OSError, ValueError):
        return []


def _issue_search_blob(issue: dict[str, Any]) -> str:
    parts: list[str] = []
    for k in ("question", "observation", "decision", "resource", "configuration", "explains_symptom"):
        val = issue.get(k)
        if isinstance(val, str) and val:
            parts.append(val)
    for ev in issue.get("evidence") or []:
        if isinstance(ev, dict):
            if ev.get("path"):
                parts.append(str(ev["path"]))
            if ev.get("code"):
                parts.append(str(ev["code"])[:400])
    cc = issue.get("call_chain")
    if isinstance(cc, dict):
        for edge in (cc.get("edges") or {}).values():
            if isinstance(edge, dict):
                for ek in ("anchor", "identity", "observation"):
                    if edge.get(ek):
                        parts.append(str(edge[ek]))
    return "\n".join(parts).lower()


def match_probe(
    issue: dict[str, Any],
    *,
    probe_lib_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Return the best matching verified probe asset for `issue`, or None."""
    base = Path(probe_lib_dir) if probe_lib_dir is not None else DEFAULT_PROBE_LIB_DIR
    probes = _load_registry(base)
    if not probes:
        return None
    blob = _issue_search_blob(issue)
    if not blob:
        return None

    best_score = 0
    best_match: dict[str, Any] | None = None
    for row in probes:
        if not isinstance(row, dict):
            continue
        script_rel = str(row.get("script") or "").strip()
        script_p = base / script_rel if script_rel else None
        if script_p is None or not script_p.is_file():
            continue
        entry = str(row.get("entry") or "").strip()
        entry_low = entry.lower()
        entry_leaf = entry_low.split(".")[-1] if entry_low else ""
        triggers = [str(t).lower() for t in (row.get("triggers") or []) if str(t).strip()]

        score = 0
        if entry_low and entry_low in blob:
            score += 6
        elif entry_leaf and len(entry_leaf) >= 6 and entry_leaf in blob:
            score += 4

        trig_hits = sum(1 for t in triggers if t in blob)
        if score == 0 and trig_hits < 2:
            continue
        score += trig_hits * 2
        if score > best_score:
            best_score = score
            best_match = {
                "id": str(row.get("id") or script_p.stem),
                "entry": entry,
                "script_path": str(script_p),
                "script_text": script_p.read_text(encoding="utf-8"),
                "description": str(row.get("description") or ""),
                "score": score,
            }
    return best_match


def register_probe(
    *,
    entry: str,
    script_text: str,
    triggers: list[str] | tuple[str, ...] = (),
    description: str = "",
    probe_id: str | None = None,
    probe_lib_dir: Path | None = None,
) -> dict[str, Any]:
    """Persist a closed-loop verified probe script into the reusable probe library."""
    base = Path(probe_lib_dir) if probe_lib_dir is not None else DEFAULT_PROBE_LIB_DIR
    base.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(script_text.encode("utf-8")).hexdigest()[:10]
    slug = re.sub(r"[^a-zA-Z0-9_]+", "_", (probe_id or entry.split(".")[-1] or "probe")).strip("_").lower()[:48]
    pid = probe_id or f"{slug}_{digest[:6]}"
    script_name = f"{pid}.py"
    script_path = base / script_name
    script_path.write_text(script_text.rstrip() + "\n", encoding="utf-8")

    probes = _load_registry(base)
    clean_triggers = sorted({str(t).strip().lower() for t in triggers if str(t).strip()})[:12]
    new_row = {
        "id": pid,
        "entry": entry,
        "script": script_name,
        "triggers": clean_triggers,
        "description": description[:240],
        "sha256": digest,
    }
    updated = [r for r in probes if r.get("id") != pid and r.get("sha256") != digest]
    updated.append(new_row)
    reg_p = _registry_path(base)
    reg_p.write_text(json.dumps({"version": 1, "probes": updated}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return new_row
