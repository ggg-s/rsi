"""Repair source-reference presentation without inventing evidence or verdicts."""

import copy
import re


REFERENCE_KEYS = ("read_id", "start", "end")
DISPLAY_KEYS = {"repo", "path", "commit", "code", "lines", "source_text", "used_by"}


def canonical_reference(sources, value, *, field_path="evidence"):
    if not isinstance(value, dict) or value.keys() - set(REFERENCE_KEYS) - DISPLAY_KEYS:
        got = sorted(value.keys()) if isinstance(value, dict) else type(value).__name__
        raise ValueError(
            f"{field_path} needs {{read_id, start, end}} and only known source display fields (got {got})"
        )
    reference = {}
    for key in REFERENCE_KEYS:
        if key in value:
            v = value[key]
            if key in ("start", "end") and isinstance(v, str) and v.strip().isdigit():
                v = int(v.strip())
            reference[key] = v
    try:
        source = sources.cite(reference)
    except (ValueError, TypeError, KeyError) as exc:
        rebound = None
        if (
            "Evidence range is outside" in str(exc)
            and isinstance(reference.get("read_id"), str)
            and isinstance(reference.get("start"), int)
            and isinstance(reference.get("end"), int)
        ):
            repo_name = reference["read_id"].partition(":")[0]
            repo = getattr(sources, "repositories", {}).get(repo_name)
            orig_win = repo.reads.get(reference["read_id"]) if repo is not None else None
            if orig_win is not None:
                path = orig_win["path"]
                start, end = reference["start"], reference["end"]
                for alt_rid, win in repo.reads.items():
                    if win["path"] == path and win["start"] <= start <= end <= win["end"]:
                        candidate_ref = {**reference, "read_id": alt_rid}
                        try:
                            source = sources.cite(candidate_ref)
                            reference = candidate_ref
                            rebound = alt_rid
                            break
                        except (ValueError, TypeError, KeyError):
                            continue
                if rebound is None:
                    req_span = max(1, end - start + 1)
                    best_overlap = None
                    for alt_rid, win in repo.reads.items():
                        if win["path"] != path:
                            continue
                        win_span = win["end"] - win["start"] + 1
                        lo = max(start, win["start"])
                        hi = min(end, win["end"])
                        if lo <= hi:
                            span = hi - lo + 1
                            # Clamp only minor boundary overhangs on real multi-line reads (never fabricate small/disjoint ranges).
                            if win_span >= 20 and span * 4 >= req_span * 3 and (req_span - span) <= 15:
                                if best_overlap is None or span > best_overlap[0]:
                                    best_overlap = (span, alt_rid, lo, hi)
                    if best_overlap is not None:
                        _, alt_rid, lo, hi = best_overlap
                        candidate_ref = {**reference, "read_id": alt_rid, "start": lo, "end": hi}
                        try:
                            source = sources.cite(candidate_ref)
                            reference = candidate_ref
                            rebound = alt_rid
                        except (ValueError, TypeError, KeyError):
                            pass
        if rebound is None:
            raise ValueError(f"{field_path}: {exc}") from exc
    for key in ("repo", "path", "commit"):
        if key in value and value[key] != source[key]:
            raise ValueError(f"{field_path}.{key} does not match its pinned read_id")
    return reference


def _strip_inline_comment(line: str) -> str:
    for marker in (" #", "\t#", " //", "\t//"):
        idx = line.find(marker)
        if idx > 0:
            cand = line[:idx].rstrip()
            if cand.count('"') % 2 == 0 and cand.count("'") % 2 == 0:
                return cand
    return line


def align_anchor_line(quote: str, citations: list[dict]) -> str:
    """Losslessly align a model-quoted anchor (backticks, matching `N | ` prefix, or omitted inline comment)."""
    candidate = quote.strip()
    if len(candidate) >= 3 and candidate.startswith("`") and candidate.endswith("`") and "`" not in candidate[1:-1]:
        candidate = candidate[1:-1].strip()
    displayed = re.fullmatch(r"(\d+)\s*\|\s?(.*)", candidate)
    if displayed:
        line_no, statement = int(displayed.group(1)), displayed.group(2).strip()
        for cit in citations:
            s, e = cit.get("start", 0), cit.get("end", -1)
            lines = cit.get("code", "").splitlines()
            if s <= line_no <= e and (line_no - s) < len(lines):
                actual = lines[line_no - s].strip()
                if statement == actual or (len(_strip_inline_comment(statement)) >= 8 and _strip_inline_comment(statement) == _strip_inline_comment(actual)):
                    return actual
        return candidate
    all_lines = [line.strip() for cit in citations for line in cit.get("code", "").splitlines() if line.strip()]
    if candidate in all_lines:
        return candidate
    cand_core = _strip_inline_comment(candidate)
    if len(cand_core) >= 8:
        exact_core_matches = list(dict.fromkeys(
            line for line in all_lines
            if _strip_inline_comment(line) == cand_core
        ))
        if len(exact_core_matches) == 1:
            return exact_core_matches[0]
    return candidate


def behavior_line(line):
    """Exclude declarations, comments and punctuation from literal-anchor recovery."""
    return (len(line) >= 8 and not re.match(
        r"^(#|//|/\*|(?:async\s+)?def\s|class\s|import\s|from\s|fn\s|func\s)", line)
        and bool(re.match(r"(?:return|raise|assert|if|while)\s", line)
                 or re.search(r"[\w\]\)]\s*(?:[+|&-]?=|\()", line)))


def _parse_compact_citation(ref):
    if isinstance(ref, str):
        match = re.fullmatch(r"(?:([\w.-]+):)?(R[0-9]+):([0-9]+)(?:-([0-9]+))?", ref.strip())
        if match:
            repo, rid, start, end = match.groups()
            full_rid = f"{repo or 'target'}:{rid}"
            return {"read_id": full_rid, "start": int(start), "end": int(end or start)}
    return None


def _expand_compact_citations(entries, repairs, *, kind="compact_citation"):
    if not isinstance(entries, list):
        return
    allowed_keys = set(REFERENCE_KEYS) | DISPLAY_KEYS
    for index, ref in enumerate(entries):
        expanded = _parse_compact_citation(ref)
        if expanded is not None:
            entries[index] = expanded
            repairs.append({"kind": kind, "evidence": expanded})
        elif isinstance(ref, dict) and set(REFERENCE_KEYS) <= ref.keys():
            stray = ref.keys() - allowed_keys
            if stray:
                cleaned = {k: v for k, v in ref.items() if k in allowed_keys}
                entries[index] = cleaned
                repairs.append({"kind": "stripped_stray_citation_keys", "dropped": sorted(stray)})


def normalize_record(sources, value):
    """Normalize presentation only. All citations still resolve against pinned reads."""
    if not isinstance(value, dict):
        return value, []
    raw, repairs = copy.deepcopy(value), []
    if isinstance(raw.get("evidence"), str):
        raw["evidence"] = [raw["evidence"]]
    if isinstance(raw.get("evidence"), dict):
        raw["evidence"] = [raw["evidence"]]
        repairs.append({"kind": "wrapped_singleton_evidence"})
    if isinstance(raw.get("boundaries"), str) and raw["boundaries"].strip():
        raw["boundaries"] = [raw["boundaries"].strip()]
        repairs.append({"kind": "wrapped_singleton_boundary"})
    if isinstance(raw.get("countercheck"), dict):
        cc_ev = raw["countercheck"].get("evidence")
        if isinstance(cc_ev, (dict, str)):
            raw["countercheck"]["evidence"] = [cc_ev]
            repairs.append({"kind": "wrapped_singleton_countercheck_evidence"})
        _expand_compact_citations(raw["countercheck"].get("evidence"), repairs)
    if isinstance(raw.get("next_evidence"), (dict, str)):
        raw["next_evidence"] = [raw["next_evidence"]]
        repairs.append({"kind": "wrapped_singleton_next_evidence"})
    if isinstance(raw.get("next_evidence"), list):
        _expand_compact_citations(raw["next_evidence"], repairs, kind="compact_next_evidence")
    evidence = raw.get("evidence", [])
    if isinstance(evidence, list):
        _expand_compact_citations(evidence, repairs)
        deduped = []
        for index, ref in enumerate(evidence):
            canonical = canonical_reference(sources, ref, field_path=f"evidence[{index}]")
            if canonical != ref:
                repairs.append({"kind": "citation_display_fields", "evidence": canonical})
            if canonical not in deduped:
                deduped.append(canonical)
        if len(deduped) != len(evidence):
            repairs.append({"kind": "deduped_evidence"})
        evidence[:] = deduped
    chain = raw.get("call_chain")
    if isinstance(chain, dict) and isinstance(chain.get("edges"), dict):
        for edge_name, edge in chain["edges"].items():
            if not isinstance(edge, dict) or "gap" in edge:
                continue
            if "evidence" in edge:
                if isinstance(edge["evidence"], list) and len(edge["evidence"]) == 1:
                    edge["evidence"] = edge["evidence"][0]
                    repairs.append({"kind": "unwrapped_singleton_edge_evidence", "edge": edge_name})
                compact_edge = _parse_compact_citation(edge["evidence"])
                if compact_edge is not None:
                    edge["evidence"] = compact_edge
                    repairs.append({"kind": "compact_edge_citation", "edge": edge_name, "evidence": compact_edge})
                edge["evidence"] = canonical_reference(
                    sources, edge["evidence"], field_path=f"call_chain.edges.{edge_name}.evidence"
                )
            elif "read_id" in edge:
                # Losslessly lift flat {read_id, start, end} on an edge into edge["evidence"]
                # without fabricating anchor/identity/observation.
                lifted = {k: edge.pop(k) for k in list(edge.keys()) if k in REFERENCE_KEYS or k in DISPLAY_KEYS}
                edge["evidence"] = canonical_reference(
                    sources, lifted, field_path=f"call_chain.edges.{edge_name}.evidence"
                )
                repairs.append({
                    "kind": "lifted_flat_edge_evidence",
                    "edge": edge_name,
                    "evidence": edge["evidence"],
                })
    # Resolve integer `anchor_line` (or bare `"L<N>"` / `"line <N>"` anchor) deterministically
    # from cited `evidence` windows so models never need to copy-paste raw code strings with quotes!
    raw_anchor_line = raw.pop("anchor_line", None)
    if raw_anchor_line is None and isinstance(raw.get("anchor"), str):
        m_line_ref = re.fullmatch(r"(?:line\s+|L)?(\d+)", raw["anchor"].strip(), re.I)
        if m_line_ref:
            raw_anchor_line = int(m_line_ref.group(1))
            raw.pop("anchor", None)
    if raw_anchor_line is not None and raw.get("status") == "refuted" and not raw.get("anchor"):
        line_no = None
        if isinstance(raw_anchor_line, int):
            line_no = raw_anchor_line
        elif isinstance(raw_anchor_line, str) and raw_anchor_line.strip().isdigit():
            line_no = int(raw_anchor_line.strip())
        if line_no is not None and isinstance(evidence, list):
            for ref in evidence:
                source = sources.cite(ref)
                s_start, s_end = source["start"], source["end"]
                if not (s_start <= line_no <= s_end):
                    continue
                src_lines = source["code"].splitlines()
                exact = src_lines[line_no - s_start].strip() if (line_no - s_start) < len(src_lines) else ""
                chosen = ""
                if exact and not re.match(r"^(#|//|/\*|(?:async\s+)?def\s|class\s)", exact):
                    chosen = exact
                else:
                    # Scan nearby lines in the same cited window for the executable statement
                    for offset in (1, 2, -1, 3, -2, 4, 5):
                        cand_ln = line_no + offset
                        if s_start <= cand_ln <= s_end and (cand_ln - s_start) < len(src_lines):
                            cand_txt = src_lines[cand_ln - s_start].strip()
                            if behavior_line(cand_txt) or (
                                len(cand_txt) >= 3 and not re.match(r"^(#|//|/\*|(?:async\s+)?def\s|class\s)", cand_txt)
                            ):
                                chosen = cand_txt
                                break
                if chosen:
                    raw["anchor"] = chosen
                    repairs.append({"kind": "anchor_from_line_number", "line": line_no, "anchor": chosen})
                    break

    if raw.get("status") == "refuted" and not raw.get("anchor"):
        cc_reason = (raw.get("countercheck") or {}).get("reason") if isinstance(raw.get("countercheck"), dict) else None
        prose_sources = [
            ("anchor_literal_from_decision", raw.get("decision")),
            ("anchor_literal_from_countercheck", cc_reason),
            ("anchor_literal_from_observation", raw.get("observation")),
        ]
        for repair_kind, prose in prose_sources:
            if not isinstance(prose, str) or not prose.strip():
                continue
            candidates = []
            for ref in evidence if isinstance(evidence, list) else []:
                source = sources.cite(ref)
                for number, code in enumerate(source["code"].splitlines(), source["start"]):
                    line = code.strip()
                    if not behavior_line(line):
                        continue
                    match = re.search(r"(?<![A-Za-z0-9_.])" + re.escape(line) + r"(?![A-Za-z0-9_.])", prose)
                    if not match:
                        core = _strip_inline_comment(line)
                        if core != line and behavior_line(core):
                            match = re.search(r"(?<![A-Za-z0-9_.])" + re.escape(core) + r"(?![A-Za-z0-9_.])", prose)
                    if match:
                        candidates.append((match.start(), -len(line), line,
                                           {"read_id": ref["read_id"], "start": number, "end": number}))
            if candidates:
                _, _, anchor, ref = sorted(candidates, key=lambda item: item[:2])[0]
                raw["anchor"] = anchor
                repairs.append({"kind": repair_kind, "anchor": anchor, "evidence": ref})
                break
    return raw, repairs
