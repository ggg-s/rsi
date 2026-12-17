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


def _expand_compact_citations(entries, repairs, *, kind="compact_citation"):
    if not isinstance(entries, list):
        return
    for index, ref in enumerate(entries):
        if isinstance(ref, str):
            match = re.fullmatch(r"([\w.-]+:R[0-9]+):([0-9]+)(?:-([0-9]+))?", ref.strip())
            if match:
                rid, start, end = match.groups()
                expanded = {"read_id": rid, "start": int(start), "end": int(end or start)}
                entries[index] = expanded
                repairs.append({"kind": kind, "evidence": expanded})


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
    evidence = raw.get("evidence", [])
    if isinstance(evidence, list):
        _expand_compact_citations(evidence, repairs)
        for index, ref in enumerate(evidence):
            canonical = canonical_reference(sources, ref, field_path=f"evidence[{index}]")
            if canonical != ref:
                repairs.append({"kind": "citation_display_fields", "evidence": canonical})
            evidence[index] = canonical
    chain = raw.get("call_chain")
    if isinstance(chain, dict) and isinstance(chain.get("edges"), dict):
        for edge_name, edge in chain["edges"].items():
            if not isinstance(edge, dict) or "gap" in edge:
                continue
            if "evidence" in edge:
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
    if raw.get("status") == "refuted" and not raw.get("anchor") and isinstance(raw.get("decision"), str):
        candidates = []
        for ref in evidence if isinstance(evidence, list) else []:
            source = sources.cite(ref)
            for number, code in enumerate(source["code"].splitlines(), source["start"]):
                line = code.strip()
                if not behavior_line(line):
                    continue
                match = re.search(r"(?<![A-Za-z0-9_.])" + re.escape(line) + r"(?![A-Za-z0-9_.])", raw["decision"])
                if match:
                    candidates.append((match.start(), -len(line), line,
                                       {"read_id": ref["read_id"], "start": number, "end": number}))
        if candidates:
            _, _, anchor, ref = sorted(candidates, key=lambda item: item[:2])[0]
            raw["anchor"] = anchor
            repairs.append({"kind": "anchor_literal_from_decision", "anchor": anchor, "evidence": ref})
    return raw, repairs
