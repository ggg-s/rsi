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
    reference = {key: value[key] for key in REFERENCE_KEYS if key in value}
    try:
        source = sources.cite(reference)
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"{field_path}: {exc}") from exc
    for key in ("repo", "path", "commit"):
        if key in value and value[key] != source[key]:
            raise ValueError(f"{field_path}.{key} does not match its pinned read_id")
    return reference


def behavior_line(line):
    """Exclude declarations, comments and punctuation from literal-anchor recovery."""
    return (len(line) >= 8 and not re.match(
        r"^(#|//|/\*|(?:async\s+)?def\s|class\s|import\s|from\s|fn\s|func\s)", line)
        and bool(re.match(r"(?:return|raise|assert|if|while)\s", line)
                 or re.search(r"[\w\]\)]\s*(?:[+|&-]?=|\()", line)))


def normalize_record(sources, value):
    """Only copy an anchor the model already wrote verbatim in its own decision."""
    if not isinstance(value, dict):
        return value, []
    raw, repairs = copy.deepcopy(value), []
    evidence = raw.get("evidence", [])
    if isinstance(evidence, list):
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
