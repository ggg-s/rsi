"""Read an analysis method snapshot and prepare source-backed suggestions."""

import copy
import hashlib
import json
import re
from pathlib import Path

from rsi_analysis.core.lifecycle import ALL_PHASES, items, text_field


def revision(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


class MethodLibrary:
    def __init__(self, base, store):
        self.base = json.loads(Path(base).read_text(encoding="utf-8"))
        self.store = Path(store).resolve()

    def load(self):
        if not self.store.exists():
            return []
        value = json.loads(self.store.read_text(encoding="utf-8"))
        if not isinstance(value, list):
            raise ValueError("The learned method store must contain a JSON array")
        return value

    def methods(self, refinements=None):
        refinements = self.load() if refinements is None else refinements
        methods = copy.deepcopy(self.base)
        for method in methods:
            method["refinements"] = [item for item in refinements if item["method_id"] == method["id"]]
            method["revision"] = revision(method)
        return methods

    def get(self, phase):
        if phase not in ALL_PHASES:
            raise ValueError("Use a phase from lifecycle_phases or cross_cutting_phases")
        methods = self.methods()
        for method in methods:
            method["refinements"] = [entry for entry in method["refinements"] if phase in entry["phases"]]
        return {"phase": phase, "methods": methods}

    def source_entry(self, community, method_id, refinement, evidence):
        method_id = text_field(method_id, "method ID")
        if method_id not in {method["id"] for method in self.base}:
            raise ValueError("Refine an existing analysis method")
        identifier = text_field(refinement["id"], "refinement ID")
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,79}", identifier):
            raise ValueError("Use a stable mechanism-based refinement ID, e.g. retain_async_completion_owner")
        phases = [text_field(phase, "refinement phase") for phase in items(refinement["phases"], "refinement phases", minimum=1, maximum=len(ALL_PHASES))]
        if len(set(phases)) != len(phases) or any(phase not in ALL_PHASES for phase in phases):
            raise ValueError("Use distinct lifecycle or cross-cutting phase IDs")
        citations = [community.cite(item) for item in items(evidence, "fix evidence", minimum=1, maximum=4)]
        entry = {
            "method_id": method_id, "id": identifier, "phases": phases,
            **{key: text_field(refinement[key], key) for key in ("when", "countercheck", "example")},
            "steps": [text_field(step, "refinement step") for step in items(refinement["steps"], "refinement steps", minimum=1, maximum=5)],
            "sources": citations, "validation": "source_reviewed",
        }
        return entry

    def propose(self, community, method_id, expected_revision, refinement, evidence):
        entry = self.source_entry(community, method_id, refinement, evidence)
        current = next(m for m in self.methods() if m["id"] == method_id)
        if expected_revision != current["revision"]:
            raise ValueError("Method changed. Read its latest revision before proposing a refinement.")
        return {"expected_revision": expected_revision, "entry": entry}


def merge_method_proposals(shards):
    proposals = []
    for shard in shards:
        for proposal in shard["report"].get("method_proposals") or []:
            if proposal not in proposals:
                proposals.append(proposal)
    return proposals
