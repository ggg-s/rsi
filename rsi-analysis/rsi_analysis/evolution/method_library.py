"""Persist compact refinements to existing methods, with atomic concurrent updates."""

import copy
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from rsi_analysis.core.lifecycle import LIFECYCLE_PHASES, items, text_field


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
        if phase not in LIFECYCLE_PHASES:
            raise ValueError("Use a phase from lifecycle_phases")
        methods = self.methods()
        for method in methods:
            method["refinements"] = [entry for entry in method["refinements"] if phase in entry["phases"]]
        return {"phase": phase, "methods": methods}

    def update(self, community, method_id, expected_revision, refinement, evidence):
        method_id = text_field(method_id, "method ID")
        if method_id not in {method["id"] for method in self.base}:
            raise ValueError("Refine an existing analysis method")
        identifier = text_field(refinement["id"], "refinement ID")
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,79}", identifier):
            raise ValueError("Use a stable mechanism-based refinement ID, e.g. retain_async_completion_owner")
        phases = [text_field(phase, "refinement phase") for phase in items(refinement["phases"], "refinement phases", minimum=1, maximum=6)]
        if len(set(phases)) != len(phases) or any(phase not in LIFECYCLE_PHASES for phase in phases):
            raise ValueError("Use distinct lifecycle phase IDs")
        citations = [community.cite(item) for item in items(evidence, "fix evidence", minimum=1, maximum=4)]
        entry = {
            "method_id": method_id, "id": identifier, "phases": phases,
            **{key: text_field(refinement[key], key) for key in ("when", "countercheck", "example")},
            "steps": [text_field(step, "refinement step") for step in items(refinement["steps"], "refinement steps", minimum=1, maximum=5)],
            "sources": citations, "validation": "source_reviewed",
        }
        self.store.parent.mkdir(parents=True, exist_ok=True)
        with self.store.with_suffix(self.store.suffix + ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            entries = self.load()
            current = next(method for method in self.methods(entries) if method["id"] == method_id)
            previous = next((item for item in entries if (item["method_id"], item["id"]) == (method_id, identifier)), None)
            if previous:
                entry["sources"] = [*previous["sources"], *[source for source in citations if source not in previous["sources"]]]
            unchanged = previous == entry
            if not unchanged and current["revision"] != expected_revision:
                raise ValueError("Method changed since it was read. Call get_analysis_methods, then merge the latest refinement.")
            if not unchanged:
                entries = [item for item in entries if (item["method_id"], item["id"]) != (method_id, identifier)]
                entries.append(entry)
                temporary = None
                try:
                    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.store.parent, delete=False) as output:
                        temporary = output.name
                        json.dump(entries, output, ensure_ascii=False, indent=2)
                        output.write("\n")
                        output.flush()
                        os.fsync(output.fileno())
                    os.replace(temporary, self.store)
                finally:
                    if temporary and os.path.exists(temporary):
                        os.unlink(temporary)
            updated = next(method for method in self.methods(entries) if method["id"] == method_id)
        return {"saved": True, "changed": not unchanged, "method": updated}

    def record_local(self, method_id, refinement, verification_sources, *, forbidden_terms=()):
        """Persist a locally/dynamically verified refinement while enforcing domain-agnostic abstraction."""
        method_id = text_field(method_id, "method ID")
        if method_id not in {method["id"] for method in self.base}:
            raise ValueError("Refine an existing analysis method")
        identifier = text_field(refinement["id"], "refinement ID")
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,79}", identifier):
            raise ValueError("Use a stable mechanism-based refinement ID, e.g. drain_queue_before_event_sync")
        phases = [text_field(phase, "refinement phase")
                  for phase in items(refinement["phases"], "refinement phases", minimum=1, maximum=6)]
        if len(set(phases)) != len(phases) or any(phase not in LIFECYCLE_PHASES for phase in phases):
            raise ValueError("Use distinct lifecycle phase IDs")
        steps = [text_field(step, "refinement step")
                 for step in items(refinement["steps"], "refinement steps", minimum=1, maximum=5)]
        fields = {key: text_field(refinement[key], key) for key in ("when", "countercheck", "example")}

        # Guard against overfitting to specific model names or CamelCase class names.
        combined_text = " ".join([identifier, *fields.values(), *steps])
        default_forbidden = ("deepseek", "qwen", "llama", "glm", "dspark", "mooncake")
        lower_blob = combined_text.lower()
        for term in (*default_forbidden, *(t.lower() for t in forbidden_terms)):
            if term and term in lower_blob:
                raise ValueError(f"Refinement must be domain-agnostic; remove project/model-specific term: {term}")
        camel_match = re.search(
            r"(?<![A-Za-z0-9_])[A-Z][A-Za-z0-9]*[a-z][A-Za-z0-9]*[A-Z][A-Za-z0-9]*(?![A-Za-z0-9_])",
            combined_text,
        )
        if camel_match:
            raise ValueError(
                f"Refinement must describe general structure rather than specific class name: {camel_match.group(0)}"
            )

        sources_list = [text_field(src, "verification source")
                        for src in items(verification_sources, "verification sources", minimum=1, maximum=8)]
        entry = {
            "method_id": method_id,
            "id": identifier,
            "phases": phases,
            **fields,
            "steps": steps,
            "sources": [{"case_id": src} for src in sources_list],
            "validation": "mock_verified",
        }
        self.store.parent.mkdir(parents=True, exist_ok=True)
        with self.store.with_suffix(self.store.suffix + ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            entries = self.load()
            previous = next((item for item in entries if (item["method_id"], item["id"]) == (method_id, identifier)), None)
            if previous:
                merged_sources = list(previous.get("sources", []))
                for src in entry["sources"]:
                    if src not in merged_sources:
                        merged_sources.append(src)
                entry["sources"] = merged_sources
            unchanged = previous == entry
            if not unchanged:
                entries = [item for item in entries if (item["method_id"], item["id"]) != (method_id, identifier)]
                entries.append(entry)
                temporary = None
                try:
                    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.store.parent, delete=False) as output:
                        temporary = output.name
                        json.dump(entries, output, ensure_ascii=False, indent=2)
                        output.write("\n")
                        output.flush()
                        os.fsync(output.fileno())
                    os.replace(temporary, self.store)
                finally:
                    if temporary and os.path.exists(temporary):
                        os.unlink(temporary)
            updated = next(method for method in self.methods(entries) if method["id"] == method_id)
        return {"saved": True, "changed": not unchanged, "method": updated}
