"""Artifact ladder + regression index (M31/M32).

Every confirmed finding must ship one reproducible case at the highest
achievable level:

    L1 E2E            real request entry + hardware mock + business assertion
    L2 component      real config + real production chain + controllable leaf
    L3 unit           real object + boundary/conservation/index assertion
    L4 code analysis  executable proof on real objects/config (never prose)

L1 unavailability requires a checkable reason (e.g. mock validated for a
different platform version; a silent mismatch would produce false green).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

LEVELS = ("L1", "L2", "L3", "L4")


@dataclass
class CaseRecord:
    id: str
    level: str
    risk: str
    trigger: str
    expected: str
    control: str
    rerun: str
    notes: str = ""

    def __post_init__(self):
        if self.level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}, got {self.level!r}")
        if not self.control:
            raise ValueError(f"{self.id}: every case needs a control group")
        if not self.rerun:
            raise ValueError(f"{self.id}: every case needs a one-line rerun cmd")


@dataclass
class Ladder:
    l1_blocked_reason: str = ""
    cases: list[CaseRecord] = field(default_factory=list)

    def add(self, case: CaseRecord) -> CaseRecord:
        self.cases.append(case)
        return case

    def highest(self) -> str:
        if any(c.level == "L1" for c in self.cases):
            return "L1"
        if any(c.level == "L2" for c in self.cases):
            return "L2"
        if any(c.level == "L3" for c in self.cases):
            return "L3"
        return "L4"

    def render(self) -> str:
        lines = ["# regression index", ""]
        if self.l1_blocked_reason:
            lines += [f"> L1 (E2E) not available: {self.l1_blocked_reason}", ""]
        lines += ["| case | level | risk | trigger | expected | control | rerun |",
                  "|---|---|---|---|---|---|---|"]
        for c in self.cases:
            lines.append(
                f"| `{c.id}` | {c.level} | {c.risk} | {c.trigger} | "
                f"{c.expected} | {c.control} | `{c.rerun}` |")
        return "\n".join(lines) + "\n"

    def write(self, path) -> Path:
        p = Path(path)
        p.write_text(self.render(), encoding="utf-8")
        return p
