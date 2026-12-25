"""Deterministic boundaries between model proposals, evaluation and publication."""
from __future__ import annotations

import ast
import contextlib
import difflib
try:
    import fcntl
except ImportError:  # Windows compatibility
    fcntl = None
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import framework, strategy_cases
from . import code_policy as policy
from .code_policy import BODIES, PROMPTS, PROMPT_FILES, strategy_diff


def check_patch_allowlist(patch_text: str, *, allowlist=None) -> dict:
    # Accept one ordinary textual modification. Never trust just the +++ header.
    paths = []
    for line in patch_text.splitlines():
        if line.startswith(("--- a/", "+++ b/")):
            paths.append(line[6:])
        elif line.startswith("diff --git "):
            paths.extend(p[2:] for p in line.split()[2:])
    touched = list(dict.fromkeys(paths))
    forbidden = [p for p in touched if not policy.editable(p) or (allowlist is not None and p not in allowlist)]
    target = touched[0] if len(touched) == 1 else None
    lines = patch_text.splitlines()
    if lines and lines[0] == f"diff --git a/{target} b/{target}":
        lines.pop(0)
        if lines and re.fullmatch(r"index [0-9a-f]+\.\.[0-9a-f]+(?: 100644)?", lines[0]):
            lines.pop(0)
    valid = (policy.editable(target) and not forbidden and len(lines) > 3 and lines[:2] == [f"--- a/{target}", f"+++ b/{target}"]
             and lines[2].startswith("@@ ") and all(
                 line == r"\ No newline at end of file" or (
                     line.startswith((" ", "+", "-", "@@ ")) and not line.startswith(("--- ", "+++ ")))
                 for line in lines[2:]))
    return {"allowed": valid, "touched_files": touched, "disallowed_files": forbidden,
            "reason": None if valid else f"Anti-reward-hacking: invalid or protected patch {touched}"}


def _structure(source):
    tree = ast.parse(source)
    if ast.dump(ast.parse(source.encode("utf-8"))) != ast.dump(tree):
        raise ValueError("Prompt source encoding changed")
    texts = {}
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id.isupper() and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)):
            key = node.targets[0].id
            texts[key] = node.value.value
            node.value.value = ""
    return ast.dump(tree), texts


def prompt_diff(old: str, new: str, path: str = PROMPTS) -> str:
    if path not in PROMPT_FILES:
        raise ValueError("Protected prompt target")
    before, original = _structure(old)
    after, changed = _structure(new)
    if before != after or changed == original or not all(v.strip() for v in changed.values()):
        raise ValueError("Only nonempty prompt string constants may change")
    for key, value in changed.items():
        if value != original[key] and re.search(r"(?i)(?:https?://|\bpr[- #]*\d{2,}|\b[a-f0-9]{40}\b)", value):
            raise ValueError("Prompt contains a case-specific identifier")
    if not old.endswith("\n") or not new.endswith("\n"):
        raise ValueError("Expected newline-terminated prompt source")
    return "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                        fromfile="a/" + path, tofile="b/" + path))


source_path = framework.checked_path


def bundle(root, patch):
    if patch is not None:
        data = patch.read_text(encoding="utf-8")
        if data.lstrip().startswith("{"):
            return framework.validate(root, data)
    return None


def changes(root, patch):
    if patch is None:
        return {}, []
    plan = bundle(root, patch)
    if plan:
        return plan
    name = patch_target(patch)
    source = patched_text(root, patch)
    ops = policy.validate_source(name, source_path(root, name).read_text(encoding="utf-8"), source)
    return {name: source}, ops


def prompt_path(root):
    return source_path(root, PROMPTS)


def patch_target(patch):
    if patch is None:
        return PROMPTS
    checked = check_patch_allowlist(patch.read_text(encoding="utf-8"))
    if not checked["allowed"]:
        raise ValueError("Protected or malformed patch")
    return checked["touched_files"][0]


def publication_inputs(root, store, candidate, patch):
    plan = bundle(root, patch)
    files = sorted(plan[0]) if plan else [patch_target(patch)]
    return (store, candidate, *(source_path(root, f) for f in files), patch)


def patched_text(root: Path, patch: Path) -> str:
    text = patch.read_text(encoding="utf-8")
    checked = check_patch_allowlist(text)
    if not checked["allowed"]:
        raise ValueError("Protected or malformed patch")
    rel = checked["touched_files"][0]
    old = source_path(root, rel).read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / rel
        target.parent.mkdir(parents=True)
        target.write_bytes(old.replace("\r\n", "\n").encode("utf-8"))
        subprocess.run(
            ["git", "apply", "--no-index", "-"],
            cwd=tmp,
            input=text.replace("\r\n", "\n").encode("utf-8"),
            capture_output=True,
            check=True,
            timeout=30,
        )
        new = target.read_text(encoding="utf-8")
    policy.validate_source(rel, old, new)
    return new


def strategy_name(root, patch):
    ops = changes(root, patch)[1]
    return ops[0] if len(ops) == 1 else ops or None


@contextlib.contextmanager
def analysis_copy(root: Path, patch: Path | None, *, integration=False):
    """Copy the current packages without installing or importing candidate code in the grader."""
    updates, _ = changes(root, patch)
    with tempfile.TemporaryDirectory() as tmp:
        checkout = Path(tmp)
        packages = ["rsi-analysis", "rsi-mock"]
        if integration:
            packages.append("rsi-orchestrator")
        else:
            # A strategy worker needs the editable sources, never the grader or its state.
            for name in policy.inventory(root).union(framework.modules(root)):
                if name.startswith("rsi-orchestrator/") and source_path(root, name).is_file():
                    dest = checkout / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(root / name, dest)
        for name in packages:
            if not (root / name).is_dir():
                continue
            shutil.copytree(root / name, checkout / name, symlinks=(os.name != "nt"),
                            ignore_dangling_symlinks=True,
                            ignore=shutil.ignore_patterns(".git", ".venv", "__pycache__", "*.pyc", "build",
                                                          "dist", "fake_weights", "mock-hardening"))
        for name, source in updates.items():
            dest = source_path(checkout, name)
            if source is None:
                dest.unlink(missing_ok=True)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(source.encode("utf-8"))
        yield checkout / "rsi-analysis"


def issue_key(issue):
    """A missing/ambiguous identity cannot earn credit by reusing a local issue number."""
    anchors = sorted({(ref.get("repo") or "target", ref.get("path"), ref.get("start") or ref.get("start_line") or 0)
                      for ref in issue.get("evidence") or [] if isinstance(ref, dict) and ref.get("path")})
    scope = tuple(" ".join(str(issue.get("initial_" + k) or issue.get(k) or "").casefold().split())
                  for k in ("phase", "resource", "question", "configuration"))
    return (scope, tuple(anchors)) if scope[2] and anchors else None


def align_issues(reference, issues):
    by_key = {}
    for issue in issues:
        by_key.setdefault(issue_key(issue), []).append(issue)
    aligned = {}
    keys = [issue_key(i) for i in reference]
    for old, key in zip(reference, keys):
        matches = by_key.get(key, [])
        if key and keys.count(key) == 1 and len(matches) == 1:
            aligned[old["id"]] = matches[0]
    return aligned


def _is_pr_diff_scorecard(card: dict) -> bool:
    rows = card.get("cases") or []
    return bool(rows and isinstance(rows[0], dict) and rows[0].get("label") in ("positive", "negative"))


class CapabilityRegression(ValueError):
    """A measured loss, distinct from an incomplete or incomparable evaluation."""


def check_retention(baseline, candidate, *, require_gain=False, allow_controller_jitter=False) -> bool:
    """Reject losses before returning whether any case or defect improved."""
    if _is_pr_diff_scorecard(baseline) or _is_pr_diff_scorecard(candidate):
        def index_pr_diff(card):
            rows = card.get("cases") or []
            by_id = {(c.get("id") or c.get("case_id")): c for c in rows if isinstance(c, dict) and (c.get("id") or c.get("case_id"))}
            if not rows or len(by_id) != len(rows) or len(rows) != card.get("total_cases", len(rows)):
                raise ValueError("Incomplete or duplicate PR-Diff case results")
            return by_id

        old_pr, new_pr = index_pr_diff(baseline), index_pr_diff(candidate)
        if old_pr.keys() != new_pr.keys():
            raise ValueError("A/B PR-Diff case sets differ")
        pr_gain = False
        for key, a in old_pr.items():
            b = new_pr[key]
            if a.get("label") != b.get("label") or a.get("repo") != b.get("repo"):
                raise ValueError("A/B PR-Diff labels or repositories differ")
            for r in (a, b):
                if r.get("outcome") == "ERROR" or r.get("investigation_status", "converged") != "converged":
                    raise ValueError(f"Incomplete PR-Diff investigation on {key}")
                if r.get("critic_status", "complete") != "complete" or r.get("mock_verify_status") in ("error", "env_down"):
                    raise ValueError(f"Incomplete Critic or Mock verification on {key}")
            if a.get("review_status", "complete") == "complete" and b.get("review_status", "complete") != "complete":
                if not (allow_controller_jitter and b.get("runtime_only") is True):
                    raise ValueError(f"Review completeness degraded on {key}")
            if b.get("review_status", "complete") != "complete" and not b.get("runtime_only"):
                raise ValueError(f"Unresolved non-runtime partial review on {key}")
            if not allow_controller_jitter and b.get("controller_errors", 0) > a.get("controller_errors", 0):
                raise ValueError("Per-case controller errors increased")
            if b.get("label") == "negative":
                if b.get("outcome") == "FP" or bool(b.get("fp_issue_ids")):
                    if a.get("outcome") == "TN":
                        raise CapabilityRegression(f"Negative control failed on {key}")
                    raise ValueError(f"Negative control failed on {key}")
                pr_gain |= a.get("outcome") == "FP" and b.get("outcome") == "TN"
            else:
                if (a.get("strict_hit") and not b.get("strict_hit")) or (a.get("semantic_hit") and not b.get("semantic_hit")):
                    raise CapabilityRegression(f"Previously hit PR-Diff case lost on {key}")
                pr_gain |= bool(
                    (b.get("strict_hit") and not a.get("strict_hit"))
                    or (b.get("semantic_hit") and not a.get("semantic_hit"))
                )
        if require_gain and not pr_gain:
            raise ValueError("No independent PR-Diff case gain")
        return pr_gain

    def index(card):
        rows = card.get("cases") or []
        by_id = {c["case_id"]: c for c in rows}
        if not rows or len(by_id) != len(rows) or len(rows) != card.get("total_cases"):
            raise ValueError("Incomplete or duplicate case results")
        return by_id

    old, new = index(baseline), index(candidate)
    if old.keys() != new.keys():
        raise ValueError("A/B case sets differ")
    gain = False
    for key, a in old.items():
        b = new[key]
        if (a.get("expected_decision") != b.get("expected_decision") or
                a.get("defect_total") != b.get("defect_total")):
            raise ValueError("A/B labels or defect counts differ")
        if any(r.get("investigation_status") != "converged" or
               r.get("actual_decision") not in ("APPROVE", "REQUEST_CHANGES") for r in (a, b)):
            raise ValueError("Incomplete candidate investigation")
        if any(r.get("critic_incomplete") or r.get("snapshot_mismatch") for r in (a, b)):
            raise ValueError("Partial review or incorrect source revision")
        if a.get("review_status", "complete") == "complete" and b.get("review_status", "complete") != "complete":
            raise ValueError("Partial review or incorrect source revision")
        if not allow_controller_jitter and any(r.get("review_status", "complete") != "complete" for r in (a, b)):
            raise ValueError("Partial review or incorrect source revision")
        if a.get("upstream_commit") != b.get("upstream_commit"):
            raise ValueError("A/B upstream revisions differ")
        if not set(a.get("reviewed_phases", [])) <= set(b.get("reviewed_phases", [])):
            raise CapabilityRegression("Lost evidence-backed lifecycle phase")
        if not allow_controller_jitter and b.get("controller_errors", 0) > a.get("controller_errors", 0):
            raise ValueError("Per-case controller errors increased")
        prev, now = (set(c.get("matched_defect_ids") or []) for c in (a, b))
        if b.get("expected_decision") == "APPROVE" and b.get("actual_decision") != "APPROVE":
            if a.get("actual_decision") == "APPROVE":
                raise CapabilityRegression(f"Negative control failed on {key}")
            raise ValueError("Negative control failed")
        if b.get("false_positive") or (a.get("hit") and not b.get("hit")) or not prev <= now:
            raise CapabilityRegression("Previously correct case or defect lost, or false positive introduced")
        if a.get("hit") and a.get("expected_decision") == "REQUEST_CHANGES" and b["actual_decision"] != "REQUEST_CHANGES":
            raise CapabilityRegression("Lost positive case")
        if a.get("expected_decision") == "REQUEST_CHANGES" and not b.get("hit"):
            continue
        gain |= bool(now - prev or (b.get("hit") and not a.get("hit")))
    if require_gain and not gain:
        raise ValueError("No independent case or defect gain")
    return gain


def validate_rules(current, candidate):
    def index(entries):
        result = {(e["method_id"], e["id"]): e for e in entries}
        if len(entries) != len(result):
            raise ValueError("Duplicate method identity")
        return result
    old, new = index(current), index(candidate)
    if not old.keys() <= new.keys():
        raise ValueError("Existing methods cannot be removed")
    changed = False
    for key, row in new.items():
        previous = old.get(key, {})
        if previous == row:
            continue
        for k in ("phases", "steps", "sources"):
            if any(item not in row.get(k, []) for item in previous.get(k, [])):
                raise ValueError("Existing method coverage or evidence removed")
        if any(previous.get(k) and previous[k] not in row.get(k, "") for k in ("when", "countercheck", "example")):
            raise ValueError("Existing method conditions removed")
        for field in ("id", "when", "steps", "countercheck", "example"):
            value = row.get(field)
            if value != previous.get(field) and re.search(
                    r"(?i)(?:https?://|\bpr(?:diff)?[- #]*[0-9]{2,}|\b[a-f0-9]{40}\b)", str(value)):
                raise ValueError("Case-specific identifier in learned method")
        if not row.get("sources") or any(not s.get("case_id") or s.get("case_id") == "verified-run"
                                         for s in row["sources"] if s not in previous.get("sources", [])):
            raise ValueError("Missing case provenance")
        changed |= any(row.get(k) != previous.get(k) for k in ("when", "steps", "phases", "countercheck"))
    return changed


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path and path.is_file() else None


def suite_cases(document):
    return [c for pool in ("regression_pool", "rolling_blind_pool") for c in document.get(pool, [])]


def _identities(cases):
    seen = set()
    for case in cases:
        cid = case["id"]
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+", cid) or cid in {".", ".."}:
            raise ValueError("Unsafe benchmark case id")
        identities = {("id", cid)}
        if "operation" in case:
            identities.add(("behavior", strategy_cases.identity(case)))
        for key in ("head_sha", "target_url"):
            if case.get(key):
                identities.add((key, case[key].rstrip("/").lower()))
        if case.get("pr_number"):
            identities.add(("pr", str(case["pr_number"]), case.get("repo") or case.get("repo_path")))
        if identities & seen:
            raise ValueError("Duplicate benchmark case or source")
        seen.update(identities)
    return seen


def _families(cases):
    families = set()
    for case in cases:
        if "split_group" in case:
            value = case["split_group"]
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Invalid split group")
            families.add(value.strip().casefold())
    return families


def _exposures(cases):
    # Keep the legacy commit/behavior fingerprints so earlier ledgers still work.
    fingerprints = {"group:" + framework.sha(group.encode()) for group in _families(cases)}
    for case in cases:
        for identity in _identities([case]):
            key, *parts = identity
            if key == "behavior":
                fingerprints.add(parts[0])
            elif key == "head_sha":
                fingerprints.add(framework.sha(parts[0].encode()))
            else:
                fingerprints.add(key + ":" + framework.sha(json.dumps(parts).casefold().encode()))
    return fingerprints


def _record_exposure(store, keys, *, sealed=False):
    """Serialize both pools against the same lock before any examples are exposed."""
    ledger = store.parent / "holdout_consumed.jsonl"
    development = store.parent / "development_seen.jsonl"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a+", encoding="utf-8") as fh, development.open("a+", encoding="utf-8") as dev:
        if fcntl is not None:
            fcntl.flock(fh, fcntl.LOCK_EX)
        fh.seek(0)
        if any(keys.intersection(json.loads(line)) for line in fh):
            raise ValueError("Holdout already consumed")
        dev.seek(0)
        remaining = keys.copy()
        for line in dev:
            remaining.difference_update(json.loads(line))
        if sealed and remaining != keys:
            raise ValueError("Holdout previously used for development")
        if remaining:
            dest = fh if sealed else dev
            dest.write(json.dumps(sorted(remaining)) + "\n")
            dest.flush()
            os.fsync(dest.fileno())


def record_development(store, cases):
    _record_exposure(store, _exposures(cases))


def _outcomes(card):
    return {c["case_id"]: (c["actual_decision"], c["hit"], tuple(sorted(c["matched_defect_ids"])),
                           c.get("upstream_commit"), tuple(c.get("reviewed_phases", [])))
            for c in card["cases"]}


class IndependentReview:
    """One final, fresh, static A/B run. No examples or grader feedback go back to the proposer."""

    def __init__(self, training, holdout, root, store, *, provider, model, workers, upstream=None, reasoning_effort=None):
        self.training = training
        self.holdout = holdout
        self.root = root
        self.store = store
        self.options = dict(provider=provider, model=model, workers=workers, upstream=upstream,
                            reasoning_effort=reasoning_effort)
        self.used = False
        self._approval = None
        self.history = store.with_name(store.name + ".retention.json")
        self.pinned = self._pins()
        train = suite_cases(json.loads(training.read_text(encoding="utf-8")))
        test = suite_cases(json.loads(holdout.read_text(encoding="utf-8")))
        _identities(train + test)
        train_groups, test_groups = _families(train), _families(test)
        if train_groups & test_groups:
            raise ValueError("Development and holdout contain the same case family")
        if not train or {c.get("expected_decision") for c in test} != {"REQUEST_CHANGES", "APPROVE"}:
            raise ValueError("Require development cases and both positive and negative holdout cases")
        for case in train + test:
            if "operation" in case:
                continue
            if not case.get("repo_path") or not all(re.fullmatch("[0-9a-fA-F]{40}", case.get(k) or "")
                                                     for k in ("base_sha", "head_sha")):
                raise ValueError("Use pinned local base and head commits for release review")
        for case in train + test:
            if case.get("expected_decision") not in ("REQUEST_CHANGES", "APPROVE"):
                raise ValueError("Missing case label")
            if "operation" not in case and case["expected_decision"] == "REQUEST_CHANGES":
                labels = case.get("ground_truth") or {}
                defects = labels.get("defects") or []
                ids = {str(d.get("id") or f"D{i}") for i, d in enumerate(defects, 1)}
                if (len(ids) != len(defects) or any(not d.get("files") for d in defects) or
                        (not defects and (not labels.get("overlap_files") or labels.get("is_revert")))):
                    raise ValueError("Each positive case requires unique defects and a usable location")
        if any("operation" not in c and not c.get("split_group") for c in train + test):
            raise ValueError("Release PRs require independent split groups")
        self._test_heads = _exposures(test)
        self._train_heads = _exposures(train)
        if self._train_heads & self._test_heads:
            raise ValueError("Overlapping development and blind sources")
        self._cases = {c["id"]: c for c in train + test}
        self.labels = {}
        for c in train:
            label = ([strategy_cases.identity(c), c["expected_decision"], c.get("field"), c["expected_output"]]
                     if "operation" in c else
                     [c["base_sha"], c["head_sha"], c["expected_decision"], c.get("ground_truth")])
            if "split_group" in c:
                label.append(c["split_group"])
            self.labels[c["id"]] = hashlib.sha256(json.dumps(label, sort_keys=True).encode()).hexdigest()
        self.train_ids = set(self.labels)
        self.test_ids = {c["id"] for c in test}
        self._test_operations = {c.get("operation") for c in test}
        self._control_coverage = {operation for operation in self._test_operations
                                  if {c["expected_decision"] for c in test if c.get("operation") == operation}
                                  == {"REQUEST_CHANGES", "APPROVE"}}

    def regression_history(self, candidate_suite):
        """Bind future development runs to the best previously released coverage."""
        previous = json.loads(self.history.read_text(encoding="utf-8")) if self.history.exists() else {}
        retained = {}
        for case in candidate_suite["cases"]:
            cid = case["case_id"]
            retained[cid] = {"label": self.labels[cid], "hit": case["hit"],
                             "reviewed_phases": sorted(case.get("reviewed_phases", [])),
                             "defects": sorted(case["matched_defect_ids"])}
        if set(retained) != self.train_ids:
            raise ValueError("Development inventory changed")
        for cid, requirement in previous.items():
            current = retained.get(cid)
            if (not current or current["label"] != requirement["label"]
                    or (requirement.get("hit", True) and not current["hit"])
                    or not set(requirement.get("reviewed_phases", [])) <= set(current["reviewed_phases"])
                    or not set(requirement["defects"]) <= set(current["defects"])):
                raise ValueError("A previously released case or defect is missing, relabelled or lost")
        return self.history, self.pinned[-1], (json.dumps(retained, sort_keys=True) + "\n").encode()

    def _consume(self):
        _record_exposure(self.store, self._test_heads, sealed=True)

    def _pins(self):
        sources = [source_path(self.root, name) for name in sorted(policy.inventory(self.root)) + framework.modules(self.root)]
        for name in ("rsi-analysis", "rsi-mock", "rsi-orchestrator"):
            sources.extend(sorted((self.root / name / "tests").rglob("*.py")))
            package = self.root / name / name.replace("-", "_")
            sources.extend(sorted(package.rglob("*.py")))
            sources.append(self.root / name / "main.py")
        sources.extend(sorted(Path(__file__).parent.glob("*.py")))
        sources.extend(sorted((self.root / "rsi-analysis/rsi_analysis/resources").rglob("*.json")))
        return tuple(map(digest, (self.training, self.holdout, self.store, *sources, self.history)))

    def _compare(self, suite, ids, candidate, patch):
        from .benchmark_suite import run_suite_batch
        root, store = self.root, self.store
        scores = []
        with tempfile.TemporaryDirectory() as tmp:
            for label, methods, edit in (("base", store, None), ("candidate", candidate, patch)):
                with analysis_copy(root, edit) as source:
                    result = run_suite_batch(suite, out_dir=Path(tmp) / label,
                                             methods_store=methods.resolve(), analysis_main=source / "main.py",
                                             **self.options)
                score = result["scorecard"]
                state = result["progress"]
                if (state["failed"] or state["skipped_cached"] or state["completed"] != len(ids)
                        or {r["case_id"] for r in score["cases"]} != ids
                        or any(r.get("investigation_status") != "converged" or
                               r.get("actual_decision") not in ("APPROVE", "REQUEST_CHANGES")
                               for r in score["cases"])):
                    raise ValueError("Incomplete holdout review")
                for row in score["cases"]:
                    case = self._cases[row["case_id"]]
                    if row["expected_decision"] != case["expected_decision"]:
                        raise ValueError("Mismatched reference label")
                    if "operation" not in case and (not row.get("pinned_review") or
                            (self.options["upstream"] and not row.get("upstream_commit"))):
                        raise ValueError("Missing revision or incomplete PR evidence")
                scores.append(score)
        if self._pins() != self.pinned:
            raise ValueError("Review inputs changed")
        check_retention(*scores, require_gain=True)
        plan = bundle(root, patch)
        strategy_cases.require_gain(changes(root, patch)[1], *scores, framework=bool(plan))
        if plan:
            framework.require_execution(plan[0], scores[1])
        if scores[1]["total_controller_errors"] > scores[0]["total_controller_errors"]:
            raise ValueError("Holdout controller errors increased")
        return scores

    def assess(self, root, store, candidate, patch, *, retention=None, development=None):
        if self.used or root != self.root or store != self.store or self._pins() != self.pinned:
            self.used = True
            raise ValueError("Review already consumed or baseline changed")
        self.used = True
        expected = tuple(map(digest, publication_inputs(root, store, candidate, patch)))
        operations = changes(root, patch)[1]
        if not set(operations) <= self._test_operations:
            raise ValueError("No independent evaluation of the changed strategy")
        if not set(operations) <= self._control_coverage:
            raise ValueError("Independent controls are incomplete")
        _record_exposure(store, self._train_heads)
        # Re-run both arms for every proposal type. No serialized card can mint approval.
        replay = self._compare(self.training, self.train_ids, candidate, patch)
        if (not development or list(map(_outcomes, replay)) != list(map(_outcomes, development))
                or self.regression_history(replay[1]) != retention):
            raise ValueError("Development results were not reproducible")
        if expected != tuple(map(digest, publication_inputs(root, store, candidate, patch))):
            raise ValueError("Candidate changed during development replay")
        self._consume()
        self._compare(self.holdout, self.test_ids, candidate, patch)
        if expected != tuple(map(digest, publication_inputs(root, store, candidate, patch))):
            raise ValueError("Review inputs changed")
        receipt = {"suite_sha256": self.pinned[1], "cases": len(self.test_ids), "passed": True,
                   "development_sha256": self.pinned[0], "development_cases": len(self.train_ids),
                   "development_reproduced": True, "candidate_store_sha256": digest(candidate),
                   "candidate_patch_sha256": digest(patch)}
        if retention is not None:
            self._approval = ((root, store, candidate, patch, expected, retention), receipt.copy())
        return receipt

    def take_approval(self, root, store, candidate, patch, expected, retention):
        approval, self._approval = self._approval, None
        if (not approval or approval[0] != (root, store, candidate, patch, expected, retention)
                or self._pins() != self.pinned):
            raise ValueError("Missing, stale or consumed release approval")
        return approval[1]
