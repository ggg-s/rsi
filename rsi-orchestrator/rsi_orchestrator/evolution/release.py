"""Trusted publication path. Model output and serialized scorecards confer no write authority."""
from __future__ import annotations

try:
    import fcntl
except ImportError:  # Windows compatibility
    fcntl = None
import json
import os
import shutil
import tempfile
from pathlib import Path

from . import safeguards as guard


def _replace(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
    try:
        if path.exists():
            shutil.copymode(path, tmp.name)
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _commit(updates, log, record):
    previous = {}
    try:
        for path, data in updates.items():
            previous[path] = path.read_bytes() if path.exists() else None
            if data is None:
                path.unlink()
            else:
                _replace(path, data)
        if log:
            log.parent.mkdir(exist_ok=True, parents=True)
            with log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except BaseException:
        for path, data in reversed(list(previous.items())):
            if data is None:
                path.unlink(missing_ok=True)
            elif not path.exists() or path.read_bytes() != data:
                _replace(path, data)
        raise


def publish(root, store, candidate, patch, expected, log, record, *, retention, review):
    """Consume a one-use, in-memory approval and commit exactly the assessed files."""
    if type(review) is not guard.IndependentReview or not record["tests_ok"] or record["decision"] != "promoted":
        raise ValueError("Independent release approval required")
    store.parent.mkdir(exist_ok=True, parents=True)
    with (root / ".rsi-release.lock").open("a") as global_lock, store.with_suffix(store.suffix + ".lock").open("a") as lock:
        if fcntl is not None:
            fcntl.flock(global_lock, fcntl.LOCK_EX)
            fcntl.flock(lock, fcntl.LOCK_EX)
        reviewed = review.take_approval(root, store, candidate, patch, expected, retention)
        if reviewed != record["holdout"]:
            raise ValueError("Review receipt mismatch")
        sources, operations = guard.changes(root, patch)
        updates = {store: candidate.read_bytes()}
        # Install new dependencies first and remove obsolete files last.
        paths = {name: guard.source_path(root, name) for name in sources}
        for name in sorted(sources, key=lambda n: (sources[n] is None, paths[n].exists())):
            if paths[name].resolve() in {store.resolve(), candidate.resolve(), log.resolve() if log else None}:
                raise ValueError("Source and publication state must be separate")
            updates[paths[name]] = None if sources[name] is None else sources[name].encode()
        path, pinned, data = retention
        if path in updates or guard.digest(path) != pinned:
            raise ValueError("Regression history changed during review")
        updates[path] = data
        if expected != tuple(map(guard.digest, guard.publication_inputs(root, store, candidate, patch))):
            raise ValueError("Inputs changed during evaluation")
        if log and log.resolve() in {p.resolve() for p in updates}:
            raise ValueError("Log must be separate from release files")
        record["released_files"] = {n: None if s is None else guard.framework.sha(s.encode()) for n, s in sources.items()}
        record["operations"] = operations
        _commit(updates, log, record)
