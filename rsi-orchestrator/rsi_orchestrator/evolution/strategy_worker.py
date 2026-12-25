"""Run a single computation in a fresh Python process. No access to labels via the protocol."""
from __future__ import annotations

import importlib
import inspect
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace


def restrict_worker(root):
    """Limit Python file and process operations before importing candidate code."""
    packages = tuple((root / path).resolve() for path in (
        "rsi-analysis/rsi_analysis", "rsi-orchestrator/rsi_orchestrator", "rsi-mock/rsi_mock", "rsi-mock/mock-runtime/mock_packages"))
    library = Path(os.__file__).resolve().parent
    def audit(event, args):
        if event == "open":
            filename, mode, flags = args
            if not isinstance(filename, (str, bytes)) or flags & (
                    os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC):
                raise PermissionError("Worker cannot write files")
            path = Path(os.fsdecode(filename)).resolve()
            if path.is_relative_to(library):
                return
            if path.suffix not in {".py", ".pyc"} or not any(path.is_relative_to(p) for p in packages):
                raise PermissionError("Worker cannot read evaluation data")
        if event.startswith(("socket.", "subprocess.", "ctypes.", "os.exec", "os.spawn")) or event in {
            "os.remove", "os.rmdir", "os.rename", "os.symlink", "os.link", "os.truncate",
            "os.mkdir", "os.chmod", "os.system", "os.fork", "os.kill", "os.posix_spawn",
        }:
            raise PermissionError("Operation forbidden in evaluation worker")
    sys.addaudithook(audit)


def _source_inputs(fn, inputs):
    """Bind repository APIs to in-memory case data only."""
    params = inspect.signature(fn).parameters
    if not {"repo", "sources", "read_text", "read_diff", "comparison", "tracked_files"} & params.keys():
        return
    texts = inputs.pop("sources", {})
    diffs = inputs.pop("diffs", {})
    files = inputs.pop("files", list(texts))
    hits = inputs.pop("grep_hits", [])
    repo = SimpleNamespace(files=files, read_text=lambda path: texts.get(path, ""),
                           grep=lambda *args, **kwargs: iter(hits),
                           read_file=lambda path, start, end: {
                               "path": path, "lines": texts.get(path, "").splitlines()[start - 1:end]})
    bindings = {
        "repo": repo, "sources": SimpleNamespace(repositories={"target": repo}),
        "comparison": SimpleNamespace(read_change=lambda path, offset=0: {
            "diff": diffs.get(path, ""), "lines": diffs.get(path, "").splitlines()}),
        "read_text": repo.read_text, "read_diff": lambda path: diffs.get(path, ""),
        "tracked_files": set(inputs.get("tracked_files", files)),
    }
    for name in bindings.keys() & params.keys():
        inputs[name] = bindings[name]


def invoke(root, operation, inputs, source):
    source = Path(source)
    package = root / source.parts[0]
    sys.path.insert(0, str(package))
    if source.parts[1] == "mock-runtime":
        sys.path.insert(0, str(package / "mock-runtime/mock_packages"))
        namespace = runpy.run_path(str(root / source))
    else:
        name = ".".join(source.with_suffix("").parts[1:])
        namespace = vars(importlib.import_module(name))

    if source.name in {"static_facts.py", "paths.py", "pr_sharding.py"}:
        _source_inputs(namespace[operation], inputs)
    if operation in ("plan_swarm_dispatch", "scout_repo_subsystems"):
        texts = inputs.pop("sources", {})
        inputs["repo"] = SimpleNamespace(files=inputs.pop("files"), read_text=lambda path: texts.get(path, ""))
        if operation == "scout_repo_subsystems" and isinstance(inputs.get("upstream"), list):
            inputs["upstream"] = SimpleNamespace(files=inputs["upstream"])
    if operation == "_handoff_cards":
        inputs["attempted"] = {tuple(row) for row in inputs.get("attempted", [])}
    if "." not in operation:
        return namespace[operation](**inputs)
    cls, method = operation.split(".")
    instance = namespace[cls](**inputs.pop("init", {}))
    if operation == "FakeStream.record_event":
        event = instance.record_event(**inputs)
        return {"recorded": event._mock_recorded, "same_stream": event._mock_stream is instance,
                "tracked": event in instance._events}
    if operation == "FakeEvent.elapsed_time":
        return instance.elapsed_time(namespace[cls](**inputs.get("other", {})))
    return getattr(instance, method)(**inputs)


def encode(value):
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, SimpleNamespace):
        return {k: v for k, v in vars(value).items() if not callable(v)}
    raise TypeError("Non-JSON strategy result")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    restrict_worker(root)
    payload = json.load(sys.stdin)
    executed = set()

    def trace(frame, event, arg):
        if event == "call" and "/framework/" in frame.f_code.co_filename:
            path = Path(frame.f_code.co_filename)
            if path.is_relative_to(root) and not frame.f_code.co_name.startswith("<"):
                executed.add(path.relative_to(root).as_posix() + ":" + frame.f_code.co_name)

    sys.setprofile(trace)
    try:
        result = invoke(root, **payload)
    finally:
        sys.setprofile(None)
    print(json.dumps({"result": result, "executed": sorted(executed)}, default=encode, allow_nan=False))
