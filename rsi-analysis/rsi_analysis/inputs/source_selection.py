"""Resolve model reads without choosing between ambiguous source candidates."""

import hashlib
import json
import subprocess

from rsi_analysis.core.lifecycle import text_field


class SourceSelectionNeeded(ValueError):
    def __init__(self, message, candidates, *, truncated=False):
        super().__init__(message)
        self.candidates = candidates
        self.truncated = truncated


def read_selected_window(sources, request, candidate_catalog=None):
    if not isinstance(request, dict):
        raise ValueError("A source read must be an object")
    if "candidate_id" in request:
        identifier = request["candidate_id"]
        if not isinstance(identifier, str) or identifier not in (candidate_catalog or {}):
            raise ValueError("Choose a candidate_id returned in this survey")
        request = candidate_catalog[identifier]
    repo_name = text_field(request.get("repo"), "source repository")
    if repo_name not in sources.repositories:
        raise ValueError("Use a repository ID from the current snapshot index")
    repo = sources.repositories[repo_name]
    path = text_field(request["path"], "source file path") if "path" in request else None
    if path is not None and path not in repo.files:
        raise ValueError("Choose a tracked file from the current snapshot")
    prefix = path or (text_field(request["prefix"], "source prefix") if "prefix" in request else None)
    symbol = text_field(request["symbol"], "symbol") if "symbol" in request else None
    query = text_field(request["query"], "query") if "query" in request else None

    def ambiguous(matches, truncated):
        candidates = []
        for hit in matches:
            selected = {"repo": repo_name, "path": hit["path"]}
            if symbol:
                selected["symbol"] = hit["qualified_name"]
                if query:
                    selected["query"] = query
            else:
                selected["center"] = hit["line"]
            # Opaque IDs bind a choice to this snapshot's observed search result.
            identifier = hashlib.sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest()[:16]
            if candidate_catalog is not None:
                candidate_catalog[identifier] = selected
            candidates.append({"candidate_id": identifier, "repo": repo_name,
                               **{key: hit[key] for key in ("path", "line", "preview")},
                               "symbol": hit.get("qualified_name"), "kind": hit.get("kind", "match")})
        raise SourceSelectionNeeded("Select an observed candidate or refine the read; no candidate was opened",
                                    candidates, truncated=truncated)

    if "center" in request:
        focus = request["center"]
        if not path or symbol or query or type(focus) is not int or focus < 1:
            raise ValueError("Use center with a tracked path and a positive line number only")
        if focus > len(repo._source_text(path).splitlines()):
            raise ValueError("Requested center is past the last line; use a symbol or observed search line")
        start = max(1, focus - 10)
        return repo.read_file(path, start, start + 27), {"kind": "statement", "line": focus}
    if symbol:
        result = repo.find_definitions(symbol, prefix=prefix)
        concrete = [hit for hit in result["matches"] if hit["kind"] == "implementation"]
        if len(concrete) != 1 or result["truncated"]:
            ambiguous(concrete, result["truncated"])
        read, anchor = repo.read_definition_window(concrete[0], query, length=28)
        if query and not anchor["landmark"]:
            anchor["query_missing"] = query
        return read, {"kind": "statement" if anchor["landmark"] else "function_entry",
                      "symbol": concrete[0]["qualified_name"], **anchor}
    if query:
        result = repo.search_code(query, prefix=prefix)
        matches = [hit for hit in result["matches"]
                   if not hit["preview"].lstrip().startswith(("#", "//", "*"))]
        if len(matches) != 1 or result["truncated"]:
            ambiguous(matches, result["truncated"])
        path, focus = matches[0]["path"], matches[0]["line"]
        start = max(1, focus - 10)
        return repo.read_file(path, start, start + 27), {"kind": "statement", "line": focus, "landmark": query}
    if not path:
        raise ValueError("Choose a path, symbol, or literal query")
    return repo.read_file(path, 1, 28), {"kind": "file_entry", "line": 1}


def source_windows(sources, requests, candidate_catalog=None):
    windows, errors = [], []
    if not isinstance(requests, list):
        return windows, [{"error": "Choose an array of source reads"}]
    if len(requests) > 3:
        errors.append({"error": "Only the first three planned reads were attempted"})
    for request in requests[:3]:
        try:
            read, anchor = read_selected_window(sources, request, candidate_catalog)
        except SourceSelectionNeeded as error:
            errors.append({"request": request, "error": str(error), "kind": "selection_required",
                           "candidates": error.candidates, "truncated": error.truncated})
            continue
        except (ValueError, TypeError, OSError, subprocess.TimeoutExpired) as error:
            errors.append({"request": request, "error": str(error)[:500]})
            continue
        windows.append({
            "number": len(windows) + 1, "anchor": anchor,
            **{key: read[key] for key in ("read_id", "repo", "path", "start", "end")},
            "lines": [f"{index} | {text}" for index, text in enumerate(read["lines"], read["start"])],
        })
    return windows, errors
