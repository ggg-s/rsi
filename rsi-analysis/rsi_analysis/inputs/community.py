"""Fetch a few relevant merged fixes, keeping their patches in run memory."""

import json
import os
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

from rsi_analysis.core.lifecycle import ALL_PHASES, items, text_field

DEFAULT_REPOSITORIES = ["vllm-project/vllm", "vllm-project/vllm-ascend", "sgl-project/sglang"]
VLLM_REPOSITORIES = DEFAULT_REPOSITORIES[:2]
PUBLIC_QUERIES = {
    "ingress": "request parsing", "scheduling": "scheduler preemption", "prefill": "prefill cache",
    "kv_transfer": "KV load failure", "decode": "decode padding", "response_cleanup": "abort cleanup",
    "cross_replica_sync": "collective deadlock all_reduce",
    "execution_mode_parity": "cudagraph compile mismatch",
    "async_step_handoff": "async scheduling preemption",
}
PUBLIC_TOPICS = {
    "dispatch": "platform plugin worker",
    "request_state": "scheduler request state",
    "preemption": "scheduler preemption",
    "async_completion": "async completion race",
    "kv_failure": "KV load failure",
    "handoff_metadata": "KV block metadata",
    "cleanup": "request abort cleanup",
}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Community:
    def __init__(self, repositories=None, budget=12, enabled=True, public_queries=False):
        self.repositories = repositories or DEFAULT_REPOSITORIES
        for repository in self.repositories:
            if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
                raise ValueError("Community repositories must use owner/repository names")
        self.budget = budget
        self.enabled = enabled
        self.public_queries = public_queries
        self.searches = []
        self.requests = 0
        self.fixes = {}
        self.opener = build_opener(NoRedirect())
        self.headers = {"Accept": "application/vnd.github+json", "User-Agent": "rsi-analysis"}
        token = os.getenv("RSI_GITHUB_TOKEN") or os.getenv("GITHUB_TOKEN")
        if token:
            self.headers["Authorization"] = f"Bearer {token}"

    def get(self, path, parameters=None):
        if not self.enabled:
            raise ValueError("Community lookup is disabled; continue using local methods and source evidence")
        if self.requests >= self.budget:
            raise ValueError("Community request budget exhausted; continue the investigation with evidence already read")
        self.requests += 1
        url = "https://api.github.com" + path
        if parameters:
            url += "?" + urlencode(parameters)
        request = Request(url, headers=self.headers)
        try:
            with self.opener.open(request, timeout=25) as response:
                body = response.read(4 * 1024 * 1024 + 1)
        except HTTPError as error:
            raise ValueError(f"GitHub returned HTTP {error.code}; rate limit, access or request failure") from error
        except (URLError, TimeoutError) as error:
            raise ValueError("GitHub is unavailable; continue local analysis and record missing external evidence") from error
        if len(body) > 4 * 1024 * 1024:
            raise ValueError("GitHub response exceeded the 4 MiB retrieval limit")
        return json.loads(body)

    def repository(self, value):
        if value not in self.repositories:
            raise ValueError("Choose a repository from community_repositories")
        return value

    def search(self, phase, query=None, repository=None, *, topic=None):
        if phase not in ALL_PHASES:
            raise ValueError("Use a phase from lifecycle_phases or cross_cutting_phases")
        if topic is not None and topic not in PUBLIC_TOPICS:
            raise ValueError("Unknown public community topic")
        if topic:
            query = PUBLIC_TOPICS[topic]
        elif self.public_queries or query is None:
            query = PUBLIC_QUERIES[phase]
        else:
            query = text_field(query, "community query")
        if len(query) > 160 or re.search(r"[\r\n:]", query):
            raise ValueError("Use up to 160 characters of technical keywords without GitHub qualifiers")
        repositories = [self.repository(repository)] if repository else self.repositories
        terms = " ".join(f"repo:{name}" for name in repositories)
        search = {"phase": phase, "repositories": repositories, "status": "unavailable"}
        if topic:
            search["topic"] = topic
        self.searches.append(search)
        result = self.get("/search/issues", {
            "q": f"{query} {terms} is:pr is:merged", "per_page": 5,
        })
        search.update(status="returned", total=result.get("total_count", 0))
        return {
            "phase": phase, "incomplete": result.get("incomplete_results", False),
            "total": result.get("total_count", 0),
            "fixes": [{
                "repository": entry["repository_url"].split("/repos/", 1)[1],
                "number": entry["number"], "title": entry["title"],
                "url": entry["html_url"], "summary": (entry.get("body") or "")[:1800],
            } for entry in result.get("items", [])],
        }

    def read_fix(self, repository, number, paths=None, page=1):
        repository = self.repository(repository)
        if type(number) is not int or number < 1 or type(page) is not int or page < 1:
            raise ValueError("PR number and file-list page must be positive integers")
        paths = items(paths or [], "selected paths", maximum=4)
        for path in paths:
            text_field(path, "selected path")
        metadata = self.get(f"/repos/{repository}/pulls/{number}")
        if not metadata.get("merged_at"):
            raise ValueError("This PR is not merged; choose a completed fix")
        files = self.get(f"/repos/{repository}/pulls/{number}/files", {"per_page": 100, "page": page})
        available = {entry["filename"]: entry for entry in files}
        if paths and any(path not in available for path in paths):
            raise ValueError("Selected paths must be present on this file-list page")
        selected = paths or sorted(available, key=lambda path: (path.startswith(("docs/", "tests/", "test/")), path))[:4]
        patches = [{
            "path": path, "status": available[path]["status"],
            "patch": (available[path].get("patch") or "")[:10000],
            "patch_complete": "patch" in available[path] and len(available[path]["patch"]) <= 10000,
        } for path in selected]
        fix_id = f"{repository}#{number}"
        record = self.fixes.setdefault(fix_id, {
            "fix_id": fix_id, "url": f"https://github.com/{repository}/pull/{number}",
            "merge_commit": metadata["merge_commit_sha"], "patches": {},
        })
        record["patches"].update({patch["path"]: patch for patch in patches})
        return {
            "fix_id": fix_id, "url": record["url"], "title": metadata["title"],
            "description": (metadata.get("body") or "")[:6000],
            "merged_at": metadata["merged_at"], "merge_commit": record["merge_commit"],
            "base_commit": metadata["base"]["sha"], "head_commit": metadata["head"]["sha"],
            "files_on_page": list(available), "file_page": page,
            "file_count": metadata["changed_files"], "patches": patches,
        }

    def cite(self, evidence):
        fix_id = text_field(evidence["fix_id"], "fix ID")
        path = text_field(evidence["path"], "fix path")
        quote = text_field(evidence["quote"], "patch quote")
        record = self.fixes.get(fix_id)
        patch = record["patches"].get(path) if record else None
        if not patch or "\n" + quote + "\n" not in "\n" + patch["patch"].strip("\n") + "\n":
            raise ValueError("Method evidence must quote a patch returned by read_community_fix")
        if not any(
            line.startswith(("+", "-")) and not line.startswith(("+++", "---")) and line[1:].strip()
            for line in quote.splitlines()
        ):
            raise ValueError("Quote the changed lines that support the method refinement")
        return {"url": record["url"], "merge_commit": record["merge_commit"], "path": path}
