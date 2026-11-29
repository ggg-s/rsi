"""Drive the controller with the locally authenticated Antigravity CLI (agy)."""

import json
import os
import shutil
import subprocess
from tempfile import TemporaryDirectory

from convergence import ModelServiceError
from model_context import compact_messages


class AntigravityModel:
    def __init__(self, model=None, timeout=180, reasoning_effort=None):
        gemini_bin = os.path.expanduser("~/.gemini/bin/agy")
        self.executable = (
            shutil.which("agy")
            or shutil.which("antigravity")
            or (gemini_bin if os.path.exists(gemini_bin) else None)
        )
        if not self.executable:
            raise ValueError(
                "Antigravity CLI (agy) is unavailable. "
                "Install and sign in to Antigravity, or configure the chat provider."
            )
        self.model = model
        self.timeout = timeout
        if reasoning_effort not in (None, "low", "medium", "high", "xhigh", "max", "ultra"):
            raise ValueError("Use a supported Antigravity reasoning effort")
        self.reasoning_effort = reasoning_effort
        self.last_usage = {}
        self.usage_totals = {}
        self.last_context_stats = {}
        self.conversation_id = None
        self._sent_source_lines = set()
        self._session_dir = None

    def _get_session_dir(self):
        if self._session_dir is None:
            self._session_dir = TemporaryDirectory(prefix="rsi-antigravity-")
        return self._session_dir.name

    def close(self):
        if self._session_dir is not None:
            self._session_dir.cleanup()
            self._session_dir = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _extract_source_lines(self, packed_messages):
        if not packed_messages:
            return []
        try:
            payload = json.loads(packed_messages[-1]["content"])
        except (ValueError, TypeError):
            return []
        if not isinstance(payload, dict) or "source_text" not in payload:
            return []
        lines = []
        for entry in payload.get("source_text", []):
            repo = entry.get("repo", "")
            path = entry.get("path", "")
            for line in entry.get("lines", []):
                lines.append((repo, path, line))
        return lines

    def _build_prompt(self, packed_messages, *, use_session):
        if use_session and packed_messages:
            try:
                payload = json.loads(packed_messages[-1]["content"])
            except (ValueError, TypeError):
                payload = None
            if isinstance(payload, dict) and "work_item" in payload:
                delta_source = []
                for entry in payload.get("source_text", []):
                    repo = entry.get("repo", "")
                    path = entry.get("path", "")
                    new_lines = [line for line in entry.get("lines", [])
                                 if (repo, path, line) not in self._sent_source_lines]
                    if new_lines:
                        delta_source.append({"repo": repo, "path": path, "lines": new_lines})
                delta_payload = dict(payload)
                delta_payload["source_text"] = delta_source
                if isinstance(delta_payload.get("source_delivery"), dict):
                    delta_payload["source_delivery"] = {
                        **delta_payload["source_delivery"],
                        "session_reuse": True,
                        "new_source_lines": sum(len(e["lines"]) for e in delta_source),
                    }
                return (
                    "Continue the external RSI controller session. Previously sent system rules, context, "
                    "and source_text lines remain in conversation history; only new source lines and the "
                    "latest controller turn are below. Do not invoke Antigravity tools. Return the next "
                    "controller action as one raw JSON object starting with '{' and ending with '}'. "
                    "Do not include prose, explanations, or markdown code fences.\n\n"
                    + json.dumps(delta_payload, ensure_ascii=False)
                )
        return (
            "Act as the language model for the external RSI controller. "
            "Use only the transcript below. Do not invoke Antigravity tools. "
            "Return the next controller action as one raw JSON object starting with '{' and ending with '}'. "
            "Do not include prose, explanations, or markdown code fences.\n\n"
            + json.dumps(packed_messages, ensure_ascii=False)
        )

    def _run_cli(self, prompt, *, conversation_id=None):
        command = [
            self.executable, "--output-format", "stream-json", "--disable-slash-commands",
        ]
        if self.model:
            command.extend(["--model", self.model])
        if self.reasoning_effort:
            effort = "max" if self.reasoning_effort in ("xhigh", "max", "ultra") else self.reasoning_effort
            command.extend(["--effort", effort])
        if conversation_id:
            command.extend(["--conversation", conversation_id])
        return subprocess.run(
            command, cwd=self._get_session_dir(), input=prompt,
            capture_output=True, encoding="utf-8", errors="replace", timeout=self.timeout,
        )

    @staticmethod
    def _is_rate_limit_error(result, failures=()):
        haystack = "\n".join([
            *(str(f) for f in failures),
            result.stderr or "",
            result.stdout or "",
        ])
        return "RESOURCE_EXHAUSTED" in haystack or "error_code\":429" in haystack or "code 429" in haystack

    def respond(self, messages):
        messages, self.last_context_stats = compact_messages(messages)
        self.last_usage = {}
        use_session = self.conversation_id is not None and bool(messages)
        prompt = self._build_prompt(messages, use_session=use_session)
        result = self._run_cli(prompt, conversation_id=self.conversation_id if use_session else None)

        # If a resumed session fails (e.g., expired on server), transparently fall back to a fresh session once,
        # unless the failure is a 429 quota/rate-limit error (retrying immediately would only burn another hit).
        if use_session and result.returncode != 0 and not self._is_rate_limit_error(result):
            self.conversation_id = None
            self._sent_source_lines.clear()
            prompt = self._build_prompt(messages, use_session=False)
            result = self._run_cli(prompt, conversation_id=None)

        replies, failures = [], []
        returned_cid = None
        result_usage = None
        step_usage = None
        for line in result.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue

            event_type = event.get("event") or event.get("type")
            res_obj = event.get("result", {})
            if isinstance(event.get("conversation_id"), str) and event["conversation_id"]:
                returned_cid = event["conversation_id"]
            elif isinstance(res_obj, dict) and isinstance(res_obj.get("conversation_id"), str) and res_obj["conversation_id"]:
                returned_cid = res_obj["conversation_id"]
            if event_type == "result":
                reply = res_obj.get("response") or event.get("response") or res_obj.get("text") or event.get("text")
                if reply:
                    replies.append(reply)
                usage = res_obj.get("usage") or event.get("usage")
                if isinstance(usage, dict):
                    result_usage = usage
            elif event_type == "step_update":
                step_obj = event.get("step_update", {})
                item = step_obj.get("item", {}) or event.get("item", {})
                reply = item.get("text") or step_obj.get("text_delta") or event.get("text")
                if item.get("type") == "agent_message" and reply:
                    replies.append(reply)
                usage = step_obj.get("usage") or event.get("usage")
                if isinstance(usage, dict):
                    step_usage = usage
            elif event_type in ("error", "failed", "turn.failed"):
                detail = event.get("error", event)
                if isinstance(detail, dict):
                    msg = detail.get("message") or str(detail)
                else:
                    msg = str(detail)
                failures.append(msg)

        final_usage = result_usage if result_usage is not None else step_usage
        if isinstance(final_usage, dict):
            self._parse_usage(final_usage)

        if self.last_usage:
            self.last_usage["total_tokens"] = sum(
                self.last_usage.get(key, 0)
                for key in ("prompt_tokens", "completion_tokens")
            )
            if "prompt_tokens" in self.last_usage and "prompt_cache_hit_tokens" in self.last_usage:
                self.last_usage["prompt_cache_miss_tokens"] = max(
                    0, self.last_usage["prompt_tokens"] - self.last_usage["prompt_cache_hit_tokens"]
                )
            for key, value in self.last_usage.items():
                self.usage_totals[key] = self.usage_totals.get(key, 0) + value

        if result.returncode != 0 or failures:
            error_lines = result.stderr.strip().splitlines()
            message = failures[-1] if failures else (error_lines[-1] if error_lines else "")
            detail = f". {message[:500]}" if message else ""
            if self._is_rate_limit_error(result, failures):
                raise ModelServiceError(429, f"Antigravity model call failed ({result.returncode}){detail}")
            raise ValueError(f"Antigravity model call failed ({result.returncode}){detail}")

        if not replies or not replies[-1].strip():
            raise ValueError("Antigravity did not return a model message")

        if returned_cid:
            self.conversation_id = returned_cid
            self._sent_source_lines.update(self._extract_source_lines(messages))

        return replies[-1]

    def _parse_usage(self, usage):
        names = {
            "input_tokens": "prompt_tokens",
            "output_tokens": "completion_tokens",
            "cache_read_tokens": "prompt_cache_hit_tokens",
            "cached_input_tokens": "prompt_cache_hit_tokens",
        }
        for source, destination in names.items():
            value = usage.get(source)
            if type(value) is int and value >= 0:
                self.last_usage[destination] = self.last_usage.get(destination, 0) + value
