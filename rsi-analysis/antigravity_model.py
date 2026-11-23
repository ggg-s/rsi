"""Drive the controller with the locally authenticated Antigravity CLI (agy)."""

import json
import os
import shutil
import subprocess
from tempfile import TemporaryDirectory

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

    def respond(self, messages):
        messages, self.last_context_stats = compact_messages(messages)
        self.last_usage = {}
        prompt = (
            "Act as the language model for the external RSI controller. "
            "Use only the transcript below. Do not invoke Antigravity tools. "
            "Return the next controller action as one raw JSON object starting with '{' and ending with '}'. "
            "Do not include prose, explanations, or markdown code fences.\n\n"
            + json.dumps(messages, ensure_ascii=False)
        )
        command = [
            self.executable, "--output-format", "stream-json", "--disable-slash-commands",
        ]
        if self.model:
            command.extend(["--model", self.model])
        if self.reasoning_effort:
            effort = "max" if self.reasoning_effort in ("xhigh", "max", "ultra") else self.reasoning_effort
            command.extend(["--effort", effort])

        with TemporaryDirectory(prefix="rsi-antigravity-") as directory:
            result = subprocess.run(
                command, cwd=directory, input=prompt,
                capture_output=True, encoding="utf-8", errors="replace", timeout=self.timeout,
            )

        replies, failures = [], []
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
            if event_type == "result":
                reply = res_obj.get("response") or event.get("response") or res_obj.get("text") or event.get("text")
                if reply:
                    replies.append(reply)
                usage = res_obj.get("usage") or event.get("usage")
                if isinstance(usage, dict):
                    self._parse_usage(usage)
            elif event_type == "step_update":
                step_obj = event.get("step_update", {})
                item = step_obj.get("item", {}) or event.get("item", {})
                reply = item.get("text") or step_obj.get("text_delta") or event.get("text")
                if item.get("type") == "agent_message" and reply:
                    replies.append(reply)
                usage = step_obj.get("usage") or event.get("usage")
                if isinstance(usage, dict):
                    self._parse_usage(usage)
            elif event_type in ("error", "failed", "turn.failed"):
                detail = event.get("error", event)
                if isinstance(detail, dict):
                    msg = detail.get("message") or str(detail)
                else:
                    msg = str(detail)
                failures.append(msg)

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
            raise ValueError(f"Antigravity model call failed ({result.returncode}){detail}")

        if not replies or not replies[-1].strip():
            raise ValueError("Antigravity did not return a model message")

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
