"""Drive the controller with the locally authenticated Codex CLI."""

import json
import shutil
import subprocess
import time
from tempfile import TemporaryDirectory

from rsi_analysis.core.model_context import compact_messages


def _transient_disconnect(message):
    text = message.lower()
    return any(marker in text for marker in (
        "reconnecting...", "stream disconnected", "connection reset by peer",
        "connection closed before", "unexpected eof", "stream closed before",
    ))


class _Disconnected(ValueError):
    """The CLI disconnected without delivering a completed answer."""


class CodexModel:
    def __init__(self, model=None, timeout=None, reasoning_effort=None, base_url=None):
        self.executable = shutil.which("codex")
        if not self.executable:
            raise ValueError("Codex CLI is unavailable. Install and sign in to Codex, or configure the chat provider.")
        self.model = model
        self.timeout = timeout
        if reasoning_effort not in (None, "low", "medium", "high", "xhigh", "max", "ultra"):
            raise ValueError("Use a supported Codex reasoning effort")
        self.reasoning_effort = reasoning_effort
        if base_url is not None and not base_url.startswith(("https://", "http://")):
            raise ValueError("Codex base URL must be an HTTP(S) endpoint")
        self.base_url = base_url
        self.last_usage = {}
        self.usage_totals = {}
        self.last_context_stats = {}
        self.last_transport = {}

    def respond(self, messages):
        messages, self.last_context_stats = compact_messages(messages)
        self.last_usage = {}
        self.last_transport = {"reconnects": 0, "retries": 0}
        prompt = (
            "Act as the language model for the external RSI controller. "
            "Use only the transcript below. Do not invoke Codex tools. "
            "Return the next controller action as one JSON object.\n\n"
            + json.dumps(messages, ensure_ascii=False)
        )
        command = [
            self.executable, "-a", "never", "exec", "--ignore-user-config", "--ephemeral",
            "--skip-git-repo-check", "--sandbox", "read-only", "--json", "--color", "never",
        ]
        if self.model:
            command.extend(["--model", self.model])
        if self.reasoning_effort:
            command.extend(["-c", "model_reasoning_effort=" + json.dumps(self.reasoning_effort)])
        if self.base_url:
            # Retain an explicitly selected endpoint without loading unrelated
            # global instructions, hooks or MCP services into the blind input.
            config = {'model_provider': 'rsi', 'model_providers.rsi.name': 'RSI Codex',
                      'model_providers.rsi.base_url': self.base_url,
                      'model_providers.rsi.wire_api': 'responses',
                      'model_providers.rsi.requires_openai_auth': True}
            for key, value in config.items():
                command.extend(['-c', key + '=' + json.dumps(value)])
        # The model sees repository text through the controller rather than through the CLI workspace.
        with TemporaryDirectory(prefix="rsi-codex-") as directory:
            started = time.monotonic()
            timeout = self.timeout
            while True:
                result = subprocess.run(
                    [*command, "--cd", directory, "-"], cwd=directory, input=prompt,
                    capture_output=True, encoding="utf-8", errors="replace", timeout=timeout,
                )
                try:
                    return self._read_reply(result)
                except _Disconnected:
                    # Retry a transient disconnect once. Respect an explicit budget if supplied.
                    if self.last_transport["retries"]:
                        raise
                    if self.timeout is not None:
                        remaining = self.timeout - (time.monotonic() - started)
                        if remaining < max(10, self.timeout / 2):
                            raise
                    self.last_transport["retries"] += 1
                    time.sleep(1)
                    if self.timeout is not None:
                        timeout = max(0, self.timeout - (time.monotonic() - started))

    def _read_reply(self, result):
        replies, failures = [], []
        pending_disconnect = None
        completed = False
        for line in result.stdout.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            item = event.get("item") or {}
            if event.get("type") == "item.completed" and item.get("type") == "agent_message":
                replies.append(item.get("text", ""))
            if event.get("type") == "turn.completed":
                completed = True
                # A reconnect notice is recoverable only if the CLI subsequently
                # delivered a fresh answer and confirmed the turn was complete.
                if replies and isinstance(replies[-1], str) and replies[-1].strip():
                    pending_disconnect = None
            if event.get("type") == "turn.completed" and isinstance(event.get("usage"), dict):
                usage = event["usage"]
                names = {"input_tokens": "prompt_tokens", "output_tokens": "completion_tokens",
                         "cached_input_tokens": "prompt_cache_hit_tokens"}
                for source, destination in names.items():
                    value = usage.get(source)
                    if type(value) is int and value >= 0:
                        self.last_usage[destination] = self.last_usage.get(destination, 0) + value
            if event.get("type") in ("error", "turn.failed"):
                detail = event.get("error", event)
                message = (detail.get("message") if isinstance(detail, dict) else detail) or event["type"]
                if event["type"] == "error" and _transient_disconnect(str(message)):
                    self.last_transport["reconnects"] += 1
                    pending_disconnect = str(message)
                    replies.clear()
                else:
                    failures.append(str(message))
        if self.last_usage:
            self.last_usage["total_tokens"] = sum(self.last_usage.get(key, 0)
                                                  for key in ("prompt_tokens", "completion_tokens"))
            if "prompt_tokens" in self.last_usage and "prompt_cache_hit_tokens" in self.last_usage:
                self.last_usage["prompt_cache_miss_tokens"] = max(0, self.last_usage["prompt_tokens"] -
                                                                  self.last_usage["prompt_cache_hit_tokens"])
            for key, value in self.last_usage.items():
                self.usage_totals[key] = self.usage_totals.get(key, 0) + value
        if result.returncode or failures or pending_disconnect:
            error_lines = result.stderr.strip().splitlines()
            message = failures[-1] if failures else pending_disconnect or (error_lines[-1] if error_lines else "")
            detail = f". {message[:500]}" if message else ""
            disconnected = (not completed and not replies and _transient_disconnect(message)
                            and all(_transient_disconnect(error) for error in failures))
            error_type = _Disconnected if disconnected else ValueError
            raise error_type(f"Codex model call failed ({result.returncode}){detail}")
        if not replies or not isinstance(replies[-1], str) or not replies[-1].strip():
            raise ValueError("Codex did not return a model message")
        return replies[-1]
