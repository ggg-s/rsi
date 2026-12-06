"""Drive the controller with the locally authenticated Codex CLI."""

import json
import shutil
import subprocess
from tempfile import TemporaryDirectory

from rsi_analysis.core.model_context import compact_messages


class CodexModel:
    def __init__(self, model=None, timeout=180, reasoning_effort=None, base_url=None):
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

    def respond(self, messages):
        messages, self.last_context_stats = compact_messages(messages)
        self.last_usage = {}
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
            result = subprocess.run(
                [*command, "--cd", directory, "-"], cwd=directory, input=prompt,
                capture_output=True, encoding="utf-8", errors="replace", timeout=self.timeout,
            )
        replies, failures = [], []
        for line in result.stdout.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            item = event.get("item", {})
            if event.get("type") == "item.completed" and item.get("type") == "agent_message":
                replies.append(item.get("text", ""))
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
                if isinstance(detail, dict) and isinstance(detail.get("message"), str):
                    failures.append(detail["message"])
        if self.last_usage:
            self.last_usage["total_tokens"] = sum(self.last_usage.get(key, 0)
                                                  for key in ("prompt_tokens", "completion_tokens"))
            if "prompt_tokens" in self.last_usage and "prompt_cache_hit_tokens" in self.last_usage:
                self.last_usage["prompt_cache_miss_tokens"] = max(0, self.last_usage["prompt_tokens"] -
                                                                  self.last_usage["prompt_cache_hit_tokens"])
            for key, value in self.last_usage.items():
                self.usage_totals[key] = self.usage_totals.get(key, 0) + value
        if result.returncode or failures:
            error_lines = result.stderr.strip().splitlines()
            message = failures[-1] if failures else (error_lines[-1] if error_lines else "")
            detail = f". {message[:500]}" if message else ""
            raise ValueError(f"Codex model call failed ({result.returncode}){detail}")
        if not replies or not replies[-1].strip():
            raise ValueError("Codex did not return a model message")
        return replies[-1]
