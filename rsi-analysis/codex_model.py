"""Drive the controller with the locally authenticated Codex CLI."""

import json
import shutil
import subprocess
from tempfile import TemporaryDirectory


class CodexModel:
    def __init__(self, model=None, timeout=180):
        self.executable = shutil.which("codex")
        if not self.executable:
            raise ValueError("Codex CLI is unavailable. Install and sign in to Codex, or configure the chat provider.")
        self.model = model
        self.timeout = timeout

    def respond(self, messages):
        prompt = (
            "Act as the language model for the external RSI controller. "
            "Use only the transcript below. Do not invoke Codex tools. "
            "Return the next controller action as one JSON object.\n\n"
            + json.dumps(messages, ensure_ascii=True)
        )
        command = [
            self.executable, "-a", "never", "exec", "--ignore-user-config", "--ephemeral",
            "--skip-git-repo-check", "--sandbox", "read-only", "--json", "--color", "never",
        ]
        if self.model:
            command.extend(["--model", self.model])
        # The model sees repository text through the controller rather than through the CLI workspace.
        with TemporaryDirectory(prefix="rsi-codex-") as directory:
            result = subprocess.run(
                [*command, "--cd", directory, "-"], cwd=directory, input=prompt,
                capture_output=True, encoding="utf-8", errors="replace", timeout=self.timeout,
            )
        replies = []
        for line in result.stdout.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            item = event.get("item", {})
            if event.get("type") == "item.completed" and item.get("type") == "agent_message":
                replies.append(item.get("text", ""))
        if result.returncode:
            error_lines = result.stderr.strip().splitlines()
            detail = f". {error_lines[-1][:300]}" if error_lines else ""
            raise ValueError(f"Codex model call failed ({result.returncode}){detail}")
        if not replies or not replies[-1].strip():
            raise ValueError("Codex did not return a model message")
        return replies[-1]
