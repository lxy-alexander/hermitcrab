"""Claude through the Claude Code CLI in print mode."""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from hermitcrab.models._process import run_cli
from hermitcrab.models.base import Completion, ModelError

_USAGE_KEYS = (
    "input_tokens",
    "output_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
)


def _default_binary() -> str:
    return (
        os.environ.get("HERMITCRAB_CLAUDE_BIN")
        or os.environ.get("CLAUDE_CODE_EXECPATH")
        or "claude"
    )


@dataclass(frozen=True, slots=True)
class ClaudeModel:
    """`claude -p` with every built-in tool, MCP server and settings file switched off.

    Each call runs in a fresh empty directory, so the model sees only the prompt.
    """

    model: str | None = None
    timeout: float = 600.0
    binary: str = field(default_factory=_default_binary)

    @property
    def name(self) -> str:
        return f"claude:{self.model or 'default'}"

    def complete(self, prompt: str, *, system: str = "") -> Completion:
        cmd = [
            self.binary, "-p",
            "--output-format", "json",
            "--tools", "",
            "--no-session-persistence",
            "--strict-mcp-config",
            "--setting-sources", "",
        ]  # fmt: skip
        if system:
            cmd += ["--system-prompt", system]
        if self.model:
            cmd += ["--model", self.model]

        started = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="hermitcrab-claude-") as workdir:
            proc = run_cli(cmd, stdin=prompt, timeout=self.timeout, cwd=Path(workdir))

        try:
            data = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise ModelError(f"claude returned non-JSON output: {proc.stdout[:300]!r}") from exc
        if data.get("is_error"):
            raise ModelError(f"claude reported an error: {data.get('result')!r}")

        usage = data.get("usage") or {}
        tokens = sum(int(usage.get(key) or 0) for key in _USAGE_KEYS)
        return Completion(
            text=str(data.get("result") or ""),
            model=self.name,
            seconds=time.monotonic() - started,
            cost_usd=data.get("total_cost_usd"),
            tokens=tokens or None,
        )
