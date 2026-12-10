"""Codex through `codex exec`."""

from __future__ import annotations

import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from hermitcrab.models._process import run_cli
from hermitcrab.models.base import Completion

_TOKENS_USED = re.compile(r"tokens used\s*\n\s*([\d,]+)")


def _default_binary() -> str:
    return os.environ.get("HERMITCRAB_CODEX_BIN") or "codex"


@dataclass(frozen=True, slots=True)
class CodexModel:
    """`codex exec` in a read-only sandbox, ephemeral session, fresh empty workdir.

    Codex has no system-prompt flag, so `system` is prepended as an instructions block.
    `overrides` are passed through as `-c key=value` config overrides.
    """

    model: str | None = None
    timeout: float = 600.0
    binary: str = field(default_factory=_default_binary)
    overrides: tuple[str, ...] = ()

    @property
    def name(self) -> str:
        return f"codex:{self.model or 'default'}"

    def complete(self, prompt: str, *, system: str = "") -> Completion:
        started = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="hermitcrab-codex-") as workdir:
            last_message = Path(workdir) / "last-message.txt"
            cmd = [
                self.binary, "exec",
                "--skip-git-repo-check",
                "--ephemeral",
                "--sandbox", "read-only",
                "--color", "never",
                "--cd", workdir,
                "--output-last-message", str(last_message),
            ]  # fmt: skip
            if self.model:
                cmd += ["--model", self.model]
            for override in self.overrides:
                cmd += ["--config", override]
            cmd.append("-")  # read the prompt from stdin

            proc = run_cli(
                cmd, stdin=_with_system(prompt, system), timeout=self.timeout, cwd=Path(workdir)
            )
            text = (
                last_message.read_text(encoding="utf-8") if last_message.exists() else proc.stdout
            )

        match = _TOKENS_USED.search(proc.stderr)
        return Completion(
            text=text.strip(),
            model=self.name,
            seconds=time.monotonic() - started,
            cost_usd=None,  # codex does not report spend
            tokens=int(match.group(1).replace(",", "")) if match else None,
        )


def _with_system(prompt: str, system: str) -> str:
    return f"<instructions>\n{system}\n</instructions>\n\n{prompt}" if system else prompt
