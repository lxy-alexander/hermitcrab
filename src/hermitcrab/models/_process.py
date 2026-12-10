"""Running an agent CLI as a one-shot subprocess."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path

from hermitcrab.models.base import ModelError
from hermitcrab.util.text import clip


def run_cli(
    cmd: Sequence[str], *, stdin: str, timeout: float, cwd: Path
) -> subprocess.CompletedProcess[str]:
    """Run `cmd` with `stdin` as input; raise ModelError on any failure."""
    tool = Path(cmd[0]).name
    try:
        proc = subprocess.run(
            list(cmd),
            input=stdin,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=cwd,
            check=False,
        )
    except FileNotFoundError as exc:
        raise ModelError(f"{cmd[0]!r} not found: install it or set `binary` in the config") from exc
    except subprocess.TimeoutExpired as exc:
        raise ModelError(f"{tool} timed out after {timeout:.0f}s") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise ModelError(f"{tool} exited with {proc.returncode}: {clip(detail, 600)}")
    return proc
