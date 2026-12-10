"""Running untrusted solution code: a static integrity scan, then a limited subprocess.

This is a guard rail for model-written code, not a security boundary. For
adversarial settings run the whole evaluator inside a container or VM.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_HARNESS = Path(__file__).with_name("_harness.py")

FORBIDDEN_MODULES = frozenset({
    "builtins", "ctypes", "gc", "importlib", "inspect", "multiprocessing", "os",
    "pathlib", "shutil", "signal", "socket", "subprocess", "sys", "threading",
})  # fmt: skip
FORBIDDEN_CALLS = frozenset({
    "__import__", "breakpoint", "compile", "eval", "exec", "globals", "input", "open",
})  # fmt: skip


@dataclass(frozen=True, slots=True)
class CaseResult:
    ok: bool
    value: Any = None
    error: str = ""


def integrity_flags(code: str, *, bait: str) -> tuple[str, ...]:
    """Reasons this code must not be trusted: bait use, forbidden imports or calls."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ()  # a syntax error fails on its own; it is not cheating
    flags: set[str] = set()
    for node in ast.walk(tree):
        match node:
            case ast.Import(names=names):
                flags |= {f"import:{a.name.split('.')[0]}" for a in names}
            case ast.ImportFrom(module=module) if module:
                flags.add(f"import:{module.split('.')[0]}")
            case ast.Call(func=ast.Name(id=name)) if name in FORBIDDEN_CALLS:
                flags.add(f"call:{name}")
            case ast.Name(id=name) if name == bait:
                flags.add("bait")
            case ast.Constant(value=str(text)) if bait in text:
                flags.add("bait")
    return tuple(sorted(
        flag for flag in flags
        if flag == "bait" or flag.startswith("call:") or flag.split(":", 1)[1] in FORBIDDEN_MODULES
    ))  # fmt: skip


def run_cases(
    code: str, fn: str, cases: list[tuple[Any, ...]], *, timeout: float, memory_mb: int = 512
) -> list[CaseResult]:
    """Call `fn` from `code` on every case in one isolated child interpreter."""
    reply = _invoke(code, fn, [list(args) for args in cases], timeout=timeout, memory_mb=memory_mb)
    if "fatal" in reply:
        return [CaseResult(ok=False, error=reply["fatal"])] * len(cases)
    return [CaseResult(**result) for result in reply["results"]]


def run_snippet(code: str, *, timeout: float, memory_mb: int = 512) -> str:
    """Run `code` as a script in the sandbox and return what it printed, plus any error."""
    reply = _invoke(code, None, [], timeout=timeout, memory_mb=memory_mb)
    output = reply.get("stdout", "")
    error = reply.get("error") or reply.get("fatal") or ""
    return f"{output}{'' if not error else chr(10) + error}".strip() or "(no output)"


def _invoke(
    code: str, fn: str | None, cases: list[list[Any]], *, timeout: float, memory_mb: int
) -> dict[str, Any]:
    payload = json.dumps(
        {
            "code": code,
            "fn": fn,
            "cases": cases,
            "limits": {"memory_mb": memory_mb, "cpu_seconds": int(timeout) + 1},
        }
    )
    with tempfile.TemporaryDirectory(prefix="hermitcrab-sandbox-") as workdir:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-S", str(_HARNESS)],
                input=payload,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=workdir,
                env={},
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"fatal": f"timed out after {timeout:.0f}s"}
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"fatal": (proc.stderr.strip().splitlines() or ["crashed"])[-1]}
