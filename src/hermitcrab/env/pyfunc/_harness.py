"""Child-process side of the sandbox. Runs as `python -I -S _harness.py`.

Reads {"code", "fn", "cases", "limits"} as JSON on stdin.

With a function name it calls `fn(*args)` for every case and writes
{"results": [{"ok": true, "value": ...} | {"ok": false, "error": "..."}]};
without one it just runs the code and writes {"stdout": "...", "error": "..."}.
A load failure writes {"fatal": "..."}.
"""

import io
import json
import resource
import sys
import types


def main() -> None:
    request = json.load(sys.stdin)
    _apply_limits(**request["limits"])
    captured = io.StringIO()
    real_stdout, sys.stdout = sys.stdout, captured
    try:
        reply = _run(request, captured)
    finally:
        sys.stdout = real_stdout
    sys.stdout.write(json.dumps(reply))


def _run(request, captured):
    # A real module, so code that looks itself up (dataclasses, pickle) works.
    module = types.ModuleType("solution")
    sys.modules["solution"] = module
    try:
        exec(compile(request["code"], "<solution>", "exec"), module.__dict__)
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        return (
            {"stdout": captured.getvalue(), "error": error}
            if not request["fn"]
            else {"fatal": error}
        )
    if not request["fn"]:
        return {"stdout": captured.getvalue(), "error": ""}
    fn = getattr(module, request["fn"], None)
    if fn is None:
        return {"fatal": f"NameError: {request['fn']!r} is not defined"}
    return {"results": [_call(fn, args) for args in request["cases"]]}


def _apply_limits(memory_mb, cpu_seconds):
    memory = memory_mb * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    resource.setrlimit(resource.RLIMIT_NOFILE, (16, 16))


def _call(fn, args):
    try:
        value = fn(*args)
        json.dumps(value)
    except BaseException as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return {"ok": True, "value": value}


if __name__ == "__main__":
    main()
