"""The text protocol the actor uses to call tools, and its parsing.

Both backends are plain text in, text out, so tool use is a protocol on top:
the model replies with a ```tool block holding {"name": ..., "args": {...}},
gets the result appended to the transcript, and continues.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from hermitcrab.env.base import Tool
from hermitcrab.policy import REFINE_CLOSE, REFINE_OPEN
from hermitcrab.util.text import clip, fenced_blocks

_REFINE = re.compile(re.escape(REFINE_OPEN) + r"(.*?)" + re.escape(REFINE_CLOSE), re.DOTALL)


@dataclass(frozen=True, slots=True)
class ToolCall:
    name: str
    args: Mapping[str, Any] = field(default_factory=dict)
    result: str = ""
    allowed: bool = True


def describe_tools(tools: Mapping[str, Tool]) -> str:
    listing = "\n".join(f"- {tool.name}: {tool.description}" for tool in tools.values())
    return (
        f"{listing}\n\n"
        "To call a tool, reply with only a fenced block:\n"
        '```tool\n{"name": "<tool>", "args": {...}}\n```\n'
        "You will get the result and can continue. Use the tools to check your work "
        "before you commit to it. Reply without a tool block to give your final answer."
    )


def parse_tool_call(text: str) -> tuple[str, dict[str, Any]] | None:
    """The requested call, or None when the reply is a final answer.

    A malformed block still counts as a call (to a tool named "?"), so the actor
    gets an error back instead of having a half-written request graded.
    """
    blocks = fenced_blocks(text, "tool")
    if not blocks:
        return None
    try:
        request = json.loads(blocks[0])
        name, args = str(request["name"]), request.get("args") or {}
        return (name, args) if isinstance(args, dict) else ("?", {})
    except (json.JSONDecodeError, KeyError, TypeError):
        return "?", {}


def invoke(tools: Mapping[str, Tool], name: str, args: Mapping[str, Any]) -> ToolCall:
    tool = tools.get(name)
    if tool is None:
        return ToolCall(name, args, f"error: no tool named {name!r} is available", allowed=False)
    try:
        result = tool.run(args)
    except Exception as exc:  # a tool must never take the actor down
        result = f"error: {type(exc).__name__}: {exc}"
    return ToolCall(name, args, clip(result, 4000))


def split_refine_requests(text: str) -> tuple[str, tuple[str, ...]]:
    """Separate the answer from the lessons the actor asked to keep."""
    requests = tuple(match.strip() for match in _REFINE.findall(text) if match.strip())
    return _REFINE.sub("", text).strip(), requests
