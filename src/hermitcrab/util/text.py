"""Pulling structured pieces out of free-form model output."""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE = re.compile(r"```[ \t]*(\w*)[ \t]*\n(.*?)```", re.DOTALL)


def fenced_blocks(text: str, *languages: str) -> list[str]:
    """Bodies of fenced code blocks, optionally only those tagged with one of `languages`."""
    wanted = {lang.lower() for lang in languages}
    return [body for lang, body in _FENCE.findall(text) if not wanted or lang.lower() in wanted]


def parse_json_object(text: str) -> dict[str, Any]:
    """The first JSON object in `text`, looking inside ```json fences first."""
    for candidate in [*fenced_blocks(text, "json", ""), text]:
        decoder = json.JSONDecoder()
        for start, char in enumerate(candidate):
            if char != "{":
                continue
            try:
                obj, _ = decoder.raw_decode(candidate, start)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
    raise ValueError("no JSON object found in model output")


def clip(text: str, limit: int) -> str:
    """Shorten to at most `limit` characters, marking the cut."""
    return text if len(text) <= limit else text[: limit - 15] + " …[truncated]"
