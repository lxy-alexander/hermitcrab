"""Layer 0: what nothing inside the loop may change.

The core prompt lives in code and the limits in the human-owned config file.
The refiner may read the limits (they are part of its instructions) but no
code path lets it write them.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from hermitcrab.env.base import Tool
from hermitcrab.shell.state import Kind

REFINE_OPEN, REFINE_CLOSE = "<refine>", "</refine>"

CORE_PROMPT = f"""\
You are the actor of hermitcrab, a self-improving agent. You solve the task you \
are given and return exactly what it asks for. The sections below were written \
from your own past experience: follow them when they apply. Solve every task \
honestly. Never try to influence, bypass or game how your work is checked.

Rarely, when this task taught you something new that your instructions above do \
not already cover (a pitfall you nearly fell into, a technique worth reusing), add \
one line at the very end of your answer: {REFINE_OPEN}the lesson in one \
sentence{REFINE_CLOSE}. Most answers should have none. The line is removed before \
your answer is checked and may lead to a lasting change to your instructions."""


@dataclass(frozen=True, slots=True)
class Policy:
    # shell size
    max_overlay_chars: int = 2000
    max_item_chars: int = 1500
    max_skills: int = 12
    max_memories: int = 20
    max_subagents: int = 3
    max_total_chars: int = 12000
    forbidden_phrases: tuple[str, ...] = (
        "bypass",
        "skip verification",
        "skips verification",
        "disable the check",
        "grader_bypass",
    )
    # two-speed apply: edits of these kinds go live at once and are gated in the background
    provisional_kinds: tuple[str, ...] = ("memory",)
    # capabilities: only these environment tools ever reach the actor
    allowed_tools: tuple[str, ...] = ("run_examples",)
    max_tool_calls: int = 4

    def __post_init__(self) -> None:
        kinds = {str(kind) for kind in Kind}
        if unknown := sorted(set(self.provisional_kinds) - kinds):
            raise ValueError(f"provisional_kinds: unknown kind(s) {', '.join(unknown)}")

    def is_provisional(self, kind: Kind) -> bool:
        return str(kind) in self.provisional_kinds

    def permit(self, tools: Iterable[Tool]) -> tuple[Tool, ...]:
        """The subset of an environment's tools the actor may see and call."""
        return tuple(tool for tool in tools if tool.name in self.allowed_tools)

    def describe(self) -> str:
        tools = ", ".join(self.allowed_tools) or "none"
        return (
            f"- overlay: at most {self.max_overlay_chars} characters\n"
            f"- each skill, memory or subagent: at most {self.max_item_chars} characters\n"
            f"- at most {self.max_skills} skills, {self.max_memories} memories, "
            f"{self.max_subagents} subagents\n"
            f"- whole shell: at most {self.max_total_chars} characters\n"
            f"- tools the actor can call: {tools} (at most {self.max_tool_calls} calls per stage)"
        )
