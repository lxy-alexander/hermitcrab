"""Turning a shell into prompts. The core prompt comes first and is not editable."""

from __future__ import annotations

from collections.abc import Mapping

from hermitcrab.actor.tools import describe_tools
from hermitcrab.env.base import Task, Tool
from hermitcrab.shell.state import Shell, Subagent


def system_prompt(
    core: str, shell: Shell, subagent: Subagent, task: Task, tools: Mapping[str, Tool]
) -> str:
    sections = [core.strip()]
    if shell.overlay.strip():
        sections.append(_section("Operating notes", shell.overlay))
    sections.append(_section(f"Your role: {subagent.name}", subagent.role))
    if skills := [skill for skill in shell.skills if skill.matches(task.prompt)]:
        body = "\n\n".join(f"### {s.name}\n{s.body.strip()}" for s in skills)
        sections.append(_section("Skills", body))
    if shell.memories:
        body = "\n".join(f"- {m.text.strip()}" for m in shell.memories)
        sections.append(_section("Memory", body))
    if tools:
        sections.append(_section("Tools", describe_tools(tools)))
    return "\n\n".join(sections)


def user_prompt(task: Task, draft: str | None) -> str:
    if draft is None:
        return task.prompt
    return (
        f"{task.prompt}\n\n"
        f"A previous stage produced this answer:\n\n{draft}\n\n"
        "Improve it if needed, then give the complete final answer in the required format."
    )


def _section(title: str, body: str) -> str:
    return f"## {title}\n{body.strip()}"
