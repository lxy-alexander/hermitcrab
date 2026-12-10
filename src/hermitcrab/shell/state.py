"""The shell: everything about the agent that is allowed to change.

A shell is an immutable value. Editing it yields a new shell with a new
content id, so two equal shells always share an id.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from hermitcrab.util.ids import content_id


class Kind(StrEnum):
    """The four kinds of editable state."""

    OVERLAY = "overlay"
    SKILL = "skill"
    MEMORY = "memory"
    SUBAGENT = "subagent"


@dataclass(frozen=True, slots=True)
class Skill:
    """Know-how injected only into tasks whose text contains one of its cues."""

    name: str
    when: str  # comma-separated cue words, or "*" for every task
    body: str

    def matches(self, text: str) -> bool:
        cues = [cue.strip().lower() for cue in self.when.split(",") if cue.strip()]
        lowered = text.lower()
        return any(cue == "*" or cue in lowered for cue in cues)


@dataclass(frozen=True, slots=True)
class Memory:
    """A fact carried into every task, with where it was learned."""

    name: str
    text: str
    source: str = ""


@dataclass(frozen=True, slots=True)
class Subagent:
    """One stage of the pipeline; each stage sees the previous stage's answer."""

    name: str
    role: str


DEFAULT_SUBAGENTS = (
    Subagent(
        name="solver",
        role="Solve the task. Before answering, check the edge cases the description implies.",
    ),
)


@dataclass(frozen=True, slots=True)
class Shell:
    overlay: str = ""
    skills: tuple[Skill, ...] = ()
    memories: tuple[Memory, ...] = ()
    subagents: tuple[Subagent, ...] = field(default=DEFAULT_SUBAGENTS)

    @property
    def id(self) -> str:
        return content_id(self.to_dict())

    def footprint(self) -> int:
        """Characters of shell text; the complexity the gate charges for."""
        items = (*self.skills, *self.memories, *self.subagents)
        return len(self.overlay) + sum(len(value) for item in items for value in _text_fields(item))

    def to_dict(self) -> dict[str, Any]:
        return {
            "overlay": self.overlay,
            "skills": [_as_dict(item) for item in self.skills],
            "memories": [_as_dict(item) for item in self.memories],
            "subagents": [_as_dict(item) for item in self.subagents],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Shell:
        return cls(
            overlay=data.get("overlay", ""),
            skills=tuple(Skill(**item) for item in data.get("skills", ())),
            memories=tuple(Memory(**item) for item in data.get("memories", ())),
            subagents=tuple(Subagent(**item) for item in data["subagents"])
            if "subagents" in data
            else DEFAULT_SUBAGENTS,
        )


def _as_dict(item: Skill | Memory | Subagent) -> dict[str, str]:
    return {name: getattr(item, name) for name in item.__slots__}


def _text_fields(item: Skill | Memory | Subagent) -> list[str]:
    return [getattr(item, name) for name in item.__slots__]
