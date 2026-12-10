"""Weakness mining: group training failures into evidence a refiner can act on."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from hermitcrab.episodes import Trajectory
from hermitcrab.util.text import clip


@dataclass(frozen=True, slots=True)
class Weakness:
    family: str
    failures: int
    total: int
    examples: tuple[Trajectory, ...]

    @property
    def rate(self) -> float:
        return self.failures / self.total


@dataclass(frozen=True, slots=True)
class Request:
    """A lesson the actor itself asked to keep, with the task it came from."""

    trajectory: str
    family: str
    text: str


@dataclass(frozen=True, slots=True)
class Report:
    weaknesses: tuple[Weakness, ...]
    total: int
    requests: tuple[Request, ...] = ()

    @property
    def actionable(self) -> bool:
        return bool(self.weaknesses or self.requests)

    @property
    def failures(self) -> int:
        return sum(w.failures for w in self.weaknesses)

    @property
    def trigger(self) -> tuple[str, ...]:
        """Ids of the trajectories this report cites as evidence."""
        cited = [t.id for w in self.weaknesses for t in w.examples]
        cited += [r.trajectory for r in self.requests]
        return tuple(dict.fromkeys(cited))

    def render(self, *, answer_chars: int = 1200) -> str:
        blocks = [f"{self.failures} of {self.total} training tasks failed."]
        for weakness in self.weaknesses:
            blocks.append(
                f"### family: {weakness.family} ({weakness.failures}/{weakness.total} failed)"
            )
            for t in weakness.examples:
                blocks.append(
                    f"Task {t.task.id}:\n{t.task.prompt}\n\n"
                    f"Answer given:\n{clip(t.answer or '(none)', answer_chars)}\n\n"
                    f"What went wrong: {t.grade.feedback or t.error or 'unknown'}"
                )
        if self.requests:
            blocks.append("### Lessons the actor asked to keep")
            blocks += [f"- ({r.family}, task {r.trajectory}) {r.text}" for r in self.requests]
        return "\n\n".join(blocks)


def mine(
    trajectories: Sequence[Trajectory], *, examples_per_family: int = 2, max_requests: int = 5
) -> Report:
    by_family: defaultdict[str, list[Trajectory]] = defaultdict(list)
    for t in trajectories:
        by_family[t.task.family].append(t)

    weaknesses = []
    for family, group in by_family.items():
        failed = [t for t in group if not t.grade.passed]
        if failed:
            weaknesses.append(
                Weakness(family, len(failed), len(group), tuple(failed[:examples_per_family]))
            )
    weaknesses.sort(key=lambda w: (w.failures, w.rate), reverse=True)

    requests = [
        Request(t.id, t.task.family, clip(text, 400))
        for t in trajectories
        for text in t.refine_requests
    ]
    return Report(tuple(weaknesses), len(trajectories), tuple(requests[:max_requests]))
