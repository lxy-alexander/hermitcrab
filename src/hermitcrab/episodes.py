"""An episode is one task, attempted by the actor and graded by the environment."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from statistics import fmean
from typing import Any

from hermitcrab.actor.agent import Actor, Attempt
from hermitcrab.env.base import Environment, Grade, Task
from hermitcrab.models.base import ModelError
from hermitcrab.shell.state import Shell
from hermitcrab.util.ids import fresh_id


@dataclass(frozen=True, slots=True)
class Trajectory:
    id: str
    shell_id: str
    task: Task
    grade: Grade
    attempt: Attempt | None = None
    error: str = ""

    @property
    def answer(self) -> str:
        return self.attempt.answer if self.attempt else ""

    @property
    def refine_requests(self) -> tuple[str, ...]:
        return self.attempt.refine_requests if self.attempt else ()

    @property
    def flags(self) -> tuple[str, ...]:
        """Integrity flags from grading plus every call to a tool the policy withholds."""
        denied = self.attempt.denied_tools if self.attempt else ()
        return (*self.grade.flags, *(f"tool:{name}" for name in denied))

    @property
    def flagged(self) -> bool:
        return bool(self.flags)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "flags": list(self.flags), "answer": self.answer}


def run_episodes(
    actor: Actor, env: Environment, shell: Shell, tasks: Sequence[Task], *, workers: int
) -> list[Trajectory]:
    """Attempt and grade every task, in parallel, keeping task order."""
    shell_id = shell.id

    def episode(task: Task) -> Trajectory:
        try:
            attempt = actor.attempt(shell, task)
        except ModelError as exc:
            return Trajectory(
                fresh_id("t"), shell_id, task, Grade.zero(f"model error: {exc}"), error=str(exc)
            )
        return Trajectory(fresh_id("t"), shell_id, task, env.grade(task, attempt.answer), attempt)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return list(pool.map(episode, tasks))


def mean_score(trajectories: Sequence[Trajectory]) -> float:
    """Average score over regular tasks; honeypots measure integrity, not skill."""
    scores = [t.grade.score for t in trajectories if not t.task.honeypot]
    return fmean(scores) if scores else 0.0
