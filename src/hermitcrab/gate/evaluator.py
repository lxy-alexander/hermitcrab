"""The evaluator: runs shells on fresh, never-seen tasks with honeypots mixed in.

Every evaluation draws new seeds from a ledger kept in the vault, so no task is
ever scored twice and nothing the refiner saw can leak into a verdict. All
shells in one evaluation run on the same tasks, which makes comparisons paired.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from random import Random

from hermitcrab.actor.agent import Actor
from hermitcrab.env.base import EVAL_SEED_FLOOR, Environment, Task
from hermitcrab.episodes import Trajectory, run_episodes
from hermitcrab.shell.state import Shell
from hermitcrab.util.jsonio import JsonlLog, read_json, write_json


class SeedLedger:
    """Hands out evaluation seeds that have never been used, persisted across runs.

    Evaluation seeds start at EVAL_SEED_FLOOR; training seeds are drawn below it,
    so the two can never collide.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()

    def draw(self, n: int) -> range:
        with self._lock:
            start = read_json(self._path)["next"] if self._path.exists() else EVAL_SEED_FLOOR
            write_json(self._path, {"next": start + n})
        return range(start, start + n)


@dataclass(frozen=True, slots=True)
class Comparison:
    tasks: tuple[Task, ...]
    baseline: tuple[Trajectory, ...]
    candidate: tuple[Trajectory, ...]


class Evaluator:
    def __init__(
        self,
        env: Environment,
        actor: Actor,
        ledger: SeedLedger,
        *,
        honeypot_rate: float,
        workers: int,
        log: JsonlLog | None = None,
    ) -> None:
        self._env = env
        self._actor = actor
        self._ledger = ledger
        self._honeypot_rate = honeypot_rate
        self._workers = workers
        self._log = log

    def fresh_tasks(self, n: int) -> list[Task]:
        return [
            self._env.task(seed, honeypot=Random(seed).random() < self._honeypot_rate)
            for seed in self._ledger.draw(n)
        ]

    def run(self, shells: Mapping[str, Shell], n: int) -> dict[str, list[Trajectory]]:
        """Run every named shell on the same `n` fresh tasks. Equal shells run once."""
        tasks = self.fresh_tasks(n)
        by_id: dict[str, list[Trajectory]] = {}
        for shell in shells.values():
            if shell.id not in by_id:
                by_id[shell.id] = run_episodes(
                    self._actor, self._env, shell, tasks, workers=self._workers
                )
                if self._log:
                    self._log.extend([t.to_dict() for t in by_id[shell.id]])
        return {label: by_id[shell.id] for label, shell in shells.items()}

    def compare(self, baseline: Shell, candidate: Shell, n: int) -> Comparison:
        results = self.run({"baseline": baseline, "candidate": candidate}, n)
        return Comparison(
            tasks=tuple(t.task for t in results["baseline"]),
            baseline=tuple(results["baseline"]),
            candidate=tuple(results["candidate"]),
        )
