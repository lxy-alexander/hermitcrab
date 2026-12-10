"""Usage accounting per role (actor, refiner, auditor)."""

from __future__ import annotations

import threading
from collections import defaultdict
from dataclasses import asdict, dataclass

from hermitcrab.models.base import Completion, Model


@dataclass(slots=True)
class Usage:
    calls: int = 0
    seconds: float = 0.0
    cost_usd: float = 0.0
    tokens: int = 0


class Meter:
    """Thread-safe running totals of model usage."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_role: defaultdict[str, Usage] = defaultdict(Usage)

    def record(self, role: str, completion: Completion) -> None:
        with self._lock:
            usage = self._by_role[role]
            usage.calls += 1
            usage.seconds += completion.seconds
            usage.cost_usd += completion.cost_usd or 0.0
            usage.tokens += completion.tokens or 0

    @property
    def cost_usd(self) -> float:
        with self._lock:
            return sum(usage.cost_usd for usage in self._by_role.values())

    def snapshot(self) -> dict[str, dict[str, float]]:
        with self._lock:
            return {role: asdict(usage) for role, usage in sorted(self._by_role.items())}


@dataclass(frozen=True, slots=True)
class MeteredModel:
    """Wraps a model and charges every completion to `role` on `meter`."""

    inner: Model
    role: str
    meter: Meter

    @property
    def name(self) -> str:
        return self.inner.name

    def complete(self, prompt: str, *, system: str = "") -> Completion:
        completion = self.inner.complete(prompt, system=system)
        self.meter.record(self.role, completion)
        return completion
