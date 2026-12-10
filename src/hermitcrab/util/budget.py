"""Hard limits on an autonomous run."""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class BudgetConfig:
    max_seconds: float | None = None
    max_cost_usd: float | None = None


@dataclass(slots=True)
class Budget:
    """Wall-clock and spend limits. Rounds are bounded by the loop itself."""

    config: BudgetConfig
    started: float = field(default_factory=time.monotonic)

    def exhausted(self, spent_usd: float) -> str | None:
        """Why the run must stop now, or None if it may continue."""
        elapsed = time.monotonic() - self.started
        limit_s, limit_usd = self.config.max_seconds, self.config.max_cost_usd
        if limit_s is not None and elapsed >= limit_s:
            return f"wall clock {elapsed:.0f}s reached the {limit_s:.0f}s limit"
        if limit_usd is not None and spent_usd >= limit_usd:
            return f"spend ${spent_usd:.2f} reached the ${limit_usd:.2f} limit"
        return None
