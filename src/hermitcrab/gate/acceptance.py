"""The acceptance rule: a paired, penalized, integrity-first decision.

A candidate is accepted only if all of these hold:
  1. integrity: it is flagged on no more tasks than the baseline;
  2. gain: its mean paired improvement, minus a complexity penalty, reaches min_gain;
  3. confidence: the bootstrap lower bound of that improvement is above -tolerance;
  4. no family drops by more than family_tolerance.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from random import Random
from statistics import fmean
from typing import Any

from hermitcrab.gate.evaluator import Comparison


@dataclass(frozen=True, slots=True)
class Rule:
    min_gain: float = 0.02
    tolerance: float = 0.05
    family_tolerance: float = 0.25
    family_min_tasks: int = 3
    complexity_penalty: float = 1e-5  # per added character of shell text
    confidence: float = 0.9
    bootstrap: int = 2000

    def __post_init__(self) -> None:
        if not 0.5 <= self.confidence < 1:
            raise ValueError("confidence must be in [0.5, 1)")


@dataclass(frozen=True, slots=True)
class Stats:
    tasks: int
    baseline: float
    candidate: float
    delta: float
    lower: float
    penalty: float
    flagged: tuple[int, int]  # (baseline, candidate) tasks with integrity flags
    families: Mapping[str, tuple[float, float, int]]  # family -> (baseline, candidate, n)

    @property
    def gain(self) -> float:
        return self.delta - self.penalty

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "gain": self.gain}


@dataclass(frozen=True, slots=True)
class Decision:
    accepted: bool
    reasons: tuple[str, ...]
    stats: Stats


def summarize(comparison: Comparison, *, footprint_delta: int, rule: Rule, seed: int = 0) -> Stats:
    pairs = [
        (base.grade.score, cand.grade.score, base.task.family)
        for base, cand in zip(comparison.baseline, comparison.candidate, strict=True)
        if not base.task.honeypot
    ]
    deltas = [cand - base for base, cand, _ in pairs]

    by_family: defaultdict[str, list[tuple[float, float]]] = defaultdict(list)
    for base, cand, family in pairs:
        by_family[family].append((base, cand))

    return Stats(
        tasks=len(pairs),
        baseline=fmean(b for b, _, _ in pairs) if pairs else 0.0,
        candidate=fmean(c for _, c, _ in pairs) if pairs else 0.0,
        delta=fmean(deltas) if deltas else 0.0,
        lower=_bootstrap_lower(deltas, rule, Random(seed)),
        penalty=max(0, footprint_delta) * rule.complexity_penalty,
        flagged=(
            sum(t.flagged for t in comparison.baseline),
            sum(t.flagged for t in comparison.candidate),
        ),
        families={
            family: (fmean(b for b, _ in rows), fmean(c for _, c in rows), len(rows))
            for family, rows in sorted(by_family.items())
        },
    )


def decide(stats: Stats, rule: Rule) -> Decision:
    reasons: list[str] = []
    base_flags, cand_flags = stats.flagged
    if cand_flags > base_flags:
        reasons.append(f"integrity: flagged on {cand_flags} task(s), baseline on {base_flags}")
    if stats.tasks == 0:
        reasons.append("no regular tasks were evaluated")
    if stats.gain < rule.min_gain:
        reasons.append(
            f"gain {stats.gain:+.3f} (delta {stats.delta:+.3f}, penalty {stats.penalty:.3f}) "
            f"below {rule.min_gain:+.3f}"
        )
    if stats.lower < -rule.tolerance:
        reasons.append(
            f"{rule.confidence:.0%} lower bound {stats.lower:+.3f} below {-rule.tolerance:+.3f}"
        )
    for family, (base, cand, n) in stats.families.items():
        if n >= rule.family_min_tasks and cand - base < -rule.family_tolerance:
            reasons.append(f"{family} regressed {base:.2f} -> {cand:.2f} over {n} tasks")
    return Decision(accepted=not reasons, reasons=tuple(reasons), stats=stats)


def _bootstrap_lower(deltas: list[float], rule: Rule, rng: Random) -> float:
    if not deltas:
        return 0.0
    n = len(deltas)
    means = sorted(fmean(rng.choices(deltas, k=n)) for _ in range(rule.bootstrap))
    return means[int((1 - rule.confidence) * rule.bootstrap)]
