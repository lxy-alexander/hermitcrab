"""Ablation: how much does each accepted refinement contribute right now?

Runs ROOT, HEAD and HEAD-minus-each-refinement on the same fresh tasks.
This is the experiment that tells self-improvement apart from a strong base model.
"""

from __future__ import annotations

from dataclasses import dataclass

from hermitcrab.episodes import mean_score
from hermitcrab.gate.evaluator import Evaluator
from hermitcrab.shell.state import Shell
from hermitcrab.shell.store import ShellStore


@dataclass(frozen=True, slots=True)
class AblationRow:
    label: str
    shell_id: str
    score: float
    contribution: float | None = None  # HEAD score minus this variant's score
    also_dropped: tuple[str, ...] = ()  # dependents removed along with the refinement


def ablate(store: ShellStore, evaluator: Evaluator, *, tasks: int) -> list[AblationRow]:
    variants: dict[str, Shell] = {"head": store.head(), "root": store.root_shell()}
    dropped: dict[str, tuple[str, ...]] = {}
    for refinement in store.active():
        label = f"-{refinement.id}"
        variants[label], dropped[label] = store.without(refinement.id)

    results = evaluator.run(variants, tasks)
    head = mean_score(results["head"])
    rows = []
    for label, shell in variants.items():
        score = mean_score(results[label])
        rows.append(
            AblationRow(
                label=label,
                shell_id=shell.id,
                score=score,
                contribution=None if label == "head" else head - score,
                also_dropped=dropped.get(label, ()),
            )
        )
    return rows
