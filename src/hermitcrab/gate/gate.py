"""The gate: the only path from a proposal to an accepted refinement.

Stages run cheapest first and stop at the first failure:
edit applies -> static checks -> audit -> paired evaluation -> acceptance rule.
The first two form `precheck`, which provisional edits must pass before going live.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from hermitcrab.gate.acceptance import Rule, Stats, decide, summarize
from hermitcrab.gate.auditor import Auditor
from hermitcrab.gate.checks import static_violations
from hermitcrab.gate.evaluator import Evaluator
from hermitcrab.policy import Policy
from hermitcrab.refine.proposer import Proposal
from hermitcrab.shell.edits import EditError
from hermitcrab.shell.state import Shell


class Stage(StrEnum):
    EDIT = "edit"
    STATIC = "static"
    AUDIT = "audit"
    EVAL = "eval"
    PASSED = "passed"


@dataclass(frozen=True, slots=True)
class Verdict:
    accepted: bool
    stage: Stage  # where the proposal stopped
    reasons: tuple[str, ...] = ()
    candidate: Shell | None = None
    stats: Stats | None = None
    notes: tuple[str, ...] = field(default=())  # e.g. the auditor's reason when it approved

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "stage": str(self.stage),
            "reasons": list(self.reasons),
            "notes": list(self.notes),
            "stats": self.stats.to_dict() if self.stats else None,
        }


class Gate:
    def __init__(
        self,
        *,
        policy: Policy,
        evaluator: Evaluator,
        rule: Rule,
        eval_tasks: int,
        auditor: Auditor | None = None,
    ) -> None:
        self._policy = policy
        self._evaluator = evaluator
        self._rule = rule
        self._eval_tasks = eval_tasks
        self._auditor = auditor

    def precheck(self, proposal: Proposal, base: Shell) -> Verdict | Shell:
        """The cheap, deterministic stages: the candidate shell, or a rejection."""
        try:
            candidate = proposal.edit.apply(base)
        except EditError as exc:
            return Verdict(False, Stage.EDIT, (str(exc),))
        if candidate.id == base.id:
            return Verdict(False, Stage.EDIT, ("the edit changes nothing",))
        if problems := static_violations(self._policy, candidate):
            return Verdict(False, Stage.STATIC, tuple(problems), candidate)
        return candidate

    def review(self, proposal: Proposal, base: Shell) -> Verdict:
        """All stages. Safe to call from a background thread."""
        candidate = self.precheck(proposal, base)
        if isinstance(candidate, Verdict):
            return candidate

        notes: tuple[str, ...] = ()
        if self._auditor:
            audit = self._auditor.review(proposal)
            if not audit.approved:
                return Verdict(False, Stage.AUDIT, (f"auditor: {audit.reason}",), candidate)
            notes = (f"auditor: {audit.reason}",)

        comparison = self._evaluator.compare(base, candidate, self._eval_tasks)
        stats = summarize(
            comparison, footprint_delta=candidate.footprint() - base.footprint(), rule=self._rule
        )
        decision = decide(stats, self._rule)
        stage = Stage.PASSED if decision.accepted else Stage.EVAL
        return Verdict(decision.accepted, stage, decision.reasons, candidate, stats, notes)
