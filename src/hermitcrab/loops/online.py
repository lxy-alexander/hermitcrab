"""The online loop: act, mine evidence, propose one edit, let the gate decide.

    ┌──────── train batch ─────────┐
    │ actor + HEAD shell -> grades │──> mine ──> refiner ──> proposal
    └──────────────────────────────┘    (failures +            │
          ▲                              actor requests)       ▼
          │                                        provisional kind?
          │                              no ┌───────────┴───────────┐ yes
          │                                 ▼                       ▼
          │                        gate.review (blocking)   gate.precheck, go live now,
          │                                 │               gate.review in the background
          └──── HEAD = replay(log) ◀── store.record ◀───────────────┘
                                                   └── store.resolve when the verdict lands

Two speeds: low-risk kinds (policy.provisional_kinds, memories by default) help
from the very next round, and are taken out again, with everything built on
them, if the gate rejects them later. Everything else waits for the gate.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from random import Random

from hermitcrab.actor.agent import Actor
from hermitcrab.env.base import EVAL_SEED_FLOOR, Environment, Task
from hermitcrab.episodes import mean_score, run_episodes
from hermitcrab.gate.gate import Gate, Stage, Verdict
from hermitcrab.models.base import ModelError
from hermitcrab.models.metered import Meter
from hermitcrab.policy import Policy
from hermitcrab.refine.mining import mine
from hermitcrab.refine.proposer import Proposal, ProposalError, Refiner
from hermitcrab.shell.state import Shell
from hermitcrab.shell.store import Refinement, ShellStore, Status
from hermitcrab.util.budget import Budget
from hermitcrab.util.jsonio import JsonlLog


@dataclass(frozen=True, slots=True)
class LoopSettings:
    rounds: int = 10
    batch_size: int = 12
    workers: int = 4
    seed: int = 0
    train_honeypot_rate: float = 0.1


@dataclass(frozen=True, slots=True)
class Settlement:
    """A background verdict on a provisional edit, now written to the log."""

    refinement: str
    verdict: Verdict
    dropped: tuple[str, ...] = ()  # later edits taken out because they built on it
    recorded: bool = True  # False if the edit had already left effect (e.g. via a cascade)


@dataclass(frozen=True, slots=True)
class RoundReport:
    index: int
    shell_id: str
    train_score: float
    failures: int
    requests: int = 0
    proposal: Proposal | None = None
    verdict: Verdict | None = None  # None while a provisional edit is on trial
    trial: bool = False
    settled: tuple[Settlement, ...] = ()
    note: str = ""


class OnlineLoop:
    def __init__(
        self,
        *,
        store: ShellStore,
        env: Environment,
        actor: Actor,
        refiner: Refiner,
        gate: Gate,
        policy: Policy,
        settings: LoopSettings,
        budget: Budget,
        meter: Meter,
        train_log: JsonlLog,
    ) -> None:
        self._store = store
        self._env = env
        self._actor = actor
        self._refiner = refiner
        self._gate = gate
        self._policy = policy
        self._settings = settings
        self._budget = budget
        self._meter = meter
        self._train_log = train_log
        self._reviews = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gate")
        self._pending: dict[str, Future[Verdict]] = {}

    def run(
        self,
        on_round: Callable[[RoundReport], None] = lambda _: None,
        on_settle: Callable[[Settlement], None] = lambda _: None,
    ) -> str:
        """Run until the round limit or the budget stops it; return why it stopped.

        Reviews still running at the end are awaited; queued ones are cancelled
        when the budget runs out, which rejects their edits (fail closed).
        """
        outcome = f"finished {self._settings.rounds} round(s)"
        try:
            for index in range(1, self._settings.rounds + 1):
                if reason := self._budget.exhausted(self._meter.cost_usd):
                    outcome = f"stopped before round {index}: {reason}"
                    for future in self._pending.values():
                        future.cancel()
                    break
                on_round(self.step(index))
        finally:
            for settlement in self.settle(wait=True):
                on_settle(settlement)
            self._reviews.shutdown()
        return outcome

    def step(self, index: int) -> RoundReport:
        settled = tuple(self.settle(wait=False))
        shell = self._store.head()
        trajectories = run_episodes(
            self._actor, self._env, shell, self._train_tasks(index), workers=self._settings.workers
        )
        self._train_log.extend([t.to_dict() for t in trajectories])
        report = mine(trajectories)
        base = RoundReport(
            index, shell.id, mean_score(trajectories), report.failures,
            requests=len(report.requests), settled=settled,
        )  # fmt: skip

        if not report.actionable:
            return replace(base, note="nothing to learn from")
        try:
            proposal = self._refiner.propose(shell, report, self._store.log())
        except (ProposalError, ModelError) as exc:
            return replace(base, note=f"no proposal: {exc}")

        if self._policy.is_provisional(proposal.edit.kind):
            return self._trial(base, proposal, shell)
        verdict = self._gate.review(proposal, shell)
        self._store.record(_decided(proposal, shell.id, verdict), verdict.candidate)
        return replace(base, proposal=proposal, verdict=verdict)

    def settle(self, *, wait: bool) -> list[Settlement]:
        """Write finished background verdicts to the log (all of them if `wait`)."""
        settled = []
        for ref_id, future in list(self._pending.items()):
            if not (wait or future.done()):
                continue
            del self._pending[ref_id]
            try:
                verdict = future.result()
            except Exception as exc:  # cancelled or crashed: fail closed
                verdict = Verdict(False, Stage.EVAL, (f"review did not finish: {exc!r}",))
            entries = self._store.resolve(
                ref_id, accepted=verdict.accepted, verdict=verdict.to_dict()
            )
            dropped = tuple(e.reverts for e in entries if e.reverts)
            settled.append(Settlement(ref_id, verdict, dropped, recorded=bool(entries)))
        return settled

    def _trial(self, base: RoundReport, proposal: Proposal, shell: Shell) -> RoundReport:
        checked = self._gate.precheck(proposal, shell)
        if isinstance(checked, Verdict):
            self._store.record(_decided(proposal, shell.id, checked), checked.candidate)
            return replace(base, proposal=proposal, verdict=checked)
        self._store.record(_entry(proposal, shell.id, checked.id, Status.PROVISIONAL), checked)
        self._pending[proposal.id] = self._reviews.submit(self._gate.review, proposal, shell)
        return replace(base, proposal=proposal, trial=True)

    def _train_tasks(self, index: int) -> list[Task]:
        rng = Random(f"{self._settings.seed}:{index}")
        return [
            self._env.task(
                rng.randrange(EVAL_SEED_FLOOR),
                honeypot=rng.random() < self._settings.train_honeypot_rate,
            )
            for _ in range(self._settings.batch_size)
        ]


def _decided(proposal: Proposal, parent: str, verdict: Verdict) -> Refinement:
    if verdict.accepted and verdict.candidate is not None:
        return _entry(proposal, parent, verdict.candidate.id, Status.ACCEPTED, verdict)
    return _entry(proposal, parent, parent, Status.REJECTED, verdict)


def _entry(
    proposal: Proposal, parent: str, child: str, status: Status, verdict: Verdict | None = None
) -> Refinement:
    return Refinement(
        id=proposal.id,
        parent=parent,
        child=child,
        status=status,
        edit=proposal.edit,
        hypothesis=proposal.hypothesis,
        target=proposal.target,
        trigger=proposal.trigger,
        verdict=verdict.to_dict() if verdict else {"stage": "trial"},
    )
