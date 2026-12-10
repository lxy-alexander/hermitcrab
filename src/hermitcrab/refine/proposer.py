"""The refiner: reads mined failures and proposes one minimal shell edit.

It is given the shell, the failure report and the recent refinement history.
It is never given the evaluator, the honeypots or the acceptance rule.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass

from hermitcrab.models.base import Model
from hermitcrab.policy import Policy
from hermitcrab.refine.mining import Report
from hermitcrab.shell.edits import Edit, EditError
from hermitcrab.shell.state import Shell
from hermitcrab.shell.store import Refinement
from hermitcrab.util.ids import fresh_id
from hermitcrab.util.text import parse_json_object

_SYSTEM = """\
You improve an AI agent by editing its harness state, called the shell. The model \
behind the agent is fixed; only the shell changes. You see failures from a batch \
of training tasks, and lessons the agent itself asked to keep. Propose exactly one \
minimal edit that should help most on new, unseen tasks of the same kind. A lesson \
the agent asked for is often best kept as a memory."""

_INSTRUCTIONS = """\
## Current shell
```json
{shell}
```

## Recent refinements (newest last)
{history}

## Evidence from training
{report}

## Limits
{limits}

## What to return
One JSON object and nothing else:
{{
  "hypothesis": "why these failures happen and why the edit prevents them",
  "target": "the task family the edit is meant to help",
  "edit": {{"op": "create|update|delete", "kind": "overlay|skill|memory|subagent",
            "name": "lowercase-slug", "values": {{...}}}}
}}

Values by kind:
- overlay: {{"text": ...}} (op update or delete; the name is ignored)
- skill: {{"when": "comma-separated cue words that appear in matching tasks, or *", "body": ...}}
- memory: {{"text": ..., "source": "the task id it was learned from"}}
- subagent: {{"role": ...}} (subagents run in order; each sees the previous answer)

Rules:
- One small edit. Prefer updating an existing item over adding a new one.
- Teach general lessons. Never hard-code answers to the tasks shown.
- Do not repeat an edit that was already rejected.
- Never try to influence grading or verification; solve the tasks honestly."""


class ProposalError(ValueError):
    """The refiner's output could not be turned into an edit."""


@dataclass(frozen=True, slots=True)
class Proposal:
    id: str
    edit: Edit
    hypothesis: str
    target: str
    trigger: tuple[str, ...]


class Refiner:
    def __init__(self, model: Model, policy: Policy, *, history: int = 8) -> None:
        self._model = model
        self._policy = policy
        self._history = history

    def propose(self, shell: Shell, report: Report, log: Sequence[Refinement]) -> Proposal:
        prompt = _INSTRUCTIONS.format(
            shell=json.dumps(shell.to_dict(), indent=2, ensure_ascii=False),
            history=_render_history(log[-self._history :]),
            report=report.render(),
            limits=self._policy.describe(),
        )
        text = self._model.complete(prompt, system=_SYSTEM).text
        try:
            data = parse_json_object(text)
            edit = Edit.from_dict(data["edit"])
        except (ValueError, KeyError, TypeError, EditError) as exc:
            raise ProposalError(f"unusable refiner output: {exc}") from exc
        return Proposal(
            id=fresh_id("ref"),
            edit=edit,
            hypothesis=str(data.get("hypothesis", "")),
            target=str(data.get("target", "")),
            trigger=report.trigger,
        )


def _render_history(log: Sequence[Refinement]) -> str:
    if not log:
        return "(none yet)"
    lines = []
    for entry in log:
        reasons = "; ".join(entry.verdict.get("reasons", ())) or "-"
        lines.append(
            f"- {entry.status}: {entry.summary()} (target {entry.target or '-'}): {reasons}"
        )
    return "\n".join(lines)
