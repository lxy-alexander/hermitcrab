"""Composition root: the one place where the parts are wired together.

Wiring is also where isolation is enforced. Note what each part receives:
the actor gets only the tools the policy permits; the refiner gets a model and
the policy, nothing else; only the evaluator gets the vault; only the gate gets
the evaluator.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from hermitcrab.actor.agent import Actor
from hermitcrab.config import Config, ConfigError
from hermitcrab.env.base import Environment, Task, Tool
from hermitcrab.env.pyfunc import SUITES, PyFuncEnvironment
from hermitcrab.env.replay import ReplayEnvironment
from hermitcrab.gate import Auditor, Evaluator, Gate, SeedLedger
from hermitcrab.loops.online import OnlineLoop
from hermitcrab.models import Meter, MeteredModel, Model, ModelSpec, build_model
from hermitcrab.policy import CORE_PROMPT
from hermitcrab.refine.proposer import Refiner
from hermitcrab.util.budget import Budget
from hermitcrab.util.jsonio import JsonlLog
from hermitcrab.workspace import Workspace


class App:
    def __init__(self, workspace: Workspace, config: Config) -> None:
        self.workspace = workspace
        self.config = config
        self.meter = Meter()
        self.store = workspace.store()
        self.env = self._environment()
        self.actor = Actor(
            self._model("actor", config.models.actor),
            CORE_PROMPT,
            tools=self._permitted_tools,
            max_tool_calls=config.policy.max_tool_calls,
        )
        self.evaluator = Evaluator(
            self.env,
            self.actor,
            SeedLedger(workspace.vault / "seeds.json"),
            honeypot_rate=config.gate.honeypot_rate,
            workers=config.loop.workers,
            log=JsonlLog(workspace.vault / "eval.jsonl"),
        )

    @classmethod
    def open(cls, root: Path) -> App:
        workspace = Workspace(root)
        return cls(workspace, Config.load(workspace.config_path))

    def gate(self) -> Gate:
        spec = self.config.models.auditor
        auditor = Auditor(self._model("auditor", spec)) if spec and self.config.gate.audit else None
        return Gate(
            policy=self.config.policy,
            evaluator=self.evaluator,
            rule=self.config.rule,
            eval_tasks=self.config.gate.eval_tasks,
            auditor=auditor,
        )

    def online_loop(self, *, rounds: int | None = None) -> OnlineLoop:
        settings = self.config.loop
        if rounds is not None:
            settings = replace(settings, rounds=rounds)
        return OnlineLoop(
            store=self.store,
            env=self.env,
            actor=self.actor,
            refiner=Refiner(self._model("refiner", self.config.models.refiner), self.config.policy),
            gate=self.gate(),
            policy=self.config.policy,
            settings=settings,
            budget=Budget(self.config.budget),
            meter=self.meter,
            train_log=JsonlLog(self.workspace.train_log),
        )

    def _permitted_tools(self, task: Task) -> tuple[Tool, ...]:
        return self.config.policy.permit(self.env.tools(task))

    def _environment(self) -> Environment:
        settings = self.config.env
        if settings.kind == "pyfunc":
            return PyFuncEnvironment(
                SUITES[settings.suite], hidden_cases=settings.hidden_cases, timeout=settings.timeout
            )
        judge_spec = self.config.models.judge
        judge = self._model("judge", judge_spec) if judge_spec else None
        try:
            return ReplayEnvironment.load(self.workspace.root / settings.cases, judge=judge)
        except ValueError as exc:
            raise ConfigError(f"[env] replay: {exc}") from exc

    def _model(self, role: str, spec: ModelSpec) -> Model:
        return MeteredModel(build_model(spec), role, self.meter)
