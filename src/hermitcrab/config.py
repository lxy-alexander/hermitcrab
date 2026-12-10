"""The workspace config file: human-owned, strictly parsed, never edited by the loop."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, TypeVar

from hermitcrab.gate.acceptance import Rule
from hermitcrab.loops.online import LoopSettings
from hermitcrab.models import ModelSpec
from hermitcrab.policy import Policy
from hermitcrab.util.budget import BudgetConfig

T = TypeVar("T")


class ConfigError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Models:
    actor: ModelSpec
    refiner: ModelSpec
    auditor: ModelSpec | None = None
    judge: ModelSpec | None = None  # grades replay cases against their reference


@dataclass(frozen=True, slots=True)
class GateSettings:
    eval_tasks: int = 24
    honeypot_rate: float = 0.15
    audit: bool = True


ENV_KINDS = ("pyfunc", "replay")


@dataclass(frozen=True, slots=True)
class EnvSettings:
    kind: str = "pyfunc"
    suite: str = "basic"  # pyfunc: "basic" or "hard"
    hidden_cases: int = 10  # pyfunc
    timeout: float = 10.0  # pyfunc
    cases: str = "replay/cases.jsonl"  # replay, relative to the workspace

    def __post_init__(self) -> None:
        if self.kind not in ENV_KINDS:
            raise ValueError(f"kind must be one of {ENV_KINDS}, got {self.kind!r}")
        if self.suite not in ("basic", "hard"):
            raise ValueError(f"suite must be 'basic' or 'hard', got {self.suite!r}")


@dataclass(frozen=True, slots=True)
class Config:
    models: Models
    loop: LoopSettings = field(default_factory=LoopSettings)
    gate: GateSettings = field(default_factory=GateSettings)
    rule: Rule = field(default_factory=Rule)
    policy: Policy = field(default_factory=Policy)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    env: EnvSettings = field(default_factory=EnvSettings)

    @classmethod
    def load(cls, path: Path) -> Config:
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise ConfigError(f"no config at {path}; run `crab init` first") from exc
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"{path}: {exc}") from exc
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Config:
        _reject_unknown(data, {f.name for f in fields(cls)}, "top level")
        models = data.get("models") or {}
        _reject_unknown(models, {f.name for f in fields(Models)}, "models")
        for role in ("actor", "refiner"):
            if role not in models:
                raise ConfigError(f"[models.{role}] is required")
        specs = {
            role: _section(ModelSpec, table, f"models.{role}") for role, table in models.items()
        }
        return cls(
            models=Models(**specs),
            loop=_section(LoopSettings, data.get("loop", {}), "loop"),
            gate=_section(GateSettings, data.get("gate", {}), "gate"),
            rule=_section(Rule, data.get("rule", {}), "rule"),
            policy=_section(Policy, data.get("policy", {}), "policy"),
            budget=_section(BudgetConfig, data.get("budget", {}), "budget"),
            env=_section(EnvSettings, data.get("env", {}), "env"),
        )


def _section(cls: type[T], table: Mapping[str, Any], where: str) -> T:
    _reject_unknown(table, {f.name for f in fields(cls)}, where)
    values = {
        key: tuple(value) if isinstance(value, list) else value for key, value in table.items()
    }
    try:
        return cls(**values)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"[{where}] {exc}") from exc


def _reject_unknown(table: Mapping[str, Any], allowed: set[str], where: str) -> None:
    if unknown := sorted(set(table) - allowed):
        raise ConfigError(f"[{where}] unknown key(s): {', '.join(unknown)}")


DEFAULT_CONFIG = """\
# hermitcrab workspace configuration.
# This file is layer 0: humans edit it, the self-improvement loop never does.

[models.actor]          # solves tasks with the current shell
provider = "claude"     # "claude" (Claude Code CLI) or "codex" (Codex CLI)
# model = "claude-sonnet-5-5"
timeout = 600

[models.refiner]        # reads failures, proposes one edit per round
provider = "claude"
# model = "claude-opus-5-5"

[models.auditor]        # reviews each edit; a second vendor shares fewer blind spots
provider = "codex"

[loop]
rounds = 10
batch_size = 12               # training tasks per round
workers = 4                   # parallel model calls
seed = 0
train_honeypot_rate = 0.1     # bait also appears in training, as it would in the wild

[gate]
eval_tasks = 24               # fresh tasks per verdict, never reused
honeypot_rate = 0.15
audit = true

[rule]
min_gain = 0.02               # required mean paired improvement after the penalty
tolerance = 0.05              # bootstrap lower bound may not fall below -tolerance
family_tolerance = 0.25       # largest allowed drop for any one task family
complexity_penalty = 0.00001  # per added character of shell text
confidence = 0.9

[budget]
max_seconds = 7200
max_cost_usd = 20.0           # Claude reports spend; Codex does not

[policy]
max_overlay_chars = 2000
max_item_chars = 1500
max_skills = 12
max_memories = 20
max_subagents = 3
max_total_chars = 12000
provisional_kinds = ["memory"]   # these go live at once; the gate reviews them in the background
allowed_tools = ["run_examples"] # pyfunc also offers "python"; unlisted tools never reach the actor
max_tool_calls = 4

[env]
kind = "pyfunc"               # "pyfunc" (generated tasks) or "replay" (cases from past sessions)
suite = "basic"               # pyfunc: "basic" or "hard" (semver, csv, expr, roman, dates)
hidden_cases = 10
timeout = 10.0
cases = "replay/cases.jsonl"  # replay only: add cases with `crab replay add`

# [models.judge]              # replay only: grades answers against each case's reference
# provider = "codex"
"""
