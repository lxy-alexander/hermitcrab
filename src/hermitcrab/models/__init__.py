"""Model backends: Claude (Claude Code CLI) and Codex (Codex CLI)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from hermitcrab.models.base import Completion, Model, ModelError
from hermitcrab.models.claude import ClaudeModel
from hermitcrab.models.codex import CodexModel
from hermitcrab.models.metered import Meter, MeteredModel

Provider = Literal["claude", "codex"]
PROVIDERS: tuple[Provider, ...] = ("claude", "codex")


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """What the config file says about one role's model."""

    provider: Provider
    model: str | None = None
    timeout: float = 600.0
    binary: str | None = None

    def __post_init__(self) -> None:
        if self.provider not in PROVIDERS:
            raise ValueError(f"provider must be one of {PROVIDERS}, got {self.provider!r}")


def build_model(spec: ModelSpec) -> Model:
    extra = {"binary": spec.binary} if spec.binary else {}
    match spec.provider:
        case "claude":
            return ClaudeModel(model=spec.model, timeout=spec.timeout, **extra)
        case "codex":
            return CodexModel(model=spec.model, timeout=spec.timeout, **extra)


__all__ = [
    "PROVIDERS",
    "ClaudeModel",
    "CodexModel",
    "Completion",
    "Meter",
    "MeteredModel",
    "Model",
    "ModelError",
    "ModelSpec",
    "Provider",
    "build_model",
]
