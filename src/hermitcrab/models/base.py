"""The one interface every model backend implements."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


class ModelError(RuntimeError):
    """A model call failed: missing binary, timeout, non-zero exit, bad output."""


@dataclass(frozen=True, slots=True)
class Completion:
    text: str
    model: str
    seconds: float
    cost_usd: float | None = None
    tokens: int | None = None


@runtime_checkable
class Model(Protocol):
    """Text in, text out. Backends must be safe to call from several threads."""

    @property
    def name(self) -> str: ...

    def complete(self, prompt: str, *, system: str = "") -> Completion: ...
