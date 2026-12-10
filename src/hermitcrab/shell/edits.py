"""Edits: the only way a shell changes. One edit is one create, update or delete."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import MISSING, dataclass, field, fields, replace
from enum import StrEnum
from typing import Any

from hermitcrab.shell.state import Kind, Memory, Shell, Skill, Subagent

Item = Skill | Memory | Subagent

_COLLECTIONS: dict[Kind, tuple[str, type[Item]]] = {
    Kind.SKILL: ("skills", Skill),
    Kind.MEMORY: ("memories", Memory),
    Kind.SUBAGENT: ("subagents", Subagent),
}
_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")


class Op(StrEnum):
    CREATE = "create"
    UPDATE = "update"
    DELETE = "delete"


class EditError(ValueError):
    """The edit does not fit the shell it is applied to."""


@dataclass(frozen=True, slots=True)
class Edit:
    op: Op
    kind: Kind
    name: str = ""
    values: Mapping[str, str] = field(default_factory=dict)

    def apply(self, shell: Shell) -> Shell:
        if self.kind is Kind.OVERLAY:
            return self._apply_overlay(shell)
        if not _NAME.fullmatch(self.name):
            raise EditError(f"invalid {self.kind} name {self.name!r}: use lowercase slugs")

        attr, cls = _COLLECTIONS[self.kind]
        items: tuple[Item, ...] = getattr(shell, attr)
        index = next((i for i, item in enumerate(items) if item.name == self.name), None)

        match self.op:
            case Op.CREATE:
                if index is not None:
                    raise EditError(f"{self.kind} {self.name!r} already exists")
                updated = (*items, self._build(cls, base={}))
            case Op.UPDATE:
                if index is None:
                    raise EditError(f"no {self.kind} named {self.name!r}")
                item = self._build(cls, base=_fields_of(items[index]))
                updated = (*items[:index], item, *items[index + 1 :])
            case Op.DELETE:
                if index is None:
                    raise EditError(f"no {self.kind} named {self.name!r}")
                updated = (*items[:index], *items[index + 1 :])

        if self.kind is Kind.SUBAGENT and not updated:
            raise EditError("a shell needs at least one subagent")
        return replace(shell, **{attr: updated})

    def describe(self) -> str:
        target = "overlay" if self.kind is Kind.OVERLAY else f"{self.kind} {self.name!r}"
        return f"{self.op} {target}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "op": str(self.op),
            "kind": str(self.kind),
            "name": self.name,
            "values": dict(self.values),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Edit:
        try:
            op, kind = Op(data["op"]), Kind(data["kind"])
        except (KeyError, ValueError) as exc:
            raise EditError(f"edit needs a valid op and kind: {exc}") from exc
        values = data.get("values") or {}
        if not isinstance(values, Mapping) or not all(isinstance(v, str) for v in values.values()):
            raise EditError("edit values must be an object of strings")
        return cls(op=op, kind=kind, name=str(data.get("name", "")), values=dict(values))

    def _apply_overlay(self, shell: Shell) -> Shell:
        match self.op:
            case Op.DELETE:
                return replace(shell, overlay="")
            case Op.CREATE | Op.UPDATE:
                if set(self.values) != {"text"}:
                    raise EditError('an overlay edit takes exactly one value: "text"')
                return replace(shell, overlay=self.values["text"])

    def _build(self, cls: type[Item], *, base: Mapping[str, str]) -> Item:
        allowed = {f.name for f in fields(cls)} - {"name"}
        if unknown := set(self.values) - allowed:
            raise EditError(f"unknown {self.kind} field(s): {', '.join(sorted(unknown))}")
        merged = {**base, **self.values, "name": self.name}
        required = {
            f.name for f in fields(cls) if f.default is MISSING and f.default_factory is MISSING
        }
        if missing := sorted(key for key in required if not merged.get(key)):
            raise EditError(f"{self.kind} {self.name!r} is missing: {', '.join(missing)}")
        return cls(**merged)


def _fields_of(item: Item) -> dict[str, str]:
    return {f.name: getattr(item, f.name) for f in fields(item)}
