"""Versioned shell storage.

Layout of a store directory:

    objects/<shell-id>.json   every shell ever seen, content-addressed
    ROOT                      id of the shell the agent started with
    refinements.jsonl         append-only log of every proposal and its fate

The current shell (HEAD) is never stored as mutable state. It is derived by
replaying the edits currently in effect on top of ROOT, so the log is the
single source of truth. A log entry is one of:

    edit       a proposal: accepted, rejected, or provisional (live, gate pending)
    resolve    the gate's later verdict on a provisional edit: confirm or reject
    revert     undo an edit in effect, by id
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from hermitcrab.shell.edits import Edit, EditError
from hermitcrab.shell.state import Shell
from hermitcrab.util.ids import fresh_id
from hermitcrab.util.jsonio import JsonlLog, read_json, write_json


class Status(StrEnum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    PROVISIONAL = "provisional"


class StoreError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class Refinement:
    """One log entry. See the module docstring for the three kinds."""

    id: str
    parent: str  # HEAD before this entry
    child: str  # HEAD after this entry (equals parent when nothing changed)
    status: Status
    edit: Edit | None = None
    reverts: str | None = None
    resolves: str | None = None
    hypothesis: str = ""
    target: str = ""
    trigger: tuple[str, ...] = ()
    verdict: Mapping[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def summary(self) -> str:
        if self.reverts:
            return f"revert {self.reverts}"
        if self.resolves:
            verb = "confirm" if self.status is Status.ACCEPTED else "reject"
            return f"{verb} {self.resolves}"
        return self.edit.describe() if self.edit else "(no edit)"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "parent": self.parent,
            "child": self.child,
            "status": str(self.status),
            "edit": self.edit.to_dict() if self.edit else None,
            "reverts": self.reverts,
            "resolves": self.resolves,
            "hypothesis": self.hypothesis,
            "target": self.target,
            "trigger": list(self.trigger),
            "verdict": dict(self.verdict),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Refinement:
        return cls(
            id=data["id"],
            parent=data["parent"],
            child=data["child"],
            status=Status(data["status"]),
            edit=Edit.from_dict(data["edit"]) if data.get("edit") else None,
            reverts=data.get("reverts"),
            resolves=data.get("resolves"),
            hypothesis=data.get("hypothesis", ""),
            target=data.get("target", ""),
            trigger=tuple(data.get("trigger", ())),
            verdict=data.get("verdict", {}),
            created_at=data.get("created_at", 0.0),
        )


@dataclass(frozen=True, slots=True)
class _View:
    """The log, read once and indexed."""

    entries: list[Refinement]
    reverted: set[str]
    resolutions: dict[str, Status]

    @classmethod
    def of(cls, entries: list[Refinement]) -> _View:
        return cls(
            entries=entries,
            reverted={e.reverts for e in entries if e.reverts},
            resolutions={e.resolves: e.status for e in entries if e.resolves},
        )

    def in_effect(self, entry: Refinement) -> bool:
        return (
            entry.edit is not None
            and entry.status in (Status.ACCEPTED, Status.PROVISIONAL)
            and entry.id not in self.reverted
            and self.resolutions.get(entry.id) is not Status.REJECTED
        )

    def state(self, entry: Refinement) -> str:
        """Human-readable fate of an edit entry."""
        if entry.id in self.reverted:
            return "reverted"
        resolution = self.resolutions.get(entry.id)
        if entry.status is Status.PROVISIONAL:
            return {None: "trial", Status.ACCEPTED: "active", Status.REJECTED: "rejected"}[
                resolution
            ]
        return "active" if entry.status is Status.ACCEPTED and entry.edit else str(entry.status)


class ShellStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self._objects = root / "objects"
        self._root_file = root / "ROOT"
        self._log = JsonlLog(root / "refinements.jsonl")
        if not self._root_file.exists():
            raise StoreError(f"no shell store at {root}; run `crab init` first")

    @classmethod
    def create(cls, root: Path, shell: Shell) -> ShellStore:
        if (root / "ROOT").exists():
            raise StoreError(f"a shell store already exists at {root}")
        root.mkdir(parents=True, exist_ok=True)
        write_json(root / "objects" / f"{shell.id}.json", shell.to_dict())
        (root / "ROOT").write_text(shell.id + "\n", encoding="utf-8")
        return cls(root)

    # -- objects ---------------------------------------------------------------

    def put(self, shell: Shell) -> str:
        path = self._objects / f"{shell.id}.json"
        if not path.exists():
            write_json(path, shell.to_dict())
        return shell.id

    def get(self, shell_id: str) -> Shell:
        path = self._objects / f"{shell_id}.json"
        if not path.exists():
            raise StoreError(f"unknown shell {shell_id}")
        return Shell.from_dict(read_json(path))

    @property
    def root_id(self) -> str:
        return self._root_file.read_text(encoding="utf-8").strip()

    def root_shell(self) -> Shell:
        return self.get(self.root_id)

    # -- log -------------------------------------------------------------------

    def log(self) -> list[Refinement]:
        return [Refinement.from_dict(entry) for entry in self._log]

    def find(self, refinement_id: str) -> Refinement:
        for entry in self.log():
            if entry.id == refinement_id:
                return entry
        raise StoreError(f"unknown refinement {refinement_id}")

    def record(self, refinement: Refinement, candidate: Shell | None = None) -> None:
        if candidate is not None:
            self.put(candidate)
        self._log.append(refinement.to_dict())

    def active(self) -> list[Refinement]:
        """Edits currently in effect, provisional ones included, oldest first."""
        view = _View.of(self.log())
        return [entry for entry in view.entries if view.in_effect(entry)]

    def pending(self) -> list[Refinement]:
        """Provisional edits still waiting for the gate."""
        view = _View.of(self.log())
        return [
            e
            for e in view.entries
            if e.status is Status.PROVISIONAL and e.id not in view.resolutions and view.in_effect(e)
        ]

    def states(self) -> dict[str, str]:
        """Fate of every edit entry: active, trial, rejected or reverted."""
        view = _View.of(self.log())
        return {entry.id: view.state(entry) for entry in view.entries if entry.edit}

    # -- derived shells ----------------------------------------------------------

    def head(self) -> Shell:
        return self.replay(self.active())

    def replay(self, refinements: Iterable[Refinement]) -> Shell:
        """ROOT with the given edits applied in order; fails loudly on a broken chain."""
        shell = self.root_shell()
        for entry in refinements:
            assert entry.edit is not None
            try:
                shell = entry.edit.apply(shell)
            except EditError as exc:
                raise StoreError(f"replay failed at {entry.id}: {exc}") from exc
        return shell

    def without(self, refinement_id: str) -> tuple[Shell, tuple[str, ...]]:
        """HEAD minus one refinement, also dropping later edits that depended on it.

        Returns the shell and the ids of the dependents that had to go too.
        """
        shell, dropped = self.root_shell(), []
        for entry in self.active():
            if entry.id == refinement_id:
                continue
            assert entry.edit is not None
            try:
                shell = entry.edit.apply(shell)
            except EditError:
                dropped.append(entry.id)
        return shell, tuple(dropped)

    # -- changing what is in effect --------------------------------------------------

    def revert(self, refinement_id: str, *, reason: str = "") -> Refinement:
        """Undo one edit in effect, by id. Refuses if later edits depend on it."""
        self.find(refinement_id)
        if refinement_id not in {entry.id for entry in self.active()}:
            raise StoreError(f"{refinement_id} is not in effect")
        before = self.head()
        after, dependents = self.without(refinement_id)
        if dependents:
            raise StoreError(f"revert these first, they build on it: {', '.join(dependents)}")
        entry = Refinement(
            fresh_id("rev"), before.id, after.id, Status.ACCEPTED,
            reverts=refinement_id, hypothesis=reason,
        )  # fmt: skip
        self.record(entry, after)
        return entry

    def resolve(
        self, refinement_id: str, *, accepted: bool, verdict: Mapping[str, Any]
    ) -> list[Refinement]:
        """Record the gate's verdict on a provisional edit.

        A rejection takes the edit out of effect together with every later edit
        that built on it. Returns the entries written; none if the edit was
        already resolved or reverted in the meantime.
        """
        if refinement_id not in {entry.id for entry in self.pending()}:
            return []
        before = self.head()
        if accepted:
            confirm = Refinement(
                fresh_id("cfm"), before.id, before.id, Status.ACCEPTED,
                resolves=refinement_id, verdict=verdict,
            )  # fmt: skip
            self.record(confirm)
            return [confirm]

        after, dependents = self.without(refinement_id)
        reject = Refinement(
            fresh_id("rej"), before.id, after.id, Status.REJECTED,
            resolves=refinement_id, verdict=verdict,
        )  # fmt: skip
        written = [reject, *(self._cascade(d, refinement_id, after) for d in dependents)]
        self.put(after)
        for entry in written:
            self.record(entry)
        return written

    @staticmethod
    def _cascade(dependent: str, rejected: str, head: Shell) -> Refinement:
        return Refinement(
            fresh_id("rev"), head.id, head.id, Status.ACCEPTED,
            reverts=dependent, hypothesis=f"built on rejected {rejected}",
        )  # fmt: skip
