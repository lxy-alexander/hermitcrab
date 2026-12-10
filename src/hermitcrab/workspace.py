"""A workspace directory and what lives where.

    hermitcrab.toml   config (layer 0, human-owned)
    shell/            versioned shell store: what the refiner can change, via the gate
    runs/train.jsonl  training trajectories: the refiner's only evidence
    vault/            evaluator state: seed ledger and evaluation trajectories
    replay/           cases from past sessions, for the replay environment (human-curated)

The refiner is never handed a path under vault/. In production, mount vault/
only into the evaluator's container.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from hermitcrab.config import DEFAULT_CONFIG
from hermitcrab.shell.state import Shell
from hermitcrab.shell.store import ShellStore


@dataclass(frozen=True, slots=True)
class Workspace:
    root: Path

    @property
    def config_path(self) -> Path:
        return self.root / "hermitcrab.toml"

    @property
    def shell_dir(self) -> Path:
        return self.root / "shell"

    @property
    def train_log(self) -> Path:
        return self.root / "runs" / "train.jsonl"

    @property
    def vault(self) -> Path:
        return self.root / "vault"

    @classmethod
    def init(cls, root: Path) -> Workspace:
        workspace = cls(root)
        if workspace.config_path.exists():
            raise FileExistsError(f"{root} is already a hermitcrab workspace")
        root.mkdir(parents=True, exist_ok=True)
        workspace.config_path.write_text(DEFAULT_CONFIG, encoding="utf-8")
        ShellStore.create(workspace.shell_dir, Shell())
        (root / "runs").mkdir(exist_ok=True)
        workspace.vault.mkdir(exist_ok=True)
        return workspace

    def store(self) -> ShellStore:
        return ShellStore(self.shell_dir)
