from __future__ import annotations

import tomllib

import pytest

from hermitcrab.config import DEFAULT_CONFIG, Config, ConfigError
from hermitcrab.models import ClaudeModel, CodexModel, ModelSpec, build_model


def test_default_config_parses() -> None:
    config = Config.from_dict(tomllib.loads(DEFAULT_CONFIG))
    assert config.models.actor.provider == "claude"
    assert config.models.auditor and config.models.auditor.provider == "codex"
    assert config.gate.eval_tasks == 24


@pytest.mark.parametrize(
    ("toml", "message"),
    [
        ('[models.actor]\nprovider="claude"\n', "models.refiner"),
        ('[models.actor]\nprovider="gpt"\n[models.refiner]\nprovider="claude"\n', "provider"),
        (
            '[models.actor]\nprovider="claude"\n[models.refiner]\nprovider="claude"\n[loop]\nroundz=1\n',
            "roundz",
        ),
    ],
)
def test_bad_config_is_rejected(toml: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        Config.from_dict(tomllib.loads(toml))


def test_build_model() -> None:
    assert isinstance(build_model(ModelSpec("claude", "claude-opus-5-5")), ClaudeModel)
    codex = build_model(ModelSpec("codex", binary="/opt/codex"))
    assert isinstance(codex, CodexModel) and codex.binary == "/opt/codex"


def test_replay_and_policy_keys() -> None:
    base = '[models.actor]\nprovider="claude"\n[models.refiner]\nprovider="claude"\n'
    config = Config.from_dict(
        tomllib.loads(
            base + '[models.judge]\nprovider="codex"\n[env]\nkind="replay"\n'
            '[policy]\nprovisional_kinds=["memory","skill"]\nallowed_tools=[]\n'
        )
    )
    assert config.env.kind == "replay" and config.models.judge is not None
    assert config.policy.provisional_kinds == ("memory", "skill")
    assert config.policy.allowed_tools == ()
    with pytest.raises(ConfigError, match="kind"):
        Config.from_dict(tomllib.loads(base + '[env]\nkind="web"\n'))
    with pytest.raises(ConfigError, match="provisional_kinds"):
        Config.from_dict(tomllib.loads(base + '[policy]\nprovisional_kinds=["weights"]\n'))
