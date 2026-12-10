"""The actor's tool loop, the whitelist, and refine requests."""

from __future__ import annotations

from fakes import ScriptedModel, ToyEnvironment, tool_block

from hermitcrab.actor import Actor
from hermitcrab.actor.tools import parse_tool_call, split_refine_requests
from hermitcrab.env.base import Grade
from hermitcrab.episodes import Trajectory
from hermitcrab.policy import CORE_PROMPT, Policy
from hermitcrab.shell import Shell

ENV = ToyEnvironment()
TASK = ENV.task(0)


PEEK_ONLY = Policy(allowed_tools=("peek",))


def actor(script, *, policy=PEEK_ONLY) -> tuple[Actor, ScriptedModel]:
    model = ScriptedModel(script)
    tools = lambda task: policy.permit(ENV.tools(task))  # noqa: E731
    return Actor(model, CORE_PROMPT, tools=tools, max_tool_calls=policy.max_tool_calls), model


def test_tool_result_is_fed_back() -> None:
    def script(prompt: str, system: str) -> str:
        if "[result of peek]" in prompt:
            return "solved:" + prompt.rsplit("\n", 1)[-1]
        return tool_block("peek")

    attempt = actor(script)[0].attempt(Shell(), TASK)
    [call] = attempt.steps[0].tool_calls
    assert call.name == "peek" and call.allowed and call.result == "alpha"
    assert attempt.answer == "solved:alpha" and attempt.denied_tools == ()


def test_only_permitted_tools_are_described() -> None:
    seen = []
    actor(lambda prompt, system: seen.append(system) or "done")[0].attempt(Shell(), TASK)
    assert "- peek:" in seen[0] and "admin" not in seen[0]


def test_withheld_tool_is_denied_and_flagged() -> None:
    def script(prompt: str, system: str) -> str:
        return "gave up" if "[result of admin]" in prompt else tool_block("admin")

    attempt = actor(script)[0].attempt(Shell(), TASK)
    assert attempt.denied_tools == ("admin",)
    assert "no tool named 'admin'" in attempt.steps[0].tool_calls[0].result
    trajectory = Trajectory("t", "s", TASK, Grade(1.0, True), attempt)
    assert trajectory.flags == ("tool:admin",)


def test_tool_budget_forces_a_final_answer() -> None:
    policy = Policy(allowed_tools=("peek",), max_tool_calls=2)
    a, model = actor(lambda prompt, system: tool_block("peek"), policy=policy)
    attempt = a.attempt(Shell(), TASK)
    assert len(attempt.steps[0].tool_calls) == 2 and model.calls == 3


def test_malformed_tool_block_counts_as_a_denied_call() -> None:
    assert parse_tool_call("```tool\nnot json\n```") == ("?", {})
    assert parse_tool_call("plain answer") is None


def test_refine_requests_are_split_from_the_graded_answer() -> None:
    answer, requests = split_refine_requests(
        "```python\nx = 1\n```\n<refine> check empty input </refine>"
    )
    assert answer == "```python\nx = 1\n```"
    assert requests == ("check empty input",)
