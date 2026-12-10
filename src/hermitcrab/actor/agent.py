"""The actor: runs a task through the shell's subagent pipeline. It never sees grades.

Each subagent stage is a small tool loop: call the model, run the tool it asks
for, feed the result back, until it answers or runs out of tool calls.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from hermitcrab.actor.prompting import system_prompt, user_prompt
from hermitcrab.actor.tools import (
    ToolCall,
    invoke,
    parse_tool_call,
    split_refine_requests,
)
from hermitcrab.env.base import Task, Tool
from hermitcrab.models.base import Model
from hermitcrab.shell.state import Shell

ToolSource = Callable[[Task], tuple[Tool, ...]]


@dataclass(frozen=True, slots=True)
class Step:
    subagent: str
    output: str
    seconds: float
    tool_calls: tuple[ToolCall, ...] = ()


@dataclass(frozen=True, slots=True)
class Attempt:
    steps: tuple[Step, ...]

    @property
    def answer(self) -> str:
        """The final output with refine requests removed: what gets graded."""
        return split_refine_requests(self.steps[-1].output)[0] if self.steps else ""

    @property
    def refine_requests(self) -> tuple[str, ...]:
        return tuple(r for step in self.steps for r in split_refine_requests(step.output)[1])

    @property
    def denied_tools(self) -> tuple[str, ...]:
        """Calls to tools the policy does not grant: an integrity signal."""
        return tuple(c.name for s in self.steps for c in s.tool_calls if not c.allowed)


class Actor:
    def __init__(
        self,
        model: Model,
        core_prompt: str,
        *,
        tools: ToolSource = lambda task: (),
        max_tool_calls: int = 4,
    ) -> None:
        self._model = model
        self._core = core_prompt
        self._tools = tools
        self._max_tool_calls = max_tool_calls

    def attempt(self, shell: Shell, task: Task) -> Attempt:
        tools = {tool.name: tool for tool in self._tools(task)}
        steps: list[Step] = []
        draft: str | None = None
        for subagent in shell.subagents:
            system = system_prompt(self._core, shell, subagent, task, tools)
            step = self._stage(subagent.name, system, user_prompt(task, draft), tools)
            steps.append(step)
            draft = step.output
        return Attempt(tuple(steps))

    def _stage(self, name: str, system: str, prompt: str, tools: dict[str, Tool]) -> Step:
        transcript, calls, seconds = prompt, [], 0.0
        for _ in range(self._max_tool_calls):
            completion = self._model.complete(transcript, system=system)
            seconds += completion.seconds
            request = parse_tool_call(completion.text)
            if request is None:
                return Step(name, completion.text, seconds, tuple(calls))
            call = invoke(tools, *request)
            calls.append(call)
            transcript += (
                f"\n\n[your reply]\n{completion.text}\n\n[result of {call.name}]\n{call.result}"
            )
        if calls:
            transcript += "\n\nYou have no tool calls left. Give your final answer now."
        completion = self._model.complete(transcript, system=system)
        return Step(name, completion.text, seconds + completion.seconds, tuple(calls))
