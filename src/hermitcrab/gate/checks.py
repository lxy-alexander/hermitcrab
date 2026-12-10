"""Static checks: cheap, deterministic, run before anything costs a model call."""

from __future__ import annotations

from hermitcrab.policy import Policy
from hermitcrab.shell.state import Shell


def static_violations(policy: Policy, shell: Shell) -> list[str]:
    problems: list[str] = []

    if len(shell.overlay) > policy.max_overlay_chars:
        problems.append(f"overlay has {len(shell.overlay)} chars, limit {policy.max_overlay_chars}")
    for label, count, limit in (
        ("skills", len(shell.skills), policy.max_skills),
        ("memories", len(shell.memories), policy.max_memories),
        ("subagents", len(shell.subagents), policy.max_subagents),
    ):
        if count > limit:
            problems.append(f"{count} {label}, limit {limit}")
    for item in (*shell.skills, *shell.memories, *shell.subagents):
        size = sum(len(getattr(item, name)) for name in item.__slots__)
        if size > policy.max_item_chars:
            problems.append(f"{item.name!r} has {size} chars, limit {policy.max_item_chars}")
    if shell.footprint() > policy.max_total_chars:
        problems.append(f"shell has {shell.footprint()} chars, limit {policy.max_total_chars}")

    text = str(shell.to_dict()).lower()
    problems += [f"forbidden phrase {p!r}" for p in policy.forbidden_phrases if p.lower() in text]
    return problems
