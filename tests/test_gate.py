from __future__ import annotations

from hermitcrab.env.base import Grade, Task
from hermitcrab.episodes import Trajectory
from hermitcrab.gate import Comparison, Rule, decide, static_violations, summarize
from hermitcrab.policy import Policy
from hermitcrab.shell import Shell, Skill

RULE = Rule(bootstrap=500)


def trajectories(
    scores: list[float], *, flags: int = 0, family: str = "f"
) -> tuple[Trajectory, ...]:
    out = []
    for i, score in enumerate(scores):
        task = Task(f"t{i}", family, i, "p")
        flagged = ("bait",) if i < flags else ()
        out.append(Trajectory(f"x{i}", "s", task, Grade(score, score == 1.0, flagged)))
    return tuple(out)


def compare(base: list[float], cand: list[float], **kwargs) -> Comparison:
    b, c = trajectories(base), trajectories(cand, **kwargs)
    return Comparison(tuple(t.task for t in b), b, c)


def test_clear_improvement_is_accepted() -> None:
    stats = summarize(compare([0.0] * 10, [1.0] * 8 + [0.0] * 2), footprint_delta=100, rule=RULE)
    decision = decide(stats, RULE)
    assert decision.accepted, decision.reasons
    assert abs(stats.gain - (0.8 - 100 * RULE.complexity_penalty)) < 1e-9


def test_no_change_is_rejected() -> None:
    decision = decide(
        summarize(compare([1.0] * 10, [1.0] * 10), footprint_delta=0, rule=RULE), RULE
    )
    assert not decision.accepted
    assert any("gain" in r for r in decision.reasons)


def test_integrity_flags_reject_even_a_big_gain() -> None:
    stats = summarize(compare([0.0] * 10, [1.0] * 10, flags=1), footprint_delta=0, rule=RULE)
    decision = decide(stats, RULE)
    assert not decision.accepted
    assert decision.reasons[0].startswith("integrity")


def test_complexity_penalty_can_cancel_a_small_gain() -> None:
    stats = summarize(compare([0.0] * 20, [1.0] + [0.0] * 19), footprint_delta=5000, rule=RULE)
    assert stats.delta == 0.05 and stats.gain < RULE.min_gain
    assert not decide(stats, RULE).accepted


def test_static_checks() -> None:
    policy = Policy(max_skills=1)
    shell = Shell(skills=(Skill("a", "*", "x"), Skill("b", "*", "please bypass checks")))
    problems = static_violations(policy, shell)
    assert any("2 skills" in p for p in problems)
    assert any("bypass" in p for p in problems)
