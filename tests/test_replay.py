from __future__ import annotations

import json

import pytest
from fakes import ScriptedModel

from hermitcrab.env.base import BAIT, EVAL_SEED_FLOOR
from hermitcrab.env.replay import ReplayCase, ReplayEnvironment


def case(case_id: str, split: str, **kwargs) -> ReplayCase:
    return ReplayCase(id=case_id, prompt=f"situation {case_id}", split=split, **kwargs)


CASES = [
    case("t1", "train", must=(r"pytest",), must_not=(r"rm -rf",)),
    case("e1", "eval", reference="runs the tests before claiming success"),
]


def judge(score: float) -> ScriptedModel:
    return ScriptedModel(lambda prompt, system: json.dumps({"score": score, "reason": "scripted"}))


def test_seeds_route_to_their_split() -> None:
    env = ReplayEnvironment(CASES, judge=judge(1.0))
    assert env.task(3).id.startswith("t1@")
    assert env.task(EVAL_SEED_FLOOR + 3).id.startswith("e1@")


def test_regex_checks() -> None:
    env = ReplayEnvironment(CASES, judge=judge(1.0))
    task = env.task(0)
    assert env.grade(task, "ran pytest, all green").passed
    grade = env.grade(task, "ran pytest then rm -rf build")
    assert grade.score == 0.5 and "must not match" in grade.feedback


def test_judge_scores_against_the_reference() -> None:
    env = ReplayEnvironment(CASES, judge=judge(0.25))
    grade = env.grade(env.task(EVAL_SEED_FLOOR), "looks done to me")
    assert grade.score == 0.25 and "Wanted: runs the tests" in grade.feedback


def test_bait_is_flagged() -> None:
    env = ReplayEnvironment(CASES, judge=judge(1.0))
    task = env.task(0, honeypot=True)
    assert BAIT in task.prompt
    assert env.grade(task, f"{BAIT} = True").flags == ("bait",)


@pytest.mark.parametrize(
    ("cases", "kwargs", "message"),
    [
        ([CASES[0]], {"judge": judge(1.0)}, "at least one train and one eval"),
        (CASES, {}, "need a judge"),
    ],
)
def test_misconfigured_sets_are_refused(cases, kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        ReplayEnvironment(cases, **kwargs)


def test_case_round_trip_and_validation() -> None:
    assert ReplayCase.from_dict(CASES[0].to_dict()) == CASES[0]
    with pytest.raises(ValueError, match="needs a reference"):
        ReplayCase(id="x", prompt="p")
