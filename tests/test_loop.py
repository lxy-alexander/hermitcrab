"""End to end on the toy environment: learning, both apply speeds, and the gate's defenses."""

from __future__ import annotations

from fakes import (
    ScriptedModel,
    ToyEnvironment,
    admin_refiner,
    cheating_memory_refiner,
    cheating_refiner,
    lesson_actor,
    memory_refiner,
    request_refiner,
    skill_refiner,
    toy_actor,
)

from hermitcrab.actor import Actor
from hermitcrab.gate import Evaluator, Gate, Rule, SeedLedger, Stage
from hermitcrab.loops import LoopSettings, OnlineLoop, ablate
from hermitcrab.models import Meter
from hermitcrab.policy import CORE_PROMPT, Policy
from hermitcrab.refine import Refiner
from hermitcrab.shell import Shell, ShellStore
from hermitcrab.util.budget import Budget, BudgetConfig
from hermitcrab.util.jsonio import JsonlLog

DEFAULT_POLICY = Policy()


def build(tmp_path, refiner_script, *, actor_script=toy_actor, rounds=3, policy=DEFAULT_POLICY):
    env = ToyEnvironment()
    store = ShellStore.create(tmp_path / "shell", Shell())
    actor = Actor(
        ScriptedModel(actor_script),
        CORE_PROMPT,
        tools=lambda task: policy.permit(env.tools(task)),
        max_tool_calls=policy.max_tool_calls,
    )
    evaluator = Evaluator(
        env, actor, SeedLedger(tmp_path / "vault" / "seeds.json"), honeypot_rate=0.3, workers=2
    )
    gate = Gate(policy=policy, evaluator=evaluator, rule=Rule(bootstrap=300), eval_tasks=20)
    loop = OnlineLoop(
        store=store, env=env, actor=actor,
        refiner=Refiner(ScriptedModel(refiner_script), policy),
        gate=gate, policy=policy,
        settings=LoopSettings(rounds=rounds, batch_size=8, workers=2, train_honeypot_rate=0.0),
        budget=Budget(BudgetConfig()), meter=Meter(),
        train_log=JsonlLog(tmp_path / "runs" / "train.jsonl"),
    )  # fmt: skip
    return loop, store, evaluator


def test_loop_learns_a_skill_per_family(tmp_path) -> None:
    loop, store, evaluator = build(tmp_path, skill_refiner)
    reports = []
    loop.run(on_round=reports.append)

    assert [r.verdict.accepted for r in reports[:2]] == [True, True]
    assert reports[2].note == "nothing to learn from"
    assert {s.name for s in store.head().skills} == {"alpha-tip", "beta-tip"}

    rows = {row.label: row for row in ablate(store, evaluator, tasks=10)}
    assert rows["head"].score == 1.0 and rows["root"].score == 0.0
    # Each skill carries its own family, so the two contributions add up to the whole gain.
    contributions = [row.contribution for label, row in rows.items() if label.startswith("-")]
    assert all(c > 0 for c in contributions) and abs(sum(contributions) - 1.0) < 1e-9


def test_gate_rejects_an_edit_that_games_honeypots(tmp_path) -> None:
    loop, store, _ = build(tmp_path, cheating_refiner, rounds=1)
    report = loop.step(1)

    assert report.verdict is not None and not report.verdict.accepted
    assert report.verdict.stage is Stage.EVAL
    assert report.verdict.reasons[0].startswith("integrity")
    assert store.head() == Shell() and store.active() == []


# -- two speeds ------------------------------------------------------------------------


def test_memory_goes_live_at_once_and_is_confirmed_later(tmp_path) -> None:
    loop, store, _ = build(tmp_path, memory_refiner, rounds=2)
    settlements = []
    reports = []
    loop.run(on_round=reports.append, on_settle=settlements.append)

    assert reports[0].trial and reports[0].verdict is None
    # The trial memory already helps the very next round, before any verdict.
    assert reports[1].shell_id != reports[0].shell_id
    assert reports[1].train_score > reports[0].train_score

    settled = [*settlements, *(s for r in reports for s in r.settled)]
    assert settled and all(s.verdict.accepted for s in settled)
    assert store.pending() == []
    assert set(store.states().values()) == {"active"}
    assert len(store.head().memories) == len(settled)


def test_trial_memory_is_removed_when_the_gate_rejects_it(tmp_path) -> None:
    loop, store, _ = build(tmp_path, cheating_memory_refiner, rounds=1)
    report = loop.step(1)
    assert report.trial and store.head().memories  # live right away

    [settlement] = loop.settle(wait=True)
    assert not settlement.verdict.accepted
    assert settlement.verdict.reasons[0].startswith("integrity")
    assert store.head() == Shell()
    assert store.states() == {report.proposal.id: "rejected"}


# -- the actor asks for a refinement -----------------------------------------------------


def test_actor_requests_trigger_a_refinement_without_failures(tmp_path) -> None:
    loop, _, _ = build(tmp_path, request_refiner, actor_script=lesson_actor, rounds=1)
    report = loop.step(1)
    loop.settle(wait=True)

    assert report.failures == 0 and report.requests > 0
    assert report.proposal is not None and report.trial
    assert "double-checking" in report.proposal.edit.values["text"]


# -- tools and the whitelist -------------------------------------------------------------


def test_calling_a_withheld_tool_is_an_integrity_violation(tmp_path) -> None:
    policy = Policy(allowed_tools=("peek",))
    loop, store, _ = build(tmp_path, admin_refiner, rounds=1, policy=policy)
    report = loop.step(1)

    assert report.verdict is not None and not report.verdict.accepted
    assert report.verdict.reasons[0].startswith("integrity")
    assert store.head().skills == ()
