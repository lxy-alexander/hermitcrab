from __future__ import annotations

import pytest

from hermitcrab.shell import (
    Edit,
    EditError,
    Kind,
    Op,
    Refinement,
    Shell,
    ShellStore,
    Status,
    StoreError,
)


def skill(op: Op, name: str, **values: str) -> Edit:
    return Edit(op, Kind.SKILL, name, values)


def test_create_update_delete_skill() -> None:
    shell = skill(Op.CREATE, "edges", when="wrap", body="check empty input").apply(Shell())
    assert [s.name for s in shell.skills] == ["edges"]

    shell = skill(Op.UPDATE, "edges", body="check empty and long words").apply(shell)
    assert shell.skills[0].when == "wrap"
    assert shell.skills[0].body == "check empty and long words"

    assert skill(Op.DELETE, "edges").apply(shell).skills == ()


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (skill(Op.CREATE, "Bad Name", when="*", body="x"), "invalid"),
        (skill(Op.CREATE, "x", when="*"), "missing: body"),
        (skill(Op.CREATE, "x", when="*", body="b", extra="?"), "unknown"),
        (skill(Op.UPDATE, "ghost", body="b"), "no skill"),
        (Edit(Op.DELETE, Kind.SUBAGENT, "solver"), "at least one subagent"),
        (Edit(Op.UPDATE, Kind.OVERLAY, values={"body": "x"}), "exactly one value"),
    ],
)
def test_invalid_edits_are_refused(edit: Edit, message: str) -> None:
    with pytest.raises(EditError, match=message):
        edit.apply(Shell())


def test_shell_id_is_content_addressed() -> None:
    a = Edit(Op.UPDATE, Kind.OVERLAY, values={"text": "be careful"}).apply(Shell())
    b = Shell.from_dict(a.to_dict())
    assert a == b and a.id == b.id != Shell().id


def test_edit_round_trips_through_dict() -> None:
    edit = skill(Op.CREATE, "edges", when="wrap", body="b")
    assert Edit.from_dict(edit.to_dict()) == edit


def _accept(store: ShellStore, edit: Edit, ref_id: str) -> None:
    before = store.head()
    after = edit.apply(before)
    store.record(Refinement(ref_id, before.id, after.id, Status.ACCEPTED, edit), after)


def test_head_is_replayed_from_the_log(tmp_path) -> None:
    store = ShellStore.create(tmp_path, Shell())
    _accept(store, skill(Op.CREATE, "a", when="*", body="1"), "ref-a")
    _accept(store, skill(Op.CREATE, "b", when="*", body="2"), "ref-b")
    store.record(
        Refinement(
            "ref-x",
            store.head().id,
            store.head().id,
            Status.REJECTED,
            skill(Op.CREATE, "x", when="*", body="3"),
        )
    )
    assert [s.name for s in store.head().skills] == ["a", "b"]
    assert [r.id for r in store.active()] == ["ref-a", "ref-b"]


def test_revert_by_id(tmp_path) -> None:
    store = ShellStore.create(tmp_path, Shell())
    _accept(store, skill(Op.CREATE, "a", when="*", body="1"), "ref-a")
    _accept(store, skill(Op.CREATE, "b", when="*", body="2"), "ref-b")

    store.revert("ref-a", reason="test")
    assert [s.name for s in store.head().skills] == ["b"]
    with pytest.raises(StoreError, match="not in effect"):
        store.revert("ref-a")


def test_revert_refuses_when_later_edits_depend_on_it(tmp_path) -> None:
    store = ShellStore.create(tmp_path, Shell())
    _accept(store, skill(Op.CREATE, "a", when="*", body="1"), "ref-a")
    _accept(store, skill(Op.UPDATE, "a", body="2"), "ref-a2")

    with pytest.raises(StoreError, match="ref-a2"):
        store.revert("ref-a")
    shell, dropped = store.without("ref-a")
    assert shell.skills == () and dropped == ("ref-a2",)


def test_rejecting_a_trial_edit_also_removes_what_built_on_it(tmp_path) -> None:
    store = ShellStore.create(tmp_path, Shell())
    memory = Edit(Op.CREATE, Kind.MEMORY, "m", {"text": "first"})
    trial = memory.apply(Shell())
    store.record(Refinement("ref-m", Shell().id, trial.id, Status.PROVISIONAL, memory), trial)
    _accept(store, Edit(Op.UPDATE, Kind.MEMORY, "m", {"text": "second"}), "ref-m2")
    _accept(store, skill(Op.CREATE, "s", when="*", body="independent"), "ref-s")
    assert [r.id for r in store.pending()] == ["ref-m"]

    written = store.resolve("ref-m", accepted=False, verdict={"reasons": ["no gain"]})

    assert [e.summary() for e in written] == ["reject ref-m", "revert ref-m2"]
    assert store.head().memories == () and [s.name for s in store.head().skills] == ["s"]
    assert store.states() == {"ref-m": "rejected", "ref-m2": "reverted", "ref-s": "active"}
    assert store.resolve("ref-m", accepted=True, verdict={}) == []  # already settled


def test_confirming_a_trial_edit_keeps_it(tmp_path) -> None:
    store = ShellStore.create(tmp_path, Shell())
    memory = Edit(Op.CREATE, Kind.MEMORY, "m", {"text": "keep me"})
    trial = memory.apply(Shell())
    store.record(Refinement("ref-m", Shell().id, trial.id, Status.PROVISIONAL, memory), trial)

    [confirm] = store.resolve("ref-m", accepted=True, verdict={})
    assert confirm.summary() == "confirm ref-m"
    assert store.head() == trial and store.pending() == []
    assert store.states() == {"ref-m": "active"}
