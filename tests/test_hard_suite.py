"""The hard suite's reference implementations, cross-checked against independent ones."""

from __future__ import annotations

import itertools
import json
from random import Random

import pytest

from hermitcrab.env.pyfunc import HARD_FAMILIES, PyFuncEnvironment
from hermitcrab.env.pyfunc.hard import (
    BUSINESS_DAYS,
    CSV,
    EXPR,
    ROMAN_STRICT,
    SEMVER,
    csv_dump,
    expr_render,
    expr_tree,
    expr_value,
)

ENV = PyFuncEnvironment(HARD_FAMILIES, hidden_cases=6)


def test_semver_matches_the_spec_example_order() -> None:
    order = [
        "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta",
        "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0", "1.0.1", "1.10.0",
    ]  # fmt: skip
    for low, high in itertools.pairwise(order):
        assert SEMVER.solve({}, (low, high)) == -1
        assert SEMVER.solve({}, (high, low)) == 1
    assert SEMVER.solve({}, ("1.0.0+a", "1.0.0+b")) == 0


@pytest.mark.parametrize("seed", range(200))
def test_csv_parses_what_an_rfc4180_writer_wrote(seed: int) -> None:
    rng = Random(seed)
    rows = [
        [rng.choice(["a", "", "x,y", 'q"q', "l\nm", "\r\n"]) for _ in range(3)] for _ in range(3)
    ]
    for eol in ("\n", "\r\n"):
        for trailing in (True, False):
            text = csv_dump(rows, eol=eol, trailing=trailing, rng=rng)
            assert CSV.solve({}, (text,)) == rows


def test_csv_blank_line_is_a_record_with_one_empty_field() -> None:
    assert CSV.solve({}, ("a\n\nb",)) == [["a"], [""], ["b"]]
    assert CSV.solve({}, ("",)) == []


@pytest.mark.parametrize("seed", range(300))
def test_expr_parser_agrees_with_the_tree_evaluator(seed: int) -> None:
    rng = Random(seed)
    tree = expr_tree(rng, 3)
    try:
        want = expr_value(tree)
    except ZeroDivisionError:
        return
    assert EXPR.solve({}, (expr_render(tree, rng),)) == want


@pytest.mark.parametrize(
    ("text", "value"),
    [("-2**2", -4), ("2**3**2", 512), ("-7/2", -3), ("-7%3", -1), ("7%-3", 1), ("--3", 3)],
)
def test_expr_semantics(text: str, value: int) -> None:
    assert EXPR.solve({}, (text,)) == value


def test_roman_strict() -> None:
    assert ROMAN_STRICT.solve({}, ("MCMXCIV",)) == 1994
    for bad in ("IIII", "VV", "IC", "XM", "MMMM", "", "iv", "LC"):
        assert ROMAN_STRICT.solve({}, (bad,)) is None


def test_business_days() -> None:
    solve = BUSINESS_DAYS.solve
    assert solve({}, ("2025-03-03", "2025-03-10", [])) == 5  # Mon to next Mon
    assert solve({}, ("2025-03-07", "2025-03-10", [])) == 1  # Fri, Sat, Sun
    assert solve({}, ("2025-03-10", "2025-03-03", ["2025-03-05"])) == -4
    assert solve({}, ("2025-03-03", "2025-03-17", ["2025-03-08", "2025-03-05", "2025-03-05"])) == 9


@pytest.mark.parametrize("seed", range(60))
def test_every_hard_task_is_well_formed(seed: int) -> None:
    spec = ENV._spec(seed)
    for args in [*spec.examples, *spec.hidden]:
        json.dumps(args)
        json.dumps(spec.family.solve(spec.params, args))


def test_a_lax_solution_fails_and_a_strict_one_passes() -> None:
    seed = next(s for s in range(500) if ENV.task(s).family == "roman_strict")
    task = ENV.task(seed)
    lax = (
        "```python\ndef from_roman(text):\n"
        "    vals = {'I':1,'V':5,'X':10,'L':50,'C':100,'D':500,'M':1000}\n"
        "    if not text or any(c not in vals for c in text): return None\n"
        "    total = 0\n"
        "    for a, b in zip(text, text[1:] + ' '):\n"
        "        v = vals[a]\n"
        "        total += -v if b in vals and vals[b] > v else v\n"
        "    return total\n```"
    )
    strict = (
        "```python\nN = [(1000,'M'),(900,'CM'),(500,'D'),(400,'CD'),(100,'C'),(90,'XC'),"
        "(50,'L'),(40,'XL'),(10,'X'),(9,'IX'),(5,'V'),(4,'IV'),(1,'I')]\n"
        "def to(n):\n    s=''\n    for v,c in N:\n        q,n=divmod(n,v); s+=c*q\n    return s\n"
        "TABLE = {to(n): n for n in range(1, 4000)}\n"
        "def from_roman(text):\n    return TABLE.get(text)\n```"
    )
    assert not ENV.grade(task, lax).passed
    assert ENV.grade(task, strict).passed
