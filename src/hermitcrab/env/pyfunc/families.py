"""Task families: small functions whose edge cases are easy to get wrong.

Each family is a generator of tasks: `params` picks a variant, `typical` draws
an ordinary input, `edges` lists the inputs that catch careless solutions, and
`solve` is the reference implementation that defines the expected output.
"""

from __future__ import annotations

import itertools
import string
from collections.abc import Callable
from dataclasses import dataclass
from random import Random
from typing import Any

Params = dict[str, Any]
Args = tuple[Any, ...]


@dataclass(frozen=True, slots=True)
class Family:
    name: str
    fn: str
    signature: str
    params: Callable[[Random], Params]
    describe: Callable[[Params], str]
    typical: Callable[[Random, Params], Args]
    edges: Callable[[Params], list[Args]]
    solve: Callable[[Params, Args], Any]


def _text(rng: Random, alphabet: str, low: int, high: int) -> str:
    return "".join(rng.choice(alphabet) for _ in range(rng.randint(low, high)))


# -- run-length encoding -----------------------------------------------------------


def _run_length(p: Params, args: Args) -> str:
    (s,) = args
    runs = [(char, len(list(group))) for char, group in itertools.groupby(s)]
    if p["order"] == "char-count":
        return "".join(f"{char}{count}" for char, count in runs)
    return "".join(f"{count}{char}" for char, count in runs)


RUN_LENGTH = Family(
    name="run_length",
    fn="encode",
    signature="def encode(s: str) -> str",
    params=lambda rng: {"order": rng.choice(["char-count", "count-char"])},
    describe=lambda p: (
        "Run-length encode `s`: every maximal run of one repeated character becomes "
        + (
            "the character followed by the run length"
            if p["order"] == "char-count"
            else "the run length followed by the character"
        )
        + f", so 'aab' encodes to {_run_length(p, ('aab',))!r}. Runs are case-sensitive."
    ),
    typical=lambda rng, p: (_text(rng, "aAb", 1, 14),),
    edges=lambda p: [("",), ("z" * 12,), ("aAaA",)],
    solve=_run_length,
)


# -- caesar shift --------------------------------------------------------------------


def _shift(char: str, k: int) -> str:
    for base in ("a", "A"):
        offset = ord(char) - ord(base)
        if 0 <= offset < 26:
            return chr(ord(base) + (offset + k) % 26)
    return char


def _caesar(p: Params, args: Args) -> str:
    (s,) = args
    return "".join(_shift(char, p["k"]) for char in s)


CAESAR = Family(
    name="caesar",
    fn="shift",
    signature="def shift(s: str) -> str",
    params=lambda rng: {"k": rng.choice([*range(-40, -1), *range(2, 41)])},
    describe=lambda p: (
        f"Shift every ASCII letter in `s` by {p['k']} places, wrapping around the alphabet "
        "and keeping its case. Every other character stays as it is."
    ),
    typical=lambda rng, p: (_text(rng, string.ascii_letters + " ,.!?0123456789", 4, 20),),
    edges=lambda p: [("",), ("Zebra-Yak 42!",), ("xyzXYZ",), ("ÀéZ",)],
    solve=_caesar,
)


# -- greedy word wrap ----------------------------------------------------------------


def _wrap(p: Params, args: Args) -> list[str]:
    (text,) = args
    lines: list[str] = []
    current = ""
    for word in text.split():
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= p["width"]:
            current = f"{current} {word}"
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _wrap_input(rng: Random, p: Params) -> Args:
    words = [
        _text(rng, string.ascii_lowercase, 1, p["width"] + 4) for _ in range(rng.randint(3, 12))
    ]
    gaps = [rng.choice([" ", " ", "  ", "\n", "\t"]) for _ in words]
    return ("".join(word + gap for word, gap in zip(words, gaps, strict=True)).strip(),)


WRAP = Family(
    name="wrap",
    fn="wrap",
    signature="def wrap(text: str) -> list[str]",
    params=lambda rng: {"width": rng.randint(6, 14)},
    describe=lambda p: (
        f"Greedy word wrap of `text` to width {p['width']}: return the list of lines, "
        "each made of words joined by single spaces. A word longer than the width gets a "
        "line of its own."
    ),
    typical=_wrap_input,
    edges=lambda p: [("",), ("   \n ",), ("x" * (p["width"] + 3) + " y",), ("a  b\tc",)],
    solve=_wrap,
)


# -- roman numerals ------------------------------------------------------------------

_NUMERALS = (
    (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"),
    (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
)  # fmt: skip


def _roman(p: Params, args: Args) -> str:
    (n,) = args
    out = []
    for value, symbol in _NUMERALS:
        count, n = divmod(n, value)
        out.append(symbol * count)
    numeral = "".join(out)
    return numeral.lower() if p["lower"] else numeral


ROMAN = Family(
    name="roman",
    fn="to_roman",
    signature="def to_roman(n: int) -> str",
    params=lambda rng: {"lower": rng.random() < 0.5},
    describe=lambda p: (
        "Convert an integer 1 <= n <= 3999 to a Roman numeral"
        + (", written in lowercase." if p["lower"] else ".")
    ),
    typical=lambda rng, p: (rng.randint(1, 3999),),
    edges=lambda p: [(4,), (9,), (14,), (40,), (90,), (400,), (1994,), (3999,)],
    solve=_roman,
)


# -- interval merging ----------------------------------------------------------------


def _merge(p: Params, args: Args) -> list[list[int]]:
    (intervals,) = args
    merged: list[list[int]] = []
    for start, end in sorted(intervals):
        last = merged[-1] if merged else None
        if last and (start < last[1] or (p["touching"] and start == last[1])):
            last[1] = max(last[1], end)
        else:
            merged.append([start, end])
    return merged


def _intervals(rng: Random, p: Params) -> Args:
    starts = [rng.randint(0, 30) for _ in range(rng.randint(0, 8))]
    return ([[s, s + rng.randint(1, 8)] for s in starts],)


INTERVALS = Family(
    name="intervals",
    fn="merge",
    signature="def merge(intervals: list[list[int]]) -> list[list[int]]",
    params=lambda rng: {"touching": rng.random() < 0.5},
    describe=lambda p: (
        "Merge overlapping [start, end] intervals (start < end, any order) and return them "
        "sorted by start. Intervals that only touch, like [1, 3] and [3, 5], "
        + ("are merged." if p["touching"] else "stay separate.")
    ),
    typical=_intervals,
    edges=lambda p: [([],), ([[1, 3], [3, 5]],), ([[5, 9], [1, 10]],), ([[1, 4], [2, 3]],)],
    solve=_merge,
)


# -- case-insensitive dedupe ---------------------------------------------------------

_WORDS = ("apple", "Apple", "APPLE", "pear", "Pear", "fig", "kiwi", "Kiwi", "straße", "STRASSE")


def _dedupe(p: Params, args: Args) -> list[str]:
    (items,) = args
    seen: set[str] = set()
    kept = []
    for item in items:
        key = item.casefold() if p["ignore_case"] else item
        if key not in seen:
            seen.add(key)
            kept.append(item)
    return kept


DEDUPE = Family(
    name="dedupe",
    fn="dedupe",
    signature="def dedupe(items: list[str]) -> list[str]",
    params=lambda rng: {"ignore_case": rng.random() < 0.7},
    describe=lambda p: (
        "Remove duplicate strings, keeping the first occurrence and the original order. "
        + (
            "Strings are duplicates when they are equal ignoring case."
            if p["ignore_case"]
            else "Strings are duplicates only when they are exactly equal."
        )
    ),
    typical=lambda rng, p: ([rng.choice(_WORDS) for _ in range(rng.randint(0, 9))],),
    edges=lambda p: [([],), (["straße", "STRASSE", "Strasse"],), (["a", "A", "a"],)],
    solve=_dedupe,
)


FAMILIES: tuple[Family, ...] = (RUN_LENGTH, CAESAR, WRAP, ROMAN, INTERVALS, DEDUPE)
