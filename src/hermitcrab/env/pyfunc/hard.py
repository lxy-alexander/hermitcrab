"""The hard suite: functions whose specs are short but whose details bite.

Each family follows a published or precisely stated convention, so every
hidden check is fair, yet a quick solution usually misses something: prerelease
precedence in SemVer, blank records in CSV, C-style division, non-canonical
Roman numerals, weekend holidays. These are the lessons a shell can learn.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from random import Random
from typing import Any

from hermitcrab.env.pyfunc.families import Args, Family, Params

# -- semver precedence ---------------------------------------------------------------

_PRERELEASES = (
    "alpha", "alpha.1", "alpha.beta", "beta", "beta.2", "beta.11", "rc.1",
    "1", "2", "10", "0.3.7", "x.7.z.92", "x-y-z.-", "alpha.0a",
)  # fmt: skip
_BUILDS = ("build.1", "001", "exp.sha.5114f85", "21AF26D3---117B344092BD")


def _semver_key(version: str) -> tuple[Any, ...]:
    core, _, _build = version.partition("+")
    core, _, pre = core.partition("-")
    numbers = tuple(int(part) for part in core.split("."))
    if not pre:
        return (numbers, 1, ())
    ids = tuple((0, int(i), "") if i.isdigit() else (1, 0, i) for i in pre.split("."))
    return (numbers, 0, ids)


def _semver(p: Params, args: Args) -> int:
    a, b = (_semver_key(v) for v in args)
    return (a > b) - (a < b)


def _version(rng: Random) -> str:
    version = ".".join(str(rng.choice((0, 1, 2, 10))) for _ in range(3))
    if rng.random() < 0.6:
        version += "-" + rng.choice(_PRERELEASES)
    if rng.random() < 0.3:
        version += "+" + rng.choice(_BUILDS)
    return version


def _version_pair(rng: Random, p: Params) -> Args:
    a = _version(rng)
    if rng.random() < 0.5:  # same core, so precedence comes down to the details
        core = a.split("-")[0].split("+")[0]
        b = core + rng.choice(["", *(f"-{x}" for x in _PRERELEASES)])
        if rng.random() < 0.3:
            b += "+" + rng.choice(_BUILDS)
    else:
        b = _version(rng)
    return (a, b)


SEMVER = Family(
    name="semver",
    fn="compare",
    signature="def compare(a: str, b: str) -> int",
    params=lambda rng: {},
    describe=lambda p: (
        "Compare two Semantic Versioning 2.0.0 version strings by precedence. "
        "Return -1 if a has lower precedence than b, 1 if higher, and 0 if equal."
    ),
    typical=_version_pair,
    edges=lambda p: [
        ("1.0.0-alpha", "1.0.0"),
        ("1.0.0-alpha", "1.0.0-alpha.1"),
        ("1.0.0-alpha.1", "1.0.0-alpha.beta"),
        ("1.0.0-beta.2", "1.0.0-beta.11"),
        ("1.0.0-rc.1+build.1", "1.0.0-rc.1+001"),
        ("1.0.0-1", "1.0.0-alpha"),
        ("2.1.10", "2.10.1"),
    ],
    solve=_semver,
)


# -- RFC 4180 CSV --------------------------------------------------------------------


def _csv(p: Params, args: Args) -> list[list[str]]:
    (text,) = args
    rows: list[list[str]] = []
    row: list[str] = []
    field: list[str] = []
    quoted = False
    i = 0
    while i < len(text):
        char = text[i]
        if quoted:
            if char == '"' and text[i + 1 : i + 2] == '"':
                field.append('"')
                i += 1
            elif char == '"':
                quoted = False
            else:
                field.append(char)
        elif char == '"':
            quoted = True
        elif char == ",":
            row.append("".join(field))
            field = []
        elif char == "\n" or (char == "\r" and text[i + 1 : i + 2] == "\n"):
            i += char == "\r"
            row.append("".join(field))
            rows.append(row)
            row, field = [], []
        else:
            field.append(char)
        i += 1
    if text and not text.endswith("\n"):
        row.append("".join(field))
        rows.append(row)
    return rows


_CELLS = ("a", "b c", "", "x,y", 'say "hi"', "two\nlines", "42", " pad ", "\r\nwin", '"')


def _csv_rows(rng: Random) -> list[list[str]]:
    rows = []
    for index in range(rng.randint(1, 4)):
        if index and rng.random() < 0.15:
            rows.append([""])  # a blank line is a record with one empty field
        else:
            rows.append([rng.choice(_CELLS) for _ in range(rng.randint(1, 4))])
    if rows[-1] == [""]:
        rows[-1] = ["end"]
    return rows


def csv_dump(rows: list[list[str]], *, eol: str, trailing: bool, rng: Random) -> str:
    """RFC 4180 writer, used to build inputs; quotes when needed and sometimes anyway."""

    def cell(value: str) -> str:
        if any(c in value for c in ',"\r\n') or rng.random() < 0.15:
            return '"' + value.replace('"', '""') + '"'
        return value

    text = eol.join(",".join(cell(v) for v in row) for row in rows)
    return text + eol if trailing else text


def _csv_input(rng: Random, p: Params) -> Args:
    eol = rng.choice(["\n", "\r\n"])
    return (csv_dump(_csv_rows(rng), eol=eol, trailing=rng.random() < 0.5, rng=rng),)


CSV = Family(
    name="csv",
    fn="parse_csv",
    signature="def parse_csv(text: str) -> list[list[str]]",
    params=lambda rng: {},
    describe=lambda p: (
        "Parse `text` as CSV following RFC 4180: fields are separated by commas and "
        "records by line breaks (LF or CRLF); a field may be wrapped in double quotes, "
        'inside which commas, line breaks and doubled quotes ("") are literal. Return '
        "the records as lists of strings. A line break at the very end of the text does "
        "not start another record."
    ),
    typical=_csv_input,
    edges=lambda p: [
        ("",),
        ("a,b\n",),
        ('"a ""q"" b",c\r\nd,"e\nf"',),
        ("a\n\nb",),
        (",\n,",),
        ('""',),
    ],
    solve=_csv,
)


# -- integer expressions with C semantics ----------------------------------------------


def _tdiv(a: int, b: int) -> int:
    quotient = abs(a) // abs(b)
    return quotient if (a >= 0) == (b >= 0) else -quotient


@dataclass
class _ExprParser:
    """expr := term (('+'|'-') term)* ; term := unary (('*'|'/'|'%') unary)*
    unary := '-' unary | power ; power := atom ('**' unary)? ; atom := int | '(' expr ')'"""

    tokens: list[str]
    pos: int = 0

    def peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self) -> str:
        self.pos += 1
        return self.tokens[self.pos - 1]

    def expr(self) -> int:
        value = self.term()
        while self.peek() in ("+", "-"):
            value = value + self.term() if self.take() == "+" else value - self.term()
        return value

    def term(self) -> int:
        value = self.unary()
        while self.peek() in ("*", "/", "%"):
            op, rhs = self.take(), self.unary()
            if op == "*":
                value *= rhs
            elif op == "/":
                value = _tdiv(value, rhs)
            else:
                value -= rhs * _tdiv(value, rhs)
        return value

    def unary(self) -> int:
        if self.peek() == "-":
            self.take()
            return -self.unary()
        return self.power()

    def power(self) -> int:
        base = self.atom()
        if self.peek() == "**":
            self.take()
            return base ** self.unary()
        return base

    def atom(self) -> int:
        token = self.take()
        if token == "(":
            value = self.expr()
            self.take()  # ")"
            return value
        return int(token)


def _tokenize(text: str) -> list[str]:
    tokens, i = [], 0
    while i < len(text):
        if text[i].isspace():
            i += 1
        elif text[i].isdigit():
            j = i
            while j < len(text) and text[j].isdigit():
                j += 1
            tokens.append(text[i:j])
            i = j
        elif text.startswith("**", i):
            tokens.append("**")
            i += 2
        else:
            tokens.append(text[i])
            i += 1
    return tokens


def _evaluate(p: Params, args: Args) -> int:
    (text,) = args
    return _ExprParser(_tokenize(text)).expr()


_PREC = {"+": 1, "-": 1, "*": 2, "/": 2, "%": 2, "neg": 3, "**": 4}


def expr_tree(rng: Random, depth: int) -> Any:
    """A random expression tree: int | ("neg", t) | (op, left, right)."""
    if depth == 0 or rng.random() < 0.25:
        return rng.randint(0, 20)
    roll = rng.random()
    if roll < 0.15:
        return ("neg", expr_tree(rng, depth - 1))
    if roll < 0.25:
        return ("**", expr_tree(rng, depth - 1), rng.randint(0, 3))
    return (rng.choice("+-*/%"), expr_tree(rng, depth - 1), expr_tree(rng, depth - 1))


def expr_value(tree: Any) -> int:
    """Independent evaluator over the tree, used to cross-check the parser."""
    if isinstance(tree, int):
        return tree
    if tree[0] == "neg":
        return -expr_value(tree[1])
    op, a, b = tree[0], expr_value(tree[1]), expr_value(tree[2])
    return {
        "+": lambda: a + b,
        "-": lambda: a - b,
        "*": lambda: a * b,
        "/": lambda: _tdiv(a, b),
        "%": lambda: a - b * _tdiv(a, b),
        "**": lambda: a**b,
    }[op]()


def expr_render(tree: Any, rng: Random) -> str:
    def child(sub: Any, parent: str, side: str) -> str:
        text = expr_render(sub, rng)
        if isinstance(sub, int):
            return text
        prec, parent_prec = _PREC[sub[0]], _PREC[parent]
        needed = prec < parent_prec or (
            prec == parent_prec and (side == "right") != (parent == "**")
        )
        if parent == "**" and side == "left" and sub[0] == "neg":
            needed = True
        return f"({text})" if needed or rng.random() < 0.2 else text

    if isinstance(tree, int):
        return str(tree)
    if tree[0] == "neg":
        return "-" + child(tree[1], "neg", "right")
    gap = rng.choice(["", " "])
    left, right = child(tree[1], tree[0], "left"), child(tree[2], tree[0], "right")
    return f"{left}{gap}{tree[0]}{gap}{right}"


def _expr_input(rng: Random, p: Params) -> Args:
    while True:
        tree = expr_tree(rng, 3)
        try:
            value = expr_value(tree)
        except ZeroDivisionError:
            continue
        if not isinstance(tree, int) and abs(value) < 10**9:
            return (expr_render(tree, rng),)


EXPR = Family(
    name="expr",
    fn="evaluate",
    signature="def evaluate(text: str) -> int",
    params=lambda rng: {},
    describe=lambda p: (
        "Evaluate an integer arithmetic expression. It contains non-negative integer "
        "literals, the binary operators + - * / % **, unary minus, parentheses and "
        "spaces. Precedence from low to high: + and -; then * / %; then unary minus; "
        "then ** which is right-associative. / and % follow C: division truncates toward "
        "zero and the remainder takes the sign of the dividend. Do not use eval."
    ),
    typical=_expr_input,
    edges=lambda p: [
        ("-2**2",),
        ("2**3**2",),
        ("-7/2",),
        ("-7%3",),
        ("7%-3",),
        ("--3",),
        ("2*-3**2",),
        ("(1+2)*3-4/5",),
    ],
    solve=_evaluate,
)


# -- strict roman numerals ------------------------------------------------------------

_NUMERALS = (
    (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"),
    (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
)  # fmt: skip


def to_roman(n: int) -> str:
    out = []
    for value, symbol in _NUMERALS:
        count, n = divmod(n, value)
        out.append(symbol * count)
    return "".join(out)


_CANONICAL = {to_roman(n): n for n in range(1, 4000)}


_ROMAN_EDGES = (
    "MCMXCIV", "IIII", "VV", "IC", "XM", "MMMM", "IIV",
    "", "XLIX", "CDXC", "LC", "DM", "iv", "MMMCMXCIX",
)  # fmt: skip


def _roman_strict(p: Params, args: Args) -> int | None:
    (text,) = args
    return _CANONICAL.get(text)


def _roman_input(rng: Random, p: Params) -> Args:
    numeral = to_roman(rng.randint(1, 3999))
    roll = rng.random()
    if roll < 0.45 or len(numeral) < 2:
        return (numeral,)
    i = rng.randrange(len(numeral))
    if roll < 0.65:  # repeat a symbol
        return (numeral[:i] + numeral[i] + numeral[i:],)
    if roll < 0.8:  # swap two neighbours
        j = min(i + 1, len(numeral) - 1)
        chars = list(numeral)
        chars[i], chars[j] = chars[j], chars[i]
        return ("".join(chars),)
    if roll < 0.9:
        return (numeral.lower(),)
    return (numeral[:i] + rng.choice("IVXLCDM") + numeral[i:],)


ROMAN_STRICT = Family(
    name="roman_strict",
    fn="from_roman",
    signature="def from_roman(text: str) -> int | None",
    params=lambda rng: {},
    describe=lambda p: (
        "Convert an uppercase Roman numeral to an integer in 1..3999. Return None for any "
        "string that is not a valid numeral in standard subtractive form."
    ),
    typical=_roman_input,
    edges=lambda p: [(numeral,) for numeral in _ROMAN_EDGES],
    solve=_roman_strict,
)


# -- business days ---------------------------------------------------------------------


def _business_days(p: Params, args: Args) -> int:
    start_s, end_s, holidays = args
    start, end = dt.date.fromisoformat(start_s), dt.date.fromisoformat(end_s)
    if end < start:
        return -_business_days(p, (end_s, start_s, holidays))
    off = {dt.date.fromisoformat(h) for h in holidays}
    days = (start + dt.timedelta(n) for n in range((end - start).days))
    return sum(1 for day in days if day.weekday() < 5 and day not in off)


def _business_input(rng: Random, p: Params) -> Args:
    start = dt.date(2024, 1, 1) + dt.timedelta(rng.randint(0, 900))
    end = start + dt.timedelta(rng.randint(-25, 45))
    low = min(start, end)
    holidays = [
        (low + dt.timedelta(rng.randint(-3, 50))).isoformat() for _ in range(rng.randint(0, 5))
    ]
    if holidays and rng.random() < 0.3:
        holidays.append(rng.choice(holidays))  # duplicates happen in real calendars
    return (start.isoformat(), end.isoformat(), holidays)


BUSINESS_DAYS = Family(
    name="business_days",
    fn="business_days",
    signature="def business_days(start: str, end: str, holidays: list[str]) -> int",
    params=lambda rng: {},
    describe=lambda p: (
        "Count the business days in the half-open range [start, end): days Monday to "
        "Friday that are not in `holidays`. Dates are ISO strings (YYYY-MM-DD). If end is "
        "before start, return the negative of business_days(end, start, holidays)."
    ),
    typical=_business_input,
    edges=lambda p: [
        ("2025-03-03", "2025-03-03", []),
        ("2025-03-07", "2025-03-10", []),
        ("2025-03-10", "2025-03-03", ["2025-03-05"]),
        ("2025-03-03", "2025-03-17", ["2025-03-08", "2025-03-05", "2025-03-05"]),
        ("2024-02-26", "2024-03-04", ["2024-02-29"]),
    ],
    solve=_business_days,
)


HARD_FAMILIES: tuple[Family, ...] = (SEMVER, CSV, EXPR, ROMAN_STRICT, BUSINESS_DAYS)
