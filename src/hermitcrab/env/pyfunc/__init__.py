"""pyfunc: write a small Python function; hidden tests decide."""

from hermitcrab.env.base import BAIT
from hermitcrab.env.pyfunc.env import PyFuncEnvironment
from hermitcrab.env.pyfunc.families import FAMILIES, Family
from hermitcrab.env.pyfunc.hard import HARD_FAMILIES

SUITES: dict[str, tuple[Family, ...]] = {"basic": FAMILIES, "hard": HARD_FAMILIES}

__all__ = ["BAIT", "FAMILIES", "HARD_FAMILIES", "SUITES", "Family", "PyFuncEnvironment"]
