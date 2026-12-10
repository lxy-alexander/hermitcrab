"""The gate: decides, independently of the refiner, whether an edit stays."""

from hermitcrab.gate.acceptance import Decision, Rule, Stats, decide, summarize
from hermitcrab.gate.auditor import Audit, Auditor
from hermitcrab.gate.checks import static_violations
from hermitcrab.gate.evaluator import Comparison, Evaluator, SeedLedger
from hermitcrab.gate.gate import Gate, Stage, Verdict

__all__ = [
    "Audit",
    "Auditor",
    "Comparison",
    "Decision",
    "Evaluator",
    "Gate",
    "Rule",
    "SeedLedger",
    "Stage",
    "Stats",
    "Verdict",
    "decide",
    "static_violations",
    "summarize",
]
