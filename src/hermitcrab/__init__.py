"""hermitcrab: a self-improving agent that keeps its body and upgrades its shell.

The model weights never change. What evolves is the *shell*: the editable harness
state (prompt overlay, skills, memories, subagents). A refiner proposes one small
edit at a time, a gate the refiner cannot reach decides whether it stays, and
every accepted edit is a versioned refinement that can be reverted by id.
"""

__version__ = "0.1.0"
