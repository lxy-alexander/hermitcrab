"""Identifiers: content hashes for immutable things, fresh ids for events."""

from __future__ import annotations

import hashlib
import secrets
import time
from typing import Any

from hermitcrab.util.jsonio import canonical


def content_id(obj: Any, *, length: int = 12) -> str:
    """Hash of the canonical JSON form: equal content, equal id."""
    return hashlib.sha256(canonical(obj).encode()).hexdigest()[:length]


def fresh_id(prefix: str) -> str:
    """Sortable, unique id for an event such as a refinement or a trajectory."""
    return f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"
