"""Inspect stored synthetic vectors through the production integrity check."""

import numpy as np

from ish.embedding_compatibility import PROFILES, embedding_input
from ish.embedding_recovery import _generated, _scope


def stored_generated_vector(registry, owner, account, binding, profile, message):
    """Read the exact generated vector bytes for a fixture scope and input."""
    selected = PROFILES[profile]
    _, digest = embedding_input(message, selected)
    with registry._connect(read_only=True) as db:
        scope = _scope(db, owner, account, binding)
        raw = _generated(db, scope.id, selected, digest) if scope else None
    return np.frombuffer(raw, dtype="<f8") if raw is not None else None
