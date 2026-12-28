"""Inspect stored synthetic vectors through the production integrity check."""

import numpy as np

from ish.embedding_compatibility import PROFILES
from ish.registry_embeddings import cached_vector, selection_in_scope


def stored_generated_vector(registry, owner, account, binding, profile, message):
    """Read the exact generated vector bytes for a fixture scope and input."""
    selected = PROFILES[profile]
    with registry._connect(read_only=True) as db:
        scope = selection_in_scope(db, owner, account, binding)
        raw = cached_vector(db, scope, selected, message)
    return np.frombuffer(raw, dtype="<f8") if raw is not None else None
