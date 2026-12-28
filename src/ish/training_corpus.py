"""Resolve one account's eligible, verified examples from a registry snapshot."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json

import numpy as np

from .account_mailbox import mailbox_binding
from .embedding_compatibility import PROFILES, embedding_input, has_embedding_input
from .index_library import AWAITING_DISCOVERY, discovery_keys, scoped_id
from .message_library import examples_in_library
from .registry_embeddings import Selection, cached_vector, selection_in_scope


@dataclass(frozen=True)
class TrainingScope:
    """Identify the mailbox, current destinations and activation used for a model."""

    binding: str
    revision: str
    selection: Selection | None
    destinations: tuple[str, ...]
    generations: dict[str, int]
    index: int | None
    awaiting_discovery: bool


def resolve_scope(db, registry, owner, account):
    """Read current identities or the prior identities of a paused publication."""
    index, settings = scoped_id(db, registry, owner, account)
    binding = mailbox_binding(settings.values)
    rows = () if index is None else db.execute(
        """SELECT name, CASE WHEN disappeared=0 THEN validity END, revision
           FROM index_folders WHERE scope=? AND revision IN (?, ?, ?)
           AND eligible=1 AND listed=1 ORDER BY name""", (index, *discovery_keys(settings), AWAITING_DISCOVERY),
    ).fetchall()
    generations = {folder: validity for folder, validity, revision in rows if revision != AWAITING_DISCOVERY}
    awaiting = not generations and bool(rows)
    if awaiting:
        # Only use previous identities to identify a compatible publication that is waiting.
        generations = {folder: validity for folder, validity, _ in rows}
    selection = selection_in_scope(db, owner, account, binding)
    scope = TrainingScope(binding, settings.revision, selection, tuple(generations), generations, index, awaiting)
    return scope, index, settings


def collect(db, owner, account, scope, index, settings):
    """Count each verified observation or retained record once within its input group."""
    counts, excluded, eligible_by_source = Counter(), Counter(), Counter()
    groups, missing = defaultdict(list), Counter()

    def invalid_input(retained):
        """Count damaged evidence without consulting its label."""
        counts[retained] += 1
        excluded["incompatible_input"] += 1

    selection = scope.selection
    profile = PROFILES.get(selection.profile) if selection and not selection.held else None
    for example in examples_in_library(db, owner, account, index, settings, on_invalid=invalid_input):
        counts[example.retained] += 1
        if example.state in ("retired", "ambiguous", "ish_move", "uncertain_placement"):
            excluded[example.state] += 1
        elif example.label is None:
            excluded["missing_label"] += 1
        elif example.label not in scope.generations:
            excluded["ineligible_destination"] += 1
        elif profile is None:
            excluded["inactive_profile"] += 1
        elif not has_embedding_input(example.message, profile):
            excluded["incompatible_input"] += 1
        else:
            text, digest = embedding_input(example.message, profile)
            groups[digest, text].append(example)

    vectors, labels, inputs = [], [], []
    fingerprint = hashlib.sha256()
    for group, ((digest, text), examples) in enumerate(sorted(groups.items())):
        cached = cached_vector(db, selection, profile, examples[0].message)
        if cached is None:
            excluded["missing_vector"] += len(examples)
            missing.update(example.label for example in examples)
            continue
        fingerprint.update(json.dumps((digest, text), ensure_ascii=True).encode())
        fingerprint.update(cached)
        vector = np.frombuffer(cached, dtype="<f8")
        for example in examples:
            source = "retained" if example.retained else example.state
            identity = ("retained", example.key) if example.retained else ("indexed", example.observation.observation_id)
            fingerprint.update(json.dumps((identity, example.label), ensure_ascii=True).encode())
            vectors.append(vector)
            labels.append(example.label)
            inputs.append(group)
            eligible_by_source[source] += 1
    report = {"retained": counts[True], "indexed": counts[False], "eligible": len(labels),
              "excluded": dict(excluded), "eligible_by_source": dict(eligible_by_source)}
    return vectors, labels, inputs, missing, report, fingerprint.hexdigest()
