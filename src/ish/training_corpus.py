"""Resolve one account's eligible, verified examples from a registry snapshot."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib

import numpy as np

from .account_mailbox import mailbox_binding
from .embedding_compatibility import PROFILES, embedding_input, has_embedding_input
from .index_library import discovery_keys, examples_in_scope, matches_index_content_key, scoped_id
from .message_library import LibraryExample, examples_in_library
from .registry_embeddings import Selection, cached_vector, selection_in_scope
from .training_library import archive_library


@dataclass(frozen=True)
class TrainingScope:
    """Identify the mailbox, current destinations and activation used for a model."""

    binding: str
    revision: str
    selection: Selection | None
    destinations: tuple[str, ...]
    generations: dict[str, int]
    index: int | None


def resolve_scope(db, registry, owner, account):
    """Use only destinations from the latest index discovery for this destination policy."""
    index, settings = scoped_id(db, registry, owner, account)
    binding = mailbox_binding(settings.values)
    generations = {} if index is None else dict(db.execute(
        """SELECT name, CASE WHEN disappeared=0 THEN validity END
           FROM index_folders WHERE scope=? AND revision IN (?, ?)
           AND eligible=1 AND listed=1 ORDER BY name""", (index, *discovery_keys(settings)),
    ))
    selection = selection_in_scope(db, owner, account, binding)
    scope = TrainingScope(binding, settings.revision, selection, tuple(generations), generations, index)
    return scope, index, settings


def _label_exclusion(example, corrected, destinations):
    """Apply correction precedence and reject unresolved or ineligible labels."""
    if example.state == "retired" or (example.retained and example.key in corrected):
        return "retired"
    if example.state in ("ambiguous", "ish_move"):
        return example.state
    if not example.label or example.state not in ("imported", "observed", "manual_correction"):
        return "missing_label"
    if example.label not in destinations:
        return "ineligible_destination"
    return None


def collect(db, owner, account, scope, index, settings):
    """Count all rows and select at most one label and vector per exact provider input."""
    archived = archive_library(db, owner, account, scope.binding)
    library = archived[0] if archived else None
    excluded = Counter()

    def invalid_observation():
        """Count a damaged copy without letting it influence the training labels."""
        excluded["incompatible_input"] += 1

    retained = list(examples_in_library(db, owner, account, None, settings, library, operating=True))
    copies = [
        LibraryExample(copy.message.hash(), copy.message, copy.label, copy.state, copy)
        for copy in examples_in_scope(db, index, settings, owner, account, on_invalid=invalid_observation)
    ] if index is not None else []
    corrected = {item.key for item in copies if item.state == "manual_correction"}
    report = {"retained": len(retained), "indexed": len(copies) + excluded["incompatible_input"], "eligible": 0}
    eligible_by_source = Counter()
    ambiguous_keys = {item.key for item in copies if item.state == "ambiguous"} - corrected
    groups = defaultdict(list)
    selection = scope.selection
    profile = PROFILES.get(selection.profile) if selection and not selection.held else None
    for example in retained + copies:
        if example.retained and not matches_index_content_key(example.key, example.message):
            excluded["incompatible_input"] += 1
            continue
        reason = _label_exclusion(example, corrected, scope.destinations)
        if reason is None:
            if example.key in ambiguous_keys:
                reason = "ambiguous"
            elif profile is None:
                reason = "inactive_profile"
            elif not has_embedding_input(example.message, profile):
                reason = "incompatible_input"
            else:
                text, digest = embedding_input(example.message, profile)
                groups[digest, text].append(example)
        if reason:
            excluded[reason] += 1

    vectors, labels = [], []
    fingerprint = hashlib.sha256()
    for (digest, _), examples in sorted(groups.items()):
        folders = {item.label for item in examples}
        if len(folders) != 1:
            excluded["ambiguous"] += len(examples)
            continue
        example = examples[0]
        selected = cached_vector(db, selection, profile, example.message)
        if selected is None:
            excluded["missing_vector"] += len(examples)
            continue
        if len(examples) > 1:
            excluded["duplicate_input"] += len(examples) - 1
        label = folders.pop()
        source = "retained" if example.retained else example.state
        fingerprint.update(bytes.fromhex(digest))
        fingerprint.update(label.encode() + b"\0")
        fingerprint.update(selected)
        vectors.append(np.frombuffer(selected, dtype="<f8"))
        labels.append(label)
        eligible_by_source[source] += 1
    report.update(excluded=dict(excluded), eligible=len(labels), eligible_by_source=dict(eligible_by_source))
    return vectors, labels, report, fingerprint.hexdigest()
