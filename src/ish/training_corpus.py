"""Resolve one account's eligible, verified examples from a registry snapshot."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib

import numpy as np

from .account_mailbox import mailbox_binding
from .embedding_compatibility import PROFILES
from .embedding_recovery import _approved, _generated, _has_input, _input, _library, _scope
from .index_library import discovery_keys, examples_in_scope, scoped_id
from .message import Message
from .training_library import TrainingConflict


@dataclass(frozen=True)
class TrainingScope:
    """Identify the mailbox, current destinations and activation used for a model."""

    binding: str
    revision: str
    selection: tuple | None
    destinations: tuple[str, ...]
    generations: dict[str, int]
    index: int | None
    archive: tuple | None


def resolve_scope(db, registry, owner, account):
    """Use only destinations from the latest index discovery for this destination policy."""
    index, settings = scoped_id(db, registry, owner, account)
    binding = mailbox_binding(settings.values)
    generations = {} if index is None else dict(db.execute(
        """SELECT name, CASE WHEN disappeared=0 THEN validity END
           FROM index_folders WHERE scope=? AND revision IN (?, ?)
           AND eligible=1 AND listed=1 ORDER BY name""", (index, *discovery_keys(settings)),
    ))
    selection = _scope(db, owner, account, binding)
    archive = _library(db, owner, account, binding) if selection and selection.archive_enabled else None
    scope = TrainingScope(binding, settings.revision, selection, tuple(generations), generations, index, archive)
    return scope, index, settings


@dataclass(frozen=True)
class Example:
    """One retained label or indexed observation with its provenance."""

    key: str
    message: Message
    label: str | None
    state: str
    retained: bool


def _archive_examples(db, library):
    """Read preserved labels without editing the import receipt."""
    if library:
        for key, sender, to, subject, body, folder, state in db.execute(
            """SELECT c.msg_hash, c.from_addr, c.to_addr, c.subject, c.body, l.folder, l.state
               FROM training_content c JOIN training_labels l USING (library_id, msg_hash)
               WHERE c.library_id=? ORDER BY c.msg_hash""", (library,),
        ):
            yield Example(key, Message(None, sender, to, subject, body), folder, state, True)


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


def _vector(db, selection, profile, library, example, digest):
    """Read a verified vector or distinguish missing data from incompatible evidence."""
    archive = library if selection.archive_enabled else None
    raw = _approved(db, archive, profile, example.key, digest) if archive else None
    if raw is not None:
        return raw, None
    try:
        raw = _generated(db, selection.id, profile, digest)
    except TrainingConflict:
        return None, "incompatible_vector"
    if raw is not None:
        return raw, None
    other = db.execute(
        "SELECT 1 FROM generated_training_vectors WHERE scope_id=? AND input_digest=? LIMIT 1",
        (selection.id, digest),
    ).fetchone()
    archived = library and db.execute(
        "SELECT 1 FROM training_embeddings WHERE library_id=? AND msg_hash=? LIMIT 1",
        (library, example.key),
    ).fetchone()
    return None, "incompatible_vector" if other or archived else "missing_vector"


def collect(db, owner, account, scope, index, settings):
    """Count all rows and select at most one label and vector per exact provider input."""
    archived = _library(db, owner, account, scope.binding)
    library = archived[0] if archived else None
    copies = [
        Example(item.message.hash(), item.message, item.label, item.state, False)
        for item in examples_in_scope(db, index, settings, owner, account)
    ] if index is not None else []
    corrected = {item.key for item in copies if item.state == "manual_correction"}
    retained = list(_archive_examples(db, library))
    report = {"retained": len(retained), "indexed": len(copies), "eligible": 0}
    excluded = Counter()
    eligible_by_source = Counter()
    ambiguous_keys = {item.key for item in copies if item.state == "ambiguous"} - corrected
    groups = defaultdict(list)
    selection = scope.selection
    profile = PROFILES.get(selection.profile) if selection else None
    if selection is None or not selection.archive_enabled:
        if retained:
            excluded["archive_inactive"] = len(retained)
        retained = []
    for example in retained + copies:
        reason = _label_exclusion(example, corrected, scope.destinations)
        if reason is None:
            if example.key in ambiguous_keys:
                reason = "ambiguous"
            elif profile is None:
                reason = "inactive_profile"
            elif example.message.hash() != example.key or not _has_input(example.message, profile):
                reason = "incompatible_input"
            else:
                _, digest = _input(example.message, profile)
                groups[digest].append(example)
        if reason:
            excluded[reason] += 1

    vectors, labels = [], []
    fingerprint = hashlib.sha256()
    for digest, examples in sorted(groups.items()):
        folders = {item.label for item in examples}
        if len(folders) != 1:
            excluded["ambiguous"] += len(examples)
            continue
        selected = None
        for example in examples:
            raw, reason = _vector(db, selection, profile, library, example, digest)
            if reason:
                excluded[reason] += 1
            elif selected is None:
                selected = raw
                source = "retained" if example.retained else example.state
            else:
                excluded["duplicate_input"] += 1
        if selected is not None:
            label = folders.pop()
            fingerprint.update(bytes.fromhex(digest))
            fingerprint.update(label.encode() + b"\0")
            fingerprint.update(selected)
            vectors.append(np.frombuffer(selected, dtype="<f8"))
            labels.append(label)
            eligible_by_source[source] += 1
    report.update(excluded=dict(excluded), eligible=len(labels), eligible_by_source=dict(eligible_by_source))
    return vectors, labels, report, fingerprint.hexdigest()
