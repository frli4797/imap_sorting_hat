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


@dataclass
class Corpus:
    """Keep the base separate from candidate vectors and unconfirmed absences."""

    vectors: list
    labels: list[str]
    inputs: list[int]
    missing: Counter
    temporary: dict
    history: dict
    report: dict
    digest: str


def _candidates(examples, generations, excluded):
    """Keep independent base labels or a single unambiguous historical input."""
    base, past = [], []
    for example in examples:
        if example.retained or (example.state == "observed" and example.observation.absent_checks >= 2):
            past.append(example)
        else:
            base.append(example)
    # Even a deferred class or a single absence reserves its input across folders.
    if base:
        if past:
            excluded["history_reserved"] += len(past)
    elif len({row.label for row in past}) > 1:
        excluded["history_conflict"] += len(past)
        return [], False

    candidates = []
    for example in base or past:
        if not generations.get(example.label):
            excluded["ineligible_destination"] += 1
        elif (example.state == "observed"
              and example.observation.uidvalidity != generations[example.label]):
            excluded["old_generation"] += 1
        else:
            candidates.append(example)
    if not base and len(candidates) > 1:
        excluded["history_duplicate"] += len(candidates) - 1
        # Library readers order imports by key and indexed observations by ID.
        candidates = [min(candidates, key=lambda row: row.retained)]
    return candidates, bool(base)


def collect(db, owner, account, scope, index, settings):
    """Group verified inputs before deciding if history can supply one fit row."""
    counts, excluded, eligible_by_source = Counter(), Counter(), Counter()
    groups, missing = defaultdict(list), Counter()
    temporary = defaultdict(list)
    history = defaultdict(lambda: {"indexed": [], "retained": []})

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
        candidates, base = _candidates(examples, scope.generations, excluded)
        if not candidates:
            continue
        cached = cached_vector(db, selection, profile, candidates[0].message)
        if cached is None:
            excluded["missing_vector"] += len(candidates)
            if base:
                missing.update(e.label for e in candidates if e.state != "observed" or not e.observation.absent_checks)
            continue
        fingerprint.update(json.dumps((digest, text), ensure_ascii=True).encode())
        fingerprint.update(cached)
        vector = np.frombuffer(cached, dtype="<f8")
        for example in candidates:
            obs = example.observation
            identity = ("retained", example.key) if example.retained else ("indexed", obs.observation_id)
            absence = obs.absent_checks if example.state == "observed" else None
            fingerprint.update(json.dumps((identity, example.label, example.state, absence)).encode())
            if not base:
                history[example.label]["retained" if example.retained else "indexed"].append(vector)
            elif absence == 1:
                excluded["temporary_absence"] += 1
                temporary[example.label].append(group)
            else:
                vectors.append(vector)
                labels.append(example.label)
                inputs.append(group)
                eligible_by_source[example.state] += 1
    report = {"retained": counts[True], "indexed": counts[False], "eligible": len(labels),
              "excluded": dict(excluded), "eligible_by_source": dict(eligible_by_source)}
    return Corpus(vectors, labels, inputs, missing, temporary, history, report, fingerprint.hexdigest())
