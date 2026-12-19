"""Build proposals from one read-only mailbox pass using in-memory working data."""

import json
import logging
import os
import sys
from itertools import batched
from pathlib import Path
from time import monotonic

import numpy as np
from openai import OpenAI

from .account_mailbox import (
    account_connection, discover_folders, mailbox_binding, time_remaining, uid_field,
)
from .account_configuration import AccountConfigurationService, ConfigurationError
from .account_registry import AccountRegistry
from .imap import BODY_KEY, HEADER_KEY, parse_message
from .preview_runner import DEADLINE_SECONDS, MAX_DESTINATIONS, PreviewError
from .model_training import fit_classifier, split_training_data
from .move_store import MoveStore
from .settings import resolve_classification_thresholds
from .sorting_decision import confidence_decision, destination_rejection, rank_predictions

MAX_SOURCE_FOLDERS = 12
MAX_TRAINING_MESSAGES = 64
MIN_TRAINING_PER_DESTINATION = 2
MAX_SOURCE_MESSAGES = 40
MAX_TRAINING_PER_DESTINATION = 8
UID_WINDOW = 1000
MAX_EMBEDDING_CHARACTERS = 6000
FETCH_PARTS = {HEADER_KEY: 4096, BODY_KEY: 65536}
FETCH_FIELDS = [
    field.replace(b"BODY[", b"BODY.PEEK[", 1) + f"<0.{size}>".encode("ascii")
    for field, size in FETCH_PARTS.items()
]


def _message_text(parts: dict) -> str | None:
    """Normalize partial FETCH keys and extract bounded embedding input."""
    normalized = {}
    parts = {key.replace(b'"', b""): value for key, value in parts.items() if isinstance(key, bytes)}
    for key, size in FETCH_PARTS.items():
        value = parts.get(key + b"<0>", parts.get(key))
        if isinstance(value, bytes):
            normalized[key] = value[:size]
    if not normalized:
        return None
    try:
        return parse_message(normalized).embedding_text()[:MAX_EMBEDDING_CHARACTERS]
    except (ValueError, TypeError, LookupError, RecursionError):
        return None


def _read_folder(imap, folder: str, *, unread: bool, cap: int, deadline: float, state=None):
    """Select read-only, read a bounded UID range, and confirm UIDVALIDITY."""
    time_remaining(deadline)
    try:
        selected = imap.select_folder(folder, readonly=True)
        validity = uid_field(selected, b"UIDVALIDITY", "uidvalidity_unavailable")
        if b"UIDNOTSTICKY" in selected:
            raise PreviewError("uidvalidity_unavailable")
        next_uid = uid_field(selected, b"UIDNEXT", "mailbox_read_failed")
        newest = next_uid - 1
        highest = state.source_ceiling(folder, validity, newest) if unread and state is not None else newest
        first = max(1, highest - UID_WINDOW + 1)
        found = []
        if highest >= first:
            criteria = ["UID", f"{first}:{highest}"]
            if unread:
                criteria.append("UNSEEN")
            if unread or state is not None:
                criteria.append("UNDELETED")
            time_remaining(deadline)
            found = sorted(
                {uid for uid in imap.search(criteria) if first <= uid <= highest}, reverse=True
            )
        uids = found[:cap]
        time_remaining(deadline)
        texts = {} if state is None else {
            uid: text for uid in uids if (text := state.cached_text(folder, validity, uid)) is not None
        }
        missing = [uid for uid in uids if uid not in texts]
        messages = imap.fetch(missing, FETCH_FIELDS) if missing else {}
        time_remaining(deadline)
        try:
            current = imap.folder_status(folder, ["UIDVALIDITY"])
        except Exception:
            raise PreviewError("uidvalidity_unavailable") from None
        if uid_field(current, b"UIDVALIDITY", "uidvalidity_unavailable") != validity:
            raise PreviewError("uidvalidity_unavailable")
    except PreviewError:
        raise
    except Exception:
        raise PreviewError("mailbox_read_failed") from None
    texts.update({uid: _message_text(messages[uid]) for uid in missing if uid in messages})
    if state is not None:
        state.remember_texts(folder, validity, texts)
        if unread:
            remaining_ceiling = uids[-1] - 1 if len(found) > cap else first - 1
            state.advance_source(folder, validity, remaining_ceiling)
    return validity, uids, texts, (highest < newest or first > 1 or len(found) > cap)


def _embed(client, model: str, texts: list[str], deadline: float) -> list:
    """Embed bounded batches with the remaining request timeout and no retry."""
    vectors = []
    for batch in batched(texts, 16):
        timeout = time_remaining(deadline)
        try:
            response = client.embeddings.create(input=list(batch), model=model, timeout=timeout)
            items = sorted(response.data, key=lambda item: item.index)
            if [item.index for item in items] != list(range(len(batch))):
                raise ValueError
            matrix = np.array([item.embedding for item in items], dtype=float)
            if matrix.ndim != 2 or not matrix.shape[1] or not np.isfinite(matrix).all():
                raise ValueError
            vectors.extend(matrix)
        except Exception:
            raise PreviewError("embedding_failed") from None
    return vectors


def _preview(imap, config: dict, deadline: float, *, state=None) -> dict:
    """Inspect unread mail, train an ephemeral model, and emit proposals only."""
    thresholds, invalid_overrides = resolve_classification_thresholds(config, os.environ)
    if state is not None and invalid_overrides:
        raise PreviewError("configuration_invalid")
    try:
        probability = float(thresholds["classification_probability_threshold"])
        gap = float(thresholds["classification_runner_up_gap_threshold"])
    except (TypeError, ValueError):
        raise PreviewError("configuration_invalid") from None
    if not (0 <= probability <= 1 and 0 <= gap <= 1):
        raise PreviewError("configuration_invalid")

    folders = discover_folders(imap, config, deadline)
    if not folders.scan_folders:
        raise PreviewError("sources_unavailable")
    sources = []
    source_folders = folders.scan_folders if state is None else state.ordered_sources(folders.scan_folders)
    limited = len(source_folders) > MAX_SOURCE_FOLDERS
    for folder in source_folders[:MAX_SOURCE_FOLDERS]:
        remaining = MAX_SOURCE_MESSAGES - len(sources)
        if not remaining:
            limited = True
            break
        validity, uids, texts, truncated = _read_folder(
            imap, folder, unread=True, cap=remaining, deadline=deadline, state=state,
        )
        limited |= truncated
        sources.extend((folder, validity, uid, texts.get(uid)) for uid in uids)

    source_truncated = limited
    decisions = []
    training_count = 0
    destination_generations = {}
    readable = [entry for entry in sources if entry[3] is not None]
    if readable:
        destinations = folders.training_folders
        if len(destinations) > MAX_DESTINATIONS:
            raise PreviewError("destination_limit_exceeded")
        if len(destinations) < 2:
            raise PreviewError("training_unavailable")
        per_destination = min(MAX_TRAINING_PER_DESTINATION, MAX_TRAINING_MESSAGES // len(destinations))
        training_texts, labels = [], []
        for folder in destinations:
            generation, _, texts, truncated = _read_folder(
                imap, folder, unread=False, cap=per_destination, deadline=deadline, state=state,
            )
            destination_generations[folder] = generation
            limited |= truncated
            usable = [text for text in texts.values() if text is not None]
            if len(usable) < MIN_TRAINING_PER_DESTINATION:
                raise PreviewError("training_unavailable")
            training_texts.extend(usable)
            labels.extend([folder] * len(usable))

        training_count = len(labels)
        key = config.get("openai_api_key")
        model = config.get("openai_model", "text-embedding-ada-002")
        if not isinstance(key, str) or not key or not isinstance(model, str) or not model:
            raise PreviewError("configuration_invalid")
        time_remaining(deadline)
        try:
            client = OpenAI(api_key=key, max_retries=0)
        except Exception:
            raise PreviewError("embedding_failed") from None
        source_texts = [entry[3] for entry in readable]
        try:
            if state is None:
                training_vectors = _embed(client, model, training_texts, deadline)
                source_vectors = _embed(client, model, source_texts, deadline)
            else:
                vectors = state.embed(training_texts + source_texts, lambda texts: _embed(client, model, texts, deadline))
                training_vectors, source_vectors = vectors[:training_count], vectors[training_count:]
        finally:
            client.close()

        time_remaining(deadline)
        try:
            if state is None:
                X_train, _, y_train, _ = split_training_data(np.asarray(training_vectors), np.asarray(labels))
                classifier = fit_classifier(X_train, y_train)
                probabilities = classifier.predict_proba(source_vectors)
            else:
                classifier, probabilities = state.predict(
                    training_vectors, labels, destination_generations, source_vectors,
                )
            predictions = iter(probabilities)
        except (ValueError, TypeError):
            raise PreviewError("training_unavailable") from None

    allowed = set(folders.move_targets)
    for folder, validity, uid, text in sources:
        destination = confidence = None
        reason = "message_unavailable"
        if text is not None:
            ranks = rank_predictions(next(predictions), classifier.classes_)
            reason, confidence, _, _ = confidence_decision(ranks, probability, gap)
            if reason == "confident":
                candidate = str(ranks[0][1])
                rejection = destination_rejection(folder, candidate, allowed)
                if rejection is None:
                    destination = candidate
                else:
                    reason = rejection
        decisions.append({
            "source_folder": folder, "uidvalidity": validity, "uid": uid,
            "destination": destination, "confidence": confidence, "reason": reason,
        })

    time_remaining(deadline)
    proposed = sum(item["destination"] is not None for item in decisions)
    return {
        "counts": {"examined": len(decisions), "proposed": proposed,
                   "skipped": len(decisions) - proposed, "training": training_count},
        "limit_reached": limited,
        **({"source_coverage_truncated": source_truncated} if state is not None else {}),
        "decisions": decisions,
        "_mailbox_binding": mailbox_binding(config),
        "_destination_generations": destination_generations,
    }


def preview_account(registry, owner: str, account: str) -> dict:
    """Preview an authorized account at its verified effective revision."""
    deadline = monotonic() + DEADLINE_SECONDS
    config, revision = sorting_account_config(registry, owner, account)
    MoveStore(registry).learn_mailbox_binding(config)
    return {**simulate_sorting(config, deadline), "_configuration_revision": revision}


def sorting_account_config(registry, owner, account, *, require_imported=False):
    """Resolve the same credentials and settings for either read-only sorter entry point."""
    try:
        return AccountConfigurationService(registry).network_config(
            owner, account, include_embeddings=True, require_imported=require_imported,
        )
    except ConfigurationError as exc:
        raise PreviewError(exc.code) from None


def simulate_sorting(config, deadline, *, state=None):
    """Fit and rank one bounded read-only pass with fresh mailbox generations."""
    with account_connection(config, deadline) as imap:
        return _preview(imap, config, deadline, state=state)


def main() -> None:
    """Provide one bounded preview result to the API process on stdout."""
    logging.disable(logging.CRITICAL)
    try:
        registry_path, owner, account = json.load(sys.stdin)
        result = preview_account(AccountRegistry(Path(registry_path)), owner, account)
        envelope = {"result": result}
    except PreviewError as exc:
        envelope = {"error": exc.code}
    except Exception:
        envelope = {"error": "preview_failed"}
    print(json.dumps(envelope, allow_nan=False))


if __name__ == "__main__":
    main()
