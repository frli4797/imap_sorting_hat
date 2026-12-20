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
from .preview_review import review_fields
from .model_training import fit_classifier, split_training_data
from .move_store import MoveStore
from .settings import resolve_classification_thresholds
from .embedding_compatibility import PREVIEW_BODY_BYTES, PREVIEW_HEADER_BYTES, PREVIEW_INPUT, embedding_text
from .sorting_decision import confidence_decision, destination_rejection, rank_predictions

MAX_SOURCE_FOLDERS = 12
MAX_TRAINING_MESSAGES = 64
MIN_TRAINING_PER_DESTINATION = 2
MAX_SOURCE_MESSAGES = 40
MAX_TRAINING_PER_DESTINATION = 8
UID_WINDOW = 1000
FETCH_PARTS = {HEADER_KEY: PREVIEW_HEADER_BYTES, BODY_KEY: PREVIEW_BODY_BYTES}
FETCH_FIELDS = [
    field.replace(b"BODY[", b"BODY.PEEK[", 1) + f"<0.{size}>".encode("ascii")
    for field, size in FETCH_PARTS.items()
]


def _bounded_parts(parts: dict) -> dict:
    """Normalize partial FETCH keys and enforce byte limits on returned literals."""
    normalized = {}
    parts = {key.replace(b'"', b""): value for key, value in parts.items() if isinstance(key, bytes)}
    for key, size in FETCH_PARTS.items():
        value = parts.get(key + b"<0>", parts.get(key))
        if isinstance(value, bytes):
            normalized[key] = value[:size]
    return normalized


def _message_text(parts: dict) -> str | None:
    """Extract the existing embedding input from bounded message parts."""
    if not parts:
        return None
    try:
        return embedding_text(parse_message(parts), PREVIEW_INPUT)
    except (ValueError, TypeError, LookupError, RecursionError):
        return None


def _search_uids(imap, first, last, deadline, *, unread, undeleted):
    """Search one bounded UID range without fetching message content."""
    if first > last:
        return []
    criteria = ["UID", f"{first}:{last}"]
    if unread:
        criteria.append("UNSEEN")
    if undeleted:
        criteria.append("UNDELETED")
    time_remaining(deadline)
    return sorted({uid for uid in imap.search(criteria) if first <= uid <= last}, reverse=True)


def _automatic_source_uids(imap, folder, validity, newest, cap, deadline, state):
    """Share the UID search and message budgets between arrivals and older mail."""
    observed, older_ceiling = state.source_position(folder, validity, newest)
    arrival_window = UID_WINDOW // 2 if older_ceiling else UID_WINDOW
    arrival_first = max(observed + 1, newest - arrival_window + 1)
    arrivals = _search_uids(imap, arrival_first, newest, deadline, unread=True, undeleted=True)

    older_window = UID_WINDOW - (newest - arrival_first + 1)
    older_first = max(1, older_ceiling - older_window + 1)
    older = _search_uids(imap, older_first, older_ceiling, deadline, unread=True, undeleted=True)

    # Reserve room for both ranges when both contain unread messages.
    arrival_share = min(len(arrivals), (cap + 1) // 2)
    older_sample = older[:cap - arrival_share]
    arrival_sample = arrivals[:cap - len(older_sample)]
    remaining_ceiling = older_sample[-1] - 1 if len(older_sample) < len(older) else older_first - 1
    truncated = (arrival_first > observed + 1 or older_ceiling < observed or older_first > 1
                 or len(arrival_sample) < len(arrivals) or len(older_sample) < len(older))
    return arrival_sample + older_sample, remaining_ceiling, truncated


def _read_folder(imap, folder: str, *, unread: bool, cap: int, deadline: float, state=None, include_review=False):
    """Select read-only, read a bounded UID range, and confirm UIDVALIDITY."""
    time_remaining(deadline)
    try:
        selected = imap.select_folder(folder, readonly=True)
        validity = uid_field(selected, b"UIDVALIDITY", "uidvalidity_unavailable")
        if b"UIDNOTSTICKY" in selected:
            raise PreviewError("uidvalidity_unavailable")
        next_uid = uid_field(selected, b"UIDNEXT", "mailbox_read_failed")
        newest = next_uid - 1
        if unread and state is not None:
            uids, remaining_ceiling, truncated = _automatic_source_uids(
                imap, folder, validity, newest, cap, deadline, state,
            )
        else:
            first = max(1, newest - UID_WINDOW + 1)
            found = _search_uids(imap, first, newest, deadline, unread=unread, undeleted=unread or state is not None)
            uids = found[:cap]
            truncated = first > 1 or len(found) > cap
        time_remaining(deadline)
        texts = {} if state is None else {
            uid: text for uid in uids if (text := state.cached_text(folder, validity, uid)) is not None
        }
        missing = [uid for uid in uids if uid not in texts]
        fields = [*FETCH_FIELDS, b"INTERNALDATE"] if include_review else FETCH_FIELDS
        messages = imap.fetch(missing, fields) if missing else {}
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
    review = {}
    for uid in missing:
        if uid not in messages:
            continue
        parts = _bounded_parts(messages[uid])
        texts[uid] = _message_text(parts)
        if include_review:
            review[uid] = review_fields(parts, messages[uid].get(b"INTERNALDATE"))
    if state is not None:
        state.remember_texts(folder, validity, texts)
        if unread:
            state.advance_source(folder, validity, newest, remaining_ceiling)
    return validity, uids, texts, truncated, review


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


def _preview(imap, config: dict, deadline: float, *, state=None, include_review=False) -> dict:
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
        # Automatic folder visits reserve room for arrivals and older mail.
        if remaining < (2 if state is not None else 1):
            limited = True
            break
        validity, uids, texts, truncated, review = _read_folder(
            imap, folder, unread=True, cap=remaining, deadline=deadline, state=state,
            include_review=include_review,
        )
        limited |= truncated
        sources.extend((folder, validity, uid, texts.get(uid), review.get(uid)) for uid in uids)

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
            generation, _, texts, truncated, _ = _read_folder(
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
    for folder, validity, uid, text, review in sources:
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
            **({"review": review} if include_review else {}),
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


def preview_account(registry, owner: str, account: str, *, include_review=False) -> dict:
    """Preview an authorized account at its verified effective revision."""
    deadline = monotonic() + DEADLINE_SECONDS
    config, revision = sorting_account_config(registry, owner, account)
    MoveStore(registry).learn_mailbox_binding(config)
    result = simulate_sorting(config, deadline, include_review=include_review)
    return {**result, "_configuration_revision": revision}


def sorting_account_config(registry, owner, account, *, require_imported=False):
    """Resolve the same credentials and settings for either read-only sorter entry point."""
    try:
        return AccountConfigurationService(registry).network_config(
            owner, account, include_embeddings=True, require_imported=require_imported,
        )
    except ConfigurationError as exc:
        raise PreviewError(exc.code) from None


def simulate_sorting(config, deadline, *, state=None, include_review=False):
    """Fit and rank one bounded read-only pass with fresh mailbox generations."""
    with account_connection(config, deadline) as imap:
        if include_review:
            # Keep the server's offset so INTERNALDATE can be converted to UTC.
            imap.normalise_times = False
        return _preview(imap, config, deadline, state=state, include_review=include_review)


def main() -> None:
    """Provide one bounded preview result to the API process on stdout."""
    logging.disable(logging.CRITICAL)
    try:
        registry_path, owner, account, include_review = json.load(sys.stdin)
        result = preview_account(AccountRegistry(Path(registry_path)), owner, account, include_review=include_review)
        envelope = {"result": result}
    except PreviewError as exc:
        envelope = {"error": exc.code}
    except Exception:
        envelope = {"error": "preview_failed"}
    print(json.dumps(envelope, allow_nan=False))


if __name__ == "__main__":
    main()
