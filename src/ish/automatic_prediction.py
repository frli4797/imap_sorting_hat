"""Score a bounded unread scan using the published classifier and verified vectors."""

from itertools import batched

import numpy as np

from .account_indexing import FETCH_BATCH, MESSAGE_BYTES, _FIELDS
from .account_mailbox import account_connection, discover_folders, time_remaining, uid_field
from .automatic_model import verify_publication
from .automatic_state import source_uids
from .embedding_compatibility import PROFILES
from .embedding_recovery import _candidate
from .folders import mailbox_name_key
from .imap import BODY_KEY, HEADER_KEY, parse_message
from .move_apply import StaleMove, verify_training_folders
from .preview_runner import PreviewError
from .sorting_decision import confidence_decision, destination_rejection, rank_predictions
from .training_library import TrainingConflict

MAX_SOURCE_FOLDERS = 12
MAX_SOURCE_MESSAGES = 40


def _full_messages(imap, uids, deadline):
    """Read full PEEK parts within bounds even when RFC822.SIZE is underestimated."""
    messages = {}
    for batch in batched(uids, FETCH_BATCH):
        time_remaining(deadline)
        sizes = imap.fetch(list(batch), ["RFC822.SIZE"])
        bounded = [uid for uid in batch if type(size := sizes.get(uid, {}).get(b"RFC822.SIZE")) is int
                   and 0 <= size <= MESSAGE_BYTES]
        if not bounded:
            continue
        time_remaining(deadline)
        parts = imap.fetch(bounded, _FIELDS)
        for uid in bounded:
            raw = {key.replace(b'"', b""): value for key, value in parts.get(uid, {}).items()}
            header, body = raw.get(HEADER_KEY), raw.get(BODY_KEY)
            # IMAPClient checks the wire literal length. Keep RFC822.SIZE as
            # a lower bound and require the unoffset response keys for both parts.
            if (type(header) is bytes and type(body) is bytes
                    and len(header) <= MESSAGE_BYTES
                    and sizes[uid][b"RFC822.SIZE"] <= len(body) <= MESSAGE_BYTES):
                try:
                    messages[uid] = parse_message(raw)
                except (ValueError, TypeError, LookupError, RecursionError):
                    continue
    return messages


def _read_sources(config, deadline, state, generations):
    """Check current destination namespaces before touching any source content."""
    sources = []
    with account_connection(config, deadline) as imap:
        folders = discover_folders(imap, config, deadline)
        try:
            verify_training_folders(imap, folders, generations, deadline)
            if not folders.scan_folders:
                raise PreviewError("sources_unavailable")
            ordered = state.ordered_sources(folders.scan_folders)
            limited = len(ordered) > MAX_SOURCE_FOLDERS
            for folder in ordered[:MAX_SOURCE_FOLDERS]:
                cap = MAX_SOURCE_MESSAGES - len(sources)
                if cap < 2:
                    limited = True
                    break
                time_remaining(deadline)
                selected = imap.select_folder(folder, readonly=True)
                validity = uid_field(selected, b"UIDVALIDITY", "uidvalidity_unavailable")
                if b"UIDNOTSTICKY" in selected:
                    raise PreviewError("uidvalidity_unavailable")
                newest = uid_field(selected, b"UIDNEXT", "mailbox_read_failed") - 1
                uids, ceiling, truncated = source_uids(imap, folder, validity, newest, cap, deadline, state)
                messages = _full_messages(imap, uids, deadline)
                time_remaining(deadline)
                current = imap.folder_status(folder, ["UIDVALIDITY"])
                if uid_field(current, b"UIDVALIDITY", "uidvalidity_unavailable") != validity:
                    raise PreviewError("uidvalidity_unavailable")
                state.advance_source(folder, validity, newest, ceiling)
                sources.extend((folder, validity, uid, messages.get(uid)) for uid in uids)
                limited |= truncated
        except StaleMove as exc:
            raise PreviewError(str(exc)) from None
        except PreviewError:
            raise
        except Exception:
            raise PreviewError("mailbox_read_failed") from None
    return sources, {mailbox_name_key(name) for name in folders.move_targets}, limited


def _vectors(registry, owner, account, model, sources, deadline):
    """Resolve the same exact decoded inputs and verified vectors used in training."""
    vectors = {}
    with registry._connect(read_only=True) as db:
        db.execute("BEGIN")
        scope = verify_publication(db, registry, owner, account, model.scope.revision, model.publication)
        profile = PROFILES[scope.selection.profile]
        archive = scope.archive[0] if scope.archive else None
        cache = {}
        for folder, validity, uid, message in sources:
            time_remaining(deadline)
            if message is None:
                continue
            if message not in cache:
                try:
                    raw = _candidate(db, scope.selection.id, archive, profile, message.hash(), message)
                    cache[message] = np.frombuffer(raw, dtype="<f8") if raw is not None else None
                except TrainingConflict:
                    cache[message] = None
            if cache[message] is not None:
                vectors[folder, validity, uid] = cache[message]
    return vectors


def predict_sorting(registry, owner, account, config, deadline, state, model, thresholds):
    """Produce proposals with no fitting, provider calls, or mailbox writes."""
    probability = float(thresholds["classification_probability_threshold"])
    gap = float(thresholds["classification_runner_up_gap_threshold"])

    sources, allowed, limited = _read_sources(config, deadline, state, model.scope.generations)
    vectors = _vectors(registry, owner, account, model, sources, deadline)
    time_remaining(deadline)
    scores = dict(zip(vectors, model.predict(list(vectors.values())), strict=True)) if vectors else {}
    decisions = []
    for folder, validity, uid, message in sources:
        destination = confidence = None
        reason = "message_unavailable" if message is None else "vector_unavailable"
        if (folder, validity, uid) in scores:
            ranks = rank_predictions(scores[folder, validity, uid], model.classifier.classes_)
            reason, confidence, _, _ = confidence_decision(ranks, probability, gap)
            if reason == "confident":
                candidate = str(ranks[0][1])
                reason = destination_rejection(folder, candidate, allowed) or reason
                if reason == "confident":
                    destination = candidate
        state.record_vector_status(folder, validity, uid, reason == "vector_unavailable")
        decisions.append(dict(source_folder=folder, uidvalidity=validity, uid=uid,
                              destination=destination, confidence=confidence, reason=reason))

    proposed = sum(item["destination"] is not None for item in decisions)
    return {
        "counts": dict(examined=len(decisions), proposed=proposed, skipped=len(decisions) - proposed,
                       vectors_unavailable=sum(item["reason"] == "vector_unavailable" for item in decisions),
                       messages_unavailable=sum(item["reason"] == "message_unavailable" for item in decisions)),
        "limit_reached": limited,
        "source_coverage_truncated": limited,
        "decisions": decisions,
        "_mailbox_binding": model.scope.binding,
        "_destination_generations": model.scope.generations,
        "_model_publication": model.publication,
    }
