"""Score a bounded unread scan using the published classifier and verified vectors."""

from collections import Counter

import numpy as np

from .account_mailbox import account_connection, discover_folders, time_remaining, uid_field
from .automatic_model import verify_publication
from .automatic_state import source_uids
from .embedding_compatibility import PROFILES
from .folders import mailbox_name_key
from .index_library import cached_messages
from .move_apply import StaleMove, verify_training_folders
from .preview_runner import PreviewError
from .registry_embeddings import cached_vector
from .sorting_decision import confidence_decision, destination_rejection, rank_predictions

MAX_SOURCE_FOLDERS = 12
MAX_SOURCE_MESSAGES = 40


def _read_sources(registry, config, deadline, state, scope):
    """Check current destination namespaces before touching any source content."""
    sources = []
    with account_connection(config, deadline) as imap:
        folders = discover_folders(imap, config, deadline)
        try:
            verify_training_folders(imap, folders, scope.generations, deadline)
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
                with registry._connect(read_only=True) as db:
                    messages = cached_messages(db, scope.index, folder, validity, newest, uids)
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
    vectors, issues = {}, {}
    with registry._connect(read_only=True) as db:
        db.execute("BEGIN")
        scope = verify_publication(db, registry, owner, account, model.scope.revision, model.publication)
        profile = PROFILES[scope.selection.profile]
        cache = {}
        for folder, validity, uid, message in sources:
            time_remaining(deadline)
            if message is None:
                continue
            if message not in cache:
                raw = cached_vector(db, scope.selection, profile, message)
                cache[message] = np.frombuffer(raw, dtype="<f8") if raw is not None else "vector_unavailable"
            value = cache[message]
            if isinstance(value, str):
                issues[folder, validity, uid] = value
            else:
                vectors[folder, validity, uid] = value
    return vectors, issues


def _advisory_suggestions(ranks, source, allowed):
    """Keep up to two distinct eligible folders with their original scores."""
    suggestions = []
    seen = set()
    for score, label in ranks:
        folder = str(label)
        key = mailbox_name_key(folder)
        if key in seen or destination_rejection(source, folder, allowed):
            continue
        suggestions.append(dict(folder=folder, confidence=float(score)))
        seen.add(key)
        if len(suggestions) == 2:
            break
    return suggestions


def score_sources(registry, owner, account, model, sources, allowed, thresholds, deadline, *, advisory_destinations=()):
    """Score each source once, optionally keeping advisory choices for Preview skips."""
    probability = float(thresholds["classification_probability_threshold"])
    gap = float(thresholds["classification_runner_up_gap_threshold"])

    vectors, issues = _vectors(registry, owner, account, model, sources, deadline)
    time_remaining(deadline)
    scores = dict(zip(vectors, model.predict(list(vectors.values())), strict=True)) if vectors else {}
    decisions = []
    for folder, validity, uid, message in sources:
        destination = confidence = None
        suggestions = []
        reason = "index_pending" if message is None else issues.get((folder, validity, uid), "vector_unavailable")
        if (folder, validity, uid) in scores:
            ranks = rank_predictions(scores[folder, validity, uid], model.classifier.classes_)
            reason, confidence, _, _ = confidence_decision(ranks, probability, gap)
            if reason == "confident":
                candidate = str(ranks[0][1])
                reason = destination_rejection(folder, candidate, allowed) or reason
                if reason == "confident":
                    destination = candidate
            elif advisory_destinations and reason in ("low_confidence", "ambiguous"):
                suggestions = _advisory_suggestions(ranks, folder, advisory_destinations)
        decision = dict(source_folder=folder, uidvalidity=validity, uid=uid,
                        destination=destination, confidence=confidence, reason=reason)
        if suggestions:
            decision["advisory_suggestions"] = suggestions
        decisions.append(decision)

    return decisions


def predict_sorting(registry, owner, account, config, deadline, state, model, thresholds):
    """Scan eligible unread UIDs and score their indexed inputs."""
    sources, allowed, limited = _read_sources(registry, config, deadline, state, model.scope)
    decisions = score_sources(registry, owner, account, model, sources, allowed, thresholds, deadline)
    for item in decisions:
        needs_retry = item["reason"] in ("index_pending", "vector_unavailable")
        state.record_vector_status(item["source_folder"], item["uidvalidity"], item["uid"], needs_retry)
    reasons = Counter(item["reason"] for item in decisions)
    proposed = sum(item["destination"] is not None for item in decisions)
    counts = dict(examined=len(decisions), proposed=proposed, skipped=len(decisions) - proposed,
                  vectors_unavailable=reasons["vector_unavailable"],
                  messages_unavailable=reasons["index_pending"])
    return {
        "counts": counts,
        "decision_reasons": reasons,
        "limit_reached": limited,
        "source_coverage_truncated": limited,
        "decisions": decisions,
        "_mailbox_binding": model.scope.binding,
        "_destination_generations": model.scope.generations,
        "_model_publication": model.publication,
    }
