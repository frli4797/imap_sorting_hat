"""Build proposals from one read-only mailbox pass using in-memory working data."""

import json
import logging
import os
import stat
import sys
from imaplib import IMAP4
from itertools import batched
from pathlib import Path
from time import monotonic

import imapclient
import numpy as np
import yaml
from openai import OpenAI
from sklearn.ensemble import RandomForestClassifier

from .folders import folder_from_list_response, resolve_folders
from .imap import BODY_KEY, HEADER_KEY, parse_message
from .preview_runner import DEADLINE_SECONDS, PreviewError
from .settings import (
    DEFAULT_CLASSIFICATION_PROBABILITY_THRESHOLD,
    DEFAULT_CLASSIFICATION_RUNNER_UP_GAP_THRESHOLD,
)
from .sorting_decision import confidence_decision, destination_rejection, rank_predictions

MAX_LISTED_FOLDERS = 1000
MAX_SOURCE_FOLDERS = 12
MAX_DESTINATIONS = 8
MAX_SOURCE_MESSAGES = 40
MAX_TRAINING_PER_DESTINATION = 8
UID_WINDOW = 1000
MAX_SETTINGS_BYTES = 64 * 1024
MAX_EMBEDDING_CHARACTERS = 6000
FETCH_PARTS = {HEADER_KEY: 4096, BODY_KEY: 65536}
FETCH_FIELDS = [
    field.replace(b"BODY[", b"BODY.PEEK[", 1) + f"<0.{size}>".encode("ascii")
    for field, size in FETCH_PARTS.items()
]


def _time_remaining(deadline: float) -> float:
    """Return the remaining budget for the next operation."""
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise PreviewError("deadline_exceeded")
    return remaining


def _read_config(path: Path) -> dict:
    """Read the registered settings file without initializing legacy state."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as file:
            identity = os.fstat(file.fileno())
            if (
                not stat.S_ISREG(identity.st_mode) or identity.st_nlink != 1
                or path != path.resolve(strict=True)
                or not os.path.samestat(identity, path.stat())
            ):
                raise ValueError
            raw = file.read(MAX_SETTINGS_BYTES + 1)
        if len(raw) > MAX_SETTINGS_BYTES:
            raise ValueError
        config = yaml.safe_load(raw.decode("utf-8"))
        if not isinstance(config, dict) or not all(
            isinstance(config.get(field), str) and config[field].strip()
            for field in ("host", "username")
        ):
            raise ValueError
        for key in ("source_folders", "destination_folders", "ignore_folders"):
            if not isinstance(config.get(key, []), list):
                raise ValueError
    except (OSError, ValueError, yaml.YAMLError):
        raise PreviewError("configuration_invalid") from None
    return config


def _threshold(config: dict, key: str, default: float) -> float:
    """Use a valid account-specific threshold or its sorter default."""
    try:
        value = float(config.get(key, default))
        if 0 <= value <= 1:
            return value
    except (TypeError, ValueError):
        pass
    raise PreviewError("configuration_invalid")


def _discover(imap, config: dict, deadline: float):
    """Resolve scan folders and training destinations from this pass's LIST."""
    _time_remaining(deadline)
    try:
        listing = imap.list_folders()
        if not listing or len(listing) > MAX_LISTED_FOLDERS:
            raise ValueError
        available = [folder_from_list_response(entry) for entry in listing]
    except Exception:
        raise PreviewError("discovery_failed") from None
    try:
        return resolve_folders(
            config.get("source_folders", []), config.get("destination_folders", []),
            config.get("ignore_folders", []), available,
        )
    except (TypeError, ValueError):
        raise PreviewError("configuration_invalid") from None


def _uid_field(metadata: dict, key: bytes, code: str) -> int:
    """Read a positive IMAP UID metadata value without guessing mailbox identity."""
    value = metadata.get(key) if isinstance(metadata, dict) else None
    if type(value) is not int or not 1 <= value < 2 ** 32:
        raise PreviewError(code)
    return value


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


def _read_folder(imap, folder: str, *, unread: bool, cap: int, deadline: float):
    """Select read-only, read a bounded UID range, and confirm UIDVALIDITY."""
    _time_remaining(deadline)
    try:
        selected = imap.select_folder(folder, readonly=True)
        validity = _uid_field(selected, b"UIDVALIDITY", "uidvalidity_unavailable")
        next_uid = _uid_field(selected, b"UIDNEXT", "mailbox_read_failed")
        first = max(1, next_uid - UID_WINDOW)
        found = []
        if next_uid > 1:
            criteria = ["UID", f"{first}:{next_uid - 1}"]
            if unread:
                criteria.append("UNSEEN")
            _time_remaining(deadline)
            found = sorted(
                {uid for uid in imap.search(criteria) if first <= uid < next_uid}, reverse=True
            )
        uids = found[:cap]
        _time_remaining(deadline)
        messages = imap.fetch(uids, FETCH_FIELDS) if uids else {}
        _time_remaining(deadline)
        try:
            current = imap.folder_status(folder, ["UIDVALIDITY"])
        except Exception:
            raise PreviewError("uidvalidity_unavailable") from None
        if _uid_field(current, b"UIDVALIDITY", "uidvalidity_unavailable") != validity:
            raise PreviewError("uidvalidity_unavailable")
    except PreviewError:
        raise
    except Exception:
        raise PreviewError("mailbox_read_failed") from None
    texts = {uid: _message_text(messages[uid]) for uid in uids if uid in messages}
    return validity, uids, texts, (first > 1 or len(found) > cap)


def _embed(client, model: str, texts: list[str], deadline: float) -> list:
    """Embed bounded batches with the remaining request timeout and no retry."""
    vectors = []
    for batch in batched(texts, 16):
        timeout = _time_remaining(deadline)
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


def _preview(imap, config: dict, deadline: float) -> dict:
    """Inspect unread mail, train an ephemeral model, and emit proposals only."""
    probability = _threshold(
        config, "classification_probability_threshold", DEFAULT_CLASSIFICATION_PROBABILITY_THRESHOLD,
    )
    gap = _threshold(
        config, "classification_runner_up_gap_threshold", DEFAULT_CLASSIFICATION_RUNNER_UP_GAP_THRESHOLD,
    )
    folders = _discover(imap, config, deadline)
    sources = []
    limited = len(folders.scan_folders) > MAX_SOURCE_FOLDERS
    for folder in folders.scan_folders[:MAX_SOURCE_FOLDERS]:
        remaining = MAX_SOURCE_MESSAGES - len(sources)
        if not remaining:
            limited = True
            break
        validity, uids, texts, truncated = _read_folder(
            imap, folder, unread=True, cap=remaining, deadline=deadline,
        )
        limited |= truncated
        sources.extend((folder, validity, uid, texts.get(uid)) for uid in uids)

    decisions = []
    training_count = 0
    readable = [entry for entry in sources if entry[3] is not None]
    if readable:
        destinations = folders.training_folders
        if not 2 <= len(destinations) <= MAX_DESTINATIONS:
            raise PreviewError("training_unavailable")
        training_texts, labels = [], []
        for folder in destinations:
            _, _, texts, truncated = _read_folder(
                imap, folder, unread=False, cap=MAX_TRAINING_PER_DESTINATION, deadline=deadline,
            )
            limited |= truncated
            usable = [text for text in texts.values() if text is not None]
            if len(usable) < 2:
                raise PreviewError("training_unavailable")
            training_texts.extend(usable)
            labels.extend([folder] * len(usable))

        training_count = len(labels)
        key = config.get("openai_api_key")
        model = config.get("openai_model", "text-embedding-ada-002")
        if not isinstance(key, str) or not key or not isinstance(model, str) or not model:
            raise PreviewError("configuration_invalid")
        _time_remaining(deadline)
        try:
            client = OpenAI(api_key=key, max_retries=0)
        except Exception:
            raise PreviewError("embedding_failed") from None
        try:
            training_vectors = _embed(client, model, training_texts, deadline)
            source_vectors = _embed(client, model, [entry[3] for entry in readable], deadline)
        finally:
            client.close()

        _time_remaining(deadline)
        try:
            classifier = RandomForestClassifier(n_estimators=100, random_state=0, class_weight="balanced")
            classifier.fit(training_vectors, labels)
            predictions = iter(classifier.predict_proba(source_vectors))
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

    _time_remaining(deadline)
    proposed = sum(item["destination"] is not None for item in decisions)
    return {
        "counts": {"examined": len(decisions), "proposed": proposed,
                   "skipped": len(decisions) - proposed, "training": training_count},
        "limit_reached": limited,
        "decisions": decisions,
    }


def preview_from_config(path: Path) -> dict:
    """Run a bounded read-only preview without constructing daemon or cache services."""
    deadline = monotonic() + DEADLINE_SECONDS
    config = _read_config(path)
    imap = None
    try:
        try:
            imap = imapclient.IMAPClient(config["host"], ssl=True, timeout=_time_remaining(deadline))
            imap.login(config["username"], config.get("password", ""))
        except PreviewError:
            raise
        except Exception:
            raise PreviewError("mailbox_read_failed") from None
        return _preview(imap, config, deadline)
    finally:
        if imap is not None:
            try:
                imap.shutdown()
            except (OSError, IMAP4.error, imapclient.exceptions.IMAPClientError):
                # Cleanup must not hide an earlier preview error.
                pass


def main() -> None:
    """Provide one bounded preview result to the API process on stdout."""
    logging.disable(logging.CRITICAL)
    try:
        result = preview_from_config(Path(sys.stdin.read()))
        envelope = {"result": result}
    except PreviewError as exc:
        envelope = {"error": exc.code}
    except Exception:
        envelope = {"error": "preview_failed"}
    print(json.dumps(envelope, allow_nan=False))


if __name__ == "__main__":
    main()
