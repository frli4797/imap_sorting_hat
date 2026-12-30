"""Page through account observations and score live eligible copies from the index."""

import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from time import monotonic

from .account_configuration import AccountConfigurationService, ConfigurationError
from .account_mailbox import account_connection, discover_folders, mailbox_binding, time_remaining, uid_field
from .automatic_model import load_model
from .automatic_prediction import score_sources
from .folders import mailbox_name_key
from .index_library import decode_stored_message, discovery_keys, scoped_id
from .move_apply import StaleMove, verify_training_folders
from .move_store import MAX_SELECTION, MoveStore
from .preview_review import EXCERPT_CHARACTERS, HEADER_CHARACTERS, _compact, _received_at
from .preview_runner import DEADLINE_SECONDS, PreviewError
from .settings import resolve_classification_thresholds


def _page(db, scope, snapshot, after):
    """Page current generations using a cursor that contains only numeric identifiers."""
    if scope is None:
        return [], []
    has_coverage = db.execute("SELECT 1 FROM sqlite_schema WHERE name='index_coverage'").fetchone()
    coverage_fields = "c.high_water, c.completed_high, c.completed_at" if has_coverage else "NULL, NULL, NULL"
    join = ("LEFT JOIN index_coverage c ON c.scope=f.scope AND c.folder=f.name AND c.validity=f.validity"
            if has_coverage else "")
    has_unreadable = db.execute("SELECT 1 FROM sqlite_schema WHERE name='index_unreadable'").fetchone()
    verified = (
        """f.verified AND NOT EXISTS (
               SELECT 1 FROM index_unreadable u
               WHERE u.scope=f.scope AND u.folder=f.name AND u.validity=f.validity
           )""" if has_unreadable else "f.verified"
    )
    folders = db.execute(
        f"""SELECT f.name, f.validity, f.newest, {verified}, f.revision IN (?, ?), f.disappeared, {coverage_fields}
            FROM index_folders f {join} WHERE f.scope=? AND f.listed=1 ORDER BY f.name""",
        (*discovery_keys(snapshot), scope),
    ).fetchall()
    unreadable_rows = (
        """UNION ALL SELECT folder, validity, uid, NULL, 'index_message_unreadable', NULL
           FROM index_unreadable WHERE scope=?""" if has_unreadable else ""
    )
    gap_scopes = (scope, scope) if has_unreadable else (scope,)
    rows = db.execute(
        f"""WITH copies AS (
            SELECT o.folder, o.validity, o.uid, c.payload, NULL AS gap, c.hash
            FROM index_observations o JOIN index_content c USING (scope, hash)
            WHERE o.scope=? AND o.absent<2
            UNION ALL
            SELECT folder, validity, uid, NULL, 'index_message_too_large', NULL FROM index_gaps WHERE scope=?
            {unreadable_rows}
        )
        SELECT c.folder, c.validity, c.uid, c.payload, f.newest, f.disappeared, f.rowid, c.gap, c.hash
        FROM copies c JOIN index_folders f ON f.scope=? AND f.name=c.folder AND f.validity=c.validity
        WHERE f.listed=1 AND ((c.folder<>'INBOX'), f.rowid, -c.uid) > (?, ?, ?)
        ORDER BY (c.folder<>'INBOX'), f.rowid, c.uid DESC LIMIT ?""",
        (scope, *gap_scopes, scope, *after, MAX_SELECTION + 1),
    ).fetchall()
    decoded = []
    for folder, validity, uid, payload, newest, disappeared, rowid, gap, key in rows:
        message = decode_stored_message(key, payload, uid) if gap is None else None
        if gap is None and message is None:
            gap = "index_pending"
        decoded.append((folder, validity, uid, message, newest, disappeared, rowid, gap))
    return decoded, folders


def _live_inputs(config, deadline, model, rows, *, include_review):
    """Check flags and optional received times without downloading message content."""
    reasons, sources, current_folders, dates = {}, [], {}, {}
    by_folder = defaultdict(list)
    for row in rows:
        by_folder[row[0]].append(row)
    with account_connection(config, deadline) as imap:
        if include_review:
            imap.normalise_times = False
        folders = discover_folders(imap, config, deadline)
        verify_training_folders(imap, folders, model.scope.generations, deadline)
        names = {mailbox_name_key(folder.name): folder.name for folder in folders.available_folders if folder.selectable}
        scan = {mailbox_name_key(name) for name in folders.scan_folders}
        for key, name in names.items():
            if key not in by_folder:
                continue
            time_remaining(deadline)
            metadata = imap.select_folder(name, readonly=True)
            validity = uid_field(metadata, b"UIDVALIDITY", "uidvalidity_unavailable")
            newest = uid_field(metadata, b"UIDNEXT", "mailbox_read_failed") - 1
            if b"UIDNOTSTICKY" in metadata:
                raise PreviewError("uidvalidity_unavailable")
            page = by_folder.pop(key)
            matched = [uid for _, generation, uid, _, high, disappeared, _, _ in page
                       if generation == validity and newest >= high and not disappeared]
            time_remaining(deadline)
            replies, flags = {}, {}
            if matched and include_review:
                try:
                    replies = imap.fetch(matched, ["FLAGS", "INTERNALDATE"])
                except AttributeError:
                    # IMAPClient tries to decode a non-string INTERNALDATE as bytes.
                    raise PreviewError("mailbox_read_failed") from None
                flags = {uid: parts[b"FLAGS"] for uid, parts in replies.items()
                         if isinstance(parts.get(b"FLAGS"), tuple)}
            elif matched:
                flags = imap.get_flags(matched)
            time_remaining(deadline)
            current = imap.folder_status(name, ["UIDVALIDITY"])
            if uid_field(current, b"UIDVALIDITY", "uidvalidity_unavailable") != validity:
                raise PreviewError("uidvalidity_unavailable")
            current_folders[key] = (validity, newest)
            for _, generation, uid, message, _, _, _, gap in page:
                identity = (key, generation, uid)
                if uid in matched and uid in flags and include_review:
                    dates[identity] = _received_at(replies[uid].get(b"INTERNALDATE"), preserve_offset=True)
                if uid not in matched:
                    reasons[identity] = "index_stale"
                elif uid not in flags:
                    reasons[identity] = "message_unavailable"
                elif gap is not None:
                    reasons[identity] = gap
                elif key not in scan:
                    reasons[identity] = "outside_sources"
                elif any(flag.upper() == b"\\DELETED" for flag in flags[uid]):
                    reasons[identity] = "message_deleted"
                elif any(flag.upper() == b"\\SEEN" for flag in flags[uid]):
                    reasons[identity] = "message_read"
                else:
                    sources.append((name, generation, uid, message))
        for key, page in by_folder.items():
            reasons.update({(key, validity, uid): "index_stale" for _, validity, uid, *_ in page})
    return sources, reasons, {mailbox_name_key(name) for name in folders.move_targets}, current_folders, dates


def _review(message, received_at):
    """Return bounded indexed text and the verified live received time."""
    sender, subject, body = message.from_addr, message.subject, message.body
    return {
        "sender": _compact(sender or "", HEADER_CHARACTERS),
        "subject": _compact(subject or "", HEADER_CHARACTERS),
        "excerpt": _compact(body or "", EXCERPT_CHARACTERS),
        "received_at": received_at,
    }


def _coverage(row, live):
    """Distinguish a completed sweep from lagging arrivals and invalid live metadata."""
    name, validity, observed, verified, policy, disappeared, high_water, completed_high, completed = row
    if (disappeared or not policy
            or (live is not None and (live[0] != validity or live[1] < (high_water or observed)))):
        status = "stale"
    elif (not verified or completed is None or observed != high_water or completed_high != high_water
          or (live is not None and live[1] != high_water)):
        status = "partial"
    else:
        status = "indexed"
    return {
        "folder": name,
        "status": status,
        "last_success_at": datetime.fromtimestamp(completed, timezone.utc).isoformat() if completed is not None else None,
        "live_checked": live is not None,
    }


def preview_account(registry, owner, account, *, include_review=False, after=(0, 0, 0)):
    """Read one page without fitting, provider calls, or mailbox writes."""
    deadline = monotonic() + DEADLINE_SECONDS
    service = AccountConfigurationService(registry)
    try:
        with registry._connect(read_only=True) as db:
            db.execute("BEGIN")
            scope, snapshot = scoped_id(db, registry, owner, account)
            rows, folders = _page(db, scope, snapshot, after)
        page = rows[:MAX_SELECTION]
        revision = snapshot.revision
        thresholds, invalid = resolve_classification_thresholds(snapshot.base_settings | snapshot.values, os.environ)
        if invalid:
            raise PreviewError("configuration_invalid")
        model_status = "ready"
        model = None
        reasons, scored, checked, dates = {}, {}, {}, {}
        try:
            model = load_model(registry, owner, account, revision)
            if page:
                config, _ = service.network_config(owner, account, require_imported=True, expected_revision=revision)
                sources, reasons, allowed, checked, dates = _live_inputs(
                    config, deadline, model, page, include_review=include_review,
                )
                results = score_sources(registry, owner, account, model, sources, allowed, thresholds, deadline)
                scored = {(mailbox_name_key(row["source_folder"]), row["uidvalidity"], row["uid"]): row for row in results}
                if any(row["destination"] is not None for row in results):
                    MoveStore(registry).learn_mailbox_binding(config)
        except StaleMove as exc:
            model_status = str(exc)
        except PreviewError as exc:
            if exc.code not in ("awaiting_folder_discovery", "model_missing", "model_incompatible", "model_corrupt"):
                raise
            model_status = exc.code
    except ConfigurationError as exc:
        raise PreviewError(exc.code) from None

    decisions = []
    for folder, validity, uid, payload, _, disappeared, _, gap in page:
        identity = (folder, validity, uid)
        reason = model_status
        if gap is not None:
            reason = gap
        elif disappeared:
            reason = "index_stale"
        item = scored.get(identity, dict(source_folder=folder, uidvalidity=validity, uid=uid,
                                        destination=None, confidence=None, reason=reasons.get(identity, reason)))
        if include_review and payload is not None and not disappeared:
            item["review"] = _review(payload, dates.get(identity))
        decisions.append(item)
    proposed = sum(item["destination"] is not None for item in decisions)
    coverage = [_coverage(row, checked.get(row[0])) for row in folders]
    return {
        "counts": dict(examined=len(page), proposed=proposed, skipped=len(page) - proposed),
        "decisions": decisions,
        "model_status": model_status,
        "model_publication": model.publication if model_status == "ready" else None,
        "training": {key: model.report.get(key) for key in ("published_at", "eligible", "fit", "held_out", "folders")}
        if model_status == "ready" else None,
        "coverage": coverage,
        "limit_reached": False,
        "next_after": json.dumps([int(page[-1][0] != "INBOX"), page[-1][6], -page[-1][2]], separators=(",", ":")) if len(rows) > MAX_SELECTION else None,
        "_mailbox_binding": mailbox_binding(snapshot.values),
        "_destination_generations": model.scope.generations if model_status == "ready" else {},
        "_model_publication": model.publication if model_status == "ready" else None,
        "_configuration_revision": revision,
    }
