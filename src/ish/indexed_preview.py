"""Page through account observations and score indexed suggestions from the index."""

import json
import os
from datetime import datetime, timezone
from time import monotonic

from .account_configuration import ConfigurationError
from .account_mailbox import mailbox_binding
from .automatic_model import load_model
from .automatic_prediction import score_sources
from .folders import mailbox_name_key
from .index_library import (
    decode_stored_message, decoded_content_key, discovery_keys, encode_index_content, scoped_id, source_policy,
)
from .move_store import MAX_SELECTION, MoveStore
from .preview_review import EXCERPT_CHARACTERS, HEADER_CHARACTERS, _compact
from .preview_runner import DEADLINE_SECONDS, PreviewError
from .settings import resolve_classification_thresholds


def _page(db, scope, snapshot, after):
    """Page current observations and gaps using a cursor of numeric identifiers."""
    if scope is None:
        return [], []
    destinations, revision = discovery_keys(snapshot)
    parameters = dict(scope=scope, destinations=destinations, revision=revision, sources=source_policy(snapshot.values))
    discovered = """CASE WHEN f.eligible=1 THEN f.revision IN (:destinations, :revision)
                         ELSE f.revision=:sources END"""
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
        f"""SELECT f.name, f.validity, f.newest, {verified}, {discovered}, f.disappeared, {coverage_fields}, f.eligible
            FROM index_folders f {join} WHERE f.scope=:scope AND f.listed=1 ORDER BY f.name""",
        parameters,
    ).fetchall()
    unreadable_rows = (
        """UNION ALL SELECT folder, validity, uid, NULL, 0, 'index_message_unreadable', NULL, NULL
           FROM index_unreadable WHERE scope=:scope""" if has_unreadable else ""
    )
    group, order, uid = after
    rows = db.execute(
        f"""WITH copies AS (
            SELECT folder, validity, uid, first_seen, absent, NULL AS gap, hash, id AS observation
            FROM index_observations WHERE scope=:scope AND absent<2
            UNION ALL
            SELECT folder, validity, uid, NULL, 0, 'index_message_too_large', NULL, NULL
            FROM index_gaps WHERE scope=:scope
            {unreadable_rows}
        ), page AS MATERIALIZED (
            SELECT c.*, f.disappeared, f.rowid AS folder_order,
                CASE
                    WHEN c.gap IS NOT NULL THEN c.gap
                    WHEN f.disappeared OR NOT ({discovered}) THEN 'index_stale'
                    WHEN f.eligible THEN 'outside_sources'
                    WHEN c.absent=1 THEN 'index_presence_uncertain'
                END AS reason
            FROM copies c JOIN index_folders f ON f.scope=:scope AND f.name=c.folder AND f.validity=c.validity
            WHERE f.listed=1 AND ((c.folder<>'INBOX'), f.rowid, -c.uid) > (:group, :order, :uid)
            ORDER BY (c.folder<>'INBOX'), f.rowid, c.uid DESC LIMIT :limit
        )
        SELECT p.folder, p.validity, p.uid, c.payload, p.first_seen, p.disappeared, p.folder_order,
               p.reason, p.hash, p.observation
        FROM page p LEFT JOIN index_content c ON c.scope=:scope AND c.hash=p.hash
        ORDER BY (p.folder<>'INBOX'), p.folder_order, p.uid DESC""",
        dict(parameters, group=group, order=order, uid=uid, limit=MAX_SELECTION + 1),
    ).fetchall()
    decoded = []
    for folder, validity, uid, payload, first_seen, disappeared, order, reason, key, observation in rows:
        message = decode_stored_message(key, payload, uid) if payload is not None else None
        decoded.append((folder, validity, uid, message, first_seen, disappeared, order,
                        observation, reason or ("index_pending" if message is None else None)))
    return decoded, folders


def _review(message, first_seen):
    """Return bounded indexed text and the time ISH first indexed this copy."""
    indexed_at = None
    if type(first_seen) in (int, float):
        try:
            indexed_at = datetime.fromtimestamp(first_seen, timezone.utc).isoformat()
        except (OverflowError, OSError, ValueError):
            pass
    sender, subject, body = message.from_addr, message.subject, message.body
    return {
        "sender": _compact(sender or "", HEADER_CHARACTERS),
        "subject": _compact(subject or "", HEADER_CHARACTERS),
        "excerpt": _compact(body or "", EXCERPT_CHARACTERS),
        "received_at": None,
        "first_seen": indexed_at,
    }


def _coverage(row):
    """Report the last recorded sweep and the freshness of its discovery policy."""
    name, validity, observed, verified, policy, disappeared, high_water, completed_high, completed, _ = row
    if disappeared or not policy:
        status = "stale"
    elif not verified or completed is None or observed != high_water or completed_high != high_water:
        status = "partial"
    else:
        status = "indexed"
    return {
        "folder": name,
        "status": status,
        "last_success_at": datetime.fromtimestamp(completed, timezone.utc).isoformat() if completed is not None else None,
        "live_checked": False,
    }


def preview_account(registry, owner, account, *, include_review=False, after=(0, 0, 0), deadline=None):
    """Read one indexed page without opening credentials or contacting the mailbox."""
    if deadline is None:
        deadline = monotonic() + DEADLINE_SECONDS
    try:
        with registry._connect(read_only=True) as db:
            db.execute("BEGIN")
            scope, snapshot = scoped_id(db, registry, owner, account)
            rows, folders = _page(db, scope, snapshot, after)
        page = rows[:MAX_SELECTION]
        filing = {row[0]: row[1] for row in folders if row[-1] and row[4] and not row[5] and row[1]}
        revision = snapshot.revision
        thresholds, invalid = resolve_classification_thresholds(snapshot.base_settings | snapshot.values, os.environ)
        if invalid:
            raise PreviewError("configuration_invalid")
        model_status = "ready"
        model = None
        scored = {}
        try:
            model = load_model(registry, owner, account, revision)
            sources = [(folder, validity, uid, message)
                       for folder, validity, uid, message, *_, reason in page if reason is None]
            if sources:
                advisory_destinations = {folder for folder, validity in model.scope.generations.items()
                                         if filing.get(folder) == validity}
                results = score_sources(registry, owner, account, model, sources, model.scope.generations,
                                        thresholds, deadline, advisory_destinations=advisory_destinations)
                scored = {(mailbox_name_key(row["source_folder"]), row["uidvalidity"], row["uid"]): row for row in results}
        except PreviewError as exc:
            if exc.code not in ("awaiting_folder_discovery", "model_missing", "model_incompatible", "model_corrupt"):
                raise
            model_status = exc.code
    except ConfigurationError as exc:
        raise PreviewError(exc.code) from None

    decisions, evidence = [], []
    for folder, validity, uid, payload, first_seen, disappeared, _, observation, reason in page:
        identity = (folder, validity, uid)
        item = scored.get(identity, dict(source_folder=folder, uidvalidity=validity, uid=uid,
                                        destination=None, confidence=None, reason=reason or model_status))
        if include_review and payload is not None and not disappeared:
            item["review"] = _review(payload, first_seen)
        evidence.append([observation, decoded_content_key(encode_index_content(payload))] if reason is None else None)
        decisions.append(item)
    proposed = sum(item["destination"] is not None for item in decisions)
    coverage = [_coverage(row) for row in folders]
    if any(item["destination"] is not None for item in decisions) or (filing and any(evidence)):
        MoveStore(registry).learn_mailbox_binding(snapshot.values)
    return {
        "counts": dict(examined=len(page), proposed=proposed, skipped=len(page) - proposed),
        "decisions": decisions,
        "model_status": model_status,
        "model_publication": model.publication if model_status == "ready" else None,
        "training": {key: model.report.get(key) for key in ("published_at", "eligible", "fit", "held_out", "folders")}
        if model_status == "ready" else None,
        "coverage": coverage,
        "manual_effective_dry_run": snapshot.effective_dry_run,
        "limit_reached": False,
        "next_after": json.dumps([int(page[-1][0] != "INBOX"), page[-1][6], -page[-1][2]], separators=(",", ":")) if len(rows) > MAX_SELECTION else None,
        "_mailbox_binding": mailbox_binding(snapshot.values),
        "_destination_generations": model.scope.generations if model_status == "ready" else {},
        "_filing_generations": filing,
        "_source_evidence": evidence,
        "_model_publication": model.publication if model_status == "ready" else None,
        "_configuration_revision": revision,
    }
