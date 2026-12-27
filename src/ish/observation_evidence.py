"""Evaluate external folder changes from ordinary read-only index windows."""

import json
from dataclasses import dataclass

from .account_mailbox import mailbox_binding
from .index_library import (
    matches_index_content_key, observed_move_receipts, possible_ish_destination, scoped_id,
    unresolved_move_destinations,
)
from .message import Message


@dataclass(frozen=True)
class FolderEvidence:
    """One bounded reconciliation that saw the entire current UID range."""

    validity: int
    high: int
    checked_at: float
    departures: tuple[int, ...]


def start_scan(db, scope):
    """Make earlier evidence unavailable while a new index pass is in progress."""
    db.execute(
        """INSERT INTO index_evidence_scans (scope, attempt) VALUES (?, 1)
           ON CONFLICT(scope) DO UPDATE SET attempt=attempt+1""", (scope,),
    )


def finish_scan(db, scope, revision, folders):
    """Keep sparse transition evidence across consecutive complete passes."""
    attempt, verified, chain, old_revision, old_coverage = db.execute(
        "SELECT attempt, verified, chain, revision, coverage FROM index_evidence_scans WHERE scope=?", (scope,),
    ).fetchone()
    previous = json.loads(old_coverage) if old_coverage is not None else {}
    coverage = {name: (item.validity, item.high, item.checked_at) for name, item in folders.items()}
    adjacent = (verified == attempt - 1 and old_revision == revision and previous.keys() == coverage.keys()
                and all(previous[name][0] == item.validity and previous[name][1] <= item.high
                        and previous[name][2] <= item.checked_at for name, item in folders.items()))
    if adjacent:
        db.executemany(
            """INSERT INTO index_departure_evidence
               SELECT id, ?, ? FROM index_observations WHERE id=? AND uid<=? AND first_seen<=?
               ON CONFLICT(observation) DO UPDATE
               SET chain=excluded.chain, last_present=excluded.last_present""",
            ((chain, previous[name][2], observation, previous[name][1], previous[name][2])
             for name, item in folders.items() for observation in item.departures),
        )
        for name, item in folders.items():
            db.execute(
                """INSERT OR IGNORE INTO index_arrival_evidence
                   SELECT o.scope, o.id, ?, ?, o.first_seen FROM index_observations o
                   JOIN index_folders f ON f.scope=o.scope AND f.name=o.folder
                   WHERE o.scope=? AND o.folder=? AND o.validity=? AND o.uid BETWEEN ? AND ?
                     AND o.first_seen>? AND o.absent=0 AND f.eligible=1
                     AND EXISTS (
                         SELECT 1 FROM index_observations src
                         JOIN index_departure_evidence d ON d.observation=src.id AND d.chain=?
                         WHERE src.scope=o.scope AND src.hash=o.hash AND src.folder<>o.folder
                           AND src.absent>0 AND d.last_present<o.first_seen
                     )""",
                (attempt, chain, scope, name, item.validity, previous[name][1] + 1, item.high,
                 previous[name][2], chain),
            )
    db.execute(
        """UPDATE index_evidence_scans SET verified=?, chain=?, revision=?, coverage=? WHERE scope=?""",
        (attempt, chain if adjacent else attempt, revision, json.dumps(coverage), scope),
    )


def _peers(db, scope, key, chain, replacement):
    """Find exact-content candidates by scoped index key and current generation."""
    return db.execute(
        """SELECT o.id, o.folder, o.validity, o.uid, o.first_seen, o.absent, d.last_present
           FROM index_observations o
           JOIN index_folders f ON f.scope=o.scope AND f.name=o.folder AND f.validity=o.validity
           LEFT JOIN index_departure_evidence d ON d.observation=o.id AND d.chain=?
           WHERE o.scope=? AND o.hash=? AND o.id<>? AND f.listed=1 AND f.verified=1""",
        (chain, scope, key, replacement),
    ).fetchall()


def _proposal(db, scope, chain, row, moved_sources, moved_destinations, unresolved, since):
    """Require one departure, one arrival and no manual or ISH explanation."""
    replacement, folder, validity, uid, seen, key, payload = row
    if ((folder, validity, uid) in moved_destinations
            or possible_ish_destination(unresolved, folder, validity, key, seen)):
        return None
    try:
        message = Message(uid, *json.loads(payload))
        if not matches_index_content_key(key, message):
            return None
    except (ValueError, TypeError, RecursionError):
        return None
    peers = _peers(db, scope, key, chain, replacement)
    departures = [peer for peer in peers if peer[1] != folder and peer[5] > 0
                  and peer[6] is not None and since <= peer[6] < seen and peer[1:4] not in moved_sources]
    if len(departures) != 1:
        return None
    previous, old_folder, old_validity, _, old_seen, absent, last_present = departures[0]
    if (absent < 2 or possible_ish_destination(unresolved, old_folder, old_validity, key, old_seen)
            or any(peer[0] != previous and peer[4] > last_present for peer in peers)):
        return None
    if db.execute(
        """SELECT 1 FROM index_corrections WHERE scope=?
           AND (previous IN (?, ?) OR replacement IN (?, ?))""",
        (scope, previous, replacement, previous, replacement),
    ).fetchone():
        return None
    return previous, replacement


def proposed_corrections(registry, owner, account, *, now, window):
    """Read proposals for a supplied evaluation window without applying any label."""
    if window <= 0:
        raise ValueError("Supply a positive correction evaluation window.")
    with registry._connect(read_only=True) as db:
        db.execute("BEGIN")
        scope, snapshot = scoped_id(db, registry, owner, account)
        if scope is None or not db.execute(
            "SELECT 1 FROM sqlite_schema WHERE name='index_evidence_scans'",
        ).fetchone():
            return []
        scan = db.execute(
            """SELECT verified, chain, coverage FROM index_evidence_scans
               WHERE scope=? AND attempt=verified AND revision=?""", (scope, snapshot.revision),
        ).fetchone()
        if scan is None:
            return []
        verified, chain, coverage = scan
        if any(checked_at > now for _, _, checked_at in json.loads(coverage).values()):
            return []
        since = now - window
        arrivals = db.execute(
            """SELECT o.id, o.folder, o.validity, o.uid, o.first_seen, o.hash, c.payload
               FROM index_arrival_evidence a JOIN index_observations o ON o.id=a.replacement
               JOIN index_folders f ON f.scope=o.scope AND f.name=o.folder AND f.validity=o.validity
               JOIN index_content c ON c.scope=o.scope AND c.hash=o.hash
               WHERE a.scope=? AND a.chain=? AND a.detected<? AND a.first_seen BETWEEN ? AND ?
                 AND f.eligible=1 AND f.listed=1 AND f.verified=1 AND o.absent=0
                 AND NOT EXISTS (SELECT 1 FROM index_departure_evidence d
                                 WHERE d.observation=o.id AND d.chain=a.chain)
               ORDER BY o.id""", (scope, chain, verified, since, now),
        ).fetchall()
        if not arrivals:
            return []
        binding = mailbox_binding(snapshot.values)
        moves = tuple(observed_move_receipts(db, owner, account, binding))
        sources = {source for source, _ in moves}
        destinations = {target for _, target in moves}
        unresolved = unresolved_move_destinations(db, scope, owner, account, binding)
        proposals = (_proposal(db, scope, chain, row, sources, destinations, unresolved, since) for row in arrivals)
        return [proposal for proposal in proposals if proposal is not None]
