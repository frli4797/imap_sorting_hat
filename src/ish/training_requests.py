"""One owner-visible request per account, consumed by the ordinary offline trainer."""

import json
import sqlite3
from time import time
from uuid import uuid4

from .account_configuration import ConfigurationError
from .account_mailbox import mailbox_binding
from .index_library import scoped_id

_SCHEMA = """CREATE TABLE IF NOT EXISTS training_requests (
    owner TEXT NOT NULL REFERENCES owners(id), account TEXT NOT NULL REFERENCES accounts(id),
    binding TEXT NOT NULL, revision TEXT NOT NULL, id TEXT NOT NULL, requested_at REAL NOT NULL,
    status TEXT NOT NULL, finished_at REAL, assessment TEXT,
    PRIMARY KEY (owner, account)
)"""


def _latest(db, owner, account):
    """Allow existing registries to remain untouched until the first request."""
    if db.execute("SELECT 1 FROM sqlite_schema WHERE name='training_requests'").fetchone():
        return db.execute(
            """SELECT binding, revision, id, requested_at, status, finished_at, assessment
               FROM training_requests WHERE owner=? AND account=?""", (owner, account),
        ).fetchone()


def readiness(db, index, revision):
    """Wait for a saved-settings LIST and known arrivals, independently of historical gaps."""
    if (index is None or not any(row[1] == "training_revision" for row in db.execute("PRAGMA table_info(index_scopes)"))
            or not db.execute("SELECT 1 FROM index_scopes WHERE id=? AND training_revision=?",
                              (index, revision)).fetchone()):
        return "awaiting_discovery"
    if db.execute(
        """SELECT 1 FROM index_folders f LEFT JOIN index_coverage c
           ON c.scope=f.scope AND c.folder=f.name AND c.validity=f.validity
           WHERE f.scope=? AND f.listed AND f.eligible AND
           (f.disappeared OR c.high_water IS NULL OR c.high_water<>f.newest) LIMIT 1""", (index,),
    ).fetchone():
        return "awaiting_index"
    return "pending"


def training_status(registry, owner, account, submit=None):
    """Read or conditionally replace the latest request without loading the training stack."""
    with registry._connect(read_only=submit is None) as db:
        db.execute("BEGIN" if submit is None else "BEGIN IMMEDIATE")
        index, settings = scoped_id(db, registry, owner, account)
        binding, revision = mailbox_binding(settings.values), settings.training_revision
        row = _latest(db, owner, account)
        identity = row[2] if row else None
        current = row and row[:2] == (binding, revision)
        if submit is not None:
            if set(submit) != {"revision", "previous"} or submit["revision"] != settings.revision:
                raise ConfigurationError(409, "revision_conflict", "Reload Account details before retraining.")
            if not current or row[5] is not None:
                if submit["previous"] != identity:
                    raise ConfigurationError(409, "request_changed", "Refresh training status before retraining.")
                db.execute(_SCHEMA)
                identity = str(uuid4())
                db.execute("INSERT OR REPLACE INTO training_requests VALUES (?,?,?,?,?,?,'pending',NULL,NULL)",
                           (owner, account, binding, revision, identity, time()))
                row = _latest(db, owner, account)
                current = True
        result = dict(id=identity, revision=settings.revision, status="idle", last_publication=None)
        if db.execute("SELECT 1 FROM sqlite_schema WHERE name='account_training_models'").fetchone():
            saved = db.execute("SELECT published_at FROM account_training_models WHERE owner=? AND account=? AND binding=?",
                               (owner, account, binding)).fetchone()
            if saved:
                result["last_publication"] = saved[0]
        state = readiness(db, index, revision)
        if submit is None and state != "awaiting_discovery":
            result["gaps"], result["incomplete"], result["queued"] = db.execute(
                """SELECT (SELECT COUNT(*) FROM index_gaps g JOIN index_folders f
                           ON f.scope=g.scope AND f.name=g.folder AND f.validity=g.validity
                           WHERE g.scope=? AND f.listed),
                          (SELECT COUNT(*) FROM index_folders f LEFT JOIN index_coverage c
                           ON c.scope=f.scope AND c.folder=f.name AND c.validity=f.validity
                           WHERE f.scope=? AND f.listed AND (c.high_water IS NULL OR c.completed_high IS NOT c.high_water)),
                          (SELECT COUNT(*) FROM index_embedding_priority WHERE scope=?)""", (index, index, index)
            ).fetchone()
        if not current:
            if row:
                result["status"] = "superseded"
            return result
        _, _, _, requested, status, finished, assessment = row
        return dict(result, status=state if status == "pending" else status, requested_at=requested,
                    finished_at=finished, assessment=json.loads(assessment) if assessment else {})


def claim(db, registry, owner, account):
    """Under the training lock, reclaim interrupted work or let the regular schedule run."""
    row = _latest(db, owner, account)
    if not row or row[5] is not None:
        return None
    db.execute("BEGIN")
    index, settings = scoped_id(db, registry, owner, account)
    if row[:2] != (mailbox_binding(settings.values), settings.training_revision):
        status = "superseded"
    elif readiness(db, index, settings.training_revision) == "pending":
        status = "running"
    elif row[4] == "running":
        status = "pending"
    else:
        db.rollback()
        return None
    db.rollback()
    updated = db.execute(
        """UPDATE training_requests SET status=?, finished_at=?
           WHERE owner=? AND account=? AND id=?""",
        (status, time() if status == "superseded" else None, owner, account, row[2]),
    ).rowcount
    db.commit()
    if updated and status == "running":
        return row[2], row[:2]


def finish(db, owner, account, request, result):
    """Store the attempt's assessment, never the artifact, input digest or exception text."""
    updated = db.execute(
        """UPDATE training_requests SET status=?, finished_at=?, assessment=?
           WHERE owner=? AND account=? AND id=?""",
        (result["status"], result.get("published_at", time()), json.dumps(result.get("destination_assessment", {})),
         owner, account, request[0]),
    ).rowcount
    if not updated and result["status"] == "published":
        raise sqlite3.IntegrityError("Training request was replaced before publication.")
