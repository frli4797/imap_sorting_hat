"""Resolve scoped history receipts and the schema shared with the offline converter."""

import json

from .account_mailbox import mailbox_binding
from .account_registry import REGISTRY_APPLICATION_ID, REGISTRY_SCHEMA_VERSION

# Create the independent library schema only with the first successful import.
# Keep these statements inside the registry transaction (executescript commits).
_SCHEMA = (
    """CREATE TABLE training_libraries (
        id TEXT PRIMARY KEY NOT NULL,
        account_id TEXT NOT NULL REFERENCES accounts(id),
        owner_id TEXT NOT NULL REFERENCES owners(id),
        binding TEXT NOT NULL,
        source_digest TEXT NOT NULL,
        source_format TEXT NOT NULL,
        source_provider TEXT CHECK (source_provider = 'openai'),
        destinations TEXT NOT NULL,
        imported_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        UNIQUE (account_id, owner_id, binding)
    )""",
    """CREATE TABLE training_content (
        library_id TEXT NOT NULL REFERENCES training_libraries(id),
        msg_hash TEXT NOT NULL, from_addr TEXT, to_addr TEXT, subject TEXT, body TEXT,
        PRIMARY KEY (library_id, msg_hash)
    ) WITHOUT ROWID""",
    """CREATE TABLE training_observations (
        library_id TEXT NOT NULL, folder TEXT NOT NULL, uid INTEGER NOT NULL,
        msg_hash TEXT NOT NULL, uidvalidity INTEGER CHECK (uidvalidity IS NULL),
        evidence TEXT NOT NULL CHECK (evidence = 'historical'),
        PRIMARY KEY (library_id, folder, uid),
        FOREIGN KEY (library_id, msg_hash) REFERENCES training_content(library_id, msg_hash)
    ) WITHOUT ROWID""",
    """CREATE TABLE training_labels (
        library_id TEXT NOT NULL, msg_hash TEXT NOT NULL, folder TEXT,
        state TEXT NOT NULL CHECK (state IN ('imported', 'ambiguous', 'unmapped', 'not_destination')),
        provenance TEXT NOT NULL, assigned_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        PRIMARY KEY (library_id, msg_hash),
        FOREIGN KEY (library_id, msg_hash) REFERENCES training_content(library_id, msg_hash)
    ) WITHOUT ROWID""",
)

HISTORY_ONLY_FORMAT = "v0.1.1-history-only"
LEGACY_HISTORY_FORMATS = frozenset({"v0.1.1-layout", "profiled-cache"})


class TrainingConflict(ValueError):
    """Report a conflict without echoing mailbox or cache details."""


def _identity(db, owner, account):
    """Resolve the current bound identity without opening YAML or credentials."""
    if (db.execute("PRAGMA application_id").fetchone()[0] != REGISTRY_APPLICATION_ID
            or db.execute("PRAGMA user_version").fetchone()[0] != REGISTRY_SCHEMA_VERSION):
        raise ValueError("Use an existing, current ish account registry.")
    row = db.execute(
        """SELECT c.settings, b.host, b.username FROM accounts a
           LEFT JOIN account_imap_configuration c ON c.account_id = a.id
           LEFT JOIN legacy_imap_bindings b ON b.account_id = a.id
           WHERE a.owner_id = ? AND a.id = ?""", (owner, account),
    ).fetchone()
    if row is None:
        raise ValueError("The account does not belong to this owner.")
    managed, host, username = row
    if managed is not None:
        values = json.loads(managed)
        return mailbox_binding(values)
    if host is None or username is None:
        raise ValueError("The account has no verified mailbox binding.")
    return mailbox_binding({"host": host, "username": username})


def _library_exists(db):
    """Check whether the optional library schema has been installed."""
    return db.execute(
        "SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'training_libraries'"
    ).fetchone() is not None


def retained_library(db, owner, account, binding):
    """Read the import receipt for this mailbox regardless of history format."""
    if _library_exists(db):
        return db.execute(
            """SELECT id, source_digest, source_format FROM training_libraries
               WHERE owner_id=? AND account_id=? AND binding=?""", (owner, account, binding),
        ).fetchone()
    return None
