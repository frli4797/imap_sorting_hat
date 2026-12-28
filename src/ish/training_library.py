"""Import and retrieve private training history without opening a mailbox."""

import hashlib
import json
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from uuid import uuid4

import numpy as np

from .account_configuration import normalize_host
from .account_mailbox import mailbox_binding
from .account_registry import REGISTRY_APPLICATION_ID, REGISTRY_SCHEMA_VERSION
from .db import LEGACY_EMBEDDING_PROFILE
from .message import Message
from .training_vectors import inspect_vector, vector_dimension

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
    """CREATE TABLE training_embeddings (
        library_id TEXT NOT NULL, msg_hash TEXT NOT NULL, profile TEXT NOT NULL,
        data BLOB NOT NULL, input_format TEXT NOT NULL, model TEXT, provider TEXT,
        source_created_at TEXT, source_updated_at TEXT, vector BLOB,
        PRIMARY KEY (library_id, msg_hash, profile),
        FOREIGN KEY (library_id, msg_hash) REFERENCES training_content(library_id, msg_hash)
    ) WITHOUT ROWID""",
)

HISTORY_ONLY_FORMAT = "v0.1.1-history-only"

_CONTENT = ("msg_hash", "from_addr", "to_addr", "subject", "body")
_MAPPING = ("folder", "uid", "msg_hash")
_LEGACY = ("msg_hash", "data")
_PROFILED = ("msg_hash", "profile", "data", "created_at", "updated_at")


class TrainingConflict(ValueError):
    """Report a conflict without echoing mailbox or cache details."""


@dataclass(frozen=True)
class RetainedExample:
    """A retained message with its label state and optional compatible vector."""

    message: Message
    folder: str | None
    state: str
    vector: np.ndarray | None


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


def archive_library(db, owner, account, binding):
    """Resolve the retained import for a verified mailbox independently of activation."""
    if _library_exists(db):
        return db.execute(
            """SELECT id, source_digest FROM training_libraries
               WHERE owner_id=? AND account_id=? AND binding=? AND source_format<>?""",
            (owner, account, binding, HISTORY_ONLY_FORMAT),
        ).fetchone()
    return None


@contextmanager
def _cache_snapshot(source, registry_path):
    """Read an offline rollback-journal backup with one SQLite read snapshot."""
    path = source.expanduser().resolve()
    if not path.is_file():
        raise ValueError("Supply an existing SQLite backup. Keep shelf files for separate recovery.")
    if path.samefile(registry_path):
        raise ValueError("Choose a cache backup separate from the registry.")
    if any(path.with_name(path.name + suffix).exists() for suffix in ("-wal", "-shm", "-journal")):
        raise ValueError("Supply a complete SQLite backup without journal sidecars.")
    with path.open("rb") as stream:
        header = stream.read(20)
    if header[:16] != b"SQLite format 3\0":
        raise ValueError("Supply a SQLite cache backup. Shelf inputs require separate recovery.")
    if header[18:20] != b"\x01\x01":
        raise ValueError("Use a standalone SQLite backup in DELETE journal mode.")
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
        db.execute("PRAGMA trusted_schema = OFF")
        db.execute("BEGIN")
        if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError("The cache failed SQLite integrity checks.")
        yield db


def _cache_format(source):
    """Recognize the two supported cache layouts and require ordinary tables."""
    tables = {name for _, name, kind, *_ in source.execute("PRAGMA table_list") if kind == "table"}
    if not {"messages_content", "folder_messages", "embeddings"} <= tables:
        raise ValueError("The backup does not have a supported cache schema.")
    columns = [
        tuple(row[1] for row in source.execute(f"PRAGMA table_xinfo({table})"))
        for table in ("messages_content", "folder_messages", "embeddings")
    ]
    if columns[:2] != [_CONTENT, _MAPPING] or columns[2] not in (_LEGACY, _PROFILED):
        raise ValueError("The backup does not have a supported cache schema.")
    return "v0.1.1-layout" if columns[2] == _LEGACY else "profiled-cache"


def _count(source, *, reused, unresolved):
    """Reconcile the source records, including preserved unresolved records."""
    return dict(source=source, imported=0 if reused else source,
                reused=source if reused else 0, unresolved=unresolved)


def _retained_rows(db, library_id):
    """Read immutable library data in the same order as the source snapshot."""
    queries = {
        "content": """SELECT msg_hash, from_addr, to_addr, subject, body FROM training_content
                      WHERE library_id = ? ORDER BY msg_hash""",
        "observations": """SELECT folder, uid, msg_hash, uidvalidity, evidence FROM training_observations
                           WHERE library_id = ? ORDER BY folder, uid""",
        "labels": "SELECT msg_hash FROM training_labels WHERE library_id = ? ORDER BY msg_hash",
        "embeddings": """SELECT msg_hash, profile, data, input_format, model, provider,
                                source_created_at, source_updated_at, vector
                         FROM training_embeddings WHERE library_id = ? ORDER BY msg_hash, profile""",
    }
    return {name: db.execute(query, (library_id,)) for name, query in queries.items()}


def _match(retained, table, row):
    """Refuse reuse if a retained row is missing, extra or different."""
    if retained and next(retained[table], None) != row:
        raise TrainingConflict("The retained records differ from the source snapshot.")


def _rows(source, destination, library_id, source_format, destinations, retained, profile, source_provider):
    """Validate and reconcile source rows, or write a new library."""
    digest = hashlib.sha256(source_format.encode("ascii"))
    reused = bool(retained)

    def fingerprint(row):
        # Encode types and row boundaries. Hash opaque blobs without hex expansion.
        digest.update(json.dumps(
            [hashlib.sha256(value).hexdigest() if type(value) is bytes else value for value in row],
            ensure_ascii=True, separators=(",", ":"),
        ).encode("ascii") + b"\n")

    messages = {}
    counts = dict(observations=0, embeddings=0, decodable=0, unresolved_embeddings=0)
    for row in source.execute("SELECT msg_hash, from_addr, to_addr, subject, body FROM messages_content ORDER BY msg_hash"):
        key, *fields = row
        if (type(key) is not str or key in messages
                or any(field is not None and type(field) is not str for field in fields)
                or Message(None, *fields).hash() != key):
            raise ValueError("The cache has invalid or conflicting message content.")
        fingerprint(row)
        _match(retained, "content", row)
        messages[key] = set()
        if destination is not None:
            destination.execute(
                "INSERT INTO training_content (library_id, msg_hash, from_addr, to_addr, subject, body) "
                "VALUES (?, ?, ?, ?, ?, ?)", (library_id, *row),
            )
    if not messages:
        raise ValueError("The cache is empty. Locate the original training backup before retrying.")

    previous = None
    for folder, uid, key in source.execute("SELECT folder, uid, msg_hash FROM folder_messages ORDER BY folder, uid"):
        if (type(folder) is not str or not folder or "\0" in folder or type(uid) is not int
                or not 1 <= uid < 2 ** 32 or key not in messages or previous == (folder, uid)):
            raise ValueError("The cache has invalid or conflicting folder evidence.")
        previous = folder, uid
        fingerprint((folder, uid, key))
        messages[key].add(folder)
        counts["observations"] += 1
        _match(retained, "observations", (folder, uid, key, None, "historical"))
        if destination is not None:
            destination.execute(
                "INSERT INTO training_observations VALUES (?, ?, ?, ?, NULL, 'historical')",
                (library_id, folder, uid, key),
            )

    eligible = set()
    mapped = 0
    for key, folders in messages.items():
        folder = None
        if len(folders) > 1:
            state = "ambiguous"
        elif not folders:
            state = "unmapped"
        else:
            candidate = next(iter(folders))
            state = "not_destination"
            if candidate in destinations:
                folder, state = candidate, "imported"
                eligible.add(key)
        mapped += bool(folders)
        _match(retained, "labels", (key,))
        if destination is not None:
            destination.execute(
                """INSERT INTO training_labels (library_id, msg_hash, folder, state, provenance)
                   VALUES (?, ?, ?, ?, 'cache-folder-evidence')""", (library_id, key, folder, state),
            )

    selection = ("msg_hash, profile, data, created_at, updated_at" if source_format == "profiled-cache"
                 else "msg_hash, '', data, NULL, NULL")
    previous = None
    usable = 0
    for row in source.execute(f"SELECT {selection} FROM embeddings ORDER BY 1, 2"):
        key, saved_profile, data, created, updated = row
        if (key not in messages or type(saved_profile) is not str
                or (source_format == "profiled-cache" and not saved_profile)
                or previous == (key, saved_profile)
                or any(value is not None and type(value) is not str for value in (created, updated))):
            raise ValueError("The cache has invalid or conflicting embedding metadata.")
        previous = key, saved_profile
        dimension = vector_dimension(saved_profile)
        try:
            vector = inspect_vector(data, dimension)
        except ValueError:
            if source_format != "v0.1.1-layout" or type(data) is not bytes or len(data) > 1024 * 1024:
                raise
            vector = None  # Preserve opaque damaged bytes for reconciliation.
        if dimension:
            input_format, model = saved_profile.split(":", 1)
            provider = source_provider
        else:
            input_format = "body-only-8192" if saved_profile in ("", LEGACY_EMBEDDING_PROFILE) else "unknown"
            model = provider = None
        compatible = vector is not None and provider == "openai"
        counts["embeddings"] += 1
        counts["decodable"] += vector is not None
        counts["unresolved_embeddings"] += not compatible
        usable += compatible and saved_profile == profile and key in eligible
        fingerprint(row)
        retained_row = (key, saved_profile, data, input_format, model, provider, created, updated, vector)
        _match(retained, "embeddings", retained_row)
        if destination is not None:
            destination.execute(
                "INSERT INTO training_embeddings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (library_id, *retained_row),
            )

    if any(next(rows, None) is not None for rows in retained.values()):
        raise TrainingConflict("The retained records differ from the source snapshot.")

    return digest.hexdigest(), {
        "records": {
            "content": _count(len(messages), reused=reused, unresolved=len(messages) - mapped),
            "observations": _count(counts["observations"], reused=reused, unresolved=counts["observations"]),
            "labels": _count(len(messages), reused=reused, unresolved=len(messages) - len(eligible)),
            "embeddings": _count(counts["embeddings"], reused=reused, unresolved=counts["unresolved_embeddings"]),
        },
        "preserved_examples": mapped,
        "labeled_examples": len(eligible),
        "decodable_embeddings": counts["decodable"],
        "immediately_usable_examples": usable,
    }


def import_cache(registry, owner, account, source, *, host, username, destinations, profile,
                 source_provider=None, dry_run=False):
    """Bind one verified offline snapshot to one owner, account and mailbox."""
    binding = mailbox_binding({"host": normalize_host(host), "username": username})
    destinations = sorted(set(destinations))
    if not destinations or any(not folder or "\0" in folder for folder in destinations):
        raise ValueError("Supply exact historical destination folder names.")
    if profile is not None and vector_dimension(profile) is None:
        raise ValueError("Select a supported structured embedding profile.")
    if source_provider not in (None, "openai"):
        raise ValueError("Use a supported source provider or leave the provider unverified.")

    with registry._connect(read_only=dry_run) as db:
        db.execute("BEGIN" if dry_run else "BEGIN IMMEDIATE")
        if _identity(db, owner, account) != binding:
            raise TrainingConflict("The source mailbox binding does not match the account.")
        installed = _library_exists(db)
        scope = account, owner, binding
        existing = db.execute(
            """SELECT id, source_digest, destinations, source_provider, source_format FROM training_libraries
               WHERE account_id = ? AND owner_id = ? AND binding = ?""", scope,
        ).fetchone() if installed else None
        destination = None if dry_run or existing else db
        library_id = existing[0] if existing else str(uuid4())
        selected = json.dumps(destinations)
        if existing and existing[4] == HISTORY_ONLY_FORMAT:
            raise TrainingConflict("This mailbox already has a history-only import.")
        if existing and existing[2:4] != (selected, source_provider):
            raise TrainingConflict("A different label selection or source provider is already bound to this library.")
        retained = _retained_rows(db, library_id) if existing else {}
        with _cache_snapshot(source, registry.path) as cache:
            source_format = _cache_format(cache)
            if source_format == "v0.1.1-layout" and source_provider is not None:
                raise ValueError("A provider assertion cannot establish compatibility for unprofiled caches.")
            if destination is not None:
                if not installed:
                    for statement in _SCHEMA:
                        db.execute(statement)
                db.execute(
                    """INSERT INTO training_libraries (id, account_id, owner_id, binding,
                       source_digest, source_format, source_provider, destinations) VALUES (?, ?, ?, ?, '', ?, ?, ?)""",
                    (library_id, *scope, source_format, source_provider, selected),
                )
            digest, report = _rows(cache, destination, library_id, source_format,
                                   set(destinations), retained, profile, source_provider)
        if existing and existing[1] != digest:
            raise TrainingConflict("A different snapshot is already bound to this library.")
        if existing:
            report["immediately_usable_examples"] = db.execute(
                """SELECT COUNT(*) FROM training_labels l JOIN training_embeddings e
                   ON e.library_id = l.library_id AND e.msg_hash = l.msg_hash
                   WHERE l.library_id = ? AND l.state = 'imported'
                   AND e.profile = ? AND e.provider = 'openai' AND e.vector IS NOT NULL""", (existing[0], profile),
            ).fetchone()[0]
        if destination is not None:
            db.execute("UPDATE training_libraries SET source_digest = ? WHERE id = ?", (digest, library_id))
        return {
            "status": "dry-run" if dry_run else ("unchanged" if existing else "imported"),
            "source_format": source_format,
            "snapshot": digest,
            "binding": binding,
            "embedding_profile": profile,
            **report,
        }


def retained_examples(registry, owner, account, profile=None):
    """Retrieve historical content and labels for the current mailbox only."""
    from .embedding_compatibility import PROFILES
    from .embedding_recovery import active_vector

    recovery = PROFILES.get(profile)
    if profile is not None and recovery is None and vector_dimension(profile) is None:
        raise ValueError("Select a supported embedding profile.")
    with registry._connect(read_only=True) as db:
        db.execute("BEGIN")
        binding = _identity(db, owner, account)
        if not _library_exists(db):
            return
        for row in db.execute(
            """SELECT c.from_addr, c.to_addr, c.subject, c.body, l.folder, l.state, e.vector, b.id, c.msg_hash
               FROM training_libraries b
               JOIN training_content c ON c.library_id = b.id
               JOIN training_labels l ON l.library_id = c.library_id AND l.msg_hash = c.msg_hash
               LEFT JOIN training_embeddings e ON e.library_id = c.library_id AND e.msg_hash = c.msg_hash
                   AND e.profile = ? AND e.provider = 'openai' AND l.state = 'imported'
               WHERE b.account_id = ? AND b.owner_id = ? AND b.binding = ? AND b.source_format<>?
               ORDER BY c.msg_hash""", (profile, account, owner, binding, HISTORY_ONLY_FORMAT),
        ):
            vector = np.frombuffer(row[6], dtype="<f8") if row[6] is not None else None
            message = Message(None, *row[:4])
            if recovery and row[5] == "imported" and row[4]:
                vector = active_vector(db, row[7], recovery, row[8], message)
            yield RetainedExample(message, row[4], row[5], vector)
