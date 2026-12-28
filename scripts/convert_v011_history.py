#!/usr/bin/env python3
"""Convert a private offline v0.1.1 backup into a separate registry copy."""

import argparse
import hashlib
import json
import os
import sqlite3
import stat
from collections import Counter
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import uuid4

from ish.account_configuration import ConfigurationError, normalize_host
from ish.account_mailbox import mailbox_binding
from ish.account_registry import AccountRegistry
from ish.index_library import (
    _content_slot, decoded_content_key, encode_index_content, initialize_library, scoped_id, store_content,
)
from ish.message import Message
from ish.message_library import verified_history_message
from ish.preview_runner import PreviewError
from ish.training_library import HISTORY_ONLY_FORMAT, TrainingConflict, _SCHEMA, _identity, _library_exists

_SOURCE_TABLES = {"messages_content", "folder_messages"}


def _offline_file(path, *, registry=False):
    """Check permissions and reject incomplete or live-journal SQLite inputs."""
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise ValueError("Supply private, operator-owned SQLite files.")
    if registry and info.st_nlink != 1:
        raise ValueError("Supply a separate registry copy without hard links.")
    if any(path.with_name(path.name + suffix).exists() for suffix in ("-wal", "-shm", "-journal")):
        raise ValueError("Supply complete offline files without SQLite sidecars.")
    with path.open("rb") as stream:
        header = stream.read(100)
    if len(header) != 100 or header[:16] != b"SQLite format 3\0" or header[18:20] != b"\x01\x01":
        raise ValueError("Supply standalone SQLite files in DELETE journal mode.")
    page_size = int.from_bytes(header[16:18], "big")
    if page_size == 1:
        page_size = 65536
    pages = int.from_bytes(header[28:32], "big")
    if not page_size or info.st_size % page_size or (header[24:28] == header[92:96] and pages * page_size != info.st_size):
        raise ValueError("The SQLite copy is incomplete.")


@contextmanager
def _source_snapshot(path, registry_path):
    """Read only ordinary content and folder tables in one snapshot."""
    path = Path(path).expanduser().resolve()
    if path.samefile(registry_path):
        raise ValueError("Choose a backup separate from the registry copy.")
    _offline_file(path)
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
        db.execute("PRAGMA trusted_schema = OFF")
        db.execute("BEGIN")
        tables = {name for schema, name, kind, *_ in db.execute("PRAGMA table_list")
                  if schema == "main" and kind == "table"}
        if not _SOURCE_TABLES <= tables:
            raise ValueError("The required v0.1.1 content and folder tables are missing.")
        db.set_authorizer(lambda action, table, *_: sqlite3.SQLITE_DENY
                          if action == sqlite3.SQLITE_READ and table not in _SOURCE_TABLES else sqlite3.SQLITE_OK)
        yield db


def _source_content(db):
    """Stream decoded records and let SQLite group the folder evidence."""
    previous = None
    sql = """SELECT c.msg_hash, c.from_addr, c.to_addr, c.subject, c.body,
                    COALESCE(f.folders, 0), f.folder
             FROM messages_content c LEFT JOIN (
                 SELECT msg_hash, COUNT(DISTINCT folder) AS folders, MIN(folder) AS folder
                 FROM folder_messages GROUP BY msg_hash
             ) f ON f.msg_hash=c.msg_hash ORDER BY c.msg_hash"""
    for key, sender, to, subject, body, count, folder in db.execute(sql):
        fields = sender, to, subject, body
        if (type(key) is not str or key == previous
                or any(item is not None and type(item) is not str for item in fields)):
            raise ValueError("The backup has invalid or duplicate content records.")
        message = Message(None, *fields)
        if message.hash() != key:
            raise ValueError("A backup content record failed verification.")
        previous = key
        yield key, message, count, folder


def _source_observations(db):
    """Stream historical associations and reject conflicts and missing content."""
    previous = None
    for folder, uid, key, found in db.execute(
        """SELECT f.folder, f.uid, f.msg_hash, c.msg_hash FROM folder_messages f
           LEFT JOIN messages_content c ON c.msg_hash=f.msg_hash ORDER BY f.folder, f.uid""",
    ):
        if (type(folder) is not str or not folder or "\0" in folder or type(uid) is not int
                or not 1 <= uid < 2 ** 32 or found is None or previous == (folder, uid)):
            raise ValueError("The backup has invalid or conflicting folder evidence.")
        previous = folder, uid
        yield folder, uid, key, None, "historical"


def _label(count, folder, destinations):
    """Select a historical label only from unambiguous destination evidence."""
    if count > 1:
        return None, "ambiguous"
    if not count:
        return None, "unmapped"
    return (folder, "imported") if folder in destinations else (None, "not_destination")


def _fingerprint(digest, row):
    """Hash one ordered record with explicit field and row boundaries."""
    digest.update(json.dumps(row, ensure_ascii=True, separators=(",", ":")).encode("ascii") + b"\n")


def _replay_rows(db, scope, library):
    """Open ordered cursors over the immutable records and current label presence."""
    if scope is None:
        raise TrainingConflict("The retained history mailbox scope is missing.")
    content = db.execute(
        """SELECT c.msg_hash, c.index_content_key, c.expected_content_digest, i.payload, l.msg_hash,
                  c.from_addr, c.to_addr, c.subject, c.body
           FROM training_content c
           LEFT JOIN index_content i ON i.scope=? AND i.hash=c.index_content_key
           LEFT JOIN training_labels l ON l.library_id=c.library_id AND l.msg_hash=c.msg_hash
           WHERE c.library_id=? ORDER BY c.msg_hash""", (scope, library),
    )
    observations = db.execute(
        """SELECT folder, uid, msg_hash, uidvalidity, evidence FROM training_observations
           WHERE library_id=? ORDER BY folder, uid""", (library,),
    )
    return content, observations


def _transfer_history(db, backup, scope, library, binding, selection, destinations, existing, dry_run):
    """Verify or write one record at a time inside the caller's snapshots."""
    saved_content, saved_observations = _replay_rows(db, scope, library) if existing else (None, None)
    conflict = TrainingConflict("A different history snapshot or damaged records are bound to this mailbox.")
    digest = hashlib.sha256()
    _fingerprint(digest, (HISTORY_ONLY_FORMAT, binding, selection))
    labels = Counter()
    messages = observations = 0
    for key, message, count, folder in _source_content(backup):
        _fingerprint(digest, (key, message.from_addr, message.to_addr, message.subject, message.body))
        label, state = _label(count, folder, destinations)
        labels[state] += 1
        messages += 1
        if existing:
            saved = saved_content.fetchone()
            if not saved or saved[0] != key:
                raise conflict
            _, reference, expected, payload, present, *legacy = saved
            if (present is None or any(value is not None for value in legacy)
                    or verified_history_message(key, reference, expected, payload) != message
                    or _content_slot(db, scope, message)[0] != reference):
                raise conflict
        elif dry_run:
            _content_slot(db, scope, message)
        else:
            db.execute(
                """INSERT INTO training_content (library_id, msg_hash, index_content_key, expected_content_digest)
                   VALUES (?, ?, ?, ?)""",
                (library, key, store_content(db, scope, message), decoded_content_key(encode_index_content(message))),
            )
            db.execute(
                """INSERT INTO training_labels (library_id, msg_hash, folder, state, provenance)
                   VALUES (?, ?, ?, ?, 'cache-folder-evidence')""", (library, key, label, state),
            )
    if not messages:
        raise ValueError("The backup has no content records.")
    for row in _source_observations(backup):
        _fingerprint(digest, row)
        observations += 1
        if existing:
            if saved_observations.fetchone() != row:
                raise conflict
        elif not dry_run:
            db.execute("INSERT INTO training_observations VALUES (?, ?, ?, ?, ?, ?)", (library, *row))
    if existing and (saved_content.fetchone() is not None or saved_observations.fetchone() is not None
                     or existing[3] != digest.hexdigest()):
        raise conflict
    if not existing and not dry_run:
        db.execute("UPDATE training_libraries SET source_digest=? WHERE id=?", (digest.hexdigest(), library))
    return {
        "status": "dry-run" if dry_run else ("unchanged" if existing else "imported"),
        "messages": messages, "observations": observations,
        "source_labels": {state: labels[state] for state in ("imported", "ambiguous", "unmapped", "not_destination")},
    }


def convert_history(registry, owner, account, source, *, host, username, destinations, dry_run=False):
    """Verify a bound backup and apply its history to one offline registry copy."""
    if not username or username.strip() != username:
        raise ValueError("Supply the exact historical mailbox username.")
    binding = mailbox_binding({"host": normalize_host(host), "username": username})
    destinations = sorted(set(destinations))
    if not destinations or any(not folder or "\0" in folder for folder in destinations):
        raise ValueError("Supply the exact historical destination folder names.")
    selection = json.dumps(destinations)
    _offline_file(registry.path, registry=True)
    with registry._connect(read_only=dry_run) as db:
        db.execute("BEGIN" if dry_run else "BEGIN IMMEDIATE")
        scope, settings = scoped_id(db, registry, owner, account)
        if _identity(db, owner, account) != binding or mailbox_binding(settings.values) != binding:
            raise TrainingConflict("The asserted mailbox binding does not match the imported account.")
        installed = _library_exists(db)
        existing = db.execute(
            """SELECT id, source_format, destinations, source_digest, source_provider
               FROM training_libraries WHERE account_id=? AND owner_id=? AND binding=?""",
            (account, owner, binding),
        ).fetchone() if installed else None
        if existing and (existing[1:3] != (HISTORY_ONLY_FORMAT, selection) or existing[4] is not None):
            raise TrainingConflict("A different history import is already bound to this mailbox.")
        library = existing[0] if existing else str(uuid4())
        if not existing and not dry_run:
            initialize_library(db)
            scope, _ = scoped_id(db, registry, owner, account, revision=settings.revision, create=True)
            if not installed:
                for statement in _SCHEMA:
                    db.execute(statement)
            columns = {row[1] for row in db.execute("PRAGMA table_info(training_content)")}
            for column in ("index_content_key", "expected_content_digest"):
                if column not in columns:
                    db.execute(f"ALTER TABLE training_content ADD COLUMN {column} TEXT")
            db.execute(
                """INSERT INTO training_libraries
                   (id, account_id, owner_id, binding, source_digest, source_format, destinations)
                   VALUES (?, ?, ?, ?, '', ?, ?)""",
                (library, account, owner, binding, HISTORY_ONLY_FORMAT, selection),
            )
        with _source_snapshot(source, registry.path) as backup:
            report = _transfer_history(db, backup, scope, library, binding, selection, destinations, existing, dry_run)
        scoped_id(db, registry, owner, account, revision=settings.revision)
    return report


def main():
    """Require the operator's binding assertion and print aggregate results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry-copy", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--account", required=True)
    parser.add_argument("--source-host", required=True)
    parser.add_argument("--source-username", required=True)
    parser.add_argument("--destination", required=True, action="append")
    parser.add_argument("--assert-mailbox-binding", required=True, action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    registry_path = args.registry_copy.expanduser()
    if registry_path.is_symlink():
        parser.exit(1, "Supply a separate registry copy without a symlink.\n")
    try:
        report = convert_history(AccountRegistry(registry_path), args.owner, args.account, args.source,
                                 host=args.source_host, username=args.source_username,
                                 destinations=args.destination, dry_run=args.dry_run)
    except (ValueError, ConfigurationError, PreviewError, OSError, sqlite3.Error):
        parser.exit(1, "Conversion refused. Check the offline copies, mailbox binding and retained history.\n")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
