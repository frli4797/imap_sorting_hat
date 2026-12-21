"""Bounded read-only indexing for a single imported account."""

from dataclasses import astuple
import hashlib
import json
import sqlite3
import time

from imapclient.exceptions import IMAPClientError

from .account_configuration import AccountConfigurationService, ConfigurationError
from .account_mailbox import account_connection, discover_folders, mailbox_binding, time_remaining, uid_field
from .account_registry import ensure_archive_input_index
from .embedding_recovery import ConflictingVectors
from .folders import mailbox_name_key
from .imap import BODY_KEY, HEADER_KEY, parse_message
from .index_library import destination_policy, initialize_library, moved_messages, scoped_id
from .message import Message
from .preview_runner import PreviewError

PASS_SECONDS = 60
FOLDERS_PER_PASS = 12
UID_WINDOW = 2048
FETCH_BATCH = 8
MESSAGE_BYTES = 4 * 1024 * 1024
EMBEDDINGS_PER_PASS = 16
_FIELDS = [field.replace(b"BODY[", b"BODY.PEEK[", 1) for field in (HEADER_KEY, BODY_KEY)]


def _select(imap, folder, deadline):
    """Read identity and high water from EXAMINE only."""
    time_remaining(deadline)
    selected = imap.select_folder(folder, readonly=True)
    if b"UIDNOTSTICKY" in selected:
        raise PreviewError("uidvalidity_unavailable")
    return (uid_field(selected, b"UIDVALIDITY", "uidvalidity_unavailable"),
            uid_field(selected, b"UIDNEXT", "mailbox_read_failed") - 1)


def _read_window(imap, first, last, known, deadline, *, ascending):
    """Fetch complete new messages from one bounded UID range."""
    if first > last:
        return first, last, [], {}, []
    time_remaining(deadline)
    uids = imap.search(["UID", f"{first}:{last}"])
    if any(type(uid) is not int or not first <= uid <= last for uid in uids):
        raise PreviewError("index_search_incomplete")
    uids = sorted(set(uids), reverse=not ascending)
    # Known UIDs cost no body fetch. Stop just before the first unprocessed UID.
    missing = [uid for uid in uids if uid not in known]
    if len(missing) > FETCH_BATCH:
        boundary = missing[FETCH_BATCH]
        if ascending:
            last = boundary - 1
        else:
            first = boundary + 1
        uids = [uid for uid in uids if first <= uid <= last]
        missing = missing[:FETCH_BATCH]
    messages, oversized = {}, []
    if missing:
        time_remaining(deadline)
        sizes = imap.fetch(missing, ["RFC822.SIZE"])
        for uid in missing:
            size = sizes.get(uid, {}).get(b"RFC822.SIZE")
            if type(size) is not int or size < 0:
                raise PreviewError("index_fetch_incomplete")
            if size > MESSAGE_BYTES:
                oversized.append(uid)
        missing = [uid for uid in missing if uid not in oversized]
    if missing:
        time_remaining(deadline)
        parts = imap.fetch(missing, _FIELDS)
        for uid in missing:
            raw = {key.replace(b'"', b""): value for key, value in parts.get(uid, {}).items()}
            if not all(type(raw.get(key)) is bytes and len(raw[key]) <= MESSAGE_BYTES
                       for key in (HEADER_KEY, BODY_KEY)) or len(raw[BODY_KEY]) < sizes[uid][b"RFC822.SIZE"]:
                raise PreviewError("index_fetch_incomplete")
            messages[uid] = parse_message(raw)
    return first, last, uids, messages, oversized


def _discover(registry, owner, account, revision, imap, config, deadline):
    """Refresh eligible folders and keep previously observed destinations on removal."""
    resolved = discover_folders(imap, config, deadline)
    eligible = {mailbox_name_key(name) for name in resolved.training_folders}
    folders = {mailbox_name_key(name): name for name in resolved.scan_folders + resolved.training_folders}
    seen = {mailbox_name_key(folder.name) for folder in resolved.available_folders if folder.selectable}
    with registry._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        initialize_library(db)
        scope, snapshot = scoped_id(db, registry, owner, account, revision=revision, create=True)
        policy = destination_policy(snapshot.values)
        for (name,) in db.execute("SELECT name FROM index_folders WHERE scope=?", (scope,)).fetchall():
            if name not in folders:
                db.execute(
                    """UPDATE index_folders SET listed=0, verified=0, revision=?,
                       disappeared=MAX(disappeared, ?),
                       eligible=CASE WHEN ? OR revision NOT IN (?, ?) THEN 0 ELSE eligible END
                       WHERE scope=? AND name=?""",
                    (policy, name not in seen, name in seen, policy, revision, scope, name),
                )
        db.executemany(
            """INSERT INTO index_folders (scope, name, revision, eligible, listed) VALUES (?, ?, ?, ?, 1)
               ON CONFLICT(scope, name) DO UPDATE SET revision=excluded.revision,
               eligible=excluded.eligible, listed=1""",
            ((scope, name, policy, name in eligible) for name in folders),
        )
        order = db.execute(
            """SELECT name FROM index_folders WHERE scope=? AND listed=1
               ORDER BY attempted, name LIMIT ?""", (scope, FOLDERS_PER_PASS),
        ).fetchall()
    return scope, [(name, folders[name]) for (name,) in order]


def _begin_folder(registry, scope, name):
    """Rotate even after a timeout so another folder can run next."""
    with registry._connect() as db:
        db.execute("UPDATE index_folders SET attempted=?, verified=0 WHERE scope=? AND name=?", (time.time(), scope, name))
        return db.execute(
            """SELECT f.validity, f.newest, f.history, f.disappeared, COALESCE(c.high_water, f.newest)
               FROM index_folders f LEFT JOIN index_coverage c
                 ON c.scope=f.scope AND c.folder=f.name AND c.validity=f.validity
               WHERE f.scope=? AND f.name=?""", (scope, name),
        ).fetchone()


def _commit_window(registry, owner, account, revision, scope, name, validity, newest,
                   history, first, last, uids, messages, oversized, *, reconcile, verified, verified_high=None):
    """Persist observations and their exact covered range in one commit."""
    now = time.time()
    with registry._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        if scoped_id(db, registry, owner, account, revision=revision)[0] != scope:
            raise PreviewError("configuration_changed")
        for uid, message in messages.items():
            key = message.hash()
            payload = json.dumps(astuple(message)[1:], ensure_ascii=False)
            existing = db.execute("SELECT payload FROM index_content WHERE scope=? AND hash=?", (scope, key)).fetchone()
            if existing is not None and json.loads(existing[0]) != json.loads(payload):
                key = "decoded-v1:" + hashlib.sha256(payload.encode()).hexdigest()
            db.execute("INSERT OR IGNORE INTO index_content VALUES (?, ?, ?)", (scope, key, payload))
            if json.loads(db.execute("SELECT payload FROM index_content WHERE scope=? AND hash=?",
                                     (scope, key)).fetchone()[0]) != json.loads(payload):
                raise PreviewError("index_content_conflict")
            db.execute(
                """INSERT INTO index_observations (scope, folder, validity, uid, hash, first_seen)
                   VALUES (?, ?, ?, ?, ?, ?)""", (scope, name, validity, uid, key, now),
            )
        db.execute(
            "DELETE FROM index_gaps WHERE scope=? AND folder=? AND validity=? AND uid BETWEEN ? AND ?",
            (scope, name, validity, first, last),
        )
        db.executemany("INSERT INTO index_gaps VALUES (?, ?, ?, ?)",
                       ((scope, name, validity, uid) for uid in oversized))
        # Only a successfully read reconciliation window can contribute absence evidence.
        if reconcile:
            db.execute(
                """UPDATE index_observations SET absent=MIN(2, absent+1)
                   WHERE scope=? AND folder=? AND validity=? AND uid BETWEEN ? AND ?""",
                (scope, name, validity, first, last),
            )
        db.executemany(
            """UPDATE index_observations SET absent=0
               WHERE scope=? AND folder=? AND validity=? AND uid=? AND absent<>0""",
            ((scope, name, validity, uid) for uid in uids),
        )
        db.execute(
            """UPDATE index_folders SET validity=?, newest=?, history=?, verified=?, disappeared=0
               WHERE scope=? AND name=?""",
            (validity, newest, history, verified, scope, name),
        )

        if verified_high is not None:
            _record_coverage(db, scope, name, validity, newest, verified_high, history, verified, now)


def _record_coverage(db, scope, folder, validity, observed, high_water, history, verified, now):
    """Update the verified high water and preserve the last completed sweep for this generation."""
    db.execute(
        """INSERT INTO index_coverage (scope, folder, validity, high_water) VALUES (?, ?, ?, ?)
           ON CONFLICT(scope, folder) DO UPDATE SET
             high_water=excluded.high_water, validity=excluded.validity,
             completed_high=CASE WHEN index_coverage.validity=excluded.validity THEN completed_high END,
             completed_at=CASE WHEN index_coverage.validity=excluded.validity THEN completed_at END""",
        (scope, folder, validity, high_water),
    )
    if not verified or history != 0 or observed != high_water:
        return
    gap = db.execute(
        "SELECT 1 FROM index_gaps WHERE scope=? AND folder=? AND validity=? LIMIT 1",
        (scope, folder, validity),
    ).fetchone()
    if gap is None:
        db.execute(
            "UPDATE index_coverage SET completed_high=?, completed_at=? WHERE scope=? AND folder=?",
            (high_water, now, scope, folder),
        )


def _index_folder(registry, owner, account, revision, imap, scope, name, folder, deadline):
    """Give arrivals and a repeating historical sweep separate budgets."""
    previous_validity, observed, history, disappeared, previous_high = _begin_folder(registry, scope, name)
    validity, newest = _select(imap, folder, deadline)
    if disappeared and previous_validity == validity:
        raise PreviewError("uidvalidity_reused")
    if previous_validity != validity:
        observed, history = newest, newest
    elif newest < max(observed, previous_high):
        raise PreviewError("uidnext_regressed")
    verified_high = newest
    history = history or newest
    count, errors = 0, []
    windows = []
    if newest - observed > FETCH_BATCH:
        windows.append(("tail", max(observed + 1, newest - UID_WINDOW + 1), newest))
    if newest > observed:
        windows.append(("arrivals", observed + 1, min(newest, observed + UID_WINDOW)))
    windows.append(("history", max(1, history - UID_WINDOW + 1), history))
    for lane, low, high in windows:
        with registry._connect(read_only=True) as db:
            known = {uid for (uid,) in db.execute(
                """SELECT uid FROM index_observations
                   WHERE scope=? AND folder=? AND validity=? AND uid BETWEEN ? AND ?""",
                (scope, name, validity, low, high),
            )}
            moved = moved_messages(db, scope, name, validity, low, high)
        try:
            first, last, uids, messages, oversized = _read_window(
                imap, low, high, known | moved.keys(), deadline, ascending=lane == "arrivals",
            )
        except PreviewError as exc:
            if exc.code != "index_fetch_incomplete":
                raise
            errors.append(exc.code)
            continue
        messages.update({uid: moved[uid] for uid in uids if uid not in known and uid in moved})
        verified_validity, verified_newest = _select(imap, folder, deadline)
        if verified_validity != validity:
            raise PreviewError("uidvalidity_changed")
        if verified_newest < verified_high:
            raise PreviewError("uidnext_regressed")
        verified_high = verified_newest
        # A fast-tail read never moves either durable cursor over an unread range.
        reconcile = lane == "history"
        if lane == "arrivals":
            observed = last
        if reconcile:
            history = first - 1
        _commit_window(registry, owner, account, revision, scope, name, validity,
                       observed, history, first, last, uids, messages, oversized,
                       reconcile=reconcile, verified=reconcile and not errors and not oversized,
                       verified_high=verified_high)
        count += len(messages)
        if oversized:
            errors.append("index_message_too_large")
    return count, errors


def _process_embeddings(registry, owner, account, scope, binding, revision, select_profile, ensure_embedding):
    """Retry a bounded queue and invalidate completions when activation changes."""
    profile_args = registry, owner, account, binding
    selection = select_profile(*profile_args) if select_profile else None
    if not selection:
        return _embedding_counts(registry, scope, None, {}), set()
    profile, generation = selection
    with registry._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        scoped_id(db, registry, owner, account, revision=revision)
        ensure_archive_input_index(db)
        pending = db.execute(
            """SELECT c.hash, c.payload FROM index_content c LEFT JOIN index_embeddings e
               ON e.scope=c.scope AND e.hash=c.hash AND e.profile=? AND e.generation=?
               WHERE c.scope=? AND COALESCE(e.completed, 0)=0
               ORDER BY COALESCE(e.attempted, 0), c.hash LIMIT ?""",
            (profile, generation, scope, EMBEDDINGS_PER_PASS),
        ).fetchall()
        db.executemany(
            """INSERT INTO index_embeddings (scope, hash, profile, generation, attempted) VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(scope, hash, profile, generation) DO UPDATE SET attempted=excluded.attempted""",
            ((scope, key, profile, generation, time.time()) for key, _ in pending),
        )
    counts = dict(reused=0, created=0)
    issues = set()
    for key, payload in pending if ensure_embedding is not None else ():
        if select_profile(*profile_args) != selection:
            break
        try:
            message = Message(None, *json.loads(payload))
            result = ensure_embedding(
                registry=registry, owner=owner, account=account, binding=binding,
                msg_hash=message.hash(), message=message, profile=profile,
            )
        except ConflictingVectors:
            issues.add("vector_conflict")
            continue
        except ConfigurationError:
            issues.add("embedding_credential_rejected")
            continue
        except Exception:
            # Exception details may include message content or credentials.
            issues.add("embedding_request_failed")
            continue
        if result in counts:
            with registry._connect() as db:
                db.execute("BEGIN IMMEDIATE")
                scoped_id(db, registry, owner, account, revision=revision)
                if select_profile(*profile_args) != selection:
                    break
                db.execute(
                    "UPDATE index_embeddings SET completed=1 WHERE scope=? AND hash=? AND profile=? AND generation=?",
                    (scope, key, profile, generation),
                )
            counts[result] += 1
    current = select_profile(*profile_args)
    return _embedding_counts(registry, scope, current, counts if current == selection else {}), issues


def _embedding_counts(registry, scope, selection, counts):
    """Count pending content against the current profile generation only."""
    profile, generation = selection or (None, None)
    with registry._connect(read_only=True) as db:
        count, = db.execute(
            """SELECT COUNT(*) FROM index_content c WHERE c.scope=? AND NOT EXISTS (
               SELECT 1 FROM index_embeddings e WHERE e.scope=c.scope AND e.hash=c.hash
               AND e.profile=? AND e.generation=? AND e.completed=1)""", (scope, profile, generation),
        ).fetchone()
    return counts | {"pending": count}


def recovery_adapter(*, key_file=None, limit=0):
    """Wire the sibling service with an optional explicitly bounded provider."""
    try:
        from .embedding_recovery import EmbeddingService, training_profile_selection
    except ModuleNotFoundError as exc:
        if exc.name != f"{__package__}.embedding_recovery":
            raise
        if key_file:
            raise PreviewError("embedding_service_unavailable") from None
        return None, None
    if key_file:
        from .embedding_recovery import openai_provider

        service = EmbeddingService(prepare=openai_provider(key_file), allow_provider=True, limit=limit)
    else:
        service = EmbeddingService()
    return training_profile_selection, service.ensure_embedding


def index_account(registry, owner, account, *, connection=account_connection,
                  select_profile=None, ensure_embedding=None):
    """Index without opening embedding credentials or authorizing mailbox changes."""
    service = AccountConfigurationService(registry)
    try:
        service.authorize(owner, account)
        with service.operation_lock("index-pass", account):
            config, revision = service.network_config(owner, account, require_imported=True)
            binding = mailbox_binding(config)
            deadline = time.monotonic() + PASS_SECONDS
            indexed, errors = 0, []
            with connection(config, deadline) as imap:
                scope, folders = _discover(registry, owner, account, revision, imap, config, deadline)
                for name, folder in folders:
                    try:
                        added, issues = _index_folder(
                            registry, owner, account, revision, imap, scope, name, folder, deadline,
                        )
                        indexed += added
                        errors.extend(issues)
                    except (OSError, IMAPClientError, ValueError, RecursionError):
                        errors.append("index_folder_read_failed")
                    except PreviewError as exc:
                        if exc.code in ("deadline_exceeded", "configuration_changed"):
                            raise
                        errors.append(exc.code)
            embeddings, embedding_issues = _process_embeddings(
                registry, owner, account, scope, binding, revision, select_profile, ensure_embedding,
            )
            errors.extend(embedding_issues)
            with registry._connect(read_only=True) as db:
                gaps, = db.execute(
                    """SELECT COUNT(*) FROM index_gaps g JOIN index_folders f
                       ON f.scope=g.scope AND f.name=g.folder AND f.validity=g.validity
                       WHERE g.scope=? AND f.listed=1""", (scope,),
                ).fetchone()
            return {"status": "partial" if errors or gaps else "complete", "indexed": indexed,
                    "issues": sorted(set(errors)), "oversized_pending": gaps, "embeddings": embeddings}
    except (ConfigurationError, PreviewError) as exc:
        return {"status": exc.code}
    except (OSError, IMAPClientError, sqlite3.Error, ValueError):
        return {"status": "index_pass_failed"}
