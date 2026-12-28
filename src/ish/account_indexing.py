"""Bounded read-only indexing for a single imported account."""

import json
import sqlite3
import time

from imapclient.exceptions import IMAPClientAbortError, IMAPClientError, ProtocolError

from .account_configuration import AccountConfigurationService, ConfigurationError
from .account_mailbox import account_connection, discover_folders, mailbox_binding, time_remaining, uid_field
from .account_registry import ensure_archive_input_index
from .embedding_compatibility import PROFILES
from .embedding_recovery import ConflictingVectors, EmbeddingService, openai_provider, training_profile_selection
from .folders import mailbox_name_key
from .imap import BODY_KEY, HEADER_KEY, parse_message
from .index_library import (
    destination_policy, initialize_library, moved_messages, prioritize_embedding, scoped_id, store_observation,
)
from .message import Message
from .observation_evidence import discover_scan, record_arrival, record_window, reset_generation, start_scan
from .preview_runner import PreviewError

PASS_SECONDS = 60
FOLDERS_PER_PASS = 12
UID_WINDOW = 2048
FETCH_BATCH = 40
FETCH_BYTES = 8 * 1024 * 1024
UNREADABLE_ATTEMPTS = 3
MESSAGE_BYTES = 4 * 1024 * 1024
EMBEDDINGS_PER_PASS = 16
POLL_EMBEDDINGS_PER_PASS = 64
_EMBEDDING_QUEUE = 256
_EMBEDDING_RECHECK = 64
_FIELDS = [field.replace(b"BODY[", b"BODY.PEEK[", 1) for field in (HEADER_KEY, BODY_KEY)]
_HAS_INDEXED_COPY = """EXISTS (SELECT 1 FROM index_observations o WHERE o.scope=c.scope AND o.hash=c.hash)"""


def _select(imap, folder, deadline):
    """Read identity and high water from EXAMINE only."""
    time_remaining(deadline)
    selected = imap.select_folder(folder, readonly=True)
    if b"UIDNOTSTICKY" in selected:
        raise PreviewError("uidvalidity_unavailable")
    return (uid_field(selected, b"UIDVALIDITY", "uidvalidity_unavailable"),
            uid_field(selected, b"UIDNEXT", "mailbox_read_failed") - 1)


def _fetch_with_isolation(imap, uids, fields, deadline, *, rejected):
    """Split tagged failures and empty grouped replies on a usable IMAP session."""
    time_remaining(deadline)
    try:
        parts = imap.fetch(uids, fields)
    except IMAPClientError as exc:
        # Abort, parser and state errors cannot isolate a UID on this connection.
        if rejected is None or type(exc) is not IMAPClientError:
            raise
        parts = {}
    if parts or rejected is None:
        return parts
    if len(uids) == 1:
        rejected.add(uids[0])
        return {}
    middle = len(uids) // 2
    return (_fetch_with_isolation(imap, uids[:middle], fields, deadline, rejected=rejected)
            | _fetch_with_isolation(imap, uids[middle:], fields, deadline, rejected=rejected))


def _message_parts(parts, uid, size):
    """Accept only complete, unoffset literals within the per-part limits."""
    raw = {key.replace(b'"', b""): value for key, value in parts.get(uid, {}).items()}
    if all(type(raw.get(key)) is bytes and len(raw[key]) <= MESSAGE_BYTES for key in (HEADER_KEY, BODY_KEY)):
        if len(raw[BODY_KEY]) >= size:
            return raw
    return None


def _read_window(imap, first, last, known, deadline, *, ascending, unreadable=None):
    """Fetch complete new messages from one bounded UID range."""
    if first > last:
        return first, last, [], {}, []
    time_remaining(deadline)
    uids = imap.search(["UID", f"{first}:{last}"])
    if any(type(uid) is not int or not first <= uid <= last for uid in uids):
        raise PreviewError("index_search_incomplete")
    uids = sorted(set(uids), reverse=not ascending)
    # Known UIDs cost no body fetch. Stop just before the first unprocessed UID.
    unobserved = [uid for uid in uids if uid not in known]
    candidates = unobserved[:FETCH_BATCH]
    messages, oversized, missing = {}, [], []
    expected = 0
    boundary = None
    if candidates:
        size_fields = ["RFC822.SIZE"]
        sizes = _fetch_with_isolation(imap, candidates, size_fields, deadline, rejected=unreadable)
        for uid in candidates:
            size = sizes.get(uid, {}).get(b"RFC822.SIZE")
            if ((type(size) is not int or size < 0) and unreadable is not None
                    and len(candidates) > 1 and uid not in unreadable):
                sizes.update(_fetch_with_isolation(imap, [uid], size_fields, deadline, rejected=unreadable))
                size = sizes.get(uid, {}).get(b"RFC822.SIZE")
            if type(size) is not int or size < 0:
                if unreadable is None:
                    raise PreviewError("index_fetch_incomplete")
                unreadable.add(uid)
                continue
            if size > MESSAGE_BYTES:
                oversized.append(uid)
                continue
            # The header-field literal overlaps the full RFC822 body.
            if expected + 2 * size > FETCH_BYTES:
                boundary = uid
                break
            missing.append(uid)
            expected += 2 * size
        if boundary is None and len(unobserved) > FETCH_BATCH:
            boundary = unobserved[FETCH_BATCH]
    if missing:
        isolate = unreadable is not None
        parts = _fetch_with_isolation(imap, missing, _FIELDS, deadline, rejected=unreadable)
        actual = 0
        for uid in missing:
            size = sizes[uid][b"RFC822.SIZE"]
            raw = _message_parts(parts, uid, size)
            if raw is None and isolate and parts and len(missing) > 1 and uid not in unreadable:
                single = _fetch_with_isolation(imap, [uid], _FIELDS, deadline, rejected=unreadable)
                raw = _message_parts(single, uid, size)
            if raw is None:
                if unreadable is None:
                    raise PreviewError("index_fetch_incomplete")
                unreadable.add(uid)
                continue
            part_bytes = len(raw[HEADER_KEY]) + len(raw[BODY_KEY])
            if actual + part_bytes <= FETCH_BYTES:
                try:
                    messages[uid] = parse_message(raw)
                except (ValueError, RecursionError):
                    if unreadable is None:
                        raise
                    unreadable.add(uid)
            elif actual <= FETCH_BYTES:
                # The server underestimated its literals. Keep the validated prefix and
                # leave the remainder for the next window, in the same scan direction.
                boundary = uid
            actual += part_bytes
    if boundary is not None:
        if ascending:
            last = boundary - 1
        else:
            first = boundary + 1
        uids = [uid for uid in uids if first <= uid <= last]
        oversized = [uid for uid in oversized if first <= uid <= last]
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
        previous = db.execute("SELECT name, eligible, listed FROM index_folders WHERE scope=?", (scope,)).fetchall()
        discover_scan(db, scope, revision, {name for name, _, listed in previous if listed} != folders.keys())
        for name, was_eligible, _ in previous:
            if was_eligible != (name in eligible):
                db.execute(
                    """UPDATE index_observations SET filing_eligible=?
                       WHERE scope=? AND folder=? AND filing_eligible IS NULL""", (was_eligible, scope, name),
                )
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


def _begin_folder(registry, scope, name, *, rotate):
    """Rotate even after a timeout so another folder can run next."""
    with registry._connect() as db:
        if rotate:
            db.execute("UPDATE index_folders SET attempted=?, verified=0 WHERE scope=? AND name=?",
                       (time.time(), scope, name))
        return db.execute(
            """SELECT f.validity, f.newest, f.history, f.disappeared,
                      COALESCE(c.high_water, f.newest), c.completed_high
               FROM index_folders f LEFT JOIN index_coverage c
                 ON c.scope=f.scope AND c.folder=f.name AND c.validity=f.validity
               WHERE f.scope=? AND f.name=?""", (scope, name),
        ).fetchone()


def _commit_window(registry, owner, account, revision, scope, name, validity, newest,
                   history, first, last, uids, messages, oversized, *, reconcile, verified, verified_high=None,
                   unreadable=(), quarantined=(), arrival_after=None, generation_changed=False):
    """Persist observations and their exact covered range in one commit."""
    now = time.time()
    with registry._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        if scoped_id(db, registry, owner, account, revision=revision)[0] != scope:
            raise PreviewError("configuration_changed")
        if generation_changed:
            reset_generation(db, scope, name)
        for uid, message in messages.items():
            key, observation = store_observation(db, scope, name, validity, uid, message, now)
            if not reconcile:
                prioritize_embedding(db, scope, key, 0)
            if arrival_after is not None and uid > arrival_after and observation is not None:
                record_arrival(db, scope, observation, now)
        db.execute(
            "DELETE FROM index_gaps WHERE scope=? AND folder=? AND validity=? AND uid BETWEEN ? AND ?",
            (scope, name, validity, first, last),
        )
        db.executemany("INSERT INTO index_gaps VALUES (?, ?, ?, ?)",
                       ((scope, name, validity, uid) for uid in oversized))
        _record_unreadable(db, scope, name, validity, first, last, unreadable, quarantined)
        # Keep the existing absence count for the operator-confirmed correction path.
        present = json.dumps(list(uids))
        if reconcile:
            db.execute(
                """UPDATE index_observations SET absent=absent+1
                   WHERE scope=? AND folder=? AND validity=? AND uid BETWEEN ? AND ? AND absent<2
                     AND uid NOT IN (SELECT value FROM json_each(?))""", (scope, name, validity, first, last, present),
            )
        db.execute(
            """UPDATE index_observations SET absent=0 WHERE scope=? AND folder=? AND validity=? AND absent<>0
               AND uid IN (SELECT value FROM json_each(?))""", (scope, name, validity, present),
        )
        db.execute(
            """UPDATE index_folders SET validity=?, newest=?, history=?, verified=?, disappeared=0
               WHERE scope=? AND name=?""",
            (validity, newest, history, verified, scope, name),
        )

        if verified_high is not None:
            _record_coverage(db, scope, name, validity, newest, verified_high, history, verified, now)
        if reconcile and verified and verified_high is not None:
            record_window(db, scope, name, validity, first, last, present, caught_up=newest == verified_high, now=now)


def _record_unreadable(db, scope, folder, validity, first, last, unreadable, quarantined):
    """Retain unresolved UID evidence until a verified window reads or excludes that UID."""
    identity = scope, folder, validity
    existing = {uid for (uid,) in db.execute(
        """SELECT uid FROM index_unreadable
           WHERE scope=? AND folder=? AND validity=? AND uid BETWEEN ? AND ?""", (*identity, first, last),
    )}
    db.executemany("DELETE FROM index_unreadable WHERE scope=? AND folder=? AND validity=? AND uid=?",
                   ((*identity, uid) for uid in existing.difference(unreadable, quarantined)))
    db.executemany(
        """INSERT INTO index_unreadable VALUES (?, ?, ?, ?, 1)
           ON CONFLICT(scope, folder, validity, uid) DO UPDATE SET attempts=attempts+1""",
        ((*identity, uid) for uid in unreadable),
    )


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
        """SELECT 1 FROM index_gaps WHERE scope=? AND folder=? AND validity=?
           UNION ALL SELECT 1 FROM index_unreadable WHERE scope=? AND folder=? AND validity=? LIMIT 1""",
        (scope, folder, validity, scope, folder, validity),
    ).fetchone()
    if gap is None:
        db.execute(
            "UPDATE index_coverage SET completed_high=?, completed_at=? WHERE scope=? AND folder=?",
            (high_water, now, scope, folder),
        )


def _index_folder(registry, owner, account, revision, imap, scope, name, folder, deadline, *, sweep):
    """Run one arrival or historical chunk without crossing an unprocessed UID."""
    previous_validity, observed, history, disappeared, previous_high, completed = _begin_folder(
        registry, scope, name, rotate=not sweep,
    )
    validity, newest = _select(imap, folder, deadline)
    if disappeared and previous_validity == validity:
        raise PreviewError("uidvalidity_reused")
    if previous_validity != validity:
        observed, history, completed = newest, newest, None
    elif newest < max(observed, previous_high):
        raise PreviewError("uidnext_regressed")
    verified_high = newest
    history = history or newest
    count, errors = 0, []
    windows = []
    if sweep:
        windows.append(("history", max(1, history - UID_WINDOW + 1), history))
    else:
        if newest - observed > FETCH_BATCH:
            windows.append(("tail", max(observed + 1, newest - UID_WINDOW + 1), newest))
        if newest > observed:
            windows.append(("arrivals", observed + 1, min(newest, observed + UID_WINDOW)))
    for lane, low, high in windows:
        with registry._connect(read_only=True) as db:
            known = {uid for (uid,) in db.execute(
                """SELECT uid FROM index_observations
                   WHERE scope=? AND folder=? AND validity=? AND uid BETWEEN ? AND ?""",
                (scope, name, validity, low, high),
            )}
            moved = moved_messages(db, scope, name, validity, low, high)
            quarantined = {uid for (uid,) in db.execute(
                """SELECT uid FROM index_unreadable
                   WHERE scope=? AND folder=? AND validity=? AND uid BETWEEN ? AND ? AND attempts>=?""",
                (scope, name, validity, low, high, UNREADABLE_ATTEMPTS),
            )}
        quarantined.difference_update(known, moved)
        unreadable = set()
        first, last, uids, messages, oversized = _read_window(
            imap, low, high, known | moved.keys() | quarantined, deadline,
            ascending=lane == "arrivals", unreadable=unreadable,
        )
        unreadable.intersection_update(uids)
        quarantined.intersection_update(uids)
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
        complete = not (errors or oversized or unreadable or quarantined)
        # A deferred body can already belong to a previously verified UID range.
        arrival_after = previous_high if lane == "arrivals" and complete else None
        _commit_window(
            registry, owner, account, revision, scope, name, validity, observed, history,
            first, last, uids, messages, oversized, reconcile=reconcile,
            verified=reconcile and complete, verified_high=verified_high, unreadable=unreadable,
            quarantined=quarantined, arrival_after=arrival_after,
            generation_changed=previous_validity is not None and previous_validity != validity,
        )
        count += len(messages)
        if oversized:
            errors.append("index_message_too_large")
    progressed = bool(windows) and not errors and (
        observed < verified_high or (sweep and history > 0 and completed is None)
    )
    return count, errors, progressed


def _embedding_candidates(rows):
    """Keep damaged stored payloads out of the embedding batch."""
    candidates, issues = [], set()
    for key, payload, priority in rows:
        try:
            fields = json.loads(payload)
        except (TypeError, ValueError, RecursionError):
            fields = None
        if not isinstance(fields, list) or len(fields) != 4 or any(
            value is not None and not isinstance(value, str) for value in fields
        ):
            issues.add("embedding_cache_invalid")
            continue
        candidates.append((key, Message(None, *fields), priority))
    return candidates, issues


def _recheck_completed_embeddings(db, owner, account, scope, binding, profile, generation):
    """Recheck the least recently verified completions and reopen any stale entries."""
    if profile not in PROFILES:
        return set()
    queue = (scope, profile, generation)
    completed = db.execute(
        f"""SELECT e.hash, c.payload FROM index_embeddings e JOIN index_content c USING (scope, hash)
           WHERE e.scope=? AND e.profile=? AND e.generation=? AND e.completed=1 AND {_HAS_INDEXED_COPY}
           ORDER BY e.attempted, e.hash LIMIT ?""",
        (*queue, _EMBEDDING_RECHECK),
    ).fetchall()
    if not completed:
        return set()
    candidates, issues = _embedding_candidates((key, payload, 2) for key, payload in completed)
    selection, _, verified, _, inspection_issues = EmbeddingService.inspect_indexed(
        db, owner, account, binding, PROFILES[profile], generation, candidates,
    )
    issues.update(inspection_issues)
    if selection is None:
        return issues
    newest, = db.execute(
        """SELECT MAX(attempted) FROM index_embeddings
           WHERE scope=? AND profile=? AND generation=? AND completed=1""", queue,
    ).fetchone()
    # Advance verified entries even when the clock stands still or moves backwards.
    checked = max(time.time(), newest + .001)
    db.executemany(
        """UPDATE index_embeddings SET completed=?, attempted=COALESCE(?, attempted)
           WHERE scope=? AND profile=? AND generation=? AND hash=?""",
        ((key in verified, checked if key in verified else None, *queue, key) for key, _ in completed),
    )
    # New arrivals already reopened their own completion before this recheck.
    db.executemany(
        "DELETE FROM index_embedding_priority WHERE scope=? AND hash=? AND priority=0",
        ((scope, key) for key, _ in completed),
    )
    return issues


def _process_embeddings(registry, owner, account, scope, binding, revision, select_profile,
                        ensure_embeddings):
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
        issues = _recheck_completed_embeddings(db, owner, account, scope, binding, profile, generation)
        queue = f"""SELECT c.hash, c.payload, COALESCE(p.priority, 2) AS priority,
                          COALESCE(e.attempted, 0) AS attempted
                   FROM index_content c LEFT JOIN index_embeddings e
                   ON e.scope=c.scope AND e.hash=c.hash AND e.profile=? AND e.generation=?
                   LEFT JOIN index_embedding_priority p ON p.scope=c.scope AND p.hash=c.hash
                   WHERE c.scope=? AND COALESCE(e.completed, 0)=0 AND {_HAS_INDEXED_COPY}"""
        # Give each lane space in the sample so blocked inputs cannot hide another lane.
        pending = db.execute(
            f"""WITH pending AS ({queue})
                SELECT hash, payload, priority FROM (
                    SELECT * FROM pending WHERE priority=0 ORDER BY attempted, hash LIMIT ?
                ) UNION ALL SELECT hash, payload, priority FROM (
                    SELECT * FROM pending WHERE priority=1 ORDER BY attempted, hash LIMIT ?
                ) UNION ALL SELECT hash, payload, priority FROM (
                    SELECT * FROM pending WHERE priority=2 ORDER BY attempted, hash LIMIT ?
                )""",
            (profile, generation, scope, POLL_EMBEDDINGS_PER_PASS, POLL_EMBEDDINGS_PER_PASS, _EMBEDDING_QUEUE),
        ).fetchall()
        db.executemany(
            """INSERT INTO index_embeddings (scope, hash, profile, generation, attempted) VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(scope, hash, profile, generation) DO UPDATE SET attempted=excluded.attempted""",
            ((scope, key, profile, generation, time.time()) for key, _, _ in pending),
        )
    counts = dict(reused=0, created=0)
    results = {}
    if ensure_embeddings is not None:
        candidates, payload_issues = _embedding_candidates(pending)
        issues.update(payload_issues)
    else:
        candidates = []
    if candidates:
        try:
            results, request_issues = ensure_embeddings(
                registry=registry, owner=owner, account=account, binding=binding,
                profile=profile, generation=generation,
                candidates=candidates,
            )
            issues.update(request_issues)
        except ConflictingVectors:
            issues.add("vector_conflict")
        except ConfigurationError:
            issues.add("embedding_credential_rejected")
        except sqlite3.Error:
            raise
        except Exception:
            issues.add("embedding_request_failed")
    completed = [(key, result) for key, result in results.items() if result in counts]
    if completed:
        with registry._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            scoped_id(db, registry, owner, account, revision=revision)
            if select_profile(*profile_args) == selection:
                db.executemany(
                    "UPDATE index_embeddings SET completed=1 WHERE scope=? AND hash=? AND profile=? AND generation=?",
                    ((scope, key, profile, generation) for key, _ in completed),
                )
                db.executemany(
                    "DELETE FROM index_embedding_priority WHERE scope=? AND hash=?",
                    ((scope, key) for key, _ in completed),
                )
                for _, result in completed:
                    counts[result] += 1
    current = select_profile(*profile_args)
    return _embedding_counts(registry, scope, current, counts if current == selection else {}), issues


def _embedding_counts(registry, scope, selection, counts):
    """Count work still pending after the bounded exact-input checks."""
    profile, generation = selection or (None, None)
    with registry._connect(read_only=True) as db:
        count, = db.execute(
            f"""SELECT COUNT(*) FROM index_content c WHERE c.scope=? AND {_HAS_INDEXED_COPY}
                AND NOT EXISTS (SELECT 1 FROM index_embeddings e WHERE e.scope=c.scope AND e.hash=c.hash
                                AND e.profile=? AND e.generation=? AND e.completed=1)""",
            (scope, profile, generation),
        ).fetchone()
    return counts | {"pending": count}


def recovery_adapter(*, key_file=None, limit=0):
    """Select the active profile and process a batch with optional provider access."""
    if key_file:
        service = EmbeddingService(prepare=openai_provider(key_file), allow_provider=True, limit=limit)
    else:
        service = EmbeddingService()
    return training_profile_selection, service.ensure_embeddings


def retry_unreadable(registry, owner, account):
    """Re-enable bounded reads of quarantined messages after operator intervention."""
    service = AccountConfigurationService(registry)
    service.authorize(owner, account)
    with service.operation_lock("index-pass", account), registry._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        initialize_library(db)
        scope, _ = scoped_id(db, registry, owner, account)
        db.execute("UPDATE index_unreadable SET attempts=0 WHERE scope=? AND attempts>=?",
                   (scope, UNREADABLE_ATTEMPTS))


def index_account(registry, owner, account, *, connection=account_connection,
                  select_profile=None, ensure_embeddings=None):
    """Index without opening embedding credentials or authorizing mailbox changes."""
    service = AccountConfigurationService(registry)
    try:
        service.authorize(owner, account)
        with service.operation_lock("index-pass", account):
            config, revision = service.network_config(owner, account, require_imported=True)
            start_scan(registry, owner, account, revision)
            binding = mailbox_binding(config)
            deadline = time.monotonic() + PASS_SECONDS
            indexed, errors, backlog = 0, [], False
            with connection(config, deadline) as imap:
                scope, folders = _discover(registry, owner, account, revision, imap, config, deadline)
                failed = set()
                for sweep in (False, True):
                    for name, folder in folders:
                        if name in failed:
                            continue
                        try:
                            added, issues, more = _index_folder(
                                registry, owner, account, revision, imap, scope, name, folder, deadline, sweep=sweep,
                            )
                            indexed += added
                            backlog |= more
                            errors.extend(issues)
                            if issues:
                                failed.add(name)
                        except (OSError, IMAPClientAbortError, ProtocolError):
                            # Do not reuse a session after a transport or parse failure.
                            raise
                        except (IMAPClientError, ValueError, RecursionError):
                            failed.add(name)
                            errors.append("index_folder_read_failed")
                        except PreviewError as exc:
                            if exc.code in ("deadline_exceeded", "configuration_changed"):
                                raise
                            failed.add(name)
                            errors.append(exc.code)
            with registry._connect(read_only=True) as db:
                backlog |= db.execute(
                    "SELECT 1 FROM index_folders WHERE scope=? AND listed=1 AND attempted=0 LIMIT 1", (scope,),
                ).fetchone() is not None
                gaps, = db.execute(
                    """SELECT COUNT(*) FROM index_gaps g JOIN index_folders f
                       ON f.scope=g.scope AND f.name=g.folder AND f.validity=g.validity
                       WHERE g.scope=? AND f.listed=1""", (scope,),
                ).fetchone()
                unreadable, = db.execute(
                    """SELECT COUNT(*) FROM index_unreadable g JOIN index_folders f
                       ON f.scope=g.scope AND f.name=g.folder AND f.validity=g.validity
                       WHERE g.scope=? AND f.listed=1""", (scope,),
                ).fetchone()
            if unreadable:
                errors.append("index_message_unreadable")
            if not errors and not gaps:
                with registry._connect() as db:
                    db.execute("BEGIN IMMEDIATE")
                    if scoped_id(db, registry, owner, account, revision=revision)[0] != scope:
                        raise PreviewError("configuration_changed")
                    db.execute("UPDATE index_scopes SET proof_complete=proof_pass WHERE id=?", (scope,))
            embeddings, embedding_issues = _process_embeddings(
                registry, owner, account, scope, binding, revision, select_profile, ensure_embeddings,
            )
            backlog |= bool(embeddings["pending"] and (embeddings.get("created") or embeddings.get("reused")))
            errors.extend(embedding_issues)
            return {"status": "partial" if errors or gaps else "complete", "indexed": indexed,
                    "issues": sorted(set(errors)), "oversized_pending": gaps, "unreadable_pending": unreadable,
                    "embeddings": embeddings, "backlog": backlog}
    except (ConfigurationError, PreviewError) as exc:
        return {"status": exc.code}
    except (OSError, IMAPClientError, sqlite3.Error, ValueError):
        return {"status": "index_pass_failed"}
