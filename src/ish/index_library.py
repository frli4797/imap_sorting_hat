"""Registry storage for indexed mail, independent of imported snapshot evidence."""

from dataclasses import astuple, dataclass
import hashlib
import json
from time import monotonic

from imapclient.exceptions import IMAPClientError

from .account_configuration import AccountConfigurationService
from .account_mailbox import account_connection, discover_folders, mailbox_binding, time_remaining, uid_field
from .folders import configured_folder_from_entry, mailbox_name_key
from .message import Message
from .move_store import PREVIEW_SECONDS
from .preview_runner import DEADLINE_SECONDS, PreviewError

_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS index_scopes (
        id INTEGER PRIMARY KEY, owner TEXT NOT NULL REFERENCES owners(id),
        account TEXT NOT NULL REFERENCES accounts(id), binding TEXT NOT NULL,
        UNIQUE (owner, account, binding)
    )""",
    """CREATE TABLE IF NOT EXISTS index_folders (
        scope INTEGER NOT NULL REFERENCES index_scopes(id), name TEXT NOT NULL,
        revision TEXT NOT NULL, eligible INTEGER NOT NULL, listed INTEGER NOT NULL,
        attempted REAL NOT NULL DEFAULT 0, verified INTEGER NOT NULL DEFAULT 0,
        disappeared INTEGER NOT NULL DEFAULT 0, validity INTEGER,
        newest INTEGER NOT NULL DEFAULT 0, history INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (scope, name)
    )""",
    """CREATE TABLE IF NOT EXISTS index_content (
        scope INTEGER NOT NULL REFERENCES index_scopes(id), hash TEXT NOT NULL,
        payload TEXT NOT NULL, PRIMARY KEY (scope, hash)
    )""",
    """CREATE TABLE IF NOT EXISTS index_observations (
        id INTEGER PRIMARY KEY, scope INTEGER NOT NULL, folder TEXT NOT NULL,
        validity INTEGER NOT NULL, uid INTEGER NOT NULL, hash TEXT NOT NULL,
        first_seen REAL NOT NULL, absent INTEGER NOT NULL DEFAULT 0,
        FOREIGN KEY (scope, hash) REFERENCES index_content(scope, hash),
        FOREIGN KEY (scope, folder) REFERENCES index_folders(scope, name),
        UNIQUE (scope, folder, validity, uid)
    )""",
    "CREATE INDEX IF NOT EXISTS index_observations_content ON index_observations(scope, hash)",
    """CREATE TABLE IF NOT EXISTS index_corrections (
        scope INTEGER NOT NULL REFERENCES index_scopes(id),
        previous INTEGER NOT NULL REFERENCES index_observations(id),
        replacement INTEGER NOT NULL REFERENCES index_observations(id),
        confirmed REAL NOT NULL, PRIMARY KEY (scope, previous), UNIQUE (scope, replacement)
    )""",
    """CREATE TABLE IF NOT EXISTS index_label_baselines (
        scope INTEGER PRIMARY KEY REFERENCES index_scopes(id),
        last_observation INTEGER NOT NULL, destinations TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS index_observation_labels (
        observation INTEGER PRIMARY KEY REFERENCES index_observations(id),
        folder TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS index_gaps (
        scope INTEGER NOT NULL, folder TEXT NOT NULL, validity INTEGER NOT NULL, uid INTEGER NOT NULL,
        PRIMARY KEY (scope, folder, validity, uid),
        FOREIGN KEY (scope, folder) REFERENCES index_folders(scope, name)
    )""",
    """CREATE TABLE IF NOT EXISTS index_unreadable (
        scope INTEGER NOT NULL, folder TEXT NOT NULL, validity INTEGER NOT NULL, uid INTEGER NOT NULL,
        attempts INTEGER NOT NULL, PRIMARY KEY (scope, folder, validity, uid),
        FOREIGN KEY (scope, folder) REFERENCES index_folders(scope, name)
    ) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS index_coverage (
        scope INTEGER NOT NULL, folder TEXT NOT NULL, validity INTEGER NOT NULL,
        high_water INTEGER NOT NULL, completed_high INTEGER, completed_at REAL,
        PRIMARY KEY (scope, folder), FOREIGN KEY (scope, folder) REFERENCES index_folders(scope, name)
    )""",
    """CREATE TABLE IF NOT EXISTS index_embedding_priority (
        scope INTEGER NOT NULL, hash TEXT NOT NULL, priority INTEGER NOT NULL,
        PRIMARY KEY (scope, hash),
        FOREIGN KEY (scope, hash) REFERENCES index_content(scope, hash)
    ) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS index_embeddings (
        scope INTEGER NOT NULL, hash TEXT NOT NULL, profile TEXT NOT NULL, generation INTEGER NOT NULL,
        attempted REAL NOT NULL DEFAULT 0, completed INTEGER NOT NULL DEFAULT 0,
        FOREIGN KEY (scope, hash) REFERENCES index_content(scope, hash),
        PRIMARY KEY (scope, hash, profile, generation)
    )""",
    """CREATE INDEX IF NOT EXISTS index_embeddings_by_status
       ON index_embeddings(scope, profile, generation, completed, attempted, hash)""",
    """CREATE TABLE IF NOT EXISTS index_evidence_scans (
        scope INTEGER PRIMARY KEY REFERENCES index_scopes(id),
        attempt INTEGER NOT NULL, verified INTEGER, chain INTEGER, revision TEXT,
        coverage TEXT
    )""",
    """CREATE TABLE IF NOT EXISTS index_departure_evidence (
        observation INTEGER PRIMARY KEY REFERENCES index_observations(id),
        chain INTEGER NOT NULL, last_present REAL NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS index_arrival_evidence (
        scope INTEGER NOT NULL REFERENCES index_scopes(id),
        replacement INTEGER PRIMARY KEY REFERENCES index_observations(id),
        detected INTEGER NOT NULL, chain INTEGER NOT NULL, first_seen REAL NOT NULL
    )""",
    """CREATE INDEX IF NOT EXISTS index_arrival_evidence_by_scope
       ON index_arrival_evidence(scope, chain, first_seen)""",
)


def encode_index_content(message):
    """Serialize decoded fields consistently for the index and its collision key."""
    return json.dumps(astuple(message)[1:], ensure_ascii=False)


def decoded_content_key(payload):
    """Identify distinct decoded fields when a legacy content key collides."""
    return "decoded-v1:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def matches_index_content_key(key, message):
    """Check the stored legacy key or decoded collision key against its content."""
    if not isinstance(key, str):
        return False
    try:
        if key.startswith("decoded-v1:"):
            return key == decoded_content_key(encode_index_content(message))
        return key == message.hash()
    except UnicodeEncodeError:
        return False


def initialize_library(db):
    """Add index tables only when the explicit indexing command is used."""
    for statement in _SCHEMA:
        db.execute(statement)


def store_content(db, scope, message):
    """Keep immutable decoded content without creating a mailbox observation."""
    key = message.hash()
    payload = encode_index_content(message)
    existing = db.execute("SELECT payload FROM index_content WHERE scope=? AND hash=?", (scope, key)).fetchone()
    if existing is not None and json.loads(existing[0]) != json.loads(payload):
        key = decoded_content_key(payload)
    db.execute("INSERT OR IGNORE INTO index_content VALUES (?, ?, ?)", (scope, key, payload))
    if json.loads(db.execute("SELECT payload FROM index_content WHERE scope=? AND hash=?",
                             (scope, key)).fetchone()[0]) != json.loads(payload):
        raise PreviewError("index_content_conflict")
    return key


def store_observation(db, scope, folder, validity, uid, message, now):
    """Record a verified scoped copy and its initial filing label in the caller's transaction."""
    folder = mailbox_name_key(folder)
    key = store_content(db, scope, message)
    inserted = db.execute(
        """INSERT OR IGNORE INTO index_observations (scope, folder, validity, uid, hash, first_seen)
           VALUES (?, ?, ?, ?, ?, ?)""", (scope, folder, validity, uid, key, now),
    )
    if inserted.rowcount:
        db.execute(
            """INSERT INTO index_observation_labels
               SELECT ?, name FROM index_folders WHERE scope=? AND name=? AND eligible=1""",
            (inserted.lastrowid, scope, folder),
        )
    elif db.execute(
        "SELECT hash FROM index_observations WHERE scope=? AND folder=? AND validity=? AND uid=?",
        (scope, folder, validity, uid),
    ).fetchone() != (key,):
        raise PreviewError("index_content_conflict")
    return key


def preserve_observation_labels(db, scope):
    """Preserve pre-upgrade filing labels without rewriting retained observations."""
    db.execute(
        """INSERT OR IGNORE INTO index_label_baselines
           SELECT ?, COALESCE((SELECT MAX(id) FROM index_observations), 0),
                  json_group_array(name)
           FROM index_folders WHERE scope=? AND eligible=1
           HAVING NOT EXISTS (SELECT 1 FROM index_label_baselines WHERE scope=?)""",
        (scope, scope, scope),
    )


def scoped_id(db, registry, owner, account, *, revision=None, create=False):
    """Authorize the owner and resolve the current mailbox scope inside the transaction."""
    snapshot = AccountConfigurationService(registry).resolve(owner, account, db, require_imported=True)
    if revision is not None and snapshot.revision != revision:
        raise PreviewError("configuration_changed")
    binding = mailbox_binding(snapshot.values)
    identity = (owner, account, binding)
    if create:
        db.execute("INSERT OR IGNORE INTO index_scopes (owner, account, binding) VALUES (?, ?, ?)", identity)
    if not create and not db.execute("SELECT 1 FROM sqlite_schema WHERE name='index_scopes'").fetchone():
        return None, snapshot
    scope = db.execute("SELECT id FROM index_scopes WHERE owner=? AND account=? AND binding=?", identity).fetchone()
    return (scope[0] if scope else None), snapshot


def destination_policy(values):
    """Identify the settings that can change the eligible destinations in a LIST."""
    policy = []
    for field in ("destination_folders", "ignore_folders"):
        selections = map(configured_folder_from_entry, values[field])
        policy.append(sorted({(mailbox_name_key(item.name), item.include_subfolders) for item in selections}))
    return "destinations-v1:" + hashlib.sha256(json.dumps(policy).encode()).hexdigest()


def discovery_keys(snapshot):
    """Accept an independent policy stamp or a provably current pre-upgrade discovery."""
    return destination_policy(snapshot.values), snapshot.revision


def preserve_legacy_discovery(db, registry, owner, account, snapshot, *, scope=None):
    """Retag a known current discovery before its full revision becomes obsolete."""
    if scope is None:
        scope, _ = scoped_id(db, registry, owner, account, revision=snapshot.revision)
    if scope is not None:
        db.execute(
            "UPDATE index_folders SET revision=? WHERE scope=? AND revision=?",
            (destination_policy(snapshot.values), scope, snapshot.revision),
        )


@dataclass(frozen=True)
class IndexedExample:
    """An observed copy with current label eligibility and provenance."""

    observation_id: int
    folder: str
    uidvalidity: int
    uid: int
    message: Message
    absent_checks: int
    state: str
    label: str | None
    library_label: str | None


_MOVE_ITEMS = """FROM sorting_previews AS v
    JOIN sorting_operations AS o ON o.preview_id=v.id AND o.account_id=v.account_id
    JOIN sorting_items AS i ON i.operation_id=o.id
    JOIN sorting_proposals AS p ON p.id=i.proposal_id AND p.preview_id=v.id
    WHERE v.owner_id=? AND v.account_id=? AND (
        o.binding=? OR o.binding IN (
            SELECT historical_binding FROM sorting_binding_aliases WHERE canonical_binding=?
        )
    )"""


def observed_move_receipts(db, owner, account, binding):
    """Return scoped links backed by native MOVE acknowledgments."""
    for source, validity, uid, destination, target_validity, target_uid in db.execute(
        f"""SELECT p.source_folder, p.uidvalidity, p.uid,
                   p.destination, p.destination_uidvalidity, i.destination_uid {_MOVE_ITEMS}
            AND i.destination_uid IS NOT NULL AND i.status IN ('acknowledged', 'applied', 'flags_unverified')""",
        (owner, account, binding, binding),
    ):
        yield (mailbox_name_key(source), validity, uid), (mailbox_name_key(destination), target_validity, target_uid)


def _move_receipts(db, owner, account, binding):
    """Return canonical destination copy IDs acknowledged by ISH."""
    return {destination for _, destination in observed_move_receipts(db, owner, account, binding)}


def unresolved_move_destinations(db, scope, owner, account, binding):
    """Return possible ISH placements and what is known about their source."""
    return tuple(
        (mailbox_name_key(destination), validity, key, created)
        for destination, validity, key, created in db.execute(
            f"""SELECT p.destination, p.destination_uidvalidity, (
                    SELECT src.hash FROM index_observations src WHERE src.scope=?
                    AND src.folder=CASE WHEN lower(p.source_folder)='inbox' THEN 'INBOX' ELSE p.source_folder END
                    AND src.validity=p.uidvalidity AND src.uid=p.uid
                ), v.expires_at - ? {_MOVE_ITEMS}
                AND i.destination_uid IS NULL AND (i.status IN ('sending', 'outcome_unknown')
                    OR (i.status='pending' AND o.status='running'))""",
            (scope, PREVIEW_SECONDS, owner, account, binding, binding),
        )
    )


def possible_ish_destination(moves, folder, validity, key, first_seen):
    """Withhold new copies that an unresolved scoped move could explain."""
    return any(target == folder and generation == validity and first_seen >= created
               and (source_key is None or source_key == key)
               for target, generation, source_key, created in moves)


def moved_messages(db, scope, name, validity, first, last):
    """Reuse exact source inputs for destinations identified by native MOVE receipts."""
    rows = db.execute(
        """SELECT i.destination_uid, c.payload
           FROM index_scopes s
           JOIN sorting_previews v ON v.owner_id=s.owner AND v.account_id=s.account
           JOIN sorting_operations op ON op.preview_id=v.id AND op.account_id=s.account
           JOIN sorting_items i ON i.operation_id=op.id
           JOIN sorting_proposals p ON p.preview_id=v.id AND p.id=i.proposal_id
           JOIN index_observations o ON o.scope=s.id AND o.folder=(CASE WHEN lower(p.source_folder)='inbox' THEN 'INBOX' ELSE p.source_folder END)
             AND o.validity=p.uidvalidity AND o.uid=p.uid
           JOIN index_content c ON c.scope=o.scope AND c.hash=o.hash
           WHERE s.id=? AND (op.binding=s.binding OR EXISTS (
               SELECT 1 FROM sorting_binding_aliases a
               WHERE a.historical_binding=op.binding AND a.canonical_binding=s.binding))
           AND (CASE WHEN lower(p.destination)='inbox' THEN 'INBOX' ELSE p.destination END)=?
           AND p.destination_uidvalidity=? AND i.destination_uid BETWEEN ? AND ?
           AND i.status IN ('acknowledged', 'applied', 'flags_unverified')
           GROUP BY i.destination_uid HAVING COUNT(DISTINCT c.payload)=1""",
        (scope, name, validity, first, last),
    )
    return {uid: Message(uid, *json.loads(payload)) for uid, payload in rows}


def examples_in_scope(db, scope, snapshot, owner, account, *, include_library_labels=False):
    """Read live-copy labels and retain old observations without changing import rows."""
    binding = mailbox_binding(snapshot.values)
    receipts = _move_receipts(db, owner, account, binding)
    unresolved = unresolved_move_destinations(db, scope, owner, account, binding) if include_library_labels else ()
    labels_available = include_library_labels and db.execute(
        "SELECT 1 FROM sqlite_schema WHERE name='index_observation_labels'",
    ).fetchone()
    baseline = db.execute(
        "SELECT last_observation, destinations FROM index_label_baselines WHERE scope=?", (scope,),
    ).fetchone() if labels_available else None
    cutoff, folders = (baseline[0], set(json.loads(baseline[1]))) if baseline else (0, set())
    stored_label = "l.folder" if labels_available else "NULL"
    labels_join = "LEFT JOIN index_observation_labels l ON l.observation=o.id" if labels_available else ""
    policy_clause = "" if include_library_labels else "AND f.revision IN (?, ?)"
    params = (scope,) if include_library_labels else (scope, *discovery_keys(snapshot))
    for (observation, folder, validity, uid, payload, absent, eligible, retired, corrected,
         ambiguous, key, first_seen, owned) in db.execute(
        f"""SELECT o.id, o.folder, o.validity, o.uid, c.payload, o.absent, f.eligible,
                  outgoing.previous IS NOT NULL, incoming.replacement IS NOT NULL,
                  EXISTS (SELECT 1 FROM index_observations peer
                          WHERE peer.scope=o.scope AND peer.hash=o.hash AND peer.id<>o.id
                          AND NOT EXISTS (SELECT 1 FROM index_corrections retired
                                          WHERE retired.scope=peer.scope AND retired.previous=peer.id)),
                  o.hash, o.first_seen, {stored_label}
           FROM index_observations o JOIN index_content c ON c.scope=o.scope AND c.hash=o.hash
           JOIN index_folders f ON f.scope=o.scope AND f.name=o.folder
           LEFT JOIN index_corrections outgoing ON outgoing.scope=o.scope AND outgoing.previous=o.id
           LEFT JOIN index_corrections incoming ON incoming.scope=o.scope AND incoming.replacement=o.id
           {labels_join}
           WHERE o.scope=? {policy_clause} ORDER BY o.id""", params,
    ):
        if retired:
            state = "retired"
        elif corrected:
            state = "manual_correction"
        elif (folder, validity, uid) in receipts:
            state = "ish_move"
        elif ambiguous and eligible:
            state = "ambiguous"
        else:
            state = "observed"
        label = folder if eligible and state in ("observed", "manual_correction") else None
        library_label = None
        if include_library_labels and state == "manual_correction":
            library_label = folder
        elif include_library_labels and state not in ("retired", "ish_move") and not possible_ish_destination(
            unresolved, folder, validity, key, first_seen,
        ):
            legacy = folder in folders if baseline else eligible
            library_label = owned or (folder if legacy and (not baseline or observation <= cutoff) else None)
        yield IndexedExample(
            observation, folder, validity, uid, Message(uid, *json.loads(payload)), absent, state, label, library_label,
        )


def indexed_examples(registry, owner, account, *, include_library_labels=False):
    """Yield the indexed half of the training library for the current mailbox."""
    with registry._connect(read_only=True) as db:
        db.execute("BEGIN")
        scope, snapshot = scoped_id(db, registry, owner, account)
        if scope is not None:
            yield from examples_in_scope(
                db, scope, snapshot, owner, account, include_library_labels=include_library_labels,
            )


def _correction_evidence(db, scope, snapshot, owner, account, previous, replacement):
    """Resolve the same two indexed copies and enforce persisted correction rules."""
    if scope is None:
        raise PreviewError("correction_evidence_unavailable")
    saved = db.execute(
        "SELECT replacement FROM index_corrections WHERE scope=? AND previous=?", (scope, previous),
    ).fetchone()
    if saved == (replacement,):
        return None
    rows = {}
    for row in db.execute(
        """SELECT o.id, o.hash, o.folder, o.validity, o.uid, o.first_seen, o.absent, f.eligible
           FROM index_observations o JOIN index_folders f ON f.scope=o.scope AND f.name=o.folder
           AND f.validity=o.validity AND f.listed=1 AND f.verified=1 AND f.revision IN (?, ?)
           WHERE o.scope=? AND o.id IN (?, ?)""", (*discovery_keys(snapshot), scope, previous, replacement),
    ):
        rows[row[0]] = row[1:]
    old, new = rows.get(previous), rows.get(replacement)
    if (saved or not old or not new or old[0] != new[0] or old[1] == new[1]
            or old[4] >= new[4] or old[5] < 2 or new[5] or not new[6]):
        raise PreviewError("correction_evidence_unavailable")
    binding = mailbox_binding(snapshot.values)
    if new[1:4] in _move_receipts(db, owner, account, binding):
        raise PreviewError("correction_is_ish_move")
    if db.execute(
        "SELECT 1 FROM index_corrections WHERE scope=? AND (replacement=? OR previous=?)",
        (scope, replacement, replacement),
    ).fetchone():
        raise PreviewError("correction_conflict")
    return old[1:4], new[1:4]


def _check_correction_generation(imap, folder, validity, deadline):
    """Check that a read-only selection still has the recorded UIDVALIDITY."""
    time_remaining(deadline)
    selected = imap.select_folder(folder, readonly=True)
    if (b"UIDNOTSTICKY" in selected
            or uid_field(selected, b"UIDVALIDITY", "correction_evidence_unavailable") != validity):
        raise PreviewError("correction_evidence_unavailable")


def _verify_correction_mailbox(imap, config, evidence, deadline):
    """Confirm exact UID absence and presence without reading bodies or changing flags."""
    folders = discover_folders(imap, config, deadline)
    sources = {mailbox_name_key(name): name for name in folders.scan_folders + folders.training_folders}
    destinations = {mailbox_name_key(name): name for name in folders.training_folders}
    for (name, validity, uid), available, present in zip(evidence, (sources, destinations), (False, True), strict=True):
        if name not in available:
            raise PreviewError("correction_evidence_unavailable")
        folder = available[name]
        _check_correction_generation(imap, folder, validity, deadline)
        time_remaining(deadline)
        found = imap.search(["UID", f"{uid}:{uid}"])
        if found != ([uid] if present else []):
            raise PreviewError("correction_evidence_unavailable")
        _check_correction_generation(imap, folder, validity, deadline)


def confirm_correction(registry, owner, account, previous, replacement, now, *, connection=account_connection):
    """Record an operator-attested copy transition after a fresh read-only IMAP check."""
    service = AccountConfigurationService(registry)
    service.authorize(owner, account)
    with service.operation_lock("index-pass", account):
        with registry._connect(read_only=True) as db:
            db.execute("BEGIN")
            scope, snapshot = scoped_id(db, registry, owner, account)
            evidence = _correction_evidence(db, scope, snapshot, owner, account, previous, replacement)
        if evidence is None:
            return

        config, revision = service.network_config(
            owner, account, expected_revision=snapshot.revision, require_imported=True,
        )
        deadline = monotonic() + DEADLINE_SECONDS
        try:
            with connection(config, deadline) as imap:
                _verify_correction_mailbox(imap, config, evidence, deadline)
        except (OSError, IMAPClientError, ValueError):
            raise PreviewError("correction_evidence_unavailable") from None
        with registry._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            time_remaining(deadline)
            current_scope, current = scoped_id(db, registry, owner, account, revision=revision)
            latest = _correction_evidence(db, current_scope, current, owner, account, previous, replacement)
            if current_scope != scope or latest != evidence:
                raise PreviewError("correction_evidence_unavailable")
            initialize_library(db)
            db.execute("INSERT INTO index_corrections VALUES (?, ?, ?, ?)", (scope, previous, replacement, now))
            key, = db.execute("SELECT hash FROM index_observations WHERE scope=? AND id=?",
                              (scope, replacement)).fetchone()
            prioritize_embedding(db, scope, key, 1)


def prioritize_embedding(db, scope, key, priority):
    """Promote work and recheck stored exact-input availability for a new arrival."""
    if priority == 0:
        db.execute(
            "UPDATE index_embeddings SET completed=0 WHERE scope=? AND hash=? AND completed=1",
            (scope, key),
        )
    db.execute("""INSERT INTO index_embedding_priority VALUES (?, ?, ?)
                  ON CONFLICT(scope, hash) DO UPDATE SET priority=MIN(priority, excluded.priority)""",
               (scope, key, priority))


def cached_messages(db, scope, folder, validity, newest, uids):
    """Resolve immutable UID observations only in the verified mailbox generation."""
    if scope is None or not uids:
        return {}
    placeholders = ",".join("?" for _ in uids)
    rows = db.execute(
        f"""SELECT o.uid, c.payload FROM index_observations o
            JOIN index_folders f ON f.scope=o.scope AND f.name=o.folder
            JOIN index_content c ON c.scope=o.scope AND c.hash=o.hash
            WHERE o.scope=? AND o.folder=? AND o.validity=? AND o.uid IN ({placeholders})
            AND f.validity=o.validity AND f.disappeared=0 AND f.newest<=?""",
        (scope, mailbox_name_key(folder), validity, *uids, newest),
    )
    return {uid: Message(uid, *json.loads(payload)) for uid, payload in rows}
