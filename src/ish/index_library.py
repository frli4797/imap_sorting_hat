"""Registry storage for indexed mail, independent of imported snapshot evidence."""

from dataclasses import astuple, dataclass
import hashlib
import json
from time import monotonic

from imapclient.exceptions import IMAPClientError

from .account_configuration import AccountConfigurationService
from .account_mailbox import account_connection, discover_folders, mailbox_binding, time_remaining, uid_field
from .embedding_upgrade import EMBEDDING_QUEUE_ORDER, EMBEDDING_QUEUE_TABLE
from .folders import ImapFolder, configured_folder_from_entry, mailbox_name_key
from .message import Message
from .move_store import DISPATCH_MAILBOX_BINDINGS, PREVIEW_SECONDS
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
    EMBEDDING_QUEUE_TABLE, EMBEDDING_QUEUE_ORDER,
)


# Index tables are optional on existing registries. Upgrade them on the index path.
_OBSERVATION_COLUMNS = {
    "index_corrections": ("origin TEXT NOT NULL DEFAULT 'explicit'",),
    "index_scopes": (
        "proof_pass INTEGER NOT NULL DEFAULT 0",
        "proof_complete INTEGER NOT NULL DEFAULT 0",
        "proof_epoch INTEGER NOT NULL DEFAULT 0",
        "proof_revision TEXT",
    ),
    "index_folders": (
        "hierarchy_delimiter TEXT",
        "positive_window TEXT",
        "arrival_baseline REAL",
        "arrival_frontier REAL",
    ),
    "index_observations": (
        "filing_eligible INTEGER",
        "retirement_source INTEGER REFERENCES index_observations(id)",
        "retirement_proof TEXT",
    ),
}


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
    except (TypeError, UnicodeEncodeError):
        return False


def decode_stored_message(key, payload, uid=None):
    """Return a decoded message only when its scoped content key still agrees."""
    try:
        fields = json.loads(payload)
    except (TypeError, ValueError, RecursionError):
        return None
    if not isinstance(fields, list) or len(fields) != 4 or any(
        value is not None and not isinstance(value, str) for value in fields
    ):
        return None
    message = Message(uid, *fields)
    return message if matches_index_content_key(key, message) else None


def initialize_library(db):
    """Add index tables only when the explicit indexing command is used."""
    for statement in _SCHEMA:
        db.execute(statement)
    for table, definitions in _OBSERVATION_COLUMNS.items():
        existing = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
        for definition in definitions:
            if definition.split()[0] not in existing:
                db.execute(f"ALTER TABLE {table} ADD COLUMN {definition}")
    db.execute(
        """CREATE INDEX IF NOT EXISTS index_pending_retirements
           ON index_observations(scope, json_extract(retirement_proof, '$.epoch'), retirement_source)
           WHERE retirement_source IS NOT NULL""",
    )


def _content_slot(db, scope, message):
    """Resolve the collision-safe content slot without writing."""
    key = message.hash()
    payload = encode_index_content(message)
    if scope is None:
        return key, payload, False
    existing = db.execute("SELECT payload FROM index_content WHERE scope=? AND hash=?", (scope, key)).fetchone()
    if existing is not None and decode_stored_message(key, existing[0], message.uid) != message:
        key = decoded_content_key(payload)
        existing = db.execute("SELECT payload FROM index_content WHERE scope=? AND hash=?", (scope, key)).fetchone()
        if existing is not None and decode_stored_message(key, existing[0], message.uid) != message:
            raise PreviewError("index_content_conflict")
    return key, payload, existing is not None


def store_content(db, scope, message):
    """Keep immutable decoded content and return its collision-safe key."""
    key, payload, exists = _content_slot(db, scope, message)
    if not exists:
        db.execute("INSERT INTO index_content VALUES (?, ?, ?)", (scope, key, payload))
    return key


def store_observation(db, scope, folder, validity, uid, message, now):
    """Record a verified scoped copy and its initial filing label in the caller's transaction."""
    folder = mailbox_name_key(folder)
    key = store_content(db, scope, message)
    inserted = db.execute(
        """INSERT OR IGNORE INTO index_observations (scope, folder, validity, uid, hash, first_seen, filing_eligible)
           SELECT scope, name, ?, ?, ?, ?, eligible FROM index_folders WHERE scope=? AND name=?""",
        (validity, uid, key, now, scope, folder),
    )
    if not inserted.rowcount and db.execute(
        "SELECT hash FROM index_observations WHERE scope=? AND folder=? AND validity=? AND uid=?",
        (scope, folder, validity, uid),
    ).fetchone() != (key,):
        raise PreviewError("index_content_conflict")
    return key, inserted.lastrowid if inserted.rowcount else None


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


def _folder_selections(values, field):
    """Compare configured roots without guessing the server's hierarchy delimiter."""
    selections = map(configured_folder_from_entry, values[field])
    return {(mailbox_name_key(item.name), item.include_subfolders) for item in selections}


def destination_policy(values):
    """Identify the settings that can change the eligible destinations in a LIST."""
    policy = [sorted(_folder_selections(values, field)) for field in ("destination_folders", "ignore_folders")]
    return "destinations-v1:" + hashlib.sha256(json.dumps(policy).encode()).hexdigest()


def discovery_keys(snapshot):
    """Accept an independent policy stamp or a provably current pre-upgrade discovery."""
    return destination_policy(snapshot.values), snapshot.revision


_PROVEN_DESTINATIONS = """scope=? AND revision IN (?, ?)
    AND eligible=1 AND listed=1 AND disappeared=0 AND validity BETWEEN 1 AND 4294967295"""


def _additive_destinations(db, evidence, previous, current):
    """Prove that new selectors preserve exact leaves and existing recursive permissions."""
    if _folder_selections(previous, "ignore_folders") != _folder_selections(current, "ignore_folders"):
        return False
    old_roots = _folder_selections(previous, "destination_folders")
    new_roots = _folder_selections(current, "destination_folders")
    recursive = {name for name, descendants in new_roots if descendants}
    exact = {name for name, _ in new_roots}
    if old_roots <= new_roots | {(name, False) for name in recursive}:
        return True
    if not db.execute("SELECT 1 FROM pragma_table_info('index_folders') WHERE name='hierarchy_delimiter'").fetchone():
        return False

    leaves = [ImapFolder(name, delimiter, ()) for name, delimiter in db.execute(
        f"SELECT name, hierarchy_delimiter FROM index_folders WHERE {_PROVEN_DESTINATIONS}", evidence,
    )]
    if not leaves or any(leaf.name not in exact and not any(leaf.is_descendant_of(root) for root in recursive)
                         for leaf in leaves):
        return False

    # A branch still needs recursive permission even if all its current leaves are selected exactly.
    for branch in {name for name, descendants in old_roots if descendants} - recursive:
        delimiters = {leaf.delimiter for leaf in leaves if leaf.delimiter
                      and (leaf.name == branch or leaf.is_descendant_of(branch))}
        if not delimiters or not any(
            all(ImapFolder(branch, delimiter, ()).is_descendant_of(root) for delimiter in delimiters)
            for root in recursive
        ):
            return False
    return True


def preserve_legacy_discovery(db, registry, owner, account, snapshot, *, scope=None, next_values=None):
    """Carry forward verified destinations when an edit preserves their permissions."""
    old_policy, old_revision = discovery_keys(snapshot)
    new_policy = old_policy if next_values is None else destination_policy(next_values)
    if next_values is not None and mailbox_binding(next_values) != mailbox_binding(snapshot.values):
        return
    if scope is None:
        scope, _ = scoped_id(db, registry, owner, account, revision=old_revision)
    if scope is None:
        return
    if new_policy == old_policy:
        db.execute(
            "UPDATE index_folders SET revision=? WHERE scope=? AND revision=?",
            (old_policy, scope, old_revision),
        )
    else:
        evidence = (scope, old_policy, old_revision)
        if _additive_destinations(db, evidence, snapshot.values, next_values):
            db.execute(f"UPDATE index_folders SET revision=? WHERE {_PROVEN_DESTINATIONS}", (new_policy, *evidence))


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


def _verified_index_difference(source_key, source_payload, target_key, target_payload):
    """Rule out a content match only when both stored records verify."""
    first = decode_stored_message(source_key, source_payload)
    second = decode_stored_message(target_key, target_payload)
    return first is not None and second is not None and first != second


def move_label_guards(db, scope, account, binding, *, candidates=None):
    """Return local MOVE guards for the library or just the retirement candidates."""
    resolved_sources, resolved_targets, unresolved = set(), set(), set()
    guards = {"moved_source": resolved_sources, "moved_target": resolved_targets, "unresolved": unresolved}
    selected = "AND {copy}.id IN (SELECT value FROM json_each(:candidates))" if candidates is not None else ""
    # An unresolved target has no destination UID to match, even after a reset.
    # The callback returns a Boolean. The query projects local observation IDs.
    db.create_function("ish_verified_content_differs", 4, _verified_index_difference, deterministic=True)
    for observation, guard in db.execute(
        f"""WITH bindings AS ({DISPATCH_MAILBOX_BINDINGS}), moves AS (
                SELECT CASE WHEN lower(p.source_folder)='inbox' THEN 'INBOX' ELSE p.source_folder END AS source,
                       p.uidvalidity AS source_validity, p.uid AS source_uid,
                       CASE WHEN lower(p.destination)='inbox' THEN 'INBOX' ELSE p.destination END AS target,
                       p.destination_uidvalidity AS target_validity, i.destination_uid AS target_uid,
                       v.owner_id AS dispatch_owner, op.account_id AS dispatch_account,
                       d.binding IN (SELECT * FROM bindings) AS bound_dispatch,
                       v.expires_at-:preview_seconds AS proposed
                FROM sorting_items i JOIN sorting_operations op ON op.id=i.operation_id
                JOIN sorting_previews v ON v.id=op.preview_id AND v.account_id=op.account_id
                JOIN sorting_proposals p ON p.preview_id=v.id AND p.id=i.proposal_id
                LEFT JOIN sorting_dispatches d ON d.operation_id=op.id
                  AND d.source_key=CASE WHEN lower(p.source_folder)='inbox' THEN 'INBOX' ELSE p.source_folder END
                  AND d.uidvalidity=p.uidvalidity AND d.uid=p.uid
                WHERE (op.binding IN (SELECT * FROM bindings) AND (
                           (i.status='pending' AND op.status='running')
                           OR (i.destination_uid IS NOT NULL AND i.status IN ('acknowledged', 'applied', 'flags_unverified'))
                       ))
                   OR ((d.binding IN (SELECT * FROM bindings) OR
                          (d.binding IS NOT NULL AND op.account_id=:account AND v.configuration_revision IS NULL
                           AND NOT EXISTS (SELECT 1 FROM sorting_binding_aliases a WHERE a.historical_binding=d.binding)))
                       AND i.status IN ('sending', 'outcome_unknown', 'acknowledged', 'applied', 'flags_unverified'))
            )
            SELECT src.id, CASE WHEN m.target_uid IS NULL THEN 'unresolved' ELSE 'moved_source' END
            FROM moves m JOIN index_observations src ON src.scope=:scope AND src.folder=m.source
              AND src.validity=m.source_validity AND src.uid=m.source_uid
              {selected.format(copy="src")}
            UNION ALL
            SELECT target.id, CASE WHEN m.target_uid IS NULL THEN 'unresolved' ELSE 'moved_target' END
            FROM moves m JOIN index_observations target ON target.scope=:scope AND target.folder=m.target
              AND (target.validity=m.target_validity OR m.target_uid IS NULL)
              {selected.format(copy="target")}
            LEFT JOIN index_observations src ON m.target_uid IS NULL AND src.scope=:scope AND src.folder=m.source
              AND src.validity=m.source_validity AND src.uid=m.source_uid
            LEFT JOIN index_content local ON local.scope=src.scope AND local.hash=src.hash
            LEFT JOIN index_content own ON m.target_uid IS NULL AND own.scope=target.scope AND own.hash=target.hash
            WHERE target.uid=m.target_uid OR (
                m.target_uid IS NULL AND target.first_seen>=m.proposed AND CASE
                    WHEN src.id IS NOT NULL THEN NOT ish_verified_content_differs(
                        src.hash, CAST(local.payload AS BLOB), target.hash, CAST(own.payload AS BLOB)
                    )
                    WHEN m.bound_dispatch THEN NOT EXISTS (
                        SELECT 1 FROM index_scopes dispatched
                        JOIN index_observations original ON original.scope=dispatched.id AND original.folder=m.source
                          AND original.validity=m.source_validity AND original.uid=m.source_uid
                        JOIN index_content sent ON sent.scope=original.scope AND sent.hash=original.hash
                        WHERE dispatched.owner=m.dispatch_owner AND dispatched.account=m.dispatch_account
                          AND dispatched.binding=:binding
                          AND ish_verified_content_differs(
                              original.hash, CAST(sent.payload AS BLOB), target.hash, CAST(own.payload AS BLOB)
                          )
                    )
                    ELSE 1 END
            )""",
        dict(scope=scope, binding=binding, account=account, preview_seconds=PREVIEW_SECONDS,
             candidates=json.dumps(candidates) if candidates is not None else None),
    ):
        guards[guard].add(observation)
    return resolved_sources, resolved_targets, unresolved


def moved_messages(db, scope, name, validity, first, last):
    """Reuse exact source inputs for destinations identified by native MOVE receipts."""
    rows = db.execute(
        """SELECT i.destination_uid, c.hash, c.payload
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
           GROUP BY i.destination_uid HAVING COUNT(DISTINCT c.hash)=1 AND COUNT(DISTINCT c.payload)=1""",
        (scope, name, validity, first, last),
    )
    return {uid: message for uid, key, payload in rows
            if (message := decode_stored_message(key, payload, uid)) is not None}


def examples_in_scope(db, scope, snapshot, account, *, on_invalid=None):
    """Project one label per intact, independently eligible indexed observation."""
    binding = mailbox_binding(snapshot.values)
    _, moved, unresolved = move_label_guards(db, scope, account, binding)
    has_label = db.execute("SELECT 1 FROM pragma_table_info('index_observations') WHERE name='filing_eligible'").fetchone()
    has_origin = db.execute("SELECT 1 FROM pragma_table_info('index_corrections') WHERE name='origin'").fetchone()
    stored_label = "COALESCE(o.filing_eligible, f.eligible)" if has_label else "f.eligible"
    explicit = "incoming.origin='explicit'" if has_origin else "incoming.replacement IS NOT NULL"
    for observation, folder, validity, uid, key, payload, absent, retired, corrected, owned in db.execute(
        f"""SELECT o.id, o.folder, o.validity, o.uid, o.hash, CAST(c.payload AS BLOB), o.absent,
                   outgoing.previous IS NOT NULL, {explicit}, {stored_label}
            FROM index_observations o LEFT JOIN index_content c USING (scope, hash)
            JOIN index_folders f ON f.scope=o.scope AND f.name=o.folder
            LEFT JOIN index_corrections outgoing ON outgoing.scope=o.scope AND outgoing.previous=o.id
            LEFT JOIN index_corrections incoming ON incoming.scope=o.scope AND incoming.replacement=o.id
            WHERE o.scope=? ORDER BY o.id""", (scope,),
    ):
        message = decode_stored_message(key, payload, uid)
        if message is None:
            if on_invalid is not None:
                on_invalid()
            continue
        if retired:
            state = "retired"
        elif observation in moved:
            state = "ish_move"
        elif observation in unresolved:
            state = "uncertain_placement"
        elif corrected:
            state = "manual_correction"
        else:
            state = "observed"
        label = folder if (corrected or owned) and state in ("observed", "manual_correction") else None
        yield IndexedExample(observation, folder, validity, uid, message, absent, state, label)


def indexed_examples(registry, owner, account):
    """Yield the indexed half of the training library for the current mailbox."""
    with registry._connect(read_only=True) as db:
        db.execute("BEGIN")
        scope, snapshot = scoped_id(db, registry, owner, account)
        if scope is not None:
            yield from examples_in_scope(db, scope, snapshot, account)


def _correction_evidence(db, scope, snapshot, account, previous, replacement):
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
    _, placed, unresolved = move_label_guards(db, scope, account, binding, candidates=[replacement])
    if replacement in placed:
        raise PreviewError("correction_is_ish_move")
    if replacement in unresolved:
        raise PreviewError("correction_placement_uncertain")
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
    registry.check_schema()
    with service.operation_lock("index-pass", account):
        with registry._connect(read_only=True) as db:
            db.execute("BEGIN")
            scope, snapshot = scoped_id(db, registry, owner, account)
            evidence = _correction_evidence(db, scope, snapshot, account, previous, replacement)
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
            latest = _correction_evidence(db, current_scope, current, account, previous, replacement)
            if current_scope != scope or latest != evidence:
                raise PreviewError("correction_evidence_unavailable")
            initialize_library(db)
            db.execute(
                """INSERT INTO index_corrections (scope, previous, replacement, confirmed, origin)
                   VALUES (?, ?, ?, ?, 'explicit')""", (scope, previous, replacement, now),
            )
            key, = db.execute("SELECT hash FROM index_observations WHERE scope=? AND id=?",
                              (scope, replacement)).fetchone()
            prioritize_embedding(db, scope, key, 1)


def prioritize_embedding(db, scope, key, priority, *, retry=False):
    """Add or promote a key at its lane's tail, preserving duplicate enqueue order."""
    db.execute(
        """INSERT INTO index_embedding_priority (scope, hash, priority, turn)
           VALUES (?, ?, ?, 1 + COALESCE((
               SELECT turn FROM index_embedding_priority WHERE scope=? AND priority=?
               ORDER BY turn DESC, hash DESC LIMIT 1
           ), 0))
           ON CONFLICT(scope, hash) DO UPDATE SET priority=excluded.priority, turn=excluded.turn
           WHERE excluded.priority < index_embedding_priority.priority OR ?""",
        (scope, key, priority, scope, priority, retry),
    )


def cached_messages(db, scope, folder, validity, newest, uids):
    """Resolve immutable UID observations only in the verified mailbox generation."""
    if scope is None or not uids:
        return {}
    placeholders = ",".join("?" for _ in uids)
    rows = db.execute(
        f"""SELECT o.uid, c.hash, c.payload FROM index_observations o
            JOIN index_folders f ON f.scope=o.scope AND f.name=o.folder
            JOIN index_content c ON c.scope=o.scope AND c.hash=o.hash
            WHERE o.scope=? AND o.folder=? AND o.validity=? AND o.uid IN ({placeholders})
            AND f.validity=o.validity AND f.disappeared=0 AND f.newest<=?""",
        (scope, mailbox_name_key(folder), validity, *uids, newest),
    )
    return {uid: decode_stored_message(key, payload, uid) for uid, key, payload in rows}
