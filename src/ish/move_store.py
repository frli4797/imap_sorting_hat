"""Owner-scoped preview metadata, idempotent operations, and durable send claims."""

import hashlib
import ipaddress
import json
import re
import sqlite3
import time
from itertools import product
from uuid import uuid4

from .account_mailbox import mailbox_binding
from .folders import mailbox_name_key
from .move_message_id import message_id_fingerprint

PREVIEW_SECONDS = 10 * 60
EXPIRED_PREVIEW_RETENTION_SECONDS = 24 * 60 * 60
APPLY_SECONDS = 30
MAX_SELECTION = 40
CONFIRMATION_VERSION = 1
APPROVE_SUGGESTIONS = "approve_suggestions"
FILE = "file"
KEY_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
DISPATCH_MAILBOX_BINDINGS = """SELECT :binding UNION ALL
    SELECT historical_binding FROM sorting_binding_aliases WHERE canonical_binding=:binding"""


class MoveRequestError(Exception):
    """Report a safe approval error without exposing mailbox or owner data."""

    def __init__(self, status, code, message):
        super().__init__(message)
        self.status = status
        self.code = code


def migrate_move_registry(db):
    """Upgrade an account registry in its existing write transaction."""
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10):
        return
    if version != 0:
        raise ValueError("This account registry uses an unsupported schema version.")
    statements = [
        """CREATE TABLE sorting_previews (
            id TEXT PRIMARY KEY NOT NULL,
            account_id TEXT NOT NULL REFERENCES accounts(id),
            owner_id TEXT NOT NULL REFERENCES owners(id),
            binding TEXT NOT NULL,
            expires_at INTEGER NOT NULL
        )""",
        """CREATE TABLE sorting_proposals (
            id TEXT PRIMARY KEY NOT NULL,
            preview_id TEXT NOT NULL REFERENCES sorting_previews(id) ON DELETE CASCADE,
            source_folder TEXT NOT NULL,
            uidvalidity INTEGER NOT NULL,
            uid INTEGER NOT NULL,
            destination TEXT NOT NULL,
            destination_uidvalidity INTEGER NOT NULL
        )""",
        """CREATE TABLE sorting_operations (
            id TEXT PRIMARY KEY NOT NULL,
            preview_id TEXT NOT NULL REFERENCES sorting_previews(id),
            account_id TEXT NOT NULL REFERENCES accounts(id),
            binding TEXT NOT NULL,
            request_key TEXT NOT NULL,
            selection TEXT NOT NULL,
            lease_until INTEGER NOT NULL,
            status TEXT NOT NULL,
            UNIQUE(account_id, request_key)
        )""",
        """CREATE TABLE sorting_items (
            operation_id TEXT NOT NULL REFERENCES sorting_operations(id),
            proposal_id TEXT NOT NULL REFERENCES sorting_proposals(id),
            position INTEGER NOT NULL,
            status TEXT NOT NULL,
            reason TEXT,
            destination_uid INTEGER,
            PRIMARY KEY(operation_id, proposal_id)
        )""",
        """CREATE TABLE sorting_dispatches (
            binding TEXT NOT NULL,
            source_key TEXT NOT NULL,
            uidvalidity INTEGER NOT NULL,
            uid INTEGER NOT NULL,
            operation_id TEXT NOT NULL REFERENCES sorting_operations(id),
            PRIMARY KEY(binding, source_key, uidvalidity, uid)
        )""",
        "CREATE INDEX sorting_proposals_by_preview ON sorting_proposals(preview_id)",
        "CREATE INDEX sorting_operations_by_preview ON sorting_operations(preview_id)",
        """CREATE UNIQUE INDEX sorting_active_account ON sorting_operations(account_id)
            WHERE status = 'running'""",
        """CREATE UNIQUE INDEX sorting_active_mailbox ON sorting_operations(binding)
            WHERE status = 'running'""",
        "PRAGMA user_version = 1",
    ]
    for statement in statements:
        db.execute(statement)


def _ipv6_spellings(address):
    """Yield the hexadecimal and dotted-tail spellings accepted for an IPv6 literal."""
    groups = ipaddress.IPv6Address(address.packed).exploded.split(":")
    tail = str(ipaddress.IPv4Address(address.packed[-4:]))
    for parts, suffix in ((groups, []), (groups[:6], [tail])):
        digits = [part.lstrip("0") or "0" for part in parts]
        widths = [tuple(part.zfill(width) for width in range(len(part), 5)) for part in digits]
        for expanded in product(*widths):
            yield ":".join((*expanded, *suffix))
        for start, part in enumerate(parts):
            if part != "0000":
                continue
            for end in range(start + 1, len(parts) + 1):
                if parts[end - 1] != "0000":
                    break
                for left in product(*widths[:start]):
                    for right in product(*widths[end:]):
                        yield ":".join(left) + "::" + ":".join((*right, *suffix))


def learn_ipv6_dispatch_aliases(db, config):
    """Recover old hashes by matching equivalent address spellings, without guessing ownership."""
    try:
        address = ipaddress.IPv6Address(config["host"])
    except ipaddress.AddressValueError:
        return
    canonical = mailbox_binding(config)
    if db.execute("SELECT 1 FROM sorting_binding_checks WHERE binding = ?", (canonical,)).fetchone():
        return
    remaining = {row[0] for row in db.execute(
        """SELECT DISTINCT d.binding FROM sorting_dispatches d
           JOIN sorting_operations o ON o.id = d.operation_id
           JOIN sorting_previews p ON p.id = o.preview_id
           WHERE p.configuration_revision IS NULL AND NOT EXISTS (
               SELECT 1 FROM sorting_binding_aliases a WHERE a.historical_binding = d.binding
           )"""
    )}
    if remaining:
        scope = "%" + address.scope_id if address.scope_id else ""
        # Suffix of the old JSON serialization after the opening quote.
        suffix = json.dumps([scope, config["username"]], ensure_ascii=False)[2:].encode()
        matches = []
        for spelling in _ipv6_spellings(address):
            historical = hashlib.sha256(b'["' + spelling.encode("ascii") + suffix).hexdigest()
            if historical in remaining:
                matches.append((historical, canonical))
                remaining.remove(historical)
                if not remaining:
                    break
        db.executemany("INSERT INTO sorting_binding_aliases VALUES (?, ?)", matches)
    # Once upgraded the v1 claim set is immutable. Cache even a negative check.
    db.execute("INSERT INTO sorting_binding_checks VALUES (?)", (canonical,))


def _missing():
    """Give unknown and foreign resources the same response."""
    return MoveRequestError(404, "not_found", "Preview or operation not found.")


class MoveStore:
    """Persist approval state in a private account registry without loading mail."""

    def __init__(self, registry):
        self.registry = registry

    def learn_mailbox_binding(self, config):
        """Check later IPv6 identities against v1 history before any send claim."""
        if ":" not in config["host"]:
            return
        with self.registry._connect() as db:
            if db.execute(
                "SELECT 1 FROM sorting_binding_checks WHERE binding = ?", (mailbox_binding(config),),
            ).fetchone():
                return
            db.execute("BEGIN IMMEDIATE")
            learn_ipv6_dispatch_aliases(db, config)

    def publish(self, owner, account, result, *, automatic=False):
        """Attach expiring proposal IDs and capture trusted indexed row evidence."""
        binding = result.pop("_mailbox_binding")
        revision = result.pop("_configuration_revision")
        generations = result.pop("_destination_generations")
        publication = result.pop("_model_publication", None)
        filing = result.pop("_filing_generations", None)
        evidence = result.pop("_source_evidence", None)
        preview_id = str(uuid4())
        now = int(time.time())
        expiry = now + PREVIEW_SECONDS
        rows = []
        sources = {}
        for position, decision in enumerate(result["decisions"]):
            destination = decision["destination"]
            proof = evidence[position] if evidence is not None and not automatic else None
            can_reference = proof is not None and (filing or destination is not None)
            if destination is None and not can_reference:
                continue
            reference = str(uuid4())
            source = (decision["source_folder"], decision["uidvalidity"], decision["uid"])
            if can_reference:
                decision["row_ref"] = reference
                sources[reference] = [*source, *proof]
            if destination is not None:
                decision["proposal_id"] = reference
                rows.append((reference, preview_id, *source, destination, generations[destination]))
        with self.registry._connect() as db:
            db.execute(
                """DELETE FROM sorting_previews WHERE expires_at <= ? AND NOT EXISTS (
                     SELECT 1 FROM sorting_operations WHERE preview_id = sorting_previews.id
                   )""",
                (now - EXPIRED_PREVIEW_RETENTION_SECONDS,),
            )
            db.execute(
                """INSERT INTO sorting_previews(id, account_id, owner_id, binding, expires_at,
                                                configuration_revision) VALUES (?, ?, ?, ?, ?, ?)""",
                (preview_id, account, owner, binding, expiry, revision),
            )
            db.executemany("INSERT INTO sorting_proposals VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
            if automatic or publication is not None or filing is not None:
                metadata = {"generations": generations, "publication": publication, "automatic": automatic}
                if filing is not None:
                    metadata.update(sources=sources, filing=filing)
                db.execute("INSERT INTO automatic_previews VALUES (?, ?)", (preview_id, json.dumps(metadata)))
        if filing is not None:
            result["filing_destinations"] = list(filing)
        return {**result, "preview_id": preview_id, "expires_at": expiry}

    @staticmethod
    def _preview(db, owner, account, preview_id, *, automatic=False):
        """Look up a currently approvable preview by both account and owner."""
        row = db.execute(
            """SELECT p.binding, p.expires_at, a.training_generations FROM sorting_previews p
               LEFT JOIN automatic_previews a ON a.preview_id = p.id
               WHERE p.id = ? AND p.account_id = ? AND p.owner_id = ? AND
                 COALESCE(json_extract(a.training_generations, '$.automatic'), a.preview_id IS NOT NULL) = ?""",
            (preview_id, account, owner, automatic),
        ).fetchone()
        if row is None:
            raise _missing()
        if row[1] <= int(time.time()):
            raise MoveRequestError(410, "preview_expired", "This preview expired. Run a new preview.")
        return row

    @staticmethod
    def _suggestions(db, preview_id, *, has_filing):
        """Return proposed suggestions, excluding items materialized for File in…."""
        exclude_filing = """AND p.id NOT IN (
            SELECT i.proposal_id FROM sorting_operations o JOIN sorting_items i ON i.operation_id=o.id
            WHERE o.preview_id=:preview AND json_extract(o.selection, '$.action')='file'
        )""" if has_filing else ""
        return db.execute(
            f"""SELECT p.id, p.source_folder, p.uidvalidity, p.uid, p.destination, p.destination_uidvalidity
                FROM sorting_proposals p WHERE p.preview_id=:preview {exclude_filing}
                ORDER BY p.source_folder, p.uid DESC""", {"preview": preview_id},
        ).fetchall()

    def get_preview(self, owner, account, preview_id):
        """Return approval metadata for confirmation on either client."""
        with self.registry._connect() as db:
            _, expiry, saved = self._preview(db, owner, account, preview_id)
            metadata = json.loads(saved) if saved is not None else {}
            proposals = self._suggestions(db, preview_id, has_filing="filing" in metadata)
        filing = {}
        if "filing" in metadata:
            filing = {
                "filing_destinations": list(metadata["filing"]),
                "sources": [
                    dict(row_ref=ref, source_folder=source[0], uidvalidity=source[1], uid=source[2])
                    for ref, source in metadata["sources"].items()
                ],
            }
        return {
            "preview_id": preview_id, "account_id": account, "expires_at": expiry,
            "proposals": [_proposal(row) for row in proposals], **filing,
        }

    def start(self, owner, account, preview_id, selection, key, *, automatic=False, action=None, destination=None):
        """Validate all IDs and reserve a new operation, or return an existing one."""
        confirmed = sorted(selection)
        if action is not None:
            confirmed = dict(version=CONFIRMATION_VERSION, action=action, ids=list(selection))
            if action == FILE:
                confirmed["destination"] = destination
        now = int(time.time())
        with self.registry._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._recover_expired(db, now)
            existing = db.execute(
                """SELECT o.id, o.preview_id, o.selection FROM sorting_operations o
                   JOIN sorting_previews p ON p.id = o.preview_id
                   WHERE o.account_id = ? AND p.owner_id = ? AND o.request_key = ?""",
                (account, owner, key),
            ).fetchone()
            if existing:
                saved = json.loads(existing[2])
                comparable = confirmed | {"ids": sorted(selection)} if action is not None else confirmed
                if isinstance(saved, dict):
                    saved["ids"].sort()
                if existing[1] != preview_id or saved != comparable:
                    raise MoveRequestError(409, "key_conflict", "This key already refers to a different selection.")
                return existing[0], False

            binding, _, saved = self._preview(db, owner, account, preview_id, automatic=automatic)
            metadata = json.loads(saved) if saved is not None else {}
            sources = metadata.get("sources", {})
            if action == FILE:
                generation = metadata.get("filing", {}).get(destination)
                if generation is None:
                    raise MoveRequestError(422, "invalid_destination", "Choose a filing destination from this preview.")
                selected = {ref: evidence[:3] for ref, evidence in sources.items()}
            else:
                selected = {row[0]: row[1:4] for row in
                            self._suggestions(db, preview_id, has_filing="filing" in metadata)}
            if any(ref not in selected or (action is not None and ref not in sources) for ref in selection):
                raise MoveRequestError(422, "invalid_selection", "Select eligible messages from this preview only.")
            identities = {
                (mailbox_name_key(folder), validity, uid)
                for folder, validity, uid in (selected[proposal_id] for proposal_id in selection)
            }
            if len(identities) != len(selection):
                raise MoveRequestError(422, "invalid_selection", "Select each message only once.")

            active = db.execute(
                "SELECT 1 FROM sorting_operations WHERE status = 'running' AND (account_id = ? OR binding = ?)",
                (account, binding),
            ).fetchone()
            if active:
                raise MoveRequestError(409, "operation_busy", "A move operation is already in progress.")
            eligible = []
            for proposal_id in selection:
                folder, validity, uid = selected[proposal_id]
                if not self._dispatched(db, account, binding, folder, validity, uid):
                    eligible.append(proposal_id)
                elif not automatic:
                    raise MoveRequestError(409, "already_dispatched", "A selected message already has a move attempt.")
            if not eligible:
                return None, False

            operation = str(uuid4())
            if action == FILE:
                rows = [(str(uuid4()), preview_id, *selected[ref], destination, generation) for ref in eligible]
                db.executemany("INSERT INTO sorting_proposals VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
                eligible = [row[0] for row in rows]
            db.execute(
                "INSERT INTO sorting_operations VALUES (?, ?, ?, ?, ?, ?, ?, 'running')",
                (operation, preview_id, account, binding, key, json.dumps(confirmed), now + APPLY_SECONDS + 5),
            )
            db.executemany(
                "INSERT INTO sorting_items VALUES (?, ?, ?, 'pending', NULL, NULL)",
                [(operation, proposal_id, position) for position, proposal_id in enumerate(eligible)],
            )
        return operation, True

    @staticmethod
    def _dispatched(db, account, binding, folder, validity, uid):
        """Check canonical, historical and unresolved v1 claims before dispatch."""
        source_key = mailbox_name_key(folder)
        return db.execute(
            f"""SELECT 1 FROM sorting_dispatches
               WHERE binding IN ({DISPATCH_MAILBOX_BINDINGS})
                 AND source_key=:source AND uidvalidity=:validity AND uid=:uid
               UNION ALL
               SELECT 1 FROM sorting_operations o
               JOIN sorting_previews p ON p.id = o.preview_id
               JOIN sorting_dispatches d ON d.operation_id = o.id
               WHERE o.account_id=:account AND p.configuration_revision IS NULL
                 AND d.source_key=:source AND d.uidvalidity=:validity AND d.uid=:uid
                 AND NOT EXISTS (
                     SELECT 1 FROM sorting_binding_aliases a WHERE a.historical_binding = d.binding
                 )
               LIMIT 1""",
            dict(binding=binding, source=source_key, validity=validity, uid=uid, account=account),
        ).fetchone()

    @staticmethod
    def _recover_expired(db, now):
        """Finalize abandoned leases before authorizing a competing operation."""
        for (operation,) in db.execute(
            "SELECT id FROM sorting_operations WHERE status = 'running' AND lease_until <= ?", (now,),
        ).fetchall():
            MoveStore._finish(db, operation)

    def get_operation(self, owner, account, key):
        """Return an owner-scoped record and resolve expired worker leases."""
        with self.registry._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                """SELECT o.id, o.preview_id, o.status, o.lease_until FROM sorting_operations o
                   JOIN sorting_previews p ON p.id = o.preview_id
                   WHERE o.account_id = ? AND p.owner_id = ? AND o.request_key = ?""",
                (account, owner, key),
            ).fetchone()
            if row is None:
                raise _missing()
            operation, preview_id, status, lease_until = row
            if status == "running" and lease_until <= int(time.time()):
                self._finish(db, operation)
                status = "complete"
            items = self._items(db, operation)
        return {
            "operation_id": key, "account_id": account, "preview_id": preview_id,
            "status": status, "items": items,
        }

    def load_for_execution(self, operation):
        """Read a newly started worker's owner, binding, and ordered item metadata."""
        with self.registry._connect() as db:
            row = db.execute(
                """SELECT p.owner_id, o.account_id, o.binding, p.expires_at, p.configuration_revision,
                          a.training_generations, o.selection
                   FROM sorting_operations o JOIN sorting_previews p ON p.id = o.preview_id
                   LEFT JOIN automatic_previews a ON a.preview_id = p.id
                   WHERE o.id = ? AND o.status = 'running'""",
                (operation,),
            ).fetchone()
            if row is None:
                return None
            return (*row, self._items(db, operation))

    @staticmethod
    def _items(db, op):
        """Read the selected items in the original confirmation order."""
        rows = db.execute(
            """SELECT p.id, p.source_folder, p.uidvalidity, p.uid, p.destination, p.destination_uidvalidity,
                      i.status, i.reason, i.destination_uid
               FROM sorting_items i JOIN sorting_proposals p ON p.id = i.proposal_id
               WHERE i.operation_id = ? ORDER BY i.position""",
            (op,),
        ).fetchall()
        return [
            {**_proposal(row[:6]), "status": row[6], "reason": row[7], "destination_uid": row[8]}
            for row in rows
        ]

    def claim(self, operation, item, *, check_revision=None, message_id_section=None):
        """Claim one UID and save its optional private fingerprint before MOVE."""
        with self.registry._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                """SELECT o.account_id, o.binding, o.lease_until, p.expires_at
                   FROM sorting_operations o JOIN sorting_previews p ON p.id = o.preview_id
                   JOIN sorting_items i ON i.operation_id = o.id
                   WHERE o.id = ? AND o.status = 'running' AND i.proposal_id = ? AND i.status = 'pending'""",
                (operation, item["proposal_id"]),
            ).fetchone()
            if row is None or min(row[2:]) <= int(time.time()):
                return False
            if check_revision is not None:
                check_revision(db)
            account, binding = row[:2]
            if self._dispatched(db, account, binding, item["source_folder"], item["uidvalidity"], item["uid"]):
                return False
            fingerprint = message_id_fingerprint(db, binding, message_id_section)
            try:
                db.execute(
                    """INSERT INTO sorting_dispatches
                       (binding, source_key, uidvalidity, uid, operation_id, message_id_fingerprint)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (binding, mailbox_name_key(item["source_folder"]), item["uidvalidity"], item["uid"], operation,
                     fingerprint),
                )
            except sqlite3.IntegrityError:
                return False
            db.execute(
                "UPDATE sorting_items SET status = 'sending' WHERE operation_id = ? AND proposal_id = ?",
                (operation, item["proposal_id"]),
            )
        return True

    def record(self, operation, item, status, reason=None, destination_uid=None):
        """Record one definitive rejection or a server-acknowledged UID outcome."""
        if status in ("applied", "flags_unverified"):
            expected = "acknowledged"
        elif status in ("acknowledged", "outcome_unknown"):
            expected = "sending"
        else:
            expected = "pending"
        with self.registry._connect() as db:
            return db.execute(
                """UPDATE sorting_items SET status = ?, reason = ?, destination_uid = ?
                   WHERE operation_id = ? AND proposal_id = ? AND status = ?""",
                (status, reason, destination_uid, operation, item["proposal_id"], expected),
            ).rowcount == 1

    @staticmethod
    def _finish(db, operation):
        """Preserve recorded success and distinguish unsent from uncertain items."""
        db.execute(
            """UPDATE sorting_items SET status = 'outcome_unknown', reason = 'acknowledgment_unavailable'
               WHERE operation_id = ? AND status = 'sending'""", (operation,),
        )
        db.execute(
            """UPDATE sorting_items SET status = 'flags_unverified', reason = 'flag_verification_interrupted'
               WHERE operation_id = ? AND status = 'acknowledged'""", (operation,),
        )
        db.execute(
            """UPDATE sorting_items SET status = 'not_attempted', reason = 'operation_stopped'
               WHERE operation_id = ? AND status = 'pending'""", (operation,),
        )
        db.execute("UPDATE sorting_operations SET status = 'complete' WHERE id = ?", (operation,))

    def finish(self, operation):
        """Close the batch and preserve sent-but-unrecorded attempts as unknown."""
        with self.registry._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._finish(db, operation)


def _proposal(row):
    """Expose only the approved mailbox identifiers and destination."""
    return dict(zip((
        "proposal_id", "source_folder", "uidvalidity", "uid", "destination", "destination_uidvalidity",
    ), row))
