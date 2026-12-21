"""Assess, attest and prepare account embeddings without opening IMAP."""

import hashlib
import json
import re
from contextlib import contextmanager
from threading import Lock
from typing import NamedTuple
from uuid import uuid4

import numpy as np

from .account_configuration import (
    IMPORT_RECEIPT_IDENTITY, AccountConfigurationService, ConfigurationError, CredentialProvider,
    _read_embedding_key, embedding_identity,
)
from .account_registry import ensure_archive_input_index
from .db import LEGACY_EMBEDDING_PROFILE
from .embedding_compatibility import LEGACY_INPUT, PROFILES, STRUCTURED_INPUT
from .message import Message
from . import provider_budget
from .embedding_tokens import MAX_INPUT_TOKENS, input_token_bound
from .provider_budget import ProviderCall, ProviderRejected, ProviderResponse
from .training_library import TrainingConflict, _identity, _library_exists
from .training_vectors import inspect_vector

_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS training_embedding_scopes (
           id TEXT PRIMARY KEY NOT NULL, owner_id TEXT NOT NULL REFERENCES owners(id),
           account_id TEXT NOT NULL REFERENCES accounts(id), binding TEXT NOT NULL,
           active_profile TEXT, archive_enabled INTEGER NOT NULL DEFAULT 0,
           generation INTEGER NOT NULL DEFAULT 0, UNIQUE (owner_id, account_id, binding))""",
    """CREATE TABLE IF NOT EXISTS archive_embedding_attestations (
           library_id TEXT REFERENCES training_libraries(id), profile TEXT, msg_hash TEXT,
           source_profile TEXT NOT NULL, digest TEXT NOT NULL, input_digest TEXT NOT NULL,
           reference TEXT NOT NULL,
           PRIMARY KEY (library_id, source_profile, msg_hash)) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS generated_training_vectors (
           scope_id TEXT REFERENCES training_embedding_scopes(id), profile TEXT, input_digest TEXT,
           vector BLOB NOT NULL, digest TEXT NOT NULL,
           PRIMARY KEY (scope_id, profile, input_digest)) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS embedding_claims (
           scope_id TEXT REFERENCES training_embedding_scopes(id), profile TEXT, input_digest TEXT,
           token TEXT NOT NULL, claimed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
           PRIMARY KEY (scope_id, profile, input_digest)) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS training_embedding_audit (
           id INTEGER PRIMARY KEY, scope_id TEXT NOT NULL REFERENCES training_embedding_scopes(id),
           profile TEXT NOT NULL, action TEXT NOT NULL, details TEXT NOT NULL,
           recorded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""",
)


class _ProfileSelection(NamedTuple):
    """Mailbox embedding scope and its current activation revision."""

    id: str
    profile: str | None
    archive_enabled: bool
    generation: int


def _digest(data):
    """Fingerprint exact bytes without storing a second copy."""
    return hashlib.sha256(data).hexdigest()


def _installed(db):
    """Detect optional recovery tables in a pre-recovery registry."""
    return db.execute(
        "SELECT 1 FROM sqlite_schema WHERE name = 'training_embedding_scopes' AND type = 'table'"
    ).fetchone() is not None


def _decode(raw, dimension):
    """Treat malformed and unsupported archived vectors as unavailable."""
    if len(raw) < dimension:
        return None
    try:
        return inspect_vector(raw, dimension)
    except ValueError:
        return None


def _source_matches(source_profile, profile):
    """Require a compatible source input claim before considering external evidence."""
    if profile.input_format == LEGACY_INPUT:
        return source_profile in ("", LEGACY_EMBEDDING_PROFILE)
    return profile.input_format == STRUCTURED_INPUT and source_profile == f"{STRUCTURED_INPUT}:{profile.model}"


def _log(db, scope, profile, action, details):
    """Keep local audit history even when an approval is revoked."""
    db.execute(
        "INSERT INTO training_embedding_audit (scope_id, profile, action, details) VALUES (?, ?, ?, ?)",
        (scope, profile.id, action, json.dumps(details, sort_keys=True)),
    )


def _input(message, profile):
    """Bind generated results to the exact input text and its retained message."""
    text = profile.text(message)
    return text, _digest(text.encode("utf-8"))


def _generated(db, scope, profile, digest):
    """Read a complete generated vector for the exact profile and input bytes."""
    row = db.execute(
        "SELECT vector, digest FROM generated_training_vectors WHERE scope_id=? AND profile=? AND input_digest=?",
        (scope, profile.id, digest),
    ).fetchone()
    if row:
        raw, expected = row
        if _digest(raw) == expected and len(raw) == profile.dimension * 8:
            if np.isfinite(np.frombuffer(raw, dtype="<f8")).all():
                return raw
        raise TrainingConflict("A generated vector failed integrity checks.")
    return None


class ConflictingVectors(TrainingConflict):
    """Indicate that one exact input has different verified vector values."""


def _approved(db, library, profile, text, input_digest):
    """Verify each attested origin and compare its actual input to the requested text."""
    rows = db.execute(
        """SELECT a.msg_hash, a.source_profile, a.digest, e.data,
                  c.from_addr, c.to_addr, c.subject, c.body
           FROM archive_embedding_attestations a
           LEFT JOIN training_embeddings e ON e.library_id=a.library_id AND e.msg_hash=a.msg_hash
             AND e.profile=a.source_profile
           LEFT JOIN training_content c ON c.library_id=a.library_id AND c.msg_hash=a.msg_hash
           WHERE a.library_id=? AND a.profile=? AND a.input_digest=?
           ORDER BY a.msg_hash, a.source_profile""",
        (library, profile.id, input_digest),
    )
    selected = None
    for key, source, expected, raw, *content in rows:
        message = Message(None, *content)
        if (type(raw) is not bytes or not _source_matches(source, profile) or _digest(raw) != expected
                or message.hash() != key or not _has_input(message, profile)
                or profile.text(message) != text):
            raise TrainingConflict("An attested embedding failed integrity or exact input checks.")
        decoded = _decode(raw, profile.dimension)
        if decoded is None:
            raise TrainingConflict("An attested embedding could not be decoded.")
        selected = _agree(selected, decoded)
    return selected


def _agree(previous, candidate):
    """Combine exact vector values, accepting equivalent encodings and signed zeros."""
    if previous is None:
        return candidate
    if candidate is None or previous == candidate:
        return previous
    if np.array_equal(np.frombuffer(previous, dtype="<f8"), np.frombuffer(candidate, dtype="<f8")):
        return min(previous, candidate)
    raise ConflictingVectors("Verified embeddings disagree for the same provider input.")


def _candidate(db, scope, library, profile, key, message):
    """Resolve all verified vectors for one exact input within the selected scope."""
    if message.hash() != key:
        raise TrainingConflict("Retained message content failed integrity checks.")
    if not _has_input(message, profile):
        return None
    text, digest = _input(message, profile)
    archived = _approved(db, library, profile, text, digest) if library else None
    return _agree(archived, _generated(db, scope, profile, digest))


def _has_input(message, profile):
    """Treat absent legacy bodies as unavailable input."""
    return profile.input_format != LEGACY_INPUT or isinstance(message.body, str)


def _install(db):
    """Create the additive compatibility tables without committing the caller's transaction."""
    for statement in _SCHEMA:
        db.execute(statement)
    ensure_archive_input_index(db)


def _scope(db, owner, account, binding, *, create=False):
    """Resolve a profile scope separately from any historical snapshot."""
    if create:
        _install(db)
        db.execute(
            """INSERT INTO training_embedding_scopes (id, owner_id, account_id, binding)
               VALUES (?, ?, ?, ?) ON CONFLICT (owner_id, account_id, binding) DO NOTHING""",
            (str(uuid4()), owner, account, binding),
        )
    if _installed(db):
        row = db.execute(
            """SELECT id, active_profile, archive_enabled, generation FROM training_embedding_scopes
               WHERE owner_id=? AND account_id=? AND binding=?""", (owner, account, binding),
        ).fetchone()
        if row:
            return _ProfileSelection(*row)
    return None


def _library(db, owner, account, binding):
    """Resolve the optional immutable archive for a verified mailbox."""
    if _library_exists(db):
        return db.execute(
            """SELECT id, source_digest FROM training_libraries
               WHERE owner_id=? AND account_id=? AND binding=?""", (owner, account, binding),
        ).fetchone()
    return None


def _select(db, scope, profile, *, archive):
    """Advance the activation generation and select a single input contract."""
    db.execute(
        """UPDATE training_embedding_scopes
           SET active_profile=?, archive_enabled=?, generation=generation+1 WHERE id=?""",
        (profile, archive, scope),
    )


def active_vector(db, library, profile, key, message):
    """Provide archive vectors only under explicit snapshot activation."""
    if _installed(db):
        row = db.execute(
            """SELECT s.id FROM training_embedding_scopes s JOIN training_libraries l
               ON s.owner_id=l.owner_id AND s.account_id=l.account_id AND s.binding=l.binding
               WHERE l.id=? AND s.active_profile=? AND s.archive_enabled=1""", (library, profile.id),
        ).fetchone()
        if row:
            raw = _candidate(db, row[0], library, profile, key, message)
            if raw is not None:
                return np.frombuffer(raw, dtype="<f8")
    return None


class EmbeddingRecovery:
    """Operate on one imported snapshot and one explicit compatibility profile."""

    def __init__(self, registry, owner, account, snapshot, profile):
        """Keep the caller's scope for revalidation before each batch."""
        self.registry = registry
        self.owner = owner
        self.account = account
        self.snapshot = snapshot
        if profile not in PROFILES:
            raise ValueError("Select a supported recovery embedding profile.")
        self.profile = PROFILES[profile]

    @contextmanager
    def _transaction(self, *, write=False):
        """Resolve the current mailbox and snapshot before external I/O."""
        with self.registry._connect(read_only=not write) as db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            binding = _identity(db, self.owner, self.account)
            archive = _library(db, self.owner, self.account, binding)
            if archive and archive[1] == self.snapshot:
                scope = _scope(db, self.owner, self.account, binding, create=write)
                yield db, archive[0], binding, scope
                return
            raise TrainingConflict("No matching training snapshot for the current mailbox.")

    @staticmethod
    def _messages(db, library, *, after=""):
        """Iterate retained content and current labels in deterministic order."""
        for key, sender, to, subject, body, state, folder in db.execute(
            """SELECT c.msg_hash, c.from_addr, c.to_addr, c.subject, c.body, l.state, l.folder
               FROM training_content c JOIN training_labels l USING (library_id, msg_hash)
               WHERE c.library_id=? AND c.msg_hash>? ORDER BY c.msg_hash""", (library, after),
        ):
            yield key, Message(None, sender, to, subject, body), state == "imported" and bool(folder)

    def assess(self):
        """Count retained examples and estimate distinct eligible provider inputs offline."""
        counts = dict(retained=0, decodable=0, verified_compatible=0, unknown=0,
                      incompatible_or_damaged=0, missing=0, active=0, unavailable_input=0, vector_conflict=0)
        pending = set()
        with self._transaction() as (db, library, binding, scope):
            active = scope and scope.profile == self.profile.id and scope.archive_enabled
            counts["uncertain_inputs"] = db.execute(
                "SELECT COUNT(*) FROM embedding_claims WHERE scope_id=? AND profile=?",
                (scope.id, self.profile.id),
            ).fetchone()[0] if scope else 0
            for key, message, eligible in self._messages(db, library):
                counts["retained"] += 1
                archive = db.execute(
                    "SELECT profile, data FROM training_embeddings WHERE library_id=? AND msg_hash=?",
                    (library, key),
                ).fetchall()
                decodable = [source for source, raw in archive if _decode(raw, self.profile.dimension) is not None]
                counts["decodable"] += bool(decodable)
                try:
                    compatible = scope and _candidate(db, scope.id, library, self.profile, key, message) is not None
                except ConflictingVectors:
                    counts["vector_conflict"] += 1
                    continue
                if compatible:
                    counts["verified_compatible"] += 1
                    counts["active"] += bool(active and eligible)
                elif not archive:
                    counts["missing"] += 1
                elif any(_source_matches(source, self.profile) for source in decodable):
                    counts["unknown"] += 1
                else:
                    counts["incompatible_or_damaged"] += 1
                if eligible and not compatible:
                    if _has_input(message, self.profile):
                        pending.add(_input(message, self.profile)[1])
                    else:
                        counts["unavailable_input"] += 1
        return dict(counts, estimated_reembed=len(pending), snapshot=self.snapshot, binding=binding,
                    profile=self.profile.id)

    def verify(self, load_evidence):
        """Record operator attestation for explicit archive rows backed by historical evidence."""
        with AccountConfigurationService(self.registry).write_lock(self.owner, self.account), \
                self._transaction(write=True) as (db, library, binding, scope):
            if scope.profile == self.profile.id and scope.archive_enabled:
                raise TrainingConflict("Deactivate the archive profile before changing evidence.")
            evidence = load_evidence()
            expected_scope = dict(version=1, owner=self.owner, account=self.account, binding=binding,
                         snapshot=self.snapshot, profile=self.profile.id)
            if not isinstance(evidence, dict) or any(evidence.get(key) != value for key, value in expected_scope.items()):
                raise TrainingConflict("Evidence does not match the selected recovery scope.")
            reference = evidence.get("reference")
            records = evidence.get("records")
            if (not isinstance(reference, str) or not re.fullmatch(r"[a-zA-Z0-9._-]{1,128}", reference)
                    or not isinstance(records, dict) or not records):
                raise ValueError("Supply a historical evidence reference and explicit record fingerprints.")
            for key, record in records.items():
                if not isinstance(record, dict) or set(record) != {"source_profile", "sha256"}:
                    raise ValueError("Supply the source profile and SHA-256 for each evidence record.")
                source = record["source_profile"]
                if not _source_matches(source, self.profile):
                    raise TrainingConflict("Evidence identifies an incompatible source input.")
                raw = db.execute(
                    "SELECT data FROM training_embeddings WHERE library_id=? AND msg_hash=? AND profile=?",
                    (library, key, source),
                ).fetchone()
                if (not raw or record.get("sha256") != _digest(raw[0])
                        or _decode(raw[0], self.profile.dimension) is None):
                    raise TrainingConflict("Evidence does not identify a decodable archive record.")
                content = db.execute(
                    """SELECT from_addr, to_addr, subject, body FROM training_content
                       WHERE library_id=? AND msg_hash=?""", (library, key),
                ).fetchone()
                if content is None:
                    raise TrainingConflict("The attested record has no retained content.")
                message = Message(None, *content)
                if message.hash() != key or not _has_input(message, self.profile):
                    raise TrainingConflict("The attested record has incompatible retained content.")
                previous = db.execute(
                    "SELECT profile FROM archive_embedding_attestations WHERE library_id=? AND source_profile=? AND msg_hash=?",
                    (library, source, key),
                ).fetchone()
                if previous and previous[0] != self.profile.id:
                    raise TrainingConflict("Revoke the existing origin attestation before changing this record.")
                _, input_digest = _input(message, self.profile)
                db.execute(
                    "INSERT OR REPLACE INTO archive_embedding_attestations VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (library, self.profile.id, key, source, record["sha256"], input_digest, reference),
                )
            _log(db, scope.id, self.profile, "verify",
                 {"snapshot": self.snapshot, "reference": reference, "records": records})
        return {"verified": len(records)}

    def activate(self):
        """Validate staged and attested records before selecting a single profile."""
        with AccountConfigurationService(self.registry).write_lock(self.owner, self.account), \
                self._transaction(write=True) as (db, library, _, scope):
            count = 0
            for key, message, eligible in self._messages(db, library):
                if eligible:
                    try:
                        count += _candidate(db, scope.id, library, self.profile, key, message) is not None
                    except ConflictingVectors:
                        continue
            if not count:
                raise TrainingConflict("There are no verified, eligible vectors for this profile.")
            _select(db, scope.id, self.profile.id, archive=True)
            _log(db, scope.id, self.profile, "activate", {"snapshot": self.snapshot, "eligible": count})
        return {"active": count}

    def deactivate(self, *, revoke=False):
        """Deactivate a profile and optionally revoke archive attestations."""
        with AccountConfigurationService(self.registry).write_lock(self.owner, self.account), \
                self._transaction(write=True) as (db, library, _, scope):
            _deactivate(db, scope, self.profile, library, revoke)
        return {"status": "revoked" if revoke else "inactive"}

    def _batch(self, db, scope, library, after, size):
        """Collect distinct eligible inputs and skip durable claims."""
        pending = {}
        for key, message, eligible in self._messages(db, library, after=after):
            if not eligible or not _has_input(message, self.profile):
                continue
            after = key
            if scope is None or _candidate(db, scope, library, self.profile, key, message) is None:
                text, digest = _input(message, self.profile)
                if scope is None or not _has_claim(db, scope, self.profile, digest):
                    pending[digest] = (key, text)
                    if len(pending) >= size:
                        break
        return pending, after

    def _check_batch(self, db, library, pending):
        """Recheck the label, content key and exact input before storing results."""
        for digest, (key, text) in pending.items():
            row = db.execute(
                """SELECT c.from_addr, c.to_addr, c.subject, c.body FROM training_content c
                   JOIN training_labels l USING (library_id, msg_hash)
                   WHERE c.library_id=? AND c.msg_hash=? AND l.state='imported' AND l.folder<>''""",
                (library, key),
            ).fetchone()
            message = Message(None, *row) if row else None
            if (message is None or message.hash() != key or not _has_input(message, self.profile)
                    or _input(message, self.profile) != (text, digest)):
                raise TrainingConflict("The claimed training inputs changed during provider work.")

    def reembed(self, embed=None, *, limit, batch_size, prepare=None):
        """Commit batches independently and leave uncertain inputs claimed."""
        if not 1 <= limit <= 100_000 or not 1 <= batch_size <= 16:
            raise ValueError("Use a limit from 1 to 100000 and a batch size from 1 to 16.")
        completed = 0
        after = ""
        while completed < limit:
            with AccountConfigurationService(self.registry).write_lock(self.owner, self.account):
                size = min(batch_size, limit - completed)
                with self._transaction() as (db, library, _, scope):
                    if scope and scope.profile == self.profile.id:
                        raise TrainingConflict("Deactivate the profile before adding generated vectors.")
                    pending, after = self._batch(db, scope.id if scope else None, library, after, size)
                    if not pending:
                        break
                tokens = [input_token_bound(self.profile.model, text) for _, text in pending.values()]
                with self._transaction(write=True) as (db, current, _, selection):
                    if current != library or (scope is not None and selection != scope):
                        raise TrainingConflict("The training profile or mailbox changed before provider work.")
                    scope = selection
                    self._check_batch(db, library, pending)
                    call = prepare(db, self.owner, self.account, self.profile) if prepare else embed
                    lease = None
                    if isinstance(call, ProviderCall):
                        allowance, issue = provider_budget.capacity(db, call.credential, fresh=False)
                        if issue:
                            raise ValueError(f"{issue}. Previously committed batches remain available.")
                        if not all(1 <= count <= MAX_INPUT_TOKENS for count in tokens) or sum(tokens) > allowance:
                            raise ValueError("Embedding token allowance exceeded. Use a smaller valid batch.")
                        lease = provider_budget.reserve(db, sum(tokens))
                    token = _claim(db, scope.id, self.profile, pending)
                headers, issue = {}, None
                try:
                    response = call(self.profile, [text for _, text in pending.values()])
                    if isinstance(response, ProviderResponse):
                        headers, response = response.headers, response.vectors
                    matrix = self.profile.validate_matrix(response, len(pending))
                except ProviderRejected as exc:
                    headers, issue = exc.headers, exc.code
                except Exception:
                    issue = "embedding_request_uncertain"
                if lease:
                    with self.registry._connect() as db:
                        db.execute("BEGIN IMMEDIATE")
                        provider_budget.finish(db, lease, call.credential, headers, issue)
                        if issue and issue != "embedding_request_uncertain":
                            db.execute("DELETE FROM embedding_claims WHERE scope_id=? AND profile=? AND token=?",
                                       (scope.id, self.profile.id, token))
                if issue:
                    raise ValueError(f"{issue}. Previously committed batches remain available.")
                with self._transaction(write=True) as (db, current, _, selection):
                    if current != library or selection != scope:
                        raise TrainingConflict("The training profile or mailbox changed during provider work.")
                    self._check_batch(db, library, pending)
                    _finish(db, scope.id, self.profile, pending, token, matrix, "reembed")
                    completed += len(pending)
        return {"generated": completed}


def _has_claim(db, scope, profile, digest):
    """Test whether this input might already have incurred a provider charge."""
    return db.execute(
        "SELECT 1 FROM embedding_claims WHERE scope_id=? AND profile=? AND input_digest=?",
        (scope, profile.id, digest),
    ).fetchone() is not None


def _claim(db, scope, profile, inputs):
    """Persist a claim before any provider I/O."""
    token = str(uuid4())
    db.executemany(
        "INSERT INTO embedding_claims (scope_id, profile, input_digest, token) VALUES (?, ?, ?, ?)",
        ((scope, profile.id, digest, token) for digest in inputs),
    )
    _log(db, scope, profile, "claim", {"inputs": len(inputs)})
    return token


def _finish(db, scope, profile, inputs, token, matrix, action):
    """Store the batch only if all claims still belong to this operation."""
    for digest, vector in zip(inputs, matrix, strict=True):
        removed = db.execute(
            "DELETE FROM embedding_claims WHERE scope_id=? AND profile=? AND input_digest=? AND token=?",
            (scope, profile.id, digest, token),
        ).rowcount
        if removed != 1:
            raise TrainingConflict("A provider input claim changed before commit.")
        raw = vector.tobytes()
        db.execute("INSERT INTO generated_training_vectors VALUES (?, ?, ?, ?, ?)",
                   (scope, profile.id, digest, raw, _digest(raw)))
    _log(db, scope, profile, action, {"generated": len(inputs)})


def _selected_profile(profile):
    """Resolve only supported compatibility contracts."""
    if profile not in PROFILES:
        raise ValueError("Select a supported recovery embedding profile.")
    return PROFILES[profile]


def current_training_binding(registry, owner, account):
    """Report the saved mailbox binding without reading credentials or YAML."""
    with registry._connect(read_only=True) as db:
        return _identity(db, owner, account)


def activate_new_messages(registry, owner, account, binding, profile):
    """Authorize a profile for indexed input without activating any archive evidence."""
    selected = _selected_profile(profile)
    with AccountConfigurationService(registry).write_lock(owner, account), registry._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        if _identity(db, owner, account) != binding:
            raise TrainingConflict("The mailbox binding changed.")
        scope = _scope(db, owner, account, binding, create=True)
        _select(db, scope.id, selected.id, archive=False)
        _log(db, scope.id, selected, "activate-new", {})
    return {"profile": selected.id, "generation": scope.generation + 1}


def _deactivate(db, scope, profile, library, revoke):
    """Withdraw effective activation and optional evidence while retaining vectors."""
    if scope.profile == profile.id:
        _select(db, scope.id, None, archive=False)
    if revoke and library:
        db.execute("DELETE FROM archive_embedding_attestations WHERE library_id=? AND profile=?", (library, profile.id))
    _log(db, scope.id, profile, "revoke" if revoke else "deactivate", {})


def update_mailbox_embeddings(registry, owner, account, binding, profile, action):
    """Change selection or acknowledge uncertain charges in one current mailbox scope."""
    if action not in {"acknowledge-uncertain", "deactivate", "revoke"}:
        raise ValueError("Select a supported mailbox embedding operation.")
    selected = _selected_profile(profile)
    # Reconciliation must never release claims while a request for this account runs.
    with AccountConfigurationService(registry).write_lock(owner, account), registry._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        if _identity(db, owner, account) != binding:
            raise TrainingConflict("The mailbox binding changed.")
        scope = _scope(db, owner, account, binding)
        if action == "acknowledge-uncertain":
            count = 0 if scope is None else db.execute(
                "DELETE FROM embedding_claims WHERE scope_id=? AND profile=?", (scope.id, profile),
            ).rowcount
            if scope:
                _log(db, scope.id, selected, action, {"released": count})
            return {"released": count}
        revoke = action == "revoke"
        archive = _library(db, owner, account, binding)
        if scope:
            _deactivate(db, scope, selected, archive[0] if archive else None, revoke)
        return {"status": "revoked" if revoke else "inactive"}


def training_profile_selection(registry, owner, account, binding):
    """Return one atomic profile and generation for queues and readers."""
    with registry._connect(read_only=True) as db:
        db.execute("BEGIN")
        scope = _scope(db, owner, account, binding) if _identity(db, owner, account) == binding else None
        return (scope.profile, scope.generation) if scope and scope.profile else None


def active_training_profile(registry, owner, account, binding):
    """Return the explicitly selected profile ID for the current mailbox."""
    selection = training_profile_selection(registry, owner, account, binding)
    return selection[0] if selection else None


class EmbeddingService:
    """Resolve indexed content with an offline default and a bounded optional provider."""

    def __init__(self, *, embed=None, prepare=None, allow_provider=False, limit=0):
        """Set a per-instance provider budget that includes attempted requests."""
        if allow_provider and ((embed is None) == (prepare is None) or not 1 <= limit <= 100_000):
            raise ValueError("Authorized embedding use requires a provider and a bounded limit.")
        self._embed = embed
        self._prepare = prepare
        self._remaining = limit if allow_provider else 0
        self._budget_lock = Lock()

    @staticmethod
    def _resolve(db, owner, account, binding, msg_hash, message, profile):
        """Check mailbox, selected profile and claimed content before any callback."""
        if _identity(db, owner, account) != binding:
            return None, None
        scope = _scope(db, owner, account, binding)
        if not scope or scope.profile != profile or profile not in PROFILES:
            return None, None
        if message.hash() != msg_hash:
            raise TrainingConflict("The supplied content does not match the message key.")
        archive = _library(db, owner, account, binding)
        if archive:
            stored = db.execute(
                """SELECT from_addr, to_addr, subject, body FROM training_content
                   WHERE library_id=? AND msg_hash=?""", (archive[0], msg_hash),
            ).fetchone()
            if stored and stored != (message.from_addr, message.to_addr, message.subject, message.body):
                raise TrainingConflict("The content key conflicts with the retained message.")
        return scope, archive[0] if scope.archive_enabled and archive else None

    def vector_for(self, *, registry, owner, account, binding, msg_hash, message, profile):
        """Read a compatible active vector for retained or newly indexed content."""
        with registry._connect(read_only=True) as db:
            db.execute("BEGIN")
            scope, library = self._resolve(db, owner, account, binding, msg_hash, message, profile)
            if scope:
                raw = _candidate(db, scope.id, library, PROFILES[profile], msg_hash, message)
                if raw is not None:
                    return np.frombuffer(raw, dtype="<f8")
        return None

    def ensure_embedding(self, *, registry, owner, account, binding, msg_hash, message, profile):
        """Return reused, created or pending for one full decoded message."""
        vector = self.vector_for(registry=registry, owner=owner, account=account, binding=binding,
                                 msg_hash=msg_hash, message=message, profile=profile)
        if vector is not None:
            return "reused"
        if not self._remaining:
            return "pending"
        results, _ = self.ensure_embeddings(
            registry=registry, owner=owner, account=account, binding=binding, profile=profile,
            candidates=[(msg_hash, message, 0)], strict=True,
        )
        return results.get(msg_hash, "pending")

    def ensure_embeddings(self, *, registry, owner, account, binding, profile, candidates,
                          generation=None, strict=False):
        """Reuse every verified hit and request one bounded group of distinct misses."""
        if profile not in PROFILES:
            return {}, set()
        profile = PROFILES[profile]
        results, misses, issues = {}, {}, set()
        with registry._connect(read_only=True) as db:
            db.execute("BEGIN")
            for key, message, priority in candidates:
                try:
                    scope, library = self._resolve(db, owner, account, binding, message.hash(), message, profile.id)
                    if scope is None or (generation is not None and scope.generation != generation):
                        return {}, set()
                    if _candidate(db, scope.id, library, profile, message.hash(), message) is not None:
                        results[key] = "reused"
                    elif _has_input(message, profile):
                        text, digest = _input(message, profile)
                        if not _has_claim(db, scope.id, profile, digest):
                            misses.setdefault(digest, []).append((key, message, priority, text))
                        elif self._remaining:
                            issues.add("embedding_request_uncertain")
                except ConflictingVectors:
                    if strict:
                        raise
                    issues.add("vector_conflict")
                except TrainingConflict:
                    if strict:
                        raise
                    issues.add("embedding_cache_invalid")
        if not misses or not self._remaining:
            return results, issues
        try:
            token_bounds = {
                digest: input_token_bound(profile.model, group[0][3]) for digest, group in misses.items()
            }
            with AccountConfigurationService(registry).write_lock(owner, account):
                created, issue = self._generate_batch(registry, owner, account, binding, profile,
                                                      scope, library, misses, token_bounds)
        except ConfigurationError as exc:
            if exc.code == "configuration_busy":
                return results, issues
            raise
        if issue:
            issues.add(issue)
        return results | created, issues

    def _generate_batch(self, registry, owner, account, binding, profile, scope, library, misses, token_bounds):
        """Reserve capacity and claim each input, then send without a registry writer."""
        pending = {}
        with registry._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            # The account write lock covers profile activation, configuration and claim acknowledgement.
            first = next(iter(misses.values()))[0][1]
            if self._resolve(db, owner, account, binding, first.hash(), first, profile.id) != (scope, library):
                return {}, None
            with self._budget_lock:
                if not self._remaining:
                    return {}, None
                reused = {}
                available = {}
                for digest, group in misses.items():
                    for key, message, priority, text in group:
                        current = self._resolve(db, owner, account, binding, message.hash(), message, profile.id)
                        if current != (scope, library):
                            return {}, None
                        if _candidate(db, scope.id, library, profile, message.hash(), message) is not None:
                            reused[key] = "reused"
                        elif not _has_claim(db, scope.id, profile, digest):
                            available.setdefault(digest, []).append((key, message, priority, text))
                if not available:
                    return reused, None
                choices = []
                for digest, group in available.items():
                    priority = min(row[2] for row in group)
                    upper_bound = token_bounds[digest]
                    if 1 <= upper_bound <= MAX_INPUT_TOKENS:
                        choices.append((priority, digest, group, upper_bound))
                size_issue = "embedding_input_too_large" if len(choices) < len(available) else None
                if not choices:
                    return reused, size_issue
                choices.sort(key=lambda item: item[0])
                call = self._prepare(db, owner, account, profile) if self._prepare else self._embed
                fresh = choices[0][0] == 0
                rate = isinstance(call, ProviderCall)
                token_limit, issue = (provider_budget.capacity(db, call.credential, fresh=fresh)
                                      if rate else (64_000, None))
                if issue:
                    return reused, issue
                history_budget = token_limit
                if rate and fresh:
                    history_budget, _ = provider_budget.capacity(db, call.credential, fresh=False)
                target = 20 if len(choices) <= 20 else 32 if len(choices) <= 48 else 64
                total = 0
                for priority, digest, group, upper_bound in choices:
                    if total + upper_bound > token_limit or (priority > 0 and upper_bound > history_budget):
                        continue
                    pending[digest] = group
                    total += upper_bound
                    if priority > 0:
                        history_budget -= upper_bound
                    if len(pending) >= min(target, self._remaining):
                        break
                if not pending:
                    return reused, "embedding_rate_wait"
                token = _claim(db, scope.id, profile, pending)
                lease = provider_budget.reserve(db, total) if rate else None
                self._remaining -= len(pending)

        headers, issue = {}, None
        try:
            response = call(profile, [group[0][3] for group in pending.values()])
            if isinstance(response, ProviderResponse):
                headers, response = response.headers, response.vectors
            matrix = profile.validate_matrix(response, len(pending))
        except ProviderRejected as exc:
            issue, headers = exc.code, exc.headers
        except Exception:
            issue = "embedding_request_uncertain"
        with registry._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if lease:
                provider_budget.finish(db, lease, call.credential, headers, issue)
            if issue:
                if issue != "embedding_request_uncertain":
                    db.execute("DELETE FROM embedding_claims WHERE scope_id=? AND profile=? AND token=?",
                               (scope.id, profile.id, token))
                return reused, issue
            for digest, group in pending.items():
                for _, message, _, text in group:
                    current = self._resolve(db, owner, account, binding, message.hash(), message, profile.id)
                    if current != (scope, library) or _input(message, profile) != (text, digest):
                        return {}, "embedding_request_uncertain"
            _finish(db, scope.id, profile, pending, token, matrix, "index")
        return reused | {
            key: "created" if index == 0 else "reused"
            for group in pending.values()
            for index, (key, _, _, _) in enumerate(group)
        }, size_issue


def _openai_credential(db, owner, account, profile, key_file):
    """Verify account access and find a separate provider credential."""
    _, _, settings, imap_key, sorter, sealed_key = AccountConfigurationService._registered(db, owner, account)
    operator_key, cipher = CredentialProvider._load_operator_key()
    credentials = CredentialProvider(cipher)
    if sorter is not None:
        receipt, = db.execute("SELECT sealed_source FROM account_yaml_imports WHERE account_id=?",
                              (account,)).fetchone()
        credentials.open(account, IMPORT_RECEIPT_IDENTITY, receipt)
    elif settings is not None and imap_key:
        mailbox = json.loads(settings)
        credentials.open(account, (mailbox["host"], mailbox["username"]), imap_key)
    else:
        raise TrainingConflict("Use an account whose registry key can be verified.")
    if key_file:
        secret = _read_embedding_key(key_file)
    else:
        if sorter is None or json.loads(sorter)["openai_model"] != profile.model:
            raise TrainingConflict("Supply an embedding credential for the selected model.")
        secret = credentials.open(account, embedding_identity(profile.model), sealed_key)
    CredentialProvider.check_embedding_separation(operator_key, secret)
    return secret


def reset_provider_stop(registry, owner, account, key_file):
    """Clear a resolved provider stop for the verified key without touching claims."""
    with registry._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        secret = _openai_credential(db, owner, account, None, key_file)
        provider_budget.clear_stop(db, _digest(secret.encode("utf-8")))


def openai_provider(key_file=None):
    """Verify the mounted registry key and account credential before claiming billed work."""
    def prepare(db, owner, account, profile):
        secret = _openai_credential(db, owner, account, profile, key_file)
        return ProviderCall(_digest(secret.encode("utf-8")),
                            lambda selected, texts: _send_embeddings(secret, selected, texts))

    return prepare


def _send_embeddings(secret, profile, texts):
    """Send only to the canonical endpoint with redirects and retries disabled."""
    from openai import APIStatusError, DefaultHttpxClient, OpenAI

    with OpenAI(api_key=secret, base_url=profile.endpoint, max_retries=0,
                timeout=30, http_client=DefaultHttpxClient(trust_env=False, follow_redirects=False)) as client:
        try:
            raw = client.embeddings.with_raw_response.create(model=profile.model, input=texts)
        except APIStatusError as exc:
            status = exc.status_code
            codes = {code for code in (exc.code, exc.type) if isinstance(code, str)}
            if status == 402 or codes & {"billing_hard_limit_reached", "billing_not_active"}:
                issue = "embedding_billing_required"
            elif codes & {"insufficient_quota", "quota_exceeded", "usage_limit_reached"}:
                issue = "embedding_quota_exhausted"
            elif status in (401, 403):
                issue = "embedding_credential_rejected"
            elif status == 429:
                issue = "embedding_rate_wait"
            elif status in (400, 404, 422):
                issue = "embedding_provider_rejected"
            else:
                return ProviderResponse(None, exc.response.headers)
            raise ProviderRejected(issue, exc.response.headers) from None
        try:
            response = raw.parse()
            items = sorted(response.data, key=lambda item: item.index)
            if response.model == profile.model and [item.index for item in items] == list(range(len(texts))):
                return ProviderResponse([item.embedding for item in items], raw.headers)
        except (AttributeError, TypeError, ValueError):
            pass
        return ProviderResponse(None, raw.headers)


def _load_evidence(path):
    """Read an operator-supplied local manifest with a bounded size."""
    with path.open("rb") as stream:
        raw = stream.read(8 * 1024 * 1024 + 1)
    if len(raw) > 8 * 1024 * 1024:
        raise ValueError("The evidence manifest exceeds 8 MiB.")
    try:
        return json.loads(raw)
    except (ValueError, RecursionError):
        raise ValueError("The evidence manifest is not valid JSON.") from None


def run_recovery(registry, args):
    """Dispatch offline recovery commands and the explicitly authorized provider path."""
    action = args.recovery_action
    if action == "binding":
        return {"binding": current_training_binding(registry, args.owner, args.account)}
    if not args.profile:
        raise ValueError("Select a supported recovery embedding profile.")
    if args.snapshot and getattr(args, "binding", None):
        raise ValueError("Supply the snapshot or the mailbox binding for this operation.")
    if action == "activate-new":
        return activate_new_messages(registry, args.owner, args.account, args.binding, args.profile)
    if getattr(args, "binding", None):
        return update_mailbox_embeddings(registry, args.owner, args.account, args.binding, args.profile, action)
    if not args.snapshot:
        raise ValueError("Supply the imported snapshot identifier.")
    recovery = EmbeddingRecovery(registry, args.owner, args.account, args.snapshot, args.profile)
    if action == "verify":
        return recovery.verify(lambda: _load_evidence(args.evidence))
    if action == "reembed":
        if not args.allow_provider:
            raise ValueError("Explicit provider authorization is required.")
        return recovery.reembed(prepare=openai_provider(args.key_file),
                                limit=args.limit, batch_size=args.batch_size)
    if action == "assess":
        return recovery.assess()
    if action == "activate":
        return recovery.activate()
    return recovery.deactivate(revoke=action == "revoke")
