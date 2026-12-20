"""Assess, attest and prepare account embeddings without opening IMAP."""

import hashlib
import json
import re
from contextlib import contextmanager

import numpy as np

from .db import LEGACY_EMBEDDING_PROFILE
from .embedding_compatibility import LEGACY_INPUT, PROFILES, STRUCTURED_INPUT
from .message import Message
from .training_library import TrainingConflict, _identity, _library_exists
from .training_vectors import inspect_vector

_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS embedding_evidence (
           library_id TEXT REFERENCES training_libraries(id), profile TEXT, msg_hash TEXT,
           source_profile TEXT NOT NULL, digest TEXT NOT NULL, input_digest TEXT NOT NULL,
           reference TEXT NOT NULL,
           PRIMARY KEY (library_id, profile, msg_hash)) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS recovered_embeddings (
           library_id TEXT REFERENCES training_libraries(id), profile TEXT, input_digest TEXT,
           vector BLOB NOT NULL, digest TEXT NOT NULL,
           PRIMARY KEY (library_id, profile, input_digest)) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS active_training_profile (
           library_id TEXT PRIMARY KEY REFERENCES training_libraries(id), profile TEXT NOT NULL
       ) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS embedding_recovery_log (
           id INTEGER PRIMARY KEY, library_id TEXT NOT NULL REFERENCES training_libraries(id),
           profile TEXT NOT NULL, action TEXT NOT NULL, details TEXT NOT NULL,
           recorded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""",
)


def _digest(data):
    """Fingerprint exact bytes without storing a second copy."""
    return hashlib.sha256(data).hexdigest()


def _installed(db):
    """Detect optional recovery tables in a pre-recovery registry."""
    return db.execute(
        "SELECT 1 FROM sqlite_schema WHERE name = 'active_training_profile' AND type = 'table'"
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


def _log(db, library, profile, action, details):
    """Keep local audit history even when an approval is revoked."""
    db.execute(
        "INSERT INTO embedding_recovery_log (library_id, profile, action, details) VALUES (?, ?, ?, ?)",
        (library, profile.id, action, json.dumps(details, sort_keys=True)),
    )


def _input(message, profile):
    """Bind generated results to the exact input text and its retained message."""
    text = profile.text(message)
    return text, _digest(text.encode("utf-8"))


def _generated(db, library, profile, digest):
    """Read a complete generated vector for the exact profile and input bytes."""
    row = db.execute(
        "SELECT vector, digest FROM recovered_embeddings WHERE library_id=? AND profile=? AND input_digest=?",
        (library, profile.id, digest),
    ).fetchone()
    if row:
        raw, expected = row
        if _digest(raw) == expected and len(raw) == profile.dimension * 8:
            if np.isfinite(np.frombuffer(raw, dtype="<f8")).all():
                return raw
        raise TrainingConflict("A generated vector failed integrity checks.")
    return None


def _approved(db, library, profile, key, input_digest):
    """Resolve attested bytes from the immutable archive and recheck their fingerprint."""
    row = db.execute(
        """SELECT e.data, a.digest, a.source_profile FROM embedding_evidence a
           JOIN training_embeddings e ON e.library_id=a.library_id AND e.msg_hash=a.msg_hash
             AND e.profile=a.source_profile
           WHERE a.library_id=? AND a.profile=? AND a.msg_hash=? AND a.input_digest=?""",
        (library, profile.id, key, input_digest),
    ).fetchone()
    if row and _digest(row[0]) == row[1] and _source_matches(row[2], profile):
        return _decode(row[0], profile.dimension)
    return None


def _candidate(db, library, profile, key, message):
    """Resolve generated or individually attested training data in one profile."""
    if message.hash() != key:
        raise TrainingConflict("Retained message content failed integrity checks.")
    if not _has_input(message, profile):
        return None
    _, digest = _input(message, profile)
    return _approved(db, library, profile, key, digest) or _generated(db, library, profile, digest)


def _has_input(message, profile):
    """Treat absent legacy bodies as unavailable input."""
    return profile.input_format != LEGACY_INPUT or isinstance(message.body, str)


def active_vector(db, library, profile, key, message):
    """Provide vectors only when the current snapshot explicitly activates the profile."""
    if _installed(db) and db.execute(
        "SELECT 1 FROM active_training_profile WHERE library_id=? AND profile=?", (library, profile.id),
    ).fetchone():
        raw = _candidate(db, library, profile, key, message)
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
            if _library_exists(db):
                row = db.execute(
                    """SELECT id FROM training_libraries WHERE account_id=? AND owner_id=?
                       AND binding=? AND source_digest=?""",
                    (self.account, self.owner, binding, self.snapshot),
                ).fetchone()
                if row:
                    if write:
                        for statement in _SCHEMA:
                            db.execute(statement)
                    yield db, row[0], binding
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
                      incompatible_or_damaged=0, missing=0, active=0, unavailable_input=0)
        pending = set()
        with self._transaction() as (db, library, binding):
            installed = _installed(db)
            active = installed and db.execute(
                "SELECT 1 FROM active_training_profile WHERE library_id=? AND profile=?",
                (library, self.profile.id),
            ).fetchone()
            for key, message, eligible in self._messages(db, library):
                counts["retained"] += 1
                archive = db.execute(
                    "SELECT profile, data FROM training_embeddings WHERE library_id=? AND msg_hash=?",
                    (library, key),
                ).fetchall()
                decodable = [source for source, raw in archive if _decode(raw, self.profile.dimension) is not None]
                counts["decodable"] += bool(decodable)
                compatible = installed and _candidate(db, library, self.profile, key, message) is not None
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
        with self._transaction(write=True) as (db, library, binding):
            if db.execute(
                "SELECT 1 FROM active_training_profile WHERE library_id=? AND profile=?",
                (library, self.profile.id),
            ).fetchone():
                raise TrainingConflict("Deactivate the profile before changing evidence.")
            evidence = load_evidence()
            scope = dict(version=1, owner=self.owner, account=self.account, binding=binding,
                         snapshot=self.snapshot, profile=self.profile.id)
            if not isinstance(evidence, dict) or any(evidence.get(key) != value for key, value in scope.items()):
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
                _, input_digest = _input(message, self.profile)
                db.execute(
                    "INSERT OR REPLACE INTO embedding_evidence VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (library, self.profile.id, key, source, record["sha256"], input_digest, reference),
                )
            _log(db, library, self.profile, "verify", {"reference": reference, "records": records})
        return {"verified": len(records)}

    def activate(self):
        """Validate staged and attested records before selecting a single profile."""
        with self._transaction(write=True) as (db, library, _):
            count = sum(
                _candidate(db, library, self.profile, key, message) is not None
                for key, message, eligible in self._messages(db, library) if eligible
            )
            if not count:
                raise TrainingConflict("There are no verified, eligible vectors for this profile.")
            db.execute("INSERT OR REPLACE INTO active_training_profile VALUES (?, ?)", (library, self.profile.id))
            _log(db, library, self.profile, "activate", {"eligible": count})
        return {"active": count}

    def deactivate(self, *, revoke=False):
        """Deactivate a profile and withdraw its archive attestations without deleting vectors."""
        with self._transaction(write=True) as (db, library, _):
            scope = library, self.profile.id
            db.execute("DELETE FROM active_training_profile WHERE library_id=? AND profile=?", scope)
            if revoke:
                db.execute("DELETE FROM embedding_evidence WHERE library_id=? AND profile=?", scope)
            _log(db, library, self.profile, "revoke" if revoke else "deactivate", {})
        return {"status": "revoked" if revoke else "inactive"}

    def reembed(self, embed, *, limit, batch_size):
        """Commit each complete provider batch and resume from committed inputs."""
        if not 1 <= limit <= 100_000 or not 1 <= batch_size <= 16:
            raise ValueError("Use a limit from 1 to 100000 and a batch size from 1 to 16.")
        completed = 0
        after = ""
        while completed < limit:
            with self._transaction(write=True) as (db, library, _):
                if db.execute(
                    "SELECT 1 FROM active_training_profile WHERE library_id=? AND profile=?",
                    (library, self.profile.id),
                ).fetchone():
                    raise TrainingConflict("Deactivate the profile before adding generated vectors.")
                pending = {}
                for key, message, eligible in self._messages(db, library, after=after):
                    if not eligible or not _has_input(message, self.profile):
                        continue
                    after = key
                    if _candidate(db, library, self.profile, key, message) is None:
                        text, digest = _input(message, self.profile)
                        pending[digest] = text
                        if len(pending) >= min(batch_size, limit - completed):
                            break
                if not pending:
                    break
                try:
                    matrix = self.profile.validate_matrix(embed(self.profile, list(pending.values())), len(pending))
                except Exception:
                    raise ValueError("Embedding batch failed. Previously committed batches remain available.") from None
                rows = []
                for key, vector in zip(pending, matrix, strict=True):
                    raw = vector.tobytes()
                    rows.append((library, self.profile.id, key, raw, _digest(raw)))
                db.executemany("INSERT INTO recovered_embeddings VALUES (?, ?, ?, ?, ?)", rows)
                completed += len(rows)
                _log(db, library, self.profile, "reembed", {"generated": len(rows)})
        return {"generated": completed}


def _active_library(db, owner, account, binding):
    """Check current mailbox scope before consulting active recovery data."""
    if _identity(db, owner, account) != binding or not _installed(db):
        return None
    return db.execute(
        """SELECT l.id, a.profile FROM training_libraries l
           JOIN active_training_profile a ON l.id=a.library_id
           WHERE l.owner_id=? AND l.account_id=? AND l.binding=?""", (owner, account, binding),
    ).fetchone()


def active_training_profile(registry, owner, account, binding):
    """Return the explicitly selected profile for the current mailbox."""
    with registry._connect(read_only=True) as db:
        db.execute("BEGIN")
        active = _active_library(db, owner, account, binding)
        return active[1] if active else None


class EmbeddingService:
    """Resolve indexed content with an offline default and a bounded optional provider."""

    def __init__(self, *, embed=None, allow_provider=False, limit=0):
        """Set a per-instance provider budget that includes attempted requests."""
        if allow_provider and (embed is None or not 1 <= limit <= 100_000):
            raise ValueError("Authorized embedding use requires a provider and a bounded limit.")
        self._embed = embed
        self._remaining = limit if allow_provider else 0

    @staticmethod
    def _resolve(db, owner, account, binding, msg_hash, message, profile):
        """Resolve the active library and check the supplied content identity."""
        active = _active_library(db, owner, account, binding)
        if not active or active[1] != profile or profile not in PROFILES:
            return None
        if message.hash() != msg_hash:
            raise TrainingConflict("The supplied content does not match the message key.")
        stored = db.execute(
            """SELECT from_addr, to_addr, subject, body FROM training_content
               WHERE library_id=? AND msg_hash=?""", (active[0], msg_hash),
        ).fetchone()
        if stored and stored != (message.from_addr, message.to_addr, message.subject, message.body):
            raise TrainingConflict("The content key conflicts with the retained message.")
        return active[0]

    def vector_for(self, *, registry, owner, account, binding, msg_hash, message, profile):
        """Read a compatible active vector for retained or newly indexed content."""
        with registry._connect(read_only=True) as db:
            db.execute("BEGIN")
            library = self._resolve(db, owner, account, binding, msg_hash, message, profile)
            if library:
                raw = _candidate(db, library, PROFILES[profile], msg_hash, message)
                if raw is not None:
                    return np.frombuffer(raw, dtype="<f8")
        return None

    def ensure_embedding(self, *, registry, owner, account, binding, msg_hash, message, profile):
        """Return reused, created or pending for one full decoded message."""
        if not self._remaining:
            vector = self.vector_for(registry=registry, owner=owner, account=account, binding=binding,
                                     msg_hash=msg_hash, message=message, profile=profile)
            return "reused" if vector is not None else "pending"

        with registry._connect() as db:
            # Serialize generation with other workers and mailbox or activation changes.
            db.execute("BEGIN IMMEDIATE")
            library = self._resolve(db, owner, account, binding, msg_hash, message, profile)
            if not library:
                return "pending"
            selected = PROFILES[profile]
            if _candidate(db, library, selected, msg_hash, message) is not None:
                return "reused"
            if not self._remaining or not _has_input(message, selected):
                return "pending"
            text, digest = _input(message, selected)
            self._remaining -= 1
            try:
                raw = selected.validate_matrix(self._embed(selected, [text]), 1)[0].tobytes()
            except Exception:
                return "pending"
            db.execute("INSERT INTO recovered_embeddings VALUES (?, ?, ?, ?, ?)",
                       (library, selected.id, digest, raw, _digest(raw)))
            _log(db, library, selected, "index", {"generated": 1})
            return "created"


def _provider(key_file):
    """Build a lazy canonical OpenAI transport with explicit credential input."""
    from .account_configuration import _read_embedding_key

    def embed(profile, texts):
        from openai import DefaultHttpxClient, OpenAI

        with OpenAI(api_key=_read_embedding_key(key_file), base_url=profile.endpoint, max_retries=0,
                    timeout=30, http_client=DefaultHttpxClient(trust_env=False, follow_redirects=False)) as client:
            response = client.embeddings.create(model=profile.model, input=texts)
            items = sorted(response.data, key=lambda item: item.index)
            if response.model != profile.model or [item.index for item in items] != list(range(len(texts))):
                raise ValueError("The provider did not return the selected model and batch.")
            return [item.embedding for item in items]

    return embed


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
    recovery = EmbeddingRecovery(registry, args.owner, args.account, args.snapshot, args.profile)
    action = args.recovery_action
    if action == "verify":
        return recovery.verify(lambda: _load_evidence(args.evidence))
    if action == "reembed":
        if not args.allow_provider:
            raise ValueError("Explicit provider authorization is required.")
        return recovery.reembed(_provider(args.key_file), limit=args.limit, batch_size=args.batch_size)
    if action == "assess":
        return recovery.assess()
    if action == "activate":
        return recovery.activate()
    return recovery.deactivate(revoke=action == "revoke")
