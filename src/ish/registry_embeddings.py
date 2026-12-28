"""Verify and generate registry embeddings within one bound mailbox."""

import hashlib
import json
from threading import Lock
from typing import NamedTuple
from uuid import uuid4

import numpy as np

from . import provider_budget
from .account_configuration import (
    IMPORT_RECEIPT_IDENTITY, AccountConfigurationService, ConfigurationError, CredentialProvider,
    _read_embedding_key, embedding_identity,
)
from .account_mailbox import mailbox_binding
from .embedding_compatibility import PROFILES, embedding_input, has_embedding_input
from .embedding_tokens import MAX_INPUT_TOKENS, input_token_bound
from .embedding_upgrade import held_inputs, resolve_hold
from .index_library import decode_stored_message, encode_index_content, matches_index_content_key, scoped_id
from .message_library import retained_examples
from .provider_budget import ProviderCall, ProviderRejected, ProviderResponse
from .training_library import TrainingConflict, _identity, retained_library

_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS training_embedding_scopes (
           id TEXT PRIMARY KEY NOT NULL, owner_id TEXT NOT NULL REFERENCES owners(id),
           account_id TEXT NOT NULL REFERENCES accounts(id), binding TEXT NOT NULL,
           active_profile TEXT, generation INTEGER NOT NULL DEFAULT 0,
           upgrade_hold INTEGER NOT NULL DEFAULT 0, discovery_after TEXT,
           discovery_complete INTEGER NOT NULL DEFAULT 0, UNIQUE (owner_id, account_id, binding))""",
    """CREATE TABLE IF NOT EXISTS generated_training_vectors (
           scope_id TEXT REFERENCES training_embedding_scopes(id), profile TEXT, input_digest TEXT,
           vector BLOB NOT NULL, digest TEXT NOT NULL,
           PRIMARY KEY (scope_id, profile, input_digest)) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS embedding_claims (
           scope_id TEXT REFERENCES training_embedding_scopes(id), profile TEXT, input_digest TEXT,
           token TEXT NOT NULL, claimed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
           PRIMARY KEY (scope_id, profile, input_digest)) WITHOUT ROWID""",
)


class Selection(NamedTuple):
    """The account's current embedding profile and publication fence."""

    id: str
    profile: str | None
    generation: int
    held: bool


def _digest(data):
    """Fingerprint exact bytes."""
    return hashlib.sha256(data).hexdigest()


def selection_in_scope(db, owner, account, binding, *, create=False):
    """Read or initialize one profile scope in the caller's transaction."""
    if create:
        for statement in _SCHEMA:
            db.execute(statement)
        db.execute(
            """INSERT INTO training_embedding_scopes (id, owner_id, account_id, binding)
               VALUES (?, ?, ?, ?) ON CONFLICT (owner_id, account_id, binding) DO NOTHING""",
            (str(uuid4()), owner, account, binding),
        )
    if db.execute("SELECT 1 FROM sqlite_schema WHERE name='training_embedding_scopes'").fetchone():
        row = db.execute(
            """SELECT id, active_profile, generation, upgrade_hold FROM training_embedding_scopes
               WHERE owner_id=? AND account_id=? AND binding=?""", (owner, account, binding),
        ).fetchone()
        if row:
            return Selection(*row)
    return None


def current_training_binding(registry, owner, account):
    """Report the mailbox binding without opening credentials."""
    with registry._connect(read_only=True) as db:
        return _identity(db, owner, account)


def set_profile(db, selection, profile):
    """Advance the model and index fence when the active profile changes."""
    db.execute(
        """UPDATE training_embedding_scopes SET active_profile=?, generation=generation+1,
           discovery_after=NULL, discovery_complete=0 WHERE id=?""",
        (profile, selection.id),
    )


def activate_new_messages(registry, owner, account, binding, profile):
    """Select the first profile without granting provider or MOVE permission."""
    if profile not in PROFILES:
        raise ValueError("Select an existing embedding profile.")
    registry.check_schema()
    with AccountConfigurationService(registry).write_lock(owner, account), registry._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        if _identity(db, owner, account) != binding:
            raise TrainingConflict("The mailbox binding changed.")
        selection = selection_in_scope(db, owner, account, binding, create=True)
        if selection.held or selection.profile not in (None, profile):
            raise TrainingConflict("Resolve the upgrade hold or publish a replacement model first.")
        if selection.profile is None:
            set_profile(db, selection, profile)
        return {"profile": profile, "generation": selection.generation + int(selection.profile is None)}


def training_profile_selection(registry, owner, account, binding):
    """Return the usable profile and generation for indexing."""
    with registry._connect(read_only=True) as db:
        db.execute("BEGIN")
        selection = selection_in_scope(db, owner, account, binding)
        if _identity(db, owner, account) == binding and selection and selection.profile and not selection.held:
            return selection.profile, selection.generation
    return None


def update_embeddings(registry, owner, account, binding, action, *, profile=None, kept=(), discarded=()):
    """Rebuild, acknowledge charges or resolve an upgrade hold on one mailbox."""
    with AccountConfigurationService(registry).write_lock(owner, account), registry._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        if _identity(db, owner, account) != binding:
            raise TrainingConflict("The mailbox binding changed.")
        scope = selection_in_scope(db, owner, account, binding)
        if not scope:
            raise TrainingConflict("Select an embedding profile for this mailbox first.")
        if action == "review-upgrade":
            return {"held_inputs": [f"{p}:{d}" for p, d in sorted(held_inputs(db, scope.id))] if scope.held else []}
        if action == "resolve-upgrade" and scope.held:
            dispositions = [{tuple(value.rsplit(":", 1)) for value in arguments}
                            for arguments in (kept, discarded)]
            for entry in dispositions[0]:
                if (len(entry) != 2 or entry[0] not in PROFILES
                        or _verified(_cached_row(db, scope.id, PROFILES[entry[0]], entry[1]), PROFILES[entry[0]]) is None):
                    raise TrainingConflict("A retained generated vector failed verification.")
            resolve_hold(db, scope.id, *dispositions)
            return {"status": "resolved"}
        if action == "acknowledge-uncertain" and profile in PROFILES:
            count = db.execute("DELETE FROM embedding_claims WHERE scope_id=? AND profile=?",
                               (scope.id, profile)).rowcount
            return {"released": count}
        if action == "rebuild" and not scope.held and scope.profile:
            if profile is not None and (profile not in PROFILES or profile != scope.profile):
                raise TrainingConflict("Rebuild applies only to the active profile.")
            count = db.execute("DELETE FROM generated_training_vectors WHERE scope_id=? AND profile=?",
                               (scope.id, scope.profile)).rowcount
            set_profile(db, scope, scope.profile)
            return {"invalidated": count}
        raise TrainingConflict("This operation is unavailable for the current embedding profile or upgrade state.")


def _cached_row(db, scope, profile, digest):
    """Read the exact cache entry for this profile and formatted input."""
    return db.execute(
        """SELECT vector, digest FROM generated_training_vectors
           WHERE scope_id=? AND profile=? AND input_digest=?""", (scope, profile.id, digest),
    ).fetchone()


def _verified(row, profile):
    """Validate persisted bytes by encoding, dimensions, checksum and finiteness."""
    if row:
        raw, expected = row
        if (type(raw) is bytes and len(raw) == profile.dimension * 8 and _digest(raw) == expected
                and np.isfinite(np.frombuffer(raw, dtype="<f8")).all()):
            return raw
    return None


def cached_vector(db, selection, profile, message):
    """Read a verified vector without scheduling or sending any work."""
    if selection and not selection.held and selection.profile == profile.id and has_embedding_input(message, profile):
        _, digest = embedding_input(message, profile)
        return _verified(_cached_row(db, selection.id, profile, digest), profile)
    return None


def _send_request(call, profile, texts):
    """Send an already claimed batch without holding a registry transaction."""
    headers = {}
    try:
        response = call(profile, texts)
        if isinstance(response, ProviderResponse):
            headers, response = response.headers, response.vectors
        return profile.validate_matrix(response, len(texts)), headers, None
    except ProviderRejected as exc:
        return None, exc.headers, exc.code
    except Exception:
        return None, headers, "embedding_request_uncertain"


def _settle(db, scope, profile, token, call, lease, headers, issue):
    """Record the provider limit and release only this batch's rejected claims."""
    if lease:
        provider_budget.finish(db, lease, call.credential, headers, issue)
    if issue is not None and issue != "embedding_request_uncertain":
        db.execute("DELETE FROM embedding_claims WHERE scope_id=? AND profile=? AND token=?",
                   (scope, profile.id, token))


class EmbeddingService:
    """Reuse and fill one cache behind a bounded, explicitly authorized sender."""

    def __init__(self, *, embed=None, prepare=None, allow_provider=False, limit=0, batch_outcomes=None):
        """Limit paid attempts even when several batches use the same service."""
        if allow_provider and ((embed is None) == (prepare is None) or not 1 <= limit <= 100_000):
            raise ValueError("Authorized embedding use requires a provider and a bounded limit.")
        self._embed = embed
        self._prepare = prepare
        self._remaining = limit if allow_provider else 0
        self._budget_lock = Lock()
        self._batch_outcomes = batch_outcomes

    def fill(self, registry, owner, account, binding, profile, source, after, size):
        """Fill one explicit page of stored inputs, even for an unpublished profile."""
        if source not in ("indexed", "history") or profile not in PROFILES or not 1 <= size <= 20:
            raise ValueError("Select an existing profile, source and a bounded fill size.")
        with registry._connect(read_only=True) as db:
            db.execute("BEGIN")
            context = self._context(db, registry, owner, account, binding, profile, None, candidate=True)
            if context is None:
                raise TrainingConflict("Select a profile for the current unblocked mailbox first.")
            scope, index, _ = context
            if source == "history":
                expected = retained_library(db, owner, account, binding)

                def history_source(db, index):
                    """Read the same scoped history page when permission is rechecked."""
                    if retained_library(db, owner, account, binding) != expected or expected is None:
                        return {}
                    rows = {}

                    def report_gap(key):
                        """Keep the original cursor position for an unavailable input."""
                        rows[key] = None

                    for row in retained_examples(db, index, expected, after=after, limit=size, on_invalid=report_gap):
                        rows[row.key] = row.message
                    return rows

                page = history_source(db, index)
            else:
                history_source = None
                page = {} if index is None else {
                    key: decode_stored_message(key, payload) for key, payload in db.execute(
                        """SELECT c.hash, c.payload FROM index_content c WHERE c.scope=? AND c.hash>?
                           AND EXISTS (SELECT 1 FROM index_observations o WHERE o.scope=c.scope AND o.hash=c.hash)
                           ORDER BY c.hash LIMIT ?""", (index, after, size),
                    )
                }
        candidates = [(key, message, 2) for key, message in page.items() if message is not None]
        results, issues = self._ensure(registry, owner, account, binding, profile, candidates, scope.generation,
                                       replacement=True, history_source=history_source)
        if any(message is None or not has_embedding_input(message, PROFILES[profile]) for message in page.values()):
            issues.add("embedding_input_unavailable")
        return {"created": sum(result == "created" for result in results.values()),
                "reused": sum(result == "reused" for result in results.values()),
                "pending": len(page) - len(results), "issues": sorted(issues),
                "next_after": max(page) if len(page) == size else None}

    @staticmethod
    def _inspect(db, scope, index, profile, candidates, history, *, report_claims, token=None):
        """Verify provenance before using the exact formatted input as a cache key."""
        indexed = {}
        if history is None and index is not None and candidates:
            keys = tuple(row[0] for row in candidates)
            placeholders = ",".join("?" for _ in keys)
            indexed = dict(db.execute(
                f"""SELECT c.hash, c.payload FROM index_content c WHERE c.scope=? AND c.hash IN ({placeholders})
                   AND EXISTS (SELECT 1 FROM index_observations o WHERE o.scope=c.scope AND o.hash=c.hash)""",
                (index, *keys),
            ))
        groups, reused, misses, issues = {}, {}, {}, set()
        for key, message, priority in candidates:
            if history is not None:
                verified = history.get(key) == message
            else:
                verified = indexed.get(key) == encode_index_content(message) and matches_index_content_key(key, message)
            if not verified:
                issues.add("embedding_cache_invalid")
            elif has_embedding_input(message, profile):
                text, digest = embedding_input(message, profile)
                groups.setdefault(digest, []).append((key, message, priority, text))

        for digest, group in groups.items():
            text = group[0][3]
            if any(row[3] != text for row in group):
                issues.add("embedding_cache_invalid")
                continue
            row = _cached_row(db, scope.id, profile, digest)
            if _verified(row, profile) is not None:
                reused.update((key, "reused") for key, *_ in group)
            else:
                claim = db.execute(
                    "SELECT token FROM embedding_claims WHERE scope_id=? AND profile=? AND input_digest=?",
                    (scope.id, profile.id, digest),
                ).fetchone()
                requested_claim = (token,) if token is not None else None
                if claim == requested_claim:
                    misses[digest] = group, row
                elif report_claims:
                    issues.add("embedding_request_uncertain")
        return reused, misses, issues

    @staticmethod
    def _context(db, registry, owner, account, binding, profile, generation, *, candidate):
        """Bind requests to the current account, configuration and activation."""
        index, snapshot = scoped_id(db, registry, owner, account)
        if mailbox_binding(snapshot.values) != binding:
            return None
        scope = selection_in_scope(db, owner, account, binding)
        if (not scope or scope.held or not scope.profile or (not candidate and scope.profile != profile)
                or (generation is not None and scope.generation != generation)):
            return None
        return scope, index, snapshot

    def inspect_indexed(self, db, registry, owner, account, binding, profile, generation, candidates):
        """Read verified completion hints without reserving any provider capacity."""
        context = self._context(db, registry, owner, account, binding, profile.id, generation, candidate=False)
        if context is None:
            return {}, set()
        scope, index, _ = context
        reused, _, issues = self._inspect(db, scope, index, profile, candidates, None, report_claims=False)
        return reused, issues

    def ensure_embeddings(self, *, registry, owner, account, binding, profile, candidates, generation=None):
        """Use ordinary indexing authorization only for real indexed observations."""
        return self._ensure(registry, owner, account, binding, profile, candidates, generation)

    def _ensure(self, registry, owner, account, binding, profile, candidates, generation, *,
                replacement=False, history_source=None):
        """Inspect, claim and settle one bounded batch under its source authorization."""
        if profile not in PROFILES:
            return {}, set()
        account_key = owner, account, binding
        profile = PROFILES[profile]
        with registry._connect(read_only=True) as db:
            db.execute("BEGIN")
            context = self._context(db, registry, *account_key, profile.id, generation, candidate=replacement)
            if context is None:
                return {}, set()
            scope, index, _ = context
            history = history_source(db, index) if history_source is not None else None
            reused, misses, issues = self._inspect(
                db, scope, index, profile, candidates, history, report_claims=bool(self._remaining),
            )
        if not misses or not self._remaining:
            return reused, issues
        bounds = {digest: input_token_bound(profile.model, group[0][3]) for digest, (group, _) in misses.items()}
        candidates = [row[:3] for group, _ in misses.values() for row in group]
        try:
            with AccountConfigurationService(registry).write_lock(owner, account):
                created, claim_issues = self._generate_batch(
                    registry, account_key, profile, context, candidates, bounds, history_source, replacement,
                )
        except ConfigurationError as exc:
            if exc.code != "configuration_busy":
                raise
            return reused, issues
        return reused | created, issues | claim_issues

    def _generate_batch(self, registry, account_key, profile, context, candidates, bounds, history_source, replacement):
        """Persist the claims before the call and accept only the matching result."""
        owner, account, _ = account_key
        scope, index, _ = context
        with registry._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if self._context(db, registry, *account_key, profile.id, scope.generation, candidate=replacement) != context:
                return {}, set()
            history = history_source(db, index) if history_source is not None else None
            reused, misses, issues = self._inspect(db, scope, index, profile, candidates, history, report_claims=True)
            if not misses:
                return reused, issues
            with self._budget_lock:
                if not self._remaining:
                    return reused, issues
                call = self._prepare(db, owner, account, profile) if self._prepare else self._embed
                pending, total, issue = self._choose(db, call, misses, bounds)
                if issue:
                    issues.add(issue)
                if not pending:
                    if issue and self._batch_outcomes is not None:
                        self._batch_outcomes[f"local:{issue}"] += 1
                    return reused, issues
                token = str(uuid4())
                db.executemany("INSERT INTO embedding_claims (scope_id, profile, input_digest, token) VALUES (?, ?, ?, ?)",
                               ((scope.id, profile.id, digest, token) for digest in pending))
                lease = provider_budget.reserve(db, total) if isinstance(call, ProviderCall) else None
                self._remaining -= len(pending)
        texts = [group[0][3] for group, _ in pending.values()]
        matrix, headers, issue = _send_request(call, profile, texts)
        if self._batch_outcomes is not None:
            self._batch_outcomes[issue or "response_ok"] += 1
        with registry._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            _settle(db, scope.id, profile, token, call, lease, headers, issue)
            if issue:
                return reused, issues | {issue}
            if self._context(db, registry, *account_key, profile.id, scope.generation, candidate=replacement) != context:
                return reused, issues | {"embedding_request_uncertain"}
            history = history_source(db, index) if history_source is not None else None
            claimed = [row[:3] for group, _ in pending.values() for row in group]
            _, current, _ = self._inspect(db, scope, index, profile, claimed, history, report_claims=True, token=token)
            if current != pending:
                return reused, issues | {"embedding_request_uncertain"}
            self._finish(db, scope, profile, token, pending, matrix)
        return reused | {
            key: "created" if position == 0 else "reused"
            for group, _ in pending.values() for position, (key, *_) in enumerate(group)
        }, issues

    def _choose(self, db, call, misses, bounds):
        """Keep arrival priority, existing batching limits and the background reserve."""
        choices = [(min(row[2] for row in group), digest) for digest, (group, _) in misses.items()
                   if 1 <= bounds[digest] <= MAX_INPUT_TOKENS]
        choices.sort(key=lambda item: item[0])
        issue = "embedding_input_too_large" if len(choices) < len(misses) else None
        if not choices:
            return {}, 0, issue
        fresh = choices[0][0] == 0
        rated = isinstance(call, ProviderCall)
        capacity, blocked = provider_budget.capacity(db, call.credential, fresh=fresh) if rated else (64_000, None)
        if blocked:
            return {}, 0, blocked
        background = provider_budget.capacity(db, call.credential, fresh=False)[0] if rated and fresh else capacity
        limit = 20 if len(choices) <= 20 else 32 if len(choices) <= 48 else 64
        pending, total = {}, 0
        for priority, digest in choices:
            count = bounds[digest]
            if total + count > capacity or (priority > 0 and count > background):
                continue
            pending[digest] = misses[digest]
            total += count
            if priority > 0:
                background -= count
            if len(pending) >= min(limit, self._remaining):
                break
        return pending, total, issue or (None if pending else "embedding_rate_wait")

    @staticmethod
    def _finish(db, scope, profile, token, pending, matrix):
        """Store the rechecked batch and release only its own claims."""
        for digest, vector in zip(pending, matrix, strict=True):
            raw = vector.tobytes()
            db.execute(
                """INSERT INTO generated_training_vectors VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT (scope_id, profile, input_digest) DO UPDATE
                   SET vector=excluded.vector, digest=excluded.digest""",
                (scope.id, profile.id, digest, raw, _digest(raw)),
            )
        db.execute("DELETE FROM embedding_claims WHERE scope_id=? AND profile=? AND token=?",
                   (scope.id, profile.id, token))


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
