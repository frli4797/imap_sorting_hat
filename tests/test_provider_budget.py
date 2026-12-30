"""Offline behavior checks for batched embeddings and persistent provider limits."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import pickle
import sqlite3
from threading import Event

import numpy as np
import pytest

from ish import account_registry, provider_budget
from ish.account_mailbox import mailbox_binding
from ish.account_configuration import AccountConfigurationService
from ish.account_registry import AccountRegistry
from ish.index_library import initialize_library, scoped_id, store_observation
from ish.message import Message
from ish.provider_budget import ProviderCall, ProviderRejected, ProviderResponse
from ish.registry_embeddings import (
    EmbeddingService, activate_new_messages, training_profile_selection, update_embeddings,
)

from test_account_indexing import register_index_account, restore_old_queue_schema

PROFILE = "openai/body-only-8192/text-embedding-3-small/v1"


@pytest.fixture
def clock(monkeypatch):
    """Control cooldown and lease expiry without sleeping."""
    now = [1000.0]
    monkeypatch.setattr(provider_budget.time, "time", lambda: now[0])
    monkeypatch.setattr(provider_budget.random, "uniform", lambda start, end: end)
    return now


def activate(registry, owner, account, profile=PROFILE):
    """Activate a fresh isolated profile for a synthetic account."""
    binding = mailbox_binding(AccountConfigurationService(registry).resolve(owner, account).values)
    activate_new_messages(registry, owner, account, binding, profile)
    return dict(registry=registry, owner=owner, account=account, binding=binding, profile=profile)


class IndexedCandidates(EmbeddingService):
    """Provide real synthetic observations for provider scheduler fixtures."""

    def ensure_embeddings(self, *, registry, owner, account, candidates, **options):
        with registry._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            initialize_library(db)
            scope, snapshot = scoped_id(db, registry, owner, account, create=True)
            db.execute("""INSERT OR IGNORE INTO index_folders (scope, name, revision, eligible, listed)
                          VALUES (?, 'fixture', ?, 0, 0)""",
                       (scope, snapshot.revision))
            uid, = db.execute("SELECT COALESCE(MAX(uid), 0) FROM index_observations WHERE scope=?", (scope,)).fetchone()
            for key, message, _ in candidates:
                exists = db.execute("SELECT 1 FROM index_observations WHERE scope=? AND hash=?", (scope, key)).fetchone()
                if exists is None:
                    uid += 1
                    assert store_observation(db, scope, "fixture", 1, uid, message, 0)[0] == key
        return super().ensure_embeddings(registry=registry, owner=owner, account=account,
                                         candidates=candidates, **options)


def service(send, *, credential="synthetic", limit=64, batch_outcomes=None):
    """Use the production scheduler with a fake provider."""
    return IndexedCandidates(prepare=lambda *_: ProviderCall(credential, send), allow_provider=True, limit=limit,
                             batch_outcomes=batch_outcomes)


def candidate(subject, body, priority=2):
    """Make a stable content key while allowing multiple messages per exact provider input."""
    message = Message(None, "sender", None, subject, body)
    return message.hash(), message, priority


def vectors(profile, texts):
    """Provide deterministic vectors for the exact response dimensions."""
    return [[0.125] * profile.dimension for _ in texts]


def test_batch_deduplicates_before_claiming_and_prioritizes_arrival(tmp_path, monkeypatch):
    registry, account = register_index_account(tmp_path, monkeypatch)
    scope = activate(registry, "owner", account)
    calls = []

    def embed(profile, texts):
        calls.append(texts)
        with registry._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            assert db.execute("SELECT COUNT(*) FROM embedding_claims").fetchone() == (len(texts),)
        return vectors(profile, texts)

    old = candidate("old", "historical")
    correction = candidate("correction", "corrected", 1)
    first, duplicate = candidate("first", "arrival", 0), candidate("second", "arrival", 0)
    arguments = dict(scope, candidates=[old, correction, first, duplicate])
    completed, issues = service(embed).ensure_embeddings(**arguments)
    assert completed == {old[0]: "created", correction[0]: "created", first[0]: "created", duplicate[0]: "reused"}
    assert not issues and calls == [["arrival", "corrected", "historical"]]
    completed, issues = service(lambda *_: pytest.fail("warm cache made a request")).ensure_embeddings(**arguments)
    assert set(completed.values()) == {"reused"} and not issues


def test_rate_reserve_and_token_bound_across_accounts(tmp_path, monkeypatch, clock):
    registry, account = register_index_account(tmp_path, monkeypatch)
    _, other = register_index_account(tmp_path, monkeypatch, owner="other", username="other@example.test")
    first = activate(registry, "owner", account)
    second = activate(registry, "other", other)

    def limited(profile, texts):
        return ProviderResponse(vectors(profile, texts), {
            "x-ratelimit-remaining-requests": "1", "x-ratelimit-reset-requests": "1m",
            "x-ratelimit-remaining-tokens": "10", "x-ratelimit-reset-tokens": "45s",
        })

    assert service(limited).ensure_embeddings(**first, candidates=[candidate("old", "abcd")])[0]
    blocked = service(lambda *_: pytest.fail("used reserved capacity"), credential="different")
    assert blocked.ensure_embeddings(**second, candidates=[candidate("other", "old")]) == (
        {}, {"embedding_rate_wait"},
    )
    requested = []

    def embed(profile, texts):
        requested.extend(texts)
        return vectors(profile, texts)

    inputs = [candidate("too many bytes", "\u0378" * 8192, 0), candidate("fit", "a" * 10, 0),
              candidate("defer", "b" * 11, 0)]
    completed, issues = service(embed, credential="different").ensure_embeddings(**second, candidates=inputs)
    assert completed == {inputs[1][0]: "created"}
    assert issues == {"embedding_input_too_large"} and requested == ["a" * 10]
    clock[0] += 60
    assert service(embed).ensure_embeddings(**second, candidates=inputs[2:])[0] == {inputs[2][0]: "created"}


def test_damaged_generated_vector_is_repaired_once(tmp_path, monkeypatch):
    registry, account = register_index_account(tmp_path, monkeypatch)
    scope = activate(registry, "owner", account)
    item = candidate("arrival", "new", 0)
    sends = []

    def embed(profile, texts):
        sends.extend(texts)
        return vectors(profile, texts)

    assert service(embed).ensure_embeddings(**scope, candidates=[item]) == ({item[0]: "created"}, set())
    with registry._connect() as db:
        db.execute("UPDATE generated_training_vectors SET vector=?", (b"damaged",))

    scope["registry"] = AccountRegistry(registry.path)
    assert service(embed).ensure_embeddings(**scope, candidates=[item]) == ({item[0]: "created"}, set())
    assert service(embed).ensure_embeddings(**scope, candidates=[item]) == ({item[0]: "reused"}, set())
    assert sends == ["new", "new"]


def test_stale_repair_response_cannot_overwrite_a_new_hit_or_claim(tmp_path, monkeypatch):
    registry, account = register_index_account(tmp_path, monkeypatch)
    scope = activate(registry, "owner", account)
    item = candidate("arrival", "new", 0)
    assert service(vectors).ensure_embeddings(**scope, candidates=[item])[0]
    with registry._connect() as db:
        db.execute("UPDATE generated_training_vectors SET vector=?", (b"damaged",))

    def raced(profile, texts):
        healthy = np.full(profile.dimension, 0.75, dtype="<f8").tobytes()
        with registry._connect() as db:
            db.execute("UPDATE generated_training_vectors SET vector=?, digest=?",
                       (healthy, hashlib.sha256(healthy).hexdigest()))
            db.execute("UPDATE embedding_claims SET token='newer-claim'")
        return vectors(profile, texts)

    assert service(raced).ensure_embeddings(**scope, candidates=[item]) == ({}, {"embedding_request_uncertain"})
    assert service(lambda *_: pytest.fail("billed again")).ensure_embeddings(**scope, candidates=[item]) == (
        {item[0]: "reused"}, set(),
    )
    with registry._connect(read_only=True) as db:
        raw, = db.execute("SELECT vector FROM generated_training_vectors").fetchone()
        assert np.all(np.frombuffer(raw, dtype="<f8") == 0.75)
        assert db.execute("SELECT token FROM embedding_claims").fetchall() == [("newer-claim",)]


@pytest.mark.parametrize("with_priority", [False, True])
def test_upgrade_holds_only_a_mixed_mailbox_and_resets_completions_once(tmp_path, monkeypatch, with_priority):
    registry, account = register_index_account(tmp_path, monkeypatch)
    _, other = register_index_account(tmp_path, monkeypatch, owner="other", username="other@example.test")
    mixed = activate(registry, "owner", account)
    ordinary = activate(registry, "other", other)
    inputs = [candidate("disputed", "old"), candidate("valid sibling", "valid"), candidate("already done", "done")]
    assert service(vectors).ensure_embeddings(**mixed, candidates=inputs)[0]
    assert service(vectors).ensure_embeddings(**ordinary, candidates=inputs)[0]
    disputed = hashlib.sha256(b"old").hexdigest()
    with registry._connect() as db:
        restore_old_queue_schema(db, version=7, with_priority=with_priority)
        db.execute("CREATE TABLE training_libraries (id, owner_id, account_id, binding)")
        db.execute("INSERT INTO training_libraries VALUES ('mixed', 'owner', ?, ?)", (account, mixed["binding"]))
        db.execute("CREATE TABLE archive_embedding_attestations (library_id, profile, input_digest)")
        db.execute("INSERT INTO archive_embedding_attestations VALUES ('mixed', ?, ?)", (PROFILE, disputed))
        db.execute("""INSERT INTO embedding_claims (scope_id, profile, input_digest, token)
                      SELECT id, active_profile, ?, 'unresolved' FROM training_embedding_scopes WHERE account_id=?""",
                   (disputed, account))
        db.execute("""INSERT INTO index_embeddings
                      SELECT scope, hash, ?, 1, CASE WHEN hash=? THEN 100 WHEN hash=? THEN 300 ELSE 200 END, hash=? FROM index_content""",
                   (PROFILE, inputs[1][0], inputs[2][0], inputs[2][0]))
        if with_priority:
            db.execute("""INSERT INTO index_embedding_priority (scope, hash, priority)
                      SELECT scope, hash, 0 FROM index_content WHERE hash=?""", (inputs[2][0],))

    migration = account_registry.migrate_discovery
    with monkeypatch.context() as patch:
        def interrupted(db):
            migration(db)
            raise RuntimeError("interrupted upgrade")

        patch.setattr(account_registry, "migrate_discovery", interrupted)
        with pytest.raises(RuntimeError, match="interrupted"):
            registry.check_schema()
    with registry._connect(read_only=True) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (7,)
        assert db.execute("SELECT COUNT(*) FROM index_embeddings").fetchone() == (6,)

    registry.check_schema()
    warm = service(lambda *_: pytest.fail("upgrade billed provider"))
    assert not warm.ensure_embeddings(**mixed, candidates=inputs)[0]
    assert set(warm.ensure_embeddings(**ordinary, candidates=inputs)[0].values()) == {"reused"}
    held = update_embeddings(registry, "owner", account, mixed["binding"], "review-upgrade")["held_inputs"]
    assert held == [f"{PROFILE}:{disputed}"]
    update_embeddings(registry, "owner", account, mixed["binding"], "resolve-upgrade", discarded=held)
    with registry._connect(read_only=True) as db:
        assert db.execute("SELECT 1 FROM sqlite_schema WHERE name='index_embeddings'").fetchone() is None
        queue = db.execute("SELECT scope, hash, priority, turn FROM index_embedding_priority ORDER BY scope, turn").fetchall()
        expected = [inputs[1][0], inputs[0][0]]
        if with_priority:
            expected.append(inputs[2][0])
        assert len(queue) == 2 * len(expected)
        assert [(row[1], row[2:]) for row in queue[:len(expected)]] == [
            (key, (2, i)) for i, key in enumerate(expected, 1)
        ]
    registry.check_schema()
    assert warm.ensure_embeddings(**mixed, candidates=inputs) == (
        {item[0]: "reused" for item in inputs[1:]}, {"embedding_request_uncertain"},
    )
    with registry._connect(read_only=True) as db:
        assert db.execute("SELECT scope, hash, priority, turn FROM index_embedding_priority ORDER BY scope, turn").fetchall() == queue
        assert db.execute("SELECT token FROM embedding_claims").fetchall() == [("unresolved",)]


def test_indexed_only_v7_registry_reopens_without_an_archive_library(tmp_path, monkeypatch):
    registry, account = register_index_account(tmp_path, monkeypatch)
    scope = activate(registry, "owner", account)
    item = candidate("cached", "warm")
    assert service(vectors).ensure_embeddings(**scope, candidates=[item])[0]
    with registry._connect() as db:
        db.execute("ALTER TABLE training_embedding_scopes DROP COLUMN upgrade_hold")
        db.execute("CREATE TABLE archive_embedding_attestations (library_id, profile, input_digest)")
        db.execute("ALTER TABLE sorting_dispatches DROP COLUMN message_id_fingerprint")
        db.execute("PRAGMA user_version=7")
    registry.check_schema()
    registry.check_schema()
    assert service(lambda *_: pytest.fail("upgrade billed provider")).ensure_embeddings(**scope, candidates=[item]) == (
        {item[0]: "reused"}, set(),
    )


@pytest.mark.parametrize("converted", [False, True])
def test_history_fill_shares_cache_and_requires_separate_permission(tmp_path, monkeypatch, converted):
    from ish.message_library import message_library
    from history_fixtures import DESTINATIONS, LEGACY_SCHEMA, converter_module, existing_history

    registry, account = register_index_account(tmp_path, monkeypatch)
    scope = activate(registry, "owner", account)
    shared = candidate("shared", "indexed and retained")
    history = candidate("retained", "only in history")
    if converted:
        source = tmp_path / "cache.sqlite"
        with sqlite3.connect(source) as db:
            db.executescript(LEGACY_SCHEMA)
            for uid, (key, message, _) in enumerate((shared, history), 1):
                db.execute("INSERT INTO messages_content VALUES (?, ?, ?, ?, ?)",
                           (key, message.from_addr, message.to_addr, message.subject, message.body))
                db.execute("INSERT INTO folder_messages VALUES (?, ?, ?)", (DESTINATIONS[0], uid, key))
                db.execute("INSERT INTO embeddings VALUES (?, ?)", (key, pickle.dumps([0.75] * 1536)))
        source.chmod(0o600)
        convert = converter_module().convert_history
        arguments = dict(host="imap.example.test", username="mail@example.test", destinations=DESTINATIONS)
        assert convert(registry, "owner", account, source, **arguments)["status"] == "imported"
    else:
        existing_history(registry, "owner", account, scope["binding"],
                         [(shared[1], DESTINATIONS[0]), (history[1], DESTINATIONS[0])])
    sends = []

    def send(profile, texts):
        sends.append(texts)
        return vectors(profile, texts)

    ordinary = service(send)
    assert ordinary.ensure_embeddings(**scope, candidates=[shared])[0] == {shared[0]: "created"}
    paid = EmbeddingService(embed=send, allow_provider=True, limit=2)
    assert paid.ensure_embeddings(**scope, candidates=[history]) == ({}, {"embedding_cache_invalid"})
    assert sends == [[shared[1].body]]

    def fill():
        return EmbeddingService(embed=send, allow_provider=True, limit=2).fill(
            scope["registry"], "owner", account, scope["binding"], PROFILE, "history", "", 2,
        )

    result = fill()
    assert (result["created"], result["reused"], result["pending"]) == (1, 1, 0)
    assert sends == [[shared[1].body], [history[1].body]]
    with registry._connect() as db:
        db.execute("UPDATE training_labels SET folder=? WHERE msg_hash=?", (DESTINATIONS[1], history[0]))
    scope["registry"] = AccountRegistry(registry.path)
    if converted:
        assert convert(scope["registry"], "owner", account, source, **arguments)["status"] == "unchanged"
    assert fill()["reused"] == 2 and len(sends) == 2
    preserved = list(message_library(registry, "owner", account))
    assert update_embeddings(registry, "owner", account, scope["binding"], "rebuild") == {"invalidated": 2}
    assert fill()["created"] == 2 and len(sends) == 3
    assert list(message_library(registry, "owner", account)) == preserved
    with registry._connect() as db:
        if converted:
            db.execute("UPDATE index_content SET payload=json_set(payload, '$[3]', 'damaged history') WHERE hash=?",
                       (history[0],))
        else:
            db.execute("UPDATE training_content SET body='damaged history' WHERE msg_hash=?", (history[0],))
    result = fill()
    assert (result["created"], result["reused"], result["pending"]) == (0, 1, 1)
    assert result["issues"] == ["embedding_input_unavailable"]
    assert len(sends) == 3
    with registry._connect(read_only=True) as db:
        assert db.execute("SELECT COUNT(*) FROM embedding_claims").fetchone() == (0,)


def test_rejection_retries_after_restart_and_retry_after(tmp_path, monkeypatch, clock):
    registry, account = register_index_account(tmp_path, monkeypatch)
    scope = activate(registry, "owner", account)
    item = candidate("arrival", "new", 0)

    def throttle(*_):
        raise ProviderRejected("embedding_rate_wait", {"retry-after": "70"})

    from collections import Counter

    outcomes = Counter()
    assert service(throttle, batch_outcomes=outcomes).ensure_embeddings(
        **scope, candidates=[item],
    ) == ({}, {"embedding_rate_wait"})
    with registry._connect(read_only=True) as db:
        assert db.execute("SELECT COUNT(*) FROM embedding_claims").fetchone() == (0,)
    scope["registry"] = AccountRegistry(registry.path)
    clock[0] += 69
    assert service(lambda *_: pytest.fail("sent during cooldown"), batch_outcomes=outcomes).ensure_embeddings(
        **scope, candidates=[item],
    ) == ({}, {"embedding_rate_wait"})
    clock[0] += 1
    assert service(vectors, batch_outcomes=outcomes).ensure_embeddings(
        **scope, candidates=[item],
    ) == ({item[0]: "created"}, set())
    assert outcomes == {"embedding_rate_wait": 1, "local:embedding_rate_wait": 1, "response_ok": 1}


@pytest.mark.parametrize("failure", [TimeoutError, None, KeyboardInterrupt])
def test_uncertain_batches_keep_each_claim_after_restart(tmp_path, monkeypatch, clock, failure):
    registry, account = register_index_account(tmp_path, monkeypatch)
    scope = activate(registry, "owner", account)
    items = [candidate("one", "one"), candidate("two", "two")]

    def uncertain(profile, texts):
        if failure is not None:
            raise failure()
        return [[float("nan")] * profile.dimension for _ in texts]

    if failure is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            service(uncertain).ensure_embeddings(**scope, candidates=items)
    else:
        assert service(uncertain).ensure_embeddings(**scope, candidates=items) == (
            {}, {"embedding_request_uncertain"},
        )
    with registry._connect(read_only=True) as db:
        assert db.execute("SELECT COUNT(*) FROM embedding_claims").fetchone() == (2,)
        assert db.execute("SELECT COUNT(*) FROM generated_training_vectors").fetchone() == (0,)
    clock[0] += 121
    scope["registry"] = AccountRegistry(registry.path)
    assert service(lambda *_: pytest.fail("resent uncertain input")).ensure_embeddings(**scope, candidates=items) == (
        {}, {"embedding_request_uncertain"},
    )


@pytest.mark.parametrize("reason", ["embedding_quota_exhausted", "embedding_billing_required",
                                   "embedding_credential_rejected"])
def test_terminal_stop_requires_operator_or_new_credential(tmp_path, monkeypatch, clock, reason):
    registry, account = register_index_account(tmp_path, monkeypatch)
    scope = activate(registry, "owner", account)
    item = candidate("arrival", "new", 0)

    def reject(*_):
        raise ProviderRejected(reason, {})

    assert service(reject).ensure_embeddings(**scope, candidates=[item]) == ({}, {reason})
    clock[0] += 3600
    assert service(lambda *_: pytest.fail("resent terminal request")).ensure_embeddings(
        **scope, candidates=[item],
    ) == ({}, {reason})
    with registry._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        provider_budget.clear_stop(db, "synthetic")
    assert service(vectors).ensure_embeddings(**scope, candidates=[item]) == ({item[0]: "created"}, set())


def test_workers_serialize_provider_without_holding_writer_or_pooling_content(tmp_path, monkeypatch, clock):
    registry, account = register_index_account(tmp_path, monkeypatch)
    _, other = register_index_account(tmp_path, monkeypatch, owner="other", username="other@example.test")
    first = activate(registry, "owner", account)
    second = activate(registry, "other", other)
    item = candidate("shared UID and message", "private exact input")
    entered, finish = Event(), Event()

    def inflight(profile, texts):
        entered.set()
        assert finish.wait(5)
        return vectors(profile, texts)

    with ThreadPoolExecutor() as pool:
        future = pool.submit(service(inflight).ensure_embeddings, **first, candidates=[item])
        try:
            assert entered.wait(5)
            with registry._connect() as db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("UPDATE accounts SET display_name='unrelated writer' WHERE id=?", (other,))
            assert service(lambda *_: pytest.fail("overlapping request"), credential="other").ensure_embeddings(
                **second, candidates=[item],
            ) == ({}, {"embedding_rate_wait"})
        finally:
            finish.set()
        assert future.result() == ({item[0]: "created"}, set())
    assert service(vectors, credential="other").ensure_embeddings(
        **second, candidates=[item],
    ) == ({item[0]: "created"}, set())


def test_changed_generation_rejects_successful_response(tmp_path, monkeypatch):
    from fake_imap import FakeMailboxMessage
    from ish.registry_embeddings import selection_in_scope, set_profile
    from test_account_indexing import IndexMailbox, run_pass

    registry, account = register_index_account(tmp_path, monkeypatch)
    scope = activate(registry, "owner", account)
    mailbox = IndexMailbox({"INBOX": {1: FakeMailboxMessage("old", "sender", "", "old body")}})

    def change_generation(profile, texts):
        with registry._connect() as db:
            selection = selection_in_scope(db, "owner", account, scope["binding"])
            set_profile(db, selection, profile.id)
        return vectors(profile, texts)

    def index(registry, send):
        return run_pass(registry, account, mailbox, select_profile=training_profile_selection,
                        ensure_embeddings=service(send).ensure_embeddings)

    stale = index(registry, change_generation)
    assert stale["issues"] == ["embedding_request_uncertain"]
    assert stale["embeddings"] == {"pending": 1, "discovery_complete": False}
    reopened = index(AccountRegistry(registry.path), lambda *_: pytest.fail("resent a claimed input"))
    assert reopened["embeddings"]["pending"] == 1
    assert reopened["embeddings"]["discovery_complete"] is True
    with registry._connect(read_only=True) as db:
        assert db.execute("SELECT COUNT(*) FROM embedding_claims").fetchone() == (1,)
        assert db.execute("SELECT COUNT(*) FROM generated_training_vectors").fetchone() == (0,)


def test_indexing_and_cached_vector_reads_continue_during_cooldown(tmp_path, monkeypatch, clock):
    from fake_imap import FakeMailboxMessage
    from indexed_vectors import stored_generated_vector
    from test_account_indexing import run_pass, synthetic_mailbox

    registry, account = register_index_account(tmp_path, monkeypatch)
    scope = activate(registry, "owner", account)
    mailbox = synthetic_mailbox()
    user_input = candidate("cached", "already embedded", 0)
    assert service(vectors).ensure_embeddings(**scope, candidates=[user_input])[0]

    def throttle(*_):
        raise ProviderRejected("embedding_rate_wait", {"retry-after": "70"})

    result = run_pass(registry, account, mailbox, select_profile=training_profile_selection,
                      ensure_embeddings=service(throttle).ensure_embeddings)
    assert result["issues"] == ["embedding_rate_wait"] and result["indexed"] == 9
    mailbox.append("INBOX", FakeMailboxMessage("arriving", "sender", "", "arrived during cooldown"))
    result = run_pass(registry, account, mailbox, select_profile=training_profile_selection,
                      ensure_embeddings=service(lambda *_: pytest.fail("sent during cooldown")).ensure_embeddings)
    assert result["issues"] == ["embedding_rate_wait"] and result["indexed"] == 1
    key, message, _ = user_input
    assert service(lambda *_: pytest.fail("sent a cached input during cooldown")).ensure_embeddings(
        **scope, candidates=[user_input],
    ) == ({key: "reused"}, set())
    cached = stored_generated_vector(**scope, message=message)
    assert cached is not None and cached[0] == 0.125


def test_total_token_budget_preserves_exact_text(tmp_path, monkeypatch):
    registry, account = register_index_account(tmp_path, monkeypatch)
    scope = activate(registry, "owner", account)
    inputs = [candidate(str(index), str(index).ljust(7000, "x")) for index in range(20)]

    def embed(profile, texts):
        assert texts == [message.body for _, message, _ in inputs[:9]]
        assert sum(len(text.encode("utf-8")) for text in texts) <= 64_000
        return vectors(profile, texts)

    completed, issues = service(embed).ensure_embeddings(**scope, candidates=inputs)
    assert completed == {key: "created" for key, _, _ in inputs[:9]} and not issues


@pytest.mark.parametrize("model", ["text-embedding-ada-002", "text-embedding-3-small", "text-embedding-3-large"])
def test_profile_text_above_the_byte_bound_uses_offline_token_count(tmp_path, monkeypatch, model):
    import socket

    registry, account = register_index_account(tmp_path, monkeypatch)
    profile = f"openai/body-only-8192/{model}/v1"
    scope = activate(registry, "owner", account, profile)

    def reject_network(*_):
        pytest.fail("token counting opened a network connection")

    monkeypatch.setattr(socket.socket, "connect", reject_network)
    text = " hello" * 1365 + "åä"
    item = candidate("exact long input", text)

    def embed(selected, texts):
        assert selected.model == model and texts == [text]
        return vectors(selected, texts)

    completed, issues = service(embed).ensure_embeddings(**scope, candidates=[item])
    assert completed == {item[0]: "created"} and not issues


def test_regular_arrivals_leave_batch_space_for_corrections_and_history(tmp_path, monkeypatch):
    registry, account = register_index_account(tmp_path, monkeypatch)
    scope = activate(registry, "owner", account)
    history = [candidate(f"history {number}", f"old {number}") for number in range(9)]
    correction = candidate("correction", "corrected", 1)
    first = candidate("arrival", "new", 0)

    def embed(profile, texts):
        assert texts == ["new", "corrected", *[row[1].body for row in history[:2]]]
        return vectors(profile, texts)

    completed, issues = service(embed, limit=4).ensure_embeddings(
        **scope, candidates=[*history, correction, first],
    )
    assert completed == {row[0]: "created" for row in [first, correction, *history[:2]]}
    assert not issues


def test_historical_repair_leaves_the_last_request_for_an_actual_arrival(tmp_path, monkeypatch, clock):
    """Retire stale arrival priority before reserving provider capacity."""
    from fake_imap import FakeMailboxMessage
    from test_account_indexing import IndexMailbox, run_pass

    registry, account = register_index_account(tmp_path, monkeypatch)
    activate(registry, "owner", account)
    mail = FakeMailboxMessage("Synthetic", "sender@example.test", "", "Repeated delivery")
    mailbox = IndexMailbox({"INBOX": {1: mail}})
    sent = []

    def embed(profile, texts):
        sent.append(texts)
        return ProviderResponse(vectors(profile, texts), {
            "x-ratelimit-remaining-requests": "1", "x-ratelimit-reset-requests": "1m",
        })

    def index():
        """Repeat an authorized pass using current shared provider capacity."""
        return run_pass(type(registry)(registry.path), account, mailbox,
                        select_profile=training_profile_selection, ensure_embeddings=service(embed).ensure_embeddings)

    assert index()["embeddings"]["created"] == 1
    with registry._connect() as db:
        db.execute("DELETE FROM generated_training_vectors")
    repair = index()
    assert repair["issues"] == ["embedding_rate_wait"]
    assert repair["embeddings"].items() >= {"created": 0, "reused": 0, "pending": 1}.items()
    assert len(sent) == 1
    mailbox.append("INBOX", mail)
    arrival = index()
    assert arrival["indexed"] == 1 and arrival["issues"] == []
    assert arrival["embeddings"].items() >= {"created": 1, "reused": 0, "pending": 0}.items()
    assert len(sent) == 2 and sent[0] == sent[1]
    with registry._connect(read_only=True) as db:
        assert db.execute("SELECT COUNT(*) FROM index_embedding_priority").fetchone() == (0,)


def test_blocked_queue_page_rotates_to_a_healthy_input_after_restart(tmp_path, monkeypatch):
    """Keep the unresolved claim while a later input in the same lane progresses."""
    from fake_imap import FakeMailboxMessage
    from test_account_indexing import IndexMailbox, run_pass

    registry, account = register_index_account(tmp_path, monkeypatch)
    activate(registry, "owner", account)
    monkeypatch.setattr("ish.account_indexing._EMBEDDING_QUEUE", 1)
    mailbox = IndexMailbox({"INBOX": {
        number: FakeMailboxMessage("Synthetic", "sender", "", f"Body {number}") for number in (1, 2)
    }})
    sent = []

    def embed(profile, texts):
        sent.extend(texts)
        if len(sent) == 1:
            raise TimeoutError
        return vectors(profile, texts)

    def index():
        return run_pass(
            AccountRegistry(registry.path), account, mailbox, select_profile=training_profile_selection,
            ensure_embeddings=EmbeddingService(embed=embed, allow_provider=True, limit=1).ensure_embeddings,
        )

    first = index()
    assert first["embeddings"]["pending"] == 2 and not first["backlog"]
    second = index()
    assert second["embeddings"]["pending"] == 1 and second["backlog"]
    assert second["embeddings"]["created"] == 1
    third = index()
    assert third["embeddings"]["pending"] == 1 and not third["backlog"]
    assert len(set(sent)) == len(sent) == 2
    with registry._connect(read_only=True) as db:
        assert db.execute("SELECT COUNT(*) FROM embedding_claims").fetchone() == (1,)
