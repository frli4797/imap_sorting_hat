"""Offline behavior checks for batched embeddings and persistent provider limits."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from ish import provider_budget
from ish.account_mailbox import mailbox_binding
from ish.account_configuration import AccountConfigurationService
from ish.account_registry import AccountRegistry
from ish.embedding_recovery import EmbeddingService, activate_new_messages, training_profile_selection
from ish.message import Message
from ish.provider_budget import ProviderCall, ProviderRejected, ProviderResponse

from test_account_indexing import register_index_account

PROFILE = "openai/body-only-8192/text-embedding-3-small/v1"


@pytest.fixture
def clock(monkeypatch):
    """Control cooldown and lease expiry without sleeping."""
    now = [1000.0]
    monkeypatch.setattr(provider_budget.time, "time", lambda: now[0])
    monkeypatch.setattr(provider_budget.random, "uniform", lambda start, end: end)
    return now


def activate(registry, owner, account):
    """Activate a fresh isolated profile for a synthetic account."""
    binding = mailbox_binding(AccountConfigurationService(registry).resolve(owner, account).values)
    activate_new_messages(registry, owner, account, binding, PROFILE)
    return dict(registry=registry, owner=owner, account=account, binding=binding, profile=PROFILE)


def service(send, *, credential="synthetic", limit=64):
    """Use the production scheduler with a fake provider."""
    return EmbeddingService(prepare=lambda *_: ProviderCall(credential, send), allow_provider=True, limit=limit)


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
    assert completed == {first[0]: "created", duplicate[0]: "reused"}
    assert not issues and calls == [["arrival"]]
    completed, issues = service(embed).ensure_embeddings(**arguments)
    assert completed == {old[0]: "created", correction[0]: "created", first[0]: "reused", duplicate[0]: "reused"}
    assert not issues and calls[-1] == ["corrected", "historical"]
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

    inputs = [candidate("too many bytes", "é" * 4097, 0), candidate("fit", "a" * 10, 0),
              candidate("defer", "b" * 11, 0)]
    completed, issues = service(embed, credential="different").ensure_embeddings(**second, candidates=inputs)
    assert completed == {inputs[1][0]: "created"}
    assert issues == {"embedding_input_too_large"} and requested == ["a" * 10]
    clock[0] += 60
    assert service(embed).ensure_embeddings(**second, candidates=inputs[2:])[0] == {inputs[2][0]: "created"}


def test_rejection_retries_after_restart_and_retry_after(tmp_path, monkeypatch, clock):
    registry, account = register_index_account(tmp_path, monkeypatch)
    scope = activate(registry, "owner", account)
    item = candidate("arrival", "new", 0)

    def throttle(*_):
        raise ProviderRejected("embedding_rate_wait", {"retry-after": "70"})

    assert service(throttle).ensure_embeddings(**scope, candidates=[item]) == ({}, {"embedding_rate_wait"})
    with registry._connect(read_only=True) as db:
        assert db.execute("SELECT COUNT(*) FROM embedding_claims").fetchone() == (0,)
    scope["registry"] = AccountRegistry(registry.path)
    clock[0] += 69
    assert service(lambda *_: pytest.fail("sent during cooldown")).ensure_embeddings(
        **scope, candidates=[item],
    ) == ({}, {"embedding_rate_wait"})
    clock[0] += 1
    assert service(vectors).ensure_embeddings(**scope, candidates=[item]) == ({item[0]: "created"}, set())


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
    registry, account = register_index_account(tmp_path, monkeypatch)
    scope = activate(registry, "owner", account)
    item = candidate("old", "old body")

    def change_generation(profile, texts):
        with registry._connect() as db:
            db.execute("UPDATE training_embedding_scopes SET generation=generation+1")
        return vectors(profile, texts)

    _, generation = training_profile_selection(registry, "owner", account, scope["binding"])
    assert service(change_generation).ensure_embeddings(
        **scope, candidates=[item], generation=generation,
    ) == ({}, {"embedding_request_uncertain"})
    with registry._connect(read_only=True) as db:
        assert db.execute("SELECT COUNT(*) FROM embedding_claims").fetchone() == (1,)
        assert db.execute("SELECT COUNT(*) FROM generated_training_vectors").fetchone() == (0,)


def test_indexing_and_cached_vector_reads_continue_during_cooldown(tmp_path, monkeypatch, clock):
    from fake_imap import FakeMailboxMessage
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
    cached = EmbeddingService().vector_for(**scope, msg_hash=key, message=message)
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
