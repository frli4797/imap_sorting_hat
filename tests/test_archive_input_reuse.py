"""Prove exact archived input reuse across account workflows."""

import hashlib
import pickle
import sqlite3
from unittest.mock import Mock

import pytest

from fake_imap import FakeMailboxMessage
from ish.account_configuration import AccountConfigurationService
from ish.account_training import AccountTraining
from ish.embedding_recovery import EmbeddingRecovery, EmbeddingService, training_profile_selection
from ish.imap import parse_message
from ish.message import Message
from test_account_indexing import IndexMailbox, register_index_account, run_pass
from test_account_training import vector
from test_embedding_recovery import PROFILE
from test_training_library import DESTINATIONS, LEGACY_SCHEMA, command


BODY = "Training body 0 0"
SUBJECT = "Shared subject"


def incoming_mail(body=BODY, sender="new@example.test", flags=()):
    """Vary the sender while keeping the legacy decoded body input intact."""
    return FakeMailboxMessage(SUBJECT, sender, "", body, set(flags))


def archived_account(tmp_path, monkeypatch, capsys, *, second=None):
    """Import and attest real synthetic legacy rows with independent message identities."""
    registry, account = register_index_account(tmp_path, monkeypatch)
    service = AccountConfigurationService(registry)
    settings = service.resolve("owner", account)
    destinations = DESTINATIONS[:2]
    service.update("owner", account, settings.revision, {
        "destination_folders": list(destinations), "automatic_sorting": True,
    })
    path = tmp_path / "synthetic-archive.sqlite"
    proof = {}
    folders = {"INBOX": {1: incoming_mail(sender="inbox@example.test")}}

    with sqlite3.connect(path) as db:
        db.executescript(LEGACY_SCHEMA)

        def insert(message, raw, folder=None):
            """Add an archive record and its independently supplied fingerprint."""
            key = message.hash()
            db.execute("INSERT INTO messages_content VALUES (?, ?, ?, ?, ?)",
                       (key, message.from_addr, message.to_addr, message.subject, message.body))
            db.execute("INSERT INTO embeddings VALUES (?, ?)", (key, raw))
            if folder:
                db.execute("INSERT INTO folder_messages VALUES (?, 1, ?)", (folder, key))
            proof[key] = {"source_profile": "", "sha256": hashlib.sha256(raw).hexdigest()}

        anchor = Message(None, "original@example.test", None, "Anchor", "Eligible archive anchor")
        insert(anchor, pickle.dumps(vector(0, 0), protocol=5), destinations[0])
        for label, folder in enumerate(destinations):
            folders[folder] = {}
            for number in range(4):
                body = f"Training body {label} {number}"
                original = parse_message(incoming_mail(body, "original@example.test").raw_parts())
                insert(original, pickle.dumps(vector(number, label), protocol=5))
                folders[folder][number + 1] = incoming_mail(body, flags={b"\\Seen"})
        if second is not None:
            duplicate = parse_message(incoming_mail(sender="duplicate@example.test").raw_parts())
            insert(duplicate, pickle.dumps(vector(0, second).tolist(), protocol=4))

    assert command(registry, account, path) == 0
    capsys.readouterr()
    with registry._connect(read_only=True) as db:
        digest, binding = db.execute("SELECT source_digest, binding FROM training_libraries").fetchone()
    recovery = EmbeddingRecovery(registry, "owner", account, digest, PROFILE)
    recovery.verify(lambda: dict(version=1, owner="owner", account=account, binding=binding,
                                 snapshot=digest, profile=PROFILE, reference="synthetic", records=proof))
    recovery.activate()
    return registry, account, binding, recovery, IndexMailbox(folders)


def embedding_options(provider):
    """Use the production queue and claims with a counted provider stub."""
    return dict(select_profile=training_profile_selection, ensure_embeddings=EmbeddingService(
        embed=provider, allow_provider=True, limit=1,
    ).ensure_embeddings)


def counts_of_claims(registry):
    """Count both outstanding claims and durable evidence of completed sends."""
    with registry._connect(read_only=True) as db:
        return (db.execute("SELECT COUNT(*) FROM embedding_claims").fetchone()[0],
                db.execute("SELECT COUNT(*) FROM training_embedding_audit WHERE action='claim'").fetchone()[0])


def assert_no_content_fetch(mailbox):
    """Make metadata reads visible independently of message downloads."""
    assert not any(command[0] in ("UID SIZE", "UID FETCH") for command in mailbox.commands)


@pytest.mark.parametrize("second", [None, 0])
def test_archive_aliases_reach_index_training_and_prediction(tmp_path, monkeypatch, capsys, second):
    """Reuse one or more equivalent archive vectors across real account workflows."""
    from ish import automatic_prediction
    from ish.automatic_sorting import run_account
    from ish.sorting_preview import preview_account

    registry, account, _, _, mailbox = archived_account(tmp_path, monkeypatch, capsys, second=second)
    incoming = parse_message(mailbox.folders["INBOX"][1].raw_parts())
    with registry._connect(read_only=True) as db:
        aliases = db.execute("SELECT msg_hash FROM training_content WHERE body=?", (incoming.body,)).fetchall()
        assert all(incoming.hash() != key for key, in aliases)
    with registry._connect() as db:
        db.execute("DROP INDEX IF EXISTS archive_attestations_by_input")
    provider = Mock(return_value=[[0.125] * 1536])
    cold = run_pass(registry, account, mailbox, **embedding_options(provider))
    assert cold["indexed"] == 9
    assert sum(command[0] == "UID FETCH" for command in mailbox.commands) == 3
    assert cold["embeddings"] == {"created": 0, "reused": 9, "pending": 0}
    assert counts_of_claims(registry) == (0, 0)
    provider.assert_not_called()
    report = AccountTraining(registry, "owner", account).run(force=True)
    assert report["status"] == "published" and report["eligible_by_source"] == {"observed": 8, "retained": 1}

    registry = type(registry)(registry.path)
    mailbox.commands.clear()
    warm = run_pass(registry, account, mailbox, **embedding_options(provider))
    assert warm["embeddings"] == {"created": 0, "reused": 0, "pending": 0}
    mailbox.login = mailbox.shutdown = lambda *args: None
    original_search = mailbox.search
    mailbox.search = lambda criteria: original_search(criteria[:2])
    monkeypatch.setattr("ish.account_mailbox.imapclient.IMAPClient", lambda *args, **kwargs: mailbox)
    predict = automatic_prediction.predict_sorting
    decisions = []

    def observe(*args, **kwargs):
        result = predict(*args, **kwargs)
        decisions.extend(result["decisions"])
        return result

    monkeypatch.setattr(automatic_prediction, "predict_sorting", observe)
    assert run_account(registry, "owner", account, now=100)["proposed"] == 1
    page = preview_account(registry, "owner", account)
    assert [row for row in page["decisions"] if row["source_folder"] == "INBOX"] == decisions
    assert decisions[0]["destination"] == DESTINATIONS[0]
    assert_no_content_fetch(mailbox)
    provider.assert_not_called()
    assert counts_of_claims(registry) == (0, 0)


def test_archive_conflict_is_visible_and_blocks_paid_fallback(tmp_path, monkeypatch, capsys):
    """Reject disagreeing vectors for both direct and cross-message lookup."""
    from ish.automatic_sorting import run_account
    from ish.sorting_preview import preview_account

    registry, account, binding, recovery, mailbox = archived_account(tmp_path, monkeypatch, capsys, second=1)
    provider = Mock()
    result = run_pass(registry, account, mailbox, **embedding_options(provider))
    assert result["issues"] == ["vector_conflict"]
    assert result["embeddings"] == {"reused": 7, "created": 0, "pending": 2}
    assert recovery.assess()["vector_conflict"] == 2
    for message in (parse_message(mailbox.folders["INBOX"][1].raw_parts()),
                    parse_message(incoming_mail(sender="original@example.test").raw_parts())):
        assert EmbeddingService(embed=provider, allow_provider=True, limit=1).ensure_embeddings(
            registry=registry, owner="owner", account=account, binding=binding, profile=PROFILE,
            candidates=[(message.hash(), message, 0)],
        ) == ({}, {"vector_conflict"})
    report = AccountTraining(registry, "owner", account).run(force=True)
    assert report["status"] == "published" and report["excluded"]["vector_conflict"] == 1
    mailbox.commands.clear()
    mailbox.login = mailbox.shutdown = lambda *args: None
    original_search = mailbox.search
    mailbox.search = lambda criteria: original_search(criteria[:2])
    monkeypatch.setattr("ish.account_mailbox.imapclient.IMAPClient", lambda *args, **kwargs: mailbox)
    assert run_account(registry, "owner", account, now=100)["vector_conflict"] == 1
    row = next(row for row in preview_account(registry, "owner", account)["decisions"] if row["source_folder"] == "INBOX")
    assert row["reason"] == "vector_conflict" and row["destination"] is None
    assert_no_content_fetch(mailbox)
    provider.assert_not_called()
    assert counts_of_claims(registry) == (0, 0)


@pytest.mark.parametrize("conflict", [False, True])
def test_completed_input_checks_archive_evidence_again_after_restart(tmp_path, monkeypatch, capsys, conflict):
    """Keep verified exact-input reuse and surface newly conflicting evidence."""
    registry, account, _, _, mailbox = archived_account(tmp_path, monkeypatch, capsys)
    provider = Mock()
    message = parse_message(mailbox.folders["INBOX"][1].raw_parts())
    digest = hashlib.sha256(message.body.encode()).hexdigest()
    correct = vector(0, 0).tobytes()
    with registry._connect() as db:
        scope, = db.execute("SELECT id FROM training_embedding_scopes").fetchone()
        db.execute("INSERT INTO generated_training_vectors VALUES (?, ?, ?, ?, ?)",
                   (scope, PROFILE, digest, correct, hashlib.sha256(correct).hexdigest()))
    assert run_pass(registry, account, mailbox, **embedding_options(provider))["embeddings"]["pending"] == 0
    with registry._connect() as db:
        if conflict:
            raw = vector(0, 1).tobytes()
            db.execute("UPDATE generated_training_vectors SET vector=?, digest=? WHERE scope_id=? AND input_digest=?",
                       (raw, hashlib.sha256(raw).hexdigest(), scope, digest))
        else:
            db.execute("DELETE FROM generated_training_vectors WHERE scope_id=? AND input_digest=?", (scope, digest))
    mailbox.commands.clear()
    result = run_pass(type(registry)(registry.path), account, mailbox, **embedding_options(provider))
    assert result["embeddings"] == {"created": 0, "reused": 0, "pending": 2 if conflict else 0}
    assert result["issues"] == (["vector_conflict"] if conflict else [])
    if conflict:
        with registry._connect(read_only=True) as db:
            assert db.execute("SELECT vector FROM generated_training_vectors WHERE input_digest=?", (digest,)).fetchone() == (raw,)
            assert db.execute("SELECT COUNT(*) FROM archive_embedding_attestations WHERE input_digest=?", (digest,)).fetchone() == (1,)
    assert_no_content_fetch(mailbox)
    provider.assert_not_called()
    assert counts_of_claims(registry) == (0, 0)


def test_completion_recheck_decodes_each_origin_once_for_shared_input(tmp_path, monkeypatch, capsys):
    """Verify every archive origin once for a batch of distinct messages sharing text."""
    from ish import embedding_recovery

    registry, account, _, _, _ = archived_account(tmp_path, monkeypatch, capsys, second=0)
    mailbox = IndexMailbox({"INBOX": {uid: incoming_mail(sender=f"sender{uid}@example.test")
                                      for uid in range(1, 5)}})
    provider = Mock()
    assert run_pass(registry, account, mailbox, **embedding_options(provider))["embeddings"]["reused"] == 4
    mailbox.commands.clear()
    decode = Mock(wraps=embedding_recovery.decode_archive_vector)
    monkeypatch.setattr(embedding_recovery, "decode_archive_vector", decode)
    result = run_pass(type(registry)(registry.path), account, mailbox, **embedding_options(provider))
    assert result["embeddings"] == {"created": 0, "reused": 0, "pending": 0}
    assert decode.call_count == 2  # Two verified archive origins for one exact input.
    assert_no_content_fetch(mailbox)
    provider.assert_not_called()


def test_true_miss_is_generated_once_from_stored_text(tmp_path, monkeypatch, capsys):
    """Count cold misses and prove exact generated reuse after restart."""
    registry, account, _, _, mailbox = archived_account(tmp_path, monkeypatch, capsys)
    new = incoming_mail(BODY + " extra text")
    mailbox.append("INBOX", new)
    provider = Mock(return_value=[[0.125] * 1536])

    cold = run_pass(registry, account, mailbox, select_profile=training_profile_selection)
    assert cold["indexed"] == 10 and cold["embeddings"]["pending"] == 10
    provider.assert_not_called()
    mailbox.commands.clear()
    result = run_pass(registry, account, mailbox, **embedding_options(provider))
    assert result["embeddings"] == {"created": 1, "reused": 9, "pending": 0}
    assert provider.call_args.args[1] == [parse_message(new.raw_parts()).body]
    assert_no_content_fetch(mailbox)

    restarted = type(registry)(registry.path)
    mailbox.append("INBOX", incoming_mail(BODY + " extra text", "header-only@example.test"))
    result = run_pass(restarted, account, mailbox, **embedding_options(provider))
    assert result["indexed"] == 1 and result["embeddings"]["reused"] == 1
    mailbox.commands.clear()
    run_pass(restarted, account, mailbox, **embedding_options(provider))
    assert_no_content_fetch(mailbox)
    provider.assert_called_once()
    assert counts_of_claims(registry) == (0, 1)


def test_archive_reuse_stays_in_active_profile_and_mailbox(tmp_path, monkeypatch, capsys):
    """Keep inactive evidence outside the selected owner, account and binding."""
    from ish.embedding_recovery import activate_new_messages, current_training_binding

    registry, account, binding, recovery, _ = archived_account(tmp_path, monkeypatch, capsys)
    message = parse_message(incoming_mail().raw_parts())
    key = message.hash()

    def reused(owner="owner", selected_account=account, selected_binding=binding, profile=PROFILE):
        """Look up the alias through the offline indexing service."""
        results, issues = EmbeddingService().ensure_embeddings(
            registry=registry, owner=owner, account=selected_account, binding=selected_binding,
            profile=profile, candidates=[(key, message, 0)],
        )
        assert not issues
        return results.get(key) == "reused"

    assert reused()
    other_profile = PROFILE.replace("body-only-8192", "structured-message-v1")
    assert not reused(profile=other_profile)
    activate_new_messages(registry, "owner", account, binding, other_profile)
    assert not reused(profile=other_profile) and not reused()
    activate_new_messages(registry, "owner", account, binding, PROFILE)
    assert not reused()
    recovery.activate()
    assert reused()

    configuration = AccountConfigurationService(registry)
    for owner in ("owner", "other"):
        _, second = register_index_account(tmp_path, monkeypatch, owner=owner, username=f"{owner}-second@example.test")
        snapshot = configuration.resolve(owner, second)
        configuration.update(owner, second, snapshot.revision, {
            "username": "mail@example.test", "password": "synthetic",
        })
        assert current_training_binding(registry, owner, second) == binding
        activate_new_messages(registry, owner, second, binding, PROFILE)
        assert not reused(owner, second)

    snapshot = configuration.resolve("owner", account)
    configuration.update("owner", account, snapshot.revision, {
        "username": "rebound@example.test", "password": "synthetic",
    })
    rebound = current_training_binding(registry, "owner", account)
    activate_new_messages(registry, "owner", account, rebound, PROFILE)
    assert not reused() and not reused(selected_binding=rebound)

    snapshot = configuration.resolve("owner", account)
    configuration.update("owner", account, snapshot.revision, {
        "username": "mail@example.test", "password": "synthetic",
    })
    assert reused()
    recovery.deactivate(revoke=True)
    activate_new_messages(registry, "owner", account, binding, PROFILE)
    assert not reused()
    with registry._connect(read_only=True) as db:
        assert db.execute("SELECT COUNT(*) FROM archive_embedding_attestations").fetchone() == (0,)
    assert counts_of_claims(registry) == (0, 0)


@pytest.mark.parametrize("damage", ["wrong_input", "different_generated", "same_generated", "locked_recheck"])
def test_claim_checks_compare_actual_input_and_verified_vector_values(tmp_path, monkeypatch, capsys, damage):
    """Treat a digest match as a lookup hint and recheck before opening a claim."""
    from contextlib import contextmanager

    registry, account, binding, _, _ = archived_account(tmp_path, monkeypatch, capsys)
    message = parse_message(incoming_mail().raw_parts())
    digest = hashlib.sha256(message.body.encode()).hexdigest()
    with registry._connect() as db:
        if damage == "wrong_input":
            # Make the stored lookup digest point at a different approved origin.
            unrelated = parse_message(incoming_mail("Training body 1 0", "original@example.test").raw_parts())
            db.execute("UPDATE archive_embedding_attestations SET input_digest=? WHERE msg_hash=?",
                       (digest, unrelated.hash()))
        if damage in ("different_generated", "same_generated"):
            scope, = db.execute("SELECT id FROM training_embedding_scopes").fetchone()
            raw = vector(0, int(damage == "different_generated")).tobytes()
            db.execute("INSERT INTO generated_training_vectors VALUES (?, ?, ?, ?, ?)",
                       (scope, PROFILE, digest, raw, hashlib.sha256(raw).hexdigest()))
    provider = Mock()
    service = EmbeddingService(embed=provider, allow_provider=True, limit=1)
    key = message.hash()
    args = dict(registry=registry, owner="owner", account=account, binding=binding, profile=PROFILE,
                candidates=[(key, message, 0)])
    if damage == "locked_recheck":
        write_lock = AccountConfigurationService.write_lock
        hidden_digest = "0" * len(digest)

        @contextmanager
        def restore_attestation(configuration, owner, account):
            """Make the archive hit visible before the locked claim check."""
            with write_lock(configuration, owner, account):
                with registry._connect() as db:
                    restored = db.execute(
                        "UPDATE archive_embedding_attestations SET input_digest=? WHERE input_digest=?",
                        (digest, hidden_digest),
                    )
                    assert restored.rowcount == 1
                yield

        with registry._connect() as db:
            db.execute("UPDATE archive_embedding_attestations SET input_digest=? WHERE input_digest=?",
                       (hidden_digest, digest))
        monkeypatch.setattr(AccountConfigurationService, "write_lock", restore_attestation)
    expected = {
        "wrong_input": ({}, {"embedding_cache_invalid"}),
        "different_generated": ({}, {"vector_conflict"}),
        "same_generated": ({key: "reused"}, set()),
        "locked_recheck": ({key: "reused"}, set()),
    }
    assert service.ensure_embeddings(**args) == expected[damage]
    provider.assert_not_called()
    assert counts_of_claims(registry) == (0, 0)
