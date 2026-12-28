"""Small offline fixtures for the removable history converter."""

import pickle
import sqlite3

import pytest

from ish.message import Message
from ish.message_library import message_library
from test_account_indexing import register_index_account
from history_fixtures import DESTINATIONS, LEGACY_SCHEMA, converter_module, existing_history


@pytest.fixture
def converter():
    return converter_module()


@pytest.fixture
def history(tmp_path, monkeypatch):
    registry, account = register_index_account(tmp_path, monkeypatch)
    path = tmp_path / "source.sqlite"
    message = Message(None, "author@example.test", None, "Receipt", "Synthetic history")
    with sqlite3.connect(path) as db:
        db.executescript(LEGACY_SCHEMA)
        db.execute("DROP TABLE embeddings")
        db.execute("INSERT INTO messages_content VALUES (?, ?, ?, ?, ?)",
                   (message.hash(), message.from_addr, message.to_addr, message.subject, message.body))
        db.execute("INSERT INTO folder_messages VALUES (?, ?, ?)", (DESTINATIONS[0], 31, message.hash()))
    path.chmod(0o600)
    return registry, account, path, message


def convert(converter, history, **options):
    registry, account, source, _ = history
    return converter.convert_history(registry, "owner", account, source, host="imap.example.test",
                                     username="mail@example.test", destinations=DESTINATIONS, **options)


def test_dry_run_apply_and_replay_without_vectors(converter, history):
    registry, account, _, message = history
    before = registry.path.read_bytes()
    assert convert(converter, history, dry_run=True)["status"] == "dry-run"
    assert registry.path.read_bytes() == before
    assert convert(converter, history)["status"] == "imported"
    item, = message_library(registry, "owner", account)
    assert (item.message, item.label, item.observation) == (message, DESTINATIONS[0], None)
    with registry._connect() as db:
        assert db.execute("SELECT COUNT(*) FROM index_observations").fetchone() == (0,)
        assert db.execute("SELECT 1 FROM sqlite_schema WHERE name='training_embeddings'").fetchone() is None
        db.execute("UPDATE training_labels SET folder=?", (DESTINATIONS[1],))
    reopened = (type(registry)(registry.path), *history[1:])
    assert convert(converter, reopened)["status"] == "unchanged"
    assert next(message_library(registry, "owner", account)).label == DESTINATIONS[1]


def test_refuses_wrong_binding_before_opening_source(converter, history, monkeypatch):
    def forbidden(*args):
        pytest.fail("Source was accessed before checking the binding")

    monkeypatch.setattr(converter, "_source_snapshot", forbidden)
    registry, account, source, _ = history
    with pytest.raises(ValueError, match="binding"):
        converter.convert_history(registry, "owner", account, source, host="imap.example.test",
                                  username="different@example.test", destinations=DESTINATIONS)


@pytest.mark.parametrize("collision", [False, True])
@pytest.mark.parametrize("index_first", [False, True])
def test_overlap_retains_independent_records(converter, history, collision, index_first):
    from ish.index_library import encode_index_content, initialize_library, scoped_id, store_observation
    from ish.training_library import TrainingConflict

    registry, account, _, archived = history
    indexed = (Message(1, "author@example.tes", "t", "Receipt", "Synthetic history")
               if collision else Message(1, archived.from_addr, archived.to_addr, archived.subject, archived.body))
    assert indexed.hash() == archived.hash()

    def index():
        with registry._connect() as db:
            initialize_library(db)
            scope, settings = scoped_id(db, registry, "owner", account, create=True)
            db.execute(
                """INSERT OR IGNORE INTO index_folders(scope, name, revision, eligible, listed)
                   VALUES (?, ?, ?, 1, 1)""", (scope, DESTINATIONS[1], settings.revision),
            )
            store_observation(db, scope, DESTINATIONS[1], 1, 1, indexed, 1)

    if index_first:
        index()
    convert(converter, history)
    index()
    convert(converter, history)
    retained, live = message_library(registry, "owner", account)
    assert (retained.message, retained.label) == (archived, DESTINATIONS[0])
    assert (live.message, live.label) == (indexed, DESTINATIONS[1])
    with registry._connect(read_only=True) as db:
        assert db.execute("SELECT COUNT(*) FROM index_content").fetchone() == (1 + collision,)
    if collision:
        with registry._connect() as db:
            if index_first:
                db.execute("UPDATE training_content SET index_content_key=?", (archived.hash(),))
            else:
                db.execute("UPDATE index_content SET payload=? WHERE hash=?", (encode_index_content(indexed), archived.hash()))
        with pytest.raises(TrainingConflict, match="reference"):
            convert(converter, history, dry_run=True)


def test_damaged_reference_blocks_reader_and_dry_run_replay(converter, history):
    from ish.training_library import TrainingConflict

    registry, account, _, _ = history
    convert(converter, history)
    with registry._connect() as db:
        db.execute("UPDATE training_content SET index_content_key='missing'")
    with pytest.raises(TrainingConflict, match="reference"):
        list(message_library(registry, "owner", account))
    with pytest.raises(TrainingConflict, match="reference"):
        convert(converter, history, dry_run=True)


def test_failure_rolls_back_receipt_content_and_schema(converter, history, monkeypatch):
    registry, _, _, _ = history
    before = registry.path.read_bytes()
    write = converter.store_content

    def interrupt(*args):
        write(*args)
        raise KeyboardInterrupt

    monkeypatch.setattr(converter, "store_content", interrupt)
    with pytest.raises(KeyboardInterrupt):
        convert(converter, history)
    assert registry.path.read_bytes() == before


def test_history_and_legacy_archives_remain_separate(converter, history, tmp_path, monkeypatch):
    from ish.registry_embeddings import current_training_binding

    registry, account, _, archived = history
    _, other = register_index_account(tmp_path, monkeypatch, owner="other")
    convert(converter, history)
    legacy = Message(None, "synthetic", None, "Older registry", "Retained body")
    binding = current_training_binding(registry, "other", other)
    existing_history(registry, "other", other, binding, [(legacy, DESTINATIONS[1])])
    first, = message_library(registry, "owner", account)
    second, = message_library(registry, "other", other)
    assert (first.message, first.label) == (archived, DESTINATIONS[0])
    assert (second.message, second.label) == (legacy, DESTINATIONS[1])


def test_history_preserves_cache_only_ambiguous_and_non_destination_evidence(converter, history):
    registry, account, source, archived = history
    with sqlite3.connect(source) as db:
        db.execute("CREATE TABLE embeddings (msg_hash TEXT, data BLOB)")
        db.execute("INSERT INTO embeddings VALUES (?, ?)", (archived.hash(), b"invalid vector"))
        db.execute("INSERT INTO folder_messages VALUES (?, ?, ?)", (DESTINATIONS[1], 99, archived.hash()))
        for body in ("Cache only", "Source filing"):
            message = Message(None, "", None, None, body)
            db.execute("INSERT INTO messages_content VALUES (?, '', NULL, NULL, ?)", (message.hash(), body))
        db.execute("INSERT INTO folder_messages VALUES ('INBOX', 1002, ?)", (message.hash(),))
    assert convert(converter, history)["source_labels"] == {
        "ambiguous": 1, "unmapped": 1, "not_destination": 1, "imported": 0,
    }
    assert len(list(message_library(registry, "owner", account))) == 3
    with registry._connect(read_only=True) as db:
        assert db.execute("SELECT 1 FROM sqlite_schema WHERE name='training_embeddings'").fetchone() is None
        assert db.execute("SELECT uid, uidvalidity FROM training_observations ORDER BY uid").fetchall() == [
            (31, None), (99, None), (1002, None),
        ]


def test_wrong_owner_refused_before_source_access(converter, history, monkeypatch):
    from ish.account_configuration import ConfigurationError

    registry, account, source, _ = history

    def forbidden(*args):
        pytest.fail("Source accessed for a foreign account")

    monkeypatch.setattr(converter, "_source_snapshot", forbidden)
    with pytest.raises(ConfigurationError):
        converter.convert_history(registry, "other", account, source, host="imap.example.test",
                                  username="mail@example.test", destinations=DESTINATIONS)


@pytest.mark.parametrize("problem", ["same_file", "truncated"])
def test_refuses_unusable_source(converter, history, problem):
    registry, account, source, message = history
    if problem == "same_file":
        source = registry.path
    else:
        source.write_bytes(source.read_bytes()[:-1])
    with pytest.raises(ValueError, match="separate|incomplete"):
        convert(converter, (registry, account, source, message), dry_run=True)


def test_history_only_keeps_ordinary_paid_queue_empty(converter, history):
    from unittest.mock import Mock

    from ish.registry_embeddings import EmbeddingService, activate_new_messages, current_training_binding
    from ish.registry_embeddings import training_profile_selection
    from test_account_indexing import IndexMailbox, run_pass

    profile = "openai/body-only-8192/text-embedding-ada-002/v1"
    registry, account, _, _ = history
    provider = Mock()
    service = EmbeddingService(embed=provider, allow_provider=True, limit=1)
    activate_new_messages(registry, "owner", account, current_training_binding(registry, "owner", account), profile)
    mailbox = IndexMailbox({"INBOX": {}})

    def poll():
        return run_pass(registry, account, mailbox, select_profile=training_profile_selection,
                        ensure_embeddings=service.ensure_embeddings)

    before = poll()
    mailbox.commands.clear()
    convert(converter, history)
    assert poll() == before
    assert not any(command[0] in ("UID SIZE", "UID FETCH") for command in mailbox.commands)
    provider.assert_not_called()
    with registry._connect(read_only=True) as db:
        assert db.execute("SELECT COUNT(*) FROM embedding_claims").fetchone() == (0,)


@pytest.mark.parametrize("late_page", [False, True])
def test_authorized_history_fill_decodes_only_its_page(converter, history, monkeypatch, late_page):
    from ish import message_library as library
    from ish.registry_embeddings import EmbeddingService, activate_new_messages, current_training_binding

    registry, account, source, _ = history
    with sqlite3.connect(source) as db:
        for number in range(24):
            message = Message(None, "synthetic", None, "History", f"History body {number}")
            db.execute("INSERT INTO messages_content VALUES (?, ?, ?, ?, ?)",
                       (message.hash(), message.from_addr, message.to_addr, message.subject, message.body))
        ordered = db.execute("SELECT msg_hash, body FROM messages_content ORDER BY msg_hash").fetchall()
    convert(converter, history)
    profile = "openai/body-only-8192/text-embedding-3-small/v1"
    binding = current_training_binding(registry, "owner", account)
    activate_new_messages(registry, "owner", account, binding, profile)
    decode = library.verified_history_message
    decoded, sent = [], []

    def observe(key, *args):
        decoded.append(key)
        return decode(key, *args)

    def generate(selected, texts):
        sent.extend(texts)
        return [[0.125] * selected.dimension for _ in texts]

    monkeypatch.setattr(library, "verified_history_message", observe)
    after = ordered[-6][0] if late_page else ""
    expected = ordered[-5:] if late_page else ordered[:5]
    service = EmbeddingService(embed=generate, allow_provider=True, limit=5)
    filled = service.fill(registry, "owner", account, binding, profile, "history", after, 5)
    assert (filled["created"], filled["pending"]) == (5, 0)
    assert sent == [body for _, body in expected]
    assert set(decoded) == {key for key, _ in expected}
    assert len(decoded) <= 4 * len(expected)


def test_damaged_converted_payload_cannot_send_or_poison_training(converter, history):
    from ish.account_training import AccountTraining
    from ish.registry_embeddings import EmbeddingService, activate_new_messages, current_training_binding

    registry, account, source, original = history
    healthy = Message(None, "synthetic", None, "History", "Healthy history")
    with sqlite3.connect(source) as db:
        db.execute("INSERT INTO messages_content VALUES (?, ?, ?, ?, ?)",
                   (healthy.hash(), healthy.from_addr, healthy.to_addr, healthy.subject, healthy.body))
    convert(converter, history)
    profile = "openai/body-only-8192/text-embedding-3-small/v1"
    binding = current_training_binding(registry, "owner", account)
    activate_new_messages(registry, "owner", account, binding, profile)
    with registry._connect() as db:
        db.execute("UPDATE index_content SET payload=json_set(payload, '$[3]', 'unverified text') WHERE hash=?",
                   (original.hash(),))
    sent = []

    def generate(selected, texts):
        sent.extend(texts)
        return [[0.125] * selected.dimension for _ in texts]

    service = EmbeddingService(embed=generate, allow_provider=True, limit=2)
    filled = service.fill(registry, "owner", account, binding, profile, "history", "", 2)
    assert (filled["created"], filled["pending"]) == (1, 1)
    assert sent == [healthy.body]
    trainer = AccountTraining(registry, "owner", account)
    assert trainer.run()["excluded"]["incompatible_input"] == 1
    with registry._connect(read_only=True) as db:
        assert db.execute("SELECT COUNT(*) FROM embedding_claims").fetchone() == (0,)


def test_changed_snapshot_refused_without_writes(converter, history):
    from ish.training_library import TrainingConflict

    registry, _, source, message = history
    convert(converter, history)
    before = registry.path.read_bytes()
    with sqlite3.connect(source) as db:
        db.execute("INSERT INTO folder_messages VALUES (?, ?, ?)", (DESTINATIONS[1], 72, message.hash()))
    for dry_run in (False, True):
        with pytest.raises(TrainingConflict, match="different history snapshot"):
            convert(converter, history, dry_run=dry_run)
        assert registry.path.read_bytes() == before


@pytest.mark.parametrize("vectors", [(), (b"invalid",), (0.125,), (0.125, -0.125)],
                         ids=["missing", "damaged", "valid", "conflicting"])
def test_source_reader_never_requests_vector_rows(converter, history, monkeypatch, vectors):
    """Two filing decisions share a profile A input, regardless of old vector evidence."""
    import numpy as np

    from ish.registry_embeddings import EmbeddingService, activate_new_messages, current_training_binding

    registry, account, source, message = history
    other = Message(None, "second@example.test", None, "Independent", message.body)
    with sqlite3.connect(source) as db:
        db.execute("INSERT INTO messages_content VALUES (?, ?, ?, ?, ?)",
                   (other.hash(), other.from_addr, other.to_addr, other.subject, other.body))
        db.execute("INSERT INTO folder_messages VALUES (?, ?, ?)", (DESTINATIONS[1], 32, other.hash()))
        db.execute("CREATE TABLE embeddings (msg_hash TEXT PRIMARY KEY, data BLOB)")
        for item, value in zip((message, other), vectors):
            data = value if isinstance(value, bytes) else pickle.dumps(np.full(1536, value))
            db.execute("INSERT INTO embeddings VALUES (?, ?)", (item.hash(), data))
    connect = sqlite3.connect
    reads = set()

    class TracedSource(sqlite3.Connection):
        def set_authorizer(self, authorize):
            def track(action, table, *args):
                if action == sqlite3.SQLITE_READ:
                    reads.add(table)
                return authorize(action, table, *args)
            super().set_authorizer(track)

    def trace_source(path, **kwargs):
        if path == f"{source.as_uri()}?mode=ro":
            kwargs["factory"] = TracedSource
        return connect(path, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", trace_source)
    assert convert(converter, history)["status"] == "imported"
    assert reads == {"messages_content", "folder_messages"}
    assert {row.key: row.label for row in message_library(registry, "owner", account)} == {
        message.hash(): DESTINATIONS[0], other.hash(): DESTINATIONS[1],
    }
    profile = "openai/body-only-8192/text-embedding-3-small/v1"
    binding = current_training_binding(registry, "owner", account)
    activate_new_messages(registry, "owner", account, binding, profile)
    with registry._connect(read_only=True) as db:
        assert db.execute("SELECT COUNT(*) FROM generated_training_vectors").fetchone() == (0,)
        assert db.execute("SELECT 1 FROM sqlite_schema WHERE name='training_embeddings'").fetchone() is None

    sent = []

    def generate(selected, texts):
        assert selected.id == profile and selected.dimension == 1536
        sent.extend(texts)
        return [[0.5] * selected.dimension for _ in texts]

    source.unlink()
    service = EmbeddingService(embed=generate, allow_provider=True, limit=2)
    for expected in (1, 0):
        result = service.fill(type(registry)(registry.path), "owner", account, binding, profile, "history", "", 2)
        assert (result["created"], result["reused"], result["pending"]) == (expected, 2 - expected, 0)
    assert sent == [message.body]


def test_refuses_hard_link_and_accepts_real_registry_copy(converter, history, tmp_path):
    import os
    import shutil

    registry, _, _, _ = history
    before = registry.path.read_bytes()
    alias = tmp_path / "copy.sqlite"
    os.link(registry.path, alias)
    with pytest.raises(ValueError, match="separate"):
        convert(converter, (type(registry)(alias), *history[1:]))
    assert registry.path.read_bytes() == before
    alias.unlink()
    shutil.copy2(registry.path, alias)
    assert convert(converter, (type(registry)(alias), *history[1:]))["status"] == "imported"
    assert registry.path.read_bytes() == before


def test_cli_refuses_registry_symlink(converter, history, tmp_path, monkeypatch, capsys):
    import sys

    registry, account, source, _ = history
    before = registry.path.read_bytes()
    alias = tmp_path / "copy.sqlite"
    alias.symlink_to(registry.path)
    monkeypatch.setattr(sys, "argv", [
        "convert", "--registry-copy", str(alias), "--source", str(source), "--owner", "owner",
        "--account", account, "--source-host", "imap.example.test", "--source-username", "mail@example.test",
        "--destination", DESTINATIONS[0], "--assert-mailbox-binding",
    ])
    with pytest.raises(SystemExit) as exc:
        converter.main()
    assert exc.value.code == 1
    assert "symlink" in capsys.readouterr().err
    assert registry.path.read_bytes() == before
