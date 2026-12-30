"""Synthetic IMAP fixtures and safety checks for the account indexer."""

from contextlib import contextmanager
from copy import deepcopy

import imapclient
import pytest

from fake_imap import FakeImapClient, FakeMailboxMessage
from ish.imap import BODY_KEY, HEADER_KEY
from history_fixtures import DESTINATIONS


class IndexMailbox(FakeImapClient):
    """Reject writes and model UIDNEXT independently of message removal."""

    def __init__(self, folders):
        super().__init__(folders)
        self.validities = dict.fromkeys(folders, 1)
        self.next_uids = {folder: max(rows, default=0) + 1 for folder, rows in folders.items()}
        self.commands = []

    def select_folder(self, folder, readonly=False):
        assert readonly and folder in self.folders
        self.commands.append(("EXAMINE", folder))
        self.selected_folder = folder
        return {b"UIDVALIDITY": self.validities[folder], b"UIDNEXT": self.next_uids[folder]}

    def folder_status(self, folder, fields):
        return {b"UIDVALIDITY": self.validities[folder]}

    def search(self, criteria):
        assert len(criteria) == 2 and criteria[0] == "UID"
        self.commands.append(("UID SEARCH", *criteria))
        first, last = map(int, criteria[1].split(":"))
        return [uid for uid in self.folders[self.selected_folder] if first <= uid <= last]

    def fetch(self, uids, data):
        if data == ["RFC822.SIZE"]:
            self.commands.append(("UID SIZE",))
            return {uid: {b"RFC822.SIZE": len(self.folders[self.selected_folder][uid].raw_parts()[BODY_KEY])}
                    for uid in uids}
        assert set(data) == {key.replace(b"BODY[", b"BODY.PEEK[", 1) for key in (BODY_KEY, HEADER_KEY)}
        self.commands.append(("UID FETCH", *data))
        return super().fetch(uids, data)

    def get_flags(self, uids):
        return {uid: tuple(self.folders[self.selected_folder][uid].flags)
                for uid in uids if uid in self.folders[self.selected_folder]}

    def append(self, folder, message):
        uid = self.next_uids[folder]
        self.folders[folder][uid] = deepcopy(message)
        self.next_uids[folder] = uid + 1
        return uid

    def reject_write(self, *args, **kwargs):
        raise AssertionError("The indexer must never mutate IMAP")

    add_flags = remove_flags = move = copy = uid_expunge = expunge = reject_write


def synthetic_mailbox():
    """Provide an empty inbox and nine destination leaves with read mail."""
    folders = {folder: {1: FakeMailboxMessage(
        f"Receipt {folder}", "sender@example.test", "reader@example.test", "Synthetic receipt",
        {imapclient.SEEN, imapclient.FLAGGED},
    )} for folder in DESTINATIONS}
    return IndexMailbox({"INBOX": {}, **folders, "Ignored": deepcopy(folders[DESTINATIONS[0]])})



def restore_old_queue_schema(db, *, version=8, with_priority=True):
    """Restore the pre-discovery schema around already indexed synthetic mail."""
    if version == 7:
        db.execute("ALTER TABLE training_embedding_scopes DROP COLUMN upgrade_hold")
    db.execute("ALTER TABLE training_embedding_scopes DROP COLUMN discovery_after")
    db.execute("ALTER TABLE training_embedding_scopes DROP COLUMN discovery_complete")
    db.execute("DROP INDEX index_embedding_priority_by_turn")
    if with_priority:
        db.execute("ALTER TABLE index_embedding_priority DROP COLUMN turn")
    else:
        db.execute("DROP TABLE index_embedding_priority")
    db.execute("""CREATE TABLE index_embeddings (
                   scope INTEGER NOT NULL, hash TEXT NOT NULL, profile TEXT NOT NULL, generation INTEGER NOT NULL,
                   attempted REAL NOT NULL DEFAULT 0, completed INTEGER NOT NULL DEFAULT 0,
                   FOREIGN KEY (scope, hash) REFERENCES index_content(scope, hash),
                   PRIMARY KEY(scope, hash, profile, generation))""")
    db.execute("""CREATE INDEX index_embeddings_by_status
                  ON index_embeddings(scope, profile, generation, completed, attempted, hash)""")
    db.execute("ALTER TABLE sorting_dispatches DROP COLUMN message_id_fingerprint")
    db.execute(f"PRAGMA user_version={version}")


def register_index_account(tmp_path, monkeypatch, *, owner="owner", username="mail@example.test"):
    """Register only isolated synthetic configuration and credentials."""
    from cryptography.fernet import Fernet
    import yaml

    from ish.account_registry import AccountRegistry
    from test_registry_worker import import_account

    registry = AccountRegistry(tmp_path / "index.sqlite")
    key = tmp_path / "credential-key"
    if not key.exists():
        key.write_bytes(Fernet.generate_key())
        key.chmod(0o600)
    monkeypatch.setenv("ISH_IMAP_KEY_FILE", str(key))
    monkeypatch.setenv("ISH_ALLOWED_IMAP_HOSTS", "imap.example.test")
    path = tmp_path / f"{owner}-{username}.yaml"
    path.write_text(yaml.safe_dump(dict(
        host="imap.example.test", username=username, password="synthetic", openai_api_key="synthetic",
        source_folders=["INBOX", "Ignored"], destination_folders=list(DESTINATIONS),
        ignore_folders=["Ignored"],
    )))
    path.chmod(0o600)
    before = {item.id for item in registry.list_accounts(owner)} if registry.path.exists() else set()
    assert import_account(registry.path, path, owner=owner) == 0
    account, = {item.id for item in registry.list_accounts(owner)} - before
    return registry, account


def index_connection(mailbox):
    """Inject an in-memory IMAP connection without embedding credentials."""
    @contextmanager
    def connect(config, deadline):
        assert "openai_api_key" not in config
        yield mailbox

    return connect


def run_pass(registry, account, mailbox, *, owner="owner", **kwargs):
    """Use the production workflow with an in-memory IMAP connection."""
    from ish.account_indexing import index_account

    return index_account(registry, owner, account, connection=index_connection(mailbox), **kwargs)


@pytest.fixture
def index_worker(tmp_path, monkeypatch, capsys):
    """Run the CLI worker with a fresh registry connection and synthetic services."""
    from functools import partial
    from io import StringIO
    import json
    from unittest.mock import Mock

    from ish import registry_embeddings, index_cli
    from ish.account_indexing import index_account

    registry, account = register_index_account(tmp_path, monkeypatch)
    capsys.readouterr()
    mailbox = IndexMailbox({"INBOX": {}})
    monkeypatch.setattr(index_cli, "index_account", partial(index_account, connection=index_connection(mailbox)))
    monkeypatch.setattr(index_cli, "logging", Mock())
    send = Mock(side_effect=lambda _, profile, texts: [[0.125] * profile.dimension for _ in texts])
    monkeypatch.setattr(registry_embeddings, "_send_embeddings", send)
    download = Mock(wraps=mailbox.fetch)
    monkeypatch.setattr(mailbox, "fetch", download)

    key = tmp_path / "provider-key"
    key.write_text("synthetic-provider-only")
    key.chmod(0o600)
    binding = registry_embeddings.current_training_binding(registry, "owner", account)
    profile = "openai/body-only-8192/text-embedding-ada-002/v1"
    registry_embeddings.activate_new_messages(registry, "owner", account, binding, profile)

    def append(*bodies):
        """Use a new sender per delivery so matching inputs have distinct content keys."""
        for body in bodies:
            uid = mailbox.next_uids["INBOX"]
            mailbox.append("INBOX", FakeMailboxMessage("Example", f"sender{uid}@example.test", "", body))

    def run(*, paid=True, downloads=0, sent=()):
        """Check body reads and exact inputs in this pass's provider request."""
        download.reset_mock()
        send.reset_mock()
        stdin = [str(registry.path), "owner", account, str(key) if paid else None, 2 if paid else 0]
        monkeypatch.setattr(index_cli.sys, "stdin", StringIO(json.dumps(stdin)))
        index_cli._worker()
        result = json.loads(capsys.readouterr().out)["result"]
        assert result["status"] == "complete"
        assert result["indexed"] == downloads
        body_reads = [call.args[0] for call in download.call_args_list if call.args[1] != ["RFC822.SIZE"]]
        assert [len(uids) for uids in body_reads] == ([downloads] if downloads else [])
        assert send.call_count == bool(sent)
        if sent:
            texts = send.call_args.args[2]
            assert sorted(text.strip() for text in texts) == [f"Subject: Example. {body}" for body in sent]
        return result["embeddings"]

    return append, run


@pytest.mark.parametrize(
    ("cached", "bodies", "sent", "reused"),
    [
        ((), ("A", "B"), ("A", "B"), 0),
        ((), ("A", "A"), ("A",), 1),
        (("A",), ("A", "B"), ("B",), 1),
    ],
    ids=("multiple", "duplicate", "mixed"),
)
def test_index_worker_cold_and_warm_counts(index_worker, cached, bodies, sent, reused):
    """Compare new bodies, distinct input requests, cache reuse and warm work."""
    append, run = index_worker
    if cached:
        append(*cached)
        assert run(downloads=1, sent=cached).items() >= {"created": 1, "reused": 0, "pending": 0}.items()
    append(*bodies)
    assert run(downloads=len(bodies), sent=sent).items() >= {"created": len(sent), "reused": reused, "pending": 0}.items()
    assert run().items() >= {"created": 0, "reused": 0, "pending": 0}.items()


def test_index_worker_single_input_waits_for_provider_opt_in(index_worker):
    """Index offline, fill one pending input from stored text, then replay without work."""
    append, run = index_worker
    append("A")
    assert run(paid=False, downloads=1).items() >= {"pending": 1, "discovery_complete": True}.items()
    assert run(sent=("A",)).items() >= {"created": 1, "reused": 0, "pending": 0}.items()
    assert run().items() >= {"created": 0, "reused": 0, "pending": 0}.items()


def test_index_worker_reports_zero_pending_before_first_sweep_finishes(index_worker, monkeypatch):
    """Expose the distinction between an empty queue and completed discovery in CLI JSON."""
    monkeypatch.setattr("ish.account_indexing._EMBEDDING_RECHECK", 1)
    append, run = index_worker
    append("A", "B")
    assert run(downloads=2, sent=("A", "B")).items() >= {"pending": 0, "discovery_complete": False}.items()
    assert run().items() >= {"pending": 0, "discovery_complete": True}.items()


@pytest.mark.parametrize("observed", [False, True])
def test_completed_input_with_deleted_vector_recovers_after_restart(tmp_path, monkeypatch, observed):
    """Report a true miss offline and fill it once from the stored message."""
    from collections import Counter
    from unittest.mock import Mock

    from ish.account_indexing import embedding_adapter
    from ish.registry_embeddings import activate_new_messages, current_training_binding
    from ish.imap import parse_message

    registry, account = register_index_account(tmp_path, monkeypatch)
    message = FakeMailboxMessage("Recovery example", "sender@example.test", "", "Synthetic text")
    mailbox = IndexMailbox({"INBOX": {1: message}})
    profile = "openai/body-only-8192/text-embedding-ada-002/v1"
    binding = current_training_binding(registry, "owner", account)
    activate_new_messages(registry, "owner", account, binding, profile)
    provider = Mock(return_value=[[0.125] * 1536])
    monkeypatch.setattr("ish.registry_embeddings._send_embeddings", provider)
    key = tmp_path / "synthetic-provider-key"
    key.write_text("synthetic-provider")
    key.chmod(0o600)

    batches = Counter() if observed else None

    def index(registry, *, paid=False):
        select, ensure = embedding_adapter(key_file=key if paid else None, limit=int(paid), batch_outcomes=batches)
        return run_pass(registry, account, mailbox, select_profile=select, ensure_embeddings=ensure)

    assert index(registry, paid=True)["embeddings"].items() >= {"created": 1, "reused": 0, "pending": 0}.items()
    assert [command[0] for command in mailbox.commands].count("UID FETCH") == 1
    with registry._connect() as db:
        db.execute("DELETE FROM generated_training_vectors")
        assert db.execute("SELECT COUNT(*) FROM index_embedding_priority").fetchone() == (0,)
    provider.reset_mock()
    mailbox.commands.clear()

    restarted = type(registry)(registry.path)
    assert index(restarted)["embeddings"].items() >= {"created": 0, "reused": 0, "pending": 1}.items()
    provider.assert_not_called()
    assert index(restarted, paid=True)["embeddings"].items() >= {"created": 1, "reused": 0, "pending": 0}.items()
    assert provider.call_args.args[2] == [parse_message(message.raw_parts()).body]
    assert index(type(registry)(registry.path), paid=True)["embeddings"].items() >= {"created": 0, "reused": 0, "pending": 0}.items()
    provider.assert_called_once()
    assert all(command[0] not in ("UID SIZE", "UID FETCH") for command in mailbox.commands)

    assert batches == ({"response_ok": 2} if observed else None)
    with registry._connect(read_only=True) as db:
        assert db.execute("SELECT COUNT(*) FROM generated_training_vectors").fetchone() == (1,)
        assert db.execute("SELECT COUNT(*) FROM embedding_claims").fetchone() == (0,)


def test_progressive_discovery_reaches_late_missing_vector_after_restart(tmp_path, monkeypatch):
    """Distinguish a clean partial sweep from a drained queue."""
    from ish.account_indexing import embedding_adapter
    from ish.embedding_compatibility import PROFILES, embedding_input
    from ish.imap import parse_message
    from ish.index_library import scoped_id, store_content
    from ish.message import Message
    from ish.registry_embeddings import EmbeddingService, activate_new_messages, current_training_binding, set_profile, selection_in_scope

    registry, account = register_index_account(tmp_path, monkeypatch)
    messages = [FakeMailboxMessage("Synthetic", "sender", "", f"Body {i}") for i in range(3)]
    mailbox = IndexMailbox({"INBOX": dict(enumerate(messages, 1))})
    profile = "openai/body-only-8192/text-embedding-ada-002/v1"
    binding = current_training_binding(registry, "owner", account)
    activate_new_messages(registry, "owner", account, binding, profile)
    service = EmbeddingService(embed=lambda p, texts: [[0.125] * p.dimension for _ in texts],
                               allow_provider=True, limit=3)
    select, offline = embedding_adapter()
    assert run_pass(registry, account, mailbox, select_profile=select,
                    ensure_embeddings=service.ensure_embeddings)["embeddings"]["created"] == 3
    ordered = sorted((parse_message(item.raw_parts()) for item in messages), key=lambda message: message.hash())
    history = min((Message(None, "synthetic", None, "History", f"History {i}") for i in range(20)),
                  key=lambda message: message.hash())
    assert history.hash() < ordered[0].hash()
    last = ordered[-1]
    _, digest = embedding_input(last, PROFILES[profile])
    with registry._connect() as db:
        selection = selection_in_scope(db, "owner", account, binding)
        scope, _ = scoped_id(db, registry, "owner", account)
        history_key = store_content(db, scope, history)
        db.execute("UPDATE index_content SET payload=CAST(X'80' AS TEXT) WHERE scope=? AND hash=?", (scope, history_key))
        set_profile(db, selection, profile)
        db.execute("DELETE FROM generated_training_vectors WHERE input_digest=?", (digest,))
    monkeypatch.setattr("ish.account_indexing._EMBEDDING_RECHECK", 1)
    mailbox.commands.clear()
    for complete, pending in ((False, 0), (False, 0), (False, 0), (True, 1)):
        restarted = type(registry)(registry.path)
        result = run_pass(restarted, account, mailbox, select_profile=select, ensure_embeddings=offline)
        assert result["embeddings"]["discovery_complete"] is complete
        assert result["embeddings"]["pending"] == pending
        assert not result["backlog"]
    _, first_digest = embedding_input(ordered[0], PROFILES[profile])
    with registry._connect() as db:
        db.execute("DELETE FROM generated_training_vectors WHERE input_digest=?", (first_digest,))
    wrapped = run_pass(type(registry)(registry.path), account, mailbox,
                       select_profile=select, ensure_embeddings=offline)
    assert wrapped["embeddings"]["discovery_complete"] is True
    assert wrapped["embeddings"]["pending"] == 1
    wrapped = run_pass(type(registry)(registry.path), account, mailbox,
                       select_profile=select, ensure_embeddings=offline)
    assert wrapped["embeddings"]["pending"] == 2 and not wrapped["backlog"]
    assert not any(command[0] == "UID FETCH" for command in mailbox.commands)


@pytest.mark.parametrize("authorized", [False, True])
def test_new_uid_rechecks_completed_content_outside_background_audit(tmp_path, monkeypatch, authorized):
    """Treat an actual arrival as current work even when its content was already indexed."""
    from unittest.mock import Mock

    from ish.registry_embeddings import EmbeddingService, activate_new_messages, current_training_binding
    from ish.registry_embeddings import training_profile_selection
    from ish.imap import parse_message

    registry, account = register_index_account(tmp_path, monkeypatch)
    mail = FakeMailboxMessage("Synthetic", "sender@example.test", "", "Repeated delivery")
    mailbox = IndexMailbox({"INBOX": {1: mail}})
    profile = "openai/body-only-8192/text-embedding-ada-002/v1"
    binding = current_training_binding(registry, "owner", account)
    activate_new_messages(registry, "owner", account, binding, profile)
    provider = Mock(return_value=[[0.125] * 1536])

    def index(*, paid):
        """Start with a fresh registry and optional synthetic provider budget."""
        service = EmbeddingService(embed=provider, allow_provider=paid, limit=int(paid))
        return run_pass(type(registry)(registry.path), account, mailbox,
                        select_profile=training_profile_selection, ensure_embeddings=service.ensure_embeddings)

    assert index(paid=True)["embeddings"]["created"] == 1
    provider.reset_mock()
    with registry._connect() as db:
        db.execute("DELETE FROM generated_training_vectors")
    monkeypatch.setattr("ish.account_indexing._EMBEDDING_RECHECK", 0)
    mailbox.append("INBOX", mail)
    arrival = index(paid=authorized)
    assert arrival["indexed"] == 1
    assert arrival["embeddings"].items() >= {"created": int(authorized), "reused": 0, "pending": int(not authorized)}.items()
    if not authorized:
        provider.assert_not_called()
        assert index(paid=True)["embeddings"]["created"] == 1
    mailbox.commands.clear()
    assert index(paid=True)["embeddings"].items() >= {"created": 0, "reused": 0, "pending": 0}.items()
    assert all(call[0] not in ("UID SIZE", "UID FETCH") for call in mailbox.commands)
    provider.assert_called_once()
    assert provider.call_args.args[1] == [parse_message(mail.raw_parts()).body]


@pytest.mark.parametrize("damage", ["json", "content_key"])
def test_invalid_completed_input_never_blocks_or_bills_later_arrivals(tmp_path, monkeypatch, damage):
    """Skip corrupt entries during rechecks and during subsequent pending work."""
    from unittest.mock import Mock

    from ish.registry_embeddings import EmbeddingService, activate_new_messages, current_training_binding
    from ish.registry_embeddings import training_profile_selection
    from ish.imap import parse_message

    registry, account = register_index_account(tmp_path, monkeypatch)
    original = FakeMailboxMessage("Old", "a@example.test", "", "old body")
    mailbox = IndexMailbox({"INBOX": {1: original}})
    profile = "openai/body-only-8192/text-embedding-ada-002/v1"
    binding = current_training_binding(registry, "owner", account)
    activate_new_messages(registry, "owner", account, binding, profile)
    provider = Mock(side_effect=lambda _, texts: [[0.125] * 1536 for _ in texts])

    def index():
        """Use a fresh registry connection and a fresh provider budget for each pass."""
        service = EmbeddingService(embed=provider, allow_provider=True, limit=2)
        return run_pass(type(registry)(registry.path), account, mailbox,
                        select_profile=training_profile_selection, ensure_embeddings=service.ensure_embeddings)

    assert index()["embeddings"]["created"] == 1
    provider.reset_mock()
    with registry._connect() as db:
        if damage == "json":
            db.execute("UPDATE index_content SET payload='malformed json'")
        else:
            db.execute("UPDATE index_content SET payload=json_set(payload, '$[3]', 'different body')")

    for number in (1, 2):
        healthy = FakeMailboxMessage("New", "a@example.test", "", f"new body {number}")
        mailbox.append("INBOX", healthy)
        mailbox.commands.clear()
        result = index()
        assert result["status"] == "partial" and result["issues"] == ["embedding_cache_invalid"]
        assert result["embeddings"].items() >= {"created": 1, "reused": 0, "pending": 1}.items()
        assert provider.call_count == number
        assert provider.call_args.args[1] == [parse_message(healthy.raw_parts()).body]
        assert [command[0] for command in mailbox.commands].count("UID FETCH") == 1
    with registry._connect(read_only=True) as db:
        assert db.execute("SELECT COUNT(*) FROM embedding_claims").fetchone() == (0,)


def test_matching_decoded_index_key_allows_distinct_structured_inputs(tmp_path, monkeypatch):
    """A legitimate decoded key can coexist with its colliding legacy content key."""
    from unittest.mock import Mock

    from ish.embedding_compatibility import PROFILES, embedding_input
    from ish.registry_embeddings import EmbeddingService, activate_new_messages, current_training_binding
    from ish.registry_embeddings import training_profile_selection
    from ish.imap import parse_message

    registry, account = register_index_account(tmp_path, monkeypatch)
    messages = [FakeMailboxMessage("Subject", "sender", "recipient", "Synthetic text"),
                FakeMailboxMessage("Subject", "sende", "rrecipient", "Synthetic text")]
    parsed = [parse_message(item.raw_parts()) for item in messages]
    assert parsed[0].hash() == parsed[1].hash()
    profile = "openai/structured-message-v1/text-embedding-ada-002/v1"
    binding = current_training_binding(registry, "owner", account)
    activate_new_messages(registry, "owner", account, binding, profile)
    mailbox = IndexMailbox({"INBOX": dict(enumerate(messages, 1))})
    provider = Mock(return_value=[[0.125] * 1536] * 2)
    service = EmbeddingService(embed=provider, allow_provider=True, limit=2)
    result = run_pass(registry, account, mailbox, select_profile=training_profile_selection,
                      ensure_embeddings=service.ensure_embeddings)
    assert result["embeddings"].items() >= {"created": 2, "reused": 0, "pending": 0}.items()
    assert sorted(provider.call_args.args[1]) == sorted(embedding_input(item, PROFILES[profile])[0] for item in parsed)
    with registry._connect(read_only=True) as db:
        assert db.execute("SELECT COUNT(*) FROM index_content WHERE hash LIKE 'decoded-v1:%'").fetchone() == (1,)
    mailbox.commands.clear()
    result = run_pass(type(registry)(registry.path), account, mailbox, select_profile=training_profile_selection,
                      ensure_embeddings=service.ensure_embeddings)
    assert result["status"] == "complete" and result["embeddings"]["pending"] == 0
    assert all(command[0] not in ("UID SIZE", "UID FETCH") for command in mailbox.commands)
    provider.assert_called_once()


def test_full_unchanged_mailbox_and_flags_beyond_preview(tmp_path, monkeypatch):
    from ish.index_library import indexed_examples

    registry, account = register_index_account(tmp_path, monkeypatch)
    mailbox = synthetic_mailbox()
    for folder in DESTINATIONS:
        for i in range(10):
            mailbox.append(folder, FakeMailboxMessage(
                f"Read example {i} {folder}", "a@example.test", "b@example.test", "Read", {imapclient.SEEN},
            ))
    snapshot = deepcopy(mailbox.folders)
    for _ in range(3):
        assert run_pass(registry, account, mailbox)["status"] == "complete"
    indexed = list(indexed_examples(registry, "owner", account))
    assert len(indexed) == 99
    assert {copy.label for copy in indexed} == set(DESTINATIONS)
    assert mailbox.folders == snapshot
    assert {command[0] for command in mailbox.commands} == {"EXAMINE", "UID SEARCH", "UID FETCH", "UID SIZE"}
    assert ("EXAMINE", "Ignored") not in mailbox.commands
    assert run_pass(registry, account, mailbox)["embeddings"].items() >= {"pending": 99}.items()


def test_backlog_arrival_restart_and_interrupted_fetch(tmp_path, monkeypatch):
    from ish.account_registry import AccountRegistry
    from ish.index_library import indexed_examples

    registry, account = register_index_account(tmp_path, monkeypatch)
    mailbox = synthetic_mailbox()
    folder = DESTINATIONS[0]
    for i in range(120):
        mailbox.append(folder, FakeMailboxMessage(str(i), "a@example.test", "", "Synthetic"))
    original_fetch = mailbox.fetch

    def missing_fetch(uids, data):
        if mailbox.selected_folder == folder and data != ["RFC822.SIZE"]:
            return {}
        return original_fetch(uids, data)

    monkeypatch.setattr(mailbox, "fetch", missing_fetch)
    assert run_pass(registry, account, mailbox)["status"] == "partial"
    assert folder not in {copy.folder for copy in indexed_examples(registry, "owner", account)}
    monkeypatch.setattr(mailbox, "fetch", original_fetch)
    assert run_pass(registry, account, mailbox)["indexed"] == 40
    newest = mailbox.append(folder, FakeMailboxMessage("New mail", "a@example.test", "", "Arrived while indexing"))
    reopened = AccountRegistry(registry.path)
    run_pass(reopened, account, mailbox)
    indexed = [copy.uid for copy in indexed_examples(reopened, "owner", account) if copy.folder == folder]
    assert newest in indexed and len(indexed) < newest
    for _ in range(4):
        run_pass(reopened, account, mailbox)
    assert {copy.uid for copy in indexed_examples(reopened, "owner", account) if copy.folder == folder} == set(range(1, newest + 1))


def test_confirmed_correction_preserves_history_and_never_reembeds(tmp_path, monkeypatch):
    from functools import partial
    from ish import index_cli
    from ish.registry_embeddings import EmbeddingService, activate_new_messages, current_training_binding
    from ish.registry_embeddings import training_profile_selection
    from ish.index_library import confirm_correction, indexed_examples
    from ish.preview_runner import PreviewError

    registry, account = register_index_account(tmp_path, monkeypatch)
    mailbox = synthetic_mailbox()
    profile = "openai/body-only-8192/text-embedding-ada-002/v1"
    binding = current_training_binding(registry, "owner", account)
    activate_new_messages(registry, "owner", account, binding, profile)
    calls = []

    def embed(profile, texts):
        """Check that the requests are durable and the writer is released before I/O."""
        calls.append(texts)
        with registry._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            assert db.execute("SELECT COUNT(*) FROM embedding_claims").fetchone() == (len(texts),)
        return [[0.125] * profile.dimension for _ in texts]

    def index(registry):
        """Give each pass an independent provider budget, even during warm replay."""
        service = EmbeddingService(embed=embed, allow_provider=True, limit=9)
        return run_pass(registry, account, mailbox, select_profile=training_profile_selection,
                        ensure_embeddings=service.ensure_embeddings)

    assert index(registry)["embeddings"]["created"] == 9
    old_folder, new_folder = DESTINATIONS[:2]
    uid = mailbox.append(new_folder, mailbox.folders[old_folder][1])
    index(registry)

    rows = list(indexed_examples(registry, "owner", account))
    old = next(copy for copy in rows if copy.folder == old_folder)
    new = next(copy for copy in rows if copy.folder == new_folder and copy.uid == uid)
    assert old.state == new.state == "observed"
    assert (old.label, new.label) == (old_folder, new_folder)
    assert old.observation_id != new.observation_id
    del mailbox.folders[old_folder][1]
    index(registry)
    with pytest.raises(PreviewError, match="correction_evidence_unavailable"):
        confirm_correction(registry, "owner", account, old.observation_id, new.observation_id, 10,
                           connection=index_connection(mailbox))
    index(registry)
    mailbox.commands.clear()
    with registry._connect() as db:
        restore_old_queue_schema(db)

    def verify_after_upgrade(config, deadline):
        """Check that the first mailbox read sees the new queue schema."""
        with registry._connect(read_only=True) as db:
            assert db.execute("PRAGMA user_version").fetchone() == (10,)
        return index_connection(mailbox)(config, deadline)

    monkeypatch.setattr(index_cli, "confirm_correction", partial(confirm_correction, connection=verify_after_upgrade))
    args = ["--registry", str(registry.path), "--owner", "owner", "--account", account,
            "confirm", "--previous", str(old.observation_id), "--replacement", str(new.observation_id)]
    for _ in range(2):
        assert index_cli.main(args) == 0
    index(type(registry)(registry.path))
    assert not any(command[0] in ("UID SIZE", "UID FETCH") for command in mailbox.commands)
    corrected = list(indexed_examples(registry, "owner", account))
    labels = {copy.observation_id: (copy.label, copy.state) for copy in corrected}
    assert labels[old.observation_id] == (None, "retired")
    assert labels[new.observation_id] == (new_folder, "manual_correction")
    assert len(corrected) == 10
    assert [len(texts) for texts in calls] == [9]


def test_scope_and_revision_are_rechecked_before_commit(tmp_path, monkeypatch):
    from ish.account_configuration import AccountConfigurationService, ConfigurationError
    from ish.index_library import indexed_examples

    registry, first = register_index_account(tmp_path, monkeypatch)
    _, second = register_index_account(tmp_path, monkeypatch, username="second@example.test")
    _, foreign = register_index_account(tmp_path, monkeypatch, owner="other")
    mailbox = synthetic_mailbox()
    for owner, account in (("owner", first), ("owner", second), ("other", foreign)):
        assert run_pass(registry, account, mailbox, owner=owner)["indexed"] == 9
    with pytest.raises(ConfigurationError, match="not found"):
        list(indexed_examples(registry, "other", first))
    groups = [{row.observation_id for row in indexed_examples(registry, owner, account)}
              for owner, account in (("owner", first), ("owner", second), ("other", foreign))]
    assert len(set.union(*groups)) == 27
    assert run_pass(registry, foreign, mailbox)["status"] == "account_not_found"

    service = AccountConfigurationService(registry)
    fetch = mailbox.fetch

    def rebind_after_fetch(uids, data):
        result = fetch(uids, data)
        if data != ["RFC822.SIZE"]:
            current = service.resolve("owner", first)
            service.update("owner", first, current.revision, dict(username="rebound", password="synthetic"))
        return result

    mailbox.append(DESTINATIONS[0], FakeMailboxMessage("Never persisted", "a@example.test", "", "Synthetic"))
    monkeypatch.setattr(mailbox, "fetch", rebind_after_fetch)
    assert run_pass(registry, first, mailbox)["status"] == "configuration_changed"
    assert not list(indexed_examples(registry, "owner", first))
    with registry._connect(read_only=True) as db:
        assert db.execute("SELECT COUNT(*) FROM index_observations").fetchone() == (27,)


def test_folder_removal_and_generation_change_preserve_prior_labels(tmp_path, monkeypatch):
    from ish.index_library import indexed_examples

    registry, account = register_index_account(tmp_path, monkeypatch)
    mailbox = synthetic_mailbox()
    folder = DESTINATIONS[0]
    # Place a sparse UID outside the first historical window.
    mailbox.folders[folder][4097] = FakeMailboxMessage("Sparse", "a@example.test", "", "Synthetic")
    mailbox.next_uids[folder] = 4098
    for _ in range(3):
        run_pass(registry, account, mailbox)
    old = [row for row in indexed_examples(registry, "owner", account) if row.folder == folder]
    assert {row.uid for row in old} == {1, 4097}

    select = mailbox.select_folder
    mailbox.folders[folder][4098] = FakeMailboxMessage("Racing", "a@example.test", "", "Synthetic")
    mailbox.next_uids[folder] += 1
    fetch = mailbox.fetch

    def reset_mid_fetch(uids, fields):
        data = fetch(uids, fields)
        if mailbox.selected_folder == folder and fields != ["RFC822.SIZE"]:
            mailbox.validities[folder] += 1
        return data

    monkeypatch.setattr(mailbox, "fetch", reset_mid_fetch)
    assert "uidvalidity_changed" in run_pass(registry, account, mailbox)["issues"]
    assert len([row for row in indexed_examples(registry, "owner", account) if row.folder == folder]) == 2
    monkeypatch.setattr(mailbox, "fetch", fetch)

    def interrupted_list():
        raise OSError("Synthetic LIST failure")

    removed = mailbox.folders.pop(folder)
    with monkeypatch.context() as patch:
        patch.setattr(mailbox, "list_folders", interrupted_list)
        assert run_pass(registry, account, mailbox)["status"] == "discovery_failed"
    assert list(indexed_examples(registry, "owner", account))
    run_pass(registry, account, mailbox)
    assert all(row.label == folder for row in indexed_examples(registry, "owner", account) if row.folder == folder)
    mailbox.folders[folder] = {1: removed[4098]}
    mailbox.next_uids[folder] = 2
    assert mailbox.select_folder == select
    run_pass(registry, account, mailbox)
    rows = [row for row in indexed_examples(registry, "owner", account) if row.folder == folder]
    assert {(row.uidvalidity, row.uid) for row in rows} == {(1, 1), (1, 4097), (2, 1)}
    assert all(row.absent_checks == 0 for row in rows)


def test_concurrent_passes_and_pending_provider_retry(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    registry, account = register_index_account(tmp_path, monkeypatch)
    mailbox = synthetic_mailbox()
    entered, finish = Event(), Event()
    requests = []

    def interrupted(*, candidates, **_):
        requests.append(len(candidates))
        entered.set()
        assert finish.wait(5)
        raise RuntimeError("No details in output")

    from ish.registry_embeddings import EmbeddingService, activate_new_messages, current_training_binding, training_profile_selection

    profile = "openai/body-only-8192/text-embedding-3-small/v1"
    binding = current_training_binding(registry, "owner", account)
    activate_new_messages(registry, "owner", account, binding, profile)
    service = EmbeddingService(embed=lambda p, texts: [[0.125] * p.dimension for _ in texts],
                               allow_provider=True, limit=20)
    selected = dict(select_profile=training_profile_selection)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run_pass, registry, account, mailbox, ensure_embeddings=interrupted, **selected)
        try:
            assert entered.wait(5)
            assert run_pass(registry, account, mailbox, **selected)["status"] == "configuration_busy"
        finally:
            finish.set()
        result = future.result(timeout=5)
    assert result["embeddings"]["pending"] == 9
    assert result["status"] == "partial" and result["issues"] == ["embedding_request_failed"]
    assert requests == [9]
    restarted = type(registry)(registry.path)
    retried = run_pass(restarted, account, mailbox, ensure_embeddings=service.ensure_embeddings, **selected)
    assert retried["embeddings"].items() >= {"created": 9, "reused": 0, "pending": 0}.items()
    assert run_pass(restarted, account, mailbox, **selected)["embeddings"]["pending"] == 0


@pytest.mark.parametrize(("damage", "receipt"), [
    (None, "exact"), (None, "missing"), (None, "wrong_first"), (None, "wrong_last"),
    ("altered", "exact"), ("{", "exact"), (b"\xff", "exact"),
])
def test_index_reads_move_destination_independently(tmp_path, monkeypatch, damage, receipt):
    import json

    from ish.account_configuration import AccountConfigurationService
    from ish.account_mailbox import mailbox_binding
    from ish.embedding_compatibility import PROFILES
    from ish.imap import parse_message
    from ish.index_library import indexed_examples
    from ish.move_store import MoveStore
    from ish.registry_embeddings import EmbeddingService, activate_new_messages, training_profile_selection

    registry, account = register_index_account(tmp_path, monkeypatch)
    mailbox = synthetic_mailbox()
    destination = DESTINATIONS[0]
    original = FakeMailboxMessage("Sorted", "a@example.test", "", "Synthetic", {b"\\Flagged"})
    source_uid = mailbox.append("INBOX", original)
    store = MoveStore(registry)
    config = AccountConfigurationService(registry).resolve("owner", account)
    binding = mailbox_binding(config.values)
    profile = "openai/body-only-8192/text-embedding-3-small/v1"
    activate_new_messages(registry, "owner", account, binding, profile)
    sends = []

    def embed(selected, texts):
        sends.extend(texts)
        return [[0.125] * selected.dimension for _ in texts]

    def index():
        service = EmbeddingService(embed=embed, allow_provider=True, limit=20)
        return run_pass(registry, account, mailbox, select_profile=training_profile_selection,
                        ensure_embeddings=service.ensure_embeddings)

    if receipt == "missing":
        mailbox.next_uids[destination] = 8789
    assert index()["status"] == "complete"
    result = store.publish("owner", account, {
        "_mailbox_binding": binding, "_configuration_revision": config.revision,
        "_destination_generations": {destination: 1}, "decisions": [
            {"source_folder": "INBOX", "uidvalidity": 1, "uid": source_uid, "destination": destination},
        ],
    }, automatic=True)
    # This fixture records the result of a separate pass. Indexing never invokes the move service.
    proposal = result["decisions"][0]["proposal_id"]
    operation, created = store.start("owner", account, result["preview_id"], [proposal], "test", automatic=True)
    assert created
    unrelated = FakeMailboxMessage("Genuine arrival", "sender", "", "Unrelated", {b"\\Flagged"})
    moved = mailbox.folders["INBOX"].pop(source_uid)
    if receipt == "missing":
        mailbox.next_uids[destination] += 1
    first_uid = mailbox.next_uids[destination]
    reported_uid = {"missing": 8789, "wrong_last": first_uid + 1}.get(receipt, first_uid)
    if receipt == "wrong_first":
        unrelated_uid = mailbox.append(destination, unrelated)
    else:
        destination_uid = mailbox.append(destination, moved)
    if receipt in ("exact", "missing"):
        unrelated_uid = mailbox.append(destination, unrelated)
    if receipt == "missing":
        assert destination_uid == 8790
    with registry._connect() as db:
        db.execute("UPDATE sorting_items SET status='applied', destination_uid=? WHERE operation_id=?",
                   (reported_uid, operation))
        if damage is not None:
            scope, key, payload = db.execute(
                """SELECT scope, hash, payload FROM index_observations JOIN index_content USING (scope, hash)
                   WHERE folder='INBOX' AND uid=?""", (source_uid,),
            ).fetchone()
            if damage == "altered":
                fields = json.loads(payload)
                fields[-1] = "wrong moved body"
                damage = json.dumps(fields)
            db.execute(
                "UPDATE index_content SET payload=? WHERE scope=? AND hash=?", (damage, scope, key),
            )
    fetched = []
    fetch = mailbox.fetch

    def trace_fetch(uids, fields):
        response = fetch(uids, fields)
        if BODY_KEY.replace(b"BODY[", b"BODY.PEEK[") in fields:
            fetched.extend(uids)
        return response

    monkeypatch.setattr(mailbox, "fetch", trace_fetch)
    mailbox.commands.clear()
    sends.clear()
    added = index()["indexed"]
    if receipt.startswith("wrong"):
        assert added == 1
        first, = (row for row in indexed_examples(registry, "owner", account)
                  if row.folder == destination and row.uid == first_uid)
        assert first.label is None
        if receipt == "wrong_first":
            destination_uid = mailbox.append(destination, moved)
        else:
            unrelated_uid = mailbox.append(destination, unrelated)
        added += index()["indexed"]
    assert added == 2
    assert sends == [PROFILES[profile].text(parse_message(unrelated.raw_parts()))]
    assert sorted(fetched) == sorted((destination_uid, unrelated_uid))
    if damage is not None:
        with registry._connect(read_only=True) as db:
            assert db.execute("SELECT payload FROM index_content WHERE scope=? AND hash=?", (scope, key)).fetchone() == (
                damage,
            )
    unrelated_item, = (row for row in indexed_examples(registry, "owner", account)
                       if row.folder == destination and row.uid == unrelated_uid)
    assert unrelated_item.message.body == parse_message(unrelated.raw_parts()).body
    if receipt.startswith("wrong"):
        assert unrelated_item.label is None
    elif damage is None:
        assert unrelated_item.label == destination
    assert mailbox.folders[destination][destination_uid].flags == {b"\\Flagged"}
    item, = (row for row in indexed_examples(registry, "owner", account)
             if row.folder == destination and row.uid == destination_uid)
    assert item.message.body == parse_message(original.raw_parts()).body
    assert item.state == ("ish_move" if receipt == "exact" else "uncertain_placement")
    assert item.label is None
    if receipt == "wrong_first":
        # Simulate the RC2 substitution under the wrong receipt UID.
        with registry._connect() as db:
            scope, key = db.execute(
                "SELECT scope, hash FROM index_observations WHERE folder='INBOX' AND uid=?", (source_uid,),
            ).fetchone()
            db.execute("UPDATE index_observations SET hash=? WHERE scope=? AND folder=? AND uid=?",
                       (key, scope, destination, reported_uid))
    registry = type(registry)(registry.path)
    mailbox.commands.clear()
    sends.clear()
    assert index()["indexed"] == 0
    assert sends == [] and not any(command[0] in ("UID SIZE", "UID FETCH") for command in mailbox.commands)
    if receipt == "wrong_first":
        labels = {row.uid: row.label for row in indexed_examples(registry, "owner", account)
                  if row.folder == destination}
        assert labels[destination_uid] is None and labels[reported_uid] is None
        with registry._connect(read_only=True) as db:
            assert db.execute("SELECT destination_uid FROM sorting_items WHERE operation_id=?", (operation,)).fetchone() == (
                reported_uid,
            )


def test_store_content_preserves_an_unreadable_alternate_slot(tmp_path, monkeypatch):
    from ish.index_library import decoded_content_key, encode_index_content, initialize_library, scoped_id, store_content
    from ish.message import Message
    from ish.preview_runner import PreviewError

    registry, account = register_index_account(tmp_path, monkeypatch)
    message = Message(8, "sender", None, "Synthetic", "Body")
    alternate = decoded_content_key(encode_index_content(message))
    with registry._connect() as db:
        initialize_library(db)
        scope, _ = scoped_id(db, registry, "owner", account, create=True)
        occupied = [(message.hash(), b"\xff"), (alternate, "{")]
        db.executemany("INSERT INTO index_content VALUES (?, ?, ?)", ((scope, key, data) for key, data in occupied))
        with pytest.raises(PreviewError, match="index_content_conflict"):
            store_content(db, scope, message)
        assert db.execute("SELECT hash, payload FROM index_content WHERE scope=? ORDER BY hash", (scope,)).fetchall() == (
            sorted(occupied)
        )


def test_oversized_uid_is_visible_and_does_not_block_older_mail(tmp_path, monkeypatch):
    from ish.account_indexing import MESSAGE_BYTES
    from ish.index_library import indexed_examples

    registry, account = register_index_account(tmp_path, monkeypatch)
    mailbox = synthetic_mailbox()
    folder = DESTINATIONS[0]
    large = mailbox.append(folder, FakeMailboxMessage("Large", "a@example.test", "", "Synthetic"))
    raw_fetch = mailbox.fetch

    def reported_size(uids, data):
        if mailbox.selected_folder == folder and large in uids:
            assert data == ["RFC822.SIZE"]
            sizes = raw_fetch(uids, data)
            sizes[large][b"RFC822.SIZE"] = MESSAGE_BYTES + 1
            return sizes
        return raw_fetch(uids, data)

    monkeypatch.setattr(mailbox, "fetch", reported_size)
    result = run_pass(registry, account, mailbox)
    assert result["status"] == "partial" and result["oversized_pending"] == 1
    assert result["indexed"] == 9
    assert large not in {row.uid for row in indexed_examples(registry, "owner", account) if row.folder == folder}
    from ish.sorting_preview import preview_account

    page = preview_account(registry, "owner", account)
    coverage = next(item for item in page["coverage"] if item["folder"] == folder)
    assert coverage["status"] == "partial" and coverage["last_success_at"] is None
    del mailbox.folders[folder][large]
    assert run_pass(registry, account, mailbox)["oversized_pending"] == 0


@pytest.mark.parametrize("gap", ["oversized", "unreadable", None])
def test_drained_history_uses_normal_cadence_with_staggered_gaps(tmp_path, monkeypatch, gap):
    """Retry unresolved bodies across restarts without making empty sweeps fast."""
    from ish.account_indexing import MESSAGE_BYTES, embedding_adapter
    from ish.registry_embeddings import EmbeddingService, activate_new_messages, current_training_binding

    monkeypatch.setattr("ish.account_indexing.UID_WINDOW", 8)
    registry, account = register_index_account(tmp_path, monkeypatch)
    profile = "openai/body-only-8192/text-embedding-3-small/v1"
    activate_new_messages(registry, "owner", account, current_training_binding(registry, "owner", account), profile)
    mailbox = synthetic_mailbox()
    blocked = set(DESTINATIONS[:2]) if gap else set()
    for folder, high in zip(DESTINATIONS[:2], (25, 33), strict=True):
        mailbox.folders[folder][high] = mailbox.folders[folder][1]
        mailbox.next_uids[folder] = high + 1
    fetch = mailbox.fetch

    def fetch_gap(uids, fields):
        rows = fetch(uids, fields)
        if mailbox.selected_folder in blocked and 1 in uids:
            if gap == "oversized" and fields == ["RFC822.SIZE"]:
                rows[1][b"RFC822.SIZE"] = MESSAGE_BYTES + 1
            if gap == "unreadable" and fields != ["RFC822.SIZE"]:
                del rows[1]
        return rows

    monkeypatch.setattr(mailbox, "fetch", fetch_gap)
    select, offline = embedding_adapter()
    prepared = EmbeddingService(embed=lambda profile, texts: [[.125] * profile.dimension for _ in texts],
                                allow_provider=True, limit=64)

    def poll(ensure=offline):
        return run_pass(type(registry)(registry.path), account, mailbox,
                        select_profile=select, ensure_embeddings=ensure)

    assert poll(prepared.ensure_embeddings)["backlog"]
    empty_catchup = poll()
    assert empty_catchup["indexed"] == empty_catchup["embeddings"]["pending"] == 0
    assert empty_catchup["backlog"]
    for _ in range(24):
        poll()
    with registry._connect(read_only=True) as db:
        assert db.execute("SELECT COUNT(*) FROM embedding_claims").fetchone() == (0,)
    results = [poll() for _ in range(8)]
    for result in results:
        assert result["status"] == ("partial" if gap else "complete")
        assert result["oversized_pending"] == (2 if gap == "oversized" else 0)
        assert result["unreadable_pending"] == (2 if gap == "unreadable" else 0)
        assert result["embeddings"]["pending"] == result["indexed"] == 0
        assert result["embeddings"]["discovery_complete"]
    assert not any(result["backlog"] for result in results)

    if gap:
        folder = DESTINATIONS[0]
        mailbox.next_uids[folder] += 9
        mailbox.append(folder, FakeMailboxMessage("Arrival", "a@example.test", "", "Synthetic new input"))
        assert poll()["backlog"]
        for folder in blocked:
            del mailbox.folders[folder][1]
        blocked.clear()
        for _ in range(8):
            result = poll()
            if result["status"] == "complete":
                break
        assert result["status"] == "complete"
        assert result["oversized_pending"] == result["unreadable_pending"] == 0


def test_index_cli_help_in_fresh_process():
    import subprocess
    import sys

    result = subprocess.run([sys.executable, "-m", "ish", "index", "--help"], check=True,
                            capture_output=True, text=True)
    assert "observations" in result.stdout
    assert "confirm" in result.stdout


@pytest.mark.parametrize(("command", "maximum"), [("once", 16), ("poll", 64)])
def test_index_cli_requires_provider_opt_in_and_explicit_limit(tmp_path, monkeypatch, command, maximum):
    """Check that the supervisor defaults offline and enforces each command's input limit."""
    from unittest.mock import Mock

    from ish import index_cli

    poll = Mock(return_value=0)
    monkeypatch.setattr(index_cli, "_poll", poll)
    monkeypatch.setattr(index_cli.signal, "signal", Mock())
    base = ["--registry", str(tmp_path / "index.sqlite"), "--owner", "owner", "--account", "account", command]
    key = tmp_path / "provider-key"
    provider = ["--embedding-key-file", str(key)]
    for options in (
        [*provider, "--embedding-limit", "1"], ["--allow-provider", *provider],
        ["--allow-provider", "--embedding-limit", "1"],
        ["--allow-provider", *provider, "--embedding-limit", "0"],
        ["--allow-provider", *provider, "--embedding-limit", str(maximum + 1)],
    ):
        with pytest.raises(SystemExit) as exc:
            index_cli.main(base + options)
        assert exc.value.code == 2
    poll.assert_not_called()
    assert index_cli.main(base) == 0
    options = dict(poll.call_args.kwargs)
    assert ("monitor" in options) == (command == "poll")
    options.pop("monitor", None)
    assert options == {"once": command == "once", "key_file": None, "limit": 0}
    assert index_cli.main(base + ["--allow-provider", *provider, "--embedding-limit", str(maximum)]) == 0
    options = dict(poll.call_args.kwargs)
    assert ("monitor" in options) == (command == "poll")
    options.pop("monitor", None)
    assert options == {"once": command == "once", "key_file": key, "limit": maximum}


def test_scheduled_index_uses_account_cadence_without_move_settings(tmp_path, monkeypatch):
    from ish import index_cli
    from ish.account_configuration import AccountConfigurationService

    registry, account = register_index_account(tmp_path, monkeypatch)
    service = AccountConfigurationService(registry)
    times = []

    class StopAfterFirstWait:
        """Capture a scheduled delay and stop the supervisor."""
        def is_set(self):
            return bool(times)

        def wait(self, delay):
            times.append(delay)

    backlog = False

    def invoke(module, args, *, timeout):
        assert module == "ish.index_cli"
        assert args == [str(registry.path), "owner", account, None, 0]
        assert timeout == index_cli.PASS_SECONDS + 5
        return {"status": "complete", "backlog": backlog}

    monkeypatch.setattr(index_cli, "run_bounded", invoke)
    monkeypatch.setattr(index_cli.time, "monotonic", lambda: 200)
    for expected in [30, 90]:
        times.clear()
        assert index_cli._poll(registry, "owner", account, StopAfterFirstWait(), once=False) == 0
        assert times == [expected]
        snapshot = service.resolve("owner", account)
        assert not snapshot.automation["automatic_sorting"]
        service.update("owner", account, snapshot.revision, dict(poll_interval_seconds=90))

    backlog = True
    times.clear()
    assert index_cli._poll(registry, "owner", account, StopAfterFirstWait(), once=False) == 0
    assert times == [0.1]


def test_arrival_tail_does_not_skip_the_contiguous_cursor(tmp_path, monkeypatch):
    from ish.index_library import indexed_examples

    registry, account = register_index_account(tmp_path, monkeypatch)
    mailbox = synthetic_mailbox()
    folder = DESTINATIONS[0]
    for i in range(32):
        mailbox.append(folder, FakeMailboxMessage(f"History {i}", "a@example.test", "", "Synthetic"))
    run_pass(registry, account, mailbox)
    arrivals = {mailbox.append(folder, FakeMailboxMessage(f"Arrival {i}", "a@example.test", "", "Synthetic"))
                for i in range(145)}
    run_pass(registry, account, mailbox)

    def indexed_uids():
        return {row.uid for row in indexed_examples(registry, "owner", account) if row.folder == folder}

    after_first = indexed_uids()
    assert {min(arrivals), max(arrivals)} <= after_first
    assert arrivals - after_first
    run_pass(registry, account, mailbox)
    run_pass(registry, account, mailbox)
    assert arrivals <= indexed_uids()


def test_correction_refuses_stale_replacement_outside_reconciliation_window(tmp_path, monkeypatch):
    from ish.index_library import confirm_correction, indexed_examples
    from ish.preview_runner import PreviewError

    registry, account = register_index_account(tmp_path, monkeypatch)
    mailbox = synthetic_mailbox()
    former, destination = DESTINATIONS[:2]
    run_pass(registry, account, mailbox)
    raw = mailbox.folders[former].pop(1)
    target_uid = mailbox.append(destination, raw)
    run_pass(registry, account, mailbox)
    rows = list(indexed_examples(registry, "owner", account))
    old, = [row for row in rows if row.folder == former]
    target, = [row for row in rows if row.folder == destination and row.uid == target_uid]

    del mailbox.folders[destination][target_uid]
    mailbox.next_uids[destination] = 1_000_001
    assert run_pass(registry, account, mailbox)["status"] == "complete"
    state = {row.observation_id: row for row in indexed_examples(registry, "owner", account)}
    assert state[old.observation_id].absent_checks == 2
    assert state[target.observation_id].absent_checks == 0
    with pytest.raises(PreviewError, match="correction_evidence_unavailable"):
        confirm_correction(registry, "owner", account, old.observation_id, target.observation_id, 10,
                           connection=index_connection(mailbox))
    with registry._connect(read_only=True) as db:
        assert db.execute("SELECT COUNT(*) FROM index_corrections").fetchone() == (0,)

    # A new exact UID can be verified without waiting for a full sparse-folder sweep.
    fresh_uid = mailbox.append(destination, raw)
    run_pass(registry, account, mailbox)
    fresh, = [row for row in indexed_examples(registry, "owner", account)
              if row.folder == destination and row.uid == fresh_uid]
    original_search = mailbox.search

    def incomplete_search(criteria):
        if mailbox.selected_folder == destination:
            with registry._connect() as db:
                db.execute("BEGIN IMMEDIATE")  # The confirmation must hold no registry writer.
            raise OSError("Synthetic interrupted UID search")
        return original_search(criteria)

    with monkeypatch.context() as patch:
        patch.setattr(mailbox, "search", incomplete_search)
        with pytest.raises(PreviewError, match="correction_evidence_unavailable"):
            confirm_correction(registry, "owner", account, old.observation_id, fresh.observation_id, 11,
                               connection=index_connection(mailbox))
    with registry._connect(read_only=True) as db:
        assert db.execute("SELECT COUNT(*) FROM index_corrections").fetchone() == (0,)

    snapshot = deepcopy(mailbox.folders)
    mailbox.commands.clear()
    confirm_correction(registry, "owner", account, old.observation_id, fresh.observation_id, 11,
                       connection=index_connection(mailbox))
    assert mailbox.folders == snapshot
    assert {command[0] for command in mailbox.commands} == {"EXAMINE", "UID SEARCH"}
    assert ("UID SEARCH", "UID", f"{fresh_uid}:{fresh_uid}") in mailbox.commands
    saved = {row.observation_id: row.state for row in indexed_examples(registry, "owner", account)}
    assert saved[old.observation_id] == "retired" and saved[fresh.observation_id] == "manual_correction"

    # A retry returns the saved correction without consulting any newer mailbox state.
    mailbox.commands.clear()
    confirm_correction(registry, "owner", account, old.observation_id, fresh.observation_id, 11,
                       connection=index_connection(mailbox))
    assert not mailbox.commands


@pytest.mark.parametrize("prior_complete", [False, True])
def test_preview_coverage_waits_for_contiguous_arrivals(tmp_path, monkeypatch, prior_complete):
    """Report a hole between the newest indexed message and the arrivals cursor."""
    from ish.sorting_preview import preview_account

    registry, account = register_index_account(tmp_path, monkeypatch)
    message = FakeMailboxMessage("Synthetic", "sender@example.test", "", "Synthetic")
    mailbox = IndexMailbox({"INBOX": {1: message, 2049: message}})
    run_pass(registry, account, mailbox)
    if prior_complete:
        run_pass(registry, account, mailbox)
    prior, = preview_account(registry, "owner", account)["coverage"]
    assert bool(prior["last_success_at"]) == prior_complete

    mailbox.folders["INBOX"].update({5000: message, 9000: message})
    mailbox.next_uids["INBOX"] = 9001
    snapshot = deepcopy(mailbox.folders)
    run_pass(registry, account, mailbox)
    restarted = type(registry)(registry.path)
    result = preview_account(restarted, "owner", account)
    assert result["model_status"] == "model_missing"
    uids = {row["uid"] for row in result["decisions"]}
    assert 9000 in uids and 5000 not in uids
    coverage, = result["coverage"]
    assert coverage["status"] == "partial" and not coverage["live_checked"]
    assert coverage["last_success_at"] == prior["last_success_at"]

    for _ in range(10):
        run_pass(restarted, account, mailbox)
        result = preview_account(restarted, "owner", account)
        coverage, = result["coverage"]
        if coverage["status"] == "indexed":
            break
    assert coverage["status"] == "indexed"
    assert coverage["last_success_at"] != prior["last_success_at"]
    assert {row["uid"] for row in result["decisions"]} == {1, 2049, 5000, 9000}
    assert mailbox.folders == snapshot


def test_preview_coverage_uses_uidnext_from_final_verification(tmp_path, monkeypatch):
    """Do not record a complete scan when mail arrives during a verified window."""
    from ish.sorting_preview import preview_account

    registry, account = register_index_account(tmp_path, monkeypatch)
    message = FakeMailboxMessage("Synthetic", "sender@example.test", "", "Synthetic")
    mailbox = IndexMailbox({"INBOX": {1: message}})
    run_pass(registry, account, mailbox)
    before, = preview_account(registry, "owner", account)["coverage"]
    search = mailbox.search

    def arriving_search(criteria):
        uids = search(criteria)
        mailbox.append("INBOX", message)
        return uids

    monkeypatch.setattr(mailbox, "search", arriving_search)
    run_pass(registry, account, mailbox)
    result = preview_account(registry, "owner", account)
    coverage, = result["coverage"]
    assert coverage["status"] == "partial" and coverage["last_success_at"] == before["last_success_at"]
    assert {row["uid"] for row in result["decisions"]} == {1}
    monkeypatch.setattr(mailbox, "search", search)
    snapshot = deepcopy(mailbox.folders)
    run_pass(type(registry)(registry.path), account, mailbox)
    healed = preview_account(registry, "owner", account)
    assert {row["uid"] for row in healed["decisions"]} == {1, 2}
    assert healed["coverage"][0]["status"] == "indexed"
    assert mailbox.folders == snapshot


def test_underreported_bodies_finish_across_restart_without_refetching_cached_prefix(tmp_path, monkeypatch):
    from ish.account_registry import AccountRegistry
    from ish.index_library import indexed_examples

    registry, account = register_index_account(tmp_path, monkeypatch)
    mailbox = synthetic_mailbox()
    raw = {}
    for number in range(3):
        message = FakeMailboxMessage(f"Large {number}", "sender@example.test", "", "Synthetic", {imapclient.FLAGGED})
        uid = mailbox.append("INBOX", message)
        header = message.raw_parts()[HEADER_KEY]
        raw[uid] = {HEADER_KEY: header, BODY_KEY: header + b"\r\n" + b"x" * (2_900_000 - len(header) - 2)}
    fetch = mailbox.fetch
    requests = []

    def underestimate(uids, fields):
        if mailbox.selected_folder != "INBOX":
            return fetch(uids, fields)
        if fields == ["RFC822.SIZE"]:
            return {uid: {b"RFC822.SIZE": 1_350_000} for uid in uids}
        assert set(fields) == {key.replace(b"BODY[", b"BODY.PEEK[", 1) for key in (BODY_KEY, HEADER_KEY)}
        requests.append(list(uids))
        return {uid: raw[uid] for uid in uids}

    monkeypatch.setattr(mailbox, "fetch", underestimate)
    assert run_pass(registry, account, mailbox)["status"] == "complete"
    assert requests == [[3, 2, 1]]
    assert {row.uid for row in indexed_examples(registry, "owner", account) if row.folder == "INBOX"} == {2, 3}
    reopened = AccountRegistry(registry.path)
    assert run_pass(reopened, account, mailbox)["status"] == "complete"
    assert {row.uid for row in indexed_examples(reopened, "owner", account) if row.folder == "INBOX"} == {1, 2, 3}
    run_pass(reopened, account, mailbox)
    assert requests == [[3, 2, 1], [1]]
    assert all(message.flags == {imapclient.FLAGGED} for message in mailbox.folders["INBOX"].values())


def test_bad_uid_is_bounded_and_later_mail_is_indexed_after_restart(tmp_path, monkeypatch):
    from ish.account_registry import AccountRegistry
    from ish.registry_embeddings import EmbeddingService, activate_new_messages, current_training_binding
    from ish.registry_embeddings import training_profile_selection
    from ish.index_cli import main
    from ish.index_library import indexed_examples

    registry, account = register_index_account(tmp_path, monkeypatch)
    mailbox = synthetic_mailbox()
    binding = current_training_binding(registry, "owner", account)
    activate_new_messages(registry, "owner", account, binding, "openai/body-only-8192/text-embedding-3-small/v1")
    sent = set()

    def embed(profile, texts):
        assert not sent.intersection(texts)
        sent.update(texts)
        return [[0.25] * profile.dimension for _ in texts]

    def index(current):
        service = EmbeddingService(embed=embed, allow_provider=True, limit=64)
        return run_pass(current, account, mailbox, select_profile=training_profile_selection,
                        ensure_embeddings=service.ensure_embeddings)

    for number in range(3):
        mailbox.append("INBOX", FakeMailboxMessage(f"Message {number}", "a@example.test", "", "Body", {imapclient.SEEN}))
    fetch = mailbox.fetch
    bad_requests = []

    def partial(uids, fields):
        parts = fetch(uids, fields)
        if mailbox.selected_folder == "INBOX" and fields != ["RFC822.SIZE"] and 2 in uids:
            bad_requests.append(2)
            parts[2][BODY_KEY + b"<0>"] = parts[2].pop(BODY_KEY)
        return parts

    monkeypatch.setattr(mailbox, "fetch", partial)
    first = index(registry)
    assert first["status"] == "partial" and first["unreadable_pending"] == 1
    assert {row.uid for row in indexed_examples(registry, "owner", account) if row.folder == "INBOX"} == {1, 3}
    reopened = AccountRegistry(registry.path)
    for _ in range(4):
        assert index(reopened)["status"] == "partial"
    exhausted = len(bad_requests)
    assert exhausted <= 6
    new = mailbox.append("INBOX", FakeMailboxMessage("Later", "a@example.test", "", "Arrived", {imapclient.SEEN}))
    assert index(reopened)["unreadable_pending"] == 1
    assert len(bad_requests) == exhausted
    assert {row.uid for row in indexed_examples(reopened, "owner", account) if row.folder == "INBOX"} == {1, 3, new}
    with reopened._connect(read_only=True) as db:
        assert db.execute("SELECT completed_high FROM index_coverage WHERE folder='INBOX'").fetchone() == (None,)
    assert all(message.flags == {imapclient.SEEN} for message in mailbox.folders["INBOX"].values())
    monkeypatch.setattr(mailbox, "fetch", fetch)
    with registry._connect() as db:
        restore_old_queue_schema(db)
    assert main(["--registry", str(registry.path), "--owner", "owner", "--account", account,
                 "retry-unreadable"]) == 0
    assert index(reopened)["unreadable_pending"] == 0
    assert {row.uid for row in indexed_examples(reopened, "owner", account) if row.folder == "INBOX"} == {1, 2, 3, new}
    assert len(sent) == 13


def test_tagged_size_failure_and_empty_grouped_body_reply_isolate_search_uids(tmp_path, monkeypatch):
    from imapclient.exceptions import IMAPClientError
    from ish.account_registry import AccountRegistry
    from ish.index_library import indexed_examples

    registry, account = register_index_account(tmp_path, monkeypatch)
    mailbox = IndexMailbox({"INBOX": {}})
    for number in range(3):
        mailbox.append("INBOX", FakeMailboxMessage(f"Item {number}", "sender@example.test", "", "Synthetic", {imapclient.SEEN}))
    fetch = mailbox.fetch
    size_attempts = []
    body_attempts = []

    def fragmented(uids, fields):
        if fields == ["RFC822.SIZE"]:
            size_attempts.append(tuple(uids))
            if 2 in uids:
                raise IMAPClientError("metadata unavailable for this UID")
        else:
            body_attempts.append(tuple(uids))
            if len(uids) > 1:
                return {}
        return fetch(uids, fields)

    monkeypatch.setattr(mailbox, "fetch", fragmented)
    result = run_pass(registry, account, mailbox)
    assert result["status"] == "partial" and result["unreadable_pending"] == 1
    assert {row.uid for row in indexed_examples(registry, "owner", account)} == {1, 3}
    assert (2,) in size_attempts and (1,) in body_attempts and (3,) in body_attempts
    reopened = AccountRegistry(registry.path)
    for _ in range(4):
        assert run_pass(reopened, account, mailbox)["unreadable_pending"] == 1
    attempts = len(size_attempts)
    new = mailbox.append("INBOX", FakeMailboxMessage("Later", "sender@example.test", "", "New", {imapclient.SEEN}))
    assert run_pass(reopened, account, mailbox)["unreadable_pending"] == 1
    assert size_attempts[attempts:] == [(new,)]
    assert {row.uid for row in indexed_examples(reopened, "owner", account)} == {1, 3, new}
    assert all(message.flags == {imapclient.SEEN} for message in mailbox.folders["INBOX"].values())


def test_abort_ends_index_session_before_trying_other_folders(tmp_path, monkeypatch):
    from imapclient.exceptions import IMAPClientAbortError

    registry, account = register_index_account(tmp_path, monkeypatch)
    mailbox = synthetic_mailbox()
    commands = []

    def interrupted(uids, fields):
        commands.append((mailbox.selected_folder, tuple(uids), fields))
        raise IMAPClientAbortError("Disconnected")

    monkeypatch.setattr(mailbox, "fetch", interrupted)
    result = run_pass(registry, account, mailbox)
    assert result == {"status": "index_pass_failed"}
    assert len(commands) == 1
