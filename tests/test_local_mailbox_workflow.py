from copy import deepcopy
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, call

import imapclient
import numpy as np
import yaml

from fake_imap import FakeImapClient, FakeMailboxMessage
from ish import imap as imap_mod
from ish.app import ISH
from ish.classification_service import ClassificationService
from ish.db import SQLiteCache
from ish.imap import ImapHandler
from ish.message_repository import MessageRepository


class ConfidentReceiptsClassifier:
    classes_ = ["Archive/Receipts", "Later"]

    def predict_proba(self, samples):
        return [[0.93, 0.07] for _ in samples]


def test_classification_workflow_uses_local_mailbox_without_live_imap(tmp_path, monkeypatch):
    monkeypatch.setattr(imap_mod.time, "sleep", lambda _: None)
    fake_client = FakeImapClient.from_yaml(
        "tests/fixtures/mailboxes/basic_receipts.yaml"
    )
    handler = ImapHandler(settings=None)
    handler._ImapHandler__imap_conn = fake_client
    handler._ImapHandler__capabilities = ["MOVE"]

    cache = SQLiteCache(str(tmp_path / "cache.sqlite"))
    repository = MessageRepository(cache=cache, imap_conn_provider=lambda: handler)
    service = ClassificationService(
        imap_conn_provider=lambda: handler,
        get_embeddings=lambda folder, uids: {uid: np.array([1.0, 0.0]) for uid in uids},
        get_messages=repository.get_messages,
        model_file="unused.pkl",
        max_source_messages=10,
        interactive=False,
        dry_run=False,
        exit_event=Event(),
    )
    service.set_move_targets(ConfidentReceiptsClassifier.classes_)
    service.classifier = ConfidentReceiptsClassifier()

    moved, skipped = service.classify_messages(["INBOX"])

    assert (moved, skipped) == (1, 0)
    assert list(fake_client.folders["INBOX"]) == [1]
    assert list(fake_client.folders["Archive/Receipts"]) == [2]
    assert imapclient.SEEN not in fake_client.folders["Archive/Receipts"][2].flags

    msg_hash = cache.get_hash("INBOX", 2)
    cached = cache.get_message_by_hash(msg_hash)
    assert cached.subject == "Receipt"
    assert "Thanks for your order." in cached.body


def test_simulation_trains_and_indexes_without_changing_shared_mailbox(
    tmp_path, monkeypatch, caplog
):
    monkeypatch.setenv("ISH_CONFIG_PATH", str(tmp_path))
    monkeypatch.setattr(ISH, "_exit_event", Event())
    monkeypatch.setattr(imap_mod.time, "sleep", lambda _: None)
    settings_file = tmp_path / "settings.yaml"
    config = {
        "host": "imap.example.test",
        "username": "user",
        "openai_api_key": "test-key",
        "source_folders": ["INBOX"],
        "destination_folders": ["Archive/Receipts", "Later"],
    }
    settings_file.write_text(yaml.safe_dump(config), encoding="utf-8")
    live = ISH()
    settings_file.write_text(yaml.safe_dump({**config, "dry_run": True}), encoding="utf-8")
    simulation = ISH(dry_run=False)

    mailbox = FakeImapClient.from_yaml("tests/fixtures/mailboxes/basic_receipts.yaml")
    for folder, subject in [("Archive/Receipts", "Receipt"), ("Later", "Reminder")]:
        for uid in (1, 2):
            mailbox.folders.setdefault(folder, {})[uid] = FakeMailboxMessage(
                subject, "sender@example.test", "user@example.test", f"Sample {uid}"
            )
    original_folders = deepcopy(mailbox.folders)
    client = Mock(wraps=mailbox, login=Mock(), logout=Mock())
    monkeypatch.setattr(imapclient, "IMAPClient", lambda *args, **kwargs: client)

    def create_embeddings(input, model):
        return SimpleNamespace(
            data=[
                SimpleNamespace(embedding=[float("Receipt" in text)])
                for text in input
            ]
        )

    openai = Mock()
    openai.embeddings.create.side_effect = create_embeddings
    monkeypatch.setattr("ish.app.OpenAI", lambda **kwargs: openai)

    try:
        with caplog.at_level("INFO", logger="ish"):
            assert simulation.run() == 0

        assert not live.dry_run
        assert simulation.dry_run
        assert simulation.moved == 0
        assert "Would move 1 from INBOX to Archive/Receipts" in caplog.text
        assert mailbox.folders == original_folders
        assert client.select_folder.call_args_list == [
            call("Archive/Receipts", True),
            call("Later", True),
            call("INBOX", True),
        ]
        assert len(client.fetch.call_args_list) == 3
        for fetch_call in client.fetch.call_args_list:
            assert fetch_call.args[1] == [
                b"BODY.PEEK[HEADER.FIELDS (SUBJECT FROM TO CC BCC)]",
                b"BODY.PEEK[]",
            ]
        for command in (
            client.move, client.copy, client.add_flags, client.remove_flags, client.uid_expunge
        ):
            command.assert_not_called()

        msg_hash = simulation._cache.get_hash("INBOX", 2)
        assert simulation._cache.get_embedding(msg_hash, simulation._embedding_profile) is not None
        assert live._cache.get_hash("INBOX", 2) is None
        assert (tmp_path / "data" / "simulation" / "model.pkl").is_file()
        assert not (tmp_path / "data" / "model.pkl").exists()
    finally:
        simulation.close()
        live.close()


def test_daemon_refreshes_targets_and_recovers_without_using_stale_model(tmp_path, monkeypatch):
    """Exercise live-mode decisions across five polls using only the in-memory mailbox."""
    monkeypatch.setenv("ISH_CONFIG_PATH", str(tmp_path))
    (tmp_path / "settings.yaml").write_text(yaml.safe_dump({
        "source_folders": [{"name": "inbox", "include_subfolders": True}],
        "destination_folders": [{"name": "INBOX/Work", "include_subfolders": True}],
    }))
    event = Event()
    monkeypatch.setattr(ISH, "_exit_event", event)
    monkeypatch.setattr(imap_mod.time, "sleep", lambda _: None)
    app = ISH(daemon=True)
    monkeypatch.setattr(app, "connect", lambda: True)

    def message(subject, uid):
        return FakeMailboxMessage(subject, "a@example.test", "b@example.test", f"Sample {uid}")

    mailbox = FakeImapClient({
        "INBOX": {10: message("Invoice", 10)},
        "INBOX/Work/A": {i: message("Invoice", i) for i in [1, 2]},
        "INBOX/Work/B": {i: message("Memo", i) for i in [1, 2]},
    })
    client = Mock(wraps=mailbox)
    handler = app._ISH__imap_conn
    monkeypatch.setattr(handler, "_ImapHandler__imap_conn", client)
    monkeypatch.setattr(handler, "_ImapHandler__capabilities", ["MOVE"])
    monkeypatch.setattr(app._embedding_store, "_embedder",
                        lambda texts: [np.array([float("Invoice" in text)]) for text in texts])
    trained = Mock(wraps=app.learn_folders)
    monkeypatch.setattr(app, "learn_folders", trained)
    classify = Mock(wraps=app.classify_messages)
    monkeypatch.setattr(app, "classify_messages", classify)
    poll = 0

    def advance(_):
        nonlocal poll
        poll += 1
        if poll == 1:
            assert client.move.call_args_list == [call([10], "INBOX/Work/A")]
            mailbox.folders["INBOX/New"] = {11: message("Invoice", 11)}
        elif poll == 2:
            assert client.move.call_args == call([11], "INBOX/Work/A")
            assert classify.call_args_list == [call(["INBOX"]), call(["INBOX", "INBOX/New"])]
            assert set(mailbox.folders["INBOX/Work/A"]) == {1, 2, 10, 11}
            assert client.move.call_count == 2
            assert trained.call_count == 1  # Source-only change.
            mailbox.folders["INBOX/Work/A/Child"] = {}
            mailbox.folders["INBOX/New"][12] = message("Invoice", 12)
            client.list_folders.side_effect = OSError("Temporary LIST failure")
        elif poll == 3:
            assert client.move.call_count == 2
            assert app.move_messages("INBOX/New", {"INBOX/Work/A": [{"uid": 12}]}) == 0
            client.list_folders.side_effect = None
        elif poll == 4:
            assert client.move.call_count == 2  # New leaf has no training examples.
            assert 12 in mailbox.folders["INBOX/New"]
            mailbox.folders["INBOX/Work/A/Child"] = {i: message("Invoice", i) for i in [1, 2]}
        else:
            assert poll == 5
            assert client.move.call_args == call([12], "INBOX/Work/A/Child")
            assert trained.call_count == 3
            event.set()

    monkeypatch.setattr(event, "wait", advance)
    try:
        assert app.run() == 0
        assert client.list_folders.call_count == 5
    finally:
        app.close()
