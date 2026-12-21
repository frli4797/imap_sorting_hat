"""Offline account preview fixtures and read-only mailbox invariants."""

import json
import os
import subprocess
import sys
import time
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock, call
from uuid import uuid4

import numpy as np
import pytest
import yaml
from werkzeug.serving import make_server

from fake_imap import FakeImapClient, FakeMailboxMessage
from ish.account_api import create_app
from ish.account_registry import AccountRegistry
from ish.imap import BODY_KEY, HEADER_KEY


class PreviewMailbox(FakeImapClient):
    """Model a UID-aware server that records reads and makes unsafe fetches observable."""

    def __init__(self, folders, generation):
        super().__init__(folders)
        self.generation = generation
        self.readonly = None
        self.selections = []
        self.fetches = []
        self.searches = []

    def select_folder(self, folder, readonly=False):
        assert folder in self.folders
        super().select_folder(folder, readonly)
        self.readonly = readonly
        self.selections.append((folder, readonly))
        return {
            b"UIDVALIDITY": self.generation,
            b"UIDNEXT": max(self.folders[folder], default=0) + 1,
        }

    def folder_status(self, folder, fields):
        return {b"UIDVALIDITY": self.generation}

    def search(self, criteria=None):
        self.searches.append((self.selected_folder, tuple(criteria)))
        operands = list(criteria)
        index = operands.index("UID")
        ranges = [tuple(map(int, segment.split(":"))) for segment in operands[index + 1].split(",")]
        return [uid for uid in super().search(criteria) if any(start <= uid <= end for start, end in ranges)]

    def fetch(self, uids, data):
        self.fetches.append((self.selected_folder, tuple(uids), tuple(data)))
        if not self.readonly or any(item != b"INTERNALDATE" and not item.startswith(b"BODY.PEEK[") for item in data):
            self.add_flags(uids, [b"\\Seen"])
        parts = super().fetch(uids, data)
        return {
            uid: {
                **{key + b"<0>": message[key] for key in (HEADER_KEY, BODY_KEY)},
                **({b"INTERNALDATE": datetime(2026, 12, 19, 10, 30, tzinfo=timezone(timedelta(hours=1)))}
                   if b"INTERNALDATE" in data else {}),
            }
            for uid, message in parts.items()
        }

    def login(self, username, password):
        pass

    def shutdown(self):
        pass


def message(subject, flags=()):
    """Build a reproducible message with sensitive fixture content."""
    return FakeMailboxMessage(subject, "private@example.test", "recipient@example.test",
                              "private mail body", set(flags))


def sampled_preview(registry, owner, account, **kwargs):
    """Supply legacy simulation decisions to exercise existing approval and UI tests."""
    from ish import sorting_preview
    from ish.move_store import MoveStore

    config, revision = sorting_preview.sorting_account_config(registry, owner, account)
    MoveStore(registry).learn_mailbox_binding(config)
    result = sorting_preview.simulate_sorting(config, time.monotonic() + 20, **kwargs)
    return result | {"_configuration_revision": revision}


@pytest.fixture
def preview_fixture(tmp_path, monkeypatch):
    from ish import sorting_preview

    monkeypatch.setenv("ISH_ALLOWED_IMAP_HOSTS", "alice.example.test,bob.example.test")
    monkeypatch.delenv("ISH_CLASSIFICATION_PROBABILITY_THRESHOLD", raising=False)
    monkeypatch.delenv("ISH_CLASSIFICATION_RUNNER_UP_GAP_THRESHOLD", raising=False)
    root = tmp_path / "legacy"
    root.mkdir()
    registry = AccountRegistry(tmp_path / "registry.sqlite")
    entries, tokens, mailboxes, clients = [], [], [], {}
    for name, generation, left, right in (
        ("alice", 31, "Invoice", "Memo"), ("bob", 82, "Memo", "Invoice"),
    ):
        data = root / name
        data.mkdir()
        (data / "simulation").mkdir()
        for filename in ("cache.sqlite", "model.pkl", "msgs.db", "simulation/cache.sqlite",
                         "simulation/model.pkl"):
            (data / filename).write_bytes(b"existing data")
        config = data / "settings.yaml"
        config.write_text(yaml.safe_dump({
            "host": f"{name}.example.test", "username": name, "password": "mail-secret",
            "openai_api_key": "embedding-secret", "data_directory": str(data),
            "source_folders": [{"name": "INBOX", "include_subfolders": True}],
            "destination_folders": [{"name": "INBOX/Work", "include_subfolders": True}],
            "classification_probability_threshold": 0.65,
            "classification_runner_up_gap_threshold": 0.15,
        }))
        entries.append(registry.bootstrap(name, "Work", config))
        tokens.append(registry.issue_token(name))
        mailbox = PreviewMailbox({
            "INBOX": {1: message("Invoice"), 2: message("Ambiguous", [b"\\Flagged"]),
                      3: message("Already read", [b"\\Seen"])},
            "INBOX/Work/A": {1: message(left), 2: message(left, [b"\\Flagged"])},
            "INBOX/Work/B": {1: message(right), 2: message(right, [b"\\Seen"])},
        }, generation)
        mailboxes.append(mailbox)
        clients[f"{name}.example.test"] = Mock(wraps=mailbox)

    def fake_embeddings(*, input, model, timeout):
        assert 0 < timeout <= sorting_preview.DEADLINE_SECONDS
        def vector(text):
            if "Subject: Ambiguous" in text:
                return [0, 1]
            return [0, 0] if "Subject: Invoice" in text else [1, 1]
        return SimpleNamespace(data=[
            SimpleNamespace(index=index, embedding=vector(text)) for index, text in enumerate(input)
        ])

    embeddings = Mock(side_effect=fake_embeddings)
    imap_factory = Mock(side_effect=lambda host, **kwargs: clients[host])
    monkeypatch.setattr("ish.account_mailbox.imapclient.IMAPClient", imap_factory)
    monkeypatch.setattr(sorting_preview, "OpenAI", Mock(return_value=SimpleNamespace(
        embeddings=SimpleNamespace(create=embeddings), close=Mock(),
    )))
    run = Mock(wraps=sampled_preview)
    app = create_app(registry.path, secure_cookie=False, preview_runner=run)
    return SimpleNamespace(app=app, registry=registry, accounts=entries, tokens=tokens, mailboxes=mailboxes,
                           clients=clients, runner=run, root=root, embeddings=embeddings,
                           imap_factory=imap_factory)


def request_preview(client, account, token=None, *, include_review=False):
    """Invoke the authenticated preview route as an HTTP client would."""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    query = {"include_review": "true"} if include_review else {}
    return client.post(f"/v1/accounts/{account}/sorting-preview", headers=headers, json={}, query_string=query)


def test_review_context_stays_in_the_authorized_preview(preview_fixture, caplog):
    """Review overlapping UIDs with the right mailbox data and no stored text."""
    fixture = preview_fixture
    alice, bob = fixture.accounts
    fixture.mailboxes[1].folders["INBOX"][1].body = "second mailbox only"
    snapshots = [deepcopy(mailbox.folders) for mailbox in fixture.mailboxes]
    with fixture.app.test_client() as client:
        assert request_preview(client, bob.id, fixture.tokens[0], include_review=True).status_code == 404
        fixture.runner.assert_not_called()
        for index, (account, token) in enumerate(zip((alice, bob), fixture.tokens)):
            response = request_preview(client, account.id, token, include_review=True)
            assert response.status_code == 200 and response.headers["Cache-Control"] == "no-store"
            rows = {row["uid"]: row for row in response.json["decisions"]}
            assert rows[1]["review"] == {
                "sender": "private@example.test", "subject": "Invoice",
                "received_at": "2026-12-19T09:30:00+00:00",
                "excerpt": ("private mail body", "second mailbox only")[index],
            }
            assert rows[2]["review"]["subject"] == "Ambiguous" and not rows[2].get("proposal_id")
            history = client.get(
                f"/v1/accounts/{account.id}/previews/{response.json['preview_id']}",
                headers={"Authorization": f"Bearer {token}"},
            )
            assert history.status_code == 200
            assert history.json["proposals"][0]["proposal_id"] == rows[1]["proposal_id"]
            assert "review" not in history.json["proposals"][0]
            mailbox = fixture.mailboxes[index]
            assert len(mailbox.fetches) == 3
            assert all(readonly for _, readonly in mailbox.selections)
            source, uids, fields = mailbox.fetches[0]
            assert source == "INBOX" and set(uids) == {1, 2}
            assert fields == (
                b"BODY.PEEK[HEADER.FIELDS (SUBJECT FROM TO CC BCC)]<0.4096>",
                b"BODY.PEEK[]<0.65536>", b"INTERNALDATE",
            )
            assert all(b"INTERNALDATE" not in fields for _, _, fields in mailbox.fetches[1:])
    with fixture.registry._connect() as db:
        persisted = "\n".join(db.iterdump())
    for text in ("private@example.test", "private mail body", "second mailbox only", "Invoice"):
        assert text not in persisted and text not in caplog.text
    assert [mailbox.folders for mailbox in fixture.mailboxes] == snapshots


def test_review_handles_partial_mime_and_leaves_scoring_input_unchanged(preview_fixture):
    """Decode bounded plain text and leave unusable display fields empty."""
    fixture = preview_fixture
    account, token = fixture.accounts[0].id, fixture.tokens[0]
    mailbox = fixture.mailboxes[0]
    headers = (
        b"From: =?utf-8?Q?Jos=C3=A9?= <sender@example.test>\r\n"
        b"Subject: =?utf-8?Q?Invoice_=E2=9C=93?= " + b"S" * 700 + b"\r\n"
        b"Date: Sat, 01 Jan 2000 01:00:00 +0000\r\n"
    )
    multipart = (
        b"Content-Type: multipart/alternative; boundary=example\r\n\r\n"
        b"--example\r\nContent-Type: text/html\r\n\r\n<img src='https://invalid.test'>\r\n"
        b"--example\r\nContent-Type: text/plain; charset=utf-8\r\n"
        b"Content-Transfer-Encoding: quoted-printable\r\n\r\nCaf=C3=A9 " + b"X" * 70000
    )

    def fetch(uids, fields):
        messages = mailbox.fetch(uids, fields)
        if mailbox.selected_folder == "INBOX":
            # Simulate oversized literals, a truncated multipart and invalid metadata.
            messages[1][HEADER_KEY + b"<0>"] = headers
            messages[1][BODY_KEY + b"<0>"] = multipart
            messages[2][HEADER_KEY + b"<0>"] = b"Subject: =?bogus?Q?Bad=FF?=\r\n"
            messages[2][BODY_KEY + b"<0>"] = (
                b"Content-Type: text/html; charset=utf-8\r\n\r\n"
                b"<script>hidden</script><p>Caf&eacute; HTML only</p><img src='https://invalid.test'>"
            )
            messages[2][b"INTERNALDATE"] = b"invalid date"
        return messages

    fixture.clients["alice.example.test"].fetch.side_effect = fetch
    with fixture.app.test_client() as client:
        default = request_preview(client, account, token)
        assert default.status_code == 200
        embedding_inputs = fixture.embeddings.call_args_list
        fixture.embeddings.reset_mock()
        reviewed = request_preview(client, account, token, include_review=True)
    assert reviewed.status_code == 200
    assert fixture.embeddings.call_args_list
    assert [entry.kwargs["input"] for entry in fixture.embeddings.call_args_list] == [
        entry.kwargs["input"] for entry in embedding_inputs
    ]
    rows = {row["uid"]: row["review"] for row in reviewed.json["decisions"]}
    assert rows[1]["sender"] == "José <sender@example.test>"
    assert rows[1]["subject"] == "Invoice ✓ " + "S" * 229 + "…"
    assert rows[1]["excerpt"] == "Café " + "X" * 314 + "…"
    assert rows[1]["received_at"] == "2026-12-19T09:30:00+00:00"
    assert rows[2] == {"sender": None, "subject": "Bad�", "received_at": None, "excerpt": "Café HTML only"}


def test_preview_preserves_mailbox_and_legacy_data_with_overlapping_uids(preview_fixture, caplog):
    fixture = preview_fixture
    snapshots = [deepcopy(mailbox.folders) for mailbox in fixture.mailboxes]
    disk = {path: path.read_bytes() for path in fixture.root.rglob("*") if path.is_file()}
    with fixture.app.test_client() as client:
        for index, (account, token) in enumerate(zip(fixture.accounts, fixture.tokens)):
            response = request_preview(client, account.id, token)
            assert response.status_code == 200
            result = response.json
            assert result["account_id"] == account.id
            assert result["counts"] == {"examined": 2, "proposed": 1, "skipped": 1, "training": 4}
            assert result["limit_reached"] is False
            decisions = {decision["uid"]: decision for decision in result["decisions"]}
            assert set(decisions) == {1, 2}
            for decision in decisions.values():
                assert decision["source_folder"] == "INBOX"
                assert decision["uidvalidity"] == (31, 82)[index]
                assert "review" not in decision
            assert decisions[1]["destination"] == ("INBOX/Work/A", "INBOX/Work/B")[index]
            assert decisions[1]["reason"] == "confident"
            assert decisions[1]["confidence"] > 0.65
            assert decisions[2]["destination"] is None
            assert decisions[2]["reason"] in ("low_confidence", "ambiguous")
            for secret in ("private mail body", "private@example.test", "mail-secret", "embedding-secret"):
                assert secret not in response.get_data(as_text=True)
                assert secret not in caplog.text

    assert [mailbox.folders for mailbox in fixture.mailboxes] == snapshots
    assert {path: path.read_bytes() for path in fixture.root.rglob("*") if path.is_file()} == disk
    for mailbox, imap in zip(fixture.mailboxes, fixture.clients.values()):
        assert all(readonly for _, readonly in mailbox.selections)
        assert {folder for folder, _, _ in mailbox.fetches} == {
            "INBOX", "INBOX/Work/A", "INBOX/Work/B",
        }
        assert all(field.startswith(b"BODY.PEEK[") for _, _, fields in mailbox.fetches for field in fields)
        assert [folder for folder, criteria in mailbox.searches if "UNSEEN" in criteria] == ["INBOX"]
        mutation_names = {
            "move", "copy", "store", "uid_store", "add_flags", "remove_flags",
            "set_flags", "expunge", "uid_expunge",
        }
        assert not {call[0] for call in imap.mock_calls}.intersection(mutation_names)
    assert fixture.embeddings.called


def test_preview_denials_do_not_open_account_resources(preview_fixture):
    fixture = preview_fixture
    alice, bob = fixture.accounts
    with fixture.app.test_client() as client:
        for token in (None, "invalid"):
            assert request_preview(client, alice.id, token).status_code == 401
        foreign = request_preview(client, bob.id, fixture.tokens[0])
        unknown = request_preview(client, str(uuid4()), fixture.tokens[0])
        assert foreign.status_code == unknown.status_code == 404
        assert foreign.data == unknown.data
        # A cookie-authenticated POST without JSON must not trigger an embedding request.
        client.post("/session", headers={"Authorization": f"Bearer {fixture.tokens[0]}"})
        assert client.post(f"/v1/accounts/{alice.id}/sorting-preview").status_code == 415
    fixture.runner.assert_not_called()
    fixture.imap_factory.assert_not_called()
    fixture.embeddings.assert_not_called()


def test_preview_refreshes_hierarchy_without_reusing_stale_destinations(preview_fixture):
    fixture = preview_fixture
    mailbox = fixture.mailboxes[0]
    with fixture.app.test_client() as client:
        account = fixture.accounts[0].id
        token = fixture.tokens[0]
        first = request_preview(client, account, token)
        assert {item["uid"]: item["destination"] for item in first.json["decisions"]}[1] == "INBOX/Work/A"
        leaf = "INBOX/Work/A/New"
        mailbox.folders[leaf] = {1: message("Invoice"), 2: message("Invoice")}
        mailbox.folders["INBOX/Work/A"][1].flags.add(b"\\Seen")
        mailbox.folders["INBOX/Work/A"][2].flags.add(b"\\Seen")
        snapshot = deepcopy(mailbox.folders)
        second = request_preview(client, account, token)
        assert second.status_code == 200
        assert {item["uid"]: item["destination"] for item in second.json["decisions"]}[1] == leaf
        assert mailbox.folders == snapshot
    assert fixture.clients["alice.example.test"].list_folders.call_args_list == [call(), call()]


def test_renamed_source_and_scanned_empty_folder_are_distinct(preview_fixture):
    fixture = preview_fixture
    mailbox = fixture.mailboxes[0]
    for item in mailbox.folders["INBOX"].values():
        item.flags.add(b"\\Seen")
    with fixture.app.test_client() as client:
        def preview():
            return request_preview(client, fixture.accounts[0].id, fixture.tokens[0])

        empty = preview()
        assert empty.status_code == 200 and empty.json["decisions"] == []
        assert mailbox.selections == [("INBOX", True)]
        mailbox.folders["Renamed"] = mailbox.folders.pop("INBOX")

        unresolved = preview()
        assert unresolved.status_code == 422 and unresolved.json["code"] == "sources_unavailable"
        assert mailbox.selections == [("INBOX", True)]
    fixture.embeddings.assert_not_called()


@pytest.mark.parametrize(("environment", "expected"), [
    ({}, {1: "confident", 2: "confident"}),
    ({"ISH_CLASSIFICATION_PROBABILITY_THRESHOLD": "1.0"}, {1: "low_confidence", 2: "low_confidence"}),
    ({"ISH_CLASSIFICATION_RUNNER_UP_GAP_THRESHOLD": "0.6"}, {1: "confident", 2: "ambiguous"}),
])
def test_preview_applies_threshold_overrides_over_yaml(preview_fixture, monkeypatch, environment, expected):
    from ish import sorting_preview

    for key, value in environment.items():
        monkeypatch.setenv(key, value)
    classifier = Mock(
        classes_=["INBOX/Work/A", "INBOX/Work/B"],
        # The preview reads newest UID first.
        **{"predict_proba.return_value": [[0.75, 0.25], [0.96, 0.04]]},
    )
    monkeypatch.setattr(sorting_preview, "fit_classifier", Mock(return_value=classifier))
    with preview_fixture.app.test_client() as client:
        response = request_preview(client, preview_fixture.accounts[0].id, preview_fixture.tokens[0])
    assert response.status_code == 200
    decisions = {item["uid"]: item for item in response.json["decisions"]}
    assert decisions[1]["confidence"] == 0.96
    assert {uid: item["reason"] for uid, item in decisions.items()} == expected
    assert {uid for uid, item in decisions.items() if item["destination"]} == {
        uid for uid, reason in expected.items() if reason == "confident"
    }


@pytest.mark.parametrize("per_destination", [2, 4], ids=["sparse", "calibrated"])
def test_sorter_and_preview_fit_and_predict_identically(preview_fixture, monkeypatch, tmp_path, per_destination):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import RandomForestClassifier

    from ish import sorting_preview
    from ish.embedding_store import EMBEDDING_INPUT_PROFILE
    from ish.training_manager import TrainingManager

    fixture = preview_fixture
    mailbox = fixture.mailboxes[0]
    destinations = ["INBOX/Work/A", "INBOX/Work/B"]
    sorter_rows = {}
    for folder, subject, vector in zip(destinations, ["Invoice", "Memo"], [[0., 0.], [1., 1.]]):
        mailbox.folders[folder] = {uid: message(subject) for uid in range(1, per_destination + 1)}
        sorter_rows[folder] = {
            uid: np.array(vector) for uid in range(per_destination, 0, -1)
        }

    imap = SimpleNamespace(search=lambda folder, _: list(sorter_rows[folder]))
    model_file = tmp_path / "sorter-model.pkl"
    sorter = TrainingManager(
        imap_conn_provider=lambda: imap,
        get_embeddings=lambda folder, uids: {uid: sorter_rows[folder][uid] for uid in uids},
        get_cache_embeddings=lambda folder: {},
        model_file=str(model_file),
        max_learn_messages=per_destination,
        exit_event=Event(),
        embedding_profile=EMBEDDING_INPUT_PROFILE,
    )
    sorter_fit = Mock(wraps=sorter._train_classifier)
    monkeypatch.setattr(sorter, "_train_classifier", sorter_fit)
    actual_fit = sorting_preview.fit_classifier
    preview_models = []

    def record_preview_fit(X_train, y_train):
        model = actual_fit(X_train, y_train)
        preview_models.append(model)
        return model

    preview_fit = Mock(side_effect=record_preview_fit)
    monkeypatch.setattr(sorting_preview, "fit_classifier", preview_fit)
    with fixture.app.test_client() as client:
        result = request_preview(client, fixture.accounts[0].id, fixture.tokens[0])
    assert result.status_code == 200 and result.json["counts"]["training"] == 2 * per_destination
    assert not model_file.exists()

    sorter_model = sorter.learn_folders(destinations)
    assert model_file.is_file()
    expected = RandomForestClassifier if per_destination == 2 else CalibratedClassifierCV
    assert type(sorter_model) is type(preview_models[0]) is expected
    for preview_rows, sorter_input in zip(preview_fit.call_args.args, sorter_fit.call_args.args):
        np.testing.assert_array_equal(preview_rows, sorter_input)
    probes = [[0., 0.], [0., 1.], [1., 1.]]
    np.testing.assert_allclose(preview_models[0].predict_proba(probes), sorter_model.predict_proba(probes))
    decisions = {item["uid"]: item for item in result.json["decisions"]}
    assert decisions[1]["confidence"] == pytest.approx(max(sorter_model.predict_proba([probes[0]])[0]))


def test_empty_preview_and_upstream_failures_are_distinct(preview_fixture):
    fixture = preview_fixture
    mailbox = fixture.mailboxes[0]
    imap = fixture.clients["alice.example.test"]
    with fixture.app.test_client() as client:
        def preview():
            return request_preview(client, fixture.accounts[0].id, fixture.tokens[0])

        for item in mailbox.folders["INBOX"].values():
            item.flags.add(b"\\Seen")
        empty = preview()
        assert empty.status_code == 200 and empty.json["decisions"] == []
        fixture.embeddings.assert_not_called()

        imap.list_folders.return_value = []
        failure = preview()
        assert failure.status_code == 502 and failure.json["code"] == "discovery_failed"
        imap.list_folders.side_effect = mailbox.list_folders
        mailbox.generation = 0
        failure = preview()
        assert failure.status_code == 502 and failure.json["code"] == "uidvalidity_unavailable"

        mailbox.generation = 31
        mailbox.folders["INBOX"][1].flags.clear()
        mailbox.folders["INBOX/Work/A"].clear()
        failure = preview()
        assert failure.status_code == 422 and failure.json["code"] == "training_unavailable"


def test_preview_bounds_search_training_and_source_fetches(preview_fixture):
    from ish.sorting_preview import MAX_SOURCE_MESSAGES, MAX_TRAINING_PER_DESTINATION, UID_WINDOW

    fixture = preview_fixture
    mailbox = fixture.mailboxes[0]
    for uid in range(UID_WINDOW + 10, UID_WINDOW + 10 + MAX_SOURCE_MESSAGES + 2):
        mailbox.folders["INBOX"][uid] = message("Invoice")
    for folder in ("INBOX/Work/A", "INBOX/Work/B"):
        subject = next(iter(mailbox.folders[folder].values())).subject
        for uid in range(3, MAX_TRAINING_PER_DESTINATION + 4):
            mailbox.folders[folder][uid] = message(subject)

    snapshot = deepcopy(mailbox.folders)
    with fixture.app.test_client() as client:
        response = request_preview(client, fixture.accounts[0].id, fixture.tokens[0])
    assert response.status_code == 200 and response.json["limit_reached"]
    counts = response.json["counts"]
    assert counts["examined"] == MAX_SOURCE_MESSAGES
    assert counts["training"] == 2 * MAX_TRAINING_PER_DESTINATION
    assert sum(len(uids) for folder, uids, _ in mailbox.fetches if folder == "INBOX") <= MAX_SOURCE_MESSAGES
    assert mailbox.searches[0][1][1] == f"52:{UID_WINDOW + 51}"
    assert mailbox.folders == snapshot


@pytest.mark.parametrize("cannot_confirm", [False, True])
def test_preview_fails_when_uidvalidity_cannot_be_confirmed_after_fetch(preview_fixture, cannot_confirm):
    fixture = preview_fixture
    imap = fixture.clients["alice.example.test"]
    if cannot_confirm:
        imap.folder_status.side_effect = OSError("private provider error")
    else:
        imap.folder_status.return_value = {b"UIDVALIDITY": 32}
    with fixture.app.test_client() as client:
        response = request_preview(client, fixture.accounts[0].id, fixture.tokens[0])
    assert response.status_code == 502 and response.json["code"] == "uidvalidity_unavailable"
    fixture.embeddings.assert_not_called()


def test_preview_worker_deadline_kills_a_worker_blocked_in_io(monkeypatch, tmp_path):
    from ish import preview_runner

    run = subprocess.run
    program = "import socket; left, right = socket.socketpair(); left.recv(1)"
    monkeypatch.setattr(preview_runner, "DEADLINE_SECONDS", 0.25)
    monkeypatch.setattr(
        preview_runner.subprocess, "run",
        lambda command, **options: run([sys.executable, "-c", program], **options),
    )
    started = time.monotonic()
    with pytest.raises(preview_runner.PreviewError, match="deadline_exceeded"):
        preview_runner.run_preview(SimpleNamespace(path=tmp_path / "registry.sqlite"), "owner", "account")
    assert time.monotonic() - started < 5


def test_preview_worker_error_is_sanitized(monkeypatch, tmp_path):
    from ish import preview_runner

    source = str(Path(__file__).resolve().parents[1] / "src")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, (source, os.environ.get("PYTHONPATH")))))
    with pytest.raises(preview_runner.PreviewError, match="import_required"):
        from ish.account_registry import AccountRegistry
        registry = AccountRegistry(tmp_path / "accounts.sqlite")
        path = tmp_path / "nonexistent-settings-secret.yaml"
        path.write_text("host: alice.example.test\nusername: alice\n")
        account = registry.bootstrap("alice", "Work", path)
        path.unlink()
        preview_runner.run_preview(registry, "alice", account.id)


@pytest.fixture
def preview_url(preview_fixture, monkeypatch):
    """Serve the real account API with offline mail and embedding providers."""
    monkeypatch.delenv("ISH_ACCOUNT_HOSTS", raising=False)
    server = make_server("127.0.0.1", 0, preview_fixture.app, threaded=True)
    thread = Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def test_cli_preview_over_http(preview_fixture, preview_url):
    fixture = preview_fixture
    source = str(Path(__file__).resolve().parents[1] / "src")
    env = {
        **os.environ,
        "ISH_ACCOUNT_API_URL": preview_url,
        "ISH_ACCOUNT_TOKEN": fixture.tokens[0],
        "PYTHONPATH": os.pathsep.join(filter(None, (source, os.environ.get("PYTHONPATH")))),
    }

    def run(account_id):
        return subprocess.run(
            [sys.executable, "-m", "ish", "accounts", "preview", account_id],
            env=env, capture_output=True, text=True, timeout=30,
        )

    denied = run(fixture.accounts[1].id)
    assert denied.returncode == 1 and denied.stderr == "Account not found.\n"
    fixture.runner.assert_not_called()

    snapshot = deepcopy(fixture.mailboxes[0].folders)
    accepted = run(fixture.accounts[0].id)
    assert accepted.returncode == 0
    data = json.loads(accepted.stdout)
    assert data["account_id"] == fixture.accounts[0].id
    assert data["counts"]["proposed"] == data["counts"]["skipped"] == 1
    assert fixture.mailboxes[0].folders == snapshot

    from ish.preview_runner import ERRORS, MAX_DESTINATIONS

    folders = fixture.mailboxes[0].folders
    added = {f"INBOX/Work/Extra {i}": {} for i in range(MAX_DESTINATIONS - 1)}
    folders.update(added)
    over_limit = run(fixture.accounts[0].id)
    assert over_limit.returncode == 1
    assert over_limit.stderr.strip() == ERRORS["destination_limit_exceeded"][1]
    for folder in added:
        del folders[folder]


    for item in fixture.mailboxes[0].folders["INBOX"].values():
        item.flags.add(b"\\Seen")
    empty = run(fixture.accounts[0].id)
    assert empty.returncode == 0 and json.loads(empty.stdout)["decisions"] == []
    folders = fixture.mailboxes[0].folders
    folders["Renamed"] = folders.pop("INBOX")
    unresolved = run(fixture.accounts[0].id)
    assert unresolved.returncode == 1
    assert unresolved.stderr == "No configured source folders are available to scan.\n"

    fixture.clients["alice.example.test"].list_folders.return_value = []
    failed = run(fixture.accounts[0].id)
    assert failed.returncode == 1
    assert failed.stderr == "Current mailbox folders could not be discovered.\n"


@pytest.mark.skipif(os.environ.get("ISH_TEST_BROWSER") != "1", reason="opt-in Chromium regression")
def test_picker_previews_selected_account_and_discards_late_response(preview_fixture, preview_url):
    from playwright.sync_api import expect, sync_playwright

    fixture = preview_fixture
    first = fixture.accounts[0]
    fixture.mailboxes[0].folders["INBOX"][1].from_addr = "first-account@example.test"
    fixture.mailboxes[1].folders["INBOX"][1].from_addr = "second-account@example.test"
    # Give Alice a second account with a separate path and a distinguishable mailbox.
    second_config = fixture.root / "settings-second.yaml"
    second_config.write_bytes((fixture.root / "bob" / "settings.yaml").read_bytes())
    second = fixture.registry.bootstrap("alice", "Work", second_config)
    waiting = Event()
    release = Event()
    completed = Event()
    from ish.preview_runner import ERRORS, MAX_DESTINATIONS

    def slow_preview(registry, owner, account, **kwargs):
        if account == first.id:
            waiting.set()
            if not release.wait(timeout=15):
                raise TimeoutError("test did not release first preview")
            try:
                return sampled_preview(registry, owner, account, **kwargs)
            finally:
                completed.set()
        return sampled_preview(registry, owner, account, **kwargs)

    fixture.runner.side_effect = slow_preview
    snapshots = [deepcopy(mailbox.folders) for mailbox in fixture.mailboxes]
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=os.environ.get("ISH_TEST_BROWSER_EXECUTABLE"))
            page = browser.new_page(viewport={"width": 390, "height": 844})
            cancelled = []
            page.on("requestfailed", lambda request: cancelled.append(request.url))
            page.goto(preview_url)
            page.get_by_label("Account credential").fill(fixture.tokens[0])
            page.get_by_role("button", name="Sign in").click()
            picker = page.get_by_label("Select an account")
            preview = page.locator("#preview-button")
            status = page.locator("#preview-status")
            picker.select_option(first.id)
            expect(page.get_by_text("Preview shows indexed mail", exact=False)).to_be_visible()
            preview.click()
            assert waiting.wait(timeout=5)
            expect(status).to_have_text("Running read-only preview…")

            picker.select_option(second.id)
            expect(page.locator("#account-id")).to_have_text(second.id)
            preview.click()
            expect(status).to_have_text("2 examined · 1 proposed · 1 skipped.")
            expect(page.get_by_text("INBOX/Work/B", exact=True)).to_be_visible()
            expect(page.get_by_text("Skip", exact=True)).to_be_visible()
            expect(page.get_by_text("Invoice", exact=True)).to_be_visible()
            expect(page.get_by_text("UIDVALIDITY 82", exact=False).first).to_be_hidden()

            release.set()
            assert completed.wait(timeout=8)
            assert f"{preview_url}/v1/accounts/{first.id}/sorting-preview?include_review=true" in cancelled
            expect(page.get_by_text("INBOX/Work/B", exact=True)).to_be_visible()
            expect(page.get_by_text("INBOX/Work/A", exact=True)).to_have_count(0)
            expect(page.locator(".row-sender").filter(has_text="first-account@example.test")).to_have_count(0)
            expect(page.locator(".row-sender").filter(has_text="second-account@example.test")).to_be_visible()
            page.get_by_role("checkbox", name="Select Invoice by second-account@example.test", exact=False).check()
            page.get_by_role("button", name="Review selected moves").click()
            expect(page.get_by_role("dialog")).to_contain_text("second-account@example.test")
            # A selection change must clear even the open confirmation.
            picker.evaluate("(select, id) => { select.value = id; select.dispatchEvent(new Event('change')); }", first.id)
            expect(page.locator("#confirm-list")).to_be_empty()
            expect(page.locator("#confirm-moves")).to_be_hidden()
            expect(page.locator("#preview-results")).to_be_empty()
            picker.select_option(second.id)

            folders = fixture.mailboxes[1].folders
            original_flags = {uid: item.flags.copy() for uid, item in folders["INBOX"].items()}
            try:
                for item in folders["INBOX"].values():
                    item.flags.add(b"\\Seen")
                preview.click()
                expect(status).to_have_text("No unread messages found in the preview.")
                expect(page.locator("#preview-results")).to_be_empty()
                folders["Renamed"] = folders.pop("INBOX")
                preview.click()
                expect(status).to_have_text("No configured source folders are available to scan.")
            finally:
                if "Renamed" in folders:
                    folders["INBOX"] = folders.pop("Renamed")
                for uid, flags in original_flags.items():
                    folders["INBOX"][uid].flags = flags
            added = {f"INBOX/Work/Extra {i}": {} for i in range(MAX_DESTINATIONS - 1)}
            folders.update(added)
            try:
                preview.click()
                expect(status).to_have_text(ERRORS["destination_limit_exceeded"][1])
            finally:
                for folder in added:
                    del folders[folder]
            preview.click()
            expect(page.locator(".row-sender").filter(has_text="second-account@example.test")).to_be_visible()
            page.get_by_role("button", name="Sign out").click()
            expect(page.locator("#preview-results")).to_be_empty()
            expect(page.locator("#confirm-list")).to_be_empty()
            browser.close()
    finally:
        release.set()
    assert [mailbox.folders for mailbox in fixture.mailboxes] == snapshots


@pytest.mark.parametrize(("destination_count", "sample_budget"), [(8, 64), (9, 63), (24, 48), (25, None)])
def test_preview_trains_every_destination_within_budget(preview_fixture, monkeypatch, destination_count, sample_budget):
    """The last class is scored and selectable without writes across both mailboxes."""
    from ish import sorting_preview

    fixture = preview_fixture
    mailbox, other = fixture.mailboxes
    destinations = [f"INBOX/Work/{index:02d}" for index in range(destination_count)]
    mailbox.folders = {"INBOX": {1: message(f"Class {destination_count - 1}", [b"\\Flagged"])}}
    for index, folder in enumerate(destinations):
        mailbox.folders[folder] = {uid: message(f"Class {index}") for uid in range(1, 11)}
    initial, other_initial = deepcopy(mailbox.folders), deepcopy(other.folders)

    def fake_embeddings(*, input, model, timeout):
        assert len(input) <= 16
        assert 0 < timeout <= sorting_preview.DEADLINE_SECONDS
        return SimpleNamespace(data=[
            SimpleNamespace(index=i, embedding=[float(text.split("Subject: Class ")[1].splitlines()[0])] * 12)
            for i, text in enumerate(input)
        ])

    fixture.embeddings.side_effect = fake_embeddings
    fit = Mock(wraps=sorting_preview.fit_classifier)
    monkeypatch.setattr(sorting_preview, "fit_classifier", fit)
    monkeypatch.setenv("ISH_CLASSIFICATION_PROBABILITY_THRESHOLD", "0.4")
    monkeypatch.setenv("ISH_CLASSIFICATION_RUNNER_UP_GAP_THRESHOLD", "0.1")
    with fixture.app.test_client() as client:
        response = request_preview(client, fixture.accounts[0].id, fixture.tokens[0])
    if sample_budget is None:
        assert response.status_code == 422 and response.json["code"] == "destination_limit_exceeded"
        fixture.embeddings.assert_not_called()
        fit.assert_not_called()
        assert {folder for folder, _, _ in mailbox.fetches} == {"INBOX"}
    else:
        assert response.status_code == 200, response.json
        assert response.json["counts"] == {"examined": 1, "proposed": 1, "skipped": 0, "training": sample_budget}
        decision, = response.json["decisions"]
        assert decision["destination"] == destinations[-1] and decision["proposal_id"]
        assert set(fit.call_args.args[1]) == set(destinations)
        assert response.json["limit_reached"]
    assert mailbox.folders == initial and other.folders == other_initial
    assert all(readonly for _, readonly in mailbox.selections)
    assert all(field.startswith(b"BODY.PEEK[") for _, _, fields in mailbox.fetches for field in fields)
    assert other.selections == []
    imap = fixture.clients["alice.example.test"]
    writes = {"move", "copy", "set_flags", "add_flags", "remove_flags", "expunge"}
    assert writes.isdisjoint(entry[0] for entry in imap.mock_calls)


def test_preview_rejects_sparse_ninth_destination_instead_of_dropping_it(preview_fixture):
    fixture = preview_fixture
    mailbox = fixture.mailboxes[0]
    for index in range(7):
        mailbox.folders[f"INBOX/Work/Z{index}"] = {1: message("Invoice"), 2: message("Invoice")}
    mailbox.folders["INBOX/Work/Z6"].pop(2)
    initial = deepcopy(mailbox.folders)
    with fixture.app.test_client() as client:
        response = request_preview(client, fixture.accounts[0].id, fixture.tokens[0])
    assert response.status_code == 422 and response.json["code"] == "training_unavailable"
    assert "INBOX/Work/Z6" in {folder for folder, _, _ in mailbox.fetches}
    fixture.embeddings.assert_not_called()
    assert mailbox.folders == initial
