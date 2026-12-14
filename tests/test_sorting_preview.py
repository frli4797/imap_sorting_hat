"""Offline account preview fixtures and read-only mailbox invariants."""

import json
import os
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock, call
from uuid import uuid4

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
        start, end = map(int, operands[index + 1].split(":"))
        return [uid for uid in super().search(criteria) if start <= uid <= end]

    def fetch(self, uids, data):
        self.fetches.append((self.selected_folder, tuple(uids), tuple(data)))
        if not self.readonly or any(not item.startswith(b"BODY.PEEK[") for item in data):
            self.add_flags(uids, [b"\\Seen"])
        parts = super().fetch(uids, data)
        return {
            uid: {key + b"<0>": message[key] for key in (HEADER_KEY, BODY_KEY)}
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


@pytest.fixture
def preview_fixture(tmp_path, monkeypatch):
    from ish import sorting_preview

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
            "classification_probability_threshold": 0.85,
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
    monkeypatch.setattr(sorting_preview.imapclient, "IMAPClient", imap_factory)
    monkeypatch.setattr(sorting_preview, "OpenAI", Mock(return_value=SimpleNamespace(
        embeddings=SimpleNamespace(create=embeddings), close=Mock(),
    )))
    run = Mock(wraps=sorting_preview.preview_from_config)
    app = create_app(registry.path, secure_cookie=False, preview_runner=run)
    return SimpleNamespace(app=app, registry=registry, accounts=entries, tokens=tokens, mailboxes=mailboxes,
                           clients=clients, runner=run, root=root, embeddings=embeddings,
                           imap_factory=imap_factory)


def request_preview(client, account, token=None):
    """Invoke the authenticated preview route as an HTTP client would."""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return client.post(f"/v1/accounts/{account}/sorting-preview", headers=headers, json={})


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
            assert decisions[1]["destination"] == ("INBOX/Work/A", "INBOX/Work/B")[index]
            assert decisions[1]["reason"] == "confident"
            assert decisions[1]["confidence"] > 0.85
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
        preview_runner.run_preview(tmp_path / "settings.yaml")
    assert time.monotonic() - started < 5


def test_preview_worker_error_is_sanitized(monkeypatch, tmp_path):
    from ish import preview_runner

    source = str(Path(__file__).resolve().parents[1] / "src")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, (source, os.environ.get("PYTHONPATH")))))
    with pytest.raises(preview_runner.PreviewError, match="configuration_invalid"):
        preview_runner.run_preview(tmp_path / "nonexistent-settings-secret.yaml")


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

    fixture.clients["alice.example.test"].list_folders.return_value = []
    failed = run(fixture.accounts[0].id)
    assert failed.returncode == 1
    assert failed.stderr == "Current mailbox folders could not be discovered.\n"


@pytest.mark.skipif(os.environ.get("ISH_TEST_BROWSER") != "1", reason="opt-in Chromium regression")
def test_picker_previews_selected_account_and_discards_late_response(preview_fixture, preview_url):
    from playwright.sync_api import expect, sync_playwright

    fixture = preview_fixture
    first = fixture.accounts[0]
    # Give Alice a second account with a separate path and a distinguishable mailbox.
    first_config = fixture.root / "alice" / "settings.yaml"
    second_config = fixture.root / "settings-second.yaml"
    second_config.write_bytes((fixture.root / "bob" / "settings.yaml").read_bytes())
    second = fixture.registry.bootstrap("alice", "Work", second_config)
    waiting = Event()
    release = Event()
    completed = Event()
    from ish.sorting_preview import preview_from_config

    def slow_preview(config):
        if config == first_config.resolve():
            waiting.set()
            if not release.wait(timeout=15):
                raise TimeoutError("test did not release first preview")
            try:
                return preview_from_config(config)
            finally:
                completed.set()
        return preview_from_config(config)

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
            preview = page.get_by_role("button", name="Preview sorting")
            status = page.locator("#preview-status")
            picker.select_option(first.id)
            expect(page.get_by_text("Preview may send message text", exact=False)).to_be_visible()
            preview.click()
            assert waiting.wait(timeout=5)
            expect(status).to_have_text("Running read-only preview…")

            picker.select_option(second.id)
            expect(page.locator("#account-id")).to_have_text(second.id)
            preview.click()
            expect(status).to_have_text("2 examined · 1 proposed · 1 skipped.")
            expect(page.get_by_role("cell", name="Move to INBOX/Work/B")).to_be_visible()
            expect(page.get_by_role("cell", name="Skip", exact=True)).to_be_visible()
            assert page.locator("#preview-results").get_by_role("cell", name="82").count() == 2

            release.set()
            assert completed.wait(timeout=8)
            assert f"{preview_url}/v1/accounts/{first.id}/sorting-preview" in cancelled
            expect(page.get_by_role("cell", name="Move to INBOX/Work/B")).to_be_visible()
            expect(page.get_by_role("cell", name="Move to INBOX/Work/A")).to_have_count(0)
            browser.close()
    finally:
        release.set()
    assert [mailbox.folders for mailbox in fixture.mailboxes] == snapshots
