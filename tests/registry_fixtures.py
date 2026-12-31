"""Shared synthetic registry, simulation provider and UID-aware mailboxes."""

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml
from cryptography.fernet import Fernet

from fake_imap import FakeImapClient, FakeMailboxMessage
from ish import account_cli
from ish.account_api import create_app
from ish.account_registry import AccountRegistry
from ish.imap import BODY_KEY, HEADER_KEY
from ish.move_message_id import MESSAGE_ID_FETCH, MESSAGE_ID_SECTION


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


@pytest.fixture
def registry_fixture(tmp_path, monkeypatch):
    """Register two isolated YAML accounts and route all network calls to fixtures."""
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

    embeddings = Mock(side_effect=AssertionError("Indexed workflows must not request simulation embeddings"))
    imap_factory = Mock(side_effect=lambda host, **kwargs: clients[host])
    monkeypatch.setattr("ish.account_mailbox.imapclient.IMAPClient", imap_factory)
    monkeypatch.setattr("openai.OpenAI", Mock(return_value=SimpleNamespace(
        embeddings=SimpleNamespace(create=embeddings), close=Mock(),
    )))
    run = Mock(wraps=sorting_preview.preview_account)
    app = create_app(registry.path, secure_cookie=False, preview_runner=run)
    return SimpleNamespace(app=app, registry=registry, accounts=entries, tokens=tokens, mailboxes=mailboxes,
                           clients=clients, runner=run, root=root, embeddings=embeddings,
                           imap_factory=imap_factory)


@pytest.fixture
def simulation_embeddings(registry_fixture):
    """Enable deterministic provider responses only for tests that run simulation."""
    from ish.preview_runner import DEADLINE_SECONDS

    def embed(*, input, model, timeout):
        assert 0 < timeout <= DEADLINE_SECONDS
        def vector(text):
            if "Subject: Ambiguous" in text:
                return [0, 1]
            return [0, 0] if "Subject: Invoice" in text else [1, 1]

        return SimpleNamespace(data=[
            SimpleNamespace(index=index, embedding=vector(text)) for index, text in enumerate(input)
        ])

    registry_fixture.embeddings.side_effect = embed
    return registry_fixture.embeddings


def request_preview(client, account, token=None, *, include_review=False):
    """Invoke the authenticated preview route as an HTTP client would."""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    query = {"include_review": "true"} if include_review else {}
    return client.post(f"/v1/accounts/{account}/sorting-preview", headers=headers, json={}, query_string=query)


class ApprovalMailbox(PreviewMailbox):
    """Model native UID MOVE and preserve the original message and its flags."""

    def __init__(self, source):
        super().__init__(source.folders, source.generation)
        self.generations = {folder: source.generation for folder in self.folders}
        self.high_water = {}
        self.use_uid = True
        self.move_capable = True
        self.native_moves = []
        self.after_move = lambda uid: None
        self.ack = None
        self.message_id_section = None
        self.buffered_fetch = []
        self._imap = SimpleNamespace(
            state="SELECTED", response=self._response, _command=self._command,
            _check_bye=lambda: None, _get_tagged_response=lambda tag: ("OK", [b"FETCH complete"]),
        )

    def _response(self, code):
        if code == "FETCH":
            response, self.buffered_fetch = self.buffered_fetch, []
            return code, response or [None]
        assert code == "COPYUID"
        response, self.ack = self.ack, None
        return code, [response]

    def _command(self, command, subcommand, uid, selectors):
        """Queue wire-format FETCH fragments for the selected source."""
        assert (command, subcommand) == ("UID", "FETCH") and not self.readonly
        assert selectors in ("(UID FLAGS)", f"(UID FLAGS {MESSAGE_ID_FETCH})")
        requested = ["FLAGS", MESSAGE_ID_FETCH] if MESSAGE_ID_FETCH in selectors else ["FLAGS"]
        self.buffered_fetch.extend(self.fetch_wire(int(uid), requested))
        return b"fixture-fetch"

    def fetch_wire(self, uid, selectors):
        """Encode one fake source row in imaplib's unmerged response format."""
        row = self.fetch([uid], selectors).get(uid)
        if row is None:
            return []
        line = b"%d (UID %d FLAGS (%s)" % (row[b"SEQ"], uid, b" ".join(row[b"FLAGS"]))
        section = row.get(MESSAGE_ID_SECTION)
        if section is None:
            return [line + b")"]
        literal = line + b" " + MESSAGE_ID_SECTION + b" {%d}" % len(section)
        return [(literal, section), b")"]

    def capabilities(self):
        return [b"IMAP4rev1", b"MOVE", b"UIDPLUS"] if self.move_capable else [b"IMAP4rev1"]

    def select_folder(self, folder, readonly=False):
        result = super().select_folder(folder, readonly)
        validity = self.generations[folder]
        result[b"UIDVALIDITY"] = validity
        key = (folder, validity)
        result[b"UIDNEXT"] = self.high_water[key] = max(result[b"UIDNEXT"], self.high_water.get(key, 1))
        return result

    def folder_status(self, folder, fields):
        return {b"UIDVALIDITY": self.generations[folder]}

    def fetch(self, uids, data):
        if data == ["RFC822.SIZE"] or set(data) == {key.replace(b"BODY[", b"BODY.PEEK[", 1) for key in (HEADER_KEY, BODY_KEY)}:
            assert self.readonly
            self.fetches.append((self.selected_folder, tuple(uids), tuple(data)))
            parts = {uid: self.folders[self.selected_folder][uid].raw_parts()
                     for uid in uids if uid in self.folders[self.selected_folder]}
            if data == ["RFC822.SIZE"]:
                return {uid: {b"RFC822.SIZE": len(raw[BODY_KEY])}
                        for uid, raw in parts.items()}
            return parts
        if data in (["FLAGS"], ["FLAGS", MESSAGE_ID_FETCH]):
            assert data == ["FLAGS"] or not self.readonly
            self.fetches.append((self.selected_folder, tuple(uids), tuple(data)))
            sequence = {uid: seq for seq, uid in enumerate(sorted(self.folders[self.selected_folder]), 1)}
            return {
                uid: {b"FLAGS": tuple(self.folders[self.selected_folder][uid].flags), b"SEQ": sequence[uid]}
                | ({MESSAGE_ID_SECTION: self.message_id_section} if MESSAGE_ID_FETCH in data else {})
                for uid in uids if uid in self.folders[self.selected_folder]
            }
        return super().fetch(uids, data)

    def get_flags(self, uids):
        return {uid: parts[b"FLAGS"] for uid, parts in self.fetch(uids, ["FLAGS"]).items()}

    def move(self, uids, destination):
        assert self.use_uid and not self.readonly and len(uids) == 1
        uid = uids[0]
        self.native_moves.append((self.selected_folder, uid, destination))
        destination_uid = max(self.folders[destination], default=0) + 1
        self.folders[destination][destination_uid] = self.folders[self.selected_folder].pop(uid)
        self.after_move(uid)
        self.ack = f"{self.generations[destination]} {uid} {destination_uid}".encode()
        return b"Completed"


@pytest.fixture
def move_fixture(registry_fixture, monkeypatch):
    """Add native move semantics and the real inline Preview and apply services."""
    from ish.move_apply import apply_operation
    from ish.imap_configuration_probe import probe_account

    fixture = registry_fixture
    monkeypatch.delenv("ISH_DRY_RUN", raising=False)
    fixture.mailboxes = [ApprovalMailbox(mailbox) for mailbox in fixture.mailboxes]
    for host, mailbox in zip(fixture.clients, fixture.mailboxes):
        mailbox.folders["INBOX"][1].flags = {b"\\Flagged"}
        mailbox.folders["INBOX"][2] = message("Memo", [b"\\Answered"])
        fixture.clients[host] = Mock(wraps=mailbox, _imap=mailbox._imap)
    fixture.apply = Mock(wraps=apply_operation)
    fixture.app = create_app(
        fixture.registry.path, secure_cookie=False, preview_runner=fixture.runner, apply_runner=fixture.apply,
        imap_probe_runner=probe_account,
    )
    return fixture


def preview(client, fixture, index=0):
    """Create persisted proposals through the indexed Preview API."""
    response = request_preview(client, fixture.accounts[index].id, fixture.tokens[index])
    assert response.status_code == 200
    return response.json


def proposals(result):
    return {row["uid"]: row["proposal_id"] for row in result["decisions"] if row["destination"]}


def approve(client, fixture, result, selection, key="approval-key", *, index=0, confirm=True):
    """Submit an explicit ID-only confirmation."""
    url = f"/v1/accounts/{fixture.accounts[index].id}/previews/{result['preview_id']}/apply"
    return client.post(url, json={
        "proposal_ids": selection, "idempotency_key": key, "confirm": confirm,
    }, headers={"Authorization": f"Bearer {fixture.tokens[index]}"})


def operation(client, fixture, key="approval-key", *, index=0):
    url = f"/v1/accounts/{fixture.accounts[index].id}/operations/{key}"
    return client.get(url, headers={"Authorization": f"Bearer {fixture.tokens[index]}"})


@pytest.fixture
def import_fixture(registry_fixture, tmp_path, monkeypatch):
    """Provide legacy import files and an isolated operator key."""
    fixture = registry_fixture
    key = tmp_path / "key"
    key.write_bytes(Fernet.generate_key())
    key.chmod(0o600)
    monkeypatch.setenv("ISH_IMAP_KEY_FILE", str(key))
    path = fixture.root / "alice" / "settings.yaml"
    settings = yaml.safe_load(path.read_text())
    settings.update(
        ignore_folders=[{"name": "INBOX/Private", "include_subfolders": True}],
        openai_model="synthetic-model",
        classification_probability_threshold=0.4,
        classification_runner_up_gap_threshold=0.1,
    )
    path.write_text(yaml.safe_dump(settings))
    third_path = fixture.root / "alice-secondary.yaml"
    third_path.write_bytes((fixture.root / "bob" / "settings.yaml").read_bytes())
    third = fixture.registry.bootstrap("alice", "Secondary", third_path)
    return fixture, path, third, key


def import_account(registry, path, *options, owner="alice"):
    return account_cli.main([
        "import-yaml", "--registry", str(registry), "--owner", owner, "--display-name", "Imported",
        "--config", str(path), *options,
    ])


@pytest.fixture
def automatic_fixture(move_fixture, import_fixture, monkeypatch):
    """Import both accounts with scheduled sorting disabled and no model."""
    fixture = move_fixture
    _, alice_path, _, _ = import_fixture
    bob_path = fixture.root / "bob" / "settings.yaml"
    assert import_account(fixture.registry.path, alice_path) == 0
    assert import_account(fixture.registry.path, bob_path, owner="bob") == 0
    alice_path.unlink()
    bob_path.unlink()
    monkeypatch.delenv("ISH_DRY_RUN", raising=False)
    return fixture


def settings(fixture, index, **changes):
    """Use the same revisioned controls as the web picker."""
    with fixture.app.test_client() as client:
        url = f"/v1/accounts/{fixture.accounts[index].id}/imap"
        headers = {"Authorization": f"Bearer {fixture.tokens[index]}"}
        current = client.get(url, headers=headers).json
        response = client.patch(url, headers=headers, json={**changes, "revision": current["revision"]})
        assert response.status_code == 200, response.json
        return response.json


def index_sources(fixture, index):
    """Seed verified observations of the fixture's current source generation."""
    from time import monotonic

    from ish.account_configuration import AccountConfigurationService
    from ish.account_indexing import _discover, _index_folder

    owner = "bob" if index == 1 else "alice"
    account = fixture.accounts[index].id
    config = AccountConfigurationService(fixture.registry).resolve(owner, account)
    host = config.values["host"].rstrip(".").lower()
    mailbox = {"alice.example.test": fixture.mailboxes[0], "bob.example.test": fixture.mailboxes[1],
               "other.example.test": getattr(fixture, "other_mailbox", None)}[host]
    deadline = monotonic() + 20
    from ish.account_mailbox import discover_folders
    from ish.folders import mailbox_name_key

    configured = discover_folders(mailbox, config.values, deadline).scan_folders
    scope, _ = _discover(fixture.registry, owner, account, config.revision, mailbox, config.values, deadline)
    selections, fetches, searches = len(mailbox.selections), len(mailbox.fetches), len(mailbox.searches)
    for folder in configured:
        name = mailbox_name_key(folder)
        for _ in range(8):
            for sweep in (False, True):
                _index_folder(fixture.registry, owner, account, config.revision, mailbox, scope, name, folder,
                              deadline, sweep=sweep)
            with fixture.registry._connect(read_only=True) as db:
                history, = db.execute("SELECT history FROM index_folders WHERE scope=? AND name=?", (scope, name)).fetchone()
            if not history:
                break
    del mailbox.selections[selections:]
    del mailbox.fetches[fetches:]
    del mailbox.searches[searches:]


def prepare_model(fixture, index, *, include_ambiguous=True, source_only=False):
    """Publish a real forest with deterministic profile vectors for the safety scenarios."""
    import hashlib

    import numpy as np

    from ish.account_configuration import AccountConfigurationService
    from ish.account_mailbox import discover_folders, mailbox_binding
    from ish.account_training import AccountTraining
    from ish.embedding_compatibility import PROFILES, embedding_input
    from ish.registry_embeddings import activate_new_messages
    from ish.folders import mailbox_name_key
    from ish.imap import parse_message
    from ish.index_library import initialize_library, scoped_id
    from time import monotonic

    owner = "bob" if index == 1 else "alice"
    account = fixture.accounts[index].id
    config = AccountConfigurationService(fixture.registry).resolve(owner, account)
    binding = mailbox_binding(config.values)
    host = config.values["host"].lower()
    mailbox = {"alice.example.test": fixture.mailboxes[0], "bob.example.test": fixture.mailboxes[1],
               "other.example.test": getattr(fixture, "other_mailbox", None)}[host]
    profile = PROFILES["openai/structured-message-v1/text-embedding-ada-002/v1"]
    activate_new_messages(fixture.registry, owner, account, binding, profile.id)
    folders = discover_folders(mailbox, config.values, monotonic() + 10).training_folders

    def store_vector(db, scope, parsed, subject, coordinate=0):
        """Seed a verified vector with the same input digest as the index provider."""
        raw = np.zeros(profile.dimension, dtype="<f8")
        raw[:2] = {"Invoice": (0, 0), "Memo": (1, 1), "Ambiguous": (1, 1)}[subject]
        raw[2] = coordinate
        _, digest = embedding_input(parsed, profile)
        data = raw.tobytes()
        db.execute("INSERT OR REPLACE INTO generated_training_vectors VALUES (?, ?, ?, ?, ?)",
                   (scope, profile.id, digest, data, hashlib.sha256(data).hexdigest()))

    with fixture.registry._connect() as db:
        initialize_library(db)
        scope, _ = scoped_id(db, fixture.registry, owner, account, create=True)
        embedding, = db.execute("SELECT id FROM training_embedding_scopes WHERE owner_id=? AND account_id=? AND binding=?",
                                (owner, account, binding)).fetchone()
        for subject in ("Invoice", "Memo") + (("Ambiguous",) if include_ambiguous else ()):
            store_vector(db, embedding, parse_message(message(subject).raw_parts()), subject)
        if source_only:
            for rows in mailbox.folders.values():
                for item in rows.values():
                    subject = item.subject.split()[0]
                    if subject in ("Invoice", "Memo"):
                        store_vector(db, embedding, parse_message(item.raw_parts()), subject)
        for folder in folders:
            name = mailbox_name_key(folder)
            validity = mailbox.folder_status(folder, ["UIDVALIDITY"])[b"UIDVALIDITY"]
            db.execute("INSERT OR REPLACE INTO index_folders (scope, name, revision, eligible, listed, verified, validity) "
                       "VALUES (?, ?, ?, 1, 1, 1, ?)", (scope, name, config.revision, validity))
            # The fixture's original folder contents define which labels each owner learns.
            subject = next(iter(mailbox.folders[folder].values())).subject
            for sample in range(12):
                parsed = parse_message(message(subject + f" training fixture {sample}").raw_parts())
                key = parsed.hash()
                db.execute("INSERT OR IGNORE INTO index_content VALUES (?, ?, ?)", (scope, key, json.dumps(
                    [parsed.from_addr, parsed.to_addr, parsed.subject, parsed.body],
                )))
                db.execute("INSERT OR IGNORE INTO index_observations "
                           "(scope, folder, validity, uid, hash, first_seen, absent) VALUES (?, ?, ?, ?, ?, 1, 0)",
                           (scope, name, validity, sample + 10, key))
                store_vector(db, embedding, parsed, subject, sample / 100)
    index_sources(fixture, index)
    assert AccountTraining(fixture.registry, owner, account).run(force=True)["status"] == "published"
    if source_only:
        # Keep the published model and folder generations. Display only the indexed source rows.
        with fixture.registry._connect() as db:
            db.execute("DELETE FROM index_observations WHERE scope=? AND folder IN "
                       "(SELECT name FROM index_folders WHERE scope=? AND eligible=1)", (scope, scope))



@pytest.fixture
def imported_moves(move_fixture, tmp_path, monkeypatch):
    """Import both accounts with an isolated operator key for indexed tests."""
    fixture = move_fixture
    key = tmp_path / "move-operator-key"
    key.write_bytes(Fernet.generate_key())
    key.chmod(0o600)
    monkeypatch.setenv("ISH_IMAP_KEY_FILE", str(key))
    for index, owner in enumerate(("alice", "bob")):
        path = fixture.root / owner / "settings.yaml"
        assert import_account(fixture.registry.path, path, owner=owner) == 0
        settings(fixture, index, dry_run=False)
    return fixture


@pytest.fixture
def approval_fixture(imported_moves):
    """Prepare two published accounts for indexed approval and picker tests."""
    for index in range(2):
        prepare_model(imported_moves, index, source_only=True)
    return imported_moves


@pytest.fixture
def indexed_review_fixture(imported_moves):
    """Create distinct review content and overlapping UIDs in two indexed accounts."""
    fixture = imported_moves
    for index, mailbox in enumerate(fixture.mailboxes):
        mailbox.folders["INBOX"][2] = message("Ambiguous", [b"\\Flagged"])
        prepare_model(fixture, index, include_ambiguous=False, source_only=True)
    return fixture


def historical_preview(fixture, index=0, *, binding_for=None):
    """Store pre-index proposal records for migration and legacy claim tests."""
    from ish.account_mailbox import mailbox_binding
    from ish.move_store import MoveStore
    from ish.sorting_preview import sorting_account_config

    account = fixture.accounts[index]
    owner = "bob" if index == 1 else "alice"
    config, revision = sorting_account_config(fixture.registry, owner, account.id)
    mailbox = fixture.mailboxes[0 if index > 1 else index]
    store = MoveStore(fixture.registry)
    store.learn_mailbox_binding(config)
    return store.publish(owner, account.id, {
        "_mailbox_binding": (binding_for or mailbox_binding)(config),
        "_configuration_revision": revision,
        "_destination_generations": {name: mailbox.generations[name] for name in ("INBOX/Work/A", "INBOX/Work/B")},
        "decisions": [
            {"source_folder": "INBOX", "uidvalidity": mailbox.generations["INBOX"], "uid": uid,
             "destination": f"INBOX/Work/{folder}"}
            for uid, folder in ((1, "A"), (2, "B"))
        ],
    })


def historical_attempt(fixture, result, uid, *, destination_uid=None):
    """Seed an already dispatched legacy operation without re-dispatching it."""
    from ish.move_store import MoveStore

    account = fixture.accounts[0].id
    store = MoveStore(fixture.registry)
    selected = proposals(result)[uid]
    operation_id, created = store.start("alice", account, result["preview_id"], [selected], "approval-key")
    assert created
    item, = store.load_for_execution(operation_id)[-1]
    assert store.claim(operation_id, item)
    if destination_uid is not None:
        mailbox = fixture.mailboxes[0]
        mailbox.select_folder(item["source_folder"], readonly=False)
        mailbox.move([item["uid"]], item["destination"])
        assert destination_uid in mailbox.folders[item["destination"]]
        assert store.record(operation_id, item, "acknowledged", destination_uid=destination_uid)
        assert store.record(operation_id, item, "applied", destination_uid=destination_uid)
    store.finish(operation_id)
    return store.get_operation("alice", account, "approval-key")
