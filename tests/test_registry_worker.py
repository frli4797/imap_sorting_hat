"""Offline YAML cutover and simulation safety fixtures."""

import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml
from cryptography.fernet import Fernet

from ish import account_cli
from ish.account_api import create_app
from registry_fixtures import (
    approve, historical_attempt, historical_preview, import_account, message, prepare_model, preview, proposals, request_preview, settings,
)


def test_imported_indexed_preview_survives_yaml_removal(import_fixture, move_fixture, monkeypatch):
    """Query the imported account through the API with no YAML or provider access."""
    fixture, path, third, _ = import_fixture
    account, foreign = fixture.accounts
    alice, bob = fixture.tokens
    assert import_account(fixture.registry.path, path) == 0
    prepare_model(fixture, 0, source_only=True)
    path.unlink()
    unreadable = Mock(side_effect=AssertionError("imported account tried to open YAML"))
    monkeypatch.setattr("ish.account_configuration.read_legacy", unreadable)
    from ish.imap_configuration_probe import probe_account

    app = create_app(fixture.registry.path, secure_cookie=False, preview_runner=fixture.runner,
                     imap_probe_runner=probe_account)
    with app.test_client() as client:
        denied = request_preview(client, account.id, bob)
        unknown = request_preview(client, "unknown", bob)
        assert denied.status_code == unknown.status_code == 404 and denied.json == unknown.json
        accounts = client.get("/v1/accounts", headers={"Authorization": f"Bearer {alice}"}).json
        assert {entry["id"] for entry in accounts} == {account.id, third.id}
        accounts = client.get("/v1/accounts", headers={"Authorization": f"Bearer {bob}"}).json
        assert [entry["id"] for entry in accounts] == [foreign.id]
        result = request_preview(client, account.id, alice)
        assert result.status_code == 200 and result.json["model_status"] == "ready"
        assert proposals(result.json).keys() == {1, 2}
        fixture.embeddings.assert_not_called()

        url = f"/v1/accounts/{account.id}/imap"
        headers = {"Authorization": f"Bearer {alice}"}
        settings = client.get(url, headers=headers).json
        assert settings["dry_run"] and settings["automatic_sorting"] is False
        edited = client.patch(url, headers=headers, json={"revision": settings["revision"], "dry_run": False})
        assert edited.status_code == 200 and not edited.json["dry_run"]
        connected = client.post(url + "/test", headers=headers, json={})
        assert connected.status_code == 200
        assert fixture.imap_factory.call_args.kwargs["ssl"] is True
        assert fixture.imap_factory.call_args.kwargs["ssl_context"].check_hostname is True
    unreadable.assert_not_called()


def test_worker_simulates_nine_destinations_without_proposals(import_fixture, monkeypatch, capsys):
    fixture, path, _, _ = import_fixture
    account = fixture.accounts[0]
    mailbox, other = fixture.mailboxes
    leaves = [f"INBOX/Work/{index:02d}" for index in range(9)]
    mailbox.folders = {
        "INBOX": {1: message("Class 8", [b"\\Flagged"])},
        "INBOX/Incoming": {1: message("Class 7")},
        "INBOX/Private/Child": {1: message("Class 0")},
        **{folder: {uid: message(f"Class {index}") for uid in range(1, 5)}
           for index, folder in enumerate(leaves)},
    }
    snapshot = deepcopy([mailbox.folders, other.folders])

    def embed(*, input, model, timeout):
        assert model == "synthetic-model" and timeout > 0
        return SimpleNamespace(data=[
            SimpleNamespace(index=index, embedding=[float(text.split("Subject: Class ")[1].splitlines()[0])] * 12)
            for index, text in enumerate(input)
        ])

    fixture.embeddings.side_effect = embed
    assert import_account(fixture.registry.path, path) == 0
    imported = json.loads(capsys.readouterr().out)
    assert imported["account_id"] == account.id
    path.unlink()
    unreadable = Mock(side_effect=AssertionError("imported account tried to open YAML"))
    monkeypatch.setattr("ish.account_configuration.read_legacy", unreadable)
    from ish import account_worker
    from ish.account_registry import AccountRegistry

    worker_registry = AccountRegistry(fixture.registry.path)
    with worker_registry._connect() as db:
        db.execute("ALTER TABLE sorting_dispatches DROP COLUMN message_id_fingerprint")
        db.execute("PRAGMA user_version=9")
    result = account_worker.simulate_account(worker_registry, account.id)
    assert result["dry_run"] is True and result["counts"]["training"] == 36
    assert any(decision["destination"] == leaves[-1] for decision in result["decisions"])
    assert "proposal_id" not in repr(result)
    assert all(call.args == ("alice.example.test",) for call in fixture.imap_factory.call_args_list)
    assert all(readonly for _, readonly in mailbox.selections)
    assert all(field.startswith(b"BODY.PEEK[") for _, _, fields in mailbox.fetches for field in fields)
    assert {"INBOX", "INBOX/Incoming", *leaves} == {folder for folder, _ in mailbox.selections}
    writes = {"move", "copy", "set_flags", "add_flags", "remove_flags", "expunge", "uid_expunge"}
    assert writes.isdisjoint(call[0] for call in fixture.clients["alice.example.test"].mock_calls)
    assert [mailbox.folders, other.folders] == snapshot
    with worker_registry._connect() as db:
        assert db.execute("PRAGMA user_version").fetchone() == (9,)
        assert db.execute("SELECT COUNT(*) FROM sorting_dispatches").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM sorting_previews").fetchone()[0] == 0
    unreadable.assert_not_called()


def test_import_plan_never_writes_and_failures_are_redacted(import_fixture, tmp_path, capsys):
    fixture, path, _, key = import_fixture
    new_registry = tmp_path / "new.sqlite"
    raw = path.read_bytes()
    assert import_account(new_registry, path, "--dry-run") == 0
    assert not new_registry.exists()
    assert path.read_bytes() == raw
    assert import_account(fixture.registry.path, path, owner="bob") == 3
    alias = path.with_name("alias.yaml")
    alias.symlink_to(path)
    assert import_account(new_registry, alias) == 1
    key.chmod(0o644)
    assert import_account(new_registry, path) == 1
    output = capsys.readouterr()
    assert "mail-secret" not in output.out + output.err
    assert "embedding-secret" not in output.out + output.err
    fixture.imap_factory.assert_not_called()
    fixture.embeddings.assert_not_called()


def test_repeat_import_preserves_edits_and_rejects_source_changes(import_fixture, capsys):
    fixture, path, _, _ = import_fixture
    account = fixture.accounts[0].id
    assert import_account(fixture.registry.path, path) == 0
    capsys.readouterr()
    headers = {"Authorization": f"Bearer {fixture.tokens[0]}"}
    route = f"/v1/accounts/{account}/imap"
    with fixture.app.test_client() as client:
        original = client.get(route, headers=headers).json
        edit = client.patch(route, headers=headers, json={
            "revision": original["revision"], "password": "replacement-secret", "dry_run": False,
        }).json
        assert import_account(fixture.registry.path, path) == 0
        assert json.loads(capsys.readouterr().out)["status"] == "already_imported"
        assert client.get(route, headers=headers).json == edit
        path.write_text(path.read_text().replace("embedding-secret", "changed-sensitive-key"))
        assert import_account(fixture.registry.path, path) == 3
        assert "changed-sensitive-key" not in capsys.readouterr().err
        assert client.get(route, headers=headers).json == edit
        assert client.patch(route, headers=headers, json={
            "revision": edit["revision"], "use_legacy": True,
        }).status_code == 409
    for secret in (b"mail-secret", b"embedding-secret", b"replacement-secret"):
        assert secret not in fixture.registry.path.read_bytes()


def test_unattended_import_retries_and_worker_denies_before_network(import_fixture, tmp_path):
    """Drive both actual CLI dispatch paths with stdin closed."""
    import os
    import subprocess
    import sys

    _, path, _, _ = import_fixture
    registry = tmp_path / "unattended.sqlite"
    env = os.environ | {"ISH_ACCOUNT_REGISTRY": str(registry)}
    command = ["accounts", "import-yaml", "--registry", str(registry), "--config", str(path),
               "--owner", "unattended", "--display-name", "Unattended"]

    def invoke(args, **overrides):
        return subprocess.run([sys.executable, "-m", "ish", *args], env=env | overrides, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=30)

    raw = path.read_bytes()
    path.write_text("password: !!bool synthetic-conversion-secret\n")
    failed = invoke(command)
    assert failed.returncode == 1 and not registry.exists()
    assert "synthetic-conversion-secret" not in failed.stderr
    path.write_bytes(raw)

    preview = invoke([*command, "--dry-run"])
    assert preview.returncode == 0 and json.loads(preview.stdout)["status"] == "would_import"
    assert not registry.exists()
    imported = invoke(command)
    assert imported.returncode == 0, imported.stderr
    summary = json.loads(imported.stdout)
    assert summary["status"] == "imported"
    repeat = invoke(["accounts", "import-yaml", "--registry", str(registry), "--config", str(path)])
    assert repeat.returncode == 0 and json.loads(repeat.stdout) == {
        "account_id": summary["account_id"], "status": "already_imported",
    }
    stopped = invoke(["worker", "--account", summary["account_id"]],
                     ISH_ALLOWED_IMAP_HOSTS="disallowed.example.test")
    assert stopped.returncode == 1 and stopped.stderr == "This IMAP host is not allowed by the server.\n"
    assert not stopped.stdout


def test_v4_startup_upgrades_without_importing_or_opening_yaml(import_fixture, monkeypatch):
    fixture, _, _, _ = import_fixture
    registry = fixture.registry
    with registry._connect() as db:
        prior = db.execute("SELECT id, owner_id FROM accounts ORDER BY id").fetchall()
        db.execute("DROP TABLE automatic_previews")
        db.execute("DROP TABLE account_automation")
        db.execute("DROP TABLE account_yaml_imports")
        db.execute("ALTER TABLE sorting_dispatches DROP COLUMN message_id_fingerprint")
        db.execute("PRAGMA user_version=4")
    read_yaml = Mock(side_effect=AssertionError("upgrade opened YAML"))
    monkeypatch.setattr("ish.account_configuration.read_legacy", read_yaml)
    create_app(registry.path)
    create_app(registry.path)
    with registry._connect() as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 10
        assert db.execute("SELECT id, owner_id FROM accounts ORDER BY id").fetchall() == prior
        assert db.execute("SELECT COUNT(*) FROM account_yaml_imports").fetchone()[0] == 0
    read_yaml.assert_not_called()


def test_import_managed_conflict_requires_explicit_choice(import_fixture, capsys):
    fixture, path, _, _ = import_fixture
    route = f"/v1/accounts/{fixture.accounts[0].id}/imap"
    headers = {"Authorization": f"Bearer {fixture.tokens[0]}"}
    with fixture.app.test_client() as client:
        before = client.get(route, headers=headers).json
        changed = client.patch(route, headers=headers, json={
            "revision": before["revision"], "host": "bob.example.test", "username": "managed-login",
            "password": "managed-password", "dry_run": False, "source_folders": ["Special"],
        }).json
        assert import_account(fixture.registry.path, path) == 3
        assert json.loads(capsys.readouterr().out)["status"] == "conflict"
        assert client.get(route, headers=headers).json == changed
        assert import_account(fixture.registry.path, path, "--keep-managed-imap") == 0
        path.unlink()
        migrated = client.get(route, headers=headers).json
        assert migrated["imported"] and migrated["revision"] != changed["revision"]
        for key in ("host", "username", "dry_run", "source_folders"):
            assert migrated[key] == changed[key]
    from ish.account_configuration import AccountConfigurationService

    config, _ = AccountConfigurationService(fixture.registry).network_config(
        "alice", fixture.accounts[0].id, include_embeddings=True,
    )
    assert config["password"] == "managed-password" and config["openai_api_key"] == "embedding-secret"


def test_failed_seal_leaves_no_partial_registration(import_fixture, tmp_path, monkeypatch, capsys):
    from ish.account_configuration import ConfigurationError, CredentialProvider
    from ish.account_registry import AccountRegistry

    _, path, _, _ = import_fixture
    target = tmp_path / "atomic.sqlite"
    original = CredentialProvider.seal

    def fail_on_second(self, account, identity, value):
        if identity[0] == "embedding":
            raise ConfigurationError(503, "credential_unavailable", "Could not protect the embedding key.")
        return original(self, account, identity, value)

    monkeypatch.setattr(CredentialProvider, "seal", fail_on_second)
    assert import_account(target, path) == 1
    registry = AccountRegistry(target)
    with registry._connect() as db:
        for table in ("owners", "accounts", "account_imap_configuration", "account_yaml_imports"):
            assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
    monkeypatch.setattr(CredentialProvider, "seal", original)
    assert import_account(target, path) == 0
    assert "embedding-secret" not in capsys.readouterr().err


def test_worker_rechecks_revision_and_fails_closed(import_fixture, simulation_embeddings, monkeypatch, capsys):
    from ish.account_configuration import AccountConfigurationService
    from ish.account_worker import simulate_account
    from ish.preview_runner import PreviewError

    fixture, path, third, _ = import_fixture
    account = fixture.accounts[0].id
    assert import_account(fixture.registry.path, path) == 0
    capsys.readouterr()
    service = AccountConfigurationService(fixture.registry)
    snapshot = service.resolve("alice", account)
    real_embed = simulation_embeddings.side_effect

    def concurrent_update(**args):
        if fixture.embeddings.call_count == 1:
            service.update("alice", account, snapshot.revision, {"dry_run": False})
        return real_embed(**args)

    fixture.embeddings.side_effect = concurrent_update
    loader = Mock(side_effect=AssertionError("worker reached legacy YAML"))
    monkeypatch.setattr("ish.account_configuration.read_legacy", loader)
    with pytest.raises(PreviewError, match="import_required"):
        simulate_account(fixture.registry, third.id)
    with pytest.raises(PreviewError, match="account_not_found"):
        simulate_account(fixture.registry, "unknown")
    fixture.imap_factory.assert_not_called()
    with pytest.raises(PreviewError, match="configuration_changed"):
        simulate_account(fixture.registry, account)
    loader.assert_not_called()
    with fixture.registry._connect() as db:
        assert db.execute("SELECT COUNT(*) FROM sorting_dispatches").fetchone()[0] == 0


def test_import_preserves_manual_move_history_and_invalidates_old_proposals(move_fixture, tmp_path, monkeypatch, capsys):

    fixture = move_fixture
    path = fixture.root / "alice" / "settings.yaml"
    key = tmp_path / "key"
    key.write_bytes(Fernet.generate_key())
    key.chmod(0o600)
    monkeypatch.setenv("ISH_IMAP_KEY_FILE", str(key))
    with fixture.app.test_client() as client:
        completed_preview = historical_preview(fixture)
        stale_preview = historical_preview(fixture)
        selected = [proposals(completed_preview)[1]]
        completed = historical_attempt(fixture, completed_preview, 1, destination_uid=3)
        assert completed["items"][0]["status"] == "applied"

        assert import_account(fixture.registry.path, path) == 0
        capsys.readouterr()
        path.unlink()
        fixture.imap_factory.reset_mock()
        assert approve(client, fixture, completed_preview, selected).json == completed
        rejected = approve(client, fixture, stale_preview, [proposals(stale_preview)[2]], key="before-migration").json
        assert rejected["items"][0]["reason"] == "model_incompatible"
        fixture.imap_factory.assert_not_called()
    with fixture.registry._connect() as db:
        assert db.execute("SELECT COUNT(*) FROM sorting_dispatches").fetchone()[0] == 1


def test_unverified_v1_binding_requires_explicit_recovery(import_fixture, move_fixture, capsys):
    fixture, path, _, _ = import_fixture
    raw = path.read_bytes()
    path.unlink()
    with fixture.registry._connect() as db:
        db.execute("DROP TABLE automatic_previews")
        db.execute("DROP TABLE account_automation")
        db.execute("DROP TABLE account_yaml_imports")
        db.execute("DROP TABLE account_imap_configuration")
        db.execute("DROP TABLE legacy_imap_bindings")
        db.execute("DROP TABLE imap_revision_key")
        db.execute("ALTER TABLE sorting_previews DROP COLUMN configuration_revision")
        db.execute("DROP TABLE sorting_binding_checks")
        db.execute("DROP TABLE sorting_binding_aliases")
        db.execute("DROP INDEX sorting_dispatches_by_operation")
        db.execute("ALTER TABLE sorting_dispatches DROP COLUMN message_id_fingerprint")
        db.execute("PRAGMA user_version=1")
    app = create_app(fixture.registry.path, preview_runner=fixture.runner)
    path.write_bytes((fixture.root / "bob" / "settings.yaml").read_bytes())
    args = ["import-yaml", "--registry", str(fixture.registry.path), "--config", str(path)]
    for options in (["--dry-run"], []):
        assert account_cli.main([*args, *options]) == 3
        assert "verified" in capsys.readouterr().err
    with fixture.registry._connect() as db:
        assert db.execute("SELECT COUNT(*) FROM account_yaml_imports").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM account_imap_configuration").fetchone()[0] == 0
    with app.test_client() as client:
        attempt = request_preview(client, fixture.accounts[0].id, fixture.tokens[0])
        assert attempt.status_code == 422
    fixture.imap_factory.assert_not_called()
    path.write_bytes(raw)
    fixture.registry.bootstrap("alice", "Work", path)
    assert account_cli.main(args) == 0
    prepare_model(move_fixture, 0, source_only=True)
    path.unlink()
    with app.test_client() as client:
        recovered = request_preview(client, fixture.accounts[0].id, fixture.tokens[0])
        assert recovered.status_code == 200
        assert {item["uidvalidity"] for item in recovered.json["decisions"]} == {31}


@pytest.mark.parametrize(("field", "missing"), [
    ("source_folders", True), ("destination_folders", True),
    ("source_folders", False), ("destination_folders", False),
])
def test_import_requires_effective_folder_selections(import_fixture, field, missing, capsys):
    fixture, path, _, _ = import_fixture
    raw = path.read_bytes()
    settings = yaml.safe_load(raw)
    if missing:
        settings.pop(field)
    else:
        settings[field] = []
    path.write_text(yaml.safe_dump(settings))
    for options in (["--dry-run"], []):
        assert import_account(fixture.registry.path, path, *options) == 1
        assert "source and destination" in capsys.readouterr().err
    with fixture.registry._connect() as db:
        assert db.execute("SELECT COUNT(*) FROM account_yaml_imports").fetchone()[0] == 0
    path.write_bytes(raw)
    assert import_account(fixture.registry.path, path) == 0


def test_repeated_config_rejects_both_accounts_before_writing(import_fixture, tmp_path, capsys):
    fixture, first, _, _ = import_fixture
    second = fixture.root / "bob" / "settings.yaml"
    registry = tmp_path / "repeated-options.sqlite"

    for options in (["--dry-run"], []):
        with pytest.raises(SystemExit) as failure:
            import_account(registry, first, *options, f"--config={second}")
        assert failure.value.code == 2 and not registry.exists()
        assert "one --config" in capsys.readouterr().err
    assert import_account(registry, first) == 0
    assert import_account(registry, second, owner="bob") == 0
    from ish.account_registry import AccountRegistry

    restored = AccountRegistry(registry)
    alice, = restored.list_accounts("alice")
    bob, = restored.list_accounts("bob")
    assert alice.id != bob.id
    assert import_account(registry, first) == 0


def test_embedding_rotation_preserves_history_and_never_uses_yaml(move_fixture, tmp_path, monkeypatch, capsys):
    from ish import account_configuration
    from ish.account_configuration import AccountConfigurationService, ConfigurationError, CredentialProvider

    fixture = move_fixture
    key = tmp_path / "operator.key"
    key.write_bytes(Fernet.generate_key())
    key.chmod(0o600)
    monkeypatch.setenv("ISH_IMAP_KEY_FILE", str(key))
    account = fixture.accounts[0].id
    source = fixture.root / "alice" / "settings.yaml"
    assert import_account(fixture.registry.path, source) == 0
    other_source = fixture.root / "bob" / "settings.yaml"
    other_account = fixture.accounts[1].id
    assert import_account(fixture.registry.path, other_source, owner="bob") == 0
    other_source.unlink()
    source.unlink()
    secret_file = tmp_path / "new-embedding.key"
    secret_file.write_text("synthetic-rotated-embedding-token\n")
    secret_file.chmod(0o600)
    service = AccountConfigurationService(fixture.registry)

    def rotate(owner):
        return account_cli.main(["rotate-embedding-key", "--registry", str(fixture.registry.path),
                                 "--owner", owner, "--account", account, "--key-file", str(secret_file)])

    with fixture.app.test_client() as client:
        headers = {"Authorization": f"Bearer {fixture.tokens[0]}"}
        url = f"/v1/accounts/{account}/imap"
        before = client.get(url, headers=headers).json
        assert client.patch(url, headers=headers, json={
            "revision": before["revision"], "dry_run": False, "password": "later-imap-override",
        }).status_code == 200
        prepare_model(fixture, 0, source_only=True)
        prepared = preview(client, fixture)
        selection = [proposals(prepared)[1]]
        completed = approve(client, fixture, prepared, selection).json
        assert completed["items"][0]["status"] == "applied"
        prior_revision = service.resolve("alice", account).revision
        with monkeypatch.context() as unauthorized:
            forbid_read = Mock(side_effect=AssertionError("foreign rotation opened key file"))
            unauthorized.setattr(account_configuration, "_read_embedding_key", forbid_read)
            assert rotate("bob") == 1
            forbid_read.assert_not_called()
        secret_file.chmod(0o644)
        assert rotate("alice") == 1
        secret_file.chmod(0o600)
        assert service.resolve("alice", account).revision == prior_revision
        with fixture.registry._connect() as db:
            prior_receipts = db.execute("SELECT account_id, sealed_source FROM account_yaml_imports ORDER BY account_id").fetchall()
        with monkeypatch.context() as broken:
            broken.setattr(CredentialProvider, "seal", Mock(side_effect=ConfigurationError(
                503, "credential_unavailable", "Could not encrypt the embedding credential.",
            )))
            assert rotate("alice") == 1
        assert service.resolve("alice", account).revision == prior_revision
        assert rotate("alice") == 0
        assert service.resolve("alice", account).revision != prior_revision
        assert approve(client, fixture, prepared, selection).json == completed
        denied = approve(client, fixture, prepared, [proposals(prepared)[2]], key="old-after-rotation")
        assert denied.json["items"][0]["reason"] == "configuration_changed"
        assert fixture.mailboxes[0].native_moves == [("INBOX", 1, "INBOX/Work/A")]
        fixture.imap_factory.reset_mock()
        response = request_preview(client, account, fixture.tokens[0])
        assert response.status_code == 200
        fixture.embeddings.assert_not_called()
        result = client.get(url, headers=headers)
        assert not result.json["dry_run"] and "synthetic-rotated-embedding-token" not in result.text
    with fixture.registry._connect() as db:
        assert db.execute("SELECT account_id, sealed_source FROM account_yaml_imports ORDER BY account_id").fetchall() == prior_receipts
        assert db.execute("SELECT COUNT(*) FROM sorting_dispatches").fetchone()[0] == 1
    other, _ = service.network_config("bob", other_account, include_embeddings=True)
    assert other["openai_api_key"] == "embedding-secret"
    config, _ = service.network_config("alice", account, include_embeddings=True)
    assert config["openai_api_key"] == "synthetic-rotated-embedding-token"
    assert config["password"] == "later-imap-override"
    assert b"synthetic-rotated-embedding-token" not in fixture.registry.path.read_bytes()
    output = capsys.readouterr()
    assert "synthetic-rotated-embedding-token" not in output.out + output.err


def test_import_validates_retained_managed_folders(import_fixture, capsys):
    fixture, path, _, _ = import_fixture
    account = fixture.accounts[0].id
    url = f"/v1/accounts/{account}/imap"
    headers = {"Authorization": f"Bearer {fixture.tokens[0]}"}
    with fixture.app.test_client() as client:
        before = client.get(url, headers=headers).json
        bad = client.patch(url, headers=headers, json={
            "revision": before["revision"], "password": "retained-key", "destination_folders": [],
        }).json
        assert import_account(fixture.registry.path, path, "--dry-run") == 1
        assert import_account(fixture.registry.path, path) == 1
        capsys.readouterr()

        legacy = yaml.safe_load(path.read_text())
        legacy.pop("source_folders")
        legacy.pop("destination_folders")
        path.write_text(yaml.safe_dump(legacy))
        revision = client.get(url, headers=headers).json["revision"]
        assert revision != bad["revision"]
        repaired = client.patch(url, headers=headers, json={
            "revision": revision, "destination_folders": [{"name": "INBOX/Work", "include_subfolders": True}],
        })
        assert repaired.status_code == 200
        assert import_account(fixture.registry.path, path, "--dry-run") == 0
        assert import_account(fixture.registry.path, path) == 0
    assert fixture.imap_factory.call_count == 0


def _rotate_from_file(registry, account, key_file):
    return account_cli.main(["rotate-embedding-key", "--registry", str(registry.path),
                             "--owner", "alice", "--account", account, "--key-file", str(key_file)])


@pytest.mark.usefixtures("simulation_embeddings")
@pytest.mark.parametrize("line_ending", [None, b"\n", b"\r\n"], ids=["same-file", "copy-lf", "copy-crlf"])
def test_embedding_rotation_never_sends_the_registry_key(import_fixture, tmp_path, capsys, line_ending):
    from ish import sorting_preview
    from ish.account_configuration import AccountConfigurationService

    fixture, source, _, operator_key = import_fixture
    account = fixture.accounts[0].id
    assert import_account(fixture.registry.path, source) == 0
    source.unlink()
    service = AccountConfigurationService(fixture.registry)
    previous = service.resolve("alice", account)
    key_value = operator_key.read_bytes()
    candidate = operator_key
    if line_ending is not None:
        candidate = tmp_path / "copied.key"
        candidate.write_bytes(key_value + line_ending)
        candidate.chmod(0o600)
    outcome = _rotate_from_file(fixture.registry, account, candidate)

    with fixture.app.test_client() as client:
        assert request_preview(client, account, fixture.tokens[0]).status_code == 200
    sorting_preview.OpenAI.assert_not_called()
    from ish.account_worker import simulate_account

    assert simulate_account(fixture.registry, account)["dry_run"]
    assert sorting_preview.OpenAI.call_args.kwargs["api_key"] == "embedding-secret", "Provider credential changed"
    assert outcome == 1
    current = service.resolve("alice", account)
    assert current.revision == previous.revision and current.sealed_embedding_key == previous.sealed_embedding_key
    output = capsys.readouterr()
    assert key_value.decode() not in output.out + output.err


def test_embedding_rotation_rejects_mismounted_operator_key(move_fixture, tmp_path, monkeypatch, capsys):
    from ish.account_configuration import AccountConfigurationService, ConfigurationError

    fixture = move_fixture
    operator_key, wrong_key, candidate = [tmp_path / name for name in ("operator.key", "wrong.key", "replacement.key")]
    for path, secret in ((operator_key, Fernet.generate_key()), (wrong_key, Fernet.generate_key()),
                         (candidate, b"synthetic-new-provider-key\n")):
        path.write_bytes(secret)
        path.chmod(0o600)
    monkeypatch.setenv("ISH_IMAP_KEY_FILE", str(operator_key))
    source = fixture.root / "alice" / "settings.yaml"
    account, token = fixture.accounts[0].id, fixture.tokens[0]
    assert import_account(fixture.registry.path, source) == 0
    source.unlink()
    url = f"/v1/accounts/{account}/imap"
    headers = {"Authorization": f"Bearer {token}"}
    service = AccountConfigurationService(fixture.registry)
    with fixture.app.test_client() as client:
        before = client.get(url, headers=headers).json
        assert client.patch(url, headers=headers, json={"revision": before["revision"], "dry_run": False}).status_code == 200
        prepare_model(fixture, 0, source_only=True)
        proposal = preview(client, fixture)
        selection = [proposals(proposal)[1]]
        completed = approve(client, fixture, proposal, selection).json
        assert completed["items"][0]["status"] == "applied"

        tables = ("account_yaml_imports", "account_imap_configuration", "sorting_operations", "sorting_dispatches")

        def state():
            with fixture.registry._connect() as db:
                return [db.execute(f"SELECT * FROM {table}").fetchall() for table in tables]

        original = state()
        expected_revision = service.resolve("alice", account).revision
        with monkeypatch.context() as mismatch:
            mismatch.setenv("ISH_IMAP_KEY_FILE", str(wrong_key))
            rejected = _rotate_from_file(fixture.registry, account, candidate)
        try:
            restored, revision = service.network_config("alice", account, include_embeddings=True)
        except ConfigurationError:
            pytest.fail("The original operator key could no longer read the saved configuration")
        assert restored["openai_api_key"] == "embedding-secret"
        assert rejected == 1 and revision == expected_revision
        assert state() == original
        assert approve(client, fixture, proposal, selection).json == completed
    output = capsys.readouterr()
    for path in (operator_key, wrong_key, candidate):
        assert path.read_text().strip() not in output.out + output.err


def test_embedding_rotation_validates_and_seals_with_one_key_snapshot(import_fixture, tmp_path, monkeypatch, capsys):
    from ish import account_configuration
    from ish.account_configuration import AccountConfigurationService

    fixture, source, _, operator_key = import_fixture
    account = fixture.accounts[0].id
    assert import_account(fixture.registry.path, source) == 0
    source.unlink()
    replacement = tmp_path / "replacement.key"
    replacement.write_text("synthetic-replacement\n")
    replacement.chmod(0o600)
    key_reader = account_configuration._read_private_file
    snapshots = iter([operator_key.read_bytes(), Fernet.generate_key()])

    def changing_key(path, limit):
        if str(path) == str(operator_key):
            return next(snapshots)
        return key_reader(path, limit)

    with monkeypatch.context() as change:
        read = Mock(side_effect=changing_key)
        change.setattr(account_configuration, "_read_private_file", read)
        assert _rotate_from_file(fixture.registry, account, replacement) == 0
        assert sum(str(call.args[0]) == str(operator_key) for call in read.call_args_list) == 1
    service = AccountConfigurationService(fixture.registry)
    config, _ = service.network_config("alice", account, include_embeddings=True)
    assert config["openai_api_key"] == "synthetic-replacement"
    assert "synthetic-replacement" not in capsys.readouterr().out
