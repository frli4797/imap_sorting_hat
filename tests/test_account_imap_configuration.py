"""Offline safety fixtures for owner-scoped IMAP configuration."""

import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from threading import Event, Thread
from unittest.mock import Mock
from uuid import uuid4

import pytest
import yaml
from werkzeug.serving import make_server

from registry_fixtures import approve, historical_attempt, historical_preview, prepare_model, preview, proposals, request_preview

from ish.account_api import create_app
from ish.account_registry import AccountRegistry


@pytest.fixture
def imap_settings(tmp_path, monkeypatch):
    from cryptography.fernet import Fernet
    from ish.imap_configuration_probe import probe_account

    registry = AccountRegistry(tmp_path / "accounts.sqlite")
    entries, files = [], []
    for index, owner in enumerate(("alice", "alice", "bob")):
        path = tmp_path / f"settings-{index}.yaml"
        path.write_text(yaml.safe_dump({
            "host": "source.example.test", "username": f"legacy-{index}",
            "password": f"legacy-secret-{index}", "openai_api_key": "embedding-secret",
            "source_folders": ["INBOX"], "destination_folders": ["Archive"],
        }))
        entries.append(registry.bootstrap(owner, f"Account {index}", path))
        files.append(path)
    tokens = {owner: registry.issue_token(owner) for owner in ("alice", "bob")}
    key = tmp_path / "credential.key"
    key.write_bytes(Fernet.generate_key())
    key.chmod(0o600)
    monkeypatch.setenv("ISH_IMAP_KEY_FILE", str(key))
    monkeypatch.setenv("ISH_ALLOWED_IMAP_HOSTS", "source.example.test, other.example.test")
    monkeypatch.delenv("ISH_DRY_RUN", raising=False)
    fake_imap = Mock()
    fake_imap.list_folders.return_value = [
        ((), b"/", "INBOX"), ((), b"/", "Archive"), ((), b"/", "Archive/Receipts"),
    ]
    open_connection = Mock(return_value=fake_imap)
    monkeypatch.setattr("ish.account_mailbox.imapclient.IMAPClient", open_connection)
    runner = Mock(wraps=probe_account)
    app = create_app(registry.path, secure_cookie=False, imap_probe_runner=runner)
    return app, registry, entries, tokens, files, key, fake_imap, open_connection, runner


def request(client, method, account, token, body=None, action=""):
    """Drive the actual account HTTP routes with a fixture bearer credential."""
    return client.open(
        f"/v1/accounts/{account}/imap{action}", method=method, json=body,
        headers={"Authorization": f"Bearer {token}"},
    )


def test_folder_discovery_can_include_hierarchy(imap_settings):
    """Preserve the flat API and disclose only safe hierarchy metadata on request."""
    app, _, entries, tokens, _, _, mailbox, _, _ = imap_settings
    mailbox.list_folders.return_value = [
        ((), b"/", "INBOX"), ((b"\\Noselect",), b".", "Archive"),
        ((), b".", "Archive.Receipts"), ((), b".", "Archive.Private.2026"), ((), None, "Flat/Name"),
    ]
    account, token = entries[0].id, tokens["alice"]
    rules = {
        "source_folders": ["INBOX", {"name": "Archive", "include_subfolders": True}],
        "destination_folders": [{"name": "Archive", "include_subfolders": True}],
        "ignore_folders": [{"name": "Archive.Private", "include_subfolders": True}],
    }
    with app.test_client() as client:
        flat = request(client, "POST", account, token, rules, "/folders").json
        tree = request(client, "POST", account, token, rules, "/folders?hierarchy=true").json
    assert tree.pop("hierarchy") == [
        {"name": "INBOX", "delimiter": "/", "selectable": True, "effective": "source"},
        {"name": "Archive", "delimiter": ".", "selectable": False, "effective": "unassigned"},
        {"name": "Archive.Receipts", "delimiter": ".", "selectable": True, "effective": "destination"},
        {"name": "Archive.Private.2026", "delimiter": ".", "selectable": True, "effective": "ignored"},
        {"name": "Flat/Name", "delimiter": None, "selectable": True, "effective": "unassigned"},
    ]
    assert tree == flat
    assert flat["folders"] == ["INBOX", "Archive.Receipts", "Archive.Private.2026", "Flat/Name"]
    assert flat["resolved"] == {"source_folders": ["INBOX"], "destination_folders": ["Archive.Receipts"]}
    assert mailbox.list_folders.call_count == 2
    mailbox.fetch.assert_not_called()
    mailbox.select_folder.assert_not_called()


def test_foreign_and_unknown_imap_configuration_accesses_no_files_or_providers(imap_settings, monkeypatch):
    app, _, entries, tokens, _, _, _, connection, runner = imap_settings
    load_file = Mock(side_effect=AssertionError("foreign request read a settings file"))
    credentials = Mock(side_effect=AssertionError("foreign request opened credential provider"))
    monkeypatch.setattr("ish.account_configuration.read_legacy", load_file)
    monkeypatch.setattr("ish.account_configuration.CredentialProvider._fernet", credentials)
    with app.test_client() as client:
        for method, action in (("GET", ""), ("PATCH", ""), ("POST", "/test"), ("POST", "/folders")):
            foreign = request(client, method, entries[2].id, tokens["alice"], {}, action)
            unknown = request(client, method, str(uuid4()), tokens["alice"], {}, action)
            assert foreign.status_code == unknown.status_code == 404 and foreign.data == unknown.data
    load_file.assert_not_called()
    credentials.assert_not_called()
    runner.assert_not_called()
    connection.assert_not_called()


def test_explicit_migration_and_replacement_are_write_only_and_atomic(imap_settings, caplog):
    app, registry, entries, tokens, files, _, fake_imap, connection, _ = imap_settings
    account, token = entries[0].id, tokens["alice"]
    before = files[0].read_bytes()
    with app.test_client() as client:
        initial = request(client, "GET", account, token).json
        assert initial["mode"] == "legacy" and initial["credential_configured"]
        assert request(client, "PATCH", account, token, {
            "revision": initial["revision"], "dry_run": False,
        }).status_code == 422
        migrated = request(client, "PATCH", account, token, {
            "revision": initial["revision"], "password": "managed-secret",
            "destination_folders": [{"name": "Archive", "include_subfolders": True}],
        })
        assert migrated.status_code == 200 and migrated.json["mode"] == "managed"
        assert migrated.json["dry_run"] is True
        assert request(client, "POST", account, token, {}, "/test").status_code == 200
        fake_imap.login.assert_called_once_with("legacy-0", "managed-secret")
        assert connection.call_args.kwargs["ssl"] is True
        assert connection.call_args.kwargs["ssl_context"].check_hostname
        revision = migrated.json["revision"]
        replacement = request(client, "PATCH", account, token, {
            "revision": revision, "password": "replacement-secret",
        })
        assert replacement.status_code == 200 and replacement.json["revision"] != revision
        assert request(client, "PATCH", account, token, {
            "revision": revision, "password": "stale-secret",
        }).status_code == 409
        assert request(client, "POST", account, token, {}, "/test").status_code == 200
        assert fake_imap.login.call_args.args == ("legacy-0", "replacement-secret")
        rolled_back = request(client, "PATCH", account, token, {
            "revision": replacement.json["revision"], "use_legacy": True,
        })
        assert rolled_back.status_code == 200 and rolled_back.json["mode"] == "legacy"
        assert rolled_back.json["revision"] != initial["revision"]

    assert files[0].read_bytes() == before
    for secret in ("legacy-secret-0", "managed-secret", "replacement-secret", "embedding-secret"):
        assert secret not in json.dumps([initial, migrated.json, replacement.json, rolled_back.json])
        assert secret not in caplog.text
        assert secret.encode() not in registry.path.read_bytes()
    assert {item.id for item in registry.list_accounts("alice")} == {entries[0].id, entries[1].id}


def test_proposed_identity_requires_fresh_password_and_operator_allowlist(imap_settings):
    app, _, entries, tokens, _, _, fake_imap, connection, _ = imap_settings
    account, token = entries[0].id, tokens["alice"]
    with app.test_client() as client:
        revision = request(client, "GET", account, token).json["revision"]
        for action in ("/test", "/folders"):
            disallowed = request(client, "POST", account, token, {
                "revision": revision, "host": "unapproved.example.test", "password": "fresh-secret",
            }, action)
            assert disallowed.status_code == 422 and disallowed.json["code"] == "host_not_allowed"
            assert request(client, "POST", account, token, {"host": "other.example.test"}, action).status_code == 422
            assert request(client, "POST", account, token, {"username": "different"}, action).status_code == 422
        assert request(client, "PATCH", account, token, {
            "revision": revision, "revision": revision, "host": "unapproved.example.test", "password": "fresh-secret",
        }).status_code == 422
        connection.assert_not_called()
        result = request(client, "POST", account, token, {
            "revision": revision, "host": "other.example.test", "username": "new-login", "password": "new-secret",
            "destination_folders": [{"name": "Archive", "include_subfolders": True}],
        }, "/folders")
        assert result.status_code == 200
        assert result.json["resolved"]["destination_folders"] == ["Archive/Receipts"]
        assert connection.call_args.args == ("other.example.test",)
        fake_imap.login.assert_called_once_with("new-login", "new-secret")
        fake_imap.fetch.assert_not_called()
        fake_imap.move.assert_not_called()
        fake_imap.select_folder.assert_not_called()
        assert request(client, "GET", account, token).json["revision"] == revision


def test_invalid_and_competing_writes_do_not_overwrite_configuration(imap_settings):
    app, _, entries, tokens, _, _, _, connection, _ = imap_settings
    account, token = entries[1].id, tokens["alice"]
    with app.test_client() as client:
        value = request(client, "GET", account, token).json
        patch = {"revision": value["revision"], "password": "new-secret"}
        for update in ({"dry_run": "true"}, {"host": "https://source.example.test"},
                       {"source_folders": [{"name": "INBOX", "include_subfolders": "true"}]},
                       {"source_folders": ["INBOX\r\nMOVE"]}, {"embedding": "unknown"}):
            assert request(client, "PATCH", account, token, patch | update).status_code in (400, 422)
        assert request(client, "GET", account, token).json == value

    def write(dry_run):
        with app.test_client() as client:
            return request(client, "PATCH", account, token, patch | {"dry_run": dry_run})

    with ThreadPoolExecutor() as threads:
        responses = list(threads.map(write, (True, False)))
    assert sorted(response.status_code for response in responses) == [200, 409]
    connection.assert_not_called()


def test_managed_credentials_never_follow_changed_proposed_identity(imap_settings):
    app, _, entries, tokens, _, _, fake_imap, connection, _ = imap_settings
    account, token = entries[0].id, tokens["alice"]
    with app.test_client() as client:
        current = request(client, "GET", account, token).json
        managed = request(client, "PATCH", account, token, {
            "revision": current["revision"], "password": "managed-secret",
        }).json
        for changes in ({"host": "other.example.test"}, {"username": "different"}):
            assert request(client, "POST", account, token, changes, "/test").status_code == 422
            assert request(client, "PATCH", account, token, {
                "revision": managed["revision"], **changes,
            }).status_code == 422
        connection.assert_not_called()
        changed = request(client, "PATCH", account, token, {
            "revision": managed["revision"], "host": "other.example.test",
            "username": "different", "password": "new-identity-secret",
        }).json
        assert request(client, "POST", account, token, {}, "/test").status_code == 200
        assert connection.call_args.args == ("other.example.test",)
        fake_imap.login.assert_called_once_with("different", "new-identity-secret")
        refused = request(client, "PATCH", account, token, {
            "revision": changed["revision"], "use_legacy": True,
        })
        assert refused.status_code == 409 and refused.json["code"] == "legacy_identity_changed"


def test_credential_provider_failure_leaves_legacy_revision_and_files_unchanged(imap_settings):
    app, registry, entries, tokens, files, key, _, connection, _ = imap_settings
    account, token = entries[0].id, tokens["alice"]
    contents = files[0].read_bytes()
    with app.test_client() as client:
        original = request(client, "GET", account, token).json
        key.chmod(0o644)
        failed = request(client, "PATCH", account, token, {
            "revision": original["revision"], "password": "unwritten-secret",
        })
        assert failed.status_code == 503 and failed.json["code"] == "credential_unavailable"
        assert request(client, "GET", account, token).json == original
    with registry._connect() as db:
        assert db.execute("SELECT COUNT(*) FROM account_imap_configuration").fetchone()[0] == 0
    assert files[0].read_bytes() == contents
    assert b"unwritten-secret" not in registry.path.read_bytes()
    connection.assert_not_called()


def test_tls_failure_and_folder_discovery_have_no_message_side_effects(imap_settings, caplog):
    import ssl

    app, _, entries, tokens, _, _, fake_imap, connection, _ = imap_settings
    account, token = entries[0].id, tokens["alice"]
    fake_imap.folders = {"INBOX": {1: {b"\\Flagged"}, 2: {b"\\Seen"}}}
    before = deepcopy(fake_imap.folders)
    with app.test_client() as client:
        result = request(client, "POST", account, token, {}, "/folders")
        assert result.status_code == 200
        for name in ("fetch", "select_folder", "move", "copy", "add_flags", "expunge"):
            getattr(fake_imap, name).assert_not_called()
        connection.side_effect = ssl.SSLCertVerificationError("private cert error legacy-secret-0")
        failed = request(client, "POST", account, token, {}, "/test")
        assert failed.status_code == 502
        assert "legacy-secret-0" not in failed.get_data(as_text=True)
    assert fake_imap.folders == before and "legacy-secret-0" not in caplog.text


def test_settings_edits_invalidate_old_preview_but_keep_dispatch_claims_and_replays(
    approval_fixture, monkeypatch,
):
    fixture = approval_fixture
    account, token = fixture.accounts[0].id, fixture.tokens[0]

    with fixture.app.test_client() as client:
        first, stale = preview(client, fixture), preview(client, fixture)
        first_selection = [proposals(first)[1]]
        accepted = approve(client, fixture, first, first_selection)
        assert accepted.json["items"][0]["status"] == "applied"

        initial = request(client, "GET", account, token).json
        managed = request(client, "PATCH", account, token, {
            "revision": initial["revision"], "password": "managed-secret", "dry_run": False,
        }).json
        fixture.imap_factory.reset_mock()

        rejected = approve(client, fixture, stale, [proposals(stale)[2]], "stale-key")
        assert rejected.json["items"][0]["reason"] == "configuration_changed"
        assert approve(client, fixture, first, first_selection).json == accepted.json
        fixture.imap_factory.assert_not_called()

        rolled_back = request(client, "PATCH", account, token, {
            "revision": managed["revision"], "use_legacy": True,
        })
        assert rolled_back.status_code == 409 and rolled_back.json["code"] == "registry_only"
        assert approve(client, fixture, stale, [proposals(stale)[1]], "claim-key").status_code == 409
        assert len(fixture.mailboxes[0].native_moves) == 1
        with fixture.registry._connect() as db:
            assert db.execute("SELECT COUNT(*) FROM sorting_dispatches").fetchone()[0] == 1


def test_running_move_blocks_concurrent_configuration_patch(approval_fixture, monkeypatch):
    from threading import Event

    fixture = approval_fixture
    account, token = fixture.accounts[0].id, fixture.tokens[0]
    sent, release = Event(), Event()

    def hold_ack(uid):
        sent.set()
        assert release.wait(5)

    fixture.mailboxes[0].after_move = hold_ack
    with fixture.app.test_client() as client:
        configuration = request(client, "GET", account, token).json
        current = preview(client, fixture)
        proposal_id = proposals(current)[1]

    def move():
        with fixture.app.test_client() as client:
            return approve(client, fixture, current, [proposal_id])

    with ThreadPoolExecutor() as threads:
        pending = threads.submit(move)
        try:
            assert sent.wait(5)
            with fixture.app.test_client() as client:
                conflicted = request(client, "PATCH", account, token, {
                    "revision": configuration["revision"], "password": "new-pending-secret",
                })
                assert conflicted.status_code == 409 and conflicted.json["code"] == "configuration_busy"
        finally:
            release.set()
        assert pending.result(5).json["items"][0]["status"] == "applied"


def test_server_enforced_dry_run_cannot_be_overridden(imap_settings, monkeypatch):
    app, _, entries, tokens, _, _, _, _, _ = imap_settings
    account, token = entries[0].id, tokens["alice"]
    monkeypatch.setenv("ISH_DRY_RUN", "")
    with app.test_client() as client:
        original = request(client, "GET", account, token).json
        setting = request(client, "PATCH", account, token, {
            "revision": original["revision"], "password": "managed-secret", "dry_run": False,
        }).json
        assert setting["dry_run"] is False and setting["effective_dry_run"] is True


def test_cookie_configuration_requires_same_origin(imap_settings):
    app, _, entries, tokens, _, _, _, connection, runner = imap_settings
    path = f"/v1/accounts/{entries[0].id}/imap"
    with app.test_client() as client:
        client.post("/session", headers={"Authorization": f"Bearer {tokens['alice']}"})
        current = client.get(path).json
        patch = {"revision": current["revision"], "password": "unsubmitted-secret"}
        assert client.patch(path, json=patch).status_code == 403
        assert client.post(f"{path}/test", json={}, headers={"Origin": "http://other.test"}).status_code == 403
        runner.assert_not_called()
        connection.assert_not_called()
        assert client.patch(path, json=patch, headers={"Origin": "http://localhost"}).status_code == 200


def downgrade_to_v1(registry):
    """Keep the original v1 tables, as if opened from the move approval release."""
    with registry._connect() as db:
        db.execute("DROP TABLE automatic_previews")
        db.execute("DROP TABLE account_automation")
        db.execute("ALTER TABLE sorting_previews DROP COLUMN configuration_revision")
        db.execute("DROP TABLE account_imap_configuration")
        db.execute("DROP TABLE imap_revision_key")
        db.execute("DROP TABLE legacy_imap_bindings")
        db.execute("DROP TABLE IF EXISTS sorting_binding_aliases")
        db.execute("DROP TABLE sorting_binding_checks")
        db.execute("DROP INDEX IF EXISTS sorting_dispatches_by_operation")
        db.execute("DROP TABLE account_yaml_imports")
        db.execute("ALTER TABLE sorting_dispatches DROP COLUMN message_id_fingerprint")
        db.execute("PRAGMA user_version = 1")


@pytest.mark.parametrize("action", ["test", "folders"])
def test_password_probe_requires_revision_at_http_and_worker(imap_settings, action):
    from ish.account_configuration import ConfigurationError
    from ish.imap_configuration_probe import probe_account

    app, registry, accounts, tokens, _, _, _, connection, runner = imap_settings
    account, token = accounts[0].id, tokens["alice"]
    with app.test_client() as client:
        current = request(client, "GET", account, token).json
        missing = request(client, "POST", account, token, {"password": "typed-for-a"}, f"/{action}")
        assert missing.status_code == 400 and missing.json["code"] == "revision_required"
        runner.assert_not_called()
        changed = request(client, "PATCH", account, token, {
            "revision": current["revision"], "host": "other.example.test", "password": "fresh-for-b",
        })
        assert changed.status_code == 200
        stale = {"password": "typed-for-a", "revision": current["revision"]}
        response = request(client, "POST", account, token, stale, f"/{action}")
        assert response.status_code == 409 and response.json["code"] == "configuration_changed"
        for payload, expected in (({"password": "typed-for-a"}, 400), (stale, 409)):
            with pytest.raises(ConfigurationError) as failure:
                probe_account(registry, "alice", account, action, payload)
            assert failure.value.status == expected
        connection.assert_not_called()


@pytest.mark.parametrize("action", ["test", "folders"])
def test_cli_probe_binds_revision_before_prompt(imap_settings, configuration_url, monkeypatch, capsys, action):
    import requests
    from ish import account_cli

    _, _, accounts, tokens, _, _, _, connection, _ = imap_settings
    account, token = accounts[0].id, tokens["alice"]
    monkeypatch.setenv("ISH_ACCOUNT_API_URL", configuration_url)
    monkeypatch.setenv("ISH_ACCOUNT_TOKEN", token)
    url = f"{configuration_url}/v1/accounts/{account}/imap"

    def prompt(_):
        with requests.Session() as other:
            other.headers["Authorization"] = f"Bearer {token}"
            other.trust_env = False
            revision = other.get(url).json()["revision"]
            result = other.patch(url, json={
                "revision": revision, "host": "other.example.test",
                "username": "different", "password": "fresh-for-b",
            })
            assert result.status_code == 200
        return "typed-for-a"

    monkeypatch.setattr(account_cli.getpass, "getpass", prompt)
    assert account_cli.main(["imap", action, account, "--password"]) == 1
    captured = capsys.readouterr()
    assert "changed" in captured.err.lower()
    assert "typed-for-a" not in repr(captured)
    connection.assert_not_called()


@pytest.mark.parametrize("drift", ["host", "username"])
def test_v1_migration_pins_identity_before_first_login(imap_settings, drift):
    from ish.imap_configuration_probe import probe_account

    _, registry, accounts, tokens, files, _, _, connection, _ = imap_settings
    downgrade_to_v1(registry)
    app = create_app(registry.path, secure_cookie=False, imap_probe_runner=probe_account)
    account, token = accounts[0].id, tokens["alice"]
    with app.test_client() as client:
        current = request(client, "GET", account, token).json
        assert current["host"] == "source.example.test"
        settings = yaml.safe_load(files[0].read_text())
        settings[drift] = "other.example.test" if drift == "host" else "new-login"
        files[0].write_text(yaml.safe_dump(settings))
        for action in ("/test", "/folders"):
            response = request(client, "POST", account, token, {}, action)
            assert response.status_code == 422 and response.json["code"] == "credential_required"
        connection.assert_not_called()


@pytest.mark.parametrize("unavailable", ["missing", "malformed", "deep-yaml", "symlink", "hardlink"])
def test_v1_migration_leaves_unavailable_legacy_settings_untrusted(imap_settings, unavailable):
    from ish.imap_configuration_probe import probe_account

    _, registry, accounts, tokens, files, _, fake_imap, connection, _ = imap_settings
    path = files[0]
    contents = path.read_bytes()
    path.unlink()
    alias = path.with_suffix(".alias")
    alias.write_bytes(contents)
    if unavailable == "malformed":
        path.write_text("[ malformed")
    elif unavailable == "deep-yaml":
        path.write_text("[" * 1500 + "0" + "]" * 1500)
    elif unavailable == "symlink":
        path.symlink_to(alias)
    elif unavailable == "hardlink":
        os.link(alias, path)
    downgrade_to_v1(registry)
    app = create_app(registry.path, secure_cookie=False, imap_probe_runner=probe_account)
    path.unlink(missing_ok=True)
    path.write_bytes(contents)
    account, token = accounts[0].id, tokens["alice"]
    with app.test_client() as client:
        current = request(client, "GET", account, token).json
        rejected = request(client, "POST", account, token, {}, "/test")
        assert rejected.status_code == 422 and rejected.json["code"] == "credential_required"
        connection.assert_not_called()
        recovered = request(client, "PATCH", account, token, {
            "revision": current["revision"], "password": "fresh-for-recovery",
        })
        assert recovered.status_code == 200
        assert request(client, "POST", account, token, {}, "/test").status_code == 200
        fake_imap.login.assert_called_once_with("legacy-0", "fresh-for-recovery")


def test_v2_upgrade_never_pins_previously_unbound_legacy_login(imap_settings):
    from ish.imap_configuration_probe import probe_account

    _, registry, accounts, tokens, files, _, _, connection, _ = imap_settings
    account, token = accounts[0].id, tokens["alice"]
    with registry._connect() as db:
        db.execute("DELETE FROM legacy_imap_bindings WHERE account_id = ?", (account,))
        db.execute("DROP TABLE sorting_binding_aliases")
        db.execute("DROP TABLE sorting_binding_checks")
        db.execute("DROP INDEX sorting_dispatches_by_operation")
        db.execute("DROP TABLE automatic_previews")
        db.execute("DROP TABLE account_automation")
        db.execute("DROP TABLE account_yaml_imports")
        db.execute("ALTER TABLE sorting_dispatches DROP COLUMN message_id_fingerprint")
        db.execute("PRAGMA user_version = 2")
    files[0].write_text(files[0].read_text().replace("source.example.test", "other.example.test"))
    app = create_app(registry.path, secure_cookie=False, imap_probe_runner=probe_account)
    with app.test_client() as client:
        assert not request(client, "GET", account, token).json["credential_configured"]
        denied = request(client, "POST", account, token, {}, "/test")
        assert denied.status_code == 422 and denied.json["code"] == "credential_required"
    connection.assert_not_called()


@pytest.mark.parametrize(("historical_host", "alias_host", "spelling_changed"), [
    ("2001:0db8:0:0:0:0:0:1", "2001:db8::1", False),
    ("2001:0db8:0:0:0:0:0:1", "2001:db8::1", True),
    ("0:0:0:0:0:ffff:192.0.2.1", "::ffff:c000:201", True),
])
def test_v1_ipv6_uncertain_move_cannot_redispatch(
    move_fixture, imap_settings, monkeypatch, historical_host, alias_host, spelling_changed,
):
    from ish.account_configuration import normalize_host

    fixture = move_fixture
    path = fixture.root / "alice" / "settings.yaml"
    path.write_text(path.read_text().replace("alice.example.test", f"'{historical_host}'"))
    monkeypatch.setenv("ISH_ALLOWED_IMAP_HOSTS", historical_host)
    alias_path = path.with_name("same-mailbox.yaml")
    alias_path.write_text(path.read_text().replace(historical_host, alias_host))
    fixture.accounts.append(fixture.registry.bootstrap("alice", "Same mailbox", alias_path))
    fixture.tokens.append(fixture.tokens[0])
    alias_index = len(fixture.accounts) - 1
    fake_imap = fixture.clients["alice.example.test"]
    fixture.imap_factory.side_effect = lambda host, **kwargs: fake_imap
    monkeypatch.setattr("ish.account_mailbox.imapclient.IMAPClient", fixture.imap_factory)
    with fixture.registry._connect() as db:
        db.execute("UPDATE legacy_imap_bindings SET host = ? WHERE account_id = ?",
                   (normalize_host(alias_host), fixture.accounts[0].id))
    def v1_binding(settings):
        # Exact pre-#34 algorithm. It used the original spelling, including IPv6 padding.
        identity = [historical_host.rstrip(".").lower(), settings["username"]]
        return hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode()).hexdigest()

    old_preview = historical_preview(fixture, binding_for=v1_binding)
    selected = [proposals(old_preview)[1]]
    result = historical_attempt(fixture, old_preview, 1)
    assert result["items"][0]["status"] == "outcome_unknown"
    with fixture.registry._connect() as db:
        history = db.execute("SELECT * FROM sorting_operations").fetchall()
        dispatch = db.execute("SELECT * FROM sorting_dispatches").fetchall()
        assert dispatch[0][0] == v1_binding({"username": "alice"})
    downgrade_to_v1(fixture.registry)
    if spelling_changed:
        path.write_text(path.read_text().replace(historical_host, alias_host))
    fixture.app = create_app(fixture.registry.path, secure_cookie=False, preview_runner=fixture.runner,
                             apply_runner=fixture.apply)
    account, token = fixture.accounts[0].id, fixture.tokens[0]

    with fixture.app.test_client() as client:
        assert approve(client, fixture, old_preview, selected).json == result
        for changes in (None, {"password": "new-credential"}, {"use_legacy": True}):
            if changes:
                current = request(client, "GET", account, token).json
                updated = request(client, "PATCH", account, token, {"revision": current["revision"], **changes})
                assert updated.status_code == 200
            fresh = historical_preview(fixture)
            denied = approve(client, fixture, fresh, [proposals(fresh)[1]], str(uuid4()))
            assert denied.status_code == 409 and denied.json["code"] == "already_dispatched"
        alias_preview = historical_preview(fixture, index=alias_index)
        alias_retry = approve(client, fixture, alias_preview, [proposals(alias_preview)[1]], "alias-retry",
                              index=alias_index)
        assert alias_retry.status_code == 409 and alias_retry.json["code"] == "already_dispatched"
        assert approve(client, fixture, old_preview, selected).json == result
    fake_imap.move.assert_not_called()
    with fixture.registry._connect() as db:
        assert db.execute("SELECT * FROM sorting_operations").fetchall() == history
        assert db.execute("SELECT * FROM sorting_dispatches").fetchall() == dispatch


def test_v1_registry_upgrade_keeps_operation_history_and_claims(move_fixture):
    fixture = move_fixture
    with fixture.app.test_client() as client:
        before = historical_preview(fixture)
        selected = [proposals(before)[1]]
        completed = historical_attempt(fixture, before, 1, destination_uid=3)
        assert completed["items"][0]["status"] == "applied"

    with fixture.registry._connect() as db:
        history = db.execute("SELECT * FROM sorting_operations").fetchall()
        claims = db.execute("SELECT * FROM sorting_dispatches").fetchall()
    downgrade_to_v1(fixture.registry)
    app = create_app(fixture.registry.path, secure_cookie=False)
    with fixture.registry._connect() as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 10
        assert db.execute("SELECT * FROM sorting_operations").fetchall() == history
        assert db.execute("SELECT * FROM sorting_dispatches").fetchall() == claims
        assert db.execute("SELECT COUNT(*) FROM account_imap_configuration").fetchone()[0] == 0
    with app.test_client() as client:
        assert approve(client, fixture, before, selected).json == completed
    assert len(fixture.mailboxes[0].native_moves) == 1


@pytest.fixture
def configuration_url(imap_settings, monkeypatch):
    """Serve the real HTTP app with fixture-only IMAP connections."""
    app = imap_settings[0]
    monkeypatch.delenv("ISH_ACCOUNT_HOSTS", raising=False)
    server = make_server("127.0.0.1", 0, app, threaded=True)
    thread = Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def test_imap_cli_prompts_for_write_only_password_over_http(imap_settings, configuration_url, monkeypatch, capsys):
    from ish import account_cli

    _, _, entries, tokens, _, _, fake_imap, _, _ = imap_settings
    account = entries[0].id
    monkeypatch.setenv("ISH_ACCOUNT_API_URL", configuration_url)
    monkeypatch.setenv("ISH_ACCOUNT_TOKEN", tokens["alice"])
    prompt = Mock(return_value="cli-hidden-secret")
    monkeypatch.setattr(account_cli.getpass, "getpass", prompt)

    def cli(*args):
        return account_cli.main(["imap", *args])

    assert cli("show", account) == 0
    original = json.loads(capsys.readouterr().out)
    assert original["mode"] == "legacy"
    assert cli("configure", account, "--password", "--destination-folders",
               '[{"name":"Archive","include_subfolders":true}]') == 0
    saved = capsys.readouterr()
    assert "cli-hidden-secret" not in repr(saved)
    prompt.assert_called_once_with("IMAP password: ")
    assert json.loads(saved.out)["mode"] == "managed"
    assert cli("test", account) == 0
    assert json.loads(capsys.readouterr().out)["connected"]
    assert cli("folders", account) == 0
    folders = json.loads(capsys.readouterr().out)
    assert folders["resolved"]["destination_folders"] == ["Archive/Receipts"]
    assert fake_imap.login.call_args.args == ("legacy-0", "cli-hidden-secret")
    assert cli("configure", account, "--use-legacy") == 0
    assert json.loads(capsys.readouterr().out)["mode"] == "legacy"


@pytest.mark.skipif(os.environ.get("ISH_TEST_BROWSER") != "1", reason="opt-in Chromium regression")
def test_picker_edits_tests_discovers_and_switches_imap_accounts(imap_settings, configuration_url):
    from playwright.sync_api import expect, sync_playwright

    _, _, entries, tokens, _, _, fake_imap, connection, runner = imap_settings
    entered, release = Event(), Event()
    from ish.imap_configuration_probe import probe_account

    def slow_check(registry, owner, account, action, settings):
        if settings.get("username") == "slow-attempt":
            entered.set()
            assert release.wait(8)
        return probe_account(registry, owner, account, action, settings)

    runner.side_effect = slow_check
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=os.environ.get("ISH_TEST_BROWSER_EXECUTABLE"))
            page = browser.new_page(viewport={"width": 390, "height": 844})
            page.goto(configuration_url)
            page.get_by_label("Account credential").fill(tokens["alice"])
            page.get_by_role("button", name="Sign in").click()
            picker = page.get_by_label("Select an account")
            picker.select_option(entries[0].id)
            edit = page.get_by_role("button", name="Account details")
            edit.click()
            host = page.get_by_label("IMAP host")
            username = page.get_by_label("IMAP username")
            password = page.get_by_label("New IMAP password")
            status = page.locator("#imap-status")
            expect(host).to_have_value("source.example.test")
            expect(password).to_have_value("")
            expect(page.get_by_text("standalone sorter", exact=False)).to_be_visible()
            expect(page.get_by_role("button", name="Roles for Archive", exact=True)).to_have_accessible_description(
                "Destination Effective behavior: Parent folder"
            )

            host.fill("other.example.test")
            username.fill("new-browser-login")
            password.fill("browser-write-only")
            page.locator('[data-folder-group="destination_folders"]').get_by_label("Include subfolders").check()
            page.get_by_role("button", name="Test IMAP login").click()
            expect(status).to_have_text("IMAP login succeeded.")
            page.get_by_role("button", name="Discover folders").click()
            expect(page.get_by_role("button", name="Roles for Archive/Receipts", exact=True)).to_have_accessible_description(
                "Destination (inherited) Effective behavior: Eligible destination leaf"
            )
            assert fake_imap.login.call_args.args == ("new-browser-login", "browser-write-only")

            for field, new_value, old_value in (
                (host, "source.example.test", "other.example.test"),
                (username, "another-browser-login", "new-browser-login"),
            ):
                count = fake_imap.login.call_count
                field.fill(new_value)
                expect(password).to_have_value("")
                expect(status).to_have_text("")
                expect(page.locator("#imap-discovery")).to_be_hidden()
                for action in ("Test IMAP login", "Discover folders", "Save IMAP settings"):
                    page.get_by_role("button", name=action).click()
                    expect(status).to_contain_text("new password")
                assert fake_imap.login.call_count == count
                password.fill("discard-on-edit-back")
                field.fill(old_value)
                expect(password).to_have_value("")
                page.get_by_role("button", name="Test IMAP login").click()
                expect(status).to_contain_text("new password")
                assert fake_imap.login.call_count == count
                password.fill("fresh-after-edit")
                page.get_by_role("button", name="Test IMAP login").click()
                expect(status).to_have_text("IMAP login succeeded.")
                page.get_by_role("button", name="Discover folders").click()
                expect(page.locator("#imap-discovery")).to_be_visible()
                assert fake_imap.login.call_args.args == ("new-browser-login", "fresh-after-edit")


            password.fill("discard-on-original-identity")
            host.fill("source.example.test")
            username.fill("legacy-0")
            expect(password).to_have_value("")
            expect(page.locator("#imap-discovery")).to_be_hidden()
            page.get_by_role("button", name="Test IMAP login").click()
            expect(status).to_have_text("IMAP login succeeded.")
            assert fake_imap.login.call_args.args == ("legacy-0", "legacy-secret-0")

            page.get_by_role("button", name="Cancel IMAP edits").click()
            page.get_by_role("dialog", name="Discard unsaved IMAP edits?").get_by_role(
                "button", name="Discard edits",
            ).click()
            expect(password).to_be_hidden()
            edit.click()
            expect(host).to_have_value("source.example.test")
            expect(password).to_have_value("")
            expect(page.get_by_role("button", name="Roles for Archive", exact=True)).to_have_accessible_description(
                "Destination Effective behavior: Parent folder"
            )

            username.fill("slow-attempt")
            password.fill("discard-on-switch")
            page.get_by_role("button", name="Test IMAP login").click()
            assert entered.wait(5)
            picker.select_option(entries[1].id)
            edit.click()
            expect(username).to_have_value("legacy-1")
            expect(password).to_have_value("")
            release.set()
            expect(status).to_have_text("")

            picker.select_option(entries[0].id)
            edit.click()
            host.fill("other.example.test")
            username.fill("saved-browser-login")
            password.fill("browser-fresh-secret")
            page.get_by_role("button", name="Save IMAP settings").click()
            expect(status).to_have_text("IMAP settings saved.")
            expect(password).to_have_value("")
            expect(page.get_by_label("Dry-run mode")).to_be_checked()
            assert "browser-fresh-secret" not in page.evaluate(
                "JSON.stringify([Object.entries(localStorage), Object.entries(sessionStorage)])"
            )
            page.reload()
            picker.select_option(entries[0].id)
            edit.click()
            expect(username).to_have_value("saved-browser-login")
            expect(password).to_have_value("")
            browser.close()
    finally:
        release.set()
    assert connection.call_count >= 2
    fake_imap.move.assert_not_called()
    fake_imap.fetch.assert_not_called()


@pytest.mark.skipif(os.environ.get("ISH_TEST_BROWSER") != "1", reason="opt-in Chromium regression")
def test_picker_maps_folder_rules_and_ignores_late_discovery(imap_settings, configuration_url):
    """Edit a discovered hierarchy without losing unmatched paths or another account's draft."""
    from playwright.sync_api import expect, sync_playwright
    from ish.account_configuration import ConfigurationError
    from ish.imap_configuration_probe import probe_account

    app, _, entries, tokens, files, _, mailbox, _, runner = imap_settings
    first, second = [entry.id for entry in entries[:2]]
    token = tokens["alice"]
    files[1].write_text(files[1].read_text().replace("password: legacy-secret-1\n", ""))
    with app.test_client() as client:
        current = request(client, "GET", first, token).json
        saved = request(client, "PATCH", first, token, {
            "revision": current["revision"], "password": "synthetic-password",
            "source_folders": [{"name": "INBOX", "include_subfolders": True}, "Unlisted source"],
            "destination_folders": [{"name": "Archive.2026", "include_subfolders": False}, "Unlisted"],
        }).json
    mailbox.list_folders.return_value = [
        ((), b".", "Inbox"), ((), b".", "INBOX.New"), ((), b".", "Archive"),
        ((), b".", "Archive.2026"), ((), b".", "Archive.Private"),
        ((b"\\Noselect",), b".", "Labels"), ((), b".", "Labels.Review"), ((), None, "Flat/Name"),
    ]
    entered, release, fail_refresh = Event(), Event(), Event()

    def delayed(registry, owner, account, action, settings):
        if fail_refresh.is_set():
            raise ConfigurationError(502, "discovery_failed", "Synthetic discovery unavailable.")
        if account == first and settings.get("revision") != saved["revision"]:
            entered.set()
            assert release.wait(8)
            return {"folders": ["Late"], "resolved": {"destination_folders": []}}
        return probe_account(registry, owner, account, action, settings)

    runner.side_effect = delayed
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=os.environ.get("ISH_TEST_BROWSER_EXECUTABLE"))
            page = browser.new_page(viewport={"width": 390, "height": 844})
            page.goto(configuration_url)
            page.get_by_label("Account credential").fill(token)
            page.get_by_role("button", name="Sign in").click()
            picker = page.get_by_label("Select an account")
            edit = page.get_by_role("button", name="Account details")
            picker.select_option(first)
            expect(page.locator("#imap-list-notice")).to_be_visible()
            expect(edit).to_have_accessible_description(
                "With a saved login, Account details contacts the IMAP server to list folders without reading messages or changing mail."
            )
            runner.assert_not_called()
            edit.click()
            def roles_for(folder):
                return page.get_by_role("button", name=f"Roles for {folder}", exact=True)

            def set_rules(folder, choices):
                roles_for(folder).click()
                dialog = page.get_by_role("dialog", name=f"Roles for {folder}", exact=True)
                for role, scope in choices.items():
                    dialog.get_by_role("group", name=role, exact=True).get_by_role("radio", name=scope, exact=True).check()
                dialog.get_by_role("button", name="Apply rules").click()

            archive = roles_for("Archive")
            year = roles_for("Archive.2026")
            expect(year).to_have_accessible_description("Destination Effective behavior: Eligible destination leaf")
            assert runner.call_args.args[-1] == {"revision": saved["revision"]}
            expect(roles_for("Inbox")).to_have_accessible_description("Source + subfolders Effective behavior: Source for scanning")
            descendant = roles_for("INBOX.New")
            expect(descendant).to_have_accessible_description("Source (inherited) Effective behavior: Source for scanning")
            expect(archive).to_have_accessible_description("No rules Effective behavior: Parent folder")
            expect(roles_for("Labels")).to_have_accessible_description("No rules Effective behavior: Container")
            expect(roles_for("Flat/Name")).to_have_accessible_description("No rules Effective behavior: Unused")
            expect(page.locator("#imap-unlisted")).to_contain_text("2 unlisted")
            disclosure = page.get_by_role("button", name="Subfolders of Archive", exact=True)
            disclosure.click()
            expect(disclosure).to_have_attribute("aria-expanded", "false")
            expect(year).to_be_hidden()
            disclosure.click()
            expect(year).to_be_visible()
            for width in (320, 768, 1366):
                page.set_viewport_size({"width": width, "height": 720})
                archive.click()
                dialog = page.get_by_role("dialog", name="Roles for Archive")
                dialog.get_by_role("group", name="Source", exact=True).get_by_role("radio", name="This folder", exact=True).check()
                assert dialog.evaluate("node => node.scrollWidth <= node.clientWidth")
                page.keyboard.press("Escape")
                expect(dialog).to_be_hidden()
                expect(archive).to_be_focused()
                expect(archive).to_have_accessible_description("No rules Effective behavior: Parent folder")
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            set_rules("Archive", {})
            expect(archive).to_have_accessible_description("No rules Effective behavior: Parent folder")
            roles_for("Labels").click()
            dialog = page.get_by_role("dialog", name="Roles for Labels", exact=True)
            expect(dialog.get_by_role("group", name="Source", exact=True).get_by_role("radio", name="This folder")).to_be_disabled()
            dialog.get_by_role("button", name="Cancel", exact=True).click()

            set_rules("Archive", {"Destination": "Include subfolders"})
            set_rules("Inbox", {"Source": "This folder"})
            set_rules("Labels.Review", {"Ignore": "This folder"})
            private = roles_for("Archive.Private")
            set_rules("Archive.Private", {"Source": "This folder", "Destination": "This folder", "Ignore": "This folder"})
            expect(private).to_have_accessible_description("Source · Destination · Destination (inherited) · Ignore")
            expect(private).to_be_focused()
            expect(page.locator("#imap-effective-status")).to_contain_text("Refresh folders")
            expect(year).to_have_accessible_description("Destination · Destination (inherited)")
            assert mailbox.list_folders.call_count == 1
            with app.test_client() as client:
                assert request(client, "GET", first, token).json["revision"] == saved["revision"]
            refresh = page.get_by_role("button", name="Refresh folders")
            fail_refresh.set()
            refresh.click()
            expect(page.locator("#imap-status")).to_have_text("Synthetic discovery unavailable.")
            expect(private).to_have_accessible_description("Source · Destination · Destination (inherited) · Ignore")
            fail_refresh.clear()
            refresh.click()
            expect(private).to_have_accessible_description(
                "Source · Destination · Destination (inherited) · Ignore Effective behavior: Ignored"
            )
            expect(year).to_have_accessible_description(
                "Destination · Destination (inherited) Effective behavior: Eligible destination leaf"
            )
            expect(descendant).to_have_accessible_description("No rules Effective behavior: Unused")
            assert mailbox.list_folders.call_count == 2
            page.get_by_role("button", name="Save IMAP settings").click()
            expect(page.locator("#imap-status")).to_have_text("IMAP settings saved.")
            expect(page.locator("#imap-effective-status")).to_contain_text("Refresh folders")
            assert mailbox.list_folders.call_count == 2
            with app.test_client() as client:
                persisted = request(client, "GET", first, token).json
            assert persisted["destination_folders"] == ["Archive.2026", "Unlisted",
                                                          {"name": "Archive", "include_subfolders": True}, "Archive.Private"]
            assert persisted["ignore_folders"] == ["Labels.Review", "Archive.Private"]
            assert persisted["source_folders"] == ["INBOX", "Unlisted source", "Archive.Private"]

            page.get_by_role("button", name="Back to Preview").click()
            edit.click()
            assert entered.wait(5)
            expect(page.get_by_label("IMAP host")).to_be_enabled()
            with page.expect_event("requestfailed", predicate=lambda request: f"/{first}/imap/folders" in request.url):
                picker.select_option(second)
            edit.click()
            expect(page.get_by_label("IMAP username")).to_have_value("legacy-1")
            expect(page.locator("#imap-discovery")).to_be_hidden()
            assert runner.call_args.args[2] == first
            page.get_by_label("New IMAP password").fill("synthetic-second-password")
            page.get_by_role("button", name="Discover folders").click()
            expect(year).to_have_accessible_description("No rules Effective behavior: Unused")
            release.set()
            expect(page.get_by_text("Late", exact=True)).to_have_count(0)
            assert mailbox.list_folders.call_count == 3
            year.click()
            dialog = page.get_by_role("dialog", name="Roles for Archive.2026")
            dialog.get_by_role("group", name="Ignore", exact=True).get_by_role("radio", name="This folder").check()
            picker.evaluate(
                "(select, account) => { select.value = account; select.dispatchEvent(new Event('change')); }",
                first,
            )
            expect(dialog).to_be_hidden()
            expect(page.locator("#folder-roles-dialog")).to_be_empty()
            browser.close()
    finally:
        release.set()
    mailbox.fetch.assert_not_called()
    mailbox.move.assert_not_called()


@pytest.mark.skipif(os.environ.get("ISH_TEST_BROWSER") != "1", reason="opt-in Chromium regression")
def test_picker_does_not_apply_discovery_to_newer_draft_rules(imap_settings, configuration_url):
    """Keep edits made during automatic discovery and resolve them only on refresh."""
    from playwright.sync_api import expect, sync_playwright
    from ish.imap_configuration_probe import probe_account

    _, _, entries, tokens, _, _, mailbox, _, runner = imap_settings
    started, release = Event(), Event()

    def delayed(registry, owner, account, action, settings):
        if set(settings) == {"revision"}:
            started.set()
            assert release.wait(8)
        return probe_account(registry, owner, account, action, settings)

    runner.side_effect = delayed
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=os.environ.get("ISH_TEST_BROWSER_EXECUTABLE"))
            page = browser.new_page(viewport={"width": 390, "height": 844})
            page.goto(configuration_url)
            page.get_by_label("Account credential").fill(tokens["alice"])
            page.get_by_role("button", name="Sign in").click()
            page.get_by_label("Select an account").select_option(entries[0].id)
            page.get_by_role("button", name="Account details").click()
            expect(page.locator("#imap-discovery-status")).to_have_text("Discovering folders…")
            assert started.wait(5)
            page.get_by_label("Source folder name", exact=True).fill("Archive/Receipts")
            release.set()
            receipts = page.get_by_role("button", name="Roles for Archive/Receipts", exact=True)
            expect(receipts).to_have_accessible_description("Source")
            expect(page.locator("#imap-effective-status")).to_contain_text("Refresh folders")
            page.get_by_role("button", name="Refresh folders").click()
            expect(receipts).to_have_accessible_description("Source Effective behavior: Source for scanning")
            browser.close()
    finally:
        release.set()
    assert mailbox.list_folders.call_count == 2
    mailbox.fetch.assert_not_called()


def test_external_legacy_identity_change_cannot_reuse_bound_password(imap_settings):
    app, registry, entries, tokens, files, _, fake_imap, connection, _ = imap_settings
    account, token = entries[0].id, tokens["alice"]
    files[0].write_text(files[0].read_text().replace("source.example.test", "other.example.test"))
    assert registry.bootstrap("alice", "Renamed", files[0]).id == account
    with app.test_client() as client:
        rejected = request(client, "POST", account, token, {}, "/test")
        assert rejected.status_code == 422 and rejected.json["code"] == "credential_required"
        connection.assert_not_called()
        revision = request(client, "GET", account, token).json["revision"]
        fresh = {"revision": revision, "password": "fresh-only"}
        assert request(client, "POST", account, token, fresh, "/test").status_code == 200
        assert connection.call_args.args == ("other.example.test",)
        fake_imap.login.assert_called_once_with("legacy-0", "fresh-only")


def test_indexed_preview_leaves_login_and_host_checks_to_approval(
    approval_fixture, monkeypatch,
):
    fixture = approval_fixture
    account, token = fixture.accounts[0].id, fixture.tokens[0]

    with fixture.app.test_client() as client:
        original = request(client, "GET", account, token).json
        saved = request(client, "PATCH", account, token, {
            "revision": original["revision"], "username": "managed-login",
            "password": "managed-move-secret", "dry_run": False,
        })
        assert saved.status_code == 200
        prepare_model(fixture, 0, source_only=True)
        fixture.imap_factory.reset_mock()
        proposal = preview(client, fixture)
        fixture.imap_factory.assert_not_called()
        fake = fixture.clients["alice.example.test"]
        accepted = approve(client, fixture, proposal, [proposals(proposal)[1]])
        assert accepted.json["items"][0]["status"] == "applied"
        assert fake.login.call_args.args == ("managed-login", "managed-move-secret")

        monkeypatch.setenv("ISH_ALLOWED_IMAP_HOSTS", "bob.example.test")
        fixture.imap_factory.reset_mock()
        forbidden = approve(client, fixture, proposal, [proposals(proposal)[2]], "policy-changed")
        assert forbidden.json["items"][0]["reason"] == "host_not_allowed"
        indexed = request_preview(client, account, token)
        assert indexed.status_code == 200 and proposals(indexed.json)
        fixture.imap_factory.assert_not_called()
    assert len(fixture.mailboxes[0].native_moves) == 1


def test_probe_deadline_uses_stdin_for_proposed_password(imap_settings, monkeypatch):
    from ish.account_configuration import ConfigurationError
    from ish.imap_configuration_probe import PROBE_SECONDS, run_probe

    _, registry, accounts, _, _, _, _, _, _ = imap_settings

    payload = {"password": "test-only-secret", "revision": "a" * 64}

    def blocked(command, **options):
        assert "test-only-secret" not in repr(command)
        assert json.loads(options["input"])[-1] == payload
        assert options["timeout"] == PROBE_SECONDS
        raise subprocess.TimeoutExpired(command, PROBE_SECONDS)

    monkeypatch.setattr("ish.imap_configuration_probe.subprocess.run", blocked)
    with pytest.raises(ConfigurationError, match="exceeded its deadline") as failure:
        run_probe(registry, "alice", accounts[0].id, "test", payload)
    assert failure.value.status == 504
    assert "test-only-secret" not in str(failure.value)
