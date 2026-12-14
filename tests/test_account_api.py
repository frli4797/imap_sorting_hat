"""Exercise the account registry, CLI, and browser protocol without mail services."""

import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from threading import Thread
from uuid import uuid4

import pytest
import requests
from werkzeug.serving import make_server

from ish.account_api import COOKIE_NAME, create_app
from ish.account_cli import main
from ish.account_registry import SESSION_SECONDS, AccountRegistry


@pytest.fixture
def accounts(tmp_path):
    registry = AccountRegistry(tmp_path / "accounts.sqlite")
    registry.initialize()
    summaries = []
    for index, owner in enumerate(("alice", "alice", "bob")):
        path = tmp_path / f"legacy-{index}.yaml"
        path.write_text("password: imap-secret\nopenai_api_key: embedding-secret\n")
        summaries.append(registry.bootstrap(owner, "Work", path))
    tokens = {owner: registry.issue_token(owner) for owner in ("alice", "bob", "empty")}
    return registry, summaries, tokens


@pytest.fixture
def url(accounts, monkeypatch):
    registry, _, _ = accounts
    monkeypatch.delenv("ISH_ACCOUNT_HOSTS", raising=False)
    server = make_server("127.0.0.1", 0, create_app(registry.path, secure_cookie=False))
    thread = Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def auth(token):
    return {"Authorization": f"Bearer {token}"}


def test_http_owner_scoping_and_authentication(url, accounts):
    _, (first, second, foreign), tokens = accounts
    response = requests.get(f"{url}/v1/accounts", headers=auth(tokens["alice"]), timeout=5)
    assert response.status_code == 200
    assert sorted(response.json(), key=lambda account: account["id"]) == [
        {"id": account.id, "display_name": "Work"}
        for account in sorted((first, second), key=lambda account: account.id)
    ]
    assert response.headers["Cache-Control"] == "no-store"
    assert requests.get(
        f"{url}/v1/accounts", headers=auth(tokens["bob"]), timeout=5
    ).json() == [{"id": foreign.id, "display_name": "Work"}]
    assert requests.get(
        f"{url}/v1/accounts", headers=auth(tokens["empty"]), timeout=5
    ).json() == []

    for headers in ({}, auth("wrong"), auth(tokens["alice"][:-1] + "!")):
        for path in ("/v1/accounts", f"/v1/accounts/{first.id}"):
            denied = requests.get(url + path, headers=headers, timeout=5)
            assert denied.status_code == 401
            assert denied.headers["WWW-Authenticate"] == "Bearer"
            assert denied.json() == {"error": "Authentication required"}

    shown = requests.get(
        f"{url}/v1/accounts/{first.id}", headers=auth(tokens["alice"]), timeout=5
    )
    assert shown.json() == {"id": first.id, "display_name": "Work"}
    unavailable = [
        requests.get(f"{url}/v1/accounts/{account_id}", headers=auth(tokens["alice"]), timeout=5)
        for account_id in (foreign.id, uuid4())
    ]
    assert [result.status_code for result in unavailable] == [404, 404]
    assert unavailable[0].content == unavailable[1].content


def test_browser_session_over_http(url, accounts):
    registry, (first, _, foreign), tokens = accounts
    with requests.Session() as browser:
        page = browser.get(url, timeout=5)
        assert page.status_code == 200
        assert 'id="account"' in page.text
        script = browser.get(f"{url}/assets/picker.js", timeout=5)
        assert script.status_code == 200
        assert 'fetch("/v1/accounts")' in script.text
        assert 'fetch(`/v1/accounts/' in script.text
        assert browser.get(f"{url}/v1/accounts", timeout=5).status_code == 401
        assert browser.post(f"{url}/session", headers=auth("invalid"), timeout=5).status_code == 401

        signed_in = browser.post(f"{url}/session", headers=auth(tokens["alice"]), timeout=5)
        assert signed_in.status_code == 204
        assert signed_in.content == b""
        cookie = signed_in.headers["Set-Cookie"]
        assert "HttpOnly" in cookie and "SameSite=Strict" in cookie
        assert tokens["alice"] not in cookie
        session = browser.cookies[COOKIE_NAME]
        listed = browser.get(f"{url}/v1/accounts", timeout=5)
        assert len(listed.json()) == 2
        assert browser.get(f"{url}/v1/accounts/{first.id}", timeout=5).json() == {
            "id": first.id, "display_name": "Work",
        }
        assert browser.get(f"{url}/v1/accounts/{foreign.id}", timeout=5).status_code == 404
        assert browser.get(
            f"{url}/v1/accounts", headers=auth("invalid"), timeout=5
        ).status_code == 401

        assert browser.delete(f"{url}/session", timeout=5).status_code == 204
        assert registry.owner_for_session(session) is None
        assert browser.get(f"{url}/v1/accounts", timeout=5).status_code == 401


def test_session_expiry_and_credential_rotation(accounts, monkeypatch):
    registry, _, tokens = accounts
    app = create_app(registry.path)
    with app.test_client() as browser:
        login = browser.post("/session", headers=auth(tokens["alice"]), base_url="https://localhost")
        assert "Secure" in login.headers["Set-Cookie"]
    session = registry.start_session(tokens["alice"])
    assert registry.owner_for_session(session) == "alice"
    now = time.time()
    with monkeypatch.context() as clock:
        clock.setattr("ish.account_registry.time.time", lambda: now + SESSION_SECONDS + 1)
        assert registry.owner_for_session(session) is None

    new_token = registry.issue_token("alice")
    assert registry.owner_for_session(session) is None
    assert registry.owner_for_token(tokens["alice"]) is None
    assert registry.owner_for_token(new_token) == "alice"


def test_cli_queries_api_without_initializing_sorter(url, accounts, tmp_path):
    _, (first, _, foreign), tokens = accounts
    config_dir = tmp_path / "unused-sorter-config"
    env = {
        **os.environ,
        "ISH_ACCOUNT_API_URL": url,
        "ISH_ACCOUNT_TOKEN": tokens["alice"],
        "ISH_CONFIG_PATH": str(config_dir),
        "PYTHONPATH": os.pathsep.join(
            part for part in (str(Path(__file__).resolve().parents[1] / "src"), os.environ.get("PYTHONPATH"))
            if part
        ),
    }

    def run(*args, token=tokens["alice"]):
        return subprocess.run(
            [sys.executable, "-m", "ish", "accounts", *args],
            env={**env, "ISH_ACCOUNT_TOKEN": token},
            capture_output=True, text=True, timeout=10,
        )

    listed = run("list")
    assert listed.returncode == 0 and first.id in listed.stdout and foreign.id not in listed.stdout
    assert run("list", token=tokens["empty"]).stdout == "[]\n"
    shown = run("show", first.id)
    assert shown.returncode == 0 and first.id in shown.stdout and foreign.id not in shown.stdout
    for missing in (foreign.id, str(uuid4())):
        denied = run("show", missing)
        assert denied.returncode == 1 and denied.stderr == "Account not found.\n"
    invalid = run("list", token="bad")
    assert invalid.returncode == 1 and invalid.stderr == "Account API authentication failed.\n"
    assert not config_dir.exists()


def test_bootstrap_is_repeatable_without_reading_config_or_initializing_sorter(tmp_path, capsys):
    database = tmp_path / "registry.sqlite"
    legacy = tmp_path / "settings.yaml"
    legacy.write_text("legacy-password: hidden\n")

    def bootstrap(owner, display_name):
        return main([
            "bootstrap", "--registry", str(database), "--owner", owner, "--config", str(legacy),
            "--display-name", display_name,
        ])

    assert bootstrap("alice", "First") == 0
    before = AccountRegistry(database).list_accounts("alice")[0]
    assert bootstrap("alice", "Renamed") == 0
    after = AccountRegistry(database).list_accounts("alice")[0]
    assert before.id == after.id and after.display_name == "Renamed"
    assert bootstrap("bob", "Other") == 1
    assert AccountRegistry(database).list_accounts("bob") == []
    assert legacy.read_text() == "legacy-password: hidden\n"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["registry.sqlite", "settings.yaml"]
    assert "hidden" not in repr(capsys.readouterr())


def test_initialization_rejects_an_existing_sorter_database(tmp_path):
    path = tmp_path / "cache.sqlite"
    with sqlite3.connect(path) as database:
        database.execute("CREATE TABLE messages (uid INTEGER)")
    with pytest.raises(ValueError, match="not an ish account registry"):
        AccountRegistry(path).initialize()


def test_failed_bootstrap_rolls_back_owner_and_can_be_retried(tmp_path):
    registry = AccountRegistry(tmp_path / "registry.sqlite")
    registry.initialize()
    config = tmp_path / "settings.yaml"
    config.write_text("password: untouched\n")
    with sqlite3.connect(registry.path) as db:
        db.execute("""CREATE TRIGGER interrupt_bootstrap BEFORE INSERT ON accounts
                      BEGIN SELECT RAISE(ABORT, 'interrupted bootstrap'); END""")

    with pytest.raises(sqlite3.IntegrityError, match="interrupted bootstrap"):
        registry.bootstrap("alice", "Work", config)

    with sqlite3.connect(registry.path) as db:
        assert db.execute("SELECT id FROM owners").fetchall() == []
        assert db.execute("SELECT id FROM accounts").fetchall() == []
        db.execute("DROP TRIGGER interrupt_bootstrap")

    recovered = registry.bootstrap("alice", "Work", config)
    assert registry.bootstrap("alice", "Work", config) == recovered
