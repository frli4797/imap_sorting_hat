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

LEGACY_SETTINGS = (
    "host: imap.example.test\nusername: sample@example.test\n"
    "password: fixture-imap-secret\nopenai_api_key: fixture-embedding-secret\n"
)


@pytest.fixture
def accounts(tmp_path):
    registry = AccountRegistry(tmp_path / "accounts.sqlite")
    registry.initialize()
    summaries = []
    for index, owner in enumerate(("alice", "alice", "bob")):
        path = tmp_path / f"legacy-{index}.yaml"
        path.write_text(LEGACY_SETTINGS)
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
        assert '<script type="module" src="/assets/picker.js">' in page.text
        assets = {
            "picker.js": "javascript",
            "account-api.js": "javascript",
            "imap-settings.js": "javascript",
            "model-report.js": "javascript",
            "sorting-review.js": "javascript",
            "folder-tree.js": "javascript",
            "message-review.js": "javascript",
            "picker.css": "text/css",
        }
        for asset, mime in assets.items():
            response = browser.get(f"{url}/assets/{asset}", timeout=5)
            assert response.status_code == 200 and response.content, asset
            assert mime in response.headers["Content-Type"], asset
            assert response.headers["X-Content-Type-Options"] == "nosniff"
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


def test_picker_prefers_checkout_over_legacy_assets(accounts, monkeypatch, tmp_path):
    """Keep the picker available after an editable upgrade leaves a legacy directory."""
    registry, _, _ = accounts
    package = tmp_path / "src" / "ish"
    legacy = package / "account_web"
    legacy.mkdir(parents=True)
    (legacy / ".DS_Store").write_bytes(b"ignored legacy file")
    (tmp_path / "pyproject.toml").touch()
    web = tmp_path / "web"
    web.mkdir()
    assets = {
        "/": ("picker.html", b'<script type="module" src="/assets/picker.js"></script>'),
        "/assets/picker.js": ("picker.js", b'import "./account-api.js";'),
        "/assets/account-api.js": ("account-api.js", b'export const accountsPath = "/v1/accounts";'),
    }
    for name, body in assets.values():
        (web / name).write_bytes(body)
    monkeypatch.setattr("ish.account_api.__file__", str(package / "account_api.py"))

    with create_app(registry.path).test_client() as browser:
        for url, (_, body) in assets.items():
            response = browser.get(url)
            assert response.status_code == 200, url
            assert response.data == body
        assert browser.get("/assets/.DS_Store").status_code == 404


def test_installed_picker_does_not_serve_neighboring_web_directory(accounts, monkeypatch, tmp_path):
    """Keep an install with missing assets from serving an unrelated web directory."""
    registry, _, _ = accounts
    package = tmp_path / "site-packages" / "ish"
    package.mkdir(parents=True)
    web = tmp_path / "web"
    web.mkdir()
    (web / "picker.html").write_text("unrelated page")
    monkeypatch.setattr("ish.account_api.__file__", str(package / "account_api.py"))

    with create_app(registry.path).test_client() as browser:
        assert browser.get("/").status_code == 404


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


def test_bootstrap_is_repeatable_without_modifying_config_or_initializing_sorter(tmp_path, capsys):
    database = tmp_path / "registry.sqlite"
    legacy = tmp_path / "settings.yaml"
    legacy.write_text(LEGACY_SETTINGS)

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
    assert legacy.read_text() == LEGACY_SETTINGS
    assert sorted(path.name for path in tmp_path.iterdir()) == ["registry.sqlite", "settings.yaml"]
    assert "fixture-imap-secret" not in repr(capsys.readouterr())


def test_initialization_rejects_an_existing_sorter_database(tmp_path):
    path = tmp_path / "cache.sqlite"
    with sqlite3.connect(path) as database:
        database.execute("CREATE TABLE messages (uid INTEGER)")
    path.chmod(0o600)
    with pytest.raises(ValueError, match="not an ish account registry"):
        AccountRegistry(path).initialize()


def test_failed_bootstrap_rolls_back_owner_and_can_be_retried(tmp_path):
    registry = AccountRegistry(tmp_path / "registry.sqlite")
    registry.initialize()
    config = tmp_path / "settings.yaml"
    config.write_text(LEGACY_SETTINGS)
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


@pytest.mark.parametrize("contents", [
    b"",
    b"[]\n",
    b"unrelated: true\n",
    b"host: imap.example.test\nusername: []\n",
    b"host: imap.example.test\nusername: [fixture-imap-secret\n",
    b"\xff\xfe\xff",
])
def test_invalid_legacy_settings_create_no_registration(tmp_path, contents, capsys):
    database = tmp_path / "registry.sqlite"
    legacy = tmp_path / "settings.yaml"
    legacy.write_bytes(contents)
    args = [
        "bootstrap", "--registry", str(database), "--owner", "alice",
        "--config", str(legacy), "--display-name", "Work",
    ]
    assert main(args) == 1
    assert not database.exists()
    assert legacy.read_bytes() == contents
    output = capsys.readouterr()
    assert output.out == ""
    assert "Legacy settings must be" in output.err
    assert "fixture-imap-secret" not in output.err

    registry = AccountRegistry(database)
    registry.initialize()
    assert main(args) == 1
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT id FROM owners").fetchall() == []
        assert db.execute("SELECT id FROM accounts").fetchall() == []


def test_bootstrap_refuses_registry_as_legacy_settings(tmp_path):
    registry = AccountRegistry(tmp_path / "registry.sqlite")
    registry.initialize()
    alias = tmp_path / "settings.yaml"
    alias.hardlink_to(registry.path)
    for path in (registry.path, alias):
        with pytest.raises(ValueError, match="Choose the legacy settings file"):
            registry.bootstrap("alice", "Work", path)
    assert registry.list_accounts("alice") == []


def test_bootstrap_refuses_hard_link_to_another_owners_settings(tmp_path):
    registry = AccountRegistry(tmp_path / "registry.sqlite")
    config = tmp_path / "settings.yaml"
    config.write_text(LEGACY_SETTINGS)
    alice = registry.bootstrap("alice", "Work", config)

    alias = tmp_path / "alias.yaml"
    alias.hardlink_to(config)
    with pytest.raises(ValueError, match="single hard link"):
        registry.bootstrap("bob", "Other", alias)

    with sqlite3.connect(registry.path) as db:
        assert db.execute("SELECT id FROM owners").fetchall() == [("alice",)]
        assert db.execute("SELECT id, owner_id, config_path FROM accounts").fetchall() == [
            (alice.id, "alice", str(config.resolve())),
        ]
    assert registry.get_account("alice", alice.id) == alice
    alias.unlink()
    assert registry.bootstrap("alice", "Work", config) == alice


def test_registry_rejects_unsafe_permissions_before_adoption_or_startup(tmp_path):
    registry = AccountRegistry(tmp_path / "registry.sqlite")
    registry.initialize()
    assert registry.path.stat().st_mode & 0o777 == 0o600

    registry.path.chmod(0o644)
    for operation in (registry.initialize, registry.check_schema, lambda: create_app(registry.path)):
        with pytest.raises(ValueError, match="chmod 600"):
            operation()
    assert registry.path.stat().st_mode & 0o777 == 0o644

    registry.path.chmod(0o600)
    registry.initialize()
    registry.check_schema()
    assert create_app(registry.path)


@pytest.mark.skipif(os.environ.get("ISH_TEST_BROWSER") != "1", reason="opt-in Chromium regression")
def test_account_picker_in_chromium(url, accounts):
    from playwright.sync_api import expect, sync_playwright

    _, (first, second, foreign), tokens = accounts
    executable = os.environ.get("ISH_TEST_BROWSER_EXECUTABLE")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=executable)
        page = browser.new_page(viewport={"width": 390, "height": 844})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(url)

        credential = page.get_by_label("Account credential")
        sign_in = page.get_by_role("button", name="Sign in")
        status = page.get_by_role("status")
        expect(credential).to_be_focused()
        credential.fill("invalid")
        sign_in.click()
        expect(status).to_have_text("The account credential is invalid.")

        credential.fill(tokens["alice"])
        sign_in.click()
        picker = page.get_by_label("Select an account")
        options = picker.locator("option")
        expect(options).to_have_count(3)
        assert sorted(options.all_text_contents()[1:]) == sorted([
            f"Work · {first.id}", f"Work · {second.id}",
        ])
        for summary in (first, second):
            picker.select_option(summary.id)
            expect(page.locator("#account-id")).to_have_text(summary.id)
        foreign_response = page.request.get(f"{url}/v1/accounts/{foreign.id}")
        assert foreign_response.status == 404

        page.reload()
        expect(picker).to_be_visible()
        expect(options).to_have_count(3)
        picker.select_option(first.id)
        expect(page.locator("#account-id")).to_have_text(first.id)

        page.get_by_role("button", name="Sign out").click()
        expect(credential).to_be_focused()
        expect(status).to_have_text("Signed out.")
        expect(picker).to_be_hidden()
        assert page.request.get(f"{url}/v1/accounts").status == 401
        assert not errors
        browser.close()
