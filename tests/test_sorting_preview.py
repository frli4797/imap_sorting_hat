"""Exercise the real indexed Preview through the account API, CLI and picker."""

import json
import os
import re
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from uuid import uuid4

import pytest
from werkzeug.serving import make_server

from registry_fixtures import approve, import_account, index_sources, prepare_model, request_preview, settings


def test_indexed_review_is_read_only_and_owner_scoped(indexed_review_fixture, caplog, monkeypatch):
    """Review overlapping UIDs while keeping proposals free of stored message text."""
    fixture = indexed_review_fixture
    alice, bob = fixture.accounts
    with fixture.registry._connect() as db:
        db.executemany(
            """UPDATE index_observations SET first_seen=CASE uid WHEN 1 THEN ? ELSE 'unavailable' END
               WHERE scope IN (SELECT id FROM index_scopes WHERE owner=?)
                 AND folder='INBOX' AND uid IN (1, 2)""",
            ((0, "alice"), (3600, "bob")),
        )
    def unexpected_credentials(*args, **kwargs):
        raise AssertionError("Indexed Preview must not open credentials")

    monkeypatch.setattr("ish.account_configuration.CredentialProvider.open", unexpected_credentials)
    fixture.imap_factory.reset_mock()
    snapshots = [deepcopy(mailbox.folders) for mailbox in fixture.mailboxes]
    disk = {path: path.read_bytes() for path in fixture.root.rglob("*") if path.is_file()}
    with fixture.app.test_client() as client:
        assert request_preview(client, bob.id, fixture.tokens[0], include_review=True).status_code == 404
        fixture.runner.assert_not_called()
        for index, (account, token) in enumerate(zip((alice, bob), fixture.tokens)):
            default = request_preview(client, account.id, token)
            response = request_preview(client, account.id, token, include_review=True)
            assert response.status_code == default.status_code == 200
            assert response.headers["Cache-Control"] == "no-store"
            assert response.json["manual_effective_dry_run"] is False
            assert all(not folder["live_checked"] for folder in response.json["coverage"])
            assert response.json["counts"] == {"examined": 3, "proposed": 1, "skipped": 2}
            assert response.json["model_publication"] == default.json["model_publication"]
            rows = {row["uid"]: row for row in response.json["decisions"]}
            assert rows[1]["destination"] == ("INBOX/Work/A", "INBOX/Work/B")[index]
            assert rows[1]["uidvalidity"] == (31, 82)[index]
            assert rows[1]["review"]["sender"] == "private@example.test"
            assert rows[1]["review"]["subject"] == "Invoice"
            assert "private mail body" in rows[1]["review"]["excerpt"]
            assert rows[1]["review"]["received_at"] is None
            assert rows[1]["review"]["first_seen"] == f"1970-01-01T0{index}:00:00+00:00"
            assert rows[2]["review"]["first_seen"] is None
            assert rows[3]["review"]["first_seen"].endswith("+00:00")
            assert rows[2]["reason"] == "vector_unavailable" and not rows[2].get("proposal_id")
            assert rows[3]["reason"] == "vector_unavailable"
            for row, without_review in zip(response.json["decisions"], default.json["decisions"], strict=True):
                assert "review" not in without_review
                assert (row["uid"], row["destination"], row["confidence"], row["reason"]) == (
                    without_review["uid"], without_review["destination"],
                    without_review["confidence"], without_review["reason"],
                )
            history = client.get(
                f"/v1/accounts/{account.id}/previews/{response.json['preview_id']}",
                headers={"Authorization": f"Bearer {token}"},
            )
            assert history.status_code == 200
            assert history.json["proposals"][0]["proposal_id"] == rows[1]["proposal_id"]
            assert "review" not in history.json["proposals"][0]
            assert "private mail body" not in default.text + history.text + caplog.text
            assert "private@example.test" not in default.text + history.text + caplog.text
    for mailbox in fixture.mailboxes:
        assert all(readonly for _, readonly in mailbox.selections)
        assert not mailbox.fetches
        assert not mailbox.native_moves
    fixture.imap_factory.assert_not_called()
    fixture.embeddings.assert_not_called()
    assert [mailbox.folders for mailbox in fixture.mailboxes] == snapshots
    assert {path: path.read_bytes() for path in fixture.root.rglob("*") if path.is_file()} == disk


def test_source_discovery_survives_restart_and_operational_edits(indexed_review_fixture, monkeypatch):
    """Require successful source discovery for legacy stamps and source edits."""
    from ish.account_configuration import AccountConfigurationService
    from ish.account_registry import AccountRegistry
    from ish.index_library import destination_policy
    from test_account_indexing import run_pass

    fixture = indexed_review_fixture
    account, token = fixture.accounts[0].id, fixture.tokens[0]

    def review(client, *, proposed):
        response = request_preview(client, account, token, include_review=True)
        assert response.status_code == 200 and response.json["model_status"] == "ready"
        assert response.json["counts"]["proposed"] == proposed
        return response.json

    with fixture.app.test_client() as client:
        before = review(client, proposed=1)
        snapshot = AccountConfigurationService(fixture.registry).resolve("alice", account)
        with fixture.registry._connect() as db:
            db.execute(
                """UPDATE index_folders SET revision=? WHERE name='INBOX' AND
                   scope IN (SELECT id FROM index_scopes WHERE owner='alice' AND account=?)""",
                (destination_policy(snapshot.values), account),
            )
        legacy = review(client, proposed=0)
        assert {row["reason"] for row in legacy["decisions"]} == {"index_stale"}
        index_sources(fixture, 0)
        review(client, proposed=1)

        settings(fixture, 0, source_folders=[{"name": "INBOX", "include_subfolders": False}])
        mailbox = fixture.mailboxes[0]
        with monkeypatch.context() as failed:
            failed.setattr(mailbox, "list_folders", lambda: [])
            restarted = AccountRegistry(fixture.registry.path)
            assert run_pass(restarted, account, mailbox, owner="alice")["status"] == "discovery_failed"
        waiting = review(client, proposed=0)
        assert waiting["coverage"][0]["status"] == "stale"
        settings(fixture, 0, source_folders=[{"name": "INBOX", "include_subfolders": True}])
        reverted = review(client, proposed=0)
        assert reverted["coverage"][0]["status"] == "stale"
        index_sources(fixture, 0)
        settings(fixture, 0, dry_run=True, poll_interval_seconds=45)
        monkeypatch.setenv("ISH_CLASSIFICATION_PROBABILITY_THRESHOLD", "0.5")
        after = review(client, proposed=1)
        assert after["model_publication"] == waiting["model_publication"] == before["model_publication"]
        assert after["manual_effective_dry_run"]


def test_preview_rejects_configuration_change_between_model_and_vector_reads(indexed_review_fixture, monkeypatch):
    """A model loaded before a settings update cannot publish a stale suggestion."""
    from ish import indexed_preview

    fixture = indexed_review_fixture
    account, token = fixture.accounts[0].id, fixture.tokens[0]
    load_model = indexed_preview.load_model

    def change_settings(*args):
        model = load_model(*args)
        settings(fixture, 0, dry_run=True)
        return model

    monkeypatch.setattr(indexed_preview, "load_model", change_settings)
    fixture.imap_factory.reset_mock()
    with fixture.app.test_client() as client:
        response = request_preview(client, account, token)
    assert response.status_code == 409 and response.json["code"] == "configuration_changed"
    with fixture.registry._connect(read_only=True) as db:
        assert db.execute("SELECT COUNT(*) FROM sorting_previews").fetchone() == (0,)
    fixture.imap_factory.assert_not_called()


def test_indexed_review_truncates_display_text_without_changing_decisions(imported_moves):
    """Apply the documented display limits to full stored text for a scored message."""
    fixture = imported_moves
    mailbox = fixture.mailboxes[0]
    message = mailbox.folders["INBOX"][1]
    message.from_addr = "S" * 260 + " <sender@example.test>"
    message.subject = "Invoice " + "T" * 260
    message.body = "B" * 500
    prepare_model(fixture, 0, source_only=True)

    account, token = fixture.accounts[0].id, fixture.tokens[0]
    with fixture.app.test_client() as client:
        default = request_preview(client, account, token)
        reviewed = request_preview(client, account, token, include_review=True)
    assert default.status_code == reviewed.status_code == 200
    assert default.json["model_publication"] == reviewed.json["model_publication"]
    plain = next(row for row in default.json["decisions"] if row["uid"] == 1)
    displayed = next(row for row in reviewed.json["decisions"] if row["uid"] == 1)
    assert plain["destination"] == "INBOX/Work/A" and plain["reason"] == "confident"
    assert "review" not in plain
    opaque = {"proposal_id", "row_ref"}
    assert {field: value for field, value in displayed.items() if field not in opaque | {"review"}} == {
        field: value for field, value in plain.items() if field not in opaque
    }
    text = displayed["review"]
    assert text["sender"] == message.from_addr[:239] + "…"
    assert text["subject"] == message.subject[:239] + "…"
    assert text["excerpt"] == f"Subject: {message.subject}. {message.body}"[:319] + "…"


def test_indexed_review_hides_only_the_confirmed_absent_copy(indexed_review_fixture, monkeypatch):
    """Keep inconclusive skips and the current destination copy after a native move."""
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from test_account_indexing import run_pass

    fixture = indexed_review_fixture
    account, token = fixture.accounts[0].id, fixture.tokens[0]
    monkeypatch.setattr(RandomForestClassifier, "predict_proba",
                        lambda model, vectors: np.tile([0.93, 0.07], (len(vectors), 1)))

    def review(client):
        response = request_preview(client, account, token, include_review=True)
        assert response.status_code == 200
        return response.json

    with fixture.app.test_client() as client:
        before = review(client)
        source = before["decisions"][-1]
        assert source["uid"] == 1 and source["confidence"] == 0.93
        assert source["review"]["received_at"] is None
        source_first_seen = source["review"]["first_seen"]
        assert source_first_seen.endswith("+00:00")
        moved = approve(client, fixture, before, [source["proposal_id"]])
        assert moved.status_code == 200 and moved.json["items"][0]["status"] == "applied"
        destination_uid = moved.json["items"][0]["destination_uid"]

        after = review(client)
        old_copy = next(row for row in after["decisions"] if (row["source_folder"], row["uid"]) == ("INBOX", 1))
        assert old_copy["proposal_id"] and old_copy["review"]["first_seen"] == source_first_seen
        duplicate = approve(client, fixture, after, [old_copy["proposal_id"]], "duplicate")
        assert duplicate.status_code == 409 and duplicate.json["code"] == "already_dispatched"

        destination_times = []
        for pass_number in (1, 2):
            assert run_pass(fixture.registry, account, fixture.mailboxes[0], owner="alice")["status"] == "complete"
            previous, after = after, review(client)
            destination = next(row for row in after["decisions"]
                               if (row["source_folder"], row["uid"]) == (source["destination"], destination_uid))
            assert destination["reason"] == "outside_sources" and "proposal_id" not in destination
            destination_times.append(destination["review"]["first_seen"])
            if pass_number == 1:
                uncertain = next(row for row in after["decisions"]
                                 if (row["source_folder"], row["uid"]) == ("INBOX", 1))
                assert uncertain["reason"] == "index_presence_uncertain" and uncertain["confidence"] is None
                assert uncertain["review"]["first_seen"] == source_first_seen and "proposal_id" not in uncertain
        assert destination_times[0] == destination_times[1] and destination_times[0] > source_first_seen
        assert all((row["source_folder"], row["uid"]) != ("INBOX", 1) for row in after["decisions"])
        assert after["counts"]["examined"] == previous["counts"]["examined"] - 1
        assert after["counts"]["skipped"] == previous["counts"]["skipped"] - 1
        with fixture.registry._connect(read_only=True) as db:
            assert db.execute(
                """SELECT o.absent FROM index_observations o JOIN index_scopes s ON s.id=o.scope
                   WHERE s.owner='alice' AND o.folder='INBOX' AND o.uid=1""",
            ).fetchone() == (2,)


def test_indexed_preview_applies_each_environment_threshold(indexed_review_fixture, monkeypatch):
    """Use the same scored input to verify both indexed Preview overrides."""
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier

    fixture = indexed_review_fixture
    account, token = fixture.accounts[0].id, fixture.tokens[0]
    scores = [0.9, 0.1]

    def predict_proba(model, vectors):
        """Keep the scores stable while the API resolves effective thresholds."""
        assert model.classes_.tolist() == ["INBOX/Work/A", "INBOX/Work/B"]
        return np.tile(scores, (len(vectors), 1))

    monkeypatch.setattr(RandomForestClassifier, "predict_proba", predict_proba)

    def invoice(client):
        """Return the same indexed Invoice in each request."""
        response = request_preview(client, account, token)
        assert response.status_code == 200 and response.json["model_status"] == "ready"
        rows = {row["uid"]: row for row in response.json["decisions"]}
        assert rows[2]["confidence"] is None and "advisory_suggestions" not in rows[2]
        return rows[1]

    with fixture.app.test_client() as client:
        default = invoice(client)
        assert default["confidence"] == 0.9
        assert default["reason"] == "confident" and default["destination"] == "INBOX/Work/A"
        assert default["proposal_id"] and "advisory_suggestions" not in default
        for setting, reason in (
            ("ISH_CLASSIFICATION_PROBABILITY_THRESHOLD", "low_confidence"),
            ("ISH_CLASSIFICATION_RUNNER_UP_GAP_THRESHOLD", "ambiguous"),
        ):
            with monkeypatch.context() as override:
                override.setenv(setting, "1.0")
                skipped = invoice(client)
            assert skipped["confidence"] == default["confidence"]
            assert skipped["reason"] == reason and skipped["destination"] is None
            assert "proposal_id" not in skipped and skipped["row_ref"]
            assert skipped["advisory_suggestions"] == [
                {"folder": "INBOX/Work/A", "confidence": 0.9},
                {"folder": "INBOX/Work/B", "confidence": 0.1},
            ]

        scores[:] = [0.5, 0.5]
        monkeypatch.setenv("ISH_CLASSIFICATION_PROBABILITY_THRESHOLD", "0.4")
        tied = invoice(client)
        assert tied["reason"] == "ambiguous"
        assert tied["advisory_suggestions"] == [
            {"folder": "INBOX/Work/B", "confidence": 0.5},
            {"folder": "INBOX/Work/A", "confidence": 0.5},
        ]

        from ish import indexed_preview

        page = indexed_preview._page
        stale = set()

        def generations_changed(*args):
            """Model destination discovery and the Preview page can see different generations."""
            rows, folders = page(*args)
            return rows, [(folder, generation + 1, *rest) if folder in stale else (folder, generation, *rest)
                          for folder, generation, *rest in folders]

        monkeypatch.setattr(indexed_preview, "_page", generations_changed)
        stale.add("INBOX/Work/B")
        assert invoice(client)["advisory_suggestions"] == [{"folder": "INBOX/Work/A", "confidence": 0.5}]
        stale.add("INBOX/Work/A")
        assert "advisory_suggestions" not in invoice(client)


def test_preview_uses_indexed_generation_and_approval_rechecks_live_generation(indexed_review_fixture):
    """Show an indexed suggestion even when the mailbox generation changed after discovery."""
    fixture = indexed_review_fixture
    mailbox = fixture.mailboxes[0]
    account, token = fixture.accounts[0].id, fixture.tokens[0]
    original_generation = mailbox.generations["INBOX"]
    mailbox.generations["INBOX"] += 1
    fixture.imap_factory.reset_mock()
    with fixture.app.test_client() as client:
        response = request_preview(client, account, token, include_review=True)
        assert response.status_code == 200
        proposal, = [row for row in response.json["decisions"] if row.get("proposal_id")]
        assert proposal["uidvalidity"] == original_generation
        fixture.imap_factory.assert_not_called()
        result = approve(client, fixture, response.json, [proposal["proposal_id"]]).json
        assert [(row["status"], row["reason"]) for row in result["items"]] == [
            ("stale", "source_generation_changed"),
        ]
    assert not mailbox.native_moves
    fixture.embeddings.assert_not_called()


def test_preview_denials_do_not_open_account_resources(registry_fixture):
    fixture = registry_fixture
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


def test_indexed_worker_skips_simulation_imports(indexed_review_fixture, monkeypatch):
    """Use a fresh worker and published model with the mailbox and credentials blocked."""
    from ish.preview_runner import DEADLINE_SECONDS

    fixture = indexed_review_fixture
    source = str(Path(__file__).resolve().parents[1] / "src")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, (source, os.environ.get("PYTHONPATH")))))
    program = """
import runpy
import sys
from unittest.mock import patch

with patch("ish.account_configuration.CredentialProvider.open", side_effect=AssertionError):
    with patch("ish.account_mailbox.imapclient.IMAPClient", side_effect=AssertionError):
        runpy.run_module("ish.sorting_preview", run_name="__main__")

for dependency in ("openai", "ish.model_training"):
    assert dependency not in sys.modules, dependency
"""
    process = subprocess.run(
        [sys.executable, "-c", program],
        input=json.dumps([str(fixture.registry.path), "alice", fixture.accounts[0].id, True]),
        capture_output=True, text=True, timeout=DEADLINE_SECONDS,
    )
    assert process.returncode == 0, process.stderr
    result = json.loads(process.stdout)["result"]
    assert result["model_status"] == "ready"
    assert result["counts"] == {"examined": 3, "proposed": 1, "skipped": 2}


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
def preview_url(indexed_review_fixture, monkeypatch):
    """Serve the real account API with offline mail and embedding providers."""
    monkeypatch.delenv("ISH_ACCOUNT_HOSTS", raising=False)
    server = make_server("127.0.0.1", 0, indexed_review_fixture.app, threaded=True)
    thread = Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def test_cli_preview_over_http(indexed_review_fixture, preview_url):
    fixture = indexed_review_fixture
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
    assert data["counts"] == {"examined": 3, "proposed": 1, "skipped": 2}
    assert fixture.mailboxes[0].folders == snapshot
    fixture.embeddings.assert_not_called()


@pytest.mark.skipif(os.environ.get("ISH_TEST_BROWSER") != "1", reason="opt-in Chromium regression")
def test_picker_previews_selected_account_and_discards_late_response(indexed_review_fixture, preview_url):
    from playwright.sync_api import expect, sync_playwright

    fixture = indexed_review_fixture
    first = fixture.accounts[0]
    fixture.mailboxes[0].folders["INBOX"][1].from_addr = "first-account@example.test"
    fixture.mailboxes[1].folders["INBOX"][1].from_addr = "second-account@example.test"
    # Give Alice a second account with a separate path and a distinguishable mailbox.
    second_config = fixture.root / "settings-second.yaml"
    second_config.write_bytes((fixture.root / "bob" / "settings.yaml").read_bytes())
    second = fixture.registry.bootstrap("alice", "Work", second_config)
    assert import_account(fixture.registry.path, second_config) == 0
    fixture.accounts.append(second)
    fixture.tokens.append(fixture.tokens[0])
    fixture.mailboxes[0].generations["INBOX"] += 1
    prepare_model(fixture, 0, include_ambiguous=False, source_only=True)
    prepare_model(fixture, 2, include_ambiguous=False, source_only=True)
    waiting = Event()
    release = Event()
    completed = Event()
    from ish.sorting_preview import preview_account

    def slow_preview(registry, owner, account, **kwargs):
        if account == first.id:
            waiting.set()
            if not release.wait(timeout=15):
                raise TimeoutError("test did not release first preview")
            try:
                return preview_account(registry, owner, account, **kwargs)
            finally:
                completed.set()
        return preview_account(registry, owner, account, **kwargs)

    fixture.runner.side_effect = slow_preview
    fixture.imap_factory.reset_mock()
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
            expect(page.get_by_text("Preview shows indexed suggestions", exact=False)).to_be_visible()
            preview.click()
            assert waiting.wait(timeout=5)
            expect(status).to_have_text("Running read-only preview…")

            picker.select_option(second.id)
            expect(page.locator("#account-id")).to_have_text(second.id)
            preview.click()
            expect(status).to_contain_text("3 examined · 1 proposed · 2 skipped.")
            expect(page.get_by_text("INBOX/Work/B", exact=True)).to_be_visible()
            expect(page.get_by_text("Skip", exact=True)).to_have_count(2)
            expect(page.get_by_text("Invoice", exact=True)).to_be_visible()
            expect(page.get_by_text("UIDVALIDITY 82", exact=False).first).to_be_hidden()
            skipped = page.locator(".inbox-row.skipped").first
            proposed = page.locator('.inbox-row[data-result="proposed"]')
            skipped.get_by_role("button", name="Details", exact=False).click()
            for width in (390, 768, 1440):
                page.set_viewport_size({"width": width, "height": 844})
                expect(skipped.locator(".row-score")).to_have_text("Not scored")
                expect(skipped.locator(".row-details")).to_contain_text("Confidence: Not scored")
                expect(proposed.locator("time")).to_have_attribute("datetime", re.compile(r"T.*\+00:00$"))
                expect(proposed.locator("time")).to_have_attribute("aria-label", re.compile("^First seen "))
                expect(skipped.locator(".row-details")).to_contain_text("First seen")
                if width <= 1020:
                    expect(proposed.locator(".row-time-label")).to_have_text("First seen")
                    expect(proposed.locator(".row-time-label")).to_be_visible()
                else:
                    expect(page.locator(".inbox-head").get_by_text("First seen")).to_be_visible()
                expect(proposed.locator(".row-score meter")).to_be_visible()
                assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            assert page.evaluate("""async () => {
                const { messageRow } = await import("/assets/message-review.js");
                return [0, 0.21].map(confidence => {
                    const row = messageRow({confidence, reason: "low_confidence"}, 1, () => {});
                    return [row.querySelector(".row-score strong").textContent, row.querySelector("meter").value];
                });
            }""") == [["0%", 0], ["21%", 0.21]]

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

            inbox = fixture.mailboxes[1].folders["INBOX"]
            try:
                for uid in (1, 2):
                    inbox[uid].flags.add(b"\\Seen")
                preview.click()
                expect(status).to_contain_text("3 examined · 1 proposed · 2 skipped.")
                expect(page.locator("#preview-results").get_by_role("checkbox")).to_have_count(3)
            finally:
                for uid in (1, 2):
                    inbox[uid].flags.discard(b"\\Seen")
            preview.click()
            expect(page.locator(".row-sender").filter(has_text="second-account@example.test")).to_be_visible()
            page.get_by_role("button", name="Sign out").click()
            expect(page.locator("#preview-results")).to_be_empty()
            expect(page.locator("#confirm-list")).to_be_empty()
            browser.close()
    finally:
        release.set()
    fixture.imap_factory.assert_not_called()
    assert [mailbox.folders for mailbox in fixture.mailboxes] == snapshots
