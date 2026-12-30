"""Exercise the real indexed Preview through the account API, CLI and picker."""

import json
import os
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

from registry_fixtures import approve, import_account, prepare_model, request_preview


def test_indexed_review_is_read_only_and_owner_scoped(indexed_review_fixture, caplog):
    """Review overlapping UIDs while keeping proposals free of stored message text."""
    fixture = indexed_review_fixture
    alice, bob = fixture.accounts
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
            assert response.json["counts"] == {"examined": 3, "proposed": 1, "skipped": 2}
            assert response.json["model_publication"] == default.json["model_publication"]
            rows = {row["uid"]: row for row in response.json["decisions"]}
            assert rows[1]["destination"] == ("INBOX/Work/A", "INBOX/Work/B")[index]
            assert rows[1]["uidvalidity"] == (31, 82)[index]
            assert rows[1]["review"]["sender"] == "private@example.test"
            assert rows[1]["review"]["subject"] == "Invoice"
            assert "private mail body" in rows[1]["review"]["excerpt"]
            assert rows[1]["review"]["received_at"] == f"2026-12-19T10:30:00+0{index + 1}:00"
            assert rows[2]["review"]["received_at"] is None
            assert rows[3]["review"]["received_at"] is None
            assert rows[2]["reason"] == "vector_unavailable" and not rows[2].get("proposal_id")
            assert rows[3]["reason"] == "message_read"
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
        assert mailbox.fetches == [
            ("INBOX", (3, 2, 1), ("FLAGS",)),
            ("INBOX", (3, 2, 1), ("FLAGS", "INTERNALDATE")),
        ]
        assert not mailbox.native_moves
    fixture.embeddings.assert_not_called()
    assert [mailbox.folders for mailbox in fixture.mailboxes] == snapshots
    assert {path: path.read_bytes() for path in fixture.root.rglob("*") if path.is_file()} == disk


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
    assert {field: value for field, value in displayed.items() if field not in ("review", "proposal_id")} == {
        field: value for field, value in plain.items() if field != "proposal_id"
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
        assert source["uid"] == 1 and source["confidence"] == 0.93 and source["review"]["received_at"]
        moved = approve(client, fixture, before, [source["proposal_id"]])
        assert moved.status_code == 200 and moved.json["items"][0]["status"] == "applied"
        destination_uid = moved.json["items"][0]["destination_uid"]

        after = review(client)
        for absent in (0, 1):
            stale = next(row for row in after["decisions"] if (row["source_folder"], row["uid"]) == ("INBOX", 1))
            assert stale["reason"] == "message_unavailable" and stale["confidence"] is None
            assert stale["review"]["received_at"] is None and "proposal_id" not in stale
            assert run_pass(fixture.registry, account, fixture.mailboxes[0], owner="alice")["status"] == "complete"
            previous, after = after, review(client)
            assert any(row["source_folder"] == source["destination"] and row["uid"] == destination_uid
                       for row in after["decisions"])
        assert all((row["source_folder"], row["uid"]) != ("INBOX", 1) for row in after["decisions"])
        assert after["counts"]["examined"] == previous["counts"]["examined"] - 1
        assert after["counts"]["skipped"] == previous["counts"]["skipped"] - 1
        with fixture.registry._connect(read_only=True) as db:
            assert db.execute(
                """SELECT o.absent FROM index_observations o JOIN index_scopes s ON s.id=o.scope
                   WHERE s.owner='alice' AND o.folder='INBOX' AND o.uid=1""",
            ).fetchone() == (2,)


def test_indexed_review_uses_flags_when_optional_date_is_invalid(indexed_review_fixture, monkeypatch):
    """Separate an omitted FLAGS field from a valid empty flag list."""
    from imapclient.response_parser import parse_fetch_response

    fixture = indexed_review_fixture

    def fetch(uids, fields):
        assert uids == [3, 2, 1] and fields == ["FLAGS", "INTERNALDATE"]
        assert fixture.clients["alice.example.test"].normalise_times is False
        return parse_fetch_response([
            b'1 (UID 1 FLAGS () INTERNALDATE "invalid")',
            b'2 (UID 2 INTERNALDATE "19-Dec-2026 10:30:00 +0100")',
            b'3 (UID 3 FLAGS (\\Seen) INTERNALDATE "19-Dec-2026 10:30:00 -0530")',
        ], normalise_times=False)

    monkeypatch.setattr(fixture.clients["alice.example.test"], "fetch", fetch)
    with fixture.app.test_client() as client:
        response = request_preview(client, fixture.accounts[0].id, fixture.tokens[0], include_review=True)
    assert response.status_code == 200
    rows = {row["uid"]: row for row in response.json["decisions"]}
    assert rows[1]["proposal_id"] and rows[1]["review"]["received_at"] is None
    assert rows[2]["reason"] == "message_unavailable" and rows[2]["review"]["received_at"] is None
    assert rows[3]["reason"] == "message_read"
    assert rows[3]["review"]["received_at"] == "2026-12-19T10:30:00-05:30"


def test_indexed_review_rejects_unparseable_metadata_reply(indexed_review_fixture):
    """Report a sanitized read failure when IMAPClient cannot parse the reply."""
    from imapclient.response_parser import parse_fetch_response

    fixture = indexed_review_fixture
    fetch = fixture.clients["alice.example.test"].fetch
    fetch.side_effect = lambda *args: parse_fetch_response(
        [b'1 (UID 1 FLAGS () INTERNALDATE 123)'], normalise_times=False,
    )
    with fixture.app.test_client() as client:
        response = request_preview(client, fixture.accounts[0].id, fixture.tokens[0], include_review=True)
    assert response.status_code == 502 and response.json["code"] == "mailbox_read_failed"
    fetch.assert_called_once_with([3, 2, 1], ["FLAGS", "INTERNALDATE"])
    with fixture.registry._connect(read_only=True) as db:
        assert db.execute("SELECT COUNT(*) FROM sorting_previews").fetchone() == (0,)
        assert db.execute("SELECT COUNT(*) FROM sorting_proposals").fetchone() == (0,)
    assert not fixture.mailboxes[0].native_moves


def test_indexed_preview_applies_each_environment_threshold(indexed_review_fixture, monkeypatch):
    """Use the same scored input to verify both indexed Preview overrides."""
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier

    fixture = indexed_review_fixture
    account, token = fixture.accounts[0].id, fixture.tokens[0]

    def predict_proba(model, vectors):
        """Keep the scores stable while the API resolves effective thresholds."""
        assert model.classes_.tolist() == ["INBOX/Work/A", "INBOX/Work/B"]
        return np.tile([0.9, 0.1], (len(vectors), 1))

    monkeypatch.setattr(RandomForestClassifier, "predict_proba", predict_proba)

    def invoice(client):
        """Return the same indexed Invoice in each request."""
        response = request_preview(client, account, token)
        assert response.status_code == 200 and response.json["model_status"] == "ready"
        return next(row for row in response.json["decisions"] if row["uid"] == 1)

    with fixture.app.test_client() as client:
        default = invoice(client)
        assert default["confidence"] == 0.9
        assert default["reason"] == "confident" and default["destination"] == "INBOX/Work/A"
        assert default["proposal_id"]
        for setting, reason in (
            ("ISH_CLASSIFICATION_PROBABILITY_THRESHOLD", "low_confidence"),
            ("ISH_CLASSIFICATION_RUNNER_UP_GAP_THRESHOLD", "ambiguous"),
        ):
            with monkeypatch.context() as override:
                override.setenv(setting, "1.0")
                skipped = invoice(client)
            assert skipped["confidence"] == default["confidence"]
            assert skipped["reason"] == reason and skipped["destination"] is None
            assert "proposal_id" not in skipped


def test_indexed_preview_rejects_uidvalidity_change_during_flag_read(indexed_review_fixture, monkeypatch):
    """Discard the whole Preview if the source generation changes during metadata access."""
    fixture = indexed_review_fixture
    mailbox = fixture.mailboxes[0]
    account, token = fixture.accounts[0].id, fixture.tokens[0]
    snapshot = deepcopy(mailbox.folders)
    fetch = mailbox.fetch

    def change_generation(uids, fields):
        """Return metadata from the original generation before changing UIDVALIDITY."""
        reply = fetch(uids, fields)
        if mailbox.selected_folder == "INBOX":
            mailbox.generations["INBOX"] += 1
        return reply

    def record_counts():
        """Count durable Preview and proposal rows before and after the failed request."""
        with fixture.registry._connect(read_only=True) as db:
            return (
                db.execute("SELECT COUNT(*) FROM sorting_previews").fetchone()[0],
                db.execute("SELECT COUNT(*) FROM sorting_proposals").fetchone()[0],
            )

    with fixture.app.test_client() as client:
        baseline = request_preview(client, account, token)
        assert baseline.status_code == 200
        assert baseline.json["counts"]["proposed"] == 1
        before = record_counts()
        mailbox.fetches.clear()
        monkeypatch.setattr(fixture.clients["alice.example.test"], "fetch", change_generation)
        rejected = request_preview(client, account, token, include_review=True)
    assert rejected.status_code == 502 and rejected.json["code"] == "uidvalidity_unavailable"
    assert record_counts() == before
    assert mailbox.fetches == [("INBOX", (3, 2, 1), ("FLAGS", "INTERNALDATE"))]
    assert mailbox.selections and all(readonly for _, readonly in mailbox.selections)
    assert mailbox.folders == snapshot and not mailbox.native_moves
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
                expect(proposed.locator("time")).to_have_attribute("datetime", "2026-12-19T10:30:00+02:00")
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
                expect(status).to_contain_text("3 examined · 0 proposed · 3 skipped.")
                expect(page.get_by_role("checkbox")).to_have_count(0)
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
    assert [mailbox.folders for mailbox in fixture.mailboxes] == snapshots
