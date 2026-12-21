"""Regressions for account Preview's shared index and publication."""

import json
from unittest.mock import Mock

from fake_imap import FakeMailboxMessage
from ish.account_api import create_app
from ish.sorting_preview import preview_account
from test_account_indexing import register_index_account, run_pass, synthetic_mailbox


def test_preview_pages_pending_index_without_imap_or_provider(tmp_path, monkeypatch):
    """List stored mail when its account has no published model."""
    registry, account = register_index_account(tmp_path, monkeypatch)
    mailbox = synthetic_mailbox()
    for number in range(55):
        mailbox.append("INBOX", FakeMailboxMessage(
            f"Example {number}", "sender@example.test", "", "Synthetic text",
        ))
    for _ in range(9):
        run_pass(registry, account, mailbox)
    unexpected = Mock(side_effect=AssertionError("Pending preview must use the index only"))
    monkeypatch.setattr("ish.account_mailbox.imapclient.IMAPClient", unexpected)
    monkeypatch.setattr("ish.sorting_preview.OpenAI", unexpected)

    token = registry.issue_token("owner")
    path = f"/v1/accounts/{account}/sorting-preview"
    with create_app(registry.path, preview_runner=preview_account).test_client() as client:
        headers = {"Authorization": f"Bearer {token}"}
        first = client.post(path, headers=headers, json={}, query_string={"include_review": "true"})
        assert first.status_code == 200 and first.json["model_status"] == "model_missing"
        cursor = first.json["next_after"]
        assert all(type(part) is int for part in json.loads(cursor))
        second = client.post(path, headers=headers, json={}, query_string={"after": cursor})
        assert second.status_code == 200 and second.json["next_after"] is None
        rows = first.json["decisions"] + second.json["decisions"]
        assert len(rows) == 64
        assert len({(row["source_folder"], row["uidvalidity"], row["uid"]) for row in rows}) == 64
        assert all(row["reason"] == "model_missing" and "proposal_id" not in row for row in rows)
        assert any(row["review"]["subject"] == "Example 54" for row in first.json["decisions"])
    unexpected.assert_not_called()


def test_cold_and_warm_index_provider_counts(tmp_path, monkeypatch):
    """Fill a missing vector from stored text, then reuse it after restart."""
    from ish.embedding_recovery import EmbeddingService, activate_new_messages, current_training_binding
    from ish.embedding_recovery import training_profile_selection
    from test_account_indexing import IndexMailbox
    from test_embedding_recovery import PROFILE

    registry, account = register_index_account(tmp_path, monkeypatch)
    mailbox = IndexMailbox({"INBOX": {1: FakeMailboxMessage("Example", "a@example.test", "", "Synthetic")}})
    activate_new_messages(registry, "owner", account, current_training_binding(registry, "owner", account), PROFILE)
    provider = Mock(side_effect=lambda profile, texts: [[0.125] * profile.dimension for _ in texts])
    options = dict(select_profile=training_profile_selection,
                   ensure_embedding=EmbeddingService(embed=provider, allow_provider=True, limit=1).ensure_embedding)

    cold = run_pass(registry, account, mailbox)
    assert cold["indexed"] == 1
    assert sum(command[0] == "UID FETCH" for command in mailbox.commands) == 1
    provider.assert_not_called()
    mailbox.commands.clear()
    assert run_pass(registry, account, mailbox, **options)["embeddings"]["created"] == 1
    provider.assert_called_once()
    assert "Synthetic" in provider.call_args.args[1][0]

    restarted = type(registry)(registry.path)
    options["ensure_embedding"] = EmbeddingService(embed=provider, allow_provider=True, limit=1).ensure_embedding
    for _ in range(2):
        assert run_pass(restarted, account, mailbox, **options)["embeddings"]["pending"] == 0
        assert preview_account(restarted, "owner", account)["model_status"] == "model_missing"
    assert not any(command[0] in ("UID SIZE", "UID FETCH") for command in mailbox.commands)
    provider.assert_called_once()


def test_indexed_picker_pages_pending_results(tmp_path, monkeypatch):
    """Render real indexed pages and preserve the account context in Chromium."""
    import os
    from threading import Thread

    import pytest
    from werkzeug.serving import make_server

    if os.environ.get("ISH_TEST_BROWSER") != "1":
        pytest.skip("opt-in Chromium regression")
    from playwright.sync_api import expect, sync_playwright

    registry, account = register_index_account(tmp_path, monkeypatch)
    mailbox = synthetic_mailbox()
    for number in range(55):
        mailbox.append("INBOX", FakeMailboxMessage(
            f"Page example {number}", "sender@example.test", "", "Synthetic text",
        ))
    for _ in range(9):
        run_pass(registry, account, mailbox)
    server = make_server("127.0.0.1", 0, create_app(registry.path, secure_cookie=False), threaded=True)
    thread = Thread(target=server.serve_forever)
    thread.start()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=os.environ.get("ISH_TEST_BROWSER_EXECUTABLE"))
            page = browser.new_page(viewport={"width": 390, "height": 844})
            page.goto(f"http://127.0.0.1:{server.server_port}")
            page.get_by_label("Account credential").fill(registry.issue_token("owner"))
            page.get_by_role("button", name="Sign in").click()
            page.locator("#account").select_option(account)
            page.get_by_role("button", name="Preview sorting").click()
            expect(page.locator("#preview-results > li")).to_have_count(40)
            expect(page.locator("#preview-status")).to_contain_text("Predictions unavailable")
            page.get_by_role("button", name="Next page").click()
            expect(page.locator("#preview-results > li")).to_have_count(24)
            expect(page.get_by_role("button", name="Next page")).to_be_disabled()
            page.get_by_role("button", name="Previous page").click()
            expect(page.locator("#preview-results > li")).to_have_count(40)
            for width in (390, 768, 1440):
                page.set_viewport_size({"width": width, "height": 844})
                expect(page.get_by_role("button", name="Next page")).to_be_visible()
                assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            browser.close()
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def test_indexed_review_isolates_overlapping_uids_and_rebind(tmp_path, monkeypatch):
    """Expose only the active owner, account and mailbox binding's stored text."""
    from ish.account_configuration import AccountConfigurationService
    from test_account_indexing import IndexMailbox

    registry, first = register_index_account(tmp_path, monkeypatch)
    _, second = register_index_account(tmp_path, monkeypatch, owner="other", username="other@example.test")
    for owner, account, subject in (("owner", first, "First fixture"), ("other", second, "Second fixture")):
        mailbox = IndexMailbox({"INBOX": {1: FakeMailboxMessage(subject, "a@example.test", "", "Synthetic")}})
        run_pass(registry, account, mailbox, owner=owner)

    token = registry.issue_token("owner")
    headers = {"Authorization": f"Bearer {token}"}
    path = f"/v1/accounts/{first}/sorting-preview?include_review=true"
    app = create_app(registry.path, preview_runner=preview_account)
    with app.test_client() as client:
        denied = client.post(f"/v1/accounts/{second}/sorting-preview", headers=headers, json={})
        assert denied.status_code == 404
        before = client.post(path, headers=headers, json={}).json
        row, = before["decisions"]
        assert row["uid"] == 1 and row["review"]["subject"] == "First fixture"

        service = AccountConfigurationService(registry)
        revision = service.resolve("owner", first).revision
        service.update("owner", first, revision, {"username": "rebound@example.test", "password": "synthetic"})
        after = client.post(path, headers=headers, json={}).json
        assert after["model_status"] == "model_missing" and not after["decisions"]
        assert not after["coverage"]
