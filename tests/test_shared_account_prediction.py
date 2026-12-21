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
    from ish.account_indexing import MESSAGE_BYTES

    fetch = mailbox.fetch

    def missing_parts(uids, fields):
        parts = fetch(uids, fields)
        if mailbox.selected_folder == "INBOX" and fields == ["RFC822.SIZE"] and 54 in uids:
            parts[54][b"RFC822.SIZE"] = MESSAGE_BYTES + 1
        if mailbox.selected_folder == "INBOX" and fields != ["RFC822.SIZE"]:
            parts.pop(55, None)
        return parts

    monkeypatch.setattr(mailbox, "fetch", missing_parts)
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
            expect(page.get_by_text("Index could not read this message", exact=True)).to_be_visible()
            expect(page.get_by_text("Message exceeds the indexing limit", exact=True)).to_be_visible()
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


def test_preview_pages_unreadable_gaps_and_keeps_legacy_index_readable(tmp_path, monkeypatch):
    """Expose one skipped row per current UID with a distinct gap reason and no move."""
    from ish.account_indexing import MESSAGE_BYTES
    from test_account_indexing import IndexMailbox

    registry, account = register_index_account(tmp_path, monkeypatch)
    _, other = register_index_account(tmp_path, monkeypatch, owner="other", username="other@example.test")
    mailbox = IndexMailbox({"INBOX": {}})
    for number in range(45):
        mailbox.append("INBOX", FakeMailboxMessage(f"Message {number}", "sender@example.test", "", "Synthetic"))
    fetch = mailbox.fetch

    def missing_parts(uids, fields):
        parts = fetch(uids, fields)
        if fields == ["RFC822.SIZE"] and 1 in uids:
            parts[1][b"RFC822.SIZE"] = MESSAGE_BYTES + 1
        if fields != ["RFC822.SIZE"]:
            parts.pop(2, None)
        return parts

    monkeypatch.setattr(mailbox, "fetch", missing_parts)
    for _ in range(4):
        run_pass(registry, account, mailbox)
    other_box = IndexMailbox({"INBOX": {}})
    for _ in range(2):
        other_box.append("INBOX", FakeMailboxMessage("Other owner", "owner@example.test", "", "Separate"))
    run_pass(registry, other, other_box, owner="other")
    app = create_app(registry.path, preview_runner=preview_account)
    headers = {"Authorization": f"Bearer {registry.issue_token('owner')}"}
    other_headers = {"Authorization": f"Bearer {registry.issue_token('other')}"}
    path = f"/v1/accounts/{account}/sorting-preview"

    def preview(client, after=None):
        options = {"include_review": "true"}
        if after:
            options["after"] = after
        response = client.post(path, headers=headers, json={}, query_string=options)
        assert response.status_code == 200
        return response.json

    with app.test_client() as client:
        first = preview(client)
        second = preview(client, first["next_after"])
        assert [row["uid"] for row in first["decisions"] + second["decisions"]] == list(range(45, 0, -1))
        assert first["coverage"][0]["status"] == "partial"
        gap, oversized = second["decisions"][-2:]
        assert gap == dict(source_folder="INBOX", uidvalidity=1, uid=2, reason="index_message_unreadable",
                           destination=None, confidence=None)
        assert oversized["reason"] == "index_message_too_large"
        assert client.post(path, headers=other_headers, json={}).status_code == 404
        other_rows = client.post(f"/v1/accounts/{other}/sorting-preview", headers=other_headers, json={}).json["decisions"]
        assert {row["reason"] for row in other_rows} == {"model_missing"}

        from types import SimpleNamespace
        from ish import indexed_preview
        from ish.account_indexing import retry_unreadable
        from test_account_indexing import index_connection

        model = SimpleNamespace(scope=SimpleNamespace(generations={}), publication="synthetic", report={})
        score = Mock(return_value=[])
        with monkeypatch.context() as context:
            context.setattr(indexed_preview, "load_model", lambda *_: model)
            context.setattr(indexed_preview, "account_connection", index_connection(mailbox))
            context.setattr(indexed_preview, "score_sources", score)
            ready = preview(client, first["next_after"])
            assert ready["model_status"] == "ready"
            assert ready["decisions"][-2:] == [gap, oversized]
            assert {uid for _, _, uid, _ in score.call_args.args[4]} == {3, 4, 5}

        monkeypatch.setattr(mailbox, "fetch", fetch)
        retry_unreadable(registry, "owner", account)
        run_pass(registry, account, mailbox)
        fixed = preview(client, first["next_after"])
        assert [row["uid"] for row in fixed["decisions"]] == [5, 4, 3, 2, 1]
        assert fixed["decisions"][-2]["review"]["subject"] == "Message 1"
        assert fixed["coverage"][0]["status"] == "indexed"

        with registry._connect() as db:
            assert db.execute("SELECT COUNT(*) FROM index_unreadable").fetchone() == (0,)
            db.execute("DROP TABLE index_unreadable")
        # A read-only Preview also works before the next index pass initializes the new table.
        legacy = preview(client, first["next_after"])
        assert legacy["decisions"] == fixed["decisions"] and legacy["coverage"] == fixed["coverage"]
        with registry._connect(read_only=True) as db:
            assert db.execute("SELECT 1 FROM sqlite_schema WHERE name='index_unreadable'").fetchone() is None
