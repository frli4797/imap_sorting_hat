"""Keep every indexed Preview page within the move approval limit."""

import json
import os
from threading import Thread

import pytest
from werkzeug.serving import make_server

from ish.account_api import create_app
from ish.sorting_preview import preview_account
from test_automatic_sorting import automatic_fixture, prepare_model, settings
from test_move_approval import approval_fixture, approve, preview, proposals
from test_registry_worker import import_fixture
from test_sorting_preview import message, preview_fixture


def indexed_approval(automatic_fixture, count):
    """Prepare a real publication and an in-memory mailbox with eligible messages."""
    fixture = automatic_fixture
    mailbox = fixture.mailboxes[0]
    mailbox.folders["INBOX"] = {uid: message("Invoice") for uid in range(1, count + 1)}
    settings(fixture, 0, dry_run=False)
    prepare_model(fixture, 0)
    fixture.app = create_app(
        fixture.registry.path, secure_cookie=False, preview_runner=preview_account, apply_runner=fixture.apply,
    )
    return fixture


@pytest.mark.parametrize("eligible", [40, 50])
def test_indexed_approval_limit_and_paging(automatic_fixture, eligible):
    fixture = indexed_approval(automatic_fixture, eligible)
    account = fixture.accounts[0].id
    with fixture.app.test_client() as client:
        first = preview(client, fixture)
        first_ids = proposals(first)
        assert set(first_ids) == set(range(eligible - 39, eligible + 1))
        assert first["next_after"] is not None
        next_page = client.post(
            f"/v1/accounts/{account}/sorting-preview",
            headers={"Authorization": f"Bearer {fixture.tokens[0]}"},
            query_string={"after": first["next_after"]}, json={},
        )
        assert next_page.status_code == 200 and next_page.json["next_after"] is None
        rest = proposals(next_page.json)
        assert set(rest) == set(range(1, eligible - 39))
        assert len(set(first_ids.values()) | set(rest.values())) == eligible
        if eligible > 40:
            oversized = approve(client, fixture, first, [*first_ids.values(), next(iter(rest.values()))])
            assert oversized.status_code == 400 and oversized.json["code"] == "invalid_approval"
            fixture.apply.assert_not_called()
            assert not fixture.mailboxes[0].native_moves

        applied = approve(client, fixture, first, list(first_ids.values()))
        assert applied.status_code == 200
        assert [item["proposal_id"] for item in applied.json["items"]] == list(first_ids.values())
        assert all(item["status"] == "applied" for item in applied.json["items"])
        assert len(fixture.mailboxes[0].native_moves) == 40


@pytest.mark.skipif(os.environ.get("ISH_TEST_BROWSER") != "1", reason="opt-in Chromium regression")
@pytest.mark.parametrize("eligible", [40, 50])
def test_picker_confirms_one_indexed_page(automatic_fixture, eligible, monkeypatch, capsys):
    """Exercise pagination and every confirmation step against the real indexed API."""
    from playwright.sync_api import expect, sync_playwright

    from ish.account_cli import main

    fixture = indexed_approval(automatic_fixture, eligible)
    account = fixture.accounts[0].id
    other_settings = fixture.root / "other-selection.yaml"
    other_settings.write_text("host: alice.example.test\nusername: other-selection\n")
    other = fixture.registry.bootstrap("alice", "Other selection", other_settings)
    server = make_server("127.0.0.1", 0, fixture.app, threaded=True)
    thread = Thread(target=server.serve_forever)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        capsys.readouterr()
        monkeypatch.setenv("ISH_ACCOUNT_API_URL", url)
        monkeypatch.setenv("ISH_ACCOUNT_TOKEN", fixture.tokens[0])
        assert main(["preview", account]) == 0
        cli_first = json.loads(capsys.readouterr().out)
        assert main(["preview", account, "--after", cli_first["next_after"]]) == 0
        cli_rest = json.loads(capsys.readouterr().out)

        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=os.environ.get("ISH_TEST_BROWSER_EXECUTABLE"))
            page = browser.new_page(viewport={"width": 390, "height": 844})
            applies = []
            page.on("request", lambda request: applies.append(request) if request.url.endswith("/apply") else None)
            page.goto(url)
            page.get_by_label("Account credential").fill(fixture.tokens[0])
            page.get_by_role("button", name="Sign in").click()
            picker = page.get_by_label("Select an account")
            picker.select_option(account)

            def open_page(button, cli_result):
                """Wait for a Preview response and compare its proposals with the CLI page."""
                with page.expect_response(lambda response: "/sorting-preview" in response.url) as received:
                    page.get_by_role("button", name=button, exact=True).click()
                response = received.value
                assert response.ok
                decisions = proposals(response.json())
                assert decisions.keys() == proposals(cli_result).keys()
                expect(page.locator("#preview-results input[type=checkbox]")).to_have_count(len(decisions))
                return decisions

            first = open_page("Preview sorting", cli_first)
            assert len(first) == 40
            boxes = page.locator("#preview-results input[type=checkbox]")
            for index in range(40):
                boxes.nth(index).check()
            review = page.get_by_role("button", name="Review selected moves")
            count = page.locator("#selected-count")
            dialog = page.get_by_role("dialog")
            review.click()
            expect(dialog).to_contain_text("Move 40 selected message(s)")
            expect(page.locator("#confirm-list > li")).to_have_count(40)
            dialog.get_by_role("button", name="Cancel", exact=True).click()
            expect(dialog).to_be_hidden()
            expect(count).to_have_text("40 selected")
            assert not applies and not fixture.mailboxes[0].native_moves

            rest = open_page("Next page", cli_rest)
            assert first.keys().isdisjoint(rest.keys())
            assert first.keys() | rest.keys() == set(range(1, eligible + 1))
            assert len(set(first.values()) | set(rest.values())) == eligible
            expect(count).to_have_text("0 selected")
            expect(review).to_be_disabled()
            open_page("Previous page", cli_first)
            expect(count).to_have_text("0 selected")
            boxes.first.check()
            picker.select_option(other.id)
            expect(page.locator("#account-id")).to_have_text(other.id)
            expect(boxes).to_have_count(0)
            picker.select_option(account)
            expect(page.locator("#account-id")).to_have_text(account)
            current = open_page("Preview sorting", cli_first)
            expect(count).to_have_text("0 selected")
            expect(review).to_be_disabled()

            for index in range(40):
                boxes.nth(index).check()
            review.click()
            with page.expect_response(lambda response: response.url.endswith("/apply")) as submitted:
                dialog.get_by_role("button", name="Confirm and move").click()
            response = submitted.value
            assert response.ok and len(applies) == 1
            payload = response.request.post_data_json
            assert payload["confirm"] is True and payload["proposal_ids"] == list(current.values())
            assert [item["proposal_id"] for item in response.json()["items"]] == payload["proposal_ids"]
            assert all(item["status"] == "applied" for item in response.json()["items"])
            assert len(fixture.mailboxes[0].native_moves) == 40
            browser.close()
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()
