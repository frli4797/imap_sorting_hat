"""Exercise registry scheduling and mailbox safety without external services."""

import json
import os
from copy import deepcopy
from threading import Thread

import pytest
from werkzeug.serving import make_server

from test_move_approval import approval_fixture
from test_registry_worker import import_account, import_fixture
from test_sorting_preview import preview_fixture


@pytest.fixture
def automatic_fixture(approval_fixture, import_fixture, monkeypatch):
    fixture, alice_path, _, _ = import_fixture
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


def tick(fixture, now, *, live=False):
    """Run due accounts with a controlled wall clock and inline offline workers."""
    from ish.automatic_sorting import due_accounts, run_account
    return {
        account: run_account(fixture.registry, owner, account, now=now, allow_live=live)
        for owner, account in due_accounts(fixture.registry, now)
    }


def test_disabled_and_independent_dry_run_schedules(automatic_fixture):
    fixture = automatic_fixture
    before = deepcopy([mailbox.folders for mailbox in fixture.mailboxes])
    assert tick(fixture, 1000) == {}
    fixture.imap_factory.assert_not_called()
    settings(fixture, 0, automatic_sorting=True, poll_interval_seconds=30)
    settings(fixture, 1, automatic_sorting=True, poll_interval_seconds=60)
    assert len(tick(fixture, 1000)) == 2
    assert tick(fixture, 1029) == {}
    assert set(tick(fixture, 1030)) == {fixture.accounts[0].id}
    settings(fixture, 0, automatic_sorting=False)
    assert set(tick(fixture, 1060)) == {fixture.accounts[1].id}
    assert [mailbox.folders for mailbox in fixture.mailboxes] == before
    assert all(readonly for mailbox in fixture.mailboxes for _, readonly in mailbox.selections)


def test_live_requires_all_guards_and_preserves_flags(automatic_fixture, monkeypatch):
    fixture = automatic_fixture
    left, right = fixture.mailboxes
    settings(fixture, 0, automatic_sorting=True, automatic_live_moves=True,
             poll_interval_seconds=30, dry_run=False)
    tick(fixture, 1000)
    monkeypatch.setenv("ISH_DRY_RUN", "0")
    tick(fixture, 1030, live=True)
    assert not left.native_moves and not right.native_moves
    monkeypatch.delenv("ISH_DRY_RUN")
    tick(fixture, 1060, live=True)
    assert left.native_moves == [("INBOX", 2, "INBOX/Work/B"), ("INBOX", 1, "INBOX/Work/A")]
    assert left.folders["INBOX/Work/A"][3].flags == {b"\\Flagged"}
    assert not right.native_moves and 1 in right.folders["INBOX"]


def enable_live(fixture, index=0):
    """Enable a mailbox with an explicit live opt-in and short test cadence."""
    settings(fixture, index, automatic_sorting=True, automatic_live_moves=True,
             poll_interval_seconds=30, dry_run=False)


def test_same_uid_and_generation_are_isolated_across_owners(automatic_fixture):
    fixture = automatic_fixture
    left, right = fixture.mailboxes
    right.generations.update(left.generations)
    enable_live(fixture, 0)
    enable_live(fixture, 1)
    results = tick(fixture, 1000, live=True)
    assert all(result["status"] == "complete" for result in results.values())
    assert left.native_moves[-1] == ("INBOX", 1, "INBOX/Work/A")
    assert right.native_moves[-1] == ("INBOX", 1, "INBOX/Work/B")
    assert len(list(fixture.registry.path.parent.glob(".*.automatic-state-*"))) == 2


def test_second_mailbox_for_same_owner_has_its_own_schedule_and_state(automatic_fixture, monkeypatch):
    from unittest.mock import Mock

    import yaml

    from test_sorting_preview import message
    from test_move_approval import ApprovalMailbox, PreviewMailbox

    fixture = automatic_fixture
    path = fixture.root / "other.yaml"
    path.write_text(yaml.safe_dump({
        "host": "other.example.test", "username": "alice", "password": "test-password",
        "openai_api_key": "test-key", "source_folders": ["INBOX"], "destination_folders": ["A", "B"],
    }))
    mailbox = ApprovalMailbox(PreviewMailbox({
        "INBOX": {1: message("Invoice")},
        "A": {1: message("Memo"), 2: message("Memo")},
        "B": {1: message("Invoice"), 2: message("Invoice")},
    }, fixture.mailboxes[0].generation))
    fixture.clients["other.example.test"] = Mock(wraps=mailbox)
    monkeypatch.setenv("ISH_ALLOWED_IMAP_HOSTS", "alice.example.test,bob.example.test,other.example.test")
    assert import_account(fixture.registry.path, path) == 0
    other = next(account for account in fixture.registry.list_accounts("alice") if account.id != fixture.accounts[0].id)
    fixture.accounts.append(other)
    fixture.tokens.append(fixture.tokens[0])
    enable_live(fixture)
    settings(fixture, 2, automatic_sorting=True, automatic_live_moves=True, dry_run=False,
             poll_interval_seconds=90)
    results = tick(fixture, 1000, live=True)
    assert set(results) == {fixture.accounts[0].id, other.id}
    assert fixture.mailboxes[0].native_moves[-1] == ("INBOX", 1, "INBOX/Work/A")
    assert mailbox.native_moves == [("INBOX", 1, "B")]
    assert set(tick(fixture, 1030, live=True)) == {fixture.accounts[0].id}


def test_revision_and_owner_scope_for_automation_controls(automatic_fixture):
    fixture = automatic_fixture
    url = f"/v1/accounts/{fixture.accounts[0].id}/imap"
    alice, bob = ({"Authorization": f"Bearer {token}"} for token in fixture.tokens)
    with fixture.app.test_client() as client:
        current = client.get(url, headers=alice).json
        assert current["automatic_sorting"] is current["automatic_live_moves"] is False
        assert client.patch(url, headers=bob, json={"automatic_sorting": True,
                                                    "revision": current["revision"]}).status_code == 404
        for changes in ({"poll_interval_seconds": True}, {"poll_interval_seconds": 29},
                        {"automatic_live_moves": True}, {"automatic_sorting": "true"}):
            assert client.patch(url, headers=alice, json={**changes,
                                                        "revision": current["revision"]}).status_code == 422
        settings(fixture, 0, automatic_sorting=True)
        assert client.patch(url, headers=alice, json={"automatic_sorting": False,
                                                      "revision": current["revision"]}).status_code == 409


def test_stale_settings_during_prediction_block_dispatch(automatic_fixture):
    fixture = automatic_fixture
    enable_live(fixture)
    original_embed = fixture.embeddings.side_effect

    def change_settings(**kwargs):
        settings(fixture, 0, automatic_sorting=False)
        return original_embed(**kwargs)

    fixture.embeddings.side_effect = change_settings
    assert tick(fixture, 1000, live=True)[fixture.accounts[0].id]["status"] == "configuration_changed"
    assert not fixture.mailboxes[0].native_moves
    assert tick(fixture, 1030, live=True) == {}


@pytest.mark.parametrize("stale,reason", [("hierarchy", "training_destinations_changed"),
                                         ("generation", "training_generation_changed")])
def test_training_snapshot_revalidated_before_moves(automatic_fixture, monkeypatch, stale, reason):
    from ish.automatic_state import AutomaticState

    fixture = automatic_fixture
    enable_live(fixture)
    mailbox = fixture.mailboxes[0]
    original_save = AutomaticState.save

    def change_mailbox(state):
        original_save(state)
        if stale == "hierarchy":
            mailbox.folders["INBOX/Work/C"] = {}
            mailbox.generations["INBOX/Work/C"] = 99
        else:
            mailbox.generations["INBOX/Work/A"] += 1

    monkeypatch.setattr(AutomaticState, "save", change_mailbox)
    snapshot = deepcopy(mailbox.folders)
    result = tick(fixture, 1000, live=True)[fixture.accounts[0].id]
    assert result["outcomes"][0] == {"status": "stale", "reason": reason}
    assert not mailbox.native_moves
    assert {folder: mailbox.folders[folder] for folder in snapshot} == snapshot


def test_cache_reuses_training_then_rebuilds_for_generation_and_profile(automatic_fixture, monkeypatch):
    from unittest.mock import Mock

    from ish import automatic_state

    fixture = automatic_fixture
    mailbox = fixture.mailboxes[0]
    fit = Mock(wraps=automatic_state.fit_classifier)
    monkeypatch.setattr(automatic_state, "fit_classifier", fit)
    settings(fixture, 0, automatic_sorting=True, poll_interval_seconds=30)
    tick(fixture, 1000)
    assert fit.call_count == 1
    fetches, embeddings = len(mailbox.fetches), fixture.embeddings.call_count
    tick(fixture, 1030)
    assert (len(mailbox.fetches), fixture.embeddings.call_count, fit.call_count) == (fetches, embeddings, 1)

    mailbox.generations["INBOX/Work/A"] += 1
    tick(fixture, 1060)
    assert len(mailbox.fetches) == fetches + 1 and fit.call_count == 2
    monkeypatch.setenv("OPENAI_BASE_URL", "https://embeddings.example.test/v1")
    tick(fixture, 1090)
    assert fixture.embeddings.call_count > embeddings and fit.call_count == 3

    path, = fixture.registry.path.parent.glob(".*.automatic-state-*")
    path.write_bytes(b"interrupted or incompatible snapshot")
    tick(fixture, 1120)
    assert fit.call_count == 4


def test_uncertain_move_is_never_resent_and_other_messages_continue(automatic_fixture):
    from ish.account_registry import AccountRegistry
    from test_move_approval import approve, preview, proposals
    from test_sorting_preview import message

    fixture = automatic_fixture
    enable_live(fixture)
    mailbox = fixture.mailboxes[0]
    client = fixture.clients["alice.example.test"]
    mailbox.folders["INBOX"] = {1: message("Invoice", [b"\\Seen"])}
    tick(fixture, 1000, live=True)
    mailbox.folders["INBOX"][1].flags.clear()
    mailbox.folders["INBOX"][2] = message("Memo")

    def lost_reply(uids, destination):
        assert uids == [2]
        mailbox.native_moves.append(("INBOX", 2, destination))
        raise OSError("reply unavailable")

    client.move.side_effect = lost_reply
    first = tick(fixture, 1030, live=True)[fixture.accounts[0].id]
    assert first["outcomes"][0]["status"] == "outcome_unknown"
    assert first["outcomes"][1]["status"] == "not_attempted"
    assert 2 in mailbox.folders["INBOX"]

    fixture.registry = AccountRegistry(fixture.registry.path)
    client.move.side_effect = None
    tick(fixture, 1060, live=True)
    assert mailbox.native_moves == [("INBOX", 2, "INBOX/Work/B"), ("INBOX", 1, "INBOX/Work/A")]
    with fixture.app.test_client() as http:
        proposal = preview(http, fixture)
        rejected = approve(http, fixture, proposal, [proposals(proposal)[2]])
        assert rejected.status_code == 409 and rejected.json["code"] == "already_dispatched"
        status = http.get(
            f"/v1/accounts/{fixture.accounts[0].id}/operations/{first['operation_id']}",
            headers={"Authorization": f"Bearer {fixture.tokens[0]}"},
        )
        assert status.json["items"][0]["status"] == "outcome_unknown"


def test_overlapping_passes_and_manual_approval_serialize(automatic_fixture):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from ish.automatic_sorting import run_account
    from test_move_approval import approve, preview, proposals

    fixture = automatic_fixture
    enable_live(fixture)
    entered, finish = Event(), Event()

    def hold_move(_):
        entered.set()
        assert finish.wait(5)

    fixture.mailboxes[0].after_move = hold_move
    account = fixture.accounts[0].id
    with fixture.app.test_client() as http, ThreadPoolExecutor(max_workers=1) as pool:
        proposal = preview(http, fixture)
        first = pool.submit(run_account, fixture.registry, "alice", account, now=1000, allow_live=True)
        try:
            assert entered.wait(5)
            assert run_account(fixture.registry, "alice", account, now=1030, allow_live=True) == {
                "status": "configuration_busy",
            }
            result = approve(http, fixture, proposal, [proposals(proposal)[1]])
            assert result.status_code == 409 and result.json["code"] == "operation_busy"
        finally:
            finish.set()
        assert first.result()["outcomes"] == [{"status": "applied", "reason": None}] * 2


@pytest.fixture
def automatic_url(automatic_fixture, monkeypatch):
    """Serve the carrier API on loopback with only fixture providers."""
    monkeypatch.delenv("ISH_ACCOUNT_HOSTS", raising=False)
    server = make_server("127.0.0.1", 0, automatic_fixture.app, threaded=True)
    thread = Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join()


def test_cli_saves_automation_through_account_api(automatic_fixture, automatic_url, monkeypatch, capsys):
    from ish.account_cli import main

    fixture = automatic_fixture
    account = fixture.accounts[0].id
    monkeypatch.setenv("ISH_ACCOUNT_API_URL", automatic_url)
    monkeypatch.setenv("ISH_ACCOUNT_TOKEN", fixture.tokens[0])
    capsys.readouterr()
    assert main(["imap", "configure", account, "--automatic-sorting"]) == 0
    assert json.loads(capsys.readouterr().out)["poll_interval_seconds"] == 30
    assert main(["imap", "configure", account, "--automatic-sorting", "--poll-interval-seconds", "75"]) == 0
    saved = json.loads(capsys.readouterr().out)
    assert saved["automatic_sorting"] and saved["poll_interval_seconds"] == 75
    assert saved["dry_run"] and not saved["automatic_live_moves"]
    assert main(["imap", "configure", account, "--no-automatic-sorting"]) == 0
    assert not json.loads(capsys.readouterr().out)["automatic_sorting"]
    fixture.imap_factory.assert_not_called()


@pytest.mark.skipif(os.environ.get("ISH_TEST_BROWSER") != "1", reason="opt-in Chromium regression")
def test_picker_saves_automatic_sorting_for_selected_imported_account(automatic_fixture, automatic_url):
    from playwright.sync_api import expect, sync_playwright

    fixture = automatic_fixture
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=os.environ.get("ISH_TEST_BROWSER_EXECUTABLE"))
        page = browser.new_page(viewport={"width": 390, "height": 844})
        page.goto(automatic_url)
        page.get_by_label("Account credential").fill(fixture.tokens[0])
        page.get_by_role("button", name="Sign in").click()
        page.get_by_label("Select an account").select_option(fixture.accounts[0].id)
        page.get_by_role("button", name="Edit IMAP settings").click()

        enabled = page.get_by_label("Enable scheduled passes")
        live = page.get_by_label("Allow automatic moves")
        interval = page.get_by_label("Poll interval in seconds")
        dry_run = page.get_by_label("Dry-run mode")
        save = page.get_by_role("button", name="Save IMAP settings")
        expect(enabled).not_to_be_checked()
        expect(interval).to_have_value("30")
        expect(live).to_be_disabled()
        enabled.check()
        interval.fill("95")
        dry_run.uncheck()
        live.check()
        save.click()
        expect(page.locator("#imap-status")).to_have_text("IMAP settings saved.")
        expect(live).to_be_checked()
        expect(interval).to_have_value("95")

        dry_run.check()
        expect(live).not_to_be_checked()
        expect(live).to_be_disabled()
        save.click()
        expect(page.locator("#imap-status")).to_have_text("IMAP settings saved.")
        assert tick(fixture, 1000, live=True)[fixture.accounts[0].id]["status"] == "dry_run"
        assert not fixture.mailboxes[0].native_moves
        browser.close()


def test_v5_upgrade_keeps_history_and_leaves_automation_off(automatic_fixture, monkeypatch):
    from unittest.mock import Mock

    from ish.account_api import create_app
    from test_move_approval import approve, preview, proposals

    fixture = automatic_fixture
    settings(fixture, 0, dry_run=False)
    account = fixture.accounts[0].id
    with fixture.app.test_client() as client:
        proposal = preview(client, fixture)
        applied = approve(client, fixture, proposal, [proposals(proposal)[1]])
        assert applied.json["items"][0]["status"] == "applied"

    with fixture.registry._connect() as db:
        db.execute("DROP TABLE automatic_previews")
        db.execute("DROP TABLE account_automation")
        db.execute("PRAGMA user_version = 5")
        before = db.execute("SELECT * FROM sorting_dispatches").fetchall()

    read_yaml = Mock(side_effect=AssertionError("imported account tried to open YAML"))
    monkeypatch.setattr("ish.account_configuration.read_legacy", read_yaml)
    fixture.app = create_app(fixture.registry.path, secure_cookie=False)
    assert tick(fixture, 1000, live=True) == {}
    with fixture.app.test_client() as client:
        headers = {"Authorization": f"Bearer {fixture.tokens[0]}"}
        current = client.get(f"/v1/accounts/{account}/imap", headers=headers).json
        assert current["automatic_sorting"] is current["automatic_live_moves"] is False
        assert client.get(f"/v1/accounts/{account}/operations/approval-key", headers=headers).json == applied.json
    with fixture.registry._connect() as db:
        assert db.execute("SELECT * FROM sorting_dispatches").fetchall() == before
    read_yaml.assert_not_called()


def test_identity_change_clears_live_permission_and_resets_schedule(automatic_fixture):
    fixture = automatic_fixture
    enable_live(fixture)
    tick(fixture, 1000)
    changed = settings(fixture, 0, host="bob.example.test", username="new-alice", password="new-test-password")
    assert changed["automatic_sorting"] and not changed["automatic_live_moves"]
    assert tick(fixture, 1001, live=True)[fixture.accounts[0].id]["status"] == "dry_run"
    assert not any(mailbox.native_moves for mailbox in fixture.mailboxes)
    assert len(list(fixture.registry.path.parent.glob(".*.automatic-state-*"))) == 2


def test_second_owner_cannot_dispatch_to_mailbox_held_by_another_writer(automatic_fixture):
    from ish.account_configuration import AccountConfigurationService
    from ish.account_mailbox import mailbox_binding

    fixture = automatic_fixture
    settings(fixture, 1, host="alice.example.test", username="alice", password="test-password")
    enable_live(fixture, 1)
    service = AccountConfigurationService(fixture.registry)
    binding = mailbox_binding({"host": "alice.example.test", "username": "alice"})
    with service.write_lock("alice", fixture.accounts[0].id), service.operation_lock("mailbox", binding):
        result = tick(fixture, 1000, live=True)[fixture.accounts[1].id]
        assert result["outcomes"][0] == {"status": "stale", "reason": "configuration_busy"}
    assert not fixture.mailboxes[0].native_moves
    assert tick(fixture, 1030, live=True)[fixture.accounts[1].id]["outcomes"][0]["status"] == "applied"


def test_invalid_threshold_and_uidvalidity_fail_before_dispatch(automatic_fixture, monkeypatch):
    fixture = automatic_fixture
    enable_live(fixture)
    monkeypatch.setenv("ISH_CLASSIFICATION_PROBABILITY_THRESHOLD", "bad-threshold")
    account = fixture.accounts[0].id
    assert tick(fixture, 1000, live=True)[account]["status"] == "configuration_invalid"
    monkeypatch.delenv("ISH_CLASSIFICATION_PROBABILITY_THRESHOLD")
    fixture.mailboxes[0].generations["INBOX"] = 0
    assert tick(fixture, 1030, live=True)[account]["status"] == "uidvalidity_unavailable"
    assert not fixture.mailboxes[0].native_moves


def test_conflicting_live_schedules_are_rejected_and_can_handoff(automatic_fixture):
    from ish.automatic_sorting import run_account
    from test_sorting_preview import message

    fixture = automatic_fixture
    mailbox = fixture.mailboxes[0]
    work = ["INBOX/Work/A", "INBOX/Work/B"]
    final = ["Final/C", "Final/D"]
    for folder, subject in zip(final, ("Invoice", "Memo")):
        mailbox.folders[folder] = {uid: message(subject, [b"\\Seen"]) for uid in (1, 2)}
        mailbox.generations[folder] = 31
    for folder in work:
        for msg in mailbox.folders[folder].values():
            msg.flags.add(b"\\Seen")

    next_uids = {folder: max(entries) + 1 for folder, entries in mailbox.folders.items()}

    def move(uids, destination):
        source = mailbox.selected_folder
        uid, = uids
        destination_uid = next_uids[destination]
        next_uids[destination] += 1
        mailbox.native_moves.append((source, uid, destination))
        mailbox.folders[destination][destination_uid] = mailbox.folders[source].pop(uid)
        mailbox.ack = f"{mailbox.generations[destination]} {uid} {destination_uid}".encode()
        return b"Completed"

    fixture.clients["alice.example.test"].move.side_effect = move
    settings(fixture, 0, source_folders=["INBOX", *final])
    bob = settings(fixture, 1, host="ALICE.example.test", username="alice", password="test-password",
                   source_folders=work, destination_folders=final, automatic_sorting=True, poll_interval_seconds=30)
    enable_live(fixture, 0)
    with fixture.app.test_client() as client:
        blocked = client.patch(
            f"/v1/accounts/{fixture.accounts[1].id}/imap",
            headers={"Authorization": f"Bearer {fixture.tokens[1]}"},
            json={"revision": bob["revision"], "automatic_live_moves": True, "dry_run": False},
        )
        assert blocked.status_code == 409
        assert blocked.json["code"] == "automatic_mailbox_conflict"
        assert fixture.accounts[0].id not in blocked.get_data(as_text=True)

    for now in (1000, 1030):
        for index, owner in enumerate(("alice", "bob")):
            run_account(fixture.registry, owner, fixture.accounts[index].id, now=now, allow_live=True)
    assert len(mailbox.native_moves) == 2

    settings(fixture, 0, automatic_sorting=False)
    enable_live(fixture, 1)
    tick(fixture, 1060, live=True)
    assert len(mailbox.native_moves) == 4
    assert {move[2] for move in mailbox.native_moves[-2:]} == set(final)


def test_api_dry_run_reports_manual_protection_when_daemon_can_move(automatic_fixture, monkeypatch):
    fixture = automatic_fixture
    monkeypatch.setenv("ISH_DRY_RUN", "1")
    saved = settings(fixture, 0, automatic_sorting=True, automatic_live_moves=True, dry_run=False)
    assert saved["effective_dry_run"] is True
    assert saved["manual_effective_dry_run"] is True
    assert saved["automatic_live_moves_possible"] is True
    assert tick(fixture, 1000, live=True)[fixture.accounts[0].id]["status"] == "dry_run"

    monkeypatch.delenv("ISH_DRY_RUN")
    settings(fixture, 0, poll_interval_seconds=30)
    tick(fixture, 1030, live=True)
    assert fixture.mailboxes[0].native_moves


@pytest.mark.skipif(os.environ.get("ISH_TEST_BROWSER") != "1", reason="opt-in Chromium regression")
def test_picker_distinguishes_manual_dry_run_from_automatic_moves(automatic_fixture, automatic_url, monkeypatch):
    from playwright.sync_api import expect, sync_playwright

    fixture = automatic_fixture
    monkeypatch.setenv("ISH_DRY_RUN", "1")
    enable_live(fixture)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=os.environ.get("ISH_TEST_BROWSER_EXECUTABLE"))
        page = browser.new_page()
        page.goto(automatic_url)
        page.get_by_label("Account credential").fill(fixture.tokens[0])
        page.get_by_role("button", name="Sign in").click()
        page.get_by_label("Select an account").select_option(fixture.accounts[0].id)
        page.get_by_role("button", name="Edit IMAP settings").click()
        expect(page.get_by_text("Manual approvals are blocked by dry-run.")).to_be_visible(timeout=2000)
        expect(page.get_by_text("Automatic moves are possible", exact=False)).to_be_visible(timeout=2000)
        expect(page.get_by_label("Allow automatic moves")).to_be_checked()
        page.get_by_label("Allow automatic moves").uncheck()
        page.get_by_role("button", name="Save IMAP settings").click()
        expect(page.locator("#imap-status")).to_have_text("IMAP settings saved.")
        expect(page.get_by_text("Automatic moves are possible", exact=False)).to_be_hidden()
        browser.close()


@pytest.mark.parametrize("first_queue_full", [False, True])
def test_automatic_scan_reaches_later_folders_after_restart(automatic_fixture, monkeypatch, first_queue_full):
    from ish.account_registry import AccountRegistry
    from test_sorting_preview import message

    fixture = automatic_fixture
    mailbox = fixture.mailboxes[0]
    sources = [f"Queue{index:02d}" for index in range(2 if first_queue_full else 13)]
    for name in sources:
        mailbox.folders[name] = {}
        mailbox.generations[name] = 31
    if first_queue_full:
        mailbox.folders[sources[0]] = {uid: message("Ambiguous") for uid in range(1, 41)}
    mailbox.folders[sources[-1]][1] = message("Invoice")
    monkeypatch.setenv("ISH_CLASSIFICATION_PROBABILITY_THRESHOLD", "0.65")
    settings(fixture, 0, source_folders=sources)
    enable_live(fixture)
    first = tick(fixture, 1000, live=True)[fixture.accounts[0].id]
    assert not mailbox.native_moves
    fixture.registry = AccountRegistry(fixture.registry.path)
    tick(fixture, 1030, live=True)
    assert mailbox.native_moves == [(sources[-1], 1, "INBOX/Work/A")]
    assert first["source_coverage_truncated"] is True


def test_source_uid_cursor_reaches_older_mail_and_resets_on_uidvalidity_change(automatic_fixture, monkeypatch):
    from ish.account_registry import AccountRegistry
    from test_sorting_preview import message

    fixture = automatic_fixture
    mailbox = fixture.mailboxes[0]
    mailbox.folders["INBOX"] = {1: message("Invoice"), **{
        uid: message("Ambiguous") for uid in range(1001, 1041)
    }}
    monkeypatch.setenv("ISH_CLASSIFICATION_PROBABILITY_THRESHOLD", "0.65")
    enable_live(fixture)
    tick(fixture, 1000, live=True)
    assert not mailbox.native_moves
    fixture.registry = AccountRegistry(fixture.registry.path)
    tick(fixture, 1030, live=True)
    assert mailbox.native_moves == [("INBOX", 1, "INBOX/Work/A")]

    # A new source generation must restart at the newest UID.
    tick(fixture, 1060, live=True)
    mailbox.generations["INBOX"] += 1
    mailbox.folders["INBOX"][1040] = message("Memo", [b"\\Flagged"])
    tick(fixture, 1090, live=True)
    assert mailbox.native_moves[-1] == ("INBOX", 1040, "INBOX/Work/B")


def test_concurrent_live_opt_ins_allow_exactly_one_registration(automatic_fixture):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    fixture = automatic_fixture
    settings(fixture, 0, automatic_sorting=True)
    settings(fixture, 1, automatic_sorting=True, host="alice.example.test.", username="alice",
             password="test-password")
    both_ready = Barrier(2, timeout=5)

    def opt_in(index):
        url = f"/v1/accounts/{fixture.accounts[index].id}/imap"
        headers = {"Authorization": f"Bearer {fixture.tokens[index]}"}
        with fixture.app.test_client() as client:
            revision = client.get(url, headers=headers).json["revision"]
            both_ready.wait()
            response = client.patch(url, headers=headers, json={
                "revision": revision, "dry_run": False, "automatic_live_moves": True,
            })
            return index, response.status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = dict(pool.map(opt_in, (0, 1)))
    assert sorted(results.values()) == [200, 409]
    winner = next(index for index, code in results.items() if code == 200)
    loser = 1 - winner
    fixture.registry.check_schema()
    assert settings(fixture, winner, dry_run=False)["automatic_live_moves_possible"] is True
    assert settings(fixture, loser, dry_run=False)["automatic_live_moves_possible"] is False
    settings(fixture, winner, host="bob.example.test", username="another-login", password="new-test-password")
    enable_live(fixture, loser)
    assert settings(fixture, loser, dry_run=False)["automatic_live_moves_possible"] is True


@pytest.mark.parametrize("conflict", [False, True])
def test_v6_upgrade_preserves_interval_and_revokes_ambiguous_live_claims(automatic_fixture, conflict):
    from ish.account_api import create_app

    fixture = automatic_fixture
    if conflict:
        settings(fixture, 1, host="alice.example.test", username="alice", password="test-password")
    settings(fixture, 0, automatic_sorting=True, poll_interval_seconds=300, dry_run=False)
    settings(fixture, 1, automatic_sorting=True, poll_interval_seconds=90, dry_run=False)
    with fixture.registry._connect() as db:
        db.execute("DROP INDEX account_automation_live_binding")
        db.execute("ALTER TABLE account_automation DROP COLUMN live_binding")
        db.execute("UPDATE account_automation SET live_moves = 1")
        db.execute("PRAGMA user_version = 6")
    fixture.app = create_app(fixture.registry.path, secure_cookie=False)
    fixture.registry.check_schema()
    for index, interval in enumerate((300, 90)):
        url = f"/v1/accounts/{fixture.accounts[index].id}/imap"
        with fixture.app.test_client() as client:
            result = client.get(url, headers={"Authorization": f"Bearer {fixture.tokens[index]}"}).json
        assert result["automatic_sorting"] is True
        assert result["poll_interval_seconds"] == interval
        assert result["automatic_live_moves"] is (not conflict)
        assert result["automatic_live_moves_possible"] is (not conflict)
    results = tick(fixture, 1000, live=True)
    assert {result["status"] for result in results.values()} == ({"dry_run"} if conflict else {"complete"})


def test_default_schedule_is_30_seconds_and_custom_interval_survives_edits(automatic_fixture):
    from ish.account_registry import AccountRegistry

    fixture = automatic_fixture
    alice, bob = (account.id for account in fixture.accounts)
    assert settings(fixture, 0, automatic_sorting=True)["poll_interval_seconds"] == 30
    assert settings(fixture, 1, automatic_sorting=True, poll_interval_seconds=300)["poll_interval_seconds"] == 300
    assert set(tick(fixture, 1000)) == {alice, bob}
    assert settings(fixture, 1, dry_run=True)["poll_interval_seconds"] == 300
    fixture.registry = AccountRegistry(fixture.registry.path)
    fixture.registry.check_schema()
    assert tick(fixture, 1029) == {}
    assert set(tick(fixture, 1030)) == {alice}
    assert set(tick(fixture, 1299)) == {alice}
    assert set(tick(fixture, 1300)) == {bob}


def test_scan_progress_is_private_to_automatic_dry_run_and_live_modes(automatic_fixture):
    from test_sorting_preview import message, request_preview

    fixture = automatic_fixture
    mailbox = fixture.mailboxes[0]
    sources = [f"Queue{index:02d}" for index in range(13)]
    for name in sources:
        mailbox.folders[name] = {}
        mailbox.generations[name] = 31
    mailbox.folders[sources[-1]][1] = message("Invoice")
    settings(fixture, 0, source_folders=sources)
    enable_live(fixture)
    account = fixture.accounts[0].id
    assert tick(fixture, 1000)[account]["proposed"] == 0
    assert tick(fixture, 1030)[account]["proposed"] == 1
    assert tick(fixture, 1060, live=True)[account]["proposed"] == 0
    with fixture.app.test_client() as client:
        for _ in range(2):
            preview = request_preview(client, account, fixture.tokens[0]).json
            assert preview["limit_reached"] and preview["counts"]["proposed"] == 0
            assert "source_coverage_truncated" not in preview
    assert not mailbox.native_moves
    assert tick(fixture, 1090, live=True)[account]["proposed"] == 1
    assert mailbox.native_moves == [(sources[-1], 1, "INBOX/Work/A")]


def test_new_arrival_moves_on_next_visit_during_sparse_uid_sweep(automatic_fixture):
    from ish.account_registry import AccountRegistry
    from test_sorting_preview import message

    fixture = automatic_fixture
    mailbox = fixture.mailboxes[0]
    mailbox.folders["INBOX"] = {1_000_000: message("Seen", [b"\\Seen"])}
    enable_live(fixture)
    account = fixture.accounts[0].id
    assert tick(fixture, 1000, live=True)[account]["source_coverage_truncated"]
    assert not mailbox.native_moves

    mailbox.folders["INBOX"][1_000_001] = message("Invoice", [b"\\Flagged"])
    fixture.registry = AccountRegistry(fixture.registry.path)
    result = tick(fixture, 1030, live=True)[account]
    assert result["source_coverage_truncated"] and result["examined"] == 1
    assert mailbox.native_moves == [("INBOX", 1_000_001, "INBOX/Work/A")]
    assert mailbox.folders["INBOX/Work/A"][3].flags == {b"\\Flagged"}
    tick(fixture, 1060, live=True)
    assert len(mailbox.native_moves) == 1


def test_busy_arrival_ranges_leave_capacity_for_older_mail_after_restart(automatic_fixture, monkeypatch):
    from ish.account_registry import AccountRegistry
    from test_sorting_preview import message

    fixture = automatic_fixture
    mailbox = fixture.mailboxes[0]
    mailbox.folders["INBOX"] = {
        2600: message("Seen", [b"\\Seen"]), 1500: message("Invoice"), 100: message("Memo"),
    }
    monkeypatch.setenv("ISH_CLASSIFICATION_PROBABILITY_THRESHOLD", "0.65")
    enable_live(fixture)
    account = fixture.accounts[0].id
    tick(fixture, 1000, live=True)
    assert not mailbox.native_moves

    for poll, last in enumerate((2640, 2680), start=1):
        mailbox.folders["INBOX"].update({
            uid: message("Ambiguous") for uid in range(last - 39, last)
        })
        mailbox.folders["INBOX"][last] = message("Invoice")
        fixture.registry = AccountRegistry(fixture.registry.path)
        search_count = len(mailbox.searches)
        result = tick(fixture, 1000 + poll * 30, live=True)[account]
        inbox_ranges = [
            tuple(map(int, criteria[1].split(":")))
            for folder, criteria in mailbox.searches[search_count:] if folder == "INBOX"
        ]
        assert len(inbox_ranges) == 2
        assert sum(last - first + 1 for first, last in inbox_ranges) <= 1000
        assert result["examined"] <= 40 and result["source_coverage_truncated"]
        assert ("INBOX", last, "INBOX/Work/A") in mailbox.native_moves

    # A new generation can reuse a low UID even when the previous scan had a high watermark.
    mailbox.generations["INBOX"] += 1
    mailbox.folders["INBOX"] = {100: message("Invoice")}
    tick(fixture, 1090, live=True)
    moves = mailbox.native_moves
    assert moves.count(("INBOX", 1500, "INBOX/Work/A")) == 1
    assert moves.count(("INBOX", 100, "INBOX/Work/B")) == 1
    assert moves.count(("INBOX", 100, "INBOX/Work/A")) == 1
    assert len(moves) == 5
