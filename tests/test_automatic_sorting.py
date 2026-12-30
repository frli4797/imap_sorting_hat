"""Exercise registry scheduling and mailbox safety without external services."""

import json
import os
from copy import deepcopy
from threading import Thread

import pytest
from werkzeug.serving import make_server

from registry_fixtures import (
    ApprovalMailbox, PreviewMailbox, approve, historical_attempt, historical_preview, import_account, index_sources, message,
    prepare_model, preview, proposals, request_preview, settings,
)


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



def test_scheduled_dry_run_uses_only_indexed_inputs(automatic_fixture, monkeypatch):
    """Distinguish a missing cache observation from a missing vector."""

    fixture = automatic_fixture
    account = fixture.accounts[0].id
    settings(fixture, 0, automatic_sorting=True, dry_run=True)
    prepare_model(fixture, 0)
    mailbox = fixture.mailboxes[0]
    mailbox.folders["INBOX"][3] = message("No vector", [b"\\Flagged"])
    index_sources(fixture, 0)
    mailbox.folders["INBOX"][4] = message("Invoice")
    snapshot = deepcopy(mailbox.folders)

    def unexpected(*args, **kwargs):
        pytest.fail("A scheduled dry run must not fit, read content, call a provider, dispatch or write mail")

    for method in ("fetch", "move", "copy", "add_flags", "remove_flags", "uid_expunge"):
        monkeypatch.setattr(mailbox, method, unexpected)
    monkeypatch.setattr("sklearn.ensemble.RandomForestClassifier.fit", unexpected)
    monkeypatch.setattr("ish.registry_embeddings.openai_provider", unexpected)
    monkeypatch.setattr("ish.move_apply.apply_operation", unexpected)
    monkeypatch.setattr("ish.move_store.MoveStore.publish", unexpected)
    result = tick(fixture, 1000)[account]
    assert result["status"] == "dry_run"
    assert result["examined"] == 4
    assert result["messages_unavailable"] == 1
    assert result["vectors_unavailable"] >= 1
    assert mailbox.folders == snapshot
    assert mailbox.selections and all(readonly for _, readonly in mailbox.selections)


def test_live_requires_all_guards_and_preserves_flags(automatic_fixture, monkeypatch):
    fixture = automatic_fixture
    left, right = fixture.mailboxes
    enable_live(fixture)
    tick(fixture, 1000)
    monkeypatch.setenv("ISH_DRY_RUN", "0")
    tick(fixture, 1030, live=True)
    assert not left.native_moves and not right.native_moves
    monkeypatch.delenv("ISH_DRY_RUN")
    tick(fixture, 1060, live=True)
    assert left.native_moves == [("INBOX", 2, "INBOX/Work/B"), ("INBOX", 1, "INBOX/Work/A")]
    assert left.folders["INBOX/Work/A"][3].flags == {b"\\Flagged"}
    assert not right.native_moves and 1 in right.folders["INBOX"]


def enable_live(fixture, index=0, *, include_ambiguous=True):
    """Enable a mailbox with an explicit live opt-in and short test cadence."""
    settings(fixture, index, automatic_sorting=True, automatic_live_moves=True,
             poll_interval_seconds=30, dry_run=False)
    prepare_model(fixture, index, include_ambiguous=include_ambiguous)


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
    fixture.other_mailbox = mailbox
    fixture.clients["other.example.test"] = Mock(wraps=mailbox, _imap=mailbox._imap)
    monkeypatch.setenv("ISH_ALLOWED_IMAP_HOSTS", "alice.example.test,bob.example.test,other.example.test")
    assert import_account(fixture.registry.path, path) == 0
    other = next(account for account in fixture.registry.list_accounts("alice") if account.id != fixture.accounts[0].id)
    fixture.accounts.append(other)
    fixture.tokens.append(fixture.tokens[0])
    enable_live(fixture)
    settings(fixture, 2, automatic_sorting=True, automatic_live_moves=True, dry_run=False,
             poll_interval_seconds=90)
    prepare_model(fixture, 2)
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


def test_stale_settings_during_prediction_block_dispatch(automatic_fixture, monkeypatch):
    fixture = automatic_fixture
    enable_live(fixture)
    from ish.automatic_model import AutomaticModel

    predict = AutomaticModel.predict

    def change_settings(model, vectors):
        settings(fixture, 0, automatic_sorting=False)
        return predict(model, vectors)

    monkeypatch.setattr(AutomaticModel, "predict", change_settings)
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
            mailbox.folders["INBOX/Work/A/Child"] = {}
            mailbox.generations["INBOX/Work/A/Child"] = 99
        else:
            mailbox.generations["INBOX/Work/A"] += 1

    monkeypatch.setattr(AutomaticState, "save", change_mailbox)
    snapshot = deepcopy(mailbox.folders)
    result = tick(fixture, 1000, live=True)[fixture.accounts[0].id]
    assert result["outcomes"][0] == {"status": "stale", "reason": reason}
    assert not mailbox.native_moves
    assert {folder: mailbox.folders[folder] for folder in snapshot} == snapshot


def test_changed_destination_generation_blocks_without_refit(automatic_fixture):
    fixture = automatic_fixture
    enable_live(fixture)
    account = fixture.accounts[0].id
    assert tick(fixture, 1000)[account]["proposed"] == 2
    fixture.mailboxes[0].generations["INBOX/Work/A"] += 1
    assert tick(fixture, 1030)[account]["status"] == "training_generation_changed"
    fixture.embeddings.assert_not_called()
    assert not fixture.mailboxes[0].native_moves


def test_uncertain_move_is_never_resent_and_other_messages_continue(automatic_fixture):
    from ish.account_registry import AccountRegistry

    fixture = automatic_fixture
    enable_live(fixture)
    mailbox = fixture.mailboxes[0]
    client = fixture.clients["alice.example.test"]
    mailbox.folders["INBOX"] = {1: message("Invoice", [b"\\Seen"])}
    tick(fixture, 1000, live=True)
    mailbox.folders["INBOX"][1].flags.clear()
    mailbox.folders["INBOX"][2] = message("Memo")
    index_sources(fixture, 0)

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
        page.get_by_role("button", name="Account details").click()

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
        prepare_model(fixture, 0)
        assert tick(fixture, 1000, live=True)[fixture.accounts[0].id]["status"] == "dry_run"
        assert not fixture.mailboxes[0].native_moves
        browser.close()


def test_v5_upgrade_keeps_history_and_leaves_automation_off(automatic_fixture, monkeypatch):
    from unittest.mock import Mock

    from ish.account_api import create_app

    fixture = automatic_fixture
    settings(fixture, 0, dry_run=False)
    account = fixture.accounts[0].id
    proposal = historical_preview(fixture)
    applied = historical_attempt(fixture, proposal, 1, destination_uid=3)
    assert applied["items"][0]["status"] == "applied"

    with fixture.registry._connect() as db:
        before = db.execute("SELECT * FROM sorting_dispatches").fetchall()
        db.execute("DROP TABLE automatic_previews")
        db.execute("DROP TABLE account_automation")
        db.execute("ALTER TABLE sorting_dispatches DROP COLUMN message_id_fingerprint")
        db.execute("PRAGMA user_version = 5")

    read_yaml = Mock(side_effect=AssertionError("imported account tried to open YAML"))
    monkeypatch.setattr("ish.account_configuration.read_legacy", read_yaml)
    fixture.app = create_app(fixture.registry.path, secure_cookie=False)
    assert tick(fixture, 1000, live=True) == {}
    with fixture.app.test_client() as client:
        headers = {"Authorization": f"Bearer {fixture.tokens[0]}"}
        current = client.get(f"/v1/accounts/{account}/imap", headers=headers).json
        assert current["automatic_sorting"] is current["automatic_live_moves"] is False
        assert client.get(f"/v1/accounts/{account}/operations/approval-key", headers=headers).json == applied
    with fixture.registry._connect() as db:
        assert db.execute("SELECT * FROM sorting_dispatches").fetchall() == before
    read_yaml.assert_not_called()


def test_identity_change_clears_live_permission_and_resets_schedule(automatic_fixture):
    fixture = automatic_fixture
    enable_live(fixture)
    tick(fixture, 1000)
    changed = settings(fixture, 0, host="bob.example.test", username="new-alice", password="new-test-password")
    assert changed["automatic_sorting"] and not changed["automatic_live_moves"]
    assert tick(fixture, 1001, live=True)[fixture.accounts[0].id]["status"] == "model_missing"
    assert not any(mailbox.native_moves for mailbox in fixture.mailboxes)
    assert len(list(fixture.registry.path.parent.glob(".*.automatic-state-*"))) == 1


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
    prepare_model(fixture, 0)
    assert tick(fixture, 1000, live=True)[fixture.accounts[0].id]["status"] == "dry_run"

    monkeypatch.delenv("ISH_DRY_RUN")
    settings(fixture, 0, poll_interval_seconds=30)
    prepare_model(fixture, 0)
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
        page.get_by_role("button", name="Account details").click()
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
    enable_live(fixture, include_ambiguous=False)
    first = tick(fixture, 1000, live=True)[fixture.accounts[0].id]
    assert not mailbox.native_moves
    fixture.registry = AccountRegistry(fixture.registry.path)
    tick(fixture, 1030, live=True)
    assert mailbox.native_moves == [(sources[-1], 1, "INBOX/Work/A")]
    assert first["source_coverage_truncated"] is True


def test_source_uid_cursor_reaches_older_mail_and_resets_on_uidvalidity_change(automatic_fixture, monkeypatch):
    from ish.account_registry import AccountRegistry

    fixture = automatic_fixture
    mailbox = fixture.mailboxes[0]
    mailbox.folders["INBOX"] = {1: message("Invoice"), **{
        uid: message("Ambiguous") for uid in range(1001, 1041)
    }}
    monkeypatch.setenv("ISH_CLASSIFICATION_PROBABILITY_THRESHOLD", "0.65")
    enable_live(fixture, include_ambiguous=False)
    tick(fixture, 1000, live=True)
    assert not mailbox.native_moves
    fixture.registry = AccountRegistry(fixture.registry.path)
    tick(fixture, 1030, live=True)
    assert mailbox.native_moves == [("INBOX", 1, "INBOX/Work/A")]

    # A new source generation must restart at the newest UID.
    tick(fixture, 1060, live=True)
    mailbox.generations["INBOX"] += 1
    mailbox.folders["INBOX"][1040] = message("Memo", [b"\\Flagged"])
    index_sources(fixture, 0)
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
        db.execute("ALTER TABLE sorting_dispatches DROP COLUMN message_id_fingerprint")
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
        prepare_model(fixture, index)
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
            result = request_preview(client, account, fixture.tokens[0]).json
            proposal, = [row for row in result["decisions"] if row["destination"]]
            assert (proposal["source_folder"], proposal["uid"]) == (sources[-1], 1)
            assert result["model_status"] == "ready"
            assert "source_coverage_truncated" not in result
    assert not mailbox.native_moves
    assert tick(fixture, 1090, live=True)[account]["proposed"] == 1
    assert mailbox.native_moves == [(sources[-1], 1, "INBOX/Work/A")]


def test_new_arrival_moves_on_next_visit_during_sparse_uid_sweep(automatic_fixture, monkeypatch, capsys):
    from prometheus_client import generate_latest
    from unittest.mock import Mock

    from ish.account_registry import AccountRegistry
    from ish.registry_monitoring import Monitor

    fixture = automatic_fixture
    mailbox = fixture.mailboxes[0]
    mailbox.folders["INBOX"] = {1_000_000: message("Seen", [b"\\Seen"])}
    enable_live(fixture)
    account = fixture.accounts[0].id
    assert tick(fixture, 1000, live=True)[account]["source_coverage_truncated"]
    assert not mailbox.native_moves

    mailbox.folders["INBOX"][1_000_001] = message("Invoice", [b"\\Flagged"])
    index_sources(fixture, 0)
    fixture.registry = AccountRegistry(fixture.registry.path)
    result = tick(fixture, 1030, live=True)[account]
    assert result["source_coverage_truncated"] and result["examined"] == 1
    assert mailbox.native_moves == [("INBOX", 1_000_001, "INBOX/Work/A")]
    assert mailbox.folders["INBOX/Work/A"][3].flags == {b"\\Flagged"}
    tick(fixture, 1060, live=True)
    assert len(mailbox.native_moves) == 1

    monkeypatch.setenv("ISH_REGISTRY_METRICS_PORT", "9112")
    monkeypatch.setattr("ish.registry_monitoring.start_http_server", Mock())
    monitor = Monitor("automatic")
    monitor.start(fixture.registry)
    monitor.observe(result, .2)
    event = json.loads(capsys.readouterr().out)
    assert event["outcome"] == "complete" and event["limits"]["source_coverage_truncated"]
    samples = generate_latest(monitor.metrics).decode().splitlines()
    success, = [line for line in samples if line.startswith("ish_registry_last_success_timestamp_seconds{")]
    assert "mode=" not in success
    monitor.observe(dict(result, outcomes=[{"status": "outcome_unknown"}]), .2)
    assert json.loads(capsys.readouterr().out)["outcome"] == "partial"
    assert success in generate_latest(monitor.metrics).decode().splitlines()


def test_busy_arrival_ranges_leave_capacity_for_older_mail_after_restart(automatic_fixture, monkeypatch):
    from ish.account_registry import AccountRegistry

    fixture = automatic_fixture
    mailbox = fixture.mailboxes[0]
    mailbox.folders["INBOX"] = {
        2600: message("Seen", [b"\\Seen"]), 1500: message("Invoice"), 100: message("Memo"),
    }
    monkeypatch.setenv("ISH_CLASSIFICATION_PROBABILITY_THRESHOLD", "0.65")
    enable_live(fixture, include_ambiguous=False)
    account = fixture.accounts[0].id
    tick(fixture, 1000, live=True)
    assert not mailbox.native_moves

    for poll, last in enumerate((2640, 2680), start=1):
        mailbox.folders["INBOX"].update({
            uid: message("Ambiguous") for uid in range(last - 39, last)
        })
        mailbox.folders["INBOX"][last] = message("Invoice")
        index_sources(fixture, 0)
        fixture.registry = AccountRegistry(fixture.registry.path)
        search_count = len(mailbox.searches)
        result = tick(fixture, 1000 + poll * 30, live=True)[account]
        inbox_ranges = [
            tuple(map(int, segment.split(":")))
            for folder, criteria in mailbox.searches[search_count:] if folder == "INBOX"
            for segment in criteria[1].split(",")
        ]
        assert sum(first < last for first, last in inbox_ranges) == 2
        assert sum(last - first + 1 for first, last in inbox_ranges) <= 1000
        assert result["examined"] <= 40 and result["source_coverage_truncated"]
        assert ("INBOX", last, "INBOX/Work/A") in mailbox.native_moves

    # A new generation can reuse a low UID even when the previous scan had a high watermark.
    mailbox.generations["INBOX"] += 1
    mailbox.folders["INBOX"] = {100: message("Invoice")}
    index_sources(fixture, 0)
    tick(fixture, 1090, live=True)
    moves = mailbox.native_moves
    assert moves.count(("INBOX", 1500, "INBOX/Work/A")) == 1
    assert moves.count(("INBOX", 100, "INBOX/Work/B")) == 1
    assert moves.count(("INBOX", 100, "INBOX/Work/A")) == 1
    assert len(moves) == 5


def test_running_daemon_observes_publications_and_failed_fit(automatic_fixture, monkeypatch, capsys):
    """Use one supervisor across three scheduled passes and two real publications."""
    from threading import Event
    from types import SimpleNamespace
    from time import monotonic

    from ish import account_training, automatic_sorting
    from ish.automatic_model import AutomaticModel

    fixture = automatic_fixture
    enable_live(fixture)
    account = fixture.accounts[0].id
    trainer = account_training.AccountTraining(fixture.registry, "alice", account)
    first = trainer.report()["publication"]
    completion = Event()
    stopped = Event()
    evidence = []
    observed = []
    publications = [first]
    now = 1000
    original = AutomaticModel.predict

    def observe(model, vectors):
        observed.append(model.publication)
        return original(model, vectors)

    def run_child(registry, owner, account, allow_live):
        try:
            result = automatic_sorting.run_account(type(registry)(registry.path), owner, account,
                                                   allow_live=allow_live)
            evidence.append(result)
            return result
        finally:
            completion.set()

    def advance(_):
        nonlocal now
        assert completion.wait(5)
        completion.clear()
        if len(evidence) == 1:
            result = trainer.run(force=True)
            assert result["status"] == "published"
            publications.append(result["publication"])
        elif len(evidence) == 2:
            with monkeypatch.context() as patch:
                def fail(*args):
                    raise RuntimeError("offline fitting failure")
                patch.setattr(account_training, "_evaluate", fail)
                assert trainer.run(force=True)["status"] == "fit_failed"
        else:
            stopped.set()
        now += 30

    monkeypatch.setattr(AutomaticModel, "predict", observe)
    monkeypatch.setattr(automatic_sorting, "_run_child", run_child)
    monkeypatch.setattr(automatic_sorting, "time", SimpleNamespace(time=lambda: now, monotonic=monotonic))
    monitor = automatic_sorting.Monitor("automatic")
    capsys.readouterr()
    automatic_sorting.serve(fixture.registry, allow_live=False, monitor=monitor,
                            stopped=SimpleNamespace(is_set=stopped.is_set, wait=advance))
    public = capsys.readouterr().out
    events = [json.loads(line) for line in public.splitlines()]
    assert len(events) == 3
    assert all(event["outcome"] == "dry_run" and event["counts"]["proposed"] == 2 for event in events)
    assert all(value not in public for value in (account, *publications))
    assert publications[0] != publications[1]
    assert observed == [publications[0], publications[1], publications[1]]
    assert [(result["status"], result["proposed"]) for result in evidence] == [("dry_run", 2)] * 3
    assert not fixture.mailboxes[0].native_moves


@pytest.mark.parametrize("change,status", [("rebuild", "model_incompatible"), ("publish", "model_changed")])
def test_model_change_during_inference_prevents_claim(automatic_fixture, monkeypatch, change, status):
    from ish.account_training import AccountTraining
    from ish.automatic_model import AutomaticModel
    from ish.registry_embeddings import update_embeddings

    fixture = automatic_fixture
    enable_live(fixture)
    account = fixture.accounts[0].id
    predict = AutomaticModel.predict

    def change_model(model, vectors):
        scores = predict(model, vectors)
        if change == "rebuild":
            update_embeddings(fixture.registry, "alice", account, model.scope.binding, "rebuild")
        else:
            assert AccountTraining(fixture.registry, "alice", account).run(force=True)["status"] == "published"
        return scores

    monkeypatch.setattr(AutomaticModel, "predict", change_model)
    assert tick(fixture, 1000, live=True)[account]["status"] == status
    with fixture.registry._connect() as db:
        assert db.execute("SELECT COUNT(*) FROM sorting_dispatches").fetchone() == (0,)
    assert not fixture.mailboxes[0].native_moves


@pytest.mark.parametrize("fault,status", [("blob", "model_corrupt"), ("scope", "model_incompatible"),
                                           ("dimensions", "model_incompatible"), ("classes", "model_incompatible"),
                                           ("scores", "model_prediction_invalid")])
def test_invalid_model_blocks_live_dispatch(automatic_fixture, monkeypatch, fault, status):
    import hashlib
    import io

    import joblib
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier

    fixture = automatic_fixture
    enable_live(fixture)
    account = fixture.accounts[0].id
    with fixture.registry._connect() as db:
        if fault == "blob":
            db.execute("UPDATE account_training_models SET model=?", (b"partial artifact",))
        elif fault == "scope":
            db.execute("UPDATE account_training_models SET compatibility=json_set(compatibility, '$.owner', 'bob')")
        elif fault in ("dimensions", "classes"):
            raw, report = db.execute("SELECT model, report FROM account_training_models").fetchone()
            classifier = joblib.load(io.BytesIO(raw))
            if fault == "dimensions":
                classifier.n_features_in_ = 2
            else:
                classifier.classes_[0] = "Ignored"
            artifact = io.BytesIO()
            joblib.dump(classifier, artifact)
            data = artifact.getvalue()
            report = dict(json.loads(report), artifact_digest=hashlib.sha256(data).hexdigest())
            db.execute("UPDATE account_training_models SET model=?, report=?", (data, json.dumps(report)))
    if fault == "scores":
        monkeypatch.setattr(RandomForestClassifier, "predict_proba",
                            lambda self, vectors: np.tile([0.9, 0.9], (len(vectors), 1)))
    assert tick(fixture, 1000, live=True)[account]["status"] == status
    assert not fixture.mailboxes[0].native_moves
    fixture.embeddings.assert_not_called()


@pytest.mark.parametrize("threshold,gap,expected", [(0.75, 0.5, 0), (0.74, 0.5, 2), (0.74, 0.51, 0)])
def test_published_predictions_use_shared_confidence_and_gap_boundaries(
    automatic_fixture, monkeypatch, threshold, gap, expected,
):
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier

    fixture = automatic_fixture
    monkeypatch.setenv("ISH_CLASSIFICATION_PROBABILITY_THRESHOLD", str(threshold))
    monkeypatch.setenv("ISH_CLASSIFICATION_RUNNER_UP_GAP_THRESHOLD", str(gap))
    enable_live(fixture)
    monkeypatch.setattr(RandomForestClassifier, "predict_proba",
                        lambda self, vectors: np.tile([0.75, 0.25], (len(vectors), 1)))
    assert tick(fixture, 1000)[fixture.accounts[0].id]["proposed"] == expected
    assert not fixture.mailboxes[0].native_moves


def test_full_structured_input_waits_for_verified_vector(automatic_fixture):
    """A preview-length vector cannot substitute for the complete profile input."""
    from ish.account_training import AccountTraining
    from ish.embedding_compatibility import PROFILES
    from ish.registry_embeddings import EmbeddingService
    from ish.imap import parse_message

    fixture = automatic_fixture
    enable_live(fixture)
    account = fixture.accounts[0].id
    mailbox = fixture.mailboxes[0]
    incoming = message("Long invoice", [b"\\Flagged"])
    incoming.body = "a" * 6500 + "invoice signal after the preview window\n"
    mailbox.folders["INBOX"] = {1: incoming}
    mailbox.generations["INBOX"] += 1
    index_sources(fixture, 0)
    before = deepcopy(mailbox.folders)
    first = tick(fixture, 1000)[account]
    assert first["vectors_unavailable"] == 1 and first["proposed"] == 0

    published = AccountTraining(fixture.registry, "alice", account).report()["compatibility"]
    profile = PROFILES[published["profile"]]
    parsed = parse_message(incoming.raw_parts())
    calls = []

    def embed(expected_profile, texts):
        assert expected_profile == profile
        assert "invoice signal after the preview window" in texts[0][6000:]
        calls.extend(texts)
        return [[0] * profile.dimension]

    service = EmbeddingService(embed=embed, allow_provider=True, limit=1)
    key = parsed.hash()
    args = dict(registry=fixture.registry, owner="alice", account=account, binding=published["binding"],
                candidates=[(key, parsed, 0)], profile=profile.id)
    assert service.ensure_embeddings(**args) == ({key: "created"}, set())
    assert service.ensure_embeddings(**args) == ({key: "reused"}, set())
    assert len(calls) == 1
    assert tick(fixture, 1030)[account]["proposed"] == 1
    assert mailbox.folders == before
    fixture.embeddings.assert_not_called()


def test_pending_arrival_is_retried_after_vector_creation_and_restart(automatic_fixture):
    """Retry a pending arrival promptly without rewinding a sparse UID sweep."""
    from ish.account_registry import AccountRegistry

    fixture = automatic_fixture
    mailbox = fixture.mailboxes[0]
    mailbox.folders["INBOX"] = {1_000_000: message("Seen", [b"\\Seen"])}
    enable_live(fixture)
    account = fixture.accounts[0].id
    assert tick(fixture, 1000, live=True)[account]["proposed"] == 0
    with fixture.registry._connect() as db:
        saved = db.execute("SELECT * FROM generated_training_vectors").fetchall()
        db.execute("DELETE FROM generated_training_vectors")
    mailbox.folders["INBOX"][1_000_001] = message("Invoice", [b"\\Flagged"])
    index_sources(fixture, 0)
    mailbox.folders["INBOX"][1_000_002] = message("Invoice")
    index_sources(fixture, 0)
    first = tick(fixture, 1030, live=True)[account]
    assert first["vectors_unavailable"] == 2 and not mailbox.native_moves

    mailbox.folders["INBOX"][1_000_002].flags.add(b"\\Seen")
    with fixture.registry._connect() as db:
        db.executemany("INSERT INTO generated_training_vectors VALUES (?, ?, ?, ?, ?)", saved)
    fixture.registry = AccountRegistry(fixture.registry.path)
    result = tick(fixture, 1060, live=True)[account]
    assert result["outcomes"] == [{"status": "applied", "reason": None}]
    assert mailbox.native_moves == [("INBOX", 1_000_001, "INBOX/Work/A")]
    assert mailbox.folders["INBOX/Work/A"][3].flags == {b"\\Flagged"}
    assert mailbox.folders["INBOX"][1_000_002].flags == {b"\\Seen"}


def test_legacy_content_key_cannot_alias_structured_input(automatic_fixture):
    """Two messages with the same concatenated legacy key need their own vectors."""
    from ish.imap import parse_message

    fixture = automatic_fixture
    mailbox = fixture.mailboxes[0]
    verified, missing = message("Invoice"), message("Invoice")
    missing.to_addr = missing.from_addr[-1] + missing.to_addr
    missing.from_addr = missing.from_addr[:-1]
    assert parse_message(verified.raw_parts()).hash() == parse_message(missing.raw_parts()).hash()
    mailbox.folders["INBOX"] = {1: missing, 2: verified}
    enable_live(fixture)
    result = tick(fixture, 1000, live=True)[fixture.accounts[0].id]
    assert result["vectors_unavailable"] == 1
    assert mailbox.native_moves == [("INBOX", 2, "INBOX/Work/A")]


def test_expired_automatic_lease_recovers_claim_without_resending(automatic_fixture, monkeypatch, capsys, caplog):
    """Simulate a stopped process after the send claim and before receipt recording."""
    from threading import Event
    from time import monotonic
    from types import SimpleNamespace
    import logging

    from ish import automatic_sorting
    from ish.account_registry import AccountRegistry
    from ish.move_message_id import message_id_fingerprint
    from ish.move_store import MoveStore
    from ish.preview_runner import PreviewError
    from ish.registry_monitoring import Monitor, registry_snapshot

    fixture = automatic_fixture
    enable_live(fixture)
    account = fixture.accounts[0].id
    mailbox = fixture.mailboxes[0]
    client = fixture.clients["alice.example.test"]
    mailbox.folders["INBOX"] = {7: message("Invoice")}
    mailbox.message_id_section = b"Message-ID: <retained-after-loss@sample.test>\r\n\r\n"
    mailbox.generations["INBOX"] += 1
    index_sources(fixture, 0)

    def crash(uids, destination):
        with fixture.registry._connect(read_only=True) as db:
            binding, evidence = db.execute("SELECT binding, message_id_fingerprint FROM sorting_dispatches").fetchone()
            assert evidence is not None and evidence == message_id_fingerprint(db, binding, mailbox.message_id_section)
        mailbox.native_moves.append(("INBOX", uids[0], destination))
        raise SystemExit("fixture stopped after send")

    monitor = Monitor("automatic")

    def serve_at(now):
        stopped = Event()

        def run_child(registry, owner, selected, allow_live):
            try:
                return automatic_sorting.run_account(registry, owner, selected, now=now, allow_live=allow_live)
            except SystemExit as exc:
                assert "stopped after send" in str(exc)
                raise PreviewError("preview_failed") from None
            finally:
                stopped.set()

        with monkeypatch.context() as patch:
            patch.setattr(automatic_sorting, "_run_child", run_child)
            patch.setattr(automatic_sorting, "time", SimpleNamespace(time=lambda: now, monotonic=monotonic))
            automatic_sorting.serve(fixture.registry, allow_live=True, stopped=stopped, monitor=monitor)

    capsys.readouterr()
    with monkeypatch.context() as patch:
        patch.setattr(client.move, "side_effect", crash)
        patch.setattr(MoveStore, "finish", lambda *args: None)
        serve_at(1000)
    streams = capsys.readouterr()
    lost = json.loads(streams.out)
    assert lost["outcome"] == "unknown" and lost["cause"] == "child_result_unavailable"
    assert not ({"moves", "counts", "provider_batches"} & lost.keys())

    fixture.registry = AccountRegistry(fixture.registry.path)
    with fixture.registry._connect() as db:
        key, status = db.execute("SELECT request_key, status FROM sorting_operations").fetchone()
        assert status == "running"
        assert db.execute("SELECT status FROM sorting_items").fetchone() == ("sending",)
        evidence, = db.execute("SELECT message_id_fingerprint FROM sorting_dispatches").fetchone()
        assert len(evidence) == 32
        db.execute("UPDATE sorting_operations SET lease_until=0")
    assert key in streams.err and key not in streams.out and account not in streams.out
    before = fixture.registry.path.read_bytes()
    assert registry_snapshot(fixture.registry, ("alice", account), now=1030)["moves"]["expired_sending"] == 1
    assert fixture.registry.path.read_bytes() == before and len(mailbox.native_moves) == 1
    record = MoveStore(fixture.registry).get_operation("alice", account, key)
    assert record["items"][0]["status"] == "outcome_unknown"
    assert 7 in mailbox.folders["INBOX"]

    mailbox.folders["INBOX"][8] = message("Memo")
    index_sources(fixture, 0)
    with caplog.at_level(logging.INFO, logger="ish.automatic_sorting"):
        serve_at(1030)
    recovery = capsys.readouterr()
    event = json.loads(recovery.out)
    assert event["moves"] == {"applied": 1}
    from ish.account_training import AccountTraining

    publication = AccountTraining(fixture.registry, "alice", account).report()["publication"]
    assert publication in caplog.text and publication not in recovery.out
    assert mailbox.native_moves == [("INBOX", 7, "INBOX/Work/A"), ("INBOX", 8, "INBOX/Work/B")]
    assert "retained-after-loss" not in streams.out + streams.err + recovery.out + recovery.err + caplog.text


@pytest.mark.parametrize("dispatch_name", ["Inbox", "iNbOx"])
def test_automatic_inbox_destination_uses_discovered_spelling(automatic_fixture, monkeypatch, dispatch_name):
    """Match the indexed INBOX label and use current LIST spelling for IMAP commands."""
    from ish.account_indexing import index_account
    from ish.account_training import AccountTraining
    from ish.automatic_state import AutomaticState
    from test_account_indexing import index_connection

    fixture = automatic_fixture
    account = fixture.accounts[0].id
    mailbox = fixture.mailboxes[0]
    mailbox.folders = {
        "Review": {1: message("Invoice", [b"\\Flagged"])},
        "Inbox": {1: message("Invoice", [b"\\Seen"])},
        "Filed": {1: message("Memo", [b"\\Seen"])},
    }
    mailbox.generations = {"Review": 31, "Inbox": 82, "Filed": 91}
    settings(fixture, 0, source_folders=["Review"], destination_folders=["INBOX", "Filed"],
             automatic_sorting=True, automatic_live_moves=True, dry_run=False)
    indexed = index_account(fixture.registry, "alice", account, connection=index_connection(mailbox))
    assert indexed["status"] == "complete", indexed
    with fixture.registry._connect(read_only=True) as db:
        assert dict(db.execute("SELECT name, validity FROM index_folders WHERE eligible=1")) == {
            "INBOX": 82, "Filed": 91,
        }
    prepare_model(fixture, 0)
    manifest = AccountTraining(fixture.registry, "alice", account).report()["compatibility"]
    assert manifest["generations"] == {"INBOX": 82, "Filed": 91}
    snapshot = deepcopy(mailbox.folders)
    assert tick(fixture, 1000)[account]["proposed"] == 1
    assert mailbox.folders == snapshot

    if dispatch_name != "Inbox":
        save = AutomaticState.save

        def rename_after_prediction(state):
            save(state)
            mailbox.folders[dispatch_name] = mailbox.folders.pop("Inbox")
            mailbox.generations[dispatch_name] = mailbox.generations.pop("Inbox")

        monkeypatch.setattr(AutomaticState, "save", rename_after_prediction)

    result = tick(fixture, 1030, live=True)[account]
    assert result["outcomes"] == [{"status": "applied", "reason": None}]
    assert mailbox.native_moves == [("Review", 1, dispatch_name)]
    assert mailbox.folders[dispatch_name][2].flags == {b"\\Flagged"}
    assert not mailbox.folders["Review"]


def test_current_controls_reuse_same_model_without_indexing(automatic_fixture, monkeypatch):
    """Apply new controls to each eligible pass while preserving the original forest."""
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier

    from ish.account_training import AccountTraining

    fixture = automatic_fixture
    account = fixture.accounts[0].id
    enable_live(fixture)
    trainer = AccountTraining(fixture.registry, "alice", account)
    publication = trainer.report()["publication"]
    predict = RandomForestClassifier.predict_proba

    def scores(self, vectors):
        labels = predict(self, vectors).argmax(axis=1)
        return np.where(np.arange(len(self.classes_)) == labels[:, None], 0.8, 0.2)

    monkeypatch.setattr(RandomForestClassifier, "predict_proba", scores)
    monkeypatch.setattr(RandomForestClassifier, "fit", lambda *args: pytest.fail("unexpected refit"))
    monkeypatch.setenv("ISH_CLASSIFICATION_PROBABILITY_THRESHOLD", "0.8")
    assert tick(fixture, 1000, live=True)[account]["proposed"] == 0
    monkeypatch.setenv("ISH_CLASSIFICATION_PROBABILITY_THRESHOLD", "0.79")
    monkeypatch.setenv("ISH_CLASSIFICATION_RUNNER_UP_GAP_THRESHOLD", "0.61")
    assert tick(fixture, 1030, live=True)[account]["proposed"] == 0
    monkeypatch.setenv("ISH_CLASSIFICATION_RUNNER_UP_GAP_THRESHOLD", "0.59")

    # Simulate an updated imported threshold and its registry revision.
    with fixture.registry._connect() as db:
        db.execute("""UPDATE account_yaml_imports SET sorter_settings=json_set(
                      sorter_settings, '$.classification_probability_threshold', 0.85) WHERE account_id=?""", (account,))
        db.execute("UPDATE account_imap_configuration SET version=version+1 WHERE account_id=?", (account,))
    monkeypatch.delenv("ISH_CLASSIFICATION_PROBABILITY_THRESHOLD")
    assert tick(fixture, 1060, live=True)[account]["proposed"] == 0
    monkeypatch.setenv("ISH_CLASSIFICATION_PROBABILITY_THRESHOLD", "0.79")

    settings(fixture, 0, automatic_sorting=False)
    assert tick(fixture, 1090, live=True) == {}
    settings(fixture, 0, automatic_sorting=True, password="synthetic-rotation", poll_interval_seconds=60)
    result = tick(fixture, 1090, live=True)[account]
    assert (result["status"], result["proposed"], result["model_publication"]) == ("dry_run", 2, publication)
    assert tick(fixture, 1120, live=True) == {}

    settings(fixture, 0, dry_run=True)
    assert tick(fixture, 1150, live=True)[account]["status"] == "dry_run"
    settings(fixture, 0, dry_run=False, automatic_live_moves=True)
    monkeypatch.setenv("ISH_DRY_RUN", "1")
    assert tick(fixture, 1210, live=True)[account]["status"] == "dry_run"
    monkeypatch.delenv("ISH_DRY_RUN")
    assert not fixture.mailboxes[0].native_moves
    result = tick(fixture, 1270, live=True)[account]
    assert result["model_publication"] == publication
    assert result["outcomes"] == [{"status": "applied", "reason": None}] * 2
    assert fixture.mailboxes[0].folders["INBOX/Work/A"][3].flags == {b"\\Flagged"}
    assert trainer.run()["status"] == "not_due"
    fixture.embeddings.assert_not_called()


def test_source_edit_refreshes_discovery_without_invalidating_model(automatic_fixture):
    """Use a new source from LIST and keep destination generations across indexing."""
    from ish.account_training import AccountTraining
    from test_account_indexing import run_pass

    fixture = automatic_fixture
    account = fixture.accounts[0].id
    enable_live(fixture)
    trainer = AccountTraining(fixture.registry, "alice", account)
    before = trainer.report()
    mailbox = fixture.mailboxes[0]
    mailbox.folders["Review"] = {1: message("Invoice")}
    mailbox.generations["Review"] = 31
    settings(fixture, 0, source_folders=["Review"])
    assert trainer.report() == before
    result = tick(fixture, 1000)[account]
    assert result["proposed"] == 0 and result["messages_unavailable"] == 1
    assert result["model_publication"] == before["publication"]
    assert run_pass(fixture.registry, account, mailbox, owner="alice")["status"] == "complete"
    with fixture.registry._connect() as db:
        assert db.execute("SELECT listed FROM index_folders WHERE name='Review'").fetchone() == (1,)
    assert trainer.report() == before
    assert trainer.run()["status"] == "not_due"

    assert not mailbox.native_moves


def test_compatible_model_cannot_authorize_claim_after_threshold_edit(automatic_fixture, monkeypatch):
    """Recheck the full operational revision inside the durable UID claim."""
    from ish.account_training import AccountTraining
    from ish.move_store import MoveStore

    fixture = automatic_fixture
    account = fixture.accounts[0].id
    enable_live(fixture)
    trainer = AccountTraining(fixture.registry, "alice", account)
    report = trainer.report()
    claim = MoveStore.claim

    def edit_before_claim(store, *args, **kwargs):
        monkeypatch.setenv("ISH_CLASSIFICATION_PROBABILITY_THRESHOLD", "1")
        return claim(store, *args, **kwargs)

    monkeypatch.setattr(MoveStore, "claim", edit_before_claim)
    result = tick(fixture, 1000, live=True)[account]
    assert result["outcomes"][0] == {"status": "stale", "reason": "configuration_changed"}
    assert trainer.report() == report
    with fixture.registry._connect() as db:
        assert db.execute("SELECT COUNT(*) FROM sorting_dispatches").fetchone() == (0,)
    assert not fixture.mailboxes[0].native_moves


@pytest.mark.parametrize(("change", "expected"), [
    ("settings", "configuration_changed"),
    ("addition", "configuration_changed"),
    ("revert", "configuration_changed"),
    ("model", "model_changed"),
    ("generation", "source_generation_changed"),
    ("automatic", "already_dispatched"),
])
def test_indexed_manual_approval_rechecks_prediction_state(automatic_fixture, change, expected):
    """Refuse an indexed proposal after its settings, model or live UID state changes."""
    from ish.account_api import create_app
    from ish.account_training import AccountTraining
    from ish.sorting_preview import preview_account

    fixture = automatic_fixture
    account = fixture.accounts[0].id
    enable_live(fixture)
    mailbox = fixture.mailboxes[0]
    app = create_app(fixture.registry.path, preview_runner=preview_account, apply_runner=fixture.apply)
    before = deepcopy(mailbox.folders)
    with app.test_client() as client:
        result = preview(client, fixture)
        assert result["model_status"] == "ready"
        assert mailbox.folders == before
        if change == "settings":
            settings(fixture, 0, poll_interval_seconds=60)
        elif change in ("addition", "revert"):
            work = {"name": "INBOX/Work", "include_subfolders": True}
            settings(fixture, 0, destination_folders=[work, "Later"])
            if change == "revert":
                settings(fixture, 0, destination_folders=[work])
                index_sources(fixture, 0)
        elif change == "model":
            assert AccountTraining(fixture.registry, "alice", account).run(force=True)["status"] == "published"
        elif change == "generation":
            mailbox.generations["INBOX"] += 1
        else:
            assert tick(fixture, 1000, live=True)[account]["proposed"] > 0
        count = len(mailbox.native_moves)
        response = approve(client, fixture, result, [proposals(result)[1]])
        if change == "automatic":
            assert response.status_code == 409 and response.json["code"] == expected
        else:
            assert response.status_code == 200 and response.json["items"][0]["reason"] == expected
        assert len(mailbox.native_moves) == count


@pytest.mark.parametrize("edit", ["addition", "recursive", "ignore-and-revert", "removal"])
def test_destination_edit_waits_for_discovery_and_preserves_publication(automatic_fixture, monkeypatch, edit):
    """Wait offline across restart and resume only a compatible published model."""
    from ish.account_training import AccountTraining
    from ish.automatic_sorting import run_account
    from ish.preview_runner import PreviewError
    from ish.sorting_preview import preview_account

    fixture = automatic_fixture
    if edit == "recursive":
        settings(fixture, 0, destination_folders=["INBOX/Work/A", "INBOX/Work/B"])
    enable_live(fixture)
    mailbox = fixture.mailboxes[0]
    account = fixture.accounts[0].id
    work = {"name": "INBOX/Work", "include_subfolders": True}
    trainer = AccountTraining(fixture.registry, "alice", account, clock=lambda: 100)
    published = trainer.report()
    mailbox.folders["Later"] = {}
    mailbox.generations["Later"] = 99
    with fixture.registry._connect() as db:
        coverage = db.execute("SELECT * FROM index_coverage ORDER BY scope, folder").fetchall()

    edits = {
        "addition": [dict(destination_folders=[work, "Later"])],
        "recursive": [dict(destination_folders=[work])],
        "ignore-and-revert": [dict(ignore_folders=["INBOX/Work/B"]), dict(ignore_folders=[])],
        "removal": [dict(destination_folders=["INBOX/Work/A"])],
    }[edit]
    for number, update in enumerate(edits):
        settings(fixture, 0, **update)
        restarted = type(fixture.registry)(fixture.registry.path)
        waiting = AccountTraining(restarted, "alice", account, clock=lambda: 100)
        reads = fixture.imap_factory.call_count
        assert waiting.report() == {"status": "awaiting_folder_discovery"}
        assert waiting.run(force=True) == {"status": "awaiting_folder_discovery"}
        page = preview_account(restarted, "alice", account)
        assert page["model_status"] == "awaiting_folder_discovery" and not page["counts"]["proposed"]
        assert run_account(restarted, "alice", account, now=1000 + 30 * number)["status"] == "awaiting_folder_discovery"
        assert fixture.imap_factory.call_count == reads
        with restarted._connect() as db:
            assert db.execute("SELECT * FROM index_coverage ORDER BY scope, folder").fetchall() == coverage

    if edit == "recursive":
        with monkeypatch.context() as patch:
            def failed_list():
                raise OSError("synthetic LIST failure")

            patch.setattr(mailbox, "list_folders", failed_list)
            with pytest.raises(PreviewError, match="discovery_failed"):
                index_sources(fixture, 0)
        assert waiting.report() == {"status": "awaiting_folder_discovery"}

    index_sources(fixture, 0)
    page = preview_account(restarted, "alice", account)
    result = run_account(restarted, "alice", account, now=1060)
    if edit == "removal":
        assert page["model_status"] == result["status"] == "model_incompatible"
        assert waiting.report() == {"status": "no_compatible_model"}
    else:
        assert page["model_status"] == "ready" and result["status"] == "dry_run"
        assert page["model_publication"] == result["model_publication"] == published["publication"]
        assert result["proposed"] > 0
        assert waiting.report() == published
        assert waiting.run()["next_at"] == published["published_at"] + 86_400
    assert not mailbox.native_moves
    fixture.embeddings.assert_not_called()
