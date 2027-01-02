"""Offline account move-approval tests with a UID and COPYUID aware mailbox."""

import json
from contextlib import contextmanager
import os
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from threading import Event, Thread
from uuid import uuid4

import pytest

from werkzeug.serving import make_server

from registry_fixtures import (
    approve, index_sources, message, operation, prepare_model, preview, proposals, settings,
)
from ish.account_api import create_app
from ish.account_registry import AccountRegistry
from ish.index_library import indexed_examples
from ish.move_message_id import MESSAGE_ID_FETCH, MESSAGE_ID_LIMIT, message_id_fingerprint

AUTH = "Authorization"


def confirm_action(client, fixture, result, *, filing=None, ids, key="manual-key", index=0, **extra):
    """Submit one versioned manual confirmation to the selected account."""
    url = f"/v1/accounts/{fixture.accounts[index].id}/previews/{result['preview_id']}/apply"
    payload = (dict(action="file", row_refs=ids, destination=filing) if filing is not None
               else dict(action="approve_suggestions", proposal_ids=ids))
    payload.update(confirm=True, idempotency_key=key, version=1)
    return client.post(url, json=payload | extra, headers={AUTH: f"Bearer {fixture.tokens[index]}"})


def test_model_free_filing_credits_only_verified_items_and_replays(imported_moves):
    """File read and unread copies without a model and keep partial feedback scoped."""
    from test_account_indexing import run_pass

    f = imported_moves
    mailbox = f.mailboxes[0]
    account = f.accounts[0].id
    target = "INBOX/Work/A"
    run_pass(f.registry, account, mailbox, owner="alice")
    f.imap_factory.reset_mock()
    mailbox.fetches.clear()

    def invalidate_following_item(uid):
        if uid == 3:
            mailbox.folders["INBOX"][2].flags.add(b"\\Deleted")

    mailbox.after_move = invalidate_following_item
    with f.app.test_client() as client:
        result = preview(client, f)
        assert result["model_status"] == "model_missing" and target in result["filing_destinations"]
        refs = {item["uid"]: item["row_ref"] for item in result["decisions"] if "row_ref" in item}
        assert set(refs) == {1, 2, 3}
        f.imap_factory.assert_not_called()
        selected = [refs[3], refs[2], refs[1]]
        assert confirm_action(client, f, result, filing=target, ids=selected, confirm=False).status_code == 400
        assert confirm_action(client, f, result, filing=target, ids=selected, uid=3).status_code == 400
        assert confirm_action(client, f, result, filing=target, ids=selected, index=1).status_code == 404
        assert confirm_action(client, f, result, filing="INBOX/Work", ids=selected).status_code == 422
        assert confirm_action(client, f, result, filing=target, ids=[str(uuid4())]).status_code == 422
        applied = confirm_action(client, f, result, filing=target, ids=selected)
        assert [item["status"] for item in applied.json["items"]] == ["applied", "stale", "not_attempted"]
        assert confirm_action(client, f, result, filing=target, ids=selected[::-1]).json == applied.json
        assert confirm_action(client, f, result, ids=selected).status_code == 409
        assert confirm_action(client, f, result, filing=target, ids=[refs[3]], key="new").status_code == 409
        materialized = applied.json["items"][0]["proposal_id"]
        assert approve(client, f, result, [materialized], "foreign-action").status_code == 422
    assert mailbox.native_moves == [("INBOX", 3, target)]
    assert mailbox.folders[target][3].flags == {b"\\Seen"}
    assert [fields for _, _, fields in mailbox.fetches] == [
        ("FLAGS",), ("FLAGS",), ("FLAGS",), ("FLAGS", MESSAGE_ID_FETCH), ("FLAGS",), ("FLAGS", MESSAGE_ID_FETCH),
    ]
    assert not any("UIDNEXT" in args[1] for args, _ in f.clients["alice.example.test"].folder_status.call_args_list)
    source = {row.uid: row.label for row in indexed_examples(f.registry, "alice", account) if row.folder == "INBOX"}
    assert source == {1: None, 2: None, 3: target}
    f.embeddings.assert_not_called()


@pytest.mark.parametrize(
    "outcome", ["new_approval", "same_choice", "legacy", "stale_model", "changed_source", "automatic_claim"],
)
def test_versioned_suggestion_feedback_and_competing_dispatch(approval_fixture, outcome):
    """Require the original publication and evidence for a new approval."""
    from ish.move_store import MoveStore
    from ish.training_corpus import collect, resolve_scope

    f = approval_fixture
    account = f.accounts[0].id
    mailbox = f.mailboxes[0]
    with f.app.test_client() as client:
        result = preview(client, f)
        uid = 1
        ref = proposals(result)[uid]
        target = next(item["destination"] for item in result["decisions"] if item["uid"] == uid)
        if outcome != "legacy":
            mailbox.folders["INBOX"][uid].flags.add(b"\\Seen")
        if outcome == "stale_model":
            with f.registry._connect() as db:
                db.execute("DELETE FROM account_training_models WHERE account=?", (account,))
        if outcome == "changed_source":
            with f.registry._connect() as db:
                db.execute("UPDATE index_content SET payload='[]' WHERE scope=(SELECT id FROM index_scopes WHERE account=?)",
                           (account,))
        if outcome == "automatic_claim":
            # Use the same immutable proposal/claim path as the automatic sorter.
            with f.registry._connect(read_only=True) as db:
                binding, revision = db.execute(
                    "SELECT binding, configuration_revision FROM sorting_previews WHERE id=?", (result["preview_id"],),
                ).fetchone()
            store = MoveStore(f.registry)
            automatic = store.publish("alice", account, {
                "_mailbox_binding": binding, "_configuration_revision": revision,
                "_destination_generations": {target: mailbox.generations[target]},
                "decisions": [dict(source_folder="INBOX", uidvalidity=mailbox.generations["INBOX"], uid=uid,
                                   destination=target)],
            }, automatic=True)
            attempt, _ = store.start("alice", account, automatic["preview_id"], [proposals(automatic)[uid]],
                                     "automatic-attempt", automatic=True)
            item, = store.load_for_execution(attempt)[-1]
            assert store.claim(attempt, item)
            store.finish(attempt)
        f.imap_factory.reset_mock()
        if outcome == "legacy":
            applied = approve(client, f, result, [ref])
        elif outcome == "same_choice":
            applied = confirm_action(client, f, result, filing=target, ids=[ref])
        else:
            applied = confirm_action(client, f, result, ids=[ref])
        if outcome in ("stale_model", "changed_source"):
            assert applied.json["items"][0]["status"] == "stale"
            assert confirm_action(client, f, result, filing=target, ids=[ref]).status_code == 409
        elif outcome == "automatic_claim":
            assert applied.status_code == 409 and applied.json["code"] == "already_dispatched"
            assert confirm_action(client, f, result, filing=target, ids=[ref]).status_code == 409
        else:
            assert applied.json["items"][0]["status"] == "applied"
    if outcome in ("new_approval", "same_choice"):
        assert b"\\Seen" in mailbox.folders[target][3].flags
        with f.registry._connect() as db:
            scope, index, config = resolve_scope(db, f.registry, "alice", account)
            db.execute("UPDATE index_observations SET absent=2 WHERE scope=? AND folder='INBOX' AND uid=?", (index, uid))
            report = collect(db, "alice", account, scope, index, config).report
        assert report["eligible_by_source"] == {"manual_filing": 1}
    else:
        assert not any(row.state == "manual_filing" for row in indexed_examples(f.registry, "alice", account))
        if outcome != "legacy":
            f.imap_factory.assert_not_called()


def test_confirm_one_uid_once_and_preserve_every_other_message(approval_fixture):
    f = approval_fixture
    mailbox = f.mailboxes[0]
    before = deepcopy(mailbox.folders)
    with f.app.test_client() as client:
        result = preview(client, f)
        ids = proposals(result)
        assert set(ids) == {1, 2}
        assert mailbox.folders == before
        assert approve(client, f, result, [ids[1]], confirm=False).status_code == 400
        assert mailbox.folders == before
        applied = approve(client, f, result, [ids[1]])
        assert applied.status_code == 200
        assert applied.json["items"][0]["status"] == "applied"
        assert applied.json["items"][0]["destination_uid"] == 3
        assert operation(client, f).json == applied.json
        assert approve(client, f, result, [ids[1]]).json == applied.json
        assert approve(client, f, result, [ids[2]]).status_code == 409

    assert mailbox.native_moves == [("INBOX", 1, "INBOX/Work/A")]
    expected = deepcopy(before)
    expected["INBOX/Work/A"][3] = expected["INBOX"].pop(1)
    assert mailbox.folders == expected
    forbidden = {"copy", "store", "add_flags", "remove_flags", "set_flags", "expunge", "uid_expunge"}
    assert not forbidden.intersection(call[0] for call in f.clients["alice.example.test"].mock_calls)
    assert not f.mailboxes[1].native_moves


def test_unexpired_approval_without_publication_cannot_dispatch(approval_fixture):
    f = approval_fixture
    with f.app.test_client() as client:
        result = preview(client, f)
        with f.registry._connect() as db:
            db.execute("DELETE FROM automatic_previews WHERE preview_id=?", (result["preview_id"],))
        f.imap_factory.reset_mock()
        response = approve(client, f, result, [proposals(result)[1]])
        assert response.status_code == 200
        assert response.json["items"][0]["status"] == "stale"
        assert approve(client, f, result, [proposals(result)[1]]).json == response.json
    f.imap_factory.assert_not_called()
    assert f.mailboxes[0].native_moves == []


def test_foreign_mixed_forged_and_expired_selection_open_no_mailbox(approval_fixture, monkeypatch):
    f = approval_fixture
    with f.app.test_client() as client:
        first, second = preview(client, f), preview(client, f, 1)
        f.imap_factory.reset_mock()
        alice, bob = proposals(first), proposals(second)
        foreign = approve(client, f, first, [alice[1]], index=1)
        unknown = approve(client, f, {"preview_id": str(uuid4())}, [alice[1]], index=1)
        assert foreign.status_code == unknown.status_code == 404
        assert foreign.data == unknown.data
        assert approve(client, f, first, [alice[1], bob[1]]).status_code == 422
        assert approve(client, f, first, [alice[1], str(uuid4())]).status_code == 422

        monkeypatch.setattr("ish.move_store.time.time", lambda: first["expires_at"] + 1)
        assert approve(client, f, first, [alice[1]]).status_code == 410
    f.apply.assert_not_called()
    f.imap_factory.assert_not_called()


@pytest.mark.parametrize("change", ["source_generation", "destination_generation", "read", "deleted",
                                    "moved", "new_child", "same_folder", "no_move", "account_binding"])
def test_entire_selection_is_validated_before_any_mutation(approval_fixture, change):
    f = approval_fixture
    mailbox = f.mailboxes[0]
    with f.app.test_client() as client:
        result = preview(client, f)
        ids = proposals(result)
        if change == "source_generation":
            mailbox.generations["INBOX"] += 1
        elif change == "destination_generation":
            # The replacement has the same name and may reuse earlier UIDs.
            mailbox.folders["INBOX/Work/B"] = {1: message("Different mailbox")}
            mailbox.generations["INBOX/Work/B"] += 1
        elif change in ("read", "deleted"):
            mailbox.folders["INBOX"][2].flags.add(b"\\Seen" if change == "read" else b"\\Deleted")
        elif change == "moved":
            mailbox.folders["INBOX/Work/A"][42] = mailbox.folders["INBOX"].pop(2)
        elif change == "new_child":
            new = "INBOX/Work/B/Child"
            mailbox.folders[new] = {}
            mailbox.generations[new] = 23
        elif change == "same_folder":
            with f.registry._connect() as db:
                db.execute("UPDATE sorting_proposals SET destination = 'INBOX' WHERE id = ?", (ids[2],))
        elif change == "no_move":
            mailbox.move_capable = False
        elif change == "account_binding":
            settings(f, 0, username="changed", password="synthetic")
        before = deepcopy(mailbox.folders)
        response = approve(client, f, result, [ids[1], ids[2]])
        assert response.status_code == 200
        states = {item["status"] for item in response.json["items"]}
        assert "applied" not in states and "outcome_unknown" not in states
        assert states & {"stale", "unsupported"}
        assert mailbox.folders == before
    assert mailbox.native_moves == []


def test_lost_ack_preserves_partial_success_without_automatic_resend(approval_fixture):
    f = approval_fixture
    mailbox = f.mailboxes[0]
    mailbox.folders["INBOX"][3] = message("Invoice")
    mailbox.generations["INBOX"] += 1

    def lose_ack(uid):
        if uid == 2:
            raise ConnectionResetError("server moved the UID and disconnected")

    mailbox.after_move = lose_ack
    index_sources(f, 0)
    with f.app.test_client() as client:
        result = preview(client, f)
        ids = proposals(result)
        selected = [ids[1], ids[2], ids[3]]
        applied = approve(client, f, result, selected)
        assert applied.status_code == 200
        assert [item["status"] for item in applied.json["items"]] == [
            "applied", "outcome_unknown", "not_attempted",
        ]
        assert approve(client, f, result, list(reversed(selected))).json == applied.json
        assert operation(client, f).json == applied.json

    assert [uid for _, uid, _ in mailbox.native_moves] == [1, 2]
    assert set(mailbox.folders["INBOX"]) == {3}
    assert mailbox.folders["INBOX/Work/B"][3].flags == {b"\\Answered"}


def test_competing_approvals_and_double_click_claim_at_most_once(approval_fixture):
    f = approval_fixture
    mailbox = f.mailboxes[0]
    entered, release = Event(), Event()

    def hold_ack(uid):
        entered.set()
        assert release.wait(5)

    mailbox.after_move = hold_ack
    with f.app.test_client() as client:
        first, duplicate = preview(client, f), preview(client, f)
        first_id, duplicate_id = proposals(first)[1], proposals(duplicate)[1]

    def initiate():
        with f.app.test_client() as client:
            return approve(client, f, first, [first_id])

    with ThreadPoolExecutor() as threads:
        original = threads.submit(initiate)
        try:
            assert entered.wait(5)
            with f.app.test_client() as client:
                replay = approve(client, f, first, [first_id])
                assert replay.status_code == 202
                assert approve(client, f, duplicate, [duplicate_id], "competing-key").status_code == 409
        finally:
            release.set()
        assert original.result(5).json["items"][0]["status"] == "applied"

    with f.app.test_client() as client:
        assert approve(client, f, duplicate, [duplicate_id], "competing-key").status_code == 409
    assert len(mailbox.native_moves) == 1


def test_cookie_confirmation_requires_same_origin_and_operation_is_owner_scoped(approval_fixture):
    f = approval_fixture
    with f.app.test_client() as client:
        result = preview(client, f)
        uid = proposals(result)[1]
        f.imap_factory.reset_mock()
        alice = f.accounts[0].id
        path = f"/v1/accounts/{alice}/previews/{result['preview_id']}/apply"
        payload = {"proposal_ids": [uid], "idempotency_key": "owner-key", "confirm": True}
        assert client.post(path, json=payload).status_code == 401
        client.post("/session", headers={AUTH: f"Bearer {f.tokens[0]}"})
        assert client.post(path, json=payload).status_code == 403
        assert client.post(path, json=payload, headers={"Origin": "http://foreign.test"}).status_code == 403
        f.imap_factory.assert_not_called()
        accepted = client.post(path, json=payload, headers={"Origin": "http://localhost"})
        assert accepted.json["items"][0]["status"] == "applied"

        bob = {AUTH: f"Bearer {f.tokens[1]}"}
        foreign = client.get(f"/v1/accounts/{alice}/operations/owner-key", headers=bob)
        unknown = client.get(f"/v1/accounts/{alice}/operations/other-key", headers=bob)
        assert foreign.status_code == unknown.status_code == 404
        assert foreign.data == unknown.data
        assert client.get(path.removesuffix("/apply"), headers=bob).status_code == 404


def test_crash_recovery_marks_claim_unknown_and_never_redispatches(approval_fixture, monkeypatch):
    from ish.move_store import APPLY_SECONDS, MoveStore

    f = approval_fixture
    now = time.time()
    mailbox = f.mailboxes[0]

    def parent_and_worker_crash(registry, operation_id):
        store = MoveStore(registry)
        *_, items = store.load_for_execution(operation_id)
        assert store.claim(operation_id, items[0])
        mailbox.select_folder("INBOX")
        mailbox.move([items[0]["uid"]], items[0]["destination"])
        raise SystemExit("simulated process crash before recording COPYUID")

    f.apply.side_effect = parent_and_worker_crash
    with f.app.test_client() as client:
        result, duplicate = preview(client, f), preview(client, f)
        ids = proposals(result)
        with pytest.raises(SystemExit, match="simulated process crash"):
            approve(client, f, result, [ids[1], ids[2]])

        waiting = operation(client, f).json
        assert waiting["status"] == "running"
        assert waiting["items"][0]["status"] == "sending"
        monkeypatch.setattr("ish.move_store.time.time", lambda: now + APPLY_SECONDS + 10)
        recovered = operation(client, f).json
        assert recovered["status"] == "complete"
        assert [item["status"] for item in recovered["items"]] == ["outcome_unknown", "not_attempted"]
        assert approve(client, f, result, [ids[1], ids[2]]).json == recovered
        assert approve(client, f, duplicate, [proposals(duplicate)[1]], "new-key").status_code == 409
        monkeypatch.setattr("ish.move_store.time.time", lambda: result["expires_at"] + 1)
        assert approve(client, f, result, [ids[1], ids[2]]).json == recovered

    assert len(mailbox.native_moves) == 1
    assert 2 in mailbox.folders["INBOX"]


def test_tagged_ok_without_matching_copyuid_is_unknown(approval_fixture):
    f = approval_fixture
    mailbox = f.mailboxes[0]
    client = f.clients["alice.example.test"]

    def wrong_ack(uids, destination):
        mailbox.move(uids, destination)
        mailbox.ack = f"{mailbox.generations[destination]} 999 3".encode()
        return b"OK MOVE completed"

    client.move.side_effect = wrong_ack
    with f.app.test_client() as browser:
        result = preview(browser, f)
        response = approve(browser, f, result, [proposals(result)[1]])
        assert response.json["items"][0]["status"] == "outcome_unknown"
        assert response.json["items"][0]["destination_uid"] is None
    assert len(mailbox.native_moves) == 1


@pytest.mark.parametrize(("section", "prefix", "origin", "has_evidence", "status"), [
    (b"Message-ID:\r\n <case-sensitive@sample.test>\r\n\r\n", b"1 (UID 2 FLAGS (\\Answered)", b"0", True, "applied"),
    (b"Message-ID: <a@b>\r\nMessage-ID: <a@b>\r\n\r\n", b"1 (UID 2 FLAGS (\\Answered)", b"0", False, "applied"),
    (b"Message-ID: <a..b@c>\r\n\r\n", b"1 (UID 2 FLAGS (\\Answered)", b"0", False, "applied"),
    (b"Message-ID: <a@b>\r\n", b"1 (UID 2 FLAGS (\\Answered)", b"0", False, "applied"),
    (b"Message-ID:" + b" " * (MESSAGE_ID_LIMIT - 20) + b"<a@b>\r\n\r\n", b"1 (UID 2 FLAGS (\\Answered)", b"0", False, "applied"),
    (b"Message-ID: <a@b>\r\n\r\n", b"1 (UID 2 FLAGS (\\Answered)", b"1", False, "applied"),
    (b"Message-ID: <a@b>\r\n\r\n", b"2 (FLAGS (\\Answered)", b"0", False, "stale"),
    (b"Message-ID: <case-sensitive@sample.test>\r\n\r\n", b"2 (UID 2 FLAGS (\\Answered)", b"0", True, "applied"),
    (b"Message-ID: <a@b>\r\n\r\n", b"1 (UID 3 FLAGS (\\Answered)", b"0", False, "stale"),
    (b"Message-ID: <a@b>\r\n\r\n", b"1 (UID 2 FLAGS NIL", b"0", False, "stale"),
    (b"Message-ID: <a@b>\r\n\r\n", b'1 (UID 2 FLAGS ("invalid flag")', b"0", False, "stale"),
], ids=["valid", "duplicate", "malformed", "truncated", "at-limit", "offset", "no-uid", "same-sequence",
        "wrong-uid", "invalid-flags", "invalid-flag-atom"])
def test_final_move_fetch_captures_only_bounded_message_id_evidence(
    approval_fixture, section, prefix, origin, has_evidence, status,
):
    """Use IMAPClient's real parser and keep optional evidence private."""
    f = approval_fixture
    mailbox = f.mailboxes[0]

    def fetch_wire(uid, selectors):
        assert uid == 2 and selectors == ["FLAGS", MESSAGE_ID_FETCH]
        mailbox.fetch([uid], selectors)
        line = prefix + b" BODY[HEADER.FIELDS (MESSAGE-ID)]<%s> {%d}" % (origin, len(section))
        return [(line, section), b")"]

    mailbox.fetch_wire = fetch_wire
    with f.app.test_client() as client:
        result = preview(client, f)
        assert not mailbox.fetches
        response = approve(client, f, result, [proposals(result)[2]])
        assert response.json["items"][0]["status"] == status
        assert operation(client, f).json == response.json
        assert b"message_id" not in response.data.lower() and b"case-sensitive" not in response.data
    with f.registry._connect(read_only=True) as db:
        claims = db.execute("SELECT binding, message_id_fingerprint FROM sorting_dispatches").fetchall()
        if status == "applied":
            (binding, evidence), = claims
            assert (evidence is not None) == has_evidence
            if has_evidence:
                candidate = b"message-id: <case-sensitive@sample.test>\r\n\r\n"
                assert len(evidence) == 32 and evidence == message_id_fingerprint(db, binding, candidate)
                other, = db.execute("SELECT binding FROM index_scopes WHERE owner='bob'").fetchone()
                assert evidence != message_id_fingerprint(db, other, candidate)
                assert evidence != message_id_fingerprint(db, binding, candidate.replace(b"case", b"Case"))
                assert evidence.hex().encode() not in response.data
        else:
            assert claims == []
    assert len(mailbox.fetches) == (3 if status == "applied" else 2)


@pytest.mark.parametrize("kind", [
    "uid-less-header", "split", "quoted", "quoted-offset", "duplicate-sections", "mixed-sections",
    "mixed-offsets", "conflicting-flags", "buffered",
])
def test_final_fetch_keeps_evidence_on_its_uid_fragment(approval_fixture, kind):
    """Keep unsolicited or conflicting fragments from entering a dispatch claim."""
    f = approval_fixture
    mailbox = f.mailboxes[0]
    section = b"Message-ID: <fragment@sample.test>\r\n\r\n"
    attribute = b" BODY[HEADER.FIELDS (MESSAGE-ID)]<0> {%d}" % len(section)
    header = [(b"1 (UID 2" + attribute, section), b")"]
    quoted = header[0][0].replace(b"MESSAGE-ID", b'"Message-Id"')
    quoted_offset = quoted.replace(b"<0>", b"<1>")
    conflict = [(header[0][0], section.replace(b"fragment", b"conflict")), b")"]
    flags = b"1 (UID 2 FLAGS (\\Answered))"
    if kind == "buffered":
        mailbox.buffered_fetch.extend(header)

    def fetch_wire(uid, selectors):
        mailbox.fetch([uid], selectors)
        responses = {
            "uid-less-header": [(b"2 (" + attribute.lstrip(), section), b")", flags],
            "split": [flags, *header],
            "quoted": [flags, (quoted, section), b")"],
            "quoted-offset": [flags, (quoted_offset, section), b")"],
            "mixed-sections": [flags, *header, (quoted, section), b")"],
            "mixed-offsets": [flags, *header, (quoted_offset, section), b")"],
            "duplicate-sections": [flags, *header, *conflict],
            "conflicting-flags": [flags, b"1 (UID 2 FLAGS (\\Deleted))", *header],
            "buffered": [flags],
        }
        return responses[kind]

    mailbox.fetch_wire = fetch_wire
    with f.app.test_client() as client:
        result = preview(client, f)
        response = approve(client, f, result, [proposals(result)[2]])
        assert response.json["items"][0]["status"] == ("stale" if kind == "conflicting-flags" else "applied")
    with f.registry._connect(read_only=True) as db:
        rows = db.execute("SELECT binding, message_id_fingerprint FROM sorting_dispatches").fetchall()
        if kind == "conflicting-flags":
            assert rows == []
        else:
            (binding, evidence), = rows
            if kind in ("split", "quoted"):
                assert evidence is not None and evidence == message_id_fingerprint(db, binding, section)
            else:
                assert evidence is None


@pytest.mark.parametrize("outcome", ["NO", "BAD", "source-reset", "destination-reset", "deleted", "disconnect",
                                   "timeout", "lost-selection", "fallback-rejected", "fallback-uid-less"])
def test_only_tagged_rejection_allows_fresh_flags_only_validation(approval_fixture, outcome):
    """Retry validation only after a confirmed rejection, with fresh generations and FLAGS."""
    from imaplib import IMAP4

    f = approval_fixture
    mailbox = f.mailboxes[0]
    mailbox.message_id_section = b"Message-ID: <rejected@sample.test>\r\n\r\n"
    fetch_wire = mailbox.fetch_wire
    completed = []

    def wire_fetch(uid, selectors):
        response = fetch_wire(uid, selectors)
        if outcome == "fallback-uid-less" and selectors == ["FLAGS"]:
            return [b"2 (FLAGS (\\Answered))"]
        return response

    def complete(tag):
        assert tag == b"fixture-fetch"
        completed.append(tag)
        if len(completed) == 2:
            return ("NO" if outcome == "fallback-rejected" else "OK"), [b"FLAGS-only result"]
        if outcome == "disconnect":
            raise IMAP4.abort("synthetic disconnect")
        if outcome == "timeout":
            raise TimeoutError("synthetic timeout")
        if outcome == "source-reset":
            mailbox.generations["INBOX"] += 1
        if outcome == "destination-reset":
            mailbox.generations["INBOX/Work/B"] += 1
        if outcome == "deleted":
            mailbox.folders["INBOX"][2].flags.add(b"\\Deleted")
        if outcome == "lost-selection":
            mailbox._imap.state = "AUTH"
        return ("BAD" if outcome == "BAD" else "NO"), [b"optional section rejected"]

    mailbox.fetch_wire = wire_fetch
    mailbox._imap._get_tagged_response = complete
    with f.app.test_client() as client:
        result = preview(client, f)
        response = approve(client, f, result, [proposals(result)[2]])
        item = response.json["items"][0]
        assert approve(client, f, result, [proposals(result)[2]]).json == response.json
    if outcome in ("NO", "BAD"):
        assert item["status"] == "applied"
        assert [fields for _, _, fields in mailbox.fetches] == [
            ("FLAGS",), ("FLAGS", MESSAGE_ID_FETCH), ("FLAGS",), ("FLAGS",),
        ]
        assert mailbox.selections[:3] == [("INBOX", True), ("INBOX", False), ("INBOX", False)]
        assert mailbox.native_moves == [("INBOX", 2, "INBOX/Work/B")]
    else:
        assert item["status"] == "stale"
        assert not mailbox.native_moves
        assert len(completed) == (2 if outcome in ("deleted", "fallback-rejected", "fallback-uid-less") else 1)
        if outcome in ("source-reset", "destination-reset"):
            assert item["reason"] == outcome.replace("-reset", "_generation_changed")
    with f.registry._connect(read_only=True) as db:
        assert db.execute("SELECT message_id_fingerprint FROM sorting_dispatches").fetchall() == (
            [(None,)] if outcome in ("NO", "BAD") else []
        )


def test_v9_dispatch_survives_upgrade_without_fingerprint(approval_fixture):
    """Old claims still block another MOVE and replay their original outcome."""
    from registry_fixtures import historical_attempt, historical_preview

    f = approval_fixture
    previous = historical_preview(f)
    applied = historical_attempt(f, previous, 1, destination_uid=3)
    with f.registry._connect() as db:
        original, = db.execute("SELECT * FROM sorting_dispatches").fetchall()
        db.execute("ALTER TABLE sorting_dispatches DROP COLUMN message_id_fingerprint")
        db.execute("PRAGMA user_version=9")
    f.registry.check_schema()
    f.registry.check_schema()
    with f.registry._connect(read_only=True) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (10,)
        assert db.execute("SELECT * FROM sorting_dispatches").fetchall() == [original]
        assert original[-1] is None
    with f.app.test_client() as client:
        assert approve(client, f, previous, [proposals(previous)[1]]).json == applied
        newer = preview(client, f)
        assert approve(client, f, newer, [proposals(newer)[1]], "fresh-key").json["code"] == "already_dispatched"
    assert len(f.mailboxes[0].native_moves) == 1


def test_existing_registry_migrates_in_place(tmp_path):
    registry = AccountRegistry(tmp_path / "registry.sqlite")
    config = tmp_path / "settings.yaml"
    config.write_text("host: imap.example.test\nusername: sample\n")
    account = registry.bootstrap("alice", "Work", config)
    token = registry.issue_token("alice")
    session = registry.start_session(token)
    # Represent the pre-upgrade schema while preserving owner, credential and session rows.
    with registry._connect() as db:
        db.execute("DROP TABLE automatic_previews")
        db.execute("DROP TABLE account_automation")
        for table in (
            "sorting_dispatches", "sorting_items", "sorting_operations",
            "sorting_proposals", "sorting_previews",
        ):
            db.execute(f"DROP TABLE {table}")
        db.execute("DROP TABLE account_imap_configuration")
        db.execute("DROP TABLE imap_revision_key")
        db.execute("DROP TABLE legacy_imap_bindings")
        db.execute("DROP TABLE sorting_binding_aliases")
        db.execute("DROP TABLE sorting_binding_checks")
        db.execute("DROP TABLE account_yaml_imports")
        db.execute("PRAGMA user_version = 0")

    create_app(registry.path)
    create_app(registry.path)
    assert registry.list_accounts("alice") == [account]
    assert registry.owner_for_token(token) == registry.owner_for_session(session) == "alice"
    with sqlite3.connect(registry.path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 10
        assert db.execute("SELECT COUNT(*) FROM sorting_dispatches").fetchone()[0] == 0


@pytest.fixture
def approval_url(approval_fixture, monkeypatch):
    """Serve the real approval API over loopback with only fixture providers."""
    monkeypatch.delenv("ISH_ACCOUNT_HOSTS", raising=False)
    server = make_server("127.0.0.1", 0, approval_fixture.app, threaded=True)
    thread = Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def test_cli_confirms_cancels_and_recovers_over_http(approval_fixture, approval_url):
    fixture = approval_fixture
    source = str(Path(__file__).resolve().parents[1] / "src")
    env = {
        **os.environ,
        "ISH_ACCOUNT_API_URL": approval_url,
        "ISH_ACCOUNT_TOKEN": fixture.tokens[0],
        "PYTHONPATH": os.pathsep.join(filter(None, (source, os.environ.get("PYTHONPATH")))),
    }

    def run(*args, answer=""):
        return subprocess.run(
            [sys.executable, "-m", "ish", "accounts", *args],
            env=env, input=answer, capture_output=True, text=True, timeout=30,
        )

    account = fixture.accounts[0].id
    shown = run("preview", account)
    assert shown.returncode == 0
    data = json.loads(shown.stdout)
    selection = proposals(data)
    args = ("apply", account, data["preview_id"], selection[1], "--idempotency-key", "cli-key")
    cancelled = run(*args, answer="no\n")
    assert cancelled.returncode == 1 and "Cancelled." in cancelled.stderr
    assert '"INBOX" UID 1 → "INBOX/Work/A"' in cancelled.stderr
    assert not fixture.mailboxes[0].native_moves
    row_ref = next(item["row_ref"] for item in data["decisions"] if item["uid"] == 3)
    file_args = ("file", account, data["preview_id"], "INBOX/Work/A", row_ref, "--idempotency-key", "cli-file")
    cancelled_file = run(*file_args, answer="no\n")
    assert cancelled_file.returncode == 1 and "future training" in cancelled_file.stderr
    assert '"INBOX" UID 3 → "INBOX/Work/A"' in cancelled_file.stderr
    assert not fixture.mailboxes[0].native_moves

    with dry_run_environment():
        blocked = run(*args[:-1], "dry-run-key", answer="yes\n")
        assert blocked.returncode == 1
        assert "Dry-run mode blocked the remaining moves." in blocked.stderr
        assert json.loads(blocked.stdout)["items"][0]["reason"] == "dry_run_enabled"
        assert not fixture.mailboxes[0].native_moves

    applied = run(*args, answer="yes\n")
    assert applied.returncode == 0
    assert "Operation ID: cli-key" in applied.stderr
    assert json.loads(applied.stdout)["items"][0]["status"] == "applied"
    recovered = run("operation", account, "cli-key")
    assert recovered.returncode == 0 and json.loads(recovered.stdout) == json.loads(applied.stdout)
    assert len(fixture.mailboxes[0].native_moves) == 1
    filed = run(*file_args, answer="yes\n")
    assert filed.returncode == 0 and json.loads(filed.stdout)["items"][0]["status"] == "applied"
    assert fixture.mailboxes[0].native_moves[-1] == ("INBOX", 3, "INBOX/Work/A")


@pytest.mark.skipif(os.environ.get("ISH_TEST_BROWSER") != "1", reason="opt-in Chromium regression")
def test_picker_confirms_model_free_filing_across_widths(approval_fixture, approval_url, monkeypatch):
    """Keep the original suggestion distinct and confirm filing with or without a model."""
    import numpy as np
    from playwright.sync_api import expect, sync_playwright
    from sklearn.ensemble import RandomForestClassifier

    def predict_proba(model, vectors):
        """Keep Invoice confident and Memo below the probability threshold."""
        assert model.classes_.tolist() == ["INBOX/Work/A", "INBOX/Work/B"]
        return np.array([[0.90, 0.10] if vector[0] == 0 else [0.53, 0.47] for vector in vectors])

    monkeypatch.setattr(RandomForestClassifier, "predict_proba", predict_proba)

    f = approval_fixture
    mailbox = f.mailboxes[0]
    target = "INBOX/Work/B"
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=os.environ.get("ISH_TEST_BROWSER_EXECUTABLE"))
        page = browser.new_page(viewport={"width": 320, "height": 720})
        page.goto(approval_url)
        page.get_by_label("Account credential").fill(f.tokens[0])
        page.get_by_role("button", name="Sign in").click()
        picker = page.get_by_label("Select an account")
        picker.select_option(f.accounts[0].id)
        preview_button = page.get_by_role("button", name="Preview sorting")
        preview_button.click()
        invoice = page.locator("#preview-results > li").filter(has_text="Invoice")
        confidence = invoice.locator(".row-score strong").inner_text()
        assert confidence.endswith("%")
        memo = page.locator("#preview-results > li").filter(has_text="Memo")
        expected = ["INBOX/Work/A · 53%", "INBOX/Work/B · 47%"]
        suggestions = memo.locator(".row-destination").get_by_role("list", name="Advisory suggestions")
        expect(suggestions.get_by_role("listitem")).to_have_text(expected)
        expect(memo.locator(".skip-reason")).to_have_text("Low confidence")
        memo.get_by_role("button", name="Details for Memo").click()
        expect(memo.locator(".row-details").get_by_role("listitem")).to_have_text(expected)
        memo.get_by_role("checkbox").check()
        invoice.get_by_role("checkbox").check()
        expect(page.get_by_role("button", name="Review selected moves")).to_be_disabled()
        file_button = page.get_by_role("button", name="File in…")
        file_button.click()
        dialog = page.get_by_role("dialog")
        folder = dialog.get_by_label("File selected messages in")
        expect(folder).to_have_value("")
        expect(dialog.get_by_role("button", name="Confirm and file")).to_be_disabled()
        folder.select_option(target)
        expect(dialog.locator(".confirm-destination")).to_have_text([f"INBOX → {target}"] * 2)
        advisory = dialog.get_by_role("list", name="Advisory suggestions")
        expect(advisory.get_by_role("listitem")).to_have_text(expected)
        expect(dialog).to_contain_text("Suggestion reason: Low confidence")
        expect(dialog).to_contain_text("Suggested folder: INBOX/Work/A")
        expect(dialog).to_contain_text(f"Suggestion confidence: {confidence}")
        expect(dialog).to_contain_text("Suggestion reason: Confident")
        confirm = dialog.get_by_role("button", name="Confirm and file")
        expect(confirm).to_be_in_viewport(ratio=1)
        for width in (790, 1366):
            page.set_viewport_size({"width": width, "height": 720})
            expect(advisory.get_by_role("listitem")).to_have_text(expected)
            assert dialog.evaluate("node => node.scrollWidth === node.clientWidth")
        page.set_viewport_size({"width": 720, "height": 320})
        review_list = dialog.locator("#confirm-list")
        review_list.scroll_into_view_if_needed()
        assert review_list.evaluate(
            "list => list.clientHeight >= 5 * parseFloat(getComputedStyle(document.documentElement).fontSize)"
        )
        memo_heading = review_list.get_by_role("heading", name="Memo")
        memo_heading.scroll_into_view_if_needed()
        expect(memo_heading).to_be_in_viewport()
        confirm.scroll_into_view_if_needed()
        expect(confirm).to_be_in_viewport(ratio=1)
        confirm.click()
        expect(page.locator("#move-results")).to_contain_text("Moved")
        first_moves = mailbox.native_moves.copy()
        assert len(first_moves) == 2 and set(first_moves) == {("INBOX", 1, target), ("INBOX", 2, target)}
        with f.registry._connect() as db:
            db.execute("DELETE FROM account_training_models")
        page.get_by_role("button", name="Refresh preview").click()
        expect(page.locator("#preview-status")).to_contain_text("Predictions unavailable")
        row = page.locator("#preview-results > li").filter(has_text="Already read")
        row.get_by_role("checkbox").check()
        expect(row).to_contain_text("Not scored")
        expect(page.get_by_role("button", name="Review selected moves")).to_be_disabled()
        for width in (320, 790, 1366):
            page.set_viewport_size({"width": width, "height": 720})
            expect(file_button).to_be_in_viewport()
            file_button.click()
            dialog = page.get_by_role("dialog")
            expect(dialog).to_contain_text("future training")
            confirm = dialog.get_by_role("button", name="Confirm and file")
            expect(confirm).to_be_disabled()
            dialog.get_by_label("File selected messages in").select_option(target)
            expect(dialog).to_contain_text(f"INBOX → {target}")
            expect(confirm).to_be_enabled()
            assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
            assert dialog.evaluate("node => node.scrollWidth === node.clientWidth")
            dialog.get_by_role("button", name="Cancel").click()
            assert mailbox.native_moves == first_moves
        picker.select_option("")
        expect(file_button).to_be_hidden()
        picker.select_option(f.accounts[0].id)
        page.get_by_role("button", name="Preview sorting").click()
        expect(file_button).to_be_disabled()
        row.get_by_role("checkbox").check()
        file_button.click()
        page.get_by_label("File selected messages in").select_option(target)
        page.get_by_role("button", name="Confirm and file").click()
        expect(page.locator("#move-results")).to_contain_text("Moved")
        assert mailbox.native_moves == first_moves + [("INBOX", 3, target)]
        browser.close()


@pytest.mark.skipif(os.environ.get("ISH_TEST_BROWSER") != "1", reason="opt-in Chromium regression")
def test_picker_confirms_cancels_and_recovers_approved_move(approval_fixture, approval_url):
    from playwright.sync_api import expect, sync_playwright

    fixture = approval_fixture
    account = fixture.accounts[0].id
    mailbox = fixture.mailboxes[0]
    mailbox.folders["INBOX"][1].body = '<img src="https://tracking.example.test/pixel"> literal preview text'
    mailbox.generations["INBOX"] += 1
    prepare_model(fixture, 0, source_only=True)
    snapshot = deepcopy(mailbox.folders)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=os.environ.get("ISH_TEST_BROWSER_EXECUTABLE"))
        page = browser.new_page(viewport={"width": 320, "height": 720})
        page.goto(approval_url)
        page.get_by_label("Account credential").fill(fixture.tokens[0])
        page.get_by_role("button", name="Sign in").click()
        picker = page.get_by_label("Select an account")
        picker.select_option(account)
        page.get_by_role("button", name="Preview sorting").click()
        checkbox = page.get_by_role(
            "checkbox", name="Select Invoice by private@example.test from INBOX to INBOX/Work/A",
        )
        checkbox.check()
        invoice = page.locator("#preview-results li").filter(has_text="Invoice")
        expect(invoice.locator(".row-sender")).to_have_text("private@example.test")
        first_seen = invoice.locator("time")
        expect(first_seen).to_be_visible()
        expect(invoice.locator(".row-time-label")).to_have_text("First seen")
        first_seen_label = first_seen.get_attribute("aria-label")
        assert first_seen_label.startswith("First seen ")
        first_seen_details = "First seen: " + first_seen_label.removeprefix("First seen ")
        details = invoice.locator(".row-details")
        expect(details).to_be_hidden()
        invoice.get_by_role("button", name="Details for Invoice").click()
        expect(details.get_by_text(first_seen_details, exact=True)).to_be_visible()
        expect(details.get_by_text(mailbox.folders["INBOX"][1].body, exact=False)).to_be_visible()
        expect(invoice.locator("img")).to_have_count(0)
        identifiers = invoice.get_by_text(f"UID 1 · UIDVALIDITY {mailbox.generations['INBOX']}", exact=True)
        expect(identifiers).to_have_count(1)
        expect(identifiers).to_be_hidden()
        invoice.get_by_text("IMAP details").click()
        expect(identifiers).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
        assert mailbox.folders == snapshot
        assert not fixture.mailboxes[0].native_moves
        review = page.get_by_role("button", name="Review selected moves")
        review.click()
        dialog = page.get_by_role("dialog")
        expect(dialog).to_contain_text("Move 1 selected message(s) in Work?")
        confirm = dialog.get_by_role("button", name="Confirm and move")
        expect(confirm).to_be_enabled()
        expect(confirm).to_have_accessible_description("")
        expect(dialog).to_contain_text("Invoice")
        expect(dialog.get_by_text(first_seen_details, exact=True)).to_be_visible()
        expect(dialog).to_contain_text("INBOX → INBOX/Work/A")
        expect(dialog.get_by_text("Memo", exact=True)).to_have_count(0)
        assert dialog.evaluate("node => node.scrollWidth === node.clientWidth")
        dialog.get_by_text("Show excerpt").click()
        expect(dialog.get_by_text(mailbox.folders["INBOX"][1].body, exact=False)).to_be_visible()
        assert mailbox.folders == snapshot
        assert page.evaluate("localStorage.length + sessionStorage.length") == 0
        dialog.get_by_role("button", name="Cancel").click()
        expect(dialog).to_be_hidden()
        expect(page.locator("#confirm-list")).to_be_empty()
        expect(checkbox).to_be_checked()
        assert not fixture.mailboxes[0].native_moves
        review.click()
        page.keyboard.press("Escape")
        expect(dialog).to_be_hidden()
        expect(page.locator("#confirm-list")).to_be_empty()

        with dry_run_environment():
            review.click()
            dialog.get_by_role("button", name="Confirm and move").click()
            expect(page.locator("#move-status")).to_contain_text("Dry-run mode blocked the remaining moves.")
            assert not fixture.mailboxes[0].native_moves

        page.get_by_role("button", name="Refresh preview").click()
        checkbox.check()
        review.click()
        # Forward the request to the server, then drop the response to the page.
        def lose_response(route):
            response = route.fetch()
            assert response.status == 200
            route.abort()

        page.route("**/previews/*/apply", lose_response)
        dialog.get_by_role("button", name="Confirm and move").click()
        expect(page.locator("#move-status")).to_contain_text("response was interrupted")
        assert len(fixture.mailboxes[0].native_moves) == 1

        page.reload()
        picker.select_option(account)
        with page.expect_response(lambda response: "/operations/" in response.url) as recovered:
            page.get_by_role("button", name="Check move status").click()
        operation = recovered.value.json()
        assert all("review" not in item for item in operation["items"])
        assert [(item["uid"], item["destination"]) for item in operation["items"]] == [(1, "INBOX/Work/A")]
        for text in ("private@example.test", "Invoice", "literal preview text"):
            assert text not in recovered.value.text()
        expect(page.locator("#move-results")).to_contain_text("INBOX UID 1 → INBOX/Work/A — Moved")
        expect(page.locator("#move-results")).not_to_contain_text("literal preview text")
        assert page.evaluate("Object.values(sessionStorage).every(value => !value.includes('Invoice'))")
        assert len(fixture.mailboxes[0].native_moves) == 1
        browser.close()


@pytest.mark.skipif(os.environ.get("ISH_TEST_BROWSER") != "1", reason="opt-in Chromium regression")
def test_picker_filters_and_reviews_across_inbox_layouts(approval_fixture, approval_url):
    """Keep row details independent of move selection at desktop, tablet and phone widths."""
    from playwright.sync_api import expect, sync_playwright

    fixture = approval_fixture
    mailbox = fixture.mailboxes[0]
    source = mailbox.folders["INBOX"]
    source[1].subject = "Invoice from the station"
    source[1].from_addr = "Nordic Rail <tickets@rail.example.test>"
    source[1].body = "Your return journey is booked. The train departs from platform 8."
    source[9] = source.pop(1)
    source[2].subject = "Memo about the library"
    source[2].from_addr = "City Library <news@library.example.test>"
    source[2].body = "Join us on Saturday for a book swap and a short talk on local history."
    long_address = "dispatch@" + "long-subdomain." * 7 + "example.test"
    destination = "INBOX/Work/" + "QuarterlyStatements" * 6
    mailbox.folders[destination] = mailbox.folders.pop("INBOX/Work/B")
    mailbox.generations[destination] = mailbox.generations.pop("INBOX/Work/B")
    source[2].from_addr = f"City Library <{long_address}>"
    for uid, subject, sender, excerpt in (
        (4, "Invoice for December supplies", "North Supply <orders@supply.example.test>",
         "We received your monthly payment. Your next invoice is due in January."),
        (5, "Ambiguous lunch invitation", "Alex Lind <alex@friends.example.test>",
         "I will be in town on Thursday. Do you have time for lunch?"),
        (6, "Invoice for the return journey", "Nordic Rail <tickets@rail.example.test>",
         "We reserved a window seat on the 17:20 train. You can change your seat."),
        (7, "Invoice for our winter workshop", "Studio North <team@studio.example.test>",
         "The design workshop opens on Wednesday. Please confirm your travel dates."),
        (8, "Memo with the weekend forecast", "City Library <news@library.example.test>",
         "Thanks for your RSVP. Bring a jacket for the outdoor session."),
    ):
        source[uid] = message(subject)
        source[uid].from_addr = sender
        source[uid].body = excerpt
    mailbox.generations["INBOX"] += 1
    prepare_model(fixture, 0, include_ambiguous=False, source_only=True)
    settings(fixture, 0, dry_run=True)
    snapshot = deepcopy(mailbox.folders)
    screenshot_dir = os.environ.get("ISH_TEST_SCREENSHOTS")

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=os.environ.get("ISH_TEST_BROWSER_EXECUTABLE"))
        page = browser.new_page(viewport={"width": 1366, "height": 860}, locale="en-GB", timezone_id="Europe/Stockholm")
        page.goto(approval_url)
        page.get_by_label("Account credential").fill(fixture.tokens[0])
        page.get_by_role("button", name="Sign in").click()
        page.get_by_label("Select an account").select_option(fixture.accounts[0].id)
        page.get_by_role("button", name="Preview sorting").click()
        rows = page.locator("#preview-results > li")
        invoice = rows.filter(has_text=source[9].subject)
        memo = rows.filter(has_text=source[2].subject)
        skipped = rows.filter(has_text=source[5].subject)
        all_messages = page.get_by_role("button", name="All (8)")
        proposed = page.get_by_role("button", name="Proposed (6)")
        skips = page.get_by_role("button", name="Skipped (2)")
        count = page.locator("#selected-count")
        review = page.get_by_role("button", name="Review selected moves")
        expect(all_messages).to_have_attribute("aria-pressed", "true")
        expect(skipped.get_by_role("checkbox")).to_be_enabled()
        expect(skipped.get_by_text("Waiting for a verified embedding")).to_be_visible()
        expect(invoice.locator("meter")).to_have_count(1)
        expect(review).to_be_disabled()
        toggle = memo.get_by_role("button", name=f"Details for {source[2].subject}")
        toggle.focus()
        page.keyboard.press("Enter")
        expect(toggle).to_be_focused()
        expect(toggle).to_have_attribute("aria-expanded", "true")
        expect(memo.get_by_text(source[2].from_addr, exact=True)).to_be_visible()
        expect(memo.get_by_text(destination, exact=True)).to_be_visible()
        expect(memo.get_by_text(f"Move to {destination}", exact=True)).to_be_visible()
        expect(count).to_have_text("0 selected")
        page.keyboard.press("Space")
        expect(toggle).to_have_attribute("aria-expanded", "false")
        invoice.get_by_role("checkbox").focus()
        page.keyboard.press("Space")
        memo.get_by_role("checkbox").check()

        for width, layout_columns in ((1366, 7), (790, 5), (390, 3), (320, 3)):
            page.set_viewport_size({"width": width, "height": 860})
            all_messages.click()
            page.evaluate("window.scrollTo(0, 0)")
            assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
            columns = rows.first.locator(".inbox-line").evaluate(
                "row => getComputedStyle(row).gridTemplateColumns.split(' ').length"
            )
            assert columns == layout_columns
            expect(page.locator(".inbox-head")).to_be_visible(visible=width == 1366)
            expect(review).to_be_in_viewport(ratio=1)
            expect(page.get_by_role("button", name="Clear selection")).to_be_in_viewport(ratio=1)
            expect(count).to_have_text("2 selected")
            expect(invoice.get_by_role("checkbox")).to_be_checked()
            if screenshot_dir:
                page.screenshot(path=Path(screenshot_dir) / f"inbox-{width}.png", animations="disabled")
            proposed.click()
            expect(skipped).to_be_hidden()
            expect(proposed).to_have_attribute("aria-pressed", "true")
            skips.click()
            expect(invoice).to_be_hidden()
            expect(memo).to_be_hidden()
            expect(skips).to_have_attribute("aria-pressed", "true")
            expect(count).to_have_text("2 selected")
            review.click()
            dialog = page.get_by_role("dialog")
            expect(dialog).to_contain_text("Review 2 selected suggestion(s) in Work.")
            expect(dialog).to_contain_text("Dry-run mode blocks moves.")
            expect(dialog.locator("#confirm-list > li")).to_have_count(2)
            expect(dialog).to_contain_text(source[2].subject)
            expect(dialog).to_contain_text(destination)
            expect(dialog).to_contain_text(source[2].from_addr)
            confirm = dialog.get_by_role("button", name="Confirm and move")
            expect(confirm).to_be_disabled()
            expect(confirm).to_have_accessible_description(
                "Dry-run mode blocks moves. You can still review these suggestions.",
            )
            expect(confirm).to_be_in_viewport(ratio=1)
            assert dialog.evaluate("node => node.scrollWidth === node.clientWidth")
            if screenshot_dir and width == 320:
                page.screenshot(path=Path(screenshot_dir) / "confirmation-320.png", animations="disabled")
            dialog.get_by_role("button", name="Cancel").click()
            expect(review).to_be_focused()
            expect(count).to_have_text("2 selected")
            expect(page.locator("#confirm-list")).to_be_empty()
            assert mailbox.folders == snapshot

        page.emulate_media(color_scheme="dark")
        all_messages.click()
        if screenshot_dir:
            page.screenshot(path=Path(screenshot_dir) / "inbox-320-dark.png", animations="disabled")
        skips.click()
        page.get_by_role("button", name="Clear selection").click()
        expect(skips).to_be_focused()
        expect(count).to_have_text("0 selected")
        all_messages.click()
        expect(invoice.get_by_role("checkbox")).not_to_be_checked()
        expect(memo.get_by_role("checkbox")).not_to_be_checked()
        invoice.get_by_role("checkbox").check()
        page.get_by_role("button", name="Refresh preview").click()
        expect(all_messages).to_have_attribute("aria-pressed", "true")
        expect(count).to_have_text("0 selected")
        expect(invoice.get_by_role("checkbox")).not_to_be_checked()

        invoice.get_by_role("checkbox").check()
        page.get_by_role("button", name="Account details").click()
        expect(page.get_by_label("IMAP host")).to_be_focused()
        page.get_by_label("New IMAP password").fill("synthetic-browser-password")
        save_requests = []
        page.route("**/imap", lambda route: save_requests.append(route))
        page.get_by_role("button", name="Save IMAP settings").click()
        expect(page.get_by_role("button", name="Back to Preview")).to_be_disabled()
        expect(page.get_by_role("button", name="Account details")).to_be_disabled()
        expect(page.get_by_role("button", name="Cancel IMAP edits")).to_be_disabled()
        assert len(save_requests) == 1
        save_requests[0].continue_()
        page.unroute("**/imap")
        expect(page.locator("#preview-status")).to_have_text("Settings changed. Run a new preview.")
        expect(rows).to_have_count(0)
        expect(count).to_have_text("0 selected")
        fixture.apply.assert_not_called()
        page.get_by_role("button", name="Back to Preview").click()
        page.get_by_role("button", name="Preview sorting").click()
        invoice_box = invoice.get_by_role("checkbox")
        memo_box = memo.get_by_role("checkbox")
        invoice_box.check()
        memo_box.check()
        skips.click()
        review.click()
        dialog = page.get_by_role("dialog")
        expect(dialog.locator("#confirm-list > li")).to_have_count(2)
        confirm = dialog.get_by_role("button", name="Confirm and move")
        expect(confirm).to_be_disabled()
        confirm.dispatch_event("click")
        expect(dialog).to_be_visible()
        assert page.evaluate("sessionStorage.length") == 0
        fixture.apply.assert_not_called()
        assert mailbox.folders == snapshot
        browser.close()


@pytest.mark.skipif(os.environ.get("ISH_TEST_BROWSER") != "1", reason="opt-in Chromium regression")
def test_picker_returns_to_current_preview_from_account_details(approval_fixture, approval_url):
    """Keep long Preview pages and discard private edits through the shared navigation."""
    from playwright.sync_api import expect, sync_playwright

    fixture = approval_fixture
    source = fixture.mailboxes[0].folders["INBOX"]
    for uid in range(10, 78):
        source[uid] = message(f"Invoice number {uid}")
    prepare_model(fixture, 0, include_ambiguous=False, source_only=True)
    settings(fixture, 0, dry_run=True)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=os.environ.get("ISH_TEST_BROWSER_EXECUTABLE"))
        page = browser.new_page(viewport={"width": 390, "height": 730})
        requests = []
        page.on("request", lambda request: requests.append(request.url))
        page.goto(approval_url)
        page.get_by_label("Account credential").fill(fixture.tokens[0])
        page.get_by_role("button", name="Sign in").click()
        page.get_by_label("Select an account").select_option(fixture.accounts[0].id)
        page.get_by_role("button", name="Preview sorting").click()
        previous = page.get_by_role("button", name="Previous page")
        page.get_by_role("button", name="Next page").click()
        expect(previous).to_be_enabled()

        proposed = page.get_by_role("button", name="Proposed", exact=False)
        proposed.click()
        rows = page.locator("#preview-results > li:visible")
        expect(rows.nth(19)).to_be_visible()
        box = rows.nth(17).get_by_role("checkbox")
        box.check()
        edit = page.get_by_role("button", name="Account details")
        back = page.get_by_role("button", name="Back to Preview")
        host = page.get_by_label("IMAP host")
        password = page.get_by_label("New IMAP password")
        dialog = page.get_by_role("dialog", name="Discard unsaved IMAP edits?")
        direct = page.locator("#preview-report")
        expect(direct).to_be_visible()
        assert not any(url.endswith("/training/report") for url in requests)
        start = len(requests)
        box.focus()
        scroll = page.evaluate("window.scrollY")
        direct.evaluate("(button) => button.click()")
        expect(page.locator("#model-report")).to_contain_text("Offline holdout evaluation")
        expect(page.locator("#leave-report")).to_be_focused()
        page.keyboard.press("Enter")
        expect(previous).to_be_enabled()
        expect(proposed).to_have_attribute("aria-pressed", "true")
        expect(box).to_be_checked()
        expect(box).to_be_focused()
        assert page.evaluate("window.scrollY") == scroll
        assert all(url.endswith("/training/report") for url in requests[start:])
        start = len(requests)

        for width, exit_button in (
            (390, back),
            (768, edit),
            (1440, page.get_by_role("button", name="Cancel IMAP edits")),
        ):
            page.set_viewport_size({"width": width, "height": 730})
            box.scroll_into_view_if_needed()
            box.focus()
            scroll = page.evaluate("window.scrollY")
            assert scroll > 0
            # Activate the toggle without the test driver scrolling it into view first.
            edit.evaluate("(button) => button.click()")
            expect(edit).to_have_attribute("aria-expanded", "true")
            expect(back).to_be_in_viewport()
            expect(host).to_be_focused()
            expect(rows).to_have_count(0)
            train = page.get_by_role("button", name="Retrain now")
            feedback = page.locator("#training-status")
            report = page.locator("#model-report")
            view = page.locator("#view-report")
            expect(report).to_be_hidden()
            view.click()
            expect(report).to_contain_text("Offline holdout evaluation")
            expect(report).to_contain_text("Precision")
            expect(report).to_contain_text("Coverage")
            expect(report.locator("summary").first).to_be_visible()
            page.get_by_role("button", name="Back to Account details").click()
            expect(view).to_be_focused()
            if width == 390:
                expect(train).to_be_enabled()
            else:
                expect(feedback).to_contain_text("Waiting for the indexer")
                expect(train).to_be_disabled()
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            dry_run = page.get_by_label("Dry-run mode")
            if width == 768:
                dry_run.uncheck()
            else:
                password.fill("synthetic-draft")
            expect(train).to_be_disabled()
            expect(report).to_be_hidden()
            expect(view).to_be_disabled()
            expect(page.locator("#training-edits")).to_be_visible()
            if width == 390:
                password.fill("")
                train.click()
                expect(feedback).to_contain_text("Waiting for the indexer")
                expect(train).to_be_disabled()
                password.fill("synthetic-draft")
            exit_button.click()
            expect(dialog).to_be_visible()
            cancel = dialog.get_by_role("button", name="Cancel")
            expect(cancel).to_be_focused()
            cancel.click()
            if width == 768:
                expect(dry_run).not_to_be_checked()
            else:
                expect(password).to_have_value("synthetic-draft")
            exit_button.click()
            dialog.get_by_role("button", name="Discard edits").click()

            expect(password).to_have_value("")
            expect(edit).to_have_attribute("aria-expanded", "false")
            expect(previous).to_be_enabled()
            expect(proposed).to_have_attribute("aria-pressed", "true")
            expect(page.locator("#selected-count")).to_have_text("1 selected")
            expect(box).to_be_checked()
            expect(box).to_be_focused()
            expect(box).to_be_in_viewport()
            assert page.evaluate("window.scrollY") == scroll
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")

        page.evaluate("window.scrollTo(0, 0)")
        edit.click()
        expect(host).to_be_focused()
        expect(feedback).to_contain_text("Waiting for the indexer")

        def completed(route):
            """Supply one terminal assessment without replacing the open Preview's model."""
            result = route.fetch().json()
            result.update(status="published", finished_at=time.time(), assessment={
                "Work": dict(reason=None, eligible=20, groups=14, missing_vectors=0),
                "New folder": dict(reason="insufficient_messages", eligible=2, groups=2, missing_vectors=3),
            })
            route.fulfill(json=result)

        page.route("**/training", completed)
        page.get_by_role("button", name="Refresh status").click()
        expect(feedback).to_contain_text("Refresh Preview")
        expect(page.locator("#training-folders dt")).to_have_text(["Work", "New folder"])
        expect(page.locator("#training-folders dd")).to_contain_text(["Included", "Deferred (insufficient messages)"])
        expect(train).to_be_enabled()
        back.click()
        expect(dialog).to_be_hidden()
        expect(box).to_be_focused()
        expect(box).to_be_in_viewport()
        assert len([url for url in requests[start:] if url.endswith("/imap")]) == 4
        assert not any("/sorting-preview" in url for url in requests[start:])

        page.get_by_role("button", name="Review selected moves").click()
        confirmation = page.get_by_role("dialog", name="Confirm selected moves")
        expect(confirmation.get_by_role("button", name="Confirm and move")).to_be_disabled()
        confirmation.get_by_role("button", name="Cancel").click()
        fixture.apply.assert_not_called()
        browser.close()


@pytest.mark.skipif(os.environ.get("ISH_TEST_BROWSER") != "1", reason="opt-in Chromium regression")
def test_model_report_comparison(approval_fixture, approval_url):
    """Compare sixteen folders from Preview without discovery or an approval."""
    from playwright.sync_api import expect, sync_playwright

    fixture = approval_fixture
    path = fixture.root / "legacy-report.yaml"
    path.write_bytes((fixture.root / "bob" / "settings.yaml").read_bytes())
    legacy = fixture.registry.bootstrap("alice", "Legacy", path)
    names = ["Accounts", "Banking", "Bookings", "Family", "Health", "Invoices", "Newsletters",
             "Orders", "Receipts", "Travel", "Work/Clients/Research and development/Archive",
             "Work/Engineering", "Work/InternationalOperationsAndTechnicalDocumentation",
             "Work/Projects", "Work/Reports", "Work/Updates"]

    def sample(route):
        """Use a real scoped revision and synthetic metrics for responsive layout checks."""
        result = route.fetch().json()
        rows = {}
        for i, name in enumerate(names):
            n = 30 + 5 * i
            hits = n - i % 4
            rows[name] = dict(fit=n * 3, held_out=n, predicted=n, correct=hits,
                              precision=hits / n, recall=hits / n,
                              confidence=dict(accepted=n - 10, correct=hits - 10, errors=n - hits,
                                              precision=(hits - 10) / (n - 10), coverage=(n - 10) / n,
                                              correct_share=(hits - 10) / n))
        rows["Accounts"].update(base_fit=90, indexed_supplements=0)
        rows["Bookings"] = dict(reason="insufficient_messages", eligible=4, groups=4, missing_vectors=2)
        rows["Family"].update(precision=None, predicted=0, correct=0, recall=0, confidence=dict(
            accepted=0, correct=0, errors=0, precision=None, coverage=0, correct_share=0))
        rows["Work/Projects"].update(predicted=140, precision=94 / 140)
        result.update(folders=rows, accuracy=976 / 1040, fit=3120, held_out=1040, published_at=1778070600,
                      eligible_by_source=dict(observed=4164),
                      confidence=dict(precision=836 / 855, coverage=855 / 1040, accepted=855, correct=836,
                                      errors=19, probability=.55, gap=.15, correct_share=836 / 1040))
        if old_model:
            result.pop("confidence")
            for row in rows.values():
                row.pop("confidence", None)
        route.fulfill(json=result)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=os.environ.get("ISH_TEST_BROWSER_EXECUTABLE"))
        page = browser.new_page()
        old_model = False
        page.route("**/training/report", sample)
        requests = []
        page.on("request", lambda request: requests.append(request.url))
        page.goto(approval_url)
        page.get_by_label("Account credential").fill(fixture.tokens[0])
        page.get_by_role("button", name="Sign in").click()
        account = page.get_by_label("Select an account")
        account.select_option(fixture.accounts[0].id)
        view = page.locator("#preview-report")
        report = page.locator("#model-report")
        expect(view).to_be_visible()
        view.press("Enter")
        rows = report.locator("tbody tr")
        expect(rows).to_have_count(16)
        expect(report).to_contain_text("Deferred")
        expect(report).to_contain_text("Below 98% goal")
        expect(report).to_contain_text("Meets 60% goal")
        assert not any(url.endswith(("/folders", "/sorting-preview")) for url in requests)
        for width, scheme in ((1366, "light"), (768, "dark"), (390, "light"), (320, "dark")):
            page.set_viewport_size({"width": width, "height": 900})
            page.emulate_media(color_scheme=scheme)
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            expect(rows.first.locator("td span").first).to_be_visible(visible=width < 850)
            page.evaluate("document.activeElement.blur()")
            if directory := os.environ.get("ISH_TEST_SCREENSHOTS"):
                page.screenshot(path=Path(directory) / f"report-{width}-{scheme}.png")
            if width == 1366:
                precision = report.get_by_role("button", name="Precision", exact=True)
                precision.press("Enter")
                expect(rows.first).to_contain_text("Work/Projects")
                precision.press("Enter")
                expect(rows.first).to_contain_text("Accounts")
                expect(rows.last).to_contain_text("Family")
                report.get_by_role("button", name="Folder", exact=True).press("Enter")
            else:
                sort = report.get_by_label("Sort folders by")
                sort.select_option(label="Fit")
                report.get_by_role("button", name="Ascending", exact=False).press("Enter")
                expect(rows.first).to_contain_text("Work/Updates")
                expect(rows.last).to_contain_text("Bookings")
                sort.select_option(label="Folder")
            expect(rows.first).to_contain_text("Accounts")
        report.locator("tbody summary").first.press("Enter")
        expect(rows.first).to_contain_text("30 predicted here")
        expect(rows.first).to_contain_text("0 indexed and Unavailable retained supplements")
        page.locator("#leave-report").click()
        expect(view).to_be_focused()
        old_model = True
        view.click()
        expect(report.locator(".no-estimate")).to_have_count(2)
        expect(rows.nth(3)).to_contain_text("45 missed by top choice")
        expect(rows.nth(2)).to_contain_text("Deferred")
        report.locator("tbody summary").nth(12).click()
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        if directory:
            page.screenshot(path=Path(directory) / "report-legacy-320.png", full_page=True)
        page.locator("#leave-report").click()
        # Simulate a late response from a fetch implementation ignoring cancellation.
        page.evaluate("""() => {
          const fetch = window.fetch;
          window.fetch = (...args) => {
            if (!String(args[0]).endsWith("/training/report")) return fetch(...args);
            window.fetch = fetch;
            return new Promise(resolve => { window.finishReport = resolve; });
          };
        }""")
        view.click()
        expect(report).to_contain_text("Reading model report")
        account.select_option(legacy.id)
        page.evaluate('() => window.finishReport(new Response("{}"))')
        expect(report).to_be_hidden()
        expect(page.locator("#report-content")).to_be_empty()
        expect(view).to_be_hidden()
        browser.close()


def test_revalidation_stops_partially_applied_batch(approval_fixture):
    fixture = approval_fixture
    mailbox = fixture.mailboxes[0]
    mailbox.folders["INBOX"][3] = message("Invoice")
    mailbox.generations["INBOX"] += 1

    def read_next_message(uid):
        if uid == 1:
            mailbox.folders["INBOX"][2].flags.add(b"\\Seen")

    index_sources(fixture, 0)
    mailbox.after_move = read_next_message
    with fixture.app.test_client() as client:
        result = preview(client, fixture)
        ids = proposals(result)
        applied = approve(client, fixture, result, [ids[1], ids[2], ids[3]])
        assert [item["status"] for item in applied.json["items"]] == [
            "applied", "stale", "not_attempted",
        ]
    assert [uid for _, uid, _ in mailbox.native_moves] == [1]
    assert set(mailbox.folders["INBOX"]) == {2, 3}


def test_worker_failure_before_claim_allows_new_explicit_approval(approval_fixture):
    fixture = approval_fixture
    with fixture.app.test_client() as client:
        first = preview(client, fixture)
        fixture.apply.side_effect = TimeoutError("worker died before claiming any item")
        response = approve(client, fixture, first, [proposals(first)[1]])
        assert response.json["items"][0]["status"] == "not_attempted"
        assert not fixture.mailboxes[0].native_moves

        fixture.apply.side_effect = None
        next_preview = preview(client, fixture)
        assert approve(client, fixture, first, [proposals(first)[1]]).json == response.json
        accepted = approve(client, fixture, next_preview, [proposals(next_preview)[1]], "fresh-key")
        assert accepted.json["items"][0]["status"] == "applied"
    assert len(fixture.mailboxes[0].native_moves) == 1


@contextmanager
def dry_run_environment():
    """Temporarily enable the daemon-wide dry-run guard for loopback clients."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("ISH_DRY_RUN", "1")
        yield


@pytest.mark.parametrize("when", ["before_preview", "after_preview", "environment_before", "environment"])
def test_dry_run_blocks_apply_before_opening_imap(approval_fixture, monkeypatch, when):
    fixture = approval_fixture
    mailbox = fixture.mailboxes[0]
    with fixture.app.test_client() as client:
        if when == "before_preview":
            settings(fixture, 0, dry_run=True)
        if when == "environment_before":
            monkeypatch.setenv("ISH_DRY_RUN", "0")
        result = preview(client, fixture)
        assert result["manual_effective_dry_run"] == (when in ("before_preview", "environment_before"))
        if when == "after_preview":
            settings(fixture, 0, dry_run=True)
        if when == "environment":
            monkeypatch.setenv("ISH_DRY_RUN", "0")  # Presence enables the sorter's dry-run flag.
        before = deepcopy(mailbox.folders)
        fixture.imap_factory.reset_mock()
        response = approve(client, fixture, result, [proposals(result)[1]])
    assert response.status_code == 200 and response.json["items"][0]["reason"] == "dry_run_enabled"
    fixture.imap_factory.assert_not_called()
    assert mailbox.folders == before and not mailbox.native_moves


def test_dry_run_keeps_advisory_skips_out_of_approval(approval_fixture, monkeypatch):
    """A scored skip can be selected for filing but cannot authorize a dry-run move."""
    fixture = approval_fixture
    monkeypatch.setenv("ISH_CLASSIFICATION_PROBABILITY_THRESHOLD", "1")
    settings(fixture, 0, dry_run=True)
    fixture.imap_factory.reset_mock()
    with fixture.app.test_client() as client:
        result = preview(client, fixture)
        row = next(item for item in result["decisions"] if item["uid"] == 1)
        assert row["advisory_suggestions"] and "proposal_id" not in row
        assert confirm_action(client, fixture, result, ids=[row["row_ref"]]).status_code == 422
        response = confirm_action(client, fixture, result, filing="INBOX/Work/B", ids=[row["row_ref"]])
        assert response.status_code == 200 and response.json["items"][0]["reason"] == "dry_run_enabled"
    fixture.imap_factory.assert_not_called()
    assert not fixture.mailboxes[0].native_moves


def test_switch_to_dry_run_between_items_stops_remaining_moves(approval_fixture, monkeypatch):
    fixture = approval_fixture
    mailbox = fixture.mailboxes[0]
    mailbox.after_move = lambda uid: monkeypatch.setenv("ISH_DRY_RUN", "1")
    with fixture.app.test_client() as client:
        result = preview(client, fixture)
        selected = proposals(result)
        response = approve(client, fixture, result, [selected[1], selected[2]])
    assert [(item["status"], item["reason"]) for item in response.json["items"]] == [
        ("applied", None), ("stale", "dry_run_enabled"),
    ]
    assert [uid for _, uid, _ in mailbox.native_moves] == [1]
    assert 2 in mailbox.folders["INBOX"]


@pytest.mark.parametrize(("damage", "reason"), [
    ("flags", "destination_flags_changed"),
    ("keyword", "destination_flags_changed"),
    ("missing", "destination_flags_unavailable"),
    ("generation", "destination_generation_changed"),
    ("read", "destination_verification_failed"),
])
def test_acknowledged_move_requires_verified_persistent_flags(approval_fixture, damage, reason):
    fixture = approval_fixture
    mailbox = fixture.mailboxes[0]
    destination = "INBOX/Work/A"

    def change_destination(uid):
        if damage == "flags":
            mailbox.folders[destination][3].flags.discard(b"\\Flagged")
        elif damage == "keyword":
            mailbox.folders[destination][3].flags.add(b"unexpected-keyword")
        elif damage == "missing":
            mailbox.folders[destination].pop(3)
        elif damage == "generation":
            mailbox.generations[destination] += 1
        else:
            client.fetch.side_effect = OSError("private mailbox failure")

    # Preserve the server's original COPYUID acknowledgment while the mailbox
    # changes before the client's verification read.
    client = fixture.clients["alice.example.test"]

    def move_then_change(uids, folder):
        tagged = mailbox.move(uids, folder)
        change_destination(uids[0])
        return tagged

    client.move.side_effect = move_then_change
    with fixture.app.test_client() as api:
        result, duplicate = preview(api, fixture), preview(api, fixture)
        ids = proposals(result)
        response = confirm_action(api, fixture, result, ids=[ids[1], ids[2]])
        item, remaining = response.json["items"]
        assert (item["status"], item["reason"], item["destination_uid"]) == ("flags_unverified", reason, 3)
        assert remaining["status"] == "not_attempted"
        assert operation(api, fixture, key="manual-key").json == response.json
        assert confirm_action(api, fixture, result, ids=[ids[1], ids[2]]).json == response.json
        assert confirm_action(api, fixture, duplicate, ids=[proposals(duplicate)[1]], key="fresh-key").status_code == 409
    assert [uid for _, uid, _ in mailbox.native_moves] == [1]
    assert not any(row.state == "manual_filing" for row in indexed_examples(fixture.registry, "alice", fixture.accounts[0].id))


def test_matching_flags_at_wrong_receipt_uid_do_not_relink_move(approval_fixture):
    fixture = approval_fixture
    mailbox = fixture.mailboxes[0]
    destination = "INBOX/Work/A"

    def move_to_other_uid(uids, folder):
        tagged = mailbox.move(uids, folder)
        moved = mailbox.folders[folder][3]
        mailbox.folders[folder][4] = moved
        different = deepcopy(mailbox.folders[folder][2])
        different.flags = moved.flags.copy()
        mailbox.folders[folder][3] = different
        return tagged

    fixture.clients["alice.example.test"].move.side_effect = move_to_other_uid
    with fixture.app.test_client() as client:
        result = preview(client, fixture)
        ids = [proposals(result)[1]]
        response = confirm_action(client, fixture, result, ids=ids)
        assert response.json["items"][0]["status"] == "applied"
        assert response.json["items"][0]["destination_uid"] == 3
        assert confirm_action(client, fixture, result, ids=ids).json == response.json
    assert mailbox.native_moves == [("INBOX", 1, destination)]
    labels = [row for row in indexed_examples(fixture.registry, "alice", fixture.accounts[0].id) if row.label]
    assert [(row.folder, row.uid, row.label) for row in labels] == [("INBOX", 1, destination)]


def test_recent_flag_is_not_persistent(approval_fixture):
    fixture = approval_fixture
    mailbox = fixture.mailboxes[0]
    mailbox.after_move = lambda uid: mailbox.folders["INBOX/Work/A"][3].flags.add(b"\\Recent")
    with fixture.app.test_client() as client:
        result = preview(client, fixture)
        response = approve(client, fixture, result, [proposals(result)[1]])
    assert response.json["items"][0]["status"] == "applied"


def test_crash_after_ack_preserves_destination_uid_without_resend(approval_fixture, monkeypatch):
    from ish import move_apply

    def crash(*args, **kwargs):
        raise SystemExit("fixture crash after durable acknowledgment")

    monkeypatch.setattr(move_apply, "_verify_destination_flags", crash)
    fixture = approval_fixture
    with fixture.app.test_client() as client:
        result = preview(client, fixture)
        ids = [proposals(result)[1]]
        with pytest.raises(SystemExit, match="durable acknowledgment"):
            approve(client, fixture, result, ids)
        recovered = operation(client, fixture).json
        assert recovered["items"][0]["status"] == "flags_unverified"
        assert recovered["items"][0]["reason"] == "flag_verification_interrupted"
        assert recovered["items"][0]["destination_uid"] == 3
        assert approve(client, fixture, result, ids).json == recovered
    assert len(fixture.mailboxes[0].native_moves) == 1
