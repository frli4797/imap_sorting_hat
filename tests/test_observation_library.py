"""Offline verification of observation labels and durable folder corrections."""

import pytest

from test_account_indexing import register_index_account, run_pass, synthetic_mailbox
from history_fixtures import DESTINATIONS


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    """Advance a synthetic wall clock and reopen the same private registry."""
    from ish import account_indexing

    registry, account = register_index_account(tmp_path, monkeypatch)
    mailbox = synthetic_mailbox()
    clock = [1_000.0]
    monkeypatch.setattr(account_indexing.time, "time", lambda: clock[0])
    return registry, account, mailbox, clock


def inferred_corrections(registry, account, *, owner="owner"):
    from ish.index_library import scoped_id

    with registry._connect(read_only=True) as db:
        scope, _ = scoped_id(db, registry, owner, account)
        return db.execute(
            "SELECT previous, replacement FROM index_corrections WHERE scope=? AND origin='inferred' ORDER BY replacement",
            (scope,),
        ).fetchall()


def observations(registry, account):
    from ish.index_library import indexed_examples

    return {(copy.folder, copy.uid): copy for copy in indexed_examples(registry, "owner", account)}


def restart_poll(registry, account, mailbox, clock, *, seconds=30, owner="owner"):
    """Advance the clock and run an ordinary pass from a reopened registry."""
    clock[0] += seconds
    return run_pass(type(registry)(registry.path), account, mailbox, owner=owner)


def test_genuine_arrival_requires_two_passes_and_survives_restart(scenario):
    registry, account, mailbox, clock = scenario
    source, destination = DESTINATIONS[:2]
    assert run_pass(registry, account, mailbox)["indexed"] == 9
    old = observations(registry, account)[source, 1]
    clock[0] += 60
    new_uid = mailbox.append(destination, mailbox.folders[source].pop(1))
    result = run_pass(registry, account, mailbox)
    assert result["indexed"] == 1
    assert inferred_corrections(registry, account) == []
    clock[0] += 60
    registry = type(registry)(registry.path)
    mailbox.commands.clear()
    result = run_pass(registry, account, mailbox)
    assert result["indexed"] == 0
    assert not any(command[0] in ("UID SIZE", "UID FETCH") for command in mailbox.commands)
    rows = observations(registry, account)
    new = rows[destination, new_uid]
    pair = [(old.observation_id, new.observation_id)]
    assert inferred_corrections(registry, account) == pair
    assert (rows[source, 1].state, new.state) == ("retired", "observed")
    assert rows[source, 1].label is None and new.label == destination
    assert sum(copy.label is not None for copy in rows.values()) == 9
    with registry._connect(read_only=True) as db:
        assert db.execute("SELECT COUNT(*) FROM index_observations WHERE retirement_source IS NOT NULL").fetchone() == (0,)
    restart_poll(registry, account, mailbox, clock, seconds=181)
    assert inferred_corrections(registry, account) == pair
    assert observations(registry, account)[source, 1].label is None



@pytest.mark.parametrize("completion, expected", [(300, 1), (301, 0)])
def test_retirement_window_ends_at_completed_proof(scenario, completion, expected):
    registry, account, mailbox, clock = scenario
    source, destination = DESTINATIONS[:2]
    run_pass(registry, account, mailbox)
    mailbox.append(destination, mailbox.folders[source].pop(1))
    restart_poll(registry, account, mailbox, clock, seconds=60)
    restart_poll(registry, account, mailbox, clock, seconds=completion - 60)
    assert len(inferred_corrections(registry, account)) == expected
    assert observations(registry, account)[source, 1].label == (None if expected else source)



def test_interrupted_retirement_rolls_back_the_success_marker(scenario):
    registry, account, mailbox, clock = scenario
    source, destination = DESTINATIONS[:2]
    run_pass(registry, account, mailbox)
    replacement = mailbox.append(destination, mailbox.folders[source].pop(1))
    restart_poll(registry, account, mailbox, clock, seconds=60)
    with registry._connect() as db:
        db.execute("""CREATE TRIGGER reject_inferred BEFORE INSERT ON index_corrections
                      WHEN NEW.origin='inferred'
                      BEGIN SELECT RAISE(ABORT, 'synthetic commit failure'); END""")
    assert restart_poll(registry, account, mailbox, clock)["status"] == "index_pass_failed"
    assert inferred_corrections(registry, account) == []
    with registry._connect() as db:
        assert db.execute("SELECT proof_complete<proof_pass FROM index_scopes").fetchone() == (1,)
        assert db.execute("SELECT COUNT(*) FROM index_observations WHERE retirement_source IS NOT NULL").fetchone() == (1,)
        db.execute("DROP TRIGGER reject_inferred")
    restart_poll(registry, account, mailbox, clock)
    assert inferred_corrections(registry, account) == []
    rows = observations(registry, account)
    assert (rows[source, 1].label, rows[destination, replacement].label) == (source, destination)

def test_seen_copy_then_deletion_preserves_both_labels(scenario):
    registry, account, mailbox, clock = scenario
    source, destination = DESTINATIONS[:2]
    run_pass(registry, account, mailbox)
    clock[0] += 60
    new_uid = mailbox.append(destination, mailbox.folders[source][1])
    run_pass(registry, account, mailbox)
    mailbox.folders[source].pop(1)
    for _ in range(2):
        clock[0] += 60
        run_pass(registry, account, mailbox)
    rows = observations(registry, account)
    assert rows[source, 1].label == source
    assert rows[destination, new_uid].label == destination
    assert inferred_corrections(registry, account) == []


def test_search_sees_coexisting_copy_before_body_download(scenario, monkeypatch):
    from fake_imap import FakeMailboxMessage

    registry, account, mailbox, clock = scenario
    destination, source = DESTINATIONS[:2]
    monkeypatch.setattr("ish.account_indexing.FETCH_BATCH", 1)
    run_pass(registry, account, mailbox)
    clock[0] += 30
    filler = FakeMailboxMessage("Filler", "sender", "", "Synthetic")
    mailbox.append(destination, filler)
    replacement = mailbox.append(destination, mailbox.folders[source][1])
    for _ in range(3):
        mailbox.append(destination, filler)

    seen = []
    search = mailbox.search

    def observe_search(criteria):
        found = search(criteria)
        if mailbox.selected_folder == destination and replacement in found:
            seen.append(destination)
        if mailbox.selected_folder == source and 1 in found:
            seen.append(source)
        return found

    with monkeypatch.context() as patch:
        patch.setattr(mailbox, "search", observe_search)
        run_pass(registry, account, mailbox)
    assert seen.index(destination) < seen.index(source)
    assert (destination, replacement) not in observations(registry, account)

    mailbox.folders[source].pop(1)
    for _ in range(4):
        restart_poll(registry, account, mailbox, clock)
        assert inferred_corrections(registry, account) == []
    rows = observations(registry, account)
    assert rows[source, 1].absent_checks == 2
    assert rows[source, 1].label == source
    assert rows[destination, replacement].label == destination


@pytest.mark.parametrize("initial", [True, False], ids=["initial_discovery", "generation_reset"])
def test_discovery_cannot_supply_a_genuine_arrival(scenario, initial):
    registry, account, mailbox, clock = scenario
    source, destination = DESTINATIONS[:2]
    if not initial:
        run_pass(registry, account, mailbox)
        mailbox.validities[destination] += 1
    clock[0] += 60
    replacement = mailbox.append(destination, mailbox.folders[source].pop(1))
    for _ in range(2):
        run_pass(registry, account, mailbox)
        clock[0] += 60
    assert observations(registry, account)[destination, replacement].label == destination
    assert inferred_corrections(registry, account) == []


def test_departure_before_arrival_preserves_both_labels_across_restart(scenario):
    registry, account, mailbox, clock = scenario
    source, destination = DESTINATIONS[:2]
    run_pass(registry, account, mailbox)
    clock[0] += 60
    original = mailbox.folders[source].pop(1)
    run_pass(registry, account, mailbox)
    clock[0] += 60
    new_uid = mailbox.append(destination, original)
    run_pass(registry, account, mailbox)
    assert inferred_corrections(registry, account) == []
    for _ in range(2):
        restart_poll(registry, account, mailbox, clock, seconds=60)
        assert inferred_corrections(registry, account) == []
    rows = observations(registry, account)
    assert rows[source, 1].label == source
    assert rows[destination, new_uid].label == destination


def test_inbox_filing_gets_independent_label_without_link(scenario):
    registry, account, mailbox, clock = scenario
    destination = DESTINATIONS[0]
    uid = mailbox.append("INBOX", mailbox.folders[destination].pop(1))
    run_pass(registry, account, mailbox)
    clock[0] += 30
    replacement = mailbox.append(destination, mailbox.folders["INBOX"].pop(uid))
    run_pass(registry, account, mailbox)
    clock[0] += 30
    run_pass(registry, account, mailbox)
    rows = observations(registry, account)
    assert rows["INBOX", uid].label is None
    assert rows[destination, replacement].label == destination
    assert inferred_corrections(registry, account) == []


@pytest.mark.parametrize("kind", ["13_folders", "sparse_history"])
def test_normal_rotation_verifies_relevant_uids_despite_unrelated_history(scenario, kind):
    from ish.account_configuration import AccountConfigurationService
    from ish.account_indexing import FOLDERS_PER_PASS, UID_WINDOW

    registry, account, mailbox, clock = scenario
    source, destination = DESTINATIONS[:2]
    if kind == "13_folders":
        extra = ["Extra A", "Extra B", "Extra C"]
        for folder in extra:
            mailbox.folders[folder] = {}
            mailbox.validities[folder] = mailbox.next_uids[folder] = 1
        configuration = AccountConfigurationService(registry)
        current = configuration.resolve("owner", account)
        configuration.update("owner", account, current.revision, dict(source_folders=["INBOX", *extra]))
        assert 1 + len(DESTINATIONS) + len(extra) == FOLDERS_PER_PASS + 1
    else:
        folder = DESTINATIONS[-1]
        sparse_uid = UID_WINDOW * 6 + 1
        mailbox.folders[folder][sparse_uid] = mailbox.folders[folder][1]
        mailbox.next_uids[folder] = sparse_uid + 1
    for _ in range(8):
        run_pass(registry, account, mailbox)
        clock[0] += 20
    new_uid = mailbox.append(destination, mailbox.folders[source].pop(1))
    observed_retirements = set()
    for _ in range(5):
        run_pass(registry, account, mailbox)
        observed_retirements.update(inferred_corrections(registry, account))
        clock[0] += 30
    rows = observations(registry, account)
    assert observed_retirements == {(rows[source, 1].observation_id, rows[destination, new_uid].observation_id)}
    assert rows[source, 1].absent_checks == 2 and rows[destination, new_uid].absent_checks == 0
    assert sum(copy.label is not None for copy in rows.values()) == (9 if kind == "13_folders" else 10)
    if kind == "13_folders":
        selected = {command[1] for command in mailbox.commands if command[0] == "EXAMINE"}
        assert set(extra).issubset(selected)
    else:
        assert (folder, sparse_uid) in rows
        assert (folder, 1) in rows


def move_item(registry, account, source, destination, uid):
    """Use the production move store without sending a command."""
    from ish.account_configuration import AccountConfigurationService
    from ish.account_mailbox import mailbox_binding
    from ish.move_store import MoveStore

    config = AccountConfigurationService(registry).resolve("owner", account)
    store = MoveStore(registry)
    result = store.publish("owner", account, {
        "_mailbox_binding": mailbox_binding(config.values), "_configuration_revision": config.revision,
        "_destination_generations": {destination: 1}, "decisions": [
            {"source_folder": source, "uidvalidity": 1, "uid": uid, "destination": destination},
        ],
    })
    item = result["decisions"][0]
    operation, created = store.start("owner", account, result["preview_id"], [item["proposal_id"]], "test")
    assert created
    return store, operation, item


def historical_placement(mailbox, store, operation, item, *, acknowledged):
    """Replay the effects of a legacy MOVE against the synthetic mailbox."""
    assert store.claim(operation, item)
    mailbox.select_folder(item["source_folder"], readonly=False)
    mailbox.move([item["uid"]], item["destination"])
    if acknowledged:
        uid = max(mailbox.folders[item["destination"]])
        assert store.record(operation, item, "acknowledged", destination_uid=uid)
        assert store.record(operation, item, "applied", destination_uid=uid)
    store.finish(operation)


@pytest.fixture
def native_move_mailbox(scenario, monkeypatch):
    """Prepare a synthetic mailbox with the historical MOVE protocol."""
    from fake_imap import FakeMailboxMessage
    from ish.account_configuration import AccountConfigurationService
    from registry_fixtures import ApprovalMailbox, PreviewMailbox

    registry, account, original, clock = scenario
    original.append("INBOX", FakeMailboxMessage("Synthetic move", "sender", "recipient", "Synthetic"))
    mailbox = ApprovalMailbox(PreviewMailbox(original.folders, 1))
    monkeypatch.delenv("ISH_DRY_RUN", raising=False)
    service = AccountConfigurationService(registry)
    config = service.resolve("owner", account)
    service.update("owner", account, config.revision, dict(dry_run=False))
    return registry, account, mailbox, clock


@pytest.mark.parametrize(
    ("reset", "shared_before", "source_indexed", "discrepant"),
    [(False, True, True, False), (False, False, True, True), (True, True, True, False),
     (True, False, True, False), (True, False, False, False)],
    ids=["acknowledged", "wrong_receipt", "unknown_reset", "late_registration", "missing_source"],
)
def test_native_placement_label_after_destination_generation_change(
    native_move_mailbox, tmp_path, monkeypatch, reset, shared_before, source_indexed, discrepant,
):
    from fake_imap import FakeMailboxMessage
    from ish.message_library import message_library

    registry, account, mailbox, clock = native_move_mailbox
    destination, later = DESTINATIONS[:2]
    if source_indexed:
        run_pass(registry, account, mailbox)
    if shared_before:
        _, shared = register_index_account(tmp_path, monkeypatch, owner="other")
        run_pass(registry, shared, mailbox, owner="other")
    clock[0] += 30
    store, operation, item = move_item(registry, account, "INBOX", destination, 1)

    def reset_generation(_uid):
        mailbox.generations[destination] = 2

    if reset:
        mailbox.after_move = reset_generation
    historical_placement(mailbox, store, operation, item, acknowledged=not reset)
    assert mailbox.native_moves == [("INBOX", 1, destination)]
    receipt, = store.get_operation("owner", account, "test")["items"]
    assert receipt["status"] == ("outcome_unknown" if reset else "applied")
    assert receipt["destination_uid"] == (None if reset else 2)
    if discrepant:
        with registry._connect() as db:
            db.execute("UPDATE sorting_items SET destination_uid=3 WHERE operation_id=?", (operation,))
    if not shared_before:
        _, shared = register_index_account(tmp_path, monkeypatch, owner="other")

    def labels(owner, selected):
        reopened = type(registry)(registry.path)
        return {(row.observation.folder, row.observation.uidvalidity, row.message.uid): row.label
                for row in message_library(reopened, owner, selected)}

    # Descending history can index this colliding copy before the moved one.
    mailbox.folders[destination][3] = FakeMailboxMessage("Synthetic move", "sende", "rrecipient", "Synthetic")
    generation = mailbox.generations[destination]
    expected_unrelated_label = destination if source_indexed else None
    for late in (False, True):
        if late:
            clock[0] += 30 * 24 * 60 * 60
            mailbox.folders[destination][4] = FakeMailboxMessage("Late arrival", "sender", "", "Unrelated")
            mailbox.folders[destination][5] = mailbox.folders[destination][2]
        restart_poll(registry, account, mailbox, clock)
        restart_poll(registry, shared, mailbox, clock, owner="other")
        for owner, selected in (("owner", account), ("other", shared)):
            owned = labels(owner, selected)
            assert owned[destination, generation, 2] is None
            assert owned[destination, generation, 1] == expected_unrelated_label
            assert owned[destination, generation, 3] == (None if discrepant else expected_unrelated_label)
            if late:
                assert owned[destination, generation, 4] == expected_unrelated_label
                assert owned[destination, generation, 5] is None
    if source_indexed and not shared_before:
        assert ("INBOX", 1, 1) not in labels("other", shared)
        with registry._connect(read_only=True) as db:
            dispatched, = db.execute(
                """SELECT o.hash FROM index_observations o JOIN index_scopes s ON s.id=o.scope
                   WHERE s.account=? AND o.folder='INBOX' AND o.uid=1""", (account,),
            ).fetchone()
            local, = db.execute(
                """SELECT o.hash FROM index_observations o JOIN index_scopes s ON s.id=o.scope
                   WHERE s.account=? AND o.folder=? AND o.validity=? AND o.uid=2""",
                (shared, destination, generation),
            ).fetchone()
        assert local != dispatched
    mailbox.folders[later][2] = mailbox.folders[destination].pop(2)
    restart_poll(registry, account, mailbox, clock)
    assert labels("owner", account)[later, 1, 2] == later
    if not reset:
        mailbox.generations[destination] = 2
        mailbox.folders[destination][2] = FakeMailboxMessage("Reused UID", "sender", "", "Separate text")
        restart_poll(registry, account, mailbox, clock)
        assert labels("owner", account)[destination, 2, 2] == destination


@pytest.mark.parametrize("versioned", [False, True], ids=["legacy", "shared_registration"])
def test_moves_preserve_independent_source_labels(native_move_mailbox, tmp_path, monkeypatch, versioned):
    """Keep an owned source label unless that registration deliberately files the copy."""
    from ish.account_configuration import AccountConfigurationService
    from ish.index_library import indexed_examples
    from ish.indexed_preview import preview_account
    from ish.move_apply import apply_operation
    from ish.move_store import FILE, MoveStore
    from test_account_indexing import index_connection

    registry, account, mailbox, clock = native_move_mailbox
    source, destination = DESTINATIONS[:2]
    mailbox.folders[source][1].flags.discard(b"\\Seen")
    run_pass(registry, account, mailbox)
    original = observations(registry, account)[source, 1]
    assert original.label == source
    if versioned:
        _, shared = register_index_account(tmp_path, monkeypatch, owner="other")
        run_pass(registry, shared, mailbox, owner="other")
    config = AccountConfigurationService(registry)

    def update(sources, destinations):
        """Rediscover the same mailbox after changing folder roles."""
        revision = config.resolve("owner", account).revision
        config.update("owner", account, revision, dict(source_folders=sources, destination_folders=list(destinations)))
        restart_poll(registry, account, mailbox, clock)

    update(["INBOX", source], DESTINATIONS[1:])
    assert observations(registry, account)[source, 1].label == source
    if versioned:
        store = MoveStore(registry)
        preview = store.publish("owner", account, preview_account(registry, "owner", account))
        ref = next(row["row_ref"] for row in preview["decisions"] if row["source_folder"] == source)
        operation, created = store.start("owner", account, preview["preview_id"], [ref], "file",
                                         action=FILE, destination=destination)
        assert created
        monkeypatch.setattr("ish.move_apply.account_connection", index_connection(mailbox))
        apply_operation(registry, operation)
        assert store.get_operation("owner", account, "file")["items"][0]["status"] == "applied"
    else:
        store, operation, item = move_item(registry, account, source, destination, 1)
        historical_placement(mailbox, store, operation, item, acknowledged=True)

    update(["INBOX"], DESTINATIONS)
    restart_poll(registry, account, mailbox, clock)
    rows = observations(registry, account)
    assert rows[source, 1].observation_id == original.observation_id
    assert rows[source, 1].label == (destination if versioned else source)
    assert rows[destination, 2].label is None
    if versioned:
        for _ in range(2):
            restart_poll(registry, shared, mailbox, clock, owner="other")
        reopened = type(registry)(registry.path)
        other = {(row.folder, row.uid): row for row in indexed_examples(reopened, "other", shared)}
        assert (other[source, 1].state, other[source, 1].label) == ("observed", source)
        assert other[destination, 2].label is None


@pytest.mark.parametrize("receipt_present", [False, True], ids=["missing_receipt", "wrong_uid_verified"])
def test_manual_feedback_stays_on_source_when_receipt_disagrees(
    native_move_mailbox, tmp_path, monkeypatch, receipt_present,
):
    """Keep #85 placement vetoes across index catch-up, shared binding, and external refiling."""
    from fake_imap import FakeMailboxMessage
    from ish.account_api import create_app
    from ish.index_library import indexed_examples
    from ish.indexed_preview import preview_account
    from ish.move_apply import apply_operation
    from test_account_indexing import index_connection

    registry, account, mailbox, clock = native_move_mailbox
    destination, later = DESTINATIONS[:2]
    mailbox.folders[destination][8788] = mailbox.folders[destination].pop(1)
    _, shared = register_index_account(tmp_path, monkeypatch, owner="other")
    for owner, selected in (("owner", account), ("other", shared)):
        run_pass(registry, selected, mailbox, owner=owner)
    source_id = observations(registry, account)["INBOX", 1].observation_id
    monkeypatch.setattr("ish.move_apply.account_connection", index_connection(mailbox))
    move = mailbox.move

    def mismatched_receipt(uids, folder):
        response = move(uids, folder)
        mailbox.folders[folder][8790] = mailbox.folders[folder].pop(8789)
        if receipt_present:
            mailbox.folders[folder][8789] = FakeMailboxMessage("Unrelated", "sender", "", "Separate")
        return response

    monkeypatch.setattr(mailbox, "move", mismatched_receipt)
    app = create_app(registry.path, preview_runner=preview_account, apply_runner=apply_operation)
    path = f"/v1/accounts/{account}"
    headers = {"Authorization": f"Bearer {registry.issue_token('owner')}"}
    with app.test_client() as client:
        preview = client.post(path + "/sorting-preview", headers=headers, json={}).json
        ref = next(row["row_ref"] for row in preview["decisions"] if row["source_folder"] == "INBOX")
        result = client.post(path + f"/previews/{preview['preview_id']}/apply", headers=headers, json=dict(
            version=1, action="file", row_refs=[ref], destination=destination, confirm=True,
            idempotency_key="receipt-disagrees",
        ))
        assert result.status_code == 200
        item, = result.json["items"]
        assert item["destination_uid"] == 8789
        assert item["status"] == ("applied" if receipt_present else "flags_unverified")
    for owner, selected in (("owner", account), ("other", shared)):
        for _ in range(2):
            restart_poll(registry, selected, mailbox, clock, owner=owner)
        projected = {(copy.folder, copy.uid): copy for copy in indexed_examples(registry, owner, selected)}
        assert projected[destination, 8790].label is None
        if receipt_present:
            assert projected[destination, 8789].label is None
        if owner == "other":
            assert projected["INBOX", 1].label is None
    original = observations(registry, account)["INBOX", 1]
    assert original.observation_id == source_id
    assert original.label == (destination if receipt_present else None)
    assert original.absent_checks == 2
    mailbox.folders[later][2] = mailbox.folders[destination].pop(8790)
    restart_poll(registry, account, mailbox, clock)
    rows = observations(registry, account)
    assert rows[later, 2].label == later
    assert rows["INBOX", 1].label == original.label
    assert mailbox.native_moves == [("INBOX", 1, destination)]


@pytest.mark.parametrize("side", ["source", "target"])
@pytest.mark.parametrize("body", ["Changed synthetic text", None], ids=["changed_body", "null_body"])
def test_damage_cannot_rule_out_an_uncertain_placement(native_move_mailbox, tmp_path, monkeypatch, side, body):
    import json

    from fake_imap import FakeMailboxMessage
    from ish.index_library import matches_index_content_key, move_label_guards, scoped_id
    from ish.account_mailbox import mailbox_binding
    from ish.message import Message
    from ish.message_library import message_library

    registry, account, mailbox, clock = native_move_mailbox
    destination = DESTINATIONS[0]
    run_pass(registry, account, mailbox)
    clock[0] += 30
    store, operation, item = move_item(registry, account, "INBOX", destination, 1)
    mailbox.after_move = lambda _uid: mailbox.generations.update({destination: 2})
    historical_placement(mailbox, store, operation, item, acknowledged=False)
    receipt, = store.get_operation("owner", account, "test")["items"]
    assert receipt["status"] == "outcome_unknown"

    _, shared = register_index_account(tmp_path, monkeypatch, owner="other")
    mailbox.folders[destination][3] = FakeMailboxMessage("Synthetic move", "sende", "rrecipient", "Synthetic")
    restart_poll(registry, shared, mailbox, clock, owner="other")
    observation = (account, "INBOX", 1, 1) if side == "source" else (shared, destination, 2, 2)
    with registry._connect() as db:
        scope, key, payload = db.execute(
            """SELECT o.scope, o.hash, c.payload FROM index_observations o JOIN index_content c USING(scope, hash)
               JOIN index_scopes s ON s.id=o.scope WHERE s.account=? AND o.folder=? AND o.validity=? AND o.uid=?""",
            observation,
        ).fetchone()
        fields = json.loads(payload)
        assert matches_index_content_key(key, Message(None, *fields))
        assert key.startswith("decoded-v1:") == (side == "target")
        fields[-1] = body
        assert not matches_index_content_key(key, Message(None, *fields))
        db.execute("UPDATE index_content SET payload=? WHERE scope=? AND hash=?", (json.dumps(fields), scope, key))
    restart_poll(registry, shared, mailbox, clock, owner="other")
    placed = [row for row in message_library(registry, "other", shared)
              if row.observation.folder == destination and row.message.uid == 2]
    with registry._connect(read_only=True) as db:
        scope, settings = scoped_id(db, registry, "other", shared)
        observation_id, = db.execute(
            "SELECT id FROM index_observations WHERE scope=? AND folder=? AND validity=2 AND uid=2",
            (scope, destination),
        ).fetchone()
        _, _, unresolved = move_label_guards(db, scope, shared, mailbox_binding(settings.values))
    assert observation_id in unresolved
    assert [row.label for row in placed] == ([] if side == "target" else [None])


def test_pending_placement_withholds_label_and_blocks_explicit_correction(scenario):
    from ish.index_library import confirm_correction
    from ish.preview_runner import PreviewError
    from test_account_indexing import index_connection

    registry, account, mailbox, clock = scenario
    source, destination = DESTINATIONS[:2]
    inbox_uid = mailbox.append("INBOX", mailbox.folders[source][1])
    run_pass(registry, account, mailbox)
    clock[0] += 1
    move_item(registry, account, "INBOX", destination, inbox_uid)
    new_uid = mailbox.append(destination, mailbox.folders[source].pop(1))
    for _ in range(2):
        restart_poll(registry, account, mailbox, clock, seconds=3)
    rows = observations(registry, account)
    old, new = rows[source, 1], rows[destination, new_uid]
    assert old.label == source and new.label is None
    with pytest.raises(PreviewError, match="correction_placement_uncertain"):
        confirm_correction(registry, "owner", account, old.observation_id, new.observation_id, clock[0],
                           connection=index_connection(mailbox))
    assert observations(registry, account)[source, 1].label == source
    with registry._connect(read_only=True) as db:
        assert db.execute("SELECT COUNT(*) FROM index_corrections").fetchone() == (0,)


def test_explicit_correction_remains_scoped_to_its_observations(scenario):
    from ish.index_library import confirm_correction
    from ish.message_library import message_library
    from test_account_indexing import index_connection

    registry, account, mailbox, clock = scenario
    source, destination, other = DESTINATIONS[:3]
    original = mailbox.folders[source][1]
    unrelated = mailbox.append(other, original)
    run_pass(registry, account, mailbox)
    clock[0] += 60
    replacement = mailbox.append(destination, mailbox.folders[source].pop(1))
    run_pass(registry, account, mailbox)
    clock[0] += 60
    run_pass(registry, account, mailbox)
    rows = observations(registry, account)
    old, new, separate = rows[source, 1], rows[destination, replacement], rows[other, unrelated]
    confirm_correction(registry, "owner", account, old.observation_id, new.observation_id, clock[0],
                       connection=index_connection(mailbox))
    assert inferred_corrections(registry, account) == []
    registry = type(registry)(registry.path)
    owned = {entry.observation.observation_id: entry.label for entry in message_library(registry, "owner", account)}
    assert (owned[old.observation_id], owned[new.observation_id], owned[separate.observation_id]) == (
        None, destination, other,
    )


def test_old_uid_backfill_and_new_folder_are_not_arrivals(scenario):
    from ish.account_configuration import AccountConfigurationService

    registry, account, mailbox, clock = scenario
    source, destination = DESTINATIONS[:2]
    older = mailbox.folders[source][1]
    mailbox.next_uids[destination] = 4
    run_pass(registry, account, mailbox)
    clock[0] += 60
    mailbox.folders[destination][2] = mailbox.folders[source].pop(1)
    run_pass(registry, account, mailbox)
    clock[0] += 60
    run_pass(registry, account, mailbox)
    assert observations(registry, account)[destination, 2].message.subject == older.subject
    assert inferred_corrections(registry, account) == []

    configuration = AccountConfigurationService(registry)
    current = configuration.resolve("owner", account)
    new_folder = "New destination"
    configuration.update("owner", account, current.revision, dict(destination_folders=[*DESTINATIONS, new_folder]))
    clock[0] += 60
    mailbox.folders[new_folder] = {1: mailbox.folders[destination].pop(2)}
    mailbox.validities[new_folder], mailbox.next_uids[new_folder] = 1, 2
    run_pass(registry, account, mailbox)
    clock[0] += 60
    run_pass(registry, account, mailbox)
    assert (new_folder, 1) in observations(registry, account)
    assert inferred_corrections(registry, account) == []


def test_retirements_and_labels_follow_owner_account_and_mailbox_binding(scenario, tmp_path, monkeypatch):
    from ish.account_configuration import AccountConfigurationService, ConfigurationError
    from ish.message_library import message_library

    registry, account, mailbox, clock = scenario
    _, second = register_index_account(tmp_path, monkeypatch, username="second@example.test")
    _, other = register_index_account(tmp_path, monkeypatch, owner="other")
    for owner, selected in (("owner", account), ("owner", second), ("other", other)):
        run_pass(registry, selected, mailbox, owner=owner)
    source, destination = DESTINATIONS[:2]
    clock[0] += 60
    mailbox.append(destination, mailbox.folders[source].pop(1))
    run_pass(registry, account, mailbox)
    clock[0] += 60
    run_pass(registry, account, mailbox)
    assert len(inferred_corrections(registry, account)) == 1
    assert inferred_corrections(registry, second) == []
    assert inferred_corrections(registry, other, owner="other") == []
    with pytest.raises(ConfigurationError, match="not found"):
        list(message_library(registry, "other", account))
    configuration = AccountConfigurationService(registry)
    current = configuration.resolve("owner", account)
    configuration.update("owner", account, current.revision, dict(username="rebound", password="synthetic"))
    assert inferred_corrections(registry, account) == []
    assert list(message_library(registry, "owner", account)) == []
    assert len(list(message_library(registry, "owner", second))) == 9


def test_library_preserves_retained_history_and_labels_across_rebuild(tmp_path, monkeypatch, capsys):
    from ish.message_library import message_library
    from test_account_training import corpus

    registry, account, binding = corpus(tmp_path, monkeypatch, capsys, 18, 36)
    active = list(message_library(registry, "owner", account))
    assert sum(entry.retained and entry.label is not None for entry in active) == 19
    assert sum(entry.observation is not None and entry.label is not None for entry in active) == 41
    from ish.registry_embeddings import update_embeddings

    update_embeddings(registry, "owner", account, binding, "rebuild")
    reopened = type(registry)(registry.path)
    assert list(message_library(reopened, "owner", account)) == active


@pytest.mark.parametrize("legacy", [False, True], ids=["stored_label", "pre_upgrade_observation"])
def test_established_label_survives_destination_policy_change(scenario, legacy):
    from ish.account_configuration import AccountConfigurationService
    from ish.message_library import message_library

    registry, account, mailbox, clock = scenario
    run_pass(registry, account, mailbox)
    folder = DESTINATIONS[0]
    old = observations(registry, account)[folder, 1]
    if legacy:
        with registry._connect() as db:
            db.execute("UPDATE index_observations SET filing_eligible=NULL WHERE id=?", (old.observation_id,))
    configuration = AccountConfigurationService(registry)
    current = configuration.resolve("owner", account)
    configuration.update("owner", account, current.revision, dict(destination_folders=list(DESTINATIONS[1:])))
    clock[0] += 60
    run_pass(registry, account, mailbox)
    entries = {item.observation.observation_id: item for item in message_library(registry, "owner", account)}
    assert entries[old.observation_id].label == folder


def test_decoded_field_collision_does_not_link_observations(scenario):
    from fake_imap import FakeMailboxMessage
    from ish.imap import parse_message

    registry, account, mailbox, clock = scenario
    source, destination = DESTINATIONS[:2]
    first = FakeMailboxMessage("Subject", "sender", "recipient", "Synthetic text")
    collision = FakeMailboxMessage("Subject", "sende", "rrecipient", "Synthetic text")
    assert parse_message(first.raw_parts()).hash() == parse_message(collision.raw_parts()).hash()
    old_uid = mailbox.append(source, first)
    run_pass(registry, account, mailbox)
    clock[0] += 60
    mailbox.folders[source].pop(old_uid)
    new_uid = mailbox.append(destination, collision)
    run_pass(registry, account, mailbox)
    clock[0] += 60
    run_pass(registry, account, mailbox)
    rows = observations(registry, account)
    assert rows[source, old_uid].label == source
    assert rows[destination, new_uid].label == destination
    assert inferred_corrections(registry, account) == []


def test_copy_first_seen_in_arrival_pass_has_no_verified_source_baseline(scenario, monkeypatch):
    from fake_imap import FakeMailboxMessage

    registry, account, mailbox, clock = scenario
    source, destination = DESTINATIONS[:2]
    run_pass(registry, account, mailbox)
    clock[0] += 60
    new_message = FakeMailboxMessage("New synthetic message", "sender@example.test", "", "Synthetic")
    source_uid = mailbox.append(source, new_message)
    replacement = mailbox.append(destination, new_message)
    search = mailbox.search

    def disappear_before_reconciliation(criteria):
        if mailbox.selected_folder == source and criteria[1].startswith("1:"):
            mailbox.folders[source].pop(source_uid, None)
        return search(criteria)

    monkeypatch.setattr(mailbox, "search", disappear_before_reconciliation)
    run_pass(registry, account, mailbox)
    clock[0] += 60
    run_pass(registry, account, mailbox)
    copied = observations(registry, account)
    assert copied[source, source_uid].absent_checks == 2
    assert copied[destination, replacement].absent_checks == 0
    assert inferred_corrections(registry, account) == []


def test_competing_departures_remain_ambiguous_when_one_ages_out(scenario):
    registry, account, mailbox, clock = scenario
    first, destination, second = DESTINATIONS[:3]
    second_uid = mailbox.append(second, mailbox.folders[first][1])
    run_pass(registry, account, mailbox)
    clock[0] += 60
    original = mailbox.folders[first].pop(1)
    run_pass(registry, account, mailbox)
    clock[0] += 60
    mailbox.folders[second].pop(second_uid)
    new_uid = mailbox.append(destination, original)
    run_pass(registry, account, mailbox)
    clock[0] += 60
    run_pass(registry, account, mailbox)
    assert inferred_corrections(registry, account) == []
    restart_poll(registry, account, mailbox, clock, seconds=150)
    assert inferred_corrections(registry, account) == []
    rows = observations(registry, account)
    assert rows[first, 1].label == first
    assert rows[second, second_uid].label == second
    assert rows[destination, new_uid].label == destination


@pytest.mark.parametrize("had_retirement", [False, True])
def test_failed_discovery_breaks_evidence_chain_and_recovery_can_start_again(scenario, monkeypatch, had_retirement):
    registry, account, mailbox, clock = scenario
    source, destination, later, independent = DESTINATIONS[:4]
    run_pass(registry, account, mailbox)
    clock[0] += 30
    mailbox.append(destination, mailbox.folders[source].pop(1))
    run_pass(registry, account, mailbox)
    if had_retirement:
        clock[0] += 30
        run_pass(registry, account, mailbox)
        assert len(inferred_corrections(registry, account)) == 1

    def fail_list():
        raise OSError("Synthetic LIST failure")

    clock[0] += 30
    with monkeypatch.context() as patch:
        patch.setattr(mailbox, "list_folders", fail_list)
        assert run_pass(registry, account, mailbox)["status"] == "discovery_failed"
    persisted = inferred_corrections(registry, account)
    assert len(persisted) == int(had_retirement)
    restart_poll(registry, account, mailbox, clock)
    assert inferred_corrections(registry, account) == persisted

    old = observations(registry, account)[independent, 1]
    clock[0] += 30
    replacement = mailbox.append(later, mailbox.folders[independent].pop(1))
    run_pass(registry, account, mailbox)
    for _ in range(3):
        restart_poll(registry, account, mailbox, clock)
    new = observations(registry, account)[later, replacement]
    assert inferred_corrections(registry, account) == persisted + [(old.observation_id, new.observation_id)]


def test_aliased_move_receipt_applies_only_to_the_bound_mailbox(scenario, tmp_path, monkeypatch):
    from ish.account_configuration import AccountConfigurationService

    registry, account, mailbox, clock = scenario
    _, shared = register_index_account(tmp_path, monkeypatch, owner="other", username="initial@example.test")
    _, distinct = register_index_account(tmp_path, monkeypatch, username="distinct@example.test")
    configuration = AccountConfigurationService(registry)
    current = configuration.resolve("other", shared)
    configuration.update("other", shared, current.revision, dict(username="mail@example.test", password="synthetic"))
    source, destination = DESTINATIONS[:2]
    for owner, selected in (("owner", account), ("other", shared), ("owner", distinct)):
        run_pass(registry, selected, mailbox, owner=owner)

    clock[0] += 10
    store, operation, item = move_item(registry, account, source, destination, 1)
    assert store.claim(operation, item)
    replacement = mailbox.append(destination, mailbox.folders[source].pop(1))
    assert store.record(operation, item, "acknowledged", destination_uid=replacement)
    assert store.record(operation, item, "applied", destination_uid=replacement)
    store.finish(operation)
    with registry._connect() as db:
        binding, = db.execute("SELECT binding FROM sorting_dispatches WHERE operation_id=?", (operation,)).fetchone()
        alias = "historical-synthetic-binding"
        db.execute("INSERT INTO sorting_binding_aliases VALUES (?, ?)", (alias, binding))
        db.execute("UPDATE sorting_operations SET binding=? WHERE id=?", (alias, operation))
        db.execute("UPDATE sorting_dispatches SET binding=? WHERE operation_id=?", (alias, operation))

    from ish.message_library import message_library

    for _ in range(2):
        clock[0] += 30
        for owner, selected in (("owner", account), ("other", shared), ("owner", distinct)):
            run_pass(registry, selected, mailbox, owner=owner)
    entries = {(row.observation.folder, row.observation.uid): row for row in message_library(registry, "other", shared)}
    placed = entries[destination, replacement]
    assert placed.label is None
    assert inferred_corrections(registry, shared, owner="other") == []
    assert observations(registry, distinct)[destination, replacement].label == destination
    assert len(inferred_corrections(registry, distinct)) == 1


@pytest.mark.parametrize("phase", ["pending", "sending", "outcome_unknown"])
def test_unresolved_source_blocks_proposal_to_an_unrelated_folder(scenario, phase):
    registry, account, mailbox, clock = scenario
    source, ish_destination, alternate = DESTINATIONS[:3]
    run_pass(registry, account, mailbox)
    clock[0] += 1
    store, operation, item = move_item(registry, account, source, ish_destination, 1)
    if phase != "pending":
        assert store.claim(operation, item)
    if phase == "outcome_unknown":
        assert store.record(operation, item, "outcome_unknown")
        store.finish(operation)
    replacement = mailbox.append(alternate, mailbox.folders[source].pop(1))
    for _ in range(2):
        restart_poll(registry, account, mailbox, clock, seconds=3)
    rows = observations(registry, account)
    assert rows[source, 1].absent_checks == 2
    assert rows[alternate, replacement].absent_checks == 0
    assert inferred_corrections(registry, account) == []
    assert rows[source, 1].label is None


@pytest.mark.parametrize("history_first", [False, True])
def test_index_authorization_uses_its_own_payload_even_on_source_key_collision(scenario, history_first):
    from unittest.mock import Mock

    from fake_imap import FakeMailboxMessage
    from ish.embedding_compatibility import PROFILES
    from ish.imap import parse_message
    from ish.index_library import scoped_id, store_content
    from ish.registry_embeddings import (
        EmbeddingService, activate_new_messages, current_training_binding, training_profile_selection,
    )
    from test_account_indexing import IndexMailbox

    registry, account, _, clock = scenario
    mailbox = IndexMailbox({"INBOX": {}})
    binding = current_training_binding(registry, "owner", account)
    profile = "openai/structured-message-v1/text-embedding-3-small/v1"
    activate_new_messages(registry, "owner", account, binding, profile)
    provider = Mock(return_value=[[0.125] * 1536])
    historical = FakeMailboxMessage("Synthetic", "sende", "rrecipient", "Synthetic text")
    indexed = FakeMailboxMessage("Synthetic", "sender", "recipient", "Synthetic text")
    retained = parse_message(historical.raw_parts())
    live = parse_message(indexed.raw_parts())
    assert retained.hash() == live.hash() and retained != live

    def index(*, authorized):
        clock[0] += 10
        reopened = type(registry)(registry.path)
        service = EmbeddingService(embed=provider, allow_provider=authorized, limit=1)
        return run_pass(reopened, account, mailbox, select_profile=training_profile_selection,
                        ensure_embeddings=service.ensure_embeddings)

    if not history_first:
        mailbox.append("INBOX", indexed)
    assert index(authorized=False)["embeddings"]["pending"] == int(not history_first)
    with registry._connect() as db:
        scope, _ = scoped_id(db, registry, "owner", account)
        key = store_content(db, scope, retained)
        assert db.execute("SELECT 1 FROM index_observations WHERE scope=? AND hash=?", (scope, key)).fetchone() is None

    service = EmbeddingService(embed=provider, allow_provider=True, limit=1)
    assert service.ensure_embeddings(registry=registry, owner="owner", account=account, binding=binding,
                                     profile=profile, candidates=[(key, retained, 0)]) == (
        {}, {"embedding_cache_invalid"},
    )
    provider.assert_not_called()
    if history_first:
        assert index(authorized=True)["embeddings"]["pending"] == 0
        provider.assert_not_called()
        mailbox.append("INBOX", indexed)
    assert index(authorized=True)["embeddings"].items() >= {"created": 1, "reused": 0, "pending": 0}.items()
    assert index(authorized=True)["embeddings"]["pending"] == 0
    provider.assert_called_once_with(PROFILES[profile], [PROFILES[profile].text(live)])


def test_reversed_order_waits_for_replacement_check_after_second_absence(scenario):
    registry, account, mailbox, clock = scenario
    destination, source = DESTINATIONS[:2]
    run_pass(registry, account, mailbox)
    old = observations(registry, account)[source, 1]
    clock[0] += 30
    new_uid = mailbox.append(destination, mailbox.folders[source].pop(1))
    run_pass(registry, account, mailbox)
    clock[0] += 30
    run_pass(registry, account, mailbox)
    assert observations(registry, account)[source, 1].absent_checks == 2
    assert inferred_corrections(registry, account) == []
    clock[0] += 30
    run_pass(registry, account, mailbox)
    new = observations(registry, account)[destination, new_uid]
    assert inferred_corrections(registry, account) == [(old.observation_id, new.observation_id)]


def test_competing_arrival_in_last_folder_vetoes_pending_retirement(scenario):
    from ish.account_configuration import AccountConfigurationService

    registry, account, mailbox, clock = scenario
    extras = ["Z1", "Z2", "Z3"]
    for folder in extras:
        mailbox.folders[folder] = {}
        mailbox.validities[folder] = mailbox.next_uids[folder] = 1
    configuration = AccountConfigurationService(registry)
    current = configuration.resolve("owner", account)
    configuration.update("owner", account, current.revision, dict(destination_folders=[*DESTINATIONS, *extras]))
    for _ in range(2):
        run_pass(registry, account, mailbox)
        clock[0] += 30
    source, destination = DESTINATIONS[:2]
    original = mailbox.folders[source].pop(1)
    first = mailbox.append(destination, original)
    second = mailbox.append(extras[-1], original)

    mailbox.commands.clear()
    run_pass(registry, account, mailbox)
    assert ("EXAMINE", extras[-1]) not in mailbox.commands
    assert (extras[-1], second) not in observations(registry, account)
    assert inferred_corrections(registry, account) == []
    for _ in range(3):
        clock[0] += 30
        run_pass(registry, account, mailbox)
        assert inferred_corrections(registry, account) == []
    rows = observations(registry, account)
    assert rows[source, 1].absent_checks == 2
    assert rows[destination, first].label == destination
    assert rows[extras[-1], second].label == extras[-1]


def test_embedding_cooldown_does_not_break_verified_mailbox_evidence(scenario):
    from ish.registry_embeddings import activate_new_messages, current_training_binding, training_profile_selection
    from history_fixtures import PROFILE

    registry, account, mailbox, clock = scenario
    activate_new_messages(registry, "owner", account, current_training_binding(registry, "owner", account), PROFILE)

    def verify_mailbox():
        result = run_pass(
            registry, account, mailbox, select_profile=training_profile_selection,
            ensure_embeddings=lambda **_: ({}, {"embedding_rate_wait"}),
        )
        assert result["issues"] == ["embedding_rate_wait"]

    source, destination = DESTINATIONS[:2]
    verify_mailbox()
    clock[0] += 30
    replacement = mailbox.append(destination, mailbox.folders[source].pop(1))
    verify_mailbox()
    clock[0] += 30
    verify_mailbox()
    rows = observations(registry, account)
    assert inferred_corrections(registry, account) == [(rows[source, 1].observation_id,
                                                   rows[destination, replacement].observation_id)]


@pytest.mark.parametrize("recent_hit", [True, False], ids=["verified_prior_range", "first_seen_only"])
def test_source_and_replacement_can_be_verified_on_different_passes(scenario, recent_hit):
    from ish.account_indexing import UID_WINDOW
    from fake_imap import FakeMailboxMessage

    registry, account, mailbox, clock = scenario
    source, destination = DESTINATIONS[:2]
    mailbox.folders[source][UID_WINDOW + 1] = FakeMailboxMessage("High UID", "sender", "", "Separate text")
    mailbox.next_uids[source] = UID_WINDOW + 2
    for _ in range(2 if recent_hit else 3):
        run_pass(registry, account, mailbox)
        clock[0] += 30
    replacement = mailbox.append(destination, mailbox.folders[source].pop(1))
    run_pass(registry, account, mailbox)
    assert inferred_corrections(registry, account) == []
    seen = set()
    for _ in range(4):
        clock[0] += 30
        run_pass(registry, account, mailbox)
        seen.update(inferred_corrections(registry, account))
    rows = observations(registry, account)
    old, new = rows[source, 1], rows[destination, replacement]
    assert old.absent_checks == 2 and new.absent_checks == 0
    assert (old.label, new.label) == (None if recent_hit else source, destination)
    assert seen == ({(old.observation_id, new.observation_id)} if recent_hit else set())
