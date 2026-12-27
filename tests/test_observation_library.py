"""Offline evaluation of observation labels and proposed folder corrections."""

import pytest

from test_account_indexing import register_index_account, run_pass, synthetic_mailbox
from test_training_library import DESTINATIONS


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    """Advance a synthetic wall clock and reopen the same private registry."""
    from ish import account_indexing

    registry, account = register_index_account(tmp_path, monkeypatch)
    mailbox = synthetic_mailbox()
    clock = [1_000.0]
    monkeypatch.setattr(account_indexing.time, "time", lambda: clock[0])
    return registry, account, mailbox, clock


def proposals(registry, account, clock):
    from ish.observation_evidence import proposed_corrections

    return proposed_corrections(registry, "owner", account, now=clock[0], window=300)


def observations(registry, account):
    from ish.index_library import indexed_examples

    return {(copy.folder, copy.uid): copy for copy in indexed_examples(registry, "owner", account, include_library_labels=True)}


def test_genuine_arrival_requires_two_passes_and_survives_restart(scenario):
    registry, account, mailbox, clock = scenario
    source, destination = DESTINATIONS[:2]
    assert run_pass(registry, account, mailbox)["indexed"] == 9
    old = observations(registry, account)[source, 1]
    clock[0] += 60
    new_uid = mailbox.append(destination, mailbox.folders[source].pop(1))
    result = run_pass(registry, account, mailbox)
    assert result["indexed"] == 1
    assert proposals(registry, account, clock) == []
    clock[0] += 60
    registry = type(registry)(registry.path)
    mailbox.commands.clear()
    result = run_pass(registry, account, mailbox)
    assert result["indexed"] == 0
    assert not any(command[0] in ("UID SIZE", "UID FETCH") for command in mailbox.commands)
    rows = observations(registry, account)
    new = rows[destination, new_uid]
    assert proposals(registry, account, clock) == [(old.observation_id, new.observation_id)]
    assert proposals(registry, account, clock) == [(old.observation_id, new.observation_id)]
    assert rows[source, 1].state == new.state == "ambiguous"
    assert rows[source, 1].library_label == source
    assert new.library_label == destination
    with registry._connect(read_only=True) as db:
        assert db.execute("SELECT COUNT(*) FROM index_corrections").fetchone() == (0,)
    clock[0] += 181
    run_pass(registry, account, mailbox)
    assert proposals(registry, account, clock) == []


@pytest.mark.parametrize("event", ["copy_then_delete", "competing_arrival", "competing_source",
                                  "generation_reset", "partial_pass", "initial_discovery"])
def test_insufficient_or_ambiguous_evidence_is_withheld(scenario, monkeypatch, event):
    from ish import account_indexing

    registry, account, mailbox, clock = scenario
    source, destination, competitor = DESTINATIONS[:3]
    original = mailbox.folders[source][1]
    if event == "competing_source":
        extra = mailbox.append(competitor, original)
    if event != "initial_discovery":
        run_pass(registry, account, mailbox)
    clock[0] += 60
    mailbox.append(destination, original)
    if event == "competing_arrival":
        mailbox.append(competitor, original)
    if event == "competing_source":
        mailbox.folders[competitor].pop(extra)
    if event == "generation_reset":
        mailbox.validities[destination] += 1
    if event == "partial_pass":
        with monkeypatch.context() as patch:
            patch.setattr(account_indexing, "FOLDERS_PER_PASS", 9)
            mailbox.folders[source].pop(1)
            run_pass(registry, account, mailbox)
    elif event != "copy_then_delete":
        mailbox.folders[source].pop(1)
        run_pass(registry, account, mailbox)
    else:
        run_pass(registry, account, mailbox)
        mailbox.folders[source].pop(1)
    for _ in range(3):
        clock[0] += 60
        run_pass(registry, account, mailbox)
        assert proposals(registry, account, clock) == []


def test_departure_before_arrival_still_requires_a_later_verification(scenario):
    registry, account, mailbox, clock = scenario
    source, destination = DESTINATIONS[:2]
    run_pass(registry, account, mailbox)
    old = observations(registry, account)[source, 1]
    clock[0] += 60
    original = mailbox.folders[source].pop(1)
    run_pass(registry, account, mailbox)
    clock[0] += 60
    new_uid = mailbox.append(destination, original)
    run_pass(registry, account, mailbox)
    assert proposals(registry, account, clock) == []
    clock[0] += 60
    run_pass(registry, account, mailbox)
    new = observations(registry, account)[destination, new_uid]
    assert proposals(registry, account, clock) == [(old.observation_id, new.observation_id)]


@pytest.mark.parametrize("kind", ["13_folders", "sparse_history"])
def test_normal_rotation_withholds_incomplete_scope_evidence(scenario, kind):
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
        mailbox.folders[folder][UID_WINDOW + 1] = mailbox.folders[folder][1]
        mailbox.next_uids[folder] = UID_WINDOW + 2
    for _ in range(3):
        run_pass(registry, account, mailbox)
        clock[0] += 30
    new_uid = mailbox.append(destination, mailbox.folders[source].pop(1))
    for _ in range(5):
        run_pass(registry, account, mailbox)
        assert proposals(registry, account, clock) == []
        clock[0] += 60
    rows = observations(registry, account)
    assert rows[source, 1].absent_checks == 2 and rows[destination, new_uid].absent_checks == 0
    if kind == "13_folders":
        selected = {command[1] for command in mailbox.commands if command[0] == "EXAMINE"}
        assert set(extra).issubset(selected)
    else:
        assert (folder, UID_WINDOW + 1) in rows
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


@pytest.mark.parametrize("phase", ["pending", "outcome_unknown", "applied"])
def test_ish_placements_are_withheld_but_known_placement_can_be_corrected(scenario, phase):
    registry, account, mailbox, clock = scenario
    source, destination, correction = DESTINATIONS[:3]
    run_pass(registry, account, mailbox)
    old = observations(registry, account)[source, 1]
    clock[0] += 1
    store, operation, item = move_item(registry, account, source, destination, 1)
    new_uid = mailbox.append(destination, mailbox.folders[source].pop(1))
    if phase != "pending":
        assert store.claim(operation, item)
        if phase == "applied":
            assert store.record(operation, item, "acknowledged", destination_uid=new_uid)
            assert store.record(operation, item, "applied", destination_uid=new_uid)
        else:
            assert store.record(operation, item, phase)
        store.finish(operation)
    for _ in range(2):
        clock[0] += 3
        run_pass(registry, account, mailbox)
    placed = observations(registry, account)[destination, new_uid]
    assert old.observation_id != placed.observation_id
    assert placed.library_label is None
    assert proposals(registry, account, clock) == []
    if phase == "applied":
        corrected_uid = mailbox.append(correction, mailbox.folders[destination].pop(new_uid))
        for _ in range(2):
            clock[0] += 60
            run_pass(registry, account, mailbox)
        corrected = observations(registry, account)[correction, corrected_uid]
        assert proposals(registry, account, clock) == [(placed.observation_id, corrected.observation_id)]


def test_explicit_correction_remains_scoped_to_its_observations(scenario):
    from ish.index_library import confirm_correction, indexed_examples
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
    assert proposals(registry, account, clock) == [(old.observation_id, new.observation_id)]
    confirm_correction(registry, "owner", account, old.observation_id, new.observation_id, clock[0],
                       connection=index_connection(mailbox))
    assert proposals(registry, account, clock) == []
    registry = type(registry)(registry.path)
    owned = {entry.observation.observation_id: entry.label for entry in message_library(registry, "owner", account)}
    assert (owned[old.observation_id], owned[new.observation_id], owned[separate.observation_id]) == (
        None, destination, other,
    )
    operating = {copy.observation_id: copy.label for copy in indexed_examples(registry, "owner", account)}
    assert operating[separate.observation_id] is None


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
    assert proposals(registry, account, clock) == []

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
    assert proposals(registry, account, clock) == []


def test_proposals_and_labels_follow_owner_account_and_mailbox_binding(scenario, tmp_path, monkeypatch):
    from ish.account_configuration import AccountConfigurationService, ConfigurationError
    from ish.message_library import message_library
    from ish.observation_evidence import proposed_corrections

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
    assert len(proposals(registry, account, clock)) == 1
    assert proposals(registry, second, clock) == []
    assert proposed_corrections(registry, "other", other, now=clock[0], window=300) == []
    with pytest.raises(ConfigurationError, match="not found"):
        list(message_library(registry, "other", account))
    configuration = AccountConfigurationService(registry)
    current = configuration.resolve("owner", account)
    configuration.update("owner", account, current.revision, dict(username="rebound", password="synthetic"))
    assert proposals(registry, account, clock) == []
    assert list(message_library(registry, "owner", account)) == []
    assert len(list(message_library(registry, "owner", second))) == 9


def test_library_preserves_retained_history_and_labels_across_archive_deactivation(tmp_path, monkeypatch, capsys):
    from ish.message_library import message_library
    from test_account_training import corpus

    registry, account, recovery = corpus(tmp_path, monkeypatch, capsys, 18, 36)
    active = list(message_library(registry, "owner", account))
    assert sum(entry.retained and entry.label is not None for entry in active) == 19
    assert sum(entry.observation is not None and entry.label is not None for entry in active) == 41
    recovery.deactivate(revoke=True)
    reopened = type(registry)(registry.path)
    assert list(message_library(reopened, "owner", account)) == active


def test_established_label_survives_destination_policy_change(scenario):
    from ish.account_configuration import AccountConfigurationService
    from ish.message_library import message_library

    registry, account, mailbox, clock = scenario
    run_pass(registry, account, mailbox)
    folder = DESTINATIONS[0]
    old = observations(registry, account)[folder, 1]
    configuration = AccountConfigurationService(registry)
    current = configuration.resolve("owner", account)
    configuration.update("owner", account, current.revision, dict(destination_folders=list(DESTINATIONS[1:])))
    clock[0] += 60
    run_pass(registry, account, mailbox)
    entries = {item.observation.observation_id: item for item in message_library(registry, "owner", account)}
    assert entries[old.observation_id].label == folder
    assert entries[old.observation_id].observation.label is None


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
    assert rows[source, old_uid].library_label == source
    assert rows[destination, new_uid].library_label == destination
    assert proposals(registry, account, clock) == []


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
    assert proposals(registry, account, clock) == []
