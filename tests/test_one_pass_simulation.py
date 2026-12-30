"""Cover bounded read-only simulation separately from indexed Preview."""

from copy import deepcopy
from threading import Event
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from ish.preview_runner import DEADLINE_SECONDS, PreviewError
from ish.sorting_preview import simulate_sorting, sorting_account_config
from registry_fixtures import message


def simulate(fixture):
    """Run the ephemeral model path also used by the one-pass worker."""
    config, _ = sorting_account_config(fixture.registry, "alice", fixture.accounts[0].id)
    return simulate_sorting(config, monotonic() + DEADLINE_SECONDS)


@pytest.mark.usefixtures("simulation_embeddings")
def test_simulation_refreshes_destination_hierarchy(registry_fixture):
    """Use a new leaf when the previous destination becomes its parent."""
    fixture = registry_fixture
    mailbox = fixture.mailboxes[0]
    before = simulate(fixture)
    first = next(row for row in before["decisions"] if row["uid"] == 1)
    assert first["destination"] == "INBOX/Work/A"

    leaf = "INBOX/Work/A/New"
    mailbox.folders[leaf] = {1: message("Invoice"), 2: message("Invoice")}
    snapshot = deepcopy(mailbox.folders)
    after = simulate(fixture)
    updated = next(row for row in after["decisions"] if row["uid"] == 1)
    assert updated["destination"] == leaf
    assert set(after["_destination_generations"]) == {leaf, "INBOX/Work/B"}
    assert fixture.clients["alice.example.test"].list_folders.call_count == 2
    assert mailbox.folders == snapshot


def test_simulation_distinguishes_empty_sources_and_mailbox_errors(registry_fixture):
    """Separate an empty unread scan from missing or unverifiable mailbox metadata."""
    fixture = registry_fixture
    mailbox = fixture.mailboxes[0]
    for item in mailbox.folders["INBOX"].values():
        item.flags.add(b"\\Seen")
    assert simulate(fixture)["decisions"] == []
    assert mailbox.selections == [("INBOX", True)]

    mailbox.generation = 0
    with pytest.raises(PreviewError, match="uidvalidity_unavailable"):
        simulate(fixture)
    mailbox.generation = 31
    mailbox.folders["Renamed"] = mailbox.folders.pop("INBOX")
    with pytest.raises(PreviewError, match="sources_unavailable"):
        simulate(fixture)

    fixture.clients["alice.example.test"].list_folders.return_value = []
    with pytest.raises(PreviewError, match="discovery_failed"):
        simulate(fixture)
    fixture.embeddings.assert_not_called()


@pytest.mark.parametrize(("override", "reasons"), [
    ({}, {1: "confident", 2: "confident"}),
    ({"ISH_CLASSIFICATION_PROBABILITY_THRESHOLD": "0.9"}, {1: "confident", 2: "low_confidence"}),
    ({"ISH_CLASSIFICATION_RUNNER_UP_GAP_THRESHOLD": "0.6"}, {1: "confident", 2: "ambiguous"}),
], ids=("yaml", "probability", "runner_up_gap"))
@pytest.mark.usefixtures("simulation_embeddings")
def test_simulation_applies_environment_thresholds(registry_fixture, monkeypatch, override, reasons):
    """Apply each override to the same distinct high and borderline predictions."""
    from ish import model_training

    for key, value in override.items():
        monkeypatch.setenv(key, value)
    classifier = Mock(classes_=["INBOX/Work/A", "INBOX/Work/B"])
    # The simulation visits UID 2 before UID 1.
    classifier.predict_proba.return_value = [[0.75, 0.25], [0.96, 0.04]]
    monkeypatch.setattr(model_training, "fit_classifier", Mock(return_value=classifier))
    rows = {row["uid"]: row for row in simulate(registry_fixture)["decisions"]}
    assert {uid: row["confidence"] for uid, row in rows.items()} == {1: 0.96, 2: 0.75}
    assert {uid: row["reason"] for uid, row in rows.items()} == reasons
    assert {uid for uid, row in rows.items() if row["destination"]} == {
        uid for uid, reason in reasons.items() if reason == "confident"
    }


@pytest.mark.parametrize("per_destination", [2, 4], ids=["sparse", "calibrated"])
@pytest.mark.usefixtures("simulation_embeddings")
def test_sorter_and_simulation_fit_and_predict_identically(registry_fixture, monkeypatch, tmp_path, per_destination):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import RandomForestClassifier

    from ish import model_training
    from ish.embedding_store import EMBEDDING_INPUT_PROFILE
    from ish.training_manager import TrainingManager

    fixture = registry_fixture
    mailbox = fixture.mailboxes[0]
    destinations = ["INBOX/Work/A", "INBOX/Work/B"]
    sorter_rows = {}
    for folder, subject, vector in zip(destinations, ["Invoice", "Memo"], [[0., 0.], [1., 1.]]):
        mailbox.folders[folder] = {uid: message(subject) for uid in range(1, per_destination + 1)}
        sorter_rows[folder] = {
            uid: np.array(vector) for uid in range(per_destination, 0, -1)
        }

    imap = SimpleNamespace(search=lambda folder, _: list(sorter_rows[folder]))
    model_file = tmp_path / "sorter-model.pkl"
    sorter = TrainingManager(
        imap_conn_provider=lambda: imap,
        get_embeddings=lambda folder, uids: {uid: sorter_rows[folder][uid] for uid in uids},
        get_cache_embeddings=lambda folder: {},
        model_file=str(model_file),
        max_learn_messages=per_destination,
        exit_event=Event(),
        embedding_profile=EMBEDDING_INPUT_PROFILE,
    )
    sorter_fit = Mock(wraps=sorter._train_classifier)
    monkeypatch.setattr(sorter, "_train_classifier", sorter_fit)
    actual_fit = model_training.fit_classifier
    preview_models = []

    def record_preview_fit(X_train, y_train):
        model = actual_fit(X_train, y_train)
        preview_models.append(model)
        return model

    preview_fit = Mock(side_effect=record_preview_fit)
    monkeypatch.setattr(model_training, "fit_classifier", preview_fit)
    result = simulate(fixture)
    assert result["counts"]["training"] == 2 * per_destination
    assert not model_file.exists()

    sorter_model = sorter.learn_folders(destinations)
    assert model_file.is_file()
    expected = RandomForestClassifier if per_destination == 2 else CalibratedClassifierCV
    assert type(sorter_model) is type(preview_models[0]) is expected
    for preview_rows, sorter_input in zip(preview_fit.call_args.args, sorter_fit.call_args.args):
        np.testing.assert_array_equal(preview_rows, sorter_input)
    probes = [[0., 0.], [0., 1.], [1., 1.]]
    np.testing.assert_allclose(preview_models[0].predict_proba(probes), sorter_model.predict_proba(probes))
    decisions = {item["uid"]: item for item in result["decisions"]}
    assert decisions[1]["confidence"] == pytest.approx(max(sorter_model.predict_proba([probes[0]])[0]))


@pytest.mark.usefixtures("simulation_embeddings")
def test_simulation_bounds_search_training_and_source_fetches(registry_fixture):
    from ish.sorting_preview import MAX_SOURCE_MESSAGES, MAX_TRAINING_PER_DESTINATION, UID_WINDOW

    fixture = registry_fixture
    mailbox = fixture.mailboxes[0]
    for uid in range(UID_WINDOW + 10, UID_WINDOW + 10 + MAX_SOURCE_MESSAGES + 2):
        mailbox.folders["INBOX"][uid] = message("Invoice")
    for folder in ("INBOX/Work/A", "INBOX/Work/B"):
        subject = next(iter(mailbox.folders[folder].values())).subject
        for uid in range(3, MAX_TRAINING_PER_DESTINATION + 4):
            mailbox.folders[folder][uid] = message(subject)

    snapshot = deepcopy(mailbox.folders)
    result = simulate(fixture)
    assert result["limit_reached"]
    counts = result["counts"]
    assert counts["examined"] == MAX_SOURCE_MESSAGES
    assert counts["training"] == 2 * MAX_TRAINING_PER_DESTINATION
    assert sum(len(uids) for folder, uids, _ in mailbox.fetches if folder == "INBOX") <= MAX_SOURCE_MESSAGES
    assert mailbox.searches[0][1][1] == f"52:{UID_WINDOW + 51}"
    assert mailbox.folders == snapshot


@pytest.mark.parametrize("cannot_confirm", [False, True])
def test_simulation_fails_when_uidvalidity_cannot_be_confirmed_after_fetch(registry_fixture, cannot_confirm):
    fixture = registry_fixture
    imap = fixture.clients["alice.example.test"]
    if cannot_confirm:
        imap.folder_status.side_effect = OSError("private provider error")
    else:
        imap.folder_status.return_value = {b"UIDVALIDITY": 32}
    with pytest.raises(PreviewError, match="uidvalidity_unavailable"):
        simulate(fixture)
    fixture.embeddings.assert_not_called()


@pytest.mark.parametrize(("destination_count", "sample_budget"), [(8, 64), (9, 63), (24, 48), (25, None)])
def test_simulation_trains_every_destination_within_budget(registry_fixture, monkeypatch, destination_count, sample_budget):
    """The last class is scored and selectable without writes across both mailboxes."""
    from ish import model_training, sorting_preview

    fixture = registry_fixture
    mailbox, other = fixture.mailboxes
    destinations = [f"INBOX/Work/{index:02d}" for index in range(destination_count)]
    mailbox.folders = {"INBOX": {1: message(f"Class {destination_count - 1}", [b"\\Flagged"])}}
    for index, folder in enumerate(destinations):
        mailbox.folders[folder] = {uid: message(f"Class {index}") for uid in range(1, 11)}
    initial, other_initial = deepcopy(mailbox.folders), deepcopy(other.folders)

    def fake_embeddings(*, input, model, timeout):
        assert len(input) <= 16
        assert 0 < timeout <= sorting_preview.DEADLINE_SECONDS
        return SimpleNamespace(data=[
            SimpleNamespace(index=i, embedding=[float(text.split("Subject: Class ")[1].splitlines()[0])] * 12)
            for i, text in enumerate(input)
        ])

    fixture.embeddings.side_effect = fake_embeddings
    fit = Mock(wraps=model_training.fit_classifier)
    monkeypatch.setattr(model_training, "fit_classifier", fit)
    monkeypatch.setenv("ISH_CLASSIFICATION_PROBABILITY_THRESHOLD", "0.4")
    monkeypatch.setenv("ISH_CLASSIFICATION_RUNNER_UP_GAP_THRESHOLD", "0.1")
    if sample_budget is None:
        with pytest.raises(PreviewError, match="destination_limit_exceeded"):
            simulate(fixture)
        fixture.embeddings.assert_not_called()
        fit.assert_not_called()
        assert {folder for folder, _, _ in mailbox.fetches} == {"INBOX"}
    else:
        result = simulate(fixture)
        assert result["counts"] == {"examined": 1, "proposed": 1, "skipped": 0, "training": sample_budget}
        decision, = result["decisions"]
        assert decision["destination"] == destinations[-1] and "proposal_id" not in decision
        assert set(fit.call_args.args[1]) == set(destinations)
        assert result["limit_reached"]
    assert mailbox.folders == initial and other.folders == other_initial
    assert all(readonly for _, readonly in mailbox.selections)
    assert all(field.startswith(b"BODY.PEEK[") for _, _, fields in mailbox.fetches for field in fields)
    assert other.selections == []
    imap = fixture.clients["alice.example.test"]
    writes = {"move", "copy", "set_flags", "add_flags", "remove_flags", "expunge"}
    assert writes.isdisjoint(entry[0] for entry in imap.mock_calls)


def test_simulation_rejects_sparse_ninth_destination_instead_of_dropping_it(registry_fixture):
    fixture = registry_fixture
    mailbox = fixture.mailboxes[0]
    for index in range(7):
        mailbox.folders[f"INBOX/Work/Z{index}"] = {1: message("Invoice"), 2: message("Invoice")}
    mailbox.folders["INBOX/Work/Z6"].pop(2)
    initial = deepcopy(mailbox.folders)
    with pytest.raises(PreviewError, match="training_unavailable"):
        simulate(fixture)
    assert "INBOX/Work/Z6" in {folder for folder, _, _ in mailbox.fetches}
    fixture.embeddings.assert_not_called()
    assert mailbox.folders == initial
