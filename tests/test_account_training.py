"""Offline corpus, evaluation and restart checks for registry training."""

import hashlib
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from fake_imap import FakeMailboxMessage
from ish.account_indexing import _commit_window
from ish.account_mailbox import mailbox_binding
from ish.embedding_compatibility import PROFILES
from ish.registry_embeddings import activate_new_messages, current_training_binding, update_embeddings
from ish.index_library import confirm_correction, initialize_library, scoped_id
from ish.message import Message
from test_account_indexing import index_connection, register_index_account, synthetic_mailbox
from history_fixtures import DESTINATIONS, LEGACY_SCHEMA, PROFILE, converter_module


_INSERT_OBSERVATION = """INSERT INTO index_observations
    (scope, folder, validity, uid, hash, first_seen, absent) VALUES (?, ?, 1, ?, ?, ?, ?)"""


def vector(number, label):
    """Make deterministic, distinct vectors with a learnable folder signal."""
    result = np.zeros(1536, dtype="<f8")
    result[label] = 1
    result[9] = number / 100_000
    return result


def corpus(tmp_path, monkeypatch, capsys, historical, indexed, *, configure=None, seed_history=True, folder_count=2):
    """Seed the index output and migrate an authentic v0.1.1 cache schema."""
    registry, account = register_index_account(tmp_path, monkeypatch)
    if configure is not None:
        configure(registry, account)
    profile = PROFILES[PROFILE]
    moved = Message(None, "sender@example.test", None, "Correct me", "manual transition")
    archive = [(Message(None, "sender@example.test", None, str(i), f"Archive body {i}"), i % folder_count)
               for i in range(historical)] + [(moved, 0), (Message(None, "", None, "Unlabeled", "missing label"), None)]
    source = tmp_path / "cache.sqlite"
    with sqlite3.connect(source) as db:
        db.executescript(LEGACY_SCHEMA)
        for i, (message, label) in enumerate(archive):
            key = message.hash()
            db.execute("INSERT INTO messages_content VALUES (?, ?, ?, ?, ?)",
                       (key, message.from_addr, message.to_addr, message.subject, message.body))
            if label is not None:
                db.execute("INSERT INTO folder_messages VALUES (?, ?, ?)", (DESTINATIONS[label], i + 1, key))
    source.chmod(0o600)
    result = converter_module().convert_history(
        registry, "owner", account, source, host="imap.example.test", username="mail@example.test",
        destinations=DESTINATIONS,
    )
    assert result["status"] == "imported"
    capsys.readouterr()
    binding = current_training_binding(registry, "owner", account)
    activate_new_messages(registry, "owner", account, binding, PROFILE)

    indexed_messages = {folder: {} for folder in DESTINATIONS}
    for i in range(indexed + 3):
        indexed_messages[DESTINATIONS[i % folder_count]][i + 10] = Message(
            i + 10, 'sender@example.test', None, str(i), f'Indexed body {i}',
        )
    with registry._connect() as db:
        initialize_library(db)
        scope, settings = scoped_id(db, registry, "owner", account, create=True)
        assert mailbox_binding(settings.values) == binding
        embedding_scope, = db.execute("SELECT id FROM training_embedding_scopes").fetchone()
        db.executemany("INSERT INTO index_folders (scope, name, revision, eligible, listed, verified, validity) "
                       "VALUES (?, ?, ?, 1, 1, 1, 1)", ((scope, folder, settings.revision) for folder in DESTINATIONS))
    for folder, messages in indexed_messages.items():
        if not messages:
            continue
        end = max(messages)
        _commit_window(registry, "owner", account, settings.revision, scope, folder, 1, end, end,
                       1, end, messages, messages, (), reconcile=False, verified=True)

    with registry._connect() as db:
        for i, (message, label) in enumerate(archive):
            if label is not None and seed_history:
                raw = vector(i, label if message != moved else 1).tobytes()
                digest = hashlib.sha256(profile.text(message).encode()).hexdigest()
                db.execute("INSERT INTO generated_training_vectors VALUES (?, ?, ?, ?, ?)",
                           (embedding_scope, PROFILE, digest, raw, hashlib.sha256(raw).hexdigest()))
        for i in range(indexed + 3):
            label = i % folder_count
            message = indexed_messages[DESTINATIONS[label]][i + 10]
            if i == indexed + 2:
                db.execute(_INSERT_OBSERVATION,
                           (scope, DESTINATIONS[(label + 1) % folder_count], i + 10, message.hash(), i, 0))
            if i == indexed:
                continue
            raw = vector(historical + 1 + i, label).tobytes()
            digest = hashlib.sha256(profile.text(message).encode()).hexdigest()
            db.execute("INSERT INTO generated_training_vectors VALUES (?, ?, ?, ?, ?)",
                       (embedding_scope, PROFILE, digest, raw,
                        hashlib.sha256(raw).hexdigest() if i != indexed + 1 else "invalid"))
        key = moved.hash()
        db.execute("INSERT OR IGNORE INTO index_content VALUES (?, ?, ?)",
                   (scope, key, json.dumps([moved.from_addr, moved.to_addr, moved.subject, moved.body])))
        old = db.execute(_INSERT_OBSERVATION, (scope, DESTINATIONS[0], 2, key, 1, 2)).lastrowid
        new = db.execute(_INSERT_OBSERVATION, (scope, DESTINATIONS[1], 2, key, 2, 0)).lastrowid

    mailbox = synthetic_mailbox()
    mailbox.append(DESTINATIONS[1], FakeMailboxMessage(moved.subject, moved.from_addr, "", moved.body))
    assert not mailbox.folders["INBOX"]
    assert {message.body for message, _ in archive[:historical]}.isdisjoint(
        item.body for rows in mailbox.folders.values() for item in rows.values()
    )
    confirm_correction(registry, "owner", account, old, new, 3, connection=index_connection(mailbox))
    for file in tmp_path.glob("*.yaml"):
        file.unlink()
    return registry, account, binding


@pytest.mark.parametrize("historical,indexed", [(3400, 15999), (0, 36)],
                         ids=("capacity_16000_pre_split", "small_offline_corpus"))
def test_fit_and_evaluate_offline(tmp_path, monkeypatch, capsys, historical, indexed):
    """Measure rows reaching the real forest fit and held-out evaluation."""
    from sklearn.ensemble import RandomForestClassifier
    from ish.account_training import AccountTraining

    registry, account, _ = corpus(tmp_path, monkeypatch, capsys, historical, indexed, folder_count=9 if historical else 2)
    shapes = []
    fit = RandomForestClassifier.fit

    def observe_fit(self, matrix, labels, **kwargs):
        shapes.append(matrix.shape)
        return fit(self, matrix, labels, **kwargs)

    monkeypatch.setattr(RandomForestClassifier, "fit", observe_fit)
    monkeypatch.setattr("imapclient.IMAPClient", lambda *a, **k: pytest.fail("unexpected IMAP use"))
    monkeypatch.setattr("openai.OpenAI", lambda *a, **k: pytest.fail("unexpected provider use"))
    service = AccountTraining(registry, "owner", account)
    report = service.run(force=True)
    print(json.dumps(report, sort_keys=True))
    eligible = indexed + 3
    assert report["status"] == "published"
    assert report["retained"] == historical + 2
    assert report["indexed"] == indexed + 6
    expected = {"missing_label": 1, "missing_vector": 2, "retired": 1, "history_reserved": 1}
    if historical:
        expected["history_surplus"] = historical
    assert report["excluded"] == expected
    assert report["eligible"] == eligible
    assert report["fit"] + report["held_out"] == eligible
    assert shapes == [(report["fit"], 1536)]
    assert report["eligible_by_source"] == {
        "observed": indexed + 2,
        "manual_correction": 1,
    }
    assert sum(folder["fit"] for folder in report["folders"].values()) == report["fit"]
    assert sum(folder["held_out"] for folder in report["folders"].values()) == report["held_out"]
    assert set(report["folders"]) == set(DESTINATIONS if historical else DESTINATIONS[:2])
    assert report["evaluation_method"] == "base-input-groups-v2"
    if historical:
        assert report["accuracy"] >= 0.95
        assert all(folder["recall"] >= 0.9 for folder in report["folders"].values())
        assert (report["eligible"], report["fit"], report["held_out"]) == (16_002, 12_002, 4_000)
    assert AccountTraining(registry, "owner", account).run()["status"] == "not_due"


def test_schedule_restart_and_failure_recovery(tmp_path, monkeypatch, capsys):
    """Keep the saved model and clock through same-account contention and failures."""
    from ish import account_training
    from ish.account_training import AccountTraining

    registry, account, _ = corpus(tmp_path, monkeypatch, capsys, 0, 36)
    now = 100
    service = AccountTraining(registry, "owner", account, clock=lambda: now)
    first = service.run()
    assert first["published_at"] == 100
    restart = AccountTraining(type(registry)(registry.path), "owner", account, clock=lambda: now)
    assert restart.run()["next_at"] == 86_500
    assert restart.report() == first
    now = 109
    assert restart.run(interval=10) == {"status": "not_due", "next_at": 110}
    now = 110
    evaluate = account_training._evaluate

    def fail(*args):
        assert restart.run(force=True) == {"status": "training_busy"}
        with registry._connect() as db:
            db.execute("BEGIN IMMEDIATE")
        raise RuntimeError("synthetic fitting failure")

    with monkeypatch.context() as patch:
        patch.setattr(account_training, "_evaluate", fail)
        assert service.run(interval=10)["status"] == "fit_failed"
    assert restart.report() == first

    with registry._connect() as db:
        model, = db.execute("SELECT model FROM account_training_models").fetchone()
        db.execute("""CREATE TRIGGER reject_model BEFORE UPDATE ON account_training_models
                      BEGIN SELECT RAISE(ABORT, 'fixture publication failure'); END""")
    assert service.run(interval=10)["status"] == "publication_failed"
    with registry._connect() as db:
        assert db.execute("SELECT model FROM account_training_models").fetchone() == (model,)
        db.execute("DROP TRIGGER reject_model")
    assert restart.report() == first

    def unrelated_write(*args):
        with registry._connect() as db:
            db.execute("INSERT INTO owners (id) VALUES ('unrelated')")
        return evaluate(*args)

    monkeypatch.setattr(account_training, "_evaluate", unrelated_write)
    second = restart.run(interval=10)
    assert second["status"] == "published" and second["published_at"] == 110
    assert restart.report() == second


@pytest.mark.parametrize("change", ["corpus", "rebuild", "rebind", "membership"])
def test_changed_inputs_during_fit_are_not_published(tmp_path, monkeypatch, capsys, change):
    """Reject revised examples and remove access to incompatible publications."""
    from ish import account_training
    from ish.account_training import AccountTraining

    registry, account, binding = corpus(tmp_path, monkeypatch, capsys, 0, 36)
    service = AccountTraining(registry, "owner", account)
    if change == "membership":
        with registry._connect() as db:
            db.execute("UPDATE index_observations SET absent=2 WHERE uid=10")
    first = service.run()
    evaluate = account_training._evaluate

    def update(*args):
        if change == "corpus":
            with registry._connect() as db:
                db.execute("DELETE FROM generated_training_vectors WHERE input_digest=("
                           "SELECT input_digest FROM generated_training_vectors WHERE digest<>'invalid' LIMIT 1)")
        elif change == "membership":
            # Swap a base row and its same-folder supplement without changing any source counts.
            with registry._connect() as db:
                db.execute("UPDATE index_observations SET absent=2-absent WHERE uid IN (10,12)")
        elif change == "rebuild":
            update_embeddings(registry, "owner", account, binding, "rebuild")
        else:
            config = service.config.resolve("owner", account)
            service.config.update("owner", account, config.revision, dict(username="bound-again", password="test"))
        return evaluate(*args)

    monkeypatch.setattr(account_training, "_evaluate", update)
    assert service.run(force=True)["status"] == "stale_inputs"
    with registry._connect() as db:
        assert db.execute("SELECT report FROM account_training_models").fetchone() == (json.dumps(first),)
    if change in ("corpus", "membership"):
        assert service.report() == first
    else:
        assert service.report()["status"] == "no_compatible_model"
        after = service.run(force=True)
        if change == "rebind":
            assert after["status"] == "inactive_profile"
            assert after["retained"] == after["indexed"] == 0
        else:
            assert after["status"] == "insufficient_examples" and after["eligible"] == 0


def test_overlapping_uids_and_ish_move_are_isolated(tmp_path, monkeypatch, capsys):
    """Train in one mailbox while two other accounts index the same copy IDs."""
    from ish import account_indexing
    from ish.account_training import AccountTraining
    from ish.account_configuration import ConfigurationError
    from ish.move_store import MoveStore
    from test_account_indexing import run_pass

    clock = [1_000]
    monkeypatch.setattr(account_indexing.time, "time", lambda: clock[0])
    registry, account, _ = corpus(tmp_path, monkeypatch, capsys, 0, 36)
    for owner, username in (("owner", "second@example.test"), ("other", "mail@example.test")):
        _, other = register_index_account(tmp_path, monkeypatch, owner=owner, username=username)
        mailbox = synthetic_mailbox()
        mailbox.append(DESTINATIONS[1], mailbox.folders[DESTINATIONS[1]][1])
        assert run_pass(registry, other, mailbox, owner=owner)["status"] == "complete"
        service = AccountTraining(registry, owner, other)
        binding = mailbox_binding(service.config.resolve(owner, other).values)
        activate_new_messages(registry, owner, other, binding, PROFILE)
        result = service.run()
        assert result["status"] == "insufficient_examples"
        assert result["retained"] == 0 and result["indexed"] == 10 and result["eligible"] == 0
    with pytest.raises(ConfigurationError, match="not found"):
        AccountTraining(registry, "other", account).report()

    original = AccountTraining(registry, "owner", account)
    config = original.config.resolve("owner", account)
    binding = mailbox_binding(config.values)
    store = MoveStore(registry)
    # The independent filings were observed before the receipt could exist.
    clock[0] += 30
    result = store.publish("owner", account, {
        "_mailbox_binding": binding, "_configuration_revision": config.revision,
        "_destination_generations": {DESTINATIONS[0]: 1}, "decisions": [
            {"source_folder": "INBOX", "uidvalidity": 1, "uid": 1, "destination": DESTINATIONS[0]},
        ],
    }, automatic=True)
    operation, _ = store.start("owner", account, result["preview_id"],
                              [result["decisions"][0]["proposal_id"]], "fixture", automatic=True)
    assert store.claim(operation, result["decisions"][0])
    assert store.record(operation, result["decisions"][0], "acknowledged", destination_uid=10)
    assert store.record(operation, result["decisions"][0], "applied", destination_uid=10)
    report = original.run()
    assert report["status"] == "published"
    assert report["excluded"]["ish_move"] == 1
    assert report["eligible"] == 38


def test_cli_runs_without_yaml(tmp_path, monkeypatch, capsys):
    """Run the packaged CLI dispatch on an imported registry with no YAML."""
    import sys

    from ish.cli import main

    registry, account, _ = corpus(tmp_path, monkeypatch, capsys, 0, 36)
    monkeypatch.setenv("ISH_CONFIG_PATH", str(tmp_path / "missing.yaml"))
    arguments = ["ish", "train", "--registry", str(registry.path), "--owner", "owner", "--account", account]
    for command in ("once", "report"):
        monkeypatch.setattr(sys, "argv", arguments + [command])
        with pytest.raises(SystemExit) as result:
            main()
        assert result.value.code == 0
        assert json.loads(capsys.readouterr().out)["eligible"] == 39


def test_exact_embedding_inputs_only_enter_one_partition(tmp_path, monkeypatch, capsys):
    """Keep independent labels for a shared input and use the same split group."""
    from ish.account_training import AccountTraining

    registry, account, _ = corpus(tmp_path, monkeypatch, capsys, 0, 36)
    with registry._connect() as db:
        scope, = db.execute("SELECT id FROM index_scopes").fetchone()
        for uid, body_number, folder in ((99, 0, DESTINATIONS[0]), (100, 1, DESTINATIONS[2])):
            message = Message(uid, "different@example.test", None, "Duplicate input", f"Indexed body {body_number}")
            key = message.hash()
            db.execute("INSERT INTO index_content VALUES (?, ?, ?)", (scope, key, json.dumps(
                [message.from_addr, message.to_addr, message.subject, message.body],
            )))
            db.execute(_INSERT_OBSERVATION, (scope, folder, uid, key, 0, 0))
    from ish.training_corpus import collect

    service = AccountTraining(registry, "owner", account)
    with registry._connect(read_only=True) as db:
        scope, index, config = service._scope(db)
        base = collect(db, "owner", account, scope, index, config)
        labels, groups = base.labels, base.inputs
    assert any({label for label, key in zip(labels, groups) if key == group}
               >= {DESTINATIONS[1], DESTINATIONS[2]} for group in groups)
    report = service.run()
    assert report["status"] == "published"
    assert report["eligible"] == 41
    assert report["destination_assessment"][DESTINATIONS[2]]["eligible"] == 1


def test_replacement_profile_reuses_staged_vectors_and_keeps_old_model_until_publish(tmp_path, monkeypatch, capsys):
    from ish.account_cli import main
    from ish.account_training import AccountTraining
    from ish.registry_embeddings import EmbeddingService

    registry, account, binding = corpus(tmp_path, monkeypatch, capsys, 0, 36)
    trainer = AccountTraining(registry, "owner", account, clock=lambda: 100)
    first = trainer.run()
    target = "openai/structured-message-v1/text-embedding-3-small/v1"
    with registry._connect() as db:
        db.execute("""INSERT INTO embedding_claims (scope_id, profile, input_digest, token)
                      SELECT id, active_profile, 'uncertain-input', 'unresolved' FROM training_embedding_scopes""")
        saved = db.execute("SELECT COUNT(*) FROM generated_training_vectors").fetchone()
    assert main(["training-embeddings", "--registry", str(registry.path), "--owner", "owner",
                 "--account", account, "--profile", target, "rebuild", "--binding", binding]) == 1
    assert "active profile" in capsys.readouterr().err
    with registry._connect(read_only=True) as db:
        assert db.execute("SELECT COUNT(*) FROM generated_training_vectors").fetchone() == saved
        assert db.execute("SELECT token FROM embedding_claims").fetchall() == [("unresolved",)]
        assert db.execute("SELECT generation FROM training_embedding_scopes").fetchone() == (
            first["compatibility"]["generation"],
        )
    assert trainer.report() == first
    assert trainer.run(candidate_profile=target)["status"] == "insufficient_examples"
    assert trainer.report() == first
    assert trainer.run() == {"status": "not_due", "next_at": 86_500}
    sends = []

    def send(profile, texts):
        assert profile.id == target
        sends.append(texts)
        return [vector(position, position % 9) for position, _ in enumerate(texts)]

    def page(after=""):
        service = EmbeddingService(embed=send, allow_provider=True, limit=20)
        return service.fill(registry, "owner", account, binding, target, "indexed", after, 20)

    filled = page()
    assert filled["created"] == 20
    assert page()["reused"] == 20
    assert page(filled["next_after"])["created"] >= 16
    assert len(sends) == 2
    assert trainer.report() == first
    replaced = trainer.run(candidate_profile=target)
    assert replaced["status"] == "published" and replaced["compatibility"]["profile"] == target
    assert replaced["compatibility"]["generation"] == first["compatibility"]["generation"] + 1
    assert trainer.report() == replaced
    assert activate_new_messages(registry, "owner", account, binding, target)["generation"] == (
        replaced["compatibility"]["generation"]
    )


@pytest.mark.parametrize("replacement", ["malformed", None])
def test_scheduled_training_skips_damaged_scoped_input(tmp_path, monkeypatch, capsys, replacement):
    from ish.account_training import AccountTraining

    registry, account, _ = corpus(tmp_path, monkeypatch, capsys, 0, 36)
    now = [100]
    trainer = AccountTraining(registry, "owner", account, clock=lambda: now[0])
    first = trainer.run()
    with registry._connect() as db:
        key, payload = db.execute(
            "SELECT hash, payload FROM index_content WHERE json_extract(payload, '$[3]')='Indexed body 0'",
        ).fetchone()
        if replacement is None:
            fields = json.loads(payload)
            fields[-1] = "Indexed body 1"
            replacement = json.dumps(fields)
        db.execute("UPDATE index_content SET payload=? WHERE hash=?", (replacement, key))
    now[0] = 86_500
    second = trainer.run()
    assert second["status"] == "published" and second["eligible"] == first["eligible"] - 1
    assert second["excluded"]["incompatible_input"] == 1
    assert second["folders"][DESTINATIONS[1]]["eligible"] == first["folders"][DESTINATIONS[1]]["eligible"]


def test_destination_minimums_and_publication_across_restarts(tmp_path, monkeypatch, capsys):
    """Report each stage of qualification and retain a working model on a skip."""
    from ish.account_training import AccountTraining

    registry, account, _ = corpus(tmp_path, monkeypatch, capsys, 0, 36)
    folder = DESTINATIONS[2]
    trainer = AccountTraining(registry, "owner", account)
    baseline = trainer.run(force=True)
    assert baseline["destinations"] == list(DESTINATIONS[:2])
    assessment = baseline["destination_assessment"][folder]
    assert (assessment["eligible"], assessment["reason"], assessment["previously_deferred"]) == (
        0, "insufficient_messages", None,
    )
    with registry._connect() as db:
        scope, = db.execute("SELECT id FROM index_scopes").fetchone()
        first, second = [row[0] for row in db.execute(
            "SELECT hash FROM index_observations WHERE folder=? ORDER BY uid LIMIT 2", (DESTINATIONS[0],),
        )]
        db.executemany(_INSERT_OBSERVATION, ((scope, folder, uid, first, 5, 0) for uid in range(1, 10)))

    trainer = AccountTraining(type(registry)(registry.path), "owner", account)
    assessment = trainer.run(force=True)["destination_assessment"][folder]
    assert (assessment["eligible"], assessment["reason"], assessment["repeated_deferral"]) == (
        9, "insufficient_messages", True,
    )
    with registry._connect() as db:
        db.execute(_INSERT_OBSERVATION, (scope, folder, 10, first, 6, 0))
    assessment = trainer.run(force=True)["destination_assessment"][folder]
    assert (assessment["eligible"], assessment["groups"], assessment["reason"]) == (10, 1, "insufficient_groups")

    with registry._connect() as db:
        db.execute("UPDATE index_observations SET hash=? WHERE folder=? AND uid=10", (second, folder))
    published = trainer.run(force=True)
    assert published["destinations"] == list(DESTINATIONS[:3])
    assessment = published["destination_assessment"][folder]
    assert assessment["eligible"] == 10 and assessment["groups"] == 2 and assessment["reason"] is None
    assert assessment["fit"] + assessment["held_out"] == 10
    assert assessment["fit"] and assessment["held_out"]

    with registry._connect() as db:
        db.execute("DELETE FROM index_observations WHERE folder=? AND uid=10", (folder,))
    replaced = trainer.run(force=True)
    assert replaced["destinations"] == list(DESTINATIONS[:2])
    assert replaced["destination_assessment"][folder]["reason"] == "insufficient_messages"
    with registry._connect() as db:
        db.execute("UPDATE index_observations SET filing_eligible=0 WHERE folder=?", (DESTINATIONS[1],))
    skipped = trainer.run(force=True)
    assert skipped["status"] == "insufficient_examples"
    assert skipped["destination_assessment"][DESTINATIONS[1]]["reason"] == "insufficient_messages"
    assert trainer.report() == replaced
    assert trainer.run()["next_at"] == replaced["published_at"] + 86_400


def test_split_retry_protects_working_classes_on_the_third_publication(tmp_path, monkeypatch, capsys):
    """Keep recovered classes across restarts and preserve a model during a later conflict."""
    from ish.account_training import AccountTraining

    registry, account, _ = corpus(tmp_path, monkeypatch, capsys, 0, 36, seed_history=False)
    first, second, third, fourth = DESTINATIONS[:4]

    def assign(pairs):
        with registry._connect() as db:
            scope, = db.execute("SELECT id FROM index_scopes").fetchone()
            rows = db.execute(
                """SELECT hash, json_extract(payload, '$[3]') FROM index_content
                   WHERE json_extract(payload, '$[3]') IN ('Indexed body 0', 'Indexed body 1',
                                                          'Indexed body 2', 'Indexed body 3')""",
            )
            keys = [key for key, _ in sorted(rows, key=lambda row: hashlib.sha256(row[1].encode()).digest())]
            db.execute("DELETE FROM index_corrections")
            db.execute("DELETE FROM index_observations")
            db.executemany(_INSERT_OBSERVATION, (
                (scope, folder, uid, keys[group], 5, 0)
                for folder, groups in pairs.items()
                for uid, group in enumerate([group for group in groups for _ in range(5)], 1)
            ))

    def restart():
        return AccountTraining(type(registry)(registry.path), "owner", account)

    assign({first: (0, 1), second: (2, 3), third: (0, 2), fourth: (1, 3)})
    initial = restart().run(force=True)
    assert initial["destinations"] == [first, second]
    assert initial["destination_assessment"][third]["reason"] == "split_conflict"
    recovered = restart().run(force=True)
    assert recovered["destinations"] == [first, second, third, fourth]
    stable = restart().run(force=True)
    assert stable["status"] == "published" and stable["destinations"] == recovered["destinations"]

    assign({first: (0, 1), second: (1, 2), third: (0, 2)})
    trainer = restart()
    result = trainer.run(force=True)
    assert result["status"] == "established_split_conflict"
    outcomes = result["destination_assessment"]
    conflict, = [folder for folder in (first, second, third) if outcomes[folder]["reason"] == "split_conflict"]
    assert outcomes[conflict]["eligible"] == 10
    assert outcomes[fourth]["reason"] == "insufficient_messages"
    assert trainer.report() == stable
    assert trainer.run()["next_at"] == stable["published_at"] + 86_400


def test_unresolved_retained_states_never_supply_a_training_label(tmp_path, monkeypatch, capsys):
    """Treat the import state as authoritative when a verified vector happens to exist."""
    from ish.account_training import AccountTraining
    from ish.message_library import message_library

    registry, account, _ = corpus(tmp_path, monkeypatch, capsys, 18, 36)
    trainer = AccountTraining(registry, "owner", account)
    baseline = trainer.run(force=True)
    records = [row for row in message_library(registry, "owner", account)
               if row.retained and row.state == "imported" and row.message.body.startswith("Archive body")][:3]
    assert baseline["eligible_by_source"]["retained"] == 18
    assert len(records) == 3 and all(record.label for record in records)
    states = ("unmapped", "not_destination", "ambiguous")
    with registry._connect() as db:
        db.executemany("UPDATE training_labels SET state=? WHERE msg_hash=?",
                       ((state, record.key) for state, record in zip(states, records, strict=True)))
    checked = trainer.run(force=True)
    assert checked["status"] == "published"
    assert checked["eligible_by_source"]["retained"] == 15
    excluded = {row.state: row.label for row in message_library(registry, "owner", account)
                if row.retained and row.state in states}
    assert excluded == dict.fromkeys(states)


def test_supplement_after_split_keeps_holdout_and_prefers_index(tmp_path, monkeypatch, capsys):
    """Use one verified input once, only for the fit of a qualifying folder."""
    from ish import account_training

    registry, account, _ = corpus(tmp_path, monkeypatch, capsys, 440, 36)
    service = account_training.AccountTraining(registry, "owner", account)
    first, second, empty = DESTINATIONS[:3]
    with registry._connect() as db:
        scope, = db.execute("SELECT id FROM index_scopes").fetchone()
        keys = [db.execute("SELECT hash FROM index_content WHERE json_extract(payload,'$[3]')=?",
                           (f"Archive body {i}",)).fetchone()[0] for i in range(5)]
        # Matching history, conflicting history, one absence, current and history-only folder.
        db.executemany(_INSERT_OBSERVATION, [
            (scope, first, 101, keys[0], 0, 2), (scope, first, 102, keys[1], 0, 2),
            (scope, second, 103, keys[2], 0, 1), (scope, first, 104, keys[3], 0, 0),
        ])
        db.execute("UPDATE training_labels SET folder=? WHERE msg_hash=?", (empty, keys[4]))
        db.execute("UPDATE index_observations SET absent=2 WHERE uid=2")
    evaluate = account_training._evaluate
    partitions = []

    def inspect(vectors, labels, counts, fit, held, config):
        partitions.append(([vectors[i].tobytes() for i in fit], [vectors[i].tobytes() for i in held]))
        assert not set(partitions[-1][0]).intersection(partitions[-1][1])
        return evaluate(vectors, labels, counts, fit, held, config)

    monkeypatch.setattr(account_training, "_evaluate", inspect)
    report = service.run(force=True)
    assert report["status"] == "published" and report["fit"] == 400
    assert report["eligible_by_source"]["manual_correction"] == 1
    assert report["excluded"]["history_conflict"] == 2
    assert report["excluded"]["history_reserved"] == 3
    assert report["excluded"]["history_duplicate"] == 1
    assert report["excluded"]["temporary_absence"] == 1
    assert report["destination_assessment"][empty]["eligible"] == 0
    assert report["destination_assessment"][empty]["reason"] == "insufficient_messages"
    assert report["destination_assessment"][first]["indexed_supplements"] == 1
    assert all(report["destination_assessment"][folder]["fit"] == 200 for folder in (first, second))
    assert all(row["fit"] + row["held_out"] == row["eligible"] for row in report["folders"].values())
    assert partitions[-1][0].count(vector(0, 0).tobytes()) == 1
    assert service.run(force=True)["corpus_digest"] == report["corpus_digest"]
    assert partitions[0] == partitions[1]
    with registry._connect() as db:
        db.execute("UPDATE training_labels SET state='unmapped'")
    reduced = service.run(force=True)
    assert reduced["held_out"] == report["held_out"] and partitions[0][1] == partitions[-1][1]
    with registry._connect() as db:
        db.execute("UPDATE index_folders SET validity=2 WHERE name=?", (first,))
    changed = service.run(force=True)
    assert changed["status"] == "insufficient_examples"
    assert changed["excluded"]["old_generation"] > 0
    assert service.report()["status"] == "no_compatible_model"


@pytest.mark.parametrize("loss", ["minimum", "groups", "mixed"])
def test_temporary_absence_protects_only_recoverable_established_classes(tmp_path, monkeypatch, capsys, loss):
    """Protect the prior model only while restoring verified absences would suffice."""
    from ish.account_training import AccountTraining

    registry, account, _ = corpus(tmp_path, monkeypatch, capsys, 18, 36)
    folder = DESTINATIONS[2]
    with registry._connect() as db:
        scope, = db.execute("SELECT id FROM index_scopes").fetchone()
        a, b = [row[0] for row in db.execute(
            "SELECT hash FROM index_observations WHERE folder=? ORDER BY uid LIMIT 2", (DESTINATIONS[0],),
        )]
        db.executemany(_INSERT_OBSERVATION, (
            (scope, folder, uid, a if uid != 1 else b, 0, 0) for uid in range(1, 12 if loss == "groups" else 11)
        ))
    service = AccountTraining(registry, "owner", account)
    original = service.run(force=True)
    assert folder in original["destinations"]

    def refresh(absent):
        with registry._connect() as db:
            db.execute("UPDATE index_observations SET absent=? WHERE folder=? AND uid=1", (absent, folder))
            if loss == "mixed":
                db.execute("UPDATE index_observations SET filing_eligible=0 WHERE folder=?", (DESTINATIONS[0],))
        return AccountTraining(type(registry)(registry.path), "owner", account).run(force=True)

    result = refresh(1)
    if loss == "mixed":
        assert result["status"] == "insufficient_examples"
        return
    assert result["status"] == "established_temporary_absence"
    assert service.report() == original
    assert refresh(0)["status"] == "published"
    confirmed = refresh(2)
    assert confirmed["status"] == "published" and folder not in confirmed["destinations"]


def test_only_eligible_observations_can_reserve_or_conflict_with_imports(tmp_path, monkeypatch, capsys):
    """Ignore stale generations and removed destinations before comparing exact inputs."""
    from ish.account_training import AccountTraining

    registry, account, _ = corpus(tmp_path, monkeypatch, capsys, 18, 36)
    target, _, stale, removed, sparse = DESTINATIONS[:5]
    with registry._connect() as db:
        scope, = db.execute("SELECT id FROM index_scopes").fetchone()
        for uid, (folder, absent) in enumerate(((stale, 0), (stale, 2), (removed, 0), (removed, 2),
                                                (sparse, 0), (sparse, 1)), 1):
            key, = db.execute("SELECT hash FROM index_content WHERE json_extract(payload,'$[3]')=?",
                              (f"Archive body {uid * 2}",)).fetchone()
            db.execute(_INSERT_OBSERVATION, (scope, folder, uid, key, 0, absent))
        db.execute("UPDATE index_folders SET validity=2 WHERE name=?", (stale,))
        db.execute("UPDATE index_folders SET listed=0 WHERE name=?", (removed,))
    report = AccountTraining(registry, "owner", account).run(force=True)
    # Of nine eligible imports, only the two in the sparse current generation are reserved.
    assert report["destination_assessment"][target]["retained_supplements"] == 7
    assert report["destination_assessment"][sparse]["reason"] == "insufficient_messages"
    assert report["excluded"]["old_generation"] == 2
    assert report["excluded"]["ineligible_destination"] == 2


def test_request_saved_training(tmp_path, monkeypatch, capsys):
    """Role overrides must not strand a saved request across discovery and trainer restarts."""
    from ish.account_indexing import _discover
    from ish.preview_runner import PreviewError
    from ish.account_api import create_app
    from ish.account_training import AccountTraining

    registry, account, _ = corpus(tmp_path, monkeypatch, capsys, 0, 36)
    monkeypatch.delenv("ISH_DRY_RUN", raising=False)
    service = AccountTraining(registry, "owner", account)
    client = create_app(registry.path, secure_cookie=False).test_client()
    path = f"/v1/accounts/{account}/training"
    auth = {"Authorization": "Bearer " + registry.issue_token("owner")}
    revision = service.config.resolve("owner", account).revision
    payload = dict(revision=revision, previous=None)
    assert client.get(path).status_code == 401
    assert client.get(path, headers=auth).json["status"] == "idle"
    queue = client.post(path, headers=auth, json=payload)
    assert queue.status_code == 202
    assert queue.json["status"] == "awaiting_discovery"
    assert client.post(path, headers=auth, json=payload).json == queue.json
    # A waiting request is separate from the ordinary schedule.
    first = service.run()
    assert first["status"] == "published"
    assert client.get(path, headers=auth).json["status"] == "awaiting_discovery"
    with registry._connect() as db:
        # Simulate the registry before the first post-upgrade discovery.
        db.execute("ALTER TABLE index_scopes DROP COLUMN training_revision")
    mailbox = synthetic_mailbox()
    with monkeypatch.context() as indexer:
        indexer.setenv("ISH_DRY_RUN", "1")
        config, effective = service.config.network_config("owner", account)
        assert effective != revision
        assert client.post(path, headers=auth, json=payload).status_code == 409
        with pytest.raises(PreviewError, match="discovery_failed"):
            _discover(registry, "owner", account, effective, None, config, float("inf"))
        assert service.run()["status"] == "not_due"
        assert client.get(path, headers=auth).json["status"] == "awaiting_discovery"
        _discover(registry, "owner", account, effective, mailbox, config, float("inf"))
    with registry._connect() as db:
        assert db.execute("SELECT proof_revision FROM index_scopes").fetchone() == (effective,)
        db.execute("INSERT INTO index_coverage (scope, folder, validity, high_water) "
                   "SELECT scope, name, validity, newest+1 FROM index_folders WHERE eligible")
    assert service.run()["status"] == "not_due"
    assert client.get(path, headers=auth).json["status"] == "awaiting_index"
    with registry._connect() as db:
        db.execute("UPDATE index_coverage SET high_water=high_water-1")
        db.execute("INSERT INTO index_gaps SELECT scope, name, validity, 500 FROM index_folders WHERE eligible LIMIT 1")
    assert client.get(path, headers=auth).json["status"] == "pending"
    with monkeypatch.context() as trainer:
        trainer.setenv("ISH_DRY_RUN", "1")
        trainer.setenv("ISH_CLASSIFICATION_PROBABILITY_THRESHOLD", "0.61")
        trainer.setenv("ISH_CLASSIFICATION_RUNNER_UP_GAP_THRESHOLD", "0.22")
        restart = AccountTraining(type(registry)(registry.path), "owner", account)
        published = restart.run()
    assert published["status"] == "published" and published["publication"] != first["publication"]
    result = client.get(path, headers=auth).json
    assert result["status"] == "published" and result["gaps"] == 1
    assert result["revision"] == revision and result["id"] == queue.json["id"]
    assert result["assessment"] == published["destination_assessment"]
    assert client.get(path + "/report", headers=auth).json["published_at"] == published["published_at"]
    assert result["last_publication"] == result["finished_at"] == published["published_at"]
    assert client.post(path, headers=auth, json=payload).status_code == 409
    assert service.run()["status"] == "not_due"
    # A later publication cannot silently replace the saved request result.
    later = service.run(force=True)
    after = client.get(path, headers=auth).json
    assert after["last_publication"] == later["published_at"] > result["finished_at"]
    assert after["finished_at"] == result["finished_at"]
    assert client.post(path, headers=auth, json=dict(payload, previous=result["id"])).json["id"] != result["id"]


def test_training_request_isolation_and_supersession(tmp_path, monkeypatch):
    """Reject wrong owners, cross-origin sends and stale forms even after an edit and revert."""
    from ish.account_api import create_app
    from ish.account_configuration import AccountConfigurationService

    registry, account = register_index_account(tmp_path, monkeypatch)
    _, foreign = register_index_account(tmp_path, monkeypatch, owner="other")
    client = create_app(registry.path, secure_cookie=False).test_client()
    path = f"/v1/accounts/{account}/training"
    auth = {"Authorization": "Bearer " + registry.issue_token("owner")}
    assert client.post("/session", headers=auth).status_code == 204
    assert client.get(path.replace(account, foreign)).status_code == 404
    assert client.get(path.replace(account, foreign) + "/report").status_code == 404
    assert client.post(path.replace(account, foreign), headers=auth, json={}).status_code == 404
    revision = client.get(path).json["revision"]
    form = dict(revision=revision, previous=None)
    assert client.post(path, json=form).status_code == 403
    assert client.post(path, headers=auth, json=dict(form, force=True)).status_code == 409
    request = client.post(path, headers={"Origin": "http://localhost"}, json=form).json
    assert request["status"] == "awaiting_discovery"
    config = AccountConfigurationService(registry)
    original = config.resolve("owner", account).values["dry_run"]
    config.update("owner", account, revision, dict(dry_run=not original))
    config.update("owner", account, config.resolve("owner", account).revision, dict(dry_run=original))
    assert client.get(path).json["status"] == "superseded"
    assert client.post(path, headers=auth, json=form).status_code == 409
    with registry._connect() as db:
        assert db.execute("SELECT id FROM training_requests").fetchall() == [(request["id"],)]


@pytest.mark.parametrize("status", ["pending", "running", "published"])
def test_legacy_training_request_requires_fresh_submission(tmp_path, monkeypatch, capsys, status):
    """Never claim an old effective revision, even if this role has the same environment."""
    from ish.account_training import AccountTraining
    from ish.training_requests import training_status

    registry, account, _ = corpus(tmp_path, monkeypatch, capsys, 0, 36)
    args = registry, "owner", account
    service = AccountTraining(*args)
    first = service.run()
    revision = service.config.resolve("owner", account).revision
    request = training_status(*args, dict(revision=revision, previous=None))
    with registry._connect() as db:
        db.execute("UPDATE training_requests SET revision=?, status=?, finished_at=?",
                   (revision, status, first["published_at"] if status == "published" else None))
        db.execute("UPDATE index_scopes SET proof_revision=?", (revision,))
        db.execute("INSERT INTO index_coverage (scope, folder, validity, high_water) "
                   "SELECT scope, name, validity, newest FROM index_folders")
    assert service.run()["status"] == "not_due"
    assert training_status(*args)["status"] == "superseded"
    assert service.report() == first
    fresh = training_status(*args, dict(revision=revision, previous=request["id"]))
    assert fresh["id"] != request["id"] and fresh["status"] == "awaiting_discovery"


@pytest.mark.parametrize("outcome", ["published", "stale_inputs", "arrivals", "publication_failed", "insufficient_examples"])
def test_claimed_training_attempt(tmp_path, monkeypatch, capsys, outcome):
    """One due fit covers a ready request, with no success on rejection or rollback."""
    from ish import account_training
    from ish.account_training import AccountTraining
    from ish.training_requests import training_status

    registry, account, _ = corpus(tmp_path, monkeypatch, capsys, 0, 36)
    args = registry, "owner", account
    service = AccountTraining(*args)
    first = service.run()
    settings = service.config.resolve("owner", account)
    revision = settings.revision
    with registry._connect() as db:
        db.execute("UPDATE index_scopes SET training_revision=?", (settings.training_revision,))
        db.execute("INSERT INTO index_coverage (scope, folder, validity, high_water) "
                   "SELECT scope, name, validity, newest FROM index_folders")
        if outcome == "insufficient_examples":
            db.execute("DELETE FROM generated_training_vectors")
    form = dict(revision=revision, previous=None)
    request = training_status(*args, form)
    with registry._connect() as db:
        # Simulate interruption after claiming and before publishing.
        db.execute("UPDATE training_requests SET status='running'")
        if outcome == "publication_failed":
            db.execute("""CREATE TRIGGER reject_completion BEFORE UPDATE ON training_requests
                          WHEN NEW.status='published' BEGIN SELECT RAISE(ABORT, 'failure'); END""")
    evaluate = account_training._evaluate
    attempts = []

    def during_fit(*data):
        """Check concurrency while fitting without a registry writer lock."""
        attempts.append(training_status(*args, form)["id"])
        assert training_status(*args)["status"] == "running"
        assert AccountTraining(*args).run()["status"] == "training_busy"
        if outcome == "stale_inputs":
            with registry._connect() as db:
                db.execute("DELETE FROM generated_training_vectors")
        if outcome == "arrivals":
            with registry._connect() as db:
                db.execute("UPDATE index_coverage SET high_water=high_water+1")
        return evaluate(*data)

    monkeypatch.setattr(account_training, "_evaluate", during_fit)
    report = AccountTraining(*args, clock=lambda: first["published_at"] + (86400 if outcome == "published" else 1)).run()
    expected = "stale_inputs" if outcome == "arrivals" else outcome
    assert report["status"] == expected
    result = training_status(*args)
    assert result["status"] == expected and result["finished_at"]
    assert attempts == ([] if outcome == "insufficient_examples" else [request["id"]])
    if outcome == "insufficient_examples":
        assert result["assessment"][DESTINATIONS[0]]["reason"] == "missing_vectors"
    from ish.model_report import model_report
    saved = report if outcome == "published" else first
    assert service.report() == saved
    assert model_report(*args)["published_at"] == saved["published_at"]
    assert service.run()["status"] == "not_due"


def test_model_report_decisions(monkeypatch):
    """Preserve first-class argmax and measure confidence using the sorter's tie order."""
    from unittest.mock import Mock
    from ish import account_training

    forest = Mock(classes_=np.array(["A", "B"]))
    forest.predict_proba.return_value = np.array([[.5, .5], [.75, .25], [.25, .75]])
    monkeypatch.setattr(account_training, "balanced_forest", lambda: forest)
    monkeypatch.setattr(account_training.joblib, "dump", lambda *args, **kwargs: None)

    def evaluate(probability, gap):
        """Evaluate the same three held-out examples with trainer overrides."""
        monkeypatch.setenv("ISH_CLASSIFICATION_PROBABILITY_THRESHOLD", str(probability))
        monkeypatch.setenv("ISH_CLASSIFICATION_RUNNER_UP_GAP_THRESHOLD", str(gap))
        return account_training._evaluate([[1]] * 3, ["A", "A", "B"], {"A": 2, "B": 1}, [], [0, 1, 2], {})[1]

    report = evaluate(.4, 0)
    forest.predict_proba.assert_called_once()
    forest.predict.assert_not_called()
    assert report["accuracy"] == 1
    assert report["confidence"]["correct"] == 2
    assert report["confidence"]["folders"]["B"] == dict(accepted=2, correct=1, covered=1)
    assert evaluate(.5, .5)["confidence"]["accepted"] == 2
    assert evaluate(.75, 0)["confidence"]["accepted"] == 0
    for invalid in ("oops", "NaN", "inf", -1):
        assert evaluate(invalid, 0)["confidence"] is None


def test_scoped_model_report(tmp_path, monkeypatch, capsys):
    """Expose only compatible published aggregates, including pre-confidence evaluations."""
    from ish.account_api import create_app
    from ish.account_training import AccountTraining

    monkeypatch.setenv("ISH_CLASSIFICATION_PROBABILITY_THRESHOLD", "1")
    registry, account, _ = corpus(tmp_path, monkeypatch, capsys, 0, 36)
    service = AccountTraining(registry, "owner", account)
    client = create_app(registry.path, secure_cookie=False).test_client()
    path = f"/v1/accounts/{account}/training/report"
    headers = {"Authorization": "Bearer " + registry.issue_token("owner")}

    def read():
        """Fetch using the owner token and check the response excludes private data."""
        response = client.get(path, headers=headers)
        assert response.status_code == 200
        assert not any(key in response.text for key in ("compatibility", "uidvalidity", "digest", "private"))
        return response.json

    assert client.get(path).status_code == 401
    assert read()["status"] == "no_compatible_model"
    published = service.run()
    monkeypatch.delenv("ISH_CLASSIFICATION_PROBABILITY_THRESHOLD")
    result = read()
    assert published["status"] == result["status"] == "published"
    assert result["accuracy"] == published["accuracy"]
    assert result["eligible_by_source"] == published["eligible_by_source"]
    # A fresh API process must agree with the trainer without importing its classifier.
    subprocess.run([sys.executable, "-c", """
import sys
sys.path.insert(0, sys.argv[3])
from ish.account_registry import AccountRegistry
from ish.model_report import model_report
assert model_report(AccountRegistry(sys.argv[1]), "owner", sys.argv[2])["status"] == "published"
assert "sklearn" not in sys.modules
""", str(registry.path), account, str(Path(__file__).resolve().parents[1] / "src")], check=True)
    assert result["confidence"] == dict(probability=1, gap=.15, accepted=0, correct=0, errors=0,
                                        precision=None, coverage=0, correct_share=0)
    assert result["folders"][DESTINATIONS[2]]["reason"] == "insufficient_messages"
    assert result["folders"][DESTINATIONS[0]]["indexed_supplements"] == 0
    assert result["folders"][DESTINATIONS[0]]["missing_vectors"] == 1

    monkeypatch.setenv("ISH_CLASSIFICATION_RUNNER_UP_GAP_THRESHOLD", "nan")
    legacy = service.run(force=True)
    assert legacy["status"] == "published" and legacy["confidence"] is None
    legacy.pop("confidence")
    legacy["evaluation_method"] = "exact-input-groups-v1"
    legacy["folders"][DESTINATIONS[0]].update(predicted=0, precision=0, correct=0, note="private")
    legacy["folders"][DESTINATIONS[1]]["predicted"] = legacy["held_out"]
    with registry._connect() as db:
        db.execute("UPDATE account_training_models SET report=?", (json.dumps(legacy),))
        db.execute("UPDATE index_folders SET listed=0 WHERE name=?", (DESTINATIONS[2],))
    result = read()
    assert "confidence" not in result and result["evaluation_method"] == "exact-input-groups-v1"
    assert result["folders"][DESTINATIONS[0]]["precision"] is None
    assert DESTINATIONS[2] not in result["folders"]
    legacy["folders"][DESTINATIONS[0]]["correct"] = 1
    with registry._connect() as db:
        db.execute("UPDATE account_training_models SET report=?", (json.dumps(legacy),))
    assert read()["status"] == "report_unavailable"
    with registry._connect() as db:
        db.execute("UPDATE index_folders SET validity=2 WHERE name=?", (DESTINATIONS[0],))
    assert read()["status"] == "no_compatible_model"
    with registry._connect() as db:
        db.execute("UPDATE index_folders SET revision=''")
    assert read()["status"] == "awaiting_folder_discovery"


def test_report_confidence_requires_consistent_counts():
    """Predictions to B may exceed its support, but coverage must count actual B rows."""
    from types import SimpleNamespace
    from ish.model_report import _summary

    scope = SimpleNamespace(destinations=["A", "B"])
    decisions = dict(probability=.6, gap=.1, accepted=2, correct=1, folders={
        "A": dict(accepted=0, correct=0, covered=1),
        "B": dict(accepted=2, correct=1, covered=1),
    })
    report = dict(compatibility=dict(destinations=scope.destinations), fit=8, held_out=2, folders={
        "A": dict(fit=4, predicted=0, correct=0, held_out=1),
        "B": dict(fit=4, predicted=2, correct=1, held_out=1),
    }, confidence=decisions)
    assert _summary(report, scope)["folders"]["B"]["confidence"]["coverage"] == 1
    for changes in (dict(correct=3), dict(accepted=1), dict(folders={}),
                    dict(folders={"A": decisions["folders"]["A"], "B": dict(accepted=2, correct=1)}),
                    dict(folders={"A": decisions["folders"]["A"], "B": dict(accepted=2, correct=1, covered=2)})):
        report["confidence"] = decisions | changes
        result = _summary(report, scope)
        assert result["accuracy"] == .5 and "confidence" not in result
        assert all("confidence" not in row for row in result["folders"].values())
