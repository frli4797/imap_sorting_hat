"""Offline corpus, evaluation and restart checks for registry training."""

import hashlib
import json
import pickle
import sqlite3

import numpy as np
import pytest

from fake_imap import FakeMailboxMessage
from ish.account_indexing import _commit_window
from ish.account_mailbox import mailbox_binding
from ish.embedding_compatibility import PROFILES
from ish.embedding_recovery import EmbeddingRecovery
from ish.index_library import confirm_correction, initialize_library, scoped_id
from ish.message import Message
from test_account_indexing import index_connection, register_index_account, synthetic_mailbox
from test_embedding_recovery import PROFILE
from test_training_library import DESTINATIONS, LEGACY_SCHEMA, command


def vector(number, label):
    """Make deterministic, distinct vectors with a learnable folder signal."""
    result = np.zeros(1536, dtype="<f8")
    result[label] = 1
    result[9] = number / 100_000
    return result


def corpus(tmp_path, monkeypatch, capsys, historical, indexed, *, configure=None):
    """Seed the index output and migrate an authentic v0.1.1 cache schema."""
    registry, account = register_index_account(tmp_path, monkeypatch)
    if configure is not None:
        configure(registry, account)
    profile = PROFILES[PROFILE]
    moved = Message(None, "sender@example.test", None, "Correct me", "manual transition")
    archive = [(Message(None, "sender@example.test", None, str(i), f"Archive body {i}"), i % 9)
               for i in range(historical)] + [(moved, 0), (Message(None, "", None, "Unlabeled", "missing label"), None)]
    source = tmp_path / "cache.sqlite"
    records = {}
    with sqlite3.connect(source) as db:
        db.executescript(LEGACY_SCHEMA)
        for i, (message, label) in enumerate(archive):
            key = message.hash()
            db.execute("INSERT INTO messages_content VALUES (?, ?, ?, ?, ?)",
                       (key, message.from_addr, message.to_addr, message.subject, message.body))
            if label is not None:
                db.execute("INSERT INTO folder_messages VALUES (?, ?, ?)", (DESTINATIONS[label], i + 1, key))
                raw = pickle.dumps(vector(i, label if message != moved else 1), protocol=5)
                db.execute("INSERT INTO embeddings VALUES (?, ?)", (key, raw))
                records[key] = {"source_profile": "", "sha256": hashlib.sha256(raw).hexdigest()}
    assert command(registry, account, source) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["preserved_examples"] == historical + 1
    with registry._connect() as db:
        binding, snapshot = db.execute("SELECT binding, source_digest FROM training_libraries").fetchone()
    recovery = EmbeddingRecovery(registry, "owner", account, snapshot, PROFILE)
    recovery.verify(lambda: dict(version=1, owner="owner", account=account, binding=binding,
                                 snapshot=snapshot, profile=PROFILE, reference="synthetic", records=records))
    recovery.activate()

    indexed_messages = {folder: {} for folder in DESTINATIONS}
    for i in range(indexed + 3):
        indexed_messages[DESTINATIONS[i % 9]][i + 10] = Message(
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
        end = max(messages)
        _commit_window(registry, "owner", account, settings.revision, scope, folder, 1, end, end,
                       1, end, messages, messages, (), reconcile=False, verified=True)

    with registry._connect() as db:
        for i in range(indexed + 3):
            label = i % 9
            message = indexed_messages[DESTINATIONS[label]][i + 10]
            if i == indexed + 2:
                db.execute("INSERT INTO index_observations VALUES (NULL, ?, ?, 1, ?, ?, ?, 0)",
                           (scope, DESTINATIONS[(label + 1) % 9], i + 10, message.hash(), i))
            if i == indexed:
                continue
            raw = vector(historical + 1 + i, label).tobytes()
            digest = hashlib.sha256(profile.text(message).encode()).hexdigest()
            db.execute("INSERT INTO generated_training_vectors VALUES (?, ?, ?, ?, ?)",
                       (embedding_scope, PROFILE, digest, raw,
                        hashlib.sha256(raw).hexdigest() if i != indexed + 1 else "invalid"))
        key = moved.hash()
        db.execute("INSERT INTO index_content VALUES (?, ?, ?)",
                   (scope, key, json.dumps([moved.from_addr, moved.to_addr, moved.subject, moved.body])))
        old = db.execute("INSERT INTO index_observations VALUES (NULL, ?, ?, 1, 2, ?, 1, 2)",
                         (scope, DESTINATIONS[0], key)).lastrowid
        new = db.execute("INSERT INTO index_observations VALUES (NULL, ?, ?, 1, 2, ?, 2, 0)",
                         (scope, DESTINATIONS[1], key)).lastrowid

    mailbox = synthetic_mailbox()
    mailbox.append(DESTINATIONS[1], FakeMailboxMessage(moved.subject, moved.from_addr, "", moved.body))
    assert not mailbox.folders["INBOX"]
    assert {message.body for message, _ in archive[:historical]}.isdisjoint(
        item.body for rows in mailbox.folders.values() for item in rows.values()
    )
    confirm_correction(registry, "owner", account, old, new, 3, connection=index_connection(mailbox))
    for file in tmp_path.glob("*.yaml"):
        file.unlink()
    return registry, account, recovery


@pytest.mark.parametrize("historical,indexed", [(3400, 12599), (0, 36)],
                         ids=("capacity_16000_pre_split", "small_offline_corpus"))
def test_fit_and_evaluate_offline(tmp_path, monkeypatch, capsys, historical, indexed):
    """Measure rows reaching the real forest fit and held-out evaluation."""
    from sklearn.ensemble import RandomForestClassifier
    from ish.account_training import AccountTraining

    registry, account, _ = corpus(tmp_path, monkeypatch, capsys, historical, indexed)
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
    eligible = historical + indexed + 1
    assert report["status"] == "published"
    assert report["retained"] == historical + 2
    assert report["indexed"] == indexed + 6
    assert report["excluded"] == {"ambiguous": 2, "incompatible_vector": 1, "missing_label": 1,
                                  "missing_vector": 1, "retired": 2}
    assert report["eligible"] == eligible
    assert report["fit"] + report["held_out"] == eligible
    assert shapes == [(report["fit"], 1536)]
    assert report["eligible_by_source"] == {
        **({"retained": historical} if historical else {}),
        "observed": indexed,
        "manual_correction": 1,
    }
    assert sum(folder["fit"] for folder in report["folders"].values()) == report["fit"]
    assert sum(folder["held_out"] for folder in report["folders"].values()) == report["held_out"]
    assert set(report["folders"]) == set(DESTINATIONS)
    assert report["folders"][DESTINATIONS[1]]["eligible"] == (historical + 7) // 9 + (indexed + 7) // 9 + 1
    assert report["accuracy"] >= 0.95
    assert all(folder["recall"] >= 0.9 for folder in report["folders"].values())
    if historical:
        assert (report["eligible"], report["fit"], report["held_out"]) == (16_000, 12_000, 4_000)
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


@pytest.mark.parametrize("change", ["corpus", "revoke", "rebind"])
def test_changed_inputs_during_fit_are_not_published(tmp_path, monkeypatch, capsys, change):
    """Reject revised examples and remove access to incompatible publications."""
    from ish import account_training
    from ish.account_training import AccountTraining

    registry, account, recovery = corpus(tmp_path, monkeypatch, capsys, 0, 36)
    service = AccountTraining(registry, "owner", account)
    first = service.run()
    evaluate = account_training._evaluate

    def update(*args):
        if change == "corpus":
            with registry._connect() as db:
                db.execute("DELETE FROM generated_training_vectors WHERE input_digest=("
                           "SELECT input_digest FROM generated_training_vectors WHERE digest<>'invalid' LIMIT 1)")
        elif change == "revoke":
            recovery.deactivate(revoke=True)
        else:
            config = service.config.resolve("owner", account)
            service.config.update("owner", account, config.revision, dict(username="bound-again", password="test"))
        return evaluate(*args)

    monkeypatch.setattr(account_training, "_evaluate", update)
    assert service.run(force=True)["status"] == "stale_inputs"
    with registry._connect() as db:
        assert db.execute("SELECT report FROM account_training_models").fetchone() == (json.dumps(first),)
    if change == "corpus":
        assert service.report() == first
    else:
        assert service.report()["status"] == "no_compatible_model"
        after = service.run(force=True)
        assert after["status"] == "inactive_profile"
        if change == "rebind":
            assert after["retained"] == after["indexed"] == 0


def test_overlapping_uids_and_ish_move_are_isolated(tmp_path, monkeypatch, capsys):
    """Train in one mailbox while two other accounts index the same copy IDs."""
    from ish.account_training import AccountTraining
    from ish.account_configuration import ConfigurationError
    from ish.embedding_recovery import activate_new_messages
    from ish.move_store import MoveStore
    from test_account_indexing import run_pass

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
    result = store.publish("owner", account, {
        "_mailbox_binding": binding, "_configuration_revision": config.revision,
        "_destination_generations": {DESTINATIONS[0]: 1}, "decisions": [
            {"source_folder": "INBOX", "uidvalidity": 1, "uid": 1, "destination": DESTINATIONS[0]},
        ],
    }, automatic=True)
    operation, _ = store.start("owner", account, result["preview_id"],
                              [result["decisions"][0]["proposal_id"]], "fixture", automatic=True)
    with registry._connect() as db:
        db.execute("UPDATE sorting_items SET status='applied', destination_uid=10 WHERE operation_id=?", (operation,))
    report = original.run()
    assert report["status"] == "published"
    assert report["excluded"]["ish_move"] == 1
    assert report["eligible"] == 36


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
        assert json.loads(capsys.readouterr().out)["eligible"] == 37


def test_exact_embedding_inputs_only_enter_one_partition(tmp_path, monkeypatch, capsys):
    """Deduplicate identical body inputs and exclude conflicting folder labels."""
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
            db.execute("INSERT INTO index_observations VALUES (NULL, ?, ?, 1, ?, ?, 0, 0)",
                       (scope, folder, uid, key))
    report = AccountTraining(registry, "owner", account).run()
    assert report["status"] == "published"
    assert report["eligible"] == 36
    assert report["excluded"]["duplicate_input"] == 1
    assert report["excluded"]["ambiguous"] == 4


def test_new_message_activation_excludes_archive_labels(tmp_path, monkeypatch, capsys):
    """Staged archive vectors and labels stay inactive under a new-message-only selection."""
    from ish.account_training import AccountTraining
    from ish.embedding_recovery import activate_new_messages

    registry, account, recovery = corpus(tmp_path, monkeypatch, capsys, 27, 36)
    service = AccountTraining(registry, "owner", account)
    binding = mailbox_binding(service.config.resolve("owner", account).values)
    with registry._connect() as db:
        scope, = db.execute("SELECT id FROM training_embedding_scopes").fetchone()
        for i in range(27):
            digest = hashlib.sha256(f"Archive body {i}".encode()).hexdigest()
            raw = vector(i, i % 9).tobytes()
            db.execute("INSERT INTO generated_training_vectors VALUES (?, ?, ?, ?, ?)",
                       (scope, PROFILE, digest, raw, hashlib.sha256(raw).hexdigest()))
        # Keep the archive and stage its vectors, but remove indexed vectors.
        db.execute("""DELETE FROM generated_training_vectors WHERE input_digest NOT IN (
                      SELECT input_digest FROM archive_embedding_attestations)""")

    activate_new_messages(registry, "owner", account, binding, PROFILE)
    inactive = service.run(force=True)
    assert inactive["status"] == "insufficient_examples"
    assert inactive["eligible"] == 0
    assert inactive["retained"] == 29
    assert inactive["excluded"]["archive_inactive"] == 29
    assert service.report()["status"] == "no_compatible_model"

    # An inactive archived label cannot veto the same input observed elsewhere.
    message = Message(100, "different@example.test", None, "Indexed independently", "Archive body 0")
    with registry._connect() as db:
        index, = db.execute("SELECT id FROM index_scopes").fetchone()
        db.execute("INSERT INTO index_content VALUES (?, ?, ?)", (index, message.hash(), json.dumps(
            [message.from_addr, message.to_addr, message.subject, message.body],
        )))
        observation = db.execute("INSERT INTO index_observations VALUES (NULL, ?, ?, 1, ?, ?, 0, 0)",
                                 (index, DESTINATIONS[1], message.uid, message.hash())).lastrowid
    assert service.run(force=True)["eligible_by_source"] == {"observed": 1}
    with registry._connect() as db:
        db.execute("DELETE FROM index_observations WHERE id=?", (observation,))

    recovery.activate()
    active = service.run(force=True)
    assert active["status"] == "published"
    assert active["eligible_by_source"] == {"retained": 27, "manual_correction": 1}


@pytest.mark.parametrize("archive_enabled", [False, True], ids=("new_only", "archive_enabled"))
def test_identical_activation_preserves_publication_and_training_schedule(tmp_path, monkeypatch, capsys, archive_enabled):
    """Keep the saved generation until the effective archive permission changes."""
    from ish.account_training import AccountTraining
    from ish.embedding_recovery import activate_new_messages, current_training_binding, training_profile_selection

    registry, account, recovery = corpus(tmp_path, monkeypatch, capsys, 18, 36)
    binding = current_training_binding(registry, "owner", account)

    def select(registry, archive):
        if archive:
            return EmbeddingRecovery(registry, "owner", account, recovery.snapshot, PROFILE).activate()
        return activate_new_messages(registry, "owner", account, binding, PROFILE)

    select(registry, archive_enabled)
    trainer = AccountTraining(registry, "owner", account, clock=lambda: 100)
    report = trainer.run(force=True)
    assert report["status"] == "published"
    selection = training_profile_selection(registry, "owner", account, binding)
    with registry._connect(read_only=True) as db:
        before = db.execute("SELECT * FROM training_embedding_audit ORDER BY id").fetchall()

    restarted = type(registry)(registry.path)
    select(restarted, archive_enabled)
    assert training_profile_selection(restarted, "owner", account, binding) == selection
    trainer = AccountTraining(restarted, "owner", account, clock=lambda: 101)
    assert trainer.report() == report
    assert trainer.run() == {"status": "not_due", "next_at": 86_500}

    select(restarted, not archive_enabled)
    assert training_profile_selection(restarted, "owner", account, binding) == (PROFILE, selection[1] + 1)
    assert trainer.report()["status"] == "no_compatible_model"
    with registry._connect(read_only=True) as db:
        after = db.execute("SELECT * FROM training_embedding_audit ORDER BY id").fetchall()
    assert after[:-1] == before


@pytest.mark.parametrize("legacy_audit", [False, True], ids=("fingerprinted", "pre_upgrade"))
def test_archive_evidence_change_invalidates_publication_without_using_corpus_counts(
    tmp_path, monkeypatch, capsys, legacy_audit,
):
    """An ordinary label change can change coverage while leaving archive approval intact."""
    from ish.account_training import AccountTraining
    from ish.embedding_recovery import current_training_binding, training_profile_selection

    registry, account, recovery = corpus(tmp_path, monkeypatch, capsys, 18, 36)
    binding = current_training_binding(registry, "owner", account)
    trainer = AccountTraining(registry, "owner", account, clock=lambda: 100)
    report = trainer.run(force=True)
    assert report["status"] == "published"
    selection = training_profile_selection(registry, "owner", account, binding)
    with registry._connect() as db:
        evidence_key, label_key = [row[0] for row in db.execute(
            "SELECT msg_hash FROM training_labels WHERE state='imported' ORDER BY msg_hash LIMIT 2",
        )]
        db.execute("UPDATE training_labels SET state='ambiguous' WHERE msg_hash=?", (label_key,))
        if legacy_audit:
            db.execute("UPDATE training_embedding_audit SET details=json_remove(details, '$.evidence') WHERE action='activate'")
    restarted = type(registry)(registry.path)
    trainer = AccountTraining(restarted, "owner", account, clock=lambda: 101)
    repeat = EmbeddingRecovery(restarted, "owner", account, recovery.snapshot, PROFILE)
    before = repeat.activate()["active"]
    assert training_profile_selection(restarted, "owner", account, binding) == selection
    assert trainer.report() == report
    assert trainer.run() == {"status": "not_due", "next_at": 86_500}

    with restarted._connect() as db:
        db.execute("DELETE FROM archive_embedding_attestations WHERE msg_hash=?", (evidence_key,))
    assert repeat.activate()["active"] == before - 1
    assert training_profile_selection(restarted, "owner", account, binding) == (PROFILE, selection[1] + 1)
    assert trainer.report()["status"] == "no_compatible_model"


def test_failed_archive_activation_invalidates_only_the_active_changed_evidence(tmp_path, monkeypatch, capsys):
    """Persist invalidation after loss of the last approval even when activation fails."""
    from ish.account_training import AccountTraining
    from ish.embedding_recovery import activate_new_messages, current_training_binding, training_profile_selection
    from ish.training_library import TrainingConflict

    registry, account, recovery = corpus(tmp_path, monkeypatch, capsys, 18, 36)
    binding = current_training_binding(registry, "owner", account)
    trainer = AccountTraining(registry, "owner", account, clock=lambda: 100)
    report = trainer.run(force=True)
    assert report["status"] == "published"
    selection = training_profile_selection(registry, "owner", account, binding)
    unrelated = EmbeddingRecovery(registry, "owner", account, recovery.snapshot,
                                  PROFILE.replace("text-embedding-ada-002", "text-embedding-3-small"))
    with pytest.raises(TrainingConflict, match="no verified, eligible vectors"):
        unrelated.activate()
    assert training_profile_selection(registry, "owner", account, binding) == selection
    assert trainer.report() == report

    with registry._connect() as db:
        removed = db.execute("DELETE FROM archive_embedding_attestations").rowcount
    assert removed == 19
    with pytest.raises(TrainingConflict, match="no verified, eligible vectors"):
        recovery.activate()

    restarted = type(registry)(registry.path)
    assert training_profile_selection(restarted, "owner", account, binding) == (PROFILE, selection[1] + 1)
    trainer = AccountTraining(restarted, "owner", account, clock=lambda: 101)
    assert trainer.report()["status"] == "no_compatible_model"
    assert trainer.run()["published_at"] == 101

    activate_new_messages(restarted, "owner", account, binding, PROFILE)
    good_new_only = trainer.run(force=True)
    generation = training_profile_selection(restarted, "owner", account, binding)
    with pytest.raises(TrainingConflict, match="no verified, eligible vectors"):
        EmbeddingRecovery(restarted, "owner", account, recovery.snapshot, PROFILE).activate()
    assert training_profile_selection(restarted, "owner", account, binding) == generation
    assert trainer.report() == good_new_only


@pytest.mark.parametrize("damage", ["missing", "changed"])
@pytest.mark.parametrize("legacy_audit", [False, True], ids=("fingerprinted", "pre_upgrade"))
def test_active_archive_with_damaged_approved_bytes_invalidates_only_once(
    tmp_path, monkeypatch, capsys, damage, legacy_audit,
):
    """Fence the old model even when the approval row survives damaged evidence."""
    from ish.account_training import AccountTraining
    from ish.embedding_recovery import current_training_binding, training_profile_selection
    from ish.training_library import TrainingConflict

    registry, account, recovery = corpus(tmp_path, monkeypatch, capsys, 18, 36)
    binding = current_training_binding(registry, "owner", account)
    trainer = AccountTraining(registry, "owner", account, clock=lambda: 100)
    assert trainer.run(force=True)["status"] == "published"
    selection = training_profile_selection(registry, "owner", account, binding)
    with registry._connect() as db:
        library, key, source, data = db.execute(
            """SELECT a.library_id, a.msg_hash, a.source_profile, e.data
               FROM archive_embedding_attestations a
               JOIN training_embeddings e ON e.library_id=a.library_id AND e.msg_hash=a.msg_hash
                    AND e.profile=a.source_profile
               JOIN training_labels l ON l.library_id=a.library_id AND l.msg_hash=a.msg_hash
               WHERE l.state='imported' ORDER BY a.msg_hash LIMIT 1"""
        ).fetchone()
        approvals = db.execute("SELECT * FROM archive_embedding_attestations ORDER BY msg_hash").fetchall()
        if legacy_audit:
            db.execute("UPDATE training_embedding_audit SET details=json_remove(details, '$.evidence') WHERE action='activate'")
        if damage == "missing":
            db.execute("DELETE FROM training_embeddings WHERE library_id=? AND msg_hash=? AND profile=?",
                       (library, key, source))
        else:
            changed = data[:-1] + bytes([data[-1] ^ 1])
            db.execute("UPDATE training_embeddings SET data=? WHERE library_id=? AND msg_hash=? AND profile=?",
                       (changed, library, key, source))

    for _ in range(2):
        restarted = type(registry)(registry.path)
        with pytest.raises(TrainingConflict, match="integrity"):
            EmbeddingRecovery(restarted, "owner", account, recovery.snapshot, PROFILE).activate()
        assert training_profile_selection(restarted, "owner", account, binding) == (PROFILE, selection[1] + 1)
        assert AccountTraining(restarted, "owner", account, clock=lambda: 101).report()["status"] == "no_compatible_model"
    with restarted._connect(read_only=True) as db:
        assert db.execute("SELECT * FROM archive_embedding_attestations ORDER BY msg_hash").fetchall() == approvals
        assert db.execute("SELECT COUNT(*) FROM embedding_claims").fetchone() == (0,)
