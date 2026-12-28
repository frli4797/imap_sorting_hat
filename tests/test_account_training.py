"""Offline corpus, evaluation and restart checks for registry training."""

import hashlib
import json
import sqlite3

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


def corpus(tmp_path, monkeypatch, capsys, historical, indexed, *, configure=None, seed_history=True):
    """Seed the index output and migrate an authentic v0.1.1 cache schema."""
    registry, account = register_index_account(tmp_path, monkeypatch)
    if configure is not None:
        configure(registry, account)
    profile = PROFILES[PROFILE]
    moved = Message(None, "sender@example.test", None, "Correct me", "manual transition")
    archive = [(Message(None, "sender@example.test", None, str(i), f"Archive body {i}"), i % 9)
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
        for i, (message, label) in enumerate(archive):
            if label is not None and seed_history:
                raw = vector(i, label if message != moved else 1).tobytes()
                digest = hashlib.sha256(profile.text(message).encode()).hexdigest()
                db.execute("INSERT INTO generated_training_vectors VALUES (?, ?, ?, ?, ?)",
                           (embedding_scope, PROFILE, digest, raw, hashlib.sha256(raw).hexdigest()))
        for i in range(indexed + 3):
            label = i % 9
            message = indexed_messages[DESTINATIONS[label]][i + 10]
            if i == indexed + 2:
                db.execute(_INSERT_OBSERVATION,
                           (scope, DESTINATIONS[(label + 1) % 9], i + 10, message.hash(), i, 0))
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
    assert report["excluded"] == {"ambiguous": 2, "missing_label": 1, "missing_vector": 2, "retired": 2}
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


@pytest.mark.parametrize("change", ["corpus", "rebuild", "rebind"])
def test_changed_inputs_during_fit_are_not_published(tmp_path, monkeypatch, capsys, change):
    """Reject revised examples and remove access to incompatible publications."""
    from ish import account_training
    from ish.account_training import AccountTraining

    registry, account, binding = corpus(tmp_path, monkeypatch, capsys, 0, 36)
    service = AccountTraining(registry, "owner", account)
    first = service.run()
    evaluate = account_training._evaluate

    def update(*args):
        if change == "corpus":
            with registry._connect() as db:
                db.execute("DELETE FROM generated_training_vectors WHERE input_digest=("
                           "SELECT input_digest FROM generated_training_vectors WHERE digest<>'invalid' LIMIT 1)")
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
    if change == "corpus":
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
    from ish.account_training import AccountTraining
    from ish.account_configuration import ConfigurationError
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
            db.execute(_INSERT_OBSERVATION, (scope, folder, uid, key, 0, 0))
    report = AccountTraining(registry, "owner", account).run()
    assert report["status"] == "published"
    assert report["eligible"] == 36
    assert report["excluded"]["duplicate_input"] == 1
    assert report["excluded"]["ambiguous"] == 4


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
