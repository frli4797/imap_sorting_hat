"""Offline publication-to-automatic-sorter regressions."""

import hashlib
from copy import deepcopy

import pytest

from fake_imap import FakeMailboxMessage
from ish.account_configuration import AccountConfigurationService
from ish.account_training import AccountTraining
from ish.automatic_sorting import run_account
from ish.embedding_compatibility import PROFILES, embedding_input
from ish.imap import parse_message
from ish.registry_embeddings import EmbeddingService
from test_account_training import corpus, vector
from history_fixtures import PROFILE
from history_fixtures import DESTINATIONS
from test_account_indexing import run_pass, synthetic_mailbox


def enable(registry, account):
    """Enable a pass before the index and model capture the configuration revision."""
    service = AccountConfigurationService(registry)
    current = service.resolve("owner", account)
    service.update("owner", account, current.revision, {"automatic_sorting": True})


def test_unpublished_account_blocks_without_reading_mail(tmp_path, monkeypatch):
    from test_account_indexing import register_index_account

    registry, account = register_index_account(tmp_path, monkeypatch)
    enable(registry, account)

    def unexpected(*args, **kwargs):
        raise AssertionError("A blocked account must not open IMAP")

    monkeypatch.setattr("ish.account_mailbox.imapclient.IMAPClient", unexpected)
    assert run_account(registry, "owner", account, now=100)["status"] == "model_missing"


def test_restarted_sorter_matches_indexed_preview_for_nine_destinations(tmp_path, monkeypatch, capsys):
    """Reuse the same small published model for automatic sorting and indexed Preview."""
    registry, account, binding = corpus(tmp_path, monkeypatch, capsys, 36, 54, configure=enable, seed_history=False, folder_count=9)
    sent = []

    def generate(_, texts):
        sent.extend(texts)
        rows = []
        for text in texts:
            if text.startswith("Archive body "):
                number = int(text.removeprefix("Archive body "))
                rows.append(vector(number, number % 9))
            else:
                rows.append(vector(0, 1))
        return rows

    after = ""
    for _ in range(2):
        service = EmbeddingService(embed=generate, allow_provider=True, limit=20)
        result = service.fill(registry, "owner", account, binding, PROFILE, "history", after, 20)
        assert result["pending"] == 0
        after = result["next_after"]
    assert after is None and len(sent) == 38
    warm = EmbeddingService(prepare=lambda *_: pytest.fail("warm fill opened a provider"), allow_provider=True, limit=20)
    result = warm.fill(type(registry)(registry.path), "owner", account, binding, PROFILE, "history", "", 20)
    assert result["reused"] == 20
    report = AccountTraining(registry, "owner", account).run(force=True)
    assert report["status"] == "published" and report["eligible"] == 94
    mailbox = synthetic_mailbox()
    with registry._connect() as db:
        scope, = db.execute("SELECT id FROM training_embedding_scopes").fetchone()
        for label in range(9):
            source = FakeMailboxMessage(f"Source {label}", "a@example.test", "", f"New body {label}")
            mailbox.append("INBOX", source)
            _, digest = embedding_input(parse_message(source.raw_parts()), PROFILES[PROFILE])
            raw = vector(label, label).tobytes()
            db.execute("INSERT INTO generated_training_vectors VALUES (?, ?, ?, ?, ?)",
                       (scope, PROFILE, digest, raw, hashlib.sha256(raw).hexdigest()))
    # The fixture's training corpus is preindexed. Keep its IMAP high waters aligned.
    with registry._connect() as db:
        for folder, newest in db.execute("SELECT name, newest FROM index_folders").fetchall():
            mailbox.next_uids[folder] = newest + 1
    run_pass(registry, account, mailbox)
    run_pass(registry, account, mailbox)
    mailbox.commands.clear()
    original_search = mailbox.search
    mailbox.search = lambda criteria: original_search(criteria[:2])
    before = deepcopy(mailbox.folders)
    mailbox.login = mailbox.shutdown = lambda *args: None
    monkeypatch.setattr("ish.account_mailbox.imapclient.IMAPClient", lambda *args, **kwargs: mailbox)

    def unexpected(*args, **kwargs):
        raise AssertionError("Automatic sorting must not fit or contact an embedding provider")

    monkeypatch.setattr("ish.sorting_preview.fit_classifier", unexpected)
    monkeypatch.setattr("ish.sorting_preview.OpenAI", unexpected)
    monkeypatch.setattr("sklearn.ensemble.RandomForestClassifier.fit", unexpected)
    from ish import automatic_prediction

    predict = automatic_prediction.predict_sorting
    automatic_decisions = []

    def observe(*args, **kwargs):
        result = predict(*args, **kwargs)
        automatic_decisions.extend(result["decisions"])
        return result

    monkeypatch.setattr(automatic_prediction, "predict_sorting", observe)
    result = run_account(type(registry)(registry.path), "owner", account, now=100)
    assert result["status"] == "dry_run"
    assert result["proposed"] == result["examined"] == 9, result
    assert [row["destination"] for row in automatic_decisions] == list(reversed(DESTINATIONS))
    from ish.sorting_preview import preview_account

    page = preview_account(type(registry)(registry.path), "owner", account)
    proposals = [row for row in page["decisions"] if row["source_folder"] == "INBOX"]
    assert proposals == automatic_decisions
    assert not any(command[0] in ("UID SIZE", "UID FETCH") for command in mailbox.commands)
    assert mailbox.folders == before
    with registry._connect() as db:
        assert db.execute("SELECT COUNT(*) FROM sorting_dispatches").fetchone() == (0,)


def test_poll_interval_keeps_publication_and_training_due_time(tmp_path, monkeypatch, capsys):
    """Reuse a real publication after an operational edit and a process restart."""
    registry, account, _ = corpus(tmp_path, monkeypatch, capsys, 0, 36, configure=enable)
    trainer = AccountTraining(registry, "owner", account, clock=lambda: 100)
    report = trainer.run()
    assert report["status"] == "published"

    service = trainer.config
    current = service.resolve("owner", account)
    assert current.automation["poll_interval_seconds"] == 30
    updated = service.update("owner", account, current.revision, {"poll_interval_seconds": 60})
    assert updated["revision"] != current.revision

    mailbox = synthetic_mailbox()
    mailbox.login = mailbox.shutdown = lambda *args: None
    monkeypatch.setattr("ish.account_mailbox.imapclient.IMAPClient", lambda *args, **kwargs: mailbox)
    restarted = type(registry)(registry.path)
    result = run_account(restarted, "owner", account, now=101)
    training = AccountTraining(restarted, "owner", account, clock=lambda: 101)
    schedule = training.run()
    assert (result["status"], schedule) == ("dry_run", {"status": "not_due", "next_at": 86_500})
    assert result["model_publication"] == report["publication"]
    assert training.report() == report
    due = AccountTraining(restarted, "owner", account, clock=lambda: 86_500).run()
    assert due["published_at"] == 86_500 and due["publication"] != report["publication"]


@pytest.mark.parametrize("version", [2, 3])
def test_pre_cutover_models_cannot_authorize_prediction(tmp_path, monkeypatch, capsys, version):
    """Reject earlier publications before opening a mailbox or loading a model."""
    registry, account, _ = corpus(tmp_path, monkeypatch, capsys, 0, 36, configure=enable)
    trainer = AccountTraining(registry, "owner", account)
    assert trainer.run()["status"] == "published"
    with registry._connect() as db:
        db.execute("UPDATE account_training_models SET compatibility=json_set(compatibility, '$.version', ?)",
                   (version,))
    monkeypatch.setattr("ish.account_mailbox.imapclient.IMAPClient", lambda *_: pytest.fail("opened IMAP"))
    monkeypatch.setattr("ish.automatic_model.joblib.load", lambda *_: pytest.fail("loaded old model"))
    assert trainer.report() == {"status": "no_compatible_model"}
    assert run_account(registry, "owner", account, now=101)["status"] == "model_incompatible"
