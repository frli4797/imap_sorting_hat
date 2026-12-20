"""Offline publication-to-automatic-sorter regressions."""

import hashlib
from copy import deepcopy

from fake_imap import FakeMailboxMessage
from ish.account_configuration import AccountConfigurationService
from ish.account_training import AccountTraining
from ish.automatic_model import AutomaticModel
from ish.automatic_sorting import run_account
from ish.embedding_compatibility import PROFILES
from ish.embedding_recovery import _input
from ish.imap import parse_message
from test_account_training import corpus, vector
from test_embedding_recovery import PROFILE
from test_training_library import DESTINATIONS
from test_account_indexing import synthetic_mailbox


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


def test_restarted_sorter_uses_large_published_forest(tmp_path, monkeypatch, capsys):
    registry, account, _ = corpus(tmp_path, monkeypatch, capsys, 3400, 12600, configure=enable)
    report = AccountTraining(registry, "owner", account).run(force=True)
    assert report["status"] == "published" and report["eligible"] == 16_001
    mailbox = synthetic_mailbox()
    with registry._connect() as db:
        scope, = db.execute("SELECT id FROM training_embedding_scopes").fetchone()
        for label in range(9):
            source = FakeMailboxMessage(f"Source {label}", "a@example.test", "", f"New body {label}")
            mailbox.append("INBOX", source)
            _, digest = _input(parse_message(source.raw_parts()), PROFILES[PROFILE])
            raw = vector(label, label).tobytes()
            db.execute("INSERT INTO generated_training_vectors VALUES (?, ?, ?, ?, ?)",
                       (scope, PROFILE, digest, raw, hashlib.sha256(raw).hexdigest()))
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
    predict = AutomaticModel.predict
    predicted = []

    def observe(model, vectors):
        scores = predict(model, vectors)
        predicted.extend(model.classifier.classes_[scores.argmax(axis=1)])
        return scores

    monkeypatch.setattr(AutomaticModel, "predict", observe)
    result = run_account(type(registry)(registry.path), "owner", account, now=100)
    assert result["status"] == "dry_run"
    assert result["proposed"] == result["examined"] == 9, result
    assert predicted == list(reversed(DESTINATIONS))
    assert mailbox.folders == before
    with registry._connect() as db:
        assert db.execute("SELECT COUNT(*) FROM sorting_dispatches").fetchone() == (0,)
