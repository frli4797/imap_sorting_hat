"""Exercise recovery against synthetic v0.1.1 and #51 records."""

from types import SimpleNamespace

import hashlib
import json
import pickle
import sqlite3

import pytest
from cryptography.fernet import Fernet

from indexed_vectors import stored_generated_vector
from ish.account_cli import main
from ish.account_registry import AccountRegistry
from ish.embedding_compatibility import PROFILES, PREVIEW_INPUT, STRUCTURED_INPUT, embedding_text
from ish.embedding_recovery import (
    EmbeddingService, activate_new_messages, training_profile_selection,
    update_mailbox_embeddings,
)
from ish.message import Message
from ish.model_store import make_model_bundle, unpack_model_bundle
from ish.training_library import retained_examples
from test_training_library import command, legacy_cache, register


PROFILE = "openai/body-only-8192/text-embedding-ada-002/v1"


@pytest.fixture
def imported_library(tmp_path, capsys):
    """Import a backup with protocol 4 and 5, duplicate and unsupported vectors."""
    registry = AccountRegistry(tmp_path / "registry.sqlite")
    account = register(registry, tmp_path, "owner", "account")
    source = tmp_path / "cache.sqlite"
    legacy_cache(source, count=12, historic=3)
    with sqlite3.connect(source) as db:
        records = db.execute(
            "SELECT uid, m.msg_hash, e.data FROM folder_messages m JOIN embeddings e USING (msg_hash) "
            "WHERE uid IN (1, 2, 3) ORDER BY uid"
        ).fetchall()
        db.execute(
            "UPDATE embeddings SET data = ? WHERE msg_hash = (SELECT msg_hash FROM folder_messages WHERE uid=5)",
            (pickle.dumps([float("nan")] * 1536, protocol=5),),
        )
        db.execute(
            "UPDATE embeddings SET data=? WHERE msg_hash=(SELECT msg_hash FROM folder_messages WHERE uid=6)",
            (b"\x80\x05",),
        )
        db.execute(
            "DELETE FROM embeddings WHERE msg_hash=(SELECT msg_hash FROM folder_messages WHERE uid=7)"
        )
    assert command(registry, account, source) == 0
    capsys.readouterr()
    with registry._connect() as db:
        digest, binding = db.execute("SELECT source_digest, binding FROM training_libraries").fetchone()
        db.execute("UPDATE training_labels SET folder = 'Corrected' WHERE msg_hash = ?", (records[0][1],))
    return registry, account, source, digest, binding, records


def test_recovery_of_already_imported_snapshot(imported_library, tmp_path, capsys, monkeypatch):
    registry, account, source, digest, binding, records = imported_library
    monkeypatch.setattr("openai.OpenAI", lambda **_: pytest.fail("unexpected provider use"))
    args = ["training-embeddings", "--registry", str(registry.path), "--owner", "owner",
            "--account", account, "--snapshot", digest, "--profile", PROFILE]
    before = registry.path.read_bytes()
    assert main(args + ["assess"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["retained"] == 13
    assert report["decodable"] == report["unknown"] == 3
    assert report["verified_compatible"] == 0
    assert report["estimated_reembed"] == 12
    assert report["missing"] == 1
    assert report["incompatible_or_damaged"] == 9
    assert registry.path.read_bytes() == before

    evidence = tmp_path / "evidence.json"
    evidence.write_text(json.dumps({
        "version": 1, "owner": "owner", "account": account, "binding": binding,
        "snapshot": digest, "profile": PROFILE, "reference": "synthetic-run-log",
        "records": {key: {"source_profile": "", "sha256": hashlib.sha256(raw).hexdigest()}
                    for _, key, raw in records},
    }))
    manifest = json.loads(evidence.read_text())
    manifest["records"][records[2][1]]["source_profile"] = "unverified-custom-provider"
    evidence.write_text(json.dumps(manifest))
    assert main(args + ["verify", "--evidence", str(evidence)]) == 1
    assert main(args + ["activate"]) == 1
    manifest["records"][records[2][1]]["source_profile"] = ""
    evidence.write_text(json.dumps(manifest))
    assert main(args + ["verify", "--evidence", str(evidence)]) == 0
    assert main(args + ["activate"]) == 0
    active = {item.message.hash(): item for item in retained_examples(registry, "owner", account, PROFILE)
              if item.vector is not None}
    assert set(active) == {key for _, key, _ in records}
    assert active[records[0][1]].folder == "Corrected"
    assert (active[records[0][1]].vector == active[records[2][1]].vector).all()
    assert command(registry, account, source) == 0

    # A second origin for the exact same archive row requires explicit revocation.
    alternative = PROFILE.replace("text-embedding-ada-002", "text-embedding-3-small")
    manifest["profile"] = alternative
    evidence.write_text(json.dumps(manifest))
    other_args = args[:-1] + [alternative]
    assert main(other_args + ["verify", "--evidence", str(evidence)]) == 1
    assert "Revoke the existing origin" in capsys.readouterr().err

    mailbox_args = [*args[:7], "--profile", PROFILE]
    assert main(mailbox_args + ["deactivate", "--binding", binding]) == 0
    assert main(mailbox_args + ["activate-new", "--binding", binding]) == 0
    assert not any(item.vector is not None for item in retained_examples(registry, "owner", account, PROFILE))
    assert main(args + ["activate"]) == 0

    assert main(mailbox_args + ["revoke", "--binding", binding]) == 0
    assert not any(item.vector is not None for item in retained_examples(registry, "owner", account, PROFILE))
    assert main(other_args + ["verify", "--evidence", str(evidence)]) == 0


def test_recovery_profiles_preserve_exact_input_and_model_contract():
    body = "å" * 8192 + "excluded"
    message = Message(None, "sender", "recipient", "subject", body)
    profile = PROFILES[PROFILE]
    assert profile.text(message) == body[:8192]
    assert embedding_text(message, STRUCTURED_INPUT) == message.embedding_text()[:8192]
    assert embedding_text(message, PREVIEW_INPUT) == message.embedding_text()[:6000]
    with pytest.raises(ValueError, match="selected profile"):
        profile.validate_matrix([[0.5]], 1)
    model = SimpleNamespace(classes_=["A", "B"], n_features_in_=1536)
    payload = make_model_bundle(model, PROFILE, ["A", "B"])
    assert unpack_model_bundle(payload, PROFILE, ["A", "B"]) == (model, None)
    other = PROFILE.replace("body-only-8192", "structured-message-v1")
    assert unpack_model_bundle(payload, other, ["A", "B"])[0] is None
    model.n_features_in_ = 3072
    assert unpack_model_bundle(payload, PROFILE, ["A", "B"])[0] is None


def test_reembed_partial_failure_and_index_contract(tmp_path, capsys, monkeypatch):
    registry = AccountRegistry(tmp_path / "registry.sqlite")
    key_mount = tmp_path / "registry-key"
    registry_key = Fernet.generate_key()
    key_mount.write_bytes(registry_key)
    key_mount.chmod(0o600)
    monkeypatch.setenv("ISH_IMAP_KEY_FILE", str(key_mount))
    monkeypatch.setenv("ISH_ALLOWED_IMAP_HOSTS", "imap.example.test")
    config = tmp_path / "synthetic.yaml"
    config.write_text("""host: imap.example.test
username: mail@example.test
password: synthetic-imap
openai_api_key: synthetic
source_folders: [INBOX]
destination_folders: [Filed/0, Filed/1]
""")
    assert main(["import-yaml", "--registry", str(registry.path), "--owner", "owner",
                 "--display-name", "Synthetic", "--config", str(config)]) == 0
    account = json.loads(capsys.readouterr().out)["account_id"]
    other = register(registry, tmp_path, "other", "other")
    source = tmp_path / "cache.sqlite"
    legacy_cache(source, count=4)
    assert command(registry, account, source) == 0
    receipt = json.loads(capsys.readouterr().out)
    args = ["training-embeddings", "--registry", str(registry.path), "--owner", "owner",
            "--account", account, "--snapshot", receipt["snapshot"], "--profile", PROFILE]
    calls = []

    class Provider:
        """Simulate one committed result followed by a malformed batch."""

        def __init__(self, *, api_key, base_url, max_retries, timeout, http_client):
            assert api_key == "synthetic"
            assert base_url == "https://api.openai.com/v1"
            assert max_retries == 0
            self.embeddings = self
            self.with_raw_response = self
            self.http_client = http_client

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.http_client.close()

        def create(self, *, model, input):
            calls.extend(input)
            with registry._connect() as db:
                db.execute("PRAGMA busy_timeout=100")
                db.execute("UPDATE accounts SET display_name = 'unrelated writer' WHERE id = ?", (other,))
            items = [] if len(calls) == 2 else [
                SimpleNamespace(index=i, embedding=[0.25] * 1536) for i in range(len(input))
            ]
            return SimpleNamespace(
                headers={}, parse=lambda: SimpleNamespace(model=model, data=items[::-1]),
            )

    monkeypatch.setattr("openai.OpenAI", Provider)
    key_file = tmp_path / "key"
    key_file.touch(mode=0o600)
    run = args + ["reembed", "--allow-provider", "--limit", "3", "--batch-size", "1"]
    for path in (key_mount, key_file):
        if path != key_mount:
            path.write_bytes(registry_key.rstrip(b"=") + b"\r\n")
        assert main(run + ["--key-file", str(path)]) == 1
        assert "must differ" in capsys.readouterr().err
        assert calls == []
    with monkeypatch.context() as context:
        context.setenv("ISH_IMAP_KEY_FILE", str(tmp_path / "missing-key"))
        assert main(run) == 1
        assert calls == []
    key_mount.write_bytes(Fernet.generate_key())
    assert main(run) == 1
    assert calls == []
    key_mount.write_bytes(registry_key)

    assert main(run) == 1
    assert "Previously committed" in capsys.readouterr().err
    from ish import provider_budget

    clock = provider_budget.time.time
    monkeypatch.setattr(provider_budget.time, "time", lambda: clock() + 10)
    assert main(run) == 0
    assert calls.count(calls[0]) == 1
    assert calls.count(calls[1]) == 1
    capsys.readouterr()
    assert main(args + ["assess"]) == 0
    assert json.loads(capsys.readouterr().out)["uncertain_inputs"] == 1
    mailbox_args = args[:7] + ["--profile", PROFILE]
    assert main(mailbox_args + ["acknowledge-uncertain", "--binding", receipt["binding"]]) == 0
    assert main(run) == 0
    assert calls.count(calls[1]) == 2
    assert all(len(value) <= 8192 and "From:" not in value for value in calls)
    assert main(run) == 0
    assert len(calls) == 5
    assert not any(item.vector is not None for item in retained_examples(registry, "owner", account, PROFILE))

    # Deny foreign owners, different accounts, and stale bindings before loading evidence or keys.
    unopenable = tmp_path / "absent"
    for overrides in (["--account", other], ["--owner", "other", "--account", other]):
        assert main(args + overrides + ["verify", "--evidence", str(unopenable)]) == 1
        assert "Could not access" not in capsys.readouterr().err
    assert main(args + ["activate"]) == 0
    binding = receipt["binding"]
    assert training_profile_selection(registry, "owner", account, binding)[0] == PROFILE
    message = Message(None, "sender", None, "new subject", "new body")

    def embed(profile, texts):
        assert profile.id == PROFILE
        calls.extend(texts)
        return [[0.5] * 1536]

    key = message.hash()
    request = dict(registry=registry, owner="owner", account=account, binding=binding, profile=PROFILE,
                   candidates=[(key, message, 0)])
    assert EmbeddingService().ensure_embeddings(**request) == ({}, set())
    service = EmbeddingService(embed=embed, allow_provider=True, limit=1)
    assert service.ensure_embeddings(**request) == ({key: "created"}, set())
    assert calls[-1] == "new body"
    assert EmbeddingService().ensure_embeddings(**request) == ({key: "reused"}, set())
    assert stored_generated_vector(registry, "owner", account, binding, PROFILE, message)[0] == 0.5
    assert len(calls) == 6

    with registry._connect() as db:
        db.execute("UPDATE account_imap_configuration SET settings=? WHERE account_id=?",
                   (json.dumps(dict(host="imap.example.test", username="different@example.test")), account))
    assert EmbeddingService(embed=embed, allow_provider=True, limit=1).ensure_embeddings(**request) == ({}, set())
    assert training_profile_selection(registry, "owner", account, binding) is None
    assert main(run) == 1
    assert len(calls) == 6


@pytest.mark.parametrize("uncertain", [False, True], ids=("rejected", "interrupted"))
def test_archive_request_claims_control_later_indexed_requests(imported_library, uncertain):
    """Share durable input claims across recovery, restart and indexing."""
    from unittest.mock import Mock

    from ish.embedding_recovery import EmbeddingRecovery
    from ish.provider_budget import ProviderRejected

    registry, account, _, snapshot, binding, _ = imported_library
    recovery = EmbeddingRecovery(registry, "owner", account, snapshot, PROFILE)
    attempted = []

    def interrupted(profile, texts):
        attempted.extend(texts)
        if uncertain:
            raise KeyboardInterrupt
        raise ProviderRejected("embedding_rate_wait", {})

    if uncertain:
        with pytest.raises(KeyboardInterrupt):
            recovery.reembed(interrupted, limit=1, batch_size=1)
    else:
        with pytest.raises(ValueError, match="embedding_rate_wait"):
            recovery.reembed(interrupted, limit=1, batch_size=1)
    text, = attempted
    message = Message(None, "new sender", None, "new subject", text)
    key = message.hash()

    restarted = type(registry)(registry.path)
    activate_new_messages(restarted, "owner", account, binding, PROFILE)
    provider = Mock(return_value=[[0.125] * 1536])
    request = dict(registry=restarted, owner="owner", account=account, binding=binding, profile=PROFILE,
                   candidates=[(key, message, 0)])
    service = EmbeddingService(embed=provider, allow_provider=True, limit=1)
    if uncertain:
        assert service.ensure_embeddings(**request) == ({}, {"embedding_request_uncertain"})
        provider.assert_not_called()
        assert update_mailbox_embeddings(
            restarted, "owner", account, binding, PROFILE, "acknowledge-uncertain",
        ) == {"released": 1}
    assert service.ensure_embeddings(**request) == ({key: "created"}, set())
    provider.assert_called_once_with(PROFILES[PROFILE], [text])


def test_fresh_profile_allows_indexing_and_provider_does_not_hold_registry_writer(tmp_path):
    """Allow a new account to start, without blocking a second account's writes."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from ish.account_mailbox import mailbox_binding

    registry = AccountRegistry(tmp_path / "registry.sqlite")
    account = register(registry, tmp_path, "owner", "account")
    other = register(registry, tmp_path, "other", "other")
    binding = mailbox_binding(dict(host="imap.example.test", username="mail@example.test"))
    assert training_profile_selection(registry, "owner", account, binding) is None
    activate_new_messages(registry, "owner", account, binding, PROFILE)
    selected, revision = training_profile_selection(registry, "owner", account, binding)
    assert selected == PROFILE
    message = Message(None, "sender", None, "subject", "new body")
    request = dict(registry=registry, owner="owner", account=account, binding=binding, profile=PROFILE,
                   generation=revision, candidates=[(message.hash(), message, 0)])
    entered, finish = Event(), Event()

    def embed(profile, texts):
        assert texts == ["new body"]
        entered.set()
        assert finish.wait(5)
        return [[0.25] * profile.dimension]

    service = EmbeddingService(embed=embed, allow_provider=True, limit=1)
    with ThreadPoolExecutor() as pool:
        future = pool.submit(service.ensure_embeddings, **request)
        try:
            assert entered.wait(5)
            with registry._connect() as db:
                db.execute("PRAGMA busy_timeout=100")
                db.execute("UPDATE accounts SET display_name = 'unrelated write' WHERE id = ?", (other,))
            assert EmbeddingService(embed=lambda *_: pytest.fail("duplicate provider call"),
                                    allow_provider=True, limit=1).ensure_embeddings(**request) == (
                {}, {"embedding_request_uncertain"},
            )
        finally:
            finish.set()
        assert future.result() == ({message.hash(): "created"}, set())

    assert stored_generated_vector(registry, "owner", account, binding, PROFILE, message)[0] == 0.25
    activate_new_messages(registry, "owner", account, binding, PROFILE)
    assert training_profile_selection(registry, "owner", account, binding) == (PROFILE, revision)


@pytest.mark.parametrize("interrupt", [True, False])
def test_unconfirmed_index_request_is_not_rebilled_on_restart(tmp_path, capsys, interrupt):
    """Keep the original claim after interruption or an identity change before commit."""
    registry = AccountRegistry(tmp_path / "registry.sqlite")
    account = register(registry, tmp_path, "owner", "account")
    args = ["training-embeddings", "--registry", str(registry.path), "--owner", "owner", "--account", account]
    assert main(args + ["binding"]) == 0
    binding = json.loads(capsys.readouterr().out)["binding"]
    assert main(args + ["--profile", PROFILE, "activate-new", "--binding", binding]) == 0
    message = Message(None, "sender", None, "subject", "new body")

    key = message.hash()
    request = dict(registry=registry, owner="owner", account=account, binding=binding, profile=PROFILE,
                   candidates=[(key, message, 0)])

    def interrupted(profile, texts):
        if interrupt:
            raise KeyboardInterrupt
        with registry._connect() as db:
            db.execute("UPDATE legacy_imap_bindings SET username=? WHERE account_id=?",
                       ("changed@example.test", account))
        return [[0.25] * profile.dimension]

    service = EmbeddingService(embed=interrupted, allow_provider=True, limit=1)
    if interrupt:
        with pytest.raises(KeyboardInterrupt):
            service.ensure_embeddings(**request)
    else:
        assert service.ensure_embeddings(**request) == ({}, {"embedding_request_uncertain"})
        assert training_profile_selection(registry, "owner", account, binding) is None
        with registry._connect() as db:
            db.execute("UPDATE legacy_imap_bindings SET username=? WHERE account_id=?",
                       ("mail@example.test", account))

    def embed(profile, texts):
        return [[0.5] * profile.dimension]

    restarted = EmbeddingService(embed=embed, allow_provider=True, limit=1)
    assert stored_generated_vector(registry, "owner", account, binding, PROFILE, message) is None
    assert restarted.ensure_embeddings(**request) == ({}, {"embedding_request_uncertain"})
    assert update_mailbox_embeddings(
        registry, "owner", account, binding, PROFILE, "acknowledge-uncertain",
    ) == {"released": 1}
    assert restarted.ensure_embeddings(**request) == ({key: "created"}, set())
    assert stored_generated_vector(registry, "owner", account, binding, PROFILE, message)[0] == 0.5
