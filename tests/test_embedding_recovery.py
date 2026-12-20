"""Exercise recovery against synthetic v0.1.1 and #51 records."""

from types import SimpleNamespace

import hashlib
import json
import pickle
import sqlite3

import pytest

from ish.account_cli import main
from ish.account_registry import AccountRegistry
from ish.embedding_compatibility import PROFILES, PREVIEW_INPUT, STRUCTURED_INPUT, embedding_text
from ish.embedding_recovery import EmbeddingService, active_training_profile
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
    legacy_cache(source, count=16_000, historic=3400)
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
    assert report["retained"] == 16_001
    assert report["decodable"] == report["unknown"] == 3
    assert report["verified_compatible"] == 0
    assert report["estimated_reembed"] == 16_000
    assert report["missing"] == 158
    assert report["incompatible_or_damaged"] == 15_840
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

    assert main(args + ["revoke"]) == 0
    assert not any(item.vector is not None for item in retained_examples(registry, "owner", account, PROFILE))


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
    account = register(registry, tmp_path, "owner", "account")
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
            self.http_client = http_client

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.http_client.close()

        def create(self, *, model, input):
            calls.extend(input)
            items = [] if len(calls) == 2 else [
                SimpleNamespace(index=i, embedding=[0.25] * 1536) for i in range(len(input))
            ]
            return SimpleNamespace(model=model, data=items[::-1])

    monkeypatch.setattr("openai.OpenAI", Provider)
    key_file = tmp_path / "key"
    key_file.write_text("synthetic\n")
    key_file.chmod(0o600)
    run = args + ["reembed", "--allow-provider", "--key-file", str(key_file),
                  "--limit", "3", "--batch-size", "1"]
    assert main(run) == 1
    assert "Previously committed" in capsys.readouterr().err
    assert main(run) == 0
    assert calls.count(calls[0]) == 1
    assert calls[1] == calls[2]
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
    assert active_training_profile(registry, "owner", account, binding) == PROFILE
    message = Message(None, "sender", None, "new subject", "new body")
    inputs = dict(registry=registry, owner="owner", account=account, binding=binding,
                  message=message, msg_hash=message.hash(), profile=PROFILE)

    def embed(profile, texts):
        assert profile.id == PROFILE
        calls.extend(texts)
        return [[0.5] * 1536]

    assert EmbeddingService().ensure_embedding(**inputs) == "pending"
    service = EmbeddingService(embed=embed, allow_provider=True, limit=1)
    assert service.ensure_embedding(**inputs) == "created"
    assert calls[-1] == "new body"
    assert EmbeddingService().ensure_embedding(**inputs) == "reused"
    assert EmbeddingService().vector_for(**inputs)[0] == 0.5
    assert len(calls) == 6

    with registry._connect() as db:
        db.execute("INSERT INTO account_imap_configuration (account_id, version, settings) VALUES (?, 1, ?)",
                   (account, json.dumps(dict(host="imap.example.test", username="different@example.test"))))
    assert EmbeddingService(embed=embed, allow_provider=True, limit=1).ensure_embedding(**inputs) == "pending"
    assert active_training_profile(registry, "owner", account, binding) is None
    assert main(run) == 1
    assert len(calls) == 6
