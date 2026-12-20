"""Offline recovery fixtures for the standalone cache and account registry."""

import json
import pickle
import shutil
import sqlite3

import numpy as np
import pytest

from ish.account_cli import main
from ish.account_registry import AccountRegistry
from ish.db import LEGACY_EMBEDDING_PROFILE, SQLiteCache
from ish.embedding_store import EMBEDDING_INPUT_PROFILE
from ish.message import Message
from ish.training_library import retained_examples


# v0.1.1 (31a5f00), src/ish/db.py. Do not initialize this with today's cache class.
LEGACY_SCHEMA = """
CREATE TABLE messages_content (
    msg_hash TEXT PRIMARY KEY, from_addr TEXT, to_addr TEXT, subject TEXT, body TEXT
);
CREATE TABLE folder_messages (
    folder TEXT, uid INTEGER, msg_hash TEXT, PRIMARY KEY (folder, uid),
    FOREIGN KEY (msg_hash) REFERENCES messages_content(msg_hash) ON DELETE CASCADE
);
CREATE TABLE embeddings (
    msg_hash TEXT PRIMARY KEY, data BLOB,
    FOREIGN KEY (msg_hash) REFERENCES messages_content(msg_hash) ON DELETE CASCADE
);
"""
DESTINATIONS = tuple(f"Filed/{i}" for i in range(9))


def legacy_cache(path, *, count=1, historic=0, suffix=""):
    """Build raw v0.1.1 rows, including API lists and shelf-converted ndarrays."""
    with sqlite3.connect(path) as db:
        db.executescript(LEGACY_SCHEMA)
        for i in range(count + 1):
            # The last row has no mapping (for example after UID reuse).
            body = f"Synthetic body {i}{suffix}" if i else "a" * 8192 + "excluded by v0.1.1"
            message = Message(None, "sender@example.test", None, "" if i % 2 else f"subject {i}", body)
            key = message.hash()
            db.execute("INSERT INTO messages_content VALUES (?, ?, ?, ?, ?)",
                       (key, message.from_addr, message.to_addr, message.subject, message.body))
            if i < count:
                db.execute("INSERT INTO folder_messages VALUES (?, ?, ?)",
                           (DESTINATIONS[i % 9], i + 1, key))
            # The API returned a Python list. The shelve converter can store an ndarray.
            if i % 101 != 100:
                vector = [0.125] * 1536 if i == 0 else np.array([0.25, 0.5], dtype=np.float64)
                if i == 1:
                    vector = np.full(1536, 0.25)
                elif i == 2:
                    vector = [0.125] * 1536
                db.execute("INSERT INTO embeddings VALUES (?, ?)",
                           (key, pickle.dumps(vector, protocol=4 if i == 2 else 5)))
    return {i + 1 for i in range(historic, count)}


def register(registry, tmp_path, owner, name, username="mail@example.test"):
    """Register synthetic legacy settings without contacting a mailbox."""
    config = tmp_path / f"{name}.yaml"
    config.write_text(f"host: imap.example.test\nusername: {username}\n")
    return registry.bootstrap(owner, name, config).id


def command(registry, account, source, *extra, owner="owner", username="mail@example.test"):
    """Run the same offline entry point as the packaged operator command."""
    return main([
        "import-training-cache", "--registry", str(registry.path), "--owner", owner,
        "--account", account, "--source", str(source), "--source-host", "imap.example.test",
        "--source-username", username, *extra,
        *(argument for folder in DESTINATIONS for argument in ("--destination", folder)),
    ])


def test_direct_v011_upgrade_preserves_all_rows_and_rolls_back(tmp_path, capsys):
    registry = AccountRegistry(tmp_path / "registry.sqlite")
    account = register(registry, tmp_path, "owner", "primary")
    source = tmp_path / "cache.sqlite"
    synthetic_live_uids = legacy_cache(source, count=16_000, historic=3400)
    original = source.read_bytes()
    registry_before = registry.path.read_bytes()
    backup = tmp_path / "registry-backup.sqlite"
    shutil.copy2(registry.path, backup)

    assert command(registry, account, source, "--dry-run") == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["records"]["content"] == dict(source=16_001, imported=16_001, reused=0, unresolved=1)
    assert plan["preserved_examples"] == 16_000
    assert plan["immediately_usable_examples"] == 0
    assert registry.path.read_bytes() == registry_before

    assert command(registry, account, source) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["records"] == plan["records"]
    with sqlite3.connect(source) as old, registry._connect(read_only=True) as db:
        for original_query, imported_query in (
            ("SELECT * FROM messages_content ORDER BY msg_hash",
             "SELECT msg_hash, from_addr, to_addr, subject, body FROM training_content ORDER BY msg_hash"),
            ("SELECT * FROM folder_messages ORDER BY folder, uid",
             "SELECT folder, uid, msg_hash FROM training_observations ORDER BY folder, uid"),
            ("SELECT * FROM embeddings ORDER BY msg_hash",
             "SELECT msg_hash, data FROM training_embeddings ORDER BY msg_hash"),
        ):
            assert old.execute(original_query).fetchall() == db.execute(imported_query).fetchall()
        assert db.execute("SELECT COUNT(*) FROM training_embeddings WHERE profile = ''").fetchone() == (15_843,)
        evidence = db.execute("SELECT folder, uid, uidvalidity, evidence FROM training_observations").fetchall()
        historical_hashes = {key for uid, key in old.execute("SELECT uid, msg_hash FROM folder_messages")
                             if uid not in synthetic_live_uids}
        assert len({folder for folder, *_ in evidence}) == 9
        assert sum(uid not in synthetic_live_uids for _, uid, _, _ in evidence) == 3400
        assert all(validity is None and kind == "historical" for _, _, validity, kind in evidence)

    retained = list(retained_examples(registry, "owner", account, EMBEDDING_INPUT_PROFILE))
    assert len(retained) == 16_001
    assert sum(example.state == "imported" for example in retained) == 16_000
    assert all(example.vector is None for example in retained)
    assert historical_hashes <= {example.message.hash() for example in retained}

    assert command(AccountRegistry(registry.path), account, source) == 0
    repeat = json.loads(capsys.readouterr().out)
    assert repeat["records"]["content"]["reused"] == 16_001
    shutil.copy2(backup, registry.path)  # Restore before allowing any registry writers.
    assert registry.path.read_bytes() == registry_before
    assert command(registry, account, source) == 0
    assert source.read_bytes() == original


def test_profiled_cache_preserves_copies_and_selects_only_compatible_vectors(tmp_path, capsys):
    registry = AccountRegistry(tmp_path / "registry.sqlite")
    account = register(registry, tmp_path, "owner", "primary")
    source = tmp_path / "profiled.sqlite"
    cache = SQLiteCache(str(source))
    other_profile = "structured-message-v1:text-embedding-3-small"
    expected = {}
    uids = {}
    for uid in range(1, 7):
        message = Message(uid, "sender@example.test", "", f"subject {uid}", f"body {uid}")
        key = cache.store_message(DESTINATIONS[0], uid, message)
        uids[uid] = key
        if uid == 1:
            cache.store_embedding(key, [0.125] * 1536, EMBEDDING_INPUT_PROFILE)
            cache.store_embedding(key, [0.25] * 1536, other_profile)
            cache.store_embedding(key, [0.75] * 1536, LEGACY_EMBEDDING_PROFILE)
            expected[message.subject] = 0.125
        elif uid == 2:
            cache.store_embedding(key, np.full(1536, 0.5), EMBEDDING_INPUT_PROFILE)
            expected[message.subject] = 0.5
        elif uid == 3:
            cache.store_embedding(key, np.ones(2), EMBEDDING_INPUT_PROFILE)
        elif uid == 4:
            cache.store_embedding(key, [0.25] * 1536, EMBEDDING_INPUT_PROFILE)
            cache.conn.execute("INSERT INTO folder_messages VALUES (?, ?, ?)", (DESTINATIONS[1], uid, key))
        elif uid == 5:
            cache.conn.execute("INSERT INTO folder_messages VALUES (?, ?, ?)", (DESTINATIONS[0], 50, key))
    cache.close()

    original = source.read_bytes()
    assert command(registry, account, source, "--source-provider", "openai",
                   "--embedding-profile", EMBEDDING_INPUT_PROFILE) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["immediately_usable_examples"] == 2
    assert report["preserved_examples"] == 6
    assert report["labeled_examples"] == 5
    assert report["records"]["embeddings"] == dict(source=6, imported=6, reused=0, unresolved=2)
    with sqlite3.connect(source) as old, registry._connect(read_only=True) as db:
        assert old.execute(
            "SELECT * FROM embeddings ORDER BY msg_hash, profile"
        ).fetchall() == db.execute(
            """SELECT msg_hash, profile, data, source_created_at, source_updated_at
               FROM training_embeddings ORDER BY msg_hash, profile"""
        ).fetchall()
        assert db.execute("SELECT COUNT(*) FROM training_observations WHERE msg_hash = ?", (uids[5],)).fetchone() == (2,)
    items = list(retained_examples(registry, "owner", account, EMBEDDING_INPUT_PROFILE))
    assert {item.message.subject: item.vector[0] for item in items
            if item.vector is not None and item.state == "imported"} == expected
    assert sum(item.state == "ambiguous" for item in items) == 1
    assert all(item.message.uid is None for item in items)
    assert source.read_bytes() == original
    with registry._connect() as db:
        db.execute("UPDATE training_labels SET state = 'ambiguous', folder = NULL WHERE msg_hash = ?", (uids[1],))
    assert command(registry, account, source, "--source-provider", "openai",
                   "--embedding-profile", EMBEDDING_INPUT_PROFILE) == 0
    assert json.loads(capsys.readouterr().out)["immediately_usable_examples"] == 1


def test_bad_cache_rolls_back_partial_inserts_and_retries(tmp_path, capsys):
    registry = AccountRegistry(tmp_path / "registry.sqlite")
    account = register(registry, tmp_path, "owner", "primary")
    source = tmp_path / "bad.sqlite"
    legacy_cache(source)
    good = tmp_path / "good.sqlite"
    shutil.copy2(source, good)
    with sqlite3.connect(source) as db:
        db.execute("UPDATE embeddings SET data = ?", (b"\x80\x05",))
    bad = source.read_bytes()
    before = registry.path.read_bytes()
    assert command(registry, account, source) == 1
    assert "invalid embedding blob" in capsys.readouterr().err
    assert registry.path.read_bytes() == before
    assert source.read_bytes() == bad
    assert command(registry, account, good) == 0
    first = registry.path.read_bytes()
    assert command(registry, account, good, "--destination", "Different") == 3
    assert registry.path.read_bytes() == first

    with registry._connect() as db:
        db.execute("UPDATE training_labels SET folder = 'Corrected' WHERE state = 'imported'")
    assert command(registry, account, good) == 0
    assert {item.folder for item in retained_examples(registry, "owner", account)} == {None, "Corrected"}


def test_current_binding_isolates_identical_content_and_overlapping_uids(tmp_path, capsys):
    registry = AccountRegistry(tmp_path / "registry.sqlite")
    a = register(registry, tmp_path, "owner", "primary")
    b = register(registry, tmp_path, "owner", "second", username="second@example.test")
    c = register(registry, tmp_path, "other-owner", "third")
    source = tmp_path / "backup.sqlite"
    assert command(registry, c, source) == 1
    assert "does not belong" in capsys.readouterr().err
    assert command(registry, b, source) == 3
    assert "binding does not match" in capsys.readouterr().err
    legacy_cache(source, count=2)
    assert command(registry, a, source) == 0
    assert list(retained_examples(registry, "owner", b)) == []
    with pytest.raises(ValueError, match="does not belong"):
        list(retained_examples(registry, "owner", c))
    assert command(registry, b, source, username="second@example.test") == 0
    assert command(registry, c, source, owner="other-owner") == 0
    with registry._connect() as db:
        assert db.execute("SELECT COUNT(*) FROM training_libraries").fetchone() == (3,)
        assert db.execute("SELECT COUNT(DISTINCT msg_hash), COUNT(*) FROM training_content").fetchone() == (3, 9)
        db.execute("INSERT INTO account_imap_configuration (account_id, version, settings) VALUES (?, 1, ?)",
                   (a, json.dumps(dict(host="imap.example.test", username="second@example.test"))))
    assert list(retained_examples(registry, "owner", a)) == []
    assert len(list(retained_examples(registry, "owner", b))) == 3
    assert len(list(retained_examples(registry, "other-owner", c))) == 3
    assert command(registry, a, source) == 3


def test_pickle_with_global_is_archived_without_execution(tmp_path, capsys):
    registry = AccountRegistry(tmp_path / "registry.sqlite")
    account = register(registry, tmp_path, "owner", "primary")
    source = tmp_path / "profiled.sqlite"
    marker = tmp_path / "pickle-executed"

    class Untrusted:
        def __reduce__(self):
            return marker.touch, ()

    cache = SQLiteCache(str(source))
    key = cache.store_message(DESTINATIONS[0], 1, Message(1, "", "", "", "synthetic"))
    cache.store_embedding(key, Untrusted(), EMBEDDING_INPUT_PROFILE)
    cache.close()
    assert command(registry, account, source, "--embedding-profile", EMBEDDING_INPUT_PROFILE) == 0
    assert json.loads(capsys.readouterr().out)["immediately_usable_examples"] == 0
    assert not marker.exists()


def test_shelf_wrong_schema_and_empty_cache_do_not_start_empty(tmp_path, capsys):
    registry = AccountRegistry(tmp_path / "registry.sqlite")
    account = register(registry, tmp_path, "owner", "primary")
    shelf = tmp_path / "embd"
    shelf.write_bytes(b"synthetic shelf header")
    empty = tmp_path / "empty.sqlite"
    with sqlite3.connect(empty) as db:
        db.executescript(LEGACY_SCHEMA)
    before = registry.path.read_bytes()
    assert command(registry, account, shelf) == 1
    assert "Shelf inputs require separate recovery" in capsys.readouterr().err
    assert command(registry, account, registry.path) == 1
    assert command(registry, account, empty) == 1
    assert registry.path.read_bytes() == before


@pytest.mark.parametrize("damage", [
    "DELETE FROM training_embeddings WHERE msg_hash = (SELECT MIN(msg_hash) FROM training_embeddings)",
    "DELETE FROM training_observations WHERE uid = 1",
    "UPDATE training_embeddings SET data = zeroblob(length(data))",
    "UPDATE training_content SET subject = 'changed'",
])
def test_repeat_and_dry_run_verify_retained_records(tmp_path, capsys, damage):
    registry = AccountRegistry(tmp_path / "registry.sqlite")
    account = register(registry, tmp_path, "owner", "primary")
    source = tmp_path / "backup.sqlite"
    legacy_cache(source)
    assert command(registry, account, source) == 0
    capsys.readouterr()
    with registry._connect() as db:
        db.execute(damage)
    before = registry.path.read_bytes()
    for options in (("--dry-run",), ()):
        assert command(registry, account, source, *options) == 3
        output = capsys.readouterr()
        assert "retained records" in output.err
        assert not output.out
    assert registry.path.read_bytes() == before


def test_matching_profile_does_not_establish_provider(tmp_path, capsys):
    registry = AccountRegistry(tmp_path / "registry.sqlite")
    account = register(registry, tmp_path, "owner", "primary")
    source = tmp_path / "alternate-endpoint.sqlite"
    # The cache contains no endpoint field. A different endpoint can store
    # the exact same profile string and vector dimensions.
    cache = SQLiteCache(str(source))
    key = cache.store_message(DESTINATIONS[0], 1, Message(1, "", "", "", "synthetic"))
    cache.store_embedding(key, [0.125] * 1536, EMBEDDING_INPUT_PROFILE)
    cache.close()

    assert command(registry, account, source, "--embedding-profile", EMBEDDING_INPUT_PROFILE) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["decodable_embeddings"] == 1
    assert report["immediately_usable_examples"] == 0
    assert report["records"]["embeddings"]["unresolved"] == 1
    with registry._connect(read_only=True) as db:
        assert db.execute("SELECT provider FROM training_embeddings").fetchone() == (None,)
    example, = retained_examples(registry, "owner", account, EMBEDDING_INPUT_PROFILE)
    assert example.vector is None
