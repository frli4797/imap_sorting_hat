"""Integrity checks for retained history after the offline script retires."""

from uuid import uuid4

import pytest

from ish.account_mailbox import mailbox_binding
from ish.index_library import decoded_content_key, encode_index_content, initialize_library, scoped_id, store_content
from ish.message import Message
from ish.message_library import message_library
from ish.training_library import HISTORY_ONLY_FORMAT, TrainingConflict, _SCHEMA
from registry_fixtures import imported_moves, move_fixture, registry_fixture  # noqa: F401


@pytest.mark.parametrize("damage", ["lookup", "payload", "missing_digest"])
def test_scoped_history_reader_rejects_misdirected_or_missing_evidence(imported_moves, damage):
    registry, account = imported_moves.registry, imported_moves.accounts[0].id
    owner = 'alice'
    original = Message(None, "sender", "recipient", "Synthetic", "Body")
    other = Message(None, "sende", "rrecipient", "Synthetic", "Body")
    assert original.hash() == other.hash()
    library = str(uuid4())
    with registry._connect() as db:
        initialize_library(db)
        scope, settings = scoped_id(db, registry, owner, account, create=True)
        for sql in _SCHEMA:
            db.execute(sql)
        db.execute("ALTER TABLE training_content ADD COLUMN index_content_key TEXT")
        db.execute("ALTER TABLE training_content ADD COLUMN expected_content_digest TEXT")
        if damage == "lookup":
            store_content(db, scope, other)
        reference = store_content(db, scope, original)
        db.execute(
            """INSERT INTO training_libraries
               (id, account_id, owner_id, binding, source_digest, source_format, destinations)
               VALUES (?, ?, ?, ?, 'synthetic', ?, '[]')""",
            (library, account, owner, mailbox_binding(settings.values), HISTORY_ONLY_FORMAT),
        )
        expected = decoded_content_key(encode_index_content(original))
        db.execute(
            """INSERT INTO training_content (library_id, msg_hash, index_content_key, expected_content_digest)
               VALUES (?, ?, ?, ?)""", (library, original.hash(), reference, expected),
        )
        db.execute(
            """INSERT INTO training_labels (library_id, msg_hash, folder, state, provenance)
               VALUES (?, ?, 'Filed/0', 'imported', 'synthetic')""", (library, original.hash()),
        )
    assert next(message_library(registry, owner, account)).message == original
    with registry._connect() as db:
        if damage == "lookup":
            db.execute("UPDATE training_content SET index_content_key=?", (original.hash(),))
        elif damage == "payload":
            db.execute("UPDATE index_content SET payload=? WHERE scope=? AND hash=?",
                       (encode_index_content(other), scope, reference))
        else:
            db.execute("UPDATE training_content SET expected_content_digest=NULL")
    with pytest.raises(TrainingConflict, match="reference"):
        list(message_library(registry, owner, account))
