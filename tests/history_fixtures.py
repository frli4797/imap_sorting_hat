"""Small synthetic history inputs for the converter and retained registry readers."""

import importlib.util
from pathlib import Path
from uuid import uuid4

PROFILE = "openai/body-only-8192/text-embedding-ada-002/v1"
DESTINATIONS = tuple(f"Filed/{i}" for i in range(9))

# v0.1.1 cache layout from 31a5f00. The converter must ignore the vector table.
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


def converter_module():
    """Load the operator's standalone script from the source checkout."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "convert_v011_history.py"
    spec = importlib.util.spec_from_file_location("convert_v011_history", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def existing_history(registry, owner, account, binding, rows):
    """Seed retained message and label rows in the layout used before the converter."""
    from ish.training_library import _SCHEMA, _library_exists

    library = str(uuid4())
    with registry._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        if not _library_exists(db):
            for statement in _SCHEMA:
                db.execute(statement)
        db.execute(
            """INSERT INTO training_libraries
               (id, account_id, owner_id, binding, source_digest, source_format, destinations)
               VALUES (?, ?, ?, ?, 'legacy', 'v0.1.1-layout', '[]')""", (library, account, owner, binding),
        )
        for message, folder in rows:
            key = message.hash()
            db.execute("INSERT INTO training_content (library_id, msg_hash, from_addr, to_addr, subject, body) "
                       "VALUES (?, ?, ?, ?, ?, ?)",
                       (library, key, message.from_addr, message.to_addr, message.subject, message.body))
            db.execute("INSERT INTO training_labels (library_id, msg_hash, folder, state, provenance) "
                       "VALUES (?, ?, ?, ?, 'legacy')", (library, key, folder, "imported" if folder else "unmapped"))
