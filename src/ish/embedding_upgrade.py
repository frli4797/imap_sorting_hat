"""Fence the one-time transition from mixed archive and generated vectors."""

_MIXED = """
    SELECT DISTINCT vector.profile, vector.input_digest FROM training_libraries library
    JOIN archive_embedding_attestations attestation ON attestation.library_id=library.id
    JOIN generated_training_vectors vector ON vector.scope_id=scope.id
        AND vector.profile=attestation.profile AND vector.input_digest=attestation.input_digest
    WHERE (library.owner_id, library.account_id, library.binding) =
          (scope.owner_id, scope.account_id, scope.binding)
"""


def _exists(db, table):
    """Find an optional table in an older registry."""
    return db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name=?", (table,)).fetchone()


def migrate_embeddings(db):
    """Reset derived completions and hold ambiguous mailboxes in the upgrade transaction."""
    if _exists(db, "index_embeddings"):
        db.execute("DELETE FROM index_embeddings")
    if not _exists(db, "training_embedding_scopes"):
        return
    columns = {row[1] for row in db.execute("PRAGMA table_info(training_embedding_scopes)")}
    if "upgrade_hold" not in columns:
        db.execute("ALTER TABLE training_embedding_scopes ADD COLUMN upgrade_hold INTEGER NOT NULL DEFAULT 0")
    if all(_exists(db, table) for table in (
        "archive_embedding_attestations", "training_libraries", "generated_training_vectors",
    )):
        db.execute(f"UPDATE training_embedding_scopes AS scope SET upgrade_hold=1 WHERE EXISTS ({_MIXED})")
    db.execute("DROP INDEX IF EXISTS archive_attestations_by_input")


def held_inputs(db, scope):
    """List only exact-input references for explicit, offline upgrade resolution."""
    return set(db.execute(
        f"""SELECT overlap.profile, overlap.input_digest
            FROM training_embedding_scopes scope, generated_training_vectors overlap
            WHERE scope.id=? AND scope.upgrade_hold=1 AND overlap.scope_id=scope.id
              AND (overlap.profile, overlap.input_digest) IN ({_MIXED})""", (scope,),
    ))


def resolve_hold(db, scope, kept, discarded):
    """Require an explicit disposition for every disputed reference and preserve its claims."""
    if kept & discarded or kept | discarded != held_inputs(db, scope):
        raise ValueError("Give each held input exactly one disposition.")
    db.executemany("DELETE FROM generated_training_vectors WHERE scope_id=? AND profile=? AND input_digest=?",
                   ((scope, profile, digest) for profile, digest in discarded))
    db.execute(
        "UPDATE training_embedding_scopes SET upgrade_hold=0, generation=generation+1 WHERE id=?", (scope,),
    )
