"""Upgrade registry embedding evidence and scheduling state."""

EMBEDDING_QUEUE_TABLE = """CREATE TABLE IF NOT EXISTS index_embedding_priority (
        scope INTEGER NOT NULL, hash TEXT NOT NULL, priority INTEGER NOT NULL, turn INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (scope, hash),
        FOREIGN KEY (scope, hash) REFERENCES index_content(scope, hash)
    ) WITHOUT ROWID"""
EMBEDDING_QUEUE_ORDER = """CREATE INDEX IF NOT EXISTS index_embedding_priority_by_turn
       ON index_embedding_priority(scope, priority, turn, hash)"""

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
    """Hold ambiguous mailboxes while preserving unresolved inputs."""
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


def migrate_discovery(db):
    """Keep ordered outstanding work and discard generation-specific completion hints."""
    selected = _exists(db, "training_embedding_scopes")
    if selected:
        columns = {row[1] for row in db.execute("PRAGMA table_info(training_embedding_scopes)")}
        for name, declaration in (("discovery_after", "TEXT"), ("discovery_complete", "INTEGER NOT NULL DEFAULT 0")):
            if name not in columns:
                db.execute(f"ALTER TABLE training_embedding_scopes ADD COLUMN {name} {declaration}")
    legacy = _exists(db, "index_embeddings")
    if _exists(db, "index_embedding_priority"):
        columns = {row[1] for row in db.execute("PRAGMA table_info(index_embedding_priority)")}
        if "turn" not in columns:
            db.execute("ALTER TABLE index_embedding_priority ADD COLUMN turn INTEGER NOT NULL DEFAULT 0")
    elif legacy:
        db.execute(EMBEDDING_QUEUE_TABLE)
    else:
        return
    if legacy:
        active = """SELECT e.scope, e.hash, e.attempted, e.completed
            FROM index_embeddings e JOIN index_scopes i ON i.id=e.scope
            JOIN training_embedding_scopes s ON (s.owner_id, s.account_id, s.binding)=(i.owner, i.account, i.binding)
            WHERE e.profile=s.active_profile AND e.generation=s.generation""" if selected else (
                "SELECT scope, hash, attempted, completed FROM index_embeddings WHERE 0"
            )
        db.execute(
            f"""WITH active AS NOT MATERIALIZED ({active}), work AS (
                SELECT p.scope, p.hash, CASE WHEN a.completed=1 AND p.priority=0 THEN 2 ELSE p.priority END AS lane,
                       COALESCE(a.attempted, 0) AS attempted
                FROM index_embedding_priority p LEFT JOIN active a USING (scope, hash)
                WHERE EXISTS (SELECT 1 FROM index_observations o WHERE o.scope=p.scope AND o.hash=p.hash)
                UNION ALL
                SELECT a.scope, a.hash, 2, a.attempted FROM active a WHERE a.completed=0
                AND NOT EXISTS (SELECT 1 FROM index_embedding_priority p WHERE p.scope=a.scope AND p.hash=a.hash)
                AND EXISTS (SELECT 1 FROM index_observations o WHERE o.scope=a.scope AND o.hash=a.hash)
            )
            INSERT INTO index_embedding_priority (scope, hash, priority, turn)
            SELECT scope, hash, lane, ROW_NUMBER() OVER (PARTITION BY scope, lane ORDER BY attempted, hash)
            FROM work WHERE 1
            ON CONFLICT(scope, hash) DO UPDATE SET priority=excluded.priority, turn=excluded.turn""",
        )
        db.execute("DROP TABLE index_embeddings")
    db.execute(EMBEDDING_QUEUE_ORDER)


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
        """UPDATE training_embedding_scopes SET upgrade_hold=0, generation=generation+1,
           discovery_after=NULL, discovery_complete=0 WHERE id=?""", (scope,),
    )
