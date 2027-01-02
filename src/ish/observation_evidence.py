"""Evaluate label retirement from verified index windows."""

import json

from .account_mailbox import mailbox_binding
from .index_library import decode_stored_message, move_label_guards, scoped_id


CORRECTION_SECONDS = 300


def start_scan(registry, owner, account, revision):
    """Hide earlier proof before any network read and break interrupted chains."""
    with registry._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        scope, _ = scoped_id(db, registry, owner, account, revision=revision)
        if scope is not None and db.execute(
            "SELECT 1 FROM pragma_table_info('index_scopes') WHERE name='proof_pass'",
        ).fetchone():
            db.execute(
                """UPDATE index_scopes SET proof_pass=proof_pass+1,
                   proof_epoch=CASE WHEN proof_complete<>proof_pass THEN proof_pass+1 ELSE proof_epoch END
                   WHERE id=?""", (scope,),
            )


def discover_scan(db, scope, snapshot, folders_changed):
    """Stamp saved settings for training while keeping correction proof tied to the effective revision."""
    db.execute(
        """UPDATE index_scopes SET proof_pass=MAX(1, proof_pass), training_revision=?, proof_revision=?,
           proof_epoch=CASE WHEN proof_revision IS NOT ? OR ? THEN MAX(1, proof_pass) ELSE proof_epoch END
           WHERE id=?""",
        (snapshot.training_revision, snapshot.revision, snapshot.revision, folders_changed, scope),
    )


def reset_generation(db, scope, folder):
    """Discard prior UID evidence when a previously seen generation changes."""
    db.execute(
        """UPDATE index_folders SET positive_window=NULL, arrival_baseline=NULL, arrival_frontier=NULL
           WHERE scope=? AND name=?""", (scope, folder),
    )
    db.execute("UPDATE index_scopes SET proof_epoch=proof_pass WHERE id=?", (scope,))


def record_arrival(db, scope, observation, now):
    """Capture a possible retirement only at a genuine arrival's first observation."""
    db.execute(
        """WITH match AS (
               SELECT a.id, s.proof_epoch, s.proof_pass, json_extract(f.positive_window, '$.at') AS present
               FROM index_observations b JOIN index_scopes s ON s.id=b.scope
               JOIN index_folders dest ON dest.scope=b.scope AND dest.name=b.folder
               JOIN index_observations a ON a.scope=b.scope AND a.hash=b.hash AND a.folder<>b.folder
               JOIN index_folders f ON f.scope=a.scope AND f.name=a.folder AND f.validity=a.validity
               WHERE b.id=:observation AND b.scope=:scope AND b.filing_eligible=1
                 AND dest.validity=b.validity AND dest.arrival_baseline IS NOT NULL
                 AND f.listed=1 AND f.eligible=1 AND COALESCE(a.filing_eligible, f.eligible)=1 AND a.absent=0
                 AND json_extract(f.positive_window, '$.epoch')=s.proof_epoch
                 AND a.uid BETWEEN json_extract(f.positive_window, '$.first')
                               AND json_extract(f.positive_window, '$.last')
                 AND a.first_seen<=present AND present<:now
                 AND NOT EXISTS (SELECT 1 FROM index_observations peer
                                 WHERE peer.scope=b.scope AND peer.hash=b.hash AND peer.id NOT IN (a.id,b.id))
           )
           UPDATE index_observations SET (retirement_source, retirement_proof)=(
               SELECT id, json_object('epoch', proof_epoch, 'arrival_pass', proof_pass, 'present', present) FROM match
           ) WHERE id=:observation AND EXISTS (SELECT 1 FROM match)""",
        dict(scope=scope, observation=observation, now=now),
    )


def record_window(db, scope, folder, validity, first, last, present, *, caught_up, now):
    """Remember one real search range and update only copies in pending proof."""
    attempt, epoch = db.execute("SELECT proof_pass, proof_epoch FROM index_scopes WHERE id=?", (scope,)).fetchone()
    if caught_up:
        stamp = json.dumps(dict(epoch=epoch, first=first, last=last, at=now))
        db.execute(
            """UPDATE index_folders SET positive_window=?, arrival_frontier=?,
               arrival_baseline=COALESCE(arrival_baseline, (
                   SELECT ? FROM index_coverage c WHERE c.scope=index_folders.scope
                     AND c.folder=index_folders.name AND c.validity=index_folders.validity
                     AND c.completed_high IS NOT NULL
               )) WHERE scope=? AND name=?""", (stamp, now, now, scope, folder),
        )
    if not db.execute(
        """SELECT 1 FROM index_observations WHERE scope=? AND retirement_source IS NOT NULL
           AND json_extract(retirement_proof, '$.epoch')=? LIMIT 1""", (scope, epoch),
    ).fetchone():
        return
    # Select actual cancellations and confirmations before updating sparse proof.
    changes = db.execute(
        """WITH seen(uid) AS (SELECT value FROM json_each(:present))
           SELECT b.id, 0
           FROM index_observations a JOIN index_observations b ON b.scope=a.scope AND b.retirement_source=a.id
           WHERE a.scope=:scope AND a.folder=:folder AND a.validity=:validity AND a.uid IN seen
             AND json_extract(b.retirement_proof, '$.epoch')=:epoch
           UNION ALL
           SELECT b.id, b.uid IN seen
           FROM index_observations b JOIN index_observations a ON a.scope=b.scope AND a.id=b.retirement_source
           WHERE b.scope=:scope AND b.folder=:folder AND b.validity=:validity AND b.uid BETWEEN :first AND :last
             AND json_extract(b.retirement_proof, '$.epoch')=:epoch
             AND (b.uid NOT IN seen OR (
                   json_extract(b.retirement_proof, '$.confirmed') IS NULL
                   AND json_extract(b.retirement_proof, '$.arrival_pass')<:attempt
                   AND a.absent>=2
             ))""",
        dict(scope=scope, folder=folder, validity=validity, first=first, last=last,
             present=present, epoch=epoch, attempt=attempt),
    ).fetchall()
    if changes:
        db.executemany(
            """UPDATE index_observations SET
                 retirement_source=CASE WHEN ? THEN retirement_source END,
                 retirement_proof=CASE WHEN ? THEN json_set(retirement_proof, '$.confirmed', ?) END
               WHERE id=?""",
            ((keep, keep, now, observation) for observation, keep in changes),
        )


def retire_proven(db, scope, snapshot, account, now):
    """Commit valid retirements and consume their proof in the completed pass."""
    rows = db.execute(
        """SELECT a.id, b.id, b.hash, CAST(c.payload AS BLOB) FROM index_observations b
           JOIN index_scopes s ON s.id=b.scope
           JOIN index_observations a ON a.scope=b.scope AND a.id=b.retirement_source AND a.hash=b.hash
           JOIN index_content c ON c.scope=b.scope AND c.hash=b.hash
           JOIN index_folders old ON old.scope=a.scope AND old.name=a.folder AND old.validity=a.validity
           JOIN index_folders new ON new.scope=b.scope AND new.name=b.folder AND new.validity=b.validity
           WHERE b.scope=:scope AND b.retirement_source IS NOT NULL
             AND s.proof_pass=s.proof_complete AND s.proof_revision=:revision
             AND s.proof_epoch=json_extract(b.retirement_proof, '$.epoch')
             AND json_extract(b.retirement_proof, '$.confirmed') BETWEEN b.first_seen AND :now
             AND json_extract(b.retirement_proof, '$.present')>=:since
             AND b.first_seen<=:now AND a.absent>=2 AND b.absent=0
             AND old.listed=1 AND old.eligible=1 AND new.listed=1 AND new.eligible=1
             AND NOT EXISTS (
                 SELECT 1 FROM index_folders f LEFT JOIN index_coverage c
                   ON c.scope=f.scope AND c.folder=f.name AND c.validity=f.validity
                 WHERE f.scope=b.scope AND f.listed=1 AND (
                     f.arrival_baseline IS NULL OR f.arrival_baseline>b.first_seen
                     OR f.arrival_frontier IS NULL OR f.arrival_frontier NOT BETWEEN b.first_seen AND :now
                     OR c.high_water IS NULL OR c.high_water<>f.newest
                 )
             )
             AND NOT EXISTS (SELECT 1 FROM index_observations peer
                             WHERE peer.scope=b.scope AND peer.hash=b.hash AND peer.id NOT IN (a.id,b.id))
             AND NOT EXISTS (SELECT 1 FROM index_corrections x WHERE x.scope=b.scope
                             AND (x.previous IN (a.id,b.id) OR x.replacement IN (a.id,b.id)))
           ORDER BY b.id""",
        dict(scope=scope, revision=snapshot.revision, now=now, since=now-CORRECTION_SECONDS),
    ).fetchall()
    if not rows:
        return
    candidates = [observation for row in rows for observation in row[:2]]
    sources, targets, unresolved = move_label_guards(
        db, scope, account, mailbox_binding(snapshot.values), candidates=candidates,
    )
    blocked = sources | targets | unresolved
    for previous, replacement, key, payload in rows:
        if previous in blocked or replacement in blocked or decode_stored_message(key, payload) is None:
            continue
        db.execute(
            """INSERT INTO index_corrections (scope, previous, replacement, confirmed, origin)
               VALUES (?, ?, ?, ?, 'inferred')""", (scope, previous, replacement, now),
        )
        db.execute(
            "UPDATE index_observations SET retirement_source=NULL, retirement_proof=NULL WHERE scope=? AND id=?",
            (scope, replacement),
        )
