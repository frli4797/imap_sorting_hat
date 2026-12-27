"""Verify operator evidence for the one-time archive cutover."""

import hashlib
import json
import re

from .db import LEGACY_EMBEDDING_PROFILE
from .embedding_compatibility import LEGACY_INPUT, STRUCTURED_INPUT, embedding_input, has_embedding_input
from .message import Message
from .training_library import TrainingConflict
from .training_vectors import inspect_vector


def archive_bytes_match(raw, digest):
    """Check that the original vector bytes still match the approved fingerprint."""
    return type(raw) is bytes and hashlib.sha256(raw).hexdigest() == digest


def decode_archive_vector(raw, dimension):
    """Treat malformed and unsupported archived vectors as unavailable."""
    if len(raw) < dimension:
        return None
    try:
        return inspect_vector(raw, dimension)
    except ValueError:
        return None


def archive_source_matches(source_profile, profile):
    """Require a compatible source input claim before considering external evidence."""
    if profile.input_format == LEGACY_INPUT:
        return source_profile in ("", LEGACY_EMBEDDING_PROFILE)
    return profile.input_format == STRUCTURED_INPUT and source_profile == f"{STRUCTURED_INPUT}:{profile.model}"


def load_archive_evidence(path):
    """Read an operator-supplied local manifest with a bounded size."""
    with path.open("rb") as stream:
        raw = stream.read(8 * 1024 * 1024 + 1)
    if len(raw) > 8 * 1024 * 1024:
        raise ValueError("The evidence manifest exceeds 8 MiB.")
    try:
        return json.loads(raw)
    except (ValueError, RecursionError):
        raise ValueError("The evidence manifest is not valid JSON.") from None


def record_archive_evidence(db, library, profile, expected_scope, evidence):
    """Match the manifest to one archive and record each verified source fingerprint."""
    if not isinstance(evidence, dict) or any(evidence.get(key) != value for key, value in expected_scope.items()):
        raise TrainingConflict("Evidence does not match the selected recovery scope.")
    reference = evidence.get("reference")
    records = evidence.get("records")
    if (not isinstance(reference, str) or not re.fullmatch(r"[a-zA-Z0-9._-]{1,128}", reference)
            or not isinstance(records, dict) or not records):
        raise ValueError("Supply a historical evidence reference and explicit record fingerprints.")
    for key, record in records.items():
        if not isinstance(record, dict) or set(record) != {"source_profile", "sha256"}:
            raise ValueError("Supply the source profile and SHA-256 for each evidence record.")
        source = record["source_profile"]
        if not archive_source_matches(source, profile):
            raise TrainingConflict("Evidence identifies an incompatible source input.")
        raw = db.execute(
            "SELECT data FROM training_embeddings WHERE library_id=? AND msg_hash=? AND profile=?",
            (library, key, source),
        ).fetchone()
        if (not raw or not archive_bytes_match(raw[0], record.get("sha256"))
                or decode_archive_vector(raw[0], profile.dimension) is None):
            raise TrainingConflict("Evidence does not identify a decodable archive record.")
        content = db.execute(
            """SELECT from_addr, to_addr, subject, body FROM training_content
               WHERE library_id=? AND msg_hash=?""", (library, key),
        ).fetchone()
        if content is None:
            raise TrainingConflict("The attested record has no retained content.")
        message = Message(None, *content)
        if message.hash() != key or not has_embedding_input(message, profile):
            raise TrainingConflict("The attested record has incompatible retained content.")
        previous = db.execute(
            "SELECT profile FROM archive_embedding_attestations WHERE library_id=? AND source_profile=? AND msg_hash=?",
            (library, source, key),
        ).fetchone()
        if previous and previous[0] != profile.id:
            raise TrainingConflict("Revoke the existing origin attestation before changing this record.")
        _, input_digest = embedding_input(message, profile)
        db.execute(
            "INSERT OR REPLACE INTO archive_embedding_attestations VALUES (?, ?, ?, ?, ?, ?, ?)",
            (library, profile.id, key, source, record["sha256"], input_digest, reference),
        )
    return reference, records


def archive_evidence_fingerprint(db, library, profile):
    """Fingerprint approvals and whether their original bytes still match."""
    rows = db.execute(
        """SELECT a.msg_hash, a.source_profile, a.digest, a.input_digest, a.reference, e.data
           FROM archive_embedding_attestations a
           LEFT JOIN training_embeddings e ON e.library_id=a.library_id AND e.msg_hash=a.msg_hash
             AND e.profile=a.source_profile
           WHERE a.library_id=? AND a.profile=? ORDER BY a.msg_hash, a.source_profile""",
        (library, profile.id),
    )
    fingerprint = hashlib.sha256()
    damaged = False
    for key, source, digest, input_digest, reference, raw in rows:
        fingerprint.update(json.dumps((key, source, digest, input_digest, reference)).encode("utf-8"))
        if not archive_bytes_match(raw, digest):
            # Missing and mismatched bytes are both unavailable. Keep one stable identity until repaired.
            fingerprint.update(b":unavailable")
            damaged = True
    return fingerprint.hexdigest(), damaged


def legacy_archive_evidence_matches(db, scope, library, snapshot, profile):
    """Recover the expected approval set from pre-fingerprint verify and revoke records."""
    expected = {}
    events = db.execute(
        """SELECT action, details FROM training_embedding_audit
           WHERE scope_id=? AND profile=? AND action IN ('verify', 'revoke') ORDER BY id""",
        (scope, profile.id),
    )
    for action, raw_details in events:
        if action == "revoke":
            expected.clear()
        else:
            details = json.loads(raw_details)
            if details["snapshot"] == snapshot:
                for key, record in details["records"].items():
                    expected[key, record["source_profile"]] = (record["sha256"], details["reference"])
    rows = db.execute(
        """SELECT a.msg_hash, a.source_profile, a.digest, a.input_digest, a.reference,
                  c.from_addr, c.to_addr, c.subject, c.body
           FROM archive_embedding_attestations a
           LEFT JOIN training_content c ON c.library_id=a.library_id AND c.msg_hash=a.msg_hash
           WHERE a.library_id=? AND a.profile=?""", (library, profile.id),
    )
    for key, source, digest, input_digest, reference, *fields in rows:
        message = Message(None, *fields)
        if (expected.pop((key, source), None) != (digest, reference) or message.hash() != key
                or not has_embedding_input(message, profile) or embedding_input(message, profile)[1] != input_digest):
            return False
    return not expected
