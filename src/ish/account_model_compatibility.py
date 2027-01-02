"""Compatibility and publication metadata shared by account training and sorting."""

from dataclasses import replace
import json
import re
from platform import python_version_tuple

from .embedding_compatibility import PROFILES


def manifest_for(scope, owner, account, *, metadata_only=False):
    """Describe the effective training identity and the runtime that reads the artifact."""
    if metadata_only:
        from importlib.metadata import version
        versions = (version("scikit-learn"), version("numpy"), version("joblib"))
    else:
        import joblib
        import numpy
        import sklearn
        versions = (sklearn.__version__, numpy.__version__, joblib.__version__)
    return dict(version=4, owner=owner, account=account, binding=scope.binding,
                destinations=list(scope.destinations), generations=scope.generations, index_scope=scope.index,
                profile=scope.selection.profile if scope.selection else None,
                generation=scope.selection.generation if scope.selection else None,
                embedding_scope=scope.selection.id if scope.selection else None,
                sklearn=versions[0], numpy=versions[1], joblib=versions[2],
                python=list(python_version_tuple()[:2]))


def compatible_manifest(raw, scope, owner, account, *, metadata_only=False):
    """Return a known manifest that matches the current indexed model scope."""
    if not scope.selection or scope.selection.profile not in PROFILES or scope.selection.held:
        return None
    try:
        saved = json.loads(raw)
    except (ValueError, TypeError):
        return None
    destinations = saved.get("destinations") if isinstance(saved, dict) else None
    if (not isinstance(destinations, list) or len(destinations) < 2
            or any(not isinstance(folder, str) or folder not in scope.generations for folder in destinations)
            or destinations != sorted(set(destinations))):
        return None
    generations = {folder: scope.generations[folder] for folder in destinations}
    if any(type(value) is not int or not 1 <= value < 2 ** 32 for value in generations.values()):
        return None
    subset = replace(scope, destinations=tuple(destinations), generations=generations)
    return saved if saved == manifest_for(subset, owner, account, metadata_only=metadata_only) else None


def publication_report(raw, manifest, published_at):
    """Require the evaluation to describe the same publication as the model row."""
    try:
        report = json.loads(raw)
        publication = report["publication"]
        digest = report["artifact_digest"]
        if (isinstance(publication, str) and publication
                and isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)
                and report["compatibility"] == manifest and report["status"] == "published"
                and report["published_at"] == published_at):
            return report
    except (ValueError, KeyError, TypeError):
        pass
    return None


def compatible_report(db, scope, owner, account, *, metadata_only=False):
    """Validate publication metadata without reading the model blob."""
    if not db.execute("SELECT 1 FROM sqlite_schema WHERE name='account_training_models'").fetchone():
        return None
    saved = db.execute(
        """SELECT published_at, compatibility, report FROM account_training_models
           WHERE owner=? AND account=? AND binding=?""", (owner, account, scope.binding),
    ).fetchone()
    if saved:
        published_at, raw_manifest, raw_report = saved
        manifest = compatible_manifest(raw_manifest, scope, owner, account, metadata_only=metadata_only)
        if manifest is not None:
            return publication_report(raw_report, manifest, published_at)
    return None
