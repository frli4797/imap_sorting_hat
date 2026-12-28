"""Compatibility and publication metadata shared by account training and sorting."""

from dataclasses import replace
import json
import re
from platform import python_version_tuple

import joblib
import numpy as np
import sklearn

from .embedding_compatibility import PROFILES


def manifest_for(scope, owner, account):
    """Describe the effective training identity and the runtime that reads the artifact."""
    return dict(version=4, owner=owner, account=account, binding=scope.binding,
                destinations=list(scope.destinations), generations=scope.generations, index_scope=scope.index,
                profile=scope.selection.profile if scope.selection else None,
                generation=scope.selection.generation if scope.selection else None,
                embedding_scope=scope.selection.id if scope.selection else None,
                sklearn=sklearn.__version__, numpy=np.__version__, joblib=joblib.__version__,
                python=list(python_version_tuple()[:2]))


def compatible_manifest(raw, scope, owner, account):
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
    return saved if saved == manifest_for(subset, owner, account) else None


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
