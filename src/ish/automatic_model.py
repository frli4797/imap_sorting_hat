"""Load and recheck a model published by independent account training."""

import hashlib
import io
import json
from dataclasses import dataclass

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.validation import check_is_fitted

from .account_training import _compatibility, _matches
from .embedding_compatibility import PROFILES
from .model_store import has_destination_classes
from .preview_runner import PreviewError
from .training_corpus import TrainingScope, resolve_scope


@dataclass(frozen=True)
class AutomaticModel:
    """Hold the classifier and the publication that authorizes its predictions."""

    scope: TrainingScope
    publication: str
    classifier: RandomForestClassifier

    def predict(self, vectors):
        """Reject invalid probability matrices before ranking any messages."""
        try:
            scores = np.asarray(self.classifier.predict_proba(vectors))
            if (scores.shape == (len(vectors), len(self.classifier.classes_))
                    and np.isfinite(scores).all() and ((0 <= scores) & (scores <= 1)).all()
                    and np.allclose(scores.sum(axis=1), 1.0, rtol=0, atol=1e-8)):
                return scores
        except Exception:
            pass  # Library exceptions can contain message or registry details.
        raise PreviewError("model_prediction_invalid")


def _publication(db, registry, owner, account, revision, *, include_artifact=False):
    """Read the scoped publication and compare its manifest to current registry state."""
    scope, _, _ = resolve_scope(db, registry, owner, account)
    if scope.revision != revision:
        raise PreviewError("configuration_changed")
    if not db.execute("SELECT 1 FROM sqlite_schema WHERE name='account_training_models'").fetchone():
        raise PreviewError("model_missing")
    columns = "compatibility, report, published_at" + (", model" if include_artifact else "")
    saved = db.execute(
        f"SELECT {columns} FROM account_training_models WHERE owner=? AND account=? AND binding=?",
        (owner, account, scope.binding),
    ).fetchone()
    if not saved:
        raise PreviewError("model_missing")
    expected = _compatibility(scope, owner, account)
    if (expected["profile"] not in PROFILES or len(scope.destinations) < 2
            or any(type(value) is not int or not 1 <= value < 2 ** 32 for value in scope.generations.values())
            or not _matches(saved[0], expected)):
        raise PreviewError("model_incompatible")
    try:
        report = json.loads(saved[1])
        publication = report["publication"]
        if (type(publication) is not str or not publication or report["compatibility"] != expected
                or report["status"] != "published" or report["published_at"] != saved[2]):
            raise ValueError
        if include_artifact and hashlib.sha256(saved[3]).hexdigest() != report["artifact_digest"]:
            raise ValueError
    except (ValueError, KeyError, TypeError):
        raise PreviewError("model_corrupt") from None
    return scope, publication, saved[3] if include_artifact else None


def load_model(registry, owner, account, revision):
    """Load only the private registry artifact after checking metadata and integrity."""
    with registry._connect(read_only=True) as db:
        db.execute("BEGIN")
        scope, publication, artifact = _publication(db, registry, owner, account, revision, include_artifact=True)
    try:
        classifier = joblib.load(io.BytesIO(artifact))
    except Exception:
        raise PreviewError("model_corrupt") from None
    if type(classifier) is not RandomForestClassifier:
        raise PreviewError("model_incompatible")
    try:
        check_is_fitted(classifier, ("classes_", "estimators_", "n_features_in_"))
        if (classifier.n_outputs_ != 1 or not classifier.estimators_
                or classifier.n_features_in_ != PROFILES[scope.selection.profile].dimension
                or not has_destination_classes(classifier, scope.destinations)):
            raise ValueError
    except Exception:
        raise PreviewError("model_incompatible") from None
    return AutomaticModel(scope, publication, classifier)


def verify_publication(db, registry, owner, account, revision, publication):
    """Reject predictions if their publication or compatibility changed during the pass."""
    scope, current, _ = _publication(db, registry, owner, account, revision)
    if current != publication:
        raise PreviewError("model_changed")
    return scope
