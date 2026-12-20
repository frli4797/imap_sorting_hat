"""Fit, evaluate and atomically publish an offline account model."""

from collections import Counter
import hashlib
import io
import json
from platform import python_version_tuple
import sqlite3
from time import time
from uuid import uuid4

import joblib
import numpy as np
import sklearn

from .account_configuration import AccountConfigurationService, ConfigurationError
from .model_training import balanced_forest
from .training_corpus import collect, resolve_scope

DEFAULT_INTERVAL = 24 * 60 * 60

_SCHEMA = """CREATE TABLE IF NOT EXISTS account_training_models (
    owner TEXT NOT NULL REFERENCES owners(id), account TEXT NOT NULL REFERENCES accounts(id),
    binding TEXT NOT NULL, published_at REAL NOT NULL, compatibility TEXT NOT NULL,
    report TEXT NOT NULL, model BLOB NOT NULL, PRIMARY KEY (owner, account, binding)
)"""


def _partition(labels, counts):
    """Hold out about 25 percent and keep each class in both partitions."""
    rng = np.random.default_rng(0)
    target = max(len(counts), (len(labels) + 3) // 4)
    quotas = {label: max(1, count // 4) for label, count in counts.items()}
    for label in sorted(counts, key=lambda label: (-(counts[label] % 4), label)):
        if sum(quotas.values()) >= target:
            break
        if quotas[label] < counts[label] - 1:
            quotas[label] += 1
    fit, held_out = [], []
    for label, quota in sorted(quotas.items()):
        indexes = rng.permutation(np.flatnonzero(labels == label))
        held_out.extend(indexes[:quota])
        fit.extend(indexes[quota:])
    return fit, held_out


def _evaluate(vectors, labels, counts):
    """Fit the real forest and report held-out precision and recall by folder."""
    X = np.asarray(vectors, dtype=np.float32)
    y = np.asarray(labels)
    fit, held_out = _partition(y, counts)
    classifier = balanced_forest()
    classifier.fit(X[fit], y[fit])
    expected = y[held_out]
    predicted = classifier.predict(X[held_out])
    folders = {}
    for folder, count in sorted(counts.items()):
        actual = expected == folder
        selected = predicted == folder
        correct = int(np.count_nonzero(actual & selected))
        support = int(np.count_nonzero(actual))
        predictions = int(np.count_nonzero(selected))
        folders[folder] = dict(eligible=count, fit=count - support, held_out=support,
                               correct=correct, predicted=predictions, recall=correct / support,
                               precision=correct / predictions if predictions else 0.0)
    model = io.BytesIO()
    joblib.dump(classifier, model, compress=3)
    return model.getvalue(), dict(fit=len(fit), held_out=len(held_out), accuracy=float(np.mean(expected == predicted)),
                                  folders=folders)


def _compatibility(scope, owner, account):
    """Record the exact configuration, profile and library activation for the model."""
    return dict(version=2, owner=owner, account=account, binding=scope.binding,
                revision=scope.revision, destinations=list(scope.destinations),
                generations=scope.generations, index_scope=scope.index,
                archive=list(scope.archive) if scope.archive else None,
                profile=scope.selection.profile if scope.selection else None,
                generation=scope.selection.generation if scope.selection else None,
                embedding_scope=scope.selection.id if scope.selection else None,
                sklearn=sklearn.__version__, numpy=np.__version__, joblib=joblib.__version__,
                python=list(python_version_tuple()[:2]))


def _matches(raw, expected):
    """Treat malformed registry metadata as incompatible."""
    try:
        return json.loads(raw) == expected
    except (ValueError, TypeError):
        return False


class AccountTraining:
    """Run one account's schedule without holding a mailbox or database writer lock."""

    def __init__(self, registry, owner, account, *, clock=time):
        """Keep the operator scope and wall clock used for restart-safe scheduling."""
        self.registry = registry
        self.owner = owner
        self.account = account
        self.clock = clock
        self.config = AccountConfigurationService(registry)

    def _scope(self, db):
        """Resolve configuration, mailbox and profile inside one database snapshot."""
        return resolve_scope(db, self.registry, self.owner, self.account)

    def _saved(self, db, binding):
        """Read metadata for the current mailbox without deserializing a model."""
        if not db.execute("SELECT 1 FROM sqlite_schema WHERE name='account_training_models'").fetchone():
            return None
        return db.execute(
            """SELECT published_at, compatibility, report FROM account_training_models
               WHERE owner=? AND account=? AND binding=?""", (self.owner, self.account, binding),
        ).fetchone()

    def report(self):
        """Return the last published report only while its scope is compatible."""
        with self.registry._connect(read_only=True) as db:
            db.execute("BEGIN")
            scope, _, _ = self._scope(db)
            saved = self._saved(db, scope.binding)
            if saved and _matches(saved[1], _compatibility(scope, self.owner, self.account)):
                return json.loads(saved[2])
            return {"status": "no_compatible_model"}

    def run(self, *, force=False, interval=DEFAULT_INTERVAL):
        """Train on demand or when due, and keep the prior model on failure."""
        if type(interval) is not int or interval <= 0:
            raise ValueError("The training interval must be a positive number of seconds.")
        self.config.authorize(self.owner, self.account)
        try:
            with self.config.operation_lock("training", self.account):
                return self._run(force, interval)
        except ConfigurationError as exc:
            if exc.code != "configuration_busy":
                raise
            return {"status": "training_busy"}

    def _read(self, db):
        """Capture a corpus and its change token without holding the snapshot during fitting."""
        db.execute("BEGIN")
        version, = db.execute("PRAGMA data_version").fetchone()
        scope, index, settings = self._scope(db)
        return version, scope, index, settings

    def _run(self, force, interval):
        """Fit outside a write transaction and reject changed training inputs."""
        with self.registry._connect() as db:
            version, scope, index, settings = self._read(db)
            compatibility = _compatibility(scope, self.owner, self.account)
            saved = self._saved(db, scope.binding)
            if not force and saved and _matches(saved[1], compatibility):
                if self.clock() < saved[0] + interval:
                    return {"status": "not_due", "next_at": saved[0] + interval}

            vectors, labels, report, digest = collect(db, self.owner, self.account, scope, index, settings)
            db.rollback()
            counts = Counter(labels)
            report.update(fit=0, held_out=0, destinations=list(scope.destinations))
            if not scope.selection or not scope.selection.profile:
                return dict(report, status="inactive_profile")
            if any(type(value) is not int or not 1 <= value < 2 ** 32 for value in scope.generations.values()):
                return dict(report, status="destinations_unverified")
            if len(counts) < 2 or any(counts[label] < 2 for label in scope.destinations):
                return dict(report, status="insufficient_examples", eligible_by_folder=dict(counts))
            try:
                artifact, evaluation = _evaluate(vectors, labels, counts)
            except Exception:
                # Model exceptions may include input data. Return only aggregate counts.
                return dict(report, status="fit_failed")
            del vectors, labels

            # Continuous indexing and sorting can write during fitting. Recheck the
            # effective corpus only if this connection observed another commit.
            if db.execute("PRAGMA data_version").fetchone()[0] != version:
                version, current, index, settings = self._read(db)
                if current != scope:
                    return dict(report, status="stale_inputs")
                _, _, fresh_report, fresh_digest = collect(db, self.owner, self.account, current, index, settings)
                db.rollback()
                if fresh_digest != digest or any(report[key] != value for key, value in fresh_report.items()):
                    return dict(report, status="stale_inputs")

            report.update(evaluation, compatibility=compatibility, corpus_digest=digest,
                          publication=str(uuid4()), artifact_digest=hashlib.sha256(artifact).hexdigest())
            try:
                # Coordinate the publication with native move dispatch, leaving the fit independent.
                with self.config.write_lock(self.owner, self.account):
                    db.execute("BEGIN IMMEDIATE")
                    if db.execute("PRAGMA data_version").fetchone()[0] != version or self._scope(db)[0] != scope:
                        return dict(report, status="stale_inputs")
                    report.update(status="published", published_at=self.clock())
                    self._publish(db, scope.binding, artifact, report)
                    db.commit()
            except (sqlite3.Error, ConfigurationError):
                db.rollback()
                report.pop("published_at", None)
                return dict(report, status="publication_failed")
            return report

    def _publish(self, db, binding, artifact, report):
        """Commit the model, compatibility, evaluation and schedule in one row."""
        db.execute(_SCHEMA)
        db.execute(
            """INSERT INTO account_training_models VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(owner, account, binding) DO UPDATE SET published_at=excluded.published_at,
               compatibility=excluded.compatibility, report=excluded.report, model=excluded.model""",
            (self.owner, self.account, binding, report["published_at"], json.dumps(report["compatibility"]),
             json.dumps(report), artifact),
        )
