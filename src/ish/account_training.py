"""Fit, evaluate and atomically publish an offline account model."""

from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
import io
import json
import os
import sqlite3
from time import time
from uuid import uuid4

import joblib
import numpy as np

from . import training_requests
from .account_configuration import AccountConfigurationService, ConfigurationError
from .account_model_compatibility import compatible_report, manifest_for
from .embedding_compatibility import PROFILES
from .folders import configured_folder_from_entry, mailbox_name_key
from .index_library import preserve_legacy_discovery
from .model_training import balanced_forest
from .registry_embeddings import set_profile
from .settings import resolve_classification_thresholds
from .sorting_decision import confidence_decision, rank_predictions
from .training_corpus import collect, resolve_scope

MIN_MESSAGES = 10
MIN_GROUPS = 2
FIT_TARGET = 200
DEFAULT_INTERVAL = 24 * 60 * 60

_SCHEMA = """CREATE TABLE IF NOT EXISTS account_training_models (
    owner TEXT NOT NULL REFERENCES owners(id), account TEXT NOT NULL REFERENCES accounts(id),
    binding TEXT NOT NULL, published_at REAL NOT NULL, compatibility TEXT NOT NULL,
    report TEXT NOT NULL, model BLOB NOT NULL, PRIMARY KEY (owner, account, binding)
)"""


def _partition(labels, inputs, eligible, established, deferred):
    """Anchor a deterministic grouped split, with one retry for deferred folders."""
    folder_groups, group_rows = defaultdict(set), defaultdict(list)
    for row, (label, group) in enumerate(zip(labels, inputs, strict=True)):
        if label in eligible:
            folder_groups[label].add(group)
            group_rows[group].append(row)

    def anchor(order):
        """Reserve only the groups needed to give each accepted folder both sides."""
        assignments, included = {}, set()
        for folder in order:
            groups = folder_groups[folder]
            needed = {False, True} - {assignments[group] for group in groups if group in assignments}
            available = sorted(groups - assignments.keys(), key=lambda key: (len(group_rows[key]), key))
            if len(available) < len(needed):
                continue
            if True in needed:
                assignments[available.pop(0)] = True
            if False in needed:
                assignments[available[-1]] = False
            included.add(folder)
        return assignments, included

    size = lambda folder: (len(folder_groups[folder]), folder)
    normal = sorted(eligible, key=lambda folder: (folder not in established, folder not in deferred, *size(folder)))
    assignments, included = anchor(normal)
    retryable = (established | deferred) - included
    retry = next((folder for folder in normal if folder in retryable), None)
    if retry is not None:
        alternative, covered = anchor([retry] + [folder for folder in normal if folder != retry])
        previous_coverage = (len(included & established), len(included & deferred))
        alternative_coverage = (len(covered & established), len(covered & deferred))
        if ((included & established) <= covered and len(covered) >= len(included)
                and alternative_coverage > previous_coverage):
            assignments, included = alternative, covered

    groups = {key: [row for row in rows if labels[row] in included] for key, rows in group_rows.items()}
    target = sum(map(len, groups.values())) / 4
    held_count = sum(len(groups[key]) for key, held in assignments.items() if held)
    for key in sorted(groups.keys() - assignments.keys(), key=lambda key: (-len(groups[key]), key)):
        count = len(groups[key])
        hold = abs(held_count + count - target) < abs(held_count - target)
        assignments[key] = hold
        if hold:
            held_count += count
    fit, held = [], []
    for key in sorted(groups):
        (held if assignments[key] else fit).extend(groups[key])
    return fit, held, included


def _assess_destinations(scope, settings, corpus, saved):
    """Report each destination and compare only against a scoped published assessment."""
    labels, inputs, missing = corpus.labels, corpus.inputs, corpus.missing
    counts = Counter(labels)
    groups = defaultdict(set)
    for label, group in zip(labels, inputs, strict=True):
        groups[label].add(group)
    destinations = set(scope.destinations)
    for entry in settings.values["destination_folders"]:
        folder = configured_folder_from_entry(entry)
        if not folder.include_subfolders:
            destinations.add(mailbox_name_key(folder.name))
    prior = saved.get("destination_assessment", {}) if saved else {}
    assessments, eligible, deferred = {}, set(), set()
    for folder in sorted(destinations):
        validity = scope.generations.get(folder)
        count, distinct = counts[folder], len(groups[folder])
        previous = prior.get(folder) if isinstance(prior, dict) else None
        comparable = isinstance(previous, dict) and validity is not None and previous.get("uidvalidity") == validity
        previously_deferred = previous.get("reason") is not None if comparable else None
        reason = None
        if type(validity) is not int or not 1 <= validity < 2 ** 32:
            reason = "unverified_identity"
        elif count < MIN_MESSAGES:
            reason = "missing_vectors" if count + missing[folder] >= MIN_MESSAGES else "insufficient_messages"
        elif distinct < MIN_GROUPS:
            reason = "insufficient_groups"
        else:
            eligible.add(folder)
            if previously_deferred:
                deferred.add(folder)
        absent = corpus.temporary.get(folder, ())
        if (reason in ("insufficient_messages", "missing_vectors", "insufficient_groups")
                and count + len(absent) >= MIN_MESSAGES and len(groups[folder].union(absent)) >= MIN_GROUPS):
            reason = "temporary_absence"
        assessments[folder] = dict(uidvalidity=validity, eligible=count, groups=distinct, temporary_absence=len(absent),
                                   missing_vectors=missing[folder], reason=reason,
                                   previously_deferred=previously_deferred, fit=0, held_out=0)
    established = set(saved["compatibility"]["destinations"]) if saved else set()
    fit, held, included = _partition(labels, inputs, eligible, established, deferred)
    fit_counts, held_counts = Counter(labels[row] for row in fit), Counter(labels[row] for row in held)
    for folder, evidence in assessments.items():
        if folder in eligible - included:
            evidence["reason"] = "split_conflict"
        evidence["repeated_deferral"] = (
            None if evidence["previously_deferred"] is None
            else bool(evidence["reason"] and evidence["previously_deferred"])
        )
        evidence.update(fit=fit_counts[folder], held_out=held_counts[folder])
    return fit, held, included, assessments


def _supplement(corpus, fit, included, assessment):
    """Append distinct fit-only vectors after freezing the base holdout."""
    sources = Counter(corpus.report["eligible_by_source"])
    excluded = Counter(corpus.report["excluded"])
    for folder, candidates in corpus.history.items():
        if folder not in included:
            excluded["history_deferred"] += sum(map(len, candidates.values()))
    for folder in sorted(included):
        row = assessment[folder]
        row["base_fit"] = row["fit"]
        for source in ("indexed", "retained"):
            candidates = corpus.history.get(folder, {}).get(source, ())
            selected = candidates[:max(0, FIT_TARGET - row["fit"])]
            if len(candidates) > len(selected):
                excluded["history_surplus"] += len(candidates) - len(selected)
            row[source + "_supplements"] = len(selected)
            row["fit"] += len(selected)
            if selected:
                sources[source] += len(selected)
                fit.extend(range(len(corpus.labels), len(corpus.labels) + len(selected)))
                corpus.vectors.extend(selected)
                corpus.labels.extend([folder] * len(selected))
        row["unfilled"] = max(0, FIT_TARGET - row["fit"])
    return dict(eligible=len(corpus.labels), eligible_by_source=dict(sources), excluded=dict(excluded))


def _confidence(scores, classes, expected, config):
    """Count threshold decisions by both actual and predicted destination."""
    thresholds, invalid = resolve_classification_thresholds(config, os.environ)
    try:
        probability = float(thresholds["classification_probability_threshold"])
        gap = float(thresholds["classification_runner_up_gap_threshold"])
    except (TypeError, ValueError, OverflowError):
        return None
    if invalid or not (0 <= probability <= 1 and 0 <= gap <= 1):
        return None
    rows = {name: dict(accepted=0, correct=0, covered=0) for name in classes}
    for scores_row, actual in zip(scores, expected, strict=True):
        ranks = rank_predictions(scores_row, classes)
        if confidence_decision(ranks, probability, gap)[0] == "confident":
            chosen = ranks[0][1]
            rows[actual]["covered"] += 1
            rows[chosen]["accepted"] += 1
            rows[chosen]["correct"] += int(chosen == actual)
    return dict(probability=probability, gap=gap, folders=rows,
                accepted=sum(row["accepted"] for row in rows.values()),
                correct=sum(row["correct"] for row in rows.values()))


def _evaluate(vectors, labels, counts, fit, held_out, config):
    """Fit the real forest and report held-out precision and recall by folder."""
    X = np.asarray(vectors, dtype=np.float32)
    y = np.asarray(labels)
    classifier = balanced_forest()
    classifier.fit(X[fit], y[fit])
    expected = y[held_out]
    scores = classifier.predict_proba(X[held_out])
    # Forest.predict uses the first maximum. Sorting breaks ties by folder name.
    predicted = classifier.classes_[scores.argmax(axis=1)]
    folders = {}
    for folder, count in sorted(counts.items()):
        actual = expected == folder
        selected = predicted == folder
        correct = int(np.count_nonzero(actual & selected))
        support = int(np.count_nonzero(actual))
        predictions = int(np.count_nonzero(selected))
        folders[folder] = dict(eligible=count, fit=count - support, held_out=support,
                               correct=correct, predicted=predictions, recall=correct / support,
                               precision=correct / predictions if predictions else None)
    model = io.BytesIO()
    joblib.dump(classifier, model, compress=3)
    return model.getvalue(), dict(fit=len(fit), held_out=len(held_out), accuracy=float(np.mean(expected == predicted)),
                                  folders=folders, confidence=_confidence(scores, classifier.classes_, expected, config))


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

    def _compatible_report(self, db, scope):
        """Read a compatible publication and validate its evaluation metadata."""
        return compatible_report(db, scope, self.owner, self.account)

    def report(self):
        """Return the last published report only while its scope is compatible."""
        with self.registry._connect(read_only=True) as db:
            db.execute("BEGIN")
            scope, _, _ = self._scope(db)
            report = self._compatible_report(db, scope)
            if report and scope.awaiting_discovery:
                return {"status": "awaiting_folder_discovery"}
            return report or {"status": "no_compatible_model"}

    def run(self, *, force=False, interval=DEFAULT_INTERVAL, candidate_profile=None):
        """Train on demand or when due, and keep the prior model on failure."""
        if type(interval) is not int or interval <= 0:
            raise ValueError("The training interval must be a positive number of seconds.")
        if candidate_profile is not None and candidate_profile not in PROFILES:
            raise ValueError("Select an existing embedding profile.")
        self.config.authorize(self.owner, self.account)
        try:
            with self.config.operation_lock("training", self.account), self.registry._connect() as db:
                request = None
                if not force and candidate_profile is None:
                    request = training_requests.claim(db, self.registry, self.owner, self.account)
                try:
                    result = self._run(db, force or bool(request), interval, candidate_profile, request)
                except sqlite3.Error:
                    if not request:
                        raise
                    result = {"status": "training_storage_error"}
                if request and result["status"] != "published":
                    db.rollback()
                    training_requests.finish(db, self.owner, self.account, request, result)
                return result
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

    def _run(self, db, force, interval, candidate_profile, request):
        """Fit outside a write transaction and reject changed training inputs."""
        version, scope, index, settings = self._read(db)
        if request and ((scope.binding, settings.training_revision) != request[1]
                        or training_requests.readiness(db, index, settings.training_revision) != "pending"):
            return {"status": "stale_inputs"}
        starting = scope
        selection = scope.selection
        if selection and selection.held:
            return {"status": "embedding_upgrade_held"}
        if scope.awaiting_discovery:
            return {"status": "awaiting_folder_discovery" if self._compatible_report(db, scope)
                    else "no_compatible_model"}
        changing = candidate_profile is not None and selection and selection.profile not in (None, candidate_profile)
        if changing:
            scope = replace(scope, selection=selection._replace(profile=candidate_profile,
                                                              generation=selection.generation + 1))
        saved = None if changing else self._compatible_report(db, scope)
        if saved and not force:
            due = saved["published_at"] + interval
            if self.clock() < due:
                return {"status": "not_due", "next_at": due}

        corpus = collect(
            db, self.owner, self.account, scope, index, settings,
        )
        db.rollback()
        fit, held, included, assessment = _assess_destinations(scope, settings, corpus, saved)
        report = dict(corpus.report, fit=0, held_out=0, destinations=sorted(included),
                      destination_assessment=assessment, evaluation_method="base-input-groups-v2",
                      prior_assessment="available" if any(
                          value["previously_deferred"] is not None for value in assessment.values()
                      ) else "unknown")
        if not scope.selection or not scope.selection.profile:
            return dict(report, status="inactive_profile")
        if saved:
            lost = set(saved["compatibility"]["destinations"]) - included
            reasons = {assessment[folder]["reason"] for folder in lost}
            if "split_conflict" in reasons:
                return dict(report, status="established_split_conflict")
            if reasons == {"temporary_absence"}:
                return dict(report, status="established_temporary_absence")
        if len(included) < 2:
            return dict(report, status="insufficient_examples",
                        eligible_by_folder={folder: value["eligible"] for folder, value in assessment.items()})
        try:
            report.update(_supplement(corpus, fit, included, assessment))
            counts = {folder: assessment[folder]["fit"] + assessment[folder]["held_out"] for folder in included}
            artifact, evaluation = _evaluate(corpus.vectors, corpus.labels, counts, fit, held,
                                             settings.base_settings | settings.values)
        except Exception:
            # Model exceptions may include input data. Return only aggregate counts.
            return dict(report, status="fit_failed")
        # Recheck the complete candidate pool, including unused surplus, without a second split.
        digest, corpus_report = corpus.digest, corpus.report
        del corpus

        # Continuous indexing and sorting can write during fitting. Recheck the
        # effective corpus only if this connection observed another commit.
        if db.execute("PRAGMA data_version").fetchone()[0] != version:
            version, current, index, settings = self._read(db)
            if current != starting:
                return dict(report, status="stale_inputs")
            fresh = collect(db, self.owner, self.account, scope, index, settings)
            db.rollback()
            if fresh.digest != digest or fresh.report != corpus_report:
                return dict(report, status="stale_inputs")

        published = replace(scope, destinations=tuple(sorted(included)),
                            generations={folder: scope.generations[folder] for folder in sorted(included)})
        report.update(evaluation, compatibility=manifest_for(published, self.owner, self.account), corpus_digest=digest,
                      publication=str(uuid4()), artifact_digest=hashlib.sha256(artifact).hexdigest())
        try:
            # Coordinate the publication with native move dispatch, leaving the fit independent.
            with self.config.write_lock(self.owner, self.account):
                db.execute("BEGIN IMMEDIATE")
                if db.execute("PRAGMA data_version").fetchone()[0] != version or self._scope(db)[0] != starting:
                    return dict(report, status="stale_inputs")
                # Arrivals can advance during fitting without changing a single training example.
                if request and training_requests.readiness(db, index, settings.training_revision) != "pending":
                    return dict(report, status="stale_inputs")
                report.update(status="published", published_at=self.clock())
                preserve_legacy_discovery(db, self.registry, self.owner, self.account, settings, scope=index)
                if changing:
                    set_profile(db, selection, candidate_profile)
                self._publish(db, scope.binding, artifact, report)
                if request:
                    training_requests.finish(db, self.owner, self.account, request, report)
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
