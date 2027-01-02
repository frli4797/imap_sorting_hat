"""Owner-visible aggregates from the current offline model publication."""

from .account_model_compatibility import compatible_report
from .training_corpus import resolve_scope


def _counts(row, fields):
    """Project only nonnegative integer counts, even for legacy reports."""
    return {key: row[key] for key in fields.split() if type(row.get(key)) is int and row[key] >= 0}


def _decisions(row, support):
    """Separate precision by predicted folder from coverage by actual folder."""
    counts = _counts(row, "accepted correct covered")
    accepted, correct = counts["accepted"], counts["correct"]
    return dict(counts, errors=accepted - correct, precision=correct / accepted if accepted else None,
                coverage=counts.get("covered", accepted) / support if support else None,
                correct_share=correct / support if support else None)


def _summary(report, scope):
    """Exclude private metadata and assessments no longer authorized by discovery."""
    result = _counts(report, "fit held_out")
    method = report.get("evaluation_method")
    if method in ("exact-input-groups-v1", "base-input-groups-v2"):
        result["evaluation_method"] = method
    result["eligible_by_source"] = _counts(report.get("eligible_by_source", {}),
                                           "observed manual_correction manual_filing indexed retained")
    confidence = report.get("confidence")
    if confidence:
        probability, gap = confidence.get("probability"), confidence.get("gap")
        if not all(type(value) in (float, int) and 0 <= value <= 1 for value in (probability, gap)):
            confidence = None
    if confidence:
        result["confidence"] = dict(_decisions(confidence, result["held_out"]), probability=probability, gap=gap)
    folders = {}
    correct = 0
    for name in scope.destinations:
        row = report.get("destination_assessment", {}).get(name, {})
        if name in report["compatibility"]["destinations"]:
            scores = _counts(report["folders"][name], "fit held_out predicted correct")
            hits, predicted, support = scores["correct"], scores["predicted"], scores["held_out"]
            correct += hits
            scores.update(precision=hits / predicted if predicted else None, recall=hits / support if support else None)
            if confidence:
                scores["confidence"] = _decisions(confidence["folders"][name], support)
        elif (row.get("uidvalidity") == scope.generations[name] and row.get("reason") in (
                "unverified_identity", "missing_vectors", "insufficient_messages",
                "insufficient_groups", "temporary_absence", "split_conflict")):
            scores = {"reason": row["reason"]}
        else:
            continue
        scores.update(_counts(row, "eligible groups missing_vectors base_fit indexed_supplements retained_supplements"))
        folders[name] = scores
    return dict(result, folders=folders, accuracy=correct / result["held_out"] if result["held_out"] else None)


def model_report(registry, owner, account):
    """Read settings, discovery and the matching publication in one read-only snapshot."""
    with registry._connect(read_only=True) as db:
        db.execute("BEGIN")
        scope, _, _ = resolve_scope(db, registry, owner, account)
        if scope.awaiting_discovery:
            return dict(revision=scope.revision, status="awaiting_folder_discovery")
        report = compatible_report(db, scope, owner, account, metadata_only=True)
    if not report:
        return dict(revision=scope.revision, status="no_compatible_model")
    try:
        return dict(_summary(report, scope), revision=scope.revision, status="published",
                    published_at=report["published_at"])
    except (AttributeError, TypeError, KeyError, ValueError, OverflowError):
        return dict(revision=scope.revision, status="report_unavailable")
