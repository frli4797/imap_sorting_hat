"""Owner-visible aggregates from the current offline model publication."""

from .account_model_compatibility import compatible_report
from .training_corpus import resolve_scope


def _counts(row, fields):
    """Project only nonnegative integer counts, even for legacy reports."""
    return {key: row[key] for key in fields.split() if type(row.get(key)) is int and row[key] >= 0}


def _decisions(accepted, correct, covered, support):
    """Separate precision by predicted folder from coverage by actual folder."""
    if not (correct <= accepted and correct <= covered <= support):
        raise ValueError("Inconsistent decision counts")
    return dict(accepted=accepted, correct=correct, errors=accepted - correct,
                precision=correct / accepted if accepted else None,
                coverage=covered / support if support else None,
                correct_share=correct / support if support else None)


def _add_confidence(result, confidence, included):
    """Attach the optional evaluation only when all folders reconcile with its totals."""
    probability, gap = confidence["probability"], confidence["gap"]
    if not all(type(value) in (float, int) and 0 <= value <= 1 for value in (probability, gap)):
        return
    totals = _counts(confidence, "accepted correct")
    accepted, correct = totals["accepted"], totals["correct"]
    decisions = {}
    for name in included:
        counts = _counts(confidence["folders"][name], "accepted correct covered")
        support = result["folders"][name]["held_out"]
        decisions[name] = dict(_decisions(**counts, support=support), covered=counts["covered"])
    if any(sum(row[key] for row in decisions.values()) != total
           for key, total in (("accepted", accepted), ("covered", accepted), ("correct", correct))):
        return
    result["confidence"] = dict(_decisions(accepted, correct, accepted, result["held_out"]),
                                probability=probability, gap=gap)
    for name, row in decisions.items():
        result["folders"][name]["confidence"] = row


def _summary(report, scope):
    """Exclude private metadata and assessments no longer authorized by discovery."""
    result = _counts(report, "fit held_out")
    method = report.get("evaluation_method")
    if method in ("exact-input-groups-v1", "base-input-groups-v2"):
        result["evaluation_method"] = method
    result["eligible_by_source"] = _counts(report.get("eligible_by_source", {}),
                                           "observed manual_correction manual_filing indexed retained")
    included = report["compatibility"]["destinations"]
    folders = {}
    correct = 0
    for name in scope.destinations:
        row = report.get("destination_assessment", {}).get(name, {})
        if name in included:
            scores = _counts(report["folders"][name], "fit held_out predicted correct")
            hits, predicted, support = scores["correct"], scores["predicted"], scores["held_out"]
            if hits > min(predicted, support):
                raise ValueError("Inconsistent top choice counts")
            correct += hits
            scores.update(precision=hits / predicted if predicted else None, recall=hits / support if support else None)
        elif (row.get("uidvalidity") == scope.generations[name] and row.get("reason") in (
                "unverified_identity", "missing_vectors", "insufficient_messages",
                "insufficient_groups", "temporary_absence", "split_conflict")):
            scores = {"reason": row["reason"]}
        else:
            continue
        scores.update(_counts(row, "eligible groups missing_vectors base_fit indexed_supplements retained_supplements"))
        folders[name] = scores
    for key in ("fit", "held_out", "predicted"):
        total = result["fit" if key == "fit" else "held_out"]
        if sum(folders[name][key] for name in included) != total:
            raise ValueError("Inconsistent evaluation totals")
    result.update(folders=folders, accuracy=correct / result["held_out"] if result["held_out"] else None)
    if report.get("confidence"):
        try:
            _add_confidence(result, report["confidence"], included)
        except (AttributeError, TypeError, KeyError, ValueError, OverflowError):
            pass  # Damaged optional counts do not invalidate the top-choice evaluation.
    return result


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
