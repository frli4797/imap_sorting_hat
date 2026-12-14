"""Ranking and decision rules shared by the sorter and read-only previews."""

from .folders import mailbox_name_key


def rank_predictions(probabilities, classes):
    """Rank predicted classes by probability with the sorter's tie ordering."""
    return sorted(zip(probabilities, classes), reverse=True)


def confidence_decision(ranks, probability_threshold, gap_threshold):
    """Return a confidence reason with the top probability, runner-up, and gap."""
    top = float(ranks[0][0])
    runner_up = float(ranks[1][0]) if len(ranks) > 1 else 0.0
    gap = top - runner_up
    if top <= probability_threshold:
        return "low_confidence", top, runner_up, gap
    if gap < gap_threshold:
        return "ambiguous", top, runner_up, gap
    return "confident", top, runner_up, gap


def destination_rejection(source, destination, allowed):
    """Reject destinations absent from discovery and moves within one mailbox."""
    if destination not in allowed:
        return "disallowed_destination"
    if mailbox_name_key(source) == mailbox_name_key(destination):
        return "same_folder"
    return None
