"""Verify the shared index input boundary with synthetic IMAP responses."""

from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from imapclient.exceptions import ProtocolError
from imapclient.response_parser import parse_fetch_response

from ish.account_indexing import MESSAGE_BYTES, _read_window
from ish.preview_runner import PreviewError
from ish.imap import BODY_KEY, HEADER_KEY

PEEK_FIELDS = [b"BODY.PEEK[HEADER.FIELDS (SUBJECT FROM TO CC BCC)]", b"BODY.PEEK[]"]
HEADER = b"Subject: Synthetic\r\n\r\n"


def _read(imap):
    """Run a single missing UID through the production index fetch."""
    imap.search.return_value = [42]
    return _read_window(imap, 42, 42, set(), monotonic() + 10, ascending=True)


@pytest.mark.parametrize(("reported", "returned"), [
    (11_422, 16_314), (30_693, 34_081), (14_091, 17_410), (14_091, 17_411),
])
def test_complete_wire_literal_with_underestimated_size(reported, returned):
    """Use the declared literal size and the UID from the parsed response."""
    body = HEADER + b"x" * (returned - len(HEADER) - 2) + b"\r\n"
    parts = parse_fetch_response([
        (b"3 (UID 42 " + HEADER_KEY + b" {%d}" % len(HEADER), HEADER),
        (b" BODY[] {%d}" % returned, body),
        b")",
    ])
    imap = Mock()
    imap.fetch.side_effect = [{42: {b"RFC822.SIZE": reported}}, parts]
    assert _read(imap)[3][42].subject == "Synthetic"
    imap.fetch.assert_called_with([42], PEEK_FIELDS)


@pytest.mark.parametrize("reported", [MESSAGE_BYTES + 1, None, -1, True, b"10"])
def test_invalid_or_oversized_metadata_prevents_peek(reported):
    """Skip the body request when advertised metadata fails the preflight."""
    imap = Mock()
    imap.fetch.return_value = {42: {b"RFC822.SIZE": reported}}
    if reported == MESSAGE_BYTES + 1:
        assert _read(imap)[4] == [42]
    else:
        with pytest.raises(PreviewError, match="index_fetch_incomplete"):
            _read(imap)
    imap.fetch.assert_called_once_with([42], ["RFC822.SIZE"])


@pytest.mark.parametrize("problem", [
    "short", "oversized_body", "oversized_header", "partial_body", "partial_header",
    "missing_body", "missing_header", "non_bytes", "wrong_uid", "malformed_literal",
])
def test_incomplete_or_invalid_peek_does_not_produce_input(problem):
    """Reject invalid parts and let the protocol parser abort malformed wire reads."""
    body = HEADER + b"Synthetic text\r\n"
    parts = {HEADER_KEY: HEADER, BODY_KEY: body}
    uid = 42
    reported = len(body)
    if problem == "short":
        parts[BODY_KEY] = body[:-1]
    elif problem == "oversized_body":
        parts[BODY_KEY] = b"x" * (MESSAGE_BYTES + 1)
    elif problem == "oversized_header":
        parts[HEADER_KEY] = b"x" * (MESSAGE_BYTES + 1)
    elif problem == "partial_body":
        parts[BODY_KEY + b"<0>"] = parts.pop(BODY_KEY)
    elif problem == "partial_header":
        parts[HEADER_KEY + b"<0>"] = parts.pop(HEADER_KEY)
    elif problem == "missing_body":
        del parts[BODY_KEY]
    elif problem == "missing_header":
        del parts[HEADER_KEY]
    elif problem == "non_bytes":
        parts[BODY_KEY] = None
    elif problem == "wrong_uid":
        uid = 43

    def fetch(uids, fields):
        if fields == ["RFC822.SIZE"]:
            return {42: {b"RFC822.SIZE": reported}}
        assert fields == PEEK_FIELDS
        if problem == "malformed_literal":
            # The payload exceeds the preflight size but falls short of its wire count.
            return parse_fetch_response([(b"3 (UID 42 BODY[] {50}", body + b"x"), b")"])
        return {uid: parts}

    imap = Mock()
    imap.fetch.side_effect = fetch
    if problem == "malformed_literal":
        with pytest.raises(ProtocolError, match="Expecting literal of size"):
            _read(imap)
    else:
        with pytest.raises(PreviewError, match="index_fetch_incomplete"):
            _read(imap)


def test_index_body_batch_stops_at_byte_budget_without_skipping_uid():
    """Probe only missing metadata and leave the first deferred UID for the next chunk."""
    imap = Mock()
    imap.search.return_value = [1, 2, 3, 4]
    body = HEADER + b"x" * (MESSAGE_BYTES - len(HEADER))

    def fetch(uids, fields):
        if fields == ["RFC822.SIZE"]:
            assert uids == [2, 3, 4]
            return {uid: {b"RFC822.SIZE": len(body)} for uid in uids}
        assert fields == PEEK_FIELDS and uids == [2]
        return {2: {BODY_KEY: body, HEADER_KEY: HEADER}}

    imap.fetch.side_effect = fetch
    first, last, uids, messages, oversized = _read_window(imap, 1, 4, {1}, monotonic() + 10, ascending=True)
    assert (first, last, uids, list(messages), oversized) == (1, 2, [1, 2], [2], [])


@pytest.mark.parametrize("ascending", [False, True])
def test_underreported_batch_trims_only_the_unprocessed_end(ascending):
    """Complete literals that fit separately must still advance a bounded UID window."""
    imap = Mock()
    imap.search.return_value = [1, 2, 3]
    body = HEADER + b"x" * (2_900_000 - len(HEADER))

    def fetch(uids, fields):
        if fields == ["RFC822.SIZE"]:
            return {uid: {b"RFC822.SIZE": 1_350_000} for uid in uids}
        assert fields == PEEK_FIELDS
        return {uid: {BODY_KEY: body, HEADER_KEY: HEADER} for uid in uids}

    imap.fetch.side_effect = fetch
    first, last, uids, messages, oversized = _read_window(imap, 1, 3, set(), monotonic() + 10, ascending=ascending)
    assert (first, last, uids) == ((1, 2, [1, 2]) if ascending else (2, 3, [3, 2]))
    assert list(messages) == uids and not oversized


def test_tagged_fetch_failure_splits_to_a_single_unreadable_uid():
    from imapclient.exceptions import IMAPClientError

    imap = Mock()
    imap.search.return_value = [1, 2, 3]
    attempts = []
    body = HEADER + b"Synthetic text\r\n"

    def fetch(uids, fields):
        if fields == ["RFC822.SIZE"]:
            return {uid: {b"RFC822.SIZE": len(body)} for uid in uids}
        attempts.append(uids)
        if 2 in uids:
            raise IMAPClientError("FETCH not available")
        return {uid: {BODY_KEY: body, HEADER_KEY: HEADER} for uid in uids}

    imap.fetch.side_effect = fetch
    unreadable = set()
    first, last, uids, messages, oversized = _read_window(
        imap, 1, 3, set(), monotonic() + 10, ascending=True, unreadable=unreadable,
    )
    assert (first, last, uids, list(messages), oversized) == (1, 3, [1, 2, 3], [1, 3], [])
    assert unreadable == {2}
    assert [2] in attempts


def test_preview_advisories_filter_ranked_choices_without_changing_shared_decision(monkeypatch):
    """Keep distinct allowed folder scores after rejecting current and unavailable choices."""
    from ish.automatic_prediction import score_sources

    source = ("inbox", 5, 1)
    model = SimpleNamespace(
        classifier=SimpleNamespace(classes_=["INBOX", "Unavailable", "A", "A", "B", "C"]),
        predict=Mock(return_value=[[0.30, 0.25, 0.15, 0.13, 0.10, 0.07]]),
    )
    monkeypatch.setattr("ish.automatic_prediction._vectors", lambda *_: ({source: [1.0]}, {}))
    args = (None, "owner", "account", model, [(*source, object())], {"INBOX", "A", "B", "C"},
            {"classification_probability_threshold": 0.55, "classification_runner_up_gap_threshold": 0.15},
            monotonic() + 10)
    automatic, = score_sources(*args)
    assert automatic["reason"] == "low_confidence" and automatic["confidence"] == 0.30
    assert automatic["destination"] is None and "advisory_suggestions" not in automatic
    model.predict.reset_mock()
    review, = score_sources(*args, advisory_destinations={"INBOX", "A", "B", "C"})
    model.predict.assert_called_once_with([[1.0]])
    assert review.pop("advisory_suggestions") == [
        {"folder": "A", "confidence": 0.15}, {"folder": "B", "confidence": 0.10},
    ]
    assert review == automatic
