"""Verify deterministic grouped evaluation and repeated split deferrals."""

import pytest

from ish.account_training import _partition


@pytest.mark.parametrize("overlap, deferred, expected", [
    ({"A": {0, 1}, "B": {2, 3}, "D": {0, 2}}, {"D"}, {"A", "B", "D"}),
    ({"A": {0, 1}, "B": {1, 2}, "D": {0, 2}}, {"D"}, {"A", "B"}),
    ({"A": {0, 1}, "B": {2, 3}, "C": {0, 2}, "D": {1, 3}}, {"C", "D"}, {"A", "B", "C", "D"}),
])
def test_retry_preserves_established_folders_and_keeps_equal_inputs_together(overlap, deferred, expected):
    labels, inputs = zip(*[(folder, key) for folder, keys in overlap.items() for key in sorted(keys) for _ in range(5)])
    fit, held, included = _partition(labels, inputs, set(overlap), {"A", "B"}, deferred)
    assert included == expected
    assert {labels[row] for row in fit} == {labels[row] for row in held} == expected
    assert {inputs[row] for row in fit}.isdisjoint(inputs[row] for row in held)
    assert len(fit) + len(held) == 10 * len(included)
