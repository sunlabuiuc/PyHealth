"""Synthetic window tests for BTY-118. Zhaojie Chai (@ZhaojieC)."""

import pytest

from pyhealth.benchmarks.dka_screening import DKAWindowScores as Row
from pyhealth.benchmarks.dka_screening import evaluate_dka_screening

VAL = [
    Row("a", "s", 0, 4, 1, 0.9, 0.8),
    Row("b", "s", 5, 4, 1, 0.7, 0.6),
    Row("b", "s", 0, 4, 0, 0.7, 0.2),
    Row("c", "s", 0, 4, 0, 0.1, 0.95),
]
TEST = [
    Row("d", "s", 0, 4, 1, 0.7, 0.6),
    Row("e", "s", 0, 4, 1, 0.1, 0.9),
    Row("f", "s", 0, 4, 1, 0.8, 0.3),
    Row("g", "s", 0, 4, 0, 0.9, 0.8),
]


def run(val=VAL, test=TEST, screen=1.0, recall=0.5):
    return evaluate_dka_screening(
        val, test, min_screen_sensitivity=screen, min_staged_recall=recall
    )


def test_paired_counts_and_inclusive_ties():
    result = run()
    assert result["validation_referrals"] == result["test_referrals"] == 3
    assert result["screen_cutoff"] == 0.7
    assert result["confirm_cutoff"] == 0.6
    assert result["screen_only"]["tp"] == result["confirm_only"]["tp"] == 2
    assert result["staged"] == {
        "tp": 1,
        "fp": 1,
        "fn": 2,
        "tn": 0,
        "recall": 1 / 3,
        "precision": 0.5,
    }
    assert run(VAL[::-1], TEST[::-1]) == result


def test_confirmation_cannot_split_a_tie():
    val = VAL.copy()
    val[2] = val[2]._replace(confirm=0.6)
    assert run(val)["confirm_cutoff"] == 0.8
    assert run(val, recall=1)["confirm_cutoff"] == 0.6


def test_test_labels_never_select_cutoffs():
    flipped = run(test=[r._replace(label=1 - r.label) for r in TEST])
    for k in ("screen_cutoff", "confirm_cutoff", "test_referrals"):
        assert flipped[k] == run()[k]


def test_undefined_rates_and_missing_validation_positives():
    neg = TEST[-1]._replace(screen=0, confirm=0)
    result = run(test=[neg])
    assert result["staged"]["precision"] is None
    assert result["staged"]["recall"] is None
    with pytest.raises(ValueError, match="positive window"):
        run(VAL[2:])


def test_recall_includes_missed_screen_positives():
    with pytest.raises(ValueError, match="too many"):
        run(screen=0.5, recall=1)


def test_patient_overlap_across_encounters():
    with pytest.raises(ValueError, match="overlap"):
        run(test=[TEST[0]._replace(patient="a", encounter="other")])


@pytest.mark.parametrize(
    "bad",
    [
        [],
        TEST + TEST[:1],
        [TEST[0]._replace(horizon=5)],
        [TEST[0]._replace(index=True)],
        [TEST[0]._replace(horizon=0)],
        [TEST[0]._replace(label=-1)],
        [TEST[0]._replace(label=None)],
        [TEST[0]._replace(confirm=float("nan"))],
        [TEST[0]._replace(screen=1.1)],
        [TEST[0]._replace(patient=" ")],
        [TEST[0]._replace(confirm=None)],
    ],
)
def test_invalid_windows(bad):
    with pytest.raises(ValueError):
        run(test=bad)


@pytest.mark.parametrize("goal", [0, -1, 1.01, True, float("nan")])
def test_invalid_goals(goal):
    with pytest.raises(ValueError):
        run(recall=goal)
