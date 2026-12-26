"""Paired, window-level evaluation for staged DKA screening (RQ7).

Zhaojie Chai (@ZhaojieC). Research evaluation on supplied model scores.
This module neither determines DKA onset nor recommends clinical thresholds.
"""

from collections.abc import Iterable
from fractions import Fraction
from itertools import chain, groupby
from math import ceil, isfinite
from numbers import Integral, Real
from typing import NamedTuple


class DKAWindowScores(NamedTuple):
    """Both scores for the same eligible, fully labelled prediction window.

    Use consistent integer time units for the index and positive horizon.
    Each model must score every window, including those the screen skips.
    Keep all identifiers local.

    Examples:
        >>> DKAWindowScores("p", "stay", 4, 2, 1, 0.8, 0.6).label
        1
    """

    patient: str
    encounter: str
    index: int
    horizon: int
    label: int
    screen: float
    confirm: float


def _probability(value):
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and 0 <= value <= 1
        and isfinite(value)
    )


def _patients(rows):
    if not rows:
        raise ValueError("Each partition needs at least one labelled window")
    seen = set()
    for row in rows:
        if not isinstance(row, DKAWindowScores):
            raise TypeError("Expected DKAWindowScores")
        if not all(isinstance(x, str) and x.strip() == x and x for x in row[:2]):
            raise ValueError("Provide nonempty patient and encounter identifiers")
        if not all(
            isinstance(x, Integral) and not isinstance(x, bool) for x in row[2:5]
        ):
            raise ValueError("Index, horizon and label must be integers")
        if row.horizon <= 0 or row.label not in (0, 1):
            raise ValueError("Expected a positive horizon and a binary label")
        if not (_probability(row.screen) and _probability(row.confirm)):
            raise ValueError("Both scores must be finite probabilities")
        if row[:4] in seen:
            raise ValueError("Duplicate prediction window")
        seen.add(row[:4])
    return {row.patient for row in rows}


_WindowKey = tuple[str, str, int, int]
_ScoreBatches = Iterable[Iterable[tuple[_WindowKey, float]]]


def join_dka_scores(
    eligible: Iterable[tuple[_WindowKey, int]],
    screen_batches: _ScoreBatches,
    confirm_batches: _ScoreBatches,
) -> list[DKAWindowScores]:
    """Pair two complete offline score streams for one partition.

    Freeze eligible (key, label) pairs independently of model outputs.
    Keys are (patient, encounter, index, horizon). Each batch yields
    (key, probability) pairs, including windows with missing modalities.
    Supply raw pairs before any dictionary conversion can hide duplicates.
    Correct keys alone cannot authenticate the attached probabilities.

    Examples:
        >>> a, b = ("p", "stay", 1, 6), ("p", "stay", 2, 6)
        >>> labels = [(a, 1), (b, 0)]
        >>> screen = [[(b, 0.2), (a, 0.9)]]
        >>> confirm = [[(a, 0.8)], [(b, 0.1)]]
        >>> rows = join_dka_scores(labels, screen, confirm)
        >>> [(r.index, r.label, r.screen, r.confirm) for r in rows]
        [(1, 1, 0.9, 0.8), (2, 0, 0.2, 0.1)]
    """

    def collect(pairs, source):
        values = {}
        for key, value in pairs:
            if (
                not isinstance(key, tuple)
                or len(key) != 4
                or not all(isinstance(x, str) for x in key[:2])
                or not all(
                    isinstance(x, Integral) and not isinstance(x, bool) for x in key[2:]
                )
            ):
                raise ValueError(f"Invalid {source} window key")
            if key in values:
                raise ValueError(f"Duplicate {source} window")
            values[key] = value
        return values

    labels = collect(eligible, "eligible")

    def scores(batches, source):
        values = collect(chain.from_iterable(batches), source)
        if values.keys() != labels.keys():
            raise ValueError(f"{source} windows differ from eligible windows")
        return values

    screen = scores(screen_batches, "screen")
    confirm = scores(confirm_batches, "confirm")
    rows = [
        DKAWindowScores(*key, labels[key], screen[key], confirm[key])
        for key in sorted(labels)
    ]
    _patients(rows)
    return rows


def _fit(validation, sensitivity, recall):
    positive = [r.screen for r in validation if r.label]
    if not positive:
        raise ValueError("Validation needs at least one positive window")
    n = len(positive)
    # The highest inclusive cutoff satisfying sensitivity minimizes referrals.
    threshold = sorted(positive, reverse=True)[ceil(n * sensitivity) - 1]
    routed = [r for r in validation if r.screen >= threshold]
    return threshold, _confirm_cutoff(routed, n, recall), len(routed)


def _confirm_cutoff(rows, n, recall):
    # n counts all validation positives, even for the referral-only fit.
    ranked = sorted(rows, key=lambda r: r.confirm, reverse=True)
    best = None
    tp = calls = 0
    for score, block in groupby(ranked, key=lambda r: r.confirm):
        # Keep tied scores together. Recall includes missed first-stage positives.
        for row in block:
            tp += int(row.label)
            calls += 1
        if tp >= ceil(n * recall):
            candidate = (Fraction(tp, calls), tp, score)
            if best is None or candidate > best:
                best = candidate
    if best is None:
        raise ValueError("Screen misses too many positives for the recall target")
    return best[2]


def _counts(rows, predict):
    tp = fp = tn = fn = 0
    for row in rows:
        if predict(row):
            if row.label:
                tp += 1
            else:
                fp += 1
        elif row.label:
            fn += 1
        else:
            tn += 1
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
    }


def evaluate_dka_screening(
    validation: list[DKAWindowScores],
    test: list[DKAWindowScores],
    *,
    min_screen_sensitivity: float,
    min_staged_recall: float,
    independent_confirm: bool = False,
) -> dict:
    """Fit on validation and compare screening policies on disjoint patients.

    Supply paired scores for one horizon from models fitted on separate training
    patients. Upstream must enforce feature availability at the prediction index
    and exclude prior events and unknown outcomes. Each window has equal weight.

    First minimize referrals at the specified validation sensitivity. Freeze this
    gate, then maximize validation precision subject to end-to-end recall. Break
    ties by more true positives, then higher cutoff. An infeasible second step
    raises ValueError. Targets apply only to validation, with no budget guarantee.

    The original arms reuse cutoffs to isolate the effect of gating.
    The confirm-only cutoff is therefore conditional, not independently optimized.
    Returns cutoffs, referral counts and test confusion counts with undefined
    ratios set to None. No individual identifiers are returned.

    Set independent_confirm=True to add independent_confirm_only and its
    independent_confirm_cutoff. This fourth arm uses all validation windows
    with the same recall floor and tie rules. Both confirm-only arms cost
    confirm_only_calls (one call per test window each). The cascade uses
    test_referrals calls to the confirmer. A failed cascade fit still raises.

    Examples:
        >>> val = [DKAWindowScores("a", "s", 1, 2, 1, 0.7, 0.8)]
        >>> test = [DKAWindowScores("b", "s", 1, 2, 1, 0.6, 0.9)]
        >>> result = evaluate_dka_screening(
        ...     val, test, min_screen_sensitivity=1.0, min_staged_recall=1.0
        ... )
        >>> result["confirm_only"]["tp"], result["staged"]["fn"]
        (1, 1)
        >>> extra = evaluate_dka_screening(
        ...     val, test, min_screen_sensitivity=1.0, min_staged_recall=1.0,
        ...     independent_confirm=True,
        ... )
        >>> extra["independent_confirm_cutoff"], extra["confirm_only_calls"]
        (0.8, 1)
    """
    goals = (min_screen_sensitivity, min_staged_recall)
    if not all(_probability(x) and x > 0 for x in goals):
        raise ValueError("Targets must be in (0, 1]")
    validation, test = list(validation), list(test)
    if _patients(validation) & _patients(test):
        raise ValueError("Validation and test patients overlap")
    if any(r.horizon != validation[0].horizon for r in validation + test):
        raise ValueError("Evaluate a single prediction horizon at a time")
    if not isinstance(independent_confirm, bool):
        raise TypeError("independent_confirm must be a bool")
    sensitivity, recall = (Fraction(str(x)) for x in goals)
    screen, confirm, referred = _fit(validation, sensitivity, recall)
    if independent_confirm:
        standalone = _confirm_cutoff(
            validation, sum(int(r.label) for r in validation), recall
        )
    first = _counts(test, lambda r: r.screen >= screen)
    result = {
        "screen_cutoff": float(screen),
        "confirm_cutoff": float(confirm),
        "validation_referrals": referred,
        "test_referrals": first["tp"] + first["fp"],
        "screen_only": first,
        "confirm_only": _counts(test, lambda r: r.confirm >= confirm),
        "staged": _counts(test, lambda r: r.screen >= screen and r.confirm >= confirm),
    }
    if independent_confirm:
        result["independent_confirm_cutoff"] = float(standalone)
        result["independent_confirm_only"] = _counts(
            test, lambda r: r.confirm >= standalone
        )
        result["confirm_only_calls"] = len(test)
    return result
