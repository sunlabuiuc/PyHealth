"""Paired CHET and GRU recall on MIMIC-III final visits for RQ5.

Zhaojie Chai (@ZhaojieC). Lu, Han and Ning, AAAI 2022, arXiv:2112.05195,
Table 2 reports 28.64 percent for CHET on MIMIC-III at k=10. Like the
authors' top_k_prec_recall, divide hits by all target codes for each visit.
"""

from collections.abc import Mapping
from typing import NamedTuple

import numpy as np

from pyhealth.metrics.ranking import multilabel_ranking_at_k

_REPORTED = 0.2864


class FinalVisitPredictions(NamedTuple):
    """One arm on one fixed test split, with one last visit per patient.

    Rows are patient keys in local order, columns are ordered diagnosis codes.
    Keep identifiers and per-patient matrices local.

    Examples:
        >>> run = FinalVisitPredictions(7, ("a",), ("x",), np.ones((1,1)),
        ...                             np.ones((1,1)))
        >>> run.seed
        7
    """

    seed: int
    patients: tuple[str, ...]
    codes: tuple[str, ...]
    truth: np.ndarray
    probabilities: np.ndarray

    @classmethod
    def from_inference(cls, seed, outputs, label_vocab):
        """Use Trainer.inference(return_patient_ids=True) without extra outputs.

        Pass the next_conditions processor's label_vocab, indexed by code.
        The returned patient IDs follow the predictions in batch order.

        Examples:
            >>> y = np.eye(2, 11)
            >>> vocab = {str(i): i for i in range(11)}
            >>> rows = (y, y, 0.0, ["b", "a"])
            >>> FinalVisitPredictions.from_inference(7, rows, vocab).patients
            ('b', 'a')
        """
        truth, probabilities, _, patients = outputs
        if not isinstance(patients, (list, tuple)):
            raise TypeError("Expected patient IDs from inference")
        indices = list(label_vocab.values())
        if any(type(i) is not int for i in indices) or sorted(indices) != list(
            range(len(indices))
        ):
            raise ValueError("Expected contiguous output indices")
        codes = tuple(sorted(label_vocab, key=label_vocab.__getitem__))
        return cls(seed, tuple(patients), codes, truth, probabilities)


def _ordered(run, expected_truth=None):
    for keys in (run.patients, run.codes):
        if (
            not isinstance(keys, tuple)
            or any(not isinstance(s, str) or not s.strip() for s in keys)
            or len(set(keys)) != len(keys)
        ):
            raise ValueError("Expected unique, nonempty row and column keys")
    if len(run.patients) < 2 or len(run.codes) < 10:
        raise ValueError("Need multiple patients and at least ten diagnosis codes")
    y = np.asarray(run.truth)
    p = np.asarray(run.probabilities)
    if y.shape != (len(run.patients), len(run.codes)) or p.shape != y.shape:
        raise ValueError("Matrix dimensions must match the patient and code keys")
    if (
        y.dtype.kind not in "biuf"
        or not np.isin(y, [0, 1]).all()
        or not y.any(axis=1).all()
    ):
        raise ValueError("Each final visit needs a nonempty binary target")
    if (
        p.dtype.kind not in "iuf"
        or not np.isfinite(p).all()
        or (p < 0).any()
        or (p > 1).any()
    ):
        raise ValueError("Expected finite probabilities in [0, 1]")
    if expected_truth is not None:
        if not isinstance(expected_truth, Mapping) or set(expected_truth) != set(
            run.patients
        ):
            raise ValueError("Patient roster differs from independent truth")
        vocabulary = set(run.codes)
        for patient, row in zip(run.patients, y, strict=True):
            expected = expected_truth[patient]
            if not isinstance(expected, (set, frozenset)) or not expected:
                raise ValueError("Expected a nonempty set of true codes per patient")
            if not expected <= vocabulary:
                raise ValueError("Unknown true code outside the output vocabulary")
            if {run.codes[i] for i in np.flatnonzero(row)} != expected:
                raise ValueError("Diagnoses differ from independent truth")
    order = sorted(range(len(run.patients)), key=run.patients.__getitem__)
    return y[order], p[order]


def compare_chet_recall(
    chet: FinalVisitPredictions,
    gru: FinalVisitPredictions,
    *,
    draws: int = 2000,
    bootstrap_seed: int = 0,
    expected_truth: Mapping[str, set[str] | frozenset[str]] | None = None,
) -> dict[str, float]:
    """Compare one pair of fitted models on the same held-out final visits.

    Use NextVisitDiagnosisPredictionMIMIC3 in last-visit mode. Fit processors
    and the CHET graph on training data only. The caller controls training and
    split construction. Match patient rows by key and require identical code
    order because PyHealth breaks ties by column order.

    Supply expected_truth from a separate held-out roster of patient IDs
    mapped to final diagnosis sets before encoding. Both arms must match it.
    Omitting it checks only agreement between arms.

    Returns fractions and paired percentile intervals conditional on this fit.
    The published mean is fixed. Intervals omit training and paper uncertainty.

    Examples:
        >>> y = np.eye(2, 11)
        >>> codes = tuple(map(str, range(11)))
        >>> arm = FinalVisitPredictions(1, ("a", "b"), codes, y, y)
        >>> truth = {"a": {"0"}, "b": {"1"}}
        >>> compare_chet_recall(arm, arm, draws=20, expected_truth=truth)["gap_gru"]
        0.0
    """
    if not isinstance(draws, int) or draws < 2:
        raise ValueError("Need at least two bootstrap draws")
    if any(type(r.seed) is not int for r in (chet, gru)) or chet.seed != gru.seed:
        raise ValueError("Use the same integer seed for both arms")
    labels, scores = _ordered(chet, expected_truth)
    other_labels, other_scores = _ordered(gru, expected_truth)
    if set(chet.patients) != set(gru.patients) or chet.codes != gru.codes:
        raise ValueError("Patient sets and ordered code vocabularies must agree")
    if not np.array_equal(labels, other_labels):
        raise ValueError("Mismatched diagnoses for paired patients")
    # Compute each contribution once, then resample the patients jointly.
    values = np.array(
        [
            [
                multilabel_ranking_at_k(y[None, :], row[None, :], 10)["recall"]
                for row in (s, b)
            ]
            for y, s, b in zip(labels, scores, other_scores, strict=True)
        ]
    )
    gaps = np.column_stack((values[:, 0] - _REPORTED, values[:, 0] - values[:, 1]))
    rng = np.random.default_rng(bootstrap_seed)
    sampled = np.empty((draws, 2))
    for i in range(draws):
        sampled[i] = gaps[rng.integers(len(gaps), size=len(gaps))].mean(axis=0)
    lower, upper = np.quantile(sampled, [0.025, 0.975], axis=0)
    output = {
        "reported": _REPORTED,
        "chet": float(values[:, 0].mean()),
        "gru": float(values[:, 1].mean()),
    }
    for i, key in enumerate(("gap_reported", "gap_gru")):
        output[key] = float(gaps[:, i].mean())
        output[key + "_lower"] = float(lower[i])
        output[key + "_upper"] = float(upper[i])
    return output
