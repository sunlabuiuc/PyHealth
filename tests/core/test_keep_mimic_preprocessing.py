"""Regression checks for the KEEP example's existing patient-pair contract."""

import importlib.util
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import coo_matrix, isspmatrix_csr

_spec = importlib.util.spec_from_file_location(
    "keep_mimic_preprocessing",
    Path(__file__).resolve().parents[2] / "examples/keep_mimic_preprocessing.py",
)
example = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(example)


def _old_builder(patients):
    """Independent copy of the example's original pair-counting algorithm."""
    vocabulary = sorted({code for codes in patients for code in codes})
    positions = {code: index for index, code in enumerate(vocabulary)}
    pairs = Counter()
    for codes in patients:
        for pair in combinations(sorted({positions[code] for code in codes}), 2):
            pairs[pair] += 1
    rows, cols, values = [], [], []
    for (row, col), count in pairs.items():
        rows.extend([row, col])
        cols.extend([col, row])
        values.extend([count, count])
    return coo_matrix(
        (values, (rows, cols)),
        shape=(len(vocabulary), len(vocabulary)),
        dtype="float32",
    ).tocsr(), vocabulary


def _decoded(matrix, vocabulary):
    coo = matrix.tocoo()
    return {
        (vocabulary[row], vocabulary[col]): value
        for row, col, value in zip(coo.row, coo.col, coo.data)
    }


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize(
    "patients",
    [
        [["B", "A", "A"], ["C", "B"], ["A", "B"], ["Z"], []],
        [["singleton"], [], ["singleton"]],
        [],
        [[], []],
    ],
)
def test_wrapper_matches_original_builder(patients, reverse):
    if reverse:
        patients = [list(reversed(codes)) for codes in reversed(patients)]
    patients = pd.Series(patients, dtype=object)
    expected, expected_vocabulary = _old_builder(patients)
    actual, vocabulary = example.build_cooccurrence(patients)
    assert vocabulary == expected_vocabulary
    assert isspmatrix_csr(actual)
    assert actual.dtype == np.float32
    assert actual.shape == expected.shape
    assert (actual != expected).nnz == 0
    assert _decoded(actual, vocabulary) == _decoded(expected, expected_vocabulary)
    assert np.count_nonzero(actual.diagonal()) == 0
    if "Z" in vocabulary:
        assert actual.getrow(vocabulary.index("Z")).nnz == 0


def test_admission_threshold_is_applied_before_pair_counting():
    diagnoses = pd.DataFrame(
        [
            ("p1", "A", 1),
            ("p1", "A", 1),
            ("p1", "B", 1),
            ("p1", "B", 2),
            ("p1", "C", 1),
            ("p1", "C", 2),
            ("p2", "Z", 3),
            ("p2", "Z", 4),
        ],
        columns=["subject_id", "icd_code", "hadm_id"],
    )
    patient_codes = example.build_patient_codes(diagnoses)
    assert patient_codes.to_dict() == {"p1": ["B", "C"], "p2": ["Z"]}
    matrix, vocabulary = example.build_cooccurrence(patient_codes)
    assert vocabulary == ["B", "C", "Z"]
    assert _decoded(matrix, vocabulary) == {("B", "C"): 1, ("C", "B"): 1}
