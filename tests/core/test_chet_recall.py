"""Synthetic CHET reproduction checks. Zhaojie Chai (@ZhaojieC)."""

import numpy as np
import pytest

from pyhealth.benchmarks.chet_recall import FinalVisitPredictions as Arm
from pyhealth.benchmarks.chet_recall import compare_chet_recall as compare

CODES = tuple(sorted(map(str, range(12))))
Y = np.zeros((2, 12))
Y[0, 11] = 1
Y[1] = 1
RUN = Arm(42, ("p0", "p1"), CODES, Y, Y)
TIED = RUN._replace(probabilities=np.zeros_like(Y))


def test_target_denominator_and_paper_units():
    r = compare(RUN, TIED, draws=100)
    assert r["chet"] == pytest.approx((1 + 10 / 12) / 2)
    assert r["gru"] == pytest.approx((0 + 10 / 12) / 2)
    assert r["reported"] == 0.2864
    assert r["gap_reported"] == pytest.approx(r["chet"] - 0.2864)
    assert r["gap_gru"] == 0.5
    assert (r["gap_gru_lower"], r["gap_gru_upper"]) == (0, 1)


def test_pair_by_patient_and_resample_together():
    shuffled = RUN._replace(patients=("p1", "p0"), truth=Y[::-1], probabilities=Y[::-1])
    r = compare(RUN, shuffled, draws=64)
    assert r == compare(RUN, RUN, draws=64)
    assert r["gap_gru_lower"] == r["gap_gru_upper"] == 0
    assert r["gap_reported_lower"] < r["gap_reported_upper"]


def test_paired_patient_multiplicity():
    from itertools import cycle
    from unittest.mock import patch

    ids = ("a", "b", "c")
    y = np.zeros((3, len(CODES)))
    y[0, 0] = y[1, 1:3] = y[2, 3:5] = 1
    # At most two positives per row, so complement scores miss every true code.
    left = Arm(42, ids, CODES, y, np.stack([y[0], y[1], 1 - y[2]]))
    right = Arm(42, ids, CODES, y, np.stack([1 - y[0], y[1], y[2]]))
    # Equal patient weights give gaps (+1, 0, -1), despite unequal label counts.
    # Both draws below average to 1/3 only when repeated rows retain their weight.
    for order in ([0, 1, 2], [2, 0, 1]):
        other = right._replace(
            patients=tuple(ids[i] for i in order),
            truth=y[order],
            probabilities=right.probabilities[order],
        )
        with patch.object(np.random, "default_rng") as factory:
            factory.return_value.integers.side_effect = cycle(
                [np.array([0, 0, 2]), np.array([0, 1, 1])]
            )
            result = compare(left, other, draws=2)
        assert result["gap_gru"] == pytest.approx(0)
        for end in ("gap_gru_lower", "gap_gru_upper"):
            assert result[end] == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    "changes",
    [
        {"seed": 7},
        {"patients": ("p0", "p0")},
        {"patients": ("p0", "p2")},
        {"patients": ("p0", " ")},
        {"codes": CODES[::-1]},
        {"codes": ("c",) * 12},
        {"truth": Y[::-1]},
        {"truth": np.zeros_like(Y)},
        {"truth": Y * 0.5},
        {"probabilities": Y[:1]},
        {"probabilities": Y - 1},
        {"probabilities": Y + 1},
        {"probabilities": Y + np.nan},
        {"probabilities": Y + np.inf},
        {"codes": CODES[:9], "truth": Y[:, :9], "probabilities": Y[:, :9]},
    ],
)
def test_reject_unpaired_or_invalid_inputs(changes):
    with pytest.raises(ValueError):
        compare(RUN, RUN._replace(**changes), draws=8)


def test_reject_missing_bootstrap():
    with pytest.raises(ValueError):
        compare(RUN, RUN, draws=0)


def test_native_models_share_multilabel_output():
    import torch

    from pyhealth.datasets import create_sample_dataset, get_dataloader
    from pyhealth.models import CHET, RNN, compute_cooccurrence_adj

    # Only an interface check. No test split or performance estimate.
    samples = [
        {
            "patient_id": key,
            "visit_id": key,
            "conditions": [["a", "b"], ["c", key]],
            "next_conditions": list(CODES[i::2]),
        }
        for i, key in enumerate(RUN.patients)
    ]
    dataset = create_sample_dataset(
        samples,
        input_schema={"conditions": "nested_sequence"},
        output_schema={"next_conditions": "multilabel"},
    )
    batch = next(iter(get_dataloader(dataset, batch_size=2, shuffle=False)))
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(42)
        adj = compute_cooccurrence_adj(dataset, "conditions")
        arms = []
        for model in (
            CHET(dataset=dataset, adj=adj),
            RNN(dataset=dataset, rnn_type="GRU"),
        ):
            out = model.eval()(**batch)
            arms.append(
                RUN._replace(
                    truth=out["y_true"].cpu().numpy(),
                    probabilities=out["y_prob"].cpu().numpy(),
                )
            )
    np.testing.assert_array_equal(arms[0].truth, np.array([[1, 0] * 6, [0, 1] * 6]))
    result = compare(*arms, draws=20)
    assert np.isfinite(list(result.values())).all()


def test_independent_inference_order():
    vocab = dict(reversed(list(zip(CODES, range(12), strict=True))))
    rows = (Y[::-1], Y[::-1], 0.0, ["p1", "p0"])
    other = Arm.from_inference(42, rows, vocab)
    assert other.codes == CODES
    assert other.patients == ("p1", "p0")
    truth = {"p0": {CODES[-1]}, "p1": frozenset(CODES)}
    assert compare(RUN, other, expected_truth=truth, draws=8) == compare(
        RUN, other, draws=8
    )
    with pytest.raises(ValueError, match="indices"):
        Arm.from_inference(42, rows, {**vocab, CODES[0]: 1})


def test_independent_shared_error():
    wrong = Y.copy()
    wrong[0, 0], wrong[0, -1] = 1, 0
    bad = RUN._replace(truth=wrong)
    truth = {"p0": {CODES[-1]}, "p1": set(CODES)}
    compare(bad, bad, draws=8)
    for left, right in [(bad, bad), (RUN, bad), (bad, RUN)]:
        with pytest.raises(ValueError, match="independent truth"):
            compare(left, right, expected_truth=truth, draws=8)


def test_independent_roster_and_unknown_codes():
    truth = {"p0": {CODES[-1]}, "p1": set(CODES)}
    for roster in (dict(truth, p2={"0"}), {"p0": {CODES[-1]}, "p2": set(CODES)}):
        with pytest.raises(ValueError, match="roster"):
            compare(RUN, RUN, expected_truth=roster, draws=8)
    with pytest.raises(ValueError, match="Unknown true code"):
        compare(RUN, RUN, expected_truth=dict(truth, p0={CODES[-1], "absent"}))
    for invalid in (set(), CODES[-1]):
        with pytest.raises(ValueError, match="nonempty set"):
            compare(RUN, RUN, expected_truth=dict(truth, p0=invalid))


@pytest.mark.parametrize("second", ["p1", "p0\0"])
@pytest.mark.parametrize("same_label", [True, False])
def test_complete_patient_keys(second, same_label):
    truth = {"p0": {CODES[0]}, second: {CODES[0 if same_label else 1]}}
    labels = np.eye(12)[[0, 0 if same_label else 1]]
    scores = np.arange(12) / 11
    left = Arm(42, ("p0", second), CODES, labels, np.stack([scores[::-1], scores]))
    right = left._replace(
        patients=left.patients[::-1],
        truth=labels[::-1],
        probabilities=left.probabilities[::-1],
    )
    result = compare(left, right, draws=64, bootstrap_seed=0, expected_truth=truth)
    assert result["chet"] == result["gru"] == 0.5
    assert result["gap_gru"] == 0
    assert result["gap_gru_lower"] == result["gap_gru_upper"] == 0
