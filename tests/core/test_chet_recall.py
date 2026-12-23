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
