"""SCRIB must treat exact ties in the model outputs the same way at calibration
and at inference.

The threshold search ranks each class column; the deployed rule compares values
(``y_prob > t``). With ties (tree ensembles, rounded or saturated probabilities)
those disagree, so SCRIB breaks ties with a tiny random jitter that never
reorders distinct values and is applied identically in both places.
"""

import unittest
import warnings
from unittest import mock

import numpy as np
import torch

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import pyhealth.calib.predictionset.scrib as scrib_mod

from pyhealth.calib.predictionset import SCRIB


class _Stub(torch.nn.Module):
    mode = "multiclass"
    device = "cpu"

    def forward(self, x=None, y=None, **kwargs):
        return {"y_prob": x, "y_true": y}


def _tied(n=200, k=3, trees=10, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, k)) * 2
    p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    votes = np.array([rng.multinomial(trees, q) for q in p]) / trees
    labels = np.array([rng.choice(k, p=q) for q in p])
    return votes.astype(np.float32), labels


def _calibrate_capturing_search(probs, labels, thresholds, **kwargs):
    """Calibrate without running the optimiser; return (predictor, y_prob passed to it)."""
    seen = {}

    def fake_search(prob, label, *args, **kw):
        seen["prob"] = np.array(prob)
        return list(thresholds), 0.0

    predictor = SCRIB(_Stub(), np.full(probs.shape[1], 0.1), **kwargs)
    with mock.patch.object(
        scrib_mod, "prepare_numpy_dataset", return_value={"y_prob": probs, "y_true": labels}
    ), mock.patch.object(scrib_mod._CoordDescent, "search", side_effect=fake_search):
        predictor.calibrate(cal_dataset=None)
    return predictor, seen["prob"]


class TestTieJitterScale(unittest.TestCase):
    def test_no_ties_means_no_jitter(self):
        p = np.random.default_rng(0).random((50, 3))
        self.assertIsNone(scrib_mod._distinct_if_tied(p))

    def test_the_jitter_stays_below_half_the_gap_to_the_next_value(self):
        p = np.array([[0.0, 0.5], [0.0, 0.5], [0.25, 0.75], [0.25, 0.5]])
        scale = scrib_mod._tie_jitter_scale(p, scrib_mod._distinct_if_tied(p))
        self.assertTrue((scale > 0).all())
        self.assertTrue((scale <= 0.5 * 0.25).all())

    def test_a_tiny_gap_elsewhere_does_not_stop_ties_at_one_from_breaking(self):
        p = np.array([[1.0], [1.0], [1.0], [1e-30], [1.5e-30]])
        scale = scrib_mod._tie_jitter_scale(p, scrib_mod._distinct_if_tied(p))
        jittered = p + scale * np.array([[0.2], [0.5], [0.9], [0.9], [0.1]])
        self.assertEqual(len(np.unique(jittered[:3])), 3)
        self.assertLess(jittered[3, 0], jittered[4, 0])


class TestRealSearch(unittest.TestCase):
    def test_calibration_and_inference_run_end_to_end_on_tied_outputs(self):
        probs, labels = _tied(n=150)
        predictor = SCRIB(_Stub(), np.full(3, 0.2), random_state=0)
        with mock.patch.object(
            scrib_mod,
            "prepare_numpy_dataset",
            return_value={"y_prob": probs, "y_true": labels},
        ):
            predictor.calibrate(cal_dataset=None)
        predictor.eval()
        first = predictor(x=torch.tensor(probs))["y_predset"].numpy()
        predictor.eval()
        np.testing.assert_array_equal(
            first, predictor(x=torch.tensor(probs))["y_predset"].numpy()
        )
        self.assertTrue(first.any(axis=1).all())


class TestTieHandling(unittest.TestCase):
    def setUp(self):
        self.probs, self.labels = _tied()

    def test_continuous_outputs_are_passed_through_untouched(self):
        probs = np.random.default_rng(1).random((60, 3)).astype(np.float64)
        predictor, seen = _calibrate_capturing_search(probs, self.labels[:60], [0.5, 0.5, 0.5])
        self.assertIsNone(predictor._tie_values)
        np.testing.assert_array_equal(seen, probs)

    def test_tied_outputs_reach_the_search_without_ties_and_in_the_same_order(self):
        predictor, seen = _calibrate_capturing_search(self.probs, self.labels, [0.5, 0.5, 0.5])
        self.assertIsNotNone(predictor._tie_values)
        for k in range(self.probs.shape[1]):
            self.assertEqual(len(np.unique(seen[:, k])), len(seen), "ties must be broken")
            original = self.probs[:, k].astype(np.float64)
            order = np.argsort(original, kind="stable")
            # distinct original values keep their relative order after jitter
            jittered = seen[order, k]
            distinct = original[order]
            for i in range(len(order) - 1):
                if distinct[i] < distinct[i + 1]:
                    self.assertLess(jittered[i], jittered[i + 1])

    def test_inference_is_independent_of_batch_size_and_repeats(self):
        predictor, _ = _calibrate_capturing_search(
            self.probs, self.labels, [0.3, 0.3, 0.3], random_state=5
        )
        test = _tied(n=120, seed=9)[0]

        def run(batch_size):
            predictor.eval()
            return np.concatenate(
                [
                    predictor(x=torch.tensor(test[i : i + batch_size]))["y_predset"].numpy()
                    for i in range(0, len(test), batch_size)
                ]
            )

        np.testing.assert_array_equal(run(1), run(40))
        np.testing.assert_array_equal(run(40), run(120))

    def test_ties_at_the_threshold_are_split_not_all_in_or_all_out(self):
        # Every row has the same value in every column: a value-space rule
        # y_prob > t would put them all on one side; random tie-breaking splits them.
        probs = np.full((400, 2), 0.5, dtype=np.float32)
        labels = np.zeros(400, dtype=int)
        predictor, seen = _calibrate_capturing_search(probs, labels, [0.0, 0.0], random_state=3)
        t = float(np.median(seen[:, 0]))
        predictor.t = torch.nn.Parameter(torch.tensor([t, 2.0], dtype=torch.float64))
        predictor.eval()
        included = predictor(x=torch.tensor(probs))["y_predset"].numpy()[:, 0].mean()
        self.assertTrue(0.3 < included < 0.7, included)


if __name__ == "__main__":
    unittest.main()
