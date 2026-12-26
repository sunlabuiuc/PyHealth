"""HistogramBinning: uniform-mass binning with deterministic delta-randomization."""

import unittest
from unittest import mock

import numpy as np
import torch

from pyhealth.calib.calibration import HistogramBinning

TARGET = "pyhealth.calib.calibration.hb.prepare_numpy_dataset"


class _Stub(torch.nn.Module):
    """A trained model whose ``x`` already holds the predicted probabilities."""

    def __init__(self, mode="multilabel"):
        super().__init__()
        self.mode = mode
        self.device = torch.device("cpu")
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x=None, y=None, **kwargs):
        out = {"y_prob": x}
        if y is not None:
            out["y_true"] = y
        return out


def calibrated(mode, probs, labels, nbins=5, random_state=0):
    model = HistogramBinning(_Stub(mode), random_state=random_state)
    with mock.patch(TARGET, return_value={"y_prob": probs, "y_true": labels}):
        model.calibrate(cal_dataset=None, nbins=nbins)
    return model


def predict(model, probs, batch_size):
    model.eval()
    parts = [
        model(x=torch.tensor(probs[i : i + batch_size], dtype=torch.float32))["y_prob"]
        for i in range(0, len(probs), batch_size)
    ]
    return torch.cat(parts).numpy()


def reference_histogram_binning(cal_scores, cal_labels, test_scores, n_bins):
    """Uniform-mass bins and bin-wise label means, for scores without ties."""
    groups = np.array_split(np.sort(cal_scores), n_bins)
    edges = np.array([g.max() for g in groups[:-1]] + [np.inf])
    bin_of = lambda s: (np.asarray(s)[:, None] > edges[None, :]).sum(axis=1)
    cal_bins = bin_of(cal_scores)
    means = np.array([cal_labels[cal_bins == b].mean() for b in range(n_bins)])
    return means[bin_of(test_scores)]


def tied_data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    probs = rng.choice([0.1, 0.5, 0.9], size=(n, 3)).astype(np.float32)
    labels = (rng.random((n, 3)) < probs).astype(np.float32)
    return probs, labels


class TestDefinition(unittest.TestCase):
    def test_matches_uniform_mass_histogram_binning_without_ties(self):
        rng = np.random.default_rng(1)
        n_bins = 6
        cal_scores = rng.random(900)
        cal_labels = (rng.random(900) < cal_scores**2).astype(np.float32)
        test_scores = rng.random(400)
        model = calibrated(
            "multilabel", cal_scores[:, None].astype(np.float64),
            cal_labels[:, None], nbins=n_bins,
        )
        got = predict(model, test_scores[:, None], batch_size=64)[:, 0]
        want = reference_histogram_binning(cal_scores, cal_labels, test_scores, n_bins)
        np.testing.assert_allclose(got, want, atol=1e-6)

    def test_binary_mode_calibrates_the_single_column(self):
        rng = np.random.default_rng(2)
        scores = rng.random((500, 1))
        labels = (rng.random((500, 1)) < scores).astype(np.float32)
        model = calibrated("binary", scores, labels, nbins=5)
        out = predict(model, scores, batch_size=100)
        self.assertEqual(out.shape, (500, 1))
        self.assertTrue(((out >= 0) & (out <= 1)).all())

    def test_multiclass_rows_are_normalised_to_sum_to_one(self):
        rng = np.random.default_rng(3)
        probs = rng.dirichlet(np.ones(4), size=800).astype(np.float64)
        labels = (probs.cumsum(axis=1) > rng.random((800, 1))).argmax(axis=1)
        model = calibrated("multiclass", probs, labels, nbins=5)
        out = predict(model, probs, batch_size=100)
        np.testing.assert_allclose(out.sum(axis=1), 1.0, atol=1e-5)


class TestDeterminism(unittest.TestCase):
    def test_batch_size_does_not_change_the_output_on_tied_scores(self):
        probs, labels = tied_data()
        model = calibrated("multilabel", probs, labels, nbins=5)
        full = predict(model, probs, batch_size=len(probs))
        for batch_size in (1, 7, 64):
            with self.subTest(batch_size=batch_size):
                np.testing.assert_array_equal(
                    predict(model, probs, batch_size), full
                )

    def test_a_second_pass_after_eval_repeats_the_first(self):
        probs, labels = tied_data(seed=1)
        model = calibrated("multilabel", probs, labels, nbins=5)
        first = predict(model, probs, batch_size=50)
        second = predict(model, probs, batch_size=50)
        np.testing.assert_array_equal(first, second)

    def test_global_numpy_state_is_irrelevant(self):
        probs, labels = tied_data(seed=2)
        results = []
        for global_seed in (0, 1, 12345):
            np.random.seed(global_seed)
            model = calibrated("multilabel", probs, labels, nbins=5, random_state=7)
            np.random.seed(global_seed + 99)
            results.append(predict(model, probs, batch_size=40))
        np.testing.assert_array_equal(results[0], results[1])
        np.testing.assert_array_equal(results[0], results[2])

    def test_the_seed_changes_tie_breaking_but_not_untied_results(self):
        probs, labels = tied_data(seed=3)
        a = predict(calibrated("multilabel", probs, labels, random_state=1), probs, 60)
        b = predict(calibrated("multilabel", probs, labels, random_state=2), probs, 60)
        self.assertFalse(np.array_equal(a, b))
        rng = np.random.default_rng(4)
        scores = rng.random((400, 2))
        marks = (rng.random((400, 2)) < scores).astype(np.float32)
        a = predict(calibrated("multilabel", scores, marks, random_state=1), scores, 60)
        b = predict(calibrated("multilabel", scores, marks, random_state=2), scores, 60)
        np.testing.assert_allclose(a, b, atol=1e-6)

    def test_identical_scores_are_spread_over_bins_by_the_randomisation(self):
        # Without delta-randomization every identical score would land in one bin.
        scores = np.full((600, 1), 0.5)
        rng = np.random.default_rng(5)
        labels = (rng.random((600, 1)) < 0.5).astype(np.float32)
        model = calibrated("multilabel", scores, labels, nbins=5)
        # Fit-time randomization spreads the tied calibration points evenly over the
        # bins (uniform mass), instead of putting all of them in the first.
        counts = model.calib[0].num_calibration_examples_in_bin.ravel()
        np.testing.assert_array_equal(counts, [120] * 5)
        # Inference-time randomization spreads the tied test points over the bins, so
        # no single calibrated value takes most of them.
        out = predict(model, scores, batch_size=100)
        _, shares = np.unique(np.round(out, 6), return_counts=True)
        self.assertLess(shares.max() / len(out), 0.8)

    def test_classes_use_independent_noise(self):
        probs = np.full((400, 2), 0.5)
        labels = np.zeros((400, 2), dtype=np.float32)
        model = calibrated("multilabel", probs, labels, nbins=5)
        first, second = (c.rng for c in model.calib)
        self.assertNotEqual(first.seed, second.seed)


class TestValidation(unittest.TestCase):
    def test_unknown_normalisation_is_an_error(self):
        probs, labels = tied_data(n=100)
        model = calibrated("multilabel", probs, labels, nbins=5)
        with self.assertRaisesRegex(ValueError, "normalization"):
            model(x=torch.tensor(probs), normalization="max")

    def test_more_bins_than_points_is_an_error(self):
        probs = np.random.default_rng(0).random((5, 1))
        labels = np.zeros((5, 1), dtype=np.float32)
        with self.assertRaises(ValueError):
            calibrated("multilabel", probs, labels, nbins=15)


class TestUnseeded(unittest.TestCase):
    def test_without_a_seed_the_global_numpy_generator_decides_the_noise(self):
        probs, labels = tied_data()
        state = np.random.get_state()
        runs = []
        try:
            for seed in (7, 7, 8):
                np.random.seed(seed)
                model = calibrated("multilabel", probs, labels, random_state=None)
                runs.append(predict(model, probs, batch_size=50))
        finally:
            np.random.set_state(state)
        self.assertTrue(all(calibrator.rng is None for calibrator in model.calib))
        np.testing.assert_array_equal(runs[0], runs[1])
        self.assertFalse(np.array_equal(runs[0], runs[2]))


class TestRepeatsAndErrors(unittest.TestCase):
    def test_output_repeats_only_after_eval(self):
        probs, labels = tied_data()
        model = calibrated("multilabel", probs, labels, random_state=3)
        x = torch.tensor(probs, dtype=torch.float32)
        model.eval()
        first = model(x=x)["y_prob"]
        second = model(x=x)["y_prob"]
        model.eval()
        self.assertTrue(torch.equal(first, model(x=x)["y_prob"]))
        self.assertFalse(torch.equal(first, second))

    def test_predicting_before_fitting_and_mismatched_inputs_are_errors(self):
        from pyhealth.calib.calibration.hb import HB_binary

        with self.assertRaises(RuntimeError):
            HB_binary(n_bins=2).predict_proba(np.zeros(3))
        with self.assertRaises(ValueError):
            HB_binary(n_bins=2).fit(np.zeros(4), np.zeros(3))


if __name__ == "__main__":
    unittest.main()
