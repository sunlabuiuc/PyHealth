"""Venn-Abers calibration (Vovk, Petej and Fedorova 2015): hand-checked pairs, a brute-force check and the calibrated-mass set built on it."""
import unittest

import numpy as np

from pyhealth.calib.predictionset import CalibratedMassSet
from pyhealth.calib.predictionset.calibrated_mass import (
    CALIBRATORS,
    _fit_venn_abers,
    venn_abers_pair,
)
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import MLP


def _model(classes=2):
    samples = [{"patient_id": f"p{i}", "x": [float(i)], "label": i % classes} for i in range(12)]
    return MLP(create_sample_dataset(samples, {"x": "tensor"}, {"label": "binary" if classes == 2 else "multiclass"}, in_memory=True))


class TestVennAbers(unittest.TestCase):
    def test_pairs_match_hand_calculations(self):
        scores, labels = np.array([0.1, 0.4, 0.6, 0.9]), np.array([0, 0, 1, 1])
        self.assertEqual(venn_abers_pair(scores, labels, 0.5), (0.0, 1.0))          # a perfectly separating score
        p0, p1 = venn_abers_pair(scores, labels, 0.65)
        self.assertAlmostEqual(p0, 0.5); self.assertEqual(p1, 1.0)                  # 0.6 (label 1) and 0.65 (label 0) pool to 0.5
        # a test score equal to a calibration score pools with it: points (0.4, 0), (0.4, h) average to 0 or 0.5
        self.assertEqual(venn_abers_pair(scores, labels, 0.4), (0.0, 0.5))

    def test_precomputed_pairs_equal_refitting_for_every_score(self):
        """The oracle is the definition: two isotonic fits with the test point added."""
        from sklearn.isotonic import IsotonicRegression

        def refit(scores, labels, value):
            x = np.append(scores, value)
            fits = [IsotonicRegression().fit(x, np.append(labels, h).astype(float)) for h in (0, 1)]
            return tuple(float(f.predict([value])[0]) for f in fits)

        rng = np.random.default_rng(2)
        for trial in range(150):
            n = int(rng.integers(2, 40))
            grid = int(rng.choice([2, 5, 20, 1000]))          # a coarse grid gives many tied scores
            scores = rng.integers(0, grid + 1, n) / grid
            labels = (rng.uniform(size=n) < rng.choice([0.0, 0.5, 1.0, 0.2])).astype(int)
            distinct = np.unique(scores)
            values = np.concatenate([distinct, (distinct[1:] + distinct[:-1]) / 2, [-0.5, 1.5], rng.uniform(size=3)])
            for value in values:
                np.testing.assert_allclose(venn_abers_pair(scores, labels, float(value)), refit(scores, labels, value),
                                           atol=1e-12, err_msg=f"trial {trial}, score {value}")

    def test_binary_model_end_to_end(self):
        samples = [{"patient_id": f"p{i}", "x": [float(i % 7)], "label": i % 2} for i in range(40)]
        data = create_sample_dataset(samples, {"x": "tensor"}, {"label": "binary"}, in_memory=True)
        model = MLP(data).eval()
        self.assertEqual(model.mode, "binary")
        predictor = CalibratedMassSet(model, alpha=0.1, calibrator="venn_abers")
        predictor.calibrate(data)
        out = predictor(**next(iter(get_dataloader(data, batch_size=8))))
        self.assertEqual(tuple(out["y_predset"].shape), (8, 2))
        self.assertTrue(bool(out["y_predset"].any(dim=1).all()))

    def test_the_pair_is_ordered_and_inside_the_unit_interval(self):
        rng = np.random.default_rng(0)
        scores = rng.uniform(size=300); labels = (rng.uniform(size=300) < scores ** 2).astype(int)
        for value in rng.uniform(size=25):
            p0, p1 = venn_abers_pair(scores, labels, float(value))
            self.assertLessEqual(p0, p1 + 1e-12); self.assertGreaterEqual(p0, 0.0); self.assertLessEqual(p1, 1.0)

    def test_merged_probability_is_the_minimax_log_loss_rule(self):
        scores, labels = np.array([0.1, 0.4, 0.6, 0.9]), np.array([0, 0, 1, 1])
        apply, _ = _fit_venn_abers(np.stack([1 - scores, scores], axis=1), labels)
        out = apply(np.array([[0.35, 0.65]]))
        self.assertAlmostEqual(out[0, 1], 1.0 / (1.0 - 0.5 + 1.0)); self.assertAlmostEqual(out.sum(), 1.0)

    def test_it_repairs_a_miscalibrated_score(self):
        rng = np.random.default_rng(1)
        s = rng.uniform(size=4000); y = (rng.uniform(size=4000) < s ** 2).astype(int)           # the true probability is s squared
        apply, _ = _fit_venn_abers(np.stack([1 - s[:2000], s[:2000]], axis=1), y[:2000])
        test = np.stack([1 - s[2000:2400], s[2000:2400]], axis=1)
        raw = np.abs(s[2000:2400] - s[2000:2400] ** 2).mean()
        fixed = np.abs(apply(test)[:, 1] - s[2000:2400] ** 2).mean()
        self.assertLess(fixed, 0.5 * raw)

    def test_it_is_registered_and_refuses_more_than_two_classes(self):
        self.assertIn("venn_abers", CALIBRATORS)
        with self.assertRaises(ValueError):
            _fit_venn_abers(np.full((5, 3), 1 / 3), np.zeros(5))
        self.assertEqual(CalibratedMassSet(_model(), alpha=0.1, calibrator="venn_abers").calibrator, "venn_abers")


if __name__ == "__main__":
    unittest.main()
