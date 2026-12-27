"""KMM-CP: kernel mean matching weights and one shared weighted quantile."""

import unittest
from unittest import mock

import numpy as np
import torch

from pyhealth.calib.predictionset import KMMCP
from pyhealth.calib.predictionset.covariate.kmm_cp import (
    PAPER_MULTIPLIERS,
    kmm_cp_weights,
    select_bandwidth,
    weighted_quantile,
)
from pyhealth.calib.utils import prepare_numpy_dataset
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import MLP


def make_data(n=240, seed=0):
    rng = np.random.default_rng(seed)
    samples = [
        {"patient_id": f"p{i}", "x": (rng.normal(size=4) + (i % 3)).tolist(), "label": i % 3}
        for i in range(n)
    ]
    dataset = create_sample_dataset(
        samples, {"x": "tensor"}, {"label": "multiclass"}, in_memory=True
    )
    return dataset, dataset.subset(range(120)), dataset.subset(range(120, n))


class TestPieces(unittest.TestCase):
    def test_weighted_quantile_by_hand(self):
        scores = np.array([4.0, 1.0, 3.0, 2.0])
        self.assertEqual(weighted_quantile(scores, np.ones(4), 0.5), 2.0)
        self.assertEqual(weighted_quantile(scores, np.ones(4), 0.51), 3.0)
        self.assertEqual(weighted_quantile(scores, np.array([1.0, 1.0, 1.0, 5.0]), 0.5), 2.0)
        self.assertEqual(weighted_quantile(np.array([]), np.array([]), 0.9), np.inf)
        self.assertEqual(weighted_quantile(scores, np.zeros(4), 0.9), np.inf)

    def test_equal_weights_give_the_plain_split_conformal_rank_without_a_plus_one(self):
        scores = np.arange(1.0, 11.0)
        self.assertEqual(weighted_quantile(scores, np.ones(10), 0.9), 9.0)

    def test_the_bandwidth_is_a_paper_multiple_of_the_median_distance(self):
        rng = np.random.default_rng(0)
        cal, test = rng.normal(size=(80, 3)), rng.normal(1.0, 1.0, size=(80, 3))
        bandwidth = select_bandwidth(cal, test, permutations=20, max_points=1000, random_state=0)
        squared = ((cal[:, None, :] - test[None]) ** 2).sum(-1)
        median = float(np.sqrt(np.median(squared)))
        ratios = [bandwidth / median / m for m in PAPER_MULTIPLIERS]
        self.assertTrue(any(abs(r - 1) < 1e-9 for r in ratios), ratios)
        self.assertEqual(
            bandwidth, select_bandwidth(cal, test, permutations=20, max_points=1000, random_state=0)
        )

    def test_identical_embeddings_cannot_set_a_bandwidth(self):
        with self.assertRaises(ValueError):
            select_bandwidth(np.zeros((5, 2)), np.zeros((5, 2)))

    def test_weights_respect_the_bound_and_favour_the_test_region(self):
        rng = np.random.default_rng(1)
        cal, test = rng.normal(size=(120, 2)), rng.normal(1.0, 1.0, size=(120, 2))
        weights, _ = kmm_cp_weights(cal, test, permutations=10, random_state=0)
        self.assertEqual(weights.shape, (120,))
        self.assertLessEqual(float(weights.max()), 30.0 + 1e-9)
        self.assertGreaterEqual(float(weights.min()), 0.0)
        self.assertGreater(float(weights[cal[:, 0] > 0].mean()), 1.5 * float(weights[cal[:, 0] < 0].mean()))
        tight, _ = kmm_cp_weights(cal, test, weight_bound=1.5, permutations=10, random_state=0)
        self.assertLessEqual(float(tight.max()), 1.5 + 1e-9)


class TestKMMCP(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.dataset, self.cal, self.test = make_data()
        self.model = MLP(self.dataset).eval()
        rng = np.random.default_rng(0)
        self.cal_emb, self.test_emb = rng.normal(size=(120, 3)), rng.normal(0.5, 1.0, size=(120, 3))
        data = {}
        for batch in get_dataloader(self.cal, 120, shuffle=False):
            data["p"] = self.model(**batch)["y_prob"].detach().numpy()
            data["y"] = batch["label"].numpy()
        self.scores = 1.0 - data["p"][np.arange(120), data["y"]]
        self.labels = data["y"]

    def test_the_threshold_is_the_weighted_quantile_of_one_minus_the_true_probability(self):
        weights = np.random.default_rng(1).random(120) + 0.1
        predictor = KMMCP(self.model, alpha=0.2)
        predictor.calibrate(self.cal, cal_weights=weights)
        self.assertEqual(predictor.threshold_, weighted_quantile(self.scores, weights, 0.8))
        batch = next(iter(get_dataloader(self.test, 30, shuffle=False)))
        with torch.no_grad():
            out = predictor.eval()(**batch)
            y_prob = self.model(**batch)["y_prob"].numpy()
        np.testing.assert_array_equal(out["y_predset"].numpy(), (1.0 - y_prob) <= predictor.threshold_)

    def test_mondrian_calibrates_within_each_class_and_uses_the_predicted_class(self):
        weights = np.random.default_rng(2).random(120) + 0.1
        predictor = KMMCP(self.model, alpha=0.2, mondrian=True)
        predictor.calibrate(self.cal, cal_weights=weights)
        for c in range(3):
            mask = self.labels == c
            self.assertEqual(
                predictor.threshold_[c], weighted_quantile(self.scores[mask], weights[mask], 0.8)
            )
        batch = next(iter(get_dataloader(self.test, 30, shuffle=False)))
        with torch.no_grad():
            out = predictor.eval()(**batch)
            y_prob = self.model(**batch)["y_prob"].numpy()
        expected = (1.0 - y_prob) <= predictor.threshold_[y_prob.argmax(1)][:, None]
        np.testing.assert_array_equal(out["y_predset"].numpy(), expected)

    def test_calibrating_from_embeddings_runs_kmm_with_the_papers_settings(self):
        predictor = KMMCP(self.model, alpha=0.2, permutations=10, random_state=0)
        predictor.calibrate(self.cal, cal_embeddings=self.cal_emb, test_embeddings=self.test_emb)
        expected, bandwidth = kmm_cp_weights(
            self.cal_emb, self.test_emb, permutations=10, random_state=0
        )
        np.testing.assert_allclose(predictor.weights_, expected)
        self.assertEqual(predictor.bandwidth_, bandwidth)
        self.assertLessEqual(float(predictor.weights_.max()), 30.0 + 1e-9)

    def test_selective_calibration_marks_the_kept_test_points(self):
        test_emb = np.concatenate([self.cal_emb[:10], self.cal_emb[:5] + 50.0])
        predictor = KMMCP(self.model, alpha=0.2, selective=True, permutations=10, random_state=0)
        predictor.calibrate(self.cal, cal_embeddings=self.cal_emb, test_embeddings=test_emb)
        self.assertEqual(predictor.selected_.shape, (len(test_emb),))
        self.assertEqual(predictor.selected_.dtype, bool)
        self.assertFalse(predictor.selected_[10:].any())  # far from every calibration point
        data = prepare_numpy_dataset(self.model, self.cal, ["y_prob", "y_true"])
        scores = 1.0 - data["y_prob"][np.arange(len(self.cal_emb)), data["y_true"].astype(int)]
        self.assertEqual(predictor.threshold_, weighted_quantile(scores, predictor.weights_, 0.8))

        again = KMMCP(self.model, alpha=0.2, selective=True)
        again.calibrate(self.cal, cal_weights=predictor.weights_, selected=predictor.selected_)
        self.assertEqual(again.threshold_, predictor.threshold_)
        np.testing.assert_array_equal(again.selected_, predictor.selected_)
        with self.assertRaisesRegex(ValueError, "selected"):
            again.calibrate(self.cal, cal_weights=predictor.weights_)

    def test_the_model_is_frozen_in_eval_mode_and_stays_on_its_device(self):
        self.model.train()
        predictor = KMMCP(self.model, alpha=0.2, permutations=10, random_state=0)
        self.assertFalse(self.model.training)
        self.assertFalse(any(p.requires_grad for p in self.model.parameters()))
        with mock.patch(
            "pyhealth.calib.predictionset.covariate.kmm_cp.extract_embeddings", return_value=self.cal_emb
        ) as extract:
            predictor.calibrate(self.cal, test_dataset=self.cal)
        self.assertEqual([c.kwargs["device"] for c in extract.call_args_list], [self.model.device] * 2)

    def test_inputs_and_order_of_calls_are_checked(self):
        for bad in (0.0, 1.0, True):
            with self.assertRaises(ValueError):
                KMMCP(self.model, alpha=bad)
        with self.assertRaises(ValueError):
            KMMCP(self.model, weight_bound=0.0)
        with self.assertRaises(ValueError):
            KMMCP(self.model).calibrate(self.cal, cal_embeddings=self.cal_emb)
        with self.assertRaises(ValueError):
            KMMCP(self.model).calibrate(self.cal, cal_weights=np.ones(5))
        batch = next(iter(get_dataloader(self.test, 4)))
        with self.assertRaises(RuntimeError):
            KMMCP(self.model).eval()(**batch)


class TestSelectiveKMM(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.cal = rng.normal(0, 1, (150, 2))
        self.test = np.concatenate([rng.normal(0.3, 1, (45, 2)), rng.normal(9, 0.5, (15, 2))])

    def test_solution_satisfies_every_constraint(self):
        from pyhealth.calib.predictionset.covariate import skmm_weights

        weights, scores = skmm_weights(self.cal, self.test, B=30.0, tau=0.6, eps=0.1)
        self.assertGreaterEqual(weights.min(), 0.0)
        self.assertLessEqual(weights.max(), 30.0 + 1e-9)
        self.assertGreaterEqual(scores.min(), -1e-9)
        self.assertLessEqual(scores.max(), 1.0 + 1e-9)
        self.assertGreaterEqual(scores.mean(), 0.6 - 1e-6)
        self.assertLessEqual(abs(weights.mean() - scores.mean()), 0.1 + 1e-6)

    def test_solution_is_as_good_as_a_general_solver(self):
        from scipy.optimize import minimize

        from pyhealth.calib.predictionset.covariate import skmm_weights

        rng = np.random.default_rng(1)
        cal = rng.normal(0, 1, (12, 2))
        test = np.concatenate([rng.normal(0.5, 1, (5, 2)), rng.normal(6, 0.5, (5, 2))])
        n, m, bandwidth = len(cal), len(test), 1.5
        points = np.concatenate([cal, test])
        kernel = np.exp(-((points[:, None] - points[None]) ** 2).sum(-1) / (2 * bandwidth**2))

        def objective(v):  # the squared norm of equation 7, v = (w, a)
            signed = np.concatenate([v[:n] / n, -v[n:] / m])
            return signed @ kernel @ signed

        for tau, eps in ((0.3, 0.2), (0.9, 0.05)):  # the minimum-kept constraint is slack, then binding
            w, a = skmm_weights(cal, test, bandwidth=bandwidth, B=4.0, tau=tau, eps=eps, max_iter=50000, tol=1e-11)
            constraints = [
                {"type": "ineq", "fun": lambda v, tau=tau: v[n:].mean() - tau},
                {"type": "ineq", "fun": lambda v, eps=eps: eps - (v[:n].mean() - v[n:].mean())},
                {"type": "ineq", "fun": lambda v, eps=eps: eps + (v[:n].mean() - v[n:].mean())},
            ]
            reference = minimize(
                objective, np.ones(n + m), bounds=[(0, 4.0)] * n + [(0, 1)] * m,
                constraints=constraints, method="SLSQP", options={"ftol": 1e-14, "maxiter": 2000},
            )
            self.assertTrue(reference.success, reference.message)
            self.assertGreaterEqual(a.mean(), tau - 1e-6)
            self.assertLessEqual(abs(w.mean() - a.mean()), eps + 1e-6)
            self.assertLessEqual(objective(np.concatenate([w, a])), reference.fun + 1e-6)

    def test_points_far_from_the_calibration_data_are_dropped(self):
        from pyhealth.calib.predictionset.covariate import skmm_cp_weights

        weights, bandwidth, kept = skmm_cp_weights(self.cal, self.test, random_state=0)
        self.assertGreater(kept[:45].mean(), 0.8)
        self.assertLess(kept[45:].mean(), 0.2)
        # the refit matches the kept points only, with the same bandwidth
        from pyhealth.calib.predictionset.covariate import kmm_weights

        np.testing.assert_allclose(
            weights,
            kmm_weights(self.cal, self.test[kept], bandwidth=bandwidth, B=30.0),
        )

    def test_nothing_kept_gives_zero_weights(self):
        from pyhealth.calib.predictionset.covariate import skmm_cp_weights

        weights, _, kept = skmm_cp_weights(
            self.cal, self.test, random_state=0, keep_threshold=1.01
        )
        self.assertFalse(kept.any())
        self.assertFalse(weights.any())

    def test_bad_tau_raises(self):
        from pyhealth.calib.predictionset.covariate import skmm_weights

        with self.assertRaises(ValueError):
            skmm_weights(self.cal, self.test, tau=0.0)


class TestBinary(unittest.TestCase):
    """A binary model's sets have the two classes; its own outputs come back unchanged."""

    def setUp(self):
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        samples = [
            {"patient_id": f"p{i}", "x": (rng.normal(size=4) + 2 * (i % 2)).tolist(), "label": i % 2}
            for i in range(240)
        ]
        dataset = create_sample_dataset(samples, {"x": "tensor"}, {"label": "binary"}, in_memory=True)
        self.calibration, self.test = dataset.subset(range(120)), dataset.subset(range(120, 240))
        self.model = MLP(dataset=dataset).eval()
        self.batch = next(iter(get_dataloader(self.test, batch_size=120)))

    def test_sets_cover_both_classes_and_keep_the_models_own_outputs(self):
        with torch.no_grad():
            own = self.model(**self.batch)
        predictor = KMMCP(self.model, alpha=0.1, random_state=0)
        predictor.calibrate(self.calibration, test_dataset=self.test)
        with torch.no_grad():
            out = predictor(**self.batch)
        self.assertEqual(tuple(out["y_predset"].shape), (120, 2))
        torch.testing.assert_close(out["y_prob"], own["y_prob"])
        torch.testing.assert_close(out["y_true"], own["y_true"])
        covered = out["y_predset"][torch.arange(120), own["y_true"].reshape(-1).long()]
        self.assertGreaterEqual(covered.float().mean().item(), 0.75)

    def test_per_class_and_selective_calibration_take_a_binary_model(self):
        for settings in ({"mondrian": True}, {"selective": True}):
            with self.subTest(**settings):
                predictor = KMMCP(self.model, alpha=0.1, random_state=0, **settings)
                predictor.calibrate(self.calibration, test_dataset=self.test)
                with torch.no_grad():
                    out = predictor(**self.batch)
                self.assertEqual(tuple(out["y_predset"].shape), (120, 2))
                if predictor.mondrian:
                    # Algorithm 2: every label is compared with the predicted class's quantile
                    both = torch.cat([1 - out["y_prob"], out["y_prob"]], dim=1).numpy()
                    quantile = predictor.threshold_[both.argmax(axis=1)][:, None]
                    np.testing.assert_array_equal(out["y_predset"].numpy(), 1.0 - both <= quantile)
                else:
                    covered = out["y_predset"][torch.arange(120), out["y_true"].reshape(-1).long()]
                    self.assertGreaterEqual(covered.float().mean().item(), 0.75)


if __name__ == "__main__":
    unittest.main()
