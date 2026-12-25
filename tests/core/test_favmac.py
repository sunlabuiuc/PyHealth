"""FavMac: additive set functions, greedy ordering, float-safe cost comparisons, cost control."""

import unittest
from unittest import mock

import numpy as np
import torch

from pyhealth.calib.predictionset import FavMac
from pyhealth.calib.predictionset.favmac import AdditiveSetFunction
from pyhealth.calib.predictionset.favmac.core import FavMac_GreedyRatio


class MultilabelModel(torch.nn.Module):
    """Passes logits straight through, so tests control the predicted probabilities."""

    mode = "multilabel"

    def __init__(self):
        super().__init__()
        self.device = torch.device("cpu")
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, **kwargs):
        x = kwargs["x"].float()
        return {"logit": x, "y_prob": torch.sigmoid(x)}


class Data:
    def __init__(self, logits, labels):
        self.logits, self.labels = logits, labels


def fake_prepare(model, dataset, keys, **kwargs):
    return {"logit": dataset.logits, "y_true": dataset.labels}


def draw(rng, n, k=10):
    mu = np.linspace(-2.2, 1.0, k)
    true_logit = mu + 1.5 * rng.normal(size=(n, k))
    labels = (rng.uniform(size=(n, k)) < 1 / (1 + np.exp(-true_logit))).astype(int)
    return true_logit + 0.8 * rng.normal(size=(n, k)), labels


def engine(k, target, delta=None):
    w = np.ones(k) / k
    return FavMac_GreedyRatio(
        AdditiveSetFunction(w, mode="cost"),
        AdditiveSetFunction(np.ones(k), mode="util"),
        AdditiveSetFunction(w, mode="proxy"),
        target_cost=target / k,
        delta=delta,
        C_max=1.0,
    )


def predict_sets(target, delta, seed, n_cal=300, n_test=400, k=10):
    rng = np.random.default_rng(seed)
    zc, yc = draw(rng, n_cal, k)
    zt, yt = draw(rng, n_test, k)
    with mock.patch("pyhealth.calib.predictionset.favmac.prepare_numpy_dataset", fake_prepare):
        model = FavMac(MultilabelModel(), target_cost=target, delta=delta)
        model.calibrate(Data(zc, yc))
    out = model(x=torch.tensor(zt, dtype=torch.float32))["y_predset"].numpy().astype(int)
    return out, yt


class TestAdditiveSetFunction(unittest.TestCase):
    def test_cost_counts_weighted_false_positives(self):
        f = AdditiveSetFunction(np.array([1.0, 2.0, 3.0]), mode="cost")
        self.assertEqual(f(np.array([1, 1, 1]), np.array([1, 0, 0])), 5.0)
        self.assertEqual(f(np.array([0, 1, 0]), np.array([0, 1, 0])), 0.0)

    def test_value_counts_weighted_true_positives(self):
        f = AdditiveSetFunction(np.array([1.0, 2.0, 3.0]), mode="util")
        self.assertEqual(f(np.array([1, 1, 1]), Y=np.array([1, 0, 1])), 4.0)

    def test_proxy_is_the_expected_cost(self):
        f = AdditiveSetFunction(np.array([1.0, 1.0]), mode="proxy")
        self.assertAlmostEqual(f(np.array([1, 1]), pred=np.array([0.9, 0.2])), 0.1 + 0.8)


class TestGreedy(unittest.TestCase):
    def test_labels_are_added_by_value_per_expected_cost(self):
        sets, _ = engine(3, 1.0)._greedy_sequence(np.array([0.9, 0.2, 0.6]))
        self.assertEqual([s.tolist() for s in sets], [[0, 0, 0], [1, 0, 0], [1, 0, 1], [1, 1, 1]])


class TestFloatSafeCosts(unittest.TestCase):
    def test_a_cost_equal_to_the_target_is_not_a_violation(self):
        for k, c in ((10, 3), (10, 6), (10, 7), (5, 3), (20, 3), (13, 7)):
            with self.subTest(k=k, c=c):
                fm = engine(k, float(c), delta=0.2)
                # a set with exactly c false positives: the first c labels are negatives
                labels = np.array([0] * c + [1] * (k - c))
                costs = [fm.cost_fn(np.concatenate([np.ones(i), np.zeros(k - i)]), labels) for i in range(k + 1)]
                proxies = list(np.linspace(0.0, 1.0, k + 1))
                fm._add_sample(None, (costs, proxies))
                # costs rise to exactly c/K and never above it, so the target is never exceeded
                self.assertEqual(fm._queue[-1], np.inf)

    def test_one_more_false_positive_than_the_target_is_a_violation(self):
        k, c = 10, 3
        fm = engine(k, float(c), delta=0.2)
        labels = np.array([0] * (c + 1) + [1] * (k - c - 1))
        costs = [fm.cost_fn(np.concatenate([np.ones(i), np.zeros(k - i)]), labels) for i in range(k + 1)]
        fm._add_sample(None, (costs, list(np.linspace(0.0, 1.0, k + 1))))
        self.assertTrue(np.isfinite(fm._queue[-1]))

    def test_a_sample_with_no_positive_labels_does_not_trip_the_cost_bound(self):
        for k in (20, 21, 45, 47, 52, 58):
            with self.subTest(k=k):
                fm = engine(k, 2.0)
                fm.update(np.zeros(k), np.zeros(k, dtype=int))  # all negatives: full set costs sum(1/k) = 1

    def test_the_violation_threshold_follows_the_target_cost(self):
        out2, y = predict_sets(2.0, 0.2, seed=3)
        out3, _ = predict_sets(3.0, 0.2, seed=3)
        self.assertGreater(out3.sum(), out2.sum())  # a larger allowed cost admits larger sets


class TestThresholdsMatchThePaper(unittest.TestCase):
    """The finite-sample corrections (Eq. 18 and Algorithm 5), checked against a brute-force reading."""

    def test_expectation_threshold_is_the_largest_t_meeting_the_bound(self):
        rng = np.random.default_rng(0)
        n, k = 30, 4
        target = 0.25  # normalized target cost; C_max = 1
        fm = FavMac_GreedyRatio(
            AdditiveSetFunction(np.ones(k) / k, mode="cost"),
            AdditiveSetFunction(np.ones(k), mode="util"),
            AdditiveSetFunction(np.ones(k) / k, mode="proxy"),
            target_cost=target, delta=None, C_max=1.0,
        )
        steps = []
        for _ in range(n):
            proxies = np.sort(rng.uniform(0.05, 1.0, size=k))
            costs = np.cumsum(rng.choice([0.0, 0.25], size=k, p=[0.5, 0.5]))
            steps.append((np.concatenate([[0.0], costs]), np.concatenate([[0.0], proxies])))
            fm._add_sample(None, (steps[-1][0], steps[-1][1]))
        fm.t = fm._query_threshold()

        def total_cost(t):  # sum_i C+(t, Z_i): cost of the largest set whose proxy is below t
            return sum(c[np.searchsorted(p, t, side="left") - 1] for c, p in steps)

        candidates = sorted({v for _, p in steps for v in p[1:]})
        feasible = [t for t in candidates if (1.0 + total_cost(t)) / (n + 1) <= target + 1e-12]
        self.assertAlmostEqual(fm.t, max(feasible), places=12)

    def test_violation_threshold_leaves_room_for_the_test_point(self):
        n, delta = 10, 0.3
        fm = engine(4, 1.0, delta=delta)
        critical = [0.11, 0.23, 0.31, 0.47, 0.52, 0.64, 0.71, 0.83, 0.9, 0.95]
        for v in critical:
            fm.quantiletree.insert(v, 1)
            fm._queue.append(v)
        fm.t = fm._query_threshold()
        # at most delta*(n+1) - 1 = 2.3 calibration points may lie strictly below the threshold
        self.assertEqual(fm.t, critical[int(np.floor(delta * (n + 1) - 1))])


class TestCostControl(unittest.TestCase):
    TRIALS = 30

    def mean_fp(self, target, delta):
        fps, viol = [], []
        for seed in range(self.TRIALS):
            out, y = predict_sets(target, delta, seed=100 + seed)
            fp = (out * (1 - y)).sum(1)
            fps.append(fp.mean())
            viol.append((fp > target).mean())
        return np.mean(fps), np.std(fps, ddof=1) / np.sqrt(len(fps)), np.mean(viol)

    def test_expected_false_positives_stay_at_the_target_and_use_it(self):
        for target in (1.0, 2.0):
            with self.subTest(target=target):
                mean, se, _ = self.mean_fp(target, None)
                self.assertLessEqual(mean, target + 3 * se)
                self.assertGreater(mean, target - 0.35)  # tight, not trivially conservative

    def test_violation_probability_stays_below_delta(self):
        mean, se, viol = self.mean_fp(2.0, 0.2)
        self.assertLessEqual(viol, 0.2 + 0.03)

    def test_prediction_sets_are_boolean_masks_over_the_labels(self):
        out, y = predict_sets(2.0, None, seed=1, n_test=50)
        self.assertEqual(out.shape, y.shape)
        self.assertTrue(set(np.unique(out)) <= {0, 1})


class TestArguments(unittest.TestCase):
    def test_non_multilabel_model_is_refused(self):
        class Multiclass(MultilabelModel):
            mode = "multiclass"
        with self.assertRaises(NotImplementedError):
            FavMac(Multiclass(), target_cost=1.0)

    def test_target_cost_must_be_positive(self):
        with self.assertRaises(ValueError):
            FavMac(MultilabelModel(), target_cost=0.0)

    def test_delta_must_be_a_probability(self):
        for delta in (0.0, 1.0, -0.1, 1.5):
            with self.assertRaises(ValueError, msg=delta):
                FavMac(MultilabelModel(), target_cost=1.0, delta=delta)

    def test_target_cost_cannot_exceed_the_maximum_cost(self):
        rng = np.random.default_rng(0)
        z, y = draw(rng, 50, k=4)
        with mock.patch("pyhealth.calib.predictionset.favmac.prepare_numpy_dataset", fake_prepare):
            with self.assertRaisesRegex(ValueError, "maximum"):
                FavMac(MultilabelModel(), target_cost=5.0).calibrate(Data(z, y))


if __name__ == "__main__":
    unittest.main()
