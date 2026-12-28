"""Top-k score (Angelopoulos et al. 2021): only the rank of a class counts.

    S(x, k) = rank(x, k) - 1 + U

Checked against ranks computed one by one, against the paper's top-k* sets when
randomization is off, against finite-sample coverage, and through every
predictor that takes ``score_type``.
"""

import unittest

import numpy as np
import torch

from pyhealth.calib.predictionset import (
    LABEL,
    RC3P,
    BaseConformal,
    ClusterLabel,
    CovariateLabel,
    GroupConditionalConformal,
    LabelShift,
    NeighborhoodLabel,
)
from pyhealth.calib.predictionset.scores import (
    SUPPORTED_SCORE_TYPES,
    all_class_conformity_scores,
    all_class_nc_scores,
    true_class_nc_scores,
)
from pyhealth.datasets import get_dataloader

K = 6
ALPHA = 0.2


def _probabilities(rng, n, k=K):
    return rng.dirichlet(np.full(k, 0.6), size=n)


def _ranks(probabilities):
    return np.array(
        [[1 + sum(other > p for other in row) for p in row] for row in probabilities]
    )


def _quantile(scores, alpha):
    """The split-conformal threshold: the ceil((n+1)(1-alpha))-th smallest score."""
    return np.sort(scores)[int(np.ceil((len(scores) + 1) * (1 - alpha) - 1e-9)) - 1]


def _is_prefix_of_the_ranking(sets, probabilities):
    order = np.argsort(-probabilities, axis=1, kind="stable")
    along = np.take_along_axis(sets, order, axis=1)
    return bool(np.all(along[:, :-1] >= along[:, 1:]))


class _SoftmaxModel(torch.nn.Module):
    """Return known class probabilities instead of training a network."""

    mode = "multiclass"

    def __init__(self):
        super().__init__()
        self.register_buffer("_device", torch.empty(0))

    @property
    def device(self):
        return self._device.device

    def forward(self, p, label=None, embed=False):
        probabilities = torch.as_tensor(np.asarray(p), dtype=torch.float64)
        result = {"y_prob": probabilities.to(self.device)}
        if label is not None:
            result["y_true"] = torch.as_tensor(label, device=self.device).long()
        if embed:
            result["embed"] = result["y_prob"]
        return result


def _samples(seed, count):
    rng = np.random.default_rng(seed)
    probabilities = _probabilities(rng, count, 3)
    labels = [rng.choice(3, p=row) for row in probabilities]
    return [{"p": p.tolist(), "label": int(y)} for p, y in zip(probabilities, labels)]


class TestTopKScore(unittest.TestCase):
    def setUp(self):
        self.probabilities = _probabilities(np.random.default_rng(0), 200)

    def test_it_is_a_supported_score_type(self):
        self.assertIn("topk", SUPPORTED_SCORE_TYPES)

    def test_without_randomization_the_score_is_the_rank(self):
        scores = all_class_nc_scores(self.probabilities, "topk", randomize=False)
        np.testing.assert_array_equal(scores, _ranks(self.probabilities))

    def test_the_randomized_score_takes_one_draw_per_row(self):
        scores = all_class_nc_scores(
            self.probabilities, "topk", rng=np.random.default_rng(4)
        )
        u = scores - (_ranks(self.probabilities) - 1)
        self.assertTrue(np.all((u >= 0) & (u < 1)))
        np.testing.assert_allclose(u, np.repeat(u[:, :1], K, axis=1))
        self.assertGreater(u[:, 0].std(), 0.2)

    def test_only_the_order_of_the_probabilities_matters(self):
        cubed = self.probabilities**3
        cubed /= cubed.sum(1, keepdims=True)
        np.testing.assert_array_equal(
            all_class_nc_scores(
                self.probabilities, "topk", rng=np.random.default_rng(1)
            ),
            all_class_nc_scores(cubed, "topk", rng=np.random.default_rng(1)),
        )

    def test_tied_classes_are_ranked_in_random_order(self):
        tied = np.full((3000, 3), 1 / 3)
        scores = all_class_nc_scores(tied, "topk", rng=np.random.default_rng(3))
        first = np.bincount(scores.argmin(1), minlength=3) / 3000
        np.testing.assert_allclose(first, 1 / 3, atol=0.04)

    def test_conformity_is_one_minus_nonconformity(self):
        np.testing.assert_allclose(
            all_class_conformity_scores(
                self.probabilities, "topk", rng=np.random.default_rng(5)
            ),
            1.0
            - all_class_nc_scores(
                self.probabilities, "topk", rng=np.random.default_rng(5)
            ),
        )


class TestTopKSets(unittest.TestCase):
    def _simulate(self, randomize, trials=300, n=99):
        covered, spreads = [], []
        for trial in range(trials):
            rng = np.random.default_rng(trial)
            p = _probabilities(rng, n + 200)
            y = (rng.uniform(size=(n + 200, 1)) > p.cumsum(1)).sum(1).clip(0, K - 1)
            draws = np.random.default_rng(1000 + trial)
            calibration = true_class_nc_scores(
                p[:n], y[:n], "topk", rng=draws, randomize=randomize
            )
            threshold = _quantile(calibration, ALPHA)
            sets = (
                all_class_nc_scores(p[n:], "topk", rng=draws, randomize=randomize)
                <= threshold
            )
            covered.append(sets[np.arange(200), y[n:]].mean())
            sizes = sets.sum(1)
            spreads.append(sizes.max() - sizes.min())
        return float(np.mean(covered)), max(spreads)

    def test_unrandomized_sets_are_the_papers_top_k_star(self):
        rng = np.random.default_rng(1)
        p = _probabilities(rng, 100)
        y = rng.integers(0, K, 100)
        calibration = true_class_nc_scores(p, y, "topk", randomize=False)
        threshold = _quantile(calibration, ALPHA)
        need = int(np.ceil(101 * (1 - ALPHA)))
        k_star = next(k for k in range(1, K + 1) if (calibration <= k).sum() >= need)
        self.assertEqual(threshold, k_star)
        sets = all_class_nc_scores(p, "topk", randomize=False) <= threshold
        np.testing.assert_array_equal(sets, _ranks(p) <= k_star)

    def test_randomized_coverage_is_exact_and_sizes_differ_by_at_most_one(self):
        coverage, spread = self._simulate(randomize=True)
        self.assertAlmostEqual(coverage, 1 - ALPHA, delta=0.01)
        self.assertLessEqual(spread, 1)

    def test_unrandomized_coverage_is_conservative(self):
        coverage, spread = self._simulate(randomize=False)
        self.assertGreater(coverage, self._simulate(randomize=True)[0])
        self.assertEqual(spread, 0)


class TestEveryPredictorTakesTopK(unittest.TestCase):
    def _sets(self, method, score_type="topk"):
        calibration, test = _samples(1, 3000), _samples(2, 3000)
        embeddings = np.array([row["p"] for row in calibration])
        params = {"alpha": ALPHA, "score_type": score_type, "random_state": 7}
        if method is ClusterLabel:
            params["n_clusters"] = 3
        if method is NeighborhoodLabel:
            params.update(k_neighbors=200, lambda_L=1.0)
        predictor = method(_SoftmaxModel(), **params)
        if method is ClusterLabel:
            predictor.calibrate(
                calibration,
                train_embeddings=embeddings[:600],
                cal_embeddings=embeddings,
            )
        elif method is NeighborhoodLabel:
            predictor.calibrate(calibration, cal_embeddings=embeddings)
        elif method is CovariateLabel:
            predictor.calibrate(calibration, cal_weights=np.ones(len(calibration)))
        elif method is LabelShift:
            uniform = [1 / 3] * 3
            predictor.calibrate(
                calibration, target_label_dist=uniform, source_label_dist=uniform
            )
        else:
            predictor.calibrate(calibration)
        batch = next(iter(get_dataloader(test, batch_size=len(test), shuffle=False)))
        with torch.no_grad():
            sets = predictor(**batch)["y_predset"].numpy().astype(bool)
        truth = np.array([row["label"] for row in test])
        probabilities = np.array([row["p"] for row in test])
        return sets, truth, probabilities

    def test_coverage_is_kept_and_sets_follow_the_ranking(self):
        methods = [
            BaseConformal,
            LABEL,
            ClusterLabel,
            CovariateLabel,
            NeighborhoodLabel,
            RC3P,
            LabelShift,
        ]
        for method in methods:
            with self.subTest(method=method.__name__):
                sets, truth, probabilities = self._sets(method)
                coverage = sets[np.arange(len(truth)), truth].mean()
                self.assertGreaterEqual(coverage, 1 - ALPHA - 0.04)
                self.assertLessEqual(coverage, 1 - ALPHA + 0.1)
                self.assertTrue(_is_prefix_of_the_ranking(sets, probabilities))
                threshold_sets = self._sets(method, "threshold")[0]
                self.assertTrue((sets != threshold_sets).any())

    def test_group_conditional_covers_every_group(self):
        calibration, test = _samples(1, 3000), _samples(2, 3000)
        groups = np.array(["A", "B", "C"])[np.arange(3000) % 3]
        predictor = GroupConditionalConformal(
            _SoftmaxModel(), alpha=ALPHA, score_type="topk", random_state=7
        )
        predictor.calibrate(
            scores=np.array([row["p"] for row in calibration]),
            labels=np.array([row["label"] for row in calibration]),
            groups=groups,
        )
        probabilities = np.array([row["p"] for row in test])
        with torch.no_grad():
            out = predictor(y_prob=torch.tensor(probabilities), subgroup=list(groups))
        sets = out["y_predset"].numpy().astype(bool)
        covered = sets[np.arange(3000), [row["label"] for row in test]]
        for group in ("A", "B", "C"):
            self.assertGreaterEqual(covered[groups == group].mean(), 1 - ALPHA - 0.05)
        self.assertTrue(_is_prefix_of_the_ranking(sets, probabilities))


if __name__ == "__main__":
    unittest.main()
