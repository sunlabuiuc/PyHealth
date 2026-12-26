"""Worst-slab coverage of prediction sets."""

import unittest

import numpy as np

from pyhealth.metrics.prediction_set import _worst_slab, worst_slab_coverage


def sets_from(covered):
    return np.stack([covered, ~covered], axis=1), np.zeros(len(covered), int)


class TestMetric(unittest.TestCase):
    def test_finds_an_under_covered_region(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(4000, 3))
        covered = np.where(x[:, 0] > 0.7, rng.random(4000) < 0.4, rng.random(4000) < 0.98)
        value = worst_slab_coverage(*sets_from(covered), x, delta=0.2)
        # about 24% of points have x0 > 0.7 (coverage 0.4), so a 20% slab can sit inside that region; marginal coverage is near 0.84
        self.assertLess(value, 0.65)
        self.assertGreater(value, 0.25)

    def test_stays_near_the_marginal_when_coverage_is_uniform(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(4000, 3))
        covered = rng.random(4000) < 0.9
        self.assertAlmostEqual(worst_slab_coverage(*sets_from(covered), x), 0.9, delta=0.04)

    def test_the_search_data_is_not_the_measurement_data(self):
        # noise only: searching and measuring on the same points would report far less
        rng = np.random.default_rng(2)
        x = rng.normal(size=(400, 20))
        values = []
        for seed in range(20):
            covered = np.random.default_rng(seed).random(400) < 0.8
            values.append(worst_slab_coverage(*sets_from(covered), x, seed=seed))
        self.assertAlmostEqual(np.nanmean(values), 0.8, delta=0.04)

    def test_slab_search_by_hand(self):
        z = np.arange(10.0)[:, None]
        covered = np.array([1, 1, 1, 0, 0, 1, 1, 1, 1, 0], float)
        direction, low, high = _worst_slab(z, covered, 0.2, 10)
        self.assertEqual((direction, low, high), (0, 3.0, 4.0))  # two points, none covered
        _, low, high = _worst_slab(z, covered, 0.5, 10)
        # of the slabs with at least five points, 3..9 is the worst: 4 of 7 covered
        self.assertEqual((low, high), (3.0, 9.0))
        # a second direction in reverse order finds the same set
        both = np.concatenate([np.zeros((10, 1)), -z], axis=1)
        direction, low, high = _worst_slab(both, covered, 0.2, 10)
        self.assertEqual((direction, low, high), (1, -4.0, -3.0))

    def test_a_slab_holds_every_point_tied_with_its_ends(self):
        z = np.repeat([0.0, 1.0, 2.0], [3, 3, 4])[:, None]
        covered = np.array([1, 1, 1, 0, 0, 1, 1, 1, 1, 1], float)
        # two uncovered points share the value 1 with a covered one: the slab is all three
        self.assertEqual(_worst_slab(z, covered, 0.2, 10), (0, 1.0, 1.0))
        # identical features: the only slab is everything
        x = np.zeros((200, 3))
        covered = np.arange(200) % 10 != 0
        self.assertAlmostEqual(worst_slab_coverage(*sets_from(covered), x), 0.9, delta=0.05)

    def test_seeded(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(300, 4))
        args = (*sets_from(rng.random(300) < 0.8), x)
        self.assertEqual(worst_slab_coverage(*args, seed=5), worst_slab_coverage(*args, seed=5))
        self.assertNotEqual(
            [worst_slab_coverage(*args, seed=s) for s in range(4)],
            [worst_slab_coverage(*args, seed=0)] * 4,
        )

    def test_empty_input_and_a_slab_without_held_out_points_give_nan(self):
        self.assertTrue(np.isnan(worst_slab_coverage(np.zeros((0, 2), bool), np.zeros(0, int), np.zeros((0, 3)))))
        # nothing covered and a slab of one point: no held-out point has that exact value
        x = np.random.default_rng(4).normal(size=(40, 1))
        self.assertTrue(np.isnan(worst_slab_coverage(*sets_from(np.zeros(40, bool)), x, delta=0.01)))

    def test_labels_and_masks_are_checked_like_the_other_metrics(self):
        sets, y = sets_from(np.ones(20, bool))
        x = np.zeros((20, 2))
        for labels in (y - 1, y + 2, y + 0.7, y.astype(float), y[:, None], y[:5]):
            with self.subTest(labels=labels[:2].tolist()), self.assertRaises(ValueError):
                worst_slab_coverage(sets, labels, x)
        for masks in (sets.astype(int) * 2, sets.astype(float) * 0.5, sets[:, 0]):
            with self.subTest(masks=masks.shape), self.assertRaises(ValueError):
                worst_slab_coverage(masks, y, x)

    def test_bad_input(self):
        sets, y = sets_from(np.ones(10, bool))
        x = np.zeros((10, 2))
        for kwargs in ({"delta": 0}, {"delta": 1.5}, {"search_fraction": 0}, {"search_fraction": 0.99},
                       {"n_directions": 0}, {"n_cuts": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                worst_slab_coverage(sets, y, x, **kwargs)
        with self.assertRaises(ValueError):
            worst_slab_coverage(sets, y, x[:5])
        with self.assertRaises(ValueError):
            worst_slab_coverage(sets, y, np.full((10, 2), np.nan))


if __name__ == "__main__":
    unittest.main()
