"""The quantile tree behind FavMac against brute force, and FavMac's slower greedy path."""

import math
import unittest

import numpy as np

from pyhealth.calib.predictionset.favmac import AdditiveSetFunction
from pyhealth.calib.predictionset.favmac.core import FavMac_GreedyRatio
from pyhealth.calib.predictionset.favmac.quantiletree import QuantileTree


def brute(weights, target, prev):
    """The first value whose cumulative weight exceeds ``target`` (or the value before it)."""
    values = sorted(weights)
    if target >= sum(weights.values()):
        return values[-1]
    total, last = 0, -math.inf
    for value in values:
        total += weights[value]
        if total > max(target, 0):
            return last if prev else value
        last = value


class TestQuantileTree(unittest.TestCase):
    def check(self, tree, weights):
        total = sum(weights.values())
        for target in [-1, 0, 0.5, 1, total / 3, total / 2, total - 1, total - 0.5, total, total + 3]:
            for prev in (True, False):
                self.assertEqual(tree.query_cumu_weight(target, prev=prev), brute(weights, target, prev), (target, prev))
        for value in list(weights)[:10] + [-1.0, 1000.0]:
            self.assertEqual(tree.query_sum(value), sum(w for v, w in weights.items() if v < value))
            self.assertEqual(tree.query_sum(value, inclusive=True), sum(w for v, w in weights.items() if v <= value))

    def test_insert_and_delete_keep_the_tree_balanced_and_correct(self):
        for seed in range(8):
            rng = np.random.default_rng(seed)
            tree, weights = QuantileTree(debug=True), {}  # debug checks the red-black invariants after every change
            for _ in range(120):
                value, weight = float(rng.integers(0, 60)), int(rng.integers(1, 4))
                tree.insert(value, weight)
                weights[value] = weights.get(value, 0) + weight
            self.check(tree, weights)
            for value in rng.permutation(sorted(weights))[:-3]:
                value = float(value)
                if weights[value] > 1:
                    tree.delete(value, 1)  # part of a node's weight
                    weights[value] -= 1
                tree.delete(value, weights.pop(value))
                self.check(tree, weights)

    def test_search_order_and_bad_deletes(self):
        tree = QuantileTree(debug=True)
        for value in (5.0, 2.0, 8.0, 1.0, 3.0):
            tree.insert(value)
        ordered, node = [], tree.minimum(tree.root)
        while node != tree.nil:
            ordered.append(node.val)
            node = tree.successor(node)
        self.assertEqual(ordered, [1.0, 2.0, 3.0, 5.0, 8.0])
        backwards, node = [], tree.maximum(tree.root)
        while node != tree.nil:
            backwards.append(node.val)
            node = tree.predecessor(node)
        self.assertEqual(backwards, ordered[::-1])
        self.assertEqual(tree.searchTree(3.0).val, 3.0)
        with self.assertRaisesRegex(ValueError, "find"):
            tree.delete(4.0)
        with self.assertRaisesRegex(ValueError, "Too much"):
            tree.delete(3.0, 2)


class NonAdditive(AdditiveSetFunction):
    def is_additive(self):
        return False


def engine(proxy_cls=AdditiveSetFunction, util=None):
    weights = np.ones(5) / 5
    return FavMac_GreedyRatio(
        AdditiveSetFunction(weights, mode="cost"),
        util or AdditiveSetFunction(np.ones(5), mode="util"),
        proxy_cls(weights, mode="proxy"),
        target_cost=0.2,
    )


class TestGreedyPaths(unittest.TestCase):
    def test_the_search_path_gives_the_same_sequence_as_the_sort(self):
        pred = np.array([0.9, 0.2, 0.6, 0.4, 0.75])
        fast_sets, fast_proxies = engine()._greedy_sequence(pred)
        slow_sets, slow_proxies = engine(NonAdditive)._greedy_sequence(pred)
        np.testing.assert_array_equal(np.stack(slow_sets), np.stack(fast_sets))
        np.testing.assert_allclose(slow_proxies, fast_proxies)

    def test_a_failing_sort_falls_back_once_with_a_warning(self):
        class Broken(AdditiveSetFunction):
            def greedy_maximize_seq(self, **kwargs):
                raise RuntimeError("no")

        method = engine(util=Broken(np.ones(5), mode="util"))
        pred = np.array([0.9, 0.2, 0.6, 0.4, 0.75])
        with self.assertLogs("pyhealth.calib.predictionset.favmac.core", "WARNING"):
            sets, _ = method._greedy_sequence(pred)
        np.testing.assert_array_equal(np.stack(sets), np.stack(engine()._greedy_sequence(pred)[0]))

    def test_querying_another_target_leaves_the_engine_as_it_was(self):
        method = engine()
        rng = np.random.default_rng(0)
        for _ in range(50):
            method.update(rng.normal(size=5), (rng.uniform(size=5) < 0.4).astype(int))
        before = method.t
        self.assertLessEqual(method.query_threshold(0.05), method.query_threshold(0.6))
        self.assertEqual(method.target_cost, 0.2)
        self.assertEqual(method.query_threshold(), before)
        predset, _ = method(rng.normal(size=5), update=False)
        self.assertEqual(predset.shape, (5,))


if __name__ == "__main__":
    unittest.main()
