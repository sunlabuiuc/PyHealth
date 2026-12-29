"""RowStream: counter-based per-row randomness for randomized conformal scores."""

import unittest

import numpy as np

from pyhealth.calib.randomness import RowStream


class TestRowStream(unittest.TestCase):
    def test_draws_do_not_depend_on_batching(self):
        whole = RowStream(7).draw(1000, 4, "inf")
        stream = RowStream(7)
        pieces = np.vstack([stream.draw(k, 4, "inf") for k in (1, 9, 90, 400, 500)])
        np.testing.assert_array_equal(whole, pieces)

    def test_streams_seeds_and_reset(self):
        a = RowStream(7).draw(200, 3, "inf")
        self.assertFalse(np.array_equal(a, RowStream(7).draw(200, 3, "cal")))
        self.assertFalse(np.array_equal(a, RowStream(8).draw(200, 3, "inf")))
        stream = RowStream(7)
        stream.draw(50, 3, "inf")
        stream.reset("inf")
        np.testing.assert_array_equal(stream.draw(200, 3, "inf"), a)

    def test_draws_are_uniform(self):
        draws = RowStream(3).draw(20000, 4, "inf")
        self.assertTrue(0.0 <= draws.min() and draws.max() < 1.0)
        self.assertAlmostEqual(draws.mean(), 0.5, delta=0.01)
        self.assertAlmostEqual(draws.var(), 1 / 12, delta=0.003)
        self.assertLess(np.abs(np.corrcoef(draws.T) - np.eye(4)).max(), 0.03)

    def test_delegates_generator_methods_and_cal_reset_replays_them(self):
        stream = RowStream(3)
        first = stream.permutation(10)
        self.assertEqual(sorted(first.tolist()), list(range(10)))
        stream.reset("cal")
        np.testing.assert_array_equal(stream.permutation(10), first)

    def test_an_unknown_stream_is_rejected(self):
        with self.assertRaises(ValueError):
            RowStream(1).draw(3, 2, "other")


if __name__ == "__main__":
    unittest.main()
