import unittest
from datetime import datetime, timedelta

import numpy as np
import torch

from pyhealth.processors import (
    TemporalTimeseriesProcessor,
    TensorProcessor,
    TimeseriesProcessor,
)
from pyhealth.processors.utils import fit_normalization, grid_steps, sample_on_grid

T0 = datetime(2020, 1, 1)
NAN = float("nan")


def _series(values):
    return ([T0 + timedelta(hours=h) for h in range(len(values))], values)


class TestFitNormalization(unittest.TestCase):
    def test_zscore_matches_numpy_across_chunks(self):
        rng = np.random.default_rng(0)
        data = rng.normal(5.0, 2.0, size=(100, 3))
        data[rng.random(data.shape) < 0.3] = np.nan
        center, scale = fit_normalization(np.array_split(data, 7), "zscore")
        np.testing.assert_allclose(center, np.nanmean(data, axis=0))
        np.testing.assert_allclose(scale, np.nanstd(data, axis=0))

    def test_minmax(self):
        data = np.array([[1.0, NAN], [3.0, 2.0], [NAN, 6.0]])
        center, scale = fit_normalization([data[:1], data[1:]], "minmax")
        self.assertEqual(center, [1.0, 2.0])
        self.assertEqual(scale, [2.0, 4.0])

    def test_constant_and_unobserved_features_get_unit_scale(self):
        data = np.array([[4.0, NAN], [4.0, NAN]])
        center, scale = fit_normalization([data], "zscore")
        self.assertEqual(center, [4.0, 0.0])
        self.assertEqual(scale, [1.0, 1.0])

    def test_unknown_method(self):
        with self.assertRaises(ValueError):
            fit_normalization([np.zeros((1, 1))], "robust")


class TestGrid(unittest.TestCase):
    def test_grid_steps_floor_timestamps(self):
        times = [T0, T0 + timedelta(minutes=59), T0 + timedelta(minutes=61)]
        self.assertEqual(grid_steps(times, timedelta(hours=1)).tolist(), [0, 0, 1])

    def test_sample_on_grid_keeps_the_last_value_of_a_step(self):
        times = [T0, T0 + timedelta(minutes=30), T0 + timedelta(hours=2)]
        out = sample_on_grid(times, [1.0, 2.0, 3.0], timedelta(hours=1))
        np.testing.assert_array_equal(out[:, 0], [2.0, NAN, 3.0])

    def test_sample_on_grid_keeps_each_features_last_observed_value(self):
        # Rows in one step that are each missing some features, as from
        # pivoting lab events by chart time: no row may erase an earlier
        # observed value of another feature in the same step.
        times = [T0, T0 + timedelta(minutes=10), T0 + timedelta(minutes=45)]
        values = [[139.0, 4.1, 110.0], [141.0, 4.5, NAN], [NAN, NAN, 180.0]]
        out = sample_on_grid(times, values, timedelta(hours=1))
        np.testing.assert_array_equal(out, [[141.0, 4.5, 180.0]])

    def test_timeseries_processor_does_not_mark_observed_values_missing(self):
        times = [T0, T0 + timedelta(minutes=45), T0 + timedelta(hours=1)]
        values = np.array([[140.0, NAN], [NAN, 4.0], [NAN, NAN]])
        p = TimeseriesProcessor(missing_indicators=True)
        p.fit([{"x": (times, values)}], "x")
        out = p.process((times, values)).numpy()
        np.testing.assert_array_equal(out[0], [140.0, 4.0, 0.0, 0.0])
        np.testing.assert_array_equal(out[1], [140.0, 4.0, 1.0, 1.0])

    def test_temporal_timeseries_processor_uses_the_shared_grid(self):
        value = ([T0, T0 + timedelta(hours=2)], np.array([[1.0], [3.0]]))
        p = TemporalTimeseriesProcessor()
        p.fit([{"x": value}], "x")
        out = p.process(value)
        np.testing.assert_array_equal(out["value"].numpy()[:, 0], [1.0, 1.0, 3.0])
        np.testing.assert_array_equal(out["time"].numpy(), [0.0, 1.0, 2.0])


class TestTemporalTimeseriesProcessorUnsorted(unittest.TestCase):
    """Temporal time series retain every row when input timestamps are unsorted."""

    HOURS = (2, 0, 1)
    ROWS = ([3.0, NAN], [1.0, 10.0], [NAN, 20.0])

    def _value(self, order, as_array=False):
        times = [T0 + timedelta(hours=self.HOURS[i]) for i in order]
        values = [self.ROWS[i] for i in order]
        if as_array:
            return times, np.asarray(values)
        return times, values

    def test_process_matches_chronologically_sorted_input(self):
        p = TemporalTimeseriesProcessor()
        expected = p.process(self._value((1, 2, 0)))
        actual = p.process(self._value((0, 1, 2)))

        self.assertEqual(tuple(actual["value"].shape), (3, 2))
        torch.testing.assert_close(actual["value"], expected["value"])
        torch.testing.assert_close(
            actual["time"], torch.tensor([0.0, 1.0, 2.0])
        )

    def test_one_dimensional_values_are_sorted_with_timestamps(self):
        times = [T0 + timedelta(hours=h) for h in (2, 0, 1)]
        out = TemporalTimeseriesProcessor().process((times, [3.0, 1.0, 2.0]))

        self.assertEqual(out["value"][:, 0].tolist(), [1.0, 2.0, 3.0])
        self.assertEqual(out["time"].tolist(), [0.0, 1.0, 2.0])

    def test_equal_timestamps_keep_their_input_order(self):
        times = [T0 + timedelta(hours=h) for h in (1, 0, 1, 0)]
        out = TemporalTimeseriesProcessor().process(
            (times, [4.0, 9.0, 3.0, 2.0])
        )

        self.assertEqual(out["value"][:, 0].tolist(), [2.0, 3.0])
        self.assertEqual(out["time"].tolist(), [0.0, 1.0])

    def test_inputs_are_not_mutated(self):
        times, values = self._value((0, 1, 2), as_array=True)
        times_before = list(times)
        values_before = values.copy()

        TemporalTimeseriesProcessor().process((times, values))

        self.assertEqual(times, times_before)
        np.testing.assert_array_equal(values, values_before)


class TestTimeseriesProcessorOptions(unittest.TestCase):
    def test_defaults_are_unchanged(self):
        p = TimeseriesProcessor()
        value = _series([[NAN, 1.0], [2.0, NAN]])
        p.fit([{"x": value}], "x")
        self.assertFalse(p.learns_statistics)
        self.assertEqual(p.size(), 2)
        np.testing.assert_array_equal(
            p.process(value).numpy(), [[0.0, 1.0], [2.0, 1.0]]
        )

    def test_zscore_normalization_with_indicators(self):
        train = [{"x": _series([[1.0], [NAN], [3.0]])}, {"x": _series([[5.0]])}]
        p = TimeseriesProcessor(normalization="zscore", missing_indicators=True)
        p.fit(train, "x")
        self.assertTrue(p.learns_statistics)
        self.assertEqual(p.size(), 2)
        mean, std = 3.0, np.std([1.0, 3.0, 5.0])

        out = p.process(_series([[NAN], [5.0], [NAN]])).numpy()
        # Leading gap -> 0 (the training mean), then forward-filled.
        np.testing.assert_allclose(out[:, 0], [0.0, (5.0 - mean) / std, (5.0 - mean) / std])
        np.testing.assert_array_equal(out[:, 1], [1.0, 0.0, 1.0])

    def test_invalid_normalization(self):
        with self.assertRaises(ValueError):
            TimeseriesProcessor(normalization="robust")


class TestTimeseriesProcessorUnsorted(unittest.TestCase):
    """Readings in any order give the same result as sorted readings."""

    HOURS = (2, 0, 1)
    ROWS = ([3.0, NAN], [1.0, 10.0], [NAN, 20.0])

    def _value(self, order, as_array=False):
        times = [T0 + timedelta(hours=self.HOURS[i]) for i in order]
        values = [self.ROWS[i] for i in order]
        if as_array:
            return np.array(times, dtype="datetime64[us]"), np.array(values)
        return times, values

    def test_process_matches_sorted_input(self):
        for as_array in (False, True):
            with self.subTest(as_array=as_array):
                p = TimeseriesProcessor(missing_indicators=True)
                out = p.process(self._value((0, 1, 2), as_array))
                expected = p.process(self._value((1, 2, 0), as_array))
                self.assertEqual(out.shape, (3, 4))
                torch.testing.assert_close(out, expected)

    def test_one_dimensional_values(self):
        times = [T0 + timedelta(hours=h) for h in self.HOURS]
        out = TimeseriesProcessor().process((times, [3.0, 1.0, None]))
        self.assertEqual(out[:, 0].tolist(), [1.0, 1.0, 3.0])

    def test_equal_timestamps_keep_their_input_order(self):
        times = [T0 + timedelta(hours=h) for h in (1, 0, 1, 0)]
        out = TimeseriesProcessor().process((times, [4.0, 9.0, 3.0, 2.0]))
        self.assertEqual(out[:, 0].tolist(), [2.0, 3.0])

    def test_fit_statistics_match_sorted_input(self):
        for normalization in ("zscore", "minmax"):
            with self.subTest(normalization=normalization):
                p = TimeseriesProcessor(normalization=normalization)
                p.fit([{"x": self._value((0, 1, 2))}], "x")
                expected = TimeseriesProcessor(normalization=normalization)
                expected.fit([{"x": self._value((1, 2, 0))}], "x")
                self.assertEqual(p.center, expected.center)
                self.assertEqual(p.scale, expected.scale)

    def test_inputs_are_not_mutated(self):
        times, values = self._value((0, 1, 2), as_array=True)
        times_before, values_before = times.copy(), values.copy()
        p = TimeseriesProcessor(normalization="zscore")
        p.fit([{"x": (times, values)}], "x")
        out = p.process((times, values))
        self.assertEqual(out.shape, (3, 2))
        np.testing.assert_array_equal(times, times_before)
        np.testing.assert_array_equal(values, values_before)


class TestTensorProcessorOptions(unittest.TestCase):
    def test_defaults_are_unchanged(self):
        p = TensorProcessor()
        p.fit([{"x": [1.0, NAN]}], "x")
        self.assertFalse(p.learns_statistics)
        out = p.process([1.0, NAN])
        self.assertTrue(torch.isnan(out[1]))

    def test_normalization_indicators_and_zero_fill(self):
        train = [{"x": [1.0, 10.0]}, {"x": [3.0, NAN]}]
        p = TensorProcessor(
            normalization="zscore", missing_indicators=True, impute_strategy="zero"
        )
        p.fit(train, "x")
        self.assertEqual(p.size(), 4)
        out = p.process([NAN, 10.0])
        np.testing.assert_allclose(out.numpy(), [0.0, 0.0, 1.0, 0.0])
        out = p.process([3.0, NAN])
        np.testing.assert_allclose(out.numpy(), [1.0, 0.0, 0.0, 1.0])

    def test_scalar_shapes_match_dim(self):
        for kwargs, shape in (
            ({"normalization": "zscore"}, ()),
            ({"missing_indicators": True}, (2,)),
            ({"normalization": "zscore", "missing_indicators": True}, (2,)),
        ):
            p = TensorProcessor(**kwargs)
            p.fit([{"x": 1.0}, {"x": 3.0}], "x")
            out = p.process(2.0)
            self.assertEqual(tuple(out.shape), shape)
            self.assertEqual(p.dim(), (len(shape),))
            self.assertEqual(len(p.spatial()), len(shape))


class TestTensorProcessorShape(unittest.TestCase):
    """fit() records the input shape over every sample."""

    def _shape(self, *values, **kwargs):
        p = TensorProcessor(**kwargs)
        p.fit([{"x": value} for value in values], "x")
        return p

    def test_fixed_and_variable_first_axis(self):
        cases = (
            (([[1.0, 2.0, 3.0]], [[4.0, 5.0, 6.0]]), (1, 3)),
            (([[1.0, 2.0]], [[3.0, 4.0], [5.0, 6.0]]), (None, 2)),
            (([1.0], [2.0, 3.0]), (None,)),
            (([1.0, 2.0], [3.0, 4.0]), (2,)),
            ((1.0, 2.0), ()),
            ((torch.zeros(2, 3, 4), torch.zeros(5, 3, 4)), (None, 3, 4)),
        )
        for values, shape in cases:
            with self.subTest(shape=shape):
                self.assertEqual(self._shape(*values)._shape, shape)

    def test_other_axes_or_ranks_varying_give_no_shape(self):
        for values in (
            ([[1.0, 2.0]], [[1.0, 2.0, 3.0]]),
            ([1.0, 2.0], [[1.0, 2.0]]),
            (1.0, [1.0]),
        ):
            with self.subTest(values=values):
                p = self._shape(*values)
                self.assertIsNone(p._shape)
                self.assertEqual(p._n_dim, len(torch.tensor(values[0]).shape))

    def test_missing_values_are_skipped(self):
        p = TensorProcessor()
        p.fit([{"x": None}, {}, {"x": [1.0, 2.0]}], "x")
        self.assertEqual(p._shape, (2,))
        self.assertEqual((p._n_dim, p._feature_dim), (1, 2))
        p = TensorProcessor()
        p.fit([{"x": None}], "x")
        self.assertIsNone(p._shape)

    def test_first_sample_still_sets_n_dim_and_feature_dim(self):
        p = self._shape([[1.0, 2.0]], [[3.0, 4.0], [5.0, 6.0]], normalization="zscore")
        self.assertEqual((p._n_dim, p._feature_dim), (2, 2))
        np.testing.assert_allclose(p.center, [3.0, 4.0])

    def test_processors_pickled_before_fit_have_no_shape(self):
        p = self._shape([1.0])
        del p.__dict__["_shape"]
        self.assertIsNone(p._shape)


if __name__ == "__main__":
    unittest.main()
