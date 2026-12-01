import unittest

import numpy as np
import pandas as pd

from pyhealth.interpret.methods.uni_acs import UniACS


class TestUniACSScoring(unittest.TestCase):
    def setUp(self):
        self.explainer = UniACS()

    def test_grouped_age_points_at_cutoff(self):
        train = pd.DataFrame({"age": [40, 60]})
        effects = pd.DataFrame({"age": [-1, 1]})
        ranges = self.explainer.shap_to_phi(train, effects)
        assert ranges["upper"].iloc[0] == 50
        table = self.explainer.phi_to_scores(ranges)
        assert table.loc["age", "points"] == [0, 2]

        patients = pd.DataFrame({"age": [49, 50, 60]}, index=[8, 3, 4])
        expected = pd.Series(
            [0, 2, 2], index=patients.index, name="uniacs_score")
        pd.testing.assert_series_equal(
            self.explainer.score_patients(patients, table), expected)

    def test_sum_points_from_two_features(self):
        train = pd.DataFrame({"age": [40, 60], "lab": [1, 3]})
        effects = pd.DataFrame({"age": [-1, 1], "lab": [2, -2]})
        table = self.explainer.phi_to_scores(
            self.explainer.shap_to_phi(train, effects))
        # Global shift gives age points [1, 3] and lab points [4, 0].
        assert self.explainer.score_patients(train, table).tolist() == [5, 3]

    def test_score_patients_reads_grouped_ranges(self):
        # Supply the grouped table directly to isolate the scorer.
        table = pd.DataFrame(
            {"lower": [[float("-inf"), 50]], "points": [[0, 2]]},
            index=pd.Index(["age"], name="feature"),
        )
        patients = pd.DataFrame({"age": [49, 50, 51]}, index=[8, 3, 4])
        expected = pd.Series(
            [0, 2, 2], index=patients.index, name="uniacs_score")
        pd.testing.assert_series_equal(
            self.explainer.score_patients(patients, table), expected)

    def test_pyhealth_samples_use_training_imputer(self):
        from sklearn.impute import SimpleImputer

        train = pd.DataFrame({"lab": [3, 5], "age": [40, 60]})
        imputer = SimpleImputer().fit(train)
        table = pd.DataFrame({"feature": ["age", "age"], "lower": [float("-inf"), 50],
                              "points": [0, 2]})
        samples = [{"patient_id": "B", "features": [8, float("nan")]},
                   {"patient_id": "A", "features": [2, 49]}]
        actual = self.explainer.score_patients(samples, table, feature_names=train.columns,
                                               imputer=imputer)
        expected = pd.Series([2, 0], index=["B", "A"], name="uniacs_score")
        pd.testing.assert_series_equal(actual, expected)

    def test_probability_undoes_shift_for_each_feature(self):
        from scipy.special import expit

        ranges = pd.DataFrame({
            "feature": ["age", "age", "lab", "lab"],
            "lower": [float("-inf"), 50, float("-inf"), 4],
            "mean_shap": [-1., 1., 0., 2.],
        })
        table = self.explainer.phi_to_scores(ranges)
        totals = self.explainer.score_patients(
            pd.DataFrame({"age": [60], "lab": [3]}), table)
        lookup = self.explainer.calculate_probabilites(table, expected=-0.5)
        self.assertEqual(totals.iloc[0], 3)
        self.assertEqual(min(lookup), 1)
        self.assertAlmostEqual(lookup[3], expit(-0.5 + 1.0))

    def test_missing_value_requires_imputation(self):
        table = pd.DataFrame({"feature": ["age"], "lower": [
                             float("-inf")], "points": [2]})
        with self.assertRaisesRegex(ValueError, "Impute age"):
            self.explainer.score_patients(
                pd.DataFrame({"age": [float("nan")]}), table)

    def test_shap_to_phi_covers_gap_between_training_values(self):
        self.explainer.bins = 3
        train = pd.DataFrame({"feature_a": [0, 1, 2, 10, 20, 21]})
        effects = np.array([[-10], [-10], [1], [1], [-10], [-10]])

        ranges = self.explainer.shap_to_phi(train, effects)

        # A future value of 6 falls between the training values 2 and 10.
        matches = ranges.loc[(ranges["lower"] <= 6) & (6 < ranges["upper"])]
        self.assertEqual(len(matches), 1)
        self.assertTrue(
            np.isfinite(matches["mean_shap"].iloc[0]),
            "The range containing 6 must have a finite mean SHAP value.",
        )
        self.assertTrue(np.isfinite(ranges["mean_shap"]).all())
        self.assertEqual(ranges["n_train"].sum(), len(train))

    def test_calculate_odds_ratio(self):
        table = pd.DataFrame({
            "lower": [[-10, 10], [-100, 100]],
            "upper": [[15, 20], [150, 200]],
            "mean_shap": [[0.3, -0.1], [0.2, -0.2]]
        })
        table = table.set_index(pd.Index(["LOS", "age"]))
        expected_list = [('LOS<=20', 1.492), ('LOS>10', 1.0),
                         ('age<=200', 1.492), ('age>100', 1.0)]
        assert self.explainer.calculate_odds_ratio(table) == expected_list
