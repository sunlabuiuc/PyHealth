"""Work shared between runs, classifier covariate weights and per-class levels."""

import tempfile
import unittest
from pathlib import Path

from pyhealth.benchmarks.cpbench.adapters import ADAPTERS
from pyhealth.benchmarks.cpbench.shared.classification import per_class_alpha
from pyhealth.benchmarks.cpbench.shared.reuse import account, charge, once, patient_ids
from pyhealth.calib.predictionset import LABEL, CovariateLabel
from pyhealth.models import MLP
from tests.core.test_cpbench import evaluation

METRICS = ["accuracy", "set_size", "miscoverage_overall_ps"]


class TestSharedWork(unittest.TestCase):
    def test_a_saved_value_is_computed_once_and_keeps_its_time(self):
        calls = []

        def compute():
            calls.append(None)
            return {"value": 3}

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "value.pkl"
            first, spent, reused = once(path, compute)
            again, spent_again, reused_again = once(path, compute)
        self.assertEqual((first, again, len(calls)), ({"value": 3}, {"value": 3}, 1))
        self.assertEqual((reused, reused_again), (False, True))
        self.assertEqual(spent_again, spent)

    def test_without_a_path_nothing_is_saved(self):
        value, spent, reused = once(None, lambda: 7)
        self.assertEqual((value, reused), (7, False))
        self.assertGreaterEqual(spent, 0.0)

    def test_charges_go_to_the_innermost_open_account_only(self):
        charge(5.0)  # no account is open
        outer, inner = {"calibration_seconds": 0.0}, {"calibration_seconds": 0.0}
        with account(outer):
            charge(1.0)
            with account(inner):
                charge(2.0)
        self.assertEqual((outer["calibration_seconds"], inner["calibration_seconds"]), (1.0, 2.0))

    def test_patient_ids_follow_the_rows(self):
        class Rows:
            patient_to_index = {"b": [1], "a": [0, 2]}

            def __len__(self):
                return 3

        self.assertEqual(patient_ids(Rows()), ["a", "b", "a"])


def classification_evaluation(method, method_params, options):
    return evaluation(
        method,
        model_class=MLP,
        model_params={"embedding_dim": 4, "hidden_dim": 4},
        method_params=method_params,
        options=options,
        metrics=METRICS,
        training={"epochs": 1},
    )


class TestClassifierWeights(unittest.TestCase):
    def test_logistic_and_forest_weights_are_fitted_once_for_every_level(self):
        for kind, settings in (
            ("logistic", {"clip": [0.05, 0.95]}),
            ("forest", {"random_state": 0}),
        ):
            with self.subTest(weights=kind), tempfile.TemporaryDirectory() as tmp:
                for alpha in (0.2, 0.4):
                    item = classification_evaluation(
                        CovariateLabel,
                        {"alpha": alpha, "random_state": 42},
                        {"weights": kind, "weight_params": settings},
                    )
                    result = ADAPTERS[CovariateLabel].run(item, Path(tmp))
                    self.assertEqual(result.status, "success")
                    self.assertGreaterEqual(result.metrics["set_size"], 0.0)
                saved = list(Path(tmp).glob("cpbench/weights/classifier-*.pkl"))
                self.assertEqual(len(saved), 1)


class TestPerClassAlpha(unittest.TestCase):
    def test_a_scalar_becomes_one_level_per_class(self):
        self.assertEqual(per_class_alpha(0.1, 3), [0.1, 0.1, 0.1])
        self.assertEqual(per_class_alpha([0.1, 0.2], 2), [0.1, 0.2])
        for alpha, message in ((None, "numeric"), (True, "numeric"), ([0.1, 0.2], "3 classes")):
            with self.subTest(alpha=alpha), self.assertRaisesRegex(ValueError, message):
                per_class_alpha(alpha, 3)

    def test_the_option_runs_the_class_conditional_method(self):
        asked = classification_evaluation(LABEL, {"alpha": 0.3}, {"per_class_alpha": True})
        listed = classification_evaluation(LABEL, {"alpha": [0.3, 0.3, 0.3]}, {})
        results = [ADAPTERS[LABEL].run(item, None) for item in (asked, listed)]
        self.assertEqual([r.status for r in results], ["success", "success"])
        self.assertEqual(results[0].metrics["set_size"], results[1].metrics["set_size"])


if __name__ == "__main__":
    unittest.main()
