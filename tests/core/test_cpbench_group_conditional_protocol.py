"""What the harness adds to group-conditional evaluation: reports, binary models, re-draws."""

import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

from examples.cpbench.synthetic_data import SyntheticDataset, SyntheticTask
from pyhealth.benchmarks import Evaluation
from pyhealth.benchmarks.cpbench import CPBench
from pyhealth.benchmarks.cpbench.adapters import ADAPTERS, group_conditional
from pyhealth.benchmarks.cpbench.shared.evaluation_preparation import prepare_evaluation
from pyhealth.calib.predictionset import BaseConformal, GroupConditionalConformal
from pyhealth.datasets import PatientSplit, SubjectSplit
from pyhealth.models import MLP

METRICS = ("accuracy", "miscoverage_overall_ps", "set_size")
GROUP_PARAMS = {"alpha": 0.2, "group_key": "group", "random_state": 17}


def make_evaluation(
    method_class=GroupConditionalConformal,
    method_params=None,
    *,
    mode="multiclass",
    dataset_params=None,
    sizes=(60, 60, 30),
    options=None,
    split=None,
):
    dataset = {"seed": 5, "mode": mode, "groups": 3}
    dataset.update(dataset_params or {})
    dataset.update(zip(("n_train", "n_calibration", "n_test"), sizes))
    return Evaluation(
        {
            "dataset": {"class": SyntheticDataset, "params": dataset},
            "task": {"class": SyntheticTask, "params": {"mode": mode}},
            "model": {
                "class": MLP,
                "params": {"embedding_dim": 8, "hidden_dim": 8},
                "training": {"epochs": 3},
            },
            "method": {
                "class": method_class,
                "params": dict(GROUP_PARAMS if method_params is None else method_params),
                "options": {"calibration_kwargs": {}} if options is None else options,
            },
            "metrics": list(METRICS),
            "protocol": {
                "split": split
                or {
                    "class": PatientSplit,
                    "params": {"ratios": [0.4, 0.4, 0.2], "seed": 5},
                },
                "seed": 17,
                "batch_size": 16,
                "device": "cpu",
                "order": "dataset",
                "feedback": "none",
            },
        }
    )


def redraw_evaluation(index=0, mode="multiclass", method_params=None):
    evaluation = make_evaluation(
        mode=mode,
        method_params=method_params,
        split={"class": PatientSplit, "params": {"ratios": [0.4, 0.6], "seed": 5}},
    )
    params = dict(evaluation.params)
    params["protocol"] = {
        **params["protocol"],
        "redraw": {"index": index, "calibration_fraction": 0.5},
    }
    return Evaluation(params)


def run(evaluation, **kwargs):
    return CPBench().evaluate([evaluation], **kwargs)[evaluation]


def load_arrays(artifact):
    with np.load(artifact) as saved:
        return {name: saved[name] for name in saved.files}


def coverage_by_group(arrays, groups):
    covered = arrays["y_predset"][np.arange(len(arrays["y_true"])), arrays["y_true"]]
    return {str(g): float(covered[groups == g].mean()) for g in np.unique(groups)}


class TestRegistration(unittest.TestCase):
    def test_adapter_is_registered_and_declares_the_group_field(self):
        self.assertIs(ADAPTERS[GroupConditionalConformal], group_conditional)
        outputs = group_conditional.required_model_outputs(make_evaluation())
        self.assertEqual(outputs["calibration"], ("y_prob",))
        redrawn = group_conditional.required_model_outputs(redraw_evaluation())
        self.assertEqual(redrawn["calibration"], ("y_prob", "batch:group"))
        self.assertEqual(redrawn["test"], ("y_prob", "batch:group"))

    def test_default_group_key(self):
        evaluation = make_evaluation(method_params={"alpha": 0.2})
        self.assertEqual(group_conditional.group_key(evaluation), "subgroup")


class TestEvaluation(unittest.TestCase):
    def test_runs_and_reports_group_thresholds(self):
        result = run(make_evaluation())
        self.assertEqual(result.status, "success", result.metadata)
        self.assertEqual(result.metadata["group_key"], "group")
        self.assertEqual(set(result.metadata["group_thresholds"]), {"g0", "g1", "g2"})
        self.assertEqual(result.metadata["unseen_group_rows"], 0)
        self.assertTrue(np.isfinite(result.metadata["marginal_threshold"]))

    def test_cached_run_matches_a_fresh_run_and_never_falls_back(self):
        evaluation = make_evaluation()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fresh = run(evaluation)
            with tempfile.TemporaryDirectory() as tmp:
                first = run(evaluation, cache_dir=Path(tmp))
                second = run(evaluation, cache_dir=Path(tmp))
        fallbacks = [
            str(w.message)
            for w in caught
            if "falling back" in str(w.message) or "Unseen subgroup" in str(w.message)
        ]
        self.assertEqual(fallbacks, [])
        for other in (first, second):
            self.assertEqual(other.status, "success", other.metadata)
            self.assertEqual(
                other.metadata["group_thresholds"], fresh.metadata["group_thresholds"]
            )
            for name in METRICS:
                np.testing.assert_allclose(
                    np.asarray(fresh.metrics[name], dtype=float),
                    np.asarray(other.metrics[name], dtype=float),
                    err_msg=name,
                )

    def test_thresholds_equal_a_hand_computation_from_the_cached_outputs(self):
        evaluation = make_evaluation()
        outputs = {
            role: ("y_prob", "batch:group") for role in ("calibration", "test")
        }
        with tempfile.TemporaryDirectory() as tmp:
            _, _, model = prepare_evaluation(
                evaluation, required=("calibration", "test"), outputs=outputs,
                cache_dir=Path(tmp),
            )
            cal = model.predictions["calibration"]
            by_hand = GroupConditionalConformal(model, **GROUP_PARAMS)
            by_hand.calibrate(
                scores=cal["y_prob"], labels=cal["y_true"], groups=cal["batch:group"]
            )
            result = run(evaluation, cache_dir=Path(tmp))
        self.assertEqual(
            result.metadata["group_thresholds"],
            {str(g): float(q) for g, q in by_hand.q_hat.items()},
        )

    def test_artifact_keeps_the_group_of_every_test_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run(make_evaluation(), cache_dir=Path(tmp))
            with np.load(result.artifact) as saved:
                self.assertEqual(len(saved["batch:group"]), len(saved["y_true"]))
                self.assertTrue(set(saved["batch:group"]) <= {"g0", "g1", "g2"})
                self.assertIn("y_predset", saved.files)


class TestWhyGroupConditional(unittest.TestCase):
    """A subgroup the model cannot predict is under-covered by marginal calibration."""

    SIZES = (600, 600, 600)

    def _arrays(self, method_class, params):
        evaluation = make_evaluation(
            method_class, params, dataset_params={"hard_group": 1}, sizes=self.SIZES
        )
        with tempfile.TemporaryDirectory() as tmp:
            result = run(evaluation, cache_dir=Path(tmp))
            self.assertEqual(result.status, "success", result.metadata)
            return load_arrays(result.artifact)

    def test_every_group_is_covered_by_group_conditional_but_not_by_marginal(self):
        target = 1 - GROUP_PARAMS["alpha"]
        grouped = self._arrays(GroupConditionalConformal, dict(GROUP_PARAMS))
        plain = self._arrays(
            BaseConformal, {"alpha": GROUP_PARAMS["alpha"], "random_state": 17}
        )
        # Same data, split and seed: the test rows line up, so the group-conditional
        # run's saved groups also describe the marginal run's rows.
        np.testing.assert_array_equal(grouped["y_true"], plain["y_true"])
        groups = grouped["batch:group"]
        conditional = coverage_by_group(grouped, groups)
        marginal = coverage_by_group(plain, groups)
        numbers = f"conditional={conditional} marginal={marginal}"
        for group, covered in conditional.items():
            self.assertGreaterEqual(covered, target - 0.07, f"{group}: {numbers}")
        self.assertLess(marginal["g1"], target - 0.15, f"g1 should be under-covered: {numbers}")


def explicit_split(sizes):
    """Train, calibration and test partitions that follow the synthetic roles."""
    train, calibration, test = sizes
    return {
        "class": SubjectSplit,
        "params": {
            "subjects": [
                [f"train-{i}" for i in range(train)],
                [f"calibration-{i}" for i in range(calibration)],
                [f"test-{i}" for i in range(test)],
            ]
        },
    }


class TestUnseenGroups(unittest.TestCase):
    """Test rows from a group never calibrated fall back, and must be counted."""

    def _evaluation(self):
        return make_evaluation(
            dataset_params={"unseen_test_group": True},
            split=explicit_split((60, 60, 30)),
        )

    def test_unseen_group_rows_are_counted_and_warned_about(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = run(self._evaluation())
        self.assertEqual(result.status, "success", result.metadata)
        # Every fifth of the 30 test samples (0, 5, ..., 25) is in g_new.
        self.assertEqual(result.metadata["unseen_group_rows"], 6)
        self.assertNotIn("g_new", result.metadata["group_thresholds"])
        self.assertTrue(any("Unseen subgroup" in str(w.message) for w in caught))

    def test_the_count_is_the_same_for_a_cached_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run(self._evaluation(), cache_dir=Path(tmp))
        self.assertEqual(result.status, "success", result.metadata)
        self.assertEqual(result.metadata["unseen_group_rows"], 6)


class TestRedraws(unittest.TestCase):
    """Re-drawn rows carry their own group, so thresholds follow the rows drawn."""

    def test_redraws_report_thresholds_that_follow_the_drawn_rows(self):
        for mode in ("multiclass", "binary"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                results = [
                    run(redraw_evaluation(index, mode), cache_dir=Path(tmp))
                    for index in (0, 1)
                ]
                for result in results:
                    self.assertEqual(result.status, "success", result.metadata)
                    self.assertEqual(result.metadata["unseen_group_rows"], 0)
                    with np.load(result.artifact) as saved:
                        self.assertEqual(len(saved["batch:group"]), len(saved["y_true"]))
                self.assertNotEqual(
                    results[0].metadata["group_thresholds"],
                    results[1].metadata["group_thresholds"],
                )

    def test_a_redraw_without_the_group_field_fails_and_names_it(self):
        result = run(redraw_evaluation(method_params={"alpha": 0.2, "group_key": "nope"}))
        self.assertEqual(result.status, "failed")
        self.assertIn("nope", result.metadata["error"])


class TestFailureModes(unittest.TestCase):
    def test_a_dataset_without_the_group_field_fails_and_names_it(self):
        evaluation = make_evaluation(dataset_params={"groups": None})
        result = run(evaluation)
        self.assertEqual(result.status, "failed")
        self.assertIn("field 'group'", result.metadata["error"])

    def test_a_binary_model_runs_over_its_two_classes(self):
        result = run(make_evaluation(mode="binary"))
        self.assertEqual(result.status, "success", result.metadata)
        self.assertGreaterEqual(result.metrics["set_size"], 0.0)
        self.assertLessEqual(result.metrics["set_size"], 2.0)
        self.assertGreaterEqual(result.metrics["miscoverage_overall_ps"], 0.0)
        self.assertLessEqual(result.metrics["miscoverage_overall_ps"], 1.0)
        self.assertGreaterEqual(result.metrics["accuracy"], 0.0)

    def test_a_binary_model_with_cached_outputs_matches_the_direct_run(self):
        with tempfile.TemporaryDirectory() as directory:
            cached = run(make_evaluation(mode="binary"), cache_dir=Path(directory))
            direct = run(make_evaluation(mode="binary"))
        self.assertEqual(cached.status, "success", cached.metadata)
        self.assertEqual(cached.metrics, direct.metrics)

    def test_unknown_options_are_rejected(self):
        result = run(make_evaluation(options={"surprise": True}))
        self.assertEqual(result.status, "failed")
        self.assertIn("unsupported method options", str(result.metadata))


if __name__ == "__main__":
    unittest.main()
