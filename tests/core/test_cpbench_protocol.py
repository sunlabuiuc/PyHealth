"""Benchmark suites: validation, grid expansion, generic method wiring, seeds."""

import copy
import tempfile
import textwrap
import unittest
from pathlib import Path

from examples.cpbench.synthetic_data import SyntheticDataset
from pyhealth.benchmarks.cpbench import CPBench
from pyhealth.benchmarks.cpbench.protocol import (
    Run,
    SuiteSpec,
    expand,
    load_suite,
    parse_suite,
    resolve,
)
from pyhealth.datasets import PatientSplit

DEMO = Path(__file__).resolve().parents[2] / "test-resources" / "core"
from pyhealth.benchmarks.cpbench.protocol.grid import method_parameters
from pyhealth.benchmarks.cpbench.protocol.spec import MethodSpec
from pyhealth.calib.predictionset import BaseConformal


class NoAlphaMethod:
    """A method with neither alpha nor a seed argument."""

    def __init__(self, model, threshold=0.5):
        self.model = model
        self.threshold = threshold


class ParentMethod:
    def __init__(self, model, alpha=0.1, random_state=None):
        self.model = model
        self.alpha = alpha
        self.random_state = random_state


class ChildMethod(ParentMethod):
    """Takes alpha and random_state only through its parent, via **kwargs."""

    def __init__(self, model, extra=1, **kwargs):
        super().__init__(model, **kwargs)
        self.extra = extra


def document(**overrides):
    base = {
        "name": "unit",
        "seeds": [1, 2],
        "alphas": [0.1, 0.2],
        "metrics": ["accuracy"],
        "split": {"ratios": [0.4, 0.4, 0.2]},
        "methods": [
            {"name": "naive", "class": "pyhealth.calib.predictionset.BaseConformal"},
            {"name": "label", "class": "pyhealth.calib.predictionset.LABEL"},
        ],
        "datasets": [
            {
                "name": "synthetic",
                "task": {
                    "class": "examples.cpbench.synthetic_data.SyntheticTask",
                    "params": {"mode": "multiclass"},
                },
                "models": [
                    {
                        "name": "mlp",
                        "class": "pyhealth.models.MLP",
                        "params": {"embedding_dim": 4, "hidden_dim": 4},
                        "training": {"epochs": 1},
                    }
                ],
            }
        ],
    }
    base.update(overrides)
    return copy.deepcopy(base)


BLOCKS = {"synthetic": {"class": SyntheticDataset, "params": {"seed": 5, "mode": "multiclass"}}}


class TestSuiteValidation(unittest.TestCase):
    def test_the_packaged_smoke_suite_loads(self):
        suite = load_suite()
        self.assertIsInstance(suite, SuiteSpec)
        self.assertEqual(suite.name, "smoke")
        self.assertEqual(suite.datasets[0].profile, "smoke")

    def test_a_valid_document_parses(self):
        suite = parse_suite(document())
        self.assertEqual(suite.seeds, (1, 2))
        self.assertEqual(suite.alphas, (0.1, 0.2))
        self.assertEqual(suite.split.ratios, (0.4, 0.4, 0.2))

    def test_invalid_documents_are_rejected(self):
        cases = {
            "no seeds": document(seeds=[]),
            "duplicate seeds": document(seeds=[1, 1]),
            "bool seed": document(seeds=[True]),
            "alpha of one": document(alphas=[1.0]),
            "alpha of zero": document(alphas=[0.0]),
            "duplicate alphas": document(alphas=[0.1, 0.1]),
            "no metrics": document(metrics=[]),
            "no methods": document(methods=[]),
            "no datasets": document(datasets=[]),
            "ratios not summing to one": document(split={"ratios": [0.5, 0.2, 0.2]}),
            "two ratios": document(split={"ratios": [0.5, 0.5]}),
            "bad batch size": document(batch_size=0),
            "unknown key": document(surprise=1),
            "bad import path": document(
                methods=[{"name": "x", "class": "NoDots"}]
            ),
            "duplicate method names": document(
                methods=[
                    {"name": "a", "class": "pyhealth.calib.predictionset.LABEL"},
                    {"name": "a", "class": "pyhealth.calib.predictionset.BaseConformal"},
                ]
            ),
        }
        for label, doc in cases.items():
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    parse_suite(doc)

    def test_a_dataset_cannot_name_an_undeclared_method(self):
        doc = document()
        doc["datasets"][0]["methods"] = ["ghost"]
        with self.assertRaisesRegex(ValueError, "not declared"):
            parse_suite(doc)

    def test_an_unknown_profile_is_rejected(self):
        doc = document()
        doc["datasets"][0]["profile"] = "medium"
        with self.assertRaisesRegex(ValueError, "profile"):
            parse_suite(doc)

    def test_duplicate_yaml_keys_are_rejected(self):
        text = textwrap.dedent(
            """
            name: a
            name: b
            seeds: [1]
            """
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "suite.yaml"
            path.write_text(text)
            with self.assertRaisesRegex(ValueError, "duplicate key"):
                load_suite(path)


class TestSeveralTasks(unittest.TestCase):
    def test_one_dataset_with_two_tasks(self):
        entry = document()["datasets"][0]
        other = copy.deepcopy(entry)
        other["task"] = {"class": "pyhealth.tasks.MortalityPredictionMIMIC4"}
        spec = parse_suite(document(datasets=[entry, other]))
        self.assertEqual(
            [d.task.path.rsplit(".", 1)[-1] for d in spec.datasets],
            ["SyntheticTask", "MortalityPredictionMIMIC4"],
        )

    def test_the_same_task_twice_is_rejected(self):
        entry = document()["datasets"][0]
        again = copy.deepcopy(entry)
        again["task"]["params"] = {"mode": "binary"}  # cells could not tell them apart
        with self.assertRaisesRegex(ValueError, "duplicate"):
            parse_suite(document(datasets=[entry, again]))


class TestExpansion(unittest.TestCase):
    def setUp(self):
        self.suite = parse_suite(document())
        self.runs = expand(self.suite, dataset_blocks=BLOCKS)

    def test_one_run_per_model_method_alpha_and_seed(self):
        # 1 dataset x 1 model x 2 methods x 2 alphas x 2 seeds
        self.assertEqual(len(self.runs), 8)
        self.assertEqual(len({run.evaluation.id for run in self.runs}), 8)
        self.assertTrue(all(isinstance(run, Run) for run in self.runs))

    def test_seed_controls_the_split_the_training_and_the_method(self):
        for run in self.runs:
            params = run.evaluation.params
            self.assertEqual(params["protocol"]["seed"], run.seed)
            self.assertEqual(params["protocol"]["split"]["params"]["seed"], run.seed)
            self.assertEqual(params["method"]["params"]["random_state"], run.seed)

    def test_alpha_is_set_from_the_grid(self):
        for run in self.runs:
            self.assertEqual(run.evaluation.params["method"]["params"]["alpha"], run.cell["alpha"])
        self.assertEqual({run.cell["alpha"] for run in self.runs}, {0.1, 0.2})

    def test_runs_in_a_cell_differ_only_by_seed(self):
        cells = {}
        for run in self.runs:
            cells.setdefault(run.cell_key, []).append(run)
        self.assertEqual(len(cells), 4)
        for runs in cells.values():
            self.assertEqual(sorted(r.seed for r in runs), [1, 2])

    def test_protocol_matches_the_suite(self):
        protocol = self.runs[0].evaluation.params["protocol"]
        self.assertEqual(protocol["split"]["class"], PatientSplit)
        self.assertEqual(protocol["split"]["params"]["ratios"], [0.4, 0.4, 0.2])
        self.assertEqual(protocol["order"], "dataset")
        self.assertEqual(protocol["feedback"], "none")
        self.assertEqual(self.runs[0].evaluation.params["metrics"], ["accuracy"])

    def test_a_method_without_alpha_or_seed_arguments_runs_once_per_seed(self):
        doc = document(
            methods=[{
                "name": "plain",
                "class": f"{__name__}.NoAlphaMethod",
                "params": {"threshold": 0.3},
            }]
        )
        runs = expand(parse_suite(doc), dataset_blocks=BLOCKS)
        self.assertEqual(len(runs), 2)  # no alpha axis
        for run in runs:
            params = run.evaluation.params["method"]["params"]
            self.assertEqual(params, {"threshold": 0.3})
            self.assertIsNone(run.cell["alpha"])

    def test_parameters_taken_from_a_parent_class_count(self):
        doc = document(
            methods=[{
                "name": "child",
                "class": f"{__name__}.ChildMethod",
                "params": {"extra": 2},
            }]
        )
        runs = expand(parse_suite(doc), dataset_blocks=BLOCKS)
        self.assertEqual(len(runs), 4)  # two alphas x two seeds
        for run in runs:
            params = run.evaluation.params["method"]["params"]
            self.assertEqual(params["extra"], 2)
            self.assertEqual(params["alpha"], run.cell["alpha"])
            self.assertEqual(params["random_state"], run.seed)

    def test_a_seed_set_by_the_suite_is_not_overwritten(self):
        doc = document(
            methods=[{
                "name": "fixed",
                "class": "pyhealth.calib.predictionset.BaseConformal",
                "params": {"random_state": 999},
            }]
        )
        for run in expand(parse_suite(doc), dataset_blocks=BLOCKS):
            self.assertEqual(run.evaluation.params["method"]["params"]["random_state"], 999)

    def test_per_dataset_method_selection(self):
        doc = document()
        doc["datasets"][0]["methods"] = ["label"]
        runs = expand(parse_suite(doc), dataset_blocks=BLOCKS)
        self.assertEqual({r.cell["method"] for r in runs}, {"label"})
        self.assertEqual(len(runs), 4)

    def test_unknown_method_parameters_are_rejected(self):
        doc = document(
            methods=[{
                "name": "bad",
                "class": "pyhealth.calib.predictionset.BaseConformal",
                "params": {"no_such_argument": 1},
            }]
        )
        with self.assertRaisesRegex(ValueError, "does not take"):
            expand(parse_suite(doc), dataset_blocks=BLOCKS)

    def test_an_unimportable_class_is_reported_by_path(self):
        doc = document()
        doc["datasets"][0]["models"][0]["class"] = "pyhealth.models.NoSuchModel"
        with self.assertRaisesRegex(ValueError, "pyhealth.models.NoSuchModel"):
            expand(parse_suite(doc), dataset_blocks=BLOCKS)

    def test_resolve(self):
        self.assertIs(resolve("pyhealth.datasets.PatientSplit"), PatientSplit)
        with self.assertRaises(ValueError):
            resolve("pyhealth.datasets.Nope")


class TestRegistryIntegration(unittest.TestCase):
    def test_datasets_come_from_the_registry_when_no_block_is_supplied(self):
        doc = document()
        doc["datasets"] = [{
            "name": "mimic3",
            "profile": "smoke",
            "task": {"class": "pyhealth.tasks.MortalityPredictionMIMIC3"},
            "models": [{"name": "rnn", "class": "pyhealth.models.RNN"}],
        }]
        runs = expand(parse_suite(doc), roots={"mimic3": DEMO / "mimic3demo"})
        block = runs[0].evaluation.params["dataset"]
        self.assertEqual(block["class"].__name__, "MIMIC3Dataset")
        self.assertEqual(block["params"]["root"], str(DEMO / "mimic3demo"))
        self.assertTrue(block["params"]["dev"])
        self.assertNotIn("cache_dir", block["params"])


class TestEndToEnd(unittest.TestCase):
    def test_every_expanded_run_evaluates(self):
        doc = document(seeds=[1, 2], alphas=[0.1, 0.2])
        runs = expand(parse_suite(doc), dataset_blocks=BLOCKS)
        results = CPBench().evaluate([run.evaluation for run in runs])
        self.assertEqual(len(results), len(runs))
        for run in runs:
            result = results[run.evaluation]
            self.assertEqual(result.status, "success", result.metadata)
            self.assertIn("accuracy", result.metrics)


class TestAlphaBelongsToTheSuite(unittest.TestCase):
    def test_a_level_in_method_params_is_refused(self):
        method = MethodSpec("naive", "pyhealth.calib.predictionset.BaseConformal", params={"alpha": 0.5})
        with self.assertRaisesRegex(ValueError, "suite's alphas"):
            method_parameters(method, BaseConformal, alpha=0.1, seed=1)


if __name__ == "__main__":
    unittest.main()
