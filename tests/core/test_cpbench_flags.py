"""Naming a run with command-line flags: what is accepted, what is rejected, and real runs."""

import argparse
import contextlib
import glob
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import yaml

from pyhealth.benchmarks.cpbench.adapters import ADAPTERS, supported_kinds
from pyhealth.benchmarks.cpbench.cli import main
from pyhealth.benchmarks.cpbench.flags import (
    _check_kind,
    _static_kind,
    add_selection_flags,
    method_catalogue,
    suite_from_flags,
    task_kind,
)
from pyhealth.benchmarks.cpbench.protocol import load_suite, resolve
from pyhealth.models import BaseModel
from pyhealth.tasks import LengthOfStayPredictionMIMIC4

CORE = Path(__file__).resolve().parents[2] / "test-resources" / "core"
SUITES = Path(resolve("pyhealth.benchmarks.cpbench").__file__).parent / "configs" / "suites"
LOS = ["--dataset", "mimic4", "--task", "LengthOfStayPredictionMIMIC4", "--model", "RNN"]
MORTALITY = ["--dataset", "mimic4", "--task", "MortalityPredictionMIMIC4", "--model", "RNN"]
TENTHS = ["0.1"] * 10  # LengthOfStay has ten classes
# The MIMIC-IV demo has no stay of 8 to 14 days, so a run on it sees nine of them.
DEMO_DIST = ["0.2", *["0.1"] * 8]


class GroupedLengthOfStay(LengthOfStayPredictionMIMIC4):
    """Length of stay with a group field, as GroupConditionalConformal needs."""

    task_name = "GroupedLengthOfStay"  # or it would share the parent's sample cache

    def __call__(self, patient):
        samples = super().__call__(patient)
        for i, sample in enumerate(samples):
            sample["subgroup"] = i % 2
        return samples


class LongStay(LengthOfStayPredictionMIMIC4):
    """A binary task with enough rows on the demo data, which mortality lacks."""

    task_name = "LongStay"
    output_schema = {"los": "binary"}

    def __call__(self, patient):
        samples = super().__call__(patient)
        for sample in samples:
            sample["los"] = int(sample["los"] > 3)
        return samples


class NoEmbedding(BaseModel):
    """A classifier that never returns embeddings."""

    def __init__(self, dataset):
        super().__init__(dataset)
        self.weight = torch.nn.Parameter(torch.zeros(10))

    def forward(self, **kwargs):
        logit = self.weight.expand(len(kwargs[self.label_keys[0]]), 10)
        y_true = kwargs[self.label_keys[0]].to(self.device)
        return {"logit": logit, "y_prob": torch.softmax(logit, -1), "y_true": y_true,
                "loss": torch.nn.functional.cross_entropy(logit, y_true)}


def select(*flags):
    parser = argparse.ArgumentParser()
    add_selection_flags(parser)
    return suite_from_flags(parser.parse_args(list(flags)))


def cli(*arguments):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(arguments))
    return code, out.getvalue(), err.getvalue()


class TestKinds(unittest.TestCase):
    def test_every_adapter_declares_the_task_modes_it_takes(self):
        for cls in ADAPTERS:
            with self.subTest(method=cls.__name__):
                kinds = supported_kinds(cls)
                self.assertTrue(kinds)
                self.assertLessEqual(set(kinds), {"binary", "multiclass", "multilabel"})

    def test_task_kinds(self):
        for name, kind in (
            ("MortalityPredictionMIMIC3", "binary"),
            ("LengthOfStayPredictionMIMIC3", "multiclass"),
            ("DrugRecommendationMIMIC3", "multilabel"),
            ("SurvivalPreprocessSupport2", "regression"),
        ):
            with self.subTest(task=name):
                self.assertEqual(task_kind(resolve(f"pyhealth.tasks.{name}")), kind)
        self.assertIsNone(task_kind(object()))

    def test_packaged_suites_pass_the_check(self):
        paths = sorted(SUITES.glob("*.yaml"))
        self.assertTrue(paths)
        for path in paths:
            suite = load_suite(path)
            methods = {m.name: resolve(m.cls) for m in suite.methods}
            for entry in suite.datasets:
                kind = _static_kind(resolve(entry.task.path), entry.task.params)
                chosen = {n: c for n, c in methods.items() if entry.methods is None or n in entry.methods}
                with self.subTest(suite=path.stem):
                    _check_kind(chosen, kind, entry.task.path)


class TestFlags(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_names_ignore_case_and_scores_are_methods(self):
        suite = select("--dataset", "MIMIC4", "--task", "lengthofstaypredictionmimic4", "--model", "rnn",
                       "--method", "label", "APS", "--device", "cpu").suite
        self.assertEqual([m.name for m in suite.methods], ["LABEL", "aps"])
        self.assertEqual(suite.methods[1].params, {"score_type": "aps"})
        self.assertEqual((suite.seeds, suite.alphas, suite.split.ratios), ((0,), (0.1,), (0.6, 0.2, 0.2)))
        self.assertEqual(suite.datasets[0].models[0].name, "RNN")
        self.assertIn("topk", method_catalogue())

    def test_several_values_run_every_variant(self):
        suite = select(*LOS, "--method", "SCRIB", "LabelShift", "--risk", "0.1", "0.2",
                       "--target-label-dist", *TENTHS, "--alpha", "0.1", "0.05", "--seed", "1", "2").suite
        self.assertEqual([m.name for m in suite.methods], ["SCRIB[risk=0.1]", "SCRIB[risk=0.2]", "LabelShift"])
        self.assertEqual(suite.methods[2].options,
                         {"calibration_kwargs": {"target_label_dist": [0.1] * 10}})
        self.assertEqual((suite.seeds, suite.alphas), ((1, 2), (0.1, 0.05)))

    def test_estimated_targets_and_weights_are_options(self):
        suite = select(*MORTALITY, "--method", "LabelShift", "CovariateLabel",
                       "--target-label-dist", "bbse", "oracle", "--weights", "kde", "kmm").suite
        self.assertEqual(
            [(m.name, m.options) for m in suite.methods],
            [("LabelShift[target=bbse]", {"target_label_dist": "bbse"}),
             ("LabelShift[target=oracle]", {"target_label_dist": "oracle"}),
             ("CovariateLabel[weights=kde]", {}),
             ("CovariateLabel[weights=kmm]", {"weights": "kmm"})])

    def test_settings_reach_their_model_or_method(self):
        suite = select(*LOS, "MLP", "--method", "NeighborhoodLabel", "LABEL",
                       "--model-arg", "RNN.hidden_dim=32", "--model-arg", "embedding_dim=16",
                       "--method-arg", "k_neighbors=7", "--method-arg", "LABEL.score_type=aps",
                       "--epochs", "2", "--train-arg", "optimizer_params={lr: 1e-3}",
                       "--task-arg", "code_mapping={}").suite
        rnn, mlp = suite.datasets[0].models
        self.assertEqual(rnn.params, {"hidden_dim": 32, "embedding_dim": 16})
        self.assertEqual(mlp.params, {"embedding_dim": 16})
        self.assertEqual(rnn.training, {"optimizer_params": {"lr": "1e-3"}, "epochs": 2})
        neighborhood, label = suite.methods
        self.assertEqual(neighborhood.params, {"k_neighbors": 7})
        self.assertEqual(label.params, {"score_type": "aps"})

    def test_choices_that_cannot_work_are_rejected(self):
        cases = [
            (MORTALITY + ["--method", "FavMac"], "FavMac cannot be used with .* a binary task.*LABEL"),
            (LOS + ["--method", "LabelShift", "--target-label-dist", "bbsee"], "takes oracle or bbse"),
            (LOS + ["--method", "LABEL", "--weights", "kmm"], "--weights applies only to CovariateLabel"),
            (LOS + ["--method", "FavMac"], "FavMac cannot be used with .* a multiclass task"),
            (LOS + ["--method", "EnbPI"], "unknown method 'EnbPI'"),
            (LOS + ["--method", "LABLE"], "unknown method 'LABLE'. Did you mean: LABEL"),
            (LOS[:-1] + ["RNNN", "--method", "LABEL"], "unknown model 'RNNN'. Did you mean: RNN"),
            (["--dataset", "mimc4"] + LOS[2:] + ["--method", "LABEL"], "unknown dataset .*mimic4"),
            (LOS + ["--method", "SCRIB"], "add --risk"),
            (LOS + ["--method", "LabelShift"], "add --target-label-dist"),
            (LOS + ["--method", "LabelShift", "--target-label-dist", "0.5", "0.2"], "summing to 1"),
            (LOS + ["--method", "LABEL", "--target-label-dist", *TENTHS], "applies only to LabelShift"),
            (LOS + ["--method", "LABEL", "--risk", "0.1"], "--risk applies only to SCRIB"),
            (LOS + ["--method", "LABEL", "--group-key", "sex"], "applies only to GroupConditionalConformal"),
            (LOS + ["--method", "SCRIB", "--risk", "0.1", "--alpha", "0.1"], "--alpha does not apply"),
            (LOS + ["--method", "LABEL", "LABEL"], "names LABEL twice"),
            (LOS + ["--method", "LABEL", "--model-arg", "hidden_dim"], "KEY=VALUE"),
            (LOS + ["--method", "LABEL", "--method-arg", "bogus=1"], "takes 'bogus'"),
            (LOS + ["--method", "LABEL", "--split-arg", "seed=1"], "needs --splitter"),
            (LOS, "missing --method"),
        ]
        for flags, message in cases:
            with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, message):
                select(*flags)


class TestCommandLine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.cache = str(Path(cls.tmp.name) / "cache")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        run = tempfile.TemporaryDirectory()
        self.addCleanup(run.cleanup)
        self.root = Path(run.name)
        self.out = str(self.root / "out")
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in [k for k in os.environ if k.startswith("CPBENCH_")]:
            os.environ.pop(name)

    def flags(self, task="LengthOfStayPredictionMIMIC4", model="RNN"):
        return ["--dataset", "mimic4", "--profile", "smoke", "--data", str(CORE / "mimic4demo"),
                "--task", task, "--model", model, "--epochs", "1", "--device", "cpu", "--cache", self.cache]

    def records(self):
        return [json.loads(Path(p).read_text()) for p in glob.glob(f"{self.out}/runs/*.json")]

    def test_list_methods(self):
        code, out, _ = cli("list-methods")
        self.assertEqual(code, 0)
        self.assertRegex(out, r"LabelShift\s+multiclass, binary\s+needs --target-label-dist")
        self.assertRegex(out, r"FavMac\s+multilabel")
        self.assertRegex(out, r"aps\s+multiclass, binary\s+BaseConformal with the aps score")

    def test_run_report_and_the_saved_suite(self):
        saved = str(self.root / "suite.yaml")
        flags = self.flags() + ["--method", "LABEL", "aps", "--alpha", "0.2"]
        code, out, err = cli("run", *flags, "--out", self.out, "--save-suite", saved)
        self.assertEqual(code, 0, out + err)
        self.assertIn("2 ran (2 succeeded, 0 failed)", out)
        self.assertRegex(out, r"LABEL / RNN alpha=0.2 \(1/1 runs\): accuracy=")

        code, out, err = cli("report", *flags, "--out", self.out)
        self.assertEqual(code, 0, out + err)
        self.assertIn("2 cells, 2 complete", out)

        self.assertEqual(yaml.safe_load(Path(saved).read_text())["name"], "command-line")
        code, out, err = cli("run", "--suite", saved, "--data", str(CORE / "mimic4demo"),
                             "--cache", self.cache, "--out", self.out)
        self.assertEqual(code, 0, out + err)
        self.assertIn("2 already done, 0 ran", out)

    def test_report_finds_records_made_on_another_device(self):
        flags = [f for f in self.flags() if f not in ("--device", "cpu")] + ["--method", "LABEL"]
        with mock.patch("torch.cuda.is_available", return_value=False):
            code, out, err = cli("run", *flags, "--out", self.out)
        self.assertEqual(code, 0, out + err)
        with mock.patch("torch.cuda.is_available", return_value=True):
            code, out, err = cli("report", *flags, "--out", self.out)
        self.assertEqual(code, 0, out + err)
        self.assertIn("1 cells, 1 complete", out)

    def test_every_multiclass_method_runs(self):
        names = sorted(cls.__name__ for cls in ADAPTERS if "multiclass" in supported_kinds(cls))
        flags = self.flags(f"{__name__}.GroupedLengthOfStay") + [
            "--method", *names, "--risk", "0.3", "--target-label-dist", *DEMO_DIST]
        code, out, err = cli("run", *flags, "--out", self.out, "--show-errors")
        self.assertEqual(code, 0, out + err)
        self.assertIn(f"{len(names)} ran ({len(names)} succeeded, 0 failed)", out)

    def test_every_binary_method_runs(self):
        names = sorted(cls.__name__ for cls in ADAPTERS if "binary" in supported_kinds(cls))
        names.remove("GroupConditionalConformal")  # needs a group field; run above
        flags = self.flags(f"{__name__}.LongStay") + [
            "--method", *names, "--risk", "0.3", "--target-label-dist", "0.5", "0.5"]
        code, out, err = cli("run", *flags, "--out", self.out, "--show-errors")
        self.assertEqual(code, 0, out + err)
        self.assertIn(f"{len(names)} ran ({len(names)} succeeded, 0 failed)", out)

    def test_a_multilabel_method_runs(self):
        # One worker: on a fresh machine several would download the task's code maps
        # at the same time and collide.
        flags = ["--dataset", "mimic3", "--profile", "smoke", "--data", str(CORE / "mimic3demo"),
                 "--dataset-arg", "num_workers=1",
                 "--task", "DrugRecommendationMIMIC3", "--model", "RNN", "--method", "FavMac",
                 "--epochs", "1", "--device", "cpu", "--cache", self.cache]
        code, out, err = cli("run", *flags, "--out", self.out, "--show-errors")
        self.assertEqual(code, 0, out + err)
        self.assertIn("1 ran (1 succeeded, 0 failed)", out)

    def test_a_dataset_outside_the_registry(self):
        flags = ["--dataset", "MIMIC4EHRDataset", "--profile", "smoke", "--data", str(CORE / "mimic4demo"),
                 "--dataset-arg", "tables=[patients, admissions, diagnoses_icd, procedures_icd, prescriptions]",
                 "--task", "LengthOfStayPredictionMIMIC4", "--model", "RNN", "--method", "LABEL",
                 "--epochs", "1", "--device", "cpu", "--cache", self.cache]
        code, out, err = cli("run", *flags, "--out", self.out)
        self.assertEqual(code, 0, out + err)
        self.assertIn("1 ran (1 succeeded, 0 failed)", out)
        code, _, err = cli("check", *flags, "--save-suite", str(self.root / "no.yaml"))
        self.assertEqual(code, 1)
        self.assertIn("cannot describe a dataset configured by flags", err)

    def test_what_only_the_data_shows_stops_before_training(self):
        cases = [
            (self.flags(model="TorchvisionModel") + [
                "--model-arg", "model_name=resnet18", "--model-arg", "model_config={}", "--method", "LABEL"],
             "model TorchvisionModel does not work with LengthOfStayPredictionMIMIC4"),
            (self.flags(model=f"{__name__}.NoEmbedding") + [
                "--method", "NeighborhoodLabel", "ClusterLabel", "CovariateLabel"],
             "NeighborhoodLabel, ClusterLabel, CovariateLabel need embeddings"),
            (self.flags() + ["--method", "GroupConditionalConformal"], "no field 'subgroup' to group by"),
            (self.flags() + ["--method", "LabelShift", "--target-label-dist", "0.5", "0.5"],
             "has 2 values, but LengthOfStayPredictionMIMIC4 has 9 classes"),
        ]
        for flags, message in cases:
            with self.subTest(message=message):
                with mock.patch("pyhealth.benchmarks.cpbench.cli.run_suite") as run_suite:
                    code, _, err = cli("run", *flags, "--out", self.out)
                self.assertEqual(code, 1)
                self.assertRegex(err, message)
                run_suite.assert_not_called()

    def test_flags_cannot_be_mixed_with_a_suite(self):
        code, _, err = cli("run", "--suite", "smoke", "--alpha", "0.2", "--out", self.out, "--cache", self.cache)
        self.assertEqual(code, 1)
        self.assertIn("--alpha cannot be combined with --suite", err)


if __name__ == "__main__":
    unittest.main()
