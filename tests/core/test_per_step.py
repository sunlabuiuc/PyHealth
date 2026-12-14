"""PerStep: per-sample models on per-step labels, one prefix per label."""

import copy
import tempfile
import unittest

import torch

import pyhealth.models as models
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import PerStep
from pyhealth.tasks import YAIBAKIMIMIC4, YAIBLengthOfStayMIMIC4
from pyhealth.trainer import Trainer

from tests.core.test_task_views import DENSE_MODELS, PADDING_DEPENDENT, _yaib_samples


def _per_hour_samples(n=12):
    """YAIB-shaped stays with an AKI label every hour after the first."""
    samples = []
    for i, sample in enumerate(_yaib_samples(n)):
        hours = sample["dynamic"]["time"]
        samples.append(
            {
                "patient_id": sample["patient_id"],
                "dynamic": sample["dynamic"],
                "static": sample["static"],
                "aki": {
                    "time": hours[1:],
                    "values": [float((h + i) % 4 == 0) for h in hours[1:]],
                },
            }
        )
    return samples


def _dataset(samples, task=None):
    task = task or YAIBAKIMIMIC4(view="dense")
    dataset = create_sample_dataset(samples, task.input_schema, task.output_schema)
    dataset.view = task.view
    return dataset


class TestPerStep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = _per_hour_samples()
        cls.dataset = _dataset(cls.samples)

    def _batch(self, indices=None, dataset=None):
        dataset = dataset or self.dataset
        if indices is not None:
            dataset = dataset.subset(indices)
        return next(iter(get_dataloader(dataset, batch_size=len(dataset))))

    def test_every_dense_model_trains_and_predicts_every_label(self):
        batch = self._batch(range(6))
        records = int(batch["aki"][2][-1])
        for name in DENSE_MODELS:
            with self.subTest(model=name):
                torch.manual_seed(0)
                model = PerStep(
                    self.dataset, model=getattr(models, name), max_labels_per_sample=3
                )
                output = model.train()(**batch)
                output["loss"].backward()
                self.assertTrue(bool(torch.isfinite(output["loss"])))
                self.assertEqual(len(output["logit"]), 6 * 3)
                with torch.no_grad():
                    output = model.eval()(**batch)
                self.assertEqual(tuple(output["y_prob"].shape), (records, 1))
                self.assertTrue(torch.equal(output["y_true"][0], batch["aki"][0]))

    def test_no_prediction_sees_a_later_hour(self):
        """Changing the hours after t leaves every prediction up to t alone."""
        changed = copy.deepcopy(self.samples)
        cut = 4
        for sample in changed:
            for row in sample["dynamic"]["values"][cut + 1 :]:
                row[:] = [5.0] * len(row)
        # The same fitted processors, so both batches are scaled alike.
        batches = [
            self._batch(),
            self._batch(dataset=_with_samples(self.dataset, changed)),
        ]
        label_time = batches[0]["aki"][1]
        early = label_time <= cut
        self.assertTrue(bool(early.any()) and bool((~early).any()))
        for name in DENSE_MODELS:
            if name in PADDING_DEPENDENT:
                continue
            with self.subTest(model=name):
                torch.manual_seed(0)
                model = PerStep(self.dataset, model=getattr(models, name)).eval()
                with torch.no_grad():
                    before, after = (model(**b)["logit"] for b in batches)
                difference = (before[early] - after[early]).abs().max()
                self.assertLess(float(difference), 1e-4)
                # The later hours do matter to the later predictions.
                self.assertFalse(torch.allclose(before[~early], after[~early]))

    def test_a_label_at_the_last_hour_is_the_whole_stay(self):
        """The prefix of the last hour is the series the inner model reads."""
        torch.manual_seed(0)
        model = PerStep(self.dataset, model=models.RNN).eval()
        batch = self._batch([0])
        whole = {
            "dynamic": tuple(batch["dynamic"][:2]),
            "static": batch["static"],
            "aki": batch["aki"][0][-1:],
        }
        with torch.no_grad():
            per_step = model(**batch)["logit"][-1]
            per_sample = model.model(**whole)["logit"][0]
        self.assertTrue(torch.allclose(per_step, per_sample, atol=1e-6))

    def test_training_draws_at_most_max_labels_per_sample(self):
        batch = self._batch(range(4))
        counts = batch["aki"][2].diff()
        model = PerStep(self.dataset, model=models.MLP, max_labels_per_sample=2)
        y_true = model.train()(**batch)["y_true"]
        self.assertEqual(y_true[2].diff().tolist(), counts.clamp(max=2).tolist())
        y_true = model.eval()(**batch)["y_true"]
        self.assertEqual(y_true[2].diff().tolist(), counts.tolist())

    def test_evaluation_in_chunks_matches_one_pass(self):
        torch.manual_seed(0)
        model = PerStep(self.dataset, model=models.Transformer, chunk_size=5).eval()
        batch = self._batch()
        with torch.no_grad():
            chunked = model(**batch)
            model.chunk_size = 10_000
            whole = model(**batch)
        self.assertTrue(torch.allclose(chunked["logit"], whole["logit"], atol=1e-5))
        self.assertAlmostEqual(float(chunked["loss"]), float(whole["loss"]), places=5)

    def test_a_label_before_the_first_hour_gets_an_empty_step(self):
        samples = copy.deepcopy(self.samples[:2])
        for sample in samples:
            sample["dynamic"]["time"] = [h + 3 for h in sample["dynamic"]["time"]]
            sample["aki"] = {"time": [0, 3], "values": [0.0, 1.0]}
        dataset = _dataset(samples)
        model = PerStep(dataset, model=models.RNN).eval()
        with torch.no_grad():
            output = model(**self._batch(dataset=dataset))
        self.assertEqual(tuple(output["logit"].shape), (4, 1))
        self.assertTrue(bool(torch.isfinite(output["logit"]).all()))

    def test_regression_labels(self):
        samples = copy.deepcopy(self.samples)
        for sample in samples:
            sample["los"] = {
                "time": sample["aki"]["time"],
                "values": [float(len(sample["aki"]["time"]) - k) for k in range(
                    len(sample["aki"]["time"]))],
            }
            del sample["aki"]
        dataset = _dataset(samples, YAIBLengthOfStayMIMIC4(view="dense"))
        model = PerStep(dataset, model=models.Transformer)
        output = model(**self._batch(dataset=dataset))
        output["loss"].backward()
        self.assertEqual(model.model.mode, "regression")

    def test_trainer_scores_every_label(self):
        torch.manual_seed(0)
        model = PerStep(self.dataset, model=models.RNN)
        loader = get_dataloader(self.dataset, batch_size=4)
        with tempfile.TemporaryDirectory() as root:
            trainer = Trainer(model=model, metrics=["roc_auc"], output_path=root)
            trainer.train(train_dataloader=loader, epochs=1)
            scores = trainer.evaluate(loader)
        self.assertIn("roc_auc", scores)

    def test_the_inner_model_sees_one_label_per_sample(self):
        model = PerStep(self.dataset, model=models.MLP)
        self.assertEqual(model.model.mode, "binary")
        self.assertEqual(model.model.dataset.input_processors["dynamic"].schema(),
                         ("value", "mask"))
        sample = model.model.dataset[0]
        self.assertEqual(len(sample["dynamic"]), 2)
        self.assertEqual(tuple(sample["aki"].shape), (1,))

    def test_errors(self):
        with self.assertRaisesRegex(ValueError, "wrap it: PerStep\\(dataset, model=RNN\\)"):
            models.RNN(self.dataset)
        with self.assertRaisesRegex(ValueError, "predicts per step itself"):
            PerStep(self.dataset, model=models.RNN_V2)
        untimed = YAIBAKIMIMIC4(view="dense")
        untimed.input_schema = {
            **untimed.input_schema,
            "dynamic": ("dense_series", {"forward_fill": True}),
        }
        with self.assertRaisesRegex(ValueError, "dense_series field with time=True"):
            PerStep(_dataset(self.samples, untimed), model=models.RNN)
        with self.assertRaisesRegex(ValueError, "max_labels_per_sample"):
            PerStep(self.dataset, model=models.RNN, max_labels_per_sample=0)


def _with_samples(dataset, samples):
    """A dataset of ``samples`` processed by ``dataset``'s fitted processors."""
    from pyhealth.datasets import create_sample_dataset as create

    task = YAIBAKIMIMIC4(view="dense")
    other = create(
        samples,
        task.input_schema,
        task.output_schema,
        input_processors=dataset.input_processors,
        output_processors=dataset.output_processors,
    )
    other.view = dataset.view
    return other


if __name__ == "__main__":
    unittest.main()
