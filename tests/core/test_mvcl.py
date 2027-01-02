import io
import logging
import math
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import (
    MultiViewContrastiveModel,
    MultiViewContrastiveTimeSeriesModel,
)
from pyhealth.trainer import Trainer

VIEWS = ("xt", "xd", "xf")


def _dataset(labels, mode="multiclass"):
    """Four short samples per label list; ``labels=None`` gives no label."""
    generator = torch.Generator().manual_seed(0)
    n = 4 if labels is None else len(labels)
    samples = []
    for i in range(n):
        sample = {"patient_id": f"p{i}"}
        for view in VIEWS:
            sample[view] = torch.randn(12, 1, generator=generator)
        if labels is not None:
            sample["label"] = labels[i]
        samples.append(sample)
    return create_sample_dataset(
        samples,
        input_schema={view: "tensor" for view in VIEWS},
        output_schema={} if labels is None else {"label": mode},
    )


def _batch(dataset, batch_size=4):
    return next(iter(get_dataloader(dataset, batch_size=batch_size)))


def _time_series(dataset, **kwargs):
    return MultiViewContrastiveTimeSeriesModel(dataset, hidden_dim=16, **kwargs)


def _generic(dataset, **kwargs):
    return MultiViewContrastiveModel(
        dataset,
        encoders=nn.ModuleDict({v: nn.Linear(16, 16) for v in VIEWS}),
        projectors=nn.ModuleDict({v: nn.Linear(1, 16) for v in VIEWS}),
        augmentations={v: lambda x: x + 0.1 * torch.randn_like(x) for v in VIEWS},
        hidden_dim=16,
        **kwargs,
    )


REFERENCE = 1.094053


class _ModelTests:
    """Tests shared by both MVCL models; subclasses set ``build``."""

    embedding_keys: tuple[str, ...]

    def setUp(self):
        torch.manual_seed(0)
        self.dataset = _dataset([0, 1, 2, 0])

    def _assert_finite_grads(self, model, loss, prefix):
        loss.backward()
        grads = {
            name: p.grad
            for name, p in model.named_parameters()
            if p.grad is not None
        }
        self.assertTrue(any(name.startswith(prefix) for name in grads))
        for name, grad in grads.items():
            self.assertTrue(torch.isfinite(grad).all(), name)

    def test_pretrain_forward_and_backward(self):
        model = self.build(self.dataset)
        self.assertIsNone(model.mode)
        output = model(**_batch(self.dataset))
        self.assertEqual(set(output), {"loss", *self.embedding_keys})
        for key in self.embedding_keys:
            self.assertEqual(output[key].shape, (4, 16))
        self.assertTrue(torch.isfinite(output["loss"]))
        self._assert_finite_grads(model, output["loss"], "fusion_mha.")

    def test_finetune_forward_and_backward(self):
        model = self.build(self.dataset, training_stage="finetune")
        self.assertEqual(model.mode, "multiclass")
        output = model(**_batch(self.dataset))
        self.assertEqual(set(output), {"loss", "logit", "y_prob", "y_true"})
        self.assertEqual(output["logit"].shape, (4, 3))
        torch.testing.assert_close(output["y_prob"].sum(dim=1), torch.ones(4))
        self._assert_finite_grads(model, output["loss"], "classifier.")

    def test_finetune_without_label_in_batch(self):
        model = self.build(self.dataset, training_stage="finetune")
        batch = _batch(self.dataset)
        del batch["label"]
        self.assertEqual(set(model(**batch)), {"logit", "y_prob"})

    def test_binary_label(self):
        dataset = _dataset([0, 1, 0, 1], mode="binary")
        model = self.build(dataset, training_stage="finetune")
        self.assertEqual(model.mode, "binary")
        output = model(**_batch(dataset))
        self.assertEqual(output["logit"].shape, (4, 1))
        self.assertTrue(((output["y_prob"] >= 0) & (output["y_prob"] <= 1)).all())
        self._assert_finite_grads(model, output["loss"], "classifier.")

    def test_batch_of_one(self):
        model = self.build(self.dataset)
        batch = _batch(self.dataset, batch_size=1)
        for stage in ("pretrain", "finetune"):
            model.set_stage(stage)
            self.assertTrue(torch.isfinite(model(**batch)["loss"]), stage)

    def test_unlabeled_dataset_can_pretrain_but_not_finetune(self):
        dataset = _dataset(None)
        model = self.build(dataset)
        self.assertTrue(torch.isfinite(model(**_batch(dataset))["loss"]))
        with self.assertRaises(ValueError):
            model.set_stage("finetune")

    def test_unknown_stage(self):
        with self.assertRaises(ValueError):
            self.build(self.dataset).set_stage("linear_probe")

    def test_save_and_load_state(self):
        model = self.build(self.dataset, training_stage="finetune").eval()
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        buffer.seek(0)
        restored = self.build(self.dataset, training_stage="finetune").eval()
        restored.load_state_dict(torch.load(buffer, weights_only=True))
        batch = _batch(self.dataset)
        with torch.no_grad():
            torch.testing.assert_close(
                restored(**batch)["logit"], model(**batch)["logit"]
            )

    def test_load_pretrained_encoder_across_label_sets(self):
        source = self.build(self.dataset)
        target_dataset = _dataset([0, 1, 0, 1])
        target = self.build(target_dataset, training_stage="finetune")
        head_before = {
            key: value.clone()
            for key, value in target.state_dict().items()
            if key.startswith("classifier")
        }

        target.load_pretrained_encoder(source)

        source_state = source.state_dict()
        for key, value in target.state_dict().items():
            if key.startswith("classifier"):
                torch.testing.assert_close(value, head_before[key])
            else:
                torch.testing.assert_close(value, source_state[key])
        self.assertEqual(target(**_batch(target_dataset))["logit"].shape, (4, 2))


class TestMultiViewContrastiveTimeSeriesModel(_ModelTests, unittest.TestCase):
    build = staticmethod(_time_series)
    embedding_keys = ("z_t", "z_d", "z_f")

    def test_load_pretrained_encoder_rejects_other_architecture(self):
        source = MultiViewContrastiveTimeSeriesModel(self.dataset, hidden_dim=32)
        with self.assertRaises(ValueError):
            _time_series(self.dataset).load_pretrained_encoder(source)


class TestMultiViewContrastiveModel(_ModelTests, unittest.TestCase):
    build = staticmethod(_generic)
    embedding_keys = ("z_xt", "z_xd", "z_xf")

    def test_load_pretrained_encoder_rejects_other_architecture(self):
        with self.assertRaises(ValueError):
            _generic(self.dataset).load_pretrained_encoder(_time_series(self.dataset))

    def test_views_must_match(self):
        with self.assertRaises(ValueError):
            MultiViewContrastiveModel(
                self.dataset,
                encoders=nn.ModuleDict({"xt": nn.Linear(16, 16)}),
                projectors=nn.ModuleDict({"xd": nn.Linear(1, 16)}),
                augmentations={"xt": lambda x: x},
            )


class TestStagesWithTrainer(unittest.TestCase):
    """``set_stage`` is all that ``Trainer`` needs to run both stages."""

    def setUp(self):
        torch.manual_seed(0)
        self.loader = get_dataloader(_dataset([0, 1, 0, 1]), batch_size=2)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        # Trainer adds file handlers; close them so the folder can be removed.
        self.addCleanup(self._close_log_handlers)

    @staticmethod
    def _close_log_handlers():
        logger = logging.getLogger("pyhealth.trainer")
        for handler in list(logger.handlers):
            if isinstance(handler, logging.FileHandler):
                handler.close()
                logger.removeHandler(handler)

    def _train(self, model, stage):
        model.set_stage(stage)
        trainer = Trainer(
            model=model,
            device="cpu",
            output_path=self.tmp.name,
            exp_name=stage,
            metrics=["accuracy"],
        )
        trainer.train(
            self.loader,
            val_dataloader=self.loader,
            epochs=1,
            monitor="loss",
            monitor_criterion="min",
        )
        self.assertTrue((Path(self.tmp.name) / stage / "best.ckpt").exists())
        return trainer.evaluate(self.loader)

    def test_pretrain_then_finetune(self):
        for build in (_time_series, _generic):
            source = build(_dataset([0, 1, 0, 1]))
            self.assertEqual(set(self._train(source, "pretrain")), {"loss"})
            target = build(_dataset([0, 1, 0, 1]))
            target.load_pretrained_encoder(source)
            scores = self._train(target, "finetune")
            self.assertEqual(set(scores), {"accuracy", "loss"})


class TestNTXentLoss(unittest.TestCase):
    def test_matches_hand_computed_value(self):
        model = _time_series(_dataset([0, 1, 0, 1]))
        # Two orthogonal samples, each identical to its augmented copy: every
        # anchor has similarity 1 with its positive and 0 with both negatives.
        z = torch.tensor([[2.0, 0.0], [0.0, 3.0]])
        tau = 0.5
        expected = math.log(math.exp(1 / tau) + 2) - 1 / tau
        self.assertAlmostEqual(model.ntxent_loss(z, z, tau).item(), expected, places=6)

    def test_matches_reference_value(self):
        # Reference from pytorch_metric_learning 2.9.0:
        # SelfSupervisedLoss(NTXentLoss(temperature=0.07))(zis, zjs)
        model = _time_series(_dataset([0, 1, 0, 1]))
        zis = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
        zjs = torch.tensor([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0]])
        self.assertAlmostEqual(
            model.ntxent_loss(zis, zjs, 0.07).item(), REFERENCE, places=4
        )


if __name__ == "__main__":
    unittest.main()
