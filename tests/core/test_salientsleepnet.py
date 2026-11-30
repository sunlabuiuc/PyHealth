"""Tests for the SalientSleepNet model. All data is synthetic."""

import unittest

import numpy as np
import torch
import torch.nn.functional as F

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import SalientSleepNet, SleepKD
from pyhealth.models.salientsleepnet import _MMA, _MSE, _per_epoch_mean, _UUnit
from pyhealth.processors import MultiClassLabelProcessor
from pyhealth.trainer import Trainer

SEQ_LEN = 4
EPOCH_LEN = 3000  # 30 s at 100 Hz


def _dataset(n_samples=4, shape=(SEQ_LEN, 1, EPOCH_LEN)):
    rng = np.random.default_rng(0)
    samples = [
        {
            "patient_id": str(i),
            "signal": rng.standard_normal(shape).astype(np.float32),
            "label": rng.integers(0, 5, size=shape[0]),
        }
        for i in range(n_samples)
    ]
    return create_sample_dataset(
        samples=samples,
        input_schema={"signal": "tensor"},
        output_schema={"label": ("tensor", {"dtype": torch.long})},
    )


def _keras_parameter_count(model):
    # Keras counts BatchNorm's moving mean and variance as parameters.
    buffers = sum(
        b.numel()
        for name, b in model.named_buffers()
        if name.endswith(("running_mean", "running_var"))
    )
    return sum(p.numel() for p in model.parameters()) + buffers


class TestSalientSleepNet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.dataset = _dataset()
        cls.batch = next(iter(get_dataloader(cls.dataset, batch_size=2)))
        # The paper's 20-epoch input, deep enough for 5 units.
        cls.long_dataset = _dataset(n_samples=2, shape=(20, 1, EPOCH_LEN))
        # EEG and EOG, for the two-stream model.
        cls.two_channel_dataset = _dataset(n_samples=2, shape=(20, 2, EPOCH_LEN))

    def _model(self, **kwargs):
        kwargs.setdefault("n_units", 2)
        return SalientSleepNet(dataset=self.dataset, **kwargs)

    def test_parameter_counts_of_the_sleepkd_sizes(self):
        # 5 units: the SleepKD teacher (paper: 474,662); 3 and 2: the first
        # levels of it as teacher assistant and student.
        for n_units, count in ((5, 484_157), (3, 108_925), (2, 55_165)):
            with self.subTest(n_units=n_units):
                model = SalientSleepNet(dataset=self.long_dataset, n_units=n_units)
                self.assertEqual(_keras_parameter_count(model), count)

    def test_feature_sizes(self):
        # Epoch features: halved U-unit channels; sequence: 16 per MSE module.
        for n_units, epoch_dim, sequence_dim in ((5, 248, 80), (3, 56, 48), (2, 24, 32)):
            with self.subTest(n_units=n_units):
                model = SalientSleepNet(dataset=self.long_dataset, n_units=n_units)
                self.assertEqual(model.epoch_dim, epoch_dim)
                self.assertEqual(model.sequence_dim, sequence_dim)

    def test_u_unit_keeps_the_length_of_its_input(self):
        unit = _UUnit(3, 8, 4, depth=4, kernel_size=5, pool_size=3)
        for length in (37, 90, 100):
            with self.subTest(length=length):
                self.assertEqual(unit(torch.randn(2, 3, length)).shape, (2, 8, length))

    def test_per_epoch_mean_matches_adaptive_pooling(self):
        # Also for lengths the number of epochs doesn't divide, as at the
        # deepest level (31 points over 20 epochs).
        for length, seq_len in ((60, 20), (31, 20), (7, 3), (5, 20)):
            with self.subTest(length=length, seq_len=seq_len):
                x = torch.randn(2, 3, length)
                torch.testing.assert_close(
                    _per_epoch_mean(x, seq_len), F.adaptive_avg_pool1d(x, seq_len)
                )

    def test_mse_runs_one_branch_per_dilation(self):
        mse = _MSE(6, 4, kernel_size=5, dilations=(1, 2, 3, 4))
        self.assertEqual(len(mse.branches), 4)
        self.assertEqual([b.conv.dilation for b in mse.branches], [(1,), (2,), (3,), (4,)])
        self.assertEqual(mse(torch.randn(2, 6, 50)).shape, (2, 4, 50))

    def test_encode_returns_features_of_the_announced_sizes(self):
        model = self._model()
        out = model.encode(self.batch["signal"])
        self.assertEqual(out["epoch_feature"].shape, (2, SEQ_LEN, model.epoch_dim))
        self.assertEqual(out["sequence_feature"].shape, (2, SEQ_LEN, model.sequence_dim))
        self.assertEqual(out["logit"].shape, (2, SEQ_LEN, 5))

    def test_teacher_runs_on_the_papers_input(self):
        model = SalientSleepNet(dataset=self.long_dataset).eval()
        batch = next(iter(get_dataloader(self.long_dataset, batch_size=2)))
        with torch.no_grad():
            out = model(**batch)
        self.assertEqual(out["y_prob"].shape, (2 * 20, 5))

    def test_forward_flattens_epochs_and_backpropagates(self):
        model = self._model()
        out = model(**self.batch, embed=True)
        self.assertEqual(out["y_prob"].shape, (2 * SEQ_LEN, 5))
        self.assertEqual(out["y_true"].shape, (2 * SEQ_LEN,))
        self.assertEqual(out["embed"].shape, (2 * SEQ_LEN, model.sequence_dim))
        torch.testing.assert_close(out["y_prob"].sum(1), torch.ones(2 * SEQ_LEN))
        out["loss"].backward()
        self.assertIsNotNone(model.streams[0].encoder[0].first.conv.weight.grad)

    def test_later_epochs_inform_earlier_predictions(self):
        # The encoder spans the sequence: the first epoch's output sees the last.
        model = self._model().eval()
        x = self.batch["signal"].clone()
        before = model.encode(x)["logit"][:, 0]
        x[:, -1] += 1.0
        after = model.encode(x)["logit"][:, 0]
        self.assertFalse(torch.allclose(before, after))

    def test_class_weights_weight_the_cross_entropy(self):
        weights = (1.0, 1.8, 1.0, 1.2, 1.25)
        torch.manual_seed(2)
        model = self._model(class_weights=weights).eval()
        out = model(**self.batch)
        expected = F.cross_entropy(out["logit"], out["y_true"], weight=torch.tensor(weights))
        torch.testing.assert_close(out["loss"], expected)

    def test_trainer_scores_every_epoch_as_multiclass(self):
        model = self._model()
        self.assertIsInstance(model.label_processors["label"], MultiClassLabelProcessor)
        trainer = Trainer(
            model=model, metrics=["accuracy", "f1_macro"], enable_logging=False
        )
        loader = get_dataloader(self.dataset, batch_size=2)
        trainer.train(train_dataloader=loader, epochs=1)
        y_true, y_prob, _ = trainer.inference(loader)
        self.assertEqual(y_true.shape, (len(self.dataset) * SEQ_LEN,))
        self.assertEqual(y_prob.shape, (len(self.dataset) * SEQ_LEN, 5))
        scores = trainer.evaluate(loader)
        self.assertEqual(set(scores), {"accuracy", "f1_macro", "loss"})

    def test_sleepkd_distills_between_sizes(self):
        teacher = self._model(n_units=3)
        student = self._model(n_units=2)
        model = SleepKD(
            dataset=self.dataset,
            teacher=teacher,
            student=student,
            alpha=0.3,
            beta=0.2,
            gamma=0.4,
            delta=0.1,
        )
        out = model(**self.batch)
        self.assertEqual(
            sorted(k for k in out if k.startswith("loss_")),
            ["loss_epoch", "loss_hard", "loss_seq", "loss_soft"],
        )
        out["loss"].backward()
        self.assertIsNotNone(student.streams[0].encoder[0].first.conv.weight.grad)
        self.assertIsNone(teacher.streams[0].encoder[0].first.conv.weight.grad)

    def test_two_stream_model_size(self):
        # Paper: 948,795 parameters; each stream is the 5-unit model's body.
        model = SalientSleepNet(dataset=self.two_channel_dataset, two_stream=True)
        self.assertEqual(_keras_parameter_count(model), 967_785)
        self.assertEqual((model.epoch_dim, model.sequence_dim), (2 * 248, 2 * 80))

    def test_two_stream_reads_each_channel_with_its_own_stream(self):
        model = SalientSleepNet(
            dataset=self.two_channel_dataset, n_units=2, two_stream=True
        ).eval()
        x = next(iter(get_dataloader(self.two_channel_dataset, batch_size=2)))["signal"]
        with torch.no_grad():
            out = model.encode(x)
            self.assertEqual(out["logit"].shape, (2, 20, 5))
            self.assertEqual(out["epoch_feature"].shape, (2, 20, model.epoch_dim))
            # The EOG half of the features comes from channel 1 only.
            eog = x.clone()
            eog[:, :, 0] += 1.0
            half = model.epoch_dim // 2
            torch.testing.assert_close(
                model.encode(eog)["epoch_feature"][..., half:],
                out["epoch_feature"][..., half:],
            )

    def test_mma_fuses_then_reweights_channels(self):
        mma = _MMA(8)
        a, b = torch.randn(2, 8, 30), torch.randn(2, 8, 30)
        fused = a + b + a * b
        weights = torch.sigmoid(
            mma.excite(torch.relu(mma.squeeze(fused.mean(dim=-1))))
        )
        torch.testing.assert_close(mma(a, b), fused * weights[..., None])

    def test_two_stream_needs_two_channels(self):
        with self.assertRaises(ValueError):
            self._model(two_stream=True)

    def test_loads_checkpoints_from_before_the_streams(self):
        # Single-stream checkpoints had the stream modules at the top level.
        model = self._model()
        old = {k.replace("streams.0.", ""): v for k, v in model.state_dict().items()}
        loaded = self._model()
        loaded.load_state_dict(old)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(loaded.state_dict()[key], value)

    def test_rejects_inputs_too_short_for_the_units(self):
        # 4 epochs pool down to nothing inside the fifth U-unit.
        with self.assertRaises(ValueError):
            self._model(n_units=5)

    def test_rejects_inputs_without_an_epoch_axis(self):
        with self.assertRaises(ValueError):
            SalientSleepNet(dataset=_dataset(shape=(SEQ_LEN, EPOCH_LEN)), n_units=2)

    def test_rejects_bad_sizes(self):
        for kwargs in (
            {"n_units": 1},
            {"filters": (16,)},
            {"mse_filters": (16,)},
            {"depth": 1},
            {"class_weights": (1.0, 2.0)},
        ):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                self._model(**kwargs)


if __name__ == "__main__":
    unittest.main()
