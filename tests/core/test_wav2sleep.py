"""Tests for the Wav2Sleep model. All data is synthetic.

Authors: Tejaswi Tripathi (tejaswi7), Jason Fu (jfu35) and Harshil
    Koyyalamudy (hk57), University of Illinois Urbana-Champaign
"""

import unittest

import numpy as np
import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import Wav2Sleep
from pyhealth.models.wav2sleep import EpochMixer, SequenceMixer, SignalEncoder
from pyhealth.processors import MultiClassLabelProcessor
from pyhealth.trainer import Trainer

SEQ_LEN = 8
ECG_LEN = 64
THX_LEN = 16


def _dataset(n_samples=4, ecg_shape=(SEQ_LEN, ECG_LEN), thx_shape=(SEQ_LEN, THX_LEN)):
    rng = np.random.default_rng(0)
    samples = []
    for i in range(n_samples):
        label = rng.integers(0, 4, size=SEQ_LEN)
        label[-2:] = -1
        samples.append(
            {
                "patient_id": str(i),
                "ecg": rng.standard_normal(ecg_shape).astype(np.float32),
                "thx": rng.standard_normal(thx_shape).astype(np.float32),
                "label": label,
            }
        )
    return create_sample_dataset(
        samples=samples,
        input_schema={"ecg": "tensor", "thx": "tensor"},
        output_schema={"label": ("tensor", {"dtype": torch.long})},
    )


class TestWav2SleepBlocks(unittest.TestCase):
    def test_signal_encoder_gives_one_feature_per_epoch(self):
        for epoch_len in (16, 256, 1024):
            encoder = SignalEncoder(epoch_len=epoch_len, feature_dim=32)
            out = encoder(torch.randn(2, 3, epoch_len))
            self.assertEqual(out.shape, (2, 3, 32))

    def test_signal_encoder_channels_double_every_other_block(self):
        encoder = SignalEncoder(epoch_len=1024)
        channels = [block.residual.out_channels for block in encoder.blocks]
        self.assertEqual(channels, [16, 16, 32, 32, 64, 64, 128, 128])
        self.assertEqual(encoder.epoch_dim, 4 * 128)

    def test_signal_encoder_rejects_epoch_len_not_a_power_of_two(self):
        with self.assertRaises(ValueError):
            SignalEncoder(epoch_len=1000)

    def test_epoch_mixer_ignores_missing_signals(self):
        torch.manual_seed(0)
        mixer = EpochMixer(feature_dim=16, n_heads=4).eval()
        z = torch.randn(2, 5, 3, 16)
        missing = torch.tensor([[False, True, False], [False, False, True]])
        before = mixer(z, missing)
        z[0, :, 1] = 100.0
        z[1, :, 2] = -100.0
        torch.testing.assert_close(mixer(z, missing), before)

    def test_sequence_mixer_is_not_causal(self):
        torch.manual_seed(0)
        mixer = SequenceMixer(feature_dim=8, n_dilations=3).eval()
        x = torch.randn(1, 20, 8)
        before = mixer(x)[:, 0]
        x[:, -1] += 1.0
        self.assertFalse(torch.allclose(mixer(x)[:, 0], before))

    def test_sequence_mixer_rejects_even_kernel(self):
        with self.assertRaises(ValueError):
            SequenceMixer(kernel_size=4)


class TestWav2Sleep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.dataset = _dataset()
        cls.batch = next(iter(get_dataloader(cls.dataset, batch_size=2)))

    def _model(self, **kwargs):
        kwargs.setdefault("feature_dim", 16)
        kwargs.setdefault("n_heads", 4)
        kwargs.setdefault("mixer_ff_dim", 32)
        kwargs.setdefault("n_dilations", 3)
        return Wav2Sleep(dataset=self.dataset, **kwargs)

    def test_forward_keeps_scored_epochs_and_backpropagates(self):
        model = self._model()
        out = model(**self.batch, embed=True)
        n_scored = 2 * (SEQ_LEN - 2)
        self.assertEqual(out["y_prob"].shape, (n_scored, 4))
        self.assertEqual(out["logit"].shape, (n_scored, 4))
        self.assertEqual(out["y_true"].shape, (n_scored,))
        self.assertEqual(out["embed"].shape, (n_scored, 16))
        self.assertTrue((out["y_true"] >= 0).all())
        torch.testing.assert_close(out["y_prob"].sum(1), torch.ones(n_scored))
        out["loss"].backward()
        for key in ("ecg", "thx"):
            grad = model.encoders[key].linear.weight.grad
            self.assertIsNotNone(grad)

    def test_no_scored_epochs_gives_zero_loss(self):
        model = self._model()
        batch = dict(self.batch, label=torch.full_like(self.batch["label"], -1))
        out = model(**batch)
        self.assertEqual(out["y_true"].numel(), 0)
        self.assertEqual(out["loss"].item(), 0.0)
        out["loss"].backward()

    def test_nan_signal_is_treated_as_missing(self):
        model = self._model().eval()
        batch = dict(self.batch, thx=torch.full_like(self.batch["thx"], float("nan")))
        with torch.no_grad():
            nan_out = model(**batch)["logit"]
            subset_out = model(**self.batch, use_signals=["ecg"])["logit"]
        self.assertFalse(torch.isnan(nan_out).any())
        torch.testing.assert_close(nan_out, subset_out)

    def test_signal_subsets_change_the_prediction(self):
        model = self._model().eval()
        with torch.no_grad():
            both = model(**self.batch)["logit"]
            ecg = model(**self.batch, use_signals=["ecg"])["logit"]
        self.assertFalse(torch.allclose(both, ecg))

    def test_rejects_a_sample_without_signals(self):
        model = self._model()
        with self.assertRaises(ValueError):
            model(**self.batch, use_signals=[])

    def test_rejects_unknown_use_signals(self):
        model = self._model()
        with self.assertRaisesRegex(ValueError, "ekg"):
            model(**self.batch, use_signals=["ekg"])

    def test_rejects_labels_out_of_range(self):
        model = self._model()
        batch = dict(self.batch)
        batch["label"] = batch["label"].clone()
        batch["label"][0, 0] = 4
        with self.assertRaisesRegex(ValueError, "n_classes"):
            model(**batch)

    def test_state_dict_round_trip_gives_the_same_output(self):
        model = self._model().eval()
        restored = self._model().eval()
        restored.load_state_dict(model.state_dict())
        with torch.no_grad():
            torch.testing.assert_close(
                model(**self.batch)["logit"], restored(**self.batch)["logit"]
            )

    def test_eval_is_deterministic(self):
        model = self._model().eval()
        with torch.no_grad():
            first = model(**self.batch)["logit"]
            second = model(**self.batch)["logit"]
        torch.testing.assert_close(first, second)

    def test_fixed_masking_follows_mask_probs(self):
        torch.manual_seed(0)
        model = self._model(mask_probs={"ecg": 0.2, "thx": 0.7})
        missing = model._mask(torch.zeros(20_000, 2, dtype=torch.bool))
        self.assertFalse(missing.all(dim=1).any())
        rate = missing.float().mean(0)
        self.assertAlmostEqual(rate[0].item(), 0.2 - 0.2 * 0.7, delta=0.02)
        self.assertAlmostEqual(rate[1].item(), 0.7, delta=0.02)

    def test_masking_never_restores_a_missing_signal(self):
        torch.manual_seed(0)
        for masking in ("fixed", "subset"):
            model = self._model(masking=masking)
            missing = torch.zeros(1000, 2, dtype=torch.bool)
            missing[:500, 0] = True
            out = model._mask(missing)
            self.assertTrue(out[:500, 0].all())
            self.assertFalse(out[:500, 1].any())
            self.assertFalse(out.all(dim=1).any())

    def test_subset_masking_is_uniform_over_non_empty_subsets(self):
        torch.manual_seed(0)
        model = self._model(masking="subset")
        missing = model._mask(torch.zeros(30_000, 2, dtype=torch.bool))
        codes = (~missing[:, 0]).long() + 2 * (~missing[:, 1]).long()
        freqs = torch.bincount(codes, minlength=4).float() / len(codes)
        self.assertEqual(freqs[0].item(), 0.0)
        for f in freqs[1:]:
            self.assertAlmostEqual(f.item(), 1 / 3, delta=0.02)

    def test_masking_none_keeps_every_signal_in_training(self):
        torch.manual_seed(0)
        model = self._model(masking="none", flip_polarity=False, dropout=0.0)
        model.train()
        with torch.no_grad():
            train_out = model(**self.batch)["logit"]
            model.eval()
            eval_out = model(**self.batch)["logit"]
        torch.testing.assert_close(train_out, eval_out)

    def test_trainer_scores_epochs_with_cohen_kappa(self):
        model = self._model()
        self.assertIsInstance(model.label_processors["label"], MultiClassLabelProcessor)
        trainer = Trainer(
            model=model, metrics=["accuracy", "cohen_kappa"], enable_logging=False
        )
        loader = get_dataloader(self.dataset, batch_size=2)
        trainer.train(train_dataloader=loader, epochs=1)
        y_true, y_prob, _ = trainer.inference(loader)
        n_scored = len(self.dataset) * (SEQ_LEN - 2)
        self.assertEqual(y_true.shape, (n_scored,))
        self.assertEqual(y_prob.shape, (n_scored, 4))
        scores = trainer.evaluate(loader)
        self.assertEqual(set(scores), {"accuracy", "cohen_kappa", "loss"})

    def test_rejects_inputs_without_an_epoch_axis(self):
        with self.assertRaises(ValueError):
            Wav2Sleep(dataset=_dataset(ecg_shape=(SEQ_LEN * ECG_LEN,)))

    def test_rejects_signals_of_different_lengths(self):
        with self.assertRaises(ValueError):
            Wav2Sleep(dataset=_dataset(thx_shape=(SEQ_LEN + 1, THX_LEN)))

    def test_rejects_unknown_mask_probs_and_masking(self):
        with self.assertRaises(ValueError):
            self._model(mask_probs={"ppg": 0.1})
        with self.assertRaises(ValueError):
            self._model(masking="random")


if __name__ == "__main__":
    unittest.main()
