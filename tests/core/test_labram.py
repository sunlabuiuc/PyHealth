"""Tests for the LaBraM model, on small synthetic signals."""

import argparse
import os
import tempfile
import unittest

import numpy as np
import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import LaBraM
from pyhealth.models.labram import (
    LABRAM_CHANNELS,
    MAX_TIME_PATCHES,
    N_SPATIAL_POSITIONS,
    LaBraMEncoder,
    channel_indices,
    drop_path,
    load_labram_state_dict,
)
from pyhealth.tasks.tuh_referential_tasks import TUH_REFERENTIAL_CHANNELS
from pyhealth.trainer import Trainer

# The 23 referential channels of the official TUAB and TUEV fine-tuning.
TUH_CHANNELS = list(TUH_REFERENTIAL_CHANNELS)
# A small configuration that keeps each test fast: 80-sample patches are
# reduced to 10 steps by the temporal encoder, times 4 filters = 40.
SMALL = {
    "embed_dim": 40,
    "depth": 2,
    "num_heads": 4,
    "temporal_conv_channels": 4,
    "patch_size": 80,
}
SMALL_CHANNELS = ["FP1", "FP2", "CZ"]


def _dataset(n_channels, n_times, mode="multiclass", n_samples=4, extra=None):
    """Build a tiny SampleDataset of random signals.

    Args:
        n_channels: Channels per signal.
        n_times: Time samples per signal.
        mode: Output schema of the label.
        n_samples: Number of samples.
        extra: Optional extra input field name added to every sample.

    Returns:
        The SampleDataset.
    """
    rng = np.random.default_rng(42)
    samples = []
    for i in range(n_samples):
        sample = {
            "patient_id": f"p{i}",
            "signal": (50 * rng.standard_normal((n_channels, n_times))).astype(
                np.float32
            ),
            "label": i % 3 if mode == "multiclass" else i % 2,
        }
        if extra is not None:
            sample[extra] = rng.standard_normal((2, 4, 4)).astype(np.float32)
        samples.append(sample)
    input_schema = {"signal": "tensor"}
    if extra is not None:
        input_schema[extra] = "tensor"
    return create_sample_dataset(
        samples=samples,
        input_schema=input_schema,
        output_schema={"label": mode},
        dataset_name="test_labram",
    )


def _batch(dataset, batch_size=4):
    return next(iter(get_dataloader(dataset, batch_size=batch_size, shuffle=False)))


def _official_checkpoint(encoder, path, prefix="student."):
    """Save ``encoder`` weights laid out like the official ``labram-base.pth``.

    The official file is a full pre-training checkpoint: weights under
    ``model`` with a ``student.`` prefix, no ``fc_norm``, entries used only by
    the pre-training, the argparse namespace and a NumPy scalar.
    """
    state = {
        prefix + key: value.clone()
        for key, value in encoder.state_dict().items()
        if not key.startswith("fc_norm.")
    }
    dim = encoder.embed_dim
    state[prefix + "mask_token"] = torch.zeros(1, 1, dim)
    state[prefix + "norm.weight"] = torch.ones(dim)
    state[prefix + "norm.bias"] = torch.zeros(dim)
    state[prefix + "lm_head.weight"] = torch.zeros(8, dim)
    state[prefix + "lm_head.bias"] = torch.zeros(8)
    state["lm_head.weight"] = torch.zeros(8, dim)
    state["logit_scale"] = torch.ones(())
    torch.save(
        {
            "model": state,
            "epoch": 49,
            "args": argparse.Namespace(lr=np.float64(5e-4), batch_size=64),
            "scaler": {"scale": np.float64(1.0)},
        },
        path,
    )


class TestLaBraMChannels(unittest.TestCase):
    def test_official_channel_list(self):
        self.assertEqual(len(LABRAM_CHANNELS), 136)
        self.assertEqual(len({name.upper() for name in LABRAM_CHANNELS}), 136)
        self.assertEqual(LABRAM_CHANNELS[0], "FP1")
        self.assertEqual(LABRAM_CHANNELS[N_SPATIAL_POSITIONS - 1], "P8-O2")

    def test_indices_follow_official_order_and_ignore_case(self):
        self.assertEqual(channel_indices(["FP1", "FPZ", "FP2"]), [1, 2, 3])
        self.assertEqual(channel_indices(["fp1", "Cz"]), channel_indices(["FP1", "CZ"]))
        indices = channel_indices(TUH_CHANNELS)
        self.assertEqual(len(set(indices)), 23)
        self.assertEqual([LABRAM_CHANNELS[i - 1] for i in indices], TUH_CHANNELS)

    def test_invalid_channel_names_raise(self):
        with self.assertRaisesRegex(ValueError, "Unknown channel"):
            channel_indices(["FP1", "EEG FP2-REF"])
        with self.assertRaisesRegex(ValueError, "duplicates"):
            channel_indices(["FP1", "fp1"])
        with self.assertRaisesRegex(ValueError, "empty"):
            channel_indices([])
        # The official list has 136 names for 128 embedding rows.
        with self.assertRaisesRegex(ValueError, "no pre-trained embedding"):
            channel_indices(["P4-O2"])


class TestLaBraMEncoder(unittest.TestCase):
    def test_base_parameter_names_match_official_checkpoint(self):
        encoder = LaBraMEncoder()
        keys = set(encoder.state_dict())
        expected = {
            "cls_token", "pos_embed", "time_embed", "fc_norm.weight", "fc_norm.bias",
        }  # fmt: skip
        for conv in ("conv1", "conv2", "conv3", "norm1", "norm2", "norm3"):
            expected |= {f"patch_embed.{conv}.weight", f"patch_embed.{conv}.bias"}
        block = (
            "gamma_1", "gamma_2", "norm1.weight", "norm1.bias", "attn.qkv.weight",
            "attn.q_norm.weight", "attn.q_norm.bias", "attn.k_norm.weight",
            "attn.k_norm.bias", "attn.proj.weight", "attn.proj.bias", "norm2.weight",
            "norm2.bias", "mlp.fc1.weight", "mlp.fc1.bias", "mlp.fc2.weight",
            "mlp.fc2.bias",
        )  # fmt: skip
        expected |= {f"blocks.{i}.{name}" for i in range(12) for name in block}
        self.assertEqual(keys, expected)
        shapes = encoder.state_dict()
        self.assertEqual(tuple(shapes["pos_embed"].shape), (1, 129, 200))
        self.assertEqual(tuple(shapes["time_embed"].shape), (1, 16, 200))
        self.assertEqual(tuple(shapes["patch_embed.conv1.weight"].shape), (8, 1, 1, 15))
        self.assertEqual(tuple(shapes["blocks.0.attn.qkv.weight"].shape), (600, 200))
        self.assertEqual(tuple(shapes["blocks.0.attn.q_norm.weight"].shape), (20,))

    def test_large_and_huge_sizes_build(self):
        for dim, conv in ((400, 16), (800, 32)):
            encoder = LaBraMEncoder(
                embed_dim=dim, depth=1, num_heads=16, temporal_conv_channels=conv
            )
            x = torch.randn(1, 2, 1, 200)
            out = encoder(x, torch.tensor([0, 1, 3]))
            self.assertEqual(tuple(out.shape), (1, dim))

    def test_embed_dim_must_match_temporal_encoder(self):
        with self.assertRaisesRegex(ValueError, "must equal"):
            LaBraMEncoder(embed_dim=128)

    def test_patch_tokens_and_pooled_output(self):
        torch.manual_seed(0)
        encoder = LaBraMEncoder(**SMALL).eval()
        x = torch.randn(2, 3, 5, 80)
        chans = torch.tensor([0] + channel_indices(SMALL_CHANNELS))
        with torch.no_grad():
            tokens = encoder(x, chans, return_patch_tokens=True)
            pooled = encoder(x, chans)
        self.assertEqual(tuple(tokens.shape), (2, 15, 40))
        self.assertEqual(tuple(pooled.shape), (2, 40))

    def test_output_depends_on_channel_names_and_order(self):
        torch.manual_seed(0)
        encoder = LaBraMEncoder(**SMALL).eval()
        x = torch.randn(2, 3, 5, 80)
        with torch.no_grad():
            first = encoder(x, torch.tensor([0, 1, 3, 42]))
            other = encoder(x, torch.tensor([0, 1, 3, 43]))
            # Permuting the channels with their names leaves the mean of the
            # patch tokens unchanged: the model has no fixed montage.
            permuted = encoder(x[:, [2, 0, 1]], torch.tensor([0, 42, 1, 3]))
        self.assertFalse(torch.allclose(first, other, atol=1e-6))
        torch.testing.assert_close(first, permuted, atol=1e-5, rtol=1e-5)

    def test_shape_errors(self):
        encoder = LaBraMEncoder(**SMALL)
        chans = torch.tensor([0, 1, 3, 42])
        with self.assertRaisesRegex(ValueError, "patches of 80 samples"):
            encoder(torch.randn(1, 3, 2, 100), chans)
        with self.assertRaisesRegex(ValueError, "temporal embedding"):
            encoder(torch.randn(1, 3, MAX_TIME_PATCHES + 1, 80), chans)
        with self.assertRaisesRegex(ValueError, "input_chans"):
            encoder(torch.randn(1, 2, 2, 80), chans)

    def test_drop_path(self):
        x = torch.ones(1000, 3)
        self.assertIs(drop_path(x, 0.5, training=False), x)
        self.assertIs(drop_path(x, 0.0, training=True), x)
        torch.manual_seed(0)
        out = drop_path(x, 0.5, training=True)
        # A sample is dropped whole, and kept samples are rescaled.
        self.assertTrue(bool(((out == 0).all(dim=1) | (out == 2).all(dim=1)).all()))
        self.assertAlmostEqual(out.mean().item(), 1.0, delta=0.15)
        self.assertTrue(bool((drop_path(x, 1.0, training=True) == 0).all()))


class TestLaBraM(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.dataset = _dataset(n_channels=3, n_times=400)
        self.model = LaBraM(dataset=self.dataset, ch_names=SMALL_CHANNELS, **SMALL)

    def _check_base_defaults(self, n_times):
        dataset = _dataset(23, n_times, n_samples=3)
        model = LaBraM(dataset=dataset, ch_names=TUH_CHANNELS).eval()
        self.assertEqual(model.embedding_dim, 200)
        self.assertEqual(len(model.encoder.blocks), 12)
        with torch.no_grad():
            out = model(**_batch(dataset, batch_size=2), embed=True)
        self.assertEqual(tuple(out["logit"].shape), (2, 3))
        self.assertEqual(tuple(out["y_prob"].shape), (2, 3))
        self.assertEqual(tuple(out["embed"].shape), (2, 200))
        self.assertEqual(out["loss"].dim(), 0)

    def test_base_defaults_on_tuab_windows(self):
        # 23 referential channels, 10 s at 200 Hz.
        self._check_base_defaults(2000)

    def test_base_defaults_on_tuev_windows(self):
        # 23 referential channels, 5 s at 200 Hz.
        self._check_base_defaults(1000)

    def test_several_configurations_and_channel_lists(self):
        cases = (
            (["CZ"], 80, dict(SMALL)),
            (["O1", "OZ", "O2", "PZ", "FZ"], 160, dict(SMALL, depth=1)),
            (TUH_CHANNELS, 80 * MAX_TIME_PATCHES, dict(SMALL, num_heads=2)),
            (["T3", "T4"], 240, dict(SMALL, embed_dim=80, temporal_conv_channels=8)),
        )
        for ch_names, n_times, config in cases:
            with self.subTest(ch_names=ch_names, n_times=n_times):
                dataset = _dataset(len(ch_names), n_times)
                model = LaBraM(dataset=dataset, ch_names=ch_names, **config)
                out = model(**_batch(dataset), embed=True)
                self.assertEqual(tuple(out["logit"].shape), (4, 3))
                self.assertEqual(tuple(out["embed"].shape), (4, config["embed_dim"]))

    def test_forward_multiclass_outputs(self):
        out = self.model(**_batch(self.dataset))
        self.assertEqual(set(out), {"loss", "y_prob", "y_true", "logit"})
        self.assertEqual(out["loss"].dim(), 0)
        self.assertEqual(tuple(out["logit"].shape), (4, 3))
        torch.testing.assert_close(out["y_prob"].sum(dim=1), torch.ones(4))

    def test_forward_binary_outputs(self):
        dataset = _dataset(3, 400, mode="binary")
        model = LaBraM(dataset=dataset, ch_names=SMALL_CHANNELS, **SMALL)
        out = model(**_batch(dataset))
        self.assertEqual(tuple(out["y_prob"].shape), (4, 1))
        self.assertTrue(bool(((out["y_prob"] >= 0) & (out["y_prob"] <= 1)).all()))

    def test_forward_without_label_skips_loss(self):
        batch = _batch(self.dataset)
        del batch["label"]
        self.model.eval()
        out = self.model(**batch)
        self.assertEqual(set(out), {"y_prob", "logit"})

    def test_get_embeddings_matches_forward(self):
        self.model.eval()
        batch = _batch(self.dataset)
        with torch.no_grad():
            emb = self.model.get_embeddings(**batch)
            out = self.model(**batch, embed=True)
        self.assertEqual(set(emb), {"embeddings"})
        self.assertEqual(tuple(emb["embeddings"].shape), (4, 40))
        torch.testing.assert_close(emb["embeddings"], out["embed"])

    def test_backward_reaches_every_parameter(self):
        out = self.model(**_batch(self.dataset))
        out["loss"].backward()
        for name, param in self.model.named_parameters():
            if name == "_dummy_param":
                continue
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(bool(torch.isfinite(param.grad).all()), name)
        # Only the rows of the electrodes in use (and the class token) learn.
        grad = self.model.encoder.pos_embed.grad[0].abs().sum(dim=1)
        used = set(self.model.input_chans.tolist())
        for row in range(N_SPATIAL_POSITIONS + 1):
            self.assertEqual(bool(grad[row] > 0), row in used, row)

    def test_signal_is_divided_by_signal_scale(self):
        raw = LaBraM(
            dataset=self.dataset, ch_names=SMALL_CHANNELS, signal_scale=1.0, **SMALL
        )
        raw.load_state_dict(self.model.state_dict())
        self.model.eval()
        raw.eval()
        batch = _batch(self.dataset)
        scaled = dict(batch, signal=batch["signal"] / 100)
        with torch.no_grad():
            torch.testing.assert_close(
                self.model(**batch)["logit"], raw(**scaled)["logit"]
            )
        with self.assertRaisesRegex(ValueError, "signal_scale"):
            LaBraM(
                dataset=self.dataset, ch_names=SMALL_CHANNELS, signal_scale=0, **SMALL
            )

    def test_unknown_channel_raises(self):
        with self.assertRaisesRegex(ValueError, "Unknown channel"):
            LaBraM(dataset=self.dataset, ch_names=["FP1", "FP2", "XX"], **SMALL)

    def test_channel_count_mismatch_raises(self):
        with self.assertRaisesRegex(ValueError, "3 channels but ch_names has 2"):
            LaBraM(dataset=self.dataset, ch_names=["FP1", "FP2"], **SMALL)

    def test_window_longer_than_16_patches_raises(self):
        dataset = _dataset(3, 80 * (MAX_TIME_PATCHES + 1))
        with self.assertRaisesRegex(ValueError, "temporal positions"):
            LaBraM(dataset=dataset, ch_names=SMALL_CHANNELS, **SMALL)

    def test_duration_not_multiple_of_patch_size_raises(self):
        for n_times in (79, 81, 390):
            with self.subTest(n_times=n_times):
                dataset = _dataset(3, n_times)
                with self.assertRaisesRegex(ValueError, "multiple of patch_size"):
                    LaBraM(dataset=dataset, ch_names=SMALL_CHANNELS, **SMALL)

    def test_batch_of_another_shape_raises(self):
        batch = _batch(self.dataset)
        batch["signal"] = batch["signal"][:, :, :399]
        with self.assertRaisesRegex(ValueError, "multiple of patch_size"):
            self.model(**batch)
        batch["signal"] = torch.zeros(4, 2, 400)
        with self.assertRaisesRegex(ValueError, "2 channels"):
            self.model(**batch)

    def test_signal_of_one_dimension_raises(self):
        dataset = create_sample_dataset(
            samples=[
                {"patient_id": f"p{i}", "signal": np.zeros(400, np.float32), "label": i}
                for i in range(3)
            ],
            input_schema={"signal": "tensor"},
            output_schema={"label": "multiclass"},
            dataset_name="test_labram",
        )
        with self.assertRaisesRegex(ValueError, r"expects a \(channels, time\)"):
            LaBraM(dataset=dataset, ch_names=["CZ"], **SMALL)

    def test_several_label_keys_raise(self):
        dataset = create_sample_dataset(
            samples=[
                {
                    "patient_id": f"p{i}",
                    "signal": np.zeros((3, 400), np.float32),
                    "label": i % 3,
                    "other": i % 2,
                }
                for i in range(4)
            ],
            input_schema={"signal": "tensor"},
            output_schema={"label": "multiclass", "other": "binary"},
            dataset_name="test_labram",
        )
        with self.assertRaisesRegex(ValueError, "one label key"):
            LaBraM(dataset=dataset, ch_names=SMALL_CHANNELS, **SMALL)

    def test_several_signal_keys_raise(self):
        dataset = _dataset(3, 400, extra="second_signal")
        with self.assertRaisesRegex(ValueError, "one signal feature key"):
            LaBraM(dataset=dataset, ch_names=SMALL_CHANNELS, **SMALL)

    def test_stft_feature_is_ignored(self):
        dataset = _dataset(3, 400, extra="stft")
        model = LaBraM(dataset=dataset, ch_names=SMALL_CHANNELS, **SMALL)
        self.assertEqual(model.feature_keys, ["signal"])
        self.assertEqual(tuple(model(**_batch(dataset))["logit"].shape), (4, 3))

    def test_eval_mode_is_deterministic_and_train_mode_drops_paths(self):
        batch = _batch(self.dataset)
        self.model.eval()
        with torch.no_grad():
            torch.testing.assert_close(
                self.model(**batch, embed=True)["embed"],
                self.model(**batch, embed=True)["embed"],
            )
        model = LaBraM(
            dataset=self.dataset, ch_names=SMALL_CHANNELS, drop_path_rate=0.5, **SMALL
        ).train()
        with torch.no_grad():
            first = model(**batch, embed=True)["embed"]
            second = model(**batch, embed=True)["embed"]
        self.assertFalse(torch.allclose(first, second))

    def test_state_dict_round_trip(self):
        clone = LaBraM(dataset=self.dataset, ch_names=SMALL_CHANNELS, **SMALL)
        clone.load_state_dict(self.model.state_dict())
        self.model.eval()
        clone.eval()
        batch = _batch(self.dataset)
        with torch.no_grad():
            torch.testing.assert_close(
                self.model(**batch)["logit"], clone(**batch)["logit"]
            )

    def test_trainer_runs_one_epoch(self):
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        trainer = Trainer(model=self.model, device="cpu", enable_logging=False)
        trainer.train(train_dataloader=loader, val_dataloader=loader, epochs=1)
        self.assertTrue(np.isfinite(trainer.evaluate(loader)["loss"]))


class TestLaBraMCheckpoint(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.dataset = _dataset(n_channels=3, n_times=400)
        self.model = LaBraM(dataset=self.dataset, ch_names=SMALL_CHANNELS, **SMALL)
        torch.manual_seed(1)
        self.source = LaBraMEncoder(**SMALL)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "labram.pth")

    def _assert_encoder_loaded(self):
        loaded = self.model.encoder.state_dict()
        for key, value in self.source.state_dict().items():
            if not key.startswith("fc_norm."):
                torch.testing.assert_close(loaded[key], value, msg=key)

    def test_official_layout_loads(self):
        _official_checkpoint(self.source, self.path)
        state = load_labram_state_dict(self.path)
        self.assertEqual(
            set(state),
            {k for k in self.source.state_dict() if not k.startswith("fc_norm.")},
        )
        head = self.model.head.weight.clone()
        self.model.load_pretrained_weights(self.path)
        self._assert_encoder_loaded()
        torch.testing.assert_close(self.model.head.weight, head)

    def test_plain_state_dict_loads(self):
        torch.save(self.source.state_dict(), self.path)
        self.model.load_pretrained_weights(self.path, strict=True)
        self._assert_encoder_loaded()

    def test_strict_rejects_checkpoint_without_fc_norm(self):
        _official_checkpoint(self.source, self.path)
        with self.assertRaisesRegex(RuntimeError, "fc_norm"):
            self.model.load_pretrained_weights(self.path, strict=True)

    def test_other_configuration_raises(self):
        _official_checkpoint(LaBraMEncoder(**dict(SMALL, depth=3)), self.path)
        with self.assertRaisesRegex(RuntimeError, "unexpected"):
            self.model.load_pretrained_weights(self.path)
        _official_checkpoint(LaBraMEncoder(**dict(SMALL, depth=1)), self.path)
        with self.assertRaisesRegex(RuntimeError, "missing"):
            self.model.load_pretrained_weights(self.path)
        wider = LaBraMEncoder(**dict(SMALL, embed_dim=80, temporal_conv_channels=8))
        _official_checkpoint(wider, self.path)
        with self.assertRaisesRegex(RuntimeError, "size mismatch"):
            self.model.load_pretrained_weights(self.path)

    def test_file_without_encoder_weights_raises(self):
        torch.save({"model": {"lm_head.weight": torch.zeros(2, 2)}}, self.path)
        with self.assertRaisesRegex(ValueError, "No LaBraM encoder weight"):
            load_labram_state_dict(self.path)

    def test_pickled_code_is_not_executed(self):
        # The loader stays in weights_only mode: an object outside the
        # allowed data types is refused instead of being unpickled.
        torch.save({"model": {}, "args": tempfile.TemporaryDirectory}, self.path)
        with self.assertRaises(Exception) as caught:
            load_labram_state_dict(self.path)
        self.assertIn("Weights only load failed", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
