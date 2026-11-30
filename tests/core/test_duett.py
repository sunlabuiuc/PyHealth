"""Offline CPU tests for DuETT; tiny synthetic tensors, no patient data.

Author: Orlando Xie (UIUC NetID: ox2).
Paper: DuETT: Dual Event Time Transformer for Electronic Health Records.
https://proceedings.mlr.press/v219/labach23a.html
"""

import copy
import io
import json
import math
import runpy
import sys
import tempfile
import unittest
from argparse import Namespace
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import DuETT, DuETTEncoder, DuETTLayer
from pyhealth.models.duett import _ScaleNorm, _slice_losses, _Transformer
from pyhealth.tasks import DuETTPreprocessor
from pyhealth.trainer import Trainer


def _data():
    samples = [
        {
            "patient_id": str(i),
            "values": [[float(i), 0.0, 1.0]] * 4,
            "counts": [[2.0, 1.0, 0.0]] * 4,
            "bin_times": [0.5, 1.0, 1.5, 2.0],
            "static": [float(i), 1.0],
            "mortality": i % 2,
        }
        for i in range(4)
    ]
    schema = {key: "tensor" for key in ("values", "counts", "bin_times", "static")}
    return create_sample_dataset(samples, schema, {"mortality": "binary"})


def _example_functions(name="physionet2012_mortality_duett.py"):
    examples = Path(__file__).resolve().parents[2] / "examples"
    with patch.object(sys, "path", [str(examples), *sys.path]):
        return runpy.run_path(str(examples / name))


class TestDuETT(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.data = _data()
        cls.batch = next(iter(get_dataloader(cls.data, batch_size=4)))

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def model(self, **kwargs):
        return DuETT(
            self.data, embedding_dim=4, num_layers=1, feedforward_dim=16, **kwargs
        )

    def masks(self):
        time = torch.tensor([[True, False, False, False]] * 4)
        event = torch.tensor([[False, True, False]] * 4)
        return {"time_mask": time, "event_mask": event}

    def test_scalenorm_matches_pinned_reference_initialization(self):
        # x-transformers 1.5.3 uses x / max(||x||, 1e-5) * gain,
        # with gain initialized to width**-0.5 (not RMS normalization).
        for width in (4, 792, 888):
            with self.subTest(width=width):
                norm = _ScaleNorm(width)
                x = torch.zeros(1, width)
                x[0, :2] = torch.tensor([3.0, 4.0])
                expected = torch.zeros_like(x)
                expected[0, :2] = torch.tensor([0.6, 0.8]) * width**-0.5
                self.assertEqual(norm.gain.shape, (1,))
                torch.testing.assert_close(norm(x), expected)
                self.assertAlmostEqual(
                    float(norm(x).detach().norm()), width**-0.5, places=6
                )

    def test_scalenorm_reference_epsilon_and_zero_gradient(self):
        norm = _ScaleNorm(4)
        x = torch.tensor(
            [[1e-8, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], requires_grad=True
        )
        expected = torch.tensor([[0.0005, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
        output = norm(x)
        torch.testing.assert_close(output, expected)
        output.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_zero_transformer_branches_preserve_the_entire_residual(self):
        block = _Transformer(8, num_heads=2, head_dim=2, feedforward_dim=16, dropout=0)
        with torch.no_grad():
            for module in (block.attention_out, block.feedforward):
                for parameter in module.parameters():
                    parameter.zero_()
        x = torch.arange(16.0).reshape(1, 2, 8).requires_grad_()
        output = block(x)
        torch.testing.assert_close(output, x, rtol=0, atol=0)
        output.sum().backward()
        torch.testing.assert_close(x.grad, torch.ones_like(x), rtol=0, atol=0)

    def test_lr_schedule_matches_reference_at_optimizer_update_boundaries(self):
        scale = _example_functions("duett_training.py")["_lr_scale"]
        parameter = nn.Parameter(torch.ones(1))
        optimizer = torch.optim.SGD([parameter], lr=1)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: scale(step, 4)
        )
        applied = []
        for _ in range(7):
            applied.append(optimizer.param_groups[0]["lr"])
            parameter.grad = torch.ones_like(parameter)
            optimizer.step()
            scheduler.step()
        expected = [0.0, 0.25, 0.5, 0.75, 1.0, math.sqrt(4 / 5), math.sqrt(4 / 6)]
        torch.testing.assert_close(torch.tensor(applied), torch.tensor(expected))
        self.assertEqual([scale(step, 0) for step in (0, 1, 10)], [1.0, 1.0, 1.0])

    def test_warmup_is_resolved_separately_for_each_stage(self):
        resolve = _example_functions("duett_training.py")["_stage_warmup"]
        args = Namespace(
            ssl_warmup_steps=None, finetune_warmup_steps=None, warmup_steps=None
        )
        self.assertEqual(resolve(args, "ssl", 1260), (126, "auto_10_percent"))
        self.assertEqual(resolve(args, "finetune", 630), (63, "auto_10_percent"))
        self.assertEqual(resolve(args, "ssl", 1), (0, "auto_10_percent"))
        args.warmup_steps, args.ssl_warmup_steps = 0, 5
        self.assertEqual(resolve(args, "ssl", 100), (5, "stage_override"))
        self.assertEqual(resolve(args, "finetune", 100), (0, "common_override"))

    def test_encoder_retains_axes_and_projects_small_attention_heads(self):
        encoder = self.model().encoder
        seen = []
        hooks = [
            layer.register_forward_pre_hook(
                lambda module, args: seen.append(args[0].shape)
            )
            for layer in (
                encoder.layers[0].event_attention,
                encoder.layers[0].time_attention,
            )
        ]
        batch = {
            key: self.batch[key] for key in ("values", "counts", "bin_times", "static")
        }
        states = encoder(**batch)
        for hook in hooks:
            hook.remove()
        self.assertEqual(states.shape, (4, 5, 4, 4))
        self.assertEqual(seen, [torch.Size([4, 4, 20]), torch.Size([4, 5, 16])])
        self.assertEqual(encoder.layers[0].event_attention.qkv.weight.shape, (12, 20))
        self.assertEqual(encoder.layers[0].time_attention.qkv.weight.shape, (12, 16))

    def test_layer_flattening_and_embedding_injection(self):
        layer = DuETTLayer(4, 3, embedding_dim=4, feedforward_dim=16)
        layer.event_attention, layer.time_attention = nn.Identity(), nn.Identity()
        x = torch.arange(160.0).reshape(2, 5, 4, 4)
        event = torch.arange(80.0).reshape(1, 4, 20)
        time = torch.arange(160.0).reshape(2, 5, 16)
        expected = (
            x + event.reshape(1, 4, 5, 4).transpose(1, 2) + time.reshape(2, 5, 4, 4)
        )
        torch.testing.assert_close(layer(x, event, time), expected)

    def test_multiple_dual_layers_run_in_order(self):
        encoder = DuETTEncoder(
            4, 3, 2, embedding_dim=4, num_layers=2, feedforward_dim=16
        )
        calls = []
        hooks = [
            layer.register_forward_hook(
                lambda module, args, out: calls.append(out.shape)
            )
            for layer in encoder.layers
        ]
        encoder(
            **{
                key: self.batch[key]
                for key in ("values", "counts", "bin_times", "static")
            }
        )
        for hook in hooks:
            hook.remove()
        self.assertEqual(calls, [torch.Size([4, 5, 4, 4])] * 2)

    def test_supervised_outputs_loss_and_backward(self):
        model = self.model()
        output = model(**self.batch)
        self.assertEqual(output["logit"].shape, (4, 1))
        self.assertEqual(output["representation"].shape, (4, 16))
        torch.testing.assert_close(
            output["loss"],
            F.binary_cross_entropy_with_logits(
                output["logit"], self.batch["mortality"]
            ),
        )
        self.assertTrue(((output["y_prob"] >= 0) & (output["y_prob"] <= 1)).all())
        output["loss"].backward()
        for module in (model.encoder, model.classifier):
            self.assertTrue(
                any(
                    p.grad is not None and p.grad.abs().sum() > 0
                    for p in module.parameters()
                )
            )
            self.assertTrue(
                all(
                    torch.isfinite(p.grad).all()
                    for p in module.parameters()
                    if p.grad is not None
                )
            )

    def test_prediction_without_labels_and_singleton_training(self):
        model = self.model()
        batch = {
            key: value[:1]
            for key, value in self.batch.items()
            if isinstance(value, torch.Tensor)
        }
        batch.pop("mortality")
        output = model(**batch)
        self.assertEqual(output["y_prob"].shape, (1, 1))
        self.assertNotIn("loss", output)
        output["logit"].sum().backward()
        self.assertTrue(torch.isfinite(output["logit"]).all())

    def test_reference_class_balanced_bce(self):
        model = self.model(positive_fraction=0.25)
        output = model(**self.batch)
        labels = self.batch["mortality"]
        weights = torch.where(labels > 0, 2.0, 2 / 3)
        expected = F.binary_cross_entropy_with_logits(
            output["logit"], labels, weight=weights
        )
        torch.testing.assert_close(output["loss"], expected)

    def test_no_mutation_in_either_learning_stage(self):
        for stage in (False, True):
            model = self.model(pretrain=stage)
            before = {
                key: value.clone()
                for key, value in self.batch.items()
                if isinstance(value, torch.Tensor)
            }
            model(**self.batch)["loss"].backward()
            for key, value in before.items():
                torch.testing.assert_close(self.batch[key], value, rtol=0, atol=0)

    def test_all_four_ssl_heads_have_finite_losses_and_gradients(self):
        model = self.model(pretrain=True, pretrain_dropout=0)
        output = model(**self.batch, **self.masks())
        terms = [
            output[key]
            for key in (
                "time_value_loss",
                "event_value_loss",
                "time_presence_loss",
                "event_presence_loss",
            )
        ]
        torch.testing.assert_close(
            output["loss"], terms[0] + terms[1] + 0.2 * (terms[2] + terms[3])
        )
        for key in (
            "time_values",
            "event_values",
            "time_presence_logits",
            "event_presence_logits",
        ):
            self.assertEqual(output[key].shape, (4, 4, 3))
        self.assertTrue(all(torch.isfinite(term) for term in terms))
        output["loss"].backward()
        for head in (
            model.time_value_head,
            model.event_value_head,
            model.time_presence_head,
            model.event_presence_head,
        ):
            self.assertTrue(torch.isfinite(head.weight.grad).all())
            self.assertGreater(float(head.weight.grad.abs().sum()), 0)
        self.assertGreater(float(model.encoder.mask_token.grad.abs().sum()), 0)
        self.assertEqual(model.label_processors, {})
        self.assertIsNone(model.mode)

    def test_ssl_reduction_counts_missing_selected_cells_in_denominator(self):
        prediction = torch.tensor([[[3.0, 10.0]]], requires_grad=True)
        logits = torch.zeros_like(prediction, requires_grad=True)
        present = torch.tensor([[[True, False]]])
        target = torch.tensor([[[1.0, float("nan")]]])
        value_loss, presence_loss = _slice_losses(
            prediction, logits, target, present, torch.ones_like(present)
        )
        self.assertEqual(float(value_loss.detach()), 2)  # (3-1)^2 / 2, not / 1.
        self.assertAlmostEqual(float(presence_loss.detach()), math.log(2), places=6)
        (value_loss + presence_loss).backward()
        self.assertEqual(float(prediction.grad[0, 0, 1]), 0)
        self.assertNotEqual(float(logits.grad[0, 0, 1]), 0)  # Absence is a target too.

    def test_ssl_ignores_unselected_predictions(self):
        prediction = torch.tensor([[[3.0, 999.0]]])
        present = torch.ones_like(prediction, dtype=torch.bool)
        selected = torch.tensor([[[True, False]]])
        value_loss, _ = _slice_losses(
            prediction,
            torch.zeros_like(prediction),
            torch.ones_like(prediction),
            present,
            selected,
        )
        self.assertEqual(float(value_loss), 4)

    def test_empty_ssl_targets_keep_presence_learning_finite(self):
        model = self.model(pretrain=True)
        batch = {**self.batch, "counts": torch.zeros_like(self.batch["counts"])}
        output = model(**batch, **self.masks())
        self.assertEqual(float(output["time_value_loss"].detach()), 0)
        self.assertEqual(float(output["event_value_loss"].detach()), 0)
        self.assertGreater(float(output["time_presence_loss"].detach()), 0)
        output["loss"].backward()
        self.assertTrue(torch.isfinite(output["loss"]))

    def test_masked_targets_do_not_leak_through_batch_normalization(self):
        encoder = self.model().encoder.train()
        inputs = {
            key: self.batch[key].clone()
            for key in ("values", "counts", "bin_times", "static")
        }
        masks = self.masks()
        first = encoder(**inputs, **masks)
        hidden = masks["time_mask"].unsqueeze(-1) | masks["event_mask"].unsqueeze(1)
        inputs["values"][hidden] = 1000
        inputs["counts"][hidden] = 100
        second = encoder(**inputs, **masks)
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_presence_mode_is_invariant_to_count_multiplicity(self):
        model = self.model(count_mode="presence").eval()
        first = model(**self.batch)["logit"]
        second = model(**{**self.batch, "counts": self.batch["counts"] * 7})["logit"]
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        counts_model = self.model(count_mode="counts").eval()
        first = counts_model(**self.batch)["logit"]
        second = counts_model(**{**self.batch, "counts": self.batch["counts"] * 7})[
            "logit"
        ]
        self.assertFalse(torch.equal(first, second))

    def test_count_bucket_saturation(self):
        model = self.model().eval()
        full = torch.full_like(self.batch["counts"], 15)
        first = model(**{**self.batch, "counts": full})["logit"]
        second = model(**{**self.batch, "counts": full * 100})["logit"]
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_none_mode_removes_only_the_embedded_indicator(self):
        model = self.model(count_mode="none").eval()
        pairs = []

        def capture(module, args):
            pairs.append(args[0].detach().clone())

        handles = [
            layer.register_forward_pre_hook(capture)
            for layer in model.encoder.value_embeddings
        ]
        before = self.batch["counts"].clone()
        try:
            with patch.object(
                model.encoder.count_embedding,
                "forward",
                side_effect=AssertionError("Indicator lookup must be bypassed"),
            ):
                output = model(**self.batch)
                output["loss"].backward()
        finally:
            for handle in handles:
                handle.remove()
        expected = torch.where(before > 0, self.batch["values"], 0.0)
        for col, pair in enumerate(pairs):
            torch.testing.assert_close(pair[..., 0], expected[..., col])
            self.assertEqual(pair[..., 1].count_nonzero(), 0)
        torch.testing.assert_close(self.batch["counts"], before, rtol=0, atol=0)
        self.assertTrue(torch.isfinite(output["loss"]))
        self.assertIsNone(model.encoder.count_embedding.weight.grad)

    def test_none_mode_has_no_explicit_presence_or_frequency_signal(self):
        model = self.model(count_mode="none").eval()
        inputs = {
            key: self.batch[key].clone()
            for key in ("values", "counts", "bin_times", "static")
        }
        inputs["values"].zero_()
        inputs["counts"].zero_()
        missing = model.encoder(**inputs)
        inputs["counts"].fill_(7)
        observed_zero = model.encoder(**inputs)
        torch.testing.assert_close(missing, observed_zero, rtol=0, atol=0)
        presence = self.model(count_mode="presence").eval()
        presence.load_state_dict(model.state_dict(), strict=True)
        present = presence.encoder(**inputs)
        inputs["counts"].zero_()
        self.assertFalse(torch.equal(present, presence.encoder(**inputs)))

    def test_none_mode_preserves_raw_count_ssl_targets_and_all_four_heads(self):
        model = self.model(pretrain=True, count_mode="none", pretrain_dropout=0)
        before = self.batch["counts"].clone()
        output = model(**self.batch, **self.masks())
        present = before > 0
        for axis, selected in (
            ("time", self.masks()["time_mask"].unsqueeze(-1)),
            ("event", self.masks()["event_mask"].unsqueeze(1)),
        ):
            value_loss, presence_loss = _slice_losses(
                output[f"{axis}_values"],
                output[f"{axis}_presence_logits"],
                self.batch["values"],
                present,
                selected.expand_as(present),
            )
            torch.testing.assert_close(output[f"{axis}_value_loss"], value_loss)
            torch.testing.assert_close(output[f"{axis}_presence_loss"], presence_loss)
        output["loss"].backward()
        for head in (
            model.time_value_head,
            model.event_value_head,
            model.time_presence_head,
            model.event_presence_head,
        ):
            self.assertTrue(torch.isfinite(head.weight.grad).all())
            self.assertGreater(float(head.weight.grad.abs().sum()), 0)
        torch.testing.assert_close(self.batch["counts"], before, rtol=0, atol=0)
        self.assertIsNone(model.encoder.count_embedding.weight.grad)

    def test_none_mode_keeps_missing_fill_values_invisible(self):
        model = self.model(count_mode="none").eval()
        original = model(**self.batch)["logit"]
        values = self.batch["values"].clone()
        values[self.batch["counts"] == 0] = float("nan")
        result = model(**{**self.batch, "values": values})["logit"]
        torch.testing.assert_close(original, result, rtol=0, atol=0)

    def test_none_mode_matches_parameter_initialization_and_round_trips(self):
        with torch.random.fork_rng():
            torch.manual_seed(73)
            counts = self.model()
            torch.manual_seed(73)
            none = self.model(count_mode="none").eval()
        for key, value in counts.state_dict().items():
            torch.testing.assert_close(none.state_dict()[key], value, rtol=0, atol=0)
        buffer = io.BytesIO()
        torch.save({"config": none.config, "state": none.state_dict()}, buffer)
        buffer.seek(0)
        saved = torch.load(buffer, weights_only=True)
        restored = DuETT(self.data, **saved["config"]).eval()
        restored.load_state_dict(saved["state"], strict=True)
        self.assertEqual(restored.encoder.count_mode, "none")
        torch.testing.assert_close(
            none(**self.batch)["logit"],
            restored(**self.batch)["logit"],
            rtol=0,
            atol=0,
        )

    def test_missing_fill_values_do_not_affect_encoding(self):
        model = self.model().eval()
        first = model(**self.batch)["logit"]
        values = self.batch["values"].clone()
        values[self.batch["counts"] == 0] = float("nan")
        second = model(**{**self.batch, "values": values})["logit"]
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_explicit_generator_reproduces_masks_without_global_rng_changes(self):
        model = self.model(pretrain=True, mask_time_bins=2).eval()
        state = torch.get_rng_state().clone()
        a = model(**self.batch, generator=torch.Generator().manual_seed(7))
        b = model(**self.batch, generator=torch.Generator().manual_seed(7))
        torch.testing.assert_close(torch.get_rng_state(), state, rtol=0, atol=0)
        torch.testing.assert_close(a["loss"], b["loss"], rtol=0, atol=0)
        self.assertTrue((a["time_mask"].sum(1) == 2).all())
        self.assertTrue((a["event_mask"].sum(1) == 1).all())

    def test_supervised_augmentation_is_disabled_during_evaluation(self):
        model = self.model(supervised_time_dropout=1).eval()
        clean = model(**self.batch)["logit"]
        model.supervised_time_dropout = 0
        torch.testing.assert_close(model(**self.batch)["logit"], clean, rtol=0, atol=0)

    def test_validation_uses_the_same_four_ssl_losses(self):
        model = self.model(pretrain=True, pretrain_dropout=0)
        model(**self.batch, **self.masks())
        model.eval()
        output = model(**self.batch, **self.masks())
        expected = (
            output["time_value_loss"]
            + output["event_value_loss"]
            + 0.2 * (output["time_presence_loss"] + output["event_presence_loss"])
        )
        torch.testing.assert_close(output["loss"], expected)

    def test_encoder_checkpoint_transfer_keeps_new_classifier(self):
        pretraining = self.model(pretrain=True)
        optimizer = torch.optim.AdamW(pretraining.parameters(), lr=0.01)
        pretraining(**self.batch)["loss"].backward()
        optimizer.step()
        payload = io.BytesIO()
        torch.save(pretraining.encoder.state_dict(), payload)
        payload.seek(0)
        fine = self.model()
        head = copy.deepcopy(fine.classifier.state_dict())
        fine.encoder.load_state_dict(torch.load(payload, weights_only=True))
        fine.eval()
        pretraining.eval()
        inputs = {
            key: self.batch[key] for key in ("values", "counts", "bin_times", "static")
        }
        torch.testing.assert_close(
            fine.encoder(**inputs), pretraining.encoder(**inputs), rtol=0, atol=0
        )
        for key, value in head.items():
            torch.testing.assert_close(
                fine.classifier.state_dict()[key], value, rtol=0, atol=0
            )

    def test_trainer_supports_binary_and_ssl_loss_only_evaluation(self):
        loader = get_dataloader(self.data, batch_size=4)
        trainer = Trainer(
            self.model(),
            device="cpu",
            enable_logging=False,
            metrics=["roc_auc", "pr_auc"],
        )
        result = trainer.evaluate(loader)
        self.assertTrue(
            all(math.isfinite(result[key]) for key in ("loss", "roc_auc", "pr_auc"))
        )
        ssl = Trainer(self.model(pretrain=True), device="cpu", enable_logging=False)
        result = ssl.evaluate(loader)
        self.assertEqual(set(result), {"loss"})
        self.assertTrue(math.isfinite(result["loss"]))

    def test_invalid_configuration_inputs_and_masks(self):
        for kwargs in (
            {"count_mode": "invalid"},
            {"mask_time_bins": 5},
            {"presence_weight": -1},
            {"positive_fraction": 0},
            {"pretrain_dropout": 2},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.model(**kwargs)
        model = self.model()
        for key, value in (
            ("counts", torch.full_like(self.batch["counts"], -1)),
            ("counts", torch.full_like(self.batch["counts"], 0.5)),
            ("static", torch.full_like(self.batch["static"], float("nan"))),
            ("values", torch.zeros(4, 5, 3)),
            ("mortality", torch.full((4, 1), 0.5)),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                model(**{**self.batch, key: value})
        with self.assertRaises(ValueError):
            model(**self.batch, time_mask=torch.ones(4, 4))

    def test_example_loads_each_compressed_array_once(self):
        # Guard against decompressing a complete NPZ field for every patient.
        load = _example_functions()["_datasets"]
        rows = [
            {
                "patient_id": str(i),
                "mortality": i % 2,
                "values": self.batch["values"][i % 4].numpy(),
                "counts": self.batch["counts"][i % 4].numpy(),
                "static": np.zeros(8),
                "bin_times": self.batch["bin_times"][i % 4].numpy(),
            }
            for i in range(6)
        ]
        prep = DuETTPreprocessor(n_bins=4, variables=["HR", "Temp", "MechVent"]).fit(
            rows[:2]
        )
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "preprocessing.json").write_text(json.dumps(prep.to_dict()))
            for index, name in enumerate(("train", "val", "test")):
                subset = [
                    prep.transform(row) for row in rows[index * 2 : index * 2 + 2]
                ]
                arrays = {
                    key: np.stack([row[key] for row in subset])
                    for key in ("values", "counts", "static", "bin_times")
                }
                np.savez_compressed(
                    root / f"{name}.npz",
                    **arrays,
                    patient_ids=np.array([row["patient_id"] for row in subset]),
                    mortality=np.array([row["mortality"] for row in subset]),
                )
            with np.load(root / "train.npz", allow_pickle=False) as archive:
                archive_type = type(archive)
            original = archive_type.__getitem__
            calls = Counter()

            def counted(archive, key):
                calls[(archive.zip.filename, key)] += 1
                return original(archive, key)

            with patch.object(archive_type, "__getitem__", counted):
                parts, _, fraction = load(root)
            self.assertEqual([len(part) for part in parts.values()], [2, 2, 2])
            self.assertEqual(fraction, 0.5)
            self.assertEqual(len(calls), 18)
            self.assertTrue(all(count == 1 for count in calls.values()))


if __name__ == "__main__":
    unittest.main()
