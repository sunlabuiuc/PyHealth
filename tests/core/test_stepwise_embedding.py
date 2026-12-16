"""Tests for the step-wise embedding model (synthetic data only).

Authors: Dheer Toprani, Jun Ou (Georgia Tech, CSE 6250 project).

Paper: Kuznetsova et al., "On the Importance of Step-wise Embeddings for
Heterogeneous Clinical Time-Series", ML4H 2023,
https://proceedings.mlr.press/v225/kuznetsova23a.html

Covers encoder and model construction for the ``backbone``, ``raw``,
``direct`` and ``grouped`` modes (attention, mean and concat aggregation, and
a shared group encoder), input validation (keys, ranks, static shape, groups,
empty batches), forward and gradient behaviour on dense ``[T, F]`` tensors,
determinism, and a strict save/load round trip.
"""

import tempfile
import unittest
from pathlib import Path

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import StepWiseEncoder, StepWiseTransformer
from pyhealth.trainer import Trainer

GROUPS = {"vitals": [0, 1], "labs": [2], "demographics": [3, 4, 5]}

MODES = {
    "backbone": {"mode": "backbone"},
    "raw": {"mode": "raw"},
    "direct": {"mode": "direct"},
    "grouped_attention": {
        "mode": "grouped",
        "groups": GROUPS,
        "aggregation": "attention",
    },
    "grouped_mean": {
        "mode": "grouped",
        "groups": GROUPS,
        "aggregation": "mean",
    },
    "grouped_concat": {
        "mode": "grouped",
        "groups": GROUPS,
        "aggregation": "concat",
    },
    "grouped_shared": {
        "mode": "grouped",
        "groups": GROUPS,
        "aggregation": "attention",
        "share_group_encoder": True,
    },
}


def _embedding_dim(config):
    """Backbone ties the width to 2F; the other modes use 8."""
    return 12 if config["mode"] == "backbone" else 8


def _samples():
    """Build four short stays, including a missing step and a missing group."""
    torch.manual_seed(7)
    samples = []
    for i in range(4):
        values = torch.randn(4, 6)
        mask = (torch.rand(4, 6) > 0.3).float()
        if i == 0:
            # A stay with a fully unobserved time step.
            mask[2] = 0.0
        if i == 1:
            # A stay whose labs group (feature 2) is fully unobserved.
            mask[:, 2] = 0.0
        samples.append(
            {
                "patient_id": f"p{i}",
                "measurements": values * mask,
                "observed": mask,
                "static": torch.randn(3),
                "mortality": i % 2,
            }
        )
    return samples


class TestStepWiseTransformer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = create_sample_dataset(
            samples=_samples(),
            input_schema={
                "measurements": "tensor",
                "observed": "tensor",
                "static": "tensor",
            },
            output_schema={"mortality": "binary"},
            dataset_name="stepwise",
        )
        cls.batch = next(
            iter(get_dataloader(cls.dataset, batch_size=2, shuffle=False))
        )
        torch.manual_seed(0)
        cls.models = {
            name: StepWiseTransformer(
                dataset=cls.dataset,
                embedding_dim=_embedding_dim(config),
                heads=2,
                **config,
            )
            for name, config in MODES.items()
        }

    def test_initialization(self):
        model = self.models["grouped_attention"]
        self.assertIsInstance(model, StepWiseTransformer)
        self.assertEqual(model.num_steps, 4)
        self.assertEqual(model.num_features, 6)
        self.assertEqual(model.static_dim, 3)
        self.assertEqual(model.embedding_dim, 8)
        self.assertEqual(model.label_key, "mortality")
        self.assertEqual(len(model.encoder.group_encoders), 3)
        # The singleton "labs" group has its own one-feature encoder.
        self.assertEqual(model.encoder.group_encoders[1].tokenizer.weight.shape[0], 1)
        self.assertIsNotNone(model.encoder.group_attention)
        self.assertIsNone(model.encoder.group_projection)

        mean = self.models["grouped_mean"]
        self.assertIsNone(mean.encoder.group_attention)
        self.assertIsNone(mean.encoder.group_projection)

        concat = self.models["grouped_concat"]
        self.assertIsNone(concat.encoder.group_attention)
        self.assertEqual(concat.encoder.group_projection.in_features, 3 * 8)
        self.assertEqual(concat.encoder.group_projection.out_features, 8)

        self.assertTrue(hasattr(self.models["raw"].encoder, "raw_projection"))
        self.assertTrue(
            hasattr(self.models["direct"].encoder, "direct_encoder")
        )

        backbone = self.models["backbone"]
        self.assertEqual(backbone.embedding_dim, 12)
        self.assertFalse(hasattr(backbone.encoder, "raw_projection"))
        self.assertFalse(hasattr(backbone.encoder, "direct_encoder"))
        self.assertEqual(
            list(backbone.encoder.parameters()),
            [],
        )

        shared = self.models["grouped_shared"]
        self.assertIs(
            shared.encoder.group_encoders[0].encoder,
            shared.encoder.group_encoders[2].encoder,
        )
        self.assertTrue(shared.encoder.share_group_encoder)

    def test_default_construction(self):
        model = StepWiseTransformer(dataset=self.dataset)
        self.assertEqual(model.encoder.mode, "direct")
        self.assertEqual(model.encoder.num_features, 6)
        self.assertFalse(hasattr(model.encoder, "group_encoders"))
        out = model(**self.batch)
        self.assertEqual(out["y_prob"].shape, (2, 1))
        self.assertTrue(torch.isfinite(out["logit"]).all())
        self.assertTrue(torch.isfinite(out["loss"]))

    def test_forward_outputs(self):
        for name, model in self.models.items():
            with self.subTest(model=name):
                out = model(**self.batch)
                self.assertEqual(
                    set(out), {"logit", "loss", "y_prob", "y_true"}
                )
                self.assertEqual(out["logit"].shape, (2, 1))
                self.assertEqual(out["y_prob"].shape, (2, 1))
                self.assertTrue(torch.all(out["y_prob"] > 0))
                self.assertTrue(torch.all(out["y_prob"] < 1))
                self.assertEqual(out["loss"].dim(), 0)
                self.assertTrue(torch.isfinite(out["loss"]))
                self.assertTrue(torch.equal(out["y_true"], self.batch["mortality"]))

    def test_forward_inference_without_label(self):
        inputs = {
            key: value
            for key, value in self.batch.items()
            if key != "mortality"
        }
        for name, model in self.models.items():
            with self.subTest(model=name):
                out = model(**inputs)
                self.assertEqual(set(out), {"logit", "y_prob"})
                self.assertEqual(out["y_prob"].shape, (2, 1))
                self.assertTrue(torch.isfinite(out["logit"]).all())

    def test_gradients_are_finite(self):
        for name, model in self.models.items():
            with self.subTest(model=name):
                model.zero_grad(set_to_none=True)
                model(**self.batch)["loss"].backward()
                params = [
                    (param_name, param)
                    for param_name, param in model.named_parameters()
                    if param.requires_grad and param.numel() > 0
                ]
                self.assertTrue(params)
                for param_name, param in params:
                    self.assertIsNotNone(param.grad, param_name)
                    self.assertTrue(torch.isfinite(param.grad).all(), param_name)

    def test_optimizer_step_changes_parameters(self):
        for name in ("grouped_attention", "grouped_concat"):
            with self.subTest(model=name):
                model = StepWiseTransformer(
                    dataset=self.dataset, embedding_dim=8, heads=2, **MODES[name]
                )
                model(**self.batch)["loss"].backward()
                before = {
                    param_name: param.detach().clone()
                    for param_name, param in model.named_parameters()
                    if param.numel() > 0
                }
                optimizer = torch.optim.SGD(
                    [param for param in model.parameters() if param.numel() > 0],
                    lr=0.1,
                )
                optimizer.step()
                changed = []
                for param_name, param in model.named_parameters():
                    if param.numel() == 0:
                        continue
                    self.assertFalse(
                        torch.equal(param.detach(), before[param_name]),
                        param_name,
                    )
                    changed.append(param_name)
                self.assertIn("encoder.group_encoders.1.cls", changed)
                if name == "grouped_attention":
                    self.assertIn(
                        "encoder.group_attention.group_embedding", changed
                    )
                else:
                    self.assertIn("encoder.group_projection.weight", changed)

    def test_all_missing_stay_is_finite(self):
        values = torch.zeros(2, 4, 6)
        mask = torch.zeros(2, 4, 6)
        for name, model in self.models.items():
            with self.subTest(model=name):
                out = model(
                    measurements=values,
                    observed=mask,
                    static=torch.zeros(2, 3),
                    mortality=torch.zeros(2, 1),
                )
                self.assertTrue(torch.isfinite(out["logit"]).all())
                self.assertTrue(torch.isfinite(out["loss"]))
                self.assertTrue(torch.all(out["y_prob"] > 0))
                self.assertTrue(torch.all(out["y_prob"] < 1))

    def test_all_missing_group_is_finite(self):
        mask = torch.ones(2, 4, 6)
        mask[:, :, 2] = 0.0
        values = torch.randn(2, 4, 6) * mask
        for name, model in self.models.items():
            with self.subTest(model=name):
                out = model(
                    measurements=values,
                    observed=mask,
                    static=torch.zeros(2, 3),
                )
                self.assertTrue(torch.isfinite(out["logit"]).all())
                self.assertTrue(torch.isfinite(out["y_prob"]).all())

    def test_model_key_validation(self):
        for key, value in (
            ("value_key", "missing"),
            ("mask_key", "missing"),
            ("static_key", "missing"),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                StepWiseTransformer(
                    dataset=self.dataset, embedding_dim=8, **{key: value}
                )

    def test_static_key_none(self):
        model = StepWiseTransformer(
            dataset=self.dataset,
            static_key=None,
            mode="direct",
            embedding_dim=8,
            heads=2,
        )
        self.assertIsNone(model.static_branch)
        self.assertEqual(model.static_dim, 0)
        self.assertEqual(model.fc.in_features, 8)
        out = model(**self.batch)
        self.assertEqual(out["y_prob"].shape, (2, 1))
        self.assertTrue(torch.isfinite(out["loss"]))

    def test_batch_size_one_training_with_static(self):
        model = StepWiseTransformer(
            dataset=self.dataset, embedding_dim=8, heads=2
        )
        model.train()
        batch = next(
            iter(get_dataloader(self.dataset, batch_size=1, shuffle=False))
        )
        out = model(**batch)
        self.assertEqual(out["y_prob"].shape, (1, 1))
        self.assertTrue(torch.isfinite(out["loss"]))
        out["loss"].backward()
        for name, param in model.named_parameters():
            if param.requires_grad and param.numel() > 0:
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.isfinite(param.grad).all(), name)

    def test_backbone_requires_double_width(self):
        with self.assertRaisesRegex(ValueError, r"2 \* num_features"):
            StepWiseTransformer(
                dataset=self.dataset,
                mode="backbone",
                embedding_dim=8,
                heads=2,
            )

    def test_share_group_encoder_requires_grouped(self):
        with self.assertRaisesRegex(ValueError, "share_group_encoder"):
            StepWiseTransformer(
                dataset=self.dataset,
                embedding_dim=8,
                share_group_encoder=True,
            )

    def test_unbatched_input_raises(self):
        model = self.models["direct"]
        model.eval()
        values = torch.zeros(4, 6)
        with self.assertRaisesRegex(ValueError, "3-D"):
            model(measurements=values, observed=values, static=torch.zeros(3))

    def test_static_sample_must_be_one_dimensional(self):
        samples = [
            {
                "patient_id": f"p{i}",
                "measurements": torch.zeros(4, 6),
                "observed": torch.zeros(4, 6),
                "static": torch.zeros(1, 3),
                "mortality": i % 2,
            }
            for i in range(4)
        ]
        dataset = create_sample_dataset(
            samples=samples,
            input_schema={
                "measurements": "tensor",
                "observed": "tensor",
                "static": "tensor",
            },
            output_schema={"mortality": "binary"},
            dataset_name="stepwise-static-2d",
        )
        with self.assertRaisesRegex(ValueError, r"must be a \[static_dim\]"):
            StepWiseTransformer(dataset=dataset, embedding_dim=8, heads=2)

    def test_static_batch_shape_validation(self):
        model = self.models["direct"]
        model.eval()
        cases = {
            "one_dim": torch.zeros(2),
            "wrong_width": torch.zeros(2, 4),
            "wrong_batch": torch.zeros(1, 3),
        }
        for name, static in cases.items():
            with self.subTest(case=name), self.assertRaisesRegex(
                ValueError, r"must be a \[B, 3\]"
            ):
                model(
                    measurements=torch.zeros(2, 4, 6),
                    observed=torch.zeros(2, 4, 6),
                    static=static,
                )

    def test_save_load_round_trip(self):
        model = self.models["grouped_attention"]
        model.eval()
        trainer = Trainer(model, enable_logging=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.ckpt"
            trainer.save_ckpt(str(path))
            fresh = StepWiseTransformer(
                dataset=self.dataset,
                embedding_dim=8,
                heads=2,
                **MODES["grouped_attention"],
            )
            fresh.load_state_dict(
                torch.load(path, weights_only=True), strict=True
            )
            fresh.eval()
            with torch.no_grad():
                expected = model(**self.batch)["logit"]
                actual = fresh(**self.batch)["logit"]
        self.assertTrue(torch.equal(expected, actual))

    def test_empty_batch_or_zero_steps_raise(self):
        model = self.models["direct"]
        model.eval()
        cases = {"empty_batch": (0, 4), "zero_steps": (2, 0)}
        for name, (batch, steps) in cases.items():
            with self.subTest(case=name), self.assertRaisesRegex(
                ValueError, "non-empty batch"
            ):
                model(
                    measurements=torch.zeros(batch, steps, 6),
                    observed=torch.zeros(batch, steps, 6),
                    static=torch.zeros(batch, 3),
                )
        model.train()

    def test_determinism(self):
        def build():
            torch.manual_seed(1234)
            return StepWiseTransformer(
                dataset=self.dataset,
                embedding_dim=8,
                heads=2,
                mode="grouped",
                groups=GROUPS,
            )

        first, second = build(), build()
        for (name_a, param_a), (name_b, param_b) in zip(
            first.named_parameters(), second.named_parameters()
        ):
            self.assertEqual(name_a, name_b)
            self.assertTrue(torch.equal(param_a, param_b), name_a)
        first.eval()
        second.eval()
        with torch.no_grad():
            self.assertTrue(
                torch.equal(
                    first(**self.batch)["logit"],
                    second(**self.batch)["logit"],
                )
            )


class TestStepWiseEncoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(3)
        cls.values = torch.randn(2, 4, 6)
        cls.mask = torch.ones(2, 4, 6)
        cls.encoders = {
            "backbone": StepWiseEncoder(
                num_features=6, embedding_dim=12, mode="backbone", heads=2
            ),
            "raw": StepWiseEncoder(
                num_features=6, embedding_dim=8, mode="raw", heads=2
            ),
            "direct": StepWiseEncoder(
                num_features=6, embedding_dim=8, mode="direct", heads=2
            ),
            "grouped": StepWiseEncoder(
                num_features=6,
                embedding_dim=8,
                mode="grouped",
                groups=GROUPS,
                heads=2,
            ),
        }

    def test_default_construction(self):
        encoder = StepWiseEncoder(num_features=6)
        self.assertEqual(encoder.mode, "direct")
        self.assertEqual(encoder.embedding_dim, 32)
        out = encoder(self.values, self.mask)
        self.assertEqual(out.shape, (2, 4, 32))
        self.assertTrue(torch.isfinite(out).all())

    def test_output_shape(self):
        for name, encoder in self.encoders.items():
            with self.subTest(mode=name):
                out = encoder(self.values, self.mask)
                self.assertEqual(
                    out.shape, (2, 4, encoder.embedding_dim)
                )
                self.assertTrue(torch.isfinite(out).all())

    def test_backbone_is_identity(self):
        encoder = self.encoders["backbone"]
        values = torch.randn(2, 4, 6, requires_grad=True)
        out = encoder(values, self.mask)
        self.assertTrue(
            torch.equal(out, torch.cat((values, self.mask), dim=-1))
        )
        self.assertEqual(out.shape, (2, 4, 12))
        out.sum().backward()
        self.assertTrue(torch.isfinite(values.grad).all())

    def test_backbone_requires_double_width(self):
        with self.assertRaisesRegex(ValueError, r"2 \* num_features"):
            StepWiseEncoder(
                num_features=6, embedding_dim=8, mode="backbone", heads=2
            )

    def test_share_group_encoder(self):
        shared = StepWiseEncoder(
            num_features=6,
            embedding_dim=8,
            mode="grouped",
            groups=GROUPS,
            heads=2,
            share_group_encoder=True,
        )
        plain = self.encoders["grouped"]
        self.assertIs(
            shared.group_encoders[0].encoder,
            shared.group_encoders[1].encoder,
        )
        self.assertIsNot(
            plain.group_encoders[0].encoder,
            plain.group_encoders[1].encoder,
        )
        self.assertLess(
            sum(p.numel() for p in shared.parameters()),
            sum(p.numel() for p in plain.parameters()),
        )
        out = shared(self.values, self.mask)
        self.assertEqual(out.shape, (2, 4, 8))
        self.assertTrue(torch.isfinite(out).all())

    def test_share_group_encoder_requires_grouped(self):
        for mode, dim in (("raw", 8), ("direct", 8), ("backbone", 12)):
            with self.subTest(mode=mode), self.assertRaisesRegex(
                ValueError, "share_group_encoder"
            ):
                StepWiseEncoder(
                    num_features=6,
                    embedding_dim=dim,
                    mode=mode,
                    share_group_encoder=True,
                )

    def test_empty_batch_or_zero_steps_raise(self):
        for shape in ((0, 4, 6), (2, 0, 6)):
            with self.subTest(shape=shape), self.assertRaisesRegex(
                ValueError, "non-empty batch"
            ):
                self.encoders["direct"](
                    torch.zeros(shape), torch.zeros(shape)
                )

    def test_unbatched_input_raises(self):
        values = torch.zeros(4, 6)
        with self.assertRaisesRegex(ValueError, "3-D"):
            self.encoders["direct"](values, values)

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            self.encoders["direct"](self.values, self.mask[:, :, :5])

    def test_wrong_feature_count_raises(self):
        with self.assertRaises(ValueError):
            self.encoders["direct"](self.values[:, :, :5], self.mask[:, :, :5])

    def test_group_validation(self):
        cases = {
            "overlap": {"groups": {"a": [0, 1, 2], "b": [2, 3, 4, 5]}},
            "uncovered": {"groups": {"a": [0, 1, 2]}},
            "out_of_range": {"groups": {"a": list(range(7))}},
            "negative": {"groups": {"a": [-1, 0, 1, 2, 3, 4, 5]}},
            "empty_group": {"groups": {"a": [0, 1, 2], "b": []}},
            "empty_groups": {"groups": {}},
            "non_integer": {"groups": {"a": [0, 1, 2, 3, 4, 5.0]}},
            "missing_groups": {"groups": None},
        }
        for name, config in cases.items():
            with self.subTest(case=name), self.assertRaises(ValueError):
                StepWiseEncoder(
                    num_features=6,
                    embedding_dim=8,
                    mode="grouped",
                    heads=2,
                    **config,
                )

    def test_invalid_mode_raises(self):
        with self.assertRaises(ValueError):
            StepWiseEncoder(num_features=6, embedding_dim=8, mode="bogus")

    def test_invalid_aggregation_raises(self):
        with self.assertRaises(ValueError):
            StepWiseEncoder(
                num_features=6,
                embedding_dim=8,
                mode="grouped",
                groups=GROUPS,
                aggregation="bogus",
            )

    def test_groups_with_non_grouped_mode_raise(self):
        for mode, dim in (("raw", 8), ("direct", 8), ("backbone", 12)):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                StepWiseEncoder(
                    num_features=6,
                    embedding_dim=dim,
                    mode=mode,
                    groups=GROUPS,
                )

    def test_embedding_dim_not_divisible_by_heads_raises(self):
        with self.assertRaises(ValueError):
            StepWiseEncoder(num_features=6, embedding_dim=8, heads=3)


if __name__ == "__main__":
    unittest.main()
