import copy
import unittest

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import Diffmv
from pyhealth.models.diffmv import _kmeans
from pyhealth.trainer import Trainer

SCHEMA = {"diagnoses": "nested_sequence", "drugs": "nested_sequence"}
SMALL = {"embedding_dim": 16, "num_heads": 2, "num_timesteps": 50, "sample_steps": 5}


def _samples(n=12):
    """Two visits per patient; every third patient's last visit has no drugs."""
    return [
        {
            "patient_id": f"p{i}",
            "diagnoses": [[f"d{(i + 1) % 4}"], [f"d{i % 4}", "d9"]],
            "drugs": [[f"m{(i + 1) % 4}"], [] if i % 3 == 0 else [f"m{i % 4}"]],
            "label": i % 3,
        }
        for i in range(n)
    ]


def _dataset(samples, input_schema=None, output_schema=None):
    return create_sample_dataset(
        samples,
        input_schema=input_schema or SCHEMA,
        output_schema=output_schema or {"label": "multiclass"},
    )


def _batch(dataset, size=None):
    return next(iter(get_dataloader(dataset, batch_size=size or len(dataset))))


class TestDiffmv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = _dataset(_samples())

    def setUp(self):
        torch.manual_seed(0)
        self.model = Diffmv(self.dataset, **SMALL)

    def test_forward_mixes_the_view_heads(self):
        batch = _batch(self.dataset)
        self.model.eval()
        output = self.model(**batch)
        self.assertEqual(output["y_prob"].shape, (12, 3))
        torch.testing.assert_close(output["y_prob"].sum(-1), torch.ones(12))
        self.assertTrue(torch.isfinite(output["loss"]))
        self.assertTrue(torch.equal(output["y_true"], batch["label"]))

    def test_loss_is_weighted_view_losses_plus_joint(self):
        model = self.model.eval()
        model.view_weights = torch.tensor([0.25, 0.75])
        batch = _batch(self.dataset)
        patients = []
        hooks = [
            encoder.register_forward_hook(lambda m, i, o: patients.append(o))
            for encoder in model.encoders
        ]
        output = model(**batch)
        for hook in hooks:
            hook.remove()
        last = batch["diagnoses"].ne(0).any(-1).sum(1) - 1
        rows = torch.arange(12)
        u = [h[rows, last] for h in patients]
        loss = torch.nn.functional.cross_entropy
        views = [loss(head(x), batch["label"]) for head, x in zip(model.view_heads, u)]
        joint = loss(model.joint_head(torch.cat(u, -1)), batch["label"])
        expected = 0.25 * views[0] + 0.75 * views[1] + joint
        torch.testing.assert_close(output["loss"], expected)

    def test_binary_and_multilabel_labels(self):
        for schema, label, width in (
            ("binary", lambda i: i % 2, 1),
            ("multilabel", lambda i: ["a", "b"][: 1 + i % 2], 2),
        ):
            with self.subTest(schema):
                samples = [dict(s, label=label(i)) for i, s in enumerate(_samples())]
                dataset = _dataset(samples, output_schema={"label": schema})
                output = Diffmv(dataset, **SMALL)(**_batch(dataset))
                self.assertEqual(output["y_prob"].shape, (12, width))
                self.assertTrue(
                    ((output["y_prob"] >= 0) & (output["y_prob"] <= 1)).all()
                )

    def test_trains_with_the_trainer(self):
        trainer = Trainer(model=self.model, metrics=["accuracy"], enable_logging=False)
        trainer.train(
            train_dataloader=get_dataloader(self.dataset, batch_size=4, seed=0),
            epochs=1,
        )
        self.assertIn("accuracy", trainer.evaluate(get_dataloader(self.dataset, 4)))

    def test_no_imputation_before_fitting(self):
        self.assertFalse(self.model.diffusion_fitted)
        self.assertFalse(
            any(p.requires_grad for p in self.model.diffusion.parameters())
        )
        with self.assertRaisesRegex(RuntimeError, "fit_diffusion"):
            self.model.impute(**_batch(self.dataset))

    def test_fit_diffusion_is_reproducible_and_leaves_global_rng(self):
        twin = copy.deepcopy(self.model)
        state = torch.get_rng_state()
        losses = self.model.fit_diffusion(self.dataset, epochs=3, batch_size=4, seed=7)
        self.assertTrue(torch.equal(torch.get_rng_state(), state))
        self.assertEqual(
            twin.fit_diffusion(self.dataset, epochs=3, batch_size=4, seed=7), losses
        )
        self.assertEqual(len(losses), 3)
        for a, b in zip(
            self.model.diffusion.state_dict().values(),
            twin.diffusion.state_dict().values(),
        ):
            self.assertTrue(torch.equal(a, b))
        self.assertTrue(self.model.diffusion_fitted)
        self.assertFalse(
            any(p.requires_grad for p in self.model.diffusion.parameters())
        )

    def test_fit_diffusion_trains_only_the_diffusion_model(self):
        before = {
            name: p.clone()
            for name, p in self.model.named_parameters()
            if not name.startswith("diffusion.")
        }
        self.model.fit_diffusion(self.dataset, epochs=1, batch_size=4, seed=0)
        for name, p in self.model.named_parameters():
            if name in before:
                self.assertTrue(torch.equal(p, before[name]), name)

    def test_impute_keeps_observed_codes_and_fills_missing_views(self):
        self.model.fit_diffusion(self.dataset, epochs=2, batch_size=4, seed=0)
        self.model.eval()
        batch = _batch(self.dataset)
        filled = self.model.impute(**batch)
        drugs = filled["drugs"]
        self.assertEqual(drugs.shape[:2], batch["drugs"].shape[:2])
        self.assertEqual(
            drugs.shape[2], self.dataset.input_processors["drugs"].vocab_size()
        )
        self.assertTrue((drugs[..., :2] == 0).all())
        missing = ~batch["drugs"].ne(0).any(-1)
        self.assertTrue(missing.any())
        self.assertTrue((drugs[missing].sum(-1) >= 1).all())
        observed = torch.zeros_like(drugs).scatter_(-1, batch["drugs"], 1.0)
        observed[..., 0] = 0
        self.assertTrue(torch.equal(drugs[~missing], observed[~missing]))
        diagnoses = torch.zeros_like(filled["diagnoses"]).scatter_(
            -1, batch["diagnoses"], 1.0
        )
        diagnoses[..., 0] = 0
        self.assertTrue(torch.equal(filled["diagnoses"], diagnoses))
        self.assertTrue(torch.equal(self.model.impute(**batch)["drugs"], drugs))

    def test_imputation_learns_a_view_from_the_other(self):
        pairs = [
            {
                "patient_id": f"p{i}",
                "diagnoses": [[f"d{i % 4}"]],
                "drugs": [[f"m{i % 4}"]],
                "label": i % 2,
            }
            for i in range(64)
        ]
        dataset = _dataset(pairs)
        torch.manual_seed(0)
        model = Diffmv(
            dataset, embedding_dim=32, num_heads=2, num_timesteps=100, sample_steps=10
        )
        model.fit_diffusion(dataset, epochs=40, batch_size=16, seed=0)
        model.eval()
        batch = _batch(dataset, 4)
        batch["drugs"] = torch.zeros_like(batch["drugs"])
        vocab = dataset.input_processors["drugs"].code_vocab
        imputed = model.impute(**batch)["drugs"][:, 0]
        for i, row in enumerate(imputed):
            self.assertEqual(row[vocab[f"m{i}"]].item(), 1.0)
            self.assertEqual(row.sum().item(), 1.0)

    def test_sample_keeps_observed_views(self):
        diffusion = self.model.diffusion
        x0 = torch.randn(5, 2, 16)
        observed = torch.tensor([[True, False]] * 5)
        out = diffusion.sample(
            x0,
            observed,
            torch.zeros(5, 2, 16),
            torch.randn(5, 2, 16),
            5,
            0.5,
        )
        self.assertTrue(torch.equal(out[:, 0], x0[:, 0]))
        self.assertFalse(torch.equal(out[:, 1], x0[:, 1]))

    def test_history_sees_only_earlier_visits_with_the_view(self):
        diffusion = self.model.diffusion
        x = torch.randn(1, 4, 2, 16)
        present = torch.ones(1, 4, 2, dtype=torch.bool)
        base = diffusion.history(x, present)
        later = x.clone()
        later[:, 2:] = torch.randn(1, 2, 2, 16)
        torch.testing.assert_close(
            diffusion.history(later, present)[:, :3], base[:, :3]
        )
        absent = present.clone()
        absent[0, 0, 0] = False
        changed = x.clone()
        changed[0, 0, 0] = torch.randn(16)
        torch.testing.assert_close(
            diffusion.history(changed, absent), diffusion.history(x, absent)
        )
        first = diffusion.history(x, present)[0, 0]
        torch.testing.assert_close(
            first, diffusion.history(torch.randn_like(x), present)[0, 0]
        )

    def test_reweight_moves_weight_to_the_weaker_view(self):
        model = Diffmv(self.dataset, **SMALL, balance_weight=0.1)
        model._reweight(torch.tensor([0.5, 1.5]), torch.tensor(1.0))
        weights = model.view_weights
        self.assertLess(weights[0].item(), 0.5)
        self.assertGreater(weights[1].item(), 0.5)
        self.assertAlmostEqual(weights.sum().item(), 1.0, places=6)
        model._reweight(torch.tensor([0.0, 100.0]), torch.tensor(1.0))
        self.assertGreater(model.view_weights.min().item(), 0)
        self.assertAlmostEqual(model.view_weights.sum().item(), 1.0, places=6)

    def test_weights_move_only_in_training_steps(self):
        model = Diffmv(self.dataset, **SMALL, balance_weight=0.5)
        batch = _batch(self.dataset)
        start = model.view_weights.clone()
        model.eval()
        model(**batch)
        model.train()
        with torch.no_grad():
            model(**batch)
        self.assertTrue(torch.equal(model.view_weights, start))
        model(**batch)["loss"].backward()
        self.assertFalse(torch.equal(model.view_weights, start))

    def test_fitted_state_survives_a_state_dict(self):
        self.model.fit_diffusion(self.dataset, epochs=1, batch_size=4, seed=0)
        torch.manual_seed(1)
        other = Diffmv(self.dataset, **SMALL)
        other.load_state_dict(self.model.state_dict())
        self.assertTrue(other.diffusion_fitted)
        self.assertTrue(
            torch.equal(other.diffusion.prototypes, self.model.diffusion.prototypes)
        )

    def test_streaming_dataset(self):
        samples = _samples()
        for i, sample in enumerate(samples):
            sample["visit_id"] = f"v{i}"
        dataset = create_sample_dataset(
            samples, SCHEMA, {"label": "multiclass"}, in_memory=False
        )
        try:
            model = Diffmv(dataset, **SMALL)
            model.fit_diffusion(dataset, epochs=1, batch_size=4, seed=0)
            self.assertEqual(model(**_batch(dataset))["y_prob"].shape, (12, 3))
        finally:
            dataset.close()

    def test_rejects_bad_datasets(self):
        cases = {
            "two views": _dataset(
                _samples(), input_schema={"diagnoses": "nested_sequence"}
            ),
            "binary, multiclass or multilabel": _dataset(
                [dict(s, label=float(i)) for i, s in enumerate(_samples())],
                output_schema={"label": "regression"},
            ),
        }
        for message, dataset in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                Diffmv(dataset)
        sequence = _dataset(
            [dict(s, drugs=["m1"]) for s in _samples()],
            input_schema={"diagnoses": "nested_sequence", "drugs": "sequence"},
        )
        with self.assertRaisesRegex(TypeError, "nested sequences"):
            Diffmv(sequence)

    def test_rejects_bad_arguments(self):
        cases = {
            "divisible": {"embedding_dim": 10, "num_heads": 4},
            "at least 1": {"num_prototypes": 0},
            "sample_steps": {"sample_steps": 60, "num_timesteps": 50},
            "num_timesteps": {"num_timesteps": 12, "sample_steps": 5},
            "decode_threshold": {"decode_threshold": 1.0},
            "uncond_prob": {"uncond_prob": 1.0},
            "negative": {"guidance_scale": -1.0},
        }
        for message, kwargs in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                Diffmv(self.dataset, **{**SMALL, **kwargs})
        for kwargs in ({"epochs": 0}, {"batch_size": 0}, {"lr": 0.0}):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                self.model.fit_diffusion(self.dataset, **kwargs)

    def test_fit_diffusion_rejects_unusable_data(self):
        other = _dataset([dict(s, drugs=[["x"], ["y"]]) for s in _samples()])
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            self.model.fit_diffusion(other, epochs=1)
        incomplete = [dict(s, drugs=[["m1"], []]) for s in _samples()]
        with self.assertRaisesRegex(ValueError, "every view"):
            Diffmv(_dataset(incomplete), **SMALL).fit_diffusion(
                _dataset(incomplete), epochs=1
            )

    def test_last_visit_skips_empty_visits(self):
        visit = torch.tensor([[True, False, True], [True, True, False]])
        self.assertEqual(Diffmv._last_visit(visit).tolist(), [2, 1])
        samples = [
            dict(s, diagnoses=[["d1"], [], ["d2"]], drugs=[["m1"], [], ["m2"]])
            for s in _samples(4)
        ]
        dataset = _dataset(samples)
        model = Diffmv(dataset, **SMALL).eval()
        batch = _batch(dataset)
        trimmed = {key: batch[key][:, [0, 2]] for key in SCHEMA}
        torch.testing.assert_close(
            model(**batch)["y_prob"], model(**dict(batch, **trimmed))["y_prob"]
        )

    def test_view_with_only_unknown_codes_is_imputed(self):
        self.model.fit_diffusion(self.dataset, epochs=1, batch_size=4, seed=0)
        self.model.eval()
        batch = _batch(self.dataset)
        drugs = batch["drugs"].clone()
        drugs[1, 1] = 0
        drugs[1, 1, 0] = 1
        filled = self.model.impute(**dict(batch, drugs=drugs))["drugs"]
        self.assertGreaterEqual(filled[1, 1, 2:].sum().item(), 1)
        self.assertEqual(filled[1, 1, :2].sum().item(), 0)

    def test_eval_imputation_does_not_depend_on_batching(self):
        self.model.fit_diffusion(self.dataset, epochs=1, batch_size=4, seed=0)
        self.model.eval()
        whole = self.model.impute(**_batch(self.dataset))["drugs"]
        parts = torch.cat(
            [
                self.model.impute(**batch)["drugs"]
                for batch in get_dataloader(self.dataset, batch_size=5)
            ]
        )
        self.assertTrue(torch.equal(whole, parts))

    def test_fit_diffusion_leaves_no_gradients(self):
        self.model.fit_diffusion(self.dataset, epochs=1, batch_size=4, seed=0)
        self.assertTrue(all(p.grad is None for p in self.model.diffusion.parameters()))

    def test_rejects_bad_batches(self):
        batch = _batch(self.dataset)
        with self.assertRaisesRegex(ValueError, "Missing views"):
            self.model(diagnoses=batch["diagnoses"], label=batch["label"])
        with self.assertRaisesRegex(ValueError, "same visits"):
            self.model(**dict(batch, drugs=batch["drugs"][:, :1]))
        with self.assertRaisesRegex(ValueError, "outside its vocabulary"):
            self.model(**dict(batch, drugs=batch["drugs"] + 100))
        empty = {key: torch.zeros_like(batch[key]) for key in SCHEMA}
        with self.assertRaisesRegex(ValueError, "at least one code"):
            self.model(**dict(batch, **empty))


class TestKMeans(unittest.TestCase):
    def test_finds_separated_clusters(self):
        generator = torch.Generator().manual_seed(0)
        x = torch.cat(
            [
                torch.randn(20, 2) * 0.1 + c
                for c in (torch.tensor([5.0, 0]), torch.tensor([-5.0, 0]))
            ]
        )
        centroids = _kmeans(x, 2, generator)
        self.assertEqual(sorted(round(v) for v in centroids[:, 0].tolist()), [-5, 5])

    def test_few_points(self):
        generator = torch.Generator().manual_seed(0)
        x = torch.randn(2, 3)
        self.assertTrue(torch.equal(_kmeans(x, 4, generator), x[[0, 1, 0, 1]]))
        self.assertTrue(torch.equal(_kmeans(x[:0], 3, generator), torch.zeros(3, 3)))
        same = torch.ones(6, 3)
        self.assertTrue(torch.equal(_kmeans(same, 2, generator), torch.ones(2, 3)))


if __name__ == "__main__":
    unittest.main()
