import math
import unittest

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import DensityVAE, FedWeight
from pyhealth.models.fedweight import (
    density_ratio_weights,
    fedavg,
    train_fedweight,
    weighted_bce,
)
from pyhealth.trainer import Trainer


def _samples(n, offset=0, codes=("a", "b", "c")):
    """Samples where code ``a`` marks the positives."""
    return [
        {
            "patient_id": f"p{offset + i}",
            "codes": [codes[0]] if i % 3 == 0 else list(codes[1:]),
            "labs": [float(i % 5), float(i % 2)],
            "label": int(i % 3 == 0),
        }
        for i in range(n)
    ]


def _dataset(samples, input_schema=None, output_schema=None):
    return create_sample_dataset(
        samples,
        input_schema=input_schema or {"codes": "multi_hot", "labs": "tensor"},
        output_schema=output_schema or {"label": "binary"},
    )


class TestFedWeight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = _dataset(_samples(12))

    def setUp(self):
        torch.manual_seed(0)
        self.model = FedWeight(self.dataset, hidden_dims=(8,))

    def test_features_put_binary_columns_first(self):
        batch = next(iter(get_dataloader(self.dataset, batch_size=12)))
        x = self.model.features(**batch)
        self.assertEqual(x.shape, (12, 5))
        self.assertEqual(self.model.n_binary, 3)
        self.assertTrue(torch.equal(x[:, :3], batch["codes"]))
        self.assertTrue(torch.equal(x[:, 3:], batch["labs"]))

    def test_paper_defaults_and_init(self):
        model = FedWeight(self.dataset)
        linears = [m for m in model.mlp if isinstance(m, torch.nn.Linear)]
        self.assertEqual([m.out_features for m in linears], [16, 16, 1])
        self.assertTrue(all((m.bias == 0).all() for m in linears))

    def test_forward_weights_the_loss(self):
        batch = next(iter(get_dataloader(self.dataset, batch_size=12)))
        plain = self.model(**batch)
        self.assertEqual(plain["y_prob"].shape, (12, 1))
        ones = self.model(**batch, sample_weight=torch.ones(12))
        self.assertAlmostEqual(plain["loss"].item(), ones["loss"].item(), places=6)
        doubled = self.model(**batch, sample_weight=torch.full((12,), 2.0))
        self.assertAlmostEqual(
            doubled["loss"].item(), 2 * plain["loss"].item(), places=5
        )
        zero = self.model(**batch, sample_weight=torch.zeros(12))
        self.assertEqual(zero["loss"].item(), 0.0)

    def test_trains_with_the_trainer(self):
        trainer = Trainer(model=self.model, enable_logging=False)
        trainer.train(
            train_dataloader=get_dataloader(self.dataset, batch_size=4), epochs=1
        )
        self.assertIn(
            "pr_auc", trainer.evaluate(get_dataloader(self.dataset, batch_size=4))
        )

    def test_rejects_unsuitable_datasets(self):
        with self.assertRaisesRegex(ValueError, "binary label"):
            FedWeight(
                _dataset(
                    [{**s, "label": s["labs"][0]} for s in _samples(6)],
                    output_schema={"label": "regression"},
                )
            )
        with self.assertRaisesRegex(TypeError, "'multi_hot' and 'tensor'"):
            FedWeight(_dataset(_samples(6), input_schema={"codes": "sequence"}))
        with self.assertRaisesRegex(ValueError, "hidden_dims"):
            FedWeight(self.dataset, hidden_dims=(0,))


class TestDensityVAE(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.x = torch.cat(
            [torch.randint(0, 2, (40, 6)).float(), torch.randn(40, 2)], dim=1
        )

    def test_fit_lowers_the_loss_and_is_reproducible(self):
        first = DensityVAE(6, 2, latent_dim=2)
        state = {k: v.clone() for k, v in first.state_dict().items()}
        global_state = torch.get_rng_state()
        losses = first.fit(self.x, epochs=30, lr=1e-2, seed=1)
        self.assertTrue(torch.equal(global_state, torch.get_rng_state()))
        self.assertLess(losses[-1], losses[0])
        second = DensityVAE(6, 2, latent_dim=2)
        second.load_state_dict(state)
        self.assertEqual(second.fit(self.x, epochs=30, lr=1e-2, seed=1), losses)

    def test_log_density_is_deterministic_and_favours_seen_rows(self):
        vae = DensityVAE(6, 0, latent_dim=2)
        seen = torch.tensor([[1.0, 1, 1, 0, 0, 0]]).repeat(32, 1)
        vae.fit(seen, epochs=60, lr=1e-2, seed=0)
        self.assertTrue(torch.equal(vae.log_density(seen), vae.log_density(seen)))
        unseen = torch.tensor([[0.0, 0, 0, 1, 1, 1]])
        self.assertGreater(
            vae.log_density(seen[:1]).item(), vae.log_density(unseen).item()
        )

    def test_handles_only_one_kind_of_column(self):
        for n_binary, n_continuous in ((3, 0), (0, 3)):
            vae = DensityVAE(n_binary, n_continuous, hidden_dims=(), latent_dim=2)
            x = torch.rand(8, 3).round() if n_binary else torch.randn(8, 3)
            vae.fit(x, epochs=1)
            self.assertTrue(torch.isfinite(vae.log_density(x)).all())

    def test_rejects_bad_arguments(self):
        with self.assertRaisesRegex(ValueError, "columns"):
            DensityVAE(0, 0)
        with self.assertRaisesRegex(ValueError, "positive"):
            DensityVAE(2, 0, latent_dim=0)
        vae = DensityVAE(2, 0)
        with self.assertRaisesRegex(ValueError, "x must be"):
            vae.fit(torch.zeros(4, 3))
        with self.assertRaisesRegex(ValueError, "x must be"):
            vae.fit(torch.zeros(0, 2))
        with self.assertRaisesRegex(ValueError, "positive"):
            vae.fit(torch.zeros(4, 2), epochs=0)


class TestWeightsAndAveraging(unittest.TestCase):
    def test_density_ratio_follows_eq3(self):
        torch.manual_seed(0)
        target, source = DensityVAE(4, 0, latent_dim=2), DensityVAE(4, 0, latent_dim=2)
        x = torch.randint(0, 2, (6, 4)).float()
        log_ratio = target.log_density(x) - source.log_density(x)
        weights = density_ratio_weights(target, source, x, lam=0.5)
        self.assertTrue(torch.allclose(weights, torch.exp(0.5 * log_ratio)))
        no_shift = density_ratio_weights(target, source, x, lam=0.0)
        self.assertTrue(torch.equal(no_shift, torch.ones(6)))

    def test_log_weight_is_clipped(self):
        class Fixed(DensityVAE):
            def __init__(self, value):
                super().__init__(1, 0)
                self.value = value

            def log_density(self, x):
                return torch.full((len(x),), self.value)

        x = torch.zeros(2, 1)
        high = density_ratio_weights(Fixed(500.0), Fixed(0.0), x, max_log_weight=3.0)
        low = density_ratio_weights(Fixed(-500.0), Fixed(0.0), x, max_log_weight=3.0)
        self.assertTrue(torch.allclose(high, torch.full((2,), math.exp(3.0))))
        self.assertTrue(torch.allclose(low, torch.full((2,), math.exp(-3.0))))
        with self.assertRaisesRegex(ValueError, "lam"):
            density_ratio_weights(Fixed(0.0), Fixed(0.0), x, lam=-1.0)
        with self.assertRaisesRegex(ValueError, "max_log_weight"):
            density_ratio_weights(Fixed(0.0), Fixed(0.0), x, max_log_weight=0.0)

    def test_fedavg_weights_by_size(self):
        states = [
            {"w": torch.tensor([1.0, 2.0]), "steps": torch.tensor(3)},
            {"w": torch.tensor([4.0, 8.0]), "steps": torch.tensor(9)},
        ]
        averaged = fedavg(states, [3, 1])
        self.assertTrue(torch.allclose(averaged["w"], torch.tensor([1.75, 3.5])))
        self.assertEqual(averaged["steps"].item(), 3)
        for sizes in ([1], [0, 0], [-1, 2]):
            with self.subTest(sizes=sizes), self.assertRaises(ValueError):
                fedavg(states, sizes)
        with self.assertRaises(ValueError):
            fedavg([], [])

    def test_weighted_bce(self):
        logit = torch.tensor([[0.0], [2.0]])
        y = torch.tensor([[1.0], [0.0]])
        per_sample = torch.nn.functional.binary_cross_entropy_with_logits(
            logit, y, reduction="none"
        )
        weight = torch.tensor([[3.0], [0.5]])
        self.assertAlmostEqual(
            weighted_bce(logit, y, weight).item(),
            (per_sample * weight).mean().item(),
            places=6,
        )


class TestTrainFedWeight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The target shares code "a" with source "near" only.
        cls.dataset = _dataset(
            _samples(30)
            + _samples(30, offset=30, codes=("a", "d", "e"))
            + _samples(30, offset=60)
        )
        cls.sources = {
            "near": cls.dataset.subset(range(30)),
            "far": cls.dataset.subset(range(30, 60)),
        }
        cls.target = cls.dataset.subset(range(60, 90))
        cls.vae_fit = {"epochs": 40, "lr": 1e-2}

    def _model(self):
        torch.manual_seed(0)
        return FedWeight(self.dataset, hidden_dims=(8,))

    def _train(self, model, **kwargs):
        return train_fedweight(
            model,
            self.sources,
            self.target,
            val=self.target,
            vae_fit_kwargs=self.vae_fit,
            **{"rounds": 5, "lr": 1e-2, **kwargs},
        )

    def test_weights_favour_patients_like_the_target(self):
        result = self._train(self._model(), rounds=1)
        near, far = result["weights"]["near"], result["weights"]["far"]
        self.assertEqual((len(near), len(far)), (30, 30))
        self.assertGreater(near.mean().item(), far.mean().item())

    def test_fedavg_baseline_has_unit_weights(self):
        result = self._train(self._model(), rounds=1, reweight=False)
        for weights in result["weights"].values():
            self.assertTrue(torch.equal(weights, torch.ones(30)))

    def test_learns_and_keeps_the_best_round(self):
        model = self._model()
        result = self._train(model, rounds=20, patience=20)
        history = result["history"]
        self.assertEqual([h["round"] for h in history], list(range(1, 21)))
        best = max(history, key=lambda h: h["val_auprc"])
        self.assertEqual(result["best_round"], best["round"])
        self.assertGreater(best["val_auprc"], 0.9)
        model.eval()
        batch = next(iter(get_dataloader(self.target, batch_size=30)))
        with torch.no_grad():
            loss = model(**batch)["loss"].item()
        self.assertAlmostEqual(loss, best["val_loss"], places=5)

    def test_stops_after_patience_rounds(self):
        result = self._train(self._model(), rounds=50, patience=2, lr=1e-9)
        self.assertEqual(len(result["history"]), 3)
        self.assertEqual(result["best_round"], 1)

    def test_lam_zero_matches_fedavg(self):
        fedweight = self._train(self._model(), rounds=3, lam=0.0)
        fedavg_run = self._train(self._model(), rounds=3, reweight=False)
        self.assertEqual(fedweight["history"], fedavg_run["history"])

    def test_streaming_datasets_give_the_same_run(self):
        streamed = create_sample_dataset(
            _samples(30)
            + _samples(30, offset=30, codes=("a", "d", "e"))
            + _samples(30, offset=60),
            input_schema={"codes": "multi_hot", "labs": "tensor"},
            output_schema={"label": "binary"},
            in_memory=False,
        )
        try:
            torch.manual_seed(0)
            model = FedWeight(streamed, hidden_dims=(8,))
            result = train_fedweight(
                model,
                {
                    "near": streamed.subset(range(30)),
                    "far": streamed.subset(range(30, 60)),
                },
                streamed.subset(range(60, 90)),
                val=streamed.subset(range(60, 90)),
                vae_fit_kwargs=self.vae_fit,
                rounds=3,
                lr=1e-2,
            )
        finally:
            streamed.close()
        self.assertEqual(
            result["history"], self._train(self._model(), rounds=3)["history"]
        )

    def test_rejects_non_finite_features(self):
        broken = _dataset(
            [
                {**s, "labs": [math.nan, 1.0]} if i == 0 else s
                for i, s in enumerate(_samples(12))
            ]
        )
        model = FedWeight(broken, hidden_dims=(4,))
        with self.assertRaisesRegex(ValueError, "NaN or infinite"):
            train_fedweight(model, {"a": broken.subset(range(6))}, broken, val=broken)

    def test_is_reproducible_and_leaves_global_state(self):
        model = self._model()
        state = torch.get_rng_state()
        first = self._train(model, rounds=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        second = self._train(self._model(), rounds=2)
        self.assertEqual(first["history"], second["history"])

    def test_rejects_bad_inputs(self):
        model = self._model()
        single = self.dataset.subset([1, 2])
        with self.assertRaisesRegex(ValueError, "both classes"):
            train_fedweight(model, self.sources, self.target, val=single)
        with self.assertRaisesRegex(ValueError, "at least one source"):
            train_fedweight(model, {}, self.target, val=self.target)
        with self.assertRaisesRegex(ValueError, "no samples"):
            train_fedweight(
                model, {"empty": self.dataset.subset([])}, self.target, val=self.target
            )
        with self.assertRaisesRegex(ValueError, "positive"):
            train_fedweight(model, self.sources, self.target, val=self.target, rounds=0)
        other = _dataset(_samples(6))
        with self.assertRaisesRegex(ValueError, "fixed width"):
            train_fedweight(model, self.sources, self.target, val=other)


if __name__ == "__main__":
    unittest.main()
