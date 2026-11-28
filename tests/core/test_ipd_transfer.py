"""Tests for IPDTransfer and the IPD helpers with tiny synthetic tensors."""

import unittest

import numpy as np
import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import IPDTransfer
from pyhealth.models.ipd_transfer import estimate_ipd, pairwise_series_distance

T, K, Q = 12, 3, 2


def make_dataset(n: int = 6, with_sources: bool = True):
    """n samples, 2 classes, target (T, K) and Q paired sources (Q, T, K)."""
    gen = torch.Generator().manual_seed(0)
    samples = []
    for i in range(n):
        sample = {
            "patient_id": f"p{i % 3}",
            "record_id": f"r{i}",
            "signal": torch.randn(T, K, generator=gen).tolist(),
            "label": ["sitting", "walking"][i % 2],
        }
        if with_sources:
            sample["source_signal"] = torch.randn(Q, T, K, generator=gen).tolist()
        samples.append(sample)
    schema = {"signal": "tensor"}
    if with_sources:
        schema["source_signal"] = "tensor"
    return create_sample_dataset(
        samples, input_schema=schema, output_schema={"label": "multiclass"}
    )


def brute_force_dtw(a: np.ndarray, b: np.ndarray) -> float:
    n, m = len(a), len(b)
    d = np.full((n + 1, m + 1), np.inf)
    d[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = (a[i - 1] - b[j - 1]) ** 2 + min(
                d[i - 1, j], d[i, j - 1], d[i - 1, j - 1]
            )
    return float(np.sqrt(d[n, m]))


class TestIPDHelpers(unittest.TestCase):
    def test_euclidean_distance(self):
        a = np.array([[0.0, 3.0], [1.0, 1.0]])
        b = np.array([[4.0, 0.0], [1.0, 1.0]])
        np.testing.assert_allclose(
            pairwise_series_distance(a, b, "euclidean"), [5.0, 0.0]
        )

    def test_dtw_matches_brute_force(self):
        rng = np.random.default_rng(1)
        a, b = rng.normal(size=(4, 7)), rng.normal(size=(4, 7))
        expected = [brute_force_dtw(a[i], b[i]) for i in range(4)]
        np.testing.assert_allclose(pairwise_series_distance(a, b, "dtw"), expected)

    def test_dtw_handles_time_shift_better_than_euclidean(self):
        a = np.array([[0, 0, 1, 2, 1, 0, 0]], dtype=float)
        b = np.roll(a, 1, axis=1)
        dtw = pairwise_series_distance(a, b, "dtw")[0]
        euc = pairwise_series_distance(a, b, "euclidean")[0]
        self.assertAlmostEqual(dtw, 0.0)
        self.assertGreater(euc, 0.0)

    def test_dtw_window_is_upper_bound(self):
        rng = np.random.default_rng(2)
        a, b = rng.normal(size=(3, 8)), rng.normal(size=(3, 8))
        full = pairwise_series_distance(a, b, "dtw")
        banded = pairwise_series_distance(a, b, "dtw", window=1)
        self.assertTrue(np.all(banded >= full - 1e-12))

    def test_distance_input_validation(self):
        with self.assertRaises(ValueError):
            pairwise_series_distance(np.zeros((2, 3)), np.zeros((2, 4)))
        with self.assertRaises(ValueError):
            pairwise_series_distance(np.zeros((2, 3)), np.zeros((2, 3)), "boss")

    def test_ipd_orders_domains_by_similarity(self):
        rng = np.random.default_rng(0)
        target = rng.normal(size=(10, T, K))
        near = target + rng.normal(scale=0.05, size=target.shape)
        far = target + rng.normal(scale=1.0, size=target.shape)
        g_near = estimate_ipd(near, target, "dtw", n_bootstrap=100)
        g_far = estimate_ipd(far, target, "dtw", n_bootstrap=100)
        self.assertGreater(g_near, 0.0)
        self.assertLess(g_near, g_far)

    def test_ipd_is_reproducible_and_validates(self):
        rng = np.random.default_rng(0)
        x, y = rng.normal(size=(5, T, K)), rng.normal(size=(5, T, K))
        self.assertEqual(
            estimate_ipd(x, y, "euclidean", 50, seed=3),
            estimate_ipd(x, y, "euclidean", 50, seed=3),
        )
        with self.assertRaises(ValueError):
            estimate_ipd(x[:1], y[:1], "euclidean")
        with self.assertRaises(ValueError):
            estimate_ipd(x, y[:, :, :2], "euclidean")


class TestIPDTransferModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.dataset = make_dataset()
        cls.batch = next(iter(get_dataloader(cls.dataset, batch_size=4)))

    def test_instantiation(self):
        for backbone in ("resnet", "lstm"):
            model = IPDTransfer(self.dataset, backbone=backbone, hidden_dim=8)
            self.assertEqual(model.n_channels, K)
            self.assertEqual(model.fc.out_features, 2)
        with self.assertRaises(ValueError):
            IPDTransfer(self.dataset, backbone="transformer")
        with self.assertRaises(ValueError):
            IPDTransfer(self.dataset, feature_key="missing")

    def test_forward_shapes(self):
        for backbone in ("resnet", "lstm"):
            model = IPDTransfer(self.dataset, backbone=backbone, hidden_dim=8)
            out = model(**self.batch, embed=True)
            self.assertEqual(tuple(out["logit"].shape), (4, 2))
            self.assertEqual(tuple(out["y_prob"].shape), (4, 2))
            self.assertEqual(tuple(out["embed"].shape), (4, 8))
            self.assertEqual(out["loss"].dim(), 0)
            torch.testing.assert_close(
                out["y_prob"].sum(dim=1), torch.ones(4), rtol=1e-5, atol=1e-5
            )

    def test_forward_without_label(self):
        model = IPDTransfer(self.dataset, hidden_dim=8)
        batch = {k: v for k, v in self.batch.items() if k != "label"}
        out = model(**batch)
        self.assertNotIn("loss", out)
        self.assertEqual(tuple(out["y_prob"].shape), (4, 2))

    def test_backward_computes_gradients(self):
        model = IPDTransfer(self.dataset, hidden_dim=8)
        model(**self.batch)["loss"].backward()
        grads = [
            p.grad
            for name, p in model.named_parameters()
            if p.requires_grad and name != "_dummy_param"  # BaseModel device probe
        ]
        self.assertTrue(all(g is not None for g in grads))
        self.assertGreater(sum(float(g.abs().sum()) for g in grads), 0.0)

    def test_pretrain_on_sources_report(self):
        model = IPDTransfer(self.dataset, hidden_dim=8)
        before = [p.detach().clone() for p in model.parameters()]
        info = model.pretrain_on_sources(
            self.dataset,
            epochs=1,
            batch_size=4,
            metric="euclidean",
            n_bootstrap=20,
            source_names=["torso", "right_arm"],
        )
        self.assertEqual(info["sources"], ["torso", "right_arm"])
        self.assertEqual(sorted(info["order"]), ["right_arm", "torso"])
        self.assertAlmostEqual(sum(info["lambda"]), 1.0)
        # Decreasing IPD: the most similar source is visited last.
        g = dict(zip(info["sources"], info["ipd"]))
        self.assertGreaterEqual(g[info["order"][0]], g[info["order"][1]])
        # per_domain decay: lr is eta0 * (1 - lambda) for each source.
        lam = dict(zip(info["sources"], info["lambda"]))
        for name, lr in zip(info["order"], info["final_lr"]):
            self.assertAlmostEqual(lr, 5e-4 * (1 - lam[name]))
        after = list(model.parameters())
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(after, before)))

    def test_pretrain_per_epoch_decay_and_orders(self):
        model = IPDTransfer(self.dataset, hidden_dim=8)
        info = model.pretrain_on_sources(
            self.dataset, epochs=2, batch_size=4, metric="euclidean",
            n_bootstrap=20, lr_decay="per_epoch", order="reverse", max_pairs=4,
        )
        lam = dict(zip(info["sources"], info["lambda"]))
        for name, lr in zip(info["order"], info["final_lr"]):
            self.assertAlmostEqual(lr, 5e-4 * (1 - lam[name]) ** 2)
        g = dict(zip(info["sources"], info["ipd"]))
        self.assertLessEqual(g[info["order"][0]], g[info["order"][1]])
        info = model.pretrain_on_sources(
            self.dataset, epochs=1, metric="euclidean", n_bootstrap=20,
            order="random",
        )
        self.assertEqual(len(info["order"]), Q)

    def test_pretrain_validation(self):
        model = IPDTransfer(self.dataset, hidden_dim=8)
        with self.assertRaises(ValueError):
            model.pretrain_on_sources(self.dataset, lr_decay="cosine")
        with self.assertRaises(ValueError):
            model.pretrain_on_sources(self.dataset, order="alphabetical")
        no_sources = make_dataset(with_sources=False)
        model = IPDTransfer(no_sources, hidden_dim=8)
        with self.assertRaises(ValueError):
            model.pretrain_on_sources(no_sources, epochs=1, metric="euclidean")

    def test_state_dict_round_trip(self):
        model = IPDTransfer(self.dataset, hidden_dim=8).eval()
        clone = IPDTransfer(self.dataset, hidden_dim=8).eval()
        clone.load_state_dict(model.state_dict())
        with torch.no_grad():
            torch.testing.assert_close(
                model(**self.batch)["logit"], clone(**self.batch)["logit"]
            )


if __name__ == "__main__":
    unittest.main()
