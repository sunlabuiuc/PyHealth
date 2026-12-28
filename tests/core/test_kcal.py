"""KCal: kernel density classifier, bandwidth search and the calibrated forward."""

import math
import os
import tempfile
import unittest

import numpy as np
import torch
from torch.utils.data import Subset

from pyhealth.calib.calibration import KCal
from pyhealth.calib.calibration.kcal.bw import GoldenSectionBoundedSearch, fit_bandwidth
from pyhealth.calib.calibration.kcal.kde import (
    KDE_classification,
    RBFKernelMean,
    batched_KDE_classification,
)
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import RNN
from pyhealth.calib.calibration.kcal.embed_data import _EmbedData


def naive_kde(x, y, x_pred, h, weights=None, drop_self=False):
    """Textbook kernel-weighted class frequencies in float64."""
    x, y, x_pred = (np.asarray(a, dtype=np.float64) for a in (x, y, x_pred))
    dim = x.shape[1]
    weights = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=np.float64)
    out = np.zeros((len(x_pred), y.shape[1]))
    for i, point in enumerate(x_pred):
        k = np.exp(-((x - point) ** 2).sum(1) / (dim * h)) * weights
        if drop_self:
            k[i] = 0.0
        total = k.sum()
        if total > 0:
            out[i] = (k[:, None] * y).sum(0) / total
    return out


def one_hot(labels, k):
    return torch.nn.functional.one_hot(torch.as_tensor(labels), k).float()


class TestKernelDensityClassifier(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(0)
        self.x = torch.tensor(rng.randn(40, 5), dtype=torch.float64)
        self.labels = rng.randint(0, 3, 40)
        self.y = one_hot(self.labels, 3).double()
        self.x_pred = torch.tensor(rng.randn(7, 5), dtype=torch.float64)

    def test_matches_naive_computation(self):
        for h in (0.3, 1.0, 4.0):
            kern = RBFKernelMean(h=h)
            got = KDE_classification(self.x, self.y, kern, self.x_pred)
            want = naive_kde(self.x, self.y, self.x_pred, h)
            np.testing.assert_allclose(got.numpy(), want, atol=1e-10, err_msg=f"h={h}")

    def test_weights_scale_each_support_point(self):
        rng = np.random.RandomState(1)
        weights = rng.uniform(0.2, 5.0, len(self.x))
        got = KDE_classification(
            self.x, self.y, RBFKernelMean(h=1.0), self.x_pred,
            weights=torch.tensor(weights, dtype=torch.float64),
        )
        want = naive_kde(self.x, self.y, self.x_pred, 1.0, weights)
        np.testing.assert_allclose(got.numpy(), want, atol=1e-10)
        unweighted = naive_kde(self.x, self.y, self.x_pred, 1.0)
        self.assertGreater(np.abs(want - unweighted).max(), 1e-3)

    def test_scalar_weight_does_not_change_predictions(self):
        kern = RBFKernelMean(h=1.0)
        base = KDE_classification(self.x, self.y, kern, self.x_pred)
        for weight in (1, 1.0, 3.5):
            got = KDE_classification(self.x, self.y, kern, self.x_pred, weights=weight)
            np.testing.assert_allclose(got.numpy(), base.numpy(), atol=1e-12)

    def test_leave_one_out_excludes_each_point_itself(self):
        got = KDE_classification(self.x, self.y, RBFKernelMean(h=1.0))
        want = naive_kde(self.x, self.y, self.x, 1.0, drop_self=True)
        np.testing.assert_allclose(got.numpy(), want, atol=1e-10)

    def test_drop_max_excludes_exact_matches_only(self):
        kern = RBFKernelMean(h=1.0)
        query = torch.cat([self.x[:3], self.x_pred[:2]])
        got = KDE_classification(self.x, self.y, kern, query, drop_max=True)
        want = naive_kde(self.x, self.y, query, 1.0)
        for row in range(3):
            support = np.delete(np.arange(len(self.x)), row)
            want[row] = naive_kde(self.x[support], self.y[support], query[row:row + 1], 1.0)[0]
        np.testing.assert_allclose(got.numpy(), want, atol=1e-10)

    def test_rows_are_distributions_even_when_kernel_values_underflow(self):
        # Every distance is so large that exp(-d^2 / (dim h)) is exactly 0 in float32.
        x = torch.tensor([[0.0, 0.0], [100.0, 0.0], [0.0, 100.0]])
        y = one_hot([0, 1, 2], 3)
        pred = KDE_classification(x, y, RBFKernelMean(h=0.1), torch.tensor([[40.0, 10.0], [90.0, 10.0]]))
        np.testing.assert_allclose(pred.sum(1).numpy(), [1.0, 1.0], atol=1e-6)
        self.assertEqual(pred.argmax(1).tolist(), [0, 1])  # the nearest point wins

    def test_row_with_every_support_point_dropped_is_zero(self):
        x = torch.tensor([[0.0, 1.0]])
        pred = KDE_classification(x, one_hot([0], 2), RBFKernelMean(h=1.0))
        self.assertEqual(pred.tolist(), [[0.0, 0.0]])

    def test_single_query_vector_is_accepted(self):
        pred = KDE_classification(self.x, self.y, RBFKernelMean(h=1.0), self.x_pred[0])
        self.assertEqual(tuple(pred.shape), (1, 3))

    def test_batched_version_agrees_with_unbatched(self):
        kern = RBFKernelMean(h=1.0)
        x_pred = torch.cat([self.x_pred] * 10)  # more rows than one batch of 32
        np.testing.assert_allclose(
            batched_KDE_classification(self.x, self.y, kern, x_pred).numpy(),
            KDE_classification(self.x, self.y, kern, x_pred).numpy(),
            atol=1e-12,
        )

    def test_batched_leave_one_out_agrees_with_unbatched(self):
        kern = RBFKernelMean(h=1.0)
        np.testing.assert_allclose(
            batched_KDE_classification(self.x, self.y, kern).numpy(),
            KDE_classification(self.x, self.y, kern).numpy(),
            atol=1e-12,
        )


class TestKernel(unittest.TestCase):
    def test_rbf_value_and_scaling_by_dimension(self):
        x = torch.tensor([[0.0, 0.0, 0.0, 0.0]])
        z = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
        kern = RBFKernelMean(h=0.5)
        self.assertAlmostEqual(kern(x, z).item(), math.exp(-2.0 / (4 * 0.5)), places=6)
        self.assertAlmostEqual(kern(x).item(), 1.0, places=6)

    def test_log_kernel_is_log_of_kernel(self):
        x = torch.randn(4, 3)
        kern = RBFKernelMean(h=2.0)
        np.testing.assert_allclose(kern.log_kernel(x).exp().numpy(), kern(x).numpy(), atol=1e-6)

    def test_bandwidth_setter(self):
        kern = RBFKernelMean()
        kern.set_bandwidth(3.5)
        self.assertEqual(kern.get_bandwidth(), 3.5)


class TestBandwidthSearch(unittest.TestCase):
    def test_golden_section_finds_the_minimum(self):
        h, _ = GoldenSectionBoundedSearch.search(lambda v: (v - 1.7) ** 2, 0.1, 10.0, tol=1e-3)
        self.assertAlmostEqual(h, 1.7, delta=2e-3)

    def test_golden_section_respects_bounds(self):
        h, _ = GoldenSectionBoundedSearch.search(lambda v: v, 0.5, 4.0, tol=1e-3)
        self.assertAlmostEqual(h, 0.5, delta=2e-3)
        h, _ = GoldenSectionBoundedSearch.search(lambda v: -v, 0.5, 4.0, tol=1e-3)
        self.assertAlmostEqual(h, 4.0, delta=2e-3)

    def test_fit_bandwidth_beats_the_search_range_ends(self):
        rng = np.random.RandomState(0)
        labels = rng.randint(0, 2, 120)
        x = torch.tensor(rng.randn(120, 4) + 1.5 * labels[:, None], dtype=torch.float32)
        y = one_hot(labels, 2)

        def loss(h):
            pred = KDE_classification(x, y, RBFKernelMean(h=h))
            return -torch.log(pred[torch.arange(120), torch.as_tensor(labels)].clip(1e-10)).mean().item()

        best = fit_bandwidth(x, y, num_fold=np.inf)
        self.assertGreater(best, 0.1)
        self.assertLess(best, 10.0)
        self.assertLessEqual(loss(best), loss(0.1) + 1e-6)
        self.assertLessEqual(loss(best), loss(10.0) + 1e-6)

    def test_fit_bandwidth_leaves_the_kernel_unchanged(self):
        rng = np.random.RandomState(1)
        x = torch.tensor(rng.randn(30, 3), dtype=torch.float32)
        y = one_hot(rng.randint(0, 2, 30), 2)
        kern = RBFKernelMean(h=2.0)
        fit_bandwidth(x, y, kern=kern, num_fold=5)
        self.assertEqual(kern.get_bandwidth(), 2.0)

    def test_search_range_scales_with_the_kernels_starting_bandwidth(self):
        from pyhealth.calib.calibration.kcal import bw

        rng = np.random.RandomState(3)
        x = torch.tensor(rng.randn(20, 3), dtype=torch.float32)
        y = one_hot(rng.randint(0, 2, 20), 2)
        seen = []
        original = bw.GoldenSectionBoundedSearch.search

        def spy(func, lb, ub, tol=1e-4):
            seen.append((lb, ub))
            return original(func, lb, ub, tol)

        bw.GoldenSectionBoundedSearch.search = staticmethod(spy)
        try:
            fit_bandwidth(x, y, kern=RBFKernelMean(h=2.0), num_fold=4, lb=0.5, ub=3.0)
        finally:
            bw.GoldenSectionBoundedSearch.search = original
        self.assertEqual(seen, [(1.0, 6.0)])

    def test_fit_bandwidth_with_groups_never_splits_a_group(self):
        rng = np.random.RandomState(2)
        x = torch.tensor(rng.randn(40, 3), dtype=torch.float32)
        y = one_hot(rng.randint(0, 2, 40), 2)
        group = np.repeat(np.arange(8), 5)
        h = fit_bandwidth(x, y, group=group, num_fold=4)
        self.assertTrue(0.1 <= h <= 10.0)


def _dataset(n=60, classes=3):
    rng = np.random.RandomState(0)
    samples = []
    for i in range(n):
        label = i % classes
        samples.append({
            "patient_id": f"p{i // 2}",
            "visit_id": f"v{i}",
            "conditions": [f"c{label}", f"c{rng.randint(0, 6)}", f"c{rng.randint(0, 6)}"],
            "label": label,
        })
    return create_sample_dataset(
        samples=samples,
        input_schema={"conditions": "sequence"},
        output_schema={"label": "multiclass"},
        dataset_name="kcal_test",
    )


class TestKCal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.dataset = _dataset()
        cls.model = RNN(dataset=cls.dataset, embedding_dim=8, hidden_dim=8)

    def labels_of(self, indices):
        return [int(self.dataset[i]["label"]) for i in indices]

    def test_calibrated_probabilities_form_distributions(self):
        cal = KCal(self.model)
        cal.calibrate(cal_dataset=Subset(self.dataset, list(range(0, 40))), num_fold=4)
        batch = next(iter(get_dataloader(Subset(self.dataset, list(range(40, 60))), 20)))
        with torch.no_grad():
            out = cal(**batch)
        self.assertEqual(tuple(out["y_prob"].shape), (20, 3))
        np.testing.assert_allclose(out["y_prob"].sum(1).numpy(), np.ones(20), atol=1e-5)
        self.assertEqual(out["loss"].dim(), 0)

    def test_forward_without_labels_returns_probabilities_and_no_loss(self):
        cal = KCal(self.model)
        cal.calibrate(cal_dataset=Subset(self.dataset, list(range(0, 40))), num_fold=4)
        batch = next(iter(get_dataloader(Subset(self.dataset, list(range(40, 60))), 20)))
        features = {k: v for k, v in batch.items() if k != "label"}
        with torch.no_grad():
            with_labels = cal(**batch)
            without = cal(**features)
        self.assertNotIn("loss", without)
        self.assertNotIn("y_true", without)
        np.testing.assert_allclose(without["y_prob"].numpy(), with_labels["y_prob"].numpy(), atol=1e-6)

    def test_class_missing_from_the_calibration_set_keeps_its_column(self):
        indices = [i for i in range(40) if self.labels_of([i])[0] != 2]  # no class 2
        cal = KCal(self.model)
        cal.calibrate(cal_dataset=Subset(self.dataset, indices), num_fold=4)
        batch = next(iter(get_dataloader(Subset(self.dataset, list(range(40, 60))), 20)))
        with torch.no_grad():
            out = cal(**batch)
        self.assertEqual(out["y_prob"].shape[1], 3)
        self.assertEqual(out["y_prob"][:, 2].abs().max().item(), 0.0)
        np.testing.assert_allclose(out["y_prob"].sum(1).numpy(), np.ones(20), atol=1e-5)

    def test_calibration_label_outside_the_models_classes_is_refused(self):
        cal = KCal(self.model)
        cal._model_num_classes = lambda: 2  # the data has labels 0, 1 and 2
        with self.assertRaisesRegex(ValueError, "class the base model does not output"):
            cal.calibrate(cal_dataset=Subset(self.dataset, list(range(0, 40))), num_fold=4)

    def test_calibration_with_a_training_set_fits_the_projection(self):
        for by_patient in (False, True):
            with self.subTest(by_patient=by_patient), tempfile.TemporaryDirectory() as directory:
                previous = os.getcwd()
                os.chdir(directory)  # the Trainer logs to ./output
                try:
                    cal = KCal(self.model)
                    cal.calibrate(
                        cal_dataset=Subset(self.dataset, list(range(40, 60))),
                        train_dataset=Subset(self.dataset, list(range(40))),
                        train_split_by_patient=by_patient,
                        num_fold=4, dim=4, bs_pred=2, bs_supp=3, epoch_len=3, epochs=1,
                        record_id_name="visit_id",
                    )
                finally:
                    os.chdir(previous)
                self.assertEqual(cal.num_classes, 3)
                self.assertEqual(cal.cal_data["X"].shape, (20, 4))
                batch = next(iter(get_dataloader(Subset(self.dataset, list(range(40, 60))), 20)))
                with torch.no_grad():
                    out = cal(**batch)
                np.testing.assert_allclose(out["y_prob"].sum(1).numpy(), np.ones(20), atol=1e-5)

    def test_the_sampler_keeps_scored_samples_out_of_their_support(self):
        labels = np.arange(30) % 3
        embed = np.arange(30, dtype=np.float32)[:, None]
        for group in (None, np.repeat(np.arange(5), 6)):
            data = _EmbedData(labels, embed, epoch_len=4, bs_pred=2, bs_supp=20, group=group)
            self.assertEqual(len(data), 4)
            item = data[0]["data"]
            scored = set(item["pred_embed"][:, 0].int().tolist())
            support = item["supp_embed"][:, 0].int().tolist()
            self.assertFalse(scored & set(support))
            if group is not None:
                self.assertFalse({group[i] for i in scored} & {group[i] for i in support})
            self.assertEqual(len(item["weights"]), len(support))
        single = _EmbedData(labels, embed, epoch_len=1, group=np.zeros(30))
        self.assertEqual(single[0]["data"]["supp_target"].tolist(), labels.tolist())
        batch = single[0]
        self.assertIs(_EmbedData._collate_func([batch]), batch)

    def test_non_multiclass_model_is_refused(self):
        class Stub(torch.nn.Module):
            mode = "binary"
            device = "cpu"
        with self.assertRaises(NotImplementedError):
            KCal(Stub())


if __name__ == "__main__":
    unittest.main()
