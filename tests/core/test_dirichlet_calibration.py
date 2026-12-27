"""DirichletCalibration against Kull et al. 2019: softmax(W ln q + b) with ODIR."""

import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.special import log_softmax

from pyhealth.calib.calibration import DirichletCalibration
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import MLP

TARGET = "pyhealth.calib.calibration.dircal.prepare_numpy_dataset"


def make_dataset(n_classes=4):
    samples = [
        {
            "patient_id": f"p{i}",
            "record_id": f"r{i}",
            "x": [float(i), 1.0, 0.5],
            "label": i % n_classes,
        }
        for i in range(16)
    ]
    return create_sample_dataset(
        samples,
        input_schema={"x": "tensor"},
        output_schema={"label": "multiclass"},
        dataset_name="dircal_test",
    )


def make_model(n_classes=4):
    return MLP(make_dataset(n_classes), embedding_dim=4, hidden_dim=4)


def fit(logits, labels, n_classes=4, **kwargs):
    calibrator = DirichletCalibration(make_model(n_classes))
    with mock.patch(TARGET, return_value={"y_true": labels, "logit": logits}):
        calibrator.calibrate(cal_dataset=None, **kwargs)
    return calibrator


def calibrated(calibrator, logits):
    with torch.no_grad():
        new_logits, _ = calibrator._forward(torch.tensor(logits))
    return torch.softmax(new_logits, dim=1).numpy()


def miscalibrated_data(n=8000, k=4, seed=0):
    rng = np.random.default_rng(seed)
    logits = rng.normal(scale=2.0, size=(n, k)).astype(np.float32)
    bias = np.array([0.3, -0.2, 0.1, -0.2])[:k]
    probs = np.exp(log_softmax(0.5 * log_softmax(logits, axis=1) + bias, axis=1))
    labels = (probs.cumsum(axis=1) > rng.random((n, 1))).argmax(axis=1)
    return logits, labels.astype(np.int64)


def reference_fit(logits, labels, lam, mu):
    """Independent fit of the ODIR objective with scipy, returning (probs_fn, value)."""
    k = logits.shape[1]
    z = torch.tensor(logits, dtype=torch.float64)
    y = torch.tensor(labels)
    design = torch.cat([torch.log_softmax(z, 1), torch.ones(len(z), 1, dtype=torch.float64)], 1)

    def objective(flat):
        w = flat.reshape(k, k + 1)
        nll = F.cross_entropy(design @ w.T, y)
        off = w[:, :k] - torch.diag(torch.diagonal(w[:, :k]))
        return nll + lam * (off**2).sum() / (k * (k - 1)) + mu * (w[:, k] ** 2).sum() / k

    def fun(x):
        flat = torch.tensor(x, dtype=torch.float64, requires_grad=True)
        value = objective(flat)
        value.backward()
        return value.item(), flat.grad.numpy()

    start = np.hstack([np.eye(k), np.zeros((k, 1))]).ravel()
    result = minimize(
        fun, start, jac=True, method="L-BFGS-B",
        options={"maxiter": 20000, "ftol": 1e-16, "gtol": 1e-11, "maxcor": 30},
    )
    weights = result.x.reshape(k, k + 1)

    def probs(test_logits):
        q = log_softmax(np.asarray(test_logits, dtype=np.float64), axis=1)
        return np.exp(log_softmax(np.hstack([q, np.ones((len(q), 1))]) @ weights.T, axis=1))

    return probs, result.fun


def objective_value(calibrator, logits, labels, lam, mu):
    k = logits.shape[1]
    with torch.no_grad():
        out, weights = calibrator._forward(torch.tensor(logits))
        nll = F.cross_entropy(out, torch.tensor(labels))
        off = weights[:, :k] - torch.diag(torch.diagonal(weights[:, :k]))
        reg = lam * (off**2).sum() / (k * (k - 1)) + mu * (weights[:, k] ** 2).sum() / k
    return float(nll + reg)


class TestDirichletCalibration(unittest.TestCase):
    def test_fit_matches_an_independent_minimiser_of_the_paper_objective(self):
        logits, labels = miscalibrated_data()
        held_out, _ = miscalibrated_data(n=500, seed=99)
        for lam, mu in ((1e-3, 1e-3), (1e-2, 1e-1), (0.5, 0.05)):
            with self.subTest(reg_lambda=lam, reg_mu=mu):
                calibrator = fit(logits, labels, reg_lambda=lam, reg_mu=mu)
                reference, best = reference_fit(logits, labels, lam, mu)
                # The calibrator runs in float32 and the reference in float64, so
                # the achieved objective may exceed the optimum by float32 round-off.
                self.assertLessEqual(
                    objective_value(calibrator, logits, labels, lam, mu), best + 5e-5
                )
                np.testing.assert_allclose(
                    calibrated(calibrator, held_out), reference(held_out), atol=2e-3
                )

    def test_reg_mu_defaults_to_reg_lambda(self):
        logits, labels = miscalibrated_data(n=3000, seed=1)
        implicit = fit(logits, labels, reg_lambda=0.02)
        explicit = fit(logits, labels, reg_lambda=0.02, reg_mu=0.02)
        np.testing.assert_allclose(
            calibrated(implicit, logits), calibrated(explicit, logits), atol=1e-6
        )

    def test_output_depends_only_on_the_base_probabilities(self):
        logits, labels = miscalibrated_data(n=3000, seed=2)
        calibrator = fit(logits, labels)
        for shift in (-4.0, 3.0, 25.0):
            with self.subTest(shift=shift):
                np.testing.assert_allclose(
                    calibrated(calibrator, logits),
                    calibrated(calibrator, logits + shift),
                    atol=1e-5,
                )

    def test_calibration_is_unchanged_by_relabelling_the_classes(self):
        logits, labels = miscalibrated_data(n=4000, seed=3)
        for permutation in ([2, 0, 3, 1], [3, 2, 1, 0], [1, 0, 2, 3]):
            with self.subTest(permutation=permutation):
                permutation = np.array(permutation)
                inverse = np.argsort(permutation)
                plain = fit(logits, labels)
                permuted = fit(logits[:, permutation], inverse[labels])
                np.testing.assert_allclose(
                    calibrated(plain, logits),
                    calibrated(permuted, logits[:, permutation])[:, inverse],
                    atol=1e-3,
                )

    def test_intercepts_change_the_output(self):
        calibrator = DirichletCalibration(make_model())
        calibrator.num_classes = 4
        weights = np.hstack([np.eye(4), np.zeros((4, 1))])
        calibrator.weights = torch.nn.Parameter(torch.tensor(weights.ravel(), dtype=torch.float32))
        logits = torch.randn(10, 4)
        before = calibrator._forward(logits)[0].detach().clone()
        weights[:, 4] = [3.0, -2.0, 1.0, 0.5]
        calibrator.weights = torch.nn.Parameter(torch.tensor(weights.ravel(), dtype=torch.float32))
        after = calibrator._forward(logits)[0].detach()
        self.assertGreater((before - after).abs().max().item(), 1e-2)

    def test_identity_parameters_leave_the_probabilities_unchanged(self):
        calibrator = DirichletCalibration(make_model())
        calibrator.num_classes = 4
        calibrator.weights = torch.nn.Parameter(
            torch.tensor(np.hstack([np.eye(4), np.zeros((4, 1))]).ravel(), dtype=torch.float32)
        )
        logits = np.random.default_rng(0).normal(size=(20, 4)).astype(np.float32)
        np.testing.assert_allclose(
            calibrated(calibrator, logits),
            np.exp(log_softmax(logits, axis=1)),
            atol=1e-6,
        )

    def test_calibration_lowers_held_out_nll(self):
        logits, labels = miscalibrated_data(n=6000, seed=4)
        held_logits, held_labels = miscalibrated_data(n=6000, seed=5)
        calibrator = fit(logits, labels)

        def nll(probs):
            return float(-np.log(probs[np.arange(len(probs)), held_labels]).mean())

        before = nll(np.exp(log_softmax(held_logits, axis=1)))
        self.assertLess(nll(calibrated(calibrator, held_logits)), before - 0.05)

    def test_strong_regularisation_pushes_off_diagonals_and_intercepts_to_zero(self):
        logits, labels = miscalibrated_data(n=3000, seed=6)
        calibrator = fit(logits, labels, reg_lambda=1e4, reg_mu=1e4)
        weights = calibrator.weights.detach().reshape(4, 5).numpy()
        off_diagonal = weights[:, :4] - np.diag(np.diag(weights[:, :4]))
        self.assertLess(np.abs(off_diagonal).max(), 0.02)
        self.assertLess(np.abs(weights[:, 4]).max(), 0.02)

    def test_labels_may_be_a_column(self):
        logits, labels = miscalibrated_data(n=2000, seed=7)
        flat = fit(logits, labels)
        column = fit(logits, labels[:, None])
        np.testing.assert_allclose(
            calibrated(flat, logits), calibrated(column, logits), atol=1e-6
        )

    def test_forward_returns_normalised_probabilities_and_a_loss(self):
        model = make_model()
        dataset = make_dataset()
        calibrator = DirichletCalibration(model)
        calibrator.calibrate(cal_dataset=dataset)
        batch = next(iter(get_dataloader(dataset, batch_size=8, shuffle=False)))
        with torch.no_grad():
            out = calibrator(**batch)
        np.testing.assert_allclose(out["y_prob"].sum(dim=1).numpy(), 1.0, atol=1e-5)
        self.assertTrue(torch.isfinite(out["loss"]))

    def test_a_single_class_is_rejected(self):
        calibrator = DirichletCalibration(make_model())
        data = {"y_true": np.zeros(5, dtype=np.int64), "logit": np.zeros((5, 1), dtype=np.float32)}
        with mock.patch(TARGET, return_value=data):
            with self.assertRaisesRegex(ValueError, "at least two classes"):
                calibrator.calibrate(cal_dataset=None)


if __name__ == "__main__":
    unittest.main()
