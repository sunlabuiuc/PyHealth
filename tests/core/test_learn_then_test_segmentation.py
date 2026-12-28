"""Learn then Test (Angelopoulos et al.) for segmentation masks."""

import importlib.util
import unittest
import warnings

import numpy as np
import torch

from pyhealth.calib.predictionset import LearnThenTest
from pyhealth.calib.predictionset.ltt import _image_losses, _ltt_threshold
from pyhealth.datasets import create_sample_dataset

GRID = np.linspace(0, 1, 101)


class Passthrough(torch.nn.Module):
    """A segmentation "model" whose probabilities are its input."""

    def __init__(self, mode="segmentation_binary"):
        super().__init__()
        self.mode = mode
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.batch_sizes = []

    @property
    def device(self):
        return self.weight.device

    def forward(self, image, mask=None, **kwargs):
        self.batch_sizes.append(len(image))
        out = {"y_prob": image, "logit": image}
        if mask is not None:
            out["y_true"] = mask
        return out


def dataset(images, masks):
    samples = [
        {"patient_id": f"p{i}", "image": np.asarray(a).tolist(), "mask": np.asarray(m).tolist()}
        for i, (a, m) in enumerate(zip(images, masks))
    ]
    return create_sample_dataset(samples, {"image": "tensor"}, {"mask": "tensor"})


def simulate(n, seed, shape=(8, 8)):
    rng = np.random.default_rng(seed)
    masks = (rng.random((n, *shape)) < rng.uniform(0.1, 0.5, (n, 1, 1))).astype(np.float32)
    images = np.clip(rng.normal(0.3 + 0.3 * masks, 0.2), 0, 1).astype(np.float32)
    return images, masks


def risk_of(threshold, images, masks, risk):
    values = []
    for image, mask in zip(images.astype(np.float64), masks):
        predicted = (image >= threshold) & (mask != 255)
        truth = mask == 1
        if risk == "fnr":
            values.append((truth & ~predicted).sum() / truth.sum() if truth.sum() else 0.0)
        else:
            values.append((predicted & ~truth).sum() / predicted.sum() if predicted.sum() else 0.0)
    return float(np.mean(values))


def calibrated(images, masks, **kwargs):
    model = Passthrough()
    predictor = LearnThenTest(model, **{"alpha": 0.2, "n_thresholds": 101, **kwargs})
    predictor.calibrate(dataset(images[:, None], masks[:, None]))
    return predictor, model


class TestImageLosses(unittest.TestCase):
    def test_match_a_direct_count_at_every_threshold(self):
        images, masks = simulate(1, 0, shape=(5, 6, 7))  # a volume
        masks[0, 0] = 255
        image = torch.tensor(images[0]).double()
        image[1] = torch.tensor(GRID[:42]).reshape(6, 7)  # values exactly on the grid
        positive = torch.tensor(masks[0] == 1)
        valid = torch.tensor(masks[0] != 255)
        for risk in ("fnr", "fdr"):
            with self.subTest(risk=risk):
                got = _image_losses(image, positive, valid, torch.tensor(GRID), risk)
                expected = [risk_of(t, image.numpy()[None], masks, risk) for t in GRID]
                np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)

    def test_empty_truth_and_empty_prediction(self):
        image = torch.tensor([[0.2, 0.3]], dtype=torch.float64)
        nothing = torch.zeros(1, 2, dtype=torch.bool)
        everything = torch.ones(1, 2, dtype=torch.bool)
        grid = torch.tensor([0.0, 0.5], dtype=torch.float64)
        self.assertEqual(_image_losses(image, nothing, everything, grid, "fnr").tolist(), [0.0, 0.0])
        self.assertEqual(_image_losses(image, nothing, everything, grid, "fdr").tolist(), [1.0, 0.0])


class TestSegmentation(unittest.TestCase):
    def test_threshold_equals_multilabel_control_over_flattened_masks(self):
        images, masks = simulate(200, 3)
        for risk, alpha in (("fnr", 0.2), ("fdr", 0.5)):
            for procedure in ("fixed_sequence", "bonferroni"):
                with self.subTest(risk=risk, procedure=procedure):
                    predictor, model = calibrated(images, masks, alpha=alpha, risk=risk, procedure=procedure)
                    expected = _ltt_threshold(
                        images.reshape(200, -1), masks.reshape(200, -1), alpha, 0.1, risk, procedure, GRID
                    )
                    self.assertTrue(predictor.certified)
                    self.assertEqual(float(predictor.t), expected)
                    self.assertEqual(model.batch_sizes, [1] * 200)

    def test_risk_is_controlled_on_new_images(self):
        test_images, test_masks = simulate(2000, 99)
        for risk, alpha in (("fnr", 0.2), ("fdr", 0.5)):
            with self.subTest(risk=risk):
                images, masks = simulate(300, 5)
                predictor, _ = calibrated(images, masks, alpha=alpha, risk=risk)
                out = predictor(image=torch.tensor(test_images[:, None]))
                self.assertEqual(out["y_predset"].shape, (2000, 8, 8))
                self.assertEqual(out["y_predset"].dtype, torch.bool)
                value = risk_of(float(predictor.t), test_images, test_masks, risk)
                self.assertLessEqual(value, alpha)
                self.assertGreater(value, alpha - 0.15)  # not trivially safe

    def test_fallback_is_the_safe_mask_and_warns(self):
        images, masks = simulate(3, 0)
        for risk, share in (("fnr", 1.0), ("fdr", 0.0)):
            with self.subTest(risk=risk), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                predictor, _ = calibrated(images, masks, alpha=0.05, risk=risk)
                self.assertFalse(predictor.certified)
                self.assertTrue(any("with 3 calibration samples" in str(w.message) for w in caught))
                sets = predictor(image=torch.tensor(images[:, None]))["y_predset"]
                self.assertEqual(float(sets.float().mean()), share)

    def test_ignored_pixels_count_in_neither_risk(self):
        images, masks = simulate(200, 3)
        padded_images = np.concatenate([images, np.ones((200, 8, 2), np.float32)], axis=2)
        padded_masks = np.concatenate([masks, np.full((200, 8, 2), 255, np.float32)], axis=2)
        for risk, alpha in (("fnr", 0.2), ("fdr", 0.5)):
            with self.subTest(risk=risk):
                plain, _ = calibrated(images, masks, alpha=alpha, risk=risk)
                padded, _ = calibrated(padded_images, padded_masks, alpha=alpha, risk=risk)
                self.assertEqual(float(plain.t), float(padded.t))

    def test_a_custom_grid_is_used(self):
        images, masks = simulate(200, 3)
        predictor, _ = calibrated(images, masks, thresholds=[0.3, 0.1, 0.1, 0.2])
        np.testing.assert_array_equal(predictor.thresholds, [0.1, 0.2, 0.3])
        self.assertIn(float(predictor.t), (0.1, 0.2, 0.3))

    def test_one_class_of_a_multiclass_model(self):
        probability = np.array([[[0.5, 0.1]], [[0.3, 0.2]], [[0.2, 0.7]]], np.float32)  # (3, 1, 2)
        truth = np.array([[1, 2]], np.float32)
        model = Passthrough("segmentation_multiclass")
        predictor = LearnThenTest(model, alpha=0.5, target_class=2, n_thresholds=11)
        predictor.calibrate(dataset([probability] * 20, [truth] * 20))
        # float32 0.7 is just below the grid point 0.7, so the last threshold that keeps it is 0.6
        self.assertAlmostEqual(float(predictor.t), 0.6)
        out = predictor(image=torch.tensor(probability[None]))
        self.assertEqual(out["y_predset"].tolist(), [[[False, True]]])

    def test_arguments(self):
        with self.assertRaisesRegex(NotImplementedError, "segmentation"):
            LearnThenTest(Passthrough("multiclass"), alpha=0.1)
        with self.assertRaisesRegex(ValueError, "target_class"):
            LearnThenTest(Passthrough("multilabel"), alpha=0.1, target_class=1)
        for bad in ([], [-0.1, 0.5], [0.5, 1.5], [float("nan")]):
            with self.subTest(thresholds=bad), self.assertRaisesRegex(ValueError, "thresholds"):
                LearnThenTest(Passthrough(), alpha=0.1, thresholds=bad)

    @unittest.skipUnless(importlib.util.find_spec("monai"), "UNet needs MONAI")
    def test_runs_with_unet(self):
        from pyhealth.models import UNet2D

        images, masks = simulate(6, 0, shape=(16, 16))
        data = dataset(images[:, None], masks)
        model = UNet2D(data, in_channels=1, num_classes=2, base_channels=4, depth=2)
        predictor = LearnThenTest(model, alpha=0.9, delta=0.5)
        predictor.calibrate(data)
        out = predictor(image=torch.tensor(images[:, None]))
        self.assertEqual(out["y_predset"].shape, (6, 16, 16))


if __name__ == "__main__":
    unittest.main()
