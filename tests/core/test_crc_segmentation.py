import importlib.util
import unittest

import numpy as np
import torch

from pyhealth.calib.predictionset import ConformalRiskControl
from pyhealth.calib.predictionset.crc import _crc_threshold, _foreground
from pyhealth.datasets import create_sample_dataset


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


def risk(threshold, images, masks):
    losses = []
    for image, mask in zip(images, masks):
        found = image[mask > 0]
        losses.append((found < threshold).mean() if len(found) else 0.0)
    return np.array(losses)


def brute_force(images, masks, alpha):
    n = len(images)
    candidates = np.unique(np.concatenate([i.ravel() for i in images] + [[1.0]]))
    fits = [t for t in candidates if (risk(t, images, masks).sum() + 1) / (n + 1) <= alpha + 1e-12]
    return max(fits) if fits else -np.inf


def simulate(n, seed, shape=(8, 8)):
    rng = np.random.default_rng(seed)
    masks = (rng.random((n, *shape)) < rng.uniform(0.1, 0.5, (n, 1, 1))).astype(np.float32)
    images = np.clip(rng.normal(0.3 + 0.3 * masks, 0.2), 0, 1).astype(np.float32)
    return images, masks


class TestSegmentationCRC(unittest.TestCase):
    def calibrated(self, images, masks, alpha=0.2, **kwargs):
        model = Passthrough()
        predictor = ConformalRiskControl(model, alpha=alpha, **kwargs)
        predictor.calibrate(dataset(images[:, None], masks[:, None]))
        return predictor, model

    def test_threshold_matches_a_search_over_every_candidate(self):
        for seed in range(4):
            images, masks = simulate(12, seed)
            masks[0] = 0  # an image with nothing to find still counts toward n
            with self.subTest(seed=seed):
                predictor, model = self.calibrated(images, masks)
                self.assertAlmostEqual(float(predictor.t), brute_force(images, masks, 0.2), places=7)
                self.assertEqual(model.batch_sizes, [1] * 12)

    def test_equals_multilabel_control_over_flattened_masks(self):
        images, masks = simulate(15, 7)
        for loss in ("fnr", "miscoverage"):
            with self.subTest(loss=loss):
                predictor, _ = self.calibrated(images, masks, alpha=0.25, loss=loss)
                expected = _crc_threshold(images.reshape(15, -1), masks.reshape(15, -1), 0.25, loss)
                self.assertEqual(float(predictor.t), expected)

    def test_expected_fnr_is_controlled_on_new_images(self):
        images, masks = simulate(400, 1)
        predictor, _ = self.calibrated(images, masks, alpha=0.1)
        test_images, test_masks = simulate(400, 2)
        out = predictor(image=torch.tensor(test_images[:, None]))
        sets = out["y_predset"]
        self.assertEqual(sets.shape, (400, 8, 8))
        self.assertEqual(sets.dtype, torch.bool)
        missed = np.mean([
            (~s.numpy()[m > 0]).mean() for s, m in zip(sets, test_masks) if m.sum()
        ])
        self.assertAlmostEqual(missed, 0.1, delta=0.02)

    def test_too_few_images_keep_every_pixel_and_empty_masks_none(self):
        images, masks = simulate(3, 0)
        predictor, _ = self.calibrated(images, masks, alpha=0.1)
        self.assertTrue(predictor(image=torch.tensor(images[:, None]))["y_predset"].all())
        predictor, _ = self.calibrated(images, np.zeros_like(masks), alpha=0.5)
        self.assertEqual(float(predictor.t), 1.0)

    def test_ignored_pixels_are_not_foreground(self):
        images, masks = simulate(10, 3)
        padded_images = np.concatenate([images, np.zeros((10, 8, 2), np.float32)], axis=2)
        padded_masks = np.concatenate([masks, np.full((10, 8, 2), 255, np.float32)], axis=2)
        plain, _ = self.calibrated(images, masks)
        padded, _ = self.calibrated(padded_images, padded_masks)
        self.assertEqual(float(plain.t), float(padded.t))
        counted, _ = self.calibrated(padded_images, padded_masks, ignore_index=None)
        self.assertLess(float(counted.t), float(plain.t))

    def test_multiclass_foreground_or_one_class(self):
        probability = torch.tensor([[[[0.5, 0.1]], [[0.3, 0.2]], [[0.2, 0.7]]]])  # (1, 3, 1, 2)
        truth = torch.tensor([[[1, 2]]])
        foreground, positive = _foreground(probability, truth, None, 255)
        np.testing.assert_allclose(foreground.numpy(), [[[0.5, 0.9]]], atol=1e-6)
        self.assertEqual(positive.tolist(), [[[True, True]]])
        second, positive = _foreground(probability, truth[:, None], 2, 255)
        np.testing.assert_allclose(second.numpy(), [[[0.2, 0.7]]], atol=1e-6)
        self.assertEqual(positive.tolist(), [[[False, True]]])
        model = Passthrough("segmentation_multiclass")
        predictor = ConformalRiskControl(model, alpha=0.5, target_class=2)
        samples = dataset([probability[0].numpy()] * 3, [truth[0].numpy()] * 3)
        predictor.calibrate(samples)
        self.assertAlmostEqual(float(predictor.t), 0.7, places=6)
        self.assertEqual(predictor(image=probability)["y_predset"].tolist(), [[[False, True]]])

    def test_bad_arguments(self):
        one = torch.zeros(1, 1, 2, 2)
        with self.assertRaisesRegex(ValueError, "one-channel"):
            _foreground(one, None, 2, 255)
        with self.assertRaisesRegex(ValueError, "not one of"):
            _foreground(torch.zeros(1, 3, 2, 2), None, 3, 255)
        with self.assertRaisesRegex(ValueError, "not one of"):
            _foreground(torch.zeros(1, 3, 2, 2), None, -1, 255)
        with self.assertRaisesRegex(ValueError, "does not match"):
            _foreground(one, torch.zeros(1, 3, 3), None, 255)
        with self.assertRaisesRegex(NotImplementedError, "segmentation"):
            ConformalRiskControl(Passthrough("multiclass"), alpha=0.1)
        with self.assertRaisesRegex(ValueError, "target_class"):
            ConformalRiskControl(Passthrough("multilabel"), alpha=0.1, target_class=1)

    @unittest.skipUnless(importlib.util.find_spec("monai"), "UNet needs MONAI")
    def test_runs_with_unet(self):
        # UNet2D is used on purpose: an end-to-end check that CRC reads a real segmentation model's outputs.
        # Passthrough covers the threshold maths.
        from pyhealth.models import UNet2D

        images, masks = simulate(6, 0, shape=(16, 16))
        data = dataset(images[:, None], masks)
        model = UNet2D(data, in_channels=1, num_classes=2, base_channels=4, depth=2)
        predictor = ConformalRiskControl(model, alpha=0.3)
        predictor.calibrate(data)
        out = predictor(image=torch.tensor(images[:, None]))
        self.assertEqual(out["y_predset"].shape, (6, 16, 16))


if __name__ == "__main__":
    unittest.main()
