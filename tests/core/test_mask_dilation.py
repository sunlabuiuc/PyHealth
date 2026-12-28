"""Conformal mask dilation (Mossina and Friedrich, MICCAI 2025)."""

import importlib.util
import unittest
import warnings

import numpy as np
import torch
from scipy import ndimage

from pyhealth.calib.predictionset import ConformalMaskDilation
from pyhealth.calib.predictionset.mask_dilation import (
    _conformal_quantile,
    _distances,
    _margin_needed,
    _predicted_mask,
)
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


def simulate(n, seed, size=16):
    """Square objects; the model finds each one shrunk by 0 to 3 pixels a side."""
    rng = np.random.default_rng(seed)
    images = np.zeros((n, size, size), np.float32)
    masks = np.zeros((n, size, size), np.float32)
    for i in range(n):
        top, left = rng.integers(0, size - 9, 2)
        side, shrink = rng.integers(8, 10), rng.integers(0, 4)
        masks[i, top : top + side, left : left + side] = 1
        images[i, top + shrink : top + side - shrink, left + shrink : left + side - shrink] = 0.9
    return images, masks


def dilate(mask, steps, structure):
    if steps == 0:
        return mask
    element = ndimage.generate_binary_structure(mask.ndim, 1 if structure == "cross" else mask.ndim)
    return ndimage.binary_dilation(mask, element, iterations=steps)


def simulate_classes(n, seed, size=18):
    """Two classes, one square each: class 1 is found 0 or 1 pixel too small a side,
    class 2 is found 1 or 2 too small. The bottom row is ignored (255)."""
    rng = np.random.default_rng(seed)
    images = np.zeros((n, 3, size, size), np.float32)
    images[:, 0] = 0.6  # background unless another class is more probable
    masks = np.zeros((n, size, size), np.float32)
    for i in range(n):
        for label, start, shrink in ((1, 1, rng.integers(0, 2)), (2, 10, rng.integers(1, 3))):
            top, left = start, int(rng.integers(1, 10))
            masks[i, top : top + 6, left : left + 6] = label
            images[i, label, top + shrink : top + 6 - shrink, left + shrink : left + 6 - shrink] = 0.9
    masks[:, -1] = 255
    return images, masks


def calibrated(images, masks, **kwargs):
    model = Passthrough()
    predictor = ConformalMaskDilation(model, **{"alpha": 0.1, **kwargs})
    predictor.calibrate(dataset(images[:, None], masks[:, None]))
    return predictor, model


class TestDilation(unittest.TestCase):
    def test_distances_count_the_dilations(self):
        rng = np.random.default_rng(0)
        for shape in ((9, 11), (6, 7, 8)):
            for structure in ("cross", "square"):
                with self.subTest(shape=shape, structure=structure):
                    mask = rng.random(shape) < 0.03
                    mask.flat[5] = True
                    distance = _distances(mask, structure)
                    for steps in range(6):
                        np.testing.assert_array_equal(distance <= steps, dilate(mask, steps, structure))

    def test_margin_needed_matches_dilating_step_by_step(self):
        rng = np.random.default_rng(1)
        for trial in range(30):
            predicted = rng.random((8, 8)) < 0.05
            predicted.flat[rng.integers(64)] = True
            truth = rng.random((8, 8)) < 0.3
            truth.flat[0] = True
            for coverage in (0.5, 0.9, 1.0):
                steps = 0
                while (dilate(predicted, steps, "cross") & truth).sum() / truth.sum() < coverage:
                    steps += 1
                self.assertEqual(_margin_needed(predicted, truth, coverage, "cross"), steps, (trial, coverage))

    def test_a_share_that_equals_the_coverage_is_enough(self):
        truth = np.ones((1, 10), bool)
        predicted = np.zeros((1, 10), bool)
        predicted[0, :9] = True
        self.assertEqual(_margin_needed(predicted, truth, 0.9, "cross"), 0.0)

    def test_nothing_predicted_or_nothing_true(self):
        nothing = np.zeros((4, 4), bool)
        something = np.eye(4, dtype=bool)
        self.assertEqual(_margin_needed(nothing, something, 0.9, "cross"), np.inf)
        self.assertEqual(_margin_needed(something, nothing, 0.9, "cross"), 0.0)
        self.assertEqual(_margin_needed(nothing, nothing, 0.9, "cross"), 0.0)

    def test_hard_mask(self):
        binary = torch.tensor([[[[0.5, 0.49]]]])
        self.assertEqual(_predicted_mask(binary, None).tolist(), [[[True, False]]])
        multi = torch.tensor([[[[0.4, 0.2, 0.2]], [[0.35, 0.5, 0.1]], [[0.25, 0.3, 0.7]]]])
        self.assertEqual(_predicted_mask(multi, None).tolist(), [[[False, True, True]]])
        self.assertEqual(_predicted_mask(multi, 2).tolist(), [[[False, False, True]]])
        for y_prob, target in ((binary, 2), (multi, 3), (multi, -1)):
            with self.subTest(target=target), self.assertRaises(ValueError):
                _predicted_mask(y_prob, target)


class TestQuantile(unittest.TestCase):
    def test_order_statistic(self):
        scores = [3.0, 1.0, 2.0, 5.0, 4.0, 9.0, 7.0, 8.0, 6.0]
        # (9 + 1)(1 - 0.1) = 9 although floating point gives 9.000000000000002
        self.assertEqual(_conformal_quantile(scores, 0.1), 9.0)
        self.assertEqual(_conformal_quantile(scores, 0.5), 5.0)
        self.assertEqual(_conformal_quantile(scores, 0.05), np.inf)


class TestPredictor(unittest.TestCase):
    def test_coverage_on_new_images(self):
        test_images, test_masks = simulate(400, 1000)
        shares = []
        for seed in range(20):
            images, masks = simulate(40, seed)
            predictor, _ = calibrated(images, masks, alpha=0.3, coverage=0.99)
            out = predictor(image=torch.tensor(test_images[:, None]))["y_predset"].numpy()
            covered = (out & (test_masks > 0)).sum(axis=(1, 2)) / test_masks.sum(axis=(1, 2))
            shares.append((covered >= 0.99).mean())
        self.assertGreaterEqual(np.mean(shares), 0.7 - 0.02)

    def test_masks_are_dilated_by_the_margin(self):
        images, masks = simulate(30, 2)
        predictor, model = calibrated(images, masks)
        self.assertEqual(model.batch_sizes, [1] * 30)
        self.assertTrue(0 < predictor.margin < np.inf)
        out = predictor(image=torch.tensor(images[:, None]))
        self.assertEqual(out["y_predset"].dtype, torch.bool)
        for image, got in zip(images, out["y_predset"].numpy()):
            np.testing.assert_array_equal(got, dilate(image >= 0.5, int(predictor.margin), "cross"))

    def test_square_needs_no_more_dilations_than_cross(self):
        images, masks = simulate(30, 3)
        cross, _ = calibrated(images, masks, coverage=1.0)
        square, _ = calibrated(images, masks, coverage=1.0, structure="square")
        self.assertLess(square.margin, cross.margin)

    def test_too_few_images_keep_the_whole_image_and_warn(self):
        images, masks = simulate(3, 0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            predictor, _ = calibrated(images, masks, alpha=0.1)
        self.assertEqual(predictor.margin, np.inf)
        self.assertTrue(any("no finite margin" in str(w.message) for w in caught))
        self.assertTrue(predictor(image=torch.tensor(images[:, None]))["y_predset"].all())

    def test_an_empty_prediction_stays_empty_under_a_finite_margin(self):
        images, masks = simulate(30, 2)
        predictor, _ = calibrated(images, masks)
        self.assertFalse(predictor(image=torch.zeros(1, 1, 16, 16))["y_predset"].any())

    def test_multiclass_foreground_or_one_class(self):
        images, masks = simulate_classes(20, 4)
        labels = images.argmax(axis=1)
        margins = {}
        for target in (None, 1, 2):
            with self.subTest(target_class=target):
                predictor = ConformalMaskDilation(
                    Passthrough("segmentation_multiclass"), alpha=0.1, coverage=1.0, target_class=target
                )
                predictor.calibrate(dataset(images, masks))

                def chosen(mask, target=target):
                    return (mask != 0) & (mask != 255) if target is None else mask == target

                scores = []
                for label, mask in zip(labels, masks):
                    steps = 0
                    while (chosen(mask) & ~dilate(chosen(label), steps, "cross")).any():
                        steps += 1
                    scores.append(steps)
                expected = sorted(scores)[18]  # ceil(21 * 0.9) = 19th smallest of 20
                self.assertEqual(predictor.margin, expected)
                got = predictor(image=torch.tensor(images))["y_predset"].numpy()
                for label, out in zip(labels, got):
                    np.testing.assert_array_equal(out, dilate(chosen(label), expected, "cross"))
                margins[target] = predictor.margin
        # the class left out does not count: class 1 alone needs a smaller margin
        self.assertLess(margins[1], margins[2])

    def test_ignored_pixels_are_not_foreground(self):
        images, masks = simulate(30, 2)
        padded_images = np.concatenate([images, np.zeros((30, 16, 3), np.float32)], axis=2)
        padded_masks = np.concatenate([masks, np.full((30, 16, 3), 255, np.float32)], axis=2)
        plain, _ = calibrated(images, masks)
        padded, _ = calibrated(padded_images, padded_masks)
        self.assertEqual(plain.margin, padded.margin)

    def test_volumes(self):
        truth = np.zeros((4, 6, 6), np.float32)
        truth[1:4, 2:5, 2:5] = 1
        image = np.zeros_like(truth)
        image[2, 3, 3] = 1.0
        predictor = ConformalMaskDilation(Passthrough(), alpha=0.1, coverage=1.0)
        predictor.calibrate(dataset([image[None]] * 20, [truth] * 20))
        self.assertEqual(predictor.margin, 3.0)  # a corner is one step away on each axis
        out = predictor(image=torch.tensor(image[None, None]))
        self.assertEqual(out["y_predset"].shape, (1, 4, 6, 6))
        self.assertTrue(out["y_predset"][0].numpy()[truth > 0].all())

    def test_arguments(self):
        with self.assertRaisesRegex(NotImplementedError, "segmentation"):
            ConformalMaskDilation(Passthrough("multilabel"), alpha=0.1)
        for bad in ({"alpha": 0.0}, {"alpha": 1.0}, {"coverage": 0.0}, {"coverage": 1.1}, {"structure": "disk"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ConformalMaskDilation(Passthrough(), **{"alpha": 0.1, **bad})
        with self.assertRaises(TypeError):
            ConformalMaskDilation(Passthrough(), alpha="0.1")
        with self.assertRaises(RuntimeError):
            ConformalMaskDilation(Passthrough(), alpha=0.1)(image=torch.zeros(1, 1, 2, 2))

    # skipped without MONAI, like the UNet test of ConformalRiskControl
    @unittest.skipUnless(importlib.util.find_spec("monai"), "UNet needs MONAI")
    def test_runs_with_unet(self):
        from pyhealth.models import UNet2D

        images, masks = simulate(6, 0)
        data = dataset(images[:, None], masks)
        model = UNet2D(data, in_channels=1, num_classes=2, base_channels=4, depth=2)
        predictor = ConformalMaskDilation(model, alpha=0.5)
        predictor.calibrate(data)
        out = predictor(image=torch.tensor(images[:, None]))
        self.assertEqual(out["y_predset"].shape, (6, 16, 16))


if __name__ == "__main__":
    unittest.main()
