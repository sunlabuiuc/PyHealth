"""UNETR wrapper: same contract as UNet/SegResNet, MONAI network inside."""

import unittest

import numpy as np
import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import UNETR

try:
    import monai  # noqa: F401
    HAS_MONAI = True
except ImportError:
    HAS_MONAI = False

SMALL = {"hidden_size": 48, "mlp_dim": 96, "num_heads": 4, "feature_size": 8}


def _dataset(shape=(32, 32, 32), classes=3):
    rng = np.random.default_rng(0)
    samples = [{"patient_id": f"p{i}", "image": torch.tensor(rng.normal(size=(1, *shape)), dtype=torch.float32),
                "mask": torch.tensor(rng.integers(0, classes, size=shape), dtype=torch.long)} for i in range(3)]
    return create_sample_dataset(samples, {"image": "tensor"}, {"mask": "tensor"}, in_memory=True)


@unittest.skipUnless(HAS_MONAI, "monai is not installed")
class TestUNETR(unittest.TestCase):
    def test_forward_backward_and_shapes(self):
        dataset = _dataset()
        model = UNETR(dataset, num_classes=3, spatial_dim=3, in_channels=1, **SMALL)
        self.assertEqual(model.img_size, (32, 32, 32))
        batch = next(iter(get_dataloader(dataset, 2, shuffle=False)))
        out = model(**batch)
        self.assertEqual(tuple(out["y_prob"].shape), (2, 3, 32, 32, 32))
        self.assertEqual(tuple(out["logit"].shape), (2, 3, 32, 32, 32))
        out["loss"].backward()
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        np.testing.assert_allclose(out["y_prob"].sum(dim=1).detach().numpy(), 1.0, rtol=1e-5)

    def test_state_round_trip_gives_the_same_output(self):
        dataset = _dataset()
        kwargs = dict(num_classes=3, spatial_dim=3, in_channels=1, **SMALL)
        first, second = UNETR(dataset, **kwargs), UNETR(dataset, **kwargs)
        second.load_state_dict(first.state_dict())
        first.eval(); second.eval()
        batch = next(iter(get_dataloader(dataset, 1, shuffle=False)))
        with torch.no_grad():
            torch.testing.assert_close(first(**batch)["y_prob"], second(**batch)["y_prob"])

    def test_volumes_smaller_than_img_size_are_padded_and_cropped_back(self):
        dataset = _dataset(shape=(20, 27, 35))
        kwargs = dict(num_classes=3, spatial_dim=3, in_channels=1, **SMALL)
        model = UNETR(dataset, **kwargs)                                   # inferred: rounded up to multiples of 16
        self.assertEqual(model.img_size, (32, 32, 48))
        model.eval()
        batch = next(iter(get_dataloader(dataset, 2, shuffle=False)))
        with torch.no_grad():
            self.assertEqual(tuple(model(**batch)["y_prob"].shape), (2, 3, 20, 27, 35))
        with self.assertRaises(ValueError):
            UNETR(dataset, img_size=(16, 32, 48), **kwargs)(**batch)       # an input larger than the network

    def test_bad_sizes_and_arguments_are_rejected(self):
        dataset = _dataset()
        kwargs = dict(num_classes=3, spatial_dim=3, in_channels=1, **SMALL)
        with self.assertRaises(ValueError):
            UNETR(dataset, img_size=(30, 32, 32), **kwargs)
        with self.assertRaises(ValueError):
            UNETR(dataset, num_classes=3, spatial_dim=3, in_channels=1, hidden_size=50, num_heads=4)
        with self.assertRaises(TypeError):
            UNETR(dataset, depth=3, **kwargs)


if __name__ == "__main__":
    unittest.main()
