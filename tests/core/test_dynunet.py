"""DynUNet wrapper: the nnU-Net topology rule, and the same contract as UNet/SegResNet."""

import unittest

import numpy as np
import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import DynUNet
from pyhealth.models.dynunet import downsampling_strides

try:
    import monai  # noqa: F401
    HAS_MONAI = True
except ImportError:
    HAS_MONAI = False


def _dataset(shape=(16, 32, 32), classes=3):
    rng = np.random.default_rng(0)
    samples = [{"patient_id": f"p{i}", "image": torch.tensor(rng.normal(size=(1, *shape)), dtype=torch.float32),
                "mask": torch.tensor(rng.integers(0, classes, size=shape), dtype=torch.long)} for i in range(3)]
    return create_sample_dataset(samples, {"image": "tensor"}, {"mask": "tensor"}, in_memory=True)


class TestTopology(unittest.TestCase):
    def test_each_side_is_halved_until_four_voxels(self):
        self.assertEqual(downsampling_strides((96, 128, 128)),                     # 96 -> 6 (4 times), 128 -> 4 (5 times)
                         [[1, 1, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2], [1, 2, 2]])
        self.assertEqual(downsampling_strides((16, 128, 128)),                     # 16 -> 4 (twice)
                         [[1, 1, 1], [2, 2, 2], [2, 2, 2], [1, 2, 2], [1, 2, 2], [1, 2, 2]])
        self.assertEqual(downsampling_strides((7, 8)), [[1, 1], [1, 2]])


@unittest.skipUnless(HAS_MONAI, "monai is not installed")
class TestDynUNet(unittest.TestCase):
    def _model(self, dataset, **kwargs):
        return DynUNet(dataset, num_classes=3, spatial_dim=3, in_channels=1, base_channels=4, **kwargs)

    def test_forward_backward_and_shapes(self):
        dataset = _dataset()
        model = self._model(dataset)
        out = model(**next(iter(get_dataloader(dataset, 2, shuffle=False))))
        self.assertEqual(tuple(out["y_prob"].shape), (2, 3, 16, 32, 32))
        out["loss"].backward()
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        np.testing.assert_allclose(out["y_prob"].sum(dim=1).detach().numpy(), 1.0, rtol=1e-5)

    def test_sizes_that_are_not_multiples_of_the_stride_are_padded_and_cropped_back(self):
        dataset = _dataset(shape=(11, 27, 35))
        model = self._model(dataset, img_size=(16, 32, 32))
        model.eval()
        with torch.no_grad():
            out = model(**next(iter(get_dataloader(dataset, 2, shuffle=False))))
        self.assertEqual(tuple(out["y_prob"].shape), (2, 3, 11, 27, 35))

    def test_channels_follow_the_cap_and_state_round_trips(self):
        dataset = _dataset()
        first, second = self._model(dataset, max_channels=8), self._model(dataset, max_channels=8)
        self.assertEqual(max(p.shape[0] for p in first.parameters() if p.dim() == 5), 8)
        second.load_state_dict(first.state_dict())
        first.eval(); second.eval()
        batch = next(iter(get_dataloader(dataset, 1, shuffle=False)))
        with torch.no_grad():
            torch.testing.assert_close(first(**batch)["y_prob"], second(**batch)["y_prob"])

    def test_bad_arguments_are_rejected(self):
        dataset = _dataset()
        for bad in ({"depth": 3}, {"norm": "batch"}):
            with self.assertRaises(TypeError):
                self._model(dataset, **bad)
        with self.assertRaises(ValueError):
            self._model(dataset, img_size=(4, 4, 4))                # nothing to downsample


if __name__ == "__main__":
    unittest.main()
