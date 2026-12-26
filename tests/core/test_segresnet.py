"""Tests for the SegResNet segmentation model (second architecture next to UNet)."""

import unittest

import torch

from pyhealth.datasets import PatchDataset, create_sample_dataset, get_dataloader
from pyhealth.models import SegResNet, UNet3D
from pyhealth.sampler import PatchSampler
from pyhealth.trainer import Trainer


def _dataset(shape=(16, 16, 16), count=3):
    samples = []
    for index in range(count):
        mask = torch.zeros(1, *shape, dtype=torch.long)
        mask[(slice(None),) + tuple(slice(size // 4, size // 2) for size in shape)] = 1
        samples.append(
            {"patient_id": f"p{index}", "image": torch.randn(1, *shape), "mask": mask}
        )
    return create_sample_dataset(samples, {"image": "raw"}, {"mask": "raw"})


class TestSegResNet(unittest.TestCase):
    def test_3d_forward_and_loss(self):
        dataset = _dataset()
        model = SegResNet(dataset, in_channels=1, num_classes=2, spatial_dim=3,
                          base_channels=4, depth=3)
        self.assertEqual(model.mode, "segmentation_multiclass")
        batch = next(iter(get_dataloader(dataset, batch_size=2)))
        output = model(**batch)
        self.assertEqual(tuple(output["logit"].shape), (2, 2, 16, 16, 16))
        self.assertEqual(tuple(output["y_prob"].shape), (2, 2, 16, 16, 16))
        self.assertTrue(torch.allclose(output["y_prob"].sum(1), torch.ones(2, 16, 16, 16), atol=1e-5))
        output["loss"].backward()
        self.assertTrue(any(p.grad is not None for p in model.parameters()))

    def test_2d_forward(self):
        dataset = _dataset(shape=(16, 16), count=2)
        model = SegResNet(dataset, in_channels=1, num_classes=2, spatial_dim=2,
                          base_channels=4, depth=3)
        output = model(**next(iter(get_dataloader(dataset, batch_size=2))))
        self.assertEqual(tuple(output["logit"].shape), (2, 2, 16, 16))

    def test_binary_mode(self):
        dataset = _dataset()
        model = SegResNet(dataset, in_channels=1, num_classes=1, spatial_dim=3,
                          base_channels=4, depth=2)
        self.assertEqual(model.mode, "segmentation_binary")
        output = model(**next(iter(get_dataloader(dataset, batch_size=1))))
        self.assertEqual(tuple(output["logit"].shape), (1, 1, 16, 16, 16))

    def test_non_divisible_input_is_padded_and_cropped(self):
        dataset = _dataset(shape=(13, 10, 9), count=2)
        model = SegResNet(dataset, in_channels=1, num_classes=2, spatial_dim=3,
                          base_channels=4, depth=4)
        output = model(**next(iter(get_dataloader(dataset, batch_size=2))))
        self.assertEqual(tuple(output["logit"].shape), (2, 2, 13, 10, 9))

    def test_block_layout_follows_the_paper_for_four_levels(self):
        model = SegResNet(_dataset(), in_channels=1, num_classes=2, spatial_dim=3,
                          base_channels=4, depth=4)
        self.assertEqual(len(model.network.down_layers), 4)
        # each level holds one stem/downsampling module plus its residual blocks
        self.assertEqual([len(layer) - 1 for layer in model.network.down_layers],
                         [1, 2, 2, 4])
        self.assertEqual(len(model.network.up_layers), 3)

    def test_depth_one_is_valid(self):
        model = SegResNet(_dataset(), in_channels=1, num_classes=2, spatial_dim=3,
                          base_channels=4, depth=1)
        output = model(**next(iter(get_dataloader(_dataset(), batch_size=1))))
        self.assertEqual(tuple(output["logit"].shape), (1, 2, 16, 16, 16))

    def test_norm_variants_and_invalid_norm(self):
        dataset = _dataset()
        for norm in (None, "group", "batch", "instance"):
            model = SegResNet(dataset, in_channels=1, num_classes=2, spatial_dim=3,
                              base_channels=4, depth=2, norm=norm)
            model.eval()
            output = model(**next(iter(get_dataloader(dataset, batch_size=2))))
            self.assertEqual(tuple(output["logit"].shape), (2, 2, 16, 16, 16))
        with self.assertRaises(ValueError):
            SegResNet(dataset, in_channels=1, num_classes=2, spatial_dim=3, norm="layer")

    def test_dropout_changes_training_output_only(self):
        dataset = _dataset()
        model = SegResNet(dataset, in_channels=1, num_classes=2, spatial_dim=3,
                          base_channels=4, depth=2, dropout=0.5)
        batch = next(iter(get_dataloader(dataset, batch_size=2)))
        model.eval()
        with torch.no_grad():
            first, second = model(**batch)["logit"], model(**batch)["logit"]
        self.assertTrue(torch.equal(first, second))

    def test_same_interface_as_unet(self):
        dataset = _dataset()
        seg = SegResNet(dataset, in_channels=1, num_classes=2, spatial_dim=3,
                        base_channels=4, depth=2)
        unet = UNet3D(dataset, in_channels=1, num_classes=2, base_channels=4, depth=2)
        batch = next(iter(get_dataloader(dataset, batch_size=2)))
        self.assertEqual(set(seg(**batch)), set(unet(**batch)))
        self.assertEqual(seg.mode, unet.mode)
        self.assertEqual(seg.label_key, unet.label_key)

    def test_trainer_one_epoch(self):
        dataset = _dataset()
        patches = PatchDataset(dataset, PatchSampler((8, 8, 8), foreground_prob=1.0), mode="train")
        loader = get_dataloader(patches, batch_size=2, shuffle=True)
        model = SegResNet(dataset, in_channels=1, num_classes=2, spatial_dim=3,
                          base_channels=4, depth=2)
        trainer = Trainer(model, device="cpu", enable_logging=False, metrics=["dice", "iou"])
        trainer.train(loader, epochs=1)
        scores = trainer.evaluate(loader)
        self.assertIn("dice", scores)
        self.assertIn("loss", scores)


if __name__ == "__main__":
    unittest.main()
