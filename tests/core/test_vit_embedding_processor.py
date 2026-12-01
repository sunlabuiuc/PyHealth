"""Tests for the ViT embedding processor (tiny random ViT, no downloads)."""

import pickle
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torchvision
from PIL import Image, ImageFile
from torchvision.models.vision_transformer import VisionTransformer

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.processors import ViTEmbeddingProcessor, get_processor
from pyhealth.processors import vit_embedding_processor as module

def tiny_vit(weights=None):
    """Stands in for ``vit_b_16``: same input and output shapes, one small layer."""
    assert weights is None, "tests must not download weights"
    return VisionTransformer(
        image_size=224,
        patch_size=16,
        num_layers=1,
        num_heads=1,
        hidden_dim=768,
        mlp_dim=4,
    )


class TestViTEmbeddingProcessor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for patcher in (
            mock.patch.object(torchvision.models, "vit_b_16", tiny_vit),
            mock.patch.dict(module._ENCODERS, clear=True),
        ):
            patcher.start()
            cls.addClassCleanup(patcher.stop)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        torch.manual_seed(0)
        cls.checkpoint = cls.root / "vit.pth"
        torch.save(tiny_vit().state_dict(), cls.checkpoint)
        rng = np.random.default_rng(0)
        cls.gray = rng.integers(0, 256, (80, 100), dtype=np.uint8)
        cls.color = rng.integers(0, 256, (80, 100, 3), dtype=np.uint8)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def image(self, name, array, mode=None):
        image = Image.fromarray(array)
        if mode:
            image = image.convert(mode)
        path = self.root / name
        image.save(path)
        return path

    def processor(self, **kwargs):
        return ViTEmbeddingProcessor(
            checkpoint_path=self.checkpoint, device="cpu", **kwargs
        )

    def test_registered(self):
        self.assertIs(get_processor("vit_embedding"), ViTEmbeddingProcessor)

    def test_image_output(self):
        processor = self.processor()
        path = self.image("a.png", self.gray)
        output = processor.process(path)
        self.assertEqual(output.shape, (768,))
        self.assertEqual(output.dtype, torch.float32)
        self.assertFalse(output.requires_grad)
        torch.testing.assert_close(output, processor.process(str(path)))

    def test_equivalent_modes(self):
        processor = self.processor()
        expected = processor.process(self.image("g.png", self.gray))
        for mode in ("RGB", "RGBA", "LA"):
            path = self.image(f"{mode}.png", self.gray, mode)
            torch.testing.assert_close(processor.process(path), expected)

    def test_color(self):
        path = self.image("c.png", self.color)
        with self.assertRaisesRegex(ValueError, "color image"):
            self.processor().process(path)
        self.assertEqual(self.processor(grayscale=False).process(path).shape, (768,))
        self.processor(color_tolerance=None).validate_input(path)
        with self.assertRaisesRegex(ValueError, "single-channel"):
            self.processor(grayscale=False).process(self.image("g2.png", self.gray))

    def test_bad_values(self):
        processor = self.processor()
        for value in (None, 3, b"a.png", ["a.png"]):
            with self.assertRaises(TypeError):
                processor.process(value)
        for value in ("", "  ", "a.bmp"):
            with self.assertRaises(ValueError):
                processor.process(value)
        with self.assertRaises(FileNotFoundError):
            processor.process(self.root / "missing.png")

    def test_bad_files(self):
        processor = self.processor()
        good = self.image("full.jpg", self.gray).read_bytes()
        (self.root / "empty.png").write_bytes(b"")
        (self.root / "junk.png").write_bytes(b"not an image")
        (self.root / "truncated.jpg").write_bytes(good[: len(good) // 2])
        (self.root / "folder.png").mkdir(exist_ok=True)
        Image.fromarray(self.gray).save(self.root / "bmp.png", format="BMP")
        paths = [
            self.root / name
            for name in ("empty.png", "junk.png", "truncated.jpg", "folder.png", "bmp.png")
        ] + [
            self.image("palette.png", self.gray, "P"),
            self.image("cmyk.jpg", self.gray, "CMYK"),
            self.image("deep.png", self.gray.astype(np.uint16) * 200),
            self.image("tiny.png", self.gray[:8, :8]),
            self.image("blank.png", np.zeros((64, 64), np.uint8)),
        ]
        for path in paths:
            with self.subTest(path=path.name), self.assertRaises(ValueError):
                processor.process(path)

    def test_16_bit_color_png(self):
        def chunk(kind, data):
            body = kind + data
            return (
                struct.pack(">I", len(data))
                + body
                + struct.pack(">I", zlib.crc32(body))
            )

        rows = b"".join(
            b"\x00" + bytes((row + i) % 256 for i in range(32 * 6))
            for row in range(32)
        )
        path = self.root / "deep_rgb.png"
        path.write_bytes(
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", 32, 32, 16, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows))
            + chunk(b"IEND", b"")
        )
        with self.assertRaisesRegex(ValueError, "16-bit"):
            self.processor(grayscale=False).process(path)

    def test_truncated_loading_enabled(self):
        path = self.image("a4.png", self.gray)
        enabled = mock.patch.object(ImageFile, "LOAD_TRUNCATED_IMAGES", True)
        with enabled, self.assertRaisesRegex(RuntimeError, "LOAD_TRUNCATED"):
            self.processor().validate_input(path)

    def test_bad_arguments(self):
        with self.assertRaises(TypeError):
            ViTEmbeddingProcessor(grayscale="yes")
        for kwargs in (
            {"color_tolerance": -1},
            {"device": "gpu0"},
        ):
            with self.assertRaises(ValueError):
                ViTEmbeddingProcessor(**kwargs)
        with self.assertRaises(FileNotFoundError):
            ViTEmbeddingProcessor(checkpoint_path=self.root / "none.pth")

    def test_changed_checkpoint(self):
        path = self.root / "changing.pth"
        path.write_bytes(b"one")
        processor = ViTEmbeddingProcessor(checkpoint_path=path, device="cpu")
        path.write_bytes(b"two")
        with self.assertRaisesRegex(RuntimeError, "changed"):
            processor.process(self.image("a2.png", self.gray))

    def test_pickle_is_small_after_use(self):
        processor = self.processor()
        path = self.image("a3.png", self.gray)
        expected = processor.process(path)
        data = pickle.dumps(processor)
        self.assertLess(len(data), 2000)
        torch.testing.assert_close(pickle.loads(data).process(path), expected)

    def test_image_pipeline(self):
        paths = [self.image(f"s{i}.png", np.roll(self.gray, i, 0)) for i in range(2)]
        samples = [
            {"patient_id": f"p{i}", "image": str(path), "label": i}
            for i, path in enumerate(paths)
        ]
        config = {"checkpoint_path": str(self.checkpoint), "device": "cpu"}
        dataset = create_sample_dataset(
            samples,
            input_schema={"image": ("vit_embedding", config)},
            output_schema={"label": "binary"},
        )
        batch = next(iter(get_dataloader(dataset, batch_size=2)))["image"]
        self.assertEqual(batch.shape, (2, 768))


if __name__ == "__main__":
    unittest.main()
