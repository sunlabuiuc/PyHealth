"""Tests for the WILLIE dataset, tasks, processors and WILLIE-MINI model.

All tests use synthetic images and a tiny stand-in backbone, so they need no
downloads. The equivalence test compares against saved outputs of the
authors' code in ``test-resources/core/willie``.

Authors: Fanghui Xiang (fxiang4), Seyeon Kim (seyeon3), Yinan Rao (yinanr2)
"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn

from pyhealth.datasets import WILLIEDataset, get_dataloader
from pyhealth.models import WILLIEConfig, WILLIEMini
from pyhealth.models.willie_mini import (
    ap50_single,
    dice_score,
    mask_to_boxes,
)
from pyhealth.processors import (
    WoundImageProcessor,
    WoundMaskProcessor,
    wound_processors,
)

try:
    import cv2
except ImportError:  # OpenCV is optional; the processors fall back to Pillow
    cv2 = None
from pyhealth.tasks import WILLIEClassification, WILLIESegmentation

IMG = 56  # 4 x 4 patch grid
CLASSES = ["diabetic", "pressure", "surgical", "venous", "no_wound"]


class _Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Linear(dim, dim)

    def forward(self, x):
        return x + self.fc(x)


class TinyViT(nn.Module):
    """Stand-in for DINOv2: 12 blocks, a CLS token and 14-pixel patches."""

    def __init__(self, dim=32, depth=12):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, dim, 14, 14)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList([_Block(dim) for _ in range(depth)])

    def forward(self, x):
        tok = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(len(tok), -1, -1), tok], 1)
        for block in self.blocks:
            x = block(x)
        return x[:, 0]


class _PickledConfig:
    """Stand-in for the training config object stored in released checkpoints."""


class _FakeCV2:
    """Minimal stand-in for the parts of ``cv2`` the processors use."""

    COLOR_BGR2RGB = 4
    IMREAD_GRAYSCALE = 0
    INTER_LINEAR = 1

    def __init__(self):
        self.calls = []

    def imread(self, path, flag=None):
        self.calls.append("imread")
        try:
            with Image.open(path) as img:
                if flag == self.IMREAD_GRAYSCALE:
                    return np.asarray(img.convert("L"))
                return np.asarray(img.convert("RGB"))[..., ::-1]  # BGR
        except OSError:
            return None  # cv2.imread returns None on undecodable files

    def cvtColor(self, img, code):
        self.calls.append("cvtColor")
        return np.ascontiguousarray(img[..., ::-1])

    def resize(self, img, size, interpolation=None):
        self.calls.append("resize")
        return np.asarray(Image.fromarray(img).resize(size, Image.BILINEAR))


def tiny_config():
    return WILLIEConfig(
        backbone_dim=32,
        img_size=IMG,
        fpn_dim=32,
        cls_embed_dim=16,
        wa_csa_heads=8,
    )


def make_tree(root: Path, n_cls=4, n_seg=1):
    """Writes a miniature copy of the WILLIE repo layout with fake images.

    Every record is its own patient: 4 classification images (2 train, 1 val,
    1 test) and 1 labelled segmentation image, so the dataset holds 5
    patients. The unlabelled FUSeg test image is written but dropped.
    """
    rng = np.random.RandomState(0)
    man = root / "Manifests_and_Splits" / "manifests"
    idx = root / "data" / "processed" / "index"
    man.mkdir(parents=True)
    idx.mkdir(parents=True)

    def img(rel):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rng.randint(0, 255, (40, 30, 3), dtype=np.uint8)).save(p)

    rows = []
    for i in range(n_cls):
        rel = f"data/AZH/train/c{i % 5}/{i}.png"
        img(rel)
        rows.append(
            {
                "image_path": rel,
                "original_class": CLASSES[i % 5],
                "unified_label": i % 5,
                "unified_class": CLASSES[i % 5],
                "source": "AZH-azh_train",
                "azh_split": "train",
            }
        )
    df = pd.DataFrame(rows)
    df.iloc[:2].to_csv(man / "cls_train.csv", index=False)
    df.iloc[2:3].to_csv(man / "cls_val.csv", index=False)
    test = df.iloc[3:].copy()
    test["source"] = "AZH-azh_test"
    test.to_csv(man / "cls_test.csv", index=False)

    seg = []
    for i in range(n_seg):
        split = "train"
        ip, mp = (
            f"data/FUSeg/{split}/images/{i}.png",
            f"data/FUSeg/{split}/labels/{i}.png",
        )
        img(ip)
        m = np.zeros((40, 30), np.uint8)
        m[8:20, 6:18] = 255
        (root / mp).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(m).save(root / mp)
        seg.append(
            {
                "sample_id": f"s{i}",
                "dataset": "FUSeg",
                "split": split,
                "task": "seg",
                "image_path": ip,
                "mask_path": mp,
                "is_labeled": 1,
            }
        )
    ti = "data/FUSeg/test/images/99.png"
    img(ti)
    seg.append(
        {
            "sample_id": "s99",
            "dataset": "FUSeg",
            "split": "test",
            "task": "seg",
            "image_path": ti,
            "mask_path": np.nan,
            "is_labeled": 0,
        }
    )
    cls_idx = [
        {
            "sample_id": "c",
            "dataset": "AZH",
            "split": "train",
            "task": "cls",
            "image_path": rows[0]["image_path"],
            "mask_path": np.nan,
            "is_labeled": 1,
        }
    ]
    pd.DataFrame(seg + cls_idx).to_csv(idx / "data_index.csv", index=False)


def make_folds(path: Path, n_trainval=3, n_seg=1, n_folds=2):
    folds = {}
    for f in range(n_folds):
        folds[f] = {
            "cls_tr": [i for i in range(n_trainval) if i % n_folds != f],
            "cls_va": [i for i in range(n_trainval) if i % n_folds == f],
            "seg_tr": [i for i in range(n_seg) if i % n_folds != f],
            "seg_va": [i for i in range(n_seg) if i % n_folds == f],
        }
    torch.save({"n_folds": n_folds, "folds": folds}, path)


class TestWILLIE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name) / "Willie"
        cls.root.mkdir()
        make_tree(cls.root)
        cls.folds = Path(cls.tmp.name) / "folds.pt"
        make_folds(cls.folds)
        cls.dataset = WILLIEDataset(
            root=str(cls.root),
            folds_path=str(cls.folds),
            cache_dir=str(Path(cls.tmp.name) / "cache"),
        )
        cls.cls_task = WILLIEClassification(split="train", image_size=IMG)
        cls.cls_samples = cls.dataset.set_task(cls.cls_task)
        cls.seg_samples = cls.dataset.set_task(
            WILLIESegmentation(split="train", image_size=IMG, mask_size=IMG)
        )

    @classmethod
    def tearDownClass(cls):
        cls.cls_samples.close()
        cls.seg_samples.close()
        cls.tmp.cleanup()

    # ── metadata ──
    def test_metadata(self):
        df = pd.read_csv(self.root / "willie-metadata-pyhealth.csv")
        self.assertEqual(len(df), 5)  # 5 patients, one record each
        self.assertEqual((df.kind == "cls").sum(), 4)
        self.assertEqual((df.kind == "seg").sum(), 1)  # unlabeled FUSeg test is dropped
        self.assertTrue(all(os.path.isabs(p) for p in df.image))
        self.assertTrue(all(os.path.isfile(p) for p in df.image))
        trainval = df[(df.kind == "cls") & (df.split != "test")]
        self.assertEqual(sorted(trainval.cv_fold.unique()), [0, 1])
        self.assertTrue((df[df.split == "test"].cv_fold == -1).all())

    def test_mismatching_folds_raise(self):
        bad = Path(self.tmp.name) / "bad.pt"
        make_folds(bad, n_trainval=40)
        with self.assertRaises(ValueError):
            WILLIEDataset.prepare_metadata(str(self.root), str(bad))
        WILLIEDataset.prepare_metadata(str(self.root), str(self.folds))  # restore

    def test_missing_image_raises(self):
        victim = next((self.root / "data" / "AZH").rglob("0.png"))
        data = victim.read_bytes()
        victim.unlink()
        try:
            with self.assertRaises(FileNotFoundError):
                WILLIEDataset.prepare_metadata(str(self.root))
        finally:
            victim.write_bytes(data)
            WILLIEDataset.prepare_metadata(str(self.root), str(self.folds))

    # ── tasks ──
    def test_classification_samples(self):
        self.assertEqual(len(self.cls_samples), 2)
        sample = self.cls_samples[0]
        self.assertEqual(tuple(sample["image"].shape), (3, IMG, IMG))
        self.assertTrue(
            os.path.isfile(sample["image_path"])
        )  # kept for alignment with logits
        labels = sorted(int(self.cls_samples[i]["label"]) for i in range(2))
        self.assertEqual(labels, [0, 1])  # ids kept as given

    def test_label_space_is_fixed_to_five_classes(self):
        proc = self.cls_samples.output_processors["label"]
        self.assertEqual(proc.output_size(), 5)

    def test_split_and_fold_selection(self):
        test = self.dataset.set_task(WILLIEClassification(split="test", image_size=IMG))
        self.assertEqual(len(test), 1)
        test.close()
        tr = self.dataset.set_task(
            WILLIEClassification(fold=1, fold_role="train", image_size=IMG)
        )
        va = self.dataset.set_task(
            WILLIEClassification(fold=1, fold_role="val", image_size=IMG)
        )
        self.assertEqual((len(tr), len(va)), (2, 1))
        tr.close()
        va.close()

    def test_task_argument_validation(self):
        with self.assertRaises(ValueError):
            WILLIEClassification(fold=1)
        with self.assertRaises(ValueError):
            WILLIEClassification(split="train", fold=1, fold_role="val")
        with self.assertRaises(ValueError):
            WILLIEClassification(fold=1, fold_role="test")

    def test_segmentation_samples(self):
        self.assertEqual(len(self.seg_samples), 1)
        mask = self.seg_samples[0]["mask"]
        self.assertEqual(tuple(mask.shape), (1, IMG, IMG))
        self.assertEqual(set(mask.unique().tolist()), {0.0, 1.0})

    # ── processors ──
    @unittest.skipIf(cv2 is None, "OpenCV not installed")
    def test_image_processor_matches_original_recipe(self):
        path = next((self.root / "data" / "AZH").rglob("1.png"))
        out = WoundImageProcessor(image_size=IMG).process(path)
        ref = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        ref = cv2.resize(ref, (IMG, IMG), interpolation=cv2.INTER_LINEAR)
        mean = np.array([0.485, 0.456, 0.406], np.float32)
        std = np.array([0.229, 0.224, 0.225], np.float32)
        ref = ((ref.astype(np.float32) / 255 - mean) / std).transpose(2, 0, 1)
        np.testing.assert_allclose(out.numpy(), ref, atol=1e-6)

    def test_image_processor_without_opencv(self):
        path = next((self.root / "data" / "AZH").rglob("1.png"))
        with mock.patch.object(wound_processors, "_cv2", return_value=None):
            out = WoundImageProcessor(image_size=IMG).process(path)
        self.assertEqual(tuple(out.shape), (3, IMG, IMG))
        self.assertEqual(out.dtype, torch.float32)
        if cv2 is not None:  # Pillow path is within one grey level of OpenCV
            ref = WoundImageProcessor(image_size=IMG).process(path)
            max_step = 1 / 255 / min(wound_processors.IMAGENET_STD)
            self.assertLessEqual(float((out - ref).abs().max()), max_step + 1e-6)

    def test_image_processor_errors(self):
        with self.assertRaises(FileNotFoundError):
            WoundImageProcessor().process(self.root / "nope.png")
        bad = Path(self.tmp.name) / "not_an_image.png"
        bad.write_bytes(b"not an image")
        for backend in (wound_processors._cv2(), None):
            with (
                mock.patch.object(wound_processors, "_cv2", return_value=backend),
                self.assertRaises(ValueError),
            ):
                WoundImageProcessor().process(bad)

    def test_opencv_branches_with_fake_cv2(self):
        """Runs the OpenCV code paths on CI, where cv2 is not installed."""
        fake = _FakeCV2()
        img = next((self.root / "data" / "AZH").rglob("1.png"))
        mask = self.root / "data" / "FUSeg" / "train" / "labels" / "0.png"
        bad = Path(self.tmp.name) / "fake_cv2_bad.png"
        bad.write_bytes(b"not an image")
        with mock.patch.object(wound_processors, "_cv2", return_value=fake):
            out = WoundImageProcessor(image_size=IMG).process(img)
            gray = WoundMaskProcessor(mask_size=IMG).process(mask)
            with self.assertRaises(ValueError):
                WoundImageProcessor().process(bad)
            with self.assertRaises(ValueError):
                WoundMaskProcessor().process(bad)
        self.assertEqual(tuple(out.shape), (3, IMG, IMG))
        self.assertEqual(set(gray.unique().tolist()), {0.0, 1.0})
        self.assertEqual(
            fake.calls, ["imread", "cvtColor", "resize", "imread", "imread", "imread"]
        )

    def test_processor_metadata_and_pillow_mask_errors(self):
        img = next((self.root / "data" / "AZH").rglob("1.png"))
        mask = self.root / "data" / "FUSeg" / "train" / "labels" / "0.png"
        for proc, path in (
            (WoundImageProcessor(image_size=IMG), img),
            (WoundMaskProcessor(mask_size=IMG), mask),
        ):
            self.assertFalse(proc.is_token())
            self.assertEqual(proc.schema(), ("value",))
            self.assertEqual(proc.dim(), (3,))
            self.assertEqual(proc.spatial_dim(), (2,))
            self.assertEqual(proc.spatial(), (False, True, True))
            self.assertEqual(len(proc.spatial()), proc.process(path).dim())
        bad = Path(self.tmp.name) / "pillow_bad_mask.png"
        bad.write_bytes(b"not an image")
        with (
            mock.patch.object(wound_processors, "_cv2", return_value=None),
            self.assertRaises(ValueError),
        ):
            WoundMaskProcessor().process(bad)

    def test_cv2_lookup_returns_module_when_installed(self):
        fake = object()
        with mock.patch.dict("sys.modules", {"cv2": fake}):
            self.assertIs(wound_processors._cv2(), fake)
        with mock.patch.dict("sys.modules", {"cv2": None}):
            self.assertIsNone(wound_processors._cv2())

    def test_mask_processor_is_binary_and_nearest(self):
        path = next((self.root / "data" / "FUSeg" / "train" / "labels").glob("0.png"))
        with mock.patch.object(wound_processors, "_cv2", return_value=None):
            out = WoundMaskProcessor(mask_size=100).process(path)
        self.assertEqual(tuple(out.shape), (1, 100, 100))
        self.assertEqual(set(out.unique().tolist()), {0.0, 1.0})
        if cv2 is not None:
            raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            ref = cv2.resize(
                (raw > 127).astype(np.uint8),
                (100, 100),
                interpolation=cv2.INTER_NEAREST,
            )
            np.testing.assert_array_equal(out[0].numpy(), ref.astype(np.float32))
        with self.assertRaises(FileNotFoundError):
            WoundMaskProcessor().process(self.root / "nope.png")

    # ── model ──
    def _model(self, samples, **kw):
        return WILLIEMini(
            samples, backbone=TinyViT(), config=tiny_config(), seg_size=IMG, **kw
        )

    def test_classification_forward_backward(self):
        model = self._model(self.cls_samples)
        batch = next(iter(get_dataloader(self.cls_samples, batch_size=2)))
        out = model(**batch)
        self.assertEqual(tuple(out["logit"].shape), (2, 5))
        self.assertTrue(torch.allclose(out["y_prob"].sum(1), torch.ones(2), atol=1e-5))
        out["loss"].backward()
        # embed_head only feeds the segmentation decoder, so it has no gradient here
        no_grad = [n for n, p in model.cls_decoder.named_parameters() if p.grad is None]
        self.assertTrue(all(n.startswith("embed_head") for n in no_grad), no_grad)
        self.assertTrue(
            all(p.grad is None for p in model.encoder.parameters())
        )  # frozen

    def test_segmentation_forward_backward_and_boxes(self):
        model = self._model(self.seg_samples)
        batch = next(iter(get_dataloader(self.seg_samples, batch_size=1)))
        out = model(**batch)
        self.assertEqual(tuple(out["seg_logit"].shape), (1, 1, IMG, IMG))
        self.assertIn("loss", out)
        out["loss"].backward()
        self.assertTrue(
            all(p.grad is not None for p in model.cls_decoder.embed_head.parameters())
        )
        boxes = model.predict_boxes(out["seg_logit"].detach())
        self.assertEqual(len(boxes), 1)

    def test_unfreeze(self):
        model = self._model(self.cls_samples)
        model.unfreeze_backbone()
        self.assertTrue(all(p.requires_grad for p in model.encoder.parameters()))
        model.freeze_backbone()
        self.assertFalse(any(p.requires_grad for p in model.encoder.parameters()))

    def test_load_checkpoint_rejects_mismatch(self):
        model = self._model(self.cls_samples)
        path = Path(self.tmp.name) / "bad_ckpt.pt"
        torch.save({"model_state_dict": {"foo": torch.zeros(1)}}, path)
        with self.assertRaises(RuntimeError):
            model.load_original_checkpoint(str(path))

    def test_load_checkpoint_needs_trust_for_pickled_objects(self):
        a, b = self._model(self.cls_samples), self._model(self.cls_samples)
        path = Path(self.tmp.name) / "pickled_ckpt.pt"
        ckpt = {"model_state_dict": a.state_dict(), "config": _PickledConfig()}
        torch.save(ckpt, path)
        with self.assertRaises(RuntimeError):
            b.load_original_checkpoint(str(path))
        self.assertIsInstance(
            b.load_original_checkpoint(str(path), trusted=True)["config"],
            _PickledConfig,
        )

    def test_load_checkpoint_accepts_numpy_metrics(self):
        a, b = self._model(self.cls_samples), self._model(self.cls_samples)
        path = Path(self.tmp.name) / "numpy_ckpt.pt"
        metrics = {"cls_acc": 84.7, "seg_dice": np.float64(79.2)}
        torch.save({"model_state_dict": a.state_dict(), "metrics": metrics}, path)
        ckpt = b.load_original_checkpoint(str(path))
        self.assertAlmostEqual(float(ckpt["metrics"]["seg_dice"]), 79.2)

    def test_load_checkpoint_roundtrip(self):
        a, b = self._model(self.cls_samples), self._model(self.cls_samples)
        path = Path(self.tmp.name) / "ok_ckpt.pt"
        torch.save({"model_state_dict": a.state_dict(), "epoch": 3}, path)
        self.assertEqual(b.load_original_checkpoint(str(path))["epoch"], 3)
        for (_, x), (_, y) in zip(a.state_dict().items(), b.state_dict().items()):
            self.assertTrue(torch.equal(x, y))


class TestNumpyCompat(unittest.TestCase):
    def test_safe_globals_without_numpy_2_internals(self):
        from types import SimpleNamespace

        from pyhealth.models import willie_mini

        scalar = object()
        old_np = SimpleNamespace(
            core=SimpleNamespace(multiarray=SimpleNamespace(scalar=scalar)),
            dtype=np.dtype,
        )  # numpy 1.x before 1.25: no np._core, no np.dtypes
        with mock.patch.object(willie_mini, "np", old_np):
            self.assertEqual(willie_mini._numpy_safe_globals(), [scalar, np.dtype])
        self.assertIn(np.dtype, willie_mini._numpy_safe_globals())


class TestMetrics(unittest.TestCase):
    def test_dice(self):
        logit = torch.full((2, 1, 8, 8), -10.0)
        logit[0, 0, :4] = 10.0
        mask = torch.zeros(2, 1, 8, 8)
        mask[0, 0, :4] = 1.0
        self.assertEqual(dice_score(logit, mask), [1.0, 1.0])  # perfect and empty-empty
        mask[0, 0, :2] = 0.0
        self.assertAlmostEqual(dice_score(logit, mask)[0], 2 * 16 / (32 + 16), places=5)

    def test_ap50_cases(self):
        box = [0.1, 0.1, 0.5, 0.5]
        self.assertEqual(ap50_single([], []), 1.0)
        self.assertEqual(ap50_single([box], []), 0.0)
        self.assertEqual(ap50_single([], [box]), 0.0)
        self.assertAlmostEqual(ap50_single([box], [box]), 1.0, places=5)
        self.assertEqual(ap50_single([[0.6, 0.6, 0.9, 0.9]], [box]), 0.0)

    def test_mask_to_boxes_components_and_min_area(self):
        mask = np.zeros((20, 20))
        mask[0:4, 0:4] = 1  # 16 px
        mask[4:6, 4:6] = 1  # touches the first square diagonally: same component
        mask[10:18, 12:20] = 1  # 64 px
        mask[19, 0] = 1  # 1 px, dropped
        boxes = sorted(mask_to_boxes(mask, min_area=5))
        self.assertEqual(boxes, [[0.0, 0.0, 0.3, 0.3], [0.6, 0.5, 1.0, 0.9]])
        self.assertEqual(mask_to_boxes(np.zeros((5, 5))), [])

    @unittest.skipIf(cv2 is None, "OpenCV not installed")
    def test_boxes_match_opencv_components(self):
        rng = np.random.RandomState(1)
        for _ in range(20):
            mask = (rng.rand(64, 64) > 0.93).astype(np.float32)
            mask = cv2.dilate(mask, np.ones((3, 3)))
            _n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
            ref = sorted(
                [x / 64, y / 64, (x + w) / 64, (y + h) / 64]
                for x, y, w, h, a in stats[1:]
                if a >= 50
            )
            self.assertEqual(sorted(mask_to_boxes(mask, 50)), ref)


REFERENCE = (
    Path(__file__).resolve().parents[2]
    / "test-resources"
    / "core"
    / "willie"
    / "willie_mini_reference.pt"
)


class TestEquivalenceWithOriginal(unittest.TestCase):
    """The PyHealth model must be the original network, weight for weight.

    ``willie_mini_reference.pt`` holds the weights, a random input batch and
    the outputs of the authors' ``WILLIEModel`` (``06_WILLIE_MINI.ipynb`` in
    https://github.com/Qian-Group-HRI/Willie, commit ``221f2e7``) built with
    ``tiny_config()`` and the ``TinyViT`` backbone. It was generated once
    outside this repo, so no external code runs here.

    To regenerate it: in a checkout of the authors' repo, take the code of
    ``06_WILLIE_MINI.ipynb`` between ``# 2. MODEL CONFIGURATIONS`` and
    ``# 12. CHECKPOINT MANAGER`` (it needs ``einops``), build
    ``ModelConfig`` with the ``backbone_dim``, ``img_size``, ``fpn_dim``,
    ``cls_embed_dim`` and ``wa_csa_heads`` of ``tiny_config()``, patch
    ``torch.hub.load`` to return ``TinyViT()``, call ``torch.manual_seed(0)``
    and build ``WILLIEModel`` in eval mode. Run it with
    ``target_seg_size=IMG`` on ``torch.randn(3, 3, IMG, IMG)`` drawn from a
    generator seeded with 1, and ``torch.save`` a dict with ``state_dict``,
    ``input``, ``cls_logits``, ``seg_mask`` and ``det_objectness``.
    """

    def test_same_outputs_as_original_code(self):
        ref = torch.load(REFERENCE, map_location="cpu", weights_only=True)
        mine = WILLIEMini(
            None, backbone=TinyViT(), config=tiny_config(), seg_size=IMG
        ).eval()

        result = mine.load_state_dict(ref["state_dict"], strict=False)
        self.assertEqual([k for k in result.missing_keys if k != "_dummy_param"], [])
        self.assertEqual(list(result.unexpected_keys), [])

        with torch.no_grad():
            out = mine(image=ref["input"], return_seg=True)
        torch.testing.assert_close(
            out["logit"], ref["cls_logits"], atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(
            out["seg_logit"], ref["seg_mask"], atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(
            out["det_objectness"], ref["det_objectness"], atol=1e-5, rtol=1e-5
        )


if __name__ == "__main__":
    unittest.main()
