"""WILLIE-MINI on the WILLIE wound benchmark: full pipeline and ablations.

What it shows
    The full PyHealth pipeline for WILLIE (https://arxiv.org/abs/2610.05341):
    ``WILLIEDataset`` -> ``WILLIEClassification`` / ``WILLIESegmentation``
    -> ``WILLIEMini`` -> training with ``Trainer`` -> evaluation, followed by
    three studies:

    1. Model ablation (classification): number of mixture-of-experts experts
       (1, 2, 4) and label smoothing (0.0 vs 0.1). The released MINI weights
       use 2 experts and label smoothing 0.1.
    2. Post-processing ablation (localization): the minimum connected
       component kept when boxes are derived from the predicted mask. The
       original code drops components under 50 pixels; our proposal used 20.
    3. Robustness extension (not in the paper): accuracy of the trained
       classifier on test images after acquisition-style corruptions (low
       contrast, blur, sensor noise, JPEG compression).

Data
    By default the script writes a small synthetic copy of the WILLIE layout
    (skin-coloured photos whose wound texture depends on the class, and
    FUSeg-style images with a wound blob and its mask) to a temporary
    directory and uses a tiny randomly initialised stand-in for DINOv2, so it
    runs on a CPU in under a minute without downloads or credentials.

    For the real benchmark, download ``data.tar.gz`` and the manifests from
    https://huggingface.co/datasets/QianGroup/willie-benchmark, unpack them in
    a checkout of https://github.com/Qian-Group-HRI/Willie (FUSeg needs its
    challenge data-use agreement), and pass that directory with ``--root``.
    The model then uses the pretrained DINOv2 ViT-S/14 (downloaded through
    ``torch.hub``) at 518x518, so a GPU is recommended.

How to run
    python examples/willie_wound_classification_willie_mini.py
    python examples/willie_wound_classification_willie_mini.py \\
        --root /path/to/Willie --epochs 20 --device cuda

Results on the synthetic data (default settings: 6 epochs, seed 0)
    The synthetic data only checks that every step runs; the numbers say
    nothing about wound photos, and with 40 test images one image is 2.5
    points of accuracy.

    Classification (test, n=40)             accuracy  macro-F1
      2 experts, smoothing 0.1 (released)     0.800     0.733
      1 expert,  smoothing 0.1                0.800     0.721
      4 experts, smoothing 0.1                0.775     0.722
      2 experts, smoothing 0.0                0.800     0.733

    Localization (val, n=16, Dice 0.343)    mask-derived AP@0.5
      min component 20 px                     0.021
      min component 50 px                     0.031
    On the real benchmark (released fold-0 checkpoint, n=202) both
    thresholds give the same localization score, 81.29.

    Robustness, released configuration (test accuracy; same model and run
    as the first row above, so "clean" equals its accuracy)
      clean 0.800, contrast x0.3 0.800, blur 2 px 0.775, noise 32 0.800,
      JPEG q20 0.800, JPEG q5 0.600. Only the strongest JPEG compression
      hurts the synthetic model.

    The training loaders are seeded with ``--seed``, so repeated runs on the
    same machine print the same numbers.

    Results on the real benchmark with the released fold-0 checkpoint are in
    the pull request description (test accuracy 87.61%, identical to the
    original code).

Authors: Fanghui Xiang (fxiang4), Seyeon Kim (seyeon3), Yinan Rao (yinanr2)
"""

import argparse
import io
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from torch import nn

from pyhealth.datasets import WILLIEDataset, get_dataloader
from pyhealth.models import WILLIEConfig, WILLIEMini
from pyhealth.models.willie_mini import dice_score, localization_ap50
from pyhealth.processors.wound_processors import IMAGENET_MEAN, IMAGENET_STD
from pyhealth.tasks import WILLIEClassification, WILLIESegmentation
from pyhealth.trainer import Trainer

CLASSES = ["diabetic", "pressure", "surgical", "venous", "no_wound"]
SKIN = np.array([205, 160, 140], np.float32)
WOUND = np.array([-70, -100, -90], np.float32)  # added to SKIN inside a wound


def _class_pattern(label: int, size: int, rng: np.random.RandomState) -> np.ndarray:
    """Spatial texture that identifies a synthetic class (1 = wound tissue)."""
    yy, xx = np.mgrid[:size, :size]
    phase = rng.randint(0, 8)
    patterns = [
        (yy + phase) // 6 % 2,  # horizontal stripes
        (xx + phase) // 6 % 2,  # vertical stripes
        ((yy + phase) // 8 + (xx + phase) // 8) % 2,  # checkerboard
        (xx + yy + phase) // 6 % 2,  # diagonal stripes
        np.zeros((size, size), int),  # no wound
    ]
    return patterns[label].astype(np.float32)


# ---------------------------------------------------------------------------
# Synthetic data and a tiny backbone (only used without --root)
# ---------------------------------------------------------------------------


def make_synthetic_willie(root: Path, n_cls: int = 200, n_seg: int = 48) -> None:
    """Writes a miniature WILLIE repository layout with synthetic images.

    Args:
        root: Directory to create the layout in.
        n_cls: Number of classification images (split 60/20/20).
        n_seg: Number of segmentation images (split 2/3 train, 1/3 val).
    """
    rng = np.random.RandomState(0)
    manifests = root / "Manifests_and_Splits" / "manifests"
    index_dir = root / "data" / "processed" / "index"
    manifests.mkdir(parents=True)
    index_dir.mkdir(parents=True)

    def save(rel: str, array: np.ndarray) -> None:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(array).save(path)

    rows = []
    for i in range(n_cls):
        label = i % len(CLASSES)
        pattern = _class_pattern(label, 64, rng)[..., None]
        img = SKIN + pattern * WOUND + rng.normal(0, 20, (64, 64, 3))
        rel = f"data/AZH/{CLASSES[label]}/{i}.png"
        save(rel, img.clip(0, 255).astype(np.uint8))
        rows.append(
            {
                "image_path": rel,
                "original_class": CLASSES[label],
                "unified_label": label,
                "unified_class": CLASSES[label],
                "source": "AZH",
            }
        )
    cls = pd.DataFrame(rows)
    n_train, n_val = int(0.6 * n_cls), int(0.2 * n_cls)
    cls.iloc[:n_train].to_csv(manifests / "cls_train.csv", index=False)
    cls.iloc[n_train : n_train + n_val].to_csv(manifests / "cls_val.csv", index=False)
    cls.iloc[n_train + n_val :].to_csv(manifests / "cls_test.csv", index=False)

    seg = []
    for i in range(n_seg):
        split = "train" if i < 2 * n_seg // 3 else "val"
        img = np.full((64, 64, 3), (205, 160, 140), np.float32)
        img += rng.normal(0, 12, img.shape)
        mask = np.zeros((64, 64), np.uint8)
        y, x = rng.randint(8, 40, size=2)
        h, w = rng.randint(10, 22, size=2)
        mask[y : y + h, x : x + w] = 255
        img[mask > 0] = (150, 40, 40) + rng.normal(0, 12, (int((mask > 0).sum()), 3))
        image_rel = f"data/FUSeg/{split}/images/{i}.png"
        mask_rel = f"data/FUSeg/{split}/labels/{i}.png"
        save(image_rel, img.clip(0, 255).astype(np.uint8))
        save(mask_rel, mask)
        seg.append(
            {
                "sample_id": f"fuseg_{i}",
                "dataset": "FUSeg",
                "split": split,
                "task": "seg",
                "image_path": image_rel,
                "mask_path": mask_rel,
                "is_labeled": 1,
            }
        )
    pd.DataFrame(seg).to_csv(index_dir / "data_index.csv", index=False)


class TinyViT(nn.Module):
    """Small ViT-shaped stand-in for DINOv2 (CLS token, 14-px patches)."""

    def __init__(self, dim: int = 32, depth: int = 12) -> None:
        super().__init__()
        self.patch_embed = nn.Conv2d(3, dim, 14, 14)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
                for _ in range(depth)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(len(tokens), -1, -1), tokens], 1)
        for block in self.blocks:
            x = x + block(x)
        return x[:, 0]


# ---------------------------------------------------------------------------
# Corruptions for the robustness study (applied to normalised image batches)
# ---------------------------------------------------------------------------

_MEAN = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
_STD = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)


def _to_uint8(images: torch.Tensor) -> np.ndarray:
    pixels = (images * _STD + _MEAN).clamp(0, 1) * 255
    return pixels.round().byte().permute(0, 2, 3, 1).numpy()


def _from_uint8(arrays: np.ndarray) -> torch.Tensor:
    pixels = torch.from_numpy(np.ascontiguousarray(arrays)).permute(0, 3, 1, 2)
    return (pixels.float() / 255 - _MEAN) / _STD


def corrupt(images: torch.Tensor, kind: str, level: float) -> torch.Tensor:
    """Applies one acquisition-style corruption to a normalised batch.

    Args:
        images: ``(B, 3, H, W)`` normalised images.
        kind: ``"contrast"``, ``"blur"``, ``"noise"`` or ``"jpeg"``.
        level: Contrast factor, blur sigma (px), noise sigma (grey levels) or
            JPEG quality.

    Returns:
        The corrupted batch, normalised again.
    """
    arrays = _to_uint8(images)
    out = []
    for arr in arrays:
        img = Image.fromarray(arr)
        if kind == "contrast":
            mean = arr.mean(axis=(0, 1), keepdims=True)
            arr = (mean + level * (arr - mean)).clip(0, 255).astype(np.uint8)
        elif kind == "blur":
            arr = np.asarray(img.filter(ImageFilter.GaussianBlur(level)))
        elif kind == "noise":
            noisy = arr + np.random.normal(0, level, arr.shape)
            arr = noisy.clip(0, 255).astype(np.uint8)
        elif kind == "jpeg":
            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=int(level))
            arr = np.asarray(Image.open(buffer).convert("RGB"))
        else:
            raise ValueError(f"Unknown corruption: {kind}")
        out.append(arr)
    return _from_uint8(np.stack(out))


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------


def build_model(samples, args, num_experts: int = 2, smoothing: float = 0.1):
    """Builds WILLIE-MINI for the real data or the synthetic stand-in."""
    if args.root:
        config = WILLIEConfig(num_experts=num_experts, top_k_experts=num_experts)
        return WILLIEMini(samples, config=config, label_smoothing=smoothing)
    config = WILLIEConfig(
        backbone_dim=32,
        img_size=args.image_size,
        fpn_dim=32,
        cls_embed_dim=16,
        num_experts=num_experts,
        top_k_experts=num_experts,
    )
    model = WILLIEMini(
        samples,
        backbone=TinyViT(),
        config=config,
        seg_size=args.image_size,
        label_smoothing=smoothing,
    )
    # The stand-in backbone is random, so it is trained instead of frozen
    model.unfreeze_backbone()
    return model


def run_classification_ablation(dataset, args):
    """Trains one classifier per configuration and evaluates it on test."""
    size = {"image_size": args.image_size}
    train = dataset.set_task(WILLIEClassification(split="train", **size))
    val = dataset.set_task(WILLIEClassification(split="val", **size))
    test = dataset.set_task(WILLIEClassification(split="test", **size))
    loaders = [
        get_dataloader(train, batch_size=args.batch_size, shuffle=True, seed=args.seed),
        get_dataloader(val, batch_size=args.batch_size),
        get_dataloader(test, batch_size=args.batch_size),
    ]
    configs = [
        ("2 experts, smoothing 0.1 (released)", 2, 0.1),
        ("1 expert,  smoothing 0.1", 1, 0.1),
        ("4 experts, smoothing 0.1", 4, 0.1),
        ("2 experts, smoothing 0.0", 2, 0.0),
    ]
    results, models = [], {}
    for name, experts, smoothing in configs:
        torch.manual_seed(args.seed)
        model = build_model(train, args, experts, smoothing)
        trainer = Trainer(
            model=model,
            metrics=["accuracy", "f1_macro"],
            device=args.device,
            enable_logging=False,
        )
        trainer.train(
            train_dataloader=loaders[0],
            val_dataloader=loaders[1],
            epochs=args.epochs,
            optimizer_params={"lr": args.lr},
            monitor="accuracy",
        )
        scores = trainer.evaluate(loaders[2])
        results.append((name, scores["accuracy"], scores["f1_macro"]))
        models[name] = model
    return results, models[configs[0][0]], loaders[2], (train, val, test)


def train_segmentation(dataset, args):
    """Trains the segmentation head and returns the model and val loader."""
    size = {"image_size": args.image_size, "mask_size": args.image_size}
    if args.root:
        size = {}
    train = dataset.set_task(WILLIESegmentation(split="train", **size))
    val = dataset.set_task(WILLIESegmentation(split="val", **size))
    torch.manual_seed(args.seed)
    model = build_model(train, args).to(args.device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )
    loader = get_dataloader(
        train, batch_size=args.batch_size, shuffle=True, seed=args.seed
    )
    for _ in range(args.epochs * 2):
        model.train()
        for batch in loader:
            optimizer.zero_grad()
            model(**batch)["loss"].backward()
            optimizer.step()
    return model, get_dataloader(val, batch_size=args.batch_size), (train, val)


@torch.no_grad()
def run_localization_ablation(model, loader, min_areas=(20, 50)):
    """Dice and mask-derived AP@0.5 for several minimum component sizes."""
    model.eval()
    dice, ap = [], {area: [] for area in min_areas}
    for batch in loader:
        out = model(**batch)
        mask = batch["mask"]
        dice += dice_score(out["seg_logit"].cpu(), mask)
        for area in min_areas:
            ap[area] += localization_ap50(out["seg_logit"].cpu(), mask, min_area=area)
    return float(np.mean(dice)), {a: float(np.mean(v)) for a, v in ap.items()}


@torch.no_grad()
def run_robustness(model, loader, corruptions):
    """Test accuracy of a trained classifier under each corruption."""
    model.eval()
    results = []
    for kind, level in corruptions:
        correct = total = 0
        np.random.seed(0)
        for batch in loader:
            batch = dict(batch)
            if kind != "clean":
                batch["image"] = corrupt(batch["image"], kind, level)
            pred = model(**batch)["logit"].argmax(-1).cpu()
            correct += int((pred == batch["label"].view(-1)).sum())
            total += len(pred)
        results.append((kind, level, correct / total))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=None, help="WILLIE repo with data/")
    parser.add_argument("--folds", default=None, help="5fold_splits_v2.pt")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.image_size = 518 if args.root else 56

    tmp = None
    if args.root is None:
        tmp = tempfile.TemporaryDirectory()
        args.root_dir = Path(tmp.name) / "Willie"
        args.root_dir.mkdir()
        make_synthetic_willie(args.root_dir)
    else:
        args.root_dir = Path(args.root)
    cache = tempfile.mkdtemp() if tmp else None
    dataset = WILLIEDataset(
        root=str(args.root_dir), folds_path=args.folds, cache_dir=cache
    )

    # 1. Model ablation on classification
    cls_results, model, test_loader, cls_sets = run_classification_ablation(
        dataset, args
    )
    print("\nClassification (test)            accuracy  macro-F1")
    for name, acc, f1 in cls_results:
        print(f"  {name:<34} {acc:.3f}     {f1:.3f}")

    # 2. Post-processing ablation on localization
    seg_model, val_loader, seg_sets = train_segmentation(dataset, args)
    dice, ap = run_localization_ablation(seg_model, val_loader)
    print(f"\nSegmentation (val) Dice: {dice:.3f}")
    for area, value in ap.items():
        print(f"  mask-derived AP@0.5, min component {area:>2} px: {value:.3f}")

    # 3. Robustness extension: corruptions at test time
    corruptions = [
        ("clean", 0),
        ("contrast", 0.3),
        ("blur", 2.0),
        ("noise", 32),
        ("jpeg", 20),
        ("jpeg", 5),
    ]
    print("\nRobustness of the released configuration (test accuracy)")
    for kind, level, acc in run_robustness(model, test_loader, corruptions):
        label = kind if kind == "clean" else f"{kind} {level}"
        print(f"  {label:<14} {acc:.3f}")

    for samples in (*cls_sets, *seg_sets):
        samples.close()
    if tmp is not None:
        tmp.cleanup()


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
