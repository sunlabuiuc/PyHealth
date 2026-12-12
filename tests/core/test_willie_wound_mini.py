"""Tests for the WILLIE-MINI network in the example script (synthetic, CPU)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch
from torch import nn

from pyhealth.models import TorchvisionModel  # noqa: F401  (import cost paid once)

EXAMPLE_PATH = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "willie_wound_classification_willie_mini.py"
)
BATCH_SIZE = 2
IMG_SIZE = 28
NUM_CLASSES = 5


def _load_example() -> ModuleType:
    """Import the example script as a module."""
    name = "willie_wound_classification_willie_mini"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, EXAMPLE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


mini = _load_example()


class _StubBlock(nn.Module):
    """Residual linear block standing in for a DINOv2 transformer block."""

    def __init__(self, dim: int) -> None:
        """Create the block."""
        super().__init__()
        self.linear = nn.Linear(dim, dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Return the tokens plus a linear update."""
        return tokens + self.linear(tokens)


class _StubBackbone(nn.Module):
    """Tiny ViT-like backbone exposing ``blocks`` and returning tokens."""

    def __init__(self, dim: int, patch_size: int, depth: int = 12) -> None:
        """Create the backbone."""
        super().__init__()
        self.patch_embed = nn.Conv2d(3, dim, patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList([_StubBlock(dim) for _ in range(depth)])

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return ``(B, 1 + N, dim)`` tokens."""
        tokens = self.patch_embed(images).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
        for block in self.blocks:
            tokens = block(tokens)
        return tokens


def _small_config() -> mini.WillieMiniConfig:
    """Return a configuration small enough for millisecond tests."""
    return mini.WillieMiniConfig(
        backbone_dim=16,
        img_size=IMG_SIZE,
        fpn_dim=32,
        wa_csa_heads=4,
        cls_embed_dim=8,
        pscse_reduction=4,
    )


def _small_model(seed: int = 0) -> mini.WillieMini:
    """Build a small WILLIE-MINI around the stub backbone."""
    torch.manual_seed(seed)
    cfg = _small_config()
    backbone = _StubBackbone(cfg.backbone_dim, cfg.patch_size)
    return mini.WillieMini(cfg, pretrained_backbone=False, backbone=backbone)


def _images() -> torch.Tensor:
    """Return a random normalised image batch."""
    generator = torch.Generator().manual_seed(1)
    return torch.randn(BATCH_SIZE, 3, IMG_SIZE, IMG_SIZE, generator=generator)


def test_config_defaults_and_validation() -> None:
    """The default grid is 16, the released grid is 37, bad sizes raise."""
    assert mini.WillieMiniConfig().grid_size == 16
    assert mini.WillieMiniConfig.released().img_size == 518
    assert mini.WillieMiniConfig.released().grid_size == 37
    with pytest.raises(ValueError):
        mini.WillieMiniConfig(img_size=225)
    with pytest.raises(ValueError):
        mini.WillieMiniConfig(fpn_levels=3)


def test_forward_shapes() -> None:
    """Logits, embedding, mask and detection maps have the expected shapes."""
    model = _small_model().eval()
    with torch.no_grad():
        out = model(_images(), target_seg_size=IMG_SIZE, with_detection=True)
    assert out["cls_logits"].shape == (BATCH_SIZE, NUM_CLASSES)
    assert out["wound_embed"].shape == (BATCH_SIZE, 8)
    assert out["seg_mask"].shape == (BATCH_SIZE, 1, IMG_SIZE, IMG_SIZE)
    assert out["det_objectness"].shape[1] == 1
    assert out["det_bbox"].shape[1] == 4
    assert out["det_cls"].shape[1] == NUM_CLASSES


def test_optional_heads_are_skipped() -> None:
    """Without the flags only the classification outputs are produced."""
    model = _small_model().eval()
    with torch.no_grad():
        out = model(_images(), with_segmentation=False)
    assert set(out) == {"cls_logits", "wound_embed"}


def test_input_is_resized_to_config_size() -> None:
    """A different input size is resized to ``cfg.img_size``."""
    model = _small_model().eval()
    larger = torch.randn(BATCH_SIZE, 3, 2 * IMG_SIZE, 2 * IMG_SIZE)
    with torch.no_grad():
        out = model(larger)
    assert out["cls_logits"].shape == (BATCH_SIZE, NUM_CLASSES)
    assert out["seg_mask"].shape[-1] == IMG_SIZE


def test_backward_reaches_every_head_and_backbone() -> None:
    """Classification, segmentation and router losses give gradients."""
    model = _small_model().train()
    out = model(_images())
    labels = torch.tensor([0, 3])
    loss = (
        nn.functional.cross_entropy(out["cls_logits"], labels)
        + out["seg_mask"].mean()
        + model.router_aux_loss
    )
    loss.backward()
    assert model.router_aux_loss.requires_grad
    for name, param in model.named_parameters():
        if name.startswith("det_decoder."):
            assert param.grad is None  # no box loss in the joint objective
        elif "encoder.backbone.cls_token" not in name:
            assert param.grad is not None, name


def test_frozen_backbone_gets_no_gradient() -> None:
    """Freezing removes the backbone from the optimisation."""
    model = _small_model()
    model.set_backbone_frozen(True)
    out = model(_images(), with_segmentation=False)
    out["cls_logits"].sum().backward()
    assert all(p.grad is None for p in model.backbone_parameters())
    assert any(p.grad is not None for p in model.head_parameters())


def test_parameter_counts_are_consistent() -> None:
    """Backbone and head counts add up to the total."""
    counts = _small_model().parameter_counts()
    assert counts["backbone"] > 0 and counts["heads"] > 0
    assert counts["total"] == counts["backbone"] + counts["heads"]


def test_predict_boxes_uses_the_mask_to_box_rule() -> None:
    """One blob gives one box, a tiny speck is dropped, no wound gives none."""
    model = _small_model()
    logits = torch.full((2, 1, 40, 40), -10.0)
    logits[0, 0, 5:17, 8:20] = 10.0
    logits[0, 0, 30:32, 30:32] = 10.0
    boxes = model.predict_boxes(logits, threshold=0.5, min_component_pixels=20)
    assert boxes[0] == [(8.0, 5.0, 20.0, 17.0)]
    assert boxes[1] == []
    kept_all = model.predict_boxes(logits, min_component_pixels=1)
    assert len(kept_all[0]) == 2


def test_released_checkpoint_roundtrip(tmp_path: Path) -> None:
    """A saved state dict loads strictly and reproduces the outputs."""
    source = _small_model(seed=0).eval()
    target = _small_model(seed=1).eval()
    path = tmp_path / "willie_mini_test.pt"
    torch.save({"model_state_dict": source.state_dict(), "epoch": 3}, path)
    checkpoint = mini.load_released_checkpoint(target, path)
    assert checkpoint["epoch"] == 3
    images = _images()
    with torch.no_grad():
        expected = source(images)["cls_logits"]
        actual = target(images)["cls_logits"]
    assert torch.allclose(expected, actual, atol=1e-6)


def test_released_checkpoint_errors(tmp_path: Path) -> None:
    """Missing files and mismatching weights are reported."""
    model = _small_model()
    with pytest.raises(FileNotFoundError):
        mini.load_released_checkpoint(model, tmp_path / "missing.pt")
    state = model.state_dict()
    state.pop(next(iter(state)))
    path = tmp_path / "broken.pt"
    torch.save({"model_state_dict": state}, path)
    with pytest.raises(RuntimeError):
        mini.load_released_checkpoint(model, path)


def test_released_checkpoint_accepts_numpy_metrics(tmp_path: Path) -> None:
    """Numpy scalars in the metrics (as in the real files) are accepted."""
    model = _small_model()
    path = tmp_path / "numpy_metrics.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "metrics": {"cls_acc": np.float64(87.6), "seg_n": np.int64(3)},
        },
        path,
    )
    checkpoint = mini.load_released_checkpoint(model, path)
    assert float(checkpoint["metrics"]["cls_acc"]) == pytest.approx(87.6)


def _train_config(out_dir: Path, cache_dir: Path, epochs: int) -> mini.TrainConfig:
    """Return a tiny CPU training configuration."""
    return mini.TrainConfig(
        image_size=IMG_SIZE,
        batch_size=2,
        epochs=epochs,
        patience=5,
        device="cpu",
        amp=False,
        out_dir=str(out_dir),
        cache_dir=str(cache_dir),
    )


def _stub_factory(cfg: mini.WillieMiniConfig) -> mini.WillieMini:
    """Build the small stub model for ``train_arm``."""
    return _small_model()


@pytest.mark.parametrize("include_medetec", [True, False])
def test_train_arm_runs_resumes_and_reports(
    tmp_path: Path, include_medetec: bool
) -> None:
    """Training writes checkpoints and results, and resumes from last.pt."""
    from tests.core.willie_wound_test_utils import build_willie_wound_root

    root = build_willie_wound_root(tmp_path / "willie", with_fuseg_train=True)
    out_dir, cache_dir = tmp_path / "runs", tmp_path / "cache"
    arm = "with_medetec" if include_medetec else "azh_only"

    first = mini.train_arm(
        root, include_medetec, _train_config(out_dir, cache_dir, 1), _stub_factory
    )
    arm_dir = out_dir / arm
    assert (arm_dir / "last.pt").is_file()
    assert (arm_dir / "best.pt").is_file()
    assert first["epochs_run"] == 1

    second = mini.train_arm(
        root, include_medetec, _train_config(out_dir, cache_dir, 2), _stub_factory
    )
    assert second["epochs_run"] == 2
    saved = json.loads((arm_dir / "results.json").read_text())
    assert saved["test"]["n"] == second["n_test"]
    assert set(saved["test"]["per_class_f1"]) == set(mini.WILLIE_WOUND_CLASSES)
    assert "pressure" in mini.format_arm_comparison([second])


def test_helper_metrics() -> None:
    """F1, Dice and the checkpoint score behave on known inputs."""
    f1 = mini.per_class_f1([0, 1, 1, 2], [0, 1, 2, 2], ["a", "b", "c"])
    assert f1["a"] == pytest.approx(1.0)
    assert f1["b"] == pytest.approx(2 / 3)
    assert f1["c"] == pytest.approx(2 / 3)
    probs = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]])
    assert mini.dice_per_image(probs, probs) == [1.0]
    assert mini.dice_per_image(probs * 0, probs * 0) == [1.0]
    assert mini.combined_score(1.0, 0.5, 0.0) == pytest.approx(0.6)


def test_masks_to_boxes_uses_eight_connectivity() -> None:
    """Diagonal neighbours form a single component, as in the released code."""
    mask = np.zeros((40, 40), dtype=np.float32)
    mask[2:7, 2:7] = 1.0
    mask[7:12, 7:12] = 1.0
    boxes = mini.masks_to_boxes(mask, 0.5, 20)
    assert boxes == [(2.0, 2.0, 12.0, 12.0)]


def test_sweep_mask_to_box_on_synthetic_masks(tmp_path: Path) -> None:
    """The sweep returns one AP@0.5 per grid cell, and soft masks never overshoot."""
    from tests.core.willie_wound_test_utils import build_willie_wound_root

    root = build_willie_wound_root(tmp_path / "willie")
    results = mini.sweep_mask_to_box(
        root,
        cache_dir=str(tmp_path / "cache"),
        image_size=28,
        thresholds=(0.3, 0.5),
        min_pixels=(0, 4),
    )
    assert len(results) == 4
    assert all(0.0 <= row["ap50"] <= 1.0 for row in results)
    assert all(row["n_masks"] == 1 for row in results)
    # a lenient threshold with no size filter recovers the single wound blob
    lenient = next(r for r in results if r["threshold"] == 0.3 and r["min_pixels"] == 0)
    assert lenient["ap50"] > 0.0
    assert "0.30" in mini.format_sweep(results)


def test_train_baseline_arm_uses_pyhealth_torchvision_model(tmp_path: Path) -> None:
    """The ResNet-18 baseline trains through ``TorchvisionModel`` and reports F1."""
    from tests.core.willie_wound_test_utils import build_willie_wound_root

    root = build_willie_wound_root(tmp_path / "willie", with_fuseg_train=True)
    cfg = _train_config(tmp_path / "runs", tmp_path / "cache", epochs=1)
    cfg.image_size = 16
    result = mini.train_baseline_arm(root, True, cfg, "resnet18", pretrained=False)
    assert result["model"] == "resnet18"
    assert result["epochs_run"] == 1
    assert result["test"]["n"] == result["n_test"]
    assert set(result["test"]["per_class_f1"]) == set(mini.WILLIE_WOUND_CLASSES)
    saved = json.loads(
        (tmp_path / "runs" / "resnet18_with_medetec" / "results.json").read_text()
    )
    assert saved["arm"] == "resnet18_with_medetec"
    assert "resnet18_with_medetec" in mini.format_arm_comparison([result])
