"""Image and mask processors for the WILLIE wound benchmark.

``WoundImageProcessor`` follows the original WILLIE preprocessing: bilinear
resize without anti-aliasing (as ``cv2.resize`` does), scaling to [0, 1] and
ImageNet normalisation. It is not the same as :class:`ImageProcessor`, whose
torchvision ``Resize`` anti-aliases when it shrinks an image, so the two give
slightly different pixels and therefore slightly different logits.

``WoundMaskProcessor`` reads a binary wound mask and resizes it with
nearest-neighbour interpolation so that no intermediate grey values appear.

When OpenCV is installed, both processors use it and match the original code
pixel for pixel. Without OpenCV they fall back to Pillow and PyTorch, which
gives the same image up to rounding (at most 1 grey level per pixel).

Authors: Fanghui Xiang (fxiang4), Seyeon Kim (seyeon3), Yinan Rao (yinanr2)
Paper: WILLIE: A Unified Framework and Benchmark for Wound Classification,
    Segmentation, and Localization. https://arxiv.org/abs/2610.05341
"""

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from . import register_processor
from .base_processor import FeatureProcessor

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _cv2() -> Any | None:
    """Returns the ``cv2`` module, or ``None`` when OpenCV is not installed."""
    try:
        import cv2
    except ImportError:
        return None
    return cv2


def _check_file(path: Path, what: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{what} file not found: {path}")


def _read_rgb(path: Path, size: int) -> np.ndarray:
    """Reads an image as RGB ``uint8`` and resizes it bilinearly to ``size``."""
    cv2 = _cv2()
    if cv2 is not None:
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"Could not decode image: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
    try:
        with Image.open(path) as pil:
            arr = np.asarray(ImageOps.exif_transpose(pil).convert("RGB"))
    except OSError as exc:
        raise ValueError(f"Could not decode image: {path}") from exc
    x = torch.from_numpy(arr.copy()).permute(2, 0, 1)[None].float()
    x = F.interpolate(
        x, size=(size, size), mode="bilinear", align_corners=False, antialias=False
    )
    return x[0].permute(1, 2, 0).round().clamp(0, 255).to(torch.uint8).numpy()


def _read_gray(path: Path) -> np.ndarray:
    """Reads an image as a single-channel ``uint8`` array."""
    cv2 = _cv2()
    if cv2 is not None:
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Could not decode mask: {path}")
        return mask
    try:
        with Image.open(path) as pil:
            return np.asarray(ImageOps.exif_transpose(pil).convert("L"))
    except OSError as exc:
        raise ValueError(f"Could not decode mask: {path}") from exc


@register_processor("wound_image")
class WoundImageProcessor(FeatureProcessor):
    """Loads an RGB image, resizes it bilinearly and normalises it.

    Args:
        image_size: Side of the square output. Defaults to 518 (WILLIE-MINI).
        mean: Per-channel mean. Defaults to the ImageNet mean.
        std: Per-channel standard deviation. Defaults to the ImageNet std.

    Examples:
        >>> import tempfile, numpy as np
        >>> from PIL import Image
        >>> from pyhealth.processors import WoundImageProcessor
        >>> path = tempfile.mktemp(suffix=".png")
        >>> Image.fromarray(np.zeros((40, 30, 3), np.uint8)).save(path)
        >>> WoundImageProcessor(image_size=56).process(path).shape
        torch.Size([3, 56, 56])
    """

    stores_tensor = True

    def __init__(
        self,
        image_size: int = 518,
        mean: list[float] | None = None,
        std: list[float] | None = None,
    ) -> None:
        self.image_size = image_size
        self.mean = np.asarray(mean if mean is not None else IMAGENET_MEAN, np.float32)
        self.std = np.asarray(std if std is not None else IMAGENET_STD, np.float32)

    def process(self, value: str | Path) -> torch.Tensor:
        """Loads and preprocesses one image.

        Args:
            value: Path to an image file.

        Returns:
            A ``(3, image_size, image_size)`` float tensor.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file cannot be decoded as an image.
        """
        path = Path(value)
        _check_file(path, "Image")
        img = _read_rgb(path, self.image_size)
        img = (img.astype(np.float32) / 255.0 - self.mean) / self.std
        return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))

    def is_token(self) -> bool:
        """Images are continuous values, not tokens."""
        return False

    def schema(self) -> tuple:
        """The processor outputs a single value tensor."""
        return ("value",)

    def dim(self) -> tuple:
        """Number of dimensions of the processed tensor (C, H, W)."""
        return (3,)

    def spatial(self) -> tuple[bool, ...]:
        """Spatial axes of the (C, H, W) output: height and width, not channels."""
        return (False, True, True)

    def spatial_dim(self) -> tuple:
        """Number of spatial dimensions (H, W)."""
        return (2,)


@register_processor("wound_mask")
class WoundMaskProcessor(FeatureProcessor):
    """Loads a wound mask as a binary ``(1, size, size)`` float tensor.

    Args:
        mask_size: Side of the square output. Defaults to 512, the
            segmentation resolution of WILLIE-MINI.
        threshold: Pixels above this grey value (0-255) are foreground.
            Defaults to 127, as in the original data loader.

    Examples:
        >>> import tempfile, numpy as np
        >>> from PIL import Image
        >>> from pyhealth.processors import WoundMaskProcessor
        >>> path = tempfile.mktemp(suffix=".png")
        >>> mask = np.zeros((40, 30), np.uint8)
        >>> mask[10:20, 5:15] = 255
        >>> Image.fromarray(mask).save(path)
        >>> out = WoundMaskProcessor(mask_size=64).process(path)
        >>> out.shape, sorted(out.unique().tolist())
        (torch.Size([1, 64, 64]), [0.0, 1.0])
    """

    stores_tensor = True

    def __init__(self, mask_size: int = 512, threshold: int = 127) -> None:
        self.mask_size = mask_size
        self.threshold = threshold

    def process(self, value: Any) -> torch.Tensor:
        """Loads, binarises and resizes one mask.

        Args:
            value: Path to a mask image (white = wound).

        Returns:
            A ``(1, mask_size, mask_size)`` float tensor with values 0 and 1.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file cannot be decoded as an image.
        """
        path = Path(value)
        _check_file(path, "Mask")
        mask = torch.from_numpy((_read_gray(path) > self.threshold).astype(np.float32))
        # "nearest" picks the same source pixels as cv2.INTER_NEAREST
        mask = F.interpolate(mask[None, None], size=self.mask_size, mode="nearest")
        return mask[0]

    def is_token(self) -> bool:
        """Masks are continuous values, not tokens."""
        return False

    def schema(self) -> tuple:
        """The processor outputs a single value tensor."""
        return ("value",)

    def dim(self) -> tuple:
        """Number of dimensions of the processed tensor (C, H, W)."""
        return (3,)

    def spatial(self) -> tuple[bool, ...]:
        """Spatial axes of the (C, H, W) output: height and width, not channels."""
        return (False, True, True)

    def spatial_dim(self) -> tuple:
        """Number of spatial dimensions (H, W)."""
        return (2,)
