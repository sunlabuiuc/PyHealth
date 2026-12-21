"""Frozen ImageNet ViT-B/16 embeddings for medical images.

Contributors: Aimee Gundersen (agundersen3), TsudeauxNhymm (jsellers40)
Organization: Georgia Institute of Technology

Follows the encoder released with Harvey, Chen, Kent & Hughes, "A Probabilistic
Method to Predict Classifier Accuracy on Larger Datasets given Small Pilot
Data" (ML4H 2023, PMLR 225; arXiv:2311.18025),

Link: https://arxiv.org/abs/2311.18025
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision
from PIL import Image, ImageFile
from torch import nn
from torchvision.transforms import functional as TF

from . import register_processor
from .base_processor import LegacyFeatureProcessor

EMBEDDING_DIM = 768
IMAGE_SIZE = 224
# The weights ``ViT_B_16_Weights.DEFAULT`` names, pinned so it cannot drift.
WEIGHTS_NAME = "IMAGENET1K_V1"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_MIN_SIDE = 16  # one ViT patch; anything smaller is treated as a faulty file
_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")
_IMAGE_MODES = ("1", "L", "LA", "RGB", "RGBA")

# Encoders are shared per process and never stored on the processor, so
# pickled processors (schema.pkl, spawn workers) and cache keys stay small.
_ENCODERS: dict[tuple[str, str], nn.Module] = {}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_path(value: Any, suffixes: tuple[str, ...]) -> Path:
    """Returns ``value`` as the path of a non-empty file with a known suffix."""
    if not isinstance(value, (str, Path)):
        raise TypeError(
            f"Expected a file path (str or Path); got {type(value).__name__}."
        )
    if not str(value).strip():
        raise ValueError("File path is empty.")
    path = Path(value)
    if not path.name.lower().endswith(suffixes):
        raise ValueError(f"{path}: expected a file ending in {suffixes}.")
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if not path.is_file():
        raise ValueError(f"{path} is not a regular file.")
    if path.stat().st_size == 0:
        raise ValueError(f"{path} is empty (0 bytes).")
    return path


def _png_bit_depth(path: Path) -> int:
    """Reads the bit depth from a PNG header (byte 24, in the IHDR chunk)."""
    with path.open("rb") as handle:
        return handle.read(25)[24]


def _resize_and_normalize(images: torch.Tensor) -> torch.Tensor:
    """Maps ``(N, H, W)`` or ``(N, 3, H, W)`` images to normalized ViT input.

    Intensities must already be on the scale ImageNet statistics apply to.
    ``antialias=False`` matches tensor resizing in the torchvision releases
    before 0.17, such as the 0.13.1 pinned in the paper's demo notebook.
    """
    images = TF.resize(images, [IMAGE_SIZE, IMAGE_SIZE], antialias=False)
    if images.ndim == 3:
        images = images[:, None].expand(-1, 3, -1, -1)
    return TF.normalize(images, IMAGENET_MEAN, IMAGENET_STD)


@register_processor("vit_embedding")
class ViTEmbeddingProcessor(LegacyFeatureProcessor):
    """Encodes a 2-D medical image as a 768-d ViT-B/16 class-token embedding.

    Input:
        - Path to an 8-bit PNG or JPEG image.

    Processing (as in the paper's ``encode_image``):
        1. Keep the first channel (``grayscale=True``) or all RGB channels.
        2. Center-crop to the shorter edge, resize to 224 x 224 (bilinear).
        3. Repeat a gray channel three times, divide by 255, normalize with
           the ImageNet mean and std.
        4. Run a frozen torchvision ``vit_b_16`` with its head removed.

    Output:
        - float32 tensor of shape (768,).

    ``fit()`` learns nothing, so fitting on all samples leaks nothing. Faulty
    inputs raise instead of producing placeholder features, which would
    silently change the dataset size an accuracy curve is plotted against.
    Use :meth:`validate_input` in a task to screen files beforehand.

    Args:
        grayscale: Treat images as single-channel. The paper's code uses
            False for BUSI and True for its other 2-D datasets.
        color_tolerance: With ``grayscale=True``, the largest allowed
            difference (0-255) between color channels before the image is
            rejected as not gray. None disables the check, which is the
            paper's behavior (the first channel is taken silently).
        checkpoint_path: Local ``vit_b_16`` state dict to use instead of
            downloading torchvision's ``IMAGENET1K_V1`` weights.
        device: Torch device such as ``"cpu"`` or ``"cuda:0"``. ``"auto"``
            uses CUDA when available. With CUDA, prefer ``num_workers=1``:
            every worker process loads its own copy of the model.

    Raises:
        ValueError: If an argument is invalid.
        TypeError: If ``grayscale`` is not a bool.
        FileNotFoundError: If ``checkpoint_path`` does not exist.

    Examples:
        >>> from pyhealth.processors import ViTEmbeddingProcessor
        >>> processor = ViTEmbeddingProcessor()
        >>> processor.process("chest_xray.png").shape  # doctest: +SKIP
        torch.Size([768])
    """

    stores_tensor = True

    def __init__(
        self,
        grayscale: bool = True,
        color_tolerance: int | None = 2,
        checkpoint_path: str | Path | None = None,
        device: str = "auto",
    ) -> None:
        if not isinstance(grayscale, bool):
            raise TypeError(f"grayscale must be a bool; got {grayscale!r}.")
        if color_tolerance is not None and (
            not isinstance(color_tolerance, int) or not 0 <= color_tolerance <= 255
        ):
            raise ValueError("color_tolerance must be None or an int in [0, 255].")
        if device != "auto":
            try:
                torch.device(device)
            except (RuntimeError, TypeError) as error:
                raise ValueError(f"Invalid device {device!r}.") from error
        self.grayscale = grayscale
        self.color_tolerance = color_tolerance
        self.device = str(device)
        self.checkpoint_path: str | None = None
        # Part of the config so that new weights get a new sample cache.
        self.checkpoint_sha256: str | None = None
        if checkpoint_path is not None:
            path = _check_path(checkpoint_path, (".pt", ".pth"))
            self.checkpoint_path = str(path.resolve())
            self.checkpoint_sha256 = _sha256(path)

    # ── Model ───────────────────────────────────────────────────────────────

    def _resolve_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        device = torch.device(self.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"device={self.device!r} but CUDA is not available.")
        return device

    def _build_encoder(self) -> nn.Module:
        if self.checkpoint_path is None:
            weights = torchvision.models.ViT_B_16_Weights[WEIGHTS_NAME]
            try:
                model = torchvision.models.vit_b_16(weights=weights)
            except OSError as error:  # URLError is a subclass
                raise RuntimeError(
                    f"Could not download or read ViT-B/16 weights from "
                    f"{weights.url}. Download the file elsewhere and pass "
                    f"checkpoint_path."
                ) from error
        else:
            path = Path(self.checkpoint_path)
            if _sha256(path) != self.checkpoint_sha256:
                raise RuntimeError(
                    f"{path} changed after the processor was created; create "
                    f"a new processor so cached features are not mixed."
                )
            state = torch.load(path, map_location="cpu", weights_only=True)
            if not isinstance(state, dict):
                raise ValueError(f"{path} does not contain a state dict.")
            model = torchvision.models.vit_b_16(weights=None)
            model.heads = nn.Identity()
            # The classification head is discarded, so its size does not matter.
            model.load_state_dict(
                {k: v for k, v in state.items() if not k.startswith("heads.")}
            )
        model.heads = nn.Identity()
        return model.eval().requires_grad_(False)

    def _encoder(self) -> nn.Module:
        key = (
            self.checkpoint_sha256 or WEIGHTS_NAME,
            str(self._resolve_device()),
        )
        if key not in _ENCODERS:
            _ENCODERS[key] = self._build_encoder().to(key[1])
        return _ENCODERS[key]

    def _encode(self, images: torch.Tensor) -> torch.Tensor:
        """Encodes ``(N, 3, 224, 224)`` normalized images to ``(N, 768)``."""
        model = self._encoder()
        with torch.no_grad():
            features = model(images.to(self._resolve_device())).float().cpu()
        if features.shape != (images.shape[0], EMBEDDING_DIM):
            raise RuntimeError(f"Unexpected encoder output {tuple(features.shape)}.")
        if not torch.isfinite(features).all():
            raise RuntimeError("Encoder produced NaN or infinite values.")
        return features

    # ── Input ───────────────────────────────────────────────────────────────

    def _load_pixels(self, path: Path) -> torch.Tensor:
        """Decodes an image to uint8 ``(C, H, W)``, rejecting faulty files."""
        if ImageFile.LOAD_TRUNCATED_IMAGES:
            raise RuntimeError(
                "PIL.ImageFile.LOAD_TRUNCATED_IMAGES is True, so truncated "
                "images would be decoded silently; set it to False."
            )
        try:
            with Image.open(path) as image:
                image_format, mode = image.format, image.mode
                frames = getattr(image, "n_frames", 1)
                image.load()  # fails on truncated data
                # 1-bit images become 0/255; other modes keep their channels.
                array = np.array(image.convert("L") if mode == "1" else image)
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as e:
            raise ValueError(f"{path}: corrupt or unreadable image ({e}).") from e
        if image_format not in ("PNG", "JPEG"):
            raise ValueError(f"{path}: content is {image_format}, not PNG or JPEG.")
        if frames != 1:
            raise ValueError(f"{path}: animated images are not supported.")
        if mode not in _IMAGE_MODES:
            raise ValueError(
                f"{path}: unsupported image mode {mode!r}; expected 8-bit "
                f"gray or RGB (palette, CMYK and 16-bit must be converted)."
            )
        # Pillow silently reduces 16-bit color PNGs to 8 bits.
        if image_format == "PNG" and _png_bit_depth(path) == 16:
            raise ValueError(f"{path}: 16-bit images are not supported.")
        if array.ndim == 2:
            array = array[:, :, None]
        return torch.from_numpy(array).permute(2, 0, 1)

    def _preprocess(self, value: Any) -> torch.Tensor:
        """Returns the normalized ``(1, 3, 224, 224)`` ViT input for a path."""
        path = _check_path(value, _IMAGE_SUFFIXES)
        pixels = self._load_pixels(path)
        channels, height, width = pixels.shape
        if min(height, width) < _MIN_SIDE:
            raise ValueError(f"{path}: image {height}x{width} is too small.")
        has_color = channels >= 3
        pixels = pixels[:3] if has_color else pixels[:1]  # drops alpha
        if self.grayscale:
            if has_color and self.color_tolerance is not None:
                spread = int((pixels.amax(0).int() - pixels.amin(0).int()).max())
                if spread > self.color_tolerance:
                    raise ValueError(
                        f"{path}: color image (channel difference {spread}) "
                        f"with grayscale=True; use grayscale=False."
                    )
            pixels = pixels[:1]
        elif not has_color:
            raise ValueError(
                f"{path}: single-channel image with grayscale=False."
            )
        if pixels.min() == pixels.max():
            raise ValueError(f"{path}: image is blank (all pixels equal).")
        side = min(height, width)
        pixels = TF.center_crop(pixels.float(), [side, side])
        if self.grayscale:
            return _resize_and_normalize(pixels / 255.0)
        return _resize_and_normalize(pixels[None] / 255.0)

    # ── Processor API ───────────────────────────────────────────────────────

    def validate_input(self, value: Any) -> None:
        """Runs every input check without loading the model.

        Args:
            value: Same as for :meth:`process`.

        Raises:
            TypeError: If ``value`` is not a path.
            FileNotFoundError: If the file does not exist.
            ValueError: If the file is faulty or unsupported.
        """
        self._preprocess(value)

    def process(self, value: Any) -> torch.Tensor:
        """Encodes one image.

        Args:
            value: Path to a PNG or JPEG image.

        Returns:
            float32 tensor of shape (768,).

        Raises:
            TypeError: If ``value`` is not a path.
            FileNotFoundError: If the file does not exist.
            ValueError: If the file is faulty or unsupported.
            RuntimeError: If the model cannot be loaded or run.
        """
        return self._encode(self._preprocess(value))[0]

    def size(self) -> int:
        """Embedding width."""
        return EMBEDDING_DIM

    def is_token(self) -> bool:
        return False

    def schema(self) -> tuple[str, ...]:
        return ("value",)

    def dim(self) -> tuple[int, ...]:
        return (1,)

    def spatial(self) -> tuple[bool, ...]:
        return (False,)

    def __repr__(self) -> str:
        weights = self.checkpoint_path or WEIGHTS_NAME
        return (
            f"{type(self).__name__}(grayscale={self.grayscale}, "
            f"weights={weights!r}, device={self.device!r})"
        )
