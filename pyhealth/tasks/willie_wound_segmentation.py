"""Binary wound segmentation on FUSeg images from the WILLIE benchmark.

Author: Ruolong Mao (NetID: ruolong2)
Paper: WILLIE: A Unified Framework and Benchmark for Wound Classification,
    Segmentation, and Localization
Paper link: https://arxiv.org/abs/2610.05341
"""

from __future__ import annotations

from typing import Any, ClassVar

from .base_task import BaseTask

_IMAGENET_MEAN: list[float] = [0.485, 0.456, 0.406]
_IMAGENET_STD: list[float] = [0.229, 0.224, 0.225]


class WillieWoundSegmentation(BaseTask):
    """Return an RGB wound image and its FUSeg binary mask.

    Works with :class:`~pyhealth.datasets.WillieWoundDataset` when
    ``include_segmentation=True``. Only events with a non-empty
    ``mask_path`` become samples. The mask is loaded as a single-channel
    image so mask-to-box post-processing can run on the tensor or the
    original path.

    Args:
        image_size: Output edge length for image and mask. Defaults to 224.
        imagenet_normalize: Normalise the image (not the mask) with the
            ImageNet mean and standard deviation. Defaults to False.

    Examples:
        >>> from pyhealth.tasks import WillieWoundSegmentation
        >>> task = WillieWoundSegmentation(image_size=512)
        >>> task.task_name
        'WillieWoundSegmentation'
    """

    task_name: str = "WillieWoundSegmentation"
    input_schema: ClassVar[dict[str, Any]] = {
        "image": ("image", {"mode": "RGB", "image_size": 224}),
        "mask": ("image", {"mode": "L", "image_size": 224}),
    }
    output_schema: ClassVar[dict[str, Any]] = {}

    def __init__(self, image_size: int = 224, imagenet_normalize: bool = False) -> None:
        """Set the image size and optional ImageNet normalization."""
        super().__init__()
        self.image_size = int(image_size)
        self.imagenet_normalize = bool(imagenet_normalize)
        image_options: dict[str, Any] = {
            "mode": "RGB",
            "image_size": self.image_size,
        }
        if self.imagenet_normalize:
            image_options.update(
                {"normalize": True, "mean": _IMAGENET_MEAN, "std": _IMAGENET_STD}
            )
        self.input_schema = {
            "image": ("image", image_options),
            "mask": ("image", {"mode": "L", "image_size": self.image_size}),
        }

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Build segmentation samples for one image patient.

        Args:
            patient: A PyHealth patient with ``willie_wound`` events.

        Returns:
            Sample dicts with ``image``, ``mask``, ``split`` and
            ``mask_path`` (absolute path for localization sweeps).
        """
        samples: list[dict[str, Any]] = []
        for event in patient.get_events(event_type="willie_wound"):
            mask_path = getattr(event, "mask_path", "")
            if mask_path is None:
                continue
            mask_text = str(mask_path).strip()
            if mask_text == "" or mask_text.lower() == "nan":
                continue
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "record_id": event.record_id,
                    "image": event.path,
                    "mask": mask_text,
                    "mask_path": mask_text,
                    "split": event.split,
                    "source": event.source,
                }
            )
        return samples
