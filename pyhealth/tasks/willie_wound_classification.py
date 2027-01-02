"""Five-class wound-type classification on the WILLIE benchmark.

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

_WILLIE_WOUND_CLASSES: tuple[str, ...] = (
    "diabetic",
    "pressure",
    "surgical",
    "venous",
    "no_wound",
)


class WillieWoundClassification(BaseTask):
    """Classify a wound photo into one of five WILLIE classes.

    Works with :class:`~pyhealth.datasets.WillieWoundDataset`.

    One sample per classification image. The image is loaded as RGB and
    resized to ``image_size``. Labels follow the released
    ``unified_label`` order (diabetic, pressure, surgical, venous,
    no_wound). Rows that only carry a FUSeg mask (empty label) are
    skipped.

    Args:
        image_size: Output edge length in pixels. Defaults to 224.
        imagenet_normalize: Normalise the image with the ImageNet mean and
            standard deviation, as DINOv2 backbones expect. Defaults to False.

    Examples:
        >>> from pyhealth.datasets import WillieWoundDataset
        >>> from pyhealth.tasks import WillieWoundClassification
        >>> task = WillieWoundClassification(image_size=224)
        >>> task.output_schema["label"][1]["labels"][0]
        'diabetic'
        >>> dataset = WillieWoundDataset(root="/data/willie")  # doctest: +SKIP
        >>> samples = dataset.set_task(task)  # doctest: +SKIP
    """

    task_name: str = "WillieWoundClassification"
    input_schema: ClassVar[dict[str, Any]] = {
        "image": ("image", {"mode": "RGB", "image_size": 224})
    }
    output_schema: ClassVar[dict[str, Any]] = {
        "label": (
            "multiclass",
            {"labels": list(_WILLIE_WOUND_CLASSES)},
        )
    }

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
        self.input_schema = {"image": ("image", image_options)}

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Build classification samples for one image patient.

        Args:
            patient: A PyHealth patient with ``willie_wound`` events.

        Returns:
            Sample dicts with ``image``, ``label``, ``split`` and ``source``.
        """
        samples: list[dict[str, Any]] = []
        for event in patient.get_events(event_type="willie_wound"):
            label = getattr(event, "label", "")
            if label is None:
                continue
            label_text = str(label).strip()
            if label_text == "" or label_text.lower() == "nan":
                continue
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "record_id": event.record_id,
                    "image": event.path,
                    "label": label_text,
                    "split": event.split,
                    "source": event.source,
                }
            )
        return samples
