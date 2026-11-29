"""Barttender processor, and a Barttender task for the ChestX-ray14 dataset.

Paper:
    Singla, Isaac, and Patel. "Barttender: An approachable & interpretable way
    to compare medical imaging and non-imaging data." ML4H 2025.
    https://proceedings.mlr.press/v259/singla25a.html

Authors:
    Joshua Widjanarko (jwidjanarko3), Ashir Imran (aimran41)

What is in this file:
    BarttenderProcessor
        Works with any image and any data. It turns one sample (an image path
        plus raw values) into the Barttender picture. To use it with another
        dataset, write a task that returns samples like
        ``{"image": path, "features": {"age": 57, ...}}`` and set
        ``input_schema = {"barttender": (BarttenderProcessor, {"bars": bars})}``.
    BarttenderChestXray14Classification
        A ready-made task that uses the processor on ChestX-ray14, with age
        and sex as the bars.

Train the same model three ways to see what the image adds, as in the paper:

    mode="image"       image + bars          (Image Barttender)
    mode="blank"       white image + bars    (Blank Barttender)
    mode="image_only"  image alone           (X-ray Image Only)

Difference from the paper:
    The paper uses CheXpert and MIMIC. ChestX-ray14 is openly available and
    has age and sex, but no race, so the numbers will not match the paper.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import torch
from PIL import Image

from pyhealth.data import Patient
from pyhealth.processors.base_processor import LegacyFeatureProcessor

from .barttender_encoding import (
    BAR_FRACTION,
    IMAGE_SIZE,
    MODES,
    bar_to_number,
    check_bars,
    draw_barttender,
    fit_quantiles,
    get_layout,
    learns_from_data,
)
from .base_task import BaseTask

# The bars the ChestX-ray14 task can draw, and the column holding each value.
CHESTXRAY14_BARS = {
    "age": {"name": "age", "type": "numeric", "max": 100},
    "sex": {"name": "sex", "type": "categorical", "labels": ["F", "M"]},
}


def _read(event, column: str):
    """Get a column from an event, or None if the column is not there."""
    try:
        return event[column]
    except (KeyError, AttributeError):
        return None


def _read_age(event):
    """Preserve missing ages and treat out-of-range NIH ages as missing."""
    value = _read(event, "patient_age")
    try:
        age = float(value)
    except (TypeError, ValueError):
        return value  # the encoder already handles missing and nonnumeric values
    return value if 0 <= age <= 120 else None


def _open_image(path) -> Image.Image:
    """Open an image file. Raises FileNotFoundError if it does not exist."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")
    with Image.open(path) as image:
        return image.convert("RGB")


class BarttenderProcessor(LegacyFeatureProcessor):
    """Turns one sample into the Barttender picture, a 3 x 224 x 224 tensor.

    A sample looks like
    ``{"image": "xray.png", "features": {"age": "57", "sex": "M"}}``.

    Args:
        bars: The bars to draw, left to right. Each bar is a dict with a name
            and a type ("numeric" or "categorical"), for example:

            - ``{"name": "age", "type": "numeric", "max": 100}``
            - ``{"name": "bmi", "type": "numeric"}`` (ranked among the
              training values)
            - ``{"name": "sex", "type": "categorical", "labels": ["F", "M"]}``
            - ``{"name": "race", "type": "categorical", "labels": ["a", "b", "c"]}``

            See ``barttender_encoding.py`` for what each type does.
        mode: "image", "blank" or "image_only" (see ``draw_barttender``).
        image_size: Width and height of the picture in pixels.
        bar_fraction: How much of the height the bar strip takes.

    Attributes:
        layout: Where the image and each bar sit on the picture. It is the
            same for every sample.

    Examples:
        >>> bars = [{"name": "age", "type": "numeric", "max": 100}]
        >>> processor = BarttenderProcessor(bars, mode="blank")
        >>> processor.process({"features": {"age": 57}}).shape
        torch.Size([3, 224, 224])
    """

    stores_tensor = True

    def __init__(
        self,
        bars: list[dict],
        mode: str = "image",
        image_size: int = IMAGE_SIZE,
        bar_fraction: float = BAR_FRACTION,
    ) -> None:
        check_bars(bars)
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}.")
        if not isinstance(image_size, int) or image_size < 1:
            raise ValueError("image_size must be a positive integer.")
        self.bars = [dict(bar) for bar in bars]
        self.bar_names = [bar["name"] for bar in self.bars]
        self.mode = mode
        self.image_size = image_size
        self.bar_fraction = bar_fraction
        if mode == "image_only":
            self.layout = {"image": (0, image_size, 0, image_size)}
        else:
            self.layout = get_layout(self.bar_names, image_size, bar_fraction)

        # Numeric bars with no "max" rank values against the training data, so
        # PyHealth should fit this processor on the training patients only.
        self._training_values: dict[str, np.ndarray] = {}
        self.learns_statistics = mode != "image_only" and any(
            learns_from_data(bar) for bar in self.bars
        )

    def fit(self, samples: Iterable[dict], field: str) -> None:
        """Learn the training values that each quantile-based bar ranks against.

        Args:
            samples: The training samples.
            field: The name of the field this processor handles.

        Examples:
            >>> processor = BarttenderProcessor(
            ...     [{"name": "bmi", "type": "numeric"}], mode="blank"
            ... )
            >>> samples = [{"x": {"features": {"bmi": b}}} for b in (20, 30)]
            >>> processor.fit(samples, "x")
        """
        self._training_values = {}
        if not self.learns_statistics:
            return
        rows = [sample[field].get("features", {}) for sample in samples]
        for bar in self.bars:
            if not learns_from_data(bar):
                continue
            values = [row.get(bar["name"]) for row in rows]
            try:
                self._training_values[bar["name"]] = fit_quantiles(values)
            except ValueError as error:
                raise ValueError(f"Bar '{bar['name']}': {error}") from error

    def process(self, sample: dict) -> torch.Tensor:
        """Draw the Barttender picture for one sample.

        Args:
            sample: The image path and the raw values. The path is not needed
                in "blank" mode.

        Returns:
            A tensor of shape (3, image_size, image_size), values 0 to 1.

        Examples:
            >>> bars = [{"name": "age", "type": "numeric", "max": 100}]
            >>> processor = BarttenderProcessor(bars, mode="blank", image_size=32)
            >>> processor.process({"features": {"age": 80}}).shape
            torch.Size([3, 32, 32])
        """
        image = None if self.mode == "blank" else _open_image(sample["image"])
        raw_values = sample.get("features", {})
        numbers = []
        if self.mode != "image_only":  # that mode draws no bars
            numbers = [
                bar_to_number(
                    bar,
                    raw_values.get(bar["name"]),
                    self._training_values.get(bar["name"]),
                )
                for bar in self.bars
            ]
        picture = draw_barttender(
            image,
            numbers,
            self.bar_names,
            self.mode,
            self.image_size,
            self.bar_fraction,
        )
        return torch.from_numpy(picture).permute(2, 0, 1).contiguous()

    def is_token(self) -> bool:
        """Pixels are numbers, not token ids."""
        return False

    def schema(self) -> tuple[str, ...]:
        """The output is one tensor."""
        return ("value",)

    def dim(self) -> tuple[int, ...]:
        """The tensor has 3 dimensions: channels, height, width."""
        return (3,)

    def spatial(self) -> tuple[bool, ...]:
        """Height and width are spatial; channels are not."""
        return (False, True, True)


class BarttenderChestXray14Classification(BaseTask):
    """Predict one chest disease from an X-ray with age and sex bars below it.

    Works with ``ChestXray14Dataset``. Each sample has ``patient_id``,
    ``barttender`` (the X-ray path plus age and sex, which
    ``BarttenderProcessor`` turns into the picture) and ``label`` (1 if the
    patient has the disease, else 0).

    Args:
        disease: One of ``ChestXray14Dataset.classes``, e.g. "cardiomegaly".
        features: The bars, left to right: "age" and/or "sex". Swap the order
            to test whether bar order matters, as the paper does.
        mode: "image", "blank" or "image_only".
        image_size: Width and height of the picture in pixels.
        bar_fraction: How much of the height the bar strip takes.
        view_positions: Keep only these X-ray views, e.g. ("PA",). The
            default keeps every view.

    Examples:
        >>> from pyhealth.datasets import ChestXray14Dataset
        >>> from pyhealth.tasks import BarttenderChestXray14Classification
        >>> dataset = ChestXray14Dataset(root="chestxray14")  # doctest: +SKIP
        >>> task = BarttenderChestXray14Classification(  # doctest: +SKIP
        ...     disease="cardiomegaly", mode="blank"
        ... )
        >>> samples = dataset.set_task(task)  # doctest: +SKIP
    """

    task_name: str = "BarttenderChestXray14Classification"
    input_schema: ClassVar[dict[str, Any]] = {"barttender": BarttenderProcessor}
    output_schema: ClassVar[dict[str, str]] = {"label": "binary"}

    def __init__(
        self,
        disease: str,
        features=("age", "sex"),
        mode: str = "image",
        image_size: int = IMAGE_SIZE,
        bar_fraction: float = BAR_FRACTION,
        view_positions=None,
    ) -> None:
        from pyhealth.datasets import ChestXray14Dataset  # avoid circular import

        super().__init__()
        features = tuple(features)
        if disease not in ChestXray14Dataset.classes:
            raise ValueError(
                f"Invalid disease '{disease}'. Use one of {ChestXray14Dataset.classes}."
            )
        unknown = [f for f in features if f not in CHESTXRAY14_BARS]
        if unknown:
            raise ValueError(
                f"Unknown feature(s) {unknown}; use {list(CHESTXRAY14_BARS)}."
            )
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}.")
        if not features or len(set(features)) != len(features):
            raise ValueError("Choose one or more distinct features.")

        # PyHealth names the cache folder from everything stored on ``self``,
        # so different settings never share cached samples.
        self.disease = disease
        self.features = tuple(features)
        self.mode = mode
        self.image_size = image_size
        self.bar_fraction = bar_fraction
        self.view_positions = None if view_positions is None else tuple(view_positions)
        self.input_schema = {
            "barttender": (
                BarttenderProcessor,
                {
                    "bars": [CHESTXRAY14_BARS[f] for f in self.features],
                    "mode": mode,
                    "image_size": image_size,
                    "bar_fraction": bar_fraction,
                },
            )
        }

    def __call__(self, patient: Patient) -> list[dict]:
        """Make one sample for each X-ray of the patient.

        Args:
            patient: A patient with ``chestxray14`` events.

        Returns:
            A list of dicts with ``patient_id``, ``barttender`` and
            ``label``. A missing age or sex stays None and is drawn as a red
            bar. Reported ages outside 0–120 are treated as missing.

        Examples:
            >>> task = BarttenderChestXray14Classification(  # doctest: +SKIP
            ...     "cardiomegaly"
            ... )
            >>> task(patient)  # doctest: +SKIP
        """
        samples = []
        for event in patient.get_events(event_type="chestxray14"):
            if self.view_positions is not None:
                view = str(_read(event, "view_position")).strip()
                if view not in self.view_positions:
                    continue
            raw_values = {
                name: _read_age(event) if name == "age" else _read(event, "patient_sex")
                for name in self.features
            }
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "barttender": {"image": event["path"], "features": raw_values},
                    "label": int(event[self.disease]),
                }
            )
        return samples
