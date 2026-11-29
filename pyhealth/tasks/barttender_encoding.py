"""Turn any patient data into grayscale bars and draw them under an image.

Paper:
    Singla, Isaac, and Patel. "Barttender: An approachable & interpretable way
    to compare medical imaging and non-imaging data." ML4H 2025.
    https://proceedings.mlr.press/v259/singla25a.html

Authors:
    Joshua Widjanarko (jwidjanarko3), Ashir Imran (aimran41)

This file follows Section 2 of the paper, one step per function:

    1. A value becomes a number from 0 to 1 (Section 2.1). There are two kinds
       of variable, and ``bar_to_number`` picks the right rule for each:
         numeric      a number like age or BMI. Either divide by a fixed
                      maximum ("max": 100 for age) or, by default, rank it
                      among the training values (quantile normalization).
         categorical  labels like sex or race. Two labels become 0.2 and 1.0;
                      three or more are equally spaced.
    2. number_to_color      a number becomes gray (red if missing)
    3. get_layout           where the image and each bar go (Section 2.2)
    4. draw_barttender      build the final picture (Section 2.2)

How to use it with your own images and data:

    bars = [
        {"name": "age", "type": "numeric", "max": 100},
        {"name": "smoker", "type": "categorical", "labels": ["no", "yes"]},
    ]
    numbers = [bar_to_number(bar, patient[bar["name"]]) for bar in bars]
    picture = draw_barttender(xray, numbers, [bar["name"] for bar in bars])

Inside PyHealth, give ``BarttenderProcessor`` the same list of bars.

Choices the paper leaves open (compare with the authors' code):
    - which label of a two-label variable is 0.2 and which is 1.0 (the
      first label is 0.2)
    - the bars sit side by side in a strip along the bottom, whatever the
      shape of the image (it is resized to a square)
    - the "blank" image is white
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

IMAGE_SIZE = 224  # the picture is 224 x 224 pixels (paper, Appendix B.2)
BAR_FRACTION = 0.2  # the bars take up about 20% of the picture (Appendix B.2)

# Variables with two labels use 0.2 and 1.0 (paper, Section 2.1).
LOW = 0.2
HIGH = 1.0

RED = (1.0, 0.0, 0.0)  # missing values are drawn as a red bar (Section 2.1)

TYPES = ("numeric", "categorical")
MODES = ("image", "blank", "image_only")

# (row_start, row_end, col_start, col_end); the end is not included.
Box = tuple[int, int, int, int]


"""Step 1: a value becomes a number from 0 to 1 (paper Section 2.1)."""


def _is_missing(value) -> bool:
    """True for None, NaN, and text like "" or "nan"."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return isinstance(value, str) and value.strip().lower() in ("", "nan", "none")


def _to_float(value) -> float | None:
    """The value as a number, or None if it is missing or not a number."""
    if _is_missing(value):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def scaled_to_number(value, max_value: float) -> float | None:
    """Divide by a fixed maximum. Anything above the maximum counts as 1.

    The paper does this for age: age divided by 100.

    Args:
        value: The raw value, as a number or text.
        max_value: The value that becomes 1.

    Returns:
        A number from 0 to 1, or None if the value is missing.

    Examples:
        >>> scaled_to_number(57, max_value=100)
        0.57
        >>> scaled_to_number(411, max_value=100)  # ChestX-ray14 has impossible ages
        1.0
        >>> scaled_to_number("", max_value=100) is None
        True
    """
    number = _to_float(value)
    if number is None:
        return None
    return min(max(number / max_value, 0.0), 1.0)


def categorical_to_number(value, labels, numbers=None) -> float | None:
    """A variable with a few labels (like sex or race): each label gets a number.

    - Two labels (a yes/no variable): the first label is 0.2 and the second is
      1.0. They are far apart so the bars are easy to tell apart.
    - Three or more labels: equally spaced, so 1/3, 2/3 and 1 for three labels.
    - Or give your own ``numbers``, one per label, if some labels are closer
      together than others (the paper's smoking example uses 0.1, 0.4, 0.9).

    Args:
        value: The raw value, for example "M".
        labels: All the possible labels, for example ["F", "M"].
        numbers: Optional numbers from 0 to 1, one per label.

    Returns:
        The label's number, or None if the value is missing or not a label.

    Examples:
        >>> categorical_to_number("M", ["F", "M"])
        1.0
        >>> categorical_to_number("F", ["F", "M"])
        0.2
        >>> round(categorical_to_number("b", ["a", "b", "c"]), 2)
        0.67
        >>> categorical_to_number("former", ["never", "former", "current"],
        ...                       numbers=[0.1, 0.4, 0.9])
        0.4
    """
    if _is_missing(value):
        return None
    if numbers is None:
        if len(labels) == 2:
            numbers = [LOW, HIGH]
        else:
            numbers = [(i + 1) / len(labels) for i in range(len(labels))]
    by_label = {str(label).strip().lower(): n for label, n in zip(labels, numbers)}
    return by_label.get(str(value).strip().lower())


def fit_quantiles(values) -> np.ndarray:
    """Collect the training values that ``quantile_to_number`` ranks against.

    Use the training patients only, so test patients cannot shape the scale.

    Args:
        values: The raw training values. Missing ones are skipped.

    Returns:
        The usable values, sorted from smallest to largest.

    Examples:
        >>> fit_quantiles([30, None, 10, 20]).tolist()
        [10.0, 20.0, 30.0]
    """
    numbers = [n for n in (_to_float(v) for v in values) if n is not None]
    if not numbers:
        raise ValueError("No usable training values.")
    return np.sort(np.array(numbers, dtype=float))


def quantile_to_number(value, training_values: np.ndarray) -> float | None:
    """Quantile normalization: where the value ranks among the training values.

    The smallest values give a number near 0, the middle gives 0.5, and the
    largest give a number near 1. Only the rank matters, so one huge outlier
    cannot squash everyone else together (paper, Section 2.1).

    Args:
        value: The raw value.
        training_values: The sorted values from ``fit_quantiles``.

    Returns:
        A number from 0 to 1, or None if the value is missing.

    Examples:
        >>> training = fit_quantiles([10, 20, 30, 40])
        >>> quantile_to_number(25, training)
        0.5
        >>> quantile_to_number(1000, training)
        1.0
    """
    number = _to_float(value)
    if number is None:
        return None
    below = np.searchsorted(training_values, number, side="left")
    up_to = np.searchsorted(training_values, number, side="right")
    # Equal values share the middle of their ranks.
    return float((below + up_to) / 2 / len(training_values))


def learns_from_data(bar: dict) -> bool:
    """True for a numeric bar with no fixed maximum (it uses quantiles).

    Such a bar must learn from the training values before it can be drawn.

    Examples:
        >>> learns_from_data({"name": "bmi", "type": "numeric"})
        True
        >>> learns_from_data({"name": "age", "type": "numeric", "max": 100})
        False
    """
    return bar["type"] == "numeric" and "max" not in bar


def check_bars(bars: list[dict]) -> None:
    """Raise a clear error if the bar descriptions are wrong.

    Each bar is a dict with a ``"name"`` and a ``"type"``, which is
    ``"numeric"`` or ``"categorical"``. A numeric bar can have a ``"max"``. A
    categorical bar needs ``"labels"`` and can have ``"numbers"``.

    Examples:
        >>> check_bars([{"name": "age", "type": "numeric", "max": 100}])
        >>> check_bars([{"name": "sex", "type": "categorical", "labels": ["F"]}])
        Traceback (most recent call last):
        ...
        ValueError: Bar 'sex': categorical needs at least 2 labels.
    """
    if not bars:
        raise ValueError("Need at least one bar.")
    names = [bar.get("name") for bar in bars]
    if None in names or len(set(names)) != len(names) or "image" in names:
        raise ValueError("Every bar needs its own name, and 'image' is taken.")
    for bar in bars:
        name, bar_type = bar["name"], bar.get("type")
        if bar_type not in TYPES:
            raise ValueError(f"Bar '{name}': type must be one of {TYPES}.")
        if bar_type == "numeric":
            if "max" in bar and (
                not isinstance(bar["max"], (int, float))
                or not math.isfinite(bar["max"])
                or bar["max"] <= 0
            ):
                raise ValueError(f"Bar '{name}': max must be finite and above 0.")
            continue
        labels, numbers = bar.get("labels", []), bar.get("numbers")
        if len(labels) < 2:
            raise ValueError(f"Bar '{name}': categorical needs at least 2 labels.")
        if numbers is not None and (
            len(numbers) != len(labels) or not all(0 <= n <= 1 for n in numbers)
        ):
            raise ValueError(f"Bar '{name}': numbers must match labels, in 0 to 1.")


def bar_to_number(bar: dict, value, training_values=None) -> float | None:
    """Turn one raw value into a number, using the type of its bar.

    Args:
        bar: A dict like ``{"name": "sex", "type": "categorical", "labels":
            ["F", "M"]}`` or ``{"name": "age", "type": "numeric", "max": 100}``.
        value: The raw value.
        training_values: Needed for a numeric bar with no ``"max"``; see
            ``fit_quantiles``.

    Returns:
        A number from 0 to 1, or None if the value is missing.

    Examples:
        >>> sex = {"name": "sex", "type": "categorical", "labels": ["F", "M"]}
        >>> bar_to_number(sex, "M")
        1.0
        >>> bar_to_number({"name": "age", "type": "numeric", "max": 100}, 30)
        0.3
    """
    if bar["type"] == "categorical":
        return categorical_to_number(value, bar["labels"], bar.get("numbers"))
    if bar["type"] == "numeric":
        if "max" in bar:
            return scaled_to_number(value, bar["max"])
        if training_values is None:
            raise ValueError(
                f"Bar '{bar['name']}' is numeric with no max, so it needs "
                "training_values (see fit_quantiles)."
            )
        return quantile_to_number(value, training_values)
    raise ValueError(f"Unknown type {bar['type']!r}; use one of {TYPES}.")


"""Step 2: a number becomes a color (paper Section 2.1)."""


def number_to_color(number: float | None) -> np.ndarray:
    """0 is white, 1 is black, and numbers in between are gray.

    A missing value (None) is red, which no gray can be mistaken for.

    Args:
        number: A number from 0 to 1, or None for a missing value.

    Returns:
        The color as (red, green, blue), each from 0 to 1.

    Examples:
        >>> number_to_color(0.0).tolist()
        [1.0, 1.0, 1.0]
        >>> number_to_color(1.0).tolist()
        [0.0, 0.0, 0.0]
        >>> number_to_color(None).tolist()
        [1.0, 0.0, 0.0]
    """
    if number is None:
        return np.array(RED, dtype=np.float32)
    return np.full(3, 1.0 - number, dtype=np.float32)


"""Step 3: where everything goes (paper Section 2.2)."""


def get_layout(
    bar_names: list[str],
    image_size: int = IMAGE_SIZE,
    bar_fraction: float = BAR_FRACTION,
) -> dict[str, Box]:
    """Work out where the image and each bar sit on the picture.

    The image is on top. The bars form a strip along the bottom, side by side
    in the order given. The layout is the same for every patient, so other
    code (like the gIoU score) can reuse it.

    Args:
        bar_names: The bars, left to right, for example ["age", "sex"].
        image_size: Width and height of the picture in pixels.
        bar_fraction: How much of the height the bar strip takes.

    Returns:
        A dict from "image" and each bar name to its box.

    Examples:
        >>> get_layout(["age", "sex"], image_size=10)
        {'image': (0, 8, 0, 10), 'age': (8, 10, 0, 5), 'sex': (8, 10, 5, 10)}
    """
    if not bar_names:
        raise ValueError("Need at least one bar.")
    if len(set(bar_names)) != len(bar_names) or "image" in bar_names:
        raise ValueError("Bar names must be different from each other and 'image'.")
    if not 0 < bar_fraction < 1:
        raise ValueError("bar_fraction must be between 0 and 1.")

    strip_top = image_size - round(image_size * bar_fraction)
    if not 0 < strip_top < image_size or image_size < len(bar_names):
        raise ValueError(
            "image_size and bar_fraction must leave space for every region."
        )
    # Column where each bar starts; the last number is the picture's width.
    edges = np.linspace(0, image_size, len(bar_names) + 1).round().astype(int)

    layout = {"image": (0, strip_top, 0, image_size)}
    for i, name in enumerate(bar_names):
        layout[name] = (strip_top, image_size, int(edges[i]), int(edges[i + 1]))
    return layout


"""Step 4: draw the picture (paper Section 2.2)."""


def _resize(xray: Image.Image, width: int, height: int) -> np.ndarray:
    """Resize an image and return it as an array with values from 0 to 1."""
    small = xray.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
    return np.asarray(small, dtype=np.float32) / 255.0


def draw_barttender(
    xray: Image.Image | None,
    numbers: list[float | None],
    bar_names: list[str],
    mode: str = "image",
    image_size: int = IMAGE_SIZE,
    bar_fraction: float = BAR_FRACTION,
) -> np.ndarray:
    """Draw the Barttender picture.

    Args:
        xray: The medical image. Not needed in "blank" mode.
        numbers: One number (0 to 1, or None if missing) per bar.
        bar_names: The bar names, in the same order as ``numbers``.
        mode: "image" draws the image with the bars below it (Image
            Barttender). "blank" draws a white image with the same bars
            (Blank Barttender). "image_only" draws just the image, with no
            bars.
        image_size: Width and height of the picture in pixels.
        bar_fraction: How much of the height the bar strip takes.

    Returns:
        An array of shape (image_size, image_size, 3), values from 0 to 1.

    Examples:
        >>> picture = draw_barttender(
        ...     None, [0.57, None], ["age", "sex"], mode="blank", image_size=10
        ... )
        >>> picture.shape
        (10, 10, 3)
        >>> picture[9, 9].tolist()  # the sex bar is missing, so it is red
        [1.0, 0.0, 0.0]
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}.")
    if mode != "blank" and xray is None:
        raise ValueError(f"mode '{mode}' needs an image.")
    if mode == "image_only":
        return _resize(xray, image_size, image_size)
    if len(numbers) != len(bar_names):
        raise ValueError("Need exactly one number per bar.")

    layout = get_layout(bar_names, image_size, bar_fraction)
    picture = np.ones((image_size, image_size, 3), dtype=np.float32)  # all white

    if mode == "image":
        row_start, row_end, col_start, col_end = layout["image"]
        xray_part = _resize(xray, col_end - col_start, row_end - row_start)
        picture[row_start:row_end, col_start:col_end] = xray_part

    for name, number in zip(bar_names, numbers):
        row_start, row_end, col_start, col_end = layout[name]
        picture[row_start:row_end, col_start:col_end] = number_to_color(number)
    return picture
