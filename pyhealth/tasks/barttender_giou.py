"""gIoU: how much of a model's attention lands on each part of a Barttender picture.

Paper:
    Singla, Isaac, and Patel. "Barttender: An approachable & interpretable way
    to compare medical imaging and non-imaging data." ML4H 2025.
    https://proceedings.mlr.press/v259/singla25a.html  (the gIoU score)

Authors:
    Joshua Widjanarko (jwidjanarko3), Ashir Imran (aimran41)

In plain words:
    After training, ask the model which pixels of a picture it paid the most
    attention to (an "attribution map"; see the example script for how to get
    one). gIoU then says, for each region of the picture (the image and every
    bar), how much of that attention landed there.

The steps for ONE picture (``region_scores``):
    1. Make the map positive and scale it so its biggest value is 1.
    2. Blur it slightly.
    3. Keep the top 10% of pixels. These are the "attended area" A.
    4. For each region B (the image, or one bar), the score is
           (mean value of the kept pixels inside B)  x  IoU
       where IoU = |A and B| / |A or B|. The IoU is high when the attended
       area fills the region, and low when it is spread over a lot of other
       places or the region is huge.

Then ``giou`` repeats this for every test picture, and ``summarize`` averages
the scores over all pictures, over cases, and over controls.

Choices the paper leaves open (compare with the authors' code):
    - the blur strength (the paper says only "a minor Gaussian blur")
    - scaling the map by its biggest value before blurring
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter

# (row_start, row_end, col_start, col_end); the end is not included.
Box = tuple[int, int, int, int]

FRACTION = 0.1  # keep the top 10% of pixels (paper, Section 2.3)
BLUR_SIGMA = 1.0  # strength of the blur, in pixels


def top_fraction_mask(values: np.ndarray, fraction: float = FRACTION) -> np.ndarray:
    """Mark the pixels with the biggest values.

    Exactly ``ceil(fraction * number of pixels)`` pixels are marked. If several
    pixels have the same value, the ones that come first are chosen, so the
    answer is always the same.

    Args:
        values: A 2D array.
        fraction: The share of pixels to mark, above 0 and at most 1.

    Returns:
        A True/False array of the same shape.

    Examples:
        >>> values = np.array([[1.0, 5.0], [3.0, 2.0]])
        >>> top_fraction_mask(values, fraction=0.5).tolist()
        [[False, True], [True, False]]
    """
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be above 0 and at most 1.")
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("values must be a nonempty, finite 2D array.")
    how_many = math.ceil(fraction * values.size)
    biggest_first = np.argsort(-values.ravel(), kind="stable")
    mask = np.zeros(values.size, dtype=bool)
    mask[biggest_first[:how_many]] = True
    return mask.reshape(values.shape)


def region_scores(
    attribution_map: np.ndarray,
    layout: dict[str, Box],
    fraction: float = FRACTION,
    blur_sigma: float = BLUR_SIGMA,
) -> dict[str, float]:
    """The gIoU score of every region, for one picture.

    Args:
        attribution_map: A 2D array the size of the picture. Each number says
            how much that pixel mattered to the model.
        layout: Where each region is, like ``BarttenderProcessor(...).layout``.
            It must cover the whole picture.
        fraction: The share of pixels to keep as the attended area.
        blur_sigma: How much to blur the map (0 means no blur).

    Returns:
        A dict from each region name to its score. A region the attention
        never reaches scores 0.

    Examples:
        >>> layout = {"image": (0, 8, 0, 10), "bar": (8, 10, 0, 10)}
        >>> attention = np.zeros((10, 10))
        >>> attention[8:10, :] = 1.0  # all attention is on the bar
        >>> scores = region_scores(attention, layout, fraction=0.2, blur_sigma=0)
        >>> scores["bar"], scores["image"]
        (1.0, 0.0)
    """
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be above 0 and at most 1.")
    attention = np.abs(np.asarray(attribution_map, dtype=float))
    if attention.ndim != 2 or not attention.size or not np.isfinite(attention).all():
        raise ValueError("attribution_map must be a nonempty, finite 2D array.")
    if not math.isfinite(blur_sigma) or blur_sigma < 0:
        raise ValueError("blur_sigma must be finite and nonnegative.")
    if not layout:
        raise ValueError("layout must contain at least one region.")
    height = max(box[1] for box in layout.values())
    width = max(box[3] for box in layout.values())
    if attention.shape != (height, width):
        raise ValueError(
            f"The map is {attention.shape} but the layout covers {(height, width)}."
        )

    biggest = attention.max()
    if biggest == 0:  # the model paid no attention anywhere
        return {name: 0.0 for name in layout}
    attention = attention / biggest
    if blur_sigma > 0:
        attention = gaussian_filter(attention, sigma=blur_sigma)

    attended = top_fraction_mask(attention, fraction)
    attended_size = attended.sum()
    scores = {}
    for name, (row_start, row_end, col_start, col_end) in layout.items():
        region = np.s_[row_start:row_end, col_start:col_end]
        in_region = attended[region]
        overlap = in_region.sum()
        if overlap == 0:
            scores[name] = 0.0
            continue
        union = in_region.size + attended_size - overlap
        mean_attention = attention[region][in_region].mean()
        scores[name] = float(mean_attention * overlap / union)
    return scores


def giou(
    attribution_maps,
    layout: dict[str, Box],
    fraction: float = FRACTION,
    blur_sigma: float = BLUR_SIGMA,
) -> dict[str, np.ndarray]:
    """The gIoU score of every region, for every picture.

    Args:
        attribution_maps: One 2D map per picture, for example an array of
            shape (number of pictures, height, width).
        layout: Where each region is.
        fraction: The share of pixels to keep as the attended area.
        blur_sigma: How much to blur each map.

    Returns:
        A dict from each region name to an array with one score per picture.
        Keep these: they show which individual pictures relied on a bar.

    Examples:
        >>> layout = {"image": (0, 8, 0, 10), "bar": (8, 10, 0, 10)}
        >>> maps = np.zeros((2, 10, 10))
        >>> maps[0, 8:, :] = 1.0  # picture 0 looks at the bar
        >>> maps[1, :8, :] = 1.0  # picture 1 looks at the image
        >>> scores = giou(maps, layout, fraction=0.2, blur_sigma=0)
        >>> scores["bar"].tolist()
        [1.0, 0.0]
    """
    per_picture = [
        region_scores(one_map, layout, fraction, blur_sigma)
        for one_map in attribution_maps
    ]
    return {
        name: np.array([scores[name] for scores in per_picture], dtype=float)
        for name in layout
    }


def _mean(values: np.ndarray) -> float:
    """The average, or NaN when there is nothing to average."""
    return float(np.mean(values)) if len(values) else float("nan")


def summarize(scores: dict[str, np.ndarray], labels) -> dict[str, dict[str, float]]:
    """Average each region's scores over all pictures, cases, and controls.

    This is the table of the paper's Table 3: the average over everyone, over
    patients with the disease (cases), over patients without it (controls),
    and the difference between cases and controls.

    Args:
        scores: The output of ``giou``.
        labels: The label of each picture: 1 for a case, 0 for a control.

    Returns:
        A dict from each region name to a dict with the keys "all", "cases",
        "controls" and "cases_minus_controls". A group with no pictures gives
        NaN.

    Examples:
        >>> scores = {"bar": np.array([0.4, 0.2, 0.1, 0.3])}
        >>> table = summarize(scores, labels=[1, 1, 0, 0])
        >>> round(table["bar"]["cases"], 2), round(table["bar"]["controls"], 2)
        (0.3, 0.2)
    """
    labels = np.asarray(labels, dtype=float).ravel()
    is_case = labels > 0.5
    table = {}
    for name, values in scores.items():
        if len(values) != len(labels):
            raise ValueError("Need exactly one label per picture.")
        cases = _mean(values[is_case])
        controls = _mean(values[~is_case])
        table[name] = {
            "all": _mean(values),
            "cases": cases,
            "controls": controls,
            "cases_minus_controls": cases - controls,
        }
    return table
