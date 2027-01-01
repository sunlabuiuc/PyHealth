# Author: Vlad Voropaev
"""Synthetic check for regression faithfulness on YAIB kidney function (RQ2).

Run from the repository root:
    python examples/interpretability/yaib_regression_probe.py

The predictor uses only the first of two features. At a 50% budget, a correct
ranking should change the prediction when we remove the top feature and
preserve it when we keep only that feature. This checks the proposed scoring
rule, not StageNet or an interpreter.
"""

import json
from collections.abc import Sequence
from math import isfinite
from statistics import fmean


def summarize_changes(
    original: Sequence[float],
    removed: Sequence[float],
    retained: Sequence[float],
) -> dict[str, float]:
    """Compare paired scalar predictions at one attribution budget.

    Args:
        original: Predictions before perturbation, in target units.
        removed: Predictions after removing the top features, in the same order.
        retained: Predictions keeping only those features, in the same order.

    Returns:
        Mean absolute changes for removal (higher is better) and retention
        (lower is better), plus the signed removal drop for comparison.
        These measure sensitivity to perturbations, not error against labels.

    Examples:
        >>> scores = summarize_changes([1.5, 0.5], [1.0, 1.0], [1.5, 0.5])
        >>> scores["remove_abs_change"], scores["remove_signed_drop"]
        (0.5, 0.0)
    """
    drops = []
    keep_changes = []
    for full, without_top, only_top in zip(original, removed, retained, strict=True):
        drop = full - without_top
        keep_change = abs(full - only_top)
        if not (isfinite(drop) and isfinite(keep_change)):
            raise ValueError("Prediction changes must be finite")
        drops.append(drop)
        keep_changes.append(keep_change)

    if not drops:
        raise ValueError("At least one prediction is required")
    return {
        "remove_abs_change": fmean(map(abs, drops)),
        "keep_abs_change": fmean(keep_changes),
        "remove_signed_drop": fmean(drops),
    }


def run_probe() -> dict[str, dict[str, float]]:
    """Zero one feature at a time and compare two opposite rankings.

    Returns:
        Scores for ranking the signal first versus ranking the distractor first.

    Examples:
        >>> run_probe()["distractor_first"]["keep_abs_change"]
        0.5
    """
    samples = [(x, z) for x in (-0.5, 0.5) for z in (-2.0, 2.0)]

    def predict(signal: float, distractor: float) -> float:
        """Ignore the distractor so its true contribution is exactly zero."""
        return 1.0 + signal

    original = [predict(x, z) for x, z in samples]
    signal_only = [predict(x, 0.0) for x, _ in samples]
    distractor_only = [predict(0.0, z) for _, z in samples]
    return {
        "signal_first": summarize_changes(original, distractor_only, signal_only),
        "distractor_first": summarize_changes(original, signal_only, distractor_only),
    }


if __name__ == "__main__":
    print(json.dumps(run_probe(), indent=2))
