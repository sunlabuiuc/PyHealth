"""Add worst-slab coverage to any prediction-set evaluation, after its adapter."""

from dataclasses import replace

import numpy as np

from pyhealth.benchmarks import Evaluation
from pyhealth.benchmarks.cpbench.shared.evaluation_preparation import prepare_evaluation
from pyhealth.metrics.prediction_set import worst_slab_coverage

NAME = "worst_slab_coverage"


def run_with_worst_slab(evaluation, cache_dir, run):
    """Call ``run(evaluation, cache_dir)``, computing ``worst_slab_coverage`` too.

    The adapter runs without that metric. Its saved prediction sets are then scored
    against the base model's test embeddings, so every classification method gets
    the metric without knowing about it. It needs ``cache_dir``, another metric
    beside it, and a model that returns embeddings.

    Examples:
        >>> result = run_with_worst_slab(evaluation, "cache", adapter.run)  # doctest: +SKIP
    """
    names = list(evaluation.params["metrics"])
    if NAME not in names:
        return run(evaluation, cache_dir)
    if cache_dir is None:
        raise ValueError(f"{NAME} needs a cache_dir: it reads the run's saved predictions")
    others = [name for name in names if name != NAME]
    if not others:
        raise ValueError(f"{NAME} must be requested together with another metric")

    inner = Evaluation({**dict(evaluation.params), "metrics": others})
    result = run(inner, cache_dir)
    if result.status != "success":
        return result

    with np.load(result.artifact, allow_pickle=False) as saved:
        if "y_predset" not in saved.files or saved["y_true"].ndim != 1:
            raise ValueError(f"{NAME} applies to prediction sets over classes")
        labels, sets = saved["y_true"], saved["y_predset"]
        rows = saved["stream_position_row"] if "stream_position_row" in saved.files else None

    _, _, model = prepare_evaluation(
        inner, required=("test",), outputs={"test": ("embed",)}, cache_dir=cache_dir
    )
    base = model.predictions["test"]
    embeddings, truth = base["embed"], base["y_true"]
    if rows is not None:  # an ordered stream saves its rows in stream order
        embeddings, truth = embeddings[rows], truth[rows]
    if len(truth) != len(labels) or not np.array_equal(truth, labels):
        raise ValueError(f"{NAME}: embeddings and predictions are for different samples")

    value = worst_slab_coverage(
        sets,
        labels,
        embeddings.reshape(len(embeddings), -1),
        seed=evaluation.params["protocol"].get("seed", 0),
    )

    return replace(result, metrics={**result.metrics, NAME: value})
