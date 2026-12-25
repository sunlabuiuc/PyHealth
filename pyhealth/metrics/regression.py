from collections.abc import Sequence
from typing import Dict, List, Optional

import numpy as np
import sklearn.metrics as sklearn_metrics

from pyhealth.metrics._timeseries import _pool_steps


def regression_metrics_fn(
    x: np.ndarray,
    x_rec: np.ndarray,
    metrics: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Computes metrics for regression.

    User can specify which metrics to compute by passing a list of metric names.
    The accepted metric names are:
        - kl_divergence: KL divergence
        - mse: mean squared error
        - mae: mean absolute error
    If no metrics are specified, kd_div, mse, mae are computed by default.

    This function calls sklearn.metrics functions to compute the metrics. For
    more information on the metrics, please refer to the documentation of the
    corresponding sklearn.metrics functions.

    Args:
        x: True target data sample.
        x_rec: reconstructed data sample.
        metrics: List of metrics to compute. Default is ["kl_divergence", "mse", "mae"].

    Returns:
        Dictionary of metrics whose keys are the metric names and values are
            the metric values.

    Raises:
        ValueError: If ``x`` and ``x_rec`` have different shapes, if either
            is empty, or if ``metrics`` contains an unknown metric name.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.metrics import regression_metrics_fn
        >>> x = np.array([1.0, 2.0, 3.0])
        >>> x_rec = np.array([1.0, 2.5, 2.5])
        >>> regression_metrics_fn(x, x_rec, metrics=["mae"])
        {'mae': np.float64(0.3333333333333333)}
    """
    if metrics is None:
        metrics = ["kl_divergence", "mse", "mae"]

    x = np.asarray(x).ravel()
    x_rec = np.asarray(x_rec).ravel()

    if x.shape != x_rec.shape:
        raise ValueError("x and x_rec must have the same shape.")
    if x.size == 0:
        raise ValueError("x and x_rec must be non-empty.")

    output = {}
    for metric in metrics:
        if metric == "kl_divergence":
            # Clip into copies without truncating the floor for integer inputs.
            # Keep x/x_rec unchanged for subsequent metrics.
            x_kl = np.clip(x, 1e-6, None)
            x_rec_kl = np.clip(x_rec, 1e-6, None)
            x_kl = x_kl / np.sum(x_kl)
            x_rec_kl = x_rec_kl / np.sum(x_rec_kl)
            kl_divergence = np.sum(x_rec_kl * np.log(x_rec_kl / x_kl))
            output["kl_divergence"] = kl_divergence
        elif metric == "mse":
            mse = sklearn_metrics.mean_squared_error(x, x_rec)
            output["mse"] = mse
        elif metric == "mae":
            mae = sklearn_metrics.mean_absolute_error(x, x_rec)
            output["mae"] = mae
        else:
            raise ValueError(f"Unknown metric for regression task: {metric}")
    return output



def timeseries_regression_metrics_fn(
    y_true: Sequence[np.ndarray],
    y_pred: Sequence[np.ndarray],
    metrics: list[str] | None = None,
) -> dict[str, float]:
    """Computes metrics for real-valued labels given per time step.

    Each sample contributes the targets and predictions of its labeled time
    steps. The steps of all samples are pooled and scored with
    :func:`regression_metrics_fn`, as in benchmarks that evaluate every hour
    of every ICU stay (e.g. YAIB).

    Args:
        y_true: One array of targets per sample, over its labeled steps.
        y_pred: One array of predictions per sample, matching ``y_true``.
        metrics: Metrics to compute, see :func:`regression_metrics_fn`.

    Returns:
        Dictionary of metrics whose keys are the metric names and values are
            the metric values.

    Raises:
        ValueError: If the sample counts differ or a sample has a different
            number of predictions and targets.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.metrics import timeseries_regression_metrics_fn
        >>> y_true = [np.array([3.0, 2.0]), np.array([1.0])]
        >>> y_pred = [np.array([2.0, 2.0]), np.array([2.0])]
        >>> timeseries_regression_metrics_fn(y_true, y_pred, metrics=["mae"])
        {'mae': 0.6666666666666666}
    """
    return regression_metrics_fn(
        *_pool_steps(y_true, y_pred),
        metrics=metrics,
    )

if __name__ == "__main__":
    x = np.random.random(size=10000)
    x_rec = np.random.random(size=10000)
    print(regression_metrics_fn(x, x_rec))
