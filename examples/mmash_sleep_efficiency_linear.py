"""Leave-one-out sleep efficiency baseline on MMASH.

Usage:
    python examples/mmash_sleep_efficiency_linear.py /path/to/DataPaper
"""

import sys

import numpy as np

from pyhealth.datasets import MMASHDataset
from pyhealth.tasks import MMASHSleepEfficiency


def main(root: str) -> None:
    dataset = MMASHDataset(root=root)
    samples = dataset.set_task(MMASHSleepEfficiency())
    rows = [samples[i] for i in range(len(samples))]
    x = np.array([row["features"].numpy() for row in rows])
    x = np.column_stack([np.ones(len(x)), x])
    y = np.array([row["efficiency"].item() for row in rows])

    model_errors, mean_errors = [], []
    for i in range(len(y)):
        train = np.arange(len(y)) != i
        weights = np.linalg.lstsq(x[train], y[train], rcond=None)[0]
        model_errors.append(abs(x[i] @ weights - y[i]))
        mean_errors.append(abs(y[train].mean() - y[i]))

    print(f"samples: {len(y)}")
    print(f"linear model MAE: {np.mean(model_errors):.2f}")
    print(f"mean baseline MAE: {np.mean(mean_errors):.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
