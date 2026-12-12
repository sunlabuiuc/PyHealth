from collections.abc import Sequence

import numpy as np


def _pool_steps(
    labels: Sequence[np.ndarray], predictions: Sequence[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Check sample boundaries before pooling labeled steps for scoring."""
    if len(labels) != len(predictions):
        raise ValueError(
            f"Expected {len(labels)} prediction sequences, got {len(predictions)}"
        )
    targets = [np.ravel(y) for y in labels]
    estimates = [np.ravel(p) for p in predictions]
    for i, (target, estimate) in enumerate(zip(targets, estimates)):
        if target.size != estimate.size:
            raise ValueError(
                f"Sample {i} has {target.size} labels and {estimate.size} predictions"
            )
    return np.concatenate(targets), np.concatenate(estimates)
