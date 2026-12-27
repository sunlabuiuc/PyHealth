"""A suite on synthetic data, shared by the CPBench protocol tests."""

from examples.cpbench.synthetic_data import SyntheticDataset
from pyhealth.calib.predictionset import BaseConformal

BLOCKS = {"synthetic": {"class": SyntheticDataset, "params": {}}}


class MethodWithoutAdapter(BaseConformal):
    """A CP method CPBench has no adapter for."""


def document(**overrides):
    """A suite document with one synthetic dataset, one model and one method."""
    base = {
        "name": "unit",
        "seeds": [1, 2],
        "alphas": [0.2],
        "metrics": ["accuracy"],
        "split": {"ratios": [0.4, 0.4, 0.2]},
        "methods": [{"name": "naive", "class": "pyhealth.calib.predictionset.BaseConformal"}],
        "datasets": [
            {
                "name": "synthetic",
                "task": {"class": "examples.cpbench.synthetic_data.SyntheticTask", "params": {"mode": "multiclass"}},
                "models": [
                    {"name": "mlp", "class": "pyhealth.models.MLP", "params": {"embedding_dim": 4, "hidden_dim": 4}, "training": {"epochs": 1}}
                ],
            }
        ],
    }
    base.update(overrides)
    return base
