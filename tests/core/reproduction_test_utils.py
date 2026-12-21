"""Synthetic dataset and task fixtures for tests.core.test_reproduction."""

from contextlib import contextmanager
from pathlib import Path
from typing import ClassVar
from unittest.mock import patch

from pyhealth.datasets import BaseDataset
from pyhealth.tasks import BaseTask


class SyntheticCohort(BaseDataset):
    def __init__(self, root, **kwargs):
        super().__init__(
            root=root,
            tables=["events"],
            dataset_name="SyntheticCohort",
            config_path=str(Path(root) / "config.yaml"),
            num_workers=1,
            **kwargs,
        )


class SyntheticOutcome(BaseTask):
    task_name = "synthetic_outcome"
    input_schema: ClassVar = {"codes": "sequence"}
    output_schema: ClassVar = {"label": "binary"}

    def __call__(self, patient):
        return [
            {
                "patient_id": patient.patient_id,
                "visit_id": event["visit_id"],
                "codes": [event["code"]],
                "label": int(event["label"]),
            }
            for event in patient.get_events("events")
        ]


def synthetic_cohort(root: Path) -> dict:
    """Write the synthetic events table and return an experiment for it."""
    (root / "config.yaml").write_text("""version: "1.0"
tables:
  events:
    file_path: events.csv
    patient_id: patient_id
    timestamp: timestamp
    attributes: [visit_id, code, label]
""")
    rows = ["patient_id,timestamp,visit_id,code,label"]
    for i in range(10):
        for label in (0, 1):
            rows.append(
                f"private{i},2024-01-01 00:00:00,v{i}_{label},code{label},{label}"
            )
    (root / "events.csv").write_text("\n".join(rows) + "\n")
    return {
        "paper": {
            "title": "Test",
            "citation": "Synthetic",
            "dataset": "Synthetic",
            "task": "Test",
            "metrics": [
                {"name": "roc_auc", "reported_value": 0.9},
                {"name": "pr_auc", "reported_value": 0.8},
            ],
        },
        "controls": {
            "dataset": "SyntheticCohort",
            "task": "SyntheticOutcome",
            "split": {"strategy": "patient", "ratios": [0.6, 0.2, 0.2]},
            "seeds": [42, 1337],
        },
        "reproduction": {
            "model": "pyhealth.models.RNN",
            "params": {"rnn_type": "GRU"},
        },
        "baseline": {"model": "logistic_regression"},
    }


@contextmanager
def synthetic_classes():
    """Register the synthetic dataset and task for one experiment."""
    with (
        patch("pyhealth.datasets.SyntheticCohort", SyntheticCohort, create=True),
        patch("pyhealth.tasks.SyntheticOutcome", SyntheticOutcome, create=True),
    ):
        yield
