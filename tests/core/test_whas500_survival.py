# Contributors: Ojan Salemi (osalemi3), Zixuan Chai (zchai36)
# Paper: Distributionally Robust Learning in Survival Analysis (CHIL 2025)
# Paper URL: https://arxiv.org/abs/2506.01348

"""WHAS500 dataset and right-censoring task tests using only artificial rows."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pyhealth.datasets._whas500_data import (
    FEATURE_NAMES,
    synthetic_whas500,
    validate_whas500_csv,
    validate_whas500_frame,
    write_whas500_csv,
)
from pyhealth.datasets.whas500 import WHAS500Dataset
from pyhealth.tasks.whas500_survival import WHAS500SurvivalPrediction


@pytest.fixture
def synthetic_table(tmp_path: Path) -> tuple[Path, pd.DataFrame]:
    """Four fabricated patients, including deaths and right-censored labels."""
    x, _, _ = synthetic_whas500(4, seed=17)
    root = tmp_path / "source"
    path = write_whas500_csv(root, x, [5.0, 9.0, 15.0, 20.0], [1, 0, 1, 0])
    return root, validate_whas500_csv(path)


def test_dataset_and_task_pipeline(synthetic_table, tmp_path: Path) -> None:
    """Read native PyHealth events, then build the processed SampleDataset."""
    root, original = synthetic_table
    data = WHAS500Dataset(root, cache_dir=tmp_path / "cache", num_workers=1)
    assert set(data.unique_patient_ids) == set(original["patient_id"])
    patient = data.get_patient("whas-0000")
    events = patient.get_events(event_type="whas500")
    assert len(events) == 1
    assert float(events[0]["duration"]) == 5.0
    assert float(events[0]["event"]) == 1.0
    assert float(events[0]["age"]) == pytest.approx(original.loc[0, "age"])

    task = data.default_task
    assert isinstance(task, WHAS500SurvivalPrediction)
    samples = data.set_task(task, num_workers=1)
    assert len(samples) == 4
    assert list(samples.input_schema) == ["features"]
    assert set(samples.output_schema) == {"duration", "event"}
    keyed = {str(samples[i]["patient_id"]): samples[i] for i in range(len(samples))}
    for _, row in original.iterrows():
        sample = keyed[row["patient_id"]]
        np.testing.assert_allclose(
            np.asarray(sample["features"]),
            row[list(FEATURE_NAMES)].to_numpy(dtype=float),
            rtol=2e-6,
        )
        assert float(sample["duration"].reshape(-1)[0]) == row["duration"]
        assert float(sample["event"].reshape(-1)[0]) == row["event"]


def test_validation_rejects_bad_data(synthetic_table) -> None:
    """Never silently convert a missing or invalid survival label."""
    root, frame = synthetic_table
    with pytest.raises(ValueError, match="missing columns"):
        validate_whas500_frame(frame.drop(columns="duration"))
    invalid = frame.copy()
    invalid.loc[0, "event"] = 2
    with pytest.raises(ValueError, match="binary"):
        validate_whas500_frame(invalid)
    invalid = frame.copy()
    invalid.loc[0, "duration"] = 0
    with pytest.raises(ValueError, match="positive"):
        validate_whas500_frame(invalid)
    invalid = frame.copy()
    invalid.loc[1, "patient_id"] = invalid.loc[0, "patient_id"]
    with pytest.raises(ValueError, match="unique"):
        validate_whas500_frame(invalid)
    with pytest.raises(FileExistsError):
        write_whas500_csv(root, frame[list(FEATURE_NAMES)], frame.duration, frame.event)


class _Patient:
    """Minimal patient-shaped fixture for task edge cases (no dataset I/O)."""

    patient_id = "synthetic"

    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows

    def get_events(self, event_type: str) -> list[dict]:
        assert event_type == "whas500"
        return self.rows


def test_task_feature_selection_and_censoring() -> None:
    """The outcome stays in its own schema and feature order is configurable."""
    task = WHAS500SurvivalPrediction(("hr", "age"))
    sample = task(_Patient([dict(hr=82, age=65, duration=28, event=0)]))[0]
    assert sample == dict(patient_id="synthetic", features=[82.0, 65.0],
                          duration=[28.0], event=[0.0])
    assert task(_Patient([])) == []
    with pytest.raises(ValueError, match="multiple"):
        task(_Patient([{}, {}]))
    with pytest.raises(ValueError, match="labels"):
        task(_Patient([dict(hr=82, age=65, duration=28, event=2)]))
    with pytest.raises(ValueError, match="outcome-valued"):
        WHAS500SurvivalPrediction(("age", "duration"))
    with pytest.raises(ValueError, match="duplicates"):
        WHAS500SurvivalPrediction(("age", "age"))
