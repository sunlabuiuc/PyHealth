"""Sleep/wake adaptation of the existing PyHealth SleepEDFDataset.

Authors: Xiangwen Wang (xw120@illinois.edu), Qichang Liu (qichang4@illinois.edu).
Model paper: Contrastive Pretraining for Stress Detection with Multimodal
Wearable Sensor Data and Surveys (Yang, Yu, and Sano, CHIL 2025).
https://proceedings.mlr.press/v287/yang25a.html
Data: https://physionet.org/content/sleep-edfx/1.0.0/

This is a supervised portability check, not stress detection or a reproduction
of the model paper's results. Only EEG/EOG signals, age and sex enter inputs.
"""

from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from pyhealth.tasks import BaseTask

CHANNELS = ["EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal"]


def window_features(signal: np.ndarray) -> np.ndarray:
    """Convert a 30-second, 100-Hz, three-channel window in volts to 24 bins.

    Args:
        signal: Three channels by 3000 samples in volts.

    Returns:
        Log-one-plus RMS amplitude in microvolts for each 1.25-second bin.

    Raises:
        ValueError: If shape or values are invalid.
    """
    signal = np.asarray(signal, dtype=float)
    if signal.shape != (3, 3000) or not np.isfinite(signal).all():
        raise ValueError("Expected finite SleepEDF signal with shape (3, 3000)")
    bins = (signal * 1e6).reshape(3, 24, 125)
    return np.log1p(np.sqrt(np.mean(bins**2, axis=-1))).astype("float32")


class SleepWakeWindows(BaseTask):
    """Binary awake prediction using SleepEDFDataset's native patient events.

    At most max_windows evenly spaced valid windows per recording are retained,
    selected without using their labels. Unknown/movement annotations are omitted.
    This adapter stays in examples; it is not another contributed dataset.

    Args:
        max_windows: Maximum windows per recording (default 256).
        synthetic: Read explicit tiny NPZ fixtures instead of real EDF files.

    Examples:
        >>> task = SleepWakeWindows(max_windows=256)
        >>> task.output_schema
        {'awake': 'binary'}
    """

    task_name = "SleepWakeWindows"
    input_schema: ClassVar[dict[str, str]] = {
        "sensors": "tensor",
        "context": "tensor",
    }
    output_schema: ClassVar[dict[str, str]] = {"awake": "binary"}

    def __init__(self, max_windows: int = 256, synthetic: bool = False) -> None:
        if max_windows < 2:
            raise ValueError("max_windows must be at least 2")
        self.max_windows = max_windows
        self.synthetic = synthetic
        super().__init__()

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Construct model samples from one patient's recording events."""
        rows = []
        for event in patient.get_events():
            if self.synthetic:
                fixture = np.load(event.signal_file, allow_pickle=False)
                features, labels = fixture["sensors"], fixture["awake"]
            else:
                import mne

                with mne.io.read_raw_edf(
                    event.signal_file, preload=False, verbose="error"
                ) as raw:
                    if raw.info["sfreq"] != 100:
                        raise ValueError("This example requires 100-Hz SleepEDF data")
                    raw.set_annotations(
                        mne.read_annotations(event.label_file), emit_warning=False
                    )
                    events, _ = mne.events_from_annotations(
                        raw,
                        event_id={
                            "Sleep stage W": 1,
                            "Sleep stage 1": 2,
                            "Sleep stage 2": 3,
                            "Sleep stage 3": 4,
                            "Sleep stage 4": 5,
                            "Sleep stage R": 6,
                        },
                        chunk_duration=30,
                        verbose="error",
                    )
                    if not len(events):
                        raise ValueError("No valid scored 30-second windows")
                    keep = np.linspace(
                        0,
                        len(events) - 1,
                        min(len(events), self.max_windows),
                        dtype=int,
                    )
                    chosen = events[keep]
                    features = np.stack(
                        [
                            window_features(
                                raw.get_data(
                                    picks=CHANNELS,
                                    start=int(start - raw.first_samp),
                                    stop=int(start - raw.first_samp + 3000),
                                )
                            )
                            for start in chosen[:, 0]
                        ]
                    )
                    labels = (chosen[:, 2] == 1).astype(int)
            for index, (sensor, label) in enumerate(zip(features, labels)):
                rows.append(
                    {
                        "patient_id": str(patient.patient_id),
                        "window": index,
                        "sensors": sensor,
                        "context": np.array([float(event.age), float(event.sex)]),
                        "awake": int(label),
                    }
                )
        return rows


def synthetic_sleepedf(root: Path) -> None:
    """Create four small artificial records in the native SleepEDF metadata schema."""
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261128)
    metadata = []
    for pid in range(4):
        labels = np.arange(16) % 2
        features = rng.normal(size=(16, 3, 24)).astype("float32")
        features[:, 0] += labels[:, None]
        path = (root / f"person{pid}.npz").resolve()
        np.savez(path, sensors=features, awake=labels)
        metadata.append(
            {
                "subject": pid,
                "night": 1,
                "age": 25 + pid * 5,
                "sex": 1 + pid % 2,
                "lights_off": "22:00:00",
                "signal_file": str(path),
                "label_file": str(path),
            }
        )
    pd.DataFrame(metadata).to_csv(root / "sleepedf-cassette-pyhealth.csv", index=False)
