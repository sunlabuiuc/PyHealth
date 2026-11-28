"""Activity classification from one body-worn motion sensor (UCI DSA).

Contributors: Yang Li (yangl32)
Paper: Zhang et al., "Daily Physical Activity Monitoring: Adaptive Learning
    from Multi-source Motion Sensor Data", CHIL 2024 (PMLR 248:39-54).
    https://proceedings.mlr.press/v248/zhang24a.html

The task turns each 5-second DSA segment into a sample whose input is the
signal of one *target* sensor (e.g. the left-arm unit a person would wear at
home) and whose label is one of the 19 activities. Optionally, the signals of
the other sensors recorded at the same moment are attached as paired source
domains, which :class:`~pyhealth.models.IPDTransfer` uses for transfer learning.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from .base_task import BaseTask

DSA_SENSORS: tuple[str, ...] = (
    "torso",
    "right_arm",
    "left_arm",
    "right_leg",
    "left_leg",
)
"""The five sensor units, in the column order of the DSA segment files."""

DSA_MODALITIES: tuple[str, ...] = ("acc", "gyro", "mag")
"""The three tri-axial modalities of each unit, in column order."""

DSA_ACTIVITIES: tuple[str, ...] = (
    "sitting",
    "standing",
    "lying_on_back",
    "lying_on_right_side",
    "ascending_stairs",
    "descending_stairs",
    "standing_in_elevator",
    "moving_in_elevator",
    "walking_in_parking_lot",
    "walking_on_treadmill_flat",
    "walking_on_treadmill_inclined",
    "running_on_treadmill",
    "exercising_on_stepper",
    "exercising_on_cross_trainer",
    "cycling_horizontal",
    "cycling_vertical",
    "rowing",
    "jumping",
    "playing_basketball",
)
"""Activity names; activity ``aNN`` of the dataset is ``DSA_ACTIVITIES[NN - 1]``."""

DSA_SEGMENT_SHAPE: tuple[int, int] = (125, 45)
"""Rows (5 s at 25 Hz) and columns (5 units x 9 channels) of a segment file."""


def activity_name(activity_id: int) -> str:
    """Returns the activity name for a 1-based DSA activity id.

    Args:
        activity_id: Activity number from the ``aNN`` folder name (1-19).

    Returns:
        The snake_case activity name.

    Raises:
        ValueError: If ``activity_id`` is outside 1-19.

    Examples:
        >>> activity_name(1)
        'sitting'
        >>> activity_name(12)
        'running_on_treadmill'
    """
    if not 1 <= int(activity_id) <= len(DSA_ACTIVITIES):
        raise ValueError(
            f"DSA activity id must be in 1..{len(DSA_ACTIVITIES)}, got {activity_id}"
        )
    return DSA_ACTIVITIES[int(activity_id) - 1]


def channel_indices(sensor: str, modalities: Sequence[str] = DSA_MODALITIES) -> list[int]:
    """Returns the column indices of one sensor's selected modalities.

    Each unit occupies 9 consecutive columns: x/y/z accelerometer, x/y/z
    gyroscope, x/y/z magnetometer.

    Args:
        sensor: One of :data:`DSA_SENSORS`.
        modalities: Subset of :data:`DSA_MODALITIES`, kept in canonical order.

    Returns:
        Column indices into a ``(125, 45)`` segment array.

    Raises:
        ValueError: If the sensor or a modality is unknown, or no modality is
            given.

    Examples:
        >>> channel_indices("torso", ["acc"])
        [0, 1, 2]
        >>> channel_indices("left_arm", ["gyro", "mag"])
        [21, 22, 23, 24, 25, 26]
    """
    if sensor not in DSA_SENSORS:
        raise ValueError(f"Unknown DSA sensor {sensor!r}; choose from {DSA_SENSORS}")
    unknown = [m for m in modalities if m not in DSA_MODALITIES]
    if unknown:
        raise ValueError(
            f"Unknown DSA modalities {unknown}; choose from {DSA_MODALITIES}"
        )
    if not modalities:
        raise ValueError("At least one modality is required.")
    base = DSA_SENSORS.index(sensor) * 9
    return [
        base + DSA_MODALITIES.index(m) * 3 + axis
        for m in DSA_MODALITIES
        if m in modalities
        for axis in range(3)
    ]


def load_segment(signal_file: str) -> np.ndarray:
    """Loads one DSA segment file.

    Args:
        signal_file: Path to an ``sNN.txt`` file (comma-separated numbers).

    Returns:
        Array of shape ``(125, 45)`` and dtype float32.

    Raises:
        ValueError: If the file does not have the expected shape.

    Examples:
        >>> import os, tempfile
        >>> path = os.path.join(tempfile.mkdtemp(), "s01.txt")
        >>> np.savetxt(path, np.zeros((125, 45)), delimiter=",")
        >>> load_segment(path).shape
        (125, 45)
    """
    data = np.loadtxt(signal_file, delimiter=",", dtype=np.float32, ndmin=2)
    if data.shape != DSA_SEGMENT_SHAPE:
        raise ValueError(
            f"{signal_file}: expected shape {DSA_SEGMENT_SHAPE}, got {data.shape}"
        )
    return data


class DSAActivityClassification(BaseTask):
    """Classifies the activity of a 5-second segment from one target sensor.

    Works with :class:`~pyhealth.datasets.DSADataset`. Each segment of each
    subject becomes one sample:

    - ``signal``: float tensor ``(125, C)`` of the target sensor, time first,
      where ``C = 3 * len(modalities)``.
    - ``source_signal`` (only when ``source_sensors`` is not empty): float
      tensor ``(Q, 125, C)`` with the same channels of the ``Q`` source sensors
      at the same moment. Sample ``n`` of every domain is therefore a *pair*
      in the sense of the paper (same subject, activity and time).
    - ``label``: the activity name, encoded by the multiclass processor.

    Signals are left in their physical units; normalise them in the model
    (``IPDTransfer`` uses an input batch norm) or by passing a processor with
    ``normalization="zscore"`` to ``set_task``.

    Args:
        target_sensor: The sensor the deployed model will see. Default
            ``"left_arm"``.
        source_sensors: Sensors attached as paired source domains. ``None``
            (default) attaches no sources; ``"others"`` attaches every sensor
            except the target.
        modalities: Modalities to keep for every sensor, a subset of
            ``("acc", "gyro", "mag")``. Default all three (9 channels).

    Raises:
        ValueError: If a sensor or modality is unknown, or the target is also a
            source.

    Examples:
        >>> task = DSAActivityClassification(target_sensor="right_leg")
        >>> task.input_schema
        {'signal': 'tensor'}
        >>> task = DSAActivityClassification(source_sensors="others")
        >>> task.source_sensors
        ['torso', 'right_arm', 'right_leg', 'left_leg']
        >>> sorted(task.input_schema)
        ['signal', 'source_signal']
    """

    task_name: str = "DSAActivityClassification"
    # Set per instance in __init__: the schema depends on source_sensors.
    input_schema: dict[str, str]
    output_schema: dict[str, str]

    def __init__(
        self,
        target_sensor: str = "left_arm",
        source_sensors: Sequence[str] | str | None = None,
        modalities: Sequence[str] = DSA_MODALITIES,
    ) -> None:
        if source_sensors == "others":
            source_sensors = [s for s in DSA_SENSORS if s != target_sensor]
        sources = list(source_sensors or [])
        if target_sensor in sources:
            raise ValueError("target_sensor must not also be a source sensor.")
        self.target_sensor = target_sensor
        self.source_sensors = sources
        self.modalities = [m for m in DSA_MODALITIES if m in modalities]
        # Validates every sensor and modality name.
        self._target_cols = channel_indices(target_sensor, modalities)
        self._source_cols = [channel_indices(s, modalities) for s in sources]
        self.input_schema = {"signal": "tensor"}
        if sources:
            self.input_schema["source_signal"] = "tensor"
        self.output_schema = {"label": "multiclass"}
        super().__init__()

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Builds one sample per segment of a subject.

        Args:
            patient: A :class:`~pyhealth.data.Patient` from ``DSADataset`` whose
                ``segments`` events carry ``signal_file`` and ``activity``.

        Returns:
            Sample dicts with ``patient_id``, ``record_id``, ``signal``,
            ``label`` and, if sources are configured, ``source_signal``.
            Segments whose file cannot be parsed are skipped.
        """
        samples: list[dict[str, Any]] = []
        for event in patient.get_events(event_type="segments"):
            try:
                data = load_segment(event.signal_file)
            except (OSError, ValueError):
                continue
            sample: dict[str, Any] = {
                "patient_id": patient.patient_id,
                "record_id": event.record_id,
                "signal": torch.from_numpy(data[:, self._target_cols].copy()),
                "label": str(event.activity),
            }
            if self._source_cols:
                sample["source_signal"] = torch.from_numpy(
                    np.stack([data[:, cols] for cols in self._source_cols])
                )
            samples.append(sample)
        return samples
