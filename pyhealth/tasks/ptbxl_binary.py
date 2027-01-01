"""
PyHealth tasks for PTB-XL binary ECG diagnosis.

Dataset link:
    https://physionet.org/content/ptb-xl/1.0.3/

Dataset paper: (please cite if you use this dataset)
    Patrick Wagner, Nils Strodthoff, Ralf-Dieter Bousseljot, Dieter Kreiseler,
    Fatima I. Lunze, Wojciech Samek, and Tobias Schaeffter. "PTB-XL, a large
    publicly available electrocardiography dataset." Scientific Data 7, 154
    (2020).

Dataset paper link:
    https://www.nature.com/articles/s41597-020-0495-6

Authors:
    ml182, xiaow8, lokesh

Description:
  Implements a configurable binary ECG classification task for the PTB-XL dataset. 
  The task predicts whether a specified SCP diagnostic code is present in a 12-lead ECG recording. 
  It supports optional baseline wander removal and per-record signal standardization, allowing users to 
  evaluate the effects of different preprocessing configurations on classification performance.
"""
import numpy as np
from typing import Dict, List, Any, ClassVar
from pyhealth.data import Patient
from pyhealth.tasks.base_task import BaseTask


class PTBXLBinary(BaseTask):
    """Binary classification task for the PTB-XL ECG dataset.

    Predicts whether a SCP diagnostic code is present in a ECG recording.
    Supports baseline-wander removal as well as per-record standardization.

    Attributes:
        target_class: SCP code to be used as the positive label.
        remove_baseline: If True, then apply a high-pass filter to remove baseline-wander.
        standardize: Standardization mode; set as "record" or None.

    Example:
        >>> from pyhealth.tasks.ptbxl_binary import PTBXLBinary
        >>> task = PTBXLBinary(target_class="IMI", remove_baseline=True,
        ...                    standardize="record")
        >>> samples = dataset.set_task(task)
    """

    task_name: str = "PTBXLBinary"

    input_schema: ClassVar[dict[str, str]] = {
        "signal": "tensor"
    }

    output_schema: ClassVar[dict[str, str]] = {
        "labels": "binary"
    }

    def __init__(
        self,
        target_class: str = "IMI",
        remove_baseline: bool = False,
        standardize: str | None = None
    ):
        """Initialize the task.

        Args:
            target_class: SCP code to be used as the positive label.
            remove_baseline: Whether to remove baseline wander.
            standardize: set as "record" or None.
        """

        super().__init__()

        self.target_class = target_class
        self.remove_baseline = remove_baseline
        self.standardize = standardize

    def __call__(self, patient: Patient) -> List[Dict[str, Any]]:
        """Generate one sample per ECG record for a patient.

        Args:
            patient: A patient from the dataset.

        Returns:
            A list of samples with keys "patient_id", "strat_fold", "signal", and "labels".
        """
        
        from pyhealth.datasets.ptbxl import parse_scp_codes

        samples = []
        for event in patient.get_events(event_type="records"):
            codes = parse_scp_codes(event.scp_codes)
            labels = int(self.target_class in codes)
            sampling_rate = int(event.sampling_rate)
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "strat_fold": int(float(event.strat_fold)),
                    "signal": self._prepare_signal(
                        event.signal_file,
                        sampling_rate
                    ),
                    "labels": labels,
                }
            )

        return samples

    def _prepare_signal(
        self,
        signal_file: str,
        sampling_rate: int
    ) -> np.ndarray:
        """Load and preprocess a single ECG signal.

        Pads or truncates to 10 seconds, then optionally removes baseline wander and standardizes.

        Args:
            signal_file: Record's signal file path.
            sampling_rate: Sampling rate of the recording.

        Returns:
            The processed signal as a float32 array of shape.
        """

        from pyhealth.datasets.ptbxl import load_ptbxl_record

        signal = load_ptbxl_record(signal_file)
        length = 10 * sampling_rate
        if signal.shape[1] < length:
            signal = np.pad(
                signal,
                ((0, 0), (0, length - signal.shape[1]))
            )
        signal = signal[:, :length]
        if self.remove_baseline:
            from scipy.signal import butter, filtfilt
            b, a = butter(1,0.5 / (sampling_rate / 2),btype="high")
            signal = filtfilt(b, a, signal, axis=1)
        if self.standardize == "record":
            mean = signal.mean(axis=1, keepdims=True)
            std = signal.std(axis=1, keepdims=True)
            signal = (signal - mean) / (std + 1e-6)
        return np.ascontiguousarray(
            signal,
            dtype=np.float32
        )