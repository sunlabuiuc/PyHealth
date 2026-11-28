# Authors:
#   Sushmit Mallik (smallik3@gatech.edu)
#   Joyeeta Sharma (jsharma66@gatech.edu)

"""Tests for SimGlucoseDataset using synthetic patient parameters."""

import tempfile
import unittest
from pathlib import Path
from typing import Any

import pandas as pd

from pyhealth.datasets import SimGlucoseDataset, simglucose_data

# Synthetic patient data
PATIENT_IDS = ["adult#001", "adolescent#001", "child#001"]

PHYSIOLOGY_DATA = {
    "name": PATIENT_IDS,
    "i": [1, 2, 3],
    "x0_ 1": [1.0, 1.0, 1.0],
    "x0_ 2": [1.0, 1.0, 1.0],
    "x0_ 3": [1.0, 1.0, 1.0],
    "x0_ 4": [1.0, 1.0, 1.0],
    "x0_ 5": [1.0, 1.0, 1.0],
    "x0_ 6": [1.0, 1.0, 1.0],
    "x0_ 7": [1.0, 1.0, 1.0],
    "x0_ 8": [1.0, 1.0, 1.0],
    "x0_ 9": [1.0, 1.0, 1.0],
    "x0_10": [1.0, 1.0, 1.0],
    "x0_11": [1.0, 1.0, 1.0],
    "x0_12": [1.0, 1.0, 1.0],
    "x0_13": [1.0, 1.0, 1.0],
    "bw": [70.0, 50.0, 25.0],
    "egpb": [1.0, 1.0, 1.0],
    "gb": [1.0, 1.0, 1.0],
    "ib": [1.0, 1.0, 1.0],
    "kabs": [1.0, 1.0, 1.0],
    "kmax": [1.0, 1.0, 1.0],
    "kmin": [1.0, 1.0, 1.0],
    "b": [1.0, 1.0, 1.0],
    "d": [1.0, 1.0, 1.0],
    "vg": [1.0, 1.0, 1.0],
    "vi": [1.0, 1.0, 1.0],
    "ipb": [1.0, 1.0, 1.0],
    "vmx": [1.0, 1.0, 1.0],
    "km0": [1.0, 1.0, 1.0],
    "k2": [1.0, 1.0, 1.0],
    "k1": [1.0, 1.0, 1.0],
    "p2u": [1.0, 1.0, 1.0],
    "m1": [1.0, 1.0, 1.0],
    "m5": [1.0, 1.0, 1.0],
    "cl": [1.0, 1.0, 1.0],
    "heb": [1.0, 1.0, 1.0],
    "m2": [1.0, 1.0, 1.0],
    "m4": [1.0, 1.0, 1.0],
    "m30": [1.0, 1.0, 1.0],
    "ilb": [1.0, 1.0, 1.0],
    "ki": [1.0, 1.0, 1.0],
    "kp2": [1.0, 1.0, 1.0],
    "kp3": [1.0, 1.0, 1.0],
    "f": [1.0, 1.0, 1.0],
    "gpb": [1.0, 1.0, 1.0],
    "ke1": [1.0, 1.0, 1.0],
    "ke2": [1.0, 1.0, 1.0],
    "fsnc": [1.0, 1.0, 1.0],
    "gtb": [1.0, 1.0, 1.0],
    "vm0": [1.0, 1.0, 1.0],
    "rdb": [1.0, 1.0, 1.0],
    "pcrb": [1.0, 1.0, 1.0],
    "kd": [1.0, 1.0, 1.0],
    "ksc": [1.0, 1.0, 1.0],
    "ka1": [1.0, 1.0, 1.0],
    "ka2": [1.0, 1.0, 1.0],
    "dosekempt": [1.0, 1.0, 1.0],
    "u2ss": [1.8, 1.5, 1.2],
    "isc1ss": [1.0, 1.0, 1.0],
    "isc2ss": [1.0, 1.0, 1.0],
    "kp1": [1.0, 1.0, 1.0],
    "patient_history": ["synthetic", "synthetic", "synthetic"],
}

QUEST2_DATA = {
    "name": PATIENT_IDS,
    "CR": [10.0, 15.0, 20.0],
    "CF": [35.0, 45.0, 60.0],
    "Age": [35, 15, 8],
    "TDI": [50.0, 35.0, 20.0],
}

PID_DATA = {
    "name": PATIENT_IDS,
    "setpoint": [140.0, 140.0, 140.0],
    "kp": [-0.0001, -0.0001, -0.0001],
    "ki": [-0.000001, -0.000001, -0.000001],
    "kd": [-0.001, -0.001, -0.001],
}


def create_synthetic_data(root: Path) -> None:
    """Create three synthetic patient parameter tables."""
    root.mkdir(parents=True, exist_ok=True)

    # Physiological parameters
    physiology = pd.DataFrame(PHYSIOLOGY_DATA)

    # Basal-bolus controller parameters
    quest2 = pd.DataFrame(QUEST2_DATA)

    # PID controller parameters
    pid_params = pd.DataFrame(PID_DATA)

    # Save synthetic CSV files
    physiology.to_csv(root / "vpatient_params.csv", index=False)
    quest2.to_csv(root / "Quest2.csv", index=False)
    pid_params.to_csv(root / "pid_params.csv", index=False)


class TestSimGlucoseDataset(unittest.TestCase):
    """Test dataset loading with synthetic virtual patients."""

    def setUp(self) -> None:
        """Create temporary data and cache directories."""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.root = Path(self.temp_dir.name) / "params"
        self.cache = Path(self.temp_dir.name) / "cache"

        create_synthetic_data(self.root)

    def _dataset(self, **kwargs: Any) -> SimGlucoseDataset:
        """Initialize the dataset with an isolated cache."""
        return SimGlucoseDataset(
            root=str(self.root),
            cache_dir=str(self.cache),
            **kwargs,
        )

    def test_patient_loading(self) -> None:
        """Verify that all synthetic patients are loaded."""
        dataset = self._dataset()

        self.assertEqual(
            sorted(dataset.unique_patient_ids),
            sorted(PATIENT_IDS),
        )

        for patient in PATIENT_IDS:
            patient = dataset.get_patient("adult#001")
            self.assertEqual(patient.patient_id, "adult#001")

    def test_patient_events(self) -> None:
        """Verify that each patient has all three event types."""
        dataset = self._dataset()

        for patient_id in PATIENT_IDS:
            patient = dataset.get_patient(patient_id)

            for event_type in ["simglucose", "quest2", "pid_params"]:
                events = patient.get_events(event_type=event_type)
                self.assertEqual(len(events), 1)

    def test_physiological_parameters(self) -> None:
        """Verify physiological attributes and their values."""
        dataset = self._dataset()

        for i, patient_id in enumerate(PATIENT_IDS):
            patient = dataset.get_patient(patient_id)
            event = patient.get_events(event_type="simglucose")[0]

            for column in PHYSIOLOGY_DATA:
                if column == "name":
                    continue

                self.assertIn(column, event.attr_dict)

                expected = PHYSIOLOGY_DATA[column][i]
                actual = event.attr_dict[column]

                if isinstance(expected, str):
                    self.assertEqual(actual, expected)
                else:
                    self.assertAlmostEqual(float(actual), expected)

    def test_controller_parameters(self) -> None:
        """Verify basal-bolus and PID controller parameters."""
        dataset = self._dataset()

        for i, patient_id in enumerate(PATIENT_IDS):
            patient = dataset.get_patient(patient_id)

            quest2 = patient.get_events(event_type="quest2")[0]
            pid = patient.get_events(event_type="pid_params")[0]

            # Verify basal-bolus controller parameters
            for column in QUEST2_DATA:
                if column == "name":
                    continue

                self.assertIn(column.lower(), quest2.attr_dict)

                expected = QUEST2_DATA[column][i]
                actual = quest2.attr_dict[column.lower()]

                self.assertAlmostEqual(float(actual), expected)

            # Verify PID controller parameters
            for column in PID_DATA:
                if column == "name":
                    continue

                self.assertIn(column.lower(), pid.attr_dict)

                expected = PID_DATA[column][i]
                actual = pid.attr_dict[column.lower()]

                self.assertAlmostEqual(float(actual), expected)

    def test_custom_config(self) -> None:
        """Verify that the dataset accepts a custom YAML configuration."""
        default_config = (
            Path(simglucose_data.__file__).parent / "configs" / "simglucose.yaml"
        )

        custom_config = Path(self.temp_dir.name) / "custom.yaml"

        content = default_config.read_text(encoding="utf-8")
        content = content.replace("Quest2.csv", "custom_quest2.csv")
        custom_config.write_text(content, encoding="utf-8")

        (self.root / "Quest2.csv").rename(self.root / "custom_quest2.csv")

        dataset = self._dataset(config_path=custom_config)

        self.assertEqual(
            sorted(dataset.unique_patient_ids),
            sorted(PATIENT_IDS),
        )

        for patient_id in PATIENT_IDS:
            patient = dataset.get_patient(patient_id)
            events = patient.get_events(event_type="quest2")
            self.assertEqual(len(events), 1)


if __name__ == "__main__":
    unittest.main()
