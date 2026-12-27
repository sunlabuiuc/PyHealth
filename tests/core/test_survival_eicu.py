"""Tests of the TrajSurv survival task on eICU, on synthetic patients."""

import unittest

import polars as pl

from pyhealth.data import Patient
from pyhealth.tasks.survival_eicu import InHospitalSurvivalEICU


def stay(stay_id, hospital_stay=1, admit=-60, los=48, end=100, status="Alive"):
    """One row of the patient table; times in hours since ICU admission."""
    return {
        "event_type": "patient",
        "timestamp": None,
        "patient/patientunitstayid": str(stay_id),
        "patient/patienthealthsystemstayid": str(hospital_stay),
        "patient/hospitalid": "7",
        "patient/gender": "Female",
        "patient/age": "> 89",
        "patient/admissionheight": "160",
        "patient/admissionweight": "60",
        "patient/hospitaladmitoffset": str(admit),
        "patient/hospitaldischargeoffset": str(end * 60),
        "patient/hospitaldischargestatus": status,
        "patient/unitdischargeoffset": str(los * 60),
        "patient/unitdischargestatus": "Alive",
    }


def heart_rate(stay_id, hour, value):
    return {
        "event_type": "vitalperiodic",
        "timestamp": None,
        "vitalperiodic/patientunitstayid": str(stay_id),
        "vitalperiodic/observationoffset": str(hour * 60 + 5),
        "vitalperiodic/heartrate": str(value),
        **{
            f"vitalperiodic/{name}": None
            for name in (
                "temperature", "sao2", "respiration", "systemicsystolic",
                "systemicdiastolic", "systemicmean",
            )
        },
    }


def run(stays, task=None):
    rows = list(stays)
    for s in stays:
        stay_id = s["patient/patientunitstayid"]
        rows += [heart_rate(stay_id, hour, 80 + hour) for hour in range(0, 48, 4)]
    frame = pl.DataFrame(rows, infer_schema_length=None).with_columns(
        pl.col("timestamp").cast(pl.Datetime)
    )
    return (task or InHospitalSurvivalEICU())(Patient("p", frame))


class TestInHospitalSurvivalEICU(unittest.TestCase):
    def test_death_and_censoring(self):
        (death,) = run([stay(1, end=84, status="Expired")])
        self.assertEqual((death["duration"], death["event"]), ([2.0], [1.0]))
        hours = InHospitalSurvivalEICU(time_unit="hours")
        (alive,) = run([stay(1, end=84)], hours)
        self.assertEqual((alive["duration"], alive["event"]), ([48.0], [0.0]))

    def test_inputs_stop_at_the_end_of_the_window(self):
        (sample,) = run([stay(1)])
        self.assertEqual(sample["dynamic"]["values"].shape, (36, 48))
        self.assertEqual(sample["static"], [90.0, 0.0, 160.0, 60.0])
        heart = InHospitalSurvivalEICU.DYNAMIC_FEATURES.index("hr")
        self.assertEqual(sample["summary"][heart], 80 + 32)

    def test_exclusions(self):
        self.assertEqual(run([stay(1, los=30)]), [])
        self.assertEqual(run([stay(1, status=None)]), [])

    def test_first_stay_of_each_hospital_admission(self):
        later = stay(1, admit=-6000)
        first = stay(2, admit=-60)
        other = stay(3, hospital_stay=2)
        self.assertEqual([s["stay_id"] for s in run([later, first, other])], [2, 3])


if __name__ == "__main__":
    unittest.main()
