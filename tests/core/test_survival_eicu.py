"""Tests of the TrajSurv survival task on eICU, on synthetic patients."""

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl
import torch
import yaml

from pyhealth.data import Patient
from pyhealth.datasets import create_sample_dataset, eicu, eICUDataset, get_dataloader
from pyhealth.models import SurvivalMDN, TrajSurv
from pyhealth.tasks import InHospitalSurvivalEICU

VITALS = (
    "temperature", "sao2", "heartrate", "respiration", "systemicsystolic",
    "systemicdiastolic", "systemicmean",
)
# 19 labs: with 1 heart rate and 3 static values an hour has 23 observations.
LABS = {
    "glucose": 100, "Hct": 30, "potassium": 4, "sodium": 140, "chloride": 100,
    "Hgb": 10, "creatinine": 1, "BUN": 20, "bicarbonate": 24, "anion gap": 10,
    "platelets x 1000": 200, "WBC x 1000": 9, "MCHC": 33, "RBC": 4, "MCH": 30,
    "MCV": 90, "RDW": 14, "MPV": 10, "phosphate": 3,
}


def stay(stay_id, hospital_stay=1, admitted=2, los=48, end=100, status="Alive"):
    """A patient row. ``admitted`` (to the ICU) and ``end`` (of the hospital
    stay) are hours since hospital admission; ``los`` is hours in the ICU."""
    return {
        "event_type": "patient",
        "patient/patientunitstayid": str(stay_id),
        "patient/patienthealthsystemstayid": str(hospital_stay),
        "patient/gender": "Female",
        "patient/age": "> 89",
        "patient/admissionheight": "160",
        "patient/admissionweight": "64",
        "patient/hospitaladmitoffset": str(round(-admitted * 60)),
        "patient/hospitaldischargeoffset": str(round((end - admitted) * 60)),
        "patient/hospitaldischargestatus": status,
        "patient/unitdischargeoffset": str(round(los * 60)),
    }


def lab(stay_id, minute, name, value, unit=None):
    """A lab result ``minute`` minutes after ICU admission."""
    return {
        "event_type": "lab",
        "lab/patientunitstayid": str(stay_id),
        "lab/labresultoffset": str(minute),
        "lab/labname": name,
        "lab/labresult": str(value),
        "lab/labmeasurenameinterface": unit,
    }


def panel(stay_id, minute):
    return [lab(stay_id, minute, name, value) for name, value in LABS.items()]


def vital(stay_id, minute, **values):
    return {
        "event_type": "vitalperiodic",
        "vitalperiodic/patientunitstayid": str(stay_id),
        "vitalperiodic/observationoffset": str(minute),
        **{
            f"vitalperiodic/{name}": None if name not in values else str(values[name])
            for name in VITALS
        },
    }


def run(rows, **options):
    frame = pl.from_dicts(rows, infer_schema_length=None).with_columns(
        pl.lit(None, dtype=pl.Datetime("ms")).alias("timestamp"),
        pl.col("^.+/.+$").cast(pl.String),  # as the dataset gives them
    )
    return InHospitalSurvivalEICU(**options)(Patient("p", frame))


def value(sample, hour, feature):
    row = sample["dynamic"]["time"].index(float(hour))
    column = InHospitalSurvivalEICU.DYNAMIC_FEATURES.index(feature)
    return sample["dynamic"]["values"][row, column]


class TestInHospitalSurvivalEICU(unittest.TestCase):
    def test_death_and_censoring_from_the_last_record(self):
        # The ICU stay starts at hour 2, so minute 480 is hour 10.
        rows = panel(1, 480)
        (death,) = run([stay(1, end=59, status="Expired"), *rows])
        self.assertEqual(death["dynamic"]["time"], [0.0, 10.0])
        self.assertEqual((death["duration"], death["event"]), ([2.0], [1.0]))
        (alive,) = run([stay(1, end=59), *rows], time_unit="hours")
        self.assertEqual((alive["duration"], alive["event"]), ([48.0], [0.0]))
        (alive,) = run(
            [stay(1, end=59), *rows], time_unit="hours", duration_from="window_end"
        )
        self.assertEqual(alive["duration"], [23.0])

    def test_times_are_on_the_hospital_clock(self):
        rows = [
            *panel(1, 33 * 60 + 59),  # hospital hour 35, the last of the window
            vital(1, 33 * 60 + 5, heartrate=70),
            vital(1, 33 * 60 + 10, heartrate=80),
            lab(1, -120, "sodium", 130),  # at hospital admission
            lab(1, -121, "potassium", 5),  # before it
            lab(1, 34 * 60, "sodium", 120),  # the window has ended
        ]
        (sample,) = run([stay(1), *rows], duration_from="window_end")
        self.assertEqual(sample["dynamic"]["time"], [0.0, 35.0])
        self.assertEqual(value(sample, 0, "sodium"), 130)
        self.assertTrue(math.isnan(value(sample, 0, "potassium")))
        self.assertEqual(value(sample, 35, "sodium"), 140)
        self.assertEqual(value(sample, 35, "heart_rate"), 75)  # hourly mean
        summary = dict(
            zip(
                [*InHospitalSurvivalEICU.DYNAMIC_FEATURES, "age", "sex", "bmi"],
                sample["summary"],
            )
        )
        self.assertEqual((summary["sodium"], summary["heart_rate"]), (140, 75))
        self.assertEqual(sample["static"][:2], [90.0, 0.0])
        self.assertAlmostEqual(sample["static"][2], 25.0)
        self.assertEqual(sample["summary"][-3:], sample["static"])

    def test_pools_the_icu_stays_of_a_hospital_stay(self):
        rows = [
            stay(2, admitted=20, los=40),
            stay(1, admitted=1, los=10),
            *panel(1, 4 * 60),  # hospital hour 5
            *panel(2, 4 * 60),  # hospital hour 24
        ]
        (sample,) = run(rows)
        self.assertEqual(sample["stay_id"], 1)
        self.assertEqual(sample["dynamic"]["time"], [0.0, 5.0, 24.0])
        other = [stay(3, hospital_stay=2), *panel(3, 0)]
        samples = run([*rows, *other])
        self.assertEqual([s["hospital_stay_id"] for s in samples], [1, 2])

    def test_icu_origin_uses_the_first_long_icu_stay(self):
        rows = [
            stay(1, admitted=1, los=10),
            stay(2, admitted=50, los=40, end=100),
            *panel(1, 60),
            *panel(2, 60),
            *panel(2, 36 * 60),
        ]
        (sample,) = run(rows, time_origin="icu", time_unit="hours")
        self.assertEqual(sample["stay_id"], 2)
        self.assertEqual(sample["dynamic"]["time"], [0.0, 1.0])
        self.assertEqual(sample["duration"], [48.0])

    def test_exclusions(self):
        rows = panel(1, 480)
        self.assertEqual(len(run([stay(1, end=36.5), *rows])), 1)
        for excluded in (
            stay(1, end=36),
            stay(1, end=30, status="Expired"),
            stay(1, status=None),
            stay(1, status=""),
        ):
            self.assertEqual(run([excluded, *rows]), [])
        # ICU admission in the window: labs exist, but the stay starts late.
        early = panel(1, -30 * 60)
        self.assertEqual(run([stay(1, admitted=36), *early]), [])
        self.assertEqual(len(run([stay(1, admitted=35.5), *early])), 1)

    def test_rows_need_more_than_20_observed_features(self):
        # 3 static values + 17 labs = 20 observed features: not enough.
        rows = panel(1, 480)[:17]
        self.assertEqual(run([stay(1), *rows]), [])
        (sample,) = run([stay(1), *rows, vital(1, 485, heartrate=70)])
        self.assertEqual(sample["dynamic"]["time"], [0.0, 10.0])
        (full,) = run([stay(1), *rows], min_observed_features=None)
        self.assertEqual(full["dynamic"]["time"], [float(h) for h in range(36)])
        self.assertEqual(run([stay(1)], min_observed_features=None), [])

    def test_units_and_implausible_values(self):
        rows = [
            *panel(1, 480),
            lab(1, 480, "calcium", 2.25, "mmol/L"),
            lab(1, 480, "magnesium", 2.43, "mEq/L"),
            lab(1, 480, "FiO2", 90, "mm(Hg)"),
            lab(1, 481, "sodium", 14000),
            lab(1, 480, "pH", "nan"),
        ]
        (sample,) = run([stay(1), *rows])
        self.assertAlmostEqual(value(sample, 10, "calcium_total"), 9.0)
        self.assertAlmostEqual(value(sample, 10, "magnesium"), 2.0)
        self.assertEqual(value(sample, 10, "sodium"), 140)
        for name in ("fio2", "ph"):
            self.assertTrue(math.isnan(value(sample, 10, name)))
        swapped = stay(1) | {
            "patient/admissionheight": "64", "patient/admissionweight": "160",
        }
        (sample,) = run([swapped, *rows])
        self.assertTrue(math.isnan(sample["static"][2]))

    def test_pre_filter(self):
        task = InHospitalSurvivalEICU()
        rows = [stay(1), lab(1, 0, "sodium", 1), lab(1, 0, "unused", 1), vital(1, 0)]
        frame = pl.from_dicts(rows, infer_schema_length=None).lazy()
        kept = task.pre_filter(frame).collect()
        self.assertEqual(
            kept["event_type"].to_list(), ["patient", "lab", "vitalperiodic"]
        )
        with self.assertRaisesRegex(ValueError, "vitalperiodic"):
            task.pre_filter(pl.LazyFrame(rows[:2], infer_schema_length=None))

    def test_rejects_unknown_options(self):
        for options in (
            {"observation_hours": 1}, {"time_unit": "weeks"},
            {"time_origin": "birth"}, {"duration_from": "never"},
            {"min_observed_features": -1},
        ):
            with self.assertRaises(ValueError):
                InHospitalSurvivalEICU(**options)

    def test_trains_trajsurv_and_survival_mdn(self):
        samples = []
        for i in range(4):
            rows = [r for hour in range(i + 1) for r in panel(1, 480 + 180 * hour)]
            (sample,) = run([stay(1, end=50 + i, status=["Alive", "Expired"][i % 2]), *rows])
            samples.append(sample | {"patient_id": f"p{i}"})
        dataset = create_sample_dataset(
            samples=samples,
            input_schema=InHospitalSurvivalEICU.input_schema,
            output_schema=InHospitalSurvivalEICU.output_schema,
            dataset_name="eicu_survival",
        )
        batch = next(iter(get_dataloader(dataset, batch_size=4)))
        torch.manual_seed(0)
        model = TrajSurv(dataset, hidden_dim=8, static_key="static")
        path, lengths = model._path(batch["dynamic"])
        self.assertEqual(lengths.tolist(), [2, 3, 4, 5])
        np.testing.assert_allclose(
            path[2, :4, 0].numpy() * 36, [0, 10, 13, 16], rtol=1e-5
        )
        out = model(**batch)
        self.assertTrue(torch.isfinite(out["loss"]))
        out["loss"].backward()
        self.assertTrue(torch.isfinite(model.initial.weight.grad).all())
        mdn = SurvivalMDN(dataset, feature_key="summary", hidden_dim=8)
        self.assertTrue(torch.isfinite(mdn(**batch)["loss"]))

    def test_through_the_dataset_into_trajsurv(self):
        """CSV files, eICUDataset, set_task and one TrajSurv step."""
        records = {"patient": [], "lab": [], "vitalperiodic": []}
        for i in range(4):
            status = "Expired" if i % 2 else "Alive"
            # The ICU stay starts at hour 2 of the hospital stay.
            rows = [
                stay(10 + i, hospital_stay=100 + i, end=60 + i, status=status),
                *panel(10 + i, 60 * (2 + i)),
                *panel(10 + i, 60 * 18),
                lab(10 + i, 60 * 18, "unused", 1),
                vital(10 + i, 60 * 18 + 5, heartrate=70 + i),
            ]
            for row in rows:
                table = row["event_type"]
                record = {k.split("/")[1]: v for k, v in row.items() if "/" in k}
                if table == "patient":
                    record["uniquepid"] = f"p{i}"
                records[table].append(record)
        config = Path(eicu.__file__).parent / "configs" / "eicu.yaml"
        tables = yaml.safe_load(config.read_text())["tables"]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
            for table, rows in records.items():
                frame = pl.from_dicts(rows, infer_schema_length=None)
                frame.with_columns(
                    pl.lit(None, dtype=pl.String).alias(column)
                    for column in tables[table]["attributes"]
                    if column not in frame.columns
                ).write_csv(Path(root) / tables[table]["file_path"])
            dataset = eICUDataset(
                root=root,
                tables=["lab", "vitalperiodic"],
                cache_dir=f"{root}/cache",
                num_workers=1,
            )
            samples = dataset.set_task(InHospitalSurvivalEICU(), num_workers=1)
            self.assertEqual(len(samples), 4)
            by_stay = {int(s["hospital_stay_id"]): s for s in samples}
            self.assertEqual(sorted(by_stay), [100, 101, 102, 103])
            for i in range(4):  # days from the end of hour 20 to end=60 + i
                sample = by_stay[100 + i]
                self.assertAlmostEqual(
                    sample["duration"].item(), (60 + i - 21) / 24, places=5
                )
                self.assertEqual(sample["event"].item(), i % 2)
            batch = next(iter(get_dataloader(samples, batch_size=4)))
            model = TrajSurv(samples, hidden_dim=8, static_key="static")
            path, _ = model._path(batch["dynamic"])
            hours = sorted(tuple(h) for h in (path[..., 0] * 36).round().tolist())
            self.assertEqual(hours, [(0.0, 4.0 + i, 20.0) for i in range(4)])
            out = model(**batch)
            out["loss"].backward()
            self.assertTrue(torch.isfinite(model.initial.weight.grad).all())


if __name__ == "__main__":
    unittest.main()
