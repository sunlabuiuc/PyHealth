"""Tests of the TrajSurv survival task on MIMIC-III, on synthetic patients."""

import math
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import torch

from pyhealth.data import Patient
from pyhealth.datasets import MIMIC3Dataset, get_dataloader
from pyhealth.models import TrajSurv
from pyhealth.tasks import InHospitalSurvivalMIMIC3

T0 = datetime(2150, 1, 1, 8, 0, 0)
# 20 labs: with age and sex an hour has 22 observations.
LABS = {
    50931: 100, 51221: 30, 50971: 4, 50983: 140, 50902: 100, 51222: 10, 50912: 1,
    51006: 20, 50882: 24, 50868: 10, 51265: 200, 50960: 2, 51301: 9, 51249: 33,
    51279: 4, 51248: 30, 51250: 90, 51277: 14, 50970: 3, 50893: 9,
}


def at(hours):
    return T0 + timedelta(hours=hours)


def event(table, time, **attributes):
    row = {"event_type": table, "timestamp": time}
    for key, value in attributes.items():
        if isinstance(value, datetime):
            value = value.strftime("%Y-%m-%d %H:%M:%S")
        row[f"{table}/{key}"] = None if value is None else str(value)
    return row


def admission(end=100, death=None, hadm_id=1, kind="EMERGENCY", start=0):
    return event(
        "admissions", at(start), hadm_id=hadm_id, admission_type=kind,
        dischtime=at(end), deathtime=None if death is None else at(death),
    )


def icu(start=2, end=60, stay_id=10, hadm_id=1, source="metavision"):
    return event(
        "icustays", at(start), hadm_id=hadm_id, icustay_id=stay_id,
        dbsource=source, outtime=at(end),
    )


def lab(hour, itemid, value, hadm_id=1):
    return event("labevents", at(hour), hadm_id=hadm_id, itemid=itemid, valuenum=value)


def chart(hour, itemid, value):
    return event("chartevents", at(hour), hadm_id=1, itemid=itemid, valuenum=value)


def panel(hour, hadm_id=1):
    return [lab(hour, itemid, value, hadm_id) for itemid, value in LABS.items()]


def person(dob=None):
    dob = dob or datetime(2089, 6, 1)
    return event("patients", None, gender="M", dob=dob)


def run(rows, dob=None, **options):
    frame = pl.from_dicts([person(dob), *rows], infer_schema_length=None)
    frame = frame.with_columns(
        pl.col("timestamp").cast(pl.Datetime("ms")),
        pl.col("^.+/.+$").cast(pl.String),  # as the dataset gives them
    )
    return InHospitalSurvivalMIMIC3(**options)(Patient("p", frame))


def value(sample, hour, feature):
    row = sample["dynamic"]["time"].index(float(hour))
    column = InHospitalSurvivalMIMIC3.DYNAMIC_FEATURES.index(feature)
    return sample["dynamic"]["values"][row, column]


class TestInHospitalSurvivalMIMIC3(unittest.TestCase):
    def test_death_and_censoring_from_the_last_record(self):
        rows = [icu(), *panel(10.5)]
        (death,) = run([admission(end=80, death=59), *rows])
        self.assertEqual(death["dynamic"]["time"], [0.0, 10.0])
        self.assertEqual((death["duration"], death["event"]), ([2.0], [1.0]))
        (alive,) = run([admission(end=59), *rows], time_unit="hours")
        self.assertEqual((alive["duration"], alive["event"]), ([48.0], [0.0]))
        self.assertEqual((alive["stay_id"], alive["hospital_stay_id"]), (10, 1))

    def test_window_boundaries(self):
        rows = [
            admission(),
            icu(),
            lab(0, 50983, 130),
            lab(-0.01, 50971, 5),
            *panel(35.99),
            lab(36, 50983, 120),
            chart(35.5, 220045, 70),
            chart(35.6, 220045, 80),
        ]
        (sample,) = run(rows)
        self.assertEqual(sample["dynamic"]["time"], [0.0, 35.0])
        self.assertEqual(value(sample, 0, "sodium"), 130)
        self.assertTrue(math.isnan(value(sample, 0, "potassium")))
        self.assertEqual(value(sample, 35, "sodium"), 140)
        self.assertEqual(value(sample, 35, "heart_rate"), 75)

    def test_exclusions(self):
        rows = panel(10)
        self.assertEqual(run([admission(), icu(source="carevue"), *rows]), [])
        self.assertEqual(run([admission(kind="NEWBORN"), icu(), *rows]), [])
        self.assertEqual(run([admission(), *rows]), [])
        self.assertEqual(run([admission(end=36), icu(), *rows]), [])
        self.assertEqual(run([admission(end=40, death=30), icu(), *rows]), [])
        self.assertEqual(len(run([admission(end=36.1), icu(), *rows])), 1)

    def test_one_sample_per_hospital_admission(self):
        rows = [
            admission(),
            admission(hadm_id=2, start=1000, end=1100),
            icu(1, 5, stay_id=9, source="carevue"),
            icu(40, 90, stay_id=11),
            icu(6, 30, stay_id=10),
            icu(1001, 1050, stay_id=12, hadm_id=2),
            *panel(3),
            *panel(1004, hadm_id=2),
        ]
        samples = run(rows)
        self.assertEqual([s["stay_id"] for s in samples], [10, 12])
        self.assertEqual(samples[1]["dynamic"]["time"], [0.0, 4.0])
        # From ICU admission, the first MetaVision stay of 36 hours counts.
        rows += panel(45)
        first, second = run(rows, time_origin="icu", time_unit="hours")
        self.assertEqual((first["stay_id"], second["stay_id"]), (11, 12))
        self.assertEqual(first["dynamic"]["time"], [0.0, 5.0])
        self.assertEqual(first["duration"], [100 - 40 - 6])

    def test_static_uses_the_window_only(self):
        body = [chart(5, 226730, 160), chart(5, 226512, 64)]
        rows = [admission(), icu(), *panel(10)]
        (sample,) = run([*rows, *body])
        self.assertEqual(sample["static"][:2], [60.0, 1.0])
        self.assertAlmostEqual(sample["static"][2], 25.0)
        self.assertEqual(sample["summary"][-3:], sample["static"])
        late = [chart(5, 226730, 160), chart(36.5, 226512, 64)]
        (sample,) = run([*rows, *late])
        self.assertTrue(math.isnan(sample["static"][2]))
        over_89 = datetime(1850, 1, 1)
        (sample,) = run(rows, dob=over_89)
        self.assertEqual(sample["static"][0], 90.0)

    def test_units_and_implausible_values(self):
        rows = [
            admission(),
            icu(),
            *panel(10),
            chart(10, 223761, 98.6),
            chart(10, 223762, 39.0),
            chart(10, 220277, 0),
            chart(10, 220181, None),
        ]
        (sample,) = run(rows)
        self.assertAlmostEqual(value(sample, 10, "temperature"), 38.0)
        for name in ("oxygen_saturation", "abp_mean"):
            self.assertTrue(math.isnan(value(sample, 10, name)))

    def test_through_the_dataset_into_trajsurv(self):
        """CSV files, MIMIC3Dataset, set_task and one TrajSurv step."""
        tables = {name: [] for name in (
            "PATIENTS", "ADMISSIONS", "ICUSTAYS", "LABEVENTS", "CHARTEVENTS",
        )}
        times = {
            "admissions": "admittime", "icustays": "intime",
            "labevents": "charttime", "chartevents": "charttime",
        }
        for i in range(4):
            death = 60 + i if i % 2 else None
            rows = [
                person(), admission(end=90 + i, death=death), icu(), *panel(4 + i),
                *panel(20), chart(20, 220045, 70 + i), chart(20, 1, 5),
            ]
            for row in rows:
                table = row["event_type"]
                record = {
                    k.split("/")[1]: v for k, v in row.items() if "/" in k
                } | {"subject_id": i + 1}
                if table in times:
                    record[times[table]] = str(row["timestamp"])
                if "hadm_id" in record:
                    record["hadm_id"] = 100 + i
                tables[table.upper()].append(record)
        extra = {
            "PATIENTS": ["dod", "dod_hosp", "dod_ssn", "expire_flag"],
            "ADMISSIONS": [
                "admission_location", "insurance", "language", "religion",
                "marital_status", "ethnicity", "edregtime", "edouttime",
                "diagnosis", "discharge_location", "hospital_expire_flag",
            ],
            "ICUSTAYS": ["first_careunit", "last_careunit"],
            "LABEVENTS": ["value", "valueuom", "flag"],
            "CHARTEVENTS": ["icustay_id", "value", "valueuom"],
        }
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
            for name, records in tables.items():
                frame = pl.from_dicts(records, infer_schema_length=None).with_columns(
                    pl.lit(None, dtype=pl.String).alias(c) for c in extra[name]
                )
                frame.write_csv(Path(root) / f"{name}.csv")
            pl.DataFrame(
                {"itemid": list(LABS), "label": "x", "fluid": "x", "category": "x"}
            ).write_csv(Path(root) / "D_LABITEMS.csv")
            dataset = MIMIC3Dataset(
                root=root,
                tables=["labevents", "chartevents"],
                cache_dir=f"{root}/cache",
                num_workers=1,
            )
            samples = dataset.set_task(InHospitalSurvivalMIMIC3(), num_workers=1)
            self.assertEqual(len(samples), 4)
            batch = next(iter(get_dataloader(samples, batch_size=4)))
            model = TrajSurv(samples, hidden_dim=8, static_key="static")
            path, _ = model._path(batch["dynamic"])
            hours = sorted(tuple(h) for h in (path[..., 0] * 36).round().tolist())
            self.assertEqual(hours, [(0.0, 4.0 + i, 20.0) for i in range(4)])
            out = model(**batch)
            out["loss"].backward()
            self.assertTrue(torch.isfinite(model.initial.weight.grad).all())
            self.assertEqual(out["y_true"][:, 1].sum(), 2)


if __name__ == "__main__":
    unittest.main()
