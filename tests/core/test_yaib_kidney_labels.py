"""Native task tests with artificial, in-memory table inputs."""

import doctest
import unittest
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import polars as pl
import torch

from pyhealth.benchmarks import yaib_kidney_labels as kidney
from pyhealth.benchmarks.yaib_kidney_labels import KidneyLabels
from pyhealth.tasks import YAIBKidneyFunctionEICU, YAIBKidneyFunctionMIMIC4

TASKS = (YAIBKidneyFunctionMIMIC4, YAIBKidneyFunctionEICU)


def _sample(task, labs, los=3000):
    # Offsets in minutes. Albumin keeps observation gaps within the base rule.
    t = datetime(2020, 1, 1)
    series = [(h * 60, False, 3.0) for h in (0, 10, 20, 30, 40, 47)]
    series += [(minute, True, value) for minute, value in labs]
    tables = {
        "icustays": pl.DataFrame(
            {
                "icustays/stay_id": [1],
                "icustays/hadm_id": [10],
                "timestamp": [t],
                "icustays/outtime": [
                    (t + timedelta(minutes=los)).strftime("%Y-%m-%d %H:%M:%S")
                ],
            }
        ),
        "labevents": pl.DataFrame(
            [
                {
                    "timestamp": t + timedelta(minutes=m),
                    "labevents/hadm_id": 10,
                    "labevents/itemid": 50912 if crea else 50862,
                    "labevents/valuenum": v,
                    "labevents/valueuom": "mg/dL" if crea else "g/dL",
                }
                for m, crea, v in series
            ]
        ),
        "patient": pl.DataFrame(
            {
                "patient/patientunitstayid": [1],
                "patient/unitdischargeoffset": [los],
                "patient/hospitalid": [1],
                "patient/unitdischargestatus": ["Alive"],
                "patient/gender": ["Male"],
                "patient/age": ["60"],
                "patient/admissionheight": [170.0],
                "patient/admissionweight": [70.0],
            }
        ),
        "lab": pl.DataFrame(
            [
                {
                    "lab/patientunitstayid": 1,
                    "lab/labresultoffset": m,
                    "lab/labname": "creatinine" if crea else "albumin",
                    "lab/labresult": v,
                    "lab/labmeasurenameinterface": "mg/dL" if crea else "g/dL",
                }
                for m, crea, v in series
            ]
        ),
    }

    def events(event_type, return_df=False):
        if event_type == "patients":
            return [SimpleNamespace(anchor_age=60, gender="M")]
        return tables.get(event_type, pl.DataFrame())

    return task()(SimpleNamespace(patient_id="p", get_events=events))


class Boundaries(unittest.TestCase):
    def test_edges(self):
        for cls in TASKS:
            for minute, eligible in [
                (1499, False),
                (1500, True),
                (2880, True),
                (2939, True),
                (2940, False),
            ]:
                rows = _sample(cls, [(minute, 2.0)])
                self.assertEqual(len(rows), int(eligible), (cls, minute))
                if eligible:
                    self.assertEqual(rows[0]["creatinine"], 2.0)
            self.assertEqual(_sample(cls, [(1500, 2.0)], 2879), [])
            self.assertEqual(len(_sample(cls, [(1500, 2.0)], 2880)), 1)

    def test_native_bridge(self):
        inputs = []
        for task, pair in zip(TASKS, [(1.0, 3.0), (0.5, 6.0)], strict=True):
            templates = [_sample(task, [(1500, v)])[0] for v in pair]
            inputs.append(
                [
                    dict(templates[i % 2], patient_id=str(i), stay_id=i)
                    for i in range(10)
                ]
            )
        for src, expected in (("mimic4", (0.5, 6.0)), ("eicu", (1.0, 3.0))):
            view = KidneyLabels(*inputs, source=src, seed=42)
            raw, pred = view.mg_dl("target_test", view.scaled["target_test"])
            np.testing.assert_allclose(raw[:, 0], np.tile(expected, 5), atol=1e-6)
            np.testing.assert_array_equal(raw, pred)

    def test_discharge_offset(self):
        # The supplied event is after a 48 h stay but still in bin 48.
        for task in TASKS:
            self.assertEqual(_sample(task, [(2939, 3.0)], 2880)[0]["creatinine"], 3.0)

    def test_nested(self):
        for cls in TASKS:
            labs = [
                (1499, 12.0),
                (1500, 1.0),
                (1501, 2.0),
                (1502, 3.0),
                (2939, 8.0),
                (2940, 13.0),
            ]
            row = _sample(cls, labs)[0]
            self.assertEqual(row["creatinine"], 5.0)
            a = row["dynamic"]["values"][:, cls.DYNAMIC_FEATURES.index("crea")]
            self.assertEqual(len(a), 25)
            np.testing.assert_equal(a[-1], 12.0)
            self.assertTrue(np.isnan(a[:-1]).all())

    def test_invalid_measurements(self):
        for cls in TASKS:
            for labs in (
                [],
                [(1500, None)],
                [(1500, float("nan"))],
                [(1500, 15.1)],
                [(1500, -0.1)],
            ):
                self.assertEqual(_sample(cls, labs), [])
            for v in (0.0, 15.0):
                self.assertEqual(_sample(cls, [(1500, v)])[0]["creatinine"], v)


def _rows(low, high):
    return [
        {"patient_id": i % 10, "stay_id": i, "creatinine": [low, high][i % 2]}
        for i in range(11)
    ]


class Transfer(unittest.TestCase):
    def test_source_fit_and_inverse(self):
        for src, dst in (("mimic4", "eicu"), ("eicu", "mimic4")):
            data = {src: _rows(1.0, 3.0), dst: _rows(0.5, 6.0)}
            view = KidneyLabels(**data, source=src, seed=42)
            self.assertFalse(view.processor.need_fit_test)
            self.assertEqual((view.processor.center, view.processor.scale), (1.0, 2.0))
            self.assertFalse(view.constant)
            z = view.scaled["target_test"]
            self.assertEqual((z.min().item(), z.max().item()), (-0.25, 2.5))
            pred = z + 0.25
            y, p = view.mg_dl("target_test", pred)
            np.testing.assert_array_equal(
                y[:, 0],
                [data[d][int(i)]["creatinine"] for d, _, i in view.keys["target_test"]],
            )
            np.testing.assert_allclose(p, y + 0.5)
            self.assertEqual(view.processor.loss(pred, z).item(), 0.0625)
            self.assertEqual(
                view.processor.metrics_fn(y, p, metrics=["mae", "mse"]),
                {"mae": 0.5, "mse": 0.25},
            )
            print(
                src,
                "center=1 scale=2 target=-0.25..2.5 scaled MSE=.0625",
                "restored MAE=.5 MSE=.25",
            )
            self.assertTrue(torch.equal(view.processor.activation(pred), pred))

    def test_partition(self):
        for src, dst in (("mimic4", "eicu"), ("eicu", "mimic4")):
            data = {src: _rows(1.0, 3.0), dst: _rows(0.5, 6.0)}
            v = KidneyLabels(**data, source=src, seed=42)
            groups = [{(d, p) for d, p, _ in part} for part in v.keys.values()]
            self.assertEqual(list(map(len, groups)), [8, 1, 1, 10])
            self.assertEqual(len(set.union(*groups)), 20)
            self.assertEqual(sum(map(len, v.keys.values())), 22)
            for part in ("validation", "source_test", "target_test"):
                for d, _, i in v.keys[part]:
                    data[d][int(i)]["creatinine"] = 14.0
            for rows in data.values():
                rows.reverse()
            again = KidneyLabels(**data, source=src, seed=42)
            self.assertEqual(again.keys, v.keys)
            self.assertEqual(
                (again.processor.center, again.processor.scale), (1.0, 2.0)
            )
            self.assertTrue(torch.equal(again.scaled["train"], v.scaled["train"]))
            for part in ("validation", "source_test", "target_test"):
                self.assertTrue((again.scaled[part] == 6.5).all())
            pooled = kidney.RegressionLabelProcessor(normalization="minmax")
            pooled.fit(data[src] + data[dst], "creatinine")
            self.assertEqual(pooled.scale, 13.0)

    def test_constant_source(self):
        v = KidneyLabels(_rows(2.0, 2.0), _rows(0.5, 6.0), source="mimic4", seed=42)
        self.assertTrue(v.constant)
        self.assertEqual((v.processor.center, v.processor.scale), (2.0, 1.0))
        self.assertTrue((v.scaled["train"] == 0).all())
        z = v.scaled["target_test"]
        self.assertEqual((z.min().item(), z.max().item()), (-1.5, 4.0))
        y, p = v.mg_dl("target_test", z)
        np.testing.assert_equal(y, p)
        self.assertEqual((y.min(), y.max()), (0.5, 6.0))

    def test_invalid(self):
        for bad in (None, False, np.nan, np.inf, -1.0, 15.1):
            for src in ("mimic4", "eicu"):
                a = _rows(1.0, 2.0)
                a[0]["creatinine"] = bad
                with self.assertRaises(ValueError):
                    KidneyLabels(a, _rows(1.0, 3.0), source=src, seed=42)
        a = _rows(1.0, 2.0)
        for b in ([], list(a), _rows(2.0, 3.0) * 2):
            with self.assertRaises(ValueError):
                KidneyLabels(a, b, source="mimic4", seed=42)
        v = KidneyLabels(a, _rows(3.0, 4.0), source="mimic4", seed=42)
        for pred in (
            torch.zeros(1),
            torch.full_like(v.scaled["target_test"], torch.nan),
        ):
            with self.assertRaises(ValueError):
                v.mg_dl("target_test", pred)

    def test_fit_call(self):
        original = kidney.RegressionLabelProcessor.fit
        calls = []

        def spy(obj, rows, key):
            seq = list(rows)
            calls.append(seq)
            return original(obj, seq, key)

        a = [
            {"patient_id": i, "stay_id": i, "creatinine": float(i + 1)}
            for i in range(10)
        ]
        with (
            patch.object(kidney.RegressionLabelProcessor, "fit", spy),
            patch.object(
                kidney.RegressionLabelProcessor, "fit_test", side_effect=AssertionError
            ),
        ):
            v = KidneyLabels(a, _rows(0.5, 13.0), source="mimic4", seed=42)
        self.assertEqual(
            calls, [[{"creatinine": float(i) + 1} for _, _, i in v.keys["train"]]]
        )


if __name__ == "__main__":
    d = doctest.testmod(kidney)
    print(d, flush=True)
    assert d.failed == 0 and d.attempted > 0
    unittest.main(verbosity=2)
