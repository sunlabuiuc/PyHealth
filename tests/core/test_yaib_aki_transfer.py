"""Synthetic native-task and packing checks. No clinical data or diagnosis logic."""

from copy import deepcopy
from datetime import datetime, timedelta
from unittest import TestCase

import numpy as np
import polars as pl
import torch

from pyhealth.benchmarks.yaib_aki_transfer import AKITransfer
from pyhealth.data import Patient
from pyhealth.tasks import YAIBAKIEICU, YAIBAKIMIMIC4
from pyhealth.tasks.yaib_eicu import _TABLE_OFFSETS

TASKS = (YAIBAKIMIMIC4, YAIBAKIEICU)


def frame(task, crea=(), end=32, urine=(), sid=1, hospital=1, background=None):
    start = datetime(2000, 1, 1)
    rows = []

    def add(table, hour, **attrs):
        rows.append(
            {
                "patient_id": str(sid),
                "event_type": table,
                "timestamp": start + timedelta(hours=hour),
                **{table + "/" + k: v for k, v in attrs.items()},
            }
        )

    m = task is YAIBAKIMIMIC4
    if m:
        add("patients", 0, anchor_age=60, gender="M")
        add(
            "icustays",
            0,
            stay_id=sid,
            hadm_id=sid,
            outtime=str(start + timedelta(hours=end)),
        )
        add(
            "chartevents",
            0,
            stay_id=sid,
            hadm_id=sid,
            itemid=226512,
            valuenum=70.0,
            valueuom="kg",
        )
    else:
        add(
            "patient",
            0,
            patientunitstayid=sid,
            unitdischargeoffset=end * 60,
            hospitalid=hospital,
            unitdischargestatus="Alive",
            gender="Male",
            age="60",
            admissionheight=170.0,
            admissionweight=70.0,
        )
    if background is None:
        background = sorted({0, 1, 2, 3, *range(10, end + 1, 10)})
    for h, is_crea, value in [(h, False, 3.0) for h in background] + [
        (h, True, v) for h, v in crea
    ]:
        unit = "mg/dL" if is_crea else "g/dL"
        if m:
            add(
                "labevents",
                h,
                hadm_id=sid,
                itemid=50912 if is_crea else 50862,
                valuenum=float(value),
                valueuom=unit,
            )
        else:
            add(
                "lab",
                h,
                patientunitstayid=sid,
                labresultoffset=h * 60,
                labname="creatinine" if is_crea else "albumin",
                labresult=float(value),
                labmeasurenameinterface=unit,
            )
    for h, v in urine:
        if m:
            add(
                "outputevents",
                h,
                hadm_id=sid,
                stay_id=sid,
                itemid=226559,
                value=float(v),
                valueuom="mL",
            )
        else:
            add(
                "intakeoutput",
                h,
                patientunitstayid=sid,
                intakeoutputoffset=h * 60,
                celllabel="Urine",
                cellvaluenumeric=float(v),
            )
    return pl.from_dicts(rows, infer_schema_length=None)


def native(task, *args, **kwargs):
    return task()(Patient(str(kwargs.get("sid", 1)), frame(task, *args, **kwargs)))


def outcome(task, *args, **kwargs):
    (row,) = native(task, *args, **kwargs)
    return [v[0] for v in row["aki"]["values"]]


class TestAKI(TestCase):
    def test_window_and_exclusions(self):
        for task in TASKS:
            with self.subTest(task=task.__name__):
                self.assertEqual(
                    outcome(task, [(0, 1), (10, 2), (15, 3)]), [0] * 4 + [1] * 13
                )
                self.assertEqual(outcome(task, [(0, 1), (6, 2)]), [1] * 13)
                self.assertEqual(native(task, [(0, 1), (5, 2), (12, 3)]), [])
                self.assertEqual(native(task, [(-2, 1), (-1, 2)]), [])
                self.assertEqual(native(task, [(0, 4.1)]), [])
                self.assertEqual(outcome(task, [(0, 4)]), [0] * 33)

    def test_censor_and_missing(self):
        for task in TASKS:
            with self.subTest(task=task.__name__):
                self.assertEqual(outcome(task, end=12), [0] * 13)
                self.assertEqual(
                    outcome(task, [(0, 1), (10, 2)], end=12), [0] * 4 + [1] * 9
                )
                self.assertEqual(
                    outcome(task, [(165, 1), (168, 2)], end=180), [0] * 162 + [1] * 7
                )
                self.assertEqual(
                    outcome(task, [(165, 1), (169, 2)], end=180), [0] * 169
                )
                self.assertEqual(native(task, end=16, background=[0, 1, 2, 3]), [])
                self.assertEqual(
                    outcome(task, end=15, background=[0, 1, 2, 3]), [0] * 16
                )

    def test_urine_counterexample(self):
        # Two rows in a single bin. The same total and weight do not imply
        # identical target semantics across native tasks.
        events = [(8, 25), (8, 25)]
        for task in TASKS:
            (row,) = native(task, urine=events)
            self.assertEqual(row["static"]["values"][0][3], 70.0)
            self.assertEqual(
                row["dynamic"]["values"][8, task.DYNAMIC_FEATURES.index("urine")], 50.0
            )
            self.assertEqual(outcome(task, urine=[(8, 50)]), [0] * 33)
        self.assertEqual(outcome(TASKS[0], urine=events), [0] * 33)
        self.assertEqual(outcome(TASKS[1], urine=events), [0] * 2 + [1] * 13)

    def test_hospital_filter(self):
        task = YAIBAKIEICU()
        records = pl.concat(
            [
                frame(YAIBAKIEICU, sid=1),
                frame(YAIBAKIEICU, [(0, 1), (5, 2)], sid=2),
                frame(YAIBAKIEICU, sid=3, hospital=2),
            ]
        )
        cols = {table + "/patientunitstayid" for table in _TABLE_OFFSETS}
        for _, _, items in task._features_read()[0].values():
            cols.update(i.table + "/" + i.selector for i in items if i.selector)
        records = records.with_columns(
            pl.lit(None, dtype=pl.String).alias(c) for c in cols - set(records.columns)
        )
        filtered = task.pre_filter(records.lazy()).collect()
        self.assertEqual(set(filtered["patient_id"]), {"1", "2"})
        self.assertEqual(
            task(Patient("2", filtered.filter(pl.col("patient_id") == "2"))), []
        )


def cohort(task):
    # Reuse synthetic fixtures to exercise repeated patients and irregular stays.
    patterns = [
        native(task, end=12)[0],
        native(task, [(0, 1), (10, 2)])[0],
        native(task, end=20)[0],
    ]
    rows = []
    for i in range(12):
        row = deepcopy(patterns[i % 3])
        row.update(patient_id=i % 10, stay_id=i)
        rows.append(row)
    return rows[::-1]


class TestPacking(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = [cohort(task) for task in TASKS]

    def test_both_directions(self):
        for source, target in [("mimic4", "eicu"), ("eicu", "mimic4")]:
            v = AKITransfer(*self.inputs, source=source, seed=42)
            sets = [{k[1] for k, _ in v.rows[p]} for p in v.parts[:3]]
            self.assertEqual(sum(map(len, sets)), len(set.union(*sets)))
            self.assertEqual(list(map(len, sets)), [8, 1, 1])
            expected = []
            for sid in sorted(map(str, range(12))):
                length = (13, 17, 21)[int(sid) % 3]
                expected.extend(
                    (target, str(int(sid) % 10), sid, h) for h in range(length)
                )
            for size in (1, 5, 12):
                got = []
                for x, y, keys, valid in v.batches("target_test", batch_size=size):
                    got.extend(keys)
                    values, times, offsets = y
                    self.assertEqual(times.tolist(), [k[-1] for k in keys])
                    wanted = [
                        int(int(sid) % 3 == 1 and h >= 4) for _, _, sid, h in keys
                    ]
                    self.assertEqual(values[:, 0].tolist(), wanted)
                    self.assertEqual(valid.sum(1).tolist(), offsets.diff().tolist())
                    self.assertEqual(valid.nonzero()[:, 1].tolist(), times.tolist())
                    schema = v.features["dynamic"].batch_schema()
                    mask = x["dynamic"][schema.index((0, "mask"))]
                    self.assertTrue(mask[times == 5].all())
                    self.assertTrue(
                        torch.isfinite(x["dynamic"][schema.index((0, "values"))]).all()
                    )
                    logits = torch.zeros(valid.shape, requires_grad=True)
                    loss = v.labels.loss(logits[valid][:, None], y)
                    self.assertAlmostEqual(loss.item(), np.log(2), places=6)
                    loss.backward()
                    self.assertTrue((logits.grad[~valid] == 0).all())
                    self.assertTrue((logits.grad[valid] != 0).all())
                    if size == 12:
                        self.assertTrue((~valid).any())
                        parts, _ = v.labels.to_numpy(y, values)
                        self.assertEqual(
                            [len(r) for r in parts], offsets.diff().tolist()
                        )
                self.assertEqual(got, expected)

    def test_source_only(self):
        for index, source in enumerate(("mimic4", "eicu")):
            v = AKITransfer(*self.inputs, source=source, seed=42)
            shifted = deepcopy(self.inputs)
            for row in shifted[1 - index]:
                row["dynamic"]["values"][:] = 1234.0
                row["static"]["values"] = [[5.0, 6.0, 7.0, 8.0]]
                row["aki"]["values"] = [[1.0 - y] for (y,) in row["aki"]["values"]]
            other = AKITransfer(*shifted, source=source, seed=42)
            original = next(v.batches("target_test", batch_size=20))
            changed = next(other.batches("target_test", batch_size=20))
            self.assertTrue(torch.equal(original[1][0], 1 - changed[1][0]))
            self.assertEqual(original[2], changed[2])
            self.assertEqual(v.labels.base.label_vocab, other.labels.base.label_vocab)
            for p in v.parts[:3]:
                a = next(v.batches(p, batch_size=20))
                b = next(other.batches(p, batch_size=20))
                self.assertEqual(a[2], b[2])
                for name in ("static", "dynamic"):
                    for first, second in zip(a[0][name], b[0][name], strict=True):
                        torch.testing.assert_close(first, second, rtol=0, atol=0)
                self.assertTrue(torch.equal(a[1][0], b[1][0]))

    def test_caller_views(self):
        for i, source in enumerate(("mimic4", "eicu")):
            rows = deepcopy(self.inputs)
            target = rows[1 - i]
            for left, right in zip(rows[i], target, strict=True):
                for field in ("dynamic", "static", "aki"):
                    values = np.asarray(left[field]["values"], dtype=float)
                    left[field]["values"] = values
                    right[field]["values"] = values.view()
            view = AKITransfer(*rows, source=source, seed=42)

            def read(part, view=view):
                return next(view.batches(part, batch_size=20))

            before = {p: deepcopy(read(p)) for p in view.parts}
            for row in target:
                row["dynamic"]["values"][:] = 47
                row["static"]["values"][:] = 47
                row["aki"]["values"][:] = 1 - row["aki"]["values"]
            for part, (x, y, keys, mask) in before.items():
                with self.subTest(source=source, part=part):
                    features, labels, actual, valid = read(part)
                    self.assertEqual(keys, actual)
                    torch.testing.assert_close(
                        (x, y, mask), (features, labels, valid), rtol=0, atol=0
                    )

    def test_equal_rows_and_ids(self):
        for source in ("mimic4", "eicu"):
            rows = deepcopy(self.inputs[0])
            other = deepcopy(rows)
            view = AKITransfer(rows, other, source=source, seed=42)
            for row in rows + other:
                row.update(patient_id=100, stay_id=200)
            for part in view.parts:
                _, _, keys, _ = next(view.batches(part, batch_size=20))
                expected = [
                    (key[0], str(row["patient_id"]), str(row["stay_id"]), h)
                    for key, row in view.rows[part]
                    for h in range(len(row["aki"]["time"]))
                ]
                with self.subTest(source=source, part=part):
                    self.assertEqual(keys, tuple(expected))
                    self.assertTrue(
                        all(int(k[1]) < 10 and int(k[2]) < 12 for k in keys)
                    )
            with self.assertRaisesRegex(ValueError, "Shared rows"):
                AKITransfer(
                    self.inputs[0], list(self.inputs[0]), source=source, seed=42
                )

    def test_fit_membership(self):
        from unittest.mock import patch

        from pyhealth.processors import JaggedFeatureProcessor

        fit = JaggedFeatureProcessor.fit
        for source in ("mimic4", "eicu"):
            seen = {}

            def observe(proc, samples, field, seen=seen):
                rows = list(samples)
                self.assertNotIn(field, seen)
                self.assertTrue(all(set(r) == {field} for r in rows))
                seen[field] = [id(r[field]) for r in rows]
                return fit(proc, rows, field)

            with patch.object(JaggedFeatureProcessor, "fit", observe):
                view = AKITransfer(*self.inputs, source=source, seed=42)
                list(view.batches("target_test", batch_size=5))
            for field in ("static", "dynamic"):
                self.assertEqual(
                    seen[field], [id(r[field]) for _, r in view.rows["train"]]
                )

    def test_invalid(self):
        for kind in ("order", "shift", "nan", "id", "label", "short"):
            a, b = deepcopy(self.inputs)
            row = b[0]
            if kind == "order":
                row["dynamic"]["time"] = list(reversed(row["dynamic"]["time"]))
            if kind == "shift":
                row["aki"]["time"] = [i + 1 for i in row["aki"]["time"]]
            if kind == "nan":
                row["aki"]["values"][1] = [np.nan]
            if kind == "id":
                row["stay_id"] = b[1]["stay_id"]
            if kind == "label":
                row["aki"]["values"][0] = [2.0]
            if kind == "short":
                row["aki"]["values"].pop()
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                AKITransfer(a, b, source="mimic4", seed=42)
