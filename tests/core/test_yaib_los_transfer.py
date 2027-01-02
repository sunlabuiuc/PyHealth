# Zhaojie Chai (ZhaojieC)
"""Synthetic native YAIB LOS tests. No patient files or network access."""

import copy
import itertools
import math
import unittest
from datetime import datetime, timedelta
from unittest.mock import patch

import numpy as np
import polars as pl
import torch

from pyhealth.benchmarks.yaib_los_transfer import (
    DOMAINS,
    PARTS,
    YAIBLengthOfStayTransfer,
)
from pyhealth.data import Patient
from pyhealth.processors import (
    JaggedFeatureProcessor,
    TimeseriesRegressionLabelProcessor,
)
from pyhealth.tasks import YAIBLengthOfStayEICU, YAIBLengthOfStayMIMIC4

TASKS = {"mimic4": YAIBLengthOfStayMIMIC4, "eicu": YAIBLengthOfStayEICU}


def samples(domain, minutes, *, extras=(), late_weight=None, sparse=False, age=60):
    """Pass synthetic event tables through the two real native task callables."""
    start = datetime.fromordinal(735000)
    sid = 1
    aid = 2
    end = minutes // 60
    bins = (0, 2, 4, 6) if sparse else range(0, min(168, end) + 1, 2)
    points = [(h * 60, 3.0) for h in bins] + list(extras)
    if domain == "mimic4":
        rows = [
            {
                "event_type": "patients",
                "timestamp": None,
                "patients/anchor_age": age,
                "patients/gender": "M",
            },
            {
                "event_type": "icustays",
                "timestamp": start,
                "icustays/stay_id": sid,
                "icustays/hadm_id": aid,
                "icustays/outtime": (start + timedelta(minutes=minutes)).isoformat(
                    sep=" "
                ),
            },
        ]
        for m, x in points:
            rows.append(
                {
                    "event_type": "labevents",
                    "timestamp": start + timedelta(minutes=m),
                    "labevents/hadm_id": aid,
                    "labevents/itemid": 50862,
                    "labevents/valuenum": x,
                    "labevents/valueuom": "g/dL",
                }
            )
        weights = [(0, 70.0)]
        if late_weight is not None:
            weights.append((minutes - 1, late_weight))
        for m, w in weights:
            rows.append(
                {
                    "event_type": "chartevents",
                    "timestamp": start + timedelta(minutes=m),
                    "chartevents/hadm_id": aid,
                    "chartevents/stay_id": sid,
                    "chartevents/itemid": 226512,
                    "chartevents/valuenum": w,
                    "chartevents/valueuom": "kg",
                }
            )
    else:
        rows = [
            {
                "event_type": "patient",
                "timestamp": timedelta(),
                "patient/patientunitstayid": sid,
                "patient/hospitalid": 1,
                "patient/unitdischargeoffset": minutes,
                "patient/unitdischargestatus": "Alive",
                "patient/gender": "Male",
                "patient/age": str(age),
                "patient/admissionheight": 170.0,
                "patient/admissionweight": 70.0,
            }
        ]
        for m, x in points:
            rows.append(
                {
                    "event_type": "lab",
                    "timestamp": timedelta(minutes=m),
                    "lab/patientunitstayid": sid,
                    "lab/labresultoffset": m,
                    "lab/labname": "albumin",
                    "lab/labresult": x,
                    "lab/labmeasurenameinterface": "g/dL",
                }
            )
    frame = pl.from_dicts(rows, infer_schema_length=None).with_columns(
        pl.lit("synthetic").alias("patient_id")
    )
    return TASKS[domain]()(Patient("synthetic", frame))


def sample(domain, hours, **kwargs):
    (row,) = samples(domain, hours * 60, **kwargs)
    return row


def cohort(domain, lengths):
    templates = {h: sample(domain, h) for h in set(lengths)}
    rows = []
    for i, h in enumerate(lengths):
        row = copy.deepcopy(templates[h])
        row["patient_id"] = str(i % 10)
        row["stay_id"] = i
        row["dynamic"]["values"][0, 0] = 2.0 + i / 10
        row["static"]["values"][0][0] = 28.0 + i
        rows.append(row)
    return rows


def direction(src, local, target, **kwargs):
    both = (local, target) if src == "mimic4" else (target, local)
    return YAIBLengthOfStayTransfer(*both, source=src, seed=42, **kwargs)


def pairs(view, part, delta=0.0, size=3):
    out = []
    for batch in view.batches(part, batch_size=size):
        y, valid = batch.dense()
        pred = y.clone() + delta
        pred[~valid] = math.nan
        out.extend(batch.keyed(pred, valid))
    return out


EVIDENCE = {"grid": {}, "directions": {}}


class Native(unittest.TestCase):
    def test_grid(self):
        for minutes in (
            360,
            419,
            167 * 60 + 59,
            168 * 60,
            168 * 60 + 59,
            169 * 60,
            335 * 60,
            336 * 60,
            337 * 60,
        ):
            end = minutes // 60
            rows = [samples(d, minutes)[0] for d in DOMAINS]
            for r in rows:
                times = list(range(min(end, 168) + 1))
                self.assertEqual(r["dynamic"]["time"], times)
                self.assertEqual(r["los"]["time"], times)
                self.assertEqual(
                    r["los"]["values"], [[min(168, end - h)] for h in times]
                )
                self.assertEqual(r["dynamic"]["values"].shape, (len(times), 48))
                self.assertEqual(r["los"]["values"][-1][0], min(168, max(0, end - 168)))
            self.assertEqual(rows[0]["los"], rows[1]["los"])
            labels = rows[0]["los"]
            EVIDENCE["grid"][str(minutes)] = {
                "n": len(labels["time"]),
                "last_hour": labels["time"][-1],
                "first_remaining": labels["values"][0][0],
                "last_remaining": labels["values"][-1][0],
            }
            np.testing.assert_equal(
                rows[0]["dynamic"]["values"], rows[1]["dynamic"]["values"]
            )

    def test_selection(self):
        for d in DOMAINS:
            self.assertEqual(samples(d, 359, sparse=True), [])
            self.assertEqual(samples(d, 360, age=17), [])
            self.assertEqual(samples(d, 19 * 60, sparse=True), [])
            self.assertTrue(samples(d, 18 * 60, sparse=True))

    def test_observability(self):
        for d in DOMAINS:
            at = TASKS[d].DYNAMIC_FEATURES.index("alb")
            raw = sample(d, 169)
            late = sample(
                d, 169, extras=[(59, 5.0), (168 * 60 + 59, 5.0), (169 * 60, 1.0)]
            )
            self.assertEqual(raw["los"], late["los"])
            self.assertEqual(
                [raw["dynamic"]["values"][i, at] for i in (0, 168)], [3, 3]
            )
            self.assertEqual(
                [late["dynamic"]["values"][i, at] for i in (0, 168)], [4, 4]
            )
            terminal = sample(d, 6, extras=[(6 * 60 + 59, 5.0)])
            self.assertEqual(terminal["dynamic"]["values"][-1, at], 4.0)
            self.assertEqual(terminal["los"]["values"][-1], [0])
            EVIDENCE[d + "_bin_probe"] = {
                "before": float(raw["dynamic"]["values"][168, at]),
                "after": float(late["dynamic"]["values"][168, at]),
                "post_discharge_bin": float(terminal["dynamic"]["values"][-1, at]),
            }
        normal = sample("mimic4", 200)
        late = sample("mimic4", 200, late_weight=110.0)
        self.assertEqual(normal["static"]["values"][0][3], 70.0)
        self.assertEqual(late["static"]["values"][0][3], 90.0)
        self.assertEqual(sample("eicu", 200)["static"]["values"][0][3], 70.0)
        self.assertEqual(normal["los"], late["los"])
        EVIDENCE["mimic4_weight_probe"] = [
            float(row["static"]["values"][0][3]) for row in (normal, late)
        ]


class Transfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.local = {d: cohort(d, [6, 10] * 5 + [8]) for d in DOMAINS}
        cls.other = {d: cohort(d, [6, 12, 168, 169, 336]) for d in DOMAINS}

    def test_order_and_source_split(self):
        for src, dst in itertools.permutations(DOMAINS):
            local = self.local[src]
            other = self.other[dst]
            a = direction(src, local, other)
            b = direction(src, reversed(local), reversed(other))
            groups = []
            for part in PARTS:
                self.assertEqual(a.keys(part), b.keys(part))
                self.assertEqual(pairs(a, part, size=1), pairs(b, part, size=4))
                groups.append({k[:2] for k in a.keys(part)})
            self.assertTrue(
                all(x.isdisjoint(y) for x, y in itertools.combinations(groups, 2))
            )
            self.assertEqual(list(map(len, groups[:3])), [8, 1, 1])
            self.assertEqual(sum(len(a.keys(p)) for p in PARTS[:3]), len(local))
            self.assertTrue(all(k[0] == dst for k in a.keys("target_test")))

    def test_native_fit_spy_and_first_row(self):
        for src, dst in itertools.permutations(DOMAINS):
            local, other = copy.deepcopy((self.local[src], self.other[dst]))
            split = direction(src, local, other)
            train = [int(k[2]) for k in split.keys("train")]
            original = local[train[0]]
            local[train[0]] = sample(src, 48) | {
                k: original[k] for k in ("patient_id", "stay_id")
            }
            expected = [local[i] for i in train]
            calls = []

            def spy(cls, expected=expected, calls=calls):
                fit = cls.fit

                def traced(obj, records, field):
                    rows = list(records)
                    self.assertEqual(len(rows), len(expected))
                    for row, want in zip(rows, expected, strict=True):
                        self.assertEqual(
                            set(row), {"dynamic", "los"} if field == "los" else {field}
                        )
                        for k, v in row.items():
                            np.testing.assert_equal(v["values"], want[k]["values"])
                    calls.append(field)
                    return fit(obj, rows, field)

                return traced

            with (
                patch.object(
                    JaggedFeatureProcessor, "fit", spy(JaggedFeatureProcessor)
                ),
                patch.object(
                    TimeseriesRegressionLabelProcessor,
                    "fit",
                    spy(TimeseriesRegressionLabelProcessor),
                ),
            ):
                view = direction(src, local, other)
            self.assertEqual(calls, ["dynamic", "static", "los"])
            self.assertEqual((view.label.base.center, view.label.base.scale), (0, 48))

    def test_poison_and_snapshot(self):
        for src, dst in itertools.permutations(DOMAINS):
            local, other = copy.deepcopy((self.local[src], self.other[dst]))
            a = direction(src, local, other)
            first = next(a.batches("train", batch_size=50))
            for part in ("validation", "source_test", "target_test"):
                for _, _, stay in a.keys(part):
                    pool = other if part == "target_test" else local
                    old = pool[int(stay)]
                    r = sample(dst if part == "target_test" else src, 336)
                    r["dynamic"]["values"][:, 0] = 1e6
                    r["static"]["values"][0][0] = -1e6
                    pool[int(stay)] = r | {k: old[k] for k in ("patient_id", "stay_id")}
            b = direction(src, local, other)
            self.assertEqual((a.label.base.center, a.label.base.scale), (0, 10))
            self.assertEqual((b.label.base.center, b.label.base.scale), (0, 10))
            original = pairs(b, "train")
            for row in local:
                row["los"]["values"][0][0] = -99
                row["dynamic"]["values"][0, 0] = 999
            self.assertEqual(original, pairs(b, "train"))
            second = next(b.batches("train", batch_size=50))
            for name in ("dynamic", "static"):
                for x, y in zip(
                    first.features[name], second.features[name], strict=True
                ):
                    torch.testing.assert_close(x, y, rtol=0, atol=0)

    def test_padding_and_extrapolation(self):
        for src, dst in itertools.permutations(DOMAINS):
            v = direction(src, self.local[src], self.other[dst])
            part = "target_test"
            b = next(v.batches(part, batch_size=10))
            y, valid = b.dense()
            self.assertEqual(valid.sum(1).tolist(), [7, 13, 169, 169, 169])
            self.assertEqual(y[0, 6], 0)
            self.assertTrue(valid[0, 6] and not valid[0, 7])
            self.assertGreater(float(y.max()), 1)
            self.assertAlmostEqual(float(y.max()), 16.8, places=5)
            pred = y.clone()
            pred[~valid] = math.nan
            pred.requires_grad_()
            loss = v.label.loss(b.pack(pred, valid), b.labels)
            self.assertEqual(float(loss.detach()), 0)
            loss.backward()
            self.assertTrue((pred.grad[~valid] == 0).all())
            pp = b.keyed(pred, valid)
            restored = v.restore(part, reversed(pp), batch_size=2)
            for key, (raw, out) in restored.items():
                expected = np.ravel(self.other[dst][int(key[2])]["los"]["values"])
                for arr in (raw, out):
                    np.testing.assert_allclose(arr, expected, atol=2e-5, rtol=0)
            with self.assertRaises(ValueError):
                b.pack(y, y > 0)
            pred = pred.detach()
            pred[0, 6] = math.nan
            with self.assertRaises(ValueError):
                b.pack(pred, valid)

    def test_constant_and_lower_tail(self):
        for src, dst in itertools.permutations(DOMAINS):
            for hours, center, scale in ((336, 168, 1), (169, 1, 167)):
                v = direction(src, cohort(src, [hours] * 10), self.other[dst])
                self.assertEqual(
                    (v.label.base.center, v.label.base.scale), (center, scale)
                )
                items = pairs(v, "target_test")
                self.assertLess(min(x for _, x in items), 0)
                result = v.restore("target_test", items)
                self.assertAlmostEqual(
                    float(next(iter(result.values()))[1][-1]), 0, places=5
                )

    def test_hand_mae(self):
        for src, dst in itertools.permutations(DOMAINS):
            # Seven labels with error 1 hour, thirteen labels with error 3 hours.
            v = direction(src, cohort(src, [8] * 10), self.other[dst][:2])
            b = next(v.batches("target_test", batch_size=4))
            y, mask = b.dense()
            pred = y + torch.tensor([[1 / 8], [3 / 8]])
            pred[~mask] = 1e6
            got = v.score("target_test", reversed(b.keyed(pred, mask)), batch_size=1)
            self.assertAlmostEqual(got["hour_mae"], 46 / 20)
            self.assertAlmostEqual(got["stay_mae"], 2.0)
            EVIDENCE["directions"][src + "_to_" + dst] = got

    def test_nonzero_loss_and_shuffle(self):
        for src, dst in itertools.permutations(DOMAINS):
            v = direction(src, self.local[src], self.other[dst])
            b = next(v.batches("target_test", batch_size=8))
            y, mask = b.dense()
            pred = y.clone()
            pred[0, 6] += 1
            pred[~mask] = math.nan
            pred.requires_grad_()
            loss = v.label.loss(b.pack(pred, mask), b.labels)
            self.assertAlmostEqual(float(loss.detach()), 1 / int(mask.sum()))
            loss.backward()
            self.assertTrue((pred.grad[~mask] == 0).all() and pred.grad[0, 6] != 0)
            items = b.keyed(pred, mask)
            np.random.default_rng(42).shuffle(items)
            one = v.score("target_test", items, batch_size=1)
            many = v.score("target_test", items, batch_size=4)
            self.assertEqual(one, many)
            self.assertAlmostEqual(one["hour_mae"], 10 / int(mask.sum()), places=5)
            self.assertAlmostEqual(one["stay_mae"], 10 / 7 / len(b.keys), places=5)

    def test_reject_alignment_and_domain_errors(self):
        local, other = self.local["mimic4"], self.other["eicu"]
        a = direction("mimic4", local, other)
        preds = pairs(a, "target_test")
        first, score = preds[0]
        for bad in (
            preds[:-1],
            [(("mimic4", *first[1:]), score), *preds[1:]],
            [((*first[:3], 169), score), *preds[1:]],
            preds + preds[:1],
            preds + [(("mimic4", *first[1:]), score)],
            [((*first[:3], True), score), *preds[1:]],
            [(first, math.inf), *preds[1:]],
        ):
            with self.assertRaises(ValueError):
                a.score("target_test", bad)
        for case in (
            "time",
            "duration",
            "shape",
            "duplicate",
            "alias",
            "value_alias",
            "nan",
            "high",
            "low",
            "shift",
        ):
            batch = copy.deepcopy(other)
            if case == "time":
                batch[0]["los"]["time"][0] = 1
            if case == "duration":
                batch[0]["los"]["values"][-1][0] = 1
            if case == "shape":
                batch[0]["dynamic"]["values"] = np.zeros((7, 47))
            if case == "duplicate":
                batch.append(copy.deepcopy(batch[0]))
            if case == "alias":
                batch[0] = local[0]
            if case == "value_alias":
                batch[0]["dynamic"]["values"] = local[0]["dynamic"]["values"].view()
            if case == "nan":
                batch[0]["los"]["values"][0][0] = math.nan
            if case == "high":
                batch[-1]["los"]["values"][0][0] = 169
            if case == "low":
                batch[0]["los"]["values"][0][0] = -1
            if case == "shift":
                batch[0]["dynamic"]["time"] = [0, 1, 3, 2, 4, 5, 6]
            with self.assertRaises(ValueError):
                direction("mimic4", local, batch)
        with self.assertRaises(ValueError):
            direction("mimic4", local, other, visibility="prospective")
        with self.assertRaises(ValueError):
            list(a.batches("train", batch_size=0))
