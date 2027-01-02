"""Exercise native task tails using explicitly synthetic upstream intermediates."""

import unittest
from contextlib import ExitStack
from copy import deepcopy
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import polars as pl
import torch

from pyhealth.benchmarks.yaib_sepsis_transfer import TASKS, Transfer, validate


def generate(domain, onset, end, sid, sample=True, marker=0):
    task = TASKS[domain]()
    stays = pl.DataFrame({"stay_id": [sid], "end": [end]})
    hourly = pl.DataFrame(
        {
            "stay_id": [sid] * (end + 1),
            "hour": list(range(end + 1)),
            "feature": [0] * (end + 1),
            "value": [float(marker + i) for i in range(end + 1)],
        }
    )
    static = {sid: [float(marker + i) for i in range(4)]}
    h = onset if onset is not None else 10
    injected = {
        "_stays": stays,
        "_base_cohort": (stays, hourly, static),
        "_static": static,
        "_sofa_inputs": {},
        "_vasopressors": {},
        "_ventilated_hours": {},
        "_intubated_hours": {},
        "_icu_deaths": {},
        "_continuous_antibiotics": {sid: [h]} if onset is not None else {},
        "_sofa": (np.array([h - 1, h]), np.array([0.0, 2.0])),
    }
    if domain == "mimic4":
        injected["_sample_hours"] = {sid: [h]} if sample else {}
    with ExitStack() as stack:
        for method, answer in injected.items():
            stack.enter_context(patch.object(task, method, return_value=answer))
        return task(SimpleNamespace(patient_id=str(sid)))


def row(*args, **kwargs):
    (result,) = generate(*args, **kwargs)
    return result


class Checks(unittest.TestCase):
    def test_blocker(self):
        a, b = [row(k, 10, 20, 1, sample=False) for k in TASKS]
        self.assertEqual(sum(np.ravel(a["sepsis"]["values"])), 0)
        self.assertEqual(sum(np.ravel(b["sepsis"]["values"])), 13)
        self.assertEqual([len(r["dynamic"]["time"]) for r in (a, b)], [21, 17])
        self.assertEqual([r["sepsis"]["values"][4] for r in (a, b)], [[0.0], [1.0]])

    def test_anchor(self):
        m = TASKS["mimic4"]
        for ab, s, expected in [
            (10, 34, 10),
            (10, 35, None),
            (82, 10, 10),
            (83, 10, None),
            (10, 10, 10),
        ]:
            self.assertEqual(m._suspected_infection([ab], [s]), expected)
        self.assertEqual(TASKS["eicu"]._suspected_infection([20, 10]), 10)
        for cls in TASKS.values():
            for hours, expected in [([2, 74], 74), ([1, 74], None), ([2, 75], None)]:
                self.assertEqual(
                    cls._sepsis_onset(np.array(hours), np.array([0, 2]), 50), expected
                )
            self.assertIsNone(
                cls._sepsis_onset(np.array([2, 74]), np.array([0, 1]), 50)
            )

    def test_censor(self):
        for k in TASKS:
            for h in (-1, 0, 5):
                self.assertEqual(generate(k, h, 20, 1), [])
            for h, end, last, positive in [
                (6, 20, 12, range(13)),
                (10, 20, 16, range(4, 17)),
                (10, 10, 10, range(4, 11)),
                (11, 10, 10, []),
                (168, 180, 168, range(162, 169)),
                (169, 180, 168, []),
                (None, 180, 168, []),
            ]:
                r = row(k, h, end, 1)
                self.assertEqual(r["dynamic"]["time"], list(range(last + 1)))
                self.assertEqual(
                    np.flatnonzero(np.ravel(r["sepsis"]["values"])).tolist(),
                    list(positive),
                )

    def test_both(self):
        for src in TASKS:
            train = [row(src, None, 8, 1), row(src, 6, 14, 2)]
            transfer = Transfer(src, train)
            dst = transfer.target
            rows = [row(dst, 10, 20, 1), row(dst, None, 7, 2, marker=50)]
            b = transfer.batch(dst, rows)
            self.assertEqual(b["valid"].sum(1).tolist(), [17, 8])
            expected = {
                (dst, str(i), str(i), h): int(i == 1 and 4 <= h <= 16)
                for i, n in [(1, 17), (2, 8)]
                for h in range(n)
            }

            def decode(batch):
                return dict(
                    zip(
                        batch["keys"],
                        batch["labels"][batch["valid"]].flatten().tolist(),
                        strict=True,
                    )
                )

            self.assertEqual(decode(b), expected)
            b["labels"][~b["valid"]] = float("nan")
            self.assertEqual(decode(b), expected)
            self.assertEqual(decode(transfer.batch(dst, rows[::-1])), expected)
            rev = transfer.batch(dst, rows[::-1])
            for field in ("dynamic", "static", "feature_mask", "valid"):
                self.assertTrue(torch.equal(b[field], rev[field].flip(0)))
            self.assertLess(b["dynamic"][0, 0, 0], b["dynamic"][1, 0, 0])
            self.assertEqual(int((~b["valid"]).sum()), 9)
            self.assertTrue(
                torch.equal(
                    b["dynamic"][0], transfer.batch(dst, rows[:1])["dynamic"][0]
                )
            )
            with self.assertRaises(ValueError):
                transfer.batch(src, rows)

    def test_exclusions(self):
        start = datetime(2000, 1, 1)
        for cls in TASKS.values():
            task = cls()
            for age, end, n, keep in [
                (18, 6, 4, 1),
                (17, 6, 4, 0),
                (18, 5, 4, 0),
                (18, 6, 3, 0),
                (18, 15, 4, 1),
                (18, 16, 4, 0),
                (18, 6, 0, 1),
            ]:
                stays = pl.DataFrame(
                    {
                        "stay_id": [1],
                        "intime": [start],
                        "outtime": [start + timedelta(hours=end)],
                        "los_hours": [float(end)],
                        "end": [end],
                    }
                )
                obs = pl.DataFrame(
                    {"stay_id": [1] * n, "hour": list(range(n))},
                    schema={"stay_id": pl.Int64, "hour": pl.Int64},
                )
                with (
                    patch.object(task, "_static", return_value={1: [age, 0, 0, 0]}),
                    patch.object(task, "_measurements", return_value=None),
                    patch.object(task, "_hourly", return_value=obs),
                ):
                    kept, _, _ = task._base_cohort(None, stays)
                    self.assertEqual(kept.height, keep)

    def test_source(self):
        def constant(domain, sid, v):
            r = row(domain, None, 7, sid)
            r["dynamic"]["values"][:, 0] = v
            r["static"]["values"][0][0] = v
            return r

        for src in TASKS:
            train = [constant(src, 1, 0), constant(src, 2, 2)]
            tr = Transfer(src, train)
            dst = tr.target
            target = constant(dst, 1, 1)
            before = tr.batch(dst, [target])
            mixed = tr.batch(dst, [target, constant(dst, 2, 100000)])
            after = tr.batch(dst, [target])
            shifted = Transfer(src, [constant(src, 1, 10), constant(src, 2, 12)]).batch(
                dst, [target]
            )
            for field in ("dynamic", "static"):
                self.assertEqual(before[field].reshape(-1)[0].item(), 0)
                self.assertLess(shifted[field].reshape(-1)[0].item(), 0)
                self.assertTrue(torch.equal(before[field][0], mixed[field][0]))
                self.assertTrue(torch.equal(before[field], after[field]))
            tr.batch(src, [constant(src, 3, 1)])
            overlap = constant(src, 4, 1)
            overlap["patient_id"] = "1"
            with self.assertRaises(ValueError):
                tr.batch(src, [overlap])
            with self.assertRaises(ValueError):
                tr.batch(dst, train)

    def test_corruption(self):
        for src in TASKS:
            tr = Transfer(src, [row(src, None, 7, 1)])
            dst = tr.target
            a, b = row(dst, None, 12, 2), row(dst, 6, 12, 3)
            for rows in ([a, a], []):
                with self.assertRaises(ValueError):
                    validate(rows)
            for field, v in [
                ("time", [1] * 13),
                ("values", [[float("nan")]] * 13),
                ("values", [[0]] * 12),
                ("values", [[-1]] * 13),
            ]:
                bad = deepcopy(a)
                bad["sepsis"][field] = v
                with self.assertRaises(ValueError):
                    tr.batch(dst, [bad])
            collate = tr.labels.collate

            def broken(items, mode, collate=collate):
                y, t, o = collate(items)
                if mode == "swap":
                    y = y.roll(13, 0)
                elif mode == "time":
                    t = t + 1
                else:
                    o = o.clone()
                    o[1] -= 1
                return y, t, o

            for mode in ("swap", "time", "offset"):
                with (
                    patch.object(
                        tr.labels,
                        "collate",
                        side_effect=lambda items, mode=mode: broken(items, mode),
                    ),
                    self.assertRaises(ValueError),
                ):
                    tr.batch(dst, [a, b])

    def test_hospitals(self):
        task = TASKS["eicu"]()
        frame = pl.DataFrame(
            {
                "patient_id": ["a", "b", "c"],
                "event_type": ["patient"] * 3,
                "timestamp": [datetime(2000, 1, 1)] * 3,
                "patient/patientunitstayid": [1, 2, 3],
                "patient/unitdischargeoffset": [359, 360, 420],
                "patient/hospitalid": [11, 11, 22],
                "patient/unitdischargestatus": ["Alive"] * 3,
            }
        )
        with patch.object(task, "_has_outcome", return_value={1: True}):
            self.assertEqual(task._low_prevalence_stays(frame.lazy()), {3})
        with patch.object(task, "_has_outcome", return_value={}):
            self.assertEqual(task._low_prevalence_stays(frame.lazy()), {1, 2, 3})


if __name__ == "__main__":
    unittest.main(verbosity=2)
