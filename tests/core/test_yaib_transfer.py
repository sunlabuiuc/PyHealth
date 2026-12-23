"""ZhaojieC · Synthetic tests for cross-dataset YAIB mortality batches."""

import unittest
from itertools import combinations
from unittest.mock import patch

import numpy as np
import torch

from pyhealth.benchmarks.yaib_transfer import YAIBMortalityTransfer
from pyhealth.processors import JaggedFeatureProcessor
from pyhealth.tasks import YAIBMortalityEICU


def _rows(shift: int = 0) -> list[dict]:
    """Give both datasets the same local IDs, including a second stay."""
    rows = []
    for i in range(11):
        values = np.full((25, 48), np.nan)
        values[:, 22] = 60 + shift + i + np.arange(25)
        values[1, 22] = np.nan
        rows.append(
            {
                "patient_id": str(i % 10),
                "stay_id": i,
                "dynamic": {"time": list(range(25)), "values": values},
                "static": {"values": [[40 + i, i % 2, 170, 60 + i]]},
                "mortality": i % 2,
            }
        )
    return rows


class TestYAIBMortalityTransfer(unittest.TestCase):
    def test_identity_and_order(self) -> None:
        for src, dst in (("mimic4", "eicu"), ("eicu", "mimic4")):
            a, b = _rows(), _rows(10)
            v = YAIBMortalityTransfer(a, b, source=src, seed=42)
            w = YAIBMortalityTransfer(reversed(a), reversed(b), source=src, seed=42)
            groups = []
            for part in ("train", "validation", "source_test", "target_test"):
                self.assertEqual(v.keys(part), w.keys(part))
                groups.append({p for p, _ in v.keys(part)})
            self.assertEqual(list(map(len, groups)), [8, 1, 1, 10])
            for left, right in combinations(groups, 2):
                self.assertTrue(left.isdisjoint(right))
            self.assertEqual(groups[3], {(dst, str(i)) for i in range(10)})
            self.assertEqual(set.union(*groups[:3]), {(src, str(i)) for i in range(10)})
            self.assertEqual(
                sum(len(v.keys(k)) for k in ("train", "validation", "source_test")), 11
            )

    def test_batches(self) -> None:
        for source in ("mimic4", "eicu"):
            view = YAIBMortalityTransfer(_rows(), _rows(10), source=source, seed=42)
            for part in ("train", "validation", "source_test", "target_test"):
                keys = view.keys(part)
                for size in (1, 4, 11, 20):
                    seen = 0
                    for x, y in view.batches(part, batch_size=size):
                        n = min(size, len(keys) - seen)
                        self.assertEqual(set(x), {"dynamic", "static"})
                        self.assertEqual(y.shape, (n, 1))
                        self.assertEqual(y.dtype, torch.float32)
                        self.assertEqual(
                            y.flatten().tolist(),
                            [int(stay[1]) % 2 for _, stay in keys[seen : seen + n]],
                        )
                        self.assertEqual(
                            x["dynamic"][-1].tolist(), list(range(0, 25 * n + 1, 25))
                        )
                        self.assertEqual(x["static"][-1].tolist(), list(range(n + 1)))
                        self.assertEqual(x["dynamic"][0].shape, (25 * n, 48))
                        self.assertEqual(x["static"][0].shape, (n, 4))
                        seen += n
                    self.assertEqual(seen, len(keys))

    def test_only_training_enters_fit(self) -> None:
        original = JaggedFeatureProcessor.fit
        for src in ("mimic4", "eicu"):
            a, b = _rows(), _rows(10)
            calls = []

            def observe(proc, samples, field, calls=calls):
                rows = list(samples)
                self.assertTrue(all(set(r) == {field} for r in rows))
                calls.append((field, [id(r[field]) for r in rows]))
                return original(proc, rows, field)

            with patch.object(JaggedFeatureProcessor, "fit", observe):
                view = YAIBMortalityTransfer(a, b, source=src, seed=42)
                list(view.batches("target_test", batch_size=4))
            local = a if src == "mimic4" else b
            train = [local[int(stay[1])] for _, stay in view.keys("train")]
            self.assertEqual(
                calls, [(k, [id(r[k]) for r in train]) for k in ("dynamic", "static")]
            )
            observed = np.concatenate([r["dynamic"]["values"][:, 22] for r in train])
            target = b if src == "mimic4" else a
            raw = target[0]["dynamic"]["values"][0, 22]
            x, _ = next(view.batches("target_test", batch_size=1))
            self.assertAlmostEqual(
                x["dynamic"][0][0, 22].item(),
                (raw - np.nanmean(observed)) / np.nanstd(observed),
                places=5,
            )

    def test_held_out_changes(self) -> None:
        for src in ("mimic4", "eicu"):
            first = YAIBMortalityTransfer(_rows(), _rows(10), source=src, seed=42)
            a, b = _rows(), _rows(10)
            keep = {s for _, s in first.keys("train")}
            for domain, rows in (("mimic4", a), ("eicu", b)):
                for row in rows:
                    if (domain, str(row["stay_id"])) not in keep:
                        row["dynamic"]["values"][:, 22] = 220
                        row["static"]["values"][0][0] = 98
                        row["mortality"] = 1 - row["mortality"]
            second = YAIBMortalityTransfer(a, b, source=src, seed=42)
            for (x, y), (u, v) in zip(
                first.batches("train", batch_size=4),
                second.batches("train", batch_size=4),
                strict=True,
            ):
                self.assertTrue(torch.equal(y, v))
                for key in x:
                    for t, s in zip(x[key], u[key], strict=True):
                        self.assertTrue(torch.equal(t, s))
            self.assertFalse(
                torch.equal(
                    next(first.batches("target_test", batch_size=5))[1],
                    next(second.batches("target_test", batch_size=5))[1],
                )
            )

    def test_packing_is_independent_of_batch_size(self) -> None:
        for source in ("mimic4", "eicu"):
            view = YAIBMortalityTransfer(_rows(), _rows(10), source=source, seed=1337)
            for part in ("train", "target_test"):
                whole, labels = next(view.batches(part, batch_size=32))
                chunks = list(view.batches(part, batch_size=4))
                self.assertTrue(torch.equal(labels, torch.cat([y for _, y in chunks])))
                for name, packed in whole.items():
                    # Offsets restart at zero in every chunk.
                    for i, payload in enumerate(packed[:-1]):
                        rebuilt = torch.cat([x[name][i] for x, _ in chunks])
                        self.assertTrue(torch.equal(payload, rebuilt))

    def test_reject_invalid_input(self) -> None:
        for bad in (
            {"patient_id": None},
            {"stay_id": "1"},
            {"mortality": True},
            {"mortality": 2},
            {"patient_id": " "},
        ):
            rows = _rows()
            rows[0].update(bad)
            with self.assertRaises(
                TypeError if bad.get("patient_id", "") is None else ValueError
            ):
                YAIBMortalityTransfer(rows, _rows(), source="mimic4", seed=0)
        rows = _rows()
        with self.assertRaises(ValueError):
            YAIBMortalityTransfer(rows, list(rows), source="eicu", seed=0)
        with self.assertRaises(ValueError):
            YAIBMortalityTransfer(_rows()[:2], _rows(), source="mimic4", seed=0)
        with self.assertRaises(ValueError):
            YAIBMortalityTransfer(_rows(), [], source="mimic4", seed=0)
        with (
            patch.object(YAIBMortalityEICU, "DYNAMIC_FEATURES", ["wrong"]),
            self.assertRaises(ValueError),
        ):
            YAIBMortalityTransfer(_rows(), _rows(), source="eicu", seed=0)

    def test_cutoff_shape_and_size(self) -> None:
        for key in ("time", "values"):
            rows = _rows()
            rows[0]["dynamic"][key] = rows[0]["dynamic"][key][:-1]
            with self.assertRaises(ValueError):
                YAIBMortalityTransfer(_rows(), rows, source="mimic4", seed=42)
        view = YAIBMortalityTransfer(_rows(), _rows(), source="eicu", seed=0)
        for size in (0, -1, True):
            with self.assertRaises(ValueError):
                next(view.batches("train", batch_size=size))

    def test_target_writes_through_views(self) -> None:
        for source in ("mimic4", "eicu"):
            for field in ("dynamic", "static"):
                with self.subTest(source=source, field=field):
                    a, b = _rows(), _rows()
                    local, target = (a, b) if source == "mimic4" else (b, a)
                    for left, right in zip(local, target, strict=True):
                        values = np.asarray(left[field]["values"])
                        left[field]["values"] = values
                        right[field]["values"] = values.view()
                        self.assertIsNot(left[field], right[field])
                        self.assertTrue(
                            np.shares_memory(values, right[field]["values"])
                        )
                    view = YAIBMortalityTransfer(
                        iter(a), iter(b), source=source, seed=42
                    )
                    keys = view.keys("train")
                    x, y = next(view.batches("train", batch_size=32))
                    reference = x[field][0].clone()
                    for row in target:
                        row[field]["values"][:] = 200
                    changed, labels = next(view.batches("train", batch_size=32))
                    self.assertEqual(keys, view.keys("train"))
                    self.assertTrue(torch.equal(y, labels))
                    torch.testing.assert_close(
                        changed[field][0], reference, rtol=0, atol=0
                    )

    def test_caller_edits(self) -> None:
        for source in ("mimic4", "eicu"):
            for edit in ("id", "label", "time"):
                with self.subTest(source=source, edit=edit):
                    a, b = _rows(), _rows()
                    view = YAIBMortalityTransfer(
                        iter(a), iter(b), source=source, seed=42
                    )
                    parts = ("train", "validation", "source_test", "target_test")
                    keys = {part: view.keys(part) for part in parts}
                    for row in a + b:
                        if edit == "id":
                            row.update(patient_id="changed", stay_id=-1)
                        elif edit == "label":
                            row["mortality"] = 1 - row["mortality"]
                        else:
                            row["dynamic"]["time"][-1] = 27
                    for part in parts:
                        self.assertEqual(view.keys(part), keys[part])
                        x, y = next(view.batches(part, batch_size=32))
                        self.assertEqual(
                            y.flatten().tolist(),
                            [int(stay[1]) % 2 for _, stay in keys[part]],
                        )
                        self.assertEqual(
                            x["dynamic"][-2].flatten().tolist(),
                            list(range(25)) * len(keys[part]),
                        )
