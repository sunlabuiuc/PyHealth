import logging
import unittest
from collections import Counter
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from datasets import Dataset

try:
    from datasets import Dataset

    HAS_DATASETS = True
except ImportError:  # pragma: no cover
    HAS_DATASETS = False

from pyhealth.datasets import split_by_label, split_by_multilabel


def load_tests(loader, tests, pattern):
    """Run the hf_splitter module doctests alongside the unit tests."""
    if HAS_DATASETS:
        import doctest

        from pyhealth.datasets import hf_splitter

        tests.addTests(doctest.DocTestSuite(hf_splitter))
    return tests


@unittest.skipUnless(HAS_DATASETS, "the `datasets` package is not installed")
class TestSplitByLabel(unittest.TestCase):
    def setUp(self):
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        self.ds = Dataset.from_dict(
            {
                "text": [f"s{i}" for i in range(60)],
                "label": [i % 3 for i in range(60)],
            }
        )

    def _rows(self, splits):
        rows = []
        for part in splits.values():
            rows.extend(part["text"])
        return rows

    def test_balanced_stratification(self):
        splits = split_by_label(self.ds, seed=1)
        self.assertEqual(list(splits), ["train", "val", "test"])
        self.assertEqual([len(p) for p in splits.values()], [48, 6, 6])
        expected = [
            [(0, 16), (1, 16), (2, 16)],
            [(0, 2), (1, 2), (2, 2)],
            [(0, 2), (1, 2), (2, 2)],
        ]
        for part, exp in zip(splits.values(), expected):
            self.assertEqual(sorted(Counter(part["label"]).items()), exp)

    def test_disjoint_and_complete(self):
        splits = split_by_label(self.ds, seed=3)
        self.assertEqual(sorted(self._rows(splits)), sorted(self.ds["text"]))

    def test_seed_determinism(self):
        a = split_by_label(self.ds, seed=7)
        b = split_by_label(self.ds, seed=7)
        self.assertEqual(
            [list(p["text"]) for p in a.values()],
            [list(p["text"]) for p in b.values()],
        )

    def test_custom_names_from_mapping(self):
        splits = split_by_label(
            self.ds, {"fit": 0.5, "tune": 0.25, "eval": 0.25}, seed=1
        )
        self.assertEqual(list(splits), ["fit", "tune", "eval"])

    def test_sequence_names_by_length(self):
        self.assertEqual(
            list(split_by_label(self.ds, [0.6, 0.4], seed=1)),
            ["train", "test"],
        )
        self.assertEqual(
            list(split_by_label(self.ds, [0.6, 0.2, 0.2], seed=1)),
            ["train", "val", "test"],
        )

    def test_string_label_key(self):
        ds = Dataset.from_dict(
            {
                "text": [f"s{i}" for i in range(30)],
                "severity": ["mild", "severe", "moderate"] * 10,
            }
        )
        splits = split_by_label(
            ds,
            {"train": 0.5, "test": 0.5},
            label_key="severity",
            seed=0,
        )
        for part in splits.values():
            self.assertEqual(
                sorted(Counter(part["severity"])),
                ["mild", "moderate", "severe"],
            )

    def test_get_index(self):
        splits = split_by_label(self.ds, seed=1, get_index=True)
        for part in splits.values():
            self.assertIsInstance(part, np.ndarray)
        self.assertEqual(sum(len(p) for p in splits.values()), 60)

    def test_two_rows_per_label_enforces_global_split_sizes(self):
        # per-stratum ceil drains 2-row strata into train (20/0/0); the
        # global allocation policy must refill the holdouts to 16/2/2
        ds = Dataset.from_dict(
            {
                "text": [f"s{i}" for i in range(20)],
                "label": [i % 10 for i in range(20)],
            }
        )
        parts = split_by_label(ds, seed=7, get_index=True)
        self.assertEqual([len(p) for p in parts.values()], [16, 2, 2])
        merged = np.concatenate(list(parts.values()))
        self.assertEqual(sorted(merged.tolist()), list(range(20)))
        labels = ds["label"]
        for name in ("val", "test"):
            self.assertGreater(len(parts[name]), 0)
            # fills prefer distinct labels, so each holdout is all-distinct
            self.assertEqual(len({labels[i] for i in parts[name]}), 2)

    def test_fill_is_seed_deterministic(self):
        ds = Dataset.from_dict(
            {
                "text": [f"s{i}" for i in range(20)],
                "label": [i % 10 for i in range(20)],
            }
        )
        a = split_by_label(ds, seed=7, get_index=True)
        b = split_by_label(ds, seed=7, get_index=True)
        self.assertEqual([len(p) for p in a.values()], [16, 2, 2])
        self.assertEqual(
            [list(p) for p in a.values()],
            [list(p) for p in b.values()],
        )

    def test_shuffle_false_fill_is_seed_free(self):
        ds = Dataset.from_dict(
            {
                "text": [f"s{i}" for i in range(20)],
                "label": [i % 10 for i in range(20)],
            }
        )
        a = split_by_label(ds, shuffle=False, seed=1, get_index=True)
        b = split_by_label(ds, shuffle=False, seed=2, get_index=True)
        self.assertEqual([len(p) for p in a.values()], [16, 2, 2])
        self.assertEqual(
            [list(p) for p in a.values()],
            [list(p) for p in b.values()],
        )
        for part in a.values():
            self.assertEqual(list(part), sorted(part))
        merged = sorted(int(i) for part in a.values() for i in part)
        self.assertEqual(merged, list(range(20)))

    def test_zero_fraction_gets_no_remainder(self):
        ds = Dataset.from_dict(
            {
                "text": [f"s{i}" for i in range(21)],
                "label": [i % 10 for i in range(21)],
            }
        )
        for stratify in (True, False):
            parts = split_by_label(
                ds,
                [0.8, 0.2, 0.0],
                stratify=stratify,
                seed=7,
                get_index=True,
            )
            self.assertEqual(
                [len(p) for p in parts.values()], [16, 5, 0], stratify
            )
            merged = sorted(int(i) for part in parts.values() for i in part)
            self.assertEqual(merged, list(range(21)))

    def test_zero_fraction_in_middle_keeps_rows(self):
        ds = Dataset.from_dict(
            {
                "text": [f"s{i}" for i in range(21)],
                "label": [i % 10 for i in range(21)],
            }
        )
        for stratify in (True, False):
            parts = split_by_label(
                ds,
                [0.8, 0.0, 0.2],
                stratify=stratify,
                seed=7,
                get_index=True,
            )
            self.assertEqual(
                [len(p) for p in parts.values()], [16, 0, 5], stratify
            )
            merged = sorted(int(i) for part in parts.values() for i in part)
            self.assertEqual(merged, list(range(21)))

    def test_explicit_zero_fraction_does_not_warn(self):
        ds = Dataset.from_dict(
            {
                "text": [f"s{i}" for i in range(21)],
                "label": [i % 10 for i in range(21)],
            }
        )
        logging.disable(logging.NOTSET)
        with self.assertNoLogs(
            "pyhealth.datasets.hf_splitter", level="WARNING"
        ):
            parts = split_by_label(
                ds,
                [0.8, 0.2, 0.0],
                stratify=True,
                seed=7,
                get_index=True,
            )
        self.assertEqual([len(p) for p in parts.values()], [16, 5, 0])

    def test_zero_fraction_last_stratified_per_stratum_remainder(self):
        ds = Dataset.from_dict(
            {
                "text": [f"s{i}" for i in range(50)],
                "label": [i % 10 for i in range(50)],
            }
        )
        parts = split_by_label(
            ds,
            {"train": 0.4, "val": 0.6, "test": 0.0},
            stratify=True,
            seed=42,
            get_index=True,
        )
        self.assertEqual([len(p) for p in parts.values()], [20, 30, 0])
        merged = sorted(int(i) for part in parts.values() for i in part)
        self.assertEqual(merged, list(range(50)))

    def test_datasetdict_enforces_global_split_sizes(self):
        ds = Dataset.from_dict(
            {
                "text": [f"sentence {i}" for i in range(20)],
                "label": [i % 10 for i in range(20)],
            }
        )
        splits = split_by_label(ds, seed=7)
        self.assertEqual(list(splits.keys()), ["train", "val", "test"])
        self.assertEqual([len(part) for part in splits.values()], [16, 2, 2])
        texts = [row for part in splits.values() for row in part["text"]]
        self.assertEqual(sorted(texts), sorted(ds["text"]))
        for name in ("val", "test"):
            self.assertEqual(len({l for l in splits[name]["label"]}), 2)

    def test_infeasible_fraction_non_stratified_warns(self):
        ds = Dataset.from_dict(
            {
                "text": [f"s{i}" for i in range(10)],
                "label": [i % 2 for i in range(10)],
            }
        )
        ratios = {"train": 0.99, "val": 0.005, "test": 0.005}
        logging.disable(logging.NOTSET)
        with self.assertLogs(
            "pyhealth.datasets.hf_splitter", level="WARNING"
        ) as captured:
            parts = split_by_label(
                ds, ratios, stratify=False, seed=7, get_index=True
            )
        self.assertEqual([len(p) for p in parts.values()], [9, 0, 1])
        self.assertTrue(any("val" in message for message in captured.output))

    def test_four_split_fill(self):
        ds = Dataset.from_dict(
            {
                "text": [f"s{i}" for i in range(20)],
                "label": [i % 10 for i in range(20)],
            }
        )
        parts = split_by_label(
            ds, [0.7, 0.1, 0.1, 0.1], seed=7, get_index=True
        )
        self.assertEqual(
            list(parts.keys()), ["train", "val", "test", "cal"]
        )
        self.assertEqual([len(p) for p in parts.values()], [14, 2, 2, 2])
        merged = sorted(int(i) for part in parts.values() for i in part)
        self.assertEqual(merged, list(range(20)))

    def test_singleton_strata_fill(self):
        ds = Dataset.from_dict(
            {
                "text": [f"s{i}" for i in range(20)],
                "label": [i for i in range(20)],
            }
        )
        parts = split_by_label(ds, seed=7, get_index=True)
        self.assertEqual([len(p) for p in parts.values()], [16, 2, 2])
        merged = sorted(int(i) for part in parts.values() for i in part)
        self.assertEqual(merged, list(range(20)))

    def test_infeasible_fraction_warns_and_stays_empty(self):
        ds = Dataset.from_dict(
            {
                "text": [f"s{i}" for i in range(10)],
                "label": [i % 2 for i in range(10)],
            }
        )
        logging.disable(logging.NOTSET)
        with self.assertLogs("pyhealth.datasets.hf_splitter", level="WARNING"):
            splits = split_by_label(
                ds, {"train": 0.99, "val": 0.005, "test": 0.005}, seed=1
            )
        self.assertEqual(len(splits["train"]), 9)
        self.assertEqual(len(splits["val"]), 0)
        self.assertEqual(len(splits["test"]), 1)

    def test_no_stratify(self):
        splits = split_by_label(self.ds, stratify=False, seed=1)
        self.assertEqual(sum(len(p) for p in splits.values()), 60)

    def test_shuffle_false_is_sorted_and_seed_free(self):
        a = split_by_label(self.ds, seed=1, shuffle=False)
        b = split_by_label(self.ds, seed=2, shuffle=False)
        idxs = lambda p: [int(t[1:]) for t in p["text"]]
        for part in a.values():
            self.assertEqual(idxs(part), sorted(idxs(part)))
        self.assertEqual(
            [idxs(p) for p in a.values()], [idxs(p) for p in b.values()]
        )

    def test_invalid_ratios(self):
        not_ratios: Any = "abc"
        empty_name: Any = {"": 0.5, "a": 0.5}
        with self.assertRaises(ValueError):
            split_by_label(self.ds, [0.5, 0.4])
        with self.assertRaises(TypeError):
            split_by_label(self.ds, not_ratios)
        with self.assertRaises(TypeError):
            split_by_label(self.ds, empty_name)

    def test_missing_label_key(self):
        with self.assertRaises(ValueError):
            split_by_label(self.ds, label_key="nope")


@unittest.skipUnless(HAS_DATASETS, "the `datasets` package is not installed")
class TestSplitByMultilabel(unittest.TestCase):
    def setUp(self):
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        labels = [
            ["a"],
            ["a", "b"],
            ["b"],
            ["b"],
            ["c"],
            ["a", "c"],
            ["a"],
            ["b", "c"],
            ["a", "b"],
            ["c"],
            ["a"],
            ["b"],
        ] * 4
        self.ds = Dataset.from_dict(
            {"text": [f"t{i}" for i in range(48)], "label": labels}
        )
        self.ratios = {"train": 0.6, "val": 0.2, "test": 0.2}

    def _labels(self, part):
        return {l for row in part["label"] for l in row}

    def test_coverage_and_disjointness(self):
        splits = split_by_multilabel(self.ds, self.ratios, seed=5)
        rows = []
        for part in splits.values():
            rows.extend(part["text"])
        self.assertEqual(sorted(rows), sorted(self.ds["text"]))

    def test_label_coverage_in_every_split(self):
        splits = split_by_multilabel(self.ds, self.ratios, seed=5)
        for part in splits.values():
            self.assertLessEqual({"a", "b", "c"}, self._labels(part))

    def test_seed_determinism(self):
        a = split_by_multilabel(self.ds, self.ratios, seed=9)
        b = split_by_multilabel(self.ds, self.ratios, seed=9)
        self.assertEqual(
            [list(p["text"]) for p in a.values()],
            [list(p["text"]) for p in b.values()],
        )

    def test_rebalance_moves_missing_label(self):
        labels = (
            [["a"]] * 10
            + [["b"]] * 10
            + [["b"]] * 19
            + [["a", "z"]]
        )
        ds = Dataset.from_dict(
            {"text": [f"t{i}" for i in range(40)], "label": labels}
        )
        baseline = split_by_multilabel(
            ds,
            {"train": 0.6, "val": 0.2, "test": 0.2},
            min_combination=1,
            seed=2,
        )
        self.assertIn("z", self._labels(baseline["train"]))
        self.assertNotIn("z", self._labels(baseline["test"]))
        balanced = split_by_multilabel(
            ds,
            {"train": 0.6, "val": 0.2, "test": 0.2},
            split_preference=("test", "val", "train"),
            move_portion=1.0,
            min_combination=1,
            seed=2,
        )
        self.assertIn("z", self._labels(balanced["test"]))
        self.assertNotIn("z", self._labels(balanced["train"]))
        rows = []
        for part in balanced.values():
            rows.extend(part["text"])
        self.assertEqual(sorted(rows), sorted(ds["text"]))

    def test_iterstrat_engine_requires_package(self):
        try:
            import iterstrat  # noqa: F401
        except ImportError:
            with self.assertRaises(ImportError):
                split_by_multilabel(self.ds, engine="iterstrat")

    def test_zero_fraction_kept_empty_by_iterstrat_engine(self):
        try:
            import iterstrat  # noqa: F401
        except ImportError:
            self.skipTest("the `iterstrat` module is not installed")
        ratios = {"train": 0.8, "val": 0.2, "test": 0.0}
        for engine in ("iterstrat", "auto"):
            with self.subTest(engine=engine):
                parts = split_by_multilabel(
                    self.ds, ratios, engine=engine, seed=3, get_index=True
                )
                self.assertEqual(
                    [len(parts[n]) for n in ("train", "val", "test")],
                    [39, 9, 0],
                )
                merged = sorted(int(i) for part in parts.values() for i in part)
                self.assertEqual(merged, list(range(48)))

    def test_invalid_options(self):
        bad_pref: Any = "trainval"
        with self.assertRaises(ValueError):
            split_by_multilabel(
                self.ds, split_preference=("train", "nope")
            )
        with self.assertRaises(TypeError):
            split_by_multilabel(self.ds, split_preference=bad_pref)
        with self.assertRaises(ValueError):
            split_by_multilabel(self.ds, move_portion=1.5)
        with self.assertRaises(ValueError):
            split_by_multilabel(self.ds, min_combination=0)
        with self.assertRaises(ValueError):
            split_by_multilabel(self.ds, engine="bogus")


if __name__ == "__main__":
    unittest.main()
