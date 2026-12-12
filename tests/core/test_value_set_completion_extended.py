"""Tests for the ValueSetCompletionExtended task.

Author: Satvik Vejendla (NetID: satvikv2)

Six synthetic value sets, written to a temporary directory, and a
bag-of-words stub encoder, so no network access or model download. The
fixture has one pair of value sets with the same title (two versions of
"asthma diagnosis") to exercise the leakage checks, and one target
("hypertension kidney disorder") whose neighbors miss a code that title
matching can find.
"""

import json
import shutil
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from pyhealth.datasets import VSACDataset
from pyhealth.tasks import (
    ValueSetCompletion,
    ValueSetCompletionExtended,
    build_retrieval_index,
)
from pyhealth.tasks.value_set_completion import FEATURES
from pyhealth.tasks.value_set_completion_extended import normalize_title

ICD10 = "http://hl7.org/fhir/sid/icd-10-cm"
RXNORM = "http://www.nlm.nih.gov/research/umls/rxnorm"

# code -> (system, display)
CODES = {
    "J45.0": (ICD10, "asthma attack"),
    "J45.9": (ICD10, "asthma unspecified"),
    "J45.1": (ICD10, "asthma mild"),
    "J44.9": (ICD10, "copd"),
    "745679": (RXNORM, "albuterol inhaler"),
    "895994": (RXNORM, "budesonide controller"),
    "I10": (ICD10, "hypertension essential"),
    "I11.9": (ICD10, "hypertensive heart"),
    "I12.9": (ICD10, "hypertensive kidney"),
    "N18.9": (ICD10, "kidney chronic"),
    "314076": (RXNORM, "lisinopril"),
}

# oid -> (title, split, codes)
VALUE_SETS = {
    "1.1-20240101": ("asthma diagnosis", "train", ["J45.0", "J45.9", "J44.9"]),
    "1.2-20240101": ("Asthma, Diagnosis", "corpus", ["J45.0", "J45.9", "J45.1"]),
    "1.3-20240101": ("asthma medications", "corpus", ["745679", "895994", "J45.0"]),
    "1.4-20240101": (
        "hypertension kidney disorder",
        "test",
        ["I10", "I11.9", "I12.9"],
    ),
    "1.5-20240101": ("kidney disease", "corpus", ["N18.9", "I12.9"]),
    "1.6-20240101": ("blood pressure drugs", "corpus", ["I10", "314076"]),
}
ASTHMA, ASTHMA_COPY, ASTHMA_MEDS = "1.1-20240101", "1.2-20240101", "1.3-20240101"
HTN_KIDNEY, KIDNEY = "1.4-20240101", "1.5-20240101"

# One dimension per word in the fixture, so similarities are exact.
WORDS = sorted(
    {
        word
        for text in [t for t, _, _ in VALUE_SETS.values()]
        + [d for _, d in CODES.values()]
        for word in normalize_title(text).split()
    }
)


def stub_encoder(texts: Sequence[str]) -> np.ndarray:
    """Unit-norm bag of words; cosine similarity counts shared words."""
    vecs = np.zeros((len(texts), len(WORDS)), dtype=np.float32)
    for i, text in enumerate(texts):
        for word in normalize_title(text).split():
            vecs[i, WORDS.index(word)] += 1.0
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.where(norms == 0, 1.0, norms)


def write_value_sets(root: Path, value_sets: dict[str, tuple]) -> None:
    """Writes one expansion file per value set and a split manifest.

    Args:
        root: Dataset root to create.
        value_sets: ``oid -> (title, split, [(code, system, display), ...])``.
    """
    exp_dir = root / "expansions"
    exp_dir.mkdir(parents=True)
    manifest = []
    for oid, (title, split, codes) in value_sets.items():
        resource = {
            "resourceType": "ValueSet",
            "id": oid,
            "title": title,
            "version": "20240101",
            "expansion": {
                "total": len(codes),
                "contains": [
                    {"system": system, "code": code, "display": display}
                    for code, system, display in codes
                ],
            },
        }
        (exp_dir / f"{oid}.json").write_text(json.dumps(resource))
        manifest.append({"oid": oid, "split": split, "type": "", "publisher": "X"})
    (root / "split_manifest.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in manifest)
    )


def write_fixture(root: Path) -> None:
    """Writes the shared fixture: VALUE_SETS with the displays in CODES."""
    write_value_sets(
        root,
        {
            oid: (title, split, [(c, *CODES[c]) for c in codes])
            for oid, (title, split, codes) in VALUE_SETS.items()
        },
    )


_SHARED: dict = {}
# A threaded Dask cluster keeps dataset building well under a second.
_THREADED_DASK = mock.patch(
    "pyhealth.datasets.base_dataset.in_notebook", return_value=True
)


def setUpModule() -> None:
    """Builds the dataset and retrieval index once for every test."""
    _THREADED_DASK.start()
    tmp = Path(tempfile.mkdtemp())
    write_fixture(tmp / "vsac")
    dataset = VSACDataset(root=str(tmp / "vsac"), cache_dir=tmp / "cache")
    index_dir = build_retrieval_index(dataset, stub_encoder, str(tmp / "index"), 5)
    _SHARED.update(tmp=tmp, dataset=dataset, index_dir=index_dir)


def tearDownModule() -> None:
    """Removes the temporary directory and restores process-based Dask."""
    _THREADED_DASK.stop()
    shutil.rmtree(_SHARED["tmp"], ignore_errors=True)


class TestValueSetCompletionExtended(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = _SHARED["dataset"]
        cls.index_dir = _SHARED["index_dir"]

    def samples_for(self, oid: str, **task_args: Any) -> dict[str, dict]:
        """Runs the task on one value set; returns samples keyed by code."""
        task_args = {"k": 1, "target_splits": ("train", "test"), **task_args}
        task = ValueSetCompletionExtended(self.index_dir, **task_args)
        return {s["code"]: s for s in task(self.dataset.get_patient(oid))}

    def test_normalize_title(self):
        self.assertEqual(normalize_title("Asthma, Diagnosis"), "asthma diagnosis")
        self.assertEqual(normalize_title("  Type-2   DM "), "type 2 dm")

    def test_defaults_match_parent_task(self):
        for oid in (ASTHMA, HTN_KIDNEY):
            parent = ValueSetCompletion(self.index_dir, k=2)(
                self.dataset.get_patient(oid)
            )
            extended = self.samples_for(oid, k=2)
            self.assertEqual(len(parent), len(extended))
            for sample in parent:
                mine = extended[sample["code"]]
                self.assertEqual(mine["label"], sample["label"])
                for name in FEATURES:
                    np.testing.assert_allclose(mine[name], sample[name])

    def test_same_title_neighbor_retrieved_by_default(self):
        samples = self.samples_for(ASTHMA)
        # The other "asthma diagnosis" version is the nearest neighbor.
        self.assertEqual(set(samples), {"J45.0", "J45.9", "J45.1"})
        self.assertAlmostEqual(float(samples["J45.0"]["score"][0]), 1.0, places=5)

    def test_exclude_same_title_skips_copy(self):
        samples = self.samples_for(ASTHMA, exclude_same_title=True)
        # The next neighbor, "asthma medications", takes the copy's place.
        self.assertEqual(set(samples), {"745679", "895994", "J45.0"})
        self.assertAlmostEqual(float(samples["J45.0"]["score"][0]), 0.5, places=5)
        self.assertEqual(samples["J45.0"]["n_neighbors"], 1)

    def test_max_neighbor_score_skips_copy(self):
        samples = self.samples_for(ASTHMA, max_neighbor_score=0.99)
        self.assertEqual(set(samples), {"745679", "895994", "J45.0"})

    def test_votes_count_neighbors_holding_code(self):
        samples = self.samples_for(ASTHMA, k=2, features=[*FEATURES, "votes"])
        self.assertEqual(samples["J45.0"]["n_votes"], 2)
        self.assertEqual(samples["J45.9"]["n_votes"], 1)
        self.assertEqual(samples["J45.0"]["n_neighbors"], 2)
        self.assertAlmostEqual(float(samples["J45.0"]["votes"][0]), 1.0)
        self.assertAlmostEqual(float(samples["J45.9"]["votes"][0]), 0.5)
        # The best-scoring neighbor still sets the score.
        self.assertAlmostEqual(float(samples["J45.0"]["score"][0]), 1.0, places=5)

    def test_title_match_adds_missed_code(self):
        features = [*FEATURES, "title_match_score", "from_retrieval"]
        retrieved = self.samples_for(HTN_KIDNEY)
        self.assertEqual(set(retrieved), {"N18.9", "I12.9"})
        samples = self.samples_for(HTN_KIDNEY, title_match_n=1, features=features)
        self.assertEqual(set(samples), {"N18.9", "I12.9", "I10"})
        added = samples["I10"]
        self.assertEqual(added["label"], 1)
        self.assertEqual(float(added["from_retrieval"][0]), 0.0)
        self.assertEqual(float(added["score"][0]), 0.0)
        self.assertEqual(added["n_votes"], 0)
        self.assertGreater(float(added["title_match_score"][0]), 0.4)
        self.assertEqual(float(samples["I12.9"]["from_retrieval"][0]), 1.0)

    def test_title_match_never_uses_target_codes(self):
        samples = self.samples_for(HTN_KIDNEY, title_match_n=20)
        # I11.9 belongs only to the target, so it would be a leak.
        self.assertNotIn("I11.9", samples)
        self.assertIn("I10", samples)

    def test_title_match_respects_excluded_neighbors(self):
        samples = self.samples_for(ASTHMA, exclude_same_title=True, title_match_n=20)
        # J45.1 and J45.9 are held only by the target and its same-title copy.
        self.assertNotIn("J45.1", samples)
        self.assertNotIn("J45.9", samples)
        self.assertEqual(samples["J45.0"]["label"], 1)

    def test_feature_selection_and_schema(self):
        task = ValueSetCompletionExtended(
            self.index_dir, k=1, features=["votes", "score"]
        )
        self.assertEqual(list(task.input_schema), ["score", "votes"])
        sample = task(self.dataset.get_patient(ASTHMA))[0]
        self.assertNotIn("title_embedding", sample)
        self.assertEqual(sample["votes"].shape, (1,))

    def test_non_target_split_skipped(self):
        self.assertEqual(self.samples_for(KIDNEY), {})

    def test_options_change_task_cache_key(self):
        base = vars(ValueSetCompletionExtended(self.index_dir, k=1))
        for args in (
            {"exclude_same_title": True},
            {"max_neighbor_score": 0.9},
            {"title_match_n": 5},
        ):
            self.assertNotEqual(
                base, vars(ValueSetCompletionExtended(self.index_dir, k=1, **args))
            )

    def test_invalid_arguments(self):
        for args in (
            {"features": []},
            {"features": ["bogus"]},
            {"title_match_n": -1},
            {"max_neighbor_score": 1.5},
            {"k": 0},
            {"k": 6},
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                ValueSetCompletionExtended(self.index_dir, **args)
        with self.assertRaises(FileNotFoundError):
            ValueSetCompletionExtended(str(_SHARED["tmp"] / "missing"))

    def test_set_task_with_manifest_split(self):
        task = ValueSetCompletionExtended(
            self.index_dir,
            k=2,
            exclude_same_title=True,
            title_match_n=2,
            features=[*FEATURES, "votes", "title_match_score", "from_retrieval"],
        )
        # The fixture has no validation set, so the samples stay in one part.
        samples = self.dataset.set_task(task, num_workers=1)
        self.assertEqual({s["patient_id"] for s in samples}, {ASTHMA, HTN_KIDNEY})
        self.assertEqual(samples[0]["votes"].shape, (1,))
        self.assertEqual(samples[0]["title_embedding"].shape, (len(WORDS),))
        self.assertIn(int(samples[0]["n_votes"]), (0, 1, 2))
        positives = sum(float(s["label"]) for s in samples)
        self.assertGreater(positives, 0)
        self.assertLess(positives, len(samples))


class TestTitleMatchDisplayInvariance(unittest.TestCase):
    """Title matching must not read the excluded target's display names.

    The target and an allowed corpus set both hold N17.9. Only the target's
    display for it differs between the two indexes: one names it like the
    target's title, the other gives it an unrelated word.
    """

    TARGET, NEAR, OTHER = "1.0-20240101", "1.1-20240101", "1.2-20240101"
    WORDS = ("acute", "failure", "list", "other", "renal", "thing", "unrelated", "zzz")

    @classmethod
    def encoder(cls, texts: Sequence[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), len(cls.WORDS)), dtype=np.float32)
        for i, text in enumerate(texts):
            for word in normalize_title(text).split():
                vecs[i, cls.WORDS.index(word)] += 1.0
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.where(norms == 0, 1.0, norms)

    def samples(self, target_display: str) -> dict[str, dict]:
        """Builds an index with the given target display; runs the task."""
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        write_value_sets(
            tmp / "vsac",
            {
                # First in index order, so it is N17.9's first holder.
                self.TARGET: (
                    "renal failure",
                    "test",
                    [
                        ("N17.9", ICD10, target_display),
                        ("N17.0", ICD10, "acute"),
                        ("N17.1", ICD10, "acute renal"),
                    ],
                ),
                # The only retrieved neighbor; its codes fill the pool.
                self.NEAR: (
                    "renal failure acute",
                    "corpus",
                    [("Z1", ICD10, "other"), ("Z2", ICD10, "thing")],
                ),
                # Allowed holder of N17.9, under a display unlike the title.
                self.OTHER: (
                    "unrelated list",
                    "corpus",
                    [
                        ("N17.9", ICD10, "other thing"),
                        ("N19", ICD10, "renal"),
                        ("W1", ICD10, "list"),
                    ],
                ),
            },
        )
        dataset = VSACDataset(root=str(tmp / "vsac"), cache_dir=tmp / "cache")
        index_dir = build_retrieval_index(dataset, self.encoder, str(tmp / "index"), 2)
        task = ValueSetCompletionExtended(
            index_dir,
            k=1,
            title_match_n=1,
            target_splits=("test",),
            features=[*FEATURES, "title_match_score", "from_retrieval"],
        )
        return {s["code"]: s for s in task(dataset.get_patient(self.TARGET))}

    def test_target_display_does_not_change_title_matches(self):
        like_title = self.samples("renal failure")
        unrelated = self.samples("zzz")
        # N17.9 scores 0 through its allowed holder, so N19 wins both times.
        self.assertEqual(set(like_title), {"Z1", "Z2", "N19"})
        self.assertEqual(set(like_title), set(unrelated))
        for name in ("candidate_embedding", "title_match_score", "from_retrieval"):
            np.testing.assert_array_equal(
                like_title["N19"][name], unrelated["N19"][name]
            )


if __name__ == "__main__":
    unittest.main()
