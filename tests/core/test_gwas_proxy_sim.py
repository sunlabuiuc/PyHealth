"""Tests for GWASProxySimDataset and the PhenotypeImputation task.

Everything is simulated, so no data files are needed. The dataset is built once
from a tiny cohort (5 people) in a temporary folder that is deleted afterwards.
"""

import os
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from pyhealth.datasets import GWASProxySimDataset, get_dataloader
from pyhealth.datasets.gwas_simulator import SimConfig
from pyhealth.models import MLP
from pyhealth.tasks import PhenotypeImputation


def tiny_config(scenario: str = "upstream") -> SimConfig:
    """5 people (3 labelled + 2 unlabelled), 12 variants, 2 biomarkers."""
    return SimConfig(
        scenario=scenario,
        n_variants=12,
        n_causal=4,
        n_direct=2,
        n_biomarkers=2,
        n_labeled=3,
        n_unlabeled=2,
    )


def fake_patient(patient_id, events):
    """A minimal stand-in for a PyHealth patient (only what the task uses)."""
    return SimpleNamespace(
        patient_id=patient_id, get_events=lambda event_type=None: events
    )


def fake_event(cohort, biomarkers, phenotype):
    return SimpleNamespace(cohort=cohort, biomarkers=biomarkers, phenotype=phenotype)


class TestPhenotypeImputationTask(unittest.TestCase):
    """Task logic, tested on hand-made patients (no dataset needed)."""

    def test_task_attributes(self):
        task = PhenotypeImputation()
        self.assertEqual(task.task_name, "PhenotypeImputation")
        self.assertEqual(task.input_schema, {"biomarkers": "tensor"})
        self.assertEqual(task.output_schema, {"phenotype": "regression"})
        self.assertEqual(task.cohort, "labeled")

    def test_invalid_cohort_raises(self):
        with self.assertRaises(ValueError):
            PhenotypeImputation(cohort="everyone")

    def test_labeled_person_gives_one_sample(self):
        patient = fake_patient("p1", [fake_event("labeled", "0.5;-1.25", "2.0")])
        samples = PhenotypeImputation(cohort="labeled")(patient)
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["patient_id"], "p1")
        self.assertEqual(samples[0]["biomarkers"], [0.5, -1.25])
        self.assertEqual(samples[0]["phenotype"], 2.0)

    def test_other_cohort_is_skipped(self):
        patient = fake_patient("p1", [fake_event("unlabeled", "0.5;1.0", "nan")])
        self.assertEqual(PhenotypeImputation(cohort="labeled")(patient), [])

    def test_unlabeled_person_gets_placeholder_label(self):
        patient = fake_patient("p2", [fake_event("unlabeled", "0.5;1.0", None)])
        samples = PhenotypeImputation(cohort="unlabeled")(patient)
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["phenotype"], 0.0)

    def test_labeled_person_without_phenotype_is_skipped(self):
        for missing in (None, "", "nan", float("nan")):
            patient = fake_patient("p3", [fake_event("labeled", "1.0;2.0", missing)])
            task = PhenotypeImputation(cohort="labeled")
            self.assertEqual(task(patient), [], missing)

    def test_person_without_biomarkers_is_skipped(self):
        for missing in (None, "", "nan"):
            patient = fake_patient("p4", [fake_event("labeled", missing, "1.0")])
            task = PhenotypeImputation(cohort="labeled")
            self.assertEqual(task(patient), [], missing)

    def test_person_without_events_gives_no_samples(self):
        self.assertEqual(PhenotypeImputation()(fake_patient("p5", [])), [])


class TestPrepareData(unittest.TestCase):
    """Writing the simulated files (no PyHealth loading involved)."""

    def test_files_are_written(self):
        with tempfile.TemporaryDirectory() as root:
            GWASProxySimDataset.prepare_data(root, tiny_config(), seed=1)
            for name in (
                "gwas-proxy-sim-pyhealth.csv",
                "genotypes.npy",
                "truth.csv",
                "sim_config.json",
            ):
                self.assertTrue(os.path.exists(os.path.join(root, name)), name)

    def test_reusing_folder_with_same_settings_is_fine(self):
        with tempfile.TemporaryDirectory() as root:
            first = GWASProxySimDataset.prepare_data(root, tiny_config(), seed=1)
            second = GWASProxySimDataset.prepare_data(root, tiny_config(), seed=1)
            self.assertEqual(first, second)

    def test_reusing_folder_without_config_reads_saved_settings(self):
        with tempfile.TemporaryDirectory() as root:
            GWASProxySimDataset.prepare_data(root, tiny_config("downstream"), seed=1)
            saved = GWASProxySimDataset.prepare_data(root)
            self.assertEqual(saved.scenario, "downstream")

    def test_reusing_folder_with_other_settings_raises(self):
        with tempfile.TemporaryDirectory() as root:
            GWASProxySimDataset.prepare_data(root, tiny_config("upstream"), seed=1)
            with self.assertRaises(ValueError):
                GWASProxySimDataset.prepare_data(root, tiny_config("downstream"))

    def test_dev_mode_raises(self):
        with tempfile.TemporaryDirectory() as root, self.assertRaises(ValueError):
            GWASProxySimDataset(root=root, config=tiny_config(), dev=True)

    def test_reusing_folder_with_other_seed_raises(self):
        with tempfile.TemporaryDirectory() as root:
            GWASProxySimDataset.prepare_data(root, tiny_config(), seed=1)
            with self.assertRaises(ValueError):
                GWASProxySimDataset.prepare_data(root, tiny_config(), seed=2)


class TestSingleBiomarker(unittest.TestCase):
    def test_load_cohort_with_one_biomarker(self):
        config = SimConfig(
            scenario="downstream",
            n_variants=12,
            n_causal=4,
            n_direct=0,
            n_biomarkers=1,
            n_bypass_biomarkers=1,
            n_labeled=3,
            n_unlabeled=2,
        )
        with tempfile.TemporaryDirectory() as root:
            dataset = GWASProxySimDataset(
                root=root, config=config, seed=1, cache_dir=root + "/cache"
            )
            labeled = dataset.load_cohort("labeled")
            self.assertEqual(labeled["biomarkers"].shape, (3, 1))
            self.assertTrue(np.isfinite(labeled["biomarkers"]).all())


class TestGWASProxySimDataset(unittest.TestCase):
    """The dataset loaded through PyHealth (built once for the whole class)."""

    @classmethod
    def setUpClass(cls):
        # Windows keeps PyHealth's cache files open until the process ends,
        # so ignore errors when deleting the temp folder at the end.
        cls._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        root = os.path.join(cls._tmp.name, "sim")
        cls.dataset = GWASProxySimDataset(
            root=root,
            config=tiny_config(),
            seed=1,
            cache_dir=os.path.join(cls._tmp.name, "cache"),
        )
        cls.labeled = cls.dataset.set_task(PhenotypeImputation(cohort="labeled"))
        cls.unlabeled = cls.dataset.set_task(PhenotypeImputation(cohort="unlabeled"))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_dataset_name(self):
        self.assertEqual(self.dataset.dataset_name, "gwas_proxy_sim")

    def test_number_of_people(self):
        self.assertEqual(len(self.dataset.unique_patient_ids), 5)

    def test_person_has_one_event_with_attributes(self):
        patient = self.dataset.get_patient("ind_000000")
        events = patient.get_events(event_type="individuals")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].cohort, "labeled")
        self.assertEqual(len(str(events[0].biomarkers).split(";")), 2)

    def test_first_people_are_labeled_last_are_not(self):
        first = self.dataset.get_patient("ind_000000").get_events("individuals")[0]
        last = self.dataset.get_patient("ind_000004").get_events("individuals")[0]
        self.assertEqual(first.cohort, "labeled")
        self.assertEqual(last.cohort, "unlabeled")

    def test_default_task(self):
        self.assertIsInstance(self.dataset.default_task, PhenotypeImputation)

    def test_labeled_samples(self):
        self.assertEqual(len(self.labeled), 3)
        sample = self.labeled[0]
        self.assertIn("patient_id", sample)
        self.assertEqual(tuple(sample["biomarkers"].shape), (2,))
        self.assertTrue(np.isfinite(float(sample["phenotype"])))

    def test_unlabeled_samples(self):
        self.assertEqual(len(self.unlabeled), 2)
        self.assertEqual(float(self.unlabeled[0]["phenotype"]), 0.0)  # placeholder

    def test_load_cohort_arrays(self):
        labeled = self.dataset.load_cohort("labeled")
        self.assertEqual(labeled["genotypes"].shape, (3, 12))
        self.assertEqual(labeled["biomarkers"].shape, (3, 2))
        self.assertTrue(np.isfinite(labeled["phenotype"]).all())
        expected_ids = [f"ind_00000{i}" for i in range(3)]
        self.assertEqual(list(labeled["individual_id"]), expected_ids)

    def test_unlabeled_cohort_has_no_phenotype(self):
        unlabeled = self.dataset.load_cohort("unlabeled")
        self.assertEqual(unlabeled["genotypes"].shape, (2, 12))
        self.assertTrue(np.isnan(unlabeled["phenotype"]).all())

    def test_load_cohort_rejects_unknown_name(self):
        with self.assertRaises(ValueError):
            self.dataset.load_cohort("everyone")

    def test_truth_table(self):
        truth = self.dataset.get_truth()
        self.assertEqual(len(truth), 12)
        self.assertEqual(int(truth["causal_target"].sum()), 4)

    def test_saved_settings_are_available(self):
        self.assertEqual(self.dataset.sim_config.scenario, "upstream")

    def test_existing_mlp_model_trains_on_the_samples(self):
        """The task output must work with an existing PyHealth model."""
        model = MLP(dataset=self.labeled)
        batch = next(iter(get_dataloader(self.labeled, batch_size=3, shuffle=False)))
        output = model(**batch)
        self.assertIn("loss", output)
        self.assertIn("y_prob", output)
        self.assertEqual(output["y_prob"].shape[0], 3)


if __name__ == "__main__":
    unittest.main()
