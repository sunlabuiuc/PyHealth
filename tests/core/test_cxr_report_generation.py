"""CXRReportGeneration task, on fake patients and a fabricated MIMIC-CXR folder."""

import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import numpy as np

from pyhealth.data import Event
from pyhealth.datasets import MIMICCXRReportDataset, PatientSplit
from pyhealth.tasks import CXRReportGeneration
from pyhealth.tasks.cxr_report_generation import (
    REPORT_END,
    REPORT_START,
    tokenize_report,
)
from tests.core.test_mimic_cxr_report import write_fixture


class FakePatient:
    """The part of :class:`pyhealth.data.Patient` the task uses."""

    def __init__(self, patient_id: str, events: list[Event]):
        self.patient_id = patient_id
        self.events = events

    def get_events(self, event_type: str | None = None) -> list[Event]:
        return [e for e in self.events if event_type in (None, e.event_type)]


def report_event(study: str, findings: str, dicom: str | None = None) -> Event:
    return Event(
        event_type="reports",
        timestamp=datetime(2150, 1, 1),
        study_id=study,
        dicom_id=dicom or f"d{study}",
        viewposition="AP",
        image_path=f"/images/{study}.jpg",
        findings=findings,
    )


def write_features(path: Path, ids: list[str], dim: int = 4) -> None:
    features = np.arange(len(ids) * dim, dtype=np.float32).reshape(len(ids), dim)
    np.savez(path, dicom_ids=np.array(ids), features=features)


class TestTokenizeReport(unittest.TestCase):
    def test_lowercases_and_splits_punctuation(self):
        self.assertEqual(
            tokenize_report("Heart size is normal, no effusion."),
            ["heart", "size", "is", "normal", ",", "no", "effusion", "."],
        )

    def test_keeps_decimals_and_hyphens_and_drops_deid_marks(self):
        self.assertEqual(
            tokenize_report("A 1.5 cm left-sided nodule ___."),
            ["a", "1.5", "cm", "left-sided", "nodule", "."],
        )

    def test_empty_text(self):
        self.assertEqual(tokenize_report("  ___ "), [])


class TestCXRReportGenerationSamples(unittest.TestCase):
    def setUp(self):
        self.patient = FakePatient(
            "p1",
            [
                report_event("s1", "Lungs are clear."),
                report_event("s2", "Small left pleural effusion."),
                report_event("s3", "___"),
            ],
        )

    def test_one_sample_per_study_with_findings(self):
        samples = CXRReportGeneration()(self.patient)
        self.assertEqual([s["study_id"] for s in samples], ["s1", "s2"])

    def test_sample_fields(self):
        sample = CXRReportGeneration()(self.patient)[0]
        self.assertEqual(sample["patient_id"], "p1")
        self.assertEqual(sample["dicom_id"], "ds1")
        self.assertEqual(sample["image"], "/images/s1.jpg")
        self.assertEqual(
            sample["findings"], [REPORT_START, "lungs", "are", "clear", ".", REPORT_END]
        )
        self.assertEqual(sample["reference"], "lungs are clear .")

    def test_targets_are_truncated_but_references_are_not(self):
        sample = CXRReportGeneration(max_tokens=2)(self.patient)[1]
        self.assertEqual(
            sample["findings"], [REPORT_START, "small", "left", REPORT_END]
        )
        self.assertEqual(sample["reference"], "small left pleural effusion .")

    def test_schema_uses_images_by_default(self):
        task = CXRReportGeneration(image_size=64)
        self.assertEqual(
            task.input_schema, {"image": ("image", {"image_size": 64, "mode": "L"})}
        )
        self.assertEqual(task.output_schema, {"findings": "sequence"})

    def test_invalid_max_tokens_raises(self):
        with self.assertRaises(ValueError):
            CXRReportGeneration(max_tokens=0)


class TestCXRReportGenerationFeatures(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "features.npz"
        write_features(self.path, ["ds1", "ds2"])

    def test_features_replace_the_image(self):
        task = CXRReportGeneration(image_features_path=self.path)
        self.assertEqual(task.input_schema, {"image_features": "tensor"})
        patient = FakePatient("p1", [report_event("s2", "Clear.")])
        sample = task(patient)[0]
        self.assertNotIn("image", sample)
        np.testing.assert_array_equal(sample["image_features"], [4, 5, 6, 7])

    def test_studies_without_features_are_skipped(self):
        task = CXRReportGeneration(image_features_path=self.path)
        patient = FakePatient(
            "p1", [report_event("s1", "Clear."), report_event("s9", "Clear.")]
        )
        self.assertEqual([s["study_id"] for s in task(patient)], ["s1"])

    def test_rewritten_features_change_the_task_identity(self):
        before = CXRReportGeneration(image_features_path=self.path)
        write_features(self.path, ["ds1", "ds2", "ds3"])
        after = CXRReportGeneration(image_features_path=self.path)
        self.assertNotEqual(
            before.image_features_fingerprint, after.image_features_fingerprint
        )

    def test_missing_features_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            CXRReportGeneration(image_features_path=self.path.with_name("none.npz"))

    def test_malformed_features_file_raises(self):
        np.savez(self.path, ids=np.array(["ds1"]))
        task = CXRReportGeneration(image_features_path=self.path)
        with self.assertRaises(ValueError):
            task(FakePatient("p1", [report_event("s1", "Clear.")]))


class TestCXRReportGenerationOnDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name) / "data"
        root.mkdir()
        write_fixture(root)
        features = Path(tmp.name) / "features.npz"
        write_features(features, ["d1a", "d1b", "d2b", "d4a"])
        dataset = MIMICCXRReportDataset(root=str(root), cache_dir=Path(tmp.name) / "c")
        cls.parts = dataset.set_task(
            CXRReportGeneration(image_features_path=features),
            split=PatientSplit(ratios=(0.34, 0.33, 0.33), seed=0),
        )
        cls.samples = [[part[i] for i in range(len(part))] for part in cls.parts]

    def test_every_study_becomes_a_sample(self):
        self.assertEqual(sum(len(part) for part in self.samples), 4)

    def test_no_patient_is_in_two_parts(self):
        patients = [{s["patient_id"] for s in part} for part in self.samples]
        for i in range(3):
            for j in range(i + 1, 3):
                self.assertFalse(patients[i] & patients[j])

    def test_processed_sample_shapes(self):
        sample = next(s for part in self.samples for s in part)
        self.assertEqual(tuple(sample["image_features"].shape), (4,))
        self.assertEqual(sample["findings"].dim(), 1)
        self.assertIsInstance(sample["reference"], str)

    def test_vocabulary_has_start_and_end_tokens(self):
        vocab = self.parts[0].output_processors["findings"].code_vocab
        self.assertIn(REPORT_START, vocab)
        self.assertIn(REPORT_END, vocab)


if __name__ == "__main__":
    unittest.main()
