"""Tests for the UK Biobank loader. Made-up participants only."""

import shutil
import tempfile
import unittest
from pathlib import Path

import polars as pl

from pyhealth.datasets import UKBiobankDataset, get_dataloader
from pyhealth.datasets.ukbiobank import _FIRST_OCCURRENCE
from pyhealth.models import Delphi
from pyhealth.tasks import DelphiTrajectoryUKB

HEADER = (
    "eid,p31,p34,p52,p53_i0,p21001_i0,p1239_i0,p1558_i0,"
    "p130000,p131286,p132604,p40000_i0,"
    "p40005_i0,p40005_i1,p40006_i0,p40006_i1,p20116_i0"
)
ROWS = (
    # Diagnoses, two registrations of one cancer, and a death.
    (
        "1,0,1950,6,2008-01-10,28.0,1,3,1999-02-03,2001-03-04,,2015-05-06,"
        "2012-02-02,2010-01-01,C509,C501,2"
    ),
    # Unanswered lifestyle questions, a placeholder date, a diagnosis before
    # birth, and one after death.
    "2,1,1960,1,2009-09-09,28.1,-3,-3,1902-02-02,1959-12-31,2020-01-01,2019-01-01,,,,,",
    # Only the year and month of birth.
    "3,,1970,12,,,,,,,,,,,,,",
    # No year of birth, so ages cannot be computed.
    "4,1,,3,2008-01-10,20,0,6,1999-02-03,,,,,,,,",
)


class TestUKBiobankDataset(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)

    def _dataset(self, header=HEADER, rows=ROWS):
        table = "\n".join((header, *rows)) + "\n"
        Path(self.root, "participant.csv").write_text(table, encoding="utf-8")
        return UKBiobankDataset(root=self.root, cache_dir=Path(self.root, "cache"))

    def _events(self, dataset, patient_id):
        events = dataset.get_patient(patient_id).get_events(event_type="ukb")
        return sorted((str(event.timestamp.date()), event.code) for event in events)

    def test_events_of_each_kind(self):
        dataset = self._dataset()
        self.assertEqual(sorted(dataset.unique_patient_ids), ["1", "2", "3"])
        self.assertEqual(
            self._events(dataset, "1"),
            [
                ("1950-06-15", "Female"),
                ("1950-06-15", "UKB_BIRTH"),
                ("1999-02-03", "A00"),
                ("2001-03-04", "I10"),
                ("2008-01-10", "Alcohol_mid"),
                ("2008-01-10", "BMI_mid"),
                ("2008-01-10", "Smoking_high"),
                ("2010-01-01", "C50"),
                ("2015-05-06", "Death"),
            ],
        )

    def test_unusable_dates_and_answers_give_no_event(self):
        dataset = self._dataset()
        self.assertEqual(
            self._events(dataset, "2"),
            [
                ("1960-01-15", "Male"),
                ("1960-01-15", "UKB_BIRTH"),
                ("2009-09-09", "BMI_high"),
                ("2019-01-01", "Death"),
            ],
        )
        self.assertEqual(self._events(dataset, "3"), [("1970-12-15", "UKB_BIRTH")])

    def test_older_column_names(self):
        rows = ("7,1,1950,6,2001-03-04,2010-01-01,C61",)
        expected = [
            ("1950-06-15", "Male"),
            ("1950-06-15", "UKB_BIRTH"),
            ("2001-03-04", "I10"),
            ("2010-01-01", "C61"),
        ]
        for header in (
            "f.eid,f.31.0.0,f.34.0.0,f.52.0.0,f.131286.0.0,f.40005.3.0,f.40006.3.0",
            "eid,31-0.0,34-0.0,52-0.0,131286-0.0,40005-3.0,40006-3.0",
            (
                "participant.eid,participant.p31,participant.p34,participant.p52,"
                "participant.p131286,participant.p40005_i3,participant.p40006_i3"
            ),
        ):
            with self.subTest(header=header):
                self.assertEqual(
                    self._events(self._dataset(header, rows), "7"), expected
                )

    def test_later_assessments_give_no_event(self):
        rows = ("1,1950,6,2001-03-04,2012-01-01,25,1",)
        for header in (
            "eid,p34,p52,p131286,p53_i1,p21001_i0,p1239_i0",
            "eid,p34,p52,p131286,p53_i0,p21001_i1,p1239_i1",
        ):
            with self.subTest(header=header):
                self.assertEqual(
                    self._events(self._dataset(header, rows), "1"),
                    [("1950-06-15", "UKB_BIRTH"), ("2001-03-04", "I10")],
                )

    def test_cancer_columns_do_not_add_scans(self):
        def scans(instances):
            columns = [f"p40005_i{i},p40006_i{i}" for i in range(instances)]
            header = ",".join(["eid,p34,p52", *columns])
            row = "1,1950,6" + ",2010-01-01,C61" * instances
            table = self._dataset(header, (row,)).load_table("ukb")
            return table.explain().count("SCAN")

        # Each scan of the full table takes memory, and field 40005 has 22 instances.
        self.assertGreater(scans(1), 0)
        self.assertEqual(scans(22), scans(1))

    def test_missing_columns(self):
        with self.assertRaisesRegex(ValueError, "eid, field 52"):
            _ = self._dataset("p31,p34,p131286", ("1,1950,2001-03-04",)).global_event_df
        with self.assertRaisesRegex(ValueError, "no diagnosis, cancer or death"):
            _ = self._dataset("eid,p34,p52", ("1,1950,6",)).global_event_df

    def test_labels_instead_of_raw_codes(self):
        header = "eid,p31,p34,p52,p131286"
        for row in ("1,Male,1950,6,2001-03-04", "1,1,1950,June,2001-03-04"):
            with self.subTest(row=row), self.assertRaises(pl.exceptions.PolarsError):
                _ = self._dataset(header, (row,)).global_event_df

    def test_first_occurrence_fields(self):
        self.assertEqual(len(_FIRST_OCCURRENCE), 1129)
        self.assertEqual(len(set(_FIRST_OCCURRENCE.values())), 1129)
        for field, code in (
            ("130000", "A00"),
            ("130034", "A22"),
            ("130708", "E11"),
            ("131286", "I10"),
            ("132604", "Q99"),
        ):
            self.assertEqual(_FIRST_OCCURRENCE[field], code)

    def test_delphi_task_and_model(self):
        dataset = self._dataset()
        samples = dataset.set_task(DelphiTrajectoryUKB(require_birth=True))
        first = next(s for s in samples if s["patient_id"] == "1")
        self.assertEqual(len(first["codes"]), 1)
        self.assertEqual(float(first["ages"][0]), 0.0)
        batch = next(iter(get_dataloader(samples, batch_size=4)))
        loss = Delphi(samples, n_embd=8, n_layer=1, n_head=2)(**batch)["loss"]
        self.assertTrue(bool(loss.isfinite()))


if __name__ == "__main__":
    unittest.main()
