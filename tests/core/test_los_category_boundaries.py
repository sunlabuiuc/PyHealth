"""Length-of-stay categories against the bins of the MIMIC-III benchmark."""

import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import polars as pl

from pyhealth.datasets.base_dataset import BaseDataset
from pyhealth.tasks import (
    DiffmvLengthOfStayEICU,
    LengthOfStayPredictioneICU,
    LengthOfStayPredictionMIMIC3,
    LengthOfStayPredictionMIMIC4,
    LengthOfStayPredictionOMOP,
    LengthOfStayStageNetMIMIC4,
)
from pyhealth.tasks.length_of_stay_prediction import categorize_los

FORMAT = "%Y-%m-%d %H:%M:%S"
HOUR = 60
DAY = 24 * HOUR

# The ten length-of-stay bins of Harutyunyan et al. (2019), in days, copied from
# CustomBins.bins in mimic3models/metrics.py of github.com/YerevaNN/mimic3-benchmarks.
INF = float("inf")
BENCHMARK_BINS = [
    (-INF, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 14),
    (14, INF),
]  # fmt: skip


def benchmark_bin(hours):
    """The bin of a stay of ``hours`` hours, as ``get_bin_custom`` assigns it."""
    for i, (low, high) in enumerate(BENCHMARK_BINS):
        if low * 24.0 <= hours < high * 24.0:
            return i


class StayPatient:
    """One stay per length in ``minutes``; each has a code of every kind and a lab."""

    patient_id = "p1"
    admit = datetime(2150, 1, 1, 8)
    stay_tables = ("admissions", "visit_occurrence", "patient")

    def __init__(self, minutes):
        self.stays = [
            SimpleNamespace(
                # MIMIC-III and MIMIC-IV
                hadm_id=str(i),
                timestamp=self.admit,
                dischtime=(self.admit + timedelta(minutes=m)).strftime(FORMAT),
                # OMOP
                visit_occurrence_id=str(i),
                visit_start_datetime=self.admit.strftime(FORMAT),
                visit_end_datetime=(self.admit + timedelta(minutes=m)).strftime(FORMAT),
                # eICU
                patientunitstayid=str(i),
                unitvisitnumber=str(i),
                unitdischargeoffset=str(m),
            )
            for i, m in enumerate(minutes)
        ]

    def get_events(self, event_type, filters=None, start=None, **kwargs):
        if event_type in self.stay_tables:
            return self.stays
        if event_type == "labevents":  # one sodium value at admission
            return pl.DataFrame(
                {
                    "timestamp": [start],
                    "labevents/itemid": ["50824"],
                    "labevents/storetime": [start.strftime(FORMAT)],
                    "labevents/valuenum": [140.0],
                }
            )
        stays = [filters[0][2]] if filters else [s.hadm_id for s in self.stays]
        return [
            SimpleNamespace(
                anchor_age="60",
                icd9_code="4019",
                icd_version=9,
                icd_code="4019",
                ndc="0001",
                condition_concept_id="1",
                procedure_concept_id="2",
                drug_concept_id="3",
                patientunitstayid=stay,
                diagnosisstring="sepsis",
                physicalexamvalue="normal",
                physicalexampath="notes/GCS",
                drugname="heparin",
                drughiclseqno="100",
            )
            for stay in stays
        ]


class TestCategorizeLos(unittest.TestCase):
    def test_whole_days_fall_in_the_benchmark_bins(self):
        # Every caller floors the stay to whole days first, so check each hour of
        # the first 30 days the way the tasks do.
        wrong = [
            hours
            for hours in range(30 * 24)
            if categorize_los(hours // 24) != benchmark_bin(hours)
        ]
        self.assertEqual(wrong, [])

    def test_two_weeks_is_the_start_of_the_last_category(self):
        self.assertEqual([categorize_los(d) for d in (7, 8, 13)], [7, 8, 8])
        self.assertEqual([categorize_los(d) for d in (14, 15, 100)], [9, 9, 9])


class TestTaskLabelsAtTwoWeeks(unittest.TestCase):
    # 13 days 23 hours, exactly 14 days, 14 days 12 hours
    minutes = (14 * DAY - HOUR, 14 * DAY, 14 * DAY + 12 * HOUR)
    tasks = (
        LengthOfStayPredictionMIMIC3,
        LengthOfStayPredictionMIMIC4,
        LengthOfStayPredictionOMOP,
        LengthOfStayPredictioneICU,
        DiffmvLengthOfStayEICU,
    )

    def test_stays_of_two_weeks_or_more_are_in_the_last_category(self):
        expected = [benchmark_bin(m / HOUR) for m in self.minutes]
        self.assertEqual(expected, [8, 9, 9])
        for task in self.tasks:
            with self.subTest(task=task.__name__):
                samples = task()(StayPatient(self.minutes))
                self.assertEqual([s["los"] for s in samples], expected)

    def test_stagenet_task_labels_the_last_stay_the_same_way(self):
        # This task gives one sample per patient, labelled by the last stay. The
        # one-day stay before it supplies the codes the task requires.
        labels = [
            LengthOfStayStageNetMIMIC4()(StayPatient((DAY, m)))[0]["los"]
            for m in self.minutes
        ]
        self.assertEqual(labels, [8, 9, 9])

    def test_samples_cached_with_the_old_boundary_are_rebuilt(self):
        dataset = SimpleNamespace(cache_dir=Path("cache"))
        for task in (*self.tasks, LengthOfStayStageNetMIMIC4):
            with self.subTest(task=task.__name__):
                old_task = task()
                del old_task.cache_version
                self.assertNotEqual(
                    BaseDataset._task_cache_dir(dataset, old_task),
                    BaseDataset._task_cache_dir(dataset, task()),
                )


if __name__ == "__main__":
    unittest.main()
