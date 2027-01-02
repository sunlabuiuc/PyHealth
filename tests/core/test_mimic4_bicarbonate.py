"""Serum bicarbonate (itemid 50882) must reach the MIMIC-IV lab vectors."""

import math
import unittest

import polars as pl

from pyhealth.tasks import (
    DKAPredictionMIMIC4,
    LengthOfStayStageNetMIMIC4,
    MortalityPredictionStageNetMIMIC4,
    MultimodalMortalityPredictionMIMIC4,
    T1DDKAPredictionMIMIC4,
)

SERUM_BICARBONATE = "50882"
TASKS = (
    DKAPredictionMIMIC4,
    T1DDKAPredictionMIMIC4,
    MortalityPredictionStageNetMIMIC4,
    LengthOfStayStageNetMIMIC4,
    MultimodalMortalityPredictionMIMIC4,
)


class TestMIMIC4Bicarbonate(unittest.TestCase):
    def test_serum_bicarbonate_is_loaded(self):
        for task in TASKS:
            with self.subTest(task=task.__name__):
                self.assertIn(SERUM_BICARBONATE, task.LAB_CATEGORIES["Bicarbonate"])
                self.assertIn(SERUM_BICARBONATE, task.LABITEMS)

    def test_dka_vector_uses_serum_bicarbonate(self):
        labs = pl.DataFrame(
            {"labevents/itemid": [SERUM_BICARBONATE], "labevents/valuenum": [8.0]}
        )
        for task in (DKAPredictionMIMIC4, T1DDKAPredictionMIMIC4):
            with self.subTest(task=task.__name__):
                vector = task()._build_lab_vector(labs)
                index = task.LAB_CATEGORY_ORDER.index("Bicarbonate")
                self.assertEqual(vector[index], 8.0)
                self.assertEqual(len(vector), 10)
                others = vector[:index] + vector[index + 1 :]
                self.assertTrue(all(math.isnan(value) for value in others))


if __name__ == "__main__":
    unittest.main()
