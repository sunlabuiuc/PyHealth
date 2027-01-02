# Author: Aditya Kumar
# Description: Tests of the critical care bedside scores (BTY-110).

import math
import unittest

from pyhealth.benchmarks import QSOFAScore
from pyhealth.datasets import create_sample_dataset, get_dataloader

# No criterion met: breathing below 22, a full Glasgow Coma Scale of 15, and a
# systolic pressure just above 100.
WELL = {
    "respiratory_rate": 18.0,
    "gcs_eye": 4.0,
    "gcs_verbal": 5.0,
    "gcs_motor": 6.0,
    "systolic_bp": 101.0,
}
# Every criterion met, each at the edge that counts.
UNWELL = {
    "respiratory_rate": 22.0,
    "gcs_eye": 3.0,
    "gcs_verbal": 5.0,
    "gcs_motor": 6.0,
    "systolic_bp": 100.0,
}


def totals(rows):
    samples = [
        {"patient_id": f"p{i}", **row, "label": i % 2} for i, row in enumerate(rows)
    ]
    dataset = create_sample_dataset(
        samples=samples,
        input_schema=dict.fromkeys(rows[0], "tensor"),
        output_schema={"label": "binary"},
    )
    batch = next(iter(get_dataloader(dataset, batch_size=len(rows))))
    return QSOFAScore(dataset)(**batch)["score"].flatten().tolist()


class TestQSOFAScore(unittest.TestCase):
    def test_range_is_zero_to_three(self):
        self.assertEqual(QSOFAScore.max_score(), 3)
        self.assertEqual(totals([WELL, UNWELL]), [0.0, 3.0])

    def test_each_criterion_adds_one_point(self):
        rows = [
            {**WELL, "respiratory_rate": 22.0},
            {**WELL, "gcs_eye": 3.0},
            {**WELL, "systolic_bp": 100.0},
        ]
        self.assertEqual(totals(rows), [1.0, 1.0, 1.0])

    def test_the_cutoffs_are_the_published_ones(self):
        # Breathing counts from 22, pressure to 100, mentation below 15.
        rows = [
            {**WELL, "respiratory_rate": 21.9},
            {**WELL, "systolic_bp": 100.1},
            {**WELL, "gcs_verbal": 4.9},
        ]
        self.assertEqual(totals(rows), [0.0, 0.0, 1.0])

    def test_mentation_adds_its_three_components(self):
        # 4 + 5 + 6 is a full 15 and scores nothing; one point lower scores.
        rows = [WELL, {**WELL, "gcs_motor": 5.0}]
        self.assertEqual(totals(rows), [0.0, 1.0])

    def test_a_missing_component_leaves_mentation_unscored(self):
        # The total is unknown, not low, so it must not be treated as altered.
        rows = [{**WELL, "gcs_verbal": math.nan}, {**UNWELL, "gcs_verbal": math.nan}]
        self.assertEqual(totals(rows), [0.0, 2.0])

    def test_high_risk_threshold_selects_two_or_more(self):
        rows = [WELL, {**WELL, "systolic_bp": 100.0}, UNWELL]
        scores = totals(rows)
        threshold = QSOFAScore.threshold("high_risk")
        flagged = [s / QSOFAScore.max_score() >= threshold for s in scores]
        self.assertEqual(flagged, [s >= 2 for s in scores])


if __name__ == "__main__":
    unittest.main()
