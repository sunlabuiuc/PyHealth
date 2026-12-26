"""ConditionalCalibration: calibrate a model and predict, end to end."""

import unittest

import torch

from pyhealth.calib.predictionset import ConditionalCalibration
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import MLP


def data():
    samples = [{"patient_id": f"p{i}", "x": [float(i % 3), float(i % 5)], "label": i % 3} for i in range(60)]
    return create_sample_dataset(samples, {"x": "tensor"}, {"label": "multiclass"}, in_memory=True)


class TestEndToEnd(unittest.TestCase):
    def test_calibrate_and_predict_for_every_upstream_score(self):
        for score in ("threshold", "aps", "raps"):
            with self.subTest(score=score):
                torch.manual_seed(0)
                dataset = data()
                predictor = ConditionalCalibration(MLP(dataset), alpha=0.1, score_type=score, random_state=0)
                predictor.calibrate(dataset)
                batch = next(iter(get_dataloader(dataset, batch_size=8)))
                first = predictor.eval()(**batch)["y_predset"]
                self.assertEqual(tuple(first.shape), (8, 3))
                if score == "threshold":  # randomized scores repeat only with the stream rewinding of #1455
                    self.assertTrue(torch.equal(predictor.eval()(**batch)["y_predset"], first))


if __name__ == "__main__":
    unittest.main()
