"""ClusterLabel works when the K-means training embeddings and the model's embeddings differ in dtype."""

import io
import contextlib
import unittest
from unittest import mock

import numpy as np
import torch

from pyhealth.calib.predictionset.cluster import ClusterLabel


class EmbedModel(torch.nn.Module):
    mode = "multiclass"

    def __init__(self, k=3):
        super().__init__()
        self.device = torch.device("cpu")
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.k = k

    def forward(self, **kwargs):
        x = kwargs["x"].float()
        out = {"y_prob": torch.softmax(x, dim=1), "embed": x}
        if "y" in kwargs:
            out["y_true"] = kwargs["y"].long()
        return out


class Data:
    def __init__(self, x, y):
        self.x, self.y = x, y


def fake_prepare(model, dataset, keys, **kwargs):
    out = model(x=torch.tensor(dataset.x), y=torch.tensor(dataset.y))
    return {k: out[k].numpy() for k in keys}


def data(seed, n, k=3):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, size=n)
    x = rng.normal(size=(n, k)).astype(np.float32)
    x[np.arange(n), y] += 1.5
    return x, y


class TestEmbeddingDtype(unittest.TestCase):
    def calibrated(self, train_dtype, cal_dtype):
        xtr, _ = data(0, 200)
        xc, yc = data(1, 150)
        model = EmbedModel()
        method = ClusterLabel(model, alpha=0.1, n_clusters=3, random_state=0)
        with mock.patch("pyhealth.calib.predictionset.cluster.cluster_label.prepare_numpy_dataset", fake_prepare):
            with contextlib.redirect_stdout(io.StringIO()):
                method.calibrate(
                    Data(xc, yc),
                    train_embeddings=xtr.astype(train_dtype),
                    cal_embeddings=xc.astype(cal_dtype),
                )
        method.eval()
        return method

    def test_float64_training_embeddings_with_float32_model_embeddings(self):
        method = self.calibrated(np.float64, np.float64)
        xt, _ = data(2, 40)
        out = method(x=torch.tensor(xt))  # the model's embeddings are float32
        self.assertEqual(tuple(out["y_predset"].shape), (40, 3))

    def test_float32_training_embeddings_with_float64_calibration_embeddings(self):
        method = self.calibrated(np.float32, np.float64)
        xt, _ = data(2, 40)
        self.assertEqual(tuple(method(x=torch.tensor(xt))["y_predset"].shape), (40, 3))

    def test_the_dtype_of_the_inputs_does_not_change_the_sets(self):
        xt, _ = data(2, 60)
        sets = [
            self.calibrated(a, b)(x=torch.tensor(xt))["y_predset"].numpy()
            for a, b in ((np.float32, np.float32), (np.float64, np.float64), (np.float32, np.float64))
        ]
        # float32 and float64 K-means fits can differ in the last bits, but the cluster
        # thresholds come from the same data, so the sets agree on all but boundary points.
        self.assertGreaterEqual((sets[0] == sets[1]).mean(), 0.95)
        np.testing.assert_array_equal(sets[0], sets[2])


if __name__ == "__main__":
    unittest.main()
