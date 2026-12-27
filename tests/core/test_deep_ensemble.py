"""Deep ensembles (Lakshminarayanan et al. 2017) as prediction sets."""

import unittest

import numpy as np
import torch

from pyhealth.calib.predictionset import DeepEnsemble
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import RNN
from pyhealth.trainer import Trainer


class Fixed(torch.nn.Module):
    """A model that predicts the probabilities it was built with."""

    def __init__(self, probabilities, mode="multiclass"):
        super().__init__()
        self.mode = mode
        self.label_keys = ["y"]
        self.probabilities = torch.tensor(probabilities, dtype=torch.float32)
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, **kwargs):
        rows = len(kwargs["x"])
        out = {"y_prob": self.probabilities[:rows], "loss": torch.tensor(0.0)}
        if "y" in kwargs:
            out["y_true"] = kwargs["y"]
        return out


def dataset(mode, n=12):
    samples = [
        {"patient_id": str(i), "codes": ["a", "b"] if i % 2 else ["c"], "label": i % (2 if mode == "binary" else 3)}
        for i in range(n)
    ]
    return create_sample_dataset(samples, {"codes": "sequence"}, {"label": mode}, in_memory=True)


def members(data, count=3):
    built = []
    for seed in range(count):
        torch.manual_seed(seed)
        built.append(RNN(data))
    return built


class TestCombination(unittest.TestCase):
    def test_probabilities_are_averaged_with_equal_weights(self):
        a = Fixed([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
        b = Fixed([[0.1, 0.8, 0.1], [0.3, 0.1, 0.6]])
        predictor = DeepEnsemble([a, b], alpha=0.2)
        out = predictor(x=torch.zeros(2, 1), y=torch.tensor([1, 2]))
        np.testing.assert_allclose(out["y_prob"].numpy(), [[0.4, 0.5, 0.1], [0.2, 0.1, 0.7]], rtol=1e-6)
        # most probable classes until their probability reaches 0.8
        self.assertEqual(out["y_predset"].tolist(), [[True, True, False], [True, False, True]])
        self.assertAlmostEqual(float(out["loss"]), -(np.log(0.5) + np.log(0.7)) / 2, places=6)
        self.assertEqual(predictor.member_probabilities(x=torch.zeros(2, 1)).shape, (2, 2, 3))

    def test_binary_keeps_the_native_outputs(self):
        a = Fixed([[0.9], [0.2]], mode="binary")
        b = Fixed([[0.7], [0.4]], mode="binary")
        out = DeepEnsemble([a, b], alpha=0.1)(x=torch.zeros(2, 1), y=torch.tensor([[1.0], [0.0]]))
        np.testing.assert_allclose(out["y_prob"].numpy(), [[0.8], [0.3]], rtol=1e-6)
        self.assertEqual(out["y_true"].tolist(), [[1.0], [0.0]])
        self.assertEqual(out["y_predset"].tolist(), [[True, True], [True, True]])
        self.assertAlmostEqual(float(out["loss"]), -(np.log(0.8) + np.log(0.7)) / 2, places=6)

    def test_labels_are_optional(self):
        a, b = Fixed([[0.5, 0.5]]), Fixed([[0.9, 0.1]])
        out = DeepEnsemble([a, b])(x=torch.zeros(1, 1))
        self.assertNotIn("loss", out)
        self.assertNotIn("y_true", out)


class TestWithPyHealthModels(unittest.TestCase):
    def test_matches_the_members_and_runs_in_the_trainer(self):
        for mode, columns in (("multiclass", 3), ("binary", 1)):
            with self.subTest(mode=mode):
                data = dataset(mode)
                built = members(data)
                predictor = DeepEnsemble(built, alpha=0.1)
                loader = get_dataloader(data, batch_size=4, shuffle=False)
                y_true, y_prob, loss, extra = Trainer(model=predictor, enable_logging=False).inference(
                    loader, additional_outputs=["y_predset"]
                )
                with torch.no_grad():
                    expected = np.concatenate(
                        [np.mean([m.eval()(**batch)["y_prob"].numpy() for m in built], axis=0) for batch in loader]
                    )
                np.testing.assert_allclose(y_prob, expected, rtol=1e-5)
                self.assertEqual(y_prob.shape, (12, columns))
                self.assertEqual(extra["y_predset"].shape, (12, 2 if mode == "binary" else 3))
                self.assertGreater(loss, 0.0)
                self.assertEqual(len(y_true), 12)

    def test_training_members_stay_in_evaluation_mode_after_eval(self):
        data = dataset("multiclass")
        built = members(data)
        for model in built:
            model.train()
        predictor = DeepEnsemble(built)
        self.assertFalse(any(model.training for model in built))
        predictor.train()
        predictor.eval()
        self.assertFalse(any(model.training for model in built))


class TestArguments(unittest.TestCase):
    def test_members(self):
        a, b = Fixed([[0.5, 0.5]]), Fixed([[0.5, 0.5]])
        with self.assertRaises(TypeError):
            DeepEnsemble(a)
        with self.assertRaisesRegex(ValueError, "at least two"):
            DeepEnsemble([a])
        with self.assertRaisesRegex(ValueError, "listed twice"):
            DeepEnsemble([a, a])
        with self.assertRaisesRegex(ValueError, "same mode"):
            DeepEnsemble([a, Fixed([[0.5]], mode="binary")])
        other = Fixed([[0.5, 0.5]])
        other.label_keys = ["z"]
        with self.assertRaisesRegex(ValueError, "same label"):
            DeepEnsemble([a, other])
        with self.assertRaises(NotImplementedError):
            DeepEnsemble([Fixed([[0.5]], mode="regression"), Fixed([[0.5]], mode="regression")])
        for bad in (0.0, 1.0, True, "0.1"):
            with self.subTest(alpha=bad), self.assertRaises(ValueError):
                DeepEnsemble([a, b], alpha=bad)

    def test_members_with_different_class_counts_are_refused(self):
        predictor = DeepEnsemble([Fixed([[0.5, 0.5]]), Fixed([[0.2, 0.3, 0.5]])])
        with self.assertRaisesRegex(ValueError, "output shape"):
            predictor(x=torch.zeros(1, 1))


if __name__ == "__main__":
    unittest.main()
