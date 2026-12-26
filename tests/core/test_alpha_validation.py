"""Every predictor takes alpha as any real scalar, NumPy types included, and rejects levels outside (0, 1)."""
import unittest

import numpy as np
import torch

from pyhealth.calib.predictionset import (
    LABEL,
    BaseConformal,
    CalibratedMassSet,
    GroupConditionalConformal,
)
from pyhealth.calib.predictionset.cluster import ClusterLabel, NeighborhoodLabel
from pyhealth.calib.predictionset.covariate import KMMCP, CoDrug, CovariateLabel
from pyhealth.calib.predictionset.rc3p import RC3P
from pyhealth.calib.predictionset.selective import SelectiveLTT
from pyhealth.calib.utils import check_class_alpha, extract_embeddings, normalize_alpha
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import MLP

SCALARS = (0.1, np.float32(0.1), np.float64(0.1), np.array(0.1))


def _setup():
    torch.manual_seed(0)
    samples = [{"patient_id": f"p{i}", "x": torch.randn(4).tolist(), "y": i % 3} for i in range(90)]
    data = create_sample_dataset(samples=samples, input_schema={"x": "tensor"}, output_schema={"y": "multiclass"}, dataset_name="alpha")
    return data, MLP(data).eval()


class TestNormalizeAlpha(unittest.TestCase):
    def test_scalars_become_floats_and_sequences_become_arrays(self):
        for alpha in SCALARS:
            self.assertIs(type(normalize_alpha(alpha)), float)
        np.testing.assert_allclose(normalize_alpha([0.1, 0.2]), [0.1, 0.2])

    def test_rejections(self):
        for alpha in (0.0, 1.0, 1.5, -0.1, float("nan"), [], [0.1, 1.0], [[0.1]]):
            with self.assertRaises(ValueError, msg=repr(alpha)):
                normalize_alpha(alpha)
        for alpha in (True, "0.1", ["0.1"]):
            with self.assertRaises(TypeError, msg=repr(alpha)):
                normalize_alpha(alpha)
        with self.assertRaises(ValueError):
            check_class_alpha(np.array([0.1, 0.1]), 3)


class TestPredictors(unittest.TestCase):
    def test_a_numpy_alpha_gives_the_same_sets_as_a_float(self):
        data, model = _setup()
        batch = next(iter(get_dataloader(data, batch_size=90)))
        for cls in (LABEL, BaseConformal):
            sets = []
            for alpha in (0.1, np.float32(0.1)):
                predictor = cls(model, alpha, random_state=0)
                predictor.calibrate(data)
                sets.append(predictor(**batch)["y_predset"])
            self.assertTrue(torch.equal(*sets), cls.__name__)

    def test_every_constructor_takes_numpy_scalars(self):
        _, model = _setup()
        classes = (LABEL, BaseConformal, ClusterLabel, NeighborhoodLabel, CovariateLabel, GroupConditionalConformal, CoDrug, KMMCP, RC3P,
                   SelectiveLTT, CalibratedMassSet)
        for cls in classes:
            for alpha in SCALARS:
                with self.subTest(cls=cls.__name__, alpha=type(alpha).__name__):
                    cls(model, alpha=alpha)

    def test_out_of_range_levels_are_refused(self):
        _, model = _setup()
        for cls in (LABEL, BaseConformal, ClusterLabel, NeighborhoodLabel, CovariateLabel):
            with self.assertRaises(ValueError, msg=cls.__name__):
                cls(model, alpha=1.5)

    def test_a_refused_alpha_leaves_the_model_alone(self):
        _, model = _setup()
        classes = (LABEL, BaseConformal, ClusterLabel, NeighborhoodLabel, CovariateLabel, GroupConditionalConformal, CoDrug, KMMCP, RC3P,
                   SelectiveLTT, CalibratedMassSet)
        for cls in classes:
            model.train()
            with self.subTest(cls=cls.__name__):
                with self.assertRaises(ValueError):
                    cls(model, alpha=1.5)
                self.assertTrue(model.training)
                self.assertTrue(all(p.requires_grad for p in model.parameters()))

    def test_the_neighborhood_predictor_takes_a_single_level(self):
        _, model = _setup()
        with self.assertRaises(TypeError):
            NeighborhoodLabel(model, [0.1, 0.1, 0.1])

    def test_label_refuses_an_unknown_score_type(self):
        _, model = _setup()
        with self.assertRaisesRegex(ValueError, "score_type"):
            LABEL(model, 0.1, score_type="other")

    def test_per_class_alpha_needs_one_level_per_class(self):
        data, model = _setup()
        with self.assertRaises(ValueError):
            LABEL(model, [0.1, 0.1]).calibrate(data)


class TestCalibrate(unittest.TestCase):
    """The NumPy-scalar fix and the per-class length check, through calibrate() of the other two classes that had the float check."""

    def _sets(self, predictor, batch, data, **calibration):
        predictor.calibrate(data, **calibration)
        return predictor(**batch)["y_predset"]

    def test_covariate_label(self):
        data, model = _setup()
        batch = next(iter(get_dataloader(data, batch_size=90)))
        sets = [self._sets(CovariateLabel(model, alpha), batch, data, cal_weights=np.ones(90)) for alpha in (0.1, np.float32(0.1))]
        self.assertTrue(torch.equal(*sets))
        with self.assertRaises(ValueError):
            CovariateLabel(model, [0.1, 0.1]).calibrate(data, cal_weights=np.ones(90))

    def test_cluster_label(self):
        data, model = _setup()
        batch = next(iter(get_dataloader(data, batch_size=90)))
        embeddings = extract_embeddings(model, data)
        sets = [self._sets(ClusterLabel(model, alpha, n_clusters=2), batch, data, train_embeddings=embeddings) for alpha in (0.1, np.float32(0.1))]
        self.assertTrue(torch.equal(*sets))


if __name__ == "__main__":
    unittest.main()
