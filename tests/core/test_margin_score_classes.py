"""Every score-then-quantile class accepts score_type="margin" and keeps its coverage."""

import numpy as np
import pytest
import torch

from pyhealth.calib.predictionset import (
    LABEL,
    RC3P,
    RLCP,
    BaseConformal,
    ClusterLabel,
    ConditionalCalibration,
    CovariateLabel,
    LabelShift,
    NeighborhoodLabel,
    PACConformal,
)
from pyhealth.datasets import get_dataloader

K = 3
ALPHA = 0.2


class _SoftmaxModel(torch.nn.Module):
    """Return known class probabilities instead of training a network."""

    mode = "multiclass"

    def __init__(self):
        super().__init__()
        self.register_buffer("_device", torch.empty(0))

    @property
    def device(self):
        return self._device.device

    def forward(self, p0, p1, p2, label=None, embed=False):
        columns = [
            torch.as_tensor(column, dtype=torch.float64, device=self.device)
            for column in (p0, p1, p2)
        ]
        probabilities = torch.stack(columns, dim=1)
        result = {"y_prob": probabilities}
        if label is not None:
            result["y_true"] = torch.as_tensor(label, device=self.device).long()
        if embed:
            result["embed"] = probabilities
        return result


def _samples(seed, count):
    rng = np.random.default_rng(seed)
    probabilities = rng.dirichlet(np.full(K, 0.6), size=count)
    labels = np.array([rng.choice(K, p=row) for row in probabilities])
    return [
        {"p0": float(p[0]), "p1": float(p[1]), "p2": float(p[2]), "label": int(y)}
        for p, y in zip(probabilities, labels)
    ]


def _embeddings(samples):
    return np.array([[s["p0"], s["p1"], s["p2"]] for s in samples])


def _build(method, score_type):
    model = _SoftmaxModel()
    params = {"alpha": ALPHA, "score_type": score_type, "random_state": 7}
    if method is ClusterLabel:
        params["n_clusters"] = 3
    if method is NeighborhoodLabel:
        params.update(k_neighbors=200, lambda_L=1.0)
    return method(model, **params)


def _calibrate(predictor, samples):
    embeddings = _embeddings(samples)
    if isinstance(predictor, ClusterLabel):
        predictor.calibrate(
            samples, train_embeddings=embeddings[:600], cal_embeddings=embeddings
        )
    elif isinstance(predictor, (NeighborhoodLabel, RLCP)):
        predictor.calibrate(samples, cal_embeddings=embeddings)
    elif isinstance(predictor, CovariateLabel):
        predictor.calibrate(samples, cal_weights=np.ones(len(samples)))
    elif isinstance(predictor, LabelShift):
        uniform = [1 / K] * K
        predictor.calibrate(
            samples, target_label_dist=uniform, source_label_dist=uniform
        )
    else:
        predictor.calibrate(samples)


def _predict_sets(predictor, test):
    batch = next(iter(get_dataloader(test, batch_size=len(test), shuffle=False)))
    with torch.no_grad():
        return predictor(**batch)["y_predset"].numpy().astype(bool)


METHODS = [
    LABEL,
    BaseConformal,
    ClusterLabel,
    CovariateLabel,
    NeighborhoodLabel,
    RC3P,
    LabelShift,
    PACConformal,
    RLCP,
    ConditionalCalibration,
]


@pytest.mark.parametrize("method", METHODS, ids=lambda m: m.__name__)
def test_margin_score_keeps_marginal_coverage(method):
    calibration, test = _samples(1, 3000), _samples(2, 3000)
    predictor = _build(method, "margin")
    _calibrate(predictor, calibration)
    sets = _predict_sets(predictor, test)
    truth = np.array([row["label"] for row in test])
    coverage = sets[np.arange(len(truth)), truth].mean()

    assert coverage >= 1 - ALPHA - 0.04, (method.__name__, coverage)
    assert coverage <= 1 - ALPHA + 0.08, (method.__name__, coverage)


@pytest.mark.parametrize("method", METHODS, ids=lambda m: m.__name__)
def test_margin_score_builds_different_sets_than_threshold(method):
    calibration, test = _samples(1, 1500), _samples(2, 1500)
    margin, threshold = _build(method, "margin"), _build(method, "threshold")
    _calibrate(margin, calibration)
    _calibrate(threshold, calibration)

    assert (_predict_sets(margin, test) != _predict_sets(threshold, test)).any()


def test_group_conditional_margin_keeps_coverage_and_differs_from_threshold():
    from pyhealth.calib.predictionset import GroupConditionalConformal

    def prepare(seed):
        samples = _samples(seed, 3000)
        probabilities = np.array([[s["p0"], s["p1"], s["p2"]] for s in samples])
        labels = np.array([s["label"] for s in samples])
        groups = np.array(["A", "B", "C"])[np.arange(len(samples)) % 3]
        return probabilities, labels, groups

    cal_prob, cal_labels, cal_groups = prepare(1)
    test_prob, test_labels, test_groups = prepare(2)
    sets = {}
    for score_type in ("margin", "threshold"):
        predictor = GroupConditionalConformal(
            _SoftmaxModel(), alpha=ALPHA, score_type=score_type, random_state=7
        )
        predictor.calibrate(scores=cal_prob, labels=cal_labels, groups=cal_groups)
        with torch.no_grad():
            out = predictor(y_prob=torch.tensor(test_prob), subgroup=list(test_groups))
        sets[score_type] = out["y_predset"].numpy().astype(bool)

    covered = sets["margin"][np.arange(len(test_labels)), test_labels]
    for group in ("A", "B", "C"):
        assert covered[test_groups == group].mean() >= 1 - ALPHA - 0.05, group
    assert (sets["margin"] != sets["threshold"]).any()
