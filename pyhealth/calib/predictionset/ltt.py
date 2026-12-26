"""
Learn then Test for multilabel prediction sets.

Paper:

    Angelopoulos, Anastasios N., Stephen Bates, Emmanuel J. Candes, Michael I.
    Jordan, and Lihua Lei. "Learn then Test: Calibrating Predictive Algorithms
    to Achieve Risk Control." https://arxiv.org/abs/2110.01052
"""

import warnings

import numpy as np
import torch
from scipy.special import rel_entr
from scipy.stats import binom
from torch.utils.data import IterableDataset

from pyhealth.calib.base_classes import SetPredictor
from pyhealth.calib.utils import prepare_numpy_dataset
from pyhealth.models import BaseModel

__all__ = ["LearnThenTest"]

RISKS = ("fnr", "fdr")
PROCEDURES = ("fixed_sequence", "bonferroni")


def _hb_p_value(mean_loss, n, alpha):
    """Hoeffding-Bentkus p-value for the hypothesis risk > alpha (Proposition 1).

    min(exp(-n h1(min(R, alpha), alpha)), e P(Bin(n, alpha) <= ceil(n R))), with
    h1(a, b) = a log(a/b) + (1 - a) log((1 - a)/(1 - b)), for losses in [0, 1].
    """
    a = min(mean_loss, alpha)
    hoeffding = np.exp(-n * (rel_entr(a, alpha) + rel_entr(1.0 - a, 1.0 - alpha)))
    # The tolerance keeps a total that is an integer in exact arithmetic from rounding up.
    bentkus = np.e * binom.cdf(np.ceil(n * mean_loss - 1e-9), n, alpha)
    return float(min(hoeffding, bentkus, 1.0))


def _mean_loss(y_prob, positive, threshold, risk):
    """Calibration risk of the sets {labels with probability >= threshold}."""
    sets = y_prob >= threshold
    if risk == "fnr":  # share of a sample's true labels missed; 0 without true labels
        return np.mean(
            (positive & ~sets).sum(axis=1) / np.maximum(positive.sum(axis=1), 1)
        )
    # share of a set's labels that are false; 0 for an empty set
    return np.mean((sets & ~positive).sum(axis=1) / np.maximum(sets.sum(axis=1), 1))


def _safest_threshold(risk):
    """A threshold whose risk is 0 by construction: every label, or none."""
    return 0.0 if risk == "fnr" else np.inf


def _ltt_threshold(y_prob, y_true, alpha, delta, risk, procedure, thresholds):
    """The least conservative certified threshold, or None if none is certified.

    The grid is ordered from the conservative end: low thresholds (large sets) for
    the false negative rate, high thresholds (small sets) for the false discovery
    rate. Fixed sequence testing rejects hypotheses in that order at level delta
    until the first failure; Bonferroni tests every threshold at delta / size.
    """
    y_prob = np.asarray(y_prob, dtype=np.float64)
    positive = np.asarray(y_true) > 0.5
    n = len(y_prob)
    ordered = np.sort(np.asarray(thresholds, dtype=np.float64))
    if risk == "fdr":
        ordered = ordered[::-1]

    def p_value(threshold):
        return _hb_p_value(_mean_loss(y_prob, positive, threshold, risk), n, alpha)

    certified = None
    for threshold in ordered:
        if procedure == "fixed_sequence":
            if p_value(threshold) > delta:
                break
            certified = threshold
        elif p_value(threshold) <= delta / len(ordered):
            certified = threshold  # later ones are less conservative
    return None if certified is None else float(certified)


class LearnThenTest(SetPredictor):
    """Learn then Test risk control for multilabel classification.

    Prediction sets hold every label whose probability is at least a threshold. The
    threshold is certified by multiple testing so that, with probability at least
    ``1 - delta`` over the calibration set, the risk on new samples is at most
    ``alpha`` (Theorem 1). Conformal risk control bounds the expected risk instead and
    needs a loss that is monotone in the threshold; Learn then Test can also control
    the false discovery rate, which is not monotone.

    Args:
        model: A trained multilabel model.
        alpha: Largest acceptable risk, in (0, 1).
        delta: Probability of exceeding it that is tolerated, in (0, 1).
        risk: ``"fnr"`` (default), the false negative rate, or ``"fdr"``, the false
            discovery rate, each averaged over samples.
        procedure: ``"fixed_sequence"`` (default) or ``"bonferroni"``.
        n_thresholds: Size of the evenly spaced threshold grid on [0, 1].

    Examples:
        >>> from pyhealth.calib.predictionset import LearnThenTest
        >>> from pyhealth.datasets import create_sample_dataset
        >>> from pyhealth.models import MLP
        >>> samples = [
        ...     {"patient_id": f"p{i}", "x": [float(i), 1.0], "labels": [i % 3]}
        ...     for i in range(40)
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples, {"x": "tensor"}, {"labels": "multilabel"}
        ... )
        >>> predictor = LearnThenTest(MLP(dataset), alpha=0.2, delta=0.1)
        >>> predictor.calibrate(cal_dataset=dataset)
        >>> 0.0 <= float(predictor.t) <= 1.0
        True
    """

    def __init__(
        self,
        model: BaseModel,
        alpha: float,
        delta: float = 0.1,
        risk: str = "fnr",
        procedure: str = "fixed_sequence",
        n_thresholds: int = 1001,
        debug: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(model, **kwargs)
        if model.mode != "multilabel":
            raise NotImplementedError("LearnThenTest supports multilabel models")
        for name, value in (("alpha", alpha), ("delta", delta)):
            if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
                raise TypeError(f"{name} must be a float in (0, 1)")
            if not 0.0 < float(value) < 1.0:
                raise ValueError(f"{name} must be in (0, 1), got {value}")
        if risk not in RISKS:
            raise ValueError(f"risk must be one of {RISKS}, got {risk!r}")
        if procedure not in PROCEDURES:
            raise ValueError(f"procedure must be one of {PROCEDURES}, got {procedure!r}")
        if not isinstance(n_thresholds, int) or n_thresholds < 2:
            raise ValueError("n_thresholds must be an integer of at least 2")

        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()
        self.device = self.model.device
        self.debug = debug
        self.alpha = float(alpha)
        self.delta = float(delta)
        self.risk = risk
        self.procedure = procedure
        self.thresholds = np.linspace(0.0, 1.0, n_thresholds)
        self.t = None
        self.certified = None

    def calibrate(self, cal_dataset: IterableDataset):
        """Certify a threshold on a calibration set.

        If none can be certified, the sets that have risk 0 by construction are used
        (every label for the false negative rate, no label for the false discovery
        rate), ``certified`` is False and a warning says so.

        Args:
            cal_dataset: Calibration set.
        """
        data = prepare_numpy_dataset(
            self.model, cal_dataset, ["y_prob", "y_true"], debug=self.debug
        )
        if len(data["y_prob"]) == 0:
            raise ValueError("calibration dataset is empty")
        threshold = _ltt_threshold(
            data["y_prob"], data["y_true"], self.alpha, self.delta,
            self.risk, self.procedure, self.thresholds,
        )
        self.certified = threshold is not None
        if threshold is None:
            threshold = _safest_threshold(self.risk)
            warnings.warn(
                f"LearnThenTest: no threshold could be certified for {self.risk} <= "
                f"{self.alpha} at delta {self.delta} with {len(data['y_prob'])} "
                "calibration samples; using the sets with risk 0 by construction",
                UserWarning,
                stacklevel=2,
            )
        self.t = torch.tensor(threshold, device=self.device, dtype=torch.float64)

    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
        """Forward propagation, adding ``y_predset`` (a bool tensor over labels)."""
        if self.t is None:
            raise RuntimeError("LearnThenTest must be calibrated before forward")
        pred = self.model(**kwargs)
        pred["y_predset"] = pred["y_prob"].double() >= self.t
        return pred
