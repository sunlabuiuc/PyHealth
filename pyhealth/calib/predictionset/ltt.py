"""
Learn then Test for multilabel prediction sets and segmentation masks.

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
from pyhealth.calib.predictionset.crc import SEGMENTATION_MODES, _foreground
from pyhealth.calib.utils import prepare_numpy_dataset
from pyhealth.datasets import get_dataloader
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


def _ordered(thresholds, risk):
    """The grid from the conservative end: ascending for FNR, descending for FDR."""
    ordered = np.sort(np.asarray(thresholds, dtype=np.float64))
    return ordered if risk == "fnr" else ordered[::-1]


def _certify(ordered, risk_at, n, alpha, delta, procedure):
    """The least conservative certified threshold, or None if none is certified.

    ``risk_at(i)`` is the mean calibration loss at ``ordered[i]``. Fixed sequence
    testing rejects hypotheses in the order of the grid at level delta until the
    first failure; Bonferroni tests every threshold at delta / size.
    """
    certified = None
    for i, threshold in enumerate(ordered):
        p_value = _hb_p_value(risk_at(i), n, alpha)
        if procedure == "fixed_sequence":
            if p_value > delta:
                break
            certified = threshold
        elif p_value <= delta / len(ordered):
            certified = threshold  # later ones are less conservative
    return None if certified is None else float(certified)


def _ltt_threshold(y_prob, y_true, alpha, delta, risk, procedure, thresholds):
    """The certified threshold for multilabel probabilities, or None.

    The grid is ordered from the conservative end: low thresholds (large sets) for
    the false negative rate, high thresholds (small sets) for the false discovery
    rate.
    """
    y_prob = np.asarray(y_prob, dtype=np.float64)
    positive = np.asarray(y_true) > 0.5
    ordered = _ordered(thresholds, risk)

    def risk_at(i):
        return _mean_loss(y_prob, positive, ordered[i], risk)

    return _certify(ordered, risk_at, len(y_prob), alpha, delta, procedure)


def _image_losses(probability, positive, valid, grid, risk):
    """One image's loss at every threshold of ``grid`` (ascending).

    ``probability``, ``positive`` and ``valid`` have the image's shape; ``grid`` is
    on the same device. The predicted mask at threshold t holds the pixels with
    probability >= t. ``"fnr"`` is the share of the true foreground it misses (0
    without foreground) and ``"fdr"`` the share of its pixels that are not
    foreground (0 when empty). Pixels that are not ``valid`` are not counted.
    """

    def at_least(values):  # how many values are >= each threshold
        below = torch.searchsorted(grid, values, right=True)  # thresholds <= the value
        counts = torch.bincount(below, minlength=len(grid) + 1)
        return counts.flip(0).cumsum(0).flip(0)[1:].double()

    found = at_least(probability[positive])
    if risk == "fnr":
        total = int(positive.sum())
        loss = (total - found) / total if total else torch.zeros_like(found)
    else:
        predicted = at_least(probability[valid])
        loss = (predicted - found) / predicted.clamp_min(1.0)
    return loss.cpu().numpy()


class LearnThenTest(SetPredictor):
    """Learn then Test risk control for multilabel classification and segmentation.

    Prediction sets hold every label whose probability is at least a threshold. The
    threshold is certified by multiple testing so that, with probability at least
    ``1 - delta`` over the calibration set, the risk on new samples is at most
    ``alpha`` (Theorem 1). Conformal risk control bounds the expected risk instead and
    needs a loss that is monotone in the threshold; Learn then Test can also control
    the false discovery rate, which is not monotone.

    For a segmentation model (``segmentation_binary`` or ``segmentation_multiclass``)
    the labels are an image's foreground pixels: the predicted mask holds the pixels
    with foreground probability at least the threshold, and the risk is each image's
    loss averaged over images, so pixels within one image need not be independent.
    Calibration images must be independent and identically distributed.

    Args:
        model: A trained multilabel or segmentation model.
        alpha: Largest acceptable risk, in (0, 1).
        delta: Probability of exceeding it that is tolerated, in (0, 1).
        risk: ``"fnr"`` (default), the false negative rate, or ``"fdr"``, the false
            discovery rate, each averaged over samples.
        procedure: ``"fixed_sequence"`` (default) or ``"bonferroni"``.
        n_thresholds: Size of the evenly spaced threshold grid on [0, 1].
        thresholds: A grid of your own in [0, 1], used instead of ``n_thresholds``.
            It must be chosen without looking at the calibration data. Segmentation
            probabilities often pile up near 0 and 1, where a log-spaced grid is
            finer than an even one.
        target_class: Segmentation only: the class to protect. Default: every
            class but 0 (the background).
        ignore_index: Segmentation only: mask value that is left out of both risks.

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

        Segmentation masks, with any model in a segmentation mode:

        >>> class Probabilities(torch.nn.Module):  # stands in for a trained UNet
        ...     mode, device = "segmentation_binary", torch.device("cpu")
        ...     def forward(self, image, mask=None, **kwargs):
        ...         return {"y_prob": image, "y_true": mask}
        >>> images = [
        ...     {"patient_id": f"p{i}", "image": [[[0.9, 0.2]]], "mask": [[1.0, 0.0]]}
        ...     for i in range(40)
        ... ]
        >>> masks = create_sample_dataset(images, {"image": "tensor"}, {"mask": "tensor"})
        >>> predictor = LearnThenTest(Probabilities(), alpha=0.2, risk="fdr")
        >>> predictor.calibrate(cal_dataset=masks)
        >>> predictor(image=torch.tensor([[[[0.9, 0.2]]]]))["y_predset"].tolist()
        [[[True, False]]]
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
        thresholds=None,
        target_class: int | None = None,
        ignore_index: int | None = 255,
        **kwargs,
    ) -> None:
        super().__init__(model, **kwargs)
        if model.mode != "multilabel" and model.mode not in SEGMENTATION_MODES:
            raise NotImplementedError(
                "LearnThenTest supports multilabel and segmentation models"
            )
        if model.mode == "multilabel" and target_class is not None:
            raise ValueError("target_class applies to segmentation models")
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
        if thresholds is None:
            grid = np.linspace(0.0, 1.0, n_thresholds)
        else:
            grid = np.unique(np.asarray(thresholds, dtype=np.float64))
            if grid.size == 0 or not ((grid >= 0.0) & (grid <= 1.0)).all():
                raise ValueError("thresholds must be numbers in [0, 1]")

        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()
        self.device = self.model.device
        self.debug = debug
        self.alpha = float(alpha)
        self.delta = float(delta)
        self.risk = risk
        self.procedure = procedure
        self.thresholds = grid
        self.target_class = target_class
        self.ignore_index = ignore_index
        self.segmentation = model.mode in SEGMENTATION_MODES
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
        if self.segmentation:
            threshold, n = self._segmentation_threshold(cal_dataset)
        else:
            data = prepare_numpy_dataset(
                self.model, cal_dataset, ["y_prob", "y_true"], debug=self.debug
            )
            n = len(data["y_prob"])
            if n == 0:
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
                f"{self.alpha} at delta {self.delta} with {n} "
                "calibration samples; using the sets with risk 0 by construction",
                UserWarning,
                stacklevel=2,
            )
        self.t = torch.tensor(threshold, device=self.device, dtype=torch.float64)

    def _segmentation_threshold(self, cal_dataset):
        """Sum each image's losses over the grid, one image at a time."""
        total, n, grid = None, 0, None
        # one image per batch: images of different sizes are never padded
        with torch.no_grad():
            for batch in get_dataloader(cal_dataset, 1, shuffle=False):
                out = self.model(**batch)
                probability, positive = _foreground(
                    out["y_prob"], out["y_true"], self.target_class, self.ignore_index
                )
                truth = out["y_true"]
                if truth.ndim == probability.ndim + 1:
                    truth = truth[:, 0]
                valid = torch.ones_like(positive)
                if self.ignore_index is not None:
                    valid = truth != self.ignore_index
                if grid is None:
                    grid = torch.as_tensor(self.thresholds, device=probability.device)
                for image, mask, counted in zip(probability, positive, valid):
                    losses = _image_losses(
                        image.contiguous(), mask, counted, grid, self.risk
                    )
                    total = losses if total is None else total + losses
                    n += 1
        if not n:
            raise ValueError("calibration dataset is empty")
        mean = total / n  # ascending thresholds, as self.thresholds
        if self.risk == "fdr":
            mean = mean[::-1]
        ordered = _ordered(self.thresholds, self.risk)
        threshold = _certify(
            ordered, mean.__getitem__, n, self.alpha, self.delta, self.procedure
        )
        return threshold, n

    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
        """Forward propagation, adding ``y_predset``.

        A bool tensor over labels, or for segmentation the predicted foreground
        masks of shape (batch, *spatial).
        """
        if self.t is None:
            raise RuntimeError("LearnThenTest must be calibrated before forward")
        pred = self.model(**kwargs)
        if self.segmentation:
            probability, _ = _foreground(
                pred["y_prob"], None, self.target_class, self.ignore_index
            )
        else:
            probability = pred["y_prob"].double()
        pred["y_predset"] = probability >= self.t
        return pred
