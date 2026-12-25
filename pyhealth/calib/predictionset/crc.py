"""
Conformal Risk Control for multilabel prediction sets and segmentation masks.

Paper:

    Angelopoulos, Anastasios N., Stephen Bates, Adam Fisch, Lihua Lei, and Tal
    Schuster. "Conformal Risk Control." ICLR 2024.
    https://arxiv.org/abs/2208.02814
"""

import numpy as np
import torch
from torch.utils.data import IterableDataset

from pyhealth.calib.base_classes import SetPredictor
from pyhealth.calib.utils import prepare_numpy_dataset
from pyhealth.datasets import get_dataloader
from pyhealth.models import BaseModel

__all__ = ["ConformalRiskControl"]

LOSSES = ("fnr", "miscoverage")
SEGMENTATION_MODES = ("segmentation_binary", "segmentation_multiclass")

# Weights such as 1/3 summed in floating point can land a few ulps above a budget that
# they equal in exact arithmetic.
_TOLERANCE = 1e-9


def _loss_steps(y_prob, y_true, loss):
    """Where each calibration sample's loss increases as the threshold rises.

    A set holds the labels with probability >= t. Raising t past a true label's
    probability loses that label. Returns those probabilities and the loss each one
    adds: ``1 / (number of true labels)`` for the false negative rate, and 1 at a
    sample's smallest true-label probability for miscoverage. A sample without true
    labels has loss 0 at every threshold.
    """
    positive = np.asarray(y_true) > 0.5
    probabilities = np.asarray(y_prob, dtype=np.float64)
    if loss == "fnr":
        rows, columns = np.nonzero(positive)
        weights = 1.0 / positive.sum(axis=1)[rows]
        return probabilities[rows, columns], weights
    has_positive = positive.any(axis=1)
    smallest = np.where(positive, probabilities, np.inf).min(axis=1)
    return smallest[has_positive], np.ones(int(has_positive.sum()))


def _crc_threshold(y_prob, y_true, alpha, loss):
    """The probability threshold t = 1 - lambda_hat of the paper's Eq. 4.

    With B = 1, lambda_hat = inf{lambda : (sum_i L_i(lambda) + 1) / (n + 1) <= alpha},
    so t is the largest threshold whose total calibration loss is at most
    ``alpha * (n + 1) - 1``. Returns ``-inf`` (every label) when no threshold
    satisfies it, and 1.0 (lambda = 0) when every threshold does.
    """
    values, weights = _loss_steps(y_prob, y_true, loss)
    return _threshold_from_steps(values, weights, len(y_prob), alpha)


def _threshold_from_steps(values, weights, n, alpha):
    """The largest threshold whose total loss over ``n`` samples fits the budget."""
    budget = alpha * (n + 1) - 1.0
    if budget < -_TOLERANCE:
        return -np.inf
    order = np.argsort(values, kind="stable")
    values, total = values[order], np.cumsum(weights[order])
    over = np.nonzero(total > budget + _TOLERANCE)[0]
    if len(over) == 0:
        return 1.0
    return float(values[over[0]])


def _foreground(y_prob, y_true, target_class, ignore_index):
    """Foreground probability and truth of a batch of masks, both (batch, *spatial).

    ``y_prob`` is (batch, channels, *spatial). One channel is the foreground itself.
    With several, the foreground is ``target_class``, or by default everything but
    class 0. Pixels labelled ``ignore_index`` are never counted as foreground.
    """
    probability = y_prob.double()
    if probability.shape[1] == 1:
        if target_class not in (None, 1):
            raise ValueError("a one-channel model only has foreground class 1")
        probability = probability[:, 0]
        target_class = None
    elif target_class is None:
        probability = 1.0 - probability[:, 0]
    elif 0 <= target_class < probability.shape[1]:
        probability = probability[:, target_class]
    else:
        raise ValueError(f"target_class {target_class} is not one of the model's classes")
    if y_true is None:
        return probability, None
    truth = y_true
    if truth.ndim == probability.ndim + 1 and truth.shape[1] == 1:
        truth = truth[:, 0]
    if truth.shape != probability.shape:
        raise ValueError(
            f"mask shape {tuple(truth.shape)} does not match probabilities {tuple(probability.shape)}"
        )
    positive = truth > 0 if target_class is None else truth == target_class
    if ignore_index is not None:
        positive = positive & (truth != ignore_index)
    return probability, positive


class ConformalRiskControl(SetPredictor):
    """Conformal risk control for multilabel classification and segmentation.

    Prediction sets hold every label whose probability is at least a threshold, and
    the threshold is calibrated so that the expected loss on a new sample is at most
    ``alpha`` (Theorem 1 of Angelopoulos et al., for losses that only decrease as
    sets grow, when calibration and test samples are exchangeable).

    For a segmentation model (``segmentation_binary`` or ``segmentation_multiclass``)
    the labels are an image's foreground pixels, as in the paper's tumor segmentation
    example: the predicted mask holds the pixels with foreground probability at least
    the threshold, and ``"fnr"`` is the share of an image's true foreground missed.
    The guarantee is per image, so pixels within one image need not be exchangeable.

    Args:
        model: A trained multilabel or segmentation model.
        alpha: Target expected loss in (0, 1).
        loss: ``"fnr"`` (default), the share of a sample's true labels missing from
            its set, or ``"miscoverage"``, 1 if any true label is missing.
        target_class: Segmentation only: the class to protect. Default: every
            class but 0 (the background).
        ignore_index: Segmentation only: mask value that is never foreground.

    Examples:
        >>> import torch
        >>> from pyhealth.calib.predictionset import ConformalRiskControl
        >>> from pyhealth.datasets import create_sample_dataset
        >>> from pyhealth.models import MLP
        >>> samples = [
        ...     {"patient_id": f"p{i}", "x": [float(i), 1.0], "labels": [i % 3]}
        ...     for i in range(12)
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples, {"x": "tensor"}, {"labels": "multilabel"}
        ... )
        >>> predictor = ConformalRiskControl(MLP(dataset), alpha=0.2)
        >>> predictor.calibrate(cal_dataset=dataset)
        >>> 0.0 <= float(predictor.t) <= 1.0
        True
    """

    def __init__(
        self,
        model: BaseModel,
        alpha: float,
        loss: str = "fnr",
        debug: bool = False,
        target_class: int | None = None,
        ignore_index: int | None = 255,
        **kwargs,
    ) -> None:
        super().__init__(model, **kwargs)
        if model.mode != "multilabel" and model.mode not in SEGMENTATION_MODES:
            raise NotImplementedError(
                "ConformalRiskControl supports multilabel and segmentation models"
            )
        if model.mode == "multilabel" and target_class is not None:
            raise ValueError("target_class applies to segmentation models")
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating)):
            raise TypeError("alpha must be a float in (0, 1)")
        if not 0.0 < float(alpha) < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if loss not in LOSSES:
            raise ValueError(f"loss must be one of {LOSSES}, got {loss!r}")

        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()
        self.device = self.model.device
        self.debug = debug
        self.alpha = float(alpha)
        self.loss = loss
        self.target_class = target_class
        self.ignore_index = ignore_index
        self.segmentation = model.mode in SEGMENTATION_MODES
        self.t = None

    def calibrate(self, cal_dataset: IterableDataset):
        """Choose the threshold on a calibration set.

        Args:
            cal_dataset: Calibration set.
        """
        if self.segmentation:
            threshold = self._segmentation_threshold(cal_dataset)
        else:
            data = prepare_numpy_dataset(
                self.model, cal_dataset, ["y_prob", "y_true"], debug=self.debug
            )
            if len(data["y_prob"]) == 0:
                raise ValueError("calibration dataset is empty")
            threshold = _crc_threshold(
                data["y_prob"], data["y_true"], self.alpha, self.loss
            )
        self.t = torch.tensor(threshold, device=self.device, dtype=torch.float64)

    def _segmentation_threshold(self, cal_dataset):
        """Keep only each image's foreground probabilities, one image at a time."""
        values, weights, n = [], [], 0
        # one image per batch: images of different sizes are never padded
        with torch.no_grad():
            for batch in get_dataloader(cal_dataset, 1, shuffle=False):
                out = self.model(**batch)
                probability, positive = _foreground(
                    out["y_prob"], out["y_true"], self.target_class, self.ignore_index
                )
                for image, mask in zip(probability, positive):
                    n += 1
                    found = image[mask].cpu().numpy()
                    if not len(found):
                        continue  # nothing to miss: loss 0 at every threshold
                    if self.loss == "fnr":
                        values.append(found)
                        weights.append(np.full(len(found), 1.0 / len(found)))
                    else:
                        values.append(found.min(keepdims=True))
                        weights.append(np.ones(1))
        if not n:
            raise ValueError("calibration dataset is empty")
        return _threshold_from_steps(
            np.concatenate(values or [np.empty(0)]),
            np.concatenate(weights or [np.empty(0)]),
            n,
            self.alpha,
        )

    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
        """Forward propagation, adding ``y_predset``.

        A bool tensor over labels, or for segmentation the predicted foreground
        masks of shape (batch, *spatial).
        """
        if self.t is None:
            raise RuntimeError("ConformalRiskControl must be calibrated before forward")
        pred = self.model(**kwargs)
        if self.segmentation:
            probability, _ = _foreground(
                pred["y_prob"], None, self.target_class, self.ignore_index
            )
        else:
            probability = pred["y_prob"].double()
        pred["y_predset"] = probability >= self.t
        return pred
