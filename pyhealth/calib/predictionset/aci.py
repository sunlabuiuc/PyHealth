"""
Adaptive Conformal Inference for prediction under distribution shift.

Paper:

    Gibbs, Isaac, and Emmanuel Candes. "Adaptive Conformal Inference Under
    Distribution Shift." NeurIPS 2021. https://arxiv.org/abs/2106.00170
"""

from bisect import bisect_left, insort
from collections import deque

import numpy as np
import torch
from torch.utils.data import IterableDataset

from pyhealth.calib.base_classes import SetPredictor
from pyhealth.calib.utils import prepare_numpy_dataset
from pyhealth.models import BaseModel

__all__ = ["AdaptiveConformalInference"]


class AdaptiveConformalInference(SetPredictor):
    """Online conformal prediction that adapts its level to observed errors.

    Samples arrive one at a time, in the order they are passed. Each prediction uses
    the current level ``alpha_t``: the set holds the outputs whose score is at most
    the ``1 - alpha_t`` quantile of the scores seen so far. When the label is then
    observed, ``alpha_{t+1} = alpha_t + gamma * (alpha - err_t)`` where ``err_t`` is 1
    if the label was left out (Eq. 2 of the paper). Whatever the data does, the share
    of errors over T steps stays within ``(max(alpha, 1 - alpha) + gamma) / (T * gamma)``
    of ``alpha`` (Proposition 4.1).

    For classification the score of class k is ``1 - p_k``; for regression it is
    ``|y - prediction|`` and the output is an interval ``y_interval``.

    Passing the label key to :meth:`forward` gives feedback: each row is predicted
    before its own label is used. State carries over between calls; :meth:`calibrate`
    and :meth:`reset` start again.

    Args:
        model: A trained multiclass, binary or regression model.
        alpha: Target long-run miscoverage in (0, 1).
        gamma: Step size, positive (the paper uses 0.005).
        window: Keep only the most recent ``window`` scores for the quantile, or all.

    Examples:
        >>> from pyhealth.calib.predictionset import AdaptiveConformalInference
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.models import MLP
        >>> samples = [{"patient_id": f"p{i}", "x": [float(i)], "label": i % 2} for i in range(20)]
        >>> dataset = create_sample_dataset(samples, {"x": "tensor"}, {"label": "binary"})
        >>> predictor = AdaptiveConformalInference(MLP(dataset), alpha=0.2)
        >>> predictor.calibrate(cal_dataset=dataset)
        >>> out = predictor(**next(iter(get_dataloader(dataset, batch_size=4))))
        >>> out["y_predset"].shape[0], out["alpha_t"].shape[0]
        (4, 4)
    """

    requires_feedback = True

    def __init__(
        self,
        model: BaseModel,
        alpha: float,
        gamma: float = 0.005,
        window: int | None = None,
        debug: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(model, **kwargs)
        # SetPredictor presents a binary model as two classes where supported.
        self.task_mode = model.mode
        if self.task_mode not in ("multiclass", "binary", "regression"):
            raise NotImplementedError(
                "AdaptiveConformalInference supports multiclass, binary and regression"
            )
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating)):
            raise TypeError("alpha must be a float in (0, 1)")
        if not 0.0 < float(alpha) < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if not float(gamma) > 0:
            raise ValueError("gamma must be positive")
        if window is not None and (not isinstance(window, int) or window < 1):
            raise ValueError("window must be a positive integer or None")
        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()
        self.device = model.device
        self.debug = debug
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.window = window
        self.label_key = getattr(model, "label_keys", ["label"])[0]
        self._calibration_scores = None
        self.alpha_t = None
        self._scores = None

    def _probabilities(self, y_prob):
        """Probabilities over every class, from whatever the model returns."""
        probabilities = np.asarray(y_prob, dtype=np.float64)
        if probabilities.ndim == 1:
            probabilities = probabilities[:, None]
        if probabilities.shape[1] == 1:  # binary: [1 - p, p]
            probabilities = np.concatenate([1.0 - probabilities, probabilities], axis=1)
        return probabilities

    def calibrate(self, cal_dataset: IterableDataset):
        """Collect the initial scores and start at ``alpha_1 = alpha``."""
        data = prepare_numpy_dataset(
            self.model, cal_dataset, ["y_prob", "y_true"], debug=self.debug
        )
        if len(data["y_true"]) == 0:
            raise ValueError("calibration dataset is empty")
        truth = np.asarray(data["y_true"])
        if self.task_mode == "regression":
            scores = np.abs(
                truth.reshape(-1).astype(np.float64)
                - np.asarray(data["y_prob"], dtype=np.float64).reshape(-1)
            )
        else:
            probabilities = self._probabilities(data["y_prob"])
            rows = np.arange(len(probabilities))
            scores = 1.0 - probabilities[rows, truth.reshape(-1).astype(int)]
        self._calibration_scores = scores
        self.reset()

    def reset(self):
        """Return to the state right after calibration."""
        if self._calibration_scores is None:
            raise RuntimeError("calibrate() first")
        self._scores = deque(self._calibration_scores.tolist(), maxlen=self.window)
        # the same scores kept sorted, so a step costs no more than an insertion
        self._sorted = sorted(self._scores)
        self.alpha_t = self.alpha

    def _threshold(self):
        if self.alpha_t <= 0:
            return np.inf
        if self.alpha_t >= 1:
            return -np.inf
        # split conformal quantile: the ceil((1 - alpha_t)(n + 1))-th smallest score
        n = len(self._sorted)
        rank = int(np.ceil((1 - self.alpha_t) * (n + 1) - 1e-9)) - 1
        return np.inf if rank >= n else self._sorted[rank]

    def _update(self, score, error):
        self.alpha_t += self.gamma * (self.alpha - float(error))
        score = float(score)
        if len(self._scores) == self._scores.maxlen:  # the window drops its oldest
            del self._sorted[bisect_left(self._sorted, self._scores[0])]
        self._scores.append(score)
        insort(self._sorted, score)

    def _predict(self, **kwargs) -> dict[str, torch.Tensor]:
        """Predict row by row, updating after each row when labels are passed.

        Returns the model's outputs with ``y_predset`` (classification) or
        ``y_interval`` (regression), and ``alpha_t``, the level used for each row.
        """
        if self.alpha_t is None:
            raise RuntimeError("AdaptiveConformalInference must be calibrated before forward")
        labels = kwargs.get(self.label_key)
        pred = self.model(**kwargs)  # the label stays in, so loss and y_true come back
        device = pred["y_prob"].device
        if labels is not None:
            labels = torch.as_tensor(labels).detach().cpu().numpy().reshape(-1)

        if self.task_mode == "regression":
            point = pred["y_prob"].detach().cpu().numpy().astype(np.float64).reshape(-1)
            rows = len(point)
        else:
            native = pred.pop("_binary_outputs", None)
            if native is not None:
                pred.update(native)
            probabilities = self._probabilities(pred["y_prob"].detach().cpu().numpy())
            rows = len(probabilities)
        if labels is not None and len(labels) != rows:
            raise ValueError("one label per row is needed for feedback")

        levels, outputs = [], []
        for i in range(rows):
            threshold = self._threshold()
            levels.append(self.alpha_t)
            if self.task_mode == "regression":
                outputs.append([point[i] - threshold, point[i] + threshold])
                if labels is not None:
                    score = abs(float(labels[i]) - point[i])
                    self._update(score, score > threshold)
            else:
                scores = 1.0 - probabilities[i]
                outputs.append(scores <= threshold)
                if labels is not None:
                    score = scores[int(labels[i])]
                    self._update(score, score > threshold)

        key = "y_interval" if self.task_mode == "regression" else "y_predset"
        pred[key] = torch.as_tensor(np.asarray(outputs), device=device)
        pred["alpha_t"] = torch.as_tensor(np.asarray(levels), device=device)
        return pred
