"""Sanity-baseline prediction sets: trivial reference points for conformal benchmarks.

These are not conformal methods. They are the floor and ceiling a reader needs
to judge a coverage and set-size table: what a set costs when the model is
ignored (``FullSet``), when only the top of the ranking is kept and nothing is
calibrated (``FixedTopK``), and what the set size is when coverage is bought
with a coin flip instead of information (``TrivialRandomized``).

None of them uses the calibration data, so their coverage does not adapt to the
target level ``alpha`` (except ``TrivialRandomized``, whose coverage is
``1 - alpha`` by construction).
"""

import torch

from pyhealth.calib.base_classes import SetPredictor
from pyhealth.calib.predictionset.crc import LOSSES, SEGMENTATION_MODES, _foreground
from pyhealth.calib.randomness import RowStream
from pyhealth.models import BaseModel

__all__ = ["FixedThreshold", "FixedTopK", "FullSet", "TrivialRandomized"]


class _Reference(SetPredictor):
    """Shared plumbing: freeze the model, accept and ignore calibration data."""

    def __init__(self, model: BaseModel, **kwargs) -> None:
        super().__init__(model, **kwargs)
        if self.model.mode != "multiclass":
            raise NotImplementedError(
                f"{type(self).__name__} only supports binary and multiclass "
                "classification"
            )
        for param in model.parameters():
            param.requires_grad = False
        self.model.eval()
        self.device = getattr(model, "device", torch.device("cpu"))
        self._calibrated = False

    def calibrate(self, cal_dataset) -> None:
        """Nothing is fitted; the call only marks the predictor as ready."""
        self._calibrated = True

    def _check_ready(self) -> None:
        if not self._calibrated:
            raise RuntimeError(
                "Model must be calibrated before inference. Call calibrate() first."
            )


class FullSet(_Reference):
    """Always predicts every class: coverage 1, set size K.

    The ceiling of any coverage table, and the answer a method must beat on set
    size to be worth using.

    Args:
        model: A trained classifier.
        alpha: Target miscoverage. Accepted for interface parity, unused.

    Examples:
        >>> predictor = FullSet(model, alpha=0.1)  # doctest: +SKIP
        >>> predictor.calibrate(cal_dataset)  # doctest: +SKIP
    """

    def __init__(self, model: BaseModel, alpha: float = 0.1, **kwargs) -> None:
        super().__init__(model, **kwargs)
        self.alpha = float(alpha)

    def _predict(self, **kwargs) -> dict[str, torch.Tensor]:
        self._check_ready()
        pred = self.model(**kwargs)
        pred["y_predset"] = torch.ones_like(pred["y_prob"], dtype=torch.bool)
        return pred


class FixedTopK(_Reference):
    """Predicts the ``k`` most probable classes, with no calibration.

    ``k=1`` is the plain argmax classifier written as a set. A fixed ``k`` does
    not respond to ``alpha``, so its coverage is whatever the model's top-k
    accuracy happens to be.

    Args:
        model: A trained classifier.
        alpha: Target miscoverage. Accepted for interface parity, unused.
        k: Number of classes in every set (at least 1; values above the number
            of classes give the full set).

    Examples:
        >>> predictor = FixedTopK(model, alpha=0.1, k=2)  # doctest: +SKIP
    """

    def __init__(self, model: BaseModel, alpha: float = 0.1, k: int = 1, **kwargs) -> None:
        super().__init__(model, **kwargs)
        if int(k) < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        self.alpha = float(alpha)
        self.k = int(k)

    def _predict(self, **kwargs) -> dict[str, torch.Tensor]:
        self._check_ready()
        pred = self.model(**kwargs)
        y_prob = pred["y_prob"]
        k = min(self.k, y_prob.shape[1])
        top = torch.topk(y_prob, k, dim=1).indices
        predset = torch.zeros_like(y_prob, dtype=torch.bool)
        predset.scatter_(1, top, True)
        pred["y_predset"] = predset
        return pred


class TrivialRandomized(_Reference):
    """Full set with probability ``1 - alpha``, empty set otherwise.

    The textbook valid-but-useless predictor: coverage is ``1 - alpha`` exactly
    (in expectation) whatever the model says, because the set is chosen by a
    coin flip independent of the input and the label. Its average set size is
    ``K * (1 - alpha)``. A method that cannot beat this on set size is not
    using the model.

    The flips come from a counter-based per-row stream
    (:class:`~pyhealth.calib.randomness.RowStream`), so they do not depend on the
    batch size. The stream advances with every row: call ``eval()`` before a pass
    to repeat the previous one, otherwise a second pass draws new sets.

    Args:
        model: A trained classifier.
        alpha: Target miscoverage, in ``[0, 1]``.
        random_state: Seed of the random stream; ``None`` draws one.

    Examples:
        >>> predictor = TrivialRandomized(model, alpha=0.1, random_state=0)  # doctest: +SKIP
    """

    def __init__(
        self,
        model: BaseModel,
        alpha: float = 0.1,
        random_state: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__(model, **kwargs)
        alpha = float(alpha)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self.alpha = alpha
        self.rng = RowStream(random_state)

    def train(self, mode: bool = True):
        """Entering evaluation mode restarts the random draws, so passes repeat."""
        super().train(mode)
        if not mode:
            self.rng.reset("inf")
        return self

    def _predict(self, **kwargs) -> dict[str, torch.Tensor]:
        self._check_ready()
        pred = self.model(**kwargs)
        y_prob = pred["y_prob"]
        n = y_prob.shape[0]
        u = self.rng.draw(n, 1, "inf")[:, 0]
        keep = torch.as_tensor(u < 1.0 - self.alpha, device=y_prob.device)
        pred["y_predset"] = keep[:, None].expand_as(y_prob).clone()
        return pred


class FixedThreshold(SetPredictor):
    """No-guarantee reference for multilabel and segmentation models.

    The counterpart of what conformal risk control calibrates: keep every label (or
    every foreground pixel) whose probability is at least a *fixed* threshold,
    ``0.5`` by default, and never look at the calibration data. Its risk is whatever
    the model happens to give, so it shows what the guarantee of
    :class:`~pyhealth.calib.predictionset.ConformalRiskControl` buys at a target
    ``alpha``. It exposes the same attributes as that class (``t``, ``loss``,
    ``target_class``, ``ignore_index``), so code
    written for that class can score it unchanged.

    Args:
        model: A trained multilabel or segmentation model.
        alpha: Accepted so it can sit beside calibrated methods; it is not used.
        threshold: Probability a label needs to be kept, in ``[0, 1]``.
        loss: ``"fnr"`` or ``"miscoverage"``: the risk to report for these sets.
            Stored for parity with ``ConformalRiskControl``; this class computes none.
        target_class: Segmentation only: the class to protect. Default: every
            class but 0 (the background).
        ignore_index: Segmentation only: mask value that is never foreground.

    Examples:
        >>> predictor = FixedThreshold(model, alpha=0.1)  # doctest: +SKIP
        >>> predictor.calibrate(cal_dataset)  # doctest: +SKIP
    """

    def __init__(
        self,
        model: BaseModel,
        alpha: float | None = None,
        threshold: float = 0.5,
        loss: str = "fnr",
        target_class: int | None = None,
        ignore_index: int | None = 255,
        **kwargs,
    ) -> None:
        super().__init__(model, **kwargs)
        if model.mode != "multilabel" and model.mode not in SEGMENTATION_MODES:
            raise NotImplementedError("FixedThreshold supports multilabel and segmentation models")
        if model.mode == "multilabel" and target_class is not None:
            raise ValueError("target_class applies to segmentation models")
        if not 0.0 <= float(threshold) <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {threshold}")
        if loss not in LOSSES:
            raise ValueError(f"loss must be one of {LOSSES}, got {loss!r}")
        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()
        self.device = getattr(model, "device", torch.device("cpu"))
        self.alpha = None if alpha is None else float(alpha)
        self.threshold = float(threshold)
        self.loss = loss
        self.target_class = target_class
        self.ignore_index = ignore_index
        self.segmentation = model.mode in SEGMENTATION_MODES
        self.t = None

    def calibrate(self, cal_dataset=None, **kwargs) -> None:
        """Nothing is fitted; the call fixes the threshold."""
        self.t = torch.tensor(self.threshold, device=self.device, dtype=torch.float64)

    def _predict(self, **kwargs) -> dict[str, torch.Tensor]:
        """Forward propagation, adding ``y_predset`` (labels, or foreground masks)."""
        if self.t is None:
            raise RuntimeError("Model must be calibrated before inference. Call calibrate() first.")
        pred = self.model(**kwargs)
        if self.segmentation:
            probability, _ = _foreground(pred["y_prob"], None, self.target_class, self.ignore_index)
        else:
            probability = pred["y_prob"].double()
        pred["y_predset"] = probability >= self.t
        return pred
