"""Conformal mask dilation: a calibrated margin around a predicted segmentation mask.

Mossina and Friedrich, "Conformal Prediction for Image Segmentation Using
Morphological Prediction Sets", MICCAI 2025, https://arxiv.org/abs/2503.05618.

The model's predicted mask is dilated ``margin`` times. The score of a calibration
image is the smallest number of dilations after which the mask holds at least the
share ``coverage`` of the true foreground, and ``margin`` is the split conformal
quantile of the scores. For a new exchangeable image, with probability at least
``1 - alpha`` the dilated mask then holds that share of its foreground. Only the
predicted mask is used, not the probabilities.

Choices made here where the paper leaves them open or covers only binary 2D images:

* The quantile is the ``ceil((n + 1)(1 - alpha))``-th smallest score, as in the
  split conformal theorem the paper relies on.
* An image without true foreground has nothing to miss and scores 0, as in
  :class:`~pyhealth.calib.predictionset.ConformalRiskControl`. If the model
  predicts nothing where there is foreground, no number of dilations helps and the
  score is infinite; an infinite ``margin`` keeps the whole image.
* 3D volumes use the same neighbourhood rule as 2D images. Dilation counts voxels,
  so the margin is not isotropic in millimetres for anisotropic scans.
"""

from __future__ import annotations

import warnings

import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import IterableDataset

from pyhealth.calib.base_classes import SetPredictor
from pyhealth.calib.predictionset.crc import SEGMENTATION_MODES, _foreground
from pyhealth.datasets import get_dataloader
from pyhealth.models import BaseModel

__all__ = ["ConformalMaskDilation"]

# The paper's two structuring elements, and the distance that counts their dilations.
STRUCTURES = {"cross": "taxicab", "square": "chessboard"}
_TOLERANCE = 1e-9


def _predicted_mask(y_prob, target_class):
    """The model's own hard mask, a bool tensor of shape (batch, *spatial).

    One channel: foreground probability at least 0.5. Several: the most probable
    class is ``target_class``, or by default anything but class 0.
    """
    if y_prob.shape[1] == 1:
        if target_class not in (None, 1):
            raise ValueError("a one-channel model only has foreground class 1")
        return y_prob[:, 0] >= 0.5
    if target_class is not None and not 0 <= target_class < y_prob.shape[1]:
        raise ValueError(f"target_class {target_class} is not one of the model's classes")
    label = y_prob.argmax(dim=1)
    return label != 0 if target_class is None else label == target_class


def _distances(predicted, structure):
    """After how many dilations each pixel belongs to the mask; inf if never."""
    if not predicted.any():
        return np.full(predicted.shape, np.inf)
    distance = ndimage.distance_transform_cdt(~predicted, metric=STRUCTURES[structure])
    return distance.astype(np.float64)


def _margin_needed(predicted, truth, coverage, structure):
    """The fewest dilations of ``predicted`` that hold ``coverage`` of ``truth``."""
    total = int(truth.sum())
    if not total:
        return 0.0
    need = int(np.ceil(coverage * total * (1.0 - 1e-12)))
    distance = _distances(predicted, structure)[truth]
    return float(np.partition(distance, need - 1)[need - 1])


def _conformal_quantile(scores, alpha):
    """The ceil((n + 1)(1 - alpha))-th smallest score, or inf beyond the n-th."""
    rank = int(np.ceil((len(scores) + 1) * (1.0 - alpha) - _TOLERANCE))
    if rank > len(scores):
        return float("inf")
    return float(np.sort(scores)[rank - 1])


class ConformalMaskDilation(SetPredictor):
    """A conformally calibrated dilation margin for segmentation masks.

    Args:
        model: A trained segmentation model (``segmentation_binary`` or
            ``segmentation_multiclass``).
        alpha: The share of images allowed to fall short of ``coverage``, in (0, 1).
        coverage: The share of an image's true foreground its mask must hold, in
            (0, 1]. The paper uses 0.9, 0.99 and 0.999.
        structure: ``"cross"`` (default), the pixels sharing a face, or
            ``"square"``, every touching pixel: the 3x3 cross and square in 2D.
        target_class: The class to protect. Default: every class but 0.
        ignore_index: Mask value that is never foreground.

    Attributes:
        margin: The calibrated number of dilations, ``inf`` for the whole image.

    Examples:
        >>> import torch
        >>> from pyhealth.calib.predictionset import ConformalMaskDilation
        >>> from pyhealth.datasets import create_sample_dataset
        >>> class Probabilities(torch.nn.Module):  # stands in for a trained UNet
        ...     mode, device = "segmentation_binary", torch.device("cpu")
        ...     def forward(self, image, mask=None, **kwargs):
        ...         return {"y_prob": image, "y_true": mask}
        >>> samples = [
        ...     {"patient_id": f"p{i}", "image": [[[0.9, 0.1, 0.1]]], "mask": [[1.0, 1.0, 0.0]]}
        ...     for i in range(20)
        ... ]
        >>> data = create_sample_dataset(samples, {"image": "tensor"}, {"mask": "tensor"})
        >>> predictor = ConformalMaskDilation(Probabilities(), alpha=0.1)
        >>> predictor.calibrate(cal_dataset=data)
        >>> predictor.margin
        1.0
        >>> predictor(image=torch.tensor([[[[0.9, 0.1, 0.1]]]]))["y_predset"].tolist()
        [[[True, True, False]]]
    """

    def __init__(
        self,
        model: BaseModel,
        alpha: float,
        coverage: float = 0.9,
        structure: str = "cross",
        target_class: int | None = None,
        ignore_index: int | None = 255,
        **kwargs,
    ) -> None:
        super().__init__(model, **kwargs)
        if model.mode not in SEGMENTATION_MODES:
            raise NotImplementedError("ConformalMaskDilation supports segmentation models")
        for name, value in (("alpha", alpha), ("coverage", coverage)):
            if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
                raise TypeError(f"{name} must be a float")
        if not 0.0 < float(alpha) < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if not 0.0 < float(coverage) <= 1.0:
            raise ValueError(f"coverage must be in (0, 1], got {coverage}")
        if structure not in STRUCTURES:
            raise ValueError(f"structure must be one of {tuple(STRUCTURES)}, got {structure!r}")

        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()
        self.device = self.model.device
        self.alpha = float(alpha)
        self.coverage = float(coverage)
        self.structure = structure
        self.target_class = target_class
        self.ignore_index = ignore_index
        self.margin = None

    def calibrate(self, cal_dataset: IterableDataset):
        """Choose the margin on a calibration set.

        Args:
            cal_dataset: Calibration set, one sample per image or volume.
        """
        scores = []
        # one image per batch: images of different sizes are never padded
        with torch.no_grad():
            for batch in get_dataloader(cal_dataset, 1, shuffle=False):
                out = self.model(**batch)
                _, truth = _foreground(
                    out["y_prob"], out["y_true"], self.target_class, self.ignore_index
                )
                predicted = _predicted_mask(out["y_prob"], self.target_class)
                for mask, foreground in zip(predicted.cpu().numpy(), truth.cpu().numpy()):
                    scores.append(_margin_needed(mask, foreground, self.coverage, self.structure))
        if not scores:
            raise ValueError("calibration dataset is empty")
        self.margin = _conformal_quantile(scores, self.alpha)
        if self.margin == float("inf"):
            warnings.warn(
                f"ConformalMaskDilation: {len(scores)} calibration images give no "
                f"finite margin for coverage {self.coverage} at alpha {self.alpha}; "
                "the masks keep the whole image",
                UserWarning,
                stacklevel=2,
            )

    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
        """Forward propagation, adding ``y_predset``.

        The dilated masks, a bool tensor of shape (batch, *spatial).
        """
        if self.margin is None:
            raise RuntimeError("ConformalMaskDilation must be calibrated before forward")
        pred = self.model(**kwargs)
        predicted = _predicted_mask(pred["y_prob"], self.target_class)
        if self.margin == float("inf"):
            pred["y_predset"] = torch.ones_like(predicted)
            return pred
        dilated = np.stack(
            [_distances(mask, self.structure) <= self.margin for mask in predicted.cpu().numpy()]
        )
        pred["y_predset"] = torch.from_numpy(dilated).to(predicted.device)
        return pred
