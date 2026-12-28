"""Monte Carlo dropout intervals for regression: a baseline without a coverage guarantee.

Gal and Ghahramani, "Dropout as a Bayesian Approximation", ICML 2016,
https://arxiv.org/abs/1506.02142. The predictive mean is the average of ``passes``
forward passes with dropout left on (Eq. 6); the predictive variance is their
sample variance plus the inverse model precision ``1/tau``. ``tau`` is chosen to
maximise the predictive log-likelihood (Eq. 8) on the calibration split, as the
paper chooses it on held-out data. The interval is the Gaussian one at level
``1 - alpha``; its coverage is not guaranteed.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.special import logsumexp
from scipy.stats import norm

from pyhealth.calib.predictionset.mc_dropout import dropout_modules, dropout_on, seeded
from pyhealth.datasets import get_dataloader

__all__ = ["MCDropoutInterval", "fit_noise_variance"]


def fit_noise_variance(samples: np.ndarray, truth: np.ndarray) -> float:
    """The ``1/tau`` maximising the predictive log-likelihood (Eq. 8) of held-out data.

    Args:
        samples: Predictions of every pass, shape ``(passes, n)``.
        truth: Targets, shape ``(n,)``.

    Returns:
        The noise variance, searched on a logarithmic grid up to twice the mean squared
        error of the single passes (the maximiser cannot exceed that error).

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> variance = fit_noise_variance(np.zeros((5, 4000)), rng.normal(0, 2.0, 4000))
        >>> bool(3.0 < variance < 5.0)
        True
    """
    squared = (np.asarray(truth)[None, :] - np.asarray(samples)) ** 2
    # not the error of the mean prediction: passes spread around the truth make that
    # near 0 while the best noise variance is as large as their spread
    scale = max(float(squared.mean()), 1e-12)
    grid = np.geomspace(1e-6, 2.0, 240) * scale
    likelihood = [
        np.mean(logsumexp(-0.5 * squared / v, axis=0)) - np.log(len(squared)) - 0.5 * np.log(2 * np.pi * v)
        for v in grid
    ]
    return float(grid[int(np.argmax(likelihood))])


class MCDropoutInterval(torch.nn.Module):
    """Gaussian regression intervals from Monte Carlo dropout (no coverage guarantee).

    Args:
        model: A trained regression model with active dropout.
        alpha: The interval is the central ``1 - alpha`` Gaussian one.
        passes: Stochastic forward passes.
        random_state: Seed of the passes.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.models import RNN
        >>> samples = [{"patient_id": str(i), "codes": ["a", "b"], "label": float(i % 3)} for i in range(9)]
        >>> data = create_sample_dataset(samples, {"codes": "sequence"}, {"label": "regression"}, in_memory=True)
        >>> predictor = MCDropoutInterval(RNN(data), alpha=0.1, passes=5, random_state=0)
        >>> predictor.calibrate(data)
        >>> batch = next(iter(get_dataloader(data, batch_size=3)))
        >>> predictor.eval()(**batch)["y_interval"].shape
        torch.Size([3, 2])
    """

    mode = "regression"

    def __init__(self, model, alpha: float = 0.1, passes: int = 50, random_state: int | None = None) -> None:
        super().__init__()
        if model.mode != "regression":
            raise NotImplementedError("MCDropoutInterval supports regression models")
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating)) or not 0.0 < float(alpha) < 1.0:
            raise ValueError(f"alpha must be a float in (0, 1), got {alpha!r}")
        if passes < 2:
            raise ValueError("passes must be at least 2")
        self.model = model
        self.model.eval()
        self.dropouts = dropout_modules(model)
        if not self.dropouts:
            raise ValueError("this model has no active dropout, so Monte Carlo dropout does not apply")
        self.alpha, self.passes, self.random_state = float(alpha), int(passes), random_state
        self.device = getattr(model, "device", "cpu")
        self.noise_variance = None
        self._batch = 0

    def train(self, mode: bool = True):
        """Entering evaluation mode restarts the seeds, so passes over the same batches repeat."""
        super().train(mode)
        if not mode:
            self._batch = 0
        return self

    def sample_predictions(self, **kwargs) -> torch.Tensor:
        """Predictions of every pass, shape ``(passes, n)``."""
        seed = None if self.random_state is None else self.random_state * 100003 + self._batch
        self._batch += 1
        with torch.no_grad(), seeded(seed, self.device), dropout_on(self.dropouts):
            return torch.stack([self.model(**kwargs)["y_prob"].reshape(-1) for _ in range(self.passes)])

    def calibrate(self, cal_dataset):
        """Choose the noise variance ``1/tau`` on the calibration split."""
        label_key = self.model.label_keys[0]
        self.eval()
        samples, truth = [], []
        for batch in get_dataloader(cal_dataset, batch_size=64, shuffle=False):
            samples.append(self.sample_predictions(**batch).cpu().numpy())
            truth.append(batch[label_key].reshape(-1).cpu().numpy())
        self.noise_variance = fit_noise_variance(np.concatenate(samples, axis=1), np.concatenate(truth))

    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
        """``y_prob`` (the predictive mean), ``y_std`` (the predictive standard deviation) and ``y_interval`` (lower, upper).

        With the label in ``kwargs``, also ``y_true`` and ``loss``, the mean squared error.
        """
        if self.noise_variance is None:
            raise RuntimeError("call calibrate(cal_dataset) first")
        samples = self.sample_predictions(**kwargs)
        mean = samples.mean(0)
        std = torch.sqrt(samples.var(0, unbiased=False) + self.noise_variance)
        spread = std * float(norm.ppf(1 - self.alpha / 2))
        out = {"y_prob": mean.reshape(-1, 1), "y_std": std, "y_interval": torch.stack([mean - spread, mean + spread], dim=1)}
        label_key = self.model.label_keys[0]
        if label_key in kwargs:
            out["y_true"] = kwargs[label_key].to(mean.device)
            # squared error of the predictive mean; Trainer.inference needs a loss
            out["loss"] = torch.mean((mean - out["y_true"].reshape(-1).to(mean.dtype)) ** 2)
        return out
