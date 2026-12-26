"""Online prediction sets with learned step sizes (DtACI) and conformal PID control.

* :class:`DynamicallyTunedACI` (DtACI): Gibbs and Candes, "Conformal inference for online prediction with arbitrary distribution shifts", JMLR 2024, https://arxiv.org/abs/2208.08401.
  Several ACI experts with step sizes ``gamma_i`` run in parallel; the level used at time ``t`` is the weighted average of the experts' levels (Algorithm 2, the deterministic
  version of Algorithm 1, which the paper calls DtACI), the weights are exponentially reweighted by the pinball loss ``l(beta, theta) = alpha (beta - theta) - min(0, beta - theta)``
  with ``beta_t = sup{beta : Y_t in C_t(beta)}``, and mixed with the uniform weights (``w <- (1 - sigma) w_bar + W_bar sigma / k``). The defaults are the paper's: the grid
  ``{0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128}``, ``sigma = 1 / (2 |I|)`` and ``eta = sqrt(3 / |I|) sqrt((log(k |I|) + 2) / ((1 - alpha)^2 alpha^2))`` with ``|I| = 500``.
* :class:`AgACI`: Zaffran, Feron, Goude, Josse and Dieuleveut, "Adaptive Conformal Predictions for Time Series", ICML 2022, https://arxiv.org/abs/2202.07282 (Algorithm 1), for regression
  intervals. ACI is run with several learning rates ``gamma_k``; the lower and the upper bounds of the ``K`` intervals are aggregated separately by Bernstein online aggregation
  (BOA, Wintenberger 2017, Figure 2, with the "gradient trick") on the pinball loss at ``alpha / 2`` and ``1 - alpha / 2``. Experts' bounds are clipped to a finite threshold ``M``
  because the aggregation needs bounded experts. Defined for regression only: the paper aggregates interval bounds, which classification sets do not have.
* :class:`ConformalPID`: Angelopoulos, Candes and Tibshirani, "Conformal PID control for time series prediction", NeurIPS 2023, https://arxiv.org/abs/2307.16895. The threshold ``q_t`` on
  the nonconformity score is a quantile tracker (Eq. 7, ``q_{t+1} = q_t + eta (err_t - alpha)``, started at the calibration quantile, ``eta = 0.1`` times the largest recent score)
  plus, optionally, an error integrator (Eq. 5): ``q_{t+1} = q^P_{t+1} + r_t(sum_{i <= t} (err_i - alpha))`` with the tangent integrator ``r_t(x) = K_I tan(x log t / (t C_sat))``
  and ``tan(x) = sign(x) infinity`` outside ``(-pi/2, pi/2)``. The scorecaster (D term) is not used, which the paper allows. Long-run coverage holds deterministically (Propositions 1-2).
"""

from __future__ import annotations

import math
from bisect import bisect_left, insort

import numpy as np

from .aci import AdaptiveConformalInference

__all__ = ["AGACI_GAMMAS", "DTACI_GAMMAS", "AgACI", "BernsteinOnlineAggregation", "ConformalPID", "DynamicallyTunedACI"]

AGACI_GAMMAS = (0.0, 0.0001, 0.0004, 0.0007, 0.001, 0.004, 0.007, 0.01, 0.04, 0.07)

DTACI_GAMMAS = (0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128)


class DynamicallyTunedACI(AdaptiveConformalInference):
    """DtACI (Gibbs and Candes 2024, Algorithm 2), see the module description.

    Args:
        model: A trained multiclass, binary or regression model.
        alpha: Target long-run miscoverage in (0, 1).
        gammas: The candidate step sizes. Default the paper's grid.
        interval: ``|I|``, the length of the local time window the guarantee is stated for; sets ``sigma`` and ``eta``. Default 500.
        sigma, eta: Override the paper's values.
        randomized: Use Algorithm 1 (draw one expert) instead of the weighted average of Algorithm 2.
        window: Keep only the most recent scores for the quantile, or all.
        seed: Seed of the draw when ``randomized``.

    Examples:
        >>> from pyhealth.calib.predictionset import DynamicallyTunedACI
        >>> DynamicallyTunedACI.__mro__[1].__name__
        'AdaptiveConformalInference'
    """

    def __init__(self, model, alpha: float, gammas=DTACI_GAMMAS, interval: int = 500, sigma: float | None = None, eta: float | None = None,
                 randomized: bool = False, window: int | None = None, seed: int = 0, debug: bool = False, **kwargs) -> None:
        super().__init__(model, alpha, gamma=float(max(gammas)), window=window, debug=debug, **kwargs)
        gammas = tuple(float(g) for g in gammas)
        if not gammas or min(gammas) <= 0:
            raise ValueError("gammas must be positive")
        if int(interval) < 1:
            raise ValueError("interval must be a positive integer")
        k = len(gammas)
        self.gammas = gammas
        self.sigma = float(sigma) if sigma is not None else 1.0 / (2.0 * interval)
        self.eta = float(eta) if eta is not None else math.sqrt(3.0 / interval) * math.sqrt((math.log(k * interval) + 2.0) / ((1.0 - self.alpha) ** 2 * self.alpha ** 2))
        if not 0.0 <= self.sigma <= 0.5:
            raise ValueError("sigma must be in [0, 1/2]")
        self.randomized = bool(randomized)
        self._rng = np.random.default_rng(seed)
        self.expert_alpha = None
        self.weights = None

    def reset(self):
        super().reset()
        k = len(self.gammas)
        self.expert_alpha = np.full(k, self.alpha)
        self.weights = np.ones(k)
        self._combine()

    def _combine(self):
        probabilities = self.weights / self.weights.sum()
        self.alpha_t = float(self._rng.choice(self.expert_alpha, p=probabilities)) if self.randomized else float(probabilities @ self.expert_alpha)

    def _threshold_at(self, level: float) -> float:
        if level <= 0:
            return np.inf
        if level >= 1:
            return -np.inf
        n = len(self._sorted)
        rank = int(np.ceil((1 - level) * (n + 1) - 1e-9)) - 1
        return np.inf if rank >= n else self._sorted[rank]

    def _beta(self, score: float) -> float:
        """``beta_t = sup{beta : score in C_t(beta)}`` for the split conformal sets of the current scores."""
        below = bisect_left(self._sorted, score)
        return 1.0 - below / (len(self._sorted) + 1.0)

    def _update(self, score, error):
        score = float(score)
        beta = self._beta(score)
        thresholds = np.array([self._threshold_at(a) for a in self.expert_alpha])
        errors = (score > thresholds).astype(float)                      # each expert's own miscoverage
        theta = self.expert_alpha
        loss = self.alpha * (beta - theta) - np.minimum(0.0, beta - theta)        # pinball loss of every expert
        bar = self.weights * np.exp(-self.eta * loss)
        total = bar.sum()
        self.weights = (1.0 - self.sigma) * bar + total * self.sigma / len(self.gammas)
        self.weights = self.weights / self.weights.sum()        # only the ratios matter (p_t = w / sum w); unscaled weights underflow on long streams
        self.expert_alpha = self.expert_alpha + np.asarray(self.gammas) * (self.alpha - errors)
        super_scores = self._scores
        # the scores seen so far gain the new one (as in ACI)
        if super_scores.maxlen is not None and len(super_scores) == super_scores.maxlen:
            del self._sorted[bisect_left(self._sorted, super_scores[0])]
        super_scores.append(score)
        insort(self._sorted, score)
        self._combine()


class ConformalPID(AdaptiveConformalInference):
    """Conformal PID control: quantile tracker plus optional tangent error integrator (Angelopoulos et al. 2023), see the module description.

    Args:
        model: A trained multiclass, binary or regression model.
        alpha: Target long-run miscoverage in (0, 1).
        eta_scale: The learning rate as a fraction of the largest score in the trailing window. Default 0.1 (the paper's).
        window: Trailing window of scores for that maximum. Default 500.
        integrator: ``None`` (quantile tracking only) or ``"tan"`` (Eq. 5 with the tangent integrator).
        horizon: ``T`` used for ``C_sat`` (Appendix B, a heuristic). Default 1000.
        delta: Coverage slack of ``C_sat``. Default 0.1.
        score_bound: ``K_I``, the hypothesised bound on the score magnitude. Default 1 (scores of the form ``1 - p``).

    The threshold has no floor. After a long run of covered rows it can turn negative, and a regression interval is then inverted (empty).

    Examples:
        >>> from pyhealth.calib.predictionset import ConformalPID
        >>> ConformalPID.__mro__[1].__name__
        'AdaptiveConformalInference'
    """

    def __init__(self, model, alpha: float, eta_scale: float = 0.1, window: int = 500, integrator: str | None = "tan", horizon: int = 1000,
                 delta: float = 0.1, score_bound: float = 1.0, debug: bool = False, **kwargs) -> None:
        super().__init__(model, alpha, gamma=0.005, window=None, debug=debug, **kwargs)
        if integrator not in (None, "tan"):
            raise ValueError("integrator must be None or 'tan'")
        if not float(eta_scale) > 0 or int(window) < 1 or int(horizon) < 2 or not float(delta) > 0 or not float(score_bound) > 0:
            raise ValueError("eta_scale, window, horizon, delta and score_bound must be positive (horizon at least 2)")
        self.eta_scale, self.trailing, self.integrator = float(eta_scale), int(window), integrator
        self.horizon, self.delta, self.score_bound = int(horizon), float(delta), float(score_bound)
        log_t = math.log(self.horizon)
        self.c_sat = (2.0 / math.pi) * (math.ceil(log_t * self.delta) - 1.0 / log_t)
        if self.c_sat <= 0:
            raise ValueError("delta and horizon give a non-positive C_sat; increase delta or horizon")
        self.q = None

    def reset(self):
        super().reset()
        n = len(self._sorted)
        rank = int(np.ceil((1 - self.alpha) * (n + 1) - 1e-9)) - 1
        self._q_track = float(self._sorted[min(rank, n - 1)])      # the quantile tracker starts at the calibration quantile
        self._recent = list(self._calibration_scores[-self.trailing:])
        self._error_sum = 0.0
        self._t = 0
        self.q = self._q_track

    def _integrator(self) -> float:
        if self.integrator is None or self._t < 1:
            return 0.0
        x = self._error_sum * math.log(max(self._t, 2)) / (self._t * self.c_sat)
        return self.score_bound * math.tan(x) if abs(x) < math.pi / 2 else math.copysign(np.inf, x)

    def _threshold(self):
        return self.q

    def _update(self, score, error):
        score = float(score)
        self._t += 1
        self._error_sum += float(error) - self.alpha
        self._recent.append(score)
        self._recent = self._recent[-self.trailing:]
        eta = self.eta_scale * max(self._recent)
        self._q_track = self._q_track + eta * (float(error) - self.alpha)            # Eq. 7
        self.q = self._q_track + self._integrator()                                  # Eq. 5 with the tracker as the base prediction
        self.alpha_t = self.alpha


class BernsteinOnlineAggregation:
    """Bernstein online aggregation (Wintenberger 2017, Figure 2) of ``K`` experts, with uniform prior weights, for any array shape of independent problems.

    Per round, give it the experts' linearised losses ``ell`` (``[K, ...]``): with the gradient trick ``ell_k = loss'(y, aggregate) * (expert_k - aggregate)``. The state is the
    cumulative loss ``L``, the range estimate ``E = 2^(k + 1)`` (``k >= -c`` the smallest integer with ``max_s |ell_s| <= 2^k``) and the adaptive learning rate
    ``eta = min(1 / E, sqrt(log K / sum_s ell_s^2))``; the weights are ``pi_k proportional to eta_k exp(-eta_k L_k)``, uniform before the first update.

    Examples:
        >>> boa = BernsteinOnlineAggregation(2)
        >>> boa.weights()
        array([0.5, 0.5])
        >>> boa.update(np.array([0.5, -0.5]))      # the second expert had the smaller loss
        >>> bool(boa.weights()[1] > boa.weights()[0])
        True
    """

    def __init__(self, experts: int, shape: tuple = (), c: int = 30) -> None:
        if int(experts) < 1:
            raise ValueError("experts must be at least 1")
        self.k = int(experts)
        self.c = int(c)
        full = (self.k,) + tuple(shape)
        self.cumulative = np.zeros(full)
        self.sum_squares = np.zeros(full)
        self.max_abs = np.zeros(full)
        self.eta = np.zeros(full)

    def weights(self) -> np.ndarray:
        """The aggregation weights ``pi_t`` (uniform at the start), shape ``[K, ...]``."""
        with np.errstate(divide="ignore"):                     # log space: exp(-eta L) underflows for a large cumulative loss
            log_raw = np.where(self.eta > 0, np.log(np.where(self.eta > 0, self.eta, 1.0)) - self.eta * self.cumulative, -np.inf)
        top = log_raw.max(axis=0, keepdims=True)
        raw = np.where(np.isfinite(top), np.exp(log_raw - np.where(np.isfinite(top), top, 0.0)), 1.0)
        return raw / raw.sum(axis=0, keepdims=True)

    def update(self, ell: np.ndarray) -> None:
        """One round with the experts' linearised losses."""
        ell = np.asarray(ell, dtype=np.float64)
        self.max_abs = np.maximum(self.max_abs, np.abs(ell))
        with np.errstate(divide="ignore"):
            exponent = np.maximum(np.ceil(np.log2(np.where(self.max_abs > 0, self.max_abs, 1.0))), -self.c)
        exponent = np.where(self.max_abs > 0, exponent, -self.c)
        ranges = 2.0 ** (exponent + 1.0)                                                      # E_{j,t}
        self.cumulative = self.cumulative + 0.5 * (ell * (1.0 + self.eta * ell) + ranges * (self.eta * ell > 0.5))
        self.sum_squares = self.sum_squares + ell ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            adaptive = np.sqrt(np.log(self.k) / self.sum_squares)
        self.eta = np.minimum(1.0 / ranges, np.where(self.sum_squares > 0, adaptive, np.inf))


class AgACI(AdaptiveConformalInference):
    """AgACI (Zaffran et al. 2022, Algorithm 1) prediction intervals for regression, see the module description.

    Args:
        model: A trained regression model.
        alpha: Target long-run miscoverage in (0, 1).
        gammas: The grid of ACI step sizes (the experts). Default the values shown in the paper's Figure 3.
        threshold: ``M``, the finite clip of an expert's half-width; ``None`` uses twice the largest absolute calibration residual (the paper imputes infinite lengths with twice the largest residual). Coverage after a large shift needs ``M`` above the new quantile, so pass a larger one if the errors may grow a lot.
        window: Keep only the most recent scores for the quantile, or all.

    Examples:
        >>> from pyhealth.calib.predictionset import AgACI
        >>> AgACI.__mro__[1].__name__
        'AdaptiveConformalInference'
    """

    def __init__(self, model, alpha: float, gammas=AGACI_GAMMAS, threshold: float | None = None, window: int | None = None, debug: bool = False, **kwargs) -> None:
        super().__init__(model, alpha, gamma=float(max(gammas)) if max(gammas) > 0 else 0.005, window=window, debug=debug, **kwargs)
        if self.task_mode != "regression":
            raise NotImplementedError("AgACI aggregates interval bounds and supports regression models only")
        gammas = tuple(float(g) for g in gammas)
        if not gammas or min(gammas) < 0:
            raise ValueError("gammas must be non-negative")
        if threshold is not None and not float(threshold) > 0:
            raise ValueError("threshold must be positive")
        self.gammas = gammas
        self.threshold = None if threshold is None else float(threshold)
        self.expert_alpha = None
        self._boa_lower = None
        self._boa_upper = None
        self._clip = None

    def reset(self):
        super().reset()
        k = len(self.gammas)
        self.expert_alpha = np.full(k, self.alpha)
        self._boa_lower = BernsteinOnlineAggregation(k)
        self._boa_upper = BernsteinOnlineAggregation(k)
        self._clip = self.threshold if self.threshold is not None else 2.0 * float(np.max(np.abs(self._calibration_scores)))

    def _radius(self, level: float) -> float:
        """The conformal quantile of the scores at the expert's level; infinite when the level is not positive, zero when it reaches one."""
        if level <= 0:
            return np.inf
        if level >= 1:
            return 0.0
        n = len(self._sorted)
        rank = int(np.ceil((1 - level) * (n + 1) - 1e-9)) - 1
        return np.inf if rank >= n else self._sorted[rank]

    def _bounds(self, point: float):
        """Every expert's interval around ``point``: raw radii and the clipped lower and upper bounds."""
        radii = np.array([self._radius(a) for a in self.expert_alpha])
        clipped = np.minimum(radii, self._clip)
        return radii, point - clipped, point + clipped

    def _aggregate(self, lower, upper):
        return float(self._boa_lower.weights() @ lower), float(self._boa_upper.weights() @ upper)

    def _feedback(self, point, truth, radii, lower, upper, agg_lower, agg_upper):
        score = abs(truth - point)
        errors = (score > radii).astype(float)                                          # each expert's own miscoverage
        self.expert_alpha = self.expert_alpha + np.asarray(self.gammas) * (self.alpha - errors)
        beta_low, beta_up = self.alpha / 2.0, 1.0 - self.alpha / 2.0
        self._boa_lower.update((float(truth < agg_lower) - beta_low) * (lower - agg_lower))      # gradient trick on the pinball loss
        self._boa_upper.update((float(truth < agg_upper) - beta_up) * (upper - agg_upper))
        if self._scores.maxlen is not None and len(self._scores) == self._scores.maxlen:
            del self._sorted[bisect_left(self._sorted, self._scores[0])]
        self._scores.append(score)
        insort(self._sorted, score)

    def _predict(self, **kwargs) -> dict:
        """Predict row by row, updating after each row when labels are passed; ``y_interval`` is ``[lower, upper]`` per row and ``alpha_t`` the mean expert level.

        A label is also passed to the model, so ``loss`` and ``y_true`` come back and ``Trainer.inference`` works.
        """
        import torch

        if self.alpha_t is None:
            raise RuntimeError("AgACI must be calibrated before forward")
        labels = kwargs.get(self.label_key)
        pred = self.model(**kwargs)  # the label stays in, so loss and y_true come back
        device = pred["y_prob"].device
        point = pred["y_prob"].detach().cpu().numpy().astype(np.float64).reshape(-1)
        if labels is not None:
            labels = torch.as_tensor(labels).detach().cpu().numpy().reshape(-1)
            if len(labels) != len(point):
                raise ValueError("one label per row is needed for feedback")
        intervals, levels = [], []
        for i in range(len(point)):
            radii, lower, upper = self._bounds(point[i])
            agg_lower, agg_upper = self._aggregate(lower, upper)
            intervals.append([agg_lower, agg_upper])
            levels.append(float(np.mean(self.expert_alpha)))
            if labels is not None:
                self._feedback(point[i], float(labels[i]), radii, lower, upper, agg_lower, agg_upper)
        pred["y_interval"] = torch.as_tensor(np.asarray(intervals), device=device)
        pred["alpha_t"] = torch.as_tensor(np.asarray(levels), device=device)
        return pred
