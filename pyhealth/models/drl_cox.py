# Contributors: Ojan Salemi (osalemi3), Zixuan Chai (zchai36)
# Paper: Distributionally Robust Learning in Survival Analysis (CHIL 2025)
# Paper URL: https://arxiv.org/abs/2506.01348

"""Distributionally robust Cox survival regression in PyHealth."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..datasets import SampleDataset
from ._drl_cox_solver import (
    DRLCoxPath,
    DRLCoxSolution,
    TieMode,
    solve_drl_cox_path,
    validate_config,
    validate_survival_arrays,
)
from .base_model import BaseModel


def _as_numpy(value: Any) -> np.ndarray:
    """Detach tensors and convert numeric input to a CPU float64 array."""
    # PyTorch's default collator transposes Python lists into coordinate-wise
    # tensors; native PyHealth tensor batches arrive already stacked.
    if isinstance(value, (list, tuple)) and value and all(
        isinstance(item, torch.Tensor) for item in value
    ):
        value = torch.stack(list(value), dim=-1)
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def collect_survival_arrays(
    data: Any,
    feature_key: str = "features",
    duration_key: str = "duration",
    event_key: str = "event",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect a complete cohort from PyHealth samples, batches, or arrays.

    Args:
        data: SampleDataset, unshuffled DataLoader with drop_last=False, or
            a dictionary of arrays holding all three fields. The caller must
            pass the training split only when fitting a model.
        feature_key: Name of the fixed-width numeric covariate tensor.
        duration_key: Name of the positive follow-up duration.
        event_key: Name of the 0/1 event indicator.

    Returns:
        Numeric features, durations, and boolean event flags, in input order.
    """
    if isinstance(data, Mapping):
        batches = iter([data])
    elif isinstance(data, DataLoader):
        if data.drop_last:
            raise ValueError("DRL-Cox needs every training row; use drop_last=False")
        batches = iter(data)
    elif hasattr(data, "__getitem__") and hasattr(data, "__len__"):
        batches = (data[i] for i in range(len(data)))
    else:
        batches = iter(data)

    xs, times, events = [], [], []
    for batch in batches:
        if not isinstance(batch, Mapping):
            raise TypeError("survival input must contain dictionary samples or batches")
        try:
            x = _as_numpy(batch[feature_key])
            t = _as_numpy(batch[duration_key]).reshape(-1)
            e = _as_numpy(batch[event_key]).reshape(-1)
        except KeyError as exc:
            raise ValueError(f"Missing survival field: {exc}") from exc
        if x.ndim == 1:
            if len(t) == 1:
                x = x.reshape(1, -1)
            elif x.size == len(t):
                x = x.reshape(-1, 1)
        x, t, e = validate_survival_arrays(x, t, e, require_event=False)
        xs.append(x)
        times.append(t)
        events.append(e)
    if not xs:
        raise ValueError("survival cohort is empty")
    return np.concatenate(xs), np.concatenate(times), np.concatenate(events)


class DRLCox(BaseModel):
    """Wasserstein distributionally robust Cox regression (Jin et al., 2025).

    Fit the full training cohort with the convex exponential-cone formulation
    in the paper, rather than a minibatch optimizer. ``gamma`` controls the
    number of candidate duration/risk-set constraints retained for an event.
    Both censored and uncensored observations participate in the risk sets.

    The model follows the external-fit PyHealth pattern. Call ``fit`` directly;
    do not call ``Trainer.train``. A higher prediction is higher log relative
    hazard, not a probability or an estimated survival time. Compute survival
    metrics using both observed times and event indicators.

    Fitting requires the optional CVXPY and solver packages
    (`pip install cvxpy clarabel` for the default solver). Importing the model,
    loading fitted coefficients, and predicting risks do not require them.

    Args:
        dataset: Processed PyHealth SampleDataset. May be None when input_dim
            is given explicitly, e.g. for a small synthetic unit test.
        epsilon: Nonnegative ambiguity radius.
        gamma: Positive constraint window or None for all risk-set candidates.
        q: Dual norm (1, 2, or float('inf')); the paper uses 2.
        solver: Installed exponential-cone solver; defaults to CLARABEL.
        tie_mode: 'inclusive' includes all equal-time subjects in a risk set;
            'prefix' reproduces the reference implementation's sorted prefix.
        feature_key: Name of the numeric feature field.
        duration_key: Name of the observed follow-up label.
        event_key: Name of the censoring-aware event label.
        input_dim: Number of covariates. Inferred from a processed sample
            when omitted.
        solver_options: Additional CVXPY solver options.

    Examples:
        >>> model = DRLCox(dataset=samples, epsilon=0.01, gamma=3)  # doctest: +SKIP
        >>> model.fit(train_loader)  # doctest: +SKIP
        >>> result = model(features=test_features)  # doctest: +SKIP

    References:
        Jin, Y., Wise, L., and Paschalidis, I. C. (2025). Distributionally
        Robust Learning in Survival Analysis. CHIL, PMLR 287:369-380.
        https://arxiv.org/abs/2506.01348
    """

    fit_outside_trainer = True

    @property
    def mode(self) -> None:
        """Survival risk scores do not use a classification label mode."""
        return None

    def __init__(
        self,
        dataset: SampleDataset | None = None,
        epsilon: float = 0.01,
        gamma: int | None = 3,
        q: float = 2,
        solver: str = "CLARABEL",
        tie_mode: TieMode = "inclusive",
        feature_key: str = "features",
        duration_key: str = "duration",
        event_key: str = "event",
        input_dim: int | None = None,
        solver_options: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(dataset)
        validate_config(gamma, q, tie_mode)
        if not np.isfinite(epsilon) or epsilon < 0:
            raise ValueError("epsilon must be finite and nonnegative")
        if len({feature_key, duration_key, event_key}) != 3:
            raise ValueError("feature, duration, and event keys must be distinct")
        if input_dim is None:
            if dataset is None or len(dataset) == 0:
                raise ValueError("provide a nonempty dataset or input_dim")
            first = _as_numpy(dataset[0][feature_key])
            if first.ndim != 1:
                raise ValueError("each sample must have a fixed-width feature vector")
            input_dim = int(first.size)
        if not isinstance(input_dim, int) or input_dim < 1:
            raise ValueError("input_dim must be a positive integer")

        self.input_dim = input_dim
        self.feature_key = feature_key
        self.duration_key = duration_key
        self.event_key = event_key
        self.feature_keys = [feature_key]
        self.label_keys = [duration_key, event_key]
        self.epsilon = float(epsilon)
        self.gamma = gamma
        self.q = q
        self.solver = solver.upper()
        self.tie_mode = tie_mode
        self.solver_options = dict(solver_options or {})

        # The optimizer estimates fixed coefficients outside autograd.
        # Buffers follow .to(device) and survive a PyTorch state_dict round trip.
        self.register_buffer("coef_", torch.zeros(input_dim, dtype=torch.float64))
        self.register_buffer("alpha_", torch.tensor(0.0, dtype=torch.float64))
        self.register_buffer(
            "objective_", torch.tensor(float("nan"), dtype=torch.float64)
        )
        self.register_buffer(
            "selected_epsilon_", torch.tensor(float("nan"), dtype=torch.float64)
        )
        self.register_buffer("fitted_", torch.tensor(False, dtype=torch.bool))
        self.fit_path_: DRLCoxPath | None = None

    def fit(
        self, train_data: Any, *, epsilons: Sequence[float] | None = None
    ) -> DRLCox:
        """Fit the complete training set and, optionally, an epsilon path.

        Args:
            train_data: SampleDataset, DataLoader, or array mapping containing
                training features, duration, and event only. Preprocessing
                must already have been fitted on the training split.
            epsilons: Optional ambiguity-radius grid. The solver reuses one
                conic program. All successful fits and failed radii are
                retained in ``fit_path_`` for validation-set selection.

        Returns:
            The fitted model. The configured epsilon is activated if it
            succeeded, otherwise the first successful radius in descending
            order. Call select_epsilon after evaluating validation data.

        Raises:
            ImportError: If CVXPY or the requested solver is unavailable.
            RuntimeError: If the solver cannot fit any requested radius.
        """
        self.fitted_.fill_(False)
        self.fit_path_ = None
        x, t, e = collect_survival_arrays(
            train_data, self.feature_key, self.duration_key, self.event_key
        )
        if x.shape[1] != self.input_dim:
            raise ValueError("the training matrix does not match input_dim")
        radii = [self.epsilon] if epsilons is None else list(epsilons)
        self.fit_path_ = solve_drl_cox_path(
            x,
            t,
            e,
            radii,
            gamma=self.gamma,
            q=self.q,
            tie_mode=self.tie_mode,
            solver=self.solver,
            solver_options=self.solver_options,
        )
        if not self.fit_path_.solutions:
            raise RuntimeError(f"DRL-Cox fit failed: {self.fit_path_.errors}")
        selected = (
            self.epsilon
            if self.epsilon in self.fit_path_.solutions
            else next(iter(self.fit_path_.solutions))
        )
        self.select_epsilon(selected)
        return self

    def _activate_solution(self, solution: DRLCoxSolution) -> None:
        """Store the active fitted coefficients and diagnostics as buffers."""
        with torch.no_grad():
            self.coef_.copy_(torch.as_tensor(solution.beta, device=self.coef_.device))
            self.alpha_.fill_(solution.alpha)
            self.objective_.fill_(solution.objective)
            self.selected_epsilon_.fill_(solution.epsilon)
            self.fitted_.fill_(True)

    def select_epsilon(self, epsilon: float) -> DRLCox:
        """Activate a candidate already fitted on the training cohort.

        Args:
            epsilon: Exact radius from a successful fit_path_ entry.

        Returns:
            Self, with predictions now using that radius's coefficient vector.
        """
        if self.fit_path_ is None or float(epsilon) not in self.fit_path_.solutions:
            raise ValueError(f"No successful fitted solution for epsilon={epsilon}")
        self._activate_solution(self.fit_path_.solutions[float(epsilon)])
        return self

    def predict_risk(self, features: Any) -> torch.Tensor:
        """Return the fitted log-relative-hazard scores, shape (n_samples,)."""
        if not bool(self.fitted_.item()):
            raise RuntimeError("DRL-Cox must be fitted before prediction")
        x = torch.as_tensor(features, dtype=self.coef_.dtype, device=self.coef_.device)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if x.ndim != 2 or x.shape[1] != self.input_dim or x.shape[0] == 0:
            raise ValueError(f"features must have shape (n_samples, {self.input_dim})")
        if not bool(torch.isfinite(x).all()):
            raise ValueError("features must be finite")
        return x @ self.coef_

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Predict risk and optionally compute a batch diagnostic Cox loss.

        Args:
            **kwargs: Numeric features and, optionally, both survival labels.

        Returns:
            'risk_score' with shape (n,), 'logit' and 'y_prob' with shape
            (n, 1), and (when labels are supplied) 'y_true' with columns
            duration and event and a scalar 'loss'. The latter is the
            modified empirical loss of Eq. (3) on the supplied cohort, not
            the robust fit objective; risk sets are not valid across separate
            minibatches. 'y_prob' is a raw score for interface compatibility.
        """
        scores = self.predict_risk(kwargs[self.feature_key])
        output = {
            "risk_score": scores,
            "logit": scores[:, None],
            "y_prob": scores[:, None],
        }
        has_t = self.duration_key in kwargs
        has_e = self.event_key in kwargs
        if has_t != has_e:
            raise ValueError("provide duration and event together, or omit both")
        if not has_t:
            return output

        t = torch.as_tensor(
            kwargs[self.duration_key], device=scores.device, dtype=scores.dtype
        ).reshape(-1)
        e = torch.as_tensor(
            kwargs[self.event_key], device=scores.device, dtype=scores.dtype
        ).reshape(-1)
        if len(t) != len(scores) or len(e) != len(scores):
            raise ValueError("outcome arrays do not match the feature batch")
        if not bool((torch.isfinite(t) & (t > 0)).all()):
            raise ValueError("duration must be finite and positive")
        if not bool(((e == 0) | (e == 1)).all()):
            raise ValueError("event must contain only 0 and 1")

        order = torch.argsort(t, descending=True, stable=True)
        eta = scores[order]
        prefix = torch.logcumsumexp(eta, dim=0)
        if self.tie_mode == "inclusive":
            sorted_negative_time = -t[order]
            risk_end = torch.searchsorted(
                sorted_negative_time, sorted_negative_time, right=True
            ) - 1
            prefix = prefix[risk_end]
        loss = (e[order] * (torch.logaddexp(eta, prefix) - eta)).mean()
        output["y_true"] = torch.stack([t, e], dim=1)
        output["loss"] = loss
        return output

    def forward_from_embedding(
        self, embedding: torch.Tensor, **kwargs: Any
    ) -> dict[str, torch.Tensor]:
        """Dense numeric covariates already serve as this model's embedding."""
        return self.forward(**{**kwargs, self.feature_key: embedding})
