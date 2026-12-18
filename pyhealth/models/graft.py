# Portions adapted from GRAFT, Copyright (c) 2026 anonymous-785-u.
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""GRAFT: Gated Residual Accelerated Failure Time for right-censored data.

Contributors (UIUC CS598 Deep Learning for Healthcare):
Shiyuan Wang (NetID: shiyuan8; GitHub: Saran-Wang).
Kyle Cruz (NetID: kcruz27; GitHub: kcruz27).
Dangelo Feliciano (NetID: dfeli3; GitHub: dangelofeli).

Paper: GRAFT: Decoupling Ranking and Calibration for Survival Analysis.
Ashhad, Hoehndorf and Henao, MLHC 2026:
https://proceedings.mlr.press/v340/ashhad26a.html
Architecture, local KM imputation and rank loss follow the released code:
https://github.com/anonymous-785-u/GRAFT (Experiment_1.py).
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from pyhealth.datasets import SampleDataset
from pyhealth.processors import LabelProcessor

from .base_model import BaseModel

__all__ = ["GRAFT"]

ConditionalDistribution = tuple[np.ndarray, np.ndarray, bool]


def _lifelines() -> tuple[type[Any], type[Any]]:
    """Load optional survival fitters only when requested.

    Returns:
        CoxPHFitter and KaplanMeierFitter classes.

    Raises:
        ImportError: If lifelines is not installed.
    """
    try:
        from lifelines import CoxPHFitter, KaplanMeierFitter
    except ImportError as exc:
        raise ImportError(
            "GRAFT fitting requires lifelines; install lifelines separately"
        ) from exc
    return CoxPHFitter, KaplanMeierFitter


class _StochasticGate(nn.Module):
    """Gaussian gates shared across all records in a batch."""

    def __init__(self, width: int, sigma: float) -> None:
        """Initialize one trainable gate location per input feature.

        Args:
            width: Number of features.
            sigma: Gaussian noise standard deviation.
        """
        super().__init__()
        self.sigma = sigma
        self.mu = nn.Parameter(torch.full((width,), 0.5))

    def forward(self) -> Tensor:
        """Sample shared gates in train mode, or use deterministic locations.

        Returns:
            Gate values shaped [width], clamped to [0, 1].
        """
        value = self.mu
        if self.training:
            value = value + torch.randn_like(value) * self.sigma
        return value.clamp(0, 1)

    def activation_probability(self) -> Tensor:
        """Compute the probability that each noisy gate is positive.

        Returns:
            Differentiable activation probabilities shaped [width].
        """
        return 0.5 * (1 + torch.erf(self.mu / (self.sigma * math.sqrt(2))))


class GRAFT(BaseModel):
    """Gated linear survival ranking with a nonlinear feature correction.

    Larger raw scores mean longer survival, not absolute predicted time.
    Prepare only the training cohort before computing losses, then use the
    standard Trainer. Fit Cox calibration after selecting neural weights.
    Optional torchsort/lifelines imports are deferred until first use.

    For release compatibility, conditional imputation linearly interpolates
    S(c) between KM knots rather than using the standard right-continuous
    step value. This changes conditional masses for between-knot censoring.
    See the released Experiment_1.py, sample_from_conditional_km, lines 178-204:
    https://github.com/anonymous-785-u/GRAFT/blob/49d9d747/Experiment_1.py#L184

    Args:
        dataset: SampleDataset with dense features and duration/event outputs.
        feature_key: Numerical feature field [B,D].
        duration_key: Positive time field [B] or [B,1].
        event_key: Observed (1) or right-censored (0) indicator.
        id_key: Stable unique source-record identifier field.
        hidden_dim: Residual hidden width.
        dropout: Residual dropout probability.
        sigma: Positive Gaussian gate noise standard deviation.
        reg_weight: Nonnegative gate sparsity penalty weight.
        rank_regularization: Positive torchsort regularization strength.
        n_imputations: Number of conditional time draws per loss evaluation.
        k_min: Desired minimum neighborhood size.
        min_events: Desired minimum observed events per neighborhood.
        max_neighbors: Maximum candidate count, including self before exclusion.
        use_residual: Whether to include the nonlinear feature correction.
        seed: Nonnegative imputation seed; seed torch separately before init.

    Note:
        Trainer.train/evaluate support the scalar loss. Trainer.inference's
        classification y_prob convention is not used. Collect score and label
        outputs explicitly for survival metrics. Model state contains training
        reference data and should not be published with a code contribution.

    Examples:
        >>> import torch
        >>> from pyhealth.datasets import create_sample_dataset
        >>> samples = [
        ...     {"patient_id": "a", "features": [0., 1.],
        ...      "duration": [2.], "event": [1.]},
        ...     {"patient_id": "b", "features": [1., 0.],
        ...      "duration": [3.], "event": [0.]},
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples, {"features": "tensor"},
        ...     {"duration": "tensor", "event": "tensor"})
        >>> model = GRAFT(dataset)
        >>> model.predict_score(torch.zeros(1, 2)).shape
        torch.Size([1, 1])

    References:
        Ashhad, Hoehndorf and Henao. GRAFT: Decoupling Ranking and Calibration
        for Survival Analysis. MLHC 2026, PMLR 340:111-140.
    """

    _fitted_buffers = (
        "reference_features",
        "reference_duration",
        "reference_event",
        "baseline_times",
        "baseline_hazard",
    )

    def __init__(
        self,
        dataset: SampleDataset,
        feature_key: str = "features",
        duration_key: str = "duration",
        event_key: str = "event",
        id_key: str = "patient_id",
        hidden_dim: int = 32,
        dropout: float = 0.2,
        sigma: float = 0.5,
        reg_weight: float = 0.01,
        rank_regularization: float = 0.1,
        n_imputations: int = 5,
        k_min: int = 30,
        min_events: int = 10,
        max_neighbors: int = 200,
        use_residual: bool = True,
        seed: int = 42,
    ) -> None:
        """Validate configuration and initialize the architecture.

        Constructor arguments are documented on the class. Call
        ``prepare_training_data`` explicitly before evaluating a labeled loss.

        Raises:
            ValueError: For an invalid schema, dimension or numerical setting.
            TypeError: If use_residual is not boolean.
        """
        super().__init__(dataset)
        if len({feature_key, duration_key, event_key, id_key}) != 4:
            raise ValueError("Feature, outcome and ID keys must be distinct")
        if feature_key not in dataset.input_schema:
            raise ValueError(f"Unknown feature_key {feature_key!r}")
        if not {duration_key, event_key} <= set(dataset.output_schema):
            raise ValueError("Dataset requires duration and event output fields")
        for name, value in (
            ("hidden_dim", hidden_dim),
            ("n_imputations", n_imputations),
            ("k_min", k_min),
            ("min_events", min_events),
            ("max_neighbors", max_neighbors),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        for name, value in (
            ("sigma", sigma),
            ("rank_regularization", rank_regularization),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if not math.isfinite(reg_weight) or reg_weight < 0:
            raise ValueError("reg_weight must be nonnegative and finite")
        if not isinstance(use_residual, bool):
            raise TypeError("use_residual must be bool")
        width = dataset.input_processors[feature_key].size()
        if not isinstance(width, int) or width < 1:
            raise ValueError("Cannot infer feature width")
        self.input_dim = width
        self.feature_key, self.duration_key = feature_key, duration_key
        self.event_key, self.id_key = event_key, id_key
        self.reg_weight, self.rank_regularization = reg_weight, rank_regularization
        self.n_imputations = n_imputations
        self.k_min, self.min_events = k_min, min_events
        self.max_neighbors, self.seed = max_neighbors, seed
        self.use_residual = use_residual
        self.stochastic_gates = _StochasticGate(width, sigma)
        self.f_mlp = (
            nn.Sequential(
                nn.Linear(width, hidden_dim),
                nn.Tanh(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, width),
            )
            if use_residual
            else nn.Identity()
        )
        self.beta = nn.Parameter(torch.randn(width) * 0.1)
        self.mu = nn.Parameter(torch.zeros(1))
        self.register_buffer("reference_features", torch.empty(0, width))
        for name in (
            "reference_duration",
            "reference_event",
            "baseline_times",
            "baseline_hazard",
        ):
            self.register_buffer(name, torch.empty(0, dtype=torch.float64))
        self.register_buffer("cox_coefficient", torch.zeros((), dtype=torch.float64))
        self.register_buffer("cox_center", torch.zeros((), dtype=torch.float64))
        self.register_buffer("calibrated", torch.tensor(False))
        self._ids: list[str] = []
        self._id_index: dict[str, int] = {}
        self._conditional_cache: dict[
            tuple[str, bytes, float], ConditionalDistribution
        ] = {}
        self._rng = np.random.default_rng(seed)
        self.fallback_count = 0

    @property
    def label_processors(self) -> dict[str, LabelProcessor]:
        """Disable classification scoring for censored labels.

        Returns:
            Empty label mapping, which makes the inherited mode None.
        """
        return {}

    def _features(self, value: Any) -> Tensor:
        """Validate and cast a dense feature matrix.

        Args:
            value: Tensor-like input features.

        Returns:
            Finite tensor [B,D] on the model device, in the model dtype.

        Raises:
            ValueError: For empty, incorrectly shaped or nonfinite features.
        """
        x = torch.as_tensor(value, dtype=self.beta.dtype, device=self.device)
        if x.ndim != 2 or x.shape[1] != self.input_dim or len(x) == 0:
            raise ValueError(f"features must have shape [B, {self.input_dim}], B > 0")
        if not torch.isfinite(x).all():
            raise ValueError("features must be finite")
        return x

    def _outcomes(self, duration: Any, event: Any, n: int) -> tuple[Tensor, Tensor]:
        """Validate a single right-censored outcome for each record.

        Args:
            duration: Tensor-like positive times [B] or [B,1].
            event: Tensor-like observed-event indicators [B] or [B,1].
            n: Expected number of records.

        Returns:
            Flattened float64 duration and event tensors [B].

        Raises:
            ValueError: For invalid shapes, values, times or event indicators.
        """
        values = []
        for name, value in (("duration", duration), ("event", event)):
            tensor = torch.as_tensor(value, dtype=torch.float64, device=self.device)
            if tensor.shape not in ((n,), (n, 1)):
                raise ValueError(f"{name} must have shape [B] or [B,1]")
            if not torch.isfinite(tensor).all():
                raise ValueError(f"{name} must be finite")
            values.append(tensor.reshape(n))
        t, e = values
        if (t <= 0).any():
            raise ValueError("duration must be positive")
        if not ((e == 0) | (e == 1)).all():
            raise ValueError("event must contain 0/1 indicators")
        return t, e

    def _records(
        self, dataset: SampleDataset
    ) -> tuple[Tensor, Tensor, Tensor, list[str]]:
        """Collect validated numerical records from a small survival cohort.

        Args:
            dataset: Dataset containing configured feature, label and ID fields.

        Returns:
            Features [N,D], durations [N], events [N], and unique string IDs.

        Raises:
            ValueError: For an empty cohort, missing fields or invalid IDs.
        """
        rows = list(dataset)
        if not rows:
            raise ValueError("Dataset must not be empty")
        keys = (self.feature_key, self.duration_key, self.event_key, self.id_key)
        if any(any(key not in row for key in keys) for row in rows):
            raise ValueError("Dataset record is missing a feature, outcome or ID")
        ids = [str(row[self.id_key]) for row in rows]
        if any(not pid.strip() for pid in ids) or len(set(ids)) != len(ids):
            raise ValueError("Record IDs must be nonempty and unique")
        x = self._features(
            torch.stack([torch.as_tensor(row[self.feature_key]) for row in rows])
        )
        t, e = self._outcomes(
            torch.stack([torch.as_tensor(row[self.duration_key]) for row in rows]),
            torch.stack([torch.as_tensor(row[self.event_key]) for row in rows]),
            len(rows),
        )
        return x, t, e, ids

    @torch.no_grad()
    def prepare_training_data(self, train_dataset: SampleDataset) -> GRAFT:
        """Prepare KM imputation from training records only.

        Args:
            train_dataset: Preprocessed training subset with unique record IDs.

        Returns:
            This model with training references and cached conditional curves.

        Raises:
            ImportError: If lifelines is unavailable.
            ValueError: If records are invalid or no event is observed.
        """
        _lifelines()
        x, t, e, ids = self._records(train_dataset)
        if len(ids) < 2 or not e.any():
            raise ValueError("Need two training records and an observed event")
        self.reference_features = x.detach().clone()
        self.reference_duration = t.detach().clone()
        self.reference_event = e.detach().clone()
        self._ids = ids
        self._id_index = {pid: i for i, pid in enumerate(ids)}
        self._conditional_cache.clear()
        self._rng = np.random.default_rng(self.seed)
        self.fallback_count = 0
        self.calibrated.fill_(False)
        for i in torch.where(e == 0)[0].tolist():
            self._distribution(x[i].cpu().numpy(), float(t[i]), ids[i])
        return self

    def _distribution(
        self, x: np.ndarray, censor_time: float, pid: str
    ) -> ConditionalDistribution:
        """Build or reuse the release's interpolated conditional distribution.

        S(c) uses linear interpolation, matching sample_from_conditional_km
        in Experiment_1.py (revision 49d9d747, line 184). This intentionally
        differs from evaluating a standard right-continuous KM step curve.
        The class references the exact release source. Retaining this
        convention preserves the training targets used in recorded results.

        Args:
            x: Processed feature vector [D].
            censor_time: Positive observed censoring time.
            pid: Query ID; a matching training record is excluded from neighbors.

        Returns:
            Future-time support, matching probabilities, and a fallback flag.
            Fallback support is the released heuristic 1.1 times censor_time.
        """
        key = (pid, x.tobytes(), censor_time)
        if key in self._conditional_cache:
            return self._conditional_cache[key]
        from sklearn.neighbors import NearestNeighbors

        ref = self.reference_features.detach().cpu().numpy()
        times = self.reference_duration.detach().cpu().numpy()
        events = self.reference_event.detach().cpu().numpy()
        neighbors = NearestNeighbors(n_neighbors=min(len(ref), self.max_neighbors))
        candidates = neighbors.fit(ref).kneighbors(x[None], return_distance=False)[0]
        selected, count = [], 0
        for j in candidates:
            if pid in self._id_index and j == self._id_index[pid]:
                continue
            selected.append(j)
            count += int(events[j])
            if len(selected) >= self.k_min and count >= self.min_events:
                break
        support, probability = np.array([censor_time * 1.1]), np.ones(1)
        fallback = True
        if selected:
            _, km_class = _lifelines()
            km = km_class().fit(times[selected], events[selected])
            knots = km.survival_function_.index.to_numpy()
            survival = km.survival_function_.to_numpy().ravel()
            # Match the released sampler's S(c), not standard step-KM S(c).
            at_censor = np.interp(censor_time, knots, survival)
            mask = knots > censor_time
            if at_censor >= 1e-6 and mask.any():
                # Convert survival beyond censoring into discrete sampling mass.
                mass = np.maximum(-np.diff(np.r_[1.0, survival[mask] / at_censor]), 0)
                if mass.sum() > 0:
                    support, probability = knots[mask], mass / mass.sum()
                    fallback = False
        result = support, probability, fallback
        self._conditional_cache[key] = result
        return result

    def _targets(self, x: Tensor, t: Tensor, e: Tensor, ids: list[str]) -> Tensor:
        """Construct observed or conditionally imputed ranking targets.

        Args:
            x: Processed features [B,D].
            t: Validated durations [B].
            e: Validated observed indicators [B].
            ids: Stable query IDs in batch order.

        Returns:
            Log-times [n_imputations,B]. Evaluation draws are stable per ID.

        Raises:
            RuntimeError: If the training reference has not been prepared.
            ValueError: If a training record is absent or has changed.
        """
        if not self._ids:
            raise RuntimeError("Call prepare_training_data before computing loss")
        targets = np.repeat(
            np.log(t.detach().cpu().numpy()[None] + 1e-8), self.n_imputations, axis=0
        )
        for i, pid in enumerate(ids):
            if self.training and pid not in self._id_index:
                raise ValueError("Training ID absent from prepared cohort")
            if pid in self._id_index:
                j = self._id_index[pid]
                if not (
                    torch.equal(x[i], self.reference_features[j])
                    and t[i] == self.reference_duration[j]
                    and e[i] == self.reference_event[j]
                ):
                    raise ValueError("Record differs from prepared training data")
            if e[i] == 1:
                continue
            support, p, fallback = self._distribution(
                x[i].detach().cpu().numpy(),
                float(t[i]),
                pid,
            )
            if self.training:
                rng = self._rng
                self.fallback_count += int(fallback) * self.n_imputations
            else:
                # Keep validation targets stable across batches and epochs.
                digest = hashlib.sha256(f"{self.seed}:{pid}".encode()).digest()
                rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
            targets[:, i] = np.log(rng.choice(support, self.n_imputations, p=p) + 1e-8)
        return torch.as_tensor(targets, dtype=x.dtype, device=self.device)

    def ranking_loss(self, scores: Tensor, log_times: Tensor) -> Tensor:
        """Compute mean negative soft-rank correlation.

        Args:
            scores: Raw ranking scores [B].
            log_times: Conditional imputed log-times [M,B].

        Returns:
            Scalar loss; constant target arrays contribute zero.

        Raises:
            ImportError: If torchsort is unavailable.
        """
        try:
            import torchsort
        except ImportError as exc:
            raise ImportError(
                "GRAFT loss requires torchsort built for your PyTorch"
            ) from exc
        # Soft ranks let gradients flow through the predicted ordering.
        ranks = torchsort.soft_rank(
            scores.reshape(1, -1),
            regularization_strength=self.rank_regularization,
        )[0]
        centered = ranks - ranks.mean()
        losses = []
        for target in log_times:
            if torch.all(target == target[0]):
                losses.append(scores.sum() * 0)
                continue
            truth = torch.argsort(torch.argsort(target)).to(scores.dtype) + 1
            truth = truth - truth.mean()
            losses.append(
                -torch.dot(centered, truth)
                / (
                    torch.linalg.vector_norm(centered) * torch.linalg.vector_norm(truth)
                    + 1e-8
                )
            )
        return torch.stack(losses).mean()

    def forward(self, **kwargs: Any) -> dict[str, Tensor]:
        """Score features and optionally compute labeled ranking loss.

        Args:
            **kwargs: Features, optionally duration/event plus stable record IDs.

        Returns:
            score, risk_score, logit [B,1]; with labels, scalar loss,
            ranking_loss, sparsity_loss and duration/event [B,1].

        Raises:
            KeyError: If features or labeled-record IDs are missing.
            ValueError: If inputs are invalid or a labeled batch has one record.
            RuntimeError: If a loss is requested before training preparation.
        """
        if self.feature_key not in kwargs:
            raise KeyError(self.feature_key)
        x = self._features(kwargs[self.feature_key])
        labeled = self.duration_key in kwargs or self.event_key in kwargs
        if labeled:
            if self.duration_key not in kwargs or self.event_key not in kwargs:
                raise ValueError("Supply both duration and event")
            if len(x) < 2:
                raise ValueError("Ranking loss requires batch size >= 2")
            if self.id_key not in kwargs:
                raise KeyError(self.id_key)
            ids = [str(pid) for pid in kwargs[self.id_key]]
            if len(ids) != len(x) or len(set(ids)) != len(ids):
                raise ValueError("Batch IDs must be unique and match batch size")
            t, e = self._outcomes(
                kwargs[self.duration_key], kwargs[self.event_key], len(x)
            )
            target = self._targets(x, t, e, ids)
            if self.training:
                self.calibrated.fill_(False)
        gated = x * self.stochastic_gates()
        corrected = gated + self.f_mlp(gated) if self.use_residual else gated
        scores = (corrected * self.beta).sum(dim=1) + self.mu
        output = {
            "score": scores[:, None],
            "risk_score": -scores[:, None],
            "logit": scores[:, None],
        }
        if labeled:
            ranking = self.ranking_loss(scores, target)
            sparsity = (
                self.reg_weight * self.stochastic_gates.activation_probability().sum()
            )
            output.update(
                loss=ranking + sparsity,
                ranking_loss=ranking,
                sparsity_loss=sparsity,
                duration=t[:, None],
                event=e[:, None],
            )
        return output

    def forward_from_embedding(
        self, embeddings: Tensor, **kwargs: Any
    ) -> dict[str, Tensor]:
        """Run forward on dense embeddings with the same batch contract.

        Args:
            embeddings: Dense features [B,D], retaining their gradient path.
            **kwargs: Optional duration/event fields and stable IDs.

        Returns:
            The same score and optional loss dictionary as forward.
        """
        return self.forward(**{**kwargs, self.feature_key: embeddings})

    @torch.no_grad()
    def predict_score(self, features: Tensor) -> Tensor:
        """Predict deterministic raw survival-ranking scores.

        Args:
            features: Dense features [B,D].

        Returns:
            Scores [B,1], larger for longer survival. Restores the caller's mode.
        """
        previous = self.training
        try:
            self.eval()
            return self(**{self.feature_key: features})["score"]
        finally:
            self.train(previous)

    @torch.no_grad()
    def predict_risk(self, features: Tensor) -> Tensor:
        """Predict risk scores with the conventional earlier-event direction.

        Args:
            features: Dense features [B,D].

        Returns:
            Negative raw scores [B,1], larger for earlier events. These are not
            calibrated hazards; calibration uses its separately fitted Cox slope.
        """
        return -self.predict_score(features)

    @torch.no_grad()
    def fit_calibration(self, train_dataset: SampleDataset) -> GRAFT:
        """Fit Cox calibration on the prepared training cohort.

        Args:
            train_dataset: Same records and preprocessing used in preparation.

        Returns:
            This model with Cox coefficient and fitted cumulative hazard.

        Raises:
            ValueError: If records differ from preparation or scores are constant.
            ImportError: If lifelines is unavailable.

        Note:
            Recalibrate after changing neural weights. Labeled training forwards
            and new training preparation invalidate prior calibration.
        """
        import pandas as pd

        self.calibrated.fill_(False)
        cox_class, _ = _lifelines()
        x, t, e, ids = self._records(train_dataset)
        if set(ids) != set(self._ids):
            raise ValueError("Calibrate on the prepared training cohort")
        for i, pid in enumerate(ids):
            j = self._id_index[pid]
            if not (
                torch.equal(x[i], self.reference_features[j])
                and t[i] == self.reference_duration[j]
                and e[i] == self.reference_event[j]
            ):
                raise ValueError("Calibration data differs from prepared cohort")
        scores = self.predict_score(x).cpu().numpy().ravel()
        if np.std(scores) < 1e-10:
            raise ValueError("Cannot calibrate constant scores")
        frame = pd.DataFrame(
            {"score": scores, "duration": t.cpu().numpy(), "event": e.cpu().numpy()}
        )
        cox = cox_class().fit(frame, duration_col="duration", event_col="event")
        baseline = cox.baseline_cumulative_hazard_
        self.baseline_times = torch.as_tensor(
            baseline.index.to_numpy(),
            dtype=torch.float64,
            device=self.device,
        ).clone()
        self.baseline_hazard = torch.as_tensor(
            baseline.to_numpy().ravel(),
            dtype=torch.float64,
            device=self.device,
        ).clone()
        self.cox_coefficient.fill_(float(cox.params_["score"]))
        self.cox_center.fill_(float(np.mean(scores, dtype=np.float64)))
        self.calibrated.fill_(True)
        return self

    @torch.no_grad()
    def predict_survival(self, features: Tensor, times: Tensor) -> Tensor:
        """Return calibrated curves [B,T] at increasing nonnegative times.

        Baseline hazard is linearly interpolated as in the release, with zero
        hazard before the first observed event and constant hazard after the
        last knot. In particular S(0)=1. This boundary differs from the release.

        Args:
            features: Dense features [B,D].
            times: Finite increasing nonnegative grid [T].

        Returns:
            Finite nonincreasing float64 probabilities [B,T].

        Raises:
            RuntimeError: If calibration has not been fitted or was invalidated.
            ValueError: If the time grid or features are invalid.
        """
        if not self.calibrated.item():
            raise RuntimeError("Call fit_calibration after selecting model weights")
        grid = torch.as_tensor(times, dtype=torch.float64).detach().cpu().numpy()
        if (
            grid.ndim != 1
            or grid.size == 0
            or not np.isfinite(grid).all()
            or (grid < 0).any()
            or (np.diff(grid) <= 0).any()
        ):
            raise ValueError("times must be finite, nonnegative, increasing [T]")
        knots = self.baseline_times.cpu().numpy()
        hazard = self.baseline_hazard.cpu().numpy()
        interp = np.interp(grid, knots, hazard, left=0.0)
        positive = np.flatnonzero(hazard > 0)
        if positive.size:
            interp[grid < knots[positive[0]]] = 0
        interp[grid == 0] = 0
        log_risk = (
            self.predict_score(features).double() - self.cox_center
        ) * self.cox_coefficient
        h = torch.as_tensor(interp, dtype=torch.float64, device=self.device)[None]
        return torch.exp(-torch.exp(log_risk.clamp(max=700)) * h)

    @torch.no_grad()
    def get_feature_importance(self) -> dict[str, Tensor]:
        """Inspect deterministic feature gates and activation probabilities.

        Returns:
            gate_values and activation_probabilities tensors, each shaped [D].
            A threshold of 0.5 is descriptive; only gate value zero is fully off.
        """
        return {
            "gate_values": self.stochastic_gates.mu.clamp(0, 1).clone(),
            "activation_probabilities": (
                self.stochastic_gates.activation_probability().clone()
            ),
        }

    def get_extra_state(self) -> dict[str, Any]:
        """Serialize IDs and RNG with weights-only-safe Python primitives.

        Returns:
            Reference IDs, imputation RNG state and fallback draw count.
        """
        return {
            "ids": list(self._ids),
            "rng_state": self._rng.bit_generator.state,
            "fallback_count": self.fallback_count,
        }

    def set_extra_state(self, state: dict[str, Any]) -> None:
        """Restore reference lookup and RNG; derived KM caches rebuild lazily.

        Args:
            state: Extra-state mapping produced by get_extra_state.
        """
        self._ids = list(state["ids"])
        self._id_index = {pid: i for i, pid in enumerate(self._ids)}
        self._rng = np.random.default_rng(self.seed)
        self._rng.bit_generator.state = state["rng_state"]
        self.fallback_count = state["fallback_count"]
        self._conditional_cache.clear()

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        *args: Any,
    ) -> None:
        """Resize fitted buffers before loading a checkpoint.

        Args:
            state_dict: Saved module state, including variable-size references.
            prefix: Module prefix assigned by PyTorch's state loader.
            *args: Remaining arguments passed through to the parent loader.
        """
        for name in self._fitted_buffers:
            key = prefix + name
            if key in state_dict:
                current = getattr(self, name)
                setattr(
                    self,
                    name,
                    torch.empty(
                        state_dict[key].shape,
                        dtype=current.dtype,
                        device=current.device,
                    ),
                )
        super()._load_from_state_dict(state_dict, prefix, *args)
