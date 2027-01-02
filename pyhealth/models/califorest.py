"""
Author: Kobe Guo
NetID: kobeg2

Contributors:
Jaehee Min (jmin48, Georgia Tech)
Johnathan Doan (jdoan39, Georgia Tech)

Paper: CaliForest: Calibrated Random Forest for Health Data
Link: https://joyceho.github.io/assets/pdf/paper/park-chil20.pdf

Description:
Implementation of CaliForest with OOB-based Bayesian sample weighting
and optional calibration for comparative experiments.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from pyhealth.datasets import SampleDataset
from pyhealth.models import BaseModel


class CaliForest(BaseModel):
    """CaliForest model for calibrated probability prediction.

    This model trains a random forest and optionally calibrates its
    predictions using out-of-bag probabilities. Bayesian sample
    weights are estimated from individual OOB tree predictions.

    Important:
        Fit the model using fit(train_loader) before inference.
        This model supports binary classification only.
        Random forests do not require gradient-based training.

    Args:
        dataset: Dataset defining feature and label schemas.
        n_estimators: Number of trees. Default is 100.
        max_depth: Maximum tree depth. Default is None.
        calibration: Calibration method. Supported values are
            "none", "isotonic", and "logistic".
        random_state: Random seed. Default is 42.
        use_weights: Whether to apply Bayesian OOB sample weights.
        alpha0: Positive shape parameter for the variance prior.
            The prior ratio beta0 / alpha0 is fixed at 0.25.
        min_samples_split: Minimum samples required to split a node.
        min_samples_leaf: Minimum samples required in a leaf node.
        **kwargs: Additional compatibility arguments.

    Examples:
        >>> model = CaliForest(
        ...     dataset=dataset,
        ...     n_estimators=100,
        ...     calibration="isotonic",
        ...     use_weights=True,
        ... )  # doctest: +SKIP
        >>> model.fit(train_loader)  # doctest: +SKIP
        >>> ret = model(**batch)  # doctest: +SKIP
    """

    # CaliForest is fitted outside the gradient-based Trainer.
    fit_outside_trainer = True

    def __init__(
        self,
        dataset: SampleDataset,
        n_estimators: int = 100,
        max_depth: int | None = None,
        calibration: str = "isotonic",
        random_state: int = 42,
        use_weights: bool = True,
        alpha0: float = 100.0,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        **kwargs: Any,
    ) -> None:
        super().__init__(dataset)

        assert len(self.label_keys) == 1, "Only one label key is supported"

        self.label_key = self.label_keys[0]
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.calibration = calibration
        self.random_state = random_state
        self.use_weights = use_weights
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

        if not np.isfinite(alpha0) or alpha0 <= 0:
            raise ValueError("alpha0 must be finite and positive.")

        self.alpha0 = alpha0
        self.beta0 = 0.25 * alpha0

        if self.calibration not in {"none", "isotonic", "logistic"}:
            raise ValueError(f"Unsupported calibration: {self.calibration}")

        self.rf = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            bootstrap=True,
            oob_score=self.calibration != "none",
            random_state=self.random_state,
        )

        self.calibrator = None
        self.is_fitted = False

    def _build_feature_matrix(self, **kwargs: Any) -> np.ndarray:
        """Convert a PyHealth batch into a NumPy feature matrix."""

        features: list[np.ndarray] = []

        for key in self.feature_keys:
            x = kwargs[key]

            if isinstance(x, torch.Tensor):
                arr = x.detach().cpu().numpy()
            else:
                arr = np.asarray(x)

            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            elif arr.ndim > 2:
                arr = arr.reshape(arr.shape[0], -1)

            features.append(arr.astype(np.float32))

        return np.concatenate(features, axis=1)

    def _build_labels(self, **kwargs: Any) -> np.ndarray:
        """Convert binary labels into a one-dimensional array."""

        y = kwargs[self.label_key]

        if isinstance(y, torch.Tensor):
            y = y.detach().cpu().numpy()
        else:
            y = np.asarray(y)

        return y.reshape(-1)

    def fit(
        self,
        train_loader: Iterable[dict[str, Any]],
        val_loader: Iterable[dict[str, Any]] | None = None,
    ) -> CaliForest:
        """Fit CaliForest on the complete training dataloader.

        Args:
            train_loader: Iterable containing training batches.
            val_loader: Ignored; calibration uses the out-of-bag samples. It is
                accepted because models fitted outside the Trainer are called
                as ``fit(train_loader, val_loader)``.

        Returns:
            The fitted CaliForest model.
        """

        del val_loader
        X_list = []
        y_list = []

        for batch in train_loader:
            X_list.append(self._build_feature_matrix(**batch))
            y_list.append(self._build_labels(**batch))

        if not X_list:
            raise ValueError("The training loader is empty.")

        X = np.concatenate(X_list, axis=0)
        y = np.concatenate(y_list, axis=0)

        self.fit_model(features=X, labels=y)

        return self

    def _compute_oob_statistics(
        self,
        X: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute statistics using only OOB tree predictions.

        Args:
            X: Training feature matrix in its original order.

        Returns:
            OOB prediction means, variances, and counts.
        """

        n_samples = X.shape[0]

        counts = np.zeros(n_samples, dtype=np.int64)

        sums = np.zeros(n_samples, dtype=np.float64)

        squared_sums = np.zeros(n_samples, dtype=np.float64)

        for tree, sampled_indices in zip(
            self.rf.estimators_,
            self.rf.estimators_samples_,
        ):
            oob_mask = np.ones(n_samples, dtype=bool)

            oob_mask[sampled_indices] = False

            indices = np.flatnonzero(oob_mask)

            if indices.size == 0:
                continue

            probabilities = tree.predict_proba(X[indices])[:, 1]

            counts[indices] += 1
            sums[indices] += probabilities

            squared_sums[indices] += probabilities**2

        means = np.divide(
            sums,
            counts,
            out=np.zeros_like(sums),
            where=counts > 0,
        )

        second_moments = np.divide(
            squared_sums,
            counts,
            out=np.zeros_like(squared_sums),
            where=counts > 0,
        )

        variances = np.maximum(
            second_moments - means**2,
            0.0,
        )

        return means, variances, counts

    def _compute_sample_weights(
        self,
        variances: np.ndarray,
        counts: np.ndarray,
    ) -> np.ndarray:
        """Calculate Bayesian OOB sample weights.

        Implements Equations (4)-(7) from Park and Ho (2020).

        Args:
            variances: Variances of individual OOB predictions.
            counts: Number of OOB predictions per sample.

        Returns:
            Positive calibration sample weights.
        """

        alpha = self.alpha0 + counts / 2.0

        beta = self.beta0 + variances * counts / 2.0

        weights = alpha / beta

        return weights

    def fit_model(self, **kwargs: Any) -> None:
        """Fit the random forest and optional calibrator.

        Args:
            **kwargs: Training features and binary labels, provided
                as NumPy arrays or a PyHealth batch.

        Raises:
            ValueError: If the training labels are not binary or
                valid OOB predictions do not cover both classes.
        """

        self.is_fitted = False
        self.calibrator = None

        if "features" in kwargs and "labels" in kwargs:
            X = np.asarray(
                kwargs["features"],
                dtype=np.float32,
            )

            y = np.asarray(kwargs["labels"]).reshape(-1)

        else:
            X = self._build_feature_matrix(**kwargs)
            y = self._build_labels(**kwargs)

        unique_labels = np.unique(y)

        if set(unique_labels.tolist()) != {0, 1}:
            raise ValueError(
                "CaliForest supports binary classification only. "
                f"Got labels: {unique_labels.tolist()}"
            )

        # Train the underlying random forest.
        self.rf.fit(X, y)

        # Baseline: random forest without calibration.
        if self.calibration == "none":
            self.is_fitted = True
            return

        # Compute OOB statistics.
        oob_probs, variances, counts = self._compute_oob_statistics(X)

        # Require at least two OOB predictions per sample.
        valid = counts > 1

        if np.unique(y[valid]).size != 2:
            raise ValueError("OOB calibration requires both classes.")

        # Unweighted calibration is used for ablation.
        weights = None

        if self.use_weights:
            weights = self._compute_sample_weights(
                variances[valid],
                counts[valid],
            )

        # Isotonic calibration.
        if self.calibration == "isotonic":
            calibrator = IsotonicRegression(out_of_bounds="clip")

            calibrator.fit(
                oob_probs[valid],
                y[valid],
                sample_weight=weights,
            )

        # Logistic calibration.
        else:
            calibrator = LogisticRegression()

            calibrator.fit(
                oob_probs[valid].reshape(-1, 1),
                y[valid],
                sample_weight=weights,
            )

        self.calibrator = calibrator
        self.is_fitted = True

    def predict_proba_numpy(self, **kwargs: Any) -> np.ndarray:
        """Predict probabilities with optional calibration.

        Args:
            **kwargs: Input features from a PyHealth batch.

        Returns:
            Positive-class probabilities of shape (n_samples, 1).

        Raises:
            RuntimeError: If the model has not been fitted."""

        if not self.is_fitted:
            raise RuntimeError("Model must be fitted first.")

        X = self._build_feature_matrix(**kwargs)

        rf_probs = self.rf.predict_proba(X)[:, 1]

        if self.calibration == "none":
            calibrated = rf_probs

        elif self.calibration == "isotonic":
            calibrated = self.calibrator.predict(rf_probs)

        else:
            calibrated = self.calibrator.predict_proba(rf_probs.reshape(-1, 1))[:, 1]

        return calibrated.reshape(-1, 1)

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Perform a PyHealth inference and evaluation pass.

        Args:
            **kwargs: A PyHealth batch containing features and labels.

        Returns:
            A dictionary containing loss, y_prob, y_true, and logit.

        Raises:
            RuntimeError: If the model has not been fitted."""

        if not self.is_fitted:
            raise RuntimeError(
                "CaliForest must be fitted before inference. "
                "Call model.fit(train_loader) first."
            )

        y_prob_np = self.predict_proba_numpy(**kwargs)

        y_prob = torch.tensor(
            y_prob_np,
            dtype=torch.float32,
            device=self.device,
        )

        eps = 1e-6

        logits = torch.log(
            torch.clamp(y_prob, eps, 1 - eps) / torch.clamp(1 - y_prob, eps, 1 - eps)
        )

        results = {"y_prob": y_prob, "logit": logits}
        # Inference batches may come without labels; loss needs them.
        if self.label_key in kwargs:
            y_true = kwargs[self.label_key].to(self.device)
            results["loss"] = self.label_processor.loss(logits, y_true)
            results["y_true"] = y_true
        return results
