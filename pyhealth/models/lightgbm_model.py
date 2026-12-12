"""LightGBM gradient-boosted trees on fixed-width features.

Author: Satvik Vejendla (NetID: satvikv2)
Paper: Retrieve, Then Classify: Corpus-Grounded Automation of Clinical Value
    Set Authoring (Mukherjee et al., 2026)
Paper link: https://arxiv.org/abs/2604.14616
Description: The RASC paper compares three classifiers on (value set,
    candidate code) pairs: LightGBM, an MLP and a cross-encoder. PyHealth has
    the last two (:class:`~pyhealth.models.RASCMLP`,
    :class:`~pyhealth.models.RASCCrossEncoder`) but no LightGBM. This module
    adds :class:`LightGBMModel` on PyHealth's
    :class:`~pyhealth.models.GradientBoostedTreeModel`, beside
    :class:`~pyhealth.models.XGBoostModel`, so it works with any task whose
    inputs are fixed-width, not only value set completion.
"""

from __future__ import annotations

import importlib
import inspect
from typing import Any

import numpy as np

from ..datasets import SampleDataset
from .gradient_boosted_trees import GradientBoostedTreeModel


def _import_lightgbm() -> Any:
    """Imports LightGBM, with an install hint when it is missing.

    Returns:
        The ``lightgbm`` module.

    Raises:
        ImportError: If LightGBM is not installed.
    """
    try:
        return importlib.import_module("lightgbm")
    except ImportError as e:
        raise ImportError(
            "LightGBMModel needs the optional lightgbm package: pip install lightgbm"
        ) from e


def _booster(estimator: Any) -> Any:
    """Returns the ``lightgbm.Booster`` of a fitted or loaded estimator.

    Args:
        estimator: A fitted scikit-learn style LightGBM estimator, or a
            ``Booster`` restored from a checkpoint.

    Returns:
        The booster.
    """
    return getattr(estimator, "booster_", estimator)


class LightGBMModel(GradientBoostedTreeModel):
    """Gradient-boosted trees (LightGBM) with PyHealth's datasets and Trainer.

    Fit once with :meth:`fit` (``Trainer.train`` does not fit tree models),
    then use ``Trainer.evaluate``, ``Trainer.inference`` and checkpoints as
    for any other model. See :class:`~pyhealth.models.GradientBoostedTreeModel`
    for the supported input fields and how the feature matrix is built.

    Label modes, read from the output processor:

    - ``binary``: ``LGBMClassifier`` with ``objective="binary"``.
    - ``multiclass``: ``LGBMClassifier`` with ``objective="multiclass"``.
    - ``multilabel``: one booster per label (``objective="binary"``), so
      each label gets its own ``scale_pos_weight`` and early stopping.
    - ``regression``: ``LGBMRegressor`` (``objective="regression"`` unless
      ``objective`` is given).

    ``logit`` is the booster's raw score and ``y_prob`` its probabilities.

    **Use in RASC.** The paper trains LightGBM on the 1,545-dim pair vector
    of :class:`~pyhealth.tasks.ValueSetCompletion` with class-balanced
    weights and does not report its settings; ``scale_pos_weight="balanced"``
    matches the weighting, and LightGBM's defaults stand in for the rest.
    ``fit`` builds the training matrix as dense float32, which for the full
    benchmark (4.0M training pairs) is about 25 GB, so train on a subset of
    value sets on smaller machines.

    **Missing values.** ``NaN`` is LightGBM's native missing value, and each
    split learns which way missing values go.

    **Early stopping.** Off by default. With ``early_stopping_rounds`` and a
    ``val_data`` in :meth:`fit`, training stops when ``eval_metric`` (e.g.
    ``"average_precision"``) stops improving, and predictions and saved
    checkpoints use the best iteration.

    Args:
        dataset: The dataset defining inputs and the label.
        n_estimators: Number of boosting rounds. None keeps LightGBM's default.
        learning_rate: Shrinkage per round. None keeps the default.
        num_leaves: Maximum leaves per tree. None keeps the default.
        max_depth: Maximum tree depth. None keeps the default.
        subsample: Row fraction per bagging round. None keeps the default.
        colsample_bytree: Column fraction per tree. None keeps the default.
        random_state: Seed. None keeps the default.
        n_jobs: Threads. None keeps the default.
        early_stopping_rounds: Rounds without improvement on ``val_data``
            before stopping. Default None (no early stopping).
        eval_metric: Metric for ``val_data``, e.g. ``"average_precision"``.
        scale_pos_weight: A number, one per label (multilabel),
            ``"balanced"`` / ``"auto"``, or None.
        bag_of_codes: Encode code sequences as per-sample code counts.
        feature_names: Optional ``{field: [name, ...]}`` for tensor fields.
        **lgb_params: Any other LightGBM parameter (``reg_lambda``,
            ``min_child_samples``, ``objective`` for regression, ...).

    Raises:
        ImportError: If LightGBM is not installed.
        ValueError: If ``lgb_params`` sets a parameter the model sets itself,
            or the base class rejects the dataset.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.models import LightGBMModel
        >>> samples = [
        ...     {"patient_id": f"p{i}", "labs": [float(i % 7), float(i % 3)],
        ...      "label": int(i % 7 > 3)}
        ...     for i in range(40)
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples, {"labs": "tensor"}, {"label": "binary"}
        ... )
        >>> model = LightGBMModel(dataset, n_estimators=20, min_child_samples=2)
        >>> loader = get_dataloader(dataset, batch_size=16)
        >>> model = model.fit(loader)
        >>> out = model(**next(iter(loader)))
        >>> out["y_prob"].shape
        torch.Size([16, 1])
    """

    def __init__(
        self,
        dataset: SampleDataset,
        n_estimators: int | None = None,
        learning_rate: float | None = None,
        num_leaves: int | None = None,
        max_depth: int | None = None,
        subsample: float | None = None,
        colsample_bytree: float | None = None,
        random_state: int | None = None,
        n_jobs: int | None = None,
        early_stopping_rounds: int | None = None,
        eval_metric: str | None = None,
        scale_pos_weight: float | list[float] | str | None = None,
        bag_of_codes: bool = False,
        feature_names: dict[str, list[str]] | None = None,
        **lgb_params: Any,
    ) -> None:
        super().__init__(
            dataset,
            bag_of_codes=bag_of_codes,
            feature_names=feature_names,
            scale_pos_weight=scale_pos_weight,
        )
        for key in ("scale_pos_weight", "num_class", "is_unbalance"):
            if key in lgb_params:
                raise ValueError(
                    f"{key} is set by LightGBMModel; do not pass it in lgb_params."
                )
        if "objective" in lgb_params and self.mode != "regression":
            raise ValueError(
                "objective is set from the label mode; only regression accepts "
                "a custom objective."
            )
        if early_stopping_rounds is not None and early_stopping_rounds < 1:
            raise ValueError(
                f"early_stopping_rounds must be positive, got {early_stopping_rounds}."
            )
        named = {
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "num_leaves": num_leaves,
            "max_depth": max_depth,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "random_state": random_state,
            "n_jobs": n_jobs,
        }
        self.lgb_params: dict[str, Any] = {"verbose": -1}
        self.lgb_params.update({k: v for k, v in named.items() if v is not None})
        # Bagging only runs when a frequency is set; subsample alone is ignored.
        if subsample is not None and subsample < 1.0:
            self.lgb_params.setdefault("subsample_freq", 1)
        self.lgb_params.update(lgb_params)
        self.early_stopping_rounds = early_stopping_rounds
        self.eval_metric = eval_metric
        _import_lightgbm()

    def _make_estimator(self, scale_pos_weight: float | None) -> Any:
        """Returns one unfitted LightGBM estimator for the label mode.

        Args:
            scale_pos_weight: Positive-class weight for binary or multilabel
                labels, or None.

        Returns:
            An ``LGBMClassifier`` or ``LGBMRegressor``.
        """
        lgb = _import_lightgbm()
        params = dict(self.lgb_params)
        if self.mode == "regression":
            return lgb.LGBMRegressor(**params)
        if self.mode == "multiclass":
            return lgb.LGBMClassifier(objective="multiclass", **params)
        if scale_pos_weight is not None:
            params["scale_pos_weight"] = scale_pos_weight
        if self.mode == "multilabel":
            # A regressor with a logistic objective: LGBMClassifier rejects
            # labels that are all 0 in the training set.
            return lgb.LGBMRegressor(objective="binary", **params)
        return lgb.LGBMClassifier(objective="binary", **params)

    def _fit_estimator(
        self,
        estimator: Any,
        X: np.ndarray,
        y: np.ndarray,
        eval_set: tuple[np.ndarray, np.ndarray] | None,
    ) -> None:
        """Fits one estimator, with early stopping when configured.

        Args:
            estimator: From :meth:`_make_estimator`.
            X: Training feature matrix.
            y: Training labels.
            eval_set: Validation ``(X, y)``, or None.

        Raises:
            ValueError: If early stopping is on but there is no ``eval_set``.
        """
        lgb = _import_lightgbm()
        if eval_set is None:
            if self.early_stopping_rounds is not None:
                raise ValueError("early_stopping_rounds needs val_data in fit().")
            estimator.fit(X, y)
            return
        callbacks = []
        if self.early_stopping_rounds is not None:
            callbacks.append(
                lgb.early_stopping(self.early_stopping_rounds, verbose=False)
            )
        # LightGBM 4.7 replaced eval_set with eval_X / eval_y.
        if "eval_X" in inspect.signature(estimator.fit).parameters:
            evals = {"eval_X": eval_set[0], "eval_y": eval_set[1]}
        else:
            evals = {"eval_set": [eval_set]}
        estimator.fit(X, y, eval_metric=self.eval_metric, callbacks=callbacks, **evals)

    def _predict_margin(self, estimator: Any, X: np.ndarray) -> np.ndarray:
        """Raw scores, ``(n,)`` or ``(n, n_classes)``.

        Args:
            estimator: A fitted estimator or loaded booster.
            X: Feature matrix.

        Returns:
            The booster's raw scores at its best iteration.
        """
        return np.asarray(_booster(estimator).predict(X, raw_score=True))

    def _predict_value(self, estimator: Any, X: np.ndarray) -> np.ndarray:
        """Probabilities (classification) or predictions (regression).

        Args:
            estimator: A fitted estimator or loaded booster.
            X: Feature matrix.

        Returns:
            ``(n, 2)`` class probabilities for binary, ``(n, n_classes)`` for
            multiclass, and ``(n,)`` otherwise.
        """
        value = np.asarray(_booster(estimator).predict(X))
        if self.mode == "binary":
            return np.stack([1.0 - value, value], axis=1)
        return value

    def _contributions(self, estimator: Any, X: np.ndarray) -> np.ndarray:
        """Exact TreeSHAP values with the bias as the last column.

        Args:
            estimator: A fitted estimator or loaded booster.
            X: Feature matrix.

        Returns:
            ``(n, n_columns + 1)``, or ``(n, n_classes, n_columns + 1)`` for
            multiclass.
        """
        contrib = np.asarray(_booster(estimator).predict(X, pred_contrib=True))
        if self.mode == "multiclass":
            n_classes = self.label_processor.output_size()
            return contrib.reshape(X.shape[0], n_classes, -1)
        return contrib

    def _to_bytes(self, estimator: Any) -> bytes:
        """Serializes the trees (best iteration only, when early-stopped).

        Args:
            estimator: A fitted estimator or loaded booster.

        Returns:
            LightGBM's text model format, UTF-8 encoded.
        """
        return _booster(estimator).model_to_string().encode("utf-8")

    def _from_bytes(self, raw: bytes) -> Any:
        """Restores a booster saved by :meth:`_to_bytes`.

        Args:
            raw: Bytes from :meth:`_to_bytes`.

        Returns:
            A ``lightgbm.Booster``.
        """
        lgb = _import_lightgbm()
        return lgb.Booster(model_str=raw.decode("utf-8"))
