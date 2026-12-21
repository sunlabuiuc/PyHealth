"""
Base Conformal Prediction (Split Conformal)

Standard "naive" split conformal prediction for multiclass classification
without covariate shift correction. Like every other score-then-quantile
class in this package (LABEL, ClusterLabel, CovariateLabel,
NeighborhoodLabel), the default nonconformity score is "threshold"
(Sadinle, Lei, and Wasserman 2019's least-ambiguous-set score), for
consistency across the module. BaseConformal additionally supports
score_type="margin", the nonconformity measure Papadopoulos, Vovk, and
Gammerman defined specifically for neural-network classifiers -- pass this
if you want that paper's own method rather than LABEL's score. Coverage
validity does not depend on which score_type is chosen (Vovk, Gammerman,
and Shafer 2005): all of them share the same split-conformal calibration
machinery and guarantee, and differ only in prediction-set composition
and average set size.

This method constructs prediction sets with coverage guarantees by calibrating
score thresholds on a held-out calibration set.

Paper:
    Vovk, Vladimir, Alexander Gammerman, and Glenn Shafer.
    "Algorithmic learning in a random world." Springer, 2005.

    Sadinle, Mauricio, Jing Lei, and Larry Wasserman. "Least ambiguous
    set-valued classifiers with bounded error levels." Journal of the
    American Statistical Association (2019). [score_type="threshold",
    the default]

    Papadopoulos, Harris, Vladimir Vovk, and Alexander Gammerman.
    "Conformal prediction with neural networks." 19th IEEE International
    Conference on Tools with Artificial Intelligence (ICTAI 2007), vol. 2,
    pp. 388-395. IEEE, 2007. [score_type="margin"]

    Romano, Yaniv, Matteo Sesia, and Emmanuel Candes. "Classification with
    valid and adaptive coverage." NeurIPS 2020. [score_type="aps"]
"""

from typing import Union

import numpy as np
import torch
from torch.utils.data import IterableDataset

from pyhealth.calib.base_classes import SetPredictor
from pyhealth.calib.predictionset.scores import (
    SUPPORTED_SCORE_TYPES,
    all_class_nc_scores,
    true_class_nc_scores,
)
from pyhealth.calib.utils import prepare_numpy_dataset
from pyhealth.models import BaseModel

__all__ = ["BaseConformal"]


def _query_quantile(nc_scores: np.ndarray, alpha: float) -> float:
    """Compute the conformal quantile threshold on non-conformity scores.

    Implements the standard split conformal quantile:
        q = ceil((1-alpha)*(N+1))-th smallest non-conformity score.

    The (N+1) term accounts for the test sample being conceptually added to
    the calibration set: the threshold from N calibration NC scores using this
    formula is equivalent to augmenting with the test NC score (N+1 total) and
    checking whether it falls within the top (1-alpha) fraction.

    Args:
        nc_scores: Non-conformity scores (higher = less conforming)
        alpha: Miscoverage rate (between 0 and 1)

    Returns:
        NC threshold q. Include class y if nc_score(X, y) <= q.
        Returns +inf when calibration set is too small (N < 1/alpha - 1),
        meaning all classes are included to preserve coverage.
    """
    nc_scores = np.sort(nc_scores)
    N = len(nc_scores)
    loc = int(np.ceil((1 - alpha) * (N + 1))) - 1  # 0-indexed
    if loc >= N:
        return np.inf  # calibration set too small: include everything
    return float(nc_scores[loc])


def _query_weighted_quantile(
    scores: np.ndarray,
    alpha: float,
    weights: np.ndarray,
    candidate_weight: float = 0.0,
    return_inf_on_exhaustion: bool = False,
) -> float:
    """Compute weighted quantile of scores (e.g. for NCP).

    Note: CovariateLabel does not use this helper; it has its own
    conformity-scale weighted-quantile helper in
    ``covariate/covariate_label.py``.

    Args:
        scores: Array of conformity scores
        alpha: Quantile level (between 0 and 1)
        weights: Weights for each score (same length as scores)
        candidate_weight: Extra mass reserved for a point not in
            ``scores`` (default 0, which preserves the historical
            behavior). It is added to the total weight but contributes
            no score of its own, so it sits beyond the largest score.
        return_inf_on_exhaustion: When True, return +inf if the
            calibration mass alone cannot reach ``alpha`` (the
            reserved candidate mass is the only mass left). When
            False (default, historical behavior), fall back to the
            largest score instead.

    Returns:
        The weighted alpha-quantile of scores
    """
    sorted_indices = np.argsort(scores)
    sorted_scores = scores[sorted_indices]
    sorted_weights = weights[sorted_indices]
    w_sum = np.sum(sorted_weights) + candidate_weight
    if w_sum <= 0:
        return np.inf if return_inf_on_exhaustion else -np.inf
    if len(sorted_scores) == 0:
        return np.inf if return_inf_on_exhaustion else -np.inf
    cum_weights = np.cumsum(sorted_weights) / w_sum
    idx = np.searchsorted(cum_weights, alpha, side="left")
    if idx >= len(sorted_scores):
        if return_inf_on_exhaustion:
            return np.inf
        idx = len(sorted_scores) - 1
    return float(sorted_scores[idx])


class BaseConformal(SetPredictor):
    """Base ("naive") Conformal Prediction for multiclass classification.

    This implements standard split conformal prediction, which constructs
    prediction sets with distribution-free coverage guarantees. The method
    calibrates thresholds on a calibration set and uses them to construct
    prediction sets on test data.

    By default this uses the same "threshold" nonconformity score as every
    other class in this package (LABEL, ClusterLabel, CovariateLabel,
    NeighborhoodLabel): Sadinle, Lei, and Wasserman's (2019) ``1 - p(k)``
    score. BaseConformal additionally supports score_type="margin", the
    nonconformity measure Papadopoulos, Vovk, and Gammerman (2007) defined
    for neural-network classifiers: ``alpha(x, k) = max_{j != k} p(j) -
    p(k)``, i.e. how much the strongest competing class beats k. Coverage
    validity does not depend on this choice (Vovk, Gammerman, and Shafer
    2005): any nonconformity score, under the same rank-based calibration
    procedure, gives the same coverage guarantee -- score_type only changes
    prediction-set composition and average set size, not validity.

    The method guarantees that:
    - For marginal coverage (alpha is float): P(Y not in C(X)) <= alpha
    - For class-conditional coverage (alpha is array): P(Y not in C(X) | Y=k) <= alpha[k]

    where C(X) denotes the prediction set for input X. This holds regardless
    of score_type, since validity of split conformal prediction does not
    depend on which nonconformity measure is used (only the usefulness /
    average set size does).

    Papers:
        Vovk, Vladimir, Alexander Gammerman, and Glenn Shafer.
        "Algorithmic learning in a random world." Springer, 2005.

        Sadinle, Mauricio, Jing Lei, and Larry Wasserman. "Least ambiguous
        set-valued classifiers with bounded error levels." Journal of the
        American Statistical Association (2019).

        Papadopoulos, Harris, Vladimir Vovk, and Alexander Gammerman.
        "Conformal prediction with neural networks." 19th IEEE ICTAI 2007,
        vol. 2, pp. 388-395.

    Args:
        model: A trained base model that outputs predicted probabilities
        alpha: Target miscoverage rate(s). Can be:
            - float: marginal coverage P(Y not in C(X)) <= alpha
            - array: class-conditional P(Y not in C(X) | Y=k) <= alpha[k]
        score_type: Type of nonconformity score to use:
            - "threshold" (default): NC score = 1 - p(true class), the
              score from Sadinle, Lei, and Wasserman (2019) ("LABEL") --
              matches :class:`~pyhealth.calib.predictionset.LABEL`'s
              behavior, and every other class in this package's default.
            - "margin": NC score = max_{j!=k} p(j) - p(k), the score from
              Papadopoulos, Vovk, and Gammerman (2007) ("naive" split
              conformal prediction for neural networks).
            - "aps": Adaptive Prediction Sets (Romano, Sesia, and Candes
              2020). NC score for class k is the cumulative sum of predicted
              probabilities for classes ranked above k, plus a randomized
              U * p(k) term (U ~ Uniform(0,1), one draw per example, shared
              across all candidate classes for that example). Unlike
              "threshold", this adapts the prediction set size to how
              peaked or flat the model's predicted distribution is for each
              individual input. See :mod:`pyhealth.calib.predictionset.scores`
              for the exact formula.
            - "raps": Regularized Adaptive Prediction Sets (Angelopoulos et
              al. 2021). The APS score plus a penalty for low-ranked
              classes, with hyperparameters ``raps_lambda`` (default 0.1)
              and ``raps_kreg`` (default 1). See
              :mod:`pyhealth.calib.predictionset.scores` for the exact
              formula.
            - "saps": Sorted Adaptive Prediction Sets (Huang et al. 2024).
              Only the row's maximum probability and the label ranking
              matter, with a ranking-weight hyperparameter ``saps_lambda``
              (default 0.1). See
              :mod:`pyhealth.calib.predictionset.scores` for the exact
              formula.
        random_state: Optional int seed for the RNG used by score_type="aps",
            score_type="raps", and score_type="saps" (the U ~ Uniform(0,1)
            draws and the rank tie-breaking). Ignored for
            score_type="threshold"
            and score_type="margin".
        debug: Whether to use debug mode (processes fewer samples)
        raps_lambda: Penalty weight for score_type="raps" (Angelopoulos
            et al. 2021); default 0.1. Ignored for other score types.
        raps_kreg: Ranks above k_reg are penalized for score_type="raps";
            default 1. Ignored for other score types.
        saps_lambda: Ranking-weight hyperparameter for score_type="saps"
            (Huang et al. 2024); default 0.1. Ignored for other score types.

    Examples:
        >>> from pyhealth.datasets import ISRUCDataset, split_by_patient
        >>> from pyhealth.datasets import get_dataloader
        >>> from pyhealth.models import SparcNet
        >>> from pyhealth.tasks import sleep_staging_isruc_fn
        >>> from pyhealth.calib.predictionset.base_conformal import BaseConformal
        >>>
        >>> # Prepare data
        >>> sleep_ds = ISRUCDataset("/data/ISRUC-I").set_task(
        ...     sleep_staging_isruc_fn)
        >>> train_data, val_data, test_data = split_by_patient(
        ...     sleep_ds, [0.6, 0.2, 0.2])
        >>>
        >>> # Train model
        >>> model = SparcNet(dataset=sleep_ds, feature_keys=["signal"],
        ...                  label_key="label", mode="multiclass")
        >>> # ... training code ...
        >>>
        >>> # Create conformal predictor with marginal coverage
        >>> conformal_model = BaseConformal(model, alpha=0.1)
        >>> conformal_model.calibrate(cal_dataset=val_data)
        >>>
        >>> # Evaluate
        >>> test_dl = get_dataloader(test_data, batch_size=32, shuffle=False)
        >>> from pyhealth.trainer import Trainer, get_metrics_fn
        >>> y_true_all, y_prob_all, _, extra_output = Trainer(
        ...     model=conformal_model).inference(test_dl,
        ...     additional_outputs=['y_predset'])
        >>> print(get_metrics_fn(conformal_model.mode)(
        ...     y_true_all, y_prob_all,
        ...     metrics=['accuracy', 'miscoverage_ps', 'avg_set_size'],
        ...     y_predset=extra_output['y_predset']))
        {'accuracy': 0.71, 'miscoverage_ps': 0.095, 'avg_set_size': 1.8}
        >>>
        >>> # Class-conditional coverage
        >>> conformal_model_cc = BaseConformal(
        ...     model, alpha=[0.1, 0.15, 0.1, 0.1, 0.1])
        >>> conformal_model_cc.calibrate(cal_dataset=val_data)
        >>>
        >>> # Use APS instead of the default threshold score (adapts set
        >>> # size to how confident the model is on each individual input)
        >>> conformal_model_aps = BaseConformal(
        ...     model, alpha=0.1, score_type="aps", random_state=0)
        >>> conformal_model_aps.calibrate(cal_dataset=val_data)
        >>>
        >>> # Use Papadopoulos, Vovk, and Gammerman (2007)'s own margin
        >>> # score instead of the default threshold (LABEL) score
        >>> conformal_model_margin = BaseConformal(
        ...     model, alpha=0.1, score_type="margin")
        >>> conformal_model_margin.calibrate(cal_dataset=val_data)
    """

    def __init__(
        self,
        model: BaseModel,
        alpha: Union[float, np.ndarray],
        score_type: str = "threshold",
        random_state: int | None = None,
        debug: bool = False,
        raps_lambda: float = 0.1,
        raps_kreg: int = 1,
        saps_lambda: float = 0.1,
        **kwargs,
    ) -> None:
        super().__init__(model, **kwargs)

        if model.mode != "multiclass":
            raise NotImplementedError(
                "BaseConformal only supports multiclass classification"
            )
        if score_type not in SUPPORTED_SCORE_TYPES:
            raise ValueError(
                f"Unknown score_type: {score_type!r}. Supported: "
                f"{SUPPORTED_SCORE_TYPES}."
            )

        self.mode = self.model.mode

        # Freeze model parameters
        for param in model.parameters():
            param.requires_grad = False
        self.model.eval()

        self.device = model.device
        self.debug = debug
        self.score_type = score_type
        self.raps_lambda = raps_lambda
        self.raps_kreg = raps_kreg
        self.saps_lambda = saps_lambda
        self.rng = np.random.default_rng(random_state)

        # Store alpha
        if not isinstance(alpha, float):
            alpha = np.asarray(alpha)
        self.alpha = alpha

        # Will be set during calibration
        self.t = None

    def _compute_nc_scores(
        self, y_prob: np.ndarray, y_true: np.ndarray
    ) -> np.ndarray:
        """Compute non-conformity scores from predictions and true labels.

        Args:
            y_prob: Predicted probabilities of shape (N, K)
            y_true: True class labels of shape (N,)

        Returns:
            Non-conformity scores of shape (N,) — higher means less conforming.
        """
        return true_class_nc_scores(
            y_prob,
            y_true,
            score_type=self.score_type,
            rng=self.rng,
            raps_lambda=self.raps_lambda,
            raps_kreg=self.raps_kreg,
            saps_lambda=self.saps_lambda,
        )

    def calibrate(self, cal_dataset: IterableDataset):
        """Calibrate the thresholds for prediction set construction.

        Args:
            cal_dataset: Calibration set (held-out validation data)
        """
        # Get predictions and true labels
        cal_dataset_dict = prepare_numpy_dataset(
            self.model,
            cal_dataset,
            ["y_prob", "y_true"],
            debug=self.debug,
        )

        y_prob = cal_dataset_dict["y_prob"]
        y_true = cal_dataset_dict["y_true"]
        N, K = y_prob.shape

        # Compute non-conformity scores (higher = less conforming)
        nc_scores = self._compute_nc_scores(y_prob, y_true)

        # Compute quantile thresholds (NC threshold: include y if nc <= t)
        if isinstance(self.alpha, float):
            # Marginal coverage: single threshold
            t = _query_quantile(nc_scores, self.alpha)
        else:
            # Class-conditional coverage: one threshold per class
            if len(self.alpha) != K:
                raise ValueError(
                    f"alpha must have length {K} for class-conditional "
                    f"coverage, got {len(self.alpha)}"
                )
            t = []
            for k in range(K):
                mask = y_true == k
                if np.sum(mask) > 0:
                    class_scores = nc_scores[mask]
                    t_k = _query_quantile(class_scores, self.alpha[k])
                else:
                    # No calibration examples for this class: include always
                    print(
                        f"Warning: No calibration examples for class {k}, "
                        "using +inf threshold"
                    )
                    t_k = np.inf
                t.append(t_k)

        self.t = torch.tensor(t, device=self.device)

        if self.debug:
            print(f"Calibrated thresholds: {self.t}")

    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
        """Forward propagation with prediction set construction.

        Returns:
            Dictionary with all results from base model, plus:
                - y_predset: Boolean tensor indicating which classes
                    are in the prediction set
        """
        if self.t is None:
            raise RuntimeError(
                "Model must be calibrated before inference. "
                "Call calibrate() first."
            )

        pred = self.model(**kwargs)

        y_prob = pred["y_prob"].detach().cpu().numpy()
        nc_scores = all_class_nc_scores(
            y_prob,
            score_type=self.score_type,
            rng=self.rng,
            raps_lambda=self.raps_lambda,
            raps_kreg=self.raps_kreg,
            saps_lambda=self.saps_lambda,
        )
        nc_scores = torch.as_tensor(
            nc_scores, device=pred["y_prob"].device, dtype=pred["y_prob"].dtype
        )
        # Include class y if its NC score <= NC threshold self.t
        pred["y_predset"] = nc_scores <= self.t

        return pred


if __name__ == "__main__":
    # Example usage
    from pyhealth.datasets import ISRUCDataset, split_by_patient, get_dataloader
    from pyhealth.models import SparcNet
    from pyhealth.tasks import sleep_staging_isruc_fn

    sleep_ds = ISRUCDataset("/srv/local/data/trash", dev=True).set_task(
        sleep_staging_isruc_fn
    )
    train_data, val_data, test_data = split_by_patient(sleep_ds, [0.6, 0.2, 0.2])

    model = SparcNet(
        dataset=sleep_ds,
        feature_keys=["signal"],
        label_key="label",
        mode="multiclass",
    )

    # Marginal coverage
    conformal_model = BaseConformal(model, alpha=0.1)
    conformal_model.calibrate(cal_dataset=val_data)

    # Evaluate
    from pyhealth.trainer import Trainer, get_metrics_fn

    test_dl = get_dataloader(test_data, batch_size=32, shuffle=False)
    y_true_all, y_prob_all, _, extra_output = Trainer(
        model=conformal_model
    ).inference(test_dl, additional_outputs=["y_predset"])

    print(
        get_metrics_fn(conformal_model.mode)(
            y_true_all,
            y_prob_all,
            metrics=["accuracy", "miscoverage_ps"],
            y_predset=extra_output["y_predset"],
        )
    )

