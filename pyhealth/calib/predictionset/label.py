"""
LABEL: Least ambiguous set-valued classifiers with bounded error levels.

Paper:

    Sadinle, Mauricio, Jing Lei, and Larry Wasserman.
    "Least ambiguous set-valued classifiers with bounded error levels."
    Journal of the American Statistical Association 114, no. 525 (2019): 223-234.

"""

import numpy as np
import torch
from torch.utils.data import Subset

from pyhealth.calib.base_classes import SetPredictor
from pyhealth.calib.predictionset.base_conformal import _query_quantile
from pyhealth.calib.predictionset.scores import (
    SUPPORTED_SCORE_TYPES,
    all_class_nc_scores,
    true_class_nc_scores,
)
from pyhealth.calib.utils import check_class_alpha, normalize_alpha, prepare_numpy_dataset
from pyhealth.models import BaseModel

__all__ = ["LABEL"]


class LABEL(SetPredictor):
    """LABEL: Least ambiguous set-valued classifiers with bounded error levels.

    This is a prediction-set constructor for binary and multiclass classification problems.
    It controls either :math:`\\mathbb{P}\\{Y \\not \\in C(X) | Y=k\\}\\leq \\alpha_k`
    (when ``alpha`` is an array), or :math:`\\mathbb{P}\\{Y \\not \\in C(X)\\}\\leq \\alpha` (when ``alpha`` is a float).
    Here, :math:`C(X)` denotes the final prediction set.
    This is essentially a split conformal prediction method using the predicted scores.

    Paper:

        Sadinle, Mauricio, Jing Lei, and Larry Wasserman.
        "Least ambiguous set-valued classifiers with bounded error levels."
        Journal of the American Statistical Association 114, no. 525 (2019): 223-234.


    :param model: A trained base model.
    :type model: BaseModel
    :param alpha: Target mis-coverage rate(s).
    :type alpha: float | np.ndarray
    :param score_type: Nonconformity score to use: "threshold" (default,
        the LAC score from Sadinle, Lei, and Wasserman 2019, NC score
        = 1 - p(true class)), "aps" (Adaptive Prediction Sets, Romano,
        Sesia, and Candes 2020), "raps" (Regularized Adaptive
        Prediction Sets, Angelopoulos et al. 2021), "saps" (Sorted
        Adaptive Prediction Sets, Huang et al. 2024), "topk" (top-k sets,
        Angelopoulos et al. 2021), or "margin" (Papadopoulos, Vovk, and
        Gammerman 2007). See
        :mod:`pyhealth.calib.predictionset.scores` for the exact formulas.
    :type score_type: str
    :param random_state: Optional int seed for the RNG used by
        score_type="aps", "raps", "saps" and "topk".
        Ignored for score_type="threshold" and "margin".
    :type random_state: int | None
    :param raps_lambda: Penalty weight for score_type="raps"
        (Angelopoulos et al. 2021); default 0.1. Ignored for other score
        types.
    :type raps_lambda: float
    :param raps_kreg: Ranks above k_reg are penalized for
        score_type="raps"; default 1. Ignored for other score types.
    :type raps_kreg: int
    :param saps_lambda: Ranking-weight hyperparameter for
        score_type="saps" (Huang et al. 2024); default 0.1. Ignored for
        other score types.
    :type saps_lambda: float

    Examples:
        >>> from pyhealth.datasets import ISRUCDataset, split_by_patient, get_dataloader
        >>> from pyhealth.models import SparcNet
        >>> from pyhealth.tasks import sleep_staging_isruc_fn
        >>> from pyhealth.calib.predictionset import LABEL
        >>> sleep_ds = ISRUCDataset("/srv/scratch1/data/ISRUC-I").set_task(sleep_staging_isruc_fn)
        >>> train_data, val_data, test_data = split_by_patient(sleep_ds, [0.6, 0.2, 0.2])
        >>> model = SparcNet(dataset=sleep_ds, feature_keys=["signal"],
        ...     label_key="label", mode="multiclass")
        >>> # ... Train the model here ...
        >>> # Calibrate the set classifier, with different class-specific mis-coverage rates
        >>> cal_model = LABEL(model, [0.15, 0.3, 0.15, 0.15, 0.15])
        >>> # Note that we used the test set here because ISRUCDataset has relatively few
        >>> # patients, and calibration set should be different from the validation set
        >>> # if the latter is used to pick checkpoint. In general, the calibration set
        >>> # should be something exchangeable with the test set. Please refer to the paper.
        >>> cal_model.calibrate(cal_dataset=test_data)
        >>> # Evaluate
        >>> from pyhealth.trainer import Trainer, get_metrics_fn
        >>> test_dl = get_dataloader(test_data, batch_size=32, shuffle=False)
        >>> y_true_all, y_prob_all, _, extra_output = Trainer(model=cal_model).inference(test_dl, additional_outputs=['y_predset'])
        >>> print(get_metrics_fn(cal_model.mode)(
        ... y_true_all, y_prob_all, metrics=['accuracy', 'miscoverage_ps'],
        ... y_predset=extra_output['y_predset'])
        ... )
        {'accuracy': 0.709843241966832, 'miscoverage_ps': array([0.1499847 , 0.29997638, 0.14993964, 0.14994704, 0.14999252])}
        >>>
        >>> # Use APS instead of the default threshold score
        >>> cal_model_aps = LABEL(model, 0.15, score_type="aps", random_state=0)
        >>> cal_model_aps.calibrate(cal_dataset=test_data)
    """

    def __init__(
        self,
        model: BaseModel,
        alpha: float | np.ndarray,
        score_type: str = "threshold",
        random_state: int | None = None,
        debug=False,
        raps_lambda: float = 0.1,
        raps_kreg: int = 1,
        saps_lambda: float = 0.1,
        **kwargs,
    ) -> None:
        alpha = normalize_alpha(alpha)  # refuse a bad level before the model is touched
        super().__init__(model, **kwargs)
        if self.model.mode != "multiclass":
            raise NotImplementedError()
        if score_type not in SUPPORTED_SCORE_TYPES:
            raise ValueError(
                f"Unknown score_type: {score_type!r}. Supported: "
                f"{SUPPORTED_SCORE_TYPES}."
            )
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

        self.alpha = alpha

        self.t = None

    def calibrate(self, cal_dataset: Subset):
        """Calibrate the thresholds used to construct the prediction set.

        :param cal_dataset: Calibration set.
        :type cal_dataset: Subset
        """
        cal_dataset = prepare_numpy_dataset(
            self.model, cal_dataset, ["y_prob", "y_true"], debug=self.debug
        )
        y_prob = cal_dataset["y_prob"]
        y_true = cal_dataset["y_true"]

        _, K = cal_dataset["y_prob"].shape
        check_class_alpha(self.alpha, K)
        # NC scores: higher = less conforming
        nc_scores = true_class_nc_scores(
            y_prob,
            y_true,
            score_type=self.score_type,
            rng=self.rng,
            raps_lambda=self.raps_lambda,
            raps_kreg=self.raps_kreg,
            saps_lambda=self.saps_lambda,
        )
        if isinstance(self.alpha, float):
            t = _query_quantile(nc_scores, self.alpha)
        else:
            t = [
                _query_quantile(nc_scores[y_true == k], self.alpha[k])
                for k in range(K)
            ]
        self.t = torch.tensor(t, device=self.device)

    def _predict(self, **kwargs) -> dict[str, torch.Tensor]:
        """Forward propagation (just like the original model).

        :return: A dictionary with all results from the base model, with the following updates:

                    y_predset: a bool tensor representing the prediction for each class.
        :rtype: dict[str, torch.Tensor]
        """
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
        # Include class y if its NC score <= NC threshold
        pred["y_predset"] = nc_scores <= self.t
        return pred

if __name__ == "__main__":  # pragma: no cover

    from pyhealth.datasets import ISRUCDataset, split_by_patient, get_dataloader
    from pyhealth.models import SparcNet
    from pyhealth.tasks import sleep_staging_isruc_fn
    from pyhealth.calib.predictionset import LABEL

    sleep_ds = ISRUCDataset("/srv/local/data/trash", dev=True).set_task(
        sleep_staging_isruc_fn
    )
    train_data, val_data, test_data = split_by_patient(sleep_ds, [0.6, 0.2, 0.2])
    model = SparcNet(
        dataset=sleep_ds, feature_keys=["signal"], label_key="label", mode="multiclass"
    )
    # ... Train the model here ...
    # Calibrate the set classifier, with different class-specific mis-coverage rates
    cal_model = LABEL(model, [0.15, 0.3, 0.15, 0.15, 0.15])
    # Note that I used the test set here because ISRUCDataset has relatively few
    # patients, and calibration set should be different from the validation set
    # if the latter is used to pick checkpoint. In general, the calibration set
    # should be something exchangeable with the test set. Please refer to the paper.
    cal_model.calibrate(cal_dataset=test_data)
    # Evaluate
    from pyhealth.trainer import Trainer, get_metrics_fn

    test_dl = get_dataloader(test_data, batch_size=32, shuffle=False)
    y_true_all, y_prob_all, _, extra_output = Trainer(model=cal_model).inference(
        test_dl, additional_outputs=["y_predset"]
    )
    print(
        get_metrics_fn(cal_model.mode)(
            y_true_all,
            y_prob_all,
            metrics=["accuracy", "miscoverage_ps"],
            y_predset=extra_output["y_predset"],
        )
    )

