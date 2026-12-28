"""
Dirichlet Calibration.

Implementation based on https://github.com/dirichletcal/dirichlet_python
"""

from typing import Dict

import torch
import torch.nn.functional as F
from torch import optim
from torch.utils.data import Subset

from pyhealth.calib.base_classes import PostHocCalibrator
from pyhealth.calib.utils import prepare_numpy_dataset
from pyhealth.models import BaseModel


def _get_identity_weights(n_classes, method="Full"):
    raw_weights = None
    if (method is None) or (method == "Full"):
        raw_weights = torch.zeros((n_classes, n_classes + 1)) + torch.hstack(
            [torch.eye(n_classes), torch.zeros((n_classes, 1))]
        )
    else:
        raise NotImplementedError
    return raw_weights.ravel()


def _get_weights(params, k):
    """Reshape the flat parameters into the (k, k + 1) matrix [W | b]."""
    return params.reshape(-1, k + 1)


def _odir_penalty(weights, k, reg_lambda, reg_mu):
    """Off-Diagonal and Intercept Regularisation (ODIR, Kull et al. 2019).

    ``reg_lambda`` weighs the mean squared off-diagonal entry of ``W`` and
    ``reg_mu`` the mean squared intercept. The diagonal of ``W`` is free. The
    penalty is unchanged by relabelling the classes, so it also removes the
    softmax's additive indeterminacy without singling out a reference class.
    """
    matrix = weights[:, :k]
    off_diagonal = matrix - torch.diag(torch.diagonal(matrix))
    intercept = weights[:, k]
    return reg_lambda * (off_diagonal**2).sum() / (k * (k - 1)) + reg_mu * (
        intercept**2
    ).sum() / k


class DirichletCalibration(PostHocCalibrator):
    """Dirichlet Calibration

    Dirichlet calibration maps the predicted probabilities ``q`` to
    ``softmax(W ln q + b)``, fitted on the calibration set by minimising the
    negative log-likelihood plus ODIR regularisation, which penalises the
    off-diagonal entries of ``W`` and the intercepts ``b`` [1]. ``ln q`` is
    ``log_softmax`` of the model's logits, so the calibrated output depends only
    on the model's probabilities and not on the arbitrary additive offset of
    its logits. The result is also unchanged by relabelling the classes.
    This is a calibration method for *multiclass* classification only.

    Paper:

        [1] Kull, Meelis, Miquel Perello Nieto, Markus Kängsepp,
        Telmo Silva Filho, Hao Song, and Peter Flach.
        "Beyond temperature scaling: Obtaining well-calibrated multi-class
        probabilities with dirichlet calibration."
        Advances in neural information processing systems 32 (2019).

    :param model: A trained base model.
    :type model: BaseModel

    Examples:
        >>> from pyhealth.datasets import ISRUCDataset, split_by_patient, get_dataloader
        >>> from pyhealth.models import SparcNet
        >>> from pyhealth.tasks import sleep_staging_isruc_fn
        >>> from pyhealth.calib.calibration import DirichletCalibration
        >>> sleep_ds = ISRUCDataset("/srv/scratch1/data/ISRUC-I").set_task(sleep_staging_isruc_fn)
        >>> train_data, val_data, test_data = split_by_patient(sleep_ds, [0.6, 0.2, 0.2])
        >>> model = SparcNet(dataset=sleep_ds, feature_keys=["signal"],
        ...     label_key="label", mode="multiclass")
        >>> # ... Train the model here ...
        >>> # Calibrate
        >>> cal_model = DirichletCalibration(model)
        >>> cal_model.calibrate(cal_dataset=val_data)
        >>> # Evaluate
        >>> from pyhealth.trainer import Trainer
        >>> test_dl = get_dataloader(test_data, batch_size=32, shuffle=False)
        >>> print(Trainer(model=cal_model, metrics=['cwECEt_adapt', 'accuracy']).evaluate(test_dl))
        {'accuracy': 0.7096615988229524, 'cwECEt_adapt': 0.05336195546573208}
    """

    def __init__(self, model: BaseModel, debug=False, **kwargs) -> None:
        super().__init__(model, **kwargs)
        self.mode = self.model.mode
        for param in model.parameters():
            param.requires_grad = False

        self.model.eval()
        self.device = model.device
        self.debug = debug

        self.num_classes = None

    def _forward(self, logits):
        log_q = torch.log_softmax(logits, dim=1)
        log_q = torch.hstack(
            [log_q, torch.ones((log_q.shape[0], 1), device=log_q.device)]
        )
        weights = _get_weights(self.weights, k=self.num_classes)
        new_logits = torch.matmul(log_q, weights.permute(1, 0))
        return new_logits, weights

    def calibrate(
        self,
        cal_dataset: Subset,
        lr=1.0,
        max_iter=500,
        reg_lambda=1e-3,
        reg_mu=None,
    ):
        """Calibrate the base model using a calibration dataset.

        :param cal_dataset: Calibration set.
        :type cal_dataset: Subset
        :param lr: step scale of the line-searched L-BFGS update, defaults to 1.0
        :type lr: float, optional
        :param max_iter: maximum iterations, defaults to 500
        :type max_iter: int, optional
        :param reg_lambda: ODIR coefficient on the off-diagonal entries of ``W``
            (mean squared entry), defaults to 1e-3
        :type reg_lambda: float, optional
        :param reg_mu: ODIR coefficient on the intercepts (mean squared entry);
            defaults to ``reg_lambda``
        :type reg_mu: float, optional
        :return: None
        :rtype: None
        """

        _cal_data = prepare_numpy_dataset(
            self.model, cal_dataset, ["y_true", "logit"], debug=self.debug
        )
        if self.num_classes is None:
            self.num_classes = _cal_data["logit"].shape[1]
        if self.num_classes < 2:
            raise ValueError("Dirichlet calibration needs at least two classes")
        if reg_mu is None:
            reg_mu = reg_lambda

        self.weights = torch.nn.Parameter(
            _get_identity_weights(self.num_classes).to(self.device),
            requires_grad=True,
        )
        optimizer = optim.LBFGS(
            [self.weights],
            lr=lr,
            max_iter=max_iter,
            line_search_fn="strong_wolfe",
            tolerance_grad=1e-9,
            tolerance_change=1e-12,
        )
        logits = torch.tensor(_cal_data["logit"], dtype=torch.float, device=self.device)
        label = torch.as_tensor(
            _cal_data["y_true"], dtype=torch.long, device=self.device
        ).reshape(-1)

        def _eval():
            optimizer.zero_grad()
            new_logits, weights = self._forward(logits)
            loss = F.cross_entropy(new_logits, label)
            loss = loss + _odir_penalty(
                weights, self.num_classes, reg_lambda, reg_mu
            )
            loss.backward()
            return loss

        self.train()
        optimizer.step(_eval)
        self.eval()

        if not torch.isfinite(self.weights).all():
            raise RuntimeError(
                "Dirichlet calibration produced non-finite parameters. Check the "
                "calibration logits for NaN or infinite values"
            )

    def forward(self, **kwargs) -> Dict[str, torch.Tensor]:
        """Forward propagation (just like the original model).

        :param **kwargs: Additional arguments to the base model.

        :return:  A dictionary with all results from the base model, with the following modified:

            ``y_prob``: calibrated predicted probabilities.
            ``loss``: Cross entropy loss with the new y_prob.
            ``logit``: temperature-scaled logits.
        :rtype: Dict[str, torch.Tensor]
        """
        ret = self.model(**kwargs)
        ret["logit"] = self._forward(ret["logit"])[0]
        ret["y_prob"] = self.model.label_processor.activation(ret["logit"])
        criterion = self.model.label_processor.loss
        ret["loss"] = criterion(ret["logit"], ret["y_true"])
        return ret


if __name__ == "__main__":
    from pyhealth.calib.calibration import DirichletCalibration
    from pyhealth.datasets import (ISRUCDataset, get_dataloader,
                                   split_by_patient)
    from pyhealth.models import SparcNet
    from pyhealth.tasks import sleep_staging_isruc_fn

    sleep_ds = ISRUCDataset(
        root="/srv/local/data/trash/",
        dev=True,
    ).set_task(sleep_staging_isruc_fn)
    train_data, val_data, test_data = split_by_patient(sleep_ds, [0.6, 0.2, 0.2])
    model = SparcNet(
        dataset=sleep_ds, feature_keys=["signal"], label_key="label", mode="multiclass"
    )
    # ... Train the model here ...
    # Calibrate
    cal_model = DirichletCalibration(model)
    cal_model.calibrate(cal_dataset=val_data)
    # Evaluate
    from pyhealth.trainer import Trainer

    test_dl = get_dataloader(test_data, batch_size=32, shuffle=False)
    print(
        Trainer(model=cal_model, metrics=["cwECEt_adapt", "accuracy"]).evaluate(test_dl)
    )
