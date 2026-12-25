"""Kernel density estimators used by KCal.

Part of the KCal implementation (see :mod:`pyhealth.calib.calibration.kcal`):
Lin, Trivedi, and Sun, ICLR 2023, https://arxiv.org/abs/2202.07679.
Based on https://github.com/zlin7/KCal.
"""

import math
from typing import Union

import torch

from pyhealth.calib.utils import LogLoss

_MAX_KERNEL_VALUE = 1.


class RBFKernelMean(torch.nn.Module):
    """Radial basis function kernel ``exp(-||x - x1||^2 / (dim * h))``.

    Args:
        h: Bandwidth.

    Examples:
        >>> import torch
        >>> kern = RBFKernelMean(h=2.0)
        >>> kern(torch.zeros(2, 3)).shape
        torch.Size([2, 2])
        >>> bool(torch.allclose(kern(torch.zeros(2, 3)), torch.ones(2, 2)))
        True
    """

    def __init__(self, h=1.):
        super().__init__()
        self.h = h

    def log_kernel(self, x, x1=None):
        """Logarithm of the kernel, ``-||x - x1||^2 / (dim * h)``.

        Unlike ``log(forward(...))`` it cannot underflow to ``-inf``.
        """
        _, dim = x.shape
        if x1 is None:
            x1 = x
        return torch.pow(torch.cdist(x, x1, 2), 2) / (-dim * self.h)

    def forward(self, x, x1=None):
        return torch.exp(self.log_kernel(x, x1))
    def set_bandwidth(self, h: Union[int, float]):
        """Set the bandwidth"""
        self.h = h
    def get_bandwidth(self):
        return self.h

def KDE_classification(X: torch.Tensor, Y: torch.Tensor, kern:RBFKernelMean=None, X_pred: torch.Tensor=None,
                       weights: Union[torch.Tensor, float, int]=1., min_eps:float=1e-10, drop_max:bool=False):
    """KDE classifier.
    We will be using X and Y to estimate the density for each of the K classes.
    kern is the kernel. X_pred is the data to predict.

    Args:
        X (torch.Tensor): Data of shape (N, d)
        Y (torch.Tensor): One-hot label of shape (N, K)
        kern (RBFKernelMean, optional): kernel.
            Defaults to None (a RBFKernelMean of bandwidth=1).
        X_pred (torch.Tensor, optional): Data to predict.
            Defaults to None, which means we will perform leave-one-out prediction.
        weights (Union[torch.Tensor, float, int], optional): Weights on each data in X.
            Defaults to 1.
        drop_max (bool, optional): Whether to ignore x where K(x_0, x) = 1.
            This typically means x is just x_0.
            Defaults to False.
            If you know there are overlap between X and X_pred, you could
            set this to True for convenience.
            Note that if X_pred=None (LOO) this is automatically set to True.

    Returns:
        torch.Tensor: Probability predictions for X_pred.

    Examples:
        >>> import torch
        >>> X = torch.tensor([[0.0], [0.1], [5.0], [5.1]])
        >>> Y = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
        >>> pred = KDE_classification(X, Y, X_pred=torch.tensor([[0.05]]))
        >>> int(pred.argmax(dim=1)[0])
        0
    """
    if kern is None:
        kern = RBFKernelMean(h=1.)
    #Y is a one-hot representation
    if X_pred is None:
        log_kijs = kern.log_kernel(X, X)
        drop_max = True
    else:
        if len(X_pred.shape) == 1:
            X_pred = X_pred.unsqueeze(0)
        log_kijs = kern.log_kernel(X_pred, X)
    if drop_max:
        log_kijs = torch.where(
            log_kijs < math.log(_MAX_KERNEL_VALUE - min_eps),
            log_kijs,
            torch.full((), -math.inf, device=log_kijs.device, dtype=log_kijs.dtype),
        )
    if isinstance(weights, torch.Tensor):
        log_kijs = log_kijs + torch.log(weights)  # log_kijs[:, j] += log weights[j]
    # A scalar weight multiplies every kernel value by the same constant, which
    # normalization removes.
    # Normalizing in log space keeps every row a distribution even when all kernel
    # values are far below the float range; a row with nothing left (every support
    # point dropped) has no estimate and stays zero.
    kijs = torch.softmax(log_kijs, dim=1)
    kijs = torch.nan_to_num(kijs, nan=0.0)
    pred = torch.matmul(kijs, Y)
    return pred

def batched_KDE_classification(X: torch.Tensor, Y: torch.Tensor, kern=None, X_pred: torch.Tensor=None,
                       weights: Union[torch.Tensor, float, int]=1., min_eps=1e-10):
    pred = []
    batch_size=32
    drop_max = False
    if X_pred is None:
        drop_max = True
        X_pred = X
    with torch.no_grad():
        for st in range(0, len(X_pred), batch_size):
            ed = min(len(X_pred), st+batch_size)
            pred.append(KDE_classification(
                X, Y, kern, X_pred[st:ed], weights, min_eps=min_eps, drop_max=drop_max))
        return torch.concat(pred)

class KDECrossEntropyLoss(torch.nn.Module):
    reduction: str
    def __init__(self, ignore_index: int = -100,
                 reduction: str = 'mean', h: float = 1.0, nclass=None) -> None:
        super(KDECrossEntropyLoss, self).__init__()
        self.ignore_index = ignore_index
        self.reduction = reduction
        self.kern = RBFKernelMean(h=h)
        self.log_loss = LogLoss(reduction=reduction)
        self.nclass = nclass

    def forward(self, input: dict, target: torch.Tensor, eval_only=False) -> torch.Tensor:
        weights = input['weights'] if 'weights' in input else 1.
        nclass = self.nclass or max(input['supp_target'].max(), target.max()).item() + 1
        supp_Y = torch.nn.functional.one_hot(input['supp_target'], nclass).float()
        if eval_only:
            pred = batched_KDE_classification(
                input['supp_embed'], supp_Y, self.kern, weights=weights, X_pred=input['pred_embed'])
        else:
            pred = KDE_classification(
                input['supp_embed'], supp_Y, self.kern, weights=weights, X_pred=input['pred_embed'])
        ret = {}
        ret['loss'] = self.log_loss(pred, target)
        ret['extra_output'] = {"prediction": pred}
        return ret
