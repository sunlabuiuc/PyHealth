"""Monte Carlo dropout prediction sets: a baseline without a coverage guarantee.

Gal and Ghahramani, "Dropout as a Bayesian Approximation: Representing Model
Uncertainty in Deep Learning", ICML 2016, https://arxiv.org/abs/1506.02142. The
predictive probabilities are the average over ``passes`` forward passes with
dropout left on (their Eq. 6); the set holds the most probable classes until
their probability reaches ``1 - alpha``. Nothing is calibrated, so coverage is not
guaranteed.

The paper's result is for networks *trained with dropout*. For a model without
dropout, ``head="last"`` follows the paper's set-up for convolutional networks
(their Section 5.2: dropout before the last fully connected layer): the model is
kept as it is, a new last layer with dropout is trained on its features, and the
passes sample that layer only.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch
from torch import nn

from pyhealth.calib.base_classes import SetPredictor
from pyhealth.datasets import get_dataloader

__all__ = ["MCDropout", "dropout_modules", "dropout_on", "top_probability_sets"]


def dropout_modules(model: nn.Module) -> list[nn.Module]:
    """The modules of ``model`` that drop units, with a positive rate, when in training mode.

    Args:
        model: Any module.

    Returns:
        Dropout layers, multi-layer recurrent and attention modules with a dropout
        rate, and layers with a ``drop_rate`` of their own (they call
        ``F.dropout``). Batch norm is never among them.

    Examples:
        >>> net = nn.Sequential(nn.Linear(2, 2), nn.Dropout(0.5), nn.Dropout(0.0))
        >>> len(dropout_modules(net))
        1
    """
    found = []
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            continue
        if isinstance(module, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)):
            rate = module.p
        elif isinstance(module, nn.RNNBase):
            rate = module.dropout if module.num_layers > 1 else 0.0  # applied between layers only
        elif isinstance(module, nn.MultiheadAttention):
            rate = module.dropout
        else:
            rate = getattr(module, "drop_rate", 0.0)
        if isinstance(rate, (int, float)) and rate > 0:
            found.append(module)
    return found


@contextmanager
def dropout_on(modules):
    """Put exactly ``modules`` in training mode; everything else, batch norm included, stays as it is.

    Args:
        modules: The modules returned by :func:`dropout_modules`.

    Examples:
        >>> drop = nn.Dropout(0.5).eval()
        >>> with dropout_on([drop]):
        ...     drop.training
        True
        >>> drop.training
        False
    """
    states = [module.training for module in modules]
    for module in modules:
        module.training = True
    try:
        yield
    finally:
        for module, state in zip(modules, states):
            module.training = state


def top_probability_sets(probs: torch.Tensor, alpha: float) -> torch.Tensor:
    """The smallest sets of most probable classes holding at least ``1 - alpha`` probability.

    Args:
        probs: Probabilities, shape ``(n, classes)``.
        alpha: One minus the probability the set must reach.

    Returns:
        A boolean tensor of the same shape.

    Examples:
        >>> top_probability_sets(torch.tensor([[0.7, 0.2, 0.1]]), 0.2).tolist()
        [[True, True, False]]
    """
    order = probs.argsort(dim=-1, descending=True, stable=True)
    ranked = probs.gather(-1, order)
    keep = (ranked.cumsum(-1) - ranked) < 1.0 - alpha - 1e-9
    return torch.zeros_like(keep).scatter(-1, order, keep)


@contextmanager
def seeded(seed, device):
    """A private random state, so the passes do not depend on or disturb the global one.

    Examples:
        >>> with seeded(0, "cpu"):
        ...     first = torch.rand(2)
        >>> with seeded(0, "cpu"):
        ...     second = torch.rand(2)
        >>> torch.equal(first, second)
        True
    """
    device = torch.device(device)
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        if seed is not None:
            torch.manual_seed(seed)
        yield


class MCDropout(SetPredictor):
    """Prediction sets from Monte Carlo dropout (no coverage guarantee).

    Args:
        model: A trained multiclass or binary model.
        alpha: The set must hold at least ``1 - alpha`` averaged probability.
        passes: Stochastic forward passes to average.
        head: ``"full"`` uses the model's own dropout, ``"last"`` trains a new last
            layer with dropout on the model's features (it needs :meth:`fit`);
            ``"auto"`` (default) is ``"full"`` when the model has active dropout.
        head_dropout: Dropout rate of the new last layer (0.5 in the paper).
        head_epochs: Training epochs of the new last layer.
        head_lr: Its Adam learning rate.
        random_state: Seed of the passes and of the last layer's training.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.models import RNN
        >>> samples = [{"patient_id": str(i), "codes": ["a", "b"], "label": i % 3} for i in range(9)]
        >>> data = create_sample_dataset(samples, {"codes": "sequence"}, {"label": "multiclass"}, in_memory=True)
        >>> predictor = MCDropout(RNN(data), alpha=0.1, passes=5, random_state=0)
        >>> predictor.head_mode
        'full'
        >>> batch = next(iter(get_dataloader(data, batch_size=3)))
        >>> predictor.eval()(**batch)["y_predset"].shape
        torch.Size([3, 3])
    """

    def __init__(self, model, alpha: float = 0.1, passes: int = 50, head: str = "auto", head_dropout: float = 0.5,
                 head_epochs: int = 20, head_lr: float = 1e-3, random_state: int | None = None, **kwargs) -> None:
        super().__init__(model, **kwargs)
        if self.mode not in ("multiclass", "binary"):
            raise NotImplementedError("MCDropout builds sets for binary and multiclass models")
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating)) or not 0.0 < float(alpha) < 1.0:
            raise ValueError(f"alpha must be a float in (0, 1), got {alpha!r}")
        if head not in ("auto", "full", "last"):
            raise ValueError("head must be 'auto', 'full' or 'last'")
        if passes < 2:
            raise ValueError("passes must be at least 2")
        self.base = model
        self.base.eval()
        self.dropouts = dropout_modules(self.base)
        if head == "full" and not self.dropouts:
            raise ValueError("this model has no active dropout; use head='last'")
        self.head_mode = head if head != "auto" else ("full" if self.dropouts else "last")
        self.needs_fit = self.head_mode == "last"
        self.alpha, self.passes, self.random_state = float(alpha), int(passes), random_state
        self.head_dropout, self.head_epochs, self.head_lr = head_dropout, head_epochs, head_lr
        self.head = None
        self.device = getattr(model, "device", "cpu")
        self._batch = 0

    def train(self, mode: bool = True):
        """Entering evaluation mode restarts the seeds, so passes over the same batches repeat."""
        super().train(mode)
        if not mode:
            self._batch = 0
        return self

    def _features(self, batch):
        return self.base(**batch, embed=True)["embed"]

    def fit(self, train_dataset):
        """Train the new last layer (``head="last"`` only) on the model's features of the training split."""
        if not self.needs_fit:
            return
        label_key = self.base.label_keys[0]
        features, labels = [], []
        with torch.no_grad():
            for batch in get_dataloader(train_dataset, batch_size=64, shuffle=False):
                features.append(self._features(batch).cpu())
                labels.append(batch[label_key].reshape(-1).long().cpu())
        features, labels = torch.cat(features).float(), torch.cat(labels)
        classes = 2 if self.mode == "binary" else int(self.base.dataset.output_processors[label_key].size())
        with seeded(self.random_state, self.device), torch.enable_grad():
            head = nn.Sequential(nn.Dropout(self.head_dropout), nn.Linear(features.shape[1], classes)).to(self.device)
            optimizer = torch.optim.Adam(head.parameters(), lr=self.head_lr)
            head.train()
            for _ in range(self.head_epochs):
                for rows in torch.randperm(len(features)).split(256):
                    optimizer.zero_grad()
                    loss = nn.functional.cross_entropy(head(features[rows].to(self.device)), labels[rows].to(self.device))
                    loss.backward()
                    optimizer.step()
        self.head = head

    def calibrate(self, cal_dataset):
        """Nothing is calibrated: the baseline uses the averaged probabilities as they are."""

    def sample_probabilities(self, **kwargs) -> torch.Tensor:
        """Probabilities of every pass, shape ``(passes, n, classes)`` (two columns for binary models)."""
        seed = None if self.random_state is None else self.random_state * 100003 + self._batch
        self._batch += 1
        with torch.no_grad(), seeded(seed, self.device):
            if self.head_mode == "last":
                if self.head is None:
                    raise RuntimeError("call fit(train_dataset) first: head='last' trains a new last layer")
                features = self._features(kwargs).float()
                self.head.train()
                return torch.stack([torch.softmax(self.head(features), dim=-1) for _ in range(self.passes)])
            with dropout_on(self.dropouts):
                return torch.stack([self.model(**kwargs)["y_prob"] for _ in range(self.passes)])

    def _predict(self, **kwargs) -> dict[str, torch.Tensor]:
        probs = self.sample_probabilities(**kwargs).mean(0)
        out = {"y_prob": probs, "y_predset": top_probability_sets(probs, self.alpha)}
        label_key = self.base.label_keys[0]
        if label_key in kwargs:
            labels = kwargs[label_key].to(probs.device)
            out["y_true"] = labels.reshape(-1).long() if self.mode == "binary" else labels
            # negative log likelihood of the averaged probabilities; Trainer.inference needs a loss
            picked = probs.gather(1, labels.reshape(-1, 1).long())
            out["loss"] = -picked.clamp_min(1e-12).log().mean()
        if self.mode == "binary":
            out["_binary_outputs"] = {"y_prob": probs[:, 1:]}
            if label_key in kwargs:
                out["_binary_outputs"]["y_true"] = kwargs[label_key].to(probs.device)
        return out
