"""Outlier scores computed from a trained classifier's outputs. Larger means stranger.

Every score is a standard one-class or out-of-distribution score, fitted without the calibration or test data.
Conformal calibration (see :mod:`pyhealth.calib.outlier.conformal`) turns any of them into p-values; none needs to
be a probability.

A binary model's single-column ``y_prob`` is read as the two classes ``[1 - p, p]``.

* ``"msp"``: ``1 - max_k p_k``, the maximum softmax probability baseline.
  Hendrycks and Gimpel, "A baseline for detecting misclassified and out-of-distribution examples in neural
  networks", ICLR 2017.
* ``"entropy"``: the entropy of the predicted class distribution.
* ``"energy"``: ``-logsumexp(logits)``, the free energy. Liu, Wang, Owens and Li, "Energy-based out-of-distribution
  detection", NeurIPS 2020. Needs the classifier's ``logit`` output with one column per class. A binary model with a
  single logit is rejected: that logit does not determine the energy (adding a constant to both class logits changes
  the energy and not the probabilities).
* ``"mahalanobis"``: the smallest Mahalanobis distance of the embedding to a class mean, with one covariance shared
  by the classes, fitted on the training embeddings (no input preprocessing and no feature ensemble: the simple form
  of Lee, Lee, Lee and Shin, "A simple unified framework for detecting out-of-distribution samples and adversarial
  attacks", NeurIPS 2018). Needs ``embed`` and, for fitting, the training labels.
* ``"knn"``: the distance from the L2-normalised embedding to its k-th nearest neighbour among the (L2-normalised)
  training embeddings. Sun, Ming, Zhu and Li, "Out-of-distribution detection with deep nearest neighbors", ICML 2022.
  Needs ``embed``; a random bank of at most ``max_bank`` training embeddings is used.
"""

from __future__ import annotations

import numpy as np

__all__ = ["SCORES", "OutlierScorer", "make_scorer"]


def _need(outputs, key, score):
    if key not in outputs or outputs[key] is None:
        raise ValueError(f"the {score!r} score needs the model output {key!r}")
    return np.asarray(outputs[key], dtype=np.float64)


def _class_probabilities(outputs, score):
    """``y_prob`` with one column per class; a binary model returns only the positive class."""
    p = _need(outputs, "y_prob", score)
    if p.ndim == 1:
        p = p[:, None]
    if p.shape[1] == 1:
        p = np.concatenate([1.0 - p, p], axis=1)
    return p


def _flat(z):
    """One row per sample; unlike ``reshape(len(z), -1)`` it also takes zero samples."""
    return z.reshape(len(z), int(np.prod(z.shape[1:])))


class OutlierScorer:
    """Base class: ``fit`` on the training outputs, ``score`` any outputs. Larger is stranger.

    Examples:
        >>> class Norm(OutlierScorer):
        ...     def score(self, outputs):
        ...         return np.linalg.norm(outputs["embed"], axis=1)
        >>> Norm().fit({}).score({"embed": np.array([[3.0, 4.0]])}).tolist()
        [5.0]
    """

    name = ""
    needs: tuple = ()
    needs_train: tuple = ()

    def fit(self, train):
        return self

    def score(self, outputs):
        raise NotImplementedError


class MSP(OutlierScorer):
    """One minus the maximum softmax probability (Hendrycks and Gimpel, 2017).

    Examples:
        >>> MSP().score({"y_prob": np.array([[0.75, 0.25]])}).tolist()
        [0.25]
    """

    name, needs = "msp", ("y_prob",)

    def score(self, outputs):
        return 1.0 - _class_probabilities(outputs, self.name).max(axis=1)


class Entropy(OutlierScorer):
    """Entropy of the predicted distribution.

    Examples:
        >>> round(float(Entropy().score({"y_prob": np.array([[0.5, 0.5]])})[0]), 4)
        0.6931
    """

    name, needs = "entropy", ("y_prob",)

    def score(self, outputs):
        p = np.clip(_class_probabilities(outputs, self.name), 1e-12, 1.0)
        return -(p * np.log(p)).sum(axis=1)


class Energy(OutlierScorer):
    """Negative log-sum-exp of the logits (Liu et al., NeurIPS 2020).

    Needs at least two logits per sample; binary models with a single logit are not supported.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.calib.outlier.scores import Energy
        >>> scores = Energy().score({"logit": np.array([[10.0, 0.0], [0.0, 0.0]])})
        >>> bool(scores[0] < scores[1])
        True
    """

    name, needs = "energy", ("logit",)

    def score(self, outputs):
        z = _need(outputs, "logit", self.name)
        if z.ndim != 2 or z.shape[1] < 2:
            raise ValueError(f"the 'energy' score needs one logit per class (at least two), got shape {z.shape}; "
                             "a binary model's single logit does not determine the energy")
        top = z.max(axis=1, keepdims=True)
        return -(top[:, 0] + np.log(np.exp(z - top).sum(axis=1)))


class Mahalanobis(OutlierScorer):
    """Distance to the closest class mean under a shared covariance (Lee et al., NeurIPS 2018).

    Examples:
        >>> import numpy as np
        >>> from pyhealth.calib.outlier.scores import Mahalanobis
        >>> train = {"embed": np.array([[0.0, 0.0], [0.1, 0.0], [1.0, 1.0], [1.1, 1.0]]), "y_true": np.array([0, 0, 1, 1])}
        >>> scores = Mahalanobis().fit(train).score({"embed": np.array([[0.05, 0.0], [5.0, -5.0]])})
        >>> bool(scores[0] < scores[1])
        True
    """

    name, needs, needs_train = "mahalanobis", ("embed",), ("embed", "y_true")

    def __init__(self, ridge=1e-3):
        if ridge < 0:
            raise ValueError("ridge must be non-negative")
        self.ridge = float(ridge)
        self.means = self.precision = None

    def fit(self, train):
        z = _need(train, "embed", self.name)
        z = z.reshape(len(z), -1)
        labels = _need(train, "y_true", self.name).reshape(-1).astype(int)
        classes = np.unique(labels)
        self.means = np.stack([z[labels == c].mean(axis=0) for c in classes])
        centred = z - self.means[np.searchsorted(classes, labels)]
        cov = centred.T @ centred / max(len(z) - 1, 1)
        cov += self.ridge * np.trace(cov) / len(cov) * np.eye(len(cov))
        self.precision = np.linalg.pinv(cov)
        return self

    def score(self, outputs):
        if self.means is None:
            raise RuntimeError("the 'mahalanobis' score must be fitted on the training outputs first")
        z = _need(outputs, "embed", self.name)
        z = _flat(z)
        best = np.full(len(z), np.inf)
        for mean in self.means:
            d = z - mean
            best = np.minimum(best, np.einsum("ij,jk,ik->i", d, self.precision, d))
        return best


class KNN(OutlierScorer):
    """Distance to the k-th nearest training embedding (Sun et al., ICML 2022).

    Examples:
        >>> import numpy as np
        >>> from pyhealth.calib.outlier.scores import KNN
        >>> scorer = KNN(k=1).fit({"embed": np.array([[1.0, 0.0], [0.9, 0.1]])})
        >>> scores = scorer.score({"embed": np.array([[1.0, 0.0], [0.0, 1.0]])})
        >>> bool(scores[0] < scores[1])
        True
    """

    name, needs, needs_train = "knn", ("embed",), ("embed",)

    def __init__(self, k=50, max_bank=20000, seed=0, chunk=1024):
        if int(k) < 1 or int(max_bank) < 1:
            raise ValueError("k and max_bank must be at least 1")
        self.k, self.max_bank, self.seed, self.chunk = int(k), int(max_bank), int(seed), int(chunk)
        self.bank = None

    @staticmethod
    def _unit(z):
        z = _flat(z)
        return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)

    def fit(self, train):
        bank = self._unit(_need(train, "embed", self.name))
        if len(bank) > self.max_bank:
            rows = np.random.default_rng(self.seed).choice(len(bank), self.max_bank, replace=False)
            bank = bank[np.sort(rows)]
        self.bank = bank
        return self

    def score(self, outputs):
        import torch

        if self.bank is None:
            raise RuntimeError("the 'knn' score must be fitted on the training outputs first")
        z = torch.as_tensor(self._unit(_need(outputs, "embed", self.name)), dtype=torch.float32)
        bank = torch.as_tensor(self.bank, dtype=torch.float32)
        k = min(self.k, len(bank))
        out = []
        for start in range(0, len(z), self.chunk):
            d = torch.cdist(z[start : start + self.chunk], bank)
            out.append(d.kthvalue(k, dim=1).values)
        return torch.cat(out).numpy().astype(np.float64) if out else np.zeros(0)


SCORES = {"msp": MSP, "entropy": Entropy, "energy": Energy, "mahalanobis": Mahalanobis, "knn": KNN}


def make_scorer(name, **params):
    """Build a scorer by name.

    Examples:
        >>> make_scorer("msp").score({"y_prob": [[0.9, 0.1], [0.5, 0.5]]}).round(2).tolist()
        [0.1, 0.5]
    """
    if name not in SCORES:
        raise ValueError(f"score must be one of {sorted(SCORES)}, got {name!r}")
    return SCORES[name](**params)
