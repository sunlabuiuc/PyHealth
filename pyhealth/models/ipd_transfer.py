"""IPD adaptive transfer learning from paired multi-source sensor data.

Contributors: Yang Li (yangl32)
Paper: Zhang et al., "Daily Physical Activity Monitoring: Adaptive Learning
    from Multi-source Motion Sensor Data", CHIL 2024 (PMLR 248:39-54).
    https://proceedings.mlr.press/v248/zhang24a.html

In a lab, activity is recorded with several body-worn sensors at once; at
home a person wears only one (the *target*). The paper pre-trains the
target classifier on the lab-only sensors (*sources*) one after another,
ordered and weighted by how similar each source is to the target:

1. **Inter-domain Pairwise Distance (IPD, Alg. 1).** For each paired segment
   ``n`` and channel ``k`` the distance between source and target series gives
   a difference matrix ``M_q`` of shape ``(N, K)``. A Gaussian KDE of its rows
   is sampled ``m`` times (smooth bootstrap) and ``g_q = ||S||_F / m``.
2. **Sequential pre-training (Eq. 3-6).** Sources are visited in decreasing
   ``g_q`` (the most similar source last), each with a learning rate decayed
   by ``1 - lambda_q`` where ``lambda_q = g_q / sum(g)``.
3. **Fine-tuning** on the target sensor, done here with the standard
   :class:`~pyhealth.trainer.Trainer`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..datasets import SampleDataset, get_dataloader
from .base_model import BaseModel


def pairwise_series_distance(
    a: np.ndarray,
    b: np.ndarray,
    metric: str = "dtw",
    window: int | None = None,
) -> np.ndarray:
    """Distance between paired univariate series, row by row.

    Args:
        a: Array of shape ``(N, T)``.
        b: Array of shape ``(N, T)``; row ``n`` is paired with ``a[n]``.
        metric: ``"euclidean"`` or ``"dtw"`` (dynamic time warping with
            squared point cost, returned as the square root of the path cost).
        window: Optional Sakoe-Chiba band half-width for DTW.

    Returns:
        Array of shape ``(N,)`` with one distance per pair.

    Raises:
        ValueError: If the shapes differ or the metric is unknown.

    Examples:
        >>> a = np.array([[0.0, 1.0, 2.0]])
        >>> b = np.array([[0.0, 0.0, 1.0]])
        >>> float(pairwise_series_distance(a, b, "euclidean")[0])
        1.4142135623730951
        >>> float(pairwise_series_distance(a, b, "dtw")[0])
        1.0
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError(f"Expected two (N, T) arrays, got {a.shape} and {b.shape}")
    if metric == "euclidean":
        return np.sqrt(((a - b) ** 2).sum(axis=1))
    if metric != "dtw":
        raise ValueError(f"metric must be 'euclidean' or 'dtw', got {metric!r}")
    n, t = a.shape
    prev = np.full((n, t + 1), np.inf)
    prev[:, 0] = 0.0
    for i in range(1, t + 1):
        cur = np.full((n, t + 1), np.inf)
        cost = (a[:, i - 1 : i] - b) ** 2
        lo, hi = (1, t) if window is None else (max(1, i - window), min(t, i + window))
        for j in range(lo, hi + 1):
            cur[:, j] = cost[:, j - 1] + np.minimum(
                np.minimum(prev[:, j], prev[:, j - 1]), cur[:, j - 1]
            )
        prev = cur
    return np.sqrt(prev[:, t])


def estimate_ipd(
    source: np.ndarray,
    target: np.ndarray,
    metric: str = "dtw",
    n_bootstrap: int = 1000,
    seed: int = 0,
    window: int | None = None,
) -> float:
    """Inter-domain Pairwise Distance ``g_q`` between two paired domains.

    Implements Algorithm 1 of the paper: per-channel distances of every pair
    form ``M`` (``N x K``); a Gaussian KDE with Scott bandwidth
    ``H = N^(-2/(K+4)) Cov(M)`` is sampled ``n_bootstrap`` times (pick a row,
    add ``N(0, H)`` noise) and the Frobenius norm of the samples is divided by
    ``n_bootstrap``.

    Args:
        source: Paired source signals ``(N, T, K)``, time first.
        target: Paired target signals ``(N, T, K)``.
        metric: Per-channel distance, ``"dtw"`` or ``"euclidean"``.
        n_bootstrap: Number of KDE samples ``m``.
        seed: Seed of the bootstrap.
        window: Optional DTW band half-width.

    Returns:
        The IPD value; smaller means the domains are more similar.

    Raises:
        ValueError: If the shapes differ or fewer than two pairs are given.

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> target = rng.normal(size=(8, 10, 3))
        >>> near = estimate_ipd(target + 0.01, target, "euclidean", 200)
        >>> far = estimate_ipd(target + 1.0, target, "euclidean", 200)
        >>> near < far
        True
    """
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if source.shape != target.shape or source.ndim != 3:
        raise ValueError(
            f"Expected two (N, T, K) arrays, got {source.shape} and {target.shape}"
        )
    n, _, k = source.shape
    if n < 2:
        raise ValueError("At least two pairs are needed to fit the KDE.")
    diffs = np.stack(
        [
            pairwise_series_distance(source[:, :, c], target[:, :, c], metric, window)
            for c in range(k)
        ],
        axis=1,
    )
    h = n ** (-1.0 / (k + 4))
    bandwidth = np.atleast_2d(np.cov(diffs, rowvar=False)) * h**2 + 1e-10 * np.eye(k)
    rng = np.random.default_rng(seed)
    picks = diffs[rng.integers(0, n, size=n_bootstrap)]
    noise = rng.multivariate_normal(np.zeros(k), bandwidth, size=n_bootstrap)
    return float(np.linalg.norm(picks + noise) / n_bootstrap)


def _minmax_per_channel(x: np.ndarray) -> np.ndarray:
    """Scales ``(N, T, K)`` signals to [-1, 1] per channel over N and T."""
    lo = x.min(axis=(0, 1), keepdims=True)
    hi = x.max(axis=(0, 1), keepdims=True)
    span = np.where(hi - lo > 1e-12, hi - lo, 1.0)
    return 2.0 * (x - lo) / span - 1.0


class _ResBlock(nn.Module):
    """Residual block of the time-series ResNet of Wang et al. (2017)."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 7, padding=3),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Conv1d(out_channels, out_channels, 5, padding=2),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Conv1d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm1d(out_channels),
        )
        self.shortcut = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 1), nn.BatchNorm1d(out_channels)
        )
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.body(x) + self.shortcut(x))


class IPDTransfer(BaseModel):
    """Activity classifier with IPD-guided multi-source pre-training.

    The network maps a target-sensor segment ``(T, K)`` to class logits:
    input batch norm (per-channel standardisation, so raw physical units can
    be fed) -> backbone -> dropout -> linear layer. ``backbone="resnet"`` is
    the three-block ResNet of Wang et al. (2017), the strongest classifier in
    the paper; ``backbone="lstm"`` is a two-layer LSTM.

    Call :meth:`pretrain_on_sources` on a training set made with
    ``DSAActivityClassification(source_sensors=...)`` to run the paper's IPD
    estimation and ordered, learning-rate-decayed source pre-training, then
    fine-tune on the target with :class:`~pyhealth.trainer.Trainer`. Without
    pre-training the model is the paper's *No Transfer* baseline.

    Args:
        dataset: Sample dataset with a ``(T, K)`` tensor feature and one
            multiclass label.
        backbone: ``"resnet"`` (default) or ``"lstm"``.
        hidden_dim: Width of the last backbone layer. Default 128.
        dropout: Dropout before the output layer. Default 0.1.
        feature_key: Name of the target signal feature. Default ``"signal"``.
        source_key: Name of the paired source signals ``(Q, T, K)``, used only
            by :meth:`pretrain_on_sources`. Default ``"source_signal"``.

    Raises:
        ValueError: If the backbone is unknown, the feature is missing or not
            two-dimensional.

    Examples:
        >>> import torch
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.models import IPDTransfer
        >>> samples = [
        ...     {"patient_id": f"p{i}", "record_id": f"r{i}",
        ...      "signal": torch.randn(16, 3).tolist(),
        ...      "source_signal": torch.randn(2, 16, 3).tolist(),
        ...      "label": ["walk", "sit"][i % 2]}
        ...     for i in range(4)
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples,
        ...     input_schema={"signal": "tensor", "source_signal": "tensor"},
        ...     output_schema={"label": "multiclass"},
        ... )
        >>> model = IPDTransfer(dataset, hidden_dim=8)
        >>> batch = next(iter(get_dataloader(dataset, batch_size=4)))
        >>> model(**batch)["y_prob"].shape
        torch.Size([4, 2])
        >>> info = model.pretrain_on_sources(
        ...     dataset, epochs=1, metric="euclidean", n_bootstrap=50
        ... )
        >>> len(info["order"])
        2
    """

    def __init__(
        self,
        dataset: SampleDataset,
        backbone: str = "resnet",
        hidden_dim: int = 128,
        dropout: float = 0.1,
        feature_key: str = "signal",
        source_key: str = "source_signal",
    ) -> None:
        super().__init__(dataset=dataset)
        if backbone not in ("resnet", "lstm"):
            raise ValueError(f"backbone must be 'resnet' or 'lstm', got {backbone!r}")
        if feature_key not in self.feature_keys:
            raise ValueError(
                f"Feature {feature_key!r} not in the dataset's input schema "
                f"{self.feature_keys}"
            )
        self.backbone_name = backbone
        self.hidden_dim = hidden_dim
        self.feature_key = feature_key
        self.source_key = source_key
        self.n_channels = self._infer_channels()

        self.input_norm = nn.BatchNorm1d(self.n_channels, affine=False)
        if backbone == "resnet":
            widths = [max(hidden_dim // 2, 1), hidden_dim, hidden_dim]
            self.backbone = nn.Sequential(
                _ResBlock(self.n_channels, widths[0]),
                _ResBlock(widths[0], widths[1]),
                _ResBlock(widths[1], widths[2]),
            )
        else:
            self.backbone = nn.LSTM(
                self.n_channels, hidden_dim, num_layers=2, batch_first=True
            )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, self.label_processor.output_size())

    def _infer_channels(self) -> int:
        """Reads the channel count ``K`` from the first sample's ``(T, K)`` signal.

        Returns:
            The number of channels.

        Raises:
            ValueError: If the signal is not two-dimensional.
        """
        shape = tuple(self.dataset[0][self.feature_key].shape)
        if len(shape) != 2:
            raise ValueError(
                f"{self.feature_key!r} must have shape (T, K), got {shape}"
            )
        return int(shape[1])

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Embeds a batch of segments.

        Args:
            x: Float tensor ``(B, T, K)``.

        Returns:
            Embeddings ``(B, hidden_dim)``.
        """
        x = self.input_norm(x.transpose(1, 2))  # (B, K, T)
        if self.backbone_name == "resnet":
            return self.backbone(x).mean(dim=-1)
        _, (h, _) = self.backbone(x.transpose(1, 2))
        return h[-1]

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        """Class logits for a batch of segments.

        Args:
            x: Float tensor ``(B, T, K)``.

        Returns:
            Logits ``(B, n_classes)``.
        """
        return self.fc(self.dropout(self.encode(x)))

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Classifies the target signal of a batch.

        Args:
            **kwargs: A batch from :func:`~pyhealth.datasets.get_dataloader`;
                must hold ``feature_key`` and, for a loss, the label key.
                ``embed=True`` also returns the embeddings.

        Returns:
            Dict with ``logit`` and ``y_prob``, plus ``loss`` and ``y_true``
            when the label is in the batch, and ``embed`` when requested.
        """
        x = kwargs[self.feature_key].to(self.device).float()
        emb = self.encode(x)
        logits = self.fc(self.dropout(emb))
        results = {
            "logit": logits,
            "y_prob": self.label_processor.activation(logits),
        }
        label_key = self.label_keys[0]
        if label_key in kwargs:
            y_true = kwargs[label_key].to(self.device)
            results["loss"] = self.label_processor.loss(logits, y_true)
            results["y_true"] = y_true
        if kwargs.get("embed", False):
            results["embed"] = emb
        return results

    def _collect(self, dataset: SampleDataset) -> tuple:
        """Gathers target signals, source signals and labels as arrays."""
        xs, srcs, ys = [], [], []
        for batch in get_dataloader(dataset, batch_size=256, shuffle=False):
            if self.source_key not in batch:
                raise ValueError(
                    f"Batches have no {self.source_key!r}; build the samples with "
                    "DSAActivityClassification(source_sensors=...)."
                )
            xs.append(batch[self.feature_key].float().numpy())
            srcs.append(batch[self.source_key].float().numpy())
            ys.append(batch[self.label_keys[0]].numpy())
        return np.concatenate(xs), np.concatenate(srcs), np.concatenate(ys)

    def pretrain_on_sources(
        self,
        dataset: SampleDataset,
        epochs: int = 50,
        lr: float = 5e-4,
        batch_size: int = 64,
        metric: str = "dtw",
        n_bootstrap: int = 1000,
        lr_decay: str = "per_domain",
        order: str = "ipd",
        max_pairs: int | None = None,
        source_names: Sequence[str] | None = None,
        seed: int = 0,
    ) -> dict[str, list[Any]]:
        """Estimates IPD per source and pre-trains on the sources in order.

        For source ``q``, ``lambda_q = g_q / sum(g)``. With
        ``lr_decay="per_epoch"`` (Eq. 5 read literally) the learning rate is
        multiplied by ``1 - lambda_q`` after every epoch; with ``"per_domain"``
        it is fixed at ``lr * (1 - lambda_q)`` for that source. The first
        reading shrinks the rate to ~1e-7 of its start within 50 epochs, so
        ``"per_domain"`` is the default (see the example script's ablation).

        Args:
            dataset: Training samples carrying ``feature_key``,
                ``source_key`` ``(Q, T, K)`` and the label. Never pass test
                subjects here.
            epochs: Epochs per source domain (``J`` in the paper).
            lr: Initial learning rate ``eta_0``.
            batch_size: Mini-batch size.
            metric: IPD distance, ``"dtw"`` or ``"euclidean"``.
            n_bootstrap: KDE samples ``m`` for each IPD.
            lr_decay: ``"per_domain"`` or ``"per_epoch"``.
            order: ``"ipd"`` (decreasing IPD, the paper), ``"reverse"``
                (increasing IPD) or ``"random"``.
            max_pairs: If set, IPD uses at most this many random pairs (DTW
                is quadratic in the segment length).
            source_names: Optional names of the ``Q`` sources for the report.
            seed: Seed for pair sampling, the bootstrap, the order and
                shuffling.

        Returns:
            Dict with ``sources`` (names), ``ipd`` and ``lambda`` (per source,
            in input order), ``order`` (names in training order) and
            ``final_lr`` (per trained source, in training order).

        Raises:
            ValueError: If the dataset has no source signals or an option is
                unknown.
        """
        if lr_decay not in ("per_domain", "per_epoch"):
            raise ValueError("lr_decay must be 'per_domain' or 'per_epoch'")
        if order not in ("ipd", "reverse", "random"):
            raise ValueError("order must be 'ipd', 'reverse' or 'random'")
        x_target, x_sources, y = self._collect(dataset)
        n_sources = x_sources.shape[1]
        names = list(source_names or [f"source_{q}" for q in range(n_sources)])
        if len(names) != n_sources:
            raise ValueError(f"Expected {n_sources} source names, got {len(names)}")

        rng = np.random.default_rng(seed)
        idx = np.arange(len(y))
        if max_pairs is not None and len(idx) > max_pairs:
            idx = rng.choice(idx, size=max_pairs, replace=False)
        target_scaled = _minmax_per_channel(x_target[idx])
        ipd = [
            estimate_ipd(
                _minmax_per_channel(x_sources[idx, q]),
                target_scaled,
                metric,
                n_bootstrap,
                seed + q,
            )
            for q in range(n_sources)
        ]
        total = float(np.sum(ipd))
        lam = [g / total if total > 0 else 1.0 / n_sources for g in ipd]
        if order == "ipd":
            visit = list(np.argsort(-np.asarray(ipd), kind="stable"))
        elif order == "reverse":
            visit = list(np.argsort(np.asarray(ipd), kind="stable"))
        else:
            visit = list(rng.permutation(n_sources))

        gen = torch.Generator().manual_seed(seed)
        y_t = torch.as_tensor(y, dtype=torch.long)
        final_lr = []
        self.train()
        for q in visit:
            x_q = torch.as_tensor(x_sources[:, q], dtype=torch.float32)
            step_lr = lr * (1 - lam[q]) if lr_decay == "per_domain" else lr
            optimizer = torch.optim.Adam(self.parameters(), lr=step_lr)
            for _ in range(epochs):
                perm = torch.randperm(len(y_t), generator=gen)
                for start in range(0, len(perm), batch_size):
                    b = perm[start : start + batch_size]
                    if len(b) < 2 and self.backbone_name == "resnet":
                        continue  # batch norm needs two samples
                    logits = self.logits(x_q[b].to(self.device))
                    loss = F.cross_entropy(logits, y_t[b].to(self.device))
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                if lr_decay == "per_epoch":
                    for group in optimizer.param_groups:
                        group["lr"] *= 1 - lam[q]
            final_lr.append(optimizer.param_groups[0]["lr"])
        return {
            "sources": names,
            "ipd": [float(g) for g in ipd],
            "lambda": [float(v) for v in lam],
            "order": [names[q] for q in visit],
            "final_lr": [float(v) for v in final_lr],
        }
