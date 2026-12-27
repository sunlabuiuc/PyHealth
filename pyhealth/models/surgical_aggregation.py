"""Surgical aggregation for class-heterogeneous federated learning.

Clients annotate different subsets of classes. Each client's loss covers only its
owned classes, and each class's classifier-head row is averaged only over the
clients that own it. See ``docs/api/models/pyhealth.models.SurgicalAggregation.rst``.

Paper:
    Kulkarni, Kanhere, Yi, Parekh. "From Isolation to Collaboration: Federated
    Class-Heterogeneous Learning for Chest X-Ray Classification." Machine Learning
    for Health (ML4H), PMLR 259:623-635, 2025.
    https://proceedings.mlr.press/v259/kulkarni25a.html

Contributors:
    Tyler Hiatt (thiatt3@gatech.edu) and Rowan Emslie (remslie3@gatech.edu),
    Georgia Tech CSE6250.
"""

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F

from ..datasets import SampleDataset
from .torchvision_model import SUPPORTED_MODELS_FINAL_LAYER, TorchvisionModel

AGGREGATION_METHODS = ("surgical", "partial_loss", "vanilla")
LOSS_MODES = ("masked", "vanilla")

# ImageNet statistics, applied inside the model because PyHealth's ImageProcessor
# returns images in [0, 1] without normalization.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_owned_mask(
    class_names: Sequence[str],
    client_classes: Sequence[Sequence[str]],
) -> torch.Tensor:
    """Builds the client-by-class ownership matrix.

    Args:
        class_names: All class names, in the order of the classifier head.
        client_classes: For each client, the names of the classes it annotates.

    Returns:
        A boolean tensor of shape ``(num_clients, num_classes)`` that is True
        where the client owns the class.

    Raises:
        ValueError: If a client lists a class that is not in ``class_names``,
            if ``class_names`` has duplicates, or if a class has no owner.

    Examples:
        >>> from pyhealth.models.surgical_aggregation import build_owned_mask
        >>> build_owned_mask(["a", "b"], [["a"], ["a", "b"]]).shape
        torch.Size([2, 2])
    """
    names = list(class_names)
    if len(set(names)) != len(names):
        raise ValueError("class_names must not contain duplicates.")
    index = {name: i for i, name in enumerate(names)}
    owned = torch.zeros(len(client_classes), len(names), dtype=torch.bool)
    for k, classes in enumerate(client_classes):
        for name in classes:
            if name not in index:
                raise ValueError(f"Client {k} owns unknown class {name!r}.")
            owned[k, index[name]] = True
    _check_owned(owned)
    return owned


def _check_owned(owned: torch.Tensor) -> None:
    """Validates a client-by-class ownership matrix."""
    if owned.dim() != 2:
        raise ValueError(
            "owned must have shape (num_clients, num_classes), "
            f"got {tuple(owned.shape)}."
        )
    unowned = (~owned.bool()).all(dim=0).nonzero().flatten().tolist()
    if unowned:
        raise ValueError(f"Classes {unowned} have no owning client.")


def _client_weights(
    weights: Sequence[float] | None, num_clients: int, ref: torch.Tensor
) -> torch.Tensor:
    """Returns per-client weights as a float tensor (ones when ``weights`` is None)."""
    if weights is None:
        return torch.ones(num_clients, dtype=ref.dtype, device=ref.device)
    w = torch.as_tensor(weights, dtype=ref.dtype, device=ref.device)
    if w.shape != (num_clients,):
        raise ValueError(
            f"weights must have length {num_clients}, got {tuple(w.shape)}."
        )
    if (w < 0).any() or w.sum() <= 0:
        raise ValueError("weights must be non-negative with a positive sum.")
    return w


def surgical_aggregate(
    head_weights: Sequence[torch.Tensor],
    head_biases: Sequence[torch.Tensor],
    owned: torch.Tensor,
    weights: Sequence[float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Averages each class's head parameters over the clients that own the class.

    For class ``c`` the aggregate row and bias are the (optionally weighted) mean
    of the clients' rows and biases over ``{k : owned[k, c]}``. Clients that do not
    own ``c`` do not contribute, and a class owned by one client keeps that
    client's parameters. The result does not depend on the order of the clients.

    Args:
        head_weights: One ``(num_classes, hidden_dim)`` tensor per client, the
            weight of its linear classifier (one row per class).
        head_biases: One ``(num_classes,)`` tensor per client.
        owned: Boolean ``(num_clients, num_classes)`` ownership matrix.
        weights: Optional non-negative per-client weights, for example each
            client's number of annotated images. They are renormalized over the
            owners of each class. ``None`` gives the uniform mean.

    Returns:
        The aggregated ``(num_classes, hidden_dim)`` weight and ``(num_classes,)``
        bias.

    Raises:
        ValueError: If shapes disagree, a class has no owner, or ``weights`` is
            invalid or gives every owner of a class zero weight.

    Examples:
        >>> import torch
        >>> from pyhealth.models.surgical_aggregation import surgical_aggregate
        >>> w = [torch.zeros(2, 3), torch.ones(2, 3)]
        >>> b = [torch.zeros(2), torch.ones(2)]
        >>> owned = torch.tensor([[True, True], [False, True]])
        >>> surgical_aggregate(w, b, owned)[1]
        tensor([0.0000, 0.5000])
    """
    num_clients = len(head_weights)
    if len(head_biases) != num_clients or owned.shape[0] != num_clients:
        raise ValueError(
            "head_weights, head_biases and owned must cover the same clients."
        )
    _check_owned(owned)
    stacked_w = torch.stack(list(head_weights))
    stacked_b = torch.stack(list(head_biases))
    if owned.shape[1] != stacked_w.shape[1] or stacked_b.shape != stacked_w.shape[:2]:
        raise ValueError("owned, head_weights and head_biases disagree on num_classes.")

    coef = owned.to(stacked_w.device, stacked_w.dtype) * _client_weights(
        weights, num_clients, stacked_w
    ).unsqueeze(1)
    denom = coef.sum(dim=0)
    if (denom <= 0).any():
        raise ValueError("Every owner of a class has zero weight.")
    coef = coef / denom
    agg_w = (coef.unsqueeze(-1) * stacked_w).sum(dim=0)
    agg_b = (coef * stacked_b).sum(dim=0)
    return agg_w, agg_b


def average_heads(
    head_weights: Sequence[torch.Tensor],
    head_biases: Sequence[torch.Tensor],
    weights: Sequence[float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Averages the whole classifier head over all clients (FedAvg).

    This is the head averaging of the vanilla and partial-loss baselines. It
    equals :func:`surgical_aggregate` when every client owns every class.

    Args:
        head_weights: One ``(num_classes, hidden_dim)`` tensor per client.
        head_biases: One ``(num_classes,)`` tensor per client.
        weights: Optional non-negative per-client weights; ``None`` is uniform.

    Returns:
        The averaged weight and bias.

    Examples:
        >>> import torch
        >>> from pyhealth.models.surgical_aggregation import average_heads
        >>> average_heads([torch.zeros(2, 3), torch.ones(2, 3)],
        ...               [torch.zeros(2), torch.ones(2)])[1]
        tensor([0.5000, 0.5000])
    """
    num_clients = len(head_weights)
    if num_clients == 0 or len(head_biases) != num_clients:
        raise ValueError("Need the same, non-zero number of head weights and biases.")
    stacked_w = torch.stack(list(head_weights))
    stacked_b = torch.stack(list(head_biases))
    coef = _client_weights(weights, num_clients, stacked_w)
    coef = coef / coef.sum()
    agg_w = (coef.view(-1, 1, 1) * stacked_w).sum(dim=0)
    agg_b = (coef.view(-1, 1) * stacked_b).sum(dim=0)
    return agg_w, agg_b


def average_state_dicts(
    states: Sequence[dict[str, torch.Tensor]],
    weights: Sequence[float] | None = None,
) -> dict[str, torch.Tensor]:
    """Averages model state dicts over clients, FedAvg style.

    Floating point entries, including batch-norm running means and variances, are
    averaged with the (renormalized) client weights. Integer entries such as
    ``num_batches_tracked`` cannot be averaged meaningfully and take the maximum.

    Args:
        states: One state dict per client, with identical keys and shapes.
        weights: Optional non-negative per-client weights; ``None`` is uniform.

    Returns:
        A new state dict. The inputs are not modified.

    Examples:
        >>> import torch
        >>> from pyhealth.models.surgical_aggregation import average_state_dicts
        >>> average_state_dicts([{"w": torch.zeros(2)}, {"w": torch.ones(2)}])["w"]
        tensor([0.5000, 0.5000])
    """
    if len(states) == 0:
        raise ValueError("Need at least one state dict.")
    keys = list(states[0].keys())
    for state in states[1:]:
        if list(state.keys()) != keys:
            raise ValueError("All state dicts must have the same keys.")
    ref = next((v for v in states[0].values() if v.is_floating_point()), None)
    if ref is None:
        ref = torch.zeros(1)
    coef = _client_weights(weights, len(states), ref)
    coef = coef / coef.sum()
    out: dict[str, torch.Tensor] = {}
    for key in keys:
        values = [s[key] for s in states]
        if values[0].is_floating_point():
            stacked = torch.stack([v.detach() for v in values])
            shape = (-1,) + (1,) * (stacked.dim() - 1)
            out[key] = (coef.to(stacked.device).view(shape) * stacked).sum(dim=0)
        else:
            out[key] = torch.stack([v.detach() for v in values]).max(dim=0).values
    return out


def masked_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    owned: torch.Tensor,
) -> torch.Tensor:
    """Binary cross-entropy averaged over the owned (sample, class) entries only.

    Entries of classes the client does not own contribute neither loss nor
    gradient, so the corresponding head rows do not move.

    Args:
        logits: ``(batch, num_classes)`` raw outputs.
        targets: ``(batch, num_classes)`` binary labels.
        owned: ``(num_classes,)`` boolean mask of the client's classes.

    Returns:
        A scalar loss. It is zero, with zero gradient, if no class is owned.

    Examples:
        >>> import torch
        >>> from pyhealth.models.surgical_aggregation import masked_bce_with_logits
        >>> loss = masked_bce_with_logits(
        ...     torch.zeros(1, 2),
        ...     torch.tensor([[1.0, 0.0]]),
        ...     torch.tensor([True, False]),
        ... )
        >>> round(loss.item(), 4)
        0.6931
    """
    mask = owned.to(logits.device, logits.dtype).expand_as(logits)
    per_entry = F.binary_cross_entropy_with_logits(
        logits, targets.to(logits.dtype), reduction="none"
    )
    return (per_entry * mask).sum() / mask.sum().clamp(min=1.0)


def aggregate_state_dicts(
    states: Sequence[dict[str, torch.Tensor]],
    owned: torch.Tensor,
    head_prefix: str,
    method: str = "surgical",
    weights: Sequence[float] | None = None,
) -> dict[str, torch.Tensor]:
    """Aggregates client model state dicts for one federated round.

    The backbone (every entry not under ``head_prefix``) is averaged over all
    clients. The classifier head, ``<head_prefix>.weight`` and
    ``<head_prefix>.bias``, is averaged according to ``method``.

    Args:
        states: One state dict per client.
        owned: ``(num_clients, num_classes)`` boolean ownership matrix.
        head_prefix: Name of the classifier module in the state dict, for example
            ``"model.classifier"`` for :class:`SurgicalAggregationModel`.
        method: ``"surgical"`` averages each class over its owners. ``"partial_loss"``
            and ``"vanilla"`` average the whole head over all clients; they differ
            only in the clients' loss.
        weights: Optional per-client weights, for example client sizes.

    Returns:
        The global state dict, to load into every client for the next round.

    Examples:
        >>> import torch
        >>> from pyhealth.models.surgical_aggregation import aggregate_state_dicts
        >>> s = [{"fc.weight": torch.zeros(2, 1), "fc.bias": torch.zeros(2)},
        ...      {"fc.weight": torch.ones(2, 1), "fc.bias": torch.ones(2)}]
        >>> owned = torch.tensor([[True, True], [False, True]])
        >>> aggregate_state_dicts(s, owned, "fc")["fc.bias"]
        tensor([0.0000, 0.5000])
    """
    if method not in AGGREGATION_METHODS:
        raise ValueError(
            f"method must be one of {AGGREGATION_METHODS}, got {method!r}."
        )
    if owned.shape[0] != len(states):
        raise ValueError("owned must have one row per client state.")
    w_key, b_key = f"{head_prefix}.weight", f"{head_prefix}.bias"
    backbone = [{k: v for k, v in s.items() if k not in (w_key, b_key)} for s in states]
    out = average_state_dicts(backbone, weights)
    head_w = [s[w_key] for s in states]
    head_b = [s[b_key] for s in states]
    if method == "surgical":
        out[w_key], out[b_key] = surgical_aggregate(head_w, head_b, owned, weights)
    else:
        out[w_key], out[b_key] = average_heads(head_w, head_b, weights)
    return out


class SurgicalAggregationModel(TorchvisionModel):
    """Client model for class-heterogeneous federated chest X-ray classification.

    A :class:`~pyhealth.models.TorchvisionModel` (DenseNet121 by default) whose
    loss honors the classes the client owns, and that normalizes its input with
    ImageNet statistics. One instance is used per client and one for the global
    model; :meth:`aggregate` combines clients into the weights of the next round.

    The class order of the head is read from the dataset's label processor, so
    build the dataset with a fixed vocabulary, for example
    ``MultiLabelProcessor(labels=ChestXray14Dataset.classes)``. Otherwise a
    client subset could learn a smaller vocabulary.

    Args:
        dataset: A multilabel image :class:`~pyhealth.datasets.SampleDataset` with
            one image feature and one label key.
        model_name: A torchvision backbone name with a ``classifier`` or ``fc``
            head. Defaults to ``"densenet121"``, as in the paper.
        model_config: Keyword arguments for torchvision, for example
            ``{"weights": "DEFAULT"}`` (ImageNet) or ``{"weights": None}``.
        owned_classes: Names of the classes this client annotates, or None for
            all classes (the centralized setting).
        loss_mode: ``"masked"`` computes BCE over owned classes only (surgical
            aggregation and partial-loss FL). ``"vanilla"`` zeroes the labels of
            unowned classes and uses all of them, treating unknown as negative.

    Examples:
        >>> from pyhealth.models import SurgicalAggregationModel
        >>> model = SurgicalAggregationModel(
        ...     dataset, owned_classes=["atelectasis", "effusion"]
        ... )  # doctest: +SKIP
    """

    def __init__(
        self,
        dataset: SampleDataset,
        model_name: str = "densenet121",
        model_config: dict[str, Any] | None = None,
        owned_classes: Sequence[str] | None = None,
        loss_mode: str = "masked",
    ):
        if loss_mode not in LOSS_MODES:
            raise ValueError(
                f"loss_mode must be one of {LOSS_MODES}, got {loss_mode!r}."
            )
        if (
            model_name not in SUPPORTED_MODELS_FINAL_LAYER
            or SUPPORTED_MODELS_FINAL_LAYER[model_name] not in ("classifier", "fc")
        ):
            raise ValueError(
                f"{model_name!r} has no single linear head; use a ResNet or DenseNet."
            )
        super().__init__(
            dataset=dataset,
            model_name=model_name,
            model_config={"weights": None} if model_config is None else model_config,
        )
        vocab = self.label_processor.label_vocab
        self.class_names: list[str] = [
            name for name, _ in sorted(vocab.items(), key=lambda kv: kv[1])
        ]
        self.loss_mode = loss_mode
        self.head_prefix = f"model.{SUPPORTED_MODELS_FINAL_LAYER[model_name]}"
        self.register_buffer(
            "owned", torch.ones(len(self.class_names), dtype=torch.bool)
        )
        self.register_buffer(
            "_img_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "_img_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False
        )
        if owned_classes is not None:
            self.set_owned_classes(owned_classes)

    def set_owned_classes(self, owned_classes: Sequence[str]) -> None:
        """Sets the classes this client annotates.

        Args:
            owned_classes: Class names, each of which must be in
                :attr:`class_names`.

        Raises:
            ValueError: If a name is unknown or no class is given.
        """
        unknown = [c for c in owned_classes if c not in self.class_names]
        if unknown:
            raise ValueError(f"Unknown classes {unknown}; known: {self.class_names}.")
        if len(owned_classes) == 0:
            raise ValueError("A client must own at least one class.")
        mask = torch.tensor([c in set(owned_classes) for c in self.class_names])
        self.owned.copy_(mask)

    def _to_input(self, x: torch.Tensor) -> torch.Tensor:
        """Moves to device, repeats grayscale to 3 channels, applies ImageNet stats."""
        x = x.to(self.device)
        if x.shape[1] == 1:
            x = x.repeat((1, 3, 1, 1))
        return (x - self._img_mean) / self._img_std

    def _loss_and_outputs(
        self, logits: torch.Tensor, y_true: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Computes the client loss for ``self.loss_mode`` and the output dict."""
        if self.loss_mode == "masked":
            loss = masked_bce_with_logits(logits, y_true, self.owned)
        else:
            loss = F.binary_cross_entropy_with_logits(
                logits, y_true.to(logits.dtype) * self.owned.to(logits.dtype)
            )
        return {
            "loss": loss,
            "y_prob": torch.sigmoid(logits),
            "y_true": y_true,
            "logit": logits,
        }

    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
        """Forward propagation with the per-client loss.

        Args:
            **kwargs: Must contain the image key of the dataset; with the label key
                the loss is computed too. Pass ``embed=True`` to get the pooled
                features instead.

        Returns:
            A dict with ``loss``, ``y_prob``, ``y_true`` and ``logit``, or only
            ``embed`` when ``embed=True``.
        """
        x = self._to_input(kwargs[self.feature_key])
        if kwargs.get("embed", False):
            return {"embed": self._extract_embeddings(x)}
        logits = self.model(x)
        if self.label_key not in kwargs:  # prediction without labels
            return {"y_prob": torch.sigmoid(logits), "logit": logits}
        y_true = kwargs[self.label_key].to(self.device)
        return self._loss_and_outputs(logits, y_true)

    def forward_from_embedding(
        self, embeddings: torch.Tensor, **kwargs
    ) -> dict[str, torch.Tensor]:
        """Runs the classifier head on precomputed embeddings with the client loss.

        Args:
            embeddings: ``(batch, hidden_dim)`` features.
            **kwargs: Must contain the label key.

        Returns:
            A dict with ``loss``, ``y_prob``, ``y_true`` and ``logit``.
        """
        head = self.model
        for name in self.head_prefix.split(".")[1:]:
            head = getattr(head, name)
        logits = head(embeddings.to(self.device))
        return self._loss_and_outputs(logits, kwargs[self.label_key].to(self.device))

    def get_head(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns copies of the head weight ``(C, D)`` and bias ``(C,)``."""
        state = self.state_dict()
        return (
            state[f"{self.head_prefix}.weight"].detach().clone(),
            state[f"{self.head_prefix}.bias"].detach().clone(),
        )

    @staticmethod
    def aggregate(
        clients: Sequence["SurgicalAggregationModel"],
        method: str = "surgical",
        weights: Sequence[float] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Aggregates client models into the global state dict for the next round.

        Ownership is read from each client's :attr:`owned` mask. The result is the
        full averaged state dict (backbone, batch-norm buffers and head) except the
        ``owned`` mask, which is left out so loading the result into a client leaves
        its ownership unchanged.

        Args:
            clients: The client models after local training, all with the same
                architecture and class order.
            method: ``"surgical"``, ``"partial_loss"`` or ``"vanilla"``, see
                :func:`aggregate_state_dicts`.
            weights: Optional per-client weights such as client sizes.

        Returns:
            The global state dict. Load it with
            ``client.load_state_dict(state, strict=False)``.
        """
        if len(clients) == 0:
            raise ValueError("Need at least one client.")
        owned = torch.stack([c.owned.detach().cpu() for c in clients])
        states = [
            {k: v.detach().cpu() for k, v in c.state_dict().items() if k != "owned"}
            for c in clients
        ]
        return aggregate_state_dicts(
            states, owned, clients[0].head_prefix, method=method, weights=weights
        )
