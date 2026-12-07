"""Brain Network Transformer for connectome classification.

Author: Axel Coiffard-Donaty
Paper: X. Kan, W. Dai, H. Cui, Z. Zhang, Y. Guo, C. Yang. "Brain Network
    Transformer". Advances in Neural Information Processing Systems
    (NeurIPS), 2022.
Paper link: https://arxiv.org/abs/2210.06681
Description: Port of ``BrainNetworkTransformer`` (``source/models/BNT/`` of
    https://github.com/Wayfear/BrainNetworkTransformer, MIT License,
    Copyright (c) 2022 Xuan Kan), whose cluster assignment comes from
    https://github.com/vlukiyanov/pt-dec (MIT License). The model reads a
    ``(nodes, nodes)`` connectivity matrix, uses each row as the feature
    vector of its node, runs a transformer over the nodes and pools them into
    soft clusters with orthonormal centres (OCRead). The ``omegaconf``
    configuration is replaced by arguments, the classification head is sized
    by the label processor, and the encoder layer is written out so that it
    does not depend on a private method of ``torch.nn.TransformerEncoderLayer``.
    Parameter names follow the official code.
"""

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from pyhealth.datasets import SampleDataset
from pyhealth.models import BaseModel

# Hidden size of the MLP that encodes the nodes before the cluster
# assignment, fixed in the official ``TransPoolingEncoder``.
ENCODER_HIDDEN_DIM = 32
# Width of each node after the final dimension reduction, and sizes of the
# classifier, fixed in the official ``BrainNetworkTransformer``.
REDUCED_NODE_DIM = 8
CLASSIFIER_HIDDEN_DIMS = (256, 32)
# Defaults of ``torch.nn.TransformerEncoderLayer``, which the official
# encoder layer subclasses.
TRANSFORMER_DROPOUT = 0.1
LAYER_NORM_EPS = 1e-5


class InterpretableTransformerEncoderLayer(nn.Module):
    """Post-norm transformer encoder layer that keeps its attention weights.

    Same computation and parameter names as
    ``torch.nn.TransformerEncoderLayer(batch_first=True)`` with its default
    ReLU activation and post-normalization. The attention weights of the last
    forward pass, averaged over heads, are kept in ``attention_weights``.

    Args:
        d_model: Token dimension.
        nhead: Number of attention heads; must divide ``d_model``.
        dim_feedforward: Hidden size of the feed-forward block.
        dropout: Dropout probability. Default is 0.1.

    Examples:
        >>> layer = InterpretableTransformerEncoderLayer(16, 4, 32)
        >>> layer(torch.randn(2, 5, 16)).shape
        torch.Size([2, 5, 16])
        >>> layer.attention_weights.shape
        torch.Size([2, 5, 5])
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = TRANSFORMER_DROPOUT,
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(
                f"The node feature size ({d_model}) must be divisible by the "
                f"number of heads ({nhead})."
            )
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model, eps=LAYER_NORM_EPS)
        self.norm2 = nn.LayerNorm(d_model, eps=LAYER_NORM_EPS)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.attention_weights: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the layer.

        Args:
            x: Tokens of shape ``(batch, nodes, d_model)``.

        Returns:
            Tokens of the same shape.
        """
        attended, weights = self.self_attn(x, x, x, need_weights=True)
        self.attention_weights = weights
        x = self.norm1(x + self.dropout1(attended))
        feedforward = self.linear2(self.dropout(F.relu(self.linear1(x))))
        return self.norm2(x + self.dropout2(feedforward))


def orthogonal_centers(centers: torch.Tensor) -> torch.Tensor:
    """Orthogonalize cluster centres as the official code does.

    Classical Gram-Schmidt over the rows. Rows 1 and onward are scaled to unit
    norm; row 0 keeps its norm, as in ``ClusterAssignment`` of the official
    code.

    Args:
        centers: Initial centres of shape ``(clusters, dimension)``, with at
            most ``dimension`` rows.

    Returns:
        Centres of the same shape, pairwise orthogonal.

    Examples:
        >>> c = orthogonal_centers(torch.tensor([[2.0, 0.0], [1.0, 1.0]]))
        >>> c
        tensor([[2., 0.],
                [0., 1.]])
    """
    centers = centers.clone()
    out = torch.zeros_like(centers)
    out[0] = centers[0]
    for i in range(1, centers.shape[0]):
        projection = torch.zeros_like(centers[i])
        for j in range(i):
            u = centers[j]
            projection = projection + (u @ centers[i]) / (u @ u) * u
        centers[i] = centers[i] - projection
        out[i] = centers[i] / torch.linalg.vector_norm(centers[i])
    return out


class ClusterAssignment(nn.Module):
    """Soft assignment of node embeddings to cluster centres.

    With ``project_assignment`` (the BNT setting), the score of a node for a
    centre is its squared projection on the centre divided by the centre's
    norm, followed by a softmax over the centres. Otherwise the Student's t
    kernel of deep embedded clustering (Xie et al., 2016) is used.

    Args:
        cluster_number: Number of clusters.
        embedding_dimension: Size of the node embeddings.
        alpha: Degrees of freedom of the Student's t kernel. Default is 1.
        orthogonal: Orthogonalize the initial centres. Default is True.
        freeze_center: Keep the centres fixed during training. Default is
            True.
        project_assignment: Use the projection score. Default is True.

    Examples:
        >>> assign = ClusterAssignment(cluster_number=3, embedding_dimension=8)
        >>> probs = assign(torch.randn(5, 8))
        >>> probs.shape, bool(torch.allclose(probs.sum(dim=-1), torch.ones(5)))
        (torch.Size([5, 3]), True)
    """

    def __init__(
        self,
        cluster_number: int,
        embedding_dimension: int,
        alpha: float = 1.0,
        orthogonal: bool = True,
        freeze_center: bool = True,
        project_assignment: bool = True,
    ) -> None:
        super().__init__()
        if orthogonal and cluster_number > embedding_dimension:
            raise ValueError(
                f"Cannot build {cluster_number} orthogonal centres in "
                f"dimension {embedding_dimension}."
            )
        self.alpha = alpha
        self.project_assignment = project_assignment
        centers = torch.zeros(cluster_number, embedding_dimension)
        nn.init.xavier_uniform_(centers)
        if orthogonal:
            centers = orthogonal_centers(centers)
        self.cluster_centers = nn.Parameter(centers, requires_grad=not freeze_center)

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        """Assign embeddings to clusters.

        Args:
            batch: Embeddings of shape ``(n, embedding_dimension)``.

        Returns:
            Assignment probabilities of shape ``(n, cluster_number)``.
        """
        if self.project_assignment:
            scores = (batch @ self.cluster_centers.T) ** 2
            norm = torch.linalg.vector_norm(self.cluster_centers, dim=-1)
            return torch.softmax(scores / norm, dim=-1)
        squared = ((batch.unsqueeze(1) - self.cluster_centers) ** 2).sum(dim=2)
        numerator = (1.0 / (1.0 + squared / self.alpha)) ** ((self.alpha + 1) / 2)
        return numerator / numerator.sum(dim=1, keepdim=True)


class DEC(nn.Module):
    """Encode the nodes, then pool them into cluster representations.

    The flattened node features of a graph go through ``encoder``; each node
    is then softly assigned to the clusters, and each cluster representation
    is the assignment-weighted sum of the encoded nodes.

    Args:
        cluster_number: Number of clusters.
        hidden_dimension: Size of each encoded node.
        encoder: Module mapping ``(batch, nodes * hidden_dimension)`` to the
            same shape.
        alpha: Degrees of freedom of the Student's t kernel. Default is 1.
        orthogonal: Orthogonalize the initial centres. Default is True.
        freeze_center: Keep the centres fixed. Default is True.
        project_assignment: Use the projection score. Default is True.

    Examples:
        >>> dec = DEC(3, 4, nn.Identity())
        >>> pooled, assignment = dec(torch.randn(2, 6, 4))
        >>> pooled.shape, assignment.shape
        (torch.Size([2, 3, 4]), torch.Size([2, 6, 3]))
    """

    def __init__(
        self,
        cluster_number: int,
        hidden_dimension: int,
        encoder: nn.Module,
        alpha: float = 1.0,
        orthogonal: bool = True,
        freeze_center: bool = True,
        project_assignment: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.assignment = ClusterAssignment(
            cluster_number,
            hidden_dimension,
            alpha,
            orthogonal=orthogonal,
            freeze_center=freeze_center,
            project_assignment=project_assignment,
        )

    def forward(self, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool the nodes of a batch of graphs.

        Args:
            batch: Node features of shape ``(batch, nodes, hidden_dimension)``.

        Returns:
            Cluster representations of shape ``(batch, clusters,
            hidden_dimension)`` and assignments of shape ``(batch, nodes,
            clusters)``.
        """
        batch_size, node_num, _ = batch.shape
        encoded = self.encoder(batch.reshape(batch_size, -1))
        encoded = encoded.reshape(batch_size * node_num, -1)
        assignment = self.assignment(encoded).reshape(batch_size, node_num, -1)
        encoded = encoded.reshape(batch_size, node_num, -1)
        return torch.bmm(assignment.transpose(1, 2), encoded), assignment


class TransPoolingEncoder(nn.Module):
    """Transformer layer over the nodes, optionally followed by OCRead pooling.

    Args:
        input_feature_size: Size of each node's features.
        input_node_num: Number of input nodes.
        hidden_size: Hidden size of the transformer feed-forward block.
        output_node_num: Number of clusters when pooling.
        pooling: Pool the nodes into ``output_node_num`` clusters.
        num_heads: Number of attention heads. Default is 4.
        dropout: Dropout of the transformer layer. Default is 0.1.
        orthogonal: Orthogonalize the initial centres. Default is True.
        freeze_center: Keep the centres fixed. Default is True.
        project_assignment: Use the projection score. Default is True.

    Examples:
        >>> layer = TransPoolingEncoder(8, 6, 16, 3, pooling=True)
        >>> out, assignment = layer(torch.randn(2, 6, 8))
        >>> out.shape, assignment.shape
        (torch.Size([2, 3, 8]), torch.Size([2, 6, 3]))
    """

    def __init__(
        self,
        input_feature_size: int,
        input_node_num: int,
        hidden_size: int,
        output_node_num: int,
        pooling: bool = True,
        num_heads: int = 4,
        dropout: float = TRANSFORMER_DROPOUT,
        orthogonal: bool = True,
        freeze_center: bool = True,
        project_assignment: bool = True,
    ) -> None:
        super().__init__()
        self.transformer = InterpretableTransformerEncoderLayer(
            d_model=input_feature_size,
            nhead=num_heads,
            dim_feedforward=hidden_size,
            dropout=dropout,
        )
        self.pooling = pooling
        if pooling:
            flat = input_feature_size * input_node_num
            encoder = nn.Sequential(
                nn.Linear(flat, ENCODER_HIDDEN_DIM),
                nn.LeakyReLU(),
                nn.Linear(ENCODER_HIDDEN_DIM, ENCODER_HIDDEN_DIM),
                nn.LeakyReLU(),
                nn.Linear(ENCODER_HIDDEN_DIM, flat),
            )
            self.dec = DEC(
                cluster_number=output_node_num,
                hidden_dimension=input_feature_size,
                encoder=encoder,
                orthogonal=orthogonal,
                freeze_center=freeze_center,
                project_assignment=project_assignment,
            )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Encode, and pool when enabled.

        Args:
            x: Node features of shape ``(batch, nodes, features)``.

        Returns:
            The output nodes and the cluster assignment (None without
            pooling).
        """
        x = self.transformer(x)
        if self.pooling:
            return self.dec(x)
        return x, None

    def get_attention_weights(self) -> torch.Tensor | None:
        """Attention weights of the last forward pass, averaged over heads."""
        return self.transformer.attention_weights


class BrainNetworkTransformer(BaseModel):
    """Brain Network Transformer (Kan et al., NeurIPS 2022).

    The input is one square connectivity matrix per sample, for example the
    ``connectivity`` field of
    :class:`~pyhealth.tasks.ABIDEAutismClassification` (``(200, 200)`` for
    the cc200 atlas). Row ``i`` is the feature vector of brain region ``i``.
    The nodes go through ``len(layer_sizes)`` transformer layers; a layer
    whose ``pooling`` flag is set pools them into ``layer_sizes[i]`` soft
    clusters with orthonormal, frozen centres (OCRead). Each output node is
    reduced to 8 features, and the flattened result goes through a
    three-layer classifier.

    The defaults are the authors' configuration: two layers, the first
    keeping the nodes and the second pooling them into 100 clusters, 4 heads,
    a feed-forward size of 1024, no positional encoding. The number of nodes
    is read from the dataset. The orthonormal centres of a pooling layer
    live in the node feature space, so a layer can pool into at most as many
    clusters as each node has features (the node count, plus
    ``pos_embed_dim`` with ``pos_encoding="identity"``): the default 100
    clusters suit cc200 and larger atlases, and a graph of fewer than 100
    nodes needs a smaller ``layer_sizes``, for example ``(nodes, 16)``. With
    ``pos_encoding="identity"``, a learned embedding of size
    ``pos_embed_dim`` is appended to each node.

    Differences with the official code: the classifier ends with
    ``label_processor.output_size()`` units instead of two logits (one logit
    with a sigmoid for a binary label), and mixup, which the authors use
    during training, belongs to the training script. Weights use the
    official initialization.

    The attention weights of the last forward pass are available from
    :meth:`get_attention_weights`, and the cluster assignments from the
    ``assignments`` output of :meth:`forward` (``return_assignments=True``).

    Args:
        dataset: The :class:`~pyhealth.datasets.SampleDataset` to train on.
            It must have exactly one label key and one feature key holding a
            square matrix.
        layer_sizes: Output node count of each layer. The first entry is
            replaced by the number of nodes, as in the official code.
            Default is ``(nodes, 100)``.
        pooling: Whether each layer pools its nodes. Default is
            ``(False, True)``.
        num_heads: Number of attention heads; must divide the node feature
            size. Default is 4.
        hidden_size: Feed-forward size of the transformer layers. Default is
            1024.
        dropout: Dropout of the transformer layers. Default is 0.1.
        pos_encoding: ``"none"`` or ``"identity"``. Default is ``"none"``.
        pos_embed_dim: Size of the identity embedding. Default is the number
            of nodes.
        orthogonal: Orthogonalize the initial cluster centres. Default is
            True.
        freeze_center: Keep the cluster centres fixed. Default is True.
        project_assignment: Use the projection score for the assignment.
            Default is True.

    Raises:
        ValueError: If the dataset does not have exactly one label key and
            one feature key, if the feature is not a square matrix, if the
            layer settings are inconsistent, or if a pooling layer asks for
            more orthogonal clusters than the node feature size.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.models import BrainNetworkTransformer
        >>> rng = np.random.default_rng(0)
        >>> samples = [
        ...     {
        ...         "patient_id": f"p{i}",
        ...         "connectivity": rng.uniform(-1, 1, (16, 16)).astype(np.float32),
        ...         "autism": i % 2,
        ...     }
        ...     for i in range(4)
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples=samples,
        ...     input_schema={"connectivity": "tensor"},
        ...     output_schema={"autism": "binary"},
        ...     dataset_name="bnt_demo",
        ... )
        >>> model = BrainNetworkTransformer(dataset, layer_sizes=(16, 4))
        >>> batch = next(iter(get_dataloader(dataset, batch_size=4)))
        >>> out = model(**batch)
        >>> sorted(out)
        ['logit', 'loss', 'y_prob', 'y_true']
        >>> tuple(out["y_prob"].shape)
        (4, 1)
        >>> [tuple(w.shape) for w in model.get_attention_weights()]
        [(4, 16, 16), (4, 16, 16)]
    """

    def __init__(
        self,
        dataset: SampleDataset,
        layer_sizes: Sequence[int] | None = None,
        pooling: Sequence[bool] = (False, True),
        num_heads: int = 4,
        hidden_size: int = 1024,
        dropout: float = TRANSFORMER_DROPOUT,
        pos_encoding: str = "none",
        pos_embed_dim: int | None = None,
        orthogonal: bool = True,
        freeze_center: bool = True,
        project_assignment: bool = True,
    ) -> None:
        super().__init__(dataset=dataset)
        if len(self.label_keys) != 1:
            raise ValueError("BrainNetworkTransformer supports exactly one label key.")
        if len(self.feature_keys) != 1:
            raise ValueError(
                "BrainNetworkTransformer supports exactly one feature key, got "
                f"{self.feature_keys}."
            )
        if pos_encoding not in ("none", "identity"):
            raise ValueError(
                f"pos_encoding must be 'none' or 'identity', got {pos_encoding!r}."
            )
        self.feature_key = self.feature_keys[0]
        self.node_num = self._infer_node_num()

        sizes = list(layer_sizes) if layer_sizes is not None else [self.node_num, 100]
        pooling = list(pooling)
        if len(sizes) != len(pooling):
            raise ValueError(
                f"layer_sizes has {len(sizes)} entries but pooling has {len(pooling)}."
            )
        # The first layer keeps the nodes; the official code overwrites its
        # size with the node count.
        sizes[0] = self.node_num
        for size, pools, previous in zip(sizes, pooling, [self.node_num] + sizes):
            if not pools and size != previous:
                raise ValueError(
                    "A layer without pooling keeps its node count; got "
                    f"layer_sizes={sizes} with pooling={pooling}."
                )
        self.layer_sizes = sizes
        self.pooling = pooling

        forward_dim = self.node_num
        self.pos_encoding = pos_encoding
        if pos_encoding == "identity":
            embed_dim = pos_embed_dim if pos_embed_dim is not None else self.node_num
            self.node_identity = nn.Parameter(torch.zeros(self.node_num, embed_dim))
            nn.init.kaiming_normal_(self.node_identity)
            forward_dim += embed_dim

        if orthogonal:
            for size, pools in zip(sizes, pooling):
                if pools and size > forward_dim:
                    raise ValueError(
                        f"A pooling layer asks for {size} orthogonal clusters, "
                        f"but each node has {forward_dim} features; pass "
                        f"layer_sizes with at most {forward_dim} clusters, for "
                        f"example layer_sizes=({self.node_num}, "
                        f"{min(16, forward_dim)})."
                    )
        in_sizes = [self.node_num] + sizes[:-1]
        self.attention_list = nn.ModuleList(
            TransPoolingEncoder(
                input_feature_size=forward_dim,
                input_node_num=in_sizes[i],
                hidden_size=hidden_size,
                output_node_num=size,
                pooling=pooling[i],
                num_heads=num_heads,
                dropout=dropout,
                orthogonal=orthogonal,
                freeze_center=freeze_center,
                project_assignment=project_assignment,
            )
            for i, size in enumerate(sizes)
        )
        self.dim_reduction = nn.Sequential(
            nn.Linear(forward_dim, REDUCED_NODE_DIM), nn.LeakyReLU()
        )
        self.embedding_dim = REDUCED_NODE_DIM * sizes[-1]
        first, second = CLASSIFIER_HIDDEN_DIMS
        self.fc = nn.Sequential(
            nn.Linear(self.embedding_dim, first),
            nn.LeakyReLU(),
            nn.Linear(first, second),
            nn.LeakyReLU(),
            nn.Linear(second, self.label_processor.output_size()),
        )

    def _infer_node_num(self) -> int:
        """Read the number of nodes from the first sample of the dataset.

        Returns:
            The size of the square connectivity matrix.

        Raises:
            ValueError: If no sample has the feature or it is not square.
        """
        for sample in self.dataset:
            if self.feature_key not in sample:
                continue
            shape = tuple(sample[self.feature_key].shape)
            if len(shape) != 2 or shape[0] != shape[1]:
                raise ValueError(
                    "BrainNetworkTransformer expects a square (nodes, nodes) "
                    f"matrix for {self.feature_key!r}, got shape {shape}."
                )
            return shape[0]
        raise ValueError(
            f"No sample in the dataset has the feature {self.feature_key!r}."
        )

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Run the model on a batch.

        Args:
            **kwargs: A batch from ``pyhealth.datasets.get_dataloader``: the
                connectivity of shape ``(batch, nodes, nodes)`` and,
                optionally, the label. Pass ``embed=True`` to also return the
                flattened node features fed to the classifier, and
                ``return_assignments=True`` to return the cluster assignment
                of each pooling layer.

        Returns:
            A dict with ``y_prob`` and ``logit`` of shape
            ``(batch, output_size)``, ``loss`` (scalar) and ``y_true`` when
            the batch has the label, ``embed`` of shape
            ``(batch, embedding_dim)`` and ``assignments`` (a list with one
            ``(batch, nodes, clusters)`` tensor per pooling layer) when
            requested.

        Raises:
            ValueError: If the matrix of the batch does not have the node
                count of the dataset.
        """
        # Cast to the dtype of the weights (float32 unless the model was cast).
        dtype = self.dim_reduction[0].weight.dtype
        x = kwargs[self.feature_key].to(self.device, dtype=dtype)
        if x.dim() != 3 or tuple(x.shape[1:]) != (self.node_num, self.node_num):
            raise ValueError(
                f"Expected a batch of ({self.node_num}, {self.node_num}) "
                f"matrices, got shape {tuple(x.shape)}."
            )
        batch_size = x.shape[0]
        if self.pos_encoding == "identity":
            identity = self.node_identity.expand(batch_size, -1, -1)
            x = torch.cat([x, identity], dim=-1)

        assignments = []
        for layer in self.attention_list:
            x, assignment = layer(x)
            if assignment is not None:
                assignments.append(assignment)
        emb = self.dim_reduction(x).reshape(batch_size, -1)
        logits = self.fc(emb)

        results = {
            "y_prob": self.label_processor.activation(logits),
            "logit": logits,
        }
        # Inference batches may come without labels; loss needs them.
        if self.label_keys[0] in kwargs:
            y_true = kwargs[self.label_keys[0]].to(self.device)
            results["loss"] = self.label_processor.loss(logits, y_true)
            results["y_true"] = y_true
        if kwargs.get("embed", False):
            results["embed"] = emb
        if kwargs.get("return_assignments", False):
            results["assignments"] = assignments
        return results

    def get_attention_weights(self) -> list[torch.Tensor | None]:
        """Attention weights of each layer for the last forward pass.

        Returns:
            One ``(batch, nodes, nodes)`` tensor per layer, averaged over
            heads, or None for a layer that has not run yet.
        """
        return [layer.get_attention_weights() for layer in self.attention_list]
