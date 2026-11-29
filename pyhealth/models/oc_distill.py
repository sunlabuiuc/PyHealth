"""OC-Distill: ontology-aware contrastive learning with cross-modal distillation.

Implements *OC-Distill: Ontology-aware Contrastive Learning with Cross-Modal
Distillation for ICU Risk Prediction* (Liang et al., MLHC 2026,
https://arxiv.org/abs/2604.16878), ported from the authors' code at
https://github.com/the-chen-lab/OC-Distill.

OC-Distill trains a vitals-only ICU risk model in two stages:

1. **Ontology-aware contrastive pretraining** (:meth:`OCDistill.pretrain`).
   A transformer encoder of the hourly vital signs is pretrained with
   SimCLR-style augmentations and an NT-Xent loss whose negatives are
   down-weighted by ``(1 - s)^gamma``, where ``s`` is the similarity of the
   two patients' ICD-9 diagnoses on the ICD hierarchy
   (:func:`patient_similarity`). Clinically similar patients are therefore
   pushed apart less.
2. **Cross-modal distillation.** A multimodal teacher
   (:class:`OCDistillTeacher`: vitals transformer plus Bio_ClinicalBERT on
   the clinical notes, fused by addition) is trained on the labels; the
   pretrained student (:class:`OCDistill`) is then fine-tuned on the labels
   plus the teacher's temperature-scaled predictions. At inference the
   student only needs the vital signs.

Both models are regular PyHealth models: they read the samples of
:class:`~pyhealth.tasks.OCDistillMortalityMIMIC3` or
:class:`~pyhealth.tasks.OCDistillLengthOfStayMIMIC3` and train with
:class:`~pyhealth.trainer.Trainer`.

Contributor: Jinyang Jin (NetID: jj39)
"""

from collections.abc import Callable, Iterable, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ..datasets import SampleDataset
from .base_model import BaseModel

ICD9_ROOT = "001-999.99"


# ---------------------------------------------------------------------- #
# Building blocks
# ---------------------------------------------------------------------- #
class VitalsTransformerEncoder(nn.Module):
    """Transformer encoder of an hourly vital-sign series (the paper's encoder).

    Linear input projection, learned positional embeddings, a stack of
    transformer encoder layers, mean pooling over time and a linear output
    projection.

    Args:
        input_dim: Number of input channels per time step (24 in the paper:
            12 vitals and their masks).
        hidden_dim: Transformer width. Default 768.
        n_heads: Attention heads. Default 4.
        n_layers: Transformer layers. Default 2.
        dropout: Dropout of the transformer layers. Default 0.3.
        output_dim: Size of the output embedding. Default 768.
        max_len: Maximum number of time steps. Default 10000, as in the
            authors' code (it accounts for 7.7M of the 19.3M parameters).

    Examples:
        >>> encoder = VitalsTransformerEncoder(24, hidden_dim=32, output_dim=16)
        >>> encoder(torch.randn(2, 48, 24)).shape
        torch.Size([2, 16])
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 768,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.3,
        output_dim: int = 768,
        max_len: int = 10000,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.pos_emb = nn.Embedding(max_len, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=n_heads, dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.proj = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encodes a batch of series.

        Args:
            x: Tensor of shape ``[batch, time, input_dim]``.

        Returns:
            Tensor of shape ``[batch, output_dim]``.
        """
        positions = torch.arange(x.size(1), device=x.device)
        h = self.input_proj(x) + self.pos_emb(positions).unsqueeze(0)
        h = self.encoder(h)
        return self.proj(h.mean(dim=1))


class RiskHead(nn.Module):
    """The paper's prediction head: ``in -> 256 -> 128 -> out`` MLP.

    Args:
        input_dim: Embedding size.
        output_dim: Number of logits.
        dropout: Dropout after each hidden layer. Default 0.3.

    Examples:
        >>> RiskHead(16, 3)(torch.randn(2, 16)).shape
        torch.Size([2, 3])
    """

    def __init__(self, input_dim: int, output_dim: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns logits of shape ``[batch, output_dim]``."""
        return self.net(x)


class ProjectionHead(nn.Module):
    """Non-linear projection head used only during contrastive pretraining.

    Args:
        input_dim: Embedding size. Default 768.
        proj_dim: Output size. Default 128.
        hidden_dim: Hidden size. Default 2048.

    Examples:
        >>> ProjectionHead(16, proj_dim=8, hidden_dim=32)(torch.randn(2, 16)).shape
        torch.Size([2, 8])
    """

    def __init__(
        self, input_dim: int = 768, proj_dim: int = 128, hidden_dim: int = 2048
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, proj_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns projections of shape ``[batch, proj_dim]``."""
        return self.net(x)


class ClinicalTextEncoder(nn.Module):
    """Encodes notes with a Hugging Face encoder, chunked as in the paper.

    Each note is split into chunks of ``max_length`` tokens, every chunk is
    encoded, and the ``[CLS]`` embeddings of a note's chunks are averaged.

    Args:
        model_name: Hugging Face model name or local path. Default
            ``"emilyalsentzer/Bio_ClinicalBERT"``.
        max_length: Tokens per chunk. Default 512.
        max_chunks: Maximum chunks per note (None keeps all, as the paper).

    Examples:
        >>> encoder = ClinicalTextEncoder()  # doctest: +SKIP
        >>> encoder(["pt intubated overnight", ""]).shape  # doctest: +SKIP
        torch.Size([2, 768])
    """

    def __init__(
        self,
        model_name: str = "emilyalsentzer/Bio_ClinicalBERT",
        max_length: int = 512,
        max_chunks: int | None = None,
    ) -> None:
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.max_length = max_length
        self.max_chunks = max_chunks
        self.output_dim = self.model.config.hidden_size

    def forward(self, texts: Sequence[str]) -> torch.Tensor:
        """Encodes a batch of notes.

        Args:
            texts: One string per sample; empty strings are allowed.

        Returns:
            Tensor of shape ``[batch, hidden_size]``.
        """
        device = next(self.model.parameters()).device
        ids, masks, owners = [], [], []
        for index, text in enumerate(texts):
            tokens = self.tokenizer(
                text if isinstance(text, str) and text else " ",
                truncation=True,
                padding="max_length",
                max_length=self.max_length,
                return_overflowing_tokens=True,
                return_tensors="pt",
            )
            chunk_ids = tokens["input_ids"][: self.max_chunks]
            ids.append(chunk_ids)
            masks.append(tokens["attention_mask"][: self.max_chunks])
            owners.append(torch.full((chunk_ids.size(0),), index, dtype=torch.long))
        owner = torch.cat(owners).to(device)
        out = self.model(
            input_ids=torch.cat(ids).to(device),
            attention_mask=torch.cat(masks).to(device),
        )
        cls = out.last_hidden_state[:, 0, :]
        pooled = cls.new_zeros(len(texts), cls.size(1)).index_add_(0, owner, cls)
        counts = torch.bincount(owner, minlength=len(texts)).clamp(min=1)
        return pooled / counts.unsqueeze(1).to(cls.dtype)


class VitalsNormalizer(nn.Module):
    """Z-scores the value channels of a ``[values | masks]`` series.

    The statistics are buffers (saved with the model) fitted on the observed
    entries (mask 1) of a dataset by :meth:`fit`; mask channels pass through.

    Args:
        n_value_channels: Number of leading value channels.

    Examples:
        >>> normalizer = VitalsNormalizer(1)
        >>> series = torch.tensor([[1.0, 1.0], [3.0, 1.0], [99.0, 0.0]])
        >>> normalizer.fit([series])
        >>> normalizer(series)[:2]
        tensor([[-1.,  1.],
                [ 1.,  1.]])
    """

    def __init__(self, n_value_channels: int) -> None:
        super().__init__()
        self.n_value_channels = n_value_channels
        self.register_buffer("mean", torch.zeros(n_value_channels))
        self.register_buffer("std", torch.ones(n_value_channels))

    @torch.no_grad()
    def fit(self, series: Iterable[torch.Tensor]) -> None:
        """Fits mean and std per value channel on observed entries.

        Args:
            series: Iterable of ``[time, channels]`` tensors. When the series
                has mask channels (twice as many channels as values), only
                entries with mask 1 are used.
        """
        n = self.n_value_channels
        total = torch.zeros(n, dtype=torch.float64)
        total_sq = torch.zeros(n, dtype=torch.float64)
        count = torch.zeros(n, dtype=torch.float64)
        for x in series:
            x = torch.as_tensor(x, dtype=torch.float64).reshape(-1, x.shape[-1])
            values = x[:, :n]
            weight = (
                x[:, n : 2 * n] if x.shape[-1] >= 2 * n else torch.ones_like(values)
            )
            total += (values * weight).sum(0)
            total_sq += (values.pow(2) * weight).sum(0)
            count += weight.sum(0)
        mean = total / count.clamp(min=1)
        var = total_sq / count.clamp(min=1) - mean.pow(2)
        std = var.clamp(min=0).sqrt()
        self.mean.copy_(torch.where(count > 0, mean, 0.0).float())
        self.std.copy_(torch.where(std > 1e-6, std, 1.0).float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns ``x`` with its value channels standardized."""
        n = self.n_value_channels
        values = (x[..., :n] - self.mean) / self.std
        return torch.cat([values, x[..., n:]], dim=-1)


# ---------------------------------------------------------------------- #
# Contrastive pretraining utilities
# ---------------------------------------------------------------------- #
def augment_vitals(
    x: torch.Tensor,
    n_value_channels: int,
    jitter_sigma: float = 0.01,
    time_mask_p: float = 0.2,
    feature_mask_p: float = 0.2,
) -> torch.Tensor:
    """Applies the paper's three vital-sign augmentations to a batch.

    1. Gaussian jitter on observed values (mask 1).
    2. Random time masking: whole time steps set to 0.
    3. Random feature masking: a variable's values and mask set to 0 for the
       whole series.

    Args:
        x: ``[batch, time, 2 * n_value_channels]`` series (values, masks).
        n_value_channels: Number of value channels.
        jitter_sigma: Standard deviation of the jitter. Default 0.01.
        time_mask_p: Probability of masking a time step. Default 0.2.
        feature_mask_p: Probability of dropping a variable. Default 0.2.

    Returns:
        The augmented batch, same shape as ``x``.

    Examples:
        >>> x = torch.ones(2, 5, 6)
        >>> augment_vitals(x, 3).shape
        torch.Size([2, 5, 6])
    """
    n = n_value_channels
    values, masks = x[..., :n], x[..., n : 2 * n]
    values = values + jitter_sigma * torch.randn_like(values) * masks
    keep_feature = (torch.rand(x.size(0), 1, n, device=x.device) >= feature_mask_p).to(
        x.dtype
    )
    values, masks = values * keep_feature, masks * keep_feature
    out = torch.cat([values, masks, x[..., 2 * n :]], dim=-1)
    keep_time = torch.rand(x.size(0), x.size(1), 1, device=x.device) >= time_mask_p
    return out * keep_time.to(x.dtype)


def ontology_weighted_nt_xent(
    z1: torch.Tensor,
    z2: torch.Tensor,
    tau: float = 1.0,
    similarity: torch.Tensor | None = None,
    gamma: float = 1.0,
) -> torch.Tensor:
    """Ontology-weighted NT-Xent loss (the paper's L_OW-NTXent).

    The two views of a patient are positives; every other view in the batch
    is a negative whose term in the denominator is weighted by
    ``(1 - s_ij)^gamma``, with ``s_ij`` the similarity of the two patients.
    Without ``similarity`` this is the plain SimCLR NT-Xent loss.

    Args:
        z1: ``[batch, dim]`` projections of the first views.
        z2: ``[batch, dim]`` projections of the second views.
        tau: Temperature. Default 1.0, as in the paper.
        similarity: Optional ``[batch, batch]`` patient similarity in [0, 1].
        gamma: Exponent of the weight. Default 1.0 (the paper uses 5).

    Returns:
        The scalar loss.

    Examples:
        >>> z = torch.randn(4, 8)
        >>> s = torch.zeros(4, 4)
        >>> torch.allclose(
        ...     ontology_weighted_nt_xent(z, z + 0.1, similarity=s),
        ...     ontology_weighted_nt_xent(z, z + 0.1))
        True
    """
    batch = z1.size(0)
    z = F.normalize(torch.cat([z1, z2], dim=0), dim=1)
    logits = z @ z.T / tau
    n = 2 * batch
    index = torch.arange(n, device=z.device)
    positive = torch.cat([index[batch:], index[:batch]])

    negative = ~torch.eye(n, dtype=torch.bool, device=z.device)
    negative[index, positive] = False
    weight = negative.to(logits.dtype)
    if similarity is not None:
        patient = index % batch
        pair_weight = (1.0 - similarity.to(logits.dtype)).clamp(min=0).pow(gamma)
        weight = weight * pair_weight[patient][:, patient]

    positive_logits = logits[index, positive]
    # log(exp(pos) + sum_k w_k exp(l_k)), computed stably.
    log_weight = torch.where(
        weight > 0, weight.log(), torch.full_like(weight, -torch.inf)
    )
    terms = torch.cat([positive_logits.unsqueeze(1), logits + log_weight], dim=1)
    return (torch.logsumexp(terms, dim=1) - positive_logits).mean()


def icd9_code_paths() -> Callable[[str], list[str]]:
    """Returns a function giving an ICD-9-CM code and its ancestors.

    Uses the ICD-9-CM hierarchy of :mod:`pyhealth.medcode` (downloaded on
    first use). MIMIC-III codes without a dot (``"4280"``) are standardized
    (``"428.0"``); unknown codes return just themselves.

    Returns:
        A function mapping a code to the list of nodes on its path to the
        root, including the code.

    Examples:
        >>> paths = icd9_code_paths()  # doctest: +SKIP
        >>> paths("4280")  # doctest: +SKIP
        ['428.0', '428', '420-429.99', '390-459.99', '001-999.99']
    """
    from ..medcode import InnerMap

    icd9 = InnerMap.load("ICD9CM")

    def paths(code: str) -> list[str]:
        standard = icd9.standardize(str(code))
        if standard not in icd9:
            return [str(code)]
        return [standard, *icd9.get_ancestors(standard)]

    return paths


def code_similarity_matrix(
    codes: Sequence[str | None],
    code_paths: Callable[[str], Iterable[str]],
    root: str = ICD9_ROOT,
) -> torch.Tensor:
    """Pairwise similarity of codes on a hierarchy (the paper's ``s(a, b)``).

    ``s(a, b) = |P(a) ∩ P(b)| / |P(a) ∪ P(b)|``, where ``P(c)`` is the set of
    nodes from ``c`` up to (but excluding) ``root``. Identical codes score 1;
    codes sharing only the root score 0. ``None`` entries (e.g. padding
    tokens) have an empty path and score 0 with everything.

    Args:
        codes: The codes, e.g. a vocabulary in index order.
        code_paths: Function returning a code and its ancestors.
        root: The root node, excluded from the paths.

    Returns:
        A ``[len(codes), len(codes)]`` float tensor.

    Examples:
        >>> tree = {"a1": ["a1", "a", "r"], "a2": ["a2", "a", "r"],
        ...         "b1": ["b1", "b", "r"]}
        >>> code_similarity_matrix(["a1", "a2", "b1"], tree.get, root="r")
        tensor([[1.0000, 0.3333, 0.0000],
                [0.3333, 1.0000, 0.0000],
                [0.0000, 0.0000, 1.0000]])
    """
    node_index: dict[str, int] = {}
    rows, cols = [], []
    for row, code in enumerate(codes):
        if code is None:
            continue
        for node in set(code_paths(code)) - {root}:
            rows.append(row)
            cols.append(node_index.setdefault(node, len(node_index)))
    membership = torch.zeros(len(codes), max(len(node_index), 1))
    if rows:
        membership[torch.tensor(rows), torch.tensor(cols)] = 1.0
    shared = membership @ membership.T
    sizes = membership.sum(1)
    union = sizes.unsqueeze(0) + sizes.unsqueeze(1) - shared
    return torch.where(union > 0, shared / union.clamp(min=1), 0.0)


def patient_similarity(
    codes: torch.Tensor,
    method: str = "ontology",
    code_similarity: torch.Tensor | None = None,
    min_index: int = 2,
) -> torch.Tensor:
    """Pairwise patient similarity from their diagnosis codes.

    * ``"ontology"`` (the paper's ``Sim(A, B)``): best-match average,
      ``0.5 * (mean_{a in A} max_{b in B} s(a, b) + mean_{b in B} max_{a in A}
      s(a, b))`` with ``s`` from :func:`code_similarity_matrix`.
    * ``"flat"`` (the paper's flat-diagnosis baseline): Jaccard similarity of
      the code sets.

    Patients without codes have similarity 0 with everyone.

    Args:
        codes: ``[batch, length]`` code indices; indices below ``min_index``
            (padding and unknown tokens) are ignored.
        method: ``"ontology"`` or ``"flat"``.
        code_similarity: ``[vocab, vocab]`` code similarity, needed for
            ``"ontology"``.
        min_index: Smallest index of a real code. Default 2, as
            :class:`~pyhealth.processors.SequenceProcessor` reserves 0 for
            ``<pad>`` and 1 for ``<unk>``.

    Returns:
        A ``[batch, batch]`` similarity tensor.

    Examples:
        >>> codes = torch.tensor([[2, 3], [2, 0], [4, 0]])
        >>> patient_similarity(codes, method="flat")
        tensor([[1.0000, 0.5000, 0.0000],
                [0.5000, 1.0000, 0.0000],
                [0.0000, 0.0000, 1.0000]])
    """
    if method not in ("ontology", "flat"):
        raise ValueError("method must be 'ontology' or 'flat'")
    codes = codes.long()
    valid = codes >= min_index
    batch = codes.size(0)
    present = torch.unique(codes[valid])
    if present.numel() == 0:
        return torch.zeros(batch, batch, device=codes.device)
    # Codes of the batch, re-indexed 0..u-1 (-1 for ignored entries).
    local = torch.full_like(codes, -1)
    local[valid] = torch.searchsorted(present, codes[valid])
    multi_hot = torch.zeros(batch, present.numel(), device=codes.device)
    rows = torch.arange(batch, device=codes.device).unsqueeze(1).expand_as(codes)
    multi_hot[rows[valid], local[valid]] = 1.0
    counts = multi_hot.sum(1)
    has_codes = counts > 0

    if method == "flat":
        shared = multi_hot @ multi_hot.T
        union = counts.unsqueeze(0) + counts.unsqueeze(1) - shared
        return torch.where(union > 0, shared / union.clamp(min=1), 0.0)

    if code_similarity is None:
        raise ValueError("method='ontology' needs code_similarity")
    sim = code_similarity.to(codes.device)[present][:, present]
    # best[j, a]: similarity of code a to its best match among patient j's codes.
    best = torch.zeros(batch, present.numel(), device=codes.device)
    for position in range(codes.size(1)):
        column = local[:, position]
        has = column >= 0
        if has.any():
            best[has] = torch.maximum(best[has], sim[:, column[has]].T)
    # total[i, j] = sum over codes a of patient i of best[j, a].
    total = multi_hot @ best.T
    safe = counts.clamp(min=1)
    out = 0.5 * (total / safe.unsqueeze(1) + total.T / safe.unsqueeze(0))
    both = has_codes.unsqueeze(0) & has_codes.unsqueeze(1)
    return torch.where(both, out, 0.0)


# ---------------------------------------------------------------------- #
# Models
# ---------------------------------------------------------------------- #
class _OCDistillBase(BaseModel):
    """Shared vitals handling and supervised loss of OC-Distill models."""

    def __init__(
        self,
        dataset: SampleDataset,
        vitals_key: str,
        n_value_channels: int | None,
        normalize_vitals: bool,
        pos_weight: float | None,
    ) -> None:
        super().__init__(dataset=dataset)
        if vitals_key not in self.feature_keys:
            raise ValueError(
                f"vitals_key {vitals_key!r} is not an input of the dataset"
            )
        if len(self.label_keys) != 1:
            raise ValueError(f"{type(self).__name__} supports exactly one label")
        self.vitals_key = vitals_key
        self.label_key = self.label_keys[0]
        self.input_dim = int(dataset.input_processors[vitals_key].size())
        self.n_value_channels = (
            self.input_dim // 2 if n_value_channels is None else n_value_channels
        )
        self.pos_weight = pos_weight
        self.normalizer: VitalsNormalizer | None = None
        if normalize_vitals:
            self.normalizer = VitalsNormalizer(self.n_value_channels)
            self.normalizer.fit(dataset[i][vitals_key] for i in range(len(dataset)))

    def _vitals(self, kwargs: dict[str, Any]) -> torch.Tensor:
        x = torch.as_tensor(kwargs[self.vitals_key], dtype=torch.float32)
        x = x.to(self.device)
        return self.normalizer(x) if self.normalizer is not None else x

    def _hard_loss(self, logits: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        if self.mode == "binary" and self.pos_weight is not None:
            weight = torch.tensor([self.pos_weight], device=logits.device)
            return F.binary_cross_entropy_with_logits(
                logits, y_true.float().view_as(logits), pos_weight=weight
            )
        return self.label_processor.loss(logits, y_true)

    def _results(
        self,
        logits: torch.Tensor,
        embedding: torch.Tensor,
        kwargs: dict[str, Any],
    ) -> dict[str, torch.Tensor]:
        results = {
            "logit": logits,
            "y_prob": self.label_processor.activation(logits),
        }
        if self.label_key in kwargs:
            y_true = torch.as_tensor(kwargs[self.label_key]).to(self.device)
            results["y_true"] = y_true
            results["loss"] = self._hard_loss(logits, y_true)
        if kwargs.get("embed", False):
            results["embed"] = embedding
        return results


class OCDistillTeacher(_OCDistillBase):
    """Multimodal OC-Distill teacher: vital signs plus clinical notes.

    A vitals transformer and a clinical text encoder (Bio_ClinicalBERT,
    fine-tuned end to end) embed the two modalities into the same space; the
    embeddings are summed and passed to the prediction head, as in the
    paper's teacher. Use it with :meth:`OCDistill.set_teacher` to distill
    into a vitals-only student.

    Args:
        dataset: The task's :class:`~pyhealth.datasets.SampleDataset`, e.g.
            from :class:`~pyhealth.tasks.OCDistillMortalityMIMIC3`. Vitals
            normalization statistics are fitted on it, so pass the training
            split.
        vitals_key: Input key of the ``[T, 2 * n]`` vitals series.
        notes_key: Input key of the note text.
        hidden_dim: Vitals transformer width. Default 768.
        n_heads: Attention heads. Default 4.
        n_layers: Transformer layers. Default 2.
        dropout: Dropout. Default 0.3.
        max_len: Maximum series length. Default 10000.
        text_model_name: Hugging Face name or path of the text encoder.
            Default ``"emilyalsentzer/Bio_ClinicalBERT"``.
        max_text_length: Tokens per note chunk. Default 512.
        max_text_chunks: Maximum chunks per note; None (default) keeps all.
        n_value_channels: Value channels of the vitals series; default half
            of its channels (the rest are masks).
        normalize_vitals: Whether to z-score the vital values. Default True.
        pos_weight: Optional positive-class weight of the binary loss (the
            paper uses ``#negatives / #positives`` of the training set).

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> samples = [
        ...     {"patient_id": f"p{i}", "vitals": [[0.0, 1.0]] * 4,
        ...      "notes": "stable", "mortality": i % 2}
        ...     for i in range(4)
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples, {"vitals": "tensor", "notes": "text"},
        ...     {"mortality": "binary"})
        >>> teacher = OCDistillTeacher(dataset, hidden_dim=32)  # doctest: +SKIP
    """

    def __init__(
        self,
        dataset: SampleDataset,
        vitals_key: str = "vitals",
        notes_key: str = "notes",
        hidden_dim: int = 768,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.3,
        max_len: int = 10000,
        text_model_name: str = "emilyalsentzer/Bio_ClinicalBERT",
        max_text_length: int = 512,
        max_text_chunks: int | None = None,
        n_value_channels: int | None = None,
        normalize_vitals: bool = True,
        pos_weight: float | None = None,
    ) -> None:
        super().__init__(
            dataset, vitals_key, n_value_channels, normalize_vitals, pos_weight
        )
        if notes_key not in self.feature_keys:
            raise ValueError(f"notes_key {notes_key!r} is not an input of the dataset")
        self.notes_key = notes_key
        self.text_encoder = ClinicalTextEncoder(
            text_model_name, max_length=max_text_length, max_chunks=max_text_chunks
        )
        embedding_dim = self.text_encoder.output_dim
        self.vitals_encoder = VitalsTransformerEncoder(
            self.input_dim,
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            n_layers=n_layers,
            dropout=dropout,
            output_dim=embedding_dim,
            max_len=max_len,
        )
        self.head = RiskHead(embedding_dim, self.label_processor.output_size(), dropout)

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Predicts from vitals and notes.

        Args:
            **kwargs: A batch from :func:`~pyhealth.datasets.get_dataloader`,
                with the vitals, notes and (optionally) label keys. Pass
                ``embed=True`` to also return the fused embedding.

        Returns:
            A dict with ``logit``, ``y_prob`` and, when the label is given,
            ``loss`` and ``y_true``.
        """
        h_vitals = self.vitals_encoder(self._vitals(kwargs))
        h_notes = self.text_encoder(list(kwargs[self.notes_key]))
        fused = h_vitals + h_notes
        return self._results(self.head(fused), fused, kwargs)


class OCDistill(_OCDistillBase):
    """OC-Distill vitals-only student with ontology-aware pretraining.

    The model predicts from the hourly vital signs alone. It is trained in
    two stages (Liang et al., MLHC 2026):

    1. :meth:`pretrain` its encoder with the ontology-weighted contrastive
       loss, which uses the ICD-9 codes of the batch (``codes_key``).
    2. Fine-tune it with :class:`~pyhealth.trainer.Trainer` on the labels.
       After :meth:`set_teacher`, the training loss adds
       ``lambda_distill`` times a distillation loss towards the frozen
       teacher's predictions at temperature ``distill_temperature``: binary
       cross-entropy on the sigmoid targets for binary labels, KL divergence
       of the softmax for multiclass labels, as in the authors' code.

    Args:
        dataset: The task's :class:`~pyhealth.datasets.SampleDataset`.
            Vitals normalization statistics are fitted on it, so pass the
            training split.
        vitals_key: Input key of the ``[T, 2 * n]`` vitals series.
        codes_key: Input key of the diagnosis code sequence used by
            :meth:`pretrain`; None if the dataset has none.
        hidden_dim: Transformer width. Default 768.
        n_heads: Attention heads. Default 4.
        n_layers: Transformer layers. Default 2.
        dropout: Dropout. Default 0.3.
        embedding_dim: Encoder output size. Default 768.
        max_len: Maximum series length. Default 10000.
        proj_dim: Contrastive projection size. Default 128.
        proj_hidden_dim: Contrastive projection hidden size. Default 2048.
        lambda_distill: Weight of the distillation loss. Default 2.0.
        distill_temperature: Distillation temperature. Default 1.0.
        n_value_channels: Value channels of the vitals series; default half
            of its channels (the rest are masks).
        normalize_vitals: Whether to z-score the vital values. Default True.
        pos_weight: Optional positive-class weight of the binary loss.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> samples = [
        ...     {"patient_id": f"p{i}", "vitals": [[float(i), 1.0]] * 4,
        ...      "icd_codes": ["4280", "5849"][: i % 2 + 1], "mortality": i % 2}
        ...     for i in range(4)
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples, {"vitals": "tensor", "icd_codes": "sequence"},
        ...     {"mortality": "binary"})
        >>> model = OCDistill(dataset, hidden_dim=16, embedding_dim=16,
        ...                   proj_dim=8, proj_hidden_dim=16)
        >>> batch = next(iter(get_dataloader(dataset, batch_size=4)))
        >>> model(**batch)["y_prob"].shape
        torch.Size([4, 1])
    """

    SIMILARITY_METHODS = ("ontology", "flat", "none")

    def __init__(
        self,
        dataset: SampleDataset,
        vitals_key: str = "vitals",
        codes_key: str | None = "icd_codes",
        hidden_dim: int = 768,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.3,
        embedding_dim: int = 768,
        max_len: int = 10000,
        proj_dim: int = 128,
        proj_hidden_dim: int = 2048,
        lambda_distill: float = 2.0,
        distill_temperature: float = 1.0,
        n_value_channels: int | None = None,
        normalize_vitals: bool = True,
        pos_weight: float | None = None,
    ) -> None:
        super().__init__(
            dataset, vitals_key, n_value_channels, normalize_vitals, pos_weight
        )
        if codes_key is not None and codes_key not in self.feature_keys:
            raise ValueError(f"codes_key {codes_key!r} is not an input of the dataset")
        if distill_temperature <= 0:
            raise ValueError("distill_temperature must be positive")
        self.codes_key = codes_key
        self.lambda_distill = lambda_distill
        self.distill_temperature = distill_temperature
        self.encoder = VitalsTransformerEncoder(
            self.input_dim,
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            n_layers=n_layers,
            dropout=dropout,
            output_dim=embedding_dim,
            max_len=max_len,
        )
        self.projector = ProjectionHead(embedding_dim, proj_dim, proj_hidden_dim)
        self.head = RiskHead(embedding_dim, self.label_processor.output_size(), dropout)
        self.teacher: BaseModel | None = None
        self.teacher_cache_key: str | None = None
        self._teacher_cache: dict[Any, torch.Tensor] = {}

    # -------------------------------------------------------------- #
    # Teacher
    # -------------------------------------------------------------- #
    def set_teacher(
        self, teacher: BaseModel | None, cache_key: str | None = None
    ) -> None:
        """Attaches a trained teacher for distillation (None removes it).

        The teacher is frozen and kept in eval mode. It must predict the same
        label, e.g. an :class:`OCDistillTeacher` trained on the same task.

        Args:
            teacher: The trained teacher model, or None.
            cache_key: Optional batch key identifying each sample (e.g.
                ``"stay_id"`` of the OC-Distill tasks). The teacher's logits
                are then computed once per sample and reused in later epochs,
                as the paper precomputes them; without it, the teacher runs
                on every batch.
        """
        if teacher is not None:
            if (
                teacher.label_processor.output_size()
                != self.label_processor.output_size()
            ):
                raise ValueError("teacher and student predict different label sizes")
            teacher.eval()
            for parameter in teacher.parameters():
                parameter.requires_grad_(False)
            teacher.to(self.device)
        self.teacher = teacher
        self.teacher_cache_key = cache_key
        self._teacher_cache = {}

    @torch.no_grad()
    def _teacher_logits(self, kwargs: dict[str, Any]) -> torch.Tensor:
        """The teacher's logits for a batch, from the cache when possible."""
        self.teacher.eval()
        ids = kwargs.get(self.teacher_cache_key) if self.teacher_cache_key else None
        if ids is not None and all(i in self._teacher_cache for i in ids):
            return torch.stack([self._teacher_cache[i] for i in ids]).to(self.device)
        teacher_kwargs = {k: v for k, v in kwargs.items() if k != "embed"}
        logits = self.teacher(**teacher_kwargs)["logit"]
        if ids is not None:
            for i, row in zip(ids, logits.detach().cpu()):
                self._teacher_cache[i] = row
        return logits

    def distillation_loss(
        self, student_logits: torch.Tensor, teacher_logits: torch.Tensor
    ) -> torch.Tensor:
        """The paper's distillation loss between student and teacher logits.

        Args:
            student_logits: ``[batch, k]`` student logits.
            teacher_logits: ``[batch, k]`` teacher logits.

        Returns:
            Scalar loss: binary cross-entropy on temperature-scaled sigmoid
            targets (clamped to [1e-4, 1 - 1e-4]) for binary labels, or the
            batch-mean KL divergence of temperature-scaled softmaxes.
        """
        t = self.distill_temperature
        teacher_logits = teacher_logits.detach()
        if self.mode == "binary":
            target = torch.sigmoid(teacher_logits / t).clamp(1e-4, 1 - 1e-4)
            return F.binary_cross_entropy_with_logits(student_logits / t, target)
        target = torch.softmax(teacher_logits / t, dim=-1)
        return F.kl_div(
            torch.log_softmax(student_logits / t, dim=-1), target, reduction="batchmean"
        )

    # -------------------------------------------------------------- #
    # Forward
    # -------------------------------------------------------------- #
    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Predicts from the vital signs only.

        Args:
            **kwargs: A batch from :func:`~pyhealth.datasets.get_dataloader`.
                When training with a teacher attached, the batch must also
                hold the teacher's inputs (e.g. notes). Pass ``embed=True``
                to also return the encoder embedding.

        Returns:
            A dict with ``logit`` and ``y_prob`` and, when the label is
            given, ``y_true`` and ``loss``. While training with a teacher,
            ``loss`` is ``hard + lambda_distill * distill`` and the parts are
            returned as ``loss_hard`` and ``loss_distill``.
        """
        embedding = self.encoder(self._vitals(kwargs))
        logits = self.head(embedding)
        results = self._results(logits, embedding, kwargs)
        if (
            self.training
            and self.teacher is not None
            and self.lambda_distill > 0
            and "loss" in results
        ):
            distill = self.distillation_loss(logits, self._teacher_logits(kwargs))
            results["loss_hard"] = results["loss"].detach()
            results["loss_distill"] = distill.detach()
            results["loss"] = results["loss"] + self.lambda_distill * distill
        return results

    def train(self, mode: bool = True) -> "OCDistill":
        """Sets training mode, keeping an attached teacher in eval mode."""
        super().train(mode)
        if self.teacher is not None:
            self.teacher.eval()
        return self

    # -------------------------------------------------------------- #
    # Stage 1: ontology-aware contrastive pretraining
    # -------------------------------------------------------------- #
    def code_vocabulary(self) -> list[str | None]:
        """The diagnosis codes in index order (None for special tokens).

        Raises:
            ValueError: If the model has no ``codes_key``.
        """
        if self.codes_key is None:
            raise ValueError("the model has no codes_key")
        vocab = self.dataset.input_processors[self.codes_key].code_vocab
        codes: list[str | None] = [None] * len(vocab)
        for code, index in vocab.items():
            if code not in ("<pad>", "<unk>"):
                codes[index] = str(code)
        return codes

    def pretrain(
        self,
        dataloader: Iterable[dict[str, Any]],
        epochs: int = 100,
        lr: float = 1e-4,
        similarity: str = "ontology",
        gamma: float = 5.0,
        tau: float = 1.0,
        code_paths: Callable[[str], Iterable[str]] | None = None,
        code_similarity: torch.Tensor | None = None,
        max_grad_norm: float | None = 5.0,
        jitter_sigma: float = 0.01,
        time_mask_p: float = 0.2,
        feature_mask_p: float = 0.2,
        verbose: bool = True,
    ) -> list[float]:
        """Stage 1: contrastive pretraining of the vitals encoder.

        Each batch gets two augmented views per stay (:func:`augment_vitals`)
        and is trained with :func:`ontology_weighted_nt_xent`. The negatives
        are weighted by the batch's patient similarity: ``"ontology"`` (the
        paper's method, ICD hierarchy), ``"flat"`` (exact code overlap
        baseline) or ``"none"`` (plain SimCLR). The paper uses batches of
        4096, ``lr=1e-4``, ``tau=1``, ``gamma=5`` and 1000 epochs.

        Args:
            dataloader: Batches with the vitals and (unless ``"none"``) codes.
            epochs: Passes over the data. Default 100.
            lr: AdamW learning rate. Default 1e-4.
            similarity: ``"ontology"``, ``"flat"`` or ``"none"``.
            gamma: Exponent of the negative weights. Default 5.0.
            tau: Contrastive temperature. Default 1.0.
            code_paths: Function returning a code and its ancestors, for
                ``"ontology"``; default :func:`icd9_code_paths`.
            code_similarity: Precomputed ``[vocab, vocab]`` code similarity;
                computed from ``code_paths`` when None.
            max_grad_norm: Gradient clipping norm (None disables). Default 5.
            jitter_sigma: Augmentation jitter. Default 0.01.
            time_mask_p: Augmentation time-mask probability. Default 0.2.
            feature_mask_p: Augmentation feature-drop probability. Default 0.2.
            verbose: Whether to print the loss of every epoch.

        Returns:
            The mean loss of each epoch.
        """
        if similarity not in self.SIMILARITY_METHODS:
            raise ValueError(f"similarity must be one of {self.SIMILARITY_METHODS}")
        if similarity != "none" and self.codes_key is None:
            raise ValueError(f"similarity={similarity!r} needs a codes_key")
        if similarity == "ontology" and code_similarity is None:
            code_similarity = code_similarity_matrix(
                self.code_vocabulary(), code_paths or icd9_code_paths()
            )
        if code_similarity is not None:
            code_similarity = code_similarity.to(self.device)

        parameters = list(self.encoder.parameters()) + list(self.projector.parameters())
        optimizer = torch.optim.AdamW(parameters, lr=lr)
        history = []
        super().train(True)
        for epoch in range(epochs):
            losses = []
            for batch in dataloader:
                x = self._vitals(batch)
                if x.size(0) < 2:
                    continue
                sim = None
                if similarity != "none":
                    codes = torch.as_tensor(batch[self.codes_key]).to(self.device)
                    sim = patient_similarity(codes, similarity, code_similarity)
                views = [
                    augment_vitals(
                        x,
                        self.n_value_channels,
                        jitter_sigma,
                        time_mask_p,
                        feature_mask_p,
                    )
                    for _ in range(2)
                ]
                z1, z2 = (self.projector(self.encoder(v)) for v in views)
                loss = ontology_weighted_nt_xent(z1, z2, tau, sim, gamma)
                optimizer.zero_grad()
                loss.backward()
                if max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm)
                optimizer.step()
                losses.append(loss.item())
            history.append(sum(losses) / max(len(losses), 1))
            if verbose:
                print(f"pretrain epoch {epoch + 1}/{epochs}: loss {history[-1]:.4f}")
        self.eval()
        return history
