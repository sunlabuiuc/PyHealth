"""KeyClass: Weakly-Supervised Clinical Text Classification.

Implements KeyClass from "Classifying Unstructured Clinical Notes via
Automatic Weak Supervision" (Gao et al., MLHC 2022) within PyHealth's
``BaseModel`` interface, with optional NegEx-style clinical negation filtering
and configurable label aggregation (generative data programming vs. majority
vote).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import re
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from ..datasets import SampleDataset
from .base_model import BaseModel

DEFAULT_MAX_LENGTH = 256
POOLING_MODES = ("auto", "cls", "mean")
AGGREGATION_MODES = ("generative", "majority_vote")
DROPOUT_SETTINGS = (
    "hidden_dropout_prob",
    "attention_probs_dropout_prob",
    "dropout",
    "attention_dropout",
)

# Clinical negation and uncertainty cues for NegEx-style filtering.
NEGATION_CUES = (
    "no",
    "not",
    "denies",
    "denied",
    "deny",
    "negative for",
    "without",
    "rule out",
    "rules out",
    "ruled out",
    "r/o",
    "absence of",
    "free of",
    "no evidence of",
    "unlikely",
    "doubtful",
    "questionable",
)

_CLAUSE_BOUNDARY_RE = re.compile(r"[.;:!?\n]")
_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]{1,}")

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "were",
        "was",
        "are",
        "has",
        "have",
        "had",
        "been",
        "will",
        "would",
        "could",
        "should",
        "into",
        "onto",
        "upon",
        "about",
        "after",
        "before",
        "during",
        "patient",
        "patients",
        "history",
        "note",
        "notes",
        "clinical",
        "she",
        "her",
        "his",
        "him",
        "they",
        "their",
        "them",
        "there",
        "here",
        "when",
        "where",
        "which",
        "what",
        "who",
        "also",
        "well",
        "then",
        "than",
        "more",
        "most",
        "some",
        "such",
        "only",
        "other",
        "over",
        "under",
        "between",
        "per",
        "day",
        "days",
        "year",
        "years",
    }
)


def extract_candidate_keywords(
    texts: Sequence[str],
    ngram_range: tuple[int, int] = (1, 2),
    min_freq: int = 2,
    max_candidates: int = 2000,
) -> list[str]:
    """Extracts frequent candidate n-gram keywords from clinical texts.

    Args:
        texts: Unlabeled clinical note strings.
        ngram_range: Inclusive ``(min_n, max_n)`` n-gram order.
        min_freq: Minimum document frequency for a keyword to be retained.
        max_candidates: Maximum number of candidate keywords to return.

    Returns:
        List of candidate keyword strings ordered by descending document
        frequency.
    """
    min_n, max_n = ngram_range
    if min_n < 1 or max_n < min_n:
        raise ValueError(
            f"ngram_range must satisfy 1 <= min_n <= max_n, got {ngram_range}"
        )

    doc_counts: Counter[str] = Counter()
    for text in texts:
        tokens = [
            tok.lower()
            for tok in _WORD_RE.findall(text)
            if tok.lower() not in _STOPWORDS
        ]
        seen: set[str] = set()
        for n in range(min_n, max_n + 1):
            for i in range(len(tokens) - n + 1):
                gram = " ".join(tokens[i : i + n])
                if gram not in seen:
                    seen.add(gram)
                    doc_counts[gram] += 1

    filtered = [
        kw for kw, freq in doc_counts.most_common() if freq >= min_freq
    ]
    return filtered[:max_candidates]


def is_negated(
    text: str,
    match_start: int,
    window_tokens: int = 5,
    cues: Sequence[str] = NEGATION_CUES,
) -> bool:
    """Checks whether a keyword match is preceded by a clinical negation cue.

    Scans backward from ``match_start`` up to the nearest clause boundary
    (punctuation or newline) and checks the preceding ``window_tokens`` words
    for any phrase in ``cues``.

    Args:
        text: Full clinical note text.
        match_start: Character offset where the keyword match begins.
        window_tokens: Maximum number of preceding tokens to inspect.
        cues: Negation or uncertainty phrases.

    Returns:
        ``True`` if a negation cue appears in the preceding clause window.
    """
    prefix = text[:match_start].lower()
    # Restrict search to the current clause.
    boundary_matches = list(_CLAUSE_BOUNDARY_RE.finditer(prefix))
    if boundary_matches:
        prefix = prefix[boundary_matches[-1].end() :]

    tokens = prefix.split()
    if not tokens:
        return False
    window_text = " ".join(tokens[-window_tokens:])
    for cue in cues:
        if re.search(rf"\b{re.escape(cue)}\b", window_text):
            return True
    return False


def _keyword_present(
    text: str,
    keyword: str,
    use_negation_filter: bool = False,
    negation_window: int = 5,
) -> bool:
    """Returns True if keyword appears (and is not negated when filtered)."""
    pattern = re.compile(rf"\b{re.escape(keyword)}\b", re.IGNORECASE)
    for match in pattern.finditer(text):
        if not use_negation_filter:
            return True
        if not is_negated(
            text, match.start(), window_tokens=negation_window
        ):
            return True
    return False


def aggregate_majority_vote(
    lf_matrix: torch.Tensor,
    num_classes: int,
    multilabel: bool = False,
) -> torch.Tensor:
    """Aggregates labeling function votes via unweighted majority vote.

    Args:
        lf_matrix: Integer tensor of shape ``(N, M)`` with ``-1`` for abstain
            and class index ``0..C-1`` for votes (or ``(N, C, M)`` binary
            ``{-1, 1}`` matrix when ``multilabel=True``).
        num_classes: Number of target classes ``C``.
        multilabel: Whether the task is multilabel.

    Returns:
        Float tensor of soft pseudo-labels with shape ``(N, C)``.
    """
    if multilabel:
        # lf_matrix: (N, C, M) with 1 (positive) or -1 (abstain).
        votes = (lf_matrix == 1).float().sum(dim=-1)
        total = max(lf_matrix.size(-1), 1)
        pos_prob = 0.5 + 0.45 * (votes / total)
        return torch.where(votes > 0, pos_prob, torch.full_like(votes, 0.1))

    n_samples = lf_matrix.size(0)
    counts = torch.zeros((n_samples, num_classes), dtype=torch.float32)
    for c in range(num_classes):
        counts[:, c] = (lf_matrix == c).float().sum(dim=1)
    totals = counts.sum(dim=1, keepdim=True)
    uniform = torch.full_like(counts, 1.0 / num_classes)
    return torch.where(totals > 0, counts / totals.clamp(min=1.0), uniform)


def aggregate_generative(
    lf_matrix: torch.Tensor,
    num_classes: int,
    multilabel: bool = False,
    n_iters: int = 25,
) -> torch.Tensor:
    """Aggregates labeling function votes via EM generative data programming.

    Estimates per-LF accuracy parameters without ground-truth labels using
    Expectation-Maximization (Dawid-Skene / Ratner et al. latent-class
    model) and returns posterior class probabilities.

    Args:
        lf_matrix: Integer tensor of shape ``(N, M)`` with ``-1`` for abstain
            and class index ``0..C-1`` for votes (or ``(N, C, M)`` binary
            ``{-1, 1}`` matrix when ``multilabel=True``).
        num_classes: Number of target classes ``C``.
        multilabel: Whether the task is multilabel.
        n_iters: Number of EM iterations.

    Returns:
        Float tensor of calibrated soft pseudo-labels with shape ``(N, C)``.
    """
    if multilabel:
        return _aggregate_generative_multilabel(
            lf_matrix, num_classes=num_classes, n_iters=n_iters
        )

    n_samples, n_lfs = lf_matrix.shape
    if n_lfs == 0 or n_samples == 0:
        return torch.full(
            (n_samples, num_classes), 1.0 / num_classes, dtype=torch.float32
        )

    # Initialize posterior with smoothed majority vote.
    q = aggregate_majority_vote(lf_matrix, num_classes, multilabel=False)
    q = (0.9 * q + 0.1 / num_classes).clamp(min=1e-6)
    q = q / q.sum(dim=1, keepdim=True)

    active = lf_matrix != -1  # (N, M)
    pi = q.mean(dim=0).clamp(min=1e-4)
    pi = pi / pi.sum()

    alpha = torch.full((n_lfs,), 0.75, dtype=torch.float32)
    eps = 1e-4

    for _ in range(n_iters):
        # M-step: estimate each LF's accuracy on its non-abstaining samples.
        for j in range(n_lfs):
            mask_j = active[:, j]
            if not mask_j.any():
                alpha[j] = 1.0 / num_classes
                continue
            votes_j = lf_matrix[mask_j, j]
            correct_prob = q[mask_j, votes_j].sum()
            alpha[j] = (correct_prob / mask_j.sum().float()).clamp(
                1.0 / num_classes + eps, 1.0 - eps
            )

        pi = q.mean(dim=0).clamp(min=eps)
        pi = pi / pi.sum()

        # E-step: compute log-likelihood for each class c.
        log_q = torch.log(pi).unsqueeze(0).expand(n_samples, -1).clone()
        log_alpha = torch.log(alpha)
        log_err = torch.log((1.0 - alpha) / max(num_classes - 1, 1))

        for c in range(num_classes):
            agree = (lf_matrix == c) & active
            disagree = (lf_matrix != c) & active
            log_q[:, c] = (
                log_q[:, c]
                + (agree.float() * log_alpha.unsqueeze(0)).sum(dim=1)
                + (disagree.float() * log_err.unsqueeze(0)).sum(dim=1)
            )

        q = torch.softmax(log_q, dim=1)

    return q


def _aggregate_generative_multilabel(
    lf_matrix: torch.Tensor,
    num_classes: int,
    n_iters: int = 25,
) -> torch.Tensor:
    """Per-class binary EM generative aggregation for multilabel tasks."""
    n_samples, _, n_lfs = lf_matrix.shape
    if n_lfs == 0 or n_samples == 0:
        return torch.full(
            (n_samples, num_classes), 0.5, dtype=torch.float32
        )

    out = torch.zeros((n_samples, num_classes), dtype=torch.float32)
    eps = 1e-4

    for c in range(num_classes):
        mat_c = lf_matrix[:, c, :]  # (N, M) with 1 or -1
        hit = (mat_c == 1).float()
        # Initialize positive probability from fraction of firing LFs.
        p = hit.mean(dim=1).clamp(0.05, 0.95)
        pi = p.mean().clamp(0.05, 0.95)

        tpr = torch.full((n_lfs,), 0.7, dtype=torch.float32)
        fpr = torch.full((n_lfs,), 0.1, dtype=torch.float32)

        for _ in range(n_iters):
            pos_mass = p.sum().clamp(min=eps)
            neg_mass = (1.0 - p).sum().clamp(min=eps)
            tpr = ((p.unsqueeze(1) * hit).sum(dim=0) / pos_mass).clamp(
                eps, 1.0 - eps
            )
            fpr = (
                ((1.0 - p).unsqueeze(1) * hit).sum(dim=0) / neg_mass
            ).clamp(eps, 1.0 - eps)
            # Enforce TPR >= FPR identifiability constraint.
            fpr = torch.minimum(fpr, tpr - eps).clamp(min=eps)
            pi = p.mean().clamp(0.01, 0.99)

            log_p1 = (
                torch.log(pi)
                + (hit * torch.log(tpr).unsqueeze(0)).sum(dim=1)
                + ((1.0 - hit) * torch.log(1.0 - tpr).unsqueeze(0)).sum(dim=1)
            )
            log_p0 = (
                torch.log(1.0 - pi)
                + (hit * torch.log(fpr).unsqueeze(0)).sum(dim=1)
                + ((1.0 - hit) * torch.log(1.0 - fpr).unsqueeze(0)).sum(dim=1)
            )
            p = torch.sigmoid(log_p1 - log_p0)

        out[:, c] = p

    return out


class KeyClass(BaseModel):
    """KeyClass weakly-supervised clinical text classifier.

    Implements the four-stage KeyClass pipeline (Gao et al., MLHC 2022) inside
    PyHealth's ``BaseModel``:

    1. **Keyword Extraction & Ranking**: Extracts candidate n-grams from
       unlabeled notes and ranks them against class descriptions using cosine
       similarity in the encoder's embedding space.
    2. **Heuristic Labeling Functions (LFs)**: Top-ranked keywords per class
       act as automated LFs, with optional NegEx-style clinical negation and
       uncertainty filtering.
    3. **Label Aggregation**: Combines noisy LF votes using either a
       generative data programming label model (EM) or majority vote.
    4. **End Classifier Training**: Fine-tunes the neural text classifier on
       the resulting soft pseudo-labels (via :meth:`fit_weak_supervision`),
       or on ground-truth labels via standard PyHealth ``Trainer`` /
       :meth:`forward`.

    Args:
        dataset: A ``SampleDataset`` with one text input feature and one label
            field (binary, multiclass, or multilabel).
        model_name: Hugging Face encoder name or local path. Defaults to
            ``"emilyalsentzer/Bio_ClinicalBERT"``.
        class_descriptions: Optional class descriptions mapping class names to
            descriptive text, or a sequence aligned with the label indices.
            Defaults to the label processor's class names.
        top_k_keywords: Number of top-ranked keywords per class used as LFs.
        min_keyword_freq: Minimum document frequency for candidate keywords.
        ngram_range: Candidate keyword n-gram range ``(min_n, max_n)``.
        similarity_threshold: Minimum cosine similarity to accept a keyword LF.
        use_negation_filter: If ``True``, applies a NegEx-style negation and
            uncertainty filter before firing keyword LFs.
        negation_window: Preceding token window for negation cue matching.
        aggregation: Label aggregation method (``"generative"`` or
            ``"majority_vote"``).
        dropout: Dropout rate before the classification head and inside the
            encoder.
        max_length: Maximum token length for the encoder (``None`` uses the
            encoder's maximum).
        pooling: Window pooling strategy (``"auto"``, ``"cls"``, or
            ``"mean"``).
        freeze_encoder: If ``True``, freezes the transformer backbone weights.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> from pyhealth.models import KeyClass
        >>> samples = [
        ...     {"patient_id": "p0", "text": "chest pain angina", "label": 1},
        ...     {"patient_id": "p1", "text": "routine checkup", "label": 0},
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples=samples,
        ...     input_schema={"text": "text"},
        ...     output_schema={"label": "binary"},
        ...     in_memory=True,
        ... )
        >>> model = KeyClass(  # doctest: +SKIP
        ...     dataset=dataset,
        ...     model_name="hf-internal-testing/tiny-random-bert",
        ...     class_descriptions=["healthy routine", "cardiac chest pain"],
        ...     use_negation_filter=True,
        ... )
    """

    def __init__(
        self,
        dataset: SampleDataset,
        model_name: str = "emilyalsentzer/Bio_ClinicalBERT",
        class_descriptions: dict[str, str] | Sequence[str] | None = None,
        top_k_keywords: int = 20,
        min_keyword_freq: int = 2,
        ngram_range: tuple[int, int] = (1, 2),
        similarity_threshold: float = 0.0,
        use_negation_filter: bool = False,
        negation_window: int = 5,
        aggregation: str = "generative",
        dropout: float = 0.1,
        max_length: int | None = DEFAULT_MAX_LENGTH,
        pooling: str = "mean",
        freeze_encoder: bool = False,
    ) -> None:
        """Initializes KeyClass encoder, classification head, and LF config."""
        super().__init__(dataset=dataset)
        if len(self.feature_keys) != 1:
            raise ValueError(
                f"KeyClass requires 1 feature key, got {self.feature_keys}"
            )
        if len(self.label_keys) != 1:
            raise ValueError(
                f"KeyClass requires 1 label key, got {self.label_keys}"
            )
        if aggregation not in AGGREGATION_MODES:
            raise ValueError(
                f"aggregation must be one of {AGGREGATION_MODES}, "
                f"got {aggregation!r}"
            )
        if pooling not in POOLING_MODES:
            raise ValueError(
                f"pooling must be one of {POOLING_MODES}, got {pooling!r}"
            )
        if top_k_keywords < 1:
            raise ValueError(
                f"top_k_keywords must be >= 1, got {top_k_keywords}"
            )
        if min_keyword_freq < 1:
            raise ValueError(
                f"min_keyword_freq must be >= 1, got {min_keyword_freq}"
            )
        if negation_window < 1:
            raise ValueError(
                f"negation_window must be >= 1, got {negation_window}"
            )

        self.feature_key = self.feature_keys[0]
        self.label_key = self.label_keys[0]
        self.model_name = model_name
        self.top_k_keywords = top_k_keywords
        self.min_keyword_freq = min_keyword_freq
        self.ngram_range = ngram_range
        self.similarity_threshold = similarity_threshold
        self.use_negation_filter = use_negation_filter
        self.negation_window = negation_window
        self.aggregation = aggregation
        self.pooling = pooling

        config = AutoConfig.from_pretrained(model_name)
        for name in DROPOUT_SETTINGS:
            if hasattr(config, name):
                setattr(config, name, dropout)
        self.encoder = AutoModel.from_pretrained(model_name, config=config)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

        limit = self._encoder_max_length()
        if max_length is None:
            max_length = limit
        elif max_length == DEFAULT_MAX_LENGTH:
            max_length = min(max_length, limit)
        if not 2 < max_length <= limit:
            raise ValueError(
                f"max_length must be between 3 and {limit} for {model_name}, "
                f"got {max_length}"
            )
        self.max_length = max_length

        self.output_size = self.label_processor.output_size()
        self.num_classes = 2 if self.mode == "binary" else self.output_size
        self.class_descriptions = self._resolve_class_descriptions(
            class_descriptions
        )

        hidden_dim = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, self.output_size)

        self.labeling_functions_: dict[int, list[tuple[str, float]]] = {}

    def _encoder_max_length(self) -> int:
        """Returns the maximum sequence length supported by the encoder."""
        limits = [
            self.tokenizer.model_max_length,
            getattr(self.encoder.config, "max_position_embeddings", None),
        ]
        valid = [n for n in limits if isinstance(n, int) and 0 < n < 1_000_000]
        return min(valid) if valid else 512

    def _resolve_class_descriptions(
        self,
        class_descriptions: dict[str, str] | Sequence[str] | None,
    ) -> list[str]:
        """Normalizes class descriptions into a list aligned with class IDs."""
        vocab = getattr(self.label_processor, "label_vocab", None)
        if class_descriptions is None:
            if vocab:
                ordered = sorted(vocab.items(), key=lambda kv: kv[1])
                return [str(k) for k, _ in ordered]
            return [f"class {i}" for i in range(self.num_classes)]

        if isinstance(class_descriptions, dict):
            if vocab:
                ordered = sorted(vocab.items(), key=lambda kv: kv[1])
                return [
                    class_descriptions.get(str(k), str(k)) for k, _ in ordered
                ]
            return list(class_descriptions.values())

        desc_list = list(class_descriptions)
        if len(desc_list) != self.num_classes:
            raise ValueError(
                f"Expected {self.num_classes} class descriptions, "
                f"got {len(desc_list)}"
            )
        return desc_list

    def encode(self, texts: Sequence[str]) -> torch.Tensor:
        """Encodes raw clinical texts into fixed-size representations.

        Args:
            texts: Sequence of raw text strings.

        Returns:
            Float tensor of shape ``(len(texts), hidden_size)``.
        """
        batch = self.tokenizer(
            list(texts),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )
        batch = {k: v.to(self.device) for k, v in batch.items()}
        output = self.encoder(**batch)
        pooler = getattr(output, "pooler_output", None)
        if self.pooling == "auto" and pooler is not None:
            return pooler
        if self.pooling == "mean":
            mask = (
                batch["attention_mask"]
                .unsqueeze(-1)
                .to(output.last_hidden_state.dtype)
            )
            summed = (output.last_hidden_state * mask).sum(dim=1)
            return summed / mask.sum(dim=1).clamp(min=1.0)
        return output.last_hidden_state[:, 0]

    @torch.no_grad()
    def extract_keywords(
        self,
        texts: Sequence[str],
        candidate_keywords: Sequence[str] | None = None,
        batch_size: int = 32,
    ) -> dict[int, list[tuple[str, float]]]:
        """Stage 1: Extracts and ranks keywords against class descriptions.

        Args:
            texts: Unlabeled clinical notes used to mine candidate keywords.
            candidate_keywords: Optional pre-supplied candidate keywords.
            batch_size: Batch size for encoding candidate keywords.

        Returns:
            Dictionary mapping each class index to a list of
            ``(keyword, cosine_similarity)`` tuples.
        """
        was_training = self.training
        self.eval()

        if candidate_keywords is None:
            candidates = extract_candidate_keywords(
                texts,
                ngram_range=self.ngram_range,
                min_freq=self.min_keyword_freq,
            )
        else:
            candidates = list(candidate_keywords)

        if not candidates:
            self.labeling_functions_ = {
                c: [] for c in range(self.num_classes)
            }
            if was_training:
                self.train()
            return self.labeling_functions_

        class_emb = F.normalize(
            self.encode(self.class_descriptions), p=2, dim=-1
        )
        kw_embs: list[torch.Tensor] = []
        for start in range(0, len(candidates), batch_size):
            chunk = candidates[start : start + batch_size]
            kw_embs.append(F.normalize(self.encode(chunk), p=2, dim=-1))
        kw_emb = torch.cat(kw_embs, dim=0)

        sim = torch.matmul(kw_emb, class_emb.T).cpu()  # (K, C)
        best_scores, best_classes = sim.max(dim=1)

        per_class: dict[int, list[tuple[str, float]]] = {
            c: [] for c in range(self.num_classes)
        }
        for idx, kw in enumerate(candidates):
            score = float(best_scores[idx].item())
            cls_idx = int(best_classes[idx].item())
            if score >= self.similarity_threshold:
                per_class[cls_idx].append((kw, score))

        for c in per_class:
            per_class[c].sort(key=lambda item: item[1], reverse=True)
            per_class[c] = per_class[c][: self.top_k_keywords]

        self.labeling_functions_ = per_class
        if was_training:
            self.train()
        return self.labeling_functions_

    def apply_labeling_functions(self, texts: Sequence[str]) -> torch.Tensor:
        """Stage 2: Evaluates keyword labeling functions on clinical notes.

        Args:
            texts: Clinical note strings to weakly annotate.

        Returns:
            Integer LF vote matrix:
            - Shape ``(N, M)`` with ``-1`` (abstain) or class index
              ``0..C-1`` for binary/multiclass tasks.
            - Shape ``(N, C, M_max)`` with ``1`` (hit) or ``-1`` (abstain)
              for multilabel tasks.
        """
        if not self.labeling_functions_:
            raise RuntimeError(
                "No labeling functions found. Call extract_keywords() first."
            )

        n_samples = len(texts)
        if self.mode == "multilabel":
            max_m = max(
                (len(lfs) for lfs in self.labeling_functions_.values()),
                default=0,
            )
            lf_mat = torch.full(
                (n_samples, self.num_classes, max_m), -1, dtype=torch.long
            )
            for c, lfs in self.labeling_functions_.items():
                for j, (kw, _) in enumerate(lfs):
                    for i, text in enumerate(texts):
                        if _keyword_present(
                            text,
                            kw,
                            use_negation_filter=self.use_negation_filter,
                            negation_window=self.negation_window,
                        ):
                            lf_mat[i, c, j] = 1
            return lf_mat

        flat_lfs: list[tuple[int, str]] = [
            (c, kw)
            for c, lfs in self.labeling_functions_.items()
            for kw, _ in lfs
        ]
        lf_mat = torch.full(
            (n_samples, len(flat_lfs)), -1, dtype=torch.long
        )
        for j, (cls_idx, kw) in enumerate(flat_lfs):
            for i, text in enumerate(texts):
                if _keyword_present(
                    text,
                    kw,
                    use_negation_filter=self.use_negation_filter,
                    negation_window=self.negation_window,
                ):
                    lf_mat[i, j] = cls_idx
        return lf_mat

    def aggregate_labels(self, lf_matrix: torch.Tensor) -> torch.Tensor:
        """Stage 3: Aggregates LF votes into soft pseudo-label distributions.

        Args:
            lf_matrix: Output of :meth:`apply_labeling_functions`.

        Returns:
            Float tensor of soft pseudo-labels with shape
            ``(N, num_classes)``.
        """
        is_multilabel = self.mode == "multilabel"
        if self.aggregation == "majority_vote":
            return aggregate_majority_vote(
                lf_matrix, self.num_classes, multilabel=is_multilabel
            )
        return aggregate_generative(
            lf_matrix, self.num_classes, multilabel=is_multilabel
        )

    def _soft_loss(
        self, logits: torch.Tensor, soft_targets: torch.Tensor
    ) -> torch.Tensor:
        """Computes soft-label cross-entropy or BCE loss."""
        if self.mode == "binary":
            pos_prob = soft_targets[:, 1:2]
            return F.binary_cross_entropy_with_logits(logits, pos_prob)
        if self.mode == "multilabel":
            return F.binary_cross_entropy_with_logits(logits, soft_targets)
        log_probs = F.log_softmax(logits, dim=-1)
        return -(soft_targets * log_probs).sum(dim=-1).mean()

    def fit_weak_supervision(
        self,
        texts: Sequence[str],
        epochs: int = 3,
        batch_size: int = 16,
        lr: float = 2e-5,
        candidate_keywords: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Runs the full KeyClass weak-supervision pipeline without labels.

        Executes keyword extraction, LF matching, label aggregation, and
        downstream classifier fine-tuning on soft pseudo-labels.

        Args:
            texts: Unlabeled training clinical notes.
            epochs: Number of fine-tuning epochs on pseudo-labels.
            batch_size: Mini-batch size for downstream classifier training.
            lr: AdamW learning rate.
            candidate_keywords: Optional pre-supplied candidate keywords.

        Returns:
            Dictionary with ``num_samples``, ``num_lfs``, ``lf_coverage``,
            ``losses``, and ``soft_labels``.
        """
        self.extract_keywords(texts, candidate_keywords=candidate_keywords)
        lf_matrix = self.apply_labeling_functions(texts)
        soft_labels = self.aggregate_labels(lf_matrix)

        if self.mode == "multilabel":
            covered = (lf_matrix == 1).any(dim=-1).any(dim=-1)
        else:
            covered = (lf_matrix != -1).any(dim=-1)
        lf_coverage = float(covered.float().mean().item()) if len(texts) else 0.0
        num_lfs = sum(len(v) for v in self.labeling_functions_.values())

        optimizer = torch.optim.AdamW(
            [p for p in self.parameters() if p.requires_grad], lr=lr
        )
        losses: list[float] = []
        n_samples = len(texts)
        self.train()

        for _ in range(epochs):
            perm = torch.randperm(n_samples).tolist()
            epoch_loss = 0.0
            steps = 0
            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                batch_texts = [texts[i] for i in idx]
                batch_targets = soft_labels[idx].to(self.device)

                optimizer.zero_grad()
                embeddings = self.encode(batch_texts)
                logits = self.fc(self.dropout(embeddings))
                loss = self._soft_loss(logits, batch_targets)
                loss.backward()
                optimizer.step()

                epoch_loss += float(loss.item())
                steps += 1
            losses.append(epoch_loss / max(steps, 1))

        return {
            "num_samples": n_samples,
            "num_lfs": num_lfs,
            "lf_coverage": lf_coverage,
            "losses": losses,
            "soft_labels": soft_labels,
        }

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Forward pass for inference or supervised/soft-label training.

        Args:
            **kwargs: Must include ``self.feature_key`` (list of raw text
                strings). Optionally includes ``self.label_key`` (ground-truth
                label tensor) or ``soft_labels`` (pseudo-label tensor).

        Returns:
            Dictionary containing ``logit``, ``y_prob``, and (when labels are
            provided) ``loss`` and ``y_true``.
        """
        embeddings = self.encode(kwargs[self.feature_key])
        logits = self.fc(self.dropout(embeddings))
        y_prob = self.label_processor.activation(logits)
        out: dict[str, torch.Tensor] = {
            "logit": logits,
            "y_prob": y_prob,
        }
        if "soft_labels" in kwargs:
            soft_targets = kwargs["soft_labels"].to(self.device)
            out["loss"] = self._soft_loss(logits, soft_targets)
        elif self.label_key in kwargs:
            y_true = kwargs[self.label_key].to(self.device)
            out["loss"] = self.label_processor.loss(logits, y_true)
            out["y_true"] = y_true
        return out
