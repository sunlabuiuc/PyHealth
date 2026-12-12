"""SIReNs: Shift Interpretation via Representative Notes.

Reproduces the representative-note selector of Vaez-Ghaemi, Jia and
Agrawal, "Interpreting Dataset Shift in Clinical Notes" (ML4H 2025,
PMLR 297:243-262, https://proceedings.mlr.press/v297/vaez-ghaemi26a.html).

Given two collections of clinical notes, cohort A and cohort B, SIReNs
scores every note by how much it looks like cohort A rather than cohort B,
ranks the union of both cohorts by that score, and hands the ``k`` most
A-like and ``k`` most B-like notes to a large language model, which writes a
natural-language explanation of what changed between the cohorts.
"""

import math
from collections.abc import Sequence

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerBase

from ..datasets import SampleDataset
from .base_model import BaseModel

DEFAULT_ENCODER = "UFNLP/gatortron-base"
SCORERS = ("mean_diff", "probe")

PROMPT_TEMPLATE = (
    "You are comparing two groups of clinical notes, Group A and Group B.\n"
    "Below are the {k} notes that look most like Group A and the {k} notes\n"
    "that look most like Group B.\n\n"
    "{group_a}\n\n{group_b}\n\n"
    "In one or two sentences, name the single patient or documentation\n"
    "characteristic that differs most between Group A and Group B, and say\n"
    "in which group it is more common or larger."
)


class SIReNs(BaseModel):
    """Cohort-membership scorer that selects representative notes.

    Each note is encoded by a clinical language model (GatorTron-Base in the
    paper) and mean-pooled over its tokens to one vector ``h(x)``. A scorer
    then gives each note a membership score; a higher score means the note
    looks more like cohort A (label 1) than cohort B (label 0):

    * ``"mean_diff"``: the projection of ``h(x)`` onto the difference of the
      cohort centroids, ``s(x) = (h(x) - (mu_A + mu_B) / 2)^T (mu_A - mu_B)``.
      Centroids come from :meth:`fit`; no gradient training is needed.
    * ``"probe"``: an L2-regularised logistic regression on ``h(x)``, fitted
      in closed loop by :meth:`fit` or trained by a PyHealth ``Trainer``.

    :meth:`select_representative` ranks the union of both cohorts by score
    and returns the top-``k`` (most A-like) and bottom-``k`` (most B-like)
    notes, and :meth:`build_explanation_prompt` turns them into the prompt
    for the explaining language model.

    Long notes: by default only the first ``max_length`` tokens are read, as
    is usual for BERT-style encoders. Set ``max_chunks`` above 1 (or to
    ``None`` for the whole note) to split a note into consecutive windows and
    average all of its token vectors, so that every window counts in
    proportion to its length (length-weighted chunk pooling).

    Args:
        dataset: Dataset with one text input and one binary label, the
            cohort membership (1 for cohort A, 0 for cohort B).
        model_name: Hugging Face name or path of the encoder. Defaults to
            ``"UFNLP/gatortron-base"``, the 345M-parameter encoder of the
            paper. Ignored when ``encoder`` and ``tokenizer`` are given.
        scorer: ``"mean_diff"`` (default) or ``"probe"``.
        max_length: Tokens per window, special tokens included. Default 512.
        max_chunks: Windows read per note. Default 1 (truncate). ``None``
            reads the whole note.
        freeze_encoder: If True (default, as in the paper), the encoder is
            not trained and runs without gradients.
        l2_weight: L2 penalty on the probe weights used by :meth:`fit`.
        encoder: Optional encoder module to use instead of loading
            ``model_name``. Must return ``last_hidden_state``.
        tokenizer: Tokenizer to use with ``encoder``.

    Raises:
        ValueError: If the dataset or any argument is not supported.

    Examples:
        >>> import torch
        >>> from pyhealth.datasets import create_sample_dataset
        >>> from pyhealth.models import SIReNs
        >>> samples = [
        ...     {"patient_id": "p0", "note": "chest pain, troponin up",
        ...      "cohort": 1},
        ...     {"patient_id": "p1", "note": "knee pain after a fall",
        ...      "cohort": 0},
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples, input_schema={"note": "text"},
        ...     output_schema={"cohort": "binary"},
        ... )
        >>> model = SIReNs(dataset)  # doctest: +SKIP
        >>> texts = [s["note"] for s in samples]
        >>> embeddings = model.encode(texts)  # doctest: +SKIP
        >>> model.fit(embeddings, torch.tensor([1, 0]))  # doctest: +SKIP
        >>> scores = model.score(embeddings)  # doctest: +SKIP
        >>> top, bottom = model.select_representative(scores, k=1)  # doctest: +SKIP
        >>> prompt = model.build_explanation_prompt(  # doctest: +SKIP
        ...     [texts[i] for i in top], [texts[i] for i in bottom]
        ... )
    """

    def __init__(
        self,
        dataset: SampleDataset,
        model_name: str = DEFAULT_ENCODER,
        scorer: str = "mean_diff",
        max_length: int = 512,
        max_chunks: int | None = 1,
        freeze_encoder: bool = True,
        l2_weight: float = 1e-3,
        encoder: nn.Module | None = None,
        tokenizer: PreTrainedTokenizerBase | None = None,
    ) -> None:
        super().__init__(dataset=dataset)
        if len(self.feature_keys) != 1:
            raise ValueError(
                f"SIReNs needs exactly one text input, got {self.feature_keys}"
            )
        if self.mode != "binary":
            raise ValueError(
                "SIReNs needs one binary label (1 = cohort A, 0 = cohort B), "
                f"got mode {self.mode!r}"
            )
        if scorer not in SCORERS:
            raise ValueError(f"scorer must be one of {SCORERS}, got {scorer!r}")
        if max_length < 3:
            raise ValueError(f"max_length must be at least 3, got {max_length}")
        if max_chunks is not None and max_chunks < 1:
            raise ValueError(
                f"max_chunks must be at least 1 or None, got {max_chunks}"
            )
        if l2_weight < 0:
            raise ValueError(f"l2_weight must be non-negative, got {l2_weight}")
        if (encoder is None) != (tokenizer is None):
            raise ValueError("encoder and tokenizer must be given together")

        self.feature_key = self.feature_keys[0]
        self.label_key = self.label_keys[0]
        self.model_name = model_name if encoder is None else None
        self.scorer = scorer
        self.max_chunks = max_chunks
        self.freeze_encoder = freeze_encoder
        self.l2_weight = l2_weight

        if encoder is None:
            encoder = AutoModel.from_pretrained(model_name)
            tokenizer = AutoTokenizer.from_pretrained(model_name)
        if max_chunks != 1 and not tokenizer.is_fast:
            raise ValueError("max_chunks other than 1 needs a fast tokenizer")
        self.encoder = encoder
        self.tokenizer = tokenizer
        limit = getattr(encoder.config, "max_position_embeddings", max_length)
        self.max_length = min(max_length, limit)
        if freeze_encoder:
            self.encoder.requires_grad_(False)

        hidden_dim = encoder.config.hidden_size
        self.hidden_dim = hidden_dim
        # Cohort centroids for the mean-difference scorer, set by fit().
        self.register_buffer("mu_a", torch.zeros(hidden_dim))
        self.register_buffer("mu_b", torch.zeros(hidden_dim))
        self.register_buffer("is_fitted", torch.tensor(False))
        # Mean-difference scores are rescaled by a learnable temperature and
        # bias so that they can be read as probabilities; the probe is a
        # linear layer. Only the parameters of the chosen scorer are used.
        self.scale = nn.Parameter(torch.ones(1))
        self.bias = nn.Parameter(torch.zeros(1))
        self.probe = nn.Linear(hidden_dim, 1)

    def encode(self, texts: Sequence[str]) -> torch.Tensor:
        """Encodes notes into one mean-pooled vector each.

        Every non-padding token of every window that is read counts once, so
        with several windows a note's vector is the length-weighted mean of
        its window means.

        Args:
            texts: Raw note texts.

        Returns:
            Float tensor of shape ``(len(texts), hidden_dim)``.
        """
        texts = list(texts)
        if not texts:
            return torch.zeros(0, self.hidden_dim, device=self.device)
        chunked = self.max_chunks != 1
        batch = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_overflowing_tokens=chunked,
        )
        # Row i of the batch is a window of note owner[i].
        owner = batch.pop("overflow_to_sample_mapping", None)
        if owner is None:
            owner = torch.arange(len(texts))
        if chunked and self.max_chunks is not None:
            _, counts = torch.unique_consecutive(owner, return_counts=True)
            rank = torch.cat([torch.arange(int(n)) for n in counts])
            keep = rank < self.max_chunks
            batch = {key: value[keep] for key, value in batch.items()}
            owner = owner[keep]
        inputs = {
            key: value.to(self.device)
            for key, value in batch.items()
            if key in ("input_ids", "attention_mask", "token_type_ids")
        }
        owner = owner.to(self.device)

        if self.freeze_encoder:
            self.encoder.eval()
            with torch.no_grad():
                hidden = self.encoder(**inputs).last_hidden_state
        else:
            hidden = self.encoder(**inputs).last_hidden_state

        mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        window_sums = (hidden * mask).sum(dim=1)
        window_counts = mask.sum(dim=1)
        sums = hidden.new_zeros(len(texts), hidden.size(-1))
        sums = sums.index_add(0, owner, window_sums)
        counts = hidden.new_zeros(len(texts), 1).index_add(0, owner, window_counts)
        return sums / counts.clamp(min=1)

    @torch.no_grad()
    def fit(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        max_iter: int = 100,
    ) -> "SIReNs":
        """Fits the scorer on note vectors with known cohort labels.

        For ``"mean_diff"`` this stores the two cohort centroids and sets the
        temperature so that scores have unit standard deviation. For
        ``"probe"`` it fits an L2-regularised logistic regression with
        L-BFGS.

        Args:
            embeddings: Note vectors of shape ``(n, hidden_dim)``, e.g. from
                :meth:`encode`.
            labels: Cohort labels of shape ``(n,)`` or ``(n, 1)``; 1 for
                cohort A and 0 for cohort B.
            max_iter: L-BFGS iterations for the probe.

        Returns:
            The model itself.

        Raises:
            ValueError: If shapes disagree or a cohort is empty.
        """
        embeddings = embeddings.to(self.device, torch.float32)
        labels = labels.reshape(-1).to(self.device, torch.float32)
        if embeddings.dim() != 2 or embeddings.size(1) != self.hidden_dim:
            raise ValueError(
                f"embeddings must have shape (n, {self.hidden_dim}), "
                f"got {tuple(embeddings.shape)}"
            )
        if embeddings.size(0) != labels.size(0):
            raise ValueError("embeddings and labels must have the same length")
        in_a = labels > 0.5
        if in_a.all() or not in_a.any():
            raise ValueError("fit needs notes from both cohorts")

        self.mu_a.copy_(embeddings[in_a].mean(dim=0))
        self.mu_b.copy_(embeddings[~in_a].mean(dim=0))
        if self.scorer == "mean_diff":
            raw = self._mean_diff(embeddings)
            self.scale.fill_(1.0 / raw.std().clamp(min=1e-8).item())
            self.bias.zero_()
        else:
            self._fit_probe(embeddings, labels, max_iter)
        self.is_fitted.fill_(True)
        return self

    def _fit_probe(
        self, embeddings: torch.Tensor, labels: torch.Tensor, max_iter: int
    ) -> None:
        """Fits the logistic probe with L-BFGS, starting from zero weights."""
        nn.init.zeros_(self.probe.weight)
        nn.init.zeros_(self.probe.bias)
        optimizer = torch.optim.LBFGS(
            self.probe.parameters(), max_iter=max_iter, line_search_fn="strong_wolfe"
        )

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            logits = self.probe(embeddings).squeeze(-1)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels)
            loss = loss + self.l2_weight * self.probe.weight.pow(2).sum()
            loss.backward()
            return loss

        with torch.enable_grad():
            optimizer.step(closure)

    def _mean_diff(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Raw mean-difference scores, centred between the two centroids."""
        direction = self.mu_a - self.mu_b
        midpoint = (self.mu_a + self.mu_b) / 2
        return (embeddings - midpoint) @ direction

    def score(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Membership scores (logits) of note vectors.

        Args:
            embeddings: Note vectors of shape ``(n, hidden_dim)``.

        Returns:
            Tensor of shape ``(n,)``; larger means more like cohort A.

        Raises:
            RuntimeError: If the mean-difference scorer was never fitted.
        """
        embeddings = embeddings.to(self.device, torch.float32)
        if self.scorer == "mean_diff":
            if not bool(self.is_fitted):
                raise RuntimeError("call fit() before scoring with mean_diff")
            return self._mean_diff(embeddings) * self.scale + self.bias
        return self.probe(embeddings).squeeze(-1)

    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
        """Scores a batch of notes.

        Args:
            **kwargs: Batch from a PyHealth dataloader. The text field holds
                the notes; the label field, when present, holds the cohort.

        Returns:
            Dict with ``logit`` and ``y_prob`` of shape ``(batch, 1)`` and,
            when labels are given, ``loss`` and ``y_true``.
        """
        embeddings = self.encode(kwargs[self.feature_key])
        logit = self.score(embeddings).unsqueeze(-1)
        y_prob = self.label_processor.activation(logit)
        results = {"logit": logit, "y_prob": y_prob}
        if self.label_key in kwargs:
            y_true = kwargs[self.label_key].to(self.device).reshape(logit.shape)
            loss = self.label_processor.loss(logit, y_true.float())
            if self.scorer == "probe" and self.l2_weight > 0:
                loss = loss + self.l2_weight * self.probe.weight.pow(2).sum()
            results["loss"] = loss
            results["y_true"] = y_true
        return results

    @staticmethod
    def select_representative(
        scores: torch.Tensor, k: int = 5
    ) -> tuple[list[int], list[int]]:
        """Picks the most A-like and most B-like notes of the pooled cohorts.

        Args:
            scores: Membership scores of shape ``(n,)`` for the union of both
                cohorts.
            k: Notes per side. If ``2 * k`` exceeds ``n``, each side gets
                ``n // 2`` notes so that no note is picked twice.

        Returns:
            Indices of the top-``k`` notes (highest score first) and of the
            bottom-``k`` notes (lowest score first).

        Raises:
            ValueError: If ``k`` is not positive or ``scores`` is not 1-D.
        """
        if k < 1:
            raise ValueError(f"k must be positive, got {k}")
        if scores.dim() != 1:
            raise ValueError("scores must be a 1-D tensor")
        k = min(k, scores.numel() // 2)
        order = torch.argsort(scores.detach().cpu(), descending=True, stable=True)
        top = order[:k].tolist()
        bottom = order.flip(0)[:k].tolist()
        return top, bottom

    @staticmethod
    def select_random(
        cohort_labels: torch.Tensor, k: int = 5, seed: int = 0
    ) -> tuple[list[int], list[int]]:
        """Random-selection baseline: ``k`` random notes from each cohort.

        Args:
            cohort_labels: Labels of shape ``(n,)``; 1 for A and 0 for B.
            k: Notes per cohort (capped at the cohort size).
            seed: Random seed.

        Returns:
            Indices of ``k`` random cohort-A notes and ``k`` random cohort-B
            notes.
        """
        if k < 1:
            raise ValueError(f"k must be positive, got {k}")
        labels = cohort_labels.reshape(-1).cpu()
        generator = torch.Generator().manual_seed(seed)
        picks = []
        for value in (1, 0):
            pool = torch.nonzero(labels == value).flatten()
            perm = torch.randperm(pool.numel(), generator=generator)
            picks.append(pool[perm[:k]].tolist())
        return picks[0], picks[1]

    @staticmethod
    def build_explanation_prompt(
        top_texts: Sequence[str],
        bottom_texts: Sequence[str],
        max_chars: int | None = 2000,
    ) -> str:
        """Builds the prompt that asks a language model to explain the shift.

        Args:
            top_texts: Notes that look most like cohort A.
            bottom_texts: Notes that look most like cohort B.
            max_chars: Characters kept per note (``None`` keeps all), to fit
                the language model's context budget.

        Returns:
            The prompt text.
        """

        def block(name: str, texts: Sequence[str]) -> str:
            lines = [f"Group {name} notes:"]
            for i, text in enumerate(texts, start=1):
                text = " ".join(str(text).split())
                if max_chars is not None and len(text) > max_chars:
                    text = text[:max_chars] + " ..."
                lines.append(f"[{name}{i}] {text}")
            return "\n".join(lines)

        k = max(len(top_texts), len(bottom_texts))
        return PROMPT_TEMPLATE.format(
            k=k, group_a=block("A", top_texts), group_b=block("B", bottom_texts)
        )

    @staticmethod
    def evidence_contrast(
        feature: torch.Tensor, top: Sequence[int], bottom: Sequence[int]
    ) -> float:
        """Share of top notes with a feature minus share of bottom notes.

        A label-free stand-in for the paper's LLM-based evaluation: if the
        selected notes make the shifted feature stand out, the explaining
        model has the evidence it needs. Ranges from -1 to 1; random
        selection from cohorts with feature prevalences ``p_A`` and ``p_B``
        gives ``p_A - p_B`` on average.

        Args:
            feature: Binary feature of shape ``(n,)``, e.g. whether a note
                belongs to the shifted specialty.
            top: Indices of the notes chosen to represent cohort A.
            bottom: Indices of the notes chosen to represent cohort B.

        Returns:
            The contrast, or ``nan`` when a side is empty.
        """
        feature = feature.reshape(-1).float().cpu()
        if len(top) == 0 or len(bottom) == 0:
            return math.nan
        return (feature[list(top)].mean() - feature[list(bottom)].mean()).item()
