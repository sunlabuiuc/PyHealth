"""
KeyClass: weakly supervised ICD-9 category classification from clinical notes.

This module reproduces the KeyClass method from Gao et al., "Classifying
Unstructured Clinical Notes via Automatic Weak Supervision" (MLHC 2022,
https://arxiv.org/abs/2206.12088). KeyClass assigns top-level ICD-9 categories
to discharge summaries without using any labeled notes for training. The only
supervision is a short text description of each category.

Pipeline:
    1. Category descriptions: the most frequent words in the official ICD-9
       code map descriptions of all codes in each category.
    2. Keywords: notes are trimmed to their 200 highest TF-IDF words, then
       frequent 1-3 grams are mined, with common note stop words removed.
    3. Labeling functions: each keyword votes for the category it is most
       similar to after centering the embeddings. Each category keeps the
       keywords with the largest margin over the second-best category.
    4. Label model: one binary Snorkel label model per category turns the
       keyword votes into a weak probability for each note.
    5. Warm-up: an MLP on frozen note embeddings is trained on each
       category's top and bottom 30% of weak scores.
    6. Self-training: the MLP is self trained on all training notes against a
       sharpened copy of its own predictions (squared target distribution)
       (Xie et al., 2016).

Deviations from the paper:
    * Bio_ClinicalBERT instead of BlueBERT. The paper fine-tunes the encoder
      while self-training but we leave it frozen.
    * One binary label model per category instead of one multiclass
      single-label model, because ICD-9 assignment is multilabel. The
      released KeyClass code has no multilabel version.
    * Note embeddings are standardized with the training-set mean and standard
      deviation, which the MLP needs to separate notes.
    * Keyword assignment uses centered embeddings and margin ranking
      instead of plain cosine similarity.
    * Common clinical words are removed as stop words.

Example:
    >>> from pyhealth.datasets import get_dataloader
    >>> from pyhealth.trainer import Trainer
    >>> model = KeyClass(train_dataset).to(get_device())
    >>> model.fit(train_dataset, seed=42)
    >>> trainer = Trainer(model, metrics=["roc_auc_macro", "f1_micro"])
    >>> trainer.evaluate(get_dataloader(test_dataset, batch_size=128))
"""

import copy
import hashlib
import logging
import os
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import torch
from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    CountVectorizer,
    TfidfVectorizer,
)
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from pyhealth.datasets import SampleDataset
from pyhealth.medcode import InnerMap
from pyhealth.models import BaseModel, TextEmbedding
from pyhealth.tasks.icd9_category_prediction import get_num_categories, icd9_to_category

logger = logging.getLogger(__name__)

EMBEDDING_CACHE_PATH = "note_embeddings_cache.pt"
WORD_PATTERN = r"(?u)\b[a-zA-Z][a-zA-Z]+\b"
NOTE_FILLER = {
    "admission",
    "admit",
    "admitted",
    "date",
    "discharge",
    "discharged",
    "hospital",
    "patient",
    "pt",
    "name",
    "history",
    "present",
    "illness",
    "physical",
    "examination",
    "exam",
    "normal",
    "negative",
    "positive",
    "noted",
    "seen",
    "status",
    "post",
    "day",
    "days",
    "time",
    "times",
    "year",
    "years",
    "old",
    "male",
    "female",
    "dr",
    "md",
    "unit",
    "service",
    "follow",
    "followup",
    "instructions",
    "medications",
    "medication",
    "mg",
    "ml",
    "units",
    "tablet",
    "tablets",
    "capsule",
    "capsules",
    "refills",
    "disp",
    "sig",
    "po",
    "prn",
    "bid",
    "tid",
    "qd",
    "qhs",
    "daily",
    "mouth",
    "hours",
    "needed",
    "dose",
    "continue",
    "continued",
    "given",
    "per",
    "left",
    "right",
    "regular",
    "rate",
    "room",
    "air",
    "diet",
    "tolerating",
    "heent",
    "perrl",
    "perrla",
    "eomi",
    "normocephalic",
    "atraumatic",
    "anicteric",
    "sclera",
    "mucous",
    "supple",
    "nontender",
    "nondistended",
    "extremities",
    "clear",
    "auscultation",
    "bilaterally",
    "rubella",
    "rpr",
    "nonreactive",
    "gbs",
    "antigen",
    "antibody",
    "synagis",
    "rsv",
    "audiology",
    "hearing",
    "screen",
    "immunization",
    "immunizations",
    "vaccine",
    "completed",
    "blood",
}
VECTORIZER_STOP_WORDS = list(ENGLISH_STOP_WORDS | NOTE_FILLER)
ICD_FILLER = {
    "unspecified",
    "specified",
    "other",
    "without",
    "mention",
    "nos",
    "site",
    "stated",
    "elsewhere",
    "classified",
    "due",
    "type",
    "part",
    "unknown",
    "use",
    "complication",
    "complications",
    "multiple",
    "involving",
    "condition",
    "conditions",
    "disorder",
    "disorders",
    "disease",
    "diseases",
    "episode",
    "care",
    "initial",
    "subsequent",
    "late",
    "effect",
    "effects",
    "current",
    "personal",
    "status",
    "history",
    "following",
    "certain",
}


def tfidf_trim(texts: Sequence[str], keep: int = 200) -> list[str]:
    """
    Keeps each note's highest TF-IDF words, in original order.

    Implements TF-IDF preprocessing (from FasTag), which shortens
    long discharge summaries to their most distinctive words. Summaries with
    fewer than 100 notes are returned unchanged.

    Args:
        texts (Sequence[str]): Notes to trim.
        keep (int): Number of words to keep per note.

    Returns:
        List[str]: Trimmed notes.

    Examples:
        >>> tfidf_trim(["note one", "note two"])
        ['note one', 'note two']
    """

    if len(texts) < 100:
        return list(texts)
    tfidf = TfidfVectorizer(
        stop_words=VECTORIZER_STOP_WORDS, token_pattern=WORD_PATTERN, min_df=5
    )
    matrix = tfidf.fit_transform(texts).tocsr()
    vocab = tfidf.get_feature_names_out()
    analyze = tfidf.build_analyzer()
    trimmed = []
    for i, text in enumerate(texts):
        row = matrix[i]
        top = set(vocab[row.indices[np.argsort(-row.data)[:keep]]])
        trimmed.append(" ".join(w for w in analyze(text) if w in top))
    return trimmed


def _get_category_descriptions(k: int = 1000) -> list[str]:
    """
    Builds one text description per ICD-9 category for the active category
    scheme.

    Combines the descriptions of every leaf ICD-9 code in a category
    and keeps the k most frequent words that are not stop words, generic ICD
    words, and words that appear across many categories.

    Args:
        k (int): Number of words to keep per category. Defaults to 1000.

    Returns:
        List[str]: One description per category, in category id order.
    """

    icd9cm = InnerMap.load("ICD9CM")
    num_classes = get_num_categories()
    words_per_class = [Counter() for _ in range(num_classes)]
    for code in icd9cm.graph.nodes:
        if icd9cm.graph.out_degree(code) != 0:
            continue
        category = icd9_to_category(code)
        if category is None:
            continue
        words = re.findall(r"\b[a-z]+\b", icd9cm.lookup(code).lower())
        words_per_class[category].update(
            w
            for w in words
            if len(w) > 2 and w not in ENGLISH_STOP_WORDS and w not in ICD_FILLER
        )
    spread = Counter(w for counts in words_per_class for w in counts)
    limit = max(2, num_classes // 4)
    return [
        " ".join([w for w, _ in counts.most_common() if spread[w] <= limit][:k])
        for counts in words_per_class
    ]


def mean_pooling(embeddings: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Averages embeddings over the masked positions.

    Args:
        embeddings (torch.Tensor): Embeddings of shape [batch, length, dim].
        mask (torch.Tensor): Binary mask of shape [batch, length].

    Returns:
        torch.Tensor: Pooled embeddings of shape [batch, dim].

    Examples:
        >>> embeddings = torch.ones(2, 3, 4)
        >>> mask = torch.tensor([[1, 1, 0], [1, 0, 0]])
        >>> mean_pooling(embeddings, mask).shape
        torch.Size([2, 4])
    """

    expanded_mask = mask.unsqueeze(-1).float()
    sum_embeddings = torch.sum(embeddings * expanded_mask, dim=1)
    valid_token_counts = torch.clamp(expanded_mask.sum(dim=1), min=1e-9)
    return sum_embeddings / valid_token_counts


def _default_encoder(embedding_dim: int) -> nn.Module:
    """
    Creates the frozen Bio_ClinicalBERT encoder used for notes and keywords.

    The TextEmbedding's trainable layer is replaced with the identity so the
    embeddings are BERT's and never change.

    Args:
        embedding_dim (int): Hidden size of the encoder (768 for BERT-base).

    Returns:
        nn.Module: Encoder in eval mode whose forward pass maps a list of texts
        to (embeddings, mask).
    """

    encoder = TextEmbedding(
        embedding_dim=embedding_dim, chunk_size=256, pooling="mean", freeze=True
    )
    encoder.fc = nn.Identity()
    for p in encoder.parameters():
        p.requires_grad = False
    return encoder.eval()


def _sharpen_multilabel(p: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    Computes the self-training target distribution for multilabel outputs.

    A per-category binary version of Eq. 3 in the paper. Each category is
    sharpened as its own yes/no distribution, so the targets do not have to
    sum to 1 across categories:
        q = (p^2 / f_pos) / (p^2 / f_pos + (1 - p)^2 / f_neg)

    where f_pos and f_neg sum p and 1 - p over the notes.

    Args:
        p (torch.Tensor): Predicted probabilities of shape
            [notes, categories].
        eps (float): Small constant that avoids division by zero.

    Returns:
        torch.Tensor: Sharpened targets with the same shape as p.
    """

    pos = p.pow(2) / (p.sum(dim=0, keepdim=True) + eps)
    neg = (1 - p).pow(2) / ((1 - p).sum(dim=0, keepdim=True) + eps)
    return pos / (pos + neg + eps)


def _default_classifier(
    dimensions: Sequence[int],
    activation: nn.Module | None = None,
    dropout: float = 0.5,
) -> nn.Sequential:
    """
    Builds the downstream MLP classifier.

    Every hidden layer is followed by the activation and dropout. The output
    layer returns logits.

    Args:
        dimensions (Sequence[int]): Layer sizes from input to output, for
            example (768, 256, 64, 19).
        activation (Optional[nn.Module]): Activation after each hidden layer.
            Defaults to nn.LeakyReLU().
        dropout (float): Dropout probability after each hidden layer.

    Returns:
        nn.Sequential: The classifier.
    """

    activation = activation or nn.LeakyReLU()
    classifier = nn.Sequential()
    for i in range(len(dimensions) - 2):
        classifier.append(nn.Linear(dimensions[i], dimensions[i + 1]))
        classifier.append(activation)
        classifier.append(nn.Dropout(p=dropout))
    classifier.append(nn.Linear(dimensions[-2], dimensions[-1]))
    return classifier


def get_device() -> str:
    """
    Returns the best available torch device name.

    Returns:
        str: "cuda", "mps" or "cpu".

    Examples:
        >>> get_device() in ("cuda", "mps", "cpu")
        True
    """

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def note_key(text: str) -> str:
    """
    Returns a stable cache key for a note.

    The same text always gives the same key.

    Args:
        text (str): Note text.

    Returns:
        str: MD5 hex digest of the text.

    Examples:
        >>> note_key("same text") == note_key("same text")
        True
        >>> len(note_key("same text"))
        32
    """

    return hashlib.md5(text.encode("utf-8")).hexdigest()


class KeyClassLabeler:
    """
    Generates weak multilabel probabilities from keyword labeling functions.

    The labeler never sees true labels.

    Args:
        class_descriptions (Optional[List[str]]): One description per category,
            in category id order. Built from ICD-9-CM when None.
        encoder (Optional[nn.Module]): Frozen text encoder returning
            (embeddings, mask). Share it with KeyClass so both use
            the same embedding space.
        embedding_dim (int): Encoder hidden size, used when encoder is None.
        top_k (int): Keywords kept per category (paper default: 300).
        min_df (float): Minimum document frequency of a keyword.
        max_df (float): Maximum document frequency of a keyword.
        ngram_range (Tuple[int, int]): Keyword n-gram sizes.
        min_lfs (int): Minimum number of informative labeling functions a
            category needs; Snorkel needs at least 3.
        label_model_epochs (int): Training epochs for each label model.
        label_model_lr (float): Learning rate for each label model.
        batch_size (int): Encoder batch size for keywords.
        seed (int): Seed for the label models.

    Attributes:
        keyword_to_class (Dict[str, int]): Category assigned to each keyword.
        lf_keywords (List[List[str]]): Each labeling function's keywords.
        lf_class (np.ndarray): Each labeling function's class.
        L (np.ndarray): Vote matrix [notes, labeling functions]. If
            keyword is in note, then category id, else -1.
        n_votes (np.ndarray): Number of labeling functions that fired per note.
        raw_probs (np.ndarray): Weak probabilities [notes, categories].

    Examples:
        >>> labeler = KeyClassLabeler(top_k=50)
        >>> probs = labeler.fit_transform(train_notes)
        >>> probs.shape  # [notes, categories]
    """

    def __init__(
        self,
        class_descriptions: list[str] | None = None,
        encoder: nn.Module | None = None,
        embedding_dim: int = 768,
        top_k: int = 300,
        min_df: float = 0.001,
        max_df: float = 0.6,
        ngram_range: tuple[int, int] = (1, 3),
        min_lfs: int = 3,
        label_model_epochs: int = 100,
        label_model_lr: float = 0.01,
        batch_size: int = 64,
        seed: int = 42,
    ) -> None:
        self.class_descriptions = class_descriptions or _get_category_descriptions()
        logger.info("Category descriptions retrieved")
        self.num_classes = len(self.class_descriptions)
        self.encoder = (
            encoder if encoder is not None else _default_encoder(embedding_dim)
        )
        logger.info("Loaded BERT Encoder")
        self.top_k = top_k
        self.min_df = min_df
        self.max_df = max_df
        self.ngram_range = ngram_range
        self.min_lfs = min_lfs
        self.label_model_epochs = label_model_epochs
        self.label_model_lr = label_model_lr
        self.batch_size = batch_size
        self.seed = seed
        self.keyword_to_class = {}

    def fit_transform(self, texts: Sequence[str]) -> np.ndarray:
        """
        Mines keywords, builds labeling functions and fits the label models.

        Args:
            texts (Sequence[str]): Training notes.

        Returns:
            np.ndarray: Weak probabilities of shape [notes, categories],
            probabilities between 0 and 1.
        """

        counts, vocab = self._vectorizer(tfidf_trim(texts))
        logger.info("KeyClass: Training corpus vectorized")
        logger.info("KeyClass: %d number of keywords", len(vocab))
        keyword_embeddings = self._embed(list(vocab), self.batch_size)
        logger.info("KeyClass: Keyword embeddings generated")
        description_embeddings = self._embed(self.class_descriptions, batch_size=1)
        logger.info("KeyClass: Description embeddings generated")
        ktc = self._assign_keywords(vocab, keyword_embeddings, description_embeddings)
        self.keyword_to_class = ktc
        logger.info("KeyClass: Keyword to class map generated")
        probabilities = self._fit_label_models(counts, vocab)
        logger.info("KeyClass: Label model trained")
        return probabilities

    def _vectorizer(self, texts: Sequence[str]) -> tuple[spmatrix, np.ndarray]:
        """
        Counts keywords in the training notes.

        Args:
            texts (Sequence[str]): Training notes.

        Returns:
            Tuple[spmatrix, np.ndarray]: Sparse [notes, keywords] count
            matrix (CSC format) and the keyword vocabulary.
        """

        vectorizer = CountVectorizer(
            stop_words=VECTORIZER_STOP_WORDS,
            token_pattern=WORD_PATTERN,
            ngram_range=self.ngram_range,
            min_df=self.min_df,
            max_df=self.max_df,
        )
        counts = vectorizer.fit_transform(texts).tocsc()
        return counts, vectorizer.get_feature_names_out()

    def _embed(self, texts: list[str], batch_size: int) -> torch.Tensor:
        """
        Embeds short texts with the encoder.

        Args:
            texts (List[str]): Texts to embed.
            batch_size (int): Encoder batch size.

        Returns:
            torch.Tensor: Embeddings of shape [len(texts), dim] on the CPU.
        """

        self.encoder.eval()
        pooled = []
        with torch.no_grad():
            for batch in DataLoader(texts, batch_size):
                embeddings, mask = self.encoder(batch)
                pooled.append(mean_pooling(embeddings, mask).cpu())
        return torch.cat(pooled, dim=0)

    def _assign_keywords(
        self,
        vocab: np.ndarray,
        keyword_embeddings: torch.Tensor,
        description_embeddings: torch.Tensor,
    ) -> dict[str, int]:
        """
        Assigns each keyword to a category using centered embeddings.

        Embeddings are centered on the mean keyword embedding
        before cosine similarity. Each keyword goes to its most similar category.
        Each category keeps its top_k keywords with the largest margin over
        the second-best category. Most similar keywords that are left are added
        until it has min_lfs.

        Args:
            vocab (np.ndarray): Keyword vocabulary.
            keyword_embeddings (torch.Tensor): [keywords, dim] embeddings.
            description_embeddings (torch.Tensor): [categories, dim]
                embeddings.

        Returns:
            Dict[str, int]: Category id for every kept keyword.
        """

        center = keyword_embeddings.mean(dim=0, keepdim=True)
        kw = nn.functional.normalize(keyword_embeddings - center, dim=-1)
        desc = nn.functional.normalize(description_embeddings - center, dim=-1)
        sim = (kw @ desc.T).cpu().numpy()
        best_class = sim.argmax(axis=1)
        ordered = np.sort(sim, axis=1)
        margin = ordered[:, -1] - ordered[:, -2]
        keyword_to_class = {}
        for c in range(self.num_classes):
            idx = np.where(best_class == c)[0]
            for i in idx[np.argsort(-margin[idx])][: self.top_k]:
                keyword_to_class[str(vocab[i])] = c
        for c in range(self.num_classes):
            have = sum(1 for v in keyword_to_class.values() if v == c)
            for i in np.argsort(-sim[:, c]):
                if have >= self.min_lfs:
                    break
                k = str(vocab[i])
                if k not in keyword_to_class:
                    keyword_to_class[k] = c
                    have += 1
        return keyword_to_class

    def _fit_label_models(self, counts: spmatrix, vocab: np.ndarray) -> np.ndarray:
        """
        Fits one binary Snorkel label model per category.

        Each keyword is one labeling function. For each category, a labeling
        function votes 1 when its keyword appears in a note and -1 otherwise.
        Labeling functions that never change or duplicate another are dropped.
        A category with fewer than min_lfs remaining labeling functions
        gets probability 0 for every note. If Snorkel diverges, it retries with
        a 10x smaller learning rate and then falls back to the fraction of the
        category's keywords present in the note.

        Args:
            counts (spmatrix): [notes, keywords] keyword counts.
            vocab (np.ndarray): Keyword vocabulary.

        Returns:
            np.ndarray: Weak probabilities of shape [notes, categories].
        """

        index = {str(kw): i for i, kw in enumerate(vocab)}
        lf_cols, lf_class = [], []
        self.lf_keywords = []
        for cls in range(self.num_classes):
            for k in [k for k, c in self.keyword_to_class.items() if c == cls]:
                lf_cols.append([index[k]])
                lf_class.append(cls)
                self.lf_keywords.append([k])
        fired = np.stack(
            [
                np.asarray((counts[:, cols] > 0).sum(axis=1)).ravel() > 0
                for cols in lf_cols
            ],
            axis=1,
        )
        self.counts = counts
        self.vocab_index = index
        lf_class_arr = np.array(lf_class)
        probs = np.zeros((fired.shape[0], self.num_classes))
        try:
            from snorkel.labeling.model import LabelModel
        except ImportError as error:
            raise ImportError(
                "KeyClass needs the snorkel package. Install it with "
                "`pip install snorkel`."
            ) from error
        for cls in range(self.num_classes):
            cols = np.where(lf_class_arr == cls)[0]
            Lc = np.where(fired[:, cols], 1, -1)
            Lc = Lc[:, Lc.std(axis=0) > 0]
            if Lc.shape[1] > 0:
                Lc = np.unique(Lc, axis=1)
            # If less than min_lfs then skip class
            if Lc.shape[1] < self.min_lfs:
                continue
            for lr in (self.label_model_lr, self.label_model_lr / 10):
                try:
                    lm = LabelModel(cardinality=2, device="cpu", verbose=False)
                    lm.fit(
                        L_train=Lc,
                        n_epochs=self.label_model_epochs,
                        lr=lr,
                        seed=self.seed,
                    )
                    probs[:, cls] = lm.predict_proba(Lc)[:, 1]
                    break
                except Exception as error:  # noqa: BLE001
                    logger.debug(
                        "Label model failed for class %d at lr=%g: %s",
                        cls,
                        lr,
                        error,
                    )
                    continue
            else:
                logger.warning(
                    "Label model failed for class %d; using fraction of LFs fired", cls
                )
                probs[:, cls] = (Lc == 1).mean(axis=1)
        self.raw_probs = probs
        self.lf_class = lf_class_arr
        self.n_votes = fired.sum(axis=1)
        self.L = np.where(fired, lf_class_arr[None, :], -1)
        return probs


class KeyClass(BaseModel):
    """
    KeyClass downstream classifier trained only on weak labels.

    Train it with fit, not Trainer.train. forward reports the loss
    against the true labels so Trainer.evaluate works, but true labels
    can never train the model.

    Args:
        dataset (SampleDataset): Dataset with one text input and one
            multilabel output; used to read the feature and label keys.
        encoder (Optional[nn.Module]): Frozen text encoder returning
            (embeddings, mask). Defaults to Bio_ClinicalBERT.
        labeler (Optional[KeyClassLabeler]): Weak labeler. Built with the same
            encoder when None.
        classifier (Optional[nn.Module]): Classifier on top of the note
            embeddings. Defaults to _default_classifier.
        embedding_dim (int): Encoder output size.
        hidden_dims (Iterable[int]): Hidden layer sizes of the default
            classifier. Defaults to (256, 64).
        activation (Optional[nn.Module]): Activation of the default classifier.
        dropout (float): Dropout of the default classifier. Defaults to 0.5
        num_labels (Optional[int]): Number of categories. Defaults to the
            active category scheme.
        lr (float): Warm-up learning rate. Defaults to 1e-3
        warmup_epochs (int): Maximum warm-up epochs.
        warmup_batch_size (int): Warm-up batch size.
        warmup_patience (int): Warm-up epochs without improvement before
            stopping early.
        warmup_weight_decay (float): Weight decay during warm-up.
        self_train_weight_decay (float): Weight decay during self-training.
        self_train_lr (float): Self-training learning rate.
        self_train_chunk (int): Notes sampled per self-training round.
        self_train_batch_size (int): Self-training batch size.

    Examples:
        >>> model = KeyClass(train_dataset)
        >>> model.fit(train_dataset, seed=42)
        >>> out = model(text=["discharge summary text"])
        >>> out["y_prob"].shape
        torch.Size([1, 19])
    """

    def __init__(
        self,
        dataset: SampleDataset,
        encoder: nn.Module | None = None,
        labeler: KeyClassLabeler | None = None,
        classifier: nn.Module | None = None,
        embedding_dim: int = 768,
        hidden_dims: Iterable[int] = (256, 64),
        activation: nn.Module | None = None,
        dropout: float = 0.5,
        num_labels: int | None = None,
        lr: float = 1e-3,
        warmup_weight_decay: float = 1e-4,
        warmup_epochs: int = 20,
        warmup_batch_size: int = 128,
        warmup_patience: int = 3,
        self_train_lr: float = 1e-6,
        self_train_chunk: int = 400,
        self_train_batch_size: int = 8,
        self_train_weight_decay: float = 1e-4,
    ) -> None:
        num_labels = num_labels if num_labels is not None else get_num_categories()
        super().__init__(dataset=dataset)
        self.encoder = (
            encoder if encoder is not None else _default_encoder(embedding_dim)
        )
        self.labeler = (
            labeler if labeler is not None else KeyClassLabeler(encoder=self.encoder)
        )
        dimensions = (embedding_dim, *hidden_dims, num_labels)
        self.classifier = (
            classifier
            if classifier is not None
            else (
                _default_classifier(dimensions, activation=activation, dropout=dropout)
            )
        )
        self.text_key = self.feature_keys[0]
        self.label_key = self.label_keys[0]
        self.num_labels = num_labels
        self.lr = lr
        self.warmup_weight_decay = warmup_weight_decay
        self.warmup_epochs = warmup_epochs
        self.warmup_batch_size = warmup_batch_size
        self.warmup_patience = warmup_patience
        self.self_train_lr = self_train_lr
        self.self_train_chunk = self_train_chunk
        self.self_train_batch_size = self_train_batch_size
        self.self_train_weight_decay = self_train_weight_decay
        self.embedding_cache: dict[str, torch.Tensor] = {}
        self.register_buffer("x_mean", torch.zeros(embedding_dim))
        self.register_buffer("x_std", torch.ones(embedding_dim))

    def train(self, mode: bool = True) -> "KeyClass":
        """
        Sets training mode but keeps the frozen encoder in eval mode.

        Notes always maps to the same vector, so
        cached embeddings stay valid.

        Args:
            mode (bool): Training mode for the classifier.

        Returns:
            KeyClass: The model itself.
        """

        super().train(mode)
        self.encoder.eval()
        return self

    def fit(
        self, train_dataset: SampleDataset, seed: int | None = None
    ) -> "KeyClass":
        """
        Weak labeling, warm-up and self-training on the training split.

        Only the note texts are used; true labels are never read.

        Args:
            train_dataset (SampleDataset): Training split.
            seed (Optional[int]): Seed for torch and numpy.

        Returns:
            KeyClass: The fitted model.
        """

        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        texts = [sample[self.text_key] for sample in train_dataset]
        self.load_embedding_cache()
        X = self._embed(texts).cpu()
        self.x_mean.copy_(X.mean(0))
        self.x_std.copy_(X.std(0).clamp(min=1e-6))
        X = (X - self.x_mean.cpu()) / self.x_std.cpu()
        self.save_embedding_cache()

        self.weak_labels = self.labeler.fit_transform(texts)
        targets, mask = self._confident_targets(np.asarray(self.weak_labels))
        rows = torch.as_tensor(np.where(mask.sum(axis=1) > 0)[0])
        logger.info(
            "Training on %d notes with at least one confident weak label", len(rows)
        )
        self._train_top_confident(
            X[rows], torch.from_numpy(targets)[rows], torch.from_numpy(mask)[rows]
        )
        self._self_train(X)
        return self

    def _confident_targets(
        self, weak: np.ndarray, frac: float = 0.3
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Turns weak scores into binary warm-up targets and a loss mask.

        For each category, notes with probability above 1 - frac become positives
        and notes at or below frac become negatives. Notes in between are ignored.
        Categories with constant scores are skipped.

        Args:
            weak (np.ndarray): Weak scores [notes, categories`.
            frac (float): Fraction of notes treated as confident on both ends.

        Returns:
            Tuple[np.ndarray, np.ndarray]: Targets and mask, both [notes, categories].
        """

        n, k = weak.shape
        targets = np.zeros((n, k), dtype=np.float32)
        mask = np.zeros((n, k), dtype=np.float32)
        for c in range(k):
            s = weak[:, c]
            if s.std() < 1e-9:
                continue
            lo, hi = np.quantile(s, [frac, 1 - frac])
            pos = s > hi
            if not pos.any():
                pos = (s >= hi) & (s > lo)
            neg = s <= lo
            if not pos.any() or not neg.any():
                continue
            targets[pos, c] = 1.0
            mask[pos | neg, c] = 1.0
        return targets, mask

    @staticmethod
    def _masked_bce(
        logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Binary cross-entropy averaged over the unmasked entries.

        Args:
            logits (torch.Tensor): Classifier logits.
            y (torch.Tensor): Targets.
            mask (torch.Tensor): Binary mask.

        Returns:
            torch.Tensor: Scalar loss.
        """

        loss = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        return (loss * mask).sum() / mask.sum().clamp(min=1.0)

    def _train_top_confident(
        self, X: torch.Tensor, y: torch.Tensor, mask: torch.Tensor
    ) -> None:
        """
        Warm-up: trains the classifier on confident weak labels.

        Uses masked BCE so only confident entries count. When there are at
        least 50 notes, 10% of them are held out and training stops once their
        weak-label loss has not improved for warmup_patience epochs.
        No true labels are involved.

        Args:
            X (torch.Tensor): Standardized embeddings [notes, dim].
            y (torch.Tensor): Weak targets [notes, categories].
            mask (torch.Tensor): Binary mask.
        """

        n = len(X)
        perm = torch.randperm(n)
        n_val = n // 10 if n >= 50 else 0
        val, train = perm[:n_val], perm[n_val:]
        optimizer = torch.optim.Adam(
            self.classifier.parameters(),
            lr=self.lr,
            weight_decay=self.warmup_weight_decay,
        )
        best, best_state, waited = float("inf"), None, 0
        for _ in range(self.warmup_epochs):
            self.train()
            order = train[torch.randperm(len(train))]
            total = 0.0
            for i in range(0, len(order), self.warmup_batch_size):
                b = order[i : i + self.warmup_batch_size]
                loss = self._masked_bce(
                    self.classifier(X[b].to(self.device)),
                    y[b].to(self.device),
                    mask[b].to(self.device),
                )
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.classifier.parameters(), 1.0)
                optimizer.step()
                total += loss.item() * len(b) / len(order)
            if n_val:
                self.eval()
                with torch.no_grad():
                    total = self._masked_bce(
                        self.classifier(X[val].to(self.device)),
                        y[val].to(self.device),
                        mask[val].to(self.device),
                    ).item()
            if total < best - 1e-4:
                best, waited = total, 0
                best_state = copy.deepcopy(self.classifier.state_dict())
            else:
                waited += 1
                if waited >= self.warmup_patience:
                    break
        if best_state is not None:
            self.classifier.load_state_dict(best_state)

    def _self_train(self, X: torch.Tensor) -> None:
        """
        Self-training: refines the classifier against sharpened predictions.

        Each round samples self_train_chunk notes, computes the sharpened
        targets, and trains on them. Stops when predictions and targets
        agree on more than 99.8% of entries for 3 rounds in a row.

        Args:
            X (torch.Tensor): Standardized embeddings of all training notes.
        """

        opt = torch.optim.Adam(
            self.classifier.parameters(),
            lr=self.self_train_lr,
            weight_decay=self.self_train_weight_decay,
        )
        n = len(X)
        chunk = self.self_train_chunk
        batch_size = self.self_train_batch_size
        stalled = 0
        for _ in range(max(1, n // chunk)):
            inds = torch.randint(0, n, (chunk,))
            xb = X[inds].to(self.device)
            self.eval()
            with torch.no_grad():
                p = torch.sigmoid(self.classifier(xb))
                q = _sharpen_multilabel(p)
                agreement = ((p > 0.5) == (q > 0.5)).float().mean().item()
            stalled = stalled + 1 if agreement > 1 - 2e-3 else 0
            if stalled >= 3:
                break
            self.train()
            for i in range(0, chunk, batch_size):
                logits = self.classifier(xb[i : i + batch_size])
                loss = F.binary_cross_entropy_with_logits(logits, q[i : i + batch_size])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.classifier.parameters(), 1.0)
                opt.step()

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """
        Predicts category probabilities for a batch of notes.

        Args:
            **kwargs: Batch from a PyHealth dataloader. Must contain the text
                feature; may contain the multilabel target.

        Returns:
            Dict[str, torch.Tensor]: y_prob and logit of shape
            [batch, categories]. If labels are given then y_true and
            loss are also given.
        """

        x = (self._embed(kwargs[self.text_key]) - self.x_mean) / self.x_std
        logits = self.classifier(x)
        results = {"y_prob": torch.sigmoid(logits), "logit": logits}
        if self.label_key in kwargs:
            y_true = kwargs[self.label_key].to(logits.device).float()
            with torch.no_grad():  # reporting only: true labels never train KeyClass
                results["loss"] = F.binary_cross_entropy_with_logits(logits, y_true)
            results["y_true"] = y_true
        return results

    def load_embedding_cache(self, path: str = EMBEDDING_CACHE_PATH) -> None:
        """
        Loads cached note embeddings from disk.

        Args:
            path (str): Cache file path.
        """

        if os.path.exists(path):
            self.embedding_cache.update(torch.load(path))
            logger.info(
                "Loaded %d cached embeddings from %s", len(self.embedding_cache), path
            )

    def save_embedding_cache(self, path: str = EMBEDDING_CACHE_PATH) -> None:
        """
        Saves the note embedding cache to disk.

        Args:
            path (str): Cache file path.
        """

        torch.save(self.embedding_cache, path)

    def _embed(
        self,
        texts: Sequence[str],
        path: str = EMBEDDING_CACHE_PATH,
        batch_size: int = 32,
        save_every: int = 10,
    ) -> torch.Tensor:
        """Returns note embeddings, only encodes notes missing from the cache.

        Newly encoded notes are added to the cache, which is saved every
        save_every batches.

        Args:
            texts (Sequence[str]): Notes to embed.
            path (str): Cache file path.
            batch_size (int): Encoder batch size.
            save_every (int): Save the cache every this many batches.

        Returns:
            torch.Tensor: Embeddings of shape [len(texts), dim] on the
            model's device.
        """

        keys = [note_key(t) for t in texts]
        missing = []
        seen = set()
        for text in texts:
            key = note_key(text)
            if key not in self.embedding_cache and key not in seen:
                seen.add(key)
                missing.append(text)
        if len(missing) == 0:
            return torch.stack([self.embedding_cache[k] for k in keys]).to(self.device)
        else:
            logger.info("%d notes still need embeddings", len(missing))
        self.encoder.eval()
        batch_count = 0

        logger.info("Encoding %d notes", len(missing))

        with torch.no_grad():
            logger.info("batch size: %d", batch_size)
            for start in range(0, len(missing), batch_size):
                logger.debug("starting: %d", start)
                batch = missing[start : start + batch_size]
                vectors = self.embed_notes(batch).cpu()
                for note, vector in zip(batch, vectors):
                    self.embedding_cache[note_key(note)] = vector
                batch_count += 1
                if batch_count % save_every == 0:
                    torch.save(self.embedding_cache, path)
        torch.save(self.embedding_cache, path)
        return torch.stack([self.embedding_cache[k] for k in keys]).to(self.device)

    def embed_notes(self, texts: Sequence[str]) -> torch.Tensor:
        """
        Encodes notes into one vector each by averaging their chunks.

        Args:
            texts (Sequence[str]): Notes to encode.

        Returns:
            torch.Tensor: Embeddings of shape [len(texts), dim].
        """

        embeddings, mask = self.encoder(texts)
        return mean_pooling(embeddings, mask)
