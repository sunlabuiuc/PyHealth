"""Retrieval and n-gram baselines for chest X-ray report generation.

Authors: Caroline Stoklosinski (cstokl3), Sarah Downden (sdowden2)
Paper: William Boag, Tzu-Ming Harry Hsu, Matthew McDermott, Gabriela Berner,
    Emily Alsentzer, and Peter Szolovits. "Baselines for Chest X-Ray Report
    Generation." PMLR 116:126-140, 2020.
    https://proceedings.mlr.press/v116/boag20a.html
    Code: https://github.com/wboag/cxr-baselines
Description:
    The non-neural baselines of Boag et al., which calibrate what a given
    BLEU, CIDEr or clinical score means:

    - :class:`RandomReportRetrieval` returns a random training report.
    - :class:`NearestNeighborReportRetrieval` returns the report of the most
      similar training image (cosine similarity of image features). With
      ``k > 1`` it returns a *consensus* report instead: of the ``k`` nearest
      neighbors, the one whose report is closest to the centroid of their
      TF-IDF report vectors (an extension the authors suggest, not in the
      paper).
    - :class:`ConditionalNGramReportGenerator` fits an n-gram language model
      on the reports of each query image's nearest training images and
      samples a report from it.

    None of them is trained by gradient descent, so they are plain classes
    with ``fit`` and ``generate`` rather than :class:`BaseModel` subclasses.
    Reports are token lists, e.g. from
    :func:`~pyhealth.tasks.cxr_report_generation.tokenize_report`.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence

import numpy as np

Report = Sequence[str]


def _as_matrix(features: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    matrix = np.asarray(features, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError(f"features must be 2-D (n, dim), got shape {matrix.shape}")
    return matrix


def _unit_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def _check_fit(features: np.ndarray, reports: Sequence[Report]) -> None:
    if len(features) != len(reports):
        raise ValueError(f"got {len(features)} feature rows but {len(reports)} reports")
    if len(reports) == 0:
        raise ValueError("cannot fit on zero reports")


class RandomReportRetrieval:
    """Returns a randomly chosen training report, ignoring the image.

    The paper's lower bound: fluent radiology text with no relation to the
    query image.

    Args:
        seed: Seed of the random choice.

    Examples:
        >>> baseline = RandomReportRetrieval(seed=0).fit(
        ...     [["no", "effusion", "."], ["small", "effusion", "."]]
        ... )
        >>> len(baseline.generate(num_reports=3))
        3
    """

    def __init__(self, seed: int | None = None) -> None:
        self.seed = seed
        self.reports: list[list[str]] = []

    def fit(self, reports: Sequence[Report]) -> RandomReportRetrieval:
        """Stores the training reports.

        Args:
            reports: Training reports as token lists.

        Returns:
            self, to allow chaining.
        """
        if len(reports) == 0:
            raise ValueError("cannot fit on zero reports")
        self.reports = [list(report) for report in reports]
        return self

    def generate(
        self,
        features: np.ndarray | None = None,
        num_reports: int | None = None,
    ) -> list[list[str]]:
        """Draws one training report per query.

        Args:
            features: Query features; only their number of rows is used.
            num_reports: Number of reports, when ``features`` is not given.

        Returns:
            One token list per query.
        """
        if not self.reports:
            raise RuntimeError("call fit() before generate()")
        count = len(features) if features is not None else num_reports
        if count is None:
            raise ValueError("pass features or num_reports")
        rng = np.random.default_rng(self.seed)
        return [
            list(self.reports[i]) for i in rng.integers(len(self.reports), size=count)
        ]


class NearestNeighborReportRetrieval:
    """Returns the report of the most similar training image.

    Similarity is the cosine similarity of image feature vectors. With
    ``k = 1`` this is the paper's 1-NN baseline. With ``k > 1`` it returns
    the k-NN *consensus* report: among the ``k`` nearest training images,
    the one whose report has the highest cosine similarity to the mean
    TF-IDF vector of the ``k`` reports, which trades some image specificity
    for a more typical report.

    Args:
        k: Number of neighbors (1 = plain nearest neighbor).
        batch_size: Query rows per similarity matrix block.

    Examples:
        >>> import numpy as np
        >>> train = np.array([[1.0, 0.0], [0.0, 1.0]])
        >>> reports = [["no", "effusion"], ["large", "effusion"]]
        >>> knn = NearestNeighborReportRetrieval(k=1).fit(train, reports)
        >>> knn.generate(np.array([[0.1, 0.9]]))
        [['large', 'effusion']]
    """

    def __init__(self, k: int = 1, batch_size: int = 1024) -> None:
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        self.k = k
        self.batch_size = batch_size
        self.features: np.ndarray | None = None
        self.reports: list[list[str]] = []
        self._tfidf: list[dict[str, float]] = []

    def fit(
        self, features: np.ndarray, reports: Sequence[Report]
    ) -> NearestNeighborReportRetrieval:
        """Stores L2-normalized training features and their reports.

        Args:
            features: Training image features, shape ``(n, dim)``.
            reports: The ``n`` training reports as token lists.

        Returns:
            self, to allow chaining.
        """
        matrix = _as_matrix(features)
        _check_fit(matrix, reports)
        self.features = _unit_rows(matrix)
        self.reports = [list(report) for report in reports]
        self._tfidf = _tfidf_vectors(self.reports) if self.k > 1 else []
        return self

    def neighbors(self, features: np.ndarray, k: int | None = None) -> np.ndarray:
        """Indices of the ``k`` most similar training images per query.

        Args:
            features: Query features, shape ``(m, dim)``.
            k: Number of neighbors; defaults to ``self.k``.

        Returns:
            Integer array ``(m, k)``, most similar first.
        """
        if self.features is None:
            raise RuntimeError("call fit() before neighbors()")
        k = min(k or self.k, len(self.reports))
        queries = _unit_rows(_as_matrix(features))
        if queries.shape[1] != self.features.shape[1]:
            raise ValueError(
                f"query dim {queries.shape[1]} != training dim {self.features.shape[1]}"
            )
        result = np.empty((len(queries), k), dtype=np.int64)
        for start in range(0, len(queries), self.batch_size):
            sims = queries[start : start + self.batch_size] @ self.features.T
            top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
            order = np.argsort(-np.take_along_axis(sims, top, axis=1), axis=1)
            result[start : start + len(sims)] = np.take_along_axis(top, order, axis=1)
        return result

    def generate(self, features: np.ndarray) -> list[list[str]]:
        """Retrieves one training report per query image.

        Args:
            features: Query features, shape ``(m, dim)``.

        Returns:
            One token list per query.
        """
        reports = []
        for row in self.neighbors(features):
            index = row[0] if self.k == 1 else self._consensus(row)
            reports.append(list(self.reports[index]))
        return reports

    def _consensus(self, candidates: np.ndarray) -> int:
        vectors = [self._tfidf[i] for i in candidates]
        centroid: dict[str, float] = defaultdict(float)
        for vector in vectors:
            for token, weight in vector.items():
                centroid[token] += weight / len(vectors)
        scores = [_cosine(vector, centroid) for vector in vectors]
        return int(candidates[int(np.argmax(scores))])


def _tfidf_vectors(reports: Sequence[Report]) -> list[dict[str, float]]:
    """Unit-length TF-IDF vectors of the reports, as sparse dicts."""
    document_frequency = Counter(token for report in reports for token in set(report))
    total = len(reports)
    vectors = []
    for report in reports:
        counts = Counter(report)
        vector = {
            token: count * math.log((1 + total) / (1 + document_frequency[token]))
            for token, count in counts.items()
        }
        norm = math.sqrt(sum(w * w for w in vector.values())) or 1.0
        vectors.append({token: w / norm for token, w in vector.items()})
    return vectors


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    dot = sum(weight * b.get(token, 0.0) for token, weight in a.items())
    norm = math.sqrt(sum(w * w for w in b.values())) or 1.0
    return dot / norm


class ConditionalNGramReportGenerator:
    """Samples a report from an n-gram model of the query's neighbors.

    For each query image, an n-gram language model is counted from the
    reports of its ``num_neighbors`` nearest training images (cosine
    similarity of features), and a report is sampled token by token from it,
    as in the authors' ``ngram.ipynb``.

    Args:
        n: Order of the n-gram model (1, 2 or 3 in the paper).
        num_neighbors: Training images whose reports form the model (100 in
            the paper).
        max_length: Maximum number of sampled tokens.
        seed: Seed of the sampling.

    Examples:
        >>> import numpy as np
        >>> train = np.eye(3)
        >>> reports = [["no", "effusion", "."]] * 3
        >>> model = ConditionalNGramReportGenerator(n=2, num_neighbors=2, seed=0)
        >>> model.fit(train, reports).generate(np.array([[1.0, 0.0, 0.0]]))
        [['no', 'effusion', '.']]
    """

    START = "<s>"
    END = "</s>"

    def __init__(
        self,
        n: int = 3,
        num_neighbors: int = 100,
        max_length: int = 100,
        seed: int | None = None,
    ) -> None:
        if n < 1:
            raise ValueError(f"n must be at least 1, got {n}")
        self.n = n
        self.num_neighbors = num_neighbors
        self.max_length = max_length
        self.seed = seed
        self._retrieval = NearestNeighborReportRetrieval(k=1)

    def fit(
        self, features: np.ndarray, reports: Sequence[Report]
    ) -> ConditionalNGramReportGenerator:
        """Stores the training features and reports.

        Args:
            features: Training image features, shape ``(n, dim)``.
            reports: The training reports as token lists.

        Returns:
            self, to allow chaining.
        """
        self._retrieval.fit(features, reports)
        return self

    def language_model(self, reports: Sequence[Report]) -> dict[tuple, Counter]:
        """Counts next-token frequencies for every ``n - 1`` token context.

        Args:
            reports: Reports to count, as token lists.

        Returns:
            Mapping from context tuple to a Counter of next tokens.
        """
        model: dict[tuple, Counter] = defaultdict(Counter)
        pad = [self.START] * (self.n - 1)
        for report in reports:
            tokens = pad + list(report) + [self.END]
            for i in range(len(pad), len(tokens)):
                model[tuple(tokens[i - self.n + 1 : i])][tokens[i]] += 1
        return model

    def generate(self, features: np.ndarray) -> list[list[str]]:
        """Samples one report per query image.

        Args:
            features: Query features, shape ``(m, dim)``.

        Returns:
            One token list per query.
        """
        rng = np.random.default_rng(self.seed)
        neighbor_rows = self._retrieval.neighbors(features, k=self.num_neighbors)
        reports = []
        for row in neighbor_rows:
            model = self.language_model([self._retrieval.reports[i] for i in row])
            reports.append(self._sample(model, rng))
        return reports

    def _sample(
        self, model: dict[tuple, Counter], rng: np.random.Generator
    ) -> list[str]:
        tokens = [self.START] * (self.n - 1)
        generated: list[str] = []
        while len(generated) < self.max_length:
            context = tuple(tokens[len(tokens) - self.n + 1 :]) if self.n > 1 else ()
            counts = model.get(context)
            if not counts:
                break
            words = list(counts)
            weights = np.fromiter(counts.values(), dtype=np.float64)
            token = words[rng.choice(len(words), p=weights / weights.sum())]
            if token == self.END:
                break
            generated.append(token)
            tokens.append(token)
        return generated
