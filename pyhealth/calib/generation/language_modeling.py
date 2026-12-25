"""
Conformal language modeling: sampled prediction sets for generative models.

Paper:

    Quach, Victor, Adam Fisch, Tal Schuster, Adam Yala, Jae Ho Sohn, Tommi
    Jaakkola, and Regina Barzilay. "Conformal Language Modeling." ICLR 2024.
    https://arxiv.org/abs/2306.10193

The configuration search is Pareto testing (Laufer-Goldshtein et al., "Efficiently
Controlling Multiple Risks with Pareto Testing", ICLR 2023) with the binomial
p-values and fixed sequence testing of Learn Then Test (Angelopoulos et al.).
"""

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import binom

__all__ = [
    "ConformalLanguageModeling",
    "GenerationRecord",
    "jaccard_similarity",
    "length_normalized_quality",
    "rouge_l",
]

SCORES = ("first_k", "first_k_reject", "max", "sum")


@dataclass
class GenerationRecord:
    """The samples drawn for one input, in the order they were drawn.

    Args:
        quality: Quality of each sample, higher is better (shape ``(k,)``), for
            example :func:`length_normalized_quality`.
        similarity: Pairwise similarity in [0, 1] (shape ``(k, k)``).
        admissible: Whether each sample is acceptable (shape ``(k,)``); needed for
            calibration and evaluation only.

    Examples:
        >>> record = GenerationRecord.from_samples(
        ...     ["a b", "a b", "c"], quality=[0.9, 0.5, 0.2],
        ...     similarity=rouge_l, admissible=lambda text: text == "c",
        ... )
        >>> record.similarity[0].tolist(), record.admissible.tolist()
        ([1.0, 1.0, 0.0], [False, False, True])
    """

    quality: np.ndarray
    similarity: np.ndarray
    admissible: np.ndarray | None = None

    def __post_init__(self):
        self.quality = np.asarray(self.quality, dtype=np.float64).reshape(-1)
        k = len(self.quality)
        self.similarity = np.asarray(self.similarity, dtype=np.float64)
        if k < 1 or self.similarity.shape != (k, k):
            raise ValueError("need at least one sample and a (k, k) similarity matrix")
        if not np.isfinite(self.quality).all() or not np.isfinite(self.similarity).all():
            raise ValueError("quality and similarity must be finite")
        if self.admissible is not None:
            self.admissible = np.asarray(self.admissible, dtype=bool).reshape(-1)
            if len(self.admissible) != k:
                raise ValueError("admissible needs one value per sample")

    @classmethod
    def from_samples(
        cls,
        samples: Sequence,
        quality: Sequence[float],
        similarity: Callable,
        admissible: Callable | None = None,
    ) -> "GenerationRecord":
        """Build a record from raw samples and similarity and admission functions."""
        matrix = [[similarity(a, b) for b in samples] for a in samples]
        judged = None if admissible is None else [admissible(a) for a in samples]
        return cls(quality, matrix, judged)


def length_normalized_quality(log_probability: float, length: int, power: float = 0.6) -> float:
    """``exp(log p / lp)`` with ``lp = (5 + length)^power / 6^power`` (Wu et al., 2016).

    Examples:
        >>> round(length_normalized_quality(-1.0, 1), 4)
        0.3679
    """
    penalty = (5.0 + length) ** power / 6.0**power
    return float(np.exp(log_probability / penalty))


def jaccard_similarity(first: Sequence[Hashable], second: Sequence[Hashable]) -> float:
    """Size of the intersection over the union of two collections (1 if both empty).

    Examples:
        >>> jaccard_similarity(["a", "b"], ["b", "c"])
        0.3333333333333333
    """
    a, b = set(first), set(second)
    return 1.0 if not a | b else len(a & b) / len(a | b)


def rouge_l(candidate: str, reference: str) -> float:
    """ROUGE-L F-measure of two texts, on lowercased whitespace tokens.

    A small dependency-free similarity for this method. The scorer in
    :mod:`pyhealth.nlp.metrics` needs the ``rouge_score`` package and tokenizes differently.

    Examples:
        >>> round(rouge_l("the heart is normal", "heart size is normal"), 3)
        0.75
    """
    a, b = candidate.lower().split(), reference.lower().split()
    if not a or not b:
        return float(a == b)
    previous = [0] * (len(b) + 1)
    for token in a:
        current = [0]
        for j, other in enumerate(b, 1):
            current.append(previous[j - 1] + 1 if token == other else max(previous[j], current[j - 1]))
        previous = current
    common = previous[-1]
    if not common:
        return 0.0
    precision, recall = common / len(a), common / len(b)
    return 2 * precision * recall / (precision + recall)


class ConformalLanguageModeling:
    """Prediction sets of generated outputs that contain an acceptable one.

    Samples are taken one at a time (Algorithm 1). A sample is dropped if its quality
    is below ``lambda2`` or its similarity to a kept sample is above ``lambda1``;
    otherwise it joins the set, and sampling stops once the set's confidence reaches
    ``lambda3``. :meth:`calibrate` finds ``(lambda1, lambda2, lambda3)`` such that,
    with probability at least ``1 - delta`` over the calibration data, a new input's
    set holds at least one admissible sample with probability at least ``1 - epsilon``
    (Theorem 4.2). If no configuration can be certified, the method abstains: every
    sample is returned, :attr:`abstained` is True and no guarantee applies.

    Args:
        alpha: Tolerated share of inputs whose set has no admissible sample (the
            paper's epsilon).
        delta: Tolerated probability that the calibration data mislead.
        score: Set confidence: ``"max"`` or ``"sum"`` of the kept qualities,
            ``"first_k"`` (number of samples, nothing dropped) or
            ``"first_k_reject"`` (number of samples, near-duplicates dropped).
        n_thresholds: Values tried per quality-based threshold (and for ``lambda1``).
        optimize_fraction: Share of the calibration data used to order the
            configurations; the rest tests them (the paper uses one third).
        set_weight: ``rho1``, the weight of the set size when choosing among certified
            configurations.
        excess_weight: ``rho2``, the weight of the share of samples drawn after the
            first admissible one.
        random_state: Seed of the calibration split.

    Examples:
        >>> from pyhealth.calib.generation import ConformalLanguageModeling
        >>> method = ConformalLanguageModeling(alpha=0.2)  # doctest: +SKIP
        >>> method.calibrate(records)  # doctest: +SKIP
        >>> method.predict(record)["indices"]  # doctest: +SKIP
    """

    def __init__(
        self,
        alpha: float = 0.1,
        delta: float = 0.1,
        score: str = "max",
        n_thresholds: int = 10,
        optimize_fraction: float = 1 / 3,
        set_weight: float = 0.5,
        excess_weight: float = 0.5,
        random_state: int = 0,
    ):
        for name, value in (("alpha", alpha), ("delta", delta), ("optimize_fraction", optimize_fraction)):
            if isinstance(value, bool) or not 0 < value < 1:
                raise ValueError(f"{name} must be in (0, 1), got {value!r}")
        if score not in SCORES:
            raise ValueError(f"score must be one of {SCORES}, got {score!r}")
        if int(n_thresholds) != n_thresholds or n_thresholds < 2:
            raise ValueError("n_thresholds must be an integer of at least 2")
        self.alpha, self.delta, self.score = float(alpha), float(delta), score
        self.n_thresholds = int(n_thresholds)
        self.optimize_fraction = float(optimize_fraction)
        self.set_weight, self.excess_weight = float(set_weight), float(excess_weight)
        self.random_state = random_state
        self.config = None
        self.abstained = None

    def _grid(self, records):
        """Candidate (lambda1, lambda2, lambda3) rows."""
        k_max = max(len(r.quality) for r in records)
        qualities = np.concatenate([r.quality for r in records])
        fractions = np.linspace(0, 1, self.n_thresholds)
        diversity = fractions if self.score != "first_k" else np.array([1.0])
        floor = (
            np.unique(np.concatenate([[-np.inf], np.quantile(qualities, fractions[:-1])]))
            if self.score in ("max", "sum")
            else np.array([-np.inf])
        )
        if self.score.startswith("first_k"):
            confidence = np.arange(1, k_max + 1, dtype=float)
        elif self.score == "max":
            confidence = np.append(np.unique(np.quantile(qualities, fractions)), np.inf)
        else:
            totals = np.concatenate([np.cumsum(r.quality) for r in records])
            confidence = np.append(np.unique(np.quantile(totals, fractions)), np.inf)
        grid = np.array(np.meshgrid(diversity, floor, confidence, indexing="ij"))
        return grid.reshape(3, -1).T

    def _run(self, record, configs):
        """Algorithm 1 for every configuration: kept samples and samples drawn."""
        similarity_max, quality_min, stop_at = configs.T
        count, k = len(configs), len(record.quality)
        kept = np.zeros((count, k), dtype=bool)
        running = np.ones(count, dtype=bool)
        drawn = np.full(count, k)
        best = np.full(count, -np.inf)
        total = np.zeros(count)
        for index in range(k):
            quality = record.quality[index]
            nearest = np.where(kept, record.similarity[index], -np.inf).max(axis=1)
            keep = running & (quality >= quality_min) & (nearest <= similarity_max)
            kept[keep, index] = True
            best[keep] = np.maximum(best[keep], quality)
            total[keep] += quality
            if self.score == "max":
                confidence = best
            elif self.score == "sum":
                confidence = total
            else:
                confidence = np.full(count, index + 1.0)
            stop = keep & (confidence >= stop_at)
            drawn[stop] = index + 1
            running &= ~stop
        return kept, drawn

    def _evaluate(self, records, configs):
        """Per record and configuration: missed, and the efficiency cost."""
        missed = np.empty((len(records), len(configs)), dtype=bool)
        cost = np.empty((len(records), len(configs)))
        for i, record in enumerate(records):
            kept, drawn = self._run(record, configs)
            missed[i] = ~(kept & record.admissible).any(axis=1)
            found = np.flatnonzero(record.admissible)
            first = found[0] + 1 if len(found) else len(record.quality)
            excess = np.maximum(drawn - first, 0) / drawn
            cost[i] = self.set_weight * kept.sum(axis=1) + self.excess_weight * excess
        return missed, cost

    def _p_values(self, missed):
        """Binomial tail p-values of "the miss rate exceeds alpha" (Lemma 4.1)."""
        return binom.cdf(missed.sum(axis=0), len(missed), self.alpha)

    def calibrate(self, records: Sequence[GenerationRecord]):
        """Choose the thresholds on inputs not used to train the generator.

        Args:
            records: One :class:`GenerationRecord` with ``admissible`` per input.

        The records are split in two. The candidate configurations and their testing
        order come from the optimization split, and fixed sequence testing on the rest
        certifies a leading run of them. The certified configurations control the miss
        rate simultaneously, so choosing the cheapest on all records keeps the guarantee.
        """
        records = list(records)
        if len(records) < 2 or any(r.admissible is None for r in records):
            raise ValueError("calibration needs at least two records with admissible labels")
        order = np.random.default_rng(self.random_state).permutation(len(records))
        n_opt = min(max(round(self.optimize_fraction * len(records)), 1), len(records) - 1)
        optimize = [records[i] for i in order[:n_opt]]
        test = [records[i] for i in order[n_opt:]]
        # from the optimization split only, so the candidates do not depend on the testing split
        configs = self._grid(optimize)

        # Stage 1: the Pareto frontier of (miss rate, cost), most promising first
        missed, cost = self._evaluate(optimize, configs)
        risk, efficiency = missed.mean(axis=0), cost.mean(axis=0)
        ranking = np.lexsort((efficiency, risk))
        frontier, best_cost = [], np.inf
        for index in ranking:
            if efficiency[index] < best_cost:
                frontier.append(index)
                best_cost = efficiency[index]
        frontier = np.array(frontier)

        # Stage 2: fixed sequence testing on the remaining data
        missed, _ = self._evaluate(test, configs[frontier])
        passed = self._p_values(missed) < self.delta
        n_valid = len(passed) if passed.all() else int(np.argmin(passed))
        if not n_valid:
            self.config, self.abstained = None, True
            return
        valid = configs[frontier[:n_valid]]
        _, cost = self._evaluate(records, valid)
        self.config = valid[int(np.argmin(cost.mean(axis=0)))]
        self.abstained = False

    def predict(self, record: GenerationRecord) -> dict:
        """The prediction set of one input.

        Returns:
            ``indices`` of the samples in the set, ``drawn`` (samples taken) and
            ``abstained``.
        """
        if self.abstained is None:
            raise RuntimeError("ConformalLanguageModeling must be calibrated first")
        if self.abstained:
            k = len(record.quality)
            return {"indices": list(range(k)), "drawn": k, "abstained": True}
        kept, drawn = self._run(record, self.config[None, :])
        return {
            "indices": [int(i) for i in np.flatnonzero(kept[0])],
            "drawn": int(drawn[0]),
            "abstained": False,
        }
