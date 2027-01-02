"""Metrics for radiology report generation.

Authors: Caroline Stoklosinski (cstokl3), Sarah Downden (sdowden2)
Paper: William Boag, Tzu-Ming Harry Hsu, Matthew McDermott, Gabriela Berner,
    Emily Alsentzer, and Peter Szolovits. "Baselines for Chest X-Ray Report
    Generation." PMLR 116:126-140, 2020.
    https://proceedings.mlr.press/v116/boag20a.html
Description:
    Boag et al. score generated reports two ways:

    - Language quality: corpus BLEU-1 to BLEU-4 and CIDEr-D, as computed by
      ``pycocoevalcap`` (:func:`bleu_scores`, :func:`cider_d`).
    - Clinical accuracy: generated and reference reports are labeled for the
      14 CheXpert observations, and agreement is macro-averaged over them
      (:func:`clinical_efficacy`).

    The paper labels reports with the rule-based CheXpert labeler, which needs
    an old NLP stack. :class:`CheXpertKeywordLabeler` is a small,
    dependency-free stand-in that follows the same scheme (mention phrases,
    then negation and uncertainty rules, then aggregation into 14 labels).
    It is an approximation: use it to compare systems against each other, or
    pass labels from CheXpert/CheXbert to :func:`clinical_efficacy` instead.
"""

from __future__ import annotations

import math
import re
import warnings
from collections import Counter, defaultdict
from collections.abc import Sequence

import numpy as np

CHEXPERT_LABELS = (
    "No Finding",
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Lesion",
    "Lung Opacity",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
)
"""The 14 CheXpert observations, in the labeler's column order."""

POSITIVE, NEGATIVE, UNCERTAIN = 1.0, 0.0, -1.0
"""Label values, as in CheXpert; a blank (not mentioned) label is NaN."""

TextOrTokens = str | Sequence[str]


def _tokens(report: TextOrTokens) -> list[str]:
    return report.split() if isinstance(report, str) else list(report)


def bleu_scores(
    references: Sequence[TextOrTokens],
    hypotheses: Sequence[TextOrTokens],
    max_n: int = 4,
) -> dict[str, float]:
    """Corpus-level cumulative BLEU-1 to BLEU-``max_n``.

    Args:
        references: One reference report per example, as a space-separated
            string or a token list.
        hypotheses: One generated report per example, in the same format.
        max_n: Highest n-gram order.

    Returns:
        ``{"bleu_1": ..., ..., "bleu_<max_n>": ...}``.

    Raises:
        ValueError: If the inputs differ in length or are empty.
        ImportError: If ``nltk`` is not installed.

    Examples:
        >>> scores = bleu_scores(["no acute process ."], ["no acute process ."])
        >>> round(scores["bleu_1"], 3), round(scores["bleu_4"], 3)
        (1.0, 1.0)
    """
    try:
        from nltk.translate.bleu_score import corpus_bleu
    except ImportError as err:
        raise ImportError(
            "bleu_scores needs nltk; install it with `pip install pyhealth[nlp]`."
        ) from err

    if len(references) != len(hypotheses) or not references:
        raise ValueError("need the same, non-zero number of references and hypotheses")
    refs = [[_tokens(r)] for r in references]
    hyps = [_tokens(h) for h in hypotheses]
    scores = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # nltk warns when an order has no match
        for n in range(1, max_n + 1):
            scores[f"bleu_{n}"] = float(corpus_bleu(refs, hyps, weights=(1.0 / n,) * n))
    return scores


def _ngram_counts(tokens: Sequence[str], n: int) -> Counter:
    counts: Counter = Counter()
    for k in range(1, n + 1):
        for i in range(len(tokens) - k + 1):
            counts[tuple(tokens[i : i + k])] += 1
    return counts


def cider_d(
    references: Sequence[TextOrTokens],
    hypotheses: Sequence[TextOrTokens],
    n: int = 4,
    sigma: float = 6.0,
) -> float:
    """CIDEr-D, as in ``pycocoevalcap`` (Vedantam et al., CVPR 2015).

    TF-IDF weighted n-gram vectors (n = 1..4, document frequencies from the
    references), clipped cosine similarity, a Gaussian penalty on the length
    difference, averaged over n and scaled by 10.

    Args:
        references: One reference report per example.
        hypotheses: One generated report per example.
        n: Highest n-gram order.
        sigma: Width of the length penalty.

    Returns:
        The corpus CIDEr-D score (mean over examples).

    Raises:
        ValueError: If the inputs differ in length or are empty.

    Examples:
        >>> refs = ["no effusion .", "large effusion .", "heart is enlarged ."]
        >>> round(cider_d(refs, refs), 3) > round(cider_d(refs, refs[::-1]), 3)
        True
    """
    if len(references) != len(hypotheses) or not references:
        raise ValueError("need the same, non-zero number of references and hypotheses")
    ref_counts = [_ngram_counts(_tokens(r), n) for r in references]
    hyp_counts = [_ngram_counts(_tokens(h), n) for h in hypotheses]
    document_frequency: Counter = Counter()
    for counts in ref_counts:
        document_frequency.update(counts.keys())
    log_total = math.log(float(len(references)))

    def to_vector(counts: Counter) -> tuple[list[dict], list[float], int]:
        vectors: list[dict] = [defaultdict(float) for _ in range(n)]
        norms = [0.0] * n
        length = 0
        for ngram, term_freq in counts.items():
            order = len(ngram) - 1
            df = math.log(max(1.0, document_frequency[ngram]))
            vectors[order][ngram] = term_freq * (log_total - df)
            norms[order] += vectors[order][ngram] ** 2
            if order == 1:
                length += term_freq
        return vectors, [math.sqrt(x) for x in norms], length

    total = 0.0
    for hyp, ref in zip(hyp_counts, ref_counts):
        vec_h, norm_h, len_h = to_vector(hyp)
        vec_r, norm_r, len_r = to_vector(ref)
        penalty = math.exp(-((len_h - len_r) ** 2) / (2 * sigma**2))
        score = 0.0
        for order in range(n):
            value = sum(
                min(weight, vec_r[order][g]) * vec_r[order][g]
                for g, weight in vec_h[order].items()
            )
            if norm_h[order] and norm_r[order]:
                value /= norm_h[order] * norm_r[order]
            score += value * penalty
        total += score / n * 10.0
    return total / len(references)


_PHRASES: dict[str, tuple[str, ...]] = {
    "Enlarged Cardiomediastinum": (
        r"enlarged cardiomediastin\w*",
        (
            r"cardiomediastinal (?:silhouette|contours?) (?:is |are )?(?:\w+ )?"
            r"(?:enlarged|widened)"
        ),
        r"widen\w* (?:of )?(?:the )?(?:superior )?mediastin\w*",
        r"mediastin\w* (?:is |are )?(?:\w+ )?(?:widen\w*|enlarg\w*)",
    ),
    "Cardiomegaly": (
        r"cardiomegaly",
        r"enlarge\w* (?:of )?(?:the )?(?:heart|cardiac)\w*",
        (
            r"(?:heart|cardiac silhouette|cardiac size|heart size)"
            r"(?: is| are| remains| appears)? (?:\w+ )?(?:enlarged|large)"
        ),
        r"cardiac enlargement",
    ),
    "Lung Lesion": (
        r"nodul\w*",
        r"\bmass(?:es)?\b",
        r"\blesions?\b",
        r"\btumou?rs?\b",
        r"neoplasm\w*",
        r"carcinoma",
        r"metasta\w*",
        r"cavitar\w*",
    ),
    "Lung Opacity": (
        r"opaci\w*",
        r"infiltrat\w*",
        r"\bdensit(?:y|ies)\b",
        r"\bhaz(?:y|iness)\b",
        r"airspace disease",
        r"ground[- ]glass",
        r"reticul\w*",
        r"interstitial (?:markings?|abnormalit\w*|disease|prominence)",
    ),
    "Edema": (
        r"\bedema\b",
        r"heart failure",
        r"\bchf\b",
        r"(?:vascular|pulmonary|venous) congestion",
        r"vascular (?:engorgement|prominence|redistribution)",
        r"kerley",
    ),
    "Consolidation": (r"consolidat\w*",),
    "Pneumonia": (r"pneumonia", r"infecti\w*", r"\baspiration\b"),
    "Atelectasis": (r"atelecta\w*", r"\bcollapse\w*"),
    "Pneumothorax": (r"pneumothora\w*",),
    "Pleural Effusion": (
        r"(?<!pericardial )effusions?",
        r"pleural fluid",
        r"hydrothorax",
        r"blunt\w* (?:of )?(?:the )?(?:\w+ )?costophrenic",
    ),
    "Pleural Other": (
        r"pleural (?:thickening|plaques?|scar\w*|calcification\w*)",
        r"fibrothorax",
        r"pleural-parenchymal scar\w*",
    ),
    "Fracture": (r"fractur\w*",),
    "Support Devices": (
        r"\btubes?\b",
        r"catheters?",
        r"\bpicc\b",
        r"\blines?\b",
        r"pacemaker",
        r"\bpacer\b",
        r"defibrillator",
        r"\ba?icd\b",
        r"\bleads?\b",
        r"\bstents?\b",
        r"\bdrains?\b",
        r"\bport-?a-?cath\b",
        r"valve replacement",
        r"prosthetic valve",
        r"sternotomy wires",
        r"tracheostomy",
    ),
}
_PSEUDO_NEGATION = re.compile(
    r"\bno (?:significant |interval |appreciable |substantial )?"
    r"(?:change|increase|decrease|difference|worsening|improvement)\b"
    r"|\bnot (?:significantly )?(?:changed|increased|decreased|improved|worsened)\b"
)
_NEGATION = re.compile(
    r"\b(?:no|not|without|negative for|free of|absence of|resolution of|"
    r"resolved|clear of|rules? out|ruled out|excluded?|no evidence of)\b"
)
_UNCERTAINTY = re.compile(
    r"\b(?:may|might|could|possibl[ey]|probabl[ey]|likely|suggest\w*|"
    r"question\w*|cannot be (?:excluded|ruled out)|cannot exclude|"
    r"can ?not (?:be )?(?:excluded|ruled out)|differential|concern\w* for|"
    r"suspici\w*|suspect\w*|versus|vs|equivocal|borderline|presum\w*|"
    r"consider\w*|indeterminate)\b"
)
# "A or B" is uncertain, but weaker than a negation ("no A or B" is negative).
_ALTERNATIVE = re.compile(r"\bor\b")
_POST_NEGATION = re.compile(
    r"^\W*(?:\w+\W+){0,3}?(?:(?:is|are|was|were|has|have)\s+(?:not|no longer|"
    r"resolved)|resolved|absent|not (?:seen|identified|present|appreciated|"
    r"visualized|evident))\b"
)
_POST_UNCERTAINTY = re.compile(
    r"^\W*(?:\w+\W+){0,4}?(?:cannot be|can not be|not be|is not|are not) "
    r"(?:excluded|ruled out)\b|^\W*(?:\w+\W+){0,3}?(?:may|could|might) "
    r"(?:be|represent)\b|^\W*(?:\w+\W+){0,3}?(?:is|are) (?:possible|likely|"
    r"suspected|questioned)\b"
)
_SCOPE_END = re.compile(
    r"\b(?:but|however|although|though|except|aside from|other than|apart from|"
    r"which|whereas|while|and (?:the|there|is|are|has|have))\b"
)
_SENTENCE = re.compile(r"(?<!\d)[.;!?](?!\d)|\n")
_WINDOW = 8


class CheXpertKeywordLabeler:
    """Labels reports for the 14 CheXpert observations with keyword rules.

    For each sentence and observation, a mention phrase is found, then:
    uncertainty cues before it (within its clause and the last ``8`` words)
    or after it make it uncertain; otherwise negation cues make it negative;
    otherwise an "or" before it ("atelectasis or pneumonia") makes it
    uncertain; otherwise it is positive. Mentions are aggregated per report as in
    CheXpert (positive over uncertain over negative), and "No Finding" is
    positive when no observation except Support Devices is positive or
    uncertain.

    Values follow CheXpert: 1 positive, 0 negative, -1 uncertain, NaN blank.

    Examples:
        >>> labeler = CheXpertKeywordLabeler()
        >>> labels = labeler(["No pneumothorax. Small left pleural effusion."])
        >>> col = CHEXPERT_LABELS.index
        >>> labels[0, col("Pleural Effusion")], labels[0, col("Pneumothorax")]
        (np.float64(1.0), np.float64(0.0))
    """

    def __init__(self) -> None:
        self._patterns = [
            (CHEXPERT_LABELS.index(label), re.compile("|".join(phrases)))
            for label, phrases in _PHRASES.items()
        ]

    def __call__(self, reports: Sequence[TextOrTokens]) -> np.ndarray:
        """Labels each report.

        Args:
            reports: Reports as strings or token lists.

        Returns:
            Array of shape ``(len(reports), 14)`` with values 1, 0, -1 or NaN.
        """
        labels = np.full((len(reports), len(CHEXPERT_LABELS)), np.nan)
        for row, report in enumerate(reports):
            text = report if isinstance(report, str) else " ".join(report)
            labels[row] = self._label_one(text.lower())
        return labels

    def _label_one(self, text: str) -> np.ndarray:
        mentions: dict[int, set[float]] = defaultdict(set)
        for sentence in _SENTENCE.split(text):
            sentence = _PSEUDO_NEGATION.sub(" ", sentence)
            for column, pattern in self._patterns:
                for match in pattern.finditer(sentence):
                    mentions[column].add(
                        self._classify(
                            sentence[: match.start()], sentence[match.end() :]
                        )
                    )
        row = np.full(len(CHEXPERT_LABELS), np.nan)
        for column, values in mentions.items():
            for value in (POSITIVE, UNCERTAIN, NEGATIVE):
                if value in values:
                    row[column] = value
                    break
        findings = [i for i in range(1, len(CHEXPERT_LABELS) - 1)]
        if not any(row[i] in (POSITIVE, UNCERTAIN) for i in findings):
            row[0] = POSITIVE
        return row

    @staticmethod
    def _classify(before: str, after: str) -> float:
        scopes = _SCOPE_END.split(before)
        window = " ".join(scopes[-1].split()[-_WINDOW:])
        after_scope = _SCOPE_END.split(after)[0]
        if _UNCERTAINTY.search(window) or _POST_UNCERTAINTY.search(after_scope):
            return UNCERTAIN
        if _NEGATION.search(window) or _POST_NEGATION.search(after_scope):
            return NEGATIVE
        if _ALTERNATIVE.search(window):
            return UNCERTAIN
        return POSITIVE


def binarize_labels(labels: np.ndarray, uncertain_positive: bool = False) -> np.ndarray:
    """Maps CheXpert values to 0/1: positive is 1, blank and negative are 0.

    Args:
        labels: Array of 1, 0, -1 and NaN values.
        uncertain_positive: Whether uncertain (-1) counts as positive.

    Returns:
        An integer array of the same shape.

    Examples:
        >>> binarize_labels(np.array([[1.0, 0.0, -1.0, np.nan]])).tolist()
        [[1, 0, 0, 0]]
    """
    positive = labels == POSITIVE
    if uncertain_positive:
        positive |= labels == UNCERTAIN
    return positive.astype(int)


def clinical_efficacy(
    reference_labels: np.ndarray,
    generated_labels: np.ndarray,
    uncertain_positive: bool = False,
) -> dict[str, float]:
    """Macro-averaged agreement of generated with reference labels.

    Each of the 14 observations is scored as a binary task (reference labels
    as truth), and accuracy, precision, recall and F1 are averaged over the
    observations, as in Boag et al. Per-observation F1 is also returned.

    Args:
        reference_labels: Labels of the reference reports, ``(n, 14)``.
        generated_labels: Labels of the generated reports, ``(n, 14)``.
        uncertain_positive: Whether uncertain labels count as positive.

    Returns:
        ``accuracy``, ``precision``, ``recall`` and ``f1`` (macro), plus
        ``f1/<observation>`` for each observation.

    Raises:
        ValueError: If the label arrays differ in shape.

    Examples:
        >>> labeler = CheXpertKeywordLabeler()
        >>> refs = labeler(["Small effusion.", "No effusion. Heart is enlarged."])
        >>> gens = labeler(["Small effusion.", "No effusion."])
        >>> round(clinical_efficacy(refs, gens)["accuracy"], 3)
        0.929
    """
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
    )

    if reference_labels.shape != generated_labels.shape:
        raise ValueError(
            f"label shapes differ: {reference_labels.shape} vs {generated_labels.shape}"
        )
    truth = binarize_labels(reference_labels, uncertain_positive)
    pred = binarize_labels(generated_labels, uncertain_positive)
    per_label: dict[str, list[float]] = defaultdict(list)
    result: dict[str, float] = {}
    for i, name in enumerate(CHEXPERT_LABELS):
        y_true, y_pred = truth[:, i], pred[:, i]
        per_label["accuracy"].append(accuracy_score(y_true, y_pred))
        per_label["precision"].append(precision_score(y_true, y_pred, zero_division=0))
        per_label["recall"].append(recall_score(y_true, y_pred, zero_division=0))
        f1 = f1_score(y_true, y_pred, zero_division=0)
        per_label["f1"].append(f1)
        result[f"f1/{name}"] = float(f1)
    for metric, values in per_label.items():
        result[metric] = float(np.mean(values))
    return result
