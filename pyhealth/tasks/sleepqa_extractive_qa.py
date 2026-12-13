"""Extractive question answering task (and metrics) for SleepQA.

Contributors: Julio Reyes, Vikas Sharma (Georgia Tech, CSE6250 project)

Paper: Bojic et al., "SleepQA: A Health Coaching Dataset on Sleep for
Extractive Question Answering", ML4H 2022 Workshop.
Source: https://github.com/IvaBojic/SleepQA

The task turns every labeled SleepQA passage into one sample with a question,
the passage (optionally shortened to a context window), the reference answers
and the character offset of the answer span. Two metric protocols are provided:
standard SQuAD-style EM/F1 and the bag-of-words macro-F1 used by the original
authors, so reproduced numbers can be compared with the paper's tables.
"""

import json
import re
import string
import warnings
from collections import Counter
from collections.abc import Sequence
from typing import Any, ClassVar

from ..data import Patient
from .base_task import BaseTask

SLEEPQA_SPLITS: tuple[str, ...] = ("train", "dev", "test")
WINDOW_MODES: tuple[str, ...] = ("head", "answer")
_WORD_RE = re.compile(r"\S+")
_PUNCTUATION = frozenset(string.punctuation)


def apply_context_window(
    passage: str,
    answer_start: int,
    answer_end: int,
    window: int | None,
    mode: str = "head",
) -> tuple[str, int, bool]:
    """Shortens a passage to at most ``window`` whitespace-separated words.

    Two modes are supported:

    * ``"head"``: keep the first ``window`` words. The answer can be cut off;
      then ``answer_in_context`` is False and the returned start is ``-1``.
    * ``"answer"``: keep a window of ``window`` words that contains the whole
      answer, centred on it where the passage boundaries allow. If the answer
      itself is longer than ``window`` words the window grows to fit it.

    Args:
        passage: Full passage text.
        answer_start: Character offset where the answer starts.
        answer_end: Character offset just after the answer.
        window: Maximum number of words to keep; None keeps everything.
        mode: ``"head"`` or ``"answer"``.

    Returns:
        ``(context, new_answer_start, answer_in_context)``, with offsets
        relative to the returned context.

    Raises:
        ValueError: If ``mode`` is unknown or ``window`` is not positive.

    Examples:
        >>> apply_context_window("a b c d e f", 6, 7, 3, mode="head")
        ('a b c', -1, False)
        >>> apply_context_window("a b c d e f", 6, 7, 3, mode="answer")
        ('c d e', 2, True)
    """
    if mode not in WINDOW_MODES:
        raise ValueError(f"window mode must be one of {WINDOW_MODES}, got {mode!r}")
    if window is not None and window < 1:
        raise ValueError(f"context window must be positive, got {window}")
    words = list(_WORD_RE.finditer(passage))
    if window is None or len(words) <= window:
        return passage, answer_start, True

    if mode == "head":
        cut = words[window - 1].end()
        if answer_end <= cut:
            return passage[:cut], answer_start, True
        return passage[:cut], -1, False

    first_hit = next(i for i, w in enumerate(words) if w.end() > answer_start)
    last_hit = max(i for i, w in enumerate(words) if w.start() < answer_end)
    last_hit = max(last_hit, first_hit)
    span = last_hit - first_hit + 1
    size = max(window, span)
    first = first_hit - (size - span) // 2
    last = first + size - 1
    if first < 0:
        last -= first
        first = 0
    if last > len(words) - 1:
        first = max(0, first - (last - (len(words) - 1)))
        last = len(words) - 1
    offset = words[first].start()
    return passage[offset : words[last].end()], answer_start - offset, True


class SleepQAExtractiveQA(BaseTask):
    """Extractive QA on SleepQA: find the answer span of a question in a passage.

    Works with :class:`~pyhealth.datasets.SleepQADataset`. Each sample holds the
    question, the passage and the reference answers; the answer span is given as
    a character offset into the (possibly shortened) passage. Reference: Bojic
    et al., "SleepQA: A Health Coaching Dataset on Sleep for Extractive Question
    Answering", ML4H 2022 Workshop (https://github.com/IvaBojic/SleepQA).

    Args:
        splits: Original SleepQA splits to keep (``"train"``, ``"dev"``,
            ``"test"``). None keeps all 5,000 labeled passages.
        context_window: If set, shorten each passage to this many
            whitespace-separated words (see :func:`apply_context_window`).
        window_mode: ``"head"`` (keep the first words; the answer may be cut
            off) or ``"answer"`` (keep a window that always contains the
            answer).
        use_all_references: If True, use the 5-way annotations as extra
            reference answers where they exist (748 passages in train/dev).
            If False, only the original annotator's answer is used, as in the
            paper's evaluation.

    Attributes:
        task_name (str): Name of the task.
        input_schema (Dict[str, str]): ``question`` and ``passage`` as text.
        output_schema (Dict[str, str]): ``answers`` (list of reference
            strings) and ``answer_start`` (character offset, ``-1`` if the
            answer was cut from the context), both stored as raw values.

    Raises:
        ValueError: If a split name, the window size or the mode is invalid.

    Examples:
        >>> from pyhealth.tasks import SleepQAExtractiveQA
        >>> task = SleepQAExtractiveQA(splits=("test",), context_window=64)
        >>> task.task_name
        'SleepQAExtractiveQA'
        >>> task.context_window
        64
    """

    task_name: str = "SleepQAExtractiveQA"
    input_schema: ClassVar[dict[str, str]] = {"question": "text", "passage": "text"}
    output_schema: ClassVar[dict[str, str]] = {
        "answers": "raw",
        "answer_start": "raw",
    }

    def __init__(
        self,
        splits: Sequence[str] | None = None,
        context_window: int | None = None,
        window_mode: str = "head",
        use_all_references: bool = False,
    ) -> None:
        super().__init__()
        if splits is not None:
            bad = [s for s in splits if s not in SLEEPQA_SPLITS]
            if bad:
                raise ValueError(f"Unknown split(s) {bad}; use {SLEEPQA_SPLITS}")
        if window_mode not in WINDOW_MODES:
            raise ValueError(f"window_mode must be one of {WINDOW_MODES}")
        if context_window is not None and context_window < 1:
            raise ValueError("context_window must be a positive number of words")
        self.splits = tuple(splits) if splits is not None else None
        self.context_window = context_window
        self.window_mode = window_mode
        self.use_all_references = use_all_references

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        """Builds the QA sample of one labeled passage.

        Args:
            patient: A passage record holding one ``sleepqa`` event.

        Returns:
            A list with one sample dict (``patient_id``, ``question``,
            ``passage``, ``answers``, ``answer_start``, ``split``,
            ``answer_in_context``), or an empty list if the split is filtered
            out or the record is incomplete.

        Examples:
            >>> task = SleepQAExtractiveQA()
            >>> task.window_mode
            'head'
        """
        samples: list[dict[str, Any]] = []
        for event in patient.get_events(event_type="sleepqa"):
            split = event.split
            question, passage, answer = event.question, event.passage, event.answer
            if not all(isinstance(x, str) for x in (split, question, passage, answer)):
                continue
            if self.splits is not None and split not in self.splits:
                continue
            try:
                start = int(event.answer_start)
            except (TypeError, ValueError):
                continue
            if start < 0:
                continue

            references = [answer]
            if self.use_all_references and isinstance(event.reference_answers, str):
                references = json.loads(event.reference_answers) or [answer]

            context, new_start, in_context = apply_context_window(
                passage,
                start,
                start + len(answer),
                self.context_window,
                self.window_mode,
            )
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "question": question,
                    "passage": context,
                    "answers": references,
                    "answer_start": new_start,
                    "split": split,
                    "answer_in_context": in_context,
                }
            )
        return samples


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


def normalize_answer(text: str) -> str:
    """SQuAD-style normalization: lowercase, no punctuation or articles.

    Typographic quotes are mapped to ASCII first so ``don\u2019t`` and
    ``don't`` compare equal.

    Args:
        text: Raw answer string.

    Returns:
        The normalized string.

    Examples:
        >>> normalize_answer("The  Deep-Sleep stage!")
        'deepsleep stage'
    """
    text = text.replace("\u2019", "'").replace("\u2018", "'").lower()
    text = "".join(ch for ch in text if ch not in _PUNCTUATION)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction: str, references: Sequence[str]) -> float:
    """SQuAD-style exact match against the best reference.

    Args:
        prediction: Predicted answer text.
        references: One or more reference answers.

    Returns:
        1.0 if the normalized prediction equals any normalized reference.

    Examples:
        >>> exact_match("The 7 hours", ["7 hours"])
        1.0
    """
    pred = normalize_answer(prediction)
    return float(any(pred == normalize_answer(ref) for ref in references))


def token_f1(prediction: str, references: Sequence[str]) -> float:
    """SQuAD-style token-overlap F1, maximised over the references.

    Args:
        prediction: Predicted answer text.
        references: One or more reference answers.

    Returns:
        The best F1 in ``[0, 1]``.

    Examples:
        >>> round(token_f1("about 7 hours", ["7 hours"]), 2)
        0.8
    """
    pred_tokens = normalize_answer(prediction).split()
    best = 0.0
    for ref in references:
        ref_tokens = normalize_answer(ref).split()
        if not pred_tokens or not ref_tokens:
            best = max(best, float(pred_tokens == ref_tokens))
            continue
        common = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
        if common == 0:
            continue
        precision = common / len(pred_tokens)
        recall = common / len(ref_tokens)
        best = max(best, 2 * precision * recall / (precision + recall))
    return best


def _paper_bag_f1(gold: str, predicted: str) -> float:
    """The original authors' bag-of-words macro-F1 for one answer pair.

    Mirrors ``utils/f1_score.py`` of the SleepQA repository: both answers are
    split into ``\\w`` words, turned into count vectors over the joint
    vocabulary, and scored with scikit-learn's macro-averaged F1 (the count
    vectors act as label vectors). No lowercasing or stop-word removal.

    Args:
        gold: Reference answer.
        predicted: Predicted answer.

    Returns:
        The macro-F1 value in ``[0, 1]``.

    Examples:
        >>> _paper_bag_f1("a b", "a b")
        1.0
    """
    from sklearn.metrics import f1_score

    gold_words = re.sub(r"[^\w]", " ", gold).split()
    pred_words = re.sub(r"[^\w]", " ", predicted).split()
    vocab = sorted(set(gold_words) | set(pred_words))
    if not vocab:
        return 1.0
    gold_counts, pred_counts = Counter(gold_words), Counter(pred_words)
    true_vec = [gold_counts[w] for w in vocab]
    pred_vec = [pred_counts[w] for w in vocab]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(f1_score(true_vec, pred_vec, average="macro"))


def paper_f1(prediction: str, references: Sequence[str]) -> float:
    """Original-paper F1 (bag-of-words macro-F1), maximised over references.

    Args:
        prediction: Predicted answer text.
        references: One or more reference answers.

    Returns:
        The best macro-F1 in ``[0, 1]``.

    Examples:
        >>> paper_f1("a b", ["a b"])
        1.0
    """
    return max(_paper_bag_f1(ref, prediction) for ref in references)


def evaluate_extractive_qa(
    predictions: Sequence[str], references: Sequence[Sequence[str]]
) -> dict[str, float]:
    """Scores predicted answer spans with both metric protocols.

    ``squad_em`` / ``squad_f1`` use SQuAD normalization. ``paper_em`` /
    ``paper_f1`` follow the original SleepQA evaluation code, where a prediction
    counts as an exact match when its bag-of-words macro-F1 equals 1.

    Args:
        predictions: One predicted answer string per question.
        references: For each question, the list of reference answers.

    Returns:
        A dict with ``squad_em``, ``squad_f1``, ``paper_em``, ``paper_f1`` (means
        over questions) and ``n`` (number of questions).

    Raises:
        ValueError: If the inputs differ in length or are empty.

    Examples:
        >>> evaluate_extractive_qa(["7 hours"], [["7 hours"]])["squad_em"]
        1.0
    """
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have the same length")
    if not predictions:
        raise ValueError("Cannot evaluate an empty set of predictions")
    n = len(predictions)
    paper_scores = [paper_f1(p, r) for p, r in zip(predictions, references)]
    return {
        "squad_em": sum(exact_match(p, r) for p, r in zip(predictions, references)) / n,
        "squad_f1": sum(token_f1(p, r) for p, r in zip(predictions, references)) / n,
        "paper_em": sum(float(s == 1.0) for s in paper_scores) / n,
        "paper_f1": sum(paper_scores) / n,
        "n": n,
    }
