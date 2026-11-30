"""Turn one SleepQA row into a question, a passage, and an answer span."""

from typing import Any, ClassVar

from ..data import Patient
from .base_task import BaseTask


def answer_word_span(passage: str, answer: str) -> tuple[int, int] | None:
    """Word indexes of the answer inside the passage, or None if it is missing.

    >>> from pyhealth.tasks.sleepqa import answer_word_span
    >>> answer_word_span("warm milk helps sleep", "warm milk")
    (0, 1)
    """
    start_char = passage.find(answer)
    if start_char < 0:
        return None
    end_char = start_char + len(answer)
    pos = 0
    start_word = None
    end_word = None
    for index, word in enumerate(passage.split()):
        at = passage.find(word, pos)
        if at < 0:
            return None
        word_end = at + len(word)
        if start_word is None and word_end > start_char:
            start_word = index
        if at < end_char:
            end_word = index
        pos = word_end
    if start_word is None or end_word is None:
        return None
    return start_word, end_word


def _word_char_spans(passage: str) -> list[tuple[int, int]]:
    """Character start and end of each word."""
    spans = []
    pos = 0
    for word in passage.split():
        at = passage.find(word, pos)
        spans.append((at, at + len(word)))
        pos = at + len(word)
    return spans


def shorten_passage(
    passage: str, answer: str, max_words: int
) -> tuple[str | None, bool]:
    """Keep a window that still contains the answer.

    A plain prefix sometimes drops the answer, so the window slides to keep
    it. ``prefix_cut`` is True when that prefix would have left the answer out.
    The text is None when the answer itself is longer than ``max_words``.

    >>> from pyhealth.tasks.sleepqa import shorten_passage
    >>> shorten_passage("one two three four five", "four five", 2)
    ('four five', True)
    """
    if max_words < 1:
        raise ValueError("max_words must be at least 1")
    spans = _word_char_spans(passage)
    found = answer_word_span(passage, answer)
    if not spans or found is None:
        return None, True
    start_word, end_word = found
    prefix_cut = end_word >= max_words
    if end_word - start_word + 1 > max_words:
        return None, True
    if len(spans) <= max_words:
        return passage, False
    window_start = min(start_word, max(0, len(spans) - max_words))
    if window_start + max_words <= end_word:
        window_start = end_word - max_words + 1
    window_end = min(len(spans) - 1, window_start + max_words - 1)
    text = passage[spans[window_start][0] : spans[window_end][1]]
    if answer not in text:
        return None, True
    return text, prefix_cut


class SleepQAExtractiveQA(BaseTask):
    """Predict the answer words inside a sleep-health passage.

    Input is the question and the passage. The label is the answer text.
    ``start`` and ``end`` are word indexes of that answer.

    Examples:
        >>> from pyhealth.tasks import SleepQAExtractiveQA
        >>> SleepQAExtractiveQA().task_name
        'SleepQAExtractiveQA'
    """

    task_name: str = "SleepQAExtractiveQA"
    input_schema: ClassVar[dict[str, str]] = {
        "question": "text",
        "passage": "text",
    }
    output_schema: ClassVar[dict[str, str]] = {"answer": "text"}

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        """Read one SleepQA row. Return one sample, or nothing if unusable."""
        events = patient.get_events(event_type="sleepqa")
        if len(events) != 1:
            return []
        event = events[0]
        question = getattr(event, "question", None)
        passage = getattr(event, "passage", None)
        answer = getattr(event, "answer", None)
        split = getattr(event, "split", "")
        text_ok = all(
            isinstance(value, str) and value
            for value in (question, passage, answer)
        )
        if not text_ok:
            return []
        span = answer_word_span(passage, answer)
        if span is None:
            return []
        start, end = span
        return [
            {
                "patient_id": patient.patient_id,
                "question": question,
                "passage": passage,
                "answer": answer,
                "start": start,
                "end": end,
                "split": split,
            }
        ]
