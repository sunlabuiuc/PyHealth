# Authors: Shahmeerdv
# Paper: BEHRT: Transformer for Electronic Health Records (Li et al., 2020)
# Paper link: https://www.nature.com/articles/s41598-020-62922-y
# Description: Next-visit diagnosis prediction on MIMIC-III and MIMIC-IV with
#   BEHRT's input: one token sequence per patient, with an age and a visit
#   segment for every token.

"""Next-visit diagnosis prediction with BEHRT's input format.

BEHRT (Li et al., Scientific Reports 2020) reads a patient's history as one
token sequence, ``[CLS] visit 1 [SEP] visit 2 [SEP] ...``, and adds to each
token's code embedding the patient's age at that visit and a visit segment
that alternates between 0 and 1. These tasks build that input from the same
admissions and ICD-9 diagnoses as
:class:`~pyhealth.tasks.NextVisitDiagnosisPredictionMIMIC3` and
:class:`~pyhealth.tasks.NextVisitDiagnosisPredictionMIMIC4`, so the two
families share cohorts and labels; they differ only in how the history is
laid out. Feed the ``age`` and ``segment`` features to
:class:`~pyhealth.models.BEHRT`.
"""

import math
from datetime import datetime
from typing import Any

from .next_visit_diagnosis_prediction import (
    CodeLevel,
    NextVisitDiagnosisPredictionMIMIC3,
    NextVisitDiagnosisPredictionMIMIC4,
    SampleMode,
    _NextVisitDiagnosisPrediction,
)

CLS_TOKEN = "[CLS]"
SEP_TOKEN = "[SEP]"

#: Ages are capped here. MIMIC shifts the dates of patients over 89 (MIMIC-III
#: moves the birth date by about three centuries, MIMIC-IV stores a capped
#: anchor age), so their ages are not real anyway. The cap is below the
#: default ``max_age`` of :class:`~pyhealth.models.BEHRT`.
MAX_AGE = 90


def _naive(time: Any) -> datetime | None:
    """Returns ``time`` as a timezone-free datetime, or None if it isn't one."""
    if isinstance(time, str):
        try:
            time = datetime.fromisoformat(time)
        except ValueError:
            return None
    if not isinstance(time, datetime):
        return None
    return time.replace(tzinfo=None)


def _to_float(value: Any) -> float | None:
    """Returns ``value`` as a float, or None if it is not a number."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def behrt_tokens(
    history: list[tuple[datetime, list[str], int]],
    max_tokens: int | None = 512,
) -> tuple[list[str], list[int], list[int]]:
    """Lays a history of visits out as BEHRT tokens, ages and segments.

    The sequence is ``[CLS]`` followed, for each visit, by its codes and a
    ``[SEP]``. Every token takes the age of its visit, and the segment
    alternates 0, 1, 0, ... from visit to visit (``[CLS]`` has segment 0).
    When the sequence is longer than ``max_tokens``, the oldest visits are
    dropped; if the most recent visit alone is still too long, only its last
    codes are kept.

    Args:
        history: ``(admission time, codes, age in years)`` per visit, oldest
            first.
        max_tokens: the longest sequence to return, ``[CLS]`` and ``[SEP]``
            included, or None for no limit.

    Returns:
        The tokens, ages and segments, all of the same length.

    Examples:
        >>> from datetime import datetime
        >>> t = datetime(2100, 1, 1)
        >>> tokens, ages, segments = behrt_tokens(
        ...     [(t, ["a", "b"], 50), (t, ["c"], 51)]
        ... )
        >>> tokens
        ['[CLS]', 'a', 'b', '[SEP]', 'c', '[SEP]']
        >>> ages
        [50, 50, 50, 50, 51, 51]
        >>> segments
        [0, 0, 0, 0, 1, 1]
    """
    if max_tokens is not None:
        if max_tokens < 3:
            raise ValueError("max_tokens must be at least 3")
        kept: list[tuple[datetime, list[str], int]] = []
        used = 1  # [CLS]
        for visit in reversed(history):
            size = len(visit[1]) + 1  # codes and [SEP]
            if used + size > max_tokens:
                if not kept:
                    room = max_tokens - used - 1
                    kept.append((visit[0], visit[1][len(visit[1]) - room :], visit[2]))
                break
            kept.append(visit)
            used += size
        history = kept[::-1]
    tokens, ages, segments = [CLS_TOKEN], [history[0][2]], [0]
    for index, (_, codes, age) in enumerate(history):
        tokens += codes + [SEP_TOKEN]
        ages += [age] * (len(codes) + 1)
        segments += [index % 2] * (len(codes) + 1)
    return tokens, ages, segments


class _BEHRTNextVisitMixin(_NextVisitDiagnosisPrediction):
    """Lays the next-visit diagnosis histories out as BEHRT tokens.

    Listed before a dataset's next-visit diagnosis task, which supplies the
    cohort, the codes and the label; the dataset's class supplies
    :meth:`_age_at`.
    """

    def __init__(
        self,
        min_visits: int = 2,
        max_visits: int | None = None,
        code_level: CodeLevel = "full",
        sample_mode: SampleMode = "last",
        max_tokens: int | None = 512,
    ) -> None:
        super().__init__(
            min_visits=min_visits,
            max_visits=max_visits,
            code_level=code_level,
            sample_mode=sample_mode,
        )
        if max_tokens is not None and max_tokens < 3:
            raise ValueError(f"max_tokens must be at least 3, got {max_tokens}.")
        self.max_tokens = max_tokens
        self.input_schema = {
            "conditions": "sequence",
            "age": "tensor",
            "segment": "tensor",
        }

    def _age_at(self, patient: Any, time: datetime) -> int | None:
        """Returns the patient's age in whole years at ``time``, or None."""
        raise NotImplementedError

    def _behrt_sample(
        self, patient: Any, history: list[tuple[datetime, list[str]]], target: list[str]
    ) -> dict[str, Any] | None:
        if self.max_visits is not None:
            history = history[-self.max_visits :]
        aged = []
        for time, codes in history:
            age = self._age_at(patient, time)
            if age is None:
                return None
            aged.append((time, codes, min(max(age, 0), MAX_AGE)))
        tokens, ages, segments = behrt_tokens(aged, self.max_tokens)
        return {
            "patient_id": patient.patient_id,
            "conditions": tokens,
            "age": ages,
            "segment": segments,
            "next_conditions": list(target),
        }

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Generates BEHRT next-visit diagnosis samples for one patient.

        Args:
            patient: A :class:`~pyhealth.data.Patient` with ``patients``,
                ``admissions`` and ``diagnoses_icd`` events.

        Returns:
            A list of samples, each with ``patient_id``, ``conditions`` (the
            tokens), ``age`` and ``segment`` (one integer per token) and
            ``next_conditions`` (the codes of the visit to predict). Empty if
            the patient has fewer than ``min_visits`` usable admissions or
            the age at an admission is unknown.
        """
        visits = self._visits(patient)
        if len(visits) < self.min_visits:
            return []
        if self.sample_mode == "last":
            pairs = [(visits[:-1], visits[-1][1])]
        else:
            pairs = [(visits[:t], visits[t][1]) for t in range(1, len(visits))]
        samples = [self._behrt_sample(patient, *pair) for pair in pairs]
        return [sample for sample in samples if sample is not None]


class BEHRTNextVisitDiagnosisMIMIC3(
    _BEHRTNextVisitMixin, NextVisitDiagnosisPredictionMIMIC3
):
    """Next-visit diagnosis prediction on MIMIC-III, in BEHRT's input format.

    Works with :class:`~pyhealth.datasets.MIMIC3Dataset` (load the
    ``patients``, ``admissions`` and ``diagnoses_icd`` tables). The cohort,
    the codes and the label ``next_conditions`` are those of
    :class:`~pyhealth.tasks.NextVisitDiagnosisPredictionMIMIC3`; the input is
    BEHRT's (Li et al., 2020): the tokens ``[CLS]``, the codes of the first
    visit, ``[SEP]``, the codes of the second visit, ``[SEP]`` and so on in
    ``conditions``, plus the patient's ``age`` in years at each token's visit
    and the visit ``segment`` (0, 1, 0, ...), which
    :class:`~pyhealth.models.BEHRT` adds to the code embeddings.

    What differs from the paper, which used UK primary-care records (CPRD)
    with ICD-10 codes grouped into Caliber disease codes:

    * The codes are MIMIC-III's ICD-9 diagnoses (``code_level="3digit"`` for
      categories).
    * The paper keeps patients with at least five visits and draws the
      predicted visit at random. The defaults here (``min_visits=2`` and
      ``sample_mode="last"``, one sample per patient, the last admission as
      the label) follow the other next-visit tasks; set ``min_visits=5`` for
      the paper's filter, or ``sample_mode="all_prefixes"`` for one sample
      per admission.
    * Ages are whole years at admission, capped at 90: MIMIC-III shifts the
      birth date of patients over 89 by about three centuries. A patient
      without a birth date has no samples.
    * Admissions in one visit are not split by time; a visit is a hospital
      admission.

    A history longer than ``max_tokens`` (the default is
    :class:`~pyhealth.models.BEHRT`'s ``max_seq_len``) loses its oldest visits.

    Args:
        min_visits: Minimum number of admissions with diagnoses. Default 2.
        max_visits: Keep only the most recent history visits. Default None.
        code_level: ``"full"`` (default) or ``"3digit"`` codes.
        sample_mode: ``"last"`` (default) or ``"all_prefixes"``.
        max_tokens: Longest token sequence, ``[CLS]`` and ``[SEP]`` included.
            Default 512; None for no limit.

    Examples:
        >>> from pyhealth.tasks import BEHRTNextVisitDiagnosisMIMIC3
        >>> task = BEHRTNextVisitDiagnosisMIMIC3()
        >>> task.input_schema
        {'conditions': 'sequence', 'age': 'tensor', 'segment': 'tensor'}
        >>> task.output_schema
        {'next_conditions': 'multilabel'}
    """

    task_name: str = "BEHRTNextVisitDiagnosisMIMIC3"

    def _age_at(self, patient: Any, time: datetime) -> int | None:
        now = _naive(time)
        if now is None:
            return None
        for event in patient.get_events(event_type="patients"):
            born = _naive(getattr(event, "dob", None))
            if born is not None:
                birthday_passed = (now.month, now.day) >= (born.month, born.day)
                return now.year - born.year - (not birthday_passed)
        return None


class BEHRTNextVisitDiagnosisMIMIC4(
    _BEHRTNextVisitMixin, NextVisitDiagnosisPredictionMIMIC4
):
    """Next-visit diagnosis prediction on MIMIC-IV, in BEHRT's input format.

    Works with :class:`~pyhealth.datasets.MIMIC4EHRDataset` (load the
    ``patients``, ``admissions`` and ``diagnoses_icd`` tables). Same as
    :class:`BEHRTNextVisitDiagnosisMIMIC3` (see there for the input and what
    differs from the paper), on MIMIC-IV's ICD-9 diagnoses, as in
    :class:`~pyhealth.tasks.NextVisitDiagnosisPredictionMIMIC4`.

    MIMIC-IV gives no birth date. The age at an admission is the patient's
    ``anchor_age`` plus the years from ``anchor_year`` to the admission year,
    capped at 90, which is exact to within a year.

    Args:
        min_visits: Minimum number of admissions with ICD-9 diagnoses.
            Default 2.
        max_visits: Keep only the most recent history visits. Default None.
        code_level: ``"full"`` (default) or ``"3digit"`` codes.
        sample_mode: ``"last"`` (default) or ``"all_prefixes"``.
        max_tokens: Longest token sequence, ``[CLS]`` and ``[SEP]`` included.
            Default 512; None for no limit.

    Examples:
        >>> from pyhealth.tasks import BEHRTNextVisitDiagnosisMIMIC4
        >>> BEHRTNextVisitDiagnosisMIMIC4(max_visits=10).task_name
        'BEHRTNextVisitDiagnosisMIMIC4'
    """

    task_name: str = "BEHRTNextVisitDiagnosisMIMIC4"

    def _age_at(self, patient: Any, time: datetime) -> int | None:
        now = _naive(time)
        if now is None:
            return None
        for event in patient.get_events(event_type="patients"):
            age = _to_float(getattr(event, "anchor_age", None))
            year = _to_float(getattr(event, "anchor_year", None))
            if age is not None and year is not None:
                return int(age + now.year - year)
        return None
