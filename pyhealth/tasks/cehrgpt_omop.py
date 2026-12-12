"""CEHR-GPT patient timelines from OMOP CDM, and their decoding back to visits.

CEHR-GPT writes each patient as one token sequence: a demographic prompt, then
the visits in order, with artificial time tokens for the days between them.
:class:`CEHRGPTTimelineOMOP` builds that sequence for
:class:`~pyhealth.models.CEHRGPT`, and :func:`decode_cehrgpt_timeline` turns a
sequence, real or generated, back into dated visits.

A timeline looks like this::

    year:2017 age:52 8507 8527          demographic prompt
    [VS] 9202 320128 1112807 [VE]       an outpatient visit
    D45                                 45 days later
    [VS] 9201 4329847 i-D1 1310149      an inpatient visit, its second day
         i-D2 discharge:8536 [VE]       two days on, discharged home
    [END]

References:
    Pang C., Jiang X., Pavinkurve N. P., et al. CEHR-GPT: Generating
    Electronic Health Records with Chronological Patient Timelines.
    arXiv:2402.04400. https://arxiv.org/abs/2402.04400

    Source code: https://github.com/knatarajan-lab/cehrgpt
"""

from collections import defaultdict
from datetime import date, datetime, timedelta
from typing import Any, ClassVar

from .base_task import BaseTask

VISIT_START = "[VS]"
VISIT_END = "[VE]"
END_TOKEN = "[END]"
LONG_TERM_TOKEN = "LT"
INPATIENT_PREFIX = "i-"
DISCHARGE_PREFIX = "discharge:"
YEAR_PREFIX = "year:"
AGE_PREFIX = "age:"

#: Year, age, gender and race.
DEMOGRAPHIC_PROMPT_SIZE = 4
#: Gaps of up to this many days get their own token; longer ones become ``LT``.
MAX_DAY_TOKEN = 1080
#: Days that ``LT`` stands for when decoding, as in the CEHR-GPT converter.
LONG_TERM_DAYS = 3 * 365
#: Inpatient, ER and inpatient, inpatient psychiatric, inpatient rehab, as in
#: the CEHR-GPT converter.
INPATIENT_VISIT_CONCEPT_IDS = frozenset({9201, 262, 8971, 8920})
#: OMOP tables read for each visit, with the column holding the concept.
CLINICAL_TABLES = {
    "condition_occurrence": "condition_concept_id",
    "procedure_occurrence": "procedure_concept_id",
    "drug_exposure": "drug_concept_id",
}

_DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"
_DATE_FORMAT = "%Y-%m-%d"


def _concept_id(value: Any) -> int | None:
    """Reads an OMOP concept id, which the loader keeps as a string.

    Returns ``None`` for a missing, malformed or negative value.
    """
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not number.is_integer() or number < 0:
        return None
    return int(number)


def _parse_datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str):
        return None
    for fmt in (_DATETIME_FORMAT, _DATE_FORMAT):
        try:
            return datetime.strptime(value.strip(), fmt)
        except ValueError:
            continue
    return None


def _time_token(days: int, prefix: str = "") -> str:
    if days > MAX_DAY_TOKEN:
        return f"{prefix}{LONG_TERM_TOKEN}"
    return f"{prefix}D{days}"


def _token_days(token: str, prefix: str = "") -> int | None:
    """Days a time token stands for, or ``None`` if it is not one."""
    if not token.startswith(prefix):
        return None
    body = token[len(prefix) :]
    if body == LONG_TERM_TOKEN:
        return LONG_TERM_DAYS
    if body.startswith("D") and body[1:].isdecimal():
        days = int(body[1:])
        return days if days <= MAX_DAY_TOKEN else None
    return None


class CEHRGPTTimelineOMOP(BaseTask):
    """One CEHR-GPT timeline per patient, for training CEHR-GPT.

    Works with :class:`~pyhealth.datasets.OMOPDataset` loaded with
    ``condition_occurrence``, ``procedure_occurrence`` and ``drug_exposure``,
    the three domains of the paper. Tables that are not loaded are skipped.

    There is no label: :class:`~pyhealth.models.CEHRGPT` learns to predict the
    next token. Fit on the training patients only, with
    ``set_task(CEHRGPTTimelineOMOP(), split=PatientSplit(...))``.

    The timeline follows the paper (Section 3.1):

    * The prompt is ``year:<year>``, ``age:<age>``, the gender concept and the
      race concept, at the first visit. A missing concept is ``0``.
    * Visits are ``[VS]``, the visit concept, the visit's concepts, ``[VE]``.
      Records join a visit through ``visit_occurrence_id``; records with no
      visit, and concept ``0``, are dropped. Concepts are ordered by time, ties
      by concept id, and a concept repeated on the same day is kept once.
    * Between visits, ``D<n>`` gives the days from the end of one visit to the
      start of the next. ``LT`` stands for more than 1080 days and decodes
      as 1095, as in the paper's converter, so dates after it shift. Visits
      other than inpatient ones are taken as one day, as in the paper's
      decoder, so their records fall on the start date.
    * Inpatient visits mark their days: ``i-D<n>`` moves ``n`` days on, and
      the last one reaches the visit end. When the dataset's config loads
      ``discharge_to_concept_id`` (CDM 5.3) or ``discharged_to_concept_id``
      (CDM 5.4), ``discharge:<concept>`` comes before ``[VE]``.
    * ``[END]`` closes the timeline, so the model learns when to stop.

    A visit that starts before the previous one ends gets ``D0``: decoded, it
    starts where the previous one ended, and an inpatient stay keeps its end
    date. The visits after it keep their dates.

    Unlike the paper's code, the discharge token has a prefix, so a timeline
    decodes without the OMOP vocabulary. Deaths are left out, as in the paper,
    which names them as future work.

    Attributes:
        task_name (str): The name of the task.
        input_schema (dict[str, str]): ``concept_ids``, the timeline tokens,
            read by the ``cehr`` processor.
        output_schema (dict[str, str]): Empty.

    Examples:
        >>> from pyhealth.datasets import OMOPDataset, PatientSplit
        >>> from pyhealth.tasks import CEHRGPTTimelineOMOP
        >>> dataset = OMOPDataset(  # doctest: +SKIP
        ...     root="/path/to/omop",
        ...     tables=["condition_occurrence", "procedure_occurrence",
        ...             "drug_exposure"],
        ... )
        >>> train, test = dataset.set_task(  # doctest: +SKIP
        ...     CEHRGPTTimelineOMOP(), split=PatientSplit(ratios=(0.8, 0.2))
        ... )
    """

    task_name: str = "CEHRGPTTimelineOMOP"
    input_schema: ClassVar[dict[str, str]] = {"concept_ids": "cehr"}
    output_schema: ClassVar[dict[str, str]] = {}

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Builds the patient's timeline.

        Args:
            patient: A patient of an :class:`~pyhealth.datasets.OMOPDataset`.

        Returns:
            One sample with ``patient_id`` and ``concept_ids``, or none if the
            patient has no birth year (or year 0) or no visits. Repeated rows
            of one visit count once.
        """
        people = patient.get_events(event_type="person")
        if not people:
            return []
        person = people[0]
        birth_year = _concept_id(getattr(person, "year_of_birth", None))
        visits = {}
        for visit in patient.get_events(event_type="visit_occurrence"):
            visit_id = str(getattr(visit, "visit_occurrence_id", None))
            if visit.timestamp is not None and visit_id not in visits:
                visits[visit_id] = visit
        if not birth_year or not visits:
            return []
        visits = sorted(visits.values(), key=lambda visit: visit.timestamp)

        records = self._records_by_visit(patient)
        first_year = visits[0].timestamp.year
        tokens = [
            f"{YEAR_PREFIX}{first_year}",
            f"{AGE_PREFIX}{max(first_year - birth_year, 0)}",
            str(_concept_id(getattr(person, "gender_concept_id", None)) or 0),
            str(_concept_id(getattr(person, "race_concept_id", None)) or 0),
        ]
        # The date the decoder will have reached: the end of the last visit.
        cursor: date | None = None
        for visit in visits:
            start = visit.timestamp.date()
            if cursor is not None:
                tokens.append(_time_token(max((start - cursor).days, 0)))
                start = max(start, cursor)
            visit_tokens, cursor = self._visit_tokens(visit, start, records)
            tokens.extend(visit_tokens)
        tokens.append(END_TOKEN)
        return [{"patient_id": patient.patient_id, "concept_ids": tokens}]

    @staticmethod
    def _records_by_visit(
        patient: Any,
    ) -> dict[str, list[tuple[datetime, int]]]:
        """Collects ``(time, concept)`` of each visit's clinical records."""
        records: dict[str, list[tuple[datetime, int]]] = defaultdict(list)
        for table, column in CLINICAL_TABLES.items():
            for event in patient.get_events(event_type=table):
                visit_id = getattr(event, "visit_occurrence_id", None)
                concept = _concept_id(getattr(event, column, None))
                if visit_id is None or not concept or event.timestamp is None:
                    continue
                records[str(visit_id)].append((event.timestamp, concept))
        return records

    @staticmethod
    def _visit_tokens(
        visit: Any,
        start: date,
        records: dict[str, list[tuple[datetime, int]]],
    ) -> tuple[list[str], date]:
        """Writes one visit.

        Args:
            visit: A ``visit_occurrence`` event.
            start: The visit's start date.
            records: Clinical records by visit id.

        Returns:
            The visit's tokens and the date the next gap counts from.
        """
        visit_concept = _concept_id(getattr(visit, "visit_concept_id", None)) or 0
        visit_records = sorted(
            records.get(str(getattr(visit, "visit_occurrence_id", None)), [])
        )
        tokens = [VISIT_START, str(visit_concept)]

        if visit_concept not in INPATIENT_VISIT_CONCEPT_IDS:
            seen = set()
            for _, concept in visit_records:
                if concept not in seen:
                    seen.add(concept)
                    tokens.append(str(concept))
            tokens.append(VISIT_END)
            return tokens, start

        end = _parse_datetime(getattr(visit, "visit_end_datetime", None))
        if end is None:
            end = _parse_datetime(getattr(visit, "visit_end_date", None))
        last_day = max((end.date() - start).days, 0) if end else 0

        day = 0
        seen_on_day = set()
        for time, concept in visit_records:
            offset = min(max((time.date() - start).days, 0), last_day)
            if offset > day:
                tokens.append(_time_token(offset - day, INPATIENT_PREFIX))
                day, seen_on_day = offset, set()
            if concept not in seen_on_day:
                seen_on_day.add(concept)
                tokens.append(str(concept))
        if last_day > day:
            tokens.append(_time_token(last_day - day, INPATIENT_PREFIX))

        discharge = _concept_id(getattr(visit, "discharge_to_concept_id", None))
        if not discharge:
            discharge = _concept_id(getattr(visit, "discharged_to_concept_id", None))
        if discharge:
            tokens.append(f"{DISCHARGE_PREFIX}{discharge}")
        tokens.append(VISIT_END)
        return tokens, start + timedelta(days=last_day)


def _parse_prompt(tokens: list[str]) -> tuple[int, int, int, int] | None:
    """Reads the year, age, gender and race of a timeline's prompt."""
    if len(tokens) < DEMOGRAPHIC_PROMPT_SIZE:
        return None
    year_token, age_token, gender_token, race_token = tokens[:DEMOGRAPHIC_PROMPT_SIZE]
    if not (year_token.startswith(YEAR_PREFIX) and age_token.startswith(AGE_PREFIX)):
        return None
    year = year_token[len(YEAR_PREFIX) :]
    age = age_token[len(AGE_PREFIX) :]
    if not (year.isdecimal() and age.isdecimal()):
        return None
    if not (gender_token.isdecimal() and race_token.isdecimal()):
        return None
    year_number, age_number = int(year), int(age)
    if not date.min.year <= year_number - age_number <= year_number <= date.max.year:
        return None
    return year_number, age_number, int(gender_token), int(race_token)


def _read_visit(
    tokens: list[str], position: int, start: date
) -> tuple[dict[str, Any], int] | None:
    """Reads one visit, ``[VS] <visit concept> ... [VE]``, at ``position``.

    Args:
        tokens: The timeline after its prompt.
        position: Where the visit should start.
        start: The visit's start date.

    Returns:
        The visit and the position after it, or ``None`` if the tokens there
        are not a visit.

    Raises:
        OverflowError: If a date passes the last one ``datetime`` allows.
    """
    head = tokens[position : position + 2]
    if len(head) < 2 or head[0] != VISIT_START or not head[1].isdecimal():
        return None
    concept = int(head[1])
    inpatient = concept in INPATIENT_VISIT_CONCEPT_IDS
    cursor = start
    events: list[tuple[date, int]] = []
    discharge: int | None = None
    after_mark = False
    for index in range(position + 2, len(tokens)):
        token = tokens[index]
        if token == VISIT_END:
            visit = {
                "visit_concept_id": concept,
                "start_date": start,
                "end_date": cursor,
                "discharge_concept_id": discharge,
                "events": events,
            }
            return visit, index + 1
        if discharge is not None:
            return None
        days = _token_days(token, INPATIENT_PREFIX)
        if days is not None:
            if not inpatient or after_mark or days < 1:
                return None
            cursor += timedelta(days=days)
            after_mark = True
        elif token.startswith(DISCHARGE_PREFIX):
            value = token[len(DISCHARGE_PREFIX) :]
            if not (inpatient and value.isdecimal()):
                return None
            discharge = int(value)
        elif token.isdecimal() and int(token) > 0:
            events.append((cursor, int(token)))
            after_mark = False
        else:
            return None
    return None


def decode_cehrgpt_timeline(tokens: list[str]) -> dict[str, Any] | None:
    """Turns a CEHR-GPT timeline back into a person and dated visits.

    It follows the paper's decoder: the first visit falls on January 1 of the
    prompt's year, each gap token moves the date on, and an inpatient visit
    ends on the date its last ``i-D<n>`` reaches. Dates are exact relative to
    the first visit, except after ``LT`` or ``i-LT``, which stand for any span
    over 1080 days and decode as 1095.

    Only the timelines :class:`CEHRGPTTimelineOMOP` can write decode; anything
    else gives ``None``, which is how generated timelines are screened. That
    means one gap token between visits and none before the first, ``D<n>``
    and ``i-D<n>`` with ``n`` at most 1080, ``i-D<n>`` with ``n >= 1`` only
    inside inpatient visits and never twice in a row,
    the discharge token last in an inpatient visit, positive concept ids, no
    visit left open, and nothing after ``[END]``.

    The concepts keep no domain, since the timeline does not record it; look
    them up in the OMOP ``concept`` table to file them under conditions,
    procedures or drugs.

    Args:
        tokens: A timeline, with or without the closing ``[END]``.

    Returns:
        ``None``, or a dictionary with ``year_of_birth``,
        ``gender_concept_id``, ``race_concept_id`` and ``visits``. Each visit
        has ``visit_concept_id``, ``start_date``, ``end_date``,
        ``discharge_concept_id`` (or ``None``) and ``events``, a list of
        ``(date, concept_id)``.

    Examples:
        >>> from pyhealth.tasks.cehrgpt_omop import decode_cehrgpt_timeline
        >>> person = decode_cehrgpt_timeline(
        ...     ["year:2020", "age:40", "8507", "8527",
        ...      "[VS]", "9202", "320128", "[VE]", "D30",
        ...      "[VS]", "9201", "4329847", "i-D2", "[VE]", "[END]"]
        ... )
        >>> person["year_of_birth"]
        1980
        >>> [(v["start_date"].isoformat(), v["end_date"].isoformat())
        ...  for v in person["visits"]]
        [('2020-01-01', '2020-01-01'), ('2020-01-31', '2020-02-02')]
        >>> decode_cehrgpt_timeline(["year:2020", "age:40", "8507", "8527",
        ...                          "[VS]", "9202", "320128"]) is None
        True
    """
    prompt = _parse_prompt(tokens)
    if prompt is None:
        return None
    year, age, gender, race = prompt
    body = list(tokens[DEMOGRAPHIC_PROMPT_SIZE:])
    if body and body[-1] == END_TOKEN:
        body.pop()

    cursor = date(year, 1, 1)
    visits: list[dict[str, Any]] = []
    position = 0
    try:
        while position < len(body):
            if visits:
                days = _token_days(body[position])
                if days is None:
                    return None
                cursor += timedelta(days=days)
                position += 1
            read = _read_visit(body, position, cursor)
            if read is None:
                return None
            visit, position = read
            cursor = visit["end_date"]
            visits.append(visit)
    except OverflowError:
        return None
    if not visits:
        return None
    return {
        "year_of_birth": year - age,
        "gender_concept_id": gender,
        "race_concept_id": race,
        "visits": visits,
    }
