"""Copy patient record fields onto a task's samples, for subgroup analysis."""

import itertools
from collections.abc import Mapping

from pyhealth.tasks import BaseTask

# how values of MIMIC-IV's ``race`` and eICU's ``ethnicity`` begin
_RACE_ETHNICITY = (
    ("Hispanic", ("HISPANIC", "LATINO")),
    ("White", ("WHITE", "CAUCASIAN")),
    ("Black", ("BLACK", "AFRICAN AMERICAN")),
    ("Asian", ("ASIAN",)),
)
_OTHER = "Other or unknown"


def race_ethnicity(value) -> str:
    """Fold a recorded race or ethnicity into five groups.

    Examples:
        >>> race_ethnicity("HISPANIC/LATINO - CUBAN"), race_ethnicity("Caucasian")
        ('Hispanic', 'White')
        >>> race_ethnicity("PATIENT DECLINED TO ANSWER"), race_ethnicity(None)
        ('Other or unknown', 'Other or unknown')
    """
    text = "" if value is None else str(value).upper()
    for group, fragments in _RACE_ETHNICITY:
        if text.startswith(fragments):
            return group
    return _OTHER


def age_band(value, edges) -> str:
    """The band of an age, for edges such as ``[45, 65, 80]``.

    eICU records ages above 89 as ``"> 89"``, which counts as 90.

    Examples:
        >>> [age_band(a, [45, 65, 80]) for a in (30, 45, 79.5, "> 89", "")]
        ['<45', '45-64', '65-79', '80+', 'unknown']
    """
    text = "" if value is None else str(value).strip()
    if text.startswith(">"):
        text = str(float(text[1:]) + 1)
    try:
        age = float(text)
    except ValueError:
        return "unknown"
    if age != age:  # noqa: PLR0124 - true only for NaN, any type
        return "unknown"
    if age < edges[0]:
        return f"<{edges[0]}"
    for low, high in itertools.pairwise(edges):
        if age < high:
            return f"{low}-{high - 1}"
    return f"{edges[-1]}+"


_CATEGORIES = {"race_ethnicity": race_ethnicity}


def _parse(field, spec):
    """``(table, column, how)`` from ``"table.column"`` or a mapping."""
    how = None
    if isinstance(spec, Mapping):
        extra = set(spec) - {"from", "bins", "categories"}
        if extra or "from" not in spec or ("bins" in spec) == ("categories" in spec):
            raise ValueError(
                f"attribute {field!r} needs 'from' and one of 'bins' or 'categories', got {dict(spec)}"
            )
        if "bins" in spec:
            edges = list(spec["bins"])
            if not edges or edges != sorted(set(edges)) or not all(isinstance(e, int) for e in edges):
                raise ValueError(f"attribute {field!r}: bins must be increasing integers")
            how = ("bins", edges)
        else:
            if spec["categories"] not in _CATEGORIES:
                raise ValueError(
                    f"attribute {field!r}: categories must be one of {sorted(_CATEGORIES)}"
                )
            how = ("categories", spec["categories"])
        spec = spec["from"]
    if not isinstance(spec, str) or spec.count(".") != 1 or not all(spec.split(".")):
        raise ValueError(f"attribute {field!r} must be 'table.column', got {spec!r}")
    table, column = spec.split(".")
    return table, column, how


def _value(raw, how):
    if how is None:
        return "unknown" if raw is None or raw == "" else str(raw)
    kind, setting = how
    return age_band(raw, setting) if kind == "bins" else _CATEGORIES[setting](raw)


class WithSampleAttributes(BaseTask):
    """A task whose samples also carry fields read from each patient's record.

    ``attributes`` maps a new sample field to ``"table.column"``: the value of
    ``column`` in the patient's first ``table`` event, as text, or ``"unknown"`` when
    the patient has none. A mapping groups the value instead:
    ``{"from": "patients.anchor_age", "bins": [45, 65, 80]}`` gives age bands and
    ``{"from": "admissions.race", "categories": "race_ethnicity"}`` the five groups of
    :func:`race_ethnicity`. A source ``"sample.<field>"`` groups a field the task
    already puts on each sample. The fields are not model inputs; they serve as subgroups
    (a dataset entry's ``subgroups``, or ``group_key``). Everything else is the wrapped task.

    Examples:
        >>> from pyhealth.tasks import MortalityPredictionMIMIC4
        >>> task = WithSampleAttributes(MortalityPredictionMIMIC4(), {"subgroup": "patients.gender"})
        >>> task.task_name
        'MortalityPredictionMIMIC4'
    """

    # The wrapped task lives in a slot so that it stays out of ``vars(self)``, which
    # PyHealth hashes into the task cache name (an object there would change it on
    # every run). Its own attributes are listed instead.
    __slots__ = ("_task",)

    def __init__(self, task, attributes):
        if not attributes:
            raise ValueError("attributes must name at least one field")
        for field, source in attributes.items():
            _parse(field, source)
            if field == "patient_id" or field in task.input_schema or field in task.output_schema:
                raise ValueError(f"attribute field {field!r} is already used by the task")
        self._task = task
        self.task_name = task.task_name
        self.input_schema = task.input_schema
        self.output_schema = task.output_schema
        self.wrapped_task = f"{type(task).__module__}.{type(task).__qualname__}"
        self.wrapped_params = dict(vars(task))
        self.sample_attributes = dict(attributes)

    def pre_filter(self, df):
        """The wrapped task's filter."""
        return self._task.pre_filter(df)

    def __call__(self, patient):
        """The wrapped task's samples with the attribute fields added."""
        samples = self._task(patient)
        if not samples:
            return samples
        values = {}
        own = {}  # fields grouped from the sample itself
        for field, source in self.sample_attributes.items():
            table, column, how = _parse(field, source)
            if table == "sample":
                own[field] = (column, how)
                continue
            events = patient.get_events(event_type=table)
            raw = events[0].attr_dict.get(column) if events else None
            values[field] = _value(raw, how)
        for sample in samples:
            clash = (values.keys() | own.keys()) & sample.keys()
            if clash:
                raise ValueError(f"the task's samples already have {sorted(clash)}")
        return [
            {
                **sample,
                **values,
                **{field: _value(sample[column], how) for field, (column, how) in own.items()},
            }
            for sample in samples
        ]
