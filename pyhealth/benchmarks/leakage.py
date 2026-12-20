"""Leakage checks for benchmark tasks.

Contributor: Paul Greenwood (https://github.com/poglesbyg)
Bounty: BTY-101, for "RQ4: Can we trust benchmark rankings?"

Three ways a benchmark score can be inflated, and one check for each:

- :func:`check_future_inputs`: a model input uses information recorded at or
  after the prediction time.
- :func:`check_patient_overlap`: a patient is in more than one split part.
- :func:`check_processor_fit`: a processor learned from samples outside the
  training part.

The checks run the real code on altered inputs instead of reading it. The
future check hides everything after the prediction time, runs the task again
and compares the inputs; the processor check refits the processors on the
training part and compares what they produce. So they need no list of known
mistakes, but they only see leaks that the checked patients exercise.

:func:`check_task` runs all three on one task, the way
:class:`~pyhealth.benchmarks.ModelBenchmark` prepares it. Reports hold field
names and counts only, never patient IDs or values, so they can be published.
"""

import pickle
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from itertools import batched, combinations, islice
from pathlib import Path
from typing import Any, Literal, NamedTuple

import numpy as np
import polars as pl
import torch

from ..data import Patient

CheckName = Literal["future_inputs", "patient_overlap", "processor_fit"]

# Relative changes made to future values. Two directions, because raising a
# value need not move a median or a minimum that lowering it would. They are
# small so that most perturbed values stay within plausibility bounds.
_PERTURBATIONS = (1.07, 0.93)


class Prediction(NamedTuple):
    """One prediction of a sample: when it is made and what the model reads.

    Attributes:
        key: Identifies the prediction across runs of the task on altered
            records, e.g. ``(stay_id, hour)``. Unique within a patient.
        time: The prediction time. Events at or after it are the future.
        inputs: Input name to value. Only the part the model can see at
            ``time``, so a per-hour task gives the steps up to that hour.
            Labels do not belong here: they may use the future.

    Examples:
        >>> from datetime import datetime
        >>> p = Prediction(("stay1", 24), datetime(2020, 1, 2), {"hr": [80, 82]})
        >>> sorted(p.inputs)
        ['hr']
    """

    key: Any
    time: datetime
    inputs: Mapping[str, Any]


Predictions = Callable[[Patient, Mapping[str, Any]], Iterable[Prediction]]


@dataclass(frozen=True)
class LeakageFinding:
    """What one check concluded about one field.

    Attributes:
        check: The check.
        field: The input, processor field or pair of split parts checked, or
            ``"*"`` for all inputs if the future check had none to compare.
        n_checked: Comparisons made (predictions, patients or samples).
        n_leaking: How many of them leak.

    Examples:
        >>> LeakageFinding("future_inputs", "static/weight", 40, 3).status
        'leak'
        >>> LeakageFinding("future_inputs", "static/weight", 0, 0).status
        'not_checked'
    """

    check: CheckName
    field: str
    n_checked: int
    n_leaking: int

    @property
    def status(self) -> Literal["pass", "leak", "not_checked"]:
        """``"not_checked"`` when nothing could be compared, which is no pass."""
        if self.n_leaking:
            return "leak"
        return "pass" if self.n_checked else "not_checked"


@dataclass(frozen=True)
class LeakageReport:
    """The findings of one or more checks.

    Attributes:
        findings: One finding per check and field.
        notes: What limits the result, e.g. predictions that could not be
            rebuilt without the future.

    Examples:
        >>> report = LeakageReport([
        ...     LeakageFinding("future_inputs", "dynamic/hr", 40, 0),
        ...     LeakageFinding("future_inputs", "static/weight", 40, 3),
        ... ])
        >>> report.passed
        False
        >>> [f.field for f in report.leaks]
        ['static/weight']
    """

    findings: Sequence[LeakageFinding]
    notes: Sequence[str] = field(default_factory=tuple)

    @property
    def leaks(self) -> list[LeakageFinding]:
        """The findings that leak."""
        return [f for f in self.findings if f.status == "leak"]

    @property
    def passed(self) -> bool:
        """True only if something was checked and every field passed."""
        return bool(self.findings) and all(f.status == "pass" for f in self.findings)

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible summary, without patient data."""
        return {
            "passed": self.passed,
            "findings": [
                {
                    "check": f.check,
                    "field": f.field,
                    "status": f.status,
                    "n_checked": f.n_checked,
                    "n_leaking": f.n_leaking,
                }
                for f in self.findings
            ],
            "notes": list(self.notes),
        }


def _same(a: Any, b: Any) -> bool:
    """Equality of nested values, with a float tolerance and NaN equal to NaN.

    Missingness counts: a value that becomes NaN without the future differs.
    """
    if isinstance(a, torch.Tensor):
        a = a.detach().cpu().numpy()
    if isinstance(b, torch.Tensor):
        b = b.detach().cpu().numpy()
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape:
            return False
        if a.dtype.kind in "fc" or b.dtype.kind in "fc":
            return bool(np.allclose(a, b, rtol=1e-6, atol=1e-9, equal_nan=True))
        return bool((a == b).all())
    if isinstance(a, float) or isinstance(b, float):
        try:
            return bool(np.isclose(a, b, rtol=1e-6, atol=1e-9, equal_nan=True))
        except TypeError:  # e.g. a float and None
            return False
    return bool(a == b)


def _without_future(patient: Patient, time: datetime) -> Patient:
    """The record with every event at or after ``time`` removed.

    Events without a timestamp, such as demographics, stay.
    """
    events = patient.data_source
    ts = pl.col("timestamp")
    return Patient(patient.patient_id, events.filter(ts.is_null() | (ts < time)))


def _perturbed_future(
    patient: Patient,
    time: datetime,
    factor: float,
    value_columns: Mapping[str, Sequence[str]],
) -> Patient | None:
    """The record with the values of events at or after ``time`` scaled.

    Values that are not numbers stay. Returns None if nothing changed.
    """
    events = patient.data_source
    updates = []
    for event_type, names in value_columns.items():
        for column in (f"{event_type}/{name}" for name in names):
            if column not in events.columns:
                continue
            value = pl.col(column).cast(pl.Float64, strict=False)
            future = (
                (pl.col("event_type") == event_type)
                & (pl.col("timestamp") >= time)
                & value.is_not_null()
            )
            updates.append(
                pl.when(future)
                .then((value * factor).cast(events.schema[column]))
                .otherwise(pl.col(column))
                .alias(column)
            )
    altered = events.with_columns(updates)
    return None if altered.equals(events) else Patient(patient.patient_id, altered)


def check_future_inputs(
    task: Callable[[Patient], list[dict[str, Any]]],
    patients: Iterable[Patient],
    predictions: Predictions,
    value_columns: Mapping[str, Sequence[str]] | None = None,
) -> LeakageReport:
    """Checks that no model input uses events at or after the prediction time.

    For every prediction, the task runs again on records that differ only in
    the future, and the inputs must not change. The future is altered in two
    ways, because each misses leaks that the other sees:

    - *Removed*: finds features that count or look up later events. But a task
      whose cohort needs the future (e.g. a minimum length of stay) then
      returns no sample, and nothing can be compared.
    - *Perturbed* (with ``value_columns``): later values are scaled up, then
      down, and the events stay, so such cohorts usually survive.

    A prediction counts as checked once any altered record reproduced it. A
    task that fails on an altered record is noted, not raised.

    Limits: an attribute that is known later than its event's timestamp (such
    as ``deathtime``, stored on the admission) is not altered, so a leak
    through it is not seen. Neither is a leak that no checked patient shows.

    Args:
        task: The task, or any function from a patient to samples.
        patients: The patients to check.
        predictions: Maps a patient and one of its samples to the predictions
            made from it; see :class:`Prediction`.
        value_columns: Event type to the attributes that hold measured
            values, e.g. ``{"labevents": ["valuenum"]}``. Leave out
            identifiers and codes. Default: only remove the future.

    Returns:
        A report with one ``"future_inputs"`` finding per input name.

    Examples:
        >>> from datetime import datetime
        >>> import polars as pl
        >>> from pyhealth.data import Patient
        >>> events = pl.DataFrame({
        ...     "event_type": ["labs"] * 2,
        ...     "timestamp": [datetime(2020, 1, 1), datetime(2020, 1, 3)],
        ...     "labs/value": ["1.0", "9.0"],
        ... })
        >>> def task(patient):  # the mean includes the later lab
        ...     labs = [float(e.value) for e in patient.get_events("labs")]
        ...     return [{"mean": sum(labs) / len(labs), "first": labs[0]}]
        >>> def predictions(patient, sample):
        ...     yield Prediction("p1", datetime(2020, 1, 2), sample)
        >>> report = check_future_inputs(task, [Patient("p1", events)], predictions)
        >>> {f.field: f.status for f in report.findings}
        {'first': 'pass', 'mean': 'leak'}
    """
    checked: dict[str, int] = {}
    leaking: dict[str, int] = {}
    n_predictions = n_unchecked = 0
    errors: dict[str, int] = {}

    def run(patient: Patient) -> dict[Any, Prediction]:
        found: dict[Any, Prediction] = {}
        for sample in task(patient):
            for prediction in predictions(patient, sample):
                if prediction.key in found:
                    raise ValueError(
                        "predictions() gave two predictions of a patient the same key."
                    )
                found[prediction.key] = prediction
        return found

    def rerun(patient: Patient) -> dict[Any, Prediction]:
        try:
            return run(patient)
        except Exception as exc:  # noqa: BLE001, any failure means not checked
            errors[type(exc).__name__] = errors.get(type(exc).__name__, 0) + 1
            return {}

    for patient in patients:
        baseline = run(patient)
        n_predictions += len(baseline)
        for time in sorted({p.time for p in baseline.values()}):
            variants = [_without_future(patient, time)]
            variants += [
                altered
                for factor in _PERTURBATIONS
                if (
                    altered := _perturbed_future(
                        patient, time, factor, value_columns or {}
                    )
                )
            ]
            reruns = [rerun(variant) for variant in variants]
            for key, before in baseline.items():
                if before.time != time:
                    continue
                afters = [r[key] for r in reruns if key in r and r[key].time == time]
                n_unchecked += not afters
                for name, value in before.inputs.items():
                    checked.setdefault(name, 0)
                    leaking.setdefault(name, 0)
                    if afters:
                        checked[name] += 1
                        leaking[name] += any(
                            name not in after.inputs
                            or not _same(value, after.inputs[name])
                            for after in afters
                        )

    notes = []
    if n_unchecked:
        notes.append(
            f"future_inputs: {n_unchecked} of {n_predictions} predictions were not "
            "reproduced without the future, so they were not checked; the task's "
            "cohort may depend on later events"
        )
    # Types only: an error message may contain patient data.
    notes += [
        f"future_inputs: the task raised {name} on {count} altered records"
        for name, count in sorted(errors.items())
    ]
    return LeakageReport(
        [
            LeakageFinding("future_inputs", n, checked[n], leaking[n])
            for n in sorted(checked)
        ],
        notes,
    )


def check_patient_overlap(parts: Mapping[str, Iterable[Any]]) -> LeakageReport:
    """Checks that no patient is in more than one split part.

    Args:
        parts: Part name to its patient IDs, e.g.
            ``{"train": train.patient_to_index, "test": test.patient_to_index}``.
            IDs are compared as strings.

    Returns:
        A report with one ``"patient_overlap"`` finding per pair of parts;
        ``n_checked`` is the size of the smaller part.

    Examples:
        >>> report = check_patient_overlap({"train": ["p1", "p2"], "test": ["p2"]})
        >>> report.findings[0].field, report.findings[0].n_leaking
        ('train/test', 1)
    """
    ids = {name: {str(i) for i in patients} for name, patients in parts.items()}
    return LeakageReport(
        [
            LeakageFinding(
                "patient_overlap",
                f"{a}/{b}",
                min(len(ids[a]), len(ids[b])),
                len(ids[a] & ids[b]),
            )
            for a, b in combinations(ids, 2)
        ]
    )


class _FixedSplit:
    """Duck-typed :class:`~pyhealth.datasets.Split` with known training indices."""

    def __init__(self, train_indices: Sequence[int]) -> None:
        self.parts = [np.asarray(sorted(train_indices), dtype=np.int64)]

    def split_indices(
        self, patient_to_index: Mapping[str, Sequence[int]]
    ) -> list[np.ndarray]:
        return self.parts


def check_processor_fit(
    samples: Iterable[dict[str, Any]],
    train_indices: Sequence[int],
    builder: Any,
    n_samples: int | None = None,
) -> LeakageReport:
    """Checks that the fitted processors learned from the training part only.

    Processors are fitted again on the training samples, and both versions
    process the same samples. Any difference means that other samples shaped
    the fitted version. As in ``set_task(task, split=...)``, label
    vocabularies may cover every part
    (:meth:`~pyhealth.processors.LabelProcessor.fit_test`), so that alone is
    not a leak.

    Pre-fitted processors whose settings are not in the schema are compared
    with a processor built from the schema, so they can be flagged without a
    leak.

    Args:
        samples: The task's raw samples, before processing. Iterated several
            times.
        train_indices: Indices of the training samples.
        builder: The fitted :class:`~pyhealth.datasets.sample_dataset.SampleBuilder`.
        n_samples: Compare on the first ``n_samples`` samples only. The refit
            always uses every training sample. Default: all.

    Returns:
        A report with one ``"processor_fit"`` finding per schema field;
        ``n_leaking`` is the number of samples that come out differently.

    Examples:
        >>> from pyhealth.datasets.sample_dataset import SampleBuilder
        >>> samples = [
        ...     {"patient_id": "p1", "codes": ["b"], "label": 0},
        ...     {"patient_id": "p2", "codes": ["b"], "label": 1},
        ...     {"patient_id": "p3", "codes": ["a"], "label": 1},
        ... ]
        >>> builder = SampleBuilder({"codes": "sequence"}, {"label": "binary"})
        >>> builder.fit(samples)  # every sample, not only the first two
        >>> report = check_processor_fit(samples, [0, 1], builder)
        >>> {f.field: f.status for f in report.findings}
        {'codes': 'leak', 'label': 'pass'}
    """
    from ..datasets.sample_dataset import SampleBuilder

    clean = SampleBuilder(builder.input_schema, builder.output_schema)
    clean.fit(samples, split=_FixedSplit(train_indices))
    fitted = {**builder.input_processors, **builder.output_processors}
    refitted = {**clean.input_processors, **clean.output_processors}

    n_checked = 0
    changed = dict.fromkeys(fitted, 0)
    for sample in islice(samples, n_samples):
        n_checked += 1
        for name, processor in fitted.items():
            before = processor.process(sample[name])
            changed[name] += not _same(before, refitted[name].process(sample[name]))
    return LeakageReport(
        [
            LeakageFinding("processor_fit", name, n_checked, changed[name])
            for name in fitted
        ]
    )


def _load_patients(
    events: pl.LazyFrame, patient_ids: Sequence[str]
) -> Iterable[Patient]:
    """Yields the patients, scanning the event table once per 128 of them."""
    for batch in batched(patient_ids, 128):
        rows = events.filter(pl.col("patient_id").is_in(batch)).collect(
            engine="streaming"
        )
        for (patient_id,), record in rows.partition_by(
            "patient_id", as_dict=True
        ).items():
            yield Patient(patient_id, record)


YAIB_VALUE_COLUMNS: Mapping[str, Sequence[str]] = {
    "labevents": ("valuenum",),
    "chartevents": ("valuenum",),
    "outputevents": ("value",),
}
"""``value_columns`` of the MIMIC-IV YAIB tasks for :func:`check_future_inputs`."""


def yaib_mimic4_predictions(hours: Sequence[int] = (6, 12, 24, 48, 96)) -> Predictions:
    """The predictions of the MIMIC-IV YAIB leaderboard tasks.

    Mortality and kidney function make one prediction per stay, from all its
    hourly bins. The other tasks predict at every hour; they are checked at
    ``hours``, as far as the stay is observed.

    A prediction from the bins up to ``h`` is dated at the end of bin ``h``
    (``h + 1`` hours after ICU admission), so events within the last bin do
    not count as the future.

    Args:
        hours: Hours to check for the per-hour tasks.

    Returns:
        The ``predictions`` argument of :func:`check_future_inputs`. Inputs
        are named ``dynamic/<feature>`` and ``static/<feature>``.

    Examples:
        >>> from pyhealth.tasks import YAIBMortalityMIMIC4
        >>> report = check_future_inputs(  # doctest: +SKIP
        ...     YAIBMortalityMIMIC4(), dataset.iter_patients(),
        ...     yaib_mimic4_predictions(), YAIB_VALUE_COLUMNS,
        ... )
    """
    from ..tasks.yaib_mimic4 import _YAIBMIMIC4Task

    def predictions(
        patient: Patient, sample: Mapping[str, Any]
    ) -> Iterable[Prediction]:
        stay_id = sample["stay_id"]
        stays = patient.get_events(
            "icustays", filters=[("stay_id", "==", str(stay_id))]
        )
        admitted = stays[0].timestamp
        values = np.asarray(sample["dynamic"]["values"], dtype=float)
        static = np.asarray(sample["static"]["values"][0], dtype=float)
        last = len(values) - 1
        per_hour = any(
            isinstance(sample.get(name), Mapping) for name in ("los", "aki", "sepsis")
        )
        for hour in (h for h in hours if h <= last) if per_hour else (last,):
            inputs = {
                f"dynamic/{name}": values[: hour + 1, i]
                for i, name in enumerate(_YAIBMIMIC4Task.DYNAMIC_FEATURES)
            }
            inputs |= {
                f"static/{name}": static[i]
                for i, name in enumerate(_YAIBMIMIC4Task.STATIC_FEATURES)
            }
            yield Prediction(
                (stay_id, hour), admitted + timedelta(hours=hour + 1), inputs
            )

    return predictions


def check_task(
    dataset: Any,
    task: Any,
    split: Any,
    predictions: Predictions | None = None,
    value_columns: Mapping[str, Sequence[str]] | None = None,
    part_names: Sequence[str] = ("train", "val", "test"),
    n_patients: int | None = 200,
    n_samples: int | None = 1000,
    seed: int = 0,
) -> LeakageReport:
    """Runs the three checks on a task prepared as in ``ModelBenchmark``.

    Args:
        dataset: The :class:`~pyhealth.datasets.BaseDataset`.
        task: The task.
        split: The :class:`~pyhealth.datasets.Split`, training part first.
        predictions: See :func:`check_future_inputs`. Without it that check is
            skipped: the report notes it, has a ``"not_checked"`` finding for
            the field ``"*"`` and does not pass.
        value_columns: See :func:`check_future_inputs`.
        part_names: Names of the split's parts, in order.
        n_patients: Random patients for the future check, or None for all. A
            rare leak needs more patients to show.
        n_samples: Samples compared by the processor check, or None for all.
        seed: Seed for choosing the patients.

    Returns:
        The combined report.

    Examples:
        >>> from pyhealth.datasets import MIMIC4EHRDataset, PatientSplit
        >>> from pyhealth.tasks import YAIBMortalityMIMIC4
        >>> dataset = MIMIC4EHRDataset(  # doctest: +SKIP
        ...     root="/path/to/mimic-iv/2.2",
        ...     tables=["labevents", "chartevents", "outputevents", "transfers"],
        ... )
        >>> report = check_task(  # doctest: +SKIP
        ...     dataset, YAIBMortalityMIMIC4(), PatientSplit((0.8, 0.1, 0.1), seed=42),
        ...     yaib_mimic4_predictions(), YAIB_VALUE_COLUMNS,
        ... )
    """
    import litdata

    from ..datasets.sample_dataset import SampleBuilder

    parts = dataset.set_task(task, split=split)
    if len(parts) != len(part_names):
        raise ValueError(
            f"The split has {len(parts)} parts but part_names has {len(part_names)}."
        )

    if predictions is None:
        future = LeakageReport([], ["future_inputs: skipped, no predictions given"])
    else:
        events = task.pre_filter(dataset.global_event_df)
        ids = (
            events.select("patient_id").unique().collect().to_series().sort().to_list()
        )
        if n_patients is not None and n_patients < len(ids):
            ids = (
                np.random.default_rng(seed)
                .choice(ids, n_patients, replace=False)
                .tolist()
            )
        patients = _load_patients(events, ids)
        future = check_future_inputs(task, patients, predictions, value_columns)
    if not future.findings:
        # Without a finding, the other checks alone would decide `passed`.
        future = LeakageReport(
            [LeakageFinding("future_inputs", "*", 0, 0)], future.notes
        )

    reports = [
        future,
        check_patient_overlap(
            {name: part.patient_to_index for name, part in zip(part_names, parts)}
        ),
    ]

    # The raw samples that set_task cached next to the processed ones.
    processed = Path(parts[0].path)
    raw = litdata.StreamingDataset(
        str(processed.parent / "task_df.ld"),
        transform=lambda x: pickle.loads(x["sample"]),
    )
    with np.load(processed / "split.npz") as saved:
        train_indices = saved["arr_0"]
    builder = SampleBuilder.load(str(processed / "schema.pkl"))
    reports.append(check_processor_fit(raw, train_indices, builder, n_samples))

    return LeakageReport(
        [finding for report in reports for finding in report.findings],
        [note for report in reports for note in report.notes],
    )
