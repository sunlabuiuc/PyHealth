"""ICU risk prediction from vitals, notes and diagnoses on MIMIC-III (OC-Distill).

Tasks for reproducing *OC-Distill: Ontology-aware Contrastive Learning with
Cross-Modal Distillation for ICU Risk Prediction* (Liang et al., MLHC 2026,
https://arxiv.org/abs/2604.16878) on top of the PyHealth task API.

Each sample is one ICU stay observed for the first ``observation_hours``
hours and holds the three modalities the paper uses:

* ``vitals``: the hourly ``[T, 24]`` time series of the paper, 12 vital-sign
  variables of the MIMIC-III benchmark (Harutyunyan et al., 2019) followed by
  their 12 observation masks. Values are cleaned, binned, and forward-filled
  as in the benchmark's ``Discretizer(impute_strategy="previous")``.
* ``notes``: the clinical notes charted during the observation window
  (teacher-only input), or a structured pseudo-note when none exist (see
  ``note_source``).
* ``icd_codes``: the ICD-9 diagnoses of the admission. They are only used to
  weight negatives during contrastive pretraining, never as a model input at
  prediction time.

The paper's cohorts were built with a modified copy of
https://github.com/YerevaNN/mimic3-benchmarks; the item IDs, unit
conversions, plausibility ranges, and normal values below are ported from
that code (``itemid_to_variable_map.csv``, ``variable_ranges.csv`` and
``discretizer_config.json``).

Contributor: Jinyang Jin (NetID: jj39)
"""

import re
from datetime import datetime, timedelta
from typing import Any, ClassVar, NamedTuple

import numpy as np
import polars as pl

from .base_task import BaseTask

_TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


class _Vital(NamedTuple):
    """One benchmark vital-sign variable and its cleaning rules.

    Values below ``outlier_low`` or above ``outlier_high`` are dropped, and
    the remaining ones are clipped to ``[valid_low, valid_high]``. ``normal``
    is used before the first measurement of a stay.
    """

    name: str
    chart_itemids: tuple[int, ...]
    lab_itemids: tuple[int, ...]
    outlier_low: float
    valid_low: float
    valid_high: float
    outlier_high: float
    normal: float


# The 12 continuous variables the paper keeps (feature indices 2, 3 and 49-58
# of the benchmark discretizer), in the benchmark's channel order.
VITALS: tuple[_Vital, ...] = (
    _Vital(
        "Diastolic blood pressure",
        (
            8368,
            220051,
            225310,
            8555,
            8441,
            220180,
            8502,
            8440,
            8503,
            8504,
            8507,
            8506,
            224643,
        ),
        (),
        0,
        0,
        375,
        375,
        59.0,
    ),
    _Vital(
        "Fraction inspired oxygen",
        (3420, 223835, 3422, 189, 727),
        (),
        0.2,
        0.21,
        1,
        1.1,
        0.21,
    ),
    _Vital(
        "Glucose",
        (807, 811, 1529, 3745, 225664, 220621, 226537),
        (50931, 50809, 51478),
        0,
        33,
        2000,
        2200,
        128.0,
    ),
    _Vital("Heart Rate", (211, 220045), (), 0, 0, 350, 390, 86.0),
    _Vital("Height", (226707, 226730, 1394), (), 0, 0, 240, 275, 170.0),
    _Vital(
        "Mean blood pressure",
        (
            52,
            220052,
            225312,
            224,
            6702,
            224322,
            456,
            220181,
            3312,
            3314,
            3316,
            3322,
            3320,
        ),
        (),
        0,
        14,
        330,
        375,
        77.0,
    ),
    _Vital(
        "Oxygen saturation",
        (834, 8498, 220227, 646, 220277),
        (50817,),
        0,
        0,
        100,
        150,
        98.0,
    ),
    _Vital(
        "Respiratory rate",
        (618, 220210, 3603, 224689, 614, 651, 224422, 615, 224690),
        (),
        0,
        0,
        300,
        330,
        19.0,
    ),
    _Vital(
        "Systolic blood pressure",
        (
            51,
            220050,
            225309,
            6701,
            455,
            220179,
            3313,
            3315,
            442,
            3317,
            3323,
            3321,
            224167,
            227243,
        ),
        (),
        0,
        0,
        375,
        375,
        118.0,
    ),
    _Vital(
        "Temperature",
        (3655, 677, 676, 223762, 3654, 678, 223761, 679),
        (),
        14.2,
        26,
        45,
        47,
        36.6,
    ),
    _Vital(
        "Weight",
        (763, 224639, 226512, 3580, 3693, 3581, 226531, 3582),
        (),
        0,
        0,
        250,
        250,
        81.0,
    ),
    _Vital(
        "pH",
        (3839, 1673, 780, 1126, 223830, 4753, 4202, 860, 220274),
        (50820, 51491, 50831, 51094),
        6.3,
        6.3,
        8.4,
        10,
        7.4,
    ),
)

_FIO2, _O2SAT, _TEMP, _WEIGHT, _HEIGHT = 1, 6, 9, 10, 4
# Items charted in other units than the benchmark's (see its clean_* functions).
_FAHRENHEIT_ITEMS = (3654, 678, 223761, 679)
_OUNCE_ITEMS = (3582,)
_POUND_ITEMS = (3581, 226531)
_INCH_ITEMS = (1394,)

# Remaining length of stay bins in days, as the benchmark's CustomBins.
LOS_BINS_DAYS: tuple[float, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 14)


def _item_table() -> pl.DataFrame:
    rows = []
    for feature, vital in enumerate(VITALS):
        for table, itemids in (
            ("chartevents", vital.chart_itemids),
            ("labevents", vital.lab_itemids),
        ):
            rows.extend(
                {"table": table, "itemid": itemid, "feature": feature}
                for itemid in itemids
            )
    return pl.DataFrame(
        rows, schema={"table": pl.String, "itemid": pl.Int64, "feature": pl.Int64}
    )


_ITEMS = _item_table()
_RANGES = pl.DataFrame(
    {
        "feature": list(range(len(VITALS))),
        "outlier_low": [float(v.outlier_low) for v in VITALS],
        "valid_low": [float(v.valid_low) for v in VITALS],
        "valid_high": [float(v.valid_high) for v in VITALS],
        "outlier_high": [float(v.outlier_high) for v in VITALS],
    }
)


def _parse_time(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if value is None or value == "":
        return None
    try:
        return datetime.strptime(str(value)[:19], _TIME_FORMAT)
    except ValueError:
        return None


def clean_note_text(text: str) -> str:
    """Normalizes note text as the paper's ``preprocess_notes``.

    Lower-cases, removes de-identification brackets (``[** ... **]``), runs
    of ``-``, ``_`` or ``=``, clock times, and repeated whitespace.

    Args:
        text: Raw note text.

    Returns:
        The cleaned text.

    Examples:
        >>> clean_note_text("Pt [**Name**] seen 10:30 am.\\n=====  Stable")
        'pt seen . stable'
    """
    text = text.replace("\n", " ").lower().strip()
    text = re.sub(r"\[(.*?)\]", "", text)
    text = re.sub(r"[-_=]{2,}", "", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\b\d{1,2}:\d{2}\s?(am|pm)\b", "", text)
    return re.sub(r"\s+", " ", text).strip()


def los_to_bin(remaining_days: float) -> int:
    """Maps a remaining length of stay in days to one of the 10 classes.

    Classes 0-7 are one day wide (``[0, 1)`` to ``[7, 8)``), class 8 is
    ``[8, 14)`` and class 9 is 14 days or more, as in the MIMIC-III benchmark.

    Args:
        remaining_days: Remaining ICU length of stay in days.

    Returns:
        The class index.

    Examples:
        >>> los_to_bin(0.5), los_to_bin(7.9), los_to_bin(10), los_to_bin(30)
        (0, 7, 8, 9)
    """
    return int(np.searchsorted(LOS_BINS_DAYS, remaining_days, side="right"))


class _OCDistillMIMIC3Task(BaseTask):
    """Shared cohort and feature extraction of the OC-Distill MIMIC-III tasks.

    Cohort, per ICU stay (following the MIMIC-III benchmark):

    1. Age at ICU admission of at least 18 (MIMIC-III shifts the birth date
       of patients older than 89, who are kept).
    2. ICU length of stay of at least ``observation_hours``.
    3. Optionally (default on, as the benchmark), the admission has a single
       ICU stay and the stay has no transfer between care units.
    4. At least one vital-sign measurement in the observation window.
    5. With ``note_source="notes"``, at least one note in the window (the
       paper keeps only stays with notes).

    Vital signs come from ``chartevents`` and, for glucose, oxygen saturation
    and pH, also from ``labevents``. They are converted to the benchmark's
    units, outliers are removed, and the last value of each hour (from ICU
    admission) is kept. Hours without a measurement repeat the previous value,
    or the variable's normal value before the first one; the mask is 1 only
    in hours with a measurement.

    Notes are the ``noteevents`` charted in the observation window,
    concatenated in time order and cleaned with :func:`clean_note_text`. When
    no note text is available (as in reduced-scale data), ``note_source``
    controls what the teacher reads:

    * ``"notes"``: real notes only; stays without notes are dropped.
    * ``"pseudo"``: always a structured pseudo-note.
    * ``"auto"`` (default): real notes when present, else a pseudo-note.

    The pseudo-note is a short text built only from information available in
    the observation window: age, sex, admission type and source, admission
    diagnosis (free text entered at admission), first care unit, drugs
    started (``prescriptions``) and abnormal laboratory results
    (``labevents``). It does not use discharge diagnoses or outcomes.

    Requires the ``chartevents``, ``labevents``, ``diagnoses_icd`` and
    ``noteevents`` tables; ``prescriptions`` is used when loaded.

    Args:
        observation_hours: Hours from ICU admission used as input. The paper
            uses 48, 72 and 96.
        note_source: ``"auto"``, ``"notes"`` or ``"pseudo"``, see above.
        single_stay_only: Whether to keep only admissions with one ICU stay
            and stays without a care unit transfer, as the benchmark.
        max_note_items: Maximum number of drugs and of abnormal laboratory
            tests listed in a pseudo-note.
    """

    input_schema: ClassVar[dict[str, str]] = {
        "vitals": "tensor",
        "notes": "text",
        "icd_codes": "sequence",
    }

    VITAL_NAMES: ClassVar[list[str]] = [v.name for v in VITALS]
    NOTE_SOURCES: ClassVar[tuple[str, ...]] = ("auto", "notes", "pseudo")
    _REQUIRED_TABLES: ClassVar[tuple[str, ...]] = (
        "chartevents",
        "labevents",
        "diagnoses_icd",
        "noteevents",
    )

    def __init__(
        self,
        observation_hours: int = 48,
        note_source: str = "auto",
        single_stay_only: bool = True,
        max_note_items: int = 20,
    ) -> None:
        super().__init__()
        if observation_hours <= 0:
            raise ValueError("observation_hours must be positive")
        if note_source not in self.NOTE_SOURCES:
            raise ValueError(f"note_source must be one of {self.NOTE_SOURCES}")
        self.observation_hours = int(observation_hours)
        self.note_source = note_source
        self.single_stay_only = single_stay_only
        self.max_note_items = int(max_note_items)

    def pre_filter(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Drops ``chartevents`` rows that are not one of the 12 vitals.

        ``labevents`` is kept whole, since pseudo-notes list abnormal labs.

        Raises:
            ValueError: If a required table was not loaded.
        """
        columns = df.collect_schema().names()
        missing = [
            table
            for table in self._REQUIRED_TABLES
            if not any(column.startswith(f"{table}/") for column in columns)
        ]
        if missing:
            raise ValueError(
                f"{self.task_name} requires the MIMIC-III tables {missing}; "
                "add them to the dataset's `tables`."
            )
        itemids = _ITEMS.filter(pl.col("table") == "chartevents")["itemid"]
        return df.filter(
            (pl.col("event_type") != "chartevents")
            | pl.col("chartevents/itemid").is_in([str(i) for i in itemids])
        )

    # ------------------------------------------------------------------ #
    # Cohort
    # ------------------------------------------------------------------ #
    @staticmethod
    def _age(dob: datetime | None, intime: datetime) -> float:
        """Age in years at ICU admission; shifted ages (>89) become 91.4."""
        if dob is None:
            return float("nan")
        age = (intime - dob).total_seconds() / (365.25 * 24 * 3600)
        return 91.4 if age > 150 else age

    def _stays(self, patient: Any) -> list[dict[str, Any]]:
        """Returns the ICU stays of the patient that pass the cohort rules."""
        stays_df = patient.get_events(event_type="icustays", return_df=True)
        if stays_df.height == 0:
            return []
        demographics = patient.get_events(event_type="patients")
        dob = _parse_time(demographics[0].dob) if demographics else None
        gender = demographics[0].gender if demographics else None

        stays = []
        for row in stays_df.iter_rows(named=True):
            intime = row["timestamp"]
            outtime = _parse_time(row["icustays/outtime"])
            if intime is None or outtime is None:
                continue
            stays.append(
                {
                    "stay_id": str(row["icustays/icustay_id"]),
                    "hadm_id": str(row["icustays/hadm_id"]),
                    "intime": intime,
                    "outtime": outtime,
                    "los_hours": (outtime - intime).total_seconds() / 3600,
                    "first_careunit": row.get("icustays/first_careunit"),
                    "last_careunit": row.get("icustays/last_careunit"),
                    "age": self._age(dob, intime),
                    "gender": gender,
                }
            )

        stays_per_hadm: dict[str, int] = {}
        for stay in stays:
            stays_per_hadm[stay["hadm_id"]] = stays_per_hadm.get(stay["hadm_id"], 0) + 1

        kept = []
        for stay in stays:
            if not stay["age"] >= 18:
                continue
            if stay["los_hours"] < self.observation_hours:
                continue
            if self.single_stay_only and (
                stays_per_hadm[stay["hadm_id"]] > 1
                or stay["first_careunit"] != stay["last_careunit"]
            ):
                continue
            kept.append(stay)
        return kept

    @staticmethod
    def _admissions(patient: Any) -> dict[str, dict[str, Any]]:
        admissions = patient.get_events(event_type="admissions", return_df=True)
        out = {}
        for row in admissions.iter_rows(named=True):
            out[str(row["admissions/hadm_id"])] = {
                key.split("/", 1)[1]: value
                for key, value in row.items()
                if key.startswith("admissions/")
            }
        return out

    # ------------------------------------------------------------------ #
    # Vitals
    # ------------------------------------------------------------------ #
    def _measurements(self, patient: Any) -> pl.DataFrame:
        """All vital measurements: (timestamp, hadm_id, feature, value)."""
        frames = []
        for table in ("chartevents", "labevents"):
            events = patient.get_events(event_type=table, return_df=True)
            if events.height == 0:
                continue
            value = pl.col(f"{table}/valuenum").cast(pl.Float64, strict=False)
            raw = pl.col(f"{table}/value").cast(pl.Float64, strict=False)
            frames.append(
                events.select(
                    pl.col("timestamp"),
                    pl.col(f"{table}/hadm_id").cast(pl.String).alias("hadm_id"),
                    pl.col(f"{table}/itemid")
                    .cast(pl.Int64, strict=False)
                    .alias("itemid"),
                    pl.coalesce(value, raw).alias("value"),
                ).join(
                    _ITEMS.filter(pl.col("table") == table).drop("table"),
                    on="itemid",
                    how="inner",
                )
            )
        if not frames:
            return pl.DataFrame(
                schema={
                    "timestamp": pl.Datetime("ms"),
                    "hadm_id": pl.String,
                    "feature": pl.Int64,
                    "value": pl.Float64,
                }
            )
        v = pl.col("value")
        feature = pl.col("feature")
        itemid = pl.col("itemid")
        converted = (
            pl.when((feature == _FIO2) & (v > 1.0))
            .then(v / 100.0)
            .when((feature == _O2SAT) & (v <= 1.0))
            .then(v * 100.0)
            .when((feature == _TEMP) & (itemid.is_in(_FAHRENHEIT_ITEMS) | (v >= 79)))
            .then((v - 32.0) * 5.0 / 9.0)
            .when((feature == _WEIGHT) & itemid.is_in(_OUNCE_ITEMS))
            .then(v / 16.0 * 0.453592)
            .when((feature == _WEIGHT) & itemid.is_in(_POUND_ITEMS))
            .then(v * 0.453592)
            .when((feature == _HEIGHT) & itemid.is_in(_INCH_ITEMS))
            .then((v * 2.54).round(0))
            .otherwise(v)
        )
        return (
            pl.concat(frames, how="vertical_relaxed")
            .filter(v.is_not_null() & v.is_not_nan())
            .with_columns(converted.alias("value"))
            .join(_RANGES, on="feature", how="left")
            .filter((v >= pl.col("outlier_low")) & (v <= pl.col("outlier_high")))
            .with_columns(v.clip(pl.col("valid_low"), pl.col("valid_high")))
            .select("timestamp", "hadm_id", "feature", "value")
            .sort("timestamp", maintain_order=True)
        )

    def _vitals(
        self, measurements: pl.DataFrame, stay: dict[str, Any]
    ) -> np.ndarray | None:
        """Builds the ``[T, 24]`` series of a stay, or None without data."""
        hours = self.observation_hours
        end = min(stay["intime"] + timedelta(hours=hours), stay["outtime"])
        rows = measurements.filter(
            (pl.col("hadm_id") == stay["hadm_id"])
            & (pl.col("timestamp") >= stay["intime"])
            & (pl.col("timestamp") < end)
        )
        if rows.height == 0:
            return None
        hour = (
            (pl.col("timestamp") - pl.lit(stay["intime"])).dt.total_seconds() // 3600
        ).cast(pl.Int64)
        last = (
            rows.with_columns(hour.alias("hour"))
            .group_by("hour", "feature", maintain_order=True)
            .agg(pl.col("value").last())
        )
        n_vitals = len(VITALS)
        values = np.full((hours, n_vitals), np.nan, dtype=np.float32)
        values[last["hour"].to_numpy(), last["feature"].to_numpy()] = last[
            "value"
        ].to_numpy()
        mask = ~np.isnan(values)
        for feature in range(n_vitals):
            previous = VITALS[feature].normal
            column = values[:, feature]
            for t in range(hours):
                if np.isnan(column[t]):
                    column[t] = previous
                else:
                    previous = column[t]
        return np.concatenate([values, mask.astype(np.float32)], axis=1)

    # ------------------------------------------------------------------ #
    # Text
    # ------------------------------------------------------------------ #
    def _notes(self, patient: Any, stay: dict[str, Any]) -> str:
        end = stay["intime"] + timedelta(hours=self.observation_hours)
        notes = patient.get_events(
            event_type="noteevents", start=stay["intime"], end=end, return_df=True
        )
        if notes.height == 0:
            return ""
        notes = notes.filter(
            pl.col("noteevents/hadm_id").cast(pl.String) == stay["hadm_id"]
        )
        texts = [t for t in notes["noteevents/text"].to_list() if t]
        return clean_note_text(" ".join(texts)) if texts else ""

    def _pseudo_note(
        self, patient: Any, stay: dict[str, Any], admission: dict[str, Any]
    ) -> str:
        """Builds a structured note from data available in the window."""
        end = stay["intime"] + timedelta(hours=self.observation_hours)
        sex = {"M": "male", "F": "female"}.get(stay["gender"], "patient")
        age = stay["age"]
        parts = [
            f"{int(age)} year old {sex}" if not np.isnan(age) else sex,
            f"admitted as {str(admission.get('admission_type') or 'unknown').lower()}",
            f"from {str(admission.get('admission_location') or 'unknown').lower()}",
            f"to the {str(stay['first_careunit'] or 'icu').lower()}.",
        ]
        diagnosis = admission.get("diagnosis")
        if diagnosis:
            parts.append(f"admission diagnosis: {str(diagnosis).lower()}.")

        drugs = patient.get_events(
            event_type="prescriptions", start=stay["intime"], end=end, return_df=True
        )
        if drugs.height and "prescriptions/drug" in drugs.columns:
            names = (
                drugs.filter(
                    pl.col("prescriptions/hadm_id").cast(pl.String) == stay["hadm_id"]
                )["prescriptions/drug"]
                .drop_nulls()
                .unique(maintain_order=True)
            )
            if len(names):
                listed = ", ".join(names.head(self.max_note_items).str.to_lowercase())
                parts.append(f"medications started: {listed}.")

        labs = patient.get_events(
            event_type="labevents", start=stay["intime"], end=end, return_df=True
        )
        if labs.height and "labevents/flag" in labs.columns:
            abnormal = (
                labs.filter(
                    (pl.col("labevents/flag") == "abnormal")
                    & (pl.col("labevents/hadm_id").cast(pl.String) == stay["hadm_id"])
                )["labevents/label"]
                .drop_nulls()
                .unique(maintain_order=True)
            )
            if len(abnormal):
                listed = ", ".join(
                    abnormal.head(self.max_note_items).str.to_lowercase()
                )
                parts.append(f"abnormal labs: {listed}.")
        return clean_note_text(" ".join(parts))

    def _icd_codes(self, patient: Any, hadm_id: str) -> list[str]:
        diagnoses = patient.get_events(event_type="diagnoses_icd", return_df=True)
        if diagnoses.height == 0:
            return []
        codes = diagnoses.filter(
            pl.col("diagnoses_icd/hadm_id").cast(pl.String) == hadm_id
        )["diagnoses_icd/icd9_code"].drop_nulls()
        return codes.unique(maintain_order=True).to_list()

    # ------------------------------------------------------------------ #
    # Samples
    # ------------------------------------------------------------------ #
    def _label(self, stay: dict[str, Any], admission: dict[str, Any]) -> Any:
        raise NotImplementedError

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Builds one sample per eligible ICU stay of the patient.

        Args:
            patient: A :class:`~pyhealth.data.Patient` of a
                :class:`~pyhealth.datasets.MIMIC3Dataset`.

        Returns:
            A list of samples with ``patient_id``, ``visit_id`` (the
            admission), ``stay_id``, ``vitals``, ``notes``, ``icd_codes`` and
            the task's label.
        """
        stays = self._stays(patient)
        if not stays:
            return []
        admissions = self._admissions(patient)
        measurements = self._measurements(patient)

        samples = []
        for stay in stays:
            admission = admissions.get(stay["hadm_id"])
            if admission is None:
                continue
            vitals = self._vitals(measurements, stay)
            if vitals is None:
                continue
            notes = "" if self.note_source == "pseudo" else self._notes(patient, stay)
            if not notes:
                if self.note_source == "notes":
                    continue
                notes = self._pseudo_note(patient, stay, admission)
            label = self._label(stay, admission)
            if label is None:
                continue
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "visit_id": stay["hadm_id"],
                    "stay_id": stay["stay_id"],
                    "vitals": vitals.tolist(),
                    "notes": notes,
                    "icd_codes": self._icd_codes(patient, stay["hadm_id"]),
                    **label,
                }
            )
        return samples


class OCDistillMortalityMIMIC3(_OCDistillMIMIC3Task):
    """In-hospital mortality from the first hours of an ICU stay (OC-Distill).

    Works with :class:`~pyhealth.datasets.MIMIC3Dataset`. Predicts whether the
    patient dies before hospital discharge (``hospital_expire_flag`` of the
    admission) from the first ``observation_hours`` of the ICU stay, as the
    mortality task of OC-Distill (Liang et al., MLHC 2026). See the module
    docstring and :class:`_OCDistillMIMIC3Task` for the cohort and features.

    Args:
        observation_hours: Hours from ICU admission used as input
            (48, 72 or 96 in the paper). Default 48.
        note_source: ``"auto"`` (default), ``"notes"`` or ``"pseudo"``.
        single_stay_only: Keep only single-ICU-stay admissions without care
            unit transfers. Default True.
        max_note_items: Drugs and abnormal labs listed per pseudo-note.

    Examples:
        >>> from pyhealth.datasets import MIMIC3Dataset
        >>> from pyhealth.tasks import OCDistillMortalityMIMIC3
        >>> dataset = MIMIC3Dataset(  # doctest: +SKIP
        ...     root="/path/to/mimic-iii/1.4",
        ...     tables=["chartevents", "labevents", "diagnoses_icd",
        ...             "noteevents", "prescriptions"],
        ... )
        >>> samples = dataset.set_task(OCDistillMortalityMIMIC3())  # doctest: +SKIP
        >>> samples[0]["vitals"].shape  # doctest: +SKIP
        torch.Size([48, 24])
    """

    task_name: str = "OCDistillMortalityMIMIC3"
    output_schema: ClassVar[dict[str, str]] = {"mortality": "binary"}

    def _label(
        self, stay: dict[str, Any], admission: dict[str, Any]
    ) -> dict[str, int] | None:
        flag = admission.get("hospital_expire_flag")
        if flag not in (0, 1, "0", "1"):
            return None
        return {"mortality": int(flag)}


class OCDistillLengthOfStayMIMIC3(_OCDistillMIMIC3Task):
    """Remaining ICU length of stay after the observation window (OC-Distill).

    Works with :class:`~pyhealth.datasets.MIMIC3Dataset`. Predicts the
    remaining ICU length of stay at hour ``observation_hours`` as one of 10
    classes (:func:`los_to_bin`: one-day bins up to 8 days, 8-14 days, and 14
    days or more), the length-of-stay task of OC-Distill, which follows the
    MIMIC-III benchmark's bins.

    Args:
        observation_hours: Hours from ICU admission used as input
            (48, 72 or 96 in the paper). Default 48.
        note_source: ``"auto"`` (default), ``"notes"`` or ``"pseudo"``.
        single_stay_only: Keep only single-ICU-stay admissions without care
            unit transfers. Default True.
        max_note_items: Drugs and abnormal labs listed per pseudo-note.

    Examples:
        >>> from pyhealth.datasets import MIMIC3Dataset
        >>> from pyhealth.tasks import OCDistillLengthOfStayMIMIC3
        >>> dataset = MIMIC3Dataset(  # doctest: +SKIP
        ...     root="/path/to/mimic-iii/1.4",
        ...     tables=["chartevents", "labevents", "diagnoses_icd",
        ...             "noteevents"],
        ... )
        >>> samples = dataset.set_task(OCDistillLengthOfStayMIMIC3())  # doctest: +SKIP
    """

    task_name: str = "OCDistillLengthOfStayMIMIC3"
    output_schema: ClassVar[dict[str, str]] = {"los": "multiclass"}

    def _label(self, stay: dict[str, Any], admission: dict[str, Any]) -> dict[str, int]:
        remaining_days = (stay["los_hours"] - self.observation_hours) / 24
        return {"los": los_to_bin(remaining_days)}
