"""ICU outcome prediction on MIMIC-III: ARF, shock and in-hospital mortality.

Contributors: Taz Vongpatarakul (NetID: nv21), Gus Suksathien (NetID: ys60)

Paper: Oh, J., Wang, J., Tang, S., Sjoding, M. W. and Wiens, J. (2019).
    "Relaxed Parameter Sharing: Effectively Modeling Time-Varying Relationships
    in Clinical Time-Series." Proceedings of the 4th Machine Learning for
    Healthcare Conference, PMLR 106:27-52.
Paper link: https://proceedings.mlr.press/v106/oh19a.html

Description:
    The three clinical tasks of Oh et al. (2019), re-implemented on the PyHealth
    task API. Each sample is one adult ICU stay of at least ``window_hours``
    (48 by default). Its inputs are the 17 physiological variables of the
    MIMIC-III benchmark (Harutyunyan et al., 2019) from the first
    ``window_hours`` of the stay, binned hourly with carry-forward imputation,
    one-hot encoding of the categorical variables and one missingness mask per
    variable: the benchmark's 48 x 76 representation. The label is in-hospital
    mortality, or the onset of acute respiratory failure (ARF) or shock after
    the window.

    The ITEMID-to-variable map, the value cleaning, the hourly discretization
    and the normal values used before the first measurement follow
    mimic3-benchmarks (https://github.com/YerevaNN/mimic3-benchmarks, MIT
    license). The ARF and shock definitions follow the authors' labeling
    scripts (https://github.com/MLD3/MLHC2019_Relaxed_Parameter_Sharing, MIT
    license). No code is copied from either repository.
"""

import functools
import logging
import math
from collections.abc import Mapping, Sequence
from datetime import datetime
from types import MappingProxyType
from typing import Any, ClassVar

import numpy as np
import polars as pl

from pyhealth.tasks.base_task import BaseTask

logger = logging.getLogger(__name__)

# The 17 variables of the MIMIC-III benchmark, in the benchmark's channel order.
BENCHMARK_VARIABLES: tuple[str, ...] = (
    "Capillary refill rate",
    "Diastolic blood pressure",
    "Fraction inspired oxygen",
    "Glasgow coma scale eye opening",
    "Glasgow coma scale motor response",
    "Glasgow coma scale total",
    "Glasgow coma scale verbal response",
    "Glucose",
    "Heart Rate",
    "Height",
    "Mean blood pressure",
    "Oxygen saturation",
    "Respiratory rate",
    "Systolic blood pressure",
    "Temperature",
    "Weight",
    "pH",
)

# Categories of the categorical variables, in the benchmark's one-hot order.
CATEGORICAL_VALUES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "Capillary refill rate": ("0.0", "1.0"),
        "Glasgow coma scale eye opening": (
            "To Pain",
            "3 To speech",
            "1 No Response",
            "4 Spontaneously",
            "None",
            "To Speech",
            "Spontaneously",
            "2 To pain",
        ),
        "Glasgow coma scale motor response": (
            "1 No Response",
            "3 Abnorm flexion",
            "Abnormal extension",
            "No response",
            "4 Flex-withdraws",
            "Localizes Pain",
            "Flex-withdraws",
            "Obeys Commands",
            "Abnormal Flexion",
            "6 Obeys Commands",
            "5 Localizes Pain",
            "2 Abnorm extensn",
        ),
        "Glasgow coma scale total": (
            "11", "10", "13", "12", "15", "14", "3", "5", "4", "7", "6", "9", "8",
        ),
        "Glasgow coma scale verbal response": (
            "1 No Response",
            "No Response",
            "Confused",
            "Inappropriate Words",
            "Oriented",
            "No Response-ETT",
            "5 Oriented",
            "Incomprehensible sounds",
            "1.0 ET/Trach",
            "4 Confused",
            "2 Incomp sounds",
            "3 Inapprop words",
        ),
    }
)

# Value imputed before a variable's first measurement in a stay.
NORMAL_VALUES: Mapping[str, Any] = MappingProxyType(
    {
        "Capillary refill rate": "0.0",
        "Diastolic blood pressure": 59.0,
        "Fraction inspired oxygen": 0.21,
        "Glasgow coma scale eye opening": "4 Spontaneously",
        "Glasgow coma scale motor response": "6 Obeys Commands",
        "Glasgow coma scale total": "15",
        "Glasgow coma scale verbal response": "5 Oriented",
        "Glucose": 128.0,
        "Heart Rate": 86.0,
        "Height": 170.0,
        "Mean blood pressure": 77.0,
        "Oxygen saturation": 98.0,
        "Respiratory rate": 19.0,
        "Systolic blood pressure": 118.0,
        "Temperature": 36.6,
        "Weight": 81.0,
        "pH": 7.4,
    }
)

# ITEMIDs of each variable by table: the "ready" rows of the benchmark's
# itemid_to_variable_map.csv (CareVue and MetaVision items).
VARIABLE_ITEMIDS: Mapping[str, Mapping[str, tuple[int, ...]]] = MappingProxyType(
    {
        "Capillary refill rate": {"chartevents": (115, 3348, 8377)},
        "Diastolic blood pressure": {
            "chartevents": (
                8368, 8440, 8441, 8502, 8503, 8504, 8506, 8507, 8555,
                220051, 220180, 224643, 225310,
            )
        },
        "Fraction inspired oxygen": {
            "chartevents": (189, 727, 3420, 3422, 223835)
        },
        "Glasgow coma scale eye opening": {"chartevents": (184, 220739)},
        "Glasgow coma scale motor response": {"chartevents": (454, 223901)},
        "Glasgow coma scale total": {"chartevents": (198,)},
        "Glasgow coma scale verbal response": {"chartevents": (723, 223900)},
        "Glucose": {
            "chartevents": (807, 811, 1529, 3745, 220621, 225664, 226537),
            "labevents": (50809, 50931, 51478),
        },
        "Heart Rate": {"chartevents": (211, 220045)},
        "Height": {"chartevents": (1394, 226707, 226730)},
        "Mean blood pressure": {
            "chartevents": (
                52, 224, 456, 3312, 3314, 3316, 3320, 3322, 6702,
                220052, 220181, 224322, 225312,
            )
        },
        "Oxygen saturation": {
            "chartevents": (646, 834, 8498, 220227, 220277),
            "labevents": (50817,),
        },
        "Respiratory rate": {
            "chartevents": (
                614, 615, 618, 651, 3603, 220210, 224422, 224689, 224690,
            )
        },
        "Systolic blood pressure": {
            "chartevents": (
                51, 442, 455, 3313, 3315, 3317, 3321, 3323, 6701,
                220050, 220179, 224167, 225309, 227243,
            )
        },
        "Temperature": {
            "chartevents": (676, 677, 678, 679, 3654, 3655, 223761, 223762)
        },
        "Weight": {
            "chartevents": (763, 3580, 3581, 3582, 3693, 224639, 226512, 226531)
        },
        "pH": {
            "chartevents": (
                780, 860, 1126, 1673, 3839, 4202, 4753, 220274, 223830,
            ),
            "labevents": (50820, 50831, 51094, 51491),
        },
    }
)

# Outcome items (MetaVision only), as in the authors' labeling scripts.
PEEP_ITEMIDS: tuple[int, ...] = (220339,)  # chartevents: PEEP set
VENTILATION_ITEMIDS: tuple[int, ...] = (
    225792,  # procedureevents_mv: invasive ventilation
    225794,  # procedureevents_mv: non-invasive ventilation
)
VASOPRESSOR_ITEMIDS: tuple[int, ...] = (
    221906,  # inputevents_mv: norepinephrine
    221289,  # inputevents_mv: epinephrine
    221662,  # inputevents_mv: dopamine
    222315,  # inputevents_mv: vasopressin
    221749,  # inputevents_mv: phenylephrine
)

# Units that the item's label implies (the benchmark also reads MIMIC LABEL).
_WEIGHT_LB_ITEMS = frozenset({3581, 226531})  # "(lb)", "(lbs.)"
_WEIGHT_OZ_ITEMS = frozenset({3582})  # "(oz)"
_HEIGHT_INCH_ITEMS = frozenset({1394})  # "Height Inches"

# Text values of capillary refill, mapped onto the categories "0.0" / "1.0".
_CRR_CATEGORY = {
    "Normal <3 secs": 0,
    "Brisk": 0,
    "Abnormal >3 secs": 1,
    "Delayed": 1,
}

# How each variable's raw VALUE is cleaned (see ``_clean``).
_VARIABLE_KIND = {
    "Capillary refill rate": "crr",
    "Diastolic blood pressure": "dbp",
    "Fraction inspired oxygen": "fio2",
    "Glasgow coma scale eye opening": "category",
    "Glasgow coma scale motor response": "category",
    "Glasgow coma scale total": "category",
    "Glasgow coma scale verbal response": "category",
    "Glucose": "numeric",
    "Heart Rate": "numeric",
    "Height": "height",
    "Mean blood pressure": "numeric",
    "Oxygen saturation": "o2sat",
    "Respiratory rate": "numeric",
    "Systolic blood pressure": "sbp",
    "Temperature": "temperature",
    "Weight": "weight",
    "pH": "numeric",
}

_MEASUREMENT_TABLES = ("chartevents", "labevents")
_EVENT_TABLES = (*_MEASUREMENT_TABLES, "inputevents_mv", "procedureevents_mv")
_EPS = 1e-6
_OUTCOMES = ("arf", "shock", "mortality")
_TIME_FEATURES = (None, "relative", "sinusoidal")


def sinusoidal_time_encoding(
    num_steps: int, dim: int = 24, base: float = 10000.0
) -> np.ndarray:
    """Sinusoidal encoding of the time steps ``0 .. num_steps - 1``.

    This is the 24-dimensional time encoding of the LSTM+TE baseline of
    Oh et al. (2019): even columns hold ``sin(t * w_i)`` and odd columns
    ``cos(t * w_i)``, with ``w_i = base ** (-2i / dim)``.

    Args:
        num_steps: Number of time steps (rows).
        dim: Encoding size; must be a positive even number.
        base: Base of the geometric progression of frequencies.

    Returns:
        np.ndarray: Array of shape ``(num_steps, dim)``, dtype float32.

    Raises:
        ValueError: If ``dim`` is not a positive even number or ``num_steps``
            is negative.

    Examples:
        >>> enc = sinusoidal_time_encoding(48, dim=24)
        >>> enc.shape
        (48, 24)
        >>> float(enc[0, 1])  # cos(0)
        1.0
    """
    if dim <= 0 or dim % 2 != 0:
        raise ValueError(f"dim must be a positive even number, got {dim}.")
    if num_steps < 0:
        raise ValueError(f"num_steps must be non-negative, got {num_steps}.")
    steps = np.arange(num_steps, dtype=np.float64)[:, None]
    freqs = np.exp(np.arange(0, dim, 2, dtype=np.float64) * -(math.log(base) / dim))
    encoding = np.zeros((num_steps, dim), dtype=np.float64)
    encoding[:, 0::2] = np.sin(steps * freqs)
    encoding[:, 1::2] = np.cos(steps * freqs)
    return encoding.astype(np.float32)


_MEASUREMENT_SCHEMA = {
    "timestamp": pl.Datetime("us"),
    "channel": pl.Int64,
    "num": pl.Float64,
    "cat": pl.Int64,
    "value": pl.String,
}


@functools.lru_cache(maxsize=32)
def _item_table(variables: tuple[str, ...]) -> pl.DataFrame:
    """One row per (table, itemid) of the selected variables."""
    rows = [
        {
            "table": table,
            "itemid": itemid,
            "channel": channel,
            "kind": _VARIABLE_KIND[variable],
        }
        for channel, variable in enumerate(variables)
        for table, itemids in VARIABLE_ITEMIDS[variable].items()
        for itemid in itemids
    ]
    return pl.DataFrame(
        rows,
        schema={
            "table": pl.String,
            "itemid": pl.Int64,
            "channel": pl.Int64,
            "kind": pl.String,
        },
    )


@functools.lru_cache(maxsize=32)
def _category_table(variables: tuple[str, ...]) -> pl.DataFrame:
    """Category index of each raw text value of the Glasgow coma scale items."""
    rows = [
        {"channel": channel, "value": value, "cat": index}
        for channel, variable in enumerate(variables)
        if _VARIABLE_KIND[variable] == "category"
        for index, value in enumerate(CATEGORICAL_VALUES[variable])
    ]
    return pl.DataFrame(
        rows, schema={"channel": pl.Int64, "value": pl.String, "cat": pl.Int64}
    )


def _clean_values(events: pl.DataFrame, categories: pl.DataFrame) -> pl.DataFrame:
    """Applies the benchmark's value cleaning to every variable.

    Values that cannot be parsed, and categories the benchmark does not list,
    are dropped. Deviation from the benchmark: FiO2 values are divided by 100
    only when above 1 (the fix the benchmark's own comment recommends), not
    for every non-torr row. Temperatures of 79 or more are Fahrenheit, which
    is what the benchmark's cleaning does in practice.

    Args:
        events: Rows with ``timestamp``, ``itemid``, ``value``, ``unit``,
            ``channel`` and ``kind``.
        categories: Output of :func:`_category_table`.

    Returns:
        pl.DataFrame: Columns of ``_MEASUREMENT_SCHEMA``.
    """
    value = pl.col("value")
    kind = pl.col("kind")
    unit = pl.col("unit").fill_null("").str.to_lowercase()
    itemid = pl.col("itemid")
    num = value.cast(pl.Float64, strict=False)
    slash = value.str.contains("/", literal=True)
    systolic = value.str.extract(r"^(\d+)/(\d+)$", 1).cast(pl.Float64)
    diastolic = value.str.extract(r"^(\d+)/(\d+)$", 2).cast(pl.Float64)
    ounces = unit.str.contains("oz", literal=True) | itemid.is_in(
        sorted(_WEIGHT_OZ_ITEMS)
    )
    pounds = unit.str.contains("lb", literal=True) | itemid.is_in(
        sorted(_WEIGHT_LB_ITEMS)
    )
    inches = unit.str.contains("in", literal=True) | itemid.is_in(
        sorted(_HEIGHT_INCH_ITEMS)
    )
    cleaned = (
        pl.when(kind == "sbp")
        .then(pl.when(slash).then(systolic).otherwise(num))
        .when(kind == "dbp")
        .then(pl.when(slash).then(diastolic).otherwise(num))
        .when(kind == "fio2")
        .then(
            pl.when(~unit.str.contains("torr", literal=True) & (num > 1.0))
            .then(num / 100.0)
            .otherwise(num)
        )
        .when(kind == "o2sat")
        .then(pl.when(num <= 1.0).then(num * 100.0).otherwise(num))
        .when(kind == "temperature")
        .then(pl.when(num >= 79.0).then((num - 32.0) * 5.0 / 9.0).otherwise(num))
        .when(kind == "weight")
        .then(
            pl.when(ounces)
            .then(num / 16.0 * 0.453592)
            .when(pounds)
            .then(num * 0.453592)
            .otherwise(num)
        )
        .when(kind == "height")
        .then(pl.when(inches).then((num * 2.54).round(0)).otherwise(num))
        .when(kind == "numeric")
        .then(num)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )
    crr = value.replace_strict(_CRR_CATEGORY, default=None, return_dtype=pl.Int64)
    categorical = kind.is_in(["crr", "category"])
    return (
        events.join(categories, on=["channel", "value"], how="left")
        .with_columns(
            num=pl.when(categorical).then(None).otherwise(cleaned),
            cat=pl.when(kind == "crr").then(crr).otherwise(pl.col("cat")),
        )
        .filter(
            pl.when(categorical)
            .then(pl.col("cat").is_not_null())
            .otherwise(pl.col("num").is_finite().fill_null(False))
        )
        .select(
            pl.col("timestamp").cast(pl.Datetime("us")),
            "channel",
            pl.col("num").cast(pl.Float64),
            pl.col("cat").cast(pl.Int64),
            "value",
        )
    )


def _valid_infusion(columns: Sequence[str]) -> pl.Expr:
    """Drops rewritten, non-positive and ``/hour``-unit ``inputevents_mv`` rows."""
    keep = pl.lit(True)
    if "inputevents_mv/statusdescription" in columns:
        status = pl.col("inputevents_mv/statusdescription").cast(pl.String)
        keep = keep & (status.fill_null("") != "Rewritten")
    if "inputevents_mv/amount" in columns:
        amount = pl.col("inputevents_mv/amount").cast(pl.Float64, strict=False)
        keep = keep & (amount > 0).fill_null(False)
    if "inputevents_mv/amountuom" in columns:
        unit = pl.col("inputevents_mv/amountuom").cast(pl.String)
        keep = keep & (unit.fill_null("") != "/hour")
    return keep


def _parse_datetime(value: Any) -> datetime | None:
    """Parses a MIMIC-III timestamp string; ``None`` when missing or invalid.

    MIMIC-III times (``YYYY-MM-DD[ HH:MM:SS[.ffffff]]``) are shifted and have
    no time zone, so the result is naive; an unexpected offset is dropped.
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed.replace(tzinfo=None)


def _first(df: pl.DataFrame, column: str) -> Any:
    """First value of ``column``, or ``None`` if the column or frame is empty."""
    if df.height == 0 or column not in df.columns:
        return None
    return df[column][0]


def _hours_since(timestamps: pl.Series, start: datetime) -> np.ndarray:
    """Hours from ``start`` to each timestamp, as float64."""
    values = timestamps.cast(pl.Datetime("us")).to_numpy()
    delta = values - np.datetime64(start, "us")
    return delta / np.timedelta64(1, "h")


class ICUOutcomePredictionMIMIC3(BaseTask):
    """Predicts ARF, shock or in-hospital mortality from the first ICU hours.

    The clinical tasks of Oh et al. (2019), "Relaxed Parameter Sharing:
    Effectively Modeling Time-Varying Relationships in Clinical Time-Series"
    (MLHC 2019, https://proceedings.mlr.press/v106/oh19a.html), on
    :class:`~pyhealth.datasets.MIMIC3ICUDataset` (or
    :class:`~pyhealth.datasets.MIMIC3Dataset` with the ICU tables).

    **Cohort** (one sample per ICU stay, as in the MIMIC-III benchmark's
    in-hospital mortality task):

    1. The stay has no transfer between care units (first and last care
       unit, and first and last ward when the dataset loads them, agree).
    2. The hospital admission has exactly one such stay.
    3. The patient is at least ``min_age`` years old at ICU admission.
    4. The stay lasts at least ``window_hours`` hours.
    5. At least one of the 17 variables is measured in the window.
    6. ARF and shock only: the stay is recorded in MetaVision (their items
       exist only there) and, with ``exclude_early_onset``, the onset is not
       within the window, so the inputs never include the event.

    **Inputs**: the 17 benchmark variables from ``chartevents`` and
    ``labevents`` measured from ICU admission to ``window_hours`` later, in
    hourly bins (bin ``k`` holds ``(k, k + 1]`` hours; the last value in a bin
    is kept). Missing bins carry the previous value forward, or the
    benchmark's normal value before the first measurement. Each sample holds:

    - ``continuous``: ``(window_hours, 12)`` continuous variables, standardized
      by the processor with statistics fitted on the training split.
    - ``categorical``: ``(window_hours, 47)`` one-hot capillary refill and
      Glasgow coma scale components.
    - ``mask``: ``(window_hours, 17)`` 1 where the variable was measured in
      the bin.
    - ``time`` (only with ``time_feature``): ``(window_hours, 1)`` relative
      time ``t / window_hours`` (LSTM+t) or ``(window_hours,
      time_encoding_dim)`` sinusoidal encoding (LSTM+TE).

    Concatenated on the last axis, ``continuous``, ``categorical`` and
    ``mask`` are the benchmark's 76 features per hour, in a different column
    order.

    **Labels** (``label``, binary):

    - ``"mortality"``: death (``PATIENTS.DOD`` or ``ADMISSIONS.DEATHTIME``)
      between hospital admission and discharge.
    - ``"arf"``: PEEP set (``chartevents`` 220339) or invasive / non-invasive
      ventilation (``procedureevents_mv`` 225792, 225794) during the stay.
    - ``"shock"``: one of five vasopressors (``inputevents_mv``
      norepinephrine 221906, epinephrine 221289, dopamine 221662, vasopressin
      222315, phenylephrine 221749; rewritten rows and non-positive amounts
      are ignored) during the stay.

    The onset is the first such event of the stay. With the default
    ``exclude_early_onset=True`` a stay is positive if the onset is after the
    window and excluded if it is within it (or before ICU admission).

    Requires the ``patients``, ``admissions``, ``icustays``, ``chartevents``
    and ``labevents`` tables, plus ``procedureevents_mv`` for ARF and
    ``inputevents_mv`` for shock.

    Args:
        outcome: ``"mortality"``, ``"arf"`` or ``"shock"``.
        window_hours: Hours of data from ICU admission; also the minimum ICU
            length of stay. Default 48.
        variables: Subset of :data:`BENCHMARK_VARIABLES` to use as inputs,
            for feature-set ablations. Defaults to all 17.
        time_feature: ``None``, ``"relative"`` (LSTM+t) or ``"sinusoidal"``
            (LSTM+TE): adds a ``time`` input.
        time_encoding_dim: Size of the sinusoidal encoding. Default 24.
        metavision_only: Keep MetaVision stays only. Defaults to True for ARF
            and shock and False for mortality.
        exclude_early_onset: Exclude ARF/shock stays whose onset is within
            the window. Default True. With False, such stays are positive,
            and their inputs may show the event itself.
        min_age: Minimum age in years at ICU admission. Default 18.
        exclude_transfers: Apply cohort rule 1. Default True.
        single_icu_stay: Apply cohort rule 2. Default True.

    Raises:
        ValueError: If an argument is invalid.

    Examples:
        >>> from pyhealth.tasks import ICUOutcomePredictionMIMIC3
        >>> task = ICUOutcomePredictionMIMIC3(outcome="mortality")
        >>> sorted(task.input_schema)
        ['categorical', 'continuous', 'mask']
        >>> task.output_schema
        {'label': 'binary'}
        >>> task.feature_dims()
        {'continuous': 12, 'categorical': 47, 'mask': 17}
        >>> from pyhealth.datasets import MIMIC3ICUDataset  # doctest: +SKIP
        >>> dataset = MIMIC3ICUDataset(root="/path/to/mimic-iii/1.4")  # doctest: +SKIP
        >>> samples = dataset.set_task(task)  # doctest: +SKIP
    """

    task_name: str = "ICUOutcomePredictionMIMIC3"
    output_schema: ClassVar[dict[str, str]] = {"label": "binary"}

    OUTCOMES: ClassVar[tuple[str, ...]] = _OUTCOMES
    VARIABLES: ClassVar[tuple[str, ...]] = BENCHMARK_VARIABLES

    def __init__(
        self,
        outcome: str = "mortality",
        window_hours: int = 48,
        variables: Sequence[str] | None = None,
        time_feature: str | None = None,
        time_encoding_dim: int = 24,
        metavision_only: bool | None = None,
        exclude_early_onset: bool = True,
        min_age: float = 18.0,
        exclude_transfers: bool = True,
        single_icu_stay: bool = True,
    ) -> None:
        super().__init__()
        outcome = str(outcome).lower()
        if outcome not in _OUTCOMES:
            raise ValueError(f"outcome must be one of {_OUTCOMES}, got {outcome!r}.")
        if int(window_hours) != window_hours or window_hours < 1:
            raise ValueError(
                f"window_hours must be a positive integer, got {window_hours!r}."
            )
        variables = tuple(BENCHMARK_VARIABLES if variables is None else variables)
        unknown = [v for v in variables if v not in BENCHMARK_VARIABLES]
        if unknown or not variables:
            raise ValueError(
                f"variables must be a non-empty subset of BENCHMARK_VARIABLES; "
                f"unknown: {unknown}."
            )
        if len(set(variables)) != len(variables):
            raise ValueError(f"variables has duplicates: {variables}.")
        if time_feature not in _TIME_FEATURES:
            raise ValueError(
                f"time_feature must be one of {_TIME_FEATURES}, got {time_feature!r}."
            )
        if time_encoding_dim <= 0 or time_encoding_dim % 2 != 0:
            raise ValueError(
                f"time_encoding_dim must be a positive even number, "
                f"got {time_encoding_dim}."
            )
        if min_age < 0:
            raise ValueError(f"min_age must be non-negative, got {min_age}.")

        self.outcome = outcome
        self.window_hours = int(window_hours)
        # Keep the benchmark's channel order whatever order was given.
        self.variables = tuple(v for v in BENCHMARK_VARIABLES if v in variables)
        self.time_feature = time_feature
        self.time_encoding_dim = int(time_encoding_dim)
        self.metavision_only = (
            outcome in ("arf", "shock") if metavision_only is None
            else bool(metavision_only)
        )
        self.exclude_early_onset = bool(exclude_early_onset)
        self.min_age = float(min_age)
        self.exclude_transfers = bool(exclude_transfers)
        self.single_icu_stay = bool(single_icu_stay)
        self.input_schema = self._input_schema()

    # ------------------------------------------------------------------
    # Schema helpers
    # ------------------------------------------------------------------
    @property
    def continuous_variables(self) -> tuple[str, ...]:
        """The selected continuous variables, in column order."""
        return tuple(v for v in self.variables if v not in CATEGORICAL_VALUES)

    @property
    def categorical_variables(self) -> tuple[str, ...]:
        """The selected categorical variables, in one-hot block order."""
        return tuple(v for v in self.variables if v in CATEGORICAL_VALUES)

    def feature_dims(self) -> dict[str, int]:
        """Width of each input field, in schema order.

        Returns:
            dict[str, int]: Field name to the size of its last axis.

        Examples:
            >>> ICUOutcomePredictionMIMIC3(time_feature="sinusoidal").feature_dims()
            {'continuous': 12, 'categorical': 47, 'mask': 17, 'time': 24}
        """
        dims: dict[str, int] = {}
        if self.continuous_variables:
            dims["continuous"] = len(self.continuous_variables)
        if self.categorical_variables:
            dims["categorical"] = sum(
                len(CATEGORICAL_VALUES[v]) for v in self.categorical_variables
            )
        dims["mask"] = len(self.variables)
        if self.time_feature == "relative":
            dims["time"] = 1
        elif self.time_feature == "sinusoidal":
            dims["time"] = self.time_encoding_dim
        return dims

    def feature_names(self) -> dict[str, list[str]]:
        """Column names of each input field.

        Returns:
            dict[str, list[str]]: Field name to the names of its columns.

        Examples:
            >>> names = ICUOutcomePredictionMIMIC3().feature_names()
            >>> names["categorical"][0]
            'Capillary refill rate->0.0'
        """
        names: dict[str, list[str]] = {}
        if self.continuous_variables:
            names["continuous"] = list(self.continuous_variables)
        if self.categorical_variables:
            names["categorical"] = [
                f"{v}->{c}"
                for v in self.categorical_variables
                for c in CATEGORICAL_VALUES[v]
            ]
        names["mask"] = [f"mask->{v}" for v in self.variables]
        if self.time_feature == "relative":
            names["time"] = ["t/T"]
        elif self.time_feature == "sinusoidal":
            names["time"] = [f"te_{i}" for i in range(self.time_encoding_dim)]
        return names

    def _input_schema(self) -> dict[str, Any]:
        """The input fields and processors for the chosen options."""
        schema: dict[str, Any] = {}
        if self.continuous_variables:
            # Standardized with statistics fitted on the training split (use
            # set_task(task, split=...)), as the benchmark's normalizer.
            schema["continuous"] = ("tensor", {"normalization": "zscore"})
        if self.categorical_variables:
            schema["categorical"] = "tensor"
        schema["mask"] = "tensor"
        if self.time_feature is not None:
            schema["time"] = "tensor"
        return schema

    @classmethod
    def required_itemids(
        cls,
        outcome: str | None = None,
        variables: Sequence[str] | None = None,
    ) -> dict[str, frozenset[int]]:
        """The ITEMIDs the task reads, by table.

        :class:`~pyhealth.datasets.MIMIC3ICUDataset` uses them to load only
        these rows of the large event tables.

        Args:
            outcome: Limit the outcome items to one outcome; ``None`` includes
                the items of every outcome.
            variables: Input variables; defaults to all 17.

        Returns:
            dict[str, frozenset[int]]: Table name to its ITEMIDs.

        Examples:
            >>> ids = ICUOutcomePredictionMIMIC3.required_itemids()
            >>> sorted(ids)
            ['chartevents', 'inputevents_mv', 'labevents', 'procedureevents_mv']
            >>> 220339 in ids["chartevents"]
            True
        """
        variables = BENCHMARK_VARIABLES if variables is None else tuple(variables)
        itemids: dict[str, set] = {table: set() for table in _MEASUREMENT_TABLES}
        for variable in variables:
            for table, ids in VARIABLE_ITEMIDS[variable].items():
                itemids[table].update(ids)
        if outcome in (None, "arf"):
            itemids["chartevents"].update(PEEP_ITEMIDS)
            itemids.setdefault("procedureevents_mv", set()).update(
                VENTILATION_ITEMIDS
            )
        if outcome in (None, "shock"):
            itemids.setdefault("inputevents_mv", set()).update(VASOPRESSOR_ITEMIDS)
        return {table: frozenset(ids) for table, ids in itemids.items() if ids}

    def required_tables(self) -> tuple[str, ...]:
        """The dataset tables this task needs.

        Returns:
            tuple[str, ...]: Table names.

        Examples:
            >>> ICUOutcomePredictionMIMIC3(outcome="shock").required_tables()
            ('patients', 'admissions', 'icustays', 'chartevents', 'labevents', \
'inputevents_mv')
        """
        tables = ["patients", "admissions", "icustays", *_MEASUREMENT_TABLES]
        if self.outcome == "arf":
            tables.append("procedureevents_mv")
        elif self.outcome == "shock":
            tables.append("inputevents_mv")
        return tuple(tables)

    # ------------------------------------------------------------------
    # BaseTask API
    # ------------------------------------------------------------------
    def pre_filter(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Checks the required tables and drops event rows the task never reads.

        Args:
            df: The dataset's global event frame.

        Returns:
            pl.LazyFrame: The frame with only the ``chartevents``,
            ``labevents``, ``inputevents_mv`` and ``procedureevents_mv`` rows
            whose ITEMID the task reads (none of an event table the outcome
            does not use); other tables are kept whole.

        Raises:
            ValueError: If a required table is not loaded.
        """
        columns = df.collect_schema().names()
        missing = [
            table
            for table in self.required_tables()
            if not any(column.startswith(f"{table}/") for column in columns)
        ]
        if missing:
            raise ValueError(
                f"{self.task_name}(outcome={self.outcome!r}) requires the MIMIC-III "
                f"tables {missing}; add them to the dataset's `tables`."
            )
        itemids = self.required_itemids(self.outcome, self.variables)
        # Rows of the event tables are kept only for the ITEMIDs read; event
        # tables the outcome does not need are dropped; other tables are kept.
        keep = ~pl.col("event_type").is_in(list(_EVENT_TABLES))
        for table, ids in itemids.items():
            column = f"{table}/itemid"
            if column not in columns:
                continue
            keep = keep | (
                (pl.col("event_type") == table)
                & pl.col(column).cast(pl.String).is_in([str(i) for i in sorted(ids)])
            )
        return df.filter(keep)

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Builds the samples of one patient.

        Args:
            patient: A :class:`~pyhealth.data.Patient` with the required tables.

        Returns:
            list[dict[str, Any]]: One sample per eligible ICU stay, with
            ``patient_id``, ``visit_id`` (HADM_ID), ``icustay_id``, the input
            fields of :attr:`input_schema` (float32 arrays) and ``label``.
        """
        stays = self._eligible_stays(patient)
        if not stays:
            return []
        onset_events = (
            None if self.outcome == "mortality" else self._outcome_events(patient)
        )
        measurements = None
        samples = []
        for stay in stays:
            if self.outcome == "mortality":
                label = self._mortality(patient, stay)
            else:
                label = self._onset_label(onset_events, stay)
            if label is None:
                continue
            if measurements is None:
                measurements = self._measurements(patient)
            features = self._discretize(measurements, stay["intime"])
            if features is None:  # nothing measured in the window
                continue
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "visit_id": str(stay["hadm_id"]),
                    "icustay_id": str(stay["icustay_id"]),
                    **features,
                    "label": label,
                }
            )
        return samples

    # ------------------------------------------------------------------
    # Cohort and labels
    # ------------------------------------------------------------------
    def _eligible_stays(self, patient: Any) -> list[dict[str, Any]]:
        """ICU stays that pass cohort rules 1-4 and the MetaVision rule."""
        icu = patient.get_events(event_type="icustays", return_df=True)
        if icu.height == 0:
            return []

        def column(name: str) -> pl.Expr:
            """An ``icustays`` column as a string; null if the table lacks it."""
            full = f"icustays/{name}"
            if full in icu.columns:
                return pl.col(full).cast(pl.String).alias(name)
            return pl.lit(None, dtype=pl.String).alias(name)

        stays = icu.select(
            column("icustay_id"),
            column("hadm_id"),
            pl.col("timestamp").alias("intime"),
            column("outtime"),
            column("dbsource"),
            column("first_careunit"),
            column("last_careunit"),
            column("first_wardid"),
            column("last_wardid"),
        ).to_dicts()
        has_wards = "icustays/first_wardid" in icu.columns

        def same(first: str | None, last: str | None) -> bool:
            """Whether a stay starts and ends in the same unit or ward."""
            return first is not None and first == last

        if self.exclude_transfers:
            stays = [
                s
                for s in stays
                if same(s["first_careunit"], s["last_careunit"])
                and (not has_wards or same(s["first_wardid"], s["last_wardid"]))
            ]
        if self.single_icu_stay:
            # Counted after removing transfers, as in the benchmark.
            counts: dict[Any, int] = {}
            for s in stays:
                counts[s["hadm_id"]] = counts.get(s["hadm_id"], 0) + 1
            stays = [s for s in stays if counts[s["hadm_id"]] == 1]

        patients = patient.get_events(event_type="patients", return_df=True)
        dob = _parse_datetime(_first(patients, "patients/dob"))
        if dob is None:
            return []
        eligible = []
        for s in stays:
            intime = s["intime"]
            outtime = _parse_datetime(s["outtime"])
            if intime is None or outtime is None or s["hadm_id"] is None:
                continue
            age = (intime - dob).total_seconds() / (3600 * 24 * 365)
            if age < self.min_age:
                continue
            los_hours = (outtime - intime).total_seconds() / 3600
            if los_hours < self.window_hours - _EPS:
                continue
            if self.metavision_only and str(s["dbsource"]).lower() != "metavision":
                continue
            eligible.append({**s, "outtime": outtime})
        return eligible

    def _mortality(self, patient: Any, stay: dict[str, Any]) -> int | None:
        """In-hospital mortality of the stay's admission (benchmark rule)."""
        admissions = patient.get_events(event_type="admissions", return_df=True)
        if admissions.height == 0 or "admissions/hadm_id" not in admissions.columns:
            return None
        admission = admissions.filter(
            pl.col("admissions/hadm_id").cast(pl.String) == str(stay["hadm_id"])
        )
        admittime = _first(admission, "timestamp")
        dischtime = _parse_datetime(_first(admission, "admissions/dischtime"))
        if admittime is None or dischtime is None:
            return None
        deathtime = _parse_datetime(_first(admission, "admissions/deathtime"))
        patients = patient.get_events(event_type="patients", return_df=True)
        dod = _parse_datetime(_first(patients, "patients/dod"))

        def within(moment: datetime | None) -> bool:
            """Whether ``moment`` falls inside the admission."""
            return moment is not None and admittime <= moment <= dischtime

        return int(within(dod) or within(deathtime))

    def _outcome_events(self, patient: Any) -> pl.DataFrame:
        """The patient's ARF or shock events: ``icustay_id`` and ``timestamp``."""
        if self.outcome == "arf":
            sources = [
                ("chartevents", PEEP_ITEMIDS),
                ("procedureevents_mv", VENTILATION_ITEMIDS),
            ]
        else:
            sources = [("inputevents_mv", VASOPRESSOR_ITEMIDS)]
        frames = []
        for table, itemids in sources:
            events = patient.get_events(event_type=table, return_df=True)
            if events.height == 0 or f"{table}/itemid" not in events.columns:
                continue
            keep = pl.col(f"{table}/itemid").cast(pl.String).is_in(
                [str(i) for i in itemids]
            )
            if table == "chartevents" and "chartevents/error" in events.columns:
                # Charted values marked as errors (ERROR = 1) do not count.
                error = pl.col("chartevents/error").cast(pl.String).fill_null("0")
                keep = keep & (error != "1")
            if table == "inputevents_mv":
                keep = keep & _valid_infusion(events.columns)
            frames.append(
                events.filter(keep).select(
                    pl.col(f"{table}/icustay_id").cast(pl.String).alias("icustay_id"),
                    pl.col("timestamp").cast(pl.Datetime("us")),
                )
            )
        if not frames:
            return pl.DataFrame(
                schema={"icustay_id": pl.String, "timestamp": pl.Datetime("us")}
            )
        return pl.concat(frames)

    def _onset_label(
        self, events: pl.DataFrame, stay: dict[str, Any]
    ) -> int | None:
        """ARF/shock label of a stay, or ``None`` if excluded (early onset)."""
        times = events.filter(pl.col("icustay_id") == str(stay["icustay_id"]))
        if times.height == 0:
            return 0
        onset = (times["timestamp"].min() - stay["intime"]).total_seconds() / 3600
        if onset <= self.window_hours:
            return None if self.exclude_early_onset else 1
        return 1

    # ------------------------------------------------------------------
    # Features
    # ------------------------------------------------------------------
    def _measurements(self, patient: Any) -> pl.DataFrame:
        """Cleaned measurements of the selected variables, at any time.

        Returns:
            pl.DataFrame: ``timestamp``, ``channel`` (index into
            :attr:`variables`), ``num`` (continuous value, null for
            categorical variables), ``cat`` (category index, null for
            continuous variables) and ``value`` (raw text, to order ties).
        """
        frames = []
        for table in _MEASUREMENT_TABLES:
            events = patient.get_events(event_type=table, return_df=True)
            if events.height == 0 or f"{table}/itemid" not in events.columns:
                continue
            unit = (
                pl.col(f"{table}/valueuom").cast(pl.String)
                if f"{table}/valueuom" in events.columns
                else pl.lit(None, dtype=pl.String)
            )
            frames.append(
                events.select(
                    pl.col("timestamp").cast(pl.Datetime("us")),
                    pl.lit(table).alias("table"),
                    pl.col(f"{table}/itemid")
                    .cast(pl.String)
                    .str.strip_chars()
                    .cast(pl.Int64, strict=False)
                    .alias("itemid"),
                    pl.col(f"{table}/value")
                    .cast(pl.String)
                    .str.strip_chars()
                    .alias("value"),
                    unit.alias("unit"),
                )
            )
        if not frames:
            return pl.DataFrame(schema=_MEASUREMENT_SCHEMA)
        events = (
            pl.concat(frames, how="vertical_relaxed")
            .filter(pl.col("value").is_not_null() & (pl.col("value") != ""))
            .join(_item_table(self.variables), on=["table", "itemid"], how="inner")
        )
        return _clean_values(events, _category_table(self.variables))

    def _discretize(
        self, measurements: pl.DataFrame, intime: datetime
    ) -> dict[str, np.ndarray] | None:
        """Hourly benchmark representation of one stay's first hours.

        Args:
            measurements: Output of :meth:`_measurements`.
            intime: ICU admission time.

        Returns:
            dict[str, np.ndarray] | None: The input fields, or ``None`` if
            no variable is measured in the window.
        """
        window = self.window_hours
        if measurements.height == 0:
            return None
        hours = _hours_since(measurements["timestamp"], intime)
        in_window = (hours > -_EPS) & (hours < window + _EPS)
        if not in_window.any():
            return None
        frame = measurements.filter(pl.Series(in_window)).with_columns(
            hours=pl.Series(hours[in_window])
        )
        bins = np.clip(np.trunc(frame["hours"].to_numpy() - _EPS), 0, window - 1)
        frame = frame.with_columns(bin=pl.Series(bins.astype(np.int64)))
        # Last measurement per (bin, channel); simultaneous values are ordered
        # by value, as in the benchmark (the largest is kept).
        last = (
            frame.sort(["hours", "num", "value"], nulls_last=False)
            .group_by(["bin", "channel"], maintain_order=True)
            .last()
        )

        is_categorical = np.array(
            [v in CATEGORICAL_VALUES for v in self.variables], dtype=bool
        )
        observed = np.full((window, len(self.variables)), np.nan)
        channels = last["channel"].to_numpy()
        values = np.where(
            is_categorical[channels],
            last["cat"].fill_null(-1).to_numpy().astype(np.float64),
            last["num"].to_numpy(),
        )
        observed[last["bin"].to_numpy(), channels] = values
        mask = (~np.isnan(observed)).astype(np.float32)
        normal = np.array([self._normal_code(v) for v in self.variables])
        filled = _forward_fill(observed, normal)

        features: dict[str, np.ndarray] = {}
        if not is_categorical.all():
            features["continuous"] = filled[:, ~is_categorical].astype(np.float32)
        if is_categorical.any():
            blocks = []
            for i in np.flatnonzero(is_categorical):
                n_categories = len(CATEGORICAL_VALUES[self.variables[i]])
                block = np.zeros((window, n_categories), dtype=np.float32)
                block[np.arange(window), filled[:, i].astype(np.int64)] = 1.0
                blocks.append(block)
            features["categorical"] = np.concatenate(blocks, axis=1)
        features["mask"] = mask
        if self.time_feature == "relative":
            features["time"] = (
                np.arange(window, dtype=np.float32)[:, None] / np.float32(window)
            )
        elif self.time_feature == "sinusoidal":
            features["time"] = sinusoidal_time_encoding(window, self.time_encoding_dim)
        return features

    @staticmethod
    def _normal_code(variable: str) -> float:
        """Normal value of a variable (its category index if categorical)."""
        normal = NORMAL_VALUES[variable]
        if variable in CATEGORICAL_VALUES:
            return float(CATEGORICAL_VALUES[variable].index(normal))
        return float(normal)


def _forward_fill(values: np.ndarray, initial: np.ndarray) -> np.ndarray:
    """Carries each column's last non-NaN value forward.

    Rows before a column's first value get ``initial`` for that column.

    Args:
        values: Array of shape ``(T, C)`` with NaN where missing.
        initial: Array of shape ``(C,)``.

    Returns:
        np.ndarray: Array of shape ``(T, C)`` without NaN.
    """
    steps, columns = values.shape
    present = ~np.isnan(values)
    index = np.where(present, np.arange(steps)[:, None], -1)
    np.maximum.accumulate(index, axis=0, out=index)
    filled = np.where(
        index >= 0,
        values[np.clip(index, 0, None), np.arange(columns)],
        initial[None, :],
    )
    return filled


# ITEMIDs of the 17 variables and of every outcome, by table.
BENCHMARK_ITEMIDS: Mapping[str, frozenset[int]] = MappingProxyType(
    ICUOutcomePredictionMIMIC3.required_itemids()
)
