"""YAIB benchmark tasks for MIMIC-III.

Re-implements the MIMIC-III cohorts of YAIB (Yet Another ICU Benchmark,
van de Water et al., ICLR 2024, https://github.com/rvandewater/YAIB) on top of
the PyHealth task API. YAIB builds its cohorts with the ``ricu`` R package
(https://github.com/eth-mds/ricu) and the YAIB-cohorts scripts
(https://github.com/rvandewater/YAIB-cohorts); the item IDs, unit conversions,
plausibility bounds and exclusion rules below are ported from those sources.

All tasks share the YAIB feature set: 4 static variables (age, sex, height,
weight) and 48 dynamic variables binned hourly from ICU admission.

MIMIC-III charts ICU data in two systems, CareVue (2001-2008) and MetaVision
(2008-2012), with different item IDs; as in ricu, each feature combines the
items of both.
"""

from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any, ClassVar, NamedTuple

import numpy as np
import polars as pl

from ..processors import Records
from .base_task import BaseTask


class _Item(NamedTuple):
    """Rows of one MIMIC-III table that feed a feature (a ricu concept item).

    ``scale``/``offset`` convert a value as ``value * scale + offset``, applied
    only to rows whose unit matches ``unit_regex`` (case-insensitive).
    """

    table: str
    itemids: tuple[int, ...]
    unit_regex: str | None = None
    scale: float = 1.0
    offset: float = 0.0


def _lab(*itemids: int, **kwargs: Any) -> _Item:
    return _Item("labevents", itemids, **kwargs)


def _chart(*itemids: int, **kwargs: Any) -> _Item:
    return _Item("chartevents", itemids, **kwargs)


# feature: (min, max, items). Out-of-range values are dropped, as in ricu.
_DYNAMIC_FEATURES: dict[str, tuple[float | None, float | None, list[_Item]]] = {
    "alb": (0, 6, [_lab(50862)]),
    "alp": (0, None, [_lab(50863)]),
    "alt": (0, None, [_lab(50861)]),
    "ast": (0, None, [_lab(50878)]),
    "be": (-25, 25, [_lab(50802)]),
    "bicar": (5, 50, [_lab(50882)]),
    "bili": (0, 100, [_lab(50885)]),
    "bili_dir": (0, 50, [_lab(50883)]),
    "bnd": (None, None, [_lab(51144)]),
    "bun": (0, 200, [_lab(51006)]),
    "ca": (4, 20, [_lab(50893)]),
    "cai": (0.5, 2, [_lab(50808)]),
    "ck": (0, None, [_lab(50910)]),
    "ckmb": (0, None, [_lab(50911)]),
    "cl": (80, 130, [_lab(50902)]),
    "crea": (0, 15, [_lab(50912)]),
    "crp": (0, None, [_lab(50889, unit_regex="mg/dl", scale=10.0)]),
    "dbp": (0, 200, [_chart(8368, 8441, 8555, 220051, 220180)]),
    "fgn": (0, 1500, [_lab(51214)]),
    "fio2": (21, 100, [_chart(3420, 223835), _lab(50816)]),
    "glu": (0, 1000, [_lab(50809, 50931)]),
    "hgb": (4, 18, [_lab(51222)]),
    "hr": (0, 300, [_chart(211, 220045)]),
    "inr_pt": (None, None, [_lab(51237)]),
    "k": (0, 10, [_lab(50971)]),
    "lact": (0, 50, [_lab(50813)]),
    "lymph": (0, 100, [_lab(51244)]),
    "map": (0, 250, [_chart(52, 443, 456, 6072, 220052, 220181, 225312)]),
    "mch": (0, None, [_lab(51248)]),
    "mchc": (20, 50, [_lab(51249)]),
    "mcv": (50, 150, [_lab(51250)]),
    "methb": (0, 100, [_lab(50814)]),
    "mg": (0.5, 5, [_lab(50960)]),
    "na": (110, 165, [_lab(50983)]),
    "neut": (0, 100, [_lab(51256)]),
    # Deviates from YAIB, see the o2sat note in _YAIBMIMIC3Task.
    "o2sat": (
        50,
        100,
        [_chart(646, 834, 220277, 226253, 220227), _lab(50817)],
    ),
    "pco2": (10, 150, [_lab(50818)]),
    "ph": (6.8, 8, [_lab(50820)]),
    "phos": (0, 40, [_lab(50970)]),
    "plt": (5, 1200, [_lab(51265)]),
    "po2": (40, 600, [_lab(50821)]),
    "ptt": (0, None, [_lab(51275)]),
    "resp": (0, 120, [_chart(618, 619, 220210, 224688, 224689, 224690)]),
    "sbp": (0, 300, [_chart(51, 455, 6701, 220050, 220179)]),
    "temp": (
        32,
        42,
        [
            _chart(676, 677, 223762),
            _chart(
                678, 679, 223761, 224027,
                unit_regex="f", scale=5 / 9, offset=-160 / 9,
            ),
        ],
    ),
    "tnt": (0, None, [_lab(51003)]),
    "urine": (
        0,
        2000,
        [
            _Item(
                "outputevents",
                (40055, 40056, 40057, 40065, 40069, 40085, 40086, 40094,
                 40096, 40405, 40428, 40473, 40715, 43175, 226557, 226558,
                 226559, 226560, 226561, 226563, 226564, 226565, 226566,
                 226567, 226584, 227510),
            )
        ],
    ),
    "wbc": (0, None, [_lab(51301)]),
}

_STATIC_FEATURES = ("age", "sex", "height", "weight")

# Chart-based static features, aggregated by median over the whole stay.
_STATIC_CHART_FEATURES: dict[str, tuple[float | None, float | None, list[_Item]]] = {
    "height": (
        10,
        230,
        [
            _chart(
                920, 1394, 3485, 4187, 4188, 3486, 226707,
                unit_regex="^in", scale=2.54,
            )
        ],
    ),
    "weight": (1, 500, [_chart(762, 4183, 226512)]),
}

# Features summed (instead of median-aggregated) within an hourly bin.
_SUM_FEATURES = ("urine",)

# Value column per measurement table.
_VALUE_COLUMNS = {
    "labevents": "valuenum",
    "chartevents": "valuenum",
    "outputevents": "value",
}
_UNIT_COLUMNS = {
    "labevents": "valueuom",
    "chartevents": "valueuom",
    "outputevents": "valueuom",
}

_MEASUREMENT_SCHEMA = {
    "stay_id": pl.Int64,
    "hour": pl.Int64,
    "feature": pl.Int64,
    "value": pl.Float64,
    "is_sum": pl.Boolean,
}

_TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


def _item_lookup(
    features: dict[str, tuple[float | None, float | None, list[_Item]]],
) -> pl.DataFrame:
    """Flattens feature definitions into one row per (table, itemid)."""
    rows = []
    for index, (name, (lower, upper, items)) in enumerate(features.items()):
        for item in items:
            for itemid in item.itemids:
                rows.append(
                    {
                        "table": item.table,
                        "itemid": itemid,
                        "feature": index,
                        "unit_regex": (
                            None if item.unit_regex is None
                            else "(?i)" + item.unit_regex
                        ),
                        "scale": item.scale,
                        "offset": item.offset,
                        "lower": None if lower is None else float(lower),
                        "upper": None if upper is None else float(upper),
                        "is_sum": name in _SUM_FEATURES,
                    }
                )
    return pl.DataFrame(
        rows,
        schema={
            "table": pl.String,
            "itemid": pl.Int64,
            "feature": pl.Int64,
            "unit_regex": pl.String,
            "scale": pl.Float64,
            "offset": pl.Float64,
            "lower": pl.Float64,
            "upper": pl.Float64,
            "is_sum": pl.Boolean,
        },
    )


def _parse_time(column: str) -> pl.Expr:
    return pl.col(column).str.strptime(pl.Datetime("ms"), _TIME_FORMAT, strict=False)


def _hours_since(start: str) -> pl.Expr:
    """Whole hours from ``start`` to the event timestamp, floored as in ricu."""
    return (
        (pl.col("timestamp") - pl.col(start)).dt.total_seconds() / 3600
    ).floor().cast(pl.Int64)


def _longest_false_run(values: np.ndarray) -> int:
    longest = current = 0
    for value in values:
        current = 0 if value else current + 1
        longest = max(longest, current)
    return longest


class _YAIBMIMIC3Task(BaseTask):
    """Shared YAIB base cohort and feature extraction for MIMIC-III.

    Base cohort (YAIB-cohorts ``base_cohort.R``), applied per ICU stay:

    1. ICU length of stay is negative or missing.
    2. ICU length of stay is shorter than 6 hours.
    3. Fewer than 4 hourly bins with any dynamic measurement (stays with no
       measurement at all are not removed by this rule, matching YAIB).
    4. A gap of more than 12 consecutive hourly bins without any dynamic
       measurement within the first 7 days of the stay.
    5. Age below 18.

    Age is computed, as in ricu, from the date of birth at ICU admission
    (in whole hours, over 365-day years) and capped at 90; MIMIC-III shifts
    the date of birth of patients older than 89 by about 300 years, so they
    get 90.

    Dynamic features are binned at ``floor(hours since ICU admission)``.
    Laboratory events carry only a hospital admission ID and are attributed to
    the first ICU stay of that admission whose discharge is not before the
    measurement (or the last stay, for measurements after all stays), which is
    how ricu maps admission-level data onto ICU stays. Samples are keyed by
    ``stay_id``, the MIMIC-III ``icustay_id``.

    Each sample holds ``dynamic``, a ``jagged`` series of the hourly
    bins (``{"time": [0, 1, ..., T], "values": [T + 1, 48]}``, time in hours
    since ICU admission, ``NaN`` for bins without measurement), and
    ``static``, a ``jagged`` field with a ``single`` level, the stay's
    one record (``{"values": [[age, sex, height, weight]]}``, sex
    encoded as 1 for male and 0 for female, ``NaN`` when
    unavailable). Per-hour labels are
    ``timeseries_*`` labels on the same hours (``{"time": [...], "values":
    [...]}``), so a model predicts at hour ``h`` from the bins up to ``h``.
    They declare ``timeline=["dynamic"]``: ``dynamic`` is on the label's
    timeline, and ``static`` holds for every hour.
    Missing values are left to the processors, which apply YAIB's
    preprocessing: the dynamic features are forward-filled, with values
    before the first measurement set to the training mean (0 once
    standardized), standardized, and get a missing-value mask; the static
    features get a missing-value mask, are standardized and set to the
    training mean (0 once standardized) where missing.
    The statistics are learned when the processors are fitted, so use
    ``set_task(task, split=...)`` to learn them on the training patients
    only. Unlike YAIB, which label-encodes sex as a category, sex is
    standardized like the other static features.

    Training needs a model that reads the ``jagged`` input and the
    per-hour label records, such as :class:`~pyhealth.models.RNN_V2`;
    :class:`~pyhealth.models.RNN` and :class:`~pyhealth.models.MultimodalRNN`
    do not.

    Note on ``o2sat`` (deliberate deviation from YAIB, as in
    :class:`~pyhealth.tasks.YAIBMortalityMIMIC4`): YAIB pins ricu 0.6.0,
    whose MIMIC-III definition of ``o2sat`` lists the blood gas item 50817
    under ``chartevents``. 50817 is a ``labevents`` item, so that entry never
    matches and arterial oxygen saturation is silently dropped; the charted
    arterial saturations (834 in CareVue, 220227 in MetaVision) are missing
    as well. ricu's ``o2sat`` for other databases (eICU, AUMCdb) already
    combined pulse oximetry with arterial saturation, so the omission is a
    bug that YAIB inherits rather than a design choice. ricu fixed it in
    July 2024 (commit 0624af5), adding 834 and 50817 from ``labevents`` for
    MIMIC-III and 220227 for MIMIC-IV; 220227 is the same MetaVision item in
    MIMIC-III, so this task adds it too. The items are 646, 834, 220277,
    226253 and 220227 from ``chartevents`` plus 50817 from ``labevents``.
    With ricu 0.6.0's definition instead, the cohort, labels and all
    features of all five tasks were verified to match YAIB-cohorts exactly
    on the MIMIC-III demo.
    Both ricu versions also include 226253 ("SpO2 Desat Limit"), which is a
    monitor alarm threshold rather than a measurement; it is kept for
    consistency with ricu.

    Requires the ``labevents``, ``chartevents`` and ``outputevents`` tables.
    """

    # The views of the task: each is one input schema over the same samples.
    # Every view applies YAIB's preprocessing where it imputes or scales:
    # forward fill, then the training mean (0 once standardized) before the
    # first measurement, then 0 for a feature never seen in training;
    # standardization; and missing-value indicators. To change a setting for
    # one run, pass ``view_overrides`` when creating the task.
    views: ClassVar[dict[str, dict[str, Any]]] = {
        # Record structures, read by RNN_V2 (also for the per-hour labels).
        "jagged": {
            "dynamic": (
                "jagged",
                {
                    "levels": [
                        {
                            "ordering": "series",
                            "values": [len(_DYNAMIC_FEATURES)],
                            "impute": [
                                {"method": "forward_fill"},
                                {"method": "mean", "by_dims": ()},  # per feature
                                {"method": "zero"},
                            ],
                            "normalize": {"method": "zscore"},
                            "missing_indicator": True,
                        }
                    ]
                },
            ),
            "static": (
                "jagged",
                {
                    "levels": [
                        {
                            "ordering": "single",
                            "values": [len(_STATIC_FEATURES)],
                            "impute": [
                                {"method": "mean", "by_dims": ()},  # per feature
                                {"method": "zero"},
                            ],
                            "normalize": {"method": "zscore"},
                            "missing_indicator": True,
                        }
                    ]
                },
            ),
        },
        # Padded tensors with an explicit step mask, read by the sequence
        # models built on EmbeddingModel (RNN, Transformer, RETAIN, ...). The
        # values equal those of "jagged".
        "dense": {
            "dynamic": (
                "dense_series",
                {"forward_fill": True, "normalize": True, "missing_indicator": True},
            ),
            "static": (
                "dense_static",
                {"normalize": True, "missing_indicator": True},
            ),
        },
        # One coded event per measured value, nothing imputed or scaled, read
        # by the EHR foundation models. Codes default to "YAIB/<feature>";
        # set "codes" to the ones a pretrained vocabulary uses.
        "events": {
            "dynamic": (
                "event_stream",
                {"names": list(_DYNAMIC_FEATURES), "codes": {}, "units": {}},
            ),
            "static": (
                "event_birth",
                {"age_index": _STATIC_FEATURES.index("age")},
            ),
        },
        # One fixed-width vector per stay, read by models that need fixed
        # columns (gradient-boosted trees, random forests): each feature's
        # last, mean, minimum and maximum over the window, from the values of
        # "jagged", and the fraction of hours it was measured.
        "tabular": {
            "dynamic": (
                "tabular_series",
                {"forward_fill": True, "normalize": True},
            ),
            "static": (
                "dense_static",
                {"normalize": True, "missing_indicator": True},
            ),
        },
    }
    default_view: ClassVar[str] = "jagged"

    DYNAMIC_FEATURES: ClassVar[list[str]] = list(_DYNAMIC_FEATURES)
    STATIC_FEATURES: ClassVar[list[str]] = list(_STATIC_FEATURES)

    _DYNAMIC_ITEMS: ClassVar[pl.DataFrame] = _item_lookup(_DYNAMIC_FEATURES)
    _STATIC_ITEMS: ClassVar[pl.DataFrame] = _item_lookup(_STATIC_CHART_FEATURES)
    # Item IDs a task needs beyond the features, by table.
    _EXTRA_ITEMIDS: ClassVar[dict[str, tuple[int, ...]]] = {}
    # Tables a task needs beyond the measurement tables.
    _EXTRA_TABLES: ClassVar[tuple[str, ...]] = ()

    ICU_WARDS: ClassVar[tuple[str, ...]] = (
        "CCU",
        "CSRU",
        "MICU",
        "NICU",
        "SICU",
        "TSICU",
    )

    def pre_filter(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Drops measurement rows whose item ID is not used by the task."""
        columns = df.collect_schema().names()
        missing = [
            table
            for table in (*_VALUE_COLUMNS, *self._EXTRA_TABLES)
            if not any(column.startswith(f"{table}/") for column in columns)
        ]
        if missing:
            raise ValueError(
                f"{self.task_name} requires the MIMIC-III tables {missing}; "
                "add them to the dataset's `tables`."
            )

        items = pl.concat([self._DYNAMIC_ITEMS, self._STATIC_ITEMS])
        itemids = {
            table: set(items.filter(pl.col("table") == table)["itemid"].to_list())
            for table in _VALUE_COLUMNS
        }
        for table, extra in self._EXTRA_ITEMIDS.items():
            itemids.setdefault(table, set()).update(extra)
        keep = ~pl.col("event_type").is_in(list(itemids))
        for table, ids in itemids.items():
            keep = keep | (
                (pl.col("event_type") == table)
                & pl.col(f"{table}/itemid").is_in([str(i) for i in sorted(ids)])
            )
        return df.filter(keep)

    def _stays(self, patient: Any) -> pl.DataFrame:
        stays = patient.get_events(event_type="icustays", return_df=True)
        return (
            stays.select(
                pl.col("icustays/icustay_id").cast(pl.Int64).alias("stay_id"),
                pl.col("icustays/hadm_id").cast(pl.Int64).alias("hadm_id"),
                pl.col("timestamp").alias("intime"),
                _parse_time("icustays/outtime").alias("outtime"),
            )
            .drop_nulls(["intime", "outtime"])
            .sort("intime")
        )

    def _measurements(
        self, patient: Any, stays: pl.DataFrame, items: pl.DataFrame
    ) -> pl.DataFrame:
        """Returns valid measurements as (stay_id, hour, feature, value, is_sum)."""
        frames = []
        for table, value_column in _VALUE_COLUMNS.items():
            table_items = items.filter(pl.col("table") == table)
            if table_items.height == 0:
                continue
            events = patient.get_events(event_type=table, return_df=True)
            if events.height == 0:
                continue
            events = events.select(
                pl.col("timestamp"),
                pl.col(f"{table}/hadm_id").cast(pl.Int64).alias("hadm_id"),
                pl.col(f"{table}/itemid").cast(pl.Int64).alias("itemid"),
                pl.col(f"{table}/{value_column}")
                .cast(pl.Float64, strict=False)
                .alias("value"),
                pl.col(f"{table}/{_UNIT_COLUMNS[table]}").alias("unit"),
                *(
                    [
                        pl.col(f"{table}/icustay_id")
                        .cast(pl.Int64)
                        .alias("stay_id")
                    ]
                    if table != "labevents"
                    else []
                ),
            ).join(table_items, on="itemid", how="inner")

            if table == "labevents":
                events = self._assign_stays(events, stays)
            frames.append(events.drop("hadm_id"))

        if not frames:
            return pl.DataFrame(schema=_MEASUREMENT_SCHEMA)

        converted = pl.col("unit").str.contains(pl.col("unit_regex")).fill_null(False)
        return (
            pl.concat(frames, how="diagonal_relaxed")
            .join(stays.select("stay_id", "intime"), on="stay_id", how="inner")
            .with_columns(
                pl.when(converted)
                .then(pl.col("value") * pl.col("scale") + pl.col("offset"))
                .otherwise(pl.col("value"))
                .alias("value"),
                _hours_since("intime").alias("hour"),
            )
            .filter(
                pl.col("value").is_not_null()
                & pl.col("value").is_not_nan()
                & (pl.col("lower").is_null() | (pl.col("value") >= pl.col("lower")))
                & (pl.col("upper").is_null() | (pl.col("value") <= pl.col("upper")))
            )
            .select(list(_MEASUREMENT_SCHEMA))
        )

    @staticmethod
    def _assign_stays(events: pl.DataFrame, stays: pl.DataFrame) -> pl.DataFrame:
        """Maps admission-level events onto ICU stays (ricu ``upgrade_id``)."""
        by_outtime = stays.select("hadm_id", "stay_id", "outtime").sort("outtime")
        last_stay = (
            by_outtime.group_by("hadm_id")
            .agg(pl.col("stay_id").last().alias("last_stay_id"))
        )
        return (
            events.filter(pl.col("hadm_id").is_not_null())
            .with_columns(pl.col("timestamp").cast(by_outtime.schema["outtime"]))
            .sort("timestamp")
            .join_asof(
                by_outtime,
                left_on="timestamp",
                right_on="outtime",
                by="hadm_id",
                strategy="forward",
                check_sortedness=False,
            )
            .join(last_stay, on="hadm_id", how="inner")
            .with_columns(pl.coalesce("stay_id", "last_stay_id").alias("stay_id"))
            .drop("outtime", "last_stay_id")
        )

    @staticmethod
    def _hourly(measurements: pl.DataFrame) -> pl.DataFrame:
        """Aggregates measurements per (stay_id, hour, feature)."""
        return measurements.group_by("stay_id", "hour", "feature").agg(
            pl.when(pl.col("is_sum").first())
            .then(pl.col("value").sum())
            .otherwise(pl.col("value").median())
            .alias("value")
        )

    @staticmethod
    def _parse_datetime(value: Any) -> datetime | None:
        if isinstance(value, datetime):
            return value
        if not value:
            return None
        try:
            return datetime.strptime(str(value), _TIME_FORMAT)
        except ValueError:
            return None

    @staticmethod
    def _age(dob: datetime | None, intime: datetime) -> float:
        """Age at ICU admission (ricu ``mimic_age``), NaN outside 0..100.

        The date of birth is taken relative to ICU admission in whole hours
        (floored, as ricu loads it hourly), converted to 365-day years and
        capped at 90.
        """
        if dob is None or intime is None:
            return float("nan")
        minutes = (dob - intime).total_seconds() // 60
        age = -(minutes // 60) / 24 / 365
        age = min(age, 90.0)
        return age if 0 <= age <= 100 else float("nan")

    def _static(self, patient: Any, stays: pl.DataFrame) -> dict[int, list[float]]:
        demographics = patient.get_events(event_type="patients")
        dob, sex = None, float("nan")
        if demographics:
            dob = self._parse_datetime(demographics[0].dob)
            sex = {"M": 1.0, "F": 0.0}.get(demographics[0].gender, float("nan"))

        chart = (
            self._measurements(patient, stays, self._STATIC_ITEMS)
            .group_by("stay_id", "feature")
            .agg(pl.col("value").median())
        )
        static = {
            stay_id: [self._age(dob, intime), sex, np.nan, np.nan]
            for stay_id, intime in stays.select("stay_id", "intime").iter_rows()
        }
        for stay_id, feature, value in chart.iter_rows():
            static[stay_id][2 + feature] = value
        return static

    def _base_cohort(
        self, patient: Any, stays: pl.DataFrame
    ) -> tuple[pl.DataFrame, pl.DataFrame, dict[int, list[float]]]:
        """Applies the YAIB base cohort exclusions.

        Args:
            patient: The patient.
            stays: All ICU stays of the patient, from ``_stays``.

        Returns:
            The included stays (with ``los_hours`` and ``end`` = last hourly
            bin), the hourly dynamic features of those stays, and the static
            features per stay.
        """
        stays = stays.with_columns(
            ((pl.col("outtime") - pl.col("intime")).dt.total_seconds() / 3600)
            .alias("los_hours")
        ).with_columns(pl.col("los_hours").floor().cast(pl.Int64).alias("end"))
        static = self._static(patient, stays)
        # Measurements are attributed using all stays, before any exclusion.
        hourly = self._hourly(
            self._measurements(patient, stays, self._DYNAMIC_ITEMS)
        )
        observed = hourly.select("stay_id", "hour").unique()

        keep = []
        for stay_id, los_hours, end in stays.select(
            "stay_id", "los_hours", "end"
        ).iter_rows():
            # Exclusions 1, 2 and 5.
            if end < 0 or los_hours < 6 or static[stay_id][0] < 18:
                continue
            hours = observed.filter(pl.col("stay_id") == stay_id)["hour"].to_numpy()
            # Exclusion 3: counted over all bins, including those outside the stay.
            if 0 < len(hours) < 4:
                continue
            # Exclusion 4: gaps are measured on the first 7 days of the stay.
            grid = np.zeros(min(end, 7 * 24) + 1, dtype=bool)
            in_grid = hours[(hours >= 0) & (hours < len(grid))]
            grid[in_grid] = True
            if _longest_false_run(grid) > 12:
                continue
            keep.append(stay_id)

        stays = stays.filter(pl.col("stay_id").is_in(keep))
        hourly = hourly.filter(pl.col("stay_id").is_in(keep))
        return stays, hourly, {stay_id: static[stay_id] for stay_id in keep}

    def _dynamic(self, hourly: pl.DataFrame, stay_id: int, end: int) -> dict[str, Any]:
        """Builds the series of hourly bins ``0..end``: ``[end + 1, 48]`` values."""
        values = np.full((end + 1, len(self.DYNAMIC_FEATURES)), np.nan)
        rows = hourly.filter(
            (pl.col("stay_id") == stay_id)
            & (pl.col("hour") >= 0)
            & (pl.col("hour") <= end)
        )
        values[rows["hour"].to_numpy(), rows["feature"].to_numpy()] = (
            rows["value"].to_numpy()
        )
        return {"time": [float(hour) for hour in range(end + 1)], "values": values}

    @staticmethod
    def _static_record(values: list[float]) -> Records:
        """The static features as the stay's one record of a ``single`` level."""
        return {"values": [values]}

    @staticmethod
    def _labels(time: list[float], labels: list[float]) -> dict[str, Any]:
        """A per-hour label series on the hours of ``dynamic``."""
        return {"time": time, "values": [[label] for label in labels]}

    def _icu_deaths(self, patient: Any, stays: pl.DataFrame) -> dict[int, datetime]:
        """Returns the ICU death time per ICU stay.

        A hospital death (``hospital_expire_flag``) is attributed to the
        first ICU stay of the admission discharged at or after the time of
        death, or else the last one, and counts as an ICU death unless the
        last ward of that stay before hospital discharge is not one of
        ``icu_wards`` (YAIB ``mimic_death_icu``). As in YAIB, transfers are
        first mapped onto ICU stays the same way, by their time (floored to
        the minute), and the last ward is the ``curr_careunit`` of the
        transfer that the stay's discharge transfer follows. A last ward
        without a care unit (general wards in MIMIC-III) counts as not an
        ICU ward, as in ricu; a stay without a discharge transfer keeps its
        death.
        """
        admissions = patient.get_events(event_type="admissions", return_df=True)
        deaths = (
            admissions.filter(
                pl.col("admissions/hospital_expire_flag").cast(pl.Int64, strict=False)
                == 1
            )
            .select(
                pl.col("admissions/hadm_id").cast(pl.Int64).alias("hadm_id"),
                _parse_time("admissions/deathtime").alias("timestamp"),
            )
            .drop_nulls("timestamp")
        )
        if deaths.height == 0:
            return {}

        transfers = patient.get_events(event_type="transfers", return_df=True)
        transfers = transfers.select(
            pl.col("transfers/hadm_id").cast(pl.Int64).alias("hadm_id"),
            pl.col("timestamp").dt.truncate("1m"),
            pl.col("transfers/eventtype").alias("eventtype"),
            pl.col("transfers/curr_careunit").alias("careunit"),
        ).filter(pl.col("hadm_id").is_not_null())
        transfers = self._assign_stays(transfers.sort("timestamp"), stays).sort(
            "stay_id", "timestamp", maintain_order=True
        )
        icu_wards = list(getattr(self, "icu_wards", self.ICU_WARDS))
        not_icu = (
            transfers.filter(
                pl.col("eventtype").shift(-1).over("stay_id") == "discharge"
            )
            # A missing care unit counts as not an ICU ward, as in ricu's
            # `is_true(ward %in% icu_wards)` (NA is never %in% a set).
            .filter(~pl.col("careunit").is_in(icu_wards).fill_null(False))
            ["stay_id"]
        )

        deaths = self._assign_stays(deaths.sort("timestamp"), stays)
        deaths = deaths.filter(~pl.col("stay_id").is_in(not_icu.to_list()))
        return dict(deaths.select("stay_id", "timestamp").iter_rows())

    def _series(
        self, hourly: pl.DataFrame, stay_id: int, feature: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns the measured hours and values of one feature, by hour.

        Unlike :meth:`_dynamic`, this includes hours outside the stay.
        """
        rows = hourly.filter(
            (pl.col("stay_id") == stay_id)
            & (pl.col("feature") == self.DYNAMIC_FEATURES.index(feature))
        ).sort("hour")
        return rows["hour"].to_numpy(), rows["value"].to_numpy()

    @staticmethod
    def _window_starts(hours: np.ndarray, duration: int) -> np.ndarray:
        """Index of the first row in the window ``(hour - duration, hour]``.

        As ricu's ``slide(..., left_closed = FALSE)`` over measured hours.
        """
        return np.searchsorted(hours, hours - duration, side="right")

    @classmethod
    def _window_min(
        cls, hours: np.ndarray, values: np.ndarray, duration: int
    ) -> np.ndarray:
        starts = cls._window_starts(hours, duration)
        return np.array([values[start : i + 1].min() for i, start in enumerate(starts)])

    @classmethod
    def _window_sum(
        cls, hours: np.ndarray, values: np.ndarray, duration: int
    ) -> np.ndarray:
        cumulative = np.concatenate([[0.0], np.cumsum(values)])
        starts = cls._window_starts(hours, duration)
        return cumulative[np.arange(1, len(values) + 1)] - cumulative[starts]

    @staticmethod
    def _outcome_window(
        onset: int | None, steps: int, before: int, after: int
    ) -> list[float]:
        """Labels 1 for steps ``onset - before`` to ``onset + after``, else 0.

        As YAIB-cohorts ``outcome_window``; an onset outside the ``steps``
        observed steps labels nothing.
        """
        labels = [0.0] * steps
        if onset is not None and 0 <= onset < steps:
            for step in range(max(0, onset - before), min(steps, onset + after + 1)):
                labels[step] = 1.0
        return labels


class YAIBMortalityMIMIC3(_YAIBMIMIC3Task):
    """YAIB ICU mortality prediction after 24 hours on MIMIC-III.

    Works with :class:`~pyhealth.datasets.MIMIC3Dataset`.

    Predicts death in the ICU from the first 24 hours of the stay (hourly bins
    0 to 24 inclusive, as in YAIB). On top of the YAIB base cohort, stays are
    excluded if the patient died within 30 hours of ICU admission or the ICU
    stay is shorter than 30 hours.

    A hospital death (``hospital_expire_flag``) is attributed to the first
    ICU stay of the admission discharged at or after the time of death, or
    else the last one, and counts as an ICU death unless the last ward of
    that stay before hospital discharge (``transfers.curr_careunit``) is not
    an ICU ward, including when its care unit is missing (general wards, as
    in ricu); a stay without a discharge transfer keeps its death.

    Requires the ``labevents``, ``chartevents``, ``outputevents`` and
    ``transfers`` tables.

    Args:
        icu_wards: Care units counted as ICU wards. ricu uses the distinct
            ``icustays.first_careunit`` values of the dataset; the default is
            that set for MIMIC-III 1.4.

    Examples:
        >>> from pyhealth.datasets import MIMIC3Dataset, PatientSplit, SubjectSplit
        >>> from pyhealth.tasks import YAIBMortalityMIMIC3
        >>> dataset = MIMIC3Dataset(
        ...     root="/path/to/mimic-iii/1.4",
        ...     tables=["labevents", "chartevents", "outputevents", "transfers"],
        ... )
        >>> split = SubjectSplit.load_or_draw(
        ...     dataset, "seed0", PatientSplit((0.8, 0.1, 0.1))
        ... )
        >>> train, val, test = dataset.set_task(YAIBMortalityMIMIC3(), split=split)
    """

    task_name: str = "YAIBMortalityMIMIC3"
    output_schema: ClassVar[dict[str, Any]] = {"mortality": "binary"}

    OBSERVATION_HOURS: ClassVar[int] = 24
    MIN_STAY_HOURS: ClassVar[int] = 30
    # ICU death needs the last ward before hospital discharge.
    _EXTRA_TABLES: ClassVar[tuple[str, ...]] = ("transfers",)

    def __init__(
        self, icu_wards: Sequence[str] | None = None, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.icu_wards = list(self.ICU_WARDS if icu_wards is None else icu_wards)

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        all_stays = self._stays(patient)
        if all_stays.height == 0:
            return []
        stays, hourly, static = self._base_cohort(patient, all_stays)
        deaths = self._icu_deaths(patient, all_stays)

        samples = []
        for stay_id, intime, los_hours, end in stays.select(
            "stay_id", "intime", "los_hours", "end"
        ).iter_rows():
            if los_hours < self.MIN_STAY_HOURS:
                continue
            death = deaths.get(stay_id)
            if death is not None and death - intime < timedelta(
                hours=self.MIN_STAY_HOURS
            ):
                continue
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "stay_id": stay_id,
                    "dynamic": self._dynamic(
                        hourly, stay_id, min(end, self.OBSERVATION_HOURS)
                    ),
                    "static": self._static_record(static[stay_id]),
                    "mortality": int(death is not None),
                }
            )
        return samples


class YAIBKidneyFunctionMIMIC3(_YAIBMIMIC3Task):
    """YAIB kidney function prediction on MIMIC-III.

    Works with :class:`~pyhealth.datasets.MIMIC3Dataset`.

    Predicts the median creatinine (mg/dL) on the second day of the ICU stay
    from the first 24 hours (hourly bins 0 to 24 inclusive, as in YAIB). As in
    YAIB, the label is the median of the hourly creatinine bins after hour 24
    up to and including hour 48 (bins 25 to 48), where each bin is itself the
    median of its measurements. On top of the YAIB base cohort, stays are
    excluded if the ICU stay is shorter than 48 hours or has no creatinine in
    that window.

    As in YAIB, the label is min-max scaled to 0..1 on the range of the
    training labels (learned when the processors are fitted, so use
    ``set_task(task, split=...)``; other splits are not clipped). The loss is
    on the scaled label, and predictions and metrics are in mg/dL.

    Requires the ``labevents``, ``chartevents`` and ``outputevents`` tables.

    Examples:
        >>> from pyhealth.datasets import MIMIC3Dataset, PatientSplit, SubjectSplit
        >>> from pyhealth.tasks import YAIBKidneyFunctionMIMIC3
        >>> dataset = MIMIC3Dataset(
        ...     root="/path/to/mimic-iii/1.4",
        ...     tables=["labevents", "chartevents", "outputevents"],
        ... )
        >>> split = SubjectSplit.load_or_draw(
        ...     dataset, "seed0", PatientSplit((0.8, 0.1, 0.1))
        ... )
        >>> train, val, test = dataset.set_task(YAIBKidneyFunctionMIMIC3(), split=split)
    """

    task_name: str = "YAIBKidneyFunctionMIMIC3"
    output_schema: ClassVar[dict[str, Any]] = {
        "creatinine": ("regression", {"normalization": "minmax"})
    }

    OBSERVATION_HOURS: ClassVar[int] = 24
    MIN_STAY_HOURS: ClassVar[int] = 48

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        all_stays = self._stays(patient)
        if all_stays.height == 0:
            return []
        stays, hourly, static = self._base_cohort(patient, all_stays)
        labels = dict(
            hourly.filter(
                (pl.col("feature") == self.DYNAMIC_FEATURES.index("crea"))
                & (pl.col("hour") > self.OBSERVATION_HOURS)
                & (pl.col("hour") <= self.MIN_STAY_HOURS)
            )
            .group_by("stay_id")
            .agg(pl.col("value").median())
            .iter_rows()
        )

        samples = []
        for stay_id, los_hours, end in stays.select(
            "stay_id", "los_hours", "end"
        ).iter_rows():
            if los_hours < self.MIN_STAY_HOURS or stay_id not in labels:
                continue
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "stay_id": stay_id,
                    "dynamic": self._dynamic(
                        hourly, stay_id, min(end, self.OBSERVATION_HOURS)
                    ),
                    "static": self._static_record(static[stay_id]),
                    "creatinine": labels[stay_id],
                }
            )
        return samples


class YAIBLengthOfStayMIMIC3(_YAIBMIMIC3Task):
    """YAIB remaining length of stay prediction on MIMIC-III.

    Works with :class:`~pyhealth.datasets.MIMIC3Dataset`.

    Predicts, at every hour of the ICU stay, the remaining hours until ICU
    discharge, capped at 7 days. As in YAIB, the stay is observed for at most
    7 days (hourly bins 0 to ``min(end, 168)``, where ``end`` is the ICU
    length of stay in whole hours), and the label at hour ``h`` is
    ``min(168, end - h)``. The cohort is the YAIB base cohort without further
    exclusions.

    The label is a per-hour series on the hours of ``dynamic``
    (``timeseries_regression``), so models predict at every hour. As in
    YAIB, it is min-max scaled to 0..1 on the range of all hourly training
    labels (learned when the processors are fitted, so use
    ``set_task(task, split=...)``; other splits are not clipped). The loss is
    on the scaled label, and predictions and metrics are in hours.

    Requires the ``labevents``, ``chartevents`` and ``outputevents`` tables.

    Examples:
        >>> from pyhealth.datasets import MIMIC3Dataset, PatientSplit, SubjectSplit
        >>> from pyhealth.tasks import YAIBLengthOfStayMIMIC3
        >>> dataset = MIMIC3Dataset(
        ...     root="/path/to/mimic-iii/1.4",
        ...     tables=["labevents", "chartevents", "outputevents"],
        ... )
        >>> split = SubjectSplit.load_or_draw(
        ...     dataset, "seed0", PatientSplit((0.8, 0.1, 0.1))
        ... )
        >>> train, val, test = dataset.set_task(YAIBLengthOfStayMIMIC3(), split=split)
    """

    task_name: str = "YAIBLengthOfStayMIMIC3"
    # Per-hour labels need a per-step output: RNN_V2 on jagged, or PerStep on
    # dense, which runs a per-stay model on the hours up to each label (the
    # dense series carries each hour's time for that). Tabular summarizes the
    # whole stay, so it is not offered.
    views: ClassVar[dict[str, dict[str, Any]]] = {
        "jagged": _YAIBMIMIC3Task.views["jagged"],
        "dense": {
            **_YAIBMIMIC3Task.views["dense"],
            "dynamic": (
                "dense_series",
                {**_YAIBMIMIC3Task.views["dense"]["dynamic"][1], "time": True},
            ),
        },
    }
    output_schema: ClassVar[dict[str, Any]] = {
        "los": (
            "timeseries_regression",
            {"normalization": "minmax", "timeline": ["dynamic"]},
        )
    }

    MAX_HOURS: ClassVar[int] = 7 * 24

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        all_stays = self._stays(patient)
        if all_stays.height == 0:
            return []
        stays, hourly, static = self._base_cohort(patient, all_stays)

        samples = []
        for stay_id, end in stays.select("stay_id", "end").iter_rows():
            dynamic = self._dynamic(hourly, stay_id, min(end, self.MAX_HOURS))
            remaining = [
                float(min(self.MAX_HOURS, end - hour))
                for hour in range(len(dynamic["time"]))
            ]
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "stay_id": stay_id,
                    "dynamic": dynamic,
                    "static": self._static_record(static[stay_id]),
                    "los": self._labels(dynamic["time"], remaining),
                }
            )
        return samples


class YAIBAKIMIMIC3(_YAIBMIMIC3Task):
    """YAIB acute kidney injury (AKI) prediction on MIMIC-III.

    Works with :class:`~pyhealth.datasets.MIMIC3Dataset`.

    Predicts, at every hour of the ICU stay, AKI (KDIGO stage 1 or higher)
    within the next 6 hours, following YAIB-cohorts ``aki.R`` and its KDIGO
    callbacks:

    - Creatinine stage, at every hourly creatinine bin (including bins before
      ICU admission), from the minimum over the past 48 hours and 7 days
      (windows ``(t - 48h, t]`` and ``(t - 168h, t]``): stage 3 for at least
      3 times the 7-day minimum, or at least 4 mg/dL with a rise of 0.3 over
      48 hours or 1.5 times the 7-day minimum; stage 2 for 2 times; stage 1
      for a rise of 0.3 over 48 hours or 1.5 times.
    - Urine stage, at every hourly urine bin: the hourly urine output is
      divided by the hours since the previous urine bin plus one (one if
      that exceeds 24), these rates are summed over the past 6, 12 and 24
      hours and divided by the patient's weight. Stage 3 for a 24-hour value
      below 0.3 or a 12-hour value of 0, stage 2 for a 12-hour value below
      0.5, stage 1 for a 6-hour value below 0.5, each only once that many
      hours have passed since ICU admission. As in YAIB, stays without any
      weight are not divided by a weight (YAIB's 75 kg default only applies
      to stays whose weight record is missing a value).

    AKI onset is the first hour with either stage at 1 or higher. On top of
    the YAIB base cohort, stays are excluded if the onset is before hour 6
    of the ICU stay, including onsets before ICU admission (as in
    YAIB-cohorts), or if the baseline creatinine (the running
    minimum up to the first creatinine in the ICU) exceeds 4 mg/dL. The stay
    is observed until 6 hours after the onset, for at most 7 days, and every
    hour from 6 hours before to 6 hours after the onset is labeled 1.

    Requires the ``labevents``, ``chartevents`` and ``outputevents`` tables.

    Examples:
        >>> from pyhealth.datasets import MIMIC3Dataset, PatientSplit, SubjectSplit
        >>> from pyhealth.tasks import YAIBAKIMIMIC3
        >>> dataset = MIMIC3Dataset(
        ...     root="/path/to/mimic-iii/1.4",
        ...     tables=["labevents", "chartevents", "outputevents"],
        ... )
        >>> split = SubjectSplit.load_or_draw(
        ...     dataset, "seed0", PatientSplit((0.8, 0.1, 0.1))
        ... )
        >>> train, val, test = dataset.set_task(YAIBAKIMIMIC3(), split=split)
    """

    task_name: str = "YAIBAKIMIMIC3"
    # Per-hour labels need a per-step output: RNN_V2 on jagged, or PerStep on
    # dense, which runs a per-stay model on the hours up to each label (the
    # dense series carries each hour's time for that). Tabular summarizes the
    # whole stay, so it is not offered.
    views: ClassVar[dict[str, dict[str, Any]]] = {
        "jagged": _YAIBMIMIC3Task.views["jagged"],
        "dense": {
            **_YAIBMIMIC3Task.views["dense"],
            "dynamic": (
                "dense_series",
                {**_YAIBMIMIC3Task.views["dense"]["dynamic"][1], "time": True},
            ),
        },
    }
    output_schema: ClassVar[dict[str, Any]] = {
        "aki": ("timeseries_binary", {"timeline": ["dynamic"]})
    }

    MAX_HOURS: ClassVar[int] = 7 * 24
    HORIZON: ClassVar[int] = 6
    MIN_ONSET_HOURS: ClassVar[int] = 6
    MAX_BASELINE_CREA: ClassVar[float] = 4.0

    @classmethod
    def _kdigo_crea(cls, hours: np.ndarray, crea: np.ndarray) -> np.ndarray:
        min_48 = cls._window_min(hours, crea, 48)
        min_168 = cls._window_min(hours, crea, 168)
        return np.select(
            [
                crea >= 3 * min_168,
                (crea >= 4) & ((crea - min_48 >= 0.3) | (crea >= 1.5 * min_168)),
                crea >= 2 * min_168,
                crea >= min_48 + 0.3,
                crea >= 1.5 * min_168,
            ],
            [3, 3, 2, 1, 1],
            default=0,
        )

    @classmethod
    def _kdigo_urine(
        cls, hours: np.ndarray, urine: np.ndarray, weight: float
    ) -> tuple[np.ndarray, np.ndarray]:
        gap = np.diff(hours, prepend=hours[:1]) + 1.0
        gap[0] = 1.0
        gap[gap > 24] = 1.0
        rate = urine / gap
        keep = (rate >= 0) & (rate <= 2000)  # ricu bounds of urine_rate
        hours, rate = hours[keep], rate[keep]
        divisor = 1.0 if np.isnan(weight) else weight
        per_kg = {d: cls._window_sum(hours, rate, d) / divisor for d in (6, 12, 24)}
        stage = np.select(
            [
                (hours >= 24) & (per_kg[24] < 0.3),
                (hours >= 12) & (per_kg[12] == 0),
                (hours >= 12) & (per_kg[12] < 0.5),
                (hours >= 6) & (per_kg[6] < 0.5),
            ],
            [3, 3, 2, 1],
            default=0,
        )
        return hours, stage

    def _aki_onset(
        self, hourly: pl.DataFrame, stay_id: int, weight: float
    ) -> tuple[int | None, float | None]:
        """Returns the first AKI hour and the baseline creatinine of a stay."""
        onsets = []
        baseline = None
        crea_hours, crea = self._series(hourly, stay_id, "crea")
        if len(crea):
            stage = self._kdigo_crea(crea_hours, crea)
            onsets.extend(crea_hours[stage >= 1].tolist())
            running_min = np.minimum.accumulate(crea)
            in_icu = np.nonzero(crea_hours >= 0)[0]
            last = in_icu[0] if len(in_icu) else len(crea) - 1
            baseline = float(running_min[last])
        urine_hours, urine = self._series(hourly, stay_id, "urine")
        if len(urine):
            urine_hours, stage = self._kdigo_urine(urine_hours, urine, weight)
            onsets.extend(urine_hours[stage >= 1].tolist())
        return (int(min(onsets)) if onsets else None), baseline

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        all_stays = self._stays(patient)
        if all_stays.height == 0:
            return []
        stays, hourly, static = self._base_cohort(patient, all_stays)

        samples = []
        for stay_id, end in stays.select("stay_id", "end").iter_rows():
            onset, baseline = self._aki_onset(hourly, stay_id, static[stay_id][3])
            if onset is not None and onset < self.MIN_ONSET_HOURS:
                continue
            if baseline is not None and baseline > self.MAX_BASELINE_CREA:
                continue
            last = min(end, self.MAX_HOURS)
            if onset is not None:
                last = min(last, onset + self.HORIZON)
            dynamic = self._dynamic(hourly, stay_id, last)
            labels = self._outcome_window(
                onset, len(dynamic["time"]), self.HORIZON, self.HORIZON
            )
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "stay_id": stay_id,
                    "dynamic": dynamic,
                    "static": self._static_record(static[stay_id]),
                    "aki": self._labels(dynamic["time"], labels),
                }
            )
        return samples


class YAIBSepsisMIMIC3(_YAIBMIMIC3Task):
    """YAIB sepsis prediction on MIMIC-III.

    Works with :class:`~pyhealth.datasets.MIMIC3Dataset`.

    Predicts, at every hour of the ICU stay, Sepsis-3 onset within the next 6
    hours, following YAIB-cohorts ``sepsis.R`` with its ``sep3_alt``
    definition and the SOFA score of the ricu version YAIB pins (0.6.0):

    - Suspected infection: an antibiotic followed by a body fluid sample
      within 24 hours (at the antibiotic time), or a sample followed by an
      antibiotic within 72 hours (at the sample time). Only antibiotics
      given continuously count: from each antibiotic start, no gap of more
      than 24 hours without antibiotic over the next 72 hours (or until ICU
      death). The first suspected infection of the stay is used.
    - SOFA: the worst value of each component over the past 24 hours
      (``[t - 24h, t]``), summed. Components: respiration (PaO2/FiO2 from
      values up to 2 hours apart, capped at 200 when not ventilated),
      coagulation (platelets), liver (bilirubin), cardiovascular (mean
      arterial pressure and dopamine, norepinephrine, dobutamine and
      epinephrine infusions running for at least an hour), central nervous
      system (GCS, carried forward for 6 hours, 15 when intubated) and renal
      (creatinine and 24-hour urine output).
    - Onset: the first hour from 48 hours before to 24 hours after the
      suspected infection at which SOFA has risen by 2 or more over its
      running minimum since the start of that window.

    MIMIC-III specifics, as in ricu: ventilation is not recorded as
    procedures, so it is inferred from charted ventilation settings (each
    one starts a ventilation window that ends at the next charted or
    MetaVision extubation within 6 hours, or else after 6 hours, kept if at
    least 30 minutes long; see the note on ventilation windows). Vasopressors come from both ``inputevents_cv``
    (CareVue, where each rate lasts until the next one of the same order,
    for at most 6 hours, or 1 hour for the last) and ``inputevents_mv``
    (MetaVision). GCS also uses the charted CareVue total, which takes
    precedence over the sum of its components, and a verbal response of
    ``"1.0 ET/Trach"`` or ``"No Response-ETT"`` counts as intubated.

    Note on CareVue stays: YAIB's continuous antibiotics are MetaVision
    infusions (``inputevents_mv``) only, so stays charted in CareVue
    (2001-2008) never have a suspected infection and are never labeled
    septic. CareVue has no structured antibiotic infusions to take their
    place, so this task keeps YAIB's definition, which also matches
    :class:`~pyhealth.tasks.YAIBSepsisMIMIC4`.

    Note on the SOFA grid (deliberate deviation from YAIB): the hourly SOFA
    score is computed from the first to the last hour of any SOFA component.
    In ricu 0.6.0, which YAIB pins, ``fill_gaps`` takes the duration of a
    stay's time range as its end, so the grid runs from the first hour to
    ``last - first``: past the data when it starts before ICU admission, and
    too short otherwise, dropping later SOFA values (or all of them when the
    first hour exceeds ``last - first``). This is a ricu bug that YAIB
    inherits, not a design choice, and is fixed as in
    :class:`~pyhealth.tasks.YAIBSepsisMIMIC4`. With ricu's grid instead, the
    cohort and labels were verified to match YAIB-cohorts exactly on the
    MIMIC-III demo.

    Note on ventilation windows (deliberate deviation from YAIB): a
    ventilation start without an extubation within 6 hours gets a window of
    6 hours. In ricu 0.6.0, which YAIB pins, ``vent_ind`` instead gives it
    the duration ``start + 6 hours`` (``calc_dur`` adds ``match_win`` to the
    start time, where the matched case returns ``end - start``), so such
    windows grow with the time since ICU admission. This is a ricu bug that
    YAIB inherits, fixed as in :class:`~pyhealth.tasks.YAIBSepsisEICU`, whose
    docstring gives the reasoning. The demo verification above already used
    the 6-hour windows, so on the MIMIC-III demo the bug changes no label.

    On top of the YAIB base cohort, stays with onset before hour 6 of the
    ICU stay are excluded, including onsets before ICU admission (as in
    YAIB-cohorts). The stay is observed until 6 hours after
    the onset, for at most 7 days, and every hour from 6 hours before to 6
    hours after the onset is labeled 1.

    Requires the ``labevents``, ``chartevents``, ``outputevents``,
    ``inputevents_cv``, ``inputevents_mv``, ``procedureevents_mv``,
    ``microbiologyevents`` and ``transfers`` tables.

    Args:
        icu_wards: Care units counted as ICU wards for ICU death, which ends
            the antibiotic window; see :class:`YAIBMortalityMIMIC3`.

    Examples:
        >>> from pyhealth.datasets import MIMIC3Dataset, PatientSplit, SubjectSplit
        >>> from pyhealth.tasks import YAIBSepsisMIMIC3
        >>> dataset = MIMIC3Dataset(
        ...     root="/path/to/mimic-iii/1.4",
        ...     tables=["labevents", "chartevents", "outputevents",
        ...             "inputevents_cv", "inputevents_mv", "procedureevents_mv",
        ...             "microbiologyevents", "transfers"],
        ... )
        >>> split = SubjectSplit.load_or_draw(
        ...     dataset, "seed0", PatientSplit((0.8, 0.1, 0.1))
        ... )
        >>> train, val, test = dataset.set_task(YAIBSepsisMIMIC3(), split=split)
    """

    task_name: str = "YAIBSepsisMIMIC3"
    # Per-hour labels need a per-step output: RNN_V2 on jagged, or PerStep on
    # dense, which runs a per-stay model on the hours up to each label (the
    # dense series carries each hour's time for that). Tabular summarizes the
    # whole stay, so it is not offered.
    views: ClassVar[dict[str, dict[str, Any]]] = {
        "jagged": _YAIBMIMIC3Task.views["jagged"],
        "dense": {
            **_YAIBMIMIC3Task.views["dense"],
            "dynamic": (
                "dense_series",
                {**_YAIBMIMIC3Task.views["dense"]["dynamic"][1], "time": True},
            ),
        },
    }
    output_schema: ClassVar[dict[str, Any]] = {
        "sepsis": ("timeseries_binary", {"timeline": ["dynamic"]})
    }

    MAX_HOURS: ClassVar[int] = 7 * 24
    HORIZON: ClassVar[int] = 6
    MIN_ONSET_HOURS: ClassVar[int] = 6

    # SOFA inputs, aggregated per hour as in ricu's SOFA concepts.
    _SOFA_INPUTS: ClassVar[
        dict[str, tuple[float | None, float | None, list[_Item]]]
    ] = {
        "po2": _DYNAMIC_FEATURES["po2"],
        "fio2": _DYNAMIC_FEATURES["fio2"],
        "plt": _DYNAMIC_FEATURES["plt"],
        "bili": _DYNAMIC_FEATURES["bili"],
        "map": _DYNAMIC_FEATURES["map"],
        "crea": _DYNAMIC_FEATURES["crea"],
        "urine": _DYNAMIC_FEATURES["urine"],
        "egcs": (1, 4, [_chart(184, 220739)]),
        "mgcs": (1, 6, [_chart(454, 223901)]),
        "vgcs": (1, 5, [_chart(723, 223900)]),
        "tgcs": (3, 15, [_chart(198)]),
    }
    _SOFA_AGGREGATES: ClassVar[dict[str, str]] = {
        "po2": "min",
        "fio2": "max",
        "plt": "min",
        "bili": "max",
        "map": "min",
        "crea": "max",
        "urine": "sum",
        "egcs": "min",
        "mgcs": "min",
        "vgcs": "min",
        "tgcs": "min",
    }
    _SOFA_ITEMS: ClassVar[pl.DataFrame] = _item_lookup(_SOFA_INPUTS)
    # Vasopressor: (CareVue item IDs, MetaVision item ID, minimum rate,
    # maximum rate).
    _VASOPRESSORS: ClassVar[
        dict[str, tuple[tuple[int, ...], int, float, float]]
    ] = {
        "dopa": ((30043, 30125, 30307), 221662, 0, 50),
        "norepi": ((30047, 30120), 221906, 0, 3),
        "dobu": ((30042, 30306), 221653, 0, 50),
        "epi": ((30044, 30119, 30309), 221289, 0, 1.5),
    }
    _ANTIBIOTICS: ClassVar[tuple[int, ...]] = (
        225798, 225837, 225838, 225840, 225842, 225843, 225844, 225845, 225847,
        225848, 225850, 225851, 225853, 225855, 225857, 225859, 225860, 225862,
        225863, 225865, 225866, 225868, 225869, 225871, 225873, 225875, 225876,
        225877, 225879, 225881, 225882, 225883, 225884, 225885, 225886, 225888,
        225889, 225890, 225892, 225893, 225895, 225896, 225897, 225898, 225899,
        225900, 225902, 225903, 225905, 227691, 228003,
    )
    # Charted ventilation settings that start a ventilation window (ricu
    # ``vent_start``).
    _VENT_START: ClassVar[tuple[int, ...]] = (
        1, 60, 218, 221, 223, 436, 437, 444, 445, 448, 449, 450, 459, 501, 502,
        503, 505, 506, 535, 543, 639, 654, 667, 668, 669, 670, 671, 672, 681,
        682, 683, 684, 686, 1211, 1340, 1486, 1600, 1655, 2000, 3459, 5865,
        5866, 220339, 223848, 223849, 224419, 224684, 224685, 224686, 224687,
        224695, 224696, 224697, 224700, 224701, 224702, 224703, 224704, 224705,
        224706, 224707, 224709, 224738, 224746, 224747, 224750, 226873, 227187,
    )
    # Extubation events that end it (ricu ``vent_end``).
    _VENT_END_CHART: ClassVar[tuple[int, ...]] = (467, 469, 226732)
    _VENT_END_PROCEDURE: ClassVar[tuple[int, ...]] = (225468, 225477, 227194)
    # ricu ``vent_ind``: an end is matched within this many minutes of a
    # start (otherwise the window lasts this long), and shorter windows are
    # dropped.
    _VENT_MATCH_MINUTES: ClassVar[int] = 6 * 60
    _VENT_MIN_MINUTES: ClassVar[int] = 30
    _INTUBATED_GCS: ClassVar[tuple[str, ...]] = ("1.0 ET/Trach", "No Response-ETT")

    _EXTRA_ITEMIDS: ClassVar[dict[str, tuple[int, ...]]] = {
        "chartevents": (
            184, 220739, 454, 223901, 723, 223900, 198,
            *_VENT_START, *_VENT_END_CHART,
        ),
        "inputevents_cv": tuple(
            itemid for cv, _, _, _ in _VASOPRESSORS.values() for itemid in cv
        ),
        "inputevents_mv": (
            *(mv for _, mv, _, _ in _VASOPRESSORS.values()),
            *_ANTIBIOTICS,
        ),
        "procedureevents_mv": _VENT_END_PROCEDURE,
    }
    _EXTRA_TABLES: ClassVar[tuple[str, ...]] = (
        "inputevents_cv",
        "inputevents_mv",
        "procedureevents_mv",
        "microbiologyevents",
        "transfers",
    )

    def __init__(
        self, icu_wards: Sequence[str] | None = None, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.icu_wards = list(self.ICU_WARDS if icu_wards is None else icu_wards)

    # Event times ------------------------------------------------------------

    def _stay_events(
        self,
        patient: Any,
        table: str,
        stays: pl.DataFrame,
        columns: dict[str, pl.Expr],
    ) -> pl.DataFrame:
        """Events of a stay-level table, in whole minutes since ICU admission.

        ``minute`` is the event time and ``end_minute`` the ``endtime``, if
        the table has one, both floored as ricu does.
        """
        events = patient.get_events(event_type=table, return_df=True)
        if events.height == 0:
            return pl.DataFrame()
        has_end = f"{table}/endtime" in events.columns
        time_type = events.schema["timestamp"]
        events = events.select(
            pl.col("timestamp"),
            pl.col(f"{table}/icustay_id").cast(pl.Int64).alias("stay_id"),
            pl.col(f"{table}/itemid").cast(pl.Int64).alias("itemid"),
            *([_parse_time(f"{table}/endtime").alias("end")] if has_end else []),
            **columns,
        ).join(stays.select("stay_id", "intime"), on="stay_id", how="inner")

        def minutes(column: str) -> pl.Expr:
            delta = pl.col(column).cast(time_type) - pl.col("intime")
            return delta.dt.total_seconds() // 60

        events = events.with_columns(minutes("timestamp").alias("minute"))
        if has_end:
            events = events.with_columns(minutes("end").alias("end_minute"))
        return events

    @staticmethod
    def _expand_hours(start_hour: int, duration_minutes: float) -> range:
        """Hours covered by a window, as ricu's ``expand`` of a ``win_tbl``."""
        end = int((start_hour * 60 + duration_minutes) // 60)
        return range(start_hour, max(end, 0) + 1)

    # SOFA inputs ------------------------------------------------------------

    def _sofa_inputs(
        self, patient: Any, stays: pl.DataFrame
    ) -> dict[int, dict[str, dict[int, float]]]:
        """Hourly lab and chart SOFA inputs: stay -> input -> hour -> value."""
        names = list(self._SOFA_INPUTS)
        rows = self._measurements(patient, stays, self._SOFA_ITEMS)
        out: dict[int, dict[str, dict[int, float]]] = {}
        for (stay_id, feature), group in rows.group_by("stay_id", "feature"):
            name = names[feature]
            aggregate = getattr(pl.col("value"), self._SOFA_AGGREGATES[name])()
            hourly = group.group_by("hour").agg(aggregate)
            out.setdefault(stay_id, {})[name] = dict(hourly.iter_rows())
        return out

    @staticmethod
    def _merge_ranges(
        starts: np.ndarray, ends: np.ndarray, gap: int
    ) -> list[tuple[int, int]]:
        """Merges ranges as ricu's ``merge_ranges`` (``foverlaps``, first match).

        Each range is grouped under the first range, in start order, that
        overlaps it, after extending all ends by ``gap``.
        """
        ends = ends + gap
        order = np.lexsort((ends, starts))
        starts, ends = starts[order], ends[order]
        merged: dict[int, int] = {}
        for i in range(len(starts)):
            first = next(
                j
                for j in range(len(starts))
                if starts[j] <= ends[i] and ends[j] >= starts[i]
            )
            key = int(starts[first])
            merged[key] = max(merged.get(key, int(ends[i])), int(ends[i]))
        return [(start, end - gap) for start, end in merged.items()]

    def _vasopressors(
        self, patient: Any, stays: pl.DataFrame
    ) -> dict[int, dict[str, dict[int, float]]]:
        """Hourly maximum rate of infusions lasting >= 1 hour (ricu ``vaso60``).

        Rates are spread over every minute of their infusion (median per
        minute), and kept within the infusion periods (per ``linkorderid``,
        merged when less than 5 minutes apart) that last at least an hour.
        A CareVue rate (ricu ``mimic_rate_cv``) lasts until the next rate of
        the same order, for at most 6 hours, or 1 hour for the last one, and
        a CareVue order runs from its first to its last rate
        (``mimic_dur_incv``); a MetaVision rate lasts from ``starttime`` to
        ``endtime``, and a MetaVision order from its first start to its last
        end (``mimic_dur_inmv``).
        """
        columns = {
            table: {
                "rate": pl.col(f"{table}/rate").cast(pl.Float64, strict=False),
                "link": pl.col(f"{table}/linkorderid").cast(pl.Int64, strict=False),
            }
            for table in ("inputevents_cv", "inputevents_mv")
        }
        carevue = self._stay_events(
            patient, "inputevents_cv", stays, columns["inputevents_cv"]
        )
        if carevue.height:
            carevue = carevue.drop_nulls("minute").sort("minute", maintain_order=True)
        metavision = self._stay_events(
            patient, "inputevents_mv", stays, columns["inputevents_mv"]
        )
        if metavision.height:
            metavision = metavision.drop_nulls(["minute", "end_minute"])

        out: dict[int, dict[str, dict[int, float]]] = {}
        for name, (cv_ids, mv_id, lower, upper) in self._VASOPRESSORS.items():
            rate_frames, duration_frames = [], []
            if carevue.height:
                rows = carevue.filter(pl.col("itemid").is_in(list(cv_ids)))
                gap = (
                    (pl.col("minute").shift(-1) - pl.col("minute"))
                    .over("stay_id", "link")
                    .fill_null(60)
                    .clip(0, 6 * 60)
                )
                rows = rows.with_columns(
                    (pl.col("minute") + gap - 1).alias("end_minute")
                )
                rate_frames.append(rows.select("stay_id", "minute", "end_minute", "rate"))
                duration_frames.append(
                    rows.group_by("stay_id", "link").agg(
                        pl.col("minute").min(),
                        (pl.col("minute").max() - pl.col("minute").min()).alias("dur"),
                    )
                )
            if metavision.height:
                rows = metavision.filter(pl.col("itemid") == mv_id)
                rate_frames.append(rows.select("stay_id", "minute", "end_minute", "rate"))
                duration_frames.append(
                    rows.group_by("stay_id", "link").agg(
                        pl.col("minute").min(),
                        (pl.col("end_minute").max() - pl.col("minute").min()).alias(
                            "dur"
                        ),
                    )
                )
            if not rate_frames:
                continue
            all_rates = pl.concat(rate_frames, how="vertical_relaxed").filter(
                pl.col("rate").is_between(lower, upper)
                & (pl.col("end_minute") >= pl.col("minute"))
            )
            all_durations = pl.concat(
                [frame.select("stay_id", "minute", "dur") for frame in duration_frames],
                how="vertical_relaxed",
            )
            for (stay_id,), rates in all_rates.group_by("stay_id"):
                durations = (
                    all_durations.filter(pl.col("stay_id") == stay_id)
                    .group_by("minute")
                    .agg(pl.col("dur").max())
                    .filter(pl.col("dur") > 0)
                )
                if durations.height == 0:
                    continue
                periods = [
                    (start, end)
                    for start, end in self._merge_ranges(
                        durations["minute"].to_numpy(),
                        (durations["minute"] + durations["dur"]).to_numpy(),
                        gap=5,
                    )
                    if end - start >= 60
                ]
                if not periods:
                    continue
                lengths = (rates["end_minute"] - rates["minute"] + 1).to_numpy()
                minutes = np.concatenate(
                    [np.arange(s, s + n) for s, n in zip(rates["minute"], lengths)]
                )
                per_minute = (
                    pl.DataFrame(
                        {"minute": minutes, "rate": np.repeat(rates["rate"], lengths)}
                    )
                    .group_by("minute")
                    .agg(pl.col("rate").median())
                )
                inside = pl.lit(False)
                for start, end in periods:
                    inside = inside | pl.col("minute").is_between(start, end)
                hourly = (
                    per_minute.filter(inside)
                    .group_by((pl.col("minute") // 60).alias("hour"))
                    .agg(pl.col("rate").max())
                )
                if hourly.height:
                    out.setdefault(stay_id, {})[name] = dict(hourly.iter_rows())
        return out

    def _ventilated_hours(
        self, patient: Any, stays: pl.DataFrame
    ) -> dict[int, set[int]]:
        """Hours with mechanical ventilation (ricu ``vent_ind``).

        Each charted ventilation setting starts a window that ends at the
        first extubation event whose minute, minus one, is not before the
        start and at most 6 hours after it (a window of 6 hours if there is
        none). Windows shorter than 30 minutes are dropped; per starting hour
        the longest window, in whole hours, is kept and expanded to the
        hours it covers.
        """
        chart = self._stay_events(patient, "chartevents", stays, {})
        procedures = self._stay_events(patient, "procedureevents_mv", stays, {})
        out: dict[int, set[int]] = {}
        if chart.height == 0:
            return out
        chart = chart.drop_nulls("minute")
        starts = chart.filter(pl.col("itemid").is_in(list(self._VENT_START)))
        ends = [chart.filter(pl.col("itemid").is_in(list(self._VENT_END_CHART)))]
        if procedures.height:
            ends.append(
                procedures.filter(
                    pl.col("itemid").is_in(list(self._VENT_END_PROCEDURE))
                ).drop_nulls("minute")
            )
        end_minutes = (
            pl.concat(
                [frame.select("stay_id", "minute") for frame in ends],
                how="vertical_relaxed",
            )
            .group_by("stay_id")
            .agg(pl.col("minute").sort())
        )
        ends_by_stay = {
            stay_id: np.asarray(minutes) - 1
            for stay_id, minutes in end_minutes.iter_rows()
        }
        longest: dict[tuple[int, int], int] = {}
        for stay_id, minute in starts.select("stay_id", "minute").iter_rows():
            duration = self._VENT_MATCH_MINUTES
            shifted = ends_by_stay.get(stay_id)
            if shifted is not None:
                i = np.searchsorted(shifted, minute, side="left")
                if (
                    i < len(shifted)
                    and shifted[i] - minute <= self._VENT_MATCH_MINUTES
                ):
                    duration = int(shifted[i] + 1 - minute)
            if duration < self._VENT_MIN_MINUTES:
                continue
            key = (stay_id, int(minute // 60))
            longest[key] = max(longest.get(key, 0), duration // 60)
        for (stay_id, hour), hours in longest.items():
            out.setdefault(stay_id, set()).update(range(hour, max(hour + hours, 0) + 1))
        return out

    def _intubated_hours(
        self, patient: Any, stays: pl.DataFrame
    ) -> dict[int, set[int]]:
        """Hours with an intubated verbal GCS (ricu ``ett_gcs``).

        The verbal response is ``"1.0 ET/Trach"`` (CareVue) or ``"No
        Response-ETT"`` (MetaVision).
        """
        events = self._stay_events(
            patient, "chartevents", stays, {"value": pl.col("chartevents/value")}
        )
        out: dict[int, set[int]] = {}
        if events.height == 0:
            return out
        intubated = events.filter(
            pl.col("value").is_in(list(self._INTUBATED_GCS))
        ).drop_nulls("minute")
        for stay_id, minute in intubated.select("stay_id", "minute").iter_rows():
            out.setdefault(stay_id, set()).update(self._expand_hours(minute // 60, 1))
        return out

    # SOFA -------------------------------------------------------------------

    @staticmethod
    def _pafi(po2: dict[int, float], fio2: dict[int, float]) -> dict[int, float]:
        """PaO2/FiO2 from values up to 2 hours apart (ricu ``pafi``).

        Each PaO2 is paired with the last FiO2 of the past 2 hours and each
        FiO2 with the last PaO2; a missing FiO2 counts as 21%.
        """

        def last_within(series: dict[int, float], hour: int) -> float:
            for previous in range(hour, hour - 3, -1):
                if previous in series:
                    return series[previous]
            return np.nan

        pairs = {(h, v, last_within(fio2, h)) for h, v in po2.items()}
        pairs |= {(h, last_within(po2, h), v) for h, v in fio2.items()}
        pafi: dict[int, float] = {}
        for hour, pao2, fraction in pairs:
            fraction = 21.0 if np.isnan(fraction) else fraction
            if not np.isnan(pao2) and fraction != 0:
                pafi[hour] = 100 * pao2 / fraction
        return pafi

    @staticmethod
    def _gcs(
        inputs: dict[str, dict[int, float]], intubated: set[int]
    ) -> dict[int, float]:
        """GCS per hour with a component or total (ricu ``gcs``).

        Each component and the charted total (CareVue) are carried forward
        over the past 6 hours of GCS measurements; intubated hours count as
        15; otherwise the carried-forward total is used if any, else the sum
        of the components, with missing components counting as normal.
        """
        components = [inputs.get(name, {}) for name in ("egcs", "vgcs", "mgcs")]
        total_gcs = inputs.get("tgcs", {})
        hours = sorted(set(total_gcs).union(*components))
        gcs: dict[int, float] = {}
        for hour in hours:
            if hour in intubated:
                gcs[hour] = 15.0
                continue
            window = [h for h in hours if hour - 6 <= h <= hour]
            charted = [total_gcs[h] for h in window if h in total_gcs]
            if charted:
                gcs[hour] = charted[-1]
                continue
            total = 0.0
            for component, normal in zip(components, (4.0, 5.0, 6.0)):
                observed = [component[h] for h in window if h in component]
                total += observed[-1] if observed else normal
            gcs[hour] = total
        return gcs

    @staticmethod
    def _urine24(urine: dict[int, float]) -> dict[int, float]:
        """24-hour urine output (ricu ``urine24``).

        Over the hours from the first to the last urine measurement, the sum
        over ``[t - 24h, t]`` scaled to 24 hours, or NaN with fewer than 12
        hours in the window.
        """
        if not urine:
            return {}
        first, last = min(urine), max(urine)
        out = {}
        for hour in range(first, last + 1):
            window = range(max(first, hour - 24), hour + 1)
            if len(window) < 12:
                out[hour] = np.nan
            else:
                total = sum(urine.get(h, 0.0) for h in window)
                out[hour] = total * 24 / len(window)
        return out

    def _sofa(
        self,
        inputs: dict[str, dict[int, float]],
        vasopressors: dict[str, dict[int, float]],
        ventilated: set[int],
        intubated: set[int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Hourly SOFA score from the first to the last hour of any component."""
        eps = np.finfo(float).eps ** 0.5
        nan = np.nan
        components: dict[str, dict[int, float]] = {}

        pafi = self._pafi(inputs.get("po2", {}), inputs.get("fio2", {}))
        respiration = {}
        for hour in set(pafi) | ventilated:
            value = pafi.get(hour, nan)
            if value < 200 and hour not in ventilated:
                value = 200.0
            respiration[hour] = (
                0 if np.isnan(value)
                else 4 - np.searchsorted([100, 200, 300, 400], value, side="right")
            )
        components["resp"] = respiration
        components["coag"] = {
            h: 4 - np.searchsorted([20, 50, 100, 150], v, side="right")
            for h, v in inputs.get("plt", {}).items()
        }
        components["liver"] = {
            h: np.searchsorted([1.2, 2, 6, 12], v, side="right")
            for h, v in inputs.get("bili", {}).items()
        }

        mean_ap = inputs.get("map", {})
        cardio = {}
        for hour in set(mean_ap).union(*vasopressors.values()):
            dopa, norepi, dobu, epi = (
                vasopressors.get(drug, {}).get(hour, nan)
                for drug in ("dopa", "norepi", "dobu", "epi")
            )
            if dopa > 15 + eps or epi > 0.1 + eps or norepi > 0.1 + eps:
                cardio[hour] = 4
            elif (
                dopa > 5 + eps
                or eps < epi <= 0.1 + eps
                or eps < norepi <= 0.1 + eps
            ):
                cardio[hour] = 3
            elif eps < dopa <= 5 + eps or dobu > eps:
                cardio[hour] = 2
            else:
                cardio[hour] = 1 if mean_ap.get(hour, nan) < 70 else 0
        components["cardio"] = cardio

        components["cns"] = {
            h: 4 - np.searchsorted([6, 10, 13, 15], v, side="right")
            for h, v in self._gcs(inputs, intubated).items()
        }

        crea = inputs.get("crea", {})
        urine = self._urine24(inputs.get("urine", {}))
        renal = {}
        for hour in set(crea) | set(urine):
            creatinine, output = crea.get(hour, nan), urine.get(hour, nan)
            if creatinine >= 5 or output < 200:
                renal[hour] = 4
            elif 3.5 <= creatinine < 5 or output < 500:
                renal[hour] = 3
            elif 2 <= creatinine < 3.5:
                renal[hour] = 2
            elif 1.2 <= creatinine < 2:
                renal[hour] = 1
            else:
                renal[hour] = 0
        components["renal"] = renal

        hours = set().union(*components.values())
        if not hours:
            return np.array([], dtype=int), np.array([])
        # Deviates from ricu 0.6.0, whose grid ends at (last - first); see the
        # class docstring.
        grid = np.arange(min(hours), max(hours) + 1)
        sofa = np.zeros(len(grid))
        for scores in components.values():
            values = np.array([scores.get(h, nan) for h in grid], dtype=float)
            for i in range(len(grid)):
                window = values[max(0, i - 24) : i + 1]
                if not np.isnan(window).all():
                    sofa[i] += np.nanmax(window)
        return grid, sofa

    # Suspected infection and onset -------------------------------------------

    def _continuous_antibiotics(
        self, patient: Any, stays: pl.DataFrame, deaths: dict[int, datetime]
    ) -> dict[int, list[int]]:
        """Start hours of continuous antibiotic treatment (YAIB ``abx_cont``).

        From each antibiotic start, the gaps between the end of the
        antibiotics so far and the next start, over the next 72 hours (or
        until ICU death), must all be at most 24 hours. Times and durations
        are floored to hours, as when ricu loads them hourly.
        """
        events = self._stay_events(patient, "inputevents_mv", stays, {})
        out: dict[int, list[int]] = {}
        if events.height == 0:
            return out
        events = events.filter(
            pl.col("itemid").is_in(list(self._ANTIBIOTICS))
        ).drop_nulls(["minute", "end_minute"])
        intime = dict(stays.select("stay_id", "intime").iter_rows())
        for (stay_id,), rows in events.group_by("stay_id"):
            per_start = (
                rows.group_by((pl.col("minute") // 60).alias("start"))
                .agg(((pl.col("end_minute") - pl.col("minute")) // 60).max().alias("dur"))
                .sort("start")
            )
            starts = per_start["start"].to_numpy()
            durations = per_start["dur"].to_numpy()
            death_hour = None
            if stay_id in deaths:
                death = deaths[stay_id] - intime[stay_id]
                death_hour = int(death.total_seconds() // 3600)
                keep = starts <= death_hour
                starts, durations = starts[keep], durations[keep]
            for start in starts:
                window = (starts >= start) & (starts <= start + 72)
                last = start + 72
                if death_hour is not None:
                    last = min(last, death_hour)
                following = np.append(starts[window][1:], last)
                covered = np.maximum.accumulate(starts[window] + durations[window])
                if (following - covered).max() <= 24:
                    out.setdefault(stay_id, []).append(int(start))
        return out

    def _sample_hours(self, patient: Any, stays: pl.DataFrame) -> dict[int, list[int]]:
        """Hours with a body fluid sample (ricu ``samp``).

        As in ricu, a sample is attributed to an ICU stay by its
        ``chartdate`` (midnight), and timed by its ``charttime``, or noon of
        ``chartdate`` if missing.
        """
        events = patient.get_events(event_type="microbiologyevents", return_df=True)
        out: dict[int, list[int]] = {}
        if events.height == 0:
            return out
        events = events.select(
            pl.col("timestamp"),
            pl.coalesce(
                _parse_time("microbiologyevents/charttime").cast(
                    events.schema["timestamp"]
                ),
                pl.col("timestamp") + timedelta(hours=12),
            ).alias("sample_time"),
            pl.col("microbiologyevents/hadm_id").cast(pl.Int64).alias("hadm_id"),
        )
        events = (
            self._assign_stays(events, stays)
            .join(stays.select("stay_id", "intime"), on="stay_id", how="inner")
            .with_columns(pl.col("sample_time").alias("timestamp"))
            .with_columns(_hours_since("intime").alias("hour"))
        )
        for (stay_id,), rows in events.group_by("stay_id"):
            out[stay_id] = sorted(set(rows["hour"].to_list()))
        return out

    @staticmethod
    def _suspected_infection(
        antibiotics: list[int], samples: list[int]
    ) -> int | None:
        """First suspected infection hour (ricu ``susp_inf``, mode ``"and"``)."""
        times = [a for a in antibiotics if any(a <= s <= a + 24 for s in samples)]
        times += [s for s in samples if any(s <= a <= s + 72 for a in antibiotics)]
        return min(times) if times else None

    @staticmethod
    def _sepsis_onset(
        hours: np.ndarray, sofa: np.ndarray, infection: int | None
    ) -> int | None:
        """First hour of a SOFA rise >= 2 around the infection (ricu ``sep3``)."""
        if infection is None:
            return None
        window = (hours >= infection - 48) & (hours <= infection + 24)
        hours, sofa = hours[window], sofa[window]
        if len(sofa) == 0:
            return None
        rising = np.nonzero(sofa - np.minimum.accumulate(sofa) >= 2)[0]
        return int(hours[rising[0]]) if len(rising) else None

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        all_stays = self._stays(patient)
        if all_stays.height == 0:
            return []
        stays, hourly, static = self._base_cohort(patient, all_stays)
        if stays.height == 0:
            return []

        inputs = self._sofa_inputs(patient, all_stays)
        vasopressors = self._vasopressors(patient, all_stays)
        ventilated = self._ventilated_hours(patient, all_stays)
        intubated = self._intubated_hours(patient, all_stays)
        antibiotics = self._continuous_antibiotics(
            patient, all_stays, self._icu_deaths(patient, all_stays)
        )
        sample_hours = self._sample_hours(patient, all_stays)

        samples = []
        for stay_id, end in stays.select("stay_id", "end").iter_rows():
            sofa_hours, sofa = self._sofa(
                inputs.get(stay_id, {}),
                vasopressors.get(stay_id, {}),
                ventilated.get(stay_id, set()),
                intubated.get(stay_id, set()),
            )
            infection = self._suspected_infection(
                antibiotics.get(stay_id, []), sample_hours.get(stay_id, [])
            )
            onset = self._sepsis_onset(sofa_hours, sofa, infection)
            if onset is not None and onset < self.MIN_ONSET_HOURS:
                continue
            last = min(end, self.MAX_HOURS)
            if onset is not None:
                last = min(last, onset + self.HORIZON)
            dynamic = self._dynamic(hourly, stay_id, last)
            labels = self._outcome_window(
                onset, len(dynamic["time"]), self.HORIZON, self.HORIZON
            )
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "stay_id": stay_id,
                    "dynamic": dynamic,
                    "static": self._static_record(static[stay_id]),
                    "sepsis": self._labels(dynamic["time"], labels),
                }
            )
        return samples
