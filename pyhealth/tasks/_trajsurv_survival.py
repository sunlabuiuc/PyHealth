"""Shared parts of the TrajSurv survival tasks on MIMIC-III and eICU.

The survival setting of TrajSurv (Zeng et al., "TrajSurv: Learning Continuous
Latent Trajectories from Electronic Health Records for Trustworthy Survival
Prediction", MLHC 2025, https://arxiv.org/abs/2508.00657). The variables, item
IDs, hourly means and row filter follow the authors' preprocessing code
(https://github.com/zengsihang/TrajSurv, MIT License, Copyright (c) 2026
Sihang Zeng).
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, ClassVar, NamedTuple

import numpy as np
import polars as pl

from .base_task import BaseTask
from .yaib_mimic4 import _YAIBMIMIC4Task

# Plausible range per variable, in the variable's usual US unit; values
# outside are dropped. The authors apply no such filter. The ranges are YAIB's
# where YAIB has the variable, and wide ones of our own otherwise.
_BOUNDS: dict[str, tuple[float, float]] = {
    "glucose": (0, 1000),
    "bedside_glucose": (0, 1000),
    "hematocrit": (5, 75),
    "potassium": (0, 10),
    "potassium_whole_blood": (0, 10),
    "sodium": (110, 165),
    "chloride": (80, 130),
    "hemoglobin": (4, 18),
    "creatinine": (0, 15),
    "urea_nitrogen": (0, 200),
    "bicarbonate": (5, 50),
    "calculated_total_co2": (5, 100),
    "anion_gap": (-10, 60),
    "platelet": (5, 1200),
    "magnesium": (0.5, 5),
    "wbc": (0, 1000),
    "red_blood_cells": (0, 10),
    "mch": (0, 60),
    "mchc": (20, 50),
    "mcv": (50, 150),
    "rdw": (5, 50),
    "mpv": (3, 25),
    "phosphate": (0, 40),
    "calcium_total": (4, 20),
    "free_calcium": (0.5, 2),
    "albumin": (0, 6),
    "total_protein": (0, 20),
    "ph": (6.8, 8),
    "ptt": (0, 500),
    "inr": (0, 50),
    "pt": (0, 500),
    "base_excess": (-25, 25),
    "po2": (40, 600),
    "pco2": (10, 150),
    "fio2": (21, 100),
    "lactate": (0, 50),
    "bilirubin_total": (0, 100),
    "alanine_aminotransferase": (0, 50000),
    "asparate_aminotransferase": (0, 50000),
    "alkaline_phosphatase": (0, 50000),
    "lymphocytes": (0, 100),
    "monocytes": (0, 100),
    "eosinophils": (0, 100),
    "basophils": (0, 100),
    "neutrophils": (0, 100),
    "heart_rate": (0, 300),
    "abp_systolic": (0, 300),
    "abp_diastolic": (0, 200),
    "abp_mean": (0, 250),
    "pap_systolic": (0, 200),
    "pap_diastolic": (0, 150),
    "pap_mean": (0, 175),
    "cvp": (-10, 60),
    "respiratory_rate": (0, 120),
    "temperature": (32, 42),  # degrees Celsius
    "oxygen_saturation": (50, 100),
    "height": (100, 230),  # cm
    "weight": (20, 500),  # kg
}


class _HospitalStay(NamedTuple):
    """One hospital admission; times are hours since hospital admission."""

    hospital_stay_id: int
    end: float
    died: bool
    # (ICU stay ID, ICU admission, ICU discharge), in time order.
    icu_stays: list[tuple[int, float, float]]


def _series_schema(n_features: int) -> tuple[str, dict[str, Any]]:
    """The MIMIC-IV task's ``dynamic`` schema, for ``n_features`` variables."""
    name, config = deepcopy(_YAIBMIMIC4Task.input_schema["dynamic"])
    config["levels"][0]["values"] = [n_features]
    return name, config


_FLAT_SCHEMA: tuple[str, dict[str, Any]] = (
    "tensor",
    {
        "normalization": "zscore",
        "missing_indicators": True,
        "impute_strategy": "zero",
    },
)


def _body_mass_index(height: float, weight: float) -> float:
    """BMI from cm and kg, NaN when either is missing or implausible."""
    for name, value in (("height", height), ("weight", weight)):
        low, high = _BOUNDS[name]
        if not low <= value <= high:  # also False for NaN
            return float("nan")
    return weight / (height / 100) ** 2


class _TrajSurvSurvivalTask(BaseTask):
    """Base of :class:`~pyhealth.tasks.InHospitalSurvivalMIMIC3` and
    :class:`~pyhealth.tasks.InHospitalSurvivalEICU`, which document it.

    Subclasses give the hospital stays, the measurements of a patient and the
    static variables; this class does the windowing, row filter and labels.
    """

    output_schema: ClassVar[dict[str, Any]] = {"duration": "tensor", "event": "tensor"}
    DYNAMIC_FEATURES: ClassVar[list[str]] = []
    STATIC_FEATURES: ClassVar[list[str]] = ["age", "sex", "bmi"]

    _TABLES: ClassVar[tuple[str, ...]] = ()
    # With time_origin="hospital": keep only hospital stays with an ICU
    # admission inside the observation window.
    _ICU_IN_WINDOW: ClassVar[bool] = False

    def __init__(
        self,
        observation_hours: int = 36,
        time_unit: str = "days",
        time_origin: str = "hospital",
        duration_from: str = "last_record",
        min_observed_features: int | None = 20,
    ) -> None:
        super().__init__()
        if observation_hours < 2:
            raise ValueError("observation_hours must be at least 2")
        if time_unit not in ("days", "hours"):
            raise ValueError("time_unit must be 'days' or 'hours'")
        if time_origin not in ("hospital", "icu"):
            raise ValueError("time_origin must be 'hospital' or 'icu'")
        if duration_from not in ("last_record", "window_end"):
            raise ValueError("duration_from must be 'last_record' or 'window_end'")
        if min_observed_features is not None and min_observed_features < 0:
            raise ValueError("min_observed_features must be None or at least 0")
        self.observation_hours = int(observation_hours)
        self.time_unit = time_unit
        self.time_origin = time_origin
        self.duration_from = duration_from
        self.min_observed_features = min_observed_features

    # ------------------------------------------------- given by subclasses
    def _rows_read(self) -> dict[str, pl.Expr]:
        """The rows the task reads, for tables it does not read whole."""
        raise NotImplementedError

    def _hospital_stays(self, patient: Any) -> list[_HospitalStay]:
        """The patient's eligible hospital stays, before any time limit."""
        raise NotImplementedError

    def _measurements(self, patient: Any) -> pl.DataFrame:
        """All measurements: ``hospital_stay_id``, ``hours`` since hospital
        admission, ``feature`` (name) and ``value``, in the usual unit."""
        raise NotImplementedError

    def _static(
        self, patient: Any, stay: _HospitalStay, icu_stay_id: int, window: pl.DataFrame
    ) -> list[float]:
        """``STATIC_FEATURES``; ``window`` holds the stay's measurements in
        the observation window."""
        raise NotImplementedError

    # -------------------------------------------------------------- shared
    def pre_filter(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Checks that the tables are loaded and drops rows no variable uses."""
        columns = df.collect_schema().names()
        missing = [
            table
            for table in self._TABLES
            if not any(column.startswith(f"{table}/") for column in columns)
        ]
        if missing:
            raise ValueError(
                f"{self.task_name} requires the tables {missing}; "
                "add them to the dataset's `tables`."
            )
        rows = self._rows_read()
        keep = ~pl.col("event_type").is_in(list(rows))
        for table, selected in rows.items():
            keep = keep | ((pl.col("event_type") == table) & selected)
        return df.filter(keep)

    def _index(self, stay: _HospitalStay) -> tuple[int, float] | None:
        """The sample's ICU stay and time origin, or None to leave it out."""
        window = self.observation_hours
        for icu_stay_id, start, end in stay.icu_stays:
            if self.time_origin == "icu":
                if end - start >= window:
                    return icu_stay_id, start
            # Up to an hour before hospital admission, as the authors' code,
            # which truncates the hour towards zero.
            elif not self._ICU_IN_WINDOW or -1 < start < window:
                return icu_stay_id, 0.0
        return None

    def _grid(self, window: pl.DataFrame) -> np.ndarray:
        """Hourly means, ``[observation_hours, features]``, NaN if unmeasured."""
        values = np.full((self.observation_hours, len(self.DYNAMIC_FEATURES)), np.nan)
        index = {name: i for i, name in enumerate(self.DYNAMIC_FEATURES)}
        hourly = (
            window.filter(pl.col("feature").is_in(list(index)))
            .with_columns(pl.col("hours").floor().cast(pl.Int64).alias("hour"))
            .group_by("hour", "feature")
            .agg(pl.col("value").mean())
        )
        for hour, feature, value in hourly.iter_rows():
            values[hour, index[feature]] = value
        return values

    def _kept_hours(self, values: np.ndarray, static: list[float]) -> np.ndarray:
        """The hours that become records (see ``min_observed_features``)."""
        observed = (~np.isnan(values)).sum(axis=1)
        if self.min_observed_features is None:
            return np.arange(len(values)) if observed.any() else np.arange(0)
        observed += sum(not np.isnan(v) for v in static)
        keep = observed > self.min_observed_features
        keep[0] = True  # as in the authors' code
        hours = np.flatnonzero(keep)
        return hours if len(hours) >= 2 else np.arange(0)

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        stays = self._hospital_stays(patient)
        if not stays:
            return []
        measurements = self._measurements(patient)
        scale = 24.0 if self.time_unit == "days" else 1.0

        samples = []
        for stay in stays:
            index = self._index(stay)
            if index is None:
                continue
            icu_stay_id, origin = index
            end = stay.end - origin
            if end <= self.observation_hours:
                continue
            window = (
                measurements.filter(
                    pl.col("hospital_stay_id") == stay.hospital_stay_id
                )
                .with_columns(pl.col("hours") - origin)
                .filter(
                    (pl.col("hours") >= 0) & (pl.col("hours") < self.observation_hours)
                )
            )
            static = self._static(patient, stay, icu_stay_id, window)
            values = self._grid(window)
            hours = self._kept_hours(values, static)
            if not len(hours):
                continue
            values = values[hours]
            # A record covers [hour, hour + 1), so it is known at its end.
            start = (
                int(hours[-1]) + 1
                if self.duration_from == "last_record"
                else self.observation_hours
            )
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "stay_id": icu_stay_id,
                    "hospital_stay_id": stay.hospital_stay_id,
                    "dynamic": {"time": hours.astype(float).tolist(), "values": values},
                    "static": static,
                    "summary": _last_values(values) + static,
                    "duration": [(end - start) / scale],
                    "event": [float(stay.died)],
                }
            )
        return samples


def _last_values(values: np.ndarray) -> list[float]:
    """The last measured value of each column, NaN when there is none."""
    last = []
    for column in values.T:
        observed = column[~np.isnan(column)]
        last.append(float(observed[-1]) if observed.size else float("nan"))
    return last


def _in_bounds(feature: str = "feature", value: str = "value") -> pl.Expr:
    """Whether a measurement is a number in its variable's plausible range."""
    low = pl.col(feature).replace_strict({k: float(v[0]) for k, v in _BOUNDS.items()})
    high = pl.col(feature).replace_strict({k: float(v[1]) for k, v in _BOUNDS.items()})
    return pl.col(value).is_not_nan() & pl.col(value).is_between(low, high)


_MEASUREMENT_SCHEMA = {
    "hospital_stay_id": pl.Int64,
    "hours": pl.Float64,
    "feature": pl.String,
    "value": pl.Float64,
}
