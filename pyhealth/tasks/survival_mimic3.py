"""In-hospital survival prediction on MIMIC-III, as in TrajSurv.

Contributor: Kavish Shah (GitHub: thekavishshah)
Paper: Zeng et al., "TrajSurv: Learning Continuous Latent Trajectories from
Electronic Health Records for Trustworthy Survival Prediction", MLHC 2025
(https://arxiv.org/abs/2508.00657). The item IDs come from the authors' code
(https://github.com/zengsihang/TrajSurv, MIT License, Copyright (c) 2026
Sihang Zeng).

Hourly labs and vitals of the first 36 hours after hospital admission predict
the time to in-hospital death, censored at hospital discharge.
"""

from __future__ import annotations

from typing import Any, ClassVar

import polars as pl

from ._trajsurv_survival import (
    _FLAT_SCHEMA,
    _MEASUREMENT_SCHEMA,
    _body_mass_index,
    _HospitalStay,
    _in_bounds,
    _series_schema,
    _TrajSurvSurvivalTask,
)
from .yaib_mimic4 import _parse_time

_LAB_ITEMS: dict[str, tuple[int, ...]] = {
    "glucose": (50809, 50931),
    "hematocrit": (50810, 51221),
    "potassium": (50971,),
    "sodium": (50983,),
    "chloride": (50902,),
    "hemoglobin": (50811, 51222),
    "creatinine": (50912,),
    "urea_nitrogen": (51006,),
    "bicarbonate": (50882,),
    "anion_gap": (50868,),
    "platelet": (51265,),
    "magnesium": (50960,),
    "wbc": (51300, 51301),
    "mchc": (51249,),
    "red_blood_cells": (51279,),
    "mch": (51248,),
    "mcv": (51250,),
    "rdw": (51277,),
    "phosphate": (50970,),
    "calcium_total": (50893,),
    "ph": (50820,),
    "ptt": (51275,),
    "inr": (51237,),
    "pt": (51274,),
    "calculated_total_co2": (50804,),
    "base_excess": (50802,),
    "po2": (50821,),
    "pco2": (50818,),
    "lactate": (50813,),
    "free_calcium": (50808,),
    "bilirubin_total": (50885,),
    "alanine_aminotransferase": (50861,),
    "asparate_aminotransferase": (50878,),
    "alkaline_phosphatase": (50863,),
    "potassium_whole_blood": (50822,),
    "lymphocytes": (51244,),
    "monocytes": (51254,),
    "eosinophils": (51200,),
    "basophils": (51146,),
}
# Fahrenheit twin of the authors' Celsius item 223762; converted below.
_TEMPERATURE_F = 223761
# MetaVision items, so stays charted in CareVue have none of these.
_CHART_ITEMS: dict[str, tuple[int, ...]] = {
    "heart_rate": (220045,),
    "abp_systolic": (220050, 220179),
    "abp_diastolic": (220051, 220180),
    "abp_mean": (220052, 220181),
    "pap_systolic": (220059,),
    "pap_diastolic": (220060,),
    "pap_mean": (220061,),
    "cvp": (220074,),
    "respiratory_rate": (220210, 224690),
    "temperature": (223762, _TEMPERATURE_F),
    "oxygen_saturation": (220277,),
}
_BODY_ITEMS: dict[str, tuple[int, ...]] = {
    "weight": (226512,),  # admission weight, kg
    "height": (226730,),  # cm
}
_ITEMS: dict[str, dict[str, str]] = {
    "labevents": {str(i): name for name, ids in _LAB_ITEMS.items() for i in ids},
    "chartevents": {
        str(i): name
        for name, ids in {**_CHART_ITEMS, **_BODY_ITEMS}.items()
        for i in ids
    },
}


class InHospitalSurvivalMIMIC3(_TrajSurvSurvivalTask):
    """Time to in-hospital death from the first 36 hospital hours, MIMIC-III.

    Works with :class:`~pyhealth.datasets.MIMIC3Dataset` and gives the fields
    of :class:`~pyhealth.tasks.InHospitalSurvivalMIMIC4`, so
    :class:`~pyhealth.models.TrajSurv` and
    :class:`~pyhealth.models.SurvivalMDN` run on both. Unlike that task, it
    counts time from hospital admission, as the paper does.

    Cohort: hospital admissions that are not ``NEWBORN``, have a MetaVision
    ICU stay (``dbsource`` is ``metavision``) and last more than
    ``observation_hours`` hours, to death or discharge. As in the authors'
    code, the ICU stay may start after the window; such an admission has labs
    only. The paper sets no age limit.

    Each sample is one hospital admission:

    - ``dynamic``: 50 labs and vitals (:attr:`DYNAMIC_FEATURES`), as hourly
      means, a ``jagged`` series that the processor forward-fills,
      standardizes and masks. ``time`` is the hour since hospital admission.
      Hours are irregular by default, see ``min_observed_features``.
    - ``static``: age at admission (above 89 becomes 90), sex (1 for male)
      and body mass index from the height and admission weight charted inside
      the window; missing values get indicators.
    - ``summary``: the last measured value of each variable among the records
      of ``dynamic``, then ``static``, for models that need one flat vector.
    - ``duration`` and ``event``: the time to death (``event`` 1) or hospital
      discharge (``event`` 0), in ``time_unit``.
    - ``stay_id``, the ICU stay, and ``hospital_stay_id``, the ``hadm_id``.

    Fit the processors on the training patients only, with
    ``set_task(task, split=...)``. Requires the ``labevents`` and
    ``chartevents`` tables. Lab rows without a ``hadm_id`` are not used.

    Args:
        observation_hours: Length of the observation window (36 in the paper).
        time_unit: ``"days"`` (default) or ``"hours"`` for ``duration``.
        time_origin: ``"hospital"`` (default, the paper) starts the window at
            hospital admission. ``"icu"`` starts it at the first ICU stay of
            at least ``observation_hours`` hours, as
            :class:`~pyhealth.tasks.InHospitalSurvivalMIMIC4` does.
        duration_from: ``"last_record"`` (default, the paper) measures
            ``duration`` from the end of the last hour in ``dynamic``;
            ``"window_end"`` from the end of the window. Every patient
            survives the window, so with ``"last_record"`` a patient whose
            records stop early cannot have an event before the window ends.
        min_observed_features: Keep only hours with more than this many
            observed variables, static ones included (20 in the paper). The
            first hour is always kept, and an admission needs two records.
            ``None`` keeps every hour of the window, measured or not (the
            paper's Appendix A.5 reports a C-index of 0.806 against 0.803).

    Examples:
        >>> from pyhealth.datasets import MIMIC3Dataset
        >>> from pyhealth.tasks import InHospitalSurvivalMIMIC3
        >>> task = InHospitalSurvivalMIMIC3()
        >>> len(task.DYNAMIC_FEATURES), task.STATIC_FEATURES
        (50, ['age', 'sex', 'bmi'])
        >>> dataset = MIMIC3Dataset(
        ...     root="/path/to/mimic-iii/1.4",
        ...     tables=["labevents", "chartevents"],
        ... )  # doctest: +SKIP
        >>> samples = dataset.set_task(task)  # doctest: +SKIP
    """

    task_name: str = "InHospitalSurvivalMIMIC3"
    DYNAMIC_FEATURES: ClassVar[list[str]] = [*_LAB_ITEMS, *_CHART_ITEMS]
    input_schema: ClassVar[dict[str, Any]] = {
        "dynamic": _series_schema(len(DYNAMIC_FEATURES)),
        "static": _FLAT_SCHEMA,
        "summary": _FLAT_SCHEMA,
    }
    _TABLES: ClassVar[tuple[str, ...]] = (
        "patients",
        "admissions",
        "icustays",
        "labevents",
        "chartevents",
    )

    def _rows_read(self) -> dict[str, pl.Expr]:
        return {
            table: pl.col(f"{table}/itemid").is_in(list(items))
            for table, items in _ITEMS.items()
        }

    @staticmethod
    def _admissions(patient: Any) -> pl.DataFrame:
        return patient.get_events(event_type="admissions", return_df=True).select(
            pl.col("admissions/hadm_id").cast(pl.Int64).alias("hospital_stay_id"),
            pl.col("timestamp").alias("admittime"),
            pl.col("admissions/admission_type").alias("type"),
            _parse_time("admissions/dischtime").alias("dischtime"),
            _parse_time("admissions/deathtime").alias("deathtime"),
        )

    def _hospital_stays(self, patient: Any) -> list[_HospitalStay]:
        icu = patient.get_events(event_type="icustays", return_df=True)
        if icu.height == 0:
            return []
        icu = icu.filter(pl.col("icustays/dbsource") == "metavision").select(
            pl.col("icustays/hadm_id").cast(pl.Int64),
            pl.col("icustays/icustay_id").cast(pl.Int64),
            pl.col("timestamp").alias("intime"),
            _parse_time("icustays/outtime").alias("outtime"),
        )
        icu = icu.drop_nulls().sort("intime")
        stays = []
        for hadm_id, admittime, kind, dischtime, deathtime in (
            self._admissions(patient).sort("admittime").iter_rows()
        ):
            end = deathtime or dischtime
            if kind == "NEWBORN" or admittime is None or end is None:
                continue
            icu_stays = [
                (stay_id, _hours(intime, admittime), _hours(outtime, admittime))
                for icu_hadm_id, stay_id, intime, outtime in icu.iter_rows()
                if icu_hadm_id == hadm_id
            ]
            if icu_stays:
                hours = _hours(end, admittime)
                stays.append(
                    _HospitalStay(hadm_id, hours, deathtime is not None, icu_stays)
                )
        return stays

    def _measurements(self, patient: Any) -> pl.DataFrame:
        frames = [pl.DataFrame(schema=_MEASUREMENT_SCHEMA)]
        admissions = self._admissions(patient).select("hospital_stay_id", "admittime")
        for table, items in _ITEMS.items():
            events = patient.get_events(event_type=table, return_df=True)
            if events.height == 0:
                continue
            item, value = f"{table}/itemid", pl.col(f"{table}/valuenum")
            value = value.cast(pl.Float64, strict=False)
            frames.append(
                events.filter(pl.col(item).is_in(list(items)))
                .select(
                    pl.col(f"{table}/hadm_id")
                    .cast(pl.Float64, strict=False)
                    .cast(pl.Int64)
                    .alias("hospital_stay_id"),
                    "timestamp",
                    pl.col(item).replace_strict(items).alias("feature"),
                    pl.when(pl.col(item) == str(_TEMPERATURE_F))
                    .then((value - 32) * 5 / 9)
                    .otherwise(value)
                    .alias("value"),
                )
                .join(admissions, on="hospital_stay_id")
                .with_columns(
                    (
                        (pl.col("timestamp") - pl.col("admittime"))
                        .dt.total_seconds()
                        .cast(pl.Float64)
                        / 3600
                    ).alias("hours")
                )
                .select(list(_MEASUREMENT_SCHEMA))
                .drop_nulls()
                .filter(_in_bounds())
            )
        return pl.concat(frames)

    def _static(
        self, patient: Any, stay: _HospitalStay, icu_stay_id: int, window: pl.DataFrame
    ) -> list[float]:
        gender, dob = (
            patient.get_events(event_type="patients", return_df=True)
            .select("patients/gender", _parse_time("patients/dob"))
            .row(0)
        )
        admittime = dict(
            self._admissions(patient).select("hospital_stay_id", "admittime").iter_rows()
        )[stay.hospital_stay_id]
        age = float("nan")
        if dob is not None:
            # MIMIC-III shifts the birth date of patients over 89 by 300 years.
            years = _hours(admittime, dob) / (24 * 365.25)
            age = 90.0 if years > 89 else float(int(years))
        body = dict(
            window.filter(pl.col("feature").is_in(list(_BODY_ITEMS)))
            .group_by("feature")
            .agg(pl.col("value").median())
            .iter_rows()
        )
        bmi = _body_mass_index(
            body.get("height", float("nan")), body.get("weight", float("nan"))
        )
        return [age, {"M": 1.0, "F": 0.0}.get(gender, float("nan")), bmi]


def _hours(time: Any, origin: Any) -> float:
    return (time - origin).total_seconds() / 3600
