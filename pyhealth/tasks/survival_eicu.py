"""In-hospital survival prediction on eICU-CRD, as in TrajSurv.

Contributor: Kavish Shah (GitHub: thekavishshah)
Paper: Zeng et al., "TrajSurv: Learning Continuous Latent Trajectories from
Electronic Health Records for Trustworthy Survival Prediction", MLHC 2025
(https://arxiv.org/abs/2508.00657). The variables are those of the paper's
Appendix B.2, under the names of the authors' code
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
from .yaib_eicu import _eicu_age

# eICU lab name to variable name.
_LABS: dict[str, str] = {
    "glucose": "glucose",
    "bedside glucose": "bedside_glucose",
    "Hct": "hematocrit",
    "potassium": "potassium",
    "sodium": "sodium",
    "chloride": "chloride",
    "Hgb": "hemoglobin",
    "creatinine": "creatinine",
    "BUN": "urea_nitrogen",
    "bicarbonate": "bicarbonate",
    "anion gap": "anion_gap",
    "platelets x 1000": "platelet",
    "magnesium": "magnesium",
    "WBC x 1000": "wbc",
    "MCHC": "mchc",
    "RBC": "red_blood_cells",
    "MCH": "mch",
    "MCV": "mcv",
    "RDW": "rdw",
    "MPV": "mpv",
    "phosphate": "phosphate",
    "calcium": "calcium_total",
    "albumin": "albumin",
    "total protein": "total_protein",
    "pH": "ph",
    "PT - INR": "inr",
    "PT": "pt",
    "paO2": "po2",
    "paCO2": "pco2",
    "FiO2": "fio2",
    "total bilirubin": "bilirubin_total",
    "ALT (SGPT)": "alanine_aminotransferase",
    "AST (SGOT)": "asparate_aminotransferase",
    "alkaline phos.": "alkaline_phosphatase",
    "-lymphs": "lymphocytes",
    "-monos": "monocytes",
    "-eos": "eosinophils",
    "-basos": "basophils",
    "-polys": "neutrophils",
}
# vitalperiodic column to variable name.
_VITALS: dict[str, str] = {
    "heartrate": "heart_rate",
    "systemicsystolic": "abp_systolic",
    "systemicdiastolic": "abp_diastolic",
    "systemicmean": "abp_mean",
    "respiration": "respiratory_rate",
    "temperature": "temperature",
    "sao2": "oxygen_saturation",
}


class InHospitalSurvivalEICU(_TrajSurvSurvivalTask):
    """Time to in-hospital death from the first 36 hospital hours, eICU-CRD.

    Works with :class:`~pyhealth.datasets.eICUDataset` and gives the fields
    of :class:`~pyhealth.tasks.InHospitalSurvivalMIMIC4`, so
    :class:`~pyhealth.models.TrajSurv` and
    :class:`~pyhealth.models.SurvivalMDN` run on both. Unlike that task, it
    counts time from hospital admission, as the paper does.

    Cohort: hospital stays (``patienthealthsystemstayid``) with a known
    discharge status that last more than ``observation_hours`` hours, to
    death or discharge, and have an ICU admission within the window. That
    last rule is the authors' (their demographics come from those ICU
    stays), and keeps the ICU stay's height and weight out of the future.

    eICU gives times relative to each ICU admission; the task moves them to
    the hospital clock with ``hospitaladmitoffset`` and pools all ICU stays
    of the hospital stay. Labs can precede the ICU admission; vitals cannot.

    Each sample is one hospital stay:

    - ``dynamic``: 46 labs and vitals (:attr:`DYNAMIC_FEATURES`), as hourly
      means, a ``jagged`` series that the processor forward-fills,
      standardizes and masks. ``time`` is the hour since hospital admission.
      Hours are irregular by default, see ``min_observed_features``. The
      paper's central venous, pulmonary artery (3) and end-tidal CO2 channels
      are missing, because PyHealth's eICU config does not load them.
    - ``static``: age (``"> 89"`` becomes 90), sex (1 for male) and body mass
      index at ICU admission; missing values get indicators.
    - ``summary``: the last measured value of each variable among the records
      of ``dynamic``, then ``static``, for models that need one flat vector.
    - ``duration`` and ``event``: the time to death (``event`` 1) or hospital
      discharge (``event`` 0), in ``time_unit``.
    - ``stay_id``, the ``patientunitstayid`` of the ICU stay, and
      ``hospital_stay_id``, the ``patienthealthsystemstayid``.

    Fit the processors on the training patients only, with
    ``set_task(task, split=...)``. Requires the ``lab`` and ``vitalperiodic``
    tables.

    Args:
        observation_hours: Length of the observation window (36 in the paper).
        time_unit: ``"days"`` (default) or ``"hours"`` for ``duration``.
        time_origin: ``"hospital"`` (default, the paper) starts the window at
            hospital admission. ``"icu"`` starts it at the first ICU stay of
            at least ``observation_hours`` hours, as
            :class:`~pyhealth.tasks.InHospitalSurvivalMIMIC4` does, whenever
            that stay begins.
        duration_from: ``"last_record"`` (default, the paper) measures
            ``duration`` from the end of the last hour in ``dynamic``;
            ``"window_end"`` from the end of the window. Every patient
            survives the window, so with ``"last_record"`` a patient whose
            records stop early cannot have an event before the window ends.
        min_observed_features: Keep only hours with more than this many
            observed variables, out of the 46 hourly and 3 static ones (a
            known static variable counts in every hour). The paper also uses
            20, but out of 53 features: 51 hourly ones, five of which
            PyHealth's eICU config does not load, plus age and body mass
            index. The first hour is always kept, and a hospital stay needs
            two records. ``None`` keeps every hour of the window, measured or
            not.

    Examples:
        >>> from pyhealth.datasets import eICUDataset
        >>> from pyhealth.tasks import InHospitalSurvivalEICU
        >>> task = InHospitalSurvivalEICU()
        >>> len(task.DYNAMIC_FEATURES), task.STATIC_FEATURES
        (46, ['age', 'sex', 'bmi'])
        >>> dataset = eICUDataset(
        ...     root="/path/to/eicu-crd/2.0", tables=["lab", "vitalperiodic"],
        ... )  # doctest: +SKIP
        >>> samples = dataset.set_task(task)  # doctest: +SKIP
    """

    task_name: str = "InHospitalSurvivalEICU"
    DYNAMIC_FEATURES: ClassVar[list[str]] = [*_LABS.values(), *_VITALS.values()]
    input_schema: ClassVar[dict[str, Any]] = {
        "dynamic": _series_schema(len(DYNAMIC_FEATURES)),
        "static": _FLAT_SCHEMA,
        "summary": _FLAT_SCHEMA,
    }
    _TABLES: ClassVar[tuple[str, ...]] = ("patient", "lab", "vitalperiodic")
    _ICU_IN_WINDOW: ClassVar[bool] = True

    def _rows_read(self) -> dict[str, pl.Expr]:
        return {"lab": pl.col("lab/labname").is_in(list(_LABS))}

    @staticmethod
    def _icu_stays(patient: Any) -> pl.DataFrame:
        """ICU stays with their hours on the hospital clock."""

        def hours(column: str) -> pl.Expr:
            return pl.col(f"patient/{column}").cast(pl.Float64, strict=False) / 60

        admit = hours("hospitaladmitoffset")  # relative to ICU admission
        return (
            patient.get_events(event_type="patient", return_df=True)
            .select(
                pl.col("patient/patienthealthsystemstayid")
                .cast(pl.Int64)
                .alias("hospital_stay_id"),
                pl.col("patient/patientunitstayid").cast(pl.Int64).alias("stay_id"),
                (-admit).alias("start"),
                (hours("unitdischargeoffset") - admit).alias("stop"),
                (hours("hospitaldischargeoffset") - admit).alias("end"),
                pl.col("patient/hospitaldischargestatus")
                .str.strip_chars()
                .alias("status"),
            )
            .drop_nulls(["hospital_stay_id", "stay_id", "start"])
            .sort("start", "stay_id")
        )

    def _hospital_stays(self, patient: Any) -> list[_HospitalStay]:
        stays = []
        icu = self._icu_stays(patient)
        for _, group in icu.group_by("hospital_stay_id", maintain_order=True):
            known = group.drop_nulls("end").filter(
                pl.col("status").is_in(["Alive", "Expired"])
            )
            if known.height == 0:
                continue
            first = known.row(0, named=True)
            stays.append(
                _HospitalStay(
                    first["hospital_stay_id"],
                    first["end"],
                    first["status"] == "Expired",
                    list(
                        group.drop_nulls("stop")
                        .select("stay_id", "start", "stop")
                        .iter_rows()
                    ),
                )
            )
        return stays

    def _measurements(self, patient: Any) -> pl.DataFrame:
        frames = [pl.DataFrame(schema=_MEASUREMENT_SCHEMA)]
        stays = self._icu_stays(patient).select("stay_id", "hospital_stay_id", "start")
        lab = patient.get_events(event_type="lab", return_df=True)
        if lab.height:
            name = pl.col("lab/labname")
            unit = pl.col("lab/labmeasurenameinterface").str.to_lowercase()
            unit = unit.fill_null("")
            value = pl.col("lab/labresult").cast(pl.Float64, strict=False)
            # Unit handling as in PyHealth's YAIB eICU tasks.
            frames.append(
                lab.filter(name.is_in(list(_LABS)))
                .filter(~((name == "FiO2") & unit.str.contains("mm(hg)", literal=True)))
                .select(
                    pl.col("lab/patientunitstayid").cast(pl.Int64).alias("stay_id"),
                    pl.col("lab/labresultoffset")
                    .cast(pl.Float64, strict=False)
                    .alias("offset"),
                    name.replace_strict(_LABS).alias("feature"),
                    pl.when((name == "calcium") & unit.str.contains("mmol/l"))
                    .then(value * 4.0)
                    .when((name == "magnesium") & unit.str.contains("meq/l"))
                    .then(value / 1.215)
                    .otherwise(value)
                    .alias("value"),
                )
            )
        vitals = patient.get_events(event_type="vitalperiodic", return_df=True)
        if vitals.height:
            frames.append(
                vitals.select(
                    pl.col("vitalperiodic/patientunitstayid")
                    .cast(pl.Int64)
                    .alias("stay_id"),
                    pl.col("vitalperiodic/observationoffset")
                    .cast(pl.Float64, strict=False)
                    .alias("offset"),
                    *(
                        pl.col(f"vitalperiodic/{column}")
                        .cast(pl.Float64, strict=False)
                        .alias(feature)
                        for column, feature in _VITALS.items()
                    ),
                ).unpivot(
                    index=["stay_id", "offset"],
                    variable_name="feature",
                    value_name="value",
                )
            )
        return pl.concat(
            [
                frames[0],
                *(
                    frame.join(stays, on="stay_id")
                    .with_columns(
                        (pl.col("offset") / 60 + pl.col("start")).alias("hours")
                    )
                    .select(list(_MEASUREMENT_SCHEMA))
                    .drop_nulls()
                    .filter(_in_bounds())
                    for frame in frames[1:]
                ),
            ]
        )

    def _static(
        self, patient: Any, stay: _HospitalStay, icu_stay_id: int, window: pl.DataFrame
    ) -> list[float]:
        gender, age, height, weight = (
            patient.get_events(event_type="patient", return_df=True)
            .filter(
                pl.col("patient/patientunitstayid").cast(pl.Int64) == icu_stay_id
            )
            .select(
                "patient/gender",
                "patient/age",
                pl.col("patient/admissionheight").cast(pl.Float64, strict=False),
                pl.col("patient/admissionweight").cast(pl.Float64, strict=False),
            )
            .row(0)
        )
        nan = float("nan")
        bmi = _body_mass_index(
            nan if height is None else height, nan if weight is None else weight
        )
        sex = {"Male": 1.0, "Female": 0.0}.get(str(gender).strip(), nan)
        return [_eicu_age(age), sex, bmi]
