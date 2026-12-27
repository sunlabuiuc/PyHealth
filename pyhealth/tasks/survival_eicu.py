"""In-hospital survival prediction from the first ICU hours on eICU-CRD.

The survival setting of TrajSurv (Zeng et al., MLHC 2025,
https://arxiv.org/abs/2508.00657) on eICU, one of the paper's two datasets,
built like :class:`~pyhealth.tasks.InHospitalSurvivalMIMIC4`: hourly labs and
vitals over the first 36 hours predict the time to in-hospital death,
censored at hospital discharge.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import polars as pl

from .yaib_eicu import _YAIBEICUTask

_FLAT = (
    "tensor",
    {
        "normalization": "zscore",
        "missing_indicators": True,
        "impute_strategy": "zero",
    },
)


class InHospitalSurvivalEICU(_YAIBEICUTask):
    """Time to in-hospital death after the first 36 ICU hours, on eICU-CRD.

    Works with :class:`~pyhealth.datasets.eICUDataset`. The fields are those
    of :class:`~pyhealth.tasks.InHospitalSurvivalMIMIC4`: ``dynamic``,
    ``static``, ``summary``, ``duration`` and ``event``. Cohort: the YAIB
    eICU base cohort, ICU stays of at least ``observation_hours`` hours, the
    first such stay of each hospital admission
    (``patienthealthsystemstayid``). Stays that end in the hospital within
    the observation window, or have no hospital discharge status, are dropped.

    Args:
        observation_hours: Length of the observation window (36 in TrajSurv).
        time_unit: ``"days"`` (default) or ``"hours"`` for ``duration``.

    Examples:
        >>> from pyhealth.tasks.survival_eicu import InHospitalSurvivalEICU
        >>> InHospitalSurvivalEICU().observation_hours
        36
    """

    task_name: str = "InHospitalSurvivalEICU"
    input_schema: ClassVar[dict[str, Any]] = {
        "dynamic": _YAIBEICUTask.input_schema["dynamic"],
        "static": _FLAT,
        "summary": _FLAT,
    }
    output_schema: ClassVar[dict[str, Any]] = {"duration": "tensor", "event": "tensor"}

    def __init__(self, observation_hours: int = 36, time_unit: str = "days") -> None:
        super().__init__()
        if observation_hours < 2:
            raise ValueError("observation_hours must be at least 2")
        if time_unit not in ("days", "hours"):
            raise ValueError("time_unit must be 'days' or 'hours'")
        self.observation_hours = int(observation_hours)
        self.time_unit = time_unit

    @staticmethod
    def _outcomes(patient: Any) -> dict[int, tuple[int, float, float, bool]]:
        """Per ICU stay: hospital stay ID, admission and end hour, death.

        Hours count from ICU admission, so hospital admission is usually
        negative. Stays without a known outcome are left out.
        """
        events = patient.get_events(event_type="patient", return_df=True)
        outcomes = {}
        for stay_id, hospital_stay, admit, discharge, status in events.select(
            pl.col("patient/patientunitstayid").cast(pl.Int64),
            pl.col("patient/patienthealthsystemstayid").cast(pl.Int64),
            pl.col("patient/hospitaladmitoffset").cast(pl.Float64, strict=False),
            pl.col("patient/hospitaldischargeoffset").cast(pl.Float64, strict=False),
            pl.col("patient/hospitaldischargestatus"),
        ).iter_rows():
            died = {"Expired": True, "Alive": False}.get(str(status).strip())
            if died is None or admit is None or discharge is None:
                continue
            outcomes[stay_id] = (hospital_stay, admit / 60, discharge / 60, died)
        return outcomes

    @staticmethod
    def _summary(values: np.ndarray, static: list[float]) -> list[float]:
        """The last measured value of each hourly variable, then ``static``."""
        last = np.full(values.shape[1], np.nan)
        for feature in range(values.shape[1]):
            observed = values[~np.isnan(values[:, feature]), feature]
            if observed.size:
                last[feature] = observed[-1]
        return [float(v) for v in last] + [float(v) for v in static]

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        all_stays = self._stays(patient)
        if all_stays.height == 0:
            return []
        stays, hourly, static = self._base_cohort(patient, all_stays)
        outcomes = self._outcomes(patient)
        scale = 24.0 if self.time_unit == "days" else 1.0

        eligible = []
        for stay_id, los_hours in stays.select("stay_id", "los_hours").iter_rows():
            if los_hours < self.observation_hours or stay_id not in outcomes:
                continue
            hospital_stay, admit, end, died = outcomes[stay_id]
            if end > self.observation_hours:
                # The earliest ICU stay is the closest to hospital admission.
                eligible.append((hospital_stay, -admit, stay_id, end, died))

        samples, seen = [], set()
        for hospital_stay, _, stay_id, end, died in sorted(eligible):
            if hospital_stay in seen:
                continue
            seen.add(hospital_stay)
            dynamic = self._dynamic(hourly, stay_id, self.observation_hours - 1)
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "stay_id": stay_id,
                    "dynamic": dynamic,
                    "static": static[stay_id],
                    "summary": self._summary(dynamic["values"], static[stay_id]),
                    "duration": [(end - self.observation_hours) / scale],
                    "event": [float(died)],
                }
            )
        return samples
