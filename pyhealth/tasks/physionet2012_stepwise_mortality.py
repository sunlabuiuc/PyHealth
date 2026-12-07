"""Step-wise mortality inputs on the PhysioNet 2012 ICU data.

Authors: Dheer Toprani, Jun Ou (Georgia Tech, CSE 6250 project).

The input layout follows the step-wise embedding model of Kuznetsova et al.,
"On the Importance of Step-wise Embeddings for Heterogeneous Clinical
Time-Series", ML4H 2023,
https://proceedings.mlr.press/v225/kuznetsova23a.html: the first 48 hours of an
ICU stay become an hourly grid of the 36 series of
:data:`MORTALITY_VARIABLES`, the series are grouped by organ system into
:data:`ORGAN_GROUPS` so each group can be embedded as one step, and the label is
in-hospital death.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
import polars as pl

from .physionet2012_inhospital_mortality import (
    MORTALITY_VARIABLES,
    PhysioNet2012InHospitalMortality,
    build_mortality_sample,
)

ORGAN_GROUPS: dict[str, tuple[str, ...]] = {
    "nervous": ("GCS",),
    "circulatory": (
        "HR",
        "SysABP",
        "MAP",
        "DiasABP",
        "NISysABP",
        "NIMAP",
        "NIDiasABP",
        "Lactate",
        "TroponinI",
        "TroponinT",
    ),
    "hematologic": ("HCT", "Platelets"),
    "immune": ("WBC",),
    "liver": ("ALP", "ALT", "AST", "Albumin", "Bilirubin"),
    "pulmonary": ("RespRate", "FiO2", "SaO2", "PaO2", "PaCO2", "pH"),
    "renal": ("Creatinine", "BUN", "Urine", "Na", "K", "Mg", "HCO3"),
    "other": ("Weight", "Glucose", "Temp", "Cholesterol"),
}
"""The 36 series grouped by organ system, in the paper's spirit.

The groups drive the step-wise embedding: one embedding per organ system, read
out in this order. ``MechVent`` is absent: the upstream
:data:`MORTALITY_VARIABLES` already leaves out the ventilation state.

The authors do not publish their ``feature_meta.json``, so these assignments
are judgement calls where a series fits more than one system:

* ``pH``, ``FiO2``, ``SaO2``, ``PaO2``, ``PaCO2`` and ``RespRate`` are
  pulmonary (blood gases and ventilation).
* ``Albumin`` is liver (synthesis) and ``Bilirubin`` is liver (clearance).
* ``Lactate`` and the troponins are circulatory (perfusion and cardiac injury).
* The electrolytes ``Na``, ``K``, ``Mg`` and ``HCO3`` stay with ``renal``,
  together with ``BUN``, ``Creatinine`` and ``Urine``: they are managed as one
  renal panel clinically.
* ``Weight``, ``Glucose``, ``Temp`` and ``Cholesterol`` are general state, not
  an organ panel, and form ``other``.
"""

assert sorted(v for vs in ORGAN_GROUPS.values() for v in vs) == sorted(
    MORTALITY_VARIABLES
), "ORGAN_GROUPS must partition MORTALITY_VARIABLES exactly"


def group_indices(
    variables: Sequence[str] = MORTALITY_VARIABLES,
) -> dict[str, list[int]]:
    """Column indices of each organ group in ``variables``.

    Args:
        variables: Measurement columns in model order.

    Returns:
        One list of column indices per organ group; a group member absent from
        ``variables`` is skipped, so a partial list yields empty groups for the
        organs it does not cover. Filter empty groups out before passing the
        dict to :class:`~pyhealth.models.StepWiseEncoder`, which rejects them.

    Examples:
        >>> group_indices(["GCS", "HR"])["nervous"]
        [0]
        >>> group_indices([])["renal"]
        []
    """
    column = {v: i for i, v in enumerate(variables)}
    return {
        group: [column[v] for v in members if v in column]
        for group, members in ORGAN_GROUPS.items()
    }


class StepWiseMortality(PhysioNet2012InHospitalMortality):
    """Mortality inputs for the step-wise model: dense hourly grid, no event stream.

    Works with :class:`~pyhealth.datasets.PhysioNet2012Dataset`. Differs from
    :class:`PhysioNet2012InHospitalMortality` in three ways:

    * every observation with a negative value is dropped before the hourly grid
      is built. Set A has 24 negative ``Temp`` rows (23 at -17.8, one at -12.5;
      likely unit or entry errors), and the 15 training-split rows still enter
      the upstream normalization statistics;
    * the input schema is only ``measurements``, ``observed`` and ``static``:
      the lab-event stream and the padding mask are not model inputs here;
    * the variable order is fixed to :data:`MORTALITY_VARIABLES`, which is the
      order :data:`ORGAN_GROUPS` indexes, so :func:`group_indices` matches the
      grid columns.

    Normalization is the upstream path: pass ``center`` and ``scale`` computed
    on training stays only. Other upstream options pass through, except that
    the variable order is fixed to :data:`MORTALITY_VARIABLES`, so the
    feature-group and variable-list options must keep the default 36 series.

    Args:
        center: Per-variable median for normalization; ``None`` keeps raw
            values. Required together with ``scale``.
        scale: Per-variable ``p95 - p5``; a zero scale zeroes the variable.
        observation_hours: Hours of the stay used as input.
        **kwargs: Remaining :class:`PhysioNet2012InHospitalMortality` options
            (``icu_types``, ``height_fill``, ...).

    Raises:
        ValueError: If an option changes the set or order of the 36 variables.

    Examples:
        >>> from pyhealth.datasets import PhysioNet2012Dataset
        >>> from pyhealth.tasks import StepWiseMortality
        >>> dataset = PhysioNet2012Dataset(root="data/physionet2012")  # doctest: +SKIP
        >>> samples = dataset.set_task(StepWiseMortality())  # doctest: +SKIP
        >>> samples[0]["measurements"].shape  # doctest: +SKIP
        torch.Size([48, 36])
    """

    task_name: str = "PhysioNet2012StepWiseMortality"
    input_schema: ClassVar[dict[str, Any]] = {
        "measurements": "tensor",
        "observed": "tensor",
        "static": "tensor",
    }

    def __init__(
        self,
        center: Mapping[str, float] | None = None,
        scale: Mapping[str, float] | None = None,
        observation_hours: int = 48,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            center=center,
            scale=scale,
            observation_hours=observation_hours,
            **kwargs,
        )
        if self.variables != list(MORTALITY_VARIABLES):
            raise ValueError(
                "StepWiseMortality fixes the 36 MORTALITY_VARIABLES and their "
                "order (the order ORGAN_GROUPS indexes); do not override the "
                "feature groups or variable lists."
            )

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        infos = patient.get_events(event_type="patients")
        if not infos:
            return []
        info = infos[0]
        try:
            label = int(float(info.in_hospital_death))
        except (TypeError, ValueError):
            return []  # outcome unknown
        if label not in (0, 1):
            return []
        if self.icu_types is not None:
            try:
                icu_type = int(float(info.icutype))
            except (TypeError, ValueError):
                return []
            if icu_type not in self.icu_types:
                return []

        events = patient.get_events(event_type="events", return_df=True)
        if events.height == 0:
            return []
        minutes = events["events/minutes"].cast(pl.Int64).to_numpy()
        parameters = events["events/parameter"].to_list()
        values = events["events/value"].cast(pl.Float64).to_numpy()
        usable = np.isfinite(values) & (values >= 0)
        sample = build_mortality_sample(
            minutes[usable],
            [p for p, keep in zip(parameters, usable) if keep],
            values[usable],
            variables=self.variables,
            lab_variables=self.lab_variables if self.use_labs else [],
            center=self.center,
            scale=self.scale,
            observation_hours=self.observation_hours,
            max_events=self.max_events,
            max_events_per_variable=self.max_events_per_variable,
            clip=self.clip,
        )
        if sample is None:
            return []
        return [
            {
                "patient_id": patient.patient_id,
                "measurements": sample["measurements"],
                "observed": sample["observed"],
                "static": self._static(info),
                "mortality": label,
            }
        ]
