"""ICU mortality on eICU with the FedWeight features, one sample per stay.

FedWeight trains a mortality model across hospitals without moving their data.
Each stay keeps its ``hospital_id``, so the samples can be split into sites;
see :class:`~pyhealth.models.FedWeight` and
:func:`~pyhealth.models.fedweight.train_fedweight`.

References:
    Zhu H., Bai J., Li N., et al. FedWeight: mitigating covariate shift of
    federated learning on electronic health records data through patients
    re-weighting. npj Digital Medicine 8, 286 (2025).
    https://doi.org/10.1038/s41746-025-01661-8

    Source code: https://github.com/li-lab-mcgill/FedWeight
"""

import math
from typing import Any, ClassVar

from .base_task import BaseTask

#: Minutes of the stay the features come from; the label is death after it.
WINDOW_MINUTES = 48 * 60
#: Twelve common eICU labs. The paper's twelve are in its Supplementary Table 4.
DEFAULT_LABS = (
    "BUN",
    "creatinine",
    "glucose",
    "sodium",
    "potassium",
    "chloride",
    "bicarbonate",
    "calcium",
    "Hgb",
    "WBC x 1000",
    "platelets x 1000",
    "lactate",
)
#: Upper age of each bin but the last, as in the paper: <30, 30-39, ..., >89.
AGE_EDGES = (30, 40, 50, 60, 70, 80, 90)
#: Upper BMI of each group but the last: <18.5, 18.5-24.9, 25-29.9, >=30.
BMI_EDGES = (18.5, 25.0, 30.0)
ETHNICITIES = (
    "Caucasian",
    "African American",
    "Hispanic",
    "Asian",
    "Native American",
)


def _number(value: Any) -> float | None:
    """Reads a number that the loader keeps as a string; ``None`` if absent."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _bin(value: float, edges: tuple[float, ...]) -> int:
    return sum(value >= edge for edge in edges)


def _age(value: Any) -> float | None:
    """Reads an eICU age, where everyone over 89 is ``"> 89"``."""
    if isinstance(value, str) and value.strip() == "> 89":
        return 90.0
    return _number(value)


class FedWeightMortalityEICU(BaseTask):
    """Mortality after 48 hours in the ICU, with FedWeight's features.

    Works with :class:`~pyhealth.datasets.eICUDataset` loaded with the
    ``medication`` and ``lab`` tables.

    Following the paper, each ICU stay that lasts at least 48 hours is a
    sample. Its features come from those first 48 hours and the label is
    whether the patient died in the ICU (``unitdischargestatus``; the paper
    calls it ICU mortality without naming the field):

    * ``codes``: the drugs started in the window, as ``drug:<HICL code>``
      (the paper uses HICL codes to fill in missing drug names; eICU leaves
      about a third of the names empty), and the demographics, as in the
      paper: ``age:<bin>`` (<30, 30-39, ..., 80-89, >89), ``sex:<Male or
      Female>``, ``bmi:<group>`` (<18.5, 18.5-24.9, 25-29.9, >=30) and
      ``ethnicity:<group>`` (five groups).
    * ``labs``: the mean of each lab in ``labs`` over the window. The
      processor standardizes them on the samples it is fitted on, as the paper
      normalizes its labs, and fills unmeasured ones with the mean (zero).
    * ``hospital_id``: the hospital, for splitting the samples into sites.

    The paper drops stays with missing demographics. Here a stay needs an age
    and a sex, and leaves out the BMI or ethnicity token when they are
    unknown. The paper maps drugs to a 237-drug reference panel shared by
    eICU and MIMIC-III; within eICU the HICL codes are already shared.

    Args:
        labs: Lab names, as in the ``labname`` column, in feature order.

    Attributes:
        task_name (str): The name of the task.
        input_schema (dict[str, Any]): ``codes`` (multi-hot) and ``labs``
            (standardized tensor).
        output_schema (dict[str, str]): ``mortality``, binary.

    Examples:
        >>> from pyhealth.tasks import FedWeightMortalityEICU
        >>> task = FedWeightMortalityEICU(labs=("BUN", "lactate"))
        >>> task.labs
        ('BUN', 'lactate')
        >>> from pyhealth.datasets import eICUDataset
        >>> dataset = eICUDataset(  # doctest: +SKIP
        ...     root="/path/to/eicu-crd/2.0", tables=["medication", "lab"]
        ... )
        >>> samples = dataset.set_task(task)  # doctest: +SKIP
    """

    task_name: str = "FedWeightMortalityEICU"
    input_schema: ClassVar[dict[str, Any]] = {
        "codes": "multi_hot",
        "labs": ("tensor", {"normalization": "zscore", "impute_strategy": "zero"}),
    }
    output_schema: ClassVar[dict[str, str]] = {"mortality": "binary"}

    def __init__(self, labs: tuple[str, ...] = DEFAULT_LABS) -> None:
        if not labs:
            raise ValueError("labs needs at least one lab name.")
        if len(set(labs)) != len(labs):
            raise ValueError(f"labs has repeated names: {list(labs)}.")
        self.labs = tuple(labs)

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Builds one sample per eligible ICU stay of the patient.

        Args:
            patient: A patient of an :class:`~pyhealth.datasets.eICUDataset`.

        Returns:
            Samples with ``patient_id``, ``visit_id`` (the stay),
            ``hospital_id``, ``codes``, ``labs`` and ``mortality``.
        """
        drugs = self._by_stay(patient, "medication")
        lab_rows = self._by_stay(patient, "lab")
        samples = []
        for stay in patient.get_events(event_type="patient"):
            sample = self._sample(stay, drugs, lab_rows)
            if sample is not None:
                samples.append({"patient_id": patient.patient_id, **sample})
        return samples

    @staticmethod
    def _by_stay(patient: Any, table: str) -> dict[str, list[Any]]:
        """Groups a table's events by ``patientunitstayid``."""
        rows: dict[str, list[Any]] = {}
        for event in patient.get_events(event_type=table):
            stay_id = getattr(event, "patientunitstayid", None)
            if stay_id is not None:
                rows.setdefault(str(stay_id), []).append(event)
        return rows

    def _sample(
        self,
        stay: Any,
        drugs: dict[str, list[Any]],
        lab_rows: dict[str, list[Any]],
    ) -> dict[str, Any] | None:
        """Builds the sample of one stay, or ``None`` if it is not eligible."""
        stay_id = getattr(stay, "patientunitstayid", None)
        stay_id = "" if stay_id is None else str(stay_id)
        status = getattr(stay, "unitdischargestatus", None)
        length = _number(getattr(stay, "unitdischargeoffset", None))
        hospital = getattr(stay, "hospitalid", None)
        age = _age(getattr(stay, "age", None))
        sex = getattr(stay, "gender", None)
        eligible = (
            stay_id
            and status in ("Alive", "Expired")
            and length is not None
            and length >= WINDOW_MINUTES
            and hospital is not None
            and age is not None
            and sex in ("Male", "Female")
        )
        if not eligible:
            return None

        codes = [f"age:{_bin(age, AGE_EDGES)}", f"sex:{sex}"]
        weight = _number(getattr(stay, "admissionweight", None))
        height = _number(getattr(stay, "admissionheight", None))
        if weight and height and weight > 0 and height > 0:
            codes.append(f"bmi:{_bin(weight / (height / 100) ** 2, BMI_EDGES)}")
        ethnicity = getattr(stay, "ethnicity", None)
        if ethnicity in ETHNICITIES:
            codes.append(f"ethnicity:{ethnicity}")
        codes.extend(sorted(self._drugs(drugs.get(stay_id, []))))
        return {
            "visit_id": stay_id,
            "hospital_id": str(hospital),
            "codes": codes,
            "labs": self._labs(lab_rows.get(stay_id, [])),
            "mortality": int(status == "Expired"),
        }

    @staticmethod
    def _in_window(offset: Any) -> bool:
        minutes = _number(offset)
        return minutes is not None and 0 <= minutes < WINDOW_MINUTES

    def _drugs(self, events: list[Any]) -> set[str]:
        """HICL codes of the drugs started in the window and not cancelled."""
        codes = set()
        for event in events:
            if getattr(event, "drugordercancelled", None) == "Yes":
                continue
            hicl = _number(getattr(event, "drughiclseqno", None))
            if (
                hicl is not None
                and hicl > 0
                and self._in_window(getattr(event, "drugstartoffset", None))
            ):
                codes.add(f"drug:{int(hicl)}")
        return codes

    def _labs(self, events: list[Any]) -> list[float]:
        """Mean of each lab over the window, ``nan`` where none was taken."""
        values: dict[str, list[float]] = {name: [] for name in self.labs}
        for event in events:
            name = getattr(event, "labname", None)
            result = _number(getattr(event, "labresult", None))
            if (
                name in values
                and result is not None
                and self._in_window(getattr(event, "labresultoffset", None))
            ):
                values[name].append(result)
        return [
            sum(found) / len(found) if found else math.nan for found in values.values()
        ]
