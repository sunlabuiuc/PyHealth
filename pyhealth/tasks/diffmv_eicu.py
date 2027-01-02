"""ICU length of stay on eICU with views that may be missing, as in Diffmv.

Each ICU stay has three views: diagnoses, physical exams and drugs. Many stays
lack one or two of them (in the eICU demo, a third of the stays with any code),
and the task keeps those stays instead of dropping them, so that
:class:`~pyhealth.models.Diffmv` can fill the missing views in.

References:
    Zhao C., Tang H., Zhao H., Li X. Diffmv: A Unified Diffusion Framework for
    Healthcare Predictions with Random Missing Views and View Laziness.
    KDD 2025. https://arxiv.org/abs/2501.16373

    Source code: https://github.com/xmed-lab/MMHealth
"""

import math
from collections.abc import Callable
from typing import Any, ClassVar

from .base_task import BaseTask
from .length_of_stay_prediction import _LOS_CATEGORY_CACHE_VERSION, categorize_los

MINUTES_PER_DAY = 24 * 60


def _number(value: Any) -> float | None:
    """Reads a number that the loader keeps as a string; ``None`` if absent."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _stay_order(stay: Any) -> tuple[float, float, float]:
    """Sort key of a stay: discharge year, hospital stay, then ICU stay."""
    keys = ("hospitaldischargeyear", "patienthealthsystemstayid", "unitvisitnumber")
    return tuple(_number(getattr(stay, key, None)) or 0.0 for key in keys)


class DiffmvLengthOfStayEICU(BaseTask):
    """Length of stay of an ICU stay from it and the patient's earlier stays.

    Works with :class:`~pyhealth.datasets.eICUDataset` loaded with the
    ``diagnosis``, ``physicalexam`` and ``medication`` tables.

    This is the paper's eICU length-of-stay task. Every ICU stay is a visit
    with three views, each a list of codes:

    * ``conditions``: the stay's ``diagnosisstring`` values;
    * ``procedures``: its ``physicalexampath`` values (eICU has no procedure
      codes, and the paper uses the physical exams instead, like
      :class:`~pyhealth.tasks.LengthOfStayPredictioneICU`);
    * ``drugs``: the HICL codes of its drug orders that were not cancelled
      (eICU leaves about a third of the drug names empty, the HICL codes far
      fewer).

    A view with no codes is missing and stays an empty list. A stay with no
    code in any view is skipped, both as a sample and in later stays' history.
    Each remaining stay is a sample: the views of the patient's stays up to
    and including it, oldest first, and the label, its length of stay in the
    ten classes of :func:`~pyhealth.tasks.length_of_stay_prediction.categorize_los`.
    As in the paper, the codes come from the whole stay.

    eICU gives the year of each hospital stay but not its date, so stays are
    ordered by discharge year, then by hospital stay id, then by
    ``unitvisitnumber`` within a hospital stay.

    Attributes:
        task_name (str): The name of the task.
        input_schema (dict[str, str]): ``conditions``, ``procedures`` and
            ``drugs``, each a nested sequence (visits of codes).
        output_schema (dict[str, str]): ``los``, multiclass.

    Examples:
        >>> from pyhealth.tasks import DiffmvLengthOfStayEICU
        >>> task = DiffmvLengthOfStayEICU()
        >>> sorted(task.input_schema)
        ['conditions', 'drugs', 'procedures']
        >>> from pyhealth.datasets import eICUDataset
        >>> dataset = eICUDataset(  # doctest: +SKIP
        ...     root="/path/to/eicu-crd/2.0",
        ...     tables=["diagnosis", "physicalexam", "medication"],
        ... )
        >>> samples = dataset.set_task(task)  # doctest: +SKIP
    """

    task_name: str = "DiffmvLengthOfStayEICU"
    input_schema: ClassVar[dict[str, str]] = {
        "conditions": "nested_sequence",
        "procedures": "nested_sequence",
        "drugs": "nested_sequence",
    }
    output_schema: ClassVar[dict[str, str]] = {"los": "multiclass"}

    def __init__(self, code_mapping: dict[str, tuple[str, str]] | None = None):
        super().__init__(code_mapping=code_mapping)
        self.cache_version = _LOS_CATEGORY_CACHE_VERSION

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Builds one sample per ICU stay with at least one code.

        Args:
            patient: A patient of an :class:`~pyhealth.datasets.eICUDataset`.

        Returns:
            Samples with ``patient_id``, ``visit_id`` (the stay), the three
            views and ``los``.
        """
        views = {
            "conditions": self._codes(patient, "diagnosis", self._diagnosis),
            "procedures": self._codes(patient, "physicalexam", self._exam),
            "drugs": self._codes(patient, "medication", self._drug),
        }
        history: dict[str, list[list[str]]] = {key: [] for key in views}
        samples = []
        for stay in sorted(patient.get_events(event_type="patient"), key=_stay_order):
            stay_id = getattr(stay, "patientunitstayid", None)
            if stay_id is None:
                continue
            stay_id = str(stay_id)
            codes = {
                key: sorted(found.get(stay_id, ())) for key, found in views.items()
            }
            if not any(codes.values()):
                continue
            for key, visit in codes.items():
                history[key].append(visit)
            minutes = _number(getattr(stay, "unitdischargeoffset", None))
            if minutes is None or minutes < 0:
                continue
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "visit_id": stay_id,
                    **{key: list(visits) for key, visits in history.items()},
                    "los": categorize_los(int(minutes // MINUTES_PER_DAY)),
                }
            )
        return samples

    @staticmethod
    def _codes(
        patient: Any, table: str, read: Callable[[Any], str | None]
    ) -> dict[str, set[str]]:
        """The codes ``read`` finds in a table, by ``patientunitstayid``."""
        found: dict[str, set[str]] = {}
        for event in patient.get_events(event_type=table):
            stay_id = getattr(event, "patientunitstayid", None)
            code = read(event)
            if stay_id is not None and code:
                found.setdefault(str(stay_id), set()).add(code)
        return found

    @staticmethod
    def _diagnosis(event: Any) -> str | None:
        return getattr(event, "diagnosisstring", None)

    @staticmethod
    def _exam(event: Any) -> str | None:
        return getattr(event, "physicalexampath", None)

    @staticmethod
    def _drug(event: Any) -> str | None:
        if getattr(event, "drugordercancelled", None) == "Yes":
            return None
        hicl = _number(getattr(event, "drughiclseqno", None))
        return str(int(hicl)) if hicl is not None and hicl > 0 else None
