"""MEDFAIR binary imaging fairness task for the ChestX-ray14 dataset.

Paper:
    Yongshuo Zong, Yongxin Yang, and Timothy Hospedales.
    "MEDFAIR: Benchmarking Fairness for Medical Imaging."
    International Conference on Learning Representations (ICLR 2023).
    https://arxiv.org/abs/2210.01725

Dataset:
    Xiaosong Wang et al. "ChestX-ray8: Hospital-scale Chest X-ray Database and
    Benchmarks on Weakly-Supervised Classification and Localization of Common
    Thorax Diseases." CVPR 2017. https://arxiv.org/abs/1705.02315
"""

from __future__ import annotations

import logging
from typing import ClassVar

from pyhealth.data import Patient
from pyhealth.tasks import BaseTask

logger = logging.getLogger(__name__)

SUPPORTED_SENSITIVE_ATTRIBUTES = ("sex", "age_binary", "age_multi")

_SEX_MAP = {"M": 0, "F": 1}


def _encode_sensitive_attribute(
    event, sensitive_attribute: str, age_threshold: int = 60
) -> int | None:
    """Map a ChestX-ray14 event's demographic field to an integer group ID."""
    if sensitive_attribute == "sex":
        raw = event["patient_sex"]
        if raw is None:
            return None
        return _SEX_MAP.get(str(raw).strip().upper())

    raw_age = event["patient_age"]
    if raw_age is None:
        return None
    try:
        age = float(raw_age)
    except (TypeError, ValueError):
        return None

    if sensitive_attribute == "age_binary":
        return 0 if age < age_threshold else 1

    # MEDFAIR 5-group age discretization: [0,20), [20,40), [40,60), [60,80), 80+
    if age < 20:
        return 0
    if age < 40:
        return 1
    if age < 60:
        return 2
    if age < 80:
        return 3
    return 4


class ChestXray14FairnessClassification(BaseTask):
    """MEDFAIR binary disease classification task with demographic group labels.

    Works with :class:`~pyhealth.datasets.ChestXray14Dataset` and emits each
    chest X-ray image alongside a binary disease label and an integer
    ``sensitive_attr`` group identifier (sex or age group, matching MEDFAIR).

    Args:
        disease: Target pathology name from ``ChestXray14Dataset.classes``.
        sensitive_attribute: Demographic attribute used as the protected group:
            ``"sex"`` (M=0, F=1), ``"age_binary"`` (<60=0, >=60=1), or
            ``"age_multi"`` (5 MEDFAIR age bins: 0–20, 20–40, 40–60, 60–80, 80+).
            Default is ``"sex"``.
        age_threshold: Cutoff age used when ``sensitive_attribute="age_binary"``.
            Default is 60.

    Examples:
        >>> from pyhealth.tasks import ChestXray14FairnessClassification
        >>> task = ChestXray14FairnessClassification(
        ...     disease="cardiomegaly", sensitive_attribute="sex"
        ... )
        >>> task.num_groups
        2
    """

    task_name: str = "ChestXray14FairnessClassification"
    input_schema: ClassVar[dict[str, str]] = {"image": "image", "sensitive_attr": "raw"}
    output_schema: ClassVar[dict[str, str]] = {"label": "binary"}

    def __init__(
        self,
        disease: str,
        sensitive_attribute: str = "sex",
        age_threshold: int = 60,
    ) -> None:
        from pyhealth.datasets import ChestXray14Dataset

        if disease not in ChestXray14Dataset.classes:
            raise ValueError(
                f"Invalid disease {disease!r}; must be one of "
                f"{ChestXray14Dataset.classes}."
            )
        if sensitive_attribute not in SUPPORTED_SENSITIVE_ATTRIBUTES:
            raise ValueError(
                f"Unsupported sensitive_attribute {sensitive_attribute!r}; "
                f"expected one of {SUPPORTED_SENSITIVE_ATTRIBUTES}."
            )
        self.disease = disease
        self.sensitive_attribute = sensitive_attribute
        self.age_threshold = int(age_threshold)
        self.num_groups = 5 if sensitive_attribute == "age_multi" else 2

    def __call__(self, patient: Patient) -> list[dict]:
        """Extract image, binary pathology label, and sensitive group ID."""
        events = patient.get_events(event_type="chestxray14")
        samples: list[dict] = []
        for event in events:
            group_id = _encode_sensitive_attribute(
                event,
                self.sensitive_attribute,
                age_threshold=self.age_threshold,
            )
            if group_id is None:
                continue
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "image": event["path"],
                    "sensitive_attr": group_id,
                    "label": int(event[self.disease]),
                }
            )
        return samples
