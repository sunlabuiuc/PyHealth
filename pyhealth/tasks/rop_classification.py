"""Retinopathy of prematurity (ROP) tasks on infant fundus images.

Contributor: Patthamon Charaschimpleekul (GitHub: PatthamonCharaschimpleekul)
"""

import math
from typing import Any, ClassVar

from .base_task import BaseTask

PLUS_STATUSES = ("normal", "pre_plus", "plus")
"""The three plus-disease grades of ``plus_status``, in order of severity."""


def plus_label(status: str | None, scheme: str = "binary") -> Any:
    """Map a ``plus_status`` to a task label.

    Args:
        status: ``"normal"``, ``"pre_plus"``, ``"plus"`` or None.
        scheme: ``"binary"`` (plus vs. not plus, 1/0) or ``"three_class"``.

    Returns:
        The label, or None when ``status`` is missing.

    Examples:
        >>> [plus_label(s) for s in PLUS_STATUSES]
        [0, 0, 1]
        >>> plus_label("pre_plus", "three_class")
        'pre_plus'
    """
    if status not in PLUS_STATUSES:
        return None
    if scheme == "binary":
        return int(status == "plus")
    return status


def _number(value: Any) -> float | None:
    """Parse a numeric event attribute, or None when it is empty."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


class ROPPlusDiseaseClassification(BaseTask):
    """Classify plus disease at the exam an image was taken in.

    Works with :class:`~pyhealth.datasets.FARFUMROPDataset` and
    :class:`~pyhealth.datasets.TimkovicROPDataset`, which share the
    ``plus_status`` column, so a model trained on one can be tested on the
    other (transfer across cameras and sites).

    One sample per image with a plus grade. The input is the RGB fundus
    image resized to ``image_size``. Label definition:

    - ``"binary"`` (default): ``plus`` is 1 for plus disease and 0 for
      normal or pre-plus vessels. This is the label both datasets support:
      the Ostrava release reports no pre-plus exams.
    - ``"three_class"``: normal, pre-plus or plus (FARFUM-RoP).

    Clinically, plus disease is judged per eye from the posterior-pole
    vessels at an exam, and the FARFUM panel graded single images; the
    Ostrava exams carry one grade for all their images. Use a
    :class:`~pyhealth.datasets.PatientSplit` so all images of an infant
    stay in one part; plus images are 18% of FARFUM-RoP and under 5% of
    the Ostrava images (three infants), so report AUROC and AUPRC.

    Args:
        label_scheme: ``"binary"`` or ``"three_class"``. Defaults to
            ``"binary"``.
        image_size: Side length of the square input image. Defaults to 224.

    Examples:
        >>> from pyhealth.tasks import ROPPlusDiseaseClassification
        >>> ROPPlusDiseaseClassification().output_schema
        {'plus': 'binary'}
        >>> ROPPlusDiseaseClassification("three_class").output_schema
        {'plus': ('multiclass', {'labels': ['normal', 'pre_plus', 'plus']})}
    """

    task_name: str = "ROPPlusDiseaseClassification"
    input_schema: ClassVar[dict[str, Any]] = {
        "image": ("image", {"image_size": 224, "mode": "RGB"})
    }
    output_schema: ClassVar[dict[str, Any]] = {"plus": "binary"}

    def __init__(self, label_scheme: str = "binary", image_size: int = 224) -> None:
        super().__init__()
        if label_scheme not in ("binary", "three_class"):
            raise ValueError(
                f"label_scheme must be 'binary' or 'three_class', got {label_scheme!r}."
            )
        self.label_scheme = label_scheme
        self.image_size = int(image_size)
        self.input_schema = {
            "image": ("image", {"image_size": self.image_size, "mode": "RGB"})
        }
        self.output_schema = {
            "plus": "binary"
            if label_scheme == "binary"
            else ("multiclass", {"labels": list(PLUS_STATUSES)})
        }

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Build one sample per graded image of an infant.

        Args:
            patient: A PyHealth ``Patient`` with ``rop`` image events.

        Returns:
            Samples with ``patient_id``, ``image_id``, ``exam_id``,
            ``source``, ``image`` (the file path) and ``plus``.
        """
        samples = []
        for event in patient.get_events(event_type="rop"):
            label = plus_label(event.plus_status, self.label_scheme)
            if label is None:
                continue
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "image_id": event.image_id,
                    "exam_id": event.exam_id,
                    "source": event.source,
                    "image": event.path,
                    "plus": label,
                }
            )
        return samples


class ROPPlusOnsetPrediction(BaseTask):
    """Predict plus disease at a later exam from an earlier exam's images.

    The prediction-window version of plus disease, for datasets with dated
    exams (:class:`~pyhealth.datasets.TimkovicROPDataset`): every exam of an
    infant is an index time ``t`` (its postmenstrual age in weeks), the
    observation window is the index exam, and the prediction window is
    ``(t, t + window_weeks]``. The label is 1 if any exam in the prediction
    window shows plus disease, else 0.

    Leakage and censoring rules:

    - Infants who had plus disease at or before ``t`` (including other
      exams in the same week) are excluded from that index: the event
      already happened.
    - An index exam with no later exam inside the window and no plus label
      is dropped: its outcome was not observed.
    - Inputs come from the index exam only; later exams only set the label.

    One sample per image of the index exam. Datasets without exam dates
    (FARFUM-RoP) give no samples.

    Args:
        window_weeks: Length of the prediction window in weeks. Defaults
            to 4.
        image_size: Side length of the square input image. Defaults to 224.

    Examples:
        >>> from pyhealth.tasks import ROPPlusOnsetPrediction
        >>> task = ROPPlusOnsetPrediction(window_weeks=2)
        >>> task.window_weeks, task.output_schema
        (2.0, {'plus_within_window': 'binary'})
    """

    task_name: str = "ROPPlusOnsetPrediction"
    input_schema: ClassVar[dict[str, Any]] = {
        "image": ("image", {"image_size": 224, "mode": "RGB"})
    }
    output_schema: ClassVar[dict[str, Any]] = {"plus_within_window": "binary"}

    def __init__(self, window_weeks: float = 4, image_size: int = 224) -> None:
        super().__init__()
        if window_weeks <= 0:
            raise ValueError(f"window_weeks must be positive, got {window_weeks}.")
        self.window_weeks = float(window_weeks)
        self.image_size = int(image_size)
        self.input_schema = {
            "image": ("image", {"image_size": self.image_size, "mode": "RGB"})
        }

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Build the samples of one infant.

        Args:
            patient: A PyHealth ``Patient`` with ``rop`` image events.

        Returns:
            Samples with ``patient_id``, ``image_id``, ``exam_id``,
            ``index_age``, ``image`` and ``plus_within_window``.
        """
        exams: dict[str, dict[str, Any]] = {}
        for event in patient.get_events(event_type="rop"):
            age = _number(event.postmenstrual_age)
            if age is None or not event.exam_id or event.plus_status is None:
                continue
            exam = exams.setdefault(
                str(event.exam_id),
                {"age": age, "plus": False, "images": []},
            )
            exam["plus"] = exam["plus"] or event.plus_status == "plus"
            exam["images"].append((event.image_id, event.path))
        ordered = sorted(exams.items(), key=lambda item: (item[1]["age"], item[0]))
        samples = []
        for exam_id, exam in ordered:
            start = exam["age"]
            # Exams in the same week as the index count as already seen.
            if any(other["plus"] for _, other in ordered if other["age"] <= start):
                continue
            later = [
                other
                for _, other in ordered
                if start < other["age"] <= start + self.window_weeks
            ]
            if not later:
                continue
            label = int(any(other["plus"] for other in later))
            for image_id, path in exam["images"]:
                samples.append(
                    {
                        "patient_id": patient.patient_id,
                        "image_id": image_id,
                        "exam_id": exam_id,
                        "index_age": start,
                        "image": path,
                        "plus_within_window": label,
                    }
                )
        return samples
