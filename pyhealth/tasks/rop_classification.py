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


_AGE_TOLERANCE = 0.015
"""Slack in weeks when comparing ages, which are rounded to two decimals."""

STAGE_CLASSES = ("1", "2", "3+")
"""Stage classes of :class:`ROPStageClassification`: stages 3-5 are merged."""


def stage_class(stage: Any) -> str | None:
    """Map an ICROP stage (1-5) to its :data:`STAGE_CLASSES` label.

    Args:
        stage: The ``rop_stage`` attribute (number, string or empty).

    Returns:
        ``"1"``, ``"2"`` or ``"3+"``, or None when the stage is unknown.

    Examples:
        >>> [stage_class(s) for s in (1, "2", 3.0, 5, None, "")]
        ['1', '2', '3+', '3+', None, None]
    """
    number = _number(stage)
    if number is None or number < 1:
        return None
    return STAGE_CLASSES[min(int(number), 3) - 1]


class ROPStageClassification(BaseTask):
    """Classify the ICROP stage of ROP shown at an exam.

    Works with :class:`~pyhealth.datasets.FARFUMROPDataset` and
    :class:`~pyhealth.datasets.TimkovicROPDataset` (shared ``rop_stage``
    column), so it is the cross-dataset task of choice: plus disease is too
    rare in the Ostrava data to test transfer on (three infants), while both
    datasets have hundreds of staged images.

    One sample per image with a known stage of active ROP. Labels are
    ``"1"``, ``"2"`` and ``"3+"`` (stages 3-5 merged: stages 4-5 have no
    images in either release, stage 3 has few). Label definition and how it
    differs from the clinical one:

    - Ostrava: the exam's stage as set by two ophthalmologists (a third
      settled disagreements); aggressive posterior ROP has no stage and is
      left out.
    - FARFUM-RoP: no final stage was released, so the label is the strict
      majority of the five experts' stage votes (at least two votes, see
      :func:`~pyhealth.datasets.rop.majority_stage`); images without one are
      left out.
    - Clinically the stage is the most severe stage seen anywhere in an eye
      at an exam, often outside a single posterior-pole image; these labels
      are per exam (Ostrava) or per image (FARFUM-RoP).

    Args:
        image_size: Side length of the square input image. Defaults to 224.

    Examples:
        >>> from pyhealth.tasks import ROPStageClassification
        >>> ROPStageClassification().output_schema
        {'stage': ('multiclass', {'labels': ['1', '2', '3+']})}
    """

    task_name: str = "ROPStageClassification"
    input_schema: ClassVar[dict[str, Any]] = {
        "image": ("image", {"image_size": 224, "mode": "RGB"})
    }
    output_schema: ClassVar[dict[str, Any]] = {
        "stage": ("multiclass", {"labels": list(STAGE_CLASSES)})
    }

    def __init__(self, image_size: int = 224) -> None:
        super().__init__()
        self.image_size = int(image_size)
        self.input_schema = {
            "image": ("image", {"image_size": self.image_size, "mode": "RGB"})
        }

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Build one sample per staged image of an infant.

        Args:
            patient: A PyHealth ``Patient`` with ``rop`` image events.

        Returns:
            Samples with ``patient_id``, ``image_id``, ``exam_id``,
            ``source``, ``image`` and ``stage``.
        """
        samples = []
        for event in patient.get_events(event_type="rop"):
            label = stage_class(event.rop_stage)
            if label is None:
                continue
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "image_id": event.image_id,
                    "exam_id": event.exam_id,
                    "source": event.source,
                    "image": event.path,
                    "stage": label,
                }
            )
        return samples


class ROPOnsetPrediction(BaseTask):
    """Predict ROP at a later screening exam from an earlier ROP-free exam.

    A prediction-window task for datasets with dated exams
    (:class:`~pyhealth.datasets.TimkovicROPDataset`). Every exam of an
    infant is an index time ``t`` (its postmenstrual age in weeks), the
    observation window is the index exam, and the prediction window is
    ``(t, t + window_weeks]``. The label is 1 if an exam in the prediction
    window shows active ROP (``rop_status == "active"``: stage 1-5 or
    aggressive posterior ROP) or ROP that was already treated, which means it
    was active between the two exams. It is 0 if follow-up reaches the end of
    the window without ROP: the first exam at or after ``t + window_weeks``,
    and every exam before it, is ROP-free.

    Why ROP onset and not plus-disease onset: in the Ostrava release only
    three infants ever have plus disease and two develop it after a first
    exam without it, too few to train or test on. Active ROP develops after
    an ROP-free exam in eight infants within four weeks (eleven index exams
    against 122 negative ones), and ten more infants have it from
    their first exam.

    Leakage and censoring rules:

    - Infants with active or treated ROP at or before ``t`` (including other
      exams in the same week) are excluded from that index: the event
      already happened.
    - An index exam with no later exam inside the window is dropped: its
      outcome was not observed.
    - An index exam is also dropped when no ROP is seen in the window but
      follow-up stops before the window ends, or the first exam after the
      window shows ROP, whose onset may lie on either side of the end.
    - Inputs come from the index exam only; later exams only set the label.
    - Exams with a non-ROP finding still count as ROP-free.

    One sample per image of the index exam. Datasets without exam dates
    (FARFUM-RoP) give no samples.

    Args:
        window_weeks: Length of the prediction window in weeks. Defaults
            to 4.
        image_size: Side length of the square input image. Defaults to 224.

    Examples:
        >>> from pyhealth.tasks import ROPOnsetPrediction
        >>> task = ROPOnsetPrediction(window_weeks=2)
        >>> task.window_weeks, task.output_schema
        (2.0, {'rop_within_window': 'binary'})
    """

    task_name: str = "ROPOnsetPrediction"
    input_schema: ClassVar[dict[str, Any]] = {
        "image": ("image", {"image_size": 224, "mode": "RGB"})
    }
    output_schema: ClassVar[dict[str, Any]] = {"rop_within_window": "binary"}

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
            ``index_age``, ``image`` and ``rop_within_window``.
        """
        exams: dict[str, dict[str, Any]] = {}
        for event in patient.get_events(event_type="rop"):
            age = _number(event.postmenstrual_age)
            if age is None or not event.exam_id or not event.rop_status:
                continue
            exam = exams.setdefault(
                str(event.exam_id), {"age": age, "status": set(), "images": []}
            )
            exam["status"].add(event.rop_status)
            exam["images"].append((event.image_id, event.path))
        samples = []
        for exam_id, exam in sorted(exams.items(), key=lambda x: (x[1]["age"], x[0])):
            start = exam["age"]
            end = start + self.window_weeks
            seen = [e for e in exams.values() if e["age"] <= start]
            if any(e["status"] & {"active", "treated"} for e in seen):
                continue
            later = [
                e for e in exams.values() if start < e["age"] <= end + _AGE_TOLERANCE
            ]
            if not later:
                continue
            label = int(any(e["status"] & {"active", "treated"} for e in later))
            if not label:
                after = [e for e in exams.values() if e["age"] >= end - _AGE_TOLERANCE]
                closing = min((e["age"] for e in after), default=None)
                if closing is None or any(
                    e["status"] & {"active", "treated"}
                    for e in after
                    if e["age"] == closing
                ):
                    continue
            for image_id, path in exam["images"]:
                samples.append(
                    {
                        "patient_id": patient.patient_id,
                        "image_id": image_id,
                        "exam_id": exam_id,
                        "index_age": start,
                        "image": path,
                        "rop_within_window": label,
                    }
                )
        return samples
