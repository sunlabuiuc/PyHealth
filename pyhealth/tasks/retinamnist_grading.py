"""Diabetic retinopathy grading on RetinaMNIST: five ordered classes (0 none to 4 proliferative)."""

from typing import Any, ClassVar

from .base_task import BaseTask

_GRADES = ("0", "1", "2", "3", "4")


class RetinaMNISTGrading(BaseTask):
    """Grade a fundus image for diabetic retinopathy severity.

    Works with :class:`~pyhealth.datasets.RetinaMNISTDataset`. One sample per image; ``grade`` is a five-class label whose class order is the
    severity order (``0`` to ``4``), so the ordinal prediction sets apply. The images have no patient identifier, each is its own patient.

    Args:
        image_size: Side length of the square input image. Defaults to 224.

    Examples:
        >>> RetinaMNISTGrading().output_schema["grade"][1]["labels"]
        ['0', '1', '2', '3', '4']
    """

    task_name: str = "RetinaMNISTGrading"
    input_schema: ClassVar[dict[str, Any]] = {"image": ("image", {"image_size": 224, "mode": "RGB"})}
    output_schema: ClassVar[dict[str, Any]] = {"grade": ("multiclass", {"labels": list(_GRADES)})}

    def __init__(self, image_size: int = 224) -> None:
        super().__init__()
        self.image_size = int(image_size)
        self.input_schema = {"image": ("image", {"image_size": self.image_size, "mode": "RGB"})}

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        samples = []
        for event in patient.get_events(event_type="retinamnist"):
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "image_id": patient.patient_id,
                    "split": event.split,
                    "image": event.path,
                    "grade": str(event.grade),
                }
            )
        return samples
