"""Study-level multi-label chest X-ray classification on MIMIC-CXR-JPG.

One sample per imaging study: every frontal and lateral image of the study,
a view code per image, and the study's positive CheXpert findings. Built for
the multi-view model in Sloan, Simpson and Mirmehdi, "Clinically-aligned
Multi-modal Chest X-ray Classification" (ML4H 2025),
https://proceedings.mlr.press/v297/sloan26a.html
"""

from typing import Any, ClassVar

from pyhealth.data import Patient
from pyhealth.tasks.base_task import BaseTask

CHEXPERT_LABELS = [
    "atelectasis",
    "cardiomegaly",
    "consolidation",
    "edema",
    "enlarged cardiomediastinum",
    "fracture",
    "lung lesion",
    "lung opacity",
    "no finding",
    "pleural effusion",
    "pleural other",
    "pneumonia",
    "pneumothorax",
    "support devices",
]

VIEW_CODES = {
    "PA": 1,
    "AP": 1,
    "LATERAL": 2,
    "LL": 2,
}


class MIMICCXRStudyClassification(BaseTask):
    """Groups MIMIC-CXR images by study and labels each study with CheXpert.

    Works with :class:`~pyhealth.datasets.MIMIC4CXRDataset` loaded with the
    ``metadata`` and ``chexpert`` tables (add ``split`` to keep the official
    train / validate / test split on each sample).

    Each sample has:
        - ``patient_id``: the MIMIC ``subject_id``.
        - ``study_id``: the imaging study.
        - ``images``: ``(paths, times)`` for the ``time_image`` processor;
          frontal images first, then lateral, at most ``max_images``. All
          times are 0.0 so the processor keeps this order.
        - ``views``: one code per image, 1 = frontal (PA, AP),
          2 = lateral (LATERAL, LL).
        - ``labels``: the CheXpert findings marked positive (1.0).
        - ``split``: the official split, or ``"unknown"``.

    Args:
        max_images: Most images kept per study. Defaults to 4, as in the paper.
        uncertain_as_positive: If True, uncertain (-1.0) findings count as
            positive ("U-Ones"). Defaults to False ("U-Zeros"). Blank and 0.0
            are always negative.
        frontal_only: If True, keep only frontal images; for missing-view
            tests. Studies with no frontal image are skipped.
        image_size: Side length the images are resized to.

    Examples:
        >>> task = MIMICCXRStudyClassification(max_images=2)
        >>> task.input_schema["views"]
        'tensor'

        With credentialed MIMIC-CXR-JPG data:

        >>> from pyhealth.datasets import MIMIC4CXRDataset
        >>> dataset = MIMIC4CXRDataset(  # doctest: +SKIP
        ...     root="/data/mimic-cxr-jpg/2.1.0",
        ...     tables=["metadata", "chexpert", "split"],
        ... )
        >>> samples = dataset.set_task(task)  # doctest: +SKIP
    """

    task_name: str = "mimic_cxr_study_classification"
    output_schema: ClassVar[dict[str, Any]] = {
        "labels": ("multilabel", {"labels": CHEXPERT_LABELS})
    }

    def __init__(
        self,
        max_images: int = 4,
        uncertain_as_positive: bool = False,
        frontal_only: bool = False,
        image_size: int = 224,
    ) -> None:
        if max_images < 1:
            raise ValueError("max_images must be at least 1.")
        self.max_images = max_images
        self.uncertain_as_positive = uncertain_as_positive
        self.frontal_only = frontal_only
        self.image_size = image_size
        self.input_schema = {
            "images": ("time_image", {"image_size": image_size, "mode": "L"}),
            "views": "tensor",
        }
        super().__init__()

    def _positive_labels(self, row: dict[str, Any]) -> list[str]:
        """Returns the findings of one chexpert row that count as positive."""
        positives = []
        for name in CHEXPERT_LABELS:
            value = row.get("chexpert/" + name)
            if value is None or value == "":
                continue
            value = float(value)
            if value == 1.0 or (value == -1.0 and self.uncertain_as_positive):
                positives.append(name)
        return positives

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        """Makes one sample per study of one patient.

        Args:
            patient: A patient with ``metadata`` and ``chexpert`` events.

        Returns:
            A list of samples, one per study that has at least one usable
            image and a chexpert row.
        """
        images = patient.get_events(event_type="metadata", return_df=True)
        if images.height == 0:
            return []
        labels = patient.get_events(event_type="chexpert", return_df=True)
        splits = patient.get_events(event_type="split", return_df=True)
        split_of_image = {}
        for row in splits.iter_rows(named=True):
            split_of_image[row["split/dicom_id"]] = row["split/split"]

        labels_of_study = {}
        for row in labels.iter_rows(named=True):
            study_id = str(row["chexpert/study_id"])
            if study_id not in labels_of_study:
                labels_of_study[study_id] = self._positive_labels(row)

        frontal_of_study = {}
        lateral_of_study = {}
        dicom_of_study = {}
        study_order = []
        for row in images.iter_rows(named=True):
            study_id = str(row["metadata/study_id"])
            position = str(row["metadata/viewposition"])
            position = position.upper()
            view = VIEW_CODES.get(position, 0)
            if view == 0:
                continue
            if self.frontal_only and view != 1:
                continue
            if study_id not in dicom_of_study:
                study_order.append(study_id)
                frontal_of_study[study_id] = []
                lateral_of_study[study_id] = []
                dicom_of_study[study_id] = row["metadata/dicom_id"]
            if view == 1:
                frontal_of_study[study_id].append(row["metadata/image_path"])
            else:
                lateral_of_study[study_id].append(row["metadata/image_path"])

        samples = []
        for study_id in study_order:
            if study_id not in labels_of_study:
                continue
            paths = []
            views = []
            times = []
            for path in frontal_of_study[study_id]:
                if len(paths) < self.max_images:
                    paths.append(path)
                    views.append(1)
                    times.append(0.0)
            for path in lateral_of_study[study_id]:
                if len(paths) < self.max_images:
                    paths.append(path)
                    views.append(2)
                    times.append(0.0)
            split = split_of_image.get(dicom_of_study[study_id], "unknown")
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "study_id": study_id,
                    "images": (paths, times),
                    "views": views,
                    "labels": labels_of_study[study_id],
                    "split": split,
                }
            )
        return samples
