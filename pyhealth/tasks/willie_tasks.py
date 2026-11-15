"""Classification and segmentation tasks for the WILLIE wound benchmark.

Both tasks read the events of :class:`~pyhealth.datasets.WILLIEDataset` and
select rows by benchmark split (``train``/``val``/``test``) or by the
published 5-fold cross-validation split.

Authors: Fanghui Xiang (fxiang4), Seyeon Kim (seyeon3), Yinan Rao (yinanr2)
Paper: WILLIE: A Unified Framework and Benchmark for Wound Classification,
    Segmentation, and Localization. https://arxiv.org/abs/2610.05341
"""

from typing import Any

from .base_task import BaseTask


class _WILLIETask(BaseTask):
    """Shared filtering by split and cross-validation fold.

    Args:
        split: Keep only this benchmark split (``"train"``, ``"val"``,
            ``"test"``). ``None`` keeps all labelled rows of the task.
        fold: With ``fold_role``, use the published cross-validation fold:
            rows of train+val whose ``cv_fold`` equals ``fold`` are
            ``"val"``, all other train+val rows are ``"train"``.
        fold_role: ``"train"`` or ``"val"``. Needs the dataset to be built
            with ``folds_path``.
        image_size: Side of the processed image (518 for WILLIE-MINI).

    Raises:
        ValueError: If ``fold`` and ``fold_role`` are not given together, if
            they are combined with ``split``, or if ``fold_role`` is invalid.
    """

    event_kind: str = ""

    def __init__(
        self,
        split: str | None = None,
        fold: int | None = None,
        fold_role: str | None = None,
        image_size: int = 518,
    ) -> None:
        if fold_role not in (None, "train", "val"):
            raise ValueError("fold_role must be None, 'train' or 'val'.")
        if (fold is None) != (fold_role is None):
            raise ValueError("fold and fold_role must be given together.")
        if fold_role is not None and split is not None:
            raise ValueError("Use either split or fold/fold_role, not both.")
        self.split = split
        self.fold = fold
        self.fold_role = fold_role
        self.image_size = image_size
        self.input_schema = {"image": ("wound_image", {"image_size": image_size})}
        super().__init__()

    def _keep(self, event: Any) -> bool:
        """Whether an event belongs to this task and the selected split."""
        if event["kind"] != self.event_kind:
            return False
        if self.fold_role is not None:
            if event["split"] == "test":
                return False
            in_val = int(event["cv_fold"]) == self.fold
            return in_val if self.fold_role == "val" else not in_val
        return self.split is None or event["split"] == self.split


class WILLIEClassification(_WILLIETask):
    """Five-class wound classification on AZH and Medetec images.

    The classes are diabetic, pressure, surgical, venous and no wound. The
    label is the integer ``unified_label`` of the benchmark, so class indices
    match the released WILLIE weights.

    Args:
        split: Keep only this benchmark split (``"train"``, ``"val"`` or
            ``"test"``). ``None`` keeps every classification row.
        fold: Cross-validation fold, used together with ``fold_role``.
        fold_role: ``"train"`` or ``"val"`` within ``fold``.
        image_size: Side of the processed image. Defaults to 518.

    Examples:
        >>> from pyhealth.tasks import WILLIEClassification
        >>> task = WILLIEClassification(split="test")
        >>> task.task_name
        'WILLIEClassification'
        >>> task.output_schema
        {'label': ('multiclass', {'labels': 5})}
    """

    task_name: str = "WILLIEClassification"
    event_kind = "cls"

    def __init__(
        self,
        split: str | None = None,
        fold: int | None = None,
        fold_role: str | None = None,
        image_size: int = 518,
    ) -> None:
        super().__init__(split, fold, fold_role, image_size)
        self.output_schema = {"label": ("multiclass", {"labels": 5})}

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Builds one sample per selected classification image.

        Args:
            patient: A patient of :class:`~pyhealth.datasets.WILLIEDataset`.

        Returns:
            Samples with ``image`` (path, processed into a tensor),
            ``image_path``, the integer ``label`` and the ``source`` dataset.
        """
        samples = []
        for event in patient.get_events(event_type="willie"):
            if self._keep(event):
                samples.append(
                    {
                        "patient_id": patient.patient_id,
                        "image": event["image"],
                        "image_path": event["image"],
                        "label": int(event["label"]),
                        "source": event["source"],
                    }
                )
        return samples


class WILLIESegmentation(_WILLIETask):
    """Binary wound segmentation on FUSeg images.

    Samples hold the processed image and a ``(1, mask_size, mask_size)``
    binary mask. FUSeg test images have no public mask and are not included.

    Args:
        split: Keep only this benchmark split (``"train"`` or ``"val"``).
            ``None`` keeps every labelled segmentation row.
        fold: Cross-validation fold, used together with ``fold_role``.
        fold_role: ``"train"`` or ``"val"`` within ``fold``.
        image_size: Side of the processed image. Defaults to 518.
        mask_size: Side of the processed mask. Defaults to 512, the
            WILLIE-MINI segmentation output.

    Examples:
        >>> from pyhealth.tasks import WILLIESegmentation
        >>> task = WILLIESegmentation(split="val", mask_size=256)
        >>> task.task_name
        'WILLIESegmentation'
        >>> task.output_schema
        {'mask': ('wound_mask', {'mask_size': 256})}
    """

    task_name: str = "WILLIESegmentation"
    event_kind = "seg"

    def __init__(
        self,
        split: str | None = None,
        fold: int | None = None,
        fold_role: str | None = None,
        image_size: int = 518,
        mask_size: int = 512,
    ) -> None:
        super().__init__(split, fold, fold_role, image_size)
        self.mask_size = mask_size
        self.output_schema = {"mask": ("wound_mask", {"mask_size": mask_size})}

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Builds one sample per selected segmentation image.

        Args:
            patient: A patient of :class:`~pyhealth.datasets.WILLIEDataset`.

        Returns:
            Samples with ``image`` and ``mask`` (paths, processed into
            tensors), ``image_path`` and the ``source`` dataset.
        """
        samples = []
        for event in patient.get_events(event_type="willie"):
            if self._keep(event):
                samples.append(
                    {
                        "patient_id": patient.patient_id,
                        "image": event["image"],
                        "image_path": event["image"],
                        "mask": event["mask"],
                        "source": event["source"],
                    }
                )
        return samples
