# Anish Cheraku (cheraku2) and Dev A. Patel (devap3)
# Agarwal et al., Representing visual classification as a linear combination of words
# https://proceedings.mlr.press/v225/agarwal23a.html
"""Pair ISIC melanoma targets with frozen image embeddings."""

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np

from pyhealth.data import Patient

from .base_task import BaseTask


class ISIC2020Embeddings(BaseTask):
    """Classify lesions using cached features from a frozen encoder.

    Works with :class:`~pyhealth.datasets.ISIC2020Dataset`. Index vectors
    by the image name without the JPEG extension. Both image and patient
    identifiers remain available for auditing patient splits.

    Args:
        embeddings: Image IDs mapped to finite vectors of equal length.
        subset: Skip images absent from the mapping. By default a missing
            embedding is an error. For subsets, check the resulting IDs
            against the mapping as the loader may drop missing JPEGs.

    Examples:
        >>> from pyhealth.tasks import ISIC2020Embeddings
        >>> task = ISIC2020Embeddings({"ISIC_0000001": [0.1, 0.2]}, subset=True)
        >>> task.input_schema
        {'embedding': 'tensor'}
        >>> samples = dataset.set_task(task)  # doctest: +SKIP
    """

    task_name = "ISIC2020Embeddings"
    input_schema: ClassVar[dict[str, str]] = {"embedding": "tensor"}
    output_schema: ClassVar[dict[str, str]] = {"malignant": "binary"}

    def __init__(
        self, embeddings: Mapping[str, Sequence[float]], subset: bool = False
    ) -> None:
        super().__init__()
        if not embeddings:
            raise ValueError("At least one image embedding is required.")
        self.subset = subset
        self.embeddings: dict[str, list[float]] = {}
        width = None
        for key, values in embeddings.items():
            vector = np.asarray(values, dtype=np.float32)
            if not isinstance(key, str) or not key.strip():
                raise ValueError("Image IDs must be nonempty strings.")
            if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
                raise ValueError(f"Expected a finite, nonempty vector for {key}.")
            if width is not None and width != vector.size:
                raise ValueError(f"Inconsistent embedding width for {key}.")
            width = vector.size
            self.embeddings[key] = vector.tolist()

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        """Return one sample per included image.

        Args:
            patient: Patient with isic2020 events.

        Returns:
            Samples containing features, binary targets and identifiers.
        """
        samples = []
        seen = set()
        for event in patient.get_events(event_type="isic2020"):
            key = event.image_id
            if key not in self.embeddings:
                if self.subset:
                    continue
                raise KeyError(f"Missing embedding for {key}.")
            if key in seen:
                raise ValueError(f"Repeated image ID {key}.")
            seen.add(key)
            target = float(event.target)
            if target not in (0, 1):
                raise ValueError(f"Nonbinary target for {key}.")
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "image_id": key,
                    "embedding": self.embeddings[key],
                    "malignant": int(target),
                }
            )
        return samples
