"""Chest X-ray report generation: write the findings of a radiology report.

Authors: Caroline Stoklosinski (cstokl3), Sarah Downden (sdowden2)
Paper: William Boag, Tzu-Ming Harry Hsu, Matthew McDermott, Gabriela Berner,
    Emily Alsentzer, and Peter Szolovits. "Baselines for Chest X-Ray Report
    Generation." PMLR 116:126-140, 2020.
    https://proceedings.mlr.press/v116/boag20a.html
Description:
    Turns every study of :class:`~pyhealth.datasets.MIMICCXRReportDataset`
    into one sample pairing the chest X-ray (or precomputed image features)
    with the tokenized findings section, the target of report generation.
"""

from __future__ import annotations

import functools
import os
import re
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from .base_task import BaseTask

REPORT_START = "<start>"
"""Token that starts every target sequence."""

REPORT_END = "<end>"
"""Token that ends every target sequence."""

_TOKEN = re.compile(r"[a-z0-9]+(?:[.'-][a-z0-9]+)*|[^\sa-z0-9_]")


def tokenize_report(text: str) -> list[str]:
    """Lowercases a report and splits it into word and punctuation tokens.

    Words keep inner periods, hyphens and apostrophes (``1.5``, ``x-ray``);
    other punctuation becomes its own token. Underscores, which MIMIC-CXR uses
    for de-identified text (``___``), are dropped.

    Args:
        text: Report text.

    Returns:
        The tokens, in order.

    Examples:
        >>> tokenize_report("No effusion. Heart size is normal, ___ 1.5 cm.")
        ['no', 'effusion', '.', 'heart', 'size', 'is', 'normal', ',', '1.5', 'cm', '.']
    """
    return _TOKEN.findall(text.lower())


@functools.lru_cache(maxsize=4)
def _load_features(path: str, fingerprint: tuple[int, int]) -> dict[str, np.ndarray]:
    """Loads an ``.npz`` of features once per process (keyed by file state)."""
    with np.load(path, allow_pickle=False) as data:
        missing = {"dicom_ids", "features"} - set(data.files)
        if missing:
            raise ValueError(f"{path} lacks arrays {sorted(missing)}")
        ids, features = data["dicom_ids"], data["features"]
    if features.ndim != 2 or len(ids) != len(features):
        raise ValueError(
            f"{path}: expected features of shape (len(dicom_ids), dim), "
            f"got {features.shape} for {len(ids)} ids"
        )
    return {str(i): row.astype(np.float32) for i, row in zip(ids, features)}


class CXRReportGeneration(BaseTask):
    """Generate the findings section of a chest X-ray report from the image.

    Works with :class:`~pyhealth.datasets.MIMICCXRReportDataset`. Every study
    with a non-empty findings section becomes one sample:

    - ``image``: the JPG path, loaded as a grayscale image (default), or
      ``image_features``: a precomputed feature vector, when
      ``image_features_path`` is given. Boag et al. (2020) share one set of
      DenseNet-121 features across all models; studies whose image has no
      feature vector are skipped.
    - ``findings``: the target tokens, ``<start>``, the first ``max_tokens``
      tokens of the findings, ``<end>``. Processed as a ``"sequence"``, so
      the vocabulary is fitted from the (training) samples.
    - ``reference``: the full tokenized findings joined by spaces, kept as
      plain text for BLEU, CIDEr and clinical scoring.
    - ``study_id`` and ``dicom_id``, to trace a sample back to the data.

    Split the samples by patient, as in the paper, e.g. with
    ``dataset.set_task(task, split=PatientSplit(ratios=(0.7, 0.1, 0.2)))``,
    which also fits the vocabulary on training patients only.

    Args:
        image_features_path: Optional ``.npz`` file with ``dicom_ids`` (N,) and
            ``features`` (N, D) arrays, e.g. mean-pooled DenseNet-121
            features. When given, samples carry ``image_features`` instead of
            ``image``.
        max_tokens: Maximum number of findings tokens in a target (the paper
            generates up to 100).
        image_size: Side length images are resized to when no features are
            given.

    Raises:
        ValueError: If ``max_tokens`` is not positive.
        FileNotFoundError: If ``image_features_path`` does not exist.

    Examples:
        >>> from pyhealth.datasets import MIMICCXRReportDataset, PatientSplit
        >>> from pyhealth.tasks import CXRReportGeneration
        >>> task = CXRReportGeneration(max_tokens=100)
        >>> task.output_schema
        {'findings': 'sequence'}
        >>> dataset = MIMICCXRReportDataset(root="/data/mimic-cxr")  # doctest: +SKIP
        >>> train, val, test = dataset.set_task(
        ...     task, split=PatientSplit(ratios=(0.7, 0.1, 0.2), seed=0)
        ... )  # doctest: +SKIP
    """

    task_name: str = "CXRReportGeneration"
    input_schema: ClassVar[dict[str, Any]] = {
        "image": ("image", {"image_size": 224, "mode": "L"})
    }
    output_schema: ClassVar[dict[str, Any]] = {"findings": "sequence"}

    def __init__(
        self,
        image_features_path: str | Path | None = None,
        max_tokens: int = 100,
        image_size: int = 224,
    ) -> None:
        super().__init__()
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}")
        self.max_tokens = max_tokens
        self.image_features_path = None
        self.image_features_fingerprint = None
        if image_features_path is not None:
            path = Path(image_features_path).expanduser().resolve()
            if not path.exists():
                raise FileNotFoundError(f"image features file not found: {path}")
            stat = os.stat(path)
            self.image_features_path = str(path)
            # Part of the task's cache key, so rewritten features are reloaded.
            self.image_features_fingerprint = (stat.st_size, stat.st_mtime_ns)
            self.input_schema = {"image_features": "tensor"}
        else:
            self.input_schema = {
                "image": ("image", {"image_size": image_size, "mode": "L"})
            }

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Returns one sample per study of the patient that has findings.

        Args:
            patient: A patient holding ``reports`` events.

        Returns:
            list[dict[str, Any]]: One dictionary per study, with the image (or
                its features), the target tokens and the reference text.
        """
        features = None
        if self.image_features_path is not None:
            features = _load_features(
                self.image_features_path, tuple(self.image_features_fingerprint)
            )
        samples = []
        for event in patient.get_events(event_type="reports"):
            tokens = tokenize_report(event["findings"] or "")
            if not tokens:
                continue
            sample = {
                "patient_id": patient.patient_id,
                "study_id": event["study_id"],
                "dicom_id": event["dicom_id"],
                "findings": [REPORT_START, *tokens[: self.max_tokens], REPORT_END],
                "reference": " ".join(tokens),
            }
            if features is not None:
                vector = features.get(str(event["dicom_id"]))
                if vector is None:
                    continue
                sample["image_features"] = vector
            else:
                sample["image"] = event["image_path"]
            samples.append(sample)
        return samples
