"""Cancer-type classification task for TCGA BulkRNABert embeddings."""

import json
from typing import Any, ClassVar

import numpy as np

from pyhealth.data import Patient
from pyhealth.tasks import BaseTask

TCGA_COHORTS: tuple[str, ...] = (
    "ACC",
    "BLCA",
    "BRCA",
    "CESC",
    "CHOL",
    "COAD",
    "DLBC",
    "ESCA",
    "GBM",
    "HNSC",
    "KICH",
    "KIRC",
    "KIRP",
    "LAML",
    "LGG",
    "LIHC",
    "LUAD",
    "LUSC",
    "MESO",
    "OV",
    "PAAD",
    "PCPG",
    "PRAD",
    "READ",
    "SARC",
    "SKCM",
    "STAD",
    "TGCT",
    "THCA",
    "THYM",
    "UCEC",
    "UCS",
    "UVM",
)


class TCGACancerClassification(BaseTask):
    """Classify a TCGA patient's cancer type from a BulkRNABert embedding.

    Input:
        - embedding: cached 256-dimensional BulkRNABert representation.

    Output:
        - cancer_type: one of the 33 TCGA cancer cohort labels.

    Embeddings are generated offline using the frozen BulkRNABert encoder.
    This task does not accept raw RNA-seq expression vectors.

    Example:
        >>> from pyhealth.tasks import TCGACancerClassification
        >>> task = TCGACancerClassification()
        >>> task.task_name
        'TCGACancerClassification'

    """

    task_name: str = "TCGACancerClassification"

    input_schema: ClassVar[dict[str, str]] = {"embedding": "tensor"}

    output_schema: ClassVar[dict[str, Any]] = {
        "cancer_type": ("multiclass", {"labels": list(TCGA_COHORTS)})
    }

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        """Generate a cancer classification sample for one patient.

        Extracts the patient's cached BulkRNABert embedding and TCGA
        cohort label from their event data.

        Args:
            patient: Patient containing exactly one TCGA RNA-seq event.

        Returns:
            A list containing one classification sample with patient ID,
            embedding, and cancer type. Returns an empty list if the
            patient has no TCGA RNA-seq events.

        Raises:
            ValueError: If the patient has multiple events, required fields
                are missing, the cohort is unknown, or the embedding is
                invalid.
        """
        events = patient.get_events(event_type="tcga_rna_seq")

        if not events:
            return []

        if len(events) > 1:
            raise ValueError(
                f"Expected exactly one tcga_rna_seq event for patient "
                f"{patient.patient_id}, got {len(events)}"
            )

        event = events[0]

        try:
            raw_cohort = event["cohort"]
            raw_embedding = event["embedding"]
        except KeyError as err:
            raise ValueError(
                f"Missing field {err} for patient {patient.patient_id}"
            ) from err

        cohort = str(raw_cohort).removeprefix("TCGA-")

        if cohort not in TCGA_COHORTS:
            raise ValueError(f"Unknown TCGA cohort: {cohort!r}")

        try:
            if isinstance(raw_embedding, str):
                embedding = np.asarray(
                    json.loads(raw_embedding), dtype=np.float32
                )
            else:
                embedding = np.asarray(raw_embedding, dtype=np.float32)
        except (TypeError, ValueError) as err:
            raise ValueError(
                f"Invalid embedding for patient {patient.patient_id}: {err}"
            ) from err

        if embedding.shape != (256,):
            raise ValueError(
                f"Embedding must be shape (256,), got {embedding.shape}"
            )

        if not np.isfinite(embedding).all():
            raise ValueError("Embedding contains non-finite values")

        return [
            {
                "patient_id": patient.patient_id,
                "embedding": embedding,
                "cancer_type": cohort,
            }
        ]
