"""MedNLI task for our reproduction of Li et al. (2025).

Contributors: Qinxi Yu, Henry Che
Paper: "Are Clinical T5 Models Better for Clinical Text?" (ML4H 2025)
    https://proceedings.mlr.press/v259/li25a.html
"""

from typing import Any, ClassVar

from ..data import Patient
from .base_task import BaseTask

MEDNLI_LABELS = ("entailment", "contradiction", "neutral")


class MedNLIClassification(BaseTask):
    """One sample per MedNLI pair: premise + hypothesis -> 3-way label.

    We keep ``pair_id`` and ``split`` in each sample so predictions can be
    matched back to the original pairs.

    Examples:
        >>> dataset = MedNLIDataset(root="/path/to/mednli/1.0.0")
        >>> samples = dataset.set_task(MedNLIClassification())
    """

    task_name: str = "MedNLIClassification"
    input_schema: ClassVar[dict[str, str]] = {"premise": "text", "hypothesis": "text"}
    output_schema: ClassVar[dict[str, str]] = {"label": "multiclass"}

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        return [
            {
                "patient_id": patient.patient_id,
                "pair_id": str(e.pair_id),
                "split": e.split,
                "premise": e.premise,
                "hypothesis": e.hypothesis,
                "label": e.gold_label,
            }
            for e in patient.get_events(event_type="mednli")
            if e.gold_label in MEDNLI_LABELS  # skip unlabeled pairs
        ]
