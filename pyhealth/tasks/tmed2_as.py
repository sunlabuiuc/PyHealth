"""Study-level classification of aortic stenosis severity."""

from collections import defaultdict
from typing import Any, ClassVar

import torch
from torch.nn.utils.rnn import pad_sequence

from pyhealth.data import Patient
from pyhealth.processors import ImageProcessor
from pyhealth.processors.base_processor import FeatureProcessor

from .base_task import BaseTask


class TMED2ImageBagProcessor(FeatureProcessor):
    """Keep frame paths in the sample cache and load pixels during collation.

    Examples:
        >>> processor = TMED2ImageBagProcessor()
        >>> processor.process([("frame.png", 0.75)])
        [('frame.png', 0.75)]
    """

    def __init__(self) -> None:
        self.image = ImageProcessor(image_size=112, mode="RGB")

    def process(self, value: list[tuple[str, float]]) -> list[tuple[str, float]]:
        """Keep frame paths and their aligned supervision scores.

        Args:
            value: The study's ordered (path, relevance) pairs.

        Returns:
            The same pairs, ready to store in the sample cache.
        """
        return value

    def collate(
        self, items: list[list[tuple[str, float]]]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Load RGB frames and pad unequal study lengths to the batch maximum.

        Args:
            items: One list of (path, relevance) pairs per study.

        Returns:
            Padded frames, a boolean valid-frame mask, and padded view scores.

        Raises:
            ValueError: A study has no frames.
        """
        bags = []
        scores = []
        for bag in items:
            if not bag:
                raise ValueError(
                    "An echocardiogram study must contain at least one frame."
                )
            paths, relevance = zip(*bag)
            bags.append(torch.stack([self.image.process(path) for path in paths]))
            scores.append(torch.tensor(relevance, dtype=torch.float32))
        images = pad_sequence(bags, batch_first=True)
        lengths = torch.tensor([len(bag) for bag in bags])
        mask = torch.arange(images.size(1))[None, :] < lengths[:, None]
        return images, mask, pad_sequence(scores, batch_first=True, padding_value=-1)


class TMED2AorticStenosis(BaseTask):
    """Predict no AS, early AS or significant AS for each TMED-2 study.

    A patient with multiple scans yields one sample per study, sharing the
    patient ID. The image bag includes every available frame in that study.

    Examples:
        >>> task = TMED2AorticStenosis()
        >>> task.output_schema["severity"]
        ('multiclass', {'labels': 3})
    """

    task_name = "tmed2_aortic_stenosis"
    input_schema: ClassVar[dict[str, type[FeatureProcessor]]] = {
        "image_bag": TMED2ImageBagProcessor,
    }
    output_schema: ClassVar[dict[str, tuple[str, dict[str, int]]]] = {
        "severity": ("multiclass", {"labels": 3}),
    }

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        """Collect a patient's frame events into study-level labeled samples.

        Args:
            patient: A patient with ``tmed2_images`` events.

        Returns:
            One labeled sample per study, ordered by study ID.

        Raises:
            ValueError: A study has conflicting or out-of-range severity labels.
        """
        studies = defaultdict(list)
        for event in patient.get_events(event_type="tmed2_images"):
            studies[event.study].append(event)
        samples = []
        for study, events in sorted(studies.items()):
            labels = {int(event.diagnosis) for event in events}
            if len(labels) != 1 or not labels <= {0, 1, 2}:
                raise ValueError(f"Study {study} needs one valid severity label.")
            bag = [
                (event.image_path, float(event.relevance))
                for event in sorted(events, key=lambda event: event.image_path)
            ]
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "record_id": study,
                    "image_bag": bag,
                    "severity": labels.pop(),
                }
            )
        return samples
