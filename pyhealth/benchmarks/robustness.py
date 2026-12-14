"""Utilities for reproducible robustness evaluation."""

import hashlib
from collections.abc import Iterable, Iterator
from typing import Any

import torch


def _sample_seed(seed: int, patient_id: Any) -> int:
    """Creates a deterministic random seed for one patient.

    The resulting seed depends only on the global seed and patient identifier,
    so masking is independent of dataloader order and batch size.
    """
    key = f"{seed}:{patient_id}".encode()
    digest = hashlib.sha256(key).digest()
    return int.from_bytes(digest[:8], byteorder="little") % (2**63 - 1)


def masked_history_batches(
    dataloader: Iterable[dict[str, Any]],
    mask_rate: float,
    seed: int,
) -> Iterator[dict[str, Any]]:
    """Yields batches with diagnosis-history entries reproducibly hidden.

    Each non-padding diagnosis in ``conditions`` is independently removed
    with probability ``mask_rate``. Randomness is seeded separately for each
    patient, making the corruption stable when dataloader batch size or order
    changes. Samples sharing the same patient identifier also share the same random
    sequence. For tasks with multiple samples per patient, this can correlate
    mask positions across that patient's samples.

    Padding entries remain unchanged and all other batch fields are preserved.

    Args:
        dataloader: Iterable yielding model-ready PyHealth batches containing
            ``conditions`` and ``patient_id``.
        mask_rate: Fraction of historical diagnoses to hide, in [0, 1].
        seed: Global random seed controlling the corruption.

    Yields:
        Copies of the original batches with masked ``conditions`` tensors.

    Examples:
        >>> batch = {
        ...     "patient_id": ["p0"],
        ...     "conditions": torch.tensor([[[2, 3, 0]]]),
        ... }
        >>> masked = next(
        ...     masked_history_batches([batch], mask_rate=1.0, seed=0)
        ... )
        >>> masked["conditions"].tolist()
        [[[0, 0, 0]]]

    Raises:
        ValueError: If ``mask_rate`` is outside [0, 1].
        KeyError: If a batch does not contain ``conditions`` or ``patient_id``.
        ValueError: If the number of patient identifiers does not match the
            batch size.
    """
    if not 0.0 <= mask_rate <= 1.0:
        raise ValueError(
            f"mask_rate must be between 0 and 1, got {mask_rate}."
        )

    for batch in dataloader:
        if "conditions" not in batch:
            raise KeyError("Batch must contain 'conditions'.")
        if "patient_id" not in batch:
            raise KeyError(
                "Batch must contain 'patient_id' for reproducible masking."
            )

        masked = dict(batch)
        conditions = batch["conditions"].clone()
        patient_ids = batch["patient_id"]

        if len(patient_ids) != conditions.shape[0]:
            raise ValueError(
                "Number of patient IDs must match the conditions batch size."
            )

        for row, patient_id in enumerate(patient_ids):
            valid = conditions[row] > 0
            valid_count = int(valid.sum().item())

            if valid_count == 0:
                continue

            generator = torch.Generator()
            generator.manual_seed(_sample_seed(seed, patient_id))

            random_values = torch.rand(
                valid_count,
                generator=generator,
            ).to(conditions.device)

            hide = random_values < mask_rate
            valid_positions = valid.nonzero(as_tuple=True)

            selected_positions = tuple(
                positions[hide] for positions in valid_positions
            )
            conditions[row][selected_positions] = 0

        masked["conditions"] = conditions
        yield masked
