"""Facts about a SampleDataset that search and evaluation both need."""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import itertools
import logging
import os
import secrets
import traceback
from collections.abc import Iterator, Sequence
from typing import Any

from pyhealth.datasets import SampleDataset
from pyhealth.processors import LabelProcessor

MAX_LABEL_SCAN = 50000
"""Most samples whose labels are read to count positives; reading a label runs
the sample's processors, so larger datasets skip the count."""

_PATIENT_SALT = secrets.token_bytes(16)


def sample_patient_ids(
    ids: Sequence[Any], salt: bytes | None = None
) -> list[str]:
    """Patient ids as short salted one-way hashes, for code that should not
    see raw ids.

    Examples:
        >>> sample_patient_ids(["p1", "p1", "p2"])[0] == sample_patient_ids(["p1"])[0]
        True
    """
    key = _PATIENT_SALT if salt is None else salt
    return [
        hmac.new(key, str(i).encode("utf-8"), hashlib.sha256).hexdigest()[:12]
        for i in ids
    ]


def _probe_indices(dataset: SampleDataset, n: int, scan: int = 1000) -> list[int]:
    """Up to ``n`` sample indices, taking each label value in turn."""
    key = next(iter(dataset.output_schema))
    by_label: dict[float, list[int]] = {}
    for i in range(min(len(dataset), scan)):
        try:
            label = float(dataset[i][key])
        except (TypeError, ValueError, RuntimeError):  # not a single number
            return list(range(min(n, len(dataset))))
        by_label.setdefault(label, []).append(i)
    rounds = itertools.zip_longest(*by_label.values())
    picked = [i for group in rounds for i in group if i is not None]
    return sorted(picked[:n])


@contextlib.contextmanager
def _quiet_trainer() -> Iterator[None]:
    """Hides the Trainer's per-epoch log lines while a trial trains."""
    trainer_logger = logging.getLogger("pyhealth.trainer")
    level = trainer_logger.level
    trainer_logger.setLevel(max(level, logging.WARNING))
    try:
        yield
    finally:
        trainer_logger.setLevel(level)


def describe_task(train_dataset: SampleDataset, val_dataset: SampleDataset) -> str:
    """A plain-text task summary for prompts: schema, sizes and label counts.

    Only aggregate numbers are included, never individual samples.

    Examples:
        >>> print(describe_task(train_ds, val_ds))  # doctest: +SKIP
    """
    lines = [
        f"Inputs: {_schema_names(train_dataset.input_schema)}",
        (
            f"Label: {_schema_names(train_dataset.output_schema)} "
            f"(type: {_label_mode(train_dataset)})"
        ),
        (
            f"Training samples: {len(train_dataset)}; validation samples: "
            f"{len(val_dataset)}"
        ),
    ]
    for key, proc in getattr(train_dataset, "input_processors", {}).items():
        try:
            lines.append(f"- {key}: {type(proc).__name__}, size {proc.size()}")
        except Exception:  # noqa: BLE001 - size() is optional on processors
            lines.append(f"- {key}: {type(proc).__name__}")
    if _label_mode(train_dataset) == "binary":
        positives = _positive_count(train_dataset)
        if positives is not None:
            lines.append(
                f"Training positives: {positives} of {len(train_dataset)} "
                f"({positives / max(len(train_dataset), 1):.1%})"
            )
    return "\n".join(lines)


def _label_mode(dataset: SampleDataset) -> str:
    """The label type: the ``mode`` of the dataset's label processor."""
    processor = next(iter(dataset.output_processors.values()), None)
    return processor.mode if isinstance(processor, LabelProcessor) else "unknown"


def _schema_names(schema: dict) -> str:
    return ", ".join(
        f"{k} ({v if isinstance(v, str) else getattr(v, '__name__', type(v).__name__)})"
        for k, v in schema.items()
    )


def _positive_count(dataset: SampleDataset) -> int | None:
    key = next(iter(dataset.output_schema))
    if len(dataset) > MAX_LABEL_SCAN:
        return None
    try:
        return int(sum(float(dataset[i][key]) > 0.5 for i in range(len(dataset))))
    except Exception:  # noqa: BLE001 - labels that are not 0/1 scalars
        return None


# ---- errors as text ---------------------------------------------------------
def describe_error(error: BaseException, message: bool = True) -> str:
    """An error as text, with the line that raised it.

    A bare ``assert`` has no message, so the failing line is the only clue a
    proposer gets about what to change. With ``message=False`` the message is
    left out: an exception raised while reading a sample can quote a raw
    value, so this is the form shown to a proposer.

    Examples:
        >>> try:
        ...     assert 197 % 4 == 0
        ... except AssertionError as e:
        ...     print(describe_error(e))  # doctest: +ELLIPSIS
        AssertionError: (no message) at ...: assert 197 % 4 == 0
        >>> def parse(value):
        ...     return int(value)
        >>> try:
        ...     parse("a raw value")
        ... except ValueError as e:
        ...     print(describe_error(e, message=False))  # doctest: +ELLIPSIS
        ValueError at ...: return int(value)
    """
    text = type(error).__name__
    if message:
        try:
            err_msg = str(error)[:300]
        except Exception:  # noqa: BLE001 - broken custom __str__
            err_msg = "<unprintable>"
        text += f": {err_msg or '(no message)'}"
    if isinstance(error, SyntaxError) and error.lineno is not None:
        fname = os.path.basename(error.filename or "<string>")
        text += f" at {fname}:{error.lineno}"
        if error.text:
            text += f": {error.text.strip()[:200]}"
        return text
    frames = traceback.extract_tb(error.__traceback__)
    if frames:
        last = frames[-1]
        text += f" at {os.path.basename(last.filename)}:{last.lineno}"
        if last.line:
            text += f": {last.line[:200]}"
    return text
