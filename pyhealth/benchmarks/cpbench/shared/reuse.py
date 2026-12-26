"""Work shared between runs, and the time it counts for.

Some work done for a method depends only on inputs that many runs share, such as a
helper model of the training data or weights that do not depend on the level. It is
computed once and saved, and every run that uses it is charged the time it took, so
the reported calibration time does not depend on which run happened to come first.
"""

from __future__ import annotations

import contextlib
import os
import pickle
import time
from pathlib import Path

from filelock import FileLock

_accounts: list = []


@contextlib.contextmanager
def account(seconds: dict):
    """Collect charges made inside the block into ``seconds``.

    Examples:
        >>> seconds = {"calibration_seconds": 0.0}
        >>> with account(seconds):
        ...     charge(2.0)
        >>> seconds["calibration_seconds"]
        2.0
    """
    _accounts.append(seconds)
    try:
        yield seconds
    finally:
        _accounts.pop()


def charge(spent: float, key: str = "calibration_seconds") -> None:
    """Count time spent for the method outside its own timed calls.

    Examples:
        >>> charge(1.0)
    """
    if _accounts:
        _accounts[-1][key] += spent


def patient_ids(dataset) -> list:
    """The patient of every row of a sample dataset, without reading the samples.

    Examples:
        >>> patients = patient_ids(sample_dataset)  # doctest: +SKIP
    """
    ids = [None] * len(dataset)
    for patient, rows in dataset.patient_to_index.items():
        for row in rows:
            ids[row] = str(patient)
    return ids


def once(path: Path | None, compute):
    """``compute()``, saved at ``path`` and reused.

    Returns ``(value, seconds, reused)``: how long computing it took, then or now.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     first = once(Path(folder) / "value.pkl", lambda: 1)
        ...     second = once(Path(folder) / "value.pkl", lambda: 2)
        >>> first[0], second[0], first[2], second[2], first[1] == second[1]
        (1, 1, False, True, True)
    """
    if path is None:
        start = time.perf_counter()
        value = compute()
        return value, time.perf_counter() - start, False
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock"):
        if path.exists():
            with open(path, "rb") as file:
                value, spent = pickle.load(file)
            return value, spent, True
        start = time.perf_counter()
        value = compute()
        spent = time.perf_counter() - start
        pending = path.with_suffix(".tmp")
        with open(pending, "wb") as file:
            pickle.dump((value, spent), file)
        os.replace(pending, path)
    return value, spent, False
