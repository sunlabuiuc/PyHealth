"""Aligned private medication predictions for replay without model calls.

Contributor: Giovanni Dall'Olio.
Part of BTY-107, evaluating the GiantMed medication-recommendation port.
Paper: https://doi.org/10.1145/3770854.3780297.
"""

import json
import math
import os
import stat
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral, Real
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

_FORMAT = "pyhealth.medication_predictions"
_VERSION = 1
_FIELDS = {
    "metadata",
    "medication_codes",
    "ddi_medication_codes",
    "patient_ids",
    "visit_ids",
    "y_true",
    "probabilities",
    "ddi_adj",
}


def _strings(values: Sequence[str], name: str, *, unique: bool = False) -> tuple:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a nonempty sequence of strings")
    try:
        result = tuple(values)
    except TypeError as exc:
        raise TypeError(f"{name} must be a nonempty sequence of strings") from exc
    if not result or any(
        not isinstance(v, str) or not v.strip() or "\0" in v for v in result
    ):
        raise ValueError(f"{name} must contain nonempty strings without NUL characters")
    if unique and len(set(result)) != len(result):
        raise ValueError(f"{name} must be unique")
    return result


def _matrix(values: ArrayLike, shape: tuple, name: str, *, binary=False):
    array = np.asarray(values)
    if array.shape != shape or array.dtype.kind not in "biuf":
        raise ValueError(f"{name} must be a numeric matrix with shape {shape}")
    if not np.isfinite(array).all() or np.any((array < 0) | (array > 1)):
        raise ValueError(f"{name} must contain finite values in [0, 1]")
    if binary and not np.isin(array, [0, 1]).all():
        raise ValueError(f"{name} must be binary")
    result = np.array(array, dtype=np.uint8 if binary else np.float64, copy=True)
    result.flags.writeable = False
    return result


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


@dataclass(frozen=True, repr=False, kw_only=True)
class MedicationPredictions:
    """One seed's aligned medication labels and predictions for multiple arms.

    Arrays are copied and made read-only. IDs are private strings; each
    (patient_id, visit_id) pair must be unique. Every arm shares the same rows
    and medication columns. The DDI vocabulary must explicitly match that
    column order; asymmetric binary adjacency is permitted, and either
    direction denotes an interaction. Diagonal entries do not denote pairs.

    Args:
        medication_codes: Unique codes in probability-column order.
        ddi_medication_codes: Codes in DDI-matrix order, equal to the above.
        patient_ids: One patient ID per visit, including repeated patients.
        visit_ids: One visit ID per row, unique within each patient.
        y_true: Binary matrix of shape (visits, medications).
        probabilities: Nonempty mapping of arm names to probability matrices
            of the same shape. Values must be finite and in [0, 1].
        ddi_adj: Binary medication-by-medication adjacency matrix.
        seed: Nonnegative experiment seed, less than 2**32.
        threshold: Inclusive decision threshold in [0, 1].
        provenance: JSON-compatible mapping, such as code, resource and
            checkpoint revisions. Copied and frozen; never included in scores.

    Examples:
        >>> batch = MedicationPredictions(
        ...     medication_codes=["A", "B"], ddi_medication_codes=["A", "B"],
        ...     patient_ids=["p1"], visit_ids=["v1"], y_true=[[1, 0]],
        ...     probabilities={"backbone": [[0.8, 0.1]]},
        ...     ddi_adj=[[0, 1], [1, 0]], seed=42,
        ... )
        >>> batch.seed
        42
    """

    medication_codes: Sequence[str]
    ddi_medication_codes: Sequence[str]
    patient_ids: Sequence[str]
    visit_ids: Sequence[str]
    y_true: ArrayLike
    probabilities: Mapping[str, ArrayLike]
    ddi_adj: ArrayLike
    seed: int
    threshold: float = 0.5
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        codes = _strings(self.medication_codes, "medication_codes", unique=True)
        ddi_codes = _strings(
            self.ddi_medication_codes, "ddi_medication_codes", unique=True
        )
        if codes != ddi_codes:
            raise ValueError("DDI medication order must match probability columns")
        patients = _strings(self.patient_ids, "patient_ids")
        visits = _strings(self.visit_ids, "visit_ids")
        if len(patients) != len(visits):
            raise ValueError("patient_ids and visit_ids must have matching lengths")
        if len(set(zip(patients, visits))) != len(patients):
            raise ValueError("Patient/visit pairs must be unique")
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, Integral)
            or not 0 <= self.seed < 2**32
        ):
            raise ValueError("seed must be an integer in [0, 2**32)")
        if (
            isinstance(self.threshold, bool)
            or not isinstance(self.threshold, Real)
            or not math.isfinite(self.threshold)
            or not 0 <= self.threshold <= 1
        ):
            raise ValueError("threshold must be finite and in [0, 1]")
        shape = (len(patients), len(codes))
        truth = _matrix(self.y_true, shape, "y_true", binary=True)
        adjacency = _matrix(
            self.ddi_adj, (len(codes), len(codes)), "ddi_adj", binary=True
        )
        if not isinstance(self.probabilities, Mapping) or not self.probabilities:
            raise ValueError("probabilities must map at least one arm to its matrix")
        _strings(tuple(self.probabilities), "arm names", unique=True)
        probabilities = {
            name: _matrix(values, shape, "probabilities")
            for name, values in self.probabilities.items()
        }
        if not isinstance(self.provenance, Mapping):
            raise TypeError("provenance must be a JSON-compatible mapping")
        try:
            provenance = json.loads(
                json.dumps(_plain(self.provenance), allow_nan=False)
            )
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError(
                "provenance must be a finite JSON-compatible mapping"
            ) from exc
        for key, value in {
            "medication_codes": codes,
            "ddi_medication_codes": ddi_codes,
            "patient_ids": patients,
            "visit_ids": visits,
            "y_true": truth,
            "ddi_adj": adjacency,
            "probabilities": MappingProxyType(probabilities),
            "seed": int(self.seed),
            "threshold": float(self.threshold),
            "provenance": _freeze(provenance),
        }.items():
            object.__setattr__(self, key, value)

    def __repr__(self):
        return (
            f"MedicationPredictions(visits={len(self.visit_ids)}, "
            f"medications={len(self.medication_codes)}, "
            f"arms={tuple(self.probabilities)}, seed={self.seed})"
        )


def _private_path(path: str | Path, *, create: bool) -> Path:
    path = Path(path).expanduser()
    if path.suffix != ".npz":
        raise ValueError("Prediction cache paths must end in .npz")
    # Resolve parent symlinks before checking Git boundaries, but never follow
    # the final file symlink. Worktrees have a .git file rather than a directory.
    path = path.parent.resolve() / path.name
    if any((parent / ".git").exists() for parent in path.parents):
        raise ValueError("Keep private prediction caches outside Git checkouts")
    if create:
        missing = []
        parent = path.parent
        while not parent.exists():
            missing.append(parent)
            parent = parent.parent
        for parent in reversed(missing):
            parent.mkdir(mode=0o700)
    if not path.parent.is_dir():
        raise ValueError("Prediction cache parent must be an existing directory")
    if os.name == "posix" and stat.S_IMODE(path.parent.stat().st_mode) & 0o077:
        raise ValueError("Prediction cache directory must have owner-only permissions")
    return path


def save_prediction_cache(path: str | Path, predictions: MedicationPredictions) -> Path:
    """Atomically create an owner-only NPZ cache outside Git checkouts.

    The cache contains patient/visit IDs, labels and all arm predictions. It
    is private, not anonymized. New directories use mode 0700 and the file
    uses 0600. Existing files are never overwritten. Existing parent
    directories must already have owner-only permissions on POSIX.

    Args:
        path: New .npz file in a private directory outside Git checkouts.
        predictions: Validated aligned predictions and provenance.

    Returns:
        Absolute path to the completed cache.

    Examples:
        >>> from pathlib import Path
        >>> from tempfile import TemporaryDirectory
        >>> batch = MedicationPredictions(
        ...     medication_codes=["A"], ddi_medication_codes=["A"],
        ...     patient_ids=["p"], visit_ids=["v"], y_true=[[1]],
        ...     probabilities={"refined": [[0.9]]}, ddi_adj=[[0]], seed=42,
        ... )
        >>> with TemporaryDirectory() as directory:
        ...     path = save_prediction_cache(Path(directory) / "run.npz", batch)
        ...     restored = load_prediction_cache(path)
        >>> restored.seed
        42
    """
    if not isinstance(predictions, MedicationPredictions):
        raise TypeError("predictions must be MedicationPredictions")
    path = _private_path(path, create=True)
    metadata = {
        "format": _FORMAT,
        "version": _VERSION,
        "arm_names": list(predictions.probabilities),
        "seed": predictions.seed,
        "threshold": predictions.threshold,
        "provenance": _plain(predictions.provenance),
    }
    fd, temporary = tempfile.mkstemp(prefix=".predictions-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez_compressed(
                stream,
                metadata=np.asarray(json.dumps(metadata, allow_nan=False)),
                medication_codes=np.asarray(predictions.medication_codes),
                ddi_medication_codes=np.asarray(predictions.ddi_medication_codes),
                patient_ids=np.asarray(predictions.patient_ids),
                visit_ids=np.asarray(predictions.visit_ids),
                y_true=predictions.y_true,
                probabilities=np.stack(list(predictions.probabilities.values())),
                ddi_adj=predictions.ddi_adj,
            )
            stream.flush()
            os.fsync(stream.fileno())
        # A hard link publishes a complete file without replacing an old run.
        os.link(temporary, path)
    finally:
        os.unlink(temporary)
    return path


def load_prediction_cache(path: str | Path) -> MedicationPredictions:
    """Load and validate private predictions without pickle or model calls.

    Args:
        path: Owner-only cache created by :func:`save_prediction_cache`.

    Returns:
        Validated predictions with the saved column/row order and provenance.

    Examples:
        >>> from pathlib import Path
        >>> from tempfile import TemporaryDirectory
        >>> batch = MedicationPredictions(
        ...     medication_codes=["A"], ddi_medication_codes=["A"],
        ...     patient_ids=["p"], visit_ids=["v"], y_true=[[1]],
        ...     probabilities={"refined": [[0.9]]}, ddi_adj=[[0]], seed=7,
        ... )
        >>> with TemporaryDirectory() as directory:
        ...     path = save_prediction_cache(Path(directory) / "run.npz", batch)
        ...     restored = load_prediction_cache(path)
        >>> restored.probabilities["refined"].tolist()
        [[0.9]]
    """
    path = _private_path(path, create=False)
    if path.is_symlink():
        raise ValueError("Prediction cache must not be a symlink")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Prediction cache must be a regular file")
        if os.name == "posix" and stat.S_IMODE(info.st_mode) & 0o077:
            raise ValueError("Prediction cache file must have owner-only permissions")
        try:
            with np.load(stream, allow_pickle=False) as archive:
                if set(archive.files) != _FIELDS:
                    raise ValueError("Unexpected prediction cache fields")
                metadata_array = archive["metadata"]
                if metadata_array.ndim != 0 or metadata_array.dtype.kind != "U":
                    raise ValueError("Invalid prediction cache metadata")
                metadata = json.loads(metadata_array.item())
                if (
                    not isinstance(metadata, dict)
                    or set(metadata)
                    != {
                        "format",
                        "version",
                        "arm_names",
                        "seed",
                        "threshold",
                        "provenance",
                    }
                    or metadata["format"] != _FORMAT
                    or type(metadata["version"]) is not int
                    or metadata["version"] != _VERSION
                ):
                    raise ValueError("Unsupported prediction cache format")
                arms = _strings(metadata["arm_names"], "arm names", unique=True)
                values = archive["probabilities"]
                if values.ndim != 3 or len(values) != len(arms):
                    raise ValueError("Invalid prediction cache arm matrices")
                return MedicationPredictions(
                    medication_codes=archive["medication_codes"].tolist(),
                    ddi_medication_codes=archive["ddi_medication_codes"].tolist(),
                    patient_ids=archive["patient_ids"].tolist(),
                    visit_ids=archive["visit_ids"].tolist(),
                    y_true=archive["y_true"],
                    probabilities=dict(zip(arms, values)),
                    ddi_adj=archive["ddi_adj"],
                    seed=metadata["seed"],
                    threshold=metadata["threshold"],
                    provenance=metadata["provenance"],
                )
        except (ValueError, TypeError, KeyError, EOFError, zipfile.BadZipFile) as exc:
            raise ValueError("Invalid prediction cache contents") from exc
