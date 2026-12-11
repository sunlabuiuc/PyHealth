"""Write CPBench results to one JSON file."""

import json
import math
import os
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pyhealth.benchmarks import Evaluation, Result


def save_results(results: Mapping[Evaluation, Result], path: Path) -> None:
    """Atomically write an evaluation-to-result mapping to one JSON file.

    Records are keyed by evaluation ID. Each includes the serialized evaluation,
    status, metrics, metadata and artifact path. This replaces the complete file;
    combine mappings before calling to save results from multiple evaluate calls.

    NumPy arrays/scalars become ordinary JSON values, Paths become strings, and
    non-finite numbers become null. The supplied evaluations/results are unchanged.
    Mappings must have string keys; unsupported values raise TypeError before an
    existing destination is replaced. No files are loaded or merged implicitly.

    Examples:
        >>> ev = Evaluation({"seed": 0})
        >>> with TemporaryDirectory() as directory:
        ...     path = Path(directory) / "results.json"
        ...     save_results({ev: Result("success", {"score": float("nan")})}, path)
        ...     saved = json.loads(path.read_text())
        ...     print(saved[ev.id]["metrics"])
        {'score': None}
    """
    records = {
        evaluation.id: {
            "evaluation": evaluation.to_dict(),
            "status": result.status,
            "metrics": _result_value(result.metrics),
            "metadata": _result_value(result.metadata),
            "artifact": _result_value(result.artifact),
        }
        for evaluation, result in results.items()
    }
    content = json.dumps(records, allow_nan=False, indent=2, sort_keys=True) + "\n"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=path.parent, prefix=f".{path.name}.") as temporary:
        pending = Path(temporary) / "results.json"
        pending.write_text(content, encoding="utf-8")
        os.replace(pending, path)


def _result_value(value):
    """Prepare result values for strict JSON without changing numerical results."""
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("result mapping keys must be strings")

        return {key: _result_value(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [_result_value(item) for item in value]

    if isinstance(value, np.ndarray):
        return _result_value(value.tolist())

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None

    return value
