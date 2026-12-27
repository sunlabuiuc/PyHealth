"""Run a suite's evaluations one record at a time: resumable, shardable, comparable.

Each run writes one JSON record, atomically, named by its *portable id* (which does
not depend on where the data is mounted). That gives three properties a long campaign
needs:

* **Resume.** A run whose record already says ``success`` is skipped, so a killed job
  restarts where it stopped. Failed runs are retried only on request.
* **Sharding.** ``shard=(i, n)`` runs the runs whose portable id hashes to ``i`` of
  ``n``; independent processes, on different GPUs or servers, cover the grid together
  and disjointly.
* **Merging across machines.** Records from any machine match their runs by portable
  id, so :func:`load_results` pools them.

Records also store the GPU class each run used (``cpu`` for a run on the CPU) and the
code and library versions that produced it. :func:`write_report` flags a cell whose
seeds ran on different GPU classes or versions, since either can move numbers the
seeds are supposed to explain.

A record's ``private`` section holds the raw error text, which may contain patient
data. It never appears in a report, and records must not be published.
"""

from __future__ import annotations

import datetime
import json
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench.results import _result_value

from .aggregate import aggregate, write_csv, write_json
from .grid import Run
from .manifest import build_manifest, code_version, portable_id, write_manifest
from .spec import SuiteSpec
from .timing import TIMING_KEYS, method_timing

RECORD_VERSION = 1


def shard_of(portable: str, count: int) -> int:
    """Which of ``count`` shards a portable id belongs to (stable across machines).

    Examples:
        >>> shard_of("0123456789abcdef", 1)
        0
    """
    if count < 1:
        raise ValueError(f"shard count must be at least 1, got {count}")
    return int(portable[:12], 16) % count


def parse_shard(text: str) -> tuple[int, int]:
    """``"2/8"`` -> ``(2, 8)``.

    Raises:
        ValueError: If the text is not ``i/n`` with ``0 <= i < n``.

    Examples:
        >>> parse_shard("2/8")
        (2, 8)
    """
    try:
        index, count = (int(part) for part in text.split("/"))
    except ValueError:
        raise ValueError(f"shard must look like 'i/n', got {text!r}") from None
    if count < 1 or not 0 <= index < count:
        raise ValueError(f"shard {text!r} needs 0 <= i < n")
    return index, count


def record_path(out_dir: os.PathLike, portable: str) -> Path:
    """Where the record of a run is written under ``out_dir``.

    Examples:
        >>> record_path("runs/demo", "abc").name
        'abc.json'
    """
    return Path(out_dir) / "runs" / f"{portable}.json"


def _device_class(device: str) -> str:
    """The GPU model a run on ``device`` used, or the device type if it used none."""
    import torch

    if str(device).startswith("cuda") and torch.cuda.is_available():
        return torch.cuda.get_device_name(torch.device(device))
    return str(device).split(":")[0]


def _environment() -> dict[str, Any]:
    """The code and library versions of this process."""
    import numpy
    import torch

    return {
        **code_version(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": numpy.__version__,
    }


def _version_label(environment: Mapping[str, Any] | None) -> str:
    """One line naming the versions that must match for results to be pooled."""
    if not environment:
        return "unknown"
    dirty = "+modified" if environment.get("pyhealth_dirty") else ""
    return (
        f"{environment.get('pyhealth_commit') or 'unknown commit'}{dirty} "
        f"torch {environment.get('torch')} numpy {environment.get('numpy')}"
    )


def _write_record(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, sort_keys=True, allow_nan=False)
    os.replace(temporary, path)


def read_record(path: os.PathLike) -> dict[str, Any] | None:
    """A record, or None if the file is absent or unreadable (a half-written file).

    Examples:
        >>> read_record("no-such-record.json") is None
        True
    """
    try:
        with open(path, "r", encoding="utf-8") as handle:
            record = json.load(handle)
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) and "status" in record else None


def make_record(
    run: Run,
    result: Result,
    seconds: float,
    timing: Mapping[str, float] | None = None,
    environment: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize one finished run. Error text goes only into ``private``.

    ``timing`` holds the seconds the method spent calibrating and predicting, and
    ``environment`` the code and library versions (this process's if not given).

    Examples:
        >>> record = make_record(run, result, seconds=1.5)  # doctest: +SKIP
    """
    metadata = dict(result.metadata or {})
    error = metadata.pop("error", None)
    return {
        "version": RECORD_VERSION,
        "portable_id": portable_id(run.evaluation),
        "evaluation_id": run.evaluation.id,
        "cell": _result_value(dict(run.cell)),
        "seed": run.seed,
        "status": result.status,
        "metrics": _result_value(dict(result.metrics)),
        "metadata": _result_value(metadata),
        "private": {"error": None if error is None else str(error)[:2000]},
        "gpu": _device_class(run.evaluation.params["protocol"].get("device", "cpu")),
        "environment": dict(environment or _environment()),
        "seconds": round(seconds, 3),
        "timing": {key: round(value, 4) for key, value in (timing or {}).items()},
        "finished": datetime.datetime.now(datetime.UTC).isoformat(),
    }


def default_evaluate(evaluation: Evaluation, cache_dir: os.PathLike | None) -> Result:
    """Run one evaluation through CPBench.

    Examples:
        >>> result = default_evaluate(evaluation, cache_dir=None)  # doctest: +SKIP
    """
    from pyhealth.benchmarks.cpbench import CPBench

    return CPBench().evaluate([evaluation], cache_dir=cache_dir)[evaluation]


def run_suite(
    runs: Sequence[Run],
    out_dir: os.PathLike,
    *,
    cache_dir: os.PathLike | None = None,
    shard: tuple[int, int] = (0, 1),
    retry_failed: bool = False,
    limit: int | None = None,
    evaluate: Callable[[Evaluation, os.PathLike | None], Result] | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, int]:
    """Run this shard's share of the runs, skipping those already recorded.

    Args:
        runs: The expanded suite.
        out_dir: Where records are written (``<out_dir>/runs/<portable id>.json``).
        cache_dir: CPBench cache for datasets, checkpoints and base outputs.
        shard: ``(i, n)``: handle the runs whose portable id falls in shard ``i`` of ``n``.
        retry_failed: Re-run runs whose record says ``failed``.
        limit: Run at most this many (not counting skipped ones); for smoke checks.
        evaluate: ``(evaluation, cache_dir) -> Result``; defaults to
            :func:`default_evaluate`, looked up at call time. Replace it to test or to use
            another executor.
        log: Called with one line per run.

    Returns:
        Counts: ``selected``, ``skipped``, ``ran``, ``succeeded``, ``failed``.

    Examples:
        >>> counts = run_suite(runs, "runs/demo", shard=(0, 4))  # doctest: +SKIP
    """
    evaluate = evaluate or default_evaluate
    index, count = shard
    shard_of("0" * 12, count)  # validates count
    selected = [
        (run, portable_id(run.evaluation))
        for run in runs
        if shard_of(portable_id(run.evaluation), count) == index
    ]
    counts = {"selected": len(selected), "skipped": 0, "ran": 0, "succeeded": 0, "failed": 0}
    environment = _environment()  # the code that is loaded now, not at each record
    for run, portable in selected:
        existing = read_record(record_path(out_dir, portable))
        if existing is not None and (existing["status"] == "success" or not retry_failed):
            counts["skipped"] += 1
            continue
        if limit is not None and counts["ran"] >= limit:
            break
        started = time.time()
        with method_timing(run.evaluation.params["method"]["class"]) as timing:
            result = evaluate(run.evaluation, cache_dir)
        record = make_record(run, result, time.time() - started, timing, environment)
        _write_record(record_path(out_dir, portable), record)
        counts["ran"] += 1
        counts["succeeded" if result.status == "success" else "failed"] += 1
        log(
            f"{portable[:10]} {run.cell['dataset']}/{run.cell['model']}/{run.cell['method']} "
            f"alpha={run.cell['alpha']} seed={run.seed}"
            + f": {result.status} "
            f"({record['seconds']}s)"
            + ("" if result.status == "success" else f" [{record['metadata'].get('error_type')}]")
        )
    return counts


def load_records(out_dir: os.PathLike) -> dict[str, dict[str, Any]]:
    """Every readable record in a directory, keyed by portable id.

    Examples:
        >>> load_records("no-such-directory")
        {}
    """
    records = {}
    for path in sorted((Path(out_dir) / "runs").glob("*.json")):
        record = read_record(path)
        if record is not None:
            records[record["portable_id"]] = record
    return records


def load_results(
    runs: Sequence[Run], *out_dirs: os.PathLike
) -> tuple[dict[Evaluation, Result], dict[str, dict[str, Any]]]:
    """Results for ``runs`` pooled from one or more record directories.

    Records are matched by portable id, so directories written on different machines
    combine. When a run appears in several directories, a success wins over a failure.

    Returns:
        ``(results, records)``: results by Evaluation for ``aggregate``, and the
        matched records by portable id.

    Examples:
        >>> results = load_results(runs, "runs/demo")  # doctest: +SKIP
    """
    pooled: dict[str, dict[str, Any]] = {}
    for directory in out_dirs:
        for portable, record in load_records(directory).items():
            if portable not in pooled or (
                record["status"] == "success" and pooled[portable]["status"] != "success"
            ):
                pooled[portable] = record
    results: dict[Evaluation, Result] = {}
    matched: dict[str, dict[str, Any]] = {}
    for run in runs:
        portable = portable_id(run.evaluation)
        record = pooled.get(portable)
        if record is None:
            continue
        metadata = dict(record.get("metadata") or {})
        results[run.evaluation] = Result(record["status"], dict(record["metrics"]), metadata)
        matched[portable] = record
    return results, matched


def _add_timing(rows, runs, records) -> None:
    """Give each row the mean method seconds of its successful runs."""
    cells: dict[tuple, dict[str, list]] = {}  # in the order aggregate builds its rows
    for run in runs:
        cell = cells.setdefault(run.cell_key, {key: [] for key in TIMING_KEYS})
        record = records.get(portable_id(run.evaluation))
        if record is not None and record["status"] == "success":
            for key, value in (record.get("timing") or {}).items():
                cell[key].append(value)
    for row, cell in zip(rows, cells.values()):
        row.update({key: sum(v) / len(v) for key, v in cell.items() if v})


def write_report(
    suite: SuiteSpec,
    runs: Sequence[Run],
    out_dir: os.PathLike,
    *more_dirs: os.PathLike,
    roots=None,
) -> dict[str, Path]:
    """Aggregate pooled records into ``summary.json``, ``summary.csv`` and ``manifest.json``.

    Every row also carries ``gpu_classes`` (the GPU classes its runs used),
    ``mixed_hardware``, true when one cell's seeds ran on more than one class,
    ``code_versions`` and ``mixed_code``, true when they ran on more than one
    code or library version. The manifest lists every version the pooled records
    came from under ``record_versions``: more than one means cells may not be
    comparable with each other.

    Examples:
        >>> write_report(suite, runs, "runs/demo")  # doctest: +SKIP
    """
    results, records = load_results(runs, out_dir, *more_dirs)
    rows = aggregate(runs, results)
    _add_timing(rows, runs, records)
    by_cell: dict[tuple, tuple[set, set]] = {}  # in the order aggregate builds its rows
    for run in runs:
        devices, versions = by_cell.setdefault(run.cell_key, (set(), set()))
        record = records.get(portable_id(run.evaluation))
        if record is not None:
            devices.add(record.get("gpu", "unknown"))
            versions.add(_version_label(record.get("environment")))
    for row, (devices, versions) in zip(rows, by_cell.values()):
        row["gpu_classes"] = sorted(devices)
        row["mixed_hardware"] = len(devices) > 1
        row["code_versions"] = sorted(versions)
        row["mixed_code"] = len(versions) > 1
    out = Path(out_dir)
    manifest = build_manifest(suite, runs, results, roots=roots)
    manifest["record_versions"] = sorted(
        {_version_label(record.get("environment")) for record in records.values()}
    )
    return {
        "json": write_json(rows, out / "summary.json"),
        "csv": write_csv(rows, out / "summary.csv"),
        "manifest": write_manifest(manifest, out / "manifest.json"),
    }
