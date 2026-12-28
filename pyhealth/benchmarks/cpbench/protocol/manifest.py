"""Run manifests: what produced a set of results, and whether two sets are comparable.

A manifest records the code version, library versions, hardware, the suite and every
run's identity. Evaluation ids contain machine-specific paths (the dataset root), so
each run also gets a *portable id* that leaves them out: the same experiment has the
same portable id wherever the data is mounted. Results from different code or library
versions, or different suites, must not be pooled, and
:func:`require_comparable` refuses to.
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pyhealth.benchmarks import Evaluation

from .grid import Run
from .spec import SuiteSpec

# Dataset parameters that name a place or a worker count, not the experiment.
MACHINE_PARAMETERS = frozenset(
    {"root", "ehr_root", "cache_dir", "metadata_cache_dir", "metadata_dir", "num_workers"}
)

# Versions and the suite must match for results to be pooled.
COMPARABLE_FIELDS = (
    "pyhealth_version",
    "pyhealth_commit",
    "pyhealth_dirty",
    "torch",
    "numpy",
    "suite_hash",
)


class ManifestMismatch(ValueError):
    """Raised when manifests describe results that must not be combined.

    Examples:
        >>> issubclass(ManifestMismatch, ValueError)
        True
    """


def portable_id(evaluation: Evaluation) -> str:
    """Identity of an evaluation that does not depend on where the data lives.

    Examples:
        >>> from collections import OrderedDict
        >>> a = Evaluation({"dataset": {"class": OrderedDict, "params": {"root": "/a"}}})
        >>> b = Evaluation({"dataset": {"class": OrderedDict, "params": {"root": "/b"}}})
        >>> portable_id(a) == portable_id(b) and a.id != b.id
        True
    """
    params = json.loads(json.dumps(evaluation.to_dict()))
    dataset = params.get("dataset")
    if isinstance(dataset, dict) and isinstance(dataset.get("params"), dict):
        for name in MACHINE_PARAMETERS & set(dataset["params"]):
            del dataset["params"][name]
        for source in dataset["params"].get("sources", {}).values():  # pooled datasets
            source.pop("root", None)
    return Evaluation.from_dict(params).id


def suite_hash(suite: SuiteSpec) -> str:
    """Hash of a suite's canonical JSON.

    Examples:
        >>> digest = suite_hash(load_suite())  # doctest: +SKIP
    """
    text = json.dumps(dataclasses.asdict(suite), sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def _git(directory: Path, *args: str) -> str | None:
    try:
        output = subprocess.run(
            ["git", "-C", str(directory), *args],
            capture_output=True, text=True, timeout=30, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return output.stdout.strip()


def code_version() -> dict[str, Any]:
    """PyHealth's release, and the commit and cleanliness of its checkout.

    Examples:
        >>> version = code_version()  # doctest: +SKIP
    """
    import pyhealth

    # A copy of the code without .git (for example on a RAM disk) cannot ask git, so
    # the launcher passes what it knows: CPBENCH_COMMIT and CPBENCH_DIRTY (0 or 1).
    if os.environ.get("CPBENCH_COMMIT"):
        return {
            "pyhealth_version": pyhealth.__version__,
            "pyhealth_commit": os.environ["CPBENCH_COMMIT"],
            "pyhealth_dirty": os.environ.get("CPBENCH_DIRTY", "0") not in ("", "0"),
        }
    directory = Path(pyhealth.__file__).resolve().parent
    commit = _git(directory, "rev-parse", "HEAD")
    status = _git(directory, "status", "--porcelain", "--untracked-files=no")
    return {
        "pyhealth_version": pyhealth.__version__,  # all a pip install can tell
        "pyhealth_commit": commit,
        "pyhealth_dirty": None if status is None else bool(status),
    }


def hardware_description() -> dict[str, Any]:
    """GPUs and CPU count of this machine (no hostname).

    Examples:
        >>> isinstance(hardware_description(), dict)
        True
    """
    import torch

    gpus = []
    if torch.cuda.is_available():
        gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return {
        "gpus": gpus,
        "gpu_classes": sorted(set(gpus)),
        "cuda": torch.version.cuda,
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
    }


def dataset_fingerprints(suite: SuiteSpec, roots=None) -> dict[str, Any]:
    """Root path and marker-file sizes of each registered dataset a suite uses.

    Examples:
        >>> fingerprints = dataset_fingerprints(load_suite())  # doctest: +SKIP
    """
    import glob

    from ..registry.datasets import get_spec, resolve_root

    found: dict[str, Any] = {}
    for entry in suite.datasets:
        try:
            spec = get_spec(entry.name)
            members = {site: get_spec(site) for site in spec.pooled} or {None: spec}
            places = {site: (member, resolve_root(member, roots)) for site, member in members.items()}
        except Exception as error:  # a custom dataset, or one that is not mounted here  # noqa: BLE001 - recorded per run, not fatal
            found[entry.name] = {"unresolved": str(error)[:200]}
            continue
        described = {}
        for site, (member, root) in places.items():
            files = sorted(glob.glob(str(root / member.root_marker)))[:5]
            described[site] = {
                "root": str(root),
                "marker": member.root_marker,
                "marker_files": [
                    {"name": Path(f).name, "bytes": os.stat(f).st_size}
                    for f in files if os.path.isfile(f)
                ],
            }
        found[entry.name] = described.get(None, described)
    return found


def build_manifest(
    suite: SuiteSpec,
    runs: Sequence[Run],
    results: Mapping[Any, Any],
    *,
    roots=None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Describe a finished (or partly finished) run of a suite.

    Args:
        suite: The suite that was expanded.
        runs: Its runs.
        results: Mapping from Evaluation to Result, as ``CPBench.evaluate`` returns.
        roots: Dataset root overrides used for the fingerprints.
        extra: Free-form additions, such as the cluster or job id.

    Examples:
        >>> manifest = build_manifest(suite, runs, results)  # doctest: +SKIP
    """
    import numpy
    import torch

    manifest: dict[str, Any] = {
        "created": datetime.datetime.now(datetime.UTC).isoformat(),
        "suite": dataclasses.asdict(suite),
        "suite_hash": suite_hash(suite),
        **code_version(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": numpy.__version__,
        "hardware": hardware_description(),
        "datasets": dataset_fingerprints(suite, roots),
        "runs": [
            {
                "evaluation_id": run.evaluation.id,
                "portable_id": portable_id(run.evaluation),
                "cell": dict(run.cell),
                "seed": run.seed,
                "status": results[run.evaluation].status if run.evaluation in results else "missing",
            }
            for run in runs
        ],
    }
    if extra:
        manifest["extra"] = dict(extra)
    return manifest


def write_manifest(manifest: Mapping[str, Any], path: os.PathLike) -> Path:
    """Write a manifest as JSON, atomically.

    Examples:
        >>> write_manifest(manifest, "runs/demo/manifest.json")  # doctest: +SKIP
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True, default=str, allow_nan=False)
    os.replace(temporary, path)
    return path


def compare_manifests(first: Mapping[str, Any], second: Mapping[str, Any]) -> list[str]:
    """Reasons two manifests' results should not be pooled (empty when comparable).

    Hardware classes are reported but, on their own, are not a reason: a result is
    tied to a GPU class by the manifest, so cross-hardware comparisons stay visible.

    Examples:
        >>> reasons = compare_manifests(first, second)  # doctest: +SKIP
    """
    problems = [
        f"{field}: {first.get(field)!r} != {second.get(field)!r}"
        for field in COMPARABLE_FIELDS
        if first.get(field) != second.get(field)
    ]
    return problems


def require_comparable(manifests: Sequence[Mapping[str, Any]]) -> None:
    """Raise :class:`ManifestMismatch` unless every manifest matches the first.

    Examples:
        >>> require_comparable([])
    """
    problems: list[str] = []
    for index, other in enumerate(manifests[1:], start=1):
        for problem in compare_manifests(manifests[0], other):
            problems.append(f"manifest {index}: {problem}")
    if problems:
        raise ManifestMismatch("results are not comparable: " + "; ".join(problems))
