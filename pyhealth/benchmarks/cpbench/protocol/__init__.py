"""Benchmark suites and their expansion into CPBench evaluations."""

from .aggregate import aggregate, flatten, write_csv, write_json
from .grid import Run, expand, resolve
from .manifest import (
    ManifestMismatch,
    build_manifest,
    compare_manifests,
    portable_id,
    require_comparable,
    suite_hash,
    write_manifest,
)
from .runner import (
    default_evaluate,
    load_records,
    load_results,
    parse_shard,
    run_suite,
    shard_of,
    write_report,
)
from .spec import (
    ClassRef,
    DatasetEntry,
    MethodSpec,
    ModelSpec,
    SplitSpec,
    SuiteSpec,
    default_suite_path,
    load_suite,
    parse_suite,
)

__all__ = [
    "ClassRef",
    "DatasetEntry",
    "ManifestMismatch",
    "MethodSpec",
    "ModelSpec",
    "Run",
    "SplitSpec",
    "SuiteSpec",
    "aggregate",
    "build_manifest",
    "compare_manifests",
    "default_evaluate",
    "default_suite_path",
    "expand",
    "flatten",
    "load_records",
    "load_results",
    "load_suite",
    "parse_shard",
    "parse_suite",
    "portable_id",
    "require_comparable",
    "resolve",
    "run_suite",
    "shard_of",
    "suite_hash",
    "write_csv",
    "write_json",
    "write_manifest",
    "write_report",
]
