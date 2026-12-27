"""Command line for CPBench: ``python -m pyhealth.benchmarks.cpbench``.

Commands::

    list-datasets   the registered datasets
    check           are the data roots there, and what would run?
    run             run (or resume) every combination, writing one record per run
    report          aggregate records into summary and manifest
    compat          which methods of a suite run on which dataset and model?

What to run is a suite: ``--suite S``, the path of a suite YAML or the name of a
packaged suite (for example ``smoke``)::

    python -m pyhealth.benchmarks.cpbench run \\
        --suite suite.yaml --data /path/to/mimiciv --cache cache --out results

Data roots come from ``--data DIR`` (a suite with one dataset), ``--roots FILE`` (a
YAML mapping dataset names to paths) or the ``CPBENCH_ROOT_<NAME>`` /
``CPBENCH_DATA_ROOTS`` variables; the cache from ``--cache`` or
``CPBENCH_CACHE_DIR``.

Spread a campaign over GPUs or servers by starting one ``run`` per shard
(``--shard 0/8``, ``--shard 1/8``, ...) with its own ``CUDA_VISIBLE_DEVICES``, then
``report`` over the directories they wrote.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import yaml

from .protocol import (
    default_suite_path,
    expand,
    load_suite,
    parse_shard,
    run_suite,
    write_report,
)
from .protocol.compat import format_matrix, run_compat
from .protocol.manifest import portable_id
from .protocol.runner import read_record, record_path
from .registry import CACHE_ENV, ROOTS_FILE_ENV, check_roots, list_datasets, load_specs
from .registry.datasets import ROOT_ENV_PREFIX


def _load(name_or_path: str):
    path = Path(name_or_path)
    if not path.is_file():
        path = default_suite_path(name_or_path)
    if not path.is_file():
        raise SystemExit(f"error: no suite {name_or_path!r} (not a file, not a packaged suite)")
    return load_suite(path)


def _environment(arguments) -> None:
    if getattr(arguments, "roots", None):
        os.environ[ROOTS_FILE_ENV] = str(Path(arguments.roots).resolve())
    if getattr(arguments, "cache", None):
        os.environ[CACHE_ENV] = str(Path(arguments.cache).resolve())


def _data_root(dataset: str, folder: str) -> None:
    os.environ[ROOT_ENV_PREFIX + dataset.upper()] = str(Path(folder).expanduser().resolve())


def _select(arguments):
    """The suite to run, with the data roots and cache the arguments give."""
    _environment(arguments)
    suite = _load(arguments.suite)
    if arguments.data:
        names = {entry.name for entry in suite.datasets}
        if len(names) != 1:
            raise ValueError("--data is one folder, but the suite has several datasets: use --roots")
        _data_root(names.pop(), arguments.data)
    return suite


def _command_list(arguments) -> int:
    specs = load_specs()
    for name in list_datasets(specs):
        spec = specs[name]
        axes = ",".join(spec.shift_axes) or "-"
        print(f"{name:<12} {spec.modality:<8} {spec.dataset_class:<22} shift axes: {axes}")
    return 0


def _command_check(arguments) -> int:
    suite = _select(arguments)
    names = sorted({entry.name for entry in suite.datasets})
    problems = 0
    for name, (ok, detail) in check_roots(tuple(names)).items():
        print(f"{'ok     ' if ok else 'MISSING'} {name:<12} {detail}")
        problems += not ok
    try:
        runs = expand(suite)
    except Exception as error:  # an unresolved root, an unimportable class, a bad parameter  # noqa: BLE001 - reported, not fatal
        print(f"error: the suite does not expand: {error}")
        return 1
    cells = {run.cell_key for run in runs}
    print(
        f"suite {suite.name!r}: {len(runs)} runs in {len(cells)} cells "
        f"({len(suite.seeds)} seeds, alphas {list(suite.alphas)})"
    )
    for entry in suite.datasets:
        task = entry.task.path.rsplit(".", 1)[-1]  # a dataset may be listed with several tasks
        wanted = (entry.name, entry.profile, task)
        count = sum(1 for run in runs if (run.cell["dataset"], run.cell["profile"], run.cell["task"]) == wanted)
        print(f"  {entry.name} [{entry.profile}] {task}: {count} runs")
    return 1 if problems else 0


def _require_cache(arguments) -> str | None:
    cache = arguments.cache or os.environ.get(CACHE_ENV)
    if not cache:
        print(
            f"error: no cache directory: pass --cache or set ${CACHE_ENV}. Without one every "
            "run would rebuild its dataset and model, which takes hours on large datasets.",
            file=sys.stderr,
        )
    return cache


def _command_compat(arguments) -> int:
    suite = _select(arguments)
    cache = _require_cache(arguments)
    if not cache:
        return 1
    rows, _ = run_compat(
        suite, arguments.out, cache_dir=cache, retry_failed=arguments.retry_failed
    )
    print(format_matrix(rows))
    tally = {status: sum(1 for r in rows if r["status"] == status) for status in ("success", "failed", "not run")}
    print(
        f"{len(rows)} combinations: {tally['success']} ok, {tally['failed']} failed, "
        f"{tally['not run']} not run"
    )
    return 1 if arguments.fail_on_error and tally["failed"] else 0


def _print_results(path: Path) -> None:
    """One line per cell of a summary: how many runs, and the mean of its scalar metrics."""
    for row in json.loads(path.read_text()):
        means = [
            f"{name}={value['mean']:.3f}"
            for name, value in row["metrics"].items()
            if isinstance(value.get("mean"), float)
        ]
        alpha = "" if row.get("alpha") is None else f" alpha={row['alpha']}"
        print(
            f"  {row['method']} / {row['model']}{alpha} "
            f"({row['n_success']}/{row['n_expected']} runs): {' '.join(means[:5]) or 'no results'}"
        )


def _print_errors(runs, out_dir, show: bool) -> None:
    """After failures: where the messages are, or with --show-errors what they say."""
    records = [(run, record_path(out_dir, portable_id(run.evaluation))) for run in runs]
    failed = []
    for run, path in records:
        record = read_record(path)
        if record is not None and record["status"] == "failed":
            failed.append((run, path, record))
    if not failed:
        return
    if not show:
        print(
            f"{len(failed)} runs failed; the message is under private.error in, for example, "
            f"{failed[0][1]} (or rerun with --show-errors --retry-failed)")
        return
    seen = set()
    for run, _, record in failed:
        message = (record["private"]["error"] or "no message").strip()
        key = (run.cell["method"], run.cell["model"], message)
        if key not in seen:
            seen.add(key)
            print(f"{run.cell['method']} / {run.cell['model']}: {message}")


def _command_run(arguments) -> int:
    suite = _select(arguments)
    shard = parse_shard(arguments.shard)
    cache = _require_cache(arguments)
    if not cache:
        return 1
    runs = expand(suite)
    counts = run_suite(
        runs,
        arguments.out,
        cache_dir=cache,
        shard=shard,
        retry_failed=arguments.retry_failed,
        limit=arguments.limit,
    )
    print(
        "shard {}/{}: {selected} selected, {skipped} already done, {ran} ran "
        "({succeeded} succeeded, {failed} failed)".format(*shard, **counts)
    )
    _print_errors(runs, arguments.out, arguments.show_errors)
    if shard[1] == 1:
        paths = write_report(suite, runs, arguments.out)
        _print_results(paths["csv"].with_suffix(".json"))
        print(f"summary: {paths['csv']}")
    return 1 if counts["failed"] else 0


def _command_report(arguments) -> int:
    suite = _select(arguments)
    runs = expand(suite)
    paths = write_report(suite, runs, arguments.out, *(arguments.also or ()))

    rows = json.loads(paths["json"].read_text())
    complete = sum(1 for row in rows if row["complete"])
    mixed = sum(1 for row in rows if row.get("mixed_hardware"))
    print(f"{len(rows)} cells, {complete} complete, {len(rows) - complete} incomplete, {mixed} on mixed hardware")
    versions = json.loads(paths["manifest"].read_text())["record_versions"]
    if len(versions) > 1:
        print(f"warning: the records come from {len(versions)} code or library versions:")
        for version in versions:
            print(f"  {version}")
    for kind, path in paths.items():
        print(f"  {kind}: {path}")
    incomplete = len(rows) - complete
    return 2 if arguments.strict and (incomplete or mixed or len(versions) > 1) else 0


def build_parser() -> argparse.ArgumentParser:
    """The command-line parser, one subcommand per command.

    Examples:
        >>> build_parser().prog is not None
        True
    """
    parser = argparse.ArgumentParser(prog="python -m pyhealth.benchmarks.cpbench", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("list-datasets", help="list the registered datasets").set_defaults(function=_command_list)
    def common(sub, out=False):
        sub.add_argument("--suite", required=True, help="suite YAML path or packaged suite name")
        sub.add_argument("--roots", help="YAML file mapping dataset names to data roots")
        sub.add_argument("--data", help="data root, for a suite with one dataset")
        sub.add_argument("--cache", help="persistent cache directory (or set CPBENCH_CACHE_DIR)")
        if out:
            sub.add_argument("--out", required=True, help="directory for run records and reports")

    check = commands.add_parser("check", help="check data roots and count the runs")
    common(check)
    check.set_defaults(function=_command_check)

    compat = commands.add_parser(
        "compat", help="run one canary per dataset, model and method and tabulate what works"
    )
    common(compat, out=True)
    compat.add_argument("--retry-failed", action="store_true", help="rerun combinations recorded as failed")
    compat.add_argument("--fail-on-error", action="store_true", help="exit 1 if any combination failed")
    compat.set_defaults(function=_command_compat)

    run = commands.add_parser("run", help="run or resume a suite")
    common(run, out=True)
    run.add_argument("--shard", default="0/1", help="run shard i of n, written i/n (default 0/1)")
    run.add_argument("--limit", type=int, help="run at most this many runs now")
    run.add_argument("--retry-failed", action="store_true", help="rerun runs recorded as failed")
    run.add_argument("--show-errors", action="store_true",
                     help="print the messages of failed runs (they may quote the data)")
    run.set_defaults(function=_command_run)

    report = commands.add_parser("report", help="aggregate records into summary and manifest")
    common(report, out=True)
    report.add_argument("--also", nargs="*", help="more record directories to pool (other machines); differing versions are warned about")
    report.add_argument("--strict", action="store_true", help="exit 2 if any cell is incomplete or on mixed hardware, or versions differ")
    report.set_defaults(function=_command_report)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; returns the process exit status.

    Examples:
        >>> main(["run", "--suite", "suite.yaml", "--out", "runs/demo"])  # doctest: +SKIP
    """
    arguments = build_parser().parse_args(argv)
    try:
        return arguments.function(arguments)
    except (ValueError, FileNotFoundError, KeyError, yaml.YAMLError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
