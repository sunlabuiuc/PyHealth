"""Which methods run on which dataset, task and model? Found by running, not declared.

PyHealth has no compatibility checks between datasets, tasks, models and CP methods,
and a hand-kept table would rot. The *canary suite* answers the question empirically:
the same suite with one seed, one alpha and every dataset on its small dev profile. Each
(dataset, task, model, method) combination runs once and is recorded as a success or a
failure with its error type. The matrix then separates what works from what does not.
Only the methods the suite lists are run.

A failure is a finding, not a verdict: it can mean an incompatible combination or a
bug. The error *type* is shown; the message may contain patient data and is not.
"""

from __future__ import annotations

import dataclasses
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .grid import Run, expand
from .manifest import portable_id
from .runner import load_records, run_suite
from .spec import SuiteSpec

CANARY_ALPHA = 0.1


def canary_suite(suite: SuiteSpec) -> SuiteSpec:
    """The suite reduced to one run per combination: first seed, one alpha, dev profile.

    Examples:
        >>> small = canary_suite(load_suite())  # doctest: +SKIP
    """
    alpha = CANARY_ALPHA if CANARY_ALPHA in suite.alphas else suite.alphas[0]
    # A setup listed twice (two profiles, or two method lists) becomes one entry per
    # model that runs the union of the methods, so no combination is dropped or repeated.
    setups: dict[str, tuple] = {}
    methods: dict[str, set] = {}
    for entry in suite.datasets:
        for model in entry.models:
            key = json.dumps(
                [entry.name, entry.task.path, dict(entry.task.params), dataclasses.asdict(model)],
                sort_keys=True,
                default=str,
            )
            setups.setdefault(key, (entry, model))
            methods.setdefault(key, set()).update(
                entry.methods if entry.methods is not None else (m.name for m in suite.methods)
            )
    datasets = [
        dataclasses.replace(
            entry,
            profile="smoke",
            models=(model,),
            methods=tuple(m.name for m in suite.methods if m.name in methods[key]),
        )
        for key, (entry, model) in setups.items()
    ]
    return dataclasses.replace(
        suite,
        name=f"{suite.name}-canary",
        seeds=(suite.seeds[0],),
        alphas=(alpha,),
        datasets=tuple(datasets),
    )


def matrix_rows(runs: Sequence[Run], records: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One row per run: the combination, its status and, for a failure, its error type.

    Examples:
        >>> matrix_rows([], {})
        []
    """
    rows = []
    for run in runs:
        record = records.get(portable_id(run.evaluation))
        status = "not run" if record is None else record["status"]
        rows.append(
            {
                "dataset": run.cell["dataset"],
                "task": run.cell["task"],
                "model": run.cell["model"],
                "method": run.cell["method"],
                "status": status,
                "error_type": None
                if record is None or status == "success"
                else (record.get("metadata") or {}).get("error_type", "unknown"),
            }
        )
    return rows


def format_matrix(rows: Sequence[Mapping[str, Any]]) -> str:
    """A text table: one line per dataset/task/model, one column per method.

    Examples:
        >>> print(format_matrix(rows))  # doctest: +SKIP
    """
    methods: list[str] = []
    setups: list[tuple[str, str, str]] = []
    for row in rows:
        if row["method"] not in methods:
            methods.append(row["method"])
        setup = (row["dataset"], row["task"], row["model"])
        if setup not in setups:
            setups.append(setup)
    lookup = {(r["dataset"], r["task"], r["model"], r["method"]): r for r in rows}

    def symbol(setup, method) -> str:
        row = lookup.get((*setup, method))
        if row is None:
            return "-"
        if row["status"] == "success":
            return "ok"
        if row["status"] == "not run":
            return "not run"
        return f"FAIL {row['error_type']}"

    labels = ["/".join(setup) for setup in setups]
    cells = [[symbol(setup, method) for method in methods] for setup in setups]
    widths = [max(len(m), *(len(line[i]) for line in cells)) for i, m in enumerate(methods)]
    first = max(len("dataset/task/model"), *(len(label) for label in labels))
    lines = [
        "dataset/task/model".ljust(first) + "  " + "  ".join(m.ljust(w) for m, w in zip(methods, widths))
    ]
    for label, line in zip(labels, cells):
        lines.append(label.ljust(first) + "  " + "  ".join(c.ljust(w) for c, w in zip(line, widths)))
    return "\n".join(lines)


def run_compat(
    suite: SuiteSpec,
    out_dir: os.PathLike,
    *,
    cache_dir: os.PathLike | None = None,
    roots=None,
    retry_failed: bool = False,
    evaluate=None,
    log=print,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Run the canary suite (resumable) and return its matrix rows and run counts.

    Examples:
        >>> rows, counts = run_compat(load_suite(), "runs/compat")  # doctest: +SKIP
    """
    runs = expand(canary_suite(suite), roots=roots, cache_root=cache_dir)
    counts = run_suite(
        runs, out_dir, cache_dir=cache_dir, retry_failed=retry_failed, evaluate=evaluate, log=log
    )
    rows = matrix_rows(runs, load_records(out_dir))
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    temporary = Path(out_dir) / "compat.json.tmp"
    temporary.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, Path(out_dir) / "compat.json")
    return rows, counts
