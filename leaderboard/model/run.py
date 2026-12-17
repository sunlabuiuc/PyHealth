"""Runs the PyHealth model benchmark on the task files in this directory.

Each (task, model) is trained and tested on every split seed, and skipped
while the version in its saved result.json matches the model's ``version``
(commit SHA) in the task file.

Afterwards, writes leaderboard.json next to leaderboard.yaml: one object per
leaderboard, filled from the saved results of every task file here (not only
the tasks just run). Skipped in dev mode, so dev results never reach it.

Usage:
    python leaderboard/model/run.py                        # every task here
    python leaderboard/model/run.py yaib_mimic4_mortality.yaml
    python leaderboard/model/run.py --dev                  # 1000 patients
"""

import argparse
import inspect
import json
import logging
import math
import os
import sys
from collections.abc import Mapping, Sequence
from numbers import Real
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
LEADERBOARD_YAML = HERE / "leaderboard.yaml"
LEADERBOARD_JSON = HERE / "leaderboard.json"


def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def check_leaderboards(leaderboards: list[dict], tasks: dict[str, dict]) -> None:
    """Fails before any training if a leaderboard names a task with no task file."""
    for board in leaderboards:
        for column in board["columns"]:
            if column["task"] not in tasks:
                raise SystemExit(
                    f"leaderboard.yaml: {board['id']!r} names task {column['task']!r}, "
                    f"which no task file in {HERE} defines"
                )


def _expand_metric_aliases(metrics: Sequence[str]) -> list[str]:
    expanded: list[str] = []
    for name in metrics:
        if name == "hits@n":
            expanded.extend(("HITS@1", "HITS@5", "HITS@10"))
        elif isinstance(name, str) and name.startswith("hits@"):
            cutoff = name.split("@", 1)[1]
            expanded.append(f"HITS@{int(cutoff)}" if cutoff.isdigit() else name)
        elif name == "mean_rank":
            expanded.extend(("mean_rank", "mean_reciprocal_rank"))
        else:
            expanded.append(str(name))
    return list(dict.fromkeys(expanded))


def _extract_public_metric(entry: Any) -> dict[str, float] | None:
    if not isinstance(entry, Mapping):
        return None
    mean, std = entry.get("mean"), entry.get("std")
    if (
        isinstance(mean, bool)
        or isinstance(std, bool)
        or not isinstance(mean, Real)
        or not isinstance(std, Real)
    ):
        return None
    mean_f, std_f = float(mean), float(std)
    if not (math.isfinite(mean_f) and math.isfinite(std_f)):
        return None
    return {"mean": mean_f, "std": std_f}


def _load_saved_result(benchmark: Any, ev: Any, output_dir: Path | None) -> Any:
    saved_fn = benchmark.saved
    try:
        params = inspect.signature(saved_fn).parameters
    except (TypeError, ValueError):
        params = {}
    if "match_config" in params:
        return saved_fn(ev, output_dir, match_config=True)
    return saved_fn(ev, output_dir)


def build_leaderboards(
    leaderboards: list[dict], tasks: dict[str, dict], benchmark: Any, output_dir: Path | None
) -> list[dict]:
    """One leaderboard object per entry of leaderboard.yaml.

    Each column carries its task's ``training.metrics`` (the second header
    row, expanding multi-key aliases or inferring from saved results when
    ``training.metrics`` is omitted/``None``); each model maps every column's
    task id to its saved result, or to None when it has no task file entry or
    no matching result of its current version and evaluation configuration.
    """
    evaluations = {(ev.params["task_id"], ev.params["model_id"]): ev for ev in benchmark.run_configs}
    built = []
    for board in leaderboards:
        columns, models = [], {}
        for column in board["columns"]:
            task_id = column["task"]
            task = tasks[task_id]
            saved_rows = []
            for model in task["models"]:
                ev = evaluations[(task_id, model["id"])]
                saved_rows.append((model, ev, _load_saved_result(benchmark, ev, output_dir)))

            raw_metrics = task.get("training", {}).get("metrics")
            if raw_metrics is not None:
                metrics = _expand_metric_aliases(raw_metrics)
            else:
                inferred: list[str] = []
                for _, _, result in saved_rows:
                    if result is None:
                        continue
                    for key in result.metrics:
                        if key != "loss" and key not in inferred:
                            inferred.append(key)
                metrics = inferred

            columns.append({"task": task_id, "label": column["label"], "metrics": metrics})
            for model, ev, result in saved_rows:
                entry = models.setdefault(model["id"], {"id": model["id"], "name": model["name"], "results": {}})
                entry["results"][task_id] = None if result is None else {
                    "version": ev.params["version"],
                    "metrics": {
                        name: _extract_public_metric(result.metrics.get(name))
                        for name in metrics
                    },
                }
        for entry in models.values():  # a model absent from a column's task file
            entry["results"] = {c["task"]: entry["results"].get(c["task"]) for c in columns}
        built.append(
            {
                "id": board["id"],
                "name": board["name"],
                "tags": list(board.get("tags", [])),
                "columns": columns,
                "models": list(models.values()),
            }
        )
    return built


def main() -> int:
    parser = argparse.ArgumentParser(description="PyHealth model benchmark")
    parser.add_argument("tasks", nargs="*", type=Path, help="Task YAML files (default: all here).")
    parser.add_argument("--env", type=Path, default=HERE / "env.yaml")
    parser.add_argument("--dev", action="store_true", help="Override env dev: true.")
    args = parser.parse_args()

    env = load_yaml(args.env)
    env["dev"] = env.get("dev", False) or args.dev
    # A task file is any YAML here with a top-level ``task`` (not env/leaderboard).
    here_tasks = [cfg for p in sorted(HERE.glob("*.yaml")) if "task" in (cfg := load_yaml(p) or {})]
    tasks = [load_yaml(p) for p in args.tasks] if args.tasks else here_tasks

    # Every task file here, so a partial run still writes complete leaderboards.
    all_tasks = {t["task"]["id"]: t for t in here_tasks}
    leaderboards = load_yaml(LEADERBOARD_YAML)["leaderboards"]
    check_leaderboards(leaderboards, all_tasks)

    # Before PyHealth: Polars and torch read their thread counts when imported.
    for name, value in (env.get("env") or {}).items():
        os.environ[name] = str(value)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    from pyhealth.benchmarks import ModelBenchmark

    results = ModelBenchmark(env, tasks).run()

    failed = 0
    for ev, result in results.items():
        name = f"{ev.params['task_id']} / {ev.params['model_id']}"
        if result.status == "failed":
            failed += 1
            print(f"{name}: FAILED ({result.metadata['error_type']})")
            continue
        metrics = ", ".join(
            f"{k} {v['mean']:.4f}±{v['std']:.4f}" for k, v in result.metrics.items() if k != "loss"
        )
        print(f"{name}: {metrics}")

    if env["dev"]:
        print(f"dev mode: {LEADERBOARD_JSON.name} not written")
    else:
        output_dir = env.get("paths", {}).get("output_dir")
        board_benchmark = ModelBenchmark(env, list(all_tasks.values()))  # only reads saved results
        built = build_leaderboards(leaderboards, all_tasks, board_benchmark, Path(output_dir) if output_dir else None)
        with open(LEADERBOARD_JSON, "w", encoding="utf-8") as f:
            json.dump(built, f, indent=2)
            f.write("\n")
        print(f"wrote {LEADERBOARD_JSON}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
