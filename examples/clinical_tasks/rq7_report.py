"""Builds the RQ7 main table and figure from saved ``result.json`` files.

    python examples/clinical_tasks/rq7_report.py \
        --results leaderboard/research/rq7 --output rq7_report

writes ``rq7_table.md``, ``rq7_table.csv``, ``rq7_tau.csv`` and
``rq7_ranks.png``. Which tasks are existing or new, and which models form a
family, is in ``rq7_report.yaml``. To save the details behind the confidence
intervals, run the models with ``pyhealth.benchmarks.TranslationBenchmark``.

There are no RQ7 results yet. To see the report without any,

    python examples/clinical_tasks/rq7_report.py --synthetic --output rq7_demo

first simulates predictions (in about a minute) in which the families rank the
same on the existing tasks and on the first new task, and in the opposite
order on the second. Its output is marked as synthetic and says nothing about
the models.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from pyhealth.benchmarks import (
    build_translation_report,
    load_report_config,
    load_results,
    translation_details,
)
from pyhealth.metrics import binary_metrics_fn

SEEDS = (42, 1337, 2024)


def simulate_results(config: dict, root: Path, n_boot: int = 50) -> None:
    """Writes results of simulated models with a known ranking.

    Args:
        config: The report config; its first two existing and new tasks and
            all families are simulated.
        root: Folder for the ``result.json`` files.
        n_boot: Bootstrap draws per result, few to keep this quick.
    """
    existing = [*config["tasks"]["existing"]][:2]
    new = [*config["tasks"]["new"]][:2]
    skills = np.linspace(0.3, 1.8, len(config["families"]))
    for number, task in enumerate([*existing, *new]):
        order = skills[::-1] if task == new[-1] else skills
        for models, skill in zip(config["families"].values(), order):
            seeds = {}
            for seed in SEEDS:
                rng = np.random.default_rng([number, seed])  # the same patients
                y_true = (rng.random(800) < 0.2).astype(int)
                noise = np.random.default_rng([number, seed, int(skill * 100)])
                logit = -1.4 + skill * (y_true - 0.2) * 1.2 + noise.normal(size=800)
                risk = 1 / (1 + np.exp(-logit))
                seeds[str(seed)] = {
                    "metrics": {
                        name: float(value)
                        for name, value in binary_metrics_fn(
                            y_true, risk, metrics=["roc_auc", "pr_auc"]
                        ).items()
                    },
                    "translation": translation_details(
                        y_true, risk, range(800), seed=seed, n_boot=n_boot
                    ),
                }
            folder = root / task / models[0]
            folder.mkdir(parents=True, exist_ok=True)
            result = {
                "version": "synthetic",
                "metrics": {},
                "metadata": {"seeds": seeds},
            }
            (folder / "result.json").write_text(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, help="folder of the saved results")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("rq7_report.yaml")
    )
    parser.add_argument(
        "--synthetic", action="store_true", help="report on simulated results"
    )
    args = parser.parse_args()
    if args.synthetic == (args.results is not None):
        parser.error("give either --results or --synthetic")

    config = load_report_config(args.config)
    results = args.results
    if args.synthetic:
        results = args.output / "synthetic_results"
        simulate_results(config, results)
    report = build_translation_report(load_results(results), config)
    for path in report.write(args.output):
        print(f"wrote {path}")
    if not report.rows:
        print(f"No results in {results} match {args.config}.")


if __name__ == "__main__":
    main()
