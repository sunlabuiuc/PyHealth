"""Run the leakage checks on every MIMIC-IV leaderboard task.

Contributor: Paul Greenwood (https://github.com/poglesbyg)

Reads the task files in ``leaderboard/model`` and checks each task on the same
dataset and the same splits as the leaderboard. Writes one ``leakage.json`` per
task. The reports hold field names and counts only, no patient data.

The splits are always ``PatientSplit``, which every MIMIC-IV YAIB task file
uses. Only ``ratios`` and ``seeds`` are read from a file's ``split`` section;
its ``target`` and any other setting are ignored.

Usage:
    python examples/leakage_checks_leaderboard.py --input-dir /path/to/data
    python examples/leakage_checks_leaderboard.py --input-dir /path/to/data --dev

``--input-dir`` is the folder that holds ``physionet.org/files/mimiciv/3.1``,
as ``paths.input_dir`` in ``leaderboard/model/env.yaml``. Use ``--root`` to
give the MIMIC-IV folder itself instead, e.g. of the open MIMIC-IV demo.
"""

import argparse
import json
from pathlib import Path

import yaml

import pyhealth.tasks
from pyhealth.benchmarks import YAIB_VALUE_COLUMNS, check_task, yaib_mimic4_predictions
from pyhealth.datasets import MIMIC4EHRDataset, PatientSplit

TASK_DIR = Path(__file__).resolve().parents[1] / "leaderboard" / "model"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--input-dir", type=Path)
    where.add_argument("--root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("output/leakage"))
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument(
        "--patients", type=int, default=200, help="Patients for the future check."
    )
    parser.add_argument(
        "--dev", action="store_true", help="Load only the first 1000 patients."
    )
    args = parser.parse_args()

    for path in sorted(TASK_DIR.glob("yaib_mimic4_*.yaml")):
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        task_config, split_config = config["task"], config["split"]["params"]
        data = task_config["dataset"]
        dataset = MIMIC4EHRDataset(
            root=str(args.root or args.input_dir / data["root"]),
            tables=data["tables"],
            num_workers=data.get("num_workers", 1),
            cache_dir=str(args.cache_dir) if args.cache_dir else None,
            dev=args.dev,
        )
        task = getattr(pyhealth.tasks, task_config["target"].rsplit(".", 1)[1])(
            **task_config.get("params", {})
        )
        seeds = {}
        for seed in split_config["seeds"]:
            report = check_task(
                dataset,
                task,
                PatientSplit(split_config["ratios"], seed=seed),
                yaib_mimic4_predictions(),
                YAIB_VALUE_COLUMNS,
                n_patients=args.patients,
                seed=seed,
            )
            seeds[str(seed)] = report.to_dict()
            found = ", ".join(
                f"{f.check}: {f.field} ({f.n_leaking}/{f.n_checked})"
                for f in report.leaks
            )
            print(f"{task_config['id']} seed {seed}: {found or 'no leak found'}")
            for note in report.notes:
                print(f"  note: {note}")
        out = args.output_dir / task_config["id"] / "leakage.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"seeds": seeds}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
