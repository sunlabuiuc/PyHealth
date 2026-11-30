r"""Evaluate a trained sleep apnea model on corrupted test windows.

Contributors:
    Kyle Tanis (kjtanis2@illinois.edu)
    Emma Kong (ekong5@illinois.edu)
    Irfan Hussain (irfanh2@illinois.edu)

Paper:
    Fayyaz, H., Strang, A. and Beheshti, R. "Bringing At-home Pediatric Sleep
    Apnea Testing Closer to Reality: A Multi-modal Transformer Approach."
    Proceedings of the Machine Learning for Healthcare Conference, PMLR
    219:167-185, 2023. https://proceedings.mlr.press/v219/fayyaz23a.html

Reads a run folder written by ``train_eval.py``, rebuilds the same test
patients and model, and scores the model once per ablation condition. The
default grid, for the run's modalities:

- clean: no corruption
- drop:M: each modality M replaced by the fill value
- wearable: everything except SpO2 and ECG dropped
- mask:spo2+ecg:R: R = 10, 25, 50% of 1 s segments of SpO2 and ECG replaced
  by the fill value, as when a wearable loses contact
- noise:M:S: Gaussian noise on M at S = 10, 0, -10 dB SNR
- permute:M: 1 s segments of M shuffled in time

The fill value is each channel's training mean (``--fill mean``, taken from
the model's stored normalization when it has one), so a removed channel looks
average to the model; ``--fill zero`` writes 0 in the channel's units instead.

Corruption is seeded by the condition and repeat, so reruns give the same
numbers and adding conditions does not change existing ones. Stochastic
conditions are repeated ``--repeats`` times.

Writes ``ablations_raw.csv`` (one row per condition and repeat) and
``ablations_summary.csv`` (mean over repeats, with the change from clean)
to the run folder, and prints the summary.

Examples, from the repo root, for a run in examples/sleep_apnea/runs/chat_all:

    python examples/sleep_apnea/run_ablations.py \
        --run examples/sleep_apnea/runs/chat_all
    python examples/sleep_apnea/run_ablations.py \
        --run examples/sleep_apnea/runs/chat_all --repeats 5
    python examples/sleep_apnea/run_ablations.py \
        --run examples/sleep_apnea/runs/chat_all \
        --condition drop:eeg+eog+co2 --condition "drop:eeg;noise:spo2:0"
"""

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import numpy as np
from apnea_common import (
    ABLATION_SPEC_HELP,
    FILL_HELP,
    FILL_MODES,
    METRICS,
    AblatedLoader,
    RunConfig,
    ablation_fill,
    build_model,
    evaluate,
    format_table,
    load_splits,
    make_loader,
    parse_ablations,
    stable_seed,
)

from pyhealth.tasks import SleepApneaDetection
from pyhealth.trainer import Trainer

WEARABLE = ("spo2", "ecg")
MASK_RATIOS = (0.1, 0.25, 0.5)
SNRS_DB = (10.0, 0.0, -10.0)
DETERMINISTIC_KINDS = ("drop",)


def default_conditions(task: SleepApneaDetection) -> list[tuple[str, list[str]]]:
    """The default grid as ``(name, specs)`` pairs for the task's modalities.

    Args:
        task: The run's task.

    Returns:
        Conditions in report order, starting with ``("clean", [])``.
    """
    modalities = task.modalities
    conditions: list[tuple[str, list[str]]] = [("clean", [])]
    conditions += [(f"drop:{m}", [f"drop:{m}"]) for m in modalities]
    others = [m for m in modalities if m not in WEARABLE]
    wearable = [m for m in WEARABLE if m in modalities]
    if wearable and others:
        conditions.append(("wearable", [f"drop:{'+'.join(others)}"]))
    if wearable:
        joined = "+".join(wearable)
        conditions += [
            (f"mask:{joined}:{r}", [f"mask:{joined}:{r}"]) for r in MASK_RATIOS
        ]
    conditions += [
        (f"noise:{m}:{s:g}", [f"noise:{m}:{s:g}"]) for m in modalities for s in SNRS_DB
    ]
    conditions += [(f"permute:{m}", [f"permute:{m}"]) for m in modalities]
    return conditions


def is_deterministic(specs: list[str]) -> bool:
    """Whether a condition gives the same windows on every repeat."""
    return all(s.split(":", 1)[0] in DETERMINISTIC_KINDS for s in specs)


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mean of each metric over repeats, with its change from clean.

    Args:
        rows: Raw rows, with ``condition``, ``repeat`` and the metrics.

    Returns:
        One row per condition, in first-seen order, with ``repeats``, the
        mean metrics, ``<metric>_sd`` across repeats for AUROC and F1, and
        ``delta_<metric>`` (condition minus clean) for every metric.
    """
    order = list(dict.fromkeys(r["condition"] for r in rows))
    clean: dict[str, float] = {}
    summary = []
    for name in order:
        group = [r for r in rows if r["condition"] == name]
        row: dict[str, Any] = {
            "condition": name,
            "repeats": len(group),
            "fill": group[0].get("fill", ""),
        }
        for metric in (*METRICS, "loss"):
            values = np.array([r[metric] for r in group], dtype=float)
            row[metric] = float(np.mean(values))
            if metric in ("roc_auc", "f1"):
                row[f"{metric}_sd"] = float(np.std(values)) if len(group) > 1 else 0.0
        if name == "clean":
            clean = {m: row[m] for m in (*METRICS, "loss")}
        for metric in (*METRICS, "loss"):
            row[f"delta_{metric}"] = row[metric] - clean.get(metric, math.nan)
        summary.append(row)
    return summary


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write rows with the union of their keys as columns."""
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    """Read the command-line options.

    Returns:
        The parsed options.
    """
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--run", type=Path, required=True, help="Run folder written by train_eval.py."
    )
    p.add_argument(
        "--condition",
        action="append",
        default=[],
        metavar="SPECS",
        help="Evaluate this condition instead of the default grid; "
        "repeatable. Join several specs with ';' to apply them "
        "together. " + ABLATION_SPEC_HELP.replace("%", "%%"),
    )
    p.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Repeats of each random condition (default 3).",
    )
    p.add_argument(
        "--part",
        choices=["test", "val"],
        default="test",
        help="Patients to evaluate on (default test).",
    )
    p.add_argument(
        "--fill",
        choices=FILL_MODES,
        default=None,
        help=FILL_HELP.replace("%", "%%") + " Default: the run's ablation_fill.",
    )
    p.add_argument(
        "--cache-dir",
        default=None,
        help="Folder for PyHealth's processed copies of the data. Default: "
        "the run's cache_dir from run.json.",
    )
    p.add_argument("--device", default=None)
    return p.parse_args()


def main() -> None:
    """Score the run's model on every condition and write the CSV files."""
    args = parse_args()
    if args.repeats < 1:
        raise SystemExit("--repeats must be at least 1.")
    config = RunConfig.load(args.run / "run.json")
    if args.cache_dir is not None:
        config.cache_dir = args.cache_dir
    task, train, val, test = load_splits(config)
    data = test if args.part == "test" else val

    if args.condition:
        conditions = [("clean", [])] + [
            (c, [s for s in c.split(";") if s]) for c in args.condition
        ]
    else:
        conditions = default_conditions(task)
    # Fail on a bad spec before spending time on evaluation.
    for _, specs in conditions:
        parse_ablations(specs, task)

    model = build_model(config, train)
    trainer = Trainer(
        model=model,
        checkpoint_path=str(args.run / "best.ckpt"),
        device=args.device,
        enable_logging=False,
    )
    fill_mode = args.fill or config.ablation_fill
    fill = ablation_fill(fill_mode, model, train, config)
    ablations = {name: parse_ablations(specs, task, fill) for name, specs in conditions}
    loader = make_loader(data, config)

    rows: list[dict[str, Any]] = []
    for name, specs in conditions:
        repeats = 1 if is_deterministic(specs) else args.repeats
        for repeat in range(repeats):
            print(f"[{name}] repeat {repeat + 1}/{repeats}")
            seed = stable_seed(name, repeat)
            scores = evaluate(trainer, AblatedLoader(loader, ablations[name], seed))
            rows.append(
                {
                    "condition": name,
                    "repeat": repeat,
                    "seed": seed,
                    "fill": fill_mode,
                    **scores,
                }
            )

    summary = summarize(rows)
    write_csv(args.run / "ablations_raw.csv", rows)
    write_csv(args.run / "ablations_summary.csv", summary)
    print()
    print(
        format_table(
            summary,
            [
                "condition",
                "repeats",
                "roc_auc",
                "delta_roc_auc",
                "f1",
                "delta_f1",
                "pr_auc",
                "balanced_accuracy",
            ],
        )
    )
    print(
        f"\n{args.part} windows: {rows[0]['n_windows']}, "
        f"positive rate {rows[0]['positive_rate']:.3f}; fill: {fill_mode}"
    )
    print(f"Saved {args.run / 'ablations_raw.csv'} and ablations_summary.csv")


if __name__ == "__main__":  # needed on Windows: PyHealth starts worker processes
    main()
