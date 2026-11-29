"""Feature-set and missing-modality ablations of ApneaTransformer.

Contributors:
    Kyle Tanis (kjtanis2@illinois.edu)
    Emma Kong (ekong5@illinois.edu)
    Irfan Hussain (irfanh2@illinois.edu)

Paper:
    Fayyaz, H., Strang, A. and Beheshti, R. "Bringing At-home Pediatric Sleep
    Apnea Testing Closer to Reality: A Multi-modal Transformer Approach."
    Proceedings of the Machine Learning for Healthcare Conference, PMLR
    219:167-185, 2023. https://proceedings.mlr.press/v219/fayyaz23a.html

The runner behind ``nsrr_nch_sleep_apnea_detection_apnea_transformer.py``
and ``nsrr_chat_sleep_apnea_detection_apnea_transformer.py``, which each
call :func:`main` for their dataset; see their docstrings for the setup,
the results on the synthetic data and the findings. It builds on the
helpers of ``apnea_common.py`` (task settings, patient split, model,
evaluation and ablation specs), which ``train_eval.py`` and
``run_ablations.py`` use too.

Two ablations, each trained and tested with several seeds:

1. Feature sets: the task is built with each modality set of
   :data:`FEATURE_SETS`, and a model is trained and tested on each.
2. Missing modality at test time: the model trained on all modalities is
   tested with one modality dropped (``drop:<modality>``, filled with the
   training mean of each channel).

For a seed, every setting splits the same patients 60/20/20 into train,
validation and test, and keeps the weights of the epoch with the best
validation ROC AUC. Every setting requires all modalities
(``require_modalities``), so a study that lacks one is left out of every
setting rather than filled with zeros; the script prints how many patients
remain. Without ``--root``, the synthetic studies of
``make_mock_apnea_data.py`` (20 patients per dataset, 10 minute studies) are
written to ``out_ablation/`` first if they are missing.
"""

import argparse
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from apnea_common import (
    DATASETS,
    AblatedLoader,
    RunConfig,
    ablation_fill,
    build_model,
    evaluate,
    format_table,
    load_splits,
    make_loader,
    parse_ablation,
)

from pyhealth.trainer import Trainer

EXAMPLE_DIR = Path(__file__).parent
MOCK_DIR = EXAMPLE_DIR / "out_ablation"
MOCK_PATIENTS = 20
MOCK_MINUTES = 10
MOCK_FOLDERS = {"nch": "nchsdb", "chat": "chat"}
METRICS = ("roc_auc", "pr_auc", "f1")
SPLIT = [0.6, 0.2, 0.2]

# Ablation 1: modality sets the task is built with.
FEATURE_SETS = {
    "all": ["eog", "eeg", "resp", "spo2", "co2", "ecg"],
    "cardiorespiratory": ["resp", "spo2", "co2", "ecg"],
    "wearable": ["spo2", "ecg"],
    "spo2": ["spo2"],
    "ecg": ["ecg"],
    "resp": ["resp"],
}


def parse_args(description: str) -> argparse.Namespace:
    """Read the command-line options.

    Args:
        description: Help text of the calling script.

    Returns:
        The parsed options.
    """
    p = argparse.ArgumentParser(description=description)
    p.add_argument(
        "--root", default=None, help="Dataset root; default: the synthetic studies."
    )
    p.add_argument("--cache-dir", default=None, help="PyHealth cache folder.")
    p.add_argument("--min-ahi", type=float, default=None)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default=None)
    return p.parse_args()


def ensure_mock_data() -> None:
    """Write the synthetic studies to :data:`MOCK_DIR` if they are missing."""
    if (MOCK_DIR / "raw").is_dir():
        return
    print(f"Writing synthetic studies to {MOCK_DIR} ...")
    subprocess.run(
        [
            sys.executable,
            str(EXAMPLE_DIR / "make_mock_apnea_data.py"),
            "--patients",
            str(MOCK_PATIENTS),
            "--minutes",
            str(MOCK_MINUTES),
            "--out",
            str(MOCK_DIR),
        ],
        check=True,
    )


def train(config: RunConfig, args: argparse.Namespace) -> tuple:
    """Split by patient and train a model, keeping its best validation epoch.

    Args:
        config: Task, split and model settings of the run.
        args: Command-line options (epochs, learning rate, device).

    Returns:
        ``(task, train_set, trainer, test_loader)``.
    """
    task, train_set, val_set, test_set = load_splits(config)
    torch.manual_seed(config.seed)
    model = build_model(config, train_set)  # channels and statistics from train
    trainer = Trainer(
        model=model,
        metrics=list(METRICS),
        device=args.device,
        enable_logging=False,
    )
    trainer.train(
        train_dataloader=make_loader(train_set, config, shuffle=True),
        val_dataloader=make_loader(val_set, config),
        epochs=args.epochs,
        optimizer_params={"lr": args.lr},
        monitor="roc_auc",
    )
    return task, train_set, trainer, make_loader(test_set, config)


def report_kept_patients(dataset: str, root: str, args: argparse.Namespace) -> None:
    """Print how many patients keep a study with every modality.

    The task logs a warning for each study it leaves out. Building the
    all-modality windows here also fills the cache the first setting reads.

    Args:
        dataset: ``"nch"`` or ``"chat"``.
        root: Dataset root.
        args: Command-line options (cache folder, minimum AHI).
    """
    config = RunConfig(
        dataset=dataset,
        root=root,
        cache_dir=args.cache_dir,
        modalities=FEATURE_SETS["all"],
        min_ahi=args.min_ahi,
        require_modalities=FEATURE_SETS["all"],
    )
    base = DATASETS[dataset](root=root, cache_dir=args.cache_dir)
    samples = base.set_task(config.task())
    kept, total = len(samples.patient_to_index), len(base.unique_patient_ids)
    print(
        f"{kept} of {total} patients have a study with every modality"
        + (" and a high enough AHI" if args.min_ahi is not None else "")
        + "; every setting uses only those studies."
    )


def run_ablations(dataset: str, args: argparse.Namespace) -> list[dict]:
    """Run both ablations on one dataset.

    Args:
        dataset: ``"nch"`` or ``"chat"``.
        args: Command-line options.

    Returns:
        One row per setting and seed, with the test scores.
    """
    root = args.root or str(MOCK_DIR / "raw" / MOCK_FOLDERS[dataset])
    report_kept_patients(dataset, root, args)
    rows = []
    for setting, modalities in FEATURE_SETS.items():
        for seed in args.seeds:
            # Every setting requires all modalities, so a study that lacks
            # one (one mock study has no CO2) is left out of every setting
            # and all settings split the same patients, with no channel
            # filled with zeros.
            config = RunConfig(
                dataset=dataset,
                root=root,
                cache_dir=args.cache_dir,
                modalities=modalities,
                min_ahi=args.min_ahi,
                require_modalities=FEATURE_SETS["all"],
                split=SPLIT,
                seed=seed,
                batch_size=args.batch_size,
            )
            task, train_set, trainer, test_loader = train(config, args)
            rows.append(
                {
                    "ablation": "feature set",
                    "setting": setting,
                    "seed": seed,
                    **evaluate(trainer, test_loader),
                }
            )
            if setting != "all":
                continue
            # Ablation 2: the all-modality model with one modality missing.
            fill = ablation_fill("mean", trainer.model, train_set, config)
            for missing in modalities:
                drop = parse_ablation(f"drop:{missing}", task, fill)
                rows.append(
                    {
                        "ablation": "missing at test",
                        "setting": f"all without {missing}",
                        "seed": seed,
                        **evaluate(trainer, AblatedLoader(test_loader, drop)),
                    }
                )
    return rows


def summarize(rows: list[dict]) -> str:
    """Format the mean and standard deviation over seeds as a table.

    Args:
        rows: Rows returned by :func:`run_ablations`.

    Returns:
        The table as text, feature sets first.
    """
    keys = list(dict.fromkeys((r["ablation"], r["setting"]) for r in rows))
    keys.sort(key=lambda key: key[0] != "feature set")
    table = []
    for ablation, setting in keys:
        group = [
            r for r in rows if (r["ablation"], r["setting"]) == (ablation, setting)
        ]
        line = {"ablation": ablation, "setting": setting}
        for metric in METRICS:
            values = np.array([r[metric] for r in group], dtype=float)
            values = values[~np.isnan(values)]
            line[metric] = (
                f"{values.mean():.3f} +/- {values.std():.3f}" if len(values) else "n/a"
            )
        table.append(line)
    return format_table(table, ["ablation", "setting", *METRICS])


def main(dataset: str, description: str) -> None:
    """Run both ablations on one dataset and print the results table.

    Args:
        dataset: ``"nch"`` or ``"chat"``.
        description: Help text of the calling script.
    """
    args = parse_args(description)
    if args.root is None:
        ensure_mock_data()
    rows = run_ablations(dataset, args)
    n_nan = sum(math.isnan(r["roc_auc"]) for r in rows)
    print()
    print(summarize(rows))
    if n_nan:
        print(f"\n{n_nan} runs had one class in the test part (left out).")
