"""SHy on MIMIC-III next-visit diagnosis prediction: pipeline and ablations.

Contributor: Alon Levy (NetID: alonl2, alonl2@illinois.edu)
Paper: Leisheng Yu, Yanxiao Cai, Minxing Zhang, Xia Hu. "Self-Explaining
    Hypergraph Neural Networks for Diagnosis Prediction." CHIL 2025 (PMLR 287).
Paper link: https://arxiv.org/abs/2502.10689

Full pipeline: MIMIC3Dataset -> NextVisitDiagnosisPredictionMIMIC3 -> patient
split 80/10/10 -> SHy (or RETAIN) -> Trainer, selecting the checkpoint on the
validation split by Recall@20 -> test Recall@10/20 and nDCG@10/20.

Experimental setup
------------------
* Data: by default PyHealth's public synthetic MIMIC-III (no credentials;
  downloaded on first use), so the script runs anywhere. Pass ``--root`` with
  a MIMIC-III v1.4 folder for the real experiments, and ``--dev`` to use only
  the first 1000 patients.
* Task: one sample per patient with at least two admissions; input = all
  admissions but the last, label = ICD-9 codes of the last admission.
* Split: by patient, 80/10/10 (the ratio the paper states), seed
  ``--seed``; code and label vocabularies cover all patients, as in the
  paper. Unlike the authors' released code, which has no validation set,
  checkpoints are chosen on validation, never on test.
* Training: Adam, lr 1e-4, batch 128, up to ``--epochs`` (default 300; the
  authors allow 450) with early stopping after ``--patience`` epochs (default
  25) without a validation Recall@20 improvement. With 50 epochs both RETAIN
  and SHy are still improving, so shorter budgets understate both.
* Metrics: Recall@k and nDCG@k (k = 10, 20), as in the paper.

Ablations, reproduction checks and extensions
-------------------------------------------------------
``--experiments`` selects any of:

* ``baseline``  RETAIN (already in PyHealth) vs SHy with the paper's settings.
* ``recovery``  false-negative recovery: ``add_ratio`` in {0, 0.1, 0.2, 0.4},
  plus a control that adds the same number of *random* links at 0.2.
* ``robustness`` incomplete-EHR evaluation: independently hides 25% or 75%
  of historical diagnoses at test time and compares Recall@10/20 and
  nDCG@10/20. It evaluates SHy across ``add_ratio`` in {0, 0.1, 0.2, 0.4}
  and RobustSHy with 25% training-time history dropout. Complexity and
  Distinctness are reported for both SHy variants.
* ``hierarchy`` hierarchical ICD-9 embeddings vs a flat embedding table.
* ``phenotypes`` number of phenotypes K in {3, 5, 8} (the paper only
  compares K = 1 and 5). Not run on MIMIC-III.
* ``omega``     alpha-loss weight 0.04 (the authors' README table) vs the
  ``baseline`` run's 0 (their released training command).
* ``hparams``   learning rate, hidden size and dropout grid for SHy. Not
  run on MIMIC-III.
* ``time_gaps`` extension: log(1 + days since previous visit) fed to the
  phenotype GRU.
* ``task``      task configuration with RETAIN: history length
  ``max_visits`` in {all, 3, 1} and 3-digit vs full codes.
* ``protocol``  reproduction check: RETAIN and SHy under the authors'
  protocol (90/10 patient split, no validation set, checkpoint chosen on
  the test split; their ``training.py`` monitors the test prediction loss,
  this script the test Recall@20). Only for comparison with the
  ``baseline`` rows; the test score is optimistic by construction.

* ``retain_tuned`` RETAIN with tuned settings instead of PyHealth's
  defaults. Each row uses its own learning rate and batch size, given
  here; ``--lr`` and ``--batch-size`` do not apply to it or to
  ``retain_hparams``. Two rows: the recommended setting (``RETAIN_TUNED``:
  embedding 128, dropout 0.6, learning rate 5e-4, batch 23) and the
  best-scoring one (learning rate 2e-4, batch 12), which scores slightly
  higher but takes more than twice as long. Both may train for up to
  ``RETAIN_TUNED_EPOCHS`` (500) epochs unless ``--epochs`` is given,
  because small batches at a low learning rate can still be improving at
  300.
* ``retain_hparams`` the grid those settings were chosen from: learning rate
  x batch size (5 x 7) at dropout 0.6, then the embedding size. Choose on
  the ``val_recall@20`` column of ``results.csv``, never on the test
  columns. Not part of ``all`` (37 runs, about 2 GPU days); ask for it by
  name. One call runs the grid for one ``--seed`` and rewrites
  ``results.csv``. The settings were chosen on the mean of seeds 0, 1 and
  2: run it once per seed, each with its own ``--output`` folder.
``omega``, ``protocol`` and ``retain_tuned`` compare against the ``baseline``
rows. Every other group retrains its control row (the ``baseline``
configuration) so it is self-contained; the repeated runs double as a
run-to-run noise estimate.

Results
-------
Each run prints a table and saves it to ``<output>/results.csv``. Its
``val_recall@20`` column is the validation score of the chosen checkpoint,
except in the ``protocol`` rows: they have no validation split, so there it
repeats the test Recall@20. The
MIMIC-III v1.4 results (reproduction and ablations) are in
``examples/mimic3_next_visit_diagnosis_prediction_shy.md``.

Usage:
    python examples/mimic3_next_visit_diagnosis_prediction_shy.py --quick
    python examples/mimic3_next_visit_diagnosis_prediction_shy.py \\
        --root /path/to/mimic-iii/1.4 --experiments baseline recovery
    python examples/mimic3_next_visit_diagnosis_prediction_shy.py \\
        --root /path/to/mimic-iii/1.4 --experiments baseline retain_tuned
    python examples/mimic3_next_visit_diagnosis_prediction_shy.py \\
        --root /path/to/mimic-iii/1.4 --experiments retain_hparams \\
        --seed 0 --output ./output/retain_grid_seed0

The last command runs the ``retain_hparams`` grid for one seed. Repeat it with
``--seed 1`` and ``--seed 2``, changing the output folder to match.
"""

import argparse
import csv
import os
import time
from typing import Any

import torch

from pyhealth.datasets import MIMIC3Dataset, get_dataloader, split_by_patient
from pyhealth.models import RETAIN, RobustSHy, SHy
from pyhealth.tasks import NextVisitDiagnosisPredictionMIMIC3
from pyhealth.trainer import Trainer
from pyhealth.benchmarks.robustness import masked_history_batches

SYNTHETIC_ROOT = "https://storage.googleapis.com/pyhealth/Synthetic_MIMIC-III"
METRICS = ["recall@10", "recall@20", "ndcg@10", "ndcg@20"]

def evaluate_masked_history(
    trainer: Trainer,
    test,
    batch_size: int,
    mask_rate: float,
    seed: int,
) -> dict[str, float]:
    """Evaluates a trained model after hiding historical diagnoses.

    Args:
        trainer: Trainer containing the trained model.
        test: Test split.
        batch_size: Evaluation batch size.
        mask_rate: Probability of hiding each historical diagnosis.
        seed: Random seed controlling the corruption.

    Returns:
        Evaluation metrics on the masked test histories.
    """
    loader = get_dataloader(
        test,
        batch_size=batch_size,
        shuffle=False,
    )
    masked_loader = masked_history_batches(
        loader,
        mask_rate=mask_rate,
        seed=seed,
    )
    return trainer.evaluate(masked_loader)

def evaluate_explanations(
    model: SHy,
    test,
    batch_size: int,
    seed: int,
) -> dict[str, float]:
    """Evaluates SHy explanation complexity and distinctness.

    Args:
        model: Trained SHy model
        test: Test split
        batch_size: Evaluation batch size
        seed: Random seed for reproducible phenotype sampling

    Returns:
        Mean explanation complexity and distinctness across patients
    """
    loader = get_dataloader(
        test,
        batch_size=batch_size,
        shuffle=False,
    )

    torch.manual_seed(seed)

    total_complexity = 0.0
    total_distinctness = 0.0
    total_patients = 0

    for batch in loader:
        metrics = model.explanation_metrics(**batch)
        batch_size_actual = batch["conditions"].shape[0]

        total_complexity += (
            metrics["complexity"] * batch_size_actual
        )
        total_distinctness += (
            metrics["distinctness"] * batch_size_actual
        )
        total_patients += batch_size_actual

    return {
        "complexity": total_complexity / total_patients,
        "distinctness": total_distinctness / total_patients,
    }

# Paper settings (README of the authors' code, MIMIC-III column), except that
# the alpha-loss weight follows their training command (0), see ``omega``.
SHY_PAPER = {
    "dim_per_level": 32,
    "num_levels": 4,
    "hgnn_dim": 256,
    "num_heads": 4,
    "num_layers": 2,
    "emb_dim": 128,
    "num_phenotypes": 5,
    "add_ratio": 0.2,
    "temperature": 1.0,
    "num_cos_heads": 10,
    "hidden_dim": 128,
    "key_dim": 256,
    "num_attention_heads": 8,
    "dropout": 0.001,
    "loss_weights": (0.003, 0.00025, 0.0),  # README table: 0.04; command: 0
}
# Small settings for --quick runs on CPU.
SHY_QUICK = dict(
    SHY_PAPER,
    dim_per_level=8,
    hgnn_dim=32,
    num_heads=2,
    emb_dim=32,
    hidden_dim=32,
    key_dim=32,
    num_attention_heads=4,
)

# RETAIN settings chosen on validation Recall@20 (mean of seeds 0, 1 and 2)
# in the ``retain_hparams`` grid. The embedding size is PyHealth's default;
# the gain comes from the learning rate, the small batch and the dropout.
RETAIN_TUNED = {"embedding_dim": 128, "dropout": 0.6}
# Recommended: the fastest setting within 0.003 validation Recall@20 of the
# best grid cell.
RETAIN_TUNED_LR = 5e-4
RETAIN_TUNED_BATCH = 23
# The best grid cell: slightly higher scores, more than twice the time.
RETAIN_BEST_LR = 2e-4
RETAIN_BEST_BATCH = 12
# Epoch cap for the tuned RETAIN runs. Only two grid runs reached it, both at
# learning rate 1e-4 (batch 23 and 32).
RETAIN_TUNED_EPOCHS = 500

# (name, model, model kwargs, task kwargs, learning rate). The task kwargs may
# carry three special keys that are not passed to the task: ``_protocol``
# ("validation", default, or "authors"), ``_batch_size`` (overrides
# ``--batch-size`` for this run) and ``_epochs`` (epoch cap for this run
# unless ``--epochs`` or ``--quick`` is given).
Config = tuple[str, str, dict[str, Any], dict[str, Any], float]


def experiment_configs(name: str, shy: dict[str, Any], lr: float) -> list[Config]:
    """Lists the runs of one experiment.

    Args:
        name: Experiment name (see the module docstring).
        shy: Base SHy keyword arguments.
        lr: Base learning rate.

    Returns:
        The runs as ``(label, model, model_kwargs, task_kwargs, lr)``.
    """

    def variant(**changes: Any) -> dict[str, Any]:
        return dict(shy, **changes)

    if name == "baseline":
        return [
            ("RETAIN", "RETAIN", {}, {}, lr),
            ("SHy (paper settings)", "SHy", shy, {}, lr),
        ]
    if name == "recovery":
        runs = [
            (f"SHy add_ratio={p}", "SHy", variant(add_ratio=p), {}, lr)
            for p in (0.0, 0.1, 0.2, 0.4)
        ]
        runs.append(
            (
                "SHy random links 0.2",
                "SHy",
                variant(add_ratio=0.2, random_links=True),
                {},
                lr,
            )
        )
        return runs
    if name == "robustness":
        runs = [
            (
                f"SHy robustness add_ratio={p}",
                "SHy",
                variant(add_ratio=p),
                {},
                lr,
            )
            for p in (0.0, 0.1, 0.2, 0.4)
        ]
        runs.append(
            (
                "RobustSHy history_dropout=0.25",
                "RobustSHy",
                variant(
                    add_ratio=0.2,
                    history_dropout=0.25,
                ),
                {},
                lr,
            )
        )
        return runs
    if name == "hierarchy":
        return [
            ("SHy hierarchical emb.", "SHy", shy, {}, lr),
            ("SHy flat emb.", "SHy", variant(use_hierarchy=False), {}, lr),
        ]
    if name == "phenotypes":
        return [
            (f"SHy K={k}", "SHy", variant(num_phenotypes=k), {}, lr) for k in (3, 5, 8)
        ]
    if name == "omega":
        # omega = 0 (the authors' released command) is the baseline run; the
        # README table's 0.04 is trained here for comparison.
        weights = shy["loss_weights"]
        return [
            (
                "SHy omega=0.04",
                "SHy",
                variant(loss_weights=weights[:2] + (0.04,)),
                {},
                lr,
            ),
        ]
    if name == "hparams":
        runs = [(f"SHy lr={x}", "SHy", shy, {}, x) for x in (1e-3, 1e-4)]
        runs += [
            (f"SHy hidden={h}", "SHy", variant(hidden_dim=h), {}, lr) for h in (64, 256)
        ]
        runs += [
            (f"SHy dropout={d}", "SHy", variant(dropout=d), {}, lr) for d in (0.0, 0.2)
        ]
        return runs
    if name == "time_gaps":
        gaps = {"include_visit_gaps": True}
        return [
            ("SHy no time gaps", "SHy", shy, gaps, lr),
            ("SHy + time gaps", "SHy", variant(use_time_gaps=True), gaps, lr),
        ]
    if name == "task":
        return [
            ("RETAIN all visits", "RETAIN", {}, {}, lr),
            ("RETAIN max_visits=3", "RETAIN", {}, {"max_visits": 3}, lr),
            ("RETAIN max_visits=1", "RETAIN", {}, {"max_visits": 1}, lr),
            ("RETAIN 3-digit codes", "RETAIN", {}, {"code_level": "3digit"}, lr),
        ]
    if name == "retain_tuned":
        return [
            (
                "RETAIN tuned",
                "RETAIN",
                RETAIN_TUNED,
                {"_batch_size": RETAIN_TUNED_BATCH, "_epochs": RETAIN_TUNED_EPOCHS},
                RETAIN_TUNED_LR,
            ),
            (
                "RETAIN tuned, best score",
                "RETAIN",
                RETAIN_TUNED,
                {"_batch_size": RETAIN_BEST_BATCH, "_epochs": RETAIN_TUNED_EPOCHS},
                RETAIN_BEST_LR,
            ),
        ]
    if name == "retain_hparams":
        runs = [
            (
                f"RETAIN lr={x} batch={b}",
                "RETAIN",
                RETAIN_TUNED,
                {"_batch_size": b, "_epochs": RETAIN_TUNED_EPOCHS},
                x,
            )
            for x in (1e-4, 2e-4, 3e-4, 5e-4, 1e-3)
            for b in (4, 6, 8, 12, 16, 23, 32)
        ]
        best = {"_batch_size": RETAIN_BEST_BATCH, "_epochs": RETAIN_TUNED_EPOCHS}
        runs += [
            (
                f"RETAIN best cell, embedding={e}",
                "RETAIN",
                dict(RETAIN_TUNED, embedding_dim=e),
                best,
                RETAIN_BEST_LR,
            )
            for e in (90, 180)
        ]
        return runs
    if name == "protocol":
        authors = {"_protocol": "authors"}
        return [
            ("RETAIN authors' protocol", "RETAIN", {}, authors, lr),
            ("SHy authors' protocol", "SHy", shy, authors, lr),
        ]
    raise ValueError(f"Unknown experiment {name!r}.")


def run_settings(
    task_kwargs: dict[str, Any], args: argparse.Namespace
) -> tuple[dict[str, Any], str, int, int]:
    """Separates a configuration's special keys from its task kwargs.

    Args:
        task_kwargs: Task kwargs of a ``Config``, which may carry
            ``_protocol``, ``_batch_size`` and ``_epochs``.
        args: Command-line arguments (``batch_size``, ``epochs`` and
            ``epochs_given``).

    Returns:
        The task kwargs without the special keys, the protocol, the batch
        size and the epoch cap. ``_batch_size`` overrides ``--batch-size``;
        ``_epochs`` applies unless ``--epochs`` or ``--quick`` was given.
    """
    task_kwargs = dict(task_kwargs)
    protocol = task_kwargs.pop("_protocol", "validation")
    batch_size = task_kwargs.pop("_batch_size", args.batch_size)
    epochs = task_kwargs.pop("_epochs", args.epochs)
    if args.epochs_given:
        epochs = args.epochs
    return task_kwargs, protocol, batch_size, epochs


def run(
    dataset: MIMIC3Dataset,
    config: Config,
    args: argparse.Namespace,
    cache: dict[str, Any],
    experiment: str,
) -> dict[str, Any]:
    """Trains one configuration and evaluates it on the test split.

    Args:
        dataset: The loaded MIMIC-III dataset.
        config: ``(label, model, model_kwargs, task_kwargs, lr)``.
        args: Command-line arguments.
        cache: Splits already built, keyed by task configuration.
        experiment: Selected experiment name; robustness enables masked history
        and explanation evaluation.

    Returns:
        A result row with the label, the test metrics and the run time.
    """
    label, model_name, model_kwargs, task_kwargs, lr = config
    task_kwargs, protocol, batch_size, epochs = run_settings(task_kwargs, args)
    key = repr((protocol, sorted(task_kwargs.items())))
    if key not in cache:
        # Processors (code and label vocabularies) are fit on all samples so
        # every test label has an output unit, as in the paper (which keeps
        # all codes in the label space); the patient split comes after.
        samples = dataset.set_task(NextVisitDiagnosisPredictionMIMIC3(**task_kwargs))
        ratios = (0.9, 0.0, 0.1) if protocol == "authors" else (0.8, 0.1, 0.1)
        cache[key] = split_by_patient(samples, ratios, seed=args.seed)
    train, val, test = cache[key]
    if protocol == "authors":
        # The authors' code has no validation set and selects on the test
        # split; reproduced here only as a labelled comparison row.
        val = test

    torch.manual_seed(args.seed)
    if model_name == "RETAIN":
        model = RETAIN(train, **model_kwargs)
    elif model_name == "RobustSHy":
        model = RobustSHy(train, **model_kwargs)
    else:
        model = SHy(train, **model_kwargs)

    trainer = Trainer(
        model=model,
        metrics=METRICS,
        device=args.device,
        output_path=args.output,
        exp_name=label.replace(" ", "_"),
    )
    start = time.time()
    trainer.train(
        train_dataloader=get_dataloader(train, batch_size, shuffle=True),
        val_dataloader=get_dataloader(val, batch_size, shuffle=False),
        epochs=epochs,
        optimizer_params={"lr": lr},
        monitor="recall@20",
        monitor_criterion="max",
        patience=args.patience,
    )
    # Validation score of the chosen checkpoint, for choosing between runs
    # (``retain_hparams``, ``hparams``) without looking at the test split.
    torch.manual_seed(args.seed)
    val_scores = trainer.evaluate(get_dataloader(val, batch_size, shuffle=False))
    torch.manual_seed(args.seed)
    scores = trainer.evaluate(get_dataloader(test, batch_size, shuffle=False))
    masked_25 = None
    masked_75 = None
    explanation_scores = {
        "complexity": None,
        "distinctness": None,
    }
    if experiment == "robustness":
        torch.manual_seed(args.seed)
        masked_25 = evaluate_masked_history(
            trainer,
            test,
            batch_size=args.batch_size,
            mask_rate=0.25,
            seed=args.seed,
        )
        torch.manual_seed(args.seed)
        masked_75 = evaluate_masked_history(
            trainer,
            test,
            batch_size=args.batch_size,
            mask_rate=0.75,
            seed=args.seed,
        )
        if isinstance(model, SHy):
            explanation_scores = evaluate_explanations(
                model,
                test,
                batch_size=args.batch_size,
                seed=args.seed,
            )
    row = {"configuration": label, **{m: scores[m] for m in METRICS}}
    row["val_recall@20"] = val_scores["recall@20"]
    row["complexity"] = explanation_scores["complexity"]
    row["distinctness"] = explanation_scores["distinctness"]

    for metric in METRICS:
        row[f"masked25_{metric}"] = (
            masked_25[metric] if masked_25 is not None else None
        )
        row[f"masked75_{metric}"] = (
            masked_75[metric] if masked_75 is not None else None
        )
    row["minutes"] = (time.time() - start) / 60
    print(
        f"{label:<28}"
        + "".join(f"{row[m]:>11.4f}" for m in METRICS)
        + f"{row['minutes']:>9.1f}"
    )
    return row


def main() -> None:
    """Parses arguments, runs the selected experiments, saves the table."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", default=SYNTHETIC_ROOT, help="MIMIC-III folder")
    parser.add_argument("--dev", action="store_true", help="first 1000 patients")
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=["baseline"],
        choices=[
            "baseline",
            "recovery",
            "robustness",
            "hierarchy",
            "phenotypes",
            "omega",
            "hparams",
            "time_gaps",
            "task",
            "protocol",
            "retain_tuned",
            "retain_hparams",
            "all",
        ],
    )
    parser.add_argument("--quick", action="store_true", help="small model, 2 epochs")
    parser.add_argument("--epochs", type=int, default=None, help="default 300")
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", default="./output/shy_mimic3")
    parser.add_argument("--cache-dir", default=None)
    args = parser.parse_args()
    args.epochs_given = args.epochs is not None or args.quick
    if args.epochs is None:
        args.epochs = 300

    shy = SHY_PAPER
    if args.quick:
        shy, args.epochs, args.dev = SHY_QUICK, 2, True
    names = args.experiments
    if "all" in names:
        names = [
            "baseline",
            "recovery",
            "robustness",
            "hierarchy",
            "phenotypes",
            "omega",
            "hparams",
            "time_gaps",
            "task",
            "protocol",
            "retain_tuned",
        ]

    dataset = MIMIC3Dataset(
        root=args.root,
        tables=["diagnoses_icd"],
        dev=args.dev,
        cache_dir=args.cache_dir,
    )
    print(
        f"{'configuration':<28}"
        + "".join(f"{m:>11}" for m in METRICS)
        + f"{'minutes':>9}"
    )
    cache: dict[str, Any] = {}
    rows = []
    for name in names:
        for config in experiment_configs(name, shy, args.lr):
            rows.append(
                dict(
                    run(dataset, config, args, cache, experiment=name),
                    experiment=name,
                )
            )
    os.makedirs(args.output, exist_ok=True)
    path = os.path.join(args.output, "results.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "experiment",
                "configuration",
                "complexity",
                "distinctness",
                *METRICS,
                "val_recall@20",
                *[f"masked25_{m}" for m in METRICS],
                *[f"masked75_{m}" for m in METRICS],
                "minutes",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
