"""Ablation study for MixLSTM (relaxed parameter sharing) on MIMIC-IV.

Contributor: Tejna Dasari (tejnad2@illinois.edu)
Paper: Oh, J., Wang, J., Tang, S., Sjoding, M. W., & Wiens, J. (2019).
    Relaxed Parameter Sharing: Effectively Modeling Time-Varying
    Relationships in Clinical Time-Series. MLHC 2019, PMLR 106:27-52.
    https://proceedings.mlr.press/v106/oh19a.html

What this script does
---------------------
The paper's claim is that an LSTM with one shared set of weights struggles
when the relationship between inputs and outcome changes over an ICU stay,
and that mixing ``K`` weight sets with learned, time-varying weights
(mixLSTM) recovers the lost performance. This script compares, under one
training recipe:

* ``rnn_lstm``       PyHealth's ``RNN(rnn_type="LSTM")``, full sharing.
* ``mix_free_K{k}``  mixLSTM with ``K`` weight sets (the paper), ``K`` in
                     ``--k-values`` (default 1 2 3 4; ``K=1`` is a plain LSTM).
* ``shift_hard_K2``  the paper's shiftLSTM-K baseline (one-hot blocks).
* ``mix_input_K2``   extension: mixing weights from the input and hidden state.
* ``mix_pos_K2``     extension: mixing weights from a sinusoidal step encoding.
* ``mix_time_K2``    extension: mixing weights from the real elapsed time
                     (gap since the previous step and time since the start).
                     Only ``stagenet_mortality`` passes time stamps to the
                     model. ``ihm48``'s task emits them, but its ``timeseries``
                     processor keeps the values only, and the code-sequence
                     tasks have none; there ``mix_time`` runs on the step
                     index (unit gaps), i.e. a positional encoding, so those
                     rows are not time-aware results.
* ``mixgru_free_K2`` extension: the same relaxation on a GRU cell.

``K=2`` is the value the paper selected for in-hospital mortality; change it
with ``--ablation-k``. Every configuration is trained from the same patient
split for each seed; results are reported as mean +/- std over seeds.

Tasks (``--task``)
------------------
* ``ihm48``       ``InHospitalMortalityMIMIC4``: a 48-hour lab time series per
                  ICU admission, one step per hour. Closest to the paper.
* ``mortality``   ``MortalityPredictionMIMIC4``: diagnosis, procedure and drug
                  code sequences of the admission; one step per code.
* ``readmission`` ``ReadmissionPredictionMIMIC4`` (15-day window): same inputs.
* ``stagenet_mortality`` ``MortalityPredictionStageNetMIMIC4``: diagnosis and
                  procedure codes nested *by visit* across a patient's history
                  (``icd_codes``, time = hours since the previous admission)
                  plus lab vectors (``labs``, time = hours since the start of
                  the admission they belong to). ``mix_time`` is built with
                  ``time_kind={"icd_codes": "gap", "labs": "offset"}`` so each
                  feature's time stamps are read the way the task wrote them.
                  This is the irregular, visit-level regime.
* ``synthetic``   An in-memory time series with a planted temporal conditional
                  shift (the predictive feature switches at the midpoint). Runs
                  anywhere in under a minute; default when no ``--root`` is set.

Data
----
Download the open-access MIMIC-IV demo (100 patients, no credentialing)
from https://physionet.org/content/mimic-iv-demo/2.2/ and pass its folder as
``--root``. The folder must contain ``hosp/`` and ``icu/``. Real tests in
``tests/core/test_mixlstm.py`` use synthetic tensors only; this script is the
ablation / example usage.

Usage
-----
    # smoke test on synthetic data (no download)
    python examples/mimic4_mortality_mixlstm.py

    # main reproduction: 48-hour labs -> in-hospital mortality, 3 seeds
    python examples/mimic4_mortality_mixlstm.py --task ihm48 \\
        --root ~/physionet.org/files/mimic-iv-demo/2.2 --seeds 0 1 2

    # code-sequence ablation
    python examples/mimic4_mortality_mixlstm.py --task readmission --root ...

    # visit-level history with real inter-visit gaps (exercises mix_time)
    python examples/mimic4_mortality_mixlstm.py --task stagenet_mortality --root ...

Results
-------
Synthetic data (defaults: 600 patients, 24 steps, 3 seeds, 10 epochs,
hidden 32, CPU), as printed by ``python examples/mimic4_mortality_mixlstm.py
--seeds 0 1 2``. Test AUROC / AUPRC, mean +/- std over seeds:

    | config         | AUROC           | AUPRC           |
    | -------------- | --------------- | --------------- |
    | rnn_lstm       | 0.890 +/- 0.033 | 0.879 +/- 0.045 |
    | mix_free_K1    | 0.887 +/- 0.050 | 0.874 +/- 0.069 |
    | mix_free_K2    | 0.881 +/- 0.025 | 0.886 +/- 0.035 |
    | mix_free_K3    | 0.895 +/- 0.048 | 0.892 +/- 0.057 |
    | mix_free_K4    | 0.904 +/- 0.021 | 0.904 +/- 0.035 |
    | shift_hard_K2  | 0.872 +/- 0.042 | 0.863 +/- 0.045 |
    | mix_input_K2   | 0.878 +/- 0.044 | 0.873 +/- 0.057 |
    | mix_pos_K2     | 0.878 +/- 0.030 | 0.881 +/- 0.040 |
    | mixgru_free_K2 | 0.744 +/- 0.018 | 0.754 +/- 0.026 |

Reading: ``mix_free_K1`` matches ``rnn_lstm`` (sanity check: K=1 is an
LSTM). With 600 patients every LSTM variant learns the planted shift and the
differences are within seed variance; ``K=4`` is nominally best. The GRU
variant trails at this budget. The paper's effect is strongest with limited
data (its Fig. 4), so ``--synthetic-patients 150`` is a harder setting.

MIMIC-IV demo (v2.2, 100 patients, open access), 3 seeds, 10 epochs, hidden
32, CPU, as written by ``--output``. ``ihm48`` and ``stagenet_mortality``
were rerun after the padding-mask and ``time_kind`` fixes: both have
variable-length numeric inputs, so every MixLSTM row moved, while
``rnn_lstm`` reproduced its earlier numbers exactly. ``readmission`` and
``mortality`` take code sequences, which the fixes do not touch; the
``readmission`` run predates the ``mix_time`` configuration, so it is absent
from that table:

    ihm48 (48-hour labs -> in-hospital mortality):

    | config         | AUROC           | AUPRC           |
    | -------------- | --------------- | --------------- |
    | rnn_lstm       | 0.326 +/- 0.072 | 0.070 +/- 0.027 |
    | mix_free_K1    | 0.400 +/- 0.098 | 0.099 +/- 0.051 |
    | mix_free_K2    | 0.450 +/- 0.109 | 0.117 +/- 0.082 |
    | mix_free_K3    | 0.478 +/- 0.273 | 0.158 +/- 0.164 |
    | mix_free_K4    | 0.588 +/- 0.230 | 0.231 +/- 0.200 |
    | shift_hard_K2  | 0.513 +/- 0.237 | 0.107 +/- 0.060 |
    | mix_input_K2   | 0.548 +/- 0.120 | 0.133 +/- 0.089 |
    | mix_pos_K2     | 0.491 +/- 0.161 | 0.138 +/- 0.111 |
    | mix_time_K2    | 0.598 +/- 0.174 | 0.146 +/- 0.078 |
    | mixgru_free_K2 | 0.335 +/- 0.274 | 0.123 +/- 0.122 |

    (``mix_time_K2`` runs on the step index here: the ``timeseries``
    processor drops the lab time stamps. Means below 0.5 are seed noise from
    test splits with two or three deaths; see "Reading" below.)

    readmission (code sequences, 15-day window):

    | config         | AUROC           | AUPRC           |
    | -------------- | --------------- | --------------- |
    | rnn_lstm       | 0.646 +/- 0.131 | 0.480 +/- 0.083 |
    | mix_free_K1    | 0.497 +/- 0.223 | 0.375 +/- 0.169 |
    | mix_free_K2    | 0.403 +/- 0.071 | 0.258 +/- 0.131 |
    | mix_free_K3    | 0.562 +/- 0.060 | 0.343 +/- 0.180 |
    | mix_free_K4    | 0.628 +/- 0.170 | 0.407 +/- 0.153 |
    | shift_hard_K2  | 0.613 +/- 0.044 | 0.381 +/- 0.222 |
    | mix_input_K2   | 0.434 +/- 0.128 | 0.299 +/- 0.161 |
    | mix_pos_K2     | 0.601 +/- 0.085 | 0.419 +/- 0.158 |
    | mixgru_free_K2 | 0.455 +/- 0.119 | 0.276 +/- 0.093 |

    mortality (code sequences of the admission):

    | config         | AUROC           | AUPRC           |
    | -------------- | --------------- | --------------- |
    | rnn_lstm       | 0.392 +/- 0.159 | 0.166 +/- 0.056 |
    | mix_free_K1    | 0.445 +/- 0.127 | 0.186 +/- 0.064 |
    | mix_free_K2    | 0.456 +/- 0.064 | 0.173 +/- 0.042 |
    | mix_free_K3    | 0.534 +/- 0.138 | 0.264 +/- 0.150 |
    | mix_free_K4    | 0.501 +/- 0.224 | 0.336 +/- 0.323 |
    | shift_hard_K2  | 0.459 +/- 0.112 | 0.149 +/- 0.028 |
    | mix_input_K2   | 0.346 +/- 0.181 | 0.142 +/- 0.053 |
    | mix_pos_K2     | 0.510 +/- 0.114 | 0.182 +/- 0.059 |
    | mix_time_K2    | 0.512 +/- 0.244 | 0.340 +/- 0.337 |
    | mixgru_free_K2 | 0.449 +/- 0.282 | 0.197 +/- 0.126 |

    (code sequences carry no time stamps, so ``mix_time_K2`` runs on the
    step index here as well.)

    stagenet_mortality (visits with real gaps; mix_time uses them):

    | config         | AUROC           | AUPRC           |
    | -------------- | --------------- | --------------- |
    | rnn_lstm       | 0.660 +/- 0.032 | 0.534 +/- 0.128 |
    | mix_free_K1    | 0.479 +/- 0.219 | 0.477 +/- 0.176 |
    | mix_free_K2    | 0.722 +/- 0.244 | 0.640 +/- 0.337 |
    | mix_free_K3    | 0.583 +/- 0.072 | 0.409 +/- 0.126 |
    | mix_free_K4    | 0.569 +/- 0.115 | 0.512 +/- 0.128 |
    | shift_hard_K2  | 0.556 +/- 0.064 | 0.448 +/- 0.179 |
    | mix_input_K2   | 0.646 +/- 0.219 | 0.517 +/- 0.241 |
    | mix_pos_K2     | 0.729 +/- 0.253 | 0.666 +/- 0.301 |
    | mix_time_K2    | 0.778 +/- 0.277 | 0.739 +/- 0.163 |
    | mixgru_free_K2 | 0.708 +/- 0.260 | 0.618 +/- 0.333 |

Reading: the demo is two orders of magnitude smaller than the paper's
cohort (21,139 ICU stays), each test split holds a few dozen admissions with
a handful of deaths, and the standard deviations are 0.1-0.3 AUROC, so no
configuration is distinguishable from another and several sit below chance.
A below-chance mean such as ``rnn_lstm`` at 0.326 on ``ihm48`` is not a
property of the model: with two or three positives in a test split, one
mis-ranked death moves AUROC by tenths, and the three seeds straddle 0.5.
On ``stagenet_mortality`` the time-aware modes (``mix_pos``, ``mix_time``)
have the highest means but also the widest spread, which is consistent with
the paper's claim that time-varying weights help and with far too little
data to show it. These runs verify that every configuration trains and
evaluates on real MIMIC-IV data in all four input regimes; they do not test
the paper's hypothesis. Rerunning this script unchanged on the credentialed
MIMIC-IV with ``--seeds 0 1 2 3 4`` is the real reproduction.
"""

from __future__ import annotations

import argparse
import math
import statistics
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import torch

from pyhealth.datasets import (
    SampleDataset,
    create_sample_dataset,
    get_dataloader,
    split_by_patient,
)
from pyhealth.models import RNN, MixLSTM
from pyhealth.trainer import Trainer

TASKS = {
    "ihm48": ("InHospitalMortalityMIMIC4", ["labevents"]),
    "mortality": (
        "MortalityPredictionMIMIC4",
        ["diagnoses_icd", "procedures_icd", "prescriptions"],
    ),
    "readmission": (
        "ReadmissionPredictionMIMIC4",
        ["diagnoses_icd", "procedures_icd", "prescriptions"],
    ),
    "stagenet_mortality": (
        "MortalityPredictionStageNetMIMIC4",
        ["diagnoses_icd", "procedures_icd", "labevents"],
    ),
}


def make_synthetic_dataset(
    num_patients: int = 600, num_steps: int = 24, num_features: int = 4, seed: int = 0
) -> SampleDataset:
    """Time series with a planted temporal conditional shift.

    Feature 0 raises the risk during the first half of the stay and *lowers*
    it during the second half, so the same input has the opposite meaning
    after the midpoint: the input-to-outcome relationship changes over time,
    which is the situation the paper studies. Other features are noise. A
    model with one shared set of weights must infer the elapsed time from its
    state to flip the sign; time-varying weights can switch directly.

    Args:
        num_patients: number of synthetic patients.
        num_steps: hourly steps per patient.
        num_features: measurements per step (at least 2).
        seed: random seed.

    Returns:
        A ``SampleDataset`` with a ``"vitals"`` time series and a binary label.

    Examples:
        >>> ds = make_synthetic_dataset(num_patients=8, num_steps=6)
        >>> len(ds)
        8
    """
    rng = np.random.default_rng(seed)
    t0 = datetime(2020, 1, 1, tzinfo=UTC)
    half = num_steps // 2
    samples = []
    for i in range(num_patients):
        x = rng.normal(size=(num_steps, num_features))
        score = (x[:half, 0].sum() - x[half:, 0].sum()) / math.sqrt(num_steps)
        label = int(score + rng.normal(scale=0.2) > 0)
        samples.append(
            {
                "patient_id": f"synthetic-{i}",
                "vitals": (
                    [t0 + timedelta(hours=h) for h in range(num_steps)],
                    x.round(4).tolist(),
                ),
                "label": label,
            }
        )
    return create_sample_dataset(
        samples=samples,
        input_schema={"vitals": "timeseries"},
        output_schema={"label": "binary"},
        dataset_name="synthetic_conditional_shift",
    )


def load_mimic4_task(task_name: str, root: str) -> SampleDataset:
    """Load a MIMIC-IV (demo) task as a ``SampleDataset``.

    Args:
        task_name: one of ``"ihm48"``, ``"mortality"``, ``"readmission"``,
            ``"stagenet_mortality"``.
        root: MIMIC-IV folder containing ``hosp/`` and ``icu/``.

    Returns:
        The task's ``SampleDataset``.

    Examples:
        >>> # ds = load_mimic4_task("ihm48", "~/physionet.org/files/mimic-iv-demo/2.2")
    """
    from pyhealth import tasks
    from pyhealth.datasets import MIMIC4EHRDataset

    class_name, tables = TASKS[task_name]
    dataset = MIMIC4EHRDataset(root=str(Path(root).expanduser()), tables=tables)
    return dataset.set_task(getattr(tasks, class_name)())


# What the ``time`` tensor of each feature holds, per task, for mix_time.
TIME_KINDS = {
    "stagenet_mortality": {"icd_codes": "gap", "labs": "offset"},
}


def build_model(name: str, dataset: SampleDataset, args: argparse.Namespace):
    """Instantiate one ablation configuration by name.

    Args:
        name: configuration name, e.g. ``"mix_free_K3"`` or ``"rnn_lstm"``.
        dataset: the task's ``SampleDataset``.
        args: parsed command-line arguments (embedding/hidden dims, dropout).

    Returns:
        A PyHealth model.

    Examples:
        >>> ds = make_synthetic_dataset(num_patients=4, num_steps=6)
        >>> args = argparse.Namespace(embedding_dim=8, hidden_dim=8, dropout=0.0)
        >>> type(build_model("mix_free_K2", ds, args)).__name__
        'MixLSTM'
    """
    common = {
        "dataset": dataset,
        "embedding_dim": args.embedding_dim,
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
    }
    if name == "rnn_lstm":
        return RNN(rnn_type="LSTM", **common)
    # Each task says what its features' time stamps mean (gaps or offsets).
    time_kind = TIME_KINDS.get(getattr(args, "task", ""), "gap")
    # Names are "<kind>_<mixing>_K<num_mixtures>", e.g. "mix_free_K3" or
    # "mixgru_time_K2"; kind selects the cell, mixing the lambda scheme.
    kind, mixing, k = name.split("_")
    num_mixtures = int(k[1:])
    cell = "GRU" if kind == "mixgru" else "LSTM"
    mixing = {
        "free": "free",
        "hard": "hard",
        "input": "input",
        "pos": "positional",
        "time": "time",
    }[mixing]
    return MixLSTM(
        num_mixtures=num_mixtures,
        mixing=mixing,
        cell=cell,
        time_kind=time_kind,
        **common,
    )


def run_one(
    name: str,
    splits: tuple[SampleDataset, SampleDataset, SampleDataset],
    args: argparse.Namespace,
    seed: int,
) -> dict[str, float]:
    """Train and evaluate one configuration on one split.

    Args:
        name: configuration name.
        splits: ``(train, val, test)`` sample datasets.
        args: parsed command-line arguments.
        seed: seed for model initialisation.

    Returns:
        Test metrics (``roc_auc``, ``pr_auc``); ``nan`` when a metric is
        undefined, e.g. a single-class test split on tiny data.

    Examples:
        >>> # metrics = run_one("mix_free_K2", (train, val, test), args, seed=0)
    """
    torch.manual_seed(seed)
    train_ds, val_ds, test_ds = splits
    model = build_model(name, train_ds, args)
    trainer = Trainer(
        model=model, metrics=["roc_auc", "pr_auc"], enable_logging=False
    )
    trainer.train(
        train_dataloader=get_dataloader(
            train_ds, batch_size=args.batch_size, shuffle=True
        ),
        val_dataloader=get_dataloader(val_ds, batch_size=args.batch_size),
        epochs=args.epochs,
        optimizer_params={"lr": args.lr},
        monitor="roc_auc",
    )
    try:
        scores = trainer.evaluate(get_dataloader(test_ds, batch_size=args.batch_size))
    except ValueError:  # e.g. only one class present in the test split
        scores = {}
    return {
        "roc_auc": float(scores.get("roc_auc", math.nan)),
        "pr_auc": float(scores.get("pr_auc", math.nan)),
    }


def summarise(rows: list[dict]) -> str:
    """Format per-seed results as a markdown table of mean +/- std.

    Args:
        rows: dicts with ``config``, ``seed``, ``roc_auc``, ``pr_auc``.

    Returns:
        A markdown table as a string.

    Examples:
        >>> table = summarise(
        ...     [{"config": "a", "seed": 0, "roc_auc": 0.5, "pr_auc": 0.5}]
        ... )
        >>> table.splitlines()[0]
        '| config | seeds | AUROC | AUPRC |'
    """

    def fmt(values: list[float]) -> str:
        clean = [v for v in values if not math.isnan(v)]
        if not clean:
            return "n/a"
        if len(clean) == 1:
            return f"{clean[0]:.3f}"
        return f"{statistics.mean(clean):.3f} +/- {statistics.stdev(clean):.3f}"

    configs = list(dict.fromkeys(r["config"] for r in rows))
    lines = ["| config | seeds | AUROC | AUPRC |", "| --- | --- | --- | --- |"]
    for config in configs:
        sub = [r for r in rows if r["config"] == config]
        lines.append(
            f"| {config} | {len(sub)} | {fmt([r['roc_auc'] for r in sub])} | "
            f"{fmt([r['pr_auc'] for r in sub])} |"
        )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line arguments.

    Examples:
        >>> parse_args([]).task
        'synthetic'
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--task",
        default="synthetic",
        choices=["synthetic", *TASKS],
        help="synthetic (default) needs no data; the others need --root",
    )
    parser.add_argument("--root", default=None, help="MIMIC-IV (demo) folder")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--k-values", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--ablation-k", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument(
        "--configs",
        nargs="+",
        default=None,
        help="override the configuration list, e.g. rnn_lstm mix_free_K2",
    )
    parser.add_argument("--output", default=None, help="write the table here")
    parser.add_argument(
        "--synthetic-patients", type=int, default=600, help="synthetic only"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run the ablation and print a markdown table.

    Examples:
        >>> # main(["--task", "synthetic", "--epochs", "1", "--seeds", "0"])
    """
    args = parse_args(argv)
    if args.task == "synthetic":
        dataset = make_synthetic_dataset(num_patients=args.synthetic_patients)
    else:
        if args.root is None:
            raise SystemExit("--root is required for MIMIC-IV tasks")
        dataset = load_mimic4_task(args.task, args.root)
    print(f"task={args.task} samples={len(dataset)}")

    # Ablation design. Every configuration shares the same split, epochs,
    # learning rate, embedding/hidden size and dropout, so the only thing
    # that varies between rows of the table is the model itself.
    k_ab = args.ablation_k
    configs = args.configs or [
        # (a) Baseline: PyHealth's own LSTM with fully shared weights.
        "rnn_lstm",
        # (b) The paper's mixLSTM, sweeping the number of weight sets K.
        #     K=1 is a plain LSTM and should match (a); K>1 is the claim.
        *[f"mix_free_K{k}" for k in args.k_values],
        # (c) The paper's shiftLSTM baseline: hard one-hot blocks, no blending.
        f"shift_hard_K{k_ab}",
        # (d) Extensions (not in the paper): where the mixing weights come
        #     from -- the input/hidden state, the step index, or real time.
        f"mix_input_K{k_ab}",
        f"mix_pos_K{k_ab}",
        f"mix_time_K{k_ab}",
        # (e) Extension: the same relaxation on a GRU cell instead of an LSTM.
        f"mixgru_free_K{k_ab}",
    ]

    rows = []
    for seed in args.seeds:
        # One patient-level split per seed, reused by every configuration so
        # that differences between rows are not due to different test sets.
        splits = split_by_patient(dataset, [0.7, 0.1, 0.2], seed=seed)
        for config in configs:
            metrics = run_one(config, splits, args, seed)
            rows.append({"config": config, "seed": seed, **metrics})
            print(f"[seed {seed}] {config:16s} {metrics}")

    header = (
        f"## MixLSTM ablation: task={args.task}, seeds={args.seeds}, "
        f"epochs={args.epochs}, hidden={args.hidden_dim}\n\n"
    )
    table = summarise(rows)
    print("\n" + header + table)
    if args.output:
        Path(args.output).write_text(header + table + "\n")
        print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
