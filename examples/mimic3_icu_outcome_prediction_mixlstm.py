"""MIMIC-III ICU outcome prediction with mixLSTM: full pipeline and ablations.

Contributors: Taz Vongpatarakul (NetID: nv21), Gus Suksathien (NetID: ys60)
Paper: Oh et al. (2019), "Relaxed Parameter Sharing: Effectively Modeling
    Time-Varying Relationships in Clinical Time-Series", MLHC 2019,
    https://proceedings.mlr.press/v106/oh19a.html

Pipeline (all PyHealth APIs):

    MIMIC3ICUDataset            loads MIMIC-III, keeping only the task's ITEMIDs
      -> ICUOutcomePredictionMIMIC3   48 x 76 hourly inputs + ARF/shock/mortality
      -> set_task(split=...)      benchmark (or random) patient split; the
                                  continuous inputs are standardized with
                                  training-set statistics
      -> MixLSTM / RNN            LSTM, shiftLSTM-K, mixLSTM-K, extensions
      -> Trainer                  Adam, lr 1e-3, batch 8, early stopping on
                                  validation AUROC (patience 5)
      -> metrics                  test AUROC / AUPR of the stay-level score
                                  (max hourly risk) with bootstrap 95% CIs and
                                  a paired bootstrap of mixLSTM - LSTM

Experiments (``--experiments``; each trains every model with every seed):

    models      Matched comparison (the paper's Table 2 models plus the planned
                ablation): LSTM (K=1), shiftLSTM-K, mixLSTM-K, all with the same
                initialization and no layer norm, so they differ only in how
                parameters are shared over time (paper Fig. 3: AUROC vs K).
    baselines   The paper's other baselines: the per-hour feed-forward network
                without and with t/T as an input (NN, NN+t) and HyperLSTM, next
                to the LSTM and mixLSTM-2 (hypothesis 3).
    norm        The same with layer norm and orthogonal initialization for every
                model (the released code uses them for the baselines only).
    time        Task option ``time_feature``: LSTM, LSTM+t, LSTM+TE (and the same
                inputs for mixLSTM-2 and PyHealth's ``RNN``): does explicit
                time explain the gain?
    extensions  mixLSTM-2 with learned per-hour coefficients vs. the same with
                a 10x faster-learning table (mixing_scale=10) vs. parametric
                (smooth in t) vs. state-dependent coefficients.
    smoothness  mixLSTM-2 with the paper's smoothness penalty alpha (Fig. 6).
    features    Task option ``variables``: all 17 benchmark variables vs. vital
                signs only vs. without the Glasgow coma scale, for the LSTM,
                mixLSTM-2 and PyHealth's ``RNN``.
    window      Task option ``window_hours`` (24, 48 and 72 h): learned table
                vs. parametric mixing (extension 1), and PyHealth's ``RNN``.
    hparams     mixLSTM-2 with other hyperparameters: learning rate 3e-4 and
                3e-3 (default 1e-3), half and double the hidden size, and
                dropout 0.3 (default 0); the LSTM with dropout 0.3.
    size        LSTM vs. mixLSTM-2 trained on random subsets of the training
                split (``--train-sizes``; paper Fig. 4, hypothesis 4; meant for
                mortality). Each seed draws its own subset; the validation and
                test sets stay fixed.
    rnn         An existing PyHealth model (``pyhealth.models.RNN`` with an
                LSTM) on the same task, as a reference.

A model trained on the same task inputs, configuration and seed in several
experiments (e.g. the LSTM) is trained once and reused.

Usage:

    # MIMIC-III demo (mortality; the demo has no ARF positives, 2 shock ones)
    python examples/mimic3_icu_outcome_prediction_mixlstm.py \\
        --root "MIMIC-III Clinical Database Demo" --outcome mortality

    # Full MIMIC-III v1.4 with the benchmark's split lists (processes for
    # different seeds can run in parallel; merge them with --from-json)
    python examples/mimic3_icu_outcome_prediction_mixlstm.py \\
        --root mimic-iii-clinical-database-1.4 --outcome arf \\
        --split-dir mimic3-benchmarks --hidden-dims 25 50 100 150 \\
        --epochs 30 --num-workers 8 --tag mimic3_full_arf

``--split-dir`` is a checkout of https://github.com/YerevaNN/mimic3-benchmarks
(it needs ``mimic3benchmark/resources/testset.csv`` and
``mimic3models/resources/valset.csv``); without it patients are split at
random (70/15/15).

Outputs. ``--output-dir`` gets aggregate results only, safe to share: a
Markdown report (cohort sizes, AUROC/AUPR with bootstrap CIs, paired
differences, selected K), ``<tag>_summary.json`` and plots (paper Figs. 3-6).
Per-stay predictions and patient IDs go to ``--private-dir`` (default
``results/private``; do not commit it): ``<tag>.json`` and ``<tag>.runs.jsonl``,
where every finished run is saved at once. A restarted run skips the runs
already in ``<tag>.runs.jsonl`` (``--no-resume`` to retrain), and
``--from-json`` rebuilds or merges reports (e.g. of one process per seed)
without training. For the full MIMIC-III the private files hold derived
patient-level data: keep them in storage covered by the data use agreement.

Results on the full MIMIC-III v1.4 (benchmark split, 5 seeds; hidden size 100
for mortality, 50 or 100 for ARF and shock). Test AUROC of the LSTM vs.
mixLSTM with K chosen on validation, with the paper's values in parentheses:

- mortality: 0.817 vs. 0.824 (0.80 vs. 0.83)
- shock: 0.622 vs. 0.661 (0.59 vs. 0.67)
- ARF: 0.675 vs. 0.666 (0.47 vs. 0.72)

mixLSTM-2 beats the LSTM on shock (paired ΔAUROC +0.044 [+0.013, +0.076]),
with 5,000-11,000 mortality training stays (about +0.01) and with a 72 h
window (+0.022 [+0.013, +0.033] on mortality). Elsewhere the differences are
within noise, and LSTM+TE ties or beats mixLSTM.

The ablations: the feature set matters most. With vital signs only, every
model loses 0.04-0.14 AUROC on every task (mortality: PyHealth's RNN 0.844 to
0.744, the LSTM 0.817 to 0.707). Half or double the hidden size and dropout 0.3
change mixLSTM-2 by at most 0.006 on mortality and shock; a learning rate of
3e-3 is worse than 1e-3 on all three tasks, and 3e-4 removes the gain on
shock. PyHealth's RNN, which predicts once from the last hour, beats the LSTM
on mortality in all seven task variations (+0.022 to +0.049).

On the MIMIC-III demo (57 stays, 11 in the test set) every confidence interval
spans most of [0, 1]: use it to check that the pipeline runs.
"""

import argparse
import json
import logging
import os
import re
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

os.environ.setdefault("TQDM_DISABLE", "1")  # quiet per-batch progress bars

import numpy as np
import torch

from pyhealth.datasets import (
    MIMIC3BenchmarkSplit,
    MIMIC3ICUDataset,
    PatientSplit,
    get_dataloader,
)
from pyhealth.metrics.binary import binary_metrics_fn
from pyhealth.metrics.bootstrap import bootstrap_ci, paired_bootstrap_diff
from pyhealth.models import RNN, HourlyMLP, HyperLSTM, MixLSTM
from pyhealth.tasks import ICUOutcomePredictionMIMIC3
from pyhealth.trainer import Trainer

logger = logging.getLogger("mixlstm_example")

PAPER_TRAIN_SIZES = (250, 500, 2000, 5000, 8000, 11000)  # Fig. 4 (mortality)
NO_RUNS_EXIT_CODE = 3  # --from-json found nothing to report

VITALS = (
    "Diastolic blood pressure",
    "Heart Rate",
    "Mean blood pressure",
    "Oxygen saturation",
    "Respiratory rate",
    "Systolic blood pressure",
    "Temperature",
)
GCS = (
    "Glasgow coma scale eye opening",
    "Glasgow coma scale motor response",
    "Glasgow coma scale total",
    "Glasgow coma scale verbal response",
)


@dataclass(frozen=True)
class TaskSpec:
    """A configuration of ICUOutcomePredictionMIMIC3."""

    name: str
    window_hours: int = 48
    time_feature: str | None = None
    variables: tuple[str, ...] | None = None
    train_size: int | None = None  # random subset of the training split

    @property
    def task_key(self) -> tuple:
        """What defines the PyHealth task (the samples), not the training set."""
        return (self.window_hours, self.time_feature, self.variables)

    def build(self, outcome: str) -> ICUOutcomePredictionMIMIC3:
        return ICUOutcomePredictionMIMIC3(
            outcome=outcome,
            window_hours=self.window_hours,
            time_feature=self.time_feature,
            variables=self.variables,
        )


@dataclass(frozen=True)
class ModelSpec:
    """A model configuration."""

    name: str
    # "mixlstm", "hyperlstm", "mlp" (NN / NN+t) or "rnn" (pyhealth.models.RNN)
    kind: str = "mixlstm"
    num_cells: int = 1
    mixing: str = "mix"
    smoothness: float = 0.0
    layer_norm: bool = False
    init: str = "pytorch"
    mixing_scale: float = 1.0
    lr: float | None = None  # default: --lr
    hidden_scale: float | None = None  # multiplies each of --hidden-dims
    dropout: float = 0.0


# Fields added after the first full runs; at their defaults they are left out
# of run keys, so runs saved before they existed still resume.
_LATER_FIELDS = {"lr": None, "hidden_scale": None, "dropout": 0.0}


def rnn() -> ModelSpec:
    return ModelSpec("PyHealth RNN (LSTM)", kind="rnn")


def lstm(name: str = "LSTM", **kwargs: Any) -> ModelSpec:
    return ModelSpec(name, num_cells=1, **kwargs)


def shift(k: int, name: str | None = None, **kwargs: Any) -> ModelSpec:
    return ModelSpec(name or f"shiftLSTM-{k}", num_cells=k, mixing="shift", **kwargs)


def mix(k: int, name: str | None = None, **kwargs: Any) -> ModelSpec:
    return ModelSpec(name or f"mixLSTM-{k}", num_cells=k, mixing="mix", **kwargs)


def parametric() -> ModelSpec:
    return ModelSpec("mixLSTM-2 (parametric)", num_cells=2, mixing="parametric")


def experiments(
    shift_ks: Sequence[int],
    mix_ks: Sequence[int],
    train_sizes: Sequence[int] = PAPER_TRAIN_SIZES,
) -> dict[str, list]:
    """Experiment name to a list of (TaskSpec, [ModelSpec, ...])."""
    base = TaskSpec("17 variables, 48 h")
    relative = TaskSpec("+ t/T", time_feature="relative")
    norm = {"layer_norm": True, "init": "orthogonal"}
    return {
        "models": [
            (base, [lstm(), *(shift(k) for k in shift_ks), *(mix(k) for k in mix_ks)])
        ],
        "baselines": [
            (
                base,
                [
                    ModelSpec("NN", kind="mlp"),
                    lstm(),
                    ModelSpec("HyperLSTM", kind="hyperlstm"),
                    mix(2),
                ],
            ),
            (relative, [ModelSpec("NN+t", kind="mlp"), lstm("LSTM+t")]),
        ],
        "norm": [
            (
                base,
                [
                    lstm("LSTM (LN, orth.)", **norm),
                    *(shift(k, f"shiftLSTM-{k} (LN, orth.)", **norm)
                      for k in shift_ks[:1]),
                    *(mix(k, f"mixLSTM-{k} (LN, orth.)", **norm) for k in mix_ks[:1]),
                ],
            )
        ],
        "time": [
            (base, [lstm(), mix(2), rnn()]),
            (relative, [lstm("LSTM+t"), mix(2), rnn()]),
            (
                TaskSpec("+ sinusoidal TE", time_feature="sinusoidal"),
                [lstm("LSTM+TE"), mix(2), rnn()],
            ),
        ],
        "extensions": [
            (
                base,
                [
                    mix(2, "mixLSTM-2 (learned table)"),
                    mix(2, "mixLSTM-2 (mixing_scale=10)", mixing_scale=10.0),
                    parametric(),
                    ModelSpec("mixLSTM-2 (state)", num_cells=2, mixing="state"),
                ],
            )
        ],
        "smoothness": [
            (base, [mix(2, f"mixLSTM-2 alpha={a:g}", smoothness=a)
                    for a in (0.0, 1e-3, 1e-2, 1e-1, 1.0)])
        ],
        "features": [
            (base, [lstm(), mix(2), rnn()]),
            (TaskSpec("vital signs only", variables=VITALS), [lstm(), mix(2), rnn()]),
            (
                TaskSpec(
                    "without GCS",
                    variables=tuple(
                        v for v in ICUOutcomePredictionMIMIC3.VARIABLES if v not in GCS
                    ),
                ),
                [lstm(), mix(2), rnn()],
            ),
        ],
        "window": [
            (
                TaskSpec("24 h", window_hours=24),
                [lstm(), mix(2), parametric(), rnn()],
            ),
            (base, [lstm(), mix(2), parametric(), rnn()]),
            (
                TaskSpec("72 h", window_hours=72),
                [lstm(), mix(2), parametric(), rnn()],
            ),
        ],
        "hparams": [
            (
                base,
                [
                    lstm(),
                    lstm("LSTM (dropout 0.3)", dropout=0.3),
                    mix(2),
                    mix(2, "mixLSTM-2 (lr 3e-4)", lr=3e-4),
                    mix(2, "mixLSTM-2 (lr 3e-3)", lr=3e-3),
                    mix(2, "mixLSTM-2 (hidden x0.5)", hidden_scale=0.5),
                    mix(2, "mixLSTM-2 (hidden x2)", hidden_scale=2.0),
                    mix(2, "mixLSTM-2 (dropout 0.3)", dropout=0.3),
                ],
            )
        ],
        "size": [
            *(
                (TaskSpec(f"N = {n:,}", train_size=n), [lstm(), mix(2)])
                for n in sorted(train_sizes)
            ),
            (TaskSpec("all training stays"), [lstm(), mix(2)]),
        ],
        "rnn": [(base, [rnn(), lstm()])],
    }


@dataclass
class RunResult:
    experiment: str
    task: str
    model: str
    seed: int
    test: dict[str, float]
    best_val_auroc: float | None
    hidden_dim: int
    seconds: float
    num_parameters: int
    mixing_weights: list[list[float]] | None = None
    train_size: int | None = None  # training stays used
    y_true: list[float] = field(default_factory=list, repr=False)
    y_prob: list[float] = field(default_factory=list, repr=False)
    patient_ids: list[str] = field(default_factory=list, repr=False)


def _labels(dataset) -> np.ndarray:
    return np.array([float(s["label"]) for s in dataset])


def build_model(spec: ModelSpec, train, hidden_dim: int) -> torch.nn.Module:
    if spec.kind == "rnn":
        return RNN(train, embedding_dim=hidden_dim, hidden_dim=hidden_dim,
                   rnn_type="LSTM", dropout=spec.dropout)
    if spec.kind == "mlp":
        return HourlyMLP(train, hidden_dim=hidden_dim, dropout=spec.dropout)
    if spec.kind == "hyperlstm":
        # The paper searched the auxiliary size (25-150) separately; here it is
        # tied to the main size.
        return HyperLSTM(train, hidden_dim=hidden_dim,
                         hyper_hidden_dim=max(8, hidden_dim // 4),
                         layer_norm=spec.layer_norm, init=spec.init,
                         dropout=spec.dropout)
    if spec.kind != "mixlstm":
        raise ValueError(f"Unknown model kind {spec.kind!r}.")
    return MixLSTM(
        train,
        hidden_dim=hidden_dim,
        num_cells=spec.num_cells,
        mixing=spec.mixing,
        smoothness=spec.smoothness,
        layer_norm=spec.layer_norm,
        init=spec.init,
        mixing_scale=spec.mixing_scale,
        dropout=spec.dropout,
    )


def fit_one(spec, parts, args, seed, hidden_dim):
    """Trains one model; returns the trainer, model and best validation AUROC."""
    train, val, _ = parts
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(spec, train, hidden_dim)
    trainer = Trainer(model, metrics=["roc_auc", "pr_auc"], device=args.device,
                      enable_logging=False)
    val_labels = _labels(val) if len(val) else np.array([])
    monitor = "roc_auc" if len(np.unique(val_labels)) == 2 else None
    trainer.train(
        train_dataloader=get_dataloader(
            train, args.batch_size, shuffle=True, seed=seed
        ),
        val_dataloader=get_dataloader(val, args.batch_size) if monitor else None,
        epochs=args.epochs,
        optimizer_params={"lr": spec.lr or args.lr},
        monitor=monitor,
        patience=args.patience if monitor else None,
    )
    best_val = None
    if monitor:
        best_val = trainer.evaluate(get_dataloader(val, args.batch_size))["roc_auc"]
    return trainer, model, best_val


def train_and_test(spec, parts, args, seed) -> tuple[Any, ...]:
    """Trains one model per hidden size, keeps the best on validation AUROC (as
    the paper tunes the hidden size) and scores it on the test set."""
    best = None
    hidden_dims = args.hidden_dims
    if spec.hidden_scale is not None:
        hidden_dims = [max(2, round(h * spec.hidden_scale)) for h in hidden_dims]
    for hidden_dim in hidden_dims:
        trainer, model, val_auroc = fit_one(spec, parts, args, seed, hidden_dim)
        score = -np.inf if val_auroc is None else val_auroc
        if best is None or score > best[0]:
            best = (score, trainer, model, val_auroc, hidden_dim)
    _, trainer, model, val_auroc, hidden_dim = best
    y_true, y_prob, _, patient_ids = trainer.inference(
        get_dataloader(parts[2], args.batch_size), return_patient_ids=True
    )
    weights = None
    if isinstance(model, MixLSTM) and model.mixlstm.time_dependent_only:
        weights = model.mixing_weights().tolist()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return (y_true.ravel(), y_prob.ravel(), patient_ids, val_auroc, weights,
            n_params, hidden_dim)


def metrics_with_ci(y_true, y_prob, groups, n_boot) -> dict[str, float]:
    out = {}
    for metric in ("roc_auc", "pr_auc"):
        ci = bootstrap_ci(y_true, y_prob, metric, groups=groups, n_boot=n_boot)
        out[metric] = ci["estimate"]
        out[f"{metric}_lower"] = ci["lower"]
        out[f"{metric}_upper"] = ci["upper"]
    return out


def summarize(results: list[RunResult], n_boot: int) -> list[dict[str, Any]]:
    """Per (experiment, task, model): mean/sd over seeds and a bootstrap CI of
    the seed-averaged predictions; plus a paired bootstrap against the LSTM of
    the same task."""
    rows = []
    groups: dict[tuple[str, str, str], list[RunResult]] = {}
    for r in results:
        groups.setdefault((r.experiment, r.task, r.model), []).append(r)
    averaged = {}
    for key, runs in groups.items():
        y_true = np.array(runs[0].y_true)
        y_prob = np.mean([r.y_prob for r in runs], axis=0)
        patients = np.array(runs[0].patient_ids)
        averaged[key] = (y_true, y_prob, patients)
        aurocs = [r.test["roc_auc"] for r in runs]
        auprs = [r.test["pr_auc"] for r in runs]
        row = {
            "experiment": key[0],
            "task": key[1],
            "model": key[2],
            "seeds": len(runs),
            "train_n": runs[0].train_size,
            "test_n": len(y_true),
            "test_positives": int(y_true.sum()),
            "auroc_mean": float(np.mean(aurocs)),
            "auroc_sd": float(np.std(aurocs)),
            "aupr_mean": float(np.mean(auprs)),
            "aupr_sd": float(np.std(auprs)),
            "num_parameters": runs[0].num_parameters,
            "ensemble": metrics_with_ci(y_true, y_prob, patients, n_boot),
        }
        rows.append(row)
    # The reference is the task's LSTM (K = 1): "LSTM", or "LSTM+t", ...
    lstm_names: dict[tuple[str, str], str] = {}
    for r in results:
        if r.model.startswith("LSTM"):
            key = (r.experiment, r.task)
            if key not in lstm_names or len(r.model) < len(lstm_names[key]):
                lstm_names[key] = r.model
    for row in rows:
        name = lstm_names.get((row["experiment"], row["task"]))
        key = (row["experiment"], row["task"], row["model"])
        if name is None or row["model"] == name:
            continue
        reference = (row["experiment"], row["task"], name)
        y_true, y_a, patients = averaged[key]
        _, y_b, _ = averaged[reference]
        diff = paired_bootstrap_diff(y_true, y_a, y_b, "roc_auc", groups=patients,
                                     n_boot=n_boot)
        row["auroc_minus_lstm"] = {k: diff[k] for k in ("estimate", "lower", "upper")}
        row["reference"] = name
    return rows


def select_k(results: list[RunResult]) -> list[dict[str, Any]]:
    """The K of shiftLSTM and mixLSTM chosen on validation AUROC (mean over
    seeds), per experiment and task, as the paper reports its best K."""
    pattern = re.compile(r"^(shiftLSTM|mixLSTM)-(\d+)$")
    groups: dict[tuple[str, str, str, int], list[RunResult]] = {}
    for r in results:
        match = pattern.match(r.model)
        if match and r.best_val_auroc is not None:
            key = (r.experiment, r.task, match.group(1), int(match.group(2)))
            groups.setdefault(key, []).append(r)
    counts = Counter((exp, task, family) for exp, task, family, _ in groups)
    best: dict[tuple[str, str, str], tuple[float, int, list[RunResult]]] = {}
    for (experiment, task, family, k), runs in groups.items():
        if counts[(experiment, task, family)] < 2:
            continue
        val = float(np.mean([r.best_val_auroc for r in runs]))
        if (experiment, task, family) not in best or val > best[
            (experiment, task, family)
        ][0]:
            best[(experiment, task, family)] = (val, k, runs)
    return [
        {
            "experiment": experiment,
            "task": task,
            "family": family,
            "k": k,
            "val_auroc": val,
            "test_auroc_mean": float(np.mean([r.test["roc_auc"] for r in runs])),
            "test_aupr_mean": float(np.mean([r.test["pr_auc"] for r in runs])),
        }
        for (experiment, task, family), (val, k, runs) in sorted(best.items())
    ]


def _pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    return plt


def plot_mixing(
    results: list[RunResult], path: Path, experiments: Sequence[str] = ("extensions",
                                                                      "models")
) -> bool:
    """Plots each seed's lambda_t of cell 1 for the 2-cell models (paper Fig. 5).

    Seeds are drawn separately: which cell is "cell 1" is arbitrary in each
    run, so averaging the coefficients over seeds would be meaningless.
    """
    def two_cell(r: RunResult) -> bool:
        return bool(r.mixing_weights) and len(r.mixing_weights[0]) == 2

    chosen: list[RunResult] = []
    for experiment in experiments:
        chosen = [r for r in results if r.experiment == experiment and two_cell(r)]
        chosen = [r for r in chosen if "shift" not in r.model]
        if chosen:
            break
    plt = _pyplot() if chosen else None
    if plt is None:
        return False
    names = list(dict.fromkeys(r.model for r in chosen))
    fig, axes = plt.subplots(
        1, len(names), figsize=(3.6 * len(names), 3.0), sharey=True, squeeze=False
    )
    for ax, name in zip(axes[0], names, strict=True):
        for r in chosen:
            if r.model == name:
                ax.plot([w[0] for w in r.mixing_weights], label=f"seed {r.seed}")
        ax.set_title(f"{name}\n{chosen[0].task}", fontsize=8)
        ax.set_xlabel("hour since ICU admission")
        ax.set_ylim(0, 1)
    axes[0][0].set_ylabel("mixing coefficient of cell 1")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def plot_k(rows: list[dict[str, Any]], path: Path) -> bool:
    """Test AUROC vs K for shiftLSTM-K and mixLSTM-K (paper Fig. 3); K = 1 is
    the LSTM."""
    pattern = re.compile(r"^(shiftLSTM|mixLSTM)-(\d+)$")
    points: dict[str, list[tuple[int, float, float]]] = {}
    lstm_row = None
    for row in rows:
        if row["experiment"] != "models":
            continue
        if row["model"] == "LSTM":
            lstm_row = row
        match = pattern.match(row["model"])
        if match:
            points.setdefault(match.group(1), []).append(
                (int(match.group(2)), row["auroc_mean"], row["auroc_sd"])
            )
    plt = _pyplot() if points else None
    if plt is None:
        return False
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for family, values in sorted(points.items()):
        if lstm_row is not None:
            values = [(1, lstm_row["auroc_mean"], lstm_row["auroc_sd"]), *values]
        values.sort()
        ks, means, sds = zip(*values, strict=True)
        ax.errorbar(ks, means, yerr=sds, marker="o", capsize=3, label=family)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("K (number of cells; 1 = LSTM)")
    ax.set_ylabel("test AUROC (mean ± sd over seeds)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def plot_size(rows: list[dict[str, Any]], path: Path) -> bool:
    """Test AUROC vs training-set size for LSTM and mixLSTM-2 (paper Fig. 4),
    with bootstrap 95% CIs of the seed-averaged predictions."""
    chosen = [r for r in rows if r["experiment"] == "size" and r.get("train_n")]
    plt = _pyplot() if chosen else None
    if plt is None:
        return False
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for model in dict.fromkeys(r["model"] for r in chosen):
        values = sorted(
            (r["train_n"], r["ensemble"]) for r in chosen if r["model"] == model
        )
        sizes = [n for n, _ in values]
        est = [e["roc_auc"] for _, e in values]
        err = [
            [e["roc_auc"] - e["roc_auc_lower"] for _, e in values],
            [e["roc_auc_upper"] - e["roc_auc"] for _, e in values],
        ]
        ax.errorbar(sizes, est, yerr=err, marker="o", capsize=3, label=model)
    ax.set_xscale("log")
    ax.set_xlabel("training stays")
    ax.set_ylabel("test AUROC (95% CI)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def markdown(
    rows: list[dict[str, Any]],
    header: str,
    selected: list[dict[str, Any]],
    cohorts: list[dict[str, Any]] | None = None,
) -> str:
    lines = [header, ""]
    if cohorts:
        lines += [
            "### Cohorts",
            "",
            (
                "| task inputs | train stays | val stays | test stays | "
                "positives (train / val / test) |"
            ),
            "|---|---|---|---|---|",
        ]
        for c in cohorts:
            lines.append(
                f"| {c['task']} | {c['train']:,} | {c['val']:,} | {c['test']:,} | "
                f"{c['train_pos']:,} / {c['val_pos']:,} / {c['test_pos']:,} |"
            )
    current = None
    for row in rows:
        if row["experiment"] != current:
            current = row["experiment"]
            lines += [
                "",
                f"### {current}",
                "",
                (
                    "| task | model | params (seed 0) | AUROC (mean ± sd) | "
                    "AUROC 95% CI | AUPR (mean ± sd) | AUPR 95% CI | "
                    "ΔAUROC vs the task's LSTM [95% CI] |"
                ),
                "|---|---|---|---|---|---|---|---|",
            ]
        e = row["ensemble"]
        diff = row.get("auroc_minus_lstm")
        diff_text = (
            f"{diff['estimate']:+.3f} [{diff['lower']:+.3f}, {diff['upper']:+.3f}]"
            if diff else ""
        )
        lines.append(
            f"| {row['task']} | {row['model']} | {row['num_parameters']:,} | "
            f"{row['auroc_mean']:.3f} ± {row['auroc_sd']:.3f} | "
            f"[{e['roc_auc_lower']:.2f}, {e['roc_auc_upper']:.2f}] | "
            f"{row['aupr_mean']:.3f} ± {row['aupr_sd']:.3f} | "
            f"[{e['pr_auc_lower']:.2f}, {e['pr_auc_upper']:.2f}] | {diff_text} |"
        )
    if selected:
        lines += [
            "",
            "### K selected on validation AUROC",
            "",
            "| experiment | task | model | K | val AUROC | test AUROC | test AUPR |",
            "|---|---|---|---|---|---|---|",
        ]
        for row in selected:
            lines.append(
                f"| {row['experiment']} | {row['task']} | {row['family']} | "
                f"{row['k']} | {row['val_auroc']:.3f} | "
                f"{row['test_auroc_mean']:.3f} | {row['test_aupr_mean']:.3f} |"
            )
    return "\n".join(lines) + "\n"


def make_split(args):
    if args.split_dir:
        root = Path(args.split_dir)
        return MIMIC3BenchmarkSplit.from_csv(
            root / "mimic3benchmark" / "resources" / "testset.csv",
            root / "mimic3models" / "resources" / "valset.csv",
        )
    return PatientSplit(ratios=(0.7, 0.15, 0.15), seed=args.split_seed)


def subsample(train, size: int, seed: int):
    """A random subset of ``size`` training stays with both labels."""
    labels = _labels(train)
    rng = np.random.default_rng([seed, size])
    for _ in range(100):
        index = np.sort(rng.choice(len(train), size=size, replace=False))
        if len(np.unique(labels[index])) == 2:
            return train.subset(index.tolist())
    raise ValueError(f"No subset of {size} training stays has both labels.")


def cohort_name(task_spec: TaskSpec) -> str:
    """Describes the task inputs (window, time feature, variables)."""
    parts = [f"{task_spec.window_hours} h"]
    if task_spec.time_feature:
        parts.append(f"time feature: {task_spec.time_feature}")
    if task_spec.variables is not None:
        parts.append(f"{len(task_spec.variables)} variables")
    else:
        parts.append("17 variables")
    return ", ".join(parts)


def run_config(args) -> dict[str, Any]:
    """Settings that change a run's result; resumed runs must match them."""
    return {
        "outcome": args.outcome,
        "root": Path(args.root).name,
        "split": "benchmark" if args.split_dir else f"random-{args.split_seed}",
        "hidden_dims": list(args.hidden_dims),
        "epochs": args.epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "lr": args.lr,
    }


def run_key(task_spec: TaskSpec, spec: ModelSpec, seed: int) -> str:
    """Identifies a training run independently of experiment and names."""
    model = asdict(replace(spec, name=""))
    for key, default in _LATER_FIELDS.items():
        if model[key] == default:
            del model[key]
    return json.dumps([asdict(replace(task_spec, name="")), model, seed],
                      sort_keys=True)


def load_runs(paths: Sequence[Path]) -> list[dict[str, Any]]:
    """Run records from ``.runs.jsonl`` files or full ``.json`` outputs."""
    records = []
    for path in paths:
        path = Path(path)
        if path.suffix == ".jsonl":
            with open(path) as handle:
                records += [json.loads(line) for line in handle if line.strip()]
        else:
            with open(path) as handle:
                saved = json.load(handle)
            records += [
                {"run": run, "args": saved.get("args"), "cohorts":
                 saved.get("cohorts")} for run in saved["runs"]
            ]
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", default="MIMIC-III Clinical Database Demo",
                        help="Folder with the MIMIC-III CSV files.")
    parser.add_argument("--cache-dir", default=".cache/pyhealth",
                        help="PyHealth cache (keep it inside approved storage).")
    parser.add_argument("--outcome", default="mortality",
                        choices=ICUOutcomePredictionMIMIC3.OUTCOMES)
    parser.add_argument("--experiments", nargs="+",
                        default=["models", "baselines", "norm", "time", "extensions",
                                 "smoothness", "features", "window", "hparams", "size",
                                 "rnn"])
    parser.add_argument("--shift-k", type=int, nargs="+", default=[2, 3, 4, 8, 48],
                        help="K values of shiftLSTM (paper: 2, 3, 4, 8, 48).")
    parser.add_argument("--mix-k", type=int, nargs="+", default=[2, 3, 4],
                        help="K values of mixLSTM (paper: 2-4).")
    parser.add_argument("--train-sizes", type=int, nargs="+",
                        default=list(PAPER_TRAIN_SIZES),
                        help="Training-set sizes of the 'size' experiment (paper "
                        "Fig. 4: 250-11000); sizes >= the training split are "
                        "skipped, and the full split is always included.")
    parser.add_argument("--split-dir", default=None,
                        help="mimic3-benchmarks checkout for the benchmark split.")
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4],
                        help="Training seeds (the proposal: 5).")
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=[32],
                        help="Hidden sizes tried per model and seed; the best on "
                        "validation AUROC is tested (paper: 25-150 for ARF/shock, "
                        "100-700 for mortality).")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--num-workers", type=int, default=1,
                        help="PyHealth workers for building the dataset caches.")
    parser.add_argument("--threads", type=int, default=None,
                        help="PyTorch CPU threads (1 when running several "
                        "processes in parallel).")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available()
                        else "cpu")
    parser.add_argument("--output-dir", default="results",
                        help="Aggregate results (shareable).")
    parser.add_argument("--private-dir", default="results/private",
                        help="Per-stay predictions and patient IDs (not shared).")
    parser.add_argument("--tag", default=None,
                        help="Output file name stem (default mimic3_<outcome>).")
    parser.add_argument("--no-resume", action="store_true",
                        help="Retrain runs already saved in <tag>.runs.jsonl.")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Build the PyHealth caches of every task of the "
                        "experiments, report the cohorts and exit (run this once "
                        "before starting processes in parallel).")
    parser.add_argument("--from-json", nargs="+", default=None,
                        help="Rebuild the report from saved runs (private .json or "
                        ".runs.jsonl files, e.g. one per seed) instead of training.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("pyhealth", "distributed", "litdata"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if args.threads:
        torch.set_num_threads(args.threads)
    output_dir = Path(args.output_dir)
    private_dir = Path(args.private_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)
    stem = args.tag or f"mimic3_{args.outcome}"

    if args.from_json:
        records = load_runs(args.from_json)
        if not records:
            logger.warning("No runs found in the --from-json files; no report.")
            raise SystemExit(NO_RUNS_EXIT_CODE)
        saved_args = next((r["args"] for r in records if r.get("args")), None)
        if saved_args:
            for key in ("hidden_dims", "seeds", "epochs", "patience", "batch_size",
                        "lr", "split_dir", "root", "outcome"):
                if key in saved_args:
                    setattr(args, key, saved_args[key])
        seen, results = set(), []
        for record in records:
            run = RunResult(**record["run"])
            key = (run.experiment, run.task, run.model, run.seed)
            if key not in seen:
                seen.add(key)
                results.append(run)
        args.seeds = sorted({r.seed for r in results})
        cohorts = next((r["cohorts"] for r in records if r.get("cohorts")), None)
        write_outputs(results, args, output_dir, private_dir, stem, cohorts)
        return

    dataset = MIMIC3ICUDataset(root=args.root, cache_dir=args.cache_dir,
                               num_workers=args.num_workers)
    split = make_split(args)
    plan = experiments(args.shift_k, args.mix_k, args.train_sizes)
    unknown = sorted(set(args.experiments) - set(plan))
    if unknown:
        raise SystemExit(f"Unknown experiments {unknown}; choose from {sorted(plan)}.")

    parts_cache: dict[tuple, tuple | None] = {}
    cohorts: list[dict[str, Any]] = []

    def task_parts(task_spec: TaskSpec):
        key = task_spec.task_key
        if key in parts_cache:
            return parts_cache[key]
        task = task_spec.build(args.outcome)
        try:
            parts = dataset.set_task(task, split=split)
        except ValueError as error:  # e.g. one label class in training
            logger.warning(f"Skipping task '{task_spec.name}': {error}")
            parts_cache[key] = None
            return None
        train, val, test = parts
        counts = [len(train), len(val), len(test)]
        positives = [int(_labels(p).sum()) if len(p) else 0 for p in parts]
        cohorts.append({
            "task": cohort_name(task_spec),
            "train": counts[0], "val": counts[1], "test": counts[2],
            "train_pos": positives[0], "val_pos": positives[1],
            "test_pos": positives[2],
        })
        logger.info(
            f"[{task_spec.name}] train/val/test = {counts[0]}/{counts[1]}/"
            f"{counts[2]} stays; positives = {positives[0]}/{positives[1]}/"
            f"{positives[2]}"
        )
        if len(np.unique(_labels(test))) < 2:
            logger.warning(f"Skipping '{task_spec.name}': one class in test.")
            parts = None
        parts_cache[key] = parts
        return parts

    if args.prepare_only:
        for experiment in args.experiments:
            for task_spec, _ in plan[experiment]:
                task_parts(task_spec)
        text = markdown([], f"## {args.outcome} — cohorts", [], cohorts)
        print(text)
        (output_dir / f"{stem}_cohorts.md").write_text(text)
        return

    config = run_config(args)
    runs_path = private_dir / f"{stem}.runs.jsonl"
    done: dict[str, RunResult] = {}
    if runs_path.exists() and not args.no_resume:
        for record in load_runs([runs_path]):
            if record.get("config") == config and "key" in record:
                done[record["key"]] = RunResult(**record["run"])
        logger.info(f"Resuming: {len(done)} finished runs in {runs_path}.")

    results: list[RunResult] = []
    for experiment in args.experiments:
        for task_spec, model_specs in plan[experiment]:
            parts = task_parts(task_spec)
            if parts is None:
                continue
            train = parts[0]
            if task_spec.train_size is not None and task_spec.train_size >= len(train):
                logger.info(f"Skipping '{task_spec.name}': the training split has "
                            f"only {len(train)} stays.")
                continue
            for spec in model_specs:
                if spec.mixing == "shift" and spec.num_cells > task_spec.window_hours:
                    continue
                for seed in args.seeds:
                    key = run_key(task_spec, spec, seed)
                    if key in done:  # trained earlier (this or another experiment)
                        results.append(replace(done[key], experiment=experiment,
                                               task=task_spec.name, model=spec.name))
                        continue
                    run_parts = parts
                    if task_spec.train_size is not None:
                        run_parts = (subsample(train, task_spec.train_size, seed),
                                     *parts[1:])
                    start = time.time()
                    (y_true, y_prob, pids, best_val, weights, n_params,
                     hidden_dim) = train_and_test(spec, run_parts, args, seed)
                    test_metrics = {
                        k: float(v)
                        for k, v in binary_metrics_fn(
                            y_true, y_prob, metrics=["roc_auc", "pr_auc"]
                        ).items()
                    }
                    result = RunResult(
                        experiment, task_spec.name, spec.name, seed, test_metrics,
                        best_val, hidden_dim, time.time() - start, n_params,
                        weights, len(run_parts[0]), y_true.tolist(),
                        y_prob.tolist(), [str(p) for p in pids],
                    )
                    done[key] = result
                    results.append(result)
                    with open(runs_path, "a") as handle:
                        handle.write(json.dumps({"key": key, "config": config,
                                                 "run": asdict(result)}) + "\n")
                    logger.info(
                        f"{experiment:10s} | {task_spec.name:20s} | {spec.name:28s} | "
                        f"seed {seed} | H={hidden_dim} | test AUROC "
                        f"{test_metrics['roc_auc']:.3f} AUPR "
                        f"{test_metrics['pr_auc']:.3f} | {result.seconds:.1f}s"
                    )

    write_outputs(results, args, output_dir, private_dir, stem, cohorts)


def shareable_args(args) -> dict[str, Any]:
    """Run settings without local paths."""
    out = {k: v for k, v in vars(args).items()
           if k not in ("cache_dir", "output_dir", "private_dir", "from_json")}
    out["root"] = Path(args.root).name if args.root else None
    out["split_dir"] = Path(args.split_dir).name if args.split_dir else None
    return out


def write_outputs(
    results: list[RunResult],
    args,
    output_dir: Path,
    private_dir: Path,
    stem: str,
    cohorts: list[dict[str, Any]] | None = None,
) -> None:
    """Writes the aggregate report, summary JSON and plots to ``output_dir``
    and the runs with per-stay predictions to ``private_dir``."""
    rows = summarize(results, args.n_boot)
    selected = select_k(results)
    header = (
        f"## {args.outcome} — {Path(args.root).name}\n\n"
        f"Split: {'MIMIC-III benchmark lists' if args.split_dir else 'random 70/15/15'}"
        f"; hidden sizes {args.hidden_dims} (selected on validation AUROC); "
        f"batch {args.batch_size}; lr {args.lr}; "
        f"up to {args.epochs} epochs, patience {args.patience}; seeds {args.seeds}. "
        "AUROC/AUPR of the stay score (max hourly risk); CIs from "
        f"{args.n_boot} patient-level bootstrap samples of the test set, using the "
        "predictions averaged over seeds. ΔAUROC: paired bootstrap against the "
        "K = 1 LSTM trained on the same task inputs."
    )
    table = markdown(rows, header, selected, cohorts)
    figures = [
        ("mixing", "mixing coefficients (Fig. 5)",
         lambda path: plot_mixing(results, path)),
        ("smoothness", "mixing coefficients vs. smoothness penalty (Fig. 6)",
         lambda path: plot_mixing(results, path, ("smoothness",))),
        ("k", "AUROC vs. K (Fig. 3)", lambda path: plot_k(rows, path)),
        ("size", "AUROC vs. training-set size (Fig. 4)",
         lambda path: plot_size(rows, path)),
    ]
    for suffix, title, draw in figures:
        if draw(output_dir / f"{stem}_{suffix}.png"):
            table += f"\n![{title}]({stem}_{suffix}.png)\n"
    print(table)
    (output_dir / f"{stem}.md").write_text(table)
    metrics_only = [
        {k: v for k, v in asdict(r).items()
         if k not in ("y_true", "y_prob", "patient_ids")}
        for r in results
    ]
    with open(output_dir / f"{stem}_summary.json", "w") as handle:
        json.dump({"args": shareable_args(args), "cohorts": cohorts or [],
                   "summary": rows, "selected_k": selected, "runs": metrics_only},
                  handle, indent=1)
    with open(private_dir / f"{stem}.json", "w") as handle:
        json.dump({"args": shareable_args(args), "cohorts": cohorts or [],
                   "runs": [asdict(r) for r in results]}, handle, indent=1)
    logger.info(f"Wrote {output_dir / (stem + '.md')}, {stem}_summary.json and "
                f"{private_dir / (stem + '.json')} (per-stay predictions).")


if __name__ == "__main__":
    main()
