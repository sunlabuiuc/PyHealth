"""Risk-progression benchmark: dataset and task ablations with Temporal-SCL.

Contributors:
    Xuejun Zhang (NetID: xuejunz2)
    Shujin Wu (NetID: shujinwu)

Paper:
    Noroozizadeh, Weiss and Chen (2023), "Temporal Supervised Contrastive
    Learning for Modeling Patient Risk Progression". ML4H 2023.
    https://proceedings.mlr.press/v225/noroozizadeh23a.html

This script runs the full pipeline on simulated data, so it needs no download:

    RiskProgressionSimDataset -> RiskProgressionPrediction -> PyHealth models

It reproduces part of the paper's synthetic experiment (Table 4.1) and then
varies the dataset and the task. Results are written to ``--output-dir`` as
``runs.csv`` (one row per run) and ``results.md`` (one table per setting).

Relation to ``examples/synthetic_risk_progression_temporalscl.py``
------------------------------------------------------------------
That script came with the ``TemporalSCL`` model. It runs the same synthetic
experiment on data it generates itself, and compares Simple-SCL with
Temporal-SCL over noise levels and temporal weights, with paired seeds and
bootstrap intervals. This script does not repeat that study. It runs the
experiment through the new dataset and task, so that any PyHealth model can be
put on the benchmark, and adds what the other script does not have:

* the supervised baselines of Table 4.1 (``LogisticRegression``, ``RNN``,
  ``Transformer``, ``RETAIN``) and Temporal-SCL without nearest-neighbour
  pairing;
* ablations of the dataset and the task: prediction window, label, noise-only
  features, missing values and indicators.

The three embedding models that both scripts train stay in as a check of the
dataset and task against an independent implementation. At 0.05 radians of
noise the two agree on the embedding (cosine silhouette and state accuracy,
this script against ``examples/temporalscl_results``): Temporal-SCL 0.958 and
0.971 against 0.960 and 0.981, detached target 0.971 and 1.000 against 0.964
and 1.000, Simple-SCL 0.871 and 0.809 against 0.866 and 0.831. The pooled
AUROC of Temporal-SCL is higher here (0.937 against 0.854). The scripts differ
in how long the outcome predictor is trained: 50 epochs at 1e-2 here, 20 at
1e-3 there.

Experimental setup
------------------
Data. 800 simulated patients (200 per trajectory), three visits each, split
60/20/20 by patient. One cohort is simulated per setting; the ten seeds change
the split and the model initialisation, as in the paper.

Models, all from PyHealth:

* ``LogisticRegression`` on single visits.
* ``RNN`` (LSTM), ``Transformer`` and ``RETAIN`` on the first k visits. One
  model is trained on the prefixes of every length (k = 1, 2, 3).
* ``TemporalSCL`` in four forms: Simple-SCL (labels only), Temporal-SCL
  without nearest-neighbour pairing (the paper's main ablation), the full
  Temporal-SCL, and the full model with ``detach_temporal_target=True``. The
  encoder is 2-16-3 and is trained with the paper's settings (Adam, learning
  rate 1e-4, batch 32, 5 + 20 epochs). The linear predictor is then trained
  with PyHealth's ``Trainer`` on the frozen encoder until it converges (50
  epochs, learning rate 1e-2); with the 20 epochs at 1e-3 of the authors'
  configuration it is not yet converged and the AUROC depends on the seed.

The encoder of the four ``TemporalSCL`` forms is trained by this script's own
loop (``train_scl_encoder``), not by the model's ``pretrain_forward`` and
``joint_forward``. Those methods look for a visit's nearest neighbour inside
the batch they are given. The authors' code looks over the whole training
set, and the pairing ablation needs a random partner with the same label in
place of the nearest one; ``use_nn_pairing=False`` gives the Simple-SCL
objective, which is a different comparison. So the loop builds the pairs
itself. Everything else is the model's: it imports ``nearest_neighbor_pairs``
and ``supervised_contrastive_loss`` from ``pyhealth.models`` and calls the
model's ``encode`` and ``temporal_loss``, so that the loss and the neighbour
search are the same code the model uses.

Metrics, all on held-out patients:

* AUROC and AUPRC of the outcome, pooled over every (patient, visit) pair as
  in the paper, and AUROC separately per visit.
* For embeddings: the silhouette index (cosine distance) of the test
  embeddings against the ten true states, and the accuracy of a logistic
  probe that predicts the true state from the frozen embedding (the paper's
  cluster-prediction task). The same two numbers are given for the raw
  features as a reference.

What is varied
--------------
Dataset features:

* ``noise_std_deg``: 2.9 degrees (0.05 radians, the authors' code) and 8
  degrees. The paper writes the noise as N(0, 8): as a variance that is 2.83
  degrees, as a standard deviation 8. Experiment ``reproduction``.
* ``n_nuisance``: 0, 2, 8 or 32 extra features that are pure noise, with the
  paper's encoder learning rate and with 10 and 100 times that rate.
  Experiment ``nuisance``.
* ``missing_rate``: 0, 0.2 or 0.4 of the feature values removed. Experiment
  ``missing``.

Task configurations:

* Prediction window: AUROC when only the first 1, 2 or 3 visits are observed
  (``observed_steps`` for sequence models, ``sample_level="snapshot"`` for
  single-visit models). Columns "AUROC visit k" of every table.
* Label definition: ``label="outcome"`` against ``label="state"``. Last row
  of the ``reproduction`` tables.
* Feature set: ``missing_indicators`` off and on. Experiment ``missing``.

One model setting is varied as well: the encoder learning rate (experiment
``learning_rate``), because the paper's value leaves the encoder close to its
initialisation.

Findings
--------
Ten seeds; the tables are in
``examples/risk_progression_sim_results/results.md``, written by the first
command below. The per-run ``runs.csv`` it writes next to the tables is not
kept in the repository.

* Reproduction. At 2.9 degrees of noise the full Temporal-SCL reaches a
  silhouette index of 0.958 and a state accuracy of 0.971 (paper: 0.98 and
  1.00); without nearest-neighbour pairing it reaches 0.821 and 0.639 (paper:
  0.55 and 0.56). At 8 degrees the raw features themselves only reach 0.775
  and 0.945, because the states at 80 and 100 degrees overlap. The paper's
  numbers therefore belong to the lower noise level, i.e. to N(0, 8) read as
  a variance.
* Prediction window. AUROC is 0.53 at visit 1 (both outcomes start from the
  same states) and 1.00 from visit 2 on. Pooled over visits this gives about
  0.95 for every model: the 0.95 in the paper's Table 4.1 is the ceiling of
  the dataset, not a difference between methods.
* Label definition. Logistic regression on ``label="state"`` reaches 0.999
  (0.946 at 8 degrees), the upper bound for any embedding's state accuracy.
* Encoder learning rate. With 10 times the paper's rate, Simple-SCL loses the
  states (state accuracy 0.809 to 0.703) while Temporal-SCL keeps them (0.971
  to 0.995). The AUROC of Temporal-SCL drops from 0.937 to 0.824 unless
  ``detach_temporal_target=True`` (0.948): the smoothness term draws the
  second-visit states of the two outcomes together.
* Noise-only features. With the paper's learning rate, two noise-only
  features break every embedding model (Temporal-SCL: state accuracy 0.971 to
  0.390, AUROC 0.937 to 0.743) while logistic regression and the LSTM stay at
  0.95. With 100 times the rate and a detached target, Temporal-SCL recovers
  (0.975 and 0.947 with 8 noise-only features); Simple-SCL does not (0.415).
* Missing values. AUROC falls at a similar rate for all models (logistic
  regression: 0.948, 0.918, 0.867 for missing rates 0, 0.2, 0.4). Indicators
  do not help when values are missing at random, and they hurt Temporal-SCL
  (AUROC 0.906 to 0.770 at rate 0.2), like other features that carry no
  information about the state.

Examples:
    # Everything, ten seeds, as 46 processes side by side (about 20 minutes
    # on a 96-core server; one process takes several hours):
    python examples/risk_progression_sim_risk_progression_prediction_temporalscl.py \
        --workers 46 --output-dir examples/risk_progression_sim_results

    # One experiment only:
    python examples/risk_progression_sim_risk_progression_prediction_temporalscl.py \
        --experiments nuisance

    # Fast end-to-end check (small cohort, one seed, few epochs):
    python examples/risk_progression_sim_risk_progression_prediction_temporalscl.py \
        --quick --workers 8

    # Rebuild results.md from the runs.csv of an earlier run:
    python examples/risk_progression_sim_risk_progression_prediction_temporalscl.py \
        --report-only --output-dir path/to/earlier_output
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression as ProbeClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, silhouette_score

from pyhealth.datasets import (
    RiskProgressionSimDataset,
    SampleDataset,
    get_dataloader,
    split_by_patient,
)
from pyhealth.datasets.risk_progression_sim import (
    AUTHORS_CODE_NOISE_STD_DEG,
    HIGH_NOISE_STD_DEG,
    NUM_VISITS,
    RiskProgressionSimConfig,
)
from pyhealth.models import (
    RETAIN,
    RNN,
    LogisticRegression,
    TemporalSCL,
    Transformer,
    nearest_neighbor_pairs,
    supervised_contrastive_loss,
)
from pyhealth.tasks import RiskProgressionPrediction
from pyhealth.trainer import Trainer

SPLIT_RATIOS = (0.6, 0.2, 0.2)
EXPERIMENTS = ("reproduction", "learning_rate", "nuisance", "missing")
SEQUENCE_MODELS = ("LSTM", "Transformer", "RETAIN")
SCL_MODELS = (
    "Simple-SCL",
    "Temporal-SCL (no NN)",
    "Temporal-SCL",
    "Temporal-SCL (detached target)",
)
# Numbers reported in Table 4.1 of the paper: AUROC, AUPRC, silhouette index
# and cluster-prediction accuracy.
PAPER_TABLE = {
    "Logistic Regression": (0.90, 0.90, 0.09, 0.60),
    "LSTM": (0.95, 0.95, 0.09, 0.60),
    "Transformer": (0.95, 0.95, 0.11, 0.67),
    "RETAIN": (0.95, 0.95, 0.33, 0.69),
    "Simple-SCL": (0.93, 0.94, 0.19, 0.64),
    "Temporal-SCL (no NN)": (0.95, 0.95, 0.55, 0.56),
    "Temporal-SCL": (0.95, 0.95, 0.98, 1.00),
}


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation settings shared by every run."""

    n_per_pattern: int = 200
    batch_size: int = 32
    pretrain_epochs: int = 5
    joint_epochs: int = 20
    predictor_epochs: int = 50
    baseline_epochs: int = 30
    encoder_lr: float = 1e-4
    temporal_lr: float = 1e-3
    predictor_lr: float = 1e-2
    baseline_lr: float = 1e-3
    temperature: float = 0.1
    temporal_weight: float = 10.0
    hidden_dim: int = 16
    embedding_dim: int = 3


@dataclass(frozen=True)
class Setting:
    """One dataset and task configuration, run with a list of models."""

    experiment: str
    name: str
    sim: RiskProgressionSimConfig
    models: tuple[str, ...]
    missing_indicators: bool = False
    state_label: bool = False  # also train a classifier on label="state"
    encoder_lr: float | None = None  # overrides TrainConfig.encoder_lr


# ----------------------------------------------------------------------
# Data: dataset -> task -> splits
# ----------------------------------------------------------------------
def load_base(setting: Setting, data_dir: str) -> RiskProgressionSimDataset:
    """Simulates (or reloads) the cohort of one setting."""
    sim = setting.sim
    folder = (
        f"n{sim.n_per_pattern}_noise{sim.noise_std_deg:.3f}_nuis{sim.n_nuisance}"
        f"_miss{sim.missing_rate:.2f}"
    )
    return RiskProgressionSimDataset(
        root=os.path.join(data_dir, "data", folder),
        config=sim,
        seed=0,
        cache_dir=os.path.join(data_dir, "cache", folder),
    )


def make_samples(
    base: RiskProgressionSimDataset,
    setting: Setting,
    seed: int,
    **task_kwargs: Any,
) -> tuple[SampleDataset, SampleDataset, SampleDataset]:
    """Applies the task and splits the samples 60/20/20 by patient.

    A missing value that cannot be carried forward is filled with 0, the
    task's default. The paper fills with the population median. Here that is
    0 for every feature: the four trajectories mirror each other across both
    axes, and the noise-only features are centred on 0 (the sample medians of
    a cohort stay within 0.1 of it, see the tests). For data without this
    symmetry, pass ``fill_values=base.feature_medians(train_patient_ids)``.
    """
    task = RiskProgressionPrediction(
        missing_indicators=setting.missing_indicators, **task_kwargs
    )
    samples = base.set_task(task)
    return split_by_patient(samples, SPLIT_RATIOS, seed=seed)


def loader(dataset: SampleDataset, batch_size: int, seed: int | None = None):
    """A dataloader; shuffled if a seed is given."""
    return get_dataloader(
        dataset, batch_size=batch_size, shuffle=seed is not None, seed=seed
    )


class RoundRobin:
    """Takes batches from several dataloaders in turn.

    Used to train one sequence model on prefixes of every length: each loader
    holds the sequences of one length, so no batch needs padding.
    """

    def __init__(self, loaders: list) -> None:
        self.loaders = loaders
        self.batch_size = loaders[0].batch_size

    def __iter__(self):
        for batches in zip(*self.loaders):
            yield from batches

    def __len__(self) -> int:
        return min(len(one) for one in self.loaders) * len(self.loaders)


def _flat(values: Any) -> np.ndarray:
    """A batch field (tensor, or list of numbers) as a flat numpy array."""
    return torch.as_tensor(values).reshape(-1).cpu().numpy()


@torch.no_grad()
def predict(
    dataset: SampleDataset, model: torch.nn.Module | None = None
) -> dict[str, np.ndarray]:
    """Collects every sample's last-visit features, visit index, true state
    and outcome, and, if a model is given, its predictions and embeddings."""
    rows = defaultdict(list)
    for batch in loader(dataset, batch_size=256):
        rows["features"].append(batch["trajectory"][:, -1].cpu().numpy())
        for key in ("step", "state", "outcome"):
            rows[key].append(_flat(batch[key]))
        if model is None:
            continue
        model.eval()
        output = model(**batch)
        rows["prob"].append(output["y_prob"].cpu().numpy())
        if "embedding" in output:
            rows["embedding"].append(output["embedding"].cpu().numpy())
    return {key: np.concatenate(value) for key, value in rows.items()}


# ----------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------
def fit_with_trainer(
    model: torch.nn.Module,
    train: list[SampleDataset],
    val: list[SampleDataset],
    epochs: int,
    lr: float,
    batch_size: int,
    seed: int,
    monitor: str = "roc_auc",
) -> None:
    """Trains a PyHealth model and keeps the best validation epoch.

    ``train`` and ``val`` are lists: one dataset per sequence length.
    """
    trainer = Trainer(model=model, device="cpu", enable_logging=False)
    trainer.train(
        train_dataloader=RoundRobin([loader(d, batch_size, seed) for d in train]),
        val_dataloader=RoundRobin([loader(d, 256) for d in val]),
        epochs=epochs,
        optimizer_params={"lr": lr},
        monitor=monitor,
    )


def make_baseline(name: str, dataset: SampleDataset, config: TrainConfig):
    """Builds one of the supervised PyHealth baselines."""
    width = config.hidden_dim
    if name == "Logistic Regression":
        return LogisticRegression(dataset=dataset, embedding_dim=width)
    if name == "LSTM":
        return RNN(
            dataset=dataset, rnn_type="LSTM", embedding_dim=width, hidden_dim=width
        )
    if name == "Transformer":
        return Transformer(dataset=dataset, embedding_dim=width, dropout=0.1)
    if name == "RETAIN":
        return RETAIN(dataset=dataset, embedding_dim=width, dropout=0.1)
    raise ValueError(f"Unknown baseline {name!r}")


def _pair_everything(
    features: torch.Tensor,
    labels: torch.Tensor,
    use_nn: bool,
    generator: torch.Generator,
) -> torch.Tensor:
    """Pairs each snapshot with one other snapshot of the same label.

    With ``use_nn`` this is the paper's nearest-neighbour pairing (Section
    3.3) over the whole training set. Without it, partners are random, which
    is the paper's ablation.
    """
    if use_nn:
        return nearest_neighbor_pairs(features, labels, generator)
    pairs = []
    for label in torch.unique(labels):
        members = torch.nonzero(labels == label).flatten()
        members = members[torch.randperm(len(members), generator=generator)]
        pairs.append(members[: len(members) // 2 * 2].reshape(-1, 2))
    return torch.cat(pairs)


def _pair_batches(pairs: torch.Tensor, batch_size: int, generator: torch.Generator):
    """Yields batches of ``batch_size // 2`` pairs as (points, local pairs)."""
    order = torch.randperm(len(pairs), generator=generator)
    per_batch = max(batch_size // 2, 1)
    for start in range(0, len(pairs), per_batch):
        chosen = pairs[order[start : start + per_batch]]
        local = torch.arange(chosen.numel()).reshape(-1, 2)
        # Each pair is scored in both directions.
        yield chosen.reshape(-1), torch.cat((local, local.flip(1)))


def train_scl_encoder(
    model: TemporalSCL,
    train: SampleDataset,
    name: str,
    config: TrainConfig,
    seed: int,
) -> None:
    """Trains the encoder (and LSTM) of a ``TemporalSCL`` model.

    ``train`` holds one sample per patient with the whole trajectory.
    Simple-SCL uses every visit with the patient's outcome as its label.
    Temporal-SCL follows the paper's static-outcome procedure: pretrain on the
    last visits, then train on all visits (earlier visits share an "unknown"
    label) together with the temporal network.
    """
    generator = torch.Generator().manual_seed(seed)
    batch = next(iter(loader(train, batch_size=len(train))))
    trajectories = batch["trajectory"].float()  # patients x visits x features
    times = batch["times"].float()
    outcomes = _flat(batch["outcome"]).astype(np.int64)
    outcomes = torch.from_numpy(outcomes)
    n_patients, n_visits, n_features = trajectories.shape
    snapshots = trajectories.reshape(-1, n_features)
    owner = torch.arange(n_patients).repeat_interleave(n_visits)
    is_last = torch.arange(n_visits).repeat(n_patients) == n_visits - 1
    encoder_optimizer = torch.optim.Adam(
        model.encoder.parameters(), lr=config.encoder_lr
    )

    if name == "Simple-SCL":
        labels = outcomes.repeat_interleave(n_visits)
        for _ in range(config.pretrain_epochs + config.joint_epochs):
            order = torch.randperm(len(snapshots), generator=generator)
            for start in range(0, len(order), config.batch_size):
                index = order[start : start + config.batch_size]
                if len(index) < 2:
                    continue
                encoder_optimizer.zero_grad()
                loss = supervised_contrastive_loss(
                    model.encode(snapshots[index]),
                    temperature=model.temperature,
                    labels=labels[index],
                )
                loss.backward()
                encoder_optimizer.step()
        return

    use_nn = "no NN" not in name
    # Nearest neighbours are searched on standardised features, as in the paper.
    scale = snapshots.std(dim=0).clamp_min(1e-6)
    standardised = (snapshots - snapshots.mean(dim=0)) / scale

    def contrastive(points: torch.Tensor, local: torch.Tensor) -> torch.Tensor:
        return supervised_contrastive_loss(
            model.encode(snapshots[points]),
            temperature=model.temperature,
            pair_indices=local,
        )

    # Phase 1: the last visit of every patient, labelled with the outcome.
    last = torch.nonzero(is_last).flatten()
    for _ in range(config.pretrain_epochs):
        pairs = last[_pair_everything(standardised[last], outcomes, use_nn, generator)]
        for points, local in _pair_batches(pairs, config.batch_size, generator):
            encoder_optimizer.zero_grad()
            contrastive(points, local).backward()
            encoder_optimizer.step()

    # Phase 2: every visit; visits before the last share an "unknown" label.
    unknown = int(outcomes.max()) + 1
    labels = torch.where(
        is_last, outcomes.repeat_interleave(n_visits), torch.tensor(unknown)
    )
    temporal_parameters = list(model.temporal_network.parameters()) + list(
        model.temporal_output.parameters()
    )
    joint_optimizer = torch.optim.Adam(
        [
            {"params": model.encoder.parameters(), "lr": config.encoder_lr},
            {"params": temporal_parameters, "lr": config.temporal_lr},
        ]
    )
    for _ in range(config.joint_epochs):
        pairs = _pair_everything(standardised, labels, use_nn, generator)
        for points, local in _pair_batches(pairs, config.batch_size, generator):
            joint_optimizer.zero_grad()
            loss = contrastive(points, local)
            if model.temporal_weight > 0:
                patients = torch.unique(owner[points])
                temporal, _ = model.temporal_loss(
                    model.encode(trajectories[patients]), times[patients]
                )
                loss = loss + model.temporal_weight * temporal
            loss.backward()
            joint_optimizer.step()


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------
def outcome_metrics(pred: dict[str, np.ndarray]) -> dict[str, float]:
    """Pooled AUROC/AUPRC and AUROC at each visit."""
    truth, prob = pred["outcome"], pred["prob"].reshape(-1)
    metrics = {
        "auroc": roc_auc_score(truth, prob),
        "auprc": average_precision_score(truth, prob),
    }
    for step in range(NUM_VISITS):
        chosen = pred["step"] == step
        metrics[f"auroc_visit{step + 1}"] = roc_auc_score(truth[chosen], prob[chosen])
    return metrics


def state_metrics(
    train_points: np.ndarray,
    train_states: np.ndarray,
    test_points: np.ndarray,
    test_states: np.ndarray,
) -> dict[str, float]:
    """How well points (embeddings or raw features) separate the true states."""
    probe = ProbeClassifier(max_iter=2000).fit(train_points, train_states)
    return {
        "silhouette": silhouette_score(test_points, test_states, metric="cosine"),
        "state_accuracy": probe.score(test_points, test_states),
    }


# ----------------------------------------------------------------------
# One (setting, seed) job
# ----------------------------------------------------------------------
def run_job(
    setting: Setting, seed: int, config: TrainConfig, data_dir: str
) -> list[dict[str, Any]]:
    """Trains and scores every model of one setting for one seed."""
    if setting.encoder_lr is not None:
        config = replace(config, encoder_lr=setting.encoder_lr)
    base = load_base(setting, data_dir)
    rows = []

    def record(model: str, metrics: dict[str, float]) -> None:
        row = {"experiment": setting.experiment, "setting": setting.name}
        row.update({"model": model, "seed": seed})
        row.update({key: float(value) for key, value in metrics.items()})
        rows.append(row)

    # Single visits. This is also the reference for raw features.
    snap_train, snap_val, snap_test = make_samples(
        base, setting, seed, sample_level="snapshot", time_inputs=False
    )
    reference, held_out = predict(snap_train), predict(snap_test)
    record(
        "Raw features",
        state_metrics(
            reference["features"],
            reference["state"],
            held_out["features"],
            held_out["state"],
        ),
    )

    if "Logistic Regression" in setting.models:
        torch.manual_seed(seed)
        model = make_baseline("Logistic Regression", snap_train, config)
        fit_with_trainer(
            model,
            [snap_train],
            [snap_val],
            config.baseline_epochs,
            config.baseline_lr,
            config.batch_size,
            seed,
        )
        record("Logistic Regression", outcome_metrics(predict(snap_test, model)))

    # Sequence models: one model, trained and tested on the first k visits for
    # every prediction window k.
    sequence_names = [name for name in SEQUENCE_MODELS if name in setting.models]
    if sequence_names:
        windows = [
            make_samples(base, setting, seed, observed_steps=k, time_inputs=False)
            for k in range(1, NUM_VISITS + 1)
        ]
        trains, vals, tests = zip(*windows)
    for name in sequence_names:
        torch.manual_seed(seed)
        model = make_baseline(name, trains[-1], config)
        fit_with_trainer(
            model,
            list(trains),
            list(vals),
            config.baseline_epochs,
            config.baseline_lr,
            config.batch_size,
            seed,
        )
        predictions = [predict(test, model) for test in tests]
        pooled = {
            key: np.concatenate([one[key] for one in predictions])
            for key in ("prob", "step", "outcome")
        }
        record(name, outcome_metrics(pooled))

    # Embedding models: encoder trained on trajectories, predictor on visits.
    scl_names = [name for name in SCL_MODELS if name in setting.models]
    if scl_names:
        traj_train, _, _ = make_samples(base, setting, seed)
        visit_train, visit_val, visit_test = make_samples(
            base, setting, seed, sample_level="snapshot"
        )
    for name in scl_names:
        torch.manual_seed(seed)
        model = TemporalSCL(
            dataset=visit_train,
            feature_key="trajectory",
            time_key="times",
            length_key="length",
            hidden_dims=(config.hidden_dim,),
            embedding_dim=config.embedding_dim,
            temperature=config.temperature,
            temporal_weight=config.temporal_weight,
            detach_temporal_target="detached" in name,
        )
        train_scl_encoder(model, traj_train, name, config, seed)
        model.encoder.requires_grad_(False)
        fit_with_trainer(
            model,
            [visit_train],
            [visit_val],
            config.predictor_epochs,
            config.predictor_lr,
            config.batch_size,
            seed,
        )
        fitted, test = predict(visit_train, model), predict(visit_test, model)
        metrics = outcome_metrics(test)
        metrics.update(
            state_metrics(
                fitted["embedding"], fitted["state"], test["embedding"], test["state"]
            )
        )
        record(name, metrics)

    # Label definition: predict the true state directly instead of the outcome.
    if setting.state_label:
        train, val, test = make_samples(
            base,
            setting,
            seed,
            sample_level="snapshot",
            label="state",
            time_inputs=False,
        )
        torch.manual_seed(seed)
        model = make_baseline("Logistic Regression", train, config)
        fit_with_trainer(
            model,
            [train],
            [val],
            config.baseline_epochs,
            config.baseline_lr,
            config.batch_size,
            seed,
            monitor="accuracy",
        )
        pred = predict(test, model)
        accuracy = float(np.mean(pred["prob"].argmax(axis=1) == pred["state"]))
        record("Logistic Regression (label=state)", {"state_accuracy": accuracy})
    return rows


# ----------------------------------------------------------------------
# Experiments
# ----------------------------------------------------------------------
def build_settings(experiments: list[str], config: TrainConfig) -> list[Setting]:
    """The dataset and task configurations of the chosen experiments."""
    code = RiskProgressionSimConfig(
        n_per_pattern=config.n_per_pattern,
        noise_std_deg=AUTHORS_CODE_NOISE_STD_DEG,
    )
    high = replace(code, noise_std_deg=HIGH_NOISE_STD_DEG)
    everything = ("Logistic Regression", *SEQUENCE_MODELS, *SCL_MODELS)
    settings = []
    if "reproduction" in experiments:
        for name, sim in (
            ("noise 8.0 deg (N(0, 8) as a standard deviation)", high),
            ("noise 2.9 deg (authors' code)", code),
        ):
            settings.append(
                Setting("reproduction", name, sim, everything, state_label=True)
            )
    if "nuisance" in experiments:
        for count in (0, 2, 8, 32):
            sim = replace(code, n_nuisance=count)
            name = f"{count} noise-only features"
            models = ("Logistic Regression", "LSTM", *SCL_MODELS)
            settings.append(Setting("nuisance", name, sim, models))
            # The same cohorts with a better-trained encoder.
            for rate in (1e-3, 1e-2):
                settings.append(
                    Setting(
                        "nuisance",
                        f"{name}, encoder learning rate {rate:g}",
                        sim,
                        SCL_MODELS,
                        encoder_lr=rate,
                    )
                )
    if "learning_rate" in experiments:
        for rate in (1e-4, 1e-3, 1e-2):
            settings.append(
                Setting(
                    "learning_rate",
                    f"encoder learning rate {rate:g}",
                    code,
                    SCL_MODELS,
                    encoder_lr=rate,
                )
            )
    if "missing" in experiments:
        for rate in (0.0, 0.2, 0.4):
            for indicators in (False, True):
                if rate == 0.0 and indicators:
                    continue
                label = f"missing rate {rate:.1f}" + (
                    ", with indicators" if indicators else ""
                )
                settings.append(
                    Setting(
                        "missing",
                        label,
                        replace(code, missing_rate=rate),
                        ("Logistic Regression", "LSTM", "Temporal-SCL"),
                        missing_indicators=indicators,
                    )
                )
    return settings


def summarise(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str], dict]:
    """Mean and standard deviation over seeds, per setting and model."""
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = (row["experiment"], row["setting"], row["model"])
        for metric, value in row.items():
            if metric not in ("experiment", "setting", "model", "seed"):
                groups[key][metric].append(value)
    summary = {}
    for key, metrics in groups.items():
        summary[key] = {
            metric: (
                float(np.mean(values)),
                float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            )
            for metric, values in metrics.items()
        }
    return summary


def _cell(stats: dict, metric: str) -> str:
    if metric not in stats:
        return "-"
    mean, std = stats[metric]
    return f"{mean:.3f} +/- {std:.3f}"


def write_report(
    rows: list[dict[str, Any]],
    settings: list[Setting],
    config: TrainConfig,
    seeds: list[int],
    output_dir: Path,
) -> None:
    """Writes ``results.md``: one table per setting."""
    summary = summarise(rows)
    metrics = (
        ("AUROC", "auroc"),
        ("AUPRC", "auprc"),
        ("AUROC visit 1", "auroc_visit1"),
        ("AUROC visit 2", "auroc_visit2"),
        ("AUROC visit 3", "auroc_visit3"),
        ("Silhouette", "silhouette"),
        ("State acc.", "state_accuracy"),
    )
    lines = [
        "# Risk-progression benchmark results",
        "",
        f"Written by `{Path(__file__).name}`. Mean +/- sample standard "
        + f"deviation over {len(seeds)} seeds, on held-out patients.",
        "",
        f"Training settings: `{asdict(config)}`",
        "",
    ]
    for setting in settings:
        lines += [f"## {setting.experiment}: {setting.name}", ""]
        header = ["Model"] + [title for title, _ in metrics]
        if setting.experiment == "reproduction":
            header.append("Paper (AUROC / AUPRC / SI / acc.)")
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "---|" * len(header))
        names = ["Raw features", *setting.models]
        if setting.state_label:
            names.append("Logistic Regression (label=state)")
        for name in names:
            stats = summary.get((setting.experiment, setting.name, name))
            if stats is None:
                continue
            cells = [name] + [_cell(stats, key) for _, key in metrics]
            if setting.experiment == "reproduction":
                paper = PAPER_TABLE.get(name)
                cells.append(" / ".join(f"{v:.2f}" for v in paper) if paper else "-")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    (output_dir / "results.md").write_text("\n".join(lines))


def read_rows(path: Path) -> list[dict[str, Any]]:
    """Reads back the rows of a ``runs.csv`` file."""
    rows = []
    with open(path, newline="") as f:
        for raw in csv.DictReader(f):
            row: dict[str, Any] = {}
            for key, value in raw.items():
                if value == "":
                    continue  # this model does not report this metric
                if key in ("experiment", "setting", "model"):
                    row[key] = value
                else:
                    row[key] = int(value) if key == "seed" else float(value)
            rows.append(row)
    return rows


def write_rows(rows: list[dict[str, Any]], path: Path) -> None:
    """Writes one row per run to a csv file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["experiment", "setting", "model", "seed"]
    columns += sorted({key for row in rows for key in row} - set(columns))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=list(EXPERIMENTS),
        choices=EXPERIMENTS,
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of copies of this script to run side by side.",
    )
    parser.add_argument("--output-dir", default="risk_progression_sim_results")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Where to simulate and cache the cohorts (default: a temporary folder).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Small cohort, one seed, few epochs: checks that everything runs.",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Rebuild results.md from the runs.csv in --output-dir; train nothing.",
    )
    # Set by the script itself when --workers is above 1: "index/count".
    parser.add_argument("--shard", default=None, help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainConfig()
    seeds = args.seeds
    if args.quick:
        config = replace(
            config,
            n_per_pattern=20,
            pretrain_epochs=1,
            joint_epochs=2,
            predictor_epochs=2,
            baseline_epochs=2,
        )
        seeds = seeds[:1]
    output_dir = Path(args.output_dir)
    data_dir = args.data_dir or tempfile.mkdtemp(prefix="risk_progression_sim_")
    settings = build_settings(args.experiments, config)
    jobs = [(setting, seed) for seed in seeds for setting in settings]
    logging.getLogger("pyhealth").setLevel(logging.WARNING)

    if args.report_only:
        rows = read_rows(output_dir / "runs.csv")
        seeds = sorted({row["seed"] for row in rows})
        write_report(rows, settings, config, seeds, output_dir)
        return
    if args.shard is None and args.workers > 1:
        # Simulate each cohort once, then let copies of this script share the
        # jobs. (PyHealth's set_task must run in a main process, so the copies
        # are separate Python processes, not multiprocessing workers.)
        for setting in settings:
            load_base(setting, data_dir)
        command = [sys.executable, os.path.abspath(__file__)]
        command += ["--experiments", *args.experiments]
        command += ["--seeds", *map(str, args.seeds)]
        command += ["--output-dir", str(output_dir), "--data-dir", data_dir]
        command += ["--quick"] if args.quick else []
        # The models are tiny and train on the CPU. Hiding the GPUs keeps
        # every copy from creating its own CUDA context.
        environment = dict(os.environ, TQDM_DISABLE="1", CUDA_VISIBLE_DEVICES="")
        copies = [
            subprocess.Popen(
                [*command, "--shard", f"{index}/{args.workers}"], env=environment
            )
            for index in range(args.workers)
        ]
        if any(copy.wait() != 0 for copy in copies):
            raise RuntimeError("A worker failed; see its output above.")
        rows = []
        for index in range(args.workers):
            rows += read_rows(output_dir / f"runs_shard{index}.csv")
    else:
        index, count = map(int, (args.shard or "0/1").split("/"))
        rows = []
        start = time.time()
        for number, (setting, seed) in enumerate(jobs):
            if number % count != index:
                continue
            rows += run_job(setting, seed, config, data_dir)
            print(
                f"[shard {index}: {setting.name}, seed {seed}, "
                f"{time.time() - start:.0f}s]",
                flush=True,
            )
        if args.shard is not None:
            write_rows(rows, output_dir / f"runs_shard{index}.csv")
            return

    write_rows(rows, output_dir / "runs.csv")
    write_report(rows, settings, config, seeds, output_dir)
    print((output_dir / "results.md").read_text())


if __name__ == "__main__":
    main()
