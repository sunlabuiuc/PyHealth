"""Competing risks on the MGUS2 cohort with Neural Fine-Gray.

Contributor: Haozhe Zhao (haozhez6).
Paper: Neural Fine-Gray: Monotonic neural networks for competing risks.
https://proceedings.mlr.press/v209/jeanselme23a.html

Trains NeuralFineGray on MGUS2Dataset with CompetingRisksMGUS2 and runs four
studies that each change one thing: the feature set, the label definition, the
observation window of the training labels, and the model. Without --root the
script simulates a cohort with the MGUS2 columns and needs no download.

Studies 1 and 3 vary task options that the paper does not examine. Study 2 puts
the question of Section 5.3 of the paper to a cohort where the competing event
is more than seven times as frequent as the event of interest. It adds a readout
that the paper does not report: the mean predicted risk at 10, 20 and 30 years
against the Aalen-Johansen estimate. Study 4 compares NeuralFineGray with
DeepHit, a baseline of the paper.

Setup. The cohort has 1,384 patients: 115 progress to a plasma cell malignancy,
860 die without progression and 409 are censored. The split is 5 folds
stratified on the event label, with 10% of each training fold held out for early
stopping. CompetingRisksPreprocessor is fitted on the remaining patients (mean
imputation, standardization, time divided by the longest time). NeuralFineGray
has hidden_dims (50, 50), survival_dims (50, 50) and dropout 0.25. DeepHit has
the same widths and 30 time bins. The PyHealth Trainer runs Adam (learning rate
1e-3, weight decay 1e-3, batch size 100) for at most 300 epochs with patience 10
on the validation loss. Test folds are scored with the C-index and the Brier
score of pyhealth.metrics.competing_risks against the labels of the default
task, with the censoring distribution fitted on the training fold. The horizons
are the quartiles of the observed times of the scored cause: 34.5, 76, 123.5
months for progression and 22, 58, 103 months for death.

The findings are from the real cohort with seed 0. Each number is a mean over
the 5 folds and SD is the standard deviation over folds. Every statement also
holds with seed 1.

Study 1, feature set. Death needs both groups of features. Its C-index at the
three horizons is 0.706, 0.700, 0.701 with all features, 0.609, 0.647, 0.663
with demographic and 0.697, 0.648, 0.628 with laboratory features. At the last
two horizons the gaps exceed one SD (0.009 to 0.026). For progression the Brier
score is 0.021, 0.041, 0.062 for every feature set, within 0.002. Demographic
features alone give the lowest C-index (0.572, 0.499, 0.445). All features
(0.605, 0.616, 0.564) and laboratory features (0.693, 0.652, 0.582) differ by
less than the SD with all features (0.096 to 0.117) and their order changes
with the seed, so adding demographic features to the laboratory values gives no
stable gain.

Study 2, label definition. The mean predicted progression risk at 10, 20 and 30
years is 0.072, 0.126, 0.163 with competing risks labels and 0.102, 0.303, 0.559
with death as censoring. On the same test patients the Aalen-Johansen estimate
is 0.064, 0.099, 0.127 and 1 minus Kaplan-Meier is 0.095, 0.208, 0.383. Death as
censoring more than triples the predicted 30 year risk, and the competing risks
model stays within 0.04 of Aalen-Johansen. The quartile scores hide this: with
death as censoring the progression C-index is not lower (0.697, 0.665, 0.595)
and the Brier score differs by more than 0.001 only at the third horizon (0.069
against 0.062).

Study 3, observation window. Censoring training labels at 60, 120 or 240 months
moves no score at 24 and 48 months by more than one SD. With a 60 month window
the C-index is 0.703, 0.684 for progression and 0.721, 0.702 for death, against
0.607, 0.609 and 0.706, 0.697 with no limit. Brier scores agree within 0.005.

Study 4, model. NeuralFineGray gives no gain in ranking over DeepHit. For death
the C-index is equal within 0.01 (0.706, 0.700, 0.701 against 0.713, 0.698,
0.696). For progression DeepHit is higher (0.690, 0.676, 0.645), within one SD
of NeuralFineGray. NeuralFineGray has the lower Brier score for death (0.127,
0.190, 0.205 against 0.132, 0.196, 0.209). For progression the Brier scores of
the two models agree within 0.002.

Usage (the simulated run takes about half a minute on one CPU thread):
    python examples/mgus2_competing_risks_neural_fine_gray.py
    python examples/mgus2_competing_risks_neural_fine_gray.py --root /path/to/mgus2
Options: --folds 5 --epochs 300 --seed 0.
"""

import argparse
import io
import logging
import tempfile
from contextlib import redirect_stderr, redirect_stdout, suppress
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split

from pyhealth.datasets import MGUS2Dataset, create_sample_dataset, get_dataloader
from pyhealth.metrics.competing_risks import (
    CensoringDistribution,
    MetricSupportError,
    competing_risk_brier,
    competing_risk_concordance,
)
from pyhealth.models import DeepHit, NeuralFineGray
from pyhealth.tasks import CompetingRisksMGUS2
from pyhealth.tasks.competing_risks import CompetingRisksPreprocessor
from pyhealth.tasks.competing_risks_mgus2 import MGUS2_FEATURE_SETS, MGUS2_LABORATORY
from pyhealth.trainer import Trainer

Sample = dict[str, Any]
Fold = tuple[np.ndarray, np.ndarray, np.ndarray]
Horizons = dict[str, float]
Table = dict[str, dict[str, np.ndarray]]
Fitted = tuple[NeuralFineGray | DeepHit, list[list[float]], float]

CAUSES = {1: "progression", 2: "death"}
METRICS = ("C-index", "Brier")
QUANTILES = {"q25": 0.25, "q50": 0.5, "q75": 0.75}
RISK_HORIZONS = {"120m": 120.0, "240m": 240.0, "360m": 360.0}
WINDOW_HORIZONS = {"24m": 24.0, "48m": 48.0}
FEATURE_SETS = tuple(MGUS2_FEATURE_SETS)
WINDOWS = (60, 120, 240, None)
MODELS = ("NeuralFineGray", "DeepHit")
HIDDEN_DIMS = (50, 50)
DROPOUT = 0.25
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-3
BATCH_SIZE = 100
PATIENCE = 10
DEEPHIT_BINS = 30


def simulate_cohort(folder: Path, seed: int, size: int = 600) -> None:
    """Write a simulated cohort with the MGUS2 columns to ``mgus2.csv``.

    The progression hazard grows with the serum spike. The death hazard
    grows with age and falls with hemoglobin. A patient who progresses can
    die later, as in the real table. About 2% of the values in each
    laboratory column are NA.

    Args:
        folder: Existing folder that receives the file.
        seed: Seed of the simulation.
        size: Number of patients.
    """
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"id": np.arange(1, size + 1)})
    frame["age"] = rng.normal(70, 10, size).clip(30, 95).round()
    frame["sex"] = rng.choice(["F", "M"], size)
    frame["dxyr"] = rng.integers(1960, 1995, size)
    frame["hgb"] = rng.normal(13.3, 1.8, size).round(1)
    frame["creat"] = rng.lognormal(0.1, 0.3, size).round(1)
    frame["mspike"] = rng.gamma(4.0, 0.3, size).round(1)
    frailty = 0.05 * (frame.age - 70) - 0.15 * (frame.hgb - 13.3)
    progression = rng.exponential(500 * np.exp(-0.9 * (frame.mspike - 1.2)))
    death = 150 * np.exp(-frailty) * rng.weibull(1.3, size)
    contact = rng.uniform(24, 420, size)
    progressed = progression < np.minimum(death, contact)
    death = np.where(progressed, progression + rng.exponential(30, size), death)
    frame["futime"] = np.ceil(np.minimum(death, contact))
    frame["death"] = (death <= contact).astype(int)
    frame["ptime"] = np.where(progressed, np.ceil(progression), frame.futime)
    frame["pstat"] = progressed.astype(int)
    laboratory = list(MGUS2_LABORATORY)
    frame[laboratory] = frame[laboratory].mask(rng.random((size, 3)) < 0.02)
    frame.to_csv(folder / "mgus2.csv", index=False, na_rep="NA")


def load_samples(dataset: MGUS2Dataset, task: CompetingRisksMGUS2) -> list[Sample]:
    """Apply a task and return its samples ordered by patient id.

    Args:
        dataset: The loaded cohort.
        task: Task configuration to apply.

    Returns:
        One sample per patient, in the same order for every configuration.
    """
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        sample_dataset = dataset.set_task(task, num_workers=1)
    return sorted(sample_dataset, key=lambda sample: sample["patient_id"])


def fit_fold(
    model_name: str,
    task: CompetingRisksMGUS2,
    samples: list[Sample],
    fold: Fold,
    epochs: int,
    seed: int,
) -> Fitted:
    """Preprocess one fold and train a model with the PyHealth Trainer.

    The preprocessor is fitted on the fitting part only. The Trainer stops
    early and restores the weights with the lowest validation loss.

    Args:
        model_name: ``"NeuralFineGray"`` or ``"DeepHit"``.
        task: Task that produced the samples.
        samples: Samples of every patient.
        fold: Fitting, validation and test indices.
        epochs: Maximum number of epochs.
        seed: Seed of the initial weights and the batch order.

    Returns:
        The trained model, the preprocessed test features and the number of
        months that the model reads as time 1.
    """
    parts = [[samples[position] for position in index] for index in fold]
    # Imputation and scaling are fitted on the fitting part only.
    processor = CompetingRisksPreprocessor().fit(parts[0])
    train, validation, test = (processor.transform(part) for part in parts)
    schemas = task.input_schema, task.output_schema
    train_set = create_sample_dataset(train, *schemas)
    validation_set = create_sample_dataset(validation, *schemas)
    settings = {
        "input_dim": len(task.feature_names),
        "num_risks": task.num_risks,
        "hidden_dims": HIDDEN_DIMS,
        "dropout": DROPOUT,
    }
    torch.manual_seed(seed)
    if model_name == "DeepHit":
        longest = max(sample["time"] for sample in train + validation)
        model = DeepHit(
            train_set,
            cause_dims=HIDDEN_DIMS,
            num_bins=DEEPHIT_BINS,
            time_horizon=longest,
            **settings,
        )
    else:
        model = NeuralFineGray(train_set, survival_dims=HIDDEN_DIMS, **settings)
    trainer = Trainer(model, device="cpu", enable_logging=False)
    with redirect_stderr(io.StringIO()):
        trainer.train(
            get_dataloader(train_set, BATCH_SIZE, shuffle=True),
            get_dataloader(validation_set, BATCH_SIZE),
            epochs=epochs,
            optimizer_params={"lr": LEARNING_RATE},
            weight_decay=WEIGHT_DECAY,
            monitor="loss",
            monitor_criterion="min",
            patience=PATIENCE,
        )
    features = [sample["features"] for sample in test]
    return model.eval(), features, processor.state["time_scale"]


def aalen_johansen(
    times: np.ndarray, events: np.ndarray, risk: int, horizons: list[float]
) -> np.ndarray:
    """Estimate the cumulative incidence of one cause without covariates.

    With a single cause this is 1 minus the Kaplan-Meier estimate.

    Args:
        times: Time per patient.
        events: Event label per patient, 0 for censoring.
        risk: Cause to estimate.
        horizons: Times at which the estimate is read.

    Returns:
        The Aalen-Johansen estimate at each horizon.
    """
    grid = np.unique(times[events > 0])
    at_risk = (times[None, :] >= grid[:, None]).sum(axis=1)
    occurred = times[None, :] == grid[:, None]
    any_cause = (occurred & (events[None, :] > 0)).sum(axis=1)
    this_cause = (occurred & (events[None, :] == risk)).sum(axis=1)
    event_free = np.concatenate(([1.0], np.cumprod(1 - any_cause / at_risk)[:-1]))
    incidence = np.concatenate(([0.0], np.cumsum(event_free * this_cause / at_risk)))
    return incidence[np.searchsorted(grid, horizons, side="right")]


class CrossValidation:
    """Fixed folds of one cohort, with trained models kept per configuration.

    Folds are stratified on the event label of the default task, and 10% of
    each training fold is held out for early stopping. Every configuration
    uses the same folds and is scored on the labels of the default task.

    Args:
        dataset: The loaded cohort.
        num_folds: Number of folds.
        epochs: Maximum number of training epochs.
        seed: Seed of the splits, the initial weights and the batch order.

    Attributes:
        times: Months to the first event or to censoring, per patient.
        events: Event label per patient, 0 for censoring.
        folds: Fitting, validation and test indices of each fold.
        horizons: For each cause, the quartiles of its observed times.
    """

    def __init__(
        self, dataset: MGUS2Dataset, num_folds: int, epochs: int, seed: int
    ) -> None:
        self.dataset, self.epochs, self.seed = dataset, epochs, seed
        samples = load_samples(dataset, CompetingRisksMGUS2())
        self.times = np.array([sample["time"] for sample in samples])
        self.events = np.array([sample["event"] for sample in samples])
        splitter = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=seed)
        self.folds: list[Fold] = []
        for train, test in splitter.split(self.events, self.events):
            fit, validation = train_test_split(
                train, test_size=0.1, stratify=self.events[train], random_state=seed
            )
            self.folds.append((fit, validation, test))
        self.horizons = {}
        for risk in CAUSES:
            observed = self.times[self.events == risk]
            quartiles = np.quantile(observed, list(QUANTILES.values()))
            self.horizons[risk] = dict(zip(QUANTILES, quartiles))
        self._fitted: dict[tuple[Any, ...], list[Fitted]] = {}

    def predict(
        self,
        horizons: Horizons,
        model_name: str = "NeuralFineGray",
        **task_options: Any,
    ) -> list[np.ndarray]:
        """Predict the test folds, training the configuration on first use.

        Args:
            horizons: Horizons in months by column label.
            model_name: ``"NeuralFineGray"`` or ``"DeepHit"``.
            **task_options: Arguments of CompetingRisksMGUS2.

        Returns:
            For each fold, the cumulative incidence [patients, horizons, risks].
        """
        task = CompetingRisksMGUS2(**task_options)
        key = (model_name, task.feature_set, task.death_as_censoring, task.max_followup)
        if key not in self._fitted:
            samples = load_samples(self.dataset, task)
            self._fitted[key] = [
                fit_fold(model_name, task, samples, fold, self.epochs, self.seed)
                for fold in self.folds
            ]
        months = np.array(list(horizons.values()))
        with torch.no_grad():
            return [
                model.predict_cif(features, months / time_scale).numpy()
                for model, features, time_scale in self._fitted[key]
            ]

    def evaluate(
        self,
        risk: int,
        horizons: Horizons | None = None,
        model_name: str = "NeuralFineGray",
        **task_options: Any,
    ) -> dict[str, np.ndarray]:
        """Score one cause of one configuration on every test fold.

        The censoring distribution is fitted on the fitting and validation
        parts. A score that the labels cannot support is NaN.

        Args:
            risk: Cause to score, 1 for progression and 2 for death.
            horizons: Months by column label. Defaults to the cause quartiles.
            model_name: ``"NeuralFineGray"`` or ``"DeepHit"``.
            **task_options: Arguments of CompetingRisksMGUS2.

        Returns:
            The C-index and the Brier score per fold, keyed by column label.
        """
        horizons = horizons or self.horizons[risk]
        predictions = self.predict(horizons, model_name, **task_options)
        scores = {
            f"{metric} {name}": np.full(len(self.folds), np.nan)
            for metric in METRICS
            for name in horizons
        }
        for number, (fold, incidence) in enumerate(zip(self.folds, predictions)):
            train, test = np.concatenate(fold[:2]), fold[2]
            censoring = CensoringDistribution(self.times[train], self.events[train])
            labels = self.times[test], self.events[test]
            for position, (name, horizon) in enumerate(horizons.items()):
                predicted = incidence[:, position, risk - 1]
                arguments = (*labels, predicted, horizon, risk, censoring)
                with suppress(MetricSupportError):
                    concordance, _ = competing_risk_concordance(*arguments)
                    scores[f"C-index {name}"][number] = concordance
                with suppress(MetricSupportError):
                    scores[f"Brier {name}"][number] = competing_risk_brier(*arguments)
        return scores


def compare(
    cv: CrossValidation,
    option: str,
    values: tuple[Any, ...],
    horizons: Horizons | None = None,
) -> Table:
    """Score both causes for each value of the option that a study varies.

    Args:
        cv: The shared folds.
        option: Argument of ``CrossValidation.evaluate`` to vary.
        values: Values of the argument, one configuration each.
        horizons: Months by column label. Defaults to the cause quartiles.

    Returns:
        One row of scores per value and cause.
    """
    return {
        f"{option}={value}, {cause}": cv.evaluate(risk, horizons, **{option: value})
        for value in values
        for risk, cause in CAUSES.items()
    }


def label_study(cv: CrossValidation) -> tuple[Table, Table]:
    """Study 2: competing risks labels against death treated as censoring.

    Args:
        cv: The shared folds.

    Returns:
        The mean predicted progression risk at 10, 20 and 30 years next to
        the Aalen-Johansen and Kaplan-Meier estimates on the same test
        patients, and the progression scores under both label definitions.
    """
    risks, scores = {}, {}
    # Train once with death as a competing event and once with death as censoring.
    for censoring in (False, True):
        label = f"death_as_censoring={censoring}"
        predictions = cv.predict(RISK_HORIZONS, death_as_censoring=censoring)
        means = np.array([incidence[:, :, 0].mean(axis=0) for incidence in predictions])
        risks[f"NeuralFineGray, {label}"] = dict(zip(RISK_HORIZONS, means.T))
        scores[label] = cv.evaluate(1, death_as_censoring=censoring)
    # Reference estimates without a model, on the same test patients.
    references = {
        "Aalen-Johansen": cv.events,
        "1 minus Kaplan-Meier": (cv.events == 1).astype(int),
    }
    grid = list(RISK_HORIZONS.values())
    tests = [fold[2] for fold in cv.folds]
    for label, events in references.items():
        rows = [aalen_johansen(cv.times[test], events[test], 1, grid) for test in tests]
        risks[label] = dict(zip(RISK_HORIZONS, np.transpose(rows)))
    return risks, scores


def print_table(title: str, table: Table) -> None:
    """Print one table with the mean and standard deviation over folds.

    Args:
        title: Heading of the table.
        table: Per fold values keyed by row label, then by column label.
    """
    width = max(len(label) for label in table)
    columns = next(iter(table.values()))
    print(f"\n{title}")
    print(" " * width + "".join(f"{name:>15}" for name in columns))
    for label, row in table.items():
        cells = [
            f"{np.nanmean(values):.3f} ({np.nanstd(values, ddof=1):.3f})"
            for values in row.values()
        ]
        print(label.ljust(width) + "".join(f"{cell:>15}" for cell in cells))


def run_studies(
    root: str, cache_dir: str, num_folds: int, epochs: int, seed: int
) -> dict[str, Table]:
    """Run the four studies on one cohort and print their tables.

    Args:
        root: Folder that holds ``mgus2.csv``.
        cache_dir: Folder for the PyHealth cache.
        num_folds: Number of folds.
        epochs: Maximum number of training epochs.
        seed: Seed of the splits, the initial weights and the batch order.

    Returns:
        Per fold values of every table, keyed by table title.
    """
    dataset = MGUS2Dataset(root, cache_dir=cache_dir)
    cv = CrossValidation(dataset, num_folds, epochs, seed)
    print("Censored, progression, death:", *np.bincount(cv.events, minlength=3))
    for risk, cause in CAUSES.items():
        months = ", ".join(f"{value:g}" for value in cv.horizons[risk].values())
        print(f"Quartile horizons for {cause} in months: {months}")
    risks, scores = label_study(cv)
    tables = {
        # Study 1 changes only the covariates that the task returns.
        "Study 1. Feature set": compare(cv, "feature_set", FEATURE_SETS),
        # Study 2 changes only how a death without progression is labeled.
        "Study 2. Label definition, mean progression risk": risks,
        "Study 2. Label definition, progression scores": scores,
        # Study 3 censors the training labels at 60, 120 or 240 months and scores
        # every model at the same two early horizons.
        "Study 3. Observation window": compare(
            cv, "max_followup", WINDOWS, WINDOW_HORIZONS
        ),
        # Study 4 swaps the model and keeps the default task.
        "Study 4. Model": compare(cv, "model_name", MODELS),
    }
    for title, table in tables.items():
        print_table(title, table)
    return tables


def main() -> None:
    """Read the command line and run the studies on real or simulated data."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", help="folder with mgus2.csv; simulated if omitted")
    parser.add_argument("--folds", type=int, default=5, help="number of folds")
    parser.add_argument("--epochs", type=int, default=300, help="maximum epochs")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    options = parser.parse_args()
    logging.getLogger("pyhealth").setLevel(logging.WARNING)
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch:
        if options.root is None:
            simulate_cohort(Path(scratch), options.seed)
            print("No --root given. Running on a simulated cohort.")
        cache_dir = str(Path(scratch) / "cache")
        root = options.root or scratch
        run_studies(root, cache_dir, options.folds, options.epochs, options.seed)


if __name__ == "__main__":
    main()
